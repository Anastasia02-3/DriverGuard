"""Цикл програми. Для кожного кадру: обробка, аналіз втоми, звук тривоги, інтерфейс, запис і сервер."""
from __future__ import annotations

import json
import logging
import signal
import socket
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from . import __app_name__, __version__
from .alerts import AlertManager, GpioBuzzer
from .calibration import load_profile
from . import geometry as geo
from .capture import FrameSource
from .config import Config
from .core_types import EngineState
from .dsp import ImageEnhancer, ensure_bgr
from .fatigue import FatigueEngine
from .hud import Hud
from .models import PROJECT_ROOT, load_model_bytes
from .recorder import SessionRecorder
from .roi import FaceRoi
from .server import StreamHub
from .simulate import PROFILES, SyntheticDriver, draw_avatar, plan_demo
from .sources import res_label
from .speed import ManualSpeed, SpeedProvider, SpeedReading, make_speed_provider
from .tracker import FaceTracker, Observation

log = logging.getLogger(__name__)

STAGE_NAMES_EN = ["ALERT", "FATIGUE", "DROWSY", "CRITICAL"]


def _enable_dpi_awareness() -> None:
    """Кажемо Windows, що програма сама враховує масштаб екрана 125/150 %.
    Інакше Windows розтягує вікно як картинку, і текст стає розмитим.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)      # окремо для кожного монітора
        except Exception:  # noqa: BLE001
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:  # noqa: BLE001
        pass


def _work_area() -> Optional[tuple]:
    """Вільна ділянка екрана без панелі завдань: (x, y, ширина, висота) у фізичних пікселях."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        rc = wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rc), 0):   # SPI_GETWORKAREA
            return rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top
    except Exception:  # noqa: BLE001
        pass
    return None


class App:
    def __init__(self, cfg: Config, demo: bool = False, max_fps: float = 0.0, demo_profile: str = "european",
                 reuse_profile: bool = False, selftest_frames: int = 0) -> None:
        self.cfg = cfg
        self.demo = demo
        self.max_fps = max_fps
        self.demo_profile = demo_profile
        self.reuse_profile = reuse_profile
        self.selftest_frames = selftest_frames
        self.stop = False
        self.paused = False
        self.fps = 0.0
        self._fps_t = time.perf_counter()
        self.gui = not cfg.output.headless
        self.window_ok = False
        self.fullscreen = cfg.ui.fullscreen
        self.profiles_dir = PROJECT_ROOT / "profiles"
        # компоненти
        self.source: Optional[FrameSource] = None
        self.tracker: Optional[FaceTracker] = None
        self.roi: Optional[FaceRoi] = None
        self._res_logged = False
        self.enhancer = ImageEnhancer(cfg.processing.enhance)
        self.engine: Optional[FatigueEngine] = None
        self.speed: Optional[SpeedProvider] = None
        self.alerts: Optional[AlertManager] = None
        self.hud: Optional[Hud] = None
        self.recorder: Optional[SessionRecorder] = None
        self.hub: Optional[StreamHub] = None
        self.udp: Optional[socket.socket] = None
        self.udp_addr = None
        self._last_udp = 0.0
        self._last_event_snapshot = -1e9
        self.last_state = EngineState()
        self._clock = [0.0]
        self._demo_t0 = 0.0
        self._demo_drv: Optional[SyntheticDriver] = None
        self.frames = 0
        # інтерфейс малюється в окремому потоці паралельно з аналізом наступного кадру (див. _loop_live)
        self.parallel_render = True
        self._render_pool: Optional[ThreadPoolExecutor] = None
        # заміри продуктивності (мс), раз на 30 с пишуться в журнал
        self._perf: Dict[str, float] = {"analyze": 0.0, "render": 0.0, "n": 0.0}
        self._perf_t = time.monotonic()
        self._perf_frames0 = 0
        self._perf_src0 = 0

    # --- ініціалізація ---
    def setup(self) -> bool:
        cfg = self.cfg
        # --- профіль користувача ---
        prof = None
        if self.reuse_profile or not cfg.calibration.auto_start:
            prof = load_profile(cfg.calibration.profile_name, self.profiles_dir)
            if prof:
                log.info("Завантажено профіль «%s»", prof.name)
        self.engine = FatigueEngine(cfg, prof, self.profiles_dir)
        # --- швидкість ---
        spec = "sim" if self.demo and cfg.speed.source in ("none", "") else cfg.speed.source  # у демо швидкість теж імітуємо
        try:
            tf = (lambda: self._clock[0]) if self.demo else None
            self.speed = make_speed_provider(spec, cfg.speed.max_valid_age_s, cfg.speed.flow_scale, tf)
        except Exception as exc:
            log.error("Джерело швидкості «%s»: %s - швидкість вимкнено", spec, exc)
            self.speed = make_speed_provider("none")
        self.speed.start()
        # --- сигналізація ---
        self.alerts = AlertManager(enabled=cfg.alerts.sound)
        if cfg.output.gpio_buzzer >= 0:
            self.alerts.add_hook(GpioBuzzer(cfg.output.gpio_buzzer))
        # --- інтерфейс ---
        self.hud = Hud(cfg)
        self.hud.panel_refresh_s = 0.1 if self.gui else 0.0   # панелі оновлюємо 10 разів на секунду, відео щокадру
        if self.gui:
            self._open_window()
        # --- запис / сервер / UDP ---
        if cfg.output.log_csv or cfg.output.record_video:
            rd = Path(cfg.output.record_dir)
            if not rd.is_absolute():
                rd = PROJECT_ROOT / rd
            self.recorder = SessionRecorder(str(rd), cfg.output.log_csv, cfg.output.record_video,
                                            cfg.output.snapshot_on_event)
        if cfg.output.stream_port > 0:
            try:
                self.hub = StreamHub(cfg.output.stream_host, cfg.output.stream_port)
            except OSError as exc:
                log.error("HTTP-сервер не запущено (%s)", exc)
        if cfg.output.udp_status:
            try:
                host, _, port = cfg.output.udp_status.rpartition(":")
                self.udp_addr = (host or "127.0.0.1", int(port))
                self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            except (ValueError, OSError) as exc:
                log.error("UDP-статус вимкнено: %s", exc)
        # --- відео та модель ---
        if self.demo:
            plan = plan_demo()
            self._demo_drv = SyntheticDriver(PROFILES.get(self.demo_profile, PROFILES["european"]), plan, fps=30.0, seed=11)
            self._demo_t0 = time.monotonic()
            return True
        try:
            data, path = load_model_bytes()
            self.tracker = FaceTracker(cfg.processing, data)
            self.roi = FaceRoi(cfg.processing, data)
        except Exception as exc:
            log.error("Не вдалося ініціалізувати MediaPipe: %s", exc)
            print(f"\n[ПОМИЛКА] Не вдалося ініціалізувати MediaPipe: {exc}\n"
                  "Перевірте встановлення: pip install -r requirements.txt", file=sys.stderr)
            return False
        self.source = FrameSource(cfg.camera)
        if not self.source.open():
            msg = (f"Не вдалося відкрити відеоджерело «{cfg.camera.source}».\n"
                   "  • найпростіше: двічі клацніть connect_camera.bat - він сам знайде камеру й підкаже, що виправити;\n"
                   "  • перевірте, що камера підключена (для 4K - у синій порт USB 3.0) та не зайнята іншою програмою "
                   "(Zoom/Teams/браузер/«Камера»/OBS);\n"
                   "  • Windows: Параметри → Конфіденційність і безпека → Камера → дозволити класичним застосункам;\n"
                   "  • спробуйте інший номер камери: --source 1 ; перелік камер і телефонів: scan_cameras.bat ;\n"
                   "  • телефон: --source adb:8080 (USB-кабель) або --source ip:АДРЕСА:8080 (Wi-Fi), див. docs/CAMERAS.md ;\n"
                   "  • без камери можна запустити демонстрацію: run_demo.bat")
            try:
                from .sources import windows_camera_privacy
                ok_priv, why = windows_camera_privacy()
                if ok_priv is False:
                    msg = f"УВАГА: {why}! Вимкніть цю заборону (див. нижче).\n" + msg
            except Exception:  # noqa: BLE001
                pass
            log.error(msg)
            print("\n[ПОМИЛКА] " + msg, file=sys.stderr)
            return False
        return True

    def _open_window(self) -> None:
        title = self.cfg.ui.window_title
        _enable_dpi_awareness()
        try:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            w, h, pos = self.cfg.ui.window_w, self.cfg.ui.window_h, None
            wa = _work_area()
            if wa and self.cfg.ui.auto_size:
                # найбільше вікно 16:9, що влазить на екран разом із заголовком і панеллю завдань
                aw, ah = wa[2] - 40, wa[3] - 110
                w = int(max(960, min(aw, ah * 16 / 9, 2200)))
                h = int(w * 9 / 16)
                pos = (wa[0] + max(0, (wa[2] - w) // 2), wa[1] + 8)
            cv2.resizeWindow(title, w, h)
            if pos is not None:
                cv2.moveWindow(title, pos[0], pos[1])
            if self.fullscreen:
                cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            self.window_ok = True
        except cv2.error as exc:
            log.warning("Вікно OpenCV недоступне (%s) - перехід у безекранний режим. "
                        "Встановіть opencv-python (не headless).", exc)
            self.gui = False
            self.window_ok = False

    # --- допоміжне ---
    def _view_size(self) -> tuple:
        """Справжній розмір картинки у вікні. Інтерфейс малюємо саме під нього, тоді текст чіткий."""
        if self.window_ok:
            try:
                _x, _y, w, h = cv2.getWindowImageRect(self.cfg.ui.window_title)
                if w >= 320 and h >= 180:
                    return min(int(w), 3840), min(int(h), 2160)
            except Exception:  # noqa: BLE001
                pass
        return self.cfg.ui.window_w, self.cfg.ui.window_h

    def _tick_fps(self) -> None:
        now = time.perf_counter()
        dt = now - self._fps_t
        self._fps_t = now
        if dt > 0:
            inst = 1.0 / dt
            self.fps = inst if self.fps == 0.0 else 0.9 * self.fps + 0.1 * inst

    def _analyze(self, frame: np.ndarray, proc: np.ndarray, t: float) -> Observation:
        t0 = time.perf_counter()
        try:
            return self._analyze_inner(frame, proc, t)
        finally:
            self._perf["analyze"] += (time.perf_counter() - t0) * 1000.0

    def _analyze_inner(self, frame: np.ndarray, proc: np.ndarray, t: float) -> Observation:
        """Аналіз кадру. Якщо кадр великий (1080p, 4K), беремо вирізку з обличчям з повного кадру, так очі видно детальніше."""
        assert self.tracker is not None
        frame = ensure_bgr(frame)
        q = self.enhancer.analyze(proc)
        fh, fw = frame.shape[:2]
        if self.roi is not None and self.roi.wanted(frame):
            obs = self.roi.analyze(frame, proc, t, q, self.enhancer, self.tracker)
            obs.quality = q
            return obs
        obs = self.tracker.process(self.enhancer.enhance(proc, q), t, q)
        obs.src_wh = (fw, fh)
        return obs

    # зменшує кадр до max_w по ширині, пропорції зберігаються
    @staticmethod
    def _shrink(frame: np.ndarray, max_w: int) -> np.ndarray:
        frame = ensure_bgr(frame)
        fw = frame.shape[1]
        if fw <= max_w:
            return frame
        return cv2.resize(frame, (max_w, int(round(frame.shape[0] * max_w / fw))), interpolation=cv2.INTER_AREA)

    def _display_frame(self, base: np.ndarray, proc: np.ndarray) -> np.ndarray:
        """Кадр для показу: у вікно йде якомога чіткіший (до 1920 px), а для потоку й запису зменшений."""
        if not self.gui:
            return proc if proc.shape[1] >= 640 else ensure_bgr(base)
        return ensure_bgr(base)

    def _log_resolution(self, frame: np.ndarray) -> None:
        if self._res_logged:
            return
        self._res_logged = True
        h, w = frame.shape[:2]
        want = (self.cfg.camera.width, self.cfg.camera.height)
        msg = f"Роздільність відео: {w}x{h} ({res_label(w, h)})"
        if self.source is not None and not self.source.is_file and want[0] > 1280 and w < 0.9 * want[0]:
            msg += f" - запитано {want[0]}x{want[1]}, але камера цього не віддає"
            print("[УВАГА] " + msg, file=sys.stderr)
        log.info(msg)

    # кадр для нейромережі: 640 px по ширині вистачає, а рахується набагато швидше
    def _prepare(self, frame: np.ndarray) -> np.ndarray:
        return self._shrink(frame, self.cfg.processing.process_width)

    # події пишемо в журнал; на тяжких (мікросон, сон, інцидент) ще й знімок, але не частіше ніж раз на 5 с
    def _handle_events(self, st: EngineState, display: Optional[np.ndarray]) -> None:
        rec = self.recorder
        for ev in st.events:
            if rec:
                rec.log_event(ev)
            if ev.severity >= 3 and ev.kind in ("microsleep", "sleep", "incident", "face_lost_alarm"):
                now = time.monotonic()
                if rec and display is not None and now - self._last_event_snapshot > 5.0:
                    self._last_event_snapshot = now
                    rec.snapshot(display, ev.kind)
                if self.hub:
                    self.hub.events.appendleft({"t": round(ev.t, 1), "kind": ev.kind, **{k: v for k, v in ev.data.items()
                                                if k not in ("chronology", "features")}})

    def _sound(self, st: EngineState) -> None:
        """Звук вмикається одразу після аналізу кадру, ще до малювання інтерфейсу (менша затримка тривоги)."""
        if self.alerts:
            if st.alert_level < 3:
                self.alerts.cancel(3)       # очі відкрились, гучний сигнал одразу зупиняємо
            if st.alert_level > 0:
                self.alerts.trigger(st.alert_level, st.alert_reason)

    # статус у JSON для HTTP-сервера та UDP
    def _status_dict(self, st: EngineState, sp: SpeedReading) -> Dict[str, Any]:
        return {
            "app": f"{__app_name__} {__version__}", "t": round(st.t, 2), "face": st.face,
            "calibrating": st.calibrating, "calibrated": st.calibrated,
            "stage": int(st.stage), "stage_name": STAGE_NAMES_EN[int(st.stage)], "score": round(st.score, 1),
            "perclos": round(st.perclos, 4), "blink_rate": round(st.blink_rate, 1),
            "blink_dur_ms": round(st.blink_dur * 1000.0, 0), "yawns": st.yawns, "nods": st.nods,
            "microsleeps": st.microsleeps, "eyes_closed": st.eyes_closed, "closure_s": round(st.closure_s, 2),
            "alert_level": st.alert_level, "alert_reason": st.alert_reason,
            "speed_kmh": None if sp.kmh is None else round(sp.kmh, 1), "speed_source": sp.source,
            "eta_critical_s": st.eta_critical_s, "fps": round(self.fps, 1),
        }

    def _publish(self, st: EngineState, sp: SpeedReading, display: Optional[np.ndarray]) -> None:
        now = time.monotonic()
        status = None
        if self.hub:
            status = self._status_dict(st, sp)
            self.hub.status = status
            if display is not None:
                self.hub.publish(display)
        if self.udp and self.udp_addr and now - self._last_udp >= 1.0:
            self._last_udp = now
            try:
                payload = json.dumps(status or self._status_dict(st, sp)).encode("utf-8")
                self.udp.sendto(payload, self.udp_addr)
            except OSError:
                pass

    # --- клавіші ---
    def _handle_key(self, key: int, display: Optional[np.ndarray]) -> None:
        if key < 0:
            return
        k = key & 0xFF
        ch = chr(k).lower() if 32 <= k < 127 else ""
        if k == 27 or ch == "q":
            self.stop = True
        elif ch == "c" and self.engine:
            self.engine.start_calibration(self.last_state.t or time.monotonic())
        elif ch == "m" and self.alerts:
            self.alerts.toggle_mute()
        elif ch == "f":
            self.fullscreen = not self.fullscreen
            try:
                cv2.setWindowProperty(self.cfg.ui.window_title, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
            except cv2.error:
                pass
        elif ch == "s" and display is not None:
            rd = Path(self.cfg.output.record_dir)
            rd = rd if rd.is_absolute() else PROJECT_ROOT / rd
            try:
                rd.mkdir(parents=True, exist_ok=True)
                path = rd / f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(path), display)
                log.info("Знімок збережено: %s", path)
            except OSError as exc:
                log.warning("Не вдалося зберегти знімок: %s", exc)
        elif ch == "h" and self.hud:
            self.hud.show_mesh = not self.hud.show_mesh
        elif ch == "l" and self.hud:
            self.hud.toggle_lang()
        elif ch in ("p", " "):
            self.paused = not self.paused
        elif ch in ("+", "=") and isinstance(self.speed, ManualSpeed):
            self.speed.adjust(+5)
        elif ch in ("-", "_") and isinstance(self.speed, ManualSpeed):
            self.speed.adjust(-5)
        elif ch == "r" and self.engine:
            self.engine.reset_session()
        elif ch == "t" and self.hud:
            self.hud.toggle_theme()
        elif ch == "n" and self.source:
            self.source.request_switch()

    # --- один крок обробки ---
    def _update(self, obs: Observation) -> Tuple[EngineState, SpeedReading, Dict[str, Any]]:
        """Аналіз втоми для кадру і одразу звук, якщо треба."""
        assert self.engine and self.speed
        sp = self.speed.read()
        st = self.engine.update(obs, sp.kmh)  # вся оцінка втоми, див. fatigue.py
        self.last_state = st
        self.frames += 1
        self._sound(st)
        face_px = 0
        if obs.face and obs.pts is not None and obs.frame_wh[0] > 0 and obs.src_wh[0] > 0:
            # ширина обличчя в пікселях камери (до зменшення кадру), за нею видно, чи вистачає деталей
            xs = obs.pts[geo.FACE_OVAL, 0]
            face_px = int(round(float(xs.max() - xs.min()) * obs.src_wh[0] / obs.frame_wh[0]))
        info = {"fps": self.fps, "demo": self.demo, "paused": self.paused, "face_px": face_px,
                "muted": bool(self.alerts and self.alerts.muted),
                "source": (self.source.name if self.source else "simulation"),
                "quality": obs.quality.label() if obs.quality else "",
                "res": res_label(*obs.src_wh) if obs.src_wh[0] else "",
                "roi": bool(obs.roi)}
        return st, sp, info

    def _render(self, frame_disp: np.ndarray, obs: Observation, st: EngineState, sp: SpeedReading,
                info: Dict[str, Any], size: Optional[tuple]) -> Optional[np.ndarray]:
        assert self.hud
        t0 = time.perf_counter()
        display: Optional[np.ndarray] = None
        if self.gui:
            display = self.hud.render(frame_disp, obs, st, sp, info, size=size)
        elif self.hub is not None or (self.recorder is not None and self.cfg.output.record_video):
            display = self.hud.render_compact(frame_disp, st, sp)
        elif self.recorder is not None and any(e.severity >= 3 for e in st.events):
            display = self.hud.render_compact(frame_disp, st, sp)   # знімок для події
        self._perf["render"] += (time.perf_counter() - t0) * 1000.0
        return display

    def _post(self, st: EngineState, sp: SpeedReading, display: Optional[np.ndarray]) -> None:
        self._handle_events(st, display)
        if self.recorder:
            self.recorder.log_state(st, sp.kmh)
            if display is not None:
                self.recorder.write_video(display, max(5.0, min(30.0, self.fps or 20.0)))
        self._publish(st, sp, display)
        self._perf_report()

    def _step(self, frame_disp: np.ndarray, obs: Observation) -> Optional[np.ndarray]:
        st, sp, info = self._update(obs)
        display = self._render(frame_disp, obs, st, sp, info, self._view_size() if self.gui else None)
        self._post(st, sp, display)
        return display

    def _perf_report(self) -> None:
        """Раз на 30 с: скільки кадрів дає камера, скільки встигає обробити програма і що забирає час."""
        self._perf["n"] += 1
        now = time.monotonic()
        dt = now - self._perf_t
        if dt < 30.0:
            return
        n = max(1.0, self._perf["n"])
        src_total = self.source.frames_total if self.source else 0
        cam_fps = (src_total - self._perf_src0) / dt if src_total else 0.0
        proc_fps = (self.frames - self._perf_frames0) / dt
        log.info("Продуктивність: камера %.1f к/с, обробка %.1f к/с; аналіз %.1f мс, інтерфейс %.1f мс на кадр%s",
                 cam_fps, proc_fps, self._perf["analyze"] / n, self._perf["render"] / n,
                 " (паралельно)" if self._render_pool is not None else "")
        self._perf = {"analyze": 0.0, "render": 0.0, "n": 0.0}
        self._perf_t, self._perf_frames0, self._perf_src0 = now, self.frames, src_total

    def _show(self, display: Optional[np.ndarray]) -> None:
        if self.gui and self.window_ok and display is not None:
            try:
                cv2.imshow(self.cfg.ui.window_title, display)
                key = cv2.waitKey(1)
                self._handle_key(key, display)
                if cv2.getWindowProperty(self.cfg.ui.window_title, cv2.WND_PROP_VISIBLE) < 1:
                    self.stop = True
            except cv2.error as exc:
                log.warning("Помилка відображення: %s - безекранний режим", exc)
                self.gui = False

    # --- цикли ---
    def run(self) -> int:
        def _sig(*_a: Any) -> None:
            self.stop = True
        for s in ("SIGINT", "SIGTERM", "SIGBREAK"):
            if hasattr(signal, s):
                try:
                    signal.signal(getattr(signal, s), _sig)
                except (ValueError, OSError):
                    pass
        if not self.setup():
            self.shutdown()
            return 2
        log.info("%s %s запущено (%s)", __app_name__, __version__, "демо" if self.demo else "камера")
        code = 0
        try:
            if self.demo:
                self._loop_demo()
            else:
                self._loop_live()
        except KeyboardInterrupt:
            pass
        except Exception:
            log.exception("Критична помилка в головному циклі")
            code = 1
        finally:
            self.shutdown()
        return code

    def _loop_live(self) -> None:
        assert self.source and self.tracker and self.hud
        min_dt = 1.0 / self.max_fps if self.max_fps > 0 else 0.0
        waiting_since = time.monotonic()
        last_display: Optional[np.ndarray] = None
        # Конвеєр: поки окремий потік малює інтерфейс для кадру N, основний потік уже читає й аналізує кадр N+1.
        # MediaPipe, OpenCV і Pillow відпускають GIL, тому на 2+ ядрах це справді працює паралельно.
        # Показ (imshow) і клавіші лишаються в основному потоці, бо так вимагає вікно OpenCV у Windows.
        pending: Optional[Tuple[Future, EngineState, SpeedReading]] = None
        if self.gui and self.window_ok and self.parallel_render:
            self._render_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hud")

        def finish() -> Optional[np.ndarray]:
            nonlocal pending, last_display
            if pending is None:
                return None
            fut, pst, psp = pending
            pending = None
            try:
                disp = fut.result()
            except Exception:  # noqa: BLE001
                log.exception("Помилка малювання інтерфейсу")
                disp = None
            self._post(pst, psp, disp)
            last_display = disp
            self._show(disp)
            return disp

        while not self.stop:
            t_loop = time.perf_counter()
            item = self.source.read(timeout=0.5)
            if item is None:
                finish()
                if self.source.eof:
                    log.info("Кінець відеофайлу")
                    break
                # кадрів немає: показуємо екран очікування, щоб вікно не виглядало зависшим
                if self.gui and self.window_ok:
                    st = EngineState()
                    img = self.hud.render(None, None, st, SpeedReading(), {"fps": 0.0, "source": self.source.name})
                    self._show(img)
                if time.monotonic() - waiting_since > 3.0 and self.engine:
                    st = self.last_state
                    if st.calibrating is False and self.alerts and self.source.live_fail:
                        self.alerts.trigger(2, "no_video")
                continue
            waiting_since = time.monotonic()
            frame, t = item
            if self.paused:
                finish()
                self._show(last_display)
                time.sleep(0.03)
                continue
            self._tick_fps()
            base = self._shrink(frame, 1920) if self.gui else frame     # 4K зменшуємо до 1920 один раз, і для показу, і для аналізу
            proc = self._prepare(base)
            obs = self._analyze(frame, proc, t)
            self._log_resolution(frame)
            if self._render_pool is not None:
                st, sp, info = self._update(obs)                 # аналіз і звук, не чекаючи малювання
                size = self._view_size()
                finish()                                          # показати попередній кадр
                pending = (self._render_pool.submit(self._render, self._display_frame(base, proc), obs, st, sp,
                                                    info, size), st, sp)
            else:
                display = self._step(self._display_frame(base, proc), obs)
                last_display = display
                self._show(display)
            if self.selftest_frames and self.frames >= self.selftest_frames:
                break
            if min_dt:
                spent = time.perf_counter() - t_loop
                if spent < min_dt:
                    time.sleep(min_dt - spent)
        finish()
        if self._render_pool is not None:
            self._render_pool.shutdown(wait=True)
            self._render_pool = None

    def _loop_demo(self) -> None:
        assert self._demo_drv is not None and self.hud
        drv = self._demo_drv
        last: Optional[Observation] = None
        last_display: Optional[np.ndarray] = None
        while not self.stop:
            now = time.monotonic() - self._demo_t0
            self._clock[0] = now
            if self.paused:
                self._show(last_display)
                time.sleep(0.03)
                self._demo_t0 += 0.03
                continue
            stepped = False
            while drv.t < now and drv.t < drv.plan.duration:
                last = drv.step()
                stepped = True
            if drv.t >= drv.plan.duration:   # сценарій закінчився, починаємо спочатку
                self._demo_drv = drv = SyntheticDriver(drv.m, drv.plan, fps=30.0, seed=int(time.time()) % 1000)
                self._demo_t0 = time.monotonic()
                assert self.engine
                self.engine.reset_session()
                self.engine.profile.calibrated = False
                self.engine.start_calibration(0.0)
                continue
            if last is None or not stepped:
                self._show(None)
                if self.gui and self.window_ok:
                    key = cv2.waitKey(5)
                    self._handle_key(key, last_display)
                else:
                    time.sleep(0.005)
                continue
            self._tick_fps()
            frame = draw_avatar(640, 360, last, last.t)
            display = self._step(frame, last)
            last_display = display
            self._show(display)
            if self.selftest_frames and self.frames >= self.selftest_frames:
                break

    # --- завершення ---
    def shutdown(self) -> None:
        summary: Dict[str, Any] = {}
        try:
            if self.engine:
                summary = self.engine.summary()
        except Exception:
            pass
        for fn in (
            lambda: self.source.release() if self.source else None,
            lambda: self.tracker.close() if self.tracker else None,
            lambda: self.roi.close() if self.roi else None,
            lambda: self.speed.stop() if self.speed else None,
            lambda: self.alerts.close() if self.alerts else None,
            lambda: self.hub.close() if self.hub else None,
            lambda: self.recorder.close(summary) if self.recorder else None,
            lambda: cv2.destroyAllWindows() if self.window_ok else None,
        ):
            try:
                fn()
            except Exception as exc:  # одна помилка при закритті не повинна зупинити решту
                log.debug("shutdown: %s", exc)
        if summary:
            tot = summary.get("totals", {})
            log.info("Підсумок: кадрів=%d, кліпань=%s, довгих=%s, мікросонів=%s, позіхань=%s, кивків=%s, макс. індекс=%.0f",
                     self.frames, tot.get("blinks"), tot.get("long_blinks"), tot.get("microsleeps"),
                     tot.get("yawns"), tot.get("nods"), float(summary.get("max_score", 0.0)))
