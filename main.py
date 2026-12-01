#!/usr/bin/env python3
"""DriverGuard: виявлення ознак втоми водія за відеозображенням обличчя.

Приклади:
  python main.py                       # вебкамера, графічний інтерфейс
  python main.py --demo                # демонстрація без камери (симуляція водія)
  python main.py --source video.mp4    # аналіз відеозапису
  python main.py --speed gps:COM5      # швидкість із GPS-приймача
  python main.py --speed obd:COM6      # швидкість з OBD-II (ELM327)
  python main.py --source 1            # інша USB-камера (перелік: --scan-cameras)
  python main.py --source adb:8080     # телефон по USB-кабелю (застосунок IP Webcam + adb)
  python main.py --source ip:192.168.0.15:8080   # телефон по Wi-Fi
  python main.py --headless --stream 8080 --source rtsp://...   # без екрана, як на Raspberry Pi
  python main.py --selftest            # перевірка встановлення
"""
from __future__ import annotations

import argparse
import logging
import logging.handlers
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")   # швидше відкриття камер у Windows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="DriverGuard", description="Виявлення ознак втоми водія (OpenCV + MediaPipe)",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    g = p.add_argument_group("відеопотік")
    g.add_argument("--source", "-s", help="auto | N | usb:N | phone | ip:АДРЕСА[:ПОРТ] | adb[:ПОРТ] | http://…/video | rtsp://… | відеофайл | GStreamer")
    g.add_argument("--res", metavar="РОЗДІЛЬНІСТЬ", help="роздільність камери: 4k | 1440p | 1080p | 720p | 1920x1080")
    g.add_argument("--4k", dest="uhd", action="store_true", help="камера 4K (3840x2160), те саме що --res 4k")
    g.add_argument("--width", type=int, help="ширина кадру камери")
    g.add_argument("--height", type=int, help="висота кадру камери")
    g.add_argument("--fps", type=int, help="бажаний FPS камери")
    g.add_argument("--mirror", action="store_true", help="дзеркальне відображення")
    g.add_argument("--loop", action="store_true", help="зациклити відеофайл")
    g.add_argument("--no-realtime", action="store_true", help="обробляти файл максимально швидко")
    g.add_argument("--max-fps", type=float, default=0.0, help="обмеження частоти обробки (економія CPU)")
    g = p.add_argument_group("режими")
    g.add_argument("--demo", action="store_true", help="демонстрація без камери (симуляція водія)")
    g.add_argument("--demo-driver", default="european", help="профіль зовнішності в демо: european|narrow_eyes|wide_eyes|glasses|low_light")
    g.add_argument("--headless", action="store_true", help="без вікна (камера/Raspberry Pi/сервер)")
    g.add_argument("--profile", choices=["lite", "balanced", "quality"], help="профіль продуктивності")
    g.add_argument("--selftest", action="store_true", help="самоперевірка встановлення та вихід")
    g.add_argument("--connect-camera", action="store_true",
                   help="майстер підключення камери: знайде, перевірить, запам'ятає, підкаже що виправити")
    g.add_argument("--no-preview", action="store_true", help="майстер без показу вікна з картинкою")
    g.add_argument("--list-cameras", "--scan-cameras", dest="list_cameras", action="store_true",
                   help="знайти USB-камери та телефони (ADB / порти) і підказати --source")
    g = p.add_argument_group("швидкість автомобіля")
    g.add_argument("--speed", help="sim | manual | none | gps:COM5[:9600] | udp:10110 | tcp:host:port | gpsd | obd:COM6[:38400] | csv:file | flow:video")
    g.add_argument("--limit", type=float, help="ліміт швидкості, км/год (підсвітка перевищення)")
    g.add_argument("--mph", action="store_true", help="показувати милі/год")
    g = p.add_argument_group("користувач і калібрування")
    g.add_argument("--user", default=None, help="ім'я профілю водія")
    g.add_argument("--reuse-profile", action="store_true", help="використати збережений профіль без калібрування")
    g.add_argument("--no-calibrate", action="store_true", help="не калібрувати на старті (використати збережений/типовий профіль)")
    g = p.add_argument_group("виведення")
    g.add_argument("--stream", type=int, default=0, metavar="PORT", help="HTTP-сервер: MJPEG /stream та JSON /status")
    g.add_argument("--stream-host", default=None, help="адреса прослуховування (за замовчуванням 0.0.0.0)")
    g.add_argument("--udp-status", default=None, metavar="HOST:PORT", help="надсилати JSON-статус по UDP щосекунди")
    g.add_argument("--gpio", type=int, default=-1, metavar="PIN", help="GPIO-зумер (Raspberry Pi)")
    g.add_argument("--record", action="store_true", help="записувати відео сеансу")
    g.add_argument("--no-log", action="store_true", help="не писати CSV/події")
    g.add_argument("--no-sound", action="store_true", help="вимкнути звук")
    g.add_argument("--lang", choices=["uk", "en"], help="мова інтерфейсу")
    g.add_argument("--fullscreen", action="store_true", help="повноекранний режим")
    g = p.add_argument_group("конфігурація")
    g.add_argument("--config", "-c", default=str(ROOT / "config.json"), help="шлях до config.json")
    g.add_argument("--save-config", metavar="FILE", help="зберегти поточну конфігурацію й вийти")
    g.add_argument("-v", "--verbose", action="store_true", help="докладний журнал")
    return p


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(sh)
    try:
        (ROOT / "logs").mkdir(exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(ROOT / "logs" / "driverguard.log", maxBytes=1_000_000,
                                                  backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError:
        pass


def list_cameras() -> int:
    from driverguard.sources import scan_report
    return scan_report()


def selftest() -> int:
    """Самоперевірка: бібліотеки, модель MediaPipe, рушій, інтерфейс і звук (без відтворення)."""
    import time
    import numpy as np
    ok_all = True

    def check(name: str, fn):
        nonlocal ok_all
        t0 = time.perf_counter()
        try:
            res = fn()
            print(f"  [ OK ] {name}" + (f" - {res}" if res else "") + f"  ({(time.perf_counter() - t0) * 1000:.0f} мс)")
        except Exception as exc:  # noqa: BLE001
            ok_all = False
            print(f"  [FAIL] {name}: {exc}")

    print(f"Python {sys.version.split()[0]} · {sys.platform}")
    import cv2
    check("OpenCV", lambda: cv2.__version__)
    check("NumPy", lambda: np.__version__)
    check("Pillow", lambda: __import__("PIL").__version__)
    check("MediaPipe", lambda: __import__("mediapipe").__version__)
    from driverguard.config import Config
    from driverguard.models import load_model_bytes
    from driverguard.tracker import FaceTracker
    holder = {}

    def _tracker():
        data, path = load_model_bytes()
        holder["tr"] = FaceTracker(Config().processing, data)
        return path.name

    check("Модель Face Landmarker", _tracker)

    def _infer():
        img = np.full((360, 640, 3), 90, np.uint8)
        obs = holder["tr"].process(img, 0.0)
        return f"обробка кадру {obs.infer_ms:.0f} мс (обличчя в порожньому кадрі: {obs.face})"

    if "tr" in holder:
        check("Інференс", _infer)
    from driverguard.fatigue import FatigueEngine
    from driverguard.hud import Hud
    from driverguard.simulate import PROFILES, SyntheticDriver, draw_avatar, plan_alert
    from driverguard.speed import SimulatedSpeed

    def _engine():
        eng = FatigueEngine(Config())
        drv = SyntheticDriver(PROFILES["european"], plan_alert(25), fps=30, seed=1)
        st = None
        for o in drv.stream():
            st = eng.update(o, 60.0)
        return f"калібрування={'так' if st.calibrated else 'ні'}, індекс={st.score:.0f}"

    check("Рушій оцінки втоми", _engine)

    def _hud():
        cfg = Config()
        hud = Hud(cfg)
        eng = FatigueEngine(cfg)
        drv = SyntheticDriver(PROFILES["european"], plan_alert(3), fps=30, seed=1)
        for o in drv.stream():
            st = eng.update(o, 50.0)
        img = hud.render(draw_avatar(640, 360, o, 0), o, st, SimulatedSpeed().read(), {})
        return f"{img.shape[1]}x{img.shape[0]}, шрифт: {'TTF' if hud.fonts.ok else 'запасний (без кирилиці)'}"

    check("Інтерфейс (HUD)", _hud)
    if "tr" in holder:
        holder["tr"].close()
    print("\nРезультат:", "УСЕ ГОТОВО ✔" if ok_all else "є помилки ✘ (див. вище)")
    return 0 if ok_all else 1


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):      # кирилиця й значки не повинні ламати вивід у консолі Windows
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    if args.list_cameras:
        return list_cameras()
    if args.connect_camera:
        from driverguard.camera_setup import run as connect_camera
        return connect_camera(args.config, preview=not args.no_preview)
    if args.selftest:
        return selftest()

    from driverguard.config import apply_profile, load_config, save_config
    cfg = load_config(args.config)
    if args.source is not None:
        cfg.camera.source = args.source
    if getattr(args, "uhd", False):
        args.res = "4k"
    if getattr(args, "res", None):
        from driverguard.sources import parse_resolution
        try:
            cfg.camera.width, cfg.camera.height = parse_resolution(args.res)
        except ValueError as exc:
            print(f"[ПОМИЛКА] {exc}", file=sys.stderr)
            return 2
    if args.width:
        cfg.camera.width = args.width
    if args.height:
        cfg.camera.height = args.height
    if args.fps:
        cfg.camera.fps = args.fps
    if args.mirror:
        cfg.camera.mirror = True
    if args.loop:
        cfg.camera.loop_file = True
    if args.no_realtime:
        cfg.camera.realtime_file = False
    if args.profile:
        cfg.processing.profile = args.profile
    if args.headless:
        cfg.output.headless = True
    if args.speed:
        cfg.speed.source = args.speed
    if args.limit is not None:
        cfg.speed.limit_kmh = args.limit
    if args.mph:
        cfg.speed.unit = "mph"
    if args.user:
        cfg.calibration.profile_name = args.user
    if args.no_calibrate:
        cfg.calibration.auto_start = False
    if args.stream:
        cfg.output.stream_port = args.stream
    if args.stream_host:
        cfg.output.stream_host = args.stream_host
    if args.udp_status:
        cfg.output.udp_status = args.udp_status
    if args.gpio >= 0:
        cfg.output.gpio_buzzer = args.gpio
    if args.record:
        cfg.output.record_video = True
    if args.no_log:
        cfg.output.log_csv = False
    if args.no_sound:
        cfg.alerts.sound = False
    if args.lang:
        cfg.ui.lang = args.lang
    if args.fullscreen:
        cfg.ui.fullscreen = True
    apply_profile(cfg)
    if args.save_config:
        save_config(cfg, args.save_config)
        print("Конфігурацію збережено:", args.save_config)
        return 0

    from driverguard.app import App
    app = App(cfg, demo=args.demo, max_fps=args.max_fps, demo_profile=args.demo_driver,
              reuse_profile=args.reuse_profile or args.no_calibrate)
    code = app.run()
    # Тихе завершення: деструктори MediaPipe можуть надрукувати зайві попередження, коли інтерпретатор закривається
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(code)


if __name__ == "__main__":
    sys.exit(main())
