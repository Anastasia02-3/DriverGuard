"""Підключення до камер: USB-вебкамера (за номером), телефон (Wi-Fi, USB-кабель через ADB, USB-модем),
IP-камера (HTTP-MJPEG, RTSP).

Що можна передати в --source:
  auto                  найкраща з підключених USB-камер
  0, 1, usb:1           USB-камера за номером
  phone                 телефон: пробує ADB-порти (USB-кабель) і типові адреси USB-модему
  phone:192.168.0.15    телефон по Wi-Fi (застосунки IP Webcam, DroidCam тощо)
  ip:192.168.0.15:8080  те саме з портом
  adb[:8080]            телефон по USB-кабелю: програма виконує `adb forward` і читає localhost
  http://host:port/video, rtsp://host/stream   пряма адреса потоку
  шлях до відеофайлу, GStreamer-конвеєр

Мережеву частину зроблено на звичайному сокеті з власним розбором MJPEG, тому вона не залежить від того,
з яким FFmpeg зібраний OpenCV.
"""
from __future__ import annotations

import base64
import http.client
import logging
import os
import platform
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Типові порти застосунків-камер для телефона.
PHONE_HTTP_PORTS = (8080, 4747, 8081, 8554)
PHONE_PATHS = {
    8080: ("/video", "/videofeed", "/shot.jpg"),        # IP Webcam (Android)
    4747: ("/video", "/mjpegfeed?640x480", "/video?640x480"),  # DroidCam
    8081: ("/video", "/", "/stream"),
    8554: ("/live", "/"),                                # RTSP-застосунки
}
GENERIC_PATHS = ("/video", "/videofeed", "/mjpegfeed", "/mjpeg", "/stream", "/", "/shot.jpg", "/snapshot.jpg", "/photo.jpg")
# Адреси телефона при USB-модемі: Android (RNDIS) та iPhone (Personal Hotspot).
TETHER_HOSTS = ("192.168.42.129", "192.168.43.1", "172.20.10.1", "192.168.44.1")


# --- допоміжне ---
def port_open(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def find_adb() -> Optional[str]:
    """Шукає adb.exe/adb у PATH та в типових каталогах Android SDK."""
    exe = shutil.which("adb")
    if exe:
        return exe
    names = ["adb.exe"] if platform.system() == "Windows" else ["adb"]
    roots: List[str] = []
    for var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        if os.environ.get(var):
            roots.append(os.path.join(os.environ[var], "platform-tools"))
    if platform.system() == "Windows":
        local = os.environ.get("LOCALAPPDATA", "")
        roots += [os.path.join(local, "Android", "Sdk", "platform-tools"),
                  r"C:\platform-tools", r"C:\adb", r"C:\Program Files (x86)\Android\android-sdk\platform-tools",
                  os.path.join(os.path.expanduser("~"), "platform-tools"),
                  os.path.join(os.path.expanduser("~"), "Downloads", "platform-tools"),
                  r"D:\platform-tools"]
    for r in roots:
        for n in names:
            p = os.path.join(r, n)
            if os.path.isfile(p):
                return p
    return None


def _run(cmd: List[str], timeout: float = 8.0) -> Tuple[int, str]:
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=flags)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)


def adb_devices() -> List[str]:
    """Серійні номери підключених і авторизованих Android-пристроїв."""
    adb = find_adb()
    if not adb:
        return []
    code, out = _run([adb, "devices"])
    devs = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            devs.append(parts[0])
    return devs


def adb_forward(port: int) -> Tuple[bool, str]:
    """`adb forward tcp:PORT tcp:PORT`: порт телефона стає доступним на localhost через USB-кабель."""
    adb = find_adb()
    if not adb:
        return False, ("adb не знайдено. Встановіть Android platform-tools "
                       "(https://developer.android.com/tools/releases/platform-tools), додайте у PATH.")
    code, out = _run([adb, "start-server"], 15.0)
    devs = adb_devices()
    if not devs:
        return False, ("Телефон не знайдено: підключіть кабель, увімкніть «Налагодження USB» "
                       "(Параметри розробника) і підтвердіть дозвіл на телефоні.")
    code, out = _run([adb, "forward", f"tcp:{port}", f"tcp:{port}"])
    if code != 0:
        return False, f"adb forward не виконано: {out.strip()}"
    return True, f"adb forward tcp:{port} → телефон {devs[0]}"


# --- MJPEG по HTTP ---
class MjpegReader:
    """Спрощена заміна cv2.VideoCapture для HTTP-MJPEG (multipart) і окремих JPEG-знімків."""

    def __init__(self, url: str, timeout: float = 4.0) -> None:
        self.url = url
        self.timeout = timeout
        self._resp = None
        self._buf = bytearray()
        self._snapshot = False
        self._opened = False
        self._w = 0
        self._h = 0
        self._last_snap = 0.0

    # --- запит
    def _request(self) -> urllib.request.Request:
        parts = urlsplit(self.url)
        netloc = parts.hostname or ""
        if parts.port:
            netloc += f":{parts.port}"
        clean = parts._replace(netloc=netloc).geturl()
        req = urllib.request.Request(clean, headers={"User-Agent": "DriverGuard/1.0", "Accept": "*/*",
                                                     "Connection": "keep-alive"})
        if parts.username:
            cred = f"{unquote(parts.username)}:{unquote(parts.password or '')}".encode()
            req.add_header("Authorization", "Basic " + base64.b64encode(cred).decode())
        return req

    def open(self) -> bool:
        try:
            self._resp = urllib.request.urlopen(self._request(), timeout=self.timeout)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            log.debug("MJPEG: %s -> %s", self.url, exc)
            return False
        ctype = (self._resp.headers.get("Content-Type") or "").lower()
        if ctype.startswith("image/jpeg") or self.url.lower().split("?")[0].endswith((".jpg", ".jpeg")):
            self._snapshot = True
        elif "html" in ctype or "text/" in ctype or "json" in ctype:
            self.release()
            return False
        ok, fr = self.read()
        if not ok:
            self.release()
            return False
        self._opened = True
        return True

    # --- читання
    def isOpened(self) -> bool:  # noqa: N802
        return self._opened and (self._snapshot or self._resp is not None)

    def read(self):
        try:
            return self._read_snapshot() if self._snapshot else self._read_stream()
        except (OSError, urllib.error.URLError, ValueError, http.client.HTTPException):
            return False, None

    def _decode(self, data: bytes):
        arr = np.frombuffer(data, np.uint8)
        fr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if fr is not None and fr.size:
            self._h, self._w = fr.shape[:2]
            return True, fr
        return False, None

    def _read_stream(self):
        assert self._resp is not None
        deadline = time.monotonic() + self.timeout
        buf = self._buf
        while time.monotonic() < deadline:
            a = buf.find(b"\xff\xd8")
            if a >= 0:
                # шукаємо кінець кадру (маркер EOI); якщо JPEG не розібрався, пробуємо наступний маркер
                b = buf.find(b"\xff\xd9", a + 2)
                while b >= 0:
                    chunk = bytes(buf[a:b + 2])
                    ok, fr = self._decode(chunk)
                    if ok:
                        del buf[:b + 2]
                        # якщо накопичилось кілька кадрів, беремо найсвіжіший
                        if len(buf) > 200_000:
                            del buf[:-100_000]
                        return True, fr
                    b = buf.find(b"\xff\xd9", b + 2)
                if a > 0:
                    del buf[:a]
            elif len(buf) > 1_000_000:
                buf.clear()
            data = self._resp.read1(65536) if hasattr(self._resp, "read1") else self._resp.read(4096)
            if not data:
                return False, None
            buf += data
        return False, None

    def _read_snapshot(self):
        # обмежуємо частоту, щоб не навантажувати телефон
        wait = 0.04 - (time.monotonic() - self._last_snap)
        if wait > 0:
            time.sleep(wait)
        self._last_snap = time.monotonic()
        with urllib.request.urlopen(self._request(), timeout=self.timeout) as r:
            data = r.read()
        return self._decode(data)

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._w)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._h)
        return 0.0

    def set(self, prop: int, value: float) -> bool:  # noqa: A003
        return False

    def release(self) -> None:
        self._opened = False
        try:
            if self._resp is not None:
                self._resp.close()
        except Exception:  # noqa: BLE001
            pass
        self._resp = None
        self._buf.clear()


# --- USB-камери ---
_BACKENDS = {
    "Windows": [("DSHOW", getattr(cv2, "CAP_DSHOW", 700)), ("MSMF", getattr(cv2, "CAP_MSMF", 1400))],
    "Linux": [("V4L2", getattr(cv2, "CAP_V4L2", 200))],
}


def usb_backends() -> List[Tuple[str, int]]:
    return _BACKENDS.get(platform.system(), []) + [("ANY", cv2.CAP_ANY)]


# Типові роздільності, які пробуємо від більшої до меншої
RES_LADDER: List[Tuple[int, int]] = [(3840, 2160), (2560, 1440), (1920, 1080), (1280, 720), (640, 480)]
RES_NAMES = {
    "4k": (3840, 2160), "uhd": (3840, 2160), "2160p": (3840, 2160),
    "2k": (2560, 1440), "qhd": (2560, 1440), "1440p": (2560, 1440),
    "fhd": (1920, 1080), "fullhd": (1920, 1080), "1080p": (1920, 1080),
    "hd": (1280, 720), "720p": (1280, 720), "vga": (640, 480), "480p": (640, 480),
}


def parse_resolution(text: str) -> Tuple[int, int]:
    """Перетворює '4k', '1080p' чи '2560x1440' на (ширина, висота)."""
    t = str(text).strip().lower().replace(" ", "").replace("×", "x").replace("*", "x")
    if t in RES_NAMES:
        return RES_NAMES[t]
    if "x" in t:
        a, _, b = t.partition("x")
        if a.isdigit() and b.isdigit() and int(a) >= 160 and int(b) >= 120:
            return int(a), int(b)
    raise ValueError(f"Невідома роздільність «{text}». Приклади: 4k, 1440p, 1080p, 720p або 1920x1080")


def res_label(w: int, h: int) -> str:
    """Короткий підпис роздільності для інтерфейсу."""
    if w >= 3600:
        return "4K"
    if w >= 2400:
        return "2K"
    if w >= 1800:
        return "Full HD"
    if w >= 1200:
        return "HD"
    return f"{w}×{h}"


def _set_mode(cap: cv2.VideoCapture, width: int, height: int, fps: int, fourcc_first: bool = True) -> None:
    """Просить у камери режим. Формат MJPG, бо майже всі USB-камери віддають 4K і 1080p тільки стисненими.
    Деякі камери приймають налаштування лише в іншому порядку (спершу розмір, потім формат), тому порядок можна змінити.
    """
    try:
        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        if fourcc_first:
            cap.set(cv2.CAP_PROP_FOURCC, mjpg)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not fourcc_first:
            cap.set(cv2.CAP_PROP_FOURCC, mjpg)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:  # noqa: BLE001
        pass


def _read_ok(cap: cv2.VideoCapture, tries: int):
    fr = None
    for _ in range(tries):  # перші кадри деяких камер порожні
        ok, fr = cap.read()
        if ok and fr is not None and fr.size:
            return fr
        time.sleep(0.05)
    return None


def frame_stats(fr: np.ndarray) -> Tuple[bool, float]:
    """Повертає (чи кадр сірий, середня яскравість). Сірий кадр дає ІЧ-камера Windows Hello."""
    if fr is None or fr.size == 0 or fr.ndim < 3 or fr.shape[2] < 3:
        return (fr is not None and fr.size > 0), float(fr.mean()) if fr is not None and fr.size else 0.0
    b, g, r = [fr[..., i].astype(np.int16) for i in range(3)]
    gray = bool(np.mean(np.abs(b - g)) < 2.0 and np.mean(np.abs(g - r)) < 2.0)
    return gray, float(fr.mean())


def _open_backend(idx: int, be: int, width: int, height: int, fps: int, tries: int):
    """Відкриває камеру одним бекендом, повертає (cap, перший кадр) або None.
    Якщо камера не дає запитану велику роздільність, пробує інший порядок налаштувань, а потім нижчі роздільності.
    """
    cap = cv2.VideoCapture(idx, be)
    if not cap.isOpened():
        cap.release()
        return None
    _set_mode(cap, width, height, fps)
    fr = _read_ok(cap, tries)
    if fr is None:
        cap.release()
        return None
    if width > 1280 and fr.shape[1] < 0.9 * width:
        _set_mode(cap, width, height, fps, fourcc_first=False)          # інший порядок команд
        f2 = _read_ok(cap, 6)
        if f2 is not None and f2.shape[1] > fr.shape[1]:
            fr = f2
    if width > 1280 and fr.shape[1] < 0.9 * width:
        got = fr.shape[1]
        for lw, lh in RES_LADDER:
            if lw >= width or lw <= got:
                continue
            _set_mode(cap, lw, lh, fps)
            f2 = _read_ok(cap, 6)
            if f2 is not None and f2.shape[1] >= 0.9 * lw:
                log.warning("Камера не віддає %dx%d - використано %dx%d", width, height, f2.shape[1], f2.shape[0])
                fr = f2
                break
        else:
            log.warning("Камера не віддає %dx%d - лишається %dx%d", width, height, fr.shape[1], fr.shape[0])
    return cap, fr


def open_usb(idx: int, width: int, height: int, fps: int, tries: int = 15,
             info: Optional[dict] = None) -> Optional[cv2.VideoCapture]:
    """Відкриває USB-камеру.

    Для звичайних роздільностей (до 1280) бере перший бекенд, що спрацював. Для великих (1080p, 4K) пробує
    всі бекенди Windows (DirectShow, Media Foundation), бо деякі камери віддають 4K тільки одним із них,
    і лишає той, що дав найбільший кадр. Якщо передати info, туди запишуться backend, width, height, gray, mean.
    """
    best = None                       # (ширина, cap, fr, назва бекенду)
    for name, be in usb_backends():
        res = _open_backend(idx, be, width, height, fps, tries)
        if res is None:
            continue
        cap, fr = res
        if width <= 1280 or fr.shape[1] >= 0.9 * width:
            if best is not None:
                best[1].release()
            best = (fr.shape[1], cap, fr, name)
            break
        if best is None or fr.shape[1] > best[0]:
            if best is not None:
                best[1].release()
            best = (fr.shape[1], cap, fr, name)
        else:
            cap.release()
    if best is None:
        return None
    _w, cap, fr, name = best
    if info is not None:
        gray, mean = frame_stats(fr)
        info.update(backend=name, width=int(fr.shape[1]), height=int(fr.shape[0]), gray=gray, mean=mean)
    return cap


def probe_resolutions(idx: int) -> List[Tuple[int, int]]:
    """Які саме з типових роздільностей камера справді віддає (для --scan-cameras).
    Пробуються всі бекенди; береться той, що дав найбільшу роздільність."""
    best: List[Tuple[int, int]] = []
    for _name, be in usb_backends():
        cap = cv2.VideoCapture(idx, be)
        if not cap.isOpened():
            cap.release()
            continue
        ok_list: List[Tuple[int, int]] = []
        for w, h in RES_LADDER[:4]:
            _set_mode(cap, w, h, 30)
            fr = _read_ok(cap, 8)
            if fr is not None and fr.shape[1] >= 0.9 * w:
                ok_list.append((fr.shape[1], fr.shape[0]))
        cap.release()
        if ok_list and (not best or ok_list[0][0] > best[0][0]):
            best = ok_list
        if best and best[0][0] >= 3600:
            break
    return best


def scan_usb(max_index: int = 8) -> List[dict]:
    """Перелік USB-камер: індекс, розмір кадру, сірий (ІЧ?) чи кольоровий, яскравість."""
    found: List[dict] = []
    misses = 0
    for idx in range(max_index):
        cap = open_usb(idx, 640, 480, 30, tries=8)
        if cap is None:
            misses += 1
            if misses >= 3 and found:
                break
            continue
        misses = 0
        ok, fr = cap.read()
        info = {"index": idx, "width": 0, "height": 0, "gray": False, "mean": 0.0}
        if ok and fr is not None:
            info["height"], info["width"] = fr.shape[:2]
            info["gray"], info["mean"] = frame_stats(fr)
        cap.release()
        found.append(info)
    return found


def _cam_score(info: dict) -> tuple:
    """Оцінка камери, більша краща: кольорова краща за сіру (ІЧ), не чорна, далі важить ширина кадру."""
    return (not info.get("gray", False), info.get("mean", 0.0) >= 4.0, int(info.get("width", 0)))


def open_best_usb(width: int, height: int, fps: int, max_index: int = 6):
    """Автовибір камери (--source auto). Повертає (cap, індекс, info) або None.

    * кольорова камера, що віддає запитану роздільність, береться одразу;
    * інакше переглядаються всі камери, і береться найкраща: колір замість ІЧ, не чорний кадр
      (віртуальні камери типу OBS), потім найбільша роздільність.
    """
    best = None                      # (оцінка, cap, індекс, info)
    misses = 0
    for idx in range(max_index):
        info: dict = {}
        cap = open_usb(idx, width, height, fps, info=info)
        if cap is None:
            misses += 1
            if misses >= 3 and best is not None:
                break
            continue
        misses = 0
        info["index"] = idx
        sc = _cam_score(info)
        good = sc[0] and sc[1] and info["width"] >= 0.9 * width
        if best is None or sc > best[0]:
            if best is not None:
                best[1].release()
            best = (sc, cap, idx, info)
        else:
            cap.release()
        if good:
            break
    if best is None:
        return None
    return best[1], best[2], best[3]


# --- Windows: назви камер і приватність ---
def windows_camera_names() -> List[str]:
    """Назви камер, відомі Windows (лише для підказки: порядок не обов'язково збігається з номерами OpenCV)."""
    if platform.system() != "Windows":
        return []
    ps = ("Get-PnpDevice -Class Camera,Image -PresentOnly -ErrorAction SilentlyContinue | "
          "Select-Object -ExpandProperty FriendlyName")
    code, out = _run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], 15.0)
    if code != 0:
        return []
    names: List[str] = []
    for line in out.splitlines():
        s = line.strip()
        if s and s not in names:
            names.append(s)
    return names


_PRIVACY_BASE = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam"


def _reg_value(hive: str, path: str) -> Optional[str]:
    try:
        import winreg  # type: ignore
    except ImportError:
        return None
    try:
        root = winreg.HKEY_LOCAL_MACHINE if hive == "HKLM" else winreg.HKEY_CURRENT_USER
        with winreg.OpenKey(root, path) as key:
            val, _typ = winreg.QueryValueEx(key, "Value")
            return str(val)
    except OSError:
        return None


def windows_camera_privacy() -> Tuple[Optional[bool], str]:
    """Чи не заборонила Windows доступ до камери: True дозволено, False заборонено, None не вдалось визначити."""
    if platform.system() != "Windows":
        return None, ""
    checks = [("HKLM", _PRIVACY_BASE, "Доступ до камери вимкнено для всіх користувачів комп'ютера"),
              ("HKCU", _PRIVACY_BASE, "Доступ програм до камери вимкнено в налаштуваннях конфіденційності"),
              ("HKCU", _PRIVACY_BASE + r"\NonPackaged", "Класичним (настільним) застосункам заборонено доступ до камери")]
    seen = False
    for hive, path, text in checks:
        val = _reg_value(hive, path)
        if val is None:
            continue
        seen = True
        if val.strip().lower() == "deny":
            return False, text
    return (True, "") if seen else (None, "")


def diagnose(cams: List[dict], want_w: int = 1280, privacy: Optional[Tuple[Optional[bool], str]] = None) -> List[str]:
    """Поради українською за результатом сканування. Порожній список означає, що проблем не видно."""
    tips: List[str] = []
    if privacy is not None and privacy[0] is False:
        tips.append(f"{privacy[1]}. Відкрийте: Пуск → Параметри → Конфіденційність і безпека → Камера → "
                    "увімкніть «Доступ до камери» та «Дозволити класичним застосункам доступ до камери».")
    if not cams:
        tips += ["Жодної камери не знайдено. Перевірте по черзі:",
                 "  1) кабель щільно вставлений; спробуйте інший порт (для 4K - синій порт USB 3.0, без перехідників і хабів);",
                 "  2) закрийте програми, що можуть тримати камеру: Zoom, Teams, Skype, Discord, браузер, застосунок «Камера»,"
                 " OBS, фірмова програма камери (Logitech G HUB/Capture, Insta360 Link Controller тощо);",
                 "  3) Диспетчер пристроїв (Win+X) → «Камери»: має бути ваша камера без жовтого знака; якщо є - натисніть "
                 "«Оновити драйвер» або вимкніть і ввімкніть пристрій;",
                 "  4) перезавантажте комп'ютер, коли камеру щойно підключили вперше;",
                 "  5) без камери можна запустити демонстрацію: run_demo.bat."]
        return tips
    colour = [c for c in cams if not c.get("gray")]
    if not colour:
        tips.append("Знайдено лише сіру камеру - це інфрачервона камера Windows Hello, вона не підходить для обличчя "
                    "в звичайних умовах. Підключіть зовнішню (кольорову) камеру.")
        return tips
    best_w = max(int(c.get("width", 0)) for c in colour)
    if want_w >= 3000 and best_w < 0.9 * want_w:
        tips += [f"Камера віддає лише {best_w} px по ширині, а потрібно 3840 (4K). Найчастіші причини:",
                 "  1) камера в порту USB 2.0 - перемкніть у синій порт USB 3.0 (позначка SS або 3.0), напряму, без хаба;",
                 "  2) кабель не розрахований на USB 3 - візьміть кабель із комплекту камери;",
                 "  3) камера взагалі не вміє 4K по USB (вбудовані вебкамери ноутбуків зазвичай максимум Full HD) - тоді "
                 "працюйте у Full HD: run_gui.bat;",
                 "  4) 4K у вашої камери можливий лише у фірмовій програмі - увімкніть там режим 4K / MJPEG і закрийте її."]
    return tips


# --- кандидати джерела ---
@dataclass
class Candidate:
    label: str
    kind: str                  # index | http | rtsp | other
    target: object
    prepare: Optional[Callable[[], Tuple[bool, str]]] = None   # напр. adb forward


def _split_host_port(rest: str) -> Tuple[str, Optional[int], str]:
    """Розбирає '192.168.0.5:8080/video' на (host, 8080, '/video')."""
    rest = rest.strip().strip("/")
    path = ""
    if "/" in rest:
        rest, path = rest.split("/", 1)
        path = "/" + path
    port: Optional[int] = None
    if rest.count(":") == 1:
        h, p = rest.split(":")
        if p.isdigit():
            rest, port = h, int(p)
    return rest, port, path


def _once(fn: Callable[[], Tuple[bool, str]]) -> Callable[[], Tuple[bool, str]]:
    """Виконує fn один раз за сеанс пошуку (напр. adb forward), далі повертає збережений результат."""
    cache: List[Tuple[bool, str]] = []

    def run() -> Tuple[bool, str]:
        if not cache:
            cache.append(fn())
        return cache[0]
    return run


def _http_candidates(host: str, port: Optional[int], path: str, label: str,
                     prep: Optional[Callable[[], Tuple[bool, str]]] = None) -> List[Candidate]:
    if path:
        p = port or 8080
        return [Candidate(f"{label} :{p}{path}", "http", f"http://{host}:{p}{path}", prep)]
    out: List[Candidate] = []
    for p in ([port] if port else list(PHONE_HTTP_PORTS)):
        for pa in PHONE_PATHS.get(p, GENERIC_PATHS):
            kind = "rtsp" if (p == 8554 and pa == "/live") else "http"
            url = f"rtsp://{host}:{p}{pa}" if kind == "rtsp" else f"http://{host}:{p}{pa}"
            out.append(Candidate(f"{label} :{p}{pa}", kind, url, prep))
    return out


def resolve(spec: str) -> List[Candidate]:
    """Перетворює --source на список кандидатів, які пробуються по черзі."""
    s = str(spec).strip()
    low = s.lower()
    if low in ("", "auto"):
        return [Candidate(f"USB-камера {i}", "index", i) for i in range(0, 6)]
    if s.lstrip("-").isdigit():
        return [Candidate(f"USB-камера {int(s)}", "index", int(s))]
    if low.startswith("usb:"):
        v = s[4:].strip()
        if v.isdigit():
            return [Candidate(f"USB-камера {int(v)}", "index", int(v))]
        raise ValueError("Очікується usb:N, наприклад usb:1")
    if low.startswith("adb"):
        port = 8080
        if ":" in s:
            v = s.split(":", 1)[1].strip()
            if not v.isdigit():
                raise ValueError("Очікується adb або adb:ПОРТ, наприклад adb:8080")
            port = int(v)
        prep = _once(lambda p=port: adb_forward(p))
        return _http_candidates("127.0.0.1", port, "", "USB-кабель (ADB)", prep)
    if low.startswith(("phone", "ip:", "cam:")):
        rest = s.split(":", 1)[1] if ":" in s else ""
        if rest.strip():
            host, port, path = _split_host_port(rest)
            return _http_candidates(host, port, path, f"телефон {host}")
        # "phone" без адреси: спершу USB-кабель (ADB), потім типові адреси USB-модему
        out: List[Candidate] = []
        for p in (8080, 4747):
            prep = _once(lambda pp=p: adb_forward(pp))
            out += _http_candidates("127.0.0.1", p, "", "USB-кабель (ADB)", prep)
        for h in TETHER_HOSTS:
            out += _http_candidates(h, None, "", f"USB-модем {h}")
        return out
    if low.startswith("http://") or low.startswith("https://"):
        return [Candidate(s, "http", s)]
    if low.startswith("rtsp://") or low.startswith("rtmp://") or low.startswith("udp://") or low.startswith("tcp://"):
        return [Candidate(s, "rtsp", s)]
    return [Candidate(s, "other", s)]


def open_candidate(c: Candidate, width: int, height: int, fps: int, quick: bool = False):
    """Повертає (cap, назва) або None. З quick=True довго не чекаємо на недоступні адреси."""
    if c.kind == "index":
        cap = open_usb(int(c.target), width, height, fps)
        return (cap, c.label) if cap is not None else None
    if c.prepare is not None:
        ok, msg = c.prepare()
        log.info("%s", msg)
        if not ok:
            return None
    if c.kind in ("http", "rtsp"):
        parts = urlsplit(str(c.target))
        host = parts.hostname or ""
        port = parts.port or (554 if c.kind == "rtsp" else (443 if parts.scheme == "https" else 80))
        if not port_open(host, port, 0.6 if quick else 1.5):
            return None
        if c.kind == "http":
            rd = MjpegReader(str(c.target), timeout=3.0 if quick else 5.0)
            if rd.open():
                return rd, c.label
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                              "rtsp_transport;tcp|fflags;nobuffer|timeout;5000000|stimeout;5000000")
        cap = cv2.VideoCapture(str(c.target), cv2.CAP_FFMPEG)
        if cap.isOpened():
            ok, fr = cap.read()
            if ok and fr is not None:
                return cap, c.label
        cap.release()
        return None
    return None


# --- звіт для користувача ---
def scan_report() -> int:
    """`python main.py --scan-cameras`: що знайдено і як підключати."""
    names = windows_camera_names()
    if names:
        print("Камери, які бачить Windows:")
        for n in names:
            print(f"  • {n}")
        print("  (порядок у цьому списку може не збігатися з номерами нижче)\n")
    privacy = windows_camera_privacy()
    if privacy[0] is False:
        print(f"[УВАГА] {privacy[1]}.\n")
    print("USB-камери (пошук)…")
    cams = scan_usb()
    best_w = 0
    if cams:
        for c in cams:
            hint = " (сіра: схоже на ІЧ-камеру Windows Hello)" if c["gray"] else ""
            print(f"  [USB] --source {c['index']}   {c['width']}x{c['height']}, яскравість {c['mean']:.0f}{hint}")
            modes = probe_resolutions(int(c["index"]))
            if modes:
                if not c["gray"]:
                    best_w = max(best_w, modes[0][0])
                names_ = ", ".join(f"{res_label(w, h)} ({w}x{h})" for w, h in modes)
                print(f"        віддає: {names_}")
                print("        4K: " + ("ТАК → run_4k.bat" if any(w >= 3600 for w, _ in modes)
                                        else "ні, камера не дає 4K (максимум " + res_label(*modes[0]) + ")"))
        tips = diagnose([dict(c, width=best_w or c["width"]) for c in cams], 3840, privacy)
        if tips and best_w < 3240:
            print("\nЯкщо потрібен 4K:")
            for tip in tips:
                print("  " + tip)
        print("\nНайпростіше: connect_camera.bat - сам вибере найкращу камеру, перевірить її і запам'ятає.")
    else:
        print("  USB-камер не знайдено")
        for tip in diagnose([], 3840, privacy):
            print("  " + tip)
    print("\nТелефон по USB-кабелю (ADB)…")
    adb = find_adb()
    if not adb:
        print("  adb не знайдено (потрібен лише для режиму adb; див. docs/CAMERAS.md)")
    else:
        devs = adb_devices()
        print("  пристрої: " + (", ".join(devs) if devs else "немає (увімкніть налагодження USB)"))
        if devs:
            print("  → --source adb:8080 (IP Webcam) або --source adb:4747 (DroidCam)")
    print("\nМережеві порти телефона на цьому комп'ютері…")
    any_net = False
    for p in PHONE_HTTP_PORTS:
        if port_open("127.0.0.1", p, 0.3):
            print(f"  localhost:{p} відкритий → --source ip:127.0.0.1:{p}")
            any_net = True
    for h in TETHER_HOSTS:
        for p in (8080, 4747):
            if port_open(h, p, 0.3):
                print(f"  {h}:{p} відповідає (USB-модем) → --source ip:{h}:{p}")
                any_net = True
    if not any_net:
        print("  нічого не відповідає (нормально, якщо застосунок камери на телефоні ще не запущено)")
    print("\nПідказка: адреса за Wi-Fi - у застосунку на телефоні, потім --source ip:АДРЕСА[:ПОРТ]")
    return 0 if (cams or any_net) else 1
