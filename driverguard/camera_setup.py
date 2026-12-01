"""Майстер підключення камери: `python main.py --connect-camera` (або connect_camera.bat).

Що робить по кроках:
  1. показує камери, які бачить Windows, і перевіряє, чи не заборонений доступ до камери в налаштуваннях конфіденційності;
  2. знаходить усі USB-камери і з'ясовує, які роздільності кожна справді віддає;
  3. сам обирає найкращу (кольорова, не ІЧ Windows Hello, не чорний кадр, найбільша роздільність);
  4. перевіряє її в роботі: міряє справжні кадри за секунду і, якщо треба, показує вікно з картинкою;
  5. запам'ятовує вибір у config.json (camera.source) і підказує, яким файлом запускати програму;
  6. якщо щось не так, пише, що саме і як це виправити.
"""
from __future__ import annotations

import time
from typing import Callable

import cv2

from . import sources
from .config import load_config, save_config

MAX_INDEX = 6


def _say(text: str = "") -> None:
    print(text, flush=True)


def _measure(cap, seconds: float) -> tuple:
    """Читає камеру кілька секунд і повертає (кадрів за секунду, останній кадр)."""
    n = 0
    last = None
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        ok, fr = cap.read()
        if ok and fr is not None and fr.size:
            n += 1
            last = fr
    dt = time.perf_counter() - t0
    return (n / dt if dt > 0 else 0.0), last


def _preview(frame, title: str, seconds: float = 4.0) -> None:
    """Коротко показує картинку, щоб людина переконалась, що це та камера (будь-яка клавіша закриває)."""
    try:
        h, w = frame.shape[:2]
        k = min(1.0, 960.0 / max(w, 1))
        img = cv2.resize(frame, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1.0 else frame.copy()
        cv2.putText(img, title, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("DriverGuard - перевірка камери", img)
        cv2.waitKey(int(seconds * 1000))
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    except cv2.error:
        pass


def run(config_path: str, want_w: int = 3840, want_h: int = 2160, preview: bool = True,
        save: bool = True, test_seconds: float = 3.0, out: Callable[[str], None] = _say) -> int:
    """Повертає 0, якщо камеру знайдено і вона працює, інакше 1."""
    out("=" * 66)
    out(" DriverGuard - підключення камери")
    out("=" * 66)

    # --- крок 1: що бачить Windows
    out("\nКрок 1 з 4. Що бачить Windows")
    names = sources.windows_camera_names()
    if names:
        for n in names:
            out(f"  • {n}")
    else:
        out("  (Windows не віддав список назв - не страшно, йдемо далі)")
    privacy = sources.windows_camera_privacy()
    if privacy[0] is False:
        out(f"  [УВАГА] {privacy[1]}.")
    elif privacy[0] is True:
        out("  Доступ до камери в налаштуваннях Windows дозволено ✔")

    # --- крок 2: пошук і вимірювання
    out("\nКрок 2 з 4. Пошук USB-камер і перевірка їхніх режимів (до хвилини)")
    cams = sources.scan_usb(MAX_INDEX)
    for c in cams:
        modes = sources.probe_resolutions(int(c["index"]))
        c["modes"] = modes
        if modes:
            c["max_w"] = max(w for w, _ in modes)
            c["width"] = c["max_w"]
        kind = "сіра (ІЧ Windows Hello)" if c["gray"] else "кольорова"
        if c["mean"] < 4.0:
            kind += ", кадр чорний (віртуальна або закрита камера?)"
        got = ", ".join(sources.res_label(w, h) for w, h in modes) or "лише базовий режим"
        out(f"  Камера {c['index']}: {kind}; віддає: {got}")
    if not cams:
        out("  Жодної камери не знайдено.")
        for tip in sources.diagnose([], want_w, privacy):
            out("  " + tip)
        return 1

    # --- крок 3: вибір
    best = max(cams, key=sources._cam_score)
    best_w = int(best.get("max_w") or best["width"])
    out(f"\nКрок 3 з 4. Обрано камеру {best['index']} ({sources.res_label(best_w, int(best_w * 9 / 16))})")
    if best["gray"]:
        out("  [УВАГА] усі знайдені камери сірі (ІЧ). Для звичайної роботи потрібна кольорова камера.")

    # --- крок 4: перевірка в роботі
    out("\nКрок 4 з 4. Перевірка роботи (кілька секунд)")
    info: dict = {}
    cap = sources.open_usb(int(best["index"]), want_w, want_h, 30, info=info)
    if cap is None:
        out("  Камеру не вдалося відкрити для перевірки. Закрийте програми, що її використовують "
            "(Zoom, Teams, браузер, «Камера», OBS), і запустіть майстер знову.")
        for tip in sources.diagnose([], want_w, privacy):
            out("  " + tip)
        return 1
    rate, last = _measure(cap, test_seconds)
    cap.release()
    w, h = int(info.get("width", 0)), int(info.get("height", 0))
    label = sources.res_label(w, h)
    out(f"  Режим: {w}x{h} ({label}), {rate:.0f} кадрів за секунду, бекенд: {info.get('backend', '?')}")
    if last is not None and preview:
        _preview(last, f"Камера {best['index']}: {label}, {rate:.0f} к/с")

    problems = sources.diagnose([dict(best, width=w)], want_w, privacy)
    is_4k = w >= 0.9 * 3840
    fine = rate >= 12.0 or not is_4k
    if save:
        try:
            cfg = load_config(config_path)
            cfg.camera.source = str(best["index"])
            save_config(cfg, config_path)
            out(f"\n  Камеру {best['index']} запам'ятовано у {config_path}.")
        except OSError as exc:
            out(f"\n  Не вдалося записати налаштування ({exc}); запускайте з --source {best['index']}.")

    out("\n" + "-" * 66)
    if rate < 3.0:
        out(" РЕЗУЛЬТАТ: камера відкривається, але майже не віддає кадрів.")
        out("  Спробуйте інший порт USB (синій, USB 3.0) і кабель; закрийте програми, що тримають камеру.")
        return 1
    if is_4k and fine:
        out(" РЕЗУЛЬТАТ: ✔ 4K працює. Запускайте run_4k.bat")
    elif is_4k:
        out(f" РЕЗУЛЬТАТ: 4K є, але лише {rate:.0f} к/с - замало. Спробуйте синій порт USB 3.0 і кабель із комплекту.")
        out("  Поки що запускайте run_gui.bat: програма сама знизить роздільність до Full HD.")
    else:
        out(f" РЕЗУЛЬТАТ: ✔ камера працює у режимі {label}. Запускайте run_gui.bat")
        if want_w >= 3000:
            for tip in problems:
                out("  " + tip)
    out("-" * 66)
    return 0
