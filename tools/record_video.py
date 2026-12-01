#!/usr/bin/env python3
"""Запис власних відео з камери для перевірки програми (tools/eval_videos.py).

Як зібрати маленький набір даних для курсової:
  1) запишіть 2-3 відео "бадьорий" (сидите як за кермом, дивитесь уперед, кліпаєте як зазвичай), по 2-3 хв;
  2) запишіть 2-3 відео "сонний": краще ввечері, коли справді хочеться спати, або зіграйте це: повільні
     кліпання, очі прикриваються на 1-2 с, позіхання, голова хилиться;
  3) запустіть перевірку:  python tools/eval_videos.py videos

Запуск:
  python tools/record_video.py alert            # бадьорий, 3 хв (за замовчуванням)
  python tools/record_video.py drowsy --minutes 2
  python tools/record_video.py alert --camera 1 --width 1920 --height 1080
У вікні червона крапка означає, що йде запис; Q або Esc зупиняє раніше.
Відео зберігаються в videos/<alert|drowsy>/ГГГГММДД_ГГХХСС.mp4 поруч із програмою.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from driverguard.sources import open_usb  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Запис відео з камери для перевірки DriverGuard")
    ap.add_argument("label", choices=["alert", "drowsy"], help="alert - бадьорий, drowsy - сонний")
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--camera", type=int, default=0, help="номер камери (0 - вбудована)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default=str(ROOT / "videos"))
    a = ap.parse_args()

    info: dict = {}
    cap = open_usb(a.camera, a.width, a.height, a.fps, info=info)
    if cap is None:
        print(f"Камера {a.camera} не відкрилася. Спробуйте --camera 1 або закрийте інші програми з камерою.")
        return 2
    ok, fr = cap.read()
    if not ok or fr is None:
        print("Камера не віддає кадри.")
        cap.release()
        return 2
    h, w = fr.shape[:2]
    out_dir = Path(a.out) / a.label
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (time.strftime("%Y%m%d_%H%M%S") + ".mp4")
    # Справжню частоту кадрів камери заміряємо за 2 с. Якщо записати у файл "30 к/с", а камера дає 15,
    # відео гратиме вдвічі швидше, і кліпання в аналізі вийдуть удвічі коротші.
    print("Заміряю частоту кадрів камери (2 с)...")
    buf = [fr]
    tm = time.monotonic()
    while time.monotonic() - tm < 2.0:
        ok, f2 = cap.read()
        if ok and f2 is not None:
            buf.append(f2)
    fps_real = max(5.0, min(60.0, (len(buf) - 1) / max(time.monotonic() - tm, 1e-6)))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps_real, (w, h))
    if not writer.isOpened():
        print("Не вдалося створити файл відео:", path)
        cap.release()
        return 2
    title = "DriverGuard - запис відео (Q - стоп)"
    print(f"Запис {a.minutes:g} хв, {w}x{h}, {fps_real:.1f} к/с, {a.label} -> {path}")
    t0 = time.monotonic() - len(buf) / fps_real
    for f2 in buf:
        writer.write(f2)
    n = len(buf)
    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 960, int(960 * h / w))
    except cv2.error:
        title = ""
    while time.monotonic() - t0 < a.minutes * 60:
        ok, fr = cap.read()
        if not ok or fr is None:
            time.sleep(0.01)
            continue
        writer.write(fr)
        n += 1
        if title:
            view = cv2.resize(fr, (960, int(960 * h / w)))
            left = a.minutes * 60 - (time.monotonic() - t0)
            cv2.circle(view, (24, 24), 10, (60, 60, 230), -1, cv2.LINE_AA)
            cv2.putText(view, f"REC {a.label}  {int(left // 60)}:{int(left % 60):02d}", (44, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(title, view)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    dur = time.monotonic() - t0
    writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Готово: {n} кадрів за {dur:.0f} с ({n / max(dur, 1e-6):.1f} к/с) -> {path}")
    if abs(n / max(dur, 1e-6) - fps_real) > 0.2 * fps_real:
        print("Увага: частота кадрів камери змінювалася під час запису - тривалості в аналізі можуть бути "
              "трохи неточні. Допомагає рівне освітлення або менша роздільність (--width 640 --height 480).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
