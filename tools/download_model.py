#!/usr/bin/env python3
"""Завантаження офіційної моделі MediaPipe Face Landmarker у models/face_landmarker.task."""
import sys
import urllib.request
from pathlib import Path

URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
       "face_landmarker/float16/1/face_landmarker.task")
DST = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


def main() -> int:
    DST.parent.mkdir(exist_ok=True)
    print("Завантаження:", URL)
    try:
        with urllib.request.urlopen(URL, timeout=60) as r, open(DST, "wb") as f:
            f.write(r.read())
    except Exception as exc:  # noqa: BLE001
        print("Помилка:", exc)
        print("Завантажте файл вручну за посиланням вище та покладіть у", DST)
        return 1
    print("Збережено:", DST, f"({DST.stat().st_size / 1e6:.1f} МБ)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
