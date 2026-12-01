"""Пошук файлу моделі MediaPipe Face Landmarker.

Спершу дивимось змінну середовища DRIVERGUARD_MODEL, потім models/face_landmarker.task
(його качає tools/download_model.py). Модель читаємо в пам'ять і віддаємо MediaPipe буфером,
бо коли в шляху є кирилиця, MediaPipe у Windows файл не відкриває.
"""
from __future__ import annotations

import logging
import os
import zipfile
from pathlib import Path
from typing import Tuple

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _valid_task(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 100_000 and zipfile.is_zipfile(path)
    except OSError:
        return False


def find_model(extra: str = "") -> Path:
    candidates = []
    if extra:
        candidates.append(Path(extra))
    env = os.environ.get("DRIVERGUARD_MODEL")
    if env:
        candidates.append(Path(env))
    candidates.append(PROJECT_ROOT / "models" / "face_landmarker.task")
    for c in candidates:
        if _valid_task(c):
            return c
    raise FileNotFoundError(
        "Не знайдено модель models/face_landmarker.task (її можна скачати: python tools/download_model.py)")


def load_model_bytes(extra: str = "") -> Tuple[bytes, Path]:
    path = find_model(extra)
    with open(path, "rb") as fh:
        data = fh.read()
    log.info("Модель: %s (%.1f МБ)", path, len(data) / 1e6)
    return data, path
