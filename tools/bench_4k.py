"""Експеримент "навіщо 4K": порівнюємо два способи аналізу кадру 3840x2160.

  A) "стиснути": весь кадр зменшується до 640 px і йде в нейромережу (так роблять більшість програм);
  B) "вирізка": обличчя шукаємо в зменшеному кадрі, а очі аналізуємо у вирізці з повного кадру.

Обличчя синтетичного водія (його справжній EAR ми знаємо) ставимо в кадр 4K у різному розмірі.
Для кожного розміру рахуємо частку кадрів, де обличчя знайдено, кореляцію виміряного EAR зі справжнім,
середньоквадратичну похибку (після лінійного підгону) і час обробки кадру.

Запуск:  python tools/bench_4k.py            (результат: docs/results/4k.md та 4k.json)
Дані синтетичні, тож це перевірка логіки способу, а не точності на живих людях.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from driverguard.config import Config  # noqa: E402
from driverguard.dsp import ImageEnhancer  # noqa: E402
from driverguard.models import load_model_bytes  # noqa: E402
from driverguard.roi import FaceRoi  # noqa: E402
from driverguard.simulate import PROFILES, SyntheticDriver, draw_avatar, plan_demo  # noqa: E402
from driverguard.tracker import FaceTracker  # noqa: E402

W4, H4 = 3840, 2160
SCALES = [1.0, 0.5, 0.25, 0.125]
N_FRAMES = 40          # розмір аватара відносно кадру 4K


def make_frame(o, scale: float) -> np.ndarray:
    frame = np.full((H4, W4, 3), (46, 50, 56), np.uint8)
    aw, ah = int(W4 * scale), int(H4 * scale)
    av = draw_avatar(max(160, aw // 2), max(90, ah // 2), o, o.t)        # малюємо вдвічі менше й збільшуємо (швидше)
    av = cv2.resize(av, (aw, ah), interpolation=cv2.INTER_CUBIC)
    x0, y0 = (W4 - aw) // 2, (H4 - ah) // 2
    frame[y0:y0 + ah, x0:x0 + aw] = av
    return frame


def fit_stats(est: np.ndarray, truth: np.ndarray):
    if len(est) < 5 or np.std(est) < 1e-9:
        return float("nan"), float("nan")
    r = float(np.corrcoef(est, truth)[0, 1])
    a, b = np.polyfit(est, truth, 1)
    rmse = float(np.sqrt(np.mean((a * est + b - truth) ** 2)))
    return r, rmse


def main() -> int:
    cfg = Config()
    data, _ = load_model_bytes()
    drv = SyntheticDriver(PROFILES["european"], plan_demo(), fps=30, seed=5)
    samples = []
    for i, o in enumerate(drv.stream(180.0)):
        if i % 20 == 0 and o.face:
            samples.append(o)
    samples = samples[:N_FRAMES]
    rows = []
    for scale in SCALES:
        tr_a = FaceTracker(cfg.processing, data)
        tr_b = FaceTracker(cfg.processing, data)
        roi = FaceRoi(cfg.processing, data)
        enh = ImageEnhancer("off")
        res = {"A": dict(est=[], truth=[], t=[], det=0), "B": dict(est=[], truth=[], t=[], det=0)}
        face_px = 0.0
        for k, o in enumerate(samples):
            full = make_frame(o, scale)
            ts = k * 0.5
            # --- A: стиснути весь кадр ---
            t0 = time.perf_counter()
            small = cv2.resize(full, (cfg.processing.process_width, int(H4 * cfg.processing.process_width / W4)),
                               interpolation=cv2.INTER_AREA)
            oa = tr_a.process(small, ts)
            res["A"]["t"].append(time.perf_counter() - t0)
            if oa.face:
                res["A"]["det"] += 1
                res["A"]["est"].append(oa.ear)
                res["A"]["truth"].append(o.ear)
                face_px = oa.iod * W4 / cfg.processing.process_width
            # --- B: вирізка з повного кадру ---
            t0 = time.perf_counter()
            small = cv2.resize(full, (cfg.processing.process_width, int(H4 * cfg.processing.process_width / W4)),
                               interpolation=cv2.INTER_AREA)
            ob = roi.analyze(full, small, ts, None, enh, tr_b)      # той самий шлях, що й у програмі
            res["B"]["t"].append(time.perf_counter() - t0)
            if ob.face:
                res["B"]["det"] += 1
                res["B"]["est"].append(ob.ear)
                res["B"]["truth"].append(o.ear)
                if not face_px:
                    face_px = ob.iod * W4 / cfg.processing.process_width
        row = {"scale": scale, "interocular_px_in_4k": round(face_px, 1), "frames": len(samples)}
        for key in ("A", "B"):
            d = res[key]
            r, rmse = fit_stats(np.array(d["est"]), np.array(d["truth"]))
            row[key] = dict(detect_pct=round(100.0 * d["det"] / len(samples), 1), corr=round(r, 3),
                            rmse=round(rmse, 4), ms=round(1000 * float(np.mean(d["t"])), 1))
        rows.append(row)
        print(row, flush=True)
        for t_ in (tr_a, tr_b):
            t_.close()
        roi.close()

    out = ROOT / "docs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "4k.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# Експеримент: навіщо 4K (синтетичні дані)", "",
          "Кадр 3840x2160, обличчя синтетичного водія різного розміру. A - весь кадр стиснуто до 640 px; "
          "B - вирізка обличчя з повного кадру. EAR порівнюється зі «справжнім» значенням симулятора.", "",
          "| Відстань між очима у кадрі 4K, px | Знайдено A, % | Знайдено B, % | Кореляція A | Кореляція B | "
          "Похибка A | Похибка B | мс/кадр A | мс/кадр B |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['interocular_px_in_4k']} | {r['A']['detect_pct']} | {r['B']['detect_pct']} | {r['A']['corr']} | "
                  f"{r['B']['corr']} | {r['A']['rmse']} | {r['B']['rmse']} | {r['A']['ms']} | {r['B']['ms']} |")
    md += ["", "Висновок читайте у звіті: вирізка дає виграш, коли обличчя у кадрі мале; для великого обличчя "
               "обидва способи рівноцінні. Дані синтетичні - це перевірка способу, а не точності на людях."]
    (out / "4k.md").write_text("\n".join(md), encoding="utf-8")
    print("Збережено docs/results/4k.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
