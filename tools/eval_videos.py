#!/usr/bin/env python3
"""Перевірка DriverGuard на справжніх відео замість синтетичної моделі.

Програма проганяє кожне відео через увесь конвеєр (MediaPipe, ознаки, індекс втоми) без вікна і
порівнює свій висновок ("є ознаки сонливості" чи "бадьорий") з міткою відео.

Як розкласти відео (будь-який варіант):
  1) за папками:    videos/alert/*.mp4      videos/drowsy/*.mp4
                     (alert бадьорий, drowsy сонний; також розуміє "бадьорий", "сонний", "0", "10")
  2) як у наборі UTA-RLDD (Real-Life Drowsiness Dataset):  Fold*/<учасник>/0.mov | 5.mov | 10.mov
                     (0 бадьорий, 5 знижена пильність, 10 сонний; 5 за замовчуванням пропускається)
  3) CSV-файл міток:  --labels labels.csv  з рядками  файл,мітка  (мітка: alert/drowsy)

Запуск:
  python tools/eval_videos.py videos                 # усі відео з папки
  python tools/eval_videos.py videos --max-minutes 3 # лише перші 3 хв кожного відео (швидше)
  python tools/eval_videos.py D:\\RLDD --rldd-include-5 # RLDD, "5" рахувати як сонний

Результат (у --out, за замовчуванням docs/results/real_videos): videos.md, videos.json, fig_videos.png.
Висновок "сонний", якщо за відео хоч раз була стадія "Сонливість" або вище, або стадія "Втома" і вище
трималась понад 10 % часу. Перші 10 с кожного відео йдуть на калібрування під обличчя з цього відео.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from driverguard.app import App  # noqa: E402
from driverguard.config import load_config  # noqa: E402
from driverguard.core_types import Stage  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".webm"}
ALERT_NAMES = {"alert", "awake", "бадьорий", "бадьорі", "0", "normal", "норма"}
DROWSY_NAMES = {"drowsy", "sleepy", "сонний", "сонні", "сонливість", "10", "fatigue", "втома"}
LOW_VIG_NAMES = {"5", "low", "low_vigilant"}


def label_of(path: Path, root: Path, include5: bool) -> Optional[str]:
    """Мітка з назви файлу (RLDD: 0/5/10) або з назви будь-якої батьківської папки."""
    names = [path.stem.lower()] + [p.name.lower() for p in path.relative_to(root).parents if p.name]
    for n in names:
        if n in ALERT_NAMES:
            return "alert"
        if n in DROWSY_NAMES:
            return "drowsy"
        if n in LOW_VIG_NAMES:
            return "drowsy" if include5 else None
    return None


def find_videos(root: Path, labels_csv: Optional[Path], include5: bool) -> List[Tuple[Path, str]]:
    if labels_csv is not None:
        out = []
        with open(labels_csv, encoding="utf-8-sig") as fh:
            for row in csv.reader(fh):
                if len(row) < 2 or row[0].strip().lower() in ("file", "файл"):
                    continue
                p = Path(row[0].strip())
                p = p if p.is_absolute() else root / p
                lab = row[1].strip().lower()
                lab = "alert" if lab in ALERT_NAMES else "drowsy" if lab in DROWSY_NAMES else None
                if lab and p.exists():
                    out.append((p, lab))
        return out
    vids = sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    return [(p, lab) for p in vids if (lab := label_of(p, root, include5)) is not None]


def run_one(path: Path, max_minutes: float, cfg_path: Optional[str], work: Path) -> Dict:
    cfg = load_config(cfg_path)
    cfg.output.headless = True
    cfg.camera.source = str(path)
    cfg.camera.realtime_file = False          # обробляти якнайшвидше, не чекаючи реального часу
    cfg.camera.loop_file = False
    cfg.output.record_dir = str(work)
    cfg.output.snapshot_on_event = False
    cfg.alerts.sound = False
    cfg.speed.source = "none"
    app = App(cfg)
    if max_minutes > 0:
        app.selftest_frames = int(max_minutes * 60 * 30)
    stages: List[int] = []
    scores: List[float] = []
    perclos: List[float] = []
    orig_update = None

    t0 = time.perf_counter()
    code = 0

    def hook_setup() -> bool:
        nonlocal orig_update
        ok = App.setup(app)
        if ok and app.engine is not None:
            orig_update = app.engine.update

            def upd(obs, speed=None):
                st = orig_update(obs, speed)
                if not st.calibrating and st.calibrated:
                    stages.append(int(st.stage))
                    scores.append(float(st.score))
                    perclos.append(float(st.perclos))
                return st
            app.engine.update = upd  # type: ignore[method-assign]
        return ok
    app.setup = hook_setup  # type: ignore[method-assign]
    try:
        code = app.run()
    except Exception as exc:  # noqa: BLE001
        return {"file": str(path), "error": str(exc)}
    dt = time.perf_counter() - t0
    summ = app.engine.summary() if app.engine else {}
    tot = summ.get("totals", {}) if isinstance(summ, dict) else {}
    n = len(stages)
    if n == 0:
        return {"file": str(path), "error": "обличчя не знайдено або калібрування не вдалося", "code": code}
    st_arr = np.array(stages)
    return {
        "file": str(path), "frames": app.frames, "analysed_frames": n, "proc_fps": round(app.frames / max(dt, 1e-6), 1),
        "max_stage": int(st_arr.max()), "share_tired_plus": round(float(np.mean(st_arr >= int(Stage.TIRED))), 3),
        "share_drowsy_plus": round(float(np.mean(st_arr >= int(Stage.DROWSY))), 3),
        "score_mean": round(float(np.mean(scores)), 1), "score_p90": round(float(np.percentile(scores, 90)), 1),
        "perclos_mean": round(float(np.mean(perclos)), 4),
        "blinks": tot.get("blinks", 0), "long_blinks": tot.get("long_blinks", 0),
        "microsleeps": tot.get("microsleeps", 0) + tot.get("sleeps", 0), "yawns": tot.get("yawns", 0),
        "face_lost": tot.get("face_lost", 0),
    }


def decide(r: Dict) -> str:
    return "drowsy" if (r["max_stage"] >= int(Stage.DROWSY) or r["share_tired_plus"] > 0.10) else "alert"


def metrics(rows: List[Dict]) -> Dict:
    tp = sum(1 for r in rows if r["label"] == "drowsy" and r["pred"] == "drowsy")
    tn = sum(1 for r in rows if r["label"] == "alert" and r["pred"] == "alert")
    fp = sum(1 for r in rows if r["label"] == "alert" and r["pred"] == "drowsy")
    fn = sum(1 for r in rows if r["label"] == "drowsy" and r["pred"] == "alert")
    n = tp + tn + fp + fn
    return {"n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": round((tp + tn) / n, 3) if n else None,
            "sensitivity": round(tp / (tp + fn), 3) if tp + fn else None,
            "specificity": round(tn / (tn + fp), 3) if tn + fp else None}


def pct(x: Optional[float]) -> str:
    return "—" if x is None else f"{x * 100:.0f} %"


def write_md(rows: List[Dict], errs: List[Dict], m: Dict, path: Path, root: Path) -> None:
    L = ["# Перевірка на справжніх відео", "",
         f"Відео: {m['n']} (помилок обробки: {len(errs)}). Рішення «сонний»: стадія «Сонливість» і вище хоча б раз "
         "або стадія «Втома» і вище > 10 % часу.", "",
         "| Показник | Значення |", "|---|---|",
         f"| Точність (accuracy) | {pct(m['accuracy'])} |",
         f"| Чутливість - сонних визнано сонними | {pct(m['sensitivity'])} ({m['tp']} з {m['tp'] + m['fn']}) |",
         f"| Специфічність - бадьорих визнано бадьорими | {pct(m['specificity'])} ({m['tn']} з {m['tn'] + m['fp']}) |",
         "", "| Відео | Мітка | Висновок | Індекс, сер. | PERCLOS | Мікросни | Частка «втома+» | к/с обробки |",
         "|---|---|---|---|---|---|---|---|"]
    lab = {"alert": "бадьорий", "drowsy": "сонний"}
    for r in rows:
        rel = Path(r["file"]).relative_to(root) if Path(r["file"]).is_relative_to(root) else Path(r["file"]).name
        ok = "✓" if r["label"] == r["pred"] else "✗"
        L.append(f"| {rel} | {lab[r['label']]} | {lab[r['pred']]} {ok} | {r['score_mean']:.0f} | "
                 f"{r['perclos_mean'] * 100:.1f} % | {r['microsleeps']} | {r['share_tired_plus'] * 100:.0f} % | {r['proc_fps']} |")
    if errs:
        L += ["", "Не оброблено:"] + [f"- {Path(e['file']).name}: {e['error']}" for e in errs]
    L += ["", "Обмеження: калібрування - перші 10 с кожного відео; якщо водій уже сонний на початку відео, "
          "його «норма» буде заниженою. Для набору UTA-RLDD сонливість учасники оцінювали самі (шкала KSS)."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def plot(rows: List[Dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="#fcfcfb")
    rng = np.random.default_rng(0)
    for ax, key, title, mul in ((axes[0], "score_mean", "Середній індекс втоми", 1.0),
                                (axes[1], "perclos_mean", "Середній PERCLOS, %", 100.0)):
        ax.set_facecolor("#fcfcfb")
        for i, (lab, name, col) in enumerate((("alert", "бадьорі", "#2a78d6"), ("drowsy", "сонні", "#eb6834"))):
            vals = [r[key] * mul for r in rows if r["label"] == lab]
            if vals:
                ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=46, color=col, edgecolor="#fcfcfb",
                           linewidth=1.5, label=f"{name} ({len(vals)})", zorder=3)
                ax.hlines(np.median(vals), i - 0.25, i + 0.25, color="#0b0b0b", linewidth=2, zorder=4)
        ax.set_xticks([0, 1], ["бадьорі", "сонні"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(axis="y", color="#e4e3df")
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.text(0.01, 0.01, "Кожна точка - одне відео; риска - медіана.", fontsize=9, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Перевірка DriverGuard на справжніх відео з мітками")
    ap.add_argument("folder", help="папка з відео")
    ap.add_argument("--labels", help="CSV: файл,мітка (alert/drowsy)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "real_videos"))
    ap.add_argument("--max-minutes", type=float, default=0.0, help="обробляти лише перші N хвилин відео")
    ap.add_argument("--rldd-include-5", action="store_true", help="RLDD: відео «5» вважати сонними")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    root = Path(a.folder).resolve()
    items = find_videos(root, Path(a.labels) if a.labels else None, a.rldd_include_5)
    if not items:
        print("Не знайдено відео з мітками. Розкладіть їх у папки alert/ і drowsy/ (див. опис: python "
              "tools/eval_videos.py -h).")
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_sessions"
    rows, errs = [], []
    for i, (p, lab) in enumerate(items, 1):
        print(f"[{i}/{len(items)}] {p.name} ({lab}) ...", flush=True)
        r = run_one(p, a.max_minutes, a.config, work)
        if "error" in r:
            print("   помилка:", r["error"])
            errs.append(r)
            continue
        r["label"], r["pred"] = lab, decide(r)
        print(f"   висновок: {r['pred']}, індекс сер. {r['score_mean']}, PERCLOS {r['perclos_mean']:.3f}, "
              f"мікроснів {r['microsleeps']}, {r['proc_fps']} к/с")
        rows.append(r)
    m = metrics(rows)
    (out / "videos.json").write_text(json.dumps({"metrics": m, "videos": rows, "errors": errs}, ensure_ascii=False,
                                                indent=2), encoding="utf-8")
    write_md(rows, errs, m, out / "videos.md", root)
    if rows:
        plot(rows, out / "fig_videos.png")
    print(f"\nТочність {pct(m['accuracy'])}, чутливість {pct(m['sensitivity'])}, специфічність {pct(m['specificity'])}")
    print("Звіт:", out / "videos.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
