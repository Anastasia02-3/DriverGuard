#!/usr/bin/env python3
"""Аналіз рядів кліпання: як мінявся інтервал, тривалість відкритих очей, допоміжні ряди, "хвиля" кліпань.

Два режими:

  python tools/blink_analysis.py --demo [--out docs/results]
      Три сценарії на синтетичній моделі водія (лабораторні дані, не живі люди):
      норма, сухе повітря (кліпає частіше й коротше), втома наростає.
      Результат: fig_blink_series.png, blink_series.md, blink_series.json.

  python tools/blink_analysis.py sessions/<каталог_сеансу>
      Аналіз записаної сесії (потрібен blinks.csv, програма пише його сама).
      Результат: blink_series.png, blink_series_summary.json, blink_series_data.csv у тому ж каталозі.

Що на графіках (згори вниз):
  1. "Хвиля" кліпань: відкритість повік у часі, кожне кліпання це провал. У нормі провали рідкі й вузькі,
     при сухості частіші й вузькі, при втомі широкі й глибокі.
  2. Інтервал між кліпаннями (від початку одного до початку наступного) і пунктиром тренд.
  3. Тривалість відкритих очей (від кінця кліпання до початку наступного) і тренд.
  4. Тривалість кліпання, мс (допоміжний ряд): при втомі зростає.
  5. Частота кліпань у ковзному вікні 60 с (допоміжний ряд) на тлі особистої норми.
  6. Смуга патерну: норма, сухість, втома, рідке.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from driverguard.dsp import linear_slope  # noqa: E402
from driverguard.series import (DRY, DRY_RATE_FACTOR, FATIGUE, NONE, NORMAL, RARE, BlinkRec, BlinkSeries,  # noqa: E402
                                reconstruct_openness)

PAT_COL = {NONE: "#d0d0d0", NORMAL: "#2ecc71", DRY: "#3b82f6", FATIGUE: "#ff7a1a", RARE: "#9b8bb4"}
PAT_NAME = {NONE: "дані збираються", NORMAL: "норма", DRY: "сухість / подразнення", FATIGUE: "ознаки втоми", RARE: "рідке кліпання"}


# ----------------------------------------------------------------------------
# Синтетичні сценарії
# ----------------------------------------------------------------------------
def run_scenario(kind: str, duration: float = 600.0, seed: int = 7) -> Dict[str, object]:
    from driverguard.config import Config
    from driverguard.fatigue import FatigueEngine
    from driverguard.simulate import PROFILES, SyntheticDriver, plan_alert, plan_progressive

    model = copy.deepcopy(PROFILES["european"])
    plan = plan_progressive(duration, start=150.0, ramp=400.0) if kind == "fatigue" else plan_alert(duration)
    eng = FatigueEngine(Config())
    drv = SyntheticDriver(model, plan, fps=30.0, seed=seed)
    pat: List[Tuple[float, str]] = []
    score: List[Tuple[float, float]] = []
    last_s = -1
    for obs in drv.stream(duration):
        if kind == "dry" and obs.t >= 200.0:              # повітря стало сухим: частіше й коротше
            drv.m.blink_rate, drv.m.blink_dur = 38.0, 0.10
        st = eng.update(obs, 80.0)
        if int(obs.t) != last_s and st.calibrated:
            last_s = int(obs.t)
            pat.append((obs.t, st.blink_pattern or NONE))
            score.append((obs.t, st.score))
    return dict(kind=kind, recs=eng.series.records(), pat=pat, score=score, r0=eng.profile.blink_rate0,
                d0=eng.profile.blink_dur0, summary=eng.summary())


# ----------------------------------------------------------------------------
# Статистика
# ----------------------------------------------------------------------------
def describe(recs: List[BlinkRec], t0: float, t1: float) -> Dict[str, float]:
    sel = [r for r in recs if t0 <= r.t0 < t1]
    if len(sel) < 3:
        return {}
    ti, ibi = BlinkSeries.intervals_of(sel)
    to, opn = BlinkSeries.open_of(sel)
    tc, cl = BlinkSeries.closures_of(sel)
    return dict(n=len(sel), rate=len(sel) * 60.0 / (t1 - t0), ibi_med=float(np.median(ibi)),
                open_med=float(np.median(opn)), dur_med=float(np.median(cl)),
                ibi_trend=linear_slope(ti, ibi) * 60.0, open_trend=linear_slope(to, opn) * 60.0,
                dur_trend=linear_slope(tc, cl) * 60000.0)


def _trend_line(ax, t, y, color="#d35400"):
    if len(t) >= 5 and (t.max() - t.min()) >= 60.0:
        a = linear_slope(t, y)
        b = float(np.mean(y)) - a * float(np.mean(t))
        xs = np.array([t.min(), t.max()])
        ax.plot(xs, a * xs + b, "--", color=color, lw=2, label=f"тренд {a * 60.0:+.2f}/хв")
        ax.legend(loc="upper left", fontsize=8, frameon=False)


# ----------------------------------------------------------------------------
# Малювання
# ----------------------------------------------------------------------------
def draw_columns(cols: List[Dict[str, object]], out_png: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(cols)
    fig, axes = plt.subplots(6, n, figsize=(5.6 * n, 15), squeeze=False,
                             gridspec_kw=dict(height_ratios=[1.0, 1.1, 1.1, 1.1, 1.1, 0.25]))
    for j, c in enumerate(cols):
        recs: List[BlinkRec] = c["recs"]  # type: ignore[assignment]
        if not recs:
            continue
        t_end = max(r.t1 for r in recs) + 2.0
        t_beg = min(r.t0 for r in recs) - 1.0
        ax = axes[0][j]
        w_t0 = max(t_beg, t_end - 60.0)
        tw, yw = reconstruct_openness(recs, w_t0, t_end, 30.0)
        ax.plot(tw, yw, color="#e4408e", lw=1.4)
        n60 = sum(1 for r in recs if w_t0 <= r.t0 < t_end)
        rate60 = n60 * 60.0 / max(1.0, t_end - w_t0)
        ax.set_title(f"{c['label']}\nхвиля кліпань, останні 60 с", fontsize=11, fontweight="bold")
        ax.set_ylim(-0.05, 1.1)
        ax.set_ylabel("відкритість повік")
        ax.text(0.01, 0.04, f"{n60} кліпань за {t_end - w_t0:.0f} с ≈ {rate60:.0f} кліп./хв", transform=ax.transAxes, fontsize=9)
        ax = axes[1][j]
        ti, ibi = BlinkSeries.intervals_of(recs)
        ax.plot(ti, ibi, ".-", color="#0aa5c0", lw=0.8, ms=4)
        _trend_line(ax, ti, ibi)
        ax.set_ylabel("інтервал між кліпаннями, с")
        ax = axes[2][j]
        to, opn = BlinkSeries.open_of(recs)
        ax.plot(to, opn, ".-", color="#7d5cd6", lw=0.8, ms=4)
        _trend_line(ax, to, opn)
        ax.set_ylabel("тривалість відкритих очей, с")
        ax = axes[3][j]
        tc, cl = BlinkSeries.closures_of(recs)
        ax.plot(tc, cl * 1000.0, ".-", color="#ff7a1a", lw=0.8, ms=4)
        _trend_line(ax, tc, cl * 1000.0)
        ax.set_ylabel("тривалість кліпання, мс")
        ax = axes[4][j]
        tr_, rr = BlinkSeries.rate_series_of(recs, t_end, 60.0, 5.0, t_beg)
        ax.plot(tr_, rr, color="#d6336c", lw=2)
        r0 = float(c["r0"])  # type: ignore[arg-type]
        ax.axhspan(0.65 * r0, 1.35 * r0, color="#2ecc71", alpha=0.15, label="норма водія ±35 %")
        ax.axhline(r0, color="#2ecc71", lw=1)
        ax.axhline(DRY_RATE_FACTOR * r0, color="#3b82f6", lw=1.4, ls="--",
                   label=f"сухе повітря, пил ≈ {DRY_RATE_FACTOR * r0:.0f}/хв (×{DRY_RATE_FACTOR:g})".replace(".", ","))
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax.set_ylabel("частота, кліп./хв (вікно 60 с)")
        ax = axes[5][j]
        for (t, p) in c["pat"]:  # type: ignore[union-attr]
            ax.axvspan(t, t + 1.0, color=PAT_COL.get(p, "#cccccc"), lw=0)
        ax.set_yticks([])
        ax.set_ylabel("патерн", rotation=0, labelpad=26, fontsize=9)
        for k in range(1, 6):
            axes[k][j].set_xlim(t_beg, t_end)
        axes[5][j].set_xlabel("час, с")
        for k in range(0, 5):
            axes[k][j].grid(alpha=0.25)
    handles = [plt.Rectangle((0, 0), 1, 1, color=PAT_COL[k]) for k in (NORMAL, DRY, FATIGUE, RARE)]
    fig.legend(handles, [PAT_NAME[k] for k in (NORMAL, DRY, FATIGUE, RARE)], loc="lower center", ncol=4, frameon=False)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0.025, 1, 0.97))
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
def demo(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    labels = {"normal": "Норма", "dry": "Сухе повітря (з 200 с)", "fatigue": "Наростання втоми (з 150 с)"}
    cols = []
    for kind in ("normal", "dry", "fatigue"):
        print(f"сценарій {kind} ...", flush=True)
        c = run_scenario(kind)
        c["label"] = labels[kind]
        cols.append(c)
    draw_columns(cols, out / "fig_blink_series.png",
                 "Ряди кліпання на синтетичній моделі водія (лабораторні дані)")
    rows, js = [], {}
    for c in cols:
        recs: List[BlinkRec] = c["recs"]  # type: ignore[assignment]
        t_end = max(r.t1 for r in recs)
        t_beg = min(r.t0 for r in recs)
        mid = t_beg + 0.5 * (t_end - t_beg)
        late = [p for (t, p) in c["pat"] if t >= t_end - 120]  # type: ignore[union-attr]
        share = {k: sum(1 for p in late if p == k) / max(1, len(late)) for k in (NORMAL, DRY, FATIGUE, RARE)}
        sc = [s for (_, s) in c["score"]]  # type: ignore[union-attr]
        a, b = describe(recs, t_beg, mid), describe(recs, mid, t_end)
        js[str(c["kind"])] = dict(first_half=a, second_half=b, pattern_share_last_120s=share,
                                  max_score=float(max(sc) if sc else 0.0))
        rows.append((labels[str(c["kind"])], a, b, share, max(sc) if sc else 0.0))
    md = ["# Ряди кліпання: синтетичні сценарії", "",
          "Дані згенеровано моделлю водія (`driverguard/simulate.py`), а не отримано від реальних людей. "
          "Таблиця показує, як змінюються ряди й чи плутає програма сухість із втомою.", "",
          "| Сценарій | Половина | Частота, 1/хв | Інтервал, с | Відкриті очі, с | Кліпання, мс | Тренд кліпання, мс/хв |",
          "|---|---|---|---|---|---|---|"]
    for (name, a, b, share, mx) in rows:
        for lab, d in (("перша", a), ("друга", b)):
            if d:
                md.append(f"| {name} | {lab} | {d['rate']:.1f} | {d['ibi_med']:.2f} | {d['open_med']:.2f} | "
                          f"{d['dur_med'] * 1000:.0f} | {d['dur_trend']:+.0f} |")
    md += ["", "| Сценарій | Макс. індекс втоми | Патерн в останні 2 хв |", "|---|---|---|"]
    for (name, a, b, share, mx) in rows:
        main = max(share, key=lambda k: share[k])
        md.append(f"| {name} | {mx:.0f} / 100 | {PAT_NAME[main]} ({share[main] * 100:.0f} %) |")
    (out / "blink_series.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "blink_series.json").write_text(json.dumps(js, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(md))
    print(f"\nГрафіки збережено в {out}")
    return 0


def analyze_session(d: Path) -> int:
    p = d / "blinks.csv"
    if not p.exists():
        print(f"Немає {p}. Запустіть програму з поточною версією - вона пише blinks.csv автоматично.")
        return 1
    recs: List[BlinkRec] = []
    pats: List[Tuple[float, str]] = []
    for row in csv.DictReader(open(p, encoding="utf-8")):
        try:
            t0, dur = float(row["t_start"]), float(row["dur"])
            md = row.get("min_open", "")
            recs.append(BlinkRec(t0, dur, float(md) if md not in ("", None) else 0.0))
            pats.append((t0, row.get("pattern") or NONE))
        except (KeyError, ValueError):
            continue
    if len(recs) < 8:
        print("Замало кліпань для аналізу (потрібно щонайменше 8).")
        return 1
    r0 = 60.0 / float(np.median(BlinkSeries.intervals_of(recs)[1]))
    col = dict(label=f"Сеанс {d.name}", recs=recs, pat=[(t, pt) for (t, pt) in pats], r0=r0)
    draw_columns([col], d / "blink_series.png", f"Ряди кліпання: сеанс {d.name}")
    t_beg, t_end = recs[0].t0, recs[-1].t1
    summ = dict(all=describe(recs, t_beg, t_end), first_half=describe(recs, t_beg, 0.5 * (t_beg + t_end)),
                second_half=describe(recs, 0.5 * (t_beg + t_end), t_end))
    (d / "blink_series_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    ti, ibi = BlinkSeries.intervals_of(recs)
    to, opn = BlinkSeries.open_of(recs)
    with open(d / "blink_series_data.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t_start_s", "closure_s", "interval_s", "eyes_open_s"])
        for i, r in enumerate(recs):
            w.writerow([round(r.t0, 3), round(r.dur, 3), round(float(ibi[i - 1]), 3) if i > 0 else "",
                        round(float(opn[i - 1]), 3) if i > 0 else ""])
    print(json.dumps(summ, ensure_ascii=False, indent=2))
    print(f"Графік: {d / 'blink_series.png'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Аналіз рядів кліпання")
    ap.add_argument("session", nargs="?", help="каталог сеансу (з blinks.csv)")
    ap.add_argument("--demo", action="store_true", help="синтетичні сценарії: норма / сухість / втома")
    ap.add_argument("--out", default=str(ROOT / "docs" / "results"))
    a = ap.parse_args()
    if a.demo:
        return demo(Path(a.out))
    if a.session:
        return analyze_session(Path(a.session))
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
