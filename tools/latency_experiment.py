#!/usr/bin/env python3
"""Експеримент "час реакції": через скільки секунд після закриття очей вмикається тривога.

Порівнюємо дві версії налаштувань:
  * "було": мікросон від 1,0 с, без раннього попередження, без тривоги, коли голова падає;
  * "стало": попередження "відкрийте очі" від 0,5 с, мікросон від 0,7 с, тривога, коли голова падає.

Для кожної частоти кадрів (10/15/20/30 к/с) і кожного типу зовнішності (6 профілів синтетичної моделі
водія) програма спершу калібрується і 45 с "їде" бадьоро, а потім:
  1) очі закриваються на 3 с, і ми фіксуємо час першого попередження (рівень 2) і гучної тривоги (рівень 3);
  2) звичайні кліпання 0,10-0,40 с: перевіряємо, що жодне не дає попередження (хибні тривоги);
  3) "голова впала": очі закриті 0,7 с, потім обличчя зникає з кадру, міряємо час до гучної тривоги.

Дані синтетичні (модель simulate.py), тож це перевірка логіки алгоритму, а не клінічні дані.
Запуск:  python tools/latency_experiment.py [--out docs/results]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from driverguard.config import Config  # noqa: E402
from driverguard.fatigue import FatigueEngine  # noqa: E402
from driverguard.simulate import PROFILES, SyntheticDriver, plan_alert  # noqa: E402
from driverguard.tracker import Observation  # noqa: E402

FPS_LIST = (10, 15, 20, 30)
SEEDS = (0, 1, 2)
NORMAL_BLINKS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)


def make_engine(variant: str) -> FatigueEngine:
    cfg = Config()
    if variant == "old":
        cfg.thresholds.microsleep_s = 1.0
        cfg.thresholds.warn_closure_s = 99.0            # раннього попередження не було
    eng = FatigueEngine(cfg)
    if variant == "old":
        eng._asleep_out_of_frame = lambda st: False     # type: ignore[method-assign]  # тривоги "голова впала" тоді не було
    return eng


def warm(eng: FatigueEngine, prof: str, fps: float, seed: int) -> float:
    drv = SyntheticDriver(PROFILES[prof], plan_alert(45, distractors=False), fps=fps, seed=seed)
    t = 0.0
    for obs in drv.stream():
        t = eng.update(obs, 90.0).t
    return t


def frame(t: float, ear: Optional[float], rng: np.random.Generator, noise: float) -> Observation:
    if ear is None:
        return Observation(t=t, face=False)
    return Observation(t=t, face=True, ear=max(0.0, ear + rng.normal(0, noise)), mar=0.04, pitch=6.0, yaw=-3.0,
                       pose_ok=True, iod=110.0, frame_wh=(640, 360))


def run_closure(variant: str, prof: str, fps: float, seed: int) -> Dict[str, Optional[float]]:
    eng = make_engine(variant)
    t0 = warm(eng, prof, fps, seed)
    m = PROFILES[prof]
    rng = np.random.default_rng(seed + 100)
    out: Dict[str, Optional[float]] = {"warn": None, "alarm": None}
    for i in range(1, int(3.0 * fps) + 1):
        st = eng.update(frame(t0 + i / fps, m.ear_closed, rng, m.ear_noise), 90.0)
        dt = i / fps
        if st.alert_level >= 2 and out["warn"] is None:
            out["warn"] = dt
        if st.alert_level >= 3 and out["alarm"] is None:
            out["alarm"] = dt
    return out


def run_blinks(variant: str, prof: str, fps: float, seed: int) -> int:
    """Скільки звичайних кліпань (0,10-0,40 с) викликали попередження рівня 2+ (мають бути 0)."""
    eng = make_engine(variant)
    t = warm(eng, prof, fps, seed)
    m = PROFILES[prof]
    rng = np.random.default_rng(seed + 200)
    false_alarms = 0
    for dur in NORMAL_BLINKS:
        hit = False
        n_closed = max(1, int(round(dur * fps)))
        for k in range(int(2.5 * fps)):
            t += 1.0 / fps
            ear = m.ear_closed if k < n_closed else m.ear_open
            st = eng.update(frame(t, ear, rng, m.ear_noise), 90.0)
            if st.alert_level >= 2 and st.alert_reason in ("eyes_closing", "microsleep", "head_drop"):
                hit = True
        false_alarms += int(hit)
    return false_alarms


def run_head_drop(variant: str, prof: str, fps: float, seed: int) -> Optional[float]:
    """Очі закриті 0,7 с, потім голова падає (обличчя зникає). Час від зникнення обличчя до рівня 3."""
    eng = make_engine(variant)
    t0 = warm(eng, prof, fps, seed)
    m = PROFILES[prof]
    rng = np.random.default_rng(seed + 300)
    n_closed = int(round(0.7 * fps))
    for i in range(1, n_closed + 1):
        eng.update(frame(t0 + i / fps, m.ear_closed, rng, m.ear_noise), 90.0)
    t_lost = t0 + n_closed / fps
    for i in range(1, int(8.0 * fps) + 1):
        st = eng.update(frame(t_lost + i / fps, None, rng, 0.0), 90.0)
        if st.alert_level >= 3:
            return i / fps
    return None


def summarize(vals: List[Optional[float]]) -> Dict[str, Optional[float]]:
    ok = [v for v in vals if v is not None]
    if not ok:
        return {"median": None, "min": None, "max": None, "missed": len(vals)}
    return {"median": round(float(np.median(ok)), 3), "min": round(min(ok), 3), "max": round(max(ok), 3),
            "missed": len(vals) - len(ok)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "docs" / "results"))
    ap.add_argument("--quick", action="store_true", help="1 профіль, 1 повтор (для перевірки)")
    ap.add_argument("--plot-only", action="store_true", help="лише перемалювати графік і таблицю з latency.json")
    a = ap.parse_args()
    if a.plot_only:
        out = Path(a.out)
        res0 = json.loads((out / "latency.json").read_text(encoding="utf-8"))
        write_md(res0, out / "latency.md")
        plot(res0, out / "fig_reaction.png")
        return 0
    profs = ["european"] if a.quick else list(PROFILES)
    seeds = SEEDS[:1] if a.quick else SEEDS
    res: Dict[str, Dict] = {"fps": list(FPS_LIST), "profiles": profs, "seeds": list(seeds), "variants": {}}
    for variant in ("old", "new"):
        v: Dict[str, Dict] = {}
        for fps in FPS_LIST:
            warns, alarms, drops, fa = [], [], [], 0
            for prof in profs:
                for seed in seeds:
                    r = run_closure(variant, prof, fps, seed)
                    warns.append(r["warn"])
                    alarms.append(r["alarm"])
                    drops.append(run_head_drop(variant, prof, fps, seed))
                    fa += run_blinks(variant, prof, fps, seed)
            v[str(fps)] = {"warn": summarize(warns), "alarm": summarize(alarms), "head_drop": summarize(drops),
                           "false_alarms": fa, "normal_blinks_tested": len(profs) * len(seeds) * len(NORMAL_BLINKS)}
            print(f"[{variant}] {fps} к/с: попередження {v[str(fps)]['warn']['median']} с, "
                  f"тривога {v[str(fps)]['alarm']['median']} с, голова впала {v[str(fps)]['head_drop']['median']} с, "
                  f"хибних {fa}", flush=True)
        res["variants"][variant] = v
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "latency.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(res, out / "latency.md")
    plot(res, out / "fig_reaction.png")
    print("Збережено:", out / "latency.md", out / "fig_reaction.png")
    return 0


def _f(x: Optional[float]) -> str:
    return "—" if x is None else f"{x:.2f}".replace(".", ",")


def write_md(res: Dict, path: Path) -> None:
    o, n = res["variants"]["old"], res["variants"]["new"]
    L = ["# Час реакції на закриття очей", "",
         f"Синтетична модель водія: {len(res['profiles'])} типів зовнішності × {len(res['seeds'])} повтори на кожну "
         "частоту кадрів. Значення - медіана, с (у дужках мін.–макс.).", "",
         "| к/с | Було: тривога | Стало: попередження | Стало: тривога | Голова впала: було | Голова впала: стало | Хибні тривоги на звичайних кліпаннях (стало) |",
         "|---|---|---|---|---|---|---|"]
    for fps in res["fps"]:
        a, b = o[str(fps)], n[str(fps)]

        def cell(d):
            return f"{_f(d['median'])} ({_f(d['min'])}–{_f(d['max'])})" + (f", пропущено {d['missed']}" if d["missed"] else "")
        L.append(f"| {fps} | {cell(a['alarm'])} | {cell(b['warn'])} | {cell(b['alarm'])} | {cell(a['head_drop'])} | "
                 f"{cell(b['head_drop'])} | {b['false_alarms']} з {b['normal_blinks_tested']} |")
    L += ["", "**Висновок.** Раннє попередження вмикається приблизно за 0,5 с після закриття очей, гучна тривога - "
          "приблизно за 0,7 с (раніше - за 1 с). Якщо водій засинає й голова падає з кадру, тривога вмикається "
          "майже одразу, а не через 6 с. Звичайні кліпання тривалістю до 0,4 с тривог не викликають.", "",
          "Обмеження: дані згенеровано моделлю, а не записано з реальних водіїв; на реальних відео затримка "
          "додатково залежить від частоти кадрів камери й швидкодії комп'ютера (див. рядок «Продуктивність» у журналі)."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def plot(res: Dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    o, n = res["variants"]["old"], res["variants"]["new"]
    fps = res["fps"]
    series = [("Було: гучна тривога", [o[str(f)]["alarm"]["median"] for f in fps], "#2a78d6"),
              ("Стало: попередження", [n[str(f)]["warn"]["median"] for f in fps], "#eb6834"),
              ("Стало: гучна тривога", [n[str(f)]["alarm"]["median"] for f in fps], "#1baf7a")]
    drops = [("Було", [o[str(f)]["head_drop"]["median"] for f in fps], "#2a78d6"),
             ("Стало", [n[str(f)]["head_drop"]["median"] for f in fps], "#1baf7a")]
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#b9b8b3", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), facecolor="#fcfcfb")
    x = np.arange(len(fps))
    for ax, data, title, w in ((axes[0], series, "Закриття очей: через скільки вмикається сигнал", 0.26),
                               (axes[1], drops, "Голова впала з кадру: до гучної тривоги", 0.34)):
        ax.set_facecolor("#fcfcfb")
        k = len(data)
        for j, (name, vals, col) in enumerate(data):
            vv = [np.nan if v is None else v for v in vals]
            pos = x + (j - (k - 1) / 2) * w
            bars = ax.bar(pos, vv, w - 0.03, color=col, label=name, edgecolor="#fcfcfb", linewidth=2)
            for b, v in zip(bars, vv):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}".replace(".", ","),
                            ha="center", va="bottom", fontsize=9, color="#52514e")
        ax.set_xticks(x, [f"{f} к/с" for f in fps])
        ax.set_ylabel("секунди після події")
        ax.set_title(title, fontsize=12, color="#0b0b0b", loc="left")
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        top = max(v for _, vals, _ in data for v in vals if v is not None)
        ax.set_ylim(0, top * 1.15)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:g}".replace(".", ",")))
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=k)
    fig.text(0.01, 0.01, f"Синтетична модель водія: {len(res['profiles'])} типів зовнішності × "
             f"{len(res['seeds'])} повтори на кожну частоту кадрів; медіана.",
             fontsize=9, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
