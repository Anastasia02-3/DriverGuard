#!/usr/bin/env python3
"""Оцінка алгоритмів DriverGuard на синтетичній моделі водія.

Дані згенерувала лабораторна модель (simulate.py), справжніх водіїв тут немає. Результати показують, як
поводяться алгоритми (адаптація до зовнішності, частота хибних тривог, затримка виявлення), але клінічної
перевірки вони не замінюють.

Запуск:  python tools/evaluate.py [--quick] [--out docs/results]
Результат: results.json, results.md та PNG-графіки у каталозі --out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from driverguard.config import Config  # noqa: E402
from driverguard.core_types import Stage  # noqa: E402
from driverguard.fatigue import FatigueEngine  # noqa: E402
from driverguard.simulate import PROFILES, SyntheticDriver, plan_alert, plan_progressive  # noqa: E402

MERGE_S = 10.0           # тривоги ближче за 10 с вважаємо одним епізодом
FIXED_EAR = 0.21         # класичний фіксований поріг EAR із літератури (Soukupová & Čech, 2016)


def merge_episodes(times, gap=MERGE_S):
    eps = []
    for t in sorted(times):
        if not eps or t - eps[-1] > gap:
            eps.append(t)
    return eps


class FixedBaseline:
    """Класичний підхід без адаптації: EAR < 0.21 протягом 1 с дає тривогу; PERCLOS(EAR<0.21, 60 с) > 0.15."""

    def __init__(self):
        self.t_closed = None
        self.win = []
        self.alarms = []
        self._last_perclos_alarm = -1e9

    def update(self, obs):
        if not obs.face:
            self.t_closed = None
            return
        t = obs.t
        if obs.ear < FIXED_EAR:
            if self.t_closed is None:
                self.t_closed = t
            elif t - self.t_closed >= 1.0:
                self.alarms.append(t)
        else:
            self.t_closed = None
        self.win.append((t, obs.ear < FIXED_EAR))
        while self.win and self.win[0][0] < t - 60.0:
            self.win.pop(0)
        if t > 60.0 and len(self.win) > 10:
            p = sum(1 for _, c in self.win if c) / len(self.win)
            if p > 0.15 and t - self._last_perclos_alarm > MERGE_S:
                self.alarms.append(t)
                self._last_perclos_alarm = t


# ----------------------------------------------------------------------------
# Експерименти (виконуються у підпроцесах)
# ----------------------------------------------------------------------------
def exp_false_alarms(args):
    name, seed, dur, fps = args
    eng = FatigueEngine(Config())
    drv = SyntheticDriver(PROFILES[name], plan_alert(dur), fps=fps, seed=seed)
    base = FixedBaseline()
    fat, dis, stage_up = [], [], []
    mx = 0.0
    rates = []
    for obs in drv.stream():
        st = eng.update(obs, 80.0)
        base.update(obs)
        if st.calibrating or not st.calibrated:
            continue
        mx = max(mx, st.score)
        if st.alert_level >= 2:
            (dis if st.alert_reason == "distraction" else fat).append(st.t)
        if st.stage >= Stage.TIRED:
            stage_up.append(st.t)
        if st.t > 120:
            rates.append(st.blink_rate)
    hours = max(1e-9, (dur - 25.0) / 3600.0)
    base_eps = merge_episodes([t for t in base.alarms if t > 25.0])
    return dict(profile=name, seed=seed, hours=hours,
                fatigue_alarms=len(merge_episodes(fat)), distraction_alarms=len(merge_episodes(dis)),
                tired_episodes=len(merge_episodes(stage_up)), max_score=mx,
                baseline_alarms=len(base_eps), blink_rate=float(np.mean(rates)) if rates else 0.0,
                true_rate=PROFILES[name].blink_rate)


def exp_progressive(args):
    name, seed, fps = args
    start, ramp, dur = 90.0, 600.0, 820.0
    cfg_th = Config().thresholds
    eng = FatigueEngine(Config())
    drv = SyntheticDriver(PROFILES[name], plan_progressive(dur, start=start, ramp=ramp), fps=fps, seed=seed)
    base = FixedBaseline()
    plan = drv.plan
    first = {"L25": None, "L50": None, "L80": None, "tired": None, "drowsy": None, "critical": None, "micro": None}
    score_tl, level_tl = [], []
    gt_runs, run_t0 = [], None
    hy_runs, hy_t0 = [], None        # ті самі закриття за порогами з гістерезисом (для оцінки точності)
    micro_events = []
    for i, obs in enumerate(drv.stream()):
        st = eng.update(obs, 80.0)
        base.update(obs)
        t = st.t
        L = plan.L(t)
        for k, thr in (("L25", .25), ("L50", .5), ("L80", .8)):
            if first[k] is None and L >= thr:
                first[k] = t
        if first["tired"] is None and st.stage >= Stage.TIRED and t > 25:
            first["tired"] = t
        if first["drowsy"] is None and st.stage >= Stage.DROWSY:
            first["drowsy"] = t
        if first["critical"] is None and st.stage >= Stage.CRITICAL:
            first["critical"] = t
        for e in st.events:
            if e.kind == "microsleep":
                micro_events.append(e.t)
        if i % int(fps) == 0:
            score_tl.append((t, st.score))
            level_tl.append((t, L))
        lat = getattr(obs, "latent", None)
        if lat is not None:
            # істина: повіки закриті щонайменше на 70 % (визначення PERCLOS P70) безперервно
            o_lat = lat["openness"]
            if hy_t0 is None and o_lat < cfg_th.blink_enter:
                hy_t0 = t
            elif hy_t0 is not None and o_lat > cfg_th.blink_exit:
                hy_runs.append((hy_t0, t))
                hy_t0 = None
            if run_t0 is None and o_lat < cfg_th.closed_p70:
                run_t0 = t
            elif run_t0 is not None and o_lat >= cfg_th.closed_p70:
                gt_runs.append((run_t0, t))
                run_t0 = None
    if run_t0 is not None:
        gt_runs.append((run_t0, drv.t))
    M = cfg_th.microsleep_s                                # поріг мікросну з налаштувань (зараз 0,7 с; раніше 1,0 с)
    gt_long = [(a, b) for a, b in gt_runs if b - a >= M]
    hit = 0
    for a, b in gt_long:                                   # повнота: строга істина (глибоке закриття ≥ M)
        if any(a + M - 0.3 <= te <= b + 0.8 for te in micro_events):
            hit += 1
    hy_long = [(a, b) for a, b in hy_runs if b - a >= M - 0.1]  # точність: хибна, якщо поблизу немає закриття ≥ M-0,1 с
    fp = sum(1 for te in micro_events if not any(a + M - 0.2 <= te <= b + 0.8 for a, b in hy_long))
    b_eps = merge_episodes([t for t in base.alarms if t > 25.0])
    onset = first["L25"]
    b_before = [t for t in b_eps if onset is not None and t < onset]       # тривоги до початку сонливості = хибні
    b_after = [t for t in b_eps if onset is not None and t >= onset]
    return dict(profile=name, seed=seed, first=first, gt_micro=len(gt_long), micro_hit=hit, micro_fp=fp, micro_total=len(micro_events),
                baseline_first=(b_after[0] if b_after else None), baseline_false=len(b_before), baseline_alarms=len(b_eps),
                timeline=dict(score=score_tl, level=level_tl) if seed == 0 else None)


def exp_fps(args):
    fps, seed = args
    eng = FatigueEngine(Config())
    drv = SyntheticDriver(PROFILES["european"], plan_alert(300), fps=fps, seed=seed, )
    for obs in drv.stream():
        st = eng.update(obs, 80.0)
    return dict(fps=fps, seed=seed, detected=int(st.blinks_total), rate=float(st.blink_rate), true_rate=PROFILES["european"].blink_rate)


# ----------------------------------------------------------------------------
def exp_psd(out_dir: Path):
    """Спектральна густина потужності сигналу EAR: бадьорий / сонливий (Welch)."""
    from scipy.signal import welch
    res = {}
    for label, L in (("alert", 0.0), ("drowsy", 0.9)):
        from driverguard.simulate import Plan
        drv = SyntheticDriver(PROFILES["european"], Plan(label, 200, lambda t, L=L: L, False), fps=30, seed=7)
        x = np.array([o.ear for o in drv.stream() if o.face])
        x = x - x.mean()
        f, p = welch(x, fs=30.0, nperseg=512)
        res[label] = (f, p)
    return res


def exp_perf(image_path: str = ""):
    import cv2
    from driverguard.models import load_model_bytes
    from driverguard.tracker import FaceTracker
    out = {}
    data, _ = load_model_bytes()
    img = None
    for cand in (Path(image_path) if image_path else None, ROOT / "tests" / "data" / "face.jpg"):
        if cand is not None and cand.exists():
            img = cv2.imread(str(cand))
            break
    if img is None:
        return {"note": "немає тестового зображення з обличчям"}
    for w in (320, 480, 640, 960):
        h = int(img.shape[0] * w / img.shape[1])
        fr = cv2.resize(img, (w, h))
        tr = FaceTracker(Config().processing, data)
        ts = []
        faces = 0
        for i in range(120):
            t0 = time.perf_counter()
            o = tr.process(fr, i / 30.0)
            ts.append((time.perf_counter() - t0) * 1000)
            faces += int(o.face)
        tr.close()
        ts = np.array(ts[10:])
        out[f"{w}x{h}"] = dict(mean_ms=float(ts.mean()), p95_ms=float(np.percentile(ts, 95)), faces=faces)
    eng = FatigueEngine(Config())
    drv = SyntheticDriver(PROFILES["european"], plan_alert(120), fps=30, seed=1)
    obs_list = list(drv.stream())
    t0 = time.perf_counter()
    for o in obs_list:
        eng.update(o, 70.0)
    out["engine_us_per_frame"] = (time.perf_counter() - t0) / len(obs_list) * 1e6
    return out


# ----------------------------------------------------------------------------
def make_plots(R, psd, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 130})
    names = list(PROFILES)
    # 1. Хибні тривоги
    fa = R["false_alarms"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.38
    x = np.arange(len(names))
    ours = [np.mean([r["fatigue_alarms"] / r["hours"] for r in fa if r["profile"] == n]) for n in names]
    base = [np.mean([r["baseline_alarms"] / r["hours"] for r in fa if r["profile"] == n]) for n in names]
    ax.bar(x - w / 2, base, w, label=f"Фіксований поріг EAR<{FIXED_EAR}", color="#c0504d")
    ax.bar(x + w / 2, ours, w, label="DriverGuard (адаптивний)", color="#4f81bd")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20)
    ax.set_ylabel("Хибних тривог на годину")
    ax.set_title("Бадьорий водій: хибні тривоги за типами зовнішності")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig_false_alarms.png")
    plt.close(fig)
    # 2. Часова шкала прогресивної втоми
    tl = next((r["timeline"] for r in R["progressive"] if r["timeline"] and r["profile"] == "european"), None)
    if tl:
        t, s = zip(*tl["score"])
        t2, L = zip(*tl["level"])
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        ax.plot(t, s, color="#4f81bd", label="Індекс втоми (0–100)")
        ax.plot(t2, np.array(L) * 100, "--", color="#7f7f7f", label="Істинний рівень сонливості (модель)")
        for thr, c in ((25, "#9bbb59"), (43, "#f79646"), (70, "#c0504d")):
            ax.axhline(thr, color=c, lw=.8, alpha=.8)
        ax.set_xlabel("Час, с")
        ax.set_ylabel("Індекс / рівень")
        ax.set_title("Наростання сонливості: відгук індексу втоми")
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(out_dir / "fig_progressive.png")
        plt.close(fig)
    # 3. Затримки виявлення
    pr = R["progressive"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    stages = ["tired", "drowsy", "critical"]
    labels = ["Втома", "Сонливість", "Критично"]
    vals = []
    for s in stages:
        v = [r["first"][s] - r["first"]["L25"] for r in pr if r["first"][s] is not None and r["first"]["L25"] is not None]
        vals.append(v)
    ax.boxplot([v if v else [np.nan] for v in vals], showmeans=True)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(labels)
    ax.axhline(0, color="k", lw=.8)
    ax.set_ylabel("Час від L=0,25 до стадії, с")
    ax.set_title("Затримка виявлення стадій (усі профілі та зерна)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_latency.png")
    plt.close(fig)
    # 4. PSD
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for k, (f, p) in psd.items():
        ax.semilogy(f, p, label="бадьорий" if k == "alert" else "сонливий")
    ax.set_xlim(0, 6)
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("ЩСП сигналу EAR")
    ax.set_title("Спектр сигналу EAR (метод Велча)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig_psd.png")
    plt.close(fig)
    # 5. FPS
    fr = R["fps"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    fps_list = sorted({r["fps"] for r in fr})
    m = [np.mean([r["rate"] for r in fr if r["fps"] == f]) for f in fps_list]
    ax.plot(fps_list, m, "o-", label="виміряна")
    ax.axhline(PROFILES["european"].blink_rate, color="k", ls="--", label="істинна")
    ax.set_xlabel("Частота кадрів, к/с")
    ax.set_ylabel("Кліпань за хвилину")
    ax.set_title("Точність частоти кліпань залежно від FPS")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig_fps.png")
    plt.close(fig)


def write_md(R, out_dir: Path):
    names = list(PROFILES)
    fa = R["false_alarms"]
    L = ["# Результати експериментів (синтетична модель водія)\n"]
    L.append("## 1. Хибні тривоги (бадьорий водій)\n")
    L.append("| Профіль | Тривог/год DriverGuard | Тривог/год фіксований поріг | Макс. індекс | Кліпань/хв (виміряно / істинно) |")
    L.append("|---|---|---|---|---|")
    for n in names:
        rr = [r for r in fa if r["profile"] == n]
        L.append(f"| {n} | {np.mean([r['fatigue_alarms'] / r['hours'] for r in rr]):.2f} | "
                 f"{np.mean([r['baseline_alarms'] / r['hours'] for r in rr]):.1f} | "
                 f"{np.max([r['max_score'] for r in rr]):.1f} | {np.mean([r['blink_rate'] for r in rr]):.1f} / {rr[0]['true_rate']:.0f} |")
    tot_h = sum(r["hours"] for r in fa)
    L.append(f"\nУсього змодельовано {tot_h:.1f} год бадьорого водіння: DriverGuard — "
             f"{sum(r['fatigue_alarms'] for r in fa)} тривог про втому, фіксований поріг — {sum(r['baseline_alarms'] for r in fa)}.")
    L.append("Модель водія дивиться в дзеркала (25–50°) і на перехрестях (50–70°), погляди до ~2 с; на поворотах від 30° "
             "точки повік вимірюються з помилкою, як у MediaPipe на реальній камері. Окреме порівняння «з правилом повороту "
             "голови і без нього» - `tools/head_turn_experiment.py` → `head_turns.md`.\n")
    pr = R["progressive"]
    L.append("## 2. Виявлення наростаючої сонливості\n")
    for key, lab in (("tired", "Стадія «Втома»"), ("drowsy", "Стадія «Сонливість»"), ("critical", "Стадія «Критично»")):
        v = [r["first"][key] - r["first"]["L25"] for r in pr if r["first"][key] is not None and r["first"]["L25"] is not None]
        det = len(v)
        L.append(f"- {lab}: виявлено у {det}/{len(pr)} прогонів, затримка від L=0,25: "
                 f"{(np.mean(v) if v else float('nan')):.0f} ± {(np.std(v) if v else float('nan')):.0f} с")
    bl = [r["baseline_first"] - r["first"]["L25"] for r in pr if r["baseline_first"] is not None and r["first"]["L25"] is not None]
    L.append(f"- Фіксований поріг: після початку сонливості тривога є у {len(bl)}/{len(pr)} прогонів, середня затримка {np.mean(bl) if bl else float('nan'):.0f} с; "
             f"проте до початку сонливості (бадьорий водій) подано {sum(r['baseline_false'] for r in pr)} хибних тривог на {len(pr)} прогонів.\n")
    gt = sum(r["gt_micro"] for r in pr)
    hit = sum(r["micro_hit"] for r in pr)
    fp = sum(r["micro_fp"] for r in pr)
    L.append("## 3. Мікросни\n")
    tot = sum(r["micro_total"] for r in pr)
    M = Config().thresholds.microsleep_s
    ms, ms1 = f"{M:g}".replace(".", ","), f"{M - 0.1:g}".replace(".", ",")
    L.append(f"- Поріг мікросну: {ms} с.")
    L.append(f"- Істинних мікроснів (повіки закриті ≥ 70 % безперервно ≥ {ms} с за моделлю): {gt}; виявлено: {hit} "
             f"(повнота {100 * hit / max(1, gt):.0f} %).")
    L.append(f"- Усього подій «мікросон»: {tot}; з них без закриття ≥ {ms1} с поблизу: {fp} "
             f"(точність {100 * (tot - fp) / max(1, tot):.0f} %). Такі події - здебільшого два швидкі закриття поспіль "
             f"із проміжком < 0,3 с, які детектор «склеює» в одне.\n")
    L.append("## 4. Продуктивність\n")
    for k, v in R["perf"].items():
        L.append(f"- {k}: {v}")
    if "note" not in R["perf"]:
        L.append("\n(Заміряно на фото з обличчям; швидкодія трекера від порогів не залежить.)")
    (out_dir / "results.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "docs" / "results"))
    ap.add_argument("--image", default="", help="фото обличчя для заміру швидкодії трекера")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = list(PROFILES)
    seeds = [0, 1] if a.quick else [0, 1, 2, 3]
    dur = 420 if a.quick else 900
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        fa = list(ex.map(exp_false_alarms, [(n, s, dur, 30.0) for n in names for s in seeds]))
        pr = list(ex.map(exp_progressive, [(n, s, 30.0) for n in names for s in seeds]))
        fp = list(ex.map(exp_fps, [(f, s) for f in (10, 15, 24, 30, 60) for s in seeds]))
    psd = exp_psd(out)
    perf = exp_perf(a.image)
    R = dict(false_alarms=fa, progressive=pr, fps=fp, perf=perf)
    make_plots(R, psd, out)
    write_md(R, out)
    (out / "results.json").write_text(json.dumps(R, ensure_ascii=False, default=float, indent=1), encoding="utf-8")
    print(f"Готово за {time.time() - t0:.0f} с -> {out}")
    print((out / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
