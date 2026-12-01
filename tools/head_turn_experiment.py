"""Повороти голови: погляди в дзеркала, на світлофор і машини на перехресті.

Перевіряє два правила, які з'явились після тесту на справжній камері (23.11):
  1) якщо голова повернута від камери більше ніж на 45°, повіки не оцінюються (на такому повороті MediaPipe
     вгадує точки повік, і EAR падає, ніби очі закриті);
  2) "Дивіться на дорогу" тільки за один погляд убік від 3 с або серію поглядів разом 10 с за 30 с
     (Euro NCAP), і тільки від 20 км/год. Раніше тривога вмикалась уже через 1,5 с погляду вбік.

У моделі водія є погляди в дзеркала (25-50°, до ~2 с) і на перехрестях (50-70°, до ~2 с) з похибкою
вимірювання повік на сильному повороті. Порівнюємо нову логіку і ту саму логіку без правила 1.

    python tools/head_turn_experiment.py            # повний прогін (~7 хв на 2 ядрах)
    python tools/head_turn_experiment.py --quick
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from driverguard.config import Config  # noqa: E402
from driverguard.fatigue import FatigueEngine  # noqa: E402
from driverguard.simulate import PROFILES, SyntheticDriver, plan_alert  # noqa: E402

OLD_STATE_S = 1.5   # з якої тривалості погляду вбік вмикалась тривога в старій версії (половина від 3 с)


def _cfg(rule: bool) -> Config:
    c = Config()
    if not rule:
        c.thresholds.eye_yaw_max_deg = 999.0
        c.thresholds.eye_yaw_back_deg = 998.0
    return c


def _episodes(ts, gap: float = 5.0) -> int:
    n, last = 0, -1e9
    for t in ts:
        if t - last > gap:
            n += 1
        last = t
    return n


def run_alert(args):
    """Бадьорий водій 80 км/год: хибні тривоги втоми й відволікання."""
    name, seed, dur, rule = args
    eng = FatigueEngine(_cfg(rule))
    drv = SyntheticDriver(PROFILES[name], plan_alert(dur), fps=30.0, seed=seed)
    fat, dis, old_dis, micro, turned, frames = [], [], [], 0, 0, 0
    for obs in drv.stream():
        st = eng.update(obs, 80.0)
        if st.calibrating or not st.calibrated:
            continue
        frames += 1
        turned += int(st.eyes_turned)
        micro += sum(1 for e in st.events if e.kind in ("microsleep", "sleep"))
        if st.alert_level >= 2:
            (dis if st.alert_reason == "distraction" else fat).append(st.t)
        h = eng.head                                          # що зробило б старе правило "1,5 с":
        down_open = h.down and (h._open_sum / max(1, h._open_n)) >= 0.5      # погляд униз при відкритих очах
        if (h.away and (st.t - h.t_away) >= OLD_STATE_S) or (down_open and (st.t - h.t_down) >= OLD_STATE_S):
            if st.alert_level < 2 or st.alert_reason == "distraction":
                old_dis.append(st.t)
    checks = sum(1 for (_, k, _) in drv.truth_events if k == "traffic_check")
    mirrors = sum(1 for (_, k, _) in drv.truth_events if k == "mirror")
    return dict(profile=name, seed=seed, rule=rule, hours=(dur - 25.0) / 3600.0, fatigue_alarms=_episodes(fat),
                false_microsleeps=micro, distraction_alarms=_episodes(dis), old_rule_distraction=_episodes(old_dis),
                traffic_checks=checks, mirror_glances=mirrors, turned_share=turned / max(1, frames))


def run_progressive(args):
    """Наростання сонливості: повнота та точність мікроснів."""
    sys.path.insert(0, str(ROOT / "tools"))
    import evaluate as E  # noqa: WPS433
    name, seed, rule = args
    if not hasattr(E, "_orig_Config"):
        E._orig_Config = E.Config
    # той самий експеримент, що в evaluate.py; процеси пулу перевикористовуються, тож конфіг ставимо щоразу
    E.Config = E._orig_Config if rule else (lambda: _cfg(False))
    r = E.exp_progressive((name, seed, 30.0))
    return dict(profile=name, seed=seed, rule=rule, gt=r["gt_micro"], hit=r["micro_hit"], fp=r["micro_fp"],
                total=r["micro_total"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "docs" / "results"))
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    a = ap.parse_args()
    seeds = [0, 1] if a.quick else [0, 1, 2, 3]
    dur = 420 if a.quick else 900
    names = list(PROFILES)
    with ProcessPoolExecutor(a.workers) as ex:
        al = list(ex.map(run_alert, [(n, s, dur, r) for r in (False, True) for n in names for s in seeds]))
        pr = list(ex.map(run_progressive, [(n, s, r) for r in (False, True) for n in names for s in seeds]))
    R = {"alert": al, "progressive": pr}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "head_turns.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    def agg(rows, key):
        return sum(r[key] for r in rows)

    lines = ["# Повороти голови: дзеркала, світлофор, перехрестя", "",
             "Синтетична модель водія: 6 типів зовнішності × %d повтори, 80 км/год. Бадьорий водій дивиться в дзеркала "
             "(25-50°) і на перехрестях (50-70°), кожен погляд до ~2 с; на поворотах від 30° точки повік "
             "вимірюються з помилкою, як у MediaPipe на реальній камері." % len(seeds), "",
             "| Показник | Без правила повороту | З правилом повороту |", "|---|---|---|"]
    a0 = [r for r in al if not r["rule"]]
    a1 = [r for r in al if r["rule"]]
    hours = agg(a1, "hours")
    lines += [
        f"| Годин бадьорого водіння | {agg(a0, 'hours'):.1f} | {hours:.1f} |",
        f"| Погляди на перехрестях / в дзеркала | {agg(a0, 'traffic_checks')} / {agg(a0, 'mirror_glances')} | "
        f"{agg(a1, 'traffic_checks')} / {agg(a1, 'mirror_glances')} |",
        f"| Хибні «мікросни» | {agg(a0, 'false_microsleeps')} | {agg(a1, 'false_microsleeps')} |",
        f"| Хибні тривоги втоми (рівень ≥ 2) | {agg(a0, 'fatigue_alarms')} | {agg(a1, 'fatigue_alarms')} |",
        f"| «Дивіться на дорогу»: нове правило (3 с / 10 с за 30 с) | {agg(a0, 'distraction_alarms')} | "
        f"{agg(a1, 'distraction_alarms')} |",
        f"| «Дивіться на дорогу»: старе правило (1,5 с) | {agg(a0, 'old_rule_distraction')} | "
        f"{agg(a1, 'old_rule_distraction')} |",
        f"| Частка кадрів, коли повіки не оцінюються | 0 % | {100 * float(np.mean([r['turned_share'] for r in a1])):.1f} % |",
    ]
    p0 = [r for r in pr if not r["rule"]]
    p1 = [r for r in pr if r["rule"]]
    for tag, rows in (("Без правила", p0), ("З правилом", p1)):
        gt, hit, fp, tot = agg(rows, "gt"), agg(rows, "hit"), agg(rows, "fp"), agg(rows, "total")
        lines.append(f"\n**Наростання сонливості, {tag.lower()}:** істинних мікроснів {gt}, виявлено {hit} "
                     f"(повнота {100 * hit / max(1, gt):.0f} %); подій «мікросон» {tot}, з них хибних {fp} "
                     f"(точність {100 * (1 - fp / max(1, tot)):.0f} %).")
    lines += ["", "Ціна правила: мікросон, що збігся в часі з різким поворотом голови понад 45°, у цей момент не видно "
              "(очі камера не бачить); програма побачить закриті очі, щойно голова повернеться.",
              "", "Обмеження: це модель, а не записи реальних водіїв; дзеркала від інших поглядів убік програма не "
              "відрізняє (немає розмітки салону), а без GPS/OBD вважає, що авто їде."]
    (out / "head_turns.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
