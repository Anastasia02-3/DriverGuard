#!/usr/bin/env python3
"""Аналіз записаного сеансу: графіки індексу втоми, швидкості та подій.

Використання: python tools/analyze_session.py sessions/<каталог_сеансу>
"""
import csv
import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    d = Path(sys.argv[1])
    rows = list(csv.DictReader(open(d / "metrics.csv", encoding="utf-8")))
    if not rows:
        print("Порожній журнал")
        return 1
    print("Колонки:", ", ".join(rows[0].keys()))
    ev = []
    p = d / "events.jsonl"
    if p.exists():
        ev = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    kinds = {}
    for e in ev:
        kinds[e.get("kind")] = kinds.get(e.get("kind"), 0) + 1
    print("Події:", kinds)
    sp = d / "summary.json"
    if sp.exists():
        print("Підсумок:", json.dumps(json.loads(sp.read_text(encoding="utf-8")), ensure_ascii=False, indent=1)[:1500])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не встановлено - графіки пропущено")
        return 0
    t = [float(r["t"]) for r in rows]
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    ax[0].plot(t, [float(r.get("score", 0) or 0) for r in rows], color="tab:blue")
    ax[0].set_ylabel("Індекс втоми")
    ax[1].plot(t, [float(r.get("speed_kmh", 0) or 0) for r in rows], color="tab:green")
    ax[1].set_ylabel("Швидкість, км/год")
    ax[1].set_xlabel("Час, с")
    for e in ev:
        if e.get("kind") in ("microsleep", "sleep", "yawn", "nod"):
            ax[0].axvline(e["t"], color="r" if e["kind"] in ("microsleep", "sleep") else "orange", alpha=.4)
    fig.tight_layout()
    out = d / "analysis.png"
    fig.savefig(out, dpi=130)
    print("Графік:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
