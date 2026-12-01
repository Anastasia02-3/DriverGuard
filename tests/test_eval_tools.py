"""Перевірка допоміжних інструментів: розбір міток відео та метрики (без запуску камери/MediaPipe)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_labels_from_folders_and_rldd(tmp_path):
    ev = _load("eval_videos")
    for rel in ("alert/a.mp4", "drowsy/b.mp4", "бадьорий/c.avi", "Fold1/07/0.mov", "Fold1/07/5.mov",
                "Fold1/07/10.mov", "other/x.mp4", "alert/notes.txt"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"0")
    got = {str(p.relative_to(tmp_path)).replace("\\", "/"): lab for p, lab in ev.find_videos(tmp_path, None, False)}
    assert got == {"alert/a.mp4": "alert", "drowsy/b.mp4": "drowsy", "бадьорий/c.avi": "alert",
                   "Fold1/07/0.mov": "alert", "Fold1/07/10.mov": "drowsy"}
    with5 = {str(p.relative_to(tmp_path)).replace("\\", "/"): lab for p, lab in ev.find_videos(tmp_path, None, True)}
    assert with5["Fold1/07/5.mov"] == "drowsy"


def test_labels_from_csv(tmp_path):
    ev = _load("eval_videos")
    (tmp_path / "v1.mp4").write_bytes(b"0")
    (tmp_path / "v2.mp4").write_bytes(b"0")
    csvf = tmp_path / "labels.csv"
    csvf.write_text("file,label\nv1.mp4,alert\nv2.mp4,drowsy\nmissing.mp4,alert\n", encoding="utf-8")
    got = sorted((p.name, lab) for p, lab in ev.find_videos(tmp_path, csvf, False))
    assert got == [("v1.mp4", "alert"), ("v2.mp4", "drowsy")]


def test_decision_and_metrics():
    ev = _load("eval_videos")
    rows = [
        {"label": "drowsy", "max_stage": 2, "share_tired_plus": 0.3},
        {"label": "drowsy", "max_stage": 1, "share_tired_plus": 0.05},     # пропущений сонний
        {"label": "alert", "max_stage": 0, "share_tired_plus": 0.0},
        {"label": "alert", "max_stage": 1, "share_tired_plus": 0.2},       # хибна тривога
    ]
    for r in rows:
        r["pred"] = ev.decide(r)
    m = ev.metrics(rows)
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (1, 1, 1, 1)
    assert m["accuracy"] == 0.5 and m["sensitivity"] == 0.5 and m["specificity"] == 0.5
