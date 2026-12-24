"""tools/compare_detectors.py: the scores that need no labels, and labels when there are some (issue #81)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import compare_detectors as C  # noqa: E402
from detect_frames import nms_free_head  # noqa: E402

A, B, D = [0, 0, 10, 40], [100, 0, 120, 60], [300, 0, 310, 25]


def test_specs():
    assert C.parse_spec("models/yolo26s.pt@1280") == ("models/yolo26s.pt", 1280, "yolo26s_1280", False)
    assert C.parse_spec("yolo26s.pt@1920+nms")[2:] == ("yolo26s_1920_nms", True)
    with pytest.raises(SystemExit):
        C.parse_spec("yolo26s.pt")


def test_panel_keeps_only_what_both_have():
    sure, rest = C.panel_truth(([A, B], [0.9, 0.9]), ([[1, 0, 11, 40], D], [0.8, 0.8]))
    assert sure.tolist() == [[0.5, 0, 10.5, 40]]
    assert sorted(rest.tolist()) == sorted([[float(v) for v in B], [float(v) for v in D]])
    # a weak box backs nobody up, but isn't held against anybody either
    sure, rest = C.panel_truth(([A], [0.9]), ([A], [0.1]))
    assert len(sure) == 0 and len(rest) == 2


def test_flicker_is_a_box_gone_for_one_frame():
    moved = [2, 0, 12, 40]
    assert C.flicker([A, B], [[1, 0, 11, 40]], [moved, B]) == [(40.0, False), (60.0, True)]
    assert C.flicker([A], [], [D]) == []  # not the same person: says nothing


def test_recall_at_precision_picks_the_threshold():
    # two right boxes and a wrong one between them: 95% precision only holds above the wrong one
    fr = [([A, B], [], [A, D, B], [0.9, 0.5, 0.3])]
    assert C.recall_at_precision(fr) == (0.5, 0.9)
    assert C.recall_at_precision([([A], [], [D], [0.9])]) is None


def test_ball_spots_and_recall():
    a = ([[100, 100], [500, 50]], [0.5, 0.9])
    b = ([[104, 100], [900, 50]], [0.4, 0.9])
    assert C.panel_ball(a, b, 13).tolist() == [102, 100]
    assert C.panel_ball(a, ([[104, 100]], [0.05]), 13) is None and C.panel_ball(a, ([], []), 13) is None
    balls = {1: (np.array([[102.0, 105]]), np.array([0.1])), 2: (np.array([[300.0, 0]]), np.array([0.9]))}
    r = C.ball_recall(balls, {1: [102, 100], 2: [102, 100]}, 13)
    assert r == {"n": 2, "recall": 0.5, "recall_conf25": 0.0}


def test_nms_free_head():
    model = lambda **kw: SimpleNamespace(model=SimpleNamespace(model=[SimpleNamespace(**kw)]))  # noqa: E731
    assert nms_free_head(model(one2one_cv2=object()))
    assert not nms_free_head(model(one2one_cv2=None)) and not nms_free_head(model())
    assert nms_free_head(SimpleNamespace(model="yolo26n_openvino_model"))


def test_score_uses_labels_when_there_are_some(tmp_path):
    cfg, out = tmp_path / "config", tmp_path / "out" / "m"
    cfg.mkdir()
    out.mkdir(parents=True)
    box = lambda b, cls="player": {"id": "x", "box": b, "cls": cls, "by": "hand"}  # noqa: E731
    gt = {"version": 1, "match_id": "m", "clips": [], "frames": {
        "10": {"done": True, "boxes": [box(A), box(B), box(D, "other")], "ball": None},
        "20": {"done": False, "boxes": [], "ball": None}}}
    (cfg / "m_ground_truth.json").write_text(json.dumps(gt))
    rows = {"good_1280": [(f, b) for f in (9, 10, 11) for b in (A, B)],
            "poor_1280": [(9, A), (9, B), (10, A), (10, D), (11, A), (11, B)]}
    for n, r in rows.items():
        pd.DataFrame([(f, "player", *b, (b[0] + b[2]) / 2, b[3], 0.9) for f, b in r], columns=C.COLS
                     ).to_parquet(out / f"{n}.parquet")
        (out / f"{n}.json").write_text(json.dumps({"ms_per_frame": 1.0, "vram_mb": 1}))
    res = C.score("m", tmp_path / "out", cfg)
    good, poor = res["models"]["good_1280"], res["models"]["poor_1280"]
    assert res["labelled_frames"] == 1 and res["panel"] is None
    assert good["labels"]["recall"] == 1.0 and good["flicker_miss"] == 0.0
    # the bystander's box is neither right nor wrong
    assert poor["labels"]["recall"] == 0.5 and poor["labels"]["precision"] == 1.0
    assert poor["flicker_miss"] == 0.5
    assert "against labels" in C.table(res)
