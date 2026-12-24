"""Pitch markings (issue #78): the points, frame picking, validation, the error in metres, the API."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
for q in (ROOT, ROOT / "tools"):
    sys.path.insert(0, str(q))

import ground_truth as G  # noqa: E402
import pitch_truth as T  # noqa: E402
from _pitch import pitch_polylines, project, world_to_image_h  # noqa: E402
from test_ground_truth import MID, N, make, root  # noqa: E402,F401

WH = (1280, 720)


def camera(pan=0.0, f=1100.0):
    """Pitch -> image for a camera 22 m up, 40 m behind the near touchline."""
    return world_to_image_h((52.5, 108.0, -22.0), 0.0, pan, np.radians(20), f, (640, 360))


def calibration(n=N, drift=0.0):
    H = np.stack([np.linalg.inv(camera(0.3 * np.sin(i / 200))) for i in range(n)])
    if drift:  # the pitch comes out `drift` metres too far right
        H = np.array([[1, 0, drift], [0, 1, 0], [0, 0, 1]]) @ H
    return {"pitch_length": 105.0, "pitch_width": 68.0, "frame_index": np.arange(n), "frame_H": H,
            "keyframes": [{"frame": 1500}]}


def label(frames, calib):
    """Click every marking where a perfect calibration says it is."""
    marks = T.markings()
    for c in frames:
        Hw = np.linalg.inv(T.homography(calib, c["frame"]))
        c["points"] = {k: project(Hw, [marks[k][1]])[0][0].tolist() for k in c["ask"]}
        c["state"] = "done"
    return frames


def test_markings_lie_on_the_painted_lines():
    lines = pitch_polylines()
    marks = T.markings()
    assert len(marks) == 31 and len({w for w, _ in marks.values()}) == 31
    for k, (_, p) in marks.items():
        if k.endswith("_spot"):
            continue
        near = 0
        for q in lines.values():  # a crossing is on two lines, or is a corner of one
            a, d = q[:-1], np.diff(q, axis=0)
            t = np.clip(((p - a) * d).sum(1) / (d ** 2).sum(1), 0, 1)
            near += int((np.hypot(*(a + t[:, None] * d - p).T) < 0.03).sum())
        assert near >= 2, k


def test_frames_are_spread_and_only_ask_for_what_is_in_view():
    cal = calibration()
    fr = T.sample(cal, *WH, 25, n_frames=6)
    assert len(fr) == 6 and T.sample(cal, *WH, 25, n_frames=6) == fr
    assert all(i * 480 <= c["frame"] <= (i + 1) * 520 for i, c in enumerate(fr))
    assert all(abs(c["frame"] - 1500) > 50 and 3 <= len(c["ask"]) <= 5 for c in fr)
    marks = T.markings()
    for c in fr:
        xy, ok = project(np.linalg.inv(T.homography(cal, c["frame"])), [marks[k][1] for k in c["ask"]])
        assert ok.all() and (xy >= 0).all() and (xy <= WH).all()
    assert all(c["frame"] >= 2000 for c in T.sample(cal, *WH, 25, [(2000, 2900)], n_frames=3))
    with pytest.raises(G.TruthError, match="enough markings"):
        T.sample(cal, *WH, 25, min_marks=30)


def test_error_in_metres():
    cal = calibration()
    fr = label(T.sample(cal, *WH, 25, n_frames=6), cal)
    s = T.score_points(fr, cal)
    assert s["median_error_m"] < 1e-6 and s["within_half_m"] == 1 and s["frames"] == 6 and 0 < s["one_px_m"] < 1
    # the same clicks against a calibration that is 0.8 m out
    s = T.score_points(fr, calibration(drift=0.8))
    assert s["median_error_m"] == s["p90_error_m"] == 0.8 and s["within_half_m"] == 0 and s["within_1m"] == 1
    assert sum(b["n"] for b in s["by_side"].values()) == s["markings"]


def test_absent_is_a_miss_and_cant_tell_is_not_scored():
    cal = calibration()
    fr = label(T.sample(cal, *WH, 25, n_frames=2), cal)
    n = sum(len(c["ask"]) for c in fr)
    fr[0]["points"] = {k: T.ABSENT for k in fr[0]["ask"]}
    fr[1]["points"][fr[1]["ask"][0]] = None
    s = T.score_points(fr, cal)
    assert s["markings"] == n - 1 and s["absent"] == len(fr[0]["ask"])
    assert s["within_1m"] == round((len(fr[1]["ask"]) - 1) / (n - 1), 4)
    assert s["worst_frame"] == {"id": "pl1", "median_error_m": None}
    fr[1]["state"] = "open"
    json.dumps(T.score_points(fr, cal), allow_nan=False)
    fr[0]["state"] = "skipped"
    assert T.score_points(fr, cal) is None


@pytest.mark.parametrize("pts, text", [
    ({"halfway_far": [1, 2]}, "1 markings left"), ({"left_spot": [1, 2]}, "isn't asked"),
    ({"halfway_far": [1, 9999], "centre_spot": None}, "outside"), ({"halfway_far": "here", "centre_spot": None}, "position")])
def test_points_are_checked(pts, text):
    ask = ["halfway_far", "centre_spot"]
    assert T.clean_points({"halfway_far": "absent", "centre_spot": [1, 2.004]}, ask, *WH, "done")["centre_spot"] == [1, 2]
    with pytest.raises(G.TruthError, match=text):
        T.clean_points(pts, ask, *WH, "done")


def test_api_and_benchmark(root):  # noqa: F811
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import benchmark as B
    from app.server import create_app

    gt = make(root)
    H = np.linalg.inv(world_to_image_h((52.5, 108.0, -22.0), 0.0, 0.0, np.radians(20), 550, (320, 180)))
    np.savez(root / "h.npz", frames=np.arange(N), H=np.repeat(H[None], N, 0))
    (root / "config" / f"{MID}_calibration.json").write_text(json.dumps(
        {"mode": "dynamic", "pitch_length": 105.0, "pitch_width": 68.0, "frame_homographies": str(root / "h.npz")}))
    api = TestClient(create_app(root))
    url = f"/api/matches/{MID}/truth-pitch"
    assert api.get(url).status_code == 404 and "pitch_truth.py sample" in api.get(url).json()["detail"]
    args = ["--match-id", MID, "--tmp-dir", str(root / ".tmp"), "--config-dir", str(root / "config")]
    T.main(["sample", *args, "--frames", "3"])
    d = api.get(url).json()
    assert len(d["frames"]) == 3 and set(d["frames"][0]["ask"]) <= set(d["markings"]) and len(d["lines"]) > 8
    c = d["frames"][0]
    pts = label([dict(c)], T.load_calibration(MID, root / "config"))[0]["points"]
    put = lambda i, p, s: api.put(f"{url}/{i}", json={"points": p, "state": s})  # noqa: E731
    assert put(c["id"], {}, "done").status_code == 400 and put("pl99", {}, "open").status_code == 404
    assert put(c["id"], pts, "done").json()["state"] == "done"
    assert api.get(f"/api/matches/{MID}/truth").json()["pitch"] == {"done": 1, "total": 3}
    with pytest.raises(SystemExit, match="1 frames are already labelled"):
        T.main(["sample", *args])
    G.main(["sample", *args])  # new clips keep the markings
    assert api.get(url).json()["frames"][0]["points"] and gt["clips"]

    s = B.ground_truth(B.Inputs(MID, root / ".tmp", root / "config"))["pitch_position_error"]
    assert s["median_error_m"] < 0.01 and s["within_half_m"] == 1
    worse = {**s, "median_error_m": 2.0, "within_half_m": 0.1, "one_px_m": 9.0}
    rows = {r[0].removeprefix("g.pitch_position_error."): r[4] for r in B.compare({"g": {"pitch_position_error": s}}, {"g": {"pitch_position_error": worse}})}
    assert rows["median_error_m"] == "A" == rows["within_half_m"] and rows["one_px_m"] == ""
