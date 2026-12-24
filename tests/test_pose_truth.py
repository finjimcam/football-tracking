"""Hand-placed joints (issue #78): picking players, validation, PCK, the pipeline match-up, the API."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
for q in (ROOT, ROOT / "tools"):
    sys.path.insert(0, str(q))

import ground_truth as G  # noqa: E402
import pose_truth as P  # noqa: E402
from test_ground_truth import MID, make, root  # noqa: E402,F401


def figure(cid="kp1", frame=10, box=(100, 100, 140, 200), crossing=False):
    """A 100 px player: left joints at x 110, right at x 130, one part every 15 px down."""
    joints = {f"{s}_{p}": [110.0 if s == "left" else 130.0, 110.0 + 15 * i]
              for i, p in enumerate(P.PARTS) for s in ("left", "right")}
    return {"id": cid, "frame": frame, "box": list(box), "src": "t1", "crossing": crossing, "state": "done", "joints": joints}


def coco(c, dx=0.0):
    xy = np.full((17, 2), np.nan)
    for j, i in P.COCO.items():
        if c["joints"].get(j):
            xy[i] = np.array(c["joints"][j]) + [dx, 0]
    return xy


def box(i, x, h, cls="player"):
    return {"id": f"d{i}", "box": [x, 100, x + 20, 100 + h], "cls": cls, "src": f"t{i}", "by": "draft"}


def test_pick_spreads_over_size_and_crowding():
    rec = [box(0, 50, 25), box(1, 100, 40), box(2, 150, 60), box(3, 200, 90), box(4, 300, 40), box(5, 305, 40),
           box(6, 400, 40, "other"), box(7, 0, 40), box(8, 450, 40, None)]  # a coach, one cut off by the edge, one unnamed
    gt = {"width": 640, "height": 360, "clips": [{"id": "gt1", "frames": [1, 2, 3]}],
          "frames": {str(f): {"done": False, "ball": None, "boxes": rec} for f in (1, 2, 3)}}
    six = P.pick(gt, 6)
    assert len({c["src"] for c in six}) == 6 and not {"t6", "t7", "t8"} & {c["src"] for c in six}
    assert sum(c["crossing"] for c in six) == 2
    assert len(P.pick(gt, 40)) == 18  # everybody in every frame, never the same box twice
    assert P.pick(gt, 6) == six and all(c["state"] == "open" and not c["joints"] for c in six)


@pytest.mark.parametrize("change, text", [
    (lambda j: j.pop("left_knee"), "1 joints left"), (lambda j: j.update(nose=[1, 1]), "unknown joint"),
    (lambda j: j.update(left_knee=[9999, 1]), "outside"), (lambda j: j.update(left_knee=["a", 1]), "position"),
    (lambda j: j.update(dict.fromkeys(P.JOINTS)), "skip this player")])
def test_joints_are_checked(change, text):
    j = figure()["joints"]
    assert P.clean_joints(j, 640, 360, "done") == j
    change(j)
    with pytest.raises(G.TruthError, match=text):
        P.clean_joints(j, 640, 360, "done")


def test_pck_by_hand():
    c = figure()
    s = P.pck([(c, coco(c), None)])
    assert s["pck10"] == s["pck05"] == s["sides_free"] == 1 and s["joints"] == 12
    # 8 px off on a 100 px player: inside 10%, outside 5%
    s = P.pck([(c, coco(c, 8), None)])
    assert (s["pck10"], s["pck05"], s["median_error_heights"]) == (1, 0, 0.08)
    # legs mixed up: half the joints are 20 px off, and only the sides are to blame
    xy = coco(c)
    xy[[11, 12, 13, 14, 15, 16]] = xy[[12, 11, 14, 13, 16, 15]]
    s = P.pck([(c, xy, None)])
    assert s["pck10"] == 0.5 and s["sides_free"] == 1 and s["by_part"]["knee"]["pck10"] == 0 == 1 - s["by_part"]["wrist"]["pck10"]
    # a joint nobody could place isn't scored; a player with no pose is twelve misses
    c["joints"]["left_wrist"] = None
    s = P.pck([(c, coco(c), None), (figure("kp2", crossing=True), None, None)])
    assert s["joints"] == 23 and s["pck10"] == round(11 / 23, 4)
    assert s["by_crowding"] == {"clear": {"pck10": 1.0, "n": 11}, "crossing": {"pck10": 0.0, "n": 12}}


def test_confident_joints_are_scored_apart():
    c = figure()
    xy, seen = coco(c), np.ones(17, bool)
    xy[15] += 50
    seen[15] = False
    s = P.pck([(c, xy, seen)])
    assert s["pck10"] == round(11 / 12, 4) and s["pck10_when_confident"] == 1 and s["confident_share"] == round(11 / 12, 4)


def test_pipeline_poses_are_found_by_box():
    a, b, away = figure(), figure("kp2", box=(300, 100, 340, 200)), figure("kp3", frame=11)
    tracks = pd.DataFrame({"frame": 10, "track_id": [7, 8], "x1": [102, 500], "y1": 100, "x2": [142, 540], "y2": 200})
    xy = coco(a)
    poses = pd.DataFrame({"frame": 10, "track_id": 7, "joint_id": range(17), "x": xy[:, 0], "y": xy[:, 1], "status": "observed"})
    items = P.pipeline_items([a, b, away], tracks, poses)
    assert [c["id"] for c, *_ in items] == ["kp1", "kp2"]  # frame 11 was never sampled
    assert items[1][1] is None and P.pck(items)["pck10"] == 0.5


def test_model_runs_on_the_labelled_boxes():
    a, b = figure(), figure("kp2", frame=5)
    calls = []

    def backend(img, boxes):
        calls.append((img, boxes.tolist()))
        return coco(a)[None], np.ones((1, 17))
    s = P.score_backend([a, b], backend, lambda fs: [(f, f"img{f}") for f in fs], 0.3)
    assert s["pck10"] == 1 and calls[0] == ("img5", [b["box"]])
    with pytest.raises(G.TruthError, match="1 of 2"):
        P.score_backend([a, b], backend, lambda fs: [(5, "img5")], 0.3)


def test_api_and_benchmark(root):  # noqa: F811
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import benchmark as B
    from app.server import create_app

    api = TestClient(create_app(root))
    url = f"/api/matches/{MID}/truth-pose"
    make(root)
    assert api.get(url).status_code == 404 and "pose_truth.py sample" in api.get(url).json()["detail"]
    args = ["--match-id", MID, "--tmp-dir", str(root / ".tmp"), "--config-dir", str(root / "config")]
    P.main(["sample", *args, "--players", "5"])
    crops = api.get(url).json()["crops"]
    assert len(crops) == 5
    c = crops[0]
    x1, y1, _, y2 = c["box"]
    joints = {j: [x1 + 5, y1 + 3 * i] for i, j in enumerate(P.JOINTS)}
    put = lambda cid, j, s: api.put(f"{url}/{cid}", json={"joints": j, "state": s})  # noqa: E731
    assert put(c["id"], {"left_hip": None}, "done").status_code == 400
    assert put("kp99", {}, "open").status_code == 404
    assert put(c["id"], joints, "done").json()["state"] == "done"
    assert put(crops[1]["id"], {}, "skipped").status_code == 200
    assert api.get(f"/api/matches/{MID}/truth").json()["pose"] == {"done": 2, "total": 5}
    with pytest.raises(SystemExit, match="2 players are already labelled"):
        P.main(["sample", *args])
    G.main(["sample", *args])  # new clips keep the joints
    assert api.get(url).json()["crops"][0]["joints"] == joints

    inp = B.Inputs(MID, root / ".tmp", root / "config")
    assert "no poses.parquet" in B.ground_truth(inp)["pose_pck"]["status"]
    tid = int(c["src"][1:])
    xy = np.full((17, 2), np.nan)
    for j, i in P.COCO.items():
        xy[i] = joints[j]
    pd.DataFrame({"frame": c["frame"], "track_id": tid, "joint_id": range(17), "x": xy[:, 0], "y": xy[:, 1],
                  "status": "observed"}).to_parquet(root / ".tmp" / MID / "poses.parquet", index=False)
    s = B.ground_truth(inp)["pose_pck"]
    assert s["pck10"] == 1 and s["labelled"] == s["crops"] == 1
    rows = {r[0]: r[4] for r in B.compare({"pose_pck": s}, {"pose_pck": {**s, "pck10": 0.5, "median_error_heights": 0.2}})}
    assert rows["pose_pck.pck10"] == "A" == rows["pose_pck.median_error_heights"]
