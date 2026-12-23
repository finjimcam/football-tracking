"""Hand-checked labels (issue #78): sampling, validation, the scores, MOT round trip, the Label API."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
for q in (ROOT, ROOT / "tools"):
    sys.path.insert(0, str(q))

import ground_truth as G  # noqa: E402

MID = "synthetic_gt_1234abcd"
FPS, N = 25, 3000


def bx(x, y=100, h=40):
    return [x, y, x + 16, y + h]


@pytest.fixture
def root(tmp_path):
    """12 players (6 a side), a referee and a coach walking slowly; no calibration."""
    mdir = tmp_path / ".tmp" / MID
    mdir.mkdir(parents=True)
    (tmp_path / "config").mkdir()
    (tmp_path / "videos").mkdir()
    (mdir / "meta.json").write_text(json.dumps({"match_id": MID, "video": str(tmp_path / "x.mp4"), "fps": FPS,
                                                "frame_count": N, "duration_s": N / FPS, "width": 640, "height": 360,
                                                "config": {}}))
    f = np.repeat(np.arange(N), 14)
    t = np.tile(np.arange(1, 15), N)
    x = 40.0 * t + (f % 50) * 0.1
    df = pd.DataFrame({"frame": f, "t_s": f / FPS, "track_id": t, "class": "player", "x1": x, "y1": 100.0,
                       "x2": x + 16, "y2": 140.0, "foot_x": x + 8, "foot_y": 140.0, "conf": 0.9})
    df.drop(columns="track_id").to_parquet(mdir / "detections.parquet", index=False)
    df.assign(kit="team_a", tracklet=t.astype(float), pitch_x=50.0, pitch_y=30.0).to_parquet(
        mdir / "tracks.parquet", index=False)
    pd.DataFrame({"frame": np.arange(N), "x1": 300.0, "y1": 200.0, "x2": 306.0, "y2": 206.0,
                  "interp": False}).to_parquet(mdir / "ball_track.parquet", index=False)
    players = {f"{'a' if i <= 6 else 'b'}{i}": {"team": "team_a" if i <= 6 else "team_b", "number": i, "name": f"P{i}",
                                                "track_ids": [i]} for i in range(1, 13)}
    (mdir / "player_map.json").write_text(json.dumps({"players": players, "ignored_tracks": [
        {"track_id": 13, "reason": "official"}, {"track_id": 14, "reason": "off_pitch"}]}))
    return tmp_path


def make(root):
    gt = G.sample(MID, root / ".tmp", root / "config")
    G.save_truth(gt, root / "config")
    return gt


def score(root):
    return G.score(MID, root / ".tmp", root / "config")


def test_sample_drafts_todays_names(root):
    gt = make(root)
    assert len(gt["clips"]) >= 2 and all(len(c["frames"]) == 10 for c in gt["clips"])
    s = sorted(c["start"] for c in gt["clips"])
    assert min(np.diff(s)) >= 60 * FPS or len(s) == 1
    rec = gt["frames"][str(gt["clips"][0]["frames"][0])]
    assert not rec["done"] and len(rec["boxes"]) == 14  # detections under a tracked box aren't added twice
    who = {b["src"]: b for b in rec["boxes"]}
    assert (who["t3"]["team"], who["t3"]["number"]) == ("team_a", 3) and who["t13"]["cls"] == "official"
    assert who["t14"]["cls"] == "other" and rec["ball"]["xy"] == [303.0, 203.0]
    assert score(root) is None  # drafts never count


def test_rows_without_a_box_are_left_out():
    t = pd.DataFrame({"class": "player", "x1": [1.0, np.nan, 2.0, 3.0], "status": [None, None, "detected", "predicted"]})
    assert G.real_boxes(t)["x1"].tolist() == [1.0, 2.0]


def test_scores_after_corrections(root):
    gt = make(root)
    c = gt["clips"][0]
    for f in c["frames"]:
        gt["frames"][str(f)]["done"] = True
    G.save_truth(gt, root / "config")
    r = score(root)
    assert r["detection"]["recall"] == 1 and r["detection"]["precision"] == 1 and r["detection"]["ap50"] == 1
    assert r["tracking"]["hota"] == 1 and r["tracking"]["idf1"] == 1
    assert r["names"]["right"] == 1 and r["ball"]["found"] == 1 and r["boxes_corrected_by_hand"] == 0
    # Fin's corrections: 3 is really 20, a player the detector missed, and the ball was elsewhere
    for f in c["frames"]:
        rec = gt["frames"][str(f)]
        next(b for b in rec["boxes"] if b["src"] == "t3").update(number=20, by="hand")
        rec["boxes"].append({"id": "h1", "box": bx(20, 250, 25), "cls": "player", "team": "team_b", "number": 30,
                             "src": None, "by": "hand"})
        rec["ball"] = {"state": "visible", "xy": [50, 50], "by": "hand"}
    G.save_truth(gt, root / "config")
    r = score(root)
    assert r["names"]["wrong"] == pytest.approx(1 / 13, abs=1e-3)
    assert r["names"]["no_box"] == pytest.approx(1 / 13, abs=1e-3)
    assert r["detection"]["recall"] == pytest.approx(13 / 14, abs=1e-3)
    assert r["detection"]["recall_by_height"]["<30px"] == {"recall": 0.0, "n": 10}
    assert r["detection"]["precision"] == 1  # the coach's box is ignored, not a false alarm
    assert r["tracking"]["idf1"] == pytest.approx(2 * 12 / 25, abs=1e-3)  # ids, not names: 3 -> 20 costs nothing here
    assert r["ball"]["found"] == 0 and r["ball"]["wrong_place"] == 1


def test_tracking_scores_by_hand():
    """One person, 4 frames, the tracker changes id half way. Perfect boxes."""
    b = [bx(10)]
    fr = [("s", ["p"], b, [1 if i < 2 else 2], b) for i in range(4)]
    r = G.tracking_scores(fr)
    assert r["deta"] == 1 and r["assa"] == pytest.approx(0.5) and r["hota"] == pytest.approx(0.5 ** 0.5, abs=1e-4)
    assert r["idf1"] == pytest.approx(0.5)
    # the same ids in another clip are other people
    assert G.tracking_scores([("s1", ["p"], b, [1], b), ("s2", ["p"], b, [2], b)])["assa"] == 1
    # nothing tracked, and a false track
    assert G.tracking_scores([("s", ["p"], b, [], [])])["hota"] == 0
    assert G.tracking_scores([("s", ["p"], b, [1, 2], [bx(10), bx(300)])])["deta"] == pytest.approx(0.5)


def test_detection_scores_by_hand():
    # confident hit, confident miss, and a hit below the operating confidence
    r = G.detection_scores([([bx(10), bx(100)], [], [bx(10), bx(300), bx(100)], [0.9, 0.8, 0.1])])
    assert r["recall"] == 0.5 and r["precision"] == 0.5
    assert r["ap50"] == pytest.approx(0.5 + 0.5 * 2 / 3, abs=1e-3)
    # two boxes on one player: the second is a false alarm; one on an ignored person isn't
    r = G.detection_scores([([bx(10)], [bx(200)], [bx(10), bx(11), bx(200)], [0.9, 0.8, 0.7])])
    assert r["precision"] == 0.5 and r["recall"] == 1


@pytest.mark.parametrize("change, text", [
    ({"cls": None}, "say who"), ({"team": None}, "needs a team"), ({"number": 8}, "two boxes"),
    ({"box": [1, 1, 1, 1]}, "too small"), ({"box": [1, 2, float("nan"), 9]}, "four numbers"), ({"id": "2"}, "unique")])
def test_done_frames_are_checked(change, text):
    b = [{"id": "1", "box": bx(10), "cls": "player", "team": "team_a", "number": 7, "by": "hand"},
         {"id": "2", "box": bx(60), "cls": "player", "team": "team_a", "number": 8, "by": "hand"}]
    assert len(G.clean_boxes(b, 640, 360, True)) == 2
    b[0].update(change)
    with pytest.raises(G.TruthError, match=text):
        G.clean_boxes(b, 640, 360, True)


def test_mot_round_trip(root, tmp_path):
    gt = make(root)
    c = gt["clips"][0]
    f0 = str(c["frames"][0])
    for f in c["frames"][:3]:
        gt["frames"][str(f)]["done"] = True
    gt["frames"][f0]["boxes"][4].update(number=None)
    before = json.loads(json.dumps(gt["frames"][f0]["boxes"]))
    assert G.export_mot(gt, tmp_path / "mot") == 1
    d = tmp_path / "mot" / c["id"]
    rows = (d / "gt" / "gt.txt").read_text().splitlines()
    assert len(rows) == 3 * 14 and "seqLength=3" in (d / "seqinfo.ini").read_text()
    assert G.import_mot(gt, tmp_path / "mot") == 3
    after = gt["frames"][f0]
    key = lambda b: (b["cls"], b.get("team"), b.get("number"))  # noqa: E731
    assert after["done"] and [key(b) for b in after["boxes"]] == [key(b) for b in before]
    assert np.allclose([b["box"] for b in after["boxes"]], [b["box"] for b in before], atol=0.11)
    # a new id drawn in the other tool: nobody's named it, so the frame is open again
    (d / "gt" / "gt.txt").write_text("\n".join(rows + ["1,99,10,10,20,40,1,1,1.0"]) + "\n")
    G.import_mot(gt, tmp_path / "mot")
    assert not gt["frames"][f0]["done"] and gt["frames"][f0]["boxes"][-1]["cls"] is None


def test_label_api(root):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from app.server import create_app

    api = TestClient(create_app(root))
    url = f"/api/matches/{MID}/truth"
    assert api.get(url).status_code == 404
    make(root)
    s = api.get(url).json()
    cid = s["clips"][0]["id"]
    c = api.get(f"{url}/{cid}").json()
    f, g = c["frames"][:2]
    lab = c["labels"][str(f)]
    # the box called 3 is 20; the answer goes to the clip's other open frames
    r = api.post(f"{url}/{cid}/who", json={"src": "t3", "cls": "player", "team": "team_a", "number": 20}).json()
    assert r["named"] == 10
    assert next(b for b in r["labels"][str(g)]["boxes"] if b["src"] == "t3")["number"] == 20
    # 4 is already on another box everywhere: nothing changes
    assert api.post(f"{url}/{cid}/who", json={"src": "t3", "cls": "player", "team": "team_a", "number": 4}).json()["named"] == 0
    bad = [dict(b) for b in lab["boxes"]]
    bad[0]["cls"] = None
    assert api.put(f"{url}/{cid}/{f}", json={"boxes": bad, "ball": lab["ball"], "done": True}).status_code == 400
    assert api.put(f"{url}/{cid}/{f}", json={"boxes": lab["boxes"], "ball": None, "done": True}).status_code == 400
    r = api.put(f"{url}/{cid}/{f}", json={"boxes": lab["boxes"], "ball": {"state": "hidden", "by": "hand"}, "done": True})
    assert r.status_code == 200 and r.json()["done"] == 1
    assert api.put(f"{url}/{cid}/7777777", json={"boxes": [], "done": False}).status_code == 404
    # done frames keep their names when a track is renamed
    api.post(f"{url}/{cid}/who", json={"src": "t5", "cls": "other"})
    c = api.get(f"{url}/{cid}").json()
    assert next(b for b in c["labels"][str(f)]["boxes"] if b["src"] == "t5")["cls"] == "player"
    assert next(b for b in c["labels"][str(g)]["boxes"] if b["src"] == "t5")["cls"] == "other"


def test_benchmark_section(root):
    import benchmark as B
    gt = make(root)
    inp = B.Inputs(MID, root / ".tmp", root / "config")
    assert B.ground_truth(inp)["hota"]["status"].startswith("needs ground-truth")
    for f in gt["clips"][0]["frames"]:
        gt["frames"][str(f)]["done"] = True
    G.save_truth(gt, root / "config")
    out = B.ground_truth(inp)
    assert out["hota"]["hota"] == 1 and out["names"]["right"] == 1 and out["labels"]["frames_done"] == 10
    assert out["pose_pck"]["status"].startswith("needs ground-truth")
    worse = json.loads(json.dumps(out))
    worse["hota"]["hota"], worse["names"]["wrong"] = 0.5, 0.2
    rows = {r[0]: r[4] for r in B.compare({"ground_truth": out}, {"ground_truth": worse})}
    assert rows["ground_truth.hota.hota"] == "A" and rows["ground_truth.names.wrong"] == "A"
