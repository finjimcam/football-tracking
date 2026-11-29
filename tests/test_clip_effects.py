"""Issue #66: effects on the Clips panel's clips: marks drawn on part of a clip only,
pauses (a held frame) and magnifiers, saved beside the marks in config/<id>_clips_marks.json
(tools/clip_marks.py) and drawn into the export (tools/export_clips.py)."""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import clip_marks as CM  # noqa: E402
import export_clips as X  # noqa: E402
from test_detect_clips import write_clips  # noqa: E402
from test_lines import FPS, MID, build_synthetic  # noqa: E402

W, H = 1920.0, 1080.0


# ---------------------------------------------------------------- the maths
def test_a_pause_adds_exactly_its_seconds_of_frames():
    tl = CM.timeline(100, 109, [{"at": 104, "s": 2.0}, {"at": 500, "s": 9}], FPS)
    assert len(tl) == 10 + 2 * FPS  # the pause outside the range is ignored
    assert [f for f, _ in tl[:5]] == [100, 101, 102, 103, 104]
    assert all(f == 104 for f, _ in tl[4:5 + 2 * FPS]) and tl[5 + 2 * FPS] == (105, 0)
    assert CM.pause_seconds([{"at": 104, "s": 2.0}, {"at": 500, "s": 9}], 100, 109) == 2.0


def test_magnifier_opens_holds_and_closes():
    z = {"from": 100, "to": 200, "at": [480, 270], "r": 150, "mag": 2.0, "follow": None}
    assert CM.lens_at(z, 99, FPS, W, H) is None and CM.lens_at(z, 100, FPS, W, H) is None  # closed
    assert CM.lens_at(z, 150, FPS, W, H) == pytest.approx((480, 270, 150, 2.0))
    half = CM.lens_at(z, 100 + round(CM.EASE_S * FPS / 2), FPS, W, H)
    assert 0 < half[2] < 150  # opening
    assert CM.lens_at(z, 200, FPS, W, H) is None
    # a followed centre replaces the lens's own; the lens stays on screen
    assert CM.lens_at(z, 150, FPS, W, H, centre=(960, 540))[:2] == (960, 540)
    assert CM.lens_at(dict(z, at=[2500, -40]), 150, FPS, W, H)[:2] == (W, 0)
    assert len(CM.lenses_at([z, dict(z, at=[100, 100])], 150, FPS, W, H)) == 2


def test_magnifier_shows_what_is_under_it_bigger_and_leaves_the_rest():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    cv2.circle(frame, (1020, 540), 6, (255, 255, 255), -1)  # 60 px right of the lens centre
    cv2.circle(frame, (300, 300), 6, (0, 0, 255), -1)        # far outside it
    before = frame.copy()
    CM.draw_lens(frame, 960, 540, 200, 2.0)
    inside = frame[340:741, 760:1161, 0] > 128
    inside[:, :] &= np.hypot(*np.meshgrid(np.arange(401) - 200, np.arange(401) - 200)) < 190  # not the rim
    ys, xs = np.nonzero(inside)
    assert abs(xs.mean() + 760 - 1080) < 2 and abs(ys.mean() + 340 - 540) < 2  # 60 px -> 120 px out
    assert np.array_equal(frame[280:320, 280:320], before[280:320, 280:320])
    assert frame[540, 960 + 200].tolist() == [255, 255, 255]  # the rim


def test_follow_centres_smooth_and_hold_where_the_player_is_lost():
    pts = {f: (7, 0, 0, 100.0 + f, 500.0, "obs") for f in range(0, 20)}
    c = CM.follow_centres({"pts": pts}, 0, 40, (1, 1))
    assert c[10] == pytest.approx((110, 500 - CM.FOLLOW_LIFT))
    assert c[40] == c[26]  # not seen after frame 19 (+7 smoothing): held
    assert CM.follow_centres(None, 0, 3, (5, 6))[2] == (5, 6)


def test_ranged_marks_and_the_reveal_on_a_pause():
    slots = [{"line": "back", "anchors": [[0, 1]], "from": 50, "to": 60}, {"line": "hl", "anchors": [[0, 2]]}]
    items = [("back", 1, 1, 1, 1, "obs", 0), ("hl", 1, 1, 1, 2, "obs", 1)]
    assert [i[6] for i in X.marks_on(items, slots, 40, 0, set(), 15)] == [1]
    assert [i[6] for i in X.marks_on(items, slots, 55, 0, set(), 15)] == [0, 1]
    # paused on frame 50, where the back line starts: it appears 15 frames into the hold
    assert [i[6] for i in X.marks_on(items, slots, 50, 3, {50}, 15)] == [1]
    assert [i[6] for i in X.marks_on(items, slots, 50, 15, {50}, 15)] == [0, 1]


def test_cleaning_effects():
    assert CM.clean_slots([{"line": "hl", "anchors": [[5, 1]], "from": 0, "to": 999}], 10, 100) == [
        {"line": "hl", "anchors": [[5, 1]]}]  # the whole clip: no range kept
    assert CM.clean_slots([{"line": "hl", "anchors": [[5, 1]], "from": 80, "to": 20}], 10, 100)[0]["from"] == 20
    assert CM.clean_pauses([{"at": 20, "s": 1}, {"at": 20, "s": 2}, {"at": 15}], 10, 100) == [
        {"at": 15, "s": 3.0}, {"at": 20, "s": 2.0}]
    with pytest.raises(ValueError):
        CM.clean_pauses([{"at": 5, "s": 1}], 10, 100)
    with pytest.raises(ValueError):
        CM.clean_pauses([{"at": 20, "s": 60}], 10, 100)
    z = CM.clean_lenses([{"from": 20, "to": 50, "at": [-5, 5], "r": 5, "mag": 9, "follow": 4}], 10, 100, 2, W, H)[0]
    assert (z["at"], z["r"], z["mag"], z["follow"]) == ([0, 5], CM.MIN_LENS_R, CM.MAX_MAG, None)
    assert CM.clean_lenses([{"from": 20, "to": 50, "at": [5, 5]}], 10, 100, 0, W, H)[0]["mag"] == 2.0
    with pytest.raises(ValueError):
        CM.clean_lenses([{"from": 20, "to": 21, "at": [500, 500]}], 10, 100, 0, W, H)


def test_older_marks_files_load_and_saving_marks_keeps_effects(tmp_path):
    p = tmp_path / "m_clips_marks.json"
    p.write_text(json.dumps({"clips": {"a": {"slots": [{"line": "hl", "anchors": [[1, 2]]}]}}}))
    assert CM.load_marks(p) == {"a": [{"line": "hl", "anchors": [[1, 2]]}]}
    assert CM.load_effects(p)["a"]["pauses"] == []
    eff = CM.load_effects(p)
    eff["a"]["pauses"] = [{"at": 3, "s": 2.0}]
    CM.save_effects(p, eff)
    CM.save_marks(p, {"a": []})  # the phase-style save of slots only
    assert CM.load_effects(p)["a"] == {"slots": [], "pauses": [{"at": 3, "s": 2.0}], "lenses": []}
    raw = json.loads(p.read_text())["clips"]["a"]
    assert "lenses" not in raw  # empty lists aren't written


def test_full_frame_zooms_from_before_load_as_magnifiers(tmp_path):
    p = tmp_path / "m_clips_marks.json"
    p.write_text(json.dumps({"clips": {"a": {"zooms": [
        {"from": 10, "to": 100, "box": [868.6, 316.6, 152.6], "follow": None}]}}}))
    (lens,) = CM.load_effects(p)["a"]["lenses"]
    assert lens["at"] == [868.6, 316.6] and lens["r"] == pytest.approx(152.6) and lens["mag"] == 2.0
    CM.save_effects(p, CM.load_effects(p))
    assert list(json.loads(p.read_text())["clips"]["a"]) == ["slots", "lenses"]  # the old key goes


# ---------------------------------------------------------------- app + export
@pytest.fixture
def root(tmp_path):
    r = build_synthetic(tmp_path)
    write_clips(r)
    return r


@pytest.fixture
def client(root):
    from fastapi.testclient import TestClient

    from app.jobs import JobRunner
    from app.server import create_app
    return TestClient(create_app(root, runner=JobRunner(root, nice_heavy=False), warm=False))


def first_two(d):
    f = next(int(k) for k, v in sorted(d["rows"].items(), key=lambda kv: int(kv[0])) if len(v) >= 2)
    return f, d["rows"][str(f)][0][0], d["rows"][str(f)][1][0]


def test_effects_api(client, root):
    base = f"/api/matches/{MID}/clips/corner-100"
    d = client.get(base).json()
    assert d["pauses"] == [] and d["lenses"] == [] and d["effects"]["ease_s"] == CM.EASE_S
    f, t1, t2 = first_two(d)
    client.post(f"{base}/marks", json={"action": "highlight", "frame": f, "tid": t1})
    r = client.post(f"{base}/marks", json={"action": "line", "frame": f, "tid": t2}).json()
    slots = r["slots"]
    slots[1].update({"from": 90, "to": 120})
    r = client.post(f"{base}/marks", json={"action": "set", "slots": slots, "pauses": [{"at": 90, "s": 2}],
                                           "lenses": [{"from": 70, "to": 130, "at": [320, 180], "r": 100,
                                                       "mag": 2.5, "follow": 0}]})
    assert r.status_code == 200, r.text
    r = r.json()
    assert (r["slots"][1]["from"], r["slots"][1]["to"]) == (90, 120)
    assert r["pauses"] == [{"at": 90, "s": 2.0}] and r["lenses"][0]["follow"] == 0 and r["lenses"][0]["mag"] == 2.5
    # tapping more marks keeps the effects, and the magnifier keeps following the same player
    r = client.post(f"{base}/marks", json={"action": "highlight", "frame": f, "tid": t1}).json()  # highlight off
    assert [s["line"] for s in r["slots"]] == ["back"] and r["lenses"][0]["follow"] is None and r["pauses"]
    assert (r["slots"][0]["from"], r["slots"][0]["to"]) == (90, 120)  # the range stays with its mark
    # bad effects are refused and nothing changes
    assert client.post(f"{base}/marks", json={"action": "set", "pauses": [{"at": 5000, "s": 2}]}).status_code == 409
    assert client.post(f"{base}/marks", json={"action": "set", "lenses": [{"from": 70}]}).status_code == 409
    assert client.get(base).json()["pauses"] == [{"at": 90, "s": 2.0}]
    s = client.get(f"/api/matches/{MID}/clips", params={"team": "team_a"}).json()
    c = s["groups"][0]["kinds"][2]["clips"][0]
    assert (c["n_marks"], c["n_effects"], c["pause_s"]) == (1, 3, 2.0)
    # clear takes everything off
    r = client.post(f"{base}/marks", json={"action": "clear"}).json()
    assert r["slots"] == [] and r["pauses"] == [] and r["lenses"] == []
    assert json.loads((root / "config" / f"{MID}_clips_marks.json").read_text())["clips"] == {}


def test_export_plays_pauses_and_magnifiers(client, root):
    base = f"/api/matches/{MID}/clips/corner-100"
    d = client.get(base).json()
    f, t1, _ = first_two(d)
    client.post(f"{base}/marks", json={"action": "highlight", "frame": f, "tid": t1})
    client.post(f"{base}/marks", json={"action": "set", "pauses": [{"at": 100, "s": 1.5}],
                                       "lenses": [{"from": 60, "to": 160, "at": [320, 180], "r": 80, "mag": 2,
                                                   "follow": 0}]})
    client.put(f"/api/matches/{MID}/clips/shot-300/export", json={"keep": False})
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "export_clips.py"), "--match-id", MID, "--team", "team_a"],
                       cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    z = zipfile.ZipFile(root / "outputs" / "videos" / f"{MID}_team_a_clips.zip")
    z.extractall(root / "unz")
    rows = pd.read_csv(root / "unz" / "clips.csv")
    assert rows["pauses"].tolist() == [1] and rows["magnifiers"].tolist() == [1]
    assert rows["seconds"].iat[0] == round(101 / FPS + 1.5, 1)
    cap = cv2.VideoCapture(str(root / "unz" / rows["file"].iat[0]))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    assert len(frames) == 101 + round(1.5 * FPS)
    held = frames[41:41 + round(1.5 * FPS)]  # frame 100 is the 41st: held, picture unchanged
    assert all(np.abs(h[:-X.BAR_H].astype(int) - held[0][:-X.BAR_H].astype(int)).mean() < 2 for h in held)
