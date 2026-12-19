"""estimate_pose.py (#76): box selection, coordinate mapping, output schema,
resumable chunks and the contact sheet, with a fake backend (no onnxruntime,
torch or video needed)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import pandas as pd

import estimate_pose as ep

MID = "synthpose"
W, H = 320, 240


def _match(tmp_path, n_frames=12):
    mdir = tmp_path / ".tmp" / MID
    mdir.mkdir(parents=True)
    (tmp_path / "config").mkdir()
    (mdir / "meta.json").write_text(json.dumps({"match_id": MID, "video": "none.mp4", "fps": 25.0,
                                                "width": W, "height": H}))
    rows = []
    for f in range(n_frames):
        rows.append((f, f / 25, 1, "player", 10, 20, 30, 80))        # identified, 60 px tall
        rows.append((f, f / 25, 105, "player", 100, 50, 112, 75))    # identified, 25 px tall
        rows.append((f, f / 25, 10007, "player", 200, 60, 215, 100))  # unidentified
        rows.append((f, f / 25, -1, "ball", 50, 50, 54, 54))
    df = pd.DataFrame(rows, columns=["frame", "t_s", "track_id", "class", "x1", "y1", "x2", "y2"])
    df["foot_x"] = (df.x1 + df.x2) / 2
    df["foot_y"] = df.y2
    df["conf"] = 0.9
    df.to_parquet(mdir / "tracks.parquet", index=False)
    (mdir / "player_map.json").write_text(json.dumps({"ignored_tracks": []}))
    return mdir


class FakeBackend:
    """Puts joint j at (x1 + j, y1 + j) of each box; confidence alternates
    high/low so both statuses appear."""
    name, weights, device, dynamic_batch = "fake", "fake.onnx", "cpu", True

    def __init__(self):
        self.calls = 0

    def __call__(self, image, boxes, batch=16):
        self.calls += 1
        n = len(boxes)
        k = np.zeros((n, 17, 2), np.float32)
        for i, b in enumerate(boxes):
            k[i, :, 0] = b[0] + np.arange(17)
            k[i, :, 1] = b[1] + np.arange(17)
        s = np.tile(np.where(np.arange(17) % 2 == 0, 0.9, 0.1), (n, 1)).astype(np.float32)
        return k, s


def _frames(fs):
    for f in fs:
        yield int(f), np.full((H, W, 3), 80, np.uint8)


def _args(tmp_path, **kw):
    base = dict(match_id=MID, tmp_dir=str(tmp_path / ".tmp"), config_dir=str(tmp_path / "config"),
                out_dir=None, backend="rtmpose-s", weights=None, device="cpu", start_frame=None,
                end_frame=None, every=1, limit=None, all_tracks=False, min_height=0.0, pad=0.25,
                batch=16, imgsz=256, kpt_thr=0.3, chunk_frames=5, sheet=False)
    base.update(kw)
    return SimpleNamespace(**base)


def test_crop_box_pads_and_clips():
    assert ep.crop_box((10, 20, 30, 80), 0.25, W, H) == (5, 5, 35, 95)
    assert ep.crop_box((0, 0, 10, 10), 1.0, 15, 15) == (0, 0, 15, 15)


def test_height_buckets():
    assert ep.height_bucket(25) == "0-30"
    assert ep.height_bucket(40) == "30-50"
    assert ep.height_bucket(79.9) == "50-80"
    assert ep.height_bucket(120) == ">=80"


def test_select_boxes_filters(tmp_path):
    _match(tmp_path)
    tracks = pd.read_parquet(tmp_path / ".tmp" / MID / "tracks.parquet")
    r = ep.select_boxes(tracks, 0, 11, every=3, all_tracks=False, min_h=0)
    assert set(r["frame"]) == {0, 3, 6, 9}
    assert set(r["track_id"]) == {1, 105}
    r = ep.select_boxes(tracks, 0, 11, every=1, all_tracks=True, min_h=30)
    assert set(r["track_id"]) == {1, 10007}
    r = ep.select_boxes(tracks, 0, 11, every=1, all_tracks=False, min_h=0, ignored=[105])
    assert set(r["track_id"]) == {1}


def test_run_schema_coordinates_and_status(tmp_path):
    _match(tmp_path)
    out = ep.run(_args(tmp_path), backend=FakeBackend(), frame_source=_frames)
    poses = pd.read_parquet(out / "poses.parquet")
    assert list(poses.columns) == ep.OUT_COLUMNS
    assert len(poses) == 12 * 2 * 17
    p = poses[(poses.frame == 4) & (poses.track_id == 1)].sort_values("joint_id")
    assert np.allclose(p.x, 10 + np.arange(17)) and np.allclose(p.y, 20 + np.arange(17))
    assert (p.status.to_numpy() == np.where(np.arange(17) % 2 == 0, "observed", "missing")).all()
    assert not poses.is_interpolated.any()
    assert np.isclose(poses[poses.track_id == 105].box_h.iloc[0], 25)
    meta = json.loads((out / "poses_meta.json").read_text())
    assert meta["frames"] == 12 and meta["crops_this_run"] == 24
    assert set(meta["summary"]) == {"0-30", "50-80"}
    assert meta["summary"]["50-80"]["observed_share"] > 0.5


def test_run_resumes_finished_chunks(tmp_path):
    _match(tmp_path)
    first = FakeBackend()
    out = ep.run(_args(tmp_path), backend=first, frame_source=_frames)
    assert first.calls == 12
    # Drop the last chunk: a re-run must redo only that one.
    chunks = sorted((out / "pose_chunks").glob("chunk_*.parquet"))
    assert len(chunks) == 3
    chunks[-1].unlink()
    second = FakeBackend()
    ep.run(_args(tmp_path), backend=second, frame_source=_frames)
    assert second.calls == 2
    assert len(pd.read_parquet(out / "poses.parquet")) == 12 * 2 * 17


def test_run_respects_manual_track_edits(tmp_path):
    """Boxes come from load_tracks(), so a track deleted in the Tracking tab
    gets no skeleton. Edits are faked by monkeypatching load_tracks."""
    _match(tmp_path)
    real = ep.load_tracks

    def edited(*a, **kw):
        t = real(*a, **kw)
        return t[t.track_id != 105]

    ep.load_tracks = edited
    try:
        out = ep.run(_args(tmp_path), backend=FakeBackend(), frame_source=_frames)
    finally:
        ep.load_tracks = real
    assert set(pd.read_parquet(out / "poses.parquet").track_id) == {1}


def test_contact_sheet_written(tmp_path):
    _match(tmp_path)
    out = ep.run(_args(tmp_path, sheet=True), backend=FakeBackend(), frame_source=_frames)
    assert (out / "contact_sheet.jpg").stat().st_size > 0


# ---- #79: stage behaviour -------------------------------------------------

def _raw(frames, conf_by_frame, track=1, joint_count=17, x0=100.0):
    """Raw rows for one track: joint j of frame f sits at x0 + 10*index(f) + j."""
    rows = []
    for i, f in enumerate(frames):
        c = conf_by_frame.get(f, 0.9)
        for j in range(joint_count):
            rows.append((f, f / 25, track, j, x0 + 10 * i + j, 50.0 + j, c, False,
                         "observed" if c >= 0.3 else "missing", 60.0, "fake"))
    return pd.DataFrame(rows, columns=ep.RAW_COLUMNS)


def test_smooth_series_median_uses_observed_only():
    v = np.array([[0.0], [100.0], [2.0], [1000.0], [4.0]])
    obs = np.array([[True], [True], [True], [False], [True]])
    out = ep.smooth_series(v, obs, half=1)
    assert out[1, 0] == 2.0            # median(0, 100, 2): the spike goes
    assert out[3, 0] == 1000.0         # unobserved: untouched
    assert out[0, 0] == 50.0           # edge: median of (0, 100)
    assert out[4, 0] == 4.0            # neighbour 1000 not used: only itself
    assert np.array_equal(ep.smooth_series(v, obs, half=0), v)


def test_fill_gaps_short_only_no_extrapolation():
    v = np.array([[np.nan], [0.0], [np.nan], [np.nan], [30.0], [np.nan], [np.nan], [np.nan], [80.0], [np.nan]])
    obs = ~np.isnan(v)
    out, filled = ep.fill_gaps(v, obs, max_gap=2)
    assert filled[:, 0].tolist() == [False, False, True, True, False, False, False, False, False, False]
    assert np.allclose(out[2:4, 0], [10.0, 20.0])
    assert np.isnan(out[0, 0]) and np.isnan(out[9, 0])      # not extrapolated
    assert np.isnan(out[5, 0])                              # gap of 3 > max


def test_smooth_and_interpolate_schema_and_estimated_rows():
    grid = np.arange(0, 50, 5)
    conf = {15: 0.0}                           # one sampled frame lost for every joint
    raw = _raw(list(grid), conf)
    raw = raw[~raw.frame.isin([20])]           # and one with no row at all
    out = ep.smooth_and_interpolate(raw, grid, fps=25.0, smooth_half=0, max_gap=2)
    assert list(out.columns) == ep.OUT_COLUMNS
    est = out[out.status == "estimated"]
    assert set(est.frame) == {15, 20}
    assert est.is_interpolated.all() and est.confidence.isna().all() and est.raw_x.isna().all()
    e = est[(est.frame == 20) & (est.joint_id == 3)].iloc[0]
    assert np.isclose(e.x, 100 + 10 * 4 + 3)       # x is linear in the sample index
    assert out[(out.frame == 0)].status.eq("observed").all()
    assert np.isclose(est.box_h.iloc[0], 60.0)
    # raw columns untouched on observed rows
    o = out[(out.frame == 10) & (out.joint_id == 0)].iloc[0]
    assert o.raw_x == 120.0 and o.status == "observed"


def test_interpolation_respects_max_gap_and_edges():
    grid = np.arange(0, 60, 5)
    raw = _raw(list(grid), {0: 0.0, 5: 0.0, 25: 0.0, 30: 0.0, 35: 0.0, 55: 0.0}, joint_count=1)
    out = ep.smooth_and_interpolate(raw, grid, smooth_half=0, max_gap=2)
    st = out.set_index("frame").status
    assert st[0] == "missing" and st[5] == "missing"     # leading: no extrapolation
    assert (st[[25, 30, 35]] == "missing").all()         # 3 samples > max_gap
    assert st[55] == "missing"                           # trailing
    assert not out.is_interpolated.any()
    out = ep.smooth_and_interpolate(raw, grid, smooth_half=0, max_gap=3)
    assert (out.set_index("frame").status[[25, 30, 35]] == "estimated").all()


def test_smoothing_leaves_missing_xy_raw_and_keeps_raw_columns():
    grid = np.arange(0, 25, 5)
    raw = _raw(list(grid), {10: 0.0}, joint_count=1)
    raw.loc[raw.frame == 5, "x"] = 500.0                 # a jitter spike
    out = ep.smooth_and_interpolate(raw, grid, smooth_half=1, max_gap=0)
    r5 = out[out.frame == 5].iloc[0]
    assert r5.raw_x == 500.0 and r5.x != 500.0
    r10 = out[out.frame == 10].iloc[0]
    assert r10.status == "missing" and r10.x == r10.raw_x


def test_run_skips_bad_aspect_and_writes_stage_outputs(tmp_path):
    mdir = _match(tmp_path)
    t = pd.read_parquet(mdir / "tracks.parquet")
    wide = t[t.track_id == 10007].index                  # make it 15 wide x 15 tall (aspect 1)
    t.loc[wide, "y1"] = t.loc[wide, "y2"] - 15
    t.to_parquet(mdir / "tracks.parquet", index=False)
    out = ep.run(_args(tmp_path, every=1, min_aspect=1.6, all_tracks=True, min_height=0.0),
                 backend=FakeBackend(), frame_source=_frames)
    assert out == mdir
    poses = pd.read_parquet(mdir / "poses.parquet")
    assert 10007 not in set(poses.track_id)
    meta = json.loads((mdir / "poses_meta.json").read_text())
    assert meta["skipped_boxes"]["bad_aspect"] == 12
    assert meta["edits_sha1"] is None and meta["edits_mtime"] is None
    assert meta["tracks_fingerprint"]["rows"] > 0
    assert (mdir / "pose_chunks").is_dir()
    (tmp_path / "config" / f"{MID}_track_edits.json").write_text('{"edits": []}')
    ep.run(_args(tmp_path, every=1, min_aspect=1.6, all_tracks=True, min_height=0.0),
           backend=FakeBackend(), frame_source=_frames)
    assert json.loads((mdir / "poses_meta.json").read_text())["edits_sha1"]


def test_changed_inputs_clear_chunks(tmp_path):
    _match(tmp_path)
    ep.run(_args(tmp_path), backend=FakeBackend(), frame_source=_frames)
    b = FakeBackend()
    ep.run(_args(tmp_path, kpt_thr=0.5), backend=b, frame_source=_frames)
    assert b.calls == 12


def test_missing_optional_deps_message(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **kw):
        if name in ("onnxruntime", "rtmlib"):
            raise ImportError(f"no {name}")
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(SystemExit) as e:
        ep.make_backend("rtmpose-s")
    assert "requirements-pose.txt" in str(e.value)


def test_pose_pythonpath_prepended(monkeypatch):
    import sys
    monkeypatch.setenv("POSE_PYTHONPATH", "/nonexistent/a:/nonexistent/b")
    monkeypatch.setattr(sys, "path", list(sys.path))
    ep.setup_pose_path()
    assert sys.path[:2] == ["/nonexistent/a", "/nonexistent/b"]
