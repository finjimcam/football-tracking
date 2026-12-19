"""estimate_pose.py (#76): box selection, coordinate mapping, output schema,
resumable chunks and the contact sheet, with a fake backend (no onnxruntime,
torch or video needed)."""
import json
from types import SimpleNamespace

import numpy as np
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
    chunks = sorted((out / "chunks").glob("chunk_*.parquet"))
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
