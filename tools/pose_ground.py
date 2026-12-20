"""Pose-assisted ground point: the image foot point from ankle keypoints ->
pose_ground.parquet (issue #84, epic #73). EXPERIMENTAL, off by default.

Every pitch position in the pipeline is the box bottom-centre ((x1+x2)/2, y2)
projected with that frame's homography. The box bottom is the LOWEST foot and
its centre is the centre of the whole silhouette (arms, a stretched leg), so
in a stride, a tackle or a merged box the point drifts off the player's
support. This tool replaces it, where a pose says so, with the mean of the
confident ankle keypoints from tools/estimate_pose.py (poses.parquet), dropped
by --ankle-drop x box height. The default 0.12 is measured, not anatomical (the
ankle is ~0.04 h above the sole): on Man City the box bottom sits ~0.12 h below
the ankle keypoints (sole plus detector slack), and centring the offset matters
more than either "truth": a track switches between ankle and box points where
pose coverage starts and stops, and an uncentred offset steps there (0.04
made the mixed tracks' high-frequency noise 14% worse than all-box, 0.12 4%).

Fallback to the box bottom-centre (the row is simply left out of the output)
when the box has no pose, fewer than --min-ankles (default both) ankles score
>= --min-conf (0.3, the pose stage's "observed"),
or the pose is implausible: ankle outside the lower part of the box
(y < y1 + 0.6 h or y > y2 + 0.15 h, x more than 0.25 w outside), or, with
confident hips, ankles less than 0.25 h below them (a collapsed / lying pose).

Poses are usually sampled (every 5th frame). Between two plausible samples of
the same track_id at most --max-gap-frames apart, the OFFSET of the ankle
point from the box bottom-centre, in box heights, is interpolated linearly and
applied to that frame's box (ground_src "ankle_interp"); a sample's offset is
also held for --hold-frames on either side. Points are never extrapolated
beyond that, so a track never mixes box and ankle points at the sampling rate
except at the edges of pose coverage.

Output, one row per box that got a pose-derived point:
    frame, track_id, x1, y1, x2, y2, foot_x, foot_y, ground_src, n_ankles
keyed by (frame, box), so it applies to any table holding the same detection
boxes (detections, the tracklet cache, tracks.parquet) whatever its track ids.
track_identities.py --pose-ground <this file> uses it: matched rows get
foot_x/foot_y = the ankle point and pitch_x/pitch_y re-projected from it (the
tracks.parquet columns and their meaning are unchanged; boxes are untouched).

Usage:
    python tools/pose_ground.py --match-id <id> --poses <dir>/poses.parquet [--out <file>]
    python tools/track_identities.py --match-id <id> --pose-ground <file>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _common import apply_calibration, load_tracks, match_dir

ANKLES, KNEES, HIPS = (15, 16), (13, 14), (11, 12)
KEY = ["frame", "x1", "y1", "x2", "y2"]
OUT_COLUMNS = ["frame", "track_id", "x1", "y1", "x2", "y2", "foot_x", "foot_y", "ground_src", "n_ankles"]
DEFAULTS = {"min_conf": 0.3, "min_ankles": 2, "ankle_drop": 0.12, "max_gap_frames": 10, "hold_frames": 2,
            "use_raw": False}


def _joint_mean(poses, joints, min_conf, use_raw):
    """Per (frame, track_id): mean x, y and count of the given joints whose raw
    score is >= min_conf (observed or not, the score decides)."""
    q = poses[poses["joint_id"].isin(joints) & (poses["confidence"] >= min_conf)]
    xc, yc = ("raw_x", "raw_y") if use_raw and "raw_x" in q else ("x", "y")
    q = q[q[xc].notna() & q[yc].notna()]
    g = q.groupby(["frame", "track_id"])
    return pd.DataFrame({"x": g[xc].mean(), "y": g[yc].mean(), "n": g[xc].size()})


def ankle_points(poses, min_conf=DEFAULTS["min_conf"], use_raw=False):
    """(frame, track_id) -> ax, ay, n_ankles, hip_y (NaN without confident hips)."""
    ank = _joint_mean(poses, ANKLES, min_conf, use_raw)
    hip = _joint_mean(poses, HIPS, min_conf, use_raw)
    out = pd.DataFrame({"ax": ank["x"], "ay": ank["y"], "n_ankles": ank["n"].astype(int)})
    out["hip_y"] = hip["y"].reindex(out.index)
    return out.reset_index()


def plausible(df, min_ankles=DEFAULTS["min_ankles"]):
    """Mask over rows holding a box (x1..y2) and ankle_points() columns."""
    w = (df["x2"] - df["x1"]).to_numpy(float)
    h = (df["y2"] - df["y1"]).to_numpy(float)
    ax, ay = df["ax"].to_numpy(float), df["ay"].to_numpy(float)
    ok = (df["n_ankles"].fillna(0).to_numpy() >= min_ankles) & np.isfinite(ax) & np.isfinite(ay) & (h > 0)
    ok &= (ay >= df["y1"].to_numpy(float) + 0.6 * h) & (ay <= df["y2"].to_numpy(float) + 0.15 * h)
    ok &= (ax >= df["x1"].to_numpy(float) - 0.25 * w) & (ax <= df["x2"].to_numpy(float) + 0.25 * w)
    hip = df["hip_y"].to_numpy(float) if "hip_y" in df else np.full(len(df), np.nan)
    ok &= ~(np.isfinite(hip) & (ay - hip < 0.25 * h))
    return ok


def sample_offsets(boxes, poses, min_conf=DEFAULTS["min_conf"], min_ankles=DEFAULTS["min_ankles"],
                   ankle_drop=DEFAULTS["ankle_drop"], use_raw=False):
    """Boxes (frame, track_id, x1..y2) joined with their pose; adds ok (plausible
    ankle point), ox/oy = offset of the ground point from the box bottom-centre
    in box heights (NaN where not ok)."""
    ank = ankle_points(poses, min_conf, use_raw)
    s = boxes.merge(ank, on=["frame", "track_id"], how="inner")
    s["ok"] = plausible(s, min_ankles)
    h = (s["y2"] - s["y1"]).to_numpy(float)
    cx = ((s["x1"] + s["x2"]) / 2).to_numpy(float)
    gy = s["ay"].to_numpy(float) + ankle_drop * h
    s["ox"] = np.where(s["ok"], (s["ax"].to_numpy(float) - cx) / h, np.nan)
    s["oy"] = np.where(s["ok"], (gy - s["y2"].to_numpy(float)) / h, np.nan)
    return s


def propagate(boxes, samples, max_gap_frames=DEFAULTS["max_gap_frames"], hold_frames=DEFAULTS["hold_frames"]):
    """Every box of a track gets the offset interpolated between its two nearest
    plausible samples (<= max_gap_frames apart), else the nearest sample's within
    hold_frames, else nothing. Returns OUT_COLUMNS rows (pose-derived only)."""
    good = samples[samples["ok"]]
    if good.empty or boxes.empty:
        return pd.DataFrame(columns=OUT_COLUMNS)
    nank = {(int(f), int(t)): int(n) for f, t, n in zip(good["frame"], good["track_id"], good["n_ankles"])}
    parts = []
    by_track = dict(tuple(good.groupby("track_id")))
    for tid, b in boxes[boxes["track_id"].isin(list(by_track))].groupby("track_id"):
        g = by_track[tid].sort_values("frame")
        sf = g["frame"].to_numpy(np.int64)
        sox, soy = g["ox"].to_numpy(float), g["oy"].to_numpy(float)
        f = b["frame"].to_numpy(np.int64)
        i = np.searchsorted(sf, f)            # sf[i-1] < f <= sf[i]
        nxt = np.clip(i, 0, len(sf) - 1)
        prv = np.clip(i - 1, 0, len(sf) - 1)
        exact = sf[nxt] == f
        prv = np.where(exact, nxt, prv)
        fp, fn = sf[prv], sf[nxt]
        has_p, has_n = fp <= f, fn >= f
        span = fn - fp
        interp = has_p & has_n & (span <= max_gap_frames)
        t = np.where(span > 0, (f - fp) / np.maximum(span, 1), 0.0)
        ox = np.where(interp, sox[prv] * (1 - t) + sox[nxt] * t, np.nan)
        oy = np.where(interp, soy[prv] * (1 - t) + soy[nxt] * t, np.nan)
        dp = np.where(has_p, f - fp, np.iinfo(np.int64).max)
        dn = np.where(has_n, fn - f, np.iinfo(np.int64).max)
        near = np.where(dp <= dn, prv, nxt)
        hold = ~interp & (np.minimum(dp, dn) <= hold_frames)
        ox = np.where(hold, sox[near], ox)
        oy = np.where(hold, soy[near], oy)
        use = np.isfinite(ox) & np.isfinite(oy)
        if not use.any():
            continue
        bb = b[use]
        h = (bb["y2"] - bb["y1"]).to_numpy(float)
        src = np.where(exact[use], "ankle", "ankle_interp")
        parts.append(pd.DataFrame({
            "frame": bb["frame"].to_numpy(np.int64), "track_id": np.int64(tid),
            "x1": bb["x1"].to_numpy(float), "y1": bb["y1"].to_numpy(float),
            "x2": bb["x2"].to_numpy(float), "y2": bb["y2"].to_numpy(float),
            "foot_x": ((bb["x1"] + bb["x2"]) / 2).to_numpy(float) + ox[use] * h,
            "foot_y": bb["y2"].to_numpy(float) + oy[use] * h,
            "ground_src": src,
            "n_ankles": [nank.get((int(fr), int(tid)), 0) for fr in bb["frame"]]}))
    if not parts:
        return pd.DataFrame(columns=OUT_COLUMNS)
    return pd.concat(parts, ignore_index=True)[OUT_COLUMNS]


def ground_points(boxes, poses, **kw):
    """Boxes (frame, track_id, x1..y2) + poses.parquet rows -> OUT_COLUMNS."""
    p = {k: kw.get(k, v) for k, v in DEFAULTS.items()}
    boxes = boxes.dropna(subset=["x1", "y1", "x2", "y2"])
    s = sample_offsets(boxes, poses, p["min_conf"], p["min_ankles"], p["ankle_drop"], p["use_raw"])
    return propagate(boxes, s, p["max_gap_frames"], p["hold_frames"])


def _key(df, nd=2):
    return pd.DataFrame({"frame": df["frame"].to_numpy(np.int64),
                         **{c: np.round(df[c].to_numpy(float), nd) for c in KEY[1:]}})


def apply_pose_ground(df, ground, calib):
    """Rows of df (frame, x1..y2, foot_x, foot_y, pitch_x, pitch_y) whose box
    matches a ground row get foot_x/foot_y from it and pitch_x/pitch_y
    re-projected. Returns (new df, number of rows changed); df is not modified."""
    df = df.copy()
    if ground is None or not len(ground) or not len(df):
        return df, 0
    g = _key(ground).assign(gx=ground["foot_x"].to_numpy(float), gy=ground["foot_y"].to_numpy(float))
    g = g.drop_duplicates(KEY)
    k = _key(df).reset_index(drop=True).assign(_row=np.arange(len(df)))
    m = k.merge(g, on=KEY, how="inner")
    if m.empty:
        return df, 0
    rows = m["_row"].to_numpy()
    fx = df["foot_x"].to_numpy(float).copy()
    fy = df["foot_y"].to_numpy(float).copy()
    fx[rows], fy[rows] = m["gx"].to_numpy(), m["gy"].to_numpy()
    df["foot_x"], df["foot_y"] = fx, fy
    if calib is not None and {"pitch_x", "pitch_y"} <= set(df.columns):
        sub, _ = apply_calibration(df.iloc[rows][["frame", "foot_x", "foot_y"]], calib)
        px, py = df["pitch_x"].to_numpy(float).copy(), df["pitch_y"].to_numpy(float).copy()
        px[rows], py[rows] = sub["pitch_x"].to_numpy(), sub["pitch_y"].to_numpy()
        df["pitch_x"], df["pitch_y"] = px, py
    return df, int(len(rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--match-id", required=True)
    ap.add_argument("--tmp-dir", default=".tmp")
    ap.add_argument("--config-dir", default="config")
    ap.add_argument("--poses", default=None, help="Default: <tmp>/<id>/poses.parquet")
    ap.add_argument("--out", default=None, help="Default: <tmp>/<id>/pose_ground.parquet")
    ap.add_argument("--min-conf", type=float, default=DEFAULTS["min_conf"],
                    help="Ankle/hip score to count (RTMPose scores are uncalibrated)")
    ap.add_argument("--min-ankles", type=int, default=DEFAULTS["min_ankles"], choices=(1, 2))
    ap.add_argument("--ankle-drop", type=float, default=DEFAULTS["ankle_drop"],
                    help="Ground point = ankle mean + this x box height down (ankle height above the sole)")
    ap.add_argument("--max-gap-frames", type=int, default=DEFAULTS["max_gap_frames"],
                    help="Interpolate the ankle offset between samples at most this many frames apart")
    ap.add_argument("--hold-frames", type=int, default=DEFAULTS["hold_frames"],
                    help="Hold a sample's offset this many frames either side")
    ap.add_argument("--raw", action="store_true", help="Use the model's raw keypoints, not the smoothed x/y")
    a = ap.parse_args(argv)
    mdir = match_dir(a.match_id, a.tmp_dir)
    poses = pd.read_parquet(a.poses or mdir / "poses.parquet")
    tracks = load_tracks(a.match_id, a.tmp_dir, a.config_dir,
                         columns=["frame", "track_id", "class", "x1", "y1", "x2", "y2"])
    boxes = tracks[(tracks["class"] == "player") & tracks["track_id"].isin(poses["track_id"].unique())]
    out = ground_points(boxes.drop(columns="class"), poses, min_conf=a.min_conf, min_ankles=a.min_ankles,
                        ankle_drop=a.ankle_drop, max_gap_frames=a.max_gap_frames, hold_frames=a.hold_frames,
                        use_raw=a.raw)
    path = Path(a.out) if a.out else mdir / "pose_ground.parquet"
    out.to_parquet(path, index=False)
    posed = poses.groupby(["frame", "track_id"]).ngroups
    lo, hi = int(poses["frame"].min()), int(poses["frame"].max())
    in_win = int(boxes["frame"].between(lo, hi).sum())
    summary = {"posed_boxes": int(posed), "ankle_boxes": int((out["ground_src"] == "ankle").sum()),
               "interp_boxes": int((out["ground_src"] == "ankle_interp").sum()),
               "boxes_in_pose_window": in_win, "coverage_in_window": round(len(out) / max(in_win, 1), 4),
               "params": {k: getattr(a, k) for k in ("min_conf", "min_ankles", "ankle_drop",
                                                     "max_gap_frames", "hold_frames", "raw")}}
    print(json.dumps(summary))
    return out


if __name__ == "__main__":
    main()
