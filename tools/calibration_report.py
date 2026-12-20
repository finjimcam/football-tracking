"""Where does the per-frame pitch calibration lose lock, jitter or drift? (#86)

Reads .tmp/<match_id>/frame_homographies.npz (tools/calibrate_auto.py; the
chained wide-view frames from chain_homographies.py too) and, if present,
tracks.parquet, and writes a report a person can check:

  agreement  - the line-snap quality calibrate_auto.py stores (status, frac2,
               n_pts): share of frames per status, quantiles, and the runs of
               frames where the snap was weak.
  jitter     - frame-to-frame wobble in metres: 20 image probe points are
               mapped to the pitch every frame; the residual from a 0.4 s
               Savitzky-Golay curve through each is camera shake the real
               camera did not make (a pan or zoom is smooth at 25-30 fps).
  jumps      - frames where the probe points move further in one frame than
               the camera could (a cut, a re-acquisition, a snap to the wrong
               line).
  players    - an independent check that does not trust the line snap: the
               share of team-kit players placed off the pitch, per minute.
               A wrong view throws whole teams off the pitch; a good one keeps
               them on it. Some players really are off it (huddles at a
               drinks break, substitutes warming up on the touchline: 13-28%
               of a minute on Korea, all correctly calibrated), so it alarms
               only when most of them are.
  alarms     - minutes that need a look: sustained weak or few-point snaps,
               jumps, off-pitch players.

`--compare other.npz` measures how far a second calibration of the same frames
(another run, another method) puts the pitch from this one, in metres: the
benchmark for any change to calibration (#75 rules: no default changes without
a reproducible win).

`--render N` draws the projected pitch lines on the N worst frames from the
video, for a visual spot check (light: N frame reads).

Why these and not reprojection error: the only hand clicks are one seed
keyframe per half, which calibrate_auto.py fits to, so they cannot measure
drift. Off-pitch players and line agreement need no extra clicks.

Usage:
    python tools/calibration_report.py --match-id <id>
    python tools/calibration_report.py --match-id <id> --npz path/to/other_run.npz --render 12
    python tools/calibration_report.py --match-id <id> --compare path/to/other_run.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _common import clock_label, load_meta, match_config, match_dir, write_json

GOOD_FRAC2 = 0.45      # calibrate_auto.py: a view whose lines agree this well is trusted
FEW_PTS = 60           # fewer visible model points than this: the snap rests on a line or two
PITCH_MARGIN_M = 3.0   # a team-kit player further outside the pitch than this is misplaced
TEAM_KITS = ("team_a", "team_b")


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def probe_grid(width, height, nx=5, ny=4):
    """Image points spread over the part of the frame that shows the pitch."""
    gx, gy = np.meshgrid(np.linspace(0.1, 0.9, nx) * width, np.linspace(0.35, 0.95, ny) * height)
    return np.column_stack([gx.ravel(), gy.ravel(), np.ones(gx.size)])


def probe_positions(H, probes):
    """(frames, probes, 2) pitch positions of the image probes under each image->pitch H."""
    q = np.einsum("nij,pj->npi", H, probes)
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[..., :2] / q[..., 2:3]


def segments(frames):
    """Index arrays of runs of consecutive frames (periods are separate runs)."""
    cuts = np.where(np.diff(frames) != 1)[0] + 1
    return np.split(np.arange(len(frames)), cuts)


def jitter_m(pos, frames, fps, window_s=0.4):
    """Per-frame median distance (m) of the probes from a smooth curve through them."""
    from scipy.signal import savgol_filter
    win = max(5, int(round(fps * window_s)) | 1)
    out = np.zeros(len(frames))
    for seg in segments(frames):
        if len(seg) <= win:
            continue
        p = pos[seg]
        ok = np.isfinite(p).all(axis=(1, 2))
        if ok.sum() <= win:
            continue
        idx = seg[ok]
        sm = savgol_filter(p[ok], win, 2, axis=0)
        out[idx] = np.median(np.linalg.norm(p[ok] - sm, axis=2), axis=1)
    return out


def step_m(pos, frames):
    """Per-frame median probe movement since the previous frame (0 at a segment start)."""
    out = np.zeros(len(frames))
    d = np.median(np.linalg.norm(np.diff(pos, axis=0), axis=2), axis=1)
    d[np.diff(frames) != 1] = 0.0
    out[1:] = np.nan_to_num(d, nan=0.0)
    return out


# --------------------------------------------------------------------------
# Runs and summaries
# --------------------------------------------------------------------------
def runs_of(mask, frames, min_len=1):
    """[(first frame, last frame, length)] of consecutive True frames."""
    idx = np.where(mask)[0]
    if not len(idx):
        return []
    out = []
    for r in np.split(idx, np.where((np.diff(idx) != 1) | (np.diff(frames[idx]) != 1))[0] + 1):
        if len(r) >= min_len:
            out.append((int(frames[r[0]]), int(frames[r[-1]]), int(len(r))))
    return out


def weak_mask(status, frac2, n_pts):
    """Frames whose snap should not be trusted on its own: not snapped, few points, or poor agreement."""
    f2 = np.nan_to_num(frac2, nan=0.0)
    return (status != 0) | (n_pts < FEW_PTS) | (f2 < GOOD_FRAC2)


def offpitch_by_frame(tracks, length, width, margin=PITCH_MARGIN_M):
    """DataFrame frame -> (n team-kit players, n placed off the pitch)."""
    t = tracks[tracks["kit"].isin(TEAM_KITS)]
    if "interp" in t:
        t = t[~t["interp"].fillna(False).astype(bool)]
    off = ((t["pitch_x"] < -margin) | (t["pitch_x"] > length + margin)
           | (t["pitch_y"] < -margin) | (t["pitch_y"] > width + margin))
    return pd.DataFrame({"frame": t["frame"].to_numpy(), "off": off.to_numpy()}).groupby("frame")["off"].agg(
        n="size", off="sum")


def compare_runs(a, b, probes):
    """Distance (m) between two calibrations of the frames they share, per shared frame."""
    common, ia, ib = np.intersect1d(a["frames"], b["frames"], return_indices=True)
    d = np.linalg.norm(probe_positions(a["H"][ia], probes) - probe_positions(b["H"][ib], probes), axis=2)
    return common, np.nanmedian(d, axis=1)


def q(x, ps=(0.5, 0.95, 0.99)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {f"p{int(p * 100)}": round(float(np.quantile(x, p)), 3) for p in ps} if len(x) else {}


def report(npz, fps, width, height, tracks=None, length=105.0, pitch_width=68.0,
           jump_m=1.5, jitter_alarm_m=0.5, offpitch_alarm=0.5, min_run_s=2.0, label=lambda f: str(f)):
    frames = npz["frames"]
    status = npz["status"].astype(int)
    frac2 = npz["frac2"].astype(float)
    n_pts = npz["n_pts"].astype(int)
    probes = probe_grid(width, height)
    pos = probe_positions(npz["H"], probes)
    jit = jitter_m(pos, frames, fps)
    stp = step_m(pos, frames)
    min_run = int(round(min_run_s * fps))
    weak = weak_mask(status, frac2, n_pts)
    out = {
        "frames": int(len(frames)), "first_frame": int(frames[0]), "last_frame": int(frames[-1]),
        "status_share": {name: round(float((status == s).mean()), 5)
                         for s, name in enumerate(("snapped", "flow_only", "reacquired", "lost"))},
        "frac2": q(frac2, (0.01, 0.05, 0.5)), "n_pts": q(n_pts, (0.01, 0.05, 0.5)),
        "weak_share": round(float(weak.mean()), 5),
        "weak_runs": [], "jitter_m": q(jit), "jitter_over_alarm_share": round(float((jit > jitter_alarm_m).mean()), 5),
        "jumps": [], "longest_flow_only_s": 0.0,
    }
    fo = runs_of(status == 1, frames)
    out["longest_flow_only_s"] = round(max((r[2] for r in fo), default=0) / fps, 1)
    for a, b, n in sorted(runs_of(weak, frames, min_run), key=lambda r: -r[2])[:20]:
        out["weak_runs"].append({"start": a, "end": b, "seconds": round(n / fps, 1), "clock": label(a)})
    big = np.where(stp > jump_m)[0]
    for k in big[np.argsort(-stp[big])][:20]:
        out["jumps"].append({"frame": int(frames[k]), "m": round(float(stp[k]), 2), "clock": label(int(frames[k])),
                             "status": int(status[k])})
    minute = ((frames - frames[0]) / fps // 60).astype(int)
    per_min = pd.DataFrame({"minute": minute, "weak": weak, "jitter": jit, "frac2": frac2, "n_pts": n_pts,
                            "jump": stp > jump_m}).groupby("minute").agg(
        first_frame=("minute", "size"), weak=("weak", "mean"), jitter_p95=("jitter", lambda s: s.quantile(0.95)),
        frac2=("frac2", "median"), n_pts=("n_pts", "median"), jumps=("jump", "sum"))
    per_min["first_frame"] = pd.Series(frames).groupby(minute).min().to_numpy()
    if tracks is not None and len(tracks):
        op = offpitch_by_frame(tracks, length, pitch_width)
        fm = pd.Series(minute, index=frames)
        op = op[op.index.isin(frames)]
        g = op.groupby(fm.loc[op.index].to_numpy()).sum()
        per_min["offpitch"] = (g["off"] / g["n"].clip(lower=1)).reindex(per_min.index)
        out["players"] = {"player_frames": int(op["n"].sum()),
                          "offpitch_share": round(float(op["off"].sum() / max(op["n"].sum(), 1)), 5)}
    alarms = []
    for m, r in per_min.iterrows():
        why = []
        if r["weak"] > 0.5:
            why.append(f"weak snap {r['weak']:.0%} of frames")
        if r["jitter_p95"] > jitter_alarm_m:
            why.append(f"jitter p95 {r['jitter_p95']:.2f} m")
        if r["jumps"]:
            why.append(f"{int(r['jumps'])} jump(s)")
        if "offpitch" in r and pd.notna(r["offpitch"]) and r["offpitch"] > offpitch_alarm:
            why.append(f"{r['offpitch']:.0%} of team players off the pitch")
        if why:
            alarms.append({"minute": int(m), "frame": int(r["first_frame"]), "clock": label(int(r["first_frame"])),
                           "why": why})
    out["alarms"] = alarms
    out["verdict"] = "ok" if not alarms else f"{len(alarms)} minute(s) to check"
    return out, per_min, {"jitter": jit, "step": stp, "weak": weak, "pos": pos, "probes": probes}


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def plot(per_min, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [("frac2", "line agreement (median frac2)"), ("n_pts", "model points in view (median)"),
            ("jitter_p95", "jitter p95 (m)"), ("weak", "weak-snap share")]
    if "offpitch" in per_min:
        rows.append(("offpitch", "team players off the pitch"))
    fig, axes = plt.subplots(len(rows), 1, figsize=(10, 1.7 * len(rows)), sharex=True)
    for ax, (col, name) in zip(axes, rows):
        ax.plot(per_min.index, per_min[col], color="#2b6cb0", lw=1.2)
        ax.set_ylabel(name, fontsize=8, rotation=0, ha="right", va="center")
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    axes[-1].set_xlabel("minute of the analysed video")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def render_frames(video, npz, frames_to_draw, out_dir, length, width):
    import cv2
    from _pitch import draw_pitch
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    index = {int(f): k for k, f in enumerate(npz["frames"])}
    paths = []
    for f in sorted(frames_to_draw):
        k = index.get(int(f))
        if k is None:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if not ok:
            continue
        Hw = np.linalg.inv(npz["H"][k])
        draw_pitch(img, Hw / Hw[2, 2], length, width, color=(0, 0, 255), thickness=2)
        txt = f"f{f} status {int(npz['status'][k])} n {int(npz['n_pts'][k])} frac2 {float(npz['frac2'][k]):.2f}"
        cv2.putText(img, txt, (12, img.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        p = out_dir / f"f{int(f)}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths.append(p.as_posix())
    cap.release()
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--npz", default=None, help="Default: .tmp/<id>/frame_homographies.npz")
    parser.add_argument("--tracks", default=None,
                        help="tracks.parquet for the off-pitch check (default: .tmp/<id>/tracks.parquet; "
                             "'none' to skip). Positions are re-projected with --npz, so another run is checked "
                             "on its own homographies.")
    parser.add_argument("--compare", default=None, help="Another npz of the same frames: distance in metres")
    parser.add_argument("--render", type=int, default=0, help="Draw the lines on this many worst frames")
    parser.add_argument("--out-dir", default=None, help="Default: runs/calibration_report/<id>")
    parser.add_argument("--tmp-dir", default=".tmp")
    parser.add_argument("--config-dir", default="config")
    args = parser.parse_args()

    meta = load_meta(args.match_id, args.tmp_dir)
    mdir = match_dir(args.match_id, args.tmp_dir)
    fps = float(meta.get("fps", 25.0))
    cfg = match_config(args.match_id, args.tmp_dir, args.config_dir)
    calib = json.loads((Path(args.config_dir) / f"{args.match_id}_calibration.json").read_text())
    L, W = float(calib.get("pitch_length", 105.0)), float(calib.get("pitch_width", 68.0))
    npz_path = Path(args.npz) if args.npz else mdir / "frame_homographies.npz"
    npz = dict(np.load(npz_path))
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / "calibration_report" / args.match_id
    out_dir.mkdir(parents=True, exist_ok=True)

    tracks = None
    tpath = None if args.tracks == "none" else Path(args.tracks) if args.tracks else mdir / "tracks.parquet"
    if tpath is not None and tpath.exists():
        tracks = pd.read_parquet(tpath, columns=["frame", "kit", "foot_x", "foot_y", "interp"])
        index = pd.Series(np.arange(len(npz["frames"])), index=npz["frames"])
        tracks = tracks[tracks["frame"].isin(index.index)]
        k = index.loc[tracks["frame"]].to_numpy()
        pts = np.column_stack([tracks["foot_x"], tracks["foot_y"], np.ones(len(tracks))])
        p = np.einsum("nij,nj->ni", npz["H"][k], pts)
        tracks = tracks.assign(pitch_x=p[:, 0] / p[:, 2], pitch_y=p[:, 1] / p[:, 2])

    def label(f):
        try:
            return clock_label(int(f), cfg, fps)
        except Exception:
            return f"f{int(f)}"

    out, per_min, series = report(npz, fps, meta["width"], meta["height"], tracks, L, W, label=label)
    out["match_id"] = args.match_id
    out["npz"] = npz_path.as_posix()
    if args.compare:
        other = dict(np.load(args.compare))
        common, d = compare_runs(npz, other, series["probes"])
        out["compare"] = {"npz": args.compare, "shared_frames": int(len(common)), "distance_m": q(d),
                          "over_1m_share": round(float(np.mean(d > 1.0)), 5),
                          "over_5m_share": round(float(np.mean(d > 5.0)), 5)}
    if args.render:
        score = series["jitter"] + series["step"] + 2.0 * series["weak"]
        picks = list(npz["frames"][np.argsort(-score)[:args.render]])
        picks += [a["frame"] for a in out["alarms"][:args.render]]
        out["rendered"] = render_frames(meta["video"], npz, set(int(f) for f in picks), out_dir / "frames", L, W)
    write_json(out_dir / "report.json", out)
    per_min.round(4).to_csv(out_dir / "per_minute.csv")
    plot(per_min, out_dir / "timeline.png", f"{args.match_id}: calibration quality per minute")

    print(f"[{args.match_id}] {out['frames']} frames, status {out['status_share']}")
    print(f"  weak-snap share {out['weak_share']:.2%}, longest flow-only run {out['longest_flow_only_s']} s")
    print(f"  jitter (m) {out['jitter_m']}, frames over 0.5 m {out['jitter_over_alarm_share']:.3%}")
    print(f"  jumps > 1.5 m in one frame: {len(out['jumps'])}")
    if "players" in out:
        print(f"  team players off the pitch: {out['players']['offpitch_share']:.3%} of player-frames")
    if "compare" in out:
        print(f"  vs {args.compare}: {out['compare']}")
    print(f"  verdict: {out['verdict']}")
    for a in out["alarms"][:15]:
        print(f"    {a['clock']} (frame {a['frame']}): " + "; ".join(a["why"]))
    print(f"Wrote {out_dir}/report.json, per_minute.csv, timeline.png")


if __name__ == "__main__":
    main()
