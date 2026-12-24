"""Hand-placed body joints to score pose estimation against (issue #78, for #80).

    python tools/pose_truth.py sample --match-id <id>                     # pick ~40 players to label
    python tools/pose_truth.py status --match-id <id>
    python tools/pose_truth.py score  --match-id <id> [--backend rtmpose-s ...] [--device cpu]

A small set of single players cut from the frames tools/ground_truth.py picked,
kept in the same file (config/<id>_ground_truth.json) under "pose". They are
spread evenly over player height and over players standing clear / crossing
somebody. Stopframe's Label page (#/truth/<id>?pose=kp1) places the joints. The
person starts from an EMPTY figure on purpose: a drafted skeleton would pull the
labels towards the model being scored.

    "pose": [{"id": "kp1", "frame": 37401, "box": [x1, y1, x2, y2], "src": "t12", "crossing": false,
              "state": "open" | "done" | "skipped",
              "joints": {"left_shoulder": [x, y], "right_knee": null, ...}}]

Coordinates are full-frame pixels. null = can't tell where it is (never scored);
a missing joint hasn't been answered yet, and a crop can't be done with one.
Twelve joints: at this size nobody can place eyes and ears.

Score: PCK@0.1 = share of the placed joints the model puts within 10% of the box
height (4 px on a 40 px player); PCK@0.05 is stricter. `sides_free` lets each arm
or leg swap left and right, so sides_free - pck10 is what mixed-up sides cost.
With --backend the model runs on the labelled boxes, which compares models with
nothing else in the way. Without it the pipeline's own poses.parquet is scored
(also in benchmark.py score), on the crops whose frame it sampled.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_meta, load_tracks, match_dir  # noqa: E402
from ground_truth import HEIGHTS, TruthError, iou_matrix, load_truth, real_boxes, save_truth  # noqa: E402

PARTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
JOINTS = tuple(f"{s}_{p}" for p in PARTS for s in ("left", "right"))
COCO = {j: 5 + i for i, j in enumerate(JOINTS)}  # COCO-17 ids: 5 left shoulder ... 16 right ankle
LIMBS = (("shoulder", "elbow", "wrist"), ("hip", "knee", "ankle"))
STATES = ("open", "done", "skipped")


def height_name(h):
    return next(n for a, z, n in HEIGHTS if a <= h < z)


# --------------------------------------------------------------------------
# Picking and checking
# --------------------------------------------------------------------------
def pick(gt, total=40, seed=0, edge=2):
    """Players from the label frames: round-robin over height x (clear, crossing), a different person
    each time while there are any. Left out: boxes cut off by the picture's edge, and boxes not known to
    be a player (the unnamed ones include coaches and ball boys)."""
    rng = np.random.default_rng(seed)
    clip_of = {f: c["id"] for c in gt["clips"] for f in c["frames"]}
    cells = {}
    for f, rec in gt["frames"].items():
        if not rec["boxes"]:
            continue
        B = np.array([b["box"] for b in rec["boxes"]], float)
        m = iou_matrix(B, B)
        np.fill_diagonal(m, 0)
        for b, x in zip(rec["boxes"], m.max(1)):
            x1, y1, x2, y2 = b["box"]
            if b["cls"] != "player" or x1 < edge or y1 < edge or x2 > gt["width"] - edge or y2 > gt["height"] - edge:
                continue
            who = (clip_of.get(int(f)), b.get("src") or f"{f}:{b['id']}")
            cells.setdefault((height_name(y2 - y1), bool(x > 0.05)), []).append(
                (who, {"frame": int(f), "box": list(b["box"]), "src": b.get("src"), "crossing": bool(x > 0.05)}))
    pools = {k: [cells[k][i] for i in rng.permutation(len(cells[k]))] for k in sorted(cells)}
    out, seen = [], set()
    for fresh in (True, False):  # people already picked only once everybody has been
        while len(out) < total:
            n = len(out)
            for pool in pools.values():
                i = next((i for i, (who, _) in enumerate(pool) if not fresh or who not in seen), None)
                if i is not None and len(out) < total:
                    who, c = pool.pop(i)
                    seen.add(who)
                    out.append(c)
            if len(out) == n:
                break
    out.sort(key=lambda c: (c["frame"], c["box"]))
    return [{"id": f"kp{i + 1}", **c, "state": "open", "joints": {}} for i, c in enumerate(out)]


def clean_joints(joints, w, h, state):
    """Validated copy of a crop's joints. Raises TruthError with a message for the person labelling."""
    if state not in STATES:
        raise TruthError(f"unknown state {state!r}")
    out = {}
    for k, v in joints.items():
        if k not in COCO:
            raise TruthError(f"unknown joint {k!r}")
        if v is None:
            out[k] = None
            continue
        try:
            x, y = (float(q) for q in v)
        except (TypeError, ValueError):
            raise TruthError("a joint needs a position") from None
        if not (0 <= x <= w and 0 <= y <= h):
            raise TruthError("a joint is outside the picture")
        out[k] = [round(x, 2), round(y, 2)]
    if state == "done":
        left = [j for j in JOINTS if j not in out]
        if left:
            raise TruthError(f"{len(left)} joints left: place them or say you can't tell")
        if not any(out.values()):
            raise TruthError("no joint is placed: skip this player instead")
    return out


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def pck(items, radius=(0.1, 0.05)):
    """items: [(crop, predicted (17, 2) in frame pixels or None, observed (17,) bool or None)].
    A crop the model gave nothing for counts as every joint missed."""
    rows = []
    for c, xy, seen in items:
        h = c["box"][3] - c["box"][1]
        for limb in LIMBS:
            err = {}
            for swap in (False, True):
                for p in limb:
                    for s, o in (("left", "right"), ("right", "left")):
                        t = c["joints"].get(f"{s}_{p}")
                        if t is None:
                            continue
                        j = COCO[f"{o if swap else s}_{p}"]
                        e = np.inf if xy is None else float(np.hypot(*(np.asarray(xy[j], float) - t))) / h
                        err[(swap, s, p)] = np.inf if np.isnan(e) else e
            hits = [sum(e <= radius[0] for (w, *_), e in err.items() if w is q) for q in (False, True)]
            free = hits[1] > hits[0]
            for (w, s, p), e in err.items():
                if not w:
                    rows.append({"part": p, "h": height_name(h), "crossing": c["crossing"], "e": e,
                                 "free": err[(free, s, p)],
                                 "seen": bool(seen is None or seen[COCO[f"{s}_{p}"]]) and np.isfinite(e)})
    if not rows:
        return None
    d = pd.DataFrame(rows)
    share = lambda q: round(float((q <= radius[0]).mean()), 4)  # noqa: E731
    cut = lambda k: {str(n): {"pck10": share(g["e"]), "n": len(g)} for n, g in d.groupby(k, sort=False)}  # noqa: E731
    fin = d["e"][np.isfinite(d["e"])]
    return {"crops": len(items), "joints": len(d), "pck10": share(d["e"]),
            "pck05": round(float((d["e"] <= radius[1]).mean()), 4), "sides_free": share(d["free"]),
            "pck10_when_confident": share(d["e"][d["seen"]]) if d["seen"].any() else None,
            "confident_share": round(float(d["seen"].mean()), 4),
            "median_error_heights": round(float(fin.median()), 4) if len(fin) else None,
            "by_part": cut("part"), "by_height": cut("h"),
            "by_crowding": {("crossing" if k == "True" else "clear"): v for k, v in cut("crossing").items()}}


def labelled(gt):
    return [c for c in (gt or {}).get("pose") or [] if c["state"] == "done"]


def pipeline_items(crops, tracks, poses):
    """The pipeline's poses on these crops: the labelled box finds its track by overlap, the track its
    pose. Crops on frames the pose stage didn't sample are left out."""
    sampled = set(poses["frame"].unique().tolist())
    by = {k: g for k, g in poses.groupby(["frame", "track_id"])}
    out = []
    for c in crops:
        if c["frame"] not in sampled:
            continue
        q = tracks[tracks["frame"] == c["frame"]]
        m = iou_matrix([c["box"]], q[["x1", "y1", "x2", "y2"]])[0]
        g = by.get((c["frame"], int(q["track_id"].iloc[int(m.argmax())]))) if len(m) and m.max() >= 0.5 else None
        if g is None:
            out.append((c, None, None))
            continue
        xy, seen = np.full((17, 2), np.nan), np.zeros(17, bool)
        j = g["joint_id"].to_numpy(int)
        xy[j] = g[["x", "y"]].to_numpy(float)
        seen[j] = (g["status"] != "missing").to_numpy()
        out.append((c, xy, seen))
    return out


def score_pipeline(match_id, tmp_dir=".tmp", config_dir="config", tracks=None, gt=None):
    """None when no crop is labelled, {"status"} when there are no poses on the labelled frames."""
    crops = labelled(gt or load_truth(match_id, config_dir))
    if not crops:
        return None
    frames = sorted({c["frame"] for c in crops})
    p = match_dir(match_id, tmp_dir) / "poses.parquet"
    if not p.exists():
        return {"status": "no poses.parquet: run the pose stage, or pose_truth.py score --backend"}
    poses = pd.read_parquet(p, columns=["frame", "track_id", "joint_id", "x", "y", "status"],
                            filters=[("frame", "in", frames)])
    if tracks is None:
        tracks = load_tracks(match_id, tmp_dir, config_dir)
    items = pipeline_items(crops, real_boxes(tracks[tracks["frame"].isin(frames).to_numpy()]), poses)
    if not items:
        return {"status": "the pose stage sampled none of the labelled frames"}
    return {"labelled": len(crops), **pck(items)}


def score_backend(crops, backend, source, kpt_thr):
    """Run a pose model on the labelled boxes. source: frames -> iterable of (frame, image)."""
    by = {}
    for c in crops:
        by.setdefault(c["frame"], []).append(c)
    items = []
    for f, img in source(sorted(by)):
        xy, conf = backend(img, np.array([c["box"] for c in by[f]], np.float32))
        items += [(c, xy[i], conf[i] >= kpt_thr) for i, c in enumerate(by[f])]
    if len(items) != len(crops):
        raise TruthError(f"only {len(items)} of {len(crops)} labelled players could be read from the video")
    return pck(items)


def status_line(gt):
    k = gt.get("pose") or []
    n = {s: sum(c["state"] == s for c in k) for s in STATES}
    cells = {}
    for c in k:
        q = f"{height_name(c['box'][3] - c['box'][1])} {'crossing' if c['crossing'] else 'clear'}"
        cells[q] = cells.get(q, 0) + 1
    return (f"pose: {n['done']}/{len(k)} players done, {n['skipped']} skipped  ("
            + ", ".join(f"{v} {q}" for q, v in sorted(cells.items())) + ")")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["sample", "status", "score"])
    ap.add_argument("--match-id", required=True)
    ap.add_argument("--tmp-dir", default=".tmp")
    ap.add_argument("--config-dir", default="config")
    ap.add_argument("--players", type=int, default=40)
    ap.add_argument("--force", action="store_true", help="sample: replace players that are already labelled")
    ap.add_argument("--backend", action="append", help="score: a pose model of estimate_pose.py (repeat to compare)")
    ap.add_argument("--device", default="auto", help="auto or cpu")
    ap.add_argument("--kpt-thr", type=float, default=0.3)
    a = ap.parse_args(argv)
    gt = load_truth(a.match_id, a.config_dir)
    if gt is None:
        raise SystemExit(f"pick the clips first: python tools/ground_truth.py sample --match-id {a.match_id}")
    try:
        if a.command == "sample":
            n = sum(c["state"] != "open" or bool(c["joints"]) for c in gt.get("pose") or [])
            if n and not a.force:
                raise SystemExit(f"{n} players are already labelled; --force throws them away")
            gt["pose"] = pick(gt, a.players)
            save_truth(gt, a.config_dir)
        if a.command in ("sample", "status"):
            print(status_line(gt))
        elif not a.backend:
            print(json.dumps(score_pipeline(a.match_id, a.tmp_dir, a.config_dir, gt=gt)
                             or {"status": "no player is labelled"}, indent=1))
        else:
            crops = labelled(gt)
            if not crops:
                raise SystemExit("no player is labelled")
            import estimate_pose as E
            video = load_meta(a.match_id, a.tmp_dir)["video"]
            print(json.dumps({b: score_backend(crops, E.make_backend(b, device=a.device),
                                               lambda fs: E.iter_frames(video, fs), a.kpt_thr)
                              for b in a.backend}, indent=1))
    except TruthError as e:
        raise SystemExit(str(e)) from None


if __name__ == "__main__":
    main()
