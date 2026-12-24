"""Hand-clicked pitch markings to measure where our calibration puts things (issue #78).

    python tools/pitch_truth.py sample --match-id <id>     # pick frames spread over the match
    python tools/pitch_truth.py status --match-id <id>
    python tools/pitch_truth.py score  --match-id <id>     # also in benchmark.py score

A painted corner is a point whose true position on the pitch is known from the
Laws of the Game. Somebody clicks it in the picture, the frame's homography turns
the click into metres, and the distance to the true position is the error. The
calibration is fitted to white pixels by software and never sees these clicks, so
unlike line agreement this can't flatter itself. Frames within 2 s of a frame
the calibration was seeded by hand on are never picked.

Kept in config/<id>_ground_truth.json under "pitch"; Stopframe's Label page
(#/truth/<id>?pitch=pl1) edits it:

    "pitch": [{"id": "pl1", "frame": 1200, "ask": ["halfway_far", ...], "state": "open" | "done" | "skipped",
               "points": {"halfway_far": [x, y] | null | "absent", ...}}]

null = can't tell (covered, blurred): never scored. "absent" = that marking isn't
in this picture at all. We only ask for markings the calibration says are in view,
so "absent" means the calibration is badly wrong, and it counts as a miss.
The page never shows where the calibration expects a marking.

What it does not measure: the pitch size (the lines are assumed to be on the
length x width in the calibration file) and how well a player's box finds the feet.
A click is good to a pixel or so; `one_px_m` says what a pixel is worth, and an
error near that is as good as this can tell.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_calibration, load_meta, match_config, pitch_dims, project_points  # noqa: E402
from _pitch import (  # noqa: E402
    CIRCLE_R, GOAL_AREA_DEPTH, GOAL_AREA_HALF_W, PENALTY_DEPTH, PENALTY_HALF_W, SPOT_DIST, project)
from ground_truth import TruthError, load_truth, save_truth  # noqa: E402

STATES = ("open", "done", "skipped")
ABSENT = "absent"


def markings(L=105.0, W=68.0):
    """{id: (words, (x, y))}. Far = the touchline at the top of the picture (y = 0). Only points a
    person can put a finger on: crossings of two lines and painted spots."""
    cy, arc = W / 2, float(np.sqrt(CIRCLE_R ** 2 - (PENALTY_DEPTH - SPOT_DIST) ** 2))
    out = {
        "halfway_far": ("halfway line meets the far touchline", (L / 2, 0)),
        "halfway_near": ("halfway line meets the near touchline", (L / 2, W)),
        "centre_spot": ("centre spot", (L / 2, cy)),
        "circle_far": ("centre circle crosses the halfway line, far side", (L / 2, cy - CIRCLE_R)),
        "circle_near": ("centre circle crosses the halfway line, near side", (L / 2, cy + CIRCLE_R)),
    }
    for s, x0, d in (("left", 0.0, 1.0), ("right", L, -1.0)):
        out[f"{s}_spot"] = (f"{s} penalty spot", (x0 + d * SPOT_DIST, cy))
        for e, sy in (("far", -1), ("near", 1)):
            out[f"{s}_corner_{e}"] = (f"{s} corner of the pitch, {e} side", (x0, 0.0 if e == "far" else W))
            for k, name, dep, half in (("box", "penalty area", PENALTY_DEPTH, PENALTY_HALF_W),
                                       ("six", "six-yard box", GOAL_AREA_DEPTH, GOAL_AREA_HALF_W)):
                out[f"{s}_{k}_{e}"] = (f"{s} {name}, front corner, {e} side", (x0 + d * dep, cy + sy * half))
                out[f"{s}_{k}_goal_{e}"] = (f"{s} {name} meets the goal line, {e} side", (x0, cy + sy * half))
            out[f"{s}_arc_{e}"] = (f"{s} penalty arc meets the penalty area, {e} side", (x0 + d * PENALTY_DEPTH, cy + sy * arc))
    return out


def homography(calib, frame):
    """Image -> pitch, as apply_calibration picks it; None when that frame has none of its own."""
    if "frame_H" not in calib:
        return calib["homography"]
    i = int(np.searchsorted(calib["frame_index"], frame))
    ok = i < len(calib["frame_index"]) and calib["frame_index"][i] == frame
    return calib["frame_H"][i] if ok else None


def in_view(H, marks, w, h, margin=0.03):
    """{id: expected image point} of the markings the calibration puts inside the picture."""
    Hw = np.linalg.inv(H)
    # sign so that points in front of the camera (the picture's lower middle) have positive depth
    if (Hw @ np.r_[project_points(H, [[w / 2, 0.8 * h]])[0], 1.0])[2] < 0:
        Hw = -Hw
    xy, ok = project(Hw, [p for _, p in marks.values()])
    m = margin * w
    return {k: q for k, q, o in zip(marks, xy, ok) if o and m <= q[0] <= w - m and m <= q[1] <= h - m}


def spread(points, n):
    """The n points furthest from each other (greedy), so one corner of the picture can't stand for all."""
    ids, P = list(points), np.array(list(points.values()), float)
    pick = [int(np.argmax(np.hypot(*(P - P.mean(0)).T)))]
    while len(pick) < min(n, len(ids)):
        d = np.min([np.hypot(*(P - P[i]).T) for i in pick], axis=0)
        d[pick] = -1
        pick.append(int(d.argmax()))
    return [ids[i] for i in sorted(pick, key=lambda i: P[i][0])]


def sample(calib, w, h, fps, periods=(), n_frames=12, per_frame=5, min_marks=3, seed=0):
    """Random frames, one from each equal slice of the calibrated match."""
    rng = np.random.default_rng(seed)
    fr = np.asarray(calib["frame_index"]) if "frame_index" in calib else np.array([calib.get("frame", 0)])
    if periods:
        fr = fr[np.any([(fr >= a) & (fr <= b) for a, b in periods], axis=0)]
    for k in calib.get("keyframes") or []:
        fr = fr[np.abs(fr - k["frame"]) > 2 * fps]
    marks = markings(*pitch_dims(calib))
    out = []
    for part in np.array_split(fr, n_frames):
        for f in rng.permutation(part)[:200]:
            v = in_view(homography(calib, f), marks, w, h)
            if len(v) >= min_marks:
                out.append({"frame": int(f), "ask": spread(v, per_frame)})
                break
    if not out:
        raise TruthError("no calibrated frame has enough markings in view")
    return [{"id": f"pl{i + 1}", **c, "state": "open", "points": {}} for i, c in enumerate(out)]


def clean_points(points, ask, w, h, state):
    if state not in STATES:
        raise TruthError(f"unknown state {state!r}")
    out = {}
    for k, v in points.items():
        if k not in ask:
            raise TruthError(f"{k!r} isn't asked for on this frame")
        if v is None or v == ABSENT:
            out[k] = v
            continue
        try:
            x, y = (float(q) for q in v)
        except (TypeError, ValueError):
            raise TruthError("a marking needs a position") from None
        if not (0 <= x <= w and 0 <= y <= h):
            raise TruthError("a marking is outside the picture")
        out[k] = [round(x, 2), round(y, 2)]
    if state == "done" and len(out) < len(ask):
        raise TruthError(f"{len(ask) - len(out)} markings left: click them or say why not")
    return out


def score_points(frames, calib):
    """Error in metres of every clicked marking. None when nothing is labelled."""
    marks = markings(*pitch_dims(calib))
    W = pitch_dims(calib)[1]
    rows, absent, no_h = [], 0, 0
    for c in frames:
        if c["state"] != "done":
            continue
        H = homography(calib, c["frame"])
        for k, v in c["points"].items():
            if v is None:
                continue
            if v == ABSENT or H is None:
                absent += v == ABSENT
                no_h += v != ABSENT
                rows.append((c["id"], marks[k][1][1], np.inf, np.nan))
                continue
            true = np.array(marks[k][1], float)
            at, dx, dy = project_points(H, [v, [v[0] + 1, v[1]], [v[0], v[1] + 1]])
            # the furthest one pixel in any direction moves the point
            px = float(np.linalg.svd(np.column_stack([dx - at, dy - at]), compute_uv=False)[0])
            rows.append((c["id"], true[1], float(np.hypot(*(at - true))), px))
    if not rows:
        return None
    ids, y = [r[0] for r in rows], np.array([r[1] for r in rows])
    e, px = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
    r3 = lambda v: round(float(v), 3) if np.isfinite(v) else None  # noqa: E731
    med = lambda q: r3(np.quantile(q, 0.5, method="lower"))  # noqa: E731  (inf-safe)
    bands = {"far": y < W / 3, "middle": (y >= W / 3) & (y <= 2 * W / 3), "near": y > 2 * W / 3}
    per = {i: float(np.quantile(e[[j == i for j in ids]], 0.5, method="lower")) for i in dict.fromkeys(ids)}
    worst = max(per, key=per.get)
    return {"frames": len(per), "markings": len(rows), "absent": absent, "no_homography": no_h,
            "median_error_m": med(e), "p90_error_m": r3(np.quantile(e, 0.9, method="lower")),
            "within_half_m": round(float((e <= 0.5).mean()), 4), "within_1m": round(float((e <= 1.0).mean()), 4),
            "one_px_m": r3(np.nanmedian(px)) if np.isfinite(px).any() else None,
            "by_side": {k: {"median_error_m": med(e[m]), "n": int(m.sum())} for k, m in bands.items() if m.any()},
            "worst_frame": {"id": worst, "median_error_m": r3(per[worst])}}


def score(match_id, config_dir="config", gt=None):
    gt = gt or load_truth(match_id, config_dir)
    if not any(c["state"] == "done" for c in (gt or {}).get("pitch") or []):
        return None
    calib = load_calibration(match_id, config_dir)
    return {"status": "no calibration"} if calib is None else score_points(gt["pitch"], calib)


def status_line(gt):
    k = gt.get("pitch") or []
    return (f"pitch: {sum(c['state'] == 'done' for c in k)}/{len(k)} frames done, "
            f"{sum(c['state'] == 'skipped' for c in k)} skipped, {sum(len(c['ask']) for c in k)} markings asked for")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["sample", "status", "score"])
    ap.add_argument("--match-id", required=True)
    ap.add_argument("--tmp-dir", default=".tmp")
    ap.add_argument("--config-dir", default="config")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--per-frame", type=int, default=5)
    ap.add_argument("--force", action="store_true", help="sample: replace frames that are already labelled")
    a = ap.parse_args(argv)
    gt = load_truth(a.match_id, a.config_dir)
    if gt is None:
        raise SystemExit(f"pick the clips first: python tools/ground_truth.py sample --match-id {a.match_id}")
    try:
        if a.command == "sample":
            n = sum(c["state"] != "open" or bool(c["points"]) for c in gt.get("pitch") or [])
            if n and not a.force:
                raise SystemExit(f"{n} frames are already labelled; --force throws them away")
            calib = load_calibration(a.match_id, a.config_dir)
            if calib is None:
                raise SystemExit("this match has no calibration")
            per = (match_config(a.match_id, a.tmp_dir, a.config_dir) or {}).get("periods") or {}
            spans = [(v["start_frame"], v["end_frame"]) for v in per.values()
                     if isinstance(v, dict) and v.get("start_frame") is not None and v.get("end_frame") is not None]
            gt["pitch"] = sample(calib, gt["width"], gt["height"], float(load_meta(a.match_id, a.tmp_dir)["fps"]),
                                 spans, a.frames, a.per_frame)
            save_truth(gt, a.config_dir)
        if a.command in ("sample", "status"):
            print(status_line(gt))
        else:
            print(json.dumps(score(a.match_id, a.config_dir, gt) or {"status": "no frame is labelled"}, indent=1))
    except TruthError as e:
        raise SystemExit(str(e)) from None


if __name__ == "__main__":
    main()
