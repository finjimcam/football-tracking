"""Hand-checked labels to score detection, tracking, names and the ball against (issue #78).

    python tools/ground_truth.py sample --match-id <id>          # pick the clips, pre-fill the boxes
    python tools/ground_truth.py status --match-id <id>
    python tools/ground_truth.py score  --match-id <id>          # also in benchmark.py score
    python tools/ground_truth.py export-mot --match-id <id> --out DIR [--images]
    python tools/ground_truth.py import-mot --match-id <id> --from DIR

Labels live in config/<id>_ground_truth.json. Stopframe's Label page
(#/truth/<id>, app/truth.py) edits them. `sample` picks short clips (4 s, a
frame every 0.4 s) covering small and large players, crowds and fast camera
moves, plus ordinary play, away from the calibration clips (the linker already
knows the names there). It copies today's boxes and names in as a DRAFT, so
labelling is correcting. Only frames marked done are scored. The draft is
frozen: re-tracking doesn't change it.

    {"version": 1, "match_id", "split": "tune" | "heldout",
     "clips": [{"id", "why", "start", "end", "frames": [...], "stats": {...}}],
     "frames": {"<frame>": {"done": bool,
        "boxes": [{"id", "box": [x1, y1, x2, y2], "cls": "player" | "official" | "other" | null,
                   "team": "team_a", "number": 7, "src": "t12", "by": "draft" | "hand"}],
        "ball": {"state": "visible", "xy": [x, y], "by"} | {"state": "hidden", "by"} | null}}}

cls null = nobody has said who it is (a frame can't be done with one left).
"other" = a person who isn't playing (coach, ball boy, photographer): boxes on
them are neither right nor wrong. A player nobody can name has number null.

The draft comes from the tracker being scored, so labels accepted without
looking flatter it. Missed players are the easiest to overlook.

MOTChallenge export: one sequence per clip (gt/gt.txt, gt/labels.txt,
seqinfo.ini, and pids.json, which maps the numeric ids back to people), done
frames only, which CVAT ("MOT 1.1") and TrackEval read.
"""
import argparse
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    apply_calibration, load_calibration, load_meta, load_player_map, load_tracks, match_config, match_dir, pitch_dims)

LOCK = threading.Lock()
CLASSES = ("player", "official", "other")
TEAMS = ("team_a", "team_b")
ALPHAS = np.arange(0.05, 0.96, 0.05)
HEIGHTS = ((0, 30, "<30px"), (30, 50, "30-50px"), (50, 80, "50-80px"), (80, np.inf, ">=80px"))


class TruthError(ValueError):
    pass


# --------------------------------------------------------------------------
# File
# --------------------------------------------------------------------------
def truth_path(match_id, config_dir="config"):
    return Path(config_dir) / f"{match_id}_ground_truth.json"


def load_truth(match_id, config_dir="config"):
    p = truth_path(match_id, config_dir)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_truth(gt, config_dir="config"):
    """Atomic: a crash while saving must not lose hours of labelling."""
    p = truth_path(gt["match_id"], config_dir)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(gt, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, p)


def pid(b):
    """Who a box is, as one string: 'a7' / 'b10' like player_map.json, else what the label says."""
    if b["cls"] == "player" and b.get("number") is not None:
        return ("a" if b["team"] == "team_a" else "b") + str(int(b["number"]))
    return f"{b['cls']}:{b.get('src') or b['id']}"


def clean_boxes(boxes, w, h, done):
    """Validated copy of a frame's boxes. Raises TruthError with a message for the person labelling."""
    out, seen, ids = [], set(), set()
    for b in boxes:
        try:
            x1, y1, x2, y2 = (float(v) for v in b["box"])
        except (KeyError, TypeError, ValueError):
            raise TruthError("a box needs four numbers") from None
        if not np.isfinite([x1, y1, x2, y2]).all():
            raise TruthError("a box needs four numbers")
        x1, x2 = sorted((min(max(x1, 0), w), min(max(x2, 0), w)))
        y1, y2 = sorted((min(max(y1, 0), h), min(max(y2, 0), h)))
        if x2 - x1 < 2 or y2 - y1 < 4:
            raise TruthError("a box is too small")
        cls = b.get("cls")
        if cls is not None and cls not in CLASSES:
            raise TruthError(f"unknown class {cls!r}")
        if cls is None and done:
            raise TruthError("say who every box is (or delete it) before marking the frame done")
        r = {"id": str(b.get("id") or ""), "box": [round(v, 1) for v in (x1, y1, x2, y2)], "cls": cls,
             "src": str(b["src"]) if b.get("src") else None, "by": "hand" if b.get("by") == "hand" else "draft"}
        if not r["id"] or r["id"] in ids:
            raise TruthError("box ids must be unique")
        ids.add(r["id"])
        if cls == "player":
            if b.get("team") not in TEAMS:
                raise TruthError("a player needs a team")
            r["team"] = b["team"]
            r["number"] = int(b["number"]) if b.get("number") is not None else None
            if r["number"] is not None:
                if pid(r) in seen:
                    raise TruthError(f"No. {r['number']} is on two boxes in this frame")
                seen.add(pid(r))
        out.append(r)
    return out


def clean_ball(ball, w, h, done):
    if ball is None:
        if done:
            raise TruthError("mark the ball (or say it's hidden) before marking the frame done")
        return None
    by = "hand" if ball.get("by") == "hand" else "draft"
    if ball.get("state") == "hidden":
        return {"state": "hidden", "by": by}
    try:
        x, y = (float(v) for v in ball["xy"])
    except (KeyError, TypeError, ValueError):
        raise TruthError("the ball needs a position") from None
    if not (0 <= x <= w and 0 <= y <= h):
        raise TruthError("the ball is outside the picture")
    return {"state": "visible", "xy": [round(x, 1), round(y, 1)], "by": by}


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------
def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    w = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    h = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    i = w.clip(0) * h.clip(0)
    area = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])  # noqa: E731
    return i / np.maximum(area(a)[:, None] + area(b)[None, :] - i, 1e-9)


def window_stats(p, starts, length, step):
    """Per candidate window: people in view, their height, how many overlap somebody, and how fast
    the picture moves (median box movement, heights per second: a stand-in for motion blur)."""
    rows = []
    fr = p["frame"].to_numpy()
    B = p[["x1", "y1", "x2", "y2"]].to_numpy(float)
    tid = p["track_id"].to_numpy()
    for s in starts:
        n, hh, ov, mv, prev = [], [], [], [], None
        for f in range(s, s + length, step):
            a, z = np.searchsorted(fr, [f, f + 1])
            b = B[a:z]
            n.append(len(b))
            if not len(b):
                prev = None
                continue
            hs = b[:, 3] - b[:, 1]
            hh.append(np.median(hs))
            m = iou_matrix(b, b)
            np.fill_diagonal(m, 0)
            ov.append(float((m.max(1) > 0.05).mean()))
            cur = dict(zip(tid[a:z].tolist(), (b[:, :2] + b[:, 2:]) / 2))
            if prev:
                d = [np.hypot(*(cur[t] - prev[t])) for t in cur if t in prev]
                if d:
                    mv.append(np.median(d) / np.median(hs) / step)
            prev = cur
        rows.append({"start": s, "people": float(np.mean(n)), "min_people": int(min(n)),
                     "height_px": float(np.median(hh)) if hh else 0.0, "overlap": float(np.mean(ov)) if ov else 0.0,
                     "move": float(np.median(mv)) if mv else 0.0})
    return pd.DataFrame(rows)


def pick_windows(st, n_typical=2, min_people=10, spread=1500, seed=0):
    """One window each for small / large players, a crowd and a fast camera, then ordinary ones at
    random, all at least `spread` frames apart. [(why, start)]"""
    st = st[st["min_people"] >= min_people]
    out = []

    def free(d):
        return d[[all(abs(s - o) >= spread for _, o in out) for s in d["start"]]]
    for why, col, asc in (("small players", "height_px", True), ("large players", "height_px", False),
                          ("crowded", "overlap", False), ("fast camera", "move", False)):
        d = free(st).sort_values([col, "start"], ascending=[asc, True])
        if len(d):
            # not the single most extreme window (often a glitch): the one 5% in
            out.append((why, int(d.iloc[int(0.05 * (len(d) - 1))]["start"])))
    rng = np.random.default_rng(seed)
    for _ in range(n_typical):
        d = free(st)
        if len(d):
            out.append(("ordinary play", int(d["start"].iloc[int(rng.integers(len(d)))])))
    return out


def on_pitch(df, calib, margin=2.0):
    if calib is None or not len(df):
        return np.ones(len(df), bool)
    q, _ = apply_calibration(df.copy(), calib)
    L, W = pitch_dims(calib)
    # a frame without a calibration has no position: keep its boxes
    x, y = q["pitch_x"].to_numpy(float), q["pitch_y"].to_numpy(float)
    return np.isnan(x) | ((x >= -margin) & (x <= L + margin) & (y >= -margin) & (y <= W + margin))


def real_boxes(t):
    """Player rows with a detected box: rows the pipeline filled in have a position and maybe no box."""
    t = t[(t["class"] == "player").to_numpy() & t["x1"].notna().to_numpy()] if "class" in t else t[t["x1"].notna()]
    if "status" in t:
        st = t["status"].astype(object)
        t = t[(st.isna() | (st == "detected")).to_numpy()]
    return t


def track_names(pm):
    """({track_id: (team, number)}, officials, other people) from player_map.json."""
    who = {}
    for v in (pm or {}).get("players", {}).values():
        if v.get("number") is not None and v.get("team") in TEAMS:
            for t in v.get("track_ids") or []:
                who[int(t)] = (v["team"], int(v["number"]))
    off, oth = set(), set()
    for r in (pm or {}).get("ignored_tracks") or []:
        if isinstance(r, dict) and r.get("reason") == "official":
            off.add(int(r["track_id"]))
        elif isinstance(r, dict) and r.get("reason") == "off_pitch":
            oth.add(int(r["track_id"]))
    return who, off, oth


def draft_frames(frames, tracks, det, ball, pm, calib, min_conf=0.25):
    """Today's boxes on these frames: the tracker's, then confident detections it left out."""
    who, off, oth = track_names(pm)
    want = set(frames)
    t = real_boxes(tracks[tracks["frame"].isin(want)])
    d = det[det["frame"].isin(want) & (det["class"] == "player") & (det["conf"] >= min_conf)]
    d = d[on_pitch(d, calib)]
    b = ball[ball["frame"].isin(want)] if ball is not None else None
    out = {}
    for f in frames:
        boxes, seen = [], set()
        for r in t[t["frame"] == f].itertuples():
            tid = int(r.track_id)
            c = {"id": f"d{len(boxes)}", "box": [round(float(v), 1) for v in (r.x1, r.y1, r.x2, r.y2)],
                 "cls": None, "src": f"t{tid}", "by": "draft"}
            if tid in who and who[tid] not in seen:
                seen.add(who[tid])
                c.update(cls="player", team=who[tid][0], number=who[tid][1])
            elif tid in off or tid in oth:
                c["cls"] = "official" if tid in off else "other"
            boxes.append(c)
        for r in d[d["frame"] == f].itertuples():
            bx = [float(r.x1), float(r.y1), float(r.x2), float(r.y2)]
            if not boxes or iou_matrix([bx], [q["box"] for q in boxes]).max() < 0.5:
                boxes.append({"id": f"d{len(boxes)}", "box": [round(v, 1) for v in bx], "cls": None, "src": None,
                              "by": "draft"})
        bl = None
        if b is not None:
            q = b[(b["frame"] == f) & ~b["interp"].astype(bool)] if "interp" in b else b[b["frame"] == f]
            if len(q):
                q = q.iloc[0]
                bl = {"state": "visible", "xy": [round(float(q.x1 + q.x2) / 2, 1), round(float(q.y1 + q.y2) / 2, 1)],
                      "by": "draft"}
        out[str(f)] = {"done": False, "boxes": boxes, "ball": bl}
    return out


def sample(match_id, tmp_dir=".tmp", config_dir="config", clip_s=4.0, every_s=0.4, typical=2, split="tune", seed=0):
    meta = load_meta(match_id, tmp_dir)
    fps = float(meta["fps"])
    M = match_dir(match_id, tmp_dir)
    tracks = load_tracks(match_id, tmp_dir, config_dir)
    p = real_boxes(tracks).sort_values("frame", kind="stable")
    lo, hi = int(p["frame"].min()), int(p["frame"].max())
    step = max(1, round(every_s * fps))
    length = max(1, round(clip_s / every_s)) * step
    starts = np.arange(lo, hi - length, round(10 * fps))
    cfg = match_config(match_id, tmp_dir, config_dir) or {}
    spans = [(v["start_frame"], v["end_frame"]) for v in (cfg.get("periods") or {}).values()
             if isinstance(v, dict) and v.get("start_frame") is not None and v.get("end_frame") is not None]
    if spans:
        starts = np.array([s for s in starts if any(a <= s and s + length <= b for a, b in spans)], int)
    cal = Path(config_dir) / f"{match_id}_calibration_clips.json"
    pad = 10 * fps
    for c in (json.loads(cal.read_text(encoding="utf-8")).get("clips") or []) if cal.exists() else []:
        starts = starts[(starts + length < c["start"] - pad) | (starts > c["end"] + pad)]
    st = window_stats(p, starts.tolist(), length, step)
    picks = pick_windows(st, typical, spread=round(60 * fps), seed=seed) if len(st) else []
    if not picks:
        raise TruthError("no window has enough people in view to label")
    by = st.set_index("start")
    clips = [{"id": f"gt{i + 1}", "why": why, "start": s, "end": s + length - 1,
              "frames": list(range(s, s + length, step)),
              "stats": {k: round(float(by.loc[s, k]), 3) for k in ("people", "height_px", "overlap", "move")}}
             for i, (why, s) in enumerate(sorted(picks, key=lambda q: q[1]))]
    frames = [f for c in clips for f in c["frames"]]
    det = pd.read_parquet(M / "detections.parquet", columns=["frame", "class", "x1", "y1", "x2", "y2", "foot_x",
                                                             "foot_y", "conf"],
                          filters=[("frame", "in", frames)])
    bp = M / "ball_track.parquet"
    ball = pd.read_parquet(bp) if bp.exists() else None
    return {"version": 1, "match_id": match_id, "split": split, "fps": fps, "width": int(meta["width"]),
            "height": int(meta["height"]), "clips": clips,
            "frames": draft_frames(frames, tracks, det, ball, load_player_map(match_id, tmp_dir),
                                   load_calibration(match_id, config_dir))}


# --------------------------------------------------------------------------
# Scoring (pure functions on per-frame arrays)
# --------------------------------------------------------------------------
def _match(sim, thr):
    """One-to-one pairs (rows, cols) with similarity >= thr: as many as possible, then the closest."""
    from scipy.optimize import linear_sum_assignment
    if not sim.size:
        return np.zeros(0, int), np.zeros(0, int)
    ok = sim >= thr
    r, c = linear_sum_assignment(-(ok * (1.0 + sim * 1e-3)))
    k = ok[r, c]
    return r[k], c[k]


def detection_scores(frames, thr=0.5, op_conf=0.25):
    """frames: [(gt boxes, ignore boxes, predicted boxes, conf)]. AP at IoU thr (all-point), P / R at
    op_conf, recall by player height. Greedy by confidence, as COCO does; a prediction left over that
    sits on an ignore box is dropped."""
    recs, n_gt = [], 0
    by_h = {n: [0, 0] for *_, n in HEIGHTS}
    for g, ig, pb, cf in frames:
        g, pb = np.asarray(g, float).reshape(-1, 4), np.asarray(pb, float).reshape(-1, 4)
        n_gt += len(g)
        order = np.argsort(-np.asarray(cf, float), kind="stable")
        s, si = iou_matrix(pb, g), iou_matrix(pb, ig)
        taken = np.zeros(len(g), bool)
        hit = np.zeros(len(g), bool)
        for i in order:
            free = np.where(taken, -1, s[i]) if len(g) else np.zeros(0)
            j = int(free.argmax()) if len(g) else -1
            if j >= 0 and free[j] >= thr:
                taken[j] = True
                hit[j] = cf[i] >= op_conf
                recs.append((cf[i], 1))
            elif not (si.shape[1] and si[i].max() >= thr):
                recs.append((cf[i], 0))
        for h, ok in zip(g[:, 3] - g[:, 1], hit):
            n = next(n for a, z, n in HEIGHTS if a <= h < z)
            by_h[n][0] += int(ok)
            by_h[n][1] += 1
    out = {"gt_boxes": n_gt, "op_conf": op_conf, "ap50": None, "precision": None, "recall": None}
    if n_gt and recs:
        r = np.array(sorted(recs, key=lambda q: -q[0]), float)
        tp = np.cumsum(r[:, 1])
        prec, rec = tp / np.arange(1, len(r) + 1), tp / n_gt
        env = np.maximum.accumulate(prec[::-1])[::-1]
        out["ap50"] = round(float((np.diff(np.r_[0, rec]) * env).sum()), 4)
        k = int((r[:, 0] >= op_conf).sum())
        if k:
            out["precision"] = round(float(prec[k - 1]), 4)
        out["recall"] = round(float(rec[k - 1]) if k else 0.0, 4)
    elif n_gt:
        out["recall"], out["ap50"] = 0.0, 0.0
    out["recall_by_height"] = {n: {"recall": round(a / b, 4), "n": b} for n, (a, b) in by_h.items() if b}
    return out


def tracking_scores(frames):
    """HOTA / DetA / AssA (Luiten et al. 2020) and IDF1 (Ristani et al. 2016).
    frames: [(sequence, gt ids, gt boxes, predicted ids, predicted boxes)]. Ids only mean something
    inside their own sequence. Same method as TrackEval: HOTA's matching prefers pairs of tracks that
    overlap over the whole sequence."""
    from scipy.optimize import linear_sum_assignment
    G, P, data = {}, {}, []
    for seq, gi, gb, pi, pb in frames:
        a = np.array([G.setdefault((seq, i), len(G)) for i in gi], int)
        b = np.array([P.setdefault((seq, i), len(P)) for i in pi], int)
        data.append((a, b, iou_matrix(gb, pb)))
    nG, nP = len(G), len(P)
    n_g, n_p = sum(len(a) for a, *_ in data), sum(len(b) for _, b, _ in data)
    if not n_g:
        return {"hota": None, "deta": None, "assa": None, "idf1": None, "idp": None, "idr": None}
    cg, cp = np.zeros(nG), np.zeros(nP)
    pot, co = np.zeros((nG, nP)), np.zeros((nG, nP))
    for a, b, s in data:
        np.add.at(cg, a, 1)
        np.add.at(cp, b, 1)
        if s.size:
            den = s.sum(0)[None] + s.sum(1)[:, None] - s
            pot[np.ix_(a, b)] += np.where(s > 0, s / np.maximum(den, 1e-9), 0)
            co[np.ix_(a, b)] += s >= 0.5
    # IDF1: the best one-to-one pairing of tracks over each sequence
    idtp = 0.0
    if nP:
        r, c = linear_sum_assignment(-co)
        idtp = float(co[r, c].sum())
    align = pot / np.maximum(cg[:, None] + cp[None] - pot, 1e-9)
    det, ass = [], []
    for al in ALPHAS:
        m = np.zeros((nG, nP))
        tp = 0
        for a, b, s in data:
            if not s.size:
                continue
            ok = s >= al - 1e-9
            r, c = linear_sum_assignment(-(align[np.ix_(a, b)] * s * ok))
            k = ok[r, c]
            np.add.at(m, (a[r[k]], b[c[k]]), 1)
            tp += int(k.sum())
        ac = m / np.maximum(cg[:, None] + cp[None] - m, 1e-9)
        ass.append(float((m * ac).sum() / tp) if tp else 0.0)
        det.append(tp / (n_g + n_p - tp))
    det, ass = np.array(det), np.array(ass)
    return {"hota": round(float(np.sqrt(det * ass).mean()), 4), "deta": round(float(det.mean()), 4),
            "assa": round(float(ass.mean()), 4), "idf1": round(2 * idtp / (n_g + n_p), 4),
            "idp": round(idtp / n_p, 4) if n_p else None, "idr": round(idtp / n_g, 4)}


def name_scores(frames, thr=0.5):
    """Per labelled player with a known number: right name, wrong name, box without a name, no box.
    frames: [(gt names, gt boxes, predicted names or None, predicted boxes)]"""
    n = dict.fromkeys(("right", "wrong", "unnamed", "no_box"), 0)
    for gn, gb, pn, pb in frames:
        r, c = _match(iou_matrix(gb, pb), thr)
        m = dict(zip(r.tolist(), c.tolist()))
        for i, g in enumerate(gn):
            k = "no_box" if i not in m else "unnamed" if pn[m[i]] is None else "right" if pn[m[i]] == g else "wrong"
            n[k] += 1
    tot = sum(n.values())
    named = n["right"] + n["wrong"]
    return {"players": tot, **{k: round(v / tot, 4) if tot else None for k, v in n.items()},
            "right_when_named": round(n["right"] / named, 4) if named else None}


def ball_scores(frames, radius):
    """frames: [(true xy or None when hidden, predicted xy or None)]"""
    vis = [(t, q) for t, q in frames if t is not None]
    hid = [q for t, q in frames if t is None]
    d = [np.hypot(t[0] - q[0], t[1] - q[1]) for t, q in vis if q is not None]
    ok = sum(x <= radius for x in d)
    return {"visible_frames": len(vis), "hidden_frames": len(hid), "radius_px": round(float(radius), 1),
            "found": round(ok / len(vis), 4) if vis else None,
            "wrong_place": round((len(d) - ok) / len(vis), 4) if vis else None,
            "invented_when_hidden": round(sum(q is not None for q in hid) / len(hid), 4) if hid else None,
            "median_error_px": round(float(np.median(d)), 1) if d else None}


def score(match_id, tmp_dir=".tmp", config_dir="config", tracks=None, gt=None):
    """Every score the done frames allow, or None when nothing is labelled. `tracks`: frame, track_id,
    box and status columns of the player rows, if the caller has them loaded."""
    gt = gt or load_truth(match_id, config_dir)
    done = sorted(int(f) for f, r in (gt or {}).get("frames", {}).items() if r["done"])
    if not done:
        return None
    clip_of = {f: c["id"] for c in gt["clips"] for f in c["frames"]}
    M = match_dir(match_id, tmp_dir)
    if tracks is None:
        tracks = load_tracks(match_id, tmp_dir, config_dir)
    t = real_boxes(tracks[tracks["frame"].isin(done).to_numpy()])
    who, off, oth = track_names(load_player_map(match_id, tmp_dir))
    det = pd.read_parquet(M / "detections.parquet", filters=[("frame", "in", done)],
                          columns=["frame", "class", "x1", "y1", "x2", "y2", "foot_x", "foot_y", "conf"])
    det = det[det["class"] == "player"]
    det = det[on_pitch(det, load_calibration(match_id, config_dir))]
    bp = M / "ball_track.parquet"
    ball = pd.read_parquet(bp, columns=["frame", "x1", "y1", "x2", "y2"], filters=[("frame", "in", done)]
                           ) if bp.exists() else None
    XY = ["x1", "y1", "x2", "y2"]
    F_det, F_trk, F_name, F_ball = [], [], [], []
    for f in done:
        lab = gt["frames"][str(f)]
        people = [b for b in lab["boxes"] if b["cls"] in ("player", "official")]
        players = [b for b in people if b["cls"] == "player"]
        ignore = [b["box"] for b in lab["boxes"] if b["cls"] == "other"]
        d = det[det["frame"] == f]
        F_det.append(([b["box"] for b in people], ignore, d[XY].to_numpy(float), d["conf"].to_numpy(float)))
        q = t[t["frame"] == f]
        tid, pb = q["track_id"].to_numpy(int), q[XY].to_numpy(float)
        names = [who.get(int(i)) for i in tid]
        names = [None if n is None else ("a" if n[0] == "team_a" else "b") + str(n[1]) for n in names]
        # the tracks that claim to be players: an official or bystander among them is a false positive
        keep = np.array([int(i) not in off and int(i) not in oth for i in tid], bool)
        F_trk.append((clip_of.get(f, ""), [pid(b) for b in players], [b["box"] for b in players],
                      tid[keep].tolist(), pb[keep]))
        known = [b for b in players if b.get("number") is not None]
        F_name.append(([pid(b) for b in known], [b["box"] for b in known], names, pb))
        if ball is not None and lab["ball"]:
            r = ball[ball["frame"] == f]
            at = None if r.empty else ((r.x1.iloc[0] + r.x2.iloc[0]) / 2, (r.y1.iloc[0] + r.y2.iloc[0]) / 2)
            F_ball.append((lab["ball"]["xy"] if lab["ball"]["state"] == "visible" else None, at))
    n_box = sum(len(gt["frames"][str(f)]["boxes"]) for f in done)
    hand = sum(b["by"] == "hand" for f in done for b in gt["frames"][str(f)]["boxes"])
    return {"split": gt.get("split", "tune"), "frames_done": len(done), "frames_total": len(gt["frames"]),
            "clips": len({clip_of.get(f) for f in done}), "boxes": n_box,
            "boxes_corrected_by_hand": round(hand / n_box, 4) if n_box else None,
            "detection": detection_scores(F_det), "tracking": tracking_scores(F_trk), "names": name_scores(F_name),
            "ball": ball_scores(F_ball, 0.01 * gt["width"]) if F_ball else None}


# --------------------------------------------------------------------------
# MOTChallenge
# --------------------------------------------------------------------------
def export_mot(gt, out, images=False, video=None):
    out, n = Path(out), 0
    for c in gt["clips"]:
        fr = [f for f in c["frames"] if gt["frames"][str(f)]["done"]]
        if not fr:
            continue
        d = out / c["id"]
        (d / "gt").mkdir(parents=True, exist_ok=True)
        ids, lines = {}, []
        for i, f in enumerate(fr, 1):
            for b in gt["frames"][str(f)]["boxes"]:
                x1, y1, x2, y2 = b["box"]
                k = ids.setdefault(pid(b), len(ids) + 1)
                cls = CLASSES.index(b["cls"]) + 1
                lines.append(f"{i},{k},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{int(cls != 3)},{cls},1.0")
        (d / "gt" / "gt.txt").write_text("\n".join(lines) + "\n")
        (d / "gt" / "labels.txt").write_text("\n".join(CLASSES) + "\n")
        (d / "pids.json").write_text(json.dumps({"match_id": gt["match_id"], "clip": c["id"], "frames": fr,
                                                 "ids": {str(v): k for k, v in ids.items()}}, indent=1))
        fps = gt["fps"] / (c["frames"][1] - c["frames"][0] if len(c["frames"]) > 1 else 1)
        (d / "seqinfo.ini").write_text(f"[Sequence]\nname={c['id']}\nimDir=img1\nframeRate={fps:.3f}\nseqLength={len(fr)}\n"
                                       f"imWidth={gt['width']}\nimHeight={gt['height']}\nimExt=.jpg\n")
        if images:
            import cv2
            (d / "img1").mkdir(exist_ok=True)
            cap = cv2.VideoCapture(str(video))
            for i, f in enumerate(fr, 1):
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, im = cap.read()
                if not ok:
                    raise TruthError(f"can't read frame {f} of {video}")
                cv2.imwrite(str(d / "img1" / f"{i:06d}.jpg"), im)
            cap.release()
        n += 1
    return n


def import_mot(gt, src):
    """Boxes edited in another tool, back into the labels: replaces the boxes of the frames in each
    sequence's pids.json. A numeric id that isn't in it is a new person: unnamed, so its frame goes
    back to not done."""
    n = 0
    for pj in sorted(Path(src).glob("*/pids.json")):
        m = json.loads(pj.read_text())
        if m["match_id"] != gt["match_id"]:
            raise TruthError(f"{pj} is for {m['match_id']}")
        rows = [r.split(",") for r in (pj.parent / "gt" / "gt.txt").read_text().splitlines() if r.strip()]
        new = {f: [] for f in m["frames"]}
        for r in rows:
            f, who = m["frames"][int(r[0]) - 1], m["ids"].get(str(int(r[1])))
            x, y, w, h = (float(v) for v in r[2:6])
            b = {"id": f"m{len(new[f])}", "box": [x, y, x + w, y + h], "cls": None, "src": f"mot{r[1]}", "by": "hand"}
            if who and ":" in who:
                b["cls"], b["src"] = who.split(":", 1)
                if b["cls"] == "player":  # a player nobody could name: the id doesn't hold the team
                    old = next((q for q in gt["frames"][str(f)]["boxes"] if pid(q) == who), None)
                    b.update(team=old["team"], number=None) if old else b.update(cls=None)
            elif who:
                b.update(cls="player", team="team_a" if who[0] == "a" else "team_b", number=int(who[1:]))
            new[f].append(b)
        for f, bs in new.items():
            rec = gt["frames"][str(f)]
            done = rec["done"] and all(b["cls"] for b in bs)
            rec["boxes"], rec["done"] = clean_boxes(bs, gt["width"], gt["height"], done), done
            n += 1
    return n


def status_lines(gt):
    out = []
    for c in gt["clips"]:
        fr = [gt["frames"][str(f)] for f in c["frames"]]
        out.append(f"{c['id']:<5} {c['why']:<14} frames {c['start']}-{c['end']}  {sum(r['done'] for r in fr)}/{len(fr)} done, "
                   f"{sum(len(r['boxes']) for r in fr)} boxes, {sum(b['cls'] is None for r in fr for b in r['boxes'])} to name"
                   f"  (people {c['stats']['people']:.0f}, height {c['stats']['height_px']:.0f} px, "
                   f"overlapping {c['stats']['overlap']:.0%})")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["sample", "status", "score", "export-mot", "import-mot"])
    ap.add_argument("--match-id", required=True)
    ap.add_argument("--tmp-dir", default=".tmp")
    ap.add_argument("--config-dir", default="config")
    ap.add_argument("--clip-s", type=float, default=4.0)
    ap.add_argument("--every-s", type=float, default=0.4, help="Seconds between labelled frames")
    ap.add_argument("--typical", type=int, default=2, help="Ordinary-play clips on top of the four chosen for difficulty")
    ap.add_argument("--split", choices=["tune", "heldout"], default="tune",
                    help="heldout: a match never used to tune anything, only to check")
    ap.add_argument("--force", action="store_true", help="sample: replace labels that have done frames")
    ap.add_argument("--out", default=None)
    ap.add_argument("--from", dest="src", default=None)
    ap.add_argument("--images", action="store_true", help="export-mot: write the frames as JPEGs too")
    a = ap.parse_args(argv)
    gt = load_truth(a.match_id, a.config_dir)
    try:
        if a.command == "sample":
            n = sum(r["done"] for r in gt["frames"].values()) if gt else 0
            if n and not a.force:
                raise SystemExit(f"{n} frames are already labelled; --force throws them away")
            pose = (gt or {}).get("pose")
            gt = sample(a.match_id, a.tmp_dir, a.config_dir, a.clip_s, a.every_s, a.typical, a.split)
            if pose:  # joints (tools/pose_truth.py) carry their own frame and box: new clips don't touch them
                gt["pose"] = pose
            save_truth(gt, a.config_dir)
        elif gt is None:
            raise SystemExit(f"no labels yet: python tools/ground_truth.py sample --match-id {a.match_id}")
        if a.command in ("sample", "status"):
            print("\n".join(status_lines(gt)))
        elif a.command == "score":
            print(json.dumps(score(a.match_id, a.tmp_dir, a.config_dir) or {"status": "no frame is marked done"}, indent=1))
        elif a.command == "export-mot":
            if not a.out:
                raise SystemExit("--out DIR")
            video = load_meta(a.match_id, a.tmp_dir)["video"] if a.images else None
            print(f"{export_mot(gt, a.out, a.images, video)} sequence(s) in {a.out}")
        else:
            if not a.src:
                raise SystemExit("--from DIR")
            n = import_mot(gt, a.src)
            save_truth(gt, a.config_dir)
            print(f"{n} frames read back")
    except TruthError as e:
        raise SystemExit(str(e)) from None


if __name__ == "__main__":
    main()
