"""Compare person/ball detectors on the same frames (issue #81).

    python tools/compare_detectors.py run   --match-id <id> --out DIR --models yolo26n.pt@1280 yolo26s.pt@1280 ...
    python tools/compare_detectors.py score --match-id <id> --out DIR [--panel yolo26x.pt@1920 rtdetr-l.pt@1280]

`run` puts each model (weights@imgsz) over the ground-truth clips (config/<id>_ground_truth.json,
tools/ground_truth.py): every labelled frame plus the frame before and after it. It writes
DIR/<match_id>/<weights>_<imgsz>.parquet and a .json with the time per frame and GPU memory, and skips
models it already has. `+nms` after the size runs a yolo26 with NMS instead of its NMS-free head. Needs the GPU for a few minutes. Never writes to .tmp.

`score` reads those files (no GPU, seconds), so new labels can be scored without detecting again:

- labels     AP50, precision, recall by player height on the frames marked done. The only real accuracy.
- panel      the same scores against boxes BOTH panel models found (conf >= 0.25); a box only one of them has
             counts neither way. This is agreement between models, not accuracy: what every model misses, or
             they all get wrong, doesn't show. A panel model's own row is flagged, since it scores itself.
- ball       share of balls with a box within 1% of the picture's width, at any confidence and at 0.25: labelled
             balls, or spots where both panel models have a ball (conf >= 0.1), the surest one per frame.
- flicker    a person boxed at the same place one frame before and one frame after, but not in between: a sure
             miss, by the model's own account. Misses that last don't show.
- duplicates same-frame person pairs with IoU > 0.6, per frame.

Only people on the pitch count (2 m margin, live calibration). Models are compared at one confidence
(--conf, default 0.15: what the tracker keeps) and at the recall each reaches at 95% precision, which doesn't
depend on how a model scales its confidence.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_calibration, load_meta  # noqa: E402
from detect_frames import box_iou, class_ids, model_input_size, nms_free_head  # noqa: E402
from ground_truth import HEIGHTS, _match, detection_scores, load_truth, on_pitch  # noqa: E402

XY = ["x1", "y1", "x2", "y2"]
COLS = ["frame", "class"] + XY + ["foot_x", "foot_y", "conf"]
PANEL = ("yolo26x.pt@1920", "rtdetr-l.pt@1280")


def parse_spec(spec):
    """'dir/yolo26s.pt@1280' -> (weights, 1280, 'yolo26s_1280', False); '+nms' at the end asks for the NMS head."""
    nms = spec.endswith("+nms")
    weights, _, size = spec.removesuffix("+nms").rpartition("@")
    if not weights or not size.isdigit():
        raise SystemExit(f"{spec}: write a model as weights@imgsz, e.g. yolo26s.pt@1280")
    return weights, int(size), f"{Path(weights).stem}_{size}" + ("_nms" if nms else ""), nms


def triples(gt):
    """The labelled frames, and those plus their neighbours."""
    mid = sorted(int(f) for f in gt["frames"])
    return mid, sorted({g for f in mid for g in (f - 1, f, f + 1) if g >= 0})


# --------------------------------------------------------------------------
# Scoring (pure)
# --------------------------------------------------------------------------
def panel_truth(a, b, conf=0.25, iou=0.5):
    """(boxes both have, boxes only one has) from two (boxes, conf) sets. Shared boxes are averaged; a weak
    box from either side counts as "only one has it", so it is never held against anybody."""
    (ba, ca), (bb, cb) = [(np.asarray(x, float).reshape(-1, 4), np.asarray(c, float)) for x, c in (a, b)]
    sa, sb = ca >= conf, cb >= conf
    i, j = _match(box_iou(ba[sa], bb[sb]), iou)
    sure = (ba[sa][i] + bb[sb][j]) / 2
    rest = np.vstack([np.delete(ba[sa], i, 0), np.delete(bb[sb], j, 0), ba[~sa], bb[~sb]])
    return sure, rest


def flicker(before, now, after, iou=0.5):
    """[(height, missed)] for every box that before and after agree on: is it there now? Expects the box
    halfway between the two."""
    before, now, after = (np.asarray(x, float).reshape(-1, 4) for x in (before, now, after))
    i, j = _match(box_iou(before, after), iou)
    mid = (before[i] + after[j]) / 2
    hit, _ = _match(box_iou(mid, now), 0.3)
    missed = np.ones(len(mid), bool)
    missed[hit] = False
    return list(zip((mid[:, 3] - mid[:, 1]).tolist(), missed.tolist()))


def recall_at_precision(frames, precision=0.95, iou=0.5):
    """Best recall over confidence thresholds with at least this precision."""
    confs = np.unique(np.round(np.concatenate([np.asarray(f[3], float) for f in frames] or [np.zeros(0)]), 2))
    best = None
    for c in confs:
        s = detection_scores(frames, iou, c)
        if s["precision"] is not None and s["precision"] >= precision and (best is None or s["recall"] > best[0]):
            best = (s["recall"], float(c))
    return best


def panel_ball(a, b, radius, conf=0.1):
    """Centre of the surest ball two (centres, conf) sets agree on, or None."""
    (pa, ca), (pb, cb) = [(np.asarray(x, float).reshape(-1, 2), np.asarray(c, float)) for x, c in (a, b)]
    far = np.linalg.norm(pa[:, None] - pb[None], axis=2)
    score = np.where((far <= radius) & (ca[:, None] >= conf) & (cb[None] >= conf), ca[:, None] + cb[None], 0)
    if not score.size or not score.max():
        return None
    i, j = np.unravel_index(score.argmax(), score.shape)
    return (pa[i] + pb[j]) / 2


def ball_recall(balls, spots, radius):
    """balls: {frame: (centres, conf)}, spots: {frame: centre}."""
    if not spots:
        return None
    best = []
    for f, xy in spots.items():
        p, c = balls.get(f, (np.zeros((0, 2)), np.zeros(0)))
        near = c[np.linalg.norm(p - np.asarray(xy, float), axis=1) <= radius]
        best.append(near.max() if len(near) else 0.0)
    best = np.array(best)
    return {"n": len(best), "recall": round(float((best > 0).mean()), 4),
            "recall_conf25": round(float((best >= 0.25).mean()), 4)}


def by_height(pairs):
    out = {}
    for a, z, n in HEIGHTS:
        m = [q for h, q in pairs if a <= h < z]
        if m:
            out[n] = {"rate": round(float(np.mean(m)), 4), "n": len(m)}
    return out


def score_model(det, mid, conf, truth=None, panel=None):
    """det: person boxes on the pitch. truth / panel: {frame: (boxes, ignore)}."""
    by = {f: (g[XY].to_numpy(float), g["conf"].to_numpy(float)) for f, g in det.groupby("frame")}
    none = (np.zeros((0, 4)), np.zeros(0))
    at = lambda f: (lambda q: q[0][q[1] >= conf])(by.get(f, none))  # noqa: E731
    fl = [p for f in mid for p in flicker(at(f - 1), at(f), at(f + 1))]
    dup = [int((np.triu(box_iou(at(f), at(f)), 1) > 0.6).sum()) for f in mid]
    out = {"people_per_frame": round(float(np.mean([len(at(f)) for f in mid])), 2),
           "duplicates_per_frame": round(float(np.mean(dup)), 3),
           "flicker_miss": round(float(np.mean([m for _, m in fl])), 4) if fl else None,
           "flicker_n": len(fl), "flicker_by_height": by_height(fl)}
    for name, ref in (("labels", truth), ("panel", panel)):
        if ref:
            fr = [(g, ig, *by.get(f, none)) for f, (g, ig) in ref.items()]
            s = detection_scores(fr, 0.5, conf)
            b = recall_at_precision(fr)
            s["recall_at_p95"], s["conf_at_p95"] = b if b else (None, None)
            out[name] = s
    return out


# --------------------------------------------------------------------------
def run(match_id, specs, out, config_dir, tmp_dir, weights_dir, device, conf=0.05):
    import torch
    from ultralytics import YOLO
    gt, meta = load_truth(match_id, config_dir), load_meta(match_id, tmp_dir)
    if not gt:
        raise SystemExit("no ground-truth clips: run tools/ground_truth.py sample first")
    _, want = triples(gt)
    out = Path(out) / match_id
    out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in map(parse_spec, specs) if not (out / f"{s[2]}.json").exists()]
    if not todo:
        return print("nothing to run")
    cap, images, pos = cv2.VideoCapture(str(meta["video"])), {}, None
    for f in want:
        if pos != f:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        pos = f + 1
        if ok:
            images[f] = im
    cap.release()
    print(f"[{match_id}] {len(images)}/{len(want)} frames, {len(todo)} models")
    for weights, size, name, nms in todo:
        w = Path(weights_dir) / weights if weights_dir and (Path(weights_dir) / weights).exists() else weights
        model = YOLO(str(w))
        person, ball = class_ids(model.names)
        detr = "RTDETR" in type(model.model).__name__ or "rtdetr" in name
        hw = (size, size) if detr else model_input_size(meta["width"], meta["height"], size)  # RT-DETR is square
        # as detect_frames.py: the NMS-free head where the model has one, else NMS at 0.7
        e2e = not nms and not detr and nms_free_head(model)
        kw = {"nms": False} if e2e else {"iou": 0.7}
        cuda = str(device) != "cpu"
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        rows, ms = [], []
        for n, (f, im) in enumerate(images.items()):
            t0 = time.perf_counter()
            b = model.predict(im, imgsz=hw, classes=[person, ball], conf=conf, verbose=False, device=device,
                              **kw)[0].boxes
            xy, cf, cl = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
            if n >= 5:  # the first calls warm up
                ms.append((time.perf_counter() - t0) * 1000)
            rows += [(f, "player" if k == person else "ball", *map(float, q), float(q[0] + q[2]) / 2, float(q[3]),
                      float(c)) for q, c, k in zip(xy, cf, cl)]
        pd.DataFrame(rows, columns=COLS).to_parquet(out / f"{name}.parquet", index=False)
        info = {"weights": str(w), "input_hw": list(hw), "overlap": "nms_free" if e2e else "none" if detr else "nms0.7",
                "frames": len(images), "ms_per_frame": round(float(np.median(ms)), 1),
                "vram_mb": round(torch.cuda.max_memory_reserved() / 2**20) if cuda else None}
        (out / f"{name}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(f"  {name}: {info['ms_per_frame']} ms/frame, {info['vram_mb']} MB, {len(rows)} boxes", flush=True)
        del model


def score(match_id, out, config_dir, panel=PANEL, conf=0.15):
    gt, calib = load_truth(match_id, config_dir), load_calibration(match_id, config_dir)
    mid, near = triples(gt)
    d = Path(out) / match_id
    dets, info, balls = {}, {}, {}
    for p in sorted(d.glob("*.parquet")):
        q = pd.read_parquet(p)
        balls[p.stem] = {f: ((g[["x1", "y1"]].to_numpy(float) + g[["x2", "y2"]].to_numpy(float)) / 2,
                             g["conf"].to_numpy(float)) for f, g in q[q["class"] == "ball"].groupby("frame")}
        q = q[q["class"] == "player"]
        dets[p.stem], info[p.stem] = q[on_pitch(q, calib)], json.loads(p.with_suffix(".json").read_text())
    truth = {}
    for f in mid:
        r = gt["frames"][str(f)]
        if r["done"]:
            truth[f] = ([b["box"] for b in r["boxes"] if b["cls"] in ("player", "official")],
                        [b["box"] for b in r["boxes"] if b["cls"] == "other"])
    names = [parse_spec(s)[2] for s in panel]
    ref = {}
    if len(names) == 2 and all(n in dets for n in names):
        for f in mid:
            two = [dets[n][dets[n]["frame"] == f] for n in names]
            ref[f] = panel_truth(*[(t[XY].to_numpy(float), t["conf"].to_numpy(float)) for t in two])
    radius, none = 0.01 * gt.get("width", 1280), (np.zeros((0, 2)), np.zeros(0))
    spots = {f: gt["frames"][str(f)]["ball"]["xy"] for f in truth
             if (gt["frames"][str(f)]["ball"] or {}).get("state") == "visible"}
    if not truth and ref:
        spots = {f: panel_ball(*[balls[n].get(f, none) for n in names], radius) for f in near}
        spots = {f: xy for f, xy in spots.items() if xy is not None}
    res = {n: {**info[n], "in_panel": n in names, **score_model(q, mid, conf, truth, ref),
               "ball": ball_recall(balls[n], spots, radius)} for n, q in dets.items()}
    return {"match_id": match_id, "conf": conf, "panel": names if ref else None, "labelled_frames": len(truth),
            "models": res}


def table(res):
    pc = lambda v: "-" if v is None else f"{100 * v:.1f}"  # noqa: E731
    kind = "labels" if res["labelled_frames"] else "panel"
    lines = [f"{res['match_id']}: against {kind}" + ("" if kind == "labels" else " (agreement, not accuracy)")
             + f", conf {res['conf']}",
             "| model | AP50 | P | R | R at P95 | R <30 | R 30-50 | R 50-80 | R >=80 | flicker | dup/frame | ball | ball .25 | ms | MB |",
             "|---|" + "---|" * 14]
    for n, m in sorted(res["models"].items(), key=lambda q: q[1]["ms_per_frame"]):
        s = m.get(kind) or {}
        h = s.get("recall_by_height", {})
        lines.append("| " + " | ".join(
            [n + (" (panel)" if m["in_panel"] and kind == "panel" else "")]
            + [pc(s.get(k)) for k in ("ap50", "precision", "recall", "recall_at_p95")]
            + [pc(h.get(b, {}).get("recall")) for *_, b in HEIGHTS]
            + [pc(m["flicker_miss"]), f"{m['duplicates_per_frame']:.2f}"]
            + [pc((m["ball"] or {}).get(k)) for k in ("recall", "recall_conf25")]
            + [str(m["ms_per_frame"]), str(m["vram_mb"])])
            + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "score"])
    ap.add_argument("--match-id", required=True)
    ap.add_argument("--out", required=True, help="scratch folder for the cached detections")
    ap.add_argument("--models", nargs="+", default=["yolo26n.pt@1280"], help="weights@imgsz ...")
    ap.add_argument("--weights-dir", default=None, help="look for the weights here first")
    ap.add_argument("--device", default="0")
    ap.add_argument("--panel", nargs=2, default=list(PANEL))
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--tmp-dir", default=".tmp")
    ap.add_argument("--config-dir", default="config")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a.match_id, a.models, a.out, a.config_dir, a.tmp_dir, a.weights_dir, a.device)
    res = score(a.match_id, a.out, a.config_dir, a.panel, a.conf)
    (Path(a.out) / a.match_id / "scores.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(table(res))


if __name__ == "__main__":
    main()
