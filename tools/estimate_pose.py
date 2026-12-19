"""Top-down pose estimation on the tracked player boxes -> poses.parquet.

Optional, EXPERIMENTAL Stopframe stage (issues #76 proof of concept, #79 stage;
epic #73). Runs from the broadcast pipeline ("Estimate poses") or by hand.

Why top-down on the existing boxes: the players are already detected and
carry persistent identities (tracks.parquet), so each skeleton belongs to a
track_id with no second person detector and no identity reassignment. Boxes
come from `_common.load_tracks()`, so the Tracking tab's manual fixes apply.

Per sampled frame, every player box (identified players by default; --all-tracks
adds unidentified ones) is cropped from the ORIGINAL-resolution frame with
--pad context and run through a pluggable backend:

  rtmpose-s / rtmpose-m   RTMPose (body7, 256x192) ONNX via onnxruntime, the
                          checkpoints rtmlib ships (Apache-2.0). Batched; CUDA
                          if onnxruntime-gpu sees a GPU, else CPU.
  yolo26n-pose            Ultralytics pose model run on the crops; the person
                          whose box best overlaps the crop's centre box is kept.

Boxes are skipped when probably two merged players or a lying player
(height/width < --min-aspect, default 1.6) or shorter than --min-height (30 px);
the counts go in poses_meta.json.

Output <out>/poses.parquet (default <tmp>/<id>/), one row per keypoint, COCO-17
joint order:
    frame, t_s, track_id, joint_id, x, y, raw_x, raw_y, confidence,
    is_interpolated, status, box_h, backend
x, y are full-frame pixels. raw_x/raw_y are the model's untouched output (NaN
for interpolated rows); x/y are smoothed (centred median over neighbouring
sampled frames, observed points only) for status "observed". `confidence` is
the raw model score: RTMPose SimCC maxima are NOT calibrated probabilities (they
can exceed 1). `status`:
  observed   confidence >= --kpt-thr
  missing    below it (x/y = raw, kept for inspection)
  estimated  filled by linear interpolation between two observed points of the
             same joint at most --max-gap-samples sampled frames apart
             (is_interpolated=True, confidence NaN). Never extrapolated.
Smoothing and gap filling are a post-pass over the merged raw rows
(smooth_and_interpolate), so chunks hold raw predictions only.

Resumable: raw rows go to <out>/pose_chunks/chunk_<first frame>.parquet (write,
then rename); a re-run skips finished chunks, unless the inputs (tracks incl.
hand fixes, window, sampling, filters) changed, which clears them. The final
merge writes <out>/poses.parquet and <out>/poses_meta.json (backend, device,
timings, skip counts, and the track edits file's mtime/sha1 plus the tracks
fingerprint, so a later run or the app can tell the poses are stale after a new
hand fix). Prints PROGRESS lines for the app.

--sheet writes <out>/contact_sheet.jpg: crops with skeletons drawn, bucketed
by box height (<30, 30-50, 50-80, >=80 px) so you can judge where the
skeletons mean something and where they are just plausible-looking.

Dependencies (optional, not in requirements.txt): onnxruntime-gpu + rtmlib
for the RTMPose backends (see requirements-pose.txt); the tool exits with a
message naming that file when they can't be imported. The GPU build must target
CUDA 12: CUDA 13 wheels dropped Pascal (GTX 1060). If they live outside the
production venv, set POSE_PYTHONPATH (colon-separated, in the environment or in
.env); it is prepended to sys.path before they are imported, e.g.
POSE_PYTHONPATH=/srv/football-data/pylibs/ort-cu12:/srv/football-data/pylibs/pose

Usage:
    python tools/estimate_pose.py --match-id <id>
    python tools/estimate_pose.py --match-id <id> --tmp-dir <scratch> --out-dir <scratch>/pose \
        --start-frame 30000 --end-frame 30750 --backend rtmpose-m --every 5 --sheet
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import hardware
import track_edits as te
from _common import Progress, load_meta, load_tracks, match_dir

COCO_JOINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear",
               "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
               "left_wrist", "right_wrist", "left_hip", "right_hip",
               "left_knee", "right_knee", "left_ankle", "right_ankle")
SKELETON = ((15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12),
            (5, 6), (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2),
            (1, 3), (2, 4), (3, 5), (4, 6))
RTMPOSE_URLS = {
    "rtmpose-s": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                 "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
    "rtmpose-m": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                 "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
}
BACKENDS = ("rtmpose-s", "rtmpose-m", "yolo26n-pose")
HEIGHT_BUCKETS = ((0, 30), (30, 50), (50, 80), (80, 10_000))
RAW_COLUMNS = ["frame", "t_s", "track_id", "joint_id", "x", "y", "confidence",
               "is_interpolated", "status", "box_h", "backend"]
OUT_COLUMNS = ["frame", "t_s", "track_id", "joint_id", "x", "y", "raw_x", "raw_y", "confidence",
               "is_interpolated", "status", "box_h", "backend"]
MIN_ASPECT = 1.6


# ---------------------------------------------------------------- geometry

def crop_box(box, pad, frame_w, frame_h):
    """Square-ish crop around an xyxy box: --pad of the box size added on each
    side, clipped to the frame. Returns integer (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    px, py = pad * max(w, 1.0), pad * max(h, 1.0)
    cx1 = int(max(0, np.floor(x1 - px)))
    cy1 = int(max(0, np.floor(y1 - py)))
    cx2 = int(min(frame_w, np.ceil(x2 + px)))
    cy2 = int(min(frame_h, np.ceil(y2 + py)))
    return cx1, cy1, max(cx2, cx1 + 1), max(cy2, cy1 + 1)


def keypoint_status(conf, thr):
    return np.where(np.asarray(conf) >= thr, "observed", "missing")


def height_bucket(h):
    for lo, hi in HEIGHT_BUCKETS:
        if lo <= h < hi:
            return f"{lo}-{hi}" if hi < 10_000 else f">={lo}"
    return "?"


# ---------------------------------------------------------------- optional deps

def setup_pose_path():
    """Prepend POSE_PYTHONPATH (environment, else .env) to sys.path, so
    onnxruntime/rtmlib can live outside the production venv."""
    raw = os.environ.get("POSE_PYTHONPATH")
    if raw is None:
        try:
            from dotenv import dotenv_values
            raw = dotenv_values(Path(__file__).resolve().parent.parent / ".env").get("POSE_PYTHONPATH")
        except Exception:
            raw = None
    for p in reversed([q for q in (raw or "").split(":") if q]):
        if p not in sys.path:
            sys.path.insert(0, p)


def require_rtmpose():
    setup_pose_path()
    try:
        import onnxruntime  # noqa: F401
        import rtmlib  # noqa: F401
    except ImportError as e:
        raise SystemExit(f"Pose estimation needs onnxruntime and rtmlib ({e}). Install requirements-pose.txt, "
                         "or point POSE_PYTHONPATH (env or .env) at a directory that has them.")


# ---------------------------------------------------------------- backends

class RTMPoseBackend:
    """RTMPose ONNX (SimCC head) with batched inference. Uses rtmlib's
    pre/post-processing so results match rtmlib's own RTMPose class."""

    input_size = (192, 256)  # (w, h)
    mean = np.array((123.675, 116.28, 103.53), dtype=np.float32)
    std = np.array((58.395, 57.12, 57.375), dtype=np.float32)

    def __init__(self, name, weights=None, device="auto"):
        import onnxruntime as ort
        from rtmlib.tools.file import download_checkpoint
        avail = ort.get_available_providers()
        if device != "cpu" and "CUDAExecutionProvider" in avail:
            _load_cuda_libs()
        path = weights or download_checkpoint(RTMPOSE_URLS[name])
        if device == "cpu" or "CUDAExecutionProvider" not in avail:
            providers = ["CPUExecutionProvider"]
        else:
            hardware.ensure_free_vram()  # owner's rule: no GPU work under ~700 MB free
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.cpu_session = None
        self.state = {}  # adaptive batch: reduced batch / CPU switch persist across frames
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.device = "cuda" if self.session.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.dynamic_batch = not isinstance(inp.shape[0], int) or inp.shape[0] != 1
        self.name, self.weights = name, str(path)
        # Warm-up (CUDA context, cuDNN autotune) so timings measure steady state.
        dummy = np.zeros((1, 3, self.input_size[1], self.input_size[0]), np.float32)
        self.session.run(None, {self.input_name: dummy})

    def _prep(self, image, box):
        from rtmlib.tools.pose_estimation.pre_processings import bbox_xyxy2cs, top_down_affine
        center, scale = bbox_xyxy2cs(np.asarray(box, dtype=np.float32), padding=1.25)
        img, scale = top_down_affine(self.input_size, scale, center, image)
        img = (img.astype(np.float32) - self.mean) / self.std
        return img.transpose(2, 0, 1), center, scale

    def __call__(self, image, boxes, batch=16):
        """boxes: (N, 4) xyxy in `image` pixels. Returns (N, 17, 2), (N, 17)."""
        from rtmlib.tools.pose_estimation.post_processings import get_simcc_maximum
        n = len(boxes)
        kpts = np.zeros((n, 17, 2), np.float32)
        scores = np.zeros((n, 17), np.float32)

        def infer(session, idx):
            preps = [self._prep(image, boxes[i]) for i in idx]
            x = np.stack([p[0] for p in preps]).astype(np.float32)
            simcc_x, simcc_y = session.run(None, {self.input_name: x})
            locs, sc = get_simcc_maximum(simcc_x, simcc_y)
            out = []
            for j, (_, center, scale) in enumerate(preps):
                k = locs[j] / 2.0 / np.array(self.input_size) * scale + center - scale / 2
                out.append((k, sc[j]))
            return out

        def cpu_infer(idx):
            if self.cpu_session is None:
                import onnxruntime as ort
                self.cpu_session = ort.InferenceSession(self.weights, providers=["CPUExecutionProvider"])
                self.device = "cpu"
            return infer(self.cpu_session, idx)

        res = hardware.adaptive_batch(lambda idx: infer(self.session, idx), range(n),
                                      batch if self.dynamic_batch else 1,
                                      cpu_fn=cpu_infer if self.device == "cuda" else None,
                                      state=self.state)
        for i, (k, sc) in enumerate(res):
            kpts[i], scores[i] = k, sc
        return kpts, scores


class YoloPoseBackend:
    """Ultralytics pose model on crops. Bottom-up inside each crop, so the
    person matching the tracked box is chosen by IoU with it."""

    def __init__(self, name, weights=None, device="auto", imgsz=256):
        from ultralytics import YOLO
        self.model = YOLO(weights or "yolo26n-pose.pt")
        self.device = "cpu" if device == "cpu" else (0 if _torch_cuda() else "cpu")
        self.imgsz, self.name, self.weights = imgsz, name, str(weights or "yolo26n-pose.pt")
        self.dynamic_batch = True

    def __call__(self, image, boxes, batch=16, pad=0.25):
        n = len(boxes)
        kpts = np.zeros((n, 17, 2), np.float32)
        scores = np.zeros((n, 17), np.float32)
        h, w = image.shape[:2]
        crops, origins, targets = [], [], []
        for b in boxes:
            cx1, cy1, cx2, cy2 = crop_box(b, pad, w, h)
            crops.append(image[cy1:cy2, cx1:cx2])
            origins.append((cx1, cy1))
            targets.append(np.asarray(b, float) - [cx1, cy1, cx1, cy1])
        for s in range(0, n, batch):
            res = self.model.predict(crops[s:s + batch], imgsz=self.imgsz, conf=0.05,
                                     device=self.device, verbose=False)
            for j, r in enumerate(res):
                i = s + j
                if r.keypoints is None or len(r.boxes) == 0:
                    continue
                ious = _iou(r.boxes.xyxy.cpu().numpy(), targets[i])
                best = int(np.argmax(ious))
                kp = r.keypoints.data[best].cpu().numpy()  # (17, 3)
                kpts[i] = kp[:, :2] + origins[i]
                scores[i] = kp[:, 2]
        return kpts, scores


def _load_cuda_libs():
    """onnxruntime-gpu dlopens libcudart/cublas/cudnn by soname. Torch's
    nvidia-* wheels ship them, but outside the loader path, so load them first:
    importing torch does it. Without torch, try onnxruntime's own preloader."""
    try:
        import torch  # noqa: F401  (loads CUDA 12 runtime, cuBLAS, cuDNN into the process)
        return
    except Exception:
        pass
    try:
        import onnxruntime as ort
        ort.preload_dlls()
    except Exception:
        pass


def _iou(boxes, b):
    x1 = np.maximum(boxes[:, 0], b[0]); y1 = np.maximum(boxes[:, 1], b[1])
    x2 = np.minimum(boxes[:, 2], b[2]); y2 = np.minimum(boxes[:, 3], b[3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def _torch_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def make_backend(name, weights=None, device="auto", imgsz=256):
    if name.startswith("rtmpose"):
        require_rtmpose()
        return RTMPoseBackend(name, weights, device)
    if name == "yolo26n-pose":
        return YoloPoseBackend(name, weights, device, imgsz)
    raise SystemExit(f"unknown backend {name!r}; choose from {', '.join(BACKENDS)}")


# ---------------------------------------------------------------- GPU memory

class GpuPeak:
    """Peak GPU memory of this process: torch's allocator when torch drives the
    GPU, else nvidia-smi sampled after each batch (onnxruntime)."""

    def __init__(self):
        self.peak_mb = None

    def sample(self):
        mb = None
        try:
            import os
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            for line in out.splitlines():
                pid, used = (p.strip() for p in line.split(","))
                if int(pid) == os.getpid():
                    mb = float(used)
        except Exception:
            return
        if mb is not None:
            self.peak_mb = max(self.peak_mb or 0.0, mb)


# ---------------------------------------------------------------- smoothing + gap filling

def _shifted_median(a, half):
    """Centred nan-median over +-half neighbours (axis 0) of a (G, J) array."""
    if half <= 0:
        return a.copy()
    g = len(a)
    stack = np.full((2 * half + 1,) + a.shape, np.nan)
    for k, d in enumerate(range(-half, half + 1)):
        if d >= 0:
            stack[k, :g - d] = a[d:]
        else:
            stack[k, -d:] = a[:g + d]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(stack, axis=0)


def smooth_series(vals, observed, half=1):
    """Smooth a (G, J) series of one track over consecutive sampled frames: each
    observed point becomes the median of the observed points within +-half
    samples. Unobserved points are untouched (and never used)."""
    v = np.where(observed, vals, np.nan)
    sm = _shifted_median(v, half)
    return np.where(observed, sm, vals)


def fill_gaps(vals, observed, max_gap):
    """Linear interpolation, per joint, of runs of 1..max_gap unobserved samples
    that sit between two observed ones. Returns (filled values, filled mask).
    Leading/trailing runs are not extrapolated."""
    out = vals.copy()
    filled = np.zeros(observed.shape, bool)
    for j in range(observed.shape[1]):
        idx = np.flatnonzero(observed[:, j])
        for a, b in zip(idx[:-1], idx[1:]):
            n = b - a - 1
            if 1 <= n <= max_gap:
                t = (np.arange(a + 1, b) - a) / (b - a)
                out[a + 1:b, j] = vals[a, j] * (1 - t) + vals[b, j] * t
                filled[a + 1:b, j] = True
    return out, filled


def smooth_and_interpolate(raw, grid, fps=25.0, smooth_half=1, max_gap=2):
    """Post-pass over the merged raw rows (RAW_COLUMNS) -> OUT_COLUMNS.

    `grid` is the sorted array of every sampled frame (so a track with no box in
    a sampled frame leaves a gap in that grid, which may be filled). Per track
    and joint, in frame order: x, y of observed rows become a centred median over
    neighbouring sampled frames (observed points only); raw_x/raw_y keep the model
    output. Gaps of up to max_gap samples between observed points are linearly
    interpolated (status "estimated", is_interpolated, NaN confidence)."""
    grid = np.asarray(grid, np.int64)
    if raw.empty or len(grid) == 0:
        return raw.assign(raw_x=raw["x"], raw_y=raw["y"]).reindex(columns=OUT_COLUMNS)
    backend = raw["backend"].iloc[0]
    G = len(grid)
    parts = []
    for tid, g in raw.groupby("track_id", sort=True):
        gi = np.searchsorted(grid, g["frame"].to_numpy())
        ji = g["joint_id"].to_numpy().astype(int)
        X = np.full((G, 17), np.nan); Y = X.copy(); C = X.copy(); BH = np.full(G, np.nan)
        X[gi, ji] = g["x"]; Y[gi, ji] = g["y"]; C[gi, ji] = g["confidence"]
        BH[gi] = g["box_h"]
        present = ~np.isnan(X)
        obs = np.zeros((G, 17), bool)
        obs[gi, ji] = (g["status"] == "observed").to_numpy()
        sx = smooth_series(X, obs, smooth_half)
        sy = smooth_series(Y, obs, smooth_half)
        fx, filled = fill_gaps(sx, obs, max_gap)
        fy, _ = fill_gaps(sy, obs, max_gap)
        have = np.flatnonzero(~np.isnan(BH))
        bh = np.interp(np.arange(G), have, BH[have]) if len(have) else BH
        keep = present | filled
        gg, jj = np.nonzero(keep)
        est = filled[gg, jj]
        isobs = obs[gg, jj]
        x = np.where(est, fx[gg, jj], np.where(isobs, sx[gg, jj], X[gg, jj]))
        y = np.where(est, fy[gg, jj], np.where(isobs, sy[gg, jj], Y[gg, jj]))
        parts.append(pd.DataFrame({
            "frame": grid[gg], "track_id": np.int64(tid), "joint_id": jj.astype(np.int8),
            "x": x.astype(np.float32), "y": y.astype(np.float32),
            "raw_x": np.where(est, np.nan, X[gg, jj]).astype(np.float32),
            "raw_y": np.where(est, np.nan, Y[gg, jj]).astype(np.float32),
            "confidence": np.where(est, np.nan, C[gg, jj]).astype(np.float32),
            "is_interpolated": est,
            "status": np.where(est, "estimated", np.where(isobs, "observed", "missing")),
            "box_h": bh[gg].astype(np.float32), "backend": backend}))
    out = pd.concat(parts, ignore_index=True)
    tf = raw.drop_duplicates("frame").sort_values("frame")
    out["t_s"] = (np.interp(out["frame"], tf["frame"], tf["t_s"]) if len(tf) > 1
                  else out["frame"] / fps)
    out = out.sort_values(["frame", "track_id", "joint_id"], kind="stable").reset_index(drop=True)
    return out[OUT_COLUMNS]


# ---------------------------------------------------------------- main loop

def select_boxes(tracks, start, end, every, all_tracks, min_h, ignored=(), min_aspect=0.0):
    rows = tracks[(tracks["class"] == "player") & (tracks["frame"] >= start)
                  & (tracks["frame"] <= end)]
    rows = rows[((rows["frame"] - start) % every) == 0]
    if not all_tracks:
        rows = rows[rows["track_id"] < 10000]
    if ignored:
        rows = rows[~rows["track_id"].isin(list(ignored))]
    rows = rows[(rows["y2"] - rows["y1"]) >= min_h]
    if min_aspect:
        h, w = rows["y2"] - rows["y1"], (rows["x2"] - rows["x1"]).clip(lower=1e-6)
        rows = rows[(h / w) >= min_aspect]
    return rows.dropna(subset=["x1", "y1", "x2", "y2"]).sort_values(["frame", "track_id"])


def rows_for(frame, t_s, track_ids, box_h, kpts, scores, thr, backend):
    n = len(track_ids)
    joint = np.tile(np.arange(17), n)
    conf = scores.reshape(-1)
    return pd.DataFrame({
        "frame": np.full(n * 17, frame, np.int64),
        "t_s": np.full(n * 17, t_s, np.float64),
        "track_id": np.repeat(np.asarray(track_ids, np.int64), 17),
        "joint_id": joint.astype(np.int8),
        "x": kpts[:, :, 0].reshape(-1).astype(np.float32),
        "y": kpts[:, :, 1].reshape(-1).astype(np.float32),
        "confidence": conf.astype(np.float32),
        "is_interpolated": np.zeros(n * 17, bool),
        "status": keypoint_status(conf, thr),
        "box_h": np.repeat(np.asarray(box_h, np.float32), 17),
        "backend": backend,
    }, columns=RAW_COLUMNS)


def iter_frames(video, frames):
    """Yield (frame_no, image) for the sorted frame numbers, reading
    sequentially and seeking only across big jumps."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"can't open video {video}")
    pos = None
    try:
        for f in frames:
            if pos is None or f < pos or f - pos > 50:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                pos = f
            while pos < f:
                cap.grab()
                pos += 1
            ok, img = cap.read()
            pos += 1
            if not ok:
                break
            yield f, img
    finally:
        cap.release()


def _opt(args, name, default):
    v = getattr(args, name, None)
    return default if v is None else v


def _sha1(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest() if Path(path).exists() else None


def run(args, backend=None, frame_source=None):
    mdir = match_dir(args.match_id, Path(args.tmp_dir))
    meta = load_meta(args.match_id, Path(args.tmp_dir))
    fps = float(meta.get("fps") or 25.0)
    out = Path(args.out_dir) if args.out_dir else mdir
    chunks = out / "pose_chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    min_aspect = float(_opt(args, "min_aspect", MIN_ASPECT))
    max_gap = int(_opt(args, "max_gap_samples", 2))
    smooth_half = int(_opt(args, "smooth_half", 1))

    tracks = load_tracks(args.match_id, Path(args.tmp_dir), Path(args.config_dir),
                         columns=["frame", "t_s", "track_id", "class", "x1", "y1", "x2", "y2"])
    edits = te.edits_path(args.match_id, Path(args.config_dir))
    edits_info = {"edits_file": str(edits), "edits_mtime": edits.stat().st_mtime if edits.exists() else None,
                  "edits_sha1": _sha1(edits), "tracks_fingerprint": te.fingerprint(tracks)}
    pm_path = mdir / "player_map.json"
    ignored = json.loads(pm_path.read_text()).get("ignored_tracks", []) if pm_path.exists() else []
    start = args.start_frame if args.start_frame is not None else int(tracks["frame"].min())
    end = args.end_frame if args.end_frame is not None else int(tracks["frame"].max())
    base = select_boxes(tracks, start, end, args.every, args.all_tracks, 0.0, ignored)
    tall = select_boxes(tracks, start, end, args.every, args.all_tracks, args.min_height, ignored)
    rows = select_boxes(tracks, start, end, args.every, args.all_tracks, args.min_height, ignored,
                        min_aspect)
    skipped = {"too_short": int(len(base) - len(tall)), "bad_aspect": int(len(tall) - len(rows))}
    del tracks
    grid = np.sort(base["frame"].unique())
    frames = rows["frame"].unique()
    if args.limit:
        frames = frames[:args.limit]
        rows = rows[rows["frame"].isin(frames)]
        grid = grid[grid <= (frames.max() if len(frames) else -1)]
    if len(frames) == 0:
        raise SystemExit("no player boxes in that window")

    # chunks hold raw predictions for specific boxes: drop them if the inputs changed
    key = {"backend": args.backend, "every": args.every, "window": [int(start), int(end)],
           "limit": args.limit, "min_height": args.min_height, "min_aspect": min_aspect,
           "all_tracks": bool(args.all_tracks), "chunk_frames": args.chunk_frames,
           "kpt_thr": args.kpt_thr, "weights": args.weights, "fingerprint": edits_info["tracks_fingerprint"],
           "edits_sha1": edits_info["edits_sha1"]}
    keyfile = chunks / "inputs.json"
    if keyfile.exists() and json.loads(keyfile.read_text()) != key:
        for old in chunks.glob("chunk_*"):
            old.unlink()
    keyfile.write_text(json.dumps(key))

    if backend is None:
        backend = make_backend(args.backend, args.weights, args.device, args.imgsz)
    gpu = GpuPeak()
    by_frame = {f: g for f, g in rows.groupby("frame")}
    chunk_starts = frames[::args.chunk_frames]
    prog = Progress(len(frames), f"pose {args.backend}")
    n_crops, infer_s, done = 0, 0.0, 0
    for ci, c0 in enumerate(chunk_starts):
        c_frames = frames[ci * args.chunk_frames:(ci + 1) * args.chunk_frames]
        target = chunks / f"chunk_{int(c0):07d}.parquet"
        if target.exists():
            done += len(c_frames)
            prog.update(done)
            continue
        parts = []
        source = frame_source(c_frames) if frame_source else iter_frames(meta["video"], c_frames)
        for f, img in source:
            g = by_frame[f]
            boxes = g[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
            t0 = time.perf_counter()
            kpts, scores = backend(img, boxes, batch=args.batch)
            infer_s += time.perf_counter() - t0
            n_crops += len(boxes)
            parts.append(rows_for(f, float(g["t_s"].iloc[0]) if "t_s" in g else f / fps,
                                  g["track_id"].to_numpy(), (boxes[:, 3] - boxes[:, 1]),
                                  kpts, scores, args.kpt_thr, args.backend))
            done += 1
            prog.update(done)
            if done % 25 == 0:
                gpu.sample()
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=RAW_COLUMNS)
        tmp = target.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.rename(target)
    prog.done()
    gpu.sample()

    raw = pd.concat([pd.read_parquet(p) for p in sorted(chunks.glob("chunk_*.parquet"))],
                    ignore_index=True)
    merged = smooth_and_interpolate(raw, grid, fps, smooth_half, max_gap)
    merged.to_parquet(out / "poses.parquet", index=False)
    meta_out = {
        "match_id": args.match_id, "backend": args.backend,
        "weights": getattr(backend, "weights", None), "device": getattr(backend, "device", None),
        "window": [int(start), int(end)], "every": args.every, "frames": int(len(frames)),
        "crops_this_run": int(n_crops), "kpt_thr": args.kpt_thr, "pad": args.pad,
        "batch": args.batch, "dynamic_batch": bool(getattr(backend, "dynamic_batch", False)),
        "ms_per_crop": round(1000 * infer_s / n_crops, 3) if n_crops else None,
        "crops_per_s": round(n_crops / infer_s, 1) if infer_s else None,
        "peak_gpu_mb": gpu.peak_mb, "all_tracks": bool(args.all_tracks),
        "min_height": args.min_height, "min_aspect": min_aspect, "skipped_boxes": skipped,
        "smooth_half": smooth_half, "max_gap_samples": max_gap,
        "n_estimated": int(merged["is_interpolated"].sum()),
        "created": time.time(), **edits_info,
        "summary": summarise(raw, args.kpt_thr),
    }
    (out / "poses_meta.json").write_text(json.dumps(meta_out, indent=2))
    if args.sheet:
        contact_sheet(raw, meta["video"], out / "contact_sheet.jpg", args.kpt_thr,
                      frame_source=frame_source)
    print(json.dumps({k: meta_out[k] for k in ("backend", "device", "frames", "ms_per_crop",
                                                "crops_per_s", "peak_gpu_mb", "skipped_boxes")}))
    return out


def summarise(poses, thr):
    """Observed-keypoint share and mean confidence per box-height bucket."""
    if poses.empty:
        return {}
    p = poses.assign(bucket=poses["box_h"].map(height_bucket))
    out = {}
    for b, g in p.groupby("bucket"):
        per_det = g.groupby(["frame", "track_id"])
        out[b] = {
            "detections": int(per_det.ngroups),
            "observed_share": round(float((g["confidence"] >= thr).mean()), 3),
            "mean_conf": round(float(g["confidence"].mean()), 3),
            "ankles_observed_share": round(float((g[g["joint_id"].isin([15, 16])]["confidence"]
                                                  >= thr).mean()), 3),
        }
    return out


# ---------------------------------------------------------------- contact sheet

def contact_sheet(poses, video, path, thr, per_bucket=8, cell=160, frame_source=None, seed=0):
    rng = np.random.default_rng(seed)
    dets = (poses.groupby(["frame", "track_id"])
            .agg(box_h=("box_h", "first")).reset_index())
    dets["bucket"] = dets["box_h"].map(height_bucket)
    picks = []
    for lo, hi in HEIGHT_BUCKETS:
        b = height_bucket(lo)
        g = dets[dets["bucket"] == b]
        if len(g):
            picks.append(g.iloc[rng.choice(len(g), min(per_bucket, len(g)), replace=False)])
    if not picks:
        return None
    picks = pd.concat(picks).sort_values("frame")
    frames = sorted(picks["frame"].unique())
    images = dict((frame_source or (lambda fs: iter_frames(video, fs)))(frames))
    rows_img = []
    for lo, hi in HEIGHT_BUCKETS:
        b = height_bucket(lo)
        sel = picks[picks["bucket"] == b]
        cells = []
        for _, d in sel.iterrows():
            img = images.get(d["frame"])
            if img is None:
                continue
            kp = poses[(poses["frame"] == d["frame"]) & (poses["track_id"] == d["track_id"])]
            kp = kp.sort_values("joint_id")
            xy, conf = kp[["x", "y"]].to_numpy(), kp["confidence"].to_numpy()
            cells.append(_draw_cell(img, xy, conf, thr, cell, f"{b}px t{int(d['track_id'])}"))
        if cells:
            cells += [np.zeros((cell, cell, 3), np.uint8)] * (per_bucket - len(cells))
            rows_img.append(np.hstack(cells))
    if not rows_img:
        return None
    sheet = np.vstack(rows_img)
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path


def _draw_cell(img, xy, conf, thr, cell, label):
    h, w = img.shape[:2]
    if not np.any(conf > 0):  # backend found no person in the crop
        out = np.full((cell, cell, 3), 40, np.uint8)
        cv2.putText(out, "no pose", (cell // 4, cell // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 255), 1)
        cv2.putText(out, label, (2, cell - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        return out
    valid = xy[conf >= thr] if (conf >= thr).any() else xy
    cx, cy = valid.mean(axis=0)
    span = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 20) * 1.6
    x1, y1 = int(max(0, cx - span / 2)), int(max(0, cy - span / 2))
    x2, y2 = int(min(w, cx + span / 2)), int(min(h, cy + span / 2))
    crop = img[y1:y2, x1:x2].copy()
    if crop.size == 0:
        return np.zeros((cell, cell, 3), np.uint8)
    s = cell / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))),
                      interpolation=cv2.INTER_CUBIC)
    pts = (xy - [x1, y1]) * s
    for a, b in SKELETON:
        if conf[a] >= thr and conf[b] >= thr:
            cv2.line(crop, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]),
                     (0, 255, 255), 1, cv2.LINE_AA)
    for j, p in enumerate(pts):
        colour = (0, 255, 0) if conf[j] >= thr else (0, 0, 255)
        cv2.circle(crop, tuple(int(v) for v in p), 2, colour, -1, cv2.LINE_AA)
    out = np.zeros((cell, cell, 3), np.uint8)
    out[:crop.shape[0], :crop.shape[1]] = crop
    cv2.putText(out, label, (2, cell - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--match-id", required=True)
    p.add_argument("--tmp-dir", default=".tmp")
    p.add_argument("--config-dir", default="config")
    p.add_argument("--out-dir", default=None, help="Default: <tmp>/<id>/ (poses.parquet, poses_meta.json, pose_chunks/)")
    p.add_argument("--backend", default="rtmpose-s", choices=BACKENDS)
    p.add_argument("--weights", default=None, help="Override the backend's default weights")
    p.add_argument("--device", default="auto", choices=("auto", "cpu"))
    p.add_argument("--start-frame", type=int, default=None)
    p.add_argument("--end-frame", type=int, default=None)
    p.add_argument("--every", type=int, default=5, help="Sample every Nth frame")
    p.add_argument("--limit", type=int, default=None, help="Only this many sampled frames")
    p.add_argument("--all-tracks", action="store_true", help="Include unidentified tracks")
    p.add_argument("--min-height", type=float, default=30.0, help="Skip boxes shorter than this (px)")
    p.add_argument("--min-aspect", type=float, default=MIN_ASPECT,
                   help="Skip boxes with height/width below this (merged or lying players)")
    p.add_argument("--max-gap-samples", type=int, default=2,
                   help="Interpolate gaps up to this many sampled frames (0 = off)")
    p.add_argument("--smooth-half", type=int, default=1,
                   help="Median smoothing half-window in sampled frames (0 = off)")
    p.add_argument("--pad", type=float, default=0.25, help="Crop context per side (YOLO backend)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=256, help="YOLO backend inference size")
    p.add_argument("--kpt-thr", type=float, default=0.3, help="Score for status=observed")
    p.add_argument("--chunk-frames", type=int, default=250)
    p.add_argument("--sheet", action="store_true", help="Write a contact sheet by box height")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
