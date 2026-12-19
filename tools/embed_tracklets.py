"""Appearance embeddings per tracklet, for the identity linker (issue #82).

    python tools/embed_tracklets.py --match-id <id>

Reads .tmp/<id>/tracklets_cache.parquet (written by track_identities.py),
samples up to --crops boxes per tracklet spread over its life, runs a re-ID
network on the crops and averages them into one unit vector per tracklet.
Writes .tmp/<id>/tracklet_embeddings.npz:
    tracklet (n,) int64, emb (n, d) float16 (L2-normalised), n_crops (n,),
    fingerprint (str: which tracklets these are), model (str)
track_identities.py --w-reid > 0 reads it when its fingerprint matches the
tracklets being linked (a rebuilt tracklet set has new ids, so a stale file is
ignored with a warning).

Models:
  osnet_ain   OSNet-AIN x1.0 trained on MSMT17 (MIT code, tools/_osnet_ain.py).
              Weights: osnet_ain_x1_0_msmt17_*.pth in --weights-dir (default
              $REID_WEIGHTS_DIR or /srv/football-data/models/reid), from
              https://huggingface.co/kaiyangzhou/osnet. MSMT17 is a research
              dataset: see docs/licensing.md.
  hsv         Colour histogram of the crop (no network). A baseline, and the
              fallback for tests.
Measured (issue #82, Man City H1 anchors, ~31 px tall players, same-team
rank-1 across calibration clips, chance ~9%): hsv 22%, OSNet x1.0 27%,
OSNet-AIN 42%.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Progress  # noqa: E402

DEFAULT_WEIGHTS = "/srv/football-data/models/reid"
HF_FILE = ("https://huggingface.co/kaiyangzhou/osnet/resolve/main/"
           "osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth")


def fingerprint(tl):
    """Which tracklets these are: ids with their first/last frame and size."""
    g = tl.groupby("tracklet")["frame"].agg(["min", "max", "size"]).sort_index()
    h = hashlib.sha1(np.ascontiguousarray(np.c_[g.index.to_numpy(), g.to_numpy()].astype(np.int64)).tobytes())
    return h.hexdigest()[:16]


def pick_crops(tl, per_tracklet=16, min_h=18.0, min_rows=25):
    """(frame, tracklet, x1, y1, x2, y2) rows to embed: up to per_tracklet
    boxes per tracklet of >= min_rows rows, spread evenly over its life,
    skipping boxes shorter than min_h px."""
    t = tl[(tl["y2"] - tl["y1"]) >= min_h]
    n = t.groupby("tracklet")["frame"].transform("size")
    t = t[n >= min_rows]
    out = []
    for _, g in t.groupby("tracklet", sort=False):
        idx = np.unique(np.linspace(0, len(g) - 1, min(per_tracklet, len(g))).round().astype(int))
        out.append(g.iloc[idx])
    if not out:
        return t.iloc[:0][["frame", "tracklet", "x1", "y1", "x2", "y2"]]
    return pd.concat(out)[["frame", "tracklet", "x1", "y1", "x2", "y2"]].sort_values("frame")


def hsv_embedder():
    import cv2

    def f(crops):
        out = []
        for c in crops:
            h = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([h], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
            out.append(hist / (hist.sum() + 1e-9))
        return np.array(out, np.float32)
    return f, 192


def osnet_embedder(weights_dir, device="auto", batch=64):
    import cv2
    import torch
    from _osnet_ain import osnet_ain_x1_0

    wd = Path(weights_dir)
    files = sorted(wd.glob("osnet_ain_x1_0_msmt17*.pth"))
    if not files:
        raise SystemExit(f"No OSNet-AIN weights in {wd}. Download them:\n  mkdir -p {wd} && curl -L -o "
                         f"{wd}/{HF_FILE.rsplit('/', 1)[1]} {HF_FILE}")
    sd = torch.load(files[0], map_location="cpu")
    sd = sd.get("state_dict", sd)
    sd = {k.replace("module.", ""): v for k, v in sd.items() if "classifier" not in k}
    net = osnet_ain_x1_0()
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if unexpected or any(not m.startswith("classifier") for m in missing):
        raise SystemExit(f"Weights don't fit OSNet-AIN: missing {missing}, unexpected {unexpected}")
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    net = net.eval().to(dev)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)

    def f(crops):
        out = []
        for s in range(0, len(crops), batch):
            x = np.stack([(cv2.resize(c, (128, 256))[:, :, ::-1].astype(np.float32) / 255.0 - mean) / std
                          for c in crops[s:s + batch]]).transpose(0, 3, 1, 2)
            with torch.no_grad():
                out.append(net(torch.from_numpy(np.ascontiguousarray(x)).to(dev)).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)
    return f, 512


def read_crops(video, picks, on_frame=None):
    """Yield (tracklet array, crops list) per frame, reading the video in order."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    pos = 0
    for f, g in picks.groupby("frame", sort=True):
        f = int(f)
        if f < pos or f - pos > 250:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            pos = f
        while pos < f:
            cap.grab()
            pos += 1
        ok, im = cap.read()
        pos += 1
        if on_frame:
            on_frame()
        if not ok:
            continue
        H, W = im.shape[:2]
        ts, cs = [], []
        for t, x1, y1, x2, y2 in g[["tracklet", "x1", "y1", "x2", "y2"]].itertuples(index=False):
            x1, y1 = max(int(x1), 0), max(int(y1), 0)
            x2, y2 = min(int(round(x2)), W), min(int(round(y2)), H)
            if x2 - x1 >= 4 and y2 - y1 >= 8:
                ts.append(int(t))
                cs.append(im[y1:y2, x1:x2])
        yield ts, cs
    cap.release()


def embed(picks, video, emb_fn, dim, flush=512):
    """Mean of the L2-normalised crop embeddings per tracklet, normalised."""
    acc, cnt = {}, {}
    buf_t, buf_c = [], []
    prog = Progress(picks["frame"].nunique(), "embedding tracklets")
    seen = [0]

    def tick():
        seen[0] += 1
        prog.update(seen[0])

    def drain():
        if not buf_c:
            return
        e = emb_fn(buf_c)
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
        for t, v in zip(buf_t, e):
            acc[t] = acc.get(t, 0) + v
            cnt[t] = cnt.get(t, 0) + 1
        buf_t.clear()
        buf_c.clear()

    for ts, cs in read_crops(video, picks, on_frame=tick):
        buf_t += ts
        buf_c += cs
        if len(buf_c) >= flush:
            drain()
    drain()
    prog.done()
    ids = np.array(sorted(acc), np.int64)
    E = np.array([acc[t] / cnt[t] for t in ids], np.float32).reshape(len(ids), dim)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    return ids, E, np.array([cnt[t] for t in ids], np.int32)


def load_embeddings(path, tl):
    """{tracklet: unit vector} from tracklet_embeddings.npz if it was made for
    these tracklets (fingerprint), else None."""
    path = Path(path)
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    if str(z["fingerprint"]) != fingerprint(tl):
        print(f"  {path.name} is for another set of tracklets (rebuilt since?): appearance term off. "
              "Re-run tools/embed_tracklets.py.")
        return None
    return {int(t): e.astype(np.float32) for t, e in zip(z["tracklet"], z["emb"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match-id", required=True)
    ap.add_argument("--tmp-dir", default=".tmp")
    ap.add_argument("--model", choices=["osnet_ain", "hsv"], default="osnet_ain")
    ap.add_argument("--weights-dir", default=os.environ.get("REID_WEIGHTS_DIR", DEFAULT_WEIGHTS))
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--crops", type=int, default=16, help="Crops per tracklet")
    ap.add_argument("--min-height", type=float, default=18.0, help="Skip boxes shorter than this, px")
    ap.add_argument("--min-rows", type=int, default=25, help="Skip tracklets shorter than this many rows")
    ap.add_argument("--video", default=None, help="Default: meta.json's video")
    a = ap.parse_args()

    import json
    mdir = Path(a.tmp_dir) / a.match_id
    tl = pd.read_parquet(mdir / "tracklets_cache.parquet", columns=["frame", "tracklet", "x1", "y1", "x2", "y2"])
    video = a.video or json.load(open(mdir / "meta.json"))["video"]
    picks = pick_crops(tl, a.crops, a.min_height, a.min_rows)
    print(f"[{a.match_id}] {picks['tracklet'].nunique()} tracklets, {len(picks)} crops over "
          f"{picks['frame'].nunique()} frames ({a.model})")
    emb_fn, dim = hsv_embedder() if a.model == "hsv" else osnet_embedder(a.weights_dir, a.device, a.batch)
    ids, E, n = embed(picks, video, emb_fn, dim)
    out = mdir / "tracklet_embeddings.npz"
    np.savez(out, tracklet=ids, emb=E.astype(np.float16), n_crops=n,
             fingerprint=np.array(fingerprint(tl)), model=np.array(a.model))
    print(f"Wrote {out}: {len(ids)} tracklets x {dim}")


if __name__ == "__main__":
    main()
