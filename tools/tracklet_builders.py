"""Alternative tracklet builders for track_identities.py (issue #83).

The default builder is track_identities.build_tracklets: Hungarian matching
of foot points on the pitch plane with a kit-colour penalty. This module
feeds the same cached person boxes, frame by frame, into the multi-object
trackers that ship with the Ultralytics library (already a dependency for
detection, so no new install):

  bytetrack  ByteTrack (Zhang et al. 2022): IoU + Kalman in image space, a
             second association pass for low-confidence boxes.
  botsort    BoT-SORT (Aharon et al. 2022) without re-ID: ByteTrack plus a
             x/y/w/h Kalman state and camera-motion compensation. The motion
             comes from the match's frame homographies (image(f-1) ->
             pitch -> image(f), fitted as an affine warp) instead of optical
             flow on the video, so no frames are decoded.
  ocsort     OC-SORT (Cao et al. 2023): observation-centric re-update and
             velocity-direction cost, no camera-motion compensation.
  deepocsort OC-SORT plus the same homography camera-motion compensation
             (Deep OC-SORT with its appearance term switched off).

Deep-EIoU is not offered: its reference repository has no licence (see
docs/licensing.md), and the other three cover its idea (IoU expansion is
ByteTrack's association with a looser gate).

Each builder returns what build_tracklets returns - a tracklet id per
detection row (-1 = not tracked) and {tracklet: end reason} - so the rest of
the pipeline (kit splits, handover cuts, anchors, linking, the
tracks.parquet contract and the track-id scheme) is unchanged. Tracklet ids
are renumbered 0.. in order of first appearance. Ultralytics is imported
lazily: only these builders need it (CI's test environment has no torch).
"""
import numpy as np

BUILDERS = ("hungarian", "bytetrack", "botsort", "ocsort", "deepocsort")
GMC_BUILDERS = ("botsort", "deepocsort")


class _Dets:
    """The Results-like view the Ultralytics trackers read: conf, cls, xywh,
    xyxy, len() and boolean indexing."""

    def __init__(self, xyxy, conf):
        self.xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float64)
        self.cls = np.zeros(len(self.conf))

    @property
    def xywh(self):
        b = self.xyxy
        return np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]]

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, m):
        return _Dets(self.xyxy[m], self.conf[m])


def affine_from_homography(H, img_wh, n=5):
    """Least-squares 2x3 affine warp approximating the 3x3 image-to-image
    homography H over an n x n grid of the frame (the trackers' camera-motion
    compensation takes an affine)."""
    w, h = img_wh
    gx, gy = np.meshgrid(np.linspace(0, w, n), np.linspace(0, h, n))
    src = np.c_[gx.ravel(), gy.ravel(), np.ones(n * n)]
    q = src @ np.asarray(H, float).T
    if np.any(q[:, 2] <= 1e-9):
        return np.eye(2, 3)
    dst = q[:, :2] / q[:, 2:3]
    A, *_ = np.linalg.lstsq(src, dst, rcond=None)  # (3, 2): dst = src @ A
    out = A.T
    return out if np.all(np.isfinite(out)) else np.eye(2, 3)


def tracker_args(builder, a):
    """Tracker config namespace (the keys of Ultralytics' tracker YAMLs) from
    the track_identities arguments."""
    from types import SimpleNamespace
    cfg = dict(tracker_type=builder, track_high_thresh=a.trk_high, track_low_thresh=a.trk_low,
               new_track_thresh=a.trk_new if a.trk_new is not None else a.new_conf,
               track_buffer=a.trk_buffer, match_thresh=a.trk_match, fuse_score=a.trk_fuse_score,
               gmc_method=None, proximity_thresh=0.5, appearance_thresh=0.8, with_reid=False, model="auto",
               delta_t=3, inertia=a.trk_inertia, use_byte=a.trk_use_byte, alpha_fixed_emb=0.95)
    return SimpleNamespace(**cfg)


def make_tracker(builder, args, warp_of=None):
    """An Ultralytics tracker instance. warp_of(frame_id) -> 2x3 affine warp
    (previous frame -> this one) switches on homography camera-motion
    compensation for the GMC builders."""
    if builder == "bytetrack":
        from ultralytics.trackers.byte_tracker import BYTETracker
        return BYTETracker(args)
    if builder == "ocsort":
        from ultralytics.trackers.oc_sort import OCSORT
        return OCSORT(args)
    if builder == "botsort":
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.utils.stracks import multi_gmc

        class HomographyBOTSORT(BOTSORT):
            def _pre_first_associate(self, strack_pool, unconfirmed, img, results_high):
                if warp_of is not None:
                    warp = warp_of(self.frame_id)
                    multi_gmc(strack_pool, warp)
                    multi_gmc(unconfirmed, warp)

        return HomographyBOTSORT(args)
    if builder == "deepocsort":
        from ultralytics.trackers.deep_oc_sort import DeepOCSORT, DeepOCSortTrack

        class HomographyDeepOCSORT(DeepOCSORT):
            def _pre_first_associate(self, strack_pool, unconfirmed, img, results_high):
                if warp_of is not None:
                    warp = warp_of(self.frame_id)
                    DeepOCSortTrack.multi_gmc(strack_pool, warp)
                    DeepOCSortTrack.multi_gmc(unconfirmed, warp)

        return HomographyDeepOCSORT(args)
    raise ValueError(f"unknown tracklet builder {builder!r} (choose from {', '.join(BUILDERS)})")


def build_tracklets_mot(builder, frames, boxes, conf, ok_frames, img_wh, a, img_warp=None):
    """Tracklets from one of the Ultralytics trackers.

    frames (n,), boxes (n, 4) image x1 y1 x2 y2, conf (n,) per detection row;
    ok_frames(f) -> False on frames whose boxes are not to be used (lost
    camera lock: the tracker still sees an empty frame, so its tracks age);
    img_warp(f) -> 3x3 homography image(f-1) -> image(f), or None (used by
    the GMC builders only). Returns (tracklet id per row (-1 = not tracked),
    {tracklet: 'missed' | 'left_view' | 'open'})."""
    frames = np.asarray(frames)
    n = len(frames)
    assign = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return assign, {}
    boxes = np.asarray(boxes, float)
    conf = np.asarray(conf, float)
    order = np.argsort(frames, kind="stable")
    fr_sorted = frames[order]
    f0, f1 = int(fr_sorted[0]), int(fr_sorted[-1])
    starts = np.searchsorted(fr_sorted, np.arange(f0, f1 + 2))
    w_img, h_img = img_wh

    warp_of = None
    if builder in GMC_BUILDERS and img_warp is not None:
        def warp_of(frame_id):  # tracker frame_id 1 = frame f0
            f = f0 + frame_id - 1
            H = img_warp(f) if frame_id > 1 else None
            return np.eye(2, 3) if H is None else affine_from_homography(H, img_wh)

    trk = make_tracker(builder, tracker_args(builder, a), warp_of)
    ours, ended, pending = {}, {}, {}  # tracker id -> our tracklet id; unconfirmed first rows

    def tid_of(t):
        if t not in ours:
            ours[t] = len(ours)
        return ours[t]

    for f in range(f0, f1 + 1):
        rows = order[starts[f - f0]:starts[f - f0 + 1]]
        if not ok_frames(f):
            rows = rows[:0]
        out = trk.update(_Dets(boxes[rows], conf[rows]))
        for r in (out if len(out) else ()):
            t, i = int(r[4]), int(r[-1])
            k = tid_of(t)
            assign[rows[i]] = k
            first = pending.pop(t, None)
            if first is not None and assign[first] < 0:
                assign[first] = k
        # a track born this frame is unconfirmed until its next match: remember
        # its first box so a confirmed track keeps it
        for s in trk.tracked_stracks:
            if not s.is_activated and s.frame_id == trk.frame_id and len(rows):
                pending[int(s.track_id)] = rows[int(s.idx)]
        for s in getattr(trk, "removed_stracks_frame", ()):
            t = int(s.track_id)
            pending.pop(t, None)
            if t in ours and ours[t] not in ended:
                x1, y1, x2, y2 = s.xyxy
                cx, cy = (x1 + x2) / 2, y2
                ended[ours[t]] = "left_view" if (cx < -8 or cx > w_img + 8 or cy < -8 or cy > h_img + 8) else "missed"
    for k in ours.values():
        ended.setdefault(k, "open")
    # tracks dropped as duplicates of another (merge_track_pools) never reach
    # removed_stracks: they end as 'missed'
    tracked = assign >= 0
    last = np.full(len(ours), f0 - 1, dtype=np.int64)
    np.maximum.at(last, assign[tracked], frames[tracked].astype(np.int64))
    for k, f in enumerate(last):
        if ended.get(k) == "open" and f < f1 - a.trk_buffer:
            ended[k] = "missed"
    return assign, ended
