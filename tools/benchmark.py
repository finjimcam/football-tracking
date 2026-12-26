"""Reproducible accuracy + runtime numbers for one match (issue #75), so every
model / algorithm change can be compared against a baseline.

Subcommands:
  score    read a match's artifacts (.tmp/<id>/ + config/<id>_*.json) and write
           benchmarks/<id>/<YYYYMMDD>_<label>.json + a compact summary table.
           STRICTLY READ-ONLY on --tmp-dir and --config-dir: it is pointed at
           live data, so it only ever opens files there for reading.
  compare  metric-by-metric table of two score JSONs, with deltas and which
           side is better per metric.
  run      run a pipeline command, recording wall time, peak RSS of the
           process tree, peak GPU memory (nvidia-smi, when present) and exit
           code -> appended to benchmarks/<id>/runs.jsonl. `score` includes
           the run records with the same label.

Every section of a score JSON is either numbers or
{"status": "unavailable", "reason": ...} when its inputs are missing (or
{"status": "error", ...} if the inputs were there but could not be read).

Tracks are scored WITH the hand fixes from config/<id>_track_edits.json (what
users see; provenance.track_edits says whether they applied). identity_links
.parquet is the linker's raw output, before edits. tracks.parquet is read
column-pruned with dictionary-encoded strings, so a 9 M-row whole match stays
well under 1 GB of RAM.

What is NOT ground truth: anchor_consistency checks the analyst's identity
anchors against the tracks, but the anchors CONSTRAIN the linker, so it is a
consistency check, not a held-out score. Opta comparisons are full-match team
stats vs our window. The `ground_truth` section is the real score: detection
P/R, IDF1, HOTA, names and ball against config/<id>_ground_truth.json
(tools/ground_truth.py, #78), once frames are labelled, and pose PCK against
the joints of tools/pose_truth.py. Pitch position error is the
distance from hand-clicked pitch markings (tools/pitch_truth.py) to where they
really are.

Usage:
    python tools/benchmark.py score --match-id <id> --label baseline
    python tools/benchmark.py compare benchmarks/<id>/20261219_baseline.json benchmarks/<id>/20261220_new.json
    python tools/benchmark.py run --label new --match-id <id> -- python tools/track_identities.py --match-id <id>
"""
import argparse
import datetime as dt
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
GT_STUB = {"status": "needs ground-truth labels (#78)"}
TEAMS = ("team_a", "team_b")
HEIGHT_BUCKETS = ((0, 30, "<30px"), (30, 50, "30-50px"), (50, 80, "50-80px"), (80, np.inf, ">=80px"))
CROWD_BUCKETS = ("0", "1", "2+")
TMP_ARTIFACTS = ("meta.json", "detections_meta.json", "detections.parquet", "tracks.parquet", "player_map.json",
                 "team_map.json", "identity_links.parquet", "gaps.parquet", "gap_status.json", "ball_track.parquet",
                 "possession.json", "possession_timeline.parquet", "events.json", "verification.json")
CONFIG_ARTIFACTS = ("match.json", "reference.json", "calibration.json", "identity_anchors.json",
                    "track_edits.json")


def unavailable(reason):
    return {"status": "unavailable", "reason": reason}


def _r(x, n=4):
    """Round to a JSON-safe float (None for NaN / inf / None)."""
    if x is None:
        return None
    x = float(x)
    return round(x, n) if np.isfinite(x) else None


def _share(a, b, n=4):
    return _r(a / b, n) if b else None


# --------------------------------------------------------------------------
# Read-only inputs
# --------------------------------------------------------------------------
def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Inputs:
    """Lazy, read-only access to one match's artifacts. Nothing here writes."""

    def __init__(self, match_id, tmp_dir, config_dir):
        self.match_id = match_id
        self.mdir = Path(tmp_dir) / match_id
        self.config_dir = Path(config_dir)
        self._cache = {}

    def tmp(self, name):
        return self.mdir / name

    def cfg(self, suffix):
        return self.config_dir / f"{self.match_id}_{suffix}"

    def json(self, path):
        path = Path(path)
        if path not in self._cache:
            self._cache[path] = _read_json(path) if path.exists() else None
        return self._cache[path]

    @property
    def meta(self):
        return self.json(self.tmp("meta.json"))

    @property
    def fps(self):
        return float((self.meta or {}).get("fps") or 25.0)

    @property
    def pm(self):
        if "pm" not in self._cache:
            from _common import load_player_map
            self._cache["pm"] = load_player_map(self.match_id, self.mdir.parent)
        return self._cache["pm"]

    @property
    def match_cfg(self):
        live = self.json(self.cfg("match.json"))
        return live if live is not None else (self.meta or {}).get("config", {})

    def window(self):
        """(lo, hi, source): the identity window from player_map, else the
        match config's analysis window, else None."""
        pm = self.pm
        if pm and pm.get("window"):
            return int(pm["window"]["start_frame"]), int(pm["window"]["end_frame"]), "player_map"
        aw = (self.match_cfg or {}).get("analysis_window")
        if aw and aw.get("start_frame") is not None and aw.get("end_frame") is not None:
            return int(aw["start_frame"]), int(aw["end_frame"]), "match_config"
        return None


TRACK_COLS = ("frame", "track_id", "class", "status", "x1", "y1", "x2", "y2", "pitch_x", "pitch_y", "kit")
EDIT_COLS = ("tracklet",)  # track_edits.py split / not_player follow tracklets
F32 = ("x1", "y1", "x2", "y2", "pitch_x", "pitch_y")


def _lean(df):
    """Downcast one batch: float32 boxes/positions, int32 ids/frames."""
    for c in F32:
        if c in df.columns:
            df[c] = df[c].astype("float32")
    for c in ("frame", "track_id", "tracklet"):
        if c in df.columns and pd.api.types.is_integer_dtype(df[c].dtype) and len(df) \
                and -2 ** 31 < df[c].min() and df[c].max() < 2 ** 31:
            df[c] = df[c].astype("int32")
    return df


def read_tracks(inp, batch_rows=1_000_000):
    """PLAYER rows of tracks.parquet, only the columns the metrics need,
    strings as categoricals, boxes/positions as float32, read in record
    batches (peak RAM ~ the lean result, not the decoded file), with the hand
    fixes from config/<id>_track_edits.json applied exactly as
    _common.load_tracks does (track_edits.apply_to; its fingerprint only
    looks at player rows, and no edit touches the ball). load_tracks itself
    reads every column when edits exist - too much RAM for a 9 M-row match.
    Returns (players, edits_info)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from track_edits import apply_to, edits_path, load_edits

    path = inp.tmp("tracks.parquet")
    names = pq.read_schema(path).names
    epath = edits_path(inp.match_id, inp.config_dir)
    n_edits = 0
    if epath.exists():
        n_edits = len([e for e in load_edits(epath).get("edits", []) if e.get("kind") != "ok"])
    want = [c for c in TRACK_COLS + (EDIT_COLS if n_edits else ()) if c in names]
    cats = [c for c in ("class", "status", "kit") if c in want]
    parts = []
    with pq.ParquetFile(path, read_dictionary=cats) as pf:
        for batch in pf.iter_batches(batch_size=batch_rows, columns=want):
            b = batch.to_pandas()
            del batch
            b = _lean(b)  # downcast the whole batch, then slice: no chained assignment
            parts.append(b[(b["class"] == "player").to_numpy()])
            del b
            pa.default_memory_pool().release_unused()
    df = (pd.concat(parts, ignore_index=True) if parts else
          pd.DataFrame({c: pd.Series(dtype="float32" if c in F32 else "int64") for c in want}))
    del parts
    for c in cats:
        if not isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype("category")
    pa.default_memory_pool().release_unused()
    info = {"file": str(epath), "present": epath.exists(), "edits": n_edits, "applied": False}
    if n_edits:
        out = apply_to(df, inp.match_id, inp.config_dir, inp.fps, quiet=True)
        info["applied"] = out is not df
        if not info["applied"]:
            info["reason"] = "made against different tracks (fingerprint mismatch): not applied, as in load_tracks"
        del df
        df = _lean(out.drop(columns=[c for c in ("tracklet", "source") if c in out.columns]))
        del out
        keep = (df["class"] == "player").to_numpy()
        if not keep.all():  # edits only add player rows; just in case
            df = df[keep].copy()
        for c in cats:
            if c in df.columns and not isinstance(df[c].dtype, pd.CategoricalDtype):
                df[c] = df[c].astype("category")
    return df.reset_index(drop=True), info


class Tracks:
    """Views on the loaded tracks shared by the sections."""

    def __init__(self, df, pm, window, fps=25.0, gaps=None):
        from gap_status import STATUSES, status_of
        self.pm = pm
        self.fps = fps
        self.gaps = gaps
        self.players = df  # read_tracks returns player rows only
        # gap_status.py status per row as int8 codes into STATUSES (-1: unlisted)
        self.status_code = pd.Categorical(status_of(df), categories=STATUSES).codes
        lo, hi = window
        self.window = (lo, hi)
        self.n_frames = hi - lo + 1
        self.ignored = set()
        self.ident = {}  # identity track_id -> (player key, team)
        if pm:
            from _common import ignored_track_ids
            self.ignored = ignored_track_ids(pm)
            for key, info in pm.get("players", {}).items():
                for t in info.get("track_ids", []):
                    self.ident[int(t)] = (key, info.get("team"))
        self.active = self._active_intervals(pm, lo, hi)
        self.n_active = {t: sum(b - a + 1 for a, b in iv) for t, iv in self.active.items()}
        self.in_win = self.players["frame"].between(lo, hi).to_numpy()
        self.ident_mask = self.players["track_id"].isin(list(self.ident)).to_numpy()
        # rows inside their identity's on-pitch time (substitutions, halves)
        self.on_pitch = np.zeros(len(self.players), bool)
        fr = self.players["frame"].to_numpy()
        tid_all = self.players["track_id"].to_numpy()
        for t, iv in self.active.items():
            sel = tid_all == t
            ok = np.zeros(int(sel.sum()), bool)
            f = fr[sel]
            for a, b in iv:
                ok |= (f >= a) & (f <= b)
            self.on_pitch[np.flatnonzero(sel)[ok]] = True
        # real detections in the window, ignored tracks (officials, off-pitch) left out
        self.det_mask = ((self.status_code == STATUSES.index("detected")) & self.in_win
                         & ~self.players["track_id"].isin(list(self.ignored)).to_numpy())
        self.ident_det = self.players[self.det_mask & self.ident_mask]

    def _active_intervals(self, pm, lo, hi):
        """Frames each identity can be expected on the pitch: the window, cut to
        the match periods (halves) when player_map lists them, and to the
        player's substitution on/off frames. Without this a substitute counts
        as 'unknown' for the whole match."""
        periods = []
        for p in ((pm or {}).get("periods") or {}).values():
            if isinstance(p, dict) and p.get("start_frame") is not None and p.get("end_frame") is not None:
                periods.append((max(lo, int(p["start_frame"])), min(hi, int(p["end_frame"]))))
        periods = sorted(p for p in periods if p[0] <= p[1]) or [(lo, hi)]
        out = {}
        players = (pm or {}).get("players", {})
        for t, (key, _) in self.ident.items():
            info = players.get(key, {})
            a = max(lo, int(info["on"]["frame"])) if isinstance(info.get("on"), dict) else lo
            b = min(hi, int(info["off"]["frame"]) - 1) if isinstance(info.get("off"), dict) else hi
            out[t] = [(max(a, p0), min(b, p1)) for p0, p1 in periods if max(a, p0) <= min(b, p1)]
        return out


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------
def provenance(inp, edits_info, window):
    out = {"timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "match_id": inp.match_id, "tmp_dir": str(inp.mdir.parent.resolve()),
           "config_dir": str(inp.config_dir.resolve())}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                                timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        out["git"] = {"commit": commit or None, "dirty": bool(dirty)}
    except (OSError, subprocess.SubprocessError) as e:
        out["git"] = unavailable(f"git failed: {e}")
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    for mod in ("pyarrow", "torch", "ultralytics"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 - optional
            versions[mod] = None
    out["versions"] = versions
    out["host"] = platform.node()

    def stat(path):
        if not path.exists():
            return None
        s = path.stat()
        return {"bytes": s.st_size, "mtime": dt.datetime.fromtimestamp(s.st_mtime).astimezone()
                .isoformat(timespec="seconds")}

    out["inputs"] = {**{f"tmp/{n}": stat(inp.tmp(n)) for n in TMP_ARTIFACTS},
                     **{f"config/{n}": stat(inp.cfg(n)) for n in CONFIG_ARTIFACTS}}
    out["detections_meta"] = inp.json(inp.tmp("detections_meta.json"))
    out["fps"] = inp.fps
    out["fps_source"] = "meta.json" if (inp.meta or {}).get("fps") else "default 25"
    out["window"] = (None if window is None else
                     {"start_frame": window[0], "end_frame": window[1], "source": window[2],
                      "minutes": round((window[1] - window[0] + 1) / inp.fps / 60, 2)})
    out["track_edits"] = edits_info
    return out


def coverage(T):
    from gap_status import STATUSES, summarize
    if not T.ident:
        return unavailable("player_map.json has no identities")
    m = T.in_win & T.ident_mask & T.on_pitch
    tid = T.players["track_id"].to_numpy()[m].astype(np.int64)
    code = T.status_code[m].astype(np.int64)
    keep = code >= 0
    key, n = np.unique(tid[keep] * len(STATUSES) + code[keep], return_counts=True)
    counts = {(int(k) // len(STATUSES), STATUSES[int(k) % len(STATUSES)]): int(c) for k, c in zip(key, n)}

    def row(tids):
        c = {s: sum(counts.get((t, s), 0) for t in tids) for s in STATUSES[:3]}
        total = sum(T.n_active.get(t, T.n_frames) for t in tids)
        c["unknown"] = max(int(total - sum(c.values())), 0)
        return {"player_frames": total, "frames_by_status": c,
                "share_by_status": {k: _share(v, total) for k, v in c.items()}}

    out = {"definition": "player-frames of the identities over their on-pitch time (window cut to the "
                         "periods and substitution on/off frames), by gap_status.py status; "
                         "unknown = on-pitch frames with no row"}
    all_ids = sorted(T.ident)
    out["overall"] = row(all_ids)
    out["detected_share"] = out["overall"]["share_by_status"]["detected"]
    out["per_team"] = {}
    for team in TEAMS:
        ids = [t for t, (_, tm) in T.ident.items() if tm == team]
        out["per_team"][team] = row(ids) if ids else unavailable("no identities")
    out["per_player"] = {key: {"team": tm, "track_id": t, **row([t])["share_by_status"]}
                         for t, (key, tm) in sorted(T.ident.items())}
    if T.gaps is not None:
        s = summarize(T.players.loc[m, ["frame", "track_id", "class", "status"]], T.gaps, all_ids, T.window, T.fps)
        out["gaps"] = {"count": s["gaps"], "by_kind": s["gaps_by_kind"], "duel_gaps": s["duel_gaps"],
                       "missing_by_gap_length": s["missing_by_gap_length"]}
    else:
        out["gaps"] = unavailable("gaps.parquet missing")
    return out


REACH_SLACK_M, REACH_MPS = 2.0, 9.0


def _reachable(frame, boxes, sight, fps):
    """Which boxes (n, 2 in metres) could this player stand at, given his sightings (frames, xy) before and
    after? 2 m of slack + 9 m/s. Never seen on one side: only the other side counts."""
    fr, xy = sight
    ok = np.ones(len(boxes), bool)
    k = int(np.searchsorted(fr, frame))
    for i in (k - 1, k):
        if 0 <= i < len(fr):
            d = np.hypot(boxes[:, 0] - xy[i, 0], boxes[:, 1] - xy[i, 1])
            ok &= d <= REACH_SLACK_M + REACH_MPS * abs(int(fr[i]) - int(frame)) / fps
    return ok


def linking_gap(T, step_s=1.0, pitch=(105.0, 68.0), margin_m=2.0):
    """Issue #101: how often an OUTFIELD player (role != GK) is missing while a
    detected box of his team's kit, on the pitch, belongs to nobody. Sampled
    every step_s. Per frame and team: missing = outfield players on the pitch
    without a detected row; free = detected rows not given to an identity
    (nor ignored) whose kit is the team's, inside the pitch + margin_m.
    linking_gap = min(missing, free): player-frames better linking could
    still win (an upper bound - some free boxes are duplicates or not
    players). reachable_gap = the part where a missing player could have run
    to one of those boxes from where he was last and next seen, one box per
    player: the number the #101 target (under 1%) is about. no_box = missing - linking_gap: the detector found nothing to
    give him."""
    if not T.ident:
        return unavailable("player_map.json has no identities")
    if "kit" not in T.players.columns:
        return unavailable("tracks.parquet has no kit column")
    roles = {k: str(v.get("role") or "") for k, v in (T.pm or {}).get("players", {}).items()}
    lo, hi = T.window
    step = max(1, int(round(step_s * T.fps)))
    frames = np.arange(lo, hi + 1, step)
    df = T.players
    fr = df["frame"].to_numpy()
    sampled = np.isin(fr, frames)
    det = T.det_mask & sampled
    tid = df["track_id"].to_numpy()
    kit = df["kit"].astype(str).to_numpy()
    px, py = df["pitch_x"].to_numpy(), df["pitch_y"].to_numpy()
    on = ((px >= -margin_m) & (px <= pitch[0] + margin_m) & (py >= -margin_m) & (py <= pitch[1] + margin_m))
    out = {"definition": linking_gap.__doc__.split("\n\n")[0].strip() if linking_gap.__doc__ else "",
           "step_s": step_s, "per_team": {}}
    tot = {"player_frames": 0, "detected": 0, "linking_gap": 0, "reachable_gap": 0, "no_box": 0,
           "free_boxes": 0}
    idx = {f: i for i, f in enumerate(frames)}
    for team in TEAMS:
        ids = [t for t, (key, tm) in T.ident.items() if tm == team and roles.get(key, "").upper() != "GK"]
        if not ids:
            continue
        expected = np.zeros(len(frames), np.int64)
        for t in ids:
            for a, b in T.active.get(t, []):
                expected[(frames >= a) & (frames <= b)] += 1
        m_named = det & T.on_pitch & np.isin(tid, ids)
        named = np.bincount([idx[f] for f in fr[m_named]], minlength=len(frames))
        m_free = det & ~T.ident_mask & (kit == team) & on
        free = np.bincount([idx[f] for f in fr[m_free]], minlength=len(frames))
        missing = np.clip(expected - named, 0, None)
        gap = np.minimum(missing, free)
        reach = 0
        if gap.any():
            from scipy.optimize import linear_sum_assignment
            sight = {}
            for t in ids:
                m = np.flatnonzero(T.det_mask & T.on_pitch & (tid == t))
                m = m[np.argsort(fr[m], kind="stable")]
                sight[t] = (fr[m], np.column_stack([px[m], py[m]]))
            here = {}
            for f, t in zip(fr[m_named].tolist(), tid[m_named].tolist()):
                here.setdefault(f, set()).add(t)
            boxes = {}
            for f, x, y in zip(fr[m_free].tolist(), px[m_free], py[m_free]):
                boxes.setdefault(f, []).append((x, y))
            for f in frames[gap > 0].tolist():
                b = np.array(boxes[f], float)
                ok = [_reachable(f, b, sight[t], T.fps) for t in ids
                      if t not in here.get(f, ()) and any(p <= f <= q for p, q in T.active.get(t, []))]
                if ok:
                    ok = np.array(ok)
                    r, c = linear_sum_assignment(-ok.astype(float))
                    reach += int(ok[r, c].sum())
        n = int(expected.sum())
        row = {"player_frames": n, "detected": int(np.minimum(named, expected).sum()), "linking_gap": int(gap.sum()),
               "reachable_gap": reach, "no_box": int((missing - gap).sum()), "free_boxes": int(free.sum())}
        row.update({"detected_share": _share(row["detected"], n), "linking_gap_share": _share(row["linking_gap"], n),
                    "reachable_gap_share": _share(reach, n), "no_box_share": _share(row["no_box"], n),
                    "free_boxes_per_frame": _r(row["free_boxes"] / max(len(frames), 1), 3)})
        out["per_team"][team] = row
        for k in tot:
            tot[k] += row[k]
    if not tot["player_frames"]:
        return unavailable("no outfield identities (all roles GK?)")
    n = tot["player_frames"]
    out["outfield"] = {**tot, "detected_share": _share(tot["detected"], n),
                       "linking_gap_share": _share(tot["linking_gap"], n),
                       "reachable_gap_share": _share(tot["reachable_gap"], n),
                       "no_box_share": _share(tot["no_box"], n),
                       "free_boxes_per_frame": _r(tot["free_boxes"] / max(len(frames), 1), 3)}
    return out


def handoffs(inp, vmax=8.0):
    """Per-link rows (one per hand-off between consecutive tracklets of an
    identity chain), via verify_tracking.link_handoffs."""
    from verify_tracking import link_handoffs
    import pyarrow.parquet as pq
    path = inp.tmp("identity_links.parquet")
    names = pq.read_schema(path).names
    links = pd.read_parquet(path, columns=[c for c in ("identity", "start", "end", "entry_x", "entry_y", "exit_x",
                                                      "exit_y", "stability") if c in names])
    if "stability" not in links.columns:  # --no-stability / older runs
        links["stability"] = np.nan
    rows = []
    for key, info in inp.pm.get("players", {}).items():
        if not info.get("track_ids"):
            continue
        tid = int(info["track_ids"][0])
        seq = links[links["identity"] == tid].sort_values("start")
        for h in link_handoffs(seq, inp.fps, vmax):
            rows.append({"player": key, "team": info.get("team"), "track_id": tid, **h})
    return pd.DataFrame(rows, columns=["player", "team", "track_id", "frame", "gap_s", "dist_m", "speed",
                                       "implausible", "fragile", "stability"])


def identity(inp, T, H, vmax=8.0):
    pm = inp.pm
    if pm is None:
        return unavailable("player_map.json missing")
    out = {"link_stability": pm.get("link_stability"),
           "identified_detection_fraction": pm.get("identified_detection_fraction"),
           "unidentified_tracks": len(pm.get("unidentified_tracks", [])),
           "ignored_tracks": len(pm.get("ignored_tracks", []))}
    if not isinstance(H, pd.DataFrame):
        out["links"] = H if isinstance(H, dict) else unavailable("identity_links.parquet missing")
    else:
        # The anchored (named-player) solve doesn't run the perturbation
        # re-solves, so stability is NaN throughout: "0 fragile" would be false.
        has_stab = bool(np.isfinite(pd.to_numeric(H["stability"], errors="coerce")).any()) if len(H) else False

        def rates(h):
            n = len(h)
            r = {"links": n, "fragile": int(h["fragile"].sum()) if has_stab else None,
                 "fragile_share": _share(h["fragile"].sum(), n) if has_stab else None,
                 "implausible": int(h["implausible"].sum()),
                 "implausible_share": _share(h["implausible"].sum(), n)}
            if not has_stab:
                r["fragile_note"] = "no link stability in identity_links.parquet (anchored solve or --no-stability)"
            return r
        out["links"] = {"vmax_mps": vmax, **rates(H),
                        "per_team": {t: rates(H[H["team"] == t]) for t in TEAMS}}
    if T is not None:
        try:
            from verify_tracking import role_separability
            sep = role_separability(T.ident_det, pm)
            out["role_separability"] = {t: {k: v for k, v in s.items() if k != "role_spread_m"}
                                        for t, s in sep.items()}
        except Exception as e:  # noqa: BLE001 - "if cheaply available"
            out["role_separability"] = {"status": "error", "reason": repr(e)}
    out["anchor_consistency"] = _section(anchor_consistency, inp, T)
    return out


def anchor_consistency(inp, T, min_iou=0.5):
    from identity_anchors import anchors_path, best_box, load_anchors
    path = anchors_path(inp.match_id, inp.config_dir)
    if not path.exists():
        return unavailable(f"{path.name} missing")
    if T is None:
        return unavailable("tracks.parquet or player_map.json missing")
    anchors = [a for a in load_anchors(path) if a.get("box") and a.get("frame") is not None]
    by_player = {}
    for info in T.pm.get("players", {}).values():
        if info.get("team") is not None and info.get("number") is not None:
            by_player[(info["team"], int(info["number"]))] = {int(t) for t in info.get("track_ids", [])}
    frames = {int(a["frame"]) for a in anchors}
    p = T.players[T.players["frame"].isin(frames)]
    p = p[p["x1"].notna().to_numpy()]
    groups = {int(f): g for f, g in p.groupby("frame")}
    res = {"hits": 0, "total": len(anchors), "no_box_iou": 0, "wrong_player": 0, "unknown_player": 0}
    for a in anchors:
        want = by_player.get((a.get("team"), int(a["number"]) if a.get("number") is not None else None))
        if not want:
            res["unknown_player"] += 1
            continue
        g = groups.get(int(a["frame"]))
        i = None if g is None else best_box(g, [float(v) for v in a["box"]], min_iou=min_iou)
        if i is None:
            res["no_box_iou"] += 1
        elif int(g["track_id"].iloc[i]) in want:
            res["hits"] += 1
        else:
            res["wrong_player"] += 1
    res["hit_rate"] = _share(res["hits"], res["total"])
    res["min_iou"] = min_iou
    res["note"] = ("consistency check, NOT held-out ground truth: the anchors constrain the linker "
                   "(track_identities.py), so a miss means the tracks contradict an anchor")
    return res


def possession(inp):
    poss = inp.json(inp.tmp("possession.json"))
    ref = inp.json(inp.cfg("reference.json"))
    ver = inp.json(inp.tmp("verification.json"))
    if poss is None and ver is None:
        return unavailable("possession.json and verification.json missing")
    out = {}
    if poss is None:
        out["ours"] = unavailable("possession.json missing")
    else:
        out["ours"] = {k: poss.get(k) for k in ("team_a_time_pct", "team_b_time_pct", "team_a_pct", "team_b_pct",
                                                "ball_detection_rate", "possession_switches", "confidence")}
        ref_pct = ((ref or {}).get("full_match_team_stats") or {}).get("possession_pct")
        if ref_pct and poss.get("team_a_time_pct") is not None:
            out["reference_full_match_pct"] = ref_pct
            out["team_a_time_pct_abs_error"] = _r(abs(poss["team_a_time_pct"] - ref_pct["team_a"]), 2)
            out["note"] = "ours = tracked window, reference = Opta full match"
        else:
            out["reference_full_match_pct"] = unavailable("no full_match_team_stats.possession_pct in reference")
    if ver is None:
        out["opta_events"] = unavailable("verification.json missing")
    else:
        def frac(s):
            try:
                k, n = (int(x) for x in str(s).split("/"))
            except (TypeError, ValueError):
                return None
            return {"k": k, "n": n, "rate": _share(k, n)}
        out["opta_events"] = {"possession_agree": frac(ver.get("events_possession_agree")),
                              "named_player_nearest_ball": frac(ver.get("events_named_player_nearest_ball")),
                              "named_player_near_ball_at_all": frac(ver.get("events_named_player_near_ball_at_all"))}
    return out


def events(inp):
    ev = inp.json(inp.tmp("events.json"))
    if ev is None:
        return unavailable("events.json missing")
    out = {"events": ev.get("events"), "spells": ev.get("spells"),
           "counts": ev.get("counts")}
    sh = ev.get("opta_shots")
    out["opta_shots"] = ({k: sh.get(k) for k in ("opta_shots", "found", "recall", "team_ok", "detected",
                                                 "unmatched_detections")}
                         if sh else unavailable("no Opta shot scoring in events.json"))
    ps = ev.get("pass_share")
    if ps:
        out["pass_share"] = ps
        out["pass_share_team_a_abs_error"] = _r(abs(ps["ours"]["team_a"] - ps["opta_full_match"]["team_a"]), 3)
    else:
        out["pass_share"] = unavailable("no pass share in events.json")
    return out


def ball(inp, window):
    path = inp.tmp("ball_track.parquet")
    if not path.exists():
        return unavailable("ball_track.parquet missing")
    import pyarrow.parquet as pq
    cols = [c for c in ("frame", "interp") if c in pq.read_schema(path).names]
    b = pd.read_parquet(path, columns=cols)
    if window is None:
        lo, hi = int(b["frame"].min()), int(b["frame"].max())
    else:
        lo, hi = window[:2]
    b = b[b["frame"].between(lo, hi)]
    interp = (b["interp"].astype("boolean").fillna(False).to_numpy(dtype=bool) if "interp" in b
              else np.zeros(len(b), bool))
    det = set(b.loc[~interp, "frame"].tolist())
    filled = set(b.loc[interp, "frame"].tolist()) - det
    n = hi - lo + 1
    return {"window_frames": n, "detected_frames": len(det), "detected_share": _share(len(det), n),
            "interpolated_frames": len(filled), "interpolated_share": _share(len(filled), n),
            "located_share": _share(len(det) + len(filled), n)}


def _steps(T, fps):
    """Per-row speed (m/s) from the previous frame of the same identity
    (NaN when the previous frame is missing), acceleration (m/s^2) from the
    two previous frames, on detected identified rows sorted by track, frame."""
    d = T.ident_det
    tid = d["track_id"].to_numpy()
    fr = d["frame"].to_numpy()
    order = np.lexsort((fr, tid))
    tid, fr = tid[order], fr[order]
    xy = d[["pitch_x", "pitch_y"]].to_numpy(dtype=np.float64)[order]
    ok = np.r_[False, (tid[1:] == tid[:-1]) & (fr[1:] - fr[:-1] == 1)]
    v = np.full((len(fr), 2), np.nan)
    v[1:] = (xy[1:] - xy[:-1]) * fps
    v[~ok] = np.nan
    speed = np.hypot(v[:, 0], v[:, 1])
    acc = np.full(len(fr), np.nan)
    ok2 = np.r_[False, ok[1:] & ok[:-1]]
    acc[1:] = np.hypot(*(v[1:] - v[:-1]).T) * fps
    acc[~ok2] = np.nan
    return order, speed, acc  # order: positions into T.ident_det, sorted by (track_id, frame)


def _jitter_stats(speed, acc):
    s = speed[np.isfinite(speed)]
    a = acc[np.isfinite(acc)]
    if not len(s):
        return {"steps": 0}
    return {"steps": int(len(s)), "speed_p50": _r(np.percentile(s, 50), 3), "speed_p95": _r(np.percentile(s, 95), 3),
            "speed_p99": _r(np.percentile(s, 99), 3), "steps_over_10mps_share": _share(int((s > 10).sum()), len(s), 5),
            "accel_p95": _r(np.percentile(a, 95), 2) if len(a) else None}


def jitter(T, S):
    if not len(T.ident_det):
        return unavailable("no detected identified player rows")
    _, speed, acc = S
    out = {"definition": "frame-to-frame pitch_x/pitch_y steps of detected identified rows (consecutive frames "
                         "only); speed m/s, |accel| m/s^2", **_jitter_stats(speed, acc)}
    return out


def crowding(frames, xy, radius=2.0, budget=4_000_000):
    """Number of OTHER rows within `radius` m on the same frame, per row."""
    n = len(frames)
    out = np.zeros(n, dtype=np.int32)
    if not n:
        return out
    order = np.argsort(frames, kind="stable")
    f = frames[order]
    p = xy[order].astype(np.float32)
    starts = np.flatnonzero(np.r_[True, f[1:] != f[:-1]])
    counts = np.diff(np.r_[starts, n])
    rank = np.arange(n) - np.repeat(starts, counts)
    k0 = 0
    while k0 < len(starts):
        width = int(counts[k0:k0 + 1000].max())
        nf = max(1, min(len(starts) - k0, budget // max(width * width, 1)))
        width = int(counts[k0:k0 + nf].max())
        r0 = starts[k0]
        r1 = starts[k0 + nf] if k0 + nf < len(starts) else n
        pad = np.full((nf, width, 2), np.nan, np.float32)
        fi = np.repeat(np.arange(nf), counts[k0:k0 + nf])
        pad[fi, rank[r0:r1]] = p[r0:r1]
        dd = np.hypot(pad[:, :, None, 0] - pad[:, None, :, 0], pad[:, :, None, 1] - pad[:, None, :, 1])
        near = (dd <= radius).sum(axis=2) - 1  # minus self (NaN rows compare False)
        out[order[r0:r1]] = near[fi, rank[r0:r1]]
        k0 += nf
    return out


def _height_bucket(h):
    """int8 index into HEIGHT_BUCKETS (-1: no box)."""
    out = np.full(len(h), -1, dtype=np.int8)
    for k, (lo, hi, _) in enumerate(HEIGHT_BUCKETS):
        out[(h >= lo) & (h < hi)] = k
    return out


def _crowd_bucket(c):
    """int8 index into CROWD_BUCKETS."""
    return np.minimum(c, 2).astype(np.int8)


def slices(T, S, H):
    """Jitter p95 and fragile / implausible link rates by box height and by
    crowding (other detected players within 2 m). Positional arrays only:
    label lookups on a 9 M-row index cost hundreds of MB."""
    if not len(T.ident_det):
        return unavailable("no detected identified player rows")
    pl = T.players
    crowd = crowding(pl["frame"].to_numpy()[T.det_mask],
                     np.column_stack([pl["pitch_x"].to_numpy()[T.det_mask], pl["pitch_y"].to_numpy()[T.det_mask]]))
    crowd = crowd[T.ident_mask[T.det_mask]]  # -> T.ident_det's rows, in its order
    order, speed, acc = S
    d = T.ident_det
    height = (d["y2"].to_numpy(dtype=np.float64) - d["y1"].to_numpy(dtype=np.float64))[order]
    hb = _height_bucket(height)
    cb = _crowd_bucket(crowd[order])
    del crowd, height
    out = {"definition": "box height = y2 - y1 px; crowding = other detected (non-ignored) players within 2 m "
                         "on the frame; a link is bucketed by the identity's row at the frame it resumes"}
    for name, codes, labels in (("box_height", hb, [b[2] for b in HEIGHT_BUCKETS]),
                                ("crowding", cb, list(CROWD_BUCKETS))):
        out[name] = {}
        for k, lab in enumerate(labels):
            m = codes == k
            js = _jitter_stats(speed[m], acc[m])
            out[name][lab] = {"rows": int(m.sum()), "speed_p95": js.get("speed_p95"),
                              "steps_over_10mps_share": js.get("steps_over_10mps_share")}
    if not isinstance(H, pd.DataFrame) or not len(H):
        out["links"] = unavailable("identity_links.parquet missing or no links")
        return out
    # each link -> the identity's row at the frame it resumes (sorted (track, frame) keys)
    key = d["track_id"].to_numpy().astype(np.int64)[order] << 32 | d["frame"].to_numpy().astype(np.int64)[order]
    q = H["track_id"].to_numpy().astype(np.int64) << 32 | H["frame"].to_numpy().astype(np.int64)
    pos = np.clip(np.searchsorted(key, q), 0, max(len(key) - 1, 0))
    found = key[pos] == q if len(key) else np.zeros(len(q), bool)
    fragile, implausible = H["fragile"].to_numpy(bool), H["implausible"].to_numpy(bool)
    for name, codes, labels in (("box_height", hb, [b[2] for b in HEIGHT_BUCKETS]),
                                ("crowding", cb, list(CROWD_BUCKETS))):
        lc = np.where(found, codes[pos] if len(codes) else -1, -1)
        for k, lab in list(enumerate(labels)) + ([(-1, "no_row")] if (lc == -1).any() else []):
            m = lc == k
            n = int(m.sum())
            out[name].setdefault(lab, {}).update({
                "link_links": n, "link_fragile_share": _share(int(fragile[m].sum()), n),
                "link_implausible_share": _share(int(implausible[m].sum()), n)})
    return out


def interpolation(T, fps, gap_lengths_s=(1, 3, 5), n_per=150, seed=0):
    from interp_gaps import holdout
    if not len(T.ident_det):
        return unavailable("no detected identified player rows")
    d = T.ident_det[["frame", "track_id", "class", "pitch_x", "pitch_y"]].copy()
    d["pitch_x"] = d["pitch_x"].astype(np.float64)
    d["pitch_y"] = d["pitch_y"].astype(np.float64)
    d["class"] = "player"
    t0 = time.time()
    res = holdout(d, fps, gap_lengths_s=gap_lengths_s, n_per=n_per, seed=seed, methods=("linear", "rts"))
    out = {"definition": "interp_gaps.holdout: fully observed stretches of each length hidden and re-filled; "
                         "error = mean distance (m) to the hidden detections per sample",
           "seed": seed, "max_samples_per_length": n_per, "per_gap_s": {}}
    for gs in gap_lengths_s:
        r = res.get(gs)
        if r is None:
            out["per_gap_s"][str(gs)] = unavailable("no fully observed stretch that long")
            continue
        row = {"n": int(len(r["rts"]))}
        for m in ("rts", "linear"):
            row[f"{m}_median_m"] = _r(np.median(r[m]), 3)
            row[f"{m}_p95_m"] = _r(np.percentile(r[m], 95), 3)
        row["rts_fallback_to_linear"] = int(r["fallback"]["rts"])
        out["per_gap_s"][str(gs)] = row
    out["runtime_s"] = round(time.time() - t0, 2)
    return out


def ground_truth(inp, players=None):
    """Scores against the hand-checked labels (issue #78, tools/ground_truth.py). What has no labels
    yet stays a stub saying so."""
    out = {k: dict(GT_STUB) for k in ("detection_pr", "idf1", "hota", "names", "ball", "pitch_position_error",
                                      "pose_pck")}
    if not inp.cfg("ground_truth.json").exists():
        return out
    from ground_truth import score as gt_score
    from pitch_truth import score as pitch_score
    from pose_truth import score_pipeline
    out["pitch_position_error"] = pitch_score(inp.match_id, inp.config_dir) or out["pitch_position_error"]
    out["pose_pck"] = score_pipeline(inp.match_id, inp.mdir.parent, inp.config_dir, tracks=players) or out["pose_pck"]
    r = gt_score(inp.match_id, inp.mdir.parent, inp.config_dir, tracks=players)
    if r is None:
        return out
    t = r["tracking"]
    out["labels"] = {k: r[k] for k in ("split", "frames_done", "frames_total", "clips", "boxes",
                                       "boxes_corrected_by_hand")}
    out["detection_pr"] = r["detection"]
    out["idf1"] = {k: t[k] for k in ("idf1", "idp", "idr")}
    out["hota"] = {k: t[k] for k in ("hota", "deta", "assa")}
    out["names"] = r["names"]
    if r["ball"]:
        out["ball"] = r["ball"]
    return out


def runs_for(out_dir, match_id, label):
    path = Path(out_dir) / match_id / "runs.jsonl"
    recs = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("label") == label:
                recs.append(r)
    if not recs:
        return {"records": [], "summary": unavailable(f"no run records with label '{label}' in {path}")}

    def mx(k):
        v = [r[k] for r in recs if r.get(k) is not None]
        return max(v) if v else None
    return {"records": recs,
            "summary": {"n_runs": len(recs), "wall_s_total": round(sum(r.get("wall_s") or 0 for r in recs), 1),
                        "peak_rss_mb": mx("peak_rss_mb"), "peak_gpu_mb": mx("peak_gpu_mb"),
                        "failed_runs": sum(1 for r in recs if r.get("exit_code") not in (0, None))}}


def _section(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except Exception as e:  # noqa: BLE001 - one bad artifact must not sink the whole score
        return {"status": "error", "reason": f"{type(e).__name__}: {e}"}


def score(match_id, tmp_dir, config_dir, label, out_dir, holdout_n=150):
    """Compute the score dict (pure: reads tmp_dir/config_dir, writes nothing)."""
    t0 = time.time()
    inp = Inputs(match_id, tmp_dir, config_dir)
    if not inp.mdir.is_dir():
        raise SystemExit(f"{inp.mdir} not found")
    window = inp.window()
    T, S, edits_info = None, None, {"present": False, "applied": False}
    missing = None
    if not inp.tmp("tracks.parquet").exists():
        missing = "tracks.parquet missing"
    elif inp.pm is None:
        missing = "player_map.json missing"
    elif window is None:
        missing = "no analysis window (player_map / match config)"
    if missing is None:
        df, edits_info = read_tracks(inp)
        gaps = pd.read_parquet(inp.tmp("gaps.parquet")) if inp.tmp("gaps.parquet").exists() else None
        T = Tracks(df, inp.pm, window[:2], inp.fps, gaps)
        del df
        S = _steps(T, inp.fps)
    # hand-off table (DataFrame), or an unavailable / error dict
    H = (_section(handoffs, inp, 8.0) if inp.pm is not None and inp.tmp("identity_links.parquet").exists()
         else unavailable("identity_links.parquet missing"))

    def need_tracks(fn, *a):
        return unavailable(missing) if T is None else _section(fn, *a)

    out = {
        "schema": 1,
        "match_id": match_id,
        "label": label,
        "provenance": _section(provenance, inp, edits_info, window),
        "coverage": need_tracks(coverage, T),
        "linking_gap": need_tracks(linking_gap, T),
        "identity": _section(identity, inp, T, H),
        "possession": _section(possession, inp),
        "events": _section(events, inp),
        "ball": _section(ball, inp, window),
        "jitter": need_tracks(jitter, T, S),
        "interpolation": need_tracks(interpolation, T, inp.fps, (1, 3, 5), holdout_n),
        "slices": need_tracks(slices, T, S, H),
        "ground_truth": _section(ground_truth, inp, None if T is None else T.players),
        "runs": runs_for(out_dir, match_id, label),
    }
    out["score_runtime_s"] = round(time.time() - t0, 2)
    return out


# --------------------------------------------------------------------------
# Summary / compare
# --------------------------------------------------------------------------
def flatten(d, prefix="", skip=("provenance", "records", "per_player", "definition", "note")):
    """{dotted.key: number} for every numeric leaf (bools and lists skipped)."""
    out = {}
    if not isinstance(d, dict):
        return out
    for k, v in d.items():
        if k in skip:
            continue
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + ".", skip))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = v
    return out


# Which direction is better, first match wins. +1 higher, -1 lower, 0 neutral.
DIRECTIONS = (
    (r"(^|\.)(schema|score_runtime_s|window_frames|player_frames|n|steps|rows|links|total|n_runs|vmax_mps|min_iou|"
     r"seed|max_samples_per_length|runtime_s|events|spells|opta_shots|ignored_tracks)$|opta_shots\.detected$", 0),
    (r"frames_by_status\.|counts\.|missing_by_gap_length|by_kind|reference_full_match_pct|pass_share\.|"
     r"possession\.ours\.|mean_pairwise_m|mean_role_spread_m", 0),
    (r"\.n$|\.k$", 0),
    (r"pose_pck\.(crops|joints|labelled|confident_share)$|pitch_position_error\.(frames|markings|one_px_m)$", 0),
    (r"pitch_position_error\.within_", 1),
    (r"(abs_error|_error|median_error_heights|_m$|unknown|fragile|implausible|unidentified|no_box_iou|wrong_player|unknown_player|"
     r"linking_gap_share|\.linking_gap$|reachable_gap|\.no_box(_share)?$|free_boxes|"
     r"steps_over|accel|speed_p95|speed_p99|unmatched|wall_s|peak_rss|peak_gpu|failed_runs|fallback|"
     r"duel_gaps|gaps\.count|names\.(wrong|unnamed)$|wrong_place|invented_when_hidden)", -1),
    (r"(detected_share|share_by_status\.detected|\.detected$|link_stability|hit_rate|hits|recall|found|team_ok|"
     r"\.(ap50|precision|idf1|idp|idr|hota|deta|assa)$|names\.right|pck\d+|sides_free|"
     r"rate$|separability|identified_detection_fraction|located_share)", 1),
)


def direction(key):
    for pat, d in DIRECTIONS:
        if re.search(pat, key):
            return d
    return 0


def compare(a, b, show_all=False):
    """Rows (metric, A, B, delta, better) over the union of numeric metrics."""
    skip = ("provenance", "records", "definition", "note") + (() if show_all else ("per_player",))
    fa, fb = flatten(a, skip=skip), flatten(b, skip=skip)
    rows = []
    for k in list(fa) + [k for k in fb if k not in fa]:
        va, vb = fa.get(k), fb.get(k)
        delta = None if va is None or vb is None else vb - va
        d = direction(k)
        if delta is None or d == 0 or abs(delta) < 1e-12:
            better = "" if d == 0 or delta is None else "="
        else:
            better = "B" if delta * d > 0 else "A"
        rows.append((k, va, vb, delta, better, {1: "higher", -1: "lower", 0: ""}[d]))
    return rows


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def print_compare(rows, a_name, b_name):
    w = max([len(r[0]) for r in rows] + [6])
    print(f"A = {a_name}\nB = {b_name}")
    print(f"{'metric':<{w}}  {'A':>10}  {'B':>10}  {'delta':>10}  better  (good)")
    for k, va, vb, d, better, good in rows:
        dd = "-" if d is None else (f"{d:+.4g}" if isinstance(d, float) else f"{d:+d}")
        print(f"{k:<{w}}  {_fmt(va):>10}  {_fmt(vb):>10}  {dd:>10}  {better:^6}  {good}")
    na, nb = sum(r[4] == "A" for r in rows), sum(r[4] == "B" for r in rows)
    print(f"\n{nb} metric(s) better in B, {na} better in A")


def summary_lines(res):
    def g(*path):
        d = res
        for p in path:
            if not isinstance(d, dict):
                return None
            d = d.get(p)
        return d

    def st(sec):
        s = res.get(sec)
        return s.get("status") if isinstance(s, dict) and "status" in s else None

    rows = [
        ("coverage: detected share", g("coverage", "detected_share")),
        ("coverage: unknown share", g("coverage", "overall", "share_by_status", "unknown")),
        ("outfield: detected share", g("linking_gap", "outfield", "detected_share")),
        ("outfield: linking gap (#101)", g("linking_gap", "outfield", "linking_gap_share")),
        ("outfield: reachable gap (target < 1%)", g("linking_gap", "outfield", "reachable_gap_share")),
        ("outfield: no box (detector)", g("linking_gap", "outfield", "no_box_share")),
        ("identity: fragile link share", g("identity", "links", "fragile_share")),
        ("identity: implausible hand-offs", g("identity", "links", "implausible")),
        ("identity: unidentified tracks", g("identity", "unidentified_tracks")),
        ("identity: anchor hits", None if not isinstance(g("identity", "anchor_consistency", "hits"), int) else
         f"{g('identity', 'anchor_consistency', 'hits')}/{g('identity', 'anchor_consistency', 'total')}"),
        ("possession: team_a abs error (pp)", g("possession", "team_a_time_pct_abs_error")),
        ("possession: Opta events agree", g("possession", "opta_events", "possession_agree", "rate")),
        ("events: shot recall", g("events", "opta_shots", "recall")),
        ("ball: detected share", g("ball", "detected_share")),
        ("jitter: speed p95 (m/s)", g("jitter", "speed_p95")),
        ("jitter: steps > 10 m/s share", g("jitter", "steps_over_10mps_share")),
        ("interp: 3 s rts median error (m)", g("interpolation", "per_gap_s", "3", "rts_median_m")),
        ("labels: frames done", g("ground_truth", "labels", "frames_done")),
        ("labels: detection recall / precision", None if g("ground_truth", "detection_pr", "recall") is None else
         f"{_fmt(g('ground_truth', 'detection_pr', 'recall'))} / {_fmt(g('ground_truth', 'detection_pr', 'precision'))}"),
        ("labels: HOTA", g("ground_truth", "hota", "hota")),
        ("labels: right name", g("ground_truth", "names", "right")),
        ("labels: ball found", g("ground_truth", "ball", "found")),
        ("labels: pitch position error (m)", g("ground_truth", "pitch_position_error", "median_error_m")),
        ("labels: pose PCK@0.1", g("ground_truth", "pose_pck", "pck10")),
        ("runs: wall s total", g("runs", "summary", "wall_s_total")),
    ]
    lines = [f"{k:<36} {_fmt(v)}" for k, v in rows]
    bad = [f"{sec}: {res[sec].get('reason')}" for sec in res if st(sec) in ("unavailable", "error")]
    return lines, bad


# --------------------------------------------------------------------------
# run: wall time, peak RSS of the process tree, peak GPU memory
# --------------------------------------------------------------------------
def _tree_pids(root):
    """root + all descendants. psutil when installed, else /proc (Linux)."""
    try:
        import psutil
        try:
            p = psutil.Process(root)
            return [root] + [c.pid for c in p.children(recursive=True)]
        except psutil.Error:
            return []
    except ImportError:
        pass
    kids = {}
    try:
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/stat") as f:
                    stat = f.read()
                ppid = int(stat[stat.rfind(")") + 2:].split()[1])
                kids.setdefault(ppid, []).append(int(d))
            except (OSError, ValueError, IndexError):
                continue
    except OSError:
        return [root]
    out, todo = [], [root]
    while todo:
        p = todo.pop()
        out.append(p)
        todo.extend(kids.get(p, []))
    return out


def _rss_bytes(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    try:
        import psutil
        return psutil.Process(pid).memory_info().rss
    except Exception:  # noqa: BLE001
        return 0
    return 0


def gpu_used_mb(pids):
    """Sum of nvidia-smi used_memory (MiB) over `pids`; None if nvidia-smi is
    missing / fails."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    want, total = set(pids), 0
    for line in r.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) in want:
            try:
                total += float(parts[1])
            except ValueError:
                pass
    return total


def run_command(cmd, interval=0.5, gpu_every_s=1.0):
    """Run cmd, sampling the process tree. Returns a record dict (no label)."""
    import resource
    started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd)
    peak_rss, peak_gpu, gpu_ok, last_gpu = 0, None, True, -1e9
    try:
        while True:
            pids = _tree_pids(proc.pid)
            peak_rss = max(peak_rss, sum(_rss_bytes(p) for p in pids))
            now = time.monotonic()
            if gpu_ok and now - last_gpu >= gpu_every_s:
                last_gpu = now
                g = gpu_used_mb(pids)
                if g is None:
                    gpu_ok = False
                else:
                    peak_gpu = max(peak_gpu or 0.0, g)
            if proc.poll() is not None:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()
    wall = time.monotonic() - t0
    child_max = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss  # KiB on Linux: largest single child
    return {"command": list(cmd), "started": started, "wall_s": round(wall, 2), "exit_code": proc.returncode,
            "peak_rss_mb": round(max(peak_rss, child_max * 1024) / 2 ** 20, 1),
            "peak_rss_single_process_mb": round(child_max / 1024, 1),
            "peak_gpu_mb": peak_gpu, "gpu": "nvidia-smi" if gpu_ok else "unavailable (nvidia-smi missing or failed)",
            "sample_interval_s": interval}


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def safe_label(label):
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_")
    if not s:
        raise SystemExit("--label must contain letters or digits")
    return s


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score a match's artifacts (read-only) -> benchmarks/<id>/<date>_<label>.json")
    s.add_argument("--match-id", required=True)
    s.add_argument("--label", required=True)
    s.add_argument("--tmp-dir", default=".tmp")
    s.add_argument("--config-dir", default="config")
    s.add_argument("--out-dir", default="benchmarks")
    s.add_argument("--holdout-n", type=int, default=150, help="Interpolation hold-out samples per gap length")
    c = sub.add_parser("compare", help="metric-by-metric deltas of two score JSONs")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--all", action="store_true", help="Include per-player rows")
    r = sub.add_parser("run", help="run a command and record wall time / peak RSS / peak GPU memory")
    r.add_argument("--label", required=True)
    r.add_argument("--match-id", required=True)
    r.add_argument("--out-dir", default="benchmarks")
    r.add_argument("command", nargs=argparse.REMAINDER, help="-- <command...>")
    a = ap.parse_args(argv)

    if a.cmd == "score":
        label = safe_label(a.label)
        res = score(a.match_id, a.tmp_dir, a.config_dir, label, a.out_dir, holdout_n=a.holdout_n)
        out = Path(a.out_dir) / a.match_id / f"{dt.date.today():%Y%m%d}_{label}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
        lines, bad = summary_lines(res)
        print(f"[{a.match_id}] benchmark '{label}' ({res['score_runtime_s']} s)")
        print("\n".join("  " + ln for ln in lines))
        for b in bad:
            print(f"  ! {b}")
        print(f"Wrote {out}")
        return 0
    if a.cmd == "compare":
        A, B = _read_json(a.a), _read_json(a.b)
        print_compare(compare(A, B, show_all=a.all), a.a, a.b)
        return 0
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        raise SystemExit("run: give the command after --, e.g. run --label x --match-id m -- python tools/foo.py")
    label = safe_label(a.label)
    rec = {"label": label, "match_id": a.match_id, "git_commit": _git_commit(), "host": platform.node(),
           **run_command(cmd)}
    path = Path(a.out_dir) / a.match_id / "runs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[{label}] exit {rec['exit_code']}, {rec['wall_s']} s, peak RSS {rec['peak_rss_mb']} MB, "
          f"peak GPU {rec['peak_gpu_mb'] if rec['peak_gpu_mb'] is not None else '-'} MB -> {path}")
    return rec["exit_code"] if isinstance(rec["exit_code"], int) and rec["exit_code"] >= 0 else 1


if __name__ == "__main__":
    sys.exit(main())
