"""Lines and player highlights drawn on a clip from the Lines tab's Clips panel
(issue #58), and the small preview videos the panel plays.

A clip's marks are "slots", as in the phase line picker (cut_phase_clips.py):
one slot follows one player through the clip from the frames where the analyst
tapped him (anchors), with the same chain follower and gap filling.

    line "back"  back line, in the player's team colour
    line "mid"   midfield line, white
    line "hl"    highlighted player: a ring and his name

Saved in config/<id>_clips_marks.json:

    {"clips": {"<clip id>": {
        "slots": [{"line": "hl", "anchors": [[frame, track_id], ...], "from": frame, "to": frame}],
        "pauses": [{"at": frame, "s": 3.0}],
        "zooms": [{"from": frame, "to": frame, "box": [cx, cy, w], "follow": slot index | null}]}}}

Effects (issue #66), all optional so older files load unchanged:
    "from" / "to"  a mark is only drawn on these frames (missing: the whole clip)
    pauses         the export holds frame "at" for "s" seconds; marks that start on that
                   frame appear REVEAL_S into the hold ("stop, then show the line")
    zooms          crop to a 16:9 box (centre cx, cy and width w, in track pixels, like the
                   marks) for frames from..to, easing in and out over EASE_S; "follow"
                   re-centres the box on that mark's player every frame

export_clips.py draws them into the exported MP4s; app/clips.py serves them.
"""
import json
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from _common import CONFIG_DIR, match_dir
from cut_phase_clips import build_chains, chains_by_frame, index_rows, norm_anchors
from gap_status import observed

LINES = ("back", "mid", "hl")
HL_COLOR = (77, 216, 255)  # BGR of #FFD84D, the app's accent
EASE_S = 0.5         # zoom in / out over this long
REVEAL_S = 0.5       # marks starting on a pause frame appear this far into the hold
FOLLOW_HALF = 7      # a followed zoom centres on the player's mean position over +-7 frames
FOLLOW_LIFT = 80     # ... this far above his feet (track pixels), so the view is on his body
MAX_PAUSE_S = 30.0
MIN_ZOOM_W = 120     # narrowest zoom box (track pixels)


def marks_path(match_id, config_dir=CONFIG_DIR):
    return Path(config_dir) / f"{match_id}_clips_marks.json"


EMPTY = {"slots": [], "pauses": [], "zooms": []}


def load_effects(path):
    """{clip_id: {"slots": [...], "pauses": [...], "zooms": [...]}} (missing file -> {})."""
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        clips = json.load(f).get("clips", {})
    return {k: {n: list(v.get(n) or []) for n in EMPTY} for k, v in clips.items()}


def load_marks(path):
    """{clip_id: [slot, ...]} (missing file -> {})."""
    return {k: v["slots"] for k, v in load_effects(path).items()}


def save_effects(path, effects):
    """effects: {clip_id: {"slots", "pauses", "zooms"}}; clips with nothing on them are left out,
    and so are empty pause / zoom lists (older readers see the same file as before)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    for k, v in sorted(effects.items()):
        e = {n: list(v.get(n) or []) for n in EMPTY}
        if any(e.values()):
            out[k] = {n: x for n, x in e.items() if x or n == "slots"}
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"clips": out}, f, indent=1)
    tmp.replace(path)


def save_marks(path, marks):
    """Replace the slots of each clip in `marks`, keeping its pauses and zooms."""
    eff = load_effects(path)
    for k, slots in marks.items():
        eff.setdefault(k, {n: [] for n in EMPTY})["slots"] = slots
    save_effects(path, eff)


def _frame_range(v, lo, hi):
    """(from, to) clamped to lo..hi; None when it covers the whole clip (or isn't set)."""
    a, b = v.get("from"), v.get("to")
    if a is None and b is None:
        return None
    a = lo if a is None else min(max(int(a), lo), hi)
    b = hi if b is None else min(max(int(b), lo), hi)
    if b < a:
        a, b = b, a
    return None if (a, b) == (lo, hi) else (a, b)


def clean_slots(slots, lo=None, hi=None):
    """Checked slots. A slot's from / to are kept; with the clip's lo / hi they are clamped to
    it, and dropped when they cover the whole clip."""
    out = []
    for sl in slots or []:
        if sl.get("line") not in LINES:
            raise ValueError("slot line must be back, mid or hl")
        anchors = norm_anchors(sl.get("anchors", []))
        if not anchors:
            raise ValueError("every slot needs an anchor")
        o = {"line": sl["line"], "anchors": anchors}
        if lo is None:
            o.update({k: int(sl[k]) for k in ("from", "to") if sl.get(k) is not None})
        else:
            r = _frame_range(sl, lo, hi)
            if r:
                o["from"], o["to"] = r
        out.append(o)
    return out


def clean_pauses(pauses, lo, hi):
    """One pause per frame, inside the clip, 0.2-30 s, in frame order."""
    out = {}
    for p in pauses or []:
        at = int(p["at"])
        if not lo <= at <= hi:
            raise ValueError("A pause must be inside the clip")
        s = float(p.get("s", 3.0))
        if not 0.2 <= s <= MAX_PAUSE_S:
            raise ValueError(f"A pause lasts 0.2 to {MAX_PAUSE_S:.0f} seconds")
        out[at] = {"at": at, "s": round(s, 2)}
    return [out[k] for k in sorted(out)]


def fit_box(cx, cy, w, width, height):
    """A 16:9 (the video's shape) box of width w centred as near (cx, cy) as stays on screen."""
    w = min(max(float(w), MIN_ZOOM_W), width)
    h = w * height / width
    return min(max(float(cx), w / 2), width - w / 2), min(max(float(cy), h / 2), height - h / 2), w


def clean_zooms(zooms, lo, hi, n_slots, width, height):
    out = []
    for z in zooms or []:
        r = _frame_range(z, lo, hi) or (lo, hi)
        if r[1] - r[0] < 2:
            raise ValueError("A zoom needs at least a few frames")
        cx, cy, w = fit_box(*z["box"], width, height)
        fol = z.get("follow")
        fol = int(fol) if fol is not None and 0 <= int(fol) < n_slots else None
        out.append({"from": r[0], "to": r[1], "box": [round(cx, 1), round(cy, 1), round(w, 1)], "follow": fol})
    return sorted(out, key=lambda z: z["from"])


def slot_on(slot, f):
    """Is this mark drawn on frame f?"""
    a, b = slot.get("from"), slot.get("to")
    return (a is None or f >= a) and (b is None or f <= b)


def smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def follow_centres(chain, a, b, default):
    """{frame: (x, y)} for frames a..b: the followed player's mean foot position over
    +-FOLLOW_HALF frames, FOLLOW_LIFT above his feet, held where he isn't seen. The Clips panel
    (clips.js followCentres) does the same so the preview matches."""
    pts = (chain or {}).get("pts", {})
    out, last = {}, None
    for f in range(a, b + 1):
        xs = [(p[3], p[4]) for g in range(f - FOLLOW_HALF, f + FOLLOW_HALF + 1) if (p := pts.get(g))]
        if xs:
            last = (sum(x for x, _ in xs) / len(xs), sum(y for _, y in xs) / len(xs) - FOLLOW_LIFT)
        out[f] = last
    first = next((v for v in out.values() if v), default)
    return {f: (v or first) for f, v in out.items()}


def zoom_box(zoom, f, fps, width, height, centre=None):
    """(x0, y0, w, h) of the view on frame f under this zoom (the full frame outside it), easing
    from the full frame to the box over EASE_S at each end. centre: a followed player's (x, y)
    on f, in place of the box's own. Same as clips.js zoomBox."""
    a, b = zoom["from"], zoom["to"]
    if not a <= f <= b:
        return 0.0, 0.0, float(width), float(height)
    ease = max(1.0, min(EASE_S * fps, (b - a) / 2))
    t = smoothstep(min((f - a) / ease, (b - f) / ease))
    cx, cy, w = zoom["box"]
    if centre:
        cx, cy = centre
    cx, cy, w = fit_box(cx, cy, w, width, height)
    vw = width + (w - width) * t
    vh = vw * height / width
    x = width / 2 + (cx - width / 2) * t - vw / 2
    y = height / 2 + (cy - height / 2) * t - vh / 2
    return min(max(x, 0.0), width - vw), min(max(y, 0.0), height - vh), vw, vh


def view_at(zooms, f, fps, width, height, centres=None):
    """The view on frame f: the first zoom covering it, else the full frame. centres:
    {zoom index: {frame: (x, y)}} for followed zooms."""
    for i, z in enumerate(zooms or []):
        if z["from"] <= f <= z["to"]:
            return zoom_box(z, f, fps, width, height, (centres or {}).get(i, {}).get(f))
    return 0.0, 0.0, float(width), float(height)


def zoom_frame(frame, box):
    """Crop the frame to box (x0, y0, w, h in the frame's own pixels) and scale it back up."""
    x0, y0, w, h = box
    H, W = frame.shape[:2]
    if w >= W - 0.5:
        return frame
    M = np.float32([[W / w, 0, -x0 * W / w], [0, H / h, -y0 * H / h]])
    return cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def zoom_items(items, box, scale, frame_w):
    """Marks moved into a zoomed view: (items, scale) for draw_marks, which draws at
    position * scale. box is in frame pixels."""
    x0, y0, w, _h = box
    k = frame_w / w
    return [(ln, fx - x0 / scale, fy - y0 / scale, py, tid, st, ci) for ln, fx, fy, py, tid, st, ci in items], scale * k


def timeline(a, b, pauses, fps):
    """The exported frames in order: [(source frame, hold)], hold 0 for the frame itself and
    1, 2, ... for its repeats while paused on it."""
    hold = {p["at"]: int(round(p["s"] * fps)) for p in pauses or [] if a <= p["at"] <= b}
    out = []
    for f in range(a, b + 1):
        out.append((f, 0))
        out.extend((f, i) for i in range(1, hold.get(f, 0) + 1))
    return out


def pause_seconds(pauses, a, b):
    """Seconds of pauses inside frames a..b."""
    return sum(p["s"] for p in pauses or [] if a <= p["at"] <= b)


def clip_rows(match_id, tmp_dir, config_dir, start, end, fps):
    """{frame: DataFrame} of every detected player (both teams) between start and end, with the
    Tracking tab's hand fixes applied."""
    from track_edits import apply_to

    path = match_dir(match_id, tmp_dir) / "tracks.parquet"
    t = pd.read_parquet(path, filters=[("frame", ">=", int(start)), ("frame", "<=", int(end))])
    t = apply_to(t, match_id, config_dir, fps, quiet=True)
    t = observed(t[t["class"] == "player"])
    t = t[t["pitch_x"].notna()]
    return {int(f): g for f, g in t.groupby("frame")}


def chains(rows_by_frame, slots, start, end, fps, H_at):
    return build_chains(index_rows(rows_by_frame), slots, start, end, fps, H_at)


def hex_bgr(h, default=(221, 171, 108)):
    try:
        h = h.lstrip("#")
        return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)
    except (AttributeError, ValueError, IndexError):
        return default


def draw_marks(canvas, items, labels, line_colors, scale=1.0):
    """items: chains_by_frame()[frame] = [(line, foot_x, foot_y, pitch_y, tid, status)], with
    chain index appended by marks_by_frame(); labels: {chain index: name}; line_colors:
    {chain index: BGR}. Back / midfield lines are joined across the pitch (sorted by pitch y)."""
    by_line = {}
    for line, fx, fy, py, _tid, status, ci in items:
        x, y = int(fx * scale), int(fy * scale)
        thick = 1 if status == "filled" else 2
        if line == "hl":
            cv2.ellipse(canvas, (x, y), (int(20 * scale) + 4, int(7 * scale) + 2), 0, 0, 360, HL_COLOR, thick + 1,
                        cv2.LINE_AA)
            name = labels.get(ci)
            if name:
                fs = 0.6 * max(scale, 0.6)
                (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
                ty = max(th + 4, y - int(90 * scale))
                cv2.rectangle(canvas, (x - tw // 2 - 5, ty - th - 5), (x + tw // 2 + 5, ty + 5), (20, 20, 20), -1)
                cv2.putText(canvas, name, (x - tw // 2, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, HL_COLOR, 2, cv2.LINE_AA)
            continue
        c = line_colors.get(ci, (255, 255, 255))
        cv2.ellipse(canvas, (x, y), (int(14 * scale) + 2, int(5 * scale) + 1), 0, -35, 235, c, thick, cv2.LINE_AA)
        by_line.setdefault((line, c), []).append((py, x, y))
    for (_line, c), pts in by_line.items():
        if len(pts) >= 2:
            arr = np.array([[x, y] for _, x, y in sorted(pts)], np.int32)
            cv2.polylines(canvas, [arr], False, c, max(2, int(3 * scale)), cv2.LINE_AA)


def marks_by_frame(chain_list):
    """{frame: [(line, fx, fy, py, tid, status, chain index)]}"""
    out = {}
    for ci, ch in enumerate(chain_list):
        for f, items in chains_by_frame([ch]).items():
            out.setdefault(f, []).extend(it + (ci,) for it in items)
    return out


def slot_labels(slots, names):
    """{chain index: player name} from each slot's first anchor's track."""
    out = {}
    for i, sl in enumerate(slots):
        n = names.get(int(sl["anchors"][0][1]))
        if n:
            out[i] = n
    return out


def slot_colors(slots, team_of, colors):
    """{chain index: BGR}: back line in the team colour of its player, midfield white."""
    out = {}
    for i, sl in enumerate(slots):
        if sl["line"] == "back":
            team = team_of.get(int(sl["anchors"][0][1]))
            out[i] = hex_bgr((colors or {}).get(team) or ("#6CABDD" if team != "team_b" else "#F0F0F0"))
        else:
            out[i] = (255, 255, 255)
    return out


def make_preview(video, start, end, fps, out, width=1280, crf=28):
    """A small H.264 MP4 of frames start..end for the browser: short keyframe interval (quick
    seeking), moov atom up front (plays while it downloads). Decoded, scaled and encoded by PyAV
    without a round trip through numpy (~3x faster than via OpenCV)."""
    import av

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.mp4")
    src = av.open(str(video))
    vs = src.streams.video[0]
    vs.thread_type = "AUTO"
    w = min(int(width), vs.codec_context.width) // 2 * 2
    h = int(round(vs.codec_context.height * w / vs.codec_context.width)) // 2 * 2
    tb = float(vs.time_base)
    t0 = float(vs.start_time or 0) * tb
    rate = Fraction(fps).limit_denominator(1000)
    box = av.open(str(tmp), "w", options={"movflags": "faststart"})
    st = box.add_stream("libx264", rate=rate)
    st.width, st.height, st.pix_fmt = w, h, "yuv420p"
    st.options = {"crf": str(crf), "preset": "ultrafast", "g": "15", "tune": "fastdecode"}
    src.seek(int((t0 + start / fps - 1.0) / tb), stream=vs, backward=True)  # keyframe before start
    n = 0
    for fr in src.decode(vs):
        if fr.pts is None:
            continue
        idx = int(round((fr.pts * tb - t0) * fps))
        if idx < start:
            continue
        if idx > end:
            break
        o = fr.reformat(width=w, height=h, format="yuv420p")
        o.pts = n
        o.time_base = 1 / rate
        for pkt in st.encode(o):
            box.mux(pkt)
        n += 1
    for pkt in st.encode():
        box.mux(pkt)
    box.close()
    src.close()
    tmp.replace(out)
    return n
