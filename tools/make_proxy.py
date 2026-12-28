"""Make a small copy of the match video that is quick to skip around in (issue #20):
.tmp/<match_id>/proxy.mp4, played by the Code tab. Everything else (tracking, exports,
the Edit tab) keeps using the original.

A match file has a keyframe only every 6-9 s, and a browser has to decode from the last
one to show the moment you jump to. The copy has one every second and is at most --height
pixels high. Every frame keeps its original timestamp and the sound is copied as it is, so
times tagged on the copy are right on the original.

    python tools/make_proxy.py --match-id <match_id> [--height 540] [--crf 27]

It is written next to its final name and swapped in when complete. proxy.json records which
source file it came from; the app ignores the copy if the source has changed since.
"""
import argparse
import shutil
import signal
import sys
from fractions import Fraction
from pathlib import Path

from _common import Progress, load_meta, match_dir, write_json

KEYFRAME_S = 1.0
MIN_FREE_GB = 2.0      # left on the disk afterwards
EST_MBIT_S = 1.5       # generous for 540p (Korea v Czechia: 0.9); only used for the space check


def source_stamp(video):
    st = Path(video).stat()
    return {"name": Path(video).name, "size": st.st_size, "mtime": int(st.st_mtime)}


def proxy_size(width, height, max_height):
    """Even dimensions at most max_height high; never larger than the source."""
    h = max(2, min(int(height), int(max_height)) // 2 * 2)
    return max(2, round(width * h / height / 2) * 2), h


def make_proxy(video, out, height=540, crf=27, on_frame=None, limit_s=None):
    """Returns the number of frames written."""
    import av

    n = 0
    with av.open(str(video)) as src, av.open(str(out), "w", format="mp4", options={"movflags": "+faststart"}) as dst:
        vin = src.streams.video[0]
        vin.thread_type = "AUTO"
        rate = vin.average_rate or Fraction(25)
        vout = dst.add_stream("libx264", rate=rate)
        vout.width, vout.height = proxy_size(vin.codec_context.width, vin.codec_context.height, height)
        vout.pix_fmt = "yuv420p"
        vout.time_base = vout.codec_context.time_base = vin.time_base
        if vin.sample_aspect_ratio:
            vout.codec_context.sample_aspect_ratio = vin.sample_aspect_ratio
        gop = str(max(1, round(float(rate) * KEYFRAME_S)))
        vout.options = {"preset": "veryfast", "crf": str(crf), "g": gop, "keyint_min": gop,
                        "sc_threshold": "0", "bf": "0"}
        ain = src.streams.audio[0] if src.streams.audio else None
        # MP4 can't hold every sound format; the copy is then silent rather than failing
        aout = dst.add_stream_from_template(ain) if ain is not None and ain.codec_context.name in ("aac", "mp3") else None
        last = None
        for pkt in src.demux(*(s for s in (vin, ain if aout else None) if s is not None)):
            if limit_s and pkt.pts is not None and pkt.pts * pkt.time_base > limit_s:
                break
            if pkt.stream.type == "audio":
                if pkt.dts is not None:
                    pkt.stream = aout
                    dst.mux(pkt)
                continue
            for frame in pkt.decode():
                if frame.pts is None or (last is not None and frame.pts <= last):
                    continue  # broken timestamp: the encoder refuses it
                if last is None and getattr(frame, "rotation", 0):
                    raise SystemExit("This video is stored rotated, which the copy would lose: use the original")
                last = frame.pts
                small = frame.reformat(vout.width, vout.height, "yuv420p")
                small.pts, small.time_base, small.pict_type = frame.pts, frame.time_base, 0
                dst.mux(vout.encode(small))
                n += 1
                if on_frame:
                    on_frame(n)
        dst.mux(vout.encode())
    if not n:
        raise SystemExit(f"No frames could be read from {video}")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match-id", required=True)
    ap.add_argument("--height", type=int, default=540, help="At most this many pixels high")
    ap.add_argument("--crf", type=int, default=27, help="Higher is smaller and rougher")
    ap.add_argument("--tmp-dir", default=".tmp")
    a = ap.parse_args()
    if not 180 <= a.height <= 1080:
        raise SystemExit("--height must be between 180 and 1080")

    meta = load_meta(a.match_id, a.tmp_dir)
    video = Path(meta["video"])
    if not video.exists():
        raise SystemExit(f"Video not found: {video}")
    mdir = match_dir(a.match_id, a.tmp_dir)
    need = meta["duration_s"] * EST_MBIT_S / 8 / 1000
    free = shutil.disk_usage(mdir).free / 1e9
    if free - need < MIN_FREE_GB:
        raise SystemExit(f"Not enough space: {free:.1f} GB free, the copy may need {need:.1f} GB "
                         f"and {MIN_FREE_GB:.0f} GB has to stay free")
    out, part = mdir / "proxy.mp4", mdir / "proxy.part.mp4"
    stamp = source_stamp(video)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("Cancelled"))  # Cancel in the app: clean up below
    part.unlink(missing_ok=True)  # left by a run that was killed
    prog = Progress(meta["frame_count"], "making the smooth copy")
    try:
        n = make_proxy(video, part, a.height, a.crf, prog.update)
        (mdir / "proxy.json").unlink(missing_ok=True)  # never a new stamp on an old copy
        part.replace(out)
        write_json(mdir / "proxy.json", {"source": stamp, "height": a.height, "frames": n})
    finally:
        part.unlink(missing_ok=True)
    prog.done()
    print(f"Wrote {out}: {n} frames, {out.stat().st_size / 1e6:.0f} MB (original {video.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
