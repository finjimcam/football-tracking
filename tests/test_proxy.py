"""Issue #20: the small copy of the match video: same frame times, a keyframe a second, never stale."""
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
av = pytest.importorskip("av")

import make_proxy as MP  # noqa: E402

MID, FPS, N = "m_12345678", Fraction(30000, 1001), 150


@pytest.fixture
def root(tmp_path):
    """A 5 s 1280x720 video with sound and one keyframe, ingested as MID."""
    (tmp_path / "videos").mkdir()
    (tmp_path / "config").mkdir()
    mdir = tmp_path / ".tmp" / MID
    mdir.mkdir(parents=True)
    video = tmp_path / "videos" / "m.mp4"
    with av.open(str(video), "w") as c:
        v = c.add_stream("libx264", rate=FPS)
        v.width, v.height, v.pix_fmt, v.options = 1280, 720, "yuv420p", {"g": "600", "preset": "ultrafast"}
        a = c.add_stream("aac", rate=44100)
        a.layout = "mono"
        for i in range(N):
            c.mux(v.encode(av.VideoFrame.from_ndarray(np.full((720, 1280, 3), i, np.uint8), format="bgr24")))
        for k in range(5 * 44100 // 1024):
            f = av.AudioFrame.from_ndarray(np.zeros((1, 1024), np.float32), format="fltp", layout="mono")
            f.sample_rate, f.pts = 44100, k * 1024
            c.mux(a.encode(f))
        c.mux(v.encode())
        c.mux(a.encode())
    (mdir / "meta.json").write_text(json.dumps({
        "match_id": MID, "video": str(video), "fps": float(FPS), "frame_count": N,
        "duration_s": round(N / float(FPS), 2), "width": 1280, "height": 720, "config": {}}))
    return tmp_path


def run(root, *args):
    return subprocess.run([sys.executable, str(ROOT / "tools" / "make_proxy.py"), "--match-id", MID, *args],
                          cwd=root, capture_output=True, text=True)


def frames(path):
    with av.open(str(path)) as c:
        return [(round(float(f.pts * f.time_base), 4), bool(f.key_frame), f.width, f.height, f.to_ndarray(format="gray").mean())
                for f in c.decode(video=0)]


def test_copy_keeps_every_frame_time_and_the_sound(root):
    r = run(root)
    assert r.returncode == 0, r.stderr
    a, b = frames(root / "videos" / "m.mp4"), frames(root / ".tmp" / MID / "proxy.mp4")
    assert [f[0] for f in a] == [f[0] for f in b] and len(b) == N
    assert max(abs(x[4] - y[4]) for x, y in zip(a, b)) < 4  # the same picture at the same time
    assert b[0][2:4] == (960, 540)
    keys = [i for i, f in enumerate(b) if f[1]]
    assert max(np.diff(keys + [N])) <= 30
    with av.open(str(root / ".tmp" / MID / "proxy.mp4")) as c:
        assert abs(float(c.streams.audio[0].duration * c.streams.audio[0].time_base) - 5) < 0.2
    assert not list((root / ".tmp" / MID).glob("*.part*"))


def test_cancel_leaves_no_half_made_file(root):
    mdir = root / ".tmp" / MID
    (mdir / "proxy.mp4").write_bytes(b"old")
    p = subprocess.Popen([sys.executable, "-u", str(ROOT / "tools" / "make_proxy.py"), "--match-id", MID, "--crf", "1",
                          "--height", "1080"], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert "PROGRESS" in p.stdout.readline()  # encoding has started
    p.terminate()
    p.communicate(timeout=20)
    assert p.returncode != 0
    assert (mdir / "proxy.mp4").read_bytes() == b"old" and not list(mdir.glob("*.part*"))


@pytest.mark.parametrize("src, h, want", [((1920, 1080), 540, (960, 540)), ((640, 360), 540, (640, 360)),
                                          ((1280, 720), 361, (640, 360)), ((854, 480), 240, (428, 240))])
def test_size_is_even_and_never_upscaled(src, h, want):
    assert MP.proxy_size(*src, h) == want


def test_refuses_when_the_disk_is_nearly_full(root, monkeypatch):
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["make_proxy.py", "--match-id", MID])
    monkeypatch.setattr(MP.shutil, "disk_usage", lambda p: type("U", (), {"free": 1e9}))
    with pytest.raises(SystemExit, match="Not enough space"):
        MP.main()
    assert not (root / ".tmp" / MID / "proxy.mp4").exists()


def test_app_serves_the_copy_only_while_it_matches_the_video(root):
    from fastapi.testclient import TestClient

    from app.jobs import JobRunner
    from app.server import create_app
    client = TestClient(create_app(root, runner=JobRunner(root, nice_heavy=False)))
    url = f"/api/matches/{MID}"
    assert client.get(url).json()["proxy"] is None
    assert client.get(url).json()["stages"]["proxy"]["state"] == "ready"
    assert client.get(url + "/video?proxy=1").status_code == 404
    assert run(root).returncode == 0
    m = client.get(url).json()
    assert m["proxy"] and m["stages"]["proxy"]["state"] == "done"
    small = client.get(f"{url}/video?proxy={m['proxy']}").content
    assert small == (root / ".tmp" / MID / "proxy.mp4").read_bytes()
    video = root / "videos" / "m.mp4"
    assert client.get(url + "/video").content == video.read_bytes()  # the default is still the original
    assert client.get(url + "/video?proxy=1").status_code == 404  # a page still on an older copy
    os.utime(video, (1, 1))
    changed = client.get(url).json()
    assert changed["proxy"] is None and changed["stages"]["proxy"]["state"] == "stale"
    assert client.get(f"{url}/video?proxy={m['proxy']}").status_code == 404
