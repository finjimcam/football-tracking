import math

import numpy as np
import pandas as pd

import _pitch as P
from calibration_report import compare_runs, probe_grid, report, runs_of

PP = (640.0, 360.0)
C, ROLL = np.array([52.5, 120.8, -33.8]), math.radians(-0.65)
FPS = 25.0


def homographies(views):
    """image->pitch H for each (pan, tilt, f) view."""
    out = []
    for pan, tilt, f in views:
        Hi = np.linalg.inv(P.world_to_image_h(C, ROLL, pan, tilt, f, PP))
        out.append(Hi / Hi[2, 2])
    return np.array(out)


def smooth_pan(n, jitter_deg=0.0, seed=0):
    """A slow pan across the pitch, optionally with per-frame shake."""
    rng = np.random.default_rng(seed)
    pan = np.radians(np.linspace(-12, 12, n)) + np.radians(jitter_deg) * rng.standard_normal(n)
    return [(p, math.radians(22.0), 1600.0) for p in pan]


def npz_of(views, status=None, frac2=0.7, n_pts=400, start=100):
    n = len(views)
    return {"frames": np.arange(start, start + n), "H": homographies(views),
            "status": np.zeros(n, np.int8) if status is None else status,
            "frac2": np.full(n, frac2, np.float32), "n_pts": np.full(n, n_pts, np.int32)}


def players_on_pitch(npz, n_players=20, seed=1):
    """Team-kit feet at pitch spots that this calibration sees, in image px."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, f in enumerate(npz["frames"]):
        Hw = np.linalg.inv(npz["H"][k])
        pts = np.column_stack([rng.uniform(30, 75, n_players), rng.uniform(10, 58, n_players)])
        img, _ = P.project(Hw, pts)
        for i, (x, y) in enumerate(img):
            rows.append({"frame": int(f), "kit": "team_a" if i % 2 else "team_b", "foot_x": x, "foot_y": y,
                         "interp": False})
    return pd.DataFrame(rows)


def reproject(tracks, npz):
    k = tracks["frame"].to_numpy() - npz["frames"][0]
    pts = np.column_stack([tracks["foot_x"], tracks["foot_y"], np.ones(len(tracks))])
    p = np.einsum("nij,nj->ni", npz["H"][k], pts)
    return tracks.assign(pitch_x=p[:, 0] / p[:, 2], pitch_y=p[:, 1] / p[:, 2])


def test_a_smooth_pan_has_no_jitter_jumps_or_alarms():
    npz = npz_of(smooth_pan(300))
    tracks = reproject(players_on_pitch(npz), npz)
    out, per_min, _ = report(npz, FPS, 1280, 720, tracks)
    assert out["jitter_m"]["p99"] < 0.02
    assert out["jumps"] == []
    assert out["players"]["offpitch_share"] == 0.0
    assert out["alarms"] == [] and out["verdict"] == "ok"


def test_camera_shake_shows_up_as_jitter_in_metres():
    out, _, _ = report(npz_of(smooth_pan(300, jitter_deg=0.15)), FPS, 1280, 720)
    assert out["jitter_m"]["p50"] > 0.1
    assert out["jitter_m"]["p95"] > 0.2


def test_a_snap_to_the_wrong_view_is_a_jump():
    views = smooth_pan(200)
    views[120:] = [(p + math.radians(3.0), t, f) for p, t, f in views[120:]]
    out, _, _ = report(npz_of(views), FPS, 1280, 720)
    assert [j["frame"] for j in out["jumps"]] == [220]


def test_a_wrong_view_with_good_line_agreement_is_caught_by_the_players():
    """The Korea 2nd-half failure: the first search locked onto a view far off in pan
    and the line snap kept agreeing with a few points; players land off the pitch."""
    good = npz_of(smooth_pan(150))
    tracks = players_on_pitch(good)
    wrong_views = [(p + math.radians(45), t, f) for p, t, f in smooth_pan(150)]
    wrong = npz_of(wrong_views, frac2=0.9, n_pts=30)
    out, _, _ = report(wrong, FPS, 1280, 720, reproject(tracks, wrong))
    assert out["players"]["offpitch_share"] > 0.5
    assert any("off the pitch" in w for a in out["alarms"] for w in a["why"])
    assert out["weak_share"] == 1.0  # n_pts below FEW_PTS though frac2 is high
    common, d = compare_runs(wrong, good, probe_grid(1280, 720))
    assert len(common) == 150 and np.median(d) > 5


def test_runs_of_respects_frame_gaps_between_periods():
    frames = np.array([1, 2, 3, 10, 11, 12])
    assert runs_of(np.array([0, 1, 1, 1, 1, 0], bool), frames) == [(2, 3, 2), (10, 11, 2)]
    assert runs_of(np.zeros(6, bool), frames) == []
