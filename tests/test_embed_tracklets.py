"""Issue #82: appearance embeddings per tracklet and the re-ID cost in the
anchored linker. No torch: the hsv embedder stands in for the network."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import embed_tracklets as ET  # noqa: E402
import track_identities as T  # noqa: E402


def _rows():
    rows = []
    for f in range(60):
        rows.append((f, 1, 10, 10, 30, 60))      # 60 rows, 50 px tall
        if f < 10:
            rows.append((f, 2, 100, 10, 120, 60))  # too short (10 rows)
        rows.append((f, 3, 200, 10, 210, 20))    # 10 px tall: below min height
    return pd.DataFrame(rows, columns=["frame", "tracklet", "x1", "y1", "x2", "y2"])


def test_pick_crops_spreads_over_the_tracklet_and_skips_short_and_tiny():
    picks = ET.pick_crops(_rows(), per_tracklet=5, min_h=18, min_rows=25)
    assert set(picks["tracklet"]) == {1}
    assert picks["frame"].tolist() == [0, 15, 30, 44, 59]


def test_fingerprint_changes_when_tracklets_change():
    tl = _rows()
    assert ET.fingerprint(tl) == ET.fingerprint(tl.sample(frac=1, random_state=0))
    assert ET.fingerprint(tl) != ET.fingerprint(tl[tl["frame"] < 59])


def test_embed_and_load_round_trip_on_a_synthetic_video(tmp_path):
    # tracklet 1 is a red box, tracklet 4 a blue one: their hsv vectors differ
    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 120))
    for _ in range(40):
        im = np.full((120, 320, 3), 60, np.uint8)
        im[10:90, 20:60] = (0, 0, 220)
        im[10:90, 200:240] = (220, 0, 0)
        w.write(im)
    w.release()
    tl = pd.DataFrame([(f, t, x, 10, x + 40, 90) for f in range(40) for t, x in ((1, 20), (4, 200))],
                      columns=["frame", "tracklet", "x1", "y1", "x2", "y2"])
    picks = ET.pick_crops(tl, per_tracklet=6, min_h=18, min_rows=25)
    fn, dim = ET.hsv_embedder()
    ids, E, n = ET.embed(picks, video, fn, dim)
    assert ids.tolist() == [1, 4] and n.tolist() == [6, 6]
    assert np.allclose(np.linalg.norm(E, axis=1), 1, atol=1e-5)
    assert float(E[0] @ E[1]) < 0.5
    out = tmp_path / "tracklet_embeddings.npz"
    np.savez(out, tracklet=ids, emb=E.astype(np.float16), n_crops=n,
             fingerprint=np.array(ET.fingerprint(tl)), model=np.array("hsv"))
    got = ET.load_embeddings(out, tl)
    assert set(got) == {1, 4}
    assert ET.load_embeddings(out, tl[tl["frame"] < 30]) is None  # rebuilt tracklets: ignored
    assert ET.load_embeddings(tmp_path / "missing.npz", tl) is None


def _unit(*v):
    v = np.array(v, float)
    return v / np.linalg.norm(v)


def test_appearance_costs_centres_on_the_team_and_prefers_the_lookalike():
    # everyone shares a big kit component (x); players differ in y vs z
    T_ = pd.DataFrame({"tracklet": [0, 1, 2, 3], "n": [250, 250, 250, 250]})
    emb = {0: _unit(5, 1, 0), 1: _unit(5, 0, 1), 2: _unit(5, 0.9, 0.1), 3: _unit(5, 0.1, 0.9)}
    pins = {0: 0, 1: 1}
    nc = T.appearance_costs(T_, pins, 2, 25.0, emb, w=1.0)
    assert nc[2, 0] == 0 and nc[2, 1] > 0       # 2 looks like player 0
    assert nc[3, 1] == 0 and nc[3, 0] > 0       # 3 looks like player 1
    # without centring the shared kit swamps the difference
    raw = T.appearance_costs(T_, pins, 2, 25.0, emb, w=1.0, center=False)
    assert raw[2, 1] < nc[2, 1]
    # longer tracklets weigh more, up to the cap
    T2 = T_.assign(n=[250, 250, 50, 2500])
    nc2 = T.appearance_costs(T2, pins, 2, 25.0, emb, w=1.0, cap_s=20.0)
    assert nc2[2, 1] < nc[2, 1] and nc2[3, 0] > nc[3, 0]


def test_appearance_costs_is_zero_without_vectors_or_weight():
    T_ = pd.DataFrame({"tracklet": [0, 1, 2], "n": [100, 100, 100]})
    emb = {0: _unit(1, 0), 1: _unit(0, 1)}
    assert not T.appearance_costs(T_, {0: 0, 1: 1}, 2, 25.0, emb, w=0).any()
    assert not T.appearance_costs(T_, {0: 0, 1: 1}, 2, 25.0, None).any()
    nc = T.appearance_costs(T_, {0: 0, 1: 1}, 2, 25.0, emb)
    assert not nc[2].any()                       # tracklet 2 has no vector
    assert not T.appearance_costs(T_, {0: 0}, 2, 25.0, emb).any()  # one prototype: nothing to compare


def _crossing():
    """Players 0 and 1 each seen in two pieces either side of a gap; in the
    gap two unnamed pieces (2, 3) sit on the same spot, so motion and shape
    can't tell which is whose."""
    def row(t, s, e, ex, nx):
        return dict(tracklet=t, start=s, end=e, n=e - s + 1, entry_x=ex, entry_y=30.0, exit_x=nx, exit_y=30.0,
                    vin_x=0.0, vin_y=0.0, vout_x=0.0, vout_y=0.0, role_x=0.0, role_y=0.0)
    return pd.DataFrame([row(0, 0, 100, 48, 49), row(1, 0, 100, 52, 51),
                         row(2, 150, 400, 50, 50), row(3, 150, 400, 50, 50)])


@pytest.mark.parametrize("flip", [False, True])
def test_link_anchored_appearance_decides_who_is_who(flip):
    a = argparse.Namespace(**{**vars(_args()), "w_shape": 0.0, "w_role": 0.0, "w_reid": 2.0, "reid_cap_s": 20.0})
    look0, look1 = _unit(3, 1, 0), _unit(3, 0, 1)
    emb = {0: look0, 1: look1, 2: look1 if flip else look0, 3: look0 if flip else look1}
    assign, _ = T.link_anchored(_crossing(), 25.0, a, (0, 400), {0: 0, 1: 1}, 2, reid=emb)
    assert (assign[2], assign[3]) == ((1, 0) if flip else (0, 1))


def _args():
    return argparse.Namespace(
        gate=1.2, gate_step=0.3, gate_max=3.0, kit_penalty=2.5, max_miss=12, new_conf=0.35,
        vmax=8.5, reach_m=3.0, w_role=1.5, role_tau_s=5.0, role_sigma_m=8.0, c_link=0.5,
        reward=0.5, reward_per_s=1.0, edge_s=20.0, cost_late=8.0, max_gap_s=300.0, max_succ=12,
        overlap_frames=3, w_vel=0.0, contact_role=0.6, w_shape=1.0, shape_sigma_m=6.0,
        duel_reach_m=2.0, duel_overlap_frames=10, w_reid=0.0, reid_cap_s=20.0)


def test_link_anchored_proto_overrides_where_the_looks_come_from():
    # the named pieces' looks point the wrong way; a refine pass's chains (proto) win
    a = argparse.Namespace(**{**vars(_args()), "w_shape": 0.0, "w_role": 0.0, "w_reid": 2.0})
    look0, look1 = _unit(3, 1, 0), _unit(3, 0, 1)
    emb = {0: look1, 1: look0, 2: look0, 3: look1}
    named, _ = T.link_anchored(_crossing(), 25.0, a, (0, 400), {0: 0, 1: 1}, 2, reid=emb)
    assert (named[2], named[3]) == (1, 0)
    refined, _ = T.link_anchored(_crossing(), 25.0, a, (0, 400), {0: 0, 1: 1}, 2, reid=emb, proto={2: 0, 3: 1})
    assert (refined[2], refined[3]) == (0, 1)
