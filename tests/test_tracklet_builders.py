"""Issue #83: alternative tracklet builders (Ultralytics trackers on the
cached boxes) produce what build_tracklets produces. The adapter tests need
ultralytics, which CI's test environment leaves out; they skip there."""
import argparse

import numpy as np
import pytest

import tracklet_builders as TB


def trk_args(**kw):
    a = argparse.Namespace(new_conf=0.35, trk_high=0.25, trk_low=0.1, trk_new=None, trk_buffer=30, trk_match=0.8,
                           trk_fuse_score=True, trk_inertia=0.2, trk_use_byte=False)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def two_players(n=60, pan=0.0, drop=()):
    """Two players walking right 2 px/frame, 300 px apart; the camera pans by
    `pan` px/frame (every box shifts left). Player 1 is missed on `drop`."""
    frames, boxes = [], []
    for f in range(n):
        for k, (x0, y0) in enumerate(((100.0, 300.0), (400.0, 320.0))):
            if k == 1 and f in drop:
                continue
            x = x0 + 2 * f - pan * f
            frames.append(f)
            boxes.append([x, y0, x + 30, y0 + 70])
    return np.array(frames), np.array(boxes, float)


def test_builders_list_keeps_hungarian_first():
    assert TB.BUILDERS[0] == "hungarian"
    assert set(TB.GMC_BUILDERS) <= set(TB.BUILDERS)


def test_affine_from_homography_recovers_a_pan_and_zoom():
    H = np.array([[1.1, 0.0, -20.0], [0.0, 1.1, 5.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(TB.affine_from_homography(H, (1280, 720)), H[:2], atol=1e-9)
    assert np.array_equal(TB.affine_from_homography(np.diag([1.0, 1.0, -1.0]), (1280, 720)), np.eye(2, 3))


@pytest.mark.parametrize("builder", [b for b in TB.BUILDERS if b != "hungarian"])
def test_adapter_gives_one_tracklet_per_player_including_the_first_box(builder):
    pytest.importorskip("ultralytics")
    frames, boxes = two_players(drop=range(20, 25))
    ids, ended = TB.build_tracklets_mot(builder, frames, boxes, np.full(len(frames), 0.9), lambda f: True,
                                        (1280, 720), trk_args())
    assert (ids >= 0).all()  # the first box of each track is kept too
    assert sorted(set(ids.tolist())) == [0, 1]  # renumbered from 0, one per player, across the 5-frame miss
    first_x = boxes[:, 0] < 250
    assert len(set(ids[first_x].tolist())) == 1 and len(set(ids[~first_x].tolist())) == 1
    assert ended == {0: "open", 1: "open"}


@pytest.mark.parametrize("builder", list(TB.GMC_BUILDERS))
def test_gmc_builders_follow_a_fast_pan_through_the_homographies(builder):
    """A 40 px/frame pan moves each box more than its width: without camera
    motion compensation the IoU trackers lose the players."""
    pytest.importorskip("ultralytics")
    pan = 40.0
    frames, boxes = two_players(n=40, pan=pan)
    boxes[:, [0, 2]] += 1200  # keep them in view while the camera pans
    warp = np.array([[1.0, 0.0, -pan], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    run = lambda img_warp: TB.build_tracklets_mot(builder, frames, boxes, np.full(len(frames), 0.9),
                                                  lambda f: True, (2560, 720), trk_args(), img_warp=img_warp)
    ids, _ = run(lambda f: warp)
    assert sorted(set(ids.tolist())) == [0, 1]
    ids_off, _ = run(None)  # no compensation: most boxes never join a confirmed track
    assert (ids_off >= 0).mean() < 0.5 or len(set(ids_off[ids_off >= 0].tolist())) > 2


def test_bad_frames_are_seen_as_empty_and_tracks_age_out():
    pytest.importorskip("ultralytics")
    frames, boxes = two_players(n=80)
    ok = lambda f: not (20 <= f < 60)  # 40 frames without lock > trk_buffer 10
    ids, ended = TB.build_tracklets_mot("bytetrack", frames, boxes, np.full(len(frames), 0.9), ok, (1280, 720),
                                        trk_args(trk_buffer=10))
    assert (ids[(frames >= 20) & (frames < 60)] == -1).all()
    assert len(set(ids[ids >= 0].tolist())) == 4  # both players restart after the lost lock
    assert sorted(ended.values()).count("missed") == 2


def test_unknown_builder_is_refused():
    pytest.importorskip("ultralytics")
    with pytest.raises(ValueError):
        TB.make_tracker("deep-eiou", trk_args())
