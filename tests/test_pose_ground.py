"""pose_ground.py (#84): ankle-keypoint ground point, fallback to the box
bottom-centre, offset propagation between pose samples, and re-projection with
the frame homography. Synthetic poses and homographies only."""
import numpy as np
import pandas as pd

import pose_ground as pg


def _boxes(frames, tid=7, x1=100.0, y1=50.0, x2=120.0, y2=100.0):
    return pd.DataFrame({"frame": np.asarray(frames, np.int64), "track_id": np.int64(tid),
                         "x1": x1, "y1": y1, "x2": x2, "y2": y2})


def _pose(frame, tid, ankles=((105.0, 96.0), (113.0, 98.0)), conf=(0.9, 0.9),
          hips=((107.0, 75.0), (113.0, 75.0)), hip_conf=0.9):
    """poses.parquet rows for one box: only hips and ankles matter here."""
    rows = []
    for j in range(17):
        x, y, c = 0.0, 0.0, 0.1
        if j in pg.ANKLES:
            k = pg.ANKLES.index(j)
            (x, y), c = ankles[k], conf[k]
        elif j in pg.HIPS:
            (x, y), c = hips[pg.HIPS.index(j)], hip_conf
        rows.append({"frame": frame, "track_id": tid, "joint_id": j, "x": x, "y": y, "raw_x": x, "raw_y": y,
                     "confidence": c, "status": "observed" if c >= 0.3 else "missing"})
    return pd.DataFrame(rows)


def test_ground_point_is_the_mean_of_confident_ankles_dropped_to_the_sole():
    g = pg.ground_points(_boxes([10]), _pose(10, 7), ankle_drop=0.04)
    assert len(g) == 1 and g["ground_src"].iat[0] == "ankle" and g["n_ankles"].iat[0] == 2
    assert np.isclose(g["foot_x"].iat[0], 109.0)
    assert np.isclose(g["foot_y"].iat[0], 97.0 + 0.04 * 50)


def test_one_low_score_ankle_falls_back_by_default_or_is_used_with_min_ankles_1():
    assert pg.ground_points(_boxes([10]), _pose(10, 7, conf=(0.9, 0.2))).empty
    g = pg.ground_points(_boxes([10]), _pose(10, 7, conf=(0.9, 0.2)), ankle_drop=0.0, min_ankles=1)
    assert np.isclose(g["foot_x"].iat[0], 105.0) and np.isclose(g["foot_y"].iat[0], 96.0)


def test_falls_back_to_the_box_without_confident_ankles_or_with_an_implausible_pose():
    b = _boxes([10])
    assert pg.ground_points(b, _pose(10, 7, conf=(0.2, 0.1))).empty                       # no confident ankle
    assert pg.ground_points(b, _pose(10, 7, ankles=((105, 60), (113, 62)))).empty         # ankles at the chest
    assert pg.ground_points(b, _pose(10, 7, ankles=((60, 96), (62, 98)))).empty           # beside the box
    assert pg.ground_points(b, _pose(10, 7, hips=((107, 92), (113, 92)))).empty           # collapsed onto the hips
    assert pg.ground_points(b, _pose(11, 7)).empty                                         # pose of another frame
    assert len(pg.ground_points(b, _pose(10, 7, hips=((107, 92), (113, 92)), hip_conf=0.1))) == 1  # hips unknown


def test_offset_is_interpolated_between_samples_and_held_briefly_never_extrapolated():
    boxes = _boxes(range(0, 21))
    boxes.loc[boxes["frame"] > 10, ["x1", "x2"]] += 40          # the box moves; the offset rides along
    poses = pd.concat([_pose(5, 7, ankles=((104, 98), (104, 98))),
                       _pose(10, 7, ankles=((116, 98), (116, 98)))])
    g = pg.ground_points(boxes, poses, ankle_drop=0.0, max_gap_frames=10, hold_frames=2).set_index("frame")
    assert sorted(g.index) == list(range(3, 13))                # 5-10 interpolated, +-2 held
    assert (g.loc[[5, 10], "ground_src"] == "ankle").all() and g.loc[7, "ground_src"] == "ankle_interp"
    # offset (in box heights) goes from -6/50 to +6/50 linearly
    assert np.isclose(g.loc[7, "foot_x"], 110 + (-6 + 12 * 2 / 5))
    assert np.isclose(g.loc[3, "foot_x"], 104.0)               # held from frame 5
    assert np.isclose(g.loc[12, "foot_x"], 150 + 6)            # held offset on the moved box
    assert np.allclose(g["foot_y"], 98.0)


def test_samples_too_far_apart_are_not_interpolated():
    poses = pd.concat([_pose(0, 7), _pose(20, 7)])
    g = pg.ground_points(_boxes(range(0, 21)), poses, max_gap_frames=10, hold_frames=1)
    assert sorted(g["frame"]) == [0, 1, 19, 20]


def test_offsets_never_cross_tracks():
    boxes = pd.concat([_boxes(range(0, 6), tid=1), _boxes(range(0, 6), tid=2, x1=300, x2=320)])
    g = pg.ground_points(boxes, _pose(0, 1), hold_frames=0)
    assert list(g["track_id"]) == [1]


def test_apply_pose_ground_reprojects_matched_rows_only():
    H = np.array([[0.1, 0, 0], [0, 0.2, 0], [0, 0, 1.0]])
    calib = {"frame_H": np.stack([H, 2 * H]), "frame_index": np.array([10, 11])}  # scale-free: same map
    det = pd.DataFrame({"frame": [10, 10, 11], "x1": [100.0, 200.0, 100.0], "y1": [50.0, 50, 50],
                        "x2": [120.0, 220, 120], "y2": [100.0, 100, 100]})
    det["foot_x"], det["foot_y"] = (det.x1 + det.x2) / 2, det.y2
    det["pitch_x"], det["pitch_y"] = det.foot_x * 0.1, det.foot_y * 0.2
    ground = pd.DataFrame({"frame": [10, 12], "track_id": [7, 7], "x1": [100.0, 100], "y1": [50.0, 50],
                           "x2": [120.0, 120], "y2": [100.0, 100], "foot_x": [105.0, 1.0], "foot_y": [90.0, 1.0],
                           "ground_src": "ankle", "n_ankles": 2})
    out, n = pg.apply_pose_ground(det, ground, calib)
    assert n == 1
    assert np.allclose(out.loc[0, ["foot_x", "foot_y", "pitch_x", "pitch_y"]].to_numpy(float), [105, 90, 10.5, 18])
    pd.testing.assert_frame_equal(out.iloc[1:], det.iloc[1:])
    assert det.loc[0, "foot_x"] == 110.0                         # input untouched


def test_apply_pose_ground_without_ground_is_a_no_op():
    det = pd.DataFrame({"frame": [1], "x1": [0.0], "y1": [0.0], "x2": [1.0], "y2": [2.0], "foot_x": [0.5],
                        "foot_y": [2.0], "pitch_x": [3.0], "pitch_y": [4.0]})
    for ground in (None, pd.DataFrame(columns=pg.OUT_COLUMNS)):
        out, n = pg.apply_pose_ground(det, ground, None)
        assert n == 0
        pd.testing.assert_frame_equal(out, det)


def test_track_identities_pose_ground_is_off_by_default():
    import inspect

    import track_identities as ti
    src = inspect.getsource(ti.main)
    assert 'parser.add_argument("--pose-ground", default=None' in src
    assert src.count("if pose_ground is not None:") == 2
