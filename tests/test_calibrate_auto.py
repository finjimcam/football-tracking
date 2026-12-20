import math

import numpy as np

import _pitch as P
from calibrate_auto import Camera, fit_seed, frame_evidence, refine

PP = (640.0, 360.0)
C_TRUE, ROLL = [52.5, 120.8, -33.8], math.radians(-0.65)


def synthetic_frame(cam, x):
    """Green canvas with the pitch lines painted where the camera sees them."""
    img = np.zeros((720, 1280, 3), np.uint8)
    img[:] = (40, 140, 40)
    P.draw_pitch(img, cam.H(x), color=(235, 235, 235), thickness=2)
    return img


def test_fit_seed_recovers_the_camera_from_landmark_clicks():
    cam = Camera(C_TRUE, ROLL, PP)
    x = (math.radians(-13), math.radians(24.3), math.log(1608))
    pit = np.array([(52.5, 0), (52.5, 68), (88.5, 13.84), (88.5, 54.16),
                    (105, 13.84), (105, 0), (99.5, 24.84), (99.5, 43.16)], float)
    img, _ = P.project(cam.H(x), pit)
    keyframes = [{"frame": 0, "points": [{"image": list(i), "pitch": list(p)} for i, p in zip(img, pit)]}]
    fitted, views, _, err = fit_seed(keyframes, PP)
    assert err.max() < 0.5
    assert np.allclose(fitted.C, C_TRUE, atol=0.5)


def test_refine_snaps_a_perturbed_view_back_onto_the_lines():
    cam = Camera(C_TRUE, ROLL, PP)
    x_true = np.array([math.radians(0.6), math.radians(21.3), math.log(1619)])
    dt, valid = frame_evidence(synthetic_frame(cam, x_true), np.ones((720, 1280), np.uint8), None)
    model = P.sample_polylines(P.pitch_polylines(), step=0.75)
    x0 = x_true + np.array([math.radians(0.1), math.radians(-0.1), 0.005])  # a few px off
    x, q = refine(dt, valid, cam, x0, model)
    assert q["frac2"] > 0.8
    assert abs(x[0] - x_true[0]) < math.radians(0.03)
    assert abs(x[1] - x_true[1]) < math.radians(0.03)


def test_grass_share_rejects_a_view_that_takes_in_the_stands():
    from calibrate_auto import grass_share
    cam = Camera(C_TRUE, ROLL, PP)
    x = np.array([math.radians(0.6), math.radians(21.3), math.log(1619)])
    img = np.zeros((720, 1280, 3), np.uint8)
    img[:] = (90, 90, 110)  # grey-red crowd
    region = P.projected_pitch_region(cam.H(x), img.shape[:2], 105, 68, margin=3.0) > 0
    img[region] = (40, 140, 40)  # grass, a little wider than the lines
    ok = np.ones((720, 1280), np.uint8)
    assert grass_share(img, cam, x, ok, 105, 68) > 0.99
    shifted = x + np.array([0.0, math.radians(3.0), 0.0])  # the projected pitch takes in the crowd
    assert grass_share(img, cam, shifted, ok, 105, 68) < 0.9


def test_trusted_needs_agreement_enough_points_and_a_grass_pitch():
    from calibrate_auto import trusted
    good = {"n": 400, "frac2": 0.7, "med": 1.0}
    assert trusted(good) and trusted(good, grass=0.99)
    assert not trusted({"n": 943, "frac2": 0.56, "med": 1.0}, grass=0.64)  # Man City false fit, f51000
    assert trusted(good, grass=0.5, grass_min=0.0)  # --grass-min 0 turns it off
    assert not trusted({"n": 30, "frac2": 0.96, "med": 0.5})  # high agreement on a handful of points
    assert not trusted({"n": 1007, "frac2": 0.37, "med": 3.0})  # Korea 2nd half, first run, frame 1


def test_seed_ranges_bracket_the_seed_view_like_the_hand_fix():
    from calibrate_auto import seed_ranges
    cam = Camera(C_TRUE, ROLL, PP)
    tilt, focal = seed_ranges(cam, [np.array([0.0, math.radians(20.7), math.log(2866)])])
    assert np.allclose(tilt, (13.7, 27.7), atol=0.01)
    assert 1400 < focal[0] < 1450 and 5000 < focal[1] < 5020


def test_grass_share_leaves_players_out():
    from calibrate_auto import grass_share
    cam = Camera(C_TRUE, ROLL, PP)
    x = np.array([math.radians(0.6), math.radians(21.3), math.log(1619)])
    img = np.zeros((720, 1280, 3), np.uint8)
    img[:] = (40, 140, 40)
    img[400:500, 300:900] = (200, 180, 120)  # a crowd of sky-blue kits
    ok = np.ones((720, 1280), np.uint8)
    assert grass_share(img, cam, x, ok, 105, 68) < 0.96
    assert grass_share(img, cam, x, ok, 105, 68, boxes=[(300, 400, 899, 499)]) > 0.99
