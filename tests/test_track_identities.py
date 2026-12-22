import argparse

import numpy as np
import pandas as pd

import track_identities as T


def args(**overrides):
    a = argparse.Namespace(
        gate=1.2, gate_step=0.3, gate_max=3.0, kit_penalty=2.5, max_miss=12, new_conf=0.35,
        vmax=8.5, reach_m=3.0, w_role=1.5, role_tau_s=5.0, role_sigma_m=8.0, c_link=0.5,
        reward=0.5, reward_per_s=1.0, edge_s=20.0, cost_late=8.0, max_gap_s=300.0, max_succ=12,
        overlap_frames=3, w_vel=0.0, contact_role=0.6, w_shape=1.0, shape_sigma_m=6.0,
        duel_reach_m=2.0, duel_overlap_frames=10)
    for k, v in overrides.items():
        setattr(a, k, v)
    return a


def test_suppress_duplicates_keeps_the_most_confident_box():
    p = pd.DataFrame({"frame": [1, 1, 1], "conf": [0.6, 0.2, 0.9],
                      "x1": [100, 100.5, 300], "y1": [50, 50, 50],
                      "x2": [112, 112.5, 312], "y2": [80, 80.4, 80]})
    out = T.suppress_duplicates(p)
    assert len(out) == 2 and set(out["conf"]) == {0.6, 0.9}


def test_kit_colour_rules():
    det = pd.DataFrame({
        "shirt_L": [200, 240, 50, 150, np.nan], "shirt_a": [118, 120, 124, 156, np.nan],
        "shirt_b": [118, 137, 129, 163, np.nan], "shirt_n": [50, 50, 50, 50, 0],
        "x1": [0] * 5, "x2": [12] * 5, "y1": [0] * 5, "y2": [30] * 5})
    assert list(T.kit_colour(det)) == ["sky", "white", "dark", "orange", "green"]


def test_build_tracklets_keeps_crossing_players_of_different_teams_apart():
    rows = []
    for f in range(200):  # A runs +x, B runs -x, they pass 0.6 m apart at f ~ 62
        t = f / 25
        rows += [(f, 30 + 4 * t, 30.0, "team_a"), (f, 50 - 4 * t, 30.6, "team_b")]
    frames = np.array([r[0] for r in rows])
    xs, ys = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    kit = np.array([r[3] for r in rows], dtype=object)
    ids, _ = T.build_tracklets(frames, xs, ys, np.full(len(rows), 0.9), kit, lambda f: np.eye(3),
                               (1000, 1000), lambda f: True, 25.0, args())
    a_ids, b_ids = set(ids[kit == "team_a"]), set(ids[kit == "team_b"])
    assert len(a_ids) == 1 and len(b_ids) == 1 and a_ids != b_ids


def test_split_by_kit_cuts_a_tracklet_that_changes_team():
    p = pd.DataFrame({"frame": np.arange(60), "tracklet": 0, "kit": ["team_a"] * 30 + ["team_b"] * 30})
    out, _, cuts = T.split_by_kit(p, next_id=1)
    assert cuts == 1 and out["tracklet"].nunique() == 2
    assert set(out.loc[out["frame"] < 25, "tracklet"]) == {0}
    assert set(out.loc[out["frame"] > 35, "tracklet"]) == {1}


def test_link_flow_chains_each_player_through_off_screen_gaps():
    rows, tid = [], 0
    for y, direction in ((10.0, 1), (50.0, -1)):  # two players, each seen in 3 pieces
        for s, e in ((0, 100), (150, 250), (300, 400)):
            rows.append(dict(tracklet=tid, start=s, end=e, n=e - s + 1,
                             entry_x=50 + direction * 0.08 * s, entry_y=y,
                             exit_x=50 + direction * 0.08 * e, exit_y=y,
                             vin_x=direction * 2.0, vin_y=0.0,
                             vout_x=direction * 2.0, vout_y=0.0, role_x=np.nan, role_y=np.nan))
            tid += 1
    assign, links = T.link_flow(pd.DataFrame(rows), 25.0, args(), (0, 400), n_paths=2)
    chain_a, chain_b = {assign[t] for t in (0, 1, 2)}, {assign[t] for t in (3, 4, 5)}
    assert len(chain_a) == 1 and len(chain_b) == 1 and chain_a != chain_b
    assert len(links) == 4


def test_mostly_unreadable_referee_is_not_a_team_player():
    # The referee's dark-green kit reads as grass; a few 'white' votes come from
    # standing next to Spurs players. He must not become a Spurs outfielder.
    r = next(pd.DataFrame([dict(offpitch=0.0, v_team_a=7, v_team_b=52, v_gk_b=0, v_official=7,
                                v_gk_a=320, v_unknown=13, n=399)]).itertuples())
    assert T.decide_class(r) not in ("team_a", "team_b")


# ---- issue #46: frame context around handovers --------------------------------
def test_duplicate_box_on_a_tracked_player_does_not_start_a_tracklet():
    rows = []
    for f in range(100):  # one player jogging; frames 40-47 carry a second box 0.3 m off him
        x = 30 + 3 * f / 25
        rows.append((f, x, 30.0))
        if 40 <= f < 48:
            rows.append((f, x + 0.3, 30.1))
    frames = np.array([r[0] for r in rows])
    xs, ys = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    kit = np.full(len(rows), "team_a", dtype=object)
    run = lambda a: T.build_tracklets(frames, xs, ys, np.full(len(rows), 0.9), kit, lambda f: np.eye(3),
                                      (1000, 1000), lambda f: True, 25.0, a)[0]
    assert len(set(run(args())) - {-1}) == 2               # old behaviour: the duplicate spawns a tracklet
    assert set(run(args(dup_m=0.8))) - {-1} == {0}           # now: one player, one tracklet


def _handover_world():
    """Royal at 26:58 in miniature. Player P jogs along y=30. Tracklet 0
    follows him to frame 49, coasts (no boxes) 50-53, and then grabs
    neighbour N's box 1.3 m away from frame 54 on. Tracklet 1 starts on P at
    frame 52 and follows him from there."""
    rows = []
    for f in range(0, 120):
        x = 30 + 3 * f / 25
        if f < 50:
            rows.append((f, 0, x, 30.0))
        if f >= 52:
            rows.append((f, 1, x, 30.0))
        if f >= 54:
            rows.append((f, 0, x + 1.0, 30.8))  # N, picked up by the coasting tracklet 0
    p = pd.DataFrame(rows, columns=["frame", "tracklet", "pitch_x", "pitch_y"])
    tl = pd.DataFrame({"tracklet": [0, 1], "start": [0, 52], "end": [119, 119], "cls": ["team_a", "team_a"]})
    return p, tl


def test_split_at_handovers_cuts_the_coasting_tracklet_where_the_new_one_takes_over():
    p, tl = _handover_world()
    out, next_id, n, tails = T.split_at_handovers(p, tl, 2, 25.0)
    assert n == 1 and tails == {2: 0}
    head = out[out.tracklet == 0]
    assert head.frame.max() == 49                     # tracklet 0 is P up to where it lost him
    assert set(out[out.frame >= 54][lambda d: d.pitch_y == 30.8].tracklet) == {2}  # its tail (N) is separate
    assert (out[out.tracklet == 1].pitch_y == 30.0).all()                           # tracklet 1 untouched


def test_split_at_handovers_leaves_a_different_player_alone():
    p, tl = _handover_world()
    p.loc[p.tracklet == 1, "pitch_y"] = 34.0          # the new tracklet starts 4 m away: someone else
    _, _, n, _ = T.split_at_handovers(p, tl, 2, 25.0)
    assert n == 0
    p, tl = _handover_world()
    extra = pd.DataFrame({"frame": [52], "tracklet": [0], "pitch_x": [30 + 3 * 52 / 25], "pitch_y": [31.5]})
    p = pd.concat([p, extra])                         # tracklet 0 has its own box 1.5 m away on frame 52
    _, _, n, _ = T.split_at_handovers(p, tl, 2, 25.0)
    assert n == 0                                     # both detected, not a duplicate: two players


# ---- issue #46: linking through the analyst's names ---------------------------
def _two_players():
    """Two players, each seen in 3 pieces: A along y=10 (tracklets 0-2), B along
    y=50 (3-5). Plain motion links A-A-A and B-B-B."""
    rows, tid = [], 0
    for y, direction in ((10.0, 1), (50.0, -1)):
        for s, e in ((0, 100), (150, 250), (300, 400)):
            rows.append(dict(tracklet=tid, start=s, end=e, n=e - s + 1,
                             entry_x=50 + direction * 0.08 * s, entry_y=y,
                             exit_x=50 + direction * 0.08 * e, exit_y=y,
                             vin_x=direction * 2.0, vin_y=0.0, vout_x=direction * 2.0, vout_y=0.0,
                             role_x=0.0, role_y=y - 30.0))
            tid += 1
    return pd.DataFrame(rows)


def test_link_anchored_follows_the_names_even_against_the_motion():
    T_ = _two_players()
    # the analyst says the first A piece and the LAST B piece are the same player
    out = T.link_anchored(T_, 25.0, args(w_shape=0.0, max_gap_s=300.0), (0, 400), {0: 0, 5: 0, 3: 1}, 2)
    assert out is not None
    assign, links = out
    assert assign[0] == assign[5] == 0 and assign[3] == 1


def test_link_anchored_uses_the_team_shape_between_names():
    T_ = _two_players()
    assign, _ = T.link_anchored(T_, 25.0, args(), (0, 400), {0: 0, 3: 1}, 2)
    assert {assign[t] for t in (0, 1, 2)} == {0} and {assign[t] for t in (3, 4, 5)} == {1}


def test_split_conflicts_cuts_a_tracklet_named_as_two_players():
    from identity_anchors import split_conflicts
    p = pd.DataFrame({"frame": np.arange(100), "tracklet": np.zeros(100, int)})
    res = [({"team": "team_a", "number": 7, "frame": 10}, 0), ({"team": "team_a", "number": 9, "frame": 60}, 0)]
    p2, cuts, tails = split_conflicts(p, res, 5)
    assert cuts == 1 and tails == {5: 0}
    assert set(p2.loc[p2.frame <= 35, "tracklet"]) == {0} and set(p2.loc[p2.frame >= 36, "tracklet"]) == {5}


def test_team_pins_keep_the_newest_name():
    from identity_anchors import team_pins
    span = {1: (0, 100), 2: (50, 150)}
    res = [({"team": "team_a", "number": 7, "created": 1}, 1), ({"team": "team_a", "number": 7, "created": 2}, 2),
           ({"team": "team_b", "number": 7, "created": 3}, 1)]
    pins, dropped = team_pins(res, "team_a", [9, 7], span)
    assert pins == {2: 1} and dropped == 1


def _tl_row(t, s, e, ident, ex, ey, nx, ny, cls="team_a", team="team_a"):
    return dict(tracklet=t, start=s, end=e, n=e - s + 1, identity=ident, team=team if ident >= 0 else "",
                link="", cls=cls, entry_x=ex, entry_y=ey, exit_x=nx, exit_y=ny)


def test_fill_partial_gives_the_gap_part_of_an_overlapping_tracklet_to_the_player():
    # player 5 seen 0-49 and 150-199 along y=30; tracklet 9 (unlabelled) starts at 40 on him
    # (a duplicate) and runs on to 170, so it never fits his gap whole
    rows = []
    for f in range(200):
        x = 20 + 2 * f / 25
        if f < 50:
            rows.append((f, 0, x, 30.0))
        if f >= 150:
            rows.append((f, 1, x, 30.0))
        if 40 <= f <= 170:
            rows.append((f, 9, x + 0.4, 30.3))
    p = pd.DataFrame(rows, columns=["frame", "tracklet", "pitch_x", "pitch_y"])
    p = p.assign(kit="team_a", conf=0.9)
    tl = T.summarize(p, 25.0, 105.0, 68.0)
    tl["identity"] = tl["tracklet"].map({0: 5, 1: 5, 9: -1})
    tl["team"] = np.where(tl["identity"] >= 0, "team_a", "")
    tl["link"] = ""
    p2, tl2, n = T.fill_partial(p, tl, 25.0, 105.0, 68.0)
    assert n == 1
    piece = tl2[tl2["link"] == "gap_piece"].iloc[0]
    assert piece["identity"] == 5 and piece["start"] == 50 and piece["end"] == 149


def _gap_fixture(gap_frames, piece_offset_m=0.4, speed=2.0):
    """Player 5 seen, then gone for gap_frames, then seen again; an unlabelled
    tracklet 9 starts on him while he is still seen and runs past his return."""
    a_end, b_start = 49, 50 + gap_frames
    rows = []
    for f in range(b_start + 50):
        x = 20 + speed * f / 25
        if f <= a_end:
            rows.append((f, 0, x, 30.0))
        if f >= b_start:
            rows.append((f, 1, x, 30.0))
        if 40 <= f <= b_start + 20:
            rows.append((f, 9, x + piece_offset_m, 30.3))
    p = pd.DataFrame(rows, columns=["frame", "tracklet", "pitch_x", "pitch_y"]).assign(kit="team_a", conf=0.9)
    tl = T.summarize(p, 25.0, 105.0, 68.0)
    tl["identity"] = tl["tracklet"].map({0: 5, 1: 5, 9: -1})
    tl["team"] = np.where(tl["identity"] >= 0, "team_a", "")
    tl["link"] = ""
    return p, tl, a_end, b_start


def test_fill_partial_fills_long_gaps_by_default():
    """#94: a 60 s gap is filled (the old 10 s limit left it unknown)."""
    p, tl, a_end, b_start = _gap_fixture(60 * 25, speed=0.1)
    _, tl2, n = T.fill_partial(p, tl, 25.0, 105.0, 68.0)
    assert n == 1
    piece = tl2[tl2["link"] == "gap_piece"].iloc[0]
    assert piece["identity"] == 5 and piece["start"] == a_end + 1 and piece["end"] == b_start - 1
    _, _, n_old = T.fill_partial(p, tl, 25.0, 105.0, 68.0, max_gap_s=10.0, rounds=3)
    assert n_old == 0


def test_fill_partial_reach_is_no_looser_than_a_sprint():
    """#94: a piece whose first box is 9 m from the last sighting 1 s earlier
    implies 9 m/s. The old 7 m/s + 3 m test took it; 6 m/s + 2 m refuses it."""
    rows = []
    for f in range(0, 50):
        rows.append((f, 0, 20.0, 30.0))            # player seen 0-49 standing at x=20
    for f in range(300, 350):
        rows.append((f, 1, 29.0, 30.0))            # seen again at x=29 from frame 300
    for f in range(75, 300):
        rows.append((f, 9, 29.0, 30.0))            # unlabelled box from 1 s after, already 9 m away
    p = pd.DataFrame(rows, columns=["frame", "tracklet", "pitch_x", "pitch_y"]).assign(kit="team_a", conf=0.9)
    tl = T.summarize(p, 25.0, 105.0, 68.0)
    tl["identity"] = tl["tracklet"].map({0: 5, 1: 5, 9: -1})
    tl["team"] = np.where(tl["identity"] >= 0, "team_a", "")
    tl["link"] = ""
    _, _, n_old = T.fill_partial(p, tl, 25.0, 105.0, 68.0, v_m_s=7.0, slack_m=3.0)
    _, _, n_new = T.fill_partial(p, tl, 25.0, 105.0, 68.0)
    assert n_old == 1 and n_new == 0


def test_fill_partial_cone_takes_the_part_of_a_switching_tracklet_that_fits():
    """#101: tracklet 9 follows player 5 through his gap for 4 s, then (a
    switch in a cluster) jumps onto someone 25 m away and stays there. Its
    in-gap part ends nowhere near where 5 is seen next, so the whole-piece
    rule refuses it; the cone rule gives 5 the first 4 s."""
    rows = []
    for f in range(0, 50):
        rows.append((f, 0, 30.0, 30.0))                       # 5 seen 0-49 at x=30
    for f in range(250, 300):
        rows.append((f, 1, 32.0, 30.0))                       # and again from 250 at x=32
    for f in range(50, 150):
        rows.append((f, 9, 30.0 + 2 * (f - 50) / 100, 30.0))  # 9: on 5's path 50-149
    for f in range(150, 300):
        rows.append((f, 9, 55.0, 30.0))                       # then someone else, 23 m away
    p = pd.DataFrame(rows, columns=["frame", "tracklet", "pitch_x", "pitch_y"]).assign(kit="team_a", conf=0.9)
    tl = T.summarize(p, 25.0, 105.0, 68.0)
    tl["identity"] = tl["tracklet"].map({0: 5, 1: 5, 9: -1})
    tl["team"] = np.where(tl["identity"] >= 0, "team_a", "")
    tl["link"] = ""
    _, _, n_whole = T.fill_partial(p, tl, 25.0, 105.0, 68.0)
    assert n_whole == 0
    p2, tl2, n = T.fill_partial(p, tl, 25.0, 105.0, 68.0, cone=True)
    assert n == 1
    piece = tl2[tl2["link"] == "gap_piece"].iloc[0]
    assert piece["identity"] == 5 and piece["start"] == 50 and 140 <= piece["end"] <= 149
    # the rest of 9 is still free
    assert (tl2.loc[tl2["identity"] < 0, "n"].sum()) >= 150


def test_fill_partial_never_uses_boxes_off_the_pitch():
    """#101: a free box follows the player along the touchline, then walks
    4 m off the pitch (a sub warming up) before he is seen again. Without
    the bound the whole piece fills his gap; with the 2 m margin only the
    on-pitch part does."""
    rows = [(f, 0, 30.0, 67.0) for f in range(50)] + [(f, 1, 31.0, 67.5) for f in range(150, 200)]
    rows += [(f, 9, 30.0 + (f - 50) / 100, 67.0 if f < 110 else 72.0) for f in range(50, 150)]
    p = pd.DataFrame(rows, columns=["frame", "tracklet", "pitch_x", "pitch_y"]).assign(kit="team_a", conf=0.9)
    tl = T.summarize(p, 25.0, 105.0, 68.0)
    tl["identity"] = tl["tracklet"].map({0: 5, 1: 5, 9: -1})
    tl["team"] = np.where(tl["identity"] >= 0, "team_a", "")
    tl["link"] = ""
    _, tl1, n1 = T.fill_partial(p, tl, 25.0, 105.0, 68.0, slack_m=6.0)
    assert n1 == 1 and tl1.loc[tl1["link"] == "gap_piece", "end"].iat[0] == 149
    _, tl2, n2 = T.fill_partial(p, tl, 25.0, 105.0, 68.0, slack_m=6.0, cone=True, pitch_margin_m=2.0)
    assert n2 == 1 and tl2.loc[tl2["link"] == "gap_piece", "end"].iat[0] <= 109


def test_assign_by_elimination_gives_a_loose_tracklet_to_the_only_player_off_screen():
    a = args()
    tl = pd.DataFrame([
        _tl_row(0, 0, 400, 2, 10, 10, 20, 10),        # player 2: on screen throughout
        _tl_row(1, 0, 100, 3, 40, 40, 42, 40),        # player 3: seen, then gone 101-299
        _tl_row(2, 300, 400, 3, 46, 40, 50, 40),
        _tl_row(3, 150, 250, -1, 43, 40, 45, 40),     # loose piece in 3's gap
    ])
    roles = pd.DataFrame({"rx": [0.0, 5.0, 5.0, 5.0], "ry": [-10.0, 10.0, 10.0, 10.0]}, index=[0, 1, 2, 3])
    n = T.assign_by_elimination(tl, roles, 25.0, a, [2, 3])
    assert n == 1 and tl.loc[tl.tracklet == 3, "identity"].iat[0] == 3
def _kit_rows(rows):
    """rows: (shirt_L, shirt_a, shirt_b, shirt_n, shorts_L, shorts_a, shorts_n), 20x60 px boxes."""
    cols = ["shirt_L", "shirt_a", "shirt_b", "shirt_n", "shorts_L", "shorts_a", "shorts_n"]
    d = pd.DataFrame(rows, columns=cols, dtype=float)
    d["shorts_b"] = 130.0
    d["x1"], d["x2"], d["y1"], d["y2"] = 0.0, 20.0, 0.0, 60.0
    return d


def test_kit_colour_extra_classes_only_when_named():
    d = _kit_rows([
        (140, 113, 173, 200, 25, 120, 50),   # yellow keeper
        (160, 115, 140, 100, 25, 120, 50),   # mint referee shirt, black shorts
        (150, 115, 140, 0, 25, 120, 50),     # referee shirt masked as grass, black shorts
        (150, 115, 140, 0, 25, 134, 50),     # grass-masked shirt over red shorts: not a referee
        (113, 149, 154, 200, 82, 134, 50),   # red outfield shirt
        (181, 125, 134, 200, 182, 124, 50),  # white outfield shirt
    ])
    base = T.kit_colour(d)
    assert list(T.kit_colour(d, extra={"sky", "white"})) == list(base)  # unnamed extras change nothing
    assert base[0] != "yellow" and base[1] != "mint"
    got = list(T.kit_colour(d, extra={"yellow", "mint"}))
    assert got == ["yellow", "mint", "mint", "green", "orange", "white"]


def test_wide_frames_are_relative_to_the_match():
    import pandas as pd
    from track_identities import wide_frames
    rows = [(f, 0.0, 50.0 if f >= 10 else 30.0) for f in range(40) for _ in range(5)]
    p = pd.DataFrame(rows, columns=["frame", "y1", "y2"])
    assert wide_frames(p, 0.65) == set(range(10))
    assert wide_frames(p, 0) == set()
    small = p.assign(y2=p["y2"] * 0.5)  # a feed that is smaller everywhere: same answer
    assert wide_frames(small, 0.65) == set(range(10))
def _duel_scene():
    """k runs right (6 m/s) into a duel with opponent P at x=50 and vanishes
    in P's box; P turns and runs left at 4 m/s. 1.6 s later two fragments
    start: A right next to P (the real k), B where k's own velocity pointed."""
    fps = 25.0
    T_ = pd.DataFrame([
        dict(tracklet=0, start=0, end=100, n=101, entry_x=26.0, entry_y=30.0, exit_x=50.0, exit_y=30.0,
             vin_x=6.0, vin_y=0.0, vout_x=6.0, vout_y=0.0, role_x=np.nan, role_y=np.nan),
        dict(tracklet=1, start=140, end=300, n=161, entry_x=43.9, entry_y=30.4, exit_x=30.0, exit_y=30.0,
             vin_x=-4.0, vin_y=0.0, vout_x=-4.0, vout_y=0.0, role_x=np.nan, role_y=np.nan),
        dict(tracklet=2, start=140, end=300, n=161, entry_x=56.0, entry_y=30.0, exit_x=60.0, exit_y=30.0,
             vin_x=1.0, vin_y=0.0, vout_x=1.0, vout_y=0.0, role_x=np.nan, role_y=np.nan),
    ])
    f = np.arange(100, 300)
    p = pd.concat([
        pd.DataFrame({"frame": np.arange(0, 101), "tracklet": 0,
                      "pitch_x": 26.0 + 6.0 * np.arange(0, 101) / fps, "pitch_y": 30.0}),
        pd.DataFrame({"frame": f, "tracklet": 9,  # P: at k's side at frame 100, then runs left
                      "pitch_x": 50.4 - 4.0 * (f - 100) / fps, "pitch_y": 30.6}),
    ], ignore_index=True)
    return T_, p, fps


def test_duel_partners_finds_the_partner_at_a_tracklet_end():
    T_, p, fps = _duel_scene()
    part = T.duel_partners(p, [0], fps, duel_m=1.5, horizon_s=10.0)
    assert set(part) == {0}
    pf, pxy = part[0]
    assert pf[0] == 100 and pf[-1] == 299 and np.isclose(pxy[0, 0], 50.4)
    assert T.duel_partners(p, [0], fps, duel_m=0.5) == {}  # 0.72 m apart: not a duel at 0.5 m
    assert T.duel_partners(p, [0], fps, ignore=[9]) == {}  # officials are never partners


def test_link_flow_follows_the_duel_partner_not_the_old_velocity():
    T_, p, fps = _duel_scene()
    part = T.duel_partners(p, [0], fps)
    off, _ = T.link_flow(T_, fps, args(duel_sigma_m=0.0), (0, 300), n_paths=1, partners=part)
    on, links = T.link_flow(T_, fps, args(duel_sigma_m=1.0), (0, 300), n_paths=1, partners=part)
    assert off.get(2) == off[0] and 1 not in off  # motion prediction alone picks B
    assert on.get(1) == on[0] and 2 not in on  # partner prior: k came out next to P
    assert links[0][:2] == (0, 1)


def test_duel_partners_can_be_limited_to_opponents():
    """Teammate duels: same kit, so 'came out next to the partner' can't tell
    the two apart - the pipeline only passes the other team's tracklets."""
    _, p, fps = _duel_scene()
    assert set(T.duel_partners(p, [0], fps, allowed={9})) == {0}
    assert T.duel_partners(p, [0], fps, allowed={5, 6}) == {}


def _runs_fixture(pieces, ident, anchors=()):
    """pieces: {tracklet: (frames, x(f), y(f))}; ident: {tracklet: identity or -1}."""
    rows = [(f, t, fx(f), fy(f)) for t, (fr, fx, fy) in pieces.items() for f in fr]
    p = pd.DataFrame(rows, columns=["frame", "tracklet", "pitch_x", "pitch_y"]).assign(kit="team_a", conf=0.9)
    tl = T.summarize(p, 25.0, 105.0, 68.0)
    tl["identity"] = tl["tracklet"].map(ident)
    tl["team"] = np.where(tl["identity"] >= 0, "team_a", "")
    tl["link"] = np.where(tl["tracklet"].isin(list(anchors)), "anchor", "anchored")
    return p, tl


def _owner(p, tl):
    return p["tracklet"].map(dict(zip(tl["tracklet"], tl["identity"])))


def _swap_pieces():
    # person P runs along y=30 for 0-299, the tracker cut into 0 | 9 | 1 (seamless);
    # person Q along y=50, seen 0-120 (tracklet 3) and 200-299 (tracklet 4).
    # The linker named 0 and 4 as player 5, 3 and 1 as player 6, and left 9 free.
    px = lambda f: 10 + f / 10  # noqa: E731
    return {0: (range(0, 100), px, lambda f: 30.0), 9: (range(100, 200), px, lambda f: 30.0),
            1: (range(200, 300), px, lambda f: 30.0),
            3: (range(0, 121), px, lambda f: 50.0), 4: (range(200, 300), px, lambda f: 50.0)}


def test_consolidate_gives_a_shared_tracker_track_to_one_player_and_swaps_the_other():
    """#101: one person's unbroken track split between players 5 and 6, its
    middle free. After: each person is one player throughout, nothing free."""
    p, tl = _runs_fixture(_swap_pieces(), {0: 5, 9: -1, 1: 6, 3: 6, 4: 5})
    p2, tl2, n = T.consolidate_runs(p, tl, 25.0, 105.0, 68.0)
    assert n == 1
    own = _owner(p2, tl2)
    on_p, on_q = own[p2["pitch_y"] == 30.0], own[p2["pitch_y"] == 50.0]
    assert on_p.nunique() == 1 and on_q.nunique() == 1
    assert {on_p.iat[0], on_q.iat[0]} == {5, 6}
    assert (tl2.loc[tl2["identity"] >= 0, "n"].sum()) == len(p2)
    assert set(tl2.loc[tl2["link"] == "consolidated", "identity"]) <= {5, 6}


def test_consolidate_never_moves_anchors():
    p, tl = _runs_fixture(_swap_pieces(), {0: 5, 9: -1, 1: 6, 3: 6, 4: 5}, anchors=(0, 1))
    _, tl2, n = T.consolidate_runs(p, tl, 25.0, 105.0, 68.0)
    assert n == 0 and tl2.equals(tl)


def test_consolidate_takes_the_free_middle_and_drops_a_far_piece():
    """Player 5 on both sides of a free seamless middle, but holding a piece
    30 m away inside it (someone else): the middle becomes his, that piece free."""
    px = lambda f: 10 + f / 10  # noqa: E731
    pieces = {0: (range(0, 100), px, lambda f: 30.0), 9: (range(100, 200), px, lambda f: 30.0),
              1: (range(200, 300), px, lambda f: 30.0), 7: (range(130, 161), px, lambda f: 60.0)}
    p, tl = _runs_fixture(pieces, {0: 5, 9: -1, 1: 5, 7: 5})
    p2, tl2, n = T.consolidate_runs(p, tl, 25.0, 105.0, 68.0)
    assert n == 1
    own = _owner(p2, tl2)
    assert (own[p2["pitch_y"] == 30.0] == 5).all() and (own[p2["pitch_y"] == 60.0] < 0).all()


def test_consolidate_leaves_a_gap_it_cannot_explain():
    """A free piece 3 m from where the named one ended is not a seamless continuation."""
    px = lambda f: 10 + f / 10  # noqa: E731
    pieces = {0: (range(0, 100), px, lambda f: 30.0), 9: (range(100, 200), px, lambda f: 33.0)}
    p, tl = _runs_fixture(pieces, {0: 5, 9: -1})
    _, _, n = T.consolidate_runs(p, tl, 25.0, 105.0, 68.0)
    assert n == 0


def test_consolidate_does_not_hand_a_referee_track_to_a_player():
    """A free track that continues player 5's seamlessly but is mostly the
    officials' kit (a few frames read as team_a) stays free, all of it."""
    px = lambda f: 10 + f / 10  # noqa: E731
    pieces = {0: (range(0, 100), px, lambda f: 30.0), 9: (range(100, 400), px, lambda f: 30.0)}
    p, tl = _runs_fixture(pieces, {0: 5, 9: -1})
    p.loc[(p["tracklet"] == 9) & (p["frame"] >= 105), "kit"] = "official"
    p2, tl2, n = T.consolidate_runs(p, tl, 25.0, 105.0, 68.0)
    assert n == 0
    assert (_owner(p2, tl2)[p2["frame"] >= 100] < 0).all()


def _object_fixture():
    """Player 5 (tracklet 0) runs, then his track stays on a still 11 px box read
    as gk_a (a bag) from frame 100. Player 6 (tracklet 2) kneels still in a
    small box but in his own kit. Eight others stand around at full size."""
    rows = []
    for f in range(140):
        for k in range(8):
            rows.append(dict(frame=f, tracklet=10 + k, x1=50.0 * k, y1=100.0, x2=50.0 * k + 13, y2=133.0,
                             pitch_x=10.0 + 5 * k, pitch_y=50.0, kit="team_b", conf=0.8))
        if f < 100:
            rows.append(dict(frame=f, tracklet=0, x1=500.0 + f, y1=300.0, x2=513.0 + f, y2=333.0,
                             pitch_x=40 + f / 25, pitch_y=30.0, kit="team_a", conf=0.8))
        else:
            rows.append(dict(frame=f, tracklet=0, x1=600.0, y1=322.0, x2=611.0, y2=333.0,
                             pitch_x=44.0, pitch_y=30.0, kit="gk_a", conf=0.25))
        rows.append(dict(frame=f, tracklet=2, x1=700.0, y1=320.0, x2=712.0, y2=333.0,
                         pitch_x=60.0, pitch_y=20.0, kit="team_a", conf=0.6))
    p = pd.DataFrame(rows)
    tl = T.summarize(p, 25.0, 105.0, 68.0)
    tl["identity"] = tl["tracklet"].map({0: 5, 2: 6}).fillna(-1).astype(int)
    tl["team"] = np.where(tl["identity"] >= 0, "team_a", "")
    tl["link"] = np.where(tl["identity"] >= 0, "anchored", "")
    return p, tl


def test_unname_static_objects_takes_a_still_bag_off_the_player():
    """#109: the still, ball-sized, wrong-kit end of player 5's track is unnamed;
    his running part and player 6 kneeling in his own kit keep their names."""
    p, tl = _object_fixture()
    p2, tl2, n = T.unname_static_objects(p, tl, 25.0, 105.0, 68.0)
    assert n == 40
    own = _owner(p2, tl2)
    assert (own[p2["kit"] == "gk_a"] < 0).all()
    assert (own[(p2["frame"] < 100) & (p2["pitch_y"] == 30.0)] == 5).all()
    assert (own[p2["pitch_y"] == 20.0] == 6).all()
    assert set(tl2.loc[tl2["identity"] == 5, "link"]) == {"anchored"}


def test_unname_static_objects_keeps_a_moving_small_box():
    p, tl = _object_fixture()
    m = (p["tracklet"] == 0) & (p["frame"] >= 100)
    p.loc[m, "pitch_x"] = 44.0 + (p.loc[m, "frame"] - 100) / 10  # moving: a player, not a bag
    _, _, n = T.unname_static_objects(p, tl, 25.0, 105.0, 68.0)
    assert n == 0
