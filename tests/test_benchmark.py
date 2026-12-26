"""tools/benchmark.py (issue #75): score / compare / run on a synthetic match."""
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import pytest

import benchmark as B
from _common import load_tracks

FPS = 25.0
N = 400  # frames 0..399
MID = "bm"
HEIGHTS = (25.0, 40.0, 60.0, 90.0)


def player_rows(tid, frames, x0, y0, h, status="detected", rng=None, vx=1.5):
    frames = np.asarray(frames, int)
    x = x0 + vx * frames / FPS + (rng.normal(0, 0.03, len(frames)) if rng is not None else 0)
    y = np.full(len(frames), y0, float)
    px = x * 10
    return pd.DataFrame({"frame": frames, "t_s": frames / FPS, "track_id": tid, "class": "player",
                         "x1": px - h / 4, "y1": 500 - h, "x2": px + h / 4, "y2": 500.0,
                         "foot_x": px, "foot_y": 500.0, "conf": 0.9, "pitch_x": x, "pitch_y": y,
                         "status": status, "tracklet": tid * 10})


def write_match(root, full=True):
    """tmp/<MID>/ + config/ for 22 identities walking along y lines; team_b
    stands 1 m from its team_a counterpart (crowding 1)."""
    rng = np.random.default_rng(1)
    tmp, cfg = root / "tmp", root / "config"
    d = tmp / MID
    d.mkdir(parents=True)
    cfg.mkdir()
    (d / "meta.json").write_text(json.dumps({"match_id": MID, "fps": FPS, "frame_count": N}))
    parts, players = [], {}
    for team, base in (("team_a", 0), ("team_b", 100)):
        for n in range(1, 12):
            tid = base + n
            x0, y0 = 5.0 + 4 * n + (1.0 if base else 0.0), 10.0 + 4 * n
            h = HEIGHTS[n % 4]
            frames = np.arange(N)
            if tid == 2:  # 30-frame gap, filled (interpolated)
                frames = frames[(frames < 100) | (frames >= 130)]
                parts.append(player_rows(tid, range(100, 130), x0, y0, h, "interpolated"))
            if tid == 3:  # 50-frame gap left unknown (no rows)
                frames = frames[(frames < 200) | (frames >= 250)]
            if tid == 102:  # absorbed for 11 frames
                frames = frames[(frames < 50) | (frames > 60)]
                parts.append(player_rows(tid, range(50, 61), x0, y0, h, "absorbed"))
            parts.append(player_rows(tid, frames, x0, y0, h, rng=rng))
            players[f"{team[-1]}{n}"] = {"team": team, "number": n, "name": f"P{tid}", "track_ids": [tid],
                                         "role": "GK" if n == 1 else "CM", "coverage": 1.0, "tracklets": 1}
    parts.append(player_rows(10001, range(0, 40), 80.0, 60.0, 30.0))   # unidentified fragment
    parts.append(player_rows(20001, range(0, N), 50.0, 34.0, 50.0))    # referee (ignored)
    ball = pd.DataFrame({"frame": np.arange(0, N, 2), "track_id": -1, "class": "ball", "x1": 0.0, "y1": 0.0,
                         "x2": 4.0, "y2": 4.0, "pitch_x": 50.0, "pitch_y": 30.0, "conf": 0.5})
    tracks = pd.concat(parts + [ball], ignore_index=True).sort_values(["frame", "class", "track_id"])
    tracks.to_parquet(d / "tracks.parquet", index=False)
    if not full:
        return tmp, cfg
    pm = {"match_id": MID, "window": {"start_frame": 0, "end_frame": N - 1},
          "track_to_player": {str(v["track_ids"][0]): k for k, v in players.items()}, "players": players,
          "unidentified_tracks": [10001], "ignored_tracks": [{"track_id": 20001, "reason": "official"}],
          "identified_detection_fraction": 0.97, "link_stability": {"team_a": 0.9, "team_b": None}}
    (d / "player_map.json").write_text(json.dumps(pm))
    # identity 2: plausible hand-off; identity 5: a 20 m jump in 0.4 s, fragile
    links = pd.DataFrame([
        dict(tracklet=20, identity=2, start=0, end=99, entry_x=9.0, entry_y=18.0, exit_x=15.0, exit_y=18.0,
             stability=np.nan),
        dict(tracklet=21, identity=2, start=130, end=399, entry_x=16.8, entry_y=18.0, exit_x=25.0, exit_y=18.0,
             stability=1.0),
        dict(tracklet=50, identity=5, start=0, end=199, entry_x=25.0, entry_y=30.0, exit_x=37.0, exit_y=30.0,
             stability=np.nan),
        dict(tracklet=51, identity=5, start=210, end=399, entry_x=57.0, entry_y=30.0, exit_x=60.0, exit_y=30.0,
             stability=0.67),
        dict(tracklet=99, identity=-1, start=0, end=39, entry_x=80.0, entry_y=60.0, exit_x=82.0, exit_y=60.0,
             stability=np.nan),
    ])
    links.to_parquet(d / "identity_links.parquet", index=False)
    pd.DataFrame({"track_id": [2, 3, 102], "start": [99, 199, 49], "end": [130, 250, 61], "lo": [100, 200, 50],
                  "hi": [129, 249, 60], "n_missing": [30, 50, 11], "missing_s": [1.2, 2.0, 0.44],
                  "kind": ["interpolated", "unknown", "absorbed"], "duel": [False, False, True]}).to_parquet(
        d / "gaps.parquet", index=False)
    pd.DataFrame({"frame": np.arange(N), "pitch_x": 50.0, "pitch_y": 30.0,
                  "interp": np.arange(N) % 4 == 1}).query("frame % 4 != 3").to_parquet(
        d / "ball_track.parquet", index=False)
    (d / "possession.json").write_text(json.dumps({"team_a_time_pct": 60.0, "team_b_time_pct": 40.0,
                                                   "team_a_pct": 58.0, "team_b_pct": 42.0}))
    (d / "verification.json").write_text(json.dumps({"events_possession_agree": "7/10",
                                                     "events_named_player_nearest_ball": "2/4"}))
    (d / "events.json").write_text(json.dumps({
        "events": 50, "spells": 60, "counts": {"team_a": {"pass": 30}, "team_b": {"pass": 10}},
        "opta_shots": {"opta_shots": 4, "found": 3, "recall": 0.75, "team_ok": 3, "detected": 5,
                       "unmatched_detections": 2},
        "pass_share": {"ours": {"team_a": 0.75, "team_b": 0.25}, "opta_full_match": {"team_a": 0.7, "team_b": 0.3}}}))
    (d / "detections_meta.json").write_text(json.dumps({"weights": "yolo.pt", "players_per_frame": 21.5}))
    (cfg / f"{MID}_reference.json").write_text(json.dumps(
        {"full_match_team_stats": {"possession_pct": {"team_a": 71.2, "team_b": 28.8}}}))

    def box(tid, f):
        r = tracks[(tracks["track_id"] == tid) & (tracks["frame"] == f)].iloc[0]
        return [float(r.x1), float(r.y1), float(r.x2), float(r.y2)]
    anchors = [
        {"team": "team_a", "number": 4, "frame": 50, "box": box(4, 50)},        # hit
        {"team": "team_a", "number": 6, "frame": 50, "box": box(7, 50)},        # box is No. 7: wrong player
        {"team": "team_b", "number": 9, "frame": 50, "box": [0, 0, 5, 5]},      # no box there
        {"team": "team_b", "number": 99, "frame": 50, "box": box(109, 50)},     # not in the player map
    ]
    (cfg / f"{MID}_identity_anchors.json").write_text(json.dumps({"anchors": anchors}))
    # hand fix: delete No. 7's boxes on frames 300-309
    (cfg / f"{MID}_track_edits.json").write_text(json.dumps(
        {"version": 1, "match_id": MID, "base": None,
         "edits": [{"id": 1, "kind": "delete", "frame": 300, "to": 309, "tid": 7}]}))
    return tmp, cfg


def snapshot(*dirs):
    out = {}
    for d in dirs:
        for p in sorted(d.rglob("*")):
            st = p.stat()
            out[str(p)] = (p.is_dir(), st.st_size, st.st_mtime_ns,
                           None if p.is_dir() else hashlib.sha1(p.read_bytes()).hexdigest())
        out[str(d)] = d.stat().st_mtime_ns
    return out


def run_score(tmp, cfg, out, label="base", extra=()):
    rc = B.main(["score", "--match-id", MID, "--tmp-dir", str(tmp), "--config-dir", str(cfg), "--label", label,
                 "--out-dir", str(out), "--holdout-n", "40", *extra])
    assert rc == 0
    files = sorted((out / MID).glob(f"*_{label}.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text()), files[0]


def test_score_structure_and_values(tmp_path, capsys):
    tmp, cfg = write_match(tmp_path)
    res, path = run_score(tmp, cfg, tmp_path / "bench")
    assert path.name.endswith("_base.json") and len(path.name.split("_")[0]) == 8
    for k in ("provenance", "coverage", "identity", "possession", "events", "ball", "jitter", "interpolation",
              "slices", "ground_truth", "runs"):
        assert k in res, k
        assert res[k].get("status") not in ("error",), (k, res[k])
    prov = res["provenance"]
    assert prov["fps"] == FPS and prov["window"]["start_frame"] == 0 and prov["window"]["end_frame"] == N - 1
    assert prov["versions"]["numpy"] == np.__version__
    assert prov["inputs"]["tmp/tracks.parquet"]["bytes"] > 0 and prov["inputs"]["tmp/events.json"]
    assert prov["detections_meta"]["weights"] == "yolo.pt"
    assert prov["track_edits"]["applied"] is True

    cov = res["coverage"]
    pp = cov["per_player"]
    assert pp["a2"]["interpolated"] == pytest.approx(30 / N)
    assert pp["a3"]["unknown"] == pytest.approx(50 / N)
    assert pp["b2"]["absorbed"] == pytest.approx(11 / N)
    assert pp["a7"]["detected"] == pytest.approx((N - 10) / N)  # the hand-deleted frames count as unknown
    assert pp["a5"]["detected"] == 1.0
    total = 22 * N
    assert cov["detected_share"] == pytest.approx((total - 30 - 50 - 11 - 10) / total, abs=1e-4)
    assert set(cov["per_team"]) == {"team_a", "team_b"}
    assert sum(cov["per_team"]["team_a"]["frames_by_status"].values()) == 11 * N
    assert cov["gaps"]["by_kind"] == {"interpolated": 1, "unknown": 1, "absorbed": 1}

    idn = res["identity"]
    assert idn["links"]["links"] == 2 and idn["links"]["implausible"] == 1 and idn["links"]["fragile"] == 1
    assert idn["links"]["per_team"]["team_b"]["links"] == 0
    assert idn["unidentified_tracks"] == 1 and idn["link_stability"]["team_a"] == 0.9
    assert "separability" in idn["role_separability"]["team_a"]
    ac = idn["anchor_consistency"]
    assert (ac["hits"], ac["total"], ac["wrong_player"], ac["no_box_iou"], ac["unknown_player"]) == (1, 4, 1, 1, 1)
    assert "not held-out" in ac["note"].lower() or "NOT held-out" in ac["note"]

    pos = res["possession"]
    assert pos["team_a_time_pct_abs_error"] == pytest.approx(11.2)
    assert pos["opta_events"]["possession_agree"] == {"k": 7, "n": 10, "rate": 0.7}
    assert res["events"]["opta_shots"]["recall"] == 0.75
    assert res["events"]["pass_share_team_a_abs_error"] == pytest.approx(0.05)

    b = res["ball"]  # frames %4: 0,2 detected; 1 interp; 3 missing
    assert b["detected_share"] == 0.5 and b["interpolated_share"] == 0.25

    j = res["jitter"]
    assert 0 < j["speed_p50"] < j["speed_p95"] <= j["speed_p99"] < 10
    assert j["steps_over_10mps_share"] == 0 and j["accel_p95"] > 0

    it = res["interpolation"]["per_gap_s"]
    assert set(it) == {"1", "3", "5"}
    assert it["1"]["n"] == 40 and it["1"]["rts_median_m"] < 0.5 and it["1"]["linear_median_m"] < 0.5

    sl = res["slices"]
    assert set(sl["box_height"]) >= {"<30px", "30-50px", "50-80px", ">=80px"}
    assert all(sl["box_height"][k]["rows"] > 0 for k in ("<30px", "30-50px", "50-80px", ">=80px"))
    assert sl["crowding"]["1"]["rows"] > 0  # each team_b player stands 1 m from his counterpart
    assert sum(v.get("link_links", 0) for v in sl["crowding"].values()) == 2

    assert res["ground_truth"]["idf1"]["status"].startswith("needs ground-truth")
    assert res["runs"]["summary"]["status"] == "unavailable"
    out = capsys.readouterr().out
    assert "coverage: detected share" in out and "Wrote" in out


def test_score_is_read_only(tmp_path):
    tmp, cfg = write_match(tmp_path)
    before = snapshot(tmp, cfg)
    run_score(tmp, cfg, tmp_path / "bench")
    assert snapshot(tmp, cfg) == before


def test_missing_artifacts_are_unavailable_not_errors(tmp_path):
    tmp, cfg = write_match(tmp_path, full=False)  # meta + tracks only
    before = snapshot(tmp, cfg)
    res, _ = run_score(tmp, cfg, tmp_path / "bench")
    for k in ("coverage", "identity", "possession", "events", "ball", "jitter", "interpolation", "slices"):
        assert res[k]["status"] == "unavailable", (k, res[k])
        assert res[k]["reason"]
    assert res["provenance"]["inputs"]["tmp/player_map.json"] is None
    assert snapshot(tmp, cfg) == before

    # player map but no optional artifacts: tracks-based sections work, the rest are unavailable
    pm = {"window": {"start_frame": 0, "end_frame": N - 1},
          "players": {"a1": {"team": "team_a", "number": 1, "track_ids": [1]},
                      "b1": {"team": "team_b", "number": 1, "track_ids": [101]}}}
    (tmp / MID / "player_map.json").write_text(json.dumps(pm))
    res, _ = run_score(tmp, cfg, tmp_path / "bench2")
    assert res["coverage"]["detected_share"] == 1.0
    assert res["coverage"]["gaps"]["status"] == "unavailable"
    assert res["identity"]["links"]["status"] == "unavailable"
    assert res["identity"]["anchor_consistency"]["status"] == "unavailable"
    for k in ("possession", "events", "ball"):
        assert res[k]["status"] == "unavailable"
    assert res["slices"]["links"]["status"] == "unavailable"
    assert res["jitter"]["steps"] > 0


def test_lean_read_applies_edits_like_load_tracks(tmp_path):
    tmp, cfg = write_match(tmp_path)
    inp = B.Inputs(MID, tmp, cfg)
    lean, info = B.read_tracks(inp)
    assert info["applied"] and info["edits"] == 1
    cols = ["frame", "track_id", "pitch_x"]
    ref = load_tracks(MID, tmp, cfg, columns=cols + ["class"])
    a = lean[lean["class"] == "player"][cols].sort_values(cols).reset_index(drop=True)
    b = ref[ref["class"] == "player"][cols].sort_values(cols).reset_index(drop=True)
    assert len(a) == len(b)
    assert (a["frame"].to_numpy() == b["frame"].to_numpy()).all()
    assert np.allclose(a["pitch_x"].to_numpy(), b["pitch_x"].to_numpy(), atol=1e-4)
    assert not ((lean["track_id"] == 7) & lean["frame"].between(300, 309)).any()


def test_crowding_counts_others_within_radius():
    frames = np.array([0, 0, 0, 1, 1, 2])
    xy = np.array([[0, 0], [1.5, 0], [10, 0], [0, 0], [3, 0], [5, 5]], float)
    assert B.crowding(frames, xy, budget=4).tolist() == [1, 1, 0, 0, 0, 0]


def test_compare_flags_better_side(tmp_path, capsys):
    a = {"coverage": {"detected_share": 0.8, "per_player": {"a1": {"detected": 0.9}}},
         "identity": {"links": {"fragile_share": 0.2, "implausible": 4}},
         "jitter": {"speed_p95": 6.0, "speed_p50": 1.0}, "provenance": {"fps": 25}}
    b = {"coverage": {"detected_share": 0.85, "per_player": {"a1": {"detected": 0.95}}},
         "identity": {"links": {"fragile_share": 0.3, "implausible": 4}},
         "jitter": {"speed_p95": 5.0, "speed_p50": 1.2}, "provenance": {"fps": 50}}
    rows = {r[0]: r for r in B.compare(a, b)}
    assert rows["coverage.detected_share"][4] == "B"
    assert rows["identity.links.fragile_share"][4] == "A"
    assert rows["identity.links.implausible"][4] == "="
    assert rows["jitter.speed_p95"][4] == "B"
    assert rows["jitter.speed_p50"][4] == ""  # no better direction
    assert not any(k.startswith("provenance") or "per_player" in k for k in rows)
    assert "coverage.per_player.a1.detected" in {r[0] for r in B.compare(a, b, show_all=True)}
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a))
    pb.write_text(json.dumps(b))
    assert B.main(["compare", str(pa), str(pb)]) == 0
    out = capsys.readouterr().out
    assert "coverage.detected_share" in out and "better in B" in out


def test_run_records_and_score_picks_them_up(tmp_path):
    bench = tmp_path / "bench"
    code = "x = bytearray(60_000_000); import time; time.sleep(0.8)"
    rc = B.main(["run", "--label", "base", "--match-id", MID, "--out-dir", str(bench), "--",
                 sys.executable, "-c", code])
    assert rc == 0
    rc = B.main(["run", "--label", "base", "--match-id", MID, "--out-dir", str(bench), "--",
                 sys.executable, "-c", "import sys; sys.exit(3)"])
    assert rc == 3
    B.main(["run", "--label", "other", "--match-id", MID, "--out-dir", str(bench), "--", sys.executable, "-c", "0"])
    recs = [json.loads(ln) for ln in (bench / MID / "runs.jsonl").read_text().splitlines()]
    assert [r["exit_code"] for r in recs] == [0, 3, 0]
    r0 = recs[0]
    assert r0["command"][:2] == [sys.executable, "-c"] and r0["wall_s"] >= 0.8
    assert r0["peak_rss_mb"] > 50
    assert "peak_gpu_mb" in r0 and "gpu" in r0

    tmp, cfg = write_match(tmp_path)
    res, _ = run_score(tmp, cfg, bench)
    assert len(res["runs"]["records"]) == 2
    s = res["runs"]["summary"]
    assert s["n_runs"] == 2 and s["failed_runs"] == 1 and s["peak_rss_mb"] > 50


def test_coverage_counts_substitutes_only_while_on_pitch():
    """A substitute (on at frame 60) and the player he replaced (off at 60)
    are each judged over their own time on the pitch, and the half-time gap
    between periods counts for nobody."""
    rows = []
    for f in range(0, 60):
        rows.append((f, 1))            # a6 plays 0-59, detected every frame
    for f in range(60, 100):
        if f % 2 == 0:
            rows.append((f, 15))       # a24 on at 60, detected every other frame
    df = pd.DataFrame(rows, columns=["frame", "track_id"])
    df["class"] = "player"
    df["status"] = "detected"
    pm = {"players": {"a6": {"team": "team_a", "track_ids": [1], "off": {"frame": 60}},
                      "a24": {"team": "team_a", "track_ids": [15], "on": {"frame": 60}}},
          "periods": {"first_half": {"start_frame": 0, "end_frame": 49},
                      "second_half": {"start_frame": 50, "end_frame": 99}}}
    T = B.Tracks(df, pm, (0, 99))
    cov = B.coverage(T)
    assert cov["per_player"]["a6"]["detected"] == 1.0
    assert cov["per_player"]["a24"]["detected"] == 0.5
    assert cov["overall"]["player_frames"] == 100


def test_fragile_is_unavailable_without_link_stability():
    H = pd.DataFrame({"player": ["a2", "a2"], "team": ["team_a"] * 2, "track_id": [2, 2],
                      "frame": [10, 20], "gap_s": [0.1, 0.1], "dist_m": [1, 5], "speed": [1, 50],
                      "implausible": [False, True], "fragile": [False, False],
                      "stability": [np.nan, np.nan]})

    class Inp:
        pm = {"players": {}, "unidentified_tracks": [], "ignored_tracks": []}
    out = B.identity(Inp(), None, H)
    assert out["links"]["fragile"] is None and "fragile_note" in out["links"]
    assert out["links"]["implausible"] == 1


def test_linking_gap_counts_free_same_kit_boxes_against_missing_outfielders():
    """#101. Sampled at frames 0 and 25 (1 s at 25 fps). a2 is missing at 25
    while a free team_a box stands on the pitch (linking gap); a3 is missing
    at 0 with no free box (no box). The keeper being missing doesn't count,
    nor do a team_b-kit box, a box off the pitch or one off-sample."""
    rows = [
        (0, 1, 50, 30, "gk_a"), (0, 2, 40, 30, "team_a"),             # a3 missing at 0
        (25, 3, 45, 30, "team_a"),                                     # a2, a1 (GK) missing at 25
        (25, 10001, 41, 31, "team_a"),                                 # free, on pitch: the gap
        (25, 10002, 30, 30, "team_b"),                                 # free but the other kit
        (0, 10003, 50, 80, "team_a"),                                  # free but 12 m off the pitch
        (10, 10004, 20, 20, "team_a"),                                 # not a sampled frame
    ]
    df = pd.DataFrame(rows, columns=["frame", "track_id", "pitch_x", "pitch_y", "kit"])
    df["class"] = "player"
    df["status"] = "detected"
    df["kit"] = df["kit"].astype("category")
    pm = {"players": {"a1": {"team": "team_a", "role": "GK", "track_ids": [1]},
                      "a2": {"team": "team_a", "role": "CB", "track_ids": [2]},
                      "a3": {"team": "team_a", "role": "CM", "track_ids": [3]}}}
    T = B.Tracks(df, pm, (0, 49), fps=25.0)
    out = B.linking_gap(T)["outfield"]
    assert out["player_frames"] == 4 and out["detected"] == 2
    assert out["linking_gap"] == 1 and out["no_box"] == 1
    assert out["linking_gap_share"] == 0.25 and out["detected_share"] == 0.5
    # a2 was 1 m away a second before: he could be the free box
    assert out["reachable_gap"] == 1 and out["reachable_gap_share"] == 0.25


@pytest.mark.parametrize("box, want", [((50, 30), 1), ((60, 30), 0), ((41, 58), 0)])
def test_reachable_gap_needs_a_box_he_could_run_to(box, want):
    """a2 is seen at (40, 30) at 0 s and (40, 30) at 2 s: at 1 s he can be 11 m away, not 20 or 28."""
    rows = [(0, 2, 40, 30), (0, 3, 45, 30), (25, 3, 45, 30), (25, 10001, *box), (50, 2, 40, 30), (50, 3, 45, 30)]
    df = pd.DataFrame(rows, columns=["frame", "track_id", "pitch_x", "pitch_y"]).assign(
        **{"class": "player", "status": "detected", "kit": "team_a"})
    pm = {"players": {"a2": {"team": "team_a", "role": "CB", "track_ids": [2]},
                      "a3": {"team": "team_a", "role": "CM", "track_ids": [3]}}}
    out = B.linking_gap(B.Tracks(df, pm, (0, 74), fps=25.0))["outfield"]
    assert out["linking_gap"] == 1 and out["reachable_gap"] == want
    assert B.direction("linking_gap.outfield.reachable_gap_share") == -1
