# Stopframe roadmap: local AI football analysis (epic #73)

This is the working record for epic #73: where the system stands, what limits it,
the order of work, the decisions made, and every experiment with its result.
Update it whenever a sub-issue lands or an experiment finishes. A finding goes
here only with numbers or an explicit "not measured".

Last full audit: 2026-12-19 (#74).

---

## 1. Architecture as it stands

### 1.1 Two pipelines, one contract

Each stage is a script in `tools/`. It reads the files the previous stage wrote
and writes its own, so any stage can be re-run or replaced alone. The Stopframe
app (`app/`) runs the same scripts as background jobs. Stage definitions are in
`app/catalog.py`.

**Broadcast / tactical-camera pipeline** (`workflows/track_identities.md`). This
is the one used for Man City v Spurs and Korea v Czechia:

| Step | Stage | Script | Lane | Needs → produces |
|---|---|---|---|---|
| 1 | Detect | `detect_frames.py` | GPU (heavy) | meta → `detections.parquet` |
| 2 | Calibrate (auto) | `calibrate_auto.py` | CPU | meta, calibration seed → `frame_homographies.npz` |
| 3 | Track identities | `track_identities.py` | CPU | detections, homographies → `tracks.parquet`, `team_map.json`, `player_map.json`, `identity_links.parquet` |
| 4 | Track ball | `track_ball.py` | light | tracks → `ball_track.parquet` (+ rewrites ball rows of tracks) |
| 5 | Possession / events | `compute_possession.py`, `detect_events.py` | light | tracks, team_map, ball → `possession*.{json,parquet}`, `events.{json,parquet}` |
| 6–12 | Physical, clips, verify, compare, positions, renders, exports, report | various | mixed | read tracks (+ the above) |

**Report pipeline** (`workflows/generate_match_report.md`, older, for handheld or
Veo-style footage): `run_tracking.py` (YOLO + BoT-SORT) → `stitch_tracks.py` →
`assign_teams.py` → manual calibration / roster → `assign_identities.py` → the
same downstream stages.

### 1.2 File contracts (the parts the epic must not break)

| File | Producer | Key content |
|---|---|---|
| `.tmp/<id>/meta.json` | `ingest_video.py` | video path, fps, frame_count, width, height |
| `detections.parquet` | `detect_frames.py` | frame, t_s, class (player\|ball), x1..y2, foot_x, foot_y, conf, shirt/shorts Lab colour. Chunked and resumable (`detections/chunk_*.parquet`) |
| `frame_homographies.npz` | `calibrate_auto.py` | frames, H, status (0 snapped, 1 flow, 2 re-acquired, 3 lost) |
| `tracks.parquet` | `track_identities.py` (or `run_tracking.py`) | frame, t_s, track_id, class, x1..y2, foot_x, foot_y, conf (+ broadcast: identity, kit, pitch_x/y, tracklet, p_team_a, status) |
| `team_map.json` / `player_map.json` | `track_identities.py` | team per track; track→player, ignored_tracks, link stability, manual anchors |
| `config/<id>_track_edits.json` | Stopframe Tracking tab | hand fixes, applied on every `_common.load_tracks()` |
| `config/<id>_identity_anchors.json` | Lines/Tracking tab, calibration clips | named boxes {team, number, name, frame, box, track_id} |
| `config/<id>_reference.json` | by hand | Opta stats, lineups, timestamped first-half events |

**Track id scheme:** team A 1–11 (1 = GK), team B 101–111 (101 = GK), others
10000 + tracklet, ball −1. Edit-created ids start at 700000 and 900000.

**Manual edits:** `load_tracks()` applies them by default. Tools that *rewrite*
`tracks.parquet` must read the raw file. Today they all use `pd.read_parquet`
directly, not `load_tracks(edits=False)`; nothing calls `edits=False`. A new
stage that rewrites tracks must do the same, or fixes get baked in.

### 1.3 Where new models plug in

| Epic item | Insertion point | Contract to honour |
|---|---|---|
| Better person / ball detector (#81, #85) | `detect_frames.py --weights`. A non-Ultralytics model needs an adapter that writes the same `detections.parquet` columns | detections schema, incl. kit colour columns |
| Alternative tracklet builder (#83) | `track_identities.build_tracklets()` (or a precomputed `tracklets_cache.parquet` with `--reuse-tracklets`) | tracklet table the linker reads |
| Appearance re-ID (#82) | Extra term in `link_edges()` cost (plain flow) and in `shape_costs()` (anchored ILP, `link_anchored()`) | existing flow / ILP stays; flag-gated |
| Ball trajectory (#85) | `track_ball.py` candidate filter + per-frame pick | `ball_track.parquet`, ball rows of tracks |
| Pose (#76, #79) | New stage after step 3: reads `load_tracks()` boxes (edits applied), writes `poses.parquet` | must not touch tracks; new artifact key |
| Pose ground point (#84) | `tools/pose_ground.py` → `pose_ground.parquet`; `track_identities.py --pose-ground` (off by default) | same tracks columns; boxes untouched |
| Event classifier (#7) | Next to the rules in `detect_events.py` | `events.parquet` |
| Local AI (#88) | New optional layer that reads finished artifacts only | nothing downstream depends on it |

**Adding a stage to Stopframe:** one `Stage(...)` entry in `app/catalog.py`. List
every CLI flag as a `Param`: `build_args` rejects undeclared keys. Add a new key
in `app/matches.py:artifact_paths` for each new output, and in `DOWNLOADABLE` if
it should be downloadable. Jobs run as `python -u tools/<script>` from the repo
root. `heavy=True` puts the job in the GPU lane and `cpu_heavy=True` in the CPU
lane; both get `nice`/`ionice` and wait while the media-busy check says
something is playing. Progress bars come from `PROGRESS done/total` lines
(`_common.Progress`). Stage status is blocked, done or stale, judged by file
times.

**Skeleton overlay:** the Tracking tab reads boxes from
`GET /api/matches/{id}/tracking/frames` (`app/tracking.py:frames()`) and draws an
SVG over the frame in `app/static/tracking.js:draw()`, whose viewBox is native
video pixels. A pose overlay is an extra per-frame field there plus a polyline
block in `draw()`.

---

## 2. Measured state (last recorded numbers)

These come from different dates and pipeline versions. #75 re-measures all of
them in one run, on one code version, as the baseline.

**Man City v Spurs, first half (70,284 frames, 22 players):**

| Measure | Value | When / source |
|---|---|---|
| Calibration locked | 70,284 / 70,284 frames | 2026-11-03, workflow |
| Calibration jitter | p50 0.008 m, p99 0.037 m, no frame-to-frame jumps over 1.5 m; team players off the pitch 1.5% | 2026-12-20, #86 `calibration_report.py` |
| Player-frames from real detections | 80.3% (+3.1 filled by #47) | 2026-11-25, #51 |
| Detected coverage after the #48 duel linker | 84.1% | 2026-11-25, #48 |
| Link stability under perturbation | City 70.5%, Spurs 62.2% (later runs 0.70 / 0.62; overlap-25 variant 0.81 / 0.81) | workflow; #35 runs |
| Possession, City | 60.7% (base ball) → 65% held-out with fine-tuned ball (Opta 71.2% full match) | workflow; #7 |
| Opta events with agreeing possession | 18 / 23 | workflow |
| Shots found | 4 / 13 | #7 |
| Turnovers matched | 72 / 76 | #7 |
| Ball located (detected) | 44.6% base, 48.1% fine-tuned (held-out minutes 35–47, November code); see the 2027-01-02 experiment for how many of those are really the ball | #7 |
| Short-gap fill error (Kalman/RTS) | p95 0.96 m at 3 s (straight line 1.76 m) | #47 |
| Formation-vote position of a hidden player | median 1.2 m (5 s hidden), 3.1 m (20 s), 5.7 m (60 s) | #51 |
| Detection runtime | ~55 min/half on the laptop iGPU (36 ms/frame OpenVINO); pphub GTX 1060 not yet benchmarked for detection | workflow |
| Ball fine-tune training | batch 4 at 1280: 3.6 GB VRAM, 41 min on the 1060. Batch 8 needs 5.9 GB (too much) | workflow |

**Korea v Czechia:** tracked both halves with substitutions (#56). No
tracking benchmark numbers recorded yet. Calibration (#86, both halves,
179,835 frames): 99.7% snapped, 601 chained wide-view frames, jitter p50
0.007 m / p99 0.05 m, no jumps, team players off the pitch 2.5% (huddles at
stoppages and substitutes warming up, checked on the video).

### 2.1 Where accuracy is lost: biggest first (#51, Man City H1)

Of the 19.7% of player-frames without a real detection:

| Cause | % of all player-frames | Fixable by |
|---|---|---|
| **Linker miss:** player detected in their own kit, in view, not linked | **8.9** | **the existing linker:** partial-tracklet links (≈4.6), cost-term review (≈3.9) |
| Off camera (mostly keepers) | 3.6 | nothing visual; estimate only |
| No box near the estimated spot | 3.5 | detector (fine-tune), part estimate error |
| Merged / occluded in another player's box | 1.0 | duel filler (#48), pose (#84) maybe |
| Dropped by tracker (conf < 0.15) | 0.9 | `--min-conf 0.10` (≈0.5 points, cheap) |
| Edge of view | 0.7 | — |
| Tracklet split / never joined | 0.8 | tracklet builder (#83) |
| Kit unclear / wrong | 0.2 | re-ID (#82) |

**The main audit finding:** the biggest single loss is in identity *linking*, not
detection. Up to ≈8.5 points can be won back inside `track_identities.py`, with
no new model. That is cheaper and more certain than any model swap, and it
points the epic's tracking phase at linker work (#94), then #82/#83, before a
detector change (#81).

### 2.2 Known limits

- **Long-term identity drift:** chains swap among rotating players over
  minutes. Calibration clips plus the anchored ILP (#46) fix this where names
  exist. Without anchors, names are role-inferred and only indicative.
- **Ball at goals:** the ball in the net or goal mouth is missed and a false ball
  wins. Shots: 4/13. A lofted ball projects long (ground assumption).
- **Keepers:** off camera most of the time on a ball-following camera (Ederson
  87% missing).
- **Event classifier:** only 23 Opta events in H1, too few to train on (#7 is
  waiting on the owner's decision).
- **Objects read as players:** a still bag, cone or pitchside camera the
  detector calls a person can take a name from the track that ran onto it
  (#109). Boxes that are the ball are dropped; other objects need the
  detector retrain (#81). The rules and the re-ID check tried in #109 also
  caught real crouching players.
- **Head/skin appearance cue:** tried and rejected. At ~30 px the head reads as
  shirt colour (workflow). Re-ID (#82) must prove itself on these pixel sizes.

---

## 3. Verification and benchmark tooling (today)

| Tool | Measures | Output |
|---|---|---|
| `verify_tracking.py` | per-player coverage, implausible hand-offs (> vmax), link stability, kit consistency, role separability; possession at Opta event windows; named player nearest the ball | `verification.json`, `outputs/verification/<id>/*.csv`, contact sheets |
| `compare_reference_stats.py` | possession, field tilt, distance, event checks vs published stats | `outputs/stats/<id>_vs_reference.csv` |
| `gap_status.py` | coverage shares by status (detected / interpolated / absorbed / unknown), gap lengths | `gap_status.json`, `gaps.parquet` |
| `detect_events.py` | shot / goal recall vs Opta, pass share | `events.json` |
| `contact_swaps.py` | identity swaps on a fixed contact set, comparable across runs | stdout / JSON |
| `interp_gaps.py` | hold-out fill error | in tests / reports |
| `calibration_report.py` | calibration line agreement, weak-snap runs, jitter and jumps in metres, team players off the pitch per minute (an independent check on the snap), distance between two calibration runs (`--compare`) | `runs/calibration_report/<id>/` report.json, per_minute.csv, timeline.png |

**Gaps the epic needs closed (#75, #78):**
- No single command, and no committed, comparable result file per run.
- No runtime or VRAM recording.
- Ground truth: the labelling page, clip picker and scores (detection P/R,
  IDF1/HOTA, names, ball) exist (`tools/ground_truth.py`, #78), but no frame is
  labelled yet. Joint labels and pose PCK exist too (`tools/pose_truth.py`: 40
  players per match, 12 joints, no drafted skeleton), also unlabelled. Compare
  pose models with `pose_truth.py score --backend a --backend b`. Pitch
  position error compares hand-clicked pitch markings with their true positions
  (`tools/pitch_truth.py`: 12 frames per match), unlabelled too. Still missing:
  a held-out match. Until then the only hand-made identity truth is the sparse identity
  anchors (~62 for Man City) and the calibration-clip names.
- No tests for `verify_tracking.main` or `compare_reference_stats.py`.

---

## 4. Environment and hardware (pphub, 2026-12-19)

| Item | State |
|---|---|
| GPU | GTX 1060 6 GB, compute 6.1 (Pascal), driver 580 |
| VRAM already used | ~1.9 GB permanently by the voice bot's Whisper large-v3 (int8). Kodi takes more while playing. **Budget for our jobs: ~3.5 GB** and keep ≥700 MB free |
| Python env | `.venv`: Python 3.12, torch 2.14.1+cu126, ultralytics 8.4.202 |
| Pins | `requirements.txt` pins torch 2.12.1 / ultralytics 8.4.89 (verified 2026-11-03 on 3.13): **the venv has drifted from the pins**. Re-pin once #75's baseline is recorded on the venv versions |
| Not installed | onnxruntime, rtmlib, mmpose, TensorRT, boxmot |
| Pascal caveats | FP16 runs, but Pascal consumer cards have no fast FP16 path: expect little speed-up. Recent TensorRT releases have dropped Pascal; confirm before planning on it (#87) |
| Hardware probe, presets, OOM fallback | `python tools/hardware.py`; see [hardware.md](hardware.md) (#87) |
| Data disk | `/srv/football-data` 15 GB cap (9.2 GB free on 2026-12-19) |
| Decoding | OpenCV `VideoCapture`. Random access by `CAP_PROP_POS_FRAMES` seek. PyAV only for writing |

---

## 5. Backlog (sub-issues of #73)

Priority order. Fin approves sub-issues (`approved` label) before they're worked
unattended. The model tier says who should do the work: routine work goes to
Sonnet workers; **Fable** marks research and modelling that should be escalated
rather than attempted with a weaker approach.

| # | Phase | Priority | Item | Depends on | Tier |
|---|---|---|---|---|---|
| #74 | 1 | Critical | This audit + roadmap | — | Opus |
| #75 | 1 | Critical | Baseline benchmark harness | #74 | Opus |
| #76 | 1 | High | Pose proof of concept (RTMPose-s/m vs YOLO26n-pose) | #75 | Opus → #80 |
| #77 | 1 | Medium | Licensing review | — | Sonnet/Opus |
| #78 | 1–2 | Critical | Ground-truth labels + held-out footage (needs Fin's time) | #75 | Opus + Fin |
| #79 | 2 | High | Pose stage for production + skeleton overlay | #76 | Sonnet |
| #80 | 2 | Medium | Pose accuracy on ~40 px players | #76, #78 | Fable |
| #81 | 2 | High | Detector upgrades + football fine-tune | #75, #78 | Opus / Fable |
| #82 | 2 | High | Re-ID embeddings in global linking | #75 | Fable |
| #83 | 2 | Medium | Alternative tracklet builders | #75 | Opus |
| #84 | 2 | Medium | Pose-assisted ground positioning | #79, #75 | Opus |
| #85 | 2 | High | Ball detector + trajectory (relates to #7) | #75, #78 | Fable |
| #86 | 2 | Medium | Calibration / camera-motion robustness | #75 | Fable |
| #87 | 2 | Medium | Hardware probe, presets, adaptive batch | #75, #76 | Sonnet |
| #88 | 3 | Medium | Local AI inference layer (off by default) | tracking | Opus / Fable |
| #89 | 3 | Medium | Local VLM/LLM model choice | #88 | Fable |
| #90 | 4 | Med–long | Tactical metrics layer | #75, #79 | Fable |
| #91 | 4 | Long | NL tactical Q&A with evidence | #88, #90 | Fable |
| #92 | 5 | Long | Continuous improvement / active learning | #75, #78 | Fable |
| #93 | 3–4 | Medium | Stopframe UI controls | #79, #87, #88 | Sonnet |

| #94 | 2 | **High** | Linker recovery from #51 (partial-tracklet links, cost-term review) | #75 | Opus / Fable |

**#94 was added by this audit.** It's worth up to ≈8.5 points of coverage with
no new model, so it should come before #81–#83.

---

## 6. Decisions log

| Date | Decision | Why |
|---|---|---|
| 2026-11-03 | Detect once and cache; everything downstream re-runs from artifacts | Detection is the only expensive step |
| 2026-11-25 | NMS-free detector head is the default (#49) | ~45% fewer fragments on the duel window |
| 2026-11-25 | Calibration clips + anchored ILP for named identities (#46) | the plain flow swapped most players between clips |
| 2026-12-19 | Epic #73 runs as a parent issue with sub-issues; nothing becomes default without a #75 benchmark win | epic instructions |
| 2026-12-19 | Pose PoC uses ONNX backends (rtmlib/onnxruntime) rather than full MMPose | avoids building mmcv against torch 2.14 / Pascal; to confirm in #76 |
| 2026-12-19 | Target with Fin: outfield players (keepers excluded) 95% tracked with the right name; linking gap to 0 (#101) | Fin, Telegram; coverage only counts if names are right, checked on held-out anchors (one calibration clip hidden at a time, 62 names on Man City) |
| 2026-12-19 | Path fill (`--partial-cone`) and team-shape bridging (`--shape-fill-max-s 60`) on by default (#101) | coverage up on both matches, held-out names 42 → 45/62, hand-offs about the same |
| 2026-12-19 | Re-ID (`--w-reid`) opt-in, not default (#82) | best names (48/62 with the path fill) but costs ~1.7 pp detected and needs a GPU embedding stage not yet in track_periods / the app |
| 2026-12-21 | Consolidation (`--consolidate`) on by default (#101) | linking gap down on both matches, held-out names 45 → 46/62, anchors and hand-offs about the same |
| 2026-12-22 | Ball-first box filter (`--ball-ratio 0.5`) on by default; no still-object or appearance rule (#109) | Fin's call: drop person boxes that are the ball, and leave bags and cones to the detector retrain (#81). Every box it catches is not a person; benchmarks unchanged |
| 2026-12-26 | Re-ID in the linker (`--w-reid 3`) stays off by default (#101) | Fin's call: 46 → 50/62 names is about the test's noise, coverage drops a little and every run would need a GPU embedding stage |
| 2026-12-26 | The #101 target (under 1%) counts only free boxes the missing player could have run to: `reachable_gap` in `benchmark.py` (2 m + 9 m/s from his last and next sighting) | Fin's call. Today's code, tracklets rebuilt: Man City H1 1.04% (0.87% on the 2026-12-22 tracklets), Korea 1.70% on 2026-12-22 |

## 7. Experiment log

One line per experiment: what, where (scratch path), result, kept or dropped.

| Date | Issue | Experiment | Result | Kept? |
|---|---|---|---|---|
| 2026-11-03 | — | Head skin/hair tone as identity cue | at ~30 px the head reads as shirt colour | dropped |
| 2026-11-03 | — | Role weights 0 / 0.5 / 2.5 / 4 | baseline 1.5 best; noisy landscape | 1.5 kept |
| 2026-11-04 | #35 | Linker variants (kit-split-other, contact cuts, overlap 25/50) | overlap 25: stability 0.81/0.81, coverage 0.894 vs 0.838, but more swaps on the fixed contact set (A 15/90 vs 11/87) | opt-in flags only |
| 2026-11-25 | #47 | Kalman/RTS fill ≤3 s; duel fill ≤10 s | p95 0.96 m at 3 s; 9/10 duel fills right | kept |
| 2026-11-25 | #48 | Duel-partner linking | coverage 83.5 → 84.1%, unidentified tracks 794 → 768 | kept |
| 2026-11-25 | #51 | Loss breakdown by cause | §2.1 | — |
| 2026-12-19 | #94 | fill_partial gaps up to 120 s, 10 rounds, reach 6 m/s + 2 m (`tmp-exp/link94`) | Man City detected 80.7 → 83.1%, hand-offs 75 → 60; Korea 72.9 → 76.3%, 249 → 183 | kept (PR #100) |
| 2026-12-19 | #82 | OSNet-AIN re-ID, team-centred, per-player cost in the anchored ILP (`tmp-exp/reid82`) | same-team rank-1 across clips 60% (chance 9%); held-out names 42 → 47/62 (w 10), 43 (w 1); w 10 costs ~1.5 pp detected | opt-in |
| 2026-12-19 | #101 | Linking-gap metric; path fill (reach cone, breaks at jumps, 8 m/s-consistent); team-shape bridging (`tmp-exp/gap101`) | Man City outfield detected 87.0 → 91.5%, has a position 90.7 → 99.5%, gap 6.8 → 2.2%, names 45/62; Korea outfield detected 79.4 → 83.6%, has a position 84.1 → 97.3%. First cone version tripled implausible hand-offs (2 m slack at short gaps); fixed | kept, default on |
| 2026-12-19 | #101 | Bridging error by gap length (hide real detections) | straight line 2.7/5.2/5.2 m vs team shape 1.8/2.2/3.0 m at 10/20/30 s | team shape > 5 s |
| 2026-12-21 | #101 | Why the gap is left: 89% of the free boxes in a team's kit continue a named piece seamlessly (next frame, < 1 m), 85% of those neighbours are fill_partial pieces, so one tracker track was shared between players. A windowed swap repair failed (free boxes a median 19 m from the missing player). `consolidate_runs`: a seamless run of pieces goes whole to one player named on it, his other pieces in the span freed or swapped, kept only if it adds named frames and gives nobody a new jump (`tmp-exp/swap101`) | Man City H1 outfield detected 91.46 → 91.68%, gap 2.19 → 2.00%, hand-offs 65 → 66, anchors 62/62, held-out names 45 → 46/62 (14/20, 15/21, 17/21); Korea detected 83.67 → 84.24%, gap 4.17 → 3.59%, hand-offs 198 → 196, frame-to-frame jumps on named tracks 438 → 420, anchors 35/36. Two bugs found on the way: an anchor 5 m off the pitch was left out of the jump check (+16 Korea hand-offs), and four team_a reads on the referee's track handed it to a player; both fixed | kept, default on |
| 2026-12-22 | #109 | A physio's bag (11 x 11 px, still, kit read gk_a) at Man City f64000-64131 took Dias's, then Silva's name. Three fixes tried (`tmp-exp/noise101`): drop every ball-sized person box; unname a still, ball-sized, wrong-kit box (`unname_static_objects`); tell people from objects by OSNet re-ID | blanket drop would remove crouching, fallen and cut-off players. Still-object rule caught the bag (47 rows) but also a corner taker (Korea f21232) and a crouching player (f26472). Re-ID doesn't separate them: bag 0.78 vs crouching players 0.80 similarity to the team; Korea false-positive players 0.72 vs balls 0.68 | dropped; bags and cones go into the #81 retrain |
| 2026-12-22 | #109 | Ball first (Fin's idea): drop a person box when both sides are under 0.5 x the frame's median person height and it overlaps a ball detection (IoU >= 0.1), before tracking (`tmp-exp/ball109`) | catches 2 boxes on Man City, 279 on Korea; on the picture every one is the ball or an object the detector also called a ball (a pitchside camera, a yellow bib), none a player, 13 of them had a player's name. It doesn't catch the bag (the ball was 35 m away). Benchmarks unchanged: Man City detected 91.68%, gap 2.00%, hand-offs 66, anchors 62/62, held-out names 46/62; Korea 84.24%, 3.59%, 196, 35/36 | kept, default on |
| 2026-12-22 | #101 | Re-ID cost (`--w-reid`) with consolidation, Man City + 3 held-out folds + Korea (`tmp-exp/reid101`) | w 3: held-out names 46 → 50/62, detected 91.68 → 91.44%, gap 2.00 → 2.23%, hand-offs 66 → 62; Korea detected 84.24 → 83.37%. w 5 and w 10: 49/62 | opt-in; default is Fin's call |
| 2026-12-22 | #101 | Contact cuts (`--contact-m` 0.6 / 1.0) with the current pipeline | held-out names 45 / 47 of 62, detected 91.83 / 91.72%: noise | not kept |
| 2026-12-23 | #101 | Cut tracklets where their look changes most (a re-ID crop every 0.5 s), re-ID w 3 (`tmp-exp/split101`) | planted switches seen with AUC 0.78 at best; held-out names 50 / 53 / 51 / 47 of 62 when cutting 2 / 3 / 5 / 10%, 50 and 49 for 35 random cuts: about 3 names is noise in this test | not kept |
| 2026-12-24 | #81 | Nine detectors on the ground-truth clips (60 frames + neighbours per match, `compare_detectors.py`, `tmp-exp/det81`). No labels yet, so scored against people both yolo26x@1920 and RT-DETR-l@1280 find: agreement, not accuracy | recall at conf 0.15, Man City / Korea: yolo26n@1280 (current) 92.7 / 89.0%, yolo26s 97.8 / 97.3%, yolo26m 98.3 / 98.8%, yolo11s 98.3 / 98.1%, yolo11m 97.5 / 98.2%, yolo26n@1920 96.4 / 96.0%, yolo26s@1920 99.3 / 99.0%. ms per frame on the 1060: 16-19 / 31-34 / 71-74 / 31-34 / 71-74 / 34-39 / 68-73. 80 of the 160 people yolo26n missed checked on the picture: all real, mostly in duels, and linesmen | yolo26s@1280 is the best value; end-to-end test below |
| 2026-12-24 | #81 | yolo26s@1280 through the linker, Man City H1, tracklets rebuilt for both (`tmp-exp/det81/link.sh`) | outfield detected 91.5 → 94.2%, no box 6.4 → 3.5%, linking gap 2.1 → 2.3%, implausible hand-offs 73 → 32, ball located 41.8 → 47.5% of frames, anchors 62 → 61/62. **Held-out names 46 → 41/62**; repeated with min-conf 0.12 / 0.18 and dup-iou 0.55: yolo26n 43 / 41 / 47, yolo26s 39 / 38 / 40 | not default: names come before coverage. Find out why the names drop first |
| 2026-12-26 | #81 | Is the name drop real? Held-out names again with a random 2% of the person boxes removed, 3 draws per detector, Man City H1 (`tmp-exp/det81/noise.sh`, `who.py`) | yolo26n 44 / 44 / 44 of 62, yolo26s 38 / 34 / 39, yolo11s 43 / 39 / 43. Wrong names come in rings of 2-5 neighbouring players, mostly the same pairs for every detector (De Bruyne-Silva, Foden-Sterling, Kulusevski-Bentancur) | the drop is real for yolo26s, small for yolo11s |
| 2026-12-26 | #81 | yolo26s with cuts where teammates touch (`--contact-m` 0.6 / 1.0 / 1.5), in case its longer tracklets (median 365 frames vs 264) run through swaps | 41 / 43 / 41 of 62 against 41 without; 254-604 cuts made, the linker mostly rejoins them the same way | not the cause; dropped |
| 2026-12-26 | #81 | yolo11s@1280 through the linker, Man City H1 | outfield detected 91.5 → 93.0%, no box 6.4 → 3.6%, linking gap 2.1 → 3.4%, reachable gap 1.0 → 1.7%, hand-offs 73 → 42, anchors 62/62, names 43/62, but ball located 41.8 → 21.7% of frames | not default. No stock detector gives more right names: next is a fine-tune on labels (#78) and the linker's role swaps |
| 2026-12-26 | #101 | Why the same neighbours trade names with every detector: place in the team shape at the three named clips (`tmp-exp/shape101`, `pos.py`) | they really changed places. Sterling is 21 m right of the team centre at the start, 25 m left by the middle clip; Foden the reverse; De Bruyne and Silva also move. With one clip hidden, nothing in the shape can show it, so part of the 62-name test can't be won without appearance or more named clips | finding |
| 2026-12-26 | #101 | Offline linker test (`lab.py`: dumped link graphs, 3 detectors x 3 folds, 2.5 min a variant). Shape weight 0.3 / 2, sigma 4 / 9 m, places refined from the first solve (5 / 15 min window), the same corrected for who is in view | 114-117 of 180 names, against 116 today: nothing | dropped |
| 2026-12-26 | #101 | Between two named clips expect a player at the earlier place or the later one, not on a straight line between them (`--shape-between either`) | offline 116 → 124/180, up with all three detectors, all of it in the fold where a between exists. Full pipeline, Man City: names 46 → 49/62, outfield detected 91.5 → 91.7%, linking gap 2.1 → 2.0%, reachable gap 1.04 → 0.87%, anchors 62/62, hand-offs 73 → 79. Korea unchanged (its names all sit in the first 11 minutes, so there is hardly a between) | kept, default on |
| 2027-01-02 | #7 | November ball weights (`runs/ballft/v1`) against yolo26n's ball boxes, same players, today's `track_ball.py`, on footage they weren't trained on: Man City f53000-71434 and Korea f20000-38000 (`tmp-exp/ball7v1`). Ball picks judged by eye from shuffled crops with the detector hidden (75 + 60 + 60), weighted by how common each kind of pick is | **uncut (conf 0.05):** found in 55.3% of Man City frames against 44.6%, but it takes Spurs' white boots for the ball, so City's time share falls 56 → 47% (TV graphic: 66% at 43:25). **Ball conf ≥ 0.20:** picks that are the ball 90 against 74% (Man City) and 97 against 75% (Korea); ball found 44.8 against 44.6%, and 38.9 against 52.7% (about 38 and 40% once wrong picks are left out); jumps over 40 m/s 517 → 196 and 619 → 131. yolo26n at the same cut finds 21.2 and 35.8% | better with the 0.20 cut. The cut was chosen on Man City and then held on fresh Man City crops and on Korea. Not default and not on the live matches: Fin decides, because saved line picks can shift. Small samples, judged by Claude, not labels (#78) |
| 2026-12-20 | #83 | Ultralytics ByteTrack / BoT-SORT (homography GMC) / OC-SORT / Deep OC-SORT as tracklet builders, linker unchanged (`tmp-exp/trk83`) | defaults fragment (team median 86-125 frames vs 280); `--no-trk-fuse-score` fixes it (278-396). Downstream, held-out names /62 / outfield detected / implausible: hungarian 45 / 91.5% / 65; bytetrack 45 / 89.6% / 59; botsort 43 / 90.4% / 61; botsort loose 42 / 89.1% / 54; ocsort 46 / 89.4% / 74; deepocsort 43 / 89.5% / 64; anchors 62 vs 61/62. Kit-blind IoU trackers mix teams and leave ~2 pp more boxes untracked | opt-in flag only; hungarian default |
| 2026-12-19 | #84 | Ankle-keypoint ground point vs box bottom-centre (`tmp-exp/pose84`, `eval_jitter.py`): RTMPose-s on the cached tracklet boxes, 60 s every frame (f30000-31499) + 30 s truncation window + half every 5th | plausible both-ankle point on 87% (w1) / 36% (w2) of posed boxes; truncated boxes 18%. Pose rows: HF noise 0.122 → 0.113 m, accel p95 199 → 188 m/s² (every-5 emulation), but a box-smoothing placebo gives 0.116-0.105 / 195; every frame unsmoothed ankle is worse (accel p95 184 → 233). Whole tracks (box where no pose): HF 0.140 → 0.146 m (drop 0.12), 0.160 (drop 0.04). Duel cues: torso facing flips 5.6% of consecutive frames, duel boxes merged → no rule. Downstream (56% of detections re-projected): outfield detected 91.5 → 91.2%, gap 2.2 → 2.5%, implausible 65 → 70, held-out names 45 → 45/62 | flag only (`--pose-ground`), not default |
| 2026-12-20 | #86 | Calibration review on both matches plus the failed first Korea 2nd-half run (`calibration_report.py`) | Live calibrations are clean: jitter p99 ≤ 0.05 m, no jumps, no weak minutes. The failed run locked onto the wrong view (~50 m off) from frame 1 and held it for the whole half; its summary said 0 lost, median frac2 0.857, because frac2 stays high on the ~5 model points still in view. Off-pitch players flag it from the first minute (91%, then 100%); line agreement alone misses the first 2 minutes. ![](img/calib86_korea_h2_failed_run.png) | tool kept |
| 2026-12-20 | #86 | Single-frame global search, tested against the live calibrations (9 Man City frames, 10 Korea frames) | the search's best view is wrong on most frames: Man City mid-half 23-34 m off with the seed-centred ranges, 25-43 m with the wide default. Several false fits pass the line test (frac2 0.51-0.77, ~940 points: zoomed-out views with the far touchline on the stands). Old code on a Man City window from f50000: 45 m off for all 3000 frames, \"0 lost\". The full-half runs only worked because the search happened to be right at their first frame | finding |
| 2026-12-20 | #86 | Grass check: share of the projected pitch that is grass-coloured | true views 0.98-1.00 on both matches (night, drinks breaks); false fits that pass the line test ≤ 0.67 | used as the vet, ≥ 0.96 |
| 2026-12-20 | #86 | Acquisition guard in `calibrate_auto.py`: seed-centred search first; a found view must pass lines (≥ 60 points, frac2 ≥ 0.45) and grass (≥ 0.96), else status 3 and search again in 1 s; grass monitor once a second while locked; re-search every 1 s with < 25 line points (3000-frame windows, scratch) | Korea 2nd-half start with the failed run's settings: 34 m off → 0.05 m (p50) from the hand-tuned run. Man City from f50000: 45 m off \"snapped\" → 500 frames honestly lost, then within 0.09 m (p50) / 0.14 m (p99) of live. From the half start (f1151) new = old within 0.008 m (both ~0.14 m from live: self-calibration on a 3000-frame window). One false grass alarm (a broadcast score graphic over the pitch, 0.94) led to a lower bar (0.85) for views already locked and player boxes left out of the count | kept, default |
| 2026-11 | #7 | Ball fine-tune on pseudo-labels (yolo26n, 8 epochs, batch 4) | held-out +17% ball-near-player, City possession 58 → 65%; val ball mAP50 0.70 (pseudo-labels, so optimistic) | weights at `runs/ballft/v1`, not default (needs Fin) |

### 7.1 Learned pitch keypoint / line detectors (#86)

Not worth adopting now. Learned detectors (keypoint and line heatmap models, as in the
SoccerNet camera-calibration challenge) are built for broadcast footage with
cuts and close-ups, where line snapping has no starting view. On these
fixed-position tactical-camera halves the measured calibration is already
tight (jitter p99 0.04-0.05 m, no jumps, no drift, line agreement
p50 0.69-0.76), so a learned model can't gain much there. The weak spot is
acquisition: single-frame chamfer search finds the true view on only about
a third of frames. That is where a learned detector would help most, since
it finds the view without a starting guess. The grass vet makes a wrong
acquisition fail loudly instead of silently: those frames are marked lost,
and it waits for a frame the search gets right, about 20 s at worst on Man
City. Revisit if:
- a new match still fails acquisition with the guard (`calibration_report.py`
  verdict not ok);
- footage with cuts or replays comes in;
- it's needed for the first seed: a detector could replace the hand-clicked
  keyframe.

Any candidate goes through #77 (licence) and is benchmarked with
`calibration_report.py --compare` against the current run.

## 8. Open research questions

- Is pose on 25–40 px players good enough to measure anything (orientation,
  ankle position), or only to look plausible? (#76 → #80; needs #78's labels)
- Does an appearance embedding separate same-kit players at these sizes,
  when head tone did not? (#82)
- What does a GTX 1060 with ~3.5 GB free actually sustain for detection plus
  pose per half? (#75/#76/#87)
- How much held-out footage with Opta events exists for testing without
  overfitting to Man City v Spurs? (#78)
