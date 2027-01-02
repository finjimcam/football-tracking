# Workflow: Persistent Player Identities on Broadcast Footage (+ verification, + phase clips)

> **Status: implemented + run 2026-11-03** on *Man City 2-3 Tottenham* (PL, 19 Feb
> 2022), Premier League tactical-camera feed, first half (no subs). Results
> and learnings from that run are recorded at the bottom. Use this workflow
> instead of [generate_match_report.md](generate_match_report.md) steps 2-7
> whenever the footage is a long broadcast/tactical feed: that workflow's
> keyframe + optical-flow calibration drifts by tens of metres over a 45-min
> half, and its per-track IDs + manual roster can't keep 22 identities for
> that long.

## Objective
Every one of the 22 players keeps ONE identity for the whole analysis window
(e.g. a half with no substitutions), on footage from a camera that pans and
zooms non-stop; then **check** that it holds - internally and against the
published match data - and cut tactical clips (e.g. one team's
out-of-possession phases) from it.

## Required inputs
- Match video (`.mp4`), ingested with `tools/ingest_video.py` (match_id is the
  file stem, made path-safe, + SHA-1 prefix).
- `config/<match_id>_match.json` - **hand-verified**: team names, kits
  (colour class -> team map, see below), `clock_sync` (kickoff frame; read the
  scoreboard's seconds-digit ticks), `analysis_window` (start/end frames -
  start where the clean tactical camera begins, end at the whistle).
  Must contain a window **without substitutions** if identities are meant to
  be 11 per team throughout.
- `config/<match_id>_reference.json` - published facts with sources: Opta
  team stats, lineups as formation lines (right-to-left from each team's
  own perspective), timestamped events (seconds since kickoff). For PL games
  the Premier League's own API serves all three (see the file's `sources`).
- `config/<match_id>_calibration.json` - seed: >= 8 landmark clicks on ONE
  frame (calibrate_pitch.py keyframe format). Pick a frame with a penalty
  area + halfway line in view; landmarks can be read off a gridded zoom.
- Optional: `config/library.json` (issue #16), the library of teams, players,
  competitions, seasons and squads. Fill it with
  `python tools/library.py import-match --match-id <id>` (or *Import from
  match config* in Stopframe's Library tab) once the two files above exist,
  then add the rest of each squad there. The Lines tab's Identify picker
  then offers the whole squad, not only the starting XI, so substitutes can
  be named. `track_identities.py` still takes lineups and role inference
  from `_reference.json`.

## Tools (in order)
| # | Tool | Cost (Core Ultra 5 135U, 47-min half) | Output |
|---|---|---|---|
| 1 | `tools/detect_frames.py` | **~55 min on the iGPU** (OpenVINO, 21 fps) - the only expensive step | `detections.parquet` (+ resumable chunks) |
| 2 | `tools/calibrate_auto.py` | ~55 min CPU, runs *concurrently* with step 1 (it waits for detection chunks) | `frame_homographies.npz`, calibration -> `"dynamic"` |
| 3 | `tools/track_identities.py` | ~10 min (two tracking passes + 8 flow solves); `--reuse-tracklets` re-links from its cache in ~3 min | `tracks.parquet`, `player_map.json`, `team_map.json`, `identity_links.parquet`, `tracklets_cache.parquet` |
| 4 | `tools/track_ball.py` | < 1 min | cleaned ball rows in `tracks.parquet`, `ball_track.parquet` |
| 5 | `tools/compute_possession.py --include-unidentified` | < 1 min | `possession.json`, `possession_timeline.parquet` |
| 5b | `tools/detect_events.py [--instances]` | seconds | `events.parquet`, `events.json` (passes, turnovers, tackles, shots; scored vs Opta); `--instances` also puts them in the Code tab |
| 6 | `tools/compute_physical.py --smooth-s 1.0`, `tools/compute_positions.py` | < 1 min | `physical.json`, `positions.json` + figures |
| 7 | `tools/verify_tracking.py` | ~2 min (contact sheets read the video) | `verification.json`, `outputs/verification/<id>/` |
| 8 | `tools/compare_reference_stats.py` | seconds | `outputs/stats/<id>_vs_reference.csv` |
| 9 | `tools/render_tracking_video.py --minimap --possession` | ~real-time | `outputs/videos/<id>_tracking.mp4` (~5 MB/min) |
| 10 | `tools/cut_phase_clips.py --team team_a [--shape]` | ~real-time on the clip length | `outputs/videos/<id>_team_a_out_of_possession*.mp4` + phase index CSV |

Steps 3-10 read only cached artifacts: **re-running the tracking ("putting
the footage back through") costs minutes, not hours** - tune
`track_identities.py` flags and re-run 3-10. Never re-run step 1 without
checking with the user.

### Commands
```
python tools/ingest_video.py --video "<video>.mp4" --config config/<id>_match.json
python tools/detect_frames.py --match-id <id>                       # background, ~55 min
python tools/calibrate_auto.py --match-id <id> --check-frames 5000,30000,60000   # background, concurrently
python tools/track_identities.py --match-id <id>
python tools/track_ball.py --match-id <id>
python tools/compute_possession.py --match-id <id> --include-unidentified
python tools/detect_events.py --match-id <id>            # add --instances to see them in the Code tab
python tools/compute_physical.py --match-id <id> --smooth-s 1.0
python tools/compute_positions.py --match-id <id>
python tools/verify_tracking.py --match-id <id>
python tools/compare_reference_stats.py --match-id <id>
python tools/render_tracking_video.py --match-id <id> --minimap --possession --team-a-color 235,190,80 --team-b-color 245,245,245
python tools/cut_phase_clips.py --match-id <id> --team team_a
python tools/cut_phase_clips.py --match-id <id> --team team_a --shape
# steadier lines through hand-picked players:
python tools/select_shape_players.py --match-id <id> --team team_a
python tools/cut_phase_clips.py --match-id <id> --team team_a --shape-selection
# only the phases you kept in the Lines tab, trimmed, one MP4 each, zipped for PowerPoint:
python tools/cut_phase_clips.py --match-id <id> --team team_a --shape-selection --export-selection --separate
```

## How each stage works (and why)
- **Detection** (`detect_frames.py`): yolo26n person + sports-ball at full
  resolution, every frame. yolo26n was chosen on this footage: same person
  recall as yolov8n, ~2x the ball hits, same speed. Per person box it stores
  shirt/shorts Lab colour so nothing downstream re-reads the video. Ball conf
  floor 0.05 - the ball is 4-8 px; false positives are removed later by
  geometry, which a confidence threshold can't do.
- **Calibration** (`calibrate_auto.py`): the tactical camera is one fixed
  optical centre that pans/tilts/zooms, so after solving its position once
  (seed landmarks + a self-calibration over 16 views across the window) each
  frame needs only pan, tilt, focal length. Optical flow predicts them; the
  projected pitch-line model is then snapped onto detected white line pixels
  (top-hat filter, truncated chamfer distance). Re-anchoring every frame to
  the painted lines is what keeps it drift-free for 47 minutes. Check the
  `--check-frames` overlays in `.tmp/<id>/calib_check/`.
  If the log says "self-calibration on 1 searched views" (or few), the global
  search is locking onto false fits - typically steep, zoomed-out views at the
  top of the tilt range. Read the seed view's tilt / focal length and narrow
  the search around them with `--search-tilt MIN,MAX --search-focal MIN,MAX`
  (Korea v Czechia, seed tilt 20.7 deg / f 2866 px: `14,28` and `1400,5000`
  took the hit rate from 1/16 to ~2/3; the misses are midfield views with
  only the halfway line and circle, which is harmless).
  Since #86 this is automatic when no ranges are given or saved: the search
  tries the seed-centred ranges (seed tilt +- 7 deg, focal x0.5-1.75) first,
  then the wide default. A found view is only taken when its lines agree
  (frac2 >= 0.45 on >= 60 model points) and the pitch it projects is grass
  (`--grass-min`, 0.96 of the pixels; 0 turns it off, e.g. for a snowy or
  brown pitch). False fits put the far touchline on the stands, so their
  "pitch" takes in the crowd. Until a view passes, the frames are status 3 and
  the search repeats every `--research-s` (1 s): on a Man City window from
  frame 50000 the first 500 frames stay lost rather than 45 m off. While
  locked, the grass check runs once a second too, with a lower bar (0.85):
  broadcast graphics over the pitch dip a true view to ~0.94. With fewer than 25 line
  points in view it re-searches every second (before, it never did).
  The ranges used are saved in the calibration file (`"search"`), and later
  runs use them when the flags are left out. Without them, Korea v Czechia's
  second half locked onto the advertising boards (6% of frames snapped).
  **Check every calibration run** with `tools/calibration_report.py --match-id
  <id>` (seconds; writes `runs/calibration_report/<id>/`). Don't trust the
  run's own summary alone: that failed Korea run reported 0 lost frames and a
  median frac2 of 0.857, because a wrong view still agrees with the few line
  points left in it. The report's off-pitch check (team players placed off
  the pitch) caught it from the first minute. Verdict `ok` means no minute
  with a weak snap, shake over 0.5 m, a one-frame jump over 1.5 m, or most
  team players off the pitch. Up to ~30% off the pitch in a minute is normal
  at stoppages (huddles, substitutes warming up). Check alarms with `--render N`.
- **Identities** (`track_identities.py`): duplicate-box suppression ->
  pitch-space tracklets -> a self-trained team colour model (gradient-boosted
  on pure tracklets) relabels flickering kits -> re-track -> cut tracklets at
  sustained team flips -> **global min-cost-flow linking**: exactly 10
  disjoint outfield chains per team, rewarded per second of play covered,
  edges only where the gap is physically runnable, cost = distance from the
  predicted position + (for long gaps) change of place in the team shape.
  Keepers by kit colour + position, inside their own goal zone (<= 22 m from
  the line; the referee's kit reads the same as Ederson's). Names:
  identities matched to the official formation lines by average depth/width
  (**role-inferred**).
- **Ball** (`track_ball.py`): drops detections projecting > 1 m off the pitch
  (spare balls), links the rest into ball tracklets, drops **static
  clutter**, keeps the strongest per frame, and interpolates gaps <= 12
  frames. Static clutter (issue #7) means still "balls" that keep coming back
  to one spot: at least 30 s in total, across at least 3 different minutes.
  On Man City v Spurs H1 that found 7 spots:
  - the two painted **penalty spots** (94,34) and (12,34);
  - a spare ball by the goal line at (105,58);
  - objects on the far touchline at (80,0) and (78,0).

  Near goal these used to beat the real ball: in 878 frames the pick moved
  to the real ball (6/6 random frames checked by eye). 4409 frames that had
  only clutter now have no ball, which is right. "Ball located" drops from
  48% to 42% of frames, but ball-near-player frames rise from 16447 to
  16914. Real set pieces don't trip the filter: a corner rests seconds, in
  one or two minutes. `--clutter-min-s 0` turns it off.
- **Events** (`detect_events.py`, issue #7, first step): control spells =
  runs of the possession holder, flicker shorter than 5 frames dropped.
  Consecutive spells give pass (same team, ball moved >= 4 m), pass_lost
  (other team, >= 4 m), tackle (other team, < 4 m). A shot is the ball
  leaving a spell <= 35 m from the attacked goal at >= 8 m/s towards it,
  reaching the goal line between ±16 m of the centre or vanishing on the way.
  Man City v Spurs H1 against Opta:
  - shots: 4 of 13 Opta shots and goals found within 5 s;
  - passes: 185 City / 109 Spurs, so 63% City (Opta full match 71%, 755/308
    over 90 min);
  - turnovers: 72/76 (Opta full match 133/104).

  Passes are undercounted because the ball is seen in only ~42% of frames.
  Shots are the weak spot: near goal the ball is in the air or blurred and
  the detector misses it.
- **Fine-tuned ball detector** (issue #7, no hand labels): the cleaned track
  teaches the detector.
  1. `tools/make_ball_dataset.py` writes a person+ball YOLO dataset:
     - person boxes are detections with conf >= 0.4;
     - ball boxes come from `ball_track.parquet` (clutter already dropped),
       plus interpolated balls in gaps of up to 4 frames;
     - training and validation windows are kept apart.
  2. Fine-tune `yolo26n.pt` at imgsz 1280.
  3. Run `detect_frames.py --weights <best.pt>`. It finds the person and
     ball classes by name, so both COCO and fine-tuned weights work.

  Man City v Spurs, trained on minutes 0-32 of H1 (1695 frames), 8 epochs,
  batch 4 (3.6 GB VRAM on the GTX 1060, 41 min). Evaluated on the held-out
  minutes 35-47, same identities, with `track_ball.py` and
  `compute_possession.py` re-run:

  | | yolo26n | fine-tuned |
  |---|---|---|
  | raw ball detections | 40958 | 19946 (less junk) |
  | ball located (detected) | 44.6% | 48.1% |
  | ball-near-player frames | 4658 | **5441** (+17%) |
  | City possession (Opta 71% full match) | 58% | **65%** |
  | City pass share (Opta 71%) | 58% | 63% |

  Spot-check of picks where the two disagree: the fine-tuned picks were the
  ball (5/5 zoomed). The base picks were grass, a coach's hand, and a ball
  on the touchline. Shots near goal are still missed by both.

  The weights are not in the repo (`*.pt` is gitignored). On pphub they are
  at `runs/ballft/v1/weights/best.pt`. Commands:
  ```
  python tools/make_ball_dataset.py --match-id <id> --out <dir> --train 1151:52000 --val 53000:71434
  python tools/train_yolo.py --data <dir>/dataset.yaml --model yolo26n.pt --epochs 8 --imgsz 1280 --batch 4
  python tools/detect_frames.py --match-id <id> --weights runs/detect/train/weights/best.pt
  ```
  On pphub, batch 8 at 1280 needs 5.9 GB of VRAM, which leaves Kodi nothing.
  Use batch 4, and stop training if Jellyfin/Kodi starts playing (it resumes
  from `last.pt`).
  **Use them with a ball confidence of at least 0.20 (2027-01-02, #7).** At
  the default 0.05 they take white boots for the ball, which hands that
  team possession. With the cut, more of the ball picks are right than with
  yolo26n on both matches (numbers in docs/roadmap.md). Not on the live
  matches: saved line picks can shift, so Fin decides.
- **Manual anchors** (issue #16): `track_identities.py` applies
  `config/<id>_identity_anchors.json` (made in the Lines tab's Identify
  mode) after gap-filling. An anchor is a frame plus a detection box plus a
  shirt number, and is re-found by box IoU, so it survives a tracklet
  rebuild. The run then does two things:
  - Each chain is named after the player most of its anchors point at; the
    chain that had that name takes the displaced name.
  - Anchored tracklets are moved into their player's chain, and that
    chain's tracklets overlapping them in time are dropped from it.

  `player_map.json` marks those names `name_source: manual (Lines tab
  anchors)` and reports `manual_anchors` (unresolved anchors and
  conflicting votes included). Re-run steps 4-10 afterwards.
  Check the result in Stopframe's **Players** tab (`tools/player_paths.py`,
  which also prints the same stats table from the CLI). It shows each player's
  whole-match path and heatmap. A full-back whose heatmap covers the whole
  pitch, or a chain with many `fragile_links`, is where anchors help most.
- **Possession** (`compute_possession.py`): nearest player within 2.5 m of the
  ball, 0.4 s hysteresis before switching, possession held through ball
  dropouts for up to 8 s -> per-frame `possession_timeline.parquet`.
  Turnovers shorter than the hysteresis are absorbed into longer phases.
- **Physical** (`compute_physical.py`): 1 s smoothing; reports the raw max
  speed AND `top_speed_p99` - on broadcast footage the raw max sits at the
  12 m/s glitch cap (tracking jumps), the 99th percentile gives realistic
  21-37 km/h.
- **Phase clips** (`cut_phase_clips.py`): runs of the opponent's possession,
  merged across gaps < 2 s, dropped if < 3 s, padded 1.5 s / 1 s. `--shape`
  draws the back line (4 deepest visible outfielders) and midfield line (next
  3) per frame by depth from their own goal - deliberately NOT from
  identities, which swap among rotating players - and only when the line is
  coherent (<= 12 m deep) with >= 7 outfielders on screen. That per-frame
  guess flickers (line membership changed on ~23% of frames in the City
  out-of-possession compilation). For a steady version, pick the players by
  hand once per phase with `select_shape_players.py` (window; pre-filled with
  the guess; saves `config/<id>_<team>_<phase>_shape_selection.json`, keyed by
  phase start frame, so keep the same --merge-s/--min-s/--pre-s/--post-s),
  then `cut_phase_clips.py --shape-selection`. Each pick is a *chain*: the
  picked track id, handed to a *fresh* track nearby (<= 3 s, <= 15 m) if it
  fragments - fresh only, so a lost pick can't jump onto an unpicked
  neighbour. Gaps <= 4 s between sightings are filled by interpolating in
  pitch space and projecting back through that frame's homography (pixel
  interpolation is wrong on a panning camera); longer gaps stay open. The
  selector's bottom strip shows each chain per frame (green detected, amber
  interpolated, red lost, white tick = tracker hand-off); click it to seek,
  right-click the right player after a gap to re-link the chain. On the 14
  phases picked so far: 91% of chain-frames detected, 6% filled, 3% open.
  Phases without a pick draw nothing (`--unselected auto` = old guess).
  Output: `<id>_<team>_<phase>_shape_selected.mp4`. `--auto-fill` writes the
  guess for every phase without a window (smoke test; membership changed on
  ~4% of frames instead of ~23%).
  **Clip export for PowerPoint (2026-11-04, #37):** in the Lines tab, tick
  the phases to export (Keep all / Drop all to start) and trim each with
  *Start here* `[` / *End here* `]`. Trims and keep/drop choices are saved as
  you go to `config/<id>_<team>_<phase>_export.json`, keyed by phase start
  frame like the picks. A phase missing from the file is kept untrimmed.
  *Export clips (zip)* runs `--shape-selection --export-selection
  --separate`: one H.264 MP4 per kept phase (`phase_NN_MMmSSs.mp4`, where NN is
  the picker's phase number), plus `phases.csv`, in
  `outputs/videos/<id>_<team>_<phase>_shape_selected_clips.zip`. The match
  page offers the zip for download. Each export replaces the last one, so
  dropped phases disappear. The per-clip folder is deleted once zipped, to
  stay inside the 15 GB data disk. Trims only change what is rendered: chains
  are still followed over the whole phase, so a pick anchored outside the
  trim still draws inside it. On pphub a 2-clip, 18 s export took 7.5 s.
  **Web picker (2026-11-04):** the Stopframe app's Lines tab
  (`tools/serve_app.py`, see `app/README.md`) does the same job in a browser,
  so no desktop window is needed. It reads and writes the same selection
  file. **Fix swap** (`x`) repairs a chain that jumped to the wrong player
  at a collision. Tap the chain, then the right player. The cut goes in at
  the two players' closest approach in the previous 6 s, not where you
  tapped, and a picked partner chain swaps back too. These are saved as cut
  anchors `[frame, track_id, 1]` ("from this frame on"); plain anchors still
  split halfway.
  **Chains are exclusive:** one track belongs to at most one chain per frame.
  Before this fix, a chain that lost its player could hand off onto a track
  another picked chain was already following, and two markers sat on one
  player. That happened on 26% of the picked frames (2604 of 10162). With
  exclusivity the 14 picked phases read 83% detected, 5% filled and 12% lost.
  The difference was fake "detected" frames that are now honest gaps to
  re-link.
- **Gap status** (`gap_status.py`, issue #47): every identity row in
  `tracks.parquet` has a `status`. `detected` is a real box.
  `interpolated` fills a gap of <= 3 s (`--fill-max-s`) that the player
  could have run (distance <= 3 m + 8.5 m/s x gap) with the RTS smoother
  (see "Short-gap fill"). `absorbed` is a duel gap of <= 10 s
  (`--absorbed-max-s`): the player was last seen within 1.5 m of another
  player and came back within 2.5 m of that same player. It is filled by the
  duel filler (see "Duel gaps"), whose kit and swap checks can refuse it.
  `unknown` means the gap is too long, not runnable, refused by its filler
  (reason `...+fill_refused`), or before the first or after the last
  sighting. `--linear-fill` restores the old straight line for both kinds. Unknown frames have no row. `gaps.parquet` has one
  row per gap (kind, reason, partner track). Fill rows have no box (x1..y2
  NaN, conf 0); their foot pixels are projected back through the frame's
  homography. `track_identities.py` labels as it writes tracks.parquet
  (`--no-gap-status` turns it off). `python tools/gap_status.py --match-id
  <id>` re-labels in place with the same fillers, so you can tune
  `--max-fill-s`, `--max-absorbed-s` and `--duel-m` without re-linking. Heatmaps and average positions
  (`compute_positions.py`) weight detected 1, interpolated 0.5, absorbed 0.5
  (`--w-interpolated` / `--w-absorbed`). `compute_physical.py` counts filled
  steps towards distance and time (`distance_filled`), but speed peaks only
  come from detected-to-detected steps. Possession, contact swaps,
  verification, renders and the Lines chains read detected rows only
  (`gap_status.observed()`). Fillers plug in through
  `label_tracks(..., classify=, fillers={kind: fn}, context_hook=)`;
  `pipeline_fillers()` is the set the pipeline uses.
- **Duel gaps** (`duel_gaps.py`, issue #47 item 3): a player who vanishes
  within 1.5 m of another tracked person, and comes back within 2.5 m of
  that same person, was hidden behind them in a merged box. The gap is
  filled with the partner's path plus an offset blended from the entry
  offset to the exit offset. The partner must be one tracklet through the
  gap (a partner chain re-linked mid-gap once jumped onto the referee). At
  the split the fill is checked: kit colour while the two stand > 1.2 m
  apart (opponents can't swap teams), and for teammates exit motion and
  side. A failed check leaves the gap `unknown`. In the pipeline this runs
  as gap_status's `absorbed` filler (`duel_gaps.fill`, with the full checks
  via `ctx.duel_index`). `python tools/duel_gaps.py --match-id <id>` is
  the standalone experiment tool: it writes its own rows (`interp=True`,
  `absorbed_by`) and a `duel_gaps.json` review list; don't run it on top of
  a gap-status tracks.parquet. On the 2026-11-17 reference
  run: 2,023 duel gaps, 1,536 filled (6,488 frames), 69 flagged, 418 with no
  usable partner. Most duel gaps are under 1 s, and only 40 last 3-10 s
  (4 filled). In longer duel gaps the player usually comes back far from
  the partner. Spot check: 9 of 10 fills on the right player (two about
  1 m off inside the merged box). All 3 flagged fills were real problems.
  `fill(gap, ctx)` is the plug-in for the gap-status labeller (status
  `absorbed`).
- **Duel-split linking** (issue #48, on by default; `--duel-sigma-m 0` = off): when a
  tracklet ends within `--duel-m` 1.5 m of an opponent (a merged box), the
  linker prices successors by their distance from that partner's position
  (`duel_partners()`), and allows `--duel-reach-m` +2 m and
  `--duel-overlap-frames` 10 for those links. Merged boxes make the foot
  point jump and briefly double-detect, so the hidden player's next piece was
  often blocked by the 3 m reach gate or the 3-frame overlap limit. It is
  skipped if a teammate is within `--duel-crowd-m` 2 m. On the 2026-11-17
  reference half (exp48): City+Spurs tracklets in chains 1397 -> 1418,
  unidentified tracks 794 -> 768, detected coverage 83.5% -> 84.1%, missing
  frames in gaps > 10 s 172k -> 162k. 5 of 6 new links checked on video were
  right; one teammate merge was ambiguous. But Spurs suspected swaps rose
  14/90 -> 19/94. Some of that rise is newly evaluable contacts or shifted
  team-shape averages, not wrong links; the proxy can't separate them. So the
  92 links where the two runs disagree (50 events) were judged on video
  instead: 24 sampled events, the new link right in 11, the old one in 3, and
  10 undecidable from frames. The wins are mostly a white+blue merged box,
  where the new link takes the player who comes out of it and the old one
  jumped to a fragment 10-15 s later. The losses drop a correct immediate
  continuation. Validate future linker changes the same way: render only
  the disagreements and judge them (`/srv/football-data/exp48/scripts/
  spot_dis.py`), rather than tune against the swap proxy.
  Diagnosis: of 222 duel gaps >= 1 s, 84 come back to the right identity, 85
  have no fragment near the partner, and 53 have a same-kit fragment near the
  partner that went unclaimed or to a teammate. About half of those are extra
  bodies, because the identity is seen elsewhere at the same time.
- **Gap pieces** (`fill_partial`, issue #94): after linking, a player's gap
  can take the part of an unlinked same-kit tracklet that falls inside it,
  if the piece starts and ends within reach of where he was last and is next
  seen (`--partial-v` 6 m/s + `--partial-slack-m` 2 m). Gaps up to
  `--partial-max-gap-s` 120 s, over `--partial-rounds` 10 rounds (one piece
  per gap per round; the next round fills what is left either side).
  Diagnosis on the reference half (`--dump-link-graph DIR` writes the graph
  the linker saw): 57% of the unlinked team-kit frames sat in tracklets that
  overlap *every* player's chain somewhere, so no chain could take them
  whole, and fill_partial only looked at gaps under 10 s. Benchmarked
  (`tools/benchmark.py`, reused tracklets, Man City H1): detected 80.7% ->
  83.1%, unknown 16.0% -> 13.3%, implausible hand-offs 75 -> 60,
  unidentified tracks 908 -> 671, anchors 62/62. The looser 7 m/s + 3 m
  reach got 83.5% but 88 implausible hand-offs, so it was not kept. Korea v
  Czechia, whole match through track_periods.py: detected 72.9% -> 76.3%,
  implausible hand-offs 249 -> 183, unidentified tracks 3867 -> 2546,
  anchors 34/36 both; identities stage 1555 s -> 1692 s (+9%). With the
  middle calibration clip's 20 names held out, those names came out right
  12/20 before and 11/20 after (noise at this size): the change fills gaps,
  it does not fix who is who. Old behaviour: `--partial-max-gap-s 10
  --partial-rounds 3 --partial-v 7 --partial-slack-m 3`.
- **Appearance re-ID** (issue #82, opt-in `--w-reid`): `tools/embed_tracklets.py`
  embeds every tracklet (OSNet-AIN, MSMT17 weights in
  `/srv/football-data/models/reid`, ~6.5 min per half on the 1060) into
  `tracklet_embeddings.npz`. With `--w-reid` the anchored solve adds a
  per-player appearance cost against each player's look, taken from his
  named tracklets (`--reid-refine` takes it from his first-pass chain and
  solves again). The team's mean vector is removed first: teammates share a
  kit, and what is left is skin, hair, build and boots. Man City H1, 62
  held-out names (one calibration clip hidden at a time): 42 right without
  it, 47 at w 10 (43 at w 1), with fewer implausible hand-offs (60 -> 47-51)
  but ~1.5 pp less detected. With #101's path fill: 48/62. Not yet run per
  period by track_periods.py.
- **Alternative tracklet builders** (issue #83, opt-in `--tracklet-builder`):
  `bytetrack`, `botsort`, `ocsort`, `deepocsort` feed the cached boxes into the
  Ultralytics trackers (`tools/tracklet_builders.py`; botsort/deepocsort get
  camera-motion compensation from the frame homographies, no video decode)
  instead of the Hungarian pitch-plane builder; everything after the tracklets
  is unchanged. `--tracklets-only` builds + caches the tracklets and stops.
  Turn `--no-trk-fuse-score` on: with fuse_score the low detector confidences
  push IoU costs over the gate and tracklets halve in length. Man City H1
  (`tmp-exp/trk83`), held-out names /62 and outfield detected: hungarian 45,
  91.5%, 65 implausible; bytetrack (match 0.9, buffer 60) 45, 89.6%, 59;
  botsort 43, 90.4%, 61; botsort (0.9/60) 42, 89.1%, 54; ocsort (+byte) 46,
  89.4%, 74; deepocsort (+byte) 43, 89.5%, 64; all others 61/62 anchors (an anchored box left untracked). The
  IoU trackers are kit-blind (22-28% of tracklets mix teams before the kit
  split vs 14%) and leave ~2 pp more boxes untracked. No win: hungarian stays
  the default. Don't `--reuse-tracklets` across builders (the cache doesn't
  record which one built it).
- **Pose ground point** (issue #84, EXPERIMENTAL, off by default
  `--pose-ground`): `tools/pose_ground.py` turns `poses.parquet`
  (`tools/estimate_pose.py`) into `pose_ground.parquet`, a foot point from
  the mean of both ankles (score >= 0.3, plausible: in the lower box, below
  the hips; else the box bottom-centre stays), dropped 0.12 x box height,
  with the ankle offset interpolated between pose samples <= 10 frames apart.
  `track_identities.py --pose-ground <file>` rewrites foot_x/foot_y and
  pitch_x/pitch_y of matching boxes (same columns; with `--reuse-tracklets`
  only positions change). Man City, proxy measures (no ground truth until
  #78): on rows that have a pose, high-frequency noise -8% and accel p95 -6%
  vs the box point, about what plain smoothing of the box point gives; on
  whole tracks (pose on ~33-41% of rows) it is WORSE (+4% noise) because the
  point steps where pose coverage starts and stops; truncated boxes (feet
  off-frame) get no ankles (18% plausible); merged duel boxes are skipped by
  the pose stage. Downstream (half posed every 5th frame, 56% of detections
  re-projected): outfield detected 91.5 -> 91.2%, linking gap 2.2 -> 2.5%,
  implausible hand-offs 65 -> 70, anchors 62/62, held-out names 45 -> 45/62.
  Not recommended; see docs/roadmap.md section 7.
- **Path fill** (`--partial-cone`, issue #101, on by default): a free
  tracklet in a player's kit often changes person partway in a cluster, so
  its in-gap part ends nowhere near where he is next seen and the gap-piece
  rule above refuses it. The cone rule instead offers each run of its boxes
  that stays inside his running reach from both ends of the gap (where he
  was last seen and where he's next seen). A run breaks where the box jumps
  further than anyone runs between frames, keeps hand-offs under the 8 m/s
  check, and never uses a box more than `--partial-pitch-margin-m` 2 m off
  the pitch. The first version allowed the 2 m slack on short hand-offs and
  tripled the implausible count (60 -> 198); fixed. Man City H1: outfield
  detected 87.0 -> 91.5%, linking gap 6.8 -> 2.2%, hand-offs 60 -> 65,
  held-out names 42 -> 45/62. Korea: outfield detected 79.4 -> 83.6%, gap
  8.5 -> 4.2%, hand-offs 183 -> 198.
- **Consolidation** (`--consolidate`, issue #101, on by default): the gap
  fills above give each player's gap the part of a free tracklet that fits
  it, one gap at a time, so one person's unbroken tracker track can end up
  shared: a piece named i, a free middle, a piece named j, each starting the
  frame after the last, a few cm apart. On Man City 89% of the free boxes
  left in a team's kit were such seamless continuations. `consolidate_runs`
  joins pieces that continue each other (`--seam-f 2` frames, `--seam-m 1.0`
  m) into runs and gives a run holding free and named boxes whole to one
  player named on it; his other pieces in the run's span are freed, or
  handed to the other player named on it where that player has none. It is
  kept only if it adds named player-frames and gives no player it touches a
  jump (>= 3 m at > 8 m/s) he didn't already have within 2 minutes. Anchors
  never change hands, keepers are left alone, and a free box only counts for
  a team if its tracklet is mostly that kit (a referee's track with a few
  team reads stays free). Changed pieces become new tracklets with link
  `consolidated`. Man City H1: outfield detected 91.46 -> 91.68%, linking
  gap 2.19 -> 2.00%, hand-offs 65 -> 66, held-out names 45 -> 46/62. Korea:
  detected 83.67 -> 84.24%, gap 4.17 -> 3.59%, hand-offs 198 -> 196.
- **Team-shape bridging** (`--shape-fill-max-s 60`, issue #101, on by
  default; `gap_status.shape_fill`): a two-sided outfield gap too long for
  the smoother (> `--fill-max-s`) is filled with the team's centroid (the
  teammates detected at that frame) plus his offset from it, blended from
  his last sighting to his next. It is labelled `interpolated`, reason
  `shape` in gaps.parquet, and shows orange. Error from hiding real
  detections: 1.8 / 2.2 / 3.0 m at 10 / 20 / 30 s, against 2.7 / 5.2 / 5.2 m
  for a straight line. Keepers are never bridged (off camera for long
  spells). Outfield players with a position: Man City 90.7 -> 99.5%, Korea
  84.1 -> 97.3%.
- **Contact swaps** (`contact_swaps.py`, issue #34): this is a proxy for
  identities that swap when two teammates collide. Take each identity's
  average place in the team shape for 3 s before and 3 s after every contact
  (< 1 m). If "A before ≈ B after" fits better than "A before ≈ A after" by
  more than 2 m, flag the contact as a swap. On the 2026-11-04 baseline,
  City had 11 of 87 evaluable contacts flagged and Spurs 29 of 129. The
  check can't see a swap during a full crossing, because the swap looks
  like a bounce. Use it to compare variants, not as a true error rate.
  `track_identities.py --contact-m` (off by default) cuts both tracklets at
  same-team contacts so the global linker decides who is who. `--w-vel` adds
  velocity continuity to short links. Experiments, and the standing
  improvement loop, are tracked in issue #35.
  To compare variants, score them all on one fixed contact set:
  `contact_swaps.py --reference-tmp-dir <base run>`. By default the set is
  contacts between same-kit tracklets of at least 25 detections, whether
  any run identified them or not (`--reference-set kit`). Don't use
  `--reference-set identity` for comparisons: it only holds the reference
  run's own identified contacts, so that run scores 0 unlinked by
  construction. A contact counts as *unlinked* when either player has no
  identity at the contact frame. Fewer unlinked contacts is part of the
  goal.
  The cuts keep at least `--contact-min-side` detections in *every* piece.
  Before 2026-11-04 only the two ends of the whole tracklet were checked,
  and repeated contacts left tiny middle pieces that skipped the linker.
  `--kit-split-other` (off by default) also cuts a tracklet at a sustained
  flip to official or keeper kit. Without it, the frame-to-frame tracker
  can slide from a player onto the referee and stay there as one team
  tracklet. On Man City v Spurs H1 one City chain followed the ref for
  about 28 s that way. The cut fixes that (official-kit detections on
  outfield identities 0.6% -> 0.1%), but it doesn't win on the #35 scores
  yet.
- **Short-gap fill** (`interp_gaps.py`, issue #47 item 4): gap_status's
  `interpolated` filler (`make_filler`), up to `--fill-max-s` (default 3 s).
  Each gap is filled with a constant-velocity Kalman
  filter and RTS smoother run over the player's own sightings 1 s either side.
  The curve is shifted so it joins both sightings exactly. The fill keeps the
  player's velocity through the gap, where a straight line has a kink at each
  end. Peak speed is capped at 10 m/s and acceleration at 8 m/s²: if the curve
  breaks either cap, the straight line is used instead. If even the straight
  line needs more than 10 m/s, the gap stays empty, because that is a tracking
  jump rather than a hidden player (the filler refuses it: `unknown`).
  `python tools/interp_gaps.py --match-id <id>` is the standalone
  experiment tool (own `interp=True` rows; not on top of a gap-status
  tracks.parquet), and `--holdout` prints the error table.
  **Hold-out test (2026-11-17):** fully seen stretches were blanked and
  refilled, and the fill was compared with the hidden detections. Parameters
  were tuned on even match minutes and the table below is from the odd
  minutes, 600 stretches per length. Values are mean / p95 of each stretch's
  mean error in metres:

  | gap | straight line | RTS |
  |---|---|---|
  | 0.5 s | 0.15 / 0.32 | 0.15 / 0.32 |
  | 1 s | 0.20 / 0.44 | 0.18 / 0.37 |
  | 2 s | 0.39 / 0.87 | 0.27 / 0.56 |
  | 3 s | 0.71 / 1.76 | 0.41 / 0.96 |
  | 5 s | 1.30 / 3.01 | 0.72 / 1.83 |
  | 8 s | 2.48 / 5.55 | 1.47 / 3.22 |
  | 10 s | 3.21 / 7.10 | 2.07 / 4.78 |

  RTS at 5 s is about as accurate as the straight line at 3 s. A cubic
  Hermite spline came close to RTS but was slightly worse at every length.
  These stretches were on camera, while real gaps often happen off camera, so
  treat the table as a lower bound on the error. On the reference half the
  fill covered 12,219 of 15,322 gaps (44k frames). Missing frames in gaps
  under 3 s fell from 55k to 12k. It skipped 1,774 duel-like gaps and 958
  implausible jumps. Team distance rose about 1%, and the median p99 top speed
  fell from about 7.1 to 6.6 m/s. The filled stretches are smooth, so count
  them for distance but not for speed peaks.
- **Verification** (`verify_tracking.py`): see "Reading the verification".

## Reading the verification ("does it match?")
`verify_tracking.py` prints and writes (`outputs/verification/<id>/`):
- **link stability** - share of identity links that survive three perturbed
  re-solves. < ~85% for a team = treat per-player numbers as approximate.
- **implausible hand-offs** - links implying > 8 m/s; each one is in
  `uncertain_moments.csv` with video time + match clock.
- **kit consistency** - share of an identity's readable detections in its own
  team's colours (keepers excluded). Low = the chain picked up opponents.
- **role separability** - how distinct each identity's place in the team
  shape is (mean distance between identities' average offsets / their
  spread). Below 1 = identities are mixing; it catches swaps that no single
  link check can see.
- **Opta events** (`event_checks.csv`) - possession at the moment of each of
  the 23 timestamped first-half events, and whether the named player
  (Cancelo's shots, Rodri's fouls won...) is the event team's player on the
  ball at the last ball sighting before the event (offsides skipped). This
  tests identity persistence AND the name mapping at once.
- **contact sheets** - one row per player, crops spread through the half in
  time order. An identity swap shows as a different-looking person mid-row.
- **the tracking video** - `--minimap` keeps off-screen players as hollow
  markers at their last known spot; watch a player leave and re-enter.
To fix a bad stretch: scrub to the moments in `uncertain_moments.csv`; tune
`track_identities.py` (e.g. `--w-role`, `--role-frame lane`, `--vmax`,
`--max-gap-s`, with `--reuse-tracklets --no-stability` for quick
experiments) and re-run steps 3-10, or add manual roster anchors
(curate_and_identify_players.md - not yet wired into the global linker).

## Benchmarks (issue #75): compare a change against a baseline
`tools/benchmark.py` turns a match's artifacts into one machine-readable
score, so a model or algorithm change can be compared against a baseline
instead of eyeballed. Results live in `benchmarks/<id>/` (small JSON,
committed; see `benchmarks/README.md`).
- `score --match-id <id> --label <name>` -> `benchmarks/<id>/<YYYYMMDD>_<name>.json`
  plus a short table. It only READS `.tmp/<id>/` and `config/` (safe on live
  data). Sections: `provenance` (git commit + dirty flag, library versions,
  input sizes/mtimes, `detections_meta.json`, window, whether the hand fixes in
  `<id>_track_edits.json` applied - tracks are scored WITH them, like every
  tool), `coverage` (detected / interpolated / absorbed / unknown share per
  team and player), `identity` (link stability, fragile and > 8 m/s hand-offs,
  unidentified tracks, role separability, `anchor_consistency`), `possession`
  (vs Opta full match, Opta event agreement), `events` (shot recall, pass
  share), `ball`, `jitter` (frame-to-frame speed / acceleration of detected
  identified rows), `interpolation` (hold-out fill error, 1/3/5 s, fixed seed),
  `slices` (jitter and link rates by box height and crowding), `ground_truth`
  (detection P/R, IDF1, HOTA, names and ball against the hand-checked frames
  of `tools/ground_truth.py`, #78; stubs until some are labelled; pose PCK against the joints of
  `tools/pose_truth.py`; pitch position error in metres from the hand-clicked
  markings of `tools/pitch_truth.py`) and `runs`. A section whose inputs are
  missing says `{"status": "unavailable", "reason": ...}`.
- `linking_gap` (issue #101): outfield players only (role != GK), sampled
  once a second. `detected_share` is how often each outfielder has a detected,
  named box. `linking_gap_share` counts the player-frames where he is missing
  while a detected box in his team's kit, on the pitch, belongs to nobody:
  better linking (appearance, path, elimination) could still win those. It is
  an upper bound, because some free boxes are duplicates or not players.
  `no_box_share` is missing with no such box, which is the detector's to fix
  (#81). Man City H1: 84.6 / 9.3 / 6.2% on master, 87.0 / 6.8 / 6.2% with
  #94. The target set with Fin (#73) is outfield players 95% tracked with the
  right name, and `reachable_gap_share` under
  1%: the part of the linking gap where a missing player could have run to
  the free box (2 m + 9 m/s from where he was last and next seen).
- `anchor_consistency` is a consistency check, not ground truth: the anchors
  constrain the linker, so it only shows where the tracks contradict them.
- `compare A.json B.json` -> metric-by-metric table with deltas and which side
  is better (`--all` adds per-player rows).
- `run --label <name> --match-id <id> -- <command...>` runs a pipeline stage
  and appends wall time, peak RSS of the process tree, peak GPU memory
  (nvidia-smi, when present) and exit code to `benchmarks/<id>/runs.jsonl`;
  `score` with the same label includes those records.
Typical loop: in a scratch `--tmp-dir` (never the live `.tmp`), re-run the
stages on master under `run --label base -- ...` and `score --label base`;
change something, re-run the same stages under `run --label new -- ...`;
`score --label new`; `compare`. Compare like with like: the committed
`*_baseline-live.json` files score the live artifacts, which older code made,
so they're a reference point, not the "before" of an experiment.
Peak RAM of `score` is ~1.4 GB on a 9 M-row whole match (~2.1 GB when track
edits apply); the hold-out sample is capped (`--holdout-n`, default 150 per
gap length) so it stays well under a minute.

## Fixing tracking by hand (Stopframe Tracking tab, issue #42)
Use this when the automatic identities are wrong in places you care about. The
tab lists every possible swap (`contact_swaps.json`) and every loss of 3 s or
more in view. Step through them with n/p. Each fix is one line in
`config/<id>_track_edits.json`:
- `swap`: two players trade names from a frame to the end of the half
  (the *Swap labels* tool, `s`: click two boxes).
- `assign`: "this box is X". On a labelled box it is a swap (the whole track
  follows, not just the clicked tracklet). On an unlabelled fragment, that
  tracklet becomes X and every tracklet X had overlapping it is unlabelled in
  full. (Until 2026-11-24 it traded only for the clicked tracklet's life, which
  was 8 frames on Korea v Czechia's kick-off frame, so relabels cascaded.)
- `lock` (`l`): every name on this frame is right.
- `box`: a hand-drawn box, interpolated up to 5 s to the player's nearest
  boxes.
- `split`, `delete`, `not_player`.
- `ok`: the problem was checked and is fine.

The fixes are applied in order on top of `tracks.parquet` by
`tools/track_edits.py` whenever a tool loads tracks. That covers
`_common.load_tracks`, the Lines picker, phase clips, contact swaps and the
reference comparison. Tools that rewrite tracks (`track_ball.py`) and the
tracker's own checks (`verify_tracking.py`) still see the raw output, so the
fixes are never baked in. After fixing, re-run possession → positions /
physical → phase clips (the match page marks them stale).
- The file stores a fingerprint of the player rows it was made against. If
  `track_identities.py` is re-run and the ids move, the fixes are **not
  applied**. Both the CLI (`python tools/track_edits.py --match-id <id>`) and
  the tab warn about it. Check them again rather than trusting old ids. A
  re-run with `--reuse-tracklets` and the same settings keeps the
  fingerprint.
- A Lines-tab *Fix swap* and a Tracking-tab swap at the same collision undo
  each other. Fix identities in the Tracking tab first, then pick lines.

### Labels carry through the half: pins and Re-link
A swap, a rename or a lock also writes an identity anchor for each named
(detected, not hand-drawn) box on that frame into
`config/<id>_identity_anchors.json`, tagged `"source": "tracking", "edit": <id>`
(Undo removes them). The boxes show a ✓. The fix shows at once from that frame
on, but the linker only uses the pins when **Re-link whole half** runs (the
calibration-run chain: identities, ball, possession, physical, positions,
verify). With pins the linker solves one chain per player through every
pinned tracklet, so labelling the lineup on the first frame and pressing Lock,
then Re-link, rebuilds each whole track from it.
- After the re-run `track_identities.py` rebases the edits file (old copy kept
  as `<id>_track_edits.before-rerun-<time>.json`): naming edits are retired
  (they're in the tracking now), hand boxes / deletes / splits follow their
  player (stored as team + number + name) to his new id, and not-player edits
  follow the box that was marked (saved with the fix as `seen`; at least 50%
  overlap on that frame, or the nearest within 12 frames). Until 2026-12-27
  they followed the tracklet number, which changes between runs: the fix was
  retired, or could land on someone else.
- Pins need shirt numbers: fill them into `config/<id>_reference.json`
  lineups. Without a number a player can't be pinned (the tab says so).

### Start the half at the kick-off, even on a wide shot
The kick-off is the best frame to name everyone (lined up in their own half),
so don't start the window after it because the camera is zoomed out. On
Korea v Czechia (frames 20-269, players ~30 px):
- detect those frames at `--imgsz 1920` (1280 found ~14 of 25 people on the
  pitch, 1920 found ~21);
- `calibrate_auto.py` locked onto the stands there. Chain image homographies
  back from the first calibrated tactical frame instead (fixed camera:
  pan/tilt/zoom only) with `tools/chain_homographies.py --npz <npz>
  --start-frame <kick-off> --anchor-frame <first snapped frame>`. It uses SIFT
  with players and static overlays masked, RANSAC, and steps the reference
  frame back only when the match weakens. On the first half it agreed with
  the earlier hand-run chaining to a median of 0.64 m;
- `track_identities.py` treats frames whose median box is < 0.65 x the
  match's as wide view and starts tracklets from conf 0.15 there (else 0.35).

## Outputs
Committed (the repo is public; nothing cut from footage):
- `outputs/reports/<id>_report.pdf` - possession, positions, shape in/out of
  possession, physical, identity verification, Opta event checks, comparison
  with published data, data-quality appendix.
- `outputs/stats/<id>_stats.csv` (tidy metrics with confidence flags),
  `<id>_vs_reference.csv`, `<id>_team_a_out_of_possession_phases.csv`.
- `outputs/verification/<id>/` - `identity_report.csv`, `event_checks.csv`,
  `uncertain_moments.csv`.
Local only (`.gitignore`: footage and anything cut from it):
- `outputs/videos/<id>_team_a_out_of_possession.mp4` and `..._shape.mp4`.
- `outputs/videos/<id>_team_a_out_of_possession_shape_selected_clips.zip`
  (clip export for PowerPoint, see Phase clips).
- `outputs/videos/<id>_tracking_match00-10min.mp4` (verification sample; the
  full-half render was deferred for disk space - see learnings).
- `outputs/verification/<id>/contact_sheet_team_*.jpg`.
- `.tmp/<id>/` - all intermediates (disposable; `detections.parquet` is the
  one expensive to regenerate, ~55 min).

## Edge cases & learnings (2026-11-03 run)
- **Disk**: the machine's C: was at 99%; background app updates filled it
  mid-run and killed detection (ENOSPC). detect_frames.py now writes chunks
  atomically and resumes; renders use H.264 (~5 MB/min, vs several x for mp4v).
  Check free space before starting; ~1 GB is needed for a half.
- **Page file**: running two full-half renders in parallel (each holds ~2M
  track rows in RAM) with the usual desktop apps pushed Windows' page file
  to 24 GB and took free disk from 5 GB to ~130 MB. Run memory-heavy stages
  one at a time on this machine; a reboot shrinks the page file back. The
  full-half tracking video (~330 MB, ~12 min to render) was deferred for that
  reason - a 10-min sample was rendered instead:
  `render_tracking_video.py ... --start-s 46.04 --end-s 633.36 --output ..._tracking_match00-10min.mp4`.
- **OpenVINO on Intel**: `pip install openvino`; the iGPU ran yolo26n at
  36 ms/frame vs 115 ms CPU torch with identical boxes. The NPU can't compile
  yolo26 (unsupported Floor op on int64). Export dirs must end in
  `_openvino_model` or ultralytics won't recognise them.
- **yolo26 duplicates**: its NMS-free head emits near-identical box pairs for
  ~8% of person boxes; unsuppressed they cut median tracklet length from ~190
  to ~45 frames. `suppress_duplicates()` (IoU 0.6) is mandatory.
- **Which yolo26 head (issue #47, 2026-11-17)**: the cached half detections
  came from the NMS-free one-to-one head (OpenVINO export). On pphub
  (CUDA, ultralytics 8.4) `detect_frames.py` with default flags runs the
  one-to-many head + NMS at IoU 0.7 instead. On a 4-min duel-heavy window
  (frames 65250-71249) that gave 258 instead of 178 player track ids and a
  median team tracklet of 121 instead of 193 frames, at the same coverage
  (86%). `--nms-free` is therefore the default since #47 (`--no-nms-free`
  for the old NMS head). Loosening NMS to
  keep the hidden player in a duel did not help: `--iou 0.8/0.85` alone is
  undone by the duplicate filter; with `track_identities.py --dup-iou` raised
  to match, the duplicates triple to five-fold the tracklets, coverage
  falls to 72% / 68% and suspected swaps rise from 2 to 8 / 17. Soft-NMS
  (sigma 0.5) and `--imgsz 1536` didn't help player coverage either, though
  1536 found the ball (conf >= 0.25) in 63% of frames instead of 54%.
  Kit-aware duplicate suppression (keep overlapping opposite kits) rescued
  < 0.01 boxes per frame: the hidden player's box reads the front player's
  shirt. Treat the duel case downstream (gap filling), not in the detector.
- **Players who trade places (issue #101)**: the linker tells teammates apart
  by their place in the team shape, read off the named clips. Between two
  clips it expects a player at the earlier place or the later one
  (`--shape-between either`), because wingers who swap do it at some moment.
  When they swap and swap back between two named clips, only the path can
  tell. Naming a clip soon after a swap (Man City: Foden and Sterling traded
  wings between the opening clip and the middle one) helps more than any
  setting: weights, sigmas and a second pass were all within noise.
- **Trying another detector (issue #81)**: `tools/compare_detectors.py run
  --match-id <id> --out <scratch dir> --models yolo26n.pt@1280
  yolo26s.pt@1280 ...` puts each model over the ground-truth clips (a few
  minutes of GPU, so check `media-busy`), and `score` compares them: against
  the labels once some frames are done, until then against the people two
  strong models (`--panel`, run them too) both find, which is agreement and
  not accuracy. yolo26s at 1280 finds more people and takes twice as long per
  frame, but through the linker it lost held-out names (docs/roadmap.md §7).
  yolo11s keeps most names but finds the ball half as often. yolo26n stays
  the default. A better box count alone isn't a win: rerun
  the linker with its held-out folds, and repeat it with a random 2% of
  the boxes removed, since 3 names either way is noise. Weights without an
  NMS-free head (yolov8, yolo11) run with NMS, and `detections_meta.json`
  says so. `detect_frames.py` has no square input, which RT-DETR needs.
- **The ball as a player (issue #109)**: the detector sometimes calls the
  ball, or a ball-sized object such as a pitchside camera, a person, and a
  player's track can run onto it. `ball_boxes()` drops a person box before
  tracking when both its sides are under `--ball-ratio` 0.5 x the frame's
  median person height and it overlaps a ball detection (IoU >= 0.1). A
  player standing over the ball is several times its size and stays. Man
  City H1: 2 boxes, Korea: 279, all checked on the picture, none a person;
  benchmarks unchanged. It does not catch an object the ball detector
  misses: the physio's bag at Man City f64000-64131 still carries a name.
  Rules tried for that and dropped: drop every ball-sized box, unname a
  still ball-sized box in the wrong kit, re-ID similarity. Each also hit
  crouching or cut-off players. Bags and cones go into the detector
  retrain (#81).
- **Kit colour flicker**: distant sky-blue washes towards white at 720p;
  hard thresholds left 22% of tracklets team-mixed. The self-trained colour
  model + flip-cutting brought that to ~5%.
- **Green goalkeeper**: Ederson's all-green kit is masked as grass by the kit
  features (shirt_n = 0). Handled as "unreadable + near own goal". A
  referee in dark green has the same signature - team classes require team
  votes on >= 50% of ALL detections, which keeps him out of the teams.
- **Spare balls**: ~54% of raw ball detections were spare balls on the
  perimeter plinths; dropped by projecting off the pitch (>1 m outside).
- **Reward design**: a per-tracklet (count) reward made the flow chain short
  wrong pieces instead of one long right tracklet; reward per second covered.
- **Distance**: on-camera players skew towards the ball, so "scaled to the
  full half" distance leans high; smoothing (0.5-2 s) changed it < 8%.
- **Clock sync**: the PL scoreboard ticks on a fixed frame phase; its reading
  at the whistle matched Opta's end-of-half second exactly (2824 s).
- **`_common.apply_calibration` was O(frames x rows)** for dynamic
  calibrations (a per-frame loop rescanning every row): fine for 300-frame
  clips, hours for a 70k-frame half (compute_possession stalled). Now a
  chunked per-row einsum - identical output, ~90x faster.
- **Verification design**: score possession at the moment of each event
  (fouls are committed against the team on the ball; corners come from the
  attacking spell) - scoring the dead ball *after* a foul blames the
  tracker for the fouler standing next to the ball. For named players use the
  event team's player on the ball at the last ball sighting before the event
  (the nearest body at a shot is often the blocking defender) and skip
  offsides (the named player is the pass receiver).

## Results of the 2026-11-03 run (first half, 46.9 min tracked)
- Calibration: 70,284/70,284 frames snapped to the lines, 0 lost (spot checks
  every ~5 min sit on the paint). Camera solved at x 52.5 m (halfway line),
  52 m behind the near touchline, 34 m up.
- Identities: 71% of on-pitch person detections identified; outfield
  coverage 78-90% per player (keepers: Lloris 71%, Ederson 13% - the camera
  lived in Spurs' half); kit consistency 0.99; 70/1,793 hand-offs implausible.
- **Limit found: long-term identity.** Links stable under perturbation: City
  70.5%, Spurs 62.2%; role separability 0.82 / 0.69 (< 1 = identities mix);
  same-named-player Opta events land on the same identity 1/5 times. Over
  minutes, chains swap among rotating players - City's front five collapse
  to one average spot in avg_positions_team_a_by_phase.png. Tried and
  rejected: head-region skin/hair tone (at ~30 px the "head" reads as shirt
  colour), lane-based role descriptor, role weights 0 / 0.5 / 2.5 / 4
  (baseline 1.5 was best; the landscape is noisy). **Names are therefore
  role-inferred and indicative; per-player stats are indicative; team-level
  stats (possession, territory, shape by depth, distance totals) don't
  depend on identities.** Next step if per-player identity matters: manual
  anchors (label_roster.py on ~10-20 frames) + an anchor-constrained linker
  (multi-commodity flow per inter-anchor segment, e.g. scipy milp/HiGHS).
- Possession (time held): City 60.7% / Spurs 39.3% (Opta full match 71.2 /
  28.8; Spurs Odyssey: City had 90% in the first 10 min after half-time, so
  a lower first-half share is plausible). 18/23 Opta events agree.
- Field tilt (located-ball time in each attacking third): City 84.1% vs
  Opta final-third entries 82.0% - the cleanest external agreement.
- Distance (tracked time): City 51.2 km, Spurs 54.0 km; scaled to the full
  half 62-64 km - ~10-15% above the typical 52-58 km because a
  ball-following camera over-samples active players.
- City out of possession: 55 phases, 17.8 min (20.0 min compilation).
- Ball tracking: drops at goals (ball in the net / goal mouth not detected,
  a false ball elsewhere wins) - check goal moments in the tracking video.

## Whole match: more than one period (substitutions)
`track_identities.py` assumes the same 11 v 11 for its whole window and reads
attacking directions from the keepers, so a match is tracked one period at a
time and joined with `tools/track_periods.py` (issue #56).
1. In `config/<id>_match.json` give each period `start_frame` / `end_frame`,
   plus `kickoff_frame` and `clock_start_s` (2700 for the second half). Put
   the substitutions in `config/<id>_reference.json`:
   `{"team", "minute", "off": {"number", "name"}, "on": {"number", "name"}}`,
   with an optional `"frame"` once checked on video (without one, the swap
   is at the middle of the minute).
2. Per new period, in its workspace `.tmp/<id>/periods/h<n>/`:
   - `detect_frames.py --tmp-dir <ws> --start-frame/--end-frame`, then
     rename `detections.parquet` to `det_<start>.parquet` (wide kick-off
     frames at `--imgsz 1920`);
   - `calibrate_auto.py --tmp-dir <ws> --calibration <ws>/config/<id>_calibration.json`
     (the search ranges come from the calibration file);
   - `chain_homographies.py` for the wide kick-off frames.
3. `track_periods.py --match-id <id>` runs four stages:
   - **merge** folds the period files into the match's detections and npz;
   - **identities** and **ball** run per period;
   - **combine** joins the halves: second-half players take the first-half
     identity whose place in the team shape is closest (Hungarian matching,
     before that team's first substitution; names from that half's
     calibration clips win), and substitutes get new ids from 12 / 112;
     the Tracking tab's fixes are rebased.
4. Then run possession, physical and positions as usual.

