# Stopframe: web front end

A browser UI over the `tools/` pipeline (issue #17). It runs each stage of
[workflows/generate_match_report.md](../workflows/generate_match_report.md)
as a background job with a live log and a progress bar, shows each match's
stage status, and serves its outputs (report PDF, stats CSV, tracking video).
The visual design follows the "Match Analysis Workspace" canvas linked from
the issue.

```bash
python tools/serve_app.py                    # http://<host>:8780/
python tools/serve_app.py --busy-check ~/claude-tg/bin/media-busy   # on pphub
```

Use `.venv/bin/python` on pphub. Needs `fastapi` and `uvicorn` (in requirements.txt).

## What it does
The top bar has five tabs: **Matches**, **Edit**, **Code**, **Players** and
**Library**. The activity chip on the right (*Idle* / *1 running*) opens the
job history.

- **Matches**: every ingested match (`.tmp/<match_id>/meta.json`) with a
  per-stage status strip, plus the videos in `videos/` with an **Ingest**
  button for the ones that haven't been ingested yet.
- **Match page**: the pipeline stages in workflow order. Each stage shows
  *to do / done / stale / blocked*, based only on which artifacts exist and
  how old they are (`app/matches.py`), with a **Run** button and an options
  form. Leave a box empty to use the tool's own default. Outputs can be
  downloaded from here. The side column has the match's **Details** (season,
  round, date, teams, home side, result, lineups and linked files, from
  `config/library.json`: press *Edit*, or *Import from match config*) and
  its **Jobs** with the live log.
- **Jobs** (`#/jobs`, from the activity chip): the history of every job, with
  its log, exit code and timings. Queued or running jobs can be cancelled.
- **Edit** (broadcast matches): everything that edits the match video, in
  three modes switched at the top: **Clips** (the default), **Phases** and
  **Tracking**. The route is `#/edit/<id>?view=clips|phases|tracking&team=…`
  (`app/static/edit.js`); old `#/lines/…` and `#/tracking/…` links still work.
  *Fix tracking here* on a clip, or the *Tracking* button in Clips or Phases,
  opens Tracking on the frame you're on, with *← Back to clip* / *← Back to
  phase* to return. Fixes made there show in Clips and Phases straight away.
- **Edit → Phases**: pick the back line and midfield line for each
  of a team's out-of-possession phases. This is the browser version of
  `tools/select_shape_players.py`. Click a player to cycle none → back →
  midfield. Right-click (or use Re-link mode) to put a lost chain back on a
  player. **Fix swap** (`x`) is for chains that jumped to the wrong player
  when two players collided: tap the chain, then the right player. The
  picker finds the swap moment (the two players' closest approach in the
  last 6 s) and cuts the chain there. If the other player was also on a
  picked chain, that chain swaps back too. Cut anchors are saved as
  `[frame, track_id, 1]` ("from this frame on"), which the renderer and the
  CLI picker understand.
  **Auto-fix jumps** (`j`, issue #44): label the players first, ideally on
  the phase's first frame (`|◀` / `Home` takes you there). Auto-fix then
  walks each chain out from your first label. Wherever it moves further
  between two sightings than a player can (more than 2 m + 10 m/s × the
  gap), it puts the chain back on the nearest player no other chain is on.
  That's judged from where he was heading in the frames before, and the
  pick must still be there 0.2 s after. If the track the chain was on comes
  back within a second, that track wins. It adds cut anchors to the draft
  and never moves your own labels. A jump onto one of your labels, or back
  onto a track you labelled as that player, counts as right. Blue markers
  on the strip are fixes. Red ones need you, because nobody unlabelled was
  in reach: it jumps to the first, and `n` steps through them. Nothing is
  saved until Save + next. It doesn't catch swaps where the two players are
  touching (no jump): use Fix swap for those. A strip under the frame shows each chain as green (detected), amber
  (filled), violet (filled inside a duel gap, `absorbed` in `gaps.parquet`) or
  red (lost), with white ticks at hand-offs. Picks are saved to
  the same `config/<id>_<team>_out_of_possession_shape_selection.json` the
  CLI picker uses, so either one can carry on from the other.
  **Render picked lines** queues `cut_phase_clips.py --shape-selection`.
  **Clip export** (issue #37): tick the phases you want in the list (or use
  Keep all / Drop all) and trim each one with *Start here* `[` and *End
  here* `]`. `e` toggles the current phase, and *Full phase* undoes a trim.
  The strip greys out what's trimmed off. Choices save as you go to
  `config/<id>_<team>_out_of_possession_export.json`. **Export clips (zip)**
  queues `cut_phase_clips.py --shape-selection --export-selection --separate`:
  one MP4 per kept phase, with your lines, zipped for PowerPoint. Download it
  from the match page or from *Download last zip*.
  **Identify** (`i`, issue #16): tell the tracker who players are. In
  Identify mode every box shows its tracked shirt number: white is
  role-inferred, gold is set by you, and a red **?** means unidentified.
  Click a player, or drag a box round one the tracker missed, then pick a
  name from the lineup (`config/<id>_reference.json`). You can also do it while
  picking lines: Shift-click (or long-press on a phone) a player to open the same
  name picker without leaving Pick mode. In Pick mode each B/M marker shows the
  shirt number of the player it's on (gold if you set it), and unpicked
  players show a small number (red **?** if unidentified). Each pick is an
  *anchor*, saved to `config/<id>_identity_anchors.json` (frame plus the
  detection's box). Identify mode also draws every other detection at the
  frame as a dashed grey box (the other team, keepers, and fragments the
  tracker never put on a team), so they can be named too. A box dragged
  round a player the detector missed on that frame is anchored at the
  nearest frame within 1 s where their feet are in or just around the box.
  Until you apply it, the box shows your pick at once as **27•** for the
  stretch of track it was made on, and the box the last run called 27
  swaps to the picked box's old number (also with a •), or shows **27?**
  if that can't be worked out. **Apply to tracking** queues *Track identities* with
  cached tracklets (about 3 min). That run names each identity chain after
  the player its anchors point at, and moves anchored fragments onto the
  right player (`tools/identity_anchors.py`). Re-run *Track ball*, *Compute
  possession* and the stats stages afterwards, so stats and paths for the
  whole match use the corrected identities.
  The chain, gap-filling and re-link logic runs on the server
  (`app/lines.py` calls the same functions), so the page shows exactly what
  the render will draw. Keys: a/d ±0.5 s, A/D ±2 s, ,/. ±1 frame, Home phase start, k
  play, j auto-fix, n next auto-fix marker, Enter save + next, s skip, r auto guess, c clear, p previous.
- **Edit → Clips** (issue #58, the default mode)
  lists the clips `tools/detect_clips.py` found for the team picked. Under
  **Set pieces** come goal kicks, throw-ins, corners and free kicks. Then
  **Shots & key chances** and **Passes into the final third**. Click one to
  play it.
  - Untick the wrong ones. *Keep all* / *Drop all* work per heading or
    subheading.
  - Trim with `[` / `]`.
  - *Export clips (zip)* queues `tools/export_clips.py`: one MP4 per kept clip,
    in folders per heading. Download it from *Download last zip*.
  - Choices save to `config/<id>_clips_export.json`.
  - Clips tied to a published event (`match_events` in the reference: ESPN
    shot map, commentary) show its minute, player and outcome.
  - Run *Detect clips* on the match page first. See
    [workflows/detect_clips.md](../workflows/detect_clips.md).
- **Edit → Tracking** (issue #42): follow every player's track
  and fix it by hand. The video has a box and a name on every identified
  player: solid when tracked, dashed amber when predicted across a gap of
  1 s or less, dashed yellow for your hand-drawn boxes. Unlabelled boxes are
  grey and dashed. A **top-down pitch** beside it shows the same frame: every
  player, the ball and the camera's view from the calibration. Lost players
  sit at their last-seen spot as a dashed red ring, and players off camera
  are faded. **Tracks** has one lane per player over a 1-15 min window:
  tracked / predicted / lost (no box while the last spot is in view) / off
  camera / your box / in a duel (purple). Positions the identity
  pipeline filled itself (`gap_status.py`, #47) show as predicted (short
  gaps) or in a duel (hidden in an opponent's box), never as lost. Diamonds above the lanes mark problems: possible swaps
  from `contact_swaps.json`, and losses of 3 s or more. When the playhead is
  on one, a banner offers the fix: *Swap them from here*, *Draw box for #N*,
  or *Not a swap* / *Ignore*. Other fixes:
  - **Swap with… from this frame on**: pick a teammate.
  - **Not him from here**: splits the track.
  - **Delete box**: on this frame only.
  - **Not a player**: the piece of track is a referee, coach or fan.
  - **Draw box**: drag round the player. Your box is interpolated to the
    player's nearest boxes up to 5 s away.
  - Click a grey box to say who it is.

  Fixes save as you go to `config/<id>_track_edits.json`. They are never
  baked into `tracks.parquet`: `tools/track_edits.py` applies them whenever a
  tool loads tracks (`_common.load_tracks`). Clips and Phases pick them up
  straight away. Possession, positions, physical and the tracking render
  show as *stale* until you re-run them. Keys: k play, ,/. ±1 frame,
  a/d ±2 s, n/p next/previous problem, b draw, Esc cancel.
- **Label** (`#/truth/<id>`, the *Label* button in Edit → Tracking, issue #78):
  hand-check a few short clips so detection, tracking, names and the ball can
  be scored against the truth. Pick the clips first with
  `python tools/ground_truth.py sample --match-id <id>`: 4 s each, a frame
  every 0.4 s, covering small and large players, a crowd, a fast camera and
  ordinary play. The boxes start as a draft from the tracker: fix the wrong
  ones, name the yellow ones, draw the missed ones, mark the ball. Naming a
  box names that track in the clip's other open frames too. *Frame done*
  counts the frame; drafts never count. Labels save to
  `config/<id>_ground_truth.json` and are scored by
  `python tools/ground_truth.py score` and `benchmark.py score`.
- **Body joints** (`#/truth/<id>?pose=`, from the Label page's clip list,
  issue #78): twelve joints on about 40 single players per match, to score pose
  estimation. Pick them with `python tools/pose_truth.py sample --match-id <id>`.
  One player fills the stage and the page asks for each joint in turn: click it,
  or h for "can't tell". There is no drafted skeleton, so the labels aren't
  pulled towards a model. Score with `python tools/pose_truth.py score`.
- **Pitch markings** (`#/truth/<id>?pitch=`, same list, issue #78): painted
  corners and spots clicked on 12 frames spread over the match, to measure how
  many metres off the calibration is. The page names a marking and shows it on a
  small pitch map: click once to zoom in, once more exactly. Pick the frames with
  `python tools/pitch_truth.py sample --match-id <id>`, score with
  `python tools/pitch_truth.py score`.
- **Players** (issue #16, also *Players* on a broadcast match's page): every
  player's whole-match path, heatmap and running stats, computed from
  `tracks.parquet` by `tools/player_paths.py` (`app/players.py` wraps it).
  Pick a player on the left. The pitch shows where they were (heatmap:
  seconds per 2.5 m cell, square-root scale), their path at 2 Hz, the team's
  average positions with them highlighted, and which way the team attacks.
  The sliders and presets (0–15′, 15–30′, …) limit everything to part of
  the match. Stats: distance, minutes tracked and coverage, per-90
  distance, average and top speed (99th percentile), sprints (25 km/h or
  faster held for at least 1 s) and distance per speed band. Gaps in the tracking
  are left out, so distance is a lower bound. Names come from
  `player_map.json`: a gold dot means anchors you set in Identify mode, and
  the note under the stats says how many of a chain's joins were
  uncertain. A wide heatmap with many uncertain joins usually means the
  chain picks up a team-mate, so add anchors in Edit → Phases (Identify) and press
  *Apply to tracking*. The tab reloads the new identities by itself.
- **Library** (issue #16): teams, players, competitions, seasons and
  squads. It all lives in one hand-editable file, `config/library.json`
  (`tools/library.py`, `app/library.py`). Which season and teams a match
  belongs to is set in the **Details** panel on its match page. *Import from
  match config* there fills season, teams and both lineups from
  `config/<id>_match.json` and `_reference.json`. Running it again only
  fills gaps and never overwrites your edits. *Competitions & seasons*
  adds and renames them. Each team page edits name, short name, colour and
  kit, and the **squad** for a chosen season: shirt numbers belong to the
  squad, not to the player, so a new number or a transfer next season
  keeps history straight. A typed name that's already in the library links
  to that player. Every change is checked before it's saved: no shirt
  number twice in a squad, no deleting a team or season that's still
  used. The Identify picker (Edit → Phases) lists the match lineup, then the
  rest of the squad as subs.
- **Code** (issue #3): the match video with a *code window* of tagging
  buttons beside it, like a Sportscode code window or a Nacsport category
  board. Press a button, or its hotkey, while the video plays to make an
  *instance*: a clip from `lead` seconds before to `lag` seconds after that
  moment (set per button, for example Shot −8/+5 s). The new instance is
  selected, and the label buttons underneath describe it, one label per group:
  Team (the two teams), Player (the match lineup from
  `config/<id>_reference.json`, narrowed to the team once a Team label is
  set), Outcome, Zone, or any groups you add. Label groups can have hotkeys
  too. `[` / `]` move the selected clip's start/end to the current time,
  Delete removes it (Ctrl+Z undoes), Space plays, ←/→ jump 2 s (Shift: 10 s),
  and `,` / `.` step one frame. A strip under the video shows every instance
  along the match (click to seek), and the list below plays one from its
  start when you click it. **Edit layout** changes buttons (colour, label,
  hotkey, seconds before/after, order) and label groups. Layouts save as
  templates in `config/code_windows/<name>.json`, and *Default* is built in.
  Four more are ready-made (issue #24, `app/layouts.py`): *Set pieces*,
  *Training session*, *Rugby union* and *Basketball*. Save an edited one under
  the same name and yours is used instead; **Back to ready-made** in the
  editor undoes that. **Layout file** under the buttons downloads the layout
  as a small JSON file, and **Load…** adds one from a file. Loading never
  replaces a layout you have: a taken name gets a number (*Pressing 2*).
  Instances save as you go to `config/<id>_instances.json`. Each one keeps
  its code name and colour, so later layout edits never change past tags.
  **CSV** downloads them, one column per label group. The video is served
  from `GET /api/matches/{id}/video` with HTTP Range, so the browser can seek
  without downloading the whole file. It needs a codec the browser plays
  (H.264 MP4 does).
  **Smooth copy** (issue #20): match files have a keyframe only every 6–9 s,
  so jumping around is slow. The *Make smooth copy* stage on the match page
  (`tools/make_proxy.py`) writes `.tmp/<id>/proxy.mp4`: at most 540 px high,
  a keyframe every second, the same frame times and sound. The Code tab then
  plays it, with a Smooth / Original switch next to the speed. Tracking,
  exports and the Edit tab always use the original. Delete `proxy.mp4` to go
  back; a copy made from a video that has changed since is ignored.
  **Search and Matrix** (issue #11): the search box above the instance list
  takes boolean queries: `code:Shot AND Outcome:Success`,
  `(code:Pass OR code:Cross) NOT Zone:"Defensive third"`,
  `Team:"Man City" -Outcome:*` (no Outcome label yet), or a bare word that
  matches anywhere. `AND`/`OR`/`NOT` (or `&&` `||` `!`, or `-` before a term),
  brackets, `value*` for a prefix, `group:*` for "has a label"; case doesn't
  matter, and two terms side by side mean AND. The search filters the list
  and dims the other instances on the strip. The **Matrix** panel counts
  instances by code (rows) and label (columns, one block per label group, `—`
  for "no label"). Click a count, a code or a label to search for it;
  Shift+click adds it to the current search with OR. While a search is on,
  cells show `matching/all`. **Play filtered** plays the matching clips back
  to back in time order (⏮ ⏭ Stop; seeking somewhere else stops it), and
  **CSV (filtered)** downloads only those. The parser and matrix are
  `app/instance_query.py`, served by `GET /api/matches/{id}/instances/search`.
  **Playlists** (issue #12): the panel under the instance list. **+** on an
  instance adds it to the chosen playlist, and **+ Add filtered** (or *Add
  all*) adds everything the search shows; the first one asks for a name. Drag
  the grip or use ↑/↓ to reorder, and type a note under any clip. **Play**
  runs the playlist back to back in its own order with each clip's note under
  the video; clicking a clip plays from there. Playlists follow later trims
  and labels. A clip whose tag is deleted, or replaced by a new event
  detection, stays playable and says *tag deleted*. They save to
  `config/<id>_playlists.json` (`app/playlists.py`). Exporting one as a video
  is #13.
- **Not built yet**: Review (#1) and Sorter (#4). They work on Code's tagged instances, so each will appear inside
  Code when it's built. They have no placeholder tabs.

## Two pipelines
A match whose `config/<id>_match.json` exists gets the **broadcast** pipeline
([workflows/track_identities.md](../workflows/track_identities.md)): detect,
automatic calibration, identities, ball, possession, then phase clips and the
picked-lines render. Every other match gets the **match report** pipeline.
When a video is ingested, a `config/<stem>_<sha8>_match.json` with the
matching name is passed in automatically. `detect_frames.py --device auto`
uses CUDA when it's available, so it runs on pphub's GTX 1060.

## How jobs run (`app/jobs.py`)
- Each job runs one subprocess, `python -u tools/<tool> <args>`, from the repo
  root. Args come only from `app/catalog.py`: the browser can pick which
  stage to run and fill in that stage's own options, but can't add other
  flags, and video paths have to point inside `videos/`.
- **Heavy** stages run under `nice -n 10 ionice -c3` in two lanes: GPU
  (tracking, detection, rendering) and CPU (automatic calibration,
  identities, verification, phase clips). Each lane runs one job at a time,
  so the CPU lane can run alongside the GPU one. If you start the app with `--busy-check`,
  they also wait while that command exits 0 (for example, while
  Jellyfin/Kodi is playing). Use **Run now** to start one anyway. Light
  stages run two at a time.
- Records and logs go in `.tmp/jobs/` (disposable). After a restart, jobs
  that were running show as `interrupted`.
- **Progress**: a tool prints `PROGRESS <done>/<total> <label>` lines through
  `_common.Progress`. These lines drive the progress bar and are left out of
  the log. `run_tracking.py`, `estimate_camera_motion.py` and
  `render_tracking_video.py` print them. Tools that don't show a moving bar
  with no percentage.

## Not in the app yet
- `calibrate_pitch.py` and `label_roster.py` are interactive, so they still
  run by hand. The match page shows their status and links to the workflow.
  The `web-calibration` branch has a browser calibration UI that could be
  folded in later.
- No auth: it's meant to sit behind Tailscale. Users are issue #21, and a
  persistent job queue is issue #19.

Ports: 8765/8766 are used by Jellyfin live TV, and 8790 by
`calibrate_pitch.py`'s web mode, so this app defaults to 8780.

Tests: `.venv/bin/python -m pytest tests/test_app.py`

**Poses (experimental, #79):** the broadcast pipeline has an optional "Estimate poses" stage
(`tools/estimate_pose.py`, RTMPose on the tracked boxes, every 5th frame, GPU lane). It writes
`.tmp/<id>/poses.parquet` (smoothed COCO-17 joints per track, short gaps interpolated) and `poses_meta.json`
(including the track-edits fingerprint, so a later hand fix shows it stale). It needs `onnxruntime` and `rtmlib`
(`requirements-pose.txt`, or `POSE_PYTHONPATH` in the environment/`.env`). When `poses.parquet` exists the
Tracking tab gets a **Skeletons** toggle (off by default) with a min-score slider (default 0.3); the
`/tracking/frames` records then carry `k`: `{track_id: 17 x [x, y, conf, code]}`, code 0 observed / 1 estimated / 2 missing.
