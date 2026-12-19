# Pose estimation proof of concept (#76)

2026-12-19. Tool: `tools/estimate_pose.py` (experimental; not a Stopframe stage
yet). Top-down pose on the existing tracked boxes: every skeleton belongs to a
persistent track_id, with no second person detector.

## Setup

- Windows: Man City v Spurs frames 30000–30750 (30 s, 720p, 151 sampled frames,
  3,033 player crops), Korea v Czechia frames 40000–40900 (30 s, 1080p, 181
  sampled frames, 2,148 crops). Every 5th frame, identified players only.
- Scratch dir `/srv/football-data/tmp-exp/pose76/` (live `.tmp` only read via
  symlinks; the Korea track edits copied into a scratch config dir).
- GTX 1060 6 GB, with ~1.9 GB already held by the voice bot's Whisper.

## Speed and memory (GPU, steady state)

| Backend | ms / crop (City · Korea) | crops / s | peak VRAM | Notes |
|---|---|---|---|---|
| RTMPose-s (ONNX) | 6.4 · 6.6 | 151–157 | 344 MB | |
| RTMPose-m (ONNX) | 7.9 · 9.6 | 104–126 | 600 MB | |
| YOLO26n-pose (Ultralytics, on crops) | 5.7 · 4.9 | 176–203 | 260 MB | finds **no person** in 14.8% (City) / 11.1% (Korea) of crops |
| RTMPose-s on CPU | 18.3 | 55 | — | 5-frame smoke test |

A whole half (~70k frames, ~20 identified players) at RTMPose-s speed takes about
2.6 h at every frame, or about 30 min at every 5th frame.

**GPU runtime:** onnxruntime-gpu 1.32 targets CUDA 13, which dropped Pascal. On
the 1060 use the CUDA 12 build (1.23.2 verified), with torch imported first so
its CUDA 12 libraries are loaded. See `requirements-pose.txt`.

## What the skeletons are worth (visual check, contact sheets)

Keypoints the model scores ≥ 0.3 ("observed"), by box height:

| Box height | City RTMPose-s | City RTMPose-m | City YOLO | Korea RTMPose-s | Korea RTMPose-m | Korea YOLO |
|---|---|---|---|---|---|---|
| < 30 px | 77% | 73% | 51% | 58% | 31% | 31% |
| 30–50 px | 94% | 91% | 74% | 79% | 72% | 62% |
| 50–80 px | 95%* | 73%* | 49%* | 98% | 97% | 82% |

\* only 22 boxes, mostly two merged players (see below).

**These scores are not accuracy.** RTMPose's SimCC scores are uncalibrated. The
contact sheets show confident skeletons that are wrong, for example left/right
leg swaps and a fallen player drawn as a box shape. No accuracy number is
possible until there are hand-labelled keypoints (#78).

By eye:
- **≥ 50 px upright players (Korea 1080p):** skeletons follow the body well.
  Shoulders, hips and ankles land where they should. Usable for body
  orientation and an ankle-based ground point, pending measurement.
- **30–50 px (most Man City players at 720p, median box 34 px):** mostly
  plausible for upright, isolated players. Limb detail is guesswork, and
  left/right swaps are common.
- **< 30 px:** unreliable. Many joints scatter (low scores) or collapse onto
  the shirt.
- **Merged boxes:** on the 720p tactical camera, a "tall" box is usually two
  players overlapping (a tracker artefact). The skeleton then spans both bodies.
  A production stage must skip or flag boxes whose aspect ratio says two people.
- **Fallen / lying players:** wrong at every size.

## Verdict

- **Default backend: RTMPose-s.** It keeps as many keypoints as -m, or more, at these sizes,
  looks as good on the sheets, is ~25% faster and uses ~half the VRAM, and is
  Apache-2.0 (#77). RTMPose-m buys nothing visible at 30–50 px.
- **YOLO26n-pose: no.** It misses the person in 11–15% of crops, keeps the fewest
  keypoints, and is AGPL.
- ViTPose: not tried. Nothing here suggests a bigger model fixes 30 px inputs;
  that needs the research in #80 (temporal models, anatomical priors,
  super-resolution, domain fine-tuning).
- Pose is **usable as a cue for upright players ≥ ~40–50 px** (body orientation,
  ankle point for #84) once #78 measures it. Treat it as **not usable below
  30 px**. Don't publish per-player pose metrics before #78.

## Recommendations for #79 (production stage)

**Implemented in #79:** items 1-3 as the optional `b_pose` Stopframe stage (`tools/estimate_pose.py`: rtmpose-s, every 5, min height 30, min aspect 1.6, median smoothing with `raw_x/raw_y` kept, gaps up to 2 samples filled as `estimated`), and a Tracking tab Skeletons toggle with a min-score slider (default 0.3, estimated joints dashed and dimmer) in place of the fixed 0.5 dimming of item 4.

1. RTMPose-s default, `--min-height 30`, skip boxes with h/w < ~1.6 (merged or
   lying).
2. Keep raw scores; add temporal smoothing and short-gap interpolation with an
   `estimated` status.
3. Sample every 5th frame by default (≈30 min per half on the 1060). Full frame
   rate only for selected clips.
4. Show the skeleton overlay in the Tracking tab dimmed below 0.5 score so
   doubtful joints read as doubtful.
Contact sheets (RTMPose-s, 8 random players per height bucket; green = score ≥ 0.3, red = below): [Man City 720p](img/pose76_mancity_720p_rtmpose-s.jpg), [Korea 1080p](img/pose76_korea_1080p_rtmpose-s.jpg).
