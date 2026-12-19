# Hardware, presets and GPU safety (#87)

Code: `tools/hardware.py`. Run `python tools/hardware.py` for a report
(`--no-benchmark` skips the ~2 s matmul test, `--json out.json` saves it).

## What the probe reports

GPU name, compute capability, total and **free** VRAM (torch `mem_get_info`,
else nvidia-smi), driver and torch CUDA version, torch version, measured
fp32 vs fp16 matmul TFLOPS (`fp16_faster` only when fp16 is >= 1.3x fp32),
onnxruntime version and execution providers (CUDA, TensorRT; the pose libs are
found through `POSE_PYTHONPATH`), CPU cores and RAM. Without a GPU, torch,
nvidia-smi or onnxruntime the fields are None/False and nothing crashes.

## Presets (picked from FREE VRAM at run time)

Other services hold VRAM on pphub (Whisper ~1.9 GB, Kodi while playing), so
total VRAM is the wrong input. A tier is chosen when free VRAM >= its
threshold, which sits a little under the nominal card size.

| Tier | Free VRAM | Detect (`detect_frames.py`) | Pose (`estimate_pose.py`) | Re-ID batch |
|---|---|---|---|---|
| cpu | no GPU or < 700 MB | yolo26n, imgsz 960 | rtmpose-s, batch 8 | 16 |
| 6 GB | >= 700 MB | yolo26n, imgsz 1280, batch 1 | rtmpose-s, batch 16 | 32 |
| 16 GB | >= 12 GB | yolo26s, 1280, batch 2 | rtmpose-m, batch 32 | 64 |
| 24 GB | >= 19 GB | yolo26m, 1280, batch 4 | rtmpose-m, batch 64 | 128 |
| 32 GB+ | >= 26 GB | yolo26l, 1280, batch 8 | rtmpose-m, batch 128 | 256 |

Only the 6 GB row is measured (`docs/pose_poc.md`: rtmpose-s 344 MB, -m 600 MB
peak). The larger rows are extrapolations: treat them as defaults to test, not
facts. `detect_frames.py` predicts one frame at a time and has no batch option,
so the detect batch is advisory; presets are not wired into any stage's
defaults. Re-ID applies once `embed_tracklets.py` exists. Sequential model
loading: load, run and free one GPU stage at a time (the pipeline stages are
already separate processes).

## Safety helpers

- `ensure_free_vram(min_mb=700)` raises `LowVramError` when a GPU has less than
  700 MB free (owner's rule). `RTMPoseBackend` calls it before using CUDA. No
  GPU is not an error.
- `adaptive_batch(fn, items, batch, cpu_fn=None, state=None)` runs in batches;
  on CUDA / onnxruntime OOM it empties the cache, halves the batch and retries;
  at batch 1 it switches to `cpu_fn` or re-raises. `estimate_pose.py` uses it
  (outputs are unchanged). Pass a `state` dict to keep the reduced batch.
- `VramPeak()` context manager: peak GPU memory of this process (torch, else
  nvidia-smi per pid) for `*_meta.json`.

## Pascal (GTX 1060) caveats

- Consumer Pascal (6.1) has no fast FP16 path: fp16 runs but is not faster, so
  the presets never enable it unless the probe measures a gain.
- onnxruntime-gpu must be the CUDA 12 build (1.23.2 verified). 1.32+ targets
  CUDA 13, which dropped Pascal. torch must be imported first so its CUDA 12
  libraries are loaded (`estimate_pose._load_cuda_libs`).
- Recent TensorRT releases dropped Pascal: the TensorRT EP will not appear.

## On a newer GPU (Ampere, Ada)

- Use current onnxruntime-gpu (CUDA 13 build) and a current torch; drop the
  `POSE_PYTHONPATH` pin.
- fp16 (tensor cores) becomes worthwhile: the probe will report it and the
  presets turn it on. TensorRT EP becomes an option for pose and detection.
- Larger batches and the bigger model rows apply.

## Before buying anything

These numbers are not a hardware recommendation. Run the real workloads with
`tools/benchmark.py run --label <name> --match-id <id> -- python tools/<stage>.py ...`
(wall time, peak RSS, peak GPU memory) on the current and candidate card and
compare. Decide from stage times on our footage, not from specs.
