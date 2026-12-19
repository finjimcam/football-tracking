"""Hardware probe, VRAM-tier presets, adaptive batching and VRAM monitoring
(issue #87, epic #73). See docs/hardware.md.

Everything degrades gracefully: no GPU, no torch, no nvidia-smi, no
onnxruntime all give a report with the fields None/False, never a crash.

Library use:
    import hardware
    info = hardware.probe(benchmark=False)
    preset = hardware.choose_preset(info["vram_free_mb"], info["fp16_faster"])
    hardware.ensure_free_vram(700)                # refuse to start GPU work
    results = hardware.adaptive_batch(fn, items, 16, cpu_fn=cpu_fn)
    with hardware.VramPeak() as peak: ...         # peak.peak_mb -> *_meta.json

CLI:
    python tools/hardware.py                  # short report + chosen preset
    python tools/hardware.py --no-benchmark   # skip the ~2 s FP16/FP32 matmul test
    python tools/hardware.py --json out.json
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

MIN_FREE_MB = 700  # owner's rule: stop GPU work with less than this free

# Tier -> per-stage settings. Tier is picked from FREE VRAM at run time (other
# services hold VRAM: Whisper ~1.9 GB, Kodi). `min_free_mb` is the lowest free
# VRAM that selects the tier, set a little under the nominal card size.
# Only the 6 GB row is measured (docs/pose_poc.md); the others are untested
# extrapolations until benchmarked with tools/benchmark.py run.
# detect.batch is advisory: detect_frames.py predicts one frame at a time today.
PRESETS = [
    {"name": "32gb+", "min_free_mb": 26000,
     "detect": {"weights": "yolo26l.pt", "imgsz": 1280, "batch": 8},
     "pose": {"backend": "rtmpose-m", "batch": 128},
     "reid": {"batch": 256}, "measured": False},
    {"name": "24gb", "min_free_mb": 19000,
     "detect": {"weights": "yolo26m.pt", "imgsz": 1280, "batch": 4},
     "pose": {"backend": "rtmpose-m", "batch": 64},
     "reid": {"batch": 128}, "measured": False},
    {"name": "16gb", "min_free_mb": 12000,
     "detect": {"weights": "yolo26s.pt", "imgsz": 1280, "batch": 2},
     "pose": {"backend": "rtmpose-m", "batch": 32},
     "reid": {"batch": 64}, "measured": False},
    {"name": "6gb", "min_free_mb": MIN_FREE_MB,
     "detect": {"weights": "yolo26n.pt", "imgsz": 1280, "batch": 1},
     "pose": {"backend": "rtmpose-s", "batch": 16},
     "reid": {"batch": 32}, "measured": True},
    {"name": "cpu", "min_free_mb": 0,
     "detect": {"weights": "yolo26n.pt", "imgsz": 960, "batch": 1},
     "pose": {"backend": "rtmpose-s", "batch": 8},
     "reid": {"batch": 16}, "measured": False},
]


class LowVramError(RuntimeError):
    pass


# ---------------------------------------------------------------- probe

def _run(cmd, timeout=10):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


def parse_nvidia_smi(text):
    """First GPU line of `nvidia-smi --query-gpu=name,memory.total,memory.free,
    driver_version,compute_cap --format=csv,noheader,nounits` -> dict or {}."""
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            d = {"name": parts[0], "total_mb": float(parts[1]), "free_mb": float(parts[2]),
                 "driver": parts[3]}
        except ValueError:
            continue
        if len(parts) > 4 and parts[4]:
            try:
                d["compute_capability"] = tuple(int(x) for x in parts[4].split("."))
            except ValueError:
                pass
        return d
    return {}


def nvidia_smi_info():
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
                "--format=csv,noheader,nounits"])
    if not out:  # older drivers have no compute_cap field
        out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
                    "--format=csv,noheader,nounits"])
    return parse_nvidia_smi(out)


def free_vram_mb():
    """Free VRAM in MB on GPU 0 (torch, else nvidia-smi), or None with no GPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.mem_get_info()[0] / 2**20
    except Exception:
        pass
    d = nvidia_smi_info()
    return d.get("free_mb")


def fp16_benchmark(torch, n=2048, seconds=0.5):
    """Measured matmul TFLOPS in fp32 and fp16 (about 2 x `seconds` of GPU)."""
    out = {}
    for name, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
        a = torch.randn(n, n, device="cuda", dtype=dt)
        b = torch.randn(n, n, device="cuda", dtype=dt)
        for _ in range(3):
            a @ b
        torch.cuda.synchronize()
        t0, iters = time.perf_counter(), 0
        while time.perf_counter() - t0 < seconds:
            for _ in range(5):
                a @ b
            iters += 5
            torch.cuda.synchronize()
        dt_s = time.perf_counter() - t0
        out[name] = round(2 * n ** 3 * iters / dt_s / 1e12, 2)
        del a, b
    torch.cuda.empty_cache()
    return out


def setup_pose_path():
    """Prepend POSE_PYTHONPATH (environment, else .env) to sys.path (same rule
    as estimate_pose.py) so onnxruntime can be probed outside the venv."""
    raw = os.environ.get("POSE_PYTHONPATH")
    if raw is None:
        try:
            from dotenv import dotenv_values
            raw = dotenv_values(Path(__file__).resolve().parent.parent / ".env").get("POSE_PYTHONPATH")
        except Exception:
            raw = None
    for p in reversed([q for q in (raw or "").split(":") if q]):
        if p not in sys.path:
            sys.path.insert(0, p)


def ort_info():
    setup_pose_path()
    try:
        import onnxruntime as ort
        prov = list(ort.get_available_providers())
        return {"version": ort.__version__, "providers": prov,
                "cuda": "CUDAExecutionProvider" in prov,
                "tensorrt": "TensorrtExecutionProvider" in prov}
    except Exception:
        return {"version": None, "providers": [], "cuda": False, "tensorrt": False}


def _ram_gb():
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:
        return None


def probe(benchmark=True):
    """Everything the presets and docs need, as a plain dict."""
    smi = nvidia_smi_info()
    info = {
        "gpu": smi.get("name"), "compute_capability": smi.get("compute_capability"),
        "vram_total_mb": smi.get("total_mb"), "vram_free_mb": smi.get("free_mb"),
        "driver": smi.get("driver"), "cuda_runtime": None,
        "torch": None, "torch_cuda": False, "fp16_supported": False,
        "fp32_tflops": None, "fp16_tflops": None, "fp16_faster": False,
        "onnxruntime": ort_info(),
        "cpu_cores": os.cpu_count(), "ram_gb": _ram_gb(),
        "python": platform.python_version(),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_runtime"] = torch.version.cuda
        if torch.cuda.is_available():
            info["torch_cuda"] = True
            info["gpu"] = torch.cuda.get_device_name(0)
            info["compute_capability"] = tuple(torch.cuda.get_device_capability(0))
            free, total = torch.cuda.mem_get_info()
            info["vram_free_mb"], info["vram_total_mb"] = free / 2**20, total / 2**20
            info["fp16_supported"] = info["compute_capability"] >= (5, 3)
            if benchmark and free / 2**20 >= MIN_FREE_MB:
                try:
                    b = fp16_benchmark(torch)
                    info["fp32_tflops"], info["fp16_tflops"] = b["fp32"], b["fp16"]
                    info["fp16_faster"] = b["fp16"] >= 1.3 * b["fp32"]
                except Exception as e:  # OOM, driver trouble: report, don't die
                    info["benchmark_error"] = str(e)[:200]
            elif benchmark:
                info["benchmark_error"] = f"skipped: under {MIN_FREE_MB} MB free"
    except Exception:
        pass
    for k in ("vram_total_mb", "vram_free_mb"):
        if info[k] is not None:
            info[k] = round(info[k])
    return info


# ---------------------------------------------------------------- presets

def choose_preset(free_mb, fp16_faster=False):
    """Preset for the FREE VRAM right now (None = no GPU -> cpu). fp16 is only
    switched on when the probe measured it faster (never on Pascal)."""
    if free_mb is None:
        tier = PRESETS[-1]
    else:
        tier = next((p for p in PRESETS if free_mb >= p["min_free_mb"] and p["name"] != "cpu"),
                    PRESETS[-1])
    out = json.loads(json.dumps(tier))  # deep copy
    out["fp16"] = bool(fp16_faster) and tier["name"] != "cpu"
    out["free_mb"] = free_mb
    return out


# ---------------------------------------------------------------- guards

def ensure_free_vram(min_mb=MIN_FREE_MB, free_mb=None):
    """Raise LowVramError when a GPU is present with less than min_mb free.
    No GPU at all is not an error (the CPU path runs). Returns free MB."""
    free = free_vram_mb() if free_mb is None else free_mb
    if free is not None and free < min_mb:
        raise LowVramError(f"only {free:.0f} MB VRAM free (< {min_mb} MB): another service "
                           "(Whisper, Kodi) holds the GPU. Refusing to start GPU work.")
    return free


def is_oom(exc):
    """CUDA / onnxruntime out-of-memory errors, without importing either."""
    name = type(exc).__name__
    msg = str(exc).lower()
    return (name == "OutOfMemoryError" or "out of memory" in msg
            or "failed to allocate" in msg or "cudaerrormemoryallocation" in msg
            or "bfc_arena" in msg)


def _empty_cache():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def adaptive_batch(fn, items, batch, cpu_fn=None, state=None, log=None):
    """Run fn(chunk) -> list of one result per item over `items` in chunks of
    `batch`. On an out-of-memory error: empty the CUDA cache, halve the batch
    and retry the same chunk; at batch 1 switch to cpu_fn (or re-raise).
    `state` (dict) keeps the reduced batch / cpu switch across calls
    (state["batch"], state["cpu"]). Returns the flat list of results."""
    state = state if state is not None else {}
    state.setdefault("batch", max(1, int(batch)))
    state.setdefault("cpu", False)
    items = list(items)
    results, i = [], 0
    while i < len(items):
        use_cpu = state["cpu"] and cpu_fn is not None
        step = state["batch"]
        chunk = items[i:i + step]
        try:
            res = (cpu_fn if use_cpu else fn)(chunk)
        except Exception as e:
            if use_cpu or not is_oom(e):
                raise
            _empty_cache()
            if state["batch"] > 1:
                state["batch"] //= 2
                (log or print)(f"OOM: batch -> {state['batch']}")
            elif cpu_fn is not None:
                state["cpu"] = True
                (log or print)("OOM at batch 1: falling back to CPU")
            else:
                raise
            continue
        results.extend(res)
        i += len(chunk)
    return results


# ---------------------------------------------------------------- VRAM monitor

def nvidia_smi_pid_mb(pid=None):
    """VRAM used by `pid` (default this process) per nvidia-smi, or None."""
    pid = os.getpid() if pid is None else pid
    for line in _run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                      "--format=csv,noheader,nounits"], 5).splitlines():
        try:
            p, used = (x.strip() for x in line.split(","))
            if int(p) == pid:
                return float(used)
        except ValueError:
            continue
    return None


class VramPeak:
    """Context manager recording this process's peak GPU memory in MB.
    torch's allocator when torch has CUDA (allocated tensors only, excludes the
    context); else nvidia-smi per-pid, sampled on sample() and at exit.
        with VramPeak() as vp:
            ...; vp.sample()   # call after each batch for the nvidia-smi route
        meta["peak_gpu_mb"] = vp.peak_mb"""

    def __init__(self):
        self.peak_mb = None
        self.source = None
        self._torch = None

    def __enter__(self):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                self._torch = torch
        except Exception:
            pass
        return self

    def sample(self):
        mb = nvidia_smi_pid_mb()
        if mb is not None:
            self.peak_mb = max(self.peak_mb or 0.0, mb)
            self.source = self.source or "nvidia-smi"

    def __exit__(self, *exc):
        if self._torch is not None:
            mb = self._torch.cuda.max_memory_allocated() / 2**20
            if mb > 0:
                self.peak_mb, self.source = max(self.peak_mb or 0.0, round(mb, 1)), "torch"
        if self.peak_mb is None:
            self.sample()
        return False


# ---------------------------------------------------------------- CLI

def format_report(info, preset):
    cc = info["compute_capability"]
    o = info["onnxruntime"]
    lines = [
        f"GPU            {info['gpu'] or 'none'}"
        + (f"  (compute {cc[0]}.{cc[1]})" if cc else ""),
        f"VRAM           {info['vram_free_mb']} MB free / {info['vram_total_mb']} MB total",
        f"Driver / CUDA  {info['driver']} / torch CUDA {info['cuda_runtime']}",
        f"torch          {info['torch']}  (cuda usable: {info['torch_cuda']})",
        f"FP16           supported={info['fp16_supported']}  fp32={info['fp32_tflops']} TFLOPS  "
        f"fp16={info['fp16_tflops']} TFLOPS  faster={info['fp16_faster']}"
        + (f"  [{info['benchmark_error']}]" if info.get("benchmark_error") else ""),
        f"onnxruntime    {o['version']}  providers={o['providers']}",
        f"CPU / RAM      {info['cpu_cores']} cores / {info['ram_gb']} GB",
        f"Preset         {preset['name']}  (free {preset['free_mb']} MB, fp16={preset['fp16']}, "
        f"measured={preset['measured']})",
        f"  detect       {preset['detect']}",
        f"  pose         {preset['pose']}",
        f"  re-ID        {preset['reid']}",
    ]
    if info["vram_free_mb"] is not None and info["vram_free_mb"] < MIN_FREE_MB:
        lines.append(f"WARNING: under {MIN_FREE_MB} MB free: GPU jobs will refuse to start.")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-benchmark", action="store_true", help="skip the FP16/FP32 matmul test")
    ap.add_argument("--json", default=None, help="write the probe + preset as JSON here")
    args = ap.parse_args(argv)
    info = probe(benchmark=not args.no_benchmark)
    preset = choose_preset(info["vram_free_mb"], info["fp16_faster"])
    print(format_report(info, preset))
    if args.json:
        Path(args.json).write_text(json.dumps({"probe": info, "preset": preset}, indent=2))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
