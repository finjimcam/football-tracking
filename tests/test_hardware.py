"""Hardware probe parsing, presets, adaptive batching, VRAM guard (#87).
No GPU and no torch needed."""
import pytest

import hardware


class FakeOOM(RuntimeError):
    pass


FakeOOM.__name__ = "OutOfMemoryError"


def test_parse_nvidia_smi():
    d = hardware.parse_nvidia_smi("NVIDIA GeForce GTX 1060 6GB, 6144, 3992, 580.95.05, 6.1\n")
    assert d["name"].endswith("1060 6GB") and d["total_mb"] == 6144 and d["free_mb"] == 3992
    assert d["compute_capability"] == (6, 1) and d["driver"] == "580.95.05"
    assert hardware.parse_nvidia_smi("") == {}
    assert hardware.parse_nvidia_smi("garbage") == {}


@pytest.mark.parametrize("free,name", [
    (None, "cpu"), (300, "cpu"), (700, "6gb"), (3500, "6gb"), (12500, "16gb"),
    (20000, "24gb"), (30000, "32gb+")])
def test_choose_preset_by_free_vram(free, name):
    assert hardware.choose_preset(free)["name"] == name


def test_fp16_only_when_measured_faster():
    assert hardware.choose_preset(30000, True)["fp16"] is True
    assert hardware.choose_preset(30000, False)["fp16"] is False
    assert hardware.choose_preset(None, True)["fp16"] is False


def test_preset_is_a_copy():
    p = hardware.choose_preset(3500)
    p["pose"]["batch"] = 1
    assert hardware.choose_preset(3500)["pose"]["batch"] == 16


def test_probe_degrades_without_gpu(monkeypatch):
    monkeypatch.setattr(hardware, "nvidia_smi_info", lambda: {})
    info = hardware.probe(benchmark=False)
    assert info["gpu"] is None or info["torch_cuda"]
    assert "onnxruntime" in info and info["cpu_cores"]


def test_adaptive_batch_halves_on_oom():
    calls = []

    def fn(chunk):
        calls.append(len(chunk))
        if len(chunk) > 3:
            raise FakeOOM("CUDA out of memory")
        return [x * 2 for x in chunk]

    state = {}
    out = hardware.adaptive_batch(fn, range(10), 8, state=state, log=lambda m: None)
    assert out == [x * 2 for x in range(10)]
    assert calls[:2] == [8, 4] and state["batch"] == 2


def test_adaptive_batch_cpu_fallback_and_raise():
    def gpu(chunk):
        raise RuntimeError("onnxruntime: Failed to allocate memory")

    def cpu(chunk):
        return [-x for x in chunk]

    state = {}
    out = hardware.adaptive_batch(gpu, [1, 2, 3], 2, cpu_fn=cpu, state=state, log=lambda m: None)
    assert out == [-1, -2, -3] and state["cpu"] is True
    with pytest.raises(RuntimeError):
        hardware.adaptive_batch(gpu, [1, 2, 3], 2, log=lambda m: None)


def test_adaptive_batch_other_errors_propagate():
    def fn(chunk):
        raise ValueError("bug")
    with pytest.raises(ValueError):
        hardware.adaptive_batch(fn, [1], 4, cpu_fn=lambda c: c)


def test_ensure_free_vram():
    with pytest.raises(hardware.LowVramError):
        hardware.ensure_free_vram(700, free_mb=300)
    assert hardware.ensure_free_vram(700, free_mb=2000) == 2000


def test_ensure_free_vram_no_gpu_is_ok(monkeypatch):
    monkeypatch.setattr(hardware, "free_vram_mb", lambda: None)
    assert hardware.ensure_free_vram(700) is None


def test_vrampeak_without_gpu(monkeypatch):
    monkeypatch.setattr(hardware, "nvidia_smi_pid_mb", lambda pid=None: None)
    with hardware.VramPeak() as vp:
        vp.sample()
    assert vp.peak_mb is None or vp.source == "torch"
