"""Regression checks for GPU benchmark timing and adapter provenance."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.burn_spike import baseline


def test_torch_synchronizes_the_selected_device_at_batch_boundaries(monkeypatch):
    events = []
    device = SimpleNamespace(type="cuda", index=2)
    torch = SimpleNamespace(
        device=lambda name: {"cuda:2": device}[name],
        set_num_threads=lambda _: None,
        cuda=SimpleNamespace(synchronize=lambda target: events.append(("sync", target))),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(baseline, "make_arrays", lambda *args: ([], []))
    monkeypatch.setattr(baseline, "step_arrays", lambda *args: events.append("step"))
    monkeypatch.setattr(baseline.time, "perf_counter", lambda: events.append("clock") or 0.0)
    monkeypatch.setattr(baseline, "REPEAT", 2)

    baseline.run_torch((4, 3, 2), steps=3, warmup=2, threads=1, device_name="cuda:2")
    batch = [("sync", device), "clock", "step", "step", "step", ("sync", device), "clock"]
    assert events == ["step", "step", *batch, *batch]


def test_table_labels_each_wgpu_adapter_from_its_own_row(tmp_path, capsys):
    base = dict(impl="burn-wgpu", device="DefaultDevice", grid="4", ms_per_step=1, mcells_per_s=1)
    rows = [dict(base, adapter_type="Cpu"), dict(base, adapter_type="DiscreteGpu"), base]
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    baseline.merge_tables([path])
    table = capsys.readouterr().out
    for label in ["software CPU", "DiscreteGpu", "unknown adapter"]:
        assert f"| burn-wgpu ({label}) |" in table


@pytest.mark.skipif(os.name != "posix", reason="the benchmark driver runs under Bash")
@pytest.mark.parametrize("cuda", [False, True])
def test_run_all_routes_only_enabled_cuda_results(tmp_path, cuda):
    # Record the commands at the driver boundary so this test can run on CPU-only hosts.
    release = tmp_path / "release"
    release.mkdir()
    for tool in [tmp_path / "cargo", release / "burn-spike", tmp_path / "python"]:
        tool.write_text('#!/bin/sh\necho "${0##*/} $*" >> "$CALLS"\n')
        tool.chmod(0o755)
    out = tmp_path / "results"
    calls = tmp_path / "calls"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "PYTHON": str(tmp_path / "python"),
        "CARGO_TARGET_DIR": str(tmp_path),
        "VK_DRIVER_FILES": "/dev/null",
        "BURN_SPIKE_CUDA": str(int(cuda)),
        "CUDA_DEVICE": "2",
        "WGPU_DEVICE": "DiscreteGpu(1)",
        "OUT": str(out),
        "CALLS": str(calls),
    }
    subprocess.run([Path(baseline.__file__).with_name("run_all.sh")], env=env, check=True)
    lines = calls.read_text().splitlines()
    build = next(line.split() for line in lines if line.startswith("cargo build "))
    features = build[build.index("--features") + 1].split(",")
    assert "wgpu" in features
    assert ("cuda" in features) == cuda
    for mode in ["bench", "selftest"]:
        commands = [line for line in lines if line.startswith(f"burn-spike {mode} ")]
        assert any("--backend wgpu --device DiscreteGpu(1)" in line for line in commands)
        assert any("--backend cuda --device 2" in line for line in commands) == cuda
    if cuda:
        cuda_bench = next(line for line in lines if "bench " in line and "--backend cuda" in line)
        assert f"--json {out}/burn_cuda.jsonl" in cuda_bench
    bench = next(line for line in lines if f"--json {out}/baseline.jsonl" in line)
    assert ("--device cuda:2" in bench) == cuda
    table = next(line for line in lines if "baseline.py --table" in line)
    assert (f"{out}/burn_cuda.jsonl" in table.split()) == cuda
