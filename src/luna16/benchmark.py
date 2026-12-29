"""Hardware-documented efficiency benchmark for the 3 predeclared 3D models.

Measures (model-only, separate from patch I/O):
- Total and trainable parameter counts
- Batch-1 inference latency (median & p95 ms after warm-up + sync)
- Throughput (candidates/sec at documented batch size)
- Peak GPU memory allocated (when running on CUDA)
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .models import MODEL_REGISTRY, build_model, count_parameters


def _sync(device) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize()


def benchmark_model(
    name: str,
    device,
    batch_size: int,
    warmup: int,
    repeats: int,
    use_amp: bool,
) -> dict:
    import torch

    model = build_model(name).to(device)
    model.eval()
    params = count_parameters(model)
    amp_enabled = use_amp and device.type == "cuda"

    # Batch-1 latency
    x1 = torch.randn(1, 1, 64, 64, 64, device=device)
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=amp_enabled):
        for _ in range(warmup):
            _ = model(x1)
        _sync(device)
        times_ms = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = model(x1)
            _sync(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Throughput + peak GPU memory
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    xb = torch.randn(batch_size, 1, 64, 64, 64, device=device)
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=amp_enabled):
        for _ in range(max(2, warmup // 2)):
            _ = model(xb)
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = model(xb)
        _sync(device)
        total_s = time.perf_counter() - t0

    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if device.type == "cuda"
        else None
    )

    return {
        "model": name,
        "parameters": params,
        "input_shape": [1, 1, 64, 64, 64],
        "throughput_batch_size": batch_size,
        "precision": "amp_fp16" if amp_enabled else "fp32",
        "batch1_latency_ms_median": round(float(np.median(times_ms)), 3),
        "batch1_latency_ms_p95": round(float(np.percentile(times_ms, 95)), 3),
        "throughput_candidates_per_sec": round((batch_size * repeats) / total_s, 2),
        "peak_gpu_memory_mb": peak_mem_mb,
        "timing_boundary": "model_only_excludes_patch_io_and_resampling",
    }


def main(argv: list[str] | None = None) -> int:
    import torch

    parser = argparse.ArgumentParser(description="Benchmark the 3 predeclared 3D models.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor()

    results = [
        benchmark_model(name, device, args.batch_size, args.warmup, args.repeats, args.amp)
        for name in sorted(MODEL_REGISTRY)
    ]

    report = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "hardware_name": device_name,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "models": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
