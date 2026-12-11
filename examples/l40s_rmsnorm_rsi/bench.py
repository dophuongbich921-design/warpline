"""Multi-shape CUDA-event benchmark for fused_add_rmsnorm (BF16)."""

from __future__ import annotations

import json
import math
import statistics
import sys
import torch

import target_op


SHAPES = [
    (128, 4096),
    (1024, 4096),
    (4096, 4096),
    (1024, 8192),
]


def bench_shape(m: int, n: int, warmup: int = 30, iters: int = 120) -> dict:
    device = torch.device("cuda")
    x = torch.randn(m, n, device=device, dtype=torch.bfloat16)
    r = torch.randn(m, n, device=device, dtype=torch.bfloat16)
    w = torch.randn(n, device=device, dtype=torch.bfloat16)

    for _ in range(warmup):
        target_op.fused_add_rmsnorm(x, r, w, eps=1e-6)
    torch.cuda.synchronize()

    # Use L2 flush buffer between timed reps? Keep steady-state GPU timing with per-rep CUDA events
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        starts[i].record()
        target_op.fused_add_rmsnorm(x, r, w, eps=1e-6)
        ends[i].record()
    torch.cuda.synchronize()

    times_us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
    med_us = statistics.median(times_us)
    p10_us = times_us[int(0.10 * len(times_us))]
    p90_us = times_us[int(0.90 * len(times_us))]

    # Algorithmic minimum HBM bytes: read x, read r, read w, write y, write h_out (BF16 = 2B)
    alg_bytes = (4 * m * n + n) * 2
    eff_bw_gbps = (alg_bytes / (med_us * 1e-6)) / 1e9

    return {
        "shape": f"{m}x{n}",
        "m": m,
        "n": n,
        "median_us": round(med_us, 3),
        "p10_us": round(p10_us, 3),
        "p90_us": round(p90_us, 3),
        "alg_bytes": alg_bytes,
        "eff_bw_gbps": round(eff_bw_gbps, 2),
    }


def main() -> int:
    rows = [bench_shape(m, n) for (m, n) in SHAPES]
    geo_bw = math.exp(sum(math.log(max(r["eff_bw_gbps"], 1e-6)) for r in rows) / len(rows))
    mean_us = sum(r["median_us"] for r in rows) / len(rows)

    payload = {
        "device": torch.cuda.get_device_name(0),
        "geo_bw_gbps": round(geo_bw, 2),
        "mean_latency_us": round(mean_us, 2),
        "shapes": rows,
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
