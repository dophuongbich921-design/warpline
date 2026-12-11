"""Short cudaProfilerApi-gated GPU workload for clean unprivileged `nsys profile` capture."""

from __future__ import annotations

import torch
import target_op


def main() -> None:
    device = torch.device("cuda")
    m, n = 4096, 4096
    x = torch.randn(m, n, device=device, dtype=torch.bfloat16)
    r = torch.randn(m, n, device=device, dtype=torch.bfloat16)
    w = torch.randn(n, device=device, dtype=torch.bfloat16)

    # Warmup outside profiler window (excludes Triton/Inductor JIT & randn init)
    for _ in range(10):
        target_op.fused_add_rmsnorm(x, r, w, eps=1e-6)
    torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStart()
    torch.cuda.nvtx.range_push("rsi_eval_window")
    for _ in range(20):
        target_op.fused_add_rmsnorm(x, r, w, eps=1e-6)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
