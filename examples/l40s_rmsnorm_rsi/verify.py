"""Strict correctness verification gate for fused_add_rmsnorm."""

from __future__ import annotations

import json
import sys
import torch

import target_op


def reference_fused_add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
):
    h_f32 = x.float() + residual.float()
    h_out = h_f32.to(x.dtype)
    var = h_f32.pow(2).mean(dim=-1, keepdim=True)
    y = (h_f32 * torch.rsqrt(var + eps) * weight.float()).to(x.dtype)
    return y, h_out


def main() -> int:
    torch.manual_seed(42)
    device = torch.device("cuda")
    eps = 1e-6

    test_cases = [
        ("decode_4k", (128, 4096), 1.0),
        ("prefill_4k", (1024, 4096), 1.0),
        ("large_8k", (256, 8192), 1.0),
        ("non_pow2_3072", (192, 3072), 1.0),
        ("high_scale_stress_8k", (128, 8192), 12.0),
    ]

    results = []
    all_ok = True
    # BF16 has ~7-bit mantissa (~0.78% relative eps); baseline & valid fused kernels stay <= 0.0625 max abs err
    y_atol = 2.0e-2
    y_rtol = 1.8e-2
    max_abs_cap = 0.07
    h_atol = 1e-2

    for name, (m, n), scale in test_cases:
        x = (torch.randn(m, n, device=device, dtype=torch.bfloat16) * scale).contiguous()
        r = (torch.randn(m, n, device=device, dtype=torch.bfloat16) * scale).contiguous()
        w = (torch.randn(n, device=device, dtype=torch.bfloat16) * 0.5 + 1.0).contiguous()

        ref_y, ref_h = reference_fused_add_rmsnorm(x, r, w, eps=eps)
        got_y, got_h = target_op.fused_add_rmsnorm(x, r, w, eps=eps)
        torch.cuda.synchronize()

        has_nan = bool(torch.isnan(got_y).any().item() or torch.isinf(got_y).any().item())
        y_diff = (got_y.float() - ref_y.float()).abs()
        h_diff = (got_h.float() - ref_h.float()).abs()
        max_y_err = float(y_diff.max().item())
        mean_y_err = float(y_diff.mean().item())
        max_h_err = float(h_diff.max().item())
        y_ok = (
            (not has_nan)
            and (max_y_err <= max_abs_cap)
            and bool(torch.allclose(got_y.float(), ref_y.float(), atol=y_atol, rtol=y_rtol))
        )
        h_ok = (not has_nan) and bool(max_h_err <= h_atol * max(1.0, scale))
        ok = y_ok and h_ok
        if not ok:
            all_ok = False
        results.append(
            {
                "case": name,
                "shape": f"{m}x{n}",
                "scale": scale,
                "passed": ok,
                "has_nan": has_nan,
                "max_y_err": round(max_y_err, 6),
                "mean_y_err": round(mean_y_err, 6),
                "max_h_err": round(max_h_err, 6),
            }
        )

    payload = {
        "passed": all_ok,
        "cases": results,
        "worst_y_err": max(c["max_y_err"] for c in results),
        "failed_cases": [c["case"] for c in results if not c["passed"]],
    }
    print(json.dumps(payload, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
