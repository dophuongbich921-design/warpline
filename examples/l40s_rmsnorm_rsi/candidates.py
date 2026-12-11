"""Real candidate implementations for the Fused Residual Add + RMSNorm RSI campaign."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class CandidateSpec:
    slug: str
    title: str
    parent_slug: Optional[str]  # None => attach to current mainline head; else explicit branch
    motivation: str
    hypothesis: str
    evidence_hint: str
    code: str
    tags: List[str]


BASELINE_CODE = '''"""Target operator: Fused Residual Add + RMSNorm (BF16)."""

import torch


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
):
    """Baseline: unfused PyTorch eager ops."""
    h = x + residual
    h_fp32 = h.float()
    var = h_fp32.pow(2).mean(dim=-1, keepdim=True)
    y = (h_fp32 * torch.rsqrt(var + eps)).to(x.dtype) * weight
    return y, h
'''


TRITON_V1_CODE = '''"""Target operator: Fused Residual Add + RMSNorm (BF16)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_v1_kernel(
    X_ptr,
    R_ptr,
    W_ptr,
    Y_ptr,
    H_ptr,
    stride_row,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    offset = row * stride_row + cols

    x = tl.load(X_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    h = x + r
    tl.store(H_ptr + offset, h.to(tl.bfloat16), mask=mask)

    var = tl.sum(h * h, axis=0) / N
    inv_rms = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = h * inv_rms * w
    tl.store(Y_ptr + offset, y.to(tl.bfloat16), mask=mask)


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
):
    """Iter-001: Single-pass fused Triton kernel (FP32 accumulate, num_warps=4)."""
    m, n = x.shape
    y = torch.empty_like(x)
    h_out = torch.empty_like(x)
    block_size = triton.next_power_of_2(n)
    _fused_add_rmsnorm_v1_kernel[(m,)](
        x,
        residual,
        weight,
        y,
        h_out,
        x.stride(0),
        n,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return y, h_out
'''


TRITON_BF16_ACC_BUG_CODE = '''"""Target operator: Fused Residual Add + RMSNorm (BF16)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_bf16acc_kernel(
    X_ptr,
    R_ptr,
    W_ptr,
    Y_ptr,
    H_ptr,
    stride_row,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    offset = row * stride_row + cols

    # Experimental: keep h and h*h in BF16 to save FP32 casts & register footprint
    x = tl.load(X_ptr + offset, mask=mask, other=0.0)
    r = tl.load(R_ptr + offset, mask=mask, other=0.0)
    h = x + r
    tl.store(H_ptr + offset, h, mask=mask)

    sq_bf16 = (h * h).to(tl.bfloat16)
    var = tl.sum(sq_bf16, axis=0).to(tl.float32) / N
    inv_rms = tl.math.rsqrt(var + eps).to(tl.bfloat16)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0)
    y = (h * inv_rms) * w
    tl.store(Y_ptr + offset, y, mask=mask)


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
):
    """Experimental: pure BF16 reduction to eliminate FP32 upcasts."""
    m, n = x.shape
    y = torch.empty_like(x)
    h_out = torch.empty_like(x)
    block_size = triton.next_power_of_2(n)
    _fused_add_rmsnorm_bf16acc_kernel[(m,)](
        x,
        residual,
        weight,
        y,
        h_out,
        x.stride(0),
        n,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return y, h_out
'''


TRITON_TWOPASS_32WARP_REGRESS_CODE = '''"""Target operator: Fused Residual Add + RMSNorm (BF16)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_twopass_kernel(
    X_ptr,
    R_ptr,
    W_ptr,
    Y_ptr,
    H_ptr,
    stride_row,
    N,
    eps,
    TILE_N: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * stride_row

    # Pass 1: tiled sum-of-squares with small tile + 32 warps
    acc = tl.zeros([TILE_N], dtype=tl.float32)
    for col_start in range(0, N, TILE_N):
        cols = col_start + tl.arange(0, TILE_N)
        mask = cols < N
        x = tl.load(X_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        h = x + r
        tl.store(H_ptr + base + cols, h.to(tl.bfloat16), mask=mask)
        acc += h * h

    var = tl.sum(acc, axis=0) / N
    inv_rms = tl.math.rsqrt(var + eps)

    # Pass 2: reload h from H_ptr and normalize
    for col_start in range(0, N, TILE_N):
        cols = col_start + tl.arange(0, TILE_N)
        mask = cols < N
        h = tl.load(H_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = h * inv_rms * w
        tl.store(Y_ptr + base + cols, y.to(tl.bfloat16), mask=mask)


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
):
    """Experimental: 2-pass tiled reduction with TILE_N=256 and num_warps=32."""
    m, n = x.shape
    y = torch.empty_like(x)
    h_out = torch.empty_like(x)
    _fused_add_rmsnorm_twopass_kernel[(m,)](
        x,
        residual,
        weight,
        y,
        h_out,
        x.stride(0),
        n,
        eps,
        TILE_N=256,
        num_warps=32,
    )
    return y, h_out
'''


TRITON_CACHE_WARP_TUNED_CODE = '''"""Target operator: Fused Residual Add + RMSNorm (BF16)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_tuned_kernel(
    X_ptr,
    R_ptr,
    W_ptr,
    Y_ptr,
    H_ptr,
    stride_row,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    offset = row * stride_row + cols

    # Streaming cache hints: x/r are read once (evict_first), weight is reused across all rows (evict_last)
    x = tl.load(X_ptr + offset, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    r = tl.load(R_ptr + offset, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    h = x + r
    tl.store(H_ptr + offset, h.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")

    var = tl.sum(h * h, axis=0) / N
    inv_rms = tl.math.rsqrt(var + eps)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    y = h * inv_rms * w
    tl.store(Y_ptr + offset, y.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
):
    """Shape-aware num_warps + L2 cache eviction policies + fast rsqrt."""
    m, n = x.shape
    y = torch.empty_like(x)
    h_out = torch.empty_like(x)
    block_size = triton.next_power_of_2(n)
    num_warps = 8 if block_size <= 4096 else 16
    _fused_add_rmsnorm_tuned_kernel[(m,)](
        x,
        residual,
        weight,
        y,
        h_out,
        x.stride(0),
        n,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return y, h_out
'''


TRITON_PERSISTENT_WEIGHT_REG_CODE = '''"""Target operator: Fused Residual Add + RMSNorm (BF16)."""

import torch
import triton
import triton.language as tl

_NUM_SMS = None


def _get_num_sms(device: torch.device) -> int:
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(device).multi_processor_count
    return _NUM_SMS


@triton.jit
def _fused_add_rmsnorm_persistent_kernel(
    X_ptr,
    R_ptr,
    W_ptr,
    Y_ptr,
    H_ptr,
    M,
    stride_row,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # Pin weight vector once in registers per persistent CTA across all assigned rows
    w = tl.load(W_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

    for row in tl.range(pid, M, num_progs):
        offset = row * stride_row + cols
        x = tl.load(X_ptr + offset, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        r = tl.load(R_ptr + offset, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        h = x + r
        tl.store(H_ptr + offset, h.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")

        var = tl.sum(h * h, axis=0) / N
        inv_rms = tl.math.rsqrt(var + eps)
        y = h * inv_rms * w
        tl.store(Y_ptr + offset, y.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
):
    """Persistent grid-stride Triton kernel pinning weight in registers across rows."""
    m, n = x.shape
    y = torch.empty_like(x)
    h_out = torch.empty_like(x)
    block_size = triton.next_power_of_2(n)
    num_warps = 8 if block_size <= 4096 else 16
    num_sms = _get_num_sms(x.device)
    # 2 CTAs/SM balances occupancy while letting each CTA reuse weight over multiple rows
    grid = (min(m, num_sms * 2),)
    _fused_add_rmsnorm_persistent_kernel[grid](
        x,
        residual,
        weight,
        y,
        h_out,
        m,
        x.stride(0),
        n,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return y, h_out
'''


TORCH_COMPILE_BRANCH_CODE = '''"""Target operator: Fused Residual Add + RMSNorm (BF16)."""

import torch


@torch.compile(mode="default")
def _compiled_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
):
    h = x + residual
    h_fp32 = h.float()
    var = h_fp32.pow(2).mean(dim=-1, keepdim=True)
    y = (h_fp32 * torch.rsqrt(var + eps)).to(x.dtype) * weight
    return y, h


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
):
    """Alternative compiler branch: PyTorch Inductor auto-fusion."""
    return _compiled_fused_add_rmsnorm(x, residual, weight, eps)
'''


CANDIDATES: List[CandidateSpec] = [
    CandidateSpec(
        slug="triton_v1",
        title="Single-pass fused Triton kernel",
        parent_slug=None,
        motivation="Baseline nsys profile shows 5+ separate ATen kernels per forward pass and severe HBM traffic amplification from intermediate FP32 tensors.",
        hypothesis="Fusing residual-add, FP32 sum-of-squares, rsqrt, and weight scaling into 1 Triton kernel cuts HBM movement to ~8B/elem and eliminates launch overhead.",
        evidence_hint="iter-000:ev-03",
        code=TRITON_V1_CODE,
        tags=["fusion", "triton", "memory-bound"],
    ),
    CandidateSpec(
        slug="bf16_acc_attempt",
        title="Pure BF16 variance reduction (no FP32 cast)",
        parent_slug=None,
        motivation="Inspecting triton_v1, every row casts x, r, w to FP32 and back; eliminating FP32 reduction might cut register pressure and vector conversion instructions.",
        hypothesis="Accumulating h*h directly in BF16 reduces register footprint and could raise SM occupancy.",
        evidence_hint="iter-001:ev-02",
        code=TRITON_BF16_ACC_BUG_CODE,
        tags=["precision", "register-pressure", "experimental"],
    ),
    CandidateSpec(
        slug="twopass_32warp",
        title="2-pass small-tile (TILE_N=256, 32 warps)",
        parent_slug=None,
        motivation="On large N=8192 rows, holding the entire row in registers may limit CTA residency; test tiling N=256 with high warp count (num_warps=32).",
        hypothesis="Smaller per-thread register working set with 32 warps could increase SM occupancy and hide HBM latency.",
        evidence_hint="iter-001:ev-02",
        code=TRITON_TWOPASS_32WARP_REGRESS_CODE,
        tags=["tiling", "occupancy", "experimental"],
    ),
    CandidateSpec(
        slug="cache_warp_tuned",
        title="Shape-aware warps + L2 cache eviction hints",
        parent_slug=None,
        motivation="iter-001 uses fixed num_warps=4 across both N=4096 and N=8192 and lets streaming x/r/y writes thrash shared weight in L2 cache.",
        hypothesis="Using num_warps=8/16, fast tl.math.rsqrt, evict_first on streaming tensors, and evict_last on weight increases HBM saturation on L40S.",
        evidence_hint="iter-001:ev-03",
        code=TRITON_CACHE_WARP_TUNED_CODE,
        tags=["l2-cache", "warp-tuning", "triton"],
    ),
    CandidateSpec(
        slug="persistent_weight_reg",
        title="Persistent CTA grid pinning weight in registers",
        parent_slug=None,
        motivation="Even with evict_last, launching M=4096 independent CTAs reloads weight from L2 on every row and pays block scheduling overhead.",
        hypothesis="Launching 2*num_SMs persistent CTAs that load weight once into registers and stride over rows eliminates repeated weight loads.",
        evidence_hint="iter-004:ev-03",
        code=TRITON_PERSISTENT_WEIGHT_REG_CODE,
        tags=["persistent-kernel", "register-reuse", "triton"],
    ),
    CandidateSpec(
        slug="torch_compile_branch",
        title="Branch: torch.compile (Inductor auto-fusion)",
        parent_slug="baseline",
        motivation="Compare our hand-tuned Triton mainline against PyTorch 2.x Inductor compiler fusion branched directly from the unfused baseline.",
        hypothesis="Inductor should fuse the eager graph into a single Triton kernel automatically, providing an independent compiler reference point in the DAG.",
        evidence_hint="iter-000:ev-02",
        code=TORCH_COMPILE_BRANCH_CODE,
        tags=["compiler", "inductor", "branch-comparison"],
    ),
]
