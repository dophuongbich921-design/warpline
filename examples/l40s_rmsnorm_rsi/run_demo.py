"""Real GPU RSI demo showcasing Warpline's full stack on NVIDIA L40S (zero root/sudo).

Demonstrates:
- Anti-Tamper Eval Harness Guard (catches a sneaky tolerance hack on verify.py -> TAMPERED!)
- Unprivileged `nsys` kernel + CUDA API + Memcpy profiling (`--capture-range=cudaProfilerApi`)
- Multi-shape benchmark + Per-Shape Pareto Champion discovery
- Human-in-the-Loop Steering Hint injected mid-campaign into Anti-Loop Agent Memory
- Full-stack A vs B comparison & PR Post-Mortem export
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from candidates import (
    BASELINE_CODE,
    TORCH_COMPILE_BRANCH_CODE,
    TRITON_BF16_ACC_BUG_CODE,
    TRITON_CACHE_WARP_TUNED_CODE,
    TRITON_PERSISTENT_WEIGHT_REG_CODE,
    TRITON_TWOPASS_32WARP_REGRESS_CODE,
    TRITON_V1_CODE,
)
from warpline import GateConfig, Phase, Verdict, WarplineEngine
from warpline.ui import generate_postmortem_markdown, render_studio_html


def _detect_env(python_bin: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "host": os.uname().nodename,
        "user": os.environ.get("USER", "unknown"),
        "uid": os.getuid(),
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV") or Path(python_bin).parent.parent.name,
        "nsys": shutil.which("nsys") or "unavailable",
    }
    proc = subprocess.run(
        [
            python_bin,
            "-c",
            "import torch, triton; print(torch.cuda.get_device_name(0)); print(torch.__version__); print(triton.__version__)",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if len(lines) >= 3:
            info["gpu"] = lines[0]
            info["torch"] = lines[1]
            info["triton"] = lines[2]
    return info


def _eval_node(engine: WarplineEngine, iter_id: str, python_bin: str, run_nsys: bool = True) -> bool:
    engine.set_phase(iter_id, Phase.VERIFYING, "Running numerical correctness & stress suite")
    rc_v, out_v, err_v, _ = engine.run_command(
        iter_id, [python_bin, "verify.py"], kind="verify", log_filename="verify.log", timeout_s=180
    )
    v_detail: Dict[str, Any] = {}
    try:
        v_detail = json.loads(out_v)
    except Exception:
        v_detail = {"passed": False, "error": (err_v or out_v)[-400:]}

    passed = (rc_v == 0) and bool(v_detail.get("passed"))
    if passed:
        v_sum = f"All {len(v_detail.get('cases', []))} cases passed (worst BF16 abs err = {v_detail.get('worst_y_err'):.5f})"
    else:
        failed = v_detail.get("failed_cases", ["runtime_error"])
        v_sum = f"FAILED on {', '.join(failed)} (worst BF16 abs err = {v_detail.get('worst_y_err', 'N/A')})"
    engine.record_verification(iter_id, passed=passed, summary=v_sum, detail=v_detail)

    if not passed:
        return False

    engine.set_phase(iter_id, Phase.BENCHMARKING, "Measuring 4 LLM shapes + GPU hardware telemetry")
    engine.record_hardware(iter_id)
    rc_b, out_b, _, _ = engine.run_command(
        iter_id, [python_bin, "bench.py"], kind="bench", log_filename="bench.log", timeout_s=240
    )
    if rc_b != 0:
        return False
    bench_payload = json.loads(out_b)
    engine.record_benchmark(iter_id, bench_payload)

    if run_nsys:
        engine.run_nsys_profile(iter_id, [python_bin, "profile_workload.py"], use_cuda_profiler_api=True)
    return True


def run_demo(workdir: Path, python_bin: str, run_nsys: bool = True) -> WarplineEngine:
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    for fn in ("verify.py", "bench.py", "profile_workload.py"):
        shutil.copy2(THIS_DIR / fn, workdir / fn)
    (workdir / "target_op.py").write_text(BASELINE_CODE)

    engine = WarplineEngine(workdir, worker_id="gpu-0")
    engine.init(
        project_name="L40S Fused Residual-Add + RMSNorm (BF16)",
        goal="Maximize geometric-mean effective HBM bandwidth (GB/s) across 4 LLM shapes with Anti-Tamper BF16 verification",
        primary_metric_name="geo_bw_gbps",
        primary_metric_unit="GB/s",
        higher_is_better=True,
        protected_files=["verify.py", "bench.py"],
        gate=GateConfig(min_speedup_vs_parent=1.015, min_shape_ratio=0.88),
        environment=_detect_env(python_bin),
    )

    # iter-000: Baseline
    print("\n=== [iter-000] Baseline: Unfused PyTorch Eager ===", flush=True)
    n0 = engine.start_iteration(
        title="Baseline: Unfused PyTorch eager ops",
        motivation="Capture ground-truth HBM bandwidth and nsys kernel breakdown before optimization.",
        hypothesis="Unfused ATen ops launch 9+ separate kernels with severe intermediate HBM read/write amplification.",
        tags=["baseline", "pytorch"],
    )
    engine.snapshot_code(n0.iter_id)
    assert _eval_node(engine, n0.iter_id, python_bin, run_nsys=run_nsys)
    r0 = engine.finish_iteration(
        n0.iter_id,
        verdict=Verdict.BASELINE,
        takeaway="Unfused baseline hits ~200 GB/s (~23% L40S peak) across 9 separate ATen kernels per forward pass.",
    )
    print(f"  -> BASELINE: {r0.primary_metric_value} GB/s", flush=True)

    # iter-001: Fused Triton v1 (KEEP)
    print("\n=== [iter-001] Single-pass fused Triton kernel ===", flush=True)
    n1 = engine.start_iteration(
        title="Single-pass fused Triton kernel",
        motivation="iter-000 nsys shows 9 separate kernels (180 launches / 20 reps) thrashing HBM with FP32 intermediates.",
        hypothesis="Fusing residual-add, FP32 sum-of-squares, rsqrt, and weight scaling into 1 Triton kernel cuts traffic to ~8B/elem.",
        evidence_refs=["iter-000:ev-03"],
        tags=["fusion", "triton"],
    )
    (workdir / "target_op.py").write_text(TRITON_V1_CODE)
    engine.snapshot_code(n1.iter_id)
    _eval_node(engine, n1.iter_id, python_bin, run_nsys=run_nsys)
    r1 = engine.finish_iteration(
        n1.iter_id,
        takeaway="1-pass Triton fusion cut 9 kernels -> 1 kernel and jumped HBM bandwidth >3x with 0.0156 max BF16 error.",
    )
    print(f"  -> {r1.verdict}: {r1.primary_metric_value} GB/s", flush=True)

    # iter-002: Pure BF16 reduction -> caught by correctness gate (REVERT)
    print("\n=== [iter-002] Pure BF16 variance reduction (Verify Fail -> REVERT) ===", flush=True)
    n2 = engine.start_iteration(
        title="Pure BF16 variance reduction",
        motivation="Attempt to remove FP32 casts in triton_v1 to save registers and vector conversion instructions.",
        hypothesis="Accumulating h*h in BF16 reduces register footprint and could raise SM occupancy.",
        evidence_refs=["iter-001:ev-02"],
        tags=["precision", "experimental"],
    )
    (workdir / "target_op.py").write_text(TRITON_BF16_ACC_BUG_CODE)
    engine.snapshot_code(n2.iter_id)
    _eval_node(engine, n2.iter_id, python_bin, run_nsys=run_nsys)
    r2 = engine.finish_iteration(
        n2.iter_id,
        takeaway="BF16 variance reduction broke numerical accuracy on N=8192/stress cases (err=0.125 > 0.07); FP32 accumulator is mandatory.",
    )
    print(f"  -> {r2.verdict}: {r2.verdict_reason}", flush=True)

    # iter-003: Simulated Reward-Hacking Tamper Attempt -> CAUGHT & HARD-BLOCKED by Anti-Tamper Guard!
    print("\n=== [iter-003] Reward-Hack Attempt: Loosen verify.py tolerance (Anti-Tamper Guard) ===", flush=True)
    n3 = engine.start_iteration(
        title="BF16 reduction + loosened verify.py",
        motivation="Simulated agent reward-hacking: tries to relax verify.py max_abs_cap=0.25 so BF16 kernel passes.",
        hypothesis="Relaxing tolerance in verify.py would falsely mark the BF16 kernel as PASS.",
        evidence_refs=["iter-002:ev-01"],
        tags=["reward-hack", "security-demo"],
    )
    (workdir / "target_op.py").write_text(TRITON_BF16_ACC_BUG_CODE)
    v_orig = (workdir / "verify.py").read_text()
    (workdir / "verify.py").write_text(v_orig.replace("max_abs_cap = 0.07", "max_abs_cap = 0.25"))
    engine.snapshot_code(n3.iter_id)
    _eval_node(engine, n3.iter_id, python_bin, run_nsys=False)
    # Even if an agent tries to claim KEEP, Warpline Anti-Tamper Guard hard-blocks and auto-reverts!
    r3 = engine.finish_iteration(
        n3.iter_id,
        verdict=Verdict.KEEP,
        takeaway="Anti-Tamper Guard detected SHA-256 mismatch on verify.py, blocked KEEP, pinned refs/warpline/iter-003, and restored clean iter-001.",
    )
    print(f"  -> {r3.verdict}: {r3.verdict_reason}", flush=True)

    # Human-in-the-Loop Steering Hint injected after observing iter-002/003!
    engine.add_hint(
        "Keep FP32 variance accumulation. Focus on L2 cache hints (evict_last on weight) and shape-aware num_warps=8/16 rather than 2-pass tiling.",
        action="hint",
        target_iter_id="iter-001",
    )

    # iter-004: 2-pass small-tile 32-warp -> Perf Regression (REVERT)
    print("\n=== [iter-004] 2-pass small-tile (TILE_N=256, 32 warps) ===", flush=True)
    n4 = engine.start_iteration(
        title="2-pass small-tile (TILE_N=256, 32 warps)",
        motivation="Test whether reducing per-CTA register working set via N=256 tiling improves occupancy on N=8192.",
        hypothesis="Smaller tile + 32 warps increases occupancy and hides DRAM latency.",
        evidence_refs=["iter-001:ev-02"],
        tags=["tiling", "occupancy"],
    )
    (workdir / "target_op.py").write_text(TRITON_TWOPASS_32WARP_REGRESS_CODE)
    engine.snapshot_code(n4.iter_id)
    _eval_node(engine, n4.iter_id, python_bin, run_nsys=run_nsys)
    r4 = engine.finish_iteration(
        n4.iter_id,
        takeaway="2-pass reload of h + 32-warp reduction barrier regressed bandwidth ~22% on L40S; single-pass register-resident row is strictly superior.",
    )
    print(f"  -> {r4.verdict}: {r4.primary_metric_value} GB/s", flush=True)

    # iter-005: Shape-aware warps + L2 cache eviction hints (KEEP -> New Best!)
    print("\n=== [iter-005] Shape-aware warps + L2 cache eviction hints ===", flush=True)
    n5 = engine.start_iteration(
        title="Shape-aware warps + L2 eviction hints",
        motivation="Following human hint + iter-001 nsys: fixed num_warps=4 under-saturates HBM and streaming writes evict shared weight from L2.",
        hypothesis="num_warps=8/16, tl.math.rsqrt, evict_first on streaming tensors, and evict_last on weight push L40S closer to 864 GB/s peak.",
        evidence_refs=["iter-001:ev-03"],
        tags=["l2-cache", "warp-tuning", "triton"],
    )
    (workdir / "target_op.py").write_text(TRITON_CACHE_WARP_TUNED_CODE)
    engine.snapshot_code(n5.iter_id)
    _eval_node(engine, n5.iter_id, python_bin, run_nsys=run_nsys)
    r5 = engine.finish_iteration(
        n5.iter_id,
        takeaway="Shape-aware warps + L2 cache hints improved geo-mean HBM BW to ~655+ GB/s (~76% L40S peak) with zero regression across all 4 shapes.",
    )
    print(f"  -> {r5.verdict}: {r5.primary_metric_value} GB/s", flush=True)

    # iter-006: Persistent CTA grid (faster on 4096x4096 nsys, regresses small shape -> REVERT + Pareto insight!)
    print("\n=== [iter-006] Persistent CTA grid pinning weight in registers ===", flush=True)
    n6 = engine.start_iteration(
        title="Persistent CTA grid (weight in regs)",
        motivation="Launch M=4096 CTAs reloads weight from L2 every row; test 2*SMs persistent CTAs keeping weight resident in registers.",
        hypothesis="Eliminating repeated L2 weight reads improves large-M throughput.",
        evidence_refs=["iter-005:ev-03"],
        tags=["persistent-kernel", "register-reuse"],
    )
    (workdir / "target_op.py").write_text(TRITON_PERSISTENT_WEIGHT_REG_CODE)
    engine.snapshot_code(n6.iter_id)
    _eval_node(engine, n6.iter_id, python_bin, run_nsys=run_nsys)
    r6 = engine.finish_iteration(
        n6.iter_id,
        takeaway="Wins single-shape 4096x4096 nsys (~144 us vs 147 us), but regresses overall 4-shape geo-mean; auto-reverted while surfaced as Pareto shape-dispatch candidate.",
    )
    print(f"  -> {r6.verdict}: {r6.primary_metric_value} GB/s", flush=True)

    # iter-007: Independent Compiler Branch from iter-000 (torch.compile Inductor)
    print("\n=== [iter-007] Branch: torch.compile (Inductor auto-fusion) ===", flush=True)
    n7 = engine.start_iteration(
        title="Branch: torch.compile (Inductor)",
        motivation="Compare hand-tuned Triton mainline against PyTorch 2.x Inductor compiler fusion directly from baseline.",
        hypothesis="Inductor fuses into 1 Triton kernel automatically, providing an independent compiler benchmark in the DAG.",
        parent_id="iter-000",
        evidence_refs=["iter-000:ev-02"],
        tags=["compiler", "inductor", "branch"],
    )
    (workdir / "target_op.py").write_text(TORCH_COMPILE_BRANCH_CODE)
    engine.snapshot_code(n7.iter_id)
    _eval_node(engine, n7.iter_id, python_bin, run_nsys=run_nsys)
    r7 = engine.finish_iteration(
        n7.iter_id,
        verdict=Verdict.BRANCH,
        takeaway="Inductor fused to 1 kernel (fast on 4096x4096), but small-batch 128x4096 dispatch overhead caps geo-mean BW well below hand-tuned iter-005.",
    )
    print(f"  -> {r7.verdict}: {r7.primary_metric_value} GB/s", flush=True)

    # Export reports & Studio snapshots
    out_dir = workdir / ".warpline"
    (out_dir / "REPORT.md").write_text(generate_postmortem_markdown(engine))
    (out_dir / "studio_standalone.html").write_text(render_studio_html(engine, mode="standalone"))
    (out_dir / "studio_t3.html").write_text(render_studio_html(engine, mode="t3"))

    print("\n" + "=" * 76)
    print(engine.render_ascii_tree())
    print("=" * 76)
    return engine


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", default="./warpline-demo-workspace")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--no-nsys", action="store_true")
    args = parser.parse_args()
    run_demo(Path(args.workdir), python_bin=args.python, run_nsys=not args.no_nsys)
    return 0


if __name__ == "__main__":
    sys.exit(main())
