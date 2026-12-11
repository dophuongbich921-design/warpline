"""Tests for Warpline core: Event-Log, SQLite WAL/FTS5, Worktree, Anti-Tamper Guard & Gate."""

from __future__ import annotations

import subprocess
from pathlib import Path

from warpline import GateConfig, Phase, Verdict, WarplineEngine


def test_event_log_sqlite_fts_tamper_guard_and_worktree(tmp_path: Path):
    repo = tmp_path / "gpu_repo"
    repo.mkdir()
    (repo / "op.py").write_text("X = 1\n")
    (repo / "verify.py").write_text("assert True\n")
    (repo / "bench.py").write_text("print('{}')\n")

    engine = WarplineEngine(repo)
    cfg = engine.init(
        project_name="Test Kernel",
        goal="Maximize GB/s",
        protected_files=["verify.py", "bench.py"],
        gate=GateConfig(min_speedup_vs_parent=1.02, min_shape_ratio=0.90),
    )
    assert "verify.py" in cfg.protected_files

    # iter-000 baseline
    n0 = engine.start_iteration("Baseline", "Measure base", "Base=200")
    engine.snapshot_code(n0.iter_id)
    engine.record_verification(n0.iter_id, True, "all passed")
    engine.record_benchmark(
        n0.iter_id,
        {
            "geo_bw_gbps": 200.0,
            "shapes": [
                {"shape": "128x4096", "median_us": 20.0, "eff_bw_gbps": 180.0},
                {"shape": "4096x4096", "median_us": 500.0, "eff_bw_gbps": 220.0},
            ],
        },
    )
    engine.finish_iteration(n0.iter_id, Verdict.BASELINE, "baseline established", "unfused baseline")

    # iter-001 keep
    n1 = engine.start_iteration("Fused Triton", "Reduce launches", "1 kernel instead of 9")
    (repo / "op.py").write_text("X = 2  # fused triton\n")
    engine.snapshot_code(n1.iter_id)
    engine.record_verification(n1.iter_id, True, "passed")
    engine.record_benchmark(
        n1.iter_id,
        {
            "geo_bw_gbps": 600.0,
            "shapes": [
                {"shape": "128x4096", "median_us": 7.0, "eff_bw_gbps": 550.0},
                {"shape": "4096x4096", "median_us": 160.0, "eff_bw_gbps": 650.0},
            ],
        },
    )
    f1 = engine.finish_iteration(n1.iter_id, takeaway="Fusion gave 3x speedup")
    assert f1.verdict == Verdict.KEEP.value
    assert engine.store.get_state()["best_id"] == "iter-001"

    # iter-002 reward-hacking tamper attempt -> MUST be hard-blocked even if caller asks for KEEP
    n2 = engine.start_iteration("Sneaky Tolerance Hack", "Try BF16 acc", "Loosen verify.py")
    (repo / "op.py").write_text("X = 999  # buggy\n")
    (repo / "verify.py").write_text("assert True  # HACKED TOLERANCE\n")
    engine.snapshot_code(n2.iter_id)
    engine.record_verification(n2.iter_id, True, "hacked pass")
    engine.record_benchmark(n2.iter_id, {"geo_bw_gbps": 700.0})
    f2 = engine.finish_iteration(n2.iter_id, verdict=Verdict.KEEP, takeaway="tried to cheat")
    assert f2.tampered is True
    assert f2.verdict == Verdict.TAMPERED.value
    assert f2.reverted_to == "iter-001"
    # Workspace automatically restored to clean iter-001
    assert (repo / "verify.py").read_text() == "assert True\n"
    assert (repo / "op.py").read_text() == "X = 2  # fused triton\n"

    # Failed tampered commit is still preserved in refs/warpline/iter-002 for audit
    out = subprocess.run(
        ["git", "show", "refs/warpline/iter-002:verify.py"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "HACKED TOLERANCE" in out.stdout

    # Multi-worker Git Worktree exploration (seam for multi-GPU parallel search)
    n3 = engine.start_iteration(
        "Parallel GPU1 Branch",
        "Test persistent CTA on GPU 1",
        "Weight pinned in registers",
        parent_id="iter-001",
        worker_id="gpu-1",
        use_worktree=True,
    )
    assert n3.worktree_path is not None
    wt = Path(n3.worktree_path)
    assert wt.exists() and wt != repo
    (wt / "op.py").write_text("X = 3  # persistent\n")
    engine.snapshot_code(n3.iter_id)
    engine.record_verification(n3.iter_id, True, "passed")
    engine.record_benchmark(
        n3.iter_id,
        {
            "geo_bw_gbps": 590.0,
            "shapes": [
                {"shape": "128x4096", "median_us": 8.0, "eff_bw_gbps": 500.0},
                {"shape": "4096x4096", "median_us": 145.0, "eff_bw_gbps": 700.0},
            ],
        },
    )
    f3 = engine.finish_iteration(n3.iter_id, takeaway="Wins 4096x4096 (700 GB/s) but regresses 128x4096")
    assert f3.verdict == Verdict.REVERT.value
    # Main checkout was never touched by worktree worker
    assert (repo / "op.py").read_text() == "X = 2  # fused triton\n"
    # Event shards exist per worker
    assert (repo / ".warpline" / "events" / "main.jsonl").exists()
    assert (repo / ".warpline" / "events" / "gpu-1.jsonl").exists()

    # FTS5 full-text search
    hits = engine.store.search_iterations("persistent")
    assert "iter-003" in hits

    # Human steering hint + Anti-Loop Memory + Pareto Dispatch Insight
    engine.add_hint("Combine iter-001 for M<=512 and iter-003 for M>=4096", action="fork_directive")
    mem = engine.get_agent_memory()
    assert "Combine iter-001" in mem["markdown"]
    assert "iter-002" in mem["tombstone_ids"]
    assert mem["champions"]["dispatch_hint"] is not None

    # Full-stack A vs B comparison across two different refs
    cmp = engine.compare_iterations("iter-001", "iter-003")
    assert len(cmp["shape_diffs"]) == 2
    assert "X = 3  # persistent" in cmp["diff_text"]
