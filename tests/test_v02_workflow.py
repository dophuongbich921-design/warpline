"""Comprehensive v0.2 tests: git hygiene, infra retries, CLI run/retry/abort/reset, multi-GPU nsys & artifact API."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from warpline import GateConfig, Verdict, WarplineEngine
from warpline.adapters import parse_nsys_kern_sum, parse_nsys_sqlite, summarize_nsys
from warpline.cli import _build_remote_ssh_ui_cmd, main as cli_main
from warpline.core.engine import classify_infra_error, extract_root_cause_excerpt
from warpline.core.gate import analyze_shape_champions
from warpline.ui import create_studio_handler
from warpline.ui.server import ThreadedHTTPServer


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "tester"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "tester@local"], cwd=str(repo), check=True, capture_output=True)


def test_git_info_exclude_leaves_gitignore_untouched(tmp_path: Path):
    repo = tmp_path / "clean_repo"
    _init_git_repo(repo)
    (repo / ".gitignore").write_text("*.o\ndist/\n")
    (repo / "op.py").write_text("VAL = 1\n")
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=str(repo), check=True, capture_output=True)

    eng = WarplineEngine(repo)
    eng.init(project_name="Clean Repo", goal="Keep gitignore clean")

    # Tracked .gitignore MUST NOT be modified!
    assert (repo / ".gitignore").read_text() == "*.o\ndist/\n"
    assert ".warpline/" in (repo / ".git" / "info" / "exclude").read_text()
    assert eng.git.dirty_files() == []


def test_dirty_tree_protection_on_branch_switch(tmp_path: Path):
    repo = tmp_path / "dirty_repo"
    _init_git_repo(repo)
    (repo / "op.py").write_text("VAL = 1\n")
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)

    eng = WarplineEngine(repo)
    eng.init(project_name="Dirty Guard", goal="Never silently wipe edits")

    n0 = eng.start_iteration("Base", "m", "h")
    eng.snapshot_code(n0.iter_id)
    eng.record_verification(n0.iter_id, True, "ok")
    eng.record_benchmark(n0.iter_id, {"geo_bw_gbps": 10.0})
    eng.finish_iteration(n0.iter_id, Verdict.BASELINE, "base", "base")

    n1 = eng.start_iteration("Opt1", "m", "h")
    (repo / "op.py").write_text("VAL = 2\n")
    eng.snapshot_code(n1.iter_id)
    eng.record_verification(n1.iter_id, True, "ok")
    eng.record_benchmark(n1.iter_id, {"geo_bw_gbps": 12.0})
    eng.finish_iteration(n1.iter_id, Verdict.KEEP, "keep", "keep")

    # User edits op.py uncommitted, then branches from iter-000 with checkout_parent=True
    (repo / "op.py").write_text("VAL = 999  # precious unsaved work\n")
    with pytest.raises(RuntimeError, match="Refusing to reset dirty working tree"):
        eng.start_iteration("Branch", "m", "h", parent_id="iter-000", checkout_parent=True)
    assert "precious unsaved work" in (repo / "op.py").read_text()


def test_torchrun_root_cause_extraction_and_infra_classifier():
    fake_stderr = (
        "W1211 setting OMP_NUM_THREADS=1\n"
        "[rank3]: Traceback (most recent call last):\n"
        "[rank3]:   File \"/repo/eval_verify.py\", line 33, in main\n"
        "[rank3]:     dist.all_gather_object(gathered, local)\n"
        "[rank3]: torch.distributed.DistBackendError: NCCL error, NCCL version 2.32.3\n"
        "[rank3]: ncclRemoteError: A call failed possibly due to a network error\n"
        "[rank3]: Last error:\n"
        "[rank3]: ncclOsSocketProgressOpt: Call to send to 127.0.0.1<49435> failed : Connection reset by peer\n"
        + ("W1211 Sending process 1234 closing signal SIGTERM\n" * 40)
        + ("  traceback : To enable traceback see: https://pytorch.org/docs/stable/elastic/errors.html\n" * 20)
    )
    excerpt = extract_root_cause_excerpt("", fake_stderr)
    assert "ncclOsSocketProgressOpt" in excerpt
    assert "To enable traceback see" not in excerpt

    is_flake, reason = classify_infra_error(1, "", fake_stderr)
    assert is_flake is True
    assert "NCCL" in reason

    code_err = "Traceback (most recent call last):\n  File 'a.py', line 1\nTypeError: missing 1 arg\n"
    is_flake2, _ = classify_infra_error(1, "", code_err)
    assert is_flake2 is False


def test_full_cli_run_retries_infra_preservation_result_file_and_ptxas(tmp_path: Path):
    repo = tmp_path / "cli_v02_repo"
    _init_git_repo(repo)
    py = sys.executable

    flake_once = tmp_path / "flake_once"
    always_flake = tmp_path / "always_flake"
    (repo / "kernel.py").write_text("SCALE = 1.0\n")
    (repo / "build.py").write_text(
        "print(\"ptxas info    : Compiling entry function 'rs_kernel' for 'sm_89'\")\n"
        "print(\"ptxas info    : Used 48 registers, 2048 bytes smem, 0 bytes spill stores, 0 bytes spill loads\")\n"
    )
    # Verify script writes to WARPLINE_RESULT_FILE AND prints noisy stdout; also simulates transient NCCL flake
    (repo / "verify.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"flag = Path({str(flake_once)!r})\n"
        "if flag.exists():\n"
        "    flag.unlink()\n"
        "    print('[rank0]: ncclRemoteError: ncclOsSocketProgressOpt Connection reset by peer', file=sys.stderr)\n"
        "    raise SystemExit(1)\n"
        f"if Path({str(always_flake)!r}).exists():\n"
        "    print('[rank0]: ncclRemoteError: ncclProxyClientGetFd failed', file=sys.stderr)\n"
        "    raise SystemExit(1)\n"
        "print('[DeepJIT] noisy stdout banner before json!')\n"
        "Path(os.environ['WARPLINE_RESULT_FILE']).write_text(json.dumps({'passed': True, 'checked_cases': 14}))\n"
    )
    (repo / "bench.py").write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "import kernel\n"
        "bw = round(12.24 * kernel.SCALE, 4)\n"
        "print('[NCCL] noisy warmup output on stdout')\n"
        "payload = {'geo_bw_gbps': bw, 'shapes': [{'shape': '1MiB', 'median_us': round(70.0 / kernel.SCALE, 2), 'eff_bw_gbps': bw}]}\n"
        "Path(os.environ['WARPLINE_RESULT_FILE']).write_text(json.dumps(payload))\n"
    )
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=str(repo), check=True, capture_output=True)

    # 1. Init with stored default commands + env + retries
    rc = cli_main(
        [
            "--repo", str(repo),
            "init",
            "--name", "PCIE-RS-V02",
            "--goal", "Optimize TP8 ReduceScatter",
            "--protect", "verify.py",
            "--protect", "bench.py",
            "--env", "PYTHONPATH=$PWD",
            "--build-cmd", f"{py} build.py",
            "--verify-cmd", f"{py} verify.py",
            "--bench-cmd", f"{py} bench.py",
            "--retries", "1",
            "--min-speedup", "1.02",
        ]
    )
    assert rc == 0

    # 2. One-shot baseline with transient flake on attempt 1 -> auto-recovers on retry!
    flake_once.write_text("1")
    rc = cli_main(
        [
            "--repo", str(repo),
            "run",
            "--title", "Baseline stock kernel",
            "--motivation", "Establish baseline",
            "--hypothesis", "Base ~12.24 GB/s",
            "--verdict", "BASELINE",
        ]
    )
    assert rc == 0
    eng = WarplineEngine(repo)
    n0 = eng.store.get_iteration("iter-000")
    assert n0.verdict == Verdict.BASELINE.value
    assert n0.primary_metric_value == 12.24
    assert any(e["kind"] == "ptxas" for e in n0.evidences)

    # 3. Persistent infra flake with --retries 0 -> INFRA_ERROR, preserves code, NOT in DO NOT REPEAT!
    (repo / "kernel.py").write_text("SCALE = 1.15\n")
    always_flake.write_text("1")
    rc = cli_main(
        [
            "--repo", str(repo),
            "run",
            "--title", "Pipelined cross-NUMA overlap",
            "--motivation", "Hide cross-NUMA latency",
            "--hypothesis", "Overlap PIX push behind SYS transfer",
            "--retries", "0",
        ]
    )
    assert rc == 2  # INFRA_ERROR exit code
    n1 = eng.store.get_iteration("iter-001")
    assert n1.verdict == Verdict.INFRA_ERROR.value
    assert n1.reverted_to is None
    # Code was NOT wiped by git reset --hard!
    assert "SCALE = 1.15" in (repo / "kernel.py").read_text()
    mem = eng.get_agent_memory()
    assert "iter-001" not in mem["tombstone_ids"]
    assert "iter-001" in mem["infra_flake_ids"]

    # 4. Retry iter-001 cleanly via `warpline retry iter-001` once cluster stabilizes!
    always_flake.unlink()
    rc = cli_main(["--repo", str(repo), "retry", "iter-001"])
    assert rc == 0
    n2 = eng.store.get_iteration("iter-002")
    assert n2.verdict == Verdict.KEEP.value
    assert n2.primary_metric_value == round(12.24 * 1.15, 4)

    # 5. Protect refresh works after fixing an eval script
    (repo / "verify.py").write_text((repo / "verify.py").read_text() + "# comment fix\n")
    assert cli_main(["--repo", str(repo), "protect", "--refresh"]) == 0
    tampered, _ = eng.check_integrity("iter-002")
    assert tampered is False

    # 6. Abort cleans up stuck active iteration
    assert cli_main(["--repo", str(repo), "start", "--title", "Stuck", "--motivation", "m", "--hypothesis", "h"]) == 0
    assert eng.store.get_state()["active_iter_id"] == "iter-003"
    assert cli_main(["--repo", str(repo), "abort", "--reason", "User cancelled"]) == 0
    assert eng.store.get_state()["active_iter_id"] is None
    assert eng.store.get_iteration("iter-003").verdict == Verdict.ABORTED.value

    # 7. Artifact viewer CLI + HTTP /api/artifact + path traversal guard
    assert cli_main(["--repo", str(repo), "artifact", "artifacts/iter-000/verify.log"]) == 0
    server = ThreadedHTTPServer(("127.0.0.1", 0), create_studio_handler(eng))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        art = json.loads(urllib.request.urlopen(f"{base_url}/api/artifact?path=artifacts/iter-000/verify.log").read())
        assert "DeepJIT" in art["content"]
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base_url}/api/artifact?path=../../etc/passwd")
        assert exc_info.value.code == 403
    finally:
        server.shutdown()
        server.server_close()

    # 8. Reset removes .warpline/ and refs/warpline/*
    assert cli_main(["--repo", str(repo), "reset", "--yes"]) == 0
    assert not (repo / ".warpline").exists()
    assert eng.git.list_warpline_refs() == []


def test_multi_gpu_nsys_sqlite_and_csv_family_aggregation(tmp_path: Path):
    # Create synthetic nsys SQLite with 8 GPUs x 5 waves of rank-templated kernel + GPU 1 straggler
    db = tmp_path / "nsys_cap.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    conn.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL "
        "(deviceId INTEGER, start INTEGER, end INTEGER, demangledName INTEGER, streamId INTEGER)"
    )
    for rank in range(8):
        kname = (
            f"void pcie_comm::comm::pcie_ipc::reduce_scatter::detail::"
            f"topology_4plus4_cyclic_kernel<__nv_bfloat16, (int){rank}>"
            f"(pcie_comm::comm::pcie_ipc::reduce_scatter::KernelParams)"
        )
        conn.execute("INSERT INTO StringIds VALUES (?, ?)", (rank + 1, kname))
    conn.execute("INSERT INTO StringIds VALUES (99, 'void at::native::vectorized_elementwise_kernel<int>(int)')")

    base_ns = 1_000_000_000
    for wave in range(5):
        wave_start = base_ns + wave * 2_000_000
        for gpu in range(8):
            skew = gpu * 1_000  # 0..7 us launch skew across GPUs
            dur = 1_050_000 if gpu == 1 else 1_000_000  # GPU 1 is 5% straggler
            conn.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)",
                (gpu, wave_start + skew, wave_start + skew + dur, gpu + 1, 7),
            )
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 999000000, 999001000, 99, 7)")
    conn.commit()
    conn.close()

    parsed = parse_nsys_sqlite(db)
    assert parsed is not None
    assert parsed["multi_gpu"] is True
    assert parsed["gpu_count"] == 8
    assert parsed["logical_kernels"] == 2
    top = parsed["top_multi_gpu"]
    assert top["time_pct"] > 99.9
    assert top["straggler_gpu"] == 1
    assert top["avg_skew_ratio"] == 1.05
    assert top["launch_skew_med_us"] == 7.0
    assert top["effective_wall_med_us"] == 1051.0  # GPU 1 starts at +1us, ends at +1051us
    summary = summarize_nsys(parsed)
    assert "8 GPUs" in summary
    assert "straggler GPU1" in summary
    assert "launch skew med 7.0 us" in summary

    # Also verify CSV fallback groups rank-templated rows cleanly
    csv_text = (
        "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"
        '50.0,10500000,10,1050000.0,1050000.0,1040000,1060000,5000,"void ns::rs::detail::topo_kernel<__nv_bfloat16, (int)0>(Params)"\n'
        '50.0,10000000,10,1000000.0,1000000.0,990000,1010000,5000,"void ns::rs::detail::topo_kernel<__nv_bfloat16, (int)1>(Params)"\n'
    )
    csv_parsed = parse_nsys_kern_sum(csv_text)
    assert csv_parsed["logical_kernels"] == 1
    assert csv_parsed["kernel_families"][0]["time_pct"] == 100.0
    assert "100.0%" in summarize_nsys(csv_parsed)


def test_pareto_noise_deadband_suppresses_jitter_false_positive(tmp_path: Path):
    repo = tmp_path / "deadband_repo"
    _init_git_repo(repo)
    (repo / "op.py").write_text("X = 1\n")
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)

    eng = WarplineEngine(repo)
    eng.init(
        project_name="Deadband",
        goal="Suppress jitter",
        gate=GateConfig(min_speedup_vs_parent=1.01, noise_deadband_pct=1.0),
    )
    n0 = eng.start_iteration("Base", "m", "h")
    eng.snapshot_code(n0.iter_id)
    eng.record_verification(n0.iter_id, True, "ok")
    eng.record_benchmark(
        n0.iter_id,
        {
            "geo_bw_gbps": 13.08,
            "shapes": [
                {"shape": "1MiB", "median_us": 60.62, "eff_bw_gbps": 15.135},
                {"shape": "64MiB", "median_us": 4052.0, "eff_bw_gbps": 14.489},
            ],
        },
    )
    eng.finish_iteration(n0.iter_id, Verdict.BASELINE, "base", "base")

    # iter-001 beats 1MiB by only 0.17% (measurement jitter) while losing 64MiB
    n1 = eng.start_iteration("Jitter", "m", "h")
    (repo / "op.py").write_text("X = 2\n")
    eng.snapshot_code(n1.iter_id)
    eng.record_verification(n1.iter_id, True, "ok")
    eng.record_benchmark(
        n1.iter_id,
        {
            "geo_bw_gbps": 12.06,
            "shapes": [
                {"shape": "1MiB", "median_us": 60.52, "eff_bw_gbps": 15.161},
                {"shape": "64MiB", "median_us": 4745.0, "eff_bw_gbps": 12.374},
            ],
        },
    )
    eng.finish_iteration(n1.iter_id, Verdict.REVERT, "revert", "revert")

    nodes = eng.store.list_iterations()
    champs = analyze_shape_champions(nodes, higher_is_better=True, best_id="iter-000", noise_deadband_pct=1.0)
    assert champs["dispatch_hint"] is None
    assert champs["shapes"][0]["within_noise_of_best"] is True


def test_ssh_ui_command_expands_tilde_and_auto_probes_warpline():
    cmd = _build_remote_ssh_ui_cmd("~/pcie-comm-wl-exp", 8765, remote_python=None)
    assert '"$HOME/pcie-comm-wl-exp"' in cmd
    assert "command -v warpline" in cmd
    assert "miniconda3/envs" in cmd
