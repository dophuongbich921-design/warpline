"""Warpline CLI: full iteration lifecycle, one-shot `run`, remote SSH Studio tunnel & MCP Server."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

from .core.engine import WarplineEngine, parse_json_result
from .core.schema import GateConfig, Phase, Verdict
from .mcp.server import WarplineMCPServer
from .ui.frontend import render_studio_html
from .ui.report import generate_postmortem_markdown
from .ui.server import serve_studio
from .version import __version__


def _parse_kv_list(items: Optional[List[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --env, got: {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v
    return out


def _resolve_iter_id(engine: WarplineEngine, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    st = engine.store.get_state()
    iid = st.get("active_iter_id")
    if not iid:
        raise RuntimeError("No active iteration; pass --iter <iter_id> or run `warpline start` first.")
    return iid


def _cmd_init(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    gate = GateConfig(
        min_speedup_vs_parent=args.min_speedup,
        min_shape_ratio=args.min_shape_ratio,
        max_vram_delta_pct=args.max_vram_delta_pct,
        noise_deadband_pct=args.noise_deadband,
    )
    default_env = _parse_kv_list(args.env)
    cfg = engine.init(
        project_name=args.name,
        goal=args.goal,
        primary_metric_name=args.metric_name,
        primary_metric_unit=args.metric_unit,
        higher_is_better=not args.lower_is_better,
        protected_files=args.protect or [],
        gate=gate,
        default_env=default_env,
        build_cmd=args.build_cmd,
        verify_cmd=args.verify_cmd,
        bench_cmd=args.bench_cmd,
        profile_cmd=args.profile_cmd,
        default_retries=args.retries,
        keep_nsys_rep=args.keep_nsys_rep,
        force=args.force,
    )
    print(f"Initialized Warpline v{__version__} in {engine.store.root_dir}")
    print(f"  Project   : {cfg.project_name}")
    print("  Git Ignore: .git/info/exclude (tracked .gitignore left untouched)")
    if cfg.protected_files:
        print(f"  Protected : {', '.join(cfg.protected_files.keys())} (SHA-256 Anti-Tamper Guard)")
    if cfg.default_env:
        print(f"  DefaultEnv: {', '.join(f'{k}={v}' for k, v in cfg.default_env.items())}")
    for label, val in (
        ("BuildCmd", cfg.build_cmd),
        ("VerifyCmd", cfg.verify_cmd),
        ("BenchCmd", cfg.bench_cmd),
        ("ProfileCmd", cfg.profile_cmd),
    ):
        if val:
            print(f"  {label:10s}: {val}")
    dirty = engine.git.dirty_files()
    branch = engine.git.current_branch()
    if dirty:
        print(f"  [Note] Working tree has {len(dirty)} uncommitted file(s). Consider committing or branching before running.")
    elif branch in ("main", "master"):
        print(f"  [Tip] You are on `{branch}`; consider creating an experiment branch (e.g. `git checkout -b exp/warpline`).")
    return 0


def _cmd_config(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    if any(
        x is not None
        for x in (
            args.env,
            args.build_cmd,
            args.verify_cmd,
            args.bench_cmd,
            args.profile_cmd,
            args.retries,
            args.keep_nsys_rep,
        )
    ):
        cfg = engine.update_campaign_config(
            default_env=_parse_kv_list(args.env) if args.env else None,
            build_cmd=args.build_cmd,
            verify_cmd=args.verify_cmd,
            bench_cmd=args.bench_cmd,
            profile_cmd=args.profile_cmd,
            default_retries=args.retries,
            keep_nsys_rep=args.keep_nsys_rep,
        )
        print("Updated Warpline campaign configuration.")
    else:
        cfg = engine.store.load_campaign()
    print(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_protect(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    if args.refresh or args.add:
        digests = engine.refresh_protected_files(add_files=args.add or [])
        print(f"Refreshed SHA-256 Anti-Tamper digests for {len(digests)} file(s):")
        for f, sha in digests.items():
            print(f"  {f}: {sha[:16]}...")
        return 0
    cfg = engine.store.load_campaign()
    if not cfg.protected_files:
        print("(no protected files configured)")
        return 0
    for f, sha in cfg.protected_files.items():
        print(f"  {f}: {sha[:16]}...")
    return 0


def _cmd_reset(args: argparse.Namespace) -> int:
    if not args.yes:
        print("Error: pass --yes to confirm deleting .warpline/ and all refs/warpline/*", file=sys.stderr)
        return 2
    engine = WarplineEngine(args.repo)
    deleted = engine.reset_campaign()
    print(f"Reset Warpline campaign in {engine.repo_root} (removed .warpline/ and {deleted} refs/warpline/* ref(s)).")
    return 0


def _cmd_start(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo, worker_id=args.worker_id)
    # Default to NOT clobbering uncommitted edits when user already edited files before starting
    checkout_parent = not args.no_checkout_parent
    if checkout_parent and engine.git.is_dirty() and not args.discard_dirty:
        checkout_parent = False
    rec = engine.start_iteration(
        title=args.title,
        motivation=args.motivation,
        hypothesis=args.hypothesis,
        parent_id=args.parent,
        evidence_refs=args.ev_ref or [],
        tags=args.tag or [],
        use_worktree=args.worktree,
        checkout_parent=checkout_parent,
        discard_dirty=args.discard_dirty,
    )
    print(f"Started {rec.iter_id} (parent={rec.parent_id or 'none'}, worker={rec.worker_id})")
    if rec.worktree_path:
        print(f"  Worktree: {rec.worktree_path}")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    iid = _resolve_iter_id(engine, args.iter)
    res = engine.run_build(iid, command=args.cmd, timeout_s=args.timeout)
    if res.get("skipped"):
        print(f"{iid}: build skipped (no build_cmd configured)")
        return 0
    status = "PASS" if res["passed"] else f"FAIL (rc={res['exit_code']})"
    print(f"{iid} build: {status} ({res['duration_ms']:.0f} ms)")
    if res.get("ptxas_summary"):
        print(f"  ptxas: {res['ptxas_summary']}")
    if not res["passed"] and res.get("error_excerpt"):
        print("\nRoot Cause Excerpt:\n" + res["error_excerpt"], file=sys.stderr)
    return 0 if res["passed"] else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    iid = _resolve_iter_id(engine, args.iter)
    res = engine.run_verify(
        iid,
        command=args.cmd,
        snapshot=not args.no_snapshot,
        retries=args.retries,
        timeout_s=args.timeout,
    )
    print(f"{iid} verify: {res['summary']}")
    if res.get("tampered"):
        print(f"  [ALERT] Anti-Tamper violation: {res['tamper_details']}", file=sys.stderr)
    if not res["passed"] and res.get("error_excerpt"):
        print("\nRoot Cause Excerpt:\n" + res["error_excerpt"], file=sys.stderr)
    return 0 if res["passed"] else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    iid = _resolve_iter_id(engine, args.iter)
    res = engine.run_bench(iid, command=args.cmd, retries=args.retries, timeout_s=args.timeout)
    if not res.get("passed"):
        tag = "INFRA_ERROR" if res.get("infra_error") else "FAIL"
        print(f"{iid} bench: {tag} ({res.get('infra_reason') or 'see bench.log'})", file=sys.stderr)
        if res.get("error_excerpt"):
            print("\nRoot Cause Excerpt:\n" + res["error_excerpt"], file=sys.stderr)
        return 1
    print(
        f"{iid} bench: {res['primary_metric']} {res['unit']} "
        f"(vs parent={res['speedup_vs_parent'] or '-'}x, vs base={res['speedup_vs_baseline'] or '-'}x)"
    )
    for s in res.get("shapes") or []:
        sh = s.get("shape", "?")
        us = s.get("median_us")
        bw = s.get("eff_bw_gbps", s.get("metric"))
        extra = f" | {s['variant']} ({s.get('blocks')}x{s.get('threads')})" if s.get("variant") else ""
        us_s = f"{us:8.2f} us" if us is not None else "       - us"
        bw_s = f"{bw:7.3f}" if bw is not None else "      -"
        print(f"  {sh:10s}: {us_s} | {bw_s} {res['unit']}{extra}")
    print(f"  Gate: {res['gate_recommendation']} — {res['gate_reason']}")
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    iid = _resolve_iter_id(engine, args.iter)
    ev = engine.run_nsys_profile(
        iid,
        workload_cmd=args.cmd,
        use_cuda_profiler_api=not args.no_profiler_api,
        keep_rep=True if args.keep_rep else None,
        retries=args.retries,
    )
    if not ev:
        print(f"{iid} profile: skipped or failed (nsys unavailable / no profile_cmd / failed)", file=sys.stderr)
        return 1
    print(f"{iid} profile [{ev.evidence_id}]: {ev.summary}")
    return 0


def _cmd_decide(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    iid = _resolve_iter_id(engine, args.iter)
    v = None if (not args.verdict or args.verdict == "AUTO") else Verdict(args.verdict)
    rec = engine.finish_iteration(
        iid,
        verdict=v,
        reason=args.reason or "",
        takeaway=args.takeaway or "",
        revert_target_id=args.revert_to,
    )
    rb = f" (rolled back to {rec.reverted_to})" if rec.reverted_to else ""
    print(f"Finished {rec.iter_id}: {rec.verdict}{rb} — {rec.verdict_reason}")
    return 0


def _cmd_abort(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    verdict = Verdict.INFRA_ERROR if args.infra else Verdict.ABORTED
    rec = engine.abort_iteration(args.iter, reason=args.reason, verdict=verdict)
    print(f"Aborted {rec.iter_id} [{rec.verdict}]: {rec.verdict_reason}")
    return 0


def _run_full_cycle(
    engine: WarplineEngine,
    *,
    title: str,
    motivation: str,
    hypothesis: str,
    parent_id: Optional[str] = None,
    ev_refs: Optional[List[str]] = None,
    tags: Optional[List[str]] = None,
    build_cmd: Optional[str] = None,
    verify_cmd: Optional[str] = None,
    bench_cmd: Optional[str] = None,
    profile: bool = False,
    profile_cmd: Optional[str] = None,
    keep_rep: Optional[bool] = None,
    retries: Optional[int] = None,
    verdict: str = "AUTO",
    takeaway: str = "",
) -> int:
    rec = engine.start_iteration(
        title=title,
        motivation=motivation,
        hypothesis=hypothesis,
        parent_id=parent_id,
        evidence_refs=ev_refs or [],
        tags=tags or [],
        checkout_parent=False,
    )
    iid = rec.iter_id
    print(f"=== Started {iid} (parent={rec.parent_id or 'none'}) ===", flush=True)

    engine.set_phase(iid, Phase.IMPLEMENTING, "Snapshotting code changes")
    engine.snapshot_code(iid)

    # 1. Optional pre-build / JIT compile stage
    b_res = engine.run_build(iid, command=build_cmd)
    if not b_res.get("skipped"):
        print(f"Build: {'PASS' if b_res['passed'] else 'FAIL'} ({b_res['duration_ms']:.0f} ms)", flush=True)
        if b_res.get("ptxas_summary"):
            print(f"  ptxas: {b_res['ptxas_summary']}", flush=True)
        if not b_res["passed"]:
            if b_res.get("error_excerpt"):
                print("\nBuild Root Cause:\n" + b_res["error_excerpt"], file=sys.stderr, flush=True)
            done = engine.finish_iteration(
                iid,
                verdict=Verdict.FAILED if verdict == "BASELINE" else (Verdict.REVERT if verdict == "AUTO" else Verdict(verdict)),
                reason=f"Build failed (rc={b_res['exit_code']})",
                takeaway=takeaway or f"Build failed: {b_res['error_excerpt'].splitlines()[-1][:140] if b_res.get('error_excerpt') else 'see build.log'}",
                failure_kind="compile_error",
            )
            print(f"=== Finished {done.iter_id}: {done.verdict} (reverted_to={done.reverted_to}) ===", flush=True)
            return 1

    # 2. Verify stage (with automatic infra retries + WARPLINE_RESULT_FILE)
    v_res = engine.run_verify(iid, command=verify_cmd, snapshot=False, retries=retries)
    print(f"Verify: {v_res['summary']}", flush=True)
    if not v_res["passed"]:
        if v_res.get("error_excerpt"):
            print("\nVerify Root Cause:\n" + v_res["error_excerpt"], file=sys.stderr, flush=True)
        if v_res.get("infra_error") and verdict == "AUTO":
            done = engine.finish_iteration(
                iid,
                verdict=Verdict.INFRA_ERROR,
                reason=f"Transient infra error during verify: {v_res['infra_reason']} (code preserved)",
                takeaway=takeaway or f"Infra flake ({v_res['infra_reason']}); safe to retry via `warpline retry {iid}`.",
                failure_kind="infra_flake",
            )
            print(f"=== Finished {done.iter_id}: {done.verdict} (code preserved; run `warpline retry {iid}`) ===", flush=True)
            return 2
        done = engine.finish_iteration(
            iid,
            verdict=None if verdict == "AUTO" else Verdict(verdict),
            takeaway=takeaway or f"Verification failed: {v_res['summary']}",
            failure_kind="verify_fail",
        )
        print(f"=== Finished {done.iter_id}: {done.verdict} (reverted_to={done.reverted_to}) ===", flush=True)
        return 1

    # 3. Bench stage (only runs when verify passed)
    m_res = engine.run_bench(iid, command=bench_cmd, retries=retries)
    if not m_res.get("passed"):
        if m_res.get("error_excerpt"):
            print("\nBench Root Cause:\n" + m_res["error_excerpt"], file=sys.stderr, flush=True)
        if m_res.get("infra_error") and verdict == "AUTO":
            done = engine.finish_iteration(
                iid,
                verdict=Verdict.INFRA_ERROR,
                reason=f"Transient infra error during bench: {m_res['infra_reason']} (code preserved)",
                takeaway=takeaway or f"Bench infra flake ({m_res['infra_reason']}); safe to retry via `warpline retry {iid}`.",
                failure_kind="infra_flake",
            )
            print(f"=== Finished {done.iter_id}: {done.verdict} (code preserved; run `warpline retry {iid}`) ===", flush=True)
            return 2
        done = engine.finish_iteration(
            iid,
            verdict=None if verdict == "AUTO" else Verdict(verdict),
            takeaway=takeaway or "Benchmark failed to produce metrics.",
        )
        print(f"=== Finished {done.iter_id}: {done.verdict} (reverted_to={done.reverted_to}) ===", flush=True)
        return 1

    print(
        f"Bench: {m_res['primary_metric']} {m_res['unit']} "
        f"(vs parent={m_res['speedup_vs_parent'] or '-'}x, vs base={m_res['speedup_vs_baseline'] or '-'}x)",
        flush=True,
    )
    for s in m_res.get("shapes") or []:
        sh = s.get("shape", "?")
        us = s.get("median_us")
        bw = s.get("eff_bw_gbps", s.get("metric"))
        extra = f" | {s['variant']} ({s.get('blocks')}x{s.get('threads')})" if s.get("variant") else ""
        us_s = f"{us:8.2f} us" if us is not None else "       - us"
        bw_s = f"{bw:7.3f}" if bw is not None else "      -"
        print(f"  {sh:10s}: {us_s} | {bw_s} {m_res['unit']}{extra}", flush=True)

    # 4. Optional nsys profile (ONLY runs when verify + bench both passed!)
    if profile or profile_cmd:
        ev = engine.run_nsys_profile(
            iid,
            workload_cmd=profile_cmd,
            keep_rep=keep_rep,
            retries=retries,
        )
        print(f"nsys: {ev.summary if ev else 'skipped/failed'}", flush=True)

    print(f"Gate: {m_res['gate_recommendation']} — {m_res['gate_reason']}", flush=True)
    v_enum = None if verdict == "AUTO" else Verdict(verdict)
    done = engine.finish_iteration(iid, verdict=v_enum, takeaway=takeaway or m_res["gate_reason"])
    rb = f" (reverted_to={done.reverted_to})" if done.reverted_to else ""
    print(f"=== Finished {done.iter_id}: {done.verdict}{rb} ===", flush=True)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo, worker_id=args.worker_id)
    return _run_full_cycle(
        engine,
        title=args.title,
        motivation=args.motivation,
        hypothesis=args.hypothesis,
        parent_id=args.parent,
        ev_refs=args.ev_ref,
        tags=args.tag,
        build_cmd=args.build_cmd,
        verify_cmd=args.verify_cmd,
        bench_cmd=args.bench_cmd,
        profile=args.profile,
        profile_cmd=args.profile_cmd,
        keep_rep=True if args.keep_rep else None,
        retries=args.retries,
        verdict=args.verdict,
        takeaway=args.takeaway or "",
    )


def _cmd_retry(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo, worker_id=args.worker_id)
    src, touched = engine.prepare_retry(args.iter_id)
    print(f"Restored {len(touched)} file(s) from {src.git_ref}: {', '.join(touched) or '(empty diff)'}", flush=True)
    if args.restore_only:
        return 0
    return _run_full_cycle(
        engine,
        title=args.title or src.title,
        motivation=args.motivation or f"Retry of {src.iter_id} ({src.verdict}): {src.motivation}",
        hypothesis=args.hypothesis or src.hypothesis,
        parent_id=args.parent or src.parent_id,
        ev_refs=list(src.evidence_refs),
        tags=list(src.tags),
        profile=args.profile,
        keep_rep=True if args.keep_rep else None,
        retries=args.retries,
        verdict=args.verdict,
        takeaway=args.takeaway or "",
    )


def _cmd_status(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    cfg = engine.store.load_campaign()
    st = engine.store.get_state()
    nodes = engine.store.list_iterations()
    print(f"Warpline : {cfg.project_name} (v{__version__})")
    print(f"Goal     : {cfg.goal}")
    print(f"Nodes    : {len(nodes)} | Baseline: {st['baseline_id']} | Best: {st['best_id']} | Head: {st['head_id']}")
    print(f"Active   : {st['active_iter_id'] or 'idle'}")
    print(f"Mainline : {' -> '.join(engine.get_mainline_ids())}")
    return 0


def _cmd_tree(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    print(engine.render_ascii_tree())
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    n = engine.store.get_iteration(args.iter_id)
    if args.json:
        print(json.dumps(n.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(f"=== {n.iter_id}: {n.title} [{n.verdict}] ===")
    print(f"Worker     : {n.worker_id} | Parent: {n.parent_id or 'none'} | Phase: {n.phase}")
    print(f"Git Ref    : {n.git_ref} ({(n.commit_sha or '')[:8]})")
    print(f"Integrity  : {'TAMPERED!' if n.tampered else 'CLEAN'}")
    if n.reverted_to:
        print(f"Rolled Back: {n.reverted_to}")
    print(f"Motivation : {n.motivation}")
    print(f"Hypothesis : {n.hypothesis}")
    print(f"Verify     : {'PASS' if n.verify_passed else 'FAIL'} — {n.verify_summary}")
    if n.primary_metric_value is not None:
        print(
            f"Metric     : {n.primary_metric_value:.3f} {n.primary_metric_unit} "
            f"(vs parent: {n.speedup_vs_parent or '-'}x, vs base: {n.speedup_vs_baseline or '-'}x)"
        )
    print(f"Decision   : {n.verdict} — {n.verdict_reason}")
    print(f"Takeaway   : {n.takeaway}")
    if n.evidences:
        print("\nEvidences:")
        for ev in n.evidences:
            art = f" [{ev['artifact_relpath']}]" if ev.get("artifact_relpath") else ""
            print(f"  - [{ev['kind']}] {ev['evidence_id']} {ev['title']}: {ev['summary']}{art}")
    if args.diff and n.diff_text:
        print("\nUnified Diff:\n" + n.diff_text)
    if args.trace and n.exec_trace:
        print("\nL1 Execution Trace:")
        for st in n.exec_trace:
            tag = " [INFRA]" if st.get("infra_error") else ""
            print(f"  #{st['step_index']} [{st['kind']}]{tag} rc={st['exit_code']} ({st['duration_ms']}ms): {st['command']}")
            if st.get("error_excerpt"):
                print("    Root Cause:\n    " + st["error_excerpt"].replace("\n", "\n    "))
    return 0


def _cmd_artifact(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    content, truncated = engine.read_artifact(args.relpath)
    sys.stdout.write(content)
    if truncated:
        print("\n... [truncated]", file=sys.stderr)
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    cmp = engine.compare_iterations(args.iter_a, args.iter_b)
    print(f"# {cmp['repro_diff_cmd']}")
    print(cmp["diff_stat"])
    print(cmp["diff_text"])
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    cmp = engine.compare_iterations(args.iter_a, args.iter_b)
    if args.json:
        print(json.dumps(cmp, indent=2, ensure_ascii=False))
        return 0
    print(f"=== Compare {args.iter_a} -> {args.iter_b} ===")
    print(f"Overall : {cmp['iter_a']['primary_metric_value']} -> {cmp['iter_b']['primary_metric_value']} ({cmp['overall_ratio']}x)")
    ns = cmp["nsys_diff"]
    print(f"nsys    : logical kernels {ns['a_kernels']} -> {ns['b_kernels']} | launches {ns['a_launches']} -> {ns['b_launches']} | GPU time {ns['a_total_us']} -> {ns['b_total_us']} us")
    if ns.get("a_multi_gpu") and ns.get("b_multi_gpu"):
        ma, mb = ns["a_multi_gpu"], ns["b_multi_gpu"]
        print(
            f"  multi-GPU ({mb.get('gpu_count')} GPUs): med {ma.get('med_us')} -> {mb.get('med_us')} us | "
            f"wall med {ma.get('effective_wall_med_us')} -> {mb.get('effective_wall_med_us')} us | "
            f"launch skew {ma.get('launch_skew_med_us')} -> {mb.get('launch_skew_med_us')} us"
        )
    if cmp["shape_diffs"]:
        print("\nPer-Shape Delta:")
        for s in cmp["shape_diffs"]:
            print(f"  {s['shape']:12s}: {s['a_val']} -> {s['b_val']} ({s['delta_pct']}%)")
    return 0


def _cmd_memory(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    mem = engine.get_agent_memory()
    print(mem["markdown"])
    return 0


def _cmd_hint(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    h = engine.add_hint(text=args.text, action=args.action, target_iter_id=args.target)
    print(f"Recorded hint {h.hint_id} [{h.action}]: {h.text}")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    ids = engine.store.search_iterations(args.query)
    if not ids:
        print("(no matching iterations)")
        return 0
    for iid in ids:
        n = engine.store.get_iteration(iid)
        print(f"{n.iter_id} [{n.verdict}] {n.title} — {n.takeaway}")
    return 0


def _cmd_exec(args: argparse.Namespace) -> int:
    """Wrapper CLI (`warpline exec --iter iter-001 --verify -- pytest ...`)."""
    engine = WarplineEngine(args.repo)
    iid = _resolve_iter_id(engine, args.iter)
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: missing command after --", file=sys.stderr)
        return 2
    kind = "verify" if args.verify else ("bench" if args.bench else "shell")
    result_file = engine.iter_artifact_dir(iid) / f"{kind}_result.json"
    if result_file.exists():
        result_file.unlink()
    if args.verify:
        engine.set_phase(iid, Phase.VERIFYING, f"CLI exec: {' '.join(cmd)}")
    elif args.bench:
        engine.set_phase(iid, Phase.BENCHMARKING, f"CLI exec: {' '.join(cmd)}")
    rc, out, err, dt_ms = engine.run_command(
        iid,
        cmd,
        kind=kind,
        log_filename=f"{kind}_cli.log",
        env={"WARPLINE_RESULT_FILE": str(result_file)},
    )
    if out:
        sys.stdout.write(out)
    if err:
        sys.stderr.write(err)
    if args.verify:
        detail = parse_json_result(result_file, out) or {}
        engine.record_verification(
            iid,
            passed=(rc == 0 and bool(detail.get("passed", True))),
            summary=f"CLI verify rc={rc} ({dt_ms:.0f} ms)",
            detail=detail,
        )
    elif args.bench and rc == 0:
        payload = parse_json_result(result_file, out)
        if payload:
            engine.record_benchmark(iid, payload)
        else:
            print("[Warpline] Warning: bench exited 0 but no JSON found in stdout or WARPLINE_RESULT_FILE", file=sys.stderr)
    return rc


def _cmd_report(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    md = generate_postmortem_markdown(engine)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"Wrote report to {args.out}")
    else:
        print(md)
    return 0


def _cmd_export_html(args: argparse.Namespace) -> int:
    engine = WarplineEngine(args.repo)
    html = render_studio_html(engine, mode=args.mode)
    Path(args.out).write_text(html, encoding="utf-8")
    print(f"Exported Warpline Studio HTML ({args.mode}) to {args.out}")
    return 0


def _build_remote_ssh_ui_cmd(remote_repo: str, port: int, remote_python: Optional[str]) -> str:
    """Build remote shell command supporting `~/...` paths and auto-discovering `warpline`."""
    if remote_repo == "~":
        repo_expr = '"$HOME"'
    elif remote_repo.startswith("~/"):
        repo_expr = f'"$HOME/{remote_repo[2:]}"'
    else:
        repo_expr = shlex.quote(remote_repo)

    if remote_python:
        return f"{shlex.quote(remote_python)} -m warpline --repo {repo_expr} ui --host 127.0.0.1 --port {port}"

    # Auto-detect `warpline` in PATH or common conda/venv locations before falling back to python3
    probe = (
        'WL=$(command -v warpline 2>/dev/null || '
        'ls "$HOME"/miniconda3/envs/*/bin/warpline "$HOME"/anaconda3/envs/*/bin/warpline '
        '"$HOME"/.local/bin/warpline 2>/dev/null | head -n 1); '
        f'if [ -n "$WL" ]; then "$WL" --repo {repo_expr} ui --host 127.0.0.1 --port {port}; '
        f'else python3 -m warpline --repo {repo_expr} ui --host 127.0.0.1 --port {port}; fi'
    )
    return probe


def _cmd_ui(args: argparse.Namespace) -> int:
    if args.ssh:
        if ":" not in args.ssh:
            print("Error: --ssh format must be <host>:<remote_repo_path> (e.g. gpu-server:~/my-repo)", file=sys.stderr)
            return 2
        host, remote_repo = args.ssh.split(":", 1)
        remote_cmd = _build_remote_ssh_ui_cmd(remote_repo, args.port, args.remote_python)
        ssh_cmd = ["ssh", "-t", "-L", f"{args.port}:127.0.0.1:{args.port}", host, remote_cmd]
        print(f"Tunneling Warpline Studio from {host}:{remote_repo} -> http://127.0.0.1:{args.port}/")
        return subprocess.call(ssh_cmd)
    serve_studio(Path(args.repo), host=args.host, port=args.port)
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    server = WarplineMCPServer(args.repo, worker_id=args.worker_id)
    server.serve_stdio()
    return 0


def _cmd_mcp_config(args: argparse.Namespace) -> int:
    repo = str(Path(args.repo).resolve())
    snippet = {
        "mcpServers": {
            "warpline": {
                "command": sys.executable,
                "args": ["-m", "warpline", "--repo", repo, "mcp"],
            }
        }
    }
    print(json.dumps(snippet, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="warpline",
        description="Warpline — Git-native Experiment DAG, Multi-GPU Profiler Ledger & MCP Server",
    )
    parser.add_argument("--version", action="version", version=f"warpline {__version__}")
    parser.add_argument("--repo", default=".", help="Repository path containing .warpline/")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize a Warpline campaign (uses .git/info/exclude)")
    p_init.add_argument("--name", required=True)
    p_init.add_argument("--goal", required=True)
    p_init.add_argument("--metric-name", default="geo_bw_gbps")
    p_init.add_argument("--metric-unit", default="GB/s")
    p_init.add_argument("--lower-is-better", action="store_true")
    p_init.add_argument("--protect", action="append", help="Eval file relpath protected by SHA-256 Anti-Tamper Guard")
    p_init.add_argument("--min-speedup", type=float, default=1.015)
    p_init.add_argument("--min-shape-ratio", type=float, default=0.88)
    p_init.add_argument("--max-vram-delta-pct", type=float, default=None)
    p_init.add_argument("--noise-deadband", type=float, default=1.0, help="Pareto champion noise deadband %% (default 1.0)")
    p_init.add_argument("--env", action="append", help="Default KEY=VALUE env var for build/verify/bench/profile")
    p_init.add_argument("--build-cmd", help="Default single-process pre-build / JIT compile command")
    p_init.add_argument("--verify-cmd", help="Default verification command")
    p_init.add_argument("--bench-cmd", help="Default benchmark command")
    p_init.add_argument("--profile-cmd", help="Default nsys workload command")
    p_init.add_argument("--retries", type=int, default=1, help="Automatic retry count on transient infra flakes")
    p_init.add_argument("--keep-nsys-rep", action="store_true", help="Keep raw .nsys-rep files after CSV/SQLite extraction")
    p_init.add_argument("--force", action="store_true", help="Reset existing campaign and re-initialize")
    p_init.set_defaults(func=_cmd_init)

    p_cfg = sub.add_parser("config", help="View or update campaign default env/commands")
    p_cfg.add_argument("--env", action="append")
    p_cfg.add_argument("--build-cmd")
    p_cfg.add_argument("--verify-cmd")
    p_cfg.add_argument("--bench-cmd")
    p_cfg.add_argument("--profile-cmd")
    p_cfg.add_argument("--retries", type=int)
    p_cfg.add_argument("--keep-nsys-rep", action=argparse.BooleanOptionalAction, default=None)
    p_cfg.set_defaults(func=_cmd_config)

    p_prot = sub.add_parser("protect", help="Inspect or refresh SHA-256 Anti-Tamper eval file digests")
    p_prot.add_argument("--refresh", action="store_true")
    p_prot.add_argument("--add", action="append")
    p_prot.set_defaults(func=_cmd_protect)

    p_rst = sub.add_parser("reset", help="Delete .warpline/ and all refs/warpline/* refs cleanly")
    p_rst.add_argument("--yes", action="store_true")
    p_rst.set_defaults(func=_cmd_reset)

    p_start = sub.add_parser("start", help="Start a new iteration node")
    p_start.add_argument("--title", required=True)
    p_start.add_argument("--motivation", required=True)
    p_start.add_argument("--hypothesis", required=True)
    p_start.add_argument("--parent")
    p_start.add_argument("--ev-ref", action="append")
    p_start.add_argument("--tag", action="append")
    p_start.add_argument("--worker-id", default="main")
    p_start.add_argument("--worktree", action="store_true")
    p_start.add_argument("--no-checkout-parent", action="store_true")
    p_start.add_argument("--discard-dirty", action="store_true")
    p_start.set_defaults(func=_cmd_start)

    p_bld = sub.add_parser("build", help="Run pre-build / JIT compile stage and parse ptxas stats")
    p_bld.add_argument("--iter")
    p_bld.add_argument("--cmd")
    p_bld.add_argument("--timeout", type=int, default=300)
    p_bld.set_defaults(func=_cmd_build)

    p_ver = sub.add_parser("verify", help="Snapshot code and run verification stage with infra retries")
    p_ver.add_argument("--iter")
    p_ver.add_argument("--cmd")
    p_ver.add_argument("--retries", type=int)
    p_ver.add_argument("--timeout", type=int, default=240)
    p_ver.add_argument("--no-snapshot", action="store_true")
    p_ver.set_defaults(func=_cmd_verify)

    p_bn = sub.add_parser("bench", help="Run benchmark stage, record hardware & evaluate Gate")
    p_bn.add_argument("--iter")
    p_bn.add_argument("--cmd")
    p_bn.add_argument("--retries", type=int)
    p_bn.add_argument("--timeout", type=int, default=300)
    p_bn.set_defaults(func=_cmd_bench)

    p_pr = sub.add_parser("profile", help="Run unprivileged nsys multi-GPU profile stage")
    p_pr.add_argument("--iter")
    p_pr.add_argument("--cmd")
    p_pr.add_argument("--keep-rep", action="store_true")
    p_pr.add_argument("--no-profiler-api", action="store_true")
    p_pr.add_argument("--retries", type=int)
    p_pr.set_defaults(func=_cmd_profile)

    p_dec = sub.add_parser("decide", help="Finalize iteration verdict (AUTO/BASELINE/KEEP/REVERT/BRANCH/INFRA_ERROR)")
    p_dec.add_argument("--iter")
    p_dec.add_argument("--verdict", choices=["AUTO", "BASELINE", "KEEP", "REVERT", "BRANCH", "INFRA_ERROR"], default="AUTO")
    p_dec.add_argument("--reason", default="")
    p_dec.add_argument("--takeaway", default="")
    p_dec.add_argument("--revert-to")
    p_dec.set_defaults(func=_cmd_decide)

    p_run = sub.add_parser("run", help="One-shot iteration cycle: start -> snapshot -> build -> verify -> bench -> profile -> decide")
    p_run.add_argument("--title", required=True)
    p_run.add_argument("--motivation", required=True)
    p_run.add_argument("--hypothesis", required=True)
    p_run.add_argument("--parent")
    p_run.add_argument("--ev-ref", action="append")
    p_run.add_argument("--tag", action="append")
    p_run.add_argument("--worker-id", default="main")
    p_run.add_argument("--build-cmd")
    p_run.add_argument("--verify-cmd")
    p_run.add_argument("--bench-cmd")
    p_run.add_argument("--profile", action="store_true")
    p_run.add_argument("--profile-cmd")
    p_run.add_argument("--keep-rep", action="store_true")
    p_run.add_argument("--retries", type=int)
    p_run.add_argument("--verdict", choices=["AUTO", "BASELINE", "KEEP", "REVERT", "BRANCH"], default="AUTO")
    p_run.add_argument("--takeaway", default="")
    p_run.set_defaults(func=_cmd_run)

    p_ab = sub.add_parser("abort", help="Abort a stuck active iteration without polluting dead-end tombstones")
    p_ab.add_argument("--iter")
    p_ab.add_argument("--reason", default="Aborted by user")
    p_ab.add_argument("--infra", action="store_true", help="Record as INFRA_ERROR instead of ABORTED")
    p_ab.set_defaults(func=_cmd_abort)

    p_rt = sub.add_parser("retry", help="Restore patch from refs/warpline/<iter_id> and re-run cleanly")
    p_rt.add_argument("iter_id")
    p_rt.add_argument("--title")
    p_rt.add_argument("--motivation")
    p_rt.add_argument("--hypothesis")
    p_rt.add_argument("--parent")
    p_rt.add_argument("--worker-id", default="main")
    p_rt.add_argument("--profile", action="store_true")
    p_rt.add_argument("--keep-rep", action="store_true")
    p_rt.add_argument("--retries", type=int)
    p_rt.add_argument("--verdict", choices=["AUTO", "BASELINE", "KEEP", "REVERT", "BRANCH"], default="AUTO")
    p_rt.add_argument("--takeaway", default="")
    p_rt.add_argument("--restore-only", action="store_true", help="Only restore files into working tree without running")
    p_rt.set_defaults(func=_cmd_retry)

    p_st = sub.add_parser("status", help="Show campaign summary")
    p_st.set_defaults(func=_cmd_status)

    p_tree = sub.add_parser("tree", help="Print Experiment DAG tree")
    p_tree.set_defaults(func=_cmd_tree)

    p_show = sub.add_parser("show", help="Inspect one iteration")
    p_show.add_argument("iter_id")
    p_show.add_argument("--diff", action="store_true")
    p_show.add_argument("--trace", action="store_true")
    p_show.add_argument("--json", action="store_true")
    p_show.set_defaults(func=_cmd_show)

    p_art = sub.add_parser("artifact", help="Print a stored artifact file from .warpline/artifacts/")
    p_art.add_argument("relpath")
    p_art.set_defaults(func=_cmd_artifact)

    p_diff = sub.add_parser("diff", help="Git diff between any two pinned refs")
    p_diff.add_argument("iter_a")
    p_diff.add_argument("iter_b")
    p_diff.set_defaults(func=_cmd_diff)

    p_cmp = sub.add_parser("compare", help="Full A vs B hardware, shape & diff comparison")
    p_cmp.add_argument("iter_a")
    p_cmp.add_argument("iter_b")
    p_cmp.add_argument("--json", action="store_true")
    p_cmp.set_defaults(func=_cmd_compare)

    p_mem = sub.add_parser("memory", help="Print Anti-Loop Agent Memory briefing")
    p_mem.set_defaults(func=_cmd_memory)

    p_hint = sub.add_parser("hint", help="Inject a human steering hint")
    p_hint.add_argument("text")
    p_hint.add_argument("--action", choices=["hint", "fork_directive", "dead_end", "pin_golden"], default="hint")
    p_hint.add_argument("--target", help="Optional target iter_id")
    p_hint.set_defaults(func=_cmd_hint)

    p_search = sub.add_parser("search", help="Full-text search across iterations & profiler evidence")
    p_search.add_argument("query")
    p_search.set_defaults(func=_cmd_search)

    p_exec = sub.add_parser("exec", help="Wrap a verify/bench command into the active iteration")
    p_exec.add_argument("--iter", help="Iteration ID (defaults to active iteration)")
    p_exec.add_argument("--verify", action="store_true")
    p_exec.add_argument("--bench", action="store_true")
    p_exec.add_argument("cmd", nargs=argparse.REMAINDER)
    p_exec.set_defaults(func=_cmd_exec)

    p_rep = sub.add_parser("report", help="Generate PR Post-Mortem Markdown report")
    p_rep.add_argument("--out")
    p_rep.set_defaults(func=_cmd_report)

    p_html = sub.add_parser("export-html", help="Export offline standalone or T3 inline Studio HTML")
    p_html.add_argument("--out", required=True)
    p_html.add_argument("--mode", choices=["standalone", "t3"], default="standalone")
    p_html.set_defaults(func=_cmd_export_html)

    p_ui = sub.add_parser("ui", help="Launch live Warpline Studio Web UI (local or --ssh host:path)")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--ssh", help="Remote GPU server tunnel, e.g. gpu-server:~/my-repo")
    p_ui.add_argument("--remote-python", help="Python executable on remote SSH host (auto-detected if omitted)")
    p_ui.set_defaults(func=_cmd_ui)

    p_mcp = sub.add_parser("mcp", help="Start stdio JSON-RPC 2.0 MCP Server for coding agents")
    p_mcp.add_argument("--worker-id", default="mcp-agent")
    p_mcp.set_defaults(func=_cmd_mcp)

    p_mcfg = sub.add_parser("mcp-config", help="Print copy-paste MCP JSON config for Claude Code / Codex / Cursor")
    p_mcfg.set_defaults(func=_cmd_mcp_config)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
