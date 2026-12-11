"""High-level WarplineEngine unifying EventStore, GitBackend, Guards, Gate & GPU Adapters."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..adapters.ncu import parse_ncu_csv, summarize_ncu
from ..adapters.nsys import (
    parse_nsys_api_sum,
    parse_nsys_kern_sum,
    parse_nsys_mem_sum,
    parse_nsys_sqlite,
    summarize_nsys,
)
from ..adapters.ptxas import parse_ptxas_log, summarize_ptxas
from ..adapters.torch_bench import normalize_benchmark_payload
from .gate import GateDecision, _fmt_metric, analyze_shape_champions, compute_ratio, evaluate_gate
from .git_backend import GitBackend
from .guard import capture_hardware_snapshot, check_eval_tampering, snapshot_protected_files
from .memory import synthesize_agent_memory
from .schema import (
    CampaignConfig,
    EvidenceItem,
    ExecStep,
    GateConfig,
    HumanHint,
    IterationRecord,
    Phase,
    Verdict,
    utc_now_iso,
)
from .store import EventStore


_INFRA_FLAKE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"ncclRemoteError|ncclOsSocketProgressOpt|ncclProxyClientGetFd", re.I), "NCCL socket/proxy bootstrap flake"),
    (re.compile(r"Connection reset by peer|Connection refused", re.I), "transient socket reset"),
    (re.compile(r"Address already in use|EADDRINUSE", re.I), "rendezvous port collision"),
    (re.compile(r"CUDA out of memory|OutOfMemoryError", re.I), "transient GPU OOM"),
    (re.compile(r"Watchdog caught collective operation timeout|NCCL.*timeout", re.I), "collective watchdog timeout"),
    (re.compile(r"BrokenPipeError", re.I), "broken pipe"),
)

_CODE_BUG_PATTERNS: re.Pattern[str] = re.compile(
    r"\b(?:SyntaxError|IndentationError|NameError|TypeError|AttributeError|ImportError|ModuleNotFoundError|AssertionError|ValueError)\b"
    r"|(?:\berror:\s)|(?:ptxas\s+(?:fatal|error))",
    re.I,
)


def classify_infra_error(rc: int, stdout: str, stderr: str) -> Tuple[bool, str]:
    """Distinguish transient cluster/NCCL infra flakes from real code/compiler/accuracy failures."""
    if rc == 0:
        return False, ""
    combined = f"{stderr}\n{stdout}"
    # Hard compiler/Python bugs are code errors even if secondary ranks later see broken sockets
    if _CODE_BUG_PATTERNS.search(combined) and "DistBackendError" not in combined:
        return False, ""
    for pat, label in _INFRA_FLAKE_PATTERNS:
        if pat.search(combined):
            return True, label
    if rc in (124, -9):
        return True, f"process killed/timed out (rc={rc})"
    return False, ""


def extract_root_cause_excerpt(stdout: str, stderr: str, max_chars: int = 1800) -> str:
    """Extract the first real Traceback / compiler error instead of torchrun's noisy SIGTERM footer."""
    text = stderr or stdout or ""
    if not text.strip():
        return ""
    lines = text.splitlines()

    # 1. Look for first Python Traceback block (handles `[rank3]: Traceback ...`)
    for i, ln in enumerate(lines):
        if "Traceback (most recent call last):" in ln:
            # Skip torchrun's wrapper traceback if an earlier rank traceback was not found yet
            if i > 0 and "elastic/multiprocessing" in "\n".join(lines[i : i + 6]):
                continue
            rank_prefix = ""
            m_rank = re.match(r"^(\[rank\d+\]:\s*)", ln)
            if m_rank:
                rank_prefix = m_rank.group(1)
            block: List[str] = [ln]
            for nxt in lines[i + 1 : i + 45]:
                if rank_prefix and nxt.startswith("[rank") and not nxt.startswith(rank_prefix):
                    break
                if "Sending process" in nxt and "SIGTERM" in nxt:
                    break
                block.append(nxt)
                # Stop shortly after the exception summary line
                stripped = nxt[len(rank_prefix) :] if rank_prefix and nxt.startswith(rank_prefix) else nxt
                if re.match(r"^[A-Za-z_][\w.]*(Error|Exception):", stripped) and len(block) >= 4:
                    # Include up to 3 trailing detail lines (e.g., ncclRemoteError / Last error)
                    for tail in lines[i + len(block) : i + len(block) + 4]:
                        if rank_prefix and tail.startswith("[rank") and not tail.startswith(rank_prefix):
                            break
                        if "Sending process" in tail and "SIGTERM" in tail:
                            break
                        block.append(tail)
                    break
            excerpt = "\n".join(block)
            return excerpt[:max_chars]

    # 2. Look for nvcc / g++ / ptxas compiler errors
    for i, ln in enumerate(lines):
        if re.search(r"\b(?:fatal\s+)?error:|ptxas\s+error", ln, re.I):
            start = max(0, i - 2)
            end = min(len(lines), i + 20)
            return "\n".join(lines[start:end])[:max_chars]

    # 3. Fallback: tail of stderr/stdout
    return text[-max_chars:]


def parse_json_result(result_file: Optional[Path], stdout: str) -> Optional[Dict[str, Any]]:
    """Read structured JSON from `WARPLINE_RESULT_FILE` first, then fall back to stdout scanning."""
    if result_file and result_file.exists():
        try:
            raw = result_file.read_text(encoding="utf-8").strip()
            if raw:
                data = json.loads(raw)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass

    if not stdout or not stdout.strip():
        return None
    # Try whole stdout first
    try:
        data = json.loads(stdout)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    # Resilient fallback: scan from last line backwards for a JSON object (ignores DeepJIT/NCCL noise)
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                data = json.loads(s)
                if isinstance(data, dict):
                    return data
            except Exception:
                continue
    return None


class WarplineEngine:
    """Main entry point used by CLI, MCP Server, Studio UI, and multi-GPU runners."""

    def __init__(self, repo_root: str | Path, worker_id: str = "main"):
        self.repo_root = Path(repo_root).resolve()
        self.worker_id = worker_id
        self.store = EventStore(self.repo_root)
        self.git = GitBackend(self.repo_root)

    # ------------------------------------------------------------------
    # Initialization & Campaign Configuration
    # ------------------------------------------------------------------

    def is_initialized(self) -> bool:
        return self.store.is_initialized()

    def init(
        self,
        project_name: str,
        goal: str,
        primary_metric_name: str = "geo_bw_gbps",
        primary_metric_unit: str = "GB/s",
        higher_is_better: bool = True,
        protected_files: Optional[Sequence[str]] = None,
        gate: Optional[GateConfig] = None,
        environment: Optional[Dict[str, Any]] = None,
        default_env: Optional[Dict[str, str]] = None,
        build_cmd: Optional[str] = None,
        verify_cmd: Optional[str] = None,
        bench_cmd: Optional[str] = None,
        profile_cmd: Optional[str] = None,
        default_retries: int = 1,
        keep_nsys_rep: bool = False,
        force: bool = False,
    ) -> CampaignConfig:
        if self.is_initialized() and not force:
            raise RuntimeError(
                f"Warpline is already initialized in {self.store.root_dir}. "
                "Pass force=True (or `--force`) to re-initialize, or use `warpline config` / `warpline protect --refresh`."
            )
        if force and self.store.root_dir.exists():
            self.reset_campaign()

        self.git.ensure_repo()
        # Exclude `.warpline/` via `.git/info/exclude` instead of mutating tracked `.gitignore`
        self.git.ensure_local_exclude()

        digests = snapshot_protected_files(self.repo_root, protected_files or [])
        hw = capture_hardware_snapshot()
        env = dict(environment or {})
        env.setdefault("host", hw.get("host"))
        env.setdefault("user", hw.get("user"))
        env.setdefault("uid", hw.get("uid"))
        branch = self.git.current_branch()
        if branch:
            env.setdefault("branch", branch)
        if hw.get("gpus") and "gpu" not in env:
            env["gpu"] = hw["gpus"][0]["name"]
            env["gpu_count"] = len(hw["gpus"])

        config = CampaignConfig(
            project_name=project_name,
            goal=goal,
            primary_metric_name=primary_metric_name,
            primary_metric_unit=primary_metric_unit,
            higher_is_better=higher_is_better,
            protected_files=digests,
            gate=(gate or GateConfig()).to_dict(),
            environment=env,
            default_env=dict(default_env or {}),
            build_cmd=build_cmd,
            verify_cmd=verify_cmd,
            bench_cmd=bench_cmd,
            profile_cmd=profile_cmd,
            default_retries=max(0, int(default_retries)),
            keep_nsys_rep=bool(keep_nsys_rep),
        )
        self.store.init_storage(config)
        return config

    def update_campaign_config(
        self,
        *,
        default_env: Optional[Dict[str, str]] = None,
        build_cmd: Optional[str] = None,
        verify_cmd: Optional[str] = None,
        bench_cmd: Optional[str] = None,
        profile_cmd: Optional[str] = None,
        default_retries: Optional[int] = None,
        keep_nsys_rep: Optional[bool] = None,
    ) -> CampaignConfig:
        cfg = self.store.load_campaign()
        if default_env is not None:
            merged = dict(cfg.default_env)
            merged.update(default_env)
            cfg.default_env = merged
        if build_cmd is not None:
            cfg.build_cmd = build_cmd or None
        if verify_cmd is not None:
            cfg.verify_cmd = verify_cmd or None
        if bench_cmd is not None:
            cfg.bench_cmd = bench_cmd or None
        if profile_cmd is not None:
            cfg.profile_cmd = profile_cmd or None
        if default_retries is not None:
            cfg.default_retries = max(0, int(default_retries))
        if keep_nsys_rep is not None:
            cfg.keep_nsys_rep = bool(keep_nsys_rep)
        self.store.save_campaign(cfg)
        return cfg

    def refresh_protected_files(
        self,
        add_files: Optional[Sequence[str]] = None,
    ) -> Dict[str, str]:
        """Re-compute SHA-256 digests of protected eval files (for harness debugging)."""
        cfg = self.store.load_campaign()
        paths = list(cfg.protected_files.keys())
        for rel in add_files or []:
            norm = str(Path(rel))
            if norm not in paths:
                paths.append(norm)
        cfg.protected_files = snapshot_protected_files(self.repo_root, paths)
        self.store.save_campaign(cfg)
        return dict(cfg.protected_files)

    def reset_campaign(self) -> int:
        """Delete `.warpline/` state and all `refs/warpline/*` refs cleanly."""
        deleted_refs = self.git.delete_all_warpline_refs() if self.git.is_repo() else 0
        if self.store.root_dir.exists():
            shutil.rmtree(self.store.root_dir)
        return deleted_refs

    def iter_artifact_dir(self, iter_id: str) -> Path:
        d = self.store.artifacts_dir / iter_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def read_artifact(self, relpath: str, max_bytes: int = 200_000) -> Tuple[str, bool]:
        """Safely read a text artifact inside `.warpline/artifacts/` (for Studio UI & CLI)."""
        base = self.store.artifacts_dir.resolve()
        # Accept either `artifacts/iter-000/verify.log` or `iter-000/verify.log`
        clean = relpath.lstrip("/")
        if clean.startswith("artifacts/"):
            clean = clean[len("artifacts/") :]
        target = (base / clean).resolve()
        if base not in target.parents and target != base:
            raise PermissionError(f"Artifact path escapes .warpline/artifacts: {relpath}")
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Artifact not found: {relpath}")
        raw = target.read_bytes()
        truncated = len(raw) > max_bytes
        if truncated:
            raw = raw[:max_bytes]
        return raw.decode("utf-8", errors="replace"), truncated

    # ------------------------------------------------------------------
    # Iteration Lifecycle (Single-User In-Place OR Multi-Worker Worktree)
    # ------------------------------------------------------------------

    def start_iteration(
        self,
        title: str,
        motivation: str,
        hypothesis: str,
        parent_id: Optional[str] = None,
        evidence_refs: Optional[Sequence[str]] = None,
        tags: Optional[Sequence[str]] = None,
        worker_id: Optional[str] = None,
        use_worktree: bool = False,
        checkout_parent: bool = True,
        discard_dirty: bool = False,
    ) -> IterationRecord:
        config = self.store.load_campaign()
        state = self.store.get_state()
        existing = self.store.list_iterations()
        seq = len(existing)
        iter_id = f"iter-{seq:03d}"
        wid = worker_id or self.worker_id

        if parent_id is None and state.get("head_id"):
            parent_id = state["head_id"]

        base_commit: Optional[str] = None
        wt_path: Optional[str] = None
        if parent_id:
            parent = self.store.get_iteration(parent_id)
            base_commit = parent.commit_sha
            target_ref = parent.git_ref or parent.commit_sha
            if target_ref:
                if use_worktree:
                    wt = self.git.create_worker_worktree(wid, target_ref)
                    wt_path = str(wt)
                elif checkout_parent and self.git.head_sha() != parent.commit_sha:
                    # Never silently destroy uncommitted edits when branching!
                    if self.git.is_dirty() and not discard_dirty:
                        dirty = ", ".join(self.git.dirty_files()[:5])
                        raise RuntimeError(
                            f"Refusing to reset dirty working tree ({dirty}) to parent `{parent_id}`. "
                            "Pass checkout_parent=False to keep your edits on top of this parent, "
                            "or discard_dirty=True to reset."
                        )
                    self.git.reset_to(target_ref)
        else:
            base_commit = self.git.head_sha()

        rec = IterationRecord(
            iter_id=iter_id,
            seq=seq,
            parent_id=parent_id,
            worker_id=wid,
            title=title,
            motivation=motivation,
            hypothesis=hypothesis,
            evidence_refs=list(evidence_refs or []),
            tags=list(tags or []),
            phase=Phase.HYPOTHESIZING.value,
            phase_history=[
                {
                    "phase": Phase.HYPOTHESIZING.value,
                    "timestamp": utc_now_iso(),
                    "note": f"Started by worker `{wid}` from {parent_id or 'initial repo'}",
                }
            ],
            base_commit=base_commit,
            worktree_path=wt_path,
            primary_metric_name=config.primary_metric_name,
            primary_metric_unit=config.primary_metric_unit,
            primary_metric_higher_is_better=config.higher_is_better,
        )
        self.iter_artifact_dir(iter_id)
        self.store.append_event(wid, "iter_started", rec.to_dict(), iter_id=iter_id)
        return self.store.get_iteration(iter_id)

    def _work_cwd(self, node: IterationRecord) -> Path:
        return Path(node.worktree_path) if node.worktree_path else self.repo_root

    def _merged_env(self, extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        run_env = os.environ.copy()
        if self.is_initialized():
            cfg = self.store.load_campaign()
            for k, v in (cfg.default_env or {}).items():
                # Expand $PWD and existing env vars cleanly
                val = v.replace("$PWD", str(self.repo_root))
                val = os.path.expandvars(val)
                run_env[k] = val
        if extra_env:
            run_env.update(extra_env)
        return run_env

    def set_phase(self, iter_id: str, phase: Phase | str, note: str = "") -> IterationRecord:
        node = self.store.get_iteration(iter_id)
        pstr = phase.value if isinstance(phase, Phase) else str(phase)
        self.store.append_event(
            node.worker_id,
            "phase_changed",
            {"phase": pstr, "note": note},
            iter_id=iter_id,
        )
        return self.store.get_iteration(iter_id)

    def check_integrity(self, iter_id: str) -> Tuple[bool, List[Dict[str, Any]]]:
        """Run Anti-Tamper Eval Harness SHA-256 check."""
        config = self.store.load_campaign()
        node = self.store.get_iteration(iter_id)
        tampered, details = check_eval_tampering(self._work_cwd(node), config.protected_files)
        self.store.append_event(
            node.worker_id,
            "tamper_checked",
            {"tampered": tampered, "details": details},
            iter_id=iter_id,
        )
        if tampered:
            files = ", ".join(d["file"] for d in details)
            self.add_evidence(
                iter_id,
                kind="hardware",
                title="Anti-Tamper Eval Guard ALERT",
                summary=f"TAMPER DETECTED on protected eval file(s): {files}",
                data={"tampered": True, "details": details},
            )
        return tampered, details

    def record_hardware(self, iter_id: str) -> Dict[str, Any]:
        node = self.store.get_iteration(iter_id)
        hw = capture_hardware_snapshot()
        self.store.append_event(node.worker_id, "hardware_captured", hw, iter_id=iter_id)
        return hw

    def snapshot_code(self, iter_id: str) -> IterationRecord:
        node = self.store.get_iteration(iter_id)
        cwd = self._work_cwd(node)
        body = (
            f"Worker: {node.worker_id}\n"
            f"Parent: {node.parent_id or 'none'}\n"
            f"Motivation: {node.motivation}\n"
            f"Hypothesis: {node.hypothesis}"
        )
        sha, ref = self.git.snapshot_commit(iter_id, node.title, body=body, cwd=cwd)
        stat, diff = self.git.diff_between(node.base_commit, sha)
        (self.iter_artifact_dir(iter_id) / "patch.diff").write_text(diff, encoding="utf-8")
        self.store.append_event(
            node.worker_id,
            "code_snapshotted",
            {"commit_sha": sha, "git_ref": ref, "diff_stat": stat, "diff_text": diff},
            iter_id=iter_id,
        )
        self.check_integrity(iter_id)
        return self.store.get_iteration(iter_id)

    def run_command(
        self,
        iter_id: str,
        cmd: Sequence[str] | str,
        kind: str = "shell",
        log_filename: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        timeout_s: Optional[int] = None,
        retries: int = 0,
        retry_on_infra: bool = True,
    ) -> Tuple[int, str, str, float]:
        node = self.store.get_iteration(iter_id)
        cwd = self._work_cwd(node)
        if isinstance(cmd, str):
            cmd_display = cmd
            shell = True
        else:
            cmd_display = " ".join(shlex.quote(str(c)) for c in cmd)
            shell = False

        run_env = self._merged_env(env)
        max_attempts = max(1, 1 + int(retries))

        rc = 1
        out = ""
        err = ""
        dt_ms = 0.0
        for attempt in range(1, max_attempts + 1):
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(cwd),
                    shell=shell,
                    capture_output=True,
                    text=True,
                    env=run_env,
                    timeout=timeout_s,
                )
                rc, out, err = proc.returncode, proc.stdout, proc.stderr
            except subprocess.TimeoutExpired as exc:
                rc = 124
                out = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
                err = (exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
                err = f"{err}\n[Warpline] Command timed out after {timeout_s}s".strip()
            dt_ms = (time.perf_counter() - t0) * 1000.0

            is_flake, flake_reason = classify_infra_error(rc, out, err)
            excerpt = "" if rc == 0 else extract_root_cause_excerpt(out, err)

            art_rel: Optional[str] = None
            if log_filename:
                fname = log_filename if attempt == 1 else f"{Path(log_filename).stem}_try{attempt}{Path(log_filename).suffix}"
                art = self.iter_artifact_dir(iter_id) / fname
                combined = out
                if err:
                    combined = f"{combined}\n--- STDERR ---\n{err}" if combined else err
                art.write_text(combined, encoding="utf-8")
                # Always also update the canonical log filename with the latest attempt
                if fname != log_filename:
                    (self.iter_artifact_dir(iter_id) / log_filename).write_text(combined, encoding="utf-8")
                art_rel = str((self.iter_artifact_dir(iter_id) / log_filename).relative_to(self.store.root_dir))

            cur_node = self.store.get_iteration(iter_id)
            step = ExecStep(
                step_index=len(cur_node.exec_trace) + 1,
                timestamp=utc_now_iso(),
                kind=kind,
                command=cmd_display if attempt == 1 else f"[retry {attempt}/{max_attempts}: {flake_reason}] {cmd_display}",
                exit_code=rc,
                duration_ms=round(dt_ms, 1),
                stdout_tail=out[-1500:] if out else "",
                stderr_tail=err[-1500:] if err else "",
                error_excerpt=excerpt,
                infra_error=is_flake,
                artifact_relpath=art_rel,
            )
            self.store.append_event(node.worker_id, "exec_recorded", step.__dict__, iter_id=iter_id)

            if rc == 0 or not (retry_on_infra and is_flake) or attempt >= max_attempts:
                break
            time.sleep(min(2.0, 0.5 * attempt))

        return rc, out, err, dt_ms

    def add_evidence(
        self,
        iter_id: str,
        kind: str,
        title: str,
        summary: str,
        data: Optional[Dict[str, Any]] = None,
        artifact_filename: Optional[str] = None,
        artifact_content: Optional[str] = None,
    ) -> EvidenceItem:
        node = self.store.get_iteration(iter_id)
        ev_id = f"{iter_id}:ev-{len(node.evidences) + 1:02d}"
        art_rel: Optional[str] = None
        if artifact_filename and artifact_content is not None:
            art = self.iter_artifact_dir(iter_id) / artifact_filename
            art.write_text(artifact_content, encoding="utf-8")
            art_rel = str(art.relative_to(self.store.root_dir))
        elif artifact_filename:
            art = self.iter_artifact_dir(iter_id) / artifact_filename
            if art.exists():
                art_rel = str(art.relative_to(self.store.root_dir))

        ev = EvidenceItem(
            evidence_id=ev_id,
            kind=kind,
            title=title,
            summary=summary,
            artifact_relpath=art_rel,
            data=data or {},
        )
        self.store.append_event(node.worker_id, "evidence_added", ev.__dict__, iter_id=iter_id)
        return ev

    # ------------------------------------------------------------------
    # High-Level Build, Verify, Benchmark & Profiler Pipelines
    # ------------------------------------------------------------------

    def run_build(
        self,
        iter_id: str,
        command: Optional[Sequence[str] | str] = None,
        timeout_s: int = 300,
    ) -> Dict[str, Any]:
        """Run single-process pre-build / JIT compile before multi-rank verification and capture ptxas stats."""
        cfg = self.store.load_campaign()
        cmd = command or cfg.build_cmd
        if not cmd:
            return {"iter_id": iter_id, "skipped": True, "passed": True}
        self.set_phase(iter_id, Phase.BUILDING, f"Building: {cmd}")
        rc, out, err, dt_ms = self.run_command(
            iter_id,
            cmd,
            kind="build",
            log_filename="build.log",
            timeout_s=timeout_s,
            retries=0,
        )
        combined = f"{out}\n{err}"
        ptx_parsed = parse_ptxas_log(combined)
        ptx_ev = None
        if ptx_parsed.get("kernels"):
            ptx_ev = self.attach_ptxas_log(iter_id, combined)
        excerpt = "" if rc == 0 else extract_root_cause_excerpt(out, err)
        return {
            "iter_id": iter_id,
            "skipped": False,
            "passed": rc == 0,
            "exit_code": rc,
            "duration_ms": round(dt_ms, 1),
            "ptxas_summary": ptx_ev.summary if ptx_ev else None,
            "error_excerpt": excerpt,
        }

    def run_verify(
        self,
        iter_id: str,
        command: Optional[Sequence[str] | str] = None,
        *,
        snapshot: bool = True,
        retries: Optional[int] = None,
        timeout_s: int = 240,
    ) -> Dict[str, Any]:
        """Snapshot code, run verification with `WARPLINE_RESULT_FILE` + infra retries, and record result."""
        cfg = self.store.load_campaign()
        cmd = command or cfg.verify_cmd
        if not cmd:
            raise ValueError("No verify command given and campaign `verify_cmd` is not configured.")
        node = self.store.get_iteration(iter_id)
        if snapshot and node.commit_sha is None:
            self.set_phase(iter_id, Phase.IMPLEMENTING, "Snapshotting code before verification")
            self.snapshot_code(iter_id)

        result_file = self.iter_artifact_dir(iter_id) / "verify_result.json"
        if result_file.exists():
            result_file.unlink()
        self.set_phase(iter_id, Phase.VERIFYING, f"Running verification: {cmd}")
        eff_retries = cfg.default_retries if retries is None else retries
        rc, out, err, dt_ms = self.run_command(
            iter_id,
            cmd,
            kind="verify",
            log_filename="verify.log",
            env={"WARPLINE_RESULT_FILE": str(result_file)},
            timeout_s=timeout_s,
            retries=eff_retries,
            retry_on_infra=True,
        )
        is_flake, flake_reason = classify_infra_error(rc, out, err)
        excerpt = "" if rc == 0 else extract_root_cause_excerpt(out, err)
        detail = parse_json_result(result_file, out) or {}
        if not detail and rc != 0:
            detail = {"error_excerpt": excerpt, "infra_error": is_flake, "infra_reason": flake_reason}
        passed = (rc == 0) and bool(detail.get("passed", True))

        if passed:
            checked = detail.get("checked_cases")
            extra = f" ({checked} cases, {dt_ms:.0f} ms)" if checked is not None else f" ({dt_ms:.0f} ms)"
            summary = f"PASS{extra}"
        elif is_flake:
            summary = f"INFRA_ERROR: {flake_reason} (rc={rc}, {dt_ms:.0f} ms)"
        else:
            first_err = excerpt.splitlines()[-1][:140] if excerpt else f"rc={rc}"
            summary = f"FAIL ({first_err})"

        updated = self.record_verification(iter_id, passed=passed, summary=summary, detail=detail)
        return {
            "iter_id": iter_id,
            "passed": passed,
            "infra_error": is_flake,
            "infra_reason": flake_reason,
            "error_excerpt": excerpt,
            "tampered": updated.tampered,
            "tamper_details": updated.tamper_details,
            "summary": summary,
            "git_ref": updated.git_ref,
        }

    def run_bench(
        self,
        iter_id: str,
        command: Optional[Sequence[str] | str] = None,
        *,
        retries: Optional[int] = None,
        timeout_s: int = 300,
    ) -> Dict[str, Any]:
        """Run benchmark with `WARPLINE_RESULT_FILE` + infra retries, record hardware, and evaluate Gate."""
        cfg = self.store.load_campaign()
        cmd = command or cfg.bench_cmd
        if not cmd:
            raise ValueError("No bench command given and campaign `bench_cmd` is not configured.")
        result_file = self.iter_artifact_dir(iter_id) / "bench_result.json"
        if result_file.exists():
            result_file.unlink()
        self.set_phase(iter_id, Phase.BENCHMARKING, f"Running benchmark: {cmd}")
        hw = self.record_hardware(iter_id)
        eff_retries = cfg.default_retries if retries is None else retries
        rc, out, err, dt_ms = self.run_command(
            iter_id,
            cmd,
            kind="bench",
            log_filename="bench.log",
            env={"WARPLINE_RESULT_FILE": str(result_file)},
            timeout_s=timeout_s,
            retries=eff_retries,
            retry_on_infra=True,
        )
        is_flake, flake_reason = classify_infra_error(rc, out, err)
        excerpt = "" if rc == 0 else extract_root_cause_excerpt(out, err)
        if rc != 0:
            return {
                "iter_id": iter_id,
                "passed": False,
                "infra_error": is_flake,
                "infra_reason": flake_reason,
                "error_excerpt": excerpt,
                "exit_code": rc,
                "duration_ms": round(dt_ms, 1),
            }

        payload = parse_json_result(result_file, out)
        if not payload:
            return {
                "iter_id": iter_id,
                "passed": False,
                "infra_error": False,
                "error_excerpt": "Benchmark exited 0 but emitted no JSON to WARPLINE_RESULT_FILE or stdout.",
                "exit_code": 0,
            }
        rec = self.record_benchmark(iter_id, payload)
        gate = self.evaluate_candidate_gate(iter_id)
        return {
            "iter_id": iter_id,
            "passed": True,
            "infra_error": False,
            "primary_metric": rec.primary_metric_value,
            "unit": rec.primary_metric_unit,
            "speedup_vs_parent": rec.speedup_vs_parent,
            "speedup_vs_baseline": rec.speedup_vs_baseline,
            "gate_recommendation": gate.recommended_verdict.value,
            "gate_reason": gate.reason,
            "hardware_gpus": len(hw.get("gpus", [])),
            "shapes": rec.metrics_detail.get("shapes", []),
        }

    def record_verification(
        self,
        iter_id: str,
        passed: bool,
        summary: str,
        detail: Optional[Dict[str, Any]] = None,
    ) -> IterationRecord:
        node = self.store.get_iteration(iter_id)
        self.store.append_event(
            node.worker_id,
            "verify_recorded",
            {"passed": passed, "summary": summary},
            iter_id=iter_id,
        )
        self.add_evidence(
            iter_id,
            kind="verify",
            title="Correctness Verification Gate",
            summary=summary,
            data={"passed": passed, **(detail or {})},
            artifact_filename="verify.log",
        )
        return self.store.get_iteration(iter_id)

    def record_benchmark(
        self,
        iter_id: str,
        raw_payload: Dict[str, Any],
        primary_value: Optional[float] = None,
        peak_vram_mb: Optional[float] = None,
    ) -> IterationRecord:
        config = self.store.load_campaign()
        state = self.store.get_state()
        node = self.store.get_iteration(iter_id)
        norm = normalize_benchmark_payload(raw_payload, config.primary_metric_name)

        val = primary_value
        if val is None:
            val = norm.get(config.primary_metric_name)
        if val is None:
            raise ValueError(
                f"Benchmark JSON missing primary metric '{config.primary_metric_name}'"
            )
        val = round(float(val), 4)

        vram = peak_vram_mb if peak_vram_mb is not None else norm.get("peak_vram_mb")

        sp_parent = None
        if node.parent_id:
            parent = self.store.get_iteration(node.parent_id)
            r = compute_ratio(val, parent.primary_metric_value, config.higher_is_better)
            sp_parent = round(r, 4) if r is not None else None

        sp_base = None
        if state.get("baseline_id"):
            base = self.store.get_iteration(state["baseline_id"])
            r = compute_ratio(val, base.primary_metric_value, config.higher_is_better)
            sp_base = round(r, 4) if r is not None else None

        self.store.append_event(
            node.worker_id,
            "metrics_recorded",
            {
                "primary_metric_value": val,
                "speedup_vs_parent": sp_parent,
                "speedup_vs_baseline": sp_base,
                "peak_vram_mb": round(float(vram), 2) if vram is not None else None,
                "metrics_detail": norm,
            },
            iter_id=iter_id,
        )

        summary = f"{config.primary_metric_name} = {_fmt_metric(val)} {config.primary_metric_unit}"
        if sp_parent is not None:
            summary += f" ({sp_parent:.3f}x vs {node.parent_id})"
        if norm.get("rank_summary"):
            rs = norm["rank_summary"]
            summary += f" | {rs['world_size']} ranks, skew {rs['skew_ratio']}x (straggler r{rs['straggler_rank']})"

        self.add_evidence(
            iter_id,
            kind="benchmark",
            title="Multi-Shape GPU Benchmark",
            summary=summary,
            data=norm,
            artifact_filename="bench.json",
            artifact_content=json.dumps(norm, indent=2),
        )
        return self.store.get_iteration(iter_id)

    def attach_nsys_reports(
        self,
        iter_id: str,
        kern_csv: str,
        api_csv: str = "",
        mem_csv: str = "",
        sqlite_parsed: Optional[Dict[str, Any]] = None,
    ) -> EvidenceItem:
        parsed = dict(sqlite_parsed) if sqlite_parsed else parse_nsys_kern_sum(kern_csv)
        if sqlite_parsed and kern_csv:
            csv_parsed = parse_nsys_kern_sum(kern_csv)
            parsed.setdefault("raw_unique_kernels", csv_parsed.get("unique_kernels"))
        if api_csv:
            parsed.update(parse_nsys_api_sum(api_csv))
        if mem_csv:
            parsed.update(parse_nsys_mem_sum(mem_csv))
        return self.add_evidence(
            iter_id,
            kind="nsys",
            title="Nsight Systems CUDA Profile",
            summary=summarize_nsys(parsed),
            data=parsed,
            artifact_filename="nsys_kern_sum.csv",
            artifact_content=kern_csv,
        )

    def attach_ncu_csv(self, iter_id: str, csv_text: str) -> EvidenceItem:
        parsed = parse_ncu_csv(csv_text)
        return self.add_evidence(
            iter_id,
            kind="ncu",
            title="Nsight Compute Roofline & Occupancy",
            summary=summarize_ncu(parsed),
            data=parsed,
            artifact_filename="ncu_metrics.csv",
            artifact_content=csv_text,
        )

    def attach_ptxas_log(self, iter_id: str, log_text: str) -> EvidenceItem:
        parsed = parse_ptxas_log(log_text)
        return self.add_evidence(
            iter_id,
            kind="ptxas",
            title="PTXAS Register & Spill Report",
            summary=summarize_ptxas(parsed),
            data=parsed,
            artifact_filename="ptxas.log",
            artifact_content=log_text,
        )

    def run_nsys_profile(
        self,
        iter_id: str,
        workload_cmd: Optional[Sequence[str] | str] = None,
        use_cuda_profiler_api: bool = True,
        keep_rep: Optional[bool] = None,
        retries: Optional[int] = None,
    ) -> Optional[EvidenceItem]:
        """Run unprivileged `nsys profile` + multi-GPU SQLite analysis + `nsys stats`."""
        cfg = self.store.load_campaign()
        cmd_arg = workload_cmd or cfg.profile_cmd
        if not cmd_arg:
            return None
        workload_argv = shlex.split(cmd_arg) if isinstance(cmd_arg, str) else list(cmd_arg)

        nsys_bin = shutil.which("nsys")
        if not nsys_bin:
            return None
        art_dir = self.iter_artifact_dir(iter_id)
        rep_base = art_dir / "nsys_cap"
        rep_file = art_dir / "nsys_cap.nsys-rep"
        sqlite_file = art_dir / "nsys_cap.sqlite"

        self.set_phase(iter_id, Phase.PROFILING, "Capturing unprivileged nsys CUDA trace")
        cmd = [
            nsys_bin,
            "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            "--force-overwrite=true",
            "-o",
            str(rep_base),
        ]
        if use_cuda_profiler_api:
            cmd.extend(["--capture-range=cudaProfilerApi", "--capture-range-end=stop"])
        cmd.extend(workload_argv)

        eff_retries = cfg.default_retries if retries is None else retries
        rc, _, _, _ = self.run_command(
            iter_id,
            cmd,
            kind="profile",
            log_filename="nsys_profile.log",
            timeout_s=240,
            retries=eff_retries,
            retry_on_infra=True,
        )
        if rc != 0 or not rep_file.exists():
            return None

        rc_k, kern_csv, _, _ = self.run_command(
            iter_id,
            [nsys_bin, "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv", "--force-export=true", str(rep_file)],
            kind="profile",
            log_filename="nsys_kern_stats.log",
            timeout_s=120,
        )
        _, api_csv, _, _ = self.run_command(
            iter_id,
            [nsys_bin, "stats", "--report", "cuda_api_sum", "--format", "csv", str(rep_file)],
            kind="profile",
            timeout_s=120,
        )
        _, mem_csv, _, _ = self.run_command(
            iter_id,
            [nsys_bin, "stats", "--report", "cuda_gpu_mem_time_sum", "--format", "csv", str(rep_file)],
            kind="profile",
            timeout_s=120,
        )

        # Extract true multi-GPU per-device & launch-skew metrics directly from nsys SQLite
        sqlite_parsed = parse_nsys_sqlite(sqlite_file) if sqlite_file.exists() else None
        if sqlite_parsed:
            (art_dir / "nsys_multi_gpu.json").write_text(
                json.dumps(sqlite_parsed, indent=2), encoding="utf-8"
            )

        should_keep_rep = cfg.keep_nsys_rep if keep_rep is None else keep_rep
        if sqlite_file.exists():
            sqlite_file.unlink()
        if not should_keep_rep and rep_file.exists():
            rep_file.unlink()

        if rc_k != 0 and not sqlite_parsed:
            return None
        ev = self.attach_nsys_reports(
            iter_id,
            kern_csv,
            api_csv=api_csv,
            mem_csv=mem_csv,
            sqlite_parsed=sqlite_parsed,
        )
        if should_keep_rep and rep_file.exists():
            ev.data["nsys_rep_relpath"] = str(rep_file.relative_to(self.store.root_dir))
        return ev

    # ------------------------------------------------------------------
    # Gate Evaluation, Abort, Retry & Final Decision / Rollback
    # ------------------------------------------------------------------

    def evaluate_candidate_gate(self, iter_id: str) -> GateDecision:
        config = self.store.load_campaign()
        node = self.store.get_iteration(iter_id)
        parent = self.store.get_iteration(node.parent_id) if node.parent_id else None
        gate_cfg = GateConfig.from_dict(config.gate)
        return evaluate_gate(node, parent, gate_cfg, higher_is_better=config.higher_is_better)

    def abort_iteration(
        self,
        iter_id: Optional[str] = None,
        reason: str = "Aborted by user/agent",
        verdict: Verdict = Verdict.ABORTED,
    ) -> IterationRecord:
        """Cleanly close a stuck/crashed active iteration without altering HEAD/best or polluting tombstones."""
        st = self.store.get_state()
        iid = iter_id or st.get("active_iter_id")
        if not iid:
            raise RuntimeError("No active iteration to abort.")
        node = self.store.get_iteration(iid)
        if node.worktree_path:
            self.git.remove_worker_worktree(node.worker_id)
        self.store.append_event(
            node.worker_id,
            "iter_aborted",
            {
                "verdict": verdict.value,
                "reason": reason,
                "failure_kind": "infra_flake" if verdict == Verdict.INFRA_ERROR else "aborted",
                "takeaway": reason,
            },
            iter_id=iid,
        )
        return self.store.get_iteration(iid)

    def prepare_retry(self, source_iter_id: str) -> Tuple[IterationRecord, List[str]]:
        """Restore files from a pinned ref (`refs/warpline/<id>`) into the working tree for a clean retry."""
        src = self.store.get_iteration(source_iter_id)
        if not (src.git_ref or src.commit_sha):
            raise RuntimeError(f"Iteration `{source_iter_id}` has no pinned git snapshot to retry.")
        touched = self.git.restore_patch_from_ref(
            src.git_ref or src.commit_sha,
            base_ref=src.base_commit,
        )
        return src, touched

    def finish_iteration(
        self,
        iter_id: str,
        verdict: Optional[Verdict | str] = None,
        reason: str = "",
        takeaway: str = "",
        revert_target_id: Optional[str] = None,
        allow_tamper_override: bool = False,
        failure_kind: Optional[str] = None,
    ) -> IterationRecord:
        config = self.store.load_campaign()
        state = self.store.get_state()
        node = self.store.get_iteration(iter_id)

        if node.commit_sha is None:
            node = self.snapshot_code(iter_id)

        # Always run Anti-Tamper check right before final decision
        tampered, _ = self.check_integrity(iter_id)
        node = self.store.get_iteration(iter_id)
        gate_decision = self.evaluate_candidate_gate(iter_id)

        # Detect if the latest failing step was an infra flake when verdict is AUTO
        last_failed_step = next(
            (s for s in reversed(node.exec_trace) if s.get("exit_code", 0) != 0),
            None,
        )
        inferred_infra = bool(last_failed_step and last_failed_step.get("infra_error"))

        if verdict is None:
            if inferred_infra and not tampered and node.primary_metric_value is None:
                v_enum = Verdict.INFRA_ERROR
                reason = reason or "Transient cluster/infra error (code preserved, not marked as dead-end)."
                failure_kind = failure_kind or "infra_flake"
            else:
                v_enum = gate_decision.recommended_verdict
                reason = reason or gate_decision.reason
        else:
            v_enum = Verdict(verdict) if not isinstance(verdict, Verdict) else verdict

        # Enforce Anti-Tamper Hard Block on KEEP unless human explicitly overrides
        if tampered and v_enum == Verdict.KEEP and not allow_tamper_override:
            v_enum = Verdict.TAMPERED
            reason = f"{gate_decision.reason} (KEEP blocked; auto-reverted)"
            failure_kind = "tampered"

        baseline_id = state.get("baseline_id")
        best_id = state.get("best_id")
        head_id = state.get("head_id")
        reverted_to: Optional[str] = None
        cwd = self._work_cwd(node)

        if v_enum == Verdict.BASELINE:
            baseline_id = iter_id
            best_id = iter_id
            head_id = iter_id
        elif v_enum == Verdict.KEEP:
            head_id = iter_id
            if self._is_better_than_best(node, best_id, config.higher_is_better):
                best_id = iter_id
        elif v_enum in (Verdict.INFRA_ERROR, Verdict.ABORTED):
            # Do NOT `git reset --hard` away the user's patch on transient cluster flakes!
            # Keep `head_id` pointing to parent so the next `warpline retry` or `run` stays on mainline.
            failure_kind = failure_kind or ("infra_flake" if v_enum == Verdict.INFRA_ERROR else "aborted")
        elif v_enum in (Verdict.REVERT, Verdict.TAMPERED, Verdict.FAILED):
            target_id = revert_target_id or node.parent_id or best_id or head_id
            reverted_to = target_id
            if target_id:
                tgt = self.store.get_iteration(target_id)
                if tgt.commit_sha and not node.worktree_path:
                    self.git.reset_to(tgt.git_ref or tgt.commit_sha, cwd=cwd)
                head_id = target_id
        elif v_enum == Verdict.BRANCH:
            if best_id and not node.worktree_path:
                best_node = self.store.get_iteration(best_id)
                if best_node.commit_sha:
                    self.git.reset_to(best_node.git_ref or best_node.commit_sha, cwd=cwd)
                head_id = best_id

        # Clean up isolated worker worktree after commit ref is safely pinned
        if node.worktree_path:
            self.git.remove_worker_worktree(node.worker_id)

        duration_s: Optional[float] = None
        try:
            t0 = time.mktime(time.strptime(node.started_at[:19], "%Y-%m-%dT%H:%M:%S"))
            t1 = time.mktime(time.strptime(utc_now_iso()[:19], "%Y-%m-%dT%H:%M:%S"))
            duration_s = max(0.0, round(t1 - t0, 2))
        except Exception:
            pass

        self.store.append_event(
            node.worker_id,
            "iter_finished",
            {
                "verdict": v_enum.value,
                "reason": reason or gate_decision.reason,
                "failure_kind": failure_kind,
                "reverted_to": reverted_to,
                "takeaway": takeaway or reason or gate_decision.reason,
                "duration_s": duration_s,
                "baseline_id": baseline_id,
                "best_id": best_id,
                "head_id": head_id,
            },
            iter_id=iter_id,
        )
        return self.store.get_iteration(iter_id)

    def _is_better_than_best(
        self, candidate: IterationRecord, best_id: Optional[str], higher_is_better: bool
    ) -> bool:
        if candidate.primary_metric_value is None or candidate.tampered:
            return False
        if not best_id:
            return True
        best = self.store.get_iteration(best_id)
        if best.primary_metric_value is None:
            return True
        return (
            candidate.primary_metric_value > best.primary_metric_value
            if higher_is_better
            else candidate.primary_metric_value < best.primary_metric_value
        )

    # ------------------------------------------------------------------
    # Human Steering Hints, A/B Comparison, Memory & ASCII Tree
    # ------------------------------------------------------------------

    def add_hint(
        self,
        text: str,
        action: str = "hint",
        target_iter_id: Optional[str] = None,
        author: str = "human",
    ) -> HumanHint:
        hint = HumanHint(
            hint_id=f"hint-{uuid.uuid4().hex[:8]}",
            timestamp=utc_now_iso(),
            author=author,
            text=text.strip(),
            target_iter_id=target_iter_id,
            action=action,
            active=True,
        )
        self.store.append_event("human", "hint_added", hint.to_dict())
        return hint

    def toggle_hint(self, hint_id: str, active: bool) -> None:
        self.store.append_event("human", "hint_toggled", {"hint_id": hint_id, "active": active})

    def get_mainline_ids(self) -> List[str]:
        state = self.store.get_state()
        by_id = {n.iter_id: n for n in self.store.list_iterations()}
        path: List[str] = []
        cur = state.get("best_id") or state.get("head_id")
        seen = set()
        while cur and cur in by_id and cur not in seen:
            seen.add(cur)
            path.append(cur)
            cur = by_id[cur].parent_id
        path.reverse()
        return path

    def get_agent_memory(self) -> Dict[str, Any]:
        return synthesize_agent_memory(
            config=self.store.load_campaign(),
            state=self.store.get_state(),
            nodes=self.store.list_iterations(),
            hints=self.store.list_hints(),
            mainline_ids=self.get_mainline_ids(),
        )

    def compare_iterations(self, iter_a: str, iter_b: str) -> Dict[str, Any]:
        """Full-stack A vs B diff: per-shape heatmap, GPU profile counters, and Git diff."""
        config = self.store.load_campaign()
        a = self.store.get_iteration(iter_a)
        b = self.store.get_iteration(iter_b)

        diff_stat, diff_text = "", ""
        if (a.git_ref or a.commit_sha) and (b.git_ref or b.commit_sha):
            diff_stat, diff_text = self.git.diff_between(
                a.git_ref or a.commit_sha, b.git_ref or b.commit_sha
            )

        a_shapes = {s["shape"]: s for s in a.metrics_detail.get("shapes", []) if "shape" in s}
        b_shapes = {s["shape"]: s for s in b.metrics_detail.get("shapes", []) if "shape" in s}
        shape_names = list(dict.fromkeys([*a_shapes.keys(), *b_shapes.keys()]))
        shape_diffs = []
        for sh in shape_names:
            sa = a_shapes.get(sh)
            sb = b_shapes.get(sh)
            va = sa.get("eff_bw_gbps", sa.get("metric")) if sa else None
            vb = sb.get("eff_bw_gbps", sb.get("metric")) if sb else None
            ratio = compute_ratio(float(vb), float(va), config.higher_is_better) if (va and vb) else None
            pct = round((ratio - 1.0) * 100.0, 2) if ratio is not None else None
            shape_diffs.append(
                {
                    "shape": sh,
                    "a_val": va,
                    "b_val": vb,
                    "a_us": sa.get("median_us") if sa else None,
                    "b_us": sb.get("median_us") if sb else None,
                    "ratio": round(ratio, 3) if ratio is not None else None,
                    "delta_pct": pct,
                }
            )

        def _find_ev(node: IterationRecord, kind: str) -> Dict[str, Any]:
            for e in node.evidences:
                if e.get("kind") == kind:
                    return e.get("data") or {}
            return {}

        nsys_a = _find_ev(a, "nsys")
        nsys_b = _find_ev(b, "nsys")
        ncu_a = _find_ev(a, "ncu")
        ncu_b = _find_ev(b, "ncu")

        overall_ratio = (
            compute_ratio(b.primary_metric_value, a.primary_metric_value, config.higher_is_better)
            if (a.primary_metric_value and b.primary_metric_value)
            else None
        )

        return {
            "iter_a": a.to_dict(),
            "iter_b": b.to_dict(),
            "overall_ratio": round(overall_ratio, 4) if overall_ratio else None,
            "overall_delta_pct": round((overall_ratio - 1.0) * 100.0, 2) if overall_ratio else None,
            "shape_diffs": shape_diffs,
            "nsys_diff": {
                "a_kernels": nsys_a.get("logical_kernels", nsys_a.get("unique_kernels")),
                "b_kernels": nsys_b.get("logical_kernels", nsys_b.get("unique_kernels")),
                "a_launches": nsys_a.get("total_instances"),
                "b_launches": nsys_b.get("total_instances"),
                "a_total_us": nsys_a.get("per_gpu_avg_total_us", nsys_a.get("total_gpu_time_us")),
                "b_total_us": nsys_b.get("per_gpu_avg_total_us", nsys_b.get("total_gpu_time_us")),
                "a_top_kernel": (nsys_a.get("kernels") or [{}])[0],
                "b_top_kernel": (nsys_b.get("kernels") or [{}])[0],
                "a_multi_gpu": nsys_a.get("top_multi_gpu"),
                "b_multi_gpu": nsys_b.get("top_multi_gpu"),
            },
            "ncu_diff": {
                "a_regime": ncu_a.get("regime"),
                "b_regime": ncu_b.get("regime"),
                "a_metrics": ncu_a.get("metrics") or {},
                "b_metrics": ncu_b.get("metrics") or {},
            },
            "diff_stat": diff_stat,
            "diff_text": diff_text,
            "repro_diff_cmd": f"git diff {a.git_ref or a.commit_sha}..{b.git_ref or b.commit_sha}",
        }

    def full_payload(self) -> Dict[str, Any]:
        config = self.store.load_campaign()
        state = self.store.get_state()
        nodes = self.store.list_iterations()
        hints = self.store.list_hints()
        mainline = self.get_mainline_ids()
        gate_cfg = GateConfig.from_dict(config.gate)
        champions = analyze_shape_champions(
            nodes,
            higher_is_better=config.higher_is_better,
            best_id=state.get("best_id"),
            noise_deadband_pct=gate_cfg.noise_deadband_pct,
        )
        memory = synthesize_agent_memory(config, state, nodes, hints, mainline)
        return {
            "campaign": config.to_dict(),
            "state": state,
            "mainline": mainline,
            "champions": champions,
            "hints": [h.to_dict() for h in hints],
            "memory_markdown": memory["markdown"],
            "nodes": [n.to_dict() for n in nodes],
            "revision": self.store.revision_signature(),
        }

    def render_ascii_tree(self) -> str:
        config = self.store.load_campaign()
        state = self.store.get_state()
        nodes = self.store.list_iterations()
        if not nodes:
            return "(empty warpline campaign)"
        mainline = set(self.get_mainline_ids())
        children: Dict[Optional[str], List[IterationRecord]] = {}
        for n in nodes:
            children.setdefault(n.parent_id, []).append(n)

        lines = [
            f"Warpline : {config.project_name}",
            f"Goal     : {config.goal}",
            f"Best     : {state.get('best_id')} | Head: {state.get('head_id')} | Active: {state.get('active_iter_id') or 'idle'}",
            "",
        ]
        badges = {
            "BASELINE": "[BASE  ]",
            "KEEP": "[KEEP  ]",
            "REVERT": "[REVERT]",
            "BRANCH": "[BRANCH]",
            "TAMPERED": "[TAMPER]",
            "FAILED": "[FAIL  ]",
            "INFRA_ERROR": "[INFRA ]",
            "ABORTED": "[ABORT ]",
            "PENDING": "[ACTIVE]",
        }

        def walk(node: IterationRecord, prefix: str, is_last: bool, is_root: bool) -> None:
            sym = "" if is_root else ("└── " if is_last else "├── ")
            badge = badges.get(node.verdict, f"[{node.verdict}]")
            star = " ★" if node.iter_id == state.get("best_id") else (" *" if node.iter_id in mainline else "")
            metric = (
                f"{_fmt_metric(node.primary_metric_value)} {node.primary_metric_unit}"
                if node.primary_metric_value is not None
                else "n/a"
            )
            sp = f" ({node.speedup_vs_baseline:.3f}x)" if node.speedup_vs_baseline else ""
            rb = f" -> rollback {node.reverted_to}" if node.reverted_to else ""
            lines.append(f"{prefix}{sym}{node.iter_id} {badge}{star} {node.title} | {metric}{sp}{rb}")
            kids = children.get(node.iter_id, [])
            c_prefix = prefix + ("" if is_root else ("    " if is_last else "│   "))
            for i, k in enumerate(kids):
                walk(k, c_prefix, i == len(kids) - 1, False)

        for idx, r in enumerate(children.get(None, [])):
            walk(r, "", idx == len(children.get(None, [])) - 1, True)
        return "\n".join(lines)
