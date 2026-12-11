"""Zero-dependency stdio MCP Server (JSON-RPC 2.0) for Claude Code, Codex, Cursor & T3 Code.

Supports both newline-delimited JSON-RPC (MCP 2024-11-05+ stdio transport) and
Content-Length framed messages transparently.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..core.engine import WarplineEngine
from ..core.schema import Phase, Verdict
from ..version import __version__


TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "warpline_status",
        "description": "Return current Warpline campaign status, best node, active iteration, and ASCII DAG tree.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "warpline_get_memory",
        "description": (
            "Fetch compact Anti-Loop Agent Memory: current best, active human steering hints, "
            "per-shape Pareto champions, and rejected dead-end tombstones. Call before proposing a new iteration."
        ),
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "warpline_start_iteration",
        "description": "Start a new scientific iteration node grounded in motivation, hypothesis, and evidence refs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short descriptive title of the optimization attempt"},
                "motivation": {"type": "string", "description": "What bottleneck/evidence triggered this attempt"},
                "hypothesis": {"type": "string", "description": "Expected physical/GPU mechanism and outcome"},
                "parent_id": {"type": "string", "description": "Optional parent iter_id to branch from (defaults to current HEAD)"},
                "evidence_refs": {"type": "array", "items": {"type": "string"}, "description": "Referenced evidence IDs like iter-001:ev-03"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["title", "motivation", "hypothesis"],
        },
    },
    {
        "name": "warpline_run_build",
        "description": "Run single-process pre-build / JIT compile before multi-rank verification and auto-parse ptxas register/spill stats.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "iter_id": {"type": "string"},
                "command": {"type": "string", "description": "Optional build command (defaults to campaign build_cmd)"},
                "timeout_s": {"type": "integer", "default": 300},
            },
            "required": ["iter_id"],
        },
    },
    {
        "name": "warpline_run_verify",
        "description": "Snapshot code, check Anti-Tamper Eval Guard, run verification with WARPLINE_RESULT_FILE + infra retries, and extract root-cause tracebacks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "iter_id": {"type": "string"},
                "command": {"type": "string", "description": "Shell command to run verification (defaults to campaign verify_cmd)"},
                "retries": {"type": "integer"},
                "timeout_s": {"type": "integer", "default": 240},
            },
            "required": ["iter_id"],
        },
    },
    {
        "name": "warpline_run_bench",
        "description": "Run GPU benchmark with WARPLINE_RESULT_FILE + infra retries, capture GPU telemetry, and evaluate the Gate.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "iter_id": {"type": "string"},
                "command": {"type": "string", "description": "Shell command writing JSON to WARPLINE_RESULT_FILE or stdout (defaults to campaign bench_cmd)"},
                "retries": {"type": "integer"},
                "timeout_s": {"type": "integer", "default": 300},
            },
            "required": ["iter_id"],
        },
    },
    {
        "name": "warpline_run_profile",
        "description": "Run unprivileged `nsys` multi-GPU CUDA profile (per-GPU straggler + launch skew) and attach structured evidence.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "iter_id": {"type": "string"},
                "workload_cmd": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Command argv to profile under nsys (defaults to campaign profile_cmd)",
                },
                "use_cuda_profiler_api": {"type": "boolean", "default": True},
                "keep_rep": {"type": "boolean"},
            },
            "required": ["iter_id"],
        },
    },
    {
        "name": "warpline_decide",
        "description": (
            "Finalize iteration verdict (KEEP, REVERT, BRANCH, BASELINE, INFRA_ERROR, AUTO) with Anti-Tamper enforcement, "
            "pinned Git ref (`refs/warpline/<id>`), automatic rollback on REVERT (preserved on INFRA_ERROR), and distilled takeaway."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "iter_id": {"type": "string"},
                "verdict": {"type": "string", "enum": ["BASELINE", "KEEP", "REVERT", "BRANCH", "INFRA_ERROR", "AUTO"]},
                "reason": {"type": "string"},
                "takeaway": {"type": "string", "description": "1-2 sentence distilled engineering lesson"},
                "revert_target_id": {"type": "string"},
            },
            "required": ["iter_id", "takeaway"],
        },
    },
    {
        "name": "warpline_abort",
        "description": "Abort a stuck active iteration cleanly without polluting code dead-end tombstones.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "iter_id": {"type": "string"},
                "reason": {"type": "string", "default": "Aborted by agent"},
                "infra": {"type": "boolean", "default": False},
            },
            "required": [],
        },
    },
    {
        "name": "warpline_compare",
        "description": "Full-stack A vs B comparison between any two iterations (shape heatmap, nsys/ncu diff, Git diff).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "iter_a": {"type": "string"},
                "iter_b": {"type": "string"},
            },
            "required": ["iter_a", "iter_b"],
        },
    },
    {
        "name": "warpline_add_hint",
        "description": "Record a steering hint or dead-end note into the campaign ledger.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "action": {"type": "string", "enum": ["hint", "fork_directive", "dead_end", "pin_golden"], "default": "hint"},
                "target_iter_id": {"type": "string"},
            },
            "required": ["text"],
        },
    },
]


class WarplineMCPServer:
    """Handles MCP JSON-RPC requests against a repository's WarplineEngine."""

    def __init__(self, repo_root: str | Path, worker_id: str = "mcp-agent"):
        self.engine = WarplineEngine(repo_root, worker_id=worker_id)

    def handle_request(self, req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = req.get("method")
        req_id = req.get("id")
        params = req.get("params") or {}

        # Notifications have no id and require no response
        if req_id is None and method in ("notifications/initialized", "notifications/cancelled"):
            return None

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "warpline", "version": __version__},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS_SCHEMA}
            elif method == "tools/call":
                tool_name = params.get("name", "")
                arguments = params.get("arguments") or {}
                result = self._dispatch_tool(tool_name, arguments)
            else:
                return self._error(req_id, -32601, f"Method not found: {method}")
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return self._error(req_id, -32000, str(exc))

    def _error(self, req_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def _tool_ok(self, payload: Any) -> Dict[str, Any]:
        text = payload if isinstance(payload, str) else json.dumps(payload, indent=2, ensure_ascii=False)
        return {"content": [{"type": "text", "text": text}], "isError": False}

    def _dispatch_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if not self.engine.is_initialized():
            raise RuntimeError(
                f"Warpline is not initialized in {self.engine.repo_root}. Run `warpline init` first."
            )

        handlers: Dict[str, Callable[[Dict[str, Any]], Any]] = {
            "warpline_status": self._t_status,
            "warpline_get_memory": self._t_memory,
            "warpline_start_iteration": self._t_start,
            "warpline_run_build": self._t_build,
            "warpline_run_verify": self._t_verify,
            "warpline_run_bench": self._t_bench,
            "warpline_run_profile": self._t_profile,
            "warpline_decide": self._t_decide,
            "warpline_abort": self._t_abort,
            "warpline_compare": self._t_compare,
            "warpline_add_hint": self._t_hint,
        }
        fn = handlers.get(name)
        if not fn:
            raise ValueError(f"Unknown tool: {name}")
        return self._tool_ok(fn(args))

    def _t_status(self, _: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "state": self.engine.store.get_state(),
            "mainline": self.engine.get_mainline_ids(),
            "tree": self.engine.render_ascii_tree(),
        }

    def _t_memory(self, _: Dict[str, Any]) -> Dict[str, Any]:
        return self.engine.get_agent_memory()

    def _t_start(self, args: Dict[str, Any]) -> Dict[str, Any]:
        rec = self.engine.start_iteration(
            title=args["title"],
            motivation=args["motivation"],
            hypothesis=args["hypothesis"],
            parent_id=args.get("parent_id"),
            evidence_refs=args.get("evidence_refs"),
            tags=args.get("tags"),
        )
        return {"iter_id": rec.iter_id, "parent_id": rec.parent_id, "phase": rec.phase}

    def _t_build(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.engine.run_build(
            args["iter_id"],
            command=args.get("command"),
            timeout_s=args.get("timeout_s", 300),
        )

    def _t_verify(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.engine.run_verify(
            args["iter_id"],
            command=args.get("command"),
            retries=args.get("retries"),
            timeout_s=args.get("timeout_s", 240),
        )

    def _t_bench(self, args: Dict[str, Any]) -> Dict[str, Any]:
        res = self.engine.run_bench(
            args["iter_id"],
            command=args.get("command"),
            retries=args.get("retries"),
            timeout_s=args.get("timeout_s", 300),
        )
        if not res.get("passed"):
            raise RuntimeError(
                f"Benchmark failed ({'INFRA_ERROR: ' + res.get('infra_reason', '') if res.get('infra_error') else 'code/output error'}): "
                f"{res.get('error_excerpt', '')}"
            )
        return res

    def _t_profile(self, args: Dict[str, Any]) -> Dict[str, Any]:
        iid = args["iter_id"]
        ev = self.engine.run_nsys_profile(
            iid,
            workload_cmd=args.get("workload_cmd"),
            use_cuda_profiler_api=args.get("use_cuda_profiler_api", True),
            keep_rep=args.get("keep_rep"),
        )
        if not ev:
            return {"iter_id": iid, "captured": False, "note": "nsys unavailable or profiling failed"}
        return {"iter_id": iid, "captured": True, "evidence_id": ev.evidence_id, "summary": ev.summary}

    def _t_abort(self, args: Dict[str, Any]) -> Dict[str, Any]:
        rec = self.engine.abort_iteration(
            args.get("iter_id"),
            reason=args.get("reason", "Aborted by agent"),
            verdict=Verdict.INFRA_ERROR if args.get("infra") else Verdict.ABORTED,
        )
        return {"iter_id": rec.iter_id, "verdict": rec.verdict, "reason": rec.verdict_reason}

    def _t_decide(self, args: Dict[str, Any]) -> Dict[str, Any]:
        iid = args["iter_id"]
        raw_v = args.get("verdict")
        verdict = None if (not raw_v or raw_v == "AUTO") else Verdict(raw_v)
        rec = self.engine.finish_iteration(
            iid,
            verdict=verdict,
            reason=args.get("reason", ""),
            takeaway=args["takeaway"],
            revert_target_id=args.get("revert_target_id"),
        )
        return {
            "iter_id": rec.iter_id,
            "verdict": rec.verdict,
            "reason": rec.verdict_reason,
            "reverted_to": rec.reverted_to,
            "git_ref": rec.git_ref,
            "tampered": rec.tampered,
        }

    def _t_compare(self, args: Dict[str, Any]) -> Dict[str, Any]:
        cmp = self.engine.compare_iterations(args["iter_a"], args["iter_b"])
        return {
            "overall_ratio": cmp["overall_ratio"],
            "overall_delta_pct": cmp["overall_delta_pct"],
            "shape_diffs": cmp["shape_diffs"],
            "nsys_diff": cmp["nsys_diff"],
            "ncu_diff": cmp["ncu_diff"],
            "diff_stat": cmp["diff_stat"],
            "repro_diff_cmd": cmp["repro_diff_cmd"],
        }

    def _t_hint(self, args: Dict[str, Any]) -> Dict[str, Any]:
        h = self.engine.add_hint(
            text=args["text"],
            action=args.get("action", "hint"),
            target_iter_id=args.get("target_iter_id"),
            author="agent",
        )
        return h.to_dict()

    # ------------------------------------------------------------------
    # Stdio Transport Loop (NDJSON + Content-Length auto-detection)
    # ------------------------------------------------------------------

    def serve_stdio(self, stdin=None, stdout=None) -> None:
        inp = stdin or sys.stdin.buffer
        out = stdout or sys.stdout.buffer

        while True:
            first_line = inp.readline()
            if not first_line:
                break
            stripped = first_line.strip()
            if not stripped:
                continue

            use_content_length = False
            if stripped.lower().startswith(b"content-length:"):
                use_content_length = True
                length = int(stripped.split(b":", 1)[1].strip())
                # Consume remaining headers until empty line
                while True:
                    hdr = inp.readline()
                    if not hdr or hdr in (b"\r\n", b"\n"):
                        break
                body = inp.read(length)
            else:
                body = stripped

            try:
                req = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError:
                continue

            resp = self.handle_request(req)
            if resp is None:
                continue

            encoded = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            if use_content_length:
                header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
                out.write(header + encoded)
            else:
                out.write(encoded + b"\n")
            out.flush()
