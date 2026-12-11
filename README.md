# Warpline

**Git-Native Experiment DAG, GPU Profiler Evidence Ledger, Anti-Tamper Gate & MCP Server for AI Infra Coding Agents.**

When GPU / AI Infra engineers hand a complex, multi-iteration optimization task (CUDA/Triton kernels, NCCL/PCIe collectives, vLLM/SGLang serving, compiler tuning) to a coding agent (Claude Code, Codex, Cursor, or an autonomous overnight RSI loop), chat logs hide the engineering story and `git reset` destroys failed hypotheses.

**Warpline** turns agentic optimization into an auditable, visual, zero-infrastructure scientific ledger — built specifically for GPU/AI Infra engineers, with **zero external databases and zero root/sudo requirements**.

---

## Why Warpline?

- **Two-Layer Trace Architecture**:
  - **L2 Primary View (Experiment DAG)**: `Motivation → Hypothesis → Evidence → Git Diff → Gate Verdict → Takeaway / Rollback`.
  - **L1 Folded Layer**: Raw shell commands, exit codes, durations, stdout/stderr tails, and GPU hardware telemetry.
- **Git-Native & Preserves Dead-Ends**: Every attempt is committed and pinned to `refs/warpline/iter-XXX` *before* evaluation or rollback. Failed hypotheses remain forever diffable (`warpline diff iter-001 iter-005`).
- **Anti-Tamper Eval Harness Guard**: Protects `verify.py` / `bench.py` via immutable SHA-256 digests (`--protect`). If an agent tries to reward-hack by loosening test tolerances, Warpline flags `TAMPERED`, hard-blocks `KEEP`, and auto-reverts.
- **GPU-Native Evidence Adapters**: First-class parsers for unprivileged `nsys` (`cuda_gpu_kern_sum`, `cuda_api_sum`, `cuda_gpu_mem_time_sum`), `ncu` (Roofline regime, occupancy, DRAM/SM %, registers, spills), `ptxas`, and multi-shape / multi-rank `torchrun` straggler benchmarks.
- **Zero-Friction Single-User UX via Built-In MCP Server**: Drop into Claude Code, Codex, Cursor, or T3 Code with 1 command (`warpline mcp-config`).
- **Multi-GPU & Cluster Ready Core**: Write side uses lock-free sharded append-only JSONL logs (`.warpline/events/<worker>.jsonl`, NFS/Slurm safe); read side materializes into local SQLite WAL + FTS5; Git backend includes `worktree` isolation primitives for parallel multi-GPU tree search.
- **Craft-Level Live Studio UI**: Real-time SSE updates, Interactive DAG (search + Hide Reverts), **Full-Stack A vs B Comparison** (shape heatmap + profiler diff + Git diff), **Pareto & Shape Champion Matrix**, and **Human-in-the-Loop Steering Hints** fed straight back into the agent's Anti-Loop Memory.

---

## 2-Minute Quickstart

```bash
# 1. Install (zero third-party runtime dependencies, works in any conda/venv without root)
pip install -e .

# 2. Initialize in your GPU project (uses .git/info/exclude; never mutates .gitignore)
warpline init \
  --name "L40S Fused Kernel / Collective RSI" \
  --goal "Maximize geo-mean bandwidth (GB/s) with strict BF16 accuracy" \
  --protect verify.py --protect bench.py \
  --verify-cmd "python verify.py" \
  --bench-cmd "python bench.py" \
  --retries 2

# 3. Run a full iteration cycle in one command (start -> build -> verify -> bench -> profile -> gate)
warpline run \
  --title "Baseline stock kernel" \
  --motivation "Establish verified multi-shape baseline" \
  --hypothesis "Reference throughput & multi-GPU nsys profile" \
  --verdict BASELINE --profile

# 4. Print MCP config for Claude Code / Codex / Cursor / T3 Code
warpline mcp-config

# 5. Launch live Warpline Studio UI (locally or tunneled from a remote GPU box)
warpline ui --port 8765
# Or view a remote GPU server directly in your local browser:
warpline ui --ssh gpu-server:~/my-kernel-repo --port 8765
```

## Core CLI Commands

```bash
warpline run --title ... --motivation ... --hypothesis ...  # One-shot full iteration cycle
warpline retry iter-003             # Restore patch from refs/warpline/iter-003 & re-run
warpline abort --reason "..."       # Cleanly close a stuck active iteration
warpline protect --refresh          # Refresh SHA-256 eval digests after harness fixes
warpline tree                       # ASCII Experiment DAG + mainline frontier
warpline show iter-004 --diff       # Inspect motivation, profile evidence, and code diff
warpline artifact artifacts/iter-004/verify.log  # View full raw artifact logs
warpline compare iter-001 iter-005  # Side-by-side shape delta + multi-GPU nsys/ncu diff
warpline diff iter-001 iter-005     # Git diff between any two pinned refs (including reverts)
warpline memory                     # Print Anti-Loop Agent Memory briefing
warpline hint "Try float4 loads"    # Inject a live human steering hint
warpline search "occupancy"         # FTS5 full-text search across iterations & profiles
warpline report --out REPORT.md     # Export PR-ready Engineering Post-Mortem
```

## Architecture

See [docs/architecture.md](docs/architecture.md) for the 4-layer architecture and multi-GPU Worktree/Slurm extension design.

## License

Apache-2.0 — see [LICENSE](LICENSE).
