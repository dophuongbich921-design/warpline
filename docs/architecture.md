# Warpline Architecture

Warpline is a **Local-First, Git-Native Experiment DAG & GPU Profiler Evidence Ledger** built specifically for **GPU / AI Infra** iterative engineering (CUDA/Triton kernels, collective communication, vLLM/SGLang serving, compiler/graph optimization).

## Core Design Principles

1. **Zero-Infra, Zero-Root**: Pure Python stdlib + Git + SQLite (WAL/FTS5). No Postgres, Docker, Redis, or root/sudo privileges required. Works inside any Conda/venv on single workstations, SSH GPU boxes, or Slurm clusters.
2. **Kernel vs. Driver Separation**:
   - **Single-user experience first**: Claude Code, Codex, Cursor, or T3 Code acts as the driver via Warpline's built-in **stdio MCP Server** or CLI wrapper (`warpline exec`).
   - **Multi-GPU / overnight search ready**: The storage and Git layers are designed from day one for concurrent multi-worker exploration without refactoring.
3. **Two-Layer Observability**:
   - **L2 (Primary Human View)**: Semantic Iteration DAG (`Motivation → Hypothesis → Evidence → Diff → Gate Verdict → Takeaway / Rollback`).
   - **L1 (Folded Audit Layer)**: Exact shell commands, exit codes, durations, stdout/stderr tails, and hardware telemetry.

## 4-Layer Architecture

```text
Layer 4 | Studio UI & Reports   : Live Web Studio (SSE, DAG, A-vs-B Full Diff, Pareto Matrix, Human Steering) + CLI + PR Post-Mortem
Layer 3 | Pluggable Drivers     : [Single-User] Native stdio MCP Server + CLI Wrapper   |   [Future Multi-GPU] Worktree Tree-Search Runner
Layer 2 | GPU Evidence & Gates  : nsys / ncu / ptxas / Multi-Rank Bench Adapters + Anti-Tamper Eval Guard + Multi-Metric Gate DSL
Layer 1 | Multi-Worker Core     : Sharded Append-Only Event Log + Local SQLite WAL/FTS5 Index + Git Refs/Worktrees + Artifact Store
```

## Multi-GPU & Cluster Extension Seams (Built Into Core)

- **Lock-Free Sharded Event Log (`.warpline/events/<worker_id>.jsonl`)**: Every worker appends only to its own JSONL shard, avoiding SQLite-over-NFS lock corruption on Slurm/Lustre clusters.
- **Incremental Materialized Index (`.warpline/index.sqlite`)**: Reads and full-text searches (FTS5) run against a local SQLite WAL database automatically synchronized from event shards.
- **Git Ref & Worktree Primitives**: Every attempt is committed and pinned to `refs/warpline/<iter_id>` before evaluation or rollback. `GitBackend.create_worker_worktree()` allows parallel workers on GPU 0..N to explore branches concurrently while converging into the same DAG.
- **Multi-Rank Evidence Aggregation**: Benchmark adapter natively accepts per-rank telemetry from `torchrun` to surface min/median/max and identify straggler ranks.
- **Anti-Tamper Eval Guard**: Protects evaluation harnesses (`verify.py`, `bench.py`) via immutable SHA-256 digests recorded at `warpline init --protect ...`, hard-blocking `KEEP` on tampered runs.
- **Closed-Loop Memory Synthesizer**: Compresses winning mainline, per-shape Pareto champions, active human hints, and rejected dead-end tombstones into a token-budgeted briefing (`warpline memory` / MCP `warpline_get_memory`) to eliminate agent loops.
