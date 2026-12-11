"""Core data schema for Warpline's sharded event-log and Experiment DAG."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class Phase(str, Enum):
    INIT = "INIT"
    HYPOTHESIZING = "HYPOTHESIZING"
    IMPLEMENTING = "IMPLEMENTING"
    BUILDING = "BUILDING"
    VERIFYING = "VERIFYING"
    BENCHMARKING = "BENCHMARKING"
    PROFILING = "PROFILING"
    DECIDED = "DECIDED"


class Verdict(str, Enum):
    PENDING = "PENDING"
    BASELINE = "BASELINE"
    KEEP = "KEEP"
    REVERT = "REVERT"
    BRANCH = "BRANCH"
    TAMPERED = "TAMPERED"
    FAILED = "FAILED"
    INFRA_ERROR = "INFRA_ERROR"
    ABORTED = "ABORTED"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class GateConfig:
    """Declarative multi-metric decision policy."""

    require_verify_pass: bool = True
    block_on_tamper: bool = True
    min_speedup_vs_parent: float = 1.015
    min_shape_ratio: float = 0.88
    max_vram_delta_pct: Optional[float] = None
    noise_deadband_pct: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GateConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class CampaignConfig:
    """Campaign configuration persisted in `.warpline/campaign.json`."""

    project_name: str
    goal: str
    primary_metric_name: str = "geo_bw_gbps"
    primary_metric_unit: str = "GB/s"
    higher_is_better: bool = True
    protected_files: Dict[str, str] = field(default_factory=dict)  # relpath -> sha256
    gate: Dict[str, Any] = field(default_factory=lambda: GateConfig().to_dict())
    environment: Dict[str, Any] = field(default_factory=dict)
    default_env: Dict[str, str] = field(default_factory=dict)
    build_cmd: Optional[str] = None
    verify_cmd: Optional[str] = None
    bench_cmd: Optional[str] = None
    profile_cmd: Optional[str] = None
    default_retries: int = 1
    keep_nsys_rep: bool = False
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CampaignConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class ExecStep:
    """L1 raw execution trace entry (folded by default in human UI)."""

    step_index: int
    timestamp: str
    kind: str  # build | verify | bench | profile | shell | git
    command: str
    exit_code: int
    duration_ms: float
    stdout_tail: str = ""
    stderr_tail: str = ""
    error_excerpt: str = ""
    infra_error: bool = False
    artifact_relpath: Optional[str] = None


@dataclass
class EvidenceItem:
    """L2 structured GPU/Infra evidence anchor (nsys, ncu, ptxas, bench, verify, hw)."""

    evidence_id: str
    kind: str  # nsys | ncu | ptxas | benchmark | verify | hardware | note
    title: str
    summary: str
    artifact_relpath: Optional[str] = None
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HumanHint:
    """Human-in-the-loop steering hint injected via CLI, MCP, or Studio UI."""

    hint_id: str
    timestamp: str
    author: str
    text: str
    target_iter_id: Optional[str] = None
    action: str = "hint"  # hint | fork_directive | dead_end | pin_golden
    active: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HumanHint":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class IterationRecord:
    """Materialized L2 node in the Warpline Experiment DAG."""

    iter_id: str
    seq: int
    parent_id: Optional[str]
    worker_id: str
    title: str
    motivation: str
    hypothesis: str
    evidence_refs: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    # State & Lifecycle
    phase: str = Phase.HYPOTHESIZING.value
    phase_history: List[Dict[str, Any]] = field(default_factory=list)
    started_at: str = field(default_factory=utc_now_iso)
    finished_at: Optional[str] = None
    duration_s: Optional[float] = None

    # Git Lineage (supports both in-place & parallel worktree workers)
    base_commit: Optional[str] = None
    commit_sha: Optional[str] = None
    git_ref: Optional[str] = None
    worktree_path: Optional[str] = None
    diff_stat: str = ""
    diff_text: str = ""

    # Integrity & Hardware Telemetry
    tampered: bool = False
    tamper_details: List[Dict[str, Any]] = field(default_factory=list)
    hardware: Dict[str, Any] = field(default_factory=dict)

    # Verification & Quantitative Metrics
    verify_passed: Optional[bool] = None
    verify_summary: str = ""
    primary_metric_name: str = ""
    primary_metric_unit: str = ""
    primary_metric_value: Optional[float] = None
    primary_metric_higher_is_better: bool = True
    speedup_vs_parent: Optional[float] = None
    speedup_vs_baseline: Optional[float] = None
    peak_vram_mb: Optional[float] = None
    metrics_detail: Dict[str, Any] = field(default_factory=dict)

    # Structured Evidences & Folded L1 Trace
    evidences: List[Dict[str, Any]] = field(default_factory=list)
    exec_trace: List[Dict[str, Any]] = field(default_factory=list)

    # Decision, Rollback & Learning
    verdict: str = Verdict.PENDING.value
    verdict_reason: str = ""
    failure_kind: Optional[str] = None
    reverted_to: Optional[str] = None
    takeaway: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IterationRecord":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)
