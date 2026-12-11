"""Anti-Tamper evaluation harness guard & non-root GPU hardware telemetry snapshot."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_protected_files(repo_root: Path, relpaths: Sequence[str]) -> Dict[str, str]:
    """Compute immutable SHA-256 digests of protected evaluation files at init time."""
    digests: Dict[str, str] = {}
    root = Path(repo_root).resolve()
    for rel in relpaths:
        norm = str(Path(rel))
        full = (root / norm).resolve()
        if not full.exists():
            raise FileNotFoundError(f"Protected eval file not found: {rel}")
        digests[norm] = sha256_file(full)
    return digests


def check_eval_tampering(
    work_root: Path,
    expected_digests: Dict[str, str],
) -> Tuple[bool, List[Dict[str, Any]]]:
    """Verify protected eval scripts have not been altered or deleted by the agent.

    Returns (is_tampered, details).
    """
    if not expected_digests:
        return False, []

    root = Path(work_root).resolve()
    violations: List[Dict[str, Any]] = []
    for rel, expected_sha in expected_digests.items():
        full = root / rel
        if not full.exists():
            violations.append(
                {
                    "file": rel,
                    "status": "MISSING",
                    "expected_sha": expected_sha[:12],
                    "actual_sha": None,
                }
            )
            continue
        actual_sha = sha256_file(full)
        if actual_sha != expected_sha:
            violations.append(
                {
                    "file": rel,
                    "status": "MODIFIED",
                    "expected_sha": expected_sha[:12],
                    "actual_sha": actual_sha[:12],
                }
            )
    return bool(violations), violations


def capture_hardware_snapshot() -> Dict[str, Any]:
    """Capture non-root GPU telemetry (clocks, temp, VRAM, util) via `nvidia-smi` if present."""
    snap: Dict[str, Any] = {
        "host": os.uname().nodename,
        "user": os.environ.get("USER", "unknown"),
        "uid": os.getuid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
        "gpus": [],
    }
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return snap

    query = (
        "index,name,driver_version,clocks.current.sm,clocks.current.memory,"
        "temperature.gpu,memory.used,memory.total,utilization.gpu"
    )
    proc = subprocess.run(
        [nvsmi, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if proc.returncode != 0:
        return snap

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed_indices = None
    if visible and visible.strip():
        try:
            allowed_indices = {int(x.strip()) for x in visible.split(",") if x.strip().isdigit()}
        except ValueError:
            allowed_indices = None

    gpus: List[Dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        if allowed_indices is not None and idx not in allowed_indices:
            continue
        gpus.append(
            {
                "index": idx,
                "name": parts[1],
                "driver": parts[2],
                "sm_clock_mhz": _safe_int(parts[3]),
                "mem_clock_mhz": _safe_int(parts[4]),
                "temp_c": _safe_int(parts[5]),
                "mem_used_mib": _safe_int(parts[6]),
                "mem_total_mib": _safe_int(parts[7]),
                "util_pct": _safe_int(parts[8]),
            }
        )
    snap["gpus"] = gpus
    return snap


def _safe_int(val: str) -> Any:
    try:
        return int(float(val))
    except ValueError:
        return None
