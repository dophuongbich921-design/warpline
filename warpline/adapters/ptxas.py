"""PTXAS compiler resource output parser (`nvcc -Xptxas -v` / Triton verbose compile)."""

from __future__ import annotations

import re
from typing import Any, Dict, List


_RE_ENTRY = re.compile(r"Compiling entry function '([^']+)'")
_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_SMEM = re.compile(r"(\d+)\s+bytes\s+smem")
_RE_SPILL = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")


def parse_ptxas_log(log_text: str) -> Dict[str, Any]:
    kernels: List[Dict[str, Any]] = []
    current: Dict[str, Any] = {}

    for line in log_text.splitlines():
        m_entry = _RE_ENTRY.search(line)
        if m_entry:
            if current.get("name"):
                kernels.append(current)
            current = {"name": m_entry.group(1), "registers": None, "smem_bytes": 0, "spill_stores": 0, "spill_loads": 0}
            continue
        if not current:
            continue
        m_reg = _RE_REGS.search(line)
        if m_reg:
            current["registers"] = int(m_reg.group(1))
        m_smem = _RE_SMEM.search(line)
        if m_smem:
            current["smem_bytes"] = int(m_smem.group(1))
        m_spill = _RE_SPILL.search(line)
        if m_spill:
            current["spill_stores"] = int(m_spill.group(1))
            current["spill_loads"] = int(m_spill.group(2))

    if current.get("name"):
        kernels.append(current)

    max_regs = max((k["registers"] for k in kernels if k["registers"] is not None), default=None)
    total_spills = sum((k["spill_stores"] + k["spill_loads"]) for k in kernels)
    return {
        "kernels": kernels,
        "max_registers": max_regs,
        "total_spill_bytes": total_spills,
    }


def summarize_ptxas(parsed: Dict[str, Any]) -> str:
    ks = parsed.get("kernels", [])
    if not ks:
        return "No ptxas resource lines found."
    top = ks[0]
    spill = parsed.get("total_spill_bytes", 0)
    return (
        f"{len(ks)} kernel(s); `{top['name']}` uses {top['registers']} regs, "
        f"{top['smem_bytes']} B smem, {spill} B total spills"
    )
