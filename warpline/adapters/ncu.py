"""Nsight Compute (`ncu --csv`) adapter: Roofline, Occupancy, Registers, L2 & Spills."""

from __future__ import annotations

import csv
import io
from typing import Any, Dict, Optional


METRIC_ALIASES = {
    "sm_throughput_pct": (
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "Compute (SM) Throughput",
    ),
    "dram_throughput_pct": (
        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
        "Memory Throughput",
    ),
    "l2_hit_rate_pct": (
        "lts__t_sector_hit_rate.pct",
        "L2 Cache Hit Rate",
    ),
    "achieved_occupancy_pct": (
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "Achieved Occupancy",
    ),
    "registers_per_thread": (
        "launch__registers_per_thread",
        "Registers Per Thread",
    ),
    "local_spill_stores": (
        "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
        "Local Memory Spill Stores",
    ),
    "duration_us": (
        "gpu__time_duration.sum",
        "Duration",
    ),
}


def _to_float(val: str) -> Optional[float]:
    cleaned = val.strip().replace(",", "").replace("%", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def classify_roofline(sm_pct: Optional[float], dram_pct: Optional[float]) -> str:
    if sm_pct is None and dram_pct is None:
        return "Unknown"
    sm = sm_pct or 0.0
    dram = dram_pct or 0.0
    if dram >= 60.0 and dram > sm * 1.15:
        return "Memory-Bound"
    if sm >= 60.0 and sm > dram * 1.15:
        return "Compute-Bound"
    if max(sm, dram) < 35.0:
        return "Latency / Occupancy-Bound"
    return "Balanced (Compute + Memory)"


def parse_ncu_csv(csv_text: str) -> Dict[str, Any]:
    """Parse `ncu --csv` output into structured hardware counters and roofline regime."""
    lines = [ln for ln in csv_text.splitlines() if ln.strip() and not ln.startswith("==PROF==")]
    header_idx = None
    for i, ln in enumerate(lines):
        if "Metric Name" in ln and "Metric Value" in ln:
            header_idx = i
            break
    if header_idx is None:
        return {"kernel_name": None, "metrics": {}, "regime": "Unknown"}

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    kernel_name: Optional[str] = None
    extracted: Dict[str, float] = {}

    for row in reader:
        if not kernel_name and row.get("Kernel Name"):
            kernel_name = row["Kernel Name"].strip().strip('"')
        mname = (row.get("Metric Name") or "").strip().strip('"')
        mval = _to_float(row.get("Metric Value") or "")
        munit = (row.get("Metric Unit") or "").strip().lower()
        if mval is None:
            continue
        for key, aliases in METRIC_ALIASES.items():
            if any(a.lower() in mname.lower() for a in aliases):
                if key == "duration_us" and munit == "ns":
                    mval = mval / 1000.0
                elif key == "duration_us" and munit == "ms":
                    mval = mval * 1000.0
                extracted[key] = round(mval, 2)

    regime = classify_roofline(
        extracted.get("sm_throughput_pct"),
        extracted.get("dram_throughput_pct"),
    )
    return {
        "kernel_name": kernel_name,
        "metrics": extracted,
        "regime": regime,
    }


def summarize_ncu(parsed: Dict[str, Any]) -> str:
    m = parsed.get("metrics", {})
    if not m:
        return "No Nsight Compute metrics parsed."
    bits = [f"Regime={parsed.get('regime', 'Unknown')}"]
    if "dram_throughput_pct" in m:
        bits.append(f"DRAM={m['dram_throughput_pct']:.1f}%")
    if "sm_throughput_pct" in m:
        bits.append(f"SM={m['sm_throughput_pct']:.1f}%")
    if "achieved_occupancy_pct" in m:
        bits.append(f"Occ={m['achieved_occupancy_pct']:.1f}%")
    if "l2_hit_rate_pct" in m:
        bits.append(f"L2Hit={m['l2_hit_rate_pct']:.1f}%")
    if "registers_per_thread" in m:
        bits.append(f"Regs={int(m['registers_per_thread'])}")
    if m.get("local_spill_stores", 0) > 0:
        bits.append(f"SpillStores={int(m['local_spill_stores'])}")
    return " | ".join(bits)
