"""Multi-shape GPU benchmark & multi-rank `torchrun` straggler aggregation adapter."""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List


def normalize_benchmark_payload(raw: Dict[str, Any], metric_name: str) -> Dict[str, Any]:
    """Normalize single-GPU or multi-rank benchmark JSON into Warpline's canonical structure.

    Supports multi-rank `ranks` arrays (e.g., TP4/TP8 collective communication runs) and
    automatically flags the straggler rank (max latency / min bandwidth).
    """
    out = dict(raw)

    # Multi-rank straggler aggregation (for torchrun / NCCL / PCIe-comm multi-GPU workloads)
    if isinstance(raw.get("ranks"), list) and raw["ranks"]:
        ranks: List[Dict[str, Any]] = raw["ranks"]
        latencies = [float(r["latency_us"]) for r in ranks if "latency_us" in r]
        if latencies:
            max_lat = max(latencies)
            min_lat = min(latencies)
            med_lat = statistics.median(latencies)
            straggler = max(
                (r for r in ranks if "latency_us" in r),
                key=lambda r: float(r["latency_us"]),
            )
            out["rank_summary"] = {
                "world_size": len(ranks),
                "min_latency_us": round(min_lat, 2),
                "median_latency_us": round(med_lat, 2),
                "max_latency_us": round(max_lat, 2),
                "skew_ratio": round(max_lat / max(min_lat, 1e-6), 3),
                "straggler_rank": straggler.get("rank"),
            }

    # Ensure geo_bw_gbps is computed if shapes are provided without a summary scalar
    shapes = out.get("shapes")
    if isinstance(shapes, list) and shapes and metric_name not in out:
        vals = [float(s.get("eff_bw_gbps", s.get("metric", 0))) for s in shapes]
        pos = [v for v in vals if v > 0]
        if pos:
            out[metric_name] = round(math.exp(sum(math.log(v) for v in pos) / len(pos)), 2)

    return out
