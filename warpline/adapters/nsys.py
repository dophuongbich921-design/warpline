"""Nsight Systems (`nsys stats` + multi-GPU SQLite) adapter: kernels, API, Memcpy & launch skew."""

from __future__ import annotations

import csv
import io
import re
import sqlite3
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Matches rank-specialized trailing template arg like ", (int)3>" or ", 3>"
_RE_RANK_TEMPLATE = re.compile(r",\s*(?:\(int\))?\d+\s*>")
_RE_FUNC_ARGS = re.compile(r"\([^()]*\)\s*$")
_RE_LEADING_VOID = re.compile(r"^void\s+")


def _clean_kernel_name(raw_name: str, max_len: int = 86) -> str:
    """Shorten verbose C++ demangled kernel names while preserving key template/rank info."""
    name = raw_name.strip().strip('"')
    name = _RE_LEADING_VOID.sub("", name)
    if "at::native::" in name:
        idx = name.find("at::native::")
        short = name[idx:]
        paren = short.find("(")
        if paren != -1:
            short = short[:paren]
        name = short
    else:
        # Drop verbose function parameter list `(pcie_comm::...::KernelParams)` first
        # so the template arguments stay visible instead of getting truncated off.
        name = _RE_FUNC_ARGS.sub("", name)
        # Keep last 2 namespace segments + kernel name (e.g., `reduce_scatter::detail::kernel<...>`)
        tmpl_idx = name.find("<")
        prefix = name[:tmpl_idx] if tmpl_idx != -1 else name
        suffix = name[tmpl_idx:] if tmpl_idx != -1 else ""
        parts = prefix.split("::")
        if len(parts) > 2:
            prefix = "::".join(parts[-2:])
        name = f"{prefix}{suffix}"
    name = name.replace("__nv_bfloat16", "bf16").replace("nv_bfloat16", "bf16")
    if len(name) > max_len:
        name = name[: max_len - 3] + "..."
    return name


def _normalize_kernel_family(raw_name: str) -> str:
    """Group rank-templated multi-GPU kernel instantiations into one logical kernel family."""
    cleaned = _clean_kernel_name(raw_name, max_len=140)
    return _RE_RANK_TEMPLATE.sub(", rank>", cleaned)


def _extract_csv_rows(csv_text: str, required_cols: tuple[str, ...]) -> List[Dict[str, str]]:
    lines = [ln for ln in csv_text.splitlines() if ln.strip()]
    header_idx = None
    for i, ln in enumerate(lines):
        if all(col in ln for col in required_cols):
            header_idx = i
            break
    if header_idx is None:
        return []
    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    return [row for row in reader if row]


def parse_nsys_kern_sum(csv_text: str, top_k: int = 8) -> Dict[str, Any]:
    rows = _extract_csv_rows(csv_text, ("Time (%)", "Total Time", "Name"))
    kernels: List[Dict[str, Any]] = []
    family_map: Dict[str, Dict[str, Any]] = {}
    total_ns = 0.0
    total_instances = 0

    for row in rows:
        name = row.get("Name")
        if not name:
            continue
        try:
            pct = float(row.get("Time (%)", "0").strip())
            tot_ns = float(row.get("Total Time (ns)", "0").strip())
            inst = int(float(row.get("Instances", "0").strip()))
            avg_ns = float(row.get("Avg (ns)", "0").strip())
            med_ns = float(row.get("Med (ns)", "0").strip())
            min_ns = float(row.get("Min (ns)", "0").strip()) if row.get("Min (ns)") else avg_ns
            max_ns = float(row.get("Max (ns)", "0").strip()) if row.get("Max (ns)") else avg_ns
        except ValueError:
            continue
        total_ns += tot_ns
        total_instances += inst
        clean = _clean_kernel_name(name)
        entry = {
            "name": clean,
            "raw_name": name.strip(),
            "time_pct": round(pct, 2),
            "total_us": round(tot_ns / 1000.0, 2),
            "instances": inst,
            "avg_us": round(avg_ns / 1000.0, 2),
            "med_us": round(med_ns / 1000.0, 2),
            "min_us": round(min_ns / 1000.0, 2),
            "max_us": round(max_ns / 1000.0, 2),
        }
        kernels.append(entry)

        fam = _normalize_kernel_family(name)
        f = family_map.setdefault(
            fam,
            {
                "name": fam,
                "total_ns": 0.0,
                "instances": 0,
                "variants": 0,
                "avgs_us": [],
                "meds_us": [],
                "mins_us": [],
                "maxs_us": [],
            },
        )
        f["total_ns"] += tot_ns
        f["instances"] += inst
        f["variants"] += 1
        f["avgs_us"].append(avg_ns / 1000.0)
        f["meds_us"].append(med_ns / 1000.0)
        f["mins_us"].append(min_ns / 1000.0)
        f["maxs_us"].append(max_ns / 1000.0)

    kernels.sort(key=lambda k: k["total_us"], reverse=True)

    families: List[Dict[str, Any]] = []
    for fam in family_map.values():
        pct = (fam["total_ns"] / total_ns * 100.0) if total_ns > 0 else 0.0
        min_avg = min(fam["avgs_us"]) if fam["avgs_us"] else 0.0
        max_avg = max(fam["avgs_us"]) if fam["avgs_us"] else 0.0
        families.append(
            {
                "name": fam["name"],
                "time_pct": round(pct, 2),
                "total_us": round(fam["total_ns"] / 1000.0, 2),
                "instances": fam["instances"],
                "variants": fam["variants"],
                "med_us": round(statistics.median(fam["meds_us"]), 2) if fam["meds_us"] else 0.0,
                "avg_us": round(statistics.mean(fam["avgs_us"]), 2) if fam["avgs_us"] else 0.0,
                "min_us": round(min(fam["mins_us"]), 2) if fam["mins_us"] else 0.0,
                "max_us": round(max(fam["maxs_us"]), 2) if fam["maxs_us"] else 0.0,
                "variant_skew_ratio": round(max_avg / max(min_avg, 1e-6), 3) if fam["variants"] > 1 else 1.0,
            }
        )
    families.sort(key=lambda x: x["total_us"], reverse=True)

    return {
        "kernels": kernels[:top_k],
        "kernel_families": families[:top_k],
        "total_gpu_time_us": round(total_ns / 1000.0, 2),
        "total_instances": total_instances,
        "unique_kernels": len(kernels),
        "logical_kernels": len(families),
    }


def parse_nsys_sqlite(sqlite_path: str | Path, top_k: int = 8) -> Optional[Dict[str, Any]]:
    """Multi-GPU aware Nsight Systems parser reading `CUPTI_ACTIVITY_KIND_KERNEL` directly.

    Groups rank-templated instantiations into logical kernel families, computes per-GPU
    median/avg/max & straggler skew, and measures cross-GPU launch skew + effective
    collective wall-time (`max(end) - min(start)`) per wave.
    """
    db = Path(sqlite_path)
    if not db.exists():
        return None
    try:
        conn = sqlite3.connect(str(db))
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables or "StringIds" not in tables:
            conn.close()
            return None
        cols = {
            r[1] for r in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)").fetchall()
        }
        name_col = "demangledName" if "demangledName" in cols else ("shortName" if "shortName" in cols else None)
        if not name_col or not {"start", "end", "deviceId"}.issubset(cols):
            conn.close()
            return None

        rows = conn.execute(
            f"""
            SELECT k.deviceId, k.start, k.end, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.{name_col} = s.id
            ORDER BY k.start ASC
            """
        ).fetchall()
        conn.close()
    except Exception:
        return None

    if not rows:
        return None

    # Group events by logical kernel family -> deviceId -> list[(start_ns, end_ns, dur_ns)]
    by_family: Dict[str, Dict[int, List[Tuple[int, int, int]]]] = {}
    all_devices = set()
    total_ns = 0
    total_instances = 0

    for dev_id, start_ns, end_ns, raw_name in rows:
        dur_ns = max(0, int(end_ns) - int(start_ns))
        fam = _normalize_kernel_family(str(raw_name))
        dev = int(dev_id)
        all_devices.add(dev)
        by_family.setdefault(fam, {}).setdefault(dev, []).append((int(start_ns), int(end_ns), dur_ns))
        total_ns += dur_ns
        total_instances += 1

    families: List[Dict[str, Any]] = []
    for fam_name, dev_map in by_family.items():
        fam_total_ns = 0
        fam_instances = 0
        all_durs_us: List[float] = []
        per_gpu: List[Dict[str, Any]] = []

        for dev in sorted(dev_map.keys()):
            evs = dev_map[dev]
            durs_us = [d / 1000.0 for _, _, d in evs]
            dev_tot_ns = sum(d for _, _, d in evs)
            fam_total_ns += dev_tot_ns
            fam_instances += len(evs)
            all_durs_us.extend(durs_us)
            per_gpu.append(
                {
                    "device_id": dev,
                    "instances": len(evs),
                    "med_us": round(statistics.median(durs_us), 2),
                    "avg_us": round(statistics.mean(durs_us), 2),
                    "min_us": round(min(durs_us), 2),
                    "max_us": round(max(durs_us), 2),
                    "total_us": round(dev_tot_ns / 1000.0, 2),
                }
            )

        gpu_count = len(per_gpu)
        straggler = max(per_gpu, key=lambda g: g["avg_us"])
        fastest = min(per_gpu, key=lambda g: g["avg_us"])
        avg_skew = round(straggler["avg_us"] / max(fastest["avg_us"], 1e-6), 3) if gpu_count > 1 else 1.0
        med_max = max(g["med_us"] for g in per_gpu)
        med_min = min(g["med_us"] for g in per_gpu)
        med_skew = round(med_max / max(med_min, 1e-6), 3) if gpu_count > 1 else 1.0

        # Cross-GPU wave alignment: align k-th launch on every GPU to compute launch skew & wall time
        launch_skew_med_us: Optional[float] = None
        launch_skew_max_us: Optional[float] = None
        effective_wall_med_us: Optional[float] = None
        effective_wall_avg_us: Optional[float] = None
        if gpu_count > 1:
            counts = {len(dev_map[d]) for d in dev_map}
            if len(counts) == 1:
                waves = next(iter(counts))
                skews_us: List[float] = []
                walls_us: List[float] = []
                sorted_per_dev = [sorted(dev_map[d], key=lambda x: x[0]) for d in sorted(dev_map)]
                for w in range(waves):
                    starts = [sorted_per_dev[g][w][0] for g in range(gpu_count)]
                    ends = [sorted_per_dev[g][w][1] for g in range(gpu_count)]
                    skews_us.append((max(starts) - min(starts)) / 1000.0)
                    walls_us.append((max(ends) - min(starts)) / 1000.0)
                if skews_us:
                    launch_skew_med_us = round(statistics.median(skews_us), 2)
                    launch_skew_max_us = round(max(skews_us), 2)
                    effective_wall_med_us = round(statistics.median(walls_us), 2)
                    effective_wall_avg_us = round(statistics.mean(walls_us), 2)

        pct = (fam_total_ns / total_ns * 100.0) if total_ns > 0 else 0.0
        families.append(
            {
                "name": fam_name,
                "time_pct": round(pct, 2),
                "total_us": round(fam_total_ns / 1000.0, 2),
                "instances": fam_instances,
                "gpu_count": gpu_count,
                "med_us": round(statistics.median(all_durs_us), 2),
                "avg_us": round(statistics.mean(all_durs_us), 2),
                "min_us": round(min(all_durs_us), 2),
                "max_us": round(max(all_durs_us), 2),
                "straggler_gpu": straggler["device_id"],
                "avg_skew_ratio": avg_skew,
                "med_skew_ratio": med_skew,
                "launch_skew_med_us": launch_skew_med_us,
                "launch_skew_max_us": launch_skew_max_us,
                "effective_wall_med_us": effective_wall_med_us,
                "effective_wall_avg_us": effective_wall_avg_us,
                "per_gpu": per_gpu,
            }
        )

    families.sort(key=lambda f: f["total_us"], reverse=True)
    top = families[0]
    gpu_count_total = len(all_devices)
    return {
        "multi_gpu": gpu_count_total > 1,
        "gpu_count": gpu_count_total,
        "logical_kernels": len(families),
        "unique_kernels": len(families),
        "total_instances": total_instances,
        "total_gpu_time_us": round(total_ns / 1000.0, 2),
        "per_gpu_avg_total_us": round((total_ns / max(gpu_count_total, 1)) / 1000.0, 2),
        "kernel_families": families[:top_k],
        "kernels": [
            {
                "name": f["name"],
                "raw_name": f["name"],
                "time_pct": f["time_pct"],
                "total_us": f["total_us"],
                "instances": f["instances"],
                "avg_us": f["avg_us"],
                "med_us": f["med_us"],
                "min_us": f["min_us"],
                "max_us": f["max_us"],
            }
            for f in families[:top_k]
        ],
        "top_multi_gpu": {
            "name": top["name"],
            "time_pct": top["time_pct"],
            "gpu_count": top["gpu_count"],
            "med_us": top["med_us"],
            "avg_us": top["avg_us"],
            "max_us": top["max_us"],
            "straggler_gpu": top["straggler_gpu"],
            "avg_skew_ratio": top["avg_skew_ratio"],
            "launch_skew_med_us": top["launch_skew_med_us"],
            "effective_wall_med_us": top["effective_wall_med_us"],
            "per_gpu": top["per_gpu"],
        },
    }


def parse_nsys_api_sum(csv_text: str, top_k: int = 5) -> Dict[str, Any]:
    rows = _extract_csv_rows(csv_text, ("Time (%)", "Total Time", "Name"))
    apis: List[Dict[str, Any]] = []
    sync_us = 0.0
    launch_us = 0.0
    for row in rows:
        name = (row.get("Name") or "").strip()
        if not name:
            continue
        try:
            tot_ns = float(row.get("Total Time (ns)", "0").strip())
            calls = int(float(row.get("Num Calls", "0").strip()))
            avg_ns = float(row.get("Avg (ns)", "0").strip())
            pct = float(row.get("Time (%)", "0").strip())
        except ValueError:
            continue
        tot_us = tot_ns / 1000.0
        if "Synchronize" in name:
            sync_us += tot_us
        if "Launch" in name:
            launch_us += tot_us
        apis.append(
            {
                "name": name,
                "time_pct": round(pct, 2),
                "calls": calls,
                "total_us": round(tot_us, 2),
                "avg_us": round(avg_ns / 1000.0, 2),
            }
        )
    apis.sort(key=lambda x: x["total_us"], reverse=True)
    return {
        "apis": apis[:top_k],
        "sync_api_us": round(sync_us, 2),
        "launch_api_us": round(launch_us, 2),
    }


def parse_nsys_mem_sum(csv_text: str) -> Dict[str, Any]:
    rows = _extract_csv_rows(csv_text, ("Time (%)", "Total Time", "Operation"))
    ops: List[Dict[str, Any]] = []
    total_us = 0.0
    for row in rows:
        op = (row.get("Operation") or "").strip()
        if not op:
            continue
        try:
            tot_ns = float(row.get("Total Time (ns)", "0").strip())
            count = int(float(row.get("Count", "0").strip()))
            pct = float(row.get("Time (%)", "0").strip())
        except ValueError:
            continue
        us = tot_ns / 1000.0
        total_us += us
        ops.append({"operation": op, "time_pct": round(pct, 2), "count": count, "total_us": round(us, 2)})
    return {"mem_ops": ops, "total_mem_us": round(total_us, 2)}


def summarize_nsys(parsed: Dict[str, Any]) -> str:
    if parsed.get("multi_gpu") and parsed.get("top_multi_gpu"):
        top = parsed["top_multi_gpu"]
        base = (
            f"{parsed.get('logical_kernels', 1)} logical kernel(s) across {parsed.get('gpu_count', 1)} GPUs "
            f"({parsed.get('total_instances', 0)} launches); top `{top['name']}` "
            f"({top['time_pct']:.1f}%, med {top['med_us']:.1f} us, avg {top['avg_us']:.1f} us, "
            f"max {top['max_us']:.1f} us, straggler GPU{top['straggler_gpu']} {top['avg_skew_ratio']:.3f}x)"
        )
        if top.get("launch_skew_med_us") is not None:
            base += f"; launch skew med {top['launch_skew_med_us']:.1f} us, wall med {top['effective_wall_med_us']:.1f} us"
        if parsed.get("total_mem_us", 0) > 0:
            base += f"; memcpy {parsed['total_mem_us']:.1f} us"
        return base

    kernels = parsed.get("kernels", [])
    if not kernels:
        return "No CUDA kernels captured in nsys report."
    families = parsed.get("kernel_families") or []
    if families and families[0].get("variants", 1) > 1:
        top = families[0]
        base = (
            f"{len(families)} logical kernel(s) ({parsed['unique_kernels']} raw, {parsed['total_instances']} launches); "
            f"top `{top['name']}` ({top['time_pct']:.1f}%, med {top['med_us']:.1f} us, avg {top['avg_us']:.1f} us, "
            f"max {top['max_us']:.1f} us, skew {top['variant_skew_ratio']:.3f}x)"
        )
    else:
        top = kernels[0]
        base = (
            f"{parsed['unique_kernels']} kernel(s), {parsed['total_instances']} launches, "
            f"total GPU {parsed['total_gpu_time_us']:.1f} us; "
            f"top `{top['name']}` ({top['time_pct']:.1f}%, avg {top['avg_us']:.1f} us)"
        )
    if parsed.get("total_mem_us", 0) > 0:
        base += f"; memcpy {parsed['total_mem_us']:.1f} us"
    return base
