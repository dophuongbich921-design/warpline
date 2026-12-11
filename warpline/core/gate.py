"""Declarative Multi-Metric Gate evaluator + Pareto & Shape Champion analyzer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .schema import GateConfig, IterationRecord, Verdict


@dataclass
class GateDecision:
    recommended_verdict: Verdict
    passed: bool
    reason: str
    speedup_vs_parent: Optional[float] = None
    min_shape_ratio: Optional[float] = None
    vram_delta_pct: Optional[float] = None


def _fmt_metric(val: float) -> str:
    return f"{val:.2f}" if abs(val) < 100.0 else f"{val:.1f}"


def compute_ratio(curr: float, ref: Optional[float], higher_is_better: bool) -> Optional[float]:
    if ref is None or ref == 0 or curr == 0:
        return None
    return (curr / ref) if higher_is_better else (ref / curr)


def evaluate_gate(
    node: IterationRecord,
    parent: Optional[IterationRecord],
    gate: GateConfig,
    higher_is_better: bool = True,
) -> GateDecision:
    """Evaluate a candidate iteration against integrity, correctness, multi-shape & VRAM rules."""
    if gate.block_on_tamper and node.tampered:
        files = ", ".join(v["file"] for v in node.tamper_details)
        return GateDecision(
            recommended_verdict=Verdict.TAMPERED,
            passed=False,
            reason=f"BLOCKED by Anti-Tamper Guard: protected eval file(s) modified/missing ({files}).",
        )

    if gate.require_verify_pass and node.verify_passed is not True:
        return GateDecision(
            recommended_verdict=Verdict.REVERT,
            passed=False,
            reason=f"Failed correctness verification gate ({node.verify_summary or 'unverified'}).",
        )

    if parent is None:
        return GateDecision(
            recommended_verdict=Verdict.BASELINE,
            passed=True,
            reason="Initial baseline passed verification.",
        )

    if node.primary_metric_value is None or parent.primary_metric_value is None:
        return GateDecision(
            recommended_verdict=Verdict.REVERT,
            passed=False,
            reason="Missing primary benchmark metric.",
        )

    speedup = compute_ratio(node.primary_metric_value, parent.primary_metric_value, higher_is_better)
    assert speedup is not None

    # Per-shape regression guard
    curr_shapes = {
        s["shape"]: s.get("eff_bw_gbps", s.get("metric"))
        for s in node.metrics_detail.get("shapes", [])
        if "shape" in s
    }
    parent_shapes = {
        s["shape"]: s.get("eff_bw_gbps", s.get("metric"))
        for s in parent.metrics_detail.get("shapes", [])
        if "shape" in s
    }
    shape_ratios = [
        compute_ratio(float(val), float(parent_shapes[sh]), higher_is_better)
        for sh, val in curr_shapes.items()
        if sh in parent_shapes and val is not None and parent_shapes[sh] is not None
    ]
    valid_ratios = [r for r in shape_ratios if r is not None]
    min_shape_ratio = min(valid_ratios) if valid_ratios else speedup

    # Optional peak VRAM regression guard
    vram_delta_pct: Optional[float] = None
    if (
        gate.max_vram_delta_pct is not None
        and node.peak_vram_mb is not None
        and parent.peak_vram_mb is not None
        and parent.peak_vram_mb > 0
    ):
        vram_delta_pct = ((node.peak_vram_mb - parent.peak_vram_mb) / parent.peak_vram_mb) * 100.0
        if vram_delta_pct > gate.max_vram_delta_pct:
            return GateDecision(
                recommended_verdict=Verdict.REVERT,
                passed=False,
                reason=(
                    f"Peak VRAM regression +{vram_delta_pct:.1f}% exceeds cap "
                    f"(+{gate.max_vram_delta_pct:.1f}%)."
                ),
                speedup_vs_parent=round(speedup, 4),
                min_shape_ratio=round(min_shape_ratio, 4),
                vram_delta_pct=round(vram_delta_pct, 2),
            )

    if speedup >= gate.min_speedup_vs_parent and min_shape_ratio >= gate.min_shape_ratio:
        return GateDecision(
            recommended_verdict=Verdict.KEEP,
            passed=True,
            reason=(
                f"Metric {_fmt_metric(parent.primary_metric_value)} → {_fmt_metric(node.primary_metric_value)} "
                f"{node.primary_metric_unit} ({speedup:.3f}x vs {parent.iter_id}, "
                f"min shape ratio {min_shape_ratio:.3f}x)."
            ),
            speedup_vs_parent=round(speedup, 4),
            min_shape_ratio=round(min_shape_ratio, 4),
            vram_delta_pct=round(vram_delta_pct, 2) if vram_delta_pct is not None else None,
        )

    return GateDecision(
        recommended_verdict=Verdict.REVERT,
        passed=False,
        reason=(
            f"Below KEEP gate ({gate.min_speedup_vs_parent:.3f}x overall, {gate.min_shape_ratio:.2f}x min shape): "
            f"{_fmt_metric(parent.primary_metric_value)} → {_fmt_metric(node.primary_metric_value)} "
            f"{node.primary_metric_unit} ({speedup:.3f}x, min shape {min_shape_ratio:.3f}x)."
        ),
        speedup_vs_parent=round(speedup, 4),
        min_shape_ratio=round(min_shape_ratio, 4),
        vram_delta_pct=round(vram_delta_pct, 2) if vram_delta_pct is not None else None,
    )


def analyze_shape_champions(
    nodes: List[IterationRecord],
    higher_is_better: bool = True,
    *,
    best_id: Optional[str] = None,
    noise_deadband_pct: float = 1.0,
) -> Dict[str, Any]:
    """Find per-shape winners across verified, non-tampered iterations with a noise deadband.

    A Pareto dispatch hint is emitted only when a non-champion iteration beats `best_id`
    (or another champion) on some shape by strictly more than `noise_deadband_pct`%,
    suppressing false alarms from sub-1% GPU timing jitter.
    """
    eligible = [
        n
        for n in nodes
        if n.verify_passed is True
        and not n.tampered
        and n.verdict not in (Verdict.INFRA_ERROR.value, Verdict.ABORTED.value)
        and n.metrics_detail.get("shapes")
    ]
    champions: Dict[str, Dict[str, Any]] = {}
    all_shapes: List[str] = []
    by_id = {n.iter_id: n for n in eligible}

    for n in eligible:
        for s in n.metrics_detail.get("shapes", []):
            sh = s.get("shape")
            val = s.get("eff_bw_gbps", s.get("metric"))
            if not sh or val is None:
                continue
            if sh not in all_shapes:
                all_shapes.append(sh)
            cur = champions.get(sh)
            better = cur is None or (
                (val > cur["value"]) if higher_is_better else (val < cur["value"])
            )
            if better:
                champions[sh] = {
                    "shape": sh,
                    "iter_id": n.iter_id,
                    "title": n.title,
                    "verdict": n.verdict,
                    "value": round(float(val), 3),
                    "median_us": s.get("median_us"),
                }

    # Filter out noise-band wins vs current best_id so tiny jitter (< noise_deadband_pct)
    # does not trigger spurious shape-dispatch recommendations.
    best_node = by_id.get(best_id) if best_id else None
    best_shapes: Dict[str, float] = {}
    if best_node:
        for s in best_node.metrics_detail.get("shapes", []):
            sh = s.get("shape")
            val = s.get("eff_bw_gbps", s.get("metric"))
            if sh and val is not None:
                best_shapes[sh] = float(val)

    deadband_ratio = 1.0 + max(0.0, float(noise_deadband_pct)) / 100.0
    meaningful_alt_winners: List[str] = []
    for sh, champ in champions.items():
        if best_node and champ["iter_id"] != best_node.iter_id and sh in best_shapes:
            r = compute_ratio(float(champ["value"]), best_shapes[sh], higher_is_better)
            if r is not None and r <= deadband_ratio:
                champ["within_noise_of_best"] = True
                champ["gain_over_best_pct"] = round((r - 1.0) * 100.0, 2)
                continue
            if r is not None:
                champ["within_noise_of_best"] = False
                champ["gain_over_best_pct"] = round((r - 1.0) * 100.0, 2)
                if champ["iter_id"] not in meaningful_alt_winners:
                    meaningful_alt_winners.append(champ["iter_id"])
        else:
            champ["within_noise_of_best"] = False
            champ["gain_over_best_pct"] = 0.0

    unique_winners = sorted({c["iter_id"] for c in champions.values()})
    dispatch_hint = None
    if best_node:
        if meaningful_alt_winners:
            winners_str = ", ".join(sorted({best_node.iter_id, *meaningful_alt_winners}))
            dispatch_hint = (
                f"Iterations outside {noise_deadband_pct:.1f}% noise band beat `{best_node.iter_id}` on specific shapes "
                f"({winners_str}). Consider shape-based kernel dispatch to capture the Pareto envelope."
            )
    elif len(unique_winners) > 1:
        dispatch_hint = (
            f"Different iterations win different shapes ({', '.join(unique_winners)}). "
            "Consider shape-based kernel dispatch to capture the Pareto envelope."
        )

    return {
        "shapes": [champions[sh] for sh in all_shapes if sh in champions],
        "unique_winners": unique_winners,
        "deadband_pct": noise_deadband_pct,
        "dispatch_hint": dispatch_hint,
    }
