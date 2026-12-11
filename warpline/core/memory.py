"""Anti-Loop Closed-Loop Memory Synthesizer for GPU/AI Infra coding agents."""

from __future__ import annotations

from typing import Any, Dict, List

from .gate import analyze_shape_champions
from .schema import CampaignConfig, GateConfig, HumanHint, IterationRecord, Verdict


def synthesize_agent_memory(
    config: CampaignConfig,
    state: Dict[str, Any],
    nodes: List[IterationRecord],
    hints: List[HumanHint],
    mainline_ids: List[str],
    max_tombstones: int = 8,
) -> Dict[str, Any]:
    """Build a concise, token-budgeted context briefing to stop agents from repeating dead ends."""
    by_id = {n.iter_id: n for n in nodes}
    best_id = state.get("best_id")
    best = by_id.get(best_id or "")
    base = by_id.get(state.get("baseline_id") or "")
    active_hints = [h for h in hints if h.active]
    gate_cfg = GateConfig.from_dict(config.gate)
    champions = analyze_shape_champions(
        nodes,
        higher_is_better=config.higher_is_better,
        best_id=best_id,
        noise_deadband_pct=gate_cfg.noise_deadband_pct,
    )

    # Exclude transient INFRA_ERROR / ABORTED runs from code dead-end tombstones so
    # cluster flakes never poison Agent Memory or evict real negative engineering lessons.
    kept_titles = {
        n.title.strip().lower()
        for n in nodes
        if n.verdict in (Verdict.KEEP.value, Verdict.BASELINE.value)
    }
    infra_flakes = [
        n
        for n in reversed(nodes)
        if n.verdict in (Verdict.INFRA_ERROR.value, Verdict.ABORTED.value)
        or n.failure_kind == "infra_flake"
    ]
    tombstones = [
        n
        for n in reversed(nodes)
        if n.verdict in (Verdict.REVERT.value, Verdict.TAMPERED.value, Verdict.FAILED.value)
        and n.failure_kind != "infra_flake"
        and not (
            n.verify_passed is False
            and n.title.strip().lower() in kept_titles
        )
    ][:max_tombstones]

    lines: List[str] = []
    lines.append(f"# Warpline Agent Memory — {config.project_name}")
    lines.append(f"- **Goal**: {config.goal}")
    lines.append(
        f"- **Metric**: `{config.primary_metric_name}` ({config.primary_metric_unit}, "
        f"{'higher' if config.higher_is_better else 'lower'} is better)"
    )
    if base and best:
        sp = f" ({best.speedup_vs_baseline:.3f}x vs baseline)" if best.speedup_vs_baseline else ""
        lines.append(
            f"- **Current Best**: `{best.iter_id}` ({best.title}) = **{best.primary_metric_value} {config.primary_metric_unit}**{sp}"
        )
    lines.append(f"- **Mainline**: `{' -> '.join(mainline_ids) or 'none'}`")
    if config.protected_files:
        lines.append(
            f"- **Protected Eval Files (DO NOT MODIFY)**: {', '.join(f'`{p}`' for p in config.protected_files)}"
        )

    if active_hints:
        lines.append("\n## Active Human Steering Hints (HIGHEST PRIORITY)")
        for h in active_hints:
            tgt = f" (on `{h.target_iter_id}`)" if h.target_iter_id else ""
            lines.append(f"- `[{h.action.upper()}]`{tgt} {h.text}")

    if champions["shapes"]:
        lines.append(f"\n## Per-Shape Champions (Pareto Frontier, deadband={gate_cfg.noise_deadband_pct:.1f}%)")
        for c in champions["shapes"]:
            note = " *(within noise of best)*" if c.get("within_noise_of_best") else ""
            lines.append(
                f"- `{c['shape']}`: `{c['iter_id']}` ({c['value']} {config.primary_metric_unit}, {c.get('median_us')} us){note}"
            )
        if champions["dispatch_hint"]:
            lines.append(f"- **Dispatch Opportunity**: {champions['dispatch_hint']}")

    if tombstones:
        lines.append("\n## Rejected Dead-Ends / Negative Knowledge (DO NOT REPEAT)")
        for t in tombstones:
            metric = (
                f"{t.primary_metric_value} {t.primary_metric_unit}"
                if t.primary_metric_value is not None
                else "VERIFY_FAIL/BLOCKED"
            )
            lines.append(
                f"- `{t.iter_id}` [{t.verdict}] **{t.title}** ({metric}): {t.takeaway or t.verdict_reason}"
            )

    if infra_flakes:
        flake_ids = ", ".join(f"`{f.iter_id}`" for f in infra_flakes[:5])
        lines.append(
            f"\n## Transient Infra Flakes (Not Code Dead-Ends, Safe to Retry)\n"
            f"- {len(infra_flakes)} run(s): {flake_ids}"
        )

    if best and best.evidences:
        lines.append(f"\n## Latest Evidence on Current Best (`{best.iter_id}`)")
        for ev in best.evidences:
            lines.append(f"- `{ev['evidence_id']}` [{ev['kind']}]: {ev['summary']}")

    markdown = "\n".join(lines).strip() + "\n"
    return {
        "best_id": best.iter_id if best else None,
        "head_id": state.get("head_id"),
        "mainline": mainline_ids,
        "active_hints": [h.to_dict() for h in active_hints],
        "tombstone_ids": [t.iter_id for t in tombstones],
        "infra_flake_ids": [f.iter_id for f in infra_flakes],
        "champions": champions,
        "markdown": markdown,
    }
