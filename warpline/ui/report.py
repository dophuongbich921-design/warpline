"""PR Post-Mortem & Engineering Lab Notebook Markdown report generator."""

from __future__ import annotations

from typing import List

from ..core.engine import WarplineEngine
from ..core.gate import analyze_shape_champions
from ..core.schema import GateConfig, IterationRecord, Verdict


def _fmt_val(node: IterationRecord) -> str:
    if node.primary_metric_value is None:
        return "N/A"
    return f"{node.primary_metric_value:.2f} {node.primary_metric_unit}"


def generate_postmortem_markdown(engine: WarplineEngine) -> str:
    config = engine.store.load_campaign()
    state = engine.store.get_state()
    nodes = engine.store.list_iterations()
    mainline = engine.get_mainline_ids()
    mainline_set = set(mainline)
    by_id = {n.iter_id: n for n in nodes}
    gate_cfg = GateConfig.from_dict(config.gate)
    champions = analyze_shape_champions(
        nodes,
        higher_is_better=config.higher_is_better,
        best_id=state.get("best_id"),
        noise_deadband_pct=gate_cfg.noise_deadband_pct,
    )

    base = by_id.get(state.get("baseline_id") or "")
    best = by_id.get(state.get("best_id") or "")

    lines: List[str] = []
    lines.append(f"# Warpline Optimization Report — {config.project_name}")
    lines.append("")
    lines.append(f"- **Goal**: {config.goal}")
    lines.append(
        f"- **Primary Metric**: `{config.primary_metric_name}` ({config.primary_metric_unit}, "
        f"{'higher' if config.higher_is_better else 'lower'} is better)"
    )
    if config.environment:
        env_str = ", ".join(f"{k}=`{v}`" for k, v in config.environment.items())
        lines.append(f"- **Environment**: {env_str}")
    if config.protected_files:
        lines.append(
            f"- **Anti-Tamper Protected Eval Files**: {', '.join(f'`{f}`' for f in config.protected_files)}"
        )
    if base and best:
        sp = f" (**{best.speedup_vs_baseline:.2f}x**)" if best.speedup_vs_baseline else ""
        lines.append(f"- **Result**: `{base.iter_id}` ({_fmt_val(base)}) → **`{best.iter_id}`** ({_fmt_val(best)}){sp}")
    lines.append(f"- **Winning Mainline**: `{' -> '.join(mainline)}`")
    lines.append("")

    lines.append("## 1. Experiment Lineage DAG")
    lines.append("")
    lines.append("```text")
    lines.append(engine.render_ascii_tree())
    lines.append("```")
    lines.append("")

    lines.append("## 2. Iteration Matrix")
    lines.append("")
    lines.append("| Iter | Parent | Verdict | Verify | Integrity | Metric | vs Base | Git Ref | Rollback |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |")
    for n in nodes:
        ver = "PASS" if n.verify_passed is True else ("FAIL" if n.verify_passed is False else "-")
        integ = "TAMPERED" if n.tampered else "CLEAN"
        sp = f"{n.speedup_vs_baseline:.2f}x" if n.speedup_vs_baseline else "-"
        rb = f"`{n.reverted_to}`" if n.reverted_to else "-"
        ref = f"`{n.git_ref}`" if n.git_ref else "-"
        star = " ★" if n.iter_id == state.get("best_id") else ""
        lines.append(
            f"| `{n.iter_id}`{star} | `{n.parent_id or '-'}` | **{n.verdict}** | {ver} | {integ} | {_fmt_val(n)} | {sp} | {ref} | {rb} |"
        )
    lines.append("")

    if champions["shapes"]:
        lines.append("## 3. Per-Shape Champions (Pareto Insight)")
        lines.append("")
        lines.append("| Shape | Champion | Verdict | Metric | Median Latency |")
        lines.append("| :--- | :--- | :--- | ---: | ---: |")
        for c in champions["shapes"]:
            lat = f"{c['median_us']:.1f} us" if c.get("median_us") is not None else "-"
            lines.append(
                f"| `{c['shape']}` | `{c['iter_id']}` ({c['title']}) | `{c['verdict']}` | **{c['value']} {config.primary_metric_unit}** | {lat} |"
            )
        if champions["dispatch_hint"]:
            lines.append("")
            lines.append(f"> **Pareto Dispatch Insight**: {champions['dispatch_hint']}")
        lines.append("")

    lines.append("## 4. Distilled Engineering Takeaways")
    lines.append("")
    lines.append("### What Worked (Mainline)")
    for nid in mainline:
        n = by_id[nid]
        if n.verdict == "BASELINE":
            continue
        lines.append(f"- **`{n.iter_id}` — {n.title}** ({_fmt_val(n)}): {n.takeaway}")
    lines.append("")

    rejected = [
        n
        for n in nodes
        if n.iter_id not in mainline_set
        and n.verdict not in (Verdict.INFRA_ERROR.value, Verdict.ABORTED.value)
    ]
    if rejected:
        lines.append("### Rejected Hypotheses & Branches (Negative Knowledge)")
        for n in rejected:
            rb = f" → rolled back to `{n.reverted_to}`" if n.reverted_to else ""
            lines.append(f"- **`{n.iter_id}` [{n.verdict}] — {n.title}**{rb}: {n.takeaway}")
        lines.append("")

    flakes = [
        n
        for n in nodes
        if n.verdict in (Verdict.INFRA_ERROR.value, Verdict.ABORTED.value)
    ]
    if flakes:
        lines.append("### Transient Infra Flakes / Aborted Runs (Excluded from Dead-Ends)")
        for n in flakes:
            lines.append(f"- **`{n.iter_id}` [{n.verdict}] — {n.title}**: {n.verdict_reason}")
        lines.append("")

    lines.append("## 5. Reproducible Audit Commands")
    lines.append("")
    lines.append("```bash")
    if base and best:
        lines.append(f"git diff {base.git_ref}..{best.git_ref}")
    lines.append("warpline tree")
    lines.append("warpline memory")
    lines.append("```")
    return "\n".join(lines).rstrip() + "\n"
