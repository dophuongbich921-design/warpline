"""Craft-level interactive Studio UI renderer for Warpline (live SSE / standalone / T3 inline)."""

from __future__ import annotations

import json
from typing import Any, Dict

from ..core.engine import WarplineEngine


_STANDALONE_THEME_CSS = """
:root {
  --background: #0b0e14;
  --foreground: #e6edf3;
  --muted: #131822;
  --muted-foreground: #8b949e;
  --card: #131822;
  --card-foreground: #e6edf3;
  --secondary: #1c2230;
  --secondary-foreground: #c9d1d9;
  --border: #283142;
  --primary: #58a6ff;
  --primary-foreground: #0b0e14;
  --accent: #a371f7;
  --accent-surface: rgba(163, 113, 247, 0.14);
  --success: #3fb950;
  --destructive: #f85149;
  --destructive-surface: rgba(248, 81, 73, 0.14);
  --warning: #d29922;
  --warning-surface: rgba(210, 153, 34, 0.16);
  --info: #58a6ff;
  --code-background: #090c10;
  --chart-1: #58a6ff;
  --chart-2: #3fb950;
  --chart-3: #d29922;
  --chart-4: #f85149;
  --chart-5: #e377c2;
  --radius: 10px;
  --font-sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Consolas, monospace;
}
html, body {
  background: var(--background);
  color: var(--foreground);
  font-family: var(--font-sans);
  margin: 0;
  padding: 20px;
}
.wl-app {
  max-width: 1180px;
  margin: 0 auto;
}
"""


_COMMON_CSS = """
* { box-sizing: border-box; }
.wl-app {
  font-family: var(--font-sans);
  color: var(--foreground);
  font-size: 13px;
  line-height: 1.48;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.topbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.brand-row {
  display: flex;
  align-items: center;
  gap: 8px;
}
.brand-pill {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 999px;
  background: color-mix(in srgb, var(--primary) 18%, transparent);
  color: var(--primary);
  border: 1px solid color-mix(in srgb, var(--primary) 40%, transparent);
  letter-spacing: 0.04em;
}
.brand-name {
  font-size: 15px;
  font-weight: 700;
}
.live-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--muted-foreground);
  background: var(--secondary);
  border: 1px solid var(--border);
  padding: 3px 9px;
  border-radius: 999px;
}
.live-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--success);
}
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
}
@media (max-width: 580px) {
  .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kpi-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 10px 12px;
}
.kpi-label {
  font-size: 10.5px;
  color: var(--muted-foreground);
  text-transform: uppercase;
  letter-spacing: 0.05em;
  font-weight: 600;
}
.kpi-val {
  font-size: 18px;
  font-weight: 700;
  margin-top: 3px;
  font-variant-numeric: tabular-nums;
}
.kpi-sub {
  font-size: 11px;
  color: var(--muted-foreground);
  margin-top: 2px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.nav-bar {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.nav-btn {
  background: var(--card);
  color: var(--muted-foreground);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 6px 12px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  font-family: var(--font-sans);
}
.nav-btn.active {
  background: var(--primary);
  color: var(--primary-foreground);
  border-color: var(--primary);
}
.panel {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 16px;
}
.panel-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}
.panel-title {
  font-size: 13px;
  font-weight: 700;
}
.hint-text {
  font-size: 11px;
  color: var(--muted-foreground);
}
.controls {
  display: flex;
  gap: 8px;
  align-items: center;
  flex-wrap: wrap;
}
.input, .select {
  background: var(--muted);
  color: var(--foreground);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 4px 9px;
  font-size: 12px;
  font-family: var(--font-sans);
}
.btn-sm {
  background: var(--secondary);
  color: var(--secondary-foreground);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 4px 10px;
  font-size: 11.5px;
  font-weight: 600;
  cursor: pointer;
  font-family: var(--font-sans);
}
.btn-sm.active {
  background: color-mix(in srgb, var(--primary) 20%, transparent);
  color: var(--primary);
  border-color: var(--primary);
}
.btn-primary {
  background: var(--primary);
  color: var(--primary-foreground);
  border: 1px solid var(--primary);
  border-radius: 6px;
  padding: 5px 11px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}
.legend {
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
  font-size: 11px;
  color: var(--muted-foreground);
}
.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.dag-wrap { width: 100%; overflow-x: auto; }
.dag-node { cursor: pointer; }
.dag-node:hover { opacity: 0.92; }
.chart-box { width: 100%; height: 170px; }
.subtabs {
  display: flex;
  gap: 6px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 8px;
  margin-bottom: 12px;
  flex-wrap: wrap;
}
.badge {
  display: inline-block;
  font-size: 10.5px;
  font-weight: 700;
  padding: 2px 7px;
  border-radius: 999px;
  font-family: var(--font-mono);
}
.badge-KEEP { background: color-mix(in srgb, var(--success) 18%, transparent); color: var(--success); border: 1px solid color-mix(in srgb, var(--success) 45%, transparent); }
.badge-BASELINE { background: color-mix(in srgb, var(--info) 18%, transparent); color: var(--info); border: 1px solid color-mix(in srgb, var(--info) 45%, transparent); }
.badge-REVERT, .badge-FAILED { background: var(--destructive-surface, rgba(248,81,73,0.16)); color: var(--destructive); border: 1px solid color-mix(in srgb, var(--destructive) 45%, transparent); }
.badge-INFRA_ERROR, .badge-ABORTED { background: color-mix(in srgb, var(--muted-foreground) 18%, transparent); color: var(--muted-foreground); border: 1px solid color-mix(in srgb, var(--muted-foreground) 45%, transparent); }
.badge-TAMPERED { background: var(--warning-surface, rgba(210,153,34,0.18)); color: var(--warning); border: 1px solid color-mix(in srgb, var(--warning) 55%, transparent); }
.badge-BRANCH { background: color-mix(in srgb, var(--chart-5) 18%, transparent); color: var(--chart-5); border: 1px solid color-mix(in srgb, var(--chart-5) 45%, transparent); }
.badge-PASS { background: color-mix(in srgb, var(--success) 16%, transparent); color: var(--success); }
.badge-FAIL { background: var(--destructive-surface, rgba(248,81,73,0.16)); color: var(--destructive); }
.kv-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
  margin-bottom: 10px;
}
@media (max-width: 580px) {
  .kv-grid { grid-template-columns: 1fr; }
}
.kv-box {
  background: var(--muted);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 9px 11px;
}
.kv-k {
  font-size: 10.5px;
  font-weight: 700;
  color: var(--muted-foreground);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-bottom: 3px;
}
.kv-v { font-size: 12.5px; }
.banner-warn {
  background: var(--warning-surface, rgba(210,153,34,0.15));
  border-left: 3px solid var(--warning);
  border-radius: 6px;
  padding: 8px 11px;
  margin-bottom: 10px;
  font-size: 12px;
}
.banner-danger {
  background: var(--destructive-surface, rgba(248,81,73,0.13));
  border-left: 3px solid var(--destructive);
  border-radius: 6px;
  padding: 8px 11px;
  margin-bottom: 10px;
  font-size: 12px;
}
.banner-info {
  background: color-mix(in srgb, var(--primary) 12%, transparent);
  border-left: 3px solid var(--primary);
  border-radius: 6px;
  padding: 9px 12px;
  margin-top: 8px;
  font-size: 12.5px;
}
.tbl {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
  margin-top: 4px;
  margin-bottom: 10px;
}
.tbl th, .tbl td {
  text-align: left;
  padding: 5px 8px;
  border-bottom: 1px solid var(--border);
  font-variant-numeric: tabular-nums;
}
.tbl th {
  color: var(--muted-foreground);
  font-size: 11px;
  font-weight: 600;
}
.tbl th.num, .tbl td.num { text-align: right; }
.mono { font-family: var(--font-mono); font-size: 11.5px; }
.delta-pos { color: var(--success); font-weight: 700; }
.delta-neg { color: var(--destructive); font-weight: 700; }
.code-pre {
  background: var(--code-background);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
  font-family: var(--font-mono);
  font-size: 11px;
  line-height: 1.45;
  overflow-x: auto;
  max-height: 290px;
  overflow-y: auto;
  white-space: pre;
  margin: 6px 0 0 0;
}
.diff-add { color: var(--success); }
.diff-del { color: var(--destructive); }
.diff-hunk { color: var(--info); }
.trace-item {
  border: 1px solid var(--border);
  border-radius: 8px;
  margin-bottom: 6px;
  background: var(--muted);
  overflow: hidden;
}
.trace-sum {
  padding: 7px 10px;
  cursor: pointer;
  display: flex;
  justify-content: space-between;
  gap: 8px;
  font-family: var(--font-mono);
  font-size: 11px;
}
.trace-body {
  padding: 8px 10px;
  border-top: 1px solid var(--border);
  background: var(--code-background);
  font-family: var(--font-mono);
  font-size: 11px;
  white-space: pre-wrap;
  word-break: break-word;
  max-height: 170px;
  overflow-y: auto;
}
.pill-row { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 5px; }
.phase-pill {
  font-size: 10.5px;
  font-family: var(--font-mono);
  background: var(--secondary);
  color: var(--secondary-foreground);
  padding: 2px 6px;
  border-radius: 5px;
  border: 1px solid var(--border);
}
.heat-cell {
  border-radius: 5px;
  padding: 3px 6px;
  display: inline-block;
  font-family: var(--font-mono);
  font-size: 11px;
}
.hint-card {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  background: var(--muted);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 11px;
  margin-bottom: 6px;
}
"""


def _build_embedded_comparisons(engine: WarplineEngine, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Precompute key A-vs-B diffs so offline/T3 renders have rich comparison without a server."""
    nodes = payload.get("nodes") or []
    state = payload.get("state") or {}
    pairs = set()
    base_id = state.get("baseline_id")
    best_id = state.get("best_id")
    if base_id and best_id and base_id != best_id:
        pairs.add((base_id, best_id))
    for n in nodes:
        if n.get("parent_id"):
            pairs.add((n["parent_id"], n["iter_id"]))
        if best_id and n["iter_id"] != best_id:
            pairs.add((n["iter_id"], best_id))
    out: Dict[str, Any] = {}
    for a, b in sorted(pairs):
        try:
            out[f"{a}::{b}"] = engine.compare_iterations(a, b)
        except Exception:
            pass
    return out


def render_studio_html(engine: WarplineEngine, mode: str = "standalone") -> str:
    """Render the interactive Warpline Studio UI.

    mode:
      - 'live': connects to Warpline local HTTP + SSE server (`/api/events`, `/api/compare`, `/api/hints`)
      - 'standalone': offline single-file dark-theme HTML with precomputed comparisons
      - 't3': inline HTML strictly adhering to T3 Code theme CSS variables and layout rules
    """
    payload = engine.full_payload()
    precomputed = {} if mode == "live" else _build_embedded_comparisons(engine, payload)
    data_json = json.dumps(payload, ensure_ascii=False).replace("</script>", "<\\/script>")
    cmp_json = json.dumps(precomputed, ensure_ascii=False).replace("</script>", "<\\/script>")
    extra_css = _STANDALONE_THEME_CSS if mode in ("standalone", "live") else ""
    is_live = "true" if mode == "live" else "false"
    title = f"Warpline Studio — {payload['campaign'].get('project_name', 'GPU RSI')}"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title}</title>
<style>
{extra_css}
{_COMMON_CSS}
</style>
</head>
<body>
<div class="wl-app" id="app"></div>
<script>
const IS_LIVE = {is_live};
let DATA = {data_json};
let PRECOMPUTED_CMP = {cmp_json};

const VERDICT_COLOR = {{
  BASELINE: "var(--info)",
  KEEP: "var(--success)",
  REVERT: "var(--destructive)",
  FAILED: "var(--destructive)",
  INFRA_ERROR: "var(--muted-foreground)",
  ABORTED: "var(--muted-foreground)",
  TAMPERED: "var(--warning)",
  BRANCH: "var(--chart-5)",
  PENDING: "var(--warning)"
}};

function fmtNum(v) {{
  if (v == null || isNaN(v)) return "-";
  return Math.abs(v) < 100 ? Number(v).toFixed(2) : Number(v).toFixed(1);
}}

let activeView = "dag"; // dag | compare | pareto | memory
let inspectorTab = "decision"; // decision | evidence | diff | trace
let lang = "zh"; // zh | en
let hideReverts = false;
let searchQuery = "";
let selectedId = DATA.state.best_id || (DATA.nodes.length ? DATA.nodes[DATA.nodes.length - 1].iter_id : null);
let cmpA = DATA.state.baseline_id || (DATA.nodes[0] ? DATA.nodes[0].iter_id : "");
let cmpB = DATA.state.best_id || (DATA.nodes.length ? DATA.nodes[DATA.nodes.length - 1].iter_id : "");
let liveCmpData = null;

const I18N = {{
  zh: {{
    peakSpeedup: "峰值加速比",
    champion: "当前最优主干节点",
    nodesBudget: "迭代总计 (留/退/拦/支)",
    gpuTarget: "GPU 硬件目标",
    pinnedRefs: "所有快照钉死在 refs/warpline/*",
    navDag: "1. 实验演化树与详情",
    navCompare: "2. 任意两版 A/B 全维对比",
    navPareto: "3. 帕累托与分 Shape 冠军矩阵",
    navMemory: "4. Agent 记忆与人工干预",
    dagTitle: "实验演化树 (Experiment Lineage DAG)",
    dagHint: "点击任意节点查看动机、Profile 证据、代码 Diff 与回滚去向",
    searchPh: "搜索 kernel / 结论 / 标签...",
    hideReverts: "隐藏回滚节点",
    showingMainline: "仅看主干",
    legBase: "基线",
    legKeep: "保留 (主干)",
    legRevert: "回滚 (保留快照)",
    legTamper: "防作弊拦截",
    legBranch: "对比分支",
    frontierTitle: "有效 HBM 带宽演化曲线 (绿线 = 主干前沿)",
    compareParent: "与父节点对比",
    tabDecision: "1. 动机与裁决",
    tabEvidence: "2. GPU Profile 与指标",
    tabDiff: "3. 代码 Diff",
    tabTrace: "4. L1 原始命令 Trace",
    motivation: "动机 (为什么尝试这一步？)",
    hypothesis: "假设 (预期硬件/系统机制)",
    gateVerdict: "门禁裁决与理由",
    lineageTel: "血缘与硬件遥测",
    takeaway: "蒸馏工程结论 (便于人类复盘学习)",
    phaseLife: "状态机流转",
    verifyGate: "正确性校验门禁",
    benchTitle: "多 Shape GPU 基准测试",
    nsysTitle: "Nsight Systems CUDA Profile",
    cmpTitle: "任意两节点全维对比 (硬件 Profile + 分 Shape 热力图 + 代码 Diff)",
    overallDelta: "综合指标变化",
    nsysDiff: "Nsight Systems 内核对比",
    shapeHeatmap: "分 Shape 性能对比热力图",
    codeDiff: "完整 Git 代码 Diff",
    paretoTitle: "分 Shape 冠军与帕累托前沿",
    paretoHint: "自动发现不同 Shape 区间的最优方案，识别按 Shape 分发优化机会",
    matrixTitle: "迭代 × Shape 性能热力图",
    hintsTitle: "人工实时干预指令 (Human-in-the-Loop Steering)",
    hintsSub: "写入后自动同步到 MCP warpline_get_memory，实时引导下一轮 Agent 探索",
    hintPh: "给下一轮 Agent 注入工程指导（例如：试试 float4 向量化加载，别再做两阶段 tiling）...",
    injectBtn: "注入指令",
    memTitle: "防鬼打墙 Agent 记忆简报 (自动回喂给 Coding Agent)",
    memSub: "包含当前最优、人工指令、分 Shape 冠军与已证伪死胡同墓碑",
  }},
  en: {{
    peakSpeedup: "Peak Speedup",
    champion: "Mainline Champion",
    nodesBudget: "Nodes (K/R/T/B)",
    gpuTarget: "GPU Target",
    pinnedRefs: "Pinned in refs/warpline/*",
    navDag: "1. Lineage DAG & Inspector",
    navCompare: "2. Compare A vs B",
    navPareto: "3. Pareto & Shape Matrix",
    navMemory: "4. Agent Memory & Hints",
    dagTitle: "Experiment Lineage DAG",
    dagHint: "Click node to inspect motivation, evidence, diff & rollback",
    searchPh: "Search kernel / note...",
    hideReverts: "Hide Reverts",
    showingMainline: "Showing Mainline",
    legBase: "Baseline",
    legKeep: "Keep",
    legRevert: "Revert",
    legTamper: "Tamper Blocked",
    legBranch: "Branch",
    frontierTitle: "HBM Bandwidth Frontier Progression",
    compareParent: "Compare vs Parent",
    tabDecision: "1. Decision & Integrity",
    tabEvidence: "2. GPU Profile & Metrics",
    tabDiff: "3. Code Diff",
    tabTrace: "4. L1 Trace",
    motivation: "Motivation",
    hypothesis: "Hypothesis",
    gateVerdict: "Gate Verdict",
    lineageTel: "Lineage & Telemetry",
    takeaway: "Distilled Learning Takeaway",
    phaseLife: "Phase Lifecycle",
    verifyGate: "Correctness & Integrity Gate",
    benchTitle: "Multi-Shape GPU Benchmark",
    nsysTitle: "Nsight Systems Profile",
    cmpTitle: "Full-Stack A vs B Comparison (Hardware + Shape Heatmap + Code Diff)",
    overallDelta: "Overall Metric Delta",
    nsysDiff: "Nsight Systems GPU Kernel Diff",
    shapeHeatmap: "Per-Shape Performance Heatmap",
    codeDiff: "Unified Code Diff",
    paretoTitle: "Per-Shape Champions & Pareto Envelope",
    paretoHint: "Identifies shape-specific winners across verified non-tampered iterations",
    matrixTitle: "Iteration × Shape Heatmap",
    hintsTitle: "Human-in-the-Loop Steering Hints",
    hintsSub: "Automatically injected into MCP warpline_get_memory",
    hintPh: "Inject steering hint for next agent iteration (e.g. 'Try float4 vectorized loads')...",
    injectBtn: "Inject Hint",
    memTitle: "Anti-Loop Agent Memory Briefing (Fed Back to Coding Agent)",
    memSub: "Prevents LLMs from repeating dead ends & highlights Pareto opportunities",
  }}
}};

function t(k) {{ return (I18N[lang] && I18N[lang][k]) || I18N.en[k] || k; }}
function toggleLang() {{ lang = (lang === "zh") ? "en" : "zh"; render(); }}

function esc(s) {{
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}}

function fmtDiff(txt) {{
  if (!txt || !txt.trim()) return "<span class='hint-text'>(no code diff recorded)</span>";
  return txt.split("\\n").map(line => {{
    const e = esc(line);
    if (line.startsWith("+") && !line.startsWith("+++")) return `<span class="diff-add">${{e}}</span>`;
    if (line.startsWith("-") && !line.startsWith("---")) return `<span class="diff-del">${{e}}</span>`;
    if (line.startsWith("@@") || line.startsWith("diff --git")) return `<span class="diff-hunk">${{e}}</span>`;
    return e;
  }}).join("\\n");
}}

function filteredNodes() {{
  const mainlineSet = new Set(DATA.mainline || []);
  const q = searchQuery.trim().toLowerCase();
  return (DATA.nodes || []).filter(n => {{
    if (hideReverts && !mainlineSet.has(n.iter_id) && n.verdict !== "BRANCH") return false;
    if (!q) return true;
    const hay = [
      n.iter_id, n.title, n.motivation, n.hypothesis, n.takeaway, n.verdict,
      ...(n.tags || []),
      ...((n.evidences || []).map(e => e.summary || ""))
    ].join(" ").toLowerCase();
    return hay.includes(q);
  }});
}}

function layoutDag(nodes, mainlineSet) {{
  const byId = Object.fromEntries(nodes.map(n => [n.iter_id, n]));
  const depthMap = {{}};
  function depth(id) {{
    if (depthMap[id] !== undefined) return depthMap[id];
    const n = byId[id];
    if (!n || !n.parent_id || !byId[n.parent_id]) {{ depthMap[id] = 0; return 0; }}
    depthMap[id] = depth(n.parent_id) + 1;
    return depthMap[id];
  }}
  nodes.forEach(n => depth(n.iter_id));
  const occ = new Set();
  const pos = {{}};
  nodes.forEach(n => {{
    const col = depthMap[n.iter_id];
    let lane = mainlineSet.has(n.iter_id) ? 0 : 1;
    while (occ.has(`${{col}}:${{lane}}`)) lane++;
    occ.add(`${{col}}:${{lane}}`);
    pos[n.iter_id] = {{ col, lane }};
  }});
  const maxCol = Math.max(0, ...Object.values(pos).map(p => p.col));
  const maxLane = Math.max(0, ...Object.values(pos).map(p => p.lane));
  return {{ pos, maxCol, maxLane }};
}}

function renderDagSvg(nodes) {{
  if (!nodes.length) return "<div class='hint-text'>No iterations match current filter.</div>";
  const mainlineSet = new Set(DATA.mainline || []);
  const {{ pos, maxCol, maxLane }} = layoutDag(nodes, mainlineSet);
  const nw = 142, nh = 56, gx = 34, gy = 22, px = 12, py = 12;
  const W = Math.max(660, px * 2 + (maxCol + 1) * nw + maxCol * gx);
  const H = py * 2 + (maxLane + 1) * nh + maxLane * gy;
  const xy = id => ({{ x: px + pos[id].col * (nw + gx), y: py + pos[id].lane * (nh + gy) }});

  let edges = "";
  nodes.forEach(n => {{
    if (!n.parent_id || !pos[n.parent_id]) return;
    const a = xy(n.parent_id), b = xy(n.iter_id);
    const x1 = a.x + nw, y1 = a.y + nh / 2, x2 = b.x, y2 = b.y + nh / 2;
    const cx = (x1 + x2) / 2;
    const isMain = mainlineSet.has(n.iter_id) && mainlineSet.has(n.parent_id);
    const stroke = isMain ? "var(--success)" : "var(--muted-foreground)";
    const op = isMain ? "1" : "0.6";
    const dash = (n.verdict === "REVERT" || n.verdict === "TAMPERED" || n.verdict === "FAILED") ? 'stroke-dasharray="4 3"' : "";
    edges += `<path d="M ${{x1}} ${{y1}} C ${{cx}} ${{y1}}, ${{cx}} ${{y2}}, ${{x2}} ${{y2}}" fill="none" stroke="${{stroke}}" stroke-opacity="${{op}}" stroke-width="${{isMain ? 2.4 : 1.5}}" ${{dash}} />`;
    if (n.reverted_to && pos[n.reverted_to]) {{
      const t = xy(n.reverted_to);
      edges += `<path d="M ${{b.x + 28}} ${{b.y}} Q ${{(b.x + t.x + nw) / 2 - 14}} ${{(b.y + t.y + nh) / 2}}, ${{t.x + nw - 20}} ${{t.y + nh}}" fill="none" stroke="${{n.verdict === 'TAMPERED' ? 'var(--warning)' : 'var(--destructive)'}}" stroke-opacity="0.55" stroke-width="1.2" stroke-dasharray="2 3" />`;
    }}
  }});

  let boxes = "";
  nodes.forEach(n => {{
    const p = xy(n.iter_id);
    const col = VERDICT_COLOR[n.verdict] || "var(--info)";
    const isSel = n.iter_id === selectedId;
    const isBest = n.iter_id === DATA.state.best_id;
    const mtxt = n.primary_metric_value != null ? `${{fmtNum(n.primary_metric_value)}} ${{n.primary_metric_unit}}` : (n.tampered ? "BLOCKED" : (n.verdict === "INFRA_ERROR" ? "INFRA" : "n/a"));
    const sp = n.speedup_vs_baseline != null ? ` (${{n.speedup_vs_baseline.toFixed(2)}}x)` : "";
    const shortT = n.title.length > 19 ? n.title.slice(0, 18) + "…" : n.title;
    boxes += `
      <g class="dag-node" onclick="selectNode('${{esc(n.iter_id)}}')">
        <rect x="${{p.x}}" y="${{p.y}}" width="${{nw}}" height="${{nh}}" rx="8"
              fill="${{isSel ? 'var(--secondary)' : 'var(--muted)'}}"
              stroke="${{isSel ? 'var(--primary)' : col}}" stroke-width="${{isSel ? 2.5 : 1.5}}" />
        <rect x="${{p.x}}" y="${{p.y}}" width="4.5" height="${{nh}}" rx="2" fill="${{col}}" />
        <text x="${{p.x + 11}}" y="${{p.y + 16}}" fill="var(--foreground)" font-size="11" font-weight="700" font-family="var(--font-mono)">${{esc(n.iter_id)}}${{isBest ? " ★" : ""}}</text>
        <text x="${{p.x + nw - 7}}" y="${{p.y + 16}}" text-anchor="end" fill="${{col}}" font-size="9.5" font-weight="700" font-family="var(--font-mono)">${{esc(n.verdict)}}</text>
        <text x="${{p.x + 11}}" y="${{p.y + 32}}" fill="var(--muted-foreground)" font-size="10.5">${{esc(shortT)}}</text>
        <text x="${{p.x + 11}}" y="${{p.y + 47}}" fill="var(--foreground)" font-size="10.5" font-weight="600" font-family="var(--font-mono)">${{esc(mtxt + sp)}}</text>
      </g>`;
  }});

  return `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%; min-width:${{Math.min(W, 660)}}px; height:${{H}}px; display:block;">${{edges}}${{boxes}}</svg>`;
}}

function renderFrontierChart(nodes) {{
  const valid = nodes.filter(n => n.primary_metric_value != null && !n.tampered);
  if (!valid.length) return "<div class='hint-text'>No clean benchmark metrics yet.</div>";
  const W = 680, H = 166, padL = 50, padR = 14, padT = 18, padB = 28;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxVal = Math.max(...valid.map(n => n.primary_metric_value)) * 1.15;
  const stepX = plotW / valid.length;
  const barW = Math.min(46, Math.max(16, stepX * 0.54));

  let grid = "";
  for (let i = 0; i <= 4; i++) {{
    const v = (maxVal / 4) * i;
    const y = padT + plotH - (v / maxVal) * plotH;
    grid += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="var(--border)" stroke-dasharray="2 3" />`;
    grid += `<text x="${{padL - 6}}" y="${{y + 3}}" text-anchor="end" fill="var(--muted-foreground)" font-size="10" font-family="var(--font-mono)">${{v.toFixed(0)}}</text>`;
  }}

  let bars = "", pts = [];
  valid.forEach((n, idx) => {{
    const cx = padL + stepX * idx + stepX / 2;
    const bh = (n.primary_metric_value / maxVal) * plotH;
    const y = padT + plotH - bh;
    const col = VERDICT_COLOR[n.verdict] || "var(--chart-1)";
    const op = (n.verdict === "REVERT" || n.verdict === "FAILED") ? "0.42" : "0.92";
    const isSel = n.iter_id === selectedId;
    if (n.verdict === "BASELINE" || n.verdict === "KEEP") pts.push(`${{cx}},${{y}}`);
    bars += `
      <g style="cursor:pointer" onclick="selectNode('${{esc(n.iter_id)}}')">
        <rect x="${{cx - barW / 2}}" y="${{y}}" width="${{barW}}" height="${{bh}}" rx="4" fill="${{col}}" fill-opacity="${{op}}" stroke="${{isSel ? 'var(--foreground)' : 'none'}}" stroke-width="1.8" />
        <text x="${{cx}}" y="${{y - 5}}" text-anchor="middle" fill="var(--foreground)" font-size="10" font-weight="600" font-family="var(--font-mono)">${{fmtNum(n.primary_metric_value)}}</text>
        <text x="${{cx}}" y="${{H - 9}}" text-anchor="middle" fill="${{isSel ? 'var(--primary)' : 'var(--muted-foreground)'}}" font-size="10" font-weight="${{isSel ? '700' : '400'}}" font-family="var(--font-mono)">#${{esc(n.iter_id.replace('iter-', ''))}}</text>
      </g>`;
  }});
  const line = pts.length >= 2 ? `<polyline points="${{pts.join(' ')}}" fill="none" stroke="var(--success)" stroke-width="2" />` : "";
  return `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%; height:166px; display:block;">${{grid}}${{bars}}${{line}}<text x="${{padL}}" y="12" fill="var(--muted-foreground)" font-size="10">${{esc(DATA.campaign.primary_metric_name)}} (${{esc(DATA.campaign.primary_metric_unit)}})</text></svg>`;
}}

function renderInspector(node) {{
  if (!node) return "<div class='hint-text'>Select a node in the DAG above.</div>";
  const byId = Object.fromEntries(DATA.nodes.map(x => [x.iter_id, x]));
  const parent = byId[node.parent_id];
  const parentShapes = Object.fromEntries(((parent && parent.metrics_detail && parent.metrics_detail.shapes) || []).map(s => [s.shape, s]));
  const shapes = (node.metrics_detail && node.metrics_detail.shapes) || [];
  const nsysEv = (node.evidences || []).find(e => e.kind === "nsys");
  const ncuEv = (node.evidences || []).find(e => e.kind === "ncu");

  let body = "";
  if (inspectorTab === "decision") {{
    const tamperBanner = node.tampered
      ? `<div class="banner-warn"><strong>ANTI-TAMPER EVAL GUARD TRIGGERED</strong> — Protected eval file(s) modified: <code>${{esc((node.tamper_details || []).map(d => d.file + ':' + d.status).join(', '))}}</code>. Promotion to mainline hard-blocked.</div>`
      : "";
    const rbBanner = node.reverted_to
      ? `<div class="banner-danger"><strong>Auto-Reverted → <code>${{esc(node.reverted_to)}}</code></strong> · Snapshot permanently pinned at <code>${{esc(node.git_ref)}}</code> for post-mortem diffing.</div>`
      : "";
    const hwGpu = (node.hardware && node.hardware.gpus && node.hardware.gpus[0]) || null;
    const hwLine = hwGpu
      ? `${{hwGpu.name}} · SM ${{hwGpu.sm_clock_mhz}} MHz · ${{hwGpu.temp_c}}°C · VRAM ${{hwGpu.mem_used_mib}}/${{hwGpu.mem_total_mib}} MiB`
      : `worker=${{node.worker_id}}`;
    const phases = (node.phase_history || []).map(p => `<span class="phase-pill">${{esc(p.phase)}}</span>`).join(" → ");
    body = `
      ${{tamperBanner}}${{rbBanner}}
      <div class="kv-grid">
        <div class="kv-box"><div class="kv-k">${{t('motivation')}}</div><div class="kv-v">${{esc(node.motivation)}}</div></div>
        <div class="kv-box"><div class="kv-k">${{t('hypothesis')}}</div><div class="kv-v">${{esc(node.hypothesis)}}</div></div>
        <div class="kv-box"><div class="kv-k">${{t('gateVerdict')}}</div><div class="kv-v"><strong>${{esc(node.verdict)}}</strong> — ${{esc(node.verdict_reason)}}</div></div>
        <div class="kv-box"><div class="kv-k">${{t('lineageTel')}}</div><div class="kv-v">Parent: <code>${{esc(node.parent_id || 'none')}}</code> · Ref: <code>${{esc(node.git_ref || '-')}}</code><br/><span class="hint-text">${{esc(hwLine)}}</span></div></div>
      </div>
      <div class="banner-info"><div class="kv-k">${{t('takeaway')}}</div>${{esc(node.takeaway)}}</div>
      <div style="margin-top:9px;"><div class="kv-k">${{t('phaseLife')}}</div><div class="pill-row">${{phases}}</div></div>
    `;
  }} else if (inspectorTab === "evidence") {{
    const vBadge = node.verify_passed
      ? `<span class="badge badge-PASS">VERIFY PASS</span>`
      : `<span class="badge badge-FAIL">VERIFY FAIL</span>`;
    let shapeTbl = "";
    if (shapes.length) {{
      const rows = shapes.map(s => {{
        const ps = parentShapes[s.shape];
        const ratio = ps && ps.eff_bw_gbps ? (s.eff_bw_gbps / ps.eff_bw_gbps) : null;
        const deltaHtml = ratio != null ? `<span class="${{ratio >= 1 ? 'delta-pos' : 'delta-neg'}}">${{ratio.toFixed(2)}}x</span>` : "-";
        return `<tr><td class="mono">${{esc(s.shape)}}</td><td class="num mono">${{s.median_us.toFixed(1)}} us</td><td class="num mono"><strong>${{s.eff_bw_gbps.toFixed(1)}} GB/s</strong></td><td class="num mono">${{deltaHtml}}</td></tr>`;
      }}).join("");
      shapeTbl = `<div class="kv-k" style="margin-top:6px;">Multi-Shape GPU Benchmark</div>
        <table class="tbl"><thead><tr><th>Shape</th><th class="num">Median</th><th class="num">Eff. HBM BW</th><th class="num">vs Parent</th></tr></thead><tbody>${{rows}}</tbody></table>`;
    }}
    let nsysTbl = "";
    if (nsysEv && nsysEv.data && (nsysEv.data.kernels || []).length) {{
      const krows = nsysEv.data.kernels.slice(0, 6).map(k => `<tr><td class="mono">${{esc(k.name)}}</td><td class="num mono">${{k.time_pct.toFixed(1)}}%</td><td class="num mono">${{k.instances}}</td><td class="num mono">${{k.med_us != null ? k.med_us.toFixed(1) + ' us' : '-'}}</td><td class="num mono">${{k.avg_us.toFixed(1)}} us</td><td class="num mono">${{k.max_us != null ? k.max_us.toFixed(1) + ' us' : k.total_us.toFixed(1) + ' us'}}</td></tr>`).join("");
      nsysTbl = `<div class="kv-k" style="margin-top:8px;">Nsight Systems Profile — ${{esc(nsysEv.summary)}}</div>
        <table class="tbl"><thead><tr><th>CUDA Kernel</th><th class="num">Time %</th><th class="num">Launches</th><th class="num">Med</th><th class="num">Avg</th><th class="num">Max</th></tr></thead><tbody>${{krows}}</tbody></table>`;
      const mg = nsysEv.data.top_multi_gpu;
      if (mg && mg.per_gpu && mg.per_gpu.length > 1) {{
        const gpuRows = mg.per_gpu.map(g => `<tr><td class="mono">GPU ${{g.device_id}}${{g.device_id === mg.straggler_gpu ? ' (straggler)' : ''}}</td><td class="num mono">${{g.instances}}</td><td class="num mono">${{g.med_us.toFixed(1)}} us</td><td class="num mono">${{g.avg_us.toFixed(1)}} us</td><td class="num mono">${{g.max_us.toFixed(1)}} us</td></tr>`).join("");
        const skewMeta = mg.launch_skew_med_us != null
          ? ` · Launch Skew Med: <strong>${{mg.launch_skew_med_us.toFixed(1)}} us</strong> · Effective Wall Med: <strong>${{mg.effective_wall_med_us.toFixed(1)}} us</strong>`
          : "";
        nsysTbl += `<div class="kv-box" style="margin-top:6px;"><div class="kv-k">Multi-GPU Breakdown (${{mg.gpu_count}} GPUs · Straggler Skew ${{mg.avg_skew_ratio.toFixed(3)}}x)</div>
          <div class="hint-text" style="margin-bottom:4px;">Kernel: <code>${{esc(mg.name)}}</code>${{skewMeta}}</div>
          <table class="tbl" style="margin-bottom:0;"><thead><tr><th>Device</th><th class="num">Launches</th><th class="num">Med</th><th class="num">Avg</th><th class="num">Max</th></tr></thead><tbody>${{gpuRows}}</tbody></table></div>`;
      }}
    }}
    let ncuBox = "";
    if (ncuEv && ncuEv.data && ncuEv.data.metrics) {{
      ncuBox = `<div class="kv-box" style="margin-top:8px;"><div class="kv-k">Nsight Compute Roofline (${{esc(ncuEv.data.regime || 'Unknown')}})</div><div class="kv-v mono">${{esc(ncuEv.summary)}}</div></div>`;
    }}
    body = `
      <div class="kv-box" style="margin-bottom:8px;"><div class="kv-k">Correctness & Integrity Gate</div><div class="kv-v">${{vBadge}} <span class="mono" style="margin-left:6px;">${{esc(node.verify_summary)}}</span></div></div>
      ${{shapeTbl}}${{nsysTbl}}${{ncuBox}}
    `;
  }} else if (inspectorTab === "diff") {{
    const cmd = node.parent_id ? `git diff refs/warpline/${{node.parent_id}}..${{node.git_ref}}` : `git show ${{node.git_ref}}`;
    body = `
      <div class="hint-text">Commit <code>${{esc((node.commit_sha || '').slice(0, 8))}}</code> · Reproduce: <code>${{esc(cmd)}}</code></div>
      <div class="hint-text" style="margin-top:2px;">${{esc(node.diff_stat || '')}}</div>
      <pre class="code-pre">${{fmtDiff(node.diff_text)}}</pre>
    `;
  }} else {{
    const steps = node.exec_trace || [];
    body = steps.length
      ? steps.map((st, idx) => {{
          const artId = `art-${{node.iter_id}}-${{idx}}`;
          const errBox = st.error_excerpt
            ? `<div style="margin-bottom:6px; padding:6px 8px; border-left:3px solid var(--destructive); background:var(--destructive-surface, rgba(248,81,73,0.12));"><strong>ROOT CAUSE${{st.infra_error ? ' [INFRA_ERROR]' : ''}}:</strong>\\n${{esc(st.error_excerpt)}}</div>`
            : "";
          const fullBtn = (IS_LIVE && st.artifact_relpath)
            ? `<div style="margin-top:6px;"><button class="btn-sm" onclick="loadArtifact('${{esc(st.artifact_relpath)}}', '${{artId}}')">${{lang === 'zh' ? '查看完整日志' : 'View Full Log'}} (${{esc(st.artifact_relpath)}})</button><pre id="${{artId}}" class="code-pre" style="display:none; max-height:260px; white-space:pre-wrap;"></pre></div>`
            : "";
          return `
          <details class="trace-item" ${{st.exit_code !== 0 ? 'open' : ''}}>
            <summary class="trace-sum"><span>#${{st.step_index}} [${{esc(st.kind)}}]${{st.infra_error ? ' [INFRA]' : ''}} ${{esc(st.command.slice(0, 72))}}${{st.command.length > 72 ? "…" : ""}}</span><span>rc=${{st.exit_code}} · ${{st.duration_ms.toFixed(0)}} ms</span></summary>
            <div class="trace-body">${{errBox}}<strong>CMD:</strong> ${{esc(st.command)}}${{st.stdout_tail ? "\\n--- STDOUT ---\\n" + esc(st.stdout_tail) : ""}}${{st.stderr_tail ? "\\n--- STDERR ---\\n" + esc(st.stderr_tail) : ""}}${{fullBtn}}</div>
          </details>`;
        }}).join("")
      : "<div class='hint-text'>No L1 commands recorded.</div>";
  }}

  return `
    <div class="panel-head" style="margin-bottom:8px;">
      <div>
        <span class="mono" style="font-weight:700; font-size:14px;">${{esc(node.iter_id)}}</span>
        <span style="font-weight:700; font-size:14px; margin-left:6px;">${{esc(node.title)}}</span>
      </div>
      <div class="controls">
        <span class="badge badge-${{esc(node.verdict)}}">${{esc(node.verdict)}}</span>
        ${{node.primary_metric_value != null ? `<span class="mono" style="font-weight:700;">${{node.primary_metric_value.toFixed(1)}} ${{esc(node.primary_metric_unit)}}</span>` : ""}}
        <button class="btn-sm" onclick="jumpCompare('${{esc(node.parent_id || DATA.state.baseline_id || node.iter_id)}}', '${{esc(node.iter_id)}}')">${{t('compareParent')}}</button>
      </div>
    </div>
    <div class="subtabs">
      <button class="btn-sm ${{inspectorTab === 'decision' ? 'active' : ''}}" onclick="setInspectorTab('decision')">${{t('tabDecision')}}</button>
      <button class="btn-sm ${{inspectorTab === 'evidence' ? 'active' : ''}}" onclick="setInspectorTab('evidence')">${{t('tabEvidence')}}</button>
      <button class="btn-sm ${{inspectorTab === 'diff' ? 'active' : ''}}" onclick="setInspectorTab('diff')">${{t('tabDiff')}}</button>
      <button class="btn-sm ${{inspectorTab === 'trace' ? 'active' : ''}}" onclick="setInspectorTab('trace')">${{t('tabTrace')}} (${{(node.exec_trace || []).length}})</button>
    </div>
    ${{body}}
  `;
}}

function getComparison(a, b) {{
  if (IS_LIVE && liveCmpData && liveCmpData.iter_a.iter_id === a && liveCmpData.iter_b.iter_id === b) {{
    return liveCmpData;
  }}
  if (PRECOMPUTED_CMP[`${{a}}::${{b}}`]) return PRECOMPUTED_CMP[`${{a}}::${{b}}`];
  // Fallback client-side shape + nsys compare for arbitrary pairs offline
  const byId = Object.fromEntries(DATA.nodes.map(n => [n.iter_id, n]));
  const na = byId[a], nb = byId[b];
  if (!na || !nb) return null;
  const aS = Object.fromEntries(((na.metrics_detail && na.metrics_detail.shapes) || []).map(s => [s.shape, s]));
  const bS = Object.fromEntries(((nb.metrics_detail && nb.metrics_detail.shapes) || []).map(s => [s.shape, s]));
  const names = [...new Set([...Object.keys(aS), ...Object.keys(bS)])];
  const shape_diffs = names.map(sh => {{
    const va = aS[sh] ? aS[sh].eff_bw_gbps : null;
    const vb = bS[sh] ? bS[sh].eff_bw_gbps : null;
    const ratio = (va && vb) ? (vb / va) : null;
    return {{ shape: sh, a_val: va, b_val: vb, a_us: aS[sh]?.median_us, b_us: bS[sh]?.median_us, ratio: ratio ? +ratio.toFixed(3) : null, delta_pct: ratio ? +((ratio - 1) * 100).toFixed(2) : null }};
  }});
  const nA = (na.evidences || []).find(e => e.kind === "nsys")?.data || {{}};
  const nB = (nb.evidences || []).find(e => e.kind === "nsys")?.data || {{}};
  const overall = (na.primary_metric_value && nb.primary_metric_value) ? +(nb.primary_metric_value / na.primary_metric_value).toFixed(4) : null;
  return {{
    iter_a: na, iter_b: nb, overall_ratio: overall, overall_delta_pct: overall ? +((overall - 1) * 100).toFixed(2) : null,
    shape_diffs,
    nsys_diff: {{ a_kernels: nA.unique_kernels, b_kernels: nB.unique_kernels, a_launches: nA.total_instances, b_launches: nB.total_instances, a_total_us: nA.total_gpu_time_us, b_total_us: nB.total_gpu_time_us, a_top_kernel: (nA.kernels || [{{}}])[0], b_top_kernel: (nB.kernels || [{{}}])[0] }},
    diff_text: nb.parent_id === na.iter_id ? nb.diff_text : "(Run `warpline ui` live mode or `warpline diff " + a + " " + b + "` for arbitrary pair git diff)",
    repro_diff_cmd: `git diff refs/warpline/${{a}}..refs/warpline/${{b}}`
  }};
}}

async function fetchLiveCompare(a, b) {{
  if (!IS_LIVE || !a || !b) return;
  try {{
    const res = await fetch(`/api/compare?a=${{encodeURIComponent(a)}}&b=${{encodeURIComponent(b)}}`);
    if (res.ok) {{
      liveCmpData = await res.json();
      render();
    }}
  }} catch (e) {{}}
}}

function renderCompareView() {{
  const optsA = DATA.nodes.map(n => `<option value="${{esc(n.iter_id)}}" ${{n.iter_id === cmpA ? 'selected' : ''}}>${{esc(n.iter_id)}} [${{esc(n.verdict)}}] ${{esc(n.title.slice(0, 30))}}</option>`).join("");
  const optsB = DATA.nodes.map(n => `<option value="${{esc(n.iter_id)}}" ${{n.iter_id === cmpB ? 'selected' : ''}}>${{esc(n.iter_id)}} [${{esc(n.verdict)}}] ${{esc(n.title.slice(0, 30))}}</option>`).join("");
  const c = getComparison(cmpA, cmpB);
  if (!c) return "<div class='panel'>Select two iterations to compare.</div>";

  const shapeRows = (c.shape_diffs || []).map(s => {{
    const cls = s.delta_pct == null ? "" : (s.delta_pct >= 0 ? "delta-pos" : "delta-neg");
    const sign = s.delta_pct != null && s.delta_pct > 0 ? "+" : "";
    return `<tr>
      <td class="mono">${{esc(s.shape)}}</td>
      <td class="num mono">${{s.a_val != null ? s.a_val.toFixed(1) + " GB/s (" + s.a_us.toFixed(1) + " us)" : "-"}}</td>
      <td class="num mono">${{s.b_val != null ? s.b_val.toFixed(1) + " GB/s (" + s.b_us.toFixed(1) + " us)" : "-"}}</td>
      <td class="num mono ${{cls}}">${{s.delta_pct != null ? sign + s.delta_pct.toFixed(1) + "% (" + s.ratio.toFixed(2) + "x)" : "-"}}</td>
    </tr>`;
  }}).join("");

  const ns = c.nsys_diff || {{}};
  return `
    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">${{t('cmpTitle')}}</span>
        <div class="controls">
          <select class="select" onchange="setCmpA(this.value)">${{optsA}}</select>
          <span class="hint-text">→</span>
          <select class="select" onchange="setCmpB(this.value)">${{optsB}}</select>
        </div>
      </div>
      <div class="kv-grid">
        <div class="kv-box">
          <div class="kv-k">${{t('overallDelta')}} (${{esc(cmpA)}} → ${{esc(cmpB)}})</div>
          <div class="kv-v mono" style="font-size:15px; font-weight:700;">
            ${{c.iter_a.primary_metric_value ?? "n/a"}} → ${{c.iter_b.primary_metric_value ?? "n/a"}} ${{esc(DATA.campaign.primary_metric_unit)}}
            ${{c.overall_ratio ? `<span class="${{c.overall_ratio >= 1 ? 'delta-pos' : 'delta-neg'}}" style="margin-left:6px;">(${{c.overall_ratio.toFixed(2)}}x)</span>` : ""}}
          </div>
        </div>
        <div class="kv-box">
          <div class="kv-k">${{t('nsysDiff')}}</div>
          <div class="kv-v mono">
            Kernels: ${{ns.a_kernels ?? "-"}} → ${{ns.b_kernels ?? "-"}} · Launches: ${{ns.a_launches ?? "-"}} → ${{ns.b_launches ?? "-"}}<br/>
            Total GPU: ${{ns.a_total_us != null ? ns.a_total_us.toFixed(1) + " us" : "-"}} → ${{ns.b_total_us != null ? ns.b_total_us.toFixed(1) + " us" : "-"}}
          </div>
        </div>
      </div>
      <div class="kv-k">${{t('shapeHeatmap')}}</div>
      <table class="tbl">
        <thead><tr><th>Shape</th><th class="num">${{esc(cmpA)}}</th><th class="num">${{esc(cmpB)}}</th><th class="num">Delta (B vs A)</th></tr></thead>
        <tbody>${{shapeRows || "<tr><td colspan='4' class='hint-text'>No shared shapes</td></tr>"}}</tbody>
      </table>
      <div class="kv-k" style="margin-top:8px;">${{t('codeDiff')}} (<code>${{esc(c.repro_diff_cmd)}}</code>)</div>
      <pre class="code-pre">${{fmtDiff(c.diff_text)}}</pre>
    </div>
  `;
}}

function renderParetoView() {{
  const champs = (DATA.champions && DATA.champions.shapes) || [];
  const eligible = DATA.nodes.filter(n => n.verify_passed && !n.tampered && n.metrics_detail && (n.metrics_detail.shapes || []).length);
  const shapeList = champs.map(c => c.shape);
  const champRows = champs.map(c => `<tr>
    <td class="mono"><strong>${{esc(c.shape)}}</strong></td>
    <td class="mono">${{esc(c.iter_id)}} <span class="badge badge-${{esc(c.verdict)}}">${{esc(c.verdict)}}</span></td>
    <td>${{esc(c.title)}}</td>
    <td class="num mono delta-pos">${{c.value.toFixed(1)}} ${{esc(DATA.campaign.primary_metric_unit)}}</td>
    <td class="num mono">${{c.median_us != null ? c.median_us.toFixed(1) + " us" : "-"}}</td>
  </tr>`).join("");

  const champMap = Object.fromEntries(champs.map(c => [c.shape, c.value]));
  const matrixRows = eligible.map(n => {{
    const sm = Object.fromEntries(n.metrics_detail.shapes.map(s => [s.shape, s.eff_bw_gbps]));
    const cells = shapeList.map(sh => {{
      const v = sm[sh];
      if (v == null) return "<td class='num'>-</td>";
      const pct = champMap[sh] ? (v / champMap[sh]) * 100 : 100;
      const isWin = pct >= 99.8;
      const bg = isWin ? "color-mix(in srgb, var(--success) 24%, transparent)" : (pct >= 90 ? "color-mix(in srgb, var(--info) 14%, transparent)" : "var(--destructive-surface, rgba(248,81,73,0.14))");
      return `<td class="num"><span class="heat-cell" style="background:${{bg}}">${{v.toFixed(1)}}${{isWin ? " ★" : ""}}</span></td>`;
    }}).join("");
    return `<tr><td class="mono">${{esc(n.iter_id)}} <span class="badge badge-${{esc(n.verdict)}}">${{esc(n.verdict)}}</span></td>${{cells}}</tr>`;
  }}).join("");

  const dispatchBanner = DATA.champions && DATA.champions.dispatch_hint
    ? `<div class="banner-info"><strong>Pareto Dispatch Opportunity:</strong> ${{esc(DATA.champions.dispatch_hint)}}</div>`
    : "";

  return `
    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">${{t('paretoTitle')}}</span>
        <span class="hint-text">${{t('paretoHint')}}</span>
      </div>
      <table class="tbl">
        <thead><tr><th>Shape</th><th>Champion</th><th>Strategy</th><th class="num">Best Metric</th><th class="num">Median Latency</th></tr></thead>
        <tbody>${{champRows}}</tbody>
      </table>
      ${{dispatchBanner}}
    </div>
    <div class="panel">
      <div class="panel-head"><span class="panel-title">${{t('matrixTitle')}} (${{esc(DATA.campaign.primary_metric_unit)}})</span></div>
      <table class="tbl">
        <thead><tr><th>Iteration</th>${{shapeList.map(s => `<th class="num mono">${{esc(s)}}</th>`).join("")}}</tr></thead>
        <tbody>${{matrixRows}}</tbody>
      </table>
    </div>
  `;
}}

async function submitHint(ev) {{
  ev.preventDefault();
  const txt = document.getElementById("hintInput").value.trim();
  const action = document.getElementById("hintAction").value;
  if (!txt) return;
  if (IS_LIVE) {{
    const res = await fetch("/api/hints", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ text: txt, action, target_iter_id: selectedId }})
    }});
    if (res.ok) {{
      document.getElementById("hintInput").value = "";
      await refreshLiveState();
    }}
  }}
}}

function renderMemoryView() {{
  const hints = DATA.hints || [];
  const hintCards = hints.length
    ? hints.map(h => `<div class="hint-card"><div><span class="badge badge-BRANCH">${{esc(h.action.toUpperCase())}}</span> <span style="margin-left:6px;">${{esc(h.text)}}</span></div><span class="hint-text mono">${{esc(h.author)}} · ${{esc(h.timestamp.slice(11, 19))}}</span></div>`).join("")
    : "<div class='hint-text'>No human steering hints yet. Add one via CLI (`warpline hint ...`) or live UI.</div>";

  const formHtml = IS_LIVE
    ? `<form onsubmit="submitHint(event)" class="controls" style="margin-top:8px;">
        <select id="hintAction" class="select">
          <option value="hint">Hint</option>
          <option value="fork_directive">Fork Directive</option>
          <option value="dead_end">Mark Dead-End</option>
          <option value="pin_golden">Pin Golden</option>
        </select>
        <input id="hintInput" class="input" style="flex:1; min-width:220px;" placeholder="${{esc(t('hintPh'))}}" />
        <button class="btn-primary" type="submit">${{t('injectBtn')}}</button>
      </form>`
    : `<div class="hint-text" style="margin-top:6px;">Run <code>warpline ui</code> for live hint injection via SSE.</div>`;

  return `
    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">${{t('hintsTitle')}}</span>
        <span class="hint-text">${{t('hintsSub')}}</span>
      </div>
      ${{hintCards}}
      ${{formHtml}}
    </div>
    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">${{t('memTitle')}}</span>
        <span class="hint-text">${{t('memSub')}}</span>
      </div>
      <pre class="code-pre" style="max-height:360px; white-space:pre-wrap;">${{esc(DATA.memory_markdown || "")}}</pre>
    </div>
  `;
}}

function selectNode(id) {{ selectedId = id; render(); }}
function setView(v) {{
  activeView = v;
  if (v === "compare" && IS_LIVE) fetchLiveCompare(cmpA, cmpB);
  render();
}}
function setInspectorTab(t) {{ inspectorTab = t; render(); }}
function toggleHideReverts() {{ hideReverts = !hideReverts; render(); }}
function setSearch(val) {{ searchQuery = val; render(); }}
function setCmpA(v) {{ cmpA = v; if (IS_LIVE) fetchLiveCompare(cmpA, cmpB); render(); }}
function setCmpB(v) {{ cmpB = v; if (IS_LIVE) fetchLiveCompare(cmpA, cmpB); render(); }}
function jumpCompare(a, b) {{
  cmpA = a; cmpB = b; activeView = "compare";
  if (IS_LIVE) fetchLiveCompare(cmpA, cmpB);
  render();
}}

function render() {{
  const c = DATA.campaign, st = DATA.state, nodes = DATA.nodes || [];
  const byId = Object.fromEntries(nodes.map(n => [n.iter_id, n]));
  const base = byId[st.baseline_id], best = byId[st.best_id];
  const keeps = nodes.filter(n => n.verdict === "KEEP").length;
  const revs = nodes.filter(n => n.verdict === "REVERT" || n.verdict === "FAILED").length;
  const tamps = nodes.filter(n => n.verdict === "TAMPERED").length;
  const brs = nodes.filter(n => n.verdict === "BRANCH").length;
  const speedup = best && best.speedup_vs_baseline ? `${{best.speedup_vs_baseline.toFixed(2)}}x` : "1.00x";
  const gpu = (c.environment && c.environment.gpu) || "GPU";
  const guardStatus = tamps > 0 ? `${{tamps}} Tamper Blocked` : `Eval Guard: CLEAN`;
  const visNodes = filteredNodes();
  const selNode = byId[selectedId] || best || nodes[nodes.length - 1];

  let mainBody = "";
  if (activeView === "dag") {{
    mainBody = `
      <div class="panel">
        <div class="panel-head">
          <div><span class="panel-title">${{t('dagTitle')}}</span> <span class="hint-text" style="margin-left:6px;">${{t('dagHint')}}</span></div>
          <div class="controls">
            <input class="input" style="width:170px;" value="${{esc(searchQuery)}}" oninput="setSearch(this.value)" placeholder="${{esc(t('searchPh'))}}" />
            <button class="btn-sm ${{hideReverts ? 'active' : ''}}" onclick="toggleHideReverts()">${{hideReverts ? t('showingMainline') : t('hideReverts')}}</button>
          </div>
        </div>
        <div class="legend" style="margin-bottom:8px;">
          <span class="legend-item"><span class="dot" style="background:var(--info)"></span>${{t('legBase')}}</span>
          <span class="legend-item"><span class="dot" style="background:var(--success)"></span>${{t('legKeep')}}</span>
          <span class="legend-item"><span class="dot" style="background:var(--destructive)"></span>${{t('legRevert')}}</span>
          <span class="legend-item"><span class="dot" style="background:var(--warning)"></span>${{t('legTamper')}}</span>
          <span class="legend-item"><span class="dot" style="background:var(--chart-5)"></span>${{t('legBranch')}}</span>
        </div>
        <div class="dag-wrap">${{renderDagSvg(visNodes)}}</div>
      </div>
      <div class="panel">
        <div class="panel-head">
          <span class="panel-title">${{t('frontierTitle')}}</span>
          <span class="hint-text">${{esc(c.goal)}}</span>
        </div>
        <div class="chart-box">${{renderFrontierChart(nodes)}}</div>
      </div>
      <div class="panel">${{renderInspector(selNode)}}</div>
    `;
  }} else if (activeView === "compare") {{
    mainBody = renderCompareView();
  }} else if (activeView === "pareto") {{
    mainBody = renderParetoView();
  }} else {{
    mainBody = renderMemoryView();
  }}

  document.getElementById("app").innerHTML = `
    <div class="topbar">
      <div class="brand-row">
        <span class="brand-pill">WARPLINE</span>
        <span class="brand-name">${{esc(c.project_name)}}</span>
      </div>
      <div class="controls">
        <button class="btn-sm" onclick="toggleLang()">${{lang === 'zh' ? '中 / EN' : 'EN / 中'}}</button>
        <div class="live-pill">
          <span class="live-dot" style="background:${{st.active_iter_id ? 'var(--warning)' : 'var(--success)'}}"></span>
          <span>${{st.active_iter_id ? 'ACTIVE: ' + esc(st.active_iter_id) : (IS_LIVE ? 'LIVE SSE' : 'SNAPSHOT')}} · ${{esc(guardStatus)}}</span>
        </div>
      </div>
    </div>

    <div class="kpi-strip">
      <div class="kpi-card">
        <div class="kpi-label">${{t('peakSpeedup')}}</div>
        <div class="kpi-val" style="color:var(--success)">${{speedup}}</div>
        <div class="kpi-sub">${{base && base.primary_metric_value ? fmtNum(base.primary_metric_value) : "-"}} → ${{best && best.primary_metric_value ? fmtNum(best.primary_metric_value) : "-"}} ${{esc(c.primary_metric_unit)}}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">${{t('champion')}}</div>
        <div class="kpi-val mono">${{esc(st.best_id || "-")}}</div>
        <div class="kpi-sub">${{best ? esc(best.title) : ""}}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">${{t('nodesBudget')}}</div>
        <div class="kpi-val">${{nodes.length}} <span style="font-size:11.5px; font-weight:500; color:var(--muted-foreground)">(${{keeps}}K / ${{revs}}R / ${{tamps}}T / ${{brs}}B)</span></div>
        <div class="kpi-sub">${{t('pinnedRefs')}}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">${{t('gpuTarget')}}</div>
        <div class="kpi-val" style="font-size:14px; margin-top:5px;">${{esc(gpu)}}</div>
        <div class="kpi-sub">${{esc((c.environment && c.environment.conda_env) || 'local')}} · non-root</div>
      </div>
    </div>

    <div class="nav-bar">
      <button class="nav-btn ${{activeView === 'dag' ? 'active' : ''}}" onclick="setView('dag')">${{t('navDag')}}</button>
      <button class="nav-btn ${{activeView === 'compare' ? 'active' : ''}}" onclick="setView('compare')">${{t('navCompare')}}</button>
      <button class="nav-btn ${{activeView === 'pareto' ? 'active' : ''}}" onclick="setView('pareto')">${{t('navPareto')}}</button>
      <button class="nav-btn ${{activeView === 'memory' ? 'active' : ''}}" onclick="setView('memory')">${{t('navMemory')}} (${{(DATA.hints || []).length}})</button>
    </div>

    ${{mainBody}}
  `;
}}

async function loadArtifact(relpath, elemId) {{
  const el = document.getElementById(elemId);
  if (!el) return;
  el.style.display = "block";
  el.textContent = "Loading " + relpath + "...";
  try {{
    const res = await fetch(`/api/artifact?path=${{encodeURIComponent(relpath)}}`);
    if (res.ok) {{
      const j = await res.json();
      el.textContent = j.content + (j.truncated ? "\\n... [truncated]" : "");
    }} else {{
      el.textContent = "Failed to load artifact (" + res.status + ")";
    }}
  }} catch (e) {{
    el.textContent = "Error: " + e;
  }}
}}

async function refreshLiveState() {{
  if (!IS_LIVE) return;
  const res = await fetch("/api/state");
  if (res.ok) {{
    DATA = await res.json();
    render();
  }}
}}

if (IS_LIVE && typeof EventSource !== "undefined") {{
  const es = new EventSource("/api/events");
  es.onmessage = () => refreshLiveState();
}}

render();
</script>
</body>
</html>
"""
