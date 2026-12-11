"""Academic, minimalist interactive Studio UI for Warpline (live SSE / standalone / T3 inline).

Design language:
- Editorial / academic lab notebook aesthetic (archival paper light default + slate dark toggle,
  serif headings, LaTeX booktabs tables, hairline rules, generous breathing room).
- Wide full-width desktop layout (up to 1480px) with a GitHub/Linear-grade multi-file Git Diff
  workbench: searchable file tree sidebar, Unified & Split (side-by-side) diff modes, single-file
  focus, collapsible files, exact line-number gutters, and full-screen Zen diff expansion.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from ..core.engine import WarplineEngine


_STANDALONE_THEME_CSS = """
:root, :root[data-theme="light"] {
  --background: #faf9f5;
  --foreground: #181a1f;
  --muted: #f3f1eb;
  --muted-foreground: #5f6672;
  --card: #ffffff;
  --card-foreground: #181a1f;
  --secondary: #f0eee8;
  --secondary-foreground: #2c313a;
  --border: #e5e2da;
  --rule-strong: #262930;
  --primary: #1d4ed8;
  --primary-foreground: #ffffff;
  --accent: #1e3a5f;
  --accent-surface: rgba(29, 78, 216, 0.08);
  --success: #166534;
  --success-surface: #ecfdf3;
  --destructive: #991b1b;
  --destructive-surface: #fef2f2;
  --warning: #9a3412;
  --warning-surface: #fff7ed;
  --info: #1e40af;
  --info-surface: #eff6ff;
  --code-background: #f7f6f2;
  --diff-add-bg: #edf9f0;
  --diff-add-gutter: #daf2e1;
  --diff-del-bg: #fdf0f0;
  --diff-del-gutter: #f9dcdc;
  --diff-hunk-bg: #f1f5f9;
  --chart-1: #1e3a5f;
  --chart-2: #166534;
  --chart-3: #9a3412;
  --chart-4: #991b1b;
  --chart-5: #6b21a8;
  --radius: 6px;
  --font-serif: "Newsreader", "Source Serif 4", "Noto Serif SC", "Songti SC", Georgia, "Times New Roman", serif;
  --font-sans: -apple-system, BlinkMacSystemFont, "Inter", "PingFang SC", "Hiragino Sans GB", "Segoe UI", sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, "JetBrains Mono", "SF Mono", Menlo, Consolas, monospace;
}
:root[data-theme="dark"] {
  --background: #111317;
  --foreground: #e6e8ec;
  --muted: #181b21;
  --muted-foreground: #939aa6;
  --card: #161920;
  --card-foreground: #e6e8ec;
  --secondary: #1e222b;
  --secondary-foreground: #cfd4dc;
  --border: #2a2f3a;
  --rule-strong: #c8cdd6;
  --primary: #7aa2f7;
  --primary-foreground: #111317;
  --accent: #89b4fa;
  --accent-surface: rgba(122, 162, 247, 0.14);
  --success: #56c271;
  --success-surface: rgba(86, 194, 113, 0.14);
  --destructive: #ef6b73;
  --destructive-surface: rgba(239, 107, 115, 0.14);
  --warning: #e0af68;
  --warning-surface: rgba(224, 175, 104, 0.15);
  --info: #7aa2f7;
  --info-surface: rgba(122, 162, 247, 0.13);
  --code-background: #0e1015;
  --diff-add-bg: rgba(46, 160, 67, 0.14);
  --diff-add-gutter: rgba(46, 160, 67, 0.24);
  --diff-del-bg: rgba(248, 81, 73, 0.14);
  --diff-del-gutter: rgba(248, 81, 73, 0.24);
  --diff-hunk-bg: rgba(122, 162, 247, 0.10);
  --chart-1: #7aa2f7;
  --chart-2: #56c271;
  --chart-3: #e0af68;
  --chart-4: #ef6b73;
  --chart-5: #bb9af7;
}
html, body {
  background: var(--background);
  color: var(--foreground);
  font-family: var(--font-sans);
  margin: 0;
  padding: 28px 36px 56px 36px;
  -webkit-font-smoothing: antialiased;
}
@media (max-width: 720px) {
  html, body { padding: 14px 14px 36px 14px; }
}
.wl-app {
  max-width: 1480px;
  margin: 0 auto;
}
"""


_COMMON_CSS = """
* { box-sizing: border-box; }
.wl-app {
  --font-serif-eff: var(--font-serif, "Newsreader", "Source Serif 4", "Noto Serif SC", "Songti SC", Georgia, serif);
  --rule-eff: var(--rule-strong, var(--foreground));
  --add-bg: var(--diff-add-bg, color-mix(in srgb, var(--success) 12%, transparent));
  --add-gut: var(--diff-add-gutter, color-mix(in srgb, var(--success) 20%, transparent));
  --del-bg: var(--diff-del-bg, color-mix(in srgb, var(--destructive) 12%, transparent));
  --del-gut: var(--diff-del-gutter, color-mix(in srgb, var(--destructive) 20%, transparent));
  --hunk-bg: var(--diff-hunk-bg, color-mix(in srgb, var(--info) 9%, transparent));
  font-family: var(--font-sans);
  color: var(--foreground);
  font-size: 13.5px;
  line-height: 1.58;
  display: flex;
  flex-direction: column;
  gap: 20px;
}

/* Academic Masthead */
.masthead {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 16px;
  flex-wrap: wrap;
  padding-bottom: 14px;
  border-bottom: 1.5px solid var(--rule-eff);
}
.masthead-left {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}
.kicker {
  font-family: var(--font-mono);
  font-size: 10.5px;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--muted-foreground);
  display: flex;
  align-items: center;
  gap: 8px;
}
.kicker-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  display: inline-block;
}
.paper-title {
  font-family: var(--font-serif-eff);
  font-size: 24px;
  font-weight: 600;
  letter-spacing: -0.015em;
  line-height: 1.2;
  margin: 0;
  color: var(--foreground);
}
.paper-subtitle {
  font-size: 13px;
  color: var(--muted-foreground);
  margin: 2px 0 0 0;
  max-width: 820px;
}

/* Editorial Abstract Metric Strip (hairline separated, zero loud cards) */
.metric-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  border-bottom: 1px solid var(--border);
  padding-bottom: 14px;
  gap: 0;
}
@media (max-width: 720px) {
  .metric-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 12px; }
}
.metric-cell {
  padding: 2px 18px 2px 0;
  border-right: 1px solid var(--border);
  margin-right: 18px;
  min-width: 0;
}
.metric-cell:last-child { border-right: none; margin-right: 0; padding-right: 0; }
.metric-label {
  font-size: 10.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--muted-foreground);
}
.metric-val {
  font-family: var(--font-serif-eff);
  font-size: 22px;
  font-weight: 600;
  line-height: 1.25;
  margin-top: 2px;
  font-variant-numeric: tabular-nums;
}
.metric-sub {
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--muted-foreground);
  margin-top: 2px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

/* Underline Academic Navigation Tabs */
.nav-tabs {
  display: flex;
  gap: 24px;
  border-bottom: 1px solid var(--border);
  flex-wrap: wrap;
}
.nav-tab {
  background: none;
  border: none;
  border-bottom: 2px solid transparent;
  padding: 6px 2px 10px 2px;
  margin-bottom: -1px;
  font-size: 13px;
  font-weight: 500;
  color: var(--muted-foreground);
  cursor: pointer;
  font-family: var(--font-sans);
  transition: color 0.15s ease, border-color 0.15s ease;
}
.nav-tab:hover { color: var(--foreground); }
.nav-tab.active {
  color: var(--foreground);
  font-weight: 600;
  border-bottom-color: var(--primary);
}

/* Sections (quiet archival paper panels) */
.section {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px 22px;
}
.section-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}
.section-title {
  font-family: var(--font-serif-eff);
  font-size: 16.5px;
  font-weight: 600;
  color: var(--foreground);
  letter-spacing: -0.01em;
}
.fig-label {
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted-foreground);
  margin-right: 8px;
}
.hint-text {
  font-size: 11.5px;
  color: var(--muted-foreground);
}
.controls {
  display: flex;
  gap: 8px;
  align-items: center;
  flex-wrap: wrap;
}
.input, .select {
  background: var(--card);
  color: var(--foreground);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 5px 10px;
  font-size: 12px;
  font-family: var(--font-sans);
}
.input:focus, .select:focus {
  outline: none;
  border-color: var(--primary);
}
.btn-sm {
  background: transparent;
  color: var(--secondary-foreground);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 4px 10px;
  font-size: 11.5px;
  font-weight: 500;
  cursor: pointer;
  font-family: var(--font-sans);
  transition: background 0.12s ease, border-color 0.12s ease;
}
.btn-sm:hover { background: var(--muted); }
.btn-sm.active {
  background: var(--accent-surface, color-mix(in srgb, var(--primary) 12%, transparent));
  color: var(--primary);
  border-color: var(--primary);
  font-weight: 600;
}
.btn-primary {
  background: var(--primary);
  color: var(--primary-foreground);
  border: 1px solid var(--primary);
  border-radius: 5px;
  padding: 5px 13px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
}

/* Subtle Academic Tags */
.badge {
  display: inline-block;
  font-size: 10px;
  font-weight: 600;
  padding: 1.5px 6px;
  border-radius: 3px;
  font-family: var(--font-mono);
  letter-spacing: 0.03em;
  text-transform: uppercase;
}
.badge-KEEP, .badge-PASS { background: var(--success-surface, color-mix(in srgb, var(--success) 12%, transparent)); color: var(--success); border: 1px solid color-mix(in srgb, var(--success) 30%, transparent); }
.badge-BASELINE { background: var(--info-surface, color-mix(in srgb, var(--info) 12%, transparent)); color: var(--info); border: 1px solid color-mix(in srgb, var(--info) 30%, transparent); }
.badge-REVERT, .badge-FAILED, .badge-FAIL { background: var(--destructive-surface, color-mix(in srgb, var(--destructive) 12%, transparent)); color: var(--destructive); border: 1px solid color-mix(in srgb, var(--destructive) 30%, transparent); }
.badge-INFRA_ERROR, .badge-ABORTED { background: var(--muted); color: var(--muted-foreground); border: 1px solid var(--border); }
.badge-TAMPERED { background: var(--warning-surface, color-mix(in srgb, var(--warning) 14%, transparent)); color: var(--warning); border: 1px solid color-mix(in srgb, var(--warning) 35%, transparent); }
.badge-BRANCH { background: color-mix(in srgb, var(--chart-5) 11%, transparent); color: var(--chart-5); border: 1px solid color-mix(in srgb, var(--chart-5) 30%, transparent); }

/* DAG & Frontier */
.legend {
  display: flex;
  gap: 14px;
  flex-wrap: wrap;
  font-size: 11px;
  color: var(--muted-foreground);
  margin-bottom: 10px;
}
.legend-item { display: inline-flex; align-items: center; gap: 5px; }
.dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
.dag-wrap { width: 100%; overflow-x: auto; padding: 4px 0; }
.dag-node { cursor: pointer; }
.dag-node:hover rect.node-bg { stroke-width: 2; }
.chart-box { width: 100%; height: 185px; }

/* Two-Column Academic Grid for Overview (DAG + Frontier side-by-side on wide screens) */
.overview-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.45fr) minmax(0, 1fr);
  gap: 18px;
}
@media (max-width: 1020px) {
  .overview-grid { grid-template-columns: 1fr; }
}

/* Sub-tabs inside Inspector */
.subtabs {
  display: flex;
  gap: 18px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 16px;
  flex-wrap: wrap;
}
.subtab {
  background: none;
  border: none;
  border-bottom: 2px solid transparent;
  padding: 5px 1px 8px 1px;
  margin-bottom: -1px;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--muted-foreground);
  cursor: pointer;
}
.subtab:hover { color: var(--foreground); }
.subtab.active { color: var(--primary); font-weight: 600; border-bottom-color: var(--primary); }

/* Definition Grid (Decision Tab) */
.def-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px 24px;
  margin-bottom: 14px;
}
@media (max-width: 680px) { .def-grid { grid-template-columns: 1fr; } }
.def-item {
  border-top: 1px solid var(--border);
  padding-top: 9px;
}
.kv-k {
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 600;
  color: var(--muted-foreground);
  text-transform: uppercase;
  letter-spacing: 0.06em;
  margin-bottom: 4px;
}
.kv-v { font-size: 13px; color: var(--foreground); }
.takeaway-quote {
  border-left: 2.5px solid var(--primary);
  background: var(--muted);
  padding: 11px 16px;
  border-radius: 0 var(--radius) var(--radius) 0;
  font-family: var(--font-serif-eff);
  font-size: 14.5px;
  line-height: 1.55;
  margin-top: 6px;
}
.banner-warn {
  background: var(--warning-surface);
  border-left: 3px solid var(--warning);
  padding: 9px 13px;
  margin-bottom: 12px;
  font-size: 12.5px;
}
.banner-danger {
  background: var(--destructive-surface);
  border-left: 3px solid var(--destructive);
  padding: 9px 13px;
  margin-bottom: 12px;
  font-size: 12.5px;
}
.banner-info {
  background: var(--muted);
  border-left: 3px solid var(--primary);
  padding: 9px 13px;
  margin-top: 10px;
  font-size: 12.5px;
}

/* LaTeX booktabs Tables */
.tbl {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
  margin: 8px 0 14px 0;
  border-top: 1.5px solid var(--rule-eff);
  border-bottom: 1.5px solid var(--rule-eff);
}
.tbl thead th {
  text-align: left;
  padding: 7px 10px;
  border-bottom: 1px solid var(--border);
  font-size: 11px;
  font-weight: 600;
  color: var(--muted-foreground);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.tbl tbody td {
  padding: 7px 10px;
  border-bottom: 1px solid color-mix(in srgb, var(--border) 55%, transparent);
  font-variant-numeric: tabular-nums;
}
.tbl tbody tr:last-child td { border-bottom: none; }
.tbl tbody tr:hover { background: color-mix(in srgb, var(--muted) 65%, transparent); }
.tbl th.num, .tbl td.num { text-align: right; }
.mono { font-family: var(--font-mono); font-size: 12px; }
.delta-pos { color: var(--success); font-weight: 600; }
.delta-neg { color: var(--destructive); font-weight: 600; }

/* Code Blocks & L1 Traces */
.code-pre {
  background: var(--code-background);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 12px 14px;
  font-family: var(--font-mono);
  font-size: 11.5px;
  line-height: 1.52;
  overflow-x: auto;
  max-height: 420px;
  overflow-y: auto;
  white-space: pre;
  margin: 8px 0 0 0;
}
.trace-item {
  border: 1px solid var(--border);
  border-radius: var(--radius);
  margin-bottom: 8px;
  background: var(--card);
  overflow: hidden;
}
.trace-sum {
  padding: 8px 12px;
  cursor: pointer;
  display: flex;
  justify-content: space-between;
  gap: 10px;
  font-family: var(--font-mono);
  font-size: 11.5px;
  background: var(--muted);
}
.trace-body {
  padding: 10px 14px;
  border-top: 1px solid var(--border);
  background: var(--code-background);
  font-family: var(--font-mono);
  font-size: 11.5px;
  white-space: pre-wrap;
  word-break: break-word;
  max-height: 240px;
  overflow-y: auto;
}
.pill-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
.phase-pill {
  font-size: 10.5px;
  font-family: var(--font-mono);
  background: var(--muted);
  color: var(--secondary-foreground);
  padding: 2px 7px;
  border-radius: 3px;
  border: 1px solid var(--border);
}
.heat-cell {
  border-radius: 3px;
  padding: 2px 7px;
  display: inline-block;
  font-family: var(--font-mono);
  font-size: 11.5px;
}
.hint-card {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  background: var(--muted);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 9px 13px;
  margin-bottom: 8px;
}

/* ===================================================================== */
/* Wide Multi-File Git Diff Workbench (Large-Repo / Multi-File Friendly) */
/* ===================================================================== */
.diff-toolbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  padding: 9px 12px;
  background: var(--muted);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  margin-bottom: 12px;
}
.diff-workbench {
  display: grid;
  grid-template-columns: 280px minmax(0, 1fr);
  gap: 14px;
  align-items: start;
}
.diff-workbench.no-sidebar {
  grid-template-columns: minmax(0, 1fr);
}
@media (max-width: 860px) {
  .diff-workbench { grid-template-columns: minmax(0, 1fr); }
}
.diff-sidebar {
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--card);
  position: sticky;
  top: 14px;
  max-height: 760px;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
.diff-sidebar-head {
  padding: 8px 10px;
  border-bottom: 1px solid var(--border);
  background: var(--muted);
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.diff-file-list {
  overflow-y: auto;
  padding: 4px;
}
.diff-file-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  padding: 6px 8px;
  border-radius: 4px;
  cursor: pointer;
  font-size: 11.5px;
  border: 1px solid transparent;
}
.diff-file-item:hover { background: var(--muted); }
.diff-file-item.active {
  background: var(--accent-surface, color-mix(in srgb, var(--primary) 10%, transparent));
  border-color: color-mix(in srgb, var(--primary) 35%, transparent);
}
.diff-file-name {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-family: var(--font-mono);
  font-size: 11px;
}
.diff-file-dir {
  color: var(--muted-foreground);
  font-size: 10px;
  display: block;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.diff-file-stats {
  font-family: var(--font-mono);
  font-size: 10.5px;
  white-space: nowrap;
  flex-shrink: 0;
}
.diff-main {
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.diff-file-card {
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--card);
  overflow: hidden;
}
.diff-file-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  padding: 8px 12px;
  background: var(--muted);
  border-bottom: 1px solid var(--border);
  cursor: pointer;
  user-select: none;
}
.diff-file-path {
  font-family: var(--font-mono);
  font-size: 12px;
  font-weight: 600;
  color: var(--foreground);
  word-break: break-all;
}
.diff-scroll {
  width: 100%;
  overflow-x: auto;
  overflow-y: auto;
  max-height: 680px;
  background: var(--code-background);
}
.diff-table {
  width: 100%;
  border-collapse: collapse;
  font-family: var(--font-mono);
  font-size: 11.5px;
  line-height: 1.55;
  table-layout: auto;
}
.diff-table.split-table {
  table-layout: fixed;
}
.diff-table td {
  padding: 0 8px;
  vertical-align: top;
  white-space: pre;
}
.diff-table.wrap-lines td.diff-code,
.diff-table.wrap-lines td.diff-split-code {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.diff-ln {
  width: 46px;
  min-width: 44px;
  text-align: right;
  color: var(--muted-foreground);
  user-select: none;
  border-right: 1px solid color-mix(in srgb, var(--border) 70%, transparent);
  font-size: 10.5px;
  opacity: 0.78;
}
.diff-code {
  width: 100%;
}
.diff-split-code {
  border-right: 1px solid var(--border);
  overflow: hidden;
}
.diff-row-add { background: var(--add-bg); }
.diff-row-add .diff-ln { background: var(--add-gut); color: var(--success); opacity: 1; }
.diff-row-del { background: var(--del-bg); }
.diff-row-del .diff-ln { background: var(--del-gut); color: var(--destructive); opacity: 1; }
.diff-row-hunk { background: var(--hunk-bg); color: var(--info); }
.diff-row-hunk td { padding: 4px 8px; font-size: 11px; border-top: 1px solid var(--border); border-bottom: 1px solid var(--border); }
.diff-cell-add { background: var(--add-bg); }
.diff-cell-add-ln { background: var(--add-gut); color: var(--success); opacity: 1; }
.diff-cell-del { background: var(--del-bg); }
.diff-cell-del-ln { background: var(--del-gut); color: var(--destructive); opacity: 1; }
.diff-cell-empty { background: color-mix(in srgb, var(--muted) 55%, transparent); }

/* Full-Screen Zen Diff Overlay (for huge multi-file diffs) */
.zen-overlay {
  position: fixed;
  inset: 0;
  z-index: 9999;
  background: var(--background);
  padding: 18px 24px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.zen-overlay .diff-scroll { max-height: none; }
.zen-overlay .diff-sidebar { max-height: 780px; }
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
      - 'live': connects to Warpline local HTTP + SSE server (`/api/events`, `/api/compare`, `/api/hints`, `/api/artifact`)
      - 'standalone': offline single-file archival paper HTML with precomputed comparisons
      - 't3': inline HTML strictly adhering to T3 Code theme CSS variables and layout rules
    """
    payload = engine.full_payload()
    precomputed = {} if mode == "live" else _build_embedded_comparisons(engine, payload)
    data_json = json.dumps(payload, ensure_ascii=False).replace("</script>", "<\\/script>")
    cmp_json = json.dumps(precomputed, ensure_ascii=False).replace("</script>", "<\\/script>")
    extra_css = _STANDALONE_THEME_CSS if mode in ("standalone", "live") else ""
    is_live = "true" if mode == "live" else "false"
    is_t3 = "true" if mode == "t3" else "false"
    title = f"Warpline — {payload['campaign'].get('project_name', 'GPU Experiment Notebook')}"

    return f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="light">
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
const IS_T3 = {is_t3};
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

let activeView = "dag"; // dag | compare | pareto | memory
let inspectorTab = "decision"; // decision | evidence | diff | trace
let lang = "zh"; // zh | en
let theme = "light"; // light | dark (standalone/live only)
let hideReverts = false;
let searchQuery = "";
let selectedId = DATA.state.best_id || (DATA.nodes.length ? DATA.nodes[DATA.nodes.length - 1].iter_id : null);
let cmpA = DATA.state.baseline_id || (DATA.nodes[0] ? DATA.nodes[0].iter_id : "");
let cmpB = DATA.state.best_id || (DATA.nodes.length ? DATA.nodes[DATA.nodes.length - 1].iter_id : "");
let liveCmpData = null;

// Multi-file Git Diff workbench state (preserved across SSE updates!)
let diffViewMode = "split"; // split | unified
let diffWrapLines = true;   // clean 50/50 split wrapping without horizontal clipping
let diffFocusOnly = false;  // false = show all files; true = focus selected file
let diffSidebarOpen = true;
let diffFileFilter = "";
let diffSelectedFile = "";
let diffCollapsed = {{}}; // path -> true
let diffZenContext = null; // null | "inspector" | "compare"
let draftHintText = "";

const I18N = {{
  zh: {{
    peakSpeedup: "主干峰值加速",
    champion: "当前最优节点",
    nodesBudget: "实验节点 (留/退/拦/抖)",
    gpuTarget: "硬件环境",
    pinnedRefs: "所有分支均钉死在 refs/warpline/*",
    navDag: "1. 实验演化与详情",
    navCompare: "2. A/B 全维对比",
    navPareto: "3. 帕累托与分 Shape 矩阵",
    navMemory: "4. Agent 记忆与干预",
    dagTitle: "实验演化树",
    dagHint: "点击节点查看动机、证据、代码 Diff 与回滚路径",
    searchPh: "筛选节点 / 内核 / 标签...",
    hideReverts: "仅看主干",
    showingMainline: "显示全部",
    legBase: "基线",
    legKeep: "保留",
    legRevert: "回滚",
    legInfra: "集群抖动",
    legTamper: "防作弊拦截",
    legBranch: "分支",
    frontierTitle: "主干性能前沿",
    compareParent: "与父节点对比",
    tabDecision: "动机与裁决",
    tabEvidence: "Profile 与指标",
    tabDiff: "代码 Diff",
    tabTrace: "L1 命令日志",
    motivation: "研究动机 (Motivation)",
    hypothesis: "物理/系统假设 (Hypothesis)",
    gateVerdict: "门禁裁决 (Gate Verdict)",
    lineageTel: "血缘与硬件遥测",
    takeaway: "蒸馏工程结论",
    phaseLife: "生命周期流转",
    cmpTitle: "任意两版 A/B 全维对比",
    overallDelta: "综合指标变化",
    nsysDiff: "Nsight Systems 对比",
    shapeHeatmap: "分 Shape 延迟与带宽对比",
    codeDiff: "多文件代码变更",
    paretoTitle: "分 Shape 冠军与帕累托前沿",
    paretoHint: "跨所有通过验证的版本自动识别各 Shape 区间最优实现",
    matrixTitle: "迭代 × Shape 性能矩阵",
    hintsTitle: "人工实时指导 (Human Steering)",
    hintsSub: "写入后自动同步到 MCP warpline_get_memory",
    hintPh: "给下一轮 Agent 注入工程指导（例如：试试 float4 向量化加载，跳过 16 CTA）...",
    injectBtn: "注入指令",
    memTitle: "防鬼打墙 Agent 记忆简报",
    memSub: "包含当前最优、人工指令、分 Shape 冠军与已证伪死胡同",
    diffFiles: "变更文件",
    diffFilterPh: "搜索文件路径...",
    diffSplit: "左右并排",
    diffUnified: "单栏统一",
    diffFocus: "单文件聚焦",
    diffAllFiles: "全部展开",
    diffSidebar: "文件树",
    diffExpandAll: "展开全部",
    diffCollapseAll: "折叠全部",
    diffWrap: "自动换行",
    diffZen: "全屏宽屏",
    diffExitZen: "退出全屏",
    themeLight: "纸张浅色",
    themeDark: "暗色模式",
  }},
  en: {{
    peakSpeedup: "Peak Speedup",
    champion: "Mainline Champion",
    nodesBudget: "Nodes (K/R/T/I)",
    gpuTarget: "Hardware Target",
    pinnedRefs: "Pinned in refs/warpline/*",
    navDag: "1. Lineage & Inspector",
    navCompare: "2. Compare A vs B",
    navPareto: "3. Pareto & Shape Matrix",
    navMemory: "4. Agent Memory & Hints",
    dagTitle: "Experiment Lineage DAG",
    dagHint: "Select any node to inspect motivation, profiles, multi-file diff & rollback",
    searchPh: "Filter nodes / kernel / tag...",
    hideReverts: "Mainline Only",
    showingMainline: "Show All",
    legBase: "Baseline",
    legKeep: "Keep",
    legRevert: "Revert",
    legInfra: "Infra Flake",
    legTamper: "Tamper",
    legBranch: "Branch",
    frontierTitle: "Mainline Metric Frontier",
    compareParent: "Compare vs Parent",
    tabDecision: "Decision & Context",
    tabEvidence: "Profiles & Metrics",
    tabDiff: "Code Diff",
    tabTrace: "L1 Command Trace",
    motivation: "Motivation",
    hypothesis: "Hypothesis",
    gateVerdict: "Gate Verdict",
    lineageTel: "Lineage & Telemetry",
    takeaway: "Distilled Takeaway",
    phaseLife: "Lifecycle Phases",
    cmpTitle: "Full-Stack A vs B Comparison",
    overallDelta: "Overall Metric Delta",
    nsysDiff: "Nsight Systems Diff",
    shapeHeatmap: "Per-Shape Performance Comparison",
    codeDiff: "Multi-File Code Diff",
    paretoTitle: "Per-Shape Champions & Pareto Envelope",
    paretoHint: "Identifies best verified iteration per shape across the campaign",
    matrixTitle: "Iteration × Shape Matrix",
    hintsTitle: "Human-in-the-Loop Steering Hints",
    hintsSub: "Synced automatically into MCP warpline_get_memory",
    hintPh: "Inject guidance for the next agent iteration...",
    injectBtn: "Inject Hint",
    memTitle: "Anti-Loop Agent Memory Briefing",
    memSub: "Current best, steering hints, Pareto champions & verified dead-ends",
    diffFiles: "Changed Files",
    diffFilterPh: "Filter file path...",
    diffSplit: "Split",
    diffUnified: "Unified",
    diffFocus: "Focus File",
    diffAllFiles: "All Files",
    diffSidebar: "Files",
    diffExpandAll: "Expand All",
    diffCollapseAll: "Collapse All",
    diffWrap: "Wrap",
    diffZen: "Full Screen",
    diffExitZen: "Exit Full Screen",
    themeLight: "Paper Light",
    themeDark: "Slate Dark",
  }}
}};

function t(k) {{ return (I18N[lang] && I18N[lang][k]) || I18N.en[k] || k; }}
function toggleLang() {{ lang = (lang === "zh") ? "en" : "zh"; render(); }}
function toggleTheme() {{
  theme = (theme === "light") ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", theme);
  render();
}}
function fmtNum(v) {{
  if (v == null || isNaN(v)) return "-";
  return Math.abs(v) < 100 ? Number(v).toFixed(2) : Number(v).toFixed(1);
}}
function esc(s) {{
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}}

/* ===================================================================== */
/* Multi-File Git Unified Diff Parser + Split/Unified Workbench Renderer */
/* ===================================================================== */
function parseGitDiff(raw) {{
  if (!raw || !raw.trim()) return [];
  const lines = raw.split("\\n");
  const files = [];
  let curFile = null;
  let curHunk = null;
  let oldLn = 0, newLn = 0;

  for (let i = 0; i < lines.length; i++) {{
    const line = lines[i];
    if (line.startsWith("diff --git ")) {{
      const m = line.match(/^diff --git a\\/(.+?) b\\/(.+)$/);
      const path = m ? m[2] : line.slice(11).trim();
      const oldPath = m ? m[1] : path;
      curFile = {{ path, oldPath, status: "M", additions: 0, deletions: 0, hunks: [] }};
      files.push(curFile);
      curHunk = null;
      continue;
    }}
    if (!curFile) {{
      // Fallback for single-hunk diffs without `diff --git` header
      if (line.startsWith("--- ") || line.startsWith("+++ ") || line.startsWith("@@ ")) {{
        curFile = {{ path: "patch.diff", oldPath: "patch.diff", status: "M", additions: 0, deletions: 0, hunks: [] }};
        files.push(curFile);
      }} else {{
        continue;
      }}
    }}
    if (line.startsWith("new file mode")) {{ curFile.status = "A"; continue; }}
    if (line.startsWith("deleted file mode")) {{ curFile.status = "D"; continue; }}
    if (line.startsWith("rename from ")) {{ curFile.status = "R"; continue; }}
    if (line.startsWith("index ") || line.startsWith("--- ") || line.startsWith("+++ ") || line.startsWith("similarity ") || line.startsWith("rename to ")) {{
      continue;
    }}
    if (line.startsWith("@@ ")) {{
      const hm = line.match(/^@@ -(\\d+)(?:,\\d+)? \\+(\\d+)(?:,\\d+)? @@(.*)$/);
      oldLn = hm ? parseInt(hm[1], 10) : 1;
      newLn = hm ? parseInt(hm[2], 10) : 1;
      curHunk = {{ header: line, rows: [] }};
      curFile.hunks.push(curHunk);
      continue;
    }}
    if (!curHunk) {{
      if (line.startsWith("Binary files ") || line.startsWith("... [diff truncated")) {{
        curHunk = {{ header: line, rows: [] }};
        curFile.hunks.push(curHunk);
      }}
      continue;
    }}
    if (line.startsWith("+")) {{
      curFile.additions++;
      curHunk.rows.push({{ type: "add", oldLn: null, newLn: newLn++, text: line.slice(1) }});
    }} else if (line.startsWith("-")) {{
      curFile.deletions++;
      curHunk.rows.push({{ type: "del", oldLn: oldLn++, newLn: null, text: line.slice(1) }});
    }} else if (line.startsWith("\\\\ No newline")) {{
      curHunk.rows.push({{ type: "meta", oldLn: null, newLn: null, text: line }});
    }} else {{
      const txt = line.startsWith(" ") ? line.slice(1) : line;
      curHunk.rows.push({{ type: "ctx", oldLn: oldLn++, newLn: newLn++, text: txt }});
    }}
  }}
  return files;
}}

function buildSplitRows(rows) {{
  const out = [];
  let i = 0;
  while (i < rows.length) {{
    if (rows[i].type === "ctx" || rows[i].type === "meta") {{
      out.push({{ left: rows[i], right: rows[i] }});
      i++;
      continue;
    }}
    const dels = [], adds = [];
    while (i < rows.length && rows[i].type === "del") {{ dels.push(rows[i]); i++; }}
    while (i < rows.length && rows[i].type === "add") {{ adds.push(rows[i]); i++; }}
    const n = Math.max(dels.length, adds.length);
    for (let k = 0; k < n; k++) {{
      out.push({{ left: dels[k] || null, right: adds[k] || null }});
    }}
  }}
  return out;
}}

function renderFileDiffTable(file) {{
  if (!file.hunks.length) {{
    return `<div class="hint-text" style="padding:10px 12px;">(metadata / empty diff)</div>`;
  }}
  const useSplit = diffViewMode === "split" && !IS_T3;
  let rowsHtml = "";
  file.hunks.forEach(h => {{
    if (useSplit) {{
      rowsHtml += `<tr class="diff-row-hunk"><td colspan="4">${{esc(h.header)}}</td></tr>`;
      buildSplitRows(h.rows).forEach(pair => {{
        const L = pair.left, R = pair.right;
        const lLnCls = L ? (L.type === "del" ? "diff-ln diff-cell-del-ln" : "diff-ln") : "diff-ln diff-cell-empty";
        const lCdCls = L ? (L.type === "del" ? "diff-split-code diff-cell-del" : "diff-split-code") : "diff-split-code diff-cell-empty";
        const rLnCls = R ? (R.type === "add" ? "diff-ln diff-cell-add-ln" : "diff-ln") : "diff-ln diff-cell-empty";
        const rCdCls = R ? (R.type === "add" ? "diff-split-code diff-cell-add" : "diff-split-code") : "diff-split-code diff-cell-empty";
        const lPrefix = L ? (L.type === "del" ? "- " : "  ") : "";
        const rPrefix = R ? (R.type === "add" ? "+ " : "  ") : "";
        rowsHtml += `<tr>
          <td class="${{lLnCls}}">${{L && L.oldLn != null ? L.oldLn : ""}}</td>
          <td class="${{lCdCls}}">${{L ? esc(lPrefix + L.text) : ""}}</td>
          <td class="${{rLnCls}}">${{R && R.newLn != null ? R.newLn : ""}}</td>
          <td class="${{rCdCls}}" style="border-right:none;">${{R ? esc(rPrefix + R.text) : ""}}</td>
        </tr>`;
      }});
    }} else {{
      rowsHtml += `<tr class="diff-row-hunk"><td colspan="3">${{esc(h.header)}}</td></tr>`;
      h.rows.forEach(r => {{
        const rCls = r.type === "add" ? "diff-row-add" : (r.type === "del" ? "diff-row-del" : "");
        const pfx = r.type === "add" ? "+" : (r.type === "del" ? "-" : " ");
        rowsHtml += `<tr class="${{rCls}}">
          <td class="diff-ln">${{r.oldLn != null ? r.oldLn : ""}}</td>
          <td class="diff-ln">${{r.newLn != null ? r.newLn : ""}}</td>
          <td class="diff-code">${{esc(pfx + " " + r.text)}}</td>
        </tr>`;
      }});
    }}
  }});
  const tblCls = `diff-table ${{useSplit ? 'split-table' : ''}} ${{diffWrapLines ? 'wrap-lines' : ''}}`;
  const colgroup = useSplit
    ? `<colgroup><col style="width:44px" /><col style="width:calc(50% - 44px)" /><col style="width:44px" /><col style="width:calc(50% - 44px)" /></colgroup>`
    : `<colgroup><col style="width:44px" /><col style="width:44px" /><col /></colgroup>`;
  return `<div class="diff-scroll"><table class="${{tblCls}}">${{colgroup}}<tbody>${{rowsHtml}}</tbody></table></div>`;
}}

function renderMultiFileDiff(rawDiff, reproCmd, contextName) {{
  const files = parseGitDiff(rawDiff);
  if (!files.length) {{
    return `<div class="hint-text" style="padding:14px 0;">(no code changes recorded for this diff)</div>`;
  }}
  const totalAdd = files.reduce((s, f) => s + f.additions, 0);
  const totalDel = files.reduce((s, f) => s + f.deletions, 0);
  const q = diffFileFilter.trim().toLowerCase();
  const matchedFiles = q ? files.filter(f => f.path.toLowerCase().includes(q)) : files;

  if (!diffSelectedFile || !matchedFiles.some(f => f.path === diffSelectedFile)) {{
    diffSelectedFile = matchedFiles.length ? matchedFiles[0].path : "";
  }}
  const visibleFiles = (diffFocusOnly && diffSelectedFile)
    ? matchedFiles.filter(f => f.path === diffSelectedFile)
    : matchedFiles;

  const isZen = diffZenContext === contextName;
  const showSidebar = diffSidebarOpen && (files.length > 1 || isZen) && !IS_T3;

  const sidebarItems = matchedFiles.map(f => {{
    const idx = f.path.lastIndexOf("/");
    const dir = idx >= 0 ? f.path.slice(0, idx + 1) : "";
    const base = idx >= 0 ? f.path.slice(idx + 1) : f.path;
    const isAct = f.path === diffSelectedFile;
    return `<div class="diff-file-item ${{isAct ? 'active' : ''}}" onclick="selectDiffFile('${{esc(f.path)}}')">
      <div class="diff-file-name" title="${{esc(f.path)}}">
        ${{dir ? `<span class="diff-file-dir">${{esc(dir)}}</span>` : ""}}
        <span>${{esc(base)}}</span>
      </div>
      <div class="diff-file-stats"><span class="delta-pos">+${{f.additions}}</span> <span class="delta-neg">-${{f.deletions}}</span></div>
    </div>`;
  }}).join("");

  const fileCards = visibleFiles.map((f, idx) => {{
    const isCol = !!diffCollapsed[f.path];
    const stColor = f.status === "A" ? "badge-KEEP" : (f.status === "D" ? "badge-REVERT" : "badge-BASELINE");
    return `<div class="diff-file-card" id="df-${{idx}}">
      <div class="diff-file-header" onclick="toggleDiffFileCollapse('${{esc(f.path)}}')">
        <div style="display:flex; align-items:center; gap:8px; min-width:0;">
          <span class="mono" style="color:var(--muted-foreground);">${{isCol ? "▸" : "▾"}}</span>
          <span class="badge ${{stColor}}">${{esc(f.status)}}</span>
          <span class="diff-file-path">${{esc(f.path)}}</span>
        </div>
        <div class="diff-file-stats">
          <span class="delta-pos">+${{f.additions}}</span>
          <span class="delta-neg" style="margin-left:5px;">-${{f.deletions}}</span>
        </div>
      </div>
      ${{isCol ? "" : renderFileDiffTable(f)}}
    </div>`;
  }}).join("");

  const toolbar = `<div class="diff-toolbar">
    <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
      <strong class="mono">${{files.length}} ${{t('diffFiles')}}</strong>
      <span class="mono"><span class="delta-pos">+${{totalAdd}}</span> / <span class="delta-neg">-${{totalDel}}</span></span>
      ${{reproCmd ? `<code class="hint-text" style="font-family:var(--font-mono);">${{esc(reproCmd)}}</code>` : ""}}
    </div>
    <div class="controls">
      ${{!IS_T3 ? `<button class="btn-sm ${{diffSidebarOpen ? 'active' : ''}}" onclick="toggleDiffSidebar()">${{t('diffSidebar')}}</button>` : ""}}
      ${{!IS_T3 ? `<button class="btn-sm ${{diffViewMode === 'split' ? 'active' : ''}}" onclick="setDiffViewMode('split')">${{t('diffSplit')}}</button>` : ""}}
      <button class="btn-sm ${{diffViewMode === 'unified' || IS_T3 ? 'active' : ''}}" onclick="setDiffViewMode('unified')">${{t('diffUnified')}}</button>
      <button class="btn-sm ${{diffWrapLines ? 'active' : ''}}" onclick="toggleDiffWrap()">${{t('diffWrap')}}</button>
      ${{files.length > 1 ? `<button class="btn-sm ${{diffFocusOnly ? 'active' : ''}}" onclick="toggleDiffFocus()">${{diffFocusOnly ? t('diffAllFiles') : t('diffFocus')}}</button>` : ""}}
      ${{files.length > 1 ? `<button class="btn-sm" onclick="collapseAllDiffFiles(false)">${{t('diffExpandAll')}}</button>` : ""}}
      ${{files.length > 1 ? `<button class="btn-sm" onclick="collapseAllDiffFiles(true)">${{t('diffCollapseAll')}}</button>` : ""}}
      ${{!IS_T3 ? `<button class="btn-sm ${{isZen ? 'active' : ''}}" onclick="toggleDiffZen('${{contextName}}')">${{isZen ? t('diffExitZen') : t('diffZen')}}</button>` : ""}}
    </div>
  </div>`;

  const workbench = `<div class="diff-workbench ${{showSidebar ? '' : 'no-sidebar'}}">
    ${{showSidebar ? `<aside class="diff-sidebar">
      <div class="diff-sidebar-head">
        <input class="input" style="width:100%;" value="${{esc(diffFileFilter)}}" oninput="setDiffFileFilter(this.value)" placeholder="${{esc(t('diffFilterPh'))}}" />
        <div class="hint-text">${{matchedFiles.length}} / ${{files.length}} files</div>
      </div>
      <div class="diff-file-list">${{sidebarItems}}</div>
    </aside>` : ""}}
    <div class="diff-main">${{fileCards || "<div class='hint-text'>No matching files.</div>"}}</div>
  </div>`;

  if (isZen) {{
    return `<div class="zen-overlay">${{toolbar}}${{workbench}}</div>`;
  }}
  return `${{toolbar}}${{workbench}}`;
}}

function setDiffViewMode(m) {{ diffViewMode = m; render(); }}
function toggleDiffWrap() {{ diffWrapLines = !diffWrapLines; render(); }}
function toggleDiffSidebar() {{ diffSidebarOpen = !diffSidebarOpen; render(); }}
function toggleDiffFocus() {{ diffFocusOnly = !diffFocusOnly; render(); }}
function setDiffFileFilter(v) {{ diffFileFilter = v; render(); }}
function selectDiffFile(p) {{
  diffSelectedFile = p;
  diffCollapsed[p] = false;
  render();
}}
function toggleDiffFileCollapse(p) {{
  diffCollapsed[p] = !diffCollapsed[p];
  render();
}}
function collapseAllDiffFiles(flag) {{
  const curRaw = getActiveDiffRaw();
  parseGitDiff(curRaw).forEach(f => {{ diffCollapsed[f.path] = flag; }});
  render();
}}
function toggleDiffZen(ctx) {{
  diffZenContext = (diffZenContext === ctx) ? null : ctx;
  render();
}}
function getActiveDiffRaw() {{
  if (activeView === "compare") {{
    const c = getComparison(cmpA, cmpB);
    return (c && c.diff_text) || "";
  }}
  const byId = Object.fromEntries((DATA.nodes || []).map(n => [n.iter_id, n]));
  const sel = byId[selectedId];
  return (sel && sel.diff_text) || "";
}}

/* ===================================================================== */
/* Experiment Lineage DAG & Frontier Progression                         */
/* ===================================================================== */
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
  const nw = 158, nh = 58, gx = 38, gy = 22, px = 10, py = 12;
  const W = Math.max(600, px * 2 + (maxCol + 1) * nw + maxCol * gx);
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
    const op = isMain ? "0.95" : "0.45";
    const dash = (n.verdict === "REVERT" || n.verdict === "TAMPERED" || n.verdict === "FAILED" || n.verdict === "INFRA_ERROR") ? 'stroke-dasharray="4 3"' : "";
    edges += `<path d="M ${{x1}} ${{y1}} C ${{cx}} ${{y1}}, ${{cx}} ${{y2}}, ${{x2}} ${{y2}}" fill="none" stroke="${{stroke}}" stroke-opacity="${{op}}" stroke-width="${{isMain ? 2.2 : 1.3}}" ${{dash}} />`;
    if (n.reverted_to && pos[n.reverted_to]) {{
      const tg = xy(n.reverted_to);
      edges += `<path d="M ${{b.x + 28}} ${{b.y}} Q ${{(b.x + tg.x + nw) / 2 - 12}} ${{(b.y + tg.y + nh) / 2}}, ${{tg.x + nw - 20}} ${{tg.y + nh}}" fill="none" stroke="${{n.verdict === 'TAMPERED' ? 'var(--warning)' : 'var(--destructive)'}}" stroke-opacity="0.45" stroke-width="1.1" stroke-dasharray="2 3" />`;
    }}
  }});

  let boxes = "";
  nodes.forEach(n => {{
    const p = xy(n.iter_id);
    const col = VERDICT_COLOR[n.verdict] || "var(--info)";
    const isSel = n.iter_id === selectedId;
    const isBest = n.iter_id === DATA.state.best_id;
    const mtxt = n.primary_metric_value != null ? `${{fmtNum(n.primary_metric_value)}} ${{n.primary_metric_unit}}` : (n.tampered ? "BLOCKED" : (n.verdict === "INFRA_ERROR" ? "INFRA" : "n/a"));
    const sp = n.speedup_vs_baseline != null ? ` · ${{n.speedup_vs_baseline.toFixed(2)}}x` : "";
    const shortT = n.title.length > 21 ? n.title.slice(0, 20) + "…" : n.title;
    boxes += `
      <g class="dag-node" onclick="selectNode('${{esc(n.iter_id)}}')">
        <rect class="node-bg" x="${{p.x}}" y="${{p.y}}" width="${{nw}}" height="${{nh}}" rx="5"
              fill="${{isSel ? 'var(--muted)' : 'var(--card)'}}"
              stroke="${{isSel ? 'var(--primary)' : 'var(--border)'}}" stroke-width="${{isSel ? 2 : 1.1}}" />
        <rect x="${{p.x}}" y="${{p.y}}" width="3.5" height="${{nh}}" rx="1.5" fill="${{col}}" />
        <text x="${{p.x + 10}}" y="${{p.y + 17}}" fill="var(--foreground)" font-size="11" font-weight="700" font-family="var(--font-mono)">${{esc(n.iter_id)}}${{isBest ? " ★" : ""}}</text>
        <text x="${{p.x + nw - 8}}" y="${{p.y + 17}}" text-anchor="end" fill="${{col}}" font-size="9" font-weight="700" font-family="var(--font-mono)">${{esc(n.verdict)}}</text>
        <text x="${{p.x + 10}}" y="${{p.y + 33}}" fill="var(--muted-foreground)" font-size="10.5">${{esc(shortT)}}</text>
        <text x="${{p.x + 10}}" y="${{p.y + 49}}" fill="var(--foreground)" font-size="10.5" font-weight="600" font-family="var(--font-mono)">${{esc(mtxt + sp)}}</text>
      </g>`;
  }});

  return `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%; min-width:${{Math.min(W, 560)}}px; height:${{H}}px; display:block;">${{edges}}${{boxes}}</svg>`;
}}

function renderFrontierChart(nodes) {{
  const valid = nodes.filter(n => n.primary_metric_value != null && !n.tampered);
  if (!valid.length) return "<div class='hint-text'>No verified benchmark metrics yet.</div>";
  const W = 560, H = 182, padL = 48, padR = 14, padT = 22, padB = 28;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxVal = Math.max(...valid.map(n => n.primary_metric_value)) * 1.16;
  const stepX = plotW / valid.length;
  const barW = Math.min(38, Math.max(14, stepX * 0.46));

  let grid = "";
  for (let i = 0; i <= 4; i++) {{
    const v = (maxVal / 4) * i;
    const y = padT + plotH - (v / maxVal) * plotH;
    grid += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="var(--border)" stroke-dasharray="2 3" />`;
    grid += `<text x="${{padL - 7}}" y="${{y + 3}}" text-anchor="end" fill="var(--muted-foreground)" font-size="10" font-family="var(--font-mono)">${{fmtNum(v)}}</text>`;
  }}

  let bars = "", pts = [];
  valid.forEach((n, idx) => {{
    const cx = padL + stepX * idx + stepX / 2;
    const bh = (n.primary_metric_value / maxVal) * plotH;
    const y = padT + plotH - bh;
    const col = VERDICT_COLOR[n.verdict] || "var(--chart-1)";
    const op = (n.verdict === "REVERT" || n.verdict === "FAILED") ? "0.35" : "0.85";
    const isSel = n.iter_id === selectedId;
    if (n.verdict === "BASELINE" || n.verdict === "KEEP") pts.push(`${{cx}},${{y}}`);
    bars += `
      <g style="cursor:pointer" onclick="selectNode('${{esc(n.iter_id)}}')">
        <rect x="${{cx - barW / 2}}" y="${{y}}" width="${{barW}}" height="${{bh}}" rx="2.5" fill="${{col}}" fill-opacity="${{op}}" stroke="${{isSel ? 'var(--foreground)' : 'none'}}" stroke-width="1.6" />
        <text x="${{cx}}" y="${{y - 6}}" text-anchor="middle" fill="var(--foreground)" font-size="10" font-weight="600" font-family="var(--font-mono)">${{fmtNum(n.primary_metric_value)}}</text>
        <text x="${{cx}}" y="${{H - 9}}" text-anchor="middle" fill="${{isSel ? 'var(--primary)' : 'var(--muted-foreground)'}}" font-size="10" font-weight="${{isSel ? '700' : '400'}}" font-family="var(--font-mono)">#${{esc(n.iter_id.replace('iter-', ''))}}</text>
      </g>`;
  }});
  const line = pts.length >= 2 ? `<polyline points="${{pts.join(' ')}}" fill="none" stroke="var(--success)" stroke-width="2" />` : "";
  return `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%; height:182px; display:block;">${{grid}}${{bars}}${{line}}<text x="${{padL}}" y="12" fill="var(--muted-foreground)" font-size="10" font-family="var(--font-mono)">${{esc(DATA.campaign.primary_metric_name)}} (${{esc(DATA.campaign.primary_metric_unit)}})</text></svg>`;
}}

/* ===================================================================== */
/* Inspector Panel                                                       */
/* ===================================================================== */
function renderInspector(node) {{
  if (!node) return "<div class='hint-text'>Select a node in the Experiment Lineage above.</div>";
  const byId = Object.fromEntries(DATA.nodes.map(x => [x.iter_id, x]));
  const parent = byId[node.parent_id];
  const parentShapes = Object.fromEntries(((parent && parent.metrics_detail && parent.metrics_detail.shapes) || []).map(s => [s.shape, s]));
  const shapes = (node.metrics_detail && node.metrics_detail.shapes) || [];
  const nsysEv = (node.evidences || []).find(e => e.kind === "nsys");
  const ncuEv = (node.evidences || []).find(e => e.kind === "ncu");
  const ptxEv = (node.evidences || []).find(e => e.kind === "ptxas");
  const diffFilesCount = parseGitDiff(node.diff_text || "").length;

  let body = "";
  if (inspectorTab === "decision") {{
    const tamperBanner = node.tampered
      ? `<div class="banner-warn"><strong>ANTI-TAMPER EVAL GUARD TRIGGERED</strong> — Protected eval file(s) modified: <code>${{esc((node.tamper_details || []).map(d => d.file + ':' + d.status).join(', '))}}</code>. Promotion blocked.</div>`
      : "";
    const rbBanner = node.reverted_to
      ? `<div class="banner-danger"><strong>Auto-Reverted → <code>${{esc(node.reverted_to)}}</code></strong> · Snapshot permanently pinned at <code>${{esc(node.git_ref)}}</code> for post-mortem diffing.</div>`
      : "";
    const hwGpu = (node.hardware && node.hardware.gpus && node.hardware.gpus[0]) || null;
    const hwLine = hwGpu
      ? `${{hwGpu.name}} (${{node.hardware.gpus.length}}×) · SM ${{hwGpu.sm_clock_mhz}} MHz · ${{hwGpu.temp_c}}°C · VRAM ${{hwGpu.mem_used_mib}}/${{hwGpu.mem_total_mib}} MiB`
      : `worker=${{node.worker_id}}`;
    const phases = (node.phase_history || []).map(p => `<span class="phase-pill">${{esc(p.phase)}}</span>`).join(" → ");
    body = `
      ${{tamperBanner}}${{rbBanner}}
      <div class="def-grid">
        <div class="def-item"><div class="kv-k">${{t('motivation')}}</div><div class="kv-v">${{esc(node.motivation)}}</div></div>
        <div class="def-item"><div class="kv-k">${{t('hypothesis')}}</div><div class="kv-v">${{esc(node.hypothesis)}}</div></div>
        <div class="def-item"><div class="kv-k">${{t('gateVerdict')}}</div><div class="kv-v"><strong>${{esc(node.verdict)}}</strong> — ${{esc(node.verdict_reason)}}</div></div>
        <div class="def-item"><div class="kv-k">${{t('lineageTel')}}</div><div class="kv-v">Parent: <code class="mono">${{esc(node.parent_id || 'none')}}</code> · Ref: <code class="mono">${{esc(node.git_ref || '-')}}</code><br/><span class="hint-text">${{esc(hwLine)}}</span></div></div>
      </div>
      <div class="kv-k" style="margin-top:8px;">${{t('takeaway')}}</div>
      <div class="takeaway-quote">${{esc(node.takeaway)}}</div>
      <div style="margin-top:14px;"><div class="kv-k">${{t('phaseLife')}}</div><div class="pill-row">${{phases}}</div></div>
    `;
  }} else if (inspectorTab === "evidence") {{
    const vBadge = node.verify_passed
      ? `<span class="badge badge-PASS">VERIFY PASS</span>`
      : `<span class="badge badge-FAIL">VERIFY FAIL</span>`;
    let shapeTbl = "";
    if (shapes.length) {{
      const rows = shapes.map(s => {{
        const ps = parentShapes[s.shape];
        const bwVal = s.eff_bw_gbps != null ? s.eff_bw_gbps : s.metric;
        const pVal = ps ? (ps.eff_bw_gbps != null ? ps.eff_bw_gbps : ps.metric) : null;
        const ratio = pVal ? (bwVal / pVal) : null;
        const deltaHtml = ratio != null ? `<span class="${{ratio >= 1 ? 'delta-pos' : 'delta-neg'}}">${{ratio.toFixed(3)}}x</span>` : "-";
        const extra = s.variant ? `<span class="hint-text">${{esc(s.variant)}} (${{s.blocks}}×${{s.threads}})</span>` : "";
        return `<tr><td class="mono">${{esc(s.shape)}} ${{extra}}</td><td class="num mono">${{s.median_us != null ? s.median_us.toFixed(2) + ' us' : '-'}}</td><td class="num mono"><strong>${{fmtNum(bwVal)}} ${{esc(node.primary_metric_unit)}}</strong></td><td class="num mono">${{deltaHtml}}</td></tr>`;
      }}).join("");
      shapeTbl = `<div class="kv-k" style="margin-top:12px;">Table 1 · Multi-Shape GPU Benchmark</div>
        <table class="tbl"><thead><tr><th>Shape / Config</th><th class="num">Median Latency</th><th class="num">Throughput</th><th class="num">vs Parent</th></tr></thead><tbody>${{rows}}</tbody></table>`;
    }}
    let nsysTbl = "";
    if (nsysEv && nsysEv.data && (nsysEv.data.kernels || []).length) {{
      const krows = nsysEv.data.kernels.slice(0, 6).map(k => `<tr><td class="mono">${{esc(k.name)}}</td><td class="num mono">${{k.time_pct.toFixed(1)}}%</td><td class="num mono">${{k.instances}}</td><td class="num mono">${{k.med_us != null ? k.med_us.toFixed(1) + ' us' : '-'}}</td><td class="num mono">${{k.avg_us.toFixed(1)}} us</td><td class="num mono">${{k.max_us != null ? k.max_us.toFixed(1) + ' us' : k.total_us.toFixed(1) + ' us'}}</td></tr>`).join("");
      nsysTbl = `<div class="kv-k" style="margin-top:14px;">Table 2 · Nsight Systems Profile — ${{esc(nsysEv.summary)}}</div>
        <table class="tbl"><thead><tr><th>Logical CUDA Kernel</th><th class="num">Time %</th><th class="num">Launches</th><th class="num">Med</th><th class="num">Avg</th><th class="num">Max</th></tr></thead><tbody>${{krows}}</tbody></table>`;
      const mg = nsysEv.data.top_multi_gpu;
      if (mg && mg.per_gpu && mg.per_gpu.length > 1) {{
        const gpuRows = mg.per_gpu.map(g => `<tr><td class="mono">GPU ${{g.device_id}}${{g.device_id === mg.straggler_gpu ? ' · straggler' : ''}}</td><td class="num mono">${{g.instances}}</td><td class="num mono">${{g.med_us.toFixed(1)}} us</td><td class="num mono">${{g.avg_us.toFixed(1)}} us</td><td class="num mono">${{g.max_us.toFixed(1)}} us</td></tr>`).join("");
        const skewMeta = mg.launch_skew_med_us != null
          ? ` · Launch Skew Med: <strong>${{mg.launch_skew_med_us.toFixed(1)}} us</strong> · Effective Wall Med: <strong>${{mg.effective_wall_med_us.toFixed(1)}} us</strong>`
          : "";
        nsysTbl += `<div class="kv-k" style="margin-top:12px;">Table 3 · Per-GPU Straggler Breakdown (${{mg.gpu_count}} GPUs · Skew ${{mg.avg_skew_ratio.toFixed(3)}}x)</div>
          <div class="hint-text" style="margin-bottom:4px;">Kernel: <code class="mono">${{esc(mg.name)}}</code>${{skewMeta}}</div>
          <table class="tbl"><thead><tr><th>Device</th><th class="num">Launches</th><th class="num">Med</th><th class="num">Avg</th><th class="num">Max</th></tr></thead><tbody>${{gpuRows}}</tbody></table>`;
      }}
    }}
    let extraEv = "";
    if (ptxEv) {{
      extraEv += `<div class="banner-info"><strong class="mono">PTXAS:</strong> ${{esc(ptxEv.summary)}}</div>`;
    }}
    if (ncuEv && ncuEv.data && ncuEv.data.metrics) {{
      extraEv += `<div class="banner-info"><strong class="mono">NCU (${{esc(ncuEv.data.regime || 'Unknown')}}):</strong> ${{esc(ncuEv.summary)}}</div>`;
    }}
    body = `
      <div style="display:flex; align-items:center; gap:10px; padding-bottom:10px; border-bottom:1px solid var(--border);">
        ${{vBadge}} <span class="mono">${{esc(node.verify_summary)}}</span>
      </div>
      ${{shapeTbl}}${{nsysTbl}}${{extraEv}}
    `;
  }} else if (inspectorTab === "diff") {{
    const cmd = node.parent_id ? `git diff refs/warpline/${{node.parent_id}}..${{node.git_ref}}` : `git show ${{node.git_ref}}`;
    body = renderMultiFileDiff(node.diff_text || "", cmd, "inspector");
  }} else {{
    const steps = node.exec_trace || [];
    body = steps.length
      ? steps.map((st, idx) => {{
          const artId = `art-${{node.iter_id}}-${{idx}}`;
          const errBox = st.error_excerpt
            ? `<div style="margin-bottom:8px; padding:8px 10px; border-left:3px solid var(--destructive); background:var(--destructive-surface);"><strong>ROOT CAUSE${{st.infra_error ? ' [INFRA_ERROR]' : ''}}:</strong>\\n${{esc(st.error_excerpt)}}</div>`
            : "";
          const fullBtn = (IS_LIVE && st.artifact_relpath)
            ? `<div style="margin-top:8px;"><button class="btn-sm" onclick="loadArtifact('${{esc(st.artifact_relpath)}}', '${{artId}}')">${{lang === 'zh' ? '查看完整日志' : 'View Full Log'}} (${{esc(st.artifact_relpath)}})</button><pre id="${{artId}}" class="code-pre" style="display:none; white-space:pre-wrap;"></pre></div>`
            : "";
          return `
          <details class="trace-item" ${{st.exit_code !== 0 ? 'open' : ''}}>
            <summary class="trace-sum"><span>#${{st.step_index}} [${{esc(st.kind)}}]${{st.infra_error ? ' [INFRA]' : ''}} ${{esc(st.command.slice(0, 88))}}${{st.command.length > 88 ? "…" : ""}}</span><span>rc=${{st.exit_code}} · ${{st.duration_ms.toFixed(0)}} ms</span></summary>
            <div class="trace-body">${{errBox}}<strong>CMD:</strong> ${{esc(st.command)}}${{st.stdout_tail ? "\\n--- STDOUT ---\\n" + esc(st.stdout_tail) : ""}}${{st.stderr_tail ? "\\n--- STDERR ---\\n" + esc(st.stderr_tail) : ""}}${{fullBtn}}</div>
          </details>`;
        }}).join("")
      : "<div class='hint-text'>No L1 commands recorded.</div>";
  }}

  return `
    <div class="section-head" style="margin-bottom:10px;">
      <div style="display:flex; align-items:baseline; gap:10px; flex-wrap:wrap;">
        <span class="mono" style="font-weight:700; color:var(--primary);">${{esc(node.iter_id)}}</span>
        <span class="section-title">${{esc(node.title)}}</span>
        <span class="badge badge-${{esc(node.verdict)}}">${{esc(node.verdict)}}</span>
      </div>
      <div class="controls">
        ${{node.primary_metric_value != null ? `<span class="mono" style="font-weight:700;">${{fmtNum(node.primary_metric_value)}} ${{esc(node.primary_metric_unit)}}</span>` : ""}}
        <button class="btn-sm" onclick="jumpCompare('${{esc(node.parent_id || DATA.state.baseline_id || node.iter_id)}}', '${{esc(node.iter_id)}}')">${{t('compareParent')}}</button>
      </div>
    </div>
    <div class="subtabs">
      <button class="subtab ${{inspectorTab === 'decision' ? 'active' : ''}}" onclick="setInspectorTab('decision')">${{t('tabDecision')}}</button>
      <button class="subtab ${{inspectorTab === 'evidence' ? 'active' : ''}}" onclick="setInspectorTab('evidence')">${{t('tabEvidence')}}</button>
      <button class="subtab ${{inspectorTab === 'diff' ? 'active' : ''}}" onclick="setInspectorTab('diff')">${{t('tabDiff')}}${{diffFilesCount ? ' (' + diffFilesCount + ')' : ''}}</button>
      <button class="subtab ${{inspectorTab === 'trace' ? 'active' : ''}}" onclick="setInspectorTab('trace')">${{t('tabTrace')}} (${{(node.exec_trace || []).length}})</button>
    </div>
    ${{body}}
  `;
}}

/* ===================================================================== */
/* Compare A vs B View                                                   */
/* ===================================================================== */
function getComparison(a, b) {{
  if (IS_LIVE && liveCmpData && liveCmpData.iter_a.iter_id === a && liveCmpData.iter_b.iter_id === b) {{
    return liveCmpData;
  }}
  if (PRECOMPUTED_CMP[`${{a}}::${{b}}`]) return PRECOMPUTED_CMP[`${{a}}::${{b}}`];
  const byId = Object.fromEntries(DATA.nodes.map(n => [n.iter_id, n]));
  const na = byId[a], nb = byId[b];
  if (!na || !nb) return null;
  const aS = Object.fromEntries(((na.metrics_detail && na.metrics_detail.shapes) || []).map(s => [s.shape, s]));
  const bS = Object.fromEntries(((nb.metrics_detail && nb.metrics_detail.shapes) || []).map(s => [s.shape, s]));
  const names = [...new Set([...Object.keys(aS), ...Object.keys(bS)])];
  const shape_diffs = names.map(sh => {{
    const va = aS[sh] ? (aS[sh].eff_bw_gbps ?? aS[sh].metric) : null;
    const vb = bS[sh] ? (bS[sh].eff_bw_gbps ?? bS[sh].metric) : null;
    const ratio = (va && vb) ? (vb / va) : null;
    return {{ shape: sh, a_val: va, b_val: vb, a_us: aS[sh]?.median_us, b_us: bS[sh]?.median_us, ratio: ratio ? +ratio.toFixed(3) : null, delta_pct: ratio ? +((ratio - 1) * 100).toFixed(2) : null }};
  }});
  const nA = (na.evidences || []).find(e => e.kind === "nsys")?.data || {{}};
  const nB = (nb.evidences || []).find(e => e.kind === "nsys")?.data || {{}};
  const overall = (na.primary_metric_value && nb.primary_metric_value) ? +(nb.primary_metric_value / na.primary_metric_value).toFixed(4) : null;
  return {{
    iter_a: na, iter_b: nb, overall_ratio: overall, overall_delta_pct: overall ? +((overall - 1) * 100).toFixed(2) : null,
    shape_diffs,
    nsys_diff: {{ a_kernels: nA.logical_kernels ?? nA.unique_kernels, b_kernels: nB.logical_kernels ?? nB.unique_kernels, a_launches: nA.total_instances, b_launches: nB.total_instances, a_total_us: nA.per_gpu_avg_total_us ?? nA.total_gpu_time_us, b_total_us: nB.per_gpu_avg_total_us ?? nB.total_gpu_time_us }},
    diff_text: nb.parent_id === na.iter_id ? nb.diff_text : "",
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
  const optsA = DATA.nodes.map(n => `<option value="${{esc(n.iter_id)}}" ${{n.iter_id === cmpA ? 'selected' : ''}}>${{esc(n.iter_id)}} [${{esc(n.verdict)}}] ${{esc(n.title.slice(0, 36))}}</option>`).join("");
  const optsB = DATA.nodes.map(n => `<option value="${{esc(n.iter_id)}}" ${{n.iter_id === cmpB ? 'selected' : ''}}>${{esc(n.iter_id)}} [${{esc(n.verdict)}}] ${{esc(n.title.slice(0, 36))}}</option>`).join("");
  const c = getComparison(cmpA, cmpB);
  if (!c) return "<div class='section'>Select two iterations to compare.</div>";

  const shapeRows = (c.shape_diffs || []).map(s => {{
    const cls = s.delta_pct == null ? "" : (s.delta_pct >= 0 ? "delta-pos" : "delta-neg");
    const sign = s.delta_pct != null && s.delta_pct > 0 ? "+" : "";
    return `<tr>
      <td class="mono">${{esc(s.shape)}}</td>
      <td class="num mono">${{s.a_val != null ? fmtNum(s.a_val) + " " + esc(DATA.campaign.primary_metric_unit) + (s.a_us != null ? " (" + s.a_us.toFixed(1) + " us)" : "") : "-"}}</td>
      <td class="num mono">${{s.b_val != null ? fmtNum(s.b_val) + " " + esc(DATA.campaign.primary_metric_unit) + (s.b_us != null ? " (" + s.b_us.toFixed(1) + " us)" : "") : "-"}}</td>
      <td class="num mono ${{cls}}">${{s.delta_pct != null ? sign + s.delta_pct.toFixed(2) + "% (" + s.ratio.toFixed(3) + "x)" : "-"}}</td>
    </tr>`;
  }}).join("");

  const ns = c.nsys_diff || {{}};
  return `
    <div class="section">
      <div class="section-head">
        <div><span class="fig-label">Compare</span><span class="section-title">${{t('cmpTitle')}}</span></div>
        <div class="controls">
          <select class="select" onchange="setCmpA(this.value)">${{optsA}}</select>
          <span class="hint-text">→</span>
          <select class="select" onchange="setCmpB(this.value)">${{optsB}}</select>
        </div>
      </div>
      <div class="def-grid">
        <div class="def-item">
          <div class="kv-k">${{t('overallDelta')}} (${{esc(cmpA)}} → ${{esc(cmpB)}})</div>
          <div class="kv-v mono" style="font-size:15px; font-weight:700;">
            ${{fmtNum(c.iter_a.primary_metric_value)}} → ${{fmtNum(c.iter_b.primary_metric_value)}} ${{esc(DATA.campaign.primary_metric_unit)}}
            ${{c.overall_ratio ? `<span class="${{c.overall_ratio >= 1 ? 'delta-pos' : 'delta-neg'}}" style="margin-left:8px;">(${{c.overall_ratio.toFixed(3)}}x)</span>` : ""}}
          </div>
        </div>
        <div class="def-item">
          <div class="kv-k">${{t('nsysDiff')}}</div>
          <div class="kv-v mono">
            Kernels: ${{ns.a_kernels ?? "-"}} → ${{ns.b_kernels ?? "-"}} · Launches: ${{ns.a_launches ?? "-"}} → ${{ns.b_launches ?? "-"}}<br/>
            Per-GPU Time: ${{ns.a_total_us != null ? ns.a_total_us.toFixed(1) + " us" : "-"}} → ${{ns.b_total_us != null ? ns.b_total_us.toFixed(1) + " us" : "-"}}
          </div>
        </div>
      </div>
      <div class="kv-k">${{t('shapeHeatmap')}}</div>
      <table class="tbl">
        <thead><tr><th>Shape</th><th class="num">${{esc(cmpA)}}</th><th class="num">${{esc(cmpB)}}</th><th class="num">Delta (B vs A)</th></tr></thead>
        <tbody>${{shapeRows || "<tr><td colspan='4' class='hint-text'>No shared shapes</td></tr>"}}</tbody>
      </table>
    </div>
    <div class="section">
      <div class="section-head" style="margin-bottom:10px;">
        <div><span class="fig-label">Diff</span><span class="section-title">${{t('codeDiff')}}</span></div>
      </div>
      ${{renderMultiFileDiff(c.diff_text || "", c.repro_diff_cmd, "compare")}}
    </div>
  `;
}}

/* ===================================================================== */
/* Pareto & Shape Champion View                                          */
/* ===================================================================== */
function renderParetoView() {{
  const champs = (DATA.champions && DATA.champions.shapes) || [];
  const eligible = DATA.nodes.filter(n => n.verify_passed && !n.tampered && n.metrics_detail && (n.metrics_detail.shapes || []).length);
  const shapeList = champs.map(c => c.shape);
  const champRows = champs.map(c => `<tr>
    <td class="mono"><strong>${{esc(c.shape)}}</strong></td>
    <td class="mono">${{esc(c.iter_id)}} <span class="badge badge-${{esc(c.verdict)}}">${{esc(c.verdict)}}</span></td>
    <td>${{esc(c.title)}}${{c.within_noise_of_best ? " <span class='hint-text'>(within noise of best)</span>" : ""}}</td>
    <td class="num mono delta-pos">${{fmtNum(c.value)}} ${{esc(DATA.campaign.primary_metric_unit)}}</td>
    <td class="num mono">${{c.median_us != null ? c.median_us.toFixed(2) + " us" : "-"}}</td>
  </tr>`).join("");

  const champMap = Object.fromEntries(champs.map(c => [c.shape, c.value]));
  const matrixRows = eligible.map(n => {{
    const sm = Object.fromEntries(n.metrics_detail.shapes.map(s => [s.shape, s.eff_bw_gbps ?? s.metric]));
    const cells = shapeList.map(sh => {{
      const v = sm[sh];
      if (v == null) return "<td class='num'>-</td>";
      const pct = champMap[sh] ? (v / champMap[sh]) * 100 : 100;
      const isWin = pct >= 99.6;
      const bg = isWin ? "var(--success-surface, color-mix(in srgb, var(--success) 16%, transparent))" : (pct >= 93 ? "var(--info-surface, color-mix(in srgb, var(--info) 10%, transparent))" : "var(--destructive-surface, color-mix(in srgb, var(--destructive) 12%, transparent))");
      return `<td class="num"><span class="heat-cell" style="background:${{bg}}">${{fmtNum(v)}}${{isWin ? " ★" : ""}}</span></td>`;
    }}).join("");
    return `<tr><td class="mono">${{esc(n.iter_id)}} <span class="badge badge-${{esc(n.verdict)}}">${{esc(n.verdict)}}</span></td>${{cells}}</tr>`;
  }}).join("");

  const dispatchBanner = DATA.champions && DATA.champions.dispatch_hint
    ? `<div class="banner-info"><strong>Pareto Dispatch Opportunity:</strong> ${{esc(DATA.champions.dispatch_hint)}}</div>`
    : "";

  return `
    <div class="section">
      <div class="section-head">
        <div><span class="fig-label">Table 1</span><span class="section-title">${{t('paretoTitle')}}</span></div>
        <span class="hint-text">${{t('paretoHint')}}</span>
      </div>
      <table class="tbl">
        <thead><tr><th>Shape</th><th>Champion</th><th>Strategy</th><th class="num">Best Metric</th><th class="num">Median Latency</th></tr></thead>
        <tbody>${{champRows}}</tbody>
      </table>
      ${{dispatchBanner}}
    </div>
    <div class="section">
      <div class="section-head"><div><span class="fig-label">Table 2</span><span class="section-title">${{t('matrixTitle')}} (${{esc(DATA.campaign.primary_metric_unit)}})</span></div></div>
      <table class="tbl">
        <thead><tr><th>Iteration</th>${{shapeList.map(s => `<th class="num mono">${{esc(s)}}</th>`).join("")}}</tr></thead>
        <tbody>${{matrixRows}}</tbody>
      </table>
    </div>
  `;
}}

/* ===================================================================== */
/* Agent Memory & Human Steering View                                    */
/* ===================================================================== */
async function submitHint(ev) {{
  ev.preventDefault();
  const inp = document.getElementById("hintInput");
  const txt = (inp ? inp.value : draftHintText).trim();
  const action = document.getElementById("hintAction").value;
  if (!txt) return;
  if (IS_LIVE) {{
    const res = await fetch("/api/hints", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ text: txt, action, target_iter_id: selectedId }})
    }});
    if (res.ok) {{
      draftHintText = "";
      if (inp) inp.value = "";
      await refreshLiveState();
    }}
  }}
}}

function renderMemoryView() {{
  const hints = DATA.hints || [];
  const hintCards = hints.length
    ? hints.map(h => `<div class="hint-card"><div><span class="badge badge-BRANCH">${{esc(h.action.toUpperCase())}}</span> <span style="margin-left:8px;">${{esc(h.text)}}</span></div><span class="hint-text mono">${{esc(h.author)}} · ${{esc(h.timestamp.slice(11, 19))}}</span></div>`).join("")
    : "<div class='hint-text'>No human steering hints yet. Add one via CLI (`warpline hint ...`) or live UI.</div>";

  const formHtml = IS_LIVE
    ? `<form onsubmit="submitHint(event)" class="controls" style="margin-top:10px;">
        <select id="hintAction" class="select">
          <option value="hint">Hint</option>
          <option value="fork_directive">Fork Directive</option>
          <option value="dead_end">Mark Dead-End</option>
          <option value="pin_golden">Pin Golden</option>
        </select>
        <input id="hintInput" class="input" style="flex:1; min-width:240px;" value="${{esc(draftHintText)}}" oninput="draftHintText = this.value" placeholder="${{esc(t('hintPh'))}}" />
        <button class="btn-primary" type="submit">${{t('injectBtn')}}</button>
      </form>`
    : `<div class="hint-text" style="margin-top:8px;">Run <code class="mono">warpline ui</code> for live hint injection via SSE.</div>`;

  return `
    <div class="section">
      <div class="section-head">
        <div><span class="fig-label">Steering</span><span class="section-title">${{t('hintsTitle')}}</span></div>
        <span class="hint-text">${{t('hintsSub')}}</span>
      </div>
      ${{hintCards}}
      ${{formHtml}}
    </div>
    <div class="section">
      <div class="section-head">
        <div><span class="fig-label">Memory</span><span class="section-title">${{t('memTitle')}}</span></div>
        <span class="hint-text">${{t('memSub')}}</span>
      </div>
      <pre class="code-pre" style="max-height:460px; white-space:pre-wrap;">${{esc(DATA.memory_markdown || "")}}</pre>
    </div>
  `;
}}

function selectNode(id) {{ selectedId = id; diffSelectedFile = ""; render(); }}
function setView(v) {{
  activeView = v;
  diffZenContext = null;
  if (v === "compare" && IS_LIVE) fetchLiveCompare(cmpA, cmpB);
  render();
}}
function setInspectorTab(tab) {{ inspectorTab = tab; diffZenContext = null; render(); }}
function toggleHideReverts() {{ hideReverts = !hideReverts; render(); }}
function setSearch(val) {{ searchQuery = val; render(); }}
function setCmpA(v) {{ cmpA = v; diffSelectedFile = ""; if (IS_LIVE) fetchLiveCompare(cmpA, cmpB); render(); }}
function setCmpB(v) {{ cmpB = v; diffSelectedFile = ""; if (IS_LIVE) fetchLiveCompare(cmpA, cmpB); render(); }}
function jumpCompare(a, b) {{
  cmpA = a; cmpB = b; activeView = "compare"; diffSelectedFile = ""; diffZenContext = null;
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
  const infras = nodes.filter(n => n.verdict === "INFRA_ERROR" || n.verdict === "ABORTED").length;
  const speedup = best && best.speedup_vs_baseline ? `${{best.speedup_vs_baseline.toFixed(3)}}×` : "1.000×";
  const gpu = (c.environment && c.environment.gpu) || "GPU";
  const gpuCount = (c.environment && c.environment.gpu_count) ? `${{c.environment.gpu_count}}× ` : "";
  const guardStatus = tamps > 0 ? `${{tamps}} Tamper Blocked` : `Eval Guard: CLEAN`;
  const visNodes = filteredNodes();
  const selNode = byId[selectedId] || best || nodes[nodes.length - 1];

  let mainBody = "";
  if (activeView === "dag") {{
    mainBody = `
      <div class="overview-grid">
        <div class="section">
          <div class="section-head">
            <div><span class="fig-label">Fig. 1</span><span class="section-title">${{t('dagTitle')}}</span></div>
            <div class="controls">
              <input class="input" style="width:165px;" value="${{esc(searchQuery)}}" oninput="setSearch(this.value)" placeholder="${{esc(t('searchPh'))}}" />
              <button class="btn-sm ${{hideReverts ? 'active' : ''}}" onclick="toggleHideReverts()">${{hideReverts ? t('showingMainline') : t('hideReverts')}}</button>
            </div>
          </div>
          <div class="legend">
            <span class="legend-item"><span class="dot" style="background:var(--info)"></span>${{t('legBase')}}</span>
            <span class="legend-item"><span class="dot" style="background:var(--success)"></span>${{t('legKeep')}}</span>
            <span class="legend-item"><span class="dot" style="background:var(--destructive)"></span>${{t('legRevert')}}</span>
            <span class="legend-item"><span class="dot" style="background:var(--muted-foreground)"></span>${{t('legInfra')}}</span>
            <span class="legend-item"><span class="dot" style="background:var(--warning)"></span>${{t('legTamper')}}</span>
            <span class="legend-item"><span class="dot" style="background:var(--chart-5)"></span>${{t('legBranch')}}</span>
          </div>
          <div class="dag-wrap">${{renderDagSvg(visNodes)}}</div>
        </div>
        <div class="section">
          <div class="section-head">
            <div><span class="fig-label">Fig. 2</span><span class="section-title">${{t('frontierTitle')}}</span></div>
            <span class="hint-text mono">${{esc(c.primary_metric_name)}}</span>
          </div>
          <div class="chart-box">${{renderFrontierChart(nodes)}}</div>
        </div>
      </div>
      <div class="section">${{renderInspector(selNode)}}</div>
    `;
  }} else if (activeView === "compare") {{
    mainBody = renderCompareView();
  }} else if (activeView === "pareto") {{
    mainBody = renderParetoView();
  }} else {{
    mainBody = renderMemoryView();
  }}

  document.getElementById("app").innerHTML = `
    <header class="masthead">
      <div class="masthead-left">
        <div class="kicker">
          <span class="kicker-dot" style="background:${{st.active_iter_id ? 'var(--warning)' : 'var(--success)'}}"></span>
          <span>WARPLINE LAB NOTEBOOK · ${{st.active_iter_id ? 'ACTIVE: ' + esc(st.active_iter_id) : (IS_LIVE ? 'LIVE SSE' : 'SNAPSHOT')}} · ${{esc(guardStatus)}}</span>
        </div>
        <h1 class="paper-title">${{esc(c.project_name)}}</h1>
        <p class="paper-subtitle">${{esc(c.goal)}}</p>
      </div>
      <div class="controls">
        ${{!IS_T3 ? `<button class="btn-sm" onclick="toggleTheme()">${{theme === 'light' ? '☾ ' + t('themeDark') : '☀ ' + t('themeLight')}}</button>` : ""}}
        <button class="btn-sm" onclick="toggleLang()">${{lang === 'zh' ? '中 / EN' : 'EN / 中'}}</button>
      </div>
    </header>

    <section class="metric-strip">
      <div class="metric-cell">
        <div class="metric-label">${{t('peakSpeedup')}}</div>
        <div class="metric-val" style="color:var(--success)">${{speedup}}</div>
        <div class="metric-sub">${{base && base.primary_metric_value ? fmtNum(base.primary_metric_value) : "-"}} → ${{best && best.primary_metric_value ? fmtNum(best.primary_metric_value) : "-"}} ${{esc(c.primary_metric_unit)}}</div>
      </div>
      <div class="metric-cell">
        <div class="metric-label">${{t('champion')}}</div>
        <div class="metric-val mono" style="font-size:19px;">${{esc(st.best_id || "-")}}</div>
        <div class="metric-sub">${{best ? esc(best.title) : ""}}</div>
      </div>
      <div class="metric-cell">
        <div class="metric-label">${{t('nodesBudget')}}</div>
        <div class="metric-val">${{nodes.length}} <span style="font-family:var(--font-mono); font-size:11.5px; font-weight:500; color:var(--muted-foreground)">(${{keeps}}K / ${{revs}}R / ${{tamps}}T / ${{infras}}I)</span></div>
        <div class="metric-sub">${{t('pinnedRefs')}}</div>
      </div>
      <div class="metric-cell">
        <div class="metric-label">${{t('gpuTarget')}}</div>
        <div class="metric-val" style="font-size:16px; margin-top:5px;">${{esc(gpuCount + gpu)}}</div>
        <div class="metric-sub">${{esc((c.environment && c.environment.host) || 'local')}} · non-root</div>
      </div>
    </section>

    <nav class="nav-tabs">
      <button class="nav-tab ${{activeView === 'dag' ? 'active' : ''}}" onclick="setView('dag')">${{t('navDag')}}</button>
      <button class="nav-tab ${{activeView === 'compare' ? 'active' : ''}}" onclick="setView('compare')">${{t('navCompare')}}</button>
      <button class="nav-tab ${{activeView === 'pareto' ? 'active' : ''}}" onclick="setView('pareto')">${{t('navPareto')}}</button>
      <button class="nav-tab ${{activeView === 'memory' ? 'active' : ''}}" onclick="setView('memory')">${{t('navMemory')}} (${{(DATA.hints || []).length}})</button>
    </nav>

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
  const activeEl = document.activeElement;
  if (activeEl && activeEl.id === "hintInput") return; // Never interrupt active typing!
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
