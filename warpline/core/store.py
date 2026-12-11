"""Sharded append-only Event-Log + SQLite WAL/FTS5 materialized index.

Design rationale:
- Write side appends only to `.warpline/events/<worker_id>.jsonl` (one file per worker),
  so concurrent multi-GPU / Slurm / NFS writers never contend on a shared database lock.
- Read side incrementally materializes event shards into `.warpline/index.sqlite` (WAL + FTS5)
  for sub-millisecond DAG queries, filtering, and full-text search across 1000+ iterations.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .schema import (
    CampaignConfig,
    HumanHint,
    IterationRecord,
    Phase,
    Verdict,
    utc_now_iso,
)

WARPLINE_DIRNAME = ".warpline"


class EventStore:
    """Manages sharded JSONL event logs and the local SQLite materialized index."""

    def __init__(self, repo_root: Path):
        self.repo_root = Path(repo_root).resolve()
        self.root_dir = self.repo_root / WARPLINE_DIRNAME
        self.campaign_path = self.root_dir / "campaign.json"
        self.events_dir = self.root_dir / "events"
        self.artifacts_dir = self.root_dir / "artifacts"
        self.index_path = self.root_dir / "index.sqlite"

    def is_initialized(self) -> bool:
        return self.campaign_path.exists()

    def init_storage(self, config: CampaignConfig) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.campaign_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(config.to_dict(), indent=2, ensure_ascii=False) + "\n")
        tmp.replace(self.campaign_path)
        self._init_sqlite()

    def load_campaign(self) -> CampaignConfig:
        return CampaignConfig.from_dict(json.loads(self.campaign_path.read_text()))

    def save_campaign(self, config: CampaignConfig) -> None:
        tmp = self.campaign_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(config.to_dict(), indent=2, ensure_ascii=False) + "\n")
        tmp.replace(self.campaign_path)

    # ------------------------------------------------------------------
    # Lock-Free Append-Only Write Side
    # ------------------------------------------------------------------

    def append_event(
        self,
        worker_id: str,
        event_type: str,
        payload: Dict[str, Any],
        iter_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Append one immutable JSON event line to this worker's shard."""
        self.events_dir.mkdir(parents=True, exist_ok=True)
        safe_worker = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in worker_id)
        shard = self.events_dir / f"{safe_worker}.jsonl"
        event = {
            "ts": utc_now_iso(),
            "ts_ns": time.time_ns(),
            "worker_id": worker_id,
            "type": event_type,
            "iter_id": iter_id,
            "payload": payload,
        }
        line = json.dumps(event, ensure_ascii=False) + "\n"
        with shard.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
        return event

    def revision_signature(self) -> str:
        """Fast lightweight signature of all event shards for SSE change detection."""
        if not self.events_dir.exists():
            return "empty"
        parts = []
        for p in sorted(self.events_dir.glob("*.jsonl")):
            st = p.stat()
            parts.append(f"{p.name}:{st.st_size}:{st.st_mtime_ns}")
        return "|".join(parts) or "empty"

    # ------------------------------------------------------------------
    # Materialized SQLite WAL + FTS5 Index (Read Side)
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.index_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_sqlite(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS shard_offsets (
                    shard_name TEXT PRIMARY KEY,
                    byte_offset INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS kv_state (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
                CREATE TABLE IF NOT EXISTS iterations (
                    iter_id TEXT PRIMARY KEY,
                    seq INTEGER NOT NULL,
                    parent_id TEXT,
                    worker_id TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    primary_metric REAL,
                    verify_passed INTEGER,
                    tampered INTEGER NOT NULL DEFAULT 0,
                    json_blob TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS hints (
                    hint_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    active INTEGER NOT NULL,
                    json_blob TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS iterations_fts USING fts5(
                    iter_id UNINDEXED,
                    title,
                    motivation,
                    hypothesis,
                    takeaway,
                    verdict_reason,
                    evidence_text
                );
                """
            )

    def sync(self) -> None:
        """Incrementally ingest any newly appended lines from all event shards into SQLite."""
        if not self.index_path.exists():
            self._init_sqlite()
        if not self.events_dir.exists():
            return

        shards = sorted(self.events_dir.glob("*.jsonl"))
        if not shards:
            return

        with self._connect() as conn:
            offsets = {
                row["shard_name"]: (row["byte_offset"], row["mtime_ns"])
                for row in conn.execute("SELECT shard_name, byte_offset, mtime_ns FROM shard_offsets")
            }

            new_events: List[Tuple[int, str, Dict[str, Any]]] = []
            updated_offsets: List[Tuple[str, int, int]] = []
            needs_full_rebuild = False

            for shard in shards:
                st = shard.stat()
                prev_off, prev_mtime = offsets.get(shard.name, (0, 0))
                if st.st_size < prev_off:
                    needs_full_rebuild = True
                    break
                if st.st_size == prev_off and st.st_mtime_ns == prev_mtime:
                    continue
                with shard.open("rb") as f:
                    f.seek(prev_off)
                    raw = f.read()
                new_off = prev_off + len(raw)
                for line in raw.decode("utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    new_events.append((int(ev.get("ts_ns", 0)), shard.name, ev))
                updated_offsets.append((shard.name, new_off, st.st_mtime_ns))

            if needs_full_rebuild:
                self._rebuild_index(conn, shards)
                return

            if not new_events:
                return

            new_events.sort(key=lambda item: item[0])
            self._apply_events(conn, [e[2] for e in new_events])
            for name, off, mtime in updated_offsets:
                conn.execute(
                    "INSERT OR REPLACE INTO shard_offsets (shard_name, byte_offset, mtime_ns) VALUES (?, ?, ?)",
                    (name, off, mtime),
                )

    def _rebuild_index(self, conn: sqlite3.Connection, shards: List[Path]) -> None:
        conn.executescript(
            """
            DELETE FROM shard_offsets;
            DELETE FROM kv_state;
            DELETE FROM iterations;
            DELETE FROM hints;
            DELETE FROM iterations_fts;
            """
        )
        all_events: List[Tuple[int, Dict[str, Any]]] = []
        for shard in shards:
            st = shard.stat()
            raw = shard.read_bytes()
            for line in raw.decode("utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                    all_events.append((int(ev.get("ts_ns", 0)), ev))
                except json.JSONDecodeError:
                    continue
            conn.execute(
                "INSERT OR REPLACE INTO shard_offsets (shard_name, byte_offset, mtime_ns) VALUES (?, ?, ?)",
                (shard.name, len(raw), st.st_mtime_ns),
            )
        all_events.sort(key=lambda x: x[0])
        self._apply_events(conn, [e[1] for e in all_events])

    def _apply_events(self, conn: sqlite3.Connection, events: List[Dict[str, Any]]) -> None:
        config = self.load_campaign()
        nodes: Dict[str, IterationRecord] = {}
        for row in conn.execute("SELECT iter_id, json_blob FROM iterations"):
            nodes[row["iter_id"]] = IterationRecord.from_dict(json.loads(row["json_blob"]))

        hints: Dict[str, HumanHint] = {}
        for row in conn.execute("SELECT hint_id, json_blob FROM hints"):
            hints[row["hint_id"]] = HumanHint.from_dict(json.loads(row["json_blob"]))

        kv: Dict[str, Optional[str]] = {
            row["key"]: row["value"] for row in conn.execute("SELECT key, value FROM kv_state")
        }

        dirty_nodes = set()
        dirty_hints = set()

        for ev in events:
            etype = ev.get("type")
            iid = ev.get("iter_id")
            p = ev.get("payload") or {}

            if etype == "iter_started" and iid:
                rec = IterationRecord.from_dict(p)
                nodes[iid] = rec
                kv["active_iter_id"] = iid
                dirty_nodes.add(iid)

            elif etype == "phase_changed" and iid and iid in nodes:
                rec = nodes[iid]
                rec.phase = p["phase"]
                rec.phase_history.append(
                    {"phase": p["phase"], "timestamp": ev["ts"], "note": p.get("note", "")}
                )
                dirty_nodes.add(iid)

            elif etype == "exec_recorded" and iid and iid in nodes:
                rec = nodes[iid]
                rec.exec_trace.append(p)
                dirty_nodes.add(iid)

            elif etype == "evidence_added" and iid and iid in nodes:
                rec = nodes[iid]
                rec.evidences.append(p)
                dirty_nodes.add(iid)

            elif etype == "code_snapshotted" and iid and iid in nodes:
                rec = nodes[iid]
                rec.commit_sha = p.get("commit_sha")
                rec.git_ref = p.get("git_ref")
                rec.diff_stat = p.get("diff_stat", "")
                rec.diff_text = p.get("diff_text", "")
                dirty_nodes.add(iid)

            elif etype == "tamper_checked" and iid and iid in nodes:
                rec = nodes[iid]
                rec.tampered = bool(p.get("tampered", False))
                rec.tamper_details = list(p.get("details", []))
                dirty_nodes.add(iid)

            elif etype == "hardware_captured" and iid and iid in nodes:
                rec = nodes[iid]
                rec.hardware = dict(p)
                dirty_nodes.add(iid)

            elif etype == "verify_recorded" and iid and iid in nodes:
                rec = nodes[iid]
                rec.verify_passed = bool(p.get("passed"))
                rec.verify_summary = p.get("summary", "")
                dirty_nodes.add(iid)

            elif etype == "metrics_recorded" and iid and iid in nodes:
                rec = nodes[iid]
                rec.primary_metric_value = p.get("primary_metric_value")
                rec.speedup_vs_parent = p.get("speedup_vs_parent")
                rec.speedup_vs_baseline = p.get("speedup_vs_baseline")
                rec.peak_vram_mb = p.get("peak_vram_mb")
                rec.metrics_detail = p.get("metrics_detail") or {}
                dirty_nodes.add(iid)

            elif etype == "iter_finished" and iid and iid in nodes:
                rec = nodes[iid]
                rec.verdict = p["verdict"]
                rec.verdict_reason = p.get("reason", "")
                rec.failure_kind = p.get("failure_kind")
                rec.reverted_to = p.get("reverted_to")
                rec.takeaway = p.get("takeaway", "")
                rec.phase = Phase.DECIDED.value
                rec.finished_at = ev["ts"]
                rec.duration_s = p.get("duration_s")
                rec.phase_history.append(
                    {
                        "phase": Phase.DECIDED.value,
                        "timestamp": ev["ts"],
                        "note": f"{rec.verdict}: {rec.verdict_reason}",
                    }
                )
                if p.get("baseline_id") is not None:
                    kv["baseline_id"] = p["baseline_id"]
                if p.get("best_id") is not None:
                    kv["best_id"] = p["best_id"]
                if p.get("head_id") is not None:
                    kv["head_id"] = p["head_id"]
                if kv.get("active_iter_id") == iid:
                    kv["active_iter_id"] = None
                dirty_nodes.add(iid)

            elif etype == "iter_aborted" and iid and iid in nodes:
                rec = nodes[iid]
                rec.verdict = p.get("verdict", Verdict.ABORTED.value)
                rec.verdict_reason = p.get("reason", "Aborted")
                rec.failure_kind = p.get("failure_kind", "aborted")
                rec.takeaway = p.get("takeaway", rec.verdict_reason)
                rec.phase = Phase.DECIDED.value
                rec.finished_at = ev["ts"]
                rec.phase_history.append(
                    {
                        "phase": Phase.DECIDED.value,
                        "timestamp": ev["ts"],
                        "note": f"{rec.verdict}: {rec.verdict_reason}",
                    }
                )
                if kv.get("active_iter_id") == iid:
                    kv["active_iter_id"] = None
                dirty_nodes.add(iid)

            elif etype == "hint_added":
                h = HumanHint.from_dict(p)
                hints[h.hint_id] = h
                dirty_hints.add(h.hint_id)

            elif etype == "hint_toggled":
                hid = p.get("hint_id")
                if hid and hid in hints:
                    hints[hid].active = bool(p.get("active", False))
                    dirty_hints.add(hid)

        # Persist dirty nodes + refresh FTS5 rows
        for iid in dirty_nodes:
            rec = nodes[iid]
            conn.execute(
                """
                INSERT OR REPLACE INTO iterations
                (iter_id, seq, parent_id, worker_id, verdict, phase, primary_metric, verify_passed, tampered, json_blob)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.iter_id,
                    rec.seq,
                    rec.parent_id,
                    rec.worker_id,
                    rec.verdict,
                    rec.phase,
                    rec.primary_metric_value,
                    None if rec.verify_passed is None else (1 if rec.verify_passed else 0),
                    1 if rec.tampered else 0,
                    json.dumps(rec.to_dict(), ensure_ascii=False),
                ),
            )
            ev_text = " ".join(
                f"{e.get('title', '')} {e.get('summary', '')}" for e in rec.evidences
            )
            conn.execute("DELETE FROM iterations_fts WHERE iter_id = ?", (rec.iter_id,))
            conn.execute(
                """
                INSERT INTO iterations_fts
                (iter_id, title, motivation, hypothesis, takeaway, verdict_reason, evidence_text)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.iter_id,
                    rec.title,
                    rec.motivation,
                    rec.hypothesis,
                    rec.takeaway,
                    rec.verdict_reason,
                    ev_text,
                ),
            )

        for hid in dirty_hints:
            h = hints[hid]
            conn.execute(
                "INSERT OR REPLACE INTO hints (hint_id, timestamp, active, json_blob) VALUES (?, ?, ?, ?)",
                (h.hint_id, h.timestamp, 1 if h.active else 0, json.dumps(h.to_dict(), ensure_ascii=False)),
            )

        for k, v in kv.items():
            conn.execute("INSERT OR REPLACE INTO kv_state (key, value) VALUES (?, ?)", (k, v))

        # Keep config reference unused warning clean
        _ = config

    # ------------------------------------------------------------------
    # Fast Materialized Queries
    # ------------------------------------------------------------------

    def get_state(self) -> Dict[str, Optional[str]]:
        self.sync()
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM kv_state").fetchall()
        state: Dict[str, Optional[str]] = {
            "baseline_id": None,
            "best_id": None,
            "head_id": None,
            "active_iter_id": None,
        }
        for r in rows:
            state[r["key"]] = r["value"]
        return state

    def list_iterations(self) -> List[IterationRecord]:
        self.sync()
        with self._connect() as conn:
            rows = conn.execute("SELECT json_blob FROM iterations ORDER BY seq ASC").fetchall()
        return [IterationRecord.from_dict(json.loads(r["json_blob"])) for r in rows]

    def get_iteration(self, iter_id: str) -> IterationRecord:
        self.sync()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT json_blob FROM iterations WHERE iter_id = ?", (iter_id,)
            ).fetchone()
        if not row:
            raise KeyError(f"Iteration '{iter_id}' not found")
        return IterationRecord.from_dict(json.loads(row["json_blob"]))

    def list_hints(self, active_only: bool = False) -> List[HumanHint]:
        self.sync()
        query = "SELECT json_blob FROM hints"
        if active_only:
            query += " WHERE active = 1"
        query += " ORDER BY timestamp ASC"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return [HumanHint.from_dict(json.loads(r["json_blob"])) for r in rows]

    def search_iterations(self, query_text: str) -> List[str]:
        """Full-text FTS5 search across titles, hypotheses, takeaways, and profiler evidence."""
        self.sync()
        q = query_text.strip()
        if not q:
            return [n.iter_id for n in self.list_iterations()]
        # Escape FTS5 special operators cleanly by quoting terms
        safe_terms = " ".join(f'"{tok.replace(chr(34), "")}"*' for tok in q.split() if tok)
        with self._connect() as conn:
            try:
                rows = conn.execute(
                    "SELECT iter_id FROM iterations_fts WHERE iterations_fts MATCH ?",
                    (safe_terms,),
                ).fetchall()
                return [r["iter_id"] for r in rows]
            except sqlite3.OperationalError:
                like = f"%{q.lower()}%"
                rows = conn.execute(
                    "SELECT iter_id FROM iterations WHERE lower(json_blob) LIKE ?",
                    (like,),
                ).fetchall()
                return [r["iter_id"] for r in rows]
