"""Git-native snapshot, ref preservation (`refs/warpline/*`), rollback, and worktree backend."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Optional, Tuple


class GitError(RuntimeError):
    pass


class GitBackend:
    """Manages Git commits, pinned refs, diffs, and multi-worker worktrees."""

    REF_PREFIX = "refs/warpline"

    def __init__(self, repo_root: Path):
        self.repo_root = Path(repo_root).resolve()

    def _run(
        self,
        *args: str,
        cwd: Optional[Path] = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.repo_root),
            capture_output=True,
            text=True,
        )
        if check and proc.returncode != 0:
            raise GitError(
                f"git {' '.join(args)} failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        return proc

    def is_repo(self) -> bool:
        proc = self._run("rev-parse", "--is-inside-work-tree", check=False)
        return proc.returncode == 0 and proc.stdout.strip() == "true"

    def ensure_repo(
        self,
        user_name: str = "warpline-agent",
        user_email: str = "warpline@local",
    ) -> None:
        if not self.is_repo():
            self._run("init")
            self._run("config", "user.name", user_name)
            self._run("config", "user.email", user_email)
        else:
            if self._run("config", "user.name", check=False).returncode != 0:
                self._run("config", "user.name", user_name)
            if self._run("config", "user.email", check=False).returncode != 0:
                self._run("config", "user.email", user_email)

    def head_sha(self, cwd: Optional[Path] = None) -> Optional[str]:
        proc = self._run("rev-parse", "HEAD", cwd=cwd, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else None

    def resolve_ref(self, ref: str) -> Optional[str]:
        proc = self._run("rev-parse", "--verify", ref, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else None

    def git_dir(self, cwd: Optional[Path] = None) -> Path:
        proc = self._run("rev-parse", "--git-common-dir", cwd=cwd)
        raw = proc.stdout.strip()
        p = Path(raw)
        return p if p.is_absolute() else ((cwd or self.repo_root) / p).resolve()

    def ensure_local_exclude(self, cwd: Optional[Path] = None) -> Path:
        """Exclude Warpline local state via `.git/info/exclude` without touching tracked `.gitignore`."""
        exclude_path = self.git_dir(cwd=cwd) / "info" / "exclude"
        exclude_path.parent.mkdir(parents=True, exist_ok=True)
        existing = exclude_path.read_text(encoding="utf-8") if exclude_path.exists() else ""
        entries = [
            ".warpline/",
            "__pycache__/",
            "*.pyc",
            "*.nsys-rep",
            "*.ncu-rep",
            "*.sqlite*",
        ]
        existing_lines = set(existing.splitlines())
        missing = [e for e in entries if e not in existing_lines]
        if missing:
            prefix = existing.rstrip("\n")
            block = "\n".join(missing)
            exclude_path.write_text(
                f"{prefix}\n{block}\n" if prefix else f"{block}\n",
                encoding="utf-8",
            )
        return exclude_path

    def dirty_files(self, cwd: Optional[Path] = None) -> List[str]:
        """Return modified/untracked file paths from `git status --porcelain`."""
        proc = self._run("status", "--porcelain", cwd=cwd, check=False)
        if proc.returncode != 0:
            return []
        files: List[str] = []
        for line in proc.stdout.splitlines():
            if len(line) >= 4:
                files.append(line[3:].strip())
        return files

    def is_dirty(self, cwd: Optional[Path] = None) -> bool:
        return bool(self.dirty_files(cwd=cwd))

    def current_branch(self, cwd: Optional[Path] = None) -> Optional[str]:
        proc = self._run("symbolic-ref", "--short", "HEAD", cwd=cwd, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else None

    def restore_patch_from_ref(
        self,
        source_ref: str,
        base_ref: Optional[str] = None,
        cwd: Optional[Path] = None,
    ) -> List[str]:
        """Apply files changed in `source_ref` (vs `base_ref`) into the working tree without moving HEAD."""
        work_cwd = cwd or self.repo_root
        if base_ref:
            proc = self._run("diff", "--name-status", base_ref, source_ref, cwd=work_cwd)
        else:
            proc = self._run("diff-tree", "--no-commit-id", "--name-status", "-r", source_ref, cwd=work_cwd)
        touched: List[str] = []
        for line in proc.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            status = parts[0]
            path = parts[-1]
            if status.startswith("D"):
                target = work_cwd / path
                if target.exists():
                    target.unlink()
            else:
                self._run("checkout", source_ref, "--", path, cwd=work_cwd)
            touched.append(path)
        return touched

    def list_warpline_refs(self) -> List[str]:
        proc = self._run("for-each-ref", "--format=%(refname)", f"{self.REF_PREFIX}/", check=False)
        if proc.returncode != 0:
            return []
        return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]

    def delete_all_warpline_refs(self) -> int:
        refs = self.list_warpline_refs()
        for ref in refs:
            self._run("update-ref", "-d", ref, check=False)
        return len(refs)

    def snapshot_commit(
        self,
        iter_id: str,
        title: str,
        body: str = "",
        cwd: Optional[Path] = None,
    ) -> Tuple[str, str]:
        """Stage changes in workspace (respecting .gitignore), commit, and pin `refs/warpline/<id>`."""
        work_cwd = cwd or self.repo_root
        self._run("add", "-A", cwd=work_cwd)
        msg = f"[{iter_id}] {title}"
        if body:
            msg = f"{msg}\n\n{body}"
        self._run("commit", "--allow-empty", "-m", msg, cwd=work_cwd)
        sha = self.head_sha(cwd=work_cwd)
        assert sha is not None
        ref = f"{self.REF_PREFIX}/{iter_id}"
        self._run("update-ref", ref, sha)
        return sha, ref

    def reset_to(self, target_ref_or_sha: str, cwd: Optional[Path] = None) -> str:
        """Reset working checkout back to target commit without removing pinned refs."""
        work_cwd = cwd or self.repo_root
        self._run("reset", "--hard", target_ref_or_sha, cwd=work_cwd)
        sha = self.head_sha(cwd=work_cwd)
        assert sha is not None
        return sha

    def diff_between(
        self,
        base_ref: Optional[str],
        head_ref: str,
        max_chars: int = 300000,
    ) -> Tuple[str, str]:
        """Return (diff_stat, unified_diff) between any two commits/refs (including reverted ones)."""
        if not base_ref:
            stat = self._run("show", "--stat", "--format=", head_ref).stdout.strip()
            diff = self._run("show", "--format=", head_ref).stdout
        else:
            stat = self._run("diff", "--stat", base_ref, head_ref).stdout.strip()
            diff = self._run("diff", base_ref, head_ref).stdout
        if len(diff) > max_chars:
            diff = (
                diff[:max_chars]
                + f"\n... [diff truncated at {max_chars} chars; run `git diff {base_ref or ''} {head_ref}`]"
            )
        return stat, diff

    # ------------------------------------------------------------------
    # Multi-GPU / Parallel Worker Worktree Primitives
    # ------------------------------------------------------------------

    def create_worker_worktree(self, worker_id: str, base_ref: str) -> Path:
        """Create an isolated detached Git worktree under `.warpline/worktrees/<worker_id>`."""
        wt_dir = self.repo_root / ".warpline" / "worktrees" / worker_id
        if wt_dir.exists():
            self.remove_worker_worktree(worker_id)
        wt_dir.parent.mkdir(parents=True, exist_ok=True)
        self._run("worktree", "add", "--detach", str(wt_dir), base_ref)
        return wt_dir

    def remove_worker_worktree(self, worker_id: str) -> None:
        wt_dir = self.repo_root / ".warpline" / "worktrees" / worker_id
        self._run("worktree", "remove", "--force", str(wt_dir), check=False)
        self._run("worktree", "prune", check=False)
