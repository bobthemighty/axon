"""Watch mode for Axon — re-indexes on file changes.

Uses ``watchfiles`` (Rust-backed) for efficient file system monitoring with
native debouncing.  Changes are processed in tiers:

- **File-local** (immediate): Phases 2-7 on changed files only.
- **Global** (after quiet period): Hydrate graph from storage, run
  communities/processes/dead-code on the full graph.
- **Embeddings** (with global): Re-embed dirty nodes + CALLS neighbors.
- **Coupling** (commit-triggered): Re-run git coupling when HEAD changes.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from axon.config.ignore import load_gitignore, should_ignore
from axon.config.languages import is_supported
from axon.core.ingestion.pipeline import (
    _get_head_sha,
    _run_incremental_global_phases,
)
from axon.core.ingestion.walker import FileEntry, read_file
from axon.core.storage.base import StorageBackend

logger = logging.getLogger(__name__)

# Debounce: global phases fire after this many seconds of no file changes.
QUIET_PERIOD = 5.0

# Maximum time dirty files can accumulate before forcing a global phase,
# even if changes keep arriving (prevents starvation under continuous writes).
MAX_DIRTY_AGE = 60.0

# How often watchfiles yields (controls quiet-period check granularity).
_POLL_INTERVAL_MS = 500


def _reindex_files(
    changed_paths: list[Path],
    repo_path: Path,
    storage: StorageBackend,
    gitignore_patterns: list[str] | None = None,
) -> tuple[int, set[str]]:
    """Re-index changed files through file-local phases.

    Returns (count_reindexed, set_of_relative_file_paths_reindexed).
    """
    from axon.core.ingestion.pipeline import reindex_files

    entries: list[FileEntry] = []
    reindexed_paths: set[str] = set()

    for abs_path in changed_paths:
        if not abs_path.is_file():
            try:
                relative = str(abs_path.relative_to(repo_path))
                storage.remove_nodes_by_file(relative)
                reindexed_paths.add(relative)
            except (ValueError, OSError):
                pass
            continue

        try:
            relative = str(abs_path.relative_to(repo_path))
        except ValueError:
            continue

        if should_ignore(relative, gitignore_patterns):
            continue

        if not is_supported(abs_path):
            continue

        entry = read_file(repo_path, abs_path)
        if entry is not None:
            entries.append(entry)
            reindexed_paths.add(relative)

    if entries:
        reindex_files(entries, repo_path, storage)

    return len(entries), reindexed_paths


async def watch_repo(
    repo_path: Path,
    storage: StorageBackend,
    *,
    stop_event: asyncio.Event | None = None,
    lock: asyncio.Lock | None = None,
) -> None:
    """Main watch loop — monitor files and re-index on changes.

    File-local reindex runs immediately on every change. Global phases
    (communities, processes, dead code, embeddings) run after a quiet
    period of QUIET_PERIOD seconds with no new changes. Coupling runs
    only when new git commits are detected.
    """
    import watchfiles

    async def _run_sync(fn, *args):
        if lock is not None:
            async with lock:
                return await asyncio.to_thread(fn, *args)
        return await asyncio.to_thread(fn, *args)

    gitignore = load_gitignore(repo_path)
    dirty_files: set[str] = set()
    last_change_time: float = 0.0
    first_dirty_time: float = 0.0
    global_lock = asyncio.Lock()
    last_known_commit = _get_head_sha(repo_path)

    logger.info("Watching %s for changes...", repo_path)

    async for changes in watchfiles.awatch(
        repo_path,
        rust_timeout=_POLL_INTERVAL_MS,
        stop_event=stop_event,
    ):
        # --- Tier 1: Immediate file-local reindex ---
        changed_paths: list[Path] = []
        seen: set[str] = set()
        for _change_type, path_str in changes:
            if path_str not in seen:
                seen.add(path_str)
                changed_paths.append(Path(path_str))

        if changed_paths:
            count, reindexed = await _run_sync(
                _reindex_files, changed_paths, repo_path, storage, gitignore,
            )
            if reindexed:
                dirty_files |= reindexed
                last_change_time = time.monotonic()
                if first_dirty_time == 0.0:
                    first_dirty_time = last_change_time
                logger.info("Reindexed %d file(s), %d paths dirty", count, len(reindexed))

        # --- Tier 2: Debounced global phases ---
        now = time.monotonic()
        quiet_elapsed = last_change_time > 0 and (now - last_change_time) >= QUIET_PERIOD
        starvation = first_dirty_time > 0 and (now - first_dirty_time) >= MAX_DIRTY_AGE
        if (
            dirty_files
            and not global_lock.locked()
            and (quiet_elapsed or starvation)
        ):
            snapshot = dirty_files.copy()
            dirty_files.clear()
            first_dirty_time = 0.0

            current_commit = await asyncio.to_thread(_get_head_sha, repo_path)
            run_coupling = current_commit != last_known_commit
            if run_coupling:
                last_known_commit = current_commit

            try:
                async with global_lock:
                    logger.info("Running incremental global phases...")
                    await _run_sync(
                        _run_incremental_global_phases,
                        storage, repo_path, snapshot, run_coupling,
                    )
            except Exception:
                logger.exception("Global phases failed; re-queueing dirty files")
                dirty_files |= snapshot
                last_change_time = time.monotonic()

    logger.info("Watch stopped.")
