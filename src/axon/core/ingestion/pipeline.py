"""Pipeline orchestrator for Axon.

Runs all ingestion phases in sequence, populates an in-memory knowledge graph,
bulk-loads it into a storage backend, and returns a summary of the results.

Phases executed:
    0. Incremental diff (content-hash + git hint)
    1. File walking
    2. Structure processing (File/Folder nodes + CONTAINS edges)
    3. Code parsing (symbol nodes + DEFINES edges)
    4. Import resolution (IMPORTS edges)
    5. Call tracing (CALLS edges)
    6. Heritage extraction (EXTENDS / IMPLEMENTS edges)
    7. Type analysis (USES_TYPE edges)
    8. Community detection (COMMUNITY nodes + MEMBER_OF edges)
    9. Process detection (PROCESS nodes + STEP_IN_PROCESS edges)
    10. Dead code detection (flags unreachable symbols)
    11. Change coupling (COUPLED_WITH edges from git history)
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from axon.config.ignore import load_gitignore
from axon.core.embeddings.embedder import embed_graph, embed_nodes
from axon.core.graph.graph import KnowledgeGraph
from axon.core.graph.model import GraphRelationship, NodeLabel, RelType
from axon.core.ingestion.calls import process_calls
from axon.core.ingestion.community import process_communities
from axon.core.ingestion.coupling import process_coupling
from axon.core.ingestion.dead_code import process_dead_code
from axon.core.ingestion.heritage import process_heritage
from axon.core.ingestion.imports import process_imports
from axon.core.ingestion.parser_phase import process_parsing
from axon.core.ingestion.processes import process_processes
from axon.core.ingestion.structure import process_structure
from axon.core.ingestion.types import process_types
from axon.core.ingestion.walker import FileEntry, walk_repo
from axon.core.storage.base import StorageBackend

logger = logging.getLogger(__name__)


def _read_meta(repo_path: Path) -> dict[str, Any] | None:
    """Read ``.axon/meta.json`` and return its contents, or ``None`` if missing/corrupt."""
    meta_path = repo_path / ".axon" / "meta.json"
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _git_changed_files(repo_path: Path, since_commit: str) -> set[str] | None:
    """Return files changed between *since_commit* and HEAD, or ``None`` on failure."""
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", since_commit, "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return {line for line in result.stdout.strip().splitlines() if line}
    except Exception:
        pass
    return None


def _compute_changed_files(
    repo_path: Path,
    storage: StorageBackend,
    last_commit: str | None = None,
) -> tuple[set[str], set[str], set[str]]:
    """Compute ``(added, modified, deleted)`` file sets by content hash.

    Compares the storage's indexed file hashes against the current on-disk
    state.  *last_commit* is used as an optimisation hint via
    :func:`_git_changed_files` to narrow the set of files to check, but
    content hashes are authoritative.
    """
    from axon.core.ingestion.walker import discover_files

    gitignore = load_gitignore(repo_path)
    indexed = storage.get_indexed_files()

    # Narrow candidate set when we have a valid commit range.
    git_changed: set[str] | None = None
    if last_commit:
        git_changed = _git_changed_files(repo_path, last_commit)

    # Build on-disk hash map.
    resolved = repo_path.resolve()
    on_disk: dict[str, str] = {}
    for abs_path in discover_files(repo_path, gitignore):
        rel = str(abs_path.relative_to(resolved))
        if git_changed is not None and rel not in git_changed and rel in indexed:
            # Git says unchanged and we already have it — trust the old hash.
            on_disk[rel] = indexed[rel]
            continue
        try:
            content = abs_path.read_text(encoding="utf-8")
            on_disk[rel] = hashlib.sha256(content.encode()).hexdigest()
        except (UnicodeDecodeError, OSError):
            # Treat unreadable files as unchanged to avoid deleting valid
            # indexed data for files that are temporarily unreadable.
            if rel in indexed:
                on_disk[rel] = indexed[rel]
            else:
                logger.debug("Skipping unreadable new file: %s", rel)

    indexed_paths = set(indexed)
    on_disk_paths = set(on_disk)

    added = on_disk_paths - indexed_paths
    deleted = indexed_paths - on_disk_paths
    modified = {
        p for p in indexed_paths & on_disk_paths
        if indexed[p] != on_disk[p]
    }

    return added, modified, deleted


@dataclass
class PipelineResult:
    """Summary of a pipeline run."""

    files: int = 0
    symbols: int = 0
    relationships: int = 0
    clusters: int = 0
    processes: int = 0
    dead_code: int = 0
    coupled_pairs: int = 0
    embeddings: int = 0
    duration_seconds: float = 0.0
    incremental: bool = False
    changed_files: int = 0


_SYMBOL_LABELS: frozenset[NodeLabel] = frozenset(NodeLabel) - {
    NodeLabel.FILE,
    NodeLabel.FOLDER,
    NodeLabel.COMMUNITY,
    NodeLabel.PROCESS,
}


def get_head_sha(repo_path: Path) -> str | None:
    """Return the current git HEAD sha, or None if not in a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def _compute_dirty_node_ids(graph: KnowledgeGraph, dirty_files: set[str]) -> set[str]:
    """Find all node IDs in dirty files + their immediate CALLS neighbors."""
    if not dirty_files:
        return set()

    dirty_node_ids = {n.id for n in graph.iter_nodes() if n.file_path in dirty_files}

    neighbor_ids: set[str] = set()
    for node_id in dirty_node_ids:
        for rel in graph.get_outgoing(node_id, RelType.CALLS):
            neighbor_ids.add(rel.target)
        for rel in graph.get_incoming(node_id, RelType.CALLS):
            neighbor_ids.add(rel.source)

    return dirty_node_ids | neighbor_ids


def _run_incremental_global_phases(
    storage: StorageBackend,
    repo_path: Path,
    dirty_files: set[str],
    run_coupling: bool = False,
) -> None:
    """Run global phases incrementally using graph hydrated from storage."""

    storage.delete_synthetic_nodes()

    logger.info("Hydrating graph from storage...")
    graph = storage.load_graph()
    num_communities = process_communities(graph)
    logger.info("Communities: %d", num_communities)

    num_processes = process_processes(graph)
    logger.info("Processes: %d", num_processes)

    num_dead = process_dead_code(graph)
    logger.info("Dead code: %d", num_dead)

    new_nodes = (
        list(graph.get_nodes_by_label(NodeLabel.COMMUNITY))
        + list(graph.get_nodes_by_label(NodeLabel.PROCESS))
    )
    new_rels = (
        list(graph.get_relationships_by_type(RelType.MEMBER_OF))
        + list(graph.get_relationships_by_type(RelType.STEP_IN_PROCESS))
    )
    if new_nodes:
        storage.add_nodes(new_nodes)
    if new_rels:
        storage.add_relationships(new_rels)

    dead_ids = {n.id for n in graph.iter_nodes() if n.is_dead}
    alive_ids = {n.id for n in graph.iter_nodes() if not n.is_dead}
    storage.update_dead_flags(dead_ids, alive_ids)

    if run_coupling:
        storage.remove_relationships_by_type(RelType.COUPLED_WITH)
        num_coupled = process_coupling(graph, repo_path)
        coupled_rels = list(graph.get_relationships_by_type(RelType.COUPLED_WITH))
        if coupled_rels:
            storage.add_relationships(coupled_rels)
        logger.info("Coupling: %d pairs", num_coupled)

    dirty_node_ids = _compute_dirty_node_ids(graph, dirty_files)
    if dirty_node_ids:
        logger.info("Re-embedding %d nodes...", len(dirty_node_ids))
        try:
            embeddings = embed_nodes(graph, dirty_node_ids)
            if embeddings:
                storage.upsert_embeddings(embeddings)
        except Exception:
            logger.warning("Incremental embedding failed", exc_info=True)

    storage.rebuild_fts_indexes()

    logger.info("Incremental global phases complete.")


def _populate_counts_from_graph(result: PipelineResult, graph: KnowledgeGraph) -> None:
    """Fill result counts by inspecting the graph (used by incremental paths)."""
    result.symbols = sum(1 for n in graph.iter_nodes() if n.label in _SYMBOL_LABELS)
    result.relationships = graph.relationship_count
    result.clusters = len(list(graph.get_nodes_by_label(NodeLabel.COMMUNITY)))
    result.processes = len(list(graph.get_nodes_by_label(NodeLabel.PROCESS)))
    result.dead_code = sum(1 for n in graph.iter_nodes() if n.is_dead)


def run_pipeline(
    repo_path: Path,
    storage: StorageBackend | None = None,
    full: bool = False,
    progress_callback: Callable[[str, float], None] | None = None,
    embeddings: bool = True,
) -> tuple[KnowledgeGraph, PipelineResult]:
    """Run phases 1-11 of the ingestion pipeline.

    When *storage* is provided the graph is bulk-loaded into it after
    all phases complete.  When ``None``, only the in-memory graph is
    returned (useful for branch comparison snapshots).

    Parameters
    ----------
    repo_path:
        Root directory of the repository to analyse.
    storage:
        An already-initialised :class:`StorageBackend` to persist the graph.
        Pass ``None`` to skip storage loading.
    full:
        When ``True``, skip incremental-diff logic (Phase 0) and force a full
        re-index.
    progress_callback:
        Optional ``(phase_name, progress)`` callback where *progress* is a
        float in ``[0.0, 1.0]``.
    embeddings:
        When ``True`` (default), generate and store vector embeddings after
        bulk-loading.  Set to ``False`` to skip embedding generation.

    Returns
    -------
    tuple[KnowledgeGraph, PipelineResult]
        The populated graph and a summary dataclass with counts and timings.
    """
    from axon.core.ingestion.walker import read_file

    start = time.monotonic()
    result = PipelineResult()

    def report(phase: str, pct: float) -> None:
        if progress_callback is not None:
            progress_callback(phase, pct)

    # --- Phase 0: Incremental diff ---
    # When storage has existing data and full=False, try an incremental run.
    if not full and storage is not None:
        indexed = storage.get_indexed_files()
        if indexed:
            meta = _read_meta(repo_path)
            last_commit = meta.get("last_indexed_commit") if meta else None

            report("Computing diff", 0.0)
            added, modified, deleted = _compute_changed_files(
                repo_path, storage, last_commit,
            )
            report("Computing diff", 1.0)

            total_changed = len(added) + len(modified) + len(deleted)

            if total_changed == 0:
                # Nothing changed — early return with counts from storage.
                graph = storage.load_graph()
                result.incremental = True
                result.changed_files = 0
                result.files = len(indexed)
                _populate_counts_from_graph(result, graph)
                result.duration_seconds = time.monotonic() - start
                return graph, result

            # Delete removed files from storage.
            for fp in deleted:
                storage.remove_nodes_by_file(fp)

            # Read and reindex added + modified files.
            dirty_paths = added | modified
            file_entries: list[FileEntry] = []
            for fp in sorted(dirty_paths):
                abs_path = repo_path.resolve() / fp
                entry = read_file(repo_path.resolve(), abs_path)
                if entry is not None:
                    file_entries.append(entry)

            if file_entries:
                report("Reindexing files", 0.0)
                reindex_files(file_entries, repo_path, storage)
                report("Reindexing files", 1.0)

            # Run incremental global phases.
            report("Global phases", 0.0)
            _run_incremental_global_phases(
                storage, repo_path, dirty_paths | deleted,
            )
            report("Global phases", 1.0)

            # Load graph from storage to populate counts.
            graph = storage.load_graph()
            total_files = len(indexed) - len(deleted) + len(added)

            result.incremental = True
            result.changed_files = total_changed
            result.files = total_files
            _populate_counts_from_graph(result, graph)
            result.duration_seconds = time.monotonic() - start
            return graph, result

    # --- Full pipeline (phases 1-11) ---

    report("Walking files", 0.0)
    gitignore = load_gitignore(repo_path)
    files = walk_repo(repo_path, gitignore)
    result.files = len(files)
    report("Walking files", 1.0)

    graph = KnowledgeGraph()

    report("Processing structure", 0.0)
    process_structure(files, graph)
    report("Processing structure", 1.0)

    report("Parsing code", 0.0)
    parse_data = process_parsing(files, graph)
    report("Parsing code", 1.0)

    report("Resolving imports", 0.0)
    process_imports(parse_data, graph)
    report("Resolving imports", 1.0)

    report("Tracing calls", 0.0)
    process_calls(parse_data, graph)
    report("Tracing calls", 1.0)

    report("Extracting heritage", 0.0)
    process_heritage(parse_data, graph)
    report("Extracting heritage", 1.0)

    report("Analyzing types", 0.0)
    process_types(parse_data, graph)
    report("Analyzing types", 1.0)

    report("Detecting communities", 0.0)
    result.clusters = process_communities(graph)
    report("Detecting communities", 1.0)

    report("Detecting execution flows", 0.0)
    result.processes = process_processes(graph)
    report("Detecting execution flows", 1.0)

    report("Finding dead code", 0.0)
    result.dead_code = process_dead_code(graph)
    report("Finding dead code", 1.0)

    report("Analyzing git history", 0.0)
    result.coupled_pairs = process_coupling(graph, repo_path)
    report("Analyzing git history", 1.0)

    # Compute result counts before the optional embedding step so a
    # fastembed failure never leaves symbols/relationships at zero.
    result.symbols = sum(1 for n in graph.iter_nodes() if n.label in _SYMBOL_LABELS)
    result.relationships = graph.relationship_count

    if storage is not None:
        report("Loading to storage", 0.0)
        storage.bulk_load(graph)
        report("Loading to storage", 1.0)

        if embeddings:
            try:
                report("Generating embeddings", 0.0)
                node_embeddings = embed_graph(graph)
                storage.store_embeddings(node_embeddings)
                result.embeddings = len(node_embeddings)
                report("Generating embeddings", 1.0)
            except Exception:
                import logging as _logging
                _logging.getLogger(__name__).warning(
                    "Embedding phase failed — search will use FTS only",
                    exc_info=True,
                )
                report("Generating embeddings", 1.0)

    result.duration_seconds = time.monotonic() - start

    return graph, result


def reindex_files(
    file_entries: list[FileEntry],
    repo_path: Path,
    storage: StorageBackend,
) -> KnowledgeGraph:
    """Re-index specific files through phases 2-7 (file-local phases).

    Removes old nodes for these files from storage, re-parses them,
    and inserts updated nodes/relationships. Returns the partial graph
    for further processing (global phases, embeddings).

    Parameters
    ----------
    file_entries:
        The files to re-index (already read from disk).
    repo_path:
        Root directory of the repository.
    storage:
        An already-initialised storage backend.

    Returns
    -------
    KnowledgeGraph
        The partial in-memory graph containing only the reindexed files.
    """
    # 1. Stash inbound cross-file edges before deleting nodes.
    stashed: list[GraphRelationship] = []
    for entry in file_entries:
        stashed.extend(storage.get_inbound_cross_file_edges(entry.path))

    # 2. Delete old nodes and rebuild.
    for entry in file_entries:
        storage.remove_nodes_by_file(entry.path)

    graph = KnowledgeGraph()

    process_structure(file_entries, graph)
    parse_data = process_parsing(file_entries, graph)
    process_imports(parse_data, graph)
    process_calls(parse_data, graph)
    process_heritage(parse_data, graph)
    process_types(parse_data, graph)

    storage.add_nodes(list(graph.iter_nodes()))
    storage.add_relationships(list(graph.iter_relationships()))

    # 3. Restore valid stashed edges that were not regenerated by the fresh
    #    parse (avoids duplicates when both endpoints are in the dirty set).
    fresh_edge_keys = {
        (r.source, r.target, r.type) for r in graph.iter_relationships()
    }
    valid = [e for e in stashed
             if (e.source, e.target, e.type) not in fresh_edge_keys
             and storage.get_node(e.source) is not None
             and storage.get_node(e.target) is not None]
    if valid:
        storage.add_relationships(valid)

    storage.rebuild_fts_indexes()

    return graph


def build_graph(repo_path: Path) -> KnowledgeGraph:
    """Run phases 1-11 and return the in-memory graph (no storage load).

    This is used by branch comparison to build a graph snapshot without
    needing a storage backend.
    """
    graph, _ = run_pipeline(repo_path)
    return graph
