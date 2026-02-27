"""Tests for the pipeline orchestrator (pipeline.py)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from axon.core.ingestion.pipeline import (
    PipelineResult,
    _compute_changed_files,
    _git_changed_files,
    _read_meta,
    reindex_files,
    run_pipeline,
)
from axon.core.ingestion.walker import FileEntry
from axon.core.storage.kuzu_backend import KuzuBackend


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_repo(tmp_path: Path) -> Path:
    """Create a small Python repository under a temporary directory.

    Layout::

        tmp_repo/
        +-- src/
            +-- main.py    (imports validate from auth, calls it)
            +-- auth.py    (imports helper from utils, calls it)
            +-- utils.py   (standalone helper function)
    """
    src = tmp_path / "src"
    src.mkdir()

    (src / "main.py").write_text(
        "from .auth import validate\n"
        "\n"
        "def main():\n"
        "    validate()\n",
        encoding="utf-8",
    )

    (src / "auth.py").write_text(
        "from .utils import helper\n"
        "\n"
        "def validate():\n"
        "    helper()\n",
        encoding="utf-8",
    )

    (src / "utils.py").write_text(
        "def helper():\n"
        "    pass\n",
        encoding="utf-8",
    )

    return tmp_path


@pytest.fixture()
def storage(tmp_path: Path) -> KuzuBackend:
    """Provide an initialised KuzuBackend for testing."""
    db_path = tmp_path / "test_db"
    backend = KuzuBackend()
    backend.initialize(db_path)
    yield backend
    backend.close()


# ---------------------------------------------------------------------------
# test_run_pipeline_basic
# ---------------------------------------------------------------------------


class TestRunPipelineBasic:
    """run_pipeline completes without error and returns a PipelineResult."""

    def test_run_pipeline_basic(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        _, result = run_pipeline(tmp_repo, storage)

        assert isinstance(result, PipelineResult)
        assert result.duration_seconds > 0.0


# ---------------------------------------------------------------------------
# test_run_pipeline_file_count
# ---------------------------------------------------------------------------


class TestRunPipelineFileCount:
    """The result reports exactly 3 files from the fixture repo."""

    def test_run_pipeline_file_count(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        _, result = run_pipeline(tmp_repo, storage)

        assert result.files == 3


# ---------------------------------------------------------------------------
# test_run_pipeline_finds_symbols
# ---------------------------------------------------------------------------


class TestRunPipelineFindsSymbols:
    """At least 3 symbols are discovered (main, validate, helper)."""

    def test_run_pipeline_finds_symbols(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        _, result = run_pipeline(tmp_repo, storage)

        assert result.symbols >= 3


# ---------------------------------------------------------------------------
# test_run_pipeline_finds_relationships
# ---------------------------------------------------------------------------


class TestRunPipelineFindsRelationships:
    """Relationships are created (CONTAINS, DEFINES, IMPORTS, CALLS)."""

    def test_run_pipeline_finds_relationships(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        _, result = run_pipeline(tmp_repo, storage)

        assert result.relationships > 0


# ---------------------------------------------------------------------------
# test_run_pipeline_progress_callback
# ---------------------------------------------------------------------------


class TestRunPipelineProgressCallback:
    """The progress callback is invoked with expected phase names."""

    def test_run_pipeline_progress_callback(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        calls: list[tuple[str, float]] = []

        def callback(phase: str, pct: float) -> None:
            calls.append((phase, pct))

        run_pipeline(tmp_repo, storage, progress_callback=callback)

        # At minimum, every phase should report start (0.0) and end (1.0).
        assert len(calls) >= 2

        phase_names = {name for name, _ in calls}
        assert "Walking files" in phase_names
        assert "Processing structure" in phase_names
        assert "Parsing code" in phase_names
        assert "Resolving imports" in phase_names
        assert "Tracing calls" in phase_names
        assert "Extracting heritage" in phase_names
        assert "Loading to storage" in phase_names


# ---------------------------------------------------------------------------
# test_run_pipeline_loads_to_storage
# ---------------------------------------------------------------------------


class TestRunPipelineLoadsToStorage:
    """After the pipeline runs, nodes are retrievable from storage."""

    def test_run_pipeline_loads_to_storage(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        run_pipeline(tmp_repo, storage)

        # File nodes should be stored. The walker produces paths relative to
        # repo root, so "src/main.py" should exist as a File node.
        node = storage.get_node("file:src/main.py:")
        assert node is not None
        assert node.name == "main.py"


# ---------------------------------------------------------------------------
# Richer fixture for full-phase tests
# ---------------------------------------------------------------------------


@pytest.fixture()
def rich_repo(tmp_path: Path) -> Path:
    """Create a repository with classes and type annotations for phases 7-11.

    Layout::

        rich_repo/
        +-- src/
            +-- models.py   (User class)
            +-- auth.py     (validate function using User type, calls check)
            +-- check.py    (check function, calls verify)
            +-- verify.py   (verify function -- standalone, no callers)
            +-- unused.py   (orphan function -- dead code candidate)
    """
    src = tmp_path / "src"
    src.mkdir()

    (src / "models.py").write_text(
        "class User:\n"
        "    def __init__(self, name: str):\n"
        "        self.name = name\n",
        encoding="utf-8",
    )

    (src / "auth.py").write_text(
        "from .models import User\n"
        "from .check import check\n"
        "\n"
        "def validate(user: User) -> bool:\n"
        "    return check(user)\n",
        encoding="utf-8",
    )

    (src / "check.py").write_text(
        "from .verify import verify\n"
        "\n"
        "def check(obj) -> bool:\n"
        "    return verify(obj)\n",
        encoding="utf-8",
    )

    (src / "verify.py").write_text(
        "def verify(obj) -> bool:\n"
        "    return obj is not None\n",
        encoding="utf-8",
    )

    (src / "unused.py").write_text(
        "def orphan_func():\n"
        "    pass\n",
        encoding="utf-8",
    )

    return tmp_path


@pytest.fixture()
def rich_storage(tmp_path: Path) -> KuzuBackend:
    """Provide an initialised KuzuBackend for the rich repo tests."""
    db_path = tmp_path / "rich_db"
    backend = KuzuBackend()
    backend.initialize(db_path)
    yield backend
    backend.close()


# ---------------------------------------------------------------------------
# test_run_pipeline_full_phases
# ---------------------------------------------------------------------------


class TestRunPipelineFullPhases:
    """Pipeline phases 7-11 populate the corresponding PipelineResult fields."""

    def test_run_pipeline_full_phases(
        self, rich_repo: Path, rich_storage: KuzuBackend
    ) -> None:
        _, result = run_pipeline(rich_repo, rich_storage)

        # Basic sanity checks.
        assert isinstance(result, PipelineResult)
        assert result.files == 5
        assert result.symbols >= 5  # User, __init__, validate, check, verify, orphan_func
        assert result.relationships > 0
        assert result.duration_seconds > 0.0

        # Phase 8 (communities) and Phase 9 (processes) return ints >= 0.
        # The exact count depends on the graph structure, but they must be
        # non-negative integers.
        assert isinstance(result.clusters, int)
        assert result.clusters >= 0

        assert isinstance(result.processes, int)
        assert result.processes >= 0

        # Phase 10 (dead code): orphan_func has no callers and is not a
        # constructor, test function, or dunder -- it should be flagged.
        assert isinstance(result.dead_code, int)
        assert result.dead_code >= 1

        # Phase 11 (coupling): no git repo, so coupling should be 0.
        assert isinstance(result.coupled_pairs, int)
        assert result.coupled_pairs == 0


# ---------------------------------------------------------------------------
# test_run_pipeline_progress_includes_new_phases
# ---------------------------------------------------------------------------


class TestRunPipelineProgressIncludesNewPhases:
    """Progress callback includes phase names for phases 7-11."""

    def test_run_pipeline_progress_includes_new_phases(
        self, rich_repo: Path, rich_storage: KuzuBackend
    ) -> None:
        calls: list[tuple[str, float]] = []

        def callback(phase: str, pct: float) -> None:
            calls.append((phase, pct))

        run_pipeline(rich_repo, rich_storage, progress_callback=callback)

        phase_names = {name for name, _ in calls}

        # Phases 1-6 (existing).
        assert "Walking files" in phase_names
        assert "Processing structure" in phase_names
        assert "Parsing code" in phase_names
        assert "Resolving imports" in phase_names
        assert "Tracing calls" in phase_names
        assert "Extracting heritage" in phase_names

        # Phases 7-11 (new).
        assert "Analyzing types" in phase_names
        assert "Detecting communities" in phase_names
        assert "Detecting execution flows" in phase_names
        assert "Finding dead code" in phase_names
        assert "Analyzing git history" in phase_names

        # Storage loading (always present).
        assert "Loading to storage" in phase_names

        # Every phase reports both start (0.0) and end (1.0).
        for phase_name in phase_names:
            phase_pcts = {pct for name, pct in calls if name == phase_name}
            assert 0.0 in phase_pcts, f"{phase_name} missing 0.0 progress"
            assert 1.0 in phase_pcts, f"{phase_name} missing 1.0 progress"


# ---------------------------------------------------------------------------
# Embedding phase integration
# ---------------------------------------------------------------------------


class TestRunPipelineEmbeddings:
    """The pipeline's embedding phase fires correctly."""

    def test_embedding_phase_in_progress(
        self, rich_repo: Path, rich_storage: KuzuBackend
    ) -> None:
        """Progress callback includes 'Generating embeddings' phase."""
        calls: list[tuple[str, float]] = []

        def callback(phase: str, pct: float) -> None:
            calls.append((phase, pct))

        run_pipeline(rich_repo, rich_storage, progress_callback=callback)

        phase_names = {name for name, _ in calls}
        assert "Generating embeddings" in phase_names

    def test_result_symbols_set_even_if_embed_fails(
        self, rich_repo: Path, rich_storage: KuzuBackend
    ) -> None:
        """result.symbols is correct even when embedding phase raises."""
        from unittest.mock import patch

        with patch(
            "axon.core.ingestion.pipeline.embed_graph",
            side_effect=RuntimeError("model not found"),
        ):
            _, result = run_pipeline(rich_repo, rich_storage)

        # symbols and relationships are computed before the embedding step
        assert result.symbols >= 5
        assert result.relationships > 0
        assert result.embeddings == 0

    def test_no_storage_skips_embedding(self, rich_repo: Path) -> None:
        """When storage=None, embedding phase is skipped entirely."""
        calls: list[tuple[str, float]] = []

        def callback(phase: str, pct: float) -> None:
            calls.append((phase, pct))

        _, result = run_pipeline(rich_repo, storage=None, progress_callback=callback)

        phase_names = {name for name, _ in calls}
        assert "Generating embeddings" not in phase_names
        assert result.embeddings == 0


# ---------------------------------------------------------------------------
# _read_meta
# ---------------------------------------------------------------------------


class TestReadMeta:
    """_read_meta returns meta dict or None."""

    def test_returns_none_when_no_meta(self, tmp_path: Path) -> None:
        assert _read_meta(tmp_path) is None

    def test_returns_dict_when_exists(self, tmp_path: Path) -> None:
        axon_dir = tmp_path / ".axon"
        axon_dir.mkdir()
        meta = {"version": "0.1.0", "last_indexed_commit": "abc123"}
        (axon_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

        result = _read_meta(tmp_path)
        assert result == meta

    def test_returns_none_for_corrupt_json(self, tmp_path: Path) -> None:
        axon_dir = tmp_path / ".axon"
        axon_dir.mkdir()
        (axon_dir / "meta.json").write_text("{invalid", encoding="utf-8")

        assert _read_meta(tmp_path) is None


# ---------------------------------------------------------------------------
# Issue #12: reindex_files preserves inbound cross-file edges
# ---------------------------------------------------------------------------


class TestReindexPreservesInboundEdges:
    """reindex_files must not destroy inbound edges from other files."""

    def test_cross_file_call_survives_reindex(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """main.py CALLS validate in auth.py. Reindexing auth.py must keep the edge."""
        run_pipeline(tmp_repo, storage, embeddings=False)

        # Verify the cross-file CALLS edge exists (main -> validate).
        callers = storage.get_callers("function:src/auth.py:validate")
        caller_ids = {c.id for c in callers}
        assert "function:src/main.py:main" in caller_ids

        # Now reindex only auth.py (simulates a file edit).
        entry = FileEntry(
            path="src/auth.py",
            content=(tmp_repo / "src" / "auth.py").read_text(),
            language="python",
        )
        reindex_files([entry], tmp_repo, storage)

        # The CALLS edge from main.py -> validate MUST survive.
        callers_after = storage.get_callers("function:src/auth.py:validate")
        caller_ids_after = {c.id for c in callers_after}
        assert "function:src/main.py:main" in caller_ids_after

    def test_stashed_edge_filtered_when_source_deleted(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """If the source symbol no longer exists, the stashed edge is not restored."""
        run_pipeline(tmp_repo, storage, embeddings=False)

        # Rewrite main.py to remove the main() function entirely.
        (tmp_repo / "src" / "main.py").write_text(
            "# empty\nX = 1\n",
            encoding="utf-8",
        )

        # Reindex both files (main.py loses main(), auth.py unchanged).
        entries = [
            FileEntry(
                path="src/main.py",
                content=(tmp_repo / "src" / "main.py").read_text(),
                language="python",
            ),
            FileEntry(
                path="src/auth.py",
                content=(tmp_repo / "src" / "auth.py").read_text(),
                language="python",
            ),
        ]
        reindex_files(entries, tmp_repo, storage)

        # main() was deleted, so the old CALLS edge should NOT be restored.
        callers = storage.get_callers("function:src/auth.py:validate")
        caller_ids = {c.id for c in callers}
        assert "function:src/main.py:main" not in caller_ids

    def test_reindex_no_inbound_edges_works(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """Reindexing a file with no inbound cross-file edges works cleanly."""
        run_pipeline(tmp_repo, storage, embeddings=False)

        # utils.py has no cross-file inbound CALLS edges in this fixture.
        entry = FileEntry(
            path="src/utils.py",
            content=(tmp_repo / "src" / "utils.py").read_text(),
            language="python",
        )
        reindex_files([entry], tmp_repo, storage)

        # helper should still exist.
        assert storage.get_node("function:src/utils.py:helper") is not None

    def test_no_duplicate_edges_when_both_files_dirty(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """Reindexing both files of a cross-file edge must not create duplicates."""
        run_pipeline(tmp_repo, storage, embeddings=False)

        # Reindex both main.py and auth.py together.
        entries = [
            FileEntry(
                path="src/main.py",
                content=(tmp_repo / "src" / "main.py").read_text(),
                language="python",
            ),
            FileEntry(
                path="src/auth.py",
                content=(tmp_repo / "src" / "auth.py").read_text(),
                language="python",
            ),
        ]
        reindex_files(entries, tmp_repo, storage)

        # The CALLS edge main -> validate should exist exactly once.
        callers = storage.get_callers("function:src/auth.py:validate")
        caller_ids = [c.id for c in callers]
        assert caller_ids.count("function:src/main.py:main") == 1

# ---------------------------------------------------------------------------
# _git_changed_files
# ---------------------------------------------------------------------------


class TestGitChangedFiles:
    """_git_changed_files detects files changed between commits."""

    def _init_git(self, repo_path: Path) -> str:
        """Initialise a git repo, commit all files, return the SHA."""
        import os

        subprocess.run(["git", "init"], cwd=repo_path, capture_output=True, check=True)
        subprocess.run(["git", "add", "."], cwd=repo_path, capture_output=True, check=True)
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "test",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "test",
            "GIT_COMMITTER_EMAIL": "t@t",
        }
        subprocess.run(
            ["git", "commit", "-m", "init"],
            cwd=repo_path, capture_output=True, check=True, env=env,
        )
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_path, capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()

    def test_detects_changed_files(self, tmp_repo: Path) -> None:
        import os

        sha1 = self._init_git(tmp_repo)

        # Modify a file and commit.
        (tmp_repo / "src" / "main.py").write_text("# changed\n", encoding="utf-8")
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "test",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "test",
            "GIT_COMMITTER_EMAIL": "t@t",
        }
        subprocess.run(["git", "add", "."], cwd=tmp_repo, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "change"],
            cwd=tmp_repo, capture_output=True, env=env,
        )

        changed = _git_changed_files(tmp_repo, sha1)
        assert changed is not None
        assert "src/main.py" in changed

    def test_empty_for_same_commit(self, tmp_repo: Path) -> None:
        sha = self._init_git(tmp_repo)
        changed = _git_changed_files(tmp_repo, sha)
        assert changed is not None
        assert len(changed) == 0

    def test_returns_none_for_invalid_sha(self, tmp_repo: Path) -> None:
        self._init_git(tmp_repo)
        result = _git_changed_files(tmp_repo, "0000000000000000000000000000000000000000")
        assert result is None


# ---------------------------------------------------------------------------
# _compute_changed_files
# ---------------------------------------------------------------------------


class TestComputeChangedFiles:
    """_compute_changed_files detects added, modified, and deleted files."""

    def test_detects_modified_file(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        run_pipeline(tmp_repo, storage, embeddings=False)

        # Modify a file on disk.
        (tmp_repo / "src" / "main.py").write_text("# changed\n", encoding="utf-8")

        added, modified, deleted = _compute_changed_files(tmp_repo, storage)
        assert "src/main.py" in modified

    def test_detects_new_file(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        run_pipeline(tmp_repo, storage, embeddings=False)

        # Add a new file.
        (tmp_repo / "src" / "new_module.py").write_text(
            "def new_func():\n    pass\n", encoding="utf-8"
        )

        added, modified, deleted = _compute_changed_files(tmp_repo, storage)
        assert "src/new_module.py" in added

    def test_detects_deleted_file(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        run_pipeline(tmp_repo, storage, embeddings=False)

        # Delete a file.
        (tmp_repo / "src" / "utils.py").unlink()

        added, modified, deleted = _compute_changed_files(tmp_repo, storage)
        assert "src/utils.py" in deleted

    def test_returns_empty_when_nothing_changed(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        run_pipeline(tmp_repo, storage, embeddings=False)

        added, modified, deleted = _compute_changed_files(tmp_repo, storage)
        assert len(added) == 0
        assert len(modified) == 0
        assert len(deleted) == 0

    def test_unreadable_file_treated_as_unchanged(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """Files that fail to read should not appear as deleted."""
        import os

        if os.getuid() == 0:
            pytest.skip("Test requires non-root to restrict file permissions")

        run_pipeline(tmp_repo, storage, embeddings=False)

        # Make a file unreadable.
        target = tmp_repo / "src" / "utils.py"
        target.chmod(0o000)

        try:
            added, modified, deleted = _compute_changed_files(tmp_repo, storage)
            assert "src/utils.py" not in deleted
        finally:
            target.chmod(0o644)


# ---------------------------------------------------------------------------
# Incremental pipeline (Phase 0 in run_pipeline)
# ---------------------------------------------------------------------------


class TestIncrementalPipeline:
    """run_pipeline with full=False uses incremental mode when storage has data."""

    def test_no_changes_returns_incremental(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """Second run with no changes → incremental=True, changed_files=0."""
        run_pipeline(tmp_repo, storage, full=True, embeddings=False)

        _, result = run_pipeline(tmp_repo, storage, full=False, embeddings=False)

        assert result.incremental is True
        assert result.changed_files == 0

    def test_modified_file_is_reindexed(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """Modified file → changed_files >= 1 and content is updated."""
        run_pipeline(tmp_repo, storage, full=True, embeddings=False)

        (tmp_repo / "src" / "utils.py").write_text(
            "def helper():\n    return 42\n",
            encoding="utf-8",
        )

        _, result = run_pipeline(tmp_repo, storage, full=False, embeddings=False)

        assert result.incremental is True
        assert result.changed_files >= 1

        node = storage.get_node("function:src/utils.py:helper")
        assert node is not None
        assert "42" in node.content

    def test_deleted_file_removed_from_storage(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """Deleted file → removed from storage."""
        run_pipeline(tmp_repo, storage, full=True, embeddings=False)
        assert storage.get_node("file:src/utils.py:") is not None

        (tmp_repo / "src" / "utils.py").unlink()

        _, result = run_pipeline(tmp_repo, storage, full=False, embeddings=False)

        assert result.incremental is True
        assert storage.get_node("file:src/utils.py:") is None
        assert storage.get_node("function:src/utils.py:helper") is None

    def test_new_file_is_indexed(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """New file → indexed."""
        run_pipeline(tmp_repo, storage, full=True, embeddings=False)

        (tmp_repo / "src" / "new_mod.py").write_text(
            "def brand_new():\n    pass\n",
            encoding="utf-8",
        )

        _, result = run_pipeline(tmp_repo, storage, full=False, embeddings=False)

        assert result.incremental is True
        assert result.changed_files >= 1
        assert storage.get_node("function:src/new_mod.py:brand_new") is not None

    def test_full_true_always_non_incremental(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """full=True → always incremental=False."""
        run_pipeline(tmp_repo, storage, full=True, embeddings=False)

        _, result = run_pipeline(tmp_repo, storage, full=True, embeddings=False)

        assert result.incremental is False

    def test_cross_file_edges_survive_incremental(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """End-to-end: cross-file edges survive an incremental reindex."""
        run_pipeline(tmp_repo, storage, full=True, embeddings=False)

        # Verify the edge exists.
        callers = storage.get_callers("function:src/auth.py:validate")
        assert any(c.id == "function:src/main.py:main" for c in callers)

        # Touch auth.py (no semantic change) to trigger reindex.
        (tmp_repo / "src" / "auth.py").write_text(
            "from .utils import helper\n"
            "\n"
            "def validate():\n"
            "    helper()  # touched\n",
            encoding="utf-8",
        )

        _, result = run_pipeline(tmp_repo, storage, full=False, embeddings=False)
        assert result.incremental is True

        # The cross-file edge must survive.
        callers_after = storage.get_callers("function:src/auth.py:validate")
        assert any(c.id == "function:src/main.py:main" for c in callers_after)

    def test_result_files_reflects_total_repo(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """result.files should reflect total repo files, not just changed."""
        run_pipeline(tmp_repo, storage, full=True, embeddings=False)

        (tmp_repo / "src" / "utils.py").write_text(
            "def helper():\n    return 99\n",
            encoding="utf-8",
        )

        _, result = run_pipeline(tmp_repo, storage, full=False, embeddings=False)

        # The fixture has 3 files; all should be counted.
        assert result.files == 3
