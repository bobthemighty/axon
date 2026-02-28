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
# run_pipeline basics (shared fixture — single pipeline run)
# ---------------------------------------------------------------------------


class TestRunPipeline:
    """Core pipeline behaviour on the 3-file fixture."""

    @pytest.fixture()
    def pipeline_output(self, tmp_repo: Path, storage: KuzuBackend):
        calls: list[tuple[str, float]] = []

        def cb(phase: str, pct: float) -> None:
            calls.append((phase, pct))

        graph, result = run_pipeline(
            tmp_repo, storage, progress_callback=cb,
        )
        return graph, result, calls, storage

    def test_returns_pipeline_result(self, pipeline_output) -> None:
        _, result, _, _ = pipeline_output
        assert isinstance(result, PipelineResult)
        assert result.duration_seconds > 0.0

    def test_file_count(self, pipeline_output) -> None:
        _, result, _, _ = pipeline_output
        assert result.files == 3

    def test_finds_symbols(self, pipeline_output) -> None:
        _, result, _, _ = pipeline_output
        assert result.symbols >= 3

    def test_finds_relationships(self, pipeline_output) -> None:
        _, result, _, _ = pipeline_output
        assert result.relationships > 0

    def test_progress_phases(self, pipeline_output) -> None:
        _, _, calls, _ = pipeline_output
        phase_names = {name for name, _ in calls}
        assert "Walking files" in phase_names
        assert "Processing structure" in phase_names
        assert "Parsing code" in phase_names
        assert "Resolving imports" in phase_names
        assert "Tracing calls" in phase_names
        assert "Extracting heritage" in phase_names
        assert "Loading to storage" in phase_names

    def test_loads_to_storage(self, pipeline_output) -> None:
        _, _, _, storage = pipeline_output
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
# Full-phase tests (phases 7-11) and progress
# ---------------------------------------------------------------------------


class TestRunPipelineFullPhases:
    """Pipeline phases 7-11 populate the corresponding PipelineResult fields."""

    @pytest.fixture()
    def pipeline_output(self, rich_repo: Path, rich_storage: KuzuBackend):
        calls: list[tuple[str, float]] = []

        def cb(phase: str, pct: float) -> None:
            calls.append((phase, pct))

        graph, result = run_pipeline(
            rich_repo, rich_storage, progress_callback=cb,
        )
        return graph, result, calls

    def test_full_phases_result(self, pipeline_output) -> None:
        _, result, _ = pipeline_output

        assert isinstance(result, PipelineResult)
        assert result.files == 5
        assert result.symbols >= 5
        assert result.relationships > 0
        assert result.duration_seconds > 0.0

        assert isinstance(result.clusters, int) and result.clusters >= 0
        assert isinstance(result.processes, int) and result.processes >= 0
        assert isinstance(result.dead_code, int) and result.dead_code >= 1
        assert isinstance(result.coupled_pairs, int) and result.coupled_pairs == 0

    def test_progress_includes_all_phases(self, pipeline_output) -> None:
        _, _, calls = pipeline_output
        phase_names = {name for name, _ in calls}

        # Phases 1-6.
        assert "Walking files" in phase_names
        assert "Processing structure" in phase_names
        assert "Parsing code" in phase_names
        assert "Resolving imports" in phase_names
        assert "Tracing calls" in phase_names
        assert "Extracting heritage" in phase_names

        # Phases 7-11.
        assert "Analyzing types" in phase_names
        assert "Detecting communities" in phase_names
        assert "Detecting execution flows" in phase_names
        assert "Finding dead code" in phase_names
        assert "Analyzing git history" in phase_names
        assert "Loading to storage" in phase_names

        # Every phase reports both start and end.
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

        callers = storage.get_callers("function:src/auth.py:validate")
        caller_ids = {c.id for c in callers}
        assert "function:src/main.py:main" in caller_ids

        entry = FileEntry(
            path="src/auth.py",
            content=(tmp_repo / "src" / "auth.py").read_text(),
            language="python",
        )
        reindex_files([entry], tmp_repo, storage)

        callers_after = storage.get_callers("function:src/auth.py:validate")
        caller_ids_after = {c.id for c in callers_after}
        assert "function:src/main.py:main" in caller_ids_after

    def test_stashed_edge_filtered_when_source_deleted(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """If the source symbol no longer exists, the stashed edge is not restored."""
        run_pipeline(tmp_repo, storage, embeddings=False)

        (tmp_repo / "src" / "main.py").write_text(
            "# empty\nX = 1\n",
            encoding="utf-8",
        )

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

        callers = storage.get_callers("function:src/auth.py:validate")
        caller_ids = {c.id for c in callers}
        assert "function:src/main.py:main" not in caller_ids

    def test_reindex_no_inbound_edges_works(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """Reindexing a file with no inbound cross-file edges works cleanly."""
        run_pipeline(tmp_repo, storage, embeddings=False)

        entry = FileEntry(
            path="src/utils.py",
            content=(tmp_repo / "src" / "utils.py").read_text(),
            language="python",
        )
        reindex_files([entry], tmp_repo, storage)

        assert storage.get_node("function:src/utils.py:helper") is not None

    def test_no_duplicate_edges_when_both_files_dirty(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """Reindexing both files of a cross-file edge must not create duplicates."""
        run_pipeline(tmp_repo, storage, embeddings=False)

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
# _compute_changed_files — edge cases only
# (standard add/modify/delete paths are covered by TestIncrementalPipeline)
# ---------------------------------------------------------------------------


class TestComputeChangedFiles:
    """Edge cases for _compute_changed_files."""

    def test_unreadable_file_treated_as_unchanged(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """Files that fail to read should not appear as deleted."""
        import os

        if os.getuid() == 0:
            pytest.skip("Test requires non-root to restrict file permissions")

        run_pipeline(tmp_repo, storage, embeddings=False)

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
        """Second run with no changes -> incremental=True, changed_files=0."""
        run_pipeline(tmp_repo, storage, full=True, embeddings=False)

        _, result = run_pipeline(tmp_repo, storage, full=False, embeddings=False)

        assert result.incremental is True
        assert result.changed_files == 0

    def test_modified_file_is_reindexed(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """Modified file -> changed_files >= 1 and content is updated."""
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
        """Deleted file -> removed from storage."""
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
        """New file -> indexed."""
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
        """full=True -> always incremental=False."""
        run_pipeline(tmp_repo, storage, full=True, embeddings=False)

        _, result = run_pipeline(tmp_repo, storage, full=True, embeddings=False)

        assert result.incremental is False

    def test_cross_file_edges_survive_incremental(
        self, tmp_repo: Path, storage: KuzuBackend
    ) -> None:
        """End-to-end: cross-file edges survive an incremental reindex."""
        run_pipeline(tmp_repo, storage, full=True, embeddings=False)

        callers = storage.get_callers("function:src/auth.py:validate")
        assert any(c.id == "function:src/main.py:main" for c in callers)

        (tmp_repo / "src" / "auth.py").write_text(
            "from .utils import helper\n"
            "\n"
            "def validate():\n"
            "    helper()  # touched\n",
            encoding="utf-8",
        )

        _, result = run_pipeline(tmp_repo, storage, full=False, embeddings=False)
        assert result.incremental is True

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
