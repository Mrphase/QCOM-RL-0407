"""Tests for README.md documentation completeness."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"


@pytest.fixture(scope="module")
def readme_text() -> str:
    return README.read_text(encoding="utf-8")


class TestReadmeSections:
    """Verify that required documentation sections exist."""

    def test_log_monitoring_section_exists(self, readme_text: str) -> None:
        assert "## Log" in readme_text
        assert "scripts/collect.py" in readme_text

    def test_collector_follow_documented(self, readme_text: str) -> None:
        assert "QGTFCollector.follow()" in readme_text
        assert "handle_line()" in readme_text
        assert "switch_log_if_needed()" in readme_text

    def test_auto_tune_section_exists(self, readme_text: str) -> None:
        assert "scripts/auto_tune.py" in readme_text
        assert "run_episode()" in readme_text

    def test_monitor_and_tune_section_exists(self, readme_text: str) -> None:
        assert "scripts/monitor_and_tune.py" in readme_text
        assert "monitor_loop()" in readme_text
        assert "run_tuning_episode()" in readme_text

    def test_implemented_features_section(self, readme_text: str) -> None:
        assert "[x]" in readme_text
        implemented_count = readme_text.count("- [x]")
        assert implemented_count >= 15, f"Expected >= 15 implemented items, got {implemented_count}"

    def test_todo_features_section(self, readme_text: str) -> None:
        assert "[ ]" in readme_text
        todo_count = readme_text.count("- [ ]")
        assert todo_count >= 4, f"Expected >= 4 todo items, got {todo_count}"

    def test_existing_sections_preserved(self, readme_text: str) -> None:
        for heading in [
            "DVFS-RL",
            "3-Phase Roadmap",
        ]:
            assert heading in readme_text, f"Missing existing section: {heading}"

    def test_key_code_references(self, readme_text: str) -> None:
        refs = [
            "data/collector.py",
            "Record begin",
            "Record stop",
            "start_round()",
            "stop_round()",
            "save_manifest()",
            "DVFSEnv",
            "SafetyGuardrail",
        ]
        for ref in refs:
            assert ref in readme_text, f"Missing code reference: {ref}"

    def test_directory_tree_includes_new_scripts(self, readme_text: str) -> None:
        assert "auto_tune.py" in readme_text
        assert "monitor_and_tune.py" in readme_text
        assert "device_backend.py" in readme_text