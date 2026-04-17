"""Tests for docs/architecture.md documentation completeness."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ARCH_DOC = ROOT / "docs" / "architecture.md"


@pytest.fixture(scope="module")
def arch_text() -> str:
    return ARCH_DOC.read_text(encoding="utf-8")


class TestExistingSectionsPreserved:
    """Ensure original sections are not removed."""

    @pytest.mark.parametrize("heading", [
        "# \u67b6\u6784\u8bbe\u8ba1",
        "## \u6a21\u5757\u4f9d\u8d56\u5173\u7cfb",
        "## \u6570\u636e\u6d41",
        "## \u6a21\u62df\u5668\u5C42\u7ea7",
        "## DVFSEnv \u63a5\u53e3",
    ])
    def test_original_heading_exists(self, arch_text: str, heading: str) -> None:
        assert heading in arch_text, f"Missing original heading: {heading}"


class TestDeviceBackendInSimulatorLayer:
    """Verify DeviceBackend appears in the simulator layer."""

    def test_device_backend_in_dependency_diagram(self, arch_text: str) -> None:
        assert "device_backend" in arch_text
        assert "simulator/" in arch_text
        lines = arch_text.splitlines()
        sim_lines = [l for l in lines if "simulator/" in l and "device_backend" in l]
        assert len(sim_lines) >= 1, "device_backend not on simulator line"

    def test_l3_row_updated(self, arch_text: str) -> None:
        assert "DeviceBackend" in arch_text
        lines = arch_text.splitlines()
        l3_lines = [l for l in lines if "L3" in l and "device_backend" in l]
        assert len(l3_lines) == 1, "L3 row should reference device_backend"


class TestScriptsInDependencyDiagram:
    """Verify auto_tune and monitor_and_tune appear in scripts layer."""

    def test_auto_tune_in_scripts_line(self, arch_text: str) -> None:
        lines = arch_text.splitlines()
        script_lines = [l for l in lines if "scripts/" in l and "auto_tune" in l]
        assert len(script_lines) >= 1, "auto_tune not in scripts line"

    def test_monitor_and_tune_in_scripts_line(self, arch_text: str) -> None:
        lines = arch_text.splitlines()
        script_lines = [l for l in lines if "scripts/" in l and "monitor_and_tune" in l]
        assert len(script_lines) >= 1, "monitor_and_tune not in scripts line"


class TestOnlineTuningDataFlow:
    """Verify the new online tuning data flow section."""

    def test_section_heading_exists(self, arch_text: str) -> None:
        assert "## \u5728\u7ebf\u8c03\u4f18\u6570\u636e\u6d41" in arch_text

    def test_data_flow_contains_all_nodes(self, arch_text: str) -> None:
        nodes = [
            "QGTF log",
            "QGTFCollector.follow()",
            'DVFSEnv(backend="device")',
            "Agent.select_action(obs)",
            "ADB.set_dcvs_params(params)",
        ]
        for node in nodes:
            assert node in arch_text, f"Missing data flow node: {node}"

    def test_data_flow_has_arrows(self, arch_text: str) -> None:
        assert "\u2193" in arch_text or "->" in arch_text

    def test_script_table_exists(self, arch_text: str) -> None:
        assert "### \u811a\u672c\u5165\u53e3" in arch_text
        assert "scripts/auto_tune.py" in arch_text
        assert "scripts/monitor_and_tune.py" in arch_text

    def test_script_descriptions(self, arch_text: str) -> None:
        assert "auto_tune.py" in arch_text
        assert "monitor_and_tune.py" in arch_text
        assert "QGTFCollector" in arch_text
