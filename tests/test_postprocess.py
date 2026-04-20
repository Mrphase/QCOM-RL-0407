"""Tests for dvfs_rl.data.postprocess — CSV enrichment."""

from __future__ import annotations

import numpy as np
import pytest

from dvfs_rl.data.postprocess import (
    JANK_APP_DEADLINE,
    JANK_DROPPED,
    JANK_GPU_RELATED,
    JANK_SF_GPU_DEADLINE,
    enrich_csv,
)
from dvfs_rl.data.reward import RewardCalculator, compute_jank_penalty


# ── Helpers ──────────────────────────────────────────────────────

def _make_rows(n: int, base_ts_ns: int = 1_000_000_000, interval_ns: int = 16_666_666) -> list:
    """Create n CSV-like row dicts with plausible defaults."""
    rows = []
    gpu_uj = 95_000_000_000
    cpu_m_uj = 61_000_000_000
    for i in range(n):
        ts = base_ts_ns + i * interval_ns
        # Energy increases every ~58 frames
        if i > 0 and i % 58 == 0:
            gpu_uj += 400_000   # ~400 mJ per second
            cpu_m_uj += 200_000
        rows.append({
            "frame_ts_ns": str(ts),
            "actual_dur_ms": "0",  # most frames have 0
            "gpu_freq_hz": "282000000",
            "gpu_usage_pct": "15.0",
            "gpu_power_mw": "0",
            "cpu_power_mw": "0",
            "gpu_uj": str(gpu_uj),
            "cpu_m_uj": str(cpu_m_uj),
            "fence_avg_latency_ms": "10.5",
            "gpu_headroom_ms": "5.0",
            "jank_type": "1",  # SF scheduling (normal)
            "on_time_finish": "1",
            "gpu_jank_rate": "0",
        })
    return rows


# ── Test: Power Enrichment ───────────────────────────────────────

class TestPowerEnrichment:
    def test_power_computed_from_energy(self) -> None:
        rows = _make_rows(120)
        # Before enrichment
        assert all(float(r["gpu_power_mw"]) == 0 for r in rows)

        rows = enrich_csv(rows)

        # After enrichment, frames past the window should have power > 0
        # (because gpu_uj jumps at frame 58)
        late_power = [float(r["gpu_power_mw"]) for r in rows[60:]]
        assert any(p > 0 for p in late_power), "Power should be computed from energy deltas"

    def test_power_zero_when_energy_flat(self) -> None:
        rows = _make_rows(30)
        # All frames have same gpu_uj (no energy change)
        rows = enrich_csv(rows)
        # Power should be 0 (no delta)
        assert all(float(r["gpu_power_mw"]) == 0 for r in rows)


# ── Test: Duration Enrichment ────────────────────────────────────

class TestDurationEnrichment:
    def test_duration_filled_from_timestamps(self) -> None:
        rows = _make_rows(10)
        assert all(float(r["actual_dur_ms"]) == 0 for r in rows)

        rows = enrich_csv(rows)

        # Frames 1+ should now have actual_dur_ms ≈ 16.67ms
        for r in rows[1:]:
            dur = float(r["actual_dur_ms"])
            assert 10 < dur < 25, f"Expected ~16.67ms, got {dur}"

    def test_existing_duration_not_overwritten(self) -> None:
        rows = _make_rows(5)
        rows[2]["actual_dur_ms"] = "25.0"  # jank frame with known duration

        rows = enrich_csv(rows)

        assert float(rows[2]["actual_dur_ms"]) == 25.0


# ── Test: Jank Metrics Enrichment ────────────────────────────────

class TestJankEnrichment:
    def test_dropped_frame_fixed(self) -> None:
        rows = _make_rows(5)
        rows[2]["jank_type"] = str(JANK_DROPPED)
        rows[2]["on_time_finish"] = "0"

        rows = enrich_csv(rows)

        assert rows[2]["on_time_finish"] == "1"

    def test_gpu_jank_rate_computed(self) -> None:
        rows = _make_rows(20)
        # Set some frames to GPU deadline missed
        rows[5]["jank_type"] = str(JANK_SF_GPU_DEADLINE)
        rows[10]["jank_type"] = str(JANK_APP_DEADLINE)

        rows = enrich_csv(rows)

        # Frame 10 should have gpu_jank_rate > 0
        rate = float(rows[10]["gpu_jank_rate"])
        assert rate > 0, f"Expected positive jank rate, got {rate}"

    def test_no_gpu_jank_gives_zero_rate(self) -> None:
        rows = _make_rows(10)  # all jank_type=1 (SF scheduling, not GPU)

        rows = enrich_csv(rows)

        for r in rows:
            assert float(r["gpu_jank_rate"]) == 0.0


# ── Test: Jank Penalty Function ──────────────────────────────────

class TestJankPenalty:
    def test_none_jank(self) -> None:
        weights = {0x4: 1.0, 0x8: 1.0}
        assert compute_jank_penalty(0, weights) == 0.0

    def test_gpu_deadline_max_penalty(self) -> None:
        weights = {0x4: 1.0, 0x8: 1.0, 0x20: 0.1}
        assert compute_jank_penalty(0x4, weights) == 1.0

    def test_bitmask_combination_takes_max(self) -> None:
        weights = {0x2: 0.3, 0x4: 1.0, 0x40: 0.5}
        # jank_type = SF CPU (0.3) | SF GPU (1.0) → max = 1.0
        assert compute_jank_penalty(0x2 | 0x4, weights) == 1.0

    def test_non_controllable_jank_no_penalty(self) -> None:
        weights = {0x1: 0.0, 0x10: 0.0, 0x200: 0.0}
        assert compute_jank_penalty(0x1, weights) == 0.0
        assert compute_jank_penalty(0x200, weights) == 0.0

    def test_reward_calc_jank_integration(self) -> None:
        calc = RewardCalculator()
        # Normal frame
        row_normal = {"actual_dur_ms": "16.0", "gpu_freq_hz": "300000000",
                      "gpu_power_mw": "500", "jank_type": "0"}
        r_normal = calc.compute_from_row(row_normal)

        # Same metrics but GPU deadline missed
        row_jank = {"actual_dur_ms": "16.0", "gpu_freq_hz": "300000000",
                    "gpu_power_mw": "500", "jank_type": str(JANK_SF_GPU_DEADLINE)}
        r_jank = calc.compute_from_row(row_jank)

        assert r_jank < r_normal, "GPU jank should reduce reward"


# ── Test: Full Enrichment Pipeline ───────────────────────────────

class TestFullEnrichment:
    def test_enrich_empty_rows(self) -> None:
        assert enrich_csv([]) == []

    def test_enrich_single_row(self) -> None:
        rows = _make_rows(1)
        result = enrich_csv(rows)
        assert len(result) == 1

    def test_state_space_compatibility(self) -> None:
        """Verify enriched rows have gpu_jank_rate for state_space.extract()."""
        from dvfs_rl.utils.state_space import StateSpace
        rows = _make_rows(10)
        rows = enrich_csv(rows)

        ss = StateSpace()
        obs = ss.extract(rows[5])
        assert obs.shape == (19,)  # 18 original + gpu_jank_rate
        assert np.isfinite(obs).all()
