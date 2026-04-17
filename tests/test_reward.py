"""Tests for reward calculator."""

import pytest

from dvfs_rl.data.reward import RewardCalculator


class TestRewardCalculator:
    def test_default_config_loads(self):
        rc = RewardCalculator()
        assert rc.target_fps == 59

    def test_perfect_fps_positive_reward(self):
        rc = RewardCalculator()
        # 60 FPS, low GPU freq, moderate power
        reward = rc.compute(fps=60, gpu_freq_mhz=345, power_mw=2500)
        assert reward > 0

    def test_low_fps_negative_reward(self):
        rc = RewardCalculator()
        # 50 FPS → severe penalty
        reward = rc.compute(fps=50, gpu_freq_mhz=345, power_mw=2500)
        assert reward < 0

    def test_higher_freq_lower_reward(self):
        rc = RewardCalculator()
        r_low = rc.compute(fps=60, gpu_freq_mhz=345, power_mw=2500)
        r_high = rc.compute(fps=60, gpu_freq_mhz=710, power_mw=2500)
        assert r_low > r_high, "Lower freq should yield higher reward at same FPS"

    def test_compute_from_row(self):
        rc = RewardCalculator()
        row = {"actual_dur_ms": "16.67", "gpu_freq_hz": "525000000", "gpu_power_mw": "3000"}
        reward = rc.compute_from_row(row)
        assert isinstance(reward, float)
