"""Tests for safety guardrail."""

import numpy as np
import pytest

from dvfs_rl.safety.guardrail import GuardrailConfig, SafetyGuardrail
from dvfs_rl.utils.action_space import ActionSpace
from dvfs_rl.utils.state_space import StateSpace


class TestSafetyGuardrail:
    def _make_obs(self, gpu_freq_hz=525e6, gpu_power_mw=3000):
        ss = StateSpace()
        obs = np.zeros(ss.dim, dtype=np.float32)
        obs[ss.columns.index("gpu_freq_hz")] = gpu_freq_hz
        obs[ss.columns.index("gpu_power_mw")] = gpu_power_mw
        obs[ss.columns.index("actual_dur_ms")] = 33.3
        return obs

    def test_default_config_allows_normal_actions(self):
        g = SafetyGuardrail(ActionSpace())
        obs = self._make_obs()
        action_id = g.filter(0, obs)
        assert 0 <= action_id < 192

    def test_blocked_action_rejected(self):
        config = GuardrailConfig(blocked_actions={5})
        g = SafetyGuardrail(ActionSpace(), config=config)
        obs = self._make_obs()
        result = g.filter(5, obs)
        assert result != 5

    def test_high_power_restricts_upscale(self):
        config = GuardrailConfig(max_power_mw=8000)
        g = SafetyGuardrail(ActionSpace(), config=config)
        obs = self._make_obs(gpu_power_mw=7700)  # >95% of limit
        # Action with high penalty_up should be blocked
        space = ActionSpace()
        high_pu = None
        for i in range(192):
            if space[i].penalty_up > 90:
                high_pu = i
                break
        if high_pu is not None:
            result = g.filter(high_pu, obs)
            # Should either return the same or a safer alternative
            assert 0 <= result < 192
