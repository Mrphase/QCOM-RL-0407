"""Tests for DummySimulator."""

import numpy as np
import pytest

from dvfs_rl.simulator.dummy_sim import DummySimulator
from dvfs_rl.utils.action_space import ActionSpace
from dvfs_rl.utils.state_space import StateSpace


class TestDummySimulator:
    def _make_sim(self, seed=42):
        return DummySimulator(
            action_space=ActionSpace(),
            state_space=StateSpace(),
            target_fps=30.0,
            episode_duration_s=2.0,  # short for testing
            seed=seed,
        )

    def test_reset_returns_valid_obs(self):
        sim = self._make_sim()
        obs = sim.reset()
        assert obs.shape == (18,)
        assert obs.dtype == np.float32

    def test_step_returns_tuple(self):
        sim = self._make_sim()
        sim.reset()
        obs, reward, done, info = sim.step(0)
        assert obs.shape == (18,)
        assert np.isfinite(reward)
        assert isinstance(done, bool)
        assert isinstance(info, dict)

    def test_episode_terminates(self):
        sim = self._make_sim()
        sim.reset()
        done = False
        steps = 0
        while not done:
            _, _, done, _ = sim.step(0)
            steps += 1
        assert steps == 60  # 2s × 30fps

    def test_generate_episode_csv_rows(self):
        sim = self._make_sim()
        actions = [0] * 60
        rows = sim.generate_episode(actions)
        assert len(rows) == 60
        assert "gpu_freq_hz" in rows[0]
        assert "action_id" in rows[0]
        assert "reward" in rows[0]

    def test_different_actions_produce_different_states(self):
        sim1 = self._make_sim(seed=42)
        sim2 = self._make_sim(seed=42)
        sim1.reset()
        sim2.reset()
        # Run 30 steps with very different actions to allow divergence
        for _ in range(30):
            obs1, _, _, _ = sim1.step(0)
            obs2, _, _, _ = sim2.step(191)
        # Without bootstrap data, modulate_global creates different targets
        # At minimum, accumulated EMA differences should be non-trivial
        diff = np.abs(obs1 - obs2).sum()
        assert diff > 0.01, f"States too similar: diff={diff}"
