"""Tests for DVFSEnv gymnasium wrapper."""

import numpy as np
import pytest

from dvfs_rl.env.dvfs_env import DVFSEnv


class TestDVFSEnv:
    def test_dummy_backend_init(self):
        env = DVFSEnv(backend="dummy", seed=42)
        assert env.n_actions == 192
        assert env.obs_dim == 18

    def test_reset_returns_tuple(self):
        env = DVFSEnv(backend="dummy", seed=42)
        obs, info = env.reset()
        assert obs.shape == (18,)
        assert isinstance(info, dict)

    def test_step_returns_5tuple(self):
        env = DVFSEnv(backend="dummy", seed=42)
        env.reset()
        obs, reward, terminated, truncated, info = env.step(0)
        assert obs.shape == (18,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)

    def test_action_space_valid(self):
        env = DVFSEnv(backend="dummy", seed=42)
        assert env.action_space.n == 192

    def test_observation_space_shape(self):
        env = DVFSEnv(backend="dummy", seed=42)
        assert env.observation_space.shape == (18,)

    def test_episode_completes(self):
        env = DVFSEnv(backend="dummy", episode_duration_s=1.0, seed=42)
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done:
            obs, r, terminated, truncated, info = env.step(0)
            done = terminated or truncated
            steps += 1
        assert steps == 30  # 1s × 30fps
