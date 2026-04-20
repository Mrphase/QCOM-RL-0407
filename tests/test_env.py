"""Tests for DVFSEnv gymnasium wrapper."""

import numpy as np
import pytest

from dvfs_rl.env.dvfs_env import DVFSEnv
from dvfs_rl.utils.state_space import STATE_COLUMNS

OBS_DIM = len(STATE_COLUMNS)


class TestDVFSEnv:
    def test_dummy_backend_init(self):
        env = DVFSEnv(backend="dummy", seed=42)
        assert env.n_actions == 192
        assert env.obs_dim == OBS_DIM

    def test_reset_returns_tuple(self):
        env = DVFSEnv(backend="dummy", seed=42)
        obs, info = env.reset()
        assert obs.shape == (OBS_DIM,)
        assert isinstance(info, dict)

    def test_step_returns_5tuple(self):
        env = DVFSEnv(backend="dummy", seed=42)
        env.reset()
        obs, reward, terminated, truncated, info = env.step(0)
        assert obs.shape == (OBS_DIM,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)

    def test_action_space_valid(self):
        env = DVFSEnv(backend="dummy", seed=42)
        assert env.action_space.n == 192

    def test_observation_space_shape(self):
        env = DVFSEnv(backend="dummy", seed=42)
        assert env.observation_space.shape == (OBS_DIM,)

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


class TestDVFSEnvDeviceBackend:
    """Integration tests for DVFSEnv with backend='device'."""

    @pytest.fixture(autouse=True)
    def _patch_adb(self, monkeypatch):
        from unittest.mock import MagicMock
        self.mock_adb = MagicMock()
        self.mock_adb.get_gpu_freq_mhz.return_value = 500.0
        self.mock_adb.get_gpu_busy_pct.return_value = 60.0
        self.mock_adb.get_fps.return_value = 59.5
        self.mock_adb.get_gpu_power_mw.return_value = 3000.0
        self.mock_adb.write_dcvs_params.return_value = True

    def _make_env(self, **kwargs):
        return DVFSEnv(
            backend="device",
            adb=self.mock_adb,
            sample_window_s=0.0,
            warmup_s=0.0,
            **kwargs,
        )

    def test_device_backend_init(self):
        env = self._make_env()
        assert env._backend_name == "device"
        assert env.n_actions == 192
        assert env.obs_dim == OBS_DIM

    def test_device_backend_reset(self):
        env = self._make_env()
        obs, info = env.reset()
        assert obs.shape == (OBS_DIM,)
        assert isinstance(info, dict)
        self.mock_adb.get_gpu_freq_mhz.assert_called()

    def test_device_backend_step(self):
        env = self._make_env()
        env.reset()
        obs, reward, terminated, truncated, info = env.step(0)
        assert obs.shape == (OBS_DIM,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert truncated is False
        assert "fps" in info
        self.mock_adb.write_dcvs_params.assert_called_once()

    def test_serial_kwarg_creates_adb(self):
        from unittest.mock import patch, MagicMock
        mock_adb_cls = MagicMock()
        mock_adb_inst = MagicMock()
        mock_adb_inst.get_gpu_freq_mhz.return_value = 500.0
        mock_adb_inst.get_gpu_busy_pct.return_value = 60.0
        mock_adb_inst.get_fps.return_value = 59.5
        mock_adb_inst.get_gpu_power_mw.return_value = 3000.0
        mock_adb_inst.write_dcvs_params.return_value = True
        mock_adb_cls.return_value = mock_adb_inst
        with patch("dvfs_rl.utils.adb.ADB", mock_adb_cls):
            env = DVFSEnv(
                backend="device",
                serial="ABCD1234",
                sample_window_s=0.0,
                warmup_s=0.0,
            )
        mock_adb_cls.assert_called_once_with(serial="ABCD1234", binary="adb")

    def test_device_serial_kwarg_fallback(self):
        from unittest.mock import patch, MagicMock
        mock_adb_cls = MagicMock()
        mock_adb_inst = MagicMock()
        mock_adb_inst.get_gpu_freq_mhz.return_value = 500.0
        mock_adb_inst.get_gpu_busy_pct.return_value = 60.0
        mock_adb_inst.get_fps.return_value = 59.5
        mock_adb_inst.get_gpu_power_mw.return_value = 3000.0
        mock_adb_inst.write_dcvs_params.return_value = True
        mock_adb_cls.return_value = mock_adb_inst
        with patch("dvfs_rl.utils.adb.ADB", mock_adb_cls):
            env = DVFSEnv(
                backend="device",
                device_serial="XYZ9876",
                sample_window_s=0.0,
                warmup_s=0.0,
            )
        mock_adb_cls.assert_called_once_with(serial="XYZ9876", binary="adb")

    def test_adb_kwarg_takes_precedence(self):
        env = self._make_env()
        assert env._backend.adb is self.mock_adb

    def test_device_obs_dtype_float32(self):
        env = self._make_env()
        obs, _ = env.reset()
        assert obs.dtype == np.float32
