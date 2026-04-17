"""Tests for DeviceBackend with fully mocked ADB."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from dvfs_rl.data.reward import RewardCalculator
from dvfs_rl.env.device_backend import DeviceBackend, _DEFAULT_DCVS
from dvfs_rl.utils.action_space import ActionSpace
from dvfs_rl.utils.state_space import StateSpace


@pytest.fixture()
def mock_adb() -> MagicMock:
    adb = MagicMock()
    adb.get_gpu_freq_mhz.return_value = 500.0
    adb.get_gpu_busy_pct.return_value = 60.0
    adb.get_fps.return_value = 59.5
    adb.get_gpu_power_mw.return_value = 3000.0
    adb.write_dcvs_params.return_value = True
    return adb


@pytest.fixture()
def action_space() -> ActionSpace:
    return ActionSpace()


@pytest.fixture()
def state_space() -> StateSpace:
    return StateSpace()


@pytest.fixture()
def reward_calc() -> RewardCalculator:
    return RewardCalculator()


@pytest.fixture()
def backend(
    action_space: ActionSpace,
    state_space: StateSpace,
    reward_calc: RewardCalculator,
    mock_adb: MagicMock,
) -> DeviceBackend:
    return DeviceBackend(
        action_space=action_space,
        state_space=state_space,
        reward_calc=reward_calc,
        adb=mock_adb,
        sample_window_s=0.0,
        warmup_s=0.0,
    )


class TestDeviceBackendReset:
    def test_reset_returns_obs_vector(self, backend: DeviceBackend) -> None:
        obs = backend.reset()
        assert isinstance(obs, np.ndarray)
        assert obs.shape == (18,)

    def test_reset_reads_gpu_metrics(
        self, backend: DeviceBackend, mock_adb: MagicMock
    ) -> None:
        backend.reset()
        mock_adb.get_gpu_freq_mhz.assert_called()
        mock_adb.get_gpu_busy_pct.assert_called()
        mock_adb.get_fps.assert_called()
        mock_adb.get_gpu_power_mw.assert_called()

    def test_reset_populates_gpu_freq_hz(self, backend: DeviceBackend) -> None:
        obs = backend.reset()
        freq_idx = backend.state_space.columns.index("gpu_freq_hz")
        assert obs[freq_idx] == pytest.approx(500.0 * 1_000_000)

    def test_reset_populates_gpu_usage(self, backend: DeviceBackend) -> None:
        obs = backend.reset()
        usage_idx = backend.state_space.columns.index("gpu_usage_pct")
        assert obs[usage_idx] == pytest.approx(60.0)

    def test_reset_resets_step_count(self, backend: DeviceBackend) -> None:
        backend._step_count = 5
        backend.reset()
        assert backend._step_count == 0

    @patch("dvfs_rl.env.device_backend.time.sleep")
    def test_warmup_sleep_called(
        self,
        mock_sleep: MagicMock,
        action_space: ActionSpace,
        state_space: StateSpace,
        reward_calc: RewardCalculator,
        mock_adb: MagicMock,
    ) -> None:
        be = DeviceBackend(
            action_space=action_space,
            state_space=state_space,
            reward_calc=reward_calc,
            adb=mock_adb,
            sample_window_s=0.0,
            warmup_s=3.0,
        )
        be.reset()
        mock_sleep.assert_called_once_with(3.0)


class TestDeviceBackendStep:
    def test_step_returns_4tuple(self, backend: DeviceBackend) -> None:
        backend.reset()
        result = backend.step(0)
        assert len(result) == 4
        obs, reward, terminated, info = result
        assert isinstance(obs, np.ndarray)
        assert obs.shape == (18,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(info, dict)

    def test_step_writes_dcvs_params(
        self, backend: DeviceBackend, mock_adb: MagicMock
    ) -> None:
        backend.reset()
        action = backend.action_space[0]
        backend.step(0)
        mock_adb.write_dcvs_params.assert_called_once_with(
            first_step_down=action.first_step_down,
            penalty_down=action.penalty_down,
            penalty_up=action.penalty_up,
            strict_frame=action.strict_frame,
        )

    def test_step_increments_count(self, backend: DeviceBackend) -> None:
        backend.reset()
        backend.step(0)
        assert backend._step_count == 1
        backend.step(1)
        assert backend._step_count == 2

    def test_step_terminated_is_false(self, backend: DeviceBackend) -> None:
        backend.reset()
        _, _, terminated, _ = backend.step(0)
        assert terminated is False

    def test_step_info_contains_metrics(self, backend: DeviceBackend) -> None:
        backend.reset()
        _, _, _, info = backend.step(0)
        assert "fps" in info
        assert "gpu_freq_mhz" in info
        assert "gpu_busy_pct" in info
        assert "gpu_power_mw" in info
        assert "action_id" in info
        assert info["action_id"] == 0

    def test_step_reward_uses_reward_calc(
        self, backend: DeviceBackend, reward_calc: RewardCalculator
    ) -> None:
        backend.reset()
        _, reward, _, _ = backend.step(0)
        expected = reward_calc.compute(
            fps=59.5, gpu_freq_mhz=500.0, power_mw=3000.0
        )
        assert reward == pytest.approx(expected)

    @patch("dvfs_rl.env.device_backend.time.sleep")
    def test_step_sleeps_sample_window(
        self,
        mock_sleep: MagicMock,
        action_space: ActionSpace,
        state_space: StateSpace,
        reward_calc: RewardCalculator,
        mock_adb: MagicMock,
    ) -> None:
        be = DeviceBackend(
            action_space=action_space,
            state_space=state_space,
            reward_calc=reward_calc,
            adb=mock_adb,
            sample_window_s=2.0,
            warmup_s=0.0,
        )
        be.reset()
        be.step(0)
        mock_sleep.assert_called_once_with(2.0)

    def test_step_handles_write_failure(
        self, backend: DeviceBackend, mock_adb: MagicMock
    ) -> None:
        mock_adb.write_dcvs_params.return_value = False
        backend.reset()
        obs, reward, terminated, info = backend.step(0)
        assert info["dcvs_write_ok"] is False
        assert obs.shape == (18,)


class TestDeviceBackendClose:
    def test_close_resets_to_defaults(
        self, backend: DeviceBackend, mock_adb: MagicMock
    ) -> None:
        backend.close()
        mock_adb.write_dcvs_params.assert_called_once_with(**_DEFAULT_DCVS)


class TestDeviceBackendMetrics:
    def test_zero_fps_handled(
        self, backend: DeviceBackend, mock_adb: MagicMock
    ) -> None:
        mock_adb.get_fps.return_value = 0.0
        obs = backend.reset()
        dur_idx = backend.state_space.columns.index("actual_dur_ms")
        assert obs[dur_idx] == pytest.approx(0.0)

    def test_actual_dur_ms_computed(self, backend: DeviceBackend) -> None:
        obs = backend.reset()
        dur_idx = backend.state_space.columns.index("actual_dur_ms")
        expected_dur = 1000.0 / 59.5
        assert obs[dur_idx] == pytest.approx(expected_dur, rel=1e-3)

    def test_lateness_ms_computed(self, backend: DeviceBackend) -> None:
        obs = backend.reset()
        late_idx = backend.state_space.columns.index("lateness_ms")
        expected = (1000.0 / 59.5) - (1000.0 / 60.0)
        assert obs[late_idx] == pytest.approx(expected, rel=1e-3)

    def test_gpu_headroom_ms_computed(self, backend: DeviceBackend) -> None:
        obs = backend.reset()
        hr_idx = backend.state_space.columns.index("gpu_headroom_ms")
        expected = (1000.0 / 60.0) - (1000.0 / 59.5)
        assert obs[hr_idx] == pytest.approx(expected, rel=1e-3)
