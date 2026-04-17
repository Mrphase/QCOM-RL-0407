"""Integration tests against a real Android device.

Run with:  pytest tests/test_integration_device.py -v
Skip without device: tests auto-skip if no device is reachable.

Requires:
  - ADB accessible (set ADB_BINARY env var if not on PATH, e.g. adb.exe path)
  - A Qualcomm device with kgsl-3d0 sysfs nodes
  - ADB root access
"""

from __future__ import annotations

import os
import subprocess
from typing import Optional

import numpy as np
import pytest

from dvfs_rl.utils.adb import ADB
from dvfs_rl.data.reward import RewardCalculator
from dvfs_rl.env.dvfs_env import DVFSEnv
from dvfs_rl.agents.bandit_agent import LinUCBAgent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _detect_device() -> Optional[str]:
    """Return the serial of the first connected device, or None."""
    binary = os.environ.get("ADB_BINARY", "adb")
    try:
        result = subprocess.run(
            [binary, "devices"],
            capture_output=True, text=True, timeout=5,
        )
        for line in result.stdout.strip().splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "device":
                return parts[0]
    except Exception:
        pass
    return None


_DEVICE_SERIAL = _detect_device()
_ADB_BINARY = os.environ.get("ADB_BINARY", "adb")

device = pytest.mark.skipif(
    _DEVICE_SERIAL is None,
    reason="No ADB device connected (set ADB_BINARY env var if needed)",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def adb() -> ADB:
    assert _DEVICE_SERIAL is not None
    return ADB(serial=_DEVICE_SERIAL, binary=_ADB_BINARY)


@pytest.fixture()
def device_env() -> DVFSEnv:
    assert _DEVICE_SERIAL is not None
    env = DVFSEnv(
        backend="device",
        serial=_DEVICE_SERIAL,
        adb_binary=_ADB_BINARY,
        sample_window_s=0.5,
        warmup_s=0.0,
    )
    yield env
    env.close()


# ---------------------------------------------------------------------------
# Tests: ADB metric reads
# ---------------------------------------------------------------------------

@device
class TestADBMetricReads:
    """Verify that each ADB metric read returns a sensible value."""

    def test_gpu_freq_returns_positive(self, adb: ADB) -> None:
        freq = adb.get_gpu_freq_mhz()
        assert isinstance(freq, float)
        assert freq >= 0.0, f"GPU freq should be non-negative, got {freq}"

    def test_gpu_busy_returns_percentage(self, adb: ADB) -> None:
        busy = adb.get_gpu_busy_pct()
        assert isinstance(busy, float)
        assert 0.0 <= busy <= 100.0, f"GPU busy should be 0-100%, got {busy}"

    def test_fps_returns_non_negative(self, adb: ADB) -> None:
        fps = adb.get_fps()
        assert isinstance(fps, float)
        assert fps >= 0.0, f"FPS should be non-negative, got {fps}"

    def test_gpu_power_returns_non_negative(self, adb: ADB) -> None:
        power = adb.get_gpu_power_mw()
        assert isinstance(power, float)
        assert power >= 0.0, f"Power should be non-negative, got {power}"


# ---------------------------------------------------------------------------
# Tests: DCVS parameter write / readback
# ---------------------------------------------------------------------------

@device
class TestDCVSWriteReadback:
    """Verify DCVS sysfs parameter write and readback consistency."""

    def test_write_first_step_down(self, adb: ADB) -> None:
        original = adb.read_dcvs_param("first_step_down")
        try:
            ok = adb.write_dcvs_param("first_step_down", 10)
            assert ok, "write_dcvs_param should return True on success"
            readback = adb.read_dcvs_param("first_step_down")
            assert readback == "10", f"Expected '10', got {readback!r}"
        finally:
            # Restore original value
            if original is not None:
                adb.shell(
                    f"echo {original} > {adb.DCVS_BASE}/first_step_down"
                )

    def test_write_penalty_down(self, adb: ADB) -> None:
        original = adb.read_dcvs_param("penalty_down")
        try:
            ok = adb.write_dcvs_param("penalty_down", 90)
            assert ok
            assert adb.read_dcvs_param("penalty_down") == "90"
        finally:
            if original is not None:
                adb.shell(
                    f"echo {original} > {adb.DCVS_BASE}/penalty_down"
                )

    def test_write_dcvs_params_batch(self, adb: ADB) -> None:
        """Write all four params at once and verify readback."""
        originals = {
            name: adb.read_dcvs_param(name)
            for name in ("first_step_down", "penalty_down", "penalty_up", "strict_frame")
        }
        try:
            ok = adb.write_dcvs_params(
                first_step_down=5,
                penalty_down=90,
                penalty_up=95,
                strict_frame=0,
            )
            assert ok, "Batch DCVS write should succeed"
            assert adb.read_dcvs_param("first_step_down") == "5"
            assert adb.read_dcvs_param("penalty_down") == "90"
            assert adb.read_dcvs_param("penalty_up") == "95"
            assert adb.read_dcvs_param("strict_frame") == "0"
        finally:
            for name, val in originals.items():
                if val is not None:
                    adb.shell(f"echo {val} > {adb.DCVS_BASE}/{name}")


# ---------------------------------------------------------------------------
# Tests: Reward calculation on real metrics
# ---------------------------------------------------------------------------

@device
class TestRewardOnRealMetrics:
    """Verify reward computation produces finite values from real device data."""

    def test_reward_from_live_metrics(self, adb: ADB) -> None:
        freq = adb.get_gpu_freq_mhz()
        fps = adb.get_fps()
        power = adb.get_gpu_power_mw()

        calc = RewardCalculator()
        reward = calc.compute(fps=fps, gpu_freq_mhz=freq, power_mw=power)

        assert np.isfinite(reward), f"Reward should be finite, got {reward}"

    def test_reward_varies_with_freq(self) -> None:
        """Sanity: lower GPU freq → higher freq reward component."""
        calc = RewardCalculator()
        r_low = calc.compute(fps=60.0, gpu_freq_mhz=300.0, power_mw=2000.0)
        r_high = calc.compute(fps=60.0, gpu_freq_mhz=700.0, power_mw=2000.0)
        assert r_low > r_high, "Lower freq should yield higher reward"


# ---------------------------------------------------------------------------
# Tests: Full device backend step cycle
# ---------------------------------------------------------------------------

@device
class TestDeviceBackendStepCycle:
    """End-to-end: reset → step → verify observation and reward."""

    def test_reset_returns_valid_obs(self, device_env: DVFSEnv) -> None:
        obs, info = device_env.reset()
        assert obs.shape == (18,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs)), "Observation must be finite"

    def test_step_writes_and_reads(self, device_env: DVFSEnv) -> None:
        device_env.reset()
        obs, reward, terminated, truncated, info = device_env.step(0)
        assert obs.shape == (18,)
        assert np.isfinite(reward)
        assert isinstance(info, dict)
        assert "fps" in info
        assert "gpu_freq_mhz" in info
        assert "dcvs_write_ok" in info

    def test_multi_step_cycle(self, device_env: DVFSEnv) -> None:
        """Run 3 steps and verify all produce valid data."""
        device_env.reset()
        for action_id in [0, 50, 100]:
            obs, reward, terminated, truncated, info = device_env.step(action_id)
            assert obs.shape == (18,)
            assert np.isfinite(reward)
            assert info["dcvs_write_ok"] is True

    def test_linucb_agent_step(self, device_env: DVFSEnv) -> None:
        """Verify LinUCB agent can select actions from real observations."""
        obs, _ = device_env.reset()
        agent = LinUCBAgent(
            n_actions=device_env.n_actions, obs_dim=device_env.obs_dim,
        )

        action = agent.select_action(obs)
        assert 0 <= action < device_env.n_actions

        obs2, reward, terminated, truncated, info = device_env.step(action)
        agent.update_online(obs, action, reward, obs2, terminated)

        # After update, the agent's A matrix for the chosen arm should differ
        # from identity (it was updated with outer product)
        assert not np.allclose(agent.A[action], np.eye(device_env.obs_dim))
