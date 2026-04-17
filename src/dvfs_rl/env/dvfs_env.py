"""DVFSEnv: gymnasium-compatible RL environment for DVFS tuning.

Supports multiple backends:
  - "dummy"     : Statistical simulator (no device needed)
  - "replay"    : Replay real collected traces
  - "diffusion" : Phase 2 diffusion-model simulator
  - "device"    : Live interaction with Android device via ADB
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from dvfs_rl.utils.action_space import ActionSpace
from dvfs_rl.utils.state_space import FEATURE_RANGES, STATE_COLUMNS, StateSpace


class DVFSEnv(gym.Env):
    """Gymnasium environment wrapping DVFS simulators or live device."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        backend: str = "dummy",
        action_space_config: Optional[Path] = None,
        reward_config: Optional[Path] = None,
        csv_files: Optional[List[Path]] = None,
        manifest_path: Optional[Path] = None,
        target_fps: float = 30.0,
        episode_duration_s: float = 120.0,
        seed: Optional[int] = None,
        **kwargs: Any,
    ):
        super().__init__()

        # Action / state spaces
        self.dvfs_action_space = ActionSpace(config_path=action_space_config)
        self.state_space = StateSpace()
        self.n_actions = len(self.dvfs_action_space)
        self.obs_dim = self.state_space.dim

        # Gymnasium spaces
        self.action_space = spaces.Discrete(self.n_actions)

        # Build observation bounds
        low = np.zeros(self.obs_dim, dtype=np.float32)
        high = np.ones(self.obs_dim, dtype=np.float32) * 1e9
        for i, col in enumerate(STATE_COLUMNS):
            if col in FEATURE_RANGES:
                lo, hi = FEATURE_RANGES[col]
                low[i] = lo
                high[i] = hi
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Reward calculator (lazy import)
        from dvfs_rl.data.reward import RewardCalculator
        self._reward_calc = RewardCalculator(reward_config)

        # Initialise backend
        self._backend_name = backend
        self._backend = self._create_backend(
            backend, csv_files, manifest_path, target_fps, episode_duration_s, seed, **kwargs
        )

    def _create_backend(
        self,
        backend: str,
        csv_files: Optional[List[Path]],
        manifest_path: Optional[Path],
        target_fps: float,
        episode_duration_s: float,
        seed: Optional[int],
        **kwargs: Any,
    ) -> Any:
        if backend == "dummy":
            from dvfs_rl.simulator.dummy_sim import DummySimulator
            sim = DummySimulator(
                action_space=self.dvfs_action_space,
                state_space=self.state_space,
                reward_calc=self._reward_calc,
                target_fps=target_fps,
                episode_duration_s=episode_duration_s,
                seed=seed,
            )
            if manifest_path:
                sim.bootstrap_from_manifest(manifest_path)
            elif csv_files:
                sim.bootstrap(csv_files)
            return sim

        elif backend == "replay":
            from dvfs_rl.simulator.replay_sim import ReplaySimulator
            if csv_files is None:
                raise ValueError("replay backend requires csv_files")
            return ReplaySimulator(
                csv_files=csv_files,
                action_space=self.dvfs_action_space,
                state_space=self.state_space,
                reward_calc=self._reward_calc,
                seed=seed,
            )

        elif backend == "diffusion":
            from dvfs_rl.simulator.diffusion_sim import DiffusionSimulator
            return DiffusionSimulator(
                action_space=self.dvfs_action_space,
                state_space=self.state_space,
                seed=seed,
            )

        elif backend == "device":
            from dvfs_rl.env.device_backend import DeviceBackend
            from dvfs_rl.utils.adb import ADB

            serial = kwargs.get("serial") or kwargs.get("device_serial", "")
            adb_binary = kwargs.get("adb_binary", "adb")
            adb = kwargs.get("adb") or ADB(serial=serial, binary=adb_binary)
            return DeviceBackend(
                action_space=self.dvfs_action_space,
                state_space=self.state_space,
                reward_calc=self._reward_calc,
                adb=adb,
                sample_window_s=kwargs.get("sample_window_s", 2.0),
                warmup_s=kwargs.get("warmup_s", 3.0),
            )

        else:
            raise ValueError(f"Unknown backend: {backend!r}")

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        obs = self._backend.reset()
        return obs.astype(np.float32), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        obs, reward, terminated, info = self._backend.step(int(action))
        truncated = False
        return obs.astype(np.float32), float(reward), bool(terminated), truncated, info

    def render(self) -> None:
        pass

    def close(self) -> None:
        pass
