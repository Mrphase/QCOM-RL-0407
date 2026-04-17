"""Phase 1 dummy simulator: statistical model for offline development without phone.

Bootstraps from real collected data to generate realistic frame-level metrics.
Given a DCVS action, produces next-state observations drawn from per-action
statistics with temporal smoothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from dvfs_rl.data.parser import load_csv
from dvfs_rl.data.reward import RewardCalculator
from dvfs_rl.utils.action_space import ActionSpace, DCVSAction
from dvfs_rl.utils.state_space import (
    GPU_FREQ_STEPS_HZ,
    STATE_COLUMNS,
    StateSpace,
)

# ── Per-action statistics ────────────────────────────────────────


def _safe_float(val: object) -> float:
    try:
        return float(val) if val not in (None, "") else 0.0
    except (ValueError, TypeError):
        return 0.0


class ActionStats:
    """Per-feature mean/std/min/max computed from real data for one action_id."""

    def __init__(self, action_id: int, observations: np.ndarray):
        self.action_id = action_id
        self.n_samples = len(observations)
        self.mean = observations.mean(axis=0)
        self.std = observations.std(axis=0)
        self.min = observations.min(axis=0)
        self.max = observations.max(axis=0)
        # Frame-to-frame deltas for temporal coherence
        if len(observations) > 1:
            deltas = np.diff(observations, axis=0)
            self.delta_mean = deltas.mean(axis=0)
            self.delta_std = deltas.std(axis=0)
        else:
            self.delta_mean = np.zeros_like(self.mean)
            self.delta_std = np.ones_like(self.mean) * 0.01


def compute_action_stats(
    csv_files: List[Path],
    action_space: ActionSpace,
    state_space: StateSpace,
) -> Dict[int, ActionStats]:
    """Compute per-action statistics from real CSV data."""
    per_action: Dict[int, List[np.ndarray]] = {}

    for csv_path in csv_files:
        rows = load_csv(csv_path)
        for row in rows:
            aid = int(_safe_float(row.get("action_id", -1)))
            if aid < 0:
                continue
            obs = state_space.extract(row)
            per_action.setdefault(aid, []).append(obs)

    stats: Dict[int, ActionStats] = {}
    for aid, obs_list in per_action.items():
        if obs_list:
            stats[aid] = ActionStats(aid, np.array(obs_list, dtype=np.float32))
    return stats


# ── Global fallback stats (when action not seen in data) ─────────


class GlobalStats:
    """Fallback statistics aggregated across all actions."""

    def __init__(self, all_observations: np.ndarray):
        self.mean = all_observations.mean(axis=0)
        self.std = all_observations.std(axis=0)
        self.min = all_observations.min(axis=0)
        self.max = all_observations.max(axis=0)
        if len(all_observations) > 1:
            deltas = np.diff(all_observations, axis=0)
            self.delta_mean = deltas.mean(axis=0)
            self.delta_std = deltas.std(axis=0)
        else:
            self.delta_mean = np.zeros_like(self.mean)
            self.delta_std = np.ones_like(self.mean) * 0.01


# ── Dummy Simulator ──────────────────────────────────────────────


class DummySimulator:
    """Statistical simulator for DVFS environment.

    Phase 1: Uses per-action Gaussian distribution bootstrapped from real data
    with exponential moving average for temporal coherence.

    Produces frame-level data with the same schema as real collected CSVs.
    """

    def __init__(
        self,
        action_space: ActionSpace,
        state_space: Optional[StateSpace] = None,
        reward_calc: Optional[RewardCalculator] = None,
        target_fps: float = 30.0,
        episode_duration_s: float = 120.0,
        ema_alpha: float = 0.15,
        seed: Optional[int] = None,
    ):
        self.action_space = action_space
        self.state_space = state_space or StateSpace()
        self.reward_calc = reward_calc or RewardCalculator()
        self.target_fps = target_fps
        self.frame_interval_ms = 1000.0 / target_fps
        self.episode_frames = int(episode_duration_s * target_fps)
        self.ema_alpha = ema_alpha
        self.rng = np.random.RandomState(seed)

        self._action_stats: Dict[int, ActionStats] = {}
        self._global_stats: Optional[GlobalStats] = None
        self._current_state: Optional[np.ndarray] = None
        self._frame_idx: int = 0

    # ── Bootstrap from real data ─────────────────────────────

    def bootstrap(self, csv_files: List[Path]) -> None:
        """Load real data and compute per-action statistics."""
        self._action_stats = compute_action_stats(
            csv_files, self.action_space, self.state_space
        )
        # Build global fallback
        all_obs = []
        for stats in self._action_stats.values():
            n = stats.n_samples
            # Reconstruct samples (mean-based approximation for memory efficiency)
            samples = self.rng.normal(stats.mean, stats.std + 1e-6, size=(min(n, 100), len(stats.mean)))
            all_obs.append(samples)
        if all_obs:
            self._global_stats = GlobalStats(np.concatenate(all_obs, axis=0).astype(np.float32))

    def bootstrap_from_manifest(self, manifest_path: Path) -> None:
        """Convenience: bootstrap from a collection manifest."""
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        csv_files = []
        for entry in data.get("results", []):
            if entry.get("status") == "ok" and entry.get("csv_file"):
                p = Path(entry["csv_file"])
                if p.exists():
                    csv_files.append(p)
        if not csv_files:
            raise FileNotFoundError("No valid CSV files found in manifest")
        self.bootstrap(csv_files)

    # ── Episode interface ────────────────────────────────────

    def reset(self) -> np.ndarray:
        """Reset to start of a new episode."""
        self._frame_idx = 0
        # Initialize state from global mean + small noise
        if self._global_stats is not None:
            self._current_state = self._global_stats.mean.copy()
            noise = self.rng.normal(0, self._global_stats.std * 0.1)
            self._current_state += noise
        else:
            # No real data loaded; generate plausible defaults
            self._current_state = self._generate_default_state()

        self._clip_state()
        return self._current_state.copy()

    def step(self, action_id: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute one frame step with given action.

        Returns: (observation, reward, done, info)
        """
        if self._current_state is None:
            raise RuntimeError("Call reset() before step()")

        stats = self._action_stats.get(action_id)
        if stats is not None:
            # Sample target from action-specific distribution
            target = self.rng.normal(stats.mean, stats.std * 0.5)
        elif self._global_stats is not None:
            # Fallback to global stats with action-based modulation
            action = self.action_space[action_id]
            target = self._modulate_global(action)
        else:
            # No data at all — modulate default state by action parameters
            action = self.action_space[action_id]
            target = self._modulate_default(action)

        # EMA smoothing for temporal coherence
        self._current_state = (
            (1 - self.ema_alpha) * self._current_state
            + self.ema_alpha * target
        )

        # Snap GPU frequency to nearest discrete step
        gpu_freq_idx = self.state_space.columns.index("gpu_freq_hz")
        self._current_state[gpu_freq_idx] = float(
            StateSpace.snap_gpu_freq_hz(self._current_state[gpu_freq_idx])
        )

        self._clip_state()
        self._frame_idx += 1
        done = self._frame_idx >= self.episode_frames

        # Compute reward
        obs = self._current_state.copy()
        reward = self._compute_reward(obs)

        info = {
            "frame_idx": self._frame_idx,
            "action_id": action_id,
            "simulated": True,
        }

        return obs, reward, done, info

    # ── CSV-compatible output ────────────────────────────────

    def generate_episode(self, action_sequence: List[int]) -> List[Dict[str, float]]:
        """Run a full episode and return CSV-compatible rows.

        Args:
            action_sequence: List of action_ids. If shorter than episode_frames,
                             last action is repeated.
        """
        rows = []
        obs = self.reset()
        base_ts = 0

        for i in range(self.episode_frames):
            action_idx = min(i, len(action_sequence) - 1)
            action_id = action_sequence[action_idx]
            obs, reward, done, info = self.step(action_id)

            action = self.action_space[action_id]
            row = self._obs_to_row(obs, action, reward, base_ts + i * self.frame_interval_ms * 1e6)
            rows.append(row)

            if done:
                break

        return rows

    def _obs_to_row(
        self,
        obs: np.ndarray,
        action: DCVSAction,
        reward: float,
        frame_ts_ns: float,
    ) -> Dict[str, float]:
        """Convert observation vector to CSV-compatible row dict."""
        row: Dict[str, float] = {}
        for i, col in enumerate(self.state_space.columns):
            row[col] = float(obs[i])

        # Add timing columns
        dur_ms = obs[self.state_space.columns.index("actual_dur_ms")]
        row["frame_ts_ns"] = frame_ts_ns
        row["expected_dur_ms"] = self.frame_interval_ms
        row["actual_dur_ms"] = dur_ms
        row["lateness_ms"] = dur_ms - self.frame_interval_ms

        # Add action columns
        row["first_step_down"] = action.first_step_down
        row["penalty_down"] = action.penalty_down
        row["penalty_up"] = action.penalty_up
        row["strict_frame"] = action.strict_frame
        row["action_id"] = action.action_id
        row["reward"] = reward

        # Normalized columns
        row["gpu_freq_norm"] = obs[self.state_space.columns.index("gpu_freq_hz")] / 710_000_000
        row["gpu_usage_norm"] = obs[self.state_space.columns.index("gpu_usage_pct")] / 100.0
        row["frame_dur_norm"] = dur_ms / 100.0
        row["lateness_norm"] = (row["lateness_ms"] + 50) / 100.0
        row["first_step_down_norm"] = action.first_step_down / 25.0
        row["penalty_down_norm"] = action.penalty_down / 100.0
        row["penalty_up_norm"] = action.penalty_up / 100.0

        # One-hot strict_frame
        row["strict_frame_onehot_neg1"] = 1.0 if action.strict_frame == -1 else 0.0
        row["strict_frame_onehot_0"] = 1.0 if action.strict_frame == 0 else 0.0
        row["strict_frame_onehot_1"] = 1.0 if action.strict_frame == 1 else 0.0

        return row

    # ── Internal helpers ─────────────────────────────────────

    def _compute_reward(self, obs: np.ndarray) -> float:
        dur_ms = obs[self.state_space.columns.index("actual_dur_ms")]
        fps = 1000.0 / dur_ms if dur_ms > 0 else 0.0
        gpu_freq_hz = obs[self.state_space.columns.index("gpu_freq_hz")]
        gpu_freq_mhz = gpu_freq_hz / 1_000_000.0
        power_mw = obs[self.state_space.columns.index("gpu_power_mw")]
        return self.reward_calc.compute(fps, gpu_freq_mhz, power_mw)

    def _modulate_global(self, action: DCVSAction) -> np.ndarray:
        """Modulate global stats based on action parameters."""
        assert self._global_stats is not None
        target = self._global_stats.mean.copy()
        noise = self.rng.normal(0, self._global_stats.std * 0.3)
        target += noise

        # Higher penalty_up → GPU tends to upscale more → higher freq, better FPS
        pu_factor = (action.penalty_up - 85) / 13.0  # 0..1
        gpu_idx = self.state_space.columns.index("gpu_freq_hz")
        target[gpu_idx] *= (1.0 + 0.2 * pu_factor)

        # Higher penalty_down → more aggressive downscale → lower freq, worse FPS
        pd_factor = (action.penalty_down - 85) / 13.0
        target[gpu_idx] *= (1.0 - 0.1 * pd_factor)

        # strict_frame=1 → more stable frame timing
        dur_idx = self.state_space.columns.index("actual_dur_ms")
        if action.strict_frame == 1:
            target[dur_idx] = self.frame_interval_ms * (1.0 + self.rng.normal(0, 0.02))
        else:
            target[dur_idx] = self.frame_interval_ms * (1.0 + self.rng.normal(0, 0.08))

        return target

    def _modulate_default(self, action: DCVSAction) -> np.ndarray:
        """Modulate current state by action params when no real data available."""
        target = self._current_state.copy()
        noise = self.rng.normal(0, 0.01, size=target.shape)
        target += noise

        gpu_idx = self.state_space.columns.index("gpu_freq_hz")
        dur_idx = self.state_space.columns.index("actual_dur_ms")

        # Action-dependent modulation
        pu_factor = (action.penalty_up - 85) / 13.0
        pd_factor = (action.penalty_down - 85) / 13.0
        fsd_factor = action.first_step_down / 25.0

        target[gpu_idx] *= (1.0 + 0.15 * pu_factor - 0.1 * pd_factor - 0.05 * fsd_factor)

        if action.strict_frame == 1:
            target[dur_idx] = self.frame_interval_ms * (1.0 + self.rng.normal(0, 0.02))
        else:
            target[dur_idx] = self.frame_interval_ms * (1.0 + self.rng.normal(0, 0.08))

        return target

    def _generate_default_state(self) -> np.ndarray:
        """Generate plausible default state when no real data is available."""
        defaults = {
            "gpu_freq_hz": 525_000_000,
            "gpu_usage_pct": 35.0,
            "l_cluster_freq_khz": 1_200_000,
            "m_cluster_freq_khz": 1_800_000,
            "actual_dur_ms": self.frame_interval_ms,
            "lateness_ms": 0.0,
            "gpu_power_mw": 2500.0,
            "cpu_power_mw": 1500.0,
            "fence_avg_latency_ms": 12.0,
            "gpu_headroom_ms": 5.0,
        }
        for i in range(8):
            defaults[f"cpu{i}_usage_pct"] = 20.0 + self.rng.normal(0, 5)

        state = np.zeros(self.state_space.dim, dtype=np.float32)
        for i, col in enumerate(self.state_space.columns):
            state[i] = defaults.get(col, 0.0)
        return state

    def _clip_state(self) -> None:
        """Clip state values to realistic ranges."""
        from dvfs_rl.utils.state_space import FEATURE_RANGES
        for i, col in enumerate(self.state_space.columns):
            if col in FEATURE_RANGES:
                lo, hi = FEATURE_RANGES[col]
                self._current_state[i] = np.clip(self._current_state[i], lo, hi)
