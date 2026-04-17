"""Replay simulator: replay real collected traces with optional action perturbation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from dvfs_rl.data.parser import load_csv
from dvfs_rl.data.reward import RewardCalculator
from dvfs_rl.utils.action_space import ActionSpace
from dvfs_rl.utils.state_space import StateSpace


def _safe_float(val: object) -> float:
    try:
        return float(val) if val not in (None, "") else 0.0
    except (ValueError, TypeError):
        return 0.0


class ReplaySimulator:
    """Replays real trace data as a simulated environment.

    Each episode walks through frames of a real collected CSV. Optionally
    perturbs the action to simulate counterfactual outcomes.
    """

    def __init__(
        self,
        csv_files: List[Path],
        action_space: ActionSpace,
        state_space: Optional[StateSpace] = None,
        reward_calc: Optional[RewardCalculator] = None,
        seed: Optional[int] = None,
    ):
        self.action_space = action_space
        self.state_space = state_space or StateSpace()
        self.reward_calc = reward_calc or RewardCalculator()
        self.rng = np.random.RandomState(seed)

        # Load all episodes
        self._episodes: List[List[Dict[str, str]]] = []
        for csv_path in csv_files:
            rows = load_csv(csv_path)
            if rows:
                self._episodes.append(rows)

        if not self._episodes:
            raise FileNotFoundError("No valid CSV episodes found")

        self._current_episode: Optional[List[Dict[str, str]]] = None
        self._frame_idx: int = 0

    @property
    def n_episodes(self) -> int:
        return len(self._episodes)

    def reset(self, episode_idx: Optional[int] = None) -> np.ndarray:
        """Reset to the start of an episode.

        Args:
            episode_idx: Specific episode to replay. If None, picks randomly.
        """
        if episode_idx is None:
            episode_idx = self.rng.randint(0, len(self._episodes))
        self._current_episode = self._episodes[episode_idx % len(self._episodes)]
        self._frame_idx = 0
        return self.state_space.extract(self._current_episode[0])

    def step(self, action_id: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Advance one frame.

        The action_id is recorded but does NOT change the replayed trace
        (the trace was collected under its original action). Override this
        in a subclass for counterfactual simulation.
        """
        if self._current_episode is None:
            raise RuntimeError("Call reset() before step()")

        self._frame_idx += 1
        done = self._frame_idx >= len(self._current_episode)
        idx = min(self._frame_idx, len(self._current_episode) - 1)

        row = self._current_episode[idx]
        obs = self.state_space.extract(row)
        reward = self.reward_calc.compute_from_row(row)

        info = {
            "frame_idx": self._frame_idx,
            "action_id": action_id,
            "original_action_id": int(_safe_float(row.get("action_id", -1))),
            "replayed": True,
        }

        return obs, reward, done, info
