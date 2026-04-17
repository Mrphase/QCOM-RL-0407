"""LinUCB contextual bandit agent for Phase 1 safe deployment.

This is the first deployable agent in the 3-phase roadmap:
  P1: Safe Contextual Bandit → collect diverse exploration data
  P2: Offline CQL/BCQ training on expanded dataset
  P3: Hybrid controller (offline top-k + safety + online bandit)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from dvfs_rl.agents.base import BaseAgent


class LinUCBAgent(BaseAgent):
    """LinUCB contextual bandit for DVFS exploration.

    Uses a disjoint linear model per action arm with UCB exploration bonus.
    """

    def __init__(
        self,
        n_actions: int,
        obs_dim: int,
        alpha: float = 1.0,
        **kwargs: Any,
    ):
        super().__init__(n_actions=n_actions, obs_dim=obs_dim)
        self.alpha = alpha
        d = obs_dim
        # Per-arm parameters: A_a = d×d, b_a = d×1
        self.A = np.array([np.eye(d) for _ in range(n_actions)])
        self.b = np.zeros((n_actions, d))

    def select_action(self, obs: np.ndarray) -> int:
        """Select action with highest UCB score."""
        x = obs.flatten().astype(np.float64)
        p_values = np.zeros(self.n_actions)

        for a in range(self.n_actions):
            A_inv = np.linalg.solve(self.A[a], np.eye(self.obs_dim))
            theta = A_inv @ self.b[a]
            p_values[a] = theta @ x + self.alpha * np.sqrt(x @ A_inv @ x)

        return int(np.argmax(p_values))

    def update_online(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        x = obs.flatten().astype(np.float64)
        self.A[action] += np.outer(x, x)
        self.b[action] += reward * x

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(path), A=self.A, b=self.b, alpha=self.alpha)

    def load(self, path: Path) -> None:
        data = np.load(str(path))
        self.A = data["A"]
        self.b = data["b"]
        self.alpha = float(data["alpha"])


class EpsilonGreedyQTableAgent(BaseAgent):
    """Simple tabular Q-learning agent for baseline comparison.

    Discretizes continuous observations into bins for the Q-table.
    Suitable for toy experiments and sanity checks.
    """

    def __init__(
        self,
        n_actions: int,
        obs_dim: int,
        n_bins: int = 10,
        lr: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 0.1,
        epsilon_decay: float = 0.999,
        epsilon_min: float = 0.01,
        **kwargs: Any,
    ):
        super().__init__(n_actions=n_actions, obs_dim=obs_dim)
        self.n_bins = n_bins
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        # Bins per feature (uniform 0..1 after normalization)
        self._bins = [np.linspace(0, 1, n_bins + 1)[1:-1] for _ in range(obs_dim)]

        # Q-table: (n_bins^obs_dim) × n_actions — only feasible for small obs_dim
        # For 18-D obs this is way too large → use feature hashing
        self._table: Dict[tuple, np.ndarray] = {}
        self._rng = np.random.RandomState(42)

    def _discretize(self, obs: np.ndarray) -> tuple:
        indices = tuple(int(np.digitize(obs[i], self._bins[i])) for i in range(self.obs_dim))
        return indices

    def _get_q(self, key: tuple) -> np.ndarray:
        if key not in self._table:
            self._table[key] = np.zeros(self.n_actions)
        return self._table[key]

    def select_action(self, obs: np.ndarray) -> int:
        if self._rng.random() < self.epsilon:
            return int(self._rng.randint(0, self.n_actions))
        key = self._discretize(obs)
        return int(np.argmax(self._get_q(key)))

    def update_online(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        key = self._discretize(obs)
        next_key = self._discretize(next_obs)
        q = self._get_q(key)
        next_q = self._get_q(next_key)

        target = reward + (0 if done else self.gamma * np.max(next_q))
        q[action] += self.lr * (target - q[action])

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Serialize table as dict of string keys → arrays
        import json
        serializable = {str(k): v.tolist() for k, v in self._table.items()}
        with open(path, "w") as f:
            json.dump({"table": serializable, "epsilon": self.epsilon}, f)

    def load(self, path: Path) -> None:
        import json, ast
        with open(path, "r") as f:
            data = json.load(f)
        self._table = {ast.literal_eval(k): np.array(v) for k, v in data["table"].items()}
        self.epsilon = data.get("epsilon", self.epsilon)
