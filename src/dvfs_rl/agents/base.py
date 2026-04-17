"""Base agent interface for DVFS RL."""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


class BaseAgent(abc.ABC):
    """Abstract base class for all DVFS RL agents."""

    def __init__(self, n_actions: int, obs_dim: int, **kwargs: Any):
        self.n_actions = n_actions
        self.obs_dim = obs_dim

    @abc.abstractmethod
    def select_action(self, obs: np.ndarray) -> int:
        """Choose an action given an observation."""
        ...

    @abc.abstractmethod
    def save(self, path: Path) -> None:
        """Save model to disk."""
        ...

    @abc.abstractmethod
    def load(self, path: Path) -> None:
        """Load model from disk."""
        ...

    def train_offline(self, dataset: Dict[str, np.ndarray], **kwargs: Any) -> Dict[str, float]:
        """Train from offline dataset. Optional; raises if not supported."""
        raise NotImplementedError(f"{type(self).__name__} does not support offline training")

    def update_online(self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool) -> None:
        """Single-step online update. Optional."""
        pass
