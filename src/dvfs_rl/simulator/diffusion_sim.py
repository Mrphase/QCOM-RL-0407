"""Phase 2 diffusion-based simulator (interface placeholder).

This module defines the interface for a diffusion-model-based data generator
that will produce high-fidelity next-state predictions. The actual diffusion
model training and inference will be implemented here once Phase 1 (dummy
simulator) is validated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from dvfs_rl.utils.action_space import ActionSpace
from dvfs_rl.utils.state_space import StateSpace


class DiffusionSimulator:
    """Placeholder: conditional diffusion model for next-state generation.

    Phase 2 goals:
    - Train a diffusion model on real (state, action) → next_state transitions
    - Generate diverse, realistic trajectories for any action
    - Capture temporal correlations and multi-modal distributions
    - Integrate as a drop-in replacement for DummySimulator
    """

    def __init__(
        self,
        action_space: ActionSpace,
        state_space: Optional[StateSpace] = None,
        model_path: Optional[Path] = None,
        seed: Optional[int] = None,
    ):
        self.action_space = action_space
        self.state_space = state_space or StateSpace()
        self.model_path = model_path
        self.rng = np.random.RandomState(seed)
        self._model = None  # Will hold the diffusion model

    def load_model(self, path: Path) -> None:
        """Load a trained diffusion model."""
        raise NotImplementedError(
            "DiffusionSimulator is a Phase 2 placeholder. "
            "Implement model loading with diffusers or custom DDPM."
        )

    def train(self, data_dir: Path, epochs: int = 100) -> None:
        """Train the diffusion model on collected data."""
        raise NotImplementedError(
            "DiffusionSimulator training is not yet implemented. "
            "Phase 2 will add conditional DDPM training."
        )

    def reset(self) -> np.ndarray:
        raise NotImplementedError("DiffusionSimulator is a Phase 2 placeholder.")

    def step(self, action_id: int) -> Tuple[np.ndarray, float, bool, Dict]:
        raise NotImplementedError("DiffusionSimulator is a Phase 2 placeholder.")
