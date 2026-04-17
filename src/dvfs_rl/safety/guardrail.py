"""Safety guardrails for DVFS action filtering.

Implements hard constraints to prevent harmful DVFS parameter combinations
from being applied on the device. Used as a wrapper around any agent's
action selection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Set

import numpy as np

from dvfs_rl.utils.action_space import ActionSpace, DCVSAction
from dvfs_rl.utils.state_space import StateSpace


@dataclass
class GuardrailConfig:
    """Safety thresholds for DVFS parameter changes."""
    # FPS floor: reject actions that historically drop FPS below this
    min_fps: float = 55.0
    # Maximum GPU power budget (mW)
    max_power_mw: float = 8000.0
    # Maximum single-step frequency change ratio
    max_freq_step_ratio: float = 0.5
    # Blocked action IDs (from offline analysis)
    blocked_actions: Set[int] = field(default_factory=set)
    # If true, only allow actions that have been seen in data
    require_seen_actions: bool = False
    # Set of action_ids observed in training data
    seen_actions: Set[int] = field(default_factory=set)


class SafetyGuardrail:
    """Filter agent actions through safety constraints.

    Usage:
        guardrail = SafetyGuardrail(action_space, config=config)
        safe_action = guardrail.filter(proposed_action_id, current_obs)
    """

    def __init__(
        self,
        action_space: ActionSpace,
        state_space: Optional[StateSpace] = None,
        config: Optional[GuardrailConfig] = None,
    ):
        self.action_space = action_space
        self.state_space = state_space or StateSpace()
        self.config = config or GuardrailConfig()
        self._default_action_id: int = 0  # safest fallback

    def set_default_action(self, action_id: int) -> None:
        self._default_action_id = action_id

    def filter(
        self,
        proposed_action_id: int,
        obs: np.ndarray,
        candidate_ids: Optional[List[int]] = None,
    ) -> int:
        """Return a safe action, possibly overriding the proposal.

        Args:
            proposed_action_id: Agent's chosen action.
            obs: Current observation vector.
            candidate_ids: If provided, restrict alternatives to these IDs.

        Returns:
            A safe action_id.
        """
        if self._is_safe(proposed_action_id, obs):
            return proposed_action_id

        # Try to find a close safe action
        candidates = candidate_ids or list(range(len(self.action_space)))
        proposed = self.action_space[proposed_action_id]
        best_id = self._default_action_id
        best_dist = float("inf")

        for cid in candidates:
            if cid == proposed_action_id:
                continue
            if not self._is_safe(cid, obs):
                continue
            dist = self._action_distance(proposed, self.action_space[cid])
            if dist < best_dist:
                best_dist = dist
                best_id = cid

        return best_id

    def _is_safe(self, action_id: int, obs: np.ndarray) -> bool:
        """Check all safety constraints for an action."""
        if action_id in self.config.blocked_actions:
            return False

        if self.config.require_seen_actions and action_id not in self.config.seen_actions:
            return False

        action = self.action_space[action_id]

        # Check frequency step constraint
        gpu_freq_idx = self.state_space.columns.index("gpu_freq_hz")
        current_freq = obs[gpu_freq_idx]
        if current_freq > 0:
            # Estimate freq impact from penalty params (heuristic)
            aggressiveness = (action.first_step_down / 25.0) * (action.penalty_down / 98.0)
            if aggressiveness > self.config.max_freq_step_ratio:
                return False

        # Check power constraint
        power_idx = self.state_space.columns.index("gpu_power_mw")
        if obs[power_idx] > self.config.max_power_mw * 0.95:
            # Near power limit, only allow conservative actions
            if action.penalty_up > 90:
                return False

        return True

    @staticmethod
    def _action_distance(a: DCVSAction, b: DCVSAction) -> float:
        """Simple L1 distance between two actions in normalized space."""
        return (
            abs(a.first_step_down - b.first_step_down) / 25.0
            + abs(a.penalty_down - b.penalty_down) / 13.0
            + abs(a.penalty_up - b.penalty_up) / 13.0
            + abs(a.strict_frame - b.strict_frame)
        )
