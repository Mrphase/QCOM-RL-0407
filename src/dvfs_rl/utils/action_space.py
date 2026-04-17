"""Load and index the 192-action DCVS parameter space."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

_DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "dcvs_action_space.json"


@dataclass(frozen=True)
class DCVSAction:
    action_id: int
    first_step_down: int
    penalty_down: int
    penalty_up: int
    strict_frame: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "first_step_down": self.first_step_down,
            "penalty_down": self.penalty_down,
            "penalty_up": self.penalty_up,
            "strict_frame": self.strict_frame,
        }

    def as_vector(self) -> List[float]:
        """Return normalised 4-D continuous representation."""
        return [
            self.first_step_down / 25.0,
            self.penalty_down / 100.0,
            self.penalty_up / 100.0,
            float(self.strict_frame),
        ]


class ActionSpace:
    """Manages the discrete DCVS action space (default: 192 actions)."""

    def __init__(self, config_path: Optional[Path] = None):
        config_path = Path(config_path) if config_path else _DEFAULT_CONFIG
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.param_grid: Dict[str, List[int]] = data["param_grid"]
        self.num_actions: int = data["num_actions"]

        self._actions: List[DCVSAction] = []
        self._by_id: Dict[int, DCVSAction] = {}
        for entry in data["action_map"]:
            a = DCVSAction(
                action_id=entry["action_id"],
                first_step_down=entry["first_step_down"],
                penalty_down=entry["penalty_down"],
                penalty_up=entry["penalty_up"],
                strict_frame=entry["strict_frame"],
            )
            self._actions.append(a)
            self._by_id[a.action_id] = a

    def __len__(self) -> int:
        return len(self._actions)

    def __getitem__(self, action_id: int) -> DCVSAction:
        return self._by_id[action_id]

    def all_actions(self) -> List[DCVSAction]:
        return list(self._actions)

    def find(
        self,
        first_step_down: Optional[int] = None,
        penalty_down: Optional[int] = None,
        penalty_up: Optional[int] = None,
        strict_frame: Optional[int] = None,
    ) -> List[DCVSAction]:
        """Filter actions by parameter values."""
        results = self._actions
        if first_step_down is not None:
            results = [a for a in results if a.first_step_down == first_step_down]
        if penalty_down is not None:
            results = [a for a in results if a.penalty_down == penalty_down]
        if penalty_up is not None:
            results = [a for a in results if a.penalty_up == penalty_up]
        if strict_frame is not None:
            results = [a for a in results if a.strict_frame == strict_frame]
        return results

    def params_to_id(
        self,
        first_step_down: int,
        penalty_down: int,
        penalty_up: int,
        strict_frame: int,
    ) -> Optional[int]:
        """Reverse-lookup: parameters → action_id, or None if not found."""
        matches = self.find(first_step_down, penalty_down, penalty_up, strict_frame)
        return matches[0].action_id if matches else None
