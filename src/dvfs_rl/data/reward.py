"""Configurable multi-objective reward function for GPU DCVS tuning."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import yaml


# ── Jank penalty helper ──────────────────────────────────────────

def compute_jank_penalty(jank_type: int, weights: Dict[int, float]) -> float:
    """Compute weighted penalty for a bitmask jank_type.

    For combined flags, takes the max penalty (worst single cause).
    Returns a value in [0.0, 1.0].
    """
    penalty = 0.0
    for bit, weight in weights.items():
        if bit > 0 and (jank_type & bit):
            penalty = max(penalty, weight)
    return penalty


class RewardCalculator:
    """Multi-objective reward: FPS stability > GPU freq reduction > power savings.

    Loads parameters from configs/reward.yaml so reward shaping can be
    adjusted without code changes.
    """

    def __init__(self, config_path: Optional[Path] = None):
        config_path = Path(config_path) if config_path else (
            Path(__file__).resolve().parents[3] / "configs" / "reward.yaml"
        )
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.target_fps: float = cfg["target_fps"]

        fps_cfg = cfg["fps"]
        self.fps_severe_threshold: float = fps_cfg["severe_threshold"]
        self.fps_severe_penalty: float = fps_cfg["severe_penalty_per_unit"]
        self.fps_mild_penalty: float = fps_cfg["mild_penalty_per_unit"]
        self.fps_target_reward: float = fps_cfg["target_reward"]

        freq_cfg = cfg["gpu_freq"]
        self.freq_max: float = freq_cfg["max_freq_mhz"]
        self.freq_divisor: float = freq_cfg["scale_divisor"]

        power_cfg = cfg["power"]
        self.power_baseline: float = power_cfg["baseline_mw"]
        self.power_divisor: float = power_cfg["scale_divisor"]

        # Jank config (optional for backward compatibility)
        jank_cfg = cfg.get("jank", {})
        self.jank_scale: float = jank_cfg.get("scale", 0.0)
        raw_weights = jank_cfg.get("weights", {})
        # Convert hex-string keys (from yaml) to int
        self.jank_weights: Dict[int, float] = {}
        for k, v in raw_weights.items():
            self.jank_weights[int(k, 16) if isinstance(k, str) else int(k)] = float(v)

    def __call__(
        self,
        fps: float,
        gpu_freq_mhz: float,
        power_mw: float,
    ) -> float:
        return self.compute(fps, gpu_freq_mhz, power_mw)

    def compute(
        self,
        fps: float,
        gpu_freq_mhz: float,
        power_mw: float,
    ) -> float:
        """Compute reward from current metrics.

        Args:
            fps: Current frames per second.
            gpu_freq_mhz: Current GPU clock frequency in MHz.
            power_mw: Current power consumption in milliwatts.

        Returns:
            Scalar reward value.
        """
        reward = 0.0

        # FPS component (highest priority)
        if fps < self.fps_severe_threshold:
            reward += self.fps_severe_penalty * (self.fps_severe_threshold - fps)
        elif fps < self.target_fps:
            reward += self.fps_mild_penalty * (self.target_fps - fps)
        else:
            reward += self.fps_target_reward

        # GPU frequency component (lower is better)
        reward += (self.freq_max - gpu_freq_mhz) / self.freq_divisor

        # Power component (lower is better)
        reward += (self.power_baseline - power_mw) / self.power_divisor

        return reward

    def compute_from_row(self, row: dict) -> float:
        """Compute reward from a CSV row dict, including jank penalty."""
        dur_ms = float(row.get("actual_dur_ms", 0) or 0)
        fps = (1000.0 / dur_ms) if dur_ms > 0 else 0.0
        gpu_freq_hz = float(row.get("gpu_freq_hz", 0) or 0)
        gpu_freq_mhz = gpu_freq_hz / 1_000_000.0
        power_mw = float(row.get("gpu_power_mw", 0) or 0)
        reward = self.compute(fps, gpu_freq_mhz, power_mw)

        # Jank penalty
        if self.jank_scale > 0 and self.jank_weights:
            jt = int(float(row.get("jank_type", 0) or 0))
            penalty = compute_jank_penalty(jt, self.jank_weights)
            reward -= self.jank_scale * penalty

        return reward
