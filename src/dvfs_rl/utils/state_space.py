"""Feature extraction, normalization, and discretization for DVFS state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# Columns used as RL observation features (subset of full CSV).
# Order matters — this defines the observation vector layout.
STATE_COLUMNS: List[str] = [
    "gpu_freq_hz",
    "gpu_usage_pct",
    "l_cluster_freq_khz",
    "m_cluster_freq_khz",
    "actual_dur_ms",
    "lateness_ms",
    "gpu_power_mw",
    "cpu_power_mw",
    "fence_avg_latency_ms",
    "gpu_headroom_ms",
    "cpu0_usage_pct",
    "cpu1_usage_pct",
    "cpu2_usage_pct",
    "cpu3_usage_pct",
    "cpu4_usage_pct",
    "cpu5_usage_pct",
    "cpu6_usage_pct",
    "cpu7_usage_pct",
    "gpu_jank_rate",
]

# Realistic ranges for min-max normalization (from observed data).
FEATURE_RANGES: Dict[str, Tuple[float, float]] = {
    "gpu_freq_hz":          (282_000_000, 710_000_000),
    "gpu_usage_pct":        (0.0, 100.0),
    "l_cluster_freq_khz":   (300_000, 2_000_000),
    "m_cluster_freq_khz":   (400_000, 2_800_000),
    "actual_dur_ms":        (0.0, 100.0),
    "lateness_ms":          (-50.0, 50.0),
    "gpu_power_mw":         (0.0, 8000.0),
    "cpu_power_mw":         (0.0, 5000.0),
    "fence_avg_latency_ms": (0.0, 50.0),
    "gpu_headroom_ms":      (-20.0, 30.0),
    "cpu0_usage_pct":       (0.0, 100.0),
    "cpu1_usage_pct":       (0.0, 100.0),
    "cpu2_usage_pct":       (0.0, 100.0),
    "cpu3_usage_pct":       (0.0, 100.0),
    "cpu4_usage_pct":       (0.0, 100.0),
    "cpu5_usage_pct":       (0.0, 100.0),
    "cpu6_usage_pct":       (0.0, 100.0),
    "cpu7_usage_pct":       (0.0, 100.0),
    "gpu_jank_rate":        (0.0, 1.0),
}

# Known GPU frequency steps on Adreno 740+ (Hz)
GPU_FREQ_STEPS_HZ: List[int] = [
    282_000_000,
    345_000_000,
    414_000_000,
    465_000_000,
    525_000_000,
    587_000_000,
    650_000_000,
    710_000_000,
]


@dataclass
class NormStats:
    """Per-feature normalization statistics (computed from real data)."""
    mean: np.ndarray
    std: np.ndarray
    min: np.ndarray
    max: np.ndarray


class StateSpace:
    """Handles feature extraction and normalization for DVFS observations."""

    def __init__(self, columns: Optional[List[str]] = None):
        self.columns = columns or STATE_COLUMNS
        self.dim = len(self.columns)
        self._norm_stats: Optional[NormStats] = None

    def extract(self, row: Dict[str, object]) -> np.ndarray:
        """Extract feature vector from a CSV row dict."""
        values = []
        for col in self.columns:
            raw = row.get(col, 0)
            values.append(float(raw) if raw not in (None, "") else 0.0)
        return np.array(values, dtype=np.float32)

    def normalize_minmax(self, obs: np.ndarray) -> np.ndarray:
        """Min-max normalize using known feature ranges."""
        result = np.zeros_like(obs)
        for i, col in enumerate(self.columns):
            lo, hi = FEATURE_RANGES.get(col, (0.0, 1.0))
            span = hi - lo
            if span > 0:
                result[i] = (obs[i] - lo) / span
            else:
                result[i] = 0.0
        return np.clip(result, 0.0, 1.0)

    def normalize_zscore(self, obs: np.ndarray) -> np.ndarray:
        """Z-score normalize using computed stats (call fit() first)."""
        if self._norm_stats is None:
            raise ValueError("Call fit() before z-score normalization")
        std = np.where(self._norm_stats.std < 1e-6, 1.0, self._norm_stats.std)
        return (obs - self._norm_stats.mean) / std

    def fit(self, observations: np.ndarray) -> NormStats:
        """Compute normalization stats from a batch of observations."""
        self._norm_stats = NormStats(
            mean=observations.mean(axis=0),
            std=observations.std(axis=0),
            min=observations.min(axis=0),
            max=observations.max(axis=0),
        )
        return self._norm_stats

    @staticmethod
    def discretize_fps(fps: float) -> int:
        """Discretize FPS into bins for tabular methods."""
        if fps < 50:
            return 0
        elif fps < 55:
            return 1
        elif fps < 59:
            return 2
        elif fps < 64:
            return 3
        return 4

    @staticmethod
    def discretize_freq(freq_mhz: float) -> int:
        """Discretize GPU frequency into 100MHz bins."""
        return int(freq_mhz / 100)

    @staticmethod
    def snap_gpu_freq_hz(freq_hz: float) -> int:
        """Snap a GPU frequency to the nearest known discrete step."""
        return min(GPU_FREQ_STEPS_HZ, key=lambda s: abs(s - freq_hz))

    @staticmethod
    def fps_from_duration_ms(dur_ms: float) -> float:
        """Convert frame duration (ms) to FPS."""
        if dur_ms <= 0:
            return 0.0
        return 1000.0 / dur_ms
