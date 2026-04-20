"""CSV post-processing: enrich frame-level data after rl_parse.py.

Fixes three data quality issues:
  1. gpu_power_mw / cpu_power_mw are zero — compute from energy counters
  2. actual_dur_ms is zero for 90% of frames — compute from frame_ts_ns deltas
  3. jank_type=0x200 (Dropped) frames marked as not-on-time — correct semantics
"""

from __future__ import annotations

from typing import Dict, List

# ── JankInfo.h bitmask (from frameworks/native/libs/gui/include/gui/JankInfo.h) ──

JANK_NONE = 0x0
JANK_DISPLAY_HAL = 0x1
JANK_SF_CPU_DEADLINE = 0x2
JANK_SF_GPU_DEADLINE = 0x4
JANK_APP_DEADLINE = 0x8
JANK_PREDICTION_ERROR = 0x10
JANK_SF_SCHEDULING = 0x20
JANK_BUFFER_STUFFING = 0x40
JANK_UNKNOWN = 0x80
JANK_SF_STUFFING = 0x100
JANK_DROPPED = 0x200

# Bits that indicate GPU-related jank (DCVS can directly influence)
JANK_GPU_RELATED = JANK_SF_GPU_DEADLINE | JANK_APP_DEADLINE


def _safe_float(val: object) -> float:
    try:
        return float(val) if val not in (None, "") else 0.0
    except (ValueError, TypeError):
        return 0.0


def enrich_csv(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Enrich frame-level CSV rows with computed power, duration, and jank metrics.

    Mutates rows in-place and returns them.
    """
    if len(rows) < 2:
        return rows

    _fill_power(rows)
    _fill_duration(rows)
    _fill_jank_metrics(rows)
    return rows


# ── 1. Power from energy counters ────────────────────────────────

def _fill_power(rows: List[Dict[str, str]], window: int = 58) -> None:
    """Compute gpu_power_mw and cpu_power_mw from cumulative energy counters.

    Uses a sliding window of *window* frames (~1 second at 60fps) to smooth
    out the powercap counter update granularity.
    """
    n = len(rows)
    gpu_uj = [_safe_float(r.get("gpu_uj")) for r in rows]
    cpu_m_uj = [_safe_float(r.get("cpu_m_uj")) for r in rows]
    frame_ts = [_safe_float(r.get("frame_ts_ns")) for r in rows]

    for i in range(n):
        j = max(0, i - window)
        dt_s = (frame_ts[i] - frame_ts[j]) / 1e9
        if dt_s > 0.001:  # at least 1ms
            d_gpu = gpu_uj[i] - gpu_uj[j]
            d_cpu = cpu_m_uj[i] - cpu_m_uj[j]
            # Handle 64-bit counter wraparound
            if d_gpu < 0:
                d_gpu += 1 << 64
            if d_cpu < 0:
                d_cpu += 1 << 64
            rows[i]["gpu_power_mw"] = str(d_gpu / (dt_s * 1000.0))
            rows[i]["cpu_power_mw"] = str(d_cpu / (dt_s * 1000.0))


# ── 2. Frame duration from timestamps ───────────────────────────

def _fill_duration(rows: List[Dict[str, str]]) -> None:
    """Fill actual_dur_ms from frame_ts_ns deltas where it is zero."""
    frame_ts = [_safe_float(r.get("frame_ts_ns")) for r in rows]

    for i in range(1, len(rows)):
        if _safe_float(rows[i].get("actual_dur_ms")) <= 0:
            dt_ms = (frame_ts[i] - frame_ts[i - 1]) / 1e6
            if 0 < dt_ms < 100:  # reasonable frame time
                rows[i]["actual_dur_ms"] = str(dt_ms)


# ── 3. Jank metrics ─────────────────────────────────────────────

def _fill_jank_metrics(rows: List[Dict[str, str]]) -> None:
    """Fix jank semantics and compute gpu_jank_rate for each row.

    - Dropped frames (0x200) are not necessarily bad — fix on_time_finish
    - Compute a rolling gpu_jank_rate (fraction of GPU-related jank in window)
    """
    n = len(rows)
    jank_types = [int(_safe_float(r.get("jank_type", 0))) for r in rows]

    # Fix Dropped frames: mark as on-time since the newer frame replaced them
    for i, jt in enumerate(jank_types):
        if jt == JANK_DROPPED:
            rows[i]["on_time_finish"] = "1"

    # Compute per-frame gpu_jank flag
    gpu_jank_flags = [
        1.0 if (jt & JANK_GPU_RELATED) else 0.0
        for jt in jank_types
    ]

    # Rolling window gpu_jank_rate (same window as power: ~1 second)
    window = min(58, n)
    for i in range(n):
        j = max(0, i - window + 1)
        span = gpu_jank_flags[j:i + 1]
        rows[i]["gpu_jank_rate"] = str(sum(span) / len(span))
