"""CSV/bin parsing and validation for DVFS RL datasets."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional

REQUIRED_NONZERO_FIELDS = [
    "gpu_usage_pct",
    "fence_count",
    "fence_start_ts_ns",
    "fence_end_ts_ns",
    "fence_avg_latency_ms",
]


def load_csv(csv_path: Path) -> List[Dict[str, str]]:
    """Load a frame-level CSV into a list of row dicts."""
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def validate_csv(csv_path: Path, min_nonzero_pct: float = 50.0) -> Dict[str, object]:
    """Validate a collected CSV file.

    Returns a dict with 'valid' bool, 'n_frames', 'warnings', and
    per-field coverage percentages.
    """
    try:
        rows = load_csv(csv_path)
    except Exception as exc:
        return {"valid": False, "error": str(exc)}

    n = len(rows)
    if n == 0:
        return {"valid": False, "error": "0 rows", "n_frames": 0}

    result: Dict[str, object] = {"valid": True, "n_frames": n, "warnings": []}
    warnings: List[str] = []

    for field in REQUIRED_NONZERO_FIELDS:
        if field not in rows[0]:
            warnings.append(f"{field}: column missing")
            continue
        nonzero = sum(1 for r in rows if float(r.get(field, 0) or 0) != 0.0)
        pct = nonzero / n * 100.0
        if pct < min_nonzero_pct:
            warnings.append(f"{field}: only {nonzero}/{n} ({pct:.0f}%) non-zero")
            result["valid"] = False
        else:
            result[field] = f"{nonzero}/{n} ({pct:.0f}%)"

    if "gpu_usage_pct" in rows[0]:
        vals = [float(r["gpu_usage_pct"] or 0) for r in rows]
        result["gpu_usage_mean"] = f"{sum(vals) / len(vals):.1f}%"
    if "fence_avg_latency_ms" in rows[0]:
        vals = [float(r["fence_avg_latency_ms"] or 0) for r in rows if float(r["fence_avg_latency_ms"] or 0) > 0]
        if vals:
            result["fence_latency_mean"] = f"{sum(vals) / len(vals):.2f}ms"

    result["warnings"] = warnings
    return result


def get_csv_columns(csv_path: Path) -> Optional[List[str]]:
    """Read just the header row of a CSV file."""
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            return next(reader)
    except Exception:
        return None
