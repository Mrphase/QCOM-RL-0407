"""Build d3rlpy-compatible datasets from collected CSV files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from dvfs_rl.data.parser import load_csv
from dvfs_rl.data.reward import RewardCalculator
from dvfs_rl.utils.state_space import STATE_COLUMNS, StateSpace


def _safe_float(val: object) -> float:
    try:
        return float(val) if val not in (None, "") else 0.0
    except (ValueError, TypeError):
        return 0.0


def csv_to_transitions(
    csv_path: Path,
    state_space: StateSpace,
    reward_calc: Optional[RewardCalculator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a single CSV file to (observations, actions, rewards, terminals).

    Returns:
        observations: (N, state_dim)  float32
        actions:       (N,)           int64
        rewards:       (N,)           float32
        terminals:     (N,)           float32  (1.0 for last frame)
    """
    rows = load_csv(csv_path)
    if not rows:
        empty = np.empty((0, state_space.dim), dtype=np.float32)
        return empty, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

    obs_list = []
    act_list = []
    rew_list = []

    for row in rows:
        obs = state_space.extract(row)
        obs_list.append(obs)

        action_id = int(_safe_float(row.get("action_id", 0)))
        act_list.append(action_id)

        if reward_calc is not None:
            r = reward_calc.compute_from_row(row)
        else:
            r = _safe_float(row.get("reward", 0))
        rew_list.append(r)

    n = len(obs_list)
    observations = np.array(obs_list, dtype=np.float32)
    actions = np.array(act_list, dtype=np.int64)
    rewards = np.array(rew_list, dtype=np.float32)
    terminals = np.zeros(n, dtype=np.float32)
    terminals[-1] = 1.0  # Last frame of episode is terminal

    return observations, actions, rewards, terminals


def load_manifest(manifest_path: Path) -> List[Dict]:
    """Load manifest and return only valid result entries."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [r for r in data.get("results", []) if r.get("status") == "ok"]


def build_dataset(
    manifest_path: Optional[Path] = None,
    raw_dir: Optional[Path] = None,
    reward_config: Optional[Path] = None,
    normalize: bool = True,
) -> Dict[str, np.ndarray]:
    """Build a complete offline RL dataset from collected data.

    Can load from a manifest (preferred) or scan a raw directory for CSVs.

    Returns dict with keys: observations, actions, rewards, terminals
    suitable for d3rlpy.dataset.MDPDataset construction.
    """
    state_space = StateSpace()
    reward_calc = RewardCalculator(reward_config) if reward_config else RewardCalculator()

    csv_files: List[Path] = []

    if manifest_path and manifest_path.exists():
        entries = load_manifest(manifest_path)
        for entry in entries:
            csv_file = entry.get("csv_file")
            if csv_file:
                p = Path(csv_file)
                if p.exists():
                    csv_files.append(p)
    elif raw_dir and raw_dir.exists():
        csv_files = sorted(raw_dir.glob("*-RL.csv"))

    if not csv_files:
        raise FileNotFoundError("No CSV files found. Provide manifest_path or raw_dir.")

    all_obs, all_act, all_rew, all_term = [], [], [], []

    for csv_path in csv_files:
        obs, act, rew, term = csv_to_transitions(csv_path, state_space, reward_calc)
        if len(obs) == 0:
            continue
        all_obs.append(obs)
        all_act.append(act)
        all_rew.append(rew)
        all_term.append(term)

    if not all_obs:
        raise ValueError("All CSV files were empty or invalid.")

    observations = np.concatenate(all_obs, axis=0)
    actions = np.concatenate(all_act, axis=0)
    rewards = np.concatenate(all_rew, axis=0)
    terminals = np.concatenate(all_term, axis=0)

    if normalize:
        state_space.fit(observations)
        observations = np.array(
            [state_space.normalize_minmax(o) for o in observations],
            dtype=np.float32,
        )

    return {
        "observations": observations,
        "actions": actions,
        "rewards": rewards,
        "terminals": terminals,
        "state_columns": state_space.columns,
        "n_episodes": len(csv_files),
        "n_frames": len(observations),
    }
