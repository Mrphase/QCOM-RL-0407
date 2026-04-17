"""CLI: Convert raw CSV files to d3rlpy-compatible dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert collected CSVs to offline RL dataset")
    parser.add_argument("--manifest", type=Path, help="Path to qgtf_collection_manifest.json")
    parser.add_argument("--raw-dir", type=Path, help="Directory of raw *-RL.csv files (alternative to manifest)")
    parser.add_argument("--reward-config", type=Path, default=None, help="Custom reward.yaml")
    parser.add_argument("--out", type=Path, default=Path("data/processed/dataset.npz"), help="Output .npz path")
    parser.add_argument("--no-normalize", action="store_true", help="Skip min-max normalization")
    args = parser.parse_args()

    # Lazy import so --help works without heavy deps
    from dvfs_rl.data.dataset import build_dataset

    print(f"Building dataset...")
    data = build_dataset(
        manifest_path=args.manifest,
        raw_dir=args.raw_dir,
        reward_config=args.reward_config,
        normalize=not args.no_normalize,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(args.out),
        observations=data["observations"],
        actions=data["actions"],
        rewards=data["rewards"],
        terminals=data["terminals"],
    )
    print(f"Saved dataset to {args.out}")
    print(f"  episodes: {data['n_episodes']}")
    print(f"  frames:   {data['n_frames']}")
    print(f"  obs dim:  {data['observations'].shape[1]}")
    print(f"  actions:  {int(data['actions'].max()) + 1} unique IDs")


if __name__ == "__main__":
    main()
