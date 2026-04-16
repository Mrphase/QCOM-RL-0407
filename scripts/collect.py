"""CLI: Collect data from live Android device."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect DVFS data from Android device")
    parser.add_argument("--config", type=Path, default=Path("configs/collection.yaml"))
    parser.add_argument("--action-config", type=Path, default=Path("configs/dcvs_action_space.json"))
    parser.add_argument("--n-rounds", type=int, default=10, help="Number of data collection rounds")
    parser.add_argument("--round-duration", type=float, default=120, help="Seconds per round")
    parser.add_argument("--policy", type=str, default="random", choices=["random", "sweep", "fixed"])
    parser.add_argument("--fixed-action", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--serial", type=str, default=None, help="ADB device serial")
    args = parser.parse_args()

    from dvfs_rl.data.collector import QGTFCollector
    import yaml

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    collector = QGTFCollector(
        config=config,
        action_config_path=args.action_config,
        output_dir=args.output_dir,
        serial=args.serial,
    )

    print(f"Starting {args.n_rounds} collection rounds ({args.round_duration}s each)")
    print(f"Policy: {args.policy}, Output: {args.output_dir}")

    collector.run_collection(
        n_rounds=args.n_rounds,
        round_duration_s=args.round_duration,
        policy=args.policy,
        fixed_action_id=args.fixed_action,
    )


if __name__ == "__main__":
    main()
