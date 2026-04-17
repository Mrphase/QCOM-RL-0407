"""CLI: Generate synthetic data using the dummy simulator."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic DVFS data using dummy simulator")
    parser.add_argument("--bootstrap-csv", type=Path, nargs="+", help="Real CSV files to bootstrap statistics")
    parser.add_argument("--n-episodes", type=int, default=5)
    parser.add_argument("--episode-duration", type=float, default=120.0, help="Episode duration in seconds")
    parser.add_argument("--policy", type=str, default="random", choices=["random", "fixed", "sweep"], help="Action selection policy")
    parser.add_argument("--fixed-action", type=int, default=0, help="Action ID for fixed policy")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/synthetic"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from dvfs_rl.simulator.dummy_sim import DummySimulator
    from dvfs_rl.utils.action_space import ActionSpace

    action_space = ActionSpace()
    sim = DummySimulator(
        action_space=action_space,
        target_fps=30.0,
        episode_duration_s=args.episode_duration,
        seed=args.seed,
    )

    if args.bootstrap_csv:
        sim.bootstrap(args.bootstrap_csv)
        print(f"Bootstrapped from {len(args.bootstrap_csv)} CSV files")
    else:
        print("No bootstrap data; using default parameters")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    n_actions = len(action_space)
    n_frames = int(args.episode_duration * 30)

    for ep in range(args.n_episodes):
        # Generate action sequence
        if args.policy == "random":
            actions = rng.randint(0, n_actions, size=n_frames).tolist()
        elif args.policy == "fixed":
            actions = [args.fixed_action] * n_frames
        elif args.policy == "sweep":
            # Cycle through all actions
            actions = [(ep * n_frames + i) % n_actions for i in range(n_frames)]
        else:
            actions = [0] * n_frames

        rows = sim.generate_episode(actions)

        # Write CSV
        out_path = args.out_dir / f"synthetic_ep{ep:03d}-RL.csv"
        if rows:
            fieldnames = list(rows[0].keys())
            with open(out_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        print(f"Episode {ep + 1}/{args.n_episodes}: {len(rows)} frames → {out_path}")

    print(f"Done. Generated {args.n_episodes} episodes in {args.out_dir}")


if __name__ == "__main__":
    main()
