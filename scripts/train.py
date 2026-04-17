"""CLI: Train an offline RL agent using d3rlpy or bandit."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Train offline RL agent for DVFS tuning")
    parser.add_argument("--algo", type=str, default="cql", choices=["cql", "bcq", "dqn", "double_dqn", "sac", "linucb", "qtable"])
    parser.add_argument("--dataset", type=Path, required=True, help="Path to .npz dataset")
    parser.add_argument("--config", type=Path, default=None, help="Algorithm config YAML")
    parser.add_argument("--n-steps", type=int, default=None, help="Override training steps")
    parser.add_argument("--out", type=Path, default=Path("models/"), help="Output directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Load dataset
    data = np.load(str(args.dataset))
    dataset = {
        "observations": data["observations"],
        "actions": data["actions"],
        "rewards": data["rewards"],
        "terminals": data["terminals"],
    }
    n_actions = int(data["actions"].max()) + 1
    obs_dim = data["observations"].shape[1]

    print(f"Dataset: {data['observations'].shape[0]} frames, {obs_dim}-D obs, {n_actions} actions")

    # Create agent
    if args.algo in ("linucb",):
        from dvfs_rl.agents.bandit_agent import LinUCBAgent
        agent = LinUCBAgent(n_actions=n_actions, obs_dim=obs_dim)
        print("LinUCB does not support offline batch training. Use --algo cql/bcq instead.")
        return
    elif args.algo in ("qtable",):
        from dvfs_rl.agents.bandit_agent import EpsilonGreedyQTableAgent
        agent = EpsilonGreedyQTableAgent(n_actions=n_actions, obs_dim=obs_dim)
        print("Q-table does not support offline batch training. Use --algo cql/bcq instead.")
        return
    else:
        from dvfs_rl.agents.d3rlpy_agent import D3RLPYAgent
        agent = D3RLPYAgent(
            n_actions=n_actions,
            obs_dim=obs_dim,
            algo=args.algo,
            config_path=args.config,
        )

    # Train
    kwargs = {}
    if args.n_steps is not None:
        kwargs["n_steps"] = args.n_steps
    agent.train_offline(dataset, **kwargs)

    # Save
    out_path = args.out / f"{args.algo}_model"
    agent.save(out_path)
    print(f"Model saved to {out_path}")


if __name__ == "__main__":
    main()
