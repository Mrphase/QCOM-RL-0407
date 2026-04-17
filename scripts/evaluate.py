"""CLI: Evaluate a trained agent on the simulator."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained agent in sim/replay environment")
    parser.add_argument("--algo", type=str, required=True, choices=["cql", "bcq", "dqn", "double_dqn", "sac", "linucb", "qtable"])
    parser.add_argument("--model", type=Path, required=True, help="Path to saved model")
    parser.add_argument("--backend", type=str, default="dummy", choices=["dummy", "replay"])
    parser.add_argument("--csv-files", type=Path, nargs="+", help="CSV files for replay/bootstrap")
    parser.add_argument("--n-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from dvfs_rl.env.dvfs_env import DVFSEnv

    env = DVFSEnv(
        backend=args.backend,
        csv_files=args.csv_files,
        seed=args.seed,
    )

    # Load agent
    if args.algo in ("linucb",):
        from dvfs_rl.agents.bandit_agent import LinUCBAgent
        agent = LinUCBAgent(n_actions=env.n_actions, obs_dim=env.obs_dim)
        agent.load(args.model)
    elif args.algo in ("qtable",):
        from dvfs_rl.agents.bandit_agent import EpsilonGreedyQTableAgent
        agent = EpsilonGreedyQTableAgent(n_actions=env.n_actions, obs_dim=env.obs_dim)
        agent.load(args.model)
    else:
        from dvfs_rl.agents.d3rlpy_agent import D3RLPYAgent
        agent = D3RLPYAgent(n_actions=env.n_actions, obs_dim=env.obs_dim, algo=args.algo)
        agent.load(args.model)

    # Run episodes
    all_rewards = []
    for ep in range(args.n_episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False
        steps = 0
        while not done:
            action = agent.select_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
            steps += 1
        all_rewards.append(ep_reward)
        print(f"Episode {ep + 1}/{args.n_episodes}: reward={ep_reward:.2f}, steps={steps}")

    print(f"\nMean reward: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")


if __name__ == "__main__":
    main()
