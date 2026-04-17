"""Convergence tests for LinUCB contextual bandit agent.

Verifies that LinUCB actually learns from experience: cumulative reward
should improve over multiple episodes and action selection should
concentrate on higher-reward actions.

Uses DummySimulator (no device needed) so this runs in CI.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pytest

from dvfs_rl.agents.bandit_agent import LinUCBAgent
from dvfs_rl.env.dvfs_env import DVFSEnv


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_episode(
    env: DVFSEnv,
    agent: LinUCBAgent,
    n_steps: int = 30,
) -> Dict[str, object]:
    """Run a single episode and return summary statistics."""
    obs, _ = env.reset()
    total_reward = 0.0
    actions_taken: List[int] = []

    for _ in range(n_steps):
        action = agent.select_action(obs)
        actions_taken.append(action)
        next_obs, reward, terminated, truncated, info = env.step(action)
        agent.update_online(obs, action, reward, next_obs, terminated)
        total_reward += reward
        obs = next_obs
        if terminated or truncated:
            break

    return {
        "total_reward": total_reward,
        "mean_reward": total_reward / max(len(actions_taken), 1),
        "actions": actions_taken,
        "n_steps": len(actions_taken),
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestLinUCBConvergence:
    """Verify that LinUCB improves its policy over multiple episodes."""

    @pytest.fixture()
    def env(self) -> DVFSEnv:
        # Use target_fps=60 so DummySimulator generates ~60 FPS data,
        # which is near the reward function's target_fps=59 threshold.
        # This gives meaningful reward variation between actions.
        return DVFSEnv(
            backend="dummy",
            target_fps=60.0,
            episode_duration_s=0.5,  # 30 frames at 60fps
            seed=42,
        )

    def test_reward_improves_over_episodes(self, env: DVFSEnv) -> None:
        """Average reward in later episodes should be higher than early ones."""
        agent = LinUCBAgent(
            n_actions=env.n_actions, obs_dim=env.obs_dim, alpha=0.5,
        )

        n_episodes = 60
        rewards: List[float] = []

        for _ in range(n_episodes):
            result = _run_episode(env, agent, n_steps=30)
            rewards.append(result["mean_reward"])

        # Compare first quarter vs last quarter
        q = n_episodes // 4
        early_avg = np.mean(rewards[:q])
        late_avg = np.mean(rewards[-q:])

        assert late_avg > early_avg, (
            f"LinUCB should improve: early avg={early_avg:.2f}, "
            f"late avg={late_avg:.2f}"
        )

    def test_action_selection_concentrates(self, env: DVFSEnv) -> None:
        """After learning, action selection should be less uniform."""
        agent = LinUCBAgent(
            n_actions=env.n_actions, obs_dim=env.obs_dim, alpha=0.5,
        )

        # Warm up the agent
        for _ in range(30):
            _run_episode(env, agent, n_steps=30)

        # Collect actions from the next 10 episodes
        post_actions: List[int] = []
        for _ in range(10):
            result = _run_episode(env, agent, n_steps=30)
            post_actions.extend(result["actions"])

        # After training, actions should NOT be uniformly random.
        # Measure concentration: the most-picked action should appear
        # much more often than 1/192 ≈ 0.5%.
        unique, counts = np.unique(post_actions, return_counts=True)
        max_frac = counts.max() / len(post_actions)

        # A random policy gives ~0.5% per action (1/192); a trained policy
        # should concentrate more. We require at least 3x the uniform rate.
        uniform_rate = 1.0 / env.n_actions
        assert max_frac > uniform_rate * 3, (
            f"Action selection should concentrate after learning, "
            f"but top action only appeared {max_frac*100:.1f}% of the time "
            f"(uniform would be {uniform_rate*100:.1f}%)"
        )

    def test_agent_state_updates(self, env: DVFSEnv) -> None:
        """Verify that the agent's internal parameters change after training."""
        agent = LinUCBAgent(
            n_actions=env.n_actions, obs_dim=env.obs_dim, alpha=1.0,
        )

        A_before = agent.A.copy()
        b_before = agent.b.copy()

        for _ in range(5):
            _run_episode(env, agent, n_steps=30)

        # At least some arms should have been updated
        A_changed = not np.allclose(agent.A, A_before)
        b_changed = not np.allclose(agent.b, b_before)

        assert A_changed, "Agent A matrices should change after training"
        assert b_changed, "Agent b vectors should change after training"

    def test_explored_arms_grow(self, env: DVFSEnv) -> None:
        """Number of explored arms should increase over time."""
        agent = LinUCBAgent(
            n_actions=env.n_actions, obs_dim=env.obs_dim, alpha=1.0,
        )

        identity = np.eye(env.obs_dim)

        def count_explored() -> int:
            return sum(
                1 for a in range(agent.n_actions)
                if not np.allclose(agent.A[a], identity)
            )

        # Before any training
        assert count_explored() == 0

        # After 5 episodes of 30 steps each (150 updates)
        for _ in range(5):
            _run_episode(env, agent, n_steps=30)

        explored = count_explored()
        assert explored >= 2, (
            f"Agent should have explored at least 2 arms, "
            f"but only explored {explored}"
        )

    def test_best_action_reward_above_random(self, env: DVFSEnv) -> None:
        """A trained agent should outperform a random policy."""
        # Train an agent with enough episodes for meaningful learning
        trained = LinUCBAgent(
            n_actions=env.n_actions, obs_dim=env.obs_dim, alpha=0.5,
        )
        for _ in range(60):
            _run_episode(env, trained, n_steps=30)

        # Evaluate trained agent (freeze learning)
        trained_rewards: List[float] = []
        for _ in range(10):
            obs, _ = env.reset()
            ep_reward = 0.0
            for _ in range(30):
                action = trained.select_action(obs)
                obs, reward, terminated, truncated, _ = env.step(action)
                ep_reward += reward
                if terminated or truncated:
                    break
            trained_rewards.append(ep_reward)

        # Run random policy
        random_rewards: List[float] = []
        rng = np.random.RandomState(99)
        for _ in range(10):
            obs, _ = env.reset()
            ep_reward = 0.0
            for _ in range(30):
                action = int(rng.randint(0, env.n_actions))
                obs, reward, terminated, truncated, _ = env.step(action)
                ep_reward += reward
                if terminated or truncated:
                    break
            random_rewards.append(ep_reward)

        trained_mean = np.mean(trained_rewards)
        random_mean = np.mean(random_rewards)

        assert trained_mean > random_mean, (
            f"Trained agent ({trained_mean:.1f}) should outperform "
            f"random policy ({random_mean:.1f})"
        )

    def test_save_load_preserves_policy(self, env: DVFSEnv, tmp_path) -> None:
        """Save/load should preserve the learned policy."""
        agent = LinUCBAgent(
            n_actions=env.n_actions, obs_dim=env.obs_dim, alpha=0.5,
        )

        # Train
        for _ in range(10):
            _run_episode(env, agent, n_steps=30)

        # Save
        model_path = tmp_path / "linucb.npz"
        agent.save(model_path)

        # Load into fresh agent
        loaded = LinUCBAgent(
            n_actions=env.n_actions, obs_dim=env.obs_dim, alpha=0.5,
        )
        loaded.load(model_path)

        # Both should select the same action for the same observation
        obs, _ = env.reset()
        assert agent.select_action(obs) == loaded.select_action(obs)
        assert np.allclose(agent.A, loaded.A)
        assert np.allclose(agent.b, loaded.b)
