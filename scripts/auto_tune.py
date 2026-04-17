"""CLI: Online auto-tuning loop for GPU DVFS parameters.

Runs a timed episode on a live device, periodically reading metrics
and applying agent-selected DCVS actions through DVFSEnv.
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from dvfs_rl.agents.base import BaseAgent
from dvfs_rl.env.dvfs_env import DVFSEnv
from dvfs_rl.safety.guardrail import SafetyGuardrail
from dvfs_rl.utils.logging import get_logger

logger = get_logger("auto_tune")


def _build_agent(name: str, n_actions: int, obs_dim: int) -> BaseAgent:
    """Instantiate an agent by CLI name."""
    name = name.lower()
    if name in ("cql", "bcq"):
        from dvfs_rl.agents.d3rlpy_agent import D3RLPYAgent

        return D3RLPYAgent(n_actions=n_actions, obs_dim=obs_dim, algo=name)
    if name == "linucb":
        from dvfs_rl.agents.bandit_agent import LinUCBAgent

        return LinUCBAgent(n_actions=n_actions, obs_dim=obs_dim)
    if name == "qtable":
        from dvfs_rl.agents.bandit_agent import EpsilonGreedyQTableAgent

        return EpsilonGreedyQTableAgent(n_actions=n_actions, obs_dim=obs_dim)
    raise ValueError(f"Unknown agent type: {name!r}. Choose from cql/bcq/linucb/qtable")


def run_episode(
    env: DVFSEnv,
    agent: BaseAgent,
    guardrail: Optional[SafetyGuardrail],
    episode_duration: float,
    action_interval: float,
    monitor_interval: float,
) -> List[Dict[str, Any]]:
    """Execute one auto-tuning episode on a live device.

    Returns a list of per-second metric records.
    """
    obs, _ = env.reset()
    history: List[Dict[str, Any]] = []

    window_obs: List[np.ndarray] = []
    current_action_id: Optional[int] = None
    current_params: Dict[str, int] = {}

    episode_start = time.monotonic()
    last_action_time = episode_start
    action_count = 0

    logger.info(
        "Episode started  duration=%.0fs  action_interval=%.0fs  monitor_interval=%.1fs",
        episode_duration, action_interval, monitor_interval,
    )

    while True:
        elapsed = time.monotonic() - episode_start
        if elapsed >= episode_duration:
            break

        window_obs.append(obs.copy())

        info_snapshot = _extract_info_from_obs(obs, env)
        record: Dict[str, Any] = {
            "timestamp": round(elapsed, 2),
            "fps": info_snapshot["fps"],
            "gpu_freq_mhz": info_snapshot["gpu_freq_mhz"],
            "gpu_power_mw": info_snapshot["gpu_power_mw"],
            "gpu_busy_pct": info_snapshot["gpu_busy_pct"],
            "action_id": current_action_id,
            **current_params,
        }
        history.append(record)

        logger.info(
            "[%6.1fs] FPS=%.1f  GPU=%4.0fMHz  Busy=%.1f%%  Power=%.0fmW",
            elapsed,
            info_snapshot["fps"],
            info_snapshot["gpu_freq_mhz"],
            info_snapshot["gpu_busy_pct"],
            info_snapshot["gpu_power_mw"],
        )

        time_since_action = time.monotonic() - last_action_time
        if time_since_action >= action_interval:
            avg_obs = (
                np.mean(window_obs, axis=0).astype(np.float32)
                if window_obs
                else obs
            )

            proposed = agent.select_action(avg_obs)
            action_id = (
                guardrail.filter(proposed, avg_obs)
                if guardrail is not None
                else proposed
            )

            obs, reward, terminated, truncated, step_info = env.step(action_id)

            current_action_id = action_id
            current_params = step_info.get("action_params", {})
            action_count += 1

            logger.info(
                "[ACTION #%d] id=%d  reward=%.3f  params=%s",
                action_count, action_id, reward, current_params,
            )

            agent.update_online(avg_obs, action_id, reward, obs, terminated)

            window_obs = []
            last_action_time = time.monotonic()

            if terminated:
                logger.warning("Environment signalled termination at %.1fs", elapsed)
                break
        else:
            time.sleep(monitor_interval)

    logger.info(
        "Episode finished  actions=%d  duration=%.1fs",
        action_count, time.monotonic() - episode_start,
    )
    return history


def _extract_info_from_obs(obs: np.ndarray, env: DVFSEnv) -> Dict[str, float]:
    """Derive human-readable metrics from the raw observation vector."""
    cols = env.state_space.columns
    vals = {c: float(obs[i]) for i, c in enumerate(cols)}
    actual_dur_ms = vals.get("actual_dur_ms", 0.0)
    fps = (1000.0 / actual_dur_ms) if actual_dur_ms > 0 else 0.0
    return {
        "fps": fps,
        "gpu_freq_mhz": vals.get("gpu_freq_hz", 0.0) / 1_000_000,
        "gpu_power_mw": vals.get("gpu_power_mw", 0.0),
        "gpu_busy_pct": vals.get("gpu_usage_pct", 0.0),
    }


def save_history(history: List[Dict[str, Any]], out_dir: Path) -> Path:
    """Write episode history to a timestamped CSV file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"auto_tune_{ts}.csv"
    if not history:
        logger.warning("No history records to save")
        return path
    fieldnames = list(dict.fromkeys(k for row in history for k in row))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    logger.info("Saved %d records to %s", len(history), path)
    return path


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Online auto-tuning loop for GPU DVFS parameters",
    )
    parser.add_argument(
        "--agent",
        type=str,
        choices=["cql", "bcq", "linucb", "qtable"],
        default="linucb",
        help="Agent type (default: linucb)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to a saved model checkpoint",
    )
    parser.add_argument(
        "--episode-duration",
        type=float,
        default=140.0,
        help="Episode length in seconds (default: 140)",
    )
    parser.add_argument(
        "--action-interval",
        type=float,
        default=10.0,
        help="Seconds between DCVS parameter adjustments (default: 10)",
    )
    parser.add_argument(
        "--monitor-interval",
        type=float,
        default=1.0,
        help="Seconds between metric reads (default: 1)",
    )
    parser.add_argument(
        "--serial",
        type=str,
        default="",
        help="ADB device serial",
    )
    parser.add_argument(
        "--use-guardrail",
        action="store_true",
        help="Enable safety guardrail filtering",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory for episode CSV output (default: data/raw)",
    )
    parser.add_argument(
        "--adb-binary",
        type=str,
        default="adb",
        help="Path to adb executable (default: adb)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    env = DVFSEnv(
        backend="device",
        serial=args.serial,
        adb_binary=args.adb_binary,
        sample_window_s=0.0,
        warmup_s=0.0,
    )

    agent = _build_agent(args.agent, env.n_actions, env.obs_dim)
    if args.model is not None:
        logger.info("Loading model from %s", args.model)
        agent.load(args.model)

    guardrail: Optional[SafetyGuardrail] = None
    if args.use_guardrail:
        guardrail = SafetyGuardrail(action_space=env.dvfs_action_space)
        logger.info("Safety guardrail enabled")

    print(f"Auto-tune: agent={args.agent}  duration={args.episode_duration}s")
    print(f"           action_interval={args.action_interval}s  monitor_interval={args.monitor_interval}s")
    serial_display = args.serial or "(default)"
    print(f"           serial={serial_display}  guardrail={args.use_guardrail}")

    history = run_episode(
        env=env,
        agent=agent,
        guardrail=guardrail,
        episode_duration=args.episode_duration,
        action_interval=args.action_interval,
        monitor_interval=args.monitor_interval,
    )

    csv_path = save_history(history, args.output_dir)
    print(f"Episode complete: {len(history)} records saved to {csv_path}")

    env.close()


if __name__ == "__main__":
    main()
