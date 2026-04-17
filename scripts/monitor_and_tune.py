"""CLI: Unified log-monitor -> auto-tune closed loop.

Watches QGTF logs for game sessions (Record begin / Record stop) and
automatically runs a DVFSEnv tuning episode while the game is active.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from dvfs_rl.agents.base import BaseAgent
from dvfs_rl.env.dvfs_env import DVFSEnv
from dvfs_rl.safety.guardrail import SafetyGuardrail
from dvfs_rl.utils.logging import get_logger
from scripts.auto_tune import _build_agent, _extract_info_from_obs, save_history

logger = get_logger("monitor_and_tune")

RECORD_BEGIN = "Record begin......"
RECORD_STOP = "Record stop......"


def find_latest_log_file(qgtf_log_root: Path) -> Optional[Path]:
    """Return the newest 00log.txt under *qgtf_log_root*."""
    if not qgtf_log_root.exists():
        return None
    candidates = [
        p for p in qgtf_log_root.glob("*/00log.txt") if p.is_file()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: (p.stat().st_mtime, p.stat().st_ctime))


def open_log_tail(path: Path) -> Any:
    """Open *path* for reading and seek to the end."""
    fp = path.open("r", encoding="utf-8", errors="ignore")
    fp.seek(0, os.SEEK_END)
    return fp


def run_tuning_episode(
    env: DVFSEnv,
    agent: BaseAgent,
    guardrail: Optional[SafetyGuardrail],
    log_fp: Any,
    action_interval: float,
    monitor_interval: float,
) -> List[Dict[str, Any]]:
    """Run a tuning episode until Record stop appears in the log.

    The loop reads new log lines each tick.  If a Record stop line is
    found the episode ends immediately.  Otherwise the agent selects
    actions at *action_interval* cadence while metrics are sampled every
    *monitor_interval*.

    Returns the per-tick metric history.
    """
    obs, _ = env.reset()
    history: List[Dict[str, Any]] = []
    window_obs: List[np.ndarray] = []
    current_action_id: Optional[int] = None
    current_params: Dict[str, int] = {}

    episode_start = time.monotonic()
    last_action_time = episode_start
    action_count = 0

    logger.info("Tuning episode started")

    while True:
        for line in _drain_lines(log_fp):
            if RECORD_STOP in line:
                logger.info("Record stop detected - ending episode")
                return history

        elapsed = time.monotonic() - episode_start
        window_obs.append(obs.copy())

        info_snap = _extract_info_from_obs(obs, env)
        record: Dict[str, Any] = {
            "timestamp": round(elapsed, 2),
            "fps": info_snap["fps"],
            "gpu_freq_mhz": info_snap["gpu_freq_mhz"],
            "gpu_power_mw": info_snap["gpu_power_mw"],
            "gpu_busy_pct": info_snap["gpu_busy_pct"],
            "action_id": current_action_id,
            **current_params,
        }
        history.append(record)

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
                "[ACTION #%d] id=%d reward=%.3f params=%s",
                action_count, action_id, reward, current_params,
            )
            agent.update_online(avg_obs, action_id, reward, obs, terminated)
            window_obs = []
            last_action_time = time.monotonic()

            if terminated:
                logger.warning("Env terminated at %.1fs", elapsed)
                return history
        else:
            time.sleep(monitor_interval)


def _drain_lines(fp: Any) -> List[str]:
    """Read all currently available lines from *fp* without blocking."""
    lines: List[str] = []
    while True:
        line = fp.readline()
        if not line:
            break
        lines.append(line)
    return lines


def monitor_loop(
    qgtf_log_root: Path,
    agent: BaseAgent,
    env: DVFSEnv,
    guardrail: Optional[SafetyGuardrail],
    output_dir: Path,
    action_interval: float = 10.0,
    monitor_interval: float = 1.0,
    poll_interval: float = 0.5,
    idle_timeout: float = 300.0,
) -> List[Path]:
    """Main closed loop: watch logs, detect games, tune, save.

    Returns a list of CSV paths for each completed episode.
    """
    saved_csvs: List[Path] = []
    current_log_path: Optional[Path] = None
    log_fp: Any = None
    last_activity = time.monotonic()

    logger.info("Monitoring QGTF logs under %s", qgtf_log_root)

    while True:
        latest = find_latest_log_file(qgtf_log_root)
        if latest is not None and latest != current_log_path:
            if log_fp is not None:
                log_fp.close()
            log_fp = open_log_tail(latest)
            current_log_path = latest
            last_activity = time.monotonic()
            logger.info("Tailing %s", latest)

        if log_fp is None:
            if time.monotonic() - last_activity > idle_timeout:
                logger.warning("Idle timeout (%.0fs) - exiting", idle_timeout)
                break
            time.sleep(poll_interval)
            continue

        found_begin = False
        for line in _drain_lines(log_fp):
            last_activity = time.monotonic()
            if RECORD_BEGIN in line:
                found_begin = True
                break

        if not found_begin:
            if time.monotonic() - last_activity > idle_timeout:
                logger.warning("Idle timeout (%.0fs) - exiting", idle_timeout)
                break
            time.sleep(poll_interval)
            continue

        logger.info("Game session detected - starting tuning")
        history = run_tuning_episode(
            env=env,
            agent=agent,
            guardrail=guardrail,
            log_fp=log_fp,
            action_interval=action_interval,
            monitor_interval=monitor_interval,
        )
        csv_path = save_history(history, output_dir)
        saved_csvs.append(csv_path)
        logger.info("Episode saved: %s (%d records)", csv_path, len(history))
        last_activity = time.monotonic()

    if log_fp is not None:
        log_fp.close()
    return saved_csvs


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Monitor QGTF logs and auto-tune GPU DVFS parameters",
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
        "--qgtf-log-root",
        type=Path,
        default=Path(r"D:\D_Code_2\QGTF-client\QGTF_Client\QGTF_Client\log"),
        help="Root directory for QGTF log folders",
    )
    parser.add_argument(
        "--action-interval",
        type=float,
        default=10.0,
        help="Seconds between DCVS adjustments (default: 10)",
    )
    parser.add_argument(
        "--monitor-interval",
        type=float,
        default=1.0,
        help="Seconds between metric reads (default: 1)",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=300.0,
        help="Exit after this many seconds with no log activity (default: 300)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory for episode CSV output (default: data/raw)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    env = DVFSEnv(
        backend="device",
        serial=args.serial,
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

    print(f"Monitor & Tune: agent={args.agent}  serial={args.serial or '(default)'}")
    print(f"  log_root={args.qgtf_log_root}  guardrail={args.use_guardrail}")
    print(f"  action_interval={args.action_interval}s  monitor_interval={args.monitor_interval}s")

    csvs = monitor_loop(
        qgtf_log_root=args.qgtf_log_root,
        agent=agent,
        env=env,
        guardrail=guardrail,
        output_dir=args.output_dir,
        action_interval=args.action_interval,
        monitor_interval=args.monitor_interval,
        idle_timeout=args.idle_timeout,
    )

    print(f"Done - {len(csvs)} episode(s) saved.")
    for csv_path in csvs:
        print(f"  {csv_path}")

    env.close()


if __name__ == "__main__":
    main()
