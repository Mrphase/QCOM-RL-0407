"""CLI: Bin-based online RL tuning loop.

Each iteration:
  1. Apply DCVS params  2. Start node_dataset_sample (bin collection)
  3. Wait segment_duration  4. Stop, pull .bin, parse → .csv
  5. Extract 18-D observation + reward from CSV  6. Update LinUCB
  7. Select next action  8. Repeat
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from dvfs_rl.agents.bandit_agent import LinUCBAgent
from dvfs_rl.agents.base import BaseAgent
from dvfs_rl.data.collector import DeviceCollector
from dvfs_rl.data.parser import load_csv
from dvfs_rl.data.postprocess import enrich_csv
from dvfs_rl.data.reward import RewardCalculator
from dvfs_rl.safety.guardrail import SafetyGuardrail
from dvfs_rl.utils.adb import ADB
from dvfs_rl.utils.action_space import ActionSpace
from dvfs_rl.utils.logging import get_logger
from dvfs_rl.utils.state_space import StateSpace

logger = get_logger("auto_tune_bin")


# ── Agent factory ────────────────────────────────────────────────

def _build_agent(name: str, n_actions: int, obs_dim: int) -> BaseAgent:
    name = name.lower()
    if name == "linucb":
        return LinUCBAgent(n_actions=n_actions, obs_dim=obs_dim, alpha=1.0)
    if name == "qtable":
        from dvfs_rl.agents.bandit_agent import EpsilonGreedyQTableAgent
        return EpsilonGreedyQTableAgent(n_actions=n_actions, obs_dim=obs_dim)
    raise ValueError(f"Unknown agent: {name!r}")


# ── CSV → observation + reward ───────────────────────────────────

def extract_obs_reward(
    csv_path: Path,
    state_space: StateSpace,
    reward_calc: RewardCalculator,
) -> Dict[str, Any]:
    """Parse a frame-level CSV, enrich it, return aggregated obs, reward, and stats.

    Post-processing fills:
      - gpu_power_mw / cpu_power_mw from energy counters (sliding window)
      - actual_dur_ms from frame_ts_ns deltas (for frames with 0 duration)
      - gpu_jank_rate from JankInfo.h bitmask analysis
    """
    rows = load_csv(csv_path)
    if not rows:
        return {"valid": False, "error": "empty csv"}

    rows = enrich_csv(rows)

    # Observation: use all frames (now enriched with power + duration)
    obs_list = [state_space.extract(row) for row in rows]
    avg_obs = np.mean(obs_list, axis=0).astype(np.float32)
    norm_obs = state_space.normalize_minmax(avg_obs)

    # Reward: all frames now have actual_dur_ms after enrichment
    rewards = [reward_calc.compute_from_row(r) for r in rows]
    mean_reward = float(np.mean(rewards))

    fps_vals = []
    for r in rows:
        dur = _safe_float(r.get("actual_dur_ms"))
        if dur > 0:
            fps_vals.append(1000.0 / dur)
    mean_fps = float(np.mean(fps_vals)) if fps_vals else 0.0

    freq_vals = [_safe_float(r.get("gpu_freq_hz")) / 1e6 for r in rows]
    power_vals = [_safe_float(r.get("gpu_power_mw")) for r in rows]

    return {
        "valid": True,
        "avg_obs": avg_obs,
        "norm_obs": norm_obs,
        "mean_reward": mean_reward,
        "mean_fps": mean_fps,
        "mean_gpu_freq_mhz": float(np.mean(freq_vals)),
        "mean_gpu_power_mw": float(np.mean(power_vals)),
        "n_frames": len(rows),
    }


def _safe_float(val: object) -> float:
    try:
        return float(val) if val not in (None, "") else 0.0
    except (ValueError, TypeError):
        return 0.0


# ── Main loop ────────────────────────────────────────────────────

def run_bin_tuning(
    adb: ADB,
    collector: DeviceCollector,
    action_space: ActionSpace,
    state_space: StateSpace,
    reward_calc: RewardCalculator,
    agent: BaseAgent,
    guardrail: Optional[SafetyGuardrail],
    n_iters: int,
    segment_duration: float,
    settle_time: float,
    warmup_discard_s: int,
    output_dir: Path,
) -> List[Dict[str, Any]]:
    """Run the bin-based online RL tuning loop."""
    records: List[Dict[str, Any]] = []
    prev_obs: Optional[np.ndarray] = None
    current_action_id = 72  # known safe baseline: fsd=10, pd=90, pu=85, sf=0

    for it in range(n_iters):
        action = action_space[current_action_id]

        # 1. Apply DCVS params
        ok = adb.write_dcvs_params(
            first_step_down=action.first_step_down,
            penalty_down=action.penalty_down,
            penalty_up=action.penalty_up,
            strict_frame=action.strict_frame,
        )
        logger.info(
            "[iter %d] action=%d  params=%s  write_ok=%s",
            it, current_action_id, action.to_dict(), ok,
        )
        time.sleep(settle_time)

        # 2. Collect bin data
        stem = f"iter{it:03d}_a{current_action_id:03d}"
        bin_path, csv_path, validation = collector.collect_episode_segment(
            prefix="node_dataset",
            duration_s=segment_duration,
            local_stem=stem,
            warmup_s=warmup_discard_s,
        )

        if csv_path is None or not csv_path.exists():
            logger.warning(
                "[iter %d] SKIP — no CSV: %s", it, validation.get("error", "?")
            )
            records.append({
                "iteration": it, "action_id": current_action_id,
                "status": "skip", "error": validation.get("error", "no csv"),
            })
            continue

        if not validation.get("valid"):
            logger.info("[iter %d] CSV validation warnings: %s", it, validation.get("warnings", []))

        # 3. Extract observation + reward from CSV
        result = extract_obs_reward(csv_path, state_space, reward_calc)
        if not result["valid"]:
            logger.warning("[iter %d] SKIP — obs extraction failed", it)
            continue

        norm_obs = result["norm_obs"]
        mean_reward = result["mean_reward"]

        # 4. Update agent
        if prev_obs is not None:
            agent.update_online(prev_obs, current_action_id, mean_reward, norm_obs, False)

        # 5. Select next action
        proposed = agent.select_action(norm_obs)
        next_action_id = guardrail.filter(proposed, norm_obs) if guardrail else proposed

        logger.info(
            "[iter %d] fps=%.1f  freq=%.0fMHz  power=%.0fmW  reward=%.3f  "
            "frames=%d  next_action=%d",
            it, result["mean_fps"], result["mean_gpu_freq_mhz"],
            result["mean_gpu_power_mw"], mean_reward,
            result["n_frames"], next_action_id,
        )

        records.append({
            "iteration": it,
            "action_id": current_action_id,
            "dcvs_params": action.to_dict(),
            "mean_fps": result["mean_fps"],
            "mean_gpu_freq_mhz": result["mean_gpu_freq_mhz"],
            "mean_gpu_power_mw": result["mean_gpu_power_mw"],
            "mean_reward": mean_reward,
            "n_frames": result["n_frames"],
            "bin_file": str(bin_path) if bin_path else None,
            "csv_file": str(csv_path) if csv_path else None,
            "next_action_id": next_action_id,
            "status": "ok",
        })

        prev_obs = norm_obs
        current_action_id = next_action_id

    return records


# ── Output helpers ───────────────────────────────────────────────

def save_session(records: List[Dict], output_dir: Path) -> Path:
    ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"session_{ts}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, default=str)
    logger.info("Session saved to %s", path)
    return path


def save_reward_trend(records: List[Dict], output_dir: Path) -> Path:
    ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"reward_trend_{ts}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "action_id", "mean_fps", "mean_reward"])
        for r in records:
            if r.get("status") == "ok":
                writer.writerow([
                    r["iteration"], r["action_id"],
                    f'{r["mean_fps"]:.2f}', f'{r["mean_reward"]:.3f}',
                ])
    return path


def print_reward_trend(records: List[Dict]) -> None:
    ok = [r for r in records if r.get("status") == "ok"]
    if not ok:
        print("No successful iterations.")
        return

    rewards = [r["mean_reward"] for r in ok]
    max_r = max(rewards) if rewards else 1
    min_r = min(rewards) if rewards else 0
    span = max_r - min_r if max_r != min_r else 1.0

    print("\n=== Reward Trend ===")
    for r in ok:
        bar_len = int(20 * (r["mean_reward"] - min_r) / span) + 1
        bar = "*" * bar_len
        print(
            f"  iter {r['iteration']:2d}: action={r['action_id']:3d}  "
            f"fps={r['mean_fps']:5.1f}  reward={r['mean_reward']:8.3f}  {bar}"
        )

    mid = len(ok) // 2
    if mid > 0:
        first_half = np.mean([r["mean_reward"] for r in ok[:mid]])
        second_half = np.mean([r["mean_reward"] for r in ok[mid:]])
        pct = ((second_half - first_half) / abs(first_half) * 100) if first_half != 0 else 0
        print(f"\n  First half mean:  {first_half:.3f}")
        print(f"  Second half mean: {second_half:.3f}")
        print(f"  Change: {pct:+.1f}%")


# ── CLI ──────────────────────────────────────────────────────────

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bin-based online RL tuning loop")
    p.add_argument("--agent", default="linucb", choices=["linucb", "qtable"])
    p.add_argument("--serial", default="")
    p.add_argument("--adb-binary", default="adb")
    p.add_argument("--n-iters", type=int, default=20)
    p.add_argument("--segment-duration", type=float, default=15.0)
    p.add_argument("--settle-time", type=float, default=2.0)
    p.add_argument("--warmup-discard-s", type=int, default=5)
    p.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--rl-parse-script", type=str, default=None,
                   help="Path to rl_parse.py (default: from collection.yaml)")
    p.add_argument("--python-exe", type=str, default=None,
                   help="Python exe for calling rl_parse.py")
    p.add_argument("--use-guardrail", action="store_true")
    p.add_argument("--model", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    # Load rl_parse_script from config if not provided
    rl_parse_script = args.rl_parse_script
    if rl_parse_script is None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "collection.yaml"
        if cfg_path.exists():
            with open(cfg_path, "r") as f:
                cfg = yaml.safe_load(f)
            rl_parse_script = cfg.get("rl_parse_script", "")
    rl_parse_script = Path(rl_parse_script) if rl_parse_script else None

    adb = ADB(serial=args.serial, binary=args.adb_binary)
    action_space = ActionSpace()
    state_space = StateSpace()
    reward_calc = RewardCalculator()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    collector = DeviceCollector(
        adb=adb,
        out_dir=output_dir,
        python_exe=args.python_exe,
        rl_parse_script=rl_parse_script,
    )
    collector.setup_device()

    agent = _build_agent(args.agent, len(action_space), state_space.dim)
    if args.model is not None:
        agent.load(args.model)

    guardrail = SafetyGuardrail(action_space=action_space) if args.use_guardrail else None

    print(f"Bin-tuning: agent={args.agent}  iters={args.n_iters}  segment={args.segment_duration}s")
    print(f"            serial={args.serial or '(default)'}  guardrail={args.use_guardrail}")

    records = run_bin_tuning(
        adb=adb,
        collector=collector,
        action_space=action_space,
        state_space=state_space,
        reward_calc=reward_calc,
        agent=agent,
        guardrail=guardrail,
        n_iters=args.n_iters,
        segment_duration=args.segment_duration,
        settle_time=args.settle_time,
        warmup_discard_s=args.warmup_discard_s,
        output_dir=output_dir,
    )

    save_session(records, output_dir)
    save_reward_trend(records, output_dir)
    agent.save(output_dir / "agent_checkpoint.npz")

    print_reward_trend(records)

    # Reset DCVS to defaults
    adb.write_dcvs_params(first_step_down=3, penalty_down=95, penalty_up=98, strict_frame=-1)
    print("Done. DCVS reset to defaults.")


if __name__ == "__main__":
    main()
