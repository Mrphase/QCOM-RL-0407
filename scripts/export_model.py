"""CLI: Export a trained d3rlpy model for device deployment."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained model for deployment")
    parser.add_argument("--algo", type=str, required=True, choices=["cql", "bcq", "dqn", "double_dqn", "sac"])
    parser.add_argument("--model", type=Path, required=True, help="Path to saved d3rlpy model")
    parser.add_argument("--format", type=str, default="onnx", choices=["onnx", "torchscript"])
    parser.add_argument("--obs-dim", type=int, default=18)
    parser.add_argument("--out", type=Path, default=None, help="Output file path")
    args = parser.parse_args()

    from dvfs_rl.agents.d3rlpy_agent import D3RLPYAgent

    agent = D3RLPYAgent(n_actions=192, obs_dim=args.obs_dim, algo=args.algo)
    agent.load(args.model)

    out_path = args.out or args.model.parent / f"{args.algo}_model.{args.format}"

    if args.format == "onnx":
        try:
            import torch
            import numpy as np
            # d3rlpy 2.x: save_policy exports ONNX
            agent._algo.save_policy(str(out_path))
            print(f"Exported ONNX model to {out_path}")
        except Exception as e:
            print(f"ONNX export failed: {e}")
            print("Ensure d3rlpy and onnx are installed.")
    elif args.format == "torchscript":
        try:
            agent._algo.save_policy(str(out_path))
            print(f"Exported TorchScript model to {out_path}")
        except Exception as e:
            print(f"TorchScript export failed: {e}")


if __name__ == "__main__":
    main()
