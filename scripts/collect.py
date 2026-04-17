"""CLI: Collect data from live Android device."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect DVFS data from Android device")
    parser.add_argument("--config", type=Path, default=Path("configs/collection.yaml"),
                        help="Path to collection YAML config")
    parser.add_argument("--n-rounds", type=int, default=0,
                        help="Number of data collection rounds (0 = unlimited)")
    parser.add_argument("--idle-timeout", type=float, default=0,
                        help="Override idle timeout in seconds (0 = use config)")
    parser.add_argument("--read-existing", action="store_true",
                        help="Read log from beginning instead of tailing")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"),
                        help="Directory for collected data")
    parser.add_argument("--serial", type=str, default="",
                        help="ADB device serial")
    args = parser.parse_args()

    from dvfs_rl.data.collector import QGTFCollector

    collector = QGTFCollector(
        out_dir=args.output_dir,
        config_path=args.config,
        device_serial=args.serial,
    )

    print(f"Starting collection (max_rounds={args.n_rounds}, idle_timeout={args.idle_timeout}s)")
    print(f"Output: {args.output_dir}")

    results = collector.run_collection(
        n_rounds=args.n_rounds,
        idle_timeout_s=args.idle_timeout,
        read_existing=args.read_existing,
    )

    ok = sum(1 for r in results if r.status == "ok")
    print(f"Done: {ok}/{len(results)} rounds collected successfully")


if __name__ == "__main__":
    main()
