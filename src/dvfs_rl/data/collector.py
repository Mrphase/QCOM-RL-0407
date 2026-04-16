"""QGTF-driven offline dataset collector (refactored from collect_qgtf_dataset.py).

This module contains the core collection logic. For CLI usage, see scripts/collect.py.
"""

from __future__ import annotations

import json
import os
import re
import sys
import subprocess
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from dvfs_rl.data.parser import validate_csv
from dvfs_rl.utils.adb import ADB
from dvfs_rl.utils.logging import get_logger

logger = get_logger("collector")

# Log parsing patterns
RECORD_BEGIN = "Record begin......"
RECORD_STOP = "Record stop......"
CONFIG_TAG = "Current_Config="
ROUND_RESULT_TAG = "Generate round test result"
MIN_FPS_TAG = "Min FPS TH "
KILL_TAG = "Kill "
COOLDOWN_TAG = "Waiting temperature back to init"

CONFIG_RE = re.compile(
    r"Current_Config=OS\((.*?)\)-GC\((.*?)\)-GS\((.*?)\)-PS\((.*?)\)-HWFPS\((.*?)\)"
)
LOG_TS_RE = re.compile(r"(\d{2}:\d{2}:\d{2}\.\d{3})")
MIN_FPS_RE = re.compile(r"Min FPS TH\s+(\d+)")


def _sanitize(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"[^0-9A-Za-z._-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "na"


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


@dataclass
class RoundConfig:
    raw_line: str = ""
    os_res: str = ""
    gc: str = ""
    gs_res: str = ""
    ps_res: str = ""
    hwfps: str = ""
    fps: str = ""
    vsync: str = ""
    perf: str = ""
    scene: str = ""
    vq: str = ""
    resolution: str = ""
    api: str = ""
    parsed_at: str = ""


@dataclass
class RoundRecord:
    round_idx: int
    log_file: str
    log_dir: str
    log_folder: str
    game_name: str = ""
    device_name: str = ""
    serial: str = ""
    config: Dict = field(default_factory=dict)
    action_id: int = 0
    action_seq_idx: int = 0
    action_cycle: int = 0
    dcvs_params: Dict = field(default_factory=dict)
    dcvs_verify: Dict = field(default_factory=dict)
    dcvs_apply_ok: bool = False
    begin_line: str = ""
    begin_ts: str = ""
    stop_line: str = ""
    stop_ts: str = ""
    result_generated: bool = False
    min_fps_threshold: Optional[int] = None
    kill_line: str = ""
    cooldown_seen: bool = False
    bin_file: Optional[str] = None
    csv_file: Optional[str] = None
    validation: Dict = field(default_factory=dict)
    collector_status_line: str = ""
    status: str = "pending"


class DeviceCollector:
    """Manages on-device data collection via node_dataset_sample."""

    def __init__(self, adb: ADB, out_dir: Path, device_bin_dir: str = "/data/local/tmp"):
        self.adb = adb
        self.out_dir = out_dir
        self.device_bin_dir = device_bin_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def setup_device(self) -> None:
        logger.info("Preparing device...")
        self.adb.root()
        time.sleep(2)
        self.adb.wait_for_device()
        self.adb.shell("setenforce 0")
        self.adb.shell("setprop debug.gui.fencemonitor_socket 1")
        self.adb.shell("setprop debug.gui.fencemonitor_log 1")
        self.adb.shell("pkill -9 node_dataset_sample")
        time.sleep(1)
        logger.info("Device ready")

    def start_collection(self, prefix: str = "node_dataset") -> None:
        self.adb.shell("pkill -9 node_dataset_sample")
        time.sleep(0.5)
        self.adb.shell(f"rm -f {self.device_bin_dir}/*-RL.bin")
        cmd = (
            f"sh -c '"
            f"FT_RL_ENABLE_FILE=1 FT_RL_ENABLE_SOCKET=0 "
            f"FT_RL_FILE_PREFIX={prefix} FT_NODE_COLLECTOR_MS=5 "
            f"FT_RL_BATCH=1 "
            f"nohup /data/local/tmp/node_dataset_sample "
            f">/dev/null 2>&1 &'"
        )
        self.adb.shell(cmd)
        time.sleep(3)
        ps_out = self.adb.shell("pidof node_dataset_sample")
        pids = ps_out.split() if ps_out else []
        if not pids:
            raise RuntimeError("node_dataset_sample failed to start")
        logger.info(f"node_dataset_sample started (pid={pids[-1]})")

    def stop_collection(self) -> str:
        status = self.adb.shell(
            f"grep STATUS {self.device_bin_dir}/dvfs_controller.log | tail -1"
        )
        self.adb.shell("pkill -9 node_dataset_sample")
        time.sleep(1)
        logger.info("node_dataset_sample stopped")
        return status.strip()

    def pull_bin(self, prefix: str, local_stem: str) -> Optional[Path]:
        device_bin = self.adb.shell(
            f"ls -t {self.device_bin_dir}/{prefix}*-RL.bin 2>/dev/null | head -1"
        )
        if not device_bin:
            logger.warning("No -RL.bin found on device")
            return None

        local_path = self.out_dir / f"{local_stem}-{_now_tag()}-RL.bin"
        self.adb.pull(device_bin.strip(), str(local_path))

        if local_path.exists() and local_path.stat().st_size > 64:
            logger.info(f"Pulled {local_path.name} ({local_path.stat().st_size} bytes)")
            return local_path
        logger.warning("Bin file missing or empty after pull")
        return None

    def parse_bin(self, bin_path: Path, rl_parse_script: Path, warmup_s: int = 5) -> Tuple[Path, Dict]:
        csv_path = Path(str(bin_path).replace("-RL.bin", "-RL.csv"))
        cmd = [
            sys.executable, str(rl_parse_script),
            str(bin_path), "--csv", str(csv_path),
            "--warmup-discard", str(warmup_s),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            return csv_path, {"valid": False, "error": result.stderr.strip()}
        if not csv_path.exists():
            return csv_path, {"valid": False, "error": "csv not created"}
        return csv_path, validate_csv(csv_path)


class QGTFCollector:
    """Watches QGTF logs and orchestrates per-round data collection.

    This is the main entry point for data collection. Equivalent to the
    original collect_qgtf_dataset.py but modularised.
    """

    def __init__(
        self,
        out_dir: Path,
        config_path: Optional[Path] = None,
        device_serial: str = "",
    ):
        if config_path and config_path.exists():
            with open(config_path, "r") as f:
                cfg = yaml.safe_load(f)
        else:
            cfg = {}

        self.qgtf_log_root = Path(cfg.get("qgtf_log_root", r"D:\D_Code_2\QGTF-client\QGTF_Client\QGTF_Client\log"))
        self.rl_parse_script = Path(cfg.get("rl_parse_script", ""))
        self.warmup_s = cfg.get("warmup_discard_s", 5)
        self.poll_interval = cfg.get("poll_interval_s", 0.2)
        self.idle_timeout = cfg.get("idle_timeout_s", 300)
        self.prefix = cfg.get("device_prefix", "node_dataset")

        adb = ADB(serial=device_serial)
        self.device = DeviceCollector(adb=adb, out_dir=out_dir)
        self.out_dir = out_dir
        self.results: List[RoundRecord] = []

    def save_manifest(self) -> None:
        manifest_path = self.out_dir / "qgtf_collection_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as fp:
            json.dump(
                {
                    "qgtf_log_root": str(self.qgtf_log_root),
                    "warmup_discard_s": self.warmup_s,
                    "results": [asdict(r) for r in self.results],
                },
                fp, indent=2, ensure_ascii=False,
            )
