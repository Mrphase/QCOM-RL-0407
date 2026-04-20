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

    def __init__(
        self,
        adb: ADB,
        out_dir: Path,
        device_bin_dir: str = "/data/local/tmp",
        python_exe: Optional[str] = None,
        rl_parse_script: Optional[Path] = None,
    ):
        self.adb = adb
        self.out_dir = out_dir
        self.device_bin_dir = device_bin_dir
        self.python_exe = python_exe or sys.executable
        self.rl_parse_script = rl_parse_script
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def _kill_collector(self) -> None:
        """Reliably kill all node_dataset_sample processes."""
        self.adb.shell("kill -9 $(pidof node_dataset_sample) 2>/dev/null")
        time.sleep(0.5)
        # Verify killed
        pids = self.adb.shell("pidof node_dataset_sample")
        if pids.strip():
            # Retry with broader kill
            for pid in pids.strip().split():
                self.adb.shell(f"kill -9 {pid}")
            time.sleep(0.5)

    def setup_device(self) -> None:
        logger.info("Preparing device...")
        self.adb.root()
        time.sleep(2)
        self.adb.wait_for_device()
        self.adb.shell("setenforce 0")
        self.adb.shell("setprop debug.gui.fencemonitor_socket 1")
        self.adb.shell("setprop debug.gui.fencemonitor_log 1")
        self._kill_collector()
        logger.info("Device ready")

    def start_collection(self, prefix: str = "node_dataset") -> None:
        self._kill_collector()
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
        self._kill_collector()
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

    def parse_bin(self, bin_path: Path, rl_parse_script: Optional[Path] = None, warmup_s: int = 5) -> Tuple[Path, Dict]:
        script = rl_parse_script or self.rl_parse_script
        if script is None:
            return bin_path, {"valid": False, "error": "no rl_parse_script configured"}
        csv_path = Path(str(bin_path).replace("-RL.bin", "-RL.csv"))
        cmd = [
            self.python_exe, str(script),
            str(bin_path), "--csv", str(csv_path),
            "--warmup-discard", str(warmup_s),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            return csv_path, {"valid": False, "error": result.stderr.strip()}
        if not csv_path.exists():
            return csv_path, {"valid": False, "error": "csv not created"}
        return csv_path, validate_csv(csv_path)

    def collect_episode_segment(
        self,
        prefix: str = "node_dataset",
        duration_s: float = 15.0,
        local_stem: str = "segment",
        warmup_s: int = 5,
    ) -> Tuple[Optional[Path], Optional[Path], Dict]:
        """Start collection, wait, stop, pull bin, parse to csv.

        Returns (bin_path, csv_path, validation_dict).
        """
        try:
            self.start_collection(prefix)
        except RuntimeError as exc:
            logger.error("Failed to start collection: %s", exc)
            return None, None, {"valid": False, "error": str(exc)}

        time.sleep(duration_s)
        self.stop_collection()
        time.sleep(2)  # allow bin file to flush to storage

        bin_path = self.pull_bin(prefix, local_stem)
        if bin_path is None:
            return None, None, {"valid": False, "error": "no bin pulled"}

        csv_path, validation = self.parse_bin(bin_path, warmup_s=warmup_s)
        return bin_path, csv_path, validation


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
        self.round_idx: int = 0
        self.current_round: Optional[RoundRecord] = None
        self.current_config: RoundConfig = RoundConfig()
        self.current_log_file: Optional[Path] = None
        self.current_fp = None
        self.last_line_time: float = time.time()
        self.max_rounds: int = cfg.get("max_rounds", 0)
        self.read_existing: bool = cfg.get("read_existing", False)
        self._attached_once: bool = False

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

    def find_latest_log_file(self) -> Optional[Path]:
        if not self.qgtf_log_root.exists():
            return None

        candidates = [path for path in self.qgtf_log_root.glob("*/00log.txt") if path.is_file()]
        if not candidates:
            return None

        return max(candidates, key=lambda path: (path.stat().st_mtime, path.stat().st_ctime))

    def switch_log_if_needed(self) -> None:
        """Detect a newer QGTF 00log.txt and open it for tailing."""
        latest = self.find_latest_log_file()
        if latest is None:
            return
        if self.current_log_file == latest and self.current_fp is not None:
            return

        if self.current_fp is not None:
            self.current_fp.close()
            self.current_fp = None

        self.current_log_file = latest
        self.current_fp = latest.open("r", encoding="utf-8", errors="ignore")
        if not self._attached_once and not self.read_existing:
            self.current_fp.seek(0, os.SEEK_END)
        else:
            self.current_fp.seek(0)
        self._attached_once = True
        logger.info("Switched to %s", latest)

    def parse_gc(self, gc_str: str) -> Dict[str, str]:
        tokens = gc_str.split("_") if gc_str else []
        parsed = {
            "fps": "",
            "vsync": "",
            "perf": "",
            "scene": "",
            "vq": "",
            "resolution": "",
            "api": tokens[-1] if tokens else "",
        }

        if len(tokens) >= 2 and tokens[0].lower() == "fps":
            parsed["fps"] = "_".join(tokens[:2])
        if len(tokens) >= 3:
            parsed["vsync"] = tokens[2]
        if len(tokens) >= 4:
            parsed["perf"] = tokens[3]

        api_idx = len(tokens) - 1 if tokens else 0
        vq_idx = None
        res_idx = None
        for idx, token in enumerate(tokens):
            if token == "vq" or token.startswith("vq"):
                vq_idx = idx
                break
        for idx, token in enumerate(tokens):
            if token == "res" or token.startswith("res"):
                res_idx = idx
                break

        scene_start = 4 if len(tokens) > 4 else len(tokens)
        scene_end = min(idx for idx in [vq_idx, res_idx, api_idx] if idx is not None)
        if scene_start < scene_end:
            parsed["scene"] = "_".join(tokens[scene_start:scene_end])

        if vq_idx is not None:
            vq_end = res_idx if res_idx is not None and res_idx > vq_idx else api_idx
            parsed["vq"] = "_".join(tokens[vq_idx:vq_end])

        if res_idx is not None:
            parsed["resolution"] = "_".join(tokens[res_idx:api_idx])

        return parsed

    def parse_folder_meta(self, log_file: Path) -> Tuple[str, str, str]:
        """Extract (game_name, device_name, serial) from a QGTF log folder name.

        QGTF folders follow the pattern ``<date>_<time>_<game>-<device>-<serial>``.
        """
        folder = log_file.parent.name
        try:
            tail = folder.split("_", 2)[2]
            game, device, serial = tail.rsplit("-", 2)
            return game, device, serial
        except (ValueError, IndexError):
            return "", "", ""

    def extract_line_ts(self, line: str) -> str:
        """Return the ``HH:MM:SS.mmm`` timestamp from *line*, or a fallback now-stamp."""
        match = LOG_TS_RE.search(line)
        if match:
            return match.group(1)
        return datetime.now().strftime("%H:%M:%S.%f")[:-3]

    def make_round_stem(self, round_idx: int, config: RoundConfig, game_name: str) -> str:
        """Build a descriptive file-name stem for a round's data artefacts."""
        parts = [
            self.prefix,
            f"r{round_idx:03d}",
            _sanitize(game_name),
            _sanitize(config.fps),
            _sanitize(config.scene),
            _sanitize(config.api),
        ]
        return "_".join(p for p in parts if p and p != "na")

    def parse_config(self, line: str) -> RoundConfig:
        config = RoundConfig(
            raw_line=line.strip(),
            parsed_at=datetime.now().isoformat(timespec="seconds"),
        )
        match = CONFIG_RE.search(line)
        if not match:
            return config

        config.os_res = match.group(1)
        config.gc = match.group(2)
        config.gs_res = match.group(3)
        config.ps_res = match.group(4)
        config.hwfps = match.group(5)

        gc_meta = self.parse_gc(config.gc)
        config.fps = gc_meta.get("fps", "")
        config.vsync = gc_meta.get("vsync", "")
        config.perf = gc_meta.get("perf", "")
        config.scene = gc_meta.get("scene", "")
        config.vq = gc_meta.get("vq", "")
        config.resolution = gc_meta.get("resolution", "")
        config.api = gc_meta.get("api", "")
        return config

    def start_round(self, line: str) -> None:
        """Handle a ``Record begin......`` marker.

        Increments the round counter, creates a new :class:`RoundRecord`,
        and starts on-device collection.  If the previous round is still
        active (overlapping begin), it is force-stopped first.
        """
        if self.current_round is not None:
            logger.warning(
                "Start marker received while previous round still active; forcing reset"
            )
            try:
                self.device.stop_collection()
            except Exception:
                pass
            self.current_round.status = "error: overlapping begin"
            self.results.append(self.current_round)
            self.current_round = None

        if self.current_log_file is None:
            raise RuntimeError("No active log file when Record begin is received")

        self.round_idx += 1
        game_name, device_name, serial = self.parse_folder_meta(self.current_log_file)
        stem = self.make_round_stem(
            self.round_idx, self.current_config, game_name or "game",
        )

        record = RoundRecord(
            round_idx=self.round_idx,
            log_file=str(self.current_log_file),
            log_dir=str(self.current_log_file.parent),
            log_folder=self.current_log_file.parent.name,
            game_name=game_name,
            device_name=device_name,
            serial=serial,
            config=asdict(self.current_config),
            begin_line=line.strip(),
            begin_ts=self.extract_line_ts(line),
            status="collecting",
        )

        logger.info(
            "round=%d ts=%s config=%s",
            self.round_idx, record.begin_ts, self.current_config.gc,
        )
        self.device.start_collection(prefix=self.prefix)
        record.status = "running"
        self.current_round = record
        self._current_stem = stem

    def stop_round(self, line: str) -> None:
        """Handle a ``Record stop......`` marker.

        Stops device collection, pulls the binary, parses it to CSV,
        validates the result and appends to :pyattr:`results`.
        """
        if self.current_round is None:
            logger.warning("Record stop seen before Record begin; ignoring")
            return

        self.current_round.stop_line = line.strip()
        self.current_round.stop_ts = self.extract_line_ts(line)
        self.current_round.collector_status_line = self.device.stop_collection()

        stem = getattr(self, "_current_stem", f"{self.prefix}_r{self.current_round.round_idx:03d}")
        bin_path = self.device.pull_bin(self.prefix, stem)

        if bin_path:
            csv_path, validation = self.device.parse_bin(
                bin_path, self.rl_parse_script, warmup_s=self.warmup_s,
            )
            self.current_round.bin_file = str(bin_path)
            self.current_round.csv_file = str(csv_path)
            self.current_round.validation = validation
            self.current_round.status = "ok" if validation.get("valid") else "invalid"
        else:
            self.current_round.status = "no_data"
            self.current_round.validation = {"valid": False, "error": "no bin"}

        logger.info(
            "round=%d ts=%s status=%s",
            self.current_round.round_idx,
            self.current_round.stop_ts,
            self.current_round.status,
        )
        self.results.append(self.current_round)
        self.current_round = None
        self.save_manifest()

    def update_post_round_markers(self, line: str) -> None:
        """Check post-round tags and annotate the current or most recent round."""
        target = (
            self.current_round
            if self.current_round is not None
            else (self.results[-1] if self.results else None)
        )
        if target is None:
            return

        if ROUND_RESULT_TAG in line:
            target.result_generated = True
        if MIN_FPS_TAG in line:
            match = MIN_FPS_RE.search(line)
            if match:
                target.min_fps_threshold = int(match.group(1))
        if KILL_TAG in line:
            target.kill_line = line.strip()
        if COOLDOWN_TAG in line:
            target.cooldown_seen = True

    def handle_line(self, line: str) -> None:
        """Dispatch a single log line to the appropriate handler."""
        self.last_line_time = time.time()
        text = line.strip()
        if not text:
            return

        if CONFIG_TAG in text:
            self.current_config = self.parse_config(text)
            logger.debug("config=%s", self.current_config.gc)
            if self.current_round is None:
                return

        if RECORD_BEGIN in text:
            self.start_round(text)
            return

        if RECORD_STOP in text:
            self.stop_round(text)
            return

        if any(tag in text for tag in (ROUND_RESULT_TAG, MIN_FPS_TAG, KILL_TAG, COOLDOWN_TAG)):
            self.update_post_round_markers(text)
            if ROUND_RESULT_TAG in text:
                logger.info("post-round: %s", text)

    def follow(self) -> None:
        """Main collection loop: setup device, tail logs, dispatch lines.

        Exits when *idle_timeout* elapses with no new log output or when
        *max_rounds* completed rounds have been collected.
        """
        self.device.setup_device()
        logger.info("Watching QGTF log root: %s", self.qgtf_log_root)
        logger.info("Output dir: %s", self.out_dir)

        while True:
            self.switch_log_if_needed()
            if self.current_fp is None:
                time.sleep(self.poll_interval)
                continue

            line = self.current_fp.readline()
            if not line:
                if time.time() - self.last_line_time > self.idle_timeout:
                    logger.warning("No new log line for %ds", self.idle_timeout)
                    if self.current_round is not None:
                        logger.warning("Forcing collection stop for active round")
                        try:
                            self.stop_round("TIMEOUT")
                        except Exception as exc:
                            logger.error("Timeout stop failed: %s", exc)
                    self.save_manifest()
                    break
                time.sleep(self.poll_interval)
                continue

            self.handle_line(line)

            if (
                self.max_rounds > 0
                and len(self.results) >= self.max_rounds
                and self.current_round is None
            ):
                logger.info("Reached max_rounds=%d", self.max_rounds)
                self.save_manifest()
                break

        ok_count = sum(1 for r in self.results if r.status == "ok")
        valid_count = sum(
            1 for r in self.results if r.validation.get("valid")
        )
        logger.info(
            "%d/%d rounds collected, %d/%d passed validation",
            ok_count, len(self.results), valid_count, len(self.results),
        )

    def run_collection(
        self,
        n_rounds: int = 0,
        idle_timeout_s: float = 0,
        read_existing: bool = False,
    ) -> List[RoundRecord]:
        """Public entry point for data collection.

        Parameters
        ----------
        n_rounds:
            Maximum number of rounds to collect.  `0` means unlimited
            (fall back to the value already set from the config file).
        idle_timeout_s:
            Override *idle_timeout* (seconds).  `0` keeps the existing
            value loaded from the config file.
        read_existing:
            If `True` the log file is read from the beginning instead
            of seeking to the end.

        Returns
        -------
        List[RoundRecord]
            The collected round records (same as `self.results`).
        """
        if n_rounds > 0:
            self.max_rounds = n_rounds
        if idle_timeout_s > 0:
            self.idle_timeout = idle_timeout_s
        self.read_existing = read_existing

        logger.info(
            "run_collection: max_rounds=%d idle_timeout=%ds read_existing=%s",
            self.max_rounds,
            self.idle_timeout,
            self.read_existing,
        )
        self.follow()
        return self.results

