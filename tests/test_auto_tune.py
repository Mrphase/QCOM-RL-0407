"""Tests for scripts/auto_tune.py -- unit tests + dummy-log closed-loop integration."""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from dvfs_rl.agents.bandit_agent import EpsilonGreedyQTableAgent, LinUCBAgent
from dvfs_rl.data.collector import RECORD_BEGIN, RECORD_STOP, QGTFCollector
from dvfs_rl.env.dvfs_env import DVFSEnv
from dvfs_rl.safety.guardrail import SafetyGuardrail
from dvfs_rl.utils.action_space import ActionSpace
from dvfs_rl.utils.state_space import StateSpace

from scripts.auto_tune import (
    _build_agent,
    _extract_info_from_obs,
    parse_args,
    run_episode,
    save_history,
)
from scripts.monitor_and_tune import (
    RECORD_BEGIN as MT_RECORD_BEGIN,
    RECORD_STOP as MT_RECORD_STOP,
    _drain_lines,
    find_latest_log_file,
    run_tuning_episode,
)


# -- fixtures ----------------------------------------------------------


@pytest.fixture()
def mock_adb() -> MagicMock:
    adb = MagicMock()
    adb.get_gpu_freq_mhz.return_value = 500.0
    adb.get_gpu_busy_pct.return_value = 60.0
    adb.get_fps.return_value = 59.5
    adb.get_gpu_power_mw.return_value = 3000.0
    adb.write_dcvs_params.return_value = True
    return adb


@pytest.fixture()
def device_env(mock_adb: MagicMock) -> DVFSEnv:
    return DVFSEnv(backend="device", adb=mock_adb, sample_window_s=0.0, warmup_s=0.0)


@pytest.fixture()
def dummy_env() -> DVFSEnv:
    return DVFSEnv(backend="dummy", seed=42)


# -- parse_args --------------------------------------------------------


class TestParseArgs:
    def test_defaults(self) -> None:
        args = parse_args([])
        assert args.agent == "linucb"
        assert args.model is None
        assert args.episode_duration == 140.0
        assert args.action_interval == 10.0
        assert args.monitor_interval == 1.0
        assert args.serial == ""
        assert args.use_guardrail is False
        assert args.output_dir == Path("data/raw")

    def test_all_flags(self) -> None:
        args = parse_args([
            "--agent", "qtable",
            "--model", "models/q.json",
            "--episode-duration", "30",
            "--action-interval", "5",
            "--monitor-interval", "0.5",
            "--serial", "ABC123",
            "--use-guardrail",
            "--output-dir", "out",
        ])
        assert args.agent == "qtable"
        assert args.model == Path("models/q.json")
        assert args.episode_duration == 30.0
        assert args.action_interval == 5.0
        assert args.monitor_interval == 0.5
        assert args.serial == "ABC123"
        assert args.use_guardrail is True
        assert args.output_dir == Path("out")


# -- _build_agent ------------------------------------------------------


class TestBuildAgent:
    def test_linucb(self) -> None:
        agent = _build_agent("linucb", 192, 18)
        assert isinstance(agent, LinUCBAgent)

    def test_qtable(self) -> None:
        agent = _build_agent("qtable", 192, 18)
        assert isinstance(agent, EpsilonGreedyQTableAgent)

    def test_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown agent type"):
            _build_agent("unknown", 192, 18)


# -- _extract_info_from_obs --------------------------------------------


class TestExtractInfo:
    def test_extracts_fps(self, device_env: DVFSEnv) -> None:
        obs = np.zeros(18, dtype=np.float32)
        dur_idx = device_env.state_space.columns.index("actual_dur_ms")
        obs[dur_idx] = 16.667
        info = _extract_info_from_obs(obs, device_env)
        assert info["fps"] == pytest.approx(1000.0 / 16.667, rel=1e-3)

    def test_zero_dur_gives_zero_fps(self, device_env: DVFSEnv) -> None:
        obs = np.zeros(18, dtype=np.float32)
        info = _extract_info_from_obs(obs, device_env)
        assert info["fps"] == 0.0

    def test_extracts_gpu_freq(self, device_env: DVFSEnv) -> None:
        obs = np.zeros(18, dtype=np.float32)
        freq_idx = device_env.state_space.columns.index("gpu_freq_hz")
        obs[freq_idx] = 500_000_000
        info = _extract_info_from_obs(obs, device_env)
        assert info["gpu_freq_mhz"] == pytest.approx(500.0)


# -- save_history ------------------------------------------------------


class TestSaveHistory:
    def test_creates_csv(self, tmp_path: Path) -> None:
        history = [
            {"timestamp": 0.0, "fps": 60.0, "action_id": None},
            {"timestamp": 1.0, "fps": 59.0, "action_id": 5},
        ]
        path = save_history(history, tmp_path)
        assert path.exists()
        assert path.suffix == ".csv"
        with open(path, encoding="utf-8") as fh:
            reader = list(csv.DictReader(fh))
        assert len(reader) == 2
        assert reader[0]["fps"] == "60.0"

    def test_empty_history(self, tmp_path: Path) -> None:
        path = save_history([], tmp_path)
        assert path.name.startswith("auto_tune_")

    def test_output_dir_created(self, tmp_path: Path) -> None:
        nested = tmp_path / "a" / "b"
        save_history([{"x": 1}], nested)
        assert nested.exists()


# -- run_episode -------------------------------------------------------


class TestRunEpisode:
    @patch("scripts.auto_tune.time")
    def test_basic_episode(
        self, mock_time: MagicMock, device_env: DVFSEnv
    ) -> None:
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep

        agent = LinUCBAgent(n_actions=device_env.n_actions, obs_dim=device_env.obs_dim)

        history = run_episode(
            env=device_env,
            agent=agent,
            guardrail=None,
            episode_duration=3.0,
            action_interval=1.0,
            monitor_interval=0.5,
        )

        assert len(history) >= 1
        assert all("timestamp" in r for r in history)
        assert all("fps" in r for r in history)

    @patch("scripts.auto_tune.time")
    def test_guardrail_applied(
        self, mock_time: MagicMock, device_env: DVFSEnv
    ) -> None:
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep

        agent = LinUCBAgent(n_actions=device_env.n_actions, obs_dim=device_env.obs_dim)
        guardrail = SafetyGuardrail(action_space=device_env.dvfs_action_space)

        history = run_episode(
            env=device_env,
            agent=agent,
            guardrail=guardrail,
            episode_duration=2.0,
            action_interval=1.0,
            monitor_interval=0.5,
        )

        assert len(history) >= 1

    @patch("scripts.auto_tune.time")
    def test_action_params_in_history(
        self, mock_time: MagicMock, device_env: DVFSEnv
    ) -> None:
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep

        agent = LinUCBAgent(n_actions=device_env.n_actions, obs_dim=device_env.obs_dim)

        history = run_episode(
            env=device_env,
            agent=agent,
            guardrail=None,
            episode_duration=3.0,
            action_interval=1.0,
            monitor_interval=0.5,
        )

        has_action = [r for r in history if r.get("action_id") is not None]
        assert len(has_action) >= 1

    @patch("scripts.auto_tune.time")
    def test_online_update_called(
        self, mock_time: MagicMock, device_env: DVFSEnv
    ) -> None:
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep

        agent = MagicMock()
        agent.select_action.return_value = 0

        history = run_episode(
            env=device_env,
            agent=agent,
            guardrail=None,
            episode_duration=2.0,
            action_interval=1.0,
            monitor_interval=0.5,
        )

        assert agent.update_online.called

    @patch("scripts.auto_tune.time")
    def test_terminated_stops_loop(
        self, mock_time: MagicMock, mock_adb: MagicMock
    ) -> None:
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep

        term_env = DVFSEnv(
            backend="device",
            adb=mock_adb,
            sample_window_s=0.0,
            warmup_s=0.0,
        )

        original_step = term_env._backend.step

        def terminating_step(action_id: int):
            obs, reward, _, info = original_step(action_id)
            return obs, reward, True, info

        term_env._backend.step = terminating_step

        agent = LinUCBAgent(
            n_actions=term_env.n_actions, obs_dim=term_env.obs_dim
        )

        history = run_episode(
            env=term_env,
            agent=agent,
            guardrail=None,
            episode_duration=100.0,
            action_interval=1.0,
            monitor_interval=0.5,
        )

        assert len(history) < 50


# -- Dummy-log closed-loop integration tests ---------------------------


DUMMY_CONFIG_LINE = (
    "12:00:00.000 Current_Config="
    "OS(1080x2400)-GC(60fps 1 vsync perf TestScene vq1 res1 api)-"
    "GS(1080x2400)-PS(1080x2400)-HWFPS(60)"
)


def _write_dummy_log(log_path: Path, include_stop: bool = True) -> None:
    """Write a minimal QGTF-style 00log.txt for integration tests."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        DUMMY_CONFIG_LINE,
        "12:00:01.000 Record begin......",
        "12:00:02.000 some game metrics line",
        "12:00:03.000 another metrics line",
    ]
    if include_stop:
        lines.append("12:00:10.000 Record stop......")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_delayed_stop_readline(non_stop_lines, stop_line, delay_calls=6):
    """Return a fake readline that emits non-stop lines first, then empty
    lines for *delay_calls* ticks, then the stop line, then empty forever."""
    state = {"idx": 0, "empty_count": 0, "stop_sent": False}

    def fake_readline() -> str:
        if state["idx"] < len(non_stop_lines):
            line = non_stop_lines[state["idx"]]
            state["idx"] += 1
            return line
        if not state["stop_sent"]:
            state["empty_count"] += 1
            if state["empty_count"] > delay_calls:
                state["stop_sent"] = True
                return stop_line
            return ""
        return ""

    return fake_readline


class TestHandleLineRecognition:
    """Verify QGTFCollector.handle_line correctly identifies game start/stop."""

    @patch("dvfs_rl.data.collector.ADB")
    def test_handle_line_detects_record_begin_and_stop(
        self, mock_adb_cls: MagicMock, tmp_path: Path
    ) -> None:
        mock_adb_cls.return_value = MagicMock()
        collector = QGTFCollector(out_dir=tmp_path / "out", device_serial="FAKE")
        collector.device = MagicMock()
        collector.device.stop_collection.return_value = ""
        collector.device.pull_bin.return_value = None

        log_path = tmp_path / "session" / "00log.txt"
        _write_dummy_log(log_path)
        collector.current_log_file = log_path

        lines = log_path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            collector.handle_line(line)

        assert collector.current_round is None
        assert len(collector.results) == 1
        assert collector.results[0].begin_ts != ""
        assert collector.results[0].stop_ts != ""

    @patch("dvfs_rl.data.collector.ADB")
    def test_handle_line_detects_config(
        self, mock_adb_cls: MagicMock, tmp_path: Path
    ) -> None:
        mock_adb_cls.return_value = MagicMock()
        collector = QGTFCollector(out_dir=tmp_path / "out", device_serial="FAKE")

        collector.handle_line(DUMMY_CONFIG_LINE)

        assert collector.current_config.raw_line != ""
        assert collector.current_config.hwfps == "60"

    @patch("dvfs_rl.data.collector.ADB")
    def test_handle_line_no_stop_keeps_round_active(
        self, mock_adb_cls: MagicMock, tmp_path: Path
    ) -> None:
        mock_adb_cls.return_value = MagicMock()
        collector = QGTFCollector(out_dir=tmp_path / "out", device_serial="FAKE")
        collector.device = MagicMock()

        log_path = tmp_path / "session" / "00log.txt"
        _write_dummy_log(log_path, include_stop=False)
        collector.current_log_file = log_path

        lines = log_path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            collector.handle_line(line)

        assert collector.current_round is not None
        assert len(collector.results) == 0


class TestClosedLoopDummyEnv:
    """Full closed-loop: dummy log + DVFSEnv(backend='dummy') + LinUCBAgent."""

    @patch("scripts.monitor_and_tune.time")
    def test_closed_loop_3_actions(
        self, mock_time: MagicMock, tmp_path: Path
    ) -> None:
        """Write dummy log, detect Record begin/stop, run 3+ action intervals."""
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep

        log_dir = tmp_path / "20260417_120000_TestGame-device-SERIAL"
        log_path = log_dir / "00log.txt"
        _write_dummy_log(log_path)

        found = find_latest_log_file(tmp_path)
        assert found == log_path

        content = log_path.read_text(encoding="utf-8")
        assert MT_RECORD_BEGIN in content
        assert MT_RECORD_STOP in content

        env = DVFSEnv(backend="dummy", seed=42)
        agent = LinUCBAgent(n_actions=env.n_actions, obs_dim=env.obs_dim)

        non_stop_lines = []
        stop_line = None
        for raw in content.splitlines():
            if MT_RECORD_STOP in raw:
                stop_line = raw + "\n"
            else:
                non_stop_lines.append(raw + "\n")

        log_fp = MagicMock()
        log_fp.readline = _make_delayed_stop_readline(
            non_stop_lines, stop_line, delay_calls=8,
        )

        history = run_tuning_episode(
            env=env,
            agent=agent,
            guardrail=None,
            log_fp=log_fp,
            action_interval=1.0,
            monitor_interval=0.5,
        )

        assert len(history) >= 3
        has_action = [r for r in history if r.get("action_id") is not None]
        assert len(has_action) >= 3

        out_dir = tmp_path / "output"
        csv_path = save_history(history, out_dir)
        assert csv_path.exists()
        with open(csv_path, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == len(history)

        env.close()

    @patch("scripts.monitor_and_tune.time")
    def test_agent_select_action_called(
        self, mock_time: MagicMock, tmp_path: Path
    ) -> None:
        """Verify agent.select_action is invoked during the tuning episode."""
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep

        log_dir = tmp_path / "session"
        log_path = log_dir / "00log.txt"
        _write_dummy_log(log_path)

        content = log_path.read_text(encoding="utf-8")
        non_stop_lines = []
        stop_line = None
        for raw in content.splitlines():
            if MT_RECORD_STOP in raw:
                stop_line = raw + "\n"
            else:
                non_stop_lines.append(raw + "\n")

        log_fp = MagicMock()
        log_fp.readline = _make_delayed_stop_readline(
            non_stop_lines, stop_line, delay_calls=6,
        )

        env = DVFSEnv(backend="dummy", seed=42)
        agent = MagicMock(spec=LinUCBAgent)
        agent.n_actions = env.n_actions
        agent.obs_dim = env.obs_dim
        agent.select_action.return_value = 0

        history = run_tuning_episode(
            env=env,
            agent=agent,
            guardrail=None,
            log_fp=log_fp,
            action_interval=1.0,
            monitor_interval=0.5,
        )

        assert agent.select_action.called
        assert agent.select_action.call_count >= 1
        assert agent.update_online.called

        env.close()

    @patch("scripts.monitor_and_tune.time")
    def test_history_saved_to_csv(
        self, mock_time: MagicMock, tmp_path: Path
    ) -> None:
        """Verify episode history is correctly persisted as CSV."""
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep

        log_dir = tmp_path / "session"
        log_path = log_dir / "00log.txt"
        _write_dummy_log(log_path)

        content = log_path.read_text(encoding="utf-8")
        non_stop_lines = []
        stop_line = None
        for raw in content.splitlines():
            if MT_RECORD_STOP in raw:
                stop_line = raw + "\n"
            else:
                non_stop_lines.append(raw + "\n")

        log_fp = MagicMock()
        log_fp.readline = _make_delayed_stop_readline(
            non_stop_lines, stop_line, delay_calls=6,
        )

        env = DVFSEnv(backend="dummy", seed=42)
        agent = LinUCBAgent(n_actions=env.n_actions, obs_dim=env.obs_dim)

        history = run_tuning_episode(
            env=env,
            agent=agent,
            guardrail=None,
            log_fp=log_fp,
            action_interval=1.0,
            monitor_interval=0.5,
        )

        out_dir = tmp_path / "csv_out"
        csv_path = save_history(history, out_dir)
        assert csv_path.exists()
        assert csv_path.stat().st_size > 0

        with open(csv_path, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == len(history)
        assert "timestamp" in rows[0]
        assert "fps" in rows[0]

        env.close()

    @patch("scripts.monitor_and_tune.time")
    def test_dummy_env_produces_valid_obs(
        self, mock_time: MagicMock, tmp_path: Path
    ) -> None:
        """Verify DVFSEnv(backend='dummy') returns proper 18-D float32 obs."""
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep

        log_dir = tmp_path / "session"
        log_path = log_dir / "00log.txt"
        _write_dummy_log(log_path)

        content = log_path.read_text(encoding="utf-8")
        non_stop_lines = []
        stop_line = None
        for raw in content.splitlines():
            if MT_RECORD_STOP in raw:
                stop_line = raw + "\n"
            else:
                non_stop_lines.append(raw + "\n")

        log_fp = MagicMock()
        log_fp.readline = _make_delayed_stop_readline(
            non_stop_lines, stop_line, delay_calls=6,
        )

        env = DVFSEnv(backend="dummy", seed=42)
        obs, _ = env.reset()
        assert obs.shape == (18,)
        assert obs.dtype == np.float32

        agent = LinUCBAgent(n_actions=env.n_actions, obs_dim=env.obs_dim)

        history = run_tuning_episode(
            env=env,
            agent=agent,
            guardrail=None,
            log_fp=log_fp,
            action_interval=1.0,
            monitor_interval=0.5,
        )

        assert len(history) >= 1
        for record in history:
            assert isinstance(record["fps"], float)
            assert isinstance(record["gpu_freq_mhz"], float)

        env.close()
