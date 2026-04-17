"""Tests for scripts/monitor_and_tune.py with fully mocked ADB and time."""
from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from dvfs_rl.agents.bandit_agent import LinUCBAgent
from dvfs_rl.env.dvfs_env import DVFSEnv
from dvfs_rl.safety.guardrail import SafetyGuardrail

from scripts.monitor_and_tune import (
    RECORD_BEGIN,
    RECORD_STOP,
    _drain_lines,
    find_latest_log_file,
    monitor_loop,
    open_log_tail,
    parse_args,
    run_tuning_episode,
)


# -- fixtures ---------------------------------------------------------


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
def env(mock_adb: MagicMock) -> DVFSEnv:
    return DVFSEnv(
        backend="device",
        adb=mock_adb,
        sample_window_s=0.0,
        warmup_s=0.0,
    )


def _make_stop_readline(stop_after: int):
    """Return a fake readline that emits RECORD_STOP once after *stop_after* calls."""
    state = {"tick": 0, "sent_stop": False}

    def fake_readline() -> str:
        state["tick"] += 1
        if state["tick"] > stop_after and not state["sent_stop"]:
            state["sent_stop"] = True
            return RECORD_STOP + "\n"
        return ""

    return fake_readline


# -- parse_args -------------------------------------------------------


class TestParseArgs:
    def test_defaults(self) -> None:
        args = parse_args([])
        assert args.agent == "linucb"
        assert args.model is None
        assert args.serial == ""
        assert args.use_guardrail is False
        assert args.action_interval == 10.0
        assert args.monitor_interval == 1.0
        assert args.idle_timeout == 300.0
        assert args.output_dir == Path("data/raw")

    def test_all_flags(self) -> None:
        args = parse_args([
            "--agent", "qtable",
            "--model", "m.npz",
            "--serial", "XYZ",
            "--use-guardrail",
            "--qgtf-log-root", "/tmp/logs",
            "--action-interval", "5",
            "--monitor-interval", "0.5",
            "--idle-timeout", "60",
            "--output-dir", "out",
        ])
        assert args.agent == "qtable"
        assert args.model == Path("m.npz")
        assert args.serial == "XYZ"
        assert args.use_guardrail is True
        assert args.qgtf_log_root == Path("/tmp/logs")
        assert args.action_interval == 5.0
        assert args.monitor_interval == 0.5
        assert args.idle_timeout == 60.0
        assert args.output_dir == Path("out")


# -- find_latest_log_file ---------------------------------------------


class TestFindLatestLogFile:
    def test_returns_none_for_missing_root(self, tmp_path: Path) -> None:
        assert find_latest_log_file(tmp_path / "nope") is None

    def test_returns_none_when_empty(self, tmp_path: Path) -> None:
        assert find_latest_log_file(tmp_path) is None

    def test_finds_newest(self, tmp_path: Path) -> None:
        import time as _time

        d1 = tmp_path / "session_old"
        d1.mkdir()
        f1 = d1 / "00log.txt"
        f1.write_text("old")
        _time.sleep(0.05)

        d2 = tmp_path / "session_new"
        d2.mkdir()
        f2 = d2 / "00log.txt"
        f2.write_text("new")

        result = find_latest_log_file(tmp_path)
        assert result == f2


# -- _drain_lines ------------------------------------------------------


class TestDrainLines:
    def test_reads_all_available(self) -> None:
        fp = io.StringIO("line1\nline2\nline3\n")
        lines = _drain_lines(fp)
        assert len(lines) == 3
        assert lines[0] == "line1\n"

    def test_empty_returns_empty(self) -> None:
        fp = io.StringIO("")
        assert _drain_lines(fp) == []


# -- open_log_tail -----------------------------------------------------


class TestOpenLogTail:
    def test_seeks_to_end(self, tmp_path: Path) -> None:
        log = tmp_path / "test.txt"
        log.write_text("existing content\n")
        fp = open_log_tail(log)
        assert fp.readline() == ""
        fp.close()


# -- run_tuning_episode ------------------------------------------------


class TestRunTuningEpisode:
    @patch("scripts.monitor_and_tune.time")
    def test_stops_on_record_stop(
        self, mock_time: MagicMock, env: DVFSEnv
    ) -> None:
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep

        log_lines = [
            "some noise\n",
            "more noise\n",
            RECORD_STOP + "\n",
            "",
        ]
        call_count = [0]

        def fake_readline() -> str:
            if call_count[0] < len(log_lines):
                line = log_lines[call_count[0]]
                call_count[0] += 1
                return line
            return ""

        log_fp = MagicMock()
        log_fp.readline = fake_readline

        agent = LinUCBAgent(n_actions=env.n_actions, obs_dim=env.obs_dim)

        history = run_tuning_episode(
            env=env,
            agent=agent,
            guardrail=None,
            log_fp=log_fp,
            action_interval=10.0,
            monitor_interval=1.0,
        )
        assert isinstance(history, list)

    @patch("scripts.monitor_and_tune.time")
    def test_actions_taken_before_stop(
        self, mock_time: MagicMock, env: DVFSEnv
    ) -> None:
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep

        log_fp = MagicMock()
        log_fp.readline = _make_stop_readline(stop_after=30)

        agent = LinUCBAgent(n_actions=env.n_actions, obs_dim=env.obs_dim)

        history = run_tuning_episode(
            env=env,
            agent=agent,
            guardrail=None,
            log_fp=log_fp,
            action_interval=1.0,
            monitor_interval=0.5,
        )
        has_action = [r for r in history if r.get("action_id") is not None]
        assert len(has_action) >= 1

    @patch("scripts.monitor_and_tune.time")
    def test_guardrail_applied(
        self, mock_time: MagicMock, env: DVFSEnv
    ) -> None:
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep

        log_fp = MagicMock()
        log_fp.readline = _make_stop_readline(stop_after=15)

        agent = LinUCBAgent(n_actions=env.n_actions, obs_dim=env.obs_dim)
        guardrail = SafetyGuardrail(action_space=env.dvfs_action_space)

        history = run_tuning_episode(
            env=env,
            agent=agent,
            guardrail=guardrail,
            log_fp=log_fp,
            action_interval=1.0,
            monitor_interval=0.5,
        )
        assert len(history) >= 1


# -- monitor_loop ------------------------------------------------------


class TestMonitorLoop:
    @patch("scripts.monitor_and_tune.time")
    @patch("scripts.monitor_and_tune.find_latest_log_file")
    @patch("scripts.monitor_and_tune.open_log_tail")
    def test_idle_timeout_no_log(
        self,
        mock_open_tail: MagicMock,
        mock_find: MagicMock,
        mock_time: MagicMock,
        env: DVFSEnv,
    ) -> None:
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep
        mock_find.return_value = None

        agent = LinUCBAgent(n_actions=env.n_actions, obs_dim=env.obs_dim)

        csvs = monitor_loop(
            qgtf_log_root=Path("/fake"),
            agent=agent,
            env=env,
            guardrail=None,
            output_dir=Path("/fake/out"),
            idle_timeout=2.0,
            poll_interval=0.5,
        )
        assert csvs == []

    @patch("scripts.monitor_and_tune.time")
    @patch("scripts.monitor_and_tune.find_latest_log_file")
    @patch("scripts.monitor_and_tune.open_log_tail")
    @patch("scripts.monitor_and_tune.save_history")
    def test_single_episode_cycle(
        self,
        mock_save: MagicMock,
        mock_open_tail: MagicMock,
        mock_find: MagicMock,
        mock_time: MagicMock,
        env: DVFSEnv,
        tmp_path: Path,
    ) -> None:
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep

        fake_log = tmp_path / "session" / "00log.txt"
        fake_log.parent.mkdir()
        fake_log.write_text("")

        log_lines = [
            RECORD_BEGIN + "\n",
            "",
            RECORD_STOP + "\n",
            "",
        ]
        line_idx = [0]

        def fake_readline() -> str:
            if line_idx[0] < len(log_lines):
                line = log_lines[line_idx[0]]
                line_idx[0] += 1
                return line
            return ""

        fp_mock = MagicMock()
        fp_mock.readline = fake_readline
        mock_open_tail.return_value = fp_mock

        csv_path = tmp_path / "episode.csv"
        mock_save.return_value = csv_path

        find_calls = [0]

        def find_with_limit(*a, **kw):
            find_calls[0] += 1
            if find_calls[0] <= 2:
                return fake_log
            return None

        mock_find.side_effect = find_with_limit

        agent = LinUCBAgent(n_actions=env.n_actions, obs_dim=env.obs_dim)

        csvs = monitor_loop(
            qgtf_log_root=tmp_path,
            agent=agent,
            env=env,
            guardrail=None,
            output_dir=tmp_path,
            idle_timeout=2.0,
            poll_interval=0.5,
        )
        assert len(csvs) == 1
        assert csvs[0] == csv_path
        mock_save.assert_called_once()

    @patch("scripts.monitor_and_tune.time")
    @patch("scripts.monitor_and_tune.find_latest_log_file")
    @patch("scripts.monitor_and_tune.open_log_tail")
    def test_idle_timeout_with_log_no_begin(
        self,
        mock_open_tail: MagicMock,
        mock_find: MagicMock,
        mock_time: MagicMock,
        env: DVFSEnv,
        tmp_path: Path,
    ) -> None:
        clock = [0.0]

        def monotonic() -> float:
            return clock[0]

        def sleep(secs: float) -> None:
            clock[0] += secs

        mock_time.monotonic = monotonic
        mock_time.sleep = sleep

        fake_log = tmp_path / "s" / "00log.txt"
        fake_log.parent.mkdir()
        fake_log.write_text("")
        mock_find.return_value = fake_log

        fp_mock = MagicMock()
        fp_mock.readline.return_value = ""
        mock_open_tail.return_value = fp_mock

        agent = LinUCBAgent(n_actions=env.n_actions, obs_dim=env.obs_dim)

        csvs = monitor_loop(
            qgtf_log_root=tmp_path,
            agent=agent,
            env=env,
            guardrail=None,
            output_dir=tmp_path,
            idle_timeout=2.0,
            poll_interval=0.5,
        )
        assert csvs == []
