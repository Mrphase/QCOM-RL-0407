"""Tests for QGTF log discovery and round lifecycle."""

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from dvfs_rl.data.collector import QGTFCollector, RoundConfig, RoundRecord


class FakeLogPath:
    def __init__(self, *, mtime: float, ctime: float = 0.0, is_file: bool = True):
        self._mtime = mtime
        self._ctime = ctime
        self._is_file = is_file

    def is_file(self) -> bool:
        return self._is_file

    def stat(self):
        return SimpleNamespace(st_mtime=self._mtime, st_ctime=self._ctime)


class TestQGTFCollector(unittest.TestCase):
    @staticmethod
    def make_collector(log_root) -> QGTFCollector:
        collector = QGTFCollector.__new__(QGTFCollector)
        collector.qgtf_log_root = log_root
        return collector

    def test_find_latest_log_file_returns_none_for_missing_root(self):
        log_root = MagicMock()
        log_root.exists.return_value = False

        collector = self.make_collector(log_root)

        self.assertIsNone(collector.find_latest_log_file())
        log_root.glob.assert_not_called()

    def test_find_latest_log_file_returns_none_when_no_logs_exist(self):
        log_root = MagicMock()
        log_root.exists.return_value = True
        log_root.glob.return_value = []

        collector = self.make_collector(log_root)

        self.assertIsNone(collector.find_latest_log_file())
        log_root.glob.assert_called_once_with("*/00log.txt")

    def test_find_latest_log_file_returns_newest_log_by_mtime(self):
        older_log = FakeLogPath(mtime=100.0, ctime=10.0)
        latest_log = FakeLogPath(mtime=200.0, ctime=20.0)
        ignored_entry = FakeLogPath(mtime=300.0, ctime=30.0, is_file=False)

        log_root = MagicMock()
        log_root.exists.return_value = True
        log_root.glob.return_value = [older_log, latest_log, ignored_entry]

        collector = self.make_collector(log_root)

        self.assertIs(collector.find_latest_log_file(), latest_log)
        log_root.glob.assert_called_once_with("*/00log.txt")

    def test_parse_gc_extracts_expected_fields(self):
        collector = self.make_collector(MagicMock())

        parsed = collector.parse_gc(
            "fps_60_on_BM_open_world_boss_vq_ultra_res_2560x1440_Vulkan"
        )

        self.assertEqual(parsed["fps"], "fps_60")
        self.assertEqual(parsed["vsync"], "on")
        self.assertEqual(parsed["perf"], "BM")
        self.assertEqual(parsed["scene"], "open_world_boss")
        self.assertEqual(parsed["vq"], "vq_ultra")
        self.assertEqual(parsed["resolution"], "res_2560x1440")
        self.assertEqual(parsed["api"], "Vulkan")

    def test_parse_config_returns_round_config_for_current_config_line(self):
        collector = self.make_collector(MagicMock())
        line = (
            "12:34:56.789 Current_Config="
            "OS(2340x1080)-"
            "GC(fps_60_on_BM_open_world_boss_vq_ultra_res_2560x1440_Vulkan)-"
            "GS(1920x1080)-"
            "PS(very_high)-"
            "HWFPS(60)\n"
        )

        config = collector.parse_config(line)

        self.assertEqual(
            config.raw_line,
            line.strip(),
        )
        self.assertEqual(config.os_res, "2340x1080")
        self.assertEqual(
            config.gc,
            "fps_60_on_BM_open_world_boss_vq_ultra_res_2560x1440_Vulkan",
        )
        self.assertEqual(config.gs_res, "1920x1080")
        self.assertEqual(config.ps_res, "very_high")
        self.assertEqual(config.hwfps, "60")
        self.assertEqual(config.fps, "fps_60")
        self.assertEqual(config.vsync, "on")
        self.assertEqual(config.perf, "BM")
        self.assertEqual(config.scene, "open_world_boss")
        self.assertEqual(config.vq, "vq_ultra")
        self.assertEqual(config.resolution, "res_2560x1440")
        self.assertEqual(config.api, "Vulkan")
        self.assertTrue(config.parsed_at)
        self.assertIsInstance(datetime.fromisoformat(config.parsed_at), datetime)

    def test_parse_config_returns_default_config_when_line_does_not_match(self):
        collector = self.make_collector(MagicMock())
        line = "Current state changed but no config payload\n"

        config = collector.parse_config(line)

        self.assertEqual(config.raw_line, line.strip())
        self.assertEqual(config.os_res, "")
        self.assertEqual(config.gc, "")
        self.assertEqual(config.gs_res, "")
        self.assertEqual(config.ps_res, "")
        self.assertEqual(config.hwfps, "")
        self.assertEqual(config.fps, "")
        self.assertEqual(config.vsync, "")
        self.assertEqual(config.perf, "")
        self.assertEqual(config.scene, "")
        self.assertEqual(config.vq, "")
        self.assertEqual(config.resolution, "")
        self.assertEqual(config.api, "")
        self.assertTrue(config.parsed_at)
        self.assertIsInstance(datetime.fromisoformat(config.parsed_at), datetime)


class TestParseFolderMeta(unittest.TestCase):
    @staticmethod
    def make_collector() -> QGTFCollector:
        collector = QGTFCollector.__new__(QGTFCollector)
        collector.qgtf_log_root = MagicMock()
        return collector

    def test_extracts_game_device_serial(self):
        collector = self.make_collector()
        log_file = MagicMock()
        log_file.parent.name = "20260415_143000_GenshinImpact-SM8650-abc123"

        game, device, serial = collector.parse_folder_meta(log_file)

        self.assertEqual(game, "GenshinImpact")
        self.assertEqual(device, "SM8650")
        self.assertEqual(serial, "abc123")

    def test_returns_empty_when_folder_has_no_dashes(self):
        collector = self.make_collector()
        log_file = MagicMock()
        log_file.parent.name = "somefolder"

        game, device, serial = collector.parse_folder_meta(log_file)

        self.assertEqual(game, "")
        self.assertEqual(device, "")
        self.assertEqual(serial, "")

    def test_handles_game_name_with_dashes(self):
        collector = self.make_collector()
        log_file = MagicMock()
        log_file.parent.name = "20260415_143000_Honor-of-Kings-SM8650-serial99"

        game, device, serial = collector.parse_folder_meta(log_file)

        self.assertEqual(game, "Honor-of-Kings")
        self.assertEqual(device, "SM8650")
        self.assertEqual(serial, "serial99")


class TestExtractLineTs(unittest.TestCase):
    @staticmethod
    def make_collector() -> QGTFCollector:
        collector = QGTFCollector.__new__(QGTFCollector)
        return collector

    def test_extracts_timestamp_from_valid_line(self):
        collector = self.make_collector()

        ts = collector.extract_line_ts("12:34:56.789 Record begin......")

        self.assertEqual(ts, "12:34:56.789")

    def test_returns_fallback_when_no_timestamp(self):
        collector = self.make_collector()

        ts = collector.extract_line_ts("no timestamp here")

        # Fallback is HH:MM:SS.mmm format
        self.assertRegex(ts, r"\d{2}:\d{2}:\d{2}\.\d{3}")

    def test_extracts_first_timestamp_when_multiple(self):
        collector = self.make_collector()

        ts = collector.extract_line_ts("11:22:33.444 some text 55:66:77.888")

        self.assertEqual(ts, "11:22:33.444")


class TestMakeRoundStem(unittest.TestCase):
    @staticmethod
    def make_collector(prefix: str = "node_dataset") -> QGTFCollector:
        collector = QGTFCollector.__new__(QGTFCollector)
        collector.prefix = prefix
        return collector

    def test_builds_stem_with_all_parts(self):
        from dvfs_rl.data.collector import RoundConfig

        collector = self.make_collector()
        config = RoundConfig(fps="fps_60", scene="open_world", api="Vulkan")

        stem = collector.make_round_stem(5, config, "GenshinImpact")

        self.assertEqual(stem, "node_dataset_r005_GenshinImpact_fps_60_open_world_Vulkan")

    def test_omits_empty_and_na_parts(self):
        from dvfs_rl.data.collector import RoundConfig

        collector = self.make_collector()
        config = RoundConfig(fps="", scene="", api="Vulkan")

        stem = collector.make_round_stem(1, config, "")

        self.assertEqual(stem, "node_dataset_r001_Vulkan")

    def test_sanitizes_special_characters(self):
        from dvfs_rl.data.collector import RoundConfig

        collector = self.make_collector()
        config = RoundConfig(fps="fps 60!", scene="boss@arena", api="GL")

        stem = collector.make_round_stem(0, config, "Game Name!")

        self.assertNotIn(" ", stem)
        self.assertNotIn("!", stem)
        self.assertNotIn("@", stem)


class _RoundTestBase(unittest.TestCase):
    """Shared helper for start_round / stop_round tests."""

    @staticmethod
    def make_collector() -> QGTFCollector:
        collector = QGTFCollector.__new__(QGTFCollector)
        collector.prefix = "node_dataset"
        collector.warmup_s = 5
        collector.rl_parse_script = Path("parse.py")
        collector.out_dir = Path("/tmp/out")
        collector.results = []
        collector.round_idx = 0
        collector.current_round = None
        collector.current_config = RoundConfig(
            gc="fps_60_on_BM_boss_vq_ultra_res_1080_Vulkan",
            fps="fps_60", scene="boss", api="Vulkan",
        )
        # Mock log file with folder metadata
        log_file = MagicMock(spec=Path)
        log_file.parent.name = "20260415_143000_GenshinImpact-SM8650-abc123"
        log_file.__str__ = lambda self: "/logs/20260415_143000_GenshinImpact-SM8650-abc123/00log.txt"
        collector.current_log_file = log_file
        # Mock device
        collector.device = MagicMock()
        collector.device.stop_collection.return_value = "STATUS OK"
        collector.device.pull_bin.return_value = None
        # Mock save_manifest
        collector.save_manifest = MagicMock()
        collector.last_line_time = 0.0
        return collector


class TestStartRound(_RoundTestBase):
    def test_creates_round_record_and_starts_collection(self):
        collector = self.make_collector()

        collector.start_round("12:00:01.000 Record begin......")

        self.assertEqual(collector.round_idx, 1)
        self.assertIsNotNone(collector.current_round)
        self.assertEqual(collector.current_round.status, "running")
        self.assertEqual(collector.current_round.begin_ts, "12:00:01.000")
        self.assertEqual(collector.current_round.begin_line, "12:00:01.000 Record begin......")
        self.assertEqual(collector.current_round.game_name, "GenshinImpact")
        self.assertEqual(collector.current_round.device_name, "SM8650")
        self.assertEqual(collector.current_round.serial, "abc123")
        collector.device.start_collection.assert_called_once_with(prefix="node_dataset")

    def test_increments_round_idx_on_successive_calls(self):
        collector = self.make_collector()

        collector.start_round("12:00:01.000 Record begin......")
        # Simulate completing the round before starting a new one
        collector.current_round = None

        collector.start_round("12:05:00.000 Record begin......")

        self.assertEqual(collector.round_idx, 2)

    def test_overlapping_begin_forces_stop_of_previous_round(self):
        collector = self.make_collector()

        collector.start_round("12:00:01.000 Record begin......")
        first_round = collector.current_round

        # Second begin without stop
        collector.start_round("12:05:00.000 Record begin......")

        # First round saved with error status
        self.assertEqual(len(collector.results), 1)
        self.assertEqual(collector.results[0].status, "error: overlapping begin")
        self.assertIs(collector.results[0], first_round)
        # Device stop_collection called for the overlapping round
        collector.device.stop_collection.assert_called()
        # New round is active
        self.assertEqual(collector.round_idx, 2)
        self.assertEqual(collector.current_round.status, "running")

    def test_raises_if_no_log_file(self):
        collector = self.make_collector()
        collector.current_log_file = None

        with self.assertRaises(RuntimeError):
            collector.start_round("12:00:01.000 Record begin......")

    def test_config_stored_as_dict(self):
        collector = self.make_collector()

        collector.start_round("12:00:01.000 Record begin......")

        self.assertIsInstance(collector.current_round.config, dict)
        self.assertEqual(collector.current_round.config["fps"], "fps_60")


class TestStopRound(_RoundTestBase):
    def test_ignores_stop_without_active_round(self):
        collector = self.make_collector()

        collector.stop_round("12:10:00.000 Record stop......")

        self.assertEqual(len(collector.results), 0)
        collector.device.stop_collection.assert_not_called()

    def test_stops_collection_and_saves_round(self):
        collector = self.make_collector()
        collector.start_round("12:00:01.000 Record begin......")
        collector.device.start_collection.reset_mock()

        collector.stop_round("12:10:00.000 Record stop......")

        self.assertIsNone(collector.current_round)
        self.assertEqual(len(collector.results), 1)
        record = collector.results[0]
        self.assertEqual(record.stop_ts, "12:10:00.000")
        self.assertEqual(record.stop_line, "12:10:00.000 Record stop......")
        self.assertEqual(record.collector_status_line, "STATUS OK")
        collector.device.stop_collection.assert_called_once()
        collector.save_manifest.assert_called_once()

    def test_no_bin_sets_no_data_status(self):
        collector = self.make_collector()
        collector.device.pull_bin.return_value = None
        collector.start_round("12:00:01.000 Record begin......")

        collector.stop_round("12:10:00.000 Record stop......")

        record = collector.results[0]
        self.assertEqual(record.status, "no_data")
        self.assertFalse(record.validation["valid"])

    def test_valid_bin_sets_ok_status(self):
        collector = self.make_collector()
        fake_bin = Path("/tmp/out/test-RL.bin")
        fake_csv = Path("/tmp/out/test-RL.csv")
        collector.device.pull_bin.return_value = fake_bin
        collector.device.parse_bin.return_value = (
            fake_csv,
            {"valid": True, "n_frames": 100},
        )
        collector.start_round("12:00:01.000 Record begin......")

        collector.stop_round("12:10:00.000 Record stop......")

        record = collector.results[0]
        self.assertEqual(record.status, "ok")
        self.assertEqual(record.bin_file, str(fake_bin))
        self.assertEqual(record.csv_file, str(fake_csv))
        self.assertTrue(record.validation["valid"])
        collector.device.parse_bin.assert_called_once()

    def test_invalid_bin_sets_invalid_status(self):
        collector = self.make_collector()
        fake_bin = Path("/tmp/out/test-RL.bin")
        fake_csv = Path("/tmp/out/test-RL.csv")
        collector.device.pull_bin.return_value = fake_bin
        collector.device.parse_bin.return_value = (
            fake_csv,
            {"valid": False, "error": "too few frames"},
        )
        collector.start_round("12:00:01.000 Record begin......")

        collector.stop_round("12:10:00.000 Record stop......")

        record = collector.results[0]
        self.assertEqual(record.status, "invalid")

    def test_full_begin_stop_cycle(self):
        """End-to-end: begin → stop produces exactly one result with round_idx=1."""
        collector = self.make_collector()
        collector.device.pull_bin.return_value = None

        collector.start_round("12:00:01.000 Record begin......")
        collector.stop_round("12:10:00.000 Record stop......")

        self.assertEqual(len(collector.results), 1)
        self.assertEqual(collector.results[0].round_idx, 1)
        self.assertIsNone(collector.current_round)
        self.assertEqual(collector.round_idx, 1)

class TestUpdatePostRoundMarkers(_RoundTestBase):
    def test_sets_result_generated_on_active_round(self):
        collector = self.make_collector()
        collector.start_round("12:00:01.000 Record begin......")

        collector.update_post_round_markers("12:01:00.000 Generate round test result done")

        self.assertTrue(collector.current_round.result_generated)

    def test_sets_min_fps_threshold(self):
        collector = self.make_collector()
        collector.start_round("12:00:01.000 Record begin......")

        collector.update_post_round_markers("12:01:00.000 Min FPS TH 30")

        self.assertEqual(collector.current_round.min_fps_threshold, 30)

    def test_sets_kill_line(self):
        collector = self.make_collector()
        collector.start_round("12:00:01.000 Record begin......")

        collector.update_post_round_markers("12:01:00.000 Kill com.game.app")

        self.assertEqual(collector.current_round.kill_line, "12:01:00.000 Kill com.game.app")

    def test_sets_cooldown_seen(self):
        collector = self.make_collector()
        collector.start_round("12:00:01.000 Record begin......")

        collector.update_post_round_markers("12:01:00.000 Waiting temperature back to init")

        self.assertTrue(collector.current_round.cooldown_seen)

    def test_falls_back_to_last_result_when_no_active_round(self):
        collector = self.make_collector()
        collector.device.pull_bin.return_value = None
        collector.start_round("12:00:01.000 Record begin......")
        collector.stop_round("12:10:00.000 Record stop......")

        collector.update_post_round_markers("12:11:00.000 Generate round test result done")

        self.assertTrue(collector.results[-1].result_generated)

    def test_noop_when_no_round_and_no_results(self):
        collector = self.make_collector()

        collector.update_post_round_markers("12:01:00.000 Generate round test result done")

        self.assertEqual(len(collector.results), 0)

    def test_multiple_tags_in_one_line(self):
        collector = self.make_collector()
        collector.start_round("12:00:01.000 Record begin......")

        collector.update_post_round_markers(
            "12:01:00.000 Kill com.game.app Waiting temperature back to init"
        )

        self.assertEqual(collector.current_round.kill_line,
                         "12:01:00.000 Kill com.game.app Waiting temperature back to init")
        self.assertTrue(collector.current_round.cooldown_seen)


class TestHandleLine(_RoundTestBase):
    def test_blank_line_is_ignored(self):
        collector = self.make_collector()
        old_time = collector.last_line_time

        collector.handle_line("   \n")

        # last_line_time updated but nothing else happens
        self.assertGreaterEqual(collector.last_line_time, old_time)
        self.assertIsNone(collector.current_round)

    def test_config_line_updates_current_config(self):
        collector = self.make_collector()
        line = (
            "12:34:56.789 Current_Config="
            "OS(2340x1080)-"
            "GC(fps_60_on_BM_open_world_boss_vq_ultra_res_2560x1440_Vulkan)-"
            "GS(1920x1080)-"
            "PS(very_high)-"
            "HWFPS(60)\n"
        )

        collector.handle_line(line)

        self.assertEqual(collector.current_config.fps, "fps_60")
        self.assertEqual(collector.current_config.hwfps, "60")

    def test_record_begin_dispatches_to_start_round(self):
        collector = self.make_collector()

        collector.handle_line("12:00:01.000 Record begin......\n")

        self.assertIsNotNone(collector.current_round)
        self.assertEqual(collector.round_idx, 1)

    def test_record_stop_dispatches_to_stop_round(self):
        collector = self.make_collector()
        collector.device.pull_bin.return_value = None
        collector.start_round("12:00:01.000 Record begin......")

        collector.handle_line("12:10:00.000 Record stop......\n")

        self.assertIsNone(collector.current_round)
        self.assertEqual(len(collector.results), 1)

    def test_post_round_tag_dispatches_to_update_markers(self):
        collector = self.make_collector()
        collector.start_round("12:00:01.000 Record begin......")

        collector.handle_line("12:01:00.000 Generate round test result done\n")

        self.assertTrue(collector.current_round.result_generated)

    def test_config_during_active_round_updates_config_and_continues(self):
        collector = self.make_collector()
        collector.start_round("12:00:01.000 Record begin......")
        line = (
            "12:05:00.000 Current_Config="
            "OS(1080x2400)-"
            "GC(fps_30_off_LM_city_vq_low_res_720x1280_OpenGL)-"
            "GS(720x1280)-"
            "PS(low)-"
            "HWFPS(30)\n"
        )

        collector.handle_line(line)

        self.assertEqual(collector.current_config.fps, "fps_30")
        self.assertEqual(collector.current_config.hwfps, "30")


class _FollowTestBase(_RoundTestBase):
    """Extended helper that adds follow()-specific state."""

    @staticmethod
    def make_collector() -> "QGTFCollector":
        collector = _RoundTestBase.make_collector()
        collector.current_fp = None
        collector.last_line_time = 0.0
        collector.max_rounds = 0
        collector.read_existing = False
        collector._attached_once = False
        collector.poll_interval = 0.0
        collector.idle_timeout = 300
        collector.qgtf_log_root = MagicMock()
        return collector


class TestFollow(_FollowTestBase):
    @patch("dvfs_rl.data.collector.time")
    def test_exits_on_idle_timeout(self, mock_time):
        collector = self.make_collector()
        # Simulate: time advances past idle_timeout on each call
        call_count = [0]
        def fake_time():
            call_count[0] += 1
            return float(call_count[0] * 1000)
        mock_time.time = fake_time
        mock_time.sleep = MagicMock()

        # switch_log returns a file that yields empty lines
        fake_fp = MagicMock()
        fake_fp.readline.return_value = ""
        collector.current_fp = fake_fp
        collector.switch_log_if_needed = MagicMock()
        collector.last_line_time = 0.0
        collector.idle_timeout = 10

        collector.follow()

        collector.save_manifest.assert_called()

    @patch("dvfs_rl.data.collector.time")
    def test_exits_on_max_rounds(self, mock_time):
        collector = self.make_collector()
        collector.max_rounds = 1
        mock_time.time = MagicMock(return_value=1.0)
        mock_time.sleep = MagicMock()

        config_line = (
            "12:34:56.789 Current_Config="
            "OS(2340x1080)-"
            "GC(fps_60_on_BM_boss_vq_ultra_res_1080_Vulkan)-"
            "GS(1920x1080)-"
            "PS(very_high)-"
            "HWFPS(60)\n"
        )
        lines = iter([
            config_line,
            "12:00:01.000 Record begin......\n",
            "12:10:00.000 Record stop......\n",
        ])
        fake_fp = MagicMock()
        fake_fp.readline = lambda: next(lines, "")
        collector.current_fp = fake_fp
        collector.switch_log_if_needed = MagicMock()

        collector.follow()

        self.assertEqual(len(collector.results), 1)
        collector.save_manifest.assert_called()

    @patch("dvfs_rl.data.collector.time")
    def test_timeout_forces_active_round_stop(self, mock_time):
        collector = self.make_collector()
        collector.idle_timeout = 5
        call_count = [0]
        def fake_time():
            call_count[0] += 1
            return float(call_count[0] * 1000)
        mock_time.time = fake_time
        mock_time.sleep = MagicMock()

        lines = iter([
            "12:00:01.000 Record begin......\n",
            "",  # triggers timeout path
        ])
        fake_fp = MagicMock()
        fake_fp.readline = lambda: next(lines, "")
        collector.current_fp = fake_fp
        collector.switch_log_if_needed = MagicMock()

        collector.follow()

        # The active round should have been force-stopped
        self.assertEqual(len(collector.results), 1)
        collector.save_manifest.assert_called()

    @patch("dvfs_rl.data.collector.time")
    def test_polls_when_no_log_file(self, mock_time):
        collector = self.make_collector()
        collector.idle_timeout = 0.001
        call_count = [0]
        def fake_time():
            call_count[0] += 1
            return float(call_count[0] * 1000)
        mock_time.time = fake_time
        mock_time.sleep = MagicMock()

        # current_fp stays None, switch_log does nothing
        collector.switch_log_if_needed = MagicMock()
        collector.current_fp = None

        # Need to break the loop - set idle_timeout very low
        # The loop will poll once (current_fp is None), sleep, then
        # on next iteration current_fp is still None. We need to break it.
        # Let's make switch_log set a fp on second call that returns empty
        call_idx = [0]
        def switch_side_effect():
            call_idx[0] += 1
            if call_idx[0] >= 2:
                fake_fp = MagicMock()
                fake_fp.readline.return_value = ""
                collector.current_fp = fake_fp
        collector.switch_log_if_needed = MagicMock(side_effect=switch_side_effect)

        collector.follow()

        # Should have called sleep at least once while waiting for fp
        mock_time.sleep.assert_called()


class TestSwitchLogIfNeeded(unittest.TestCase):
    @staticmethod
    def make_collector() -> "QGTFCollector":
        collector = QGTFCollector.__new__(QGTFCollector)
        collector.qgtf_log_root = MagicMock()
        collector.current_log_file = None
        collector.current_fp = None
        collector._attached_once = False
        collector.read_existing = False
        return collector

    def test_noop_when_no_log_found(self):
        collector = self.make_collector()
        collector.find_latest_log_file = MagicMock(return_value=None)

        collector.switch_log_if_needed()

        self.assertIsNone(collector.current_fp)
        self.assertIsNone(collector.current_log_file)

    def test_opens_new_log_and_seeks_to_end(self):
        collector = self.make_collector()
        fake_path = MagicMock(spec=Path)
        fake_fp = MagicMock()
        fake_path.open.return_value = fake_fp
        collector.find_latest_log_file = MagicMock(return_value=fake_path)

        collector.switch_log_if_needed()

        self.assertIs(collector.current_fp, fake_fp)
        self.assertIs(collector.current_log_file, fake_path)
        fake_fp.seek.assert_called_once()
        self.assertTrue(collector._attached_once)

    def test_skips_when_same_log_already_open(self):
        collector = self.make_collector()
        fake_path = MagicMock(spec=Path)
        fake_fp = MagicMock()
        collector.current_log_file = fake_path
        collector.current_fp = fake_fp
        collector.find_latest_log_file = MagicMock(return_value=fake_path)

        collector.switch_log_if_needed()

        fake_path.open.assert_not_called()

    def test_closes_old_fp_when_switching(self):
        collector = self.make_collector()
        old_fp = MagicMock()
        collector.current_fp = old_fp
        collector.current_log_file = MagicMock(spec=Path)

        new_path = MagicMock(spec=Path)
        new_fp = MagicMock()
        new_path.open.return_value = new_fp
        collector.find_latest_log_file = MagicMock(return_value=new_path)

        collector.switch_log_if_needed()

        old_fp.close.assert_called_once()
        self.assertIs(collector.current_fp, new_fp)

    def test_seeks_to_start_when_read_existing(self):
        collector = self.make_collector()
        collector.read_existing = True
        fake_path = MagicMock(spec=Path)
        fake_fp = MagicMock()
        fake_path.open.return_value = fake_fp
        collector.find_latest_log_file = MagicMock(return_value=fake_path)

        collector.switch_log_if_needed()

        fake_fp.seek.assert_called_once_with(0)


class TestRunCollection(unittest.TestCase):
    @staticmethod
    def make_collector() -> QGTFCollector:
        collector = QGTFCollector.__new__(QGTFCollector)
        collector.qgtf_log_root = MagicMock()
        collector.out_dir = MagicMock()
        collector.results = []
        collector.round_idx = 0
        collector.current_round = None
        collector.current_config = RoundConfig()
        collector.current_log_file = None
        collector.current_fp = None
        collector.last_line_time = 0.0
        collector.max_rounds = 0
        collector.read_existing = False
        collector.idle_timeout = 300
        collector._attached_once = False
        collector.poll_interval = 0.2
        collector.follow = MagicMock()
        collector.save_manifest = MagicMock()
        return collector

    def test_run_collection_calls_follow(self):
        collector = self.make_collector()

        result = collector.run_collection()

        collector.follow.assert_called_once()
        self.assertIs(result, collector.results)

    def test_run_collection_sets_max_rounds(self):
        collector = self.make_collector()

        collector.run_collection(n_rounds=5)

        self.assertEqual(collector.max_rounds, 5)
        collector.follow.assert_called_once()

    def test_run_collection_zero_n_rounds_keeps_default(self):
        collector = self.make_collector()
        collector.max_rounds = 10

        collector.run_collection(n_rounds=0)

        self.assertEqual(collector.max_rounds, 10)

    def test_run_collection_sets_idle_timeout(self):
        collector = self.make_collector()

        collector.run_collection(idle_timeout_s=60)

        self.assertEqual(collector.idle_timeout, 60)

    def test_run_collection_zero_idle_timeout_keeps_default(self):
        collector = self.make_collector()
        collector.idle_timeout = 300

        collector.run_collection(idle_timeout_s=0)

        self.assertEqual(collector.idle_timeout, 300)

    def test_run_collection_sets_read_existing(self):
        collector = self.make_collector()

        collector.run_collection(read_existing=True)

        self.assertTrue(collector.read_existing)

    def test_run_collection_all_params(self):
        collector = self.make_collector()

        result = collector.run_collection(
            n_rounds=3,
            idle_timeout_s=120,
            read_existing=True,
        )

        self.assertEqual(collector.max_rounds, 3)
        self.assertEqual(collector.idle_timeout, 120)
        self.assertTrue(collector.read_existing)
        collector.follow.assert_called_once()
        self.assertIs(result, collector.results)

    def test_run_collection_returns_results_from_follow(self):
        collector = self.make_collector()
        fake_record = RoundRecord(
            round_idx=0, log_file="f", log_dir="d", log_folder="l", status="ok"
        )
        def side_effect():
            collector.results.append(fake_record)
        collector.follow = MagicMock(side_effect=side_effect)

        result = collector.run_collection(n_rounds=1)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].status, "ok")


# ---------------------------------------------------------------------------
# Dummy-log-based integration tests
# ---------------------------------------------------------------------------

DUMMY_CONFIG_LINE = (
    "10:00:01.000 Current_Config="
    "OS(1080x2400)-"
    "GC(fps_60_vsync_on_perf_high_scene1_vq_high_res_1080p_Vulkan)-"
    "GS(1)-PS(1)-HWFPS(60)"
)
DUMMY_BEGIN_LINE = "10:00:02.000 Record begin......"
DUMMY_STOP_LINE = "10:00:30.000 Record stop......"

DUMMY_LOG_LINES = [
    DUMMY_CONFIG_LINE,
    DUMMY_BEGIN_LINE,
    DUMMY_STOP_LINE,
]


class TestDummyLogParseConfig(unittest.TestCase):
    """parse_config with the exact Current_Config line from the task spec."""

    @staticmethod
    def make_collector() -> QGTFCollector:
        collector = QGTFCollector.__new__(QGTFCollector)
        collector.qgtf_log_root = MagicMock()
        return collector

    def test_parse_config_extracts_os_resolution(self):
        collector = self.make_collector()
        config = collector.parse_config(DUMMY_CONFIG_LINE)
        self.assertEqual(config.os_res, "1080x2400")

    def test_parse_config_extracts_gc_string(self):
        collector = self.make_collector()
        config = collector.parse_config(DUMMY_CONFIG_LINE)
        self.assertEqual(
            config.gc,
            "fps_60_vsync_on_perf_high_scene1_vq_high_res_1080p_Vulkan",
        )

    def test_parse_config_extracts_gs_and_ps(self):
        collector = self.make_collector()
        config = collector.parse_config(DUMMY_CONFIG_LINE)
        self.assertEqual(config.gs_res, "1")
        self.assertEqual(config.ps_res, "1")

    def test_parse_config_extracts_hwfps(self):
        collector = self.make_collector()
        config = collector.parse_config(DUMMY_CONFIG_LINE)
        self.assertEqual(config.hwfps, "60")

    def test_parse_config_stores_raw_line(self):
        collector = self.make_collector()
        config = collector.parse_config(DUMMY_CONFIG_LINE)
        self.assertEqual(config.raw_line, DUMMY_CONFIG_LINE.strip())

    def test_parse_config_has_parsed_at_timestamp(self):
        collector = self.make_collector()
        config = collector.parse_config(DUMMY_CONFIG_LINE)
        self.assertTrue(config.parsed_at)
        self.assertIsInstance(datetime.fromisoformat(config.parsed_at), datetime)


class TestDummyLogParseGC(unittest.TestCase):
    """parse_gc with the GC token from the dummy log."""

    GC_STR = "fps_60_vsync_on_perf_high_scene1_vq_high_res_1080p_Vulkan"

    @staticmethod
    def make_collector() -> QGTFCollector:
        collector = QGTFCollector.__new__(QGTFCollector)
        collector.qgtf_log_root = MagicMock()
        return collector

    def test_fps_field(self):
        collector = self.make_collector()
        parsed = collector.parse_gc(self.GC_STR)
        self.assertEqual(parsed["fps"], "fps_60")

    def test_vsync_field(self):
        collector = self.make_collector()
        parsed = collector.parse_gc(self.GC_STR)
        self.assertEqual(parsed["vsync"], "vsync")

    def test_perf_field(self):
        collector = self.make_collector()
        parsed = collector.parse_gc(self.GC_STR)
        self.assertEqual(parsed["perf"], "on")

    def test_scene_field(self):
        collector = self.make_collector()
        parsed = collector.parse_gc(self.GC_STR)
        self.assertEqual(parsed["scene"], "perf_high_scene1")

    def test_vq_field(self):
        collector = self.make_collector()
        parsed = collector.parse_gc(self.GC_STR)
        self.assertEqual(parsed["vq"], "vq_high")

    def test_resolution_field(self):
        collector = self.make_collector()
        parsed = collector.parse_gc(self.GC_STR)
        self.assertEqual(parsed["resolution"], "res_1080p")

    def test_api_field(self):
        collector = self.make_collector()
        parsed = collector.parse_gc(self.GC_STR)
        self.assertEqual(parsed["api"], "Vulkan")


class TestDummyLogHandleLine(unittest.TestCase):
    """handle_line dispatch with mock device, feeding dummy log lines."""

    @staticmethod
    def make_collector() -> QGTFCollector:
        collector = QGTFCollector.__new__(QGTFCollector)
        collector.qgtf_log_root = MagicMock()
        collector.out_dir = MagicMock()
        collector.results = []
        collector.round_idx = 0
        collector.current_round = None
        collector.current_config = RoundConfig()
        collector.current_log_file = MagicMock(spec=Path)
        collector.current_log_file.parent.name = "20260415_143000_TestGame-SM8650-abc123"
        collector.current_fp = MagicMock()
        collector.last_line_time = 0.0
        collector.max_rounds = 0
        collector.read_existing = False
        collector.idle_timeout = 300
        collector._attached_once = False
        collector.poll_interval = 0.2
        collector.prefix = "node_dataset"
        collector.warmup_s = 5
        collector.rl_parse_script = MagicMock()
        collector.device = MagicMock()
        collector.device.pull_bin.return_value = None
        collector.save_manifest = MagicMock()
        return collector

    def test_config_line_updates_current_config(self):
        collector = self.make_collector()
        collector.handle_line(DUMMY_CONFIG_LINE)
        self.assertEqual(collector.current_config.os_res, "1080x2400")
        self.assertEqual(
            collector.current_config.gc,
            "fps_60_vsync_on_perf_high_scene1_vq_high_res_1080p_Vulkan",
        )

    def test_begin_line_starts_round(self):
        collector = self.make_collector()
        collector.handle_line(DUMMY_CONFIG_LINE)
        collector.handle_line(DUMMY_BEGIN_LINE)
        self.assertIsNotNone(collector.current_round)
        self.assertEqual(collector.current_round.round_idx, 1)
        self.assertEqual(collector.current_round.status, "running")
        collector.device.start_collection.assert_called_once()

    def test_stop_line_completes_round(self):
        collector = self.make_collector()
        collector.handle_line(DUMMY_CONFIG_LINE)
        collector.handle_line(DUMMY_BEGIN_LINE)
        collector.handle_line(DUMMY_STOP_LINE)
        self.assertIsNone(collector.current_round)
        self.assertEqual(len(collector.results), 1)
        collector.device.stop_collection.assert_called_once()

    def test_full_dummy_log_sequence(self):
        collector = self.make_collector()
        for line in DUMMY_LOG_LINES:
            collector.handle_line(line)
        self.assertEqual(len(collector.results), 1)
        self.assertIsNone(collector.current_round)
        self.assertEqual(collector.results[0].begin_ts, "10:00:02.000")
        self.assertEqual(collector.results[0].stop_ts, "10:00:30.000")

    def test_last_line_time_updated_on_each_line(self):
        collector = self.make_collector()
        for line in DUMMY_LOG_LINES:
            collector.handle_line(line)
        self.assertGreater(collector.last_line_time, 0.0)


class TestFindLatestLogFileWithTempDir(unittest.TestCase):
    """find_latest_log_file using a temp directory with mock log files."""

    def test_finds_newest_log_in_temp_dir(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            old_dir = root / "20260101_120000_Game-Dev-S1"
            old_dir.mkdir()
            old_log = old_dir / "00log.txt"
            old_log.write_text("old log", encoding="utf-8")

            new_dir = root / "20260102_120000_Game-Dev-S2"
            new_dir.mkdir()
            new_log = new_dir / "00log.txt"
            new_log.write_text("new log", encoding="utf-8")

            collector = QGTFCollector.__new__(QGTFCollector)
            collector.qgtf_log_root = root

            result = collector.find_latest_log_file()

            self.assertIsNotNone(result)
            self.assertEqual(result.name, "00log.txt")
            self.assertIn("20260102", str(result))
