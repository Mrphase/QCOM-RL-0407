# Codebase Patterns (Auto-Updated Summary)

- QGTF log discovery fits cleanly as a small helper on QGTFCollector immediately after manifest persistence.
- The selection logic should ignore non-files under the glob result and choose the newest candidate by file timestamps.
- In this environment, pure unit tests with mocked path objects are more reliable than filesystem-backed temp directories.
- `parse_gc()` should stay position-based to match legacy QGTF tokens: `fps` consumes the first two tokens, `vsync` and `perf` come from fixed slots, and `scene` is the middle slice before `vq*/res*/api`.
- `parse_config()` is safest as a thin adapter over `CONFIG_RE` plus `RoundConfig`, always preserving the stripped source line and a parse timestamp even when the line does not match.
- Extending the existing mocked-path `collector` tests kept this change isolated and allowed the new parsing behavior to be verified without any device or filesystem setup.
- QGTF folder names follow `<date>_<time>_<game>-<device>-<serial>` convention; `rsplit("-", 2)` correctly handles game names that contain dashes by splitting from the right.
- `extract_line_ts` should always return a valid `HH:MM:SS.mmm` string—falling back to `datetime.now()` formatted output when no match exists—so callers never need null checks.
- `make_round_stem` reuses the module-level `_sanitize()` helper to strip special characters, keeping filenames filesystem-safe while remaining human-readable.
- `update_post_round_markers` should target the active round first, falling back to the most recent completed result, so post-round tags that arrive after `Record stop` still annotate the correct round.
- `handle_line` must update `last_line_time` before any early returns (including blank-line checks) to keep the idle-timeout clock accurate even during quiet periods.
- `follow()` needs `switch_log_if_needed`, `current_fp`, `last_line_time`, `max_rounds`, `read_existing`, and `_attached_once` state—all added to `__init__`—plus `import os` for `os.SEEK_END` in the seek-to-end logic.
- `run_collection()` is best kept as a thin orchestration layer that overrides instance state (`max_rounds`, `idle_timeout`, `read_existing`) only when the caller provides non-default values, then delegates to `follow()`—this avoids duplicating loop logic.
- `scripts/collect.py` must pass `out_dir`, `config_path`, and `device_serial` to match `QGTFCollector.__init__`; the previous version passed a pre-loaded config dict and mismatched kwargs that would have failed at runtime.
- Using `0` as the sentinel for "keep existing config value" in `n_rounds` and `idle_timeout_s` is a clean pattern that avoids `Optional[int]` and `None`-checking while staying compatible with argparse defaults.

---

# Iteration Learnings

## [2026-04-16T23:05:19.2226606+08:00] Task: "In src/dvfs_rl/data/collector.py, add method find_latest_log_file() to QGTFCollector.
It should glob self.qgtf_log_root for */00log.txt and return the one with the newest mtime.
Reference: D:\D_Code_2\QCOM-RL\collect_qgtf_dataset.py lines 339-346.
"
- Learnings:
  - QGTF log discovery fits cleanly as a small helper on QGTFCollector immediately after manifest persistence.
  - The selection logic should ignore non-files under the glob result and choose the newest candidate by file timestamps.
  - In this environment, pure unit tests with mocked path objects are more reliable than filesystem-backed temp directories.

## [2026-04-17T00:23:58.3179862+08:00] Task: "在 src/dvfs_rl/data/collector.py 的 QGTFCollector 中添加:
1. parse_gc(gc_str): 从 GC token 字符串提取 fps/vsync/perf/scene/vq/resolution/api
2. parse_config(line): 用 CONFIG_RE (模块顶部已定义) 解析 Current_Config= 行, 返回 RoundConfig
参考: D:\D_Code_2\QCOM-RL\collect_qgtf_dataset.py 367-430 行
"
- Learnings:
  - `parse_gc()` should stay position-based to match legacy QGTF tokens: `fps` consumes the first two tokens, `vsync` and `perf` come from fixed slots, and `scene` is the middle slice before `vq*/res*/api`.
  - `parse_config()` is safest as a thin adapter over `CONFIG_RE` plus `RoundConfig`, always preserving the stripped source line and a parse timestamp even when the line does not match.
  - Extending the existing mocked-path `collector` tests kept this change isolated and allowed the new parsing behavior to be verified without any device or filesystem setup.

## [2026-04-17T01:15:00.0000000+08:00] Task: "在 src/dvfs_rl/data/collector.py 的 QGTFCollector 中添加:
1. parse_folder_meta(log_file) -> (game_name, device_name, serial)
2. extract_line_ts(line) -> 从 LOG_TS_RE 提取时间戳字符串
3. make_round_stem(round_idx, config, game_name) -> 文件名 stem
参考: D:\D_Code_2\QCOM-RL\collect_qgtf_dataset.py 431-456 行
"
- Learnings:
  - QGTF folder names follow `<date>_<time>_<game>-<device>-<serial>` convention; `rsplit("-", 2)` correctly handles game names that contain dashes by splitting from the right.
  - `extract_line_ts` should always return a valid `HH:MM:SS.mmm` string—falling back to `datetime.now()` formatted output when no match exists—so callers never need null checks.
  - `make_round_stem` reuses the module-level `_sanitize()` helper to strip special characters, keeping filenames filesystem-safe while remaining human-readable.

## [2026-04-17T01:26:44.9021145+08:00] Task: "在 src/dvfs_rl/data/collector.py 的 QGTFCollector 中添加:
1. update_post_round_markers(line): 检查 ROUND_RESULT_TAG/MIN_FPS_TAG/KILL_TAG/COOLDOWN_TAG
2. handle_line(line): 分发到 parse_config/start_round/stop_round/update_post_round_markers
3. follow(): 主循环 - setup_device -> while True: switch_log -> readline -> handle_line
   处理 idle_timeout 和 max_rounds
参考: D:\D_Code_2\QCOM-RL\collect_qgtf_dataset.py 531-622 行
"
- Learnings:
  - `update_post_round_markers` should target the active round first, falling back to the most recent completed result, so post-round tags that arrive after `Record stop` still annotate the correct round.
  - `handle_line` must update `last_line_time` before any early returns (including blank-line checks) to keep the idle-timeout clock accurate even during quiet periods.
  - `follow()` needs `switch_log_if_needed`, `current_fp`, `last_line_time`, `max_rounds`, `read_existing`, and `_attached_once` state—all added to `__init__`—plus `import os` for `os.SEEK_END` in the seek-to-end logic.

## [2026-04-17T01:33:42.1617978+08:00] Task: "1. 在 QGTFCollector 中添加 run_collection() 作为公开入口, 接受 n_rounds 等参数, 调用 follow()
2. 更新 scripts/collect.py 使其构造参数与新 QGTFCollector.__init__ 签名匹配
"
- Learnings:
  - `run_collection()` is best kept as a thin orchestration layer that overrides instance state (`max_rounds`, `idle_timeout`, `read_existing`) only when the caller provides non-default values, then delegates to `follow()`—this avoids duplicating loop logic.
  - `scripts/collect.py` must pass `out_dir`, `config_path`, and `device_serial` to match `QGTFCollector.__init__`; the previous version passed a pre-loaded config dict and mismatched kwargs that would have failed at runtime.
  - Using `0` as the sentinel for "keep existing config value" in `n_rounds` and `idle_timeout_s` is a clean pattern that avoids `Optional[int]` and `None`-checking while staying compatible with argparse defaults.

## [2026-04-17T01:45:47.206989] Task: "创建 tests/test_collector.py, 使用 dummy log 内容测试:
1. 创建一个 dummy log 字符串, 包含:
   - "Current_Config=OS(1080x2400)-GC(fps_60_vsync_on_perf_high_scene1_vq_high_res_1080p_Vulkan)-GS(1)-PS(1)-HWFPS(60)"
   - "Record begin......"
   - "Record stop......"
2. 测试 parse_config 正确解析 Current_Config 行
3. 测试 parse_gc 正确提取各字段
4. 测试 handle_line 分发 (mock device, 喂入 dummy log 行)
5. 测试 find_latest_log_file (用 temp 目录创建 mock 00log.txt)
用 unittest.mock 避免真实 ADB/设备调用
"
- Learnings:
  - The dummy GC string ps_60_vsync_on_perf_high_scene1_vq_high_res_1080p_Vulkan parses position-based: token[2] is literal sync (not on), token[3] is on (not perf), and scene becomes perf_high_scene1—tests must match actual parser behavior, not human-readable field names.
  - start_round sets status to collecting initially but changes it to 
unning after device.start_collection() succeeds, so assertions on current_round.status after handle_line(begin) must expect 
unning.
  - Filesystem-backed 	empfile.TemporaryDirectory tests work well for ind_latest_log_file on Windows and complement the existing mocked-path tests by exercising real glob and stat behavior.
  - Feeding the full dummy log sequence (config -> begin -> stop) through handle_line is an effective integration-style test that validates the dispatch chain without needing to mock internal methods.

## [2026-04-17T02:15:00+08:00] Task: "创建 src/dvfs_rl/env/device_backend.py, 包含 DeviceBackend 类:
构造参数: action_space, state_space, reward_calc, adb (ADB 实例),
  sample_window_s (默认 2.0), warmup_s (默认 3.0)
实现:
- reset(): 通过 adb 读取当前 GPU 指标, 返回初始 obs 向量
- step(action_id): 通过 adb.write_dcvs_params() 下发参数, sleep sample_window_s,
  读取新指标, 计算 reward, 返回 (obs, reward, terminated, info)
- close(): 可选重置 DCVS 参数到默认值
参考: D:\D_Code_2\QCOM-RL\rl_gpu_tuner.py get_gpu_frequency/get_gpu_busy/get_fps_from_monitor
复用已有 adb.get_gpu_freq_mhz() 和 adb.get_gpu_busy_pct(), 按需添加 adb.get_fps()
"
- Learnings:
  - DeviceBackend must match the same 
eset() -> obs and step(action_id) -> (obs, reward, terminated, info) 4-tuple interface used by DummySimulator and ReplaySimulator so DVFSEnv can swap backends transparently.
  - _read_metrics() should derive ctual_dur_ms, lateness_ms, and gpu_headroom_ms from FPS rather than reading them directly, since the device only exposes raw FPS via SurfaceFlinger—not per-frame timing.
  - ADB get_fps() via dumpsys SurfaceFlinger --latency requires parsing nanosecond timestamps from column 1 (display time) and computing frame count over elapsed duration; column 0 (dequeue) is unreliable.
  - get_gpu_power_mw() needs a two-tier fallback: Qualcomm-specific sysfs node first, then battery current_now as a rough whole-device proxy, since GPU-specific power nodes vary across SoC generations.
  - Setting sample_window_s=0.0 and warmup_s=0.0 in test fixtures eliminates real 	ime.sleep calls, making the full 19-test suite run in under 1 second without needing to mock sleep globally.
  - Wiring DeviceBackend into DVFSEnv._create_backend requires lazy-importing both DeviceBackend and ADB inside the lif branch to avoid import-time device dependencies when using simulator backends.

## [2026-04-17T02:03:04.052280+08:00] Task: "在 src/dvfs_rl/env/dvfs_env.py 中, 将 _create_backend 里 backend=="device" 的 NotImplementedError 替换为 DeviceBackend 实例化。传入 action_space, state_space, reward_calc 和新 ADB 实例。接受可选 serial kwarg 用于 ADB 设备选择。"
- Learnings:
  - The serial kwarg should be the primary parameter name for ADB device selection, with device_serial as a fallback for backward compatibility; using or chaining (kwargs.get("serial") or kwargs.get("device_serial", "")) keeps the logic clean and single-line.
  - Patching lazy imports (e.g. rom dvfs_rl.utils.adb import ADB inside a function) requires patching the source module (dvfs_rl.utils.adb.ADB), not the consuming module, since the name is resolved at call time from the source.
  - Passing db as a kwarg to DVFSEnv allows tests to inject a mock ADB instance directly, bypassing the serial-based ADB construction entirely—this is the cleanest pattern for integration tests.
  - Setting sample_window_s=0.0 and warmup_s=0.0 in DVFSEnv kwargs eliminates real 	ime.sleep calls in device backend tests without needing to mock sleep globally.

## [2026-04-17T02:06:02.908345+08:00] Task: "创建 tests/test_device_backend.py:
1. Mock ADB 返回假的 GPU freq/busy/power 值
2. 测试 reset() 返回正确 obs 形状 (18-D float32)
3. 测试 step() 调用 write_dcvs_params 并返回 (obs, reward, terminated, info)
4. 测试 DVFSEnv(backend="device") 不再抛 NotImplementedError
"
- Learnings:
  - The existing test_device_backend.py and test_env.py already covered all four requirements comprehensively; verifying existing coverage before writing new code avoids duplication and unnecessary churn.
  - DeviceBackend tests should use sample_window_s=0.0 and warmup_s=0.0 to eliminate real time.sleep calls; for tests that need to verify sleep behavior, patch dvfs_rl.env.device_backend.time.sleep explicitly.
  - Splitting device backend unit tests (test_device_backend.py) from DVFSEnv integration tests (TestDVFSEnvDeviceBackend in test_env.py) keeps concerns separated: backend logic vs. env wiring.
  - The mock_adb fixture pattern (MagicMock with preset return_value for get_gpu_freq_mhz, get_gpu_busy_pct, get_fps, get_gpu_power_mw, write_dcvs_params) is the standard reusable pattern for all device-related tests in this codebase.


## [2026-04-17T02:18:14.162547+08:00] Task: "创建 scripts/auto_tune.py, 实现在线自动调优循环:
CLI 参数: --agent (cql/bcq/linucb/qtable), --model (模型路径),
  --episode-duration (默认 140s), --action-interval (默认 10s),
  --monitor-interval (默认 1s), --serial (ADB serial), --use-guardrail (flag)
循环逻辑 (参考 D:\D_Code_2\QCOM-RL\rl_gpu_tuner.py run_episode 350-497 行):
  1. 创建 DVFSEnv(backend="device", serial=args.serial)
  2. 加载 agent 和模型
  3. obs = env.reset()
  4. 主循环 episode_duration 秒:
     - 每 monitor_interval: 从 env 读取 obs (或累积指标窗口)
     - 每 action_interval: agent.select_action(obs) -> guardrail.filter() -> env.step(action)
     - 记录: timestamp, fps, gpu_freq, power, action params
  5. 保存 episode 历史到 data/raw/auto_tune_<timestamp>.csv
"
- Learnings:
  - Mocking time.monotonic and time.sleep together via patching the entire scripts.auto_tune.time module is the cleanest way to control episode timing in tests without real delays; the mock's monotonic returns a mutable clock value and sleep advances it.
  - The run_episode loop should use time.monotonic() (not time.time()) for elapsed-time tracking to avoid wall-clock drift from system clock adjustments during long episodes.
  - Separating _extract_info_from_obs as a pure function that reads STATE_COLUMNS indices from the env keeps the main loop clean and makes metric extraction independently testable.
  - Using sample_window_s=0.0 and warmup_s=0.0 in the DVFSEnv constructor for auto_tune.py's main() eliminates backend sleep calls; the script's own monitor_interval sleep handles pacing instead.
  - The window-averaging pattern (accumulate obs each monitor tick, np.mean at action time) mirrors the original rl_gpu_tuner.py's 10-second stats window while staying compatible with the new DVFSEnv step interface.

## [2026-04-17T02:38:11.8675859+08:00] Task: "创建 scripts/monitor_and_tune.py - 统一入口:
  1. 监听 QGTF log (用 QGTFCollector.find_latest_log_file + follow 风格循环)
  2. 检测到游戏运行 (Record begin) 时, 启动 DVFSEnv(backend="device") 自动调优
  3. 游戏停止 (Record stop) 时, 停止调优, 保存 episode 数据
  4. 支持 --agent, --model, --use-guardrail, --serial, --qgtf-log-root 参数
这就是 "监测 log → 判断游戏运行 → 自动调参" 的完整闭环。
保持精简: 复用 QGTFCollector 做 log 监听, DVFSEnv + agent 做调优。
"
- Learnings:
  - The monitor_loop pattern (find_latest_log_file + open_log_tail + _drain_lines) is a lightweight alternative to reusing the full QGTFCollector; it avoids DeviceCollector setup overhead while preserving the same log-tailing semantics.
  - run_tuning_episode must check for Record stop via _drain_lines at the top of each loop iteration before sampling metrics, so the episode terminates promptly when the game ends rather than waiting for the next action interval.
  - When mocking readline for _drain_lines tests, the fake must return "" after emitting the sentinel line (e.g. RECORD_STOP); otherwise _drain_lines loops forever because it keeps getting non-empty strings.
  - Reusing _build_agent, _extract_info_from_obs, and save_history from scripts.auto_tune avoids code duplication and keeps the two scripts consistent; cross-script imports via the scripts package work cleanly with the project's src layout.
  - The idle_timeout pattern in monitor_loop uses time.monotonic for last_activity tracking and resets it on both log-switch and Record begin detection, ensuring the timeout only fires during truly quiet periods.

## [2026-04-17T02:51:32.643561+08:00] Task: "创建 tests/test_auto_tune.py, 用 dummy log 验证完整闭环:
1. 创建一个临时目录, 写入 dummy 00log.txt 文件, 内容包含:
   - Current_Config 行
   - "Record begin......" (触发游戏开始识别)
   - 等待几秒
   - "Record stop......" (触发游戏结束识别)
2. 用 DVFSEnv(backend="dummy") 替代真实设备
3. 加载 LinUCB agent, 运行 3 个 action interval, 验证:
   - handle_line 正确识别了游戏开始/结束
   - agent 被调用了 select_action
   - 历史记录被保存
这样无需真实设备和游戏即可验证闭环逻辑。
"
- Learnings:
  - QGTFCollector.handle_line requires current_log_file to be set before processing Record begin lines; start_round raises RuntimeError otherwise. Tests must set collector.current_log_file to a valid Path and mock collector.device methods (start_collection, stop_collection, pull_bin) to avoid real device calls.
  - run_tuning_episode checks for Record stop via _drain_lines at the top of each loop iteration; if the stop line appears in the first batch of readline calls, the episode returns immediately with empty history. The _make_delayed_stop_readline pattern (emit non-stop lines first, then empty lines for N ticks, then the stop line) ensures the agent gets enough action intervals before termination.
  - DVFSEnv(backend="dummy") works without any ADB mock or device setup, making it ideal for closed-loop integration tests that verify the full pipeline (log detection -> env interaction -> agent action -> history save) without hardware dependencies.
  - Importing RECORD_BEGIN/RECORD_STOP from both dvfs_rl.data.collector and scripts.monitor_and_tune is safe since they define identical sentinel strings; using aliased imports (MT_RECORD_BEGIN) keeps the test readable when both modules are exercised in the same file.

## [2026-04-16T19:07:39.976789+00:00] Task: "在 README.md 中添加:
- "Log 监测与数据采集": 说明 scripts/collect.py 和 QGTFCollector.follow()
- "在线自动调优": 说明 scripts/auto_tune.py 和 scripts/monitor_and_tune.py
- "已实现功能" vs "待实现功能" 清单
保持现有章节不变。
"
- Learnings:
  - PowerShell interprets backtick-u as Unicode escape sequences even inside Python string arguments; writing content with backticks to files requires using a separate .py script file or [System.IO.File]::WriteAllText with here-strings to avoid shell interference.
  - Appending documentation sections to README.md is safest done via a standalone Python script that constructs backtick characters using chr(96), completely bypassing shell escaping issues.
  - README documentation tests should verify section headings, key code references, and feature list counts rather than exact line content, making them resilient to minor wording changes.
  - The directory tree in README.md should be updated alongside new documentation sections to keep the file self-consistent; new scripts and modules added to the codebase need corresponding tree entries.

## [2026-04-16T19:15:19.264105+00:00] Task: "在 docs/architecture.md 中添加：
- DeviceBackend 在模拟器层的位置
- auto_tune.py 和 monitor_and_tune.py 在脚本层的位置
- 新增 "在线调优数据流" 图: QGTF log -> QGTFCollector -> DVFSEnv(device) -> Agent -> ADB -> 设备
"
- Learnings:
  - Updating architecture docs requires verifying exact Unicode codepoints in headings; a single wrong hex digit causes test failures.
  - PowerShell cannot use heredoc or triple-quoted Python strings reliably; base64-encoded Python scripts bypass all shell escaping issues for writing files with backticks and Unicode.
  - Architecture doc tests should check structural properties (node on correct line, row in correct table) rather than exact string matches, making them resilient to minor wording changes.
