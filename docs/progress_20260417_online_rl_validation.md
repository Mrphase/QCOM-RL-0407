# 进展报告：在线 RL (Contextual Bandit) 端到端验证

**日期**: 2026-04-17
**作者**: Claude Code (辅助 zehuxie)
**项目**: QCOM-RL-0407 — GPU DCVS 强化学习调参

---

## 1. 背景

QCOM-RL-0407 是 QCOM-RL 的重构版本，目标是用 RL 在线调优高通 GPU DVFS 参数。
本次验证聚焦两个核心问题：

1. **数据管线**：原项目 `.bin → .csv` 解析依赖外部 `rl_parse.py`，新项目是否内化？
2. **在线 RL**：Contextual Bandit (LinUCB) 是否在真机上端到端可用？测试是否充分？

---

## 2. 数据管线现状

| 环节 | 状态 | 说明 |
|------|------|------|
| QGTF 日志监控 | ✅ | `QGTFCollector` 检测 `Record begin/stop` |
| ADB 设备交互 | ✅ | `DeviceCollector` 完整实现 |
| .bin 文件拉取 | ✅ | `pull_bin()` 从设备拉取 |
| **.bin → .csv 解析** | **❌ 未内化** | 仍依赖外部 `rl_parse.py`（UNC 路径） |
| CSV 验证 | ✅ | `validate_csv()` 字段覆盖率检查 |
| CSV → NPZ 数据集 | ✅ | `build_dataset()` 转 d3rlpy 格式 |

**结论**：`.bin` 解析暂不内化（按需后续处理），不影响在线 RL 链路。

---

## 3. 在线 RL 端到端验证

### 3.1 设备连通性验证

设备 `b0a4968f`，ADB root 已启用。

| 指标 | sysfs 路径 | 读取结果 |
|------|-----------|---------|
| GPU 频率 | `/sys/class/kgsl/kgsl-3d0/clock_mhz` | 222 MHz (空闲) ✅ |
| GPU 忙碌率 | `/sys/class/kgsl/kgsl-3d0/gpubusy` | 78% ✅ |
| GPU 功耗 | `/sys/class/power_supply/battery/current_now` (fallback) | 247 mW ✅ |
| DCVS 参数 | `gmu/dcvs_tunables/{first_step_down,penalty_down,penalty_up,strict_frame}` | 读写验证通过 ✅ |
| FPS | `dumpsys SurfaceFlinger --latency` | 无游戏时 0（预期行为） ✅ |

> 注：`/sys/class/kgsl/kgsl-3d0/devfreq/gpu_power` 不存在，代码已有电池电流 fallback。

### 3.2 LinUCB 端到端 Episode

成功运行 15 秒 episode（3 秒 action 间隔，1 秒监控间隔）：

```
[device_backend] Reset complete  gpu_freq=222 MHz  gpu_busy=0.0%  fps=0.0
[auto_tune] Episode started  duration=15s  action_interval=3s
[auto_tune] [   0.0s] FPS=0.0  GPU= 222MHz  Busy=0.0%  Power=296mW
[auto_tune] [   1.0s] FPS=0.0  GPU= 222MHz  Busy=0.0%  Power=296mW
[auto_tune] [   2.0s] FPS=0.0  GPU= 222MHz  Busy=0.0%  Power=296mW
[auto_tune] [   3.0s] FPS=0.0  GPU= 222MHz  Busy=0.0%  Power=296mW
[auto_tune] [ACTION #1] id=0  reward=-549.163  params={fsd:3, pd:85, pu:85, sf:0}
[auto_tune] [   6.9s] FPS=0.0  GPU= 382MHz  Busy=77.6%  Power=255mW
...
[auto_tune] [ACTION #2] id=1  reward=-547.455  params={fsd:3, pd:85, pu:85, sf:1}
[auto_tune] Episode finished  actions=2  duration=15.1s
```

**完整链路验证**：观测读取 → LinUCB 选动作 → DCVS 写入设备 → 读取新指标 → reward 计算 → 在线更新 → 下一轮选择更优动作。

---

## 4. 代码改动

| 文件 | 改动内容 |
|------|---------|
| `src/dvfs_rl/utils/adb.py` | `ADB.__init__` 新增 `binary` 参数，支持自定义 adb 路径（WSL2 需 `adb.exe`） |
| `src/dvfs_rl/env/dvfs_env.py` | `_create_backend` 传递 `adb_binary` kwargs |
| `scripts/auto_tune.py` | 新增 `--adb-binary` CLI 参数；修复 CSV fieldnames bug（action_params 字段不一致） |
| `tests/test_env.py` | 适配 ADB 新增 `binary="adb"` 参数 |

---

## 5. 新增测试

### 5.1 设备集成测试 — `tests/test_integration_device.py`（13 个）

无设备时自动跳过（`@pytest.mark.skipif`）。通过 `ADB_BINARY` 环境变量指定 adb 路径。

| 测试类 | 测试项 | 描述 |
|--------|--------|------|
| `TestADBMetricReads` | `test_gpu_freq_returns_positive` | GPU 频率非负 |
| | `test_gpu_busy_returns_percentage` | GPU 忙碌率 0-100% |
| | `test_fps_returns_non_negative` | FPS 非负 |
| | `test_gpu_power_returns_non_negative` | 功耗非负 |
| `TestDCVSWriteReadback` | `test_write_first_step_down` | 写入 → 回读一致 |
| | `test_write_penalty_down` | 写入 → 回读一致 |
| | `test_write_dcvs_params_batch` | 4 参数批量写入 → 回读一致 |
| `TestRewardOnRealMetrics` | `test_reward_from_live_metrics` | 真实指标计算 reward 有限值 |
| | `test_reward_varies_with_freq` | 低频 reward > 高频（逻辑正确性） |
| `TestDeviceBackendStepCycle` | `test_reset_returns_valid_obs` | 18-D float32 观测 |
| | `test_step_writes_and_reads` | 完整 step 周期 |
| | `test_multi_step_cycle` | 连续 3 步不同 action |
| | `test_linucb_agent_step` | LinUCB 从真实观测选 action + 更新 |

### 5.2 LinUCB 收敛性测试 — `tests/test_linucb_convergence.py`（6 个）

纯 CPU 运行，使用 DummySimulator，无需设备。

| 测试项 | 描述 |
|--------|------|
| `test_reward_improves_over_episodes` | 后期 episode 平均 reward > 早期 |
| `test_action_selection_concentrates` | 训练后动作集中度 > 3x 均匀分布 |
| `test_agent_state_updates` | A/b 矩阵确实在更新 |
| `test_explored_arms_grow` | 探索的 arm 数随训练增长 |
| `test_best_action_reward_above_random` | 训练后 agent 优于随机策略 |
| `test_save_load_preserves_policy` | 保存/加载保持策略一致 |

---

## 6. 测试执行结果

```
tests/test_env.py                  13 passed
tests/test_auto_tune.py            22 passed
tests/test_reward.py                5 passed
tests/test_safety.py                3 passed
tests/test_utils.py                10 passed
tests/test_integration_device.py   13 passed  (需设备)
tests/test_linucb_convergence.py    6 passed  (~93s)
─────────────────────────────────────────────
Total                              72 passed, 0 failed
```

---

## 7. 遗留问题

| # | 问题 | 优先级 | 说明 |
|---|------|--------|------|
| 1 | `.bin` 解析未内化 | P2 | 离线数据采集需要，在线 RL 不依赖 |
| 2 | CQL/BCQ/DQN/SAC 无在线学习 | P2 | `update_online()` 未实现，仅支持离线训练后推理 |
| 3 | LinUCB alpha 无衰减 | P3 | 探索参数固定，长时运行可能过度探索 |
| 4 | 无游戏运行时 FPS=0 | 已知 | SurfaceFlinger 无帧数据，需在游戏运行时验证 |
| 5 | GPU power sysfs 不存在 | 已知 | 使用电池电流 fallback，精度有限 |
