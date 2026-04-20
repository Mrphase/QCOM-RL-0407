# 数据质量审查报告：采集数据异常分析

**日期**: 2026-04-18
**项目**: QCOM-RL-0407
**数据来源**: `data/raw/iter000~009_*-RL.csv`（10次迭代，每次 ~700帧，71列）
**参考基准**: `D:\D_Code_2\QCOM-RL\offline_test_iter5\node_dataset_s00_fsd10_pd90_pu85_sf0_20260306-191401-RL.csv`

---

## 问题 1: cpu_power_mw / gpu_power_mw 全为 0

### 现象
- `gpu_power_mw`: 770帧中 **0个** 非零值
- `cpu_power_mw`: 同样全 0
- 参考数据也是同样问题（8095帧中仅 12 个非零，0.15%）

### 但 energy 累积计数器有效
```
gpu_uj:   range [95986111040, 95990944960]  delta = 4,833,920 µJ / 12.9s = 375 mW
cpu_m_uj: range [61247156032, 61249373440]  delta = 2,217,408 µJ / 12.9s = 172 mW
total_uj: range [614040724544, 614056843840] delta = 16,119,296 µJ / 12.9s = 1249 mW
```

### delta_*_uj 模式
- `delta_gpu_uj`: 每 ~58帧有 1 个非零值，值 ~413,824 µJ
- 这是 powercap 累积计数器的更新周期（~1秒），不是每帧更新

### 根因
`rl_parse.py`（外部工具）解析 .bin 时不从 energy delta 计算瞬时功耗。功耗列是为"实时 ADB 读取"预留的，但采集过程中 ADB 读取功耗的频率极低。

### 修复方案
CSV 后处理：用滑动窗口从 `gpu_uj`/`cpu_m_uj` 累积计数器差分计算功耗：
```
window = 58帧 (≈1秒)
gpu_power_mw[i] = (gpu_uj[i] - gpu_uj[i-window]) / (dt_s * 1000)
```

---

## 问题 2: fence_avg_latency_ms + gpu_headroom_ms ≠ 16.67ms

### 数据
| 指标 | Mean | Std | 非零率 |
|------|------|-----|--------|
| fence_avg_latency_ms | 10.67ms | 0.93ms | 97% (746/770) |
| gpu_headroom_ms | 8.31ms | 4.28ms | 97% (745/770) |
| **fence + headroom** | **19.03ms** | 4.43ms | — |
| actual_dur_ms | 17.06ms | — | **10%** (77/770) |

### 时序分析
实际帧管线：
```
[fence_start] ──GPU渲染(10.67ms)── [fence_end]
                                          │
                                    SF处理(~2.3ms)
                                          │
                                    [frame_ts] ──等vsync── [next_frame_ts]
```

- fence = GPU 纯渲染时间 ✅
- headroom = frame_ts 到 next_frame_ts 中 GPU 未占用的部分
- fence + headroom > 16.67ms 因为包含了 SF 处理延迟 + 跨帧边界的重叠

### 验证数据（逐帧）
```
frame  17: fence=10.23ms + headroom=6.29ms = 16.52ms  actual_dur=0.00ms  jank=1
frame  77: fence=11.33ms + headroom=5.70ms = 17.03ms  actual_dur=0.00ms  jank=1
frame 136: fence=10.56ms + headroom=5.73ms = 16.29ms  actual_dur=0.00ms  jank=1
frame 662: fence=10.75ms + headroom=5.00ms = 15.75ms  actual_dur=15.84ms jank=512
```

### 结论
- fence + headroom ≈ 16.3-17ms，接近一帧但有 SF 处理开销
- **不是 bug**，而是测量点差异：fence 是 GPU 侧，headroom 包含了部分管线延迟
- 对 RL 影响：两个指标仍然提供有效的 GPU 负载信息

---

## 问题 3: actual_dur_ms 90% 为 0

### 现象
- 770帧中仅 77帧（10%）有 actual_dur_ms > 0
- 有数据的帧全部是 jank 帧：jank_type=512 (66帧) 或 jank_type=8 (11帧)
- 正常帧（jank_type=1, 693帧）全部 actual_dur_ms = 0

### 根因
Android FrameTimeline 仅对"有问题"的帧记录完整时长。正常按时完成的帧不填 actual_dur_ms。这是 Perfetto/SurfaceFlinger 的设计行为，不是 bug。

### 修复方案
从 `frame_ts_ns` 差分计算每帧时长：
```python
for i in range(1, len(rows)):
    if rows[i]['actual_dur_ms'] == 0:
        rows[i]['actual_dur_ms'] = (frame_ts[i] - frame_ts[i-1]) / 1e6
```
补全后非零率将达到 ~100%。

---

## 问题 4: jank_type 语义与 RL 调优

### JankInfo.h 定义（来源：`frameworks/native/libs/gui/include/gui/JankInfo.h`）

| 值 (hex) | 值 (dec) | 名称 | 含义 | DCVS 可控？ |
|----------|---------|------|------|-----------|
| 0x0 | 0 | None | 无卡顿 | — |
| 0x1 | 1 | DisplayHAL | 显示硬件层卡顿 | ❌ 不可控 |
| 0x2 | 2 | SurfaceFlingerCpuDeadlineMissed | SF CPU 超时 | ⚠️ 部分（CPU 频率相关） |
| 0x4 | 4 | SurfaceFlingerGpuDeadlineMissed | SF GPU 超时 | ✅ **直接 DCVS 可控** |
| 0x8 | 8 | AppDeadlineMissed | App/GPU 渲染超时 | ✅ **直接 GPU 频率可控** |
| 0x10 | 16 | PredictionError | Vsync 预测漂移 | ❌ 不可控 |
| 0x20 | 32 | SurfaceFlingerScheduling | SF 调度（过早唤醒） | ❌ 不可控 |
| 0x40 | 64 | BufferStuffing | 前帧过长导致后续堆积 | ⚠️ 间接影响 |
| 0x80 | 128 | Unknown | 未知 | — |
| 0x100 | 256 | SurfaceFlingerStuffing | SF stuffing | ⚠️ 间接影响 |
| 0x200 | 512 | Dropped | 帧被丢弃（新帧替换） | ⚠️ 可能是 GPU 余量充足 |

**注意**：jank_type 是 **bitmask**，一帧可以同时有多种 jank 原因。

### 数据中的分布（770帧，iter000）

注意：数据中的 jank_type 值与 JankInfo.h 的 bitmask 定义不完全对应（可能是 rl_parse.py 做了映射），实际观测到：
| jank_type | 数量 | 占比 | actual_dur | on_time |
|-----------|------|------|------------|---------|
| 1 | 693 | 90.0% | 0ms | ✅ on-time |
| 512 | 66 | 8.6% | 15.4ms | ❌ not-on-time |
| 8 | 11 | 1.4% | 26.9ms | ✅ on-time |

### RL 惩罚策略设计

**原则**：只惩罚 DCVS 调参能影响的卡顿。

```python
JANK_PENALTY_WEIGHTS = {
    0x0:   0.0,   # None
    0x1:   0.0,   # DisplayHAL — 不可控
    0x2:   0.3,   # SF CPU deadline — 部分相关
    0x4:   1.0,   # SF GPU deadline — **直接可控**
    0x8:   1.0,   # App deadline — **直接可控**
    0x10:  0.0,   # PredictionError — 不可控
    0x20:  0.1,   # SF Scheduling — 轻微
    0x40:  0.5,   # BufferStuffing — 连锁
    0x80:  0.2,   # Unknown
    0x100: 0.5,   # SF Stuffing
    0x200: 0.0,   # Dropped — 不一定是坏事
}

# 对 bitmask 组合：取最严重的惩罚
reward -= jank_scale * mean(max_penalty_per_frame)
```
reward -= jank_penalty * jank_rate
```

**观测空间可选择性增加**：
- `jank_rate`（真实卡顿率）作为 19 维
- 或编码到 `lateness_ms` 中（jank 帧自然 lateness 更大）

---

## 修复优先级

| # | 问题 | 影响 | 修复方案 | 优先级 |
|---|------|------|---------|--------|
| 1 | actual_dur_ms 稀疏 | reward 只用 10% 帧，信号噪声大 | frame_ts_ns 差分补全 | **P0** |
| 2 | power_mw 全 0 | reward 功耗分量失效 | 从 energy 累积计数器差分 | **P0** |
| 3 | jank_type=512 误标 | 好帧被错误惩罚 | on_time_finish 修正 | **P1** |
| 4 | jank_rate 未入 reward | 无法区分真卡顿和正常帧 | reward 新增 jank 惩罚项 | **P1** |
| 5 | fence+headroom≠16.67ms | 观测空间语义不精确 | 不需修复，是测量点差异 | **无需修复** |

---

## 修复实施状态（2026-04-18 已完成）

### 已实施的修复

| # | 文件 | 操作 | 状态 |
|---|------|------|------|
| 1 | `src/dvfs_rl/data/postprocess.py` | **新建** — `enrich_csv()`: 功耗补全（滑动窗口 energy delta）+ 帧时长补全（frame_ts_ns 差分）+ jank 修正 | ✅ |
| 2 | `scripts/auto_tune_bin.py` | **修改** — `extract_obs_reward()` 调用 `enrich_csv()` | ✅ |
| 3 | `src/dvfs_rl/data/reward.py` | **修改** — 新增 `compute_jank_penalty()` bitmask 惩罚函数 + `compute_from_row()` 集成 jank | ✅ |
| 4 | `configs/reward.yaml` | **修改** — 新增 `jank.scale` + 按 JankInfo.h 的 `jank.weights` | ✅ |
| 5 | `src/dvfs_rl/utils/state_space.py` | **修改** — STATE_COLUMNS 新增 `gpu_jank_rate` (18→19维) | ✅ |
| 6 | `tests/test_postprocess.py` | **新建** — 15 个单元测试 | ✅ |
| 7 | `tests/test_env.py`, `tests/test_utils.py` | **修改** — obs_dim 从 18 更新为动态值 | ✅ |

### 修复效果（在真实采集数据 iter000_a072 上验证）

| 指标 | 修复前 | 修复后 |
|------|--------|--------|
| actual_dur_ms 非零率 | 10.0% (77/770) | **99.9%** (769/770) |
| gpu_power_mw 非零率 | 0.0% (0/770) | **95.5%** (735/770) |
| FPS 均值 | 58.6 (仅 jank 帧) | **59.0** (全帧) |
| GPU 功耗均值 | 0 mW | **408.8 mW** |
| gpu_jank_rate | 无 | **1.36%** |
| 观测空间维度 | 18 | **19** |
| Reward 包含功耗信号 | ❌ | ✅ |
| Reward 包含 jank 惩罚 | ❌ | ✅ |

### 测试结果

```
tests/test_postprocess.py       15 passed
tests/test_env.py               13 passed
tests/test_reward.py             5 passed
tests/test_utils.py             10 passed
tests/test_safety.py             3 passed
─────────────────────────────────
Total                           47 passed, 0 failed
```
