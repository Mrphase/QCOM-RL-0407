# 数据格式规范

## CSV Schema

每帧一行，65+ 列。核心列如下。

### 状态特征 (18-D observation vector)

| 列名 | 类型 | 范围 | 说明 |
|------|------|------|------|
| gpu_freq_hz | float | [282e6, 710e6] | 当前 GPU 频率 |
| gpu_usage_pct | float | [0, 100] | GPU 利用率 |
| l_cluster_freq_khz | float | [0, 3e6] | Little cluster CPU 频率 |
| m_cluster_freq_khz | float | [0, 3e6] | Mid cluster CPU 频率 |
| actual_dur_ms | float | [0, 200] | 实际帧耗时 |
| lateness_ms | float | [-50, 150] | 帧延迟 (正=掉帧) |
| gpu_power_mw | float | [0, 15000] | GPU 功耗 |
| cpu_power_mw | float | [0, 15000] | CPU 功耗 |
| fence_avg_latency_ms | float | [0, 100] | Fence 平均延迟 |
| gpu_headroom_ms | float | [-50, 50] | GPU 余量 |
| cpu0-7_usage_pct | float×8 | [0, 100] | 各 CPU 核使用率 |

### 动作列

| 列名 | 类型 | 说明 |
|------|------|------|
| first_step_down | int | DCVS 降频首步 {3,5,10,15,20,25} |
| penalty_down | int | 降频惩罚 {85,90,95,98} |
| penalty_up | int | 升频惩罚 {85,90,95,98} |
| strict_frame | int | 严格帧模式 {0,1} |
| action_id | int | 组合ID [0,191] |

### 奖励列

| 列名 | 类型 | 说明 |
|------|------|------|
| reward | float | 计算的奖励值 |

### 归一化列

| 列名 | 来源 | 归一化方式 |
|------|------|-----------|
| gpu_freq_norm | gpu_freq_hz | / 710e6 |
| gpu_usage_norm | gpu_usage_pct | / 100 |
| frame_dur_norm | actual_dur_ms | / 100 |
| lateness_norm | lateness_ms | (x + 50) / 100 |
| first_step_down_norm | first_step_down | / 25 |
| penalty_down_norm | penalty_down | / 100 |
| penalty_up_norm | penalty_up | / 100 |

## NPZ Dataset Format

`scripts/convert_dataset.py` 输出:

```python
data = np.load("dataset.npz")
data["observations"]  # (N, 18) float32 — 状态向量
data["actions"]       # (N,) int64   — 动作 ID
data["rewards"]       # (N,) float32 — 奖励
data["terminals"]     # (N,) float32 — 终止标记 (1.0 = episode 结束)
```

## Manifest JSON

`data/manifests/collection_*.json` 记录每次采集的元数据:

```json
{
  "timestamp": "2025-04-07T12:00:00",
  "device": "SM8750",
  "game": "naraka_bladepoint",
  "results": [
    {"round": 0, "action_id": 42, "status": "ok", "csv_file": "data/raw/round_000.csv", "n_frames": 3600}
  ]
}
```
