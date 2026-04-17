# DVFS-RL: Offline Reinforcement Learning for GPU DVFS Tuning

离线强化学习驱动的 GPU DVFS (Dynamic Voltage and Frequency Scaling) 参数自动调优。

## 项目概览

本项目通过离线 RL 算法自动优化高通 Adreno GPU 的 DCVS 参数组合（192 种离散动作），
在保持游戏帧率稳定（≥59 FPS）的同时降低 GPU 频率和功耗。

### 3-Phase Roadmap

| Phase | 目标 | 算法 |
|-------|------|------|
| P1 | Safe Contextual Bandit | LinUCB，安全探索+数据收集 |
| P2 | Offline RL Training | DiscreteCQL / DiscreteBCQ |
| P3 | Hybrid Controller | Offline top-k + Safety filter + Online bandit |

## 目录结构

```
QCOM-RL-0407/
├── configs/                   # 配置文件
│   ├── dcvs_action_space.json # 192 动作空间定义
│   ├── reward.yaml            # 奖励函数参数
│   ├── collection.yaml        # 数据采集配置
│   └── training/              # 各算法训练超参
│       ├── cql.yaml
│       ├── bcq.yaml
│       ├── dqn.yaml
│       └── sac.yaml
├── data/                      # 数据目录
│   ├── raw/                   # 原始 CSV
│   ├── processed/             # 转换后 .npz
│   └── manifests/             # 采集清单
├── scripts/                   # CLI 脚本
│   ├── collect.py             # 从设备采集数据
│   ├── convert_dataset.py     # CSV → npz 转换
│   ├── simulate.py            # 生成模拟数据
│   ├── train.py               # 训练离线 RL
│   ├── evaluate.py            # 评估训练结果
│   ├── export_model.py        # 导出 ONNX 模型
│   ├── auto_tune.py           # 在线自动调优
│   └── monitor_and_tune.py    # 日志监听 + 自动调优闭环
├── src/dvfs_rl/               # 核心库
│   ├── agents/                # RL 智能体
│   │   ├── base.py            # 抽象基类
│   │   ├── d3rlpy_agent.py    # d3rlpy 统一接口
│   │   └── bandit_agent.py    # LinUCB + Q-table
│   ├── data/                  # 数据管线
│   │   ├── reward.py          # 奖励计算
│   │   ├── parser.py          # CSV 解析
│   │   ├── dataset.py         # 数据集构建
│   │   └── collector.py       # 设备数据采集
│   ├── env/                   # Gymnasium 环境
│   │   ├── dvfs_env.py        # DVFSEnv (多后端)
│   │   └── device_backend.py  # 真实设备后端
│   ├── safety/                # 安全模块
│   │   └── guardrail.py       # 动作过滤
│   ├── simulator/             # 模拟器
│   │   ├── dummy_sim.py       # 统计模拟器 (Phase 1)
│   │   ├── replay_sim.py      # 轨迹回放
│   │   └── diffusion_sim.py   # 扩散模型 (Phase 2 占位)
│   └── utils/                 # 工具模块
│       ├── action_space.py    # 动作空间解析
│       ├── state_space.py     # 状态空间+归一化
│       ├── adb.py             # ADB 设备通信
│       └── logging.py         # 日志
└── tests/                     # 测试
```

## 快速开始

### 安装

```bash
cd QCOM-RL-0407
pip install -e .
```

### 生成模拟数据（无需连接手机）

```bash
python scripts/simulate.py --n-episodes 10 --policy random --out-dir data/raw/synthetic
```

### 转换数据集

```bash
python scripts/convert_dataset.py --raw-dir data/raw/synthetic --out data/processed/dataset.npz
```

### 训练

```bash
# CQL (推荐的离线 RL 算法)
python scripts/train.py --algo cql --dataset data/processed/dataset.npz --n-steps 50000

# BCQ
python scripts/train.py --algo bcq --dataset data/processed/dataset.npz
```

### 评估

```bash
python scripts/evaluate.py --algo cql --model models/cql_model --backend dummy --n-episodes 20
```

### 运行测试

```bash
pytest tests/ -v
```

## 关键设计

### 动作空间 (192 离散动作)

4 个 DCVS 参数的笛卡尔积:
- `first_step_down`: [3, 5, 10, 15, 20, 25]
- `penalty_down`: [85, 90, 95, 98]
- `penalty_up`: [85, 90, 95, 98]
- `strict_frame`: [0, 1]

### 状态空间 (18-D)

`gpu_freq_hz, gpu_usage_pct, l_cluster_freq_khz, m_cluster_freq_khz, actual_dur_ms, lateness_ms, gpu_power_mw, cpu_power_mw, fence_avg_latency_ms, gpu_headroom_ms, cpu0-7_usage_pct`

### 奖励函数

多目标加权: FPS 优先 → GPU 频率降低 → 功耗节省

## 算法说明

| 算法 | 类型 | d3rlpy 类 | 适用场景 |
|------|------|-----------|---------|
| CQL | Offline | DiscreteCQL | 主推荐，保守估值 |
| BCQ | Offline | DiscreteBCQ | 数据覆盖好时 |
| DQN | Online→Offline | DQN | 基线对比 |
| SAC | Online→Offline | DiscreteSAC | 探索性策略 |
| LinUCB | Bandit | 自实现 | Phase 1 安全探索 |

> **注意**: d3rlpy IQL 仅支持连续动作空间，不适用于 192 离散动作。
> 如需 IQL，可将 4 个 DCVS 参数编码为 4-D 连续向量。

## Log 监测与数据采集

### scripts/collect.py

CLI 入口，用于从真实 Android 设备采集 QGTF 数据。内部实例化 `QGTFCollector` 并调用 `run_collection()`。

```bash
# 采集 5 轮数据，输出到 data/raw/
python scripts/collect.py --n-rounds 5 --serial <DEVICE_SERIAL>

# 从 log 开头读取（而非 tail 模式）
python scripts/collect.py --read-existing --config configs/collection.yaml
```

主要参数：
- `--config`：采集配置文件路径（默认 `configs/collection.yaml`）
- `--n-rounds`：最大采集轮数（0 = 无限制）
- `--idle-timeout`：无新日志超时退出秒数
- `--read-existing`：从 log 文件开头读取，而非只追踪新行
- `--serial`：ADB 设备序列号

### QGTFCollector.follow()

`src/dvfs_rl/data/collector.py` 中的核心采集循环。工作流程：

1. **设备初始化** — 调用 `DeviceCollector.setup_device()` 配置 ADB root、selinux、fence monitor
2. **日志发现** — `switch_log_if_needed()` 自动检测 QGTF log 目录下最新的 `00log.txt`
3. **逐行解析** — `handle_line()` 分发每行日志：
   - `Current_Config=...` → 解析当前测试配置（游戏、分辨率、帧率等）
   - `Record begin......` → 触发 `start_round()`，启动设备端 `node_dataset_sample` 数据采集
   - `Record stop......` → 触发 `stop_round()`，停止采集、拉取 bin 文件、解析为 CSV、校验数据
   - 后续标记（`Generate round test result`、`Min FPS TH`、`Kill`、`Cooldown`）→ 注解到对应轮次
4. **退出条件** — 达到 `max_rounds` 或空闲超时
5. **清单持久化** — 每轮结束后 `save_manifest()` 写入 JSON 清单到 `data/manifests/`

## 在线自动调优

### scripts/auto_tune.py

定时调优模式：在固定时长内周期性读取设备指标并应用 agent 选择的 DCVS 参数。

```bash
# 使用 LinUCB agent 运行 140 秒调优，每 10 秒调整一次参数
python scripts/auto_tune.py --agent linucb --episode-duration 140 --serial <SERIAL>

# 加载已训练的 CQL 模型，启用安全护栏
python scripts/auto_tune.py --agent cql --model models/cql_model --use-guardrail
```

核心函数 `run_episode()` 的循环逻辑：
- 每 `--monitor-interval` 秒（默认 1s）从 `DVFSEnv` 读取一次 18-D 状态向量
- 每 `--action-interval` 秒（默认 10s）对窗口内观测取均值，调用 agent 选择动作
- 可选 `SafetyGuardrail` 过滤不安全动作
- 调优结束后将指标历史保存为带时间戳的 CSV 文件

### scripts/monitor_and_tune.py

统一闭环入口：监听 QGTF 日志，自动检测游戏会话并触发调优。

```bash
# 监听 QGTF 日志，检测到游戏自动开始调优
python scripts/monitor_and_tune.py --agent linucb --serial <SERIAL>

# 自定义日志路径和超时
python scripts/monitor_and_tune.py --qgtf-log-root /path/to/logs --idle-timeout 600
```

`monitor_loop()` 工作流程：
1. 持续扫描 `--qgtf-log-root` 下最新的 `00log.txt`
2. 检测到 `Record begin......` → 调用 `run_tuning_episode()` 开始调优
3. `run_tuning_episode()` 内部持续读取日志新行，检测到 `Record stop......` 时结束
4. 每个 episode 的指标历史保存为 CSV
5. 空闲超时（默认 300s）无日志活动则退出

## 已实现功能

- [x] 192 离散动作空间解析（`configs/dcvs_action_space.json` + `utils/action_space.py`）
- [x] 18-D 状态空间定义与归一化（`utils/state_space.py`）
- [x] 多目标奖励函数（`data/reward.py`）
- [x] CSV 数据解析与校验（`data/parser.py`）
- [x] 离线数据集构建 — CSV → d3rlpy MDPDataset（`data/dataset.py`）
- [x] QGTF 日志监听与数据采集（`data/collector.py` + `scripts/collect.py`）
- [x] 统计模拟器 DummySimulator（`simulator/dummy_sim.py`）
- [x] 轨迹回放 ReplaySimulator（`simulator/replay_sim.py`）
- [x] Gymnasium 环境 DVFSEnv — 支持 dummy / replay / device 后端（`env/dvfs_env.py`）
- [x] 真实设备后端 DeviceBackend（`env/device_backend.py`）
- [x] Agent 抽象基类 + D3RLPY 统一接口（`agents/base.py`, `agents/d3rlpy_agent.py`）
- [x] LinUCB / Epsilon-Greedy Q-Table agent（`agents/bandit_agent.py`）
- [x] 安全护栏 SafetyGuardrail — 动作过滤（`safety/guardrail.py`）
- [x] ADB 设备通信封装（`utils/adb.py`）
- [x] 模拟数据生成（`scripts/simulate.py`）
- [x] 数据集转换（`scripts/convert_dataset.py`）
- [x] 离线训练 CQL / BCQ / DQN / SAC（`scripts/train.py`）
- [x] 模型评估（`scripts/evaluate.py`）
- [x] ONNX 模型导出（`scripts/export_model.py`）
- [x] 定时在线调优（`scripts/auto_tune.py`）
- [x] 日志监听 + 自动调优闭环（`scripts/monitor_and_tune.py`）

## 待实现功能

- [ ] 扩散模型模拟器 DiffusionSimulator（`simulator/diffusion_sim.py` 目前为占位接口）
- [ ] Offline RL → Online fine-tune 迁移流程
- [ ] 多游戏场景自动切换策略
- [ ] 调优结果可视化 dashboard
- [ ] 模型 A/B 测试框架
- [ ] 端侧模型部署（ONNX Runtime / QNN）
