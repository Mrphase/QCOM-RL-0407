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
│   └── export_model.py        # 导出 ONNX 模型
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
│   │   └── dvfs_env.py        # DVFSEnv (多后端)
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
