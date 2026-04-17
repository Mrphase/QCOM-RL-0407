# Agent Instructions - QCOM-RL-0407

## 项目概览

QCOM-RL-0407 是从 D:\D_Code_2\QCOM-RL 重构的离线 RL 框架, 用于高通 GPU DVFS 参数自动调优。
语言: Python 3.10+ | 框架: gymnasium, d3rlpy, pytorch

## 目录结构 (必须遵守)

```
src/dvfs_rl/           # 核心库 - 所有新代码放这里
  agents/              # RL 智能体 (BaseAgent, D3RLPYAgent, LinUCBAgent)
  data/                # 数据管线 (collector, parser, dataset, reward)
  env/                 # Gymnasium 环境 (DVFSEnv, DeviceBackend)
  safety/              # 安全模块 (SafetyGuardrail)
  simulator/           # 模拟器 (DummySim, ReplaySim, DiffusionSim)
  utils/               # 工具 (ActionSpace, StateSpace, ADB, logging)
scripts/               # CLI 入口脚本
tests/                 # pytest 测试
configs/               # YAML/JSON 配置文件
```

## 关键设计决策 (不要违反)

1. 动作空间: 192 离散动作 = 4 个 DCVS 参数的笛卡尔积, 定义在 configs/dcvs_action_space.json
2. 状态空间: 18-D 向量, 定义在 src/dvfs_rl/utils/state_space.py 的 STATE_COLUMNS
3. 环境接口: 所有 backend 通过 DVFSEnv(backend="xxx") 切换, 不要绕过
4. Agent 接口: 所有 agent 继承 BaseAgent, 实现 select_action/save/load
5. ADB 通信: 统一通过 src/dvfs_rl/utils/adb.py 的 ADB 类

## 已稳定的模块 (不要重写, 只能追加)

- simulator/dummy_sim.py (316 行) - 统计模拟器, 完整可用
- simulator/replay_sim.py (75 行) - 轨迹回放, 完整可用
- utils/action_space.py (83 行) - 动作空间解析
- utils/state_space.py (131 行) - 状态空间 + 归一化
- data/reward.py (70 行) - 奖励计算
- data/parser.py (58 行) - CSV 解析
- data/dataset.py (111 行) - 数据集构建
- safety/guardrail.py (106 行) - 动作过滤

## 当前正在补全的模块

- data/collector.py - QGTFCollector 的 log 监听循环 (骨架已有, 需补全方法)
- env/device_backend.py - 真实设备 backend (待创建)
- scripts/auto_tune.py - 在线调优循环 (待创建)
- scripts/monitor_and_tune.py - 统一闭环入口 (待创建)

## 编码规范

- 使用 from __future__ import annotations 在每个文件顶部
- 使用 type hints: def foo(x: int) -> str:
- 使用 pathlib.Path 而非 os.path
- 日志: from dvfs_rl.utils.logging import get_logger; logger = get_logger("module_name")
- 不要用 print() 做日志 (scripts 的 CLI 输出除外)

## 测试规范

- 测试框架: pytest
- 所有设备相关测试用 unittest.mock mock ADB
- 用 dummy log 文件测试 log 解析逻辑
- 运行: pytest tests/ -v --tb=short
- lint: ruff check src/ scripts/ tests/

## 参考原始代码

原 QCOM-RL 在 D:\D_Code_2\QCOM-RL\, 关键文件:
- collect_qgtf_dataset.py (654 行) - log 监听 + 数据采集的完整实现
- rl_gpu_tuner.py (664 行) - 在线 Q-Learning 调优循环

参考逻辑但不要复制粘贴, 写符合新架构的代码。

## 已知坑点

- d3rlpy IQL 只支持连续动作空间, 不适用于 192 离散动作
- Windows 下 Path 分隔符注意用 pathlib 处理
- ADB 命令超时默认 5 秒, 长操作需要显式设置 timeout
- QGTF log 编码可能有非 UTF-8 字符, 打开时用 errors="ignore"

## Subagent 使用建议

当任务可以拆分为独立子任务时, 优先使用 subagent 并行执行:
- 写代码 + 写测试 可以并行
- 不同文件的修改如果无依赖可以并行
- 文档更新可以和代码修改并行
