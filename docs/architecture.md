# 架构设计

## 模块依赖关系

```
configs/
  ↓
utils/ (action_space, state_space, adb, logging)
  ↓
data/ (reward, parser, dataset, collector)
  ↓
simulator/ (dummy_sim, replay_sim, diffusion_sim)
  ↓
env/ (dvfs_env ← gymnasium wrapper)
  ↓
agents/ (base → d3rlpy_agent, bandit_agent)
  ↓
safety/ (guardrail)
  ↓
scripts/ (CLI entry points)
```

## 数据流

```
[Android Device] → adb pull → raw CSV files
                               ↓
[Collector] → monitor QGTF → parse bin → save CSV + manifest
                               ↓
[Parser] → load_csv → validate → extract state/action/reward
                               ↓
[Dataset] → build_dataset → (obs, actions, rewards, terminals) → .npz
                               ↓
[Agent.train_offline] → d3rlpy MDPDataset → fit → save model
                               ↓
[Evaluate] → DVFSEnv(backend=sim) → agent.select_action → metrics
```

## 模拟器层级

| 层级 | 后端 | 需要设备 | 保真度 |
|------|------|---------|--------|
| L0 | dummy_sim | 否 | 低 (统计分布) |
| L1 | replay_sim | 否 (需历史数据) | 中 (真实轨迹) |
| L2 | diffusion_sim | 否 (需训练模型) | 高 (Phase 2) |
| L3 | device | 是 | 真实 |

## DVFSEnv 接口

```python
env = DVFSEnv(backend="dummy")
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action_id)
```

gymnasium.Env 标准接口，支持所有后端透明切换。
