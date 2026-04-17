# 架构设计

## 模块依赖关系

```
configs/
  ↓
utils/ (action_space, state_space, adb, logging)
  ↓
data/ (reward, parser, dataset, collector)
  ↓
simulator/ (dummy_sim, replay_sim, diffusion_sim, device_backend)
  ↓
env/ (dvfs_env ← gymnasium wrapper)
  ↓
agents/ (base → d3rlpy_agent, bandit_agent)
  ↓
safety/ (guardrail)
  ↓
scripts/ (collect, train, evaluate, auto_tune, monitor_and_tune)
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
| L3 | device_backend | 是 (ADB) | 真实 (DeviceBackend) |

## DVFSEnv 接口

```python
env = DVFSEnv(backend="dummy")
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action_id)
```

gymnasium.Env 标准接口，支持所有后端透明切换。

## 在线调优数据流

在线调优模式下，Agent 直接与真实设备交互，形成闭环控制回路：

```
QGTF log (设备端)
  ↓  adb pull / follow
QGTFCollector.follow()
  ↓  parse → state vector (18-D)
DVFSEnv(backend="device")
  ↓  obs, reward
Agent.select_action(obs)
  ↓  action_id → DCVS 参数
ADB.set_dcvs_params(params)
  ↓  adb shell 写入 sysfs
[Android 设备] → 新 QGTF log → 循环
```

### 脚本入口

| 脚本 | 功能 | 依赖 |
|------|------|------|
| `scripts/auto_tune.py` | 单轮在线调优循环 | DVFSEnv(device), Agent, ADB |
| `scripts/monitor_and_tune.py` | 统一闭环入口 (监控 + 调优) | QGTFCollector, auto_tune |

- `auto_tune.py`: 加载训练好的模型，连接设备，执行 N 步在线调优并记录指标。
- `monitor_and_tune.py`: 先启动 QGTFCollector 监听 log，当检测到新 round 时触发 auto_tune 循环，实现全自动闭环。
