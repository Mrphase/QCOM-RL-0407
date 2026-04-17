# Implementation Roadmap

## Phase 0: Data & Reward Standardization ✅

- [x] 统一 CSV schema (65+ 列)
- [x] 定义 18-D 状态空间
- [x] 参数化奖励函数 (YAML 配置)
- [x] 192 离散动作空间
- [x] 数据管线: CSV → validate → normalize → NPZ

## Phase 1: Dummy Simulator + Safe Bandit ✅

- [x] DummySimulator: 基于真实数据统计的模拟器
  - Per-action Gaussian, EMA 时间平滑, GPU 频率 snap
- [x] ReplaySimulator: 真实轨迹回放
- [x] DVFSEnv: gymnasium 标准接口, 多后端
- [x] LinUCB contextual bandit agent
- [x] SafetyGuardrail: 动作过滤
- [x] CLI 工具: simulate, collect, convert, train, evaluate

## Phase 2: Offline RL Training (进行中)

- [x] d3rlpy 统一 agent 接口
  - DiscreteCQL (主推), DiscreteBCQ, DQN, DiscreteSAC
- [ ] 扩展数据覆盖: ≥64/192 动作
- [ ] CQL 超参调优
- [ ] Diffusion 模拟器训练 (占位已定义)
- [ ] 模型导出 (ONNX)

## Phase 3: Hybrid Controller

- [ ] Offline top-k 候选 + Safety filter + Online bandit
- [ ] 在线 adaptation 机制
- [ ] 多设备 / 多游戏泛化
- [ ] A/B 测试框架

## 探索覆盖目标

当前: ~33/192 动作 (17%)
目标: ≥64/192 动作 (33%) for CQL 可靠训练
方案: Phase 1 LinUCB 安全探索 + Dummy Sim 模拟补充
