# PRD: Ralphy Night Run for QCOM-RL-0407

## Context

当前仓库已经完成了以下主体工作：

- 模块化项目结构已建立
- 192 离散动作空间、18-D 状态空间、奖励函数、数据管线已实现
- Dummy simulator、Replay simulator、DVFSEnv、d3rlpy agent、LinUCB、guardrail、CLI 脚本、单元测试已存在
- `pytest tests/ -v` 当前通过

因此这次不要再让 Ralphy 重复“从零搭框架”。这次夜跑的目标应该是补齐明确缺口、提升可用性和可交付性。

## Goals

1. 实现 `device` backend，使 `DVFSEnv(backend="device")` 可用
2. 将 `diffusion_sim.py` 从占位接口提升为可训练、可加载、可推理的 MVP
3. 增加一套真正的端到端基准流水线和报告输出，而不只是单元测试
4. 保持现有 API 风格，避免推翻现有目录结构

## Non-Goals

- 不重写现有 DummySimulator / ReplaySimulator 主体
- 不大改动作空间和状态空间定义
- 不引入需要云服务依赖的训练平台
- 不做在线部署到 Android 系统镜像的最终集成

## Work Items

### Task 1: Implement Live Device Backend for DVFSEnv

目标：补齐 `src/dvfs_rl/env/dvfs_env.py` 中 `backend == "device"` 的 `NotImplementedError`。

要求：

- 新增一个设备后端类，建议放到 `src/dvfs_rl/env/device_backend.py`
- 复用 `src/dvfs_rl/data/collector.py` 与 `src/dvfs_rl/utils/adb.py`
- 支持以下生命周期：
  - `reset()`：准备设备、初始化 episode 状态、返回首个 observation
  - `step(action_id)`：下发 DCVS 参数、等待一个控制窗口、采样新 observation、计算 reward
  - `close()`：清理后台采集或设备状态
- 允许通过配置设置采样窗口、轮询间隔、是否 root、是否 warmup
- 如果真实设备不可用，至少提供 mockable 设计，便于单元测试

验收标准：

- `DVFSEnv(backend="device")` 不再抛 `NotImplementedError`
- 新增至少 2 个针对 device backend 的测试，允许用 mock
- 文档中明确写出真实设备运行前提

### Task 2: Build Diffusion Simulator MVP

目标：把 `src/dvfs_rl/simulator/diffusion_sim.py` 从占位提升为可运行 MVP。

要求：

- 保持现有 `DiffusionSimulator` 类名和基本接口
- 至少支持：
  - `train(data_dir | dataset_path, epochs=...)`
  - `load_model(path)`
  - `reset()`
  - `step(action_id)`
- 可以先实现“轻量 MVP”，不要求真正复杂 DDPM：
  - 允许使用条件 MLP 噪声预测器或简化扩散流程
  - 输入为 `(state, action)`，输出近似 `next_state`
- 新增训练后模型保存与加载逻辑
- 新增一个 CLI，建议为 `scripts/train_diffusion.py`
- 新增至少 3 个测试：训练/保存加载/step 输出形状正确

验收标准：

- `DVFSEnv(backend="diffusion")` 能实例化
- 有一个最小训练命令可以跑通
- 模型文件可以保存并重新加载

### Task 3: Add End-to-End Benchmark Pipeline

目标：增加真正适合夜跑的自动 benchmark，而不是只靠手工执行 4 个脚本。

要求：

- 新增脚本，建议 `scripts/benchmark_pipeline.py`
- 串起以下流程：
  - synthetic data generation
  - dataset conversion
  - multi-algo training (`cql`, `bcq`, `dqn`, `sac`)
  - evaluation on dummy / replay / diffusion（如果 diffusion 未训练好，可自动跳过并说明）
- 产出：
  - `reports/benchmark_summary.json`
  - `reports/benchmark_summary.md`
- 记录每个算法的：
  - mean reward
  - std reward
  - training wall time
  - dataset size
  - model path

验收标准：

- 一条命令可以夜跑整个 benchmark
- 跑完后能看到结构化报告

### Task 4: Harden PRD and Docs for Incremental Workflows

目标：把当前文档改成“增量开发友好”，避免后续 agent 重复实现已完成模块。

要求：

- 更新 `PRD.md`，明确哪些已完成，哪些仍待实现
- 更新 `docs/architecture.md`，加入 device backend 与 diffusion MVP 的位置
- 在 `README.md` 中新增一节：`What Is Already Implemented`
- 在 `README.md` 中新增一节：`Recommended Overnight Jobs`

验收标准：

- 新成员读 README 即可分辨已完成部分与待做部分

## Constraints

- 优先最小改动，复用现有实现
- 不要破坏已经通过的现有测试
- 保持 Windows PowerShell 可运行
- 新增脚本要提供 CLI 参数说明
- 新增测试后，完整测试应继续通过

## Recommended Execution Order

1. Task 1: device backend
2. Task 2: diffusion simulator MVP
3. Task 3: benchmark pipeline
4. Task 4: docs hardening

## Safe Run Commands

如果你是在 Windows 本地 clone 中运行 Ralphy，建议先这样试跑：

```powershell
.\ralphy.ps1 --help
.\ralphy.ps1 --init
.\ralphy.ps1 --codex --dry-run --no-commit --no-tests --no-lint --prd .\PRD.ralphy-night.md
```

确认 dry-run 没问题后，再正式夜跑：

```powershell
.\ralphy.ps1 --codex --model gpt-5.4 --usage-limit-wait-hours 8 --no-commit --prd .\PRD.ralphy-night.md
```

如果你是 npm 全局安装：

```bash
ralphy --help
ralphy --init
ralphy --codex --dry-run --no-commit --no-tests --no-lint --prd ./PRD.ralphy-night.md
ralphy --codex --model gpt-5.4 --usage-limit-wait-hours 8 --no-commit --prd ./PRD.ralphy-night.md
```

## Final Acceptance

夜跑结束后，结果至少应包括：

- 可用的 `device` backend
- 不再是纯占位的 `diffusion_sim.py`
- 可直接运行的 benchmark 脚本与报告
- 更新后的 README / architecture / PRD
- 测试结果摘要