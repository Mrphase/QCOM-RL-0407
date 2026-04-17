# PRD: DVFS-RL Offline Reinforcement Learning for GPU Tuning

## Overview
重构 QCOM-RL 为模块化、可扩展的离线 RL 框架，用于高通 GPU DVFS 参数自动调优。

## Goals
1. 解耦数据采集、环境模拟、训练、评估四大模块
2. 基于 d3rlpy 实现多算法离线 RL (CQL/BCQ/DQN/SAC)
3. Dummy Simulator 完整实现，无需手机即可开发测试
4. LinUCB 安全探索 agent
5. Safety guardrail 动作过滤
6. 完整 CLI 工具链

## Non-Goals (out of scope)
- Diffusion simulator 实际训练（仅接口占位）
- 在线 deployment pipeline
- 多设备/多游戏泛化

## Technical Architecture
见 docs/architecture.md

## Micro-Tasks

### Task 1: Verify Installation
```
pip install -e . && python -c "import dvfs_rl; print('OK')"
```

### Task 2: Run Unit Tests
```
pytest tests/ -v --tb=short
```

### Task 3: Generate Synthetic Data
```
python scripts/simulate.py --n-episodes 5 --policy random --out-dir data/raw/synthetic --seed 42
```

### Task 4: Convert to Dataset
```
python scripts/convert_dataset.py --raw-dir data/raw/synthetic --out data/processed/dataset.npz
```

### Task 5: Train CQL
```
python scripts/train.py --algo cql --dataset data/processed/dataset.npz --n-steps 10000 --out models/
```

### Task 6: Evaluate CQL
```
python scripts/evaluate.py --algo cql --model models/cql_model --backend dummy --n-episodes 5
```

### Task 7: Fix Any Issues
```
Review test results and fix import errors, type mismatches, or config issues.
```

## Success Criteria
- `pip install -e .` succeeds
- `pytest tests/` all pass
- End-to-end pipeline: simulate → convert → train → evaluate runs without error
