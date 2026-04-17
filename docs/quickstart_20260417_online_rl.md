# 快速上手：在线 RL 调参验证指南

**适用场景**：在 WSL2 环境下，用 Windows Python + ADB 对高通设备进行 GPU DVFS 在线调参。

---

## 0. 环境准备

```bash
# Python（Windows 版，已装好依赖）
PYTHON=/mnt/c/Python312/python.exe

# ADB（Windows 版）
ADB=/mnt/d/Tools/ADB/platform-tools/adb.exe

# ADB Windows 格式路径（Python subprocess 需要）
ADB_WIN='D:\Tools\ADB\platform-tools\adb.exe'

# 项目目录
cd /mnt/d/D_Code_2/QCOM-RL-0407
```

---

## 1. 设备连通性检查

```bash
# 检查设备是否连接
$ADB devices

# 检查 root 权限
$ADB root

# 读取 GPU 指标
$ADB -s b0a4968f shell "cat /sys/class/kgsl/kgsl-3d0/clock_mhz"        # GPU 频率 (MHz)
$ADB -s b0a4968f shell "cat /sys/class/kgsl/kgsl-3d0/gpubusy"           # GPU 忙碌率
$ADB -s b0a4968f shell "cat /sys/class/power_supply/battery/current_now" # 电流 (μA)

# 检查 DCVS 参数
$ADB -s b0a4968f shell "cat /sys/class/kgsl/kgsl-3d0/gmu/dcvs_tunables/first_step_down"
$ADB -s b0a4968f shell "cat /sys/class/kgsl/kgsl-3d0/gmu/dcvs_tunables/penalty_down"
$ADB -s b0a4968f shell "cat /sys/class/kgsl/kgsl-3d0/gmu/dcvs_tunables/penalty_up"
$ADB -s b0a4968f shell "cat /sys/class/kgsl/kgsl-3d0/gmu/dcvs_tunables/strict_frame"
```

---

## 2. Python 快速验证 ADB Wrapper

```bash
$PYTHON -c "
import sys; sys.path.insert(0, 'src')
from dvfs_rl.utils.adb import ADB

adb = ADB(serial='b0a4968f', binary='$ADB_WIN')
print('GPU freq:', adb.get_gpu_freq_mhz(), 'MHz')
print('GPU busy:', adb.get_gpu_busy_pct(), '%')
print('FPS:',      adb.get_fps())
print('Power:',    adb.get_gpu_power_mw(), 'mW')
print('DCVS fsd:', adb.read_dcvs_param('first_step_down'))
"
```

---

## 3. 运行 LinUCB 在线调参

### 3.1 快速测试（15 秒，无需游戏）

```bash
$PYTHON -c "
import sys; sys.path.insert(0, 'src'); sys.path.insert(0, '.')
from scripts.auto_tune import main
main([
    '--agent', 'linucb',
    '--serial', 'b0a4968f',
    '--adb-binary', '$ADB_WIN',
    '--episode-duration', '15',
    '--action-interval', '3',
    '--monitor-interval', '1',
    '--output-dir', 'data/raw',
])
"
```

### 3.2 正式调参（游戏运行中，140 秒）

```bash
# 先在手机上启动游戏，然后运行：
$PYTHON -c "
import sys; sys.path.insert(0, 'src'); sys.path.insert(0, '.')
from scripts.auto_tune import main
main([
    '--agent', 'linucb',
    '--serial', 'b0a4968f',
    '--adb-binary', '$ADB_WIN',
    '--episode-duration', '140',
    '--action-interval', '10',
    '--monitor-interval', '1',
    '--use-guardrail',
    '--output-dir', 'data/raw',
])
"
```

### 3.3 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--agent` | `linucb` | 算法：`linucb` / `qtable` / `cql` / `bcq` |
| `--serial` | 空 | ADB 设备序列号 |
| `--adb-binary` | `adb` | adb 可执行文件路径 |
| `--episode-duration` | 140 | Episode 总时长（秒） |
| `--action-interval` | 10 | 每次调参间隔（秒） |
| `--monitor-interval` | 1 | 指标采样间隔（秒） |
| `--use-guardrail` | 否 | 启用安全护栏 |
| `--output-dir` | `data/raw` | CSV 输出目录 |

---

## 4. 运行测试

### 4.1 全部测试（无需设备的）

```bash
$PYTHON -m pytest tests/test_env.py tests/test_auto_tune.py tests/test_reward.py \
    tests/test_safety.py tests/test_utils.py tests/test_linucb_convergence.py -v
```

### 4.2 设备集成测试（需连接设备）

```bash
# 设置 ADB_BINARY 环境变量
ADB_BINARY='$ADB_WIN' $PYTHON -m pytest tests/test_integration_device.py -v
```

### 4.3 仅收敛性测试

```bash
$PYTHON -m pytest tests/test_linucb_convergence.py -v
# 约 90 秒，验证 LinUCB 学习能力
```

### 4.4 单个测试

```bash
# 跑单个测试方法
$PYTHON -m pytest tests/test_integration_device.py::TestADBMetricReads::test_gpu_freq_returns_positive -v

# 跑单个测试类
$PYTHON -m pytest tests/test_linucb_convergence.py::TestLinUCBConvergence -v
```

---

## 5. 调试命令

### 5.1 手动写入 DCVS 参数

```bash
# 写入 first_step_down=10
$ADB -s b0a4968f shell "echo 10 > /sys/class/kgsl/kgsl-3d0/gmu/dcvs_tunables/first_step_down"

# 验证回读
$ADB -s b0a4968f shell "cat /sys/class/kgsl/kgsl-3d0/gmu/dcvs_tunables/first_step_down"

# 恢复默认值 (-1)
$ADB -s b0a4968f shell "echo -1 > /sys/class/kgsl/kgsl-3d0/gmu/dcvs_tunables/first_step_down"
$ADB -s b0a4968f shell "echo -1 > /sys/class/kgsl/kgsl-3d0/gmu/dcvs_tunables/penalty_down"
$ADB -s b0a4968f shell "echo -1 > /sys/class/kgsl/kgsl-3d0/gmu/dcvs_tunables/penalty_up"
$ADB -s b0a4968f shell "echo -1 > /sys/class/kgsl/kgsl-3d0/gmu/dcvs_tunables/strict_frame"
```

### 5.2 实时监控 GPU 状态

```bash
# 每秒刷新一次
watch -n 1 "$ADB -s b0a4968f shell 'echo freq=\$(cat /sys/class/kgsl/kgsl-3d0/clock_mhz)MHz busy=\$(cat /sys/class/kgsl/kgsl-3d0/gpubusy)'"
```

### 5.3 检查 SurfaceFlinger FPS（需要游戏运行）

```bash
$ADB -s b0a4968f shell "dumpsys SurfaceFlinger --latency SurfaceView" | head -20
```

### 5.4 查看 action space（192 个动作）

```bash
$PYTHON -c "
import sys; sys.path.insert(0, 'src')
from dvfs_rl.utils.action_space import ActionSpace
a = ActionSpace()
print(f'Total actions: {len(a)}')
for i in [0, 1, 50, 100, 191]:
    act = a[i]
    print(f'  action {i}: fsd={act.first_step_down} pd={act.penalty_down} pu={act.penalty_up} sf={act.strict_frame}')
"
```

### 5.5 手动计算 reward

```bash
$PYTHON -c "
import sys; sys.path.insert(0, 'src')
from dvfs_rl.data.reward import RewardCalculator
calc = RewardCalculator()
# 好的情况：高 FPS，低频率，低功耗
print('Good:', calc.compute(fps=60, gpu_freq_mhz=300, power_mw=2000))
# 差的情况：低 FPS，高频率，高功耗
print('Bad:',  calc.compute(fps=50, gpu_freq_mhz=700, power_mw=5000))
"
```

### 5.6 查看 episode CSV 输出

```bash
ls -lt data/raw/auto_tune_*.csv
# 查看最新的输出
head -5 data/raw/auto_tune_*.csv | tail -1 | tr ',' '\n'
```

---

## 6. 常见问题

### Q: `adb: command not found`
WSL2 下需要用 Windows 的 adb.exe。设置 `--adb-binary` 或 `ADB_BINARY` 环境变量：
```bash
--adb-binary 'D:\Tools\ADB\platform-tools\adb.exe'
```

### Q: GPU power 读取为 0
`/sys/class/kgsl/kgsl-3d0/devfreq/gpu_power` 在此设备上不存在，代码自动 fallback 到 `/sys/class/power_supply/battery/current_now`。这是整机电流而非 GPU 独立功耗，精度有限但可用。

### Q: FPS 始终为 0
正常——需要有游戏或图形密集型应用运行。SurfaceFlinger latency 统计依赖 SurfaceView 帧提交。

### Q: DCVS 参数读取返回 -1
-1 是设备默认值，表示由驱动自动管理。写入具体值（如 10）后会生效。

### Q: 测试报 `No ADB device connected` 被跳过
确保设备已连接且设置了 `ADB_BINARY` 环境变量：
```bash
ADB_BINARY='D:\Tools\ADB\platform-tools\adb.exe' $PYTHON -m pytest tests/test_integration_device.py -v
```

---

## 7. 文件结构速查

```
scripts/
  auto_tune.py          # 在线调参主入口
  monitor_and_tune.py   # QGTF 日志驱动的自动调参
src/dvfs_rl/
  agents/bandit_agent.py   # LinUCB + Q-Table
  env/dvfs_env.py          # Gymnasium 环境（dummy/device/replay）
  env/device_backend.py    # 真机 ADB 后端
  utils/adb.py             # ADB wrapper
  data/reward.py           # 多目标 reward 函数
  safety/guardrail.py      # 安全护栏
configs/
  reward.yaml              # Reward 参数
  dcvs_action_space.json   # 192 个 DCVS 动作定义
tests/
  test_integration_device.py    # 真机集成测试 (13)
  test_linucb_convergence.py    # 收敛性测试 (6)
  test_auto_tune.py             # auto_tune 单元测试 (22)
  test_env.py                   # 环境测试 (13)
```
