# 实习生一面题库与统一评价标准

## 1. 面试目标

参考 QCOM-RL-0407 这个项目，一面不应该只考候选人会不会背 DQN、PPO、CQL 这些名词，而应该看他是否真的做过以下几件事：

- 把真实问题抽象成 MDP 或 contextual bandit。
- 处理过离线数据、奖励设计、数据覆盖不足、分布偏移、sim2real gap。
- 能把算法、数据管线、评估指标、安全约束和工程落地串起来。
- 有稳定的学习输入，包括论文、书、代码库、实验记录和大模型使用习惯。

这个项目本身就包含了这些真实约束：

- 192 个离散动作。
- 18 维状态空间。
- 多目标奖励：FPS 优先，其次频率和功耗。
- Dummy / Replay / Diffusion / Device 多层后端。
- Safety guardrail 动作过滤。
- LinUCB 到 Offline RL 再到 Hybrid controller 的路线。

因此，一面的标准不应是“懂不懂 RL 概念”，而应是“有没有做过带约束的 RL 工程”。

## 2. 推荐面试流程

建议 25 到 35 分钟，固定结构如下：

1. 3 分钟：候选人讲一个做过的最完整项目。
2. 10 分钟：深度强化学习核心追问。
3. 8 分钟：工程习惯、论文输入、大模型使用、代码反应速度。
4. 8 分钟：结合 QCOM-RL-0407 做场景题。
5. 3 分钟：反问与岗位匹配。

## 3. 统一评价维度

建议总分 100 分。

| 维度 | 权重 | 重点看什么 |
|---|---:|---|
| 问题建模能力 | 20 | 能否把真实系统建成状态、动作、奖励、约束 |
| RL 深度 | 20 | 是否真正理解 offline RL、exploration、distribution shift、OPE |
| 数据与实验能力 | 20 | 是否会做数据清洗、覆盖分析、ablation、误差归因 |
| 工程实现能力 | 20 | 是否写过可跑通的 pipeline、CLI、测试、日志、复现实验 |
| 学习输入与成长速度 | 10 | 论文、书、代码库、大模型使用是否有效 |
| 沟通与 ownership | 10 | 是否讲得清楚，是否能独立拆任务和推进 |

### 分数锚点

每个维度可按 1 / 3 / 5 档快速打分。

| 分档 | 含义 |
|---|---|
| 1 分 | 只会讲概念或课程作业，缺少真实细节 |
| 3 分 | 做过项目，能说清主要模块，但细节和边界意识一般 |
| 5 分 | 做过端到端工程，能说明 trade-off、失败案例和诊断方法 |

## 4. 核心问题：判断有没有深度强化学习经验

下面这 5 个问题已经足够把“看过一些视频”和“真正做过 RL 系统”的人分开。

### 问题 1：你做过的最完整的 RL 项目是什么

直接问：

- 你的 state、action、reward 分别怎么定义。
- 为什么这么定义，不这么定义会怎样。
- 你最后的线上或离线指标是什么。

重点听：

- 候选人是否能把问题说成一个完整闭环。
- 是否能说明 reward 和真实业务目标之间的映射。
- 是否知道“目标指标”和“训练代理指标”可能不一致。

### 问题 2：如果把这个 DVFS 项目交给你，你会怎么建模

直接问：

- 手机性能调优更像 MDP、contextual bandit，还是 supervised learning。
- 192 个离散动作怎么处理。
- FPS、频率、功耗和安全约束应该怎么放进 reward 或 constraint。

重点听：

- 是否会区分 bandit 与 sequential decision making。
- 是否理解真实系统里 reward 不是唯一约束，还要有 hard guardrail。
- 是否能解释离散动作空间下为什么 CQL / BCQ 合适。

### 问题 3：offline RL 最难的坑是什么

直接问：

- 为什么 offline RL 容易学到虚高 Q 值。
- 数据覆盖不足时会发生什么。
- 你会如何判断一个 action 在数据里不可靠。

重点听：

- 是否提到 OOD action、distribution shift、conservative value estimation。
- 是否提到 action coverage、behavior policy、uncertainty 或 seen-actions filter。
- 是否知道不是“数据越多越好”，而是“覆盖与质量”更关键。

### 问题 4：奖励设计你怎么做，怎么防止 reward hacking

直接问：

- 如果 reward 是 FPS 优先，频率和功耗其次，你会怎么配权重。
- 你如何发现 agent 在钻 reward 的空子。
- 你会看哪些曲线判断训练方向是错的。

重点听：

- 是否会把主目标和次目标拆开分别看。
- 是否会做 ablation 和 reward sensitivity analysis。
- 是否知道 reward 漂亮不等于真实性能提升。

### 问题 5：sim2real gap 你怎么处理

直接问：

- Dummy simulator 跑得很好，但上真机不工作，可能为什么。
- 你会怎么缩小 simulator 和 device 的差距。
- 如果只能做一个最小闭环验证，你会做什么。

重点听：

- 是否提到 domain gap、temporal correlation、hidden variables、measurement noise。
- 是否会做 replay validation、held-out scene evaluation、uncertainty-aware fallback。
- 是否有“先定义最小可信验证”的意识，而不是上来就追求完整系统。

## 5. 增加的标准化快问快答

这些问题适合统一横向比较，答案没有唯一标准，但可以很快看出候选人的日常工作习惯。

### 大模型使用习惯

- 你平时每天大概会消耗多少 token，主要用在哪三类任务上。
- 你最常把大模型用于哪一步：读论文、写脚手架、调 bug、改实验配置还是写文档。
- 给一个你最近真实通过大模型节省时间的例子，节省了多少时间。
- 你什么时候明确知道“这次不能信模型，必须自己验证”。

重点看：

- 是否把大模型当放大器，而不是当答案机。
- 是否有验证闭环。
- 是否能量化产出，而不是停留在“我经常用”。

### 论文和书的输入

- 最近 6 个月读过哪些书，哪些是真的读完并用到项目里。
- 最近读过哪些 RL、sequence modeling、diffusion、systems 论文。
- 读过哪篇论文后，你真正复现过其中一个部分。
- 如果只能保留 3 篇论文作为你的工具箱，会留哪 3 篇。

重点看：

- 是否说得出论文核心假设和局限，而不是只会报标题。
- 是否能把阅读输入转化为代码或实验。

### 代码反应速度

- 你脑子里反应最快的五行代码是什么，为什么。
- 现场让你写一个 discounted return、masked argmax、soft update、set_seed 或 replay buffer append，你最想写哪个。
- 你最熟的 PyTorch 五行代码是什么，为什么这么熟。

重点看：

- 是否有真正熟到肌肉记忆的代码块。
- 是否知道自己最稳的基本功是什么。

### 实验习惯与 debug 能力

- 你最近一次把实验跑错一整天是因为什么。
- 你如何判断提升来自算法，而不是随机种子或数据泄露。
- 你平时怎么记实验，靠脑子、表格、WandB、TensorBoard 还是自己的日志系统。
- 当模型结果和直觉相反时，你第一步排查什么。

重点看：

- 是否做过真实实验而不是只跑 demo。
- 是否有复现性意识和归因能力。

### ownership 与推进方式

- 如果给你 2 周独立做一个项目，你怎么拆里程碑。
- 你更喜欢先写 baseline 还是先写 full version，为什么。
- 你过去有没有把一个方向主动收窄过，为什么。
- 你如何定义“这个任务今天可以交付了”。

重点看：

- 是否会收敛问题。
- 是否有最小闭环意识。

## 6. 结合本项目的场景追问题库

这部分最适合区分候选人是否能快速进入你现在的方向。

### 场景题 1：动作覆盖不足

现在 192 个动作里只覆盖了约 33 个动作，你会怎么判断能不能训练 CQL？

可追问：

- 你会先看动作覆盖率、状态覆盖率还是 reward 分布。
- 你会怎么补数据，是安全探索、LHS、bandit 还是 simulator augmentation。
- 你会怎么避免补出来的数据污染训练。

### 场景题 2：安全约束

如果 agent 提议一个可能导致掉帧或功耗过高的动作，你会把限制放在 reward 里还是 guardrail 里？

可追问：

- soft penalty 和 hard filter 分别解决什么问题。
- seen-actions filter、blocked-actions、fallback action 应该怎么设计。

### 场景题 3：Diffusion simulator

如果让你做一个 conditional diffusion simulator，输入 state 和 action，输出 next state，你第一版最小实现怎么定。

可追问：

- 预测 next state 还是整段 trajectory。
- 如何评估生成数据是否可用于训练，而不只是“看起来像”。
- 如何比较 diffusion、VAE、MLP ensemble 的收益。

### 场景题 4：性能因子挖掘

如果把手机性能调优类比成“量化因子研究”，你会怎么定义因子、标签和检验方式。

可追问：

- 因子是瞬时值、滑窗统计还是 regime 特征。
- 你会不会做滞后项、交叉项、分场景分层分析。
- 怎么避免伪相关。

### 场景题 5：自动化游戏流程

为了采集更多真实数据，你怎么把游戏启动、进图、设置、性能测试、异常恢复自动化。

可追问：

- OCR / template matching / ADB / UI state machine 怎么组合。
- 如果 UI 变了、弹窗多了、网络异常了怎么兜底。
- 你怎么把流程做到可重跑、可恢复、可审计。

## 7. 统一打分表

可以在面试时直接边问边打。

| 维度 | 1 分表现 | 3 分表现 | 5 分表现 |
|---|---|---|---|
| 问题建模能力 | 只能讲算法，不会抽象任务 | 能定义 state/action/reward | 能讲清约束、边界和失败模式 |
| RL 深度 | 只会讲 DQN/PPO 概念 | 知道 offline RL 和 exploration | 能解释 OOD、coverage、Q overestimation |
| 数据与实验能力 | 很少做 ablation | 会看曲线，会调参 | 能系统做 coverage、ablation、误差归因 |
| 工程实现能力 | 主要是 notebook | 能写脚本跑通流程 | 做过 CLI、日志、测试、复现、异常处理 |
| 学习输入与成长速度 | 书和论文很少 | 会持续阅读 | 阅读能转成代码和实验 |
| ownership | 依赖别人拆任务 | 能独立做子模块 | 会主动收敛问题并交付闭环 |

### 一面建议结论

| 结论 | 特征 |
|---|---|
| 强烈推荐 | 至少 3 个维度接近 5 分，且没有明显短板 |
| 推荐 | 基本功扎实，有一个方向明显强 |
| 待定 | 课程基础可以，但缺少真实工程经历 |
| 不推荐 | 概念化严重，无法落到实验和系统实现 |

## 8. 适合实习生独立完成的项目池

下面这些项目和 QCOM-RL-0407 强相关，适合按 2 到 8 周拆成独立课题。

### 项目 A：Diffusion-based 手机性能数据生成器

目标：

- 做一个条件生成模型，输入当前 state 和 action，输出 next state 或短 horizon trajectory。

适合原因：

- 明确对接当前 diffusion_sim 占位模块。
- 能覆盖 sim2real、生成模型、时序建模、离线评估。

建议 scope：

- 第一版只做 single-scene、single-device、one-step next-state prediction。
- 先和 MLP ensemble、VAE 做基线对比，不要一上来做完整长序列 diffusion。

交付标准：

- 一个可训练脚本。
- 一套离线评估指标，例如 per-feature MAE、distribution match、rollout drift。
- 一个能接入 DVFSEnv 的最小 simulator backend。

### 项目 B：性能因子挖掘与参数研究

目标：

- 像做量化研究一样，从帧级性能数据中挖因子，判断哪些特征对掉帧、功耗、频率切换更敏感。

适合原因：

- 对实习生很友好，数据分析和系统理解结合紧密。
- 结果能反哺 reward、state space、guardrail 和 simulator。

建议 scope：

- 从单游戏单设备开始。
- 做滞后特征、滑窗统计、交叉特征、regime 分层。
- 用 SHAP、feature importance、mutual information、IC 分析做多视角验证。

交付标准：

- 因子报告。
- 因子稳定性分析。
- 至少 3 个能真正进入模型或 guardrail 的高价值特征建议。

### 项目 C：Offline RL 算法 benchmark

目标：

- 系统比较 CQL、BCQ、DQN、DiscreteSAC 在同一数据集上的训练稳定性和收益。

适合原因：

- 与现有 d3rlpy 接口直接衔接。
- 能考察 candidate 的实验设计能力而不是只会调一个模型。

建议 scope：

- 固定数据集和评估 protocol。
- 比较不同 action coverage、不同 reward 权重、不同随机种子。

交付标准：

- 统一实验表格。
- 训练曲线与统计显著性结论。
- 一份“什么时候该用哪种算法”的经验总结。

### 项目 D：Safety guardrail 升级

目标：

- 把当前 rule-based filter 升级成数据驱动的 risk filter 或 uncertainty-aware filter。

适合原因：

- 范围可控，直接有业务价值。
- 很适合一名工程型实习生独立推进。

建议 scope：

- 先做 seen-actions 约束、blocked action 自动挖掘、fallback ranking。
- 再做基于历史统计或 ensemble uncertainty 的风险估计。

交付标准：

- 明确的风险规则或风险分数。
- guardrail 前后对比：掉帧率、保守性、收益损失。

### 项目 E：自动化游戏采集流程

目标：

- 自动化完成登录、设置、性能测试入口、场景切换、异常恢复、结果落盘。

适合原因：

- 对真实数据采集效率提升非常直接。
- 也是后续 sim2real 和 offline RL 的基础设施。

建议 scope：

- 先做一个游戏、一个固定流程。
- 用 ADB + OCR + template matching + 状态机，不追求通用性。

交付标准：

- 成功率统计。
- 异常恢复策略。
- 自动生成 manifest 和日志截图。

### 项目 F：状态空间与奖励函数重设计

目标：

- 重新设计 observation 和 reward，验证是否能带来更稳的训练与更可解释的行为。

适合原因：

- 非常适合有一定算法直觉但工程经验一般的实习生。
- 很容易做成一个清晰的 ablation 课题。

建议 scope：

- 比较原始状态、压缩状态、因子增强状态。
- 比较不同 reward 组合和权重。

交付标准：

- 清晰的 ablation matrix。
- 对应的训练稳定性、最终 reward、真实指标变化结论。

### 项目 G：Hybrid controller 原型

目标：

- 做一个 offline top-k candidate + safety filter + online bandit 的原型控制器。

适合原因：

- 这是路线图里最有代表性的系统课题。
- 能同时考察 RL、bandit、系统约束和架构能力。

建议 scope：

- 先在 dummy / replay backend 完成闭环。
- 不要直接上 device。

交付标准：

- 控制器结构图。
- 各模块接口。
- 相比单一 agent 的收益和风险对比。

### 项目 H：数据质量审计与覆盖分析工具

目标：

- 自动统计 CSV / manifest 的完整性、动作覆盖、状态覆盖、异常值、漂移和重复轨迹。

适合原因：

- 工程量合适，价值明确，能快速交付。
- 对后续所有训练和模拟器项目都有帮助。

交付标准：

- 一个命令行工具或报告脚本。
- 覆盖率图表。
- 明确指出哪些数据可用、哪些数据风险高。

## 9. 最推荐给实习生的 4 个方向

如果你想挑“最可能独立做成”的题目，优先级建议如下：

1. 数据质量审计与覆盖分析工具。
2. 自动化游戏采集流程。
3. 性能因子挖掘与参数研究。
4. Safety guardrail 升级。

如果候选人更偏算法，优先级建议如下：

1. Offline RL benchmark。
2. 状态空间与奖励函数重设计。
3. Diffusion-based 手机性能数据生成器。
4. Hybrid controller 原型。

## 10. 一面中的红旗信号

- 只会说 PPO、DQN、SAC 的定义，但不会把项目讲成 state-action-reward-constraint。
- 说做过 RL，但说不出数据怎么来、怎么评估、怎么做 ablation。
- 论文读了很多，但没有一次真正复现或改造过实现。
- 大模型用得很多，但没有验证习惯，也说不出边界。
- 项目经历全是 notebook，几乎没有脚本、日志、配置、测试、复现意识。
- 面对 sim2real、reward hacking、数据覆盖不足这类问题没有具体思路。

## 11. 一句话评价模板

为了统一记录，可直接用下面句式：

- 该候选人强在 ______，弱在 ______，如果录用更适合做 ______ 类型课题。
- 该候选人对 RL 的理解更偏 ______，工程实现能力处于 ______ 水平，独立推进能力 ______。
- 如果给他 4 周时间，最可能做成的项目是 ______，风险点在 ______。