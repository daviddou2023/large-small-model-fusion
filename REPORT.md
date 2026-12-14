# 语义应急巡检阶段报告

**当前可验收结论：B1 六项诊断完成，1.5B 的 B2 非劣门槛失败；B3 五规模中最低通过者为 Qwen3-4B-Instruct-2507，7B 也通过，B4 未触发。C 的目标落地率通过，禁飞区解析质量低。D 已产生探索数据，但其请求触发与通信实现不满足指定 contract 定义，不能验收，不能据此声称协同有净收益。E 未运行。**

## D 实现复核：探索结果不可作为主实验

以下 D 数字保留用于调试，不作为有效性结论。当前实现有四项未满足要求：

1. contract 在固定步数请求字段，未根据机载不确定或观测冲突触发，也没有重新向7B发送局部冲突后获得细化。
2. contract_value 的历史命中估计使用每步是否完成目标，不能代表建议命中率；其轨迹与 contract 完全相同，未有效检验价值回退。
3. 4B 选择的实测时延只记录，未完整推进并发环境；集中式基线用真实步钟，两类方法的时延处理不一致。集中式方法也未按四个整回合预算统一限流。
4. 探索阶段规则基线仍为旧控制策略，协同条件采用 B2 的任务承诺与额外候选过滤，控制策略差异与协同效果混杂。字段的按序截断与固定矩形数量限制也使512预算未充分使用，不能视为无预算消融。

因此下列 +0.075 仅是不同实现之间的描述性配对差，**不是已证实的协同净收益**。不应把探索结果扩写成论文结论。D 需先修正统一控制/时间入口、请求触发、价值统计与通信限流，再以新目录复跑；旧任务、评分、旧基线文件和全部结果保留。`semantic/stage_e.py` 和 `stage_e_parse_no_update.py` 目前只是未验收脚本，尤其其中 unlimited=512 不等于无预算，不得用于报告 E 结果。

## 阶段 D 探索数据（不通过验收）

命令：`.venv/bin/python -m semantic.stage_d --seed 7000 --count 50 --budget 256 --output results/semantic/stage_d_256`，耗时 160.63 秒。50 个配对种子，模型为 Qwen3-4B-Instruct-2507 执行器；7B 解析采用 C 阶段完全同输入的真实输出与时延回放。逐 episode 数据 [episodes.csv](results/semantic/stage_d_256/episodes.csv)、独立提取的本次 4B [调用记录](results/semantic/stage_d_256/model_calls.jsonl)、均值及区间 [conditions.csv](results/semantic/stage_d_256/conditions.csv)、配对分解 [paired_summary.json](results/semantic/stage_d_256/paired_summary.json)、[图](results/semantic/stage_d_256/conditions.png)。集中式探索数据单独保存，时钟与预算口径不同，不能并入有效主表。

| 条件 | 加权完成率均值（95% CI） | 平均模式 bit | 平均线上 bit | 任务包送达率 |
| --- | --- | ---: | ---: | ---: |
| rule_no_brief | 0.772 [0.746, 0.792] | 0 | 0 | 1.000 |
| rule_oracle_brief | 0.908 [0.891, 0.924] | 0 | 0 | 1.000 |
| slm_oracle（本轮为4B） | 0.930 [0.918, 0.944] | 0 | 0 | 1.000 |
| one_way | 0.764 [0.754, 0.773] | 178.8 | 4778.1 | 0.983 |
| contract | 0.847 [0.817, 0.875] | 179.1 | 4611.4 | 1.000 |
| contract_value | 0.847 [0.817, 0.875] | 179.1 | 4611.4 | 1.000 |

| 配对分解 | 均值（95% CI） |
| --- | --- |
| 语义价值：oracle − no brief | +0.136 [0.109, 0.166] |
| oracle − contract，含解析、压缩、延迟、执行损失 | +0.061 [0.032, 0.092] |
| 双向条件差：contract − one_way | +0.084 [0.053, 0.113] |
| 净收益：contract − no brief | +0.075 [0.038, 0.115] |
| 价值回退增量：contract_value − contract | 0.000 [0, 0] |

contract 与 contract_value 在本格轨迹完全相同，价值比较没有产生额外收益。每回合更新解析约延迟 37 步，contract 多数更新后步使用均匀回退；安全层记录过滤前真实禁飞区危险提议共 158 次、实际进入 0。one_way 与 contract 模式 bit 相近，但字段分配不同；+0.084 是**整个条件差**，不能单独归因于双向请求。首次实现曾误给更新第二份预算，约 500 模式 bit，其探索结果保留在 `stage_d_256_overspend/`，未纳入这里的比较。`stage_d_256_prebudgetfix/` 是中断的修订试跑。真实 7B 更新时延来自 C 调用，4B 执行器调用在 D 中实测；集中式基线未回放 C。

## 阶段 B 复诊更新（2026-12-14）

B1 复盘确认旧版 47.6% 无效选择全部发生在**五候选接口仍显示不可用目标**时，模型输出格式与编号均合法。位置 2 占 207/266 次无效选择，但连续同编号率 0.350 与按边际频率独立抽取的 0.338 接近，不能称为固定单一编号。六项诊断及逐调用记录见 [diagnosis_b1](results/semantic/diagnosis_b1/B1.md)。

| B1 检查 | 结果 |
| --- | --- |
| 无效位置 0/1/2/3/4 | 0 / 1 / 207 / 0 / 58 次 |
| 同种子相邻调用同编号 | 178/509 = 0.350；边际频率参考值 0.338 |
| 合法选择后悔值 | 平均 0.01732，中位 0.01210；无效选择单列，不混入平均 |
| 所在 episode 条件完成率 | 合法调用 0.635，无效调用 0.646；含安全回退，不能做因果解释 |
| 输入 token 四分位无效率 | 0.355 / 0.558 / 0.517 / 0.469，无单调上升 |
| 可用候选数 1/2/3/4/5 | 122 / 139 / 148 / 100 / 50 次 |

六个对应 CSV 为 [位置](results/semantic/diagnosis_b1/01_invalid_by_position.csv)、[重复](results/semantic/diagnosis_b1/02_index_repeat.csv)、[后悔值](results/semantic/diagnosis_b1/03_regret.csv)、[条件完成](results/semantic/diagnosis_b1/04_conditional_completion.csv)、[token 分箱](results/semantic/diagnosis_b1/05_tokens_vs_invalid.csv)、[可用数量](results/semantic/diagnosis_b1/06_available_count.csv)。

B2 在固定任务上改为只显示前两名可用候选，约束输出 A/B。首次 50 种子运行无效输出 0/960，但完成率 0.460，规则 top1 为 0.923；频繁重新分配打断了连续驻留，失败结果保留在 [stage_b2](results/semantic/stage_b2/summary.json)。让规则维持已选择目标直到完成或第 20 步更新后，50 种子完成率升至 0.749（95% CI [0.709, 0.787]），规则 top1 为 0.932（[0.919, 0.944]），配对差 -0.183（[-0.224, -0.146]）；无效输出 0/408，仍**未通过**非劣门槛。相同接口的 `rule_top2_oracle` 为 0.943，headroom 均值 0.011，5/50 个种子超过 0.1。逐种子、headroom、调用记录见 [stage_b2_committed](results/semantic/stage_b2_committed/summary.json)。

B3 用相同 50 种子扫描执行器规模。Qwen2.5-0.5B-Instruct 的完成率 0.781、Qwen2.5-1.5B-Instruct 为 0.749、Qwen2.5-3B-Instruct 为 0.800，均未通过；实际采用的 Qwen3-4B-Instruct-2507 为 0.930（95% CI [0.918, 0.944]），相对 top1 差 -0.0012（[-0.0066, 0.0039]），**通过**；Qwen2.5-7B-Instruct 为 0.928（[0.916, 0.942]），相对规则 top1 的配对差 -0.0033（[-0.0101, 0.0030]），也**通过**。所有模型无效输出率为 0。4B 的严格种子胜率 0.02，平局率 0.94；7B 的严格种子胜率 0.02，平局率 0.92。通过仅表明没有明显拖后腿，不证明增量收益。最低已测可用规模为 4B。完整尺度数据与带 95% 区间的 [曲线](results/semantic/stage_b3_v2/scale.png) 在 [stage_b3_v2](results/semantic/stage_b3_v2/scale.csv)。B4 的触发条件（所有规模均未通过）不成立，未启用。4B 首次加载与正在运行的 C 阶段 7B 解析冲突导致显存不足，待 7B 退出后独占 GPU 重跑成功；失败运行没有产生模型选择数据。B3 首轮后补了 k=0 规则探索，五个规模完整重跑至 v2；首轮结果保留，本场景分数逐模型一致。

| 执行器规模 | 加权完成率均值（95% CI） | 无效率 | 调用数 | p50 / p95 秒 | B2 门槛 |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen2.5 0.5B | 0.781 [0.735, 0.825] | 0 | 409 | 0.010 / 0.011 | 未过 |
| Qwen2.5 1.5B | 0.749 [0.709, 0.787] | 0 | 408 | 0.024 / 0.026 | 未过 |
| Qwen2.5 3B | 0.800 [0.761, 0.838] | 0 | 409 | 0.051 / 0.054 | 未过 |
| Qwen3 4B Instruct 2507 | 0.930 [0.918, 0.944] | 0 | 407 | 0.066 / 0.071 | 通过 |
| Qwen2.5 7B | 0.928 [0.916, 0.942] | 0 | 407 | 0.104 / 0.186 | 通过 |

同接口规则 top1 为 0.932。headroom（特权 top2 oracle 减规则 top1）均值 0.011（配对 95% CI [0.0027, 0.0209]），仅 5/50 个种子大于 0.1。4B、7B 主要与 top1 平局；0.5B 到 3B 的损失说明受限字母输出解决了**格式无效**，仍未解决二选一比较质量。按种子 bootstrap 的胜率区间逐规模在 `stage_b3_v2_*/winrate_ci.json`。

本段 B1 命令：`.venv/bin/python -m semantic.diagnose_b1`，耗时 0.02 秒，无新模型调用。B2 任务承诺版命令：`.venv/bin/python -m semantic.stage_b2 --seed 7000 --count 50 --output results/semantic/stage_b2_committed`，耗时 23.94 秒。B3 v2 统一命令模板：`.venv/bin/python -m semantic.stage_b2 --model <实际模型路径> --label <规模> --seed 7000 --count 50 --output results/semantic/stage_b3_v2_<规模>`；0.5B / 1.5B / 3B / 4B / 7B 耗时分别为 19.53 / 24.95 / 35.81 / 42.24 / 68.37 秒，输入 token 分别为 138445 / 137897 / 138325 / 137518 / 137518，输出 token 分别为 409 / 408 / 409 / 407 / 407。所有调用继续写入 [raw.jsonl](logs/raw.jsonl)，可用 `stage=B2`、模型路径与种子过滤。

阶段 C 命令：`.venv/bin/python -m semantic.stage_c --seed 7000 --count 50 --output results/semantic/stage_c`，耗时 1328.99 秒。50 个种子各有初始与更新版任务书，共 100 个解析样本；目标落地率 0.996（95% CI [0.988, 1.000]），优先级平均绝对误差 0.0894（[0.0655, 0.1161]），禁飞区 IoU 0.515（[0.490, 0.539]），两次重试失败后回退 2/100。目标落地率通过 >0.7 门槛，但禁飞区质量低：模型常同时保留旧烟羽和更新烟羽，初始/更新版 IoU 分别为 0.465/0.565。**落地率包含两次解析失败后均匀意图回退**；只看 98 个有效模型解析，落地率 0.9959。500 个目标的截止时间有 64 个预测不符（12.8%）。逐任务书数据与模型输出在 [stage_c](results/semantic/stage_c/briefs.csv)，区间在 [intervals.json](results/semantic/stage_c/intervals.json)，额外质量检查在 [quality_checks.json](results/semantic/stage_c/quality_checks.json)。C 的禁飞区错误不得由隐藏真值替它修正后用于普通方法。

## 旧版阶段 B 结果（保留作为接口诊断对照）

语义任务的规则 oracle 比无任务书规则高 0.136（配对 95% CI [0.109, 0.166]），阶段 A 通过。旧版五候选阶段 B 的 1.5B 在 RTX 5090 上，50 种子加权完成率为 0.638，低于规则 oracle 的 0.908；559 次选择中 266 次选到不可用目标。此失败促成上述 B1–B3 接口诊断和修订。

## 阶段 A：任务校验

命令：`.venv/bin/python -m semantic.stage_a --inspection-steps 12 --seed 7000 --count 50 --output results/semantic/stage_a_v2`。耗时 10.76 秒。原始逐种子数据：[episodes.csv](results/semantic/stage_a_v2/episodes.csv)；汇总：[summary.json](results/semantic/stage_a_v2/summary.json)，各条件区间：[metrics.json](results/semantic/stage_a_v2/metrics.json)。50 个配对种子，1000 次配对 bootstrap。

| 条件或差值 | 加权完成率均值 | 95% CI |
| --- | ---: | ---: |
| rule_no_brief | 0.772 | [0.746, 0.792] |
| rule_oracle_brief | 0.908 | [0.891, 0.924] |
| 语义价值：oracle − no brief | +0.136 | [0.109, 0.166] |

五项操纵检查：优先级向量对均匀向量的平均 L1 距离 0.270；第 20 步意图改变后目标选择变化率 1.000；变化状态的后续加权结果平均差 0.121（50 例）；更新前后禁飞区 IoU 0.188；旧意图在更新后的过滤前危险提议率 0.038（152/4003）。这些是任务内部诊断，不是协同效果估计。

原始 6 步驻留版本的语义价值仅 0.072，未过门槛；文件保留在 [stage_a](results/semantic/stage_a/summary.json)。由于几乎所有目标被完成，设计在模型实验前将驻留改为 12 步，其余权重和评分不变；修订记录见 [DESIGN.md](DESIGN.md)。此选择提高了任务难度，也限制结果的外部有效性。旧结构化栅格工程和结果未删除。

## 阶段 B：执行器校验

命令：`.venv/bin/python -m semantic.stage_b --device cuda --seed 7000 --count 50 --output results/semantic/stage_b`。耗时 132.70 秒，模型加载 1.14 秒，峰值 PyTorch 显存约 2997 MiB。逐种子数据：[episodes.csv](results/semantic/stage_b/episodes.csv)，200 个接口诊断记录：[diagnostic_states.csv](results/semantic/stage_b/diagnostic_states.csv)，汇总：[summary.json](results/semantic/stage_b/summary.json)，区间与调用成本：[metrics.json](results/semantic/stage_b/metrics.json)。所有真实模型输入、输出、解析、时延、token 在 [raw.jsonl](logs/raw.jsonl) 中按 `stage=B` 和种子 7000–7049 筛选。

| 条件或差值 | 加权完成率均值 | 95% CI |
| --- | ---: | ---: |
| slm_oracle | 0.638 | [0.598, 0.677] |
| rule_oracle_brief | 0.908 | [0.890, 0.923] |
| slm_oracle − rule_oracle_brief | -0.270 | [-0.307, -0.232] |

实际 1.5B 调用 559 次，输入 token 385080，输出 token 11536；调用时延 p50 0.260 秒、p95 0.287 秒。安全层阻止了全部 266 次无效目标选择，并回退到规则；真实禁飞区进入次数为 0。这里的无效率按**实际调用**计，不包含缓存的动作。

失败样本分类：266/266 次无效选择都是 schema 合法、编号 0–4 范围内，但候选的 `available=false` 且 `expected_gain=-1`；解析错误或越界编号 0 次。例：种子 7000、第 0 步、第 1 架机选编号 4，而同回合它已被第 0 架机占用。开发种子中，显式可用标志、收益、候选顺序变化后仍观察到固定编号选择。候选可用性和缓存校验已修复，仍无法达到预定门槛。这指向**执行器对候选数值与占用约束的遵循不足，以及五候选接口含无效占位项**；不能归咎于 7B，因为此阶段使用真实意图。

## 四段分解与后续阶段

| 分解项 | 本次结果 |
| --- | --- |
| 语义价值 = rule_oracle_brief − rule_no_brief | +0.136，[0.109, 0.166] |
| 解析损失 = rule_oracle_brief − contract | 尚无有效 D 结果 |
| 双向增益 = contract − one_way | 尚无有效 D 结果 |
| 净收益 = contract − rule_no_brief | 尚无有效 D 结果 |

阶段 C 已测；阶段 D 的各预算和集中式运行均仅为探索，正式实验尚未完成，E 消融尚未运行。D 的实时约束已记录在 [stage_d_feasibility](results/semantic/stage_d_feasibility/summary.json)：C 的 7B 解析 p50 12.46 秒，约 35.6 个仿真步；4B 与 7B 同时 fp16 加载曾触发 GPU OOM。D 必须显式处理消息到达时间和模型换入，不能把预计算的更新当作即时到达。

## 复核

`.venv/bin/python -m pytest -q`：29 passed。环境记录见 [ENVIRONMENT.md](ENVIRONMENT.md)。
