# 语义应急巡检阶段报告

## 结论

**当前原型尚不能证明大小模型协同有净收益。** 语义任务的规则 oracle 比无任务书规则高 0.136（配对 95% CI [0.109, 0.166]），因此阶段 A 的任务价值门槛通过。但阶段 B 的 1.5B 执行器在真实 RTX 5090 上，50 种子的加权完成率为 0.638，低于规则 oracle 的 0.908；559 次模型选择中 266 次选到已占用或已完成的目标，无效率 0.476，未达到 <0.1 的门槛。按预注册的执行顺序，阶段 C–E、7 条件主实验及消融**未运行**。不能据此声称 contract 有或没有净收益。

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
| 解析损失 = rule_oracle_brief − contract | 未测：阶段 B 未通过 |
| 双向增益 = contract − one_way | 未测：阶段 B 未通过 |
| 净收益 = contract − rule_no_brief | 未测：阶段 B 未通过 |

阶段 C 的 7B 落地率、阶段 D 的 7 条件与四预算、阶段 E 的消融、通信 bit、任务数据送达率及 PNG 图均未产生实测值。当前只有阶段 A/B 的结果，不能填补这些表格或制造主实验区间。要继续，需先在独立开发种子上改进执行器候选接口，再重新完成阶段 B 的 50 种子门槛；后续阶段应保持本次任务、规则基线、权重与指标冻结。

## 复核

`.venv/bin/python -m pytest -q tests/test_semantic.py`：22 passed。环境记录见 [ENVIRONMENT.md](ENVIRONMENT.md)。
