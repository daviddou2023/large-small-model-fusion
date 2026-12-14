# 大小模型混合决策最小原型

## 新增语义巡检场景（进行中）

16×16 工业园应急巡检的设计、门槛及统计口径见 [DESIGN.md](DESIGN.md)，环境现状见 [ENVIRONMENT.md](ENVIRONMENT.md)，阶段结果见 [REPORT.md](REPORT.md)。新代码在 `semantic/`，新结果在 `results/semantic/`；原有 8×8 对照工程与结果保留。阶段 A、B1–B3、C 已完成；D 已有探索数据，但实现未满足实验定义，需修正并重跑；E 尚未运行。

```bash
.venv/bin/python -m pytest -q tests/test_semantic.py
.venv/bin/python -m semantic.stage_a --inspection-steps 12 --seed 7000 --count 50 --output results/semantic/stage_a_v2
.venv/bin/python -m semantic.stage_b --seed 7000 --count 50 --output results/semantic/stage_b
```

阶段 B 默认要求 CUDA；`--device cpu` 仅供接口诊断，不能替代指定的 GPU 实验。

本轮 B1–B3 与 C 的命令：

```bash
.venv/bin/python -m semantic.diagnose_b1
.venv/bin/python -m semantic.stage_b2 --seed 5100 --count 10 --output results/semantic/stage_b2_dev
.venv/bin/python -m semantic.stage_b2 --seed 7000 --count 50 --output results/semantic/stage_b3_v2_15b
.venv/bin/python -m semantic.stage_b2 --model models/Qwen3-4B-Instruct-2507 --label 4B --seed 7000 --count 50 --output results/semantic/stage_b3_v2_4b
MPLCONFIGDIR=/tmp/mpl-lsfusion .venv/bin/python -m semantic.summarize_b3
.venv/bin/python -m semantic.stage_c --seed 7000 --count 50 --output results/semantic/stage_c
```

B3 五个规模的实际路径与结果见 `results/semantic/stage_b3_v2/scale.csv`。B4 未触发。阶段 D 的数据仅供探索，不可用于协同净收益结论；E 待运行。阶段 C 的禁飞区 IoU 约 0.515，相关限制见 `REPORT.md`。

本项目按 `Codex跨机研究交接.md` 的边界，用 8×8 栅格、3 架无人机和部分观测任务，检验 Qwen2.5-1.5B-Instruct 与 Qwen2.5-7B-Instruct 的任务分配建议。链路模型是干扰影响的分段抽象，不是物理层仿真。能量单位是每次移动扣 1 的抽象预算，不代表实际无人机功耗。

## 环境

- Ubuntu 24.04；RTX 5090 Laptop GPU，24,463 MiB；驱动 580.178.04；CUDA Toolkit 12.8。
- 项目 `.venv` 是 Python 3.12 虚拟环境，使用 `--system-site-packages` 继承本机已有 Python 3.12 环境中的 PyTorch 2.14.0+cu130、Transformers 5.8.0、NumPy 2.5.3、Hugging Face Hub 1.32.0。此环境依赖 `/home/inet/miniconda3/envs/llama_factory`，移机后应新建隔离环境并安装 `requirements.txt`。
- 模型均为 Apache 2.0，fp16，无量化。1.5B 来自 `Qwen/Qwen2.5-1.5B-Instruct` 镜像下载至 `models/`；7B 使用本机只读路径 `/home/inet/projects/llm_tuning/Models/Qwen2.5-7B-Instruct`。模型文件不在项目交付的源文件中。
- 运行需要可用 CUDA。某些受限终端会使 `nvidia-smi` 失败；普通本机终端可检测到 GPU。

## 运行

```bash
.venv/bin/python verify.py
.venv/bin/python prototype.py model --model-path models/Qwen2.5-1.5B-Instruct --output results/small_100 --count 100 --seed 2000
.venv/bin/python prototype.py model --model-path /home/inet/projects/llm_tuning/Models/Qwen2.5-7B-Instruct --output results/large_100 --count 100 --seed 2000
.venv/bin/python prototype.py analyze --small results/small_100 --large results/large_100 --output results/diagnosis
.venv/bin/python prototype.py model --model-path models/Qwen2.5-1.5B-Instruct --output results/small_v2_100 --count 100 --seed 2000 --prompt-version v2
.venv/bin/python prototype.py model --model-path /home/inet/projects/llm_tuning/Models/Qwen2.5-7B-Instruct --output results/large_v2_100 --count 100 --seed 2000 --prompt-version v2
.venv/bin/python prototype.py analyze --small results/small_v2_100 --large results/large_v2_100 --output results/diagnosis_v2
.venv/bin/python closed_loop.py --small models/Qwen2.5-1.5B-Instruct --large /home/inet/projects/llm_tuning/Models/Qwen2.5-7B-Instruct --output results/closed --seeds 2 --steps 12
.venv/bin/python closed_loop.py --small models/Qwen2.5-1.5B-Instruct --large /home/inet/projects/llm_tuning/Models/Qwen2.5-7B-Instruct --output results/closed_extra --seed 3002 --seeds 3 --steps 12
.venv/bin/python combine_closed.py
.venv/bin/python probes.py --model /home/inet/projects/llm_tuning/Models/Qwen2.5-7B-Instruct --output results/probes --count 10
.venv/bin/python figures.py
```

烟雾测试分别使用 `--count 10 --seed 1000`。时效 2×2 探针在 `closed_loop.py` 上使用 `--modes large,ttl,state`，独立设置 `--delay-scale 1/3` 和 `--change-period 2/100`，各运行 1 个种子、10 步。原始结果与日志位于 `results/`。图表可由 `figures.py` 重建。

## 实验口径

`World.view()` 是模型唯一的状态入口，未发现目标和未观测障碍不在输入中。配对诊断在相同 100 个种子、相同输入接口下评估单次建议，之后共同执行 4 步短时域 rollout；目标完成数优先，覆盖率次之。规则基线采用目标优先级/截止时间与距离贪心，加栅格路径搜索。所有方法经过 `World.apply()` 的同一安全检查和回退。`analyze` 的“均好”等类别只表示是否达到规则策略的这组短时域指标；大量平局会使其不宜作为能力互补的证据。

闭环中，每个仿真步按 0.35 秒墙钟时间推进，本地模型继续决策，7B 在后台线程推理；上行传输延迟、丢包率和带宽按阶段变化。测得的模型推理时间通过后台任务完成时间进入响应到达时间。任务变化是确定性仿真规则。`large_calls` 包含已发起调用；少数在回合结束后才返回的调用未进入首轮 CSV 的 `inference_seconds`，所以分析成本应同时看调用次数。

信息探针计量实际 JSON 序列化 UTF-8 字节数乘 8；另外假设每状态有一个 256-bit 任务数据报告，和协同消息争用 2560-bit 时隙。超 2400-bit 的协同消息不发送，改用规则策略；`unbudgeted_*` 列只作诊断。修正探针向 7B 原建议注入非法目标，比较拒绝回退、统一规划、保留代理的局部替换、重新调用 7B；各方法仍经过共同安全检查。局部修正冲突是人工注入，结果不能推广至真实模型建议冲突。

## 文件

- `prototype.py`：环境、模型推理、烟雾与配对诊断。
- `closed_loop.py`：真实推理与异步闭环。
- `probes.py`：信息、修正探针。
- `verify.py`：关键不变量检查。
- `figures.py`：从 CSV 绘图。
- `实验报告.md`：实测结果、反证与限制。
