# 语义巡检实验环境记录

记录日期：2026-12-14（Asia/Shanghai）。

| 项目 | 核实结果 |
| --- | --- |
| 系统 | Ubuntu 24.04.4 LTS，内核 7.0.0-38-generic |
| Python | 项目 `.venv`，Python 3.12.3；通过 `--system-site-packages` 继承本机环境 |
| PyTorch / Transformers | 2.14.0+cu130 / 5.8.0 |
| GPU 硬件 | PCI 02:00.0 NVIDIA 设备 2c58；此前旧工程记录为 RTX 5090 Laptop 24,463 MiB |
| 驱动模块 | `/proc/driver/nvidia/version` 显示 580.178.04 |
| 当前 CUDA 可用性 | 默认文件沙箱内不可见：`torch.cuda.is_available() == False`、设备数 0，`/dev/nvidia*` 不存在。获批的沙箱外执行可见 RTX 5090，驱动正常，已用于阶段 B GPU 诊断。 |
| 1.5B 权重 | `models/Qwen2.5-1.5B-Instruct/`，本地完整文件约 3.1 GB |
| 7B 权重 | `/home/inet/projects/llm_tuning/Models/Qwen2.5-7B-Instruct/`，本地约 15 GB |

阶段 A 只用 CPU 仿真。阶段 B 的真实 1.5B GPU 调用记录在 `logs/raw.jsonl`。CPU fp16 的少量接口诊断只用于定位候选问题，不作为 RTX 5090 的时延和验收结果。未修改驱动或系统 CUDA。
