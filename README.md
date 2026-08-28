# IPC-SHM Project 2 多域特征融合异常识别

本项目实现一个防止数据泄漏的小时级七分类流水线：

`降采样全局 CWT → 轻量 2D-CNN 嵌入` + `原始全分辨率统计特征` → `XGBoost`。

识别类别为 `normal / missing / minor / outlier / square / trend / drift`。项目不包含异常数据修复。

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-08-24
- Verification Status: UNVERIFIED
- Version Label: implementation_v1

`UNVERIFIED` 表示代码已通过合成数据测试，但尚未使用完整官方数据复现实验结果。单次真实数据实验只能更新为 `ANALYZED`；独立重跑满足随机实验相对差异小于 5% 后才能标记为 `VERIFIED`。

## 安装

需要 Python 3.11 或 3.12。项目使用 `uv` 锁定环境：

```powershell
uv sync --extra dev
```

PyTorch 自动使用 CUDA；没有 CUDA 时使用 CPU。完整官方数据实验建议使用 NVIDIA GPU，CPU 主要用于数据检查和冒烟测试。

## 官方数据

将官方 Project 2 文件放到 `data/raw/`：

```text
data/raw/
├── label.mat
├── <signal-file-1>.mat
├── <signal-file-2>.mat
└── ...
```

加载器支持 MATLAB v7 和 v7.3/HDF5。信号数组可以是 `(时间点, 38)` 或 `(38, 时间点)`，时间维必须是 72,000 的整数倍。信号文件按自然文件名顺序拼接，标签支持 `744×38` 或 `38×744`，类别编号支持 `0..6` 或 `1..7`。

先检查数据：

```powershell
uv run shm-anomaly inspect-data --config configs/project2.yaml --data-dir data/raw --output outputs/data_audit.json
```

## 完整实验

```powershell
uv run shm-anomaly run-all --config configs/project2.yaml --data-dir data/raw --output-dir outputs/full-run
```

完整运行包含：

- 统计特征 + XGBoost；
- 原始序列 1D-CNN；
- CWT + 2D-CNN；
- CNN 嵌入 + XGBoost；
- CNN 嵌入 + 统计特征 + XGBoost；
- 无类别权重和逐图归一化消融；
- 5折连续日期块评估和4折跨传感器压力测试。

## 60/20/20 固定划分与三通道 CWT

不运行交叉验证的固定 holdout 实验使用按小时分组、类别比例平衡的
60%/20%/20% 划分，并比较单通道 CWT 与覆盖 4 Hz 的多采样率三通道
CWT：

```powershell
uv run shm-anomaly run-holdout `
  --config configs/holdout_three_channel.yaml `
  --data-dir "E:\abnormal recognition\Abnormal data" `
  --output-dir outputs/holdout-60-20-20-3ch
```

三通道分别覆盖 0.00028–0.1 Hz、0.1–1 Hz 和 1–4 Hz，输出张量为
`3×16×256`。训练集、验证集和测试集包含 446、149 和 149 个完整小时；
测试集只评估一次，不参与归一化、早停或模型选择。

主要结果位于：

```text
outputs/full-run/
├── data_audit.json
├── config_snapshot.json
├── EXPERIMENT_RESULT.md
├── run_summary.json
├── temporal/
│   ├── predictions.csv
│   ├── fold_assignments.csv
│   ├── metrics_summary.json
│   └── figures/
└── sensor_stress/
```

训练折、验证折和测试折按日期隔离。CWT 色阶、统计特征缩放、正常数据基线、类别权重和早停都只使用外层测试折之外的数据。传感器编号不会进入模型；跨传感器测试中的未知传感器使用同方向正常基线回退。

## 合成数据冒烟

```powershell
uv run shm-anomaly generate-synthetic --output-dir work/synthetic --days 14 --samples 512
uv run shm-anomaly run-all --config configs/smoke.yaml --data-dir work/synthetic --output-dir outputs/smoke
```

合成结果只能证明软件链路可运行，不能支持论文性能结论。

## 测试

```powershell
uv run pytest
```

测试覆盖 MATLAB v7/v7.3、标签映射、方向映射、CWT/统计特征、日期与传感器泄漏防护、传感器编号排除，以及 CPU 端到端训练。
