# HelioRoute-PV：结合太阳几何与多尺度正交解码的光伏功率预测

**中文** · [English](README.md)

**Zhongyuan Lv, Liejun Wang, Feng Yan**  
Xinjiang University

[模型源码](models/helioroute.py) · [数据准备](dataset/README.md) · [实验脚本](script/README.md) · [五模型对比](results/Table_3.csv) · [消融结果](results/Table_4.csv)

HelioRoute-PV 用单个光伏电站过去 24 小时的观测，预测未来 **4、12 或 24 小时**的功率。八站联合训练，共享模型权重。预测时只用本站观测及根据经纬度和时间计算的太阳位置。

![HelioRoute-PV 四小时预测架构](figures/architecture.png)

太阳几何信息与位置嵌入共同初始化查询向量（SGCD），编码器提供检索所用的键和值。第二层解码器只对功率通道引入太阳相位惩罚（AR-SPACA）。多尺度正交解码（MSOD）将每个四小时块的均值交给最后一个读出层，其余三个读出层负责块内变化。这一分工在太阳输出规则（SFPH）执行前成立。SFPH 对负功率截断，在晨昏衰减输出，夜间归零。

## 目录说明

| 路径 | 内容 |
|---|---|
| [data/](data/) · [dataset/](dataset/) | PVOD 数据处理、窗口构建及本地数据放置说明 |
| [exp/](exp/) | 实验配置校验、训练、选轮、权重加载和评分 |
| [models/](models/) · [layers/](layers/) | [HelioRoute-PV](models/helioroute.py)、[Crossformer 骨干](models/backbone.py)、[DLinear](models/DLinear.py)、[PatchTST](models/PatchTST.py)、[iTransformer](models/iTransformer.py) 及依赖层 |
| [script/](script/) · [scripts/](scripts/) | 各模型 Bash 启动脚本、跨平台 Python 实验入口、核验与汇总 |
| [utils/](utils/) · [configs/](configs/) | 太阳几何、误差指标、采样、基线配置及历史校验值 |
| [results/](results/) · [figures/](figures/) | 论文汇总数据及模型图 |

## 快速核验

以下命令只需要 Python，无需下载数据、安装 PyTorch 或启动训练。第一个脚本用逐站、逐种子结果重算表 3 的 96 个数值，第二个脚本预览一条实验命令。

```bash
git clone https://github.com/MVTC-Lab/HelioRoute-PV.git
cd HelioRoute-PV
python scripts/verify_results.py
python scripts/experiments.py main --model PatchTST --horizon 16 --seed 371639
```

模型检查使用 Python 3.9 和[指定版本的依赖](requirements.txt)。原实验环境为 PyTorch 2.2.2 和 CUDA 12.1，按需查阅 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)。

```bash
conda create -n helioroute python=3.9 -y
conda activate helioroute
python -m pip install -r requirements.txt
python scripts/check_model.py
python scripts/check_baselines.py --strict-init
```

主模型检查使用模拟输入，并核验 96 组训练轮次的采样顺序。基线检查核对源码哈希、输出维度、参数量、功率通道与 27 组初始化结果。不同 PyTorch 版本可能在相同种子下得到不同初值。去掉 `--strict-init` 后，初始化差异会以警告显示。

## 准备数据与运行实验

1. 从[科学数据银行](https://doi.org/10.11922/sciencedb.01094)获取 PVOD，依照[数据说明](dataset/README.md)将八站原始 UTC 文件放入 `dataset/PVOD/`。已经放在旧路径的文件可直接使用 `--data data/PVOD`。
2. 核验窗口与采样，再预览任务。Windows 可直接使用下方 Python 命令。Linux 和 macOS 也可使用[各模型的 Bash 脚本](script/README.md)。

```bash
python run.py check --data dataset/PVOD --period A --horizon 16 --seed 371639
python scripts/experiments.py baselines --model DLinear
python scripts/experiments.py baselines --model PatchTST
python scripts/experiments.py baselines --model iTransformer
python scripts/experiments.py main
```

3. 只想运行一次训练并单独复评时，可参考以下 PatchTST 四小时示例。每个输出目录都应为新目录，仅加载可信权重。

```bash
python run.py train --data dataset/PVOD --period A --model PatchTST --sfph off --horizon 16 --seed 371639 --output runs/example
python run.py evaluate --data dataset/PVOD --period A --model PatchTST --sfph off --horizon 16 --seed 371639 --checkpoint runs/example/selected.pth --output runs/example_eval
```

4. 如需重建完整表 3，直接选用以下方案。`--execute` 会实际启动 **45 条训练及 9 次固定权重评分**，其中已包含三个外部基线的 27 条训练。各套脚本有重合，无需逐套执行。[批量入口](scripts/experiments.py)默认仅预览。

```bash
python scripts/experiments.py main --data dataset/PVOD --output runs/main --execute
python scripts/aggregate.py --runs runs/main
```

训练生成 `selected.pth`、`run.json`、`daily.csv` 和 `plant_scores.csv`。[汇总程序](scripts/aggregate.py)核验实验身份、权重复用与八站覆盖，结果写入 `runs/main/Table_3_recomputed.csv`，论文原始汇总表保持不变。

## 实验协议

- **输入**采用 96 个 15 分钟时间步、七通道，不用历史存档的数值天气预报。以 10:00 起报为例，观测截止 09:45，首个目标为 10:15。训练候选窗口步长为 15 分钟，选轮与评分的起报间隔均为两小时。
- **训练**使用 `371639`、`514229`、`829157` 三个独立采样种子。同一配对实验内模型共享批次顺序。每轮每站抽取 2,304 个窗口，批量 32，八轮共 4,608 次 Adam 更新。选取日间装机容量归一化 MSE 最低的最早轮次。详见[协议](configs/protocol.json)及[预期窗口数](configs/expected.json)。
- **三个基线**按时域分别训练。[原始配置](configs/baselines.json)保留了 `patch_len=8` 字段，但[训练入口](models/baselines.py)只传入配置对象，PatchTST 实际使用构造函数默认的块长 16、步长 8。三个基线均取功率通道（索引 6）计算损失。
- **物理规则**支持 `all`、`off`、`post`，分别对应全程启用、全程关闭、仅推理阶段启用。主模型使用 `D1 --sfph all`。校正组使用普通 Crossformer 原权重和 `--sfph post`。`timing` 对照在相同的推理规则下比较自由求和（D0）与正交分工（D1）。
- **消融**可通过 `ablation` 查看四小时的四项机制对照。单次入口还支持 `Swap34`，采用当前独立采样协议，历史交换实验的采样顺序不同。

## A 期开发结果

A 期采用 2019 年 1 月 1 日之前的记录训练，1 月 1 日至 21 日选轮，1 月 22 日至 2 月 25 日划作评分期，首日提供历史输入。B 期与 A 期训练日历有重叠。**两期都参与了方法开发，均无独立测试集。**

误差按装机容量归一化，日间要求太阳高度角大于 10°，全天包含晨昏和夜间。先在站内按起报日汇总，再对电站和种子等权平均，最后一列为三个时域的等权均值。每格依次列出均方误差（MSE）和平均绝对误差（MAE）。

**日间 · MSE / MAE**

| 模型 | 4 h | 12 h | 24 h | 平均 |
|---|---:|---:|---:|---:|
| DLinear | 0.019001 / 0.093647 | 0.027840 / 0.116744 | 0.030911 / 0.124634 | 0.025918 / 0.111675 |
| PatchTST | 0.017976 / 0.090534 | 0.028565 / 0.116571 | 0.031429 / 0.123908 | 0.025990 / 0.110338 |
| iTransformer | 0.016336 / 0.082773 | 0.027414 / 0.111628 | 0.032305 / 0.123637 | 0.025352 / 0.106013 |
| Crossformer | 0.014318 / 0.083091 | 0.022439 / 0.108197 | 0.026660 / 0.120798 | 0.021139 / 0.104029 |
| HelioRoute-PV | 0.014015 / 0.081920 | 0.023095 / 0.108752 | 0.026011 / 0.118845 | 0.021040 / 0.103173 |
| Crossformer + SFPH | 0.014318 / 0.083086 | 0.022438 / 0.108184 | 0.026659 / 0.120791 | 0.021138 / 0.104020 |

**全天 · MSE / MAE**

| 模型 | 4 h | 12 h | 24 h | 平均 |
|---|---:|---:|---:|---:|
| DLinear | 0.007650 / 0.049423 | 0.011084 / 0.061803 | 0.012080 / 0.064558 | 0.010271 / 0.058595 |
| PatchTST | 0.006850 / 0.042429 | 0.010945 / 0.055494 | 0.011712 / 0.056091 | 0.009836 / 0.051338 |
| iTransformer | 0.006141 / 0.038352 | 0.010221 / 0.048963 | 0.011887 / 0.052818 | 0.009416 / 0.046711 |
| Crossformer | 0.005313 / 0.037631 | 0.008202 / 0.044361 | 0.009653 / 0.048525 | 0.007723 / 0.043506 |
| HelioRoute-PV | 0.005057 / 0.030399 | 0.008378 / 0.040497 | 0.009368 / 0.043713 | 0.007601 / 0.038203 |
| Crossformer + SFPH | 0.005161 / 0.030804 | 0.008147 / 0.040271 | 0.009595 / 0.044287 | 0.007634 / 0.038454 |

完整模型相对 Crossformer 的三时域平均全天 MAE 降低 **12.19%**。仅给同一 Crossformer 加太阳输出规则可降低 **11.61%**。相对校正后的基线，完整模型降低 **0.65%**，95% 日期块区间为 −1.06% 至 2.23%。日间两个指标在 4 小时和 24 小时下降，在 12 小时上升。

仅在推理阶段启用 SFPH 的对照中，MSOD 相对 D0 的日间 MAE 在 4 小时下降 2.42%（95% 区间为 0.19% 至 4.26%），12 小时下降 0.55%，24 小时上升 0.19%。后两个区间均包含零。[表 4](results/Table_4.csv)保留原四小时自由求和的异常归零结果，另见[逐站与种子结果](results/by_plant_seed.csv)和[配对区间](results/paired.csv)。

## 发布范围与引用

[历史记录](configs/baseline_reference.json)汇总了 27 份外部基线的训练信息。整理后的三个基线均通过历史权重加载检查，并在 CPU 模拟输入上与原实现逐值一致。本次代码整理没有重复训练。仓库不包含原始 PVOD 文件、逐点标签或模型权重，详见[第三方来源及许可](THIRD_PARTY.md)。

[论文引用的代码版本](https://github.com/MVTC-Lab/HelioRoute-PV/tree/4fde995df7d651c0f7d00b4755fef4d4b90be18e)早于本次基线扩充。复现实验时请同时记录实际使用的提交号。

```bibtex
@misc{lv_helioroute_pv,
  author       = {Lv, Zhongyuan and Wang, Liejun and Yan, Feng},
  title        = {{HelioRoute-PV}: Forecasting photovoltaic power with solar geometry and multiscale orthogonal decoding},
  howpublished = {GitHub repository},
  url          = {https://github.com/MVTC-Lab/HelioRoute-PV}
}
```
