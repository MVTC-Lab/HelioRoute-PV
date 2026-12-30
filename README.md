# HelioRoute-PV：结合太阳几何与多尺度正交解码的光伏功率预测

**中文** · [English](README-EN.md)

论文 *HelioRoute-PV: Forecasting photovoltaic power with solar geometry and multiscale orthogonal decoding* 的研究代码与结果汇总。

**Zhongyuan Lv · Liejun Wang · Feng Yan**  
Xinjiang University

## 项目简介

光伏预测的全天误差可以通过夜间归零显著降低。当已有模型也采用相同的太阳输出规则时，网络还能提供多少额外收益？面对一条形状合理但功率水平偏移的预测曲线，能否确定哪个读出层直接控制了它的均值？

本项目基于 [Crossformer](https://github.com/Thinklab-SJTU/Crossformer)，在八座电站共享参数。每次预测只使用目标站过去 24 小时的七通道观测和由时间、位置计算的太阳几何。模型分别预测未来 4、12 和 24 小时的功率。

![HelioRoute-PV 四小时预测结构](figures/architecture.png)

| 机制 | 作用 |
|---|---|
| SGCD | 用未来已知的太阳几何初始化解码查询 |
| AR-SPACA | 在第二层解码器的功率通道对太阳相位不匹配的历史片段施加惩罚 |
| MSOD | 将四个串行读出层分别投影到小时内细节、相邻小时对比、半块对比和四小时块均值子空间 |
| SFPH | 对完整重构结果执行一次非负约束、晨昏衰减及夜间归零 |

第四层直接决定校正前的四小时块均值。日间掩码及非线性输出规则可能改变这一关系。图中曲线是示意数据。

## 快速核验

在仓库根目录执行。第一条只需要 Python 标准库，可以直接从逐站、逐种子结果复核论文表 3 的全部 96 项数值。

```bash
python scripts/verify_results.py
```

建议在独立的 Python 3.9 环境安装依赖。原训练使用 PyTorch 2.2.2 和 CUDA 12.1，可按 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/) 选择对应版本。

```bash
conda create -n helioroute python=3.9 -y
conda activate helioroute
python -m pip install -r requirements.txt
python scripts/check_model.py
python run.py --help
```

第二个核验脚本使用合成输入，检查三个时域的输出、投影重构、太阳约束、起报边界和 96 个训练轮次的采样顺序。以上命令不会训练模型。

## 数据准备

从 [PVOD 官方仓库](https://github.com/yaotc/PVODataset) 或 [Science Data Bank](https://doi.org/10.11922/sciencedb.01094) 获取数据，遵守提供方的使用条件并引用 [Yao 等的原始论文](https://doi.org/10.1016/j.solener.2021.09.050)。将原始 UTC 时间的 `station00.csv`、`station01.csv`、`station02.csv`、`station04.csv`、`station06.csv`、`station07.csv`、`station08.csv` 和 `station09.csv` 放在 `data/PVOD/`。不要提前插补或转换时间。

- `pvod.py` 将时钟转换为 UTC+8。输入包括总辐照、散射辐照、温度、气压、两个风速分量和功率。忽略 NWP 列。仅拟合期用于计算标准化统计量和相位强度。
- 最新观测为起报前 15 分钟，首个目标为起报后 15 分钟。训练候选窗口每 15 分钟移动一次，选轮及评分每两小时起报。局部缺测与已知时间异常的处理见数据加载代码。
- A 期在 2019 年 1 月 1 日前拟合，1 月 1–21 日选轮，1 月 22 日至 2 月 25 日为评分区间。首日提供历史。B 期仅用于独立采样的四小时对照，具体边界见 [实验配置](configs/protocol.json)。两个时期都参与了方法开发，且日期有重叠。没有独立测试集。

```bash
python run.py check --data data/PVOD --period A --horizon 16 --seed 371639
```

`check` 核对输入边界、分站窗口数和采样顺序。若不匹配，先检查原始 CSV 的版本、列名和时区。

## 训练与评价

以下命令实际启动一条训练，随后用其选中权重单独评分。每次运行使用新的输出目录。

```bash
python run.py train --data data/PVOD --period A --model D1 --sfph all --horizon 16 --seed 371639 --output runs/A16_D1_371639
python run.py evaluate --data data/PVOD --period A --model D1 --sfph all --horizon 16 --seed 371639 --checkpoint runs/A16_D1_371639/selected.pth --output runs/A16_D1_371639_eval
```

| 参数 | 论文设置 |
|---|---|
| `--horizon` | 16、48、96 步。每步 15 分钟，分别训练 |
| `--seed` | 371639、514229、829157 |
| `--model` | `D1` 完整模型，`D0` 自由求和，`Crossformer` 普通骨干。四小时另支持 `no_SGCD`、`no_AR_SPACA` 和等秩交换 `Swap34` |
| `--sfph` | `all` 拟合、选轮和推理均启用，`post` 仅推理启用，`off` 全程关闭 |

主结果使用 `D1 --sfph all` 和 `Crossformer --sfph off`。对同一普通骨干权重以 `--sfph post` 评分即可得到校正对照。比较解码方式时，分别用 `D0`、`D1` 和 `--sfph post` 拟合与评分。四小时移除 SFPH 对应 `D1 --sfph off`。`Swap34` 在此使用独立采样，历史交换对照采用另一组采样顺序。模型标识和 SFPH 策略须与所评估的权重匹配。

每轮每站抽取 2,304 个窗口，批量 32，8 轮共 4,608 次更新。以选轮期日间装机容量归一化 MSE 最低的最早轮次保存权重。训练目录另含 `run.json`、`daily.csv` 和 `plant_scores.csv`。

## A 期开发结果

下表为装机容量归一化误差，日间要求太阳高度大于 10°。先按站点内起报日汇总，再等权平均站点与种子。完整五模型结果和物理校正对照见 [表 3](results/Table_3.csv)，四小时消融见 [表 4](results/Table_4.csv)。

| 时域 | 模型 | 日间 MSE | 日间 MAE | 全天 MSE | 全天 MAE |
|---|---|---:|---:|---:|---:|
| 4 h | Crossformer | 0.014318 | 0.083091 | 0.005313 | 0.037631 |
| 4 h | Crossformer + SFPH | 0.014318 | 0.083086 | 0.005161 | 0.030804 |
| 4 h | HelioRoute-PV | 0.014015 | 0.081920 | 0.005057 | 0.030399 |
| 12 h | Crossformer | 0.022439 | 0.108197 | 0.008202 | 0.044361 |
| 12 h | Crossformer + SFPH | 0.022438 | 0.108184 | 0.008147 | 0.040271 |
| 12 h | HelioRoute-PV | 0.023095 | 0.108752 | 0.008378 | 0.040497 |
| 24 h | Crossformer | 0.026660 | 0.120798 | 0.009653 | 0.048525 |
| 24 h | Crossformer + SFPH | 0.026659 | 0.120791 | 0.009595 | 0.044287 |
| 24 h | HelioRoute-PV | 0.026011 | 0.118845 | 0.009368 | 0.043713 |
| 均值 | Crossformer | 0.021139 | 0.104029 | 0.007723 | 0.043506 |
| 均值 | Crossformer + SFPH | 0.021138 | 0.104020 | 0.007634 | 0.038454 |
| 均值 | HelioRoute-PV | 0.021040 | 0.103173 | 0.007601 | 0.038203 |

以三个时域等权平均的全天 MAE 衡量，完整模型比普通 Crossformer 降低 12.19%。只对普通模型执行 SFPH 可降低 11.61%。双方采用同一规则时，剩余相对降幅为 0.65%，95% 日期块区间为 [−1.06%, 2.23%]。12 小时的日间误差高于普通骨干。

只在推理时启用 SFPH 的配对消融中，D1 相对 D0 的日间 MAE 在 4、12 和 24 小时分别改善 2.42%、0.55% 和 −0.19%。后两个区间包含零。原四小时全程启用 SFPH 的 D0 有一次异常归零，表 4 保留该拟合。参见 [逐站与种子结果](results/by_plant_seed.csv) 及 [配对区间](results/paired.csv)。

## 发布范围

提供主模型、普通骨干、指定消融的整理版实现及汇总结果。其他三个外部基线仅提供结果。原始观测、逐点标签、权重与第三方训练程序均未打包。实现保留原训练的参数命名及采样协议。CPU 合成输入核对覆盖 12 份历史权重，输出与原实现一致。不同运行环境的随机初始化可能不同，本次未重新训练。
