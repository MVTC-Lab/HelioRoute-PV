# HelioRoute-PV: Forecasting photovoltaic power with solar geometry and multiscale orthogonal decoding

**English** · [中文](README-CN.md)

**Zhongyuan Lv, Liejun Wang, Feng Yan**  
Xinjiang University

HelioRoute-PV predicts the next **4, 12 or 24 hours** of photovoltaic power from the preceding 24 hours of observations at one plant. Eight plants share model weights during training. At forecast time, the model uses local measurements and solar positions calculated from the plant's location and timestamps.

This repository implements the model and two comparisons from the study.

- **How much does the solar output rule contribute?** Apply it to a saved Crossformer forecast and compare the raw and corrected errors at the same weights.
- **Which decoder readout sets the forecast level?** Compare free summation with multiscale orthogonal decoding (MSOD). Before the solar rule acts, only the final readout directly sets the mean of each four-hour block.

![HelioRoute-PV architecture for a four-hour forecast](figures/architecture.png)

The [model](models/helioroute.py) initializes queries from solar geometry (SGCD) and uses a phase penalty when the second decoder layer retrieves power history (AR-SPACA). MSOD assigns within-hour detail, hourly contrast, half-block contrast and the block mean to successive readouts. The solar output rule (SFPH) acts once on the reconstructed forecast. It clips negative power, attenuates twilight output and sets nighttime power to zero.

## Quick start

Clone the repository and check the published results with Python's standard library. This step requires no GPU, PVOD files or trained weights.

```bash
git clone https://github.com/MVTC-Lab/HelioRoute-PV.git
cd HelioRoute-PV
python scripts/verify_results.py
```

The script rebuilds all 96 entries of [Table 3](results/Table_3.csv) from the [plant and seed scores](results/by_plant_seed.csv). It checks the unrounded values to an absolute tolerance of 1e-12 and prints three all-hour mean absolute error (MAE) reductions.

## Requirements

Use Python 3.9 with [the pinned dependencies](requirements.txt). The study used PyTorch 2.2.2 with CUDA 12.1. See the [PyTorch build guide](https://pytorch.org/get-started/previous-versions/) for platform-specific installation commands.

```bash
conda create -n helioroute python=3.9 -y
conda activate helioroute
python -m pip install -r requirements.txt
python scripts/check_model.py
python run.py --help
```

The model check uses synthetic inputs. It verifies all three output shapes, orthogonal reconstruction, the solar rule, the observation cutoff and 96 epoch sampling orders.

## Data preparation

Obtain the **Photovoltaic Power Output Dataset (PVOD)** from [Science Data Bank](https://doi.org/10.11922/sciencedb.01094). Read the [dataset authors' instructions](https://github.com/yaotc/PVODataset), use the data for scientific research and cite [Yao et al. (2021)](https://doi.org/10.1016/j.solener.2021.09.050).

Place the original UTC files under the repository root as shown below. Leave their timestamps unchanged.

```text
data/PVOD/
├── station00.csv
├── station01.csv
├── station02.csv
├── station04.csv
├── station06.csv
├── station07.csv
├── station08.csv
└── station09.csv
```

The [loader](pvod.py) converts UTC to local time (UTC+8). Its seven channels are total and diffuse irradiance, temperature, pressure, two wind components and measured power. It excludes archived numerical weather predictions. Plant scaling and phase penalties use fitting data only.

For a 10:00 forecast, the last observed value is from 09:45 and the first target is at 10:15. Candidate training windows advance every 15 minutes. Selection and evaluation use a two-hour issue grid. Check the data before fitting.

```bash
python run.py check --data data/PVOD --period A --horizon 16 --seed 371639
```

If window counts or sampling orders differ, check the source files, column names and time zone against the [protocol](configs/protocol.json) and [expected counts](configs/expected.json).

## Training

Train the four-hour model in period A with the first study seed. Run all commands from the repository root and use a fresh output directory for each run.

```bash
python run.py train --data data/PVOD --period A --model D1 --sfph all --horizon 16 --seed 371639 --output runs/A16_D1_371639
```

Each epoch samples 2,304 windows per plant. Eight epochs with batches of 32 give 4,608 updates. The earliest epoch with the lowest daylight mean squared error (MSE) on the selection dates supplies the checkpoint.

| Argument | Values used in the study |
|---|---|
| `--horizon` | `16`, `48` or `96` quarter-hour steps. Each horizon has its own fit. |
| `--seed` | `371639`, `514229` or `829157` |
| `--period` | `A` for the three-horizon study. `B` supports the four-hour D0 and D1 comparison with `--sfph all`. |
| `--model` | `D1` for HelioRoute-PV, `D0` for free summation or `Crossformer` for the plain backbone |
| `--sfph` | `all` applies the rule during training, selection and scoring. `post` applies it only at scoring. `off` disables it. |

The four-hour controls `no_SGCD`, `no_AR_SPACA` and `Swap34` use `--sfph all`. The released swap option uses independent sampling. The historical exchange experiment used an earlier sampling schedule.

## Evaluation

Training writes `selected.pth` and scores the selected checkpoint. To evaluate a trusted local checkpoint again, use the matching model, period, horizon and fitting policy.

```bash
python run.py evaluate --data data/PVOD --period A --model D1 --sfph all --horizon 16 --seed 371639 --checkpoint runs/A16_D1_371639/selected.pth --output runs/A16_D1_371639_eval
```

Check `run.json` for aggregate scores, `daily.csv` for daily error totals and `plant_scores.csv` for plant averages.

| Comparison | How to run it |
|---|---|
| Main benchmark | Fit `--model D1 --sfph all` and `--model Crossformer --sfph off` separately. |
| Output rule at fixed weights | Evaluate the same plain Crossformer checkpoint with `--sfph off` and `--sfph post`. |
| Decoder assignment | Fit `D0` and `D1` separately with `--sfph post`, using the same seed and horizon. |
| Four-hour removal of SFPH | Fit `--model D1 --sfph off` and compare with the main four-hour model. |

## Results

The table reports **all-hour MAE in period A** as a fraction of installed capacity. We average issue dates within each plant, then give plants and seeds equal weight. The last row gives equal weight to each horizon. Daylight scores in the linked files include only targets with solar elevation above 10°.

| Horizon | Crossformer | Crossformer + SFPH | HelioRoute-PV |
|---|---:|---:|---:|
| 4 h | 0.037631 | 0.030804 | 0.030399 |
| 12 h | 0.044361 | 0.040271 | 0.040497 |
| 24 h | 0.048525 | 0.044287 | 0.043713 |
| **Mean all-hour MAE** | **0.043506** | **0.038454** | **0.038203** |

HelioRoute-PV reduced mean all-hour MAE by **12.19%** relative to plain Crossformer. Applying SFPH to the same Crossformer predictions reduced it by **11.61%**. The remaining reduction relative to the corrected baseline was **0.65%** (95% date-block interval −1.06% to 2.23%). Daylight MSE and MAE fell at 4 and 24 hours and rose at 12 hours.

In a separate comparison, both decoders used SFPH only at inference. MSOD reduced daylight MAE relative to free summation by 2.42% at four hours (95% interval 0.19% to 4.26%) and 0.55% at 12 hours. MAE increased by 0.19% at 24 hours. Both longer-horizon intervals included zero.

- [Full benchmark](results/Table_3.csv) includes all five models and the fixed-weight output control.
- [Four-hour ablations](results/Table_4.csv) retain the anomalous free-sum fit with repeated zero forecasts.
- [Paired comparisons](results/paired.csv) report changes, date-block intervals and counts of improved plants and seeds.

## Reproducibility

Period A uses records before 1 January 2019 for fitting and 1–21 January for model selection. The scoring partition runs from 22 January through 25 February. The first day supplies history. Period B overlaps the period A fitting calendar. Both periods informed model development. Neither is an independent test set.

This release contains a consolidated implementation, the plain [Crossformer](https://github.com/Thinklab-SJTU/Crossformer) backbone, selected controls and aggregate scores. DLinear, PatchTST and iTransformer are included as results only. Obtain raw data from the provider. The repository excludes individual targets, trained checkpoints and third-party training programs.

On synthetic inputs, the implementation matched the original forward outputs for 12 archived checkpoints on CPU. Initialization can vary across runtime versions. The release checks did not repeat training.

## Citation

This entry identifies the [code revision cited in the manuscript](https://github.com/MVTC-Lab/HelioRoute-PV/tree/4fde995df7d651c0f7d00b4755fef4d4b90be18e).

```bibtex
@misc{lv_helioroute_pv,
  author       = {Lv, Zhongyuan and Wang, Liejun and Yan, Feng},
  title        = {{HelioRoute-PV}: Forecasting photovoltaic power with solar geometry and multiscale orthogonal decoding},
  howpublished = {GitHub repository},
  url          = {https://github.com/MVTC-Lab/HelioRoute-PV},
  note         = {Code revision 4fde995}
}
```
