# HelioRoute-PV: Forecasting photovoltaic power with solar geometry and multiscale orthogonal decoding

[中文](README.md) · **English**

**Zhongyuan Lv · Liejun Wang · Feng Yan**  
Xinjiang University

## Research questions

Setting nighttime forecasts to zero can lower all-hour error without improving daylight forecasts. What changes when a baseline uses the same solar rule? If a forecast follows ramps but misses the overall level, which decoder readout sets the mean?

HelioRoute-PV builds on [Crossformer](https://github.com/Thinklab-SJTU/Crossformer). Eight plants share model parameters. Each forecast uses 24 hours of local measurements from a single plant and solar geometry computed from time and location. Separate fits predict 4, 12 and 24 hours ahead.

![Four-hour architecture](figures/architecture.png)

| Mechanism | Function |
|---|---|
| Solar-geometry-conditioned decoding (SGCD) | Initializes decoder queries using known future geometry |
| Anti-redundancy solar-phase-aligned cross-attention (AR-SPACA) | Penalizes phase mismatches for the power channel at decoder layer two |
| Multiscale orthogonal decoding (MSOD) | Assigns within-hour detail, hourly contrast, half-block contrast and four-hour means to four serial readouts |
| Solar-consistent feasibility projection head (SFPH) | Clips negative power, attenuates twilight output and sets night power to zero after reconstruction |

The final readout directly sets the four-hour mean before correction. A daylight mask or nonlinear output rule can change the mean. The diagram uses illustrative curves.

## Quick checks

From the repository root, reproduce all 96 entries of Table 3 from plant and seed aggregates with the Python standard library.

```bash
python scripts/verify_results.py
```

Use a separate Python 3.9 environment. The study used PyTorch 2.2.2 with CUDA 12.1. See the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/) for matching builds.

```bash
conda create -n helioroute python=3.9 -y
conda activate helioroute
python -m pip install -r requirements.txt
python scripts/check_model.py
python run.py --help
```

The model checks use synthetic inputs for all three horizons. They verify reconstruction, orthogonality, the solar rule, the issue cutoff and 96 epoch sampling orders. These commands perform no training.

## Data

Obtain PVOD from the [dataset authors](https://github.com/yaotc/PVODataset) or [Science Data Bank](https://doi.org/10.11922/sciencedb.01094). Follow the provider's conditions and cite [Yao et al., Solar Energy (2021)](https://doi.org/10.1016/j.solener.2021.09.050). Put the unmodified UTC files `station00.csv`, `station01.csv`, `station02.csv`, `station04.csv`, `station06.csv`, `station07.csv`, `station08.csv` and `station09.csv` in `data/PVOD/`.

- `pvod.py` converts timestamps to UTC+8 and constructs seven channels from measured total and diffuse irradiance, temperature, pressure, two wind components and power. Archived weather forecasts are ignored. Scaling statistics and phase strength use only fitting rows.
- History ends 15 minutes before issue. Targets begin 15 minutes after issue. Fitting candidates advance every 15 minutes. Selection and scoring use a two-hour issue grid. The loader handles missing observations and an isolated clock anomaly.
- In period A, fitting ends before 1 January 2019. Selection covers 1–21 January. The scoring partition spans 22 January through 25 February, with its first day reserved for history. Period B provides four-hour paired fits. See [configuration](configs/protocol.json) for boundaries. Both periods informed development and their calendars overlap. There is no independent test period.

```bash
python run.py check --data data/PVOD --period A --horizon 16 --seed 371639
```

This checks history boundaries, window counts per plant and sampling orders. If a check fails, verify source version, field names and time zone.

## Fitting and scoring

The following commands train one model, then evaluate its selected checkpoint. Use a new output directory for each invocation.

```bash
python run.py train --data data/PVOD --period A --model D1 --sfph all --horizon 16 --seed 371639 --output runs/A16_D1_371639
python run.py evaluate --data data/PVOD --period A --model D1 --sfph all --horizon 16 --seed 371639 --checkpoint runs/A16_D1_371639/selected.pth --output runs/A16_D1_371639_eval
```

| Argument | Study settings |
|---|---|
| `--horizon` | 16, 48 or 96 quarter-hour steps, fitted independently |
| `--seed` | 371639, 514229 or 829157 |
| `--model` | `D1` full model, `D0` free summation, `Crossformer` plain backbone. Four-hour controls also support `no_SGCD`, `no_AR_SPACA` and `Swap34` |
| `--sfph` | `all` during fitting, selection and inference, `post` at inference only, `off` disables the rule throughout |

For the primary comparison use `D1 --sfph all` and `Crossformer --sfph off`. Rescore the same plain checkpoint with `--sfph post` for the postprocessing control. For the matched decoding ablation train D0 and D1 separately with `--sfph post`. The four-hour removal of SFPH uses `D1 --sfph off`. Here `Swap34` uses the independent sampler. The historical exchange experiment used an earlier schedule. Always match the checkpoint to its model and fitting policy.

Each epoch samples 2,304 windows per plant, in batches of 32. Eight epochs give 4,608 updates. The earliest minimum daylight capacity-normalized selection MSE determines the saved weights. The run also produces `run.json`, `daily.csv` and `plant_scores.csv`.

## Development results in period A

Errors use fractions of installed capacity. Daylight requires solar elevation above 10°. Average over issue dates within each plant, then weight plants and seeds equally. See [Table 3](results/Table_3.csv) for all five models and the postprocessing control, and [Table 4](results/Table_4.csv) for the four-hour ablations.

| Horizon | Model | Daylight MSE | Daylight MAE | All-hour MSE | All-hour MAE |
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
| Mean | Crossformer | 0.021139 | 0.104029 | 0.007723 | 0.043506 |
| Mean | Crossformer + SFPH | 0.021138 | 0.104020 | 0.007634 | 0.038454 |
| Mean | HelioRoute-PV | 0.021040 | 0.103173 | 0.007601 | 0.038203 |

The full model reduced equally weighted all-hour MAE by 12.19% relative to plain Crossformer. Adding the solar rule to Crossformer alone reduced it by 11.61%. Relative to that adjusted baseline the reduction was 0.65% with a 95% date-block interval of [−1.06%, 2.23%]. Daylight errors increased at 12 hours.

With SFPH only at inference, D1 reduced daylight MAE relative to D0 by 2.42%, 0.55% and −0.19% at 4, 12 and 24 hours. Both longer intervals included zero. Table 4 retains the anomalous four-hour D0 fit with repeated zeros under training-time SFPH. See [plant and seed scores](results/by_plant_seed.csv) and [paired intervals](results/paired.csv).

## Scope

This distribution contains the consolidated model, plain backbone, selected controls and study aggregates. The other three external baselines are represented by results only. Raw observations, individual labels, checkpoints and third-party training programs are excluded. The model preserves the study's parameter names and sampling protocol. A CPU comparison using 12 archived checkpoints and synthetic inputs matched the original forward outputs. Random initialization may vary by runtime. Training was not repeated for this release.
