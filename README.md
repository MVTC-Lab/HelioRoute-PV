# HelioRoute-PV: Forecasting photovoltaic power with solar geometry and multiscale orthogonal decoding

**English** · [中文](README-CN.md)

**Zhongyuan Lv, Liejun Wang, Feng Yan**  
Xinjiang University

[Model](models/helioroute.py) · [Data](dataset/README.md) · [Experiments](script/README.md) · [Benchmark](results/Table_3.csv) · [Ablations](results/Table_4.csv)

HelioRoute-PV uses 24 hours of observations at one photovoltaic plant to forecast the next **4, 12 or 24 hours**. Eight plants share model weights during fitting. Each forecast uses local measurements and solar positions calculated from timestamps and plant coordinates.

![HelioRoute-PV for a four-hour forecast](figures/architecture.png)

Solar geometry initializes the decoder queries (SGCD) together with positional embeddings. Encoder states supply the keys and values for retrieval. The second decoder layer applies a solar phase penalty to the power channel (AR-SPACA). Multiscale orthogonal decoding (MSOD) assigns the mean of each four-hour block to the final readout and within-block variation to the other three. This assignment holds before the solar output rule (SFPH) clips negative power, attenuates twilight output and sets nighttime power to zero.

## Repository guide

| Path | Contents |
|---|---|
| [data/](data/) · [dataset/](dataset/) | Window construction and local PVOD setup |
| [exp/](exp/) | Experiment checks, shared trainer, checkpoint selection and evaluation |
| [models/](models/) · [layers/](layers/) | [HelioRoute-PV](models/helioroute.py), [Crossformer backbone](models/backbone.py), [DLinear](models/DLinear.py), [PatchTST](models/PatchTST.py), [iTransformer](models/iTransformer.py) and their layers |
| [script/](script/) · [scripts/](scripts/) | Per-model Bash launchers, portable Python runner, checks and aggregation |
| [utils/](utils/) · [configs/](configs/) | Solar geometry, metrics, batch order, baseline settings and reference hashes |
| [results/](results/) · [figures/](figures/) | Published aggregate scores and the architecture figure |

## Quick start

With just Python, verify all 96 cells in Table 3 from the archived plant and seed scores and preview one experiment. These commands need no dataset, GPU or model weights.

```bash
git clone https://github.com/MVTC-Lab/HelioRoute-PV.git
cd HelioRoute-PV
python scripts/verify_results.py
python scripts/experiments.py main --model PatchTST --horizon 16 --seed 371639
```

For the model checks, use Python 3.9 and the [pinned dependencies](requirements.txt). The original environment used PyTorch 2.2.2 with CUDA 12.1. See the [installation options](https://pytorch.org/get-started/previous-versions/) for your platform.

```bash
conda create -n helioroute python=3.9 -y
conda activate helioroute
python -m pip install -r requirements.txt
python scripts/check_model.py
python scripts/check_baselines.py --strict-init
```

The first check uses synthetic inputs and verifies 96 sampling orders. The second checks baseline dependency hashes, shapes, parameter counts, power extraction and all 27 initial states. PyTorch versions can produce different initial states for the same seed. Omitting `--strict-init` reports any differences as a warning.

## Run the experiments

1. Obtain [PVOD](https://doi.org/10.11922/sciencedb.01094) from the provider and follow the [data guide](dataset/README.md). Place the original UTC station files in `dataset/PVOD/`. An existing `data/PVOD/` also works when passed with `--data`.
2. Check the data and preview an experiment. Use the [launchers](script/README.md) for Bash or the commands below on any platform.

```bash
python run.py check --data dataset/PVOD --period A --horizon 16 --seed 371639
python scripts/experiments.py baselines --model DLinear
python scripts/experiments.py baselines --model PatchTST
python scripts/experiments.py baselines --model iTransformer
python scripts/experiments.py main
```

3. For one fit and a separate evaluation of its saved weights, run the example below. Use fresh output folders and trusted local checkpoints.

```bash
python run.py train --data dataset/PVOD --period A --model PatchTST --sfph off --horizon 16 --seed 371639 --output runs/example
python run.py evaluate --data dataset/PVOD --period A --model PatchTST --sfph off --horizon 16 --seed 371639 --checkpoint runs/example/selected.pth --output runs/example_eval
```

4. For a complete Table 3 run, choose the following alternative. **This launches 45 fits** and nine evaluations at fixed weights. The three external baselines account for 27 of those fits. Running the individual suites first would duplicate work. The [batch runner](scripts/experiments.py) only executes with `--execute`.

```bash
python scripts/experiments.py main --data dataset/PVOD --output runs/main --execute
python scripts/aggregate.py --runs runs/main
```

Each fit writes `selected.pth`, `run.json`, `daily.csv` and `plant_scores.csv`. The [aggregator](scripts/aggregate.py) checks the run identities, checkpoint reuse and eight-plant coverage and writes `runs/main/Table_3_recomputed.csv`. The archived tables remain unchanged.

## Study protocol

- **Inputs.** Seven channels, 96 quarter-hour steps and no archived numerical weather predictions. For a 10:00 issue, observations end at 09:45 and the first target is 10:15. Training candidates advance by 15 minutes. Selection and scoring use a two-hour issue grid.
- **Fitting.** Independent seeds `371639`, `514229` and `829157` share the same sampling protocol. Each model sees the same ordered batches within each matched comparison. Each of eight epochs samples 2,304 windows per plant in batches of 32, giving 4,608 Adam updates. The earliest minimum daylight selection MSE determines the checkpoint. See the [protocol](configs/protocol.json) and [expected counts](configs/expected.json).
- **Baselines.** Each horizon uses its own fit. [Baseline settings](configs/baselines.json) preserve the original namespace. The [adapter](models/baselines.py) passes the configuration alone, so PatchTST uses its constructor defaults of 16 steps per patch and stride 8. The archived `patch_len=8` field is unused. All three baseline losses use only power, channel index 6.
- **Physical rule.** `all` applies SFPH during fitting, selection and scoring. `off` disables it. `post` uses it only at scoring. The main model uses `D1 --sfph all`. The corrected Crossformer row reuses its raw checkpoint with `--sfph post`. The `timing` suite pairs free summation (D0) and MSOD (D1) with the same inference-only rule.
- **Controls.** The `ablation` suite covers the four-hour controls. The individual `Swap34` option uses the independent sampling protocol here. The historical swap comparison used a different sampling schedule.

## Development results

Period A uses records before 1 January 2019 for fitting, 1–21 January for selection and 22 January–25 February for scoring, with the first day of the scoring partition providing history. Period B overlaps the fitting calendar of A. Both periods informed development. **Neither is an independent test.**

Errors use fractions of installed capacity. Daylight requires solar elevation above 10°. All hours include twilight and night. Average errors over issue dates within each plant, then equally over plants and seeds. The mean gives equal weight to each horizon. Each cell shows mean squared error (MSE) followed by mean absolute error (MAE).

**Daylight · MSE / MAE**

| Model | 4 h | 12 h | 24 h | Mean |
|---|---:|---:|---:|---:|
| DLinear | 0.019001 / 0.093647 | 0.027840 / 0.116744 | 0.030911 / 0.124634 | 0.025918 / 0.111675 |
| PatchTST | 0.017976 / 0.090534 | 0.028565 / 0.116571 | 0.031429 / 0.123908 | 0.025990 / 0.110338 |
| iTransformer | 0.016336 / 0.082773 | 0.027414 / 0.111628 | 0.032305 / 0.123637 | 0.025352 / 0.106013 |
| Crossformer | 0.014318 / 0.083091 | 0.022439 / 0.108197 | 0.026660 / 0.120798 | 0.021139 / 0.104029 |
| HelioRoute-PV | 0.014015 / 0.081920 | 0.023095 / 0.108752 | 0.026011 / 0.118845 | 0.021040 / 0.103173 |
| Crossformer + SFPH | 0.014318 / 0.083086 | 0.022438 / 0.108184 | 0.026659 / 0.120791 | 0.021138 / 0.104020 |

**All hours · MSE / MAE**

| Model | 4 h | 12 h | 24 h | Mean |
|---|---:|---:|---:|---:|
| DLinear | 0.007650 / 0.049423 | 0.011084 / 0.061803 | 0.012080 / 0.064558 | 0.010271 / 0.058595 |
| PatchTST | 0.006850 / 0.042429 | 0.010945 / 0.055494 | 0.011712 / 0.056091 | 0.009836 / 0.051338 |
| iTransformer | 0.006141 / 0.038352 | 0.010221 / 0.048963 | 0.011887 / 0.052818 | 0.009416 / 0.046711 |
| Crossformer | 0.005313 / 0.037631 | 0.008202 / 0.044361 | 0.009653 / 0.048525 | 0.007723 / 0.043506 |
| HelioRoute-PV | 0.005057 / 0.030399 | 0.008378 / 0.040497 | 0.009368 / 0.043713 | 0.007601 / 0.038203 |
| Crossformer + SFPH | 0.005161 / 0.030804 | 0.008147 / 0.040271 | 0.009595 / 0.044287 | 0.007634 / 0.038454 |

Relative to Crossformer, HelioRoute-PV reduced mean all-hour MAE by **12.19%**. Applying the solar rule to the same Crossformer weights reduced it by **11.61%**. The remaining relative reduction was **0.65%** (95% date-block interval −1.06% to 2.23%). Daylight errors fell at 4 and 24 hours and rose at 12 hours.

In the separate inference-only comparison, MSOD reduced daylight MAE relative to D0 by 2.42% at four hours (95% interval 0.19% to 4.26%) and 0.55% at 12 hours. MAE rose by 0.19% at 24 hours. Both longer-horizon intervals included zero. [Table 4](results/Table_4.csv) retains the anomalous four-hour free-sum fit. See [plant and seed scores](results/by_plant_seed.csv) and [paired intervals](results/paired.csv).

## Scope and citation

The [reference records](configs/baseline_reference.json) summarize 27 archived baseline fits. The packaged baselines loaded those checkpoints and reproduced the original implementations' CPU outputs on synthetic inputs. This check did not repeat training. The repository excludes raw PVOD files, individual targets and model weights. See [sources and licenses](THIRD_PARTY.md).

The [revision cited in the manuscript](https://github.com/MVTC-Lab/HelioRoute-PV/tree/4fde995df7d651c0f7d00b4755fef4d4b90be18e) predates the expanded baseline package. When reporting a reproduction, record the commit you actually used.

```bibtex
@misc{lv_helioroute_pv,
  author       = {Lv, Zhongyuan and Wang, Liejun and Yan, Feng},
  title        = {{HelioRoute-PV}: Forecasting photovoltaic power with solar geometry and multiscale orthogonal decoding},
  howpublished = {GitHub repository},
  url          = {https://github.com/MVTC-Lab/HelioRoute-PV}
}
```
