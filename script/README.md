# Experiment launchers

Run the Bash entry points from the repository root. They use the active `python` interpreter unless `PYTHON` points to another executable. They print a plan by default. Adding `--execute` runs the selected jobs sequentially, so check the preview first. On Windows use the Python commands directly.

| Bash entry point | Equivalent portable command | Fits | Fixed-weight evaluations |
|---|---|---:|---:|
| `bash script/DLinear.sh` | `python scripts/experiments.py baselines --model DLinear` | 9 | 0 |
| `bash script/PatchTST.sh` | `python scripts/experiments.py baselines --model PatchTST` | 9 | 0 |
| `bash script/iTransformer.sh` | `python scripts/experiments.py baselines --model iTransformer` | 9 | 0 |
| `bash script/Crossformer.sh` | `python scripts/experiments.py main --model Crossformer` | 9 | 9 |
| `bash script/HelioRoute-PV.sh` | `python scripts/experiments.py main --model D1` | 9 | 0 |
| `bash script/benchmark.sh` | `python scripts/experiments.py main` | 45 | 9 |
| `bash script/ablations.sh` | `python scripts/experiments.py ablation` | 15 | 0 |
| `bash script/timing.sh` | `python scripts/experiments.py timing` | 18 | 18 |

Counts assume no filters. Suites overlap. Select `main` alone for Table 3. To run its five model groups separately and aggregate them together, use `python scripts/experiments.py main --model NAME` for each, keeping the same output root. The `baselines` suite uses a different default directory.

- `--horizon 16`, `--seed 371639` and `--model PatchTST` restrict the plan.
- `--data dataset/PVOD` selects the data directory. `--output runs/main` selects a root for per-job folders. Use a fresh folder for every job.
- `python scripts/experiments.py cf_train` previews the three four-hour Crossformer fits with the physical rule active in training.
- `python scripts/experiments.py period_b` previews six four-hour D0/D1 fits for the second development period.
- For a single checkpoint use `python run.py evaluate` with the matching architecture, period, horizon, seed and training policy. The `post` setting reuses a checkpoint trained with `off`.
- A complete `main` suite can be summarized with `python scripts/aggregate.py --runs runs/main`. This writes `Table_3_recomputed.csv` in that folder and refuses to overwrite a previous output.
