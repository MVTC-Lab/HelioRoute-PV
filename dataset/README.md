# Photovoltaic Power Output Dataset (PVOD)

Obtain the station files from [Science Data Bank](https://doi.org/10.11922/sciencedb.01094). Follow the [authors' terms and instructions](https://github.com/yaotc/PVODataset) and cite [Yao et al., Solar Energy (2021)](https://doi.org/10.1016/j.solener.2021.09.050). The raw observations are distributed by the data provider.

Put these eight original files under `dataset/PVOD/`. Keep the original date column, row order and UTC clock. Do not resample, interpolate or convert timestamps before loading.

```text
dataset/PVOD/
├── station00.csv
├── station01.csv
├── station02.csv
├── station04.csv
├── station06.csv
├── station07.csv
├── station08.csv
└── station09.csv
```

The [loader](../data/data_loader.py) uses `date`, `lmd_totalirrad`, `lmd_diffuseirrad`, `lmd_temperature`, `lmd_pressure`, `lmd_winddirection`, `lmd_windspeed` and `power`. It derives two wind components and ignores numerical weather prediction columns. Power is the seventh channel. The loader converts UTC to UTC+8 and uses only the bounded development records in [protocol.json](../configs/protocol.json).

Run from the repository root.

```bash
python run.py check --data dataset/PVOD --period A --horizon 16 --seed 371639
```

The check compares the window counts and sampling orders with [expected.json](../configs/expected.json). If it fails, check the unmodified source files, field names and clock first. An existing `data/PVOD` directory also works with `--data data/PVOD`. Keep station files and checkpoints outside Git.
