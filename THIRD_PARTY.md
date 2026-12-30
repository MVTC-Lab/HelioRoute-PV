# Implementation sources and credits

## DLinear, PatchTST and iTransformer

The versions used in our experiments come from the [THUML Time-Series-Library](https://github.com/thuml/Time-Series-Library). The [MIT license and copyright notice](licenses/Time-Series-Library-MIT.txt) apply to the corresponding source files.

- [DLinear](models/DLinear.py) uses shared linear maps and a 25-step moving average. See [Zeng et al.](https://arxiv.org/abs/2205.13504).
- [PatchTST](models/PatchTST.py) uses a 16-step patch and stride 8. See [Nie et al.](https://arxiv.org/abs/2211.14730).
- [iTransformer](models/iTransformer.py) uses inverted embeddings. See [Liu et al.](https://arxiv.org/abs/2310.06625).

The three model definitions, [embedding and encoder layers](layers/) and [masking code](utils/masking.py) follow the archived experiment sources. In `layers/SelfAttention_Family.py` we retained only the attention classes and imports needed here. The package initializer includes a descriptive string. [Source hashes](configs/baseline_reference.json) identify the archived copies and packaged dependencies separately. The study archive supplies file hashes rather than a verified upstream commit.

The [adapter](models/baselines.py) passes the model configuration as the sole constructor argument, changes `pred_len` to the selected horizon and takes output channel 6. The archived namespace contains an unused `patch_len=8` field. PatchTST reads its constructor arguments for patching, so the effective settings are `patch_len=16` and `stride=8`. No future measured values or future weather forecasts enter the baseline networks.

## Crossformer

Our [backbone](models/backbone.py) implements the dimension-segment-wise embedding and two-stage attention of [Zhang and Yan, Crossformer](https://github.com/Thinklab-SJTU/Crossformer). The implementation follows the study's module names, construction order and seven-channel input pipeline. The [upstream Apache 2.0 license](licenses/Crossformer-Apache-2.0.txt) is included. The [HelioRoute-PV readout and solar operations](models/helioroute.py) and shared experimental protocol are specific to this study.

## Data and layout

PVOD remains available from its [data provider](https://doi.org/10.11922/sciencedb.01094). See the [data guide](dataset/README.md). The directory organization follows the laboratory's [DWT-Former](https://github.com/MVTC-Lab/DWT-Former) convention. The licenses above cover the respective third-party materials.
