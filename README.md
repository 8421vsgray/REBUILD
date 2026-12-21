# REBUILD

Multi-view clustering under noisy correspondences. STRIDE learns representations from two views and refines their sample correspondences with projected Gromov–Wasserstein (GW) updates.

## Installation

Use Python 3.11 and a CUDA-enabled PyTorch installation for training. Run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -e ./solver/FASTNEWTON
python tools/validation_runtime.py
```

## Datasets

Place the files at the paths below or pass `--data_path` with the directory containing the selected file. View indices are zero-based and follow the order of the feature arrays in each file.

| Dataset | Expected file | YAML view order and input dimensions |
|---|---|---|
| Scene15 | `dataset/Scene_15.mat` | `[1, 0]`, 59-D then 20-D |
| Handwritten | `dataset/Handwritten.mat` or `dataset/HandWritten.mat` | `[0, 1]`, 240-D then 76-D |
| CCV20 | `dataset/CCV20.mat` or `dataset/CCV.mat` | `[1, 2]`, 20-D then 20-D |
| Food101 | `data/umpc_food101.mat` | `[0, 1]`, 768-D then 768-D |
| Reuters | `dataset/Reuters_dim10.mat` | `[0, 1]`, 10-D then 10-D |

## Training

```bash
# Validate the configuration without starting training
python main_train.py --config_file scene15.yaml --validate_config

# Train on Scene15 with the default five seeds
python main_train.py --config_file scene15.yaml

# Run a single seed at 50% mismatch
python main_train.py --config_file handwritten.yaml --m_ratio 0.5 --seed 1 --num_runs 1
```

Each file in [config/](config/) specifies view order, encoder dimensions, optimization parameters and GW refinement settings.

| Configuration | Batch size | GW steps | Step size | EMA momentum |
|---|---:|---:|---:|---:|
| [scene15.yaml](config/scene15.yaml) | 512 | 3 | 0.05 | 0.98 |
| [handwritten.yaml](config/handwritten.yaml) | 2000 | 3 | 0.01 | 0.98 |
| [ccv20.yaml](config/ccv20.yaml) | 512 | 5 | 0.02 | 0.8 |
| [food101.yaml](config/food101.yaml) | 1024 | 8 | 0.01 | 0.995 |
| [reuters.yaml](config/reuters.yaml) | 1024 | 4 | 0.005 | 0.995 |

Explicit command-line arguments take precedence over YAML values. [configuration.py](configuration.py) supplies shared defaults for standard normalization, 200 epochs, a mismatch ratio of 0.8 and seeds 1–5. The evaluation batch size, minimum base learning rate and EMA dropout inherit `batch_size`, `blr` and `drop_rate` unless set explicitly.

The learning rate warmup (`warmup_epochs`) and the initial phase of diagonal supervision (`diagonal_epochs`) each last 20 epochs by default and 30 epochs for Food101. Use `--gw_steps` and `--gw_step_size` to vary refinement without editing a dataset file. Earlier YAML files using `steps` and `step_size` remain supported.

## Correspondence refinement

For each direction, STRIDE initializes a batch coupling at `I / B` and takes projected gradient steps on the structural GW objective. [FASTNEWTON](solver/FASTNEWTON/) projects each update onto nonnegative matrices with row and column sums of `1 / B`. The resulting coupling is scaled by `B` for cross-view supervision.

All five configurations initialize the projection solver independently at each step. If either direction has off-diagonal mass at or below 0.001, or a projection fails without a usable coupling, training uses diagonal supervision for the rest of that epoch. See [the shared transport settings](pseudolabel/_config.py) for the defaults.

## Evaluation and reproducibility

The evaluation pipeline aligns target-encoder features, concatenates the two views and reports ACC, NMI, ARI, F-score and CAR. Each run has a separate output directory containing per-seed logs, configuration snapshots and an aggregate summary. Keep the code revision with the snapshots to reproduce shared solver defaults.

To inspect all resolved dataset and transport settings in Python, use `configuration.load_config_file("config/scene15.yaml")`. [Historical results](archive/results.md) identify settings that differ from the current configurations.

## Tests

```bash
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
(cd solver/FASTNEWTON && python -m unittest discover -s tests -v)
```

## Acknowledgements and third-party attribution

The training and data-loading code descends from [CorreGen](https://github.com/XLearning-SCU/2026-ICLR-CorreGen). The GW training design was reconstructed with reference to [STRIDE](https://github.com/8421vsgray/STRIDE). The Euclidean transport solver is [FASTNEWTON](https://github.com/8421vsgray/FASTNEWTON), with its source provenance recorded in the checked-in solver package.

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for attribution and licensing status. This repository does not include the datasets.
