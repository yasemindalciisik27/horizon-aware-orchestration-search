<div align="center">

# Horizon-Aware Orchestration Search

**When to Trust Validation Evidence in Long-Term Forecasting**

**Yasemin DALCI ISIK** [![ORCID](https://img.shields.io/badge/ORCID-0009--0000--1747--8746-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0000-1747-8746)

Ostim Technical University, Ankara, Türkiye

[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![NumPy 2.4](https://img.shields.io/badge/NumPy-2.4-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas 3.1](https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![SciPy 1.17](https://img.shields.io/badge/SciPy-1.17-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![GPU](https://img.shields.io/badge/GPU-RTX%204060%208%20GB-76B900?logo=nvidia&logoColor=white)](#environment)
[![Data](https://img.shields.io/badge/data-ETTh1%20%7C%20ETTh2%20%7C%20ETTm1%20%7C%20Weather-lightgrey)](#data)
[![Protocol](https://img.shields.io/badge/test-every%20window%20scored-blueviolet)](#protocol-notes)
[![Seeds](https://img.shields.io/badge/seeds-3%20seed--matched%20replicates-6f42c1)](docs/RESULTS.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

</div>

---

## Overview

The most accurate model on long-term time series forecasting (LTSF) benchmarks changes with the forecast horizon, yet
common practice fixes one architecture per dataset. **Horizon-Aware Orchestration Search (HAOS)** combines a pool of
published forecasters separately for each forecast horizon `H` and each lead-time segment within it.

* **Combination rules.** HAOS chooses among greedy ensemble selection, top-`k` averaging and the uniform average by
  nested temporal validation. No decision uses the test set.
* **Significance guard.** A selective rule replaces the uniform average only if a Diebold–Mariano test that accounts
  for overlapping forecast windows supports it on held-out validation windows, so the guard becomes stricter as the
  horizon grows.
* **Exact and cheap.** Every rule is evaluated exactly through Gram matrices of the pool predictions, computed in a
  streaming pass over memory-mapped prediction files.
* **Pool.** Linear, NLinear, DLinear, RLinear, RMLP and iTransformer with several look-back windows (24 configurations)
  plus PatchTST/42 (and PatchTST/64 on ETTh1), each trained with seeds 0–2.

![HAOS vs PatchTST/42 on four benchmarks](docs/figures/hero.png)

## Results at a glance

Test MSE on the standardised scale, **every test window scored**, mean of seed-matched replicates 0–2 (PatchTST/42 on
ETTh1: seeds 0–4). Lower is better; **bold** marks the lower of PatchTST/42 and HAOS.

| Dataset | Method | H=96 | H=192 | H=336 | H=720 | Avg. |
|---|---|---:|---:|---:|---:|---:|
| **ETTh1** (development) | PatchTST/42 | 0.378 | 0.412 | 0.436 | 0.453 | 0.420 |
| | HAOS | **0.367** | **0.401** | **0.430** | **0.447** | **0.411** |
| **ETTm1** (confirmation) | PatchTST/42 | 0.291 | 0.333 | 0.370 | 0.416 | 0.352 |
| | HAOS | **0.272** | **0.319** | **0.354** | **0.409** | **0.339** |
| **ETTh2** (confirmation) | PatchTST/42 | 0.276 | 0.340 | **0.365** | **0.395** | **0.344** |
| | HAOS | **0.270** | **0.338** | 0.371 | 0.407 | 0.347 |
| **Weather** (confirmation) | PatchTST/42 | **0.146** | 0.191 | 0.242 | 0.318 | 0.224 |
| | HAOS | 0.163 | **0.187** | **0.239** | **0.309** | 0.224 |

* **ETTh1.** HAOS is better in all twelve seed-matched comparisons (four horizons × three seeds) in MSE and MAE. The
  effect is **consistent but moderate**: one of the twelve Diebold–Mariano tests is individually significant at 5%.
  The uniform average of the same pool is as good as HAOS on ETTh1 (0.410 vs. 0.411 on average, slightly better at
  H=96).
* **ETTm1.** −3.9% MSE on average, significant at the two shorter horizons.
* **ETTh2 and Weather.** On par on average. At H=96 on Weather the guard falls back to a uniform average of a
  heterogeneous pool, which is **significantly worse** than PatchTST/42.
* **Evaluation protocol matters.** Dropping the last incomplete test batch, as the official PatchTST evaluation does,
  changes the PatchTST/42 error on ETTh1 by up to 0.010 MSE.

All tables (MSE and MAE, significance tests, ablations, rank transfer, confirmation datasets):
[`docs/RESULTS.md`](docs/RESULTS.md).

### Why validation-based selection fails on ETTh1

The ranking of pool members on the validation period predicts their test ranking less and less as the horizon grows
(Spearman ρ from +0.46 at H=96 to −0.31 at H=720). Models without input normalisation look best on validation and
worst on test, so plain validation-best selection and unguarded ensemble selection fall behind PatchTST; the guard
returns the uniform average where this transfer weakens.

![Validation-to-test transfer on ETTh1](docs/figures/shift.png)

### Where along the horizon the gain comes from

![MSE per lead time relative to PatchTST/42](docs/figures/relative.png)

![MSE as a function of lead time](docs/figures/lead_time.png)

## Repository structure

```
src/            all experiment code: data loading, models, pool training, orchestration, reports
scripts/        data download with SHA-256 check; the exact run queues used for the experiments
results/        orchestration summaries (summary_H*.json) and lead-time curves (curves_H*.npz) per dataset
docs/           RESULTS.md (all result tables) and the README figures
data/           place the benchmark CSV files here (not redistributed), checksums in data/README.md
archive/        zipped run records: per-run training logs (runs*.jsonl) and console logs
```

`results/` holds ETTh1 at the top level and the confirmation datasets in `results/ETTh2/`, `results/ETTm1/` and
`results/Weather/`. Every folder has its own `README.md`.

| File | Content |
|---|---|
| `src/data.py` | Dataset loading, standard splits (ETT 12/4/4 months, Weather 70/10/20), aligned windows |
| `src/models.py` | Linear, NLinear, DLinear, RLinear, RMLP, iTransformer, PatchTST |
| `src/train.py` | Trains the pool (seeds 0–2) and stores validation/test predictions as `.npy` |
| `src/orchestrate.py` | Gram statistics (streaming), combination rules, guard, DM test, block bootstrap |
| `src/run_orchestration.py` | HAOS, baselines and ablations per horizon → `results/summary_H{H}.json` |
| `src/make_report.py` | LaTeX tables and PDF figures → `outputs/` |
| `src/make_results_md.py` | Markdown result tables → `docs/RESULTS.md` |
| `src/make_readme_figs.py` | Hero chart and PNG figures → `docs/figures/` |
| `src/verify_from_raw.py` | Independent recomputation of key numbers from the raw prediction files |

## Environment

| | |
|---|---|
| **Hardware** | single NVIDIA GeForce RTX 4060 (8 GB), AMD Ryzen 7 5700X, 32 GB RAM, Windows 11 |
| **Software** | Python 3.11.9, PyTorch 2.11.0+cu128, NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1, Matplotlib 3.11.2, PyMuPDF 2.2 |

```bash
python -m venv .venv
.venv/Scripts/activate                    # Linux/macOS: source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Data

All datasets are public and are **not** redistributed here.

| Dataset | Role | Split | Source |
|---|---|---|---|
| ETTh1 | development | 12/4/4 months | [zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset) (CC BY-ND 4.0) |
| ETTh2 | confirmation | 12/4/4 months | same |
| ETTm1 | confirmation | 12/4/4 months (15-min) | same |
| Weather | confirmation | 70/10/20 | Max Planck Institute for Biogeochemistry weather station, preprocessed `weather.csv` of the [Autoformer](https://github.com/thuml/Autoformer) benchmark collection |

```bash
python scripts/download_data.py     # downloads the ETT files and checks all four CSVs against their SHA-256
```

`weather.csv` must be placed in `data/` by hand (see [`data/README.md`](data/README.md)).

## Reproduction

**Tables and figures only (no GPU, no predictions needed).** The stored summaries in `results/` are enough:

```bash
cd src
python make_report.py          # LaTeX tables and PDF figures -> outputs/
python make_results_md.py      # docs/RESULTS.md
python make_readme_figs.py     # docs/figures/*.png
```

**Full pipeline.** The dataset is selected with the `DATASET` environment variable (`ETTh1`, `ETTh2`, `ETTm1`,
`Weather`).

```bash
cd src
# 1. pool: 24 light configurations + PatchTST/42 (and PatchTST/64 on ETTh1), seeds 0-2, H in {96,192,336,720}
DATASET=ETTh1 python train.py --stage pool
# ETTh1 only: PatchTST/42 seeds 3-4 for the five-seed baseline
DATASET=ETTh1 python train.py --stage baseline
# ETTm1 / Weather: the large PatchTST configuration was trained with bf16 autocast
DATASET=Weather AMP=1 python train.py --stage pool --models PatchTST

# 2. orchestration, baselines, ablations, significance tests
DATASET=ETTh1 python run_orchestration.py            # optional: --horizons 96 192

# 3. independent check against the raw predictions
python verify_from_raw.py
```

`train.py` skips runs whose predictions already exist, so interrupted runs can be resumed. `RUN_TAG` separates the run
logs of parallel processes (`results/<dataset>/runs<RUN_TAG>.jsonl`; ETTh1 writes directly to `results/`). The exact
order in which the experiments were run is recorded in `scripts/run_queue*.sh`.

**Resources.** The stored predictions take about 200 GB in total (Weather H=720 alone about 61 GB) and are not
included; `orchestrate.py` reads them memory-mapped in chunks. Orchestration takes 14–68 s per horizon on ETTh1 (CPU)
and up to about 30 min per horizon on Weather when the files are not in the OS cache.

## Protocol notes

* **Every test window is scored** (no `drop_last`); the PatchTST `drop_last` variant is reported separately.
* The first target step of the validation and test windows is fixed at the segment boundary for every look-back, so
  all pool members share identical test targets.
* **ETTh1 was the development dataset.** The significance guard was added after the unguarded search had been
  evaluated on the ETTh1 test set, so the ETTh1 result is not an independent test of the guarded method. The procedure
  was then frozen and applied unchanged to ETTh2, ETTm1 and Weather.

## Archived records (`archive/`)

`archive/run_logs.zip` keeps the original paths. Extract it **into the repository root** to restore the per-run
training logs (`results/**/runs*.jsonl`: model, look-back, seed, validation and test error, epochs, time, parameters)
and the console logs of training and orchestration (`logs/`).

```bash
unzip archive/run_logs.zip                                   # Windows: Expand-Archive archive\run_logs.zip -DestinationPath .
```

## Citation

The accompanying paper has not been published yet. Until then, please cite this repository:

```bibtex
@misc{dalciisik_haos,
  title  = {Horizon-Aware Orchestration Search: When to Trust Validation Evidence in Long-Term Forecasting},
  author = {Dalci Isik, Yasemin},
  year   = {2026},
  note   = {Code and results}
}
```

GitHub also offers a ready citation through **"Cite this repository"** (from `CITATION.cff`).

## Acknowledgments

The author thanks Ilker YONCACI (Ostim Technical University) for designing the study, supervising the work and
critically revising the manuscript.

## License

The code in this repository is released under the MIT License (see [`LICENSE`](LICENSE)). The model architectures are
reimplementations of the published methods (DLinear/NLinear, RLinear/RMLP, iTransformer, PatchTST). The datasets are
not included and are subject to the terms of their original sources.
