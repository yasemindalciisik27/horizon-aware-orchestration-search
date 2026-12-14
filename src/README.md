# src/

All experiment code. Run the scripts from this folder; paths are resolved relative to the repository root.

| File | Role | Reads | Writes |
|---|---|---|---|
| `data.py` | Standard LTSF splits and aligned windows; `DATASET` environment variable selects the dataset | `data/*.csv` | — |
| `models.py` | Linear, NLinear, DLinear, RLinear, RMLP, iTransformer, PatchTST (all map `(B, L, C) → (B, H, C)`) | — | — |
| `train.py` | Trains the pool and stores validation/test predictions | `data/` | `results/[<dataset>/]preds/H*/`, `runs*.jsonl` |
| `orchestrate.py` | Streaming Gram statistics, combination rules, significance guard, Diebold–Mariano test, block bootstrap | predictions | — |
| `run_orchestration.py` | HAOS, baselines, ablations and tests per horizon | predictions | `summary_H*.json`, `curves_H*.npz` |
| `make_report.py` | LaTeX tables and PDF figures | `results/` | `outputs/tables/`, `outputs/figures/` |
| `make_results_md.py` | Markdown result tables | `results/` | `docs/RESULTS.md` |
| `make_readme_figs.py` | Hero chart and PNG versions of the figures (run after `make_report.py`) | `results/`, `outputs/figures/` | `docs/figures/` |
| `verify_from_raw.py` | Recomputes key numbers directly from the raw prediction files, without the orchestration code | predictions | console |

Environment variables: `DATASET` (`ETTh1`, `ETTh2`, `ETTm1`, `Weather`; default `ETTh1`), `RUN_TAG` (suffix of the
run log of a process), `AMP=1` (bf16 autocast, used only for the large PatchTST configuration on ETTm1 and Weather).
