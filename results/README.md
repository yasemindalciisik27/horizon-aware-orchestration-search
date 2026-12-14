# results/

ETTh1 (development dataset) is stored at the top level; the confirmation datasets are in `ETTh2/`, `ETTm1/` and
`Weather/`. Each folder holds one file of each type per horizon `H ∈ {96, 192, 336, 720}`.

| File | Content |
|---|---|
| `summary_H{H}.json` | Output of `src/run_orchestration.py`. Keys: `members` (pool), `methods` (test MSE/MAE per method and seed replicate), `dm` (Diebold–Mariano statistics, p-values and bootstrap intervals), `weights` (HAOS weights per member and lead-time segment), `grid`, `best_single_choice`, `singles` (test error of every configuration), `rank_corr` (Spearman rank transfer between periods), `member_mse` (validation and test MSE of every member), `reported` (values from the PatchTST paper), `secs` (run time) |
| `curves_H{H}.npz` | Test MSE per lead time for HAOS, PatchTST and selected pool members (used for the lead-time figures) |

The prediction files (`preds/`, about 200 GB) are not included. The per-run training logs (`runs*.jsonl`) are in
`archive/run_logs.zip`.
