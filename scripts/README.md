# scripts/

| File | Role |
|---|---|
| `download_data.py` | Downloads the ETT files into `data/` and checks all CSVs against the SHA-256 of the files used in the study |
| `run_queue.sh` | Main queue: ETTh1 orchestration, then training and orchestration of ETTh2, ETTm1 and Weather |
| `run_queue2.sh` … `run_queue5.sh` | Restarts of the same queue (Weather run sequentially for GPU memory, ETTm1 orchestration in parallel on the CPU, resume after a reboot) |

The queue scripts are the historical record of how the experiments were run. They expect the virtual environment in
`.venv/` at the repository root and write console logs to `logs/` (the original logs are in `archive/run_logs.zip`).
Run them from Git Bash or another POSIX shell: `bash scripts/run_queue.sh`.
