# archive/

| File | Contents | Restores |
|---|---|---|
| `run_logs.zip` | per-run training logs `runs*.jsonl` (model, look-back, seed, validation/test error, epochs, time, parameters) of all four datasets, and the console logs of training, orchestration and the run queue | `results/**/runs*.jsonl`, `logs/` |

The ZIP keeps the original paths. Extract it into the repository root:

```bash
unzip archive/run_logs.zip
```

On Windows PowerShell: `Expand-Archive archive\run_logs.zip -DestinationPath .`
