# data/

Place the benchmark CSV files here. They are public but are not redistributed in this repository.

| File | Source | SHA-256 of the file used in the study |
|---|---|---|
| `ETTh1.csv` | [zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset), `ETT-small/` (CC BY-ND 4.0) | `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066` |
| `ETTh2.csv` | same | `a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b` |
| `ETTm1.csv` | same | `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e` |
| `weather.csv` | preprocessed file of the [Autoformer](https://github.com/thuml/Autoformer) benchmark collection (dataset link in its README); raw data from the Max Planck Institute for Biogeochemistry weather station, <https://www.bgc-jena.mpg.de/wetter/> | `9b2b19b13e342d9c9b9c51620d42b4be232df7fba30e7f5c4968b7c79ab138ad` |

From the repository root:

```bash
python scripts/download_data.py
```

downloads the three ETT files and checks all four files against the hashes above. `weather.csv` has to be downloaded
by hand from the Autoformer dataset folder and copied here.
