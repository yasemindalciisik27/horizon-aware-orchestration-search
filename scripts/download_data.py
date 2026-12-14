"""Download the ETT benchmarks into data/ and check every CSV against the SHA-256 of the files used in the study.

weather.csv is not downloaded: it is distributed only through the Autoformer Google Drive folder (see data/README.md).
Usage (from the repository root): python scripts/download_data.py
"""
import hashlib, os, sys, urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data")
ETT_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{}"
SHA256 = {
    "ETTh1.csv": "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
    "ETTh2.csv": "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
    "ETTm1.csv": "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e",
    "weather.csv": "9b2b19b13e342d9c9b9c51620d42b4be232df7fba30e7f5c4968b7c79ab138ad",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    ok = True
    for name, ref in SHA256.items():
        path = os.path.join(DATA, name)
        if not os.path.exists(path) and name.startswith("ETT"):
            print(f"downloading {name}")
            urllib.request.urlretrieve(ETT_URL.format(name), path)
        if not os.path.exists(path):
            print(f"{name:12s} MISSING (place it in data/ by hand, see data/README.md)")
            ok = False
            continue
        match = sha256(path) == ref
        ok &= match
        print(f"{name:12s} {'OK' if match else 'SHA-256 MISMATCH'}")
    sys.exit(0 if ok else 1)
