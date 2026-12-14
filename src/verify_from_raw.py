"""Independent check of the paper's numbers from the raw prediction files.

Recomputes, without the orchestration code, the test MSE of PatchTST/42, of the uniform pool average and of HAOS
(rebuilt from the stored per-segment weights), the drop_last effect, and one Diebold-Mariano test, and compares
them with the values printed in the paper tables.
"""
import json, os, sys
import numpy as np
from scipy import stats

ROOT = os.path.join(os.path.dirname(__file__), "..")
# values as printed in the paper tables (ETTh1: tab:main, tab:droplast, tab:significance; ETTh2: tab:generalization)
PAPER = {
    ("ETTh1", 96): dict(pt=0.378, haos=0.367, uni=0.364, drop=0.374), ("ETTh1", 192): dict(pt=0.412, haos=0.401, uni=0.401, drop=0.412),
    ("ETTh1", 336): dict(pt=0.436, haos=0.430, uni=0.430, drop=0.426), ("ETTh1", 720): dict(pt=0.453, haos=0.447, uni=0.447, drop=0.446),
    ("ETTh2", 96): dict(pt=0.276, haos=0.270, uni=0.270), ("ETTh2", 720): dict(pt=0.395, haos=0.407, uni=0.407),
}
DM_PAPER = (("ETTh1", 96, 0), 0.035)  # smallest single-seed (two-sided) p at H=96 in tab:significance


def pred_dir(ds, H):
    return os.path.join(ROOT, "results", "preds" if ds == "ETTh1" else os.path.join(ds, "preds"), f"H{H}")


def load(ds, H, name):
    return np.load(os.path.join(pred_dir(ds, H), f"{name}_test.npy"), mmap_mode="r")


def haos_forecast(ds, H, r, summary):
    w = summary["weights"][f"r{r}"]
    K = len(next(iter(w.values())))
    bounds = np.linspace(0, H, K + 1).astype(int)
    out = None
    for name, ws in w.items():
        p = np.asarray(load(ds, H, name), dtype=np.float64)
        if out is None:
            out = np.zeros_like(p)
        for k in range(K):
            if ws[k]:
                out[:, bounds[k]:bounds[k + 1]] += ws[k] * p[:, bounds[k]:bounds[k + 1]]
    return out


def dm_test(e1, e2, H):
    """One-sided DM (H1: model 1 more accurate), Newey-West with H-1 lags, HLN correction."""
    d = e1 - e2
    n = len(d); dbar = d.mean(); dc = d - dbar
    lrv = dc @ dc / n
    for lag in range(1, H):
        lrv += 2 * (1 - lag / H) * (dc[lag:] @ dc[:-lag]) / n
    stat = dbar / np.sqrt(lrv / n)
    stat *= np.sqrt((n + 1 - 2 * H + H * (H - 1) / n) / n)
    return stat, stats.t.cdf(stat, df=n - 1)


rows, ok = [], True
for (ds, H), ref in PAPER.items():
    sfile = os.path.join(ROOT, "results", "" if ds == "ETTh1" else ds, f"summary_H{H}.json")
    S = json.load(open(sfile))
    y = np.asarray(np.load(os.path.join(pred_dir(ds, H), "y_test.npy")), dtype=np.float64)
    pt, haos, uni, drop = [], [], [], []
    for r in (0, 1, 2):
        p = np.asarray(load(ds, H, f"PatchTST_L336_s{r}"), dtype=np.float64)
        pt.append(((p - y) ** 2).mean())
        keep = len(y) - len(y) % 128
        drop.append(((p[:keep] - y[:keep]) ** 2).mean())
        haos.append(((haos_forecast(ds, H, r, S) - y) ** 2).mean())
        members = [m for m in S["members"] if m.endswith(f"_s{r}")]
        u = sum(np.asarray(load(ds, H, m), dtype=np.float64) for m in members) / len(members)
        uni.append(((u - y) ** 2).mean())
    got = dict(pt=np.mean(pt), haos=np.mean(haos), uni=np.mean(uni), drop=np.mean(drop))
    if ds == "ETTh1":  # tab:droplast averages PatchTST/42 over all five seeds
        allp = [np.asarray(load(ds, H, f"PatchTST_L336_s{s}"), dtype=np.float64) for s in range(5)]
        keep = len(y) - len(y) % 128
        got["pt5"] = np.mean([((p - y) ** 2).mean() for p in allp])
        got["drop"] = np.mean([((p[:keep] - y[:keep]) ** 2).mean() for p in allp])
    for k, v in ref.items():
        g = got["pt5"] if (k == "pt" and ds == "ETTh1") else got[k]  # ETTh1 tables average PatchTST/42 over seeds 0-4
        match = round(g, 3) == v
        ok &= match
        rows.append(f"{ds:6s} H={H:<4d} {k:5s} paper={v:.3f} raw={g:.4f} {'OK' if match else 'MISMATCH'}")
    rows.append(f"{ds:6s} H={H:<4d} windows={len(y)} dropped_by_bs128={len(y) % 128}")

(ds, H, r), p_ref = DM_PAPER
S = json.load(open(os.path.join(ROOT, "results", f"summary_H{H}.json")))
y = np.asarray(np.load(os.path.join(pred_dir(ds, H), "y_test.npy")), dtype=np.float64)
e_h = ((haos_forecast(ds, H, r, S) - y) ** 2).mean(axis=(1, 2))
e_p = ((np.asarray(load(ds, H, f"PatchTST_L336_s{r}"), dtype=np.float64) - y) ** 2).mean(axis=(1, 2))
st, p1 = dm_test(e_h, e_p, H)
p = 2 * min(p1, 1 - p1)  # the test-set comparisons report two-sided p-values
match = round(p, 3) == p_ref
ok &= match
rows.append(f"DM {ds} H={H} r={r}: stat={st:.3f} p={p:.4f} paper p={p_ref} {'OK' if match else 'MISMATCH'}")
print("\n".join(rows))
print("ALL MATCH" if ok else "SOME MISMATCH")
sys.exit(0 if ok else 1)
