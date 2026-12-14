"""Horizon-Aware Orchestration Search (HAOS).

For each forecast horizon H the search works only on validation predictions:
  1. the validation windows are split in time into a fitting part (first 2/3) and a checking part (last 1/3,
     separated by H windows so that no target step is shared);
  2. for every lead-time segmentation K in KS and selection budget T in TS, greedy ensemble selection with
     replacement (Caruana et al., 2004) is run independently inside each lead-time segment on the fitting part;
  3. the (K, T) pair with the lowest checking MSE is kept and the weights are re-fitted on the full validation set;
  4. the resulting per-segment convex combination is applied once to the test predictions.
The test split is never touched during the search.

Because the MSE of a weighted average is a quadratic form, MSE(w) = (w'Aw - 2w'b + c)/n with A = P P',
b = P y and c = y'y, all statistics are computed once per (split, finest segment) as Gram matrices on the GPU.
Greedy selection, pool subsets (seed replicates, exclusions) and coarser segmentations then reduce to
indexing and summing these matrices, which keeps the search exact and cheap.
"""
import glob, os
import numpy as np
import torch

from data import DATASET, pred_dir

ROOT = os.path.join(os.path.dirname(__file__), "..")
PRED_DIR = pred_dir()
OUT_DIR = os.path.join(ROOT, "results") if DATASET == "ETTh1" else os.path.join(ROOT, "results", DATASET)
KS = (1, 2, 4, 8)
TS = (10, 25, 50)
KMAX = max(KS)


def member_names(H):
    d = os.path.join(PRED_DIR, f"H{H}")
    return sorted(os.path.basename(p)[: -len("_test.npy")] for p in glob.glob(os.path.join(d, "*_s*_test.npy")))


def load(H, name, split):
    return np.load(os.path.join(PRED_DIR, f"H{H}", f"{name}_{split}.npy"), mmap_mode="r")


def edges(H, K):
    return np.linspace(0, H, K + 1).round().astype(int)


def split_rows(n, H, fit_frac=2 / 3):
    cut = int(n * fit_frac)
    return {"fit": slice(0, cut - H), "chk": slice(cut, n), "val": slice(0, n)}


class GramStats:
    """A[s,k] (M,M), b[s,k] (M,), c[s,k], n[s,k] for split s and finest lead-time segment k."""

    def __init__(self, H, names, chunk_bytes=1.0e9):
        self.H, self.names = H, names
        yv = np.load(os.path.join(PRED_DIR, f"H{H}", "y_val.npy"), mmap_mode="r")
        yt = np.load(os.path.join(PRED_DIR, f"H{H}", "y_test.npy"), mmap_mode="r")
        rows = split_rows(len(yv), H)
        self.E = edges(H, KMAX)
        V = [load(H, n, "val") for n in names]
        T = [load(H, n, "test") for n in names]
        self.step = max(1, int(chunk_bytes / (len(names) * H * yv.shape[2] * 4)))
        gap = slice(rows["fit"].stop, rows["chk"].start)
        part = {s: self._accumulate(V, yv, rows[s]) for s in ("fit", "chk")}
        g = self._accumulate(V, yv, gap)
        self.stats = {**part, "test": self._accumulate(T, yt, slice(0, len(yt))),
                      "val": tuple(part["fit"][i] + part["chk"][i] + g[i] for i in range(4))}

    def _accumulate(self, P, y, r):
        """Sums of X X', X y, y'y and counts per finest segment over rows r, read in row chunks on the CPU."""
        M = len(P)
        A, b = np.zeros((KMAX, M, M)), np.zeros((KMAX, M))
        c, cnt = np.zeros(KMAX), np.zeros(KMAX)
        for s in range(r.start, r.stop, self.step):
            rr = slice(s, min(s + self.step, r.stop))
            X = np.stack([np.asarray(p[rr], dtype=np.float32) for p in P])  # (M, rows, H, C)
            yy = np.asarray(y[rr], dtype=np.float32)
            for k in range(KMAX):
                Xk = X[:, :, self.E[k]:self.E[k + 1]].reshape(M, -1)
                yk = yy[:, self.E[k]:self.E[k + 1]].reshape(-1)
                A[k] += (Xk @ Xk.T).astype(np.float64)
                b[k] += (Xk @ yk).astype(np.float64)
                c[k] += float(yk.astype(np.float64) @ yk)
                cnt[k] += yk.size
        return A, b, c, cnt

    def coarse(self, split, K, idx):
        """Statistics merged to K segments and restricted to member indices idx."""
        A, b, c, n = self.stats[split]
        g = KMAX // K
        ix = np.ix_(idx, idx)
        return ([A[k * g:(k + 1) * g].sum(0)[ix] for k in range(K)],
                [b[k * g:(k + 1) * g].sum(0)[idx] for k in range(K)],
                [c[k * g:(k + 1) * g].sum() for k in range(K)],
                [n[k * g:(k + 1) * g].sum() for k in range(K)])


def greedy_counts(A, b, Tmax, checkpoints):
    """Greedy forward selection with replacement on the quadratic MSE surrogate; returns counts at checkpoints."""
    M = len(b)
    cnt = np.zeros(M)
    Ac = np.zeros(M)
    q = lb = 0.0
    out = {}
    dA = np.diag(A)
    for t in range(1, Tmax + 1):
        # (q + 2Ac_j + A_jj)/t^2 - 2(lb + b_j)/t  for every candidate j
        score = (q + 2 * Ac + dA) / t ** 2 - 2 * (lb + b) / t
        j = int(np.argmin(score))
        q += 2 * Ac[j] + A[j, j]
        lb += b[j]
        Ac += A[:, j]
        cnt[j] += 1
        if t in checkpoints:
            out[t] = cnt.copy()
    return out


def seg_weights(G, split, K, idx, Ts):
    A, b, _, _ = G.coarse(split, K, idx)
    per_seg = [greedy_counts(A[k], b[k], max(Ts), set(Ts)) for k in range(K)]
    return {T: np.stack([per_seg[k][T] / T for k in range(K)]) for T in Ts}  # (K, |idx|)


def eval_mse(G, split, W, idx):
    K = W.shape[0]
    A, b, c, n = G.coarse(split, K, idx)
    num = sum(W[k] @ A[k] @ W[k] - 2 * W[k] @ b[k] + c[k] for k in range(K))
    return float(num / sum(n))


TOPKS = (1, 3, 5, 10, 20)


def topk_weights(G, split, K, idx, k):
    """Per segment, equal weights on the k members with the lowest MSE on `split`."""
    A, b, c, n = G.coarse(split, K, idx)
    W = np.zeros((K, len(idx)))
    for s in range(K):
        mse = np.diag(A[s]) - 2 * b[s]
        W[s, np.argsort(mse)[: min(k, len(idx))]] = 1 / min(k, len(idx))
    return W


def strategies(G, split, idx, Ks, Ts, topks, uniform):
    """All candidate combination rules fitted on `split`, as {(kind, K, param): W}."""
    out = {}
    for K in Ks:
        for T, W in seg_weights(G, split, K, idx, Ts).items():
            out[("greedy", K, T)] = W
        for k in topks:
            out[("topk", K, k)] = topk_weights(G, split, K, idx, k)
    if uniform:
        out[("uniform", 1, len(idx))] = np.full((1, len(idx)), 1 / len(idx))
    return out


def chk_window_losses(G, W, idx):
    """Per-window MSE of the combination W on the checking part of the validation split."""
    names = [G.names[i] for i in idx]
    yv = np.load(os.path.join(PRED_DIR, f"H{G.H}", "y_val.npy"))
    rows = split_rows(len(yv), G.H)["chk"]
    E = edges(G.H, W.shape[0])
    p = np.zeros_like(yv[rows])
    for m, n in enumerate(names):
        if W[:, m].any():
            v = np.asarray(load(G.H, n, "val")[rows], dtype=np.float32)
            for k in range(W.shape[0]):
                p[:, E[k]:E[k + 1]] += W[k, m] * v[:, E[k]:E[k + 1]]
    return ((p - yv[rows]) ** 2).mean(axis=(1, 2))


def haos(G, idx, Ks=KS, Ts=TS, topks=TOPKS, uniform=True, alpha=None):
    """Orchestration search: every rule is fitted on the early validation windows and scored on the late ones;
    the winning rule is refitted on the whole validation split.

    With `alpha`, a selective rule replaces the uniform average only if its advantage on the checking windows is
    significant under a one-sided Diebold-Mariano test (Newey-West lag H-1, HLN correction). Because consecutive
    windows overlap in H-1 steps, the test's effective sample size shrinks with the horizon, so the guard becomes
    more conservative exactly where validation evidence is thinnest."""
    best, grid, W_fit, W_val = haos_search(G, idx, Ks, Ts, topks, uniform)
    if alpha is not None and best["kind"] != "uniform":
        U = np.full((1, len(idx)), 1 / len(idx))
        return guard_decide(best, W_val, chk_window_losses(G, W_fit, idx), chk_window_losses(G, U, idx), G.H, alpha)[::-1] + (grid,)
    return W_val, best, grid


def haos_search(G, idx, Ks=KS, Ts=TS, topks=TOPKS, uniform=True):
    """The search without the guard: returns the winning rule, the grid, its weights fitted on the fitting part
    (needed for the guard test on the checking part) and its weights refitted on the whole validation split."""
    cand = strategies(G, "fit", idx, Ks, Ts, topks, uniform)
    grid = [dict(kind=key[0], K=key[1], param=key[2], chk_mse=eval_mse(G, "chk", W, idx)) for key, W in cand.items()]
    best = min(grid, key=lambda g: g["chk_mse"])
    key = (best["kind"], best["K"], best["param"])
    if best["kind"] == "greedy":
        W_val = seg_weights(G, "val", best["K"], idx, (best["param"],))[best["param"]]
    elif best["kind"] == "topk":
        W_val = topk_weights(G, "val", best["K"], idx, best["param"])
    else:
        W_val = cand[key]
    return best, grid, cand[key], W_val


def guard_decide(best, W_val, e_sel, e_uni, H, alpha):
    """Apply the significance guard given per-window checking losses; returns (best, W)."""
    stat, p2 = dm_test(e_sel, e_uni, H)
    p1 = p2 / 2 if stat < 0 else 1 - p2 / 2
    best = dict(best, guard_stat=stat, guard_p=p1)
    if p1 >= alpha:
        n = W_val.shape[1]
        return dict(best, kind="uniform", K=1, param=n, fallback=True), np.full((1, n), 1 / n)
    return best, W_val


def to_finest(W):
    """Expand (K, M) segment weights to the finest (KMAX, M) segmentation; K divides KMAX."""
    return np.repeat(W, KMAX // W.shape[0], axis=0)


def stream_eval(H, names, split, rows, combos, members=False, chunk_bytes=1.0e9):
    """Evaluate many combinations with a single sequential pass over the member predictions.

    combos: list of (K, M) weight matrices over `names`. Returns per-window MSE and MAE (n_combos, n_windows) and
    the lead-time MSE profile (n_combos, H); with members=True the same statistics for every member are added."""
    P = [load(H, n, split) for n in names]
    y = np.load(os.path.join(PRED_DIR, f"H{H}", f"y_{split}.npy"), mmap_mode="r")
    E = edges(H, KMAX)
    Wf = np.stack([to_finest(W) for W in combos]).astype(np.float32) if combos else np.zeros((0, KMAX, len(names)), np.float32)
    n = rows.stop - rows.start
    nc, M, C = len(combos), len(names), y.shape[2]
    se, ae, lead = np.zeros((nc, n)), np.zeros((nc, n)), np.zeros((nc, H))
    mse_m, mae_m, lead_m = (np.zeros((M, n)), np.zeros((M, n)), np.zeros((M, H))) if members else (None, None, None)
    step = max(1, int(chunk_bytes / (M * H * C * 4)))
    for s in range(rows.start, rows.stop, step):
        rr = slice(s, min(s + step, rows.stop))
        o = slice(rr.start - rows.start, rr.stop - rows.start)
        X = np.stack([np.asarray(p[rr], dtype=np.float32) for p in P])  # (M, r, H, C)
        yy = np.asarray(y[rr], dtype=np.float32)
        r = X.shape[1]
        for k in range(KMAX):
            seg = slice(E[k], E[k + 1])
            yk = yy[:, seg]
            if nc:
                pk = (Wf[:, k] @ X[:, :, seg].reshape(M, -1)).reshape(nc, r, -1, C)
                d = pk - yk
                se[:, o] += (d ** 2).sum(axis=(2, 3))
                ae[:, o] += np.abs(d).sum(axis=(2, 3))
                lead[:, seg] += (d ** 2).sum(axis=(1, 3))
            if members:
                d = X[:, :, seg] - yk
                mse_m[:, o] += (d ** 2).sum(axis=(2, 3))
                mae_m[:, o] += np.abs(d).sum(axis=(2, 3))
                lead_m[:, seg] += (d ** 2).sum(axis=(1, 3))
    out = dict(se=se / (H * C), ae=ae / (H * C), lead=lead / (n * C))
    if members:
        out.update(se_m=mse_m / (H * C), ae_m=mae_m / (H * C), lead_m=lead_m / (n * C))
    return out


def single_weights(G, idx, j_local, K=1):
    W = np.zeros((K, len(idx)))
    W[:, j_local] = 1.0
    return W


def combine(H, names, W, split="test"):
    """Materialise a weighted forecast; W is (K, len(names))."""
    E = edges(H, W.shape[0])
    out = None
    for m, n in enumerate(names):
        if not W[:, m].any():
            continue
        p = np.asarray(load(H, n, split), dtype=np.float32)
        if out is None:
            out = np.zeros_like(p)
        for k in range(W.shape[0]):
            out[:, E[k]:E[k + 1]] += W[k, m] * p[:, E[k]:E[k + 1]]
    return out


def dm_test(e1, e2, H):
    """Diebold-Mariano test with Bartlett/Newey-West variance (lag H-1) and the Harvey-Leybourne-Newbold
    small-sample correction. e1, e2: per-window losses. Negative statistic -> model 1 is more accurate."""
    from scipy import stats
    d = e1 - e2
    n = len(d)
    dc = d - d.mean()
    gamma = [np.dot(dc[k:], dc[: n - k]) / n for k in range(H)]
    var = gamma[0] + 2 * sum((1 - k / H) * gamma[k] for k in range(1, H))
    dm = d.mean() / np.sqrt(var / n)
    stat = dm * np.sqrt((n + 1 - 2 * H + H * (H - 1) / n) / n)
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))


def block_bootstrap_ci(e1, e2, block, B=2000, seed=0):
    """95% moving-block bootstrap CI of the relative MSE change of model 1 vs model 2, in percent."""
    rng = np.random.default_rng(seed)
    n = len(e1)
    nb = int(np.ceil(n / block))
    out = np.empty(B)
    for i in range(B):
        idx = (rng.integers(0, n - block + 1, nb)[:, None] + np.arange(block)).ravel()[:n]
        out[i] = 100 * (e1[idx].mean() / e2[idx].mean() - 1)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
