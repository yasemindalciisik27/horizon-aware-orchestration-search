"""Evaluate HAOS against PatchTST and ablations on ETTh1; writes results/summary_H{H}.json and lead-time curves.

Usage: python src/run_orchestration.py [--horizons 96 192 336 720]
"""
import argparse, json, os, re, time
import numpy as np
from orchestrate import (PRED_DIR, OUT_DIR, DATASET, GramStats, member_names, haos_search, guard_decide, eval_mse,
                         stream_eval, split_rows, dm_test, block_bootstrap_ci)

ALPHA = 0.05  # significance level of the selection guard
BASE = "PatchTST_L336"  # official PatchTST/42 configuration
REPORTED_ALL = {  # Nie et al. (2023), Table 3 (MSE, MAE)
    "ETTh1": {"PatchTST/64": {96: (0.370, 0.400), 192: (0.413, 0.429), 336: (0.422, 0.440), 720: (0.447, 0.468)},
              "PatchTST/42": {96: (0.375, 0.399), 192: (0.414, 0.421), 336: (0.431, 0.436), 720: (0.449, 0.466)}},
    "ETTh2": {"PatchTST/64": {96: (0.274, 0.337), 192: (0.341, 0.382), 336: (0.329, 0.384), 720: (0.379, 0.422)},
              "PatchTST/42": {96: (0.274, 0.336), 192: (0.339, 0.379), 336: (0.331, 0.380), 720: (0.379, 0.422)}},
    "ETTm1": {"PatchTST/64": {96: (0.293, 0.346), 192: (0.333, 0.370), 336: (0.369, 0.392), 720: (0.416, 0.420)},
              "PatchTST/42": {96: (0.290, 0.342), 192: (0.332, 0.369), 336: (0.366, 0.392), 720: (0.420, 0.424)}},
    "Weather": {"PatchTST/64": {96: (0.149, 0.198), 192: (0.194, 0.241), 336: (0.245, 0.282), 720: (0.314, 0.334)},
                "PatchTST/42": {96: (0.152, 0.199), 192: (0.197, 0.243), 336: (0.249, 0.283), 720: (0.320, 0.335)}},
}
REPORTED = REPORTED_ALL[DATASET]


def seed_of(n):
    return int(n.rsplit("_s", 1)[1])


def config_of(n):
    return n.rsplit("_s", 1)[0]


def window_losses(p, y):
    return ((p - y) ** 2).mean(axis=(1, 2)), np.abs(p - y).mean(axis=(1, 2))


def metrics(p, y):
    return dict(mse=float(((p - y) ** 2).mean()), mae=float(np.abs(p - y).mean()))


def lead_curve(p, y):
    return ((p - y) ** 2).mean(axis=(0, 2))


def single_val_mse(G, idx):
    A, b, c, n = G.coarse("val", 1, idx)
    return (np.diag(A[0]) - 2 * b[0] + c[0]) / n[0]


def full_W(W_local, idx, M):
    W = np.zeros((W_local.shape[0], M))
    W[:, idx] = W_local
    return W


def run_h(H):
    """All weights are decided from Gram statistics first; the predictions are then read in two sequential passes
    (checking windows for the guard, test windows for every reported number)."""
    t0 = time.time()
    names = member_names(H)
    M = len(names)
    n_val = np.load(os.path.join(PRED_DIR, f"H{H}", "y_val.npy"), mmap_mode="r").shape[0]
    n_test = np.load(os.path.join(PRED_DIR, f"H{H}", "y_test.npy"), mmap_mode="r").shape[0]
    G = GramStats(H, names)
    out = {"H": H, "members": names, "methods": {}, "dm": {}, "weights": {}, "grid": {}}
    pool_seeds = (0, 1, 2)
    base = {seed_of(n): i for i, n in enumerate(names) if config_of(n) == BASE}
    combos, plan, jobs = [], [], []

    def add(W):
        combos.append(W)
        return len(combos) - 1

    def uniform_of(idx):
        return full_W(np.full((1, len(idx)), 1 / len(idx)), idx, M)

    # ---- every method except the guarded searches is fixed by the Gram statistics alone
    ens_c = add(uniform_of(list(base.values()))) if base else None
    uni_r = {}
    for r in pool_seeds:
        idx = [i for i, n in enumerate(names) if seed_of(n) == r]
        vm = single_val_mse(G, idx)
        j = int(np.argmin(vm))
        plan.append(("Best single (val-selected)", r, add(full_W(np.eye(len(idx))[[j]], idx, M))))
        out.setdefault("best_single_choice", []).append(names[idx[j]])
        uni_r[r] = add(uniform_of(idx))
        plan.append(("Uniform average of pool", r, uni_r[r]))
        # oracle: best single on the test set (reference only, not a valid method)
        tm = [eval_mse(G, "test", np.eye(len(idx))[[i]], idx) for i in range(len(idx))]
        plan.append(("Oracle single (test-selected)", r, add(full_W(np.eye(len(idx))[[int(np.argmin(tm))]], idx, M))))
        idx_np = [i for i in idx if not names[i].startswith("PatchTST")]
        for key, ix, kw, guarded in (("HAOS, horizon-level only (K=1)", idx, dict(Ks=(1,)), True),
                                     ("Greedy ensemble selection only", idx, dict(topks=(), uniform=False), False),
                                     ("HAOS without guard", idx, {}, False),
                                     ("HAOS (lead-time aware)", idx, {}, True),
                                     ("HAOS without PatchTST in pool", idx_np, {}, True)):
            jobs.append(dict(key=key, r=r, idx=ix, guarded=guarded, res=haos_search(G, ix, **kw)))
    idx_all = [i for i, n in enumerate(names) if seed_of(n) in pool_seeds]
    jobs.append(dict(key="HAOS (all seeds in pool)", r=None, idx=idx_all, guarded=True, res=haos_search(G, idx_all)))

    # ---- pass 1: per-window checking losses for every guard test
    need = [j for j in jobs if j["guarded"] and j["res"][0]["kind"] != "uniform"]
    chk_combos = []
    for j in need:
        chk_combos += [full_W(j["res"][2], j["idx"], M), uniform_of(j["idx"])]
    if need:
        rows = split_rows(n_val, H)["chk"]
        se = stream_eval(H, names, "val", rows, chk_combos)["se"]
        for q, j in enumerate(need):
            j["decided"] = guard_decide(j["res"][0], j["res"][3], se[2 * q], se[2 * q + 1], H, ALPHA)
    final = {}
    for j in jobs:
        best, grid, _, W_val = j["res"]
        best, W = j.get("decided", (best, W_val))
        c = add(full_W(W, j["idx"], M))
        if j["key"] != "HAOS (all seeds in pool)":
            plan.append((j["key"], j["r"], c))
        if j["key"] in ("HAOS (lead-time aware)", "HAOS (all seeds in pool)"):
            tag_ = f"r{j['r']}" if j["r"] is not None else "all"
            out["grid"][tag_] = dict(best=best, grid=grid)
            out["weights"][tag_] = {names[i]: W[:, k].tolist() for k, i in enumerate(j["idx"]) if W[:, k].any()}
            final[tag_] = c
    plan.append(("HAOS (all seeds in pool)", None, final["all"]))
    uni_all = add(uniform_of(idx_all))
    plan.append(("Uniform average (all seeds)", None, uni_all))

    # ---- pass 2: every reported test number
    T = stream_eval(H, names, "test", slice(0, n_test), combos, members=True)
    se, ae, se_m, ae_m = T["se"], T["ae"], T["se_m"], T["ae_m"]
    keep = (n_test // 128) * 128  # official loader: batch 128, drop_last=True
    for s, i in base.items():
        out["methods"].setdefault("PatchTST/42 (ours, full test)", []).append(
            dict(r=s, mse=float(se_m[i].mean()), mae=float(ae_m[i].mean())))
        out["methods"].setdefault("PatchTST/42 (ours, drop_last)", []).append(
            dict(r=s, mse=float(se_m[i, :keep].mean()), mae=float(ae_m[i, :keep].mean())))
    if ens_c is not None:
        out["methods"]["PatchTST/42 seed-ensemble"] = [dict(r=None, mse=float(se[ens_c].mean()), mae=float(ae[ens_c].mean()))]
    for i, n in enumerate(names):
        if config_of(n) == "PatchTST_L512" and seed_of(n) in pool_seeds:
            out["methods"].setdefault("PatchTST/64 (ours, full test)", []).append(
                dict(r=seed_of(n), mse=float(se_m[i].mean()), mae=float(ae_m[i].mean())))
    singles = {}
    for i, n in enumerate(names):
        if seed_of(n) in pool_seeds:
            singles.setdefault(config_of(n), []).append((se_m[i].mean(), ae_m[i].mean()))
    out["singles"] = {c: dict(mse=float(np.mean([v[0] for v in l])), mse_sd=float(np.std([v[0] for v in l])),
                              mae=float(np.mean([v[1] for v in l])), n=len(l)) for c, l in singles.items()}
    for key, r, c in plan:
        out["methods"].setdefault(key, []).append(dict(r=r, mse=float(se[c].mean()), mae=float(ae[c].mean())))

    def dm(a, b):
        return dict(dm=dm_test(a, b, H), ci=block_bootstrap_ci(a, b, block=H))

    for r in pool_seeds:
        if r in base:
            out["dm"][f"HAOS_r{r} vs PatchTST/42_s{r}"] = dm(se[final[f"r{r}"]], se_m[base[r]])
    if ens_c is not None:
        out["dm"]["HAOS_all vs PatchTST/42 seed-ensemble"] = dm(se[final["all"]], se[ens_c])
    for s, i in base.items():
        out["dm"][f"HAOS_all vs PatchTST/42_s{s}"] = dm(se[final["all"]], se_m[i])
    if ens_c is not None:
        out["dm"]["Uniform_all vs PatchTST/42 seed-ensemble"] = dm(se[uni_all], se[ens_c])
    for r in pool_seeds:
        if r in base:
            out["dm"][f"Uniform_r{r} vs PatchTST/42_s{r}"] = dm(se[uni_r[r]], se_m[base[r]])

    # ---- does validation rank members the way the test set does? (Spearman over pool members)
    from scipy.stats import spearmanr
    idx = idx_all
    vm = single_val_mse(G, idx)
    tm = np.array([eval_mse(G, "test", np.eye(len(idx))[[i]], idx) for i in range(len(idx))])
    A, b, c, n = G.coarse("chk", 1, idx)
    cm = (np.diag(A[0]) - 2 * b[0] + c[0]) / n[0]
    A, b, c, n = G.coarse("fit", 1, idx)
    fm = (np.diag(A[0]) - 2 * b[0] + c[0]) / n[0]
    out["rank_corr"] = dict(val_test=float(spearmanr(vm, tm)[0]), fit_chk=float(spearmanr(fm, cm)[0]),
                            chk_test=float(spearmanr(cm, tm)[0]))
    out["member_mse"] = {names[i]: dict(val=float(vm[k]), test=float(tm[k])) for k, i in enumerate(idx)}

    # ---- lead-time curves for the figure
    curves = {"HAOS (all seeds)": T["lead"][final["all"]], "Uniform (all seeds)": T["lead"][uni_all]}
    if base:
        curves["PatchTST/42"] = np.mean([T["lead_m"][i] for i in base.values()], 0)
    for cfg in ("DLinear_L336", "RLinear_L336", "NLinear_L336", "RLinear_L720", "iTransformer_L96", "PatchTST_L512"):
        ii = [i for i, n in enumerate(names) if config_of(n) == cfg and seed_of(n) in pool_seeds]
        if ii:
            curves[cfg] = np.mean([T["lead_m"][i] for i in ii], 0)
    np.savez(os.path.join(OUT_DIR, f"curves_H{H}.npz"), **curves)
    out["reported"] = {k: v[H] for k, v in REPORTED.items()}
    out["secs"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT_DIR, f"summary_H{H}.json"), "w") as f:
        json.dump(out, f, indent=1)
    agg = {k: (np.mean([v["mse"] for v in l]), np.std([v["mse"] for v in l])) for k, l in out["methods"].items()}
    print(f"H={H} ({out['secs']}s)")
    for k, (m, s) in agg.items():
        print(f"  {k:40s} MSE {m:.4f} ± {s:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[96, 192, 336, 720])
    for H in ap.parse_args().horizons:
        run_h(H)
