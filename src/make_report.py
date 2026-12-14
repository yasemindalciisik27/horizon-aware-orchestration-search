"""Build LaTeX tables and figures (outputs/) from results/summary_H*.json and results/curves_H*.npz."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "outputs", "tables")
FIG = os.path.join(ROOT, "outputs", "figures")
HS = (96, 192, 336, 720)
S = {H: json.load(open(os.path.join(RES, f"summary_H{H}.json"))) for H in HS}


def agg(H, key, metric="mse"):
    v = [x[metric] for x in S[H]["methods"].get(key, [])]
    return (np.mean(v), np.std(v), len(v)) if v else (np.nan, np.nan, 0)


def fmt(x):
    return "--" if np.isnan(x) else f"{x:.3f}"


def mark(vals, lower_is_better=True, skip=()):
    """Return LaTeX cells with \\iyi on the best value and \\kotu on the worst value of a row.
    Columns in `skip` (reference values obtained under another protocol) stay neutral and are not ranked."""
    arr = np.array([np.nan if v is None else v for v in vals], float)
    ok = ~np.isnan(arr)
    ok[list(skip)] = False
    arr_rank = np.where(ok, arr, np.nan)
    best = np.nanargmin(arr_rank) if lower_is_better else np.nanargmax(arr_rank)
    worst = np.nanargmax(arr_rank) if lower_is_better else np.nanargmin(arr_rank)
    cells = []
    for i, v in enumerate(arr):
        s = fmt(v)
        if ok[i] and np.isclose(v, arr_rank[best]):
            s = f"\\iyi{{{s}}}"
        elif ok[i] and np.isclose(v, arr_rank[worst]):
            s = f"\\kotu{{{s}}}"
        cells.append(s)
    return cells


# ------------------------------------------------------------------ Table: main comparison
MAIN = [
    ("PatchTST/64$^{\\dagger}$", "rep64"),
    ("PatchTST/42$^{\\dagger}$", "rep42"),
    ("PatchTST/42", "PatchTST/42 (ours, full test)"),
    ("PatchTST/64", "PatchTST/64 (ours, full test)"),
    ("Val.-best single", "Best single (val-selected)"),
    ("Uniform pool avg.", "Uniform average of pool"),
    ("\\textbf{HAOS}", "HAOS (lead-time aware)"),
]


def value(H, key, metric):
    if key.startswith("rep"):
        name = "PatchTST/64" if key == "rep64" else "PatchTST/42"
        return S[H]["reported"][name][0 if metric == "mse" else 1]
    return agg(H, key, metric)[0]


def main_table():
    cols = len(MAIN)
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{ETTh1 test error (standardised scale). $^{\dagger}$Values reported in~\cite{nie2023patchtst}, "
             r"obtained with the last incomplete test batch dropped. All other columns are evaluated on every test window; "
             r"PatchTST/42 is averaged over its five seeds 0--4 and all other single-seed methods over seeds 0--2.}",
             r"\label{tab:main}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{l" + "cc" * cols + "}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for n, _ in MAIN) + r" \\",
             "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(cols)),
             "$H$ & " + " & ".join(["MSE & MAE"] * cols) + r" \\", r"\midrule"]
    avg = {m: [] for m in ("mse", "mae")}
    rows_v = {}
    for H in HS:
        vm = [value(H, k, "mse") for _, k in MAIN]
        va = [value(H, k, "mae") for _, k in MAIN]
        rows_v[H] = (vm, va)
        avg["mse"].append(vm); avg["mae"].append(va)
    for H in list(HS) + ["Avg."]:
        if H == "Avg.":
            vm, va = np.mean(avg["mse"], 0), np.mean(avg["mae"], 0)
            lines.append(r"\midrule")
        else:
            vm, va = rows_v[H]
        cm, ca = mark(vm, skip=(0, 1)), mark(va, skip=(0, 1))
        lines.append(f"{H} & " + " & ".join(f"{a} & {b}" for a, b in zip(cm, ca)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(TAB, "main.tex"), "w").write("\n".join(lines))


# ------------------------------------------------------------------ Table: ablations
ABL = [
    ("HAOS (full rule set, $K\\in\\{1,2,4,8\\}$)", "HAOS (lead-time aware)"),
    ("\\quad horizon level only ($K=1$)", "HAOS, horizon-level only (K=1)"),
    ("\\quad without the selection guard", "HAOS without guard"),
    ("\\quad greedy ensemble selection only, no guard", "Greedy ensemble selection only"),
    ("\\quad without PatchTST in the pool", "HAOS without PatchTST in pool"),
    ("Validation-best single member", "Best single (val-selected)"),
    ("Uniform average of the pool", "Uniform average of pool"),
    ("PatchTST/42 (seeds 0--4)", "PatchTST/42 (ours, full test)"),
    ("Oracle single member$^{\\ast}$", "Oracle single (test-selected)"),
]


def ablation_table():
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Ablation of HAOS on ETTh1 (test MSE, mean $\pm$ s.d. over seed replicates 0--2). "
             r"$^{\ast}$Selected on the test set; reference only.}",
             r"\label{tab:ablation}", r"\setlength{\tabcolsep}{6pt}",
             r"\begin{tabular}{lccccc}", r"\toprule",
             r"Variant & 96 & 192 & 336 & 720 & Avg. \\", r"\midrule"]
    table = []
    for name, key in ABL:
        ms = [agg(H, key) for H in HS]
        table.append((name, ms, np.mean([m[0] for m in ms])))
    practical = [t for t in table if "Oracle" not in t[0]]
    for i, (name, ms, a) in enumerate(table):
        cells = []
        for j, (m, s, _) in enumerate(ms):
            col = [t[1][j][0] for t in practical]
            c = f"{m:.3f}$\\pm${s:.3f}"
            if "Oracle" not in name and np.isclose(m, min(col)):
                c = f"\\iyi{{{c}}}"
            elif "Oracle" not in name and np.isclose(m, max(col)):
                c = f"\\kotu{{{c}}}"
            cells.append(c)
        ca = f"{a:.3f}"
        av = [t[2] for t in practical]
        if "Oracle" not in name and np.isclose(a, min(av)):
            ca = f"\\iyi{{{ca}}}"
        elif "Oracle" not in name and np.isclose(a, max(av)):
            ca = f"\\kotu{{{ca}}}"
        if "Oracle" in name:
            lines.append(r"\midrule")
        lines.append(f"{name} & " + " & ".join(cells) + f" & {ca} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "ablation.tex"), "w").write("\n".join(lines))


# ------------------------------------------------------------------ Table: significance + seed ensembles
def significance_table():
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{HAOS versus PatchTST/42 on ETTh1: relative MSE change $\Delta$ (\%), 95\% block-bootstrap "
             r"interval, and Diebold--Mariano statistic (two-sided $p$) with the correction of Harvey et al.~\cite{harvey1997hln} (single-seed rows give the mean statistic and the range of $p$ over the three replicates). Negative values favour HAOS.}",
             r"\label{tab:significance}", r"\setlength{\tabcolsep}{6pt}",
             r"\begin{tabular}{llcccc}", r"\toprule",
             r"Comparison & $H$ & $\Delta$ (\%) & 95\% CI & DM & $p$ \\", r"\midrule"]
    for label, pref, base in (("Single seed (mean of 3)", "HAOS_r", "PatchTST/42_s"),
                              ("All seeds vs.\\ 5-seed ens.", "HAOS_all vs PatchTST/42 seed-ensemble", None)):
        for H in HS:
            dm = S[H]["dm"]
            if base:
                ks = [k for k in dm if k.startswith(pref)]
                rel = [100 * (S[H]["methods"]["HAOS (lead-time aware)"][i]["mse"] /
                              S[H]["methods"]["PatchTST/42 (ours, full test)"][i]["mse"] - 1) for i in range(len(ks))]
                d = np.mean(rel)
                lo = np.mean([dm[k]["ci"][0] for k in ks]); hi = np.mean([dm[k]["ci"][1] for k in ks])
                st = np.mean([dm[k]["dm"][0] for k in ks]); ps = sorted(dm[k]["dm"][1] for k in ks)
                ptxt = f"{ps[0]:.3f}--{ps[-1]:.3f}"
            else:
                e = dm[pref]
                a = agg(H, "HAOS (all seeds in pool)")[0]
                b = agg(H, "PatchTST/42 seed-ensemble")[0]
                d = 100 * (a / b - 1); lo, hi = e["ci"]; st, p = e["dm"]
                ptxt = f"{p:.3f}" if p >= 1e-3 else "$<$0.001"
            lines.append(f"{label if H == 96 else ''} & {H} & {d:+.2f} & [{lo:+.2f}, {hi:+.2f}] & {st:.2f} & {ptxt} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "significance.tex"), "w").write("\n".join(lines))


# ------------------------------------------------------------------ Table: drop_last effect
def droplast_table():
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Effect of dropping the last incomplete test batch (batch size 128) on the reproduced "
             r"PatchTST/42 (test MSE, mean over all seeds).}", r"\label{tab:droplast}",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r"$H$ & Reported & Drop last & Full test & Dropped \\", r"\midrule"]
    for H in HS:
        n = 2880 - H + 1
        lines.append(f"{H} & {S[H]['reported']['PatchTST/42'][0]:.3f} & "
                     f"{agg(H, 'PatchTST/42 (ours, drop_last)')[0]:.3f} & {agg(H, 'PatchTST/42 (ours, full test)')[0]:.3f} & "
                     f"{n % 128} of {n} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "droplast.tex"), "w").write("\n".join(lines))


# ------------------------------------------------------------------ Table: single configurations
def singles_table():
    cfgs = sorted(S[96]["singles"], key=lambda c: (c.split("_L")[0], int(c.split("_L")[1])))
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Test MSE of every pool configuration on ETTh1 (mean over three seeds). "
             r"The best configuration per horizon is highlighted.}", r"\label{tab:singles}",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrcccc}", r"\toprule", r"Model & $L$ & 96 & 192 & 336 & 720 \\", r"\midrule"]
    best = {H: min(S[H]["singles"][c]["mse"] for c in cfgs if c in S[H]["singles"]) for H in HS}
    prev = None
    for c in cfgs:
        m, L = c.split("_L")
        cells = []
        for H in HS:
            v = S[H]["singles"].get(c, {}).get("mse", np.nan)
            s = fmt(v)
            cells.append(f"\\iyi{{{s}}}" if np.isclose(v, best[H]) else s)
        if prev and prev != m:
            lines.append(r"\addlinespace[2pt]")
        lines.append(f"{m if m != prev else ''} & {L} & " + " & ".join(cells) + r" \\")
        prev = m
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "singles.tex"), "w").write("\n".join(lines))


# ------------------------------------------------------------------ Figures
PAL = {"HAOS (all seeds)": "#1f4e9c", "PatchTST/42": "#b2182b", "PatchTST_L512": "#e08214",
       "DLinear_L336": "#4d9221", "RLinear_L336": "#762a83", "RLinear_L720": "#8c6bb1",
       "NLinear_L336": "#5aae61", "iTransformer_L96": "#878787"}
LABEL = {"HAOS (all seeds)": "HAOS", "PatchTST/42": "PatchTST/42", "PatchTST_L512": "PatchTST/64",
         "DLinear_L336": "DLinear (L=336)", "RLinear_L336": "RLinear (L=336)", "RLinear_L720": "RLinear (L=720)",
         "NLinear_L336": "NLinear (L=336)", "iTransformer_L96": "iTransformer (L=96)"}


def smooth(x, w):
    return np.convolve(x, np.ones(w) / w, mode="valid")


def lead_figure():
    fig, axs = plt.subplots(1, 4, figsize=(12, 2.8))
    for ax, H in zip(axs, HS):
        c = np.load(os.path.join(RES, f"curves_H{H}.npz"))
        w = max(1, H // 24)
        for k in ("RLinear_L336", "DLinear_L336", "iTransformer_L96", "PatchTST_L512", "PatchTST/42", "HAOS (all seeds)"):  # noqa
            if k in c:
                y = smooth(c[k], w)
                ax.plot(np.arange(len(y)) + w // 2 + 1, y, color=PAL[k], label=LABEL[k],
                        lw=2.2 if k.startswith("HAOS") else 1.2, ls="-" if k.startswith(("HAOS", "PatchTST")) else "--")
        ax.set_title(f"H = {H}", fontsize=10)
        ax.set_xlabel("Lead time (h)", fontsize=9)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8)
    axs[0].set_ylabel("Test MSE", fontsize=9)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "lead_time.pdf"), bbox_inches="tight")
    plt.close(fig)


def relative_figure():
    """Lead-time MSE of each model relative to PatchTST/42: values below zero beat PatchTST at that lead time."""
    fig, axs = plt.subplots(1, 4, figsize=(12, 2.6), sharey=True)
    for ax, H in zip(axs, HS):
        c = np.load(os.path.join(RES, f"curves_H{H}.npz"))
        ref = c["PatchTST/42"]
        w = max(1, H // 24)
        for k in ("RLinear_L336", "DLinear_L336", "PatchTST_L512", "HAOS (all seeds)"):
            if k in c:
                y = smooth(100 * (c[k] / ref - 1), w)
                ax.plot(np.arange(len(y)) + w // 2 + 1, y, color=PAL[k], label=LABEL[k],
                        lw=2.2 if k.startswith("HAOS") else 1.2)
        ax.axhline(0, color="#b2182b", lw=1)
        ax.set_title(f"H = {H}", fontsize=10)
        ax.set_xlabel("Lead time (h)", fontsize=9)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8)
    axs[0].set_ylabel("MSE vs. PatchTST/42 (%)", fontsize=9)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "relative.pdf"), bbox_inches="tight")
    plt.close(fig)


def weight_figure():
    """Weight mass per architecture family and lead-time segment chosen by HAOS on the full pool."""
    fams = ["Linear", "NLinear", "DLinear", "RLinear", "RMLP", "iTransformer", "PatchTST"]
    fig, axs = plt.subplots(1, 4, figsize=(12, 2.4))
    for ax, H in zip(axs, HS):
        W = S[H]["weights"]["all"]
        K = len(next(iter(W.values())))
        M = np.zeros((len(fams), K))
        for n, w in W.items():
            M[fams.index(n.split("_L")[0])] += np.array(w)
        im = ax.imshow(M, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels(fams if H == 96 else [], fontsize=8)
        e = np.linspace(0, H, K + 1).round().astype(int)
        ax.set_xticks(range(K))
        ax.set_xticklabels([f"{e[i] + 1}-{e[i + 1]}" for i in range(K)], fontsize=6, rotation=45)
        ax.set_title(f"H = {H} (K = {K})", fontsize=10)
        for i in range(len(fams)):
            for j in range(K):
                if M[i, j] > 0.005:
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if M[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "weights.pdf"), bbox_inches="tight")
    plt.close(fig)


CONFIRM = ("ETTh2", "ETTm1", "Weather")
GEN_COLS = [("PatchTST/42$^{\\dagger}$", "rep42"), ("PatchTST/42", "PatchTST/42 (ours, full test)"),
            ("Val.-best", "Best single (val-selected)"), ("No guard", "HAOS without guard"),
            ("Uniform", "Uniform average of pool"), ("\\textbf{HAOS}", "HAOS (lead-time aware)")]


def generalization_table():
    """Confirmation datasets: test MSE per horizon, single-seed methods averaged over replicates 0-2."""
    avail = [d for d in CONFIRM if all(os.path.exists(os.path.join(RES, d, f"summary_H{H}.json")) for H in HS)]
    if not avail:
        return []
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Test MSE on the confirmation datasets with the procedure frozen after ETTh1. "
             r"$^{\dagger}$Reported in~\cite{nie2023patchtst} with the last test batch dropped; "
             r"$\rho$: Spearman correlation of member MSE between validation and test.}",
             r"\label{tab:generalization}", r"\setlength{\tabcolsep}{6pt}",
             r"\begin{tabular}{ll" + "c" * len(GEN_COLS) + "c}", r"\toprule",
             r"Data & $H$ & " + " & ".join(n for n, _ in GEN_COLS) + r" & $\rho$ \\", r"\midrule"]
    for d in avail:
        Sd = {H: json.load(open(os.path.join(RES, d, f"summary_H{H}.json"))) for H in HS}
        rows = []
        for H in HS:
            vals = []
            for _, k in GEN_COLS:
                if k == "rep42":
                    vals.append(Sd[H]["reported"]["PatchTST/42"][0])
                else:
                    v = [x["mse"] for x in Sd[H]["methods"].get(k, [])]
                    vals.append(np.mean(v) if v else np.nan)
            rows.append(vals)
        for i, H in enumerate(list(HS) + ["Avg."]):
            vals = rows[i] if H != "Avg." else list(np.mean(rows, 0))
            rho = Sd[H]["rank_corr"]["val_test"] if H != "Avg." else np.mean([Sd[h]["rank_corr"]["val_test"] for h in HS])
            lines.append(f"{d if i == 0 else ''} & {H} & " + " & ".join(mark(vals, skip=(0,))) + f" & {rho:+.2f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(TAB, "generalization.tex"), "w").write("\n".join(lines))
    return avail


RAW = ("Linear", "DLinear")  # members without input normalisation


def shift_figure():
    """(a) Spearman rank correlation of member MSE between validation parts and the test set, per horizon;
    (b, c) validation vs. test MSE of every member at the shortest and longest horizon."""
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 1]))
    rc = {k: [S[H]["rank_corr"][k] for H in HS] for k in ("fit_chk", "val_test", "chk_test")}
    lab = {"fit_chk": r"early val. $\rightarrow$ late val.", "val_test": r"val. $\rightarrow$ test",
           "chk_test": r"late val. $\rightarrow$ test"}
    for k, ls in zip(rc, ("-", "-", "--")):
        axs[0].plot(range(4), rc[k], marker="o", ls=ls, label=lab[k],
                    color={"fit_chk": "#1f4e9c", "val_test": "#b2182b", "chk_test": "#e08214"}[k])
    axs[0].axhline(0, color="k", lw=0.6)
    axs[0].set_xticks(range(4)); axs[0].set_xticklabels(HS)
    axs[0].set_xlabel("Horizon $H$", fontsize=9); axs[0].set_ylabel(r"Spearman $\rho$ of member MSE", fontsize=9)
    axs[0].legend(fontsize=7, frameon=False); axs[0].set_title("(a) Rank transfer", fontsize=10)
    axs[0].grid(alpha=0.25, lw=0.5)
    for ax, H, t in ((axs[1], 96, "(b)"), (axs[2], 720, "(c)")):
        mm = S[H]["member_mse"]
        for n, v in mm.items():
            fam = n.split("_L")[0]
            ax.scatter(v["val"], v["test"], s=14, alpha=0.8,
                       marker="s" if fam in RAW else ("^" if fam == "PatchTST" else "o"),
                       color="#b2182b" if fam == "PatchTST" else ("#878787" if fam in RAW else "#1f4e9c"))
        ax.set_xlabel("Validation MSE", fontsize=9); ax.set_ylabel("Test MSE", fontsize=9)
        ax.set_title(f"{t} Members at H = {H}", fontsize=10); ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker="s", color="#878787", label="no input norm. (Linear, DLinear)"),
          Line2D([], [], ls="", marker="o", color="#1f4e9c", label="normalised input (NLinear, RLinear, RMLP, iTrans.)"),
          Line2D([], [], ls="", marker="^", color="#b2182b", label="PatchTST")]
    axs[2].legend(handles=hs, fontsize=6.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "shift.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    main_table(); ablation_table(); significance_table(); droplast_table(); singles_table()
    lead_figure(); relative_figure(); shift_figure()
    print("confirmation datasets:", generalization_table())
    print("tables and figures written")
