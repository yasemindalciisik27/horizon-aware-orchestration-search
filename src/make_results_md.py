"""Write docs/RESULTS.md (Markdown versions of the result tables) from results/summary_H*.json."""
import json, os
import numpy as np
from make_report import (S, HS, RES, ROOT, CONFIRM, agg, value, ABL)

OUT = os.path.join(ROOT, "docs", "RESULTS.md")
MAIN_MD = [
    ("PatchTST/64 †", "rep64"), ("PatchTST/42 †", "rep42"),
    ("PatchTST/42", "PatchTST/42 (ours, full test)"), ("PatchTST/42, drop last ‡", "PatchTST/42 (ours, drop_last)"),
    ("PatchTST/64", "PatchTST/64 (ours, full test)"), ("Validation-best single", "Best single (val-selected)"),
    ("Uniform pool average", "Uniform average of pool"), ("**HAOS**", "HAOS (lead-time aware)"),
]
FULL_TEST = {k for _, k in MAIN_MD if not k.startswith("rep") and "drop_last" not in k}
GEN_MD = [("PatchTST/42 †", "rep42"), ("PatchTST/42", "PatchTST/42 (ours, full test)"),
          ("Val.-best", "Best single (val-selected)"), ("No guard", "HAOS without guard"),
          ("Uniform", "Uniform average of pool"), ("**HAOS**", "HAOS (lead-time aware)")]


def bold_min(vals, ranked):
    """Bold the lowest printed (3-decimal) value among the ranked columns; ties are all bold."""
    best = min(round(v, 3) for v, r in zip(vals, ranked) if r)
    return [f"**{v:.3f}**" if r and round(v, 3) == best else f"{v:.3f}" for v, r in zip(vals, ranked)]


def row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def main_table():
    out = ["## ETTh1 (development dataset)", "",
           "Test MSE / MAE on the standardised scale. Single-seed methods are averaged over seed replicates 0–2; "
           "PatchTST/42 over its five seeds 0–4. **Bold**: lowest among the methods scored on every test window.", "",
           row(["Method"] + [f"H={H}" for H in HS] + ["Avg."]), row(["---"] + ["---:"] * 5)]
    cols = {m: {k: [value(H, k, m) for H in HS] for _, k in MAIN_MD} for m in ("mse", "mae")}
    ranked = [k in FULL_TEST for _, k in MAIN_MD]
    cells = {}
    for m in ("mse", "mae"):
        per = [[cols[m][k][i] for _, k in MAIN_MD] for i in range(len(HS))]
        per.append([np.mean(cols[m][k]) for _, k in MAIN_MD])
        cells[m] = [bold_min(v, ranked) for v in per]
    for j, (name, _) in enumerate(MAIN_MD):
        out.append(row([name] + [f"{cells['mse'][i][j]} / {cells['mae'][i][j]}" for i in range(len(HS) + 1)]))
    out += ["", "† Reported in the PatchTST paper (Nie et al., ICLR 2023), evaluated with the last incomplete test "
            "batch dropped. ‡ Our PatchTST/42 run evaluated the same way (batch size 128). These rows are not ranked.", ""]
    return out


def significance_table():
    out = ["## HAOS versus PatchTST/42 on ETTh1", "",
           "Relative test MSE change Δ (negative favours HAOS), 95% moving-block bootstrap interval and "
           "Diebold–Mariano statistic with the Harvey–Leybourne–Newbold correction (two-sided p). Single-seed rows give "
           "the mean over the three seed-matched replicates and the range of p.", "",
           row(["Comparison", "H", "Δ (%)", "95% CI", "DM", "p"]), row(["---", "---:", "---:", "---", "---:", "---"])]
    for label, pref, base in (("Single seed (mean of 3)", "HAOS_r", True),
                              ("All seeds vs. 5-seed ensemble", "HAOS_all vs PatchTST/42 seed-ensemble", False)):
        for H in HS:
            dm = S[H]["dm"]
            if base:
                ks = [k for k in dm if k.startswith(pref)]
                d = np.mean([100 * (S[H]["methods"]["HAOS (lead-time aware)"][i]["mse"] /
                                    S[H]["methods"]["PatchTST/42 (ours, full test)"][i]["mse"] - 1) for i in range(len(ks))])
                lo = np.mean([dm[k]["ci"][0] for k in ks]); hi = np.mean([dm[k]["ci"][1] for k in ks])
                st = np.mean([dm[k]["dm"][0] for k in ks]); ps = sorted(dm[k]["dm"][1] for k in ks)
                ptxt = f"{ps[0]:.3f}–{ps[-1]:.3f}"
            else:
                e = dm[pref]
                d = 100 * (agg(H, "HAOS (all seeds in pool)")[0] / agg(H, "PatchTST/42 seed-ensemble")[0] - 1)
                (lo, hi), (st, p) = e["ci"], e["dm"]
                ptxt = f"{p:.3f}" if p >= 1e-3 else "<0.001"
            out.append(row([label if H == 96 else "", H, f"{d:+.2f}", f"[{lo:+.2f}, {hi:+.2f}]", f"{st:.2f}", ptxt]))
    return out + [""]


def ablation_table():
    out = ["## Ablation on ETTh1", "", "Test MSE, mean ± s.d. over seed replicates 0–2. The oracle row is selected "
           "on the test set and is shown for reference only.", "",
           row(["Variant"] + [str(H) for H in HS] + ["Avg."]), row(["---"] + ["---:"] * 5)]
    for name, key in ABL:
        name = (name.replace("$K\\in\\{1,2,4,8\\}$", "K ∈ {1, 2, 4, 8}").replace("($K=1$)", "(K = 1)")
                .replace("\\quad ", "– ").replace("$^{\\ast}$", " *").replace("--", "–"))
        ms = [agg(H, key) for H in HS]
        out.append(row([name] + [f"{m:.3f} ± {s:.3f}" for m, s, _ in ms] + [f"{np.mean([m[0] for m in ms]):.3f}"]))
    return out + [""]


def generalization_table():
    out = ["## Confirmation datasets", "",
           "Procedure frozen after ETTh1 and applied unchanged. Test MSE; single-seed methods averaged over replicates "
           "0–2. ρ: Spearman correlation of member MSE between validation and test. **Bold**: lowest among the methods "
           "scored on every test window († not ranked).", "",
           row(["Data", "H"] + [n for n, _ in GEN_MD] + ["ρ"]), row(["---", "---:"] + ["---:"] * (len(GEN_MD) + 1))]
    ranked = [k != "rep42" for _, k in GEN_MD]
    for d in CONFIRM:
        Sd = {H: json.load(open(os.path.join(RES, d, f"summary_H{H}.json"))) for H in HS}
        rows = [[Sd[H]["reported"]["PatchTST/42"][0] if k == "rep42"
                 else np.mean([x["mse"] for x in Sd[H]["methods"][k]]) for _, k in GEN_MD] for H in HS]
        rhos = [Sd[H]["rank_corr"]["val_test"] for H in HS]
        for i, H in enumerate(list(HS) + ["Avg."]):
            vals = rows[i] if H != "Avg." else list(np.mean(rows, 0))
            rho = rhos[i] if H != "Avg." else np.mean(rhos)
            out.append(row([d if i == 0 else "", H] + bold_min(vals, ranked) + [f"{rho:+.2f}"]))
    return out + ["", "† Reported in the PatchTST paper with the last test batch dropped.", ""]


def rank_transfer_table():
    lab = {"fit_chk": "early val. → late val.", "val_test": "val. → test", "chk_test": "late val. → test"}
    out = ["## Validation-to-test rank transfer on ETTh1", "",
           "Spearman correlation of member MSE between periods (all pool members).", "",
           row(["Transfer"] + [f"H={H}" for H in HS]), row(["---"] + ["---:"] * len(HS))]
    for k, n in lab.items():
        out.append(row([n] + [f"{S[H]['rank_corr'][k]:+.2f}" for H in HS]))
    return out + [""]


if __name__ == "__main__":
    md = ["# Results", "", "Generated by `src/make_results_md.py` from `results/summary_H*.json`; do not edit by hand.", ""]
    md += main_table() + significance_table() + ablation_table() + rank_transfer_table() + generalization_table()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").write("\n".join(md))
    print("written", os.path.normpath(OUT))
