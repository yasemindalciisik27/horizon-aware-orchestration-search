"""README figures: hero chart (HAOS vs PatchTST/42 on all datasets) and PNG copies of the figures in outputs/figures."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "docs", "figures")
DATASETS = ["ETTh1", "ETTm1", "ETTh2", "Weather"]
HS = [96, 192, 336, 720]
# diverging pair (blue = HAOS better, red = HAOS worse) and chart chrome from the reference palette
BETTER, WORSE = "#2a78d6", "#e34948"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


def replicates(ds, H, key):
    """MSE per seed replicate 0-2 (ETTh1 also has PatchTST seeds 3-4, which are not seed-matched)."""
    path = os.path.join(ROOT, "results", "" if ds == "ETTh1" else ds, f"summary_H{H}.json")
    rows = {r["r"]: r["mse"] for r in json.load(open(path))["methods"][key]}
    return np.array([rows[r] for r in (0, 1, 2)])


def hero():
    rel, avg = {}, {}
    for ds in DATASETS:
        h = [replicates(ds, H, "HAOS (lead-time aware)") for H in HS]
        p = [replicates(ds, H, "PatchTST/42 (ours, full test)") for H in HS]
        rel[ds] = [100 * np.mean(a / b - 1) for a, b in zip(h, p)]  # as in the significance table
        avg[ds] = (np.mean(h), np.mean(p))

    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=200)
    fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    width, gap = 0.19, 0.02
    for i, ds in enumerate(DATASETS):
        for j, v in enumerate(rel[ds]):
            x = i + (j - 1.5) * (width + gap)
            ax.bar(x, v, width, color=BETTER if v < 0 else WORSE, linewidth=0, zorder=3)
            ax.text(x, -0.35 if v >= 0 else 0.35, f"{HS[j]}", ha="center", va="top" if v >= 0 else "bottom",
                    fontsize=7, color=MUTED)
        a, b = avg[ds]
        ax.text(i, -7.3, f"{ds}\navg MSE {a:.3f} vs {b:.3f}", ha="center", va="top", fontsize=9, color=INK2)
    # the one outlier is labelled directly, everything else is read from the axis
    v = rel["Weather"][0]
    xb = 3 - 1.5 * (width + gap)
    ax.annotate(f"+{v:.1f}%: the guard fell back to a\nweak uniform average (Weather, H=96)",
                xy=(xb - width / 2, v - 0.6), xytext=(2.48, v - 1.6), ha="right", va="center", fontsize=8,
                color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.axhline(0, color=INK2, lw=0.8, zorder=4)
    ax.set_xlim(-0.6, 3.6); ax.set_ylim(-7.6, 12.5); ax.set_xticks([])
    ax.set_ylabel("Test MSE change vs. PatchTST/42 (%)", fontsize=9, color=INK2)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID); ax.tick_params(axis="y", colors=MUTED, labelsize=8, length=0)
    ax.set_title("HAOS vs. PatchTST/42, every test window, mean of 3 seed-matched runs", loc="left",
                 fontsize=11, color=INK, pad=22)
    ax.text(0, 1.035, "Bars below zero: HAOS is more accurate. Numbers under the bars are the forecast horizon H.",
            transform=ax.transAxes, fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "hero.png"), facecolor=SURFACE)
    plt.close(fig)
    return rel


def paper_figures():
    for name in ("shift", "relative", "lead_time"):
        doc = pymupdf.open(os.path.join(ROOT, "outputs", "figures", f"{name}.pdf"))
        doc[0].get_pixmap(dpi=170).save(os.path.join(OUT, f"{name}.png"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for ds, r in hero().items():
        print(ds, " ".join(f"{x:+.1f}" for x in r))
    paper_figures()
    print("README figures written to docs/figures")
