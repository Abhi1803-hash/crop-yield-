"""Fig. 3: per-crop fidelity and stability, standard LIME -> RG-LIME (dumbbell with IQR)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
res = pd.read_csv("framework_explanations.csv")
CROPS = ["Rice", "Wheat", "Maize", "Sugarcane", "Groundnut", "Potato", "Cotton(lint)", "Gram"]
NAVY, TEAL, GREY, RED, GOLD = "#1D3557", "#2A9D8F", "#8D99AE", "#C1121F", "#E9C46A"
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0})
rows = CROPS + ["All"]
y = np.arange(len(rows)); y = np.where(y == len(CROPS), y + 0.4, y)
fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.75), sharey=True)
for ax, metric, xl, thr in [(axs[0], "fidelity", r"Local fidelity $\bar{F}$", 0.25), (axs[1], "stability", r"Stability $J$", 0.8)]:
    ax.axvspan(thr, 1.05, color=GOLD, alpha=0.18, lw=0)
    ax.axvline(thr, color=RED, ls=(0, (3, 2)), lw=0.8)
    for k, c in enumerate(rows):
        sel = res if c == "All" else res[res.crop == c]
        q = {m: sel[sel.method == m][metric].quantile([.25, .5, .75]).values for m in ["standard", "rg"]}
        yy = y[k]
        for m, col, dy in [("standard", GREY, 0.16), ("rg", TEAL, -0.16)]:
            ax.plot([q[m][0], q[m][2]], [yy + dy] * 2, color=col, lw=1.6, alpha=0.55, solid_capstyle="round", zorder=2)
        a, b = q["standard"][1], q["rg"][1]
        ax.add_patch(FancyArrowPatch((a, yy + 0.16), (b, yy - 0.16), arrowstyle="-|>", mutation_scale=6, lw=0.7,
                                     color=NAVY, shrinkA=3, shrinkB=3.5, zorder=3))
        ax.scatter([a], [yy + 0.16], s=16, color=GREY, edgecolor="white", lw=0.5, zorder=4)
        ax.scatter([b], [yy - 0.16], s=22 if c != "All" else 30, color=TEAL if c != "All" else NAVY,
                   marker="o" if c != "All" else "D", edgecolor="white", lw=0.5, zorder=4)
    ax.set_xlim(-0.03, 1.05); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "", "0.5", "", "1"])
    ax.set_xlabel(xl); ax.spines[["top", "right", "left"]].set_visible(False)
    ax.axhline(len(CROPS) - 0.2 + 0.2, color=GREY, lw=0.5)
axs[0].set_yticks(y); axs[0].set_yticklabels([c.replace("(lint)", "") for c in CROPS] + [r"$\mathbf{All}$"])
axs[0].set_ylim(y[-1] + 0.7, -0.6)
h = [plt.Line2D([], [], marker="o", ls="", color=GREY, ms=4, label="Standard LIME"),
     plt.Line2D([], [], marker="o", ls="", color=TEAL, ms=4.5, label="RG-LIME"),
     plt.Rectangle((0, 0), 1, 1, color=GOLD, alpha=0.35, label="Passes gate")]
fig.legend(handles=h, frameon=False, fontsize=6.8, loc="upper center", ncol=3, bbox_to_anchor=(0.6, 1.01), handletextpad=0.3, columnspacing=1.0)
fig.subplots_adjust(left=0.21, right=0.98, bottom=0.15, top=0.91, wspace=0.1)
fig.savefig("figures/fig_fid_stab.pdf"); fig.savefig("figures/fig_fid_stab.png", dpi=300)
