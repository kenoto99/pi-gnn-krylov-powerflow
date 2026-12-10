"""Figures for Sections V-VI (IEEE Access, one column, Times New Roman).

Run from the figures folder:  python3 make_figs_optionB.py
Reads ../results/phase2_nose_scan.csv and ../results/phase2_oracle.csv,
writes fig_nose_scan.pdf/png and fig_oracle_bound.pdf/png next to this script.
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"],
                     "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
                     "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
                     "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42})
CASES = ["case1354pegase", "case2869pegase", "case9241pegase"]
LAB = {c: c[4:8] + "-bus" for c in CASES}
COL = {"case1354pegase": "#0072B2", "case2869pegase": "#E69F00", "case9241pegase": "#009E73"}
MK = {"case1354pegase": "o", "case2869pegase": "s", "case9241pegase": "^"}

# ---- nose scan
ns = pd.read_csv(RES / "phase2_nose_scan.csv"); ns["ipn"] = ns.inner / ns.newton
fr = sorted(ns.frac_of_max.unique()); xpos = {f: i for i, f in enumerate(fr)}
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for c in CASES:
    for s, ls, fill in [("gcrodr", "-", True), ("ilu_reuse", "--", False)]:
        d = ns[(ns.case == c) & (ns.solver == s)].sort_values("frac_of_max")
        ax.plot([xpos[f] for f in d.frac_of_max], d.ipn, ls=ls, color=COL[c], marker=MK[c], ms=4,
                mfc=COL[c] if fill else "white", lw=1.2)
ax.set_xticks(range(len(fr))); ax.set_xticklabels(["Base" if f == 0 else f"{f:g}" for f in fr])
ax.set_xlabel(r"Loading as a fraction of $\lambda_{\max}$"); ax.set_ylabel("Krylov iterations per Newton step")
h = [Line2D([], [], color=COL[c], marker=MK[c], ms=4, lw=1.2, label=LAB[c]) for c in CASES]
h += [Line2D([], [], color="0.3", ls="-", lw=1.2, label="GCRO-DR"),
      Line2D([], [], color="0.3", ls="--", lw=1.2, label="ILU-GMRES (reuse)")]
ax.legend(handles=h, loc="upper left", ncol=2, handlelength=2.2, columnspacing=1.0)
ax.set_ylim(0, 20); ax.margins(x=0.04)
fig.savefig(HERE / "fig_nose_scan.pdf"); fig.savefig(HERE / "fig_nose_scan.png")

# ---- oracle bound
o = pd.read_csv(RES / "phase2_oracle.csv")
o["k"] = o.method.str.extract(r"oracle_(\d+)", expand=False).astype(float).fillna(0)
o["net"] = o.inner_matvecs - o.k * o.newton_steps          # matvecs without the k seeding products
g = o[o.method == "gcrodr"].set_index(["case", "frac_of_max"])
o = o.join(g[["inner_matvecs", "krylov_ms"]].rename(columns=lambda c: "g_" + c), on=["case", "frac_of_max"])
o["free_red"] = 1 - (o.jacobian_ms + o.g_krylov_ms * o.net / o.g_inner_matvecs) / (o.jacobian_ms + o.g_krylov_ms)
groups = [(c, f) for c in CASES for f in [0.0, 0.9, 0.995]]
val = lambda m, col: np.array([o[(o.case == c) & (o.frac_of_max == f) & (o.method == m)][col].iloc[0] for c, f in groups])
x = np.arange(len(groups)); wb = 0.2; steps = val("gcrodr", "newton_steps")
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 4.5), sharex=True, gridspec_kw=dict(hspace=0.12))
a1.bar(x - 1.5 * wb, val("gcrodr", "inner_matvecs") / steps, wb, color="0.55", label="GCRO-DR")
a1.bar(x - 0.5 * wb, val("gcrodr_forced", "inner_matvecs") / steps, wb, color="white", edgecolor="0.35", hatch="....",
       lw=0.8, label="GCRO-DR, forced recycling")
a1.bar(x + 0.5 * wb, val("oracle_10", "inner_matvecs") / steps, wb, color="#D55E00", label=r"Oracle $k=10$, $AU$ computed")
a1.bar(x + 1.5 * wb, val("oracle_10", "net") / steps, wb, color="white", edgecolor="#D55E00", hatch="////", lw=0.8,
       label=r"Oracle $k=10$, $U$ and $AU$ free")
a1.set_ylabel("Matvecs per Newton step"); a1.legend(loc="upper left"); a1.set_ylim(0, 25)
for m, mk, dx in [("oracle_10", "o", -0.13), ("oracle_20", "D", 0.13)]:
    a2.plot(x + dx, 100 * val(m, "free_red"), marker=mk, ls="none", color="#D55E00",
            mfc="#D55E00" if m == "oracle_10" else "white", ms=4.5, label=r"$k=%s$" % m[-2:])
a2.axhline(20, color="0.4", lw=0.8, ls=":")
a2.text(-0.4, 18.5, "20% go threshold", ha="left", va="top", fontsize=7, color="0.3")
a2.axhline(0, color="0.2", lw=0.6)
a2.set_ylabel("Bound on time saving\nvs GCRO-DR (%)"); a2.set_ylim(-5, 50)
a2.legend(loc="lower right", title=r"$U$ and $AU$ free", title_fontsize=8, borderaxespad=0.2)
a2.set_xticks(x); a2.set_xticklabels(["Base" if f == 0 else f"{f:g}" for c, f in groups])
for i, c in enumerate(CASES):
    a2.text(3 * i + 1, -0.13, LAB[c], transform=a2.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    if i:
        for a in (a1, a2):
            a.axvline(3 * i - 0.5, color="0.85", lw=0.6, zorder=0)
a2.set_xlabel(r"Loading as a fraction of $\lambda_{\max}$", labelpad=15)
for a, l in [(a1, "a"), (a2, "b")]:
    a.text(-0.18, 1.02, l, transform=a.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.savefig(HERE / "fig_oracle_bound.pdf"); fig.savefig(HERE / "fig_oracle_bound.png")
print("saved figures in", HERE)
