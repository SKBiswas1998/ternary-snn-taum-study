"""Figure 8: accuracy against hidden-neuron count at tau_m 503.8 and 2000 ps.  Usage: python runner/plot_arch4.py ledger/runs figures"""
import glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = sys.argv[1] if len(sys.argv) > 1 else "ledger/runs"; OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"; os.makedirs(OUT, exist_ok=True)
SIZES = [("128-64", 192), ("64-32", 96), ("32-16", 48), ("16-8", 24)]
def vals(sz, tau):
    pre = f"explore__tau{tau}" if sz == "128-64" else f"arch__h{sz}_tau{tau}"
    return np.array([json.load(open(f))["final_val"] for f in sorted(glob.glob(os.path.join(R, f"{pre}__s[0-4]__*.json")))])
INK, MUTED, BLUE, ORANGE = "#1f2933", "#6b7280", "#0b5fa5", "#e8590c"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
fig, ax = plt.subplots(figsize=(9, 5.6)); rng = np.random.RandomState(1)
for tau, col, dx in (("503.8", BLUE, 0.97), ("2000", ORANGE, 1.03)):
    xs = np.array([n for _, n in SIZES]); V = [vals(s, tau) for s, _ in SIZES]; m = np.array([v.mean() for v in V])
    for x, v in zip(xs, V): ax.scatter(x * dx * np.exp(rng.uniform(-.015, .015, len(v))), v, s=16, color=col, alpha=.4, zorder=2)
    ax.plot(xs * dx, m, "-o", color=col, lw=2.2, ms=8, mec="white", mew=1.2, zorder=3, label=f"tau_m = {tau} ps (mean of 5 seeds)")
ax.set_xscale("log"); ax.set_xticks([n for _, n in SIZES]); ax.set_xticklabels([f"{n}\n({s})" for s, n in SIZES]); ax.minorticks_off()
ax.set_xlabel("hidden neurons (layer sizes)"); ax.set_ylabel("validation accuracy (%)"); ax.set_ylim(88.5, 97)
ax.axhline(vals("128-64", "503.8").mean(), color=MUTED, ls=":", lw=1.2); ax.text(25, vals("128-64", "503.8").mean() + .12, "128-64 reference, 503.8 ps", fontsize=9.5, color=MUTED)
ax.set_title("Half the neurons: no detectable loss. A quarter: 0.3-1.5 pp. An eighth: 3.5 pp", loc="left", fontsize=11.5, fontweight="bold")
ax.legend(frameon=False, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, -0.07, "Exploratory, validation, final epoch, fixed tau_m per arm, thresholds 0.8/0.9.", fontsize=8.5, color=MUTED)
fig.savefig(os.path.join(OUT, "fig8_neuron_count.png"), dpi=170, bbox_inches="tight")
