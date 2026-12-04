"""Empirical dependence of accuracy on tau_m: fit, derived thresholds, figure 7.
Usage: python runner/plot_fit.py ledger/runs figures      (writes figures/fig7_empirical_fit.png and results/fit_derived.txt)
Model: acc = A - B*(dt/tau)^p, dt = 100 ps, fitted to the 10 sweep arm means (weighted by 1/SEM^2, SD floor 0.15 pp).
Exploratory description of the sweep, not a physical law."""
import json, glob, sys, os
import numpy as np
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = sys.argv[1] if len(sys.argv) > 1 else "ledger/runs"; OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(OUT, exist_ok=True); os.makedirs("results", exist_ok=True)
DT = 100.0; taus = np.array([50, 100, 200, 350, 503.8, 800, 1200, 2000, 3000, 5000.])
f = lambda t, A, B, p: A - B * (DT / t) ** p
vals = [np.array([json.load(open(x))["final_val"] for x in sorted(glob.glob(os.path.join(R, "explore__tau%g__s*" % t)))]) for t in taus]
m = np.array([v.mean() for v in vals]); n = np.array([len(v) for v in vals])
sem = np.maximum([v.std(ddof=1) for v in vals], 0.15) / np.sqrt(n)
fit = lambda mm: curve_fit(f, taus, mm, p0=[95.5, 4, 1.5], sigma=sem, absolute_sigma=True, maxfev=20000)[0]
P = fit(m); A, B, p = P
def tau_for(deficit, P):          # smallest tau whose modelled deficit from the plateau is <= deficit
    A_, B_, p_ = P; return DT / (deficit / B_) ** (1 / p_)
rng = np.random.RandomState(7); boots = []
for _ in range(2000):
    mb = np.array([rng.choice(v, len(v)).mean() for v in vals])
    try: boots.append(fit(mb))
    except Exception: pass
boots = np.array(boots)
grid = np.logspace(np.log10(50), np.log10(5000), 200)
band = np.array([f(grid, *q) for q in boots]); lo, hi = np.percentile(band, [2.5, 97.5], axis=0)
lines = ["Empirical fit acc = A - B*(dt/tau)^p, dt = 100 ps, 10 arm means (12 seeds on 350/503.8/800/2000, else 5)",
         "A = %.3f [%.3f, %.3f]   B = %.3f [%.3f, %.3f]   p = %.3f [%.3f, %.3f]" % (
             A, *np.percentile(boots[:, 0], [2.5, 97.5]), B, *np.percentile(boots[:, 1], [2.5, 97.5]), p, *np.percentile(boots[:, 2], [2.5, 97.5])),
         "", "Modelled deficit from the plateau, B*(dt/tau)^p, and residual (observed - model):"]
for t, mm in zip(taus, m): lines.append("  tau %7.1f ps  deficit %6.2f pp   model %6.2f   observed %6.2f   residual %+5.2f" % (t, B * (DT / t) ** p, f(t, *P), mm, mm - f(t, *P)))
lines += ["", "Time constant needed to stay within a given deficit of the plateau (95% bootstrap):"]
for d in (1.0, 0.5, 0.3, 0.1):
    tb = np.array([tau_for(d, q) for q in boots])
    lines.append("  within %.1f pp: tau >= %6.0f ps  [%6.0f, %6.0f]" % (d, tau_for(d, P), *np.percentile(tb, [2.5, 97.5])))
lines += ["", "Deficit at the 503.8 ps reference: %.2f pp [%.2f, %.2f]" % (B * (DT/503.8)**p, *np.percentile(boots[:, 1] * (DT/503.8) ** boots[:, 2], [2.5, 97.5]))]
open("results/fit_derived.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

INK, MUTED, BLUE, RED = "#1f2933", "#6b7280", "#0b5fa5", "#c1121f"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.5, 8), gridspec_kw=dict(height_ratios=[3, 1.2], hspace=0.12), sharex=True)
a1.fill_between(grid, lo, hi, color=BLUE, alpha=0.15, lw=0, label="95% bootstrap band")
a1.plot(grid, f(grid, *P), color=BLUE, lw=2.4, label="fit: %.2f - %.2f (100 ps / tau)^%.2f" % (A, B, p))
a1.axhline(A, color=MUTED, ls=":", lw=1.2); a1.text(55, A + 0.4, "plateau A = %.2f %%" % A, color=MUTED, fontsize=10)
for t, v in zip(taus, vals): a1.scatter([t] * len(v), v, s=14, color=BLUE, alpha=0.35, zorder=3)
a1.scatter(taus, m, s=70, color=RED, zorder=4, edgecolor="white", lw=1.2, label="arm mean")
HO = {t: np.array([json.load(open(x))["final_val"] for x in sorted(glob.glob(os.path.join(R, "arch__tau%d__s*" % t)))]) for t in (150, 700)}
if all(len(v) for v in HO.values()):
    a1.scatter(list(HO), [v.mean() for v in HO.values()], marker="D", s=110, facecolor="white", edgecolor=INK, lw=2.2, zorder=5, label="held-out arm mean (150, 700 ps)")
a1.axvline(503.8, color=MUTED, ls="--", lw=1); a1.text(520, 79.5, "reference 503.8 ps", color=MUTED, fontsize=10)
a1.set_ylim(74, 97.5); a1.set_ylabel("validation accuracy (%)"); a1.legend(loc="center right", frameon=False, fontsize=11)
a1.set_title("Accuracy follows (dt/tau_m)^1.6 down from a 95.5 % plateau", loc="left", fontsize=13, fontweight="bold")
res = m - f(taus, *P)
a2.axhline(0, color=MUTED, lw=1); a2.bar(range(len(taus)) if False else taus, res, width=taus * 0.18, color=[RED if abs(r) > 0.5 else BLUE for r in res])
a2.set_xscale("log"); a2.set_xticks(taus); a2.set_xticklabels(["%g" % t for t in taus], fontsize=9)
a2.set_ylabel("residual (pp)"); a2.set_xlabel("membrane time constant tau_m (ps, log scale)")
for ax in (a1, a2): ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.005, "Exploratory, validation, final epoch. 10 arms, 5 seeds each (12 for 350/503.8/800/2000 ps). A description of this sweep, not a physical law; do not extrapolate outside 100 ps - 5 ns.", fontsize=8, color=MUTED)
fig.savefig(os.path.join(OUT, "fig7_empirical_fit.png"), dpi=170, bbox_inches="tight")
