#!/usr/bin/env python
"""Results of jobs/today.csv. (1) held-out tau 150/700 vs the pre-registered predictions (results/prediction_heldout.txt);
(2) threshold sensitivity at tau 800 ps: theta+ 0.8 (explore tau800), 0.88, 0.96, theta- 0.9; seeds 0-4. Usage: python runner/stats_today.py ledger/runs"""
import glob, json, os, sys
import numpy as np
from scipy import stats
R = sys.argv[1] if len(sys.argv) > 1 else "ledger/runs"; S = range(5)
def run(pre, s):
    f = glob.glob(os.path.join(R, f"{pre}__s{s}__*.json")); assert len(f) == 1, (pre, s); d = json.load(open(f[0])); assert d["status"] == "ok"; return d
def vals(pre): return np.array([run(pre, s)["final_val"] for s in S])
def ci(x): x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return m, m - h, m + h
P = print
P("1. HELD-OUT TAU ARMS vs PRE-REGISTERED PREDICTION (pass rule: 5-seed mean within +-0.5 pp at both arms)\n")
pred = {150: (93.50, 93.25, 93.76), 700: (95.30, 95.24, 95.37)}; ok = True
for t in (150, 700):
    v = vals(f"arch__tau{t}"); m, lo, hi = ci(v); pr = pred[t]; miss = m - pr[0]; hit = abs(miss) <= 0.5; ok &= hit
    P(f"  tau {t:>3} ps: observed {m:.2f} [{lo:.2f}, {hi:.2f}] sd {v.std(ddof=1):.2f}   predicted {pr[0]:.2f}   miss {miss:+.2f}   {'PASS' if hit else 'MISS'}   seeds " + " ".join("%.2f" % x for x in v))
P(f"  OVERALL: {'PASS' if ok else 'MISS'} on the pre-registered rule")
P("  neighbours for context (5-seed means): 100 ps 92.49, 200 ps 94.19, 503.8 ps 95.02, 800 ps 95.53 (seeds 0-4)")
P("\n2. THRESHOLD SENSITIVITY at tau 800 ps (theta- 0.9), final-epoch validation, seeds 0-4")
arms = [("0.80", "explore__tau800"), ("0.88", "sat__p0.88_tau800"), ("0.96", "sat__p0.96_tau800")]
V = {n: vals(p) for n, p in arms}
for n, p in arms:
    v = V[n]; m, lo, hi = ci(v); fr = np.mean([run(p, s)["stats"]["fr1"] for s in S]); P(f"  theta+ {n}: {m:.2f} [{lo:.2f}, {hi:.2f}] sd {v.std(ddof=1):.2f}  layer-1 firing {fr:.3f}  seeds " + " ".join("%.2f" % x for x in v))
flips = np.array([[1 if (i >> k) & 1 else -1 for k in range(5)] for i in range(32)])
P("  paired differences (same seed):")
for a, b in (("0.88", "0.80"), ("0.96", "0.80"), ("0.96", "0.88")):
    d = V[a] - V[b]; m, lo, hi = ci(d); t, p = stats.ttest_1samp(d, 0); pm = (np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12).mean()
    P(f"    {a} minus {b}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  t-p {p:.3f}  perm-p {pm:.3f}  {int((d > 0).sum())}/5 above")
P("  Smallest exact sign-flip p with 5 seeds is 0.0625; two comparisons, no correction.")
