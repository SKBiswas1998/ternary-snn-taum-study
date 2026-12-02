#!/usr/bin/env python
"""Experiment 1, layer hierarchy: tau_m per layer (up = 503.8/1200/5000, down = 5000/1200/503.8) vs uniform arms.
Usage: python runner/stats_arch1.py ledger/runs   (uniform arms = explore tau503.8, tau1200, tau5000, seeds 0-4; same seeds, same thresholds)"""
import glob, json, os, sys
import numpy as np
from scipy import stats
R = sys.argv[1] if len(sys.argv) > 1 else "ledger/runs"; SEEDS = range(5)
ARMS = [("uniform 503.8", "explore__tau503.8"), ("uniform 1200", "explore__tau1200"), ("uniform 5000", "explore__tau5000"),
        ("up 503.8/1200/5000", "arch__up"), ("down 5000/1200/503.8", "arch__down")]
def load(prefix, s):
    f = glob.glob(os.path.join(R, f"{prefix}__s{s}__*.json")); assert len(f) == 1, (prefix, s, f)
    d = json.load(open(f[0])); assert d["status"] == "ok", f[0]; st = d["stats"]
    return dict(val=d["final_val"], last3=np.mean([v for _, v in d["val_acc"][-3:]]), tr=d["train_acc"][-1], fr1=st["fr1"], fr2=st["fr2"], fr3=st["fr3"], neg3=st["neg3"], tl=d["params"].get("tau_layers"))
D = {(n, s): load(p, s) for n, p in ARMS for s in SEEDS}
def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n); return m, m - h, m + h
P = print
P("EXPERIMENT 1: LAYER HIERARCHY OF tau_m (validation, final epoch, seeds 0-4, thresholds 0.8/0.9)\n")
P(f"{'arm':<22}| {'val':>6} {'sd':>5} {'last3':>6} | {'L1 fire':>7} {'L2 fire':>7} {'out fire':>8} {'out neg':>7} | {'tr-val':>6} | per-seed val")
for n, _ in ARMS:
    v = [D[n, s]["val"] for s in SEEDS]; g = lambda k: np.mean([D[n, s][k] for s in SEEDS])
    P(f"{n:<22}| {np.mean(v):6.2f} {np.std(v, ddof=1):5.2f} {g('last3'):6.2f} | {g('fr1'):7.3f} {g('fr2'):7.3f} {g('fr3'):8.3f} {g('neg3'):7.3f} | {g('tr') - np.mean(v):+6.2f} | " + " ".join("%.2f" % x for x in v))
assert D["up 503.8/1200/5000", 0]["tl"] == [503.8, 1200.0, 5000.0] and D["down 5000/1200/503.8", 0]["tl"] == [5000.0, 1200.0, 503.8], "tau_layers not recorded as expected"
def paired(a, b, label):
    d = np.array([D[a, s]["val"] - D[b, s]["val"] for s in SEEDS]); m, lo, hi = ci(d)
    t, p = stats.ttest_1samp(d, 0)
    # exact sign-flip permutation test (n=5 -> min p = 2/32)
    flips = np.array([[1 if (i >> k) & 1 else -1 for k in range(5)] for i in range(32)]); perm = np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12
    P(f"  {label:<34} {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  t-p {p:.3f}  perm-p {perm.mean():.3f}  {int((d > 0).sum())}/5 seeds above  per seed {' '.join('%+.2f' % x for x in d)}")
P("\nPAIRED DIFFERENCES (same seed), pp, mean [95% t CI]")
paired("up 503.8/1200/5000", "down 5000/1200/503.8", "up minus down")
paired("up 503.8/1200/5000", "uniform 503.8", "up minus uniform 503.8")
paired("down 5000/1200/503.8", "uniform 503.8", "down minus uniform 503.8")
paired("up 503.8/1200/5000", "uniform 1200", "up minus uniform 1200")
paired("down 5000/1200/503.8", "uniform 1200", "down minus uniform 1200")
paired("up 503.8/1200/5000", "uniform 5000", "up minus uniform 5000")
paired("down 5000/1200/503.8", "uniform 5000", "down minus uniform 5000")
P("\nReading guide: pooled seed sd is about 0.3 pp, so with 5 seeds only differences of about 0.4 pp or more are detectable.")
