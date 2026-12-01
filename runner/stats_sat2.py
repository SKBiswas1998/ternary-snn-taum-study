#!/usr/bin/env python
"""Saturation check 2: do the tau_m effect and the plateau change when firing is lower?
Usage: python runner/stats_sat2.py ledger/runs   (baseline = explore__tau{503.8,800,2000}__s0-2, thresholds 0.8/0.9)"""
import glob, json, os, sys
import numpy as np
from scipy import stats
R = sys.argv[1] if len(sys.argv) > 1 else "ledger/runs"
TAUS = [503.8, 800, 2000]; SEEDS = range(3)
SET = [("base", "0.8/0.9"), ("k1.1", "0.88/0.99"), ("p0.96", "0.96/0.9")]
def load(n, t, s):
    pat = f"explore__tau{t:g}__s{s}__*.json" if n == "base" else f"sat__{n}_tau{t:g}__s{s}__*.json"
    f = glob.glob(os.path.join(R, pat)); assert len(f) == 1, (pat, f)
    d = json.load(open(f[0])); assert d["status"] == "ok", pat
    st = d["stats"]
    return dict(val=d["final_val"], tr=d["train_acc"][-1], fr1=st["fr1"], fr2=st["fr2"], fr3=st["fr3"], neg1=st["neg1"], neg3=st["neg3"],
                last3=np.mean([v for _, v in d["val_acc"][-3:]]))
D = {(n, t, s): load(n, t, s) for n, _ in SET for t in TAUS for s in SEEDS}
def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n); return m, m - h, m + h
P = print
P("SATURATION CHECK 2 (validation, final epoch, seeds 0-2). base = sweep thresholds; k1.1 = both x1.1; p0.96 = positive threshold raised only.\n")
P(f"{'setting':>6} {'thr+/-':>10} {'tau':>6} | {'val':>6} {'sd':>5} {'last3':>6} | {'L1 fire':>7} {'L2 fire':>7} {'out fire':>8} {'L1 neg':>6} {'out neg':>7} | {'tr-val':>6} | per-seed val")
for n, th in SET:
    for t in TAUS:
        v = [D[n, t, s]["val"] for s in SEEDS]; g = lambda k: np.mean([D[n, t, s][k] for s in SEEDS])
        P(f"{n:>6} {th:>10} {t:>6g} | {np.mean(v):6.2f} {np.std(v, ddof=1):5.2f} {g('last3'):6.2f} | {g('fr1'):7.3f} {g('fr2'):7.3f} {g('fr3'):8.3f} {g('neg1'):6.3f} {g('neg3'):7.3f} | {g('tr') - np.mean(v):+6.2f} | " + " ".join("%.2f" % x for x in v))
P("\nPAIRED GAIN OVER tau 503.8 ps within each setting (same seed), pp: mean [95% t CI, n=3], per-seed")
for n, _ in SET:
    for t in (800, 2000):
        d = np.array([D[n, t, s]["val"] - D[n, 503.8, s]["val"] for s in SEEDS]); m, lo, hi = ci(d)
        P(f"  {n:>5} {t:>5g} vs 503.8: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  per seed {' '.join('%+.2f' % x for x in d)}")
P("\nPAIRED EFFECT OF THE THRESHOLD CHANGE vs base (same seed, same tau), pp: mean [95% CI]")
for n in ("k1.1", "p0.96"):
    for t in TAUS:
        d = np.array([D[n, t, s]["val"] - D["base", t, s]["val"] for s in SEEDS]); m, lo, hi = ci(d)
        P(f"  {n:>5} tau {t:>6g}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  per seed {' '.join('%+.2f' % x for x in d)}")
P("\nSPREAD ACROSS tau (max-min of arm means, pp)")
for n, _ in SET:
    m = [np.mean([D[n, t, s]["val"] for s in SEEDS]) for t in TAUS]; P(f"  {n:>5}: {max(m) - min(m):.2f}   arm means {', '.join('%.2f' % x for x in m)}")
