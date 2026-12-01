#!/usr/bin/env python
"""Saturation check: does the tau_m effect and layer-1 firing change when both thresholds are scaled?
Usage: python runner/stats_sat.py ledger/runs   (reads explore__tau{503.8,800,2000}__s0-4 as the x1.0 baseline and sat__* as x1.5/x2.0)
"""
import glob, json, os, sys
import numpy as np
from scipy import stats
R = sys.argv[1] if len(sys.argv) > 1 else "ledger/runs"
TAUS = [503.8, 800, 2000]; KS = [1.0, 1.5, 2.0]; SEEDS = range(5)
def load(k, t, s):
    pat = f"explore__tau{t:g}__s{s}__*.json" if k == 1.0 else f"sat__x{k:.1f}_tau{t:g}__s{s}__*.json"
    f = glob.glob(os.path.join(R, pat)); assert len(f) == 1, (pat, f)
    d = json.load(open(f[0])); assert d["status"] == "ok", pat
    st = d["stats"]; return dict(val=d["final_val"], tr=d["train_acc"][-1], fr1=st["fr1"], fr2=st["fr2"], fr3=st["fr3"], neg3=st["neg3"], curve=[v for _, v in d["val_acc"]])
D = {(k, t, s): load(k, t, s) for k in KS for t in TAUS for s in SEEDS}
def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n); return m, m - h, m + h
P = lambda *a: print(*a)
P("SATURATION CHECK (validation, final epoch, 5 seeds per cell, seeds 0-4). x1.0 = thresholds 0.8/0.9 (the sweep); x1.5 = 1.2/1.35; x2.0 = 1.6/1.8.\n")
P(f"{'scale':>5} {'tau':>7} | {'val mean':>8} {'sd':>5} | {'L1 fire':>7} {'L2 fire':>7} {'out fire':>8} {'out neg':>7} | {'train-val':>9}")
for k in KS:
    for t in TAUS:
        v = [D[k, t, s]["val"] for s in SEEDS]
        g = lambda key: np.mean([D[k, t, s][key] for s in SEEDS])
        P(f"{k:>5.1f} {t:>7g} | {np.mean(v):8.2f} {np.std(v, ddof=1):5.2f} | {g('fr1'):7.3f} {g('fr2'):7.3f} {g('fr3'):8.3f} {g('neg3'):7.3f} | {g('tr') - np.mean(v):+9.2f}")
P("\nPAIRED GAIN OVER tau 503.8 ps (same seed, same threshold scale): mean pp [95% t CI], seeds above 0")
for k in KS:
    for t in (800, 2000):
        d = np.array([D[k, t, s]["val"] - D[k, 503.8, s]["val"] for s in SEEDS]); m, lo, hi = ci(d)
        P(f"  x{k:.1f}  {t:>5g} vs 503.8: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]   {(d > 0).sum()}/5 seeds above")
P("\nPAIRED EFFECT OF THE THRESHOLD SCALE (same seed, same tau): mean pp vs x1.0 [95% CI]")
for k in (1.5, 2.0):
    for t in TAUS:
        d = np.array([D[k, t, s]["val"] - D[1.0, t, s]["val"] for s in SEEDS]); m, lo, hi = ci(d)
        P(f"  x{k:.1f} tau {t:>6g}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
P("\nSPREAD ACROSS tau (max - min of arm means) per scale, pp")
for k in KS:
    m = [np.mean([D[k, t, s]["val"] for s in SEEDS]) for t in TAUS]; P(f"  x{k:.1f}: {max(m) - min(m):.2f}   arm means {', '.join('%.2f' % x for x in m)}")
P("\nLAYER-1 FIRING by seed (should be near 0.93 at x1.0): per-arm range")
for k in KS:
    f = [D[k, t, s]["fr1"] for t in TAUS for s in SEEDS]; P(f"  x{k:.1f}: min {min(f):.3f} max {max(f):.3f}")
