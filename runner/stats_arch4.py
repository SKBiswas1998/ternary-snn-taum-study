#!/usr/bin/env python
"""Experiment 4, neuron count: hidden sizes 128/64 (upstream), 64/32, 32/16, 16/8 at tau_m 503.8 and 2000 ps, seeds 0-4.
Usage: python runner/stats_arch4.py ledger/runs   (128/64 arms = explore tau503.8 / tau2000, seeds 0-4; same seeds, thresholds 0.8/0.9)"""
import glob, json, os, sys
import numpy as np
from scipy import stats
R = sys.argv[1] if len(sys.argv) > 1 else "ledger/runs"; SEEDS = range(5)
SIZES = [("128-64", 192, 784*128+128+128*64+64+64*10+10), ("64-32", 96, 52650), ("32-16", 48, 25818), ("16-8", 24, 12786)]
def path(size, tau, s):
    pre = f"explore__tau{tau}" if size == "128-64" else f"arch__h{size}_tau{tau}"
    f = glob.glob(os.path.join(R, f"{pre}__s{s}__*.json")); assert len(f) == 1, (pre, s, f)
    d = json.load(open(f[0])); assert d["status"] == "ok"; return d
def load(size, tau, s):
    d = path(size, tau, s); st = d["stats"]
    return dict(val=d["final_val"], tr=d["train_acc"][-1], fr1=st["fr1"], fr2=st["fr2"], fr3=st["fr3"], hid=d["params"].get("hidden"))
TAUS = ["503.8", "2000"]
D = {(sz, t, s): load(sz, t, s) for sz, _, _ in SIZES for t in TAUS for s in SEEDS}
for sz, _, _ in SIZES[1:]:
    assert D[sz, "503.8", 0]["hid"] is not None, "hidden not recorded"
def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n); return m, m - h, m + h
P = print
P("EXPERIMENT 4: NEURON COUNT (validation, final epoch, seeds 0-4, thresholds 0.8/0.9)\n")
P(f"{'hidden':<8}{'neurons':>8}{'params':>9} | {'tau':>6} {'val':>6} {'sd':>5} {'train-val':>9} {'L1 fire':>7} {'L2 fire':>7} | per-seed val")
for sz, nn, npar in SIZES:
    for t in TAUS:
        v = [D[sz, t, s]["val"] for s in SEEDS]; g = lambda k: np.mean([D[sz, t, s][k] for s in SEEDS])
        P(f"{sz:<8}{nn:>8}{npar:>9} | {t:>6} {np.mean(v):6.2f} {np.std(v, ddof=1):5.2f} {g('tr') - np.mean(v):+9.2f} {g('fr1'):7.3f} {g('fr2'):7.3f} | " + " ".join("%.2f" % x for x in v))
flips = np.array([[1 if (i >> k) & 1 else -1 for k in range(5)] for i in range(32)])
def paired(a, b, label):
    d = np.array([D[(*a, s)]["val"] - D[(*b, s)]["val"] for s in SEEDS]); m, lo, hi = ci(d); t, p = stats.ttest_1samp(d, 0)
    pm = (np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12).mean()
    P(f"  {label:<48} {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  t-p {p:.3f}  perm-p {pm:.3f}  {int((d > 0).sum())}/5 above")
P("\nA. EFFECT OF tau_m 2000 vs 503.8 AT EACH SIZE (pp, same seed)")
for sz, _, _ in SIZES: paired((sz, "2000"), (sz, "503.8"), f"{sz}: tau 2000 minus 503.8")
P("\nB. COST OF SHRINKING vs the 128-64 network at the SAME tau")
for t in TAUS:
    for sz, _, _ in SIZES[1:]: paired((sz, t), ("128-64", t), f"{sz} minus 128-64 at tau {t}")
P("\nC. DOES A LONGER tau_m BUY BACK NEURONS?  (small net at 2000 ps vs the 128-64 reference at 503.8 ps)")
for sz, _, _ in SIZES[1:]: paired((sz, "2000"), ("128-64", "503.8"), f"{sz} @2000 minus 128-64 @503.8")
P("\nD. SMALL NET AT 2000 vs 128-64 AT 2000 (is the tau benefit enough to match the same-tau big net?)")
for sz, _, _ in SIZES[1:]: paired((sz, "2000"), ("128-64", "2000"), f"{sz} @2000 minus 128-64 @2000")
P("\nReading guide: pooled seed sd about 0.3 pp; with 5 seeds the smallest exact sign-flip p is 0.0625 and only differences of about 0.4 pp or more are detectable.")
