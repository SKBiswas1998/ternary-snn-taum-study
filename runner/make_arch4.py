#!/usr/bin/env python
"""Experiment 4: neuron count. Usage: python runner/make_arch4.py -> jobs/arch4.csv (30 jobs)
Hidden sizes 64/32, 32/16, 16/8 (default 128/64 already done: explore tau503.8 and tau2000, seeds 0-4) x tau_m 503.8 and 2000 ps x seeds 0-4.
Thresholds 0.8/0.9, 10 epochs, seed-major so each finished seed is a complete paired set."""
import csv
from pathlib import Path
JOBS = Path(__file__).resolve().parent.parent / "jobs"
HEAD = ["phase", "arm", "seed", "tau_ps", "theta_pos", "theta_neg", "lr", "epochs", "shuffle_labels", "tau_layers", "hidden"]
rows = [dict(phase="arch", arm=f"h{h.replace(',', '-')}_tau{t:g}", seed=s, tau_ps=t, theta_pos=0.8, theta_neg=0.9, lr=1e-3, epochs=10, shuffle_labels=0, tau_layers="", hidden=h)
        for s in range(5) for h in ("64,32", "32,16", "16,8") for t in (503.8, 2000)]
JOBS.mkdir(exist_ok=True)
with open(JOBS / "arch4.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=HEAD); w.writeheader(); w.writerows(rows)
print(f"wrote {JOBS / 'arch4.csv'} ({len(rows)} jobs)")
