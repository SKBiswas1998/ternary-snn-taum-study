#!/usr/bin/env python
"""Experiment 1: layer hierarchy. Usage: python runner/make_arch1.py -> jobs/arch1.csv (10 jobs)
Arms (tau_m in ps for layer 1 / layer 2 / output): up = 503.8/1200/5000, down = 5000/1200/503.8, seeds 0-4, seed-major.
Compare against the existing uniform arms (explore tau503.8 and tau5000, seeds 0-4), thresholds 0.8/0.9, 10 epochs."""
import csv
from pathlib import Path
JOBS = Path(__file__).resolve().parent.parent / "jobs"
HEAD = ["phase", "arm", "seed", "tau_ps", "theta_pos", "theta_neg", "lr", "epochs", "shuffle_labels", "tau_layers"]
ARMS = (("up", "503.8,1200,5000"), ("down", "5000,1200,503.8"))
rows = [dict(phase="arch", arm=f"{n}", seed=s, tau_ps=503.8, theta_pos=0.8, theta_neg=0.9, lr=1e-3, epochs=10, shuffle_labels=0, tau_layers=tl)
        for s in range(5) for n, tl in ARMS]
JOBS.mkdir(exist_ok=True)
with open(JOBS / "arch1.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=HEAD); w.writeheader(); w.writerows(rows)
print(f"wrote {JOBS / 'arch1.csv'} ({len(rows)} jobs)")
