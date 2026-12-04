#!/usr/bin/env python
"""Job set 'today' (17 jobs), written Thu 3 Dec 2026. Usage: python runner/make_today.py -> jobs/today.csv
 1. Held-out tau_m arms to test the empirical relation: tau150, tau700, seeds 0-4, phase 'arch', thresholds 0.8/0.9 (10 jobs).
    Predictions are fixed in results/prediction_heldout.txt BEFORE these runs.
 2. Threshold sensitivity at tau 800 ps: p0.88_tau800 (theta+ 0.88, theta- 0.9) seeds 0-4 (5 jobs) and p0.96_tau800 seeds 3-4 (2 jobs;
    seeds 0-2 already exist from sat2). Baseline 0.8/0.9 at 800 ps = explore tau800 seeds 0-4. Phase 'sat'.
Seed-major order so partial results stay balanced."""
import csv
from pathlib import Path
JOBS = Path(__file__).resolve().parent.parent / "jobs"
HEAD = ["phase", "arm", "seed", "tau_ps", "theta_pos", "theta_neg", "lr", "epochs", "shuffle_labels"]
def row(phase, arm, seed, tau, tp=0.8, tn=0.9):
    return dict(phase=phase, arm=arm, seed=seed, tau_ps=tau, theta_pos=tp, theta_neg=tn, lr=1e-3, epochs=10, shuffle_labels=0)
rows = []
for s in range(5):
    rows += [row("arch", "tau150", s, 150), row("arch", "tau700", s, 700), row("sat", "p0.88_tau800", s, 800, tp=0.88)]
    if s >= 3: rows.append(row("sat", "p0.96_tau800", s, 800, tp=0.96))
JOBS.mkdir(exist_ok=True)
with open(JOBS / "today.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=HEAD); w.writeheader(); w.writerows(rows)
print(f"wrote {JOBS / 'today.csv'} ({len(rows)} jobs)")
