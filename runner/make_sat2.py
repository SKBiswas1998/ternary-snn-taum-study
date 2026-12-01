#!/usr/bin/env python
"""Job set sat2 (saturation check, second attempt). Usage: python runner/make_sat2.py  -> jobs/sat2.csv (18 jobs)
Stays inside the trainable window: the membrane potential is clamped at +-0.999, so thresholds >= 1.0 never fire.
  k1.1  = both thresholds x1.1 (0.88 / 0.99), ternary kept
  p0.96 = positive threshold raised only (0.96 / 0.9)
tau 503.8, 800, 2000 ps; seeds 0-2, seed-major; phase 'sat'."""
import csv
from pathlib import Path
JOBS = Path(__file__).resolve().parent.parent / "jobs"
HEAD = ["phase", "arm", "seed", "tau_ps", "theta_pos", "theta_neg", "lr", "epochs", "shuffle_labels"]
rows = [dict(phase="sat", arm=f"{n}_tau{t}", seed=s, tau_ps=t, theta_pos=tp, theta_neg=tn, lr=1e-3, epochs=10, shuffle_labels=0)
        for s in range(3) for n, tp, tn in (("k1.1", 0.88, 0.99), ("p0.96", 0.96, 0.9)) for t in (503.8, 800, 2000)]
JOBS.mkdir(exist_ok=True)
with open(JOBS / "sat2.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=HEAD); w.writeheader(); w.writerows(rows)
print(f"wrote {JOBS / 'sat2.csv'} ({len(rows)} jobs)")
