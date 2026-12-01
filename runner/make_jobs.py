#!/usr/bin/env python
"""Generate job CSVs. Reserved seed ranges (never reuse across purposes):
   explore 0-4 (+5-11 for the 'more' extension) | G0 0-4 | G3 100-109 | tune 200-201 | confirm: CSPRNG draw at freeze (not here).
Usage: python runner/make_jobs.py g0|g2|g3|explore|ext|more|sat
"""
import csv
import sys
from pathlib import Path

JOBS = Path(__file__).resolve().parent.parent / "jobs"
HEAD = ["phase", "arm", "seed", "tau_ps", "theta_pos", "theta_neg", "lr", "epochs", "shuffle_labels"]
TAUS = [50, 100, 200, 350, 503.8, 800, 1200]


def write(name, rows):
    JOBS.mkdir(exist_ok=True)
    p = JOBS / f"{name}.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEAD)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {p} ({len(rows)} jobs)")


def row(phase, arm, seed, tau=503.8, tp=0.8, tn=0.9, lr=1e-3, ep=10, sh=0):
    return dict(phase=phase, arm=arm, seed=seed, tau_ps=tau, theta_pos=tp, theta_neg=tn, lr=lr, epochs=ep, shuffle_labels=sh)


what = sys.argv[1] if len(sys.argv) > 1 else ""
if what == "g0":      # replication: committed build (theta_neg=1.6) vs README build (0.9), 5 seeds each
    write("g0", [row("G0", b, s, tn=tn) for b, tn in (("committed", 1.6), ("readme", 0.9)) for s in range(5)])
elif what == "g2":    # negative control: shuffled train labels, 3 tau arms x 2 seeds
    write("g2", [row("G2", f"shuf_tau{t}", s, tau=t, sh=1) for t in (50, 503.8, 1200) for s in range(2)])
elif what == "g3":    # seed noise on the reference arm
    write("g3", [row("G3", "ref", s) for s in range(100, 110)])
elif what == "ext":   # v0.2 extension arms (H6 window test): tau beyond the 2.5 ns window, README build
    write("ext", [row("explore", f"tau{t}", s, tau=t) for t in (2000, 3000, 5000) for s in range(5)])
elif what == "more":  # exploratory extension: seeds 5-11 on the arms that decide the knee/plateau; seed-major so every finished seed is a complete paired set
    write("more", [row("explore", f"tau{t}", s, tau=t) for s in range(5, 12) for t in (350, 503.8, 800, 2000)])
elif what == "sat":   # saturation check: scale BOTH thresholds (0.8/0.9 x k) to lower the layer-1 firing rate; seed-major, own phase 'sat' so sweep figures/stats never see it
    write("sat", [row("sat", f"x{k}_tau{t}", s, tau=t, tp=round(0.8 * k, 3), tn=round(0.9 * k, 3))
                  for s in range(5) for k in (1.5, 2.0) for t in (503.8, 800, 2000)])
elif what == "explore":
    write("explore", [row("explore", f"tau{t}", s, tau=t) for t in TAUS for s in range(5)])
else:
    sys.exit(__doc__)
