#!/usr/bin/env python
"""Firing rate of an UNTRAINED network as the thresholds are scaled (0.8*k, 0.9*k). Seconds, not hours.
Why: the saturation check (jobs/sat.csv) died at k=1.5 and 2.0 (zero spikes from the start, loss stuck at ln 10).
This finds where, between k=1 and k=1.5, the network goes silent, so the next job set can use thresholds that still train.
    python runner\\probe_init.py            (writes results/probe_init.txt)
"""
import sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from core_loader import load_core          # noqa: E402
from data import load_mnist                # noqa: E402

torch.set_num_threads(2)
core = load_core(str(ROOT / "upstream" / "mtj" / "ternary_mtj" / "thmtj.py"))
d = load_mnist(str(ROOT / "data")); x = d["xtr"][:500]
KS = [0.5, 0.75, 0.9, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5]
lines = [f"{'k':>5} {'theta+':>6} {'theta-':>6} | {'L1 fire':>8} {'L2 fire':>8} {'out fire':>8}   (mean over seeds 0-2, tau 503.8 ps, 500 train images, untrained)"]
for k in KS:
    r = []
    for seed in (0, 1, 2):
        core.THRESHOLD, core.NEG_THRESHOLD, core.TAU_LEAK_PS = 0.8 * k, 0.9 * k, 503.8
        torch.manual_seed(seed)
        m = core.HardMTJSpikingMLP(num_steps=25); m.eval()
        with torch.no_grad():
            s1, s2, s3 = m(x, return_all=True)[:3]
        r.append([s.abs().mean().item() for s in (s1, s2, s3)])
    a = [sum(v[i] for v in r) / 3 for i in range(3)]
    lines.append(f"{k:5.2f} {0.8*k:6.3f} {0.9*k:6.3f} | {a[0]:8.3f} {a[1]:8.3f} {a[2]:8.3f}")
out = "\n".join(lines); print(out)
(ROOT / "results").mkdir(exist_ok=True); (ROOT / "results" / "probe_init.txt").write_text(out + "\n")
