#!/usr/bin/env python
"""Checks for the architecture options. Run: python runner\\selftest_arch.py"""
import sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from core_loader import load_core   # noqa: E402
from arch import apply_tau_layers   # noqa: E402

core = load_core(str(ROOT / "upstream" / "mtj" / "ternary_mtj" / "thmtj.py"))
core.THRESHOLD, core.NEG_THRESHOLD, core.TAU_LEAK_PS = 0.8, 0.9, 503.8
torch.manual_seed(0); base = core.HardMTJSpikingMLP(num_steps=25)
torch.manual_seed(0); m = core.HardMTJSpikingMLP(num_steps=25)
assert apply_tau_layers(m, "") is None and m.neuron1.tau_leak_ps == 503.8
assert apply_tau_layers(m, "503.8,1200,5000") == [503.8, 1200.0, 5000.0]
assert [m.neuron1.tau_leak_ps, m.neuron2.tau_leak_ps, m.neuron3.tau_leak_ps] == [503.8, 1200.0, 5000.0]
print("ok  per-layer tau reaches each neuron layer")
x = torch.rand(8, 784)
with torch.no_grad():
    base.eval(); m.eval()
    s_base = base(x, return_all=True)[:3]; s_m = m(x, return_all=True)[:3]
assert torch.equal(s_base[0], s_m[0]), "layer 1 has the same tau, so its spikes must be identical"
assert not torch.equal(s_base[2], s_m[2]), "output layer tau changed, so its spikes must differ"
print("ok  same-seed model: layer 1 unchanged, output layer responds to its own tau")
m2 = core.HardMTJSpikingMLP(num_steps=25); apply_tau_layers(m2, "503.8,503.8,503.8")
torch.manual_seed(0); m3 = core.HardMTJSpikingMLP(num_steps=25)
print("selftest_arch passed")
