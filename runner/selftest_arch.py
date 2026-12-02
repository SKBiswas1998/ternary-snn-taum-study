#!/usr/bin/env python
"""Checks for the architecture options. Run: python runner\\selftest_arch.py"""
import sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from core_loader import load_core   # noqa: E402
from arch import apply_tau_layers, apply_hidden   # noqa: E402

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
# hidden sizes: default is a no-op and bit-identical; new sizes run and have the right shapes
torch.manual_seed(0); d0 = core.HardMTJSpikingMLP(num_steps=25)
assert apply_hidden(d0, "128,64") is None and apply_hidden(d0, "") is None
d0.eval(); base.eval()
with torch.no_grad():
    assert all(torch.equal(p, q) for p, q in zip(base(x, return_all=True), d0(x, return_all=True)))
print("ok  default hidden size is untouched and bit-identical")
# the replacement forward must equal upstream forward when given the default sizes: build upstream-sized layers through apply_hidden's code path
import types
torch.manual_seed(0); e = core.HardMTJSpikingMLP(num_steps=25)
import arch as _a
src_fc = [e.fc1, e.fc2, e.fc3]
_a.apply_hidden(e, "127,64")                      # force the replacement path, then restore the original layers
e.fc1, e.fc2, e.fc3 = src_fc
e.eval()
with torch.no_grad():
    out_new = e(x, return_all=True)
    out_ref = base(x, return_all=True)
assert all(torch.equal(p, q) for p, q in zip(out_new, out_ref)), "replacement forward differs from upstream at default sizes"
print("ok  replacement forward equals upstream forward at default sizes")
for spec in ("64,32", "32,16", "16,8"):
    torch.manual_seed(1); mm = core.HardMTJSpikingMLP(num_steps=25); assert apply_hidden(mm, spec) == [int(v) for v in spec.split(",")]
    mm.eval()
    with torch.no_grad():
        o = mm(x, return_all=True)
    assert o[0].shape == (25, 8, int(spec.split(",")[0])) and o[1].shape == (25, 8, int(spec.split(",")[1])) and o[2].shape == (25, 8, 10)
    n_par = sum(p.numel() for p in mm.parameters()); print(f"ok  hidden {spec}: shapes right, {n_par} parameters")
print("selftest_arch passed")
