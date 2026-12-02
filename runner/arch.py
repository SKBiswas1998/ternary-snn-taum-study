"""Architecture options layered on the unmodified upstream model (no edits to upstream/).
apply_tau_layers(model, "a,b,c") sets tau_m (ps) separately for layer 1, layer 2 and the output layer.
The upstream neuron reads self.tau_leak_ps as a plain float in leak(), so a per-layer value is all it needs."""


def parse_tau_layers(spec):
    if not spec:
        return None
    vals = [float(x) for x in str(spec).split(",")]
    if len(vals) != 3 or any(v <= 0 for v in vals):
        raise ValueError(f"--tau-layers needs three positive values, got {spec!r}")
    return vals


def apply_tau_layers(model, spec):
    vals = parse_tau_layers(spec)
    if vals is None:
        return None
    for n, v in zip((model.neuron1, model.neuron2, model.neuron3), vals):
        n.tau_leak_ps = v
    return vals


def parse_hidden(spec):
    if not spec:
        return None
    vals = [int(x) for x in str(spec).split(",")]
    if len(vals) != 2 or any(v < 1 for v in vals):
        raise ValueError(f"--hidden needs two positive integers, got {spec!r}")
    return vals


def apply_hidden(model, spec):
    """Resize the two hidden layers (default 128, 64). The upstream forward() hard-codes 128 and 64 for the initial
    membrane state, so for a non-default size we replace fc1-fc3 and bind a forward() identical to upstream except that the
    sizes come from the layers. At the default size nothing is changed, so those runs stay bit-identical to the sweep."""
    import types
    import torch
    import torch.nn as nn
    h = parse_hidden(spec)
    if h is None or h == [128, 64]:
        return None
    model.fc1, model.fc2, model.fc3 = nn.Linear(784, h[0]), nn.Linear(h[0], h[1]), nn.Linear(h[1], 10)

    def forward(self, x, return_all=False):
        b = x.size(0)
        x = self.flatten(x)
        mem1 = torch.zeros(b, self.fc1.out_features, device=x.device, dtype=x.dtype)
        mem2 = torch.zeros(b, self.fc2.out_features, device=x.device, dtype=x.dtype)
        mem3 = torch.zeros(b, 10, device=x.device, dtype=x.dtype)
        s1r, s2r, s3r, p1r, p2r, p3r, m3r = [], [], [], [], [], [], []
        for _ in range(self.num_steps):
            spk1, mem1, pulse1 = self.neuron1(self.fc1(x), mem1)
            spk2, mem2, pulse2 = self.neuron2(self.fc2(spk1), mem2)
            spk3, mem3, pulse3 = self.neuron3(self.fc3(spk2), mem3)
            s1r.append(spk1); s2r.append(spk2); s3r.append(spk3)
            p1r.append(pulse1); p2r.append(pulse2); p3r.append(pulse3); m3r.append(mem3)
        st = torch.stack
        if return_all:
            return st(s1r), st(s2r), st(s3r), st(p1r), st(p2r), st(p3r), st(m3r)
        return st(s3r), st(m3r)

    model.forward = types.MethodType(forward, model)
    return h
