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
