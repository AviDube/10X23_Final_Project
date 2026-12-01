"""PILOT ONLY - gated attention (after Qiu et al. 2025, "Gated Attention for Large Language Models") for iVideoGPT.

Not a script; imported by the other files in pilot/gated/. No existing repo / library file is modified.

Per decoder layer l (12 layers, hidden 768, transformers 4.38.2, config._attn_implementation == 'sdpa', i.e.
LlamaSdpaAttention; its forward ends with attn_output.view(B, T, 768) -> self.o_proj(attn_output)):
    X      = the self_attn input = input_layernorm(hidden) (the tensor q/k/v projections see)
    gate_l = nn.Linear(768, 768, bias=True), W = 0, b = 0 at init  (stored as layers[l].self_attn.attn_gate)
    o_proj input  attn_out  ->  attn_out * 2 * sigmoid(gate_l(X))       (== attn_out exactly at init: 2*sigmoid(0) = 1)
Mechanics: a forward pre-hook on self_attn stores X (kwarg `hidden_states`), a forward pre-hook on o_proj rescales
its input. Covers the SDPA path, the eager fallback (output_attentions=True calls LlamaAttention.forward, which also
ends in self.o_proj), and KV-cached generation (X and attn_out both cover only the new positions).
DEVIATION from the paper: 2*sigmoid with zero init (gate exactly 1 at step 0, range [0, 2]) instead of sigmoid
(range [0, 1]), so the pretrained OXE model is unchanged at step 0.
Parameter names of the base model are unchanged; the gates add `...self_attn.attn_gate.{weight,bias}`.
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_pilot import build_model  # noqa: E402


class GateCapture:
    """Optional recorder of gate values 2*sigmoid(gate(X)) per layer (for gate statistics)."""
    def __init__(self):
        self.on, self.vals = False, {}


def add_gates(model, capture=None):
    layers = model.llm.model.layers
    for li, layer in enumerate(layers):
        att = layer.self_attn
        att.attn_gate = nn.Linear(att.hidden_size, att.hidden_size, bias=True).to(next(att.parameters()).device)
        nn.init.zeros_(att.attn_gate.weight); nn.init.zeros_(att.attn_gate.bias)
        store = {}

        def pre_attn(mod, args, kwargs, store=store):
            store['x'] = kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0]

        def pre_oproj(mod, args, store=store, att=att, li=li):
            x = store.pop('x')
            g = 2 * torch.sigmoid(att.attn_gate(x))
            if capture is not None and capture.on:
                capture.vals.setdefault(li, []).append(g.detach().float().cpu())
            return (args[0] * g,)

        att.register_forward_pre_hook(pre_attn, with_kwargs=True)
        att.o_proj.register_forward_pre_hook(pre_oproj)
    return model


def build_gated_model(capture=None):
    model = build_model()                      # OXE weights into model.llm (strict=True), zero action layer
    return add_gates(model, capture)


def gate_params(model):
    return [p for n, p in model.named_parameters() if '.attn_gate.' in n]
