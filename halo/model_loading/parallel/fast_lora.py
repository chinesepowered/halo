"""Fast zero-allocation fused forward/backward for frozen-base PEFT LoRA Linear layers.

Replaces PEFT's Python-heavy ``lora.Linear.forward`` with a single ``torch.autograd.Function``
that fuses ``base_out + scaling * (x @ A.T @ B.T)`` via ``addmm_`` in forward and
``g @ W_base + (scaling * g @ B) @ A`` via ``addmm_`` in backward, avoiding intermediate
``[T, out]`` and ``[T, in]`` allocations and per-call Python adapter dispatch.
"""

from __future__ import annotations

import os
import types

import torch
import torch.nn as nn
from peft.tuners.lora.layer import Linear as LoraLinear


class _FastFrozenLoraLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, base_w, base_b, lora_a, lora_b, scaling: float):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        h = torch.mm(x2d, lora_a.t())
        if base_b is not None:
            out = torch.addmm(base_b, x2d, base_w.t())
        else:
            out = torch.mm(x2d, base_w.t())
        out.addmm_(h, lora_b.t(), alpha=scaling)
        ctx.save_for_backward(x2d, h, base_w, lora_a, lora_b)
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        return out.reshape(*orig_shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad_out):
        x2d, h, base_w, lora_a, lora_b = ctx.saved_tensors
        scaling = ctx.scaling
        g2d = grad_out.reshape(-1, grad_out.shape[-1])
        d_h = torch.mm(g2d, lora_b)
        d_h.mul_(scaling)
        d_lora_b = torch.mm(g2d.t(), h)
        d_lora_b.mul_(scaling)
        d_lora_a = torch.mm(d_h.t(), x2d)
        dx = torch.mm(g2d, base_w)
        dx.addmm_(d_h, lora_a)
        return dx.reshape(ctx.orig_shape), None, None, d_lora_a, d_lora_b, None


def _is_eligible(module: LoraLinear) -> bool:
    if module.merged or module.disable_adapters:
        return False
    if len(module.active_adapters) != 1:
        return False
    adapter = module.active_adapters[0]
    if adapter not in module.lora_A or adapter not in module.lora_B:
        return False
    if not isinstance(module.lora_dropout[adapter], nn.Identity):
        return False
    if getattr(module, "use_dora", {}).get(adapter, False):
        return False
    if getattr(module, "lora_magnitude_vector", None):
        return False
    if not isinstance(module.base_layer, nn.Linear):
        return False
    if module.base_layer.weight.requires_grad:
        return False
    if module.base_layer.bias is not None and module.base_layer.bias.requires_grad:
        return False
    return True


def install_fast_lora_forwards(model: nn.Module) -> int:
    """Install fused zero-alloc LoRA forwards on eligible frozen-base ``LoraLinear`` modules."""
    if os.environ.get("HALO_DISABLE_FAST_LORA") == "1":
        return 0
    patched = 0
    for module in model.modules():
        if not isinstance(module, LoraLinear) or not _is_eligible(module):
            continue
        adapter = module.active_adapters[0]
        orig_forward = module.forward
        base_layer = module.base_layer
        lora_a_mod = module.lora_A[adapter]
        lora_b_mod = module.lora_B[adapter]
        scaling = float(module.scaling[adapter])

        def _fast_forward(self, x, *args, _orig=orig_forward, _adapter=adapter, _base=base_layer, _a=lora_a_mod, _b=lora_b_mod, _s=scaling, **kwargs):
            if (
                args
                or kwargs
                or self.merged
                or self.disable_adapters
                or len(self.active_adapters) != 1
                or self.active_adapters[0] != _adapter
            ):
                return _orig(x, *args, **kwargs)
            bw = _base.weight
            aw = _a.weight
            bb = _b.weight
            if (
                type(bw) not in (torch.Tensor, nn.Parameter)
                or type(aw) not in (torch.Tensor, nn.Parameter)
                or type(bb) not in (torch.Tensor, nn.Parameter)
                or x.dtype != bw.dtype
                or aw.dtype != bw.dtype
                or bb.dtype != bw.dtype
            ):
                return _orig(x)
            return _FastFrozenLoraLinearFn.apply(x, bw, _base.bias, aw, bb, _s)

        module.forward = types.MethodType(_fast_forward, module)
        patched += 1
    return patched
