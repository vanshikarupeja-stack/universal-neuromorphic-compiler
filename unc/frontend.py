from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn


@dataclass
class CompiledLayer:
    name: str
    weight: np.ndarray  # shape: (out_features, in_features)
    bias: np.ndarray  # shape: (out_features,)
    in_features: int
    out_features: int
    has_relu: bool = False
    v_threshold: float = 1.0
    quant_mse: float = 0.0
    pending_bn: Optional[nn.BatchNorm1d] = field(default=None, repr=False)


@dataclass
class UNCGraph:
    layers: List[CompiledLayer]
    input_dim: int
    output_dim: int
    folded_batchnorms: int = 0
    threshold_balanced: bool = False
    quant_bits: Optional[int] = None


_IGNORED_EVAL_LAYERS = (nn.Flatten, nn.Dropout, nn.Identity)


def extract_graph(model: nn.Module, sample_input: torch.Tensor) -> UNCGraph:
    """Trace a standard PyTorch model in execution order into UNC's typed IR."""
    model_cpu = copy.deepcopy(model).cpu().eval()
    sample_cpu = sample_input.detach().cpu()

    executed: List[nn.Module] = []
    hooks = []

    def _record_hook(module: nn.Module, _inp, _out):
        executed.append(module)

    for module in model_cpu.modules():
        if len(list(module.children())) == 0:
            hooks.append(module.register_forward_hook(_record_hook))

    try:
        with torch.no_grad():
            model_cpu(sample_cpu)
    finally:
        for h in hooks:
            h.remove()

    layers: List[CompiledLayer] = []
    linear_idx = 0

    for mod in executed:
        if isinstance(mod, _IGNORED_EVAL_LAYERS):
            continue
        elif isinstance(mod, nn.Linear):
            w = mod.weight.detach().cpu().numpy().astype(np.float32)
            b = (
                mod.bias.detach().cpu().numpy().astype(np.float32)
                if mod.bias is not None
                else np.zeros(mod.out_features, dtype=np.float32)
            )
            layers.append(
                CompiledLayer(
                    name=f"layer_{linear_idx}",
                    weight=w,
                    bias=b,
                    in_features=mod.in_features,
                    out_features=mod.out_features,
                )
            )
            linear_idx += 1
        elif isinstance(mod, nn.BatchNorm1d):
            if not layers:
                raise ValueError("BatchNorm1d must follow a Linear layer.")
            layers[-1].pending_bn = mod
        elif isinstance(mod, nn.ReLU):
            if not layers:
                raise ValueError("ReLU must follow a Linear layer.")
            layers[-1].has_relu = True
        else:
            raise NotImplementedError(
                f"Layer type {type(mod).__name__} is not yet supported in unc v0.1.0. "
                "Supported layers: Linear, BatchNorm1d, ReLU, Flatten, Dropout."
            )

    if not layers:
        raise ValueError("No compilable Linear layers were traced from the model.")

    return UNCGraph(
        layers=layers,
        input_dim=layers[0].in_features,
        output_dim=layers[-1].out_features,
    )
