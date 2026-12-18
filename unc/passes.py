from __future__ import annotations

import numpy as np
import torch

from unc.frontend import UNCGraph


def fold_batchnorm_pass(graph: UNCGraph) -> UNCGraph:
    """Fold BatchNorm1d parameters directly into preceding Linear weights and biases."""
    folded_count = 0

    for layer in graph.layers:
        bn = layer.pending_bn
        if bn is None:
            continue

        mean = bn.running_mean.detach().cpu().numpy().astype(np.float32)
        var = bn.running_var.detach().cpu().numpy().astype(np.float32)
        eps = float(bn.eps)

        if bn.affine:
            gamma = bn.weight.detach().cpu().numpy().astype(np.float32)
            beta = bn.bias.detach().cpu().numpy().astype(np.float32)
        else:
            gamma = np.ones_like(mean, dtype=np.float32)
            beta = np.zeros_like(mean, dtype=np.float32)

        scale = gamma / np.sqrt(var + eps)
        layer.weight = (layer.weight * scale[:, None]).astype(np.float32)
        layer.bias = ((layer.bias - mean) * scale + beta).astype(np.float32)
        layer.pending_bn = None
        folded_count += 1

    graph.folded_batchnorms = folded_count
    return graph


def balance_thresholds_pass(
    graph: UNCGraph,
    calibration_data: torch.Tensor,
    percentile: float = 99.9,
) -> UNCGraph:
    """Data-based normalization (Diehl et al.) keeping analog comparator thresholds at 1.0."""
    x = calibration_data.detach().cpu().numpy().astype(np.float32)
    x = x.reshape(x.shape[0], -1)
    prev_scale = 1.0

    for layer in graph.layers:
        # Compute unscaled pre-activations against original weights/biases
        z = x @ layer.weight.T + layer.bias
        if layer.has_relu:
            act = np.maximum(0.0, z)
            scale = float(np.percentile(act, percentile))
            if scale < 1e-6:
                scale = 1.0
            layer.weight = (layer.weight * (prev_scale / scale)).astype(np.float32)
            layer.bias = (layer.bias / scale).astype(np.float32)
            layer.v_threshold = 1.0
            x = act  # Keep calibration activations unscaled for next layer
            prev_scale = scale
        else:
            # Preserve exact logits on final non-ReLU readout layer
            layer.weight = (layer.weight * prev_scale).astype(np.float32)
            layer.v_threshold = 1.0
            x = z
            prev_scale = 1.0

    graph.threshold_balanced = True
    return graph


def quantize_weights_pass(graph: UNCGraph, bits: int = 8) -> UNCGraph:
    """Symmetric fixed-point quantization simulating finite analog conductance levels."""
    if bits < 2 or bits > 16:
        raise ValueError(f"bits must be between 2 and 16, got {bits}.")

    qmax = (2 ** (bits - 1)) - 1

    for layer in graph.layers:
        w = layer.weight
        max_abs = float(np.max(np.abs(w)))
        if max_abs == 0.0:
            layer.quant_mse = 0.0
            continue

        step = max_abs / qmax
        w_q = np.clip(np.round(w / step), -qmax, qmax) * step
        w_q = w_q.astype(np.float32)

        layer.quant_mse = float(np.mean((w - w_q) ** 2))
        layer.weight = w_q

    graph.quant_bits = bits
    return graph
