from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from unc.frontend import UNCGraph, UNCNode


def eval_ir_fp32(graph: UNCGraph, data: torch.Tensor) -> np.ndarray:
    """Execute a UNCGraph in exact FP32 (for calibration and numerical equivalence checks)."""
    x = data.detach().to("cpu", dtype=torch.float32)
    if tuple(x.shape[1:]) != graph.input_shape:
        if int(np.prod(x.shape[1:])) == graph.input_dim:
            x = x.reshape(x.shape[0], *graph.input_shape)
        else:
            raise ValueError(
                f"Input shape {tuple(x.shape[1:])} incompatible with graph input {graph.input_shape}."
            )

    vals: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name in graph.order:
            node = graph.nodes[name]
            op = node.op

            if op == "input":
                vals[name] = x
            elif op == "linear":
                inp = vals[node.inputs[0]]
                w = torch.from_numpy(node.weight)
                b = torch.from_numpy(node.bias)
                z = F.linear(inp, w, b)
                vals[name] = F.relu(z) if node.has_relu else z
            elif op == "conv2d":
                inp = vals[node.inputs[0]]
                w = torch.from_numpy(node.weight)
                b = torch.from_numpy(node.bias)
                z = F.conv2d(
                    inp,
                    w,
                    b,
                    stride=node.stride,
                    padding=node.padding,
                    dilation=node.dilation,
                    groups=node.groups,
                )
                vals[name] = F.relu(z) if node.has_relu else z
            elif op == "avgpool2d":
                inp = vals[node.inputs[0]]
                vals[name] = F.avg_pool2d(
                    inp,
                    kernel_size=node.kernel_size,
                    stride=node.stride,
                    padding=node.padding,
                )
            elif op == "flatten":
                inp = vals[node.inputs[0]]
                end_dim = node.end_dim + 1 if node.end_dim >= 0 else -1
                vals[name] = torch.flatten(inp, start_dim=node.start_dim + 1, end_dim=end_dim)
            elif op == "scale":
                vals[name] = vals[node.inputs[0]] * float(node.act_scale)
            elif op == "add":
                z = vals[node.inputs[0]] + vals[node.inputs[1]]
                vals[name] = F.relu(z) if node.has_relu else z
            elif op == "relu":
                vals[name] = F.relu(vals[node.inputs[0]])
            elif op == "output":
                vals[name] = vals[node.inputs[0]]
            else:
                raise NotImplementedError(f"Unsupported IR op '{op}' during evaluation.")

    return vals[graph.output_node].cpu().numpy()


def fold_batchnorm_pass(graph: UNCGraph) -> UNCGraph:
    """Fold BatchNorm1d/BatchNorm2d directly into preceding Linear or Conv2d weights."""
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
        if layer.op == "conv2d":
            layer.weight = (layer.weight * scale[:, None, None, None]).astype(np.float32)
        else:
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
    """DAG-aware Diehl threshold balancing with exact residual branch scale harmonization."""
    x = calibration_data.detach().to("cpu", dtype=torch.float32)
    if tuple(x.shape[1:]) != graph.input_shape:
        if int(np.prod(x.shape[1:])) == graph.input_dim:
            x = x.reshape(x.shape[0], *graph.input_shape)
        else:
            raise ValueError(
                f"Calibration shape {tuple(x.shape[1:])} incompatible with graph input {graph.input_shape}."
            )

    # 1. Capture exact unscaled FP32 activations across the full DAG
    unscaled: Dict[str, torch.Tensor] = {}
    consumers: Dict[str, List[str]] = defaultdict(list)
    with torch.no_grad():
        for name in graph.order:
            node = graph.nodes[name]
            for inp_name in node.inputs:
                consumers[inp_name].append(name)

            op = node.op
            if op == "input":
                unscaled[name] = x
            elif op == "linear":
                z = F.linear(
                    unscaled[node.inputs[0]],
                    torch.from_numpy(node.weight),
                    torch.from_numpy(node.bias),
                )
                unscaled[name] = F.relu(z) if node.has_relu else z
            elif op == "conv2d":
                z = F.conv2d(
                    unscaled[node.inputs[0]],
                    torch.from_numpy(node.weight),
                    torch.from_numpy(node.bias),
                    stride=node.stride,
                    padding=node.padding,
                    dilation=node.dilation,
                    groups=node.groups,
                )
                unscaled[name] = F.relu(z) if node.has_relu else z
            elif op == "avgpool2d":
                unscaled[name] = F.avg_pool2d(
                    unscaled[node.inputs[0]],
                    kernel_size=node.kernel_size,
                    stride=node.stride,
                    padding=node.padding,
                )
            elif op == "flatten":
                end_dim = node.end_dim + 1 if node.end_dim >= 0 else -1
                unscaled[name] = torch.flatten(
                    unscaled[node.inputs[0]],
                    start_dim=node.start_dim + 1,
                    end_dim=end_dim,
                )
            elif op == "scale":
                unscaled[name] = unscaled[node.inputs[0]] * float(node.act_scale)
            elif op == "add":
                z = unscaled[node.inputs[0]] + unscaled[node.inputs[1]]
                unscaled[name] = F.relu(z) if node.has_relu else z
            elif op == "relu":
                unscaled[name] = F.relu(unscaled[node.inputs[0]])
            elif op == "output":
                unscaled[name] = unscaled[node.inputs[0]]

    # 2. Propagate scales & harmonize residual branches in topological order
    scales: Dict[str, float] = {}
    new_order: List[str] = []

    def _measure_scale(t: torch.Tensor) -> float:
        s = float(np.percentile(t.cpu().numpy(), percentile))
        return s if s >= 1e-6 else 1.0

    def _harmonize_edge(parent_name: str, consumer_node: UNCNode, idx: int, target_scale: float) -> None:
        parent = graph.nodes[parent_name]
        parent_scale = scales[parent_name]
        ratio = parent_scale / target_scale
        if abs(ratio - 1.0) < 1e-6:
            return

        # Absorb scale directly into single-consumer non-ReLU parametric branches
        if (
            parent.op in ("linear", "conv2d")
            and not parent.has_relu
            and len(consumers[parent_name]) == 1
        ):
            parent.weight = (parent.weight * ratio).astype(np.float32)
            parent.bias = (parent.bias * ratio).astype(np.float32)
            scales[parent_name] = target_scale
            parent.act_scale = target_scale
        else:
            # Pure skip / shared branch: insert an explicit nir.Scale harmonization node
            scale_name = f"{consumer_node.name}_harmonize_{idx}"
            scale_node = UNCNode(
                name=scale_name,
                op="scale",
                inputs=[parent_name],
                input_shape=parent.output_shape,
                output_shape=parent.output_shape,
                act_scale=float(ratio),
            )
            graph.nodes[scale_name] = scale_node
            new_order.append(scale_name)
            scales[scale_name] = target_scale
            consumer_node.inputs[idx] = scale_name

    for name in graph.order:
        node = graph.nodes[name]
        op = node.op

        if op == "input":
            scales[name] = 1.0
            node.act_scale = 1.0
            new_order.append(name)

        elif op in ("linear", "conv2d"):
            in_scale = scales[node.inputs[0]]
            out_scale = _measure_scale(unscaled[name]) if node.has_relu else 1.0
            node.weight = (node.weight * (in_scale / out_scale)).astype(np.float32)
            node.bias = (node.bias / out_scale).astype(np.float32)
            node.v_threshold = 1.0
            node.act_scale = out_scale
            scales[name] = out_scale
            new_order.append(name)

        elif op in ("avgpool2d", "flatten"):
            in_scale = scales[node.inputs[0]]
            node.act_scale = in_scale
            scales[name] = in_scale
            new_order.append(name)

        elif op == "scale":
            in_scale = scales[node.inputs[0]]
            scales[name] = in_scale / max(float(node.act_scale), 1e-6)
            new_order.append(name)

        elif op == "add":
            target_scale = _measure_scale(unscaled[name]) if node.has_relu else 1.0
            for idx, inp_name in enumerate(list(node.inputs)):
                _harmonize_edge(inp_name, node, idx, target_scale)
            node.v_threshold = 1.0
            node.act_scale = target_scale
            scales[name] = target_scale
            new_order.append(name)

        elif op == "relu":
            target_scale = _measure_scale(unscaled[name])
            _harmonize_edge(node.inputs[0], node, 0, target_scale)
            node.v_threshold = 1.0
            node.act_scale = target_scale
            scales[name] = target_scale
            new_order.append(name)

        elif op == "output":
            scales[name] = scales[node.inputs[0]]
            new_order.append(name)

    graph.order = new_order
    graph.threshold_balanced = True
    return graph


def quantize_weights_pass(
    graph: UNCGraph,
    bits: int = 8,
    per_channel: bool = False,
) -> UNCGraph:
    """Symmetric fixed-point quantization simulating finite analog conductance levels."""
    if bits < 2 or bits > 16:
        raise ValueError(f"bits must be between 2 and 16, got {bits}.")

    qmax = (2 ** (bits - 1)) - 1
    for layer in graph.layers:
        w = layer.weight
        if per_channel and w.ndim >= 2:
            axes = tuple(range(1, w.ndim))
            max_abs = np.max(np.abs(w), axis=axes, keepdims=True)
            step = np.where(max_abs > 0.0, max_abs / qmax, 1.0)
            w_q = np.where(
                max_abs > 0.0,
                np.clip(np.round(w / step), -qmax, qmax) * step,
                0.0,
            ).astype(np.float32)
        else:
            max_abs = float(np.max(np.abs(w)))
            if max_abs == 0.0:
                layer.quant_mse = 0.0
                continue
            step = max_abs / qmax
            w_q = (np.clip(np.round(w / step), -qmax, qmax) * step).astype(np.float32)

        layer.quant_mse = float(np.mean((w - w_q) ** 2))
        layer.weight = w_q

    graph.quant_bits = bits
    return graph
