from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from unc.frontend import UNCGraph, UNCNode

# Horowitz (ISSCC 2014), 45nm CMOS reference energy constants
PJ_PER_FP32_MAC = 4.6
PJ_PER_SYNOP_AC = 0.9


@dataclass
class ProfileReport:
    timesteps: int
    ann_macs_per_sample: int
    snn_synops_per_sample: float
    mean_spike_rate: float
    ann_energy_nj: float
    snn_energy_nj: float
    energy_reduction_x: float
    mean_quant_mse: float

    def to_markdown(self) -> str:
        return (
            "| Metric | Standard PyTorch (FP32) | UNC Compiled (Spiking IR) |\n"
            "|---|---|---|\n"
            f"| Compute Ops / Sample | {self.ann_macs_per_sample:,} MACs | {self.snn_synops_per_sample:,.1f} SynOps |\n"
            f"| Mean Spike Sparsity | Dense (100% active) | {self.mean_spike_rate * 100:.2f}% active / step |\n"
            f"| Est. Energy / Sample (45nm) | {self.ann_energy_nj:.2f} nJ | {self.snn_energy_nj:.2f} nJ ({self.energy_reduction_x:.1f}x lower) |\n"
            f"| Mean Quantization MSE | 0.0 | {self.mean_quant_mse:.2e} |"
        )


def _node_macs(node: UNCNode) -> int:
    if node.op == "linear":
        return int(node.in_features * node.out_features)
    if node.op == "conv2d":
        c_out, h_out, w_out = node.output_shape
        c_in_per_group = int(node.weight.shape[1])
        kh, kw = node.kernel_size
        return int(c_out * h_out * w_out * c_in_per_group * kh * kw)
    return 0


def _run_dag_snn(
    graph: UNCGraph,
    sample_data: torch.Tensor,
    timesteps: int = 32,
    beta: float = 0.9,
    output_spiking: bool = True,
) -> Tuple[ProfileReport, np.ndarray]:
    """Simulate a UNCGraph DAG with soft-reset LIF dynamics and return (report, readout)."""
    x = sample_data.detach().to("cpu", dtype=torch.float32)
    batch_size = int(x.shape[0])
    if tuple(x.shape[1:]) != graph.input_shape:
        if int(np.prod(x.shape[1:])) == graph.input_dim:
            x = x.reshape(batch_size, *graph.input_shape)
        else:
            raise ValueError(
                f"Input shape {tuple(x.shape[1:])} incompatible with graph input {graph.input_shape}."
            )

    final_producer = graph.nodes[graph.output_node].inputs[0]

    # Identify which nodes operate on static continuous inputs vs. binary spikes
    is_spiking: Dict[str, bool] = {}
    for name in graph.order:
        node = graph.nodes[name]
        is_final = name == final_producer
        fires = node.has_relu or (is_final and output_spiking)
        if node.op == "input":
            is_spiking[name] = False
        elif node.op in ("linear", "conv2d"):
            is_spiking[name] = fires or is_spiking[node.inputs[0]]
        elif node.op in ("avgpool2d", "flatten", "scale"):
            is_spiking[name] = is_spiking[node.inputs[0]]
        elif node.op == "add":
            is_spiking[name] = fires or any(is_spiking[p] for p in node.inputs)
        elif node.op == "relu":
            is_spiking[name] = True
        elif node.op == "output":
            is_spiking[name] = is_spiking[node.inputs[0]]

    # Pre-convert weights and precompute static continuous-input currents once
    weights_t: Dict[str, torch.Tensor] = {}
    biases_t: Dict[str, torch.Tensor] = {}
    ones_kernels: Dict[str, torch.Tensor] = {}
    for layer in graph.layers:
        weights_t[layer.name] = torch.from_numpy(layer.weight)
        biases_t[layer.name] = torch.from_numpy(layer.bias)
        if layer.op == "conv2d":
            ones_kernels[layer.name] = torch.ones_like(weights_t[layer.name])

    static_vals: Dict[str, torch.Tensor] = {}
    static_macs = 0
    ann_macs = sum(_node_macs(layer) for layer in graph.layers)

    with torch.no_grad():
        for name in graph.order:
            node = graph.nodes[name]
            if node.op == "input":
                static_vals[name] = x
            elif node.op == "flatten" and not is_spiking[node.inputs[0]]:
                end_dim = node.end_dim + 1 if node.end_dim >= 0 else -1
                static_vals[name] = torch.flatten(
                    static_vals[node.inputs[0]],
                    start_dim=node.start_dim + 1,
                    end_dim=end_dim,
                )
            elif node.op == "avgpool2d" and not is_spiking[node.inputs[0]]:
                static_vals[name] = F.avg_pool2d(
                    static_vals[node.inputs[0]],
                    kernel_size=node.kernel_size,
                    stride=node.stride,
                    padding=node.padding,
                )
            elif node.op == "scale" and not is_spiking[node.inputs[0]]:
                static_vals[name] = static_vals[node.inputs[0]] * float(node.act_scale)
            elif node.op == "linear" and not is_spiking[node.inputs[0]]:
                static_vals[name] = F.linear(
                    static_vals[node.inputs[0]], weights_t[name], biases_t[name]
                )
                static_macs += _node_macs(node)
            elif node.op == "conv2d" and not is_spiking[node.inputs[0]]:
                static_vals[name] = F.conv2d(
                    static_vals[node.inputs[0]],
                    weights_t[name],
                    biases_t[name],
                    stride=node.stride,
                    padding=node.padding,
                    dilation=node.dilation,
                    groups=node.groups,
                )
                static_macs += _node_macs(node)

        membranes: Dict[str, torch.Tensor] = {}
        for name in graph.order:
            node = graph.nodes[name]
            is_final = name == final_producer
            if node.op in ("linear", "conv2d", "add", "relu") and (
                node.has_relu or (is_final and output_spiking) or is_final
            ):
                membranes[name] = torch.zeros(
                    (batch_size, *node.output_shape), dtype=torch.float32
                )

        total_synops = 0.0
        total_spikes = 0.0
        total_neuron_steps = 0
        readout_accum = torch.zeros(
            (batch_size, *graph.output_shape), dtype=torch.float32
        )

        for _t in range(timesteps):
            vals: Dict[str, torch.Tensor] = {}
            for name in graph.order:
                node = graph.nodes[name]
                op = node.op
                is_final = name == final_producer
                fires = node.has_relu or (is_final and output_spiking)

                if op == "input":
                    vals[name] = x

                elif op == "linear":
                    if name in static_vals:
                        current = static_vals[name]
                    else:
                        inp = vals[node.inputs[0]]
                        total_synops += float((inp != 0).sum().item() * node.out_features)
                        current = F.linear(inp, weights_t[name], biases_t[name])

                    if fires:
                        mem = beta * membranes[name] + current
                        spikes = (mem >= node.v_threshold).to(torch.float32)
                        membranes[name] = mem - spikes * node.v_threshold
                        total_spikes += float(spikes.sum().item())
                        total_neuron_steps += int(spikes.numel())
                        vals[name] = spikes
                    elif is_final:
                        membranes[name] = beta * membranes[name] + current
                        vals[name] = membranes[name]
                    else:
                        vals[name] = current

                elif op == "conv2d":
                    if name in static_vals:
                        current = static_vals[name]
                    else:
                        inp = vals[node.inputs[0]]
                        active = (inp != 0).to(torch.float32)
                        synop_map = F.conv2d(
                            active,
                            ones_kernels[name],
                            stride=node.stride,
                            padding=node.padding,
                            dilation=node.dilation,
                            groups=node.groups,
                        )
                        total_synops += float(synop_map.sum().item())
                        current = F.conv2d(
                            inp,
                            weights_t[name],
                            biases_t[name],
                            stride=node.stride,
                            padding=node.padding,
                            dilation=node.dilation,
                            groups=node.groups,
                        )

                    if fires:
                        mem = beta * membranes[name] + current
                        spikes = (mem >= node.v_threshold).to(torch.float32)
                        membranes[name] = mem - spikes * node.v_threshold
                        total_spikes += float(spikes.sum().item())
                        total_neuron_steps += int(spikes.numel())
                        vals[name] = spikes
                    elif is_final:
                        membranes[name] = beta * membranes[name] + current
                        vals[name] = membranes[name]
                    else:
                        vals[name] = current

                elif op == "avgpool2d":
                    vals[name] = F.avg_pool2d(
                        vals[node.inputs[0]],
                        kernel_size=node.kernel_size,
                        stride=node.stride,
                        padding=node.padding,
                    )

                elif op == "flatten":
                    end_dim = node.end_dim + 1 if node.end_dim >= 0 else -1
                    vals[name] = torch.flatten(
                        vals[node.inputs[0]],
                        start_dim=node.start_dim + 1,
                        end_dim=end_dim,
                    )

                elif op == "scale":
                    vals[name] = vals[node.inputs[0]] * float(node.act_scale)

                elif op == "add":
                    current = vals[node.inputs[0]] + vals[node.inputs[1]]
                    if fires:
                        mem = beta * membranes[name] + current
                        spikes = (mem >= node.v_threshold).to(torch.float32)
                        membranes[name] = mem - spikes * node.v_threshold
                        total_spikes += float(spikes.sum().item())
                        total_neuron_steps += int(spikes.numel())
                        vals[name] = spikes
                    elif is_final:
                        membranes[name] = beta * membranes[name] + current
                        vals[name] = membranes[name]
                    else:
                        vals[name] = current

                elif op == "relu":
                    current = vals[node.inputs[0]]
                    mem = beta * membranes[name] + current
                    spikes = (mem >= node.v_threshold).to(torch.float32)
                    membranes[name] = mem - spikes * node.v_threshold
                    total_spikes += float(spikes.sum().item())
                    total_neuron_steps += int(spikes.numel())
                    vals[name] = spikes

                elif op == "output":
                    out_val = vals[node.inputs[0]]
                    vals[name] = out_val
                    if output_spiking:
                        readout_accum += out_val
                    else:
                        readout_accum = out_val

    synops_per_sample = total_synops / batch_size
    ann_energy_nj = (ann_macs * PJ_PER_FP32_MAC) / 1000.0
    snn_energy_nj = (
        static_macs * PJ_PER_FP32_MAC + synops_per_sample * PJ_PER_SYNOP_AC
    ) / 1000.0
    reduction = ann_energy_nj / max(snn_energy_nj, 1e-9)
    mean_mse = float(np.mean([l.quant_mse for l in graph.layers])) if graph.layers else 0.0

    report = ProfileReport(
        timesteps=timesteps,
        ann_macs_per_sample=ann_macs,
        snn_synops_per_sample=synops_per_sample,
        mean_spike_rate=total_spikes / max(total_neuron_steps, 1),
        ann_energy_nj=ann_energy_nj,
        snn_energy_nj=snn_energy_nj,
        energy_reduction_x=reduction,
        mean_quant_mse=mean_mse,
    )
    return report, readout_accum.cpu().numpy()


def simulate_and_profile(
    graph: UNCGraph,
    sample_data: torch.Tensor,
    timesteps: int = 32,
    beta: float = 0.9,
    output_spiking: bool = True,
) -> ProfileReport:
    """Run a DAG LIF simulation over T timesteps and estimate SynOp energy."""
    report, _ = _run_dag_snn(
        graph,
        sample_data,
        timesteps=timesteps,
        beta=beta,
        output_spiking=output_spiking,
    )
    return report


def predict_snn(
    graph: UNCGraph,
    data: torch.Tensor,
    timesteps: int = 32,
    beta: float = 0.9,
    output_spiking: bool = False,
) -> np.ndarray:
    """Run compiled SNN inference and return readout spike counts or membrane potentials."""
    _, readout = _run_dag_snn(
        graph,
        data,
        timesteps=timesteps,
        beta=beta,
        output_spiking=output_spiking,
    )
    return readout
