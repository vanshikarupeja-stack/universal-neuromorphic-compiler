from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from unc.frontend import UNCGraph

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


def simulate_and_profile(
    graph: UNCGraph,
    sample_data: torch.Tensor,
    timesteps: int = 32,
    beta: float = 0.9,
    output_spiking: bool = True,
) -> ProfileReport:
    """Run a pure-NumPy LIF simulation over T timesteps and estimate SynOp energy."""
    x_in = sample_data.detach().cpu().numpy().astype(np.float32)
    batch_size = x_in.shape[0]
    x_in = x_in.reshape(batch_size, -1)

    ann_macs = sum(layer.in_features * layer.out_features for layer in graph.layers)
    first_layer = graph.layers[0]
    first_layer_macs = first_layer.in_features * first_layer.out_features

    # Static continuous inputs are projected once through Layer 0 (billed as FP32 MACs)
    first_current = x_in @ first_layer.weight.T + first_layer.bias

    membranes = [
        np.zeros((batch_size, layer.out_features), dtype=np.float32)
        for layer in graph.layers
    ]
    total_hidden_synops = 0.0
    total_spikes = 0.0
    total_neuron_steps = 0

    for _t in range(timesteps):
        signal = None
        for idx, layer in enumerate(graph.layers):
            if idx == 0:
                current = first_current
            else:
                total_hidden_synops += float(np.sum(signal) * layer.out_features)
                current = signal @ layer.weight.T + layer.bias

            membranes[idx] = beta * membranes[idx] + current
            is_last = idx == len(graph.layers) - 1
            if layer.has_relu or (is_last and output_spiking):
                spikes = (membranes[idx] >= layer.v_threshold).astype(np.float32)
                membranes[idx] -= spikes * layer.v_threshold  # soft reset
                total_spikes += float(np.sum(spikes))
                total_neuron_steps += batch_size * layer.out_features
                signal = spikes
            else:
                signal = membranes[idx]

    synops_per_sample = total_hidden_synops / batch_size
    ann_energy_nj = (ann_macs * PJ_PER_FP32_MAC) / 1000.0
    snn_energy_nj = (
        first_layer_macs * PJ_PER_FP32_MAC + synops_per_sample * PJ_PER_SYNOP_AC
    ) / 1000.0
    reduction = ann_energy_nj / max(snn_energy_nj, 1e-9)
    mean_mse = float(np.mean([l.quant_mse for l in graph.layers]))

    return ProfileReport(
        timesteps=timesteps,
        ann_macs_per_sample=ann_macs,
        snn_synops_per_sample=synops_per_sample,
        mean_spike_rate=total_spikes / max(total_neuron_steps, 1),
        ann_energy_nj=ann_energy_nj,
        snn_energy_nj=snn_energy_nj,
        energy_reduction_x=reduction,
        mean_quant_mse=mean_mse,
    )
