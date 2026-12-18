from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Union

import nir
import numpy as np

from unc.frontend import UNCGraph


def compute_tau(beta: float, dt: float = 1.0, mode: str = "exact") -> float:
    """Compute LIF membrane time constant tau from decay factor beta."""
    if not (0.0 < beta < 1.0):
        raise ValueError(f"beta must be strictly between 0 and 1, got {beta}.")
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}.")
    if mode == "exact":
        return float(-dt / np.log(beta))
    if mode == "euler":
        return float(dt / (1.0 - beta))
    raise ValueError(f"Unknown tau mode '{mode}'. Use 'exact' or 'euler'.")


def to_nir(
    graph: UNCGraph,
    beta: float = 0.9,
    dt: float = 1.0,
    tau_mode: str = "exact",
    output_spiking: bool = True,
) -> nir.NIRGraph:
    """Lower UNCGraph to a strictly shape-validated NIRGraph."""
    tau_val = compute_tau(beta=beta, dt=dt, mode=tau_mode)
    # Match discrete LIF gain: v[t+1] = beta * v[t] + (1 - beta) * R * I[t]
    r_val = float(1.0 / (1.0 - beta))

    nodes: Dict[str, nir.NIRNode] = {
        "input": nir.Input(input_type=np.array([graph.input_dim]))
    }
    edges: List[Tuple[str, str]] = []
    prev_node = "input"

    for i, layer in enumerate(graph.layers):
        affine_name = f"affine_{i}"
        nodes[affine_name] = nir.Affine(
            weight=layer.weight.astype(np.float32),
            bias=layer.bias.astype(np.float32),
        )
        edges.append((prev_node, affine_name))

        is_last = i == len(graph.layers) - 1
        attach_lif = layer.has_relu or (is_last and output_spiking)
        if attach_lif:
            lif_name = f"lif_{i}"
            n = layer.out_features
            nodes[lif_name] = nir.LIF(
                tau=np.full((n,), tau_val, dtype=np.float32),
                r=np.full((n,), r_val, dtype=np.float32),
                v_leak=np.zeros((n,), dtype=np.float32),
                v_threshold=np.full((n,), layer.v_threshold, dtype=np.float32),
            )
            edges.append((affine_name, lif_name))
            prev_node = lif_name
        else:
            prev_node = affine_name

    nodes["output"] = nir.Output(output_type=np.array([graph.output_dim]))
    edges.append((prev_node, "output"))
    return nir.NIRGraph(nodes=nodes, edges=edges)


def save_and_verify(
    nir_graph: nir.NIRGraph,
    output_path: Union[str, Path],
) -> nir.NIRGraph:
    """Serialize NIRGraph to HDF5 (.nir) and verify round-trip integrity."""
    path_str = str(output_path)
    nir.write(path_str, nir_graph)
    reloaded = nir.read(path_str)

    if set(reloaded.nodes.keys()) != set(nir_graph.nodes.keys()):
        raise RuntimeError("NIR round-trip verification failed: node mismatch.")

    orig_edges = {tuple(e) for e in nir_graph.edges}
    rel_edges = {tuple(e) for e in reloaded.edges}
    if rel_edges != orig_edges:
        raise RuntimeError("NIR round-trip verification failed: edge mismatch.")

    for name, orig_node in nir_graph.nodes.items():
        rel_node = reloaded.nodes[name]
        if isinstance(orig_node, nir.Affine):
            if not np.allclose(orig_node.weight, rel_node.weight, atol=1e-6):
                raise RuntimeError(f"NIR round-trip weight mismatch on node '{name}'.")
            if not np.allclose(orig_node.bias, rel_node.bias, atol=1e-6):
                raise RuntimeError(f"NIR round-trip bias mismatch on node '{name}'.")

    return reloaded
