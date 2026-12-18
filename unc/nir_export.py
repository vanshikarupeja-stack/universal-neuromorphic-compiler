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


def _make_lif(
    shape: Tuple[int, ...],
    tau_val: float,
    r_val: float,
    v_threshold: float,
) -> nir.LIF:
    return nir.LIF(
        tau=np.full(shape, tau_val, dtype=np.float32),
        r=np.full(shape, r_val, dtype=np.float32),
        v_leak=np.zeros(shape, dtype=np.float32),
        v_threshold=np.full(shape, v_threshold, dtype=np.float32),
    )


def to_nir(
    graph: UNCGraph,
    beta: float = 0.9,
    dt: float = 1.0,
    tau_mode: str = "exact",
    output_spiking: bool = True,
) -> nir.NIRGraph:
    """Lower a UNCGraph DAG (MLPs, CNNs, and residual networks) to a type-checked NIRGraph."""
    tau_val = compute_tau(beta=beta, dt=dt, mode=tau_mode)
    # Match discrete LIF gain: v[t+1] = beta * v[t] + (1 - beta) * R * I[t]
    r_val = float(1.0 / (1.0 - beta))

    nir_nodes: Dict[str, nir.NIRNode] = {}
    edges: List[Tuple[str, str]] = []
    # Maps each UNCNode name to the terminal NIR node name emitting its output
    out_map: Dict[str, str] = {}

    final_producer = graph.nodes[graph.output_node].inputs[0]
    lif_idx = 0

    for name in graph.order:
        node = graph.nodes[name]
        op = node.op
        is_final = name == final_producer
        attach_lif = node.has_relu or (is_final and output_spiking)

        if op == "input":
            nir_nodes["input"] = nir.Input(
                input_type=np.array(node.output_shape, dtype=np.int64)
            )
            out_map[name] = "input"

        elif op == "linear":
            src = out_map[node.inputs[0]]
            nir_name = f"affine_{name}"
            nir_nodes[nir_name] = nir.Affine(
                weight=node.weight.astype(np.float32),
                bias=node.bias.astype(np.float32),
            )
            edges.append((src, nir_name))

            if attach_lif:
                lif_name = f"lif_{lif_idx}"
                lif_idx += 1
                nir_nodes[lif_name] = _make_lif(
                    node.output_shape, tau_val, r_val, node.v_threshold
                )
                edges.append((nir_name, lif_name))
                out_map[name] = lif_name
            else:
                out_map[name] = nir_name

        elif op == "conv2d":
            src = out_map[node.inputs[0]]
            nir_name = f"conv2d_{name}"
            spatial_in = tuple(int(d) for d in node.input_shape[1:])
            nir_nodes[nir_name] = nir.Conv2d(
                input_shape=spatial_in,
                weight=node.weight.astype(np.float32),
                stride=node.stride,
                padding=node.padding,
                dilation=node.dilation,
                groups=node.groups,
                bias=node.bias.astype(np.float32),
            )
            edges.append((src, nir_name))

            if attach_lif:
                lif_name = f"lif_{lif_idx}"
                lif_idx += 1
                nir_nodes[lif_name] = _make_lif(
                    node.output_shape, tau_val, r_val, node.v_threshold
                )
                edges.append((nir_name, lif_name))
                out_map[name] = lif_name
            else:
                out_map[name] = nir_name

        elif op == "avgpool2d":
            src = out_map[node.inputs[0]]
            nir_name = f"avgpool2d_{name}"
            nir_nodes[nir_name] = nir.AvgPool2d(
                kernel_size=np.array(node.kernel_size, dtype=np.int64),
                stride=np.array(node.stride, dtype=np.int64),
                padding=np.array(node.padding, dtype=np.int64),
            )
            edges.append((src, nir_name))
            out_map[name] = nir_name

        elif op == "flatten":
            src = out_map[node.inputs[0]]
            nir_name = f"flatten_{name}"
            nir_nodes[nir_name] = nir.Flatten(
                input_type={"input": np.array(node.input_shape, dtype=np.int64)},
                start_dim=node.start_dim,
                end_dim=node.end_dim,
            )
            edges.append((src, nir_name))
            out_map[name] = nir_name

        elif op == "scale":
            src = out_map[node.inputs[0]]
            nir_name = f"scale_{name}"
            nir_nodes[nir_name] = nir.Scale(
                scale=np.full(node.output_shape, node.act_scale, dtype=np.float32)
            )
            edges.append((src, nir_name))
            out_map[name] = nir_name

        elif op == "add":
            # In NIR, multiple incoming edges sum currents at the target node
            src_a = out_map[node.inputs[0]]
            src_b = out_map[node.inputs[1]]

            if attach_lif:
                target_name = f"lif_{lif_idx}"
                lif_idx += 1
                nir_nodes[target_name] = _make_lif(
                    node.output_shape, tau_val, r_val, node.v_threshold
                )
            else:
                target_name = f"sum_{name}"
                nir_nodes[target_name] = nir.Scale(
                    scale=np.ones(node.output_shape, dtype=np.float32)
                )

            if src_a == src_b:
                # Guard against duplicate edge (x + x) by emitting an explicit 2x scale
                dup_name = f"scale_dup_{name}"
                nir_nodes[dup_name] = nir.Scale(
                    scale=np.full(node.output_shape, 2.0, dtype=np.float32)
                )
                edges.append((src_a, dup_name))
                edges.append((dup_name, target_name))
            else:
                edges.append((src_a, target_name))
                edges.append((src_b, target_name))

            out_map[name] = target_name

        elif op == "relu":
            src = out_map[node.inputs[0]]
            lif_name = f"lif_{lif_idx}"
            lif_idx += 1
            nir_nodes[lif_name] = _make_lif(
                node.output_shape, tau_val, r_val, node.v_threshold
            )
            edges.append((src, lif_name))
            out_map[name] = lif_name

        elif op == "output":
            src = out_map[node.inputs[0]]
            nir_nodes["output"] = nir.Output(
                output_type=np.array(node.output_shape, dtype=np.int64)
            )
            edges.append((src, "output"))
            out_map[name] = "output"

        else:
            raise NotImplementedError(f"Unsupported IR op '{op}' during NIR lowering.")

    return nir.NIRGraph(nodes=nir_nodes, edges=edges)


def save_and_verify(
    nir_graph: nir.NIRGraph,
    output_path: Union[str, Path],
) -> nir.NIRGraph:
    """Serialize NIRGraph to HDF5 (.nir) and verify strict round-trip integrity."""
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
        if isinstance(orig_node, (nir.Affine, nir.Conv2d)):
            if not np.allclose(orig_node.weight, rel_node.weight, atol=1e-6):
                raise RuntimeError(f"NIR round-trip weight mismatch on node '{name}'.")
            if not np.allclose(orig_node.bias, rel_node.bias, atol=1e-6):
                raise RuntimeError(f"NIR round-trip bias mismatch on node '{name}'.")

    return reloaded
