from __future__ import annotations

import copy
import operator
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp


def _as_pair(v: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
    if isinstance(v, tuple):
        return (int(v[0]), int(v[1]))
    return (int(v), int(v))


@dataclass
class UNCNode:
    """Typed node inside UNC's topological DAG Intermediate Representation."""

    name: str
    op: str  # input | conv2d | linear | avgpool2d | flatten | add | relu | output
    inputs: List[str] = field(default_factory=list)
    input_shape: Tuple[int, ...] = ()
    output_shape: Tuple[int, ...] = ()
    # Affine / Conv2d parameters (populated for linear & conv2d)
    weight: Optional[np.ndarray] = None
    bias: Optional[np.ndarray] = None
    # Conv2d / AvgPool2d spatial attributes
    kernel_size: Optional[Tuple[int, int]] = None
    stride: Optional[Tuple[int, int]] = None
    padding: Optional[Tuple[int, int]] = None
    dilation: Optional[Tuple[int, int]] = None
    groups: int = 1
    # Flatten attributes (excluding batch dim)
    start_dim: int = 0
    end_dim: int = -1
    # Fused compiler metadata
    pending_bn: Optional[Union[nn.BatchNorm1d, nn.BatchNorm2d]] = None
    has_relu: bool = False
    v_threshold: float = 1.0
    act_scale: float = 1.0
    quant_mse: float = 0.0

    @property
    def in_features(self) -> int:
        if self.op == "linear" and self.weight is not None:
            return int(self.weight.shape[1])
        return int(np.prod(self.input_shape)) if self.input_shape else 0

    @property
    def out_features(self) -> int:
        if self.op == "linear" and self.weight is not None:
            return int(self.weight.shape[0])
        return int(np.prod(self.output_shape)) if self.output_shape else 0


# Backwards-compatible alias for v0.1.0 callers
CompiledLayer = UNCNode


@dataclass
class UNCGraph:
    """Topological DAG IR representing a traced PyTorch model."""

    nodes: Dict[str, UNCNode]
    order: List[str]
    input_node: str
    output_node: str
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    folded_batchnorms: int = 0
    threshold_balanced: bool = False
    quant_bits: Optional[int] = None

    @property
    def layers(self) -> List[UNCNode]:
        """Parametric layers in topological order (v0.1.0 compatibility)."""
        return [
            self.nodes[name]
            for name in self.order
            if self.nodes[name].op in ("linear", "conv2d")
        ]

    @property
    def input_dim(self) -> int:
        return int(np.prod(self.input_shape))

    @property
    def output_dim(self) -> int:
        return int(np.prod(self.output_shape))


def _unbatched_shape(fx_node: torch.fx.Node) -> Tuple[int, ...]:
    tmeta = fx_node.meta.get("tensor_meta")
    if tmeta is None:
        raise RuntimeError(f"Missing shape metadata on FX node '{fx_node.name}'.")
    shape = tuple(int(d) for d in tmeta.shape)
    return shape[1:] if len(shape) > 1 else shape


def _resolve_input(arg: Any, alias: Dict[str, str]) -> str:
    if not isinstance(arg, torch.fx.Node):
        raise NotImplementedError(f"Unsupported non-node operand in graph: {arg!r}")
    return alias[arg.name]


def extract_graph(model: nn.Module, sample_input: torch.Tensor) -> UNCGraph:
    """Trace a PyTorch nn.Module into a typed, shape-propagated UNC DAG IR."""
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    x_cpu = sample_input.detach().to("cpu")

    traced = symbolic_trace(model_cpu)
    ShapeProp(traced).propagate(x_cpu)
    modules = dict(traced.named_modules())

    nodes: Dict[str, UNCNode] = {}
    order: List[str] = []
    alias: Dict[str, str] = {}

    input_node_name: Optional[str] = None
    output_node_name: Optional[str] = None

    def _add(node: UNCNode, fx_name: str) -> None:
        nodes[node.name] = node
        order.append(node.name)
        alias[fx_name] = node.name

    for fx_node in traced.graph.nodes:
        op = fx_node.op

        if op == "placeholder":
            if input_node_name is not None:
                raise NotImplementedError("UNC v0.2.0 supports single-input models only.")
            in_shape = _unbatched_shape(fx_node)
            ir_node = UNCNode(
                name="input",
                op="input",
                inputs=[],
                input_shape=in_shape,
                output_shape=in_shape,
            )
            _add(ir_node, fx_node.name)
            input_node_name = ir_node.name

        elif op == "call_module":
            mod = modules[fx_node.target]
            src_fx = fx_node.args[0]
            src_name = _resolve_input(src_fx, alias)
            src_node = nodes[src_name]
            out_shape = _unbatched_shape(fx_node)

            if isinstance(mod, nn.Linear):
                w = mod.weight.detach().cpu().numpy().astype(np.float32).copy()
                b = (
                    mod.bias.detach().cpu().numpy().astype(np.float32).copy()
                    if mod.bias is not None
                    else np.zeros(mod.out_features, dtype=np.float32)
                )
                _add(
                    UNCNode(
                        name=fx_node.name,
                        op="linear",
                        inputs=[src_name],
                        input_shape=src_node.output_shape,
                        output_shape=out_shape,
                        weight=w,
                        bias=b,
                    ),
                    fx_node.name,
                )

            elif isinstance(mod, nn.Conv2d):
                w = mod.weight.detach().cpu().numpy().astype(np.float32).copy()
                b = (
                    mod.bias.detach().cpu().numpy().astype(np.float32).copy()
                    if mod.bias is not None
                    else np.zeros(mod.out_channels, dtype=np.float32)
                )
                _add(
                    UNCNode(
                        name=fx_node.name,
                        op="conv2d",
                        inputs=[src_name],
                        input_shape=src_node.output_shape,
                        output_shape=out_shape,
                        weight=w,
                        bias=b,
                        kernel_size=_as_pair(mod.kernel_size),
                        stride=_as_pair(mod.stride),
                        padding=_as_pair(mod.padding),
                        dilation=_as_pair(mod.dilation),
                        groups=int(mod.groups),
                    ),
                    fx_node.name,
                )

            elif isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
                if (
                    src_node.op in ("linear", "conv2d")
                    and src_node.pending_bn is None
                    and len(src_fx.users) == 1
                ):
                    src_node.pending_bn = mod
                    alias[fx_node.name] = src_name
                else:
                    raise NotImplementedError(
                        f"BatchNorm '{fx_node.name}' must immediately follow a single-consumer Linear or Conv2d."
                    )

            elif isinstance(mod, nn.ReLU):
                if (
                    src_node.op in ("linear", "conv2d", "add")
                    and not src_node.has_relu
                    and len(src_fx.users) == 1
                ):
                    src_node.has_relu = True
                    alias[fx_node.name] = src_name
                else:
                    _add(
                        UNCNode(
                            name=fx_node.name,
                            op="relu",
                            inputs=[src_name],
                            input_shape=src_node.output_shape,
                            output_shape=out_shape,
                            has_relu=True,
                        ),
                        fx_node.name,
                    )

            elif isinstance(mod, nn.AvgPool2d):
                k = _as_pair(mod.kernel_size)
                s = _as_pair(mod.stride) if mod.stride is not None else k
                p = _as_pair(mod.padding)
                _add(
                    UNCNode(
                        name=fx_node.name,
                        op="avgpool2d",
                        inputs=[src_name],
                        input_shape=src_node.output_shape,
                        output_shape=out_shape,
                        kernel_size=k,
                        stride=s,
                        padding=p,
                    ),
                    fx_node.name,
                )

            elif isinstance(mod, nn.AdaptiveAvgPool2d):
                target_out = _as_pair(mod.output_size)
                if target_out != (1, 1):
                    raise NotImplementedError(
                        f"AdaptiveAvgPool2d with output_size={target_out} is not supported; use (1, 1) or AvgPool2d."
                    )
                _, h, w_sp = src_node.output_shape
                _add(
                    UNCNode(
                        name=fx_node.name,
                        op="avgpool2d",
                        inputs=[src_name],
                        input_shape=src_node.output_shape,
                        output_shape=out_shape,
                        kernel_size=(h, w_sp),
                        stride=(h, w_sp),
                        padding=(0, 0),
                    ),
                    fx_node.name,
                )

            elif isinstance(mod, nn.Flatten):
                _add(
                    UNCNode(
                        name=fx_node.name,
                        op="flatten",
                        inputs=[src_name],
                        input_shape=src_node.output_shape,
                        output_shape=out_shape,
                        start_dim=0,
                        end_dim=len(src_node.output_shape) - 1,
                    ),
                    fx_node.name,
                )

            elif isinstance(mod, (nn.Dropout, nn.Dropout2d, nn.Identity)):
                alias[fx_node.name] = src_name

            elif isinstance(mod, nn.MaxPool2d):
                raise NotImplementedError(
                    "MaxPool2d is non-linear in rate-coded spiking silicon. "
                    "Replace with nn.AvgPool2d for lossless neuromorphic compilation."
                )

            else:
                raise NotImplementedError(
                    f"Unsupported PyTorch module '{type(mod).__name__}' at node '{fx_node.name}'."
                )

        elif op in ("call_function", "call_method"):
            target = fx_node.target
            out_shape = _unbatched_shape(fx_node)

            if target in (operator.add, torch.add, "add"):
                in_a = _resolve_input(fx_node.args[0], alias)
                in_b = _resolve_input(fx_node.args[1], alias)
                if nodes[in_a].output_shape != nodes[in_b].output_shape:
                    raise ValueError(
                        f"Residual Add '{fx_node.name}' shape mismatch: "
                        f"{nodes[in_a].output_shape} vs {nodes[in_b].output_shape}."
                    )
                _add(
                    UNCNode(
                        name=fx_node.name,
                        op="add",
                        inputs=[in_a, in_b],
                        input_shape=out_shape,
                        output_shape=out_shape,
                    ),
                    fx_node.name,
                )

            elif target in (F.relu, torch.relu, "relu"):
                src_fx = fx_node.args[0]
                src_name = _resolve_input(src_fx, alias)
                src_node = nodes[src_name]
                if (
                    src_node.op in ("linear", "conv2d", "add")
                    and not src_node.has_relu
                    and len(src_fx.users) == 1
                ):
                    src_node.has_relu = True
                    alias[fx_node.name] = src_name
                else:
                    _add(
                        UNCNode(
                            name=fx_node.name,
                            op="relu",
                            inputs=[src_name],
                            input_shape=src_node.output_shape,
                            output_shape=out_shape,
                            has_relu=True,
                        ),
                        fx_node.name,
                    )

            elif target in (torch.flatten, "flatten", "view", "reshape"):
                src_name = _resolve_input(fx_node.args[0], alias)
                src_node = nodes[src_name]
                if len(out_shape) == 1:
                    _add(
                        UNCNode(
                            name=fx_node.name,
                            op="flatten",
                            inputs=[src_name],
                            input_shape=src_node.output_shape,
                            output_shape=out_shape,
                            start_dim=0,
                            end_dim=len(src_node.output_shape) - 1,
                        ),
                        fx_node.name,
                    )
                else:
                    raise NotImplementedError(
                        f"Only flatten-to-1D reshape is supported; got output shape {out_shape}."
                    )

            elif target is F.avg_pool2d:
                src_name = _resolve_input(fx_node.args[0], alias)
                k = _as_pair(fx_node.args[1])
                s = _as_pair(fx_node.args[2]) if len(fx_node.args) > 2 else k
                p = _as_pair(fx_node.args[3]) if len(fx_node.args) > 3 else (0, 0)
                _add(
                    UNCNode(
                        name=fx_node.name,
                        op="avgpool2d",
                        inputs=[src_name],
                        input_shape=nodes[src_name].output_shape,
                        output_shape=out_shape,
                        kernel_size=k,
                        stride=s,
                        padding=p,
                    ),
                    fx_node.name,
                )

            elif target is F.adaptive_avg_pool2d:
                src_name = _resolve_input(fx_node.args[0], alias)
                target_out = _as_pair(fx_node.args[1])
                if target_out != (1, 1):
                    raise NotImplementedError("Only global adaptive_avg_pool2d((1, 1)) is supported.")
                _, h, w_sp = nodes[src_name].output_shape
                _add(
                    UNCNode(
                        name=fx_node.name,
                        op="avgpool2d",
                        inputs=[src_name],
                        input_shape=nodes[src_name].output_shape,
                        output_shape=out_shape,
                        kernel_size=(h, w_sp),
                        stride=(h, w_sp),
                        padding=(0, 0),
                    ),
                    fx_node.name,
                )

            elif target in (F.dropout,):
                alias[fx_node.name] = _resolve_input(fx_node.args[0], alias)

            else:
                raise NotImplementedError(
                    f"Unsupported FX op '{target}' at node '{fx_node.name}'."
                )

        elif op == "output":
            src_name = _resolve_input(fx_node.args[0], alias)
            src_node = nodes[src_name]
            out_ir = UNCNode(
                name="output",
                op="output",
                inputs=[src_name],
                input_shape=src_node.output_shape,
                output_shape=src_node.output_shape,
            )
            nodes[out_ir.name] = out_ir
            order.append(out_ir.name)
            output_node_name = out_ir.name

    if input_node_name is None or output_node_name is None:
        raise ValueError("Failed to trace valid input/output boundaries from model.")

    return UNCGraph(
        nodes=nodes,
        order=order,
        input_node=input_node_name,
        output_node=output_node_name,
        input_shape=nodes[input_node_name].output_shape,
        output_shape=nodes[output_node_name].output_shape,
    )
