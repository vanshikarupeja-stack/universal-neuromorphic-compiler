from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import nir
import torch
import torch.nn as nn

from unc.frontend import UNCGraph, UNCNode, extract_graph
from unc.nir_export import save_and_verify, to_nir
from unc.passes import (
    balance_thresholds_pass,
    eval_ir_fp32,
    fold_batchnorm_pass,
    quantize_weights_pass,
)
from unc.profiler import ProfileReport, predict_snn, simulate_and_profile

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "CompileResult",
    "ProfileReport",
    "UNCGraph",
    "UNCNode",
    "compile",
    "eval_ir_fp32",
    "predict_snn",
]


@dataclass
class CompileResult:
    ir_graph: UNCGraph
    nir_graph: nir.NIRGraph
    report: ProfileReport
    output_path: Optional[str] = None


def compile(
    model: nn.Module,
    sample_input: torch.Tensor,
    *,
    calibration_data: Optional[torch.Tensor] = None,
    bits: Optional[int] = 8,
    per_channel: bool = False,
    beta: float = 0.9,
    dt: float = 1.0,
    tau_mode: str = "exact",
    timesteps: int = 32,
    output_spiking: bool = True,
    output_path: Optional[Union[str, Path]] = None,
) -> CompileResult:
    """Compile a standard PyTorch model (MLP, CNN, or ResNet) into a verified NIR (.nir) graph."""
    ir_graph = extract_graph(model, sample_input)
    ir_graph = fold_batchnorm_pass(ir_graph)
    if calibration_data is not None:
        ir_graph = balance_thresholds_pass(ir_graph, calibration_data)
    if bits is not None:
        ir_graph = quantize_weights_pass(ir_graph, bits=bits, per_channel=per_channel)

    nir_graph = to_nir(
        ir_graph,
        beta=beta,
        dt=dt,
        tau_mode=tau_mode,
        output_spiking=output_spiking,
    )
    saved_path: Optional[str] = None
    if output_path is not None:
        nir_graph = save_and_verify(nir_graph, output_path)
        saved_path = str(output_path)

    eval_data = calibration_data if calibration_data is not None else sample_input
    report = simulate_and_profile(
        ir_graph,
        eval_data,
        timesteps=timesteps,
        beta=beta,
        output_spiking=output_spiking,
    )
    return CompileResult(
        ir_graph=ir_graph,
        nir_graph=nir_graph,
        report=report,
        output_path=saved_path,
    )
