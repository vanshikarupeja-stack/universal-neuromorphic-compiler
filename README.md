# Universal Neuromorphic Compiler (`unc`)

[![CI](https://github.com/vanshikarupeja-stack/universal-neuromorphic-compiler/actions/workflows/ci.yml/badge.svg)](https://github.com/vanshikarupeja-stack/universal-neuromorphic-compiler/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vanshikarupeja-stack/universal-neuromorphic-compiler/blob/main/mnist_to_nir.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)

**Compile standard PyTorch models directly into hardware-agnostic Neuromorphic Intermediate Representation (`.nir`)—no `snnTorch` rewrites, no vendor lock-in.**

Neuromorphic hardware promises orders-of-magnitude lower inference energy than cloud GPUs, but the ecosystem is fragmented across proprietary chip SDKs and specialist spiking frameworks. `unc` bridges mainstream PyTorch and open [NIR](https://neuroir.org/) silicon targets through explicit, hardware-aware compiler passes.

---

## Compiler Pipeline (`v0.1.0`)

```text
Standard PyTorch nn.Module (Linear / BatchNorm1d / ReLU)
        │
        ▼
  [1] Frontend Tracer (unc.frontend)        ──► Execution-order typed IR (CPU-safe)
        │
        ▼
  [2] BatchNorm Folding (unc.passes)        ──► Eliminates FP BatchNorm for analog crossbars
        │
        ▼
  [3] Threshold Balancing (unc.passes)      ──► Data-based normalization (Diehl et al.)
        │
        ▼
  [4] Weight Quantization (unc.passes)      ──► Symmetric fixed-point (4-bit / 8-bit conductance)
        │
        ▼
  [5] NIR Lowering & Check (unc.nir_export) ──► Per-neuron LIF shapes + HDF5 round-trip verification
        │
        ▼
  [6] SynOp Profiler (unc.profiler)         ──► Pure-NumPy LIF simulation & 45nm energy audit
```

---

## Quickstart

Install directly from GitHub:

```bash
pip install git+https://github.com/vanshikarupeja-stack/universal-neuromorphic-compiler.git
```

```python
import torch
import torch.nn as nn
import unc

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Linear(256, 10),
).eval()

sample_x = torch.randn(8, 1, 28, 28)

result = unc.compile(
    model,
    sample_input=sample_x,
    calibration_data=sample_x,
    bits=8,
    beta=0.99,
    timesteps=12,
    output_path="model.nir",
)

print(result.report.to_markdown())
```

---

## Verified MNIST Benchmark (`v0.1.0`)

Reproduce end-to-end in ~45 seconds using [`mnist_to_nir.ipynb`](mnist_to_nir.ipynb) (or click **Open In Colab** above).

* **Model:** Standard 3-layer PyTorch MLP (`784 -> 256 -> 256 -> 10`) with 2 `BatchNorm1d` layers
* **Compilation Settings:** 2 folded BatchNorm layers, data-calibrated threshold balancing, 8-bit symmetric weight quantization, `beta=0.99`, `T=12` timesteps
* **Artifact:** `mnist_mlp.nir` (`482.4 KB`, HDF5 round-trip verified across 8 NIR nodes)

| Metric | Standard PyTorch (FP32) | UNC Compiled (8-bit Spiking IR) |
|---|---|---|
| MNIST Test Accuracy | 97.60% | 96.90% (-0.70% drop) |
| Compute Ops / Sample | 268,800 MACs | 554,596.4 SynOps |
| Mean Spike Activity | Dense (100% active) | 12.83% active / step |
| Est. Energy / Sample (45nm CMOS)* | 1,236.48 nJ | 499.14 nJ (**2.5x lower**) |
| Mean Quantization MSE | 0.0 | `8.92e-07` |

*\*Analytical compute energy estimate using Horowitz (ISSCC 2014) 45nm CMOS reference figures (4.6 pJ/FP32 MAC vs. 0.9 pJ/SynOp AC). Physical chip power depends on memory hierarchy and routing overhead.*

---

## Repository Structure

```text
universal-neuromorphic-compiler/
├── unc/
│   ├── __init__.py       # Public unc.compile() API
│   ├── frontend.py       # PyTorch execution-order tracer & typed IR
│   ├── passes.py         # BatchNorm folding, threshold balancing, quantization
│   ├── nir_export.py     # Shape-validated NIR lowering & HDF5 round-trip check
│   └── profiler.py       # Pure-NumPy LIF simulator & SynOp energy estimator
├── tests/
│   └── test_compiler.py  # Pytest suite (automated via GitHub Actions CI)
├── mnist_to_nir.ipynb    # Reproducible end-to-end MNIST benchmark notebook
├── genesis.py            # Original single-file prototype (archived for reference)
└── pyproject.toml        # Packaging metadata
```

---

## Current Scope & Roadmap

**Supported in `v0.1.0`:**
* Layers: `nn.Linear`, `nn.BatchNorm1d`, `nn.ReLU`, `nn.Flatten`, `nn.Dropout`
* Passes: Exact BatchNorm folding, percentile threshold balancing, 2-to-16-bit symmetric quantization, exact/Euler LIF $\tau$ conversion, HDF5 `.nir` verification

**Planned Milestones:**
* `v0.2.0`: `Conv2d`, `BatchNorm2d`, pooling, and residual skip-connection lowering to NIR
* `v0.3.0`: Surrogate-gradient quantization-aware fine-tuning for ultra-low-bit (2–4 bit) analog weights
* `v0.4.0`: Hardware-in-the-loop noise and device-mismatch calibration for open neuromorphic targets (e.g., Loihi 2 / SpiNNaker2 / open FPGA backends via NIR)

---

## Running Tests Locally

```bash
git clone https://github.com/vanshikarupeja-stack/universal-neuromorphic-compiler.git
cd universal-neuromorphic-compiler
pip install -e ".[dev]"
pytest -v
```

## License

Released under the [MIT License](LICENSE).
