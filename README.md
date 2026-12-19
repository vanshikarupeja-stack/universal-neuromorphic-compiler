# Universal Neuromorphic Compiler (`unc`)

[![CI](https://github.com/vanshikarupeja-stack/universal-neuromorphic-compiler/actions/workflows/ci.yml/badge.svg)](https://github.com/vanshikarupeja-stack/universal-neuromorphic-compiler/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vanshikarupeja-stack/universal-neuromorphic-compiler/blob/main/speech_resnet_to_nir.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

*Compile standard PyTorch MLPs, CNNs, and ResNets directly into hardware-agnostic Neuromorphic Intermediate Representation (`.nir`)—no manual spiking rewrites, no vendor SDK lock-in.*

Neuromorphic silicon promises orders-of-magnitude lower edge inference energy than GPUs, yet adoption is stalled by software fragmentation: every chipmaker pushes proprietary SDKs, while open downstream compilers struggle to ingest branching PyTorch models. `unc` fills the missing middle layer—an optimizing `torch.fx` DAG compiler that lowers trained PyTorch models into type-checked, quantized, scale-harmonized [NIR](https://neuroir.org) graphs.

---

## Compiler Architecture (`v0.2.0`)

```mermaid
flowchart TD
    A["Standard PyTorch Model<br/>(Conv2d, BatchNorm2d, AvgPool2d, Linear, ReLU, Residual Add)"] --> B["1. FX DAG Frontend (unc.frontend)<br/>torch.fx.symbolic_trace + ShapeProp"]
    B --> C["2. BatchNorm Folding (unc.passes)<br/>Fuses 2D/4D BatchNorm into Linear & Conv2d weights"]
    C --> D["3. DAG Threshold Balancing & Branch Harmonization (unc.passes)<br/>Diehl calibration + automatic nir.Scale insertion on skip paths"]
    D --> E["4. Symmetric Fixed-Point Quantization (unc.passes)<br/>2–16 bit per-tensor or per-output-channel weights"]
    E --> F["5. Type-Checked NIR Lowering (unc.nir_export)<br/>Conv2d, AvgPool2d, Flatten, Scale, Affine, LIF + HDF5 round-trip check"]
    F --> G["6. Spatial SynOp Profiler (unc.profiler)<br/>4D DAG LIF simulation & 45nm CMOS energy audit"]
```

### Key Technical Contribution: Residual Branch Scale Harmonization
Standard data-based threshold normalization (Diehl et al.) breaks on residual skip connections (`y = Conv(x) + x`) because the convolutional path and identity shortcut arrive at the `Add` node at different activation scales. `unc` tracks activation scales across the entire `torch.fx` DAG: single-consumer parametric branches absorb target scales directly into weights/biases (zero overhead), while mismatched identity shortcuts receive an automatically synthesized `nir.Scale` node—preserving exact FP32 mathematical equivalence across arbitrary ResNet depths.

---

## Verified Benchmark 1: Google Speech Commands ResNet (`v0.2.0`)

Reproduce end-to-end on a free Colab T4 GPU using [`speech_resnet_to_nir.ipynb`](speech_resnet_to_nir.ipynb) (click **Open In Colab** above).

* **Task & Model:** 10-class edge keyword spotting (Google Speech Commands v0.02: 30,769 train / 4,074 official test utterances) using a compact 2D-spectrogram **SpeechResNet** (`Conv2d`, 9 `BatchNorm2d`, `AvgPool2d`, global `AdaptiveAvgPool2d`, 1 identity skip block, 2 strided `1x1` projection skip blocks, `Linear`)
* **Compiled Artifact:** `speech_resnet.nir` (**489.1 KB**, 9 folded `BatchNorm2d` layers, 23 NIR nodes, 25 NIR edges, type-checked & HDF5 round-trip verified)
* **Baseline PyTorch FP32 Test Accuracy:** **90.77%** (`14,548.7 nJ` analytical compute energy / sample)

### Accuracy vs. Compute Energy Pareto Frontier (8-bit Per-Channel Quantized SNN)

| Calibration Percentile | Timesteps (`T`) | Compiled INT8 SNN Accuracy | Delta vs. FP32 | Mean Spike Activity | Est. Energy / Sample (45nm)* | Energy Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `99.9` | `T=16` | 64.73% | -26.04% | 3.84% | 2,900.7 nJ | **5.0x lower** |
| `99.9` | `T=32` | 82.45% | -8.32% | 4.55% | 5,686.4 nJ | **2.6x lower** |
| `99.9` | `T=64` | **88.07%** | **-2.70%** | 4.92% | 11,421.8 nJ | **1.3x lower** |
| `99.0` | `T=16` | 80.31% | -10.46% | 9.02% | 5,178.8 nJ | **2.8x lower** |
| `99.0` | `T=32` | **87.48%** | **-3.29%** | 9.67% | 10,323.5 nJ | **1.4x lower** |

### Ablation: Residual Branch Scale Harmonization (`percentile=99.0`, `bits=8`, `T=32`)

On the identity residual block, `unc` automatically synthesized `scale_add_harmonize_1` (`scale = 0.615`). Disabling branch harmonization degrades both compiled IR accuracy and live spiking inference:

| Compiler Configuration | Compiled INT8 IR Accuracy | Compiled SNN Accuracy (`T=32`) |
| :--- | :---: | :---: |
| **With UNC Scale Harmonization (`nir.Scale = 0.615`)** | **91.02%** | **87.48%** (**+3.02%**) |
| Without Scale Harmonization (naive `1.0` skip) | 89.81% | 84.46% |

---

## Verified Benchmark 2: MNIST MLP (`v0.1.0`)

Reproduce in ~45 seconds using [`mnist_to_nir.ipynb`](mnist_to_nir.ipynb).

* **Model & Artifact:** 3-layer PyTorch MLP (`784 -> 256 -> 256 -> 10`, 2 folded `BatchNorm1d` layers) → `mnist_mlp.nir` (482.4 KB, 8 NIR nodes)
* **Result:** **97.60% FP32 → 96.90% compiled 8-bit SNN** (`-0.70%` drop, `12.83%` spike activity, **2.5x lower** analytical compute energy at `T=12`)

*\*Analytical compute energy follows Horowitz (ISSCC 2014) 45nm CMOS reference figures: `4.6 pJ` per FP32 MAC (including static continuous-input Layer 0 projection) vs. `0.9 pJ` per spike-triggered SynOp accumulate (AC). Physical chip power also depends on memory hierarchy and routing overhead.*

---

## Quickstart

Install directly from GitHub:

```bash
pip install git+[https://github.com/vanshikarupeja-stack/universal-neuromorphic-compiler.git](https://github.com/vanshikarupeja-stack/universal-neuromorphic-compiler.git)
```

Compile any supported PyTorch MLP, CNN, or ResNet to `.nir`:

```python
import torch
import torch.nn as nn
import unc

model = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1),
    nn.BatchNorm2d(16),
    nn.ReLU(),
    nn.AvgPool2d(2),
    nn.AdaptiveAvgPool2d((1, 1)),
    nn.Flatten(),
    nn.Linear(16, 10),
).eval()

sample_x = torch.randn(16, 1, 32, 32)
result = unc.compile(
    model,
    sample_input=sample_x[:4],
    calibration_data=sample_x,
    bits=8,
    per_channel=True,
    beta=0.999,
    timesteps=32,
    output_spiking=False,
    output_path="model.nir",
)

print(result.report.to_markdown())
```

---

## Repository Structure

```text
universal-neuromorphic-compiler/
├── unc/
│   ├── __init__.py            # Public unc.compile(), eval_ir_fp32(), predict_snn() API
│   ├── frontend.py            # torch.fx DAG tracer & ShapeProp typed IR
│   ├── passes.py              # 2D/4D BN folding, residual branch scale harmonization, quantization
│   ├── nir_export.py          # Type-checked NIR lowering (Conv2d, AvgPool2d, Scale, LIF) & HDF5 check
│   └── profiler.py            # 4D DAG LIF simulator & MAC/SynOp energy estimator
├── tests/
│   └── test_compiler.py       # Automated pytest suite (GitHub Actions CI)
├── speech_resnet_to_nir.ipynb # End-to-end Google Speech Commands ResNet benchmark
├── mnist_to_nir.ipynb         # End-to-end MNIST MLP benchmark
├── genesis.py                 # Original single-file prototype (archived)
└── pyproject.toml             # Package metadata
```

---

## Supported Ops & Roadmap

**Shipped in `v0.2.0`:**
* **Ops:** `nn.Conv2d`, `nn.BatchNorm2d`, `nn.BatchNorm1d`, `nn.AvgPool2d`, global `nn.AdaptiveAvgPool2d((1, 1))`, `nn.Flatten`, `nn.Linear`, `nn.ReLU`, `nn.Dropout`, and residual `Add` skip connections (identity & strided projection shortcuts)
* **Passes:** Exact 2D/4D BatchNorm folding, DAG threshold balancing with automatic `nir.Scale` residual branch harmonization, per-tensor & per-channel fixed-point quantization (2–16 bit), exact/Euler LIF `tau` & `R` gain matching, strict HDF5 `.nir` round-trip verification

**Planned Milestones:**
* `v0.3.0`: Cross-backend execution tests (`snnTorch` / `Sinabs` / `Norse`) & ultra-low-bit (2–4 bit) surrogate-gradient quantization-aware fine-tuning
* `v0.4.0`: Hardware-in-the-loop analog noise & device-mismatch calibration targeting open neuromorphic silicon (Intel Loihi 2, SpiNNaker2, SynSense Speck, open FPGA backends via NIR)

---

## Running Tests Locally

```bash
git clone [https://github.com/vanshikarupeja-stack/universal-neuromorphic-compiler.git](https://github.com/vanshikarupeja-stack/universal-neuromorphic-compiler.git)
cd universal-neuromorphic-compiler
pip install -e ".[dev]"
pytest -v
```

## License

Released under the [MIT License](LICENSE).
