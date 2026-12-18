import nir
import numpy as np
import pytest
import torch
import torch.nn as nn

import unc
from unc.frontend import extract_graph
from unc.passes import balance_thresholds_pass, eval_ir_fp32, fold_batchnorm_pass


def _make_mlp():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


class _TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(16, 10),
        )

    def forward(self, x):
        return self.net(x)


class _TinyResNet(nn.Module):
    """Tests both identity skip connections and 1x1 strided projection shortcuts."""

    def __init__(self):
        super().__init__()
        self.stem_conv = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm2d(8)
        self.stem_relu = nn.ReLU()

        # Block 1: Identity skip connection (triggers Scale branch harmonization)
        self.conv1 = nn.Conv2d(8, 8, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(8, 8, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(8)
        self.relu2 = nn.ReLU()

        # Block 2: 1x1 strided projection shortcut
        self.conv3 = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(16)
        self.relu3 = nn.ReLU()
        self.conv4 = nn.Conv2d(16, 16, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(16)
        self.downsample_conv = nn.Conv2d(8, 16, kernel_size=1, stride=2)
        self.downsample_bn = nn.BatchNorm2d(16)
        self.relu4 = nn.ReLU()

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(16, 10)

    def forward(self, x):
        x = self.stem_relu(self.stem_bn(self.stem_conv(x)))

        identity = x
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        x = self.relu2(out + identity)

        skip = self.downsample_bn(self.downsample_conv(x))
        out = self.relu3(self.bn3(self.conv3(x)))
        out = self.bn4(self.conv4(out))
        x = self.relu4(out + skip)

        x = self.flatten(self.pool(x))
        return self.fc(x)


def test_batchnorm_folding_equivalence():
    torch.manual_seed(0)
    model = _make_mlp()
    model.train()
    _ = model(torch.randn(16, 1, 28, 28))
    model.eval()

    x = torch.randn(4, 1, 28, 28)
    with torch.no_grad():
        expected = model(x).numpy()

    ir = fold_batchnorm_pass(extract_graph(model, x))
    assert ir.folded_batchnorms == 1
    actual = eval_ir_fp32(ir, x)
    np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_multilayer_threshold_balancing_equivalence():
    torch.manual_seed(10)
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(64, 32),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.Linear(32, 6),
    )
    model.train()
    _ = model(torch.randn(32, 64))
    model.eval()

    x = torch.randn(16, 64)
    with torch.no_grad():
        expected = model(x).numpy()

    ir = balance_thresholds_pass(fold_batchnorm_pass(extract_graph(model, x)), x)
    actual = eval_ir_fp32(ir, x)
    np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_4bit_quantization_levels():
    torch.manual_seed(1)
    model = _make_mlp().eval()
    x = torch.randn(8, 1, 28, 28)
    result = unc.compile(model, x, bits=4)
    unique_vals = np.unique(result.ir_graph.layers[0].weight)
    assert len(unique_vals) <= 15


def test_nir_per_neuron_shapes_and_roundtrip(tmp_path):
    torch.manual_seed(2)
    model = _make_mlp().eval()
    x = torch.randn(8, 1, 28, 28)
    out_file = tmp_path / "mnist_mlp.nir"

    result = unc.compile(
        model,
        x,
        calibration_data=x,
        bits=8,
        beta=0.9,
        output_path=out_file,
    )
    assert out_file.exists()
    lif_0 = result.nir_graph.nodes["lif_0"]
    lif_1 = result.nir_graph.nodes["lif_1"]
    assert lif_0.tau.shape == (128,)
    assert lif_0.v_threshold.shape == (128,)
    assert lif_1.tau.shape == (10,)
    assert result.ir_graph.threshold_balanced is True
    assert result.report.ann_macs_per_sample == (784 * 128 + 128 * 10)


def test_cnn_conv2d_bn2d_avgpool_nir_roundtrip(tmp_path):
    torch.manual_seed(3)
    model = _TinyCNN()
    model.train()
    _ = model(torch.randn(16, 1, 16, 16))
    model.eval()

    x = torch.randn(8, 1, 16, 16)
    with torch.no_grad():
        expected = model(x).numpy()

    # Exact FP32 equivalence after Conv2d BN folding + threshold balancing
    ir = balance_thresholds_pass(fold_batchnorm_pass(extract_graph(model, x)), x)
    assert ir.folded_batchnorms == 2
    np.testing.assert_allclose(eval_ir_fp32(ir, x), expected, atol=1e-4)

    # Full compile + HDF5 round-trip + spatial SynOp profiling
    out_file = tmp_path / "tiny_cnn.nir"
    result = unc.compile(
        model,
        x,
        calibration_data=x,
        bits=8,
        per_channel=True,
        beta=0.95,
        timesteps=16,
        output_spiking=False,
        output_path=out_file,
    )
    assert out_file.exists()
    node_types = {type(n) for n in result.nir_graph.nodes.values()}
    assert nir.Conv2d in node_types
    assert nir.AvgPool2d in node_types
    assert nir.Flatten in node_types
    assert nir.Affine in node_types
    assert nir.LIF in node_types
    assert result.nir_graph.nodes["lif_0"].tau.shape == (8, 16, 16)
    assert result.report.ann_macs_per_sample > 0
    assert result.report.snn_energy_nj > 0

    preds = unc.predict_snn(result.ir_graph, x, timesteps=16, beta=0.95, output_spiking=False)
    assert preds.shape == (8, 10)


def test_resnet_residual_branch_scale_harmonization(tmp_path):
    torch.manual_seed(4)
    model = _TinyResNet()
    model.train()
    _ = model(torch.randn(16, 1, 16, 16))
    model.eval()

    x = torch.randn(8, 1, 16, 16)
    with torch.no_grad():
        expected = model(x).numpy()

    # Prove exact FP32 equivalence across identity + strided residual skip blocks
    ir = balance_thresholds_pass(fold_batchnorm_pass(extract_graph(model, x)), x)
    assert ir.folded_batchnorms == 6
    np.testing.assert_allclose(eval_ir_fp32(ir, x), expected, atol=1e-4)

    # Export to NIR and verify multi-edge fan-in & Scale harmonization nodes
    out_file = tmp_path / "tiny_resnet.nir"
    result = unc.compile(
        model,
        x,
        calibration_data=x,
        bits=8,
        per_channel=True,
        beta=0.95,
        timesteps=16,
        output_spiking=False,
        output_path=out_file,
    )
    assert out_file.exists()
    assert any(isinstance(n, nir.Scale) for n in result.nir_graph.nodes.values())

    # Verify residual merge nodes genuinely receive 2 incoming NIR edges
    fan_in = {}
    for _src, dst in result.nir_graph.edges:
        fan_in[dst] = fan_in.get(dst, 0) + 1
    assert any(count == 2 for count in fan_in.values())


def test_per_channel_quantization_reduces_mse():
    torch.manual_seed(5)
    model = nn.Sequential(nn.Conv2d(1, 8, kernel_size=3, padding=1), nn.ReLU()).eval()
    with torch.no_grad():
        # Create heterogeneous channel magnitudes where per-channel INT8 wins sharply
        model[0].weight[0] *= 50.0
    x = torch.randn(4, 1, 8, 8)

    res_tensor = unc.compile(model, x, bits=8, per_channel=False)
    res_channel = unc.compile(model, x, bits=8, per_channel=True)
    assert res_channel.report.mean_quant_mse < res_tensor.report.mean_quant_mse


def test_maxpool2d_raises_clear_hardware_error():
    model = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1),
        nn.MaxPool2d(2),
    ).eval()
    x = torch.randn(2, 1, 8, 8)
    with pytest.raises(NotImplementedError, match="MaxPool2d"):
        extract_graph(model, x)
