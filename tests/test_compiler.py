import numpy as np
import torch
import torch.nn as nn

import unc
from unc.frontend import extract_graph
from unc.passes import fold_batchnorm_pass


def _make_mlp():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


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

    h = x.view(4, -1).numpy()
    h = np.maximum(0.0, h @ ir.layers[0].weight.T + ir.layers[0].bias)
    actual = h @ ir.layers[1].weight.T + ir.layers[1].bias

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
