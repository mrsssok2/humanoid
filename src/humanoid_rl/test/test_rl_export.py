"""Export path (unit tests, written with the code): Brax-shaped params -> JSON (numpy-free runtime) and ONNX agree."""
from __future__ import annotations

import numpy as np
import pytest

from humanoid_rl.export import actor_from_brax, onnx_to_json, to_json, to_onnx
from humanoid_rl.runtime.mlp import MLP


def brax_params(rng, sizes, n_act):
    out = sizes[1:-1] + [2 * n_act]
    layers, n = {}, sizes[0]
    for k, m in enumerate(out):
        layers[f"hidden_{k}"] = {"kernel": rng.normal(size=(n, m)) * 0.3, "bias": rng.normal(size=m) * 0.1}
        n = m
    return {"params": layers}


def test_json_runtime_matches_numpy(tmp_path):
    rng = np.random.default_rng(1)
    W, B = actor_from_brax(brax_params(rng, [104, 64, 32, 31], 31), 31)
    mean, std = rng.normal(size=104), rng.uniform(0.5, 2, 104)
    to_json(tmp_path / "p.json", W, B, "swish", mean, std)
    net = MLP.from_json(tmp_path / "p.json")
    x = rng.normal(size=104)
    h = (x - mean) / std
    for i, (w, b) in enumerate(zip(W, B)):
        h = h @ w + b
        if i < len(W) - 1:
            h = h / (1 + np.exp(-h))
    assert len(W[-1][0]) == 31
    assert np.allclose(np.tanh(net(x.tolist())), np.tanh(h), atol=1e-9)


def test_onnx_matches_json_runtime(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    rng = np.random.default_rng(2)
    W, B = actor_from_brax(brax_params(rng, [104, 64, 32, 31], 31), 31)
    mean, std = rng.normal(size=104), rng.uniform(0.5, 2, 104)
    to_onnx(str(tmp_path / "p.onnx"), W, B, "swish", mean, std)
    onnx_to_json(str(tmp_path / "p.onnx"), tmp_path / "q.json", "swish")
    x = rng.normal(size=104).astype(np.float32)
    y_onnx = ort.InferenceSession(str(tmp_path / "p.onnx")).run(None, {"obs": x[None]})[0][0]
    y_json = np.tanh(MLP.from_json(tmp_path / "q.json")(x.astype(float).tolist()))
    assert np.allclose(y_onnx, y_json, atol=1e-4)
