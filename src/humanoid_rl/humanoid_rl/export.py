"""Export a trained actor (Brax PPO params, stage 1) to (a) JSON for the numpy-free runtime and (b) ONNX.

Brax PPO params = (normalizer_params, policy_params, value_params). The policy MLP layers are
policy_params["params"]["hidden_<k>"]{"kernel" (in, out), "bias"}; the last layer outputs 2 * n_act (loc, scale of a
tanh-Normal): the deterministic action is tanh(loc), so only the first n_act outputs are exported.
Observation normalisation: (obs - mean) / std from the running statistics (std clipped below at 1e-6).
Stage 2 (rsl_rl, PyTorch) exports with torch.onnx; ONNX -> JSON uses onnx_to_json() below.
"""
from __future__ import annotations

import json

import numpy as np


def actor_from_brax(policy_params: dict, n_act: int):
    layers = policy_params["params"]
    keys = sorted(layers, key=lambda k: int(k.split("_")[-1]))
    W = [np.asarray(layers[k]["kernel"], float) for k in keys]
    B = [np.asarray(layers[k]["bias"], float) for k in keys]
    W[-1], B[-1] = W[-1][:, :n_act], B[-1][:n_act]            # loc only
    return W, B


def to_json(path, W, B, activation="swish", obs_mean=None, obs_std=None, meta=None):
    n_in = W[0].shape[0]
    mean = np.zeros(n_in) if obs_mean is None else np.asarray(obs_mean, float)
    std = np.ones(n_in) if obs_std is None else np.maximum(np.asarray(obs_std, float), 1e-6)
    d = {"weights": [w.tolist() for w in W], "biases": [b.tolist() for b in B], "activation": activation,
         "obs_mean": mean.tolist(), "obs_std": std.tolist(), "output": "tanh", "meta": meta or {}}
    with open(path, "w") as f:
        json.dump(d, f)


def to_onnx(path, W, B, activation="swish", obs_mean=None, obs_std=None):
    """obs (1, n_in) float32 -> action (1, n_act) = tanh(MLP((obs - mean) / std)). Needs the `onnx` package."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    n_in, n_out = W[0].shape[0], W[-1].shape[1]
    mean = np.zeros(n_in) if obs_mean is None else np.asarray(obs_mean, float)
    std = np.ones(n_in) if obs_std is None else np.maximum(np.asarray(obs_std, float), 1e-6)
    init = [numpy_helper.from_array(mean.astype(np.float32), "mean"), numpy_helper.from_array(std.astype(np.float32), "std")]
    nodes = [helper.make_node("Sub", ["obs", "mean"], ["x0c"]), helper.make_node("Div", ["x0c", "std"], ["h0"])]
    h = "h0"
    for k, (w, b) in enumerate(zip(W, B)):
        init += [numpy_helper.from_array(w.astype(np.float32), f"W{k}"), numpy_helper.from_array(b.astype(np.float32), f"B{k}")]
        nodes.append(helper.make_node("Gemm", [h, f"W{k}", f"B{k}"], [f"z{k}"]))
        if k < len(W) - 1:
            if activation in ("swish", "silu"):
                nodes += [helper.make_node("Sigmoid", [f"z{k}"], [f"s{k}"]), helper.make_node("Mul", [f"z{k}", f"s{k}"], [f"a{k}"])]
            elif activation == "elu":
                nodes.append(helper.make_node("Elu", [f"z{k}"], [f"a{k}"]))
            elif activation == "tanh":
                nodes.append(helper.make_node("Tanh", [f"z{k}"], [f"a{k}"]))
            else:
                nodes.append(helper.make_node("Relu", [f"z{k}"], [f"a{k}"]))
            h = f"a{k}"
        else:
            nodes.append(helper.make_node("Tanh", [f"z{k}"], ["action"]))
    g = helper.make_graph(nodes, "g1_plus_actor", [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, n_in])],
                          [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, n_out])], init)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(m)
    onnx.save(m, path)


def onnx_to_json(onnx_path, json_path, activation):
    """Plain Sub/Div/Gemm/activation/Tanh MLP ONNX (to_onnx's layout; stage-2 exports must match it) -> JSON."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(onnx_path)
    t = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    k, W, B = 0, [], []
    while f"W{k}" in t:
        W.append(t[f"W{k}"].astype(float))
        B.append(t[f"B{k}"].astype(float))
        k += 1
    to_json(json_path, W, B, activation, t.get("mean"), t.get("std"))
