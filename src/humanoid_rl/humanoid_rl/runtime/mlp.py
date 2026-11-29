"""Numpy-free policy runtime (pure Python): the exported actor MLP, for a robot-side process with no numpy / torch /
jax. Weights come from a JSON export (export_json in scripts/rl_export.py, alongside the ONNX file):
{"weights": [[in x out]...], "biases": [[out]...], "activation": "elu" | "swish" | "tanh" | "relu", "obs_mean", "obs_std"}.
A 104 -> 256 -> 128 -> 31 MLP is ~60k multiply-adds per step: fine at 50 Hz in CPython (measure on the target).
"""
from __future__ import annotations

import json
import math


def _act(name):
    if name == "elu":
        return lambda v: v if v > 0.0 else math.expm1(v)
    if name == "tanh":
        return math.tanh
    if name in ("swish", "silu"):          # Brax PPO default (flax linen.swish)
        return lambda v: v / (1.0 + math.exp(-v)) if v > -60.0 else 0.0
    if name == "relu":
        return lambda v: v if v > 0.0 else 0.0
    raise ValueError(f"unknown activation {name!r}")


class MLP:
    def __init__(self, weights, biases, activation="elu", obs_mean=None, obs_std=None):
        if len(weights) != len(biases) or not weights:
            raise ValueError("need matching, non-empty weights / biases")
        for w, b in zip(weights, biases):
            if any(len(row) != len(b) for row in w):
                raise ValueError("weight rows must match the bias size")
        self.W = [[list(map(float, row)) for row in w] for w in weights]
        self.B = [list(map(float, b)) for b in biases]
        self.f = _act(activation)
        n_in = len(self.W[0])
        self.mean = list(obs_mean) if obs_mean is not None else [0.0] * n_in
        self.std = list(obs_std) if obs_std is not None else [1.0] * n_in

    @classmethod
    def from_json(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        return cls(d["weights"], d["biases"], d.get("activation", "elu"), d.get("obs_mean"), d.get("obs_std"))

    def __call__(self, x):
        if len(x) != len(self.W[0]):
            raise ValueError(f"expected {len(self.W[0])} inputs, got {len(x)}")
        h = [(float(v) - m) / s for v, m, s in zip(x, self.mean, self.std)]
        last = len(self.W) - 1
        for k, (w, b) in enumerate(zip(self.W, self.B)):
            out = list(b)
            for i, hi in enumerate(h):
                if hi != 0.0:
                    row = w[i]
                    for j in range(len(out)):
                        out[j] += hi * row[j]
            h = out if k == last else [self.f(v) for v in out]
        return h
