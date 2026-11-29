"""Warm start of stage 2 from the stage-1 policy by network surgery (numpy, on Brax-PPO-shaped parameter trees).

Stage-1 policy: obs (n_obs) -> [loc (12), scale_pre (12)] (Brax tanh-Normal head). Stage 2 appends n_new observation
features at the END and 17 upper-body residual actions after the 12 leg actions:
  * first layer: zero rows for the new inputs  -> hidden activations unchanged by the new features;
  * last layer: loc rows [legs copied | upper zeros]; scale rows [legs copied | upper zeros with bias new_scale_bias]
    -> at step 0 the legs act EXACTLY like stage 1 and the upper-body residual is 0 (the kinematic copy), with a small
    exploration std (softplus(-2) ~ 0.13).
The critic gets the same input widening (value unchanged). Observation normaliser: new dims mean 0, std 1.
"""
from __future__ import annotations

import copy

import numpy as np


def _layers(params):
    p = params["params"]
    return sorted(p, key=lambda k: int(k.split("_")[-1]))


def widen_inputs(kernel, n_new: int):
    k = np.asarray(kernel)
    return np.concatenate([k, np.zeros((n_new, k.shape[1]), k.dtype)], axis=0)


def policy_surgery(policy_params, n_old_act: int = 12, n_new_act: int = 29, n_new_obs: int = 109,
                   new_scale_bias: float = -2.0):
    out = copy.deepcopy(policy_params)
    names = _layers(out)
    first, last = out["params"][names[0]], out["params"][names[-1]]
    first["kernel"] = widen_inputs(first["kernel"], n_new_obs)
    K, b = np.asarray(last["kernel"]), np.asarray(last["bias"])
    if K.shape[1] != 2 * n_old_act:
        raise ValueError(f"last layer has {K.shape[1]} outputs, expected 2 x {n_old_act}")
    h, add = K.shape[0], n_new_act - n_old_act
    zk, zb = np.zeros((h, add), K.dtype), np.zeros(add, b.dtype)
    last["kernel"] = np.concatenate([K[:, :n_old_act], zk, K[:, n_old_act:], zk], axis=1)
    last["bias"] = np.concatenate([b[:n_old_act], zb, b[n_old_act:], zb + new_scale_bias])
    return out


def value_surgery(value_params, n_new_obs: int = 109):
    out = copy.deepcopy(value_params)
    first = out["params"][_layers(out)[0]]
    first["kernel"] = widen_inputs(first["kernel"], n_new_obs)
    return out


def extend_normalizer(mean, std, summed_variance, count: float, n_new: int):
    m = np.concatenate([np.asarray(mean), np.zeros(n_new)])
    s = np.concatenate([np.asarray(std), np.ones(n_new)])
    sv = np.concatenate([np.asarray(summed_variance), np.full(n_new, float(count))])
    return m, s, sv
