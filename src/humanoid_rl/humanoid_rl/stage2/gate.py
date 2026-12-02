"""The safety gate's own clamp + rate limit inside the stage-2 training env (flag --gate-in-env, default off; INC-0071).
Live, humanoid_safety.rl_gate.RLGate clamps every target to the URDF + safety.yaml limits and moves each joint by at most
cap / rate_hz per tick; p021M never trained with that, and 216 of its 278 targets before the run-2 fall were rate-limited.
gate_step is RLGate._move (ok / clamped / rate_limited) on arrays; gate_arrays reads the SAME limits through rl_limits,
so no clamp numbers live here. xp = numpy or jax.numpy."""
from __future__ import annotations


def gate_step(xp, prev, raw, lo, hi, step_max):
    """Clamp raw to [lo, hi], then move from prev by at most step_max per joint. Returns (gated, active 0/1)."""
    c = xp.clip(raw, lo, hi)
    d = c - prev
    lim = xp.abs(d) > step_max + 1e-12
    g = xp.where(lim, prev + xp.sign(d) * step_max, c)
    active = xp.any(c != raw) | xp.any(lim)
    return g, xp.where(active, 1.0, 0.0)


def gate_arrays(names, rate_hz: float = 50.0):
    """(lo, hi, step_max) lists in `names` order, from rl_limits (URDF + safety.yaml)."""
    from humanoid_common.kinematics import URDFModel
    from humanoid_common.paths import G1PL_URDF
    from humanoid_safety.config import load_safety_config
    from humanoid_safety.rl_gate import rl_limits
    lim, caps = rl_limits(load_safety_config(), URDFModel(G1PL_URDF), list(names))
    return ([float(lim[n][0]) for n in names], [float(lim[n][1]) for n in names],
            [float(caps[n]) / rate_hz for n in names])
