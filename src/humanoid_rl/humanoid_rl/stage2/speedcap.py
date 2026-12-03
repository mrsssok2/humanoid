"""Bounded speed-cap penalty (flag --speed-cap-bounded, default off; INC-0066). The unbounded term (excess target speed
summed over all joints, ~48 rad/s per step at the warm start) outweighed every positive reward, so each step alive
cost reward and PPO learned to end episodes early. 1 - exp(-excess / SIGMA) keeps the direction (more excess, more
penalty; not saturated at the step-0 excess) but caps the per-step cost at |weight| x dt. xp = numpy or jax.numpy."""
from __future__ import annotations

SIGMA = 50.0                 # rad/s, summed excess over all joints (step-0 mean ~48 -> 0.62)


def bounded(xp, excess, sigma=SIGMA):
    return 1.0 - xp.exp(-xp.asarray(excess) / sigma)


def count_excess(xp, speed, caps, scale=1.0):
    """Round 3 (plan 30): mean over joints of 1 - exp(-max(0, speed - cap) / scale); per joint, near a count of the
    joints over their cap, bounded in [0, 1)."""
    ex = xp.maximum(0.0, xp.asarray(speed) - xp.asarray(caps))
    return xp.mean(1.0 - xp.exp(-ex / scale))
