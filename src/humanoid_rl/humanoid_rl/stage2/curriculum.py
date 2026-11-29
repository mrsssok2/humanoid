"""Stage-2 curriculum (easy -> hard), per environment, array-library agnostic (numpy for tests, jax.numpy in the env).

Each env keeps its own level, success EMA and per-category failure EMA in `info` (Playground's autoreset keeps info).
  * success of an episode = the clip played to the end without a fall / early termination;
  * promote when the success EMA >= PROMOTE_AT and >= MIN_EPISODES episodes at this level (then EMA, count reset);
  * level sampled per episode: P_CURRENT the current level, otherwise uniform over the easier levels;
  * within a level, categories weighted 0.2 + failure EMA (failure-weighted), then a uniform clip of that category;
  * playback speed: clips start EXTRA_SLOW_MAX (x1.5) slower than the cap-limited speed and anneal to x1.0 as the
    success EMA reaches PROMOTE_AT.
"""
from __future__ import annotations

LEVELS = (1, 2, 3, 4, 5)
P_CURRENT = 0.7
ALPHA = 0.05
PROMOTE_AT = 0.8
MIN_EPISODES = 20
EXTRA_SLOW_MAX = 1.5


def ema_update(xp, ema, x, alpha: float = ALPHA):
    return (1.0 - alpha) * ema + alpha * x


def promote(xp, level, ema, n_at_level):
    up = (ema >= PROMOTE_AT) & (n_at_level >= MIN_EPISODES) & (level < LEVELS[-1])
    return xp.where(up, level + 1, level), xp.where(up, 0.0 * ema, ema), xp.where(up, 0 * n_at_level, n_at_level)


def sample_level(xp, level, u_pick, u_easier):
    """u_pick, u_easier uniform in [0, 1). Current level with P_CURRENT, else uniform over 1 .. level-1."""
    easier = 1 + xp.floor(u_easier * xp.maximum(level - 1, 1)).astype(level.dtype)
    use_current = (u_pick < P_CURRENT) | (level <= 1)
    return xp.where(use_current, level, xp.minimum(easier, level - 1))


def extra_slow(xp, ema):
    return EXTRA_SLOW_MAX - (EXTRA_SLOW_MAX - 1.0) * xp.minimum(1.0, ema / PROMOTE_AT)


def category_weights(xp, fail_ema):
    return 0.2 + fail_ema
