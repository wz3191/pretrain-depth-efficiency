"""Sample-efficiency metrics (guide, analysis A1/A3).

AULC  area under the accuracy-vs-log(N) curve (trapezoid over the 4 N values), divided by the log-N span -> [0, 1].
G(t)  normalised gain: (AULC(t) - AULC(step0)) / (max_t AULC(t) - AULC(step0)).
t50   first pretraining-token count at which G reaches 0.5, linearly interpolated on log10(tokens).
      t50 is our own definition (AULC and min-max normalisation are standard); robustness: logistic-fit midpoint.
N*    smallest N reaching a target accuracy, interpolated on log N (inf if never reached).

For interpolation on a log axis, step0 (0 tokens) is placed one decade before the first non-zero checkpoint.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from . import config


def log_tokens(steps) -> np.ndarray:
    steps = np.asarray(steps, dtype=float)
    tok = steps * config.TOKENS_PER_STEP
    out = np.empty_like(tok)
    nz = tok > 0
    out[nz] = np.log10(tok[nz])
    if (~nz).any():
        out[~nz] = np.log10(tok[nz].min()) - 1.0
    return out


def aulc(ns, accs) -> np.ndarray:
    """accs: [..., len(ns)] -> [...]."""
    x = np.log10(np.asarray(ns, dtype=float))
    a = np.asarray(accs, dtype=float)
    return np.trapezoid(a, x, axis=-1) / (x[-1] - x[0])


def normalized_gain(aulcs) -> np.ndarray:
    """aulcs: [..., n_ckpt] with index 0 = step0."""
    a = np.asarray(aulcs, dtype=float)
    base = a[..., :1]
    span = a.max(axis=-1, keepdims=True) - base
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(span > 0, (a - base) / span, np.nan)


def crossing(x, y, level: float = 0.5) -> float:
    """First x where y reaches `level` (linear interpolation between neighbours). nan if never."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.isnan(y).all():
        return np.nan
    if y[0] >= level:
        return float(x[0])
    for i in range(1, len(y)):
        if y[i] >= level:
            x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
            return float(x0 + (level - y0) * (x1 - x0) / (y1 - y0))
    return np.nan


def t50_log10(steps, aulcs) -> float:
    """log10(tokens) at which G first reaches 0.5."""
    return crossing(log_tokens(steps), normalized_gain(aulcs), 0.5)


def logistic_midpoint(steps, aulcs) -> float:
    """Robustness check: fit G = 1 / (1 + exp(-(x - m) / s)) and return m (log10 tokens)."""
    x, g = log_tokens(steps), normalized_gain(aulcs)
    ok = ~np.isnan(g)
    if ok.sum() < 4:
        return np.nan
    f = lambda x, m, s: 1.0 / (1.0 + np.exp(-(x - m) / s))
    try:
        (m, s), _ = curve_fit(f, x[ok], g[ok], p0=[np.median(x), 0.5],
                              bounds=([x.min() - 2, 0.01], [x.max() + 2, 5.0]), maxfev=10000)
        return float(m)
    except RuntimeError:
        return np.nan


def n_star(ns, accs, target: float) -> float:
    """Smallest N (interpolated on log N) at which accuracy reaches `target`."""
    c = crossing(np.log10(np.asarray(ns, float)), accs, target)
    return float(10 ** c) if not np.isnan(c) else np.inf


def bootstrap(stat_fn, correct: np.ndarray, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """Resample seeds and test questions.

    correct: float array [ckpt, N, seed, question] (1/0, nan = missing) for ONE task or question group.
    stat_fn: maps an accuracy array [ckpt, N] to a scalar.
    Returns n_boot statistics.
    """
    rng = np.random.default_rng(seed)
    _, _, n_seed, n_q = correct.shape
    out = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.integers(0, n_seed, n_seed)
        q = rng.integers(0, n_q, n_q)
        acc = np.nanmean(correct[:, :, s][:, :, :, q], axis=(2, 3))
        out[b] = stat_fn(acc)
    return out


def ci(samples, level: float = 0.95) -> tuple[float, float]:
    s = np.asarray(samples, float)
    s = s[~np.isnan(s)]
    if len(s) == 0:
        return (np.nan, np.nan)
    lo, hi = np.percentile(s, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)
