"""Ordinal-pattern irreversibility.

Windows of L levels: the log price rebuilt from returns and the volatility index. Both are even under
reversal, so the reversed window is simply the window read backward. D_L = KL(p(pattern) || p(reversed pattern))
lower-bounds the path KL of L - 1 steps for any distribution.
"""
import numpy as np


def _codes(W, rng):
    """Pattern codes of windows W (n, L) and of the reversed windows. Ties are broken at random."""
    L = W.shape[1]
    Wj = W + rng.standard_normal(W.shape) * 1e-9 * (np.std(W) or 1.0)
    ranks = np.argsort(np.argsort(Wj, axis=1), axis=1)
    base = L ** np.arange(L)[::-1]
    return ranks @ base, ranks[:, ::-1] @ base


def _kl(fwd, rev, alpha=0.5):
    """Plug-in KL with pseudocount alpha on every pattern and its reverse."""
    keys, cnt = np.unique(fwd, return_counts=True)
    rev_of = dict(zip(fwd.tolist(), rev.tolist()))
    c = dict(zip(keys.tolist(), cnt.tolist()))
    N = len(fwd) + alpha * len(set(c) | set(rev_of.values()))
    p = (cnt + alpha) / N
    q = (np.array([c.get(rev_of[k], 0) for k in keys.tolist()]) + alpha) / N
    return float(np.sum(p * np.log(p / q)))


def ordinal_D(r=None, v=None, L=3, rng=None):
    """D_L for the price alone (r), the volatility index alone (v), or the joint pattern (r and v)."""
    rng = rng or np.random.default_rng(0)
    codes = []
    if r is not None:
        s = np.concatenate([[0.0], np.cumsum(r[1:])])
        codes.append(_codes(np.lib.stride_tricks.sliding_window_view(s, L), rng))
    if v is not None:
        codes.append(_codes(np.lib.stride_tricks.sliding_window_view(v, L), rng))
    n = min(len(f) for f, _ in codes)
    fwd = np.zeros(n, np.int64)
    rev = np.zeros(n, np.int64)
    for f, b in codes:
        fwd = fwd * L ** L + f[:n]
        rev = rev * L ** L + b[:n]
    return _kl(fwd, rev)
