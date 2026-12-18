"""Parity rule for a volatility level driven by odd and even responses to i.i.d. symmetric shocks z:

    v_t = phi v_{t-1} + f_odd(z_t) + f_even(z_t) + noise (variance tau^2)
    sigma = (1 - phi) Var(f_odd) / tau^2 + (1 + phi) Var(f_even) / tau^2
"""
import numpy as np


def fit_response(r, v, scale_by_index=False):
    """Regress dv_t on (1, v_{t-1}, z_t, |z_t|); f_odd = a z, f_even = g |z|.
    z is the standardized return, optionally divided by the previous day's index (v = log index in %)."""
    r = r - r.mean()
    z = np.r_[np.nan, r[1:] / (np.exp(v[:-1]) / 100 / np.sqrt(252))] if scale_by_index else r.copy()
    z = z / np.nanstd(z)
    y, zt, vlag = np.diff(v), z[1:], v[:-1] - v.mean()
    A = np.column_stack([np.ones(len(y)), vlag, zt, np.abs(zt)])
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    tau = np.std(y - A @ b)
    return dict(phi=1 + b[1], a=b[2], g=b[3], tau=tau, z=zt)


def sigma_parity(phi, a, g, tau, z):
    """Returns (odd part, even part) of the entropy production in nats/step."""
    odd = (1 - phi) * a ** 2 * np.var(z) / tau ** 2
    even = (1 + phi) * g ** 2 * np.var(np.abs(z)) / tau ** 2
    return odd, even
