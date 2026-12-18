"""Staggered time reversal and the covariance-level (Gaussian) entropy production.

X has shape (n, d). Increment columns (daily log returns) hold the change over [t-1, t];
level columns (log volatility index) hold the value at the close t.
Reversal of a window of m steps:  v_{t+k} -> v_{t+m-k},  r_{t+k} -> -r_{t+m+1-k}.
"""
import numpy as np
from scipy import linalg
from scipy.signal import lfilter


def lagged_cov(X, k):
    """C(k) = <x_{t+k} x_t^T>, biased estimator."""
    n = len(X)
    return X[k:].T @ X[:n - k] / n


def block_toeplitz(Cs, n):
    d = Cs[0].shape[0]
    S = np.empty((n * d, n * d))
    for i in range(n):
        for j in range(n):
            S[i * d:(i + 1) * d, j * d:(j + 1) * d] = Cs[i - j] if i >= j else Cs[j - i].T
    return S


def _staggered_block_kl(Cs, n_lev, inc, lev):
    """KL(forward || reversed) of a Gaussian window with n_lev levels and n_lev - 1 increments."""
    if n_lev <= 0:
        return 0.0
    d = Cs[0].shape[0]
    S = block_toeplitz(Cs, n_lev)
    keep = [k * d + i for k in range(n_lev) for i in lev] + [k * d + i for k in range(1, n_lev) for i in inc]
    pos = {j: a for a, j in enumerate(keep)}
    P = np.zeros((len(keep), len(keep)))
    for k in range(n_lev):
        for i in lev:
            P[pos[(n_lev - 1 - k) * d + i], pos[k * d + i]] = 1.0
    for k in range(1, n_lev):
        for i in inc:
            P[pos[(n_lev - k) * d + i], pos[k * d + i]] = -1.0
    Sf = S[np.ix_(keep, keep)]
    Sb = P @ Sf @ P.T
    return 0.5 * (np.trace(np.linalg.solve(Sb, Sf)) - len(keep))


def sigma_from_covs(Cs, m, inc=(0,)):
    """Entropy production (nats/step) at path memory m from C(0..m), staggered reversal."""
    lev = [i for i in range(Cs[0].shape[0]) if i not in inc]
    return _staggered_block_kl(Cs, m + 1, inc, lev) - _staggered_block_kl(Cs, m, inc, lev)


def sigma_staggered(X, m, inc=(0,)):
    """Sample estimate sigma_m under the staggered reversal."""
    X = np.asarray(X, float) - np.mean(X, 0)
    return sigma_from_covs([lagged_cov(X, k) for k in range(m + 1)], m, inc)


def sigma_unstaggered(X, m=1, odd=()):
    """Reversal without the half-step shift: all columns treated as states at t.
    odd=() gives the even convention; odd=(0,) flips the sign of column 0 without shifting it."""
    X = np.asarray(X, float) - np.mean(X, 0)
    return sigma_unstaggered_from_covs([lagged_cov(X, k) for k in range(m + 1)], m, odd)


def sigma_unstaggered_from_covs(Cs, m=1, odd=()):
    d = Cs[0].shape[0]
    e = np.array([-1.0 if i in odd else 1.0 for i in range(d)])

    def kl(n):
        if n == 0 or (n == 1 and not odd):
            return 0.0
        S = block_toeplitz(Cs, n)
        perm = np.concatenate([np.arange(d) + (n - 1 - b) * d for b in range(n)])
        Sb = S[np.ix_(perm, perm)] * np.outer(np.tile(e, n), np.tile(e, n))
        return 0.5 * (np.trace(np.linalg.solve(Sb, S)) - n * d)

    return kl(m + 1) - kl(m)


# ---------------------------------------------------------------- leverage-only baseline
def sigma_leverage(rho, phi_v, phi_r=0.0):
    """Exact staggered rate of the baseline (AR(1) return, AR(1) level, same-day correlation rho)."""
    num = (1 - phi_v) * (1 + phi_r) + phi_r ** 2 * (phi_v - phi_r)
    return num / (1 - phi_r * phi_v) * rho ** 2 / (1 - rho ** 2)


def sigma_leverage_even(rho, phi_v, phi_r=0.0):
    """Same baseline under the even convention."""
    return rho ** 2 * (phi_v - phi_r) ** 2 / ((1 - rho ** 2) * (1 - phi_r * phi_v))


def fit_baseline(X):
    """Each column follows its own AR(1); shocks are correlated on the same day; no cross-dynamics."""
    X = np.asarray(X, float) - np.mean(X, 0)
    phi = np.sum(X[1:] * X[:-1], 0) / np.sum(X[:-1] ** 2, 0)
    E = X[1:] - X[:-1] * phi
    Sigma = np.cov(E.T, bias=True)
    rho = Sigma[0, 1] / np.sqrt(Sigma[0, 0] * Sigma[1, 1])
    return dict(phi=phi, Sigma=Sigma, C0=Sigma / (1 - np.outer(phi, phi)), rho=rho, resid=E)


def baseline_covs(fit, kmax):
    return [(fit["phi"] ** k)[:, None] * fit["C0"] for k in range(kmax + 1)]


def simulate_baseline(fit, n, rng, burn=500):
    """Baseline driven by the data's residuals: sizes kept in time order (fat tails, clustering),
    directions shuffled across days (removes any lead-lag link, keeps the same-day correlation)."""
    R = fit["resid"] - fit["resid"].mean(0)
    L = np.linalg.cholesky(np.cov(R.T, bias=True))
    W = np.linalg.solve(L, R.T).T
    size = np.linalg.norm(W, axis=1)
    direc = W / np.maximum(size, 1e-12)[:, None]
    need = n + burn
    start = rng.integers(0, len(R) - need) if len(R) > need else 0
    sz = np.resize(size[start:], need)
    E = (L @ (sz[:, None] * direc[rng.integers(0, len(R), need)]).T).T
    x = np.column_stack([lfilter([1.0], [1.0, -p], E[:, i]) for i, p in enumerate(fit["phi"])])
    return x[burn:]


# ---------------------------------------------------------------- VAR models
def fit_var(X, p):
    """Yule-Walker VAR(p). It reproduces the sample C(0..p), so its exact rate at m = p equals sigma_p."""
    X = np.asarray(X, float) - np.mean(X, 0)
    d = X.shape[1]
    C = [lagged_cov(X, k) for k in range(p + 1)]
    Cm = lambda k: C[k] if k >= 0 else C[-k].T  # noqa: E731
    G = np.block([[Cm(k - l) for k in range(1, p + 1)] for l in range(1, p + 1)])
    Ab = np.hstack(C[1:]) @ np.linalg.inv(G)
    A = np.stack([Ab[:, l * d:(l + 1) * d] for l in range(p)])
    Sigma = C[0] - sum(A[l] @ C[l + 1].T for l in range(p))
    resid = X[p:] - sum(X[p - 1 - l:len(X) - 1 - l] @ A[l].T for l in range(p))
    return dict(A=A, Sigma=0.5 * (Sigma + Sigma.T), resid=resid)


def var_autocov(A, Sigma, kmax):
    """Exact autocovariances C(0..kmax) of a VAR(p)."""
    p, d, _ = A.shape
    F = np.zeros((p * d, p * d))
    F[:d] = np.hstack(list(A))
    F[d:, :-d] = np.eye((p - 1) * d)
    Q = np.zeros((p * d, p * d))
    Q[:d, :d] = Sigma
    G = linalg.solve_discrete_lyapunov(F, Q)
    C = [G[:d, k * d:(k + 1) * d] for k in range(p)]
    while len(C) <= kmax:
        C.append(sum(A[l - 1] @ C[len(C) - l] for l in range(1, p + 1)))
    return C[:kmax + 1]


def var_sigma(A, Sigma, m):
    """Exact staggered rate of a VAR model at path memory m."""
    return sigma_from_covs(var_autocov(A, Sigma, m), m)


def run_var(A, e):
    """x_t = sum_l A_l x_{t-l} + e_t, started from zeros."""
    p, d, _ = A.shape
    Ac = np.hstack(list(A))
    x = np.zeros_like(e)
    for t in range(p, len(e)):
        x[t] = Ac @ x[t - p:t][::-1].ravel() + e[t]
    return x


def simulate_var(A, Sigma, n, rng, burn=500):
    e = rng.standard_normal((n + burn, A.shape[1])) @ np.linalg.cholesky(Sigma).T
    return run_var(A, e)[burn:]


# ---------------------------------------------------------------- odd cross-correlation and spectrum
def odd_ccf(X, kmax=10):
    """a_k = c_k + c_{1-k}, with c_k = corr(r_{t+k}, v_t). All a_k = 0 if and only if sigma = 0."""
    X = (X - X.mean(0)) / X.std(0)
    n, r, v = len(X), X[:, 0], X[:, 1]
    c = lambda k: r[k:] @ v[:n - k] / n if k >= 0 else r[:n + k] @ v[-k:] / n  # noqa: E731
    return np.array([c(k) + c(1 - k) for k in range(1, kmax + 1)])


def odd_ccf_from_covs(Cs, kmax=10):
    s = np.sqrt(Cs[0][0, 0] * Cs[0][1, 1])
    c = lambda k: Cs[k][0, 1] / s if k >= 0 else Cs[-k][1, 0] / s  # noqa: E731
    return np.array([c(k) + c(1 - k) for k in range(1, kmax + 1)])


def var_spectrum(A, Sigma, w):
    """Spectral matrix S(w) = H Sigma H^*, H = (I - sum_l A_l e^{-iwl})^{-1}."""
    p, d, _ = A.shape
    S = np.empty((len(w), d, d), complex)
    for j, om in enumerate(w):
        H = np.linalg.inv(np.eye(d) - sum(A[l] * np.exp(-1j * om * (l + 1)) for l in range(p)))
        S[j] = H @ Sigma @ H.conj().T
    return S


def spectral_density(S, w):
    """sigma(w); its integral over (0, pi) is the converged rate. N(w) = sum_k a_k cos((k - 1/2) w)."""
    N = np.real(np.exp(1j * w / 2) * S[:, 0, 1])
    D = np.real(S[:, 0, 0] * S[:, 1, 1]) - np.abs(S[:, 0, 1]) ** 2
    return 2 / np.pi * N ** 2 / np.maximum(D, 1e-12)


# ---------------------------------------------------------------- null and interval
def reversal_surrogate(X, block, rng, inc=(0,)):
    """Reversible null: each block of the path is reversed (staggered) with probability 1/2."""
    X = np.asarray(X, float)
    lev = [i for i in range(X.shape[1]) if i not in inc]
    inc = list(inc)
    out = X.copy()
    for a in range(0, len(X), block):
        b = min(a + block, len(X)) - 1
        if b - a < 2 or rng.random() >= 0.5:
            continue
        out[a:b + 1, lev] = X[a:b + 1, lev][::-1]
        out[a + 1:b + 1, inc] = -X[a + 1:b + 1, inc][::-1]
    return out


def var_bootstrap(X, p, n_boot, rng, block=63, burn=300):
    """Simulate the fitted VAR(p) with block-resampled residuals and re-estimate sigma_p."""
    X = np.asarray(X, float) - np.mean(X, 0)
    f = fit_var(X, p)
    A, E = f["A"], f["resid"] - f["resid"].mean(0)
    need = len(X) + burn
    out = np.empty(n_boot)
    for b in range(n_boot):
        st = rng.integers(0, len(E) - block, need // block + 2)
        Eb = np.concatenate([E[s:s + block] for s in st])[:need]
        out[b] = sigma_staggered(run_var(A, Eb)[burn:], p)
    return out
