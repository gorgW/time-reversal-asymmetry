"""Checks of the estimators on systems with known answers.  python validate.py"""
import numpy as np
from scipy import linalg

import staggered as st

rng = np.random.default_rng(1)

# 1. Reversible system: sampled 2D Ornstein-Uhlenbeck process with detailed balance; r = diff(s), v = level.
C = np.array([[1, .6], [.6, 1.]])
F = linalg.expm(-np.array([[.05, .01], [.01, .3]]) @ np.linalg.inv(C))
e = rng.standard_normal((200000, 2)) @ np.linalg.cholesky(C - F @ C @ F.T).T
x = st.run_var(F[None], e)
Y = np.column_stack([np.diff(x[:, 0]), x[1:, 1]])
print("1) reversible system (truth 0)")
print(f"   even {st.sigma_unstaggered(Y, 1):.4f}, odd without shift {st.sigma_unstaggered(Y, 1, odd=(0,)):.4f}, "
      f"staggered m=1,2,3: " + ", ".join(f"{st.sigma_staggered(Y, m):.5f}" for m in (1, 2, 3)))

# 2. Leverage-only baseline with exact covariances: closed forms
print("2) baseline, exact covariances vs closed forms")
for phi_r, phi_v, rho in ((0.0, 0.977, -0.737), (-0.08, 0.98, -0.72), (0.3, 0.9, 0.5)):
    A, S = np.diag([phi_r, phi_v])[None], np.array([[1, rho], [rho, 1.]])
    Cs = st.var_autocov(A, S, 3)
    print(f"   phi_r={phi_r:+.2f} phi_v={phi_v:.3f} rho={rho:+.2f}: staggered {st.sigma_from_covs(Cs, 2):.6f} "
          f"vs {st.sigma_leverage(rho, phi_v, phi_r):.6f};  even {st.sigma_unstaggered_from_covs(Cs, 1):.6f} "
          f"vs {st.sigma_leverage_even(rho, phi_v, phi_r):.6f}")

# 3. Spectral formula: integral of sigma(w) equals the exact rate of a VAR(2) with feedback
A = np.array([[[0.1, 0.05], [0.3, 0.9]], [[-0.05, 0.0], [0.1, -0.05]]])
S = np.array([[1, -0.6], [-0.6, 1.]])
w = np.linspace(1e-6, np.pi, 20001)
print(f"3) VAR(2): spectral integral {np.trapezoid(st.spectral_density(st.var_spectrum(A, S, w), w), w):.6f} "
      f"vs exact {st.var_sigma(A, S, 3):.6f}")

# 4. Null test: no rejection for the reversible system, rejection for the baseline
A, S = np.diag([0.0, 0.977])[None], np.array([[1, -0.737], [-0.737, 1.]])
print("4) reversible-surrogate null (n = 8000)")
for name, Z in (("reversible", Y[:8000]), ("baseline", st.simulate_var(A, S, 8000, rng))):
    s = st.sigma_staggered(Z, 2)
    null = [st.sigma_staggered(st.reversal_surrogate(Z, 21, rng), 2) for _ in range(200)]
    print(f"   {name}: sigma {s:.4f}, null 95% {np.percentile(null, 95):.4f}, p = {np.mean(np.array(null) >= s):.3f}")
