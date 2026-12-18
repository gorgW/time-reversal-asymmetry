"""Time-reversal asymmetry of an ETF and its implied-volatility index.

    python run_analysis.py                      # SPY/VIX, 1993-2026 (main results of the paper)
    python run_analysis.py GLD GVZ 2009-09-14   # other pairs: ETF, Cboe index, start date

Takes a few minutes. Lower the N_* values for a quick run.
"""
import sys

import numpy as np

import classifier
import data
import ordinal
import parity
import staggered as st

ETF = sys.argv[1] if len(sys.argv) > 1 else "SPY"
INDEX = sys.argv[2] if len(sys.argv) > 2 else "VIX"
START = sys.argv[3] if len(sys.argv) > 3 else "1993-01-01"
END = "2026-11-19"
M = 5                                        # path memory used for inference (days)
N_NULL, N_BOOT, N_BASE, N_REF = 200, 200, 100, 40
rng = np.random.default_rng(0)

df = data.load_pair(ETF, INDEX, START, END)
X = ((df - df.mean()) / df.std(ddof=0)).values
print(f"{ETF}/{INDEX}: {df.index[0].date()} to {df.index[-1].date()}, n = {len(X)}\n")

# 1. Gaussian entropy production under the staggered reversal
sig = {m: st.sigma_staggered(X, m) for m in (1, 2, 3, 5, 10, 20)}
print("sigma_m [nats/day]:", ", ".join(f"m={m}: {s:.4f}" for m, s in sig.items()))
print(f"even convention (return treated as a level), m=1: {st.sigma_unstaggered(X, 1):.3f}")

null = [st.sigma_staggered(st.reversal_surrogate(X, 126, rng), M) for _ in range(N_NULL)]
boot = st.var_bootstrap(X, M, N_BOOT, rng)
lo, hi = sig[M] + np.percentile(boot, [5, 95]) - boot.mean()
print(f"sigma_{M} = {sig[M]:.4f}, 90% interval [{lo:.4f}, {hi:.4f}], "
      f"reversible null 95% = {np.percentile(null, 95):.4f}, p = {np.mean(np.array(null) >= sig[M]):.3f}\n")

# 2. Leverage-only baseline (no cross-dynamics)
b = st.fit_baseline(X)
phi_r, phi_v = b["phi"]
sims = [st.sigma_staggered(st.simulate_baseline(b, len(X), rng), M) for _ in range(N_BASE)]
print(f"baseline fit: rho = {b['rho']:.3f}, phi_r = {phi_r:.3f}, phi_v = {phi_v:.3f}")
print(f"baseline sigma: closed form {st.sigma_leverage(b['rho'], phi_v, phi_r):.4f}, "
      f"band 5-95% [{np.percentile(sims, 5):.4f}, {np.percentile(sims, 95):.4f}], "
      f"p(baseline >= data) = {np.mean(np.array(sims) >= sig[M]):.2f}")
print(f"baseline under the even convention: {st.sigma_leverage_even(b['rho'], phi_v, phi_r):.3f}\n")

# 3. VAR(p) models: exact rate at m = p + 1
print("VAR(p) exact sigma:", ", ".join(
    f"p={p}: {st.var_sigma(f['A'], f['Sigma'], p + 1):.4f}" for p, f in ((p, st.fit_var(X, p)) for p in range(1, 6))))

# 4. Odd cross-correlation a_k = c_k + c_{1-k}
a_data, a_base = st.odd_ccf(X), st.odd_ccf_from_covs(st.baseline_covs(b, 11))
print("a_k data:    ", " ".join(f"{a:+.3f}" for a in a_data))
print("a_k baseline:", " ".join(f"{a:+.3f}" for a in a_base))

# 5. Spectral profile: sigma below a week, one week to one month, beyond a month
w = np.linspace(1e-6, np.pi, 6001)
period = 2 * np.pi / w
masks = [period < 5, (period >= 5) & (period < 21), period >= 21]
f5 = st.fit_var(X, 5)
for name, A, S in (("data VAR(5)", f5["A"], f5["Sigma"]), ("baseline", np.diag(b["phi"])[None], b["Sigma"])):
    dens = st.spectral_density(st.var_spectrum(A, S, w), w)
    print(f"spectral bands, {name}: " + " / ".join(f"{np.trapezoid(np.where(k, dens, 0), w):.4f}" for k in masks)
          + f"  (total {np.trapezoid(dens, w):.4f})")
print()

# 6. Ordinal patterns, L = 3, with a Gaussian VAR(5) reference analysed identically
ref = [st.simulate_var(f5["A"], f5["Sigma"], len(X), rng) for _ in range(N_REF)]
for name, use_r, use_v in (("price", 1, 0), ("index", 0, 1), ("joint", 1, 1)):
    D = lambda Y: ordinal.ordinal_D(Y[:, 0] if use_r else None, Y[:, 1] if use_v else None, 3, rng)  # noqa: E731
    d, g = np.mean([D(X) for _ in range(3)]), np.mean([D(Y) for Y in ref])
    print(f"ordinal D_3 {name}: {d:.4f}, excess over Gaussian reference {d - g:+.4f}")
print()

# 7. Classifier lower bound per day at m = 3
m = 3
for kind in ("quad", "quad+gb"):
    ell = classifier.log_ratios(X, m, kind)
    print(f"classifier {kind}: mean log ratio {ell.mean() / m:.4f}, DV bound {classifier.dv_bound(ell) / m:.4f}")
lo, hi = classifier.bootstrap_ci(ell) / m
print(f"quad+gb DV bound, 90% block-bootstrap interval [{lo:.4f}, {hi:.4f}]\n")

# 8. Parity rule: odd (leverage) and even (size) parts of the index response
for scale in (False, True):
    p = parity.fit_response(df["r"].values, df["v"].values, scale)
    odd, even = parity.sigma_parity(p["phi"], p["a"], p["g"], p["tau"], p["z"])
    print(f"parity rule (z {'/ previous index' if scale else 'global'}): phi = {p['phi']:.3f}, "
          f"odd {odd:.3f} + even {even:.3f} = {odd + even:.3f} nats/day")
