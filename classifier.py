"""Model-free lower bound on the irreversibility from a forward/backward classifier.

Forward windows (label 1) and their staggered reverses (label 0) are classified. The antisymmetrized
logit l(x) = [logit(x) - logit(reverse x)] / 2 estimates the path log-likelihood ratio. It is evaluated
out of sample (contiguous time folds, m windows purged on each side of a test fold).
D_m = mean of l over forward windows; the Donsker-Varadhan value mean(l) - ln mean(exp(-l)) is a lower
bound on the path KL for any antisymmetric l.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def windows(X, m):
    """Forward and reversed windows of m steps. Column 0 is the return, column 1 the level."""
    T = len(X) - m
    lev = np.stack([X[k:k + T, 1] for k in range(m + 1)], 1)
    inc = np.stack([X[k + 1:k + 1 + T, 0] for k in range(m)], 1)
    return np.hstack([lev, inc]), np.hstack([lev[:, ::-1], -inc[:, ::-1]])


def _quad(Z):
    iu = np.triu_indices(Z.shape[1])
    return np.hstack([Z, (Z[:, :, None] * Z[:, None, :])[:, iu[0], iu[1]]])


def _shape(Z, m):
    """Level differences and running price path inside the window (same map for both directions)."""
    lev, inc = Z[:, :m + 1], Z[:, m + 1:2 * m + 1]
    return np.hstack([Z, np.diff(lev, axis=1), np.cumsum(inc, axis=1)[:, 1:]])


def _quad_model():
    return make_pipeline(FunctionTransformer(_quad), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def _gb_model(seed):
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=400, min_samples_leaf=40,
                                          l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                                          n_iter_no_change=20, random_state=seed)


def log_ratios(X, m, kind="quad+gb", k_folds=5, seed=0):
    """Held-out antisymmetrized logit for every forward window.
    kind='quad': logistic regression on linear and quadratic terms (Gaussian-level).
    kind='quad+gb': gradient boosting on top of the quadratic logit and shape variables."""
    F, B = windows(np.asarray(X, float), m)
    n = len(F)
    ell = np.empty(n)
    for i, test in enumerate(np.array_split(np.arange(n), k_folds)):
        train = np.r_[0:max(test[0] - m, 0), min(test[-1] + m + 1, n):n]
        Xtr = np.vstack([F[train], B[train]])
        ytr = np.r_[np.ones(len(train)), np.zeros(len(train))]
        Ft, Bt = F[test], B[test]
        if kind == "quad+gb":
            q = _quad_model().fit(Xtr, ytr)
            aug = lambda Z: np.column_stack([_shape(Z, m), q.decision_function(Z)])  # noqa: E731
            Xtr, Ft, Bt = aug(Xtr), aug(Ft), aug(Bt)
            clf = _gb_model(seed + i)
        else:
            clf = _quad_model()
        clf.fit(Xtr, ytr)
        ell[test] = 0.5 * (clf.decision_function(Ft) - clf.decision_function(Bt))
    return ell


def dv_bound(ell):
    return float(ell.mean() - np.log(np.mean(np.exp(-ell))))


def bootstrap_ci(ell, block=252, n_boot=500, seed=0):
    """90% circular block-bootstrap interval of the DV bound (classifier held fixed)."""
    rng = np.random.default_rng(seed)
    n = len(ell)
    out = []
    for _ in range(n_boot):
        idx = (rng.integers(0, n, -(-n // block))[:, None] + np.arange(block)).ravel()[:n] % n
        out.append(dv_bound(ell[idx]))
    return np.percentile(out, [5, 95])
