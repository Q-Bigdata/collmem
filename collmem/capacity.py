"""
collmem.capacity -- linear memory capacity of a recorded collective state.

MC_k = squared correlation between u(n-k) and its best linear (ridge) reconstruction
from the state features x(n), evaluated out of sample (blocked cross-validation).
Following Jaeger (2001, GMD Report 152) and Dambre et al. (2012, Sci. Rep. 2:514).

Null: the same pipeline applied to independent surrogate inputs that never drove the
system. A lag contributes to MC only if its out-of-sample r^2 exceeds the 99th
percentile of the null r^2 values for that run.
"""
import numpy as np


def _standardize(Xtr, Xte):
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    keep = sd > 1e-10
    return (Xtr[:, keep] - mu[keep]) / sd[keep], (Xte[:, keep] - mu[keep]) / sd[keep]


def _ridge_gcv_multi(Xtr, Ytr, alphas):
    """Ridge with per-target alpha chosen by generalized cross-validation (closed form via SVD)."""
    n = Xtr.shape[0]
    Xc = np.hstack([Xtr, np.ones((n, 1))])
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    UtY = U.T @ Ytr  # (r, T)
    best_err = np.full(Ytr.shape[1], np.inf)
    best_coef = np.zeros((Xc.shape[1], Ytr.shape[1]))
    for a in alphas:
        f = s ** 2 / (s ** 2 + a)
        fitted = U @ (f[:, None] * UtY)
        resid = Ytr - fitted
        dof = f.sum()
        gcv = (resid ** 2).mean(0) / (1.0 - dof / n) ** 2
        better = gcv < best_err
        if better.any():
            coef = Vt.T @ ((s / (s ** 2 + a))[:, None] * UtY[:, better])
            best_coef[:, better] = coef
            best_err[better] = gcv[better]
    return best_coef


def memory_profile(X, u, K=30, n_folds=5, gap=40, n_null=60, alphas=None, seed=0,
                   null_q=0.99, cols=None):
    """Return dict with r2[k] for k=0..K, null r2 values, threshold, MC_mem, r2_0, tau_mem."""
    if alphas is None:
        alphas = np.logspace(-4, 4, 17)
    X = np.asarray(X, float)
    if cols is not None:
        X = X[:, cols]
    u = np.asarray(u, float)
    n = len(u)
    rng = np.random.default_rng(seed)
    idx = np.arange(K, n)
    Y = np.stack([u[idx - k] for k in range(K + 1)], axis=1)
    Z = rng.uniform(-1, 1, (n, n_null))[idx]  # surrogate inputs that never drove the system
    T = np.hstack([Y, Z])
    Xv = X[idx]
    m = len(idx)
    edges = np.linspace(0, m, n_folds + 1).astype(int)
    pred = np.zeros_like(T)
    for f in range(n_folds):
        a, b = edges[f], edges[f + 1]
        test = np.arange(a, b)
        train_mask = np.ones(m, bool)
        train_mask[max(0, a - gap):min(m, b + gap)] = False
        Xtr, Xte = _standardize(Xv[train_mask], Xv[test])
        coef = _ridge_gcv_multi(Xtr, T[train_mask], alphas)
        pred[test] = np.hstack([Xte, np.ones((len(test), 1))]) @ coef

    def r2(a_, b_):
        a_ = a_ - a_.mean()
        b_ = b_ - b_.mean()
        den = np.sqrt((a_ ** 2).sum() * (b_ ** 2).sum())
        return 0.0 if den == 0 else float((a_ * b_).sum() / den) ** 2

    r2k = np.array([r2(pred[:, k], T[:, k]) for k in range(K + 1)])
    r2null = np.array([r2(pred[:, K + 1 + j], T[:, K + 1 + j]) for j in range(n_null)])
    thr = float(np.quantile(r2null, null_q))
    sig = r2k > thr
    mem = r2k[1:] * sig[1:]
    MC_mem = float(mem.sum())
    tau_mem = float((np.arange(1, K + 1) * mem).sum() / MC_mem) if MC_mem > 0 else 0.0
    return dict(r2=r2k, r2null=r2null, thr=thr, MC_mem=MC_mem, r2_0=float(r2k[0]),
                MC_total=float((r2k * sig).sum()), tau_mem=tau_mem,
                null_mean=float(r2null.mean()))
