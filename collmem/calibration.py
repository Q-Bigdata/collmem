"""
collmem.calibration -- checks on the memory-capacity estimator for memory-capacity estimation.

* `profile_many`: the estimator of collmem.capacity.memory_profile (same folds, gaps,
  standardization, per-target ridge penalty by generalized cross-validation) for many
  target columns at once, returning signed out-of-fold correlations and out-of-sample
  R^2 = 1 - MSE / Var as well as squared correlations.  For the columns used by
  memory_profile it gives the same squared correlations (checked in the notebook).
* `null_distribution`: the whole 40-lag pipeline, including its 60-surrogate
  threshold, applied to independent input sequences that never drove the system; gives
  the run-level null distribution of MC, the chance of at least one detected lag, and a
  family-wise threshold (quantile of the largest null score over lags).
* `transfer`: train a readout on one run and test it on an independent run.
"""
import numpy as np

ALPHAS = np.logspace(-4, 4, 17)


def _standardize(Xtr, Xte):
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    keep = sd > 1e-10
    return (Xtr[:, keep] - mu[keep]) / sd[keep], (Xte[:, keep] - mu[keep]) / sd[keep]


def _ridge_gcv_fast(Xtr, Ytr, alphas=ALPHAS):
    """Same estimator as capacity._ridge_gcv_multi; residual norms computed from the SVD."""
    n = Xtr.shape[0]
    Xc = np.hstack([Xtr, np.ones((n, 1))])
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    UtY = U.T @ Ytr
    yy = (Ytr ** 2).sum(0)
    proj = (UtY ** 2).sum(0)
    best_err = np.full(Ytr.shape[1], np.inf)
    best_a = np.zeros(Ytr.shape[1])
    for a in alphas:
        f = s ** 2 / (s ** 2 + a)
        rss = yy - proj + (((1.0 - f) ** 2)[:, None] * UtY ** 2).sum(0)
        gcv = (rss / n) / (1.0 - f.sum() / n) ** 2
        better = gcv < best_err
        best_err[better] = gcv[better]
        best_a[better] = a
    coef = np.zeros((Xc.shape[1], Ytr.shape[1]))
    for a in np.unique(best_a):
        sel = best_a == a
        coef[:, sel] = Vt.T @ ((s / (s ** 2 + a))[:, None] * UtY[:, sel])
    return coef


def oof_predictions(X, T, n_folds=5, gap=40):
    m = X.shape[0]
    edges = np.linspace(0, m, n_folds + 1).astype(int)
    pred = np.zeros_like(T)
    for f in range(n_folds):
        a, b = edges[f], edges[f + 1]
        test = np.arange(a, b)
        tr = np.ones(m, bool)
        tr[max(0, a - gap):min(m, b + gap)] = False
        Xtr, Xte = _standardize(X[tr], X[test])
        coef = _ridge_gcv_fast(Xtr, T[tr])
        pred[test] = np.hstack([Xte, np.ones((len(test), 1))]) @ coef
    return pred, edges


def _corr(P, T):
    Pc = P - P.mean(0)
    Tc = T - T.mean(0)
    den = np.sqrt((Pc ** 2).sum(0) * (Tc ** 2).sum(0))
    return np.where(den > 0, (Pc * Tc).sum(0) / np.where(den > 0, den, 1.0), 0.0)


def lag_targets(u, K):
    n = len(u)
    idx = np.arange(K, n)
    return idx, np.stack([u[idx - k] for k in range(K + 1)], axis=1)


def profile_many(X, u, K=40, n_null=60, seed=0, null_q=0.99, n_folds=5, gap=40, extra_targets=None):
    """memory_profile with signed correlations, out-of-sample R^2 and fold-averaged R^2."""
    X = np.asarray(X, float)
    u = np.asarray(u, float)
    n = len(u)
    idx, Y = lag_targets(u, K)
    rng = np.random.default_rng(seed)
    Z = rng.uniform(-1, 1, (n, n_null))[idx]
    T = np.hstack([Y, Z] + ([extra_targets[idx]] if extra_targets is not None else []))
    pred, edges = oof_predictions(X[idx], T, n_folds, gap)
    r = _corr(pred, T)
    mse = ((pred - T) ** 2).mean(0)
    R2 = 1.0 - mse / T.var(0)
    R2f = np.zeros(T.shape[1])
    for f in range(n_folds):
        a, b = edges[f], edges[f + 1]
        R2f += 1.0 - ((pred[a:b] - T[a:b]) ** 2).mean(0) / T[a:b].var(0)
    R2f /= n_folds
    r2 = r ** 2
    thr = float(np.quantile(r2[K + 1:K + 1 + n_null], null_q))
    sig = r2[:K + 1] > thr
    mem = r2[1:K + 1] * sig[1:]
    MC = float(mem.sum())
    return dict(r=r[:K + 1], r2=r2[:K + 1], R2=R2[:K + 1], R2_fold=R2f[:K + 1], thr=thr, MC=MC,
                MC_R2=float((np.clip(R2[1:K + 1], 0, None) * sig[1:]).sum()),
                MC_unthresholded=float(r2[1:K + 1].sum()),
                null_mean=float(r2[K + 1:K + 1 + n_null].mean()),
                tau=float((np.arange(1, K + 1) * mem).sum() / MC) if MC > 0 else 0.0,
                extra=(r[K + 1 + n_null:] if extra_targets is not None else None))


def null_distribution(X, n_seq=200, K=40, n_null=60, seed=12345, null_q=0.99, n_folds=5, gap=40, batch=50):
    """Apply the full pipeline to n_seq independent uniform sequences that never drove the system.
    Returns per-sequence MC (with its own 60-surrogate threshold), the largest lag score, and
    the unthresholded sum over lags 1..K."""
    X = np.asarray(X, float)
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    MCs, maxs, sums, nsig = [], [], [], []
    for b0 in range(0, n_seq, batch):
        nb = min(batch, n_seq - b0)
        idx = np.arange(K, n)
        cols = []
        for j in range(nb):
            z = rng.uniform(-1, 1, n)
            cols.append(np.stack([z[idx - k] for k in range(K + 1)], axis=1))
            cols.append(rng.uniform(-1, 1, (n, n_null))[idx])
        T = np.hstack(cols)
        pred, _ = oof_predictions(X[idx], T, n_folds, gap)
        r2 = _corr(pred, T) ** 2
        w = K + 1 + n_null
        for j in range(nb):
            blk = r2[j * w:(j + 1) * w]
            thr = np.quantile(blk[K + 1:], null_q)
            lagsc = blk[1:K + 1]
            sig = lagsc > thr
            MCs.append(float((lagsc * sig).sum()))
            maxs.append(float(lagsc.max()))
            sums.append(float(lagsc.sum()))
            nsig.append(int(sig.sum()))
    MCs, maxs, sums, nsig = map(np.array, (MCs, maxs, sums, nsig))
    return dict(MC=MCs, max=maxs, sum=sums, nsig=nsig, fwer=float((nsig > 0).mean()),
                MC_q95=float(np.quantile(MCs, 0.95)), MC_q99=float(np.quantile(MCs, 0.99)),
                max_q95=float(np.quantile(maxs, 0.95)), sum_mean=float(sums.mean()),
                sum_q95=float(np.quantile(sums, 0.95)))


def quadratic_capacity(X, u, K=20, n_null=60, seed=0, null_q=0.99, n_folds=5, gap=40):
    """Degree-2 information processing capacity (Dambre et al. 2012) for lags 1..K:
    targets P2(u_{n-k}) = (3 u^2 - 1) / 2 and u_{n-k} u_{n-l} (k < l), normalized Legendre
    products for a uniform input; null from the same functions of surrogate inputs."""
    X = np.asarray(X, float)
    u = np.asarray(u, float)
    n = len(u)
    idx = np.arange(K, n)

    def targets(z):
        cols = [(3.0 * z[idx - k] ** 2 - 1.0) / 2.0 for k in range(1, K + 1)]
        for k in range(1, K + 1):
            for l in range(k + 1, K + 1):
                cols.append(z[idx - k] * z[idx - l])
        return np.stack(cols, axis=1)
    rng = np.random.default_rng(seed)
    T = targets(u)
    nt = T.shape[1]
    Z = [targets(rng.uniform(-1, 1, n))[:, rng.choice(nt, max(1, n_null // 2), replace=False)]
         for _ in range(2)]
    allT = np.hstack([T] + Z)
    pred, _ = oof_predictions(X[idx], allT, n_folds, gap)
    r2 = _corr(pred, allT) ** 2
    thr = float(np.quantile(r2[nt:], null_q))
    sig = r2[:nt] > thr
    return dict(C2=float((r2[:nt] * sig).sum()), C2_P2=float((r2[:K] * sig[:K]).sum()),
                C2_cross=float((r2[K:nt] * sig[K:nt]).sum()), thr=thr, n_targets=nt,
                n_sig=int(sig.sum()))


def transfer(Xa, ua, Xb, ub, K=40, n_null=300, seed=0, null_q=0.99):
    """Train ridge (GCV) on run a (all samples), test on run b; threshold from independent sequences."""
    ia, Ya = lag_targets(np.asarray(ua, float), K)
    ib, Yb = lag_targets(np.asarray(ub, float), K)
    Xtr, Xte = _standardize(np.asarray(Xa, float)[ia], np.asarray(Xb, float)[ib])
    coef = _ridge_gcv_fast(Xtr, Ya)
    pred = np.hstack([Xte, np.ones((len(ib), 1))]) @ coef
    r = _corr(pred, Yb)
    rng = np.random.default_rng(seed)
    Z = rng.uniform(-1, 1, (len(ib), n_null))
    rn = np.array([_corr(pred[:, k:k + 1].repeat(n_null, 1), Z) ** 2 for k in range(1, K + 1)]).ravel()
    thr = float(np.quantile(rn, null_q))
    r2 = r ** 2
    sig = r2[1:] > thr
    return dict(r=r, r2=r2, thr=thr, MC=float((r2[1:] * sig).sum()))
