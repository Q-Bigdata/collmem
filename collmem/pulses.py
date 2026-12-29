"""
collmem.pulses -- summaries of the paired-pulse responses (scripts/paired_pulses.py).

The closed-loop response of observable j, k intervals after a unit pulse, is h_jk
(feature units per unit input).  Standardized like a correlation kernel,
r_jk = h_jk * sd(u) / sd(x_j), with sd(u) = 1/sqrt(3) for the uniform input, it can be
compared directly with corr(x_j(n), u(n-k)) from the random-input runs.

A damped cosine A exp(-t / tau_d) cos(2 pi t / T + phi) is fitted to the standardized
response of the mean distance to the centroid for t = 1..60 s; uncertainty comes from
resampling branches (bootstrap).
"""
import numpy as np
from scipy.optimize import curve_fit

SD_U = 1.0 / np.sqrt(3.0)


def load(npz_path):
    d = np.load(npz_path)
    out = {}
    for k in d.files:
        name, seed, field = k.split("__")
        out.setdefault(name, {}).setdefault(int(seed), {})[field] = d[k]
    return out


def standardized(cond, which="CL"):
    """Mean over seeds and branches of the standardized response; also all branch curves."""
    curves = []
    for seed, r in cond.items():
        sd = r["sd"]
        sd = np.where(sd > 0, sd, np.inf)
        curves.append(r[which] * SD_U / sd[None, None, :])
    allc = np.concatenate(curves, axis=0)       # (branches, L, features)
    return allc.mean(0), allc


def damped(t, A, tau, T, phi):
    return A * np.exp(-t / tau) * np.cos(2 * np.pi * t / T + phi)


def fit_damped(y, t, p0=(0.3, 8.0, 11.0, -1.0)):
    try:
        p, _ = curve_fit(damped, t, y, p0=p0, maxfev=20000,
                         bounds=([-5, 0.2, 1.0, -2 * np.pi], [5, 200, 200, 2 * np.pi]))
        return p
    except Exception:
        return np.full(4, np.nan)


def fit_condition(cond, feat=10, kmin=1, kmax=60, n_boot=200, seed=0, p0=None):
    mean, allc = standardized(cond)
    t = np.arange(kmin, kmax + 1).astype(float)
    y = mean[kmin:kmax + 1, feat]
    if p0 is None:
        p0 = (float(y[np.argmax(np.abs(y))]), 8.0, 11.0, 0.0)
    p = fit_damped(y, t, p0)
    rng = np.random.default_rng(seed)
    boots = []
    nb = allc.shape[0]
    for _ in range(n_boot):
        idx = rng.integers(0, nb, nb)
        yb = allc[idx].mean(0)[kmin:kmax + 1, feat]
        boots.append(fit_damped(yb, t, p))
    boots = np.array(boots)
    return dict(params=p, boot=boots, mean=mean, t=t,
                tau_ci=np.nanpercentile(boots[:, 1], [2.5, 97.5]),
                T_ci=np.nanpercentile(boots[:, 2], [2.5, 97.5]))
