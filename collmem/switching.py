"""
collmem.switching -- does a change of collective state remove what the configuration holds?

Event-level test added in revision.  For each run, out-of-fold predictions of u(n-k)
from the observables at n come from the usual blocked-cross-validated readout.  Each
pair (encoding time n-k, readout time n) is classed by the sustained segments
(canonical state held >= `dwell` samples; collmem.runner2.sustained_segments) that
contain the two times:

  within s     both times in the same sustained segment, of state s;
  across a->b  the encoding time in a segment of state a and the readout time in a
               later segment of state b (a sustained transition lies in between).

Pairs with either time outside a sustained segment are left out.  Recall in a class
is the squared correlation between predictions and targets pooled over its pairs
(each run's predictions and targets centred first).  If a switch removed the trace,
recall across a->b would fall below recall within both a and b at the same lag.
"""
import numpy as np
from . import calibration as cal
from .runner2 import labels, sustained_segments

STATE = {0: "polarized", 1: "milling", 2: "swarm"}


def segment_ids(lab, dwell=10):
    seg = np.full(len(lab), -1)
    st = np.full(len(lab), -1)
    for i, (l, a, b) in enumerate(sustained_segments(lab, dwell)):
        seg[a:b] = i
        st[a:b] = l
    return seg, st


def run_pairs(X, u, P, M, K=20, dwell=10):
    """Return dict class -> list over lags of (pred, target) arrays for one run."""
    idx, Y = cal.lag_targets(np.asarray(u, float), K)
    pred, _ = cal.oof_predictions(np.asarray(X, float)[idx], Y)
    lab = labels(np.asarray(P), np.asarray(M))
    seg, st = segment_ids(lab, dwell)
    out = {}
    for k in range(1, K + 1):
        n = idx
        e = idx - k
        ok = (seg[n] >= 0) & (seg[e] >= 0)
        same = ok & (seg[n] == seg[e])
        diff = ok & (seg[n] != seg[e])
        for s in (0, 1, 2):
            m = same & (st[n] == s)
            if m.any():
                out.setdefault(f"within {STATE[s]}", {}).setdefault(k, []).append(
                    (pred[m, k] - pred[:, k].mean(), Y[m, k] - Y[:, k].mean()))
        for a in (0, 1, 2):
            for b in (0, 1, 2):
                if a == b:
                    continue
                m = diff & (st[e] == a) & (st[n] == b)
                if m.any():
                    out.setdefault(f"across {STATE[a]}->{STATE[b]}", {}).setdefault(k, []).append(
                        (pred[m, k] - pred[:, k].mean(), Y[m, k] - Y[:, k].mean()))
            # encoded in a sustained segment of state a, read after the group left that segment
            # (in transit between states or already in another state)
            left = (seg[e] >= 0) & (st[e] == a) & (seg[n] != seg[e])
            if left.any():
                out.setdefault(f"left {STATE[a]}", {}).setdefault(k, []).append(
                    (pred[left, k] - pred[:, k].mean(), Y[left, k] - Y[:, k].mean()))
    return out


def pooled_recall(pairs_by_run, K=20, min_pairs=30):
    """Merge run-level pair lists and compute squared correlation per class and lag."""
    merged = {}
    for d in pairs_by_run:
        for cls, byk in d.items():
            for k, lst in byk.items():
                merged.setdefault(cls, {}).setdefault(k, []).extend(lst)
    res = {}
    for cls, byk in merged.items():
        r2 = np.full(K + 1, np.nan)
        npairs = np.zeros(K + 1, int)
        for k, lst in byk.items():
            p = np.concatenate([x[0] for x in lst])
            t = np.concatenate([x[1] for x in lst])
            npairs[k] = len(p)
            if len(p) >= min_pairs and p.std() > 0:
                r2[k] = np.corrcoef(p, t)[0, 1] ** 2
        res[cls] = dict(r2=r2, n=npairs)
    return res
