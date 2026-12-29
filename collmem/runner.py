"""
collmem.runner -- run one simulation condition, estimate memory capacity, keep per-run data.

run_condition(cfg) -> dict of scalar summaries (+ memory profile per feature set).
Per-run feature time series are saved (float32, compressed) to cfg['cache_dir'] if given,
so that later questions can be answered without re-simulating.
"""
import os
import numpy as np
from . import sim, capacity

FEATURE_SETS = ("order_only", "order_kinematic", "summary", "extended")


def run_condition(cfg):
    cfg = dict(cfg)
    tag = cfg.pop("tag")
    seed = int(cfg.pop("seed"))
    cache_dir = cfg.pop("cache_dir", None)
    K = int(cfg.pop("K", 30))
    fsets = cfg.pop("feature_sets", FEATURE_SETS)
    r = sim.run(seed=seed, **cfg)
    X, u, coh = r["X"], r["u"], r["coh"]
    N = r["params"]["N"]
    P, M = X[:, 0], X[:, 4]
    st = sim.classify_states(P, M)
    out = dict(tag=tag, seed=seed, **{k: v for k, v in r["params"].items()})
    out.update(P_mean=float(P.mean()), M_mean=float(M.mean()),
               chi_P=float(N * P.var()), chi_M=float(N * M.var()),
               coh_mean=float(coh.mean()), coh_min=float(coh.min()),
               Rg_mean=float(X[:, 9].mean()), nnd_mean=float(X[:, 18].mean()),
               **{"frac_" + k: float(v) for k, v in st.items()})
    # state switching: number of changes of dominant label along the series
    lab = np.full(len(P), 3)
    lab[(P > 0.65) & (M < 0.35)] = 0
    lab[(P < 0.35) & (M > 0.65)] = 1
    lab[(P < 0.35) & (M < 0.35)] = 2
    out["n_switch"] = int((np.diff(lab) != 0).sum())
    for fs in fsets:
        mp = capacity.memory_profile(X[:, sim.IDX[fs]], u, K=K, seed=seed + 7)
        out[f"MC_mem_{fs}"] = mp["MC_mem"]
        out[f"r2_0_{fs}"] = mp["r2_0"]
        out[f"tau_mem_{fs}"] = mp["tau_mem"]
        out[f"thr_{fs}"] = mp["thr"]
        out[f"r2_{fs}"] = mp["r2"].tolist()
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(os.path.join(cache_dir, f"{tag}.npz"), X=X.astype(np.float32),
                            u=u.astype(np.float32), coh=coh.astype(np.float32))
    return out


def run_many(cfgs, workers=2):
    """Run configurations in parallel worker processes (spawn context)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        return list(ex.map(run_condition, cfgs, chunksize=1))
