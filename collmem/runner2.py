"""
collmem.runner2 -- run one condition with the extended simulator (collmem.simx) and
estimate memory capacity from both the whole-group observables ("all") and the
observables of the largest connected cluster ("lc", used in the main analysis).

With default options the whole-group results equal those of collmem.runner exactly.
"""
import os
import numpy as np
from . import sim, simx, capacity

FEATURE_SETS = ("order_only", "order_kinematic", "summary", "extended")


def labels(P, M, hi=0.65, lo=0.35):
    """Per-sample labels: 0 polarized, 1 milling, 2 swarm, 3 transitional (Tunstrom et al. 2013)."""
    lab = np.full(len(P), 3)
    lab[(P > hi) & (M < lo)] = 0
    lab[(P < lo) & (M > hi)] = 1
    lab[(P < lo) & (M < lo)] = 2
    return lab


def sustained_segments(lab, dwell=10):
    """Maximal runs of one canonical label (0-2) lasting at least `dwell` samples.
    Returns list of (label, start, end) with end exclusive."""
    segs = []
    n = len(lab)
    i = 0
    while i < n:
        j = i
        while j < n and lab[j] == lab[i]:
            j += 1
        if lab[i] < 3 and j - i >= dwell:
            segs.append((int(lab[i]), i, j))
        i = j
    return segs


def sustained_transitions(lab, dwell=10, max_gap=60):
    """Changes between canonical states, each held >= dwell samples, separated by <= max_gap samples."""
    segs = sustained_segments(lab, dwell)
    ev = []
    for (l0, a0, b0), (l1, a1, b1) in zip(segs[:-1], segs[1:]):
        if l1 != l0 and a1 - b0 <= max_gap:
            ev.append((l0, l1, b0, a1))
    return ev


def _summ(X, coh, N, prefix):
    P, M = X[:, 0], X[:, 4]
    st = sim.classify_states(P, M)
    lab = labels(P, M)
    ev = sustained_transitions(lab)
    o = {f"{prefix}P_mean": float(P.mean()), f"{prefix}M_mean": float(M.mean()),
         f"{prefix}chi_P": float(N * P.var()), f"{prefix}chi_M": float(N * M.var()),
         f"{prefix}Rg_mean": float(X[:, 9].mean()), f"{prefix}nnd_mean": float(X[:, 18].mean()),
         f"{prefix}n_switch": int((np.diff(lab) != 0).sum()),
         f"{prefix}n_sustained": len(ev),
         f"{prefix}n_sustained_pol_mill": sum(1 for e in ev if {e[0], e[1]} == {0, 1}),
         f"{prefix}n_sustained_mill_swarm": sum(1 for e in ev if {e[0], e[1]} == {1, 2}),
         f"{prefix}n_sustained_pol_swarm": sum(1 for e in ev if {e[0], e[1]} == {0, 2}),
         f"{prefix}one_minus_P2": float((1.0 - P ** 2).mean())}
    o.update({f"{prefix}frac_{k}": float(v) for k, v in st.items()})
    return o


def run_condition(cfg):
    cfg = dict(cfg)
    tag = cfg.pop("tag")
    seed = int(cfg.pop("seed"))
    cache_dir = cfg.pop("cache_dir", None)
    K = int(cfg.pop("K", 40))
    fsets = cfg.pop("feature_sets", ("summary",))
    keep_all = cfg.pop("keep_all_features", False)
    r = simx.run(seed=seed, **cfg)
    X, XL, EX, u, coh = r["X"], r["XL"], r["EX"], r["u"], r["coh"]
    N = int(r["params"]["N"])
    out = dict(tag=tag, seed=seed, **{k: v for k, v in r["params"].items()})
    out.update(coh_mean=float(coh.mean()), coh_min=float(coh.min()),
               frac_capped=r["frac_capped"], mean_abs_turn=r["mean_abs_turn"],
               axis15_mean_heading=float(EX[:, 4].mean()), axis15_agents=float(EX[:, 5].mean()))
    out.update(_summ(XL, coh, N, ""))          # largest cluster: primary
    out.update(_summ(X, coh, N, "all_"))       # whole group: sensitivity
    for fs in fsets:
        mp = capacity.memory_profile(XL[:, sim.IDX[fs]], u, K=K, seed=seed + 7)
        out[f"MC_mem_{fs}"] = mp["MC_mem"]
        out[f"r2_0_{fs}"] = mp["r2_0"]
        out[f"tau_mem_{fs}"] = mp["tau_mem"]
        out[f"thr_{fs}"] = mp["thr"]
        out[f"r2_{fs}"] = mp["r2"].tolist()
    mp = capacity.memory_profile(X[:, sim.IDX["summary"]], u, K=K, seed=seed + 7)
    out.update(all_MC_mem_summary=mp["MC_mem"], all_r2_0_summary=mp["r2_0"],
               all_tau_mem_summary=mp["tau_mem"], all_thr_summary=mp["thr"],
               all_r2_summary=mp["r2"].tolist())
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        nf = sim.N_FEAT if ("extended" in fsets or keep_all) else sim.N_SUMMARY
        d = dict(XL=XL[:, :nf].astype(np.float32), u=u.astype(np.float32),
                 coh=coh.astype(np.float32), EX=EX.astype(np.float32))
        if coh.min() < 1.0:
            d["X"] = X[:, :nf].astype(np.float32)
        np.savez_compressed(os.path.join(cache_dir, f"{tag}.npz"), **d)
    return out


def run_many(cfgs, workers=2):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        return list(ex.map(run_condition, cfgs, chunksize=1))
