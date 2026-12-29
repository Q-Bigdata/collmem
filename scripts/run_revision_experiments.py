"""
Re-run experiments A-H with the extended simulator (largest-cluster observables beside
whole-group observables) and run the experiments added in revision (I-T).

    python scripts/run_revision_experiments.py --workers 2 [--only A I J ...] [--cache DIR]

Writes one JSON file of run-level summaries per experiment into runs/revision/.
The seeds of A-H match run_all_experiments.py. Compare the resulting
whole-group capacities with scripts/check_regression.py.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from collmem import runner2  # noqa: E402
import run_all_experiments as v1  # noqa: E402

ALL_FS = ("order_only", "order_kinematic", "summary", "extended")
SUM_FS = ("summary",)
BASE = dict(N=100, dra=14.0, gamma=0.2, beta=0.0, n_samples=4000, n_burn_int=600, K=40)
SWARM = dict(dro=0.0, init_aligned=False)
MILL = dict(dro=2.0, init_aligned=False)
POL10 = dict(dro=10.0, init_aligned=True)
POL14 = dict(dro=14.0, init_aligned=True)
POL15 = dict(dro=15.0, init_aligned=True)


def cfg(tag, seed, cache=None, fs=SUM_FS, **kw):
    c = dict(BASE)
    c.update(kw)
    c.update(tag=tag, seed=seed, feature_sets=fs)
    if cache:
        c["cache_dir"] = cache
    return c


def rerun(letter):
    """Configurations of experiment `letter` of the original suite, for runner2."""
    def f(cache=None):
        out = []
        for c in v1.EXPERIMENTS[letter](None):
            c = dict(c)
            c.pop("cache_dir", None)
            if cache:
                c["cache_dir"] = os.path.join(cache, "exp" + letter)
            if letter == "A":
                c["feature_sets"] = ALL_FS
            else:
                c["feature_sets"] = SUM_FS
            out.append(c)
        return out
    return f


def exp_I(cache=None):
    """Non-social confined controls: independent agents tethered to their own start point or to a common centre."""
    out, i = [], 0
    for mode, name in [(2, "home"), (1, "centre")]:
        for rep in range(6):
            i += 1
            out.append(cfg(f"I_tether_{name}_r{rep}", 900000 + i, cache=cache and os.path.join(cache, "expI"),
                           interact=False, tether=mode, dro=2.0))
    return out


def exp_J(cache=None):
    """Polarized branch on fresh seeds (aligned starts) and matched-rule disordered starts."""
    out, i = [], 0
    for dro in [9, 10, 11, 12, 13, 14]:
        for rep in range(6):
            i += 1
            out.append(cfg(f"J_al_dro{dro}_r{rep}", 910000 + i, cache=cache and os.path.join(cache, "expJ"),
                           dro=float(dro), init_aligned=True))
    for dro in [9, 10, 11]:
        for rep in range(6):
            i += 1
            out.append(cfg(f"J_rd_dro{dro}_r{rep}", 910100 + i, cache=cache and os.path.join(cache, "expJ"),
                           dro=float(dro), init_aligned=False))
    return out


def exp_K(cache=None):
    """Heterogeneous speed responses: per-agent gains g_i = 1 + cv * z_i."""
    out, i = [], 0
    for cv in [0.1, 0.3]:
        for st, kw in [("swarm", SWARM), ("mill", MILL), ("polar10", POL10), ("polar14", POL14)]:
            for rep in range(3):
                i += 1
                out.append(cfg(f"K_{st}_cv{cv:g}_r{rep}", 920000 + i, gain_cv=cv, **kw))
    return out


def exp_L(cache=None):
    """Circular arena (radius 25 BL, wall zone 3 BL)."""
    out, i = [], 0
    conds = [("swarm", SWARM), ("mill", MILL), ("polar14", POL14), ("lone", dict(N=1, dro=2.0)),
             ("nonint", dict(interact=False, dro=2.0))]
    for st, kw in conds:
        for rep in range(3):
            i += 1
            out.append(cfg(f"L_{st}_r{rep}", 930000 + i, cache=cache and os.path.join(cache, "expL"),
                           arena_R=25.0, arena_w=3.0, **kw))
    return out


def exp_M(cache=None):
    """Input hold time at matched physical windows: 600 s burn-in, 4,000 s recording, 40 s of lags."""
    out, i = [], 0
    for H in [5, 10, 20]:
        for st, kw in [("swarm", SWARM), ("mill", MILL)]:
            for rep in range(3):
                i += 1
                out.append(cfg(f"M_{st}_H{H}_r{rep}", 940000 + i, H=H, n_burn_int=6000 // H,
                               n_samples=40000 // H, K=400 // H, **kw))
    return out


def exp_N(cache=None):
    """Turning rate (five values, swarm rules; three, mill rules) and cruising speed."""
    out, i = [], 0
    for th in [40.0, 60.0, 80.0, 120.0, 160.0]:
        for rep in range(3):
            i += 1
            out.append(cfg(f"N_swarm_turn{th:g}_r{rep}", 950000 + i, turn_deg_per_s=th, **SWARM))
    for th in [40.0, 80.0, 160.0]:
        for rep in range(3):
            i += 1
            out.append(cfg(f"N_mill_turn{th:g}_r{rep}", 950000 + i, turn_deg_per_s=th, **MILL))
    for s0 in [2.0, 4.5]:
        for rep in range(3):
            i += 1
            out.append(cfg(f"N_swarm_s0{s0:g}_r{rep}", 950000 + i, s0=s0, **SWARM))
    return out


def exp_O(cache=None):
    """Directional cue: applied after the turning limit (beta_post), or stronger before it (beta = 0.2)."""
    out, i = [], 0
    conds = [("lone", dict(N=1, dro=2.0)), ("nonint", dict(interact=False, dro=2.0)),
             ("swarm", SWARM), ("mill", MILL), ("polar", POL15)]
    for mode in ["post0.05", "pre0.2"]:
        for st, kw in conds:
            for rep in range(3):
                i += 1
                extra = dict(beta_post=0.05) if mode == "post0.05" else dict(beta=0.2)
                out.append(cfg(f"O_{st}_{mode}_r{rep}", 960000 + i, gamma=0.0, **extra, **kw))
    return out


def exp_P(cache=None):
    """Numerical sensitivity: the reference swarm and mill runs with one coordinate moved by 1e-12 BL x j."""
    out = []
    for st, seed, kw in [("swarm", 100001, SWARM), ("mill", 100019, MILL)]:
        for j in range(1, 6):
            out.append(cfg(f"P_{st}_jit{j}", seed, init_jitter=1e-12 * j, **kw))
    return out


def exp_Q(cache=None):
    """Heading noise across the loss of polarization (14-BL orientation zone, aligned start)."""
    out, i = [], 0
    for sg in [0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8]:
        for rep in range(3):
            i += 1
            out.append(cfg(f"Q_sigma{sg:g}_r{rep}", 970000 + i, sigma=sg, **POL14))
    return out


def exp_S(cache=None):
    """Undriven swarms and mills (gamma = 0), for spontaneous fluctuations of spread."""
    out, i = [], 0
    for st, kw in [("swarm", SWARM), ("mill", MILL)]:
        for rep in range(3):
            i += 1
            out.append(cfg(f"S_{st}_undriven_r{rep}", 980000 + i, cache=cache and os.path.join(cache, "expS"),
                           gamma=0.0, **kw))
    return out


def exp_T(cache=None):
    """Larger groups: N = 400 under swarm rules."""
    return [cfg(f"T_swarm_N400_r{rep}", 990001 + rep, cache=cache and os.path.join(cache, "expT"), N=400, **SWARM)
            for rep in range(3)]


EXPERIMENTS = dict(A=rerun("A"), B=rerun("B"), C=rerun("C"), D=rerun("D"), E=rerun("E"), F=rerun("F"),
                   G=rerun("G"), H=rerun("H"), I=exp_I, J=exp_J, K=exp_K, L=exp_L, M=exp_M, N=exp_N,
                   O=exp_O, P=exp_P, Q=exp_Q, S=exp_S, T=exp_T)
NAMES = dict(v1.NAMES)
NAMES.update(I="expI_tethered", J="expJ_polarized_branch", K="expK_heterogeneity", L="expL_arena",
             M="expM_holdtime", N="expN_turning_speed", O="expO_cue_mechanism", P="expP_numerical",
             Q="expQ_noise", S="expS_undriven", T="expT_N400")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*", default=list(EXPERIMENTS))
    ap.add_argument("--cache", default=None, help="folder for per-run feature time series")
    ap.add_argument("--tag", nargs="+", help="run only these archived configuration tags")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "runs", "revision"))
    a = ap.parse_args()
    unknown_experiments = set(a.only) - EXPERIMENTS.keys()
    if unknown_experiments:
        ap.error(f"unknown experiments: {', '.join(sorted(unknown_experiments))}")
    configs = {name: EXPERIMENTS[name](a.cache) for name in dict.fromkeys(a.only)}
    if a.tag:
        if os.path.realpath(a.out) == os.path.realpath(os.path.join(HERE, "..", "data")):
            ap.error("selected runs require an output directory separate from the archived data")
        requested = set(a.tag)
        known = {cfg["tag"] for jobs in configs.values() for cfg in jobs}
        if requested - known:
            ap.error(f"unknown or unselected tags: {', '.join(sorted(requested - known))}")
        configs = {name: [cfg for cfg in jobs if cfg["tag"] in requested] for name, jobs in configs.items()}
    os.makedirs(a.out, exist_ok=True)
    for e, jobs in configs.items():
        if not jobs:
            continue
        t0 = time.time()
        res = runner2.run_many(jobs, workers=a.workers)
        with open(os.path.join(a.out, NAMES[e] + ".json"), "w") as fh:
            json.dump(res, fh)
        print(e, len(res), "runs", round((time.time() - t0) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    main()
