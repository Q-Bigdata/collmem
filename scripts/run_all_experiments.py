"""
Re-create every simulation experiment reported in the paper.

    python scripts/run_all_experiments.py --workers 2 [--only A B C D E F] [--cache DIR]

Writes one JSON file of run-level summaries per experiment into runs/original/.
The experiment definitions specify the run seeds.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from collmem import runner  # noqa: E402

ALL_FS = ("order_only", "order_kinematic", "summary", "extended")
SUM_FS = ("summary",)
BASE = dict(N=100, dra=14.0, gamma=0.2, beta=0.0, n_samples=4000, n_burn_int=600, K=40)


def cfg(tag, seed, cache=None, fs=SUM_FS, **kw):
    c = dict(BASE)
    c.update(kw)
    c.update(tag=tag, seed=seed, feature_sets=fs)
    if cache:
        c["cache_dir"] = cache
    return c


def exp_A(cache=None):
    """Transect in the width of the orientation zone, disordered and aligned starts."""
    dros = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    out, i = [], 0
    for init in [False, True]:
        for dro in dros:
            for rep in range(3):
                i += 1
                out.append(cfg(f"A_{'al' if init else 'rd'}_dro{dro}_r{rep}", 100000 + i,
                               cache=cache and os.path.join(cache, "expA"), fs=ALL_FS,
                               dro=float(dro), init_aligned=init))
    return out


def exp_B(cache=None):
    """Phase diagram over orientation and attraction zone widths."""
    out, i = [], 0
    for init in [False, True]:
        for dra in [2, 4, 6, 10, 14]:
            for dro in [0, 1, 2, 4, 6, 8, 10, 12, 14]:
                i += 1
                out.append(cfg(f"B_{'al' if init else 'rd'}_dro{dro}_dra{dra}", 200000 + i,
                               dro=float(dro), dra=float(dra), init_aligned=init, n_samples=3000))
    return out


STATES = {  # representative conditions (all with the default attraction zone, 14 BL)
    "swarm": dict(dro=0.0, init_aligned=False),
    "mill": dict(dro=2.0, init_aligned=False),
    "polar": dict(dro=8.0, init_aligned=True),
}


def exp_C(cache=None):
    """Group size."""
    out, i = [], 0
    for N in [10, 20, 50, 100, 200]:
        for st, kw in STATES.items():
            for rep in range(3):
                i += 1
                out.append(cfg(f"C_{st}_N{N}_r{rep}", 300000 + i, N=N, **kw))
    return out


def exp_D(cache=None):
    """Controls: lone individual, non-interacting aggregate, no input."""
    out, i = [], 0
    for rep in range(3):
        i += 1
        out.append(cfg(f"D_lone_r{rep}", 400000 + i, N=1, dro=2.0))
        i += 1
        out.append(cfg(f"D_nonint_r{rep}", 400000 + i, interact=False, dro=2.0))
        i += 1
        out.append(cfg(f"D_noinput_mill_r{rep}", 400000 + i, gamma=0.0, dro=2.0))
    return out


def exp_E(cache=None):
    """Mechanism and robustness: turning rate, input amplitude, hold time, noise."""
    out, i = [], 0
    for th in [20.0, 80.0, 160.0]:
        for st in ["swarm", "mill"]:
            for rep in range(3):
                i += 1
                out.append(cfg(f"E1_{st}_turn{th:g}_r{rep}", 500000 + i, turn_deg_per_s=th, **STATES[st]))
    for g in [0.05, 0.1, 0.4]:
        for st in STATES:
            for rep in range(2):
                i += 1
                out.append(cfg(f"E2_{st}_gamma{g:g}_r{rep}", 510000 + i, gamma=g, **STATES[st]))
    for H in [5, 20]:
        for st in ["swarm", "mill"]:
            for rep in range(2):
                i += 1
                out.append(cfg(f"E3_{st}_H{H}_r{rep}", 520000 + i, H=H, **STATES[st]))
    for sg in [0.02, 0.1, 0.2]:
        for st in STATES:
            for rep in range(2):
                i += 1
                out.append(cfg(f"E4_{st}_sigma{sg:g}_r{rep}", 530000 + i, sigma=sg, **STATES[st]))
    return out


def exp_F(cache=None):
    """Heading channel: weak global directional cue instead of a speed input."""
    out, i = [], 0
    conds = {
        "lone": dict(N=1, dro=2.0),
        "nonint": dict(interact=False, dro=2.0),
        "swarm": STATES["swarm"],
        "mill": STATES["mill"],
        "polar": dict(dro=15.0, init_aligned=True),
    }
    for beta in [0.02, 0.05]:
        for st, kw in conds.items():
            for rep in range(3):
                i += 1
                out.append(cfg(f"F_{st}_beta{beta:g}_r{rep}", 600000 + i, gamma=0.0, beta=beta, **kw))
    return out


POLAR14 = dict(dro=14.0, init_aligned=True)  # a polarized state that stays polarized at N = 100


def exp_G(cache=None):
    """Polarized state (orientation zone 14 BL, aligned start): group size, amplitude, noise, turning rate."""
    out, i = [], 0
    for N in [10, 20, 50, 200]:
        for rep in range(3):
            i += 1
            out.append(cfg(f"G_size_N{N}_r{rep}", 700000 + i, N=N, **POLAR14))
    for g in [0.05, 0.1, 0.4]:
        for rep in range(2):
            i += 1
            out.append(cfg(f"G_gamma{g:g}_r{rep}", 700000 + i, gamma=g, **POLAR14))
    for sg in [0.02, 0.1, 0.2]:
        for rep in range(2):
            i += 1
            out.append(cfg(f"G_sigma{sg:g}_r{rep}", 700000 + i, sigma=sg, **POLAR14))
    for th in [20.0, 80.0, 160.0]:
        for rep in range(2):
            i += 1
            out.append(cfg(f"G_turn{th:g}_r{rep}", 700000 + i, turn_deg_per_s=th, **POLAR14))
    return out


def exp_H(cache=None):
    """Convergence of the capacity estimate with recording length."""
    out, i = [], 0
    for ns in [1000, 2000, 8000]:
        for st, kw in [("swarm", STATES["swarm"]), ("mill", STATES["mill"]), ("polar", POLAR14)]:
            for rep in range(2):
                i += 1
                out.append(cfg(f"H_{st}_n{ns}_r{rep}", 800000 + i, n_samples=ns, **kw))
    return out


EXPERIMENTS = dict(A=exp_A, B=exp_B, C=exp_C, D=exp_D, E=exp_E, F=exp_F, G=exp_G, H=exp_H)
NAMES = dict(A="expA_transect", B="expB_phase", C="expC_size", D="expD_controls",
             E="expE_robust", F="expF_heading", G="expG_polarized", H="expH_convergence")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*", default=list(EXPERIMENTS))
    ap.add_argument("--cache", default=None, help="folder for per-run feature time series")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "runs", "original"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for e in a.only:
        t0 = time.time()
        res = runner.run_many(EXPERIMENTS[e](a.cache), workers=a.workers)
        with open(os.path.join(a.out, NAMES[e] + ".json"), "w") as fh:
            json.dump(res, fh)
        print(e, len(res), "runs", round((time.time() - t0) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    main()
