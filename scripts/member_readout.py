"""
What does one tracked member carry, and how reproducible is the driven configuration?

1. Member readout: for representative runs (swarm, mill, partly and nearly fully aligned
   polarized groups, tethered independent agents), the observables of single agents
   (collmem.members) are read out exactly like the group observables; ten focal agents
   per run.
2. Replica consistency: pairs of runs driven by the same input sequence but with
   different initial conditions and noise; the correlation between the two replicas'
   time series of an observable is the fraction of its variance that the input
   reproducibly drives (consistency of a driven system).

    python scripts/member_readout.py --out runs/expU_members_replicas.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from collmem import calibration as cal, members, sim, simx  # noqa: E402

RUNS = [  # (name, seed, kwargs): seeds of experiments A and I
    ("swarm", 100001, dict(dro=0.0)), ("swarm", 100002, dict(dro=0.0)), ("swarm", 100003, dict(dro=0.0)),
    ("mill", 100019, dict(dro=2.0)), ("mill", 100020, dict(dro=2.0)), ("mill", 100021, dict(dro=2.0)),
    ("polar10", 100121, dict(dro=10.0, init_aligned=True)), ("polar10", 100122, dict(dro=10.0, init_aligned=True)),
    ("polar10", 100123, dict(dro=10.0, init_aligned=True)),
    ("polar14", 100133, dict(dro=14.0, init_aligned=True)), ("polar14", 100134, dict(dro=14.0, init_aligned=True)),
    ("polar14", 100135, dict(dro=14.0, init_aligned=True)),
    ("tether_home", 900001, dict(interact=False, tether=2)), ("tether_home", 900002, dict(interact=False, tether=2)),
    ("tether_home", 900003, dict(interact=False, tether=2)),
]
REPLICAS = [("swarm", dict(dro=0.0)), ("mill", dict(dro=2.0)), ("polar10", dict(dro=10.0, init_aligned=True)),
            ("tether_home", dict(interact=False, tether=2))]


def member_job(args):
    name, seed, kw = args
    r = simx.run(seed=seed, frame_mode=1, frame_every=1, **kw)
    u = r["u"]
    F = r["frames"]
    MF = members.member_features(F)                 # (T, N, 8)
    rng = np.random.default_rng(seed)
    focal = rng.choice(F.shape[2], 10, replace=False)
    out = dict(name=name, seed=seed, group=cal.profile_many(r["XL"][:, :27], u, seed=seed + 7)["MC"])
    for lab, cols in [("member_relational", list(range(7))), ("member_intrinsic", [7]), ("member_all", list(range(8)))]:
        mcs, m1s = [], []
        for i in focal:
            p = cal.profile_many(MF[:, i, cols], u, seed=seed + 11 + int(i))
            mcs.append(p["MC"])
            m1s.append(float(p["r2"][1]))
        out[lab] = mcs
        out[lab + "_m1"] = m1s
    # pooled over all members (mean of each member observable = a group observable)
    out["pooled_members"] = cal.profile_many(MF.mean(1), u, seed=seed + 7)["MC"]
    return out


def replica_job(args):
    name, kw, rep = args
    s_in = 1400000 + rep
    a = simx.run(seed=1410000 + 2 * rep, input_seed=s_in, **kw)
    b = simx.run(seed=1410001 + 2 * rep, input_seed=s_in, **kw)
    res = dict(name=name, rep=rep)
    for j, f in [(10, "mean_dist"), (26, "radial_vel"), (21, "n_within5"), (0, "P"), (4, "M_abs")]:
        xa, xb = a["XL"][:, j], b["XL"][:, j]
        res[f] = float(np.corrcoef(xa, xb)[0, 1]) if xa.std() > 0 and xb.std() > 0 else float("nan")
    res["MC_a"] = cal.profile_many(a["XL"][:, :27], a["u"], seed=1)["MC"]
    res["MC_b"] = cal.profile_many(b["XL"][:, :27], b["u"], seed=1)["MC"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "runs", "expU_members_replicas.json"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as ex:
        mem = list(ex.map(member_job, RUNS))
        rep = list(ex.map(replica_job, [(n, kw, r) for n, kw in REPLICAS for r in range(3)]))
    json.dump(dict(members=mem, replicas=rep), open(a.out, "w"))
    print("saved", a.out)


if __name__ == "__main__":
    main()
