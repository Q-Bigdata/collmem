"""
Paired-pulse response of a driven group, measured without any decoder or threshold.

A reference run (600 s burn-in under the random speed input, then 4,100 s) is branched
at 40 times spaced 100 s apart.  From each branch state, three continuations of 80 s
share the same noise and the same later inputs and differ only in the first input
interval (u = -1, 0, +1).  The closed-loop response is (x(+1) - x(-1)) / 2 per unit of
input.  The open-loop response keeps the headings of the u = 0 continuation and only
adds the displacement that the pulse itself produced (positions shifted by
+/- gamma * s0 * tau * sum of headings over the pulse interval); it measures the trace
that the pulse leaves when nobody reacts to the changed configuration.

    python scripts/paired_pulses.py --out runs/expR_pulses.npz [--only swarm40 mill40 ...]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from collmem import sim, simx  # noqa: E402

L = 80          # intervals recorded after the pulse
NB = 40         # branches per reference run
SPACING = 100   # intervals between branch points
SUMMARY = sim.IDX["summary"]

CONDITIONS = {
    "swarm40": dict(dro=0.0), "mill40": dict(dro=2.0),
    "polar10": dict(dro=10.0, init_aligned=True), "polar14": dict(dro=14.0, init_aligned=True),
    "swarm60": dict(dro=0.0, turn_deg_per_s=60.0), "swarm80": dict(dro=0.0, turn_deg_per_s=80.0),
    "swarm120": dict(dro=0.0, turn_deg_per_s=120.0), "swarm160": dict(dro=0.0, turn_deg_per_s=160.0),
    "swarm_s0_2": dict(dro=0.0, s0=2.0), "swarm_s0_4.5": dict(dro=0.0, s0=4.5),
    "tether_home": dict(interact=False, tether=2, dro=2.0),
}
SEEDS = [1300001, 1300002, 1300003]


def features_of(px, py, hx, hy, phx, phy, sp, cxp, cyp, rr=1.0, tau=0.1):
    out = np.zeros(sim.N_FEAT)
    spd = np.full(px.shape[0], sp)
    sim._features(px, py, hx, hy, spd, phx, phy, cxp, cyp, tau, rr, out)
    return out[:sim.N_SUMMARY]


def one_condition(name, kw, seed):
    p = dict(simx.DEFAULTS)
    p.update(kw)
    H, tau, gamma, s0 = p["H"], p["tau"], p["gamma"], p["s0"]
    n_samples = NB * SPACING + L + 20
    ref = simx.run(seed=seed, n_burn_int=600, n_samples=n_samples, frame_mode=1, frame_every=1, **kw)
    Fr, uref, Xref = ref["frames"], ref["u"], ref["XL"][:, :sim.N_SUMMARY]
    sd = Xref.std(0)
    CL, OL, NL, B0 = [], [], [], []
    for b in range(NB):
        kb = 50 + b * SPACING
        state0 = Fr[kb, :4]
        if p.get("tether", 0) == 2:
            # continuations keep the reference run's own tether points
            hxp, hyp = simx.tether_points(seed, **kw)
            state0 = np.vstack([state0, hxp[None], hyp[None]])
        ulater = uref[kb + 1:kb + L]
        runs = {}
        for u0 in (-1.0, 0.0, 1.0):
            uc = np.concatenate([[u0], ulater])
            fm = 2 if u0 == 0.0 else 0
            runs[u0] = simx.run(seed=seed * 1000 + b, u=uc, state0=state0, n_burn_int=0, n_samples=L,
                                frame_mode=fm, **kw)
        xp = runs[1.0]["XL"][:, :sim.N_SUMMARY]
        xm = runs[-1.0]["XL"][:, :sim.N_SUMMARY]
        x0 = runs[0.0]["XL"][:, :sim.N_SUMMARY]
        CL.append((xp - xm) / 2.0)
        NL.append((xp + xm - 2.0 * x0) / 2.0)
        B0.append(x0)
        # open loop: replay headings of the u = 0 continuation, add the pulse's own displacement
        F0 = runs[0.0]["frames"]            # (L*H, 6, N) at every step
        hsum_x = F0[:H, 2].sum(0)
        hsum_y = F0[:H, 3].sum(0)
        ol = np.zeros((L, sim.N_SUMMARY))
        for k in range(L):
            fe = (k + 1) * H - 1
            px, py, hx, hy, phx, phy = F0[fe]
            sp = s0 * (1.0 + gamma * runs[0.0]["u"][k])
            cxp = F0[fe - 1, 0].mean() if fe >= 1 else state0[0].mean()
            cyp = F0[fe - 1, 1].mean() if fe >= 1 else state0[1].mean()
            res = []
            for sgn in (1.0, -1.0):
                dx = sgn * gamma * s0 * tau * hsum_x
                dy = sgn * gamma * s0 * tau * hsum_y
                res.append(features_of(px + dx, py + dy, hx, hy, phx, phy, sp, cxp + dx.mean(), cyp + dy.mean()))
            ol[k] = (res[0] - res[1]) / 2.0
        OL.append(ol)
    return dict(CL=np.array(CL), OL=np.array(OL), NL=np.array(NL), sd=sd, uref=uref, Xref=Xref,
                frac_capped=ref["frac_capped"], mean_abs_turn=ref["mean_abs_turn"],
                coh_min=float(ref["coh"].min()), P_mean=float(Xref[:, 0].mean()), M_mean=float(Xref[:, 4].mean()),
                Rg_mean=float(Xref[:, 9].mean()))


def _job(args):
    name, seed = args
    t0 = time.time()
    r = one_condition(name, CONDITIONS[name], seed)
    r["secs"] = time.time() - t0
    return name, seed, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "runs", "expR_pulses.npz"))
    ap.add_argument("--only", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(n, s) for n in a.only for s in SEEDS]
    store = {}
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as ex:
        for name, seed, r in ex.map(_job, jobs):
            for k, v in r.items():
                if k in ("uref", "Xref"):
                    continue
                store[f"{name}__{seed}__{k}"] = np.asarray(v)
            print(name, seed, round(r["secs"], 1), "s", flush=True)
    np.savez_compressed(a.out, **store)
    print("saved", a.out)


if __name__ == "__main__":
    main()
