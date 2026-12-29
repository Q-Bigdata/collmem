"""
Supplementary control simulations (Supplementary Note 8):
  1A. Matched-spread non-interacting arenas (R=11.3, 12.0 vs 25.0 BL) + open swarm/mill reference
  1B. Damping-matched tethered controls (sigma = 0.05, 0.30, 0.60, 1.00 rad)
  1C. k-member subset averaging curve (k = 1, 5, 10, 20, 50, 100) for swarm, mill, tethered
  2.  Time-step convergence (tau = 0.10, 0.05, 0.02 s, diffusion-matched sigma)
  3A. Smooth soft-turning model (no hard angular cap: dphi = kappa * tau * sin(a))
  3B. Topological k-NN interaction model (k = 7 nearest neighbours, alignment weight w_o)
  4.  Spatially non-uniform speed-gradient input s_i = s0 * (1 + gamma * u * tanh((x_i - xbar)/10))

All runs use the exact main-text readout pipeline (27 largest-cluster observables,
K = 40 s, 5-fold blocked CV with 40-sample gap, 60 surrogate inputs, 99th-percentile threshold).
Outputs are written to the directory specified by --out (default: runs/supplementary_controls).
"""
import argparse
import concurrent.futures as cf
import json
import pathlib
import sys
import time
import numpy as np
from numba import njit

CODE_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from collmem.sim import _features, N_FEAT
from collmem.simx import run as run_simx, _components
from collmem.capacity import memory_profile
from collmem.members import member_features


@njit(cache=False)
def _simulate_alt(
    N, u, H, n_burn_int, s0, gamma, rr, dro, dra, fov_deg, turn_deg_per_s, tau, sigma,
    seed, init_radius, init_aligned,
    mode,       # 1 = soft_turn, 2 = topo_knn, 3 = spatial_gradient
    kappa,      # soft-turn rate (rad/s) for mode=1
    knn_k,      # topological k for mode=2
    wo_topo,    # orientation weight in [0,1] for mode=2
    grad_L,     # gradient length scale (BL) for mode=3
):
    np.random.seed(seed)
    n_int = u.shape[0]
    n_samples = n_int - n_burn_int
    ro = rr + dro
    ra = ro + dra
    rr2 = rr * rr
    ro2 = ro * ro
    ra2 = ra * ra
    cos_half_fov = np.cos(0.5 * fov_deg * np.pi / 180.0)
    max_turn = turn_deg_per_s * np.pi / 180.0 * tau

    px = np.empty(N)
    py = np.empty(N)
    hx = np.empty(N)
    hy = np.empty(N)
    b0 = 2.0 * np.pi * np.random.random()
    for i in range(N):
        r = init_radius * np.sqrt(np.random.random())
        a = 2.0 * np.pi * np.random.random()
        px[i] = r * np.cos(a)
        py[i] = r * np.sin(a)
        b = b0 if init_aligned else 2.0 * np.pi * np.random.random()
        hx[i] = np.cos(b)
        hy[i] = np.sin(b)

    dxs = np.empty(N)
    dys = np.empty(N)
    spd = np.empty(N)
    phx = hx.copy()
    phy = hy.copy()
    XL = np.zeros((n_samples, 27))
    coh = np.zeros(n_samples)
    feat = np.zeros(N_FEAT)
    root = np.zeros(N, dtype=np.int64)
    n_cap = 0.0
    n_steps = 0.0
    rlink = ra if mode != 2 else 15.0

    # Scratch arrays for topological k-NN
    dists_buf = np.empty(N)
    idxs_buf = np.empty(N, dtype=np.int64)

    for it in range(n_int):
        ui = u[it]
        for st in range(H):
            # Centroid before move
            cxs = 0.0
            cys = 0.0
            for i in range(N):
                cxs += px[i]
                cys += py[i]
            cx_prev = cxs / N
            cy_prev = cys / N

            for i in range(N):
                drx = 0.0
                dry = 0.0
                nr = 0
                if mode == 2:
                    # Topological k-NN within perception field (repulsion inside rr first)
                    cnt = 0
                    for j in range(N):
                        if j == i:
                            continue
                        rx = px[j] - px[i]
                        ry = py[j] - py[i]
                        d2 = rx * rx + ry * ry
                        if d2 < 1e-18:
                            continue
                        d = np.sqrt(d2)
                        rxn = rx / d
                        ryn = ry / d
                        if hx[i] * rxn + hy[i] * ryn < cos_half_fov:
                            continue
                        if d2 < rr2:
                            drx -= rxn
                            dry -= ryn
                            nr += 1
                        else:
                            dists_buf[cnt] = d2
                            idxs_buf[cnt] = j
                            cnt += 1
                    if nr > 0:
                        dx_ = drx
                        dy_ = dry
                    elif cnt > 0:
                        # Partial selection sort for knn_k smallest distances
                        k_use = knn_k if cnt > knn_k else cnt
                        for m in range(k_use):
                            best_m = m
                            best_d = dists_buf[m]
                            for q in range(m + 1, cnt):
                                if dists_buf[q] < best_d:
                                    best_d = dists_buf[q]
                                    best_m = q
                            if best_m != m:
                                tmpd = dists_buf[m]
                                dists_buf[m] = dists_buf[best_m]
                                dists_buf[best_m] = tmpd
                                tmpi = idxs_buf[m]
                                idxs_buf[m] = idxs_buf[best_m]
                                idxs_buf[best_m] = tmpi
                        dox = hx[i]
                        doy = hy[i]
                        dax = 0.0
                        day = 0.0
                        for m in range(k_use):
                            j = idxs_buf[m]
                            rx = px[j] - px[i]
                            ry = py[j] - py[i]
                            d = np.sqrt(rx * rx + ry * ry)
                            dax += rx / d
                            day += ry / d
                            dox += hx[j]
                            doy += hy[j]
                        no_n = np.sqrt(dox * dox + doy * doy)
                        if no_n > 1e-12:
                            dox /= no_n
                            doy /= no_n
                        na_n = np.sqrt(dax * dax + day * day)
                        if na_n > 1e-12:
                            dax /= na_n
                            day /= na_n
                        dx_ = wo_topo * dox + (1.0 - wo_topo) * dax
                        dy_ = wo_topo * doy + (1.0 - wo_topo) * day
                    else:
                        dx_ = hx[i]
                        dy_ = hy[i]
                else:
                    # Standard 3-zone metric rules (modes 1 and 3)
                    dox = 0.0
                    doy = 0.0
                    dax = 0.0
                    day = 0.0
                    no = 0
                    na = 0
                    for j in range(N):
                        if j == i:
                            continue
                        rx = px[j] - px[i]
                        ry = py[j] - py[i]
                        d2 = rx * rx + ry * ry
                        if d2 >= ra2 or d2 < 1e-18:
                            continue
                        d = np.sqrt(d2)
                        rxn = rx / d
                        ryn = ry / d
                        if hx[i] * rxn + hy[i] * ryn < cos_half_fov:
                            continue
                        if d2 < rr2:
                            drx -= rxn
                            dry -= ryn
                            nr += 1
                        elif d2 < ro2:
                            dox += hx[j]
                            doy += hy[j]
                            no += 1
                        else:
                            dax += rxn
                            day += ryn
                            na += 1
                    if nr > 0:
                        dx_ = drx
                        dy_ = dry
                    else:
                        if no > 0:
                            dox += hx[i]
                            doy += hy[i]
                            nrm = np.sqrt(dox * dox + doy * doy)
                            if nrm > 1e-12:
                                dox /= nrm
                                doy /= nrm
                        if na > 0:
                            nrm = np.sqrt(dax * dax + day * day)
                            if nrm > 1e-12:
                                dax /= nrm
                                day /= nrm
                        if no > 0 and na > 0:
                            dx_ = 0.5 * (dox + dax)
                            dy_ = 0.5 * (doy + day)
                        elif no > 0:
                            dx_ = dox
                            dy_ = doy
                        elif na > 0:
                            dx_ = dax
                            dy_ = day
                        else:
                            dx_ = hx[i]
                            dy_ = hy[i]

                nrm = np.sqrt(dx_ * dx_ + dy_ * dy_)
                if nrm < 1e-12:
                    dx_ = hx[i]
                    dy_ = hy[i]
                else:
                    dx_ /= nrm
                    dy_ /= nrm
                ang = sigma * np.random.standard_normal()
                c = np.cos(ang)
                s = np.sin(ang)
                dxs[i] = c * dx_ - s * dy_
                dys[i] = s * dx_ + c * dy_

            # Turning & moving
            for i in range(N):
                phx[i] = hx[i]
                phy[i] = hy[i]
                cr = hx[i] * dys[i] - hy[i] * dxs[i]
                dt_ = hx[i] * dxs[i] + hy[i] * dys[i]
                a = np.arctan2(cr, dt_)
                if mode == 1:
                    # Smooth proportional turning (NO hard angular cap)
                    da = kappa * tau * np.sin(a)
                    c = np.cos(da)
                    s = np.sin(da)
                    nx = c * hx[i] - s * hy[i]
                    ny = s * hx[i] + c * hy[i]
                    nrm = np.sqrt(nx * nx + ny * ny)
                    hx[i] = nx / nrm
                    hy[i] = ny / nrm
                else:
                    if abs(a) <= max_turn:
                        hx[i] = dxs[i]
                        hy[i] = dys[i]
                    else:
                        a = max_turn if a > 0 else -max_turn
                        c = np.cos(a)
                        s = np.sin(a)
                        nx = c * hx[i] - s * hy[i]
                        ny = s * hx[i] + c * hy[i]
                        nrm = np.sqrt(nx * nx + ny * ny)
                        hx[i] = nx / nrm
                        hy[i] = ny / nrm
                        if it >= n_burn_int:
                            n_cap += 1.0
                if it >= n_burn_int:
                    n_steps += 1.0

                if mode == 3:
                    # Spatial speed gradient centered on centroid
                    g_i = np.tanh((px[i] - cx_prev) / grad_L)
                    spi = s0 * (1.0 + gamma * g_i * ui)
                else:
                    spi = s0 * (1.0 + gamma * ui)
                spd[i] = spi
                px[i] += spi * hx[i] * tau
                py[i] += spi * hy[i] * tau

        if it >= n_burn_int:
            k = it - n_burn_int
            best, frac = _components(px, py, rlink, root)
            coh[k] = frac
            if frac < 1.0:
                nL = 0
                for i in range(N):
                    if root[i] == best:
                        nL += 1
                spx = np.empty(nL)
                spy = np.empty(nL)
                shx = np.empty(nL)
                shy = np.empty(nL)
                ssp = np.empty(nL)
                sphx = np.empty(nL)
                sphy = np.empty(nL)
                q = 0
                for i in range(N):
                    if root[i] == best:
                        spx[q] = px[i]
                        spy[q] = py[i]
                        shx[q] = hx[i]
                        shy[q] = hy[i]
                        ssp[q] = spd[i]
                        sphx[q] = phx[i]
                        sphy[q] = phy[i]
                        q += 1
                # Approximate previous centroid of largest cluster from one step back
                cpx = 0.0
                cpy = 0.0
                for q in range(nL):
                    cpx += spx[q] - ssp[q] * shx[q] * tau
                    cpy += spy[q] - ssp[q] * shy[q] * tau
                _features(spx, spy, shx, shy, ssp, sphx, sphy, cpx / nL, cpy / nL, tau, rr, feat)
            else:
                _features(px, py, hx, hy, spd, phx, phy, cx_prev, cy_prev, tau, rr, feat)
            for f in range(27):
                XL[k, f] = feat[f]

    return XL, coh, n_cap / max(n_steps, 1.0)


def _classify(XL):
    P = XL[:, 0]
    M = XL[:, 4]
    fp = float(((P > 0.65) & (M < 0.35)).mean())
    fm = float(((P < 0.35) & (M > 0.65)).mean())
    fs = float(((P < 0.35) & (M < 0.35)).mean())
    if fp > 0.8:
        st = "polarised"
    elif fm > 0.8:
        st = "milling"
    elif fs > 0.8:
        st = "swarm"
    else:
        st = "mixed"
    return st, float(P.mean()), float(M.mean()), float((1.0 - P * P).mean())


def _ac_decay_proxy(series):
    z = series - series.mean()
    denom = float(np.dot(z, z))
    if denom < 1e-12:
        return 0.0
    ac = np.correlate(z, z, mode="full")[len(z) - 1:len(z) + 60] / denom
    # Rough half-life / envelope decay time: first lag beyond which |ac| stays < 1/e
    above = np.where(np.abs(ac[:60]) >= np.exp(-1.0))[0]
    return float(above[-1]) if len(above) else 0.0


def _worker(job):
    kind = job["kind"]
    tag = job["tag"]
    seed = job["seed"]
    t0 = time.time()

    if kind == "simx":
        kw = dict(job["kw"])
        res = run_simx(seed, **kw)
        XL = res["XL"][:, :27]
        u = res["u"]
        coh = res["coh"]
        fc = res["frac_capped"]
    elif kind == "alt":
        p = job["p"]
        n_int = p["n_burn_int"] + p["n_samples"]
        rng = np.random.default_rng(seed)
        u_full = rng.uniform(-1.0, 1.0, n_int)
        XL, coh, fc = _simulate_alt(
            p["N"], u_full, p["H"], p["n_burn_int"], p["s0"], p["gamma"],
            p["rr"], p["dro"], p["dra"], p["fov_deg"], p["turn_deg_per_s"],
            p["tau"], p["sigma"], seed, float(np.sqrt(p["N"])), p["init_aligned"],
            p["mode"], p["kappa"], p["knn_k"], p["wo_topo"], p["grad_L"]
        )
        u = u_full[p["n_burn_int"]:]
    elif kind == "ksubset":
        kw = dict(job["kw"])
        res = run_simx(seed, frame_mode=1, frame_every=1, **kw)
        u = res["u"]
        XL = res["XL"][:, :27]
        mf = member_features(res["frames"])  # (T, N, 8)
        rng = np.random.default_rng(seed + 777)
        ks = [1, 5, 10, 20, 50, 100]
        k_curve = {}
        for k in ks:
            n_draws = 1 if k == 100 else 10
            mcs = []
            for d in range(n_draws):
                idx = np.arange(100) if k == 100 else rng.choice(100, size=k, replace=False)
                Xk = mf[:, idx, :].mean(axis=1)
                mp = memory_profile(Xk, u, K=40, n_folds=5, gap=40, n_null=60, seed=seed + 1000 * k + d)
                mcs.append(mp["MC_mem"])
            k_curve[str(k)] = dict(median=float(np.median(mcs)), min=float(min(mcs)), max=float(max(mcs)))
        mp_full = memory_profile(XL, u, K=40, n_folds=5, gap=40, n_null=60, seed=seed + 55555)
        st, Pm, Mm, omP2 = _classify(XL)
        return dict(
            tag=tag, group=job["group"], seed=seed, state=st, P_mean=Pm, M_mean=Mm,
            MC_group27=mp_full["MC_mem"], k_curve=k_curve, elapsed_s=round(time.time() - t0, 2)
        )
    else:
        raise ValueError(kind)

    mp = memory_profile(XL, u, K=40, n_folds=5, gap=40, n_null=60, seed=seed + 12345)
    st, Pm, Mm, omP2 = _classify(XL)
    return dict(
        tag=tag,
        group=job["group"],
        seed=seed,
        state=st,
        P_mean=round(Pm, 4),
        M_mean=round(Mm, 4),
        one_minus_P2=round(omP2, 5),
        mean_dist=round(float(XL[:, 10].mean()), 3),
        Rg_mean=round(float(XL[:, 9].mean()), 3),
        coh_min=round(float(coh.min()), 4),
        frac_capped=round(float(fc), 4),
        ac_tau_proxy_s=round(_ac_decay_proxy(XL[:, 10]), 1),
        MC_mem=round(mp["MC_mem"], 4),
        m0=round(mp["r2_0"], 4),
        m1=round(float(mp["r2"][1]), 4),
        tau_mem=round(mp["tau_mem"], 2),
        thr=round(mp["thr"], 5),
        elapsed_s=round(time.time() - t0, 2),
    )


def build_jobs():
    jobs = []
    # Block 1A: Matched-spread arenas + open reference
    b1a = [
        ("B1A_swarm_open", dict(dro=0.0, interact=True)),
        ("B1A_mill_open", dict(dro=2.0, interact=True)),
        ("B1A_nonint_R25_w3", dict(dro=0.0, interact=False, arena_R=25.0, arena_w=3.0)),
        ("B1A_nonint_R12_w2", dict(dro=0.0, interact=False, arena_R=12.0, arena_w=2.0)),
        ("B1A_nonint_R11.3_w1.5", dict(dro=0.0, interact=False, arena_R=11.3, arena_w=1.5)),
    ]
    for gi, (grp, kw) in enumerate(b1a):
        for r in range(3):
            jobs.append(dict(kind="simx", group=grp, tag=f"{grp}_r{r}", seed=14100 + gi * 10 + r, kw=kw))

    # Block 1B: Damping-matched tethered-to-home
    for gi, sig in enumerate([0.05, 0.30, 0.60, 1.00]):
        grp = f"B1B_tether_sig{sig:.2f}"
        for r in range(3):
            jobs.append(dict(kind="simx", group=grp, tag=f"{grp}_r{r}", seed=14200 + gi * 10 + r,
                             kw=dict(dro=0.0, interact=False, tether=2, sigma=sig)))

    # Block 1C: k-member subset averaging curve
    b1c = [
        ("B1C_ksub_swarm", dict(dro=0.0, interact=True)),
        ("B1C_ksub_mill", dict(dro=2.0, interact=True)),
        ("B1C_ksub_tether", dict(dro=0.0, interact=False, tether=2, sigma=0.05)),
    ]
    for gi, (grp, kw) in enumerate(b1c):
        for r in range(3):
            jobs.append(dict(kind="ksubset", group=grp, tag=f"{grp}_r{r}", seed=14300 + gi * 10 + r, kw=kw))

    # Block 2: Time-step tau convergence (diffusion-matched sigma)
    for ti, (tau, H) in enumerate([(0.10, 10), (0.05, 20), (0.02, 50)]):
        sig_t = 0.05 * np.sqrt(tau / 0.10)
        for ci, (cname, dro, al) in enumerate([("swarm", 0.0, False), ("mill", 2.0, False), ("polar14", 14.0, True)]):
            if tau == 0.10 and cname in ("swarm", "mill"):
                continue  # already run in B1A
            grp = f"B2_tau{tau:.2f}_{cname}"
            for r in range(3):
                jobs.append(dict(kind="simx", group=grp, tag=f"{grp}_r{r}", seed=14400 + ti * 100 + ci * 10 + r,
                                 kw=dict(dro=dro, init_aligned=al, tau=tau, H=H, sigma=sig_t)))

    # Base dict for alt modes
    base_alt = dict(N=100, H=10, n_burn_int=600, n_samples=4000, s0=3.0, gamma=0.2,
                    rr=1.0, dra=14.0, fov_deg=270.0, turn_deg_per_s=40.0, tau=0.1, sigma=0.05,
                    kappa=1.2, knn_k=7, wo_topo=0.0, grad_L=10.0)

    # Block 3A: Smooth soft turning (NO hard cap), kappa = 1.2 rad/s
    for ci, (cname, dro, al) in enumerate([("swarm", 0.0, False), ("mill", 2.0, False), ("polar14", 14.0, True)]):
        grp = f"B3A_soft_{cname}"
        for r in range(3):
            p = dict(base_alt, dro=dro, init_aligned=al, mode=1, kappa=1.2)
            jobs.append(dict(kind="alt", group=grp, tag=f"{grp}_r{r}", seed=14700 + ci * 10 + r, p=p))

    # Block 3B: Topological k=7 NN (alignment weight w_o = 0.0, 0.35, 0.90)
    for ci, (cname, wo, al) in enumerate([("wo0.00", 0.0, False), ("wo0.35", 0.35, False), ("wo0.90", 0.90, True)]):
        grp = f"B3B_topo7_{cname}"
        for r in range(3):
            p = dict(base_alt, dro=0.0, init_aligned=al, mode=2, knn_k=7, wo_topo=wo)
            jobs.append(dict(kind="alt", group=grp, tag=f"{grp}_r{r}", seed=14800 + ci * 10 + r, p=p))

    # Block 4: Spatially non-uniform speed gradient (tanh((x - xbar)/10))
    for ci, (cname, dro, al) in enumerate([("swarm", 0.0, False), ("mill", 2.0, False), ("polar10", 10.0, True), ("polar14", 14.0, True)]):
        grp = f"B4_grad_{cname}"
        for r in range(3):
            p = dict(base_alt, dro=dro, init_aligned=al, mode=3, grad_L=10.0)
            jobs.append(dict(kind="alt", group=grp, tag=f"{grp}_r{r}", seed=14900 + ci * 10 + r, p=p))

    return jobs


def main():
    t_start = time.time()
    # Parent-process Numba warmup before multiprocessing
    print("Warming up Numba kernels...", flush=True)
    run_simx(1, n_burn_int=5, n_samples=50, dro=0.0)
    _simulate_alt(20, np.zeros(20), 5, 5, 3.0, 0.2, 1.0, 0.0, 14.0, 270.0, 40.0, 0.1, 0.05,
                  1, 5.0, False, 1, 1.2, 7, 0.0, 10.0)
    print(f"Warmup done in {time.time() - t_start:.1f}s.", flush=True)

    jobs = build_jobs()
    print(f"Launching {len(jobs)} jobs across 6 workers...", flush=True)
    results = []
    with cf.ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        for idx, fut in enumerate(cf.as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            if idx % 10 == 0 or idx == len(jobs):
                print(f"  completed {idx}/{len(jobs)} ({time.time() - t_start:.1f}s)", flush=True)

    results.sort(key=lambda r: r["tag"])
    ap = argparse.ArgumentParser(description="Run supplementary control simulations (Supplementary Note 8).")
    ap.add_argument("--out", default=str(CODE_ROOT / "runs" / "supplementary_controls"), help="Output directory")
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "supplementary_controls_results.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {len(results)} runs to {out_file} in {time.time() - t_start:.1f}s.\n")

    # Compact summary by group
    by_grp = {}
    for r in results:
        by_grp.setdefault(r["group"], []).append(r)
    for grp, rows in sorted(by_grp.items()):
        if "k_curve" in rows[0]:
            print(f"=== {grp} ===")
            for k in ["1", "5", "10", "20", "50", "100"]:
                meds = [r["k_curve"][k]["median"] for r in rows]
                print(f"  k={k:>3s}: med={np.median(meds):.4f} ({min(meds):.4f}--{max(meds):.4f})")
            g27 = [r["MC_group27"] for r in rows]
            print(f"  grp27: med={np.median(g27):.4f} ({min(g27):.4f}--{max(g27):.4f})")
        else:
            mcs = [r["MC_mem"] for r in rows]
            mds = [r["mean_dist"] for r in rows]
            ps = [r["P_mean"] for r in rows]
            ms = [r["M_mean"] for r in rows]
            sts = [r["state"] for r in rows]
            fcs = [r["frac_capped"] for r in rows]
            acs = [r["ac_tau_proxy_s"] for r in rows]
            m0s = [r["m0"] for r in rows]
            print(f"{grp:24s} | st={sts} | MC={np.median(mcs):.3f} ({min(mcs):.3f}-{max(mcs):.3f}) | m0={np.median(m0s):.2f} | md={np.median(mds):.1f} | P={np.median(ps):.2f} M={np.median(ms):.2f} | cap={np.median(fcs):.2f} | ac_t={np.median(acs):.0f}s")


if __name__ == "__main__":
    main()
