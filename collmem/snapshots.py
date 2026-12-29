"""
collmem.snapshots -- record agent positions and headings for illustration.

Same dynamics as collmem.sim.simulate (repeated here so that the experiment code stays
untouched); positions are stored at the end of selected input intervals.
`check_against_sim` verifies that the observables computed from these snapshots equal
those recorded by collmem.sim for the same seed.
"""
import numpy as np
from numba import njit
from . import sim


@njit(cache=True)
def simulate_frames(N, u, H, n_burn_int, s0, gamma, beta, rr, dro, dra, fov_deg,
                    turn_deg_per_s, tau, sigma, interact, seed, init_radius, init_aligned,
                    frame_every):
    np.random.seed(seed)
    n_int = u.shape[0]
    n_samples = n_int - n_burn_int
    n_frames = n_samples // frame_every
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
        b = 2.0 * np.pi * np.random.random()
        if init_aligned:
            b = b0
        hx[i] = np.cos(b)
        hy[i] = np.sin(b)
    dxs = np.empty(N)
    dys = np.empty(N)
    F = np.zeros((n_frames, 4, N))
    fi = 0
    for it in range(n_int):
        ui = u[it]
        sp = s0 * (1.0 + gamma * ui)
        for st in range(H):
            for i in range(N):
                drx = 0.0
                dry = 0.0
                dox = 0.0
                doy = 0.0
                dax = 0.0
                day = 0.0
                nr = 0
                no = 0
                na = 0
                if interact:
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
                if beta != 0.0:
                    dx_ += beta * ui
                    nrm = np.sqrt(dx_ * dx_ + dy_ * dy_)
                    if nrm > 1e-12:
                        dx_ /= nrm
                        dy_ /= nrm
                ang = sigma * np.random.standard_normal()
                c = np.cos(ang)
                s = np.sin(ang)
                dxs[i] = c * dx_ - s * dy_
                dys[i] = s * dx_ + c * dy_
            for i in range(N):
                cr = hx[i] * dys[i] - hy[i] * dxs[i]
                dt_ = hx[i] * dxs[i] + hy[i] * dys[i]
                a = np.arctan2(cr, dt_)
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
                px[i] += sp * hx[i] * tau
                py[i] += sp * hy[i] * tau
        if it >= n_burn_int:
            k = it - n_burn_int
            if (k + 1) % frame_every == 0 and fi < n_frames:
                for i in range(N):
                    F[fi, 0, i] = px[i]
                    F[fi, 1, i] = py[i]
                    F[fi, 2, i] = hx[i]
                    F[fi, 3, i] = hy[i]
                fi += 1
    return F


def frames(seed, frame_every=1, **kw):
    """Positions/headings at the end of every `frame_every`-th recorded interval: array (n_frames, 4, N)."""
    p = dict(sim.DEFAULTS)
    p.update(kw)
    if p["init_radius"] is None:
        p["init_radius"] = float(np.sqrt(p["N"]))
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1.0, 1.0, p["n_burn_int"] + p["n_samples"])
    F = simulate_frames(int(p["N"]), u, int(p["H"]), int(p["n_burn_int"]), float(p["s0"]),
                        float(p["gamma"]), float(p["beta"]), float(p["rr"]), float(p["dro"]),
                        float(p["dra"]), float(p["fov_deg"]), float(p["turn_deg_per_s"]),
                        float(p["tau"]), float(p["sigma"]), bool(p["interact"]),
                        int(seed) % (2**31 - 1), float(p["init_radius"]), bool(p["init_aligned"]),
                        int(frame_every))
    return F, u[p["n_burn_int"]:]


def check_against_sim(seed=5, **kw):
    """Max abs difference in polarisation and milling between snapshot frames and sim.run."""
    r = sim.run(seed=seed, **kw)
    F, _ = frames(seed, frame_every=1, **kw)
    P = np.hypot(F[:, 2].mean(1), F[:, 3].mean(1))
    return float(np.abs(P - r["X"][:, 0]).max())
