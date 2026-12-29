"""
collmem.simx -- extended simulator for confinement, alternative-rule and gradient analyses.

The dynamics are those of collmem.sim.simulate, line for line, with options that are
off by default.  With default options the trajectory is bit-for-bit identical to
collmem.sim.simulate for the same seed and input (checked in tests/check_simx.py).

Additions
---------
* observables of the largest connected cluster (agents linked when closer than the
  attraction range r_a) are recorded beside the whole-group observables;
* per-agent speed gains (speed s_i = s0 * (1 + gamma * g_i * u)), g_i = 1 by default;
* non-social tethers: with interact=False, each agent steers towards a fixed point
  (tether=1: a common centre at the origin; tether=2: its own starting position);
* a circular arena of radius arena_R with a wall zone of width arena_w;
* a directional cue applied after the turning limit (beta_post), beside the original
  cue added to the desired direction before the turning limit (beta);
* a start from a given state (positions and headings), used for paired pulses;
* turning statistics (fraction of agent-steps at the turning limit, mean |turn|);
* optional frames of positions and headings.
"""
import numpy as np
from numba import njit
from .sim import _features, N_FEAT

N_EXTRA = 6
EXTRA_NAMES = ["arena_centroid_dist", "arena_centroid_radvel", "arena_mean_dist",
               "arena_radial_heading", "axis15_mean_heading", "axis15_agents"]


@njit(cache=True)
def _components(px, py, rlink, root):
    """Union-find as in sim._largest_component; fills root[i]; returns (largest root, fraction)."""
    N = px.shape[0]
    parent = np.arange(N)
    for i in range(N):
        for j in range(i + 1, N):
            dx = px[j] - px[i]
            dy = py[j] - py[i]
            if dx * dx + dy * dy < rlink * rlink:
                a = i
                while parent[a] != a:
                    a = parent[a]
                b = j
                while parent[b] != b:
                    b = parent[b]
                if a != b:
                    parent[b] = a
    counts = np.zeros(N, dtype=np.int64)
    for i in range(N):
        a = i
        while parent[a] != a:
            a = parent[a]
        root[i] = a
        counts[a] += 1
    best = 0
    for i in range(N):
        if counts[i] > counts[best]:
            best = i
    return best, counts.max() / N


@njit(cache=True)
def simulate_x(N, u, H, n_burn_int, s0, gamma, gains, beta, beta_post, rr, dro, dra,
               fov_deg, turn_deg_per_s, tau, sigma, interact, tether, arena_R, arena_w,
               seed, init_radius, n_feat, init_aligned, init_jitter, use_state, state0,
               frame_mode, frame_every):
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
    cos15 = np.cos(15.0 * np.pi / 180.0)
    px = np.empty(N)
    py = np.empty(N)
    hx = np.empty(N)
    hy = np.empty(N)
    if use_state:
        for i in range(N):
            px[i] = state0[0, i]
            py[i] = state0[1, i]
            hx[i] = state0[2, i]
            hy[i] = state0[3, i]
    else:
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
        px[0] += init_jitter
    homex = px.copy()
    homey = py.copy()
    if use_state and state0.shape[0] >= 6:
        # a continuation of a tethered run keeps the tether points of the original run
        for i in range(N):
            homex[i] = state0[4, i]
            homey[i] = state0[5, i]
    dxs = np.empty(N)
    dys = np.empty(N)
    spd = np.empty(N)
    phx = hx.copy()
    phy = hy.copy()
    pxp = px.copy()
    pyp = py.copy()
    X = np.zeros((n_samples, n_feat))
    XL = np.zeros((n_samples, n_feat))
    EX = np.zeros((n_samples, 6))
    coh = np.zeros(n_samples)
    feat = np.zeros(n_feat)
    featL = np.zeros(n_feat)
    root = np.zeros(N, dtype=np.int64)
    if frame_mode == 1:
        F = np.zeros((n_samples // frame_every, 6, N))
    elif frame_mode == 2:
        F = np.zeros((n_samples * H, 6, N))
    else:
        F = np.zeros((1, 6, 1))
    fi = 0
    n_cap = 0.0
    n_steps = 0.0
    turn_sum = 0.0
    cx_prev = 0.0
    cy_prev = 0.0
    rlink = ra if interact else 1e9
    for it in range(n_int):
        ui = u[it]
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
                if tether > 0:
                    if tether == 1:
                        tx = -px[i]
                        ty = -py[i]
                    else:
                        tx = homex[i] - px[i]
                        ty = homey[i] - py[i]
                    tn = np.sqrt(tx * tx + ty * ty)
                    if tn > 1e-12:
                        dx_ = tx / tn
                        dy_ = ty / tn
                    else:
                        dx_ = hx[i]
                        dy_ = hy[i]
                if arena_R > 0.0:
                    rho = np.sqrt(px[i] * px[i] + py[i] * py[i])
                    if rho > arena_R - arena_w and rho > 1e-12:
                        cw = 2.0 * (rho - (arena_R - arena_w)) / arena_w
                        nrm = np.sqrt(dx_ * dx_ + dy_ * dy_)
                        if nrm > 1e-12:
                            dx_ /= nrm
                            dy_ /= nrm
                        dx_ -= cw * px[i] / rho
                        dy_ -= cw * py[i] / rho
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
            cxs = 0.0
            cys = 0.0
            for i in range(N):
                cxs += px[i]
                cys += py[i]
            cx_prev = cxs / N
            cy_prev = cys / N
            if st == H - 1:
                for i in range(N):
                    pxp[i] = px[i]
                    pyp[i] = py[i]
            for i in range(N):
                phx[i] = hx[i]
                phy[i] = hy[i]
                cr = hx[i] * dys[i] - hy[i] * dxs[i]
                dt_ = hx[i] * dxs[i] + hy[i] * dys[i]
                a = np.arctan2(cr, dt_)
                if abs(a) <= max_turn:
                    hx[i] = dxs[i]
                    hy[i] = dys[i]
                    if it >= n_burn_int:
                        turn_sum += abs(a)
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
                        turn_sum += max_turn
                if it >= n_burn_int:
                    n_steps += 1.0
                if beta_post != 0.0:
                    hx[i] += beta_post * ui
                    nrm = np.sqrt(hx[i] * hx[i] + hy[i] * hy[i])
                    hx[i] /= nrm
                    hy[i] /= nrm
                spi = s0 * (1.0 + gamma * gains[i] * ui)
                spd[i] = spi
                px[i] += spi * hx[i] * tau
                py[i] += spi * hy[i] * tau
                if arena_R > 0.0:
                    rho = np.sqrt(px[i] * px[i] + py[i] * py[i])
                    if rho > arena_R:
                        px[i] *= arena_R / rho
                        py[i] *= arena_R / rho
            if frame_mode == 2 and it >= n_burn_int:
                for i in range(N):
                    F[fi, 0, i] = px[i]
                    F[fi, 1, i] = py[i]
                    F[fi, 2, i] = hx[i]
                    F[fi, 3, i] = hy[i]
                    F[fi, 4, i] = phx[i]
                    F[fi, 5, i] = phy[i]
                fi += 1
        if it >= n_burn_int:
            k = it - n_burn_int
            _features(px, py, hx, hy, spd, phx, phy, cx_prev, cy_prev, tau, rr, feat)
            for f in range(n_feat):
                X[k, f] = feat[f]
            if N > 1:
                best, frac = _components(px, py, rlink, root)
                coh[k] = frac
            else:
                best = 0
                frac = 1.0
                coh[k] = 1.0
                root[0] = 0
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
                cpx = 0.0
                cpy = 0.0
                for i in range(N):
                    if root[i] == best:
                        spx[q] = px[i]
                        spy[q] = py[i]
                        shx[q] = hx[i]
                        shy[q] = hy[i]
                        ssp[q] = spd[i]
                        sphx[q] = phx[i]
                        sphy[q] = phy[i]
                        cpx += pxp[i]
                        cpy += pyp[i]
                        q += 1
                _features(spx, spy, shx, shy, ssp, sphx, sphy, cpx / nL, cpy / nL, tau, rr, featL)
                for f in range(n_feat):
                    XL[k, f] = featL[f]
            else:
                for f in range(n_feat):
                    XL[k, f] = feat[f]
            # arena-referenced and cue-axis observables (whole group)
            cx = 0.0
            cy = 0.0
            mxh = 0.0
            myh = 0.0
            md = 0.0
            mrh = 0.0
            nax = 0.0
            for i in range(N):
                cx += px[i]
                cy += py[i]
                mxh += hx[i]
                myh += hy[i]
                rho = np.sqrt(px[i] * px[i] + py[i] * py[i])
                md += rho
                if rho > 1e-12:
                    mrh += (px[i] * hx[i] + py[i] * hy[i]) / rho
                if abs(hx[i]) > cos15:
                    nax += 1.0
            cx /= N
            cy /= N
            mxh /= N
            myh /= N
            cd = np.sqrt(cx * cx + cy * cy)
            EX[k, 0] = cd
            vcx = (cx - cx_prev) / tau
            vcy = (cy - cy_prev) / tau
            if cd > 1e-12:
                EX[k, 1] = (cx * vcx + cy * vcy) / cd
            EX[k, 2] = md / N
            EX[k, 3] = mrh / N
            pm = np.sqrt(mxh * mxh + myh * myh)
            if pm > 1e-12 and abs(mxh / pm) > cos15:
                EX[k, 4] = 1.0
            EX[k, 5] = nax / N
            if frame_mode == 1 and (k + 1) % frame_every == 0 and fi < F.shape[0]:
                for i in range(N):
                    F[fi, 0, i] = px[i]
                    F[fi, 1, i] = py[i]
                    F[fi, 2, i] = hx[i]
                    F[fi, 3, i] = hy[i]
                    F[fi, 4, i] = phx[i]
                    F[fi, 5, i] = phy[i]
                fi += 1
    stats = np.zeros(2)
    if n_steps > 0:
        stats[0] = n_cap / n_steps
        stats[1] = turn_sum / n_steps
    return X, XL, EX, coh, stats, F


@njit(cache=True)
def initial_positions(seed, N, init_radius, init_jitter):
    """Starting positions drawn exactly as simulate_x draws them (tether points of a run)."""
    np.random.seed(seed)
    px = np.empty(N)
    py = np.empty(N)
    np.random.random()
    for i in range(N):
        r = init_radius * np.sqrt(np.random.random())
        a = 2.0 * np.pi * np.random.random()
        px[i] = r * np.cos(a)
        py[i] = r * np.sin(a)
        np.random.random()
    px[0] += init_jitter
    return px, py


def tether_points(seed, **kw):
    """Tether points (starting positions) of simx.run(seed, **kw) when it starts from scratch."""
    p = dict(DEFAULTS)
    p.update(kw)
    r0 = float(np.sqrt(p["N"])) if p["init_radius"] is None else float(p["init_radius"])
    return initial_positions(int(seed) % (2**31 - 1), int(p["N"]), r0, float(p["init_jitter"]))


DEFAULTS = dict(
    N=100, H=10, n_burn_int=600, n_samples=4000, s0=3.0, gamma=0.2, beta=0.0, beta_post=0.0,
    rr=1.0, dro=2.0, dra=14.0, fov_deg=270.0, turn_deg_per_s=40.0, tau=0.1,
    sigma=0.05, interact=True, tether=0, arena_R=0.0, arena_w=3.0, init_radius=None,
    init_aligned=False, init_jitter=0.0, gain_cv=0.0,
)


def run(seed, input_seed=None, u=None, state0=None, frame_mode=0, frame_every=1, **kw):
    """Run the extended model. Returns dict with u (recorded part), X, XL, EX, coh, turn stats, frames."""
    p = dict(DEFAULTS)
    p.update(kw)
    if p["init_radius"] is None:
        p["init_radius"] = float(np.sqrt(p["N"]))
    N = int(p["N"])
    n_int = p["n_burn_int"] + p["n_samples"]
    if u is None:
        rng = np.random.default_rng(seed if input_seed is None else input_seed)
        u = rng.uniform(-1.0, 1.0, n_int)
    u = np.asarray(u, float)
    assert len(u) == n_int
    if p["gain_cv"] > 0:
        gains = 1.0 + p["gain_cv"] * np.random.default_rng(int(seed) + 99991).standard_normal(N)
    else:
        gains = np.ones(N)
    use_state = state0 is not None
    st0 = np.asarray(state0, float) if use_state else np.zeros((4, N))
    X, XL, EX, coh, ts, F = simulate_x(
        N, u, int(p["H"]), int(p["n_burn_int"]), float(p["s0"]), float(p["gamma"]), gains,
        float(p["beta"]), float(p["beta_post"]), float(p["rr"]), float(p["dro"]), float(p["dra"]),
        float(p["fov_deg"]), float(p["turn_deg_per_s"]), float(p["tau"]), float(p["sigma"]),
        bool(p["interact"]), int(p["tether"]), float(p["arena_R"]), float(p["arena_w"]),
        int(seed) % (2**31 - 1), float(p["init_radius"]), N_FEAT, bool(p["init_aligned"]),
        float(p["init_jitter"]), use_state, st0, int(frame_mode), int(frame_every))
    return dict(u=u[p["n_burn_int"]:], X=X, XL=XL, EX=EX, coh=coh, frac_capped=float(ts[0]),
                mean_abs_turn=float(ts[1]), frames=F if frame_mode else None, params=p, gains=gains)
