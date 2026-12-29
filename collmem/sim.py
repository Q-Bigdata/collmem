"""
collmem.sim -- zonal (repulsion-orientation-attraction) model of collective motion
in two dimensions, driven by a weak, scalar, randomly varying environmental input.

Model after Couzin et al. (2002) J. Theor. Biol. 218:1-11 (2D version).
Units: body lengths (BL) and seconds.

Two input channels (either can be switched off):
  * speed channel   : s_i(t) = s0 * (1 + gamma * u(t))   (e.g. light level -> swim speed)
  * heading channel : desired direction d_i <- unit(d_i) + beta * u(t) * e_x  (weak global cue)

u(t) is piecewise constant, i.i.d. U[-1, 1], held for H integration steps.
Features describing the group state are recorded at the end of every input interval.
All features are invariant to agent labels (permutation-invariant), i.e. computable from
anonymous tracking data.
"""
import numpy as np
from numba import njit

# ----------------------------------------------------------------------------------
# feature names (order fixed a priori; see Methods)
# ----------------------------------------------------------------------------------
SUMMARY_NAMES = [
    "P", "mx", "my", "M_signed", "M_abs", "Vx", "Vy", "V_abs", "mean_speed",
    "Rg", "mean_dist", "std_dist", "lam1", "lam2", "anisotropy", "cos2phi", "sin2phi",
    "elong_along_heading", "nnd_mean", "nnd_std", "n_within2", "n_within5",
    "frac_repulsion", "local_align", "turn_abs_mean", "turn_std", "radial_vel",
]
RADIAL_EDGES = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0, 1e9])
RADIAL_NAMES = ["rad_%d" % i for i in range(8)]
HEAD_NAMES = ["head_%d" % i for i in range(8)]
GRID_N = 5
GRID_CELL = 3.0
OCC_NAMES = ["occ_%d_%d" % (i, j) for i in range(GRID_N) for j in range(GRID_N)]
FEATURE_NAMES = SUMMARY_NAMES + RADIAL_NAMES + HEAD_NAMES + OCC_NAMES
N_SUMMARY = len(SUMMARY_NAMES)
N_FEAT = len(FEATURE_NAMES)
IDX = {
    "summary": np.arange(0, N_SUMMARY),
    "order_only": np.array([0, 1, 2, 3, 4]),
    "order_kinematic": np.arange(0, 9),
    "extended": np.arange(0, N_FEAT),
}


@njit(cache=True)
def _features(px, py, hx, hy, spd, phx, phy, cx_prev, cy_prev, tau, rr, out):
    N = px.shape[0]
    # centroid
    cx = 0.0
    cy = 0.0
    for i in range(N):
        cx += px[i]
        cy += py[i]
    cx /= N
    cy /= N
    # polarisation / mean heading
    mx = 0.0
    my = 0.0
    for i in range(N):
        mx += hx[i]
        my += hy[i]
    mx /= N
    my /= N
    P = np.sqrt(mx * mx + my * my)
    # milling (normalised angular momentum about centroid)
    msum = 0.0
    radv = 0.0
    sd = 0.0
    sd2 = 0.0
    gxx = 0.0
    gyy = 0.0
    gxy = 0.0
    for i in range(N):
        rx = px[i] - cx
        ry = py[i] - cy
        d = np.sqrt(rx * rx + ry * ry)
        sd += d
        sd2 += d * d
        gxx += rx * rx
        gyy += ry * ry
        gxy += rx * ry
        if d > 1e-9:
            msum += (rx * hy[i] - ry * hx[i]) / d
            radv += (rx * hx[i] + ry * hy[i]) / d
    Msig = msum / N
    radv /= N
    mean_d = sd / N
    var_d = sd2 / N - mean_d * mean_d
    if var_d < 0.0:
        var_d = 0.0
    Rg = np.sqrt(sd2 / N)
    gxx /= N
    gyy /= N
    gxy /= N
    tr = gxx + gyy
    det = gxx * gyy - gxy * gxy
    disc = tr * tr / 4.0 - det
    if disc < 0.0:
        disc = 0.0
    lam1 = tr / 2.0 + np.sqrt(disc)
    lam2 = tr / 2.0 - np.sqrt(disc)
    if lam2 < 0.0:
        lam2 = 0.0
    if lam1 + lam2 > 1e-12:
        aniso = (lam1 - lam2) / (lam1 + lam2)
    else:
        aniso = 0.0
    phi = 0.5 * np.arctan2(2.0 * gxy, gxx - gyy)  # major-axis angle
    c2 = np.cos(2.0 * phi) * aniso
    s2 = np.sin(2.0 * phi) * aniso
    if P > 1e-9:
        el = abs(np.cos(phi) * mx / P + np.sin(phi) * my / P) * aniso
    else:
        el = 0.0
    # centroid velocity
    Vx = (cx - cx_prev) / tau
    Vy = (cy - cy_prev) / tau
    Vabs = np.sqrt(Vx * Vx + Vy * Vy)
    ms = 0.0
    for i in range(N):
        ms += spd[i]
    ms /= N
    # neighbour statistics
    nn_sum = 0.0
    nn_sq = 0.0
    n2 = 0.0
    n5 = 0.0
    nrep = 0.0
    la = 0.0
    for i in range(N):
        best = 1e18
        jbest = -1
        has_rep = False
        for j in range(N):
            if j == i:
                continue
            dx = px[j] - px[i]
            dy = py[j] - py[i]
            dd = dx * dx + dy * dy
            if dd < best:
                best = dd
                jbest = j
            if dd < 4.0:
                n2 += 1.0
            if dd < 25.0:
                n5 += 1.0
            if dd < rr * rr:
                has_rep = True
        if jbest >= 0:
            b = np.sqrt(best)
            nn_sum += b
            nn_sq += b * b
            la += hx[i] * hx[jbest] + hy[i] * hy[jbest]
        if has_rep:
            nrep += 1.0
    if N > 1:
        nn_mean = nn_sum / N
        nn_var = nn_sq / N - nn_mean * nn_mean
        if nn_var < 0.0:
            nn_var = 0.0
        nn_std = np.sqrt(nn_var)
        la /= N
    else:
        nn_mean = 0.0
        nn_std = 0.0
        la = 0.0
    n2 /= N
    n5 /= N
    nrep /= N
    # turning over last step
    ts = 0.0
    ts2 = 0.0
    for i in range(N):
        cr = phx[i] * hy[i] - phy[i] * hx[i]
        dt_ = phx[i] * hx[i] + phy[i] * hy[i]
        a = np.arctan2(cr, dt_)
        ts += abs(a)
        ts2 += a * a
    tam = ts / N
    tvar = ts2 / N - (ts / N) ** 2
    if tvar < 0.0:
        tvar = 0.0
    out[0] = P
    out[1] = mx
    out[2] = my
    out[3] = Msig
    out[4] = abs(Msig)
    out[5] = Vx
    out[6] = Vy
    out[7] = Vabs
    out[8] = ms
    out[9] = Rg
    out[10] = mean_d
    out[11] = np.sqrt(var_d)
    out[12] = lam1
    out[13] = lam2
    out[14] = aniso
    out[15] = c2
    out[16] = s2
    out[17] = el
    out[18] = nn_mean
    out[19] = nn_std
    out[20] = n2
    out[21] = n5
    out[22] = nrep
    out[23] = la
    out[24] = tam
    out[25] = np.sqrt(tvar)
    out[26] = radv
    # radial occupancy histogram
    base = 27
    for b in range(8):
        out[base + b] = 0.0
    for i in range(N):
        rx = px[i] - cx
        ry = py[i] - cy
        d = np.sqrt(rx * rx + ry * ry)
        for b in range(8):
            if d >= RADIAL_EDGES[b] and d < RADIAL_EDGES[b + 1]:
                out[base + b] += 1.0 / N
                break
    # heading histogram (lab frame)
    base = 35
    for b in range(8):
        out[base + b] = 0.0
    for i in range(N):
        ang = np.arctan2(hy[i], hx[i]) + np.pi
        b = int(ang / (2.0 * np.pi) * 8.0)
        if b > 7:
            b = 7
        if b < 0:
            b = 0
        out[base + b] += 1.0 / N
    # coarse occupancy map around centroid (lab frame)
    base = 43
    for b in range(GRID_N * GRID_N):
        out[base + b] = 0.0
    half = GRID_N * GRID_CELL / 2.0
    for i in range(N):
        rx = px[i] - cx + half
        ry = py[i] - cy + half
        gi = int(np.floor(rx / GRID_CELL))
        gj = int(np.floor(ry / GRID_CELL))
        if gi >= 0 and gi < GRID_N and gj >= 0 and gj < GRID_N:
            out[base + gi * GRID_N + gj] += 1.0 / N
    return cx, cy


@njit(cache=True)
def _largest_component(px, py, rlink):
    N = px.shape[0]
    parent = np.arange(N)
    for i in range(N):
        for j in range(i + 1, N):
            dx = px[j] - px[i]
            dy = py[j] - py[i]
            if dx * dx + dy * dy < rlink * rlink:
                # union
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
        counts[a] += 1
    return counts.max() / N


@njit(cache=True)
def simulate(N, u, H, n_burn_int, s0, gamma, beta, rr, dro, dra, fov_deg,
             turn_deg_per_s, tau, sigma, interact, seed, init_radius, n_feat, init_aligned):
    """Run the model. u has length n_burn_int + n_samples. Returns (X, cohesion).
    init_aligned: if True all agents start with one common (random) heading, else random headings."""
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
    # initial condition: uniform in a disc, random headings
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
    spd = np.empty(N)
    phx = hx.copy()
    phy = hy.copy()
    X = np.zeros((n_samples, n_feat))
    coh = np.zeros(n_samples)
    feat = np.zeros(n_feat)
    cx_prev = 0.0
    cy_prev = 0.0
    for it in range(n_int):
        ui = u[it]
        sp = s0 * (1.0 + gamma * ui)
        for st in range(H):
            # desired directions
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
                        # field of perception (blind angle behind)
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
                # heading channel: weak global directional cue along +/- x
                if beta != 0.0:
                    dx_ += beta * ui
                    nrm = np.sqrt(dx_ * dx_ + dy_ * dy_)
                    if nrm > 1e-12:
                        dx_ /= nrm
                        dy_ /= nrm
                # rotational noise
                ang = sigma * np.random.standard_normal()
                c = np.cos(ang)
                s = np.sin(ang)
                dxs[i] = c * dx_ - s * dy_
                dys[i] = s * dx_ + c * dy_
            # turn (limited turning rate) and move
            cxs = 0.0
            cys = 0.0
            for i in range(N):
                cxs += px[i]
                cys += py[i]
            cx_prev = cxs / N
            cy_prev = cys / N
            for i in range(N):
                phx[i] = hx[i]
                phy[i] = hy[i]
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
                spd[i] = sp
                px[i] += sp * hx[i] * tau
                py[i] += sp * hy[i] * tau
        if it >= n_burn_int:
            k = it - n_burn_int
            _features(px, py, hx, hy, spd, phx, phy, cx_prev, cy_prev, tau, rr, feat)
            for f in range(n_feat):
                X[k, f] = feat[f]
            if N > 1:
                coh[k] = _largest_component(px, py, ra if interact else 1e9)
            else:
                coh[k] = 1.0
    return X, coh


DEFAULTS = dict(
    N=100, H=10, n_burn_int=300, n_samples=4000, s0=3.0, gamma=0.2, beta=0.0,
    rr=1.0, dro=2.0, dra=14.0, fov_deg=270.0, turn_deg_per_s=40.0, tau=0.1,
    sigma=0.05, interact=True, init_radius=None, init_aligned=False,
)


def run(seed, input_seed=None, **kw):
    """Convenience wrapper. Returns dict with u (recorded part), X, cohesion, params."""
    p = dict(DEFAULTS)
    p.update(kw)
    if p["init_radius"] is None:
        p["init_radius"] = float(np.sqrt(p["N"]))  # ~1 agent per BL^2 initial density
    rng = np.random.default_rng(seed if input_seed is None else input_seed)
    n_int = p["n_burn_int"] + p["n_samples"]
    u = rng.uniform(-1.0, 1.0, n_int)
    X, coh = simulate(int(p["N"]), u, int(p["H"]), int(p["n_burn_int"]), float(p["s0"]),
                      float(p["gamma"]), float(p["beta"]), float(p["rr"]), float(p["dro"]),
                      float(p["dra"]), float(p["fov_deg"]), float(p["turn_deg_per_s"]),
                      float(p["tau"]), float(p["sigma"]), bool(p["interact"]), int(seed) % (2**31 - 1),
                      float(p["init_radius"]), N_FEAT, bool(p["init_aligned"]))
    return dict(u=u[p["n_burn_int"]:], X=X, coh=coh, params=p)


def classify_states(P, M, hi=0.65, lo=0.35):
    """Tunstrom et al. (2013) thresholds: polarised, milling, swarm, transitional."""
    P = np.asarray(P)
    M = np.asarray(M)
    pol = (P > hi) & (M < lo)
    mil = (P < lo) & (M > hi)
    swa = (P < lo) & (M < lo)
    tra = ~(pol | mil | swa)
    return dict(polarised=pol.mean(), milling=mil.mean(), swarm=swa.mean(), transitional=tra.mean())
