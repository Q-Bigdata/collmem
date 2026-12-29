"""
collmem.members -- what a single tracked member of a group carries about past input.

From frames recorded at the end of every input interval (positions, headings and the
headings one step earlier), compute for every agent a small set of its own observables:

  relational: distance to the group centroid, radial component of its heading,
              neighbours within 2 BL and 5 BL, nearest-neighbour distance,
              alignment with the group's mean heading, alignment with its nearest neighbour;
  intrinsic:  magnitude of its turn over the last step.

Its own speed is left out (it equals the present input).  Reading one member requires
following that individual over time, unlike the group observables of the main analysis.
"""
import numpy as np

REL = ["dist_centroid", "radial_heading", "n_within2", "n_within5", "nnd", "align_group", "align_nn"]
INTR = ["abs_turn"]
NAMES = REL + INTR


def member_features(F):
    """F: (T, 6, N) frames (px, py, hx, hy, phx, phy). Returns (T, N, 8)."""
    T, _, N = F.shape
    out = np.zeros((T, N, len(NAMES)))
    for t in range(T):
        px, py, hx, hy, phx, phy = F[t]
        cx, cy = px.mean(), py.mean()
        rx, ry = px - cx, py - cy
        d = np.hypot(rx, ry)
        dsafe = np.where(d > 1e-9, d, 1.0)
        radh = np.where(d > 1e-9, (rx * hx + ry * hy) / dsafe, 0.0)
        dx = px[None, :] - px[:, None]
        dy = py[None, :] - py[:, None]
        D2 = dx * dx + dy * dy
        np.fill_diagonal(D2, np.inf)
        n2 = (D2 < 4.0).sum(1)
        n5 = (D2 < 25.0).sum(1)
        jn = D2.argmin(1)
        nnd = np.sqrt(D2[np.arange(N), jn])
        mx, my = hx.mean(), hy.mean()
        Pm = np.hypot(mx, my)
        ag = (hx * mx + hy * my) / (Pm if Pm > 1e-12 else 1.0)
        an = hx * hx[jn] + hy * hy[jn]
        turn = np.abs(np.arctan2(phx * hy - phy * hx, phx * hx + phy * hy))
        out[t] = np.stack([d, radh, n2, n5, nnd, ag, an, turn], axis=1)
    return out
