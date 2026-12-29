"""Render publication-resolution (400 dpi) main and supplementary figures from archived Source Data.

Usage:
    python scripts/render_publication_figures.py --data path/to/archive-data --xlsx path/to/Source_Data.xlsx --out-main figures/main --out-si figures/si
"""
import argparse
import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
XLSX_PATH = REPO_ROOT / "data" / "Source_Data.xlsx"
MAIN_FIG_OUT = REPO_ROOT / "figures" / "main"
SI_FIG_OUT = REPO_ROOT / "figures" / "si"

COL = dict(swarm="#D55E00", milling="#0072B2", polarised="#009E73", mixed="#CC79A7", indiv="#6B6B6B")
COL2 = dict(swarm="#D55E00", mill="#0072B2", polar10="#009E73", polar14="#004D38", lone="#6B6B6B")
LAB = dict(swarm="Swarm", milling="Mill", polarised="Polarized", mixed="Mixed")
LAB2 = dict(swarm="Swarm (0 BL)", mill="Mill (2 BL)", polar10="Polarized, 10 BL",
            polar14="Polarized, 14 BL", lone="Lone individual")


def setup_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8,
        "axes.labelsize": 7.5,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    })


def panel_letter(ax, letter, dx=-0.16, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")


def load_json(name):
    return json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))


def classify_rows(rows):
    df = pd.DataFrame(rows)
    def _st(r):
        if r["frac_polarised"] > 0.8:
            return "polarised"
        if r["frac_milling"] > 0.8:
            return "milling"
        if r["frac_swarm"] > 0.8:
            return "swarm"
        return "mixed"
    df["state"] = df.apply(_st, axis=1)
    df["frag"] = df["coh_min"] < 0.9
    df["m1"] = [r["r2_summary"][1] for r in rows]
    return df


def draw_fig1(book):
    setup_rc()
    A = load_json("expA_transect")
    D = load_json("expD_controls")
    allthr = np.array([r["thr_summary"] for r in A])

    fig = plt.figure(figsize=(7.2, 4.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.85, 1.65], hspace=0.46,
                             left=0.03, right=0.985, top=0.97, bottom=0.11)
    axa = fig.add_subplot(outer[0])
    axa.set_xlim(0, 10)
    axa.set_ylim(0, 1.6)
    axa.axis("off")

    rng0 = np.random.default_rng(3)
    tt = np.arange(0, 1.6, 0.1)
    uu = rng0.uniform(-1, 1, len(tt))
    axa.step(0.1 + tt, 0.72 + 0.38 * uu, where="post", color="k", lw=1.0)
    axa.text(0.85, 1.45, "Input $u(t)$", ha="center", va="center")
    axa.text(0.85, 0.10, "new value every second", ha="center", va="center", fontsize=6.5, color="#555555")

    def arrow(x0, x1, y=0.72, txt=None):
        axa.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#333333"))
        if txt:
            axa.text((x0 + x1) / 2, y + 0.38, txt, ha="center", va="center", fontsize=6.5, color="#333333")

    arrow(1.85, 2.75, txt="sets every\nmember's speed")
    mill_df = book["Fig1b"].query("group == 'mill'")
    sc = 0.038
    axa.quiver(3.5 + sc * (mill_df.x_BL - mill_df.x_BL.mean()),
               0.68 + sc * 1.55 * (mill_df.y_BL - mill_df.y_BL.mean()),
               mill_df.heading_x, mill_df.heading_y,
               color=COL2["mill"], scale=85, width=0.0018, headwidth=3, headlength=3)
    axa.text(3.5, 1.50, "Group configuration", ha="center", va="center")
    arrow(4.3, 4.85)
    axa.text(5.9, 1.45, r"Observables $\mathbf{x}(t)$", ha="center", va="center")
    axa.text(5.9, 0.68, "spread, spacing,\nradial motion,\nneighbour counts,\norder parameters",
             ha="center", va="center", fontsize=6.5)
    arrow(6.95, 7.5)
    axa.text(8.8, 1.45, "Linear readout, held-out data", ha="center", va="center")
    # Use Computer Modern mathtext so \vartheta renders as unmistakable curly \vartheta (never looking like \theta)
    with plt.rc_context({"mathtext.fontset": "cm"}):
        axa.text(8.8, 0.68,
                 "$\\hat{u}(t-k)=\\mathbf{w}_k^{\\top}\\mathbf{x}(t)+b_k$\n"
                 "recall $m_k=\\mathrm{corr}^2(u,\\hat{u})$\n"
                 "$\\mathrm{MC}=\\sum_{k=1}^{40} m_k\\,\\mathbf{1}[m_k>\\vartheta]$",
                 ha="center", va="center", fontsize=6.8)
    panel_letter(axa, "a", dx=0.0, dy=0.95)

    bottom = outer[1].subgridspec(1, 2, width_ratios=[3.9, 2.5], wspace=0.22)
    snapg = bottom[0].subgridspec(1, 4, wspace=0.05)
    for j, (st, gname, ttl) in enumerate([
        ("swarm", "swarm", "Swarm"),
        ("mill", "mill", "Mill"),
        ("polar10", "polar10", "Polarized\n($P\\approx 0.83$)"),
        ("polar14", "polar", "Polarized\n($P\\approx 1.00$)"),
    ]):
        ax = fig.add_subplot(snapg[0, j])
        grp = book["Fig1b"].query("group == @gname")
        if grp.empty:
            grp = book["Fig1b"].query("group == @st")
        px, py = grp.x_BL.to_numpy(), grp.y_BL.to_numpy()
        hx, hy = grp.heading_x.to_numpy(), grp.heading_y.to_numpy()
        cx, cy = px.mean(), py.mean()
        ax.quiver(px - cx, py - cy, hx, hy, color=COL2[st], scale=22, width=0.012,
                  headwidth=3, headlength=3, headaxislength=2.7)
        ax.set_aspect("equal")
        ax.set_xlim(-16, 16)
        ax.set_ylim(-16, 16)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.5, 1.0, ttl, transform=ax.transAxes, ha="center", va="bottom", fontsize=7)
        if j == 0:
            ax.plot([-14, -9], [-15, -15], color="k", lw=1.2)
            ax.text(-11.5, -13.6, "5 BL", ha="center", fontsize=6.5)
            panel_letter(ax, "b", dx=0.0, dy=1.18)

    axc = fig.add_subplot(bottom[1])
    floorc = 1e-5
    kk2 = np.arange(1, 41)
    cols40 = [f"lag_{k}s" for k in range(1, 41)]
    c_df = book["Fig1c"]
    for st, mk in [("swarm", "o"), ("mill", "s"), ("polar10", "^"), ("polar14", "v"), ("lone", "D")]:
        sub = c_df[c_df["group"] == st]
        R = sub[cols40].to_numpy(float)
        med = np.median(R, axis=0)
        axc.fill_between(kk2, np.clip(R.min(0), floorc, None), np.clip(R.max(0), floorc, None),
                         color=COL2[st], alpha=0.18, lw=0)
        axc.plot(kk2, np.clip(med, floorc, None), marker=mk, ms=2.0, lw=0.9, color=COL2[st], label=LAB2[st])
    axc.axhspan(allthr.min(), allthr.max(), color="#BBBBBB", alpha=0.35, lw=0, zorder=0)
    axc.axhline(np.median(allthr), color="#777777", lw=0.7, ls=":", zorder=1)
    axc.set_yscale("log")
    axc.set_ylim(floorc, 0.6)
    axc.set_xlim(0, 41)
    axc.set_xlabel("Lag $k$ (s)")
    axc.set_ylabel("Recall of past input, $m_k$")
    h_, l_ = axc.get_legend_handles_labels()
    h_.append(Patch(color="#BBBBBB", alpha=0.5, lw=0))
    l_.append("detection thresholds")
    axc.legend(h_, l_, loc="lower center", fontsize=6.2, handlelength=1.4,
               bbox_to_anchor=(0.50, 1.02), ncols=3, columnspacing=0.7)
    panel_letter(axc, "c", dx=-0.26, dy=1.02)
    out_path = MAIN_FIG_OUT / "Fig1_concept.png"
    fig.savefig(out_path)
    plt.close(fig)
    print("Wrote", out_path.name)


def draw_fig2(book):
    setup_rc()
    A = load_json("expA_transect")
    J = load_json("expJ_polarized_branch")
    Q = load_json("expQ_noise")
    dA2 = classify_rows(A)
    dJ = classify_rows(J)
    AJ = pd.concat([dA2, dJ], ignore_index=True)
    Qd = classify_rows(Q)
    mr = AJ[AJ["dro"].isin([9.0, 10.0, 11.0])]

    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.08], width_ratios=[1.15, 1, 1],
                          hspace=0.62, wspace=0.42, left=0.075, right=0.975, top=0.955, bottom=0.095)
    gsa = gs[0, 0].subgridspec(1, 2, wspace=0.12)
    for j, (al, ttl) in enumerate([(False, "Disordered\nstart"), (True, "Aligned\nstart")]):
        ax = fig.add_subplot(gsa[0, j])
        sub = dA2[dA2.init_aligned == al]
        for col_name, ls in [("P_mean", "-"), ("M_mean", "--")]:
            med = sub.groupby("dro")[col_name].median()
            ax.plot(med.index, med.values, ls=ls, color="k", lw=1.0)
            ax.scatter(sub.dro, sub[col_name], s=4, color="#9A9A9A", lw=0, zorder=0)
        ax.set_ylim(-0.03, 1.08)
        ax.set_xlim(-0.8, 15.8)
        ax.set_xticks([0, 5, 10, 15])
        ax.text(0.5, 1.02, ttl, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5)
        if j == 0:
            ax.set_ylabel("Order parameter")
            panel_letter(ax, "a", dx=-0.42, dy=1.12)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel(r"$\Delta r_\mathrm{o}$ (BL)", fontsize=7)
    fig.legend(
        handles=[
            Line2D([0], [0], color="k", lw=1, ls="-", label="Polarization $P$"),
            Line2D([0], [0], color="k", lw=1, ls="--", label="Milling $M$"),
        ],
        loc="upper left", bbox_to_anchor=(0.07, 0.585), ncols=2, fontsize=6.5,
        handlelength=1.6, columnspacing=0.8,
    )

    gsb = gs[0, 1:3].subgridspec(1, 2, width_ratios=[3.6, 1.15], wspace=0.02)
    axb = fig.add_subplot(gsb[0, 0])
    axl = fig.add_subplot(gsb[0, 1])
    axl.axis("off")
    for st in ["swarm", "milling", "mixed", "polarised"]:
        for al, mk in [(False, "o"), (True, "^")]:
            sub = dA2[(dA2.state == st) & (dA2.init_aligned == al)]
            fr = sub.frag
            axb.scatter(sub.dro[~fr], sub.MC_mem_summary[~fr], s=14, marker=mk,
                        color=COL[st], lw=0.4, edgecolor="white", zorder=3)
            axb.scatter(sub.dro[fr], sub.MC_mem_summary[fr], s=14, marker=mk,
                        facecolor="white", edgecolor=COL[st], lw=0.8, zorder=3)
    # Plot separate median lines for disordered (solid) and aligned (dashed) starts
    med_dis = dA2[~dA2.init_aligned].groupby("dro").MC_mem_summary.median()
    med_aln = dA2[dA2.init_aligned].groupby("dro").MC_mem_summary.median()
    axb.plot(med_dis.index, med_dis.values, color="#333333", lw=0.95, ls="-", zorder=2)
    axb.plot(med_aln.index, med_aln.values, color="#333333", lw=0.95, ls="--", zorder=2)
    axb.set_xlabel(r"Width of orientation zone $\Delta r_\mathrm{o}$ (BL)")
    axb.set_ylabel("Memory capacity MC")
    axb.set_xlim(-0.6, 15.6)
    axb.set_ylim(-0.06, 1.55)
    hs = [
        Line2D([0], [0], marker="o", ls="", color=COL["swarm"], label="Swarm", ms=4.5),
        Line2D([0], [0], marker="o", ls="", color=COL["milling"], label="Mill", ms=4.5),
        Line2D([0], [0], marker="o", ls="", color=COL["mixed"], label="Mixed", ms=4.5),
        Line2D([0], [0], marker="o", ls="", color=COL["polarised"], label="Polarized", ms=4.5),
        Line2D([0], [0], marker="o", ls="", color="#777777", label="disordered start", ms=4.0),
        Line2D([0], [0], marker="^", ls="", color="#777777", label="aligned start", ms=4.0),
        Line2D([0], [0], marker="o", ls="", mfc="white", mec="#777777", lw=0.8, label="group split", ms=4.0),
        Line2D([0], [0], color="#333333", lw=0.95, ls="-", label="median (disordered)"),
        Line2D([0], [0], color="#333333", lw=0.95, ls="--", label="median (aligned)"),
    ]
    axl.legend(handles=hs, loc="center left", fontsize=6.2, handletextpad=0.35, bbox_to_anchor=(-0.05, 0.5))
    panel_letter(axb, "b", dx=-0.12, dy=1.0)

    axc = fig.add_subplot(gs[1, 0])
    offs = dict(milling=-0.24, mixed=0.0, polarised=0.24)
    for st in ["milling", "mixed", "polarised"]:
        for d_ in [9, 10, 11]:
            v = mr[(mr.dro == d_) & (mr.state == st)].MC_mem_summary.values
            if len(v) == 0:
                continue
            x = d_ + offs[st] + (np.linspace(-0.07, 0.07, len(v)) if len(v) > 1 else 0)
            axc.scatter(x, np.sort(v), s=9, color=COL[st], lw=0, zorder=3)
            axc.plot([d_ + offs[st] - 0.09, d_ + offs[st] + 0.09], [np.median(v)] * 2, color="k", lw=1.2, zorder=4)
    axc.set_xticks([9, 10, 11])
    axc.set_xlim(8.5, 11.5)
    axc.set_ylim(-0.05, 1.45)
    axc.set_xlabel(r"$\Delta r_\mathrm{o}$ (BL), identical rules")
    axc.set_ylabel("Memory capacity MC")
    axc.legend(handles=[Line2D([0], [0], marker="o", ls="", color=COL[s], label=LAB[s], ms=3.5)
                        for s in ["milling", "mixed", "polarised"]],
               loc="upper right", fontsize=6.5, handletextpad=0.2, bbox_to_anchor=(1.02, 1.04))
    panel_letter(axc, "c", dx=-0.33, dy=1.02)

    axd = fig.add_subplot(gs[1, 1])
    floor = 2e-5
    for st in ["swarm", "milling", "mixed", "polarised"]:
        sub = AJ[AJ.state == st]
        axd.scatter(sub.one_minus_P2, sub.m1.clip(lower=floor), s=9, color=COL[st], lw=0, zorder=3, alpha=0.9)
    axd.scatter(Qd.one_minus_P2, Qd.m1.clip(lower=floor), s=12, marker="D",
                facecolor="none", edgecolor="#333333", lw=0.6, zorder=4)
    axd.axhline(np.median([r["thr_summary"] for r in A]), color="#777777", lw=0.7, ls=":", zorder=1)
    axd.set_xscale("log")
    axd.set_yscale("log")
    axd.set_xlim(1.2e-3, 1.5)
    axd.set_ylim(1.5e-5, 0.6)
    axd.set_xlabel(r"Heading dispersion $1-\langle P^2\rangle$")
    axd.set_ylabel("Recall at 1 s, $m_1$")
    axd.legend(
        handles=[
            Line2D([0], [0], marker="D", ls="", mfc="none", mec="#333333", label="polarized, noise varied", ms=3.5),
            Line2D([0], [0], color="#777777", lw=0.7, ls=":", label="median threshold"),
        ],
        loc="upper left", fontsize=6.5, handletextpad=0.3, bbox_to_anchor=(-0.02, 1.04),
    )
    panel_letter(axd, "d", dx=-0.36, dy=1.02)

    axe = fig.add_subplot(gs[1, 2])
    e = book["Fig2e"].set_index("event_class")
    kk = np.arange(1, 21)
    cols20 = [f"lag_{k}s" for k in range(1, 21)]
    for cls, col_, lab_, mk in [
        ("within milling", COL["milling"], "within same milling segment", "o"),
        ("left milling", "#333333", "after M < 0.65 exit (356 exits)", "s"),
    ]:
        lo = e.loc[cls + " bootstrap_2.5pct", cols20].to_numpy(float)
        hi = e.loc[cls + " bootstrap_97.5pct", cols20].to_numpy(float)
        val = e.loc[cls, cols20].to_numpy(float)
        axe.fill_between(kk, lo, hi, color=col_, alpha=0.18, lw=0)
        axe.plot(kk, val, color=col_, lw=1.1, marker=mk, ms=2.4, label=lab_)
    axe.set_xlabel("Lag $k$ (s)")
    axe.set_ylabel("Recall of input encoded\nduring milling, $m_k$")
    axe.set_xlim(0.5, 20.5)
    axe.set_ylim(-0.005, 0.185)
    axe.legend(loc="upper right", fontsize=5.8, handlelength=1.2, bbox_to_anchor=(1.02, 1.03))
    panel_letter(axe, "e", dx=-0.33, dy=1.02)

    out_path = MAIN_FIG_OUT / "Fig2_states.png"
    fig.savefig(out_path)
    plt.close(fig)
    print("Wrote", out_path.name)


def draw_fig4(book):
    setup_rc()
    A = load_json("expA_transect")
    allthr = np.array([r["thr_summary"] for r in A])

    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(2, 6, hspace=0.64, wspace=1.2, left=0.075, right=0.985, top=0.965, bottom=0.10)
    jit = np.random.default_rng(5)

    # Panel a
    ax = fig.add_subplot(gs[0, :4])
    f4a = book["Fig4a"]
    cond_order = list(f4a["condition"].drop_duplicates())
    short_map = {
        "Lone individual": "Lone",
        "Non-social, free": "Group,\nfree",
        "Non-social, arena": "Arena\nR=25",
        "Non-social, arena (R=12 BL)": "Arena\nR=12",
        "Tethered, own point": r"Tether," + "\n" + r"$\sigma$=0.05",
        "Tethered, own point (sigma=0.30)": r"Tether," + "\n" + r"$\sigma$=0.30",
        "Tethered, common point": "Tether,\ncommon",
        "Social swarm": "Swarm",
        "Social mill": "Mill",
        "Swarm, arena": "Swarm,\narena",
        "Mill, arena": "Mill,\narena",
    }
    col_map = {
        "Lone individual": "lone", "Non-social, free": "lone", "Non-social, arena": "lone",
        "Non-social, arena (R=12 BL)": "lone",
        "Tethered, own point": "lone", "Tethered, own point (sigma=0.30)": "lone",
        "Tethered, common point": "lone",
        "Social swarm": "swarm", "Social mill": "mill", "Swarm, arena": "swarm", "Mill, arena": "mill",
    }
    for i, cond in enumerate(cond_order):
        v = f4a[f4a["condition"] == cond]["MC"].to_numpy(float)
        ck = col_map.get(cond, "lone")
        ax.scatter(i + jit.uniform(-0.12, 0.12, len(v)), v, s=10, color=COL2[ck],
                   edgecolor="white", lw=0.3, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color="k", lw=1.1, zorder=4)
    ax.set_xticks(range(len(cond_order)))
    ax.set_xticklabels([short_map.get(c, c) for c in cond_order], fontsize=5.6)
    n_nonsoc = sum(1 for c in cond_order if col_map.get(c, "lone") == "lone")
    ax.axvline(n_nonsoc - 0.5, color="#BBBBBB", lw=0.6, ls=":")
    ax.text((n_nonsoc - 1) / 2.0, 1.76, "no social interactions", ha="center", fontsize=6.8, color="#555555")
    ax.text(n_nonsoc + (len(cond_order) - n_nonsoc - 1) / 2.0, 1.76, "social interactions", ha="center", fontsize=6.8, color="#555555")
    ax.set_ylabel("Memory capacity MC")
    ax.set_ylim(-0.05, 1.88)
    ax.set_xlim(-0.6, len(cond_order) - 0.4)
    panel_letter(ax, "a", dx=-0.09)

    # Panel b
    ax = fig.add_subplot(gs[0, 4:])
    kk = np.arange(1, 41)
    cols40 = [f"lag_{k}s" for k in range(1, 41)]
    fl = 1e-4
    f4b = book["Fig4b"]
    b_styles = {
        "Social swarm": ("swarm", "-"),
        "Non-social, arena": ("lone", "--"),
        "Tethered, own point": ("lone", ":"),
    }
    for _, row in f4b.iterrows():
        ck, ls_ = b_styles.get(row["condition"], ("lone", "-"))
        ax.plot(kk, np.clip(row[cols40].to_numpy(float), fl, None),
                color=COL2[ck], lw=1.0, ls=ls_, label=row["condition"])
    ax.axhspan(allthr.min(), allthr.max(), color="#BBBBBB", alpha=0.35, lw=0, zorder=0)
    ax.set_yscale("log")
    ax.set_ylim(fl, 0.4)
    ax.set_xlim(0, 41)
    ax.set_xlabel("Lag $k$ (s)")
    ax.set_ylabel("Recall $m_k$")
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.8)
    panel_letter(ax, "b", dx=-0.28)

    # Panel c
    ax = fig.add_subplot(gs[1, :2])
    f4c = book["Fig4c"]
    cats = [("swarm", "Swarm"), ("mill", "Mill"), ("polar10", "Pol. 10 BL"), ("tether_home", "Tethered")]
    for i, (nm, lab) in enumerate(cats):
        g = f4c[f4c["condition"] == nm]
        mem = g["member_MC"].to_numpy(float)
        dedup = g.drop_duplicates("run_seed")
        pool_vals = dedup["pooled_members_MC"].to_numpy(float)
        grp_vals = dedup["group_MC"].to_numpy(float)
        ck = {"swarm": "swarm", "mill": "mill", "polar10": "polar10", "tether_home": "lone"}[nm]
        ax.scatter(i - 0.24 + jit.uniform(-0.05, 0.05, len(mem)), np.clip(mem, 1e-3, None),
                   s=5, color=COL2[ck], alpha=0.6, lw=0, zorder=3)
        ax.plot([i - 0.34, i - 0.14], [max(np.median(mem), 1e-3)] * 2, color="k", lw=1.0, zorder=4)
        ax.scatter(i + jit.uniform(-0.03, 0.03, len(pool_vals)), np.clip(pool_vals, 1e-3, None),
                   s=15, marker="s", facecolor="white", edgecolor=COL2[ck], lw=0.8, zorder=4)
        ax.scatter(i + 0.24 + jit.uniform(-0.03, 0.03, len(grp_vals)), np.clip(grp_vals, 1e-3, None),
                   s=15, marker="D", color=COL2[ck], edgecolor="k", lw=0.4, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(8e-4, 3.0)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c[1] for c in cats], fontsize=6.2)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Memory capacity MC")
    ax.scatter([], [], s=5, color="#777777", label="1 member (8 obs)")
    ax.scatter([], [], s=15, marker="s", facecolor="white", edgecolor="#777777", lw=0.8, label="100-member mean (8 obs)")
    ax.scatter([], [], s=15, marker="D", color="#777777", edgecolor="k", lw=0.4, label="whole group (27 obs)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), fontsize=5.6, handletextpad=0.25, labelspacing=0.2)
    panel_letter(ax, "c", dx=-0.30)

    # Panel d: match each run's occupied state against its rule's target state
    ax = fig.add_subplot(gs[1, 2:4])
    f4d = book["Fig4d"]
    rule_specs = [
        ("swarm", "swarm", "swarm", "swarm rules", "o"),
        ("mill", "mill", "milling", "mill rules", "s"),
        ("polarized 14 BL", "polar14", "polarised", "polarized rules (14 BL)", "v"),
    ]
    for rname, ck, target_st, lab, mk in rule_specs:
        df_ = f4d[f4d["rules"] == rname]
        med = df_.groupby("N")["MC"].median()
        ax.plot(med.index, med.values, color=COL2[ck], lw=1.0, label=lab, marker=mk, ms=3)
        st_ok = df_["state"].eq(target_st)
        ax.scatter(df_.loc[st_ok, "N"] * jit.uniform(0.94, 1.06, int(st_ok.sum())),
                   df_.loc[st_ok, "MC"], s=7, color=COL2[ck], alpha=0.5, lw=0)
        ax.scatter(df_.loc[~st_ok, "N"] * jit.uniform(0.94, 1.06, int((~st_ok).sum())),
                   df_.loc[~st_ok, "MC"], s=11, facecolor="white", edgecolor=COL2[ck], lw=0.8, zorder=4)
    ax.scatter([], [], s=11, facecolor="white", edgecolor="#777777", lw=0.8, label="run in another state")
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100, 200, 400])
    ax.set_xticklabels(["10", "20", "50", "100", "200", "400"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Group size $N$")
    ax.set_ylabel("Memory capacity MC")
    ax.set_ylim(-0.05, 1.95)
    ax.legend(loc="upper left", fontsize=6, handlelength=1.4)
    panel_letter(ax, "d", dx=-0.30)

    # Panel e
    ax = fig.add_subplot(gs[1, 4:])
    f4e = book["Fig4e"]
    modes = [
        ("pre0.05", r"before cap, $\beta=0.05$", "o", "#444444"),
        ("pre0.2", r"before cap, $\beta=0.2$", "s", "#999999"),
        ("post0.05", r"after cap, $\beta=0.05$", "D", "#CC79A7"),
    ]
    conds = [("lone", "Lone"), ("nonint", "Non-\nsocial"), ("swarm", "Swarm"), ("mill", "Mill"), ("polar", "Pol.\n15 BL")]
    for j, (md, lab, mk, c_) in enumerate(modes):
        for i, (cd_, _) in enumerate(conds):
            v = f4e[(f4e["mode"] == md) & (f4e["cond"] == cd_)]["MC"].to_numpy(float)
            ax.scatter(i + (j - 1) * 0.24 + jit.uniform(-0.04, 0.04, len(v)), v,
                       s=8, marker=mk, color=c_, lw=0, alpha=0.85, label=lab if i == 0 else None)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c[1] for c in conds], fontsize=6.5)
    ax.set_ylabel("MC of a heading cue")
    ax.set_ylim(-0.03, 0.85)
    ax.legend(loc="upper right", fontsize=6, handletextpad=0.2, handlelength=1.0)
    panel_letter(ax, "e", dx=-0.33)

    out_path = MAIN_FIG_OUT / "Fig4_individual_vs_collective.png"
    fig.savefig(out_path)
    plt.close(fig)
    print("Wrote", out_path.name)


def draw_figs2(book):
    setup_rc()
    stcol = {"swarm": COL2["swarm"], "mill": COL2["mill"], "polar10": COL2["polar10"],
             "polar14": COL2["polar14"], "mixed": COL["mixed"]}
    stlab = {"swarm": "Swarm", "mill": "Mill", "polar10": "Polarized, 10 BL",
             "polar14": "Polarized, 14 BL", "mixed": "Mixed"}

    cal_df = book["FigS2a_b"]
    abl = book["FigS2c"]
    trf = book["FigS2d"]
    quad = book["FigS2e"]

    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(2, 6, hspace=0.55, wspace=1.3, left=0.08, right=0.985, top=0.96, bottom=0.10)
    jit = np.random.default_rng(2)

    ax = fig.add_subplot(gs[0, :3])
    for est, mk, lab in [
        ("MC_FW", "o", "family-wise threshold"),
        ("MC_R2", "s", r"out-of-sample $R^2$"),
        ("bias_corr", "^", "bias-corrected, no threshold"),
    ]:
        ax.scatter(cal_df.MC, cal_df[est], s=12, marker=mk, facecolor="white",
                   edgecolor=[stcol[s] for s in cal_df.state], lw=0.8)
        ax.scatter([], [], s=12, marker=mk, facecolor="white", edgecolor="#555555", lw=0.8, label=lab)
    ax.plot([-0.05, 1.5], [-0.05, 1.5], color="#999999", lw=0.6, ls="--")
    ax.set_xlabel("MC, per-lag threshold (main text)")
    ax.set_ylabel("MC, other estimator")
    ax.set_xlim(-0.05, 1.5)
    ax.set_ylim(-0.05, 1.5)
    ax.legend(loc="upper left", fontsize=6.5, handletextpad=0.2)
    panel_letter(ax, "a")

    ax = fig.add_subplot(gs[0, 3:])
    order = ["swarm", "mill", "polar10", "polar14"]
    for i, s in enumerate(order):
        sub = cal_df[cal_df.state == s]
        ax.scatter(i - 0.15 + jit.uniform(-0.04, 0.04, len(sub)), np.clip(sub.MC, 1e-3, None),
                   s=12, color=stcol[s], zorder=3)
        ax.scatter(i + 0.15 + jit.uniform(-0.04, 0.04, len(sub)), sub.null_MC_q99,
                   s=12, marker="_", color="k", lw=1.0, zorder=3)
    ax.scatter([], [], s=12, color="#777777", label="observed MC")
    ax.scatter([], [], s=12, marker="_", color="k", label="99th percentile, null MC")
    ax.set_yscale("log")
    ax.set_ylim(8e-4, 3.0)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Swarm", "Mill", "Pol. 10 BL", "Pol. 14 BL"], fontsize=6.5)
    ax.set_ylabel("Memory capacity MC")
    ax.legend(loc="upper right", fontsize=6.5, handletextpad=0.2)
    panel_letter(ax, "b")

    # Panel c: observable ablations
    ax = fig.add_subplot(gs[1, :2])
    abl_cols = ["summary27", "extended68", "no_speed_velocity", "breathing_pair_speed",
                "breathing_pair", "positions_only", "spread_only", "order5"]
    labs_abl = {
        "summary27": "27 observables",
        "extended68": "68 observables",
        "no_speed_velocity": "no speed, velocity",
        "breathing_pair_speed": "spread, radial hdg., speed",
        "breathing_pair": "spread, radial heading",
        "positions_only": "positions only",
        "spread_only": "spread only",
        "order5": "order parameters",
    }
    y = np.arange(len(abl_cols))[::-1]
    for s, mk in [("swarm", "o"), ("mill", "s"), ("polar10", "^")]:
        sub = abl[abl.state == s]
        for yy, c in zip(y, abl_cols):
            ax.scatter(sub[c], yy + jit.uniform(-0.12, 0.12, len(sub)), s=7, marker=mk,
                       color=stcol[s], lw=0, alpha=0.8)
        ax.scatter([], [], s=7, marker=mk, color=stcol[s], label=stlab[s])
    ax.set_yticks(y)
    ax.set_yticklabels([labs_abl[c] for c in abl_cols], fontsize=6.5)
    ax.set_xlabel("Memory capacity MC")
    ax.set_xlim(-0.05, 1.6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncols=3,
              fontsize=6, handletextpad=0.1, columnspacing=0.6)
    panel_letter(ax, "c", dx=-0.95)

    ax = fig.add_subplot(gs[1, 2:4])
    for i, s in enumerate(order):
        w_ = cal_df[cal_df.state == s].MC.values
        t_ = trf[trf.state == s].MC.values
        ax.scatter(i - 0.15 + jit.uniform(-0.04, 0.04, len(w_)), w_, s=10, color=stcol[s], zorder=3)
        ax.scatter(i + 0.15 + jit.uniform(-0.06, 0.06, len(t_)), t_, s=10,
                   facecolor="white", edgecolor=stcol[s], lw=0.7, zorder=3)
    ax.scatter([], [], s=10, color="#777777", label="decoder fitted on the same run")
    ax.scatter([], [], s=10, facecolor="white", edgecolor="#777777", label="fitted on another run")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Swarm", "Mill", "Pol. 10", "Pol. 14"], fontsize=6.5)
    ax.set_ylabel("Memory capacity MC")
    ax.set_ylim(-0.05, 2.1)
    ax.legend(loc="upper right", fontsize=6, handletextpad=0.2)
    panel_letter(ax, "d", dx=-0.32)

    ax = fig.add_subplot(gs[1, 4:])
    for i, s in enumerate(["swarm", "mill", "mixed", "polar10", "polar14"]):
        v = quad[quad.state == s].C2.values
        ax.scatter(i + jit.uniform(-0.08, 0.08, len(v)), v, s=10, color=stcol[s])
        ax.plot([i - 0.2, i + 0.2], [np.median(v)] * 2, color="k", lw=1.0)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["Swarm", "Mill", "Mixed", "Pol.\n10", "Pol.\n14"], fontsize=6.5)
    ax.set_ylabel("Second-order capacity")
    ax.set_ylim(-0.005, 0.14)
    panel_letter(ax, "e", dx=-0.32)

    out_path = SI_FIG_OUT / "FigS2_readout_controls.png"
    fig.savefig(out_path)
    plt.close(fig)
    print("Wrote", out_path.name)




def draw_fig3(book):
    setup_rc()
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2), layout="constrained")

    # Panel a: Standardized response of mean distance to centroid + damped cosine fits
    ax = axs[0, 0]
    f3a = book["Fig3a"]
    fits = book["Fig3a_fits"].set_index("condition")
    for cond, ck, lab in [("swarm40", "swarm", "Swarm"), ("mill40", "mill", "Mill"), ("polar14", "polar14", "Polarized (14 BL)")]:
        sub = f3a[f3a["condition"] == cond].sort_values("time_s")
        if sub.empty: continue
        t_v = sub["time_s"].to_numpy(float)
        y = sub["mean_dist_response"].to_numpy(float)
        ax.fill_between(t_v, sub["band_lo"].to_numpy(float), sub["band_hi"].to_numpy(float),
                        color=COL2[ck], alpha=0.16, lw=0)
        ax.plot(t_v, y, color=COL2[ck], lw=1.1, label=lab)
        if cond in fits.index and cond != "polar14":
            fr = fits.loc[cond]
            tt = np.linspace(1, 60, 300)
            fit_y = fr["A"] * np.exp(-tt / fr["tau_d_s"]) * np.cos(2 * np.pi * tt / fr["T_s"] + fr["phi"])
            ax.plot(tt, fit_y, color=COL2[ck], lw=0.8, ls="--", alpha=0.85)
    ax.axhline(0, color="#999999", lw=0.6, ls=":")
    ax.set_xlim(0, 60)
    ax.set_xlabel("Time after pulse $t$ (s)")
    ax.set_ylabel("Standardized spread response")
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.4)
    panel_letter(ax, "a", dx=-0.18, dy=1.02)

    # Panel b: Decoder recall vs decoder-free pulse predictions
    ax = axs[0, 1]
    f3b = book["Fig3b"]
    kk = np.arange(1, 41)
    c40 = [f"lag_{k}s" for k in range(1, 41)]
    for cond, ck, lab in [("swarm40", "swarm", "Swarm"), ("mill40", "mill", "Mill"), ("polar14", "polar14", "Polarized (14 BL)")]:
        s_dec = f3b[(f3b["condition"] == cond) & (f3b["kind"].str.contains("decoder", case=False))]
        s_pul = f3b[(f3b["condition"] == cond) & (f3b["kind"].str.contains("pulse", case=False))]
        if not s_dec.empty:
            ax.plot(kk, s_dec.iloc[0][c40].to_numpy(float), color=COL2[ck], lw=1.0, label=f"{lab} (decoder)")
        if not s_pul.empty:
            ax.plot(kk, s_pul.iloc[0][c40].to_numpy(float), color=COL2[ck], ls="none", marker="^", ms=2.6, mfc="white", mew=0.7)
    ax.plot([], [], color="#444444", lw=1.0, label="decoder")
    ax.plot([], [], color="#444444", ls="none", marker="^", ms=2.8, mfc="white", mew=0.7, label="from pulses")
    ax.set_xlim(0, 40)
    ax.set_xlabel("Lag $k$ (s)")
    ax.set_ylabel("Recall $m_k$")
    h_, l_ = ax.get_legend_handles_labels()
    # compact clean legend: 3 states + 2 line/marker types
    hs_b = [Line2D([0], [0], color=COL2["swarm"], lw=1.1, label="Swarm"),
            Line2D([0], [0], color=COL2["mill"], lw=1.1, label="Mill"),
            Line2D([0], [0], color=COL2["polar14"], lw=1.1, label="Pol. 14 BL"),
            Line2D([0], [0], color="#333333", lw=1.0, label="decoder"),
            Line2D([0], [0], color="#333333", ls="none", marker="^", ms=3.0, mfc="white", mew=0.8, label="from pulses")]
    ax.legend(handles=hs_b, loc="upper right", fontsize=6.2, ncols=2, columnspacing=0.7, handlelength=1.4)
    panel_letter(ax, "b", dx=-0.18, dy=1.02)

    # Panel c: Debiased multivariate response norms over t = 0..20 s (eliminating chaotic branch-noise crossover!)
    ax = axs[1, 0]
    f3c = book["Fig3c"]
    t20 = np.arange(0, 21)
    c20 = [f"t_{k}s" for k in range(21)]
    styles = [
        ("closed loop (debiased)", "-", 1.2, 1.0, "closed loop"),
        ("open loop (debiased)", "--", 1.0, 0.9, "open loop"),
        ("second-order part (debiased)", ":", 1.1, 0.9, "2nd-order (debiased)"),
    ]
    for cond, ck, clab in [("swarm40", "swarm", "Swarm"), ("mill40", "mill", "Mill")]:
        for rkey, ls, lw, alp, rshort in styles:
            sub = f3c[(f3c["condition"] == cond) & (f3c["response"] == rkey)]
            if sub.empty: continue
            ax.plot(t20, sub.iloc[0][c20].to_numpy(float), color=COL2[ck], ls=ls, lw=lw, alpha=alp)
    hs_c = [Line2D([0], [0], color=COL2["swarm"], lw=1.2, label="Swarm"),
            Line2D([0], [0], color=COL2["mill"], lw=1.2, label="Mill"),
            Line2D([0], [0], color="#333333", ls="-", lw=1.2, label="closed loop"),
            Line2D([0], [0], color="#333333", ls="--", lw=1.0, label="open loop"),
            Line2D([0], [0], color="#333333", ls=":", lw=1.1, label="2nd-order (debiased)")]
    ax.legend(handles=hs_c, loc="upper right", fontsize=6.0, ncols=2, columnspacing=0.6, handlelength=1.4)
    ax.set_xlim(0, 20)
    ax.set_ylim(-0.03, 1.28)
    ax.set_xlabel("Time after pulse $t$ (s)")
    ax.set_ylabel("Debiased response norm")
    panel_letter(ax, "c", dx=-0.18, dy=1.02)

    # Panel d: Dependence on turning limit
    ax = axs[1, 1]
    d = book["Fig3d"]
    x = d["turn_deg_per_s"].to_numpy(float)
    ax.errorbar(x, d["T_s"], yerr=[d["T_s"] - d["T_lo"], d["T_hi"] - d["T_s"]],
                color=COL2["mill"], fmt="o-", ms=3.5, lw=1.0, capsize=2, label="Oscillation period $T$")
    ax.errorbar(x, d["tau_d_s"], yerr=[d["tau_d_s"] - d["tau_d_lo"], d["tau_d_hi"] - d["tau_d_s"]],
                color=COL2["swarm"], fmt="s-", ms=3.2, lw=1.0, capsize=2, label=r"Decay time $\tau_d$")
    ax.plot(x, d["decoded_tau_mem_s"], "^-", color=COL2["polar10"], ms=3.5, lw=1.0, label="Decoded memory time")
    ax.plot(x, d["full_turn_period_s"], "--", color="#666666", lw=0.9, label=r"Full turn ($360^\circ/\omega_{\max}$)")
    ax.set_xlabel(r"Turning limit ($^\circ\,\mathrm{s}^{-1}$)")
    ax.set_ylabel("Timescale (s)")
    ax.legend(loc="upper right", fontsize=6.0, handlelength=1.4)
    panel_letter(ax, "d", dx=-0.18, dy=1.02)

    out_path = MAIN_FIG_OUT / "Fig3_mechanism.png"
    fig.savefig(out_path)
    plt.close(fig)
    print("Wrote", out_path.name)


def main():
    global DATA_DIR, XLSX_PATH, MAIN_FIG_OUT, SI_FIG_OUT
    ap = argparse.ArgumentParser(description="Render publication figures from archived Source Data.")
    ap.add_argument("--data", required=True, help="Directory holding archived JSON experiment summaries")
    ap.add_argument("--xlsx", required=True, help="Path to Source_Data.xlsx")
    ap.add_argument("--out-main", required=True, help="Output directory for main figures")
    ap.add_argument("--out-si", required=True, help="Output directory for supplementary figures")
    args = ap.parse_args()
    DATA_DIR = pathlib.Path(args.data)
    XLSX_PATH = pathlib.Path(args.xlsx)
    MAIN_FIG_OUT = pathlib.Path(args.out_main)
    SI_FIG_OUT = pathlib.Path(args.out_si)
    MAIN_FIG_OUT.mkdir(parents=True, exist_ok=True)
    SI_FIG_OUT.mkdir(parents=True, exist_ok=True)
    book = pd.read_excel(XLSX_PATH, sheet_name=None)
    draw_fig1(book)
    draw_fig2(book)
    draw_fig3(book)
    draw_fig4(book)
    draw_figs2(book)
    print("Publication figures rendered.")


if __name__ == "__main__":
    main()
