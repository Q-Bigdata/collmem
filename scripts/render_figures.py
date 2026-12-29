"""Redraw the paper's panels from the archived plotting inputs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parents[1] / "data"
COLORS = {
    "swarm": "#D55E00", "mill": "#0072B2", "milling": "#0072B2",
    "polar": "#008B6A", "polarised": "#008B6A", "polar10": "#008B6A",
    "polar14": "#61449D", "polarized 14 BL": "#61449D",
    "mixed": "#A95D9B", "lone": "#626C75", "tether_home": "#626C75",
}
LABELS = {
    "swarm": "Swarm", "mill": "Mill", "milling": "Mill", "polar": "Polarized",
    "polarised": "Polarized", "polar10": "Polarized, 10 BL",
    "polar14": "Polarized, 14 BL", "tether_home": "Tethered",
    "mixed": "Mixed", "lone": "Lone individual", "nonint": "Non-interacting",
    "swarm40": "Swarm", "mill40": "Mill",
}
MARKERS = {"swarm": "o", "milling": "s", "polarised": "^", "mixed": "x"}
CUE_MODES = {"pre0.05": "Pre-cap 0.05", "pre0.2": "Pre-cap 0.2", "post0.05": "Post-cap 0.05"}
CUE_GROUPS = ("lone", "nonint", "swarm", "mill", "polar")


def label(name):
    return LABELS.get(name, name.replace("_", " "))


def color(name):
    name = {"swarm40": "swarm", "mill40": "mill"}.get(name, name)
    return COLORS.get(name, "#626C75")


def axes_title(ax, panel, title, xlabel="", ylabel=""):
    ax.set_title(f"{panel}  {title}" if panel else title, loc="left", fontweight="bold")
    ax.set(xlabel=xlabel, ylabel=ylabel)


def columns(prefix, end, start=1):
    return [f"{prefix}_{i}s" for i in range(start, end + 1)]


def archived(data, name):
    with (data / f"{name}.json").open(encoding="utf-8") as file:
        return json.load(file)


def threshold_band(ax, data):
    thresholds = [r["thr_summary"] for r in archived(data, "expA_transect")]
    ax.axhspan(min(thresholds), max(thresholds), alpha=0.17, color="0.45", label="Detection thresholds")
    ax.axhline(np.median(thresholds), lw=0.8, ls=":", color="0.45")


def figure_one(book, data):
    fig = plt.figure(figsize=(10, 7.4), layout="constrained")
    grid = fig.add_gridspec(3, 4, height_ratios=(0.62, 1, 1.65))
    ax = fig.add_subplot(grid[0, :])
    ax.set_axis_off()
    axes_title(ax, "a", "Linear readout of the group configuration")
    for x, text in zip(
        (0.15, 0.5, 0.85),
        ("Speed input\n$u(t)$", "Configuration\n27 observables", "Lagged readout\n$\\hat{u}(t-k)$"),
    ):
        ax.text(x, 0.5, text, transform=ax.transAxes, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.45", facecolor="#EDF3F7", edgecolor="#C5D2DC"))
    for x in (0.31, 0.66):
        ax.annotate("", (x + 0.1, 0.5), (x - 0.06, 0.5), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", color="#626C75"))
    for i, state in enumerate(("swarm", "mill", "polar10", "polar14")):
        ax = fig.add_subplot(grid[1, i])
        group = book["Fig1b"].query("group == @state")
        if group.empty and state == "polar14":
            group = book["Fig1b"].query("group == 'polar'")
        ax.quiver(group.x_BL, group.y_BL, group.heading_x, group.heading_y, color=color(state),
                  width=0.009, angles="xy", scale_units="xy", scale=0.45)
        ax.set(aspect="equal", xlim=(-20, 20), ylim=(-20, 20), xticks=[], yticks=[])
        ax.plot([-17, -12], [-16.5, -16.5], color="#252A30")
        axes_title(ax, "b" if i == 0 else "", label(state))
    ax = fig.add_subplot(grid[2, :])
    threshold_band(ax, data)
    lag = np.arange(1, 41)
    for group, frame in book["Fig1c"].groupby("group", sort=False):
        values = np.maximum(frame[columns("lag", 40)].to_numpy(), 1e-5)
        ax.fill_between(lag, values.min(0), values.max(0), color=color(group), alpha=0.15)
        ax.plot(lag, np.median(values, axis=0), color=color(group), label=label(group))
    ax.set(yscale="log", ylim=(1e-5, 0.45))
    axes_title(ax, "c", "Recall of past input", "Lag (s)", "Squared correlation")
    ax.legend(ncol=3, loc="upper right")
    return fig


def figure_two(book, data):
    fig = plt.figure(figsize=(10.6, 8), layout="constrained")
    grid = fig.add_gridspec(3, 6)
    a = book["Fig2a_b"]
    for i, aligned in enumerate((False, True)):
        ax = fig.add_subplot(grid[0, i * 3 : (i + 1) * 3])
        part = a[a.init_aligned.eq(aligned)]
        medians = part.groupby("dro")[["P_mean", "M_mean"]].median()
        for field, name, shade in (("P_mean", "Polarization", color("polar")), ("M_mean", "Milling", color("mill"))):
            ax.scatter(part.dro, part[field], s=11, alpha=0.23, color=shade)
            ax.plot(medians.index, medians[field], color=shade, label=name)
        axes_title(ax, "a" if i == 0 else "", "Aligned start" if aligned else "Disordered start",
                   "Orientation-zone width (BL)", "Order parameter")
        ax.legend(loc="center right")
    ax = fig.add_subplot(grid[1, :3])
    for (state, aligned), part in a.groupby(["state", "init_aligned"], sort=False):
        fragmented = part.min_share_in_largest_cluster.lt(0.9)
        ax.scatter(part.loc[~fragmented, "dro"], part.loc[~fragmented, "MC_largest_cluster"],
                   s=19, marker="^" if aligned else "o", c=color(state), alpha=0.8)
        ax.scatter(part.loc[fragmented, "dro"], part.loc[fragmented, "MC_largest_cluster"],
                   s=19, marker="^" if aligned else "o", facecolors="none", edgecolors=color(state))
    median = a.groupby("dro").MC_largest_cluster.median()
    ax.plot(median.index, median, lw=0.85, color="0.2")
    axes_title(ax, "b", "Memory along the orientation transect", "Orientation-zone width (BL)", "Memory capacity")
    ax = fig.add_subplot(grid[1, 3:])
    c = book["Fig2c"]
    for state, part in c.groupby("state", sort=False):
        offset = {"milling": -0.15, "mixed": 0, "polarised": 0.15}.get(state, 0)
        ax.scatter(part.dro + offset, part.MC, color=color(state), s=16, label=label(state), alpha=0.75)
        for dro, values in part.groupby("dro").MC:
            ax.hlines(values.median(), dro + offset - 0.06, dro + offset + 0.06, color=color(state), lw=2)
    ax.set_xticks([9, 10, 11])
    ax.legend(loc="lower left")
    axes_title(ax, "c", "Matched interaction rules", "Orientation-zone width (BL)", "Memory capacity")
    ax = fig.add_subplot(grid[2, :3])
    d = book["Fig2d"]
    for state, part in d[d.series.eq("A,J")].groupby("state", sort=False):
        ax.scatter(part.one_minus_P2, part.m1.clip(lower=2e-5), color=color(state), s=14, alpha=0.65)
    # The workbook leaves Q's m1 cells blank. Use the same archived run tags and raw lag-1 scores.
    noise = {r["tag"]: r for r in archived(data, "expQ_noise")}
    q = d[d.series.eq("Q (noise varied)")]
    q_m1 = np.array([noise[tag]["r2_summary"][1] for tag in q.tag])
    ax.scatter(q.one_minus_P2, np.maximum(q_m1, 2e-5), marker="D", facecolor="none", edgecolor="0.25",
               s=19, label="Noise varied")
    ax.axhline(a.tag.map({r["tag"]: r["thr_summary"] for r in archived(data, "expA_transect")}).median(),
               ls=":", color="0.4", label="Median threshold")
    ax.set(xscale="log", yscale="log")
    ax.legend(loc="lower right")
    axes_title(ax, "d", "Recall and heading dispersion", "Heading dispersion", "Recall at 1 s")
    ax = fig.add_subplot(grid[2, 3:])
    e = book["Fig2e"].set_index("event_class")
    lag = np.arange(1, 21)
    cols = columns("lag", 20)
    for group, tone in (("within milling", color("mill")), ("left milling", color("swarm"))):
        ax.plot(lag, e.loc[group, cols].to_numpy(float), color=tone, label=group.capitalize())
        ax.fill_between(lag, e.loc[group + " bootstrap_2.5pct", cols].to_numpy(float),
                        e.loc[group + " bootstrap_97.5pct", cols].to_numpy(float), color=tone, alpha=0.17)
    ax.legend()
    axes_title(ax, "e", "Recall after leaving a milling segment", "Lag (s)", "Squared correlation")
    return fig


def figure_three(book, data):
    fig, axs = plt.subplots(2, 2, figsize=(10.3, 7), layout="constrained")
    conditions = ("swarm40", "mill40", "polar10", "polar14", "tether_home")
    fits = book["Fig3a_fits"].set_index("condition")
    ax = axs[0, 0]
    for condition in conditions:
        frame = book["Fig3a"].query("condition == @condition")
        ax.plot(frame.time_s, frame.mean_dist_response, color=color(condition), label=label(condition))
        ax.fill_between(frame.time_s, frame.band_lo, frame.band_hi, color=color(condition), alpha=0.11)
        fit = fits.loc[condition]
        t = frame.time_s
        if condition in ("swarm40", "mill40", "tether_home"):
            ax.plot(t, fit.A * np.exp(-t / fit.tau_d_s) * np.cos(2 * np.pi * t / fit.T_s + fit.phi),
                    color=color(condition), ls=":", lw=0.95)
    ax.set_xlim(0, 40)
    ax.legend(ncol=2)
    axes_title(ax, "a", "Response to a one-second speed pulse", "Time (s)", "Standardized spread response")
    ax = axs[0, 1]
    for condition in conditions:
        block = book["Fig3b"].query("condition == @condition").set_index("kind")
        lag = np.arange(1, 41)
        ax.plot(lag, np.maximum(block.loc["decoder median", columns("lag", 40)].to_numpy(float), 1e-4),
                color=color(condition), label=label(condition))
        ax.scatter(lag, np.maximum(block.loc["from pulses", columns("lag", 40)].to_numpy(float), 1e-4),
                   s=9, color=color(condition), alpha=0.55)
    ax.set_yscale("log")
    axes_title(ax, "b", "Decoder curves and pulse predictions", "Lag (s)", "Squared correlation")
    ax = axs[1, 0]
    styles = {"closed loop": "-", "open loop": "--", "second-order part": ":"}
    for _, row in book["Fig3c"].iterrows():
        ax.plot(np.arange(41), row[columns("t", 40, 0)].to_numpy(float), color=color(row.condition),
                ls=styles[row.response], label=f"{label(row.condition)}, {row.response}")
    ax.legend(ncol=2, fontsize=7)
    axes_title(ax, "c", "Size of the multivariate response", "Time (s)", "Response norm")
    ax = axs[1, 1]
    d = book["Fig3d"]
    x = d.turn_deg_per_s
    for field, lo, hi, name, shade in (
        ("T_s", "T_lo", "T_hi", "Oscillation period", color("mill")),
        ("tau_d_s", "tau_d_lo", "tau_d_hi", "Decay time", color("swarm")),
    ):
        ax.errorbar(x, d[field], yerr=[d[field] - d[lo], d[hi] - d[field]], color=shade,
                    fmt="o-", ms=4, capsize=3, label=name)
    ax.plot(x, d.decoded_tau_mem_s, "s-", color=color("polar"), label="Decoded memory time")
    ax.plot(x, d.full_turn_period_s, "--", color="0.4", label="Full turn")
    ax.legend()
    axes_title(ax, "d", "Dependence on the turning limit", "Turning limit (°/s)", "Time (s)")
    return fig


def directional_points(ax, df, field):
    for i, (mode, mode_label) in enumerate(CUE_MODES.items()):
        selected = df[df["mode"].eq(mode)]
        offset = (i - 1) * 0.20
        medians = selected.groupby("cond")[field].median().reindex(CUE_GROUPS)
        tone = ("#0072B2", "#D55E00", "#008B6A")[i]
        for j, group in enumerate(CUE_GROUPS):
            values = selected.loc[selected.cond.eq(group), field].to_numpy()
            ax.scatter(j + offset + np.linspace(-0.04, 0.04, len(values)), values, s=13,
                       color=tone, alpha=0.55)
        ax.plot(np.arange(len(CUE_GROUPS)) + offset, medians, "_", ms=11, color=tone, label=mode_label)
    ax.set_xticks(range(len(CUE_GROUPS)), [label(x) for x in CUE_GROUPS], rotation=13, ha="right")
    ax.legend(fontsize=7)


def figure_four(book, data):
    fig, axs = plt.subplots(3, 2, figsize=(10.6, 9.5), layout="constrained")
    ax = axs[0, 0]
    for i, (name, frame) in enumerate(book["Fig4a"].groupby("condition", sort=False)):
        ax.scatter(frame.MC, i + np.linspace(-0.14, 0.14, len(frame)), color="0.32", s=15)
        ax.plot(frame.MC.median(), i, "s", color=color("mill"), ms=4)
    ax.set_yticks(range(book["Fig4a"].condition.nunique()), book["Fig4a"].condition.unique())
    ax.invert_yaxis()
    axes_title(ax, "a", "Interaction and confinement controls", "Memory capacity")
    ax = axs[0, 1]
    threshold_band(ax, data)
    for _, row in book["Fig4b"].iterrows():
        ax.plot(np.arange(1, 41), np.maximum(row[columns("lag", 40)].to_numpy(float), 1e-4),
                label=row.condition)
    ax.set_yscale("log")
    ax.legend()
    axes_title(ax, "b", "Recall by lag", "Lag (s)", "Squared correlation")
    ax = axs[1, 0]
    c = book["Fig4c"]
    for i, (cond, frame) in enumerate(c.groupby("condition", sort=False)):
        val = frame.member_MC.clip(lower=1e-3)
        ax.scatter(i + np.linspace(-0.20, 0.20, len(val)), val, color=color(cond), s=9, alpha=0.55)
        ax.hlines(val.median(), i - 0.21, i + 0.21, color=color(cond), lw=2)
        whole_group = frame.drop_duplicates("run_seed").group_MC.clip(lower=1e-3)
        ax.scatter(i + np.linspace(-0.15, 0.15, len(whole_group)), whole_group, s=33, marker="D", color=color(cond))
    ax.set(yscale="log")
    ax.set_xticks(range(c.condition.nunique()), [label(x) for x in c.condition.unique()], rotation=14, ha="right")
    axes_title(ax, "c", "Single-member and whole-group readouts", ylabel="Memory capacity")
    ax = axs[1, 1]
    for rule, frame in book["Fig4d"].groupby("rules", sort=False):
        matched = frame.state.eq({"swarm": "swarm", "mill": "milling", "polarized 14 BL": "polarised"}[rule])
        ax.scatter(frame.loc[matched, "N"], frame.loc[matched, "MC"], s=16, color=color(rule), alpha=0.6)
        ax.scatter(frame.loc[~matched, "N"], frame.loc[~matched, "MC"], s=19, facecolor="none",
                   edgecolor=color(rule), lw=0.85)
        medians = frame.groupby("N").MC.median()
        ax.plot(medians.index, medians, marker=".", color=color(rule), label=label(rule))
    ax.set_xscale("log")
    ax.legend()
    axes_title(ax, "d", "Group size and recall", "Group size", "Memory capacity")
    ax = axs[2, 0]
    directional_points(ax, book["Fig4e"], "MC")
    axes_title(ax, "e", "Directional cue before and after the cap", ylabel="Memory capacity")
    axs[2, 1].remove()
    return fig


def parameter_panel(ax, frame, x, xlabel, panel, title):
    for rule, part in frame.groupby("rule", sort=False):
        for state, rows in part.groupby("state", sort=False):
            ax.scatter(rows[x], rows.MC, color=color(rule), marker=MARKERS.get(state, "o"),
                       s=17, alpha=0.6)
        medians = part.groupby(x).MC.median()
        ax.plot(medians.index, medians, color=color(rule), lw=0.85, marker=".", label=label(rule))
    axes_title(ax, panel, title, xlabel, "Memory capacity")
    ax.legend(fontsize=7)


def supplementary_three(book, data):
    fig, axs = plt.subplots(3, 2, figsize=(10.4, 9.8), layout="constrained")
    a = book["Fig2a_b"]
    selectors = (
        ("swarm", a.dro.eq(0)), ("mill", a.dro.eq(2)),
        ("8 BL aligned", a.dro.eq(8) & a.init_aligned),
        ("polar14", a.dro.eq(14) & a.init_aligned),
    )
    baseline = pd.concat(
        [a.loc[mask, ["state", "MC_largest_cluster"]].rename(columns={"MC_largest_cluster": "MC"}).assign(rule=rule)
         for rule, mask in selectors],
        ignore_index=True,
    )
    e = book["FigS3a_b_E"].copy()
    e["rule"] = e.rule.replace({"pol": "8 BL aligned", "polar": "8 BL aligned", "8BL": "8 BL aligned"})
    g = pd.DataFrame(archived(data, "expG_polarized"))
    g = g.rename(columns={"MC_mem_summary": "MC"}).assign(rule="polar14", state="polarised")
    q = book["FigS3b_Q"].rename(columns={"MC_mem_summary": "MC"}).assign(rule="polar14")
    amp = pd.concat(
        [e[e.tag.str.startswith("E2_")], g[g.gamma.ne(0.2)], baseline.assign(gamma=0.2)],
        ignore_index=True,
    )
    parameter_panel(axs[0, 0], amp, "gamma", "Speed input amplitude", "a", "Amplitude")
    noise = pd.concat(
        [e[e.tag.str.startswith("E4_")], g[g.sigma.ne(0.05)], q, baseline.assign(sigma=0.05)],
        ignore_index=True,
    )
    parameter_panel(axs[0, 1], noise, "sigma", "Heading noise (rad)", "b", "Heading noise")
    m_states = {
        row["tag"]: next(
            (state for state in ("polarised", "milling", "swarm") if row[f"frac_{state}"] > 0.8),
            "mixed",
        )
        for row in archived(data, "expM_holdtime")
    }
    c = book["FigS3c"].assign(hold_s=lambda df: df.H / 10, state=lambda df: df.tag.map(m_states))
    parameter_panel(axs[1, 0], c, "hold_s", "Hold time (s)", "c", "Matched physical durations")
    for rule, frame in c.groupby("rule", sort=False):
        median = frame.groupby("hold_s").tau_s.median() / 10
        axs[1, 0].plot(median.index, median, ":", color=color(rule), lw=1.15)
    axs[1, 0].set_ylabel("Capacity and memory time / 10 s")
    duration = pd.concat(
        [book["FigS3d"].rename(columns={"st": "rule"}).assign(state=lambda df: df.rule),
         baseline[baseline.rule.ne("8 BL aligned")].assign(n=4000)], ignore_index=True,
    )
    duration["rule"] = duration.rule.replace({"polar": "polar14"})
    parameter_panel(axs[1, 1], duration, "n", "Recorded duration (s)", "d", "Recording duration")
    gains = book["FigS3e"].assign(
        rule=lambda df: df.tag.str.split("_").str[1].replace({"pol10": "polar10", "pol14": "polar14"})
    )
    again = a.dro.eq(10) & a.init_aligned
    polar10 = a.loc[again, ["state", "MC_largest_cluster"]].rename(columns={"MC_largest_cluster": "MC"})
    base_gains = pd.concat([baseline[baseline.rule.ne("8 BL aligned")], polar10.assign(rule="polar10")],
                           ignore_index=True).assign(cv=0.0)
    parameter_panel(axs[2, 0], pd.concat([gains, base_gains], ignore_index=True),
                    "cv", "Coefficient of variation", "e", "Individual speed gains")
    jitter = book["FigS3f"].assign(rule=lambda df: df.tag.str.split("_").str[1],
                                  delta=lambda df: df.jit * 1e12)
    anchors = a[a.tag.isin(["A_rd_dro0_r0", "A_rd_dro2_r0"])][["tag", "state", "MC_largest_cluster"]]
    anchors = anchors.rename(columns={"MC_largest_cluster": "MC"}).assign(
        rule=lambda df: df.state.replace({"milling": "mill"}), delta=0.0
    )
    parameter_panel(axs[2, 1], pd.concat([jitter, anchors], ignore_index=True),
                    "delta", "Starting perturbation (10⁻¹² BL)", "f", "Nearby initial positions")
    return fig


def supplementary_four(book, data):
    fig = plt.figure(figsize=(10.3, 8.5), layout="constrained")
    grid = fig.add_gridspec(5, 2)
    a = book["FigS4a"]
    inputs = a[a.condition.eq("swarm")]
    ax = fig.add_subplot(grid[0, 0])
    ax.step(inputs.time_s, inputs.input, color="0.3", lw=0.7, where="mid")
    axes_title(ax, "a", "Paired trajectories with shared input", ylabel="Input")
    ax.set_xlim(0, 200)
    for i, (cond, group) in enumerate(a.groupby("condition", sort=False), start=1):
        ax = fig.add_subplot(grid[i, 0])
        for field, style in (("replica_1_mean_dist", "-"), ("replica_2_mean_dist", "--")):
            ax.plot(group.time_s, group[field], color=color(cond), ls=style, lw=0.75)
        ax.set_xlim(0, 200)
        axes_title(ax, "", label(cond), "Time (s)" if i == 4 else "", "Spread (BL)")
    ax = fig.add_subplot(grid[:3, 1])
    for (cond, mode), group in book["FigS4b"].groupby(["condition", "input"], sort=False):
        ax.plot(group.frequency_Hz, group.power, color=color(cond), ls="-" if mode == "driven" else "--",
                label=f"{label(cond)}, {mode}")
    for cond in ("swarm40", "mill40"):
        period = book["Fig3a_fits"].set_index("condition").loc[cond, "T_s"]
        ax.axvline(1.0 / period, color=color(cond), ls=":", lw=0.9)
    ax.set_xlim(0, 0.26)
    ax.legend(fontsize=7)
    axes_title(ax, "b", "Spectra with and without driving", "Frequency (Hz)", "Variance-normalized power")
    ax = fig.add_subplot(grid[3:, 1])
    c = book["FigS4c"]
    for _, row in c[c.run.str.startswith(("I_tether_home", "A_rd_dro0"))].iterrows():
        swarm = row.run.startswith("A_")
        ax.plot(np.arange(1, 151), np.maximum(row[columns("lag", 150)].to_numpy(float), 1e-4),
                color=color("swarm") if swarm else "0.45", lw=0.9,
                label=("Swarm" if swarm else "Tethered") + " " + row.run.rsplit("_r", 1)[-1])
    ax.set_yscale("log")
    ax.legend(ncol=2, fontsize=7)
    axes_title(ax, "c", "Long-lag recall", "Lag (s)", "Squared correlation")
    return fig


def supplementary_five(book, data):
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6), layout="constrained")
    a = book["FigS5"]
    b = a[a.P_mean.lt(0.5)]
    rng = np.random.default_rng(621)
    for state, rows in b.groupby("state", sort=False):
        axs[0].scatter(rows.chi_M, rows.MC_mem_summary, color=color(state), s=18, alpha=0.7, label=label(state))
        axs[1].scatter(rows.n_sustained + rng.uniform(-0.1, 0.1, len(rows)), rows.MC_mem_summary,
                       color=color(state), s=18, alpha=0.7)
    axs[0].legend(fontsize=7)
    axes_title(axs[0], "a", "Milling fluctuations", "Milling variance × group size", "Memory capacity")
    axes_title(axs[1], "b", "State changes", "Sustained state changes", "Memory capacity")
    ax = axs[2]
    dots = ax.scatter(a.all_MC_mem_summary, a.MC_mem_summary, c=a.coh_min, cmap="viridis",
                      norm=Normalize(0, 1), s=20, alpha=0.8)
    ax.plot([0, 1.5], [0, 1.5], color="0.45", ls=":", lw=0.9)
    axes_title(ax, "c", "Effect of cluster selection", "Whole-group memory", "Largest-cluster memory")
    fig.colorbar(dots, ax=ax, label="Minimum cluster share", shrink=0.78)
    return fig


def supplementary_six(book, data):
    fig, axs = plt.subplots(1, 3, figsize=(12.2, 4.1), layout="constrained")
    a = book["FigS6a"]
    for series, frame in a.groupby("series", sort=False):
        marker = "D" if series == "Q" else "o"
        axs[0].scatter(frame.one_minus_P2, frame.MC_mem_summary.clip(lower=1e-3),
                       marker=marker, color=color("polar14") if series == "Q" else color("polar10"),
                       s=21, label="Noise varied" if series == "Q" else "Experiments A and J")
    axs[0].set(xscale="log", yscale="log")
    axs[0].legend(fontsize=7)
    axes_title(axs[0], "a", "Polarized groups", "Heading dispersion", "Memory capacity")
    rest = book["FigS6b_c"]
    directional_points(axs[1], rest, "cap")
    axes_title(axs[1], "b", "Turning cap", ylabel="Fraction of capped steps")
    directional_points(axs[2], rest, "m0")
    axes_title(axs[2], "c", "Present cue", ylabel="Squared correlation at lag zero")
    return fig


def supplementary_one(book, data):
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.6), layout="constrained", sharex=True, sharey=True)
    b = book["FigS1"]
    states = {"swarm": "S", "milling": "M", "polarised": "P", "mixed": "X"}
    norm = Normalize(0, b.MC.max())
    for i, aligned in enumerate((False, True)):
        group = b[b.al.eq(aligned)]
        ax = axs[i]
        pivot = group.pivot(index="dra", columns="dro", values="MC")
        mesh = ax.pcolormesh(pivot.columns, pivot.index, pivot.to_numpy(), shading="nearest",
                             cmap="viridis", norm=norm)
        for row in group.itertuples():
            mark = states[row.state] + ("*" if row.coh_min < 0.9 else "")
            ax.text(row.dro, row.dra, mark, ha="center", va="center",
                    color="#20262B" if norm(row.MC) > 0.65 else "white", fontsize=8)
        ax.set_xticks(pivot.columns)
        ax.set_yticks(pivot.index)
        axes_title(ax, "ab"[i], "Aligned start" if aligned else "Disordered start",
                   "Orientation-zone width (BL)", "Attraction-zone width (BL)" if i == 0 else "")
    fig.colorbar(mesh, ax=axs, shrink=0.82, pad=0.02, label="Largest-cluster memory capacity")
    fig.supxlabel("S, swarm   M, mill   P, polarized   X, mixed   * fragmented", fontsize=8)
    return fig


def supplementary_two(book, data):
    fig, axs = plt.subplots(3, 2, figsize=(10.3, 10.4), layout="constrained")
    a = book["FigS2a_b"]
    ax = axs[0, 0]
    lo, hi = min(-0.025, a.bias_corr.min()), max(a.MC.max(), a.MC_FW.max()) * 1.04
    ax.plot([lo, hi], [lo, hi], ls=":", color="0.55")
    for f, name, marker in (("MC_FW", "Family-wise", "s"), ("MC_R2", "Held-out R²", "^"),
                            ("bias_corr", "Bias-corrected", "o")):
        ax.scatter(a.MC, a[f], s=19, marker=marker, alpha=0.65, label=name)
    ax.legend()
    axes_title(ax, "a", "Estimators across the same runs", "Main memory capacity", "Alternative estimate")
    ax = axs[0, 1]
    for state, frame in a.groupby("state", sort=False):
        ax.scatter(frame.MC.clip(lower=1e-3), frame.null_MC_q99.clip(lower=1e-3),
                   s=24, color=color(state), label=label(state))
    ax.set(xscale="log", yscale="log")
    ax.legend()
    axes_title(ax, "b", "Capacity and null benchmark", "Main memory capacity", "99th null percentile")
    ax = axs[1, 0]
    cols = ["summary27", "no_speed_velocity", "positions_only", "breathing_pair",
            "breathing_pair_speed", "spread_only", "order5", "extended68"]
    names = ["Summary", "No speed or velocity", "Position only", "Breathing pair",
             "Breathing pair + speed", "Spread only", "Order", "Extended"]
    c = book["FigS2c"]
    for i, state in enumerate(("swarm", "mill")):
        group = c[c.state.eq(state)][cols]
        ax.barh(np.arange(len(cols)) + (i - 0.5) * 0.32, group.median(), height=0.31,
                color=color(state), label=label(state))
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.legend()
    axes_title(ax, "c", "Observable subsets", "Median memory capacity")
    ax = axs[1, 1]
    d = book["FigS2d"]
    state_order = ("swarm", "mill", "polar10", "polar14")
    for i, state in enumerate(state_order):
        same = a[a.state.eq(state)].MC.to_numpy()
        transfer = d[d.state.eq(state)].MC.to_numpy()
        ax.scatter(i - 0.13 + np.linspace(-0.06, 0.06, len(same)), same, s=13, c=color(state))
        ax.scatter(i + 0.13 + np.linspace(-0.08, 0.08, len(transfer)), transfer, s=13,
                   facecolor="none", edgecolor=color(state), alpha=0.6)
    ax.set_xticks(range(len(state_order)), [label(state) for state in state_order], rotation=12, ha="right")
    axes_title(ax, "d", "Within run (solid) and across runs (open)", ylabel="Memory capacity")
    ax = axs[2, 0]
    e = book["FigS2e"]
    for i, (state, frame) in enumerate(e.groupby("state", sort=False)):
        ax.scatter(i + np.linspace(-0.10, 0.10, len(frame)), frame.C2, color=color(state), s=18)
        ax.hlines(frame.C2.median(), i - 0.16, i + 0.16, lw=2, color=color(state))
    ax.set_xticks(range(e.state.nunique()), [label(x) for x in e.state.unique()], rotation=12, ha="right")
    axes_title(ax, "e", "Second-order capacity", ylabel="Capacity")
    axs[2, 1].remove()
    return fig

FIGURES = {
    "Fig1_concept": figure_one, "Fig2_states": figure_two,
    "Fig3_mechanism": figure_three, "Fig4_individual_vs_collective": figure_four,
    "FigS1_phase_diagram": supplementary_one, "FigS2_readout_controls": supplementary_two,
    "FigS3_robustness": supplementary_three, "FigS4_time_series": supplementary_four,
    "FigS5_switching": supplementary_five, "FigS6_polarized_cue": supplementary_six,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="directory of archived plotting inputs")
    parser.add_argument("--out", type=Path, default=Path("figures"), help="directory for redrawn PNG figures")
    parser.add_argument("--only", nargs="+", choices=FIGURES, default=list(FIGURES))
    args = parser.parse_args()
    book = pd.read_excel(args.data / "Source_Data.xlsx", sheet_name=None)
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9, "axes.spines.right": False, "axes.spines.top": False,
        "axes.labelcolor": "#20262B", "xtick.color": "#20262B", "ytick.color": "#20262B",
        "axes.prop_cycle": plt.cycler(color=["#0072B2", "#D55E00", "#008B6A", "#61449D"]),
        "legend.frameon": False, "lines.linewidth": 1.25,
    })
    for name in args.only:
        picture = FIGURES[name](book, args.data)
        path = args.out / f"{name}.png"
        picture.savefig(path, dpi=190)
        plt.close(picture)
        print(path.name)


if __name__ == "__main__":
    main()
