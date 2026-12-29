"""Check archived scores, panel values and the implemented cue convention."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from collmem import pulses, simx  # noqa: E402


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def runs_by_experiment(data):
    experiments = {}
    seen = set()
    for path in sorted(data.glob("exp*.json")):
        records = read_json(path)
        if not isinstance(records, list) or not records or "MC_mem_summary" not in records[0]:
            continue
        tags = {record["tag"] for record in records}
        if tags & seen or len(tags) != len(records):
            raise ValueError(f"Duplicate run tags in {path.name}")
        seen.update(tags)
        experiments[path.stem] = {record["tag"]: record for record in records}
    return experiments


def compare(values, recorded):
    values = np.asarray(values, float)
    recorded = np.asarray(recorded, float)
    np.testing.assert_allclose(values, recorded, rtol=5e-13, atol=5e-13)
    return float(np.max(np.abs(values - recorded)))


def check_archive(data):
    experiments = runs_by_experiment(data)
    recs = [record for rows in experiments.values() for record in rows.values()]
    if len(experiments) != 19 or len(recs) != 645:
        raise ValueError("Unexpected experiment or run count")
    scores = []
    for row in recs:
        p = np.asarray(row["r2_summary"], float)[1:]
        scores.append(p[p > row["thr_summary"]].sum())
    score_error = compare(scores, [row["MC_mem_summary"] for row in recs])

    old_count = 0
    old_error = 0.0
    for source in sorted((data / "original_v1").glob("exp*.json")):
        if source.stem not in experiments:
            continue
        old = {record["tag"]: record for record in read_json(source)}
        current = experiments[source.stem]
        if current.keys() != old.keys():
            raise ValueError(f"Run sets differ in {source.name}")
        for tag, baseline in old.items():
            old_error = max(old_error, compare(current[tag]["all_r2_summary"], baseline["r2_summary"]))
        old_count += len(old)
    if old_count != 422:
        raise ValueError("Unexpected legacy-run count")

    book = pd.read_excel(data / "Source_Data.xlsx", sheet_name=None)
    run_index = {record["tag"]: record for record in recs}
    a = book["Fig2a_b"]
    assert len(a) == 138
    mapping = {
        "MC_largest_cluster": "MC_mem_summary", "MC_whole_group": "all_MC_mem_summary",
        "P_mean": "P_mean", "M_mean": "M_mean", "min_share_in_largest_cluster": "coh_min",
        "one_minus_P2": "one_minus_P2", "n_sustained": "n_sustained",
    }
    a_error = max(compare([run_index[tag][k] for tag in a.tag], a[col]) for col, k in mapping.items())
    q = book["Fig2d"]
    q = q[q.series.eq("Q (noise varied)")]
    compare([run_index[tag]["one_minus_P2"] for tag in q.tag], q.one_minus_P2)
    missing = q.loc[q.m1.isna(), "tag"].tolist()

    p = pulses.load(data / "expR_pulses.npz")
    r = book["Fig3a"]
    pulse_error = 0.0
    for condition, frame in r.groupby("condition"):
        mean, _ = pulses.standardized(p[condition])
        pulse_error = max(pulse_error, compare(mean[frame.time_s.to_numpy(int), 10], frame.mean_dist_response))
    for _, row in book["Fig3c"].iterrows():
        code = {"closed loop": "CL", "open loop": "OL", "second-order part": "NL"}[row.response]
        avg, _ = pulses.standardized(p[row.condition], code)
        norm = np.linalg.norm(avg[:41], axis=1)
        pulse_error = max(pulse_error, compare(norm, row[[f"t_{k}s" for k in range(41)]]))

    cue = book["Fig4e"]
    cue_error = max(compare([run_index[tag][k] for tag in cue.tag], cue[col]) for col, k in
                    {"MC": "MC_mem_summary", "m0": "r2_0_summary", "cap": "frac_capped"}.items())
    stable = a.min_share_in_largest_cluster.eq(1)
    stable_error = compare(a.loc[stable, "MC_largest_cluster"], a.loc[stable, "MC_whole_group"])
    return {
        "experiments": {name: len(records) for name, records in experiments.items()},
        "archived_runs": len(recs),
        "capacity_sum_max_abs_difference": score_error,
        "legacy_runs": old_count,
        "legacy_profiles_max_abs_difference": old_error,
        "fig2a_b_run_count": len(a),
        "fig2a_b_max_abs_difference": a_error,
        "fully_cohesive_A_runs": int(stable.sum()),
        "fig2a_b_cohesive_max_abs_difference": stable_error,
        "fig2d_Q_lag1_missing_in_workbook": len(missing),
        "fig2d_Q_lag1_min_max_from_archived_run_files": [
            float(min(run_index[t]["r2_summary"][1] for t in q.tag)),
            float(max(run_index[t]["r2_summary"][1] for t in q.tag)),
        ],
        "paired_pulse_conditions": len(p),
        "paired_pulse_references": sum(map(len, p.values())),
        "fig3a_c_max_abs_difference": pulse_error,
        "fig4e_run_count": len(cue),
        "fig4e_max_abs_difference": cue_error,
    }


def check_cue():
    def heading(initial, beta, beta_post):
        state = [[0], [0], [np.cos(initial)], [np.sin(initial)]]
        run = simx.run(seed=100, N=1, n_burn_int=0, n_samples=1, H=1, gamma=0.0,
                       sigma=0.0, interact=False, u=[1.0], state0=state,
                       beta=beta, beta_post=beta_post, turn_deg_per_s=1.0)
        x, y = run["X"][0, 1:3]
        return {"delta_radians": float(np.arctan2(y, x) - initial), "fraction_capped": run["frac_capped"]}

    return {
        "initial_heading_along_positive_x": heading(0.0, 0.0, 0.05),
        "initial_heading_along_positive_y": heading(np.pi / 2, 0.0, 0.05),
        "initial_heading_along_positive_y_pre_cap": heading(np.pi / 2, 0.05, 0.0),
        "fixed_rotation_reference_radians": 0.05,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--cue-check", action="store_true", help="run a single-agent cue diagnostic")
    args = parser.parse_args()
    results = check_archive(args.data)
    if args.cue_check:
        results["single_step_cue_check"] = check_cue()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
