"""
Check that the re-run of experiments A-H with the extended simulator reproduces the
originally reported whole-group results.

    python scripts/check_regression.py BASELINE_DATA_DIR ARCHIVE_DATA_DIR

For every run, compares MC_mem_summary of the original JSON with all_MC_mem_summary of
the archived JSON (whole-group observables, same seeds and pipeline).
"""
import json
import os
import sys

NAMES = ["expA_transect", "expB_phase", "expC_size", "expD_controls", "expE_robust",
         "expF_heading", "expG_polarized", "expH_convergence"]


def main(orig, rev):
    n = bad = 0
    worst = 0.0
    for nm in NAMES:
        a = {r["tag"]: r for r in json.load(open(os.path.join(orig, nm + ".json")))}
        b = {r["tag"]: r for r in json.load(open(os.path.join(rev, nm + ".json")))}
        assert set(a) == set(b), nm
        for t in a:
            d = abs(a[t]["MC_mem_summary"] - b[t]["all_MC_mem_summary"])
            worst = max(worst, d)
            n += 1
            bad += d > 1e-9
    print(f"{n} runs compared; {bad} differ by more than 1e-9; largest difference {worst:.2e}")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1], sys.argv[2]) else 0)
