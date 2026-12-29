# Collective memory in moving groups

Python simulations and analysis for studying the memory of fluctuating inputs in moving groups.

## Environment

Use CPython 3.13.18 and install the pinned dependencies in a virtual environment.

```sh
python -m pip install -r requirements-lock.txt
```

The reference simulations used Linux x86-64. Fixed seeds specify input and initialization. Numerical trajectories and derived scores can vary with the platform and numerical libraries.

## Run simulations

Run these commands from the repository root. The first command generates a single run summary. The other commands generate experiment summaries, paired-pulse arrays, and member-readout summaries.

```sh
python scripts/run_revision_experiments.py --only D --tag D_lone_r0 --out runs/sample --workers 1
python scripts/run_revision_experiments.py --out runs/revision --cache runs/cache --workers 2
python scripts/paired_pulses.py --out runs/expR_pulses.npz --workers 2
python scripts/member_readout.py --out runs/expU_members_replicas.json --workers 2
python scripts/run_supplementary_controls.py --out runs/supplementary_controls
```

Archived summary outputs for the 87 supplementary control runs (matched-scale arenas, damped tethers, k-member subsets, time-step convergence, smooth turning, topological $k=7$ interactions and spatial speed gradients) are included in `results/supplementary_controls_results.json`.

## Check and redraw archived results

Supply an authorized copy of the archive data directory to run these commands. It contains the Source Data workbook, run summaries, and response arrays. The original-run comparison uses the summaries under `original_v1/`. The Fig. 2d plotting code reads the Q-group lag-one scores from `expQ_noise.json`.

```sh
python scripts/verify_archive.py --data path/to/archive-data --cue-check
python scripts/check_regression.py path/to/archive-data/original_v1 path/to/archive-data
python scripts/render_figures.py --data path/to/archive-data --out figures
```

## Heading inputs

The pre-cap cue adds an input-dependent bias to the desired heading's x component before normalization. The post-cap cue adds the bias to the updated heading's x component after the turning limit and then normalizes. The angular response depends on the current heading.

## License

The simulation and analysis software is available under the [MIT License](LICENSE).
