# Learned and Quantum Krylov Enrichment for AC Power Flow

Code and data for the manuscript

> T. Chooseang, W. Ratchatasomboon, S. Sonasang, K. Phanrattanachai, N. Angkawisittpan, P. Prabpal, and P. Boonraksa, "Learned and Quantum Krylov Enrichment for AC Power Flow: A Matched Benchmark with Oracle Bounds," submitted to *IEEE Access*.

Corresponding author: Promphak Boonraksa (promphak.b@rmutsb.ac.th).

The repository contains the solver implementations, trained model checkpoints, the raw CSV results behind every table and figure of the manuscript, and the scripts that regenerate the figures. Quantum circuits are evaluated with an ideal state-vector simulation written in NumPy; no quantum hardware or quantum SDK is required.

Version 2.0.0 adds `large_system/`: the sparse Newton-Krylov benchmark on the PEGASE 1354-, 2869- and 9241-bus systems (sparse LU, reused ILU-GMRES, GCRO-DR with and without forced recycling, loadability scan) and the oracle bound on Krylov enrichment (Sections V and VI of the manuscript). Version 1.x accompanied an earlier version of the manuscript, "Residual-Gated Physics-Informed Graph Neural Network-Assisted Krylov Solver for AC Power Flow"; its feeder and IEEE 118-bus material is kept unchanged and corresponds to Section IV.

## Repository layout

| Folder | Content |
|---|---|
| `radial_benchmark/` | Solver code for the 33- and 69-bus radial feeders: Schur reduction, Krylov expansion, GNN direction model, circuit enrichment, residual gate, classical controls. Trained checkpoints in `models/`. Raw run outputs and logs of the unified, matched and strong-baseline benchmarks are kept in their sub-folders. |
| `radial_benchmark/component_ablation/` | Component-wise ablation, restricted-ILU integration, severe-loading and N-1 contingency experiments, with their own README files. |
| `ieee118/reference/` | IEEE 118-bus mixed-bus classical validation (`case118.py` from MATPOWER/PYPOWER). |
| `ieee118/monte_carlo/` | IEEE 118-bus 100-scenario Monte Carlo study with checkpoints and resume script. |
| `verification/` | Independent numerical verification of the 118-bus reference solutions (Powell hybrid root finding) and its outputs. `verification/feeder_data/` checks the 33- and 69-bus feeder tables against MATPOWER and reproduces the daily reference results (Table V of the manuscript). |
| `large_system/` | PEGASE benchmark, loadability scan and oracle bound, with results, figures and its own README and pinned requirements. |
| `data/` | Consolidated CSV files used for the manuscript tables and figures (`data/118/` and `data/monte_carlo/` for the 118-bus studies). |
| `figures/` | Scripts that regenerate the manuscript figures from `data/`. |

## Installation

Python 3.10 or later.

```
pip install -r requirements.txt
```

`torch` is needed only for the GNN training and inference scripts. The figure scripts need only numpy, pandas and matplotlib.

## Reproducing the results

Radial feeders, unified benchmark (six daily scenarios, run per feeder; the scenarios can be split across runs):

```
cd radial_benchmark
python unified.py --bus 33 --cases S1 S2 S3 S4 S5 S6 --budget 10 --gate .7 --out NEW_DIRECTORY
python unified.py --bus 69 --cases S1 S2 S3 S4 S5 S6 --budget 10 --gate .7 --out NEW_DIRECTORY
```

Matched strong-baseline comparison (scenario S4):

```
cd radial_benchmark
python strong_baselines.py --bus 33 --cases S4 --budget 10 --gate .7 --out NEW_DIRECTORY
```

Residual-gated control run:

```
cd radial_benchmark
python main.py --budget 10 --gate .7 --out NEW_DIRECTORY
```

Analytical Jacobian check (writes `data/analytic_*.csv` and `data/jacobian_check.csv`):

```
cd radial_benchmark
python analytical_benchmark.py
```

IEEE 118-bus classical reference and Monte Carlo (see the README in each folder for details, seeds and caveats):

```
cd ieee118/reference
OPENBLAS_NUM_THREADS=1 python run.py

cd ieee118/monte_carlo
python resume.py --count 100 --batch 10
```

Numerical verification of the 118-bus reference:

```
python verification/verify.py
```

Feeder-data check and daily reference reproduction (numpy only; pass the path of `radial_benchmark/`):

```
python verification/feeder_data/cmp_matpower.py radial_benchmark
python verification/feeder_data/repro_daily.py radial_benchmark
```

Large-system benchmark and oracle bound (see `large_system/README.md`):

```
pip install -r large_system/1_solver/requirements.txt
cd large_system/3_experiments
python3 run_optionB_mac.py
```

Figures (run from the repository root; PDFs are written to `figures/`):

```
python figures/make_figures.py
python figures/make_mc_figure.py
```

## Notes

- Runtimes are wall-clock measurements on the authors' machines and depend on hardware and system load. The `data/` files hold the values reported in the manuscript.
- Loads and PV profiles are synthetic. The radial feeders use the line and load data of Baran and Wu (1989), stored as fixed tables in `radial_benchmark/base.py` (33-bus) and `radial_benchmark/feeder69.py` (69-bus). Both tables agree with the MATPOWER `case33bw` (32 in-service branches) and `case69` files to within 1.5e-16 relative error; see `verification/feeder_data/`.
- All reported 69-bus results load `feeder69.py`. The optional `pandapower` branch inside `base.network(69)` is not used by any reported feeder experiment. pandapower (with pandas below 3) is required only for `large_system/`.
- The quantum circuits are simulated ideally. No quantum advantage is claimed.

## License

Code: MIT License (`LICENSE`). Data in `data/` and result CSV files: CC BY 4.0 (`LICENSE-DATA`). `ieee118/*/case118.py` is distributed under its original PSERC BSD-style license, as stated in its header.

## Citation

Please cite the article (once published) and this software release. Citation metadata is given in `CITATION.cff`.
