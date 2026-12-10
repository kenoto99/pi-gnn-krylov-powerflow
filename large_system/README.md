# Large-system benchmark and oracle bound (Sections V and VI)

Sparse inexact Newton-Raphson AC power flow on the PEGASE 1354-, 2869- and 9241-bus systems shipped with pandapower, with four linear solvers and an oracle bound on Krylov enrichment.

| Folder | Content |
|---|---|
| `1_solver/` | `pf_solver.py`: sparse Newton loop, pattern-based Jacobian, sparse LU, ILU-GMRES (rebuilt or reused), GCRO-DR wrappers. `gcrodr.py`: GCRO-DR(m, k) after Parks et al. (2006) with right preconditioning, early stopping and an optional forced-recycling mode. `validate_phase1.py`: check against pandapower. `loading_sweep_phase1.py`: loading sweep (Section V). |
| `2_pilot/` | `nose_scan_phase2.py`: loadability limit by bisection and scan to 99.5% of it (Section V). `oracle_phase2.py`: oracle deflation with the exact smallest eigenvectors of the preconditioned Jacobian (Section VI). |
| `3_experiments/` | `run_optionB_mac.py`: runs all of the above in order. |
| `results/` | CSV results used in the paper (third run, 10 Dec 2026). `superseded/` keeps two earlier runs: the first with pandapower's Jacobian assembly, the second without the forced-recycling variant. |
| `figures/` | `make_figs_optionB.py` and the two figures it draws. |

## Environment used for the published timings

MacBook Pro (16-inch, 2021), Apple M1 Pro, 16 GB, macOS 27.2, Python 3.12.4, NumPy 2.0.1, SciPy 1.16.3, pandas 2.3.3, pandapower 3.5.6 (`1_solver/requirements.txt`). pandapower needs pandas below 3.

## Reproducing

```
pip install -r 1_solver/requirements.txt
cd 3_experiments
python3 run_optionB_mac.py        # about 15-25 min on an M1 Pro; on macOS prefix with: caffeinate -i
cd ../figures
python3 make_figs_optionB.py
```

The run overwrites the CSV files in `results/`. Times depend on the machine; matrix-vector product counts and Newton step counts do not.

## Main CSV columns

- `phase1_loading_sweep.csv`: total Newton steps, Krylov products (`inner`), wall time, Krylov solves and solves that started with a recycled space (`recycled_solves`).
- `phase2_nose_scan.csv`: per loading point, median time of ten repeats and the share of time in the linear solve.
- `phase2_oracle.csv`: products and times on identical Newton trajectories for GMRES, GCRO-DR, forced GCRO-DR and the oracle with k = 10 and 20; `inner_matvecs` for the oracle includes the k products per Newton step used to form A U.
