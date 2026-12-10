"""Phase 1 baseline check on a loading sweep (repeated power flow).

Each case is solved at increasing load factors lambda, warm-started from the
previous solution, with an inexact Newton inner tolerance eta = 1e-2.
Run from the 1_solver folder:  python3 loading_sweep_phase1.py
Writes ../results/phase1_loading_sweep.csv
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pf_solver as P

CASES = [("case1354pegase", 1.30), ("case2869pegase", 1.30), ("case9241pegase", 1.10)]
SOLVERS = ["direct", "ilu_reuse", "gcrodr", "gcrodr_forced"]
REPEATS = 3
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results",
                   "phase1_loading_sweep.csv")

rows = []
for name, lmax in CASES:
    net = getattr(pn, name)()
    pp.runpp(net, algorithm="nr", tolerance_mva=1e-9, init="flat", numba=False)
    S = P.extract(net)
    lams = np.round(np.arange(1.0, lmax + 1e-9, 0.05), 2)
    for sname in SOLVERS:
        for rep in range(REPEATS):
            lin = P.SOLVERS[sname](); V = None
            tot = nn = ni = 0; ok = True
            for lam in lams:
                V, st = P.newton(S, lin, Sbus=lam * S["Sbus"], V0=V, tol=1e-8, eta=1e-2)
                tot += st["t_total"]; nn += st["newton"]; ni += st["inner"]
                ok &= st["converged"]
            rows.append(dict(case=name, buses=len(net.bus), solver=sname, repeat=rep,
                             n_cases=len(lams), all_converged=ok, newton=nn,
                             inner=ni, time_ms=round(tot * 1e3, 1),
                             krylov_solves=P.recycle_counts(lin)[0],
                             recycled_solves=P.recycle_counts(lin)[1]))
            print(rows[-1])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("saved", OUT)
