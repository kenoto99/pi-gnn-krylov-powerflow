"""Phase 1 check: each linear solver must reproduce pandapower's solution.

Run from the 1_solver folder:  python3 validate_phase1.py
Writes ../results/phase1_validation.csv
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pf_solver as P

CASES = ["case118", "case1354pegase", "case2869pegase", "case9241pegase"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results",
                   "phase1_validation.csv")

rows = []
for name in CASES:
    net = getattr(pn, name)()
    pp.runpp(net, algorithm="nr", tolerance_mva=1e-9, init="flat", numba=False)
    S = P.extract(net)
    for sname, make in P.SOLVERS.items():
        V, st = P.newton(S, make(), tol=1e-10, eta=1e-6)
        err = float(np.max(np.abs(V - S["Vref"])))
        rows.append(dict(case=name, buses=len(net.bus), solver=sname,
                         converged=st["converged"], newton=st["newton"],
                         inner=st["inner"], time_ms=round(st["t_total"] * 1e3, 1),
                         max_abs_dV_vs_pandapower=f"{err:.2e}"))
        print(rows[-1])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print("saved", OUT)
