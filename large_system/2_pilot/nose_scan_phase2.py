"""Phase 2a: how much room is left for a learned linear-solve accelerator?

1. Find the loadability limit lambda_max of each case by a warm-started
   bisection on the uniform load-and-generation factor lambda.
2. Solve at fixed fractions of lambda_max with each classical baseline,
   the ILU and the recycled space carried over from the base case.
3. Report Newton and inner iterations, wall time, and the share of time
   spent in the linear solve (preconditioner + Krylov). Only that share can
   be cut by a learned preconditioner or deflation space, so it bounds any
   gain the GNN can bring.

Run from the 2_pilot folder:  caffeinate -i python3 nose_scan_phase2.py
Writes ../results/phase2_nose_limits.csv and ../results/phase2_nose_scan.csv
"""
import csv, os, sys, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "1_solver"))
sys.path.insert(0, HERE)
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pf_solver as P

CASES = ["case1354pegase", "case2869pegase", "case9241pegase"]
FRACS = [0.0, 0.90, 0.95, 0.98, 0.99, 0.995]   # 0.0 means lambda = 1 (base case)
SOLVERS = ["direct", "ilu_reuse", "gcrodr", "gcrodr_forced"]
REPEATS = 5
RES = os.path.join(HERE, "..", "results")


def lambda_max(S, lo=1.0, hi=None, tol=1e-3):
    """Bisection on lambda with warm starts; direct LU, exact Newton."""
    lin = P.SOLVERS["direct"]()
    V, st = P.newton(S, lin, tol=1e-8, eta=0)
    assert st["converged"], "base case does not converge"
    Vlo, step = V, 0.05
    if hi is None:                                   # bracket the limit
        lam = lo
        while True:
            V, st = P.newton(S, lin, Sbus=(lam + step) * S["Sbus"], V0=Vlo,
                             tol=1e-8, eta=0, max_it=25)
            if not st["converged"]:
                hi = lam + step; break
            lam += step; Vlo = V
        lo = lam
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        V, st = P.newton(S, lin, Sbus=mid * S["Sbus"], V0=Vlo, tol=1e-8, eta=0, max_it=25)
        if st["converged"]:
            lo, Vlo = mid, V
        else:
            hi = mid
    return lo


def main():
    os.makedirs(RES, exist_ok=True)
    lim_rows, rows = [], []
    for name in CASES:
        net = getattr(pn, name)()
        pp.runpp(net, algorithm="nr", tolerance_mva=1e-9, init="flat", numba=False)
        S = P.extract(net)
        lmax = lambda_max(S)
        lim_rows.append(dict(case=name, buses=len(net.bus), lambda_max=round(lmax, 4)))
        print(lim_rows[-1], flush=True)
        # each operating point starts from the solution of the previous one,
        # as when an operator tracks a rising load
        lin = P.SOLVERS["direct"]()
        lams = [1.0 if fr == 0.0 else fr * lmax for fr in FRACS]
        Vsol, V = [], None
        for lam in lams:
            V, _ = P.newton(S, lin, Sbus=lam * S["Sbus"], V0=V, tol=1e-8, eta=0, max_it=40)
            Vsol.append(V)
        for i, frac in enumerate(FRACS):
            lam = lams[i]
            Vstart = Vsol[i - 1] if i > 0 else S["V0"]
            for sname in SOLVERS:
                ts, tl, nn, ni, ok = [], [], 0, 0, True
                for rep in range(REPEATS):
                    lin = P.SOLVERS[sname]()
                    # prime the ILU / recycled space on the base case, as in
                    # repeated power flow where the operating point drifts
                    P.newton(S, lin, tol=1e-8, eta=1e-2)
                    if hasattr(lin, "g"):
                        lin.g.n_solves = lin.g.n_active = 0
                    V, st = P.newton(S, lin, Sbus=lam * S["Sbus"], V0=Vstart,
                                     tol=1e-8, eta=1e-2, max_it=40)
                    ts.append(st["t_total"]); tl.append(st["t_prec"] + st["t_solve"])
                    nn, ni, ok = st["newton"], st["inner"], ok and st["converged"]
                med = statistics.median(ts)
                rows.append(dict(case=name, buses=len(net.bus), lambda_max=round(lmax, 4),
                                 frac_of_max=frac, lam=round(lam, 4), solver=sname,
                                 converged=ok, newton=nn, inner=ni,
                                 time_ms_median=round(med * 1e3, 2),
                                 linear_share=round(statistics.median(tl) / med, 3),
                                 krylov_solves=P.recycle_counts(lin)[0],
                                 recycled_solves=P.recycle_counts(lin)[1]))
                print(rows[-1], flush=True)
    for fn, data in (("phase2_nose_limits.csv", lim_rows), ("phase2_nose_scan.csv", rows)):
        with open(os.path.join(RES, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print("saved to", RES)


if __name__ == "__main__":
    main()
