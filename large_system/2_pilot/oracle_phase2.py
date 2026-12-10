"""Phase 2b: oracle upper bound for a learned deflation space.

Along the Newton trajectory of each operating point, every linear system
J dx = -F is solved three ways on the same (J, F) and the same ILU (built on
the base case and reused, as in ilu_reuse):

  gmres        ILU-preconditioned restarted GMRES
  gcrodr       GCRO-DR with the recycled space carried along the trajectory
  oracle_k     GCRO-DR seeded with the k exact eigenvectors of J M^-1 of
               smallest magnitude, computed offline by shift-invert ARPACK

The oracle is what a perfect learned model could supply. Its eigen-solve is
NOT timed: only the Krylov solve that uses it. If even the oracle cannot cut
the total Newton time by the Phase 2 go threshold (20%), no GNN can.

Run from the 2_pilot folder:  caffeinate -i python3 oracle_phase2.py
Writes ../results/phase2_oracle.csv

Columns *_vs_gcrodr give the bound against the recycling baseline in total
time, in Krylov time only, and in matrix-vector products (machine-independent).
"""
import csv, os, sys, time, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "1_solver"))
import numpy as np
import scipy.sparse.linalg as spla
import pandapower as pp
import pandapower.networks as pn
import pf_solver as P
from gcrodr import GCRODR

CASES = [("case1354pegase", 1.5281), ("case2869pegase", 1.8000), ("case9241pegase", 1.2422)]
FRACS = [0.0, 0.90, 0.995]
KS = [10, 20]
ETA = 1e-2
RES = os.path.join(HERE, "..", "results")


def ilu_parts(J, drop_tol=1e-4, fill_factor=10):
    ilu = spla.spilu(J, drop_tol=drop_tol, fill_factor=fill_factor)
    Minv = ilu.solve
    L, U, pr, pc = ilu.L, ilu.U, ilu.perm_r, ilu.perm_c

    def Mmul(x):                      # Pr A Pc ~ L U  =>  M = Pr^T L U Pc^T
        w = np.empty_like(x); w[pc] = x
        t = L @ (U @ w)
        return t[pr]
    return Minv, Mmul


def oracle_space(J, Minv, Mmul, k):
    """k eigenvectors of A = J M^-1 with smallest |lambda| (preconditioned space)."""
    lu = spla.splu(J)
    n = J.shape[0]
    Binv = spla.LinearOperator((n, n), matvec=lambda v: Mmul(lu.solve(v)))   # (J M^-1)^-1
    vals, vecs = spla.eigs(Binv, k=k, which="LM", tol=1e-6, maxiter=5000)
    cols = []
    for i in range(vecs.shape[1]):
        v = vecs[:, i]
        if np.abs(v.imag).max() > 1e-10 * np.abs(v).max():
            cols += [v.real, v.imag]
        else:
            cols.append(v.real)
    Q, _ = np.linalg.qr(np.column_stack(cols)[:, :k])
    return Q


def gmres_solve(J, F, Minv):
    n = [0]
    M = spla.LinearOperator(J.shape, Minv)
    t = time.perf_counter()
    dx, info = spla.gmres(J, F, M=M, rtol=ETA, atol=0.0, restart=50, maxiter=4,
                          callback=lambda *_: n.__setitem__(0, n[0] + 1), callback_type="pr_norm")
    return dx, n[0], time.perf_counter() - t, info == 0


def main():
    os.makedirs(RES, exist_ok=True)
    rows = []
    for name, lmax in CASES:
        net = getattr(pn, name)()
        pp.runpp(net, algorithm="nr", tolerance_mva=1e-9, init="flat", numba=False)
        S = P.extract(net)
        lin = P.SOLVERS["direct"]()
        Vb, _ = P.newton(S, lin, tol=1e-8, eta=0)
        Jb = P.jacobian(S, Vb)
        Minv, Mmul = ilu_parts(Jb)                     # ILU of the base case, reused
        lams = [1.0 if f == 0.0 else f * lmax for f in FRACS]
        Vprev = S["V0"]
        for frac, lam in zip(FRACS, lams):
            Sbus = lam * S["Sbus"]
            # Newton trajectory driven by exact solves (same systems for all methods)
            V = Vprev.copy()
            pvpq = np.r_[S["pv"], S["pq"]]; npvpq = len(pvpq)
            rec = GCRODR(m=40, k=10)
            recf = GCRODR(m=40, k=10, force=True)
            acc = {m: dict(inner=0, t=0.0, ok=True)
                   for m in ["gmres", "gcrodr", "gcrodr_forced"] + [f"oracle_{k}" for k in KS]}
            t_jac = 0.0; nsteps = 0
            Fv = P.mismatch(S, V, Sbus)
            while np.max(np.abs(Fv)) > 1e-8 and nsteps < 30:
                t = time.perf_counter(); J = P.jacobian(S, V); t_jac += time.perf_counter() - t
                rhs = -Fv
                _, n, tt, ok = gmres_solve(J, rhs, Minv)
                acc["gmres"]["inner"] += n; acc["gmres"]["t"] += tt; acc["gmres"]["ok"] &= ok
                t = time.perf_counter(); _, n, ok = rec.solve(J, rhs, Minv, rtol=ETA)
                acc["gcrodr"]["inner"] += n; acc["gcrodr"]["t"] += time.perf_counter() - t; acc["gcrodr"]["ok"] &= ok
                t = time.perf_counter(); _, n, ok = recf.solve(J, rhs, Minv, rtol=ETA)
                a = acc["gcrodr_forced"]; a["inner"] += n; a["t"] += time.perf_counter() - t; a["ok"] &= ok
                for k in KS:
                    Q = oracle_space(J, Minv, Mmul, k)          # not timed
                    g = GCRODR(m=40, k=k); g.U = Q
                    t = time.perf_counter(); _, n, ok = g.solve(J, rhs, Minv, rtol=ETA)
                    a = acc[f"oracle_{k}"]; a["inner"] += n; a["t"] += time.perf_counter() - t; a["ok"] &= ok
                dx = spla.spsolve(J, rhs)                        # exact step drives the trajectory
                Va, Vm = np.angle(V), np.abs(V)
                Va[pvpq] += dx[:npvpq]; Vm[S["pq"]] += dx[npvpq:]
                V = Vm * np.exp(1j * Va); nsteps += 1
                Fv = P.mismatch(S, V, Sbus)
            Vprev = V
            base = acc["gmres"]["t"] + t_jac
            g = acc["gcrodr"]
            for m, a in acc.items():
                rows.append(dict(case=name, buses=len(net.bus), frac_of_max=frac,
                                 newton_steps=nsteps, method=m, all_ok=a["ok"],
                                 inner_matvecs=a["inner"], krylov_ms=round(a["t"] * 1e3, 2),
                                 jacobian_ms=round(t_jac * 1e3, 2),
                                 total_ms=round((a["t"] + t_jac) * 1e3, 2),
                                 reduction_vs_gmres=round(1 - (a["t"] + t_jac) / base, 3),
                                 reduction_vs_gcrodr=round(1 - (a["t"] + t_jac) / (g["t"] + t_jac), 3),
                                 krylov_reduction_vs_gcrodr=round(1 - a["t"] / g["t"], 3),
                                 matvec_reduction_vs_gcrodr=round(1 - a["inner"] / max(g["inner"], 1), 3),
                                 krylov_share_gcrodr=round(g["t"] / (g["t"] + t_jac), 3)))
                print(rows[-1], flush=True)
    with open(os.path.join(RES, "phase2_oracle.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("saved", os.path.join(RES, "phase2_oracle.csv"))


if __name__ == "__main__":
    main()
