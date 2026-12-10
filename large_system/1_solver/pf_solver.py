"""Sparse Newton-Raphson AC power flow with interchangeable linear solvers.

Phase 1 of Paper1_GNN-Krylov_A. The linear solvers here are the classical
baselines that a learned preconditioner or deflation space has to beat:

  direct        sparse LU (SuperLU) at every Newton step
  ilu_gmres     ILU rebuilt at every Newton step, restarted GMRES
  ilu_reuse     ILU built once and reused across Newton steps and cases,
                rebuilt only when GMRES fails to meet its tolerance
  gcrot_recycle GCROT(m,k) with the recycled subspace kept across Newton
                steps and cases (scipy's gcrotmk, CU argument), ILU reused

All solvers share an inexact Newton loop: the inner relative tolerance is
eta (default 1e-2) and the outer loop stops when the largest real or
reactive mismatch is below tol (per unit).
"""
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from pandapower.pypower.dSbus_dV import dSbus_dV


# ---------------------------------------------------------------- system data
def extract(net):
    """Internal (ppci) data of a pandapower net after one runpp call."""
    it = net._ppc["internal"]
    Ybus = sp.csr_matrix(it["Ybus"])
    pv = np.asarray(it["pv"], dtype=int)
    pq = np.asarray(it["pq"], dtype=int)
    ref = np.asarray(it["ref"], dtype=int)
    Vsol = np.asarray(it["V"], dtype=complex)
    V0 = np.ones(Ybus.shape[0], dtype=complex)
    V0[pv] = np.abs(Vsol[pv])
    V0[ref] = Vsol[ref]
    return dict(Ybus=Ybus, Sbus=np.asarray(it["Sbus"], dtype=complex),
                pv=pv, pq=pq, ref=ref, V0=V0, Vref=Vsol)


def mismatch(sys_, V, Sbus):
    mis = V * np.conj(sys_["Ybus"] @ V) - Sbus
    pvpq = np.r_[sys_["pv"], sys_["pq"]]
    return np.r_[mis[pvpq].real, mis[sys_["pq"]].imag]


def jacobian_ref(sys_, V):
    """Reference Jacobian (pandapower dSbus_dV, slicing and sp.bmat)."""
    pv, pq = sys_["pv"], sys_["pq"]
    pvpq = np.r_[pv, pq]
    dVm, dVa = dSbus_dV(sys_["Ybus"], V)
    dVm, dVa = sp.csr_matrix(dVm), sp.csr_matrix(dVa)
    J11 = dVa[pvpq][:, pvpq].real
    J12 = dVm[pvpq][:, pq].real
    J21 = dVa[pq][:, pvpq].imag
    J22 = dVm[pq][:, pq].imag
    return sp.bmat([[J11, J12], [J21, J22]], format="csc")


def _jac_pattern(sys_):
    """Fixed sparsity pattern of J and, for each stored entry of J, the
    Ybus entry and block it comes from. Built once per system."""
    Y = sys_["Ybus"].tocoo()
    n = Y.shape[0]
    d = np.arange(n)
    # Ybus with every diagonal entry stored explicitly
    Yd = sp.coo_matrix((np.r_[Y.data, np.zeros(n)], (np.r_[Y.row, d], np.r_[Y.col, d])),
                       shape=Y.shape).tocsr()
    Yd.sum_duplicates(); Yd.sort_indices()
    r = np.repeat(np.arange(n), np.diff(Yd.indptr))
    c = Yd.indices
    nnz = Yd.nnz
    diag_pos = np.flatnonzero(r == c)
    assert len(diag_pos) == n and np.all(r[diag_pos] == np.arange(n))
    pv, pq = sys_["pv"], sys_["pq"]
    pvpq = np.r_[pv, pq]
    # integer codes code = block*nnz + k + 1 (exact in float64)
    def blk(b):
        return sp.csr_matrix((b * nnz + np.arange(nnz) + 1.0, c, Yd.indptr), shape=Y.shape)
    T = sp.bmat([[blk(0)[pvpq][:, pvpq], blk(1)[pvpq][:, pq]],
                 [blk(2)[pq][:, pvpq], blk(3)[pq][:, pq]]], format="csc")
    T.sort_indices()
    code = T.data.astype(np.int64) - 1
    return dict(Yd=Yd, r=r, c=c, diag=diag_pos, block=code // nnz, src=code % nnz,
                indices=T.indices.copy(), indptr=T.indptr.copy(), shape=T.shape)


def jacobian(sys_, V):
    """Fast Jacobian: entries of dS/dVa and dS/dVm are evaluated on the
    stored entries of Ybus only and scattered into a precomputed CSC pattern."""
    p = sys_.get("_jp")
    if p is None:
        p = sys_["_jp"] = _jac_pattern(sys_)
    Yd, r, c = p["Yd"], p["r"], p["c"]
    y = Yd.data
    Ibus = Yd @ V
    Vn = V / np.abs(V)
    dVa = -1j * V[r] * np.conj(y * V[c])           # off-diagonal form
    dVm = V[r] * np.conj(y * Vn[c])
    dg = p["diag"]
    dVa[dg] += 1j * V * np.conj(Ibus)
    dVm[dg] += np.conj(Ibus) * Vn
    s, b = p["src"], p["block"]
    vals = np.where(b == 0, dVa[s].real,
           np.where(b == 1, dVm[s].real,
           np.where(b == 2, dVa[s].imag, dVm[s].imag)))
    return sp.csc_matrix((vals, p["indices"], p["indptr"]), shape=p["shape"])


# ------------------------------------------------------------ linear solvers
class Direct:
    name = "direct"

    def reset(self):
        pass

    def solve(self, J, F, eta):
        t = time.perf_counter()
        lu = spla.splu(J)
        t1 = time.perf_counter()
        dx = lu.solve(F)
        t2 = time.perf_counter()
        return dx, 0, t1 - t, t2 - t1, True


class _Counter:
    def __init__(self):
        self.n = 0

    def __call__(self, *_):
        self.n += 1


class ILUGMRES:
    """ILU-preconditioned GMRES. reuse=False rebuilds ILU every call."""

    def __init__(self, reuse=False, drop_tol=1e-4, fill_factor=10,
                 restart=50, maxiter=4):
        self.reuse, self.drop_tol, self.fill = reuse, drop_tol, fill_factor
        self.restart, self.maxiter = restart, maxiter
        self.name = "ilu_reuse" if reuse else "ilu_gmres"
        self.reset()

    def reset(self):
        self.M = None
        self.n_builds = 0

    def _build(self, J):
        ilu = spla.spilu(J, drop_tol=self.drop_tol, fill_factor=self.fill)
        self.M = spla.LinearOperator(J.shape, ilu.solve)
        self.n_builds += 1

    def solve(self, J, F, eta):
        tp = 0.0
        if self.M is None or not self.reuse:
            t = time.perf_counter(); self._build(J); tp = time.perf_counter() - t
        t = time.perf_counter()
        c = _Counter()
        dx, info = spla.gmres(J, F, M=self.M, rtol=eta, atol=0.0,
                              restart=self.restart, maxiter=self.maxiter,
                              callback=c, callback_type="pr_norm")
        ts = time.perf_counter() - t
        if info != 0 and self.reuse:          # stale ILU: rebuild once
            t = time.perf_counter(); self._build(J); tp += time.perf_counter() - t
            t = time.perf_counter()
            dx, info = spla.gmres(J, F, M=self.M, rtol=eta, atol=0.0,
                                  restart=self.restart, maxiter=self.maxiter,
                                  callback=c, callback_type="pr_norm")
            ts += time.perf_counter() - t
        return dx, c.n, tp, ts, info == 0


class GCROTRecycle:
    """GCROT(m,k) with the recycled subspace CU kept between calls."""
    name = "gcrot_recycle"

    def __init__(self, m=30, k=10, drop_tol=1e-4, fill_factor=10, maxiter=20):
        self.m, self.k, self.maxiter = m, k, maxiter
        self.ilu = ILUGMRES(reuse=True, drop_tol=drop_tol, fill_factor=fill_factor)
        self.reset()

    def reset(self):
        self.CU = []
        self.ilu.reset()

    def solve(self, J, F, eta):
        tp = 0.0
        if self.ilu.M is None:
            t = time.perf_counter(); self.ilu._build(J); tp = time.perf_counter() - t
        c = _Counter()
        t = time.perf_counter()
        dx, info = spla.gcrotmk(J, F, M=self.ilu.M, rtol=eta, atol=0.0,
                                m=self.m, k=self.k, CU=self.CU, discard_C=False,
                                maxiter=self.maxiter, callback=c)
        ts = time.perf_counter() - t
        if info != 0:                         # stale ILU: rebuild once
            t = time.perf_counter(); self.ilu._build(J); tp += time.perf_counter() - t
            t = time.perf_counter()
            dx, info = spla.gcrotmk(J, F, M=self.ilu.M, rtol=eta, atol=0.0,
                                    m=self.m, k=self.k, CU=self.CU, discard_C=False,
                                    maxiter=self.maxiter, callback=c)
            ts += time.perf_counter() - t
        return dx, c.n, tp, ts, info == 0


class GCRODRRecycle:
    """GCRO-DR(m,k) (Parks et al. 2006) with ILU reuse; the recycled space
    and the ILU are kept across Newton steps and across cases, as in the
    recycling Newton-Krylov power flow of Yetkin and Ceylan (2023)."""
    name = "gcrodr"

    def __init__(self, m=40, k=10, drop_tol=1e-4, fill_factor=10, force=False):
        from gcrodr import GCRODR
        self.g = GCRODR(m=m, k=k, force=force)
        self.ilu = ILUGMRES(reuse=True, drop_tol=drop_tol, fill_factor=fill_factor)
        self.reset()

    def reset(self):
        self.g.reset()
        self.ilu.reset()

    def solve(self, J, F, eta):
        tp = 0.0
        if self.ilu.M is None:
            t = time.perf_counter(); self.ilu._build(J); tp = time.perf_counter() - t
        t = time.perf_counter()
        dx, nmv, ok = self.g.solve(J, F, self.ilu.M.matvec, rtol=eta)
        ts = time.perf_counter() - t
        if not ok:                             # stale ILU: rebuild once
            t = time.perf_counter(); self.ilu._build(J); tp += time.perf_counter() - t
            t = time.perf_counter()
            dx, nmv2, ok = self.g.solve(J, F, self.ilu.M.matvec, rtol=eta)
            nmv += nmv2; ts += time.perf_counter() - t
        return dx, nmv, tp, ts, ok


SOLVERS = {"direct": Direct, "ilu_gmres": lambda: ILUGMRES(False),
           "ilu_reuse": lambda: ILUGMRES(True), "gcrodr": GCRODRRecycle,
           "gcrodr_forced": lambda: GCRODRRecycle(force=True)}


def recycle_counts(lin):
    """(solves, solves that started with a recycled space) for GCRO-DR solvers."""
    g = getattr(lin, "g", None)
    return (g.n_solves, g.n_active) if g is not None else ("", "")


# ------------------------------------------------------------- Newton loop
def newton(sys_, lin, Sbus=None, V0=None, tol=1e-8, max_it=30, eta=1e-2):
    """Inexact Newton-Raphson. Returns V and a statistics dict."""
    Sbus = sys_["Sbus"] if Sbus is None else Sbus
    V = (sys_["V0"] if V0 is None else V0).copy()
    pv, pq = sys_["pv"], sys_["pq"]
    pvpq = np.r_[pv, pq]
    npvpq = len(pvpq)
    st = dict(newton=0, inner=0, t_jac=0.0, t_prec=0.0, t_solve=0.0,
              t_total=0.0, converged=False, lin_fail=0)
    t0 = time.perf_counter()
    F = mismatch(sys_, V, Sbus)
    for k in range(max_it):
        if np.max(np.abs(F)) < tol:
            st["converged"] = True
            break
        t = time.perf_counter(); J = jacobian(sys_, V); st["t_jac"] += time.perf_counter() - t
        dx, nin, tp, ts, ok = lin.solve(J, -F, eta)
        st["inner"] += nin; st["t_prec"] += tp; st["t_solve"] += ts
        st["lin_fail"] += (not ok)
        Va, Vm = np.angle(V), np.abs(V)
        Va[pvpq] += dx[:npvpq]
        Vm[pq] += dx[npvpq:]
        V = Vm * np.exp(1j * Va)
        st["newton"] += 1
        F = mismatch(sys_, V, Sbus)
    else:
        st["converged"] = bool(np.max(np.abs(F)) < tol)
    st["t_total"] = time.perf_counter() - t0
    st["max_mis"] = float(np.max(np.abs(F)))
    return V, st
