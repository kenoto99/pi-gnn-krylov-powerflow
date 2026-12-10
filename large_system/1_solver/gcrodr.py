"""GCRO-DR(m, k): GMRES with deflated restarting and subspace recycling.

Follows Parks, de Sturler, Mackey, Johnson and Maiti, SIAM J. Sci. Comput.
28(5), 2006 (doi:10.1137/040607277), with right preconditioning. The
recycled space U (in the preconditioned variable) is kept between calls, so
a sequence of Newton steps or power-flow cases can reuse it. When the matrix
changes, C = A M^-1 U is recomputed and re-orthonormalised, as in the paper.
"""
import numpy as np
import scipy.linalg as sl


class GCRODR:
    def __init__(self, m=40, k=10, max_cycles=50, force=False):
        """force=True stores a recycled space after every solve (dimension
        min(k, iterations - 1)), even when the first GMRES cycle converged in
        k iterations or fewer; force=False stores it only after longer solves."""
        assert 0 < k < m
        self.m, self.k, self.max_cycles, self.force = m, k, max_cycles, force
        self.U = None                      # n x k recycled basis (precond. space)
        self.matvecs = 0
        self.n_solves = 0                  # calls to solve
        self.n_active = 0                  # calls that started with a recycled space

    def reset(self):
        self.U = None

    # -------------------------------------------------------------- helpers
    def _op(self, A, Minv, v):
        self.matvecs += 1
        return A @ Minv(v)

    def _harmonic(self, G, Vt, W, k):
        """k harmonic Ritz vectors of smallest magnitude (Parks et al. eq. 2.4)."""
        GtG = G.T @ G
        WtV = W.T @ Vt
        vals, vecs = sl.eig(GtG, G.T @ WtV)
        idx = np.argsort(np.abs(vals))
        P, j = [], 0
        while len(P) < k and j < len(idx):
            v = vecs[:, idx[j]]
            if np.iscomplexobj(v) and np.abs(v.imag).max() > 1e-12 * np.abs(v).max():
                P.append(v.real); P.append(v.imag)   # keep real arithmetic
                j += 1
                # skip its conjugate partner
                if j < len(idx) and np.isclose(vals[idx[j]], np.conj(vals[idx[j - 1]])):
                    j += 1
            else:
                P.append(v.real); j += 1
        P = np.column_stack(P[:k])
        return P

    # ----------------------------------------------------------------- solve
    def solve(self, A, b, Minv, rtol=1e-2, x0=None):
        """Solve A x = b with right preconditioner Minv (callable).

        Returns (x, n_matvec, converged)."""
        n = b.shape[0]
        m, k = self.m, self.k
        self.matvecs = 0
        self.n_solves += 1
        self.n_active += self.U is not None
        y = np.zeros(n) if x0 is None else x0.copy()   # preconditioned unknown
        bnorm = np.linalg.norm(b)
        tol = rtol * bnorm
        r = b - (self._op(A, Minv, y) if x0 is not None else 0.0)

        if self.U is not None:
            # project out the recycled space for the new matrix
            AU = np.column_stack([self._op(A, Minv, self.U[:, i]) for i in range(self.U.shape[1])])
            Q, R = np.linalg.qr(AU)
            C = Q
            U = sl.solve_triangular(R, self.U.T, trans="T").T  # U R^-1
            y = y + U @ (C.T @ r)
            r = r - C @ (C.T @ r)
        else:
            # first cycle: plain GMRES(m), then extract the recycled space
            V = np.zeros((n, m + 1)); H = np.zeros((m + 1, m))
            beta = np.linalg.norm(r); V[:, 0] = r / beta
            for j in range(m):
                w = self._op(A, Minv, V[:, j])
                for i in range(j + 1):
                    H[i, j] = V[:, i] @ w; w -= H[i, j] * V[:, i]
                H[j + 1, j] = np.linalg.norm(w)
                if H[j + 1, j] < 1e-14:
                    m_eff = j + 1; break
                V[:, j + 1] = w / H[j + 1, j]
                e = np.zeros(j + 2); e[0] = beta
                zz = np.linalg.lstsq(H[:j + 2, :j + 1], e, rcond=None)[0]
                if np.linalg.norm(e - H[:j + 2, :j + 1] @ zz) <= tol:
                    m_eff = j + 1; break
            else:
                m_eff = m
            Hb = H[:m_eff + 1, :m_eff]
            e1 = np.zeros(m_eff + 1); e1[0] = beta
            z = np.linalg.lstsq(Hb, e1, rcond=None)[0]
            y = y + V[:, :m_eff] @ z
            r = V[:, :m_eff + 1] @ (e1 - Hb @ z)
            if np.linalg.norm(r) <= tol:
                if m_eff > k or (self.force and m_eff >= 2):
                    self._store_from_gmres(Hb, V[:, :m_eff + 1], m_eff)
                return Minv(y), self.matvecs, True
            kk = min(k, m_eff - 1)
            P = self._harmonic(Hb, V[:, :m_eff], V[:, :m_eff + 1], kk)
            Q, R = np.linalg.qr(Hb @ P)
            C = V[:, :m_eff + 1] @ Q
            U = V[:, :m_eff] @ sl.solve_triangular(R, P.T, trans="T").T

        converged = False
        for _ in range(self.max_cycles):
            rnorm = np.linalg.norm(r)
            if rnorm <= tol:
                converged = True; break
            kk = C.shape[1]
            s = m - kk
            V = np.zeros((n, s + 1)); H = np.zeros((s + 1, s)); B = np.zeros((kk, s))
            V[:, 0] = r / rnorm
            s_eff = s
            dsc = 1.0 / np.linalg.norm(U, axis=0)
            for j in range(s):
                w = self._op(A, Minv, V[:, j])
                B[:, j] = C.T @ w; w -= C @ B[:, j]
                for i in range(j + 1):
                    H[i, j] = V[:, i] @ w; w -= H[i, j] * V[:, i]
                H[j + 1, j] = np.linalg.norm(w)
                if H[j + 1, j] < 1e-14:
                    s_eff = j + 1; break
                V[:, j + 1] = w / H[j + 1, j]
                # residual of min ||r - [C V_{j+2}] G_j z|| ; r = rnorm * v1
                Gj = np.zeros((kk + j + 2, kk + j + 1))
                Gj[:kk, :kk] = np.diag(dsc); Gj[:kk, kk:] = B[:, :j + 1]
                Gj[kk:, kk:] = H[:j + 2, :j + 1]
                rr = np.zeros(kk + j + 2); rr[kk] = rnorm
                zz = np.linalg.lstsq(Gj, rr, rcond=None)[0]
                if np.linalg.norm(rr - Gj @ zz) <= tol:
                    s_eff = j + 1; break
            H = H[:s_eff + 1, :s_eff]; B = B[:, :s_eff]; V = V[:, :s_eff + 1]
            d = 1.0 / np.linalg.norm(U, axis=0)
            Ut = U * d
            G = np.zeros((kk + s_eff + 1, kk + s_eff))
            G[:kk, :kk] = np.diag(d); G[:kk, kk:] = B; G[kk:, kk:] = H
            Vt = np.column_stack([Ut, V[:, :s_eff]])
            W = np.column_stack([C, V])
            rhs = W.T @ r
            z = np.linalg.lstsq(G, rhs, rcond=None)[0]
            y = y + Vt @ z
            r = r - W @ (G @ z)
            # new recycled space from harmonic Ritz vectors
            P = self._harmonic(G, Vt, W, k)
            Q, R = np.linalg.qr(G @ P)
            C = W @ Q
            U = Vt @ sl.solve_triangular(R, P.T, trans="T").T
        else:
            converged = np.linalg.norm(r) <= tol
        self.U = U
        return Minv(y), self.matvecs, bool(converged)

    def _store_from_gmres(self, Hb, V, m_eff):
        k = min(self.k, m_eff - 1)
        P = self._harmonic(Hb, V[:, :m_eff], V, k)
        Q, R = np.linalg.qr(Hb @ P)
        self.U = V[:, :m_eff] @ sl.solve_triangular(R, P.T, trans="T").T
