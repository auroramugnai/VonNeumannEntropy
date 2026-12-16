"""
Quantum vs classical guessing probability (Senno-Strohm-Acin model), solved with MOSEK Fusion.
No cvxpy needed.

Requirements: numpy, mosek (Fusion API) with a valid licence.

Usage
-----
  python ssa_gap_mosek.py check                       # compare with reference values
  python ssa_gap_mosek.py planB --dir z  --s 0 0.2 0.4 0.6 0.65 0.7 0.8 0.95
  python ssa_gap_mosek.py planB --dir m1 --s 0.2 0.4 0.6 0.8 0.95
  python ssa_gap_mosek.py relax --eta 0.5 0.8 0.8165 0.84 0.8660254
  python ssa_gap_mosek.py planA --n 40 --seed 7
  (add --log to any command to see the MOSEK log)

Quantities
----------
  pQ_fixed(rho, theta)            lower bound on p^Q: EJM dilation of SSA Eq.(13), ancilla marginal 1/2,
                                  optimisation over rho_SA and over Eve's decomposition gamma_x >= 0.
  pQ_fixed(rho, theta, ppt=True)  lower bound on p^C: same, with gamma_x PPT (= separable for 2x2).
  pC_upper(rho, eta)              upper bound on p^C: relaxation of SSA Eq.(5) with operators
                                  T_{g,x} = sum_{lambda: guess g} q phi (x) N^{x T}, required to be PPT.
                                  Returned value: MOSEK dual objective (a valid upper bound).
  t_star(r)                       critical visibility: largest t such that 1/4(1 + t r_x.sigma) is a
                                  convex combination of projective measurements (Oszmaniec et al. 2017).

How the complex SDP is passed to Fusion
---------------------------------------
Every Hermitian matrix variable X (n x n) is written as X = sum_i v_i B_i, with {B_i} an orthonormal basis
of Hermitian matrices and v_i real: all variables together form one real vector v. Linear constraints
become rows A v = b. A matrix inequality L(v) = R + iI >= 0 (n x n) is imposed with a real PSD variable
Z (2n x 2n) and the linear constraints
        (Z11 + Z22)/2 = R,        (Z21 - Z12)/2 = I        (Z11, Z12, ... are the n x n blocks of Z).
This is exact: if L >= 0 then Z = [[R, -I], [I, R]] works; conversely, with J = [[0, -1], [1, 0]],
(Z + J^T Z J)/2 = [[R, -I], [I, R]] >= 0, which is equivalent to L >= 0.
"""
import argparse
import sys
import numpy as np
from mosek.fusion import Model, Domain, Expr, ObjectiveSense

LOG = False

I2 = np.eye(2)
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.diag([1.0, -1.0]).astype(complex)
SIG = [SX, SY, SZ]
MH = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)   # tetrahedron
VPHI = np.array([1, 0, 0, 1.0])
PHI = np.outer(VPHI, VPHI)                                                          # |Phi><Phi|, |Phi> = |00>+|11>


# ---------------------------------------------------------------- data
def ket(m):
    th = np.arccos(np.clip(m[2], -1, 1)); ph = np.arctan2(m[1], m[0])
    return np.array([np.cos(th / 2), np.exp(1j * ph) * np.sin(th / 2)])

def ejm(theta):
    """entangled basis of SSA Eq. (13); system S is the first tensor factor"""
    a = (np.sqrt(3) + np.exp(1j * theta)) / (2 * np.sqrt(2))
    c = (np.sqrt(3) - np.exp(1j * theta)) / (2 * np.sqrt(2))
    return [a * np.kron(ket(m), ket(-m)) + c * np.kron(ket(-m), ket(m)) for m in MH]

def tetra(eta):
    return [(I2 + eta * sum(m[i] * SIG[i] for i in range(3))) / 4 for m in MH]

def state(s, n):
    n = np.asarray(n, float); n = n / np.linalg.norm(n)
    return (I2 + s * sum(n[i] * SIG[i] for i in range(3))) / 2

def ptB(X):   # partial transpose on the second qubit of a 4x4 matrix
    return X.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)

def trA(X):   # trace out the first qubit (S)
    return np.einsum('ijik->jk', X.reshape(2, 2, 2, 2))

def trB(X):   # trace out the second qubit
    return np.einsum('ijkj->ik', X.reshape(2, 2, 2, 2))


# ---------------------------------------------------------------- problem builder (real coordinates)
def herm_basis(n):
    B = []
    for i in range(n):
        E = np.zeros((n, n), complex); E[i, i] = 1; B.append(E)
    for i in range(n):
        for j in range(i + 1, n):
            E = np.zeros((n, n), complex); E[i, j] = E[j, i] = 1 / np.sqrt(2); B.append(E)
            E = np.zeros((n, n), complex); E[i, j] = -1j / np.sqrt(2); E[j, i] = 1j / np.sqrt(2); B.append(E)
    return B

class Builder:
    """maximise c.v  s.t.  A v = b,  C0 + sum_k v_k F_k >= 0 (one entry of self.lmis per matrix inequality)"""
    def __init__(self):
        self.blocks = []; self.nv = 0; self.rows = []; self.rhs = []; self.lmis = []; self.c = None

    def var(self, n):
        """new n x n Hermitian matrix variable; returns its label"""
        self.blocks.append((n, self.nv)); self.nv += n * n; return len(self.blocks) - 1

    def basis(self, k):
        n, off = self.blocks[k]; return herm_basis(n), list(range(off, off + n * n))

    def herm(self, k, v):
        """the Hermitian matrix X_k for the real vector v"""
        B, idx = self.basis(k); return sum(v[i] * bi for bi, i in zip(B, idx))

    def vec(self, k, X):
        """real vector (zero outside the block of X_k) representing the Hermitian matrix X as X_k"""
        B, idx = self.basis(k); v = np.zeros(self.nv)
        with np.errstate(all='ignore'):
            for bi, i in zip(B, idx): v[i] = np.real(np.trace(bi.conj().T @ X))
        assert np.all(np.isfinite(v)), 'non-finite entry in Builder.vec'
        return v

    def add_eq(self, terms, target):
        """terms: list of (label k, linear map f); imposes sum_k f(X_k) = target (Hermitian matrix or real scalar)"""
        target = np.atleast_2d(np.asarray(target, complex))
        outB = herm_basis(target.shape[0]) if target.shape[0] > 1 else [np.array([[1.0]])]
        # np.errstate: numpy on macOS (Accelerate) can emit spurious warnings in matmul; finiteness is checked
        with np.errstate(all='ignore'):
            for E in outB:
                row = np.zeros(self.nv)
                for k, f in terms:
                    B, idx = self.basis(k)
                    for bi, i in zip(B, idx):
                        row[i] += np.real(np.trace(E.conj().T @ np.atleast_2d(f(bi))))
                rhs = np.real(np.trace(E.conj().T @ target))
                assert np.all(np.isfinite(row)) and np.isfinite(rhs), 'non-finite entry in Builder.add_eq'
                self.rows.append(row); self.rhs.append(rhs)

    def add_lmi(self, k, f=lambda X: X):
        """imposes f(X_k) >= 0, f linear"""
        B, idx = self.basis(k)
        mats = [np.atleast_2d(f(b)) for b in B]
        self.lmis.append((np.zeros_like(mats[0]), (idx, mats)))

    def objective(self, terms):
        c = np.zeros(self.nv)
        for k, f in terms:
            B, idx = self.basis(k)
            for bi, i in zip(B, idx): c[i] += np.real(f(bi))
        self.c = c


def solve_fusion(b, value='primal', return_v=False):
    """solve the Builder problem with MOSEK Fusion; value = 'primal' or 'dual' objective.
    With return_v=True also returns the optimal real vector v (use Builder.herm to rebuild the matrices)."""
    with Model('ssa') as M:
        v = M.variable(b.nv, Domain.unbounded())
        for row, rhs in zip(b.rows, b.rhs):                                   # A v = b
            M.constraint(Expr.dot(row.tolist(), v), Domain.equalsTo(float(rhs)))
        for C0, (idx, mats) in b.lmis:                                        # L(v) >= 0
            n = C0.shape[0]
            Z = M.variable(Domain.inPSDCone(2 * n))
            for i in range(n):
                for j in range(i + 1):
                    re = np.zeros(b.nv); im = np.zeros(b.nv)
                    for k, F in zip(idx, mats):
                        re[k] += F[i, j].real; im[k] += F[i, j].imag
                    # (Z11 + Z22)/2 = Re L
                    zr = Expr.mul(0.5, Expr.add(Z.index(i, j), Z.index(n + i, n + j)))
                    M.constraint(Expr.sub(zr, Expr.dot(re.tolist(), v)), Domain.equalsTo(float(C0[i, j].real)))
                    if i != j:
                        # (Z21 - Z12)/2 = Im L
                        zi = Expr.mul(0.5, Expr.sub(Z.index(n + i, j), Z.index(i, n + j)))
                        M.constraint(Expr.sub(zi, Expr.dot(im.tolist(), v)), Domain.equalsTo(float(C0[i, j].imag)))
        M.objective(ObjectiveSense.Maximize, Expr.dot(b.c.tolist(), v))
        if LOG:
            M.setLogHandler(sys.stdout)
        M.solve()
        val = M.primalObjValue() if value == 'primal' else M.dualObjValue()
        return (val, np.array(v.level())) if return_v else val


# ---------------------------------------------------------------- lower bounds (fixed EJM dilation)
def build_pQ(rho, theta, ppt=False):
    Pi = [np.outer(p, p.conj()) for p in ejm(theta)]
    M = tetra(np.sqrt(3) / 2 * np.cos(theta))
    b = Builder(); G = [b.var(4) for _ in range(4)]                       # gamma_x, rho_SA = sum_x gamma_x
    b.add_eq([(g, trB) for g in G], rho)                                  # Tr_A rho_SA = rho_S
    b.add_eq([(g, trA) for g in G], I2 / 2)                               # Tr_S rho_SA = 1/2 (calibration of EJM)
    for x in range(4):                                                    # statistics
        b.add_eq([(g, (lambda P: (lambda X: np.trace(P @ X)))(Pi[x])) for g in G], np.real(np.trace(M[x] @ rho)))
    for g in G:
        b.add_lmi(g)
        if ppt: b.add_lmi(g, ptB)
    b.objective([(G[x], (lambda P: (lambda X: np.trace(P @ X)))(Pi[x])) for x in range(4)])
    b.hint = sum(b.vec(g, np.kron(rho, I2 / 2) / 4) for g in G)      # strictly feasible point (tests only)
    return b

def pQ_fixed(rho, theta, ppt=False):
    return solve_fusion(build_pQ(rho, theta, ppt), 'primal')


# ---------------------------------------------------------------- upper bound on p^C
def build_pC(rho, eta, ppt=True):
    M = tetra(eta); MT = [m.T for m in M]
    b = Builder()
    T = [[b.var(4) for x in range(4)] for g in range(4)]; R = [b.var(2) for g in range(4)]
    for g in range(4):                                                    # (b) sum_x T_gx = R_g (x) 1
        b.add_eq([(T[g][x], lambda X: X) for x in range(4)] + [(R[g], lambda X: -np.kron(X, I2))], np.zeros((4, 4)))
    b.add_eq([(R[g], lambda X: X) for g in range(4)], rho)                # (c) sum_g R_g = rho
    for x in range(4):
        b.add_eq([(T[g][x], trA) for g in range(4)], MT[x])               # (d) sum_g Tr_S T_gx = M^{xT}
        b.add_eq([(T[g][x], lambda X: np.trace(PHI @ X)) for g in range(4)], np.real(np.trace(M[x] @ rho)))  # (e)
    for g in range(4):
        for x in range(4):
            b.add_lmi(T[g][x])
            if ppt: b.add_lmi(T[g][x], ptB)                               # (a) PPT = SEP for 2x2
    b.objective([(T[g][g], lambda X: np.trace(PHI @ X)) for g in range(4)])
    b.hint = (sum(b.vec(R[g], rho / 4) for g in range(4))                # strictly feasible point (tests only)
              + sum(b.vec(T[g][x], np.kron(rho / 4, MT[x])) for g in range(4) for x in range(4)))
    return b

def pC_upper(rho, eta, ppt=True):
    return solve_fusion(build_pC(rho, eta, ppt), 'dual')


# ---------------------------------------------------------------- plan A
PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]

def bloch_from_basis(psis):
    r = []
    for p in psis:
        Rs = trB(np.outer(p, p.conj()))
        r.append(np.real([np.trace(Rs @ s) for s in SIG]))
    return np.array(r)

def build_tstar(r):
    M = [(I2 + sum(r[x][i] * SIG[i] for i in range(3))) / 4 for x in range(4)]
    b = Builder()
    T = b.var(1); Np = {pr: b.var(2) for pr in PAIRS}; P = {pr: b.var(1) for pr in PAIRS}
    for x in range(4):        # t (M_x - 1/4) + 1/4 = sum_{pairs containing x} (N+ or p 1 - N+)
        terms = [(T, (lambda Mx: (lambda X: -X[0, 0] * (Mx - I2 / 4)))(M[x]))]
        for (i, j) in PAIRS:
            if i == x: terms.append((Np[(i, j)], lambda X: X))
            if j == x:
                terms.append((Np[(i, j)], lambda X: -X))
                terms.append((P[(i, j)], lambda X: X[0, 0] * I2))
        b.add_eq(terms, I2 / 4)
    for pr in PAIRS:          # N+ >= 0, p 1 - N+ >= 0
        b.add_lmi(Np[pr])
        Bn, idn = b.basis(Np[pr]); Bp, idp = b.basis(P[pr])
        b.lmis.append((np.zeros((2, 2), complex), (idn + idp, [-m for m in Bn] + [m[0, 0] * I2 for m in Bp])))
    Bt, idt = b.basis(T)      # 1 - t >= 0
    b.lmis.append((np.eye(1, dtype=complex), (idt, [-m for m in Bt])))
    b.objective([(T, lambda X: np.real(X[0, 0]))])
    return b

def t_star(r):
    return solve_fusion(build_tstar(r), 'primal')

def haar_u(n, rng):
    z = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2)
    q, rr = np.linalg.qr(z); return q * (np.diag(rr) / abs(np.diag(rr)))


# ---------------------------------------------------------------- command line
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['check', 'planB', 'relax', 'planA'])
    ap.add_argument('--dir', default='z', choices=['z', 'm1'])
    ap.add_argument('--s', type=float, nargs='*', default=[0.0])
    ap.add_argument('--eta', type=float, nargs='*', default=[np.sqrt(3) / 2])
    ap.add_argument('--theta', type=float, default=0.0)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--log', action='store_true')
    a = ap.parse_args()
    LOG = a.log

    if a.mode == 'check':
        rho = state(0.0, [0, 0, 1])
        print('expected: pQ>=1.00000, 0.93301 <= pC <= 0.93934, t*=0.942809')
        print(f'MOSEK:    pQ>={pQ_fixed(rho, 0.0):.5f}, {pQ_fixed(rho, 0.0, True):.5f} <= pC <= {pC_upper(rho, np.sqrt(3) / 2):.5f}, '
              f't*={t_star(bloch_from_basis(ejm(0.0))):.6f}')

    if a.mode == 'planB':
        n = {'z': [0, 0, 1], 'm1': MH[0]}[a.dir]
        eta = np.sqrt(3) / 2 * np.cos(a.theta)
        print(f'{"s":>5} {"pQ >=":>9} {"pC >=":>9} {"pC <=":>9} {"gap":>9}')
        for s in a.s:
            rho = state(s, n)
            q = pQ_fixed(rho, a.theta); cl = pQ_fixed(rho, a.theta, True); cu = pC_upper(rho, eta)
            print(f'{s:5.2f} {q:9.5f} {cl:9.5f} {cu:9.5f} {q - cu:+9.5f}  {"certified" if q > cu + 1e-6 else ""}', flush=True)

    if a.mode == 'relax':
        for eta in a.eta:
            print(f'eta={eta:.4f}  PPT upper bound on pC = {pC_upper(I2 / 2, eta):.6f}   '
                  f'witness 2-sqrt(3/2)eta = {min(1, 2 - np.sqrt(1.5) * eta):.6f}', flush=True)

    if a.mode == 'planA':
        rng = np.random.default_rng(a.seed)
        ngap = 0
        for k in range(a.n):
            U = haar_u(4, rng); r = bloch_from_basis([U[:, i] for i in range(4)])
            ts = t_star(r); ngap += ts < 1 - 1e-6
            print(f'{k:3d} |r_x|={np.round(np.linalg.norm(r, axis=1), 3)}  t*={ts:.6f}  {"gap" if ts < 1 - 1e-6 else ""}', flush=True)
        print(f'bases with a gap: {ngap}/{a.n}')
