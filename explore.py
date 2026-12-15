"""
Extra tests built on ssa_gap_mosek.py (put both files in the same folder).

  python explore.py sphere  --s 0.6 --n 20 --seed 0          gap for random directions of the Bloch vector of rho_S
  python explore.py perturb --eps 0.02 0.05 0.1 0.2 --n 20    t* for small random perturbations of the EJM basis
  python explore.py basis   --seed 2 --index 58 --s 0 0.2 0.4 0.6
                                                             bounds vs s for basis number `index` of
                                                             `ssa_gap_mosek.py planA --seed <seed>`
"""
import argparse
import numpy as np
import ssa_gap_mosek as S
from ssa_gap_mosek import Builder, solve_fusion, trA, trB, ptB, I2, PHI


def povm_from_basis(psis):
    """M^x = Tr_A[Pi^x (1 (x) 1/2)] for a two-qubit basis (S = first factor)"""
    return [trB(np.outer(p, p.conj())) / 2 for p in psis]


def build_pQ_basis(rho, psis, ppt=False):
    """same SDP as ssa_gap_mosek.build_pQ, for an arbitrary two-qubit basis"""
    Pi = [np.outer(p, p.conj()) for p in psis]
    M = povm_from_basis(psis)
    b = Builder(); G = [b.var(4) for _ in range(4)]
    b.add_eq([(g, trB) for g in G], rho)
    b.add_eq([(g, trA) for g in G], I2 / 2)
    for x in range(4):
        b.add_eq([(g, (lambda P: (lambda X: np.trace(P @ X)))(Pi[x])) for g in G], np.real(np.trace(M[x] @ rho)))
    for g in G:
        b.add_lmi(g)
        if ppt: b.add_lmi(g, ptB)
    b.objective([(G[x], (lambda P: (lambda X: np.trace(P @ X)))(Pi[x])) for x in range(4)])
    return b


def build_pC_M(rho, M, ppt=True):
    """same SDP as ssa_gap_mosek.build_pC, for an arbitrary 4-outcome qubit POVM M"""
    MT = [m.T for m in M]
    b = Builder()
    T = [[b.var(4) for x in range(4)] for g in range(4)]; R = [b.var(2) for g in range(4)]
    for g in range(4):
        b.add_eq([(T[g][x], lambda X: X) for x in range(4)] + [(R[g], lambda X: -np.kron(X, I2))], np.zeros((4, 4)))
    b.add_eq([(R[g], lambda X: X) for g in range(4)], rho)
    for x in range(4):
        b.add_eq([(T[g][x], trA) for g in range(4)], MT[x])
        b.add_eq([(T[g][x], lambda X: np.trace(PHI @ X)) for g in range(4)], np.real(np.trace(M[x] @ rho)))
    for g in range(4):
        for x in range(4):
            b.add_lmi(T[g][x])
            if ppt: b.add_lmi(T[g][x], ptB)
    b.objective([(T[g][g], lambda X: np.trace(PHI @ X)) for g in range(4)])
    return b


def bounds(rho, psis):
    """(lower bound on pQ, lower bound on pC, upper bound on pC) for the basis psis"""
    M = povm_from_basis(psis)
    return (solve_fusion(build_pQ_basis(rho, psis), 'primal'),
            solve_fusion(build_pQ_basis(rho, psis, True), 'primal'),
            solve_fusion(build_pC_M(rho, M), 'dual'))


def perturbed(psis, eps, rng):
    """basis close to psis: columns of the unitary closest to V + eps G (G complex Gaussian)"""
    V = np.array(psis).T
    W = V + eps * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) / np.sqrt(2)
    u, _, vh = np.linalg.svd(W)
    U = u @ vh
    return [U[:, i] for i in range(4)]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['sphere', 'perturb', 'basis'])
    ap.add_argument('--s', type=float, nargs='*', default=[0.6])
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eps', type=float, nargs='*', default=[0.05])
    ap.add_argument('--index', type=int, default=0)
    a = ap.parse_args()

    if a.mode == 'sphere':
        rng = np.random.default_rng(a.seed)
        s = a.s[0]; psis = S.ejm(0.0); gaps = []
        print(f'EJM basis, s = {s}')
        print(f'{"n_x":>7} {"n_y":>7} {"n_z":>7} {"pQ >=":>9} {"pC <=":>9} {"gap":>9}')
        for k in range(a.n):
            n = rng.normal(size=3); n /= np.linalg.norm(n)
            q, _, cu = bounds(S.state(s, n), psis); gaps.append(q - cu)
            print(f'{n[0]:7.3f} {n[1]:7.3f} {n[2]:7.3f} {q:9.5f} {cu:9.5f} {q - cu:+9.5f}', flush=True)
        print(f'gap over {a.n} directions: min {min(gaps):+.5f}, max {max(gaps):+.5f}')

    if a.mode == 'perturb':
        rng = np.random.default_rng(a.seed)
        print(f't*(EJM) = {np.sqrt(8) / 3:.6f}')
        for eps in a.eps:
            ts = np.array([S.t_star(S.bloch_from_basis(perturbed(S.ejm(0.0), eps, rng))) for _ in range(a.n)])
            print(f'eps={eps:.3f}: t* min {ts.min():.6f}  mean {ts.mean():.6f}  max {ts.max():.6f}  '
                  f'gap in {(ts < 1 - 1e-6).sum()}/{a.n}', flush=True)

    if a.mode == 'basis':
        rng = np.random.default_rng(a.seed)
        for k in range(a.index + 1):
            U = S.haar_u(4, rng)
        psis = [U[:, i] for i in range(4)]
        r = S.bloch_from_basis(psis)
        print(f'basis {a.index} of seed {a.seed}: |r_x| = {np.round(np.linalg.norm(r, axis=1), 3)}, t* = {S.t_star(r):.6f}')
        print(f'{"s":>5} {"pQ >=":>9} {"pC >=":>9} {"pC <=":>9} {"gap":>9}')
        for s in a.s:
            q, cl, cu = bounds(S.state(s, [0, 0, 1]), psis)
            print(f'{s:5.2f} {q:9.5f} {cl:9.5f} {cu:9.5f} {q - cu:+9.5f}  {"certified" if q > cu + 1e-6 else ""}', flush=True)
