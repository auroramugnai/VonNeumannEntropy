"""
Extra tests built on ssa_gap_mosek.py (put both files in the same folder).

  python explore.py sphere  --s 0.6 --n 20 --seed 0          gap for random directions of the Bloch vector of rho_S
  python explore.py perturb --eps 0.02 0.05 0.1 0.2 --n 20    t* for small random perturbations of the EJM basis
  python explore.py basis   --seed 2 --index 58 --s 0 0.2 0.4 0.6
                                                             bounds vs s for basis number `index` of
                                                             `ssa_gap_mosek.py planA --seed <seed>`
  python explore.py etac    --eta 0.890 0.892 ... --detail 0.88 0.92
                                                             where the upper bound on pC leaves the witness
                                                             bound; --detail prints the optimal T_{g,x}
  python explore.py vertex  --s 0.6                          gap along +m_x, -m_x and z
  python explore.py measdec --s 0.6 0.8 1                    lower bound on pC with Eve decomposing only the
                                                             measurement (exact pC = pQ for s = 1)
  python explore.py seesaw  --s 0.6 0.7 0.8 --iters 10       lower bound on pQ optimising also the measurement
                                                             of S and ancilla (seesaw, starting from the EJM)
"""
import argparse
import numpy as np
import ssa_gap_mosek as S
from ssa_gap_mosek import Builder, solve_fusion, trA, trB, ptB, I2, PHI, MH

SOLVE = solve_fusion          # replaced only in the tests


def tr_with(P):
    """the linear map X -> Tr[P X]"""
    return lambda X: np.trace(P @ X)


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
    b.hint = sum(b.vec(g, np.kron(rho, I2 / 2) / 4) for g in G)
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
    b.hint = (sum(b.vec(R[g], rho / 4) for g in range(4))
              + sum(b.vec(T[g][x], np.kron(rho / 4, MT[x])) for g in range(4) for x in range(4)))
    b.T, b.R = T, R
    return b


# ---------------------------------------------------------------- check 1: where the relaxation leaves the witness bound
def tetra_rho_half(eta):
    return build_pC_M(I2 / 2, S.tetra(eta))

def detail_T(eta):
    """optimal T_{g,x} of the relaxation at rho_S = 1/2 (one optimal point; it need not be unique)"""
    b = tetra_rho_half(eta)
    val, v = SOLVE(b, 'primal', return_v=True)
    print(f'eta = {eta}: value {val:.6f}, witness {min(1, 2 - np.sqrt(1.5) * eta):.6f}')
    print('  g  weight  |bloch(rho_g)|   Tr T_gx (x=1..4)                rank T_gx      rank T_gx^Gamma')
    for g in range(4):
        rg = b.herm(b.R[g], v); w = np.real(np.trace(rg))
        bl = np.linalg.norm([np.real(np.trace(rg @ sg)) for sg in S.SIG]) / w if w > 1e-9 else 0
        Ts = [b.herm(b.T[g][x], v) for x in range(4)]
        trs = [np.real(np.trace(T)) for T in Ts]
        rk = [int((np.linalg.eigvalsh(T) > 1e-6).sum()) for T in Ts]
        rkg = [int((np.linalg.eigvalsh(ptB(T)) > 1e-6).sum()) for T in Ts]
        print(f'  {g + 1}  {w:6.4f}  {bl:8.4f}       {np.round(trs, 4)}   {rk}   {rkg}')
    classical_from_T(b, v, I2 / 2, S.tetra(eta))


def classical_from_T(b, v, rho, M):
    """If every rho_g is pure, read off the classical strategy (state phi_g, POVM N_g^x = (Tr_S T_gx)^T / w_g,
    guess g) and check it against the constraints of the classical model. If it is valid, the value of the
    relaxation is attained by a classical strategy, i.e. it equals pC."""
    w, phi, N = [], [], []
    for g in range(4):
        rg = b.herm(b.R[g], v); wg = np.real(np.trace(rg))
        if wg < 1e-9:
            continue
        ev, U = np.linalg.eigh(rg / wg)
        if ev[0] > 1e-4:
            print('  rho_g not pure: no classical strategy can be read off directly')
            return
        w.append(wg); phi.append(U[:, -1])
        N.append([trA(b.herm(b.T[g][x], v)).T / wg for x in range(4)])
    G = range(len(w))
    viol = [np.abs(sum(w[g] * np.outer(phi[g], phi[g].conj()) for g in G) - rho).max()]
    viol += [np.abs(sum(N[g]) - I2).max() for g in G]
    viol += [np.abs(sum(w[g] * N[g][x] for g in G) - M[x]).max() for x in range(4)]
    viol += [abs(sum(w[g] * phi[g].conj() @ N[g][x] @ phi[g] for g in G) - np.trace(M[x] @ rho)) for x in range(4)]
    mineig = min(np.linalg.eigvalsh((n + n.conj().T) / 2).min() for g in G for n in N[g])
    p = np.real(sum(w[g] * phi[g].conj() @ N[g][g] @ phi[g] for g in G))
    print(f'  classical strategy read off from T: guessing probability {p:.6f}, '
          f'max violation {max(viol):.1e}, min eigenvalue of N {mineig:.1e}')


# ---------------------------------------------------------------- check 3a: Eve decomposes only the measurement
def build_measdec(rho, M):
    """max sum_g Tr[rho K_g^g]  s.t.  K_g^x >= 0, sum_g K_g^x = M^x, sum_x K_g^x = c_g 1.
    Lower bound on pC for any rho; equal to pC (= pQ) for a pure rho."""
    b = Builder()
    K = [[b.var(2) for x in range(4)] for g in range(4)]; c = [b.var(1) for g in range(4)]
    for x in range(4):
        b.add_eq([(K[g][x], lambda X: X) for g in range(4)], M[x])
    for g in range(4):
        b.add_eq([(K[g][x], lambda X: X) for x in range(4)] + [(c[g], lambda X: -X[0, 0] * I2)], np.zeros((2, 2)))
    for g in range(4):
        for x in range(4):
            b.add_lmi(K[g][x])
    b.objective([(K[g][g], tr_with(rho)) for g in range(4)])
    b.hint = (sum(b.vec(K[g][x], M[x] / 4) for g in range(4) for x in range(4))
              + sum(b.vec(c[g], np.array([[0.25]])) for g in range(4)))
    b.K = K
    return b


# ---------------------------------------------------------------- check 3b: seesaw over the implementation
# Ancilla A = A1 (+) A2 with dim A1 = 2 (EJM block) and dim A2 = 4 (one level per guess of the
# measurement-decomposition strategy), so dA = 6. S is the first tensor factor of S (x) A.
DA = 6

def ptr_S(X, dA=DA):
    """trace out S: (2 dA x 2 dA) -> (dA x dA)"""
    return np.einsum('sasb->ab', X.reshape(2, dA, 2, dA))

def ptr_A(X, dA=DA):
    """trace out A: (2 dA x 2 dA) -> (2 x 2)"""
    return np.einsum('sata->st', X.reshape(2, dA, 2, dA))

def start_implementation(rho, theta, lam=0.5):
    """POVM {Pi^x} on S (x) A and ancilla state sigma with Tr_A[Pi^x (1 (x) sigma)] = M^x, mixing
    the EJM implementation (weight lam) and the optimal measurement decomposition (weight 1 - lam)"""
    M = S.tetra(np.sqrt(3) / 2 * np.cos(theta))
    b = build_measdec(rho, M); _, v = SOLVE(b, 'primal', return_v=True)
    K = [[b.herm(b.K[g][x], v) for x in range(4)] for g in range(4)]
    c = [max(np.real(np.trace(sum(K[g]))) / 2, 1e-9) for g in range(4)]
    Phi = [np.outer(p, p.conj()).reshape(2, 2, 2, 2) for p in S.ejm(theta)]
    Pi = []
    for x in range(4):
        P = np.zeros((2, DA, 2, DA), complex)
        P[:, :2, :, :2] = Phi[x]
        for g in range(4):
            P[:, 2 + g, :, 2 + g] = K[g][x] / c[g]
        Pi.append(P.reshape(2 * DA, 2 * DA))
    Pi = [(P + P.conj().T) / 2 for P in Pi]
    sigma = np.zeros((DA, DA), complex); sigma[:2, :2] = lam * I2 / 2
    for g in range(4):
        sigma[2 + g, 2 + g] = (1 - lam) * c[g]
    sigma /= np.trace(sigma)
    return Pi, sigma, M

def build_step_state(rho, Pi, M, sigma, fix_sigma=False):
    """given the POVM {Pi^x} on S (x) A: optimise gamma_x >= 0, rho_SA = sum_x gamma_x, with
    Tr_A rho_SA = rho_S, the statistics, and either the calibration Tr_A[Pi^x (1 (x) Tr_S rho_SA)] = M^x
    (ancilla state free) or, with fix_sigma=True, Tr_S rho_SA = sigma (sigma already calibrated for Pi)"""
    n = 2 * DA
    b = Builder(); G = [b.var(n) for _ in range(4)]
    b.add_eq([(g, ptr_A) for g in G], rho)
    if fix_sigma:
        b.add_eq([(g, ptr_S) for g in G], sigma)
    # calibration and statistics only for x = 1, 2, 3: for the last outcome they follow from sum_x Pi^x = 1 and
    # Tr rho_SA = 1. Imposing them too makes the system inconsistent when sum_x Pi^x = 1 holds only up to the
    # accuracy of the previous step, and the solver then reports the problem as infeasible.
    for x in range(3):
        if not fix_sigma:
            b.add_eq([(g, (lambda P: (lambda X: ptr_A(P @ np.kron(I2, ptr_S(X)))))(Pi[x])) for g in G], M[x])
        b.add_eq([(g, tr_with(Pi[x])) for g in G], np.real(np.trace(M[x] @ rho)))
    for g in G:
        b.add_lmi(g)
    b.objective([(G[x], tr_with(Pi[x])) for x in range(4)])
    b.hint = sum(b.vec(g, np.kron(rho, sigma) / 4) for g in G)
    b.G = G
    return b

def build_step_meas(rho_SA, gam, M, Pi_old, eps=0.1):
    """given rho_SA and gamma_x: optimise the POVM {Pi^x} on S (x) A with calibration and statistics"""
    n = 2 * DA
    sigma = ptr_S(rho_SA); rho = ptr_A(rho_SA)
    b = Builder(); P = [b.var(n) for _ in range(4)]
    b.add_eq([(p, lambda X: X) for p in P], np.eye(n))
    # last outcome: calibration and statistics follow from sum_x Pi^x = 1 (see build_step_state)
    for x in range(3):
        b.add_eq([(P[x], lambda X: ptr_A(X @ np.kron(I2, sigma)))], M[x])
        b.add_eq([(P[x], tr_with(rho_SA))], np.real(np.trace(M[x] @ rho)))
    for p in P:
        b.add_lmi(p)
    b.objective([(P[x], tr_with(gam[x])) for x in range(4)])
    b.hint = sum(b.vec(P[x], (1 - eps) * Pi_old[x] + eps * np.kron(M[x], np.eye(DA))) for x in range(4))
    b.P = P
    return b

def seesaw(rho, iters=10, theta=0.0, verbose=True):
    """lower bound on pQ: alternate optimisation over (rho_SA, gamma_x) and over the POVM {Pi^x}.
    Every value is the guessing probability of an explicit quantum strategy; the best one is checked
    independently at the end. If a step fails numerically, the seesaw stops and keeps the best strategy."""
    Pi, sigma, M = start_implementation(rho, theta)
    best, best_strategy, fails = 0, None, 0
    for it in range(iters):
        b = None
        for fix in (False, True):            # calibration with free ancilla state; if it fails, fixed state
            try:
                b = build_step_state(rho, Pi, M, sigma, fix_sigma=fix)
                val_a, v = SOLVE(b, 'primal', return_v=True)
                break
            except Exception as e:
                if verbose:
                    print(f'   iteration {it + 1}: state step failed ({"fixed" if fix else "free"} ancilla state): '
                          f'{str(e)[:80]}', flush=True)
                b = None
        if b is None:
            break
        gam = [b.herm(g, v) for g in b.G]; rho_SA = sum(gam); sigma = ptr_S(rho_SA)
        try:
            b = build_step_meas(rho_SA, gam, M, Pi)
            val_b, v = SOLVE(b, 'primal', return_v=True)
        except Exception as e:
            # move the measurement towards the interior: (1 - eps) Pi + eps M (x) 1 still implements M^x
            # for any ancilla state and keeps the statistics, so the strategy stays feasible
            fails += 1
            if verbose:
                print(f'   iteration {it + 1}: measurement step failed ({str(e)[:60]}); '
                      f'mixing the measurement with M (x) 1 and continuing', flush=True)
            if fails > 3:
                break
            Pi = [(1 - 0.05) * P + 0.05 * np.kron(M[x], np.eye(DA)) for x, P in enumerate(Pi)]
            continue
        fails = 0
        Pi = [b.herm(p, v) for p in b.P]
        if val_b > best:
            best, best_strategy = val_b, (Pi, gam)
        if verbose:
            print(f'   iteration {it + 1}: {val_a:.6f} -> {val_b:.6f}', flush=True)
    if best_strategy is None:
        return 0.0
    p = check_strategy(rho, M, *best_strategy, verbose=verbose)
    return p

def check_strategy(rho, M, Pi, gam, verbose=True, tol=1e-7):
    """independent check that (Pi, gamma) is a valid quantum strategy; returns its guessing probability,
    or 0 if a constraint is violated by more than tol"""
    rho_SA = sum(gam); sigma = ptr_S(rho_SA)
    viol = [np.abs(ptr_A(rho_SA) - rho).max(), np.abs(sum(Pi) - np.eye(2 * DA)).max()]
    for x in range(4):
        viol.append(np.abs(ptr_A(Pi[x] @ np.kron(I2, sigma)) - M[x]).max())
        viol.append(abs(np.trace(Pi[x] @ rho_SA) - np.trace(M[x] @ rho)))
    mineig = min(min(np.linalg.eigvalsh((G + G.conj().T) / 2).min() for G in gam),
                 min(np.linalg.eigvalsh((P + P.conj().T) / 2).min() for P in Pi))
    p = np.real(sum(np.trace(Pi[x] @ gam[x]) for x in range(4)))
    ok = max(viol) < tol and mineig > -tol
    if verbose:
        print(f'   check of the best strategy: guessing probability {p:.6f}, max equality violation '
              f'{max(viol):.1e}, min eigenvalue {mineig:.1e}  {"OK" if ok else "NOT VALID"}')
    return p if ok else 0.0

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['sphere', 'perturb', 'basis', 'etac', 'vertex', 'measdec', 'seesaw'])
    ap.add_argument('--s', type=float, nargs='*', default=[0.6])
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eps', type=float, nargs='*', default=[0.05])
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--eta', type=float, nargs='*', default=[0.890, 0.892, 0.894, 0.896, 0.898, 0.900])
    ap.add_argument('--detail', type=float, nargs='*', default=[])
    ap.add_argument('--iters', type=int, default=10)
    ap.add_argument('--theta', type=float, default=0.0)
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

    if a.mode == 'etac':
        print(f'{"eta":>7} {"pC <=":>10} {"witness":>10} {"difference":>11}')
        for eta in a.eta:
            u = SOLVE(tetra_rho_half(eta), 'dual'); w = min(1, 2 - np.sqrt(1.5) * eta)
            print(f'{eta:7.4f} {u:10.6f} {w:10.6f} {u - w:+11.6f}', flush=True)
        for eta in a.detail:
            detail_T(eta)

    if a.mode == 'vertex':
        s = a.s[0]; eta = np.sqrt(3) / 2
        dirs = [('+m%d' % (x + 1), MH[x]) for x in range(4)] + [('-m%d' % (x + 1), -MH[x]) for x in range(4)]
        dirs += [('z', np.array([0, 0, 1.0]))]
        print(f'EJM basis, s = {s}')
        print(f'{"dir":>5} {"max_x n.m_x":>12} {"pQ >=":>9} {"pC <=":>9} {"gap":>9}')
        for name, n in dirs:
            rho = S.state(s, n)
            q = SOLVE(S.build_pQ(rho, 0.0), 'primal'); u = SOLVE(S.build_pC(rho, eta), 'dual')
            print(f'{name:>5} {max(MH @ n):12.4f} {q:9.5f} {u:9.5f} {q - u:+9.5f}', flush=True)

    if a.mode == 'measdec':
        eta = np.sqrt(3) / 2 * np.cos(a.theta)
        print(f'{"s":>5} {"pQ >= (EJM)":>12} {"pC >= (EJM)":>12} {"pC >= (meas)":>13} {"pC <=":>9}')
        for s in a.s:
            rho = S.state(s, [0, 0, 1])
            q = SOLVE(S.build_pQ(rho, a.theta), 'primal'); cl = SOLVE(S.build_pQ(rho, a.theta, True), 'primal')
            md = SOLVE(build_measdec(rho, S.tetra(eta)), 'primal'); u = SOLVE(S.build_pC(rho, eta), 'dual')
            print(f'{s:5.2f} {q:12.5f} {cl:12.5f} {md:13.5f} {u:9.5f}', flush=True)

    if a.mode == 'seesaw':
        eta = np.sqrt(3) / 2 * np.cos(a.theta)
        for s in a.s:
            rho = S.state(s, [0, 0, 1])
            print(f's = {s}: EJM value {SOLVE(S.build_pQ(rho, a.theta), "primal"):.6f}')
            best = seesaw(rho, a.iters, a.theta)
            u = SOLVE(S.build_pC(rho, eta), 'dual')
            print(f's = {s}: pQ >= {best:.6f}   pC <= {u:.6f}   gap {best - u:+.6f}  '
                  f'{"certified" if best > u + 1e-6 else ""}', flush=True)
