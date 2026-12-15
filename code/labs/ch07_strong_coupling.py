"""Lab 07 - Strong-coupling expansion: Hubbard -> Heisenberg, ring exchange, t-J.

Run from the repository root:

    python3 code/labs/ch07_strong_coupling.py

What it does
------------
1. Hubbard dimer: exact singlet-triplet splitting versus 4t^2/U and
   4t^2/U - 16t^4/U^3.
2. Rings of L = 6 and 8 sites at half filling: the full low-energy (spin)
   spectrum of the Hubbard model is compared with (a) the nearest-neighbour
   Heisenberg model J = 4t^2/U and (b) the fourth-order J1-J2 model
   J1 = 4t^2/U - 16t^4/U^3, J2 = 4t^4/U^3.  The error must fall as U^-3 for
   (a) and U^-5 for (b).
3. Four-site plaquette: the exact effective spin Hamiltonian (des Cloizeaux /
   all-orders Schrieffer-Wolff) is built from the Hubbard eigenvectors and
   decomposed into J1 S_i.S_j (sides), J2 (diagonals) and the ring operator
   R = (S1.S2)(S3.S4) + (S1.S4)(S2.S3) - (S1.S3)(S2.S4).
   The coefficients converge to J1 = 4t^2/U - 20t^4/U^3, J2 = 4t^4/U^3 and
   K = 80t^4/U^3.
4. One hole on the 10-site (sqrt10 x sqrt10) square cluster: Hubbard versus
   the t-J model with and without the three-site (correlated-hopping) terms,
   all built inside the same Fock space as
       H_eff = P T P - (1/U) sum_bonds P T_b Q T_b P   (t-J)
       H_eff = P T P - (1/U) P T Q T P                 (t-J + three-site).
5. Moriya's mechanism on a dimer with spin-dependent hopping
   t 1 + i lambda.sigma: the exact effective spin Hamiltonian gives
   J = 4(t^2 - lambda^2)/U, D = 8 t lambda/U, Gamma_ab = 8 lambda_a lambda_b/U.
6. Kagome test bed: the spin-1/2 kagome Heisenberg antiferromagnet with the
   out-of-plane Dzyaloshinskii-Moriya term of herbertsmithite,
       H = J sum S_i.S_j + D_z sum (S_i x S_j)_z     (i -> j anticlockwise),
   on the 12-site and 18-site periodic clusters: ground-state energy,
   uniform vector chirality and the Sz = 1 gap versus D_z / J.
7. Goodenough-Kanamori rules from a cation-anion-cation cluster (hole
   language, one hole per metal ion): 180 degree bond (one ligand p orbital)
   gives J = (4t^4/Delta^2)[1/U_d + 2/(2Delta+U_p)] > 0 (antiferro);
   90 degree bond (two orthogonal p orbitals with Hund coupling J_H)
   gives J = -(4t^4/Delta^2) 2J_H/((2Delta+U_p')^2 - J_H^2) < 0 (ferro).
"""
import os

# Small dense LAPACK calls are much faster single-threaded on many machines.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import itertools  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
from scipy.linalg import eigh_tridiagonal  # noqa: E402

from scslib import lattices, fock, greens  # noqa: E402,F401
from scslib.plotting import savefig, bandplot, plt  # noqa: E402,F401

T_START = time.time()


# ------------------------------------------- Fock-space builder (as in Lab 06)
def spinless_states(N, n):
    """Sorted integer bit-strings with n of N modes occupied."""
    return np.array(sorted(sum(1 << m for m in c)
                           for c in itertools.combinations(range(N), n)),
                    dtype=np.int64)


def popcount(x):
    """Vectorised popcount for int64 arrays."""
    x = np.array(x, dtype=np.int64)
    c = np.zeros_like(x)
    while np.any(x):
        c += x & 1
        x >>= 1
    return c


def spinless_hop(T, states):
    """Sparse matrix of sum_{i != j} T_ij c^dag_i c_j for spinless fermions.

    Jordan-Wigner sign: moving a fermion from j to i passes the occupied modes
    strictly between i and j, giving (-1)^(number of them)."""
    N = T.shape[0]
    dim = len(states)
    rows, cols, vals = [], [], []
    for i in range(N):
        for j in range(N):
            if i == j or T[i, j] == 0:
                continue
            m = (((states >> j) & 1) == 1) & (((states >> i) & 1) == 0)
            if not np.any(m):
                continue
            s = states[m]
            lo, hi = min(i, j), max(i, j)
            between = ((1 << hi) - 1) & ~((1 << (lo + 1)) - 1)
            sgn = 1 - 2 * (popcount(s & between) % 2)
            s2 = (s ^ (1 << j)) | (1 << i)
            rows.append(np.searchsorted(states, s2))
            cols.append(np.nonzero(m)[0])
            vals.append(sgn * T[i, j])
    if not rows:
        return sp.csr_matrix((dim, dim))
    return sp.csr_matrix((np.concatenate(vals),
                          (np.concatenate(rows), np.concatenate(cols))),
                         shape=(dim, dim))


def hubbard(T, U, nup, ndn):
    """Hubbard Hamiltonian in the (nup, ndn) sector, same basis ordering as
    scslib.fock.spinful_basis (down configuration = slow index).

    Because all up modes precede all down modes in the Jordan-Wigner order,
    a down-spin hop passes all up electrons twice (sign +1), so the hopping
    part is a plain Kronecker sum of two spinless problems."""
    N = T.shape[0]
    su, sd = spinless_states(N, nup), spinless_states(N, ndn)
    Tu, Td = spinless_hop(T, su), spinless_hop(T, sd)
    Uv = np.full(N, U, float) if np.isscalar(U) else np.asarray(U, float)
    ou = (su[:, None] >> np.arange(N)) & 1
    od = (sd[:, None] >> np.arange(N)) & 1
    diag = (od[:, None, :] * ou[None, :, :] * Uv).sum(-1)
    diag = diag + (od @ np.diag(T).real)[:, None] + (ou @ np.diag(T).real)[None, :]
    H = (sp.kron(sp.identity(len(sd)), Tu) + sp.kron(Td, sp.identity(len(su)))
         + sp.diags(diag.ravel()))
    return H.tocsr()


def e0(H, k=1, tol=1e-10, maxit=3000, seed=0):
    """Lowest eigenvalue by plain Lanczos (no reorthogonalisation; loss of
    orthogonality only produces spurious copies of converged levels, which
    does not affect the lowest eigenvalue).  Dense for small matrices."""
    dim = H.shape[0]
    if dim <= 400:
        return np.linalg.eigvalsh(H.toarray())[:k]
    v = np.random.default_rng(seed).standard_normal(dim)
    v /= np.linalg.norm(v)
    vprev = np.zeros(dim)
    a, b = [], []
    beta, old = 0.0, np.inf
    for it in range(maxit):
        w = H @ v - beta * vprev
        alpha = v @ w
        w -= alpha * v
        a.append(alpha)
        beta = np.linalg.norm(w)
        if (it + 1) % 10 == 0 or beta < 1e-12:
            ev = eigh_tridiagonal(np.array(a), np.array(b[:len(a) - 1]),
                                  eigvals_only=True, select="i", select_range=(0, 0))[0]
            if abs(ev - old) < tol or beta < 1e-12:
                return np.array([ev])
            old = ev
        b.append(beta)
        vprev, v = v, w / beta
    raise RuntimeError("Lanczos did not converge")


def ring_T(L, t=1.0):
    """Periodic ring of L sites, T_ij = -t on bonds."""
    T = np.zeros((L, L))
    for i in range(L):
        T[i, (i + 1) % L] = T[(i + 1) % L, i] = -t
    return T


def heis_dense(bonds, N, nup):
    H, sb = fock.heisenberg_hamiltonian(bonds, N, nup=nup)
    return H.toarray(), sb


def check(cond, msg):
    assert cond, msg
    print(f"  check passed: {msg}")


def slope(x, y):
    """Slope of log|y| versus log x (least squares)."""
    return np.polyfit(np.log(x), np.log(np.abs(y)), 1)[0]


# =================================================================== main
print("=" * 70)
print("1. Hubbard dimer: exact exchange splitting")
Ud = np.array([4.0, 8.0, 16.0, 32.0])
Jex = []
for U in Ud:
    Ts = np.array([[0, -1.0], [-1.0, 0]])
    Es = e0(hubbard(Ts, U, 1, 1))[0]              # singlet (Sz = 0 ground state)
    Et = e0(hubbard(Ts, U, 2, 0))[0]              # triplet m = 1 (energy 0)
    Jex.append(Et - Es)
    exact = (np.sqrt(U ** 2 + 16) - U) / 2
    print(f"  U = {U:5.1f}: E_T - E_S = {Et - Es:.6f}  exact = {exact:.6f}  "
          f"4t^2/U = {4 / U:.6f}  4t^2/U-16t^4/U^3 = {4 / U - 16 / U ** 3:.6f}")
    check(abs(Et - Es - exact) < 1e-12, f"dimer J_exact = (sqrt(U^2+16t^2)-U)/2 at U = {U}")
Jex = np.array(Jex)

print("=" * 70)
print("2. Rings L = 6, 8: Hubbard spin spectrum vs Heisenberg (J) and J1-J2 (4th order)")
Uring = np.array([8.0, 12.0, 16.0, 24.0, 32.0, 48.0])
err = {}
Jfit = {}
for L in [6, 8]:
    nup = L // 2
    nlev = len(fock.spin_basis(L, nup))          # number of spin states with Sz = 0
    nn = [(i, (i + 1) % L) for i in range(L)]
    nnn = [(i, (i + 2) % L) for i in range(L)]
    Hnn, _ = heis_dense(nn, L, nup)
    Hnnn, _ = heis_dense(nnn, L, nup)
    e_nn = np.linalg.eigvalsh(Hnn)
    for U in Uring:
        H = hubbard(ring_T(L), U, nup, nup)
        if H.shape[0] <= 400:
            E = np.linalg.eigvalsh(H.toarray())[:nlev]     # the "spin" levels below the Hubbard bands
        else:
            E = np.sort(spla.eigsh(H, k=nlev, which="SA", tol=1e-12)[0])
        dE = E - E[0]
        J = 4 / U
        d_a = J * (e_nn - e_nn[0])
        J1, J2 = 4 / U - 16 / U ** 3, 4 / U ** 3
        e_b = np.linalg.eigvalsh(J1 * Hnn + J2 * Hnnn)
        d_b = e_b - e_b[0]
        err[(L, U)] = (np.abs(dE - d_a).max(), np.abs(dE - d_b).max())
        # effective J from the lowest excitation, in units of 4t^2/U
        Jfit[(L, U)] = (dE[1] / (e_nn[1] - e_nn[0])) / J
        print(f"  L = {L} U = {U:4.0f}: max|dE| Heisenberg = {err[(L, U)][0]:.2e}   "
              f"J1-J2 = {err[(L, U)][1]:.2e}   J_fit/(4t^2/U) = {Jfit[(L, U)]:.5f}")
    sa = slope(Uring[2:], [err[(L, U)][0] for U in Uring[2:]])
    sb = slope(Uring[2:], [err[(L, U)][1] for U in Uring[2:]])
    print(f"  L = {L}: error exponents  Heisenberg ~ U^{sa:.2f},  J1-J2 ~ U^{sb:.2f}")
    check(abs(sa + 3) < 0.15, f"L = {L}: nearest-neighbour Heisenberg error ~ t^4/U^3")
    check(abs(sb + 5) < 0.3, f"L = {L}: fourth-order J1-J2 error ~ t^6/U^5")

print("=" * 70)
print("3. Plaquette (4-site ring): exact effective Hamiltonian and ring exchange")
Np = 4
su = spinless_states(Np, 2)
sd = spinless_states(Np, 2)
full = (1 << Np) - 1
# singly-occupied states (dn = complement of up) and the fermion -> spin sign:
# |up modes ascending, dn modes ascending> = (-1)^inv |site-ordered>, where
# inv = number of (up at i, down at j) pairs with i > j.
p_idx, p_sgn, p_spin = [], [], []
for iu, u in enumerate(su):
    u = int(u)
    d = full ^ u
    p_idx.append(int(np.searchsorted(sd, d)) * len(su) + iu)
    inv = sum(1 for j in range(Np) if (d >> j) & 1 for i in range(Np) if (u >> i) & 1 and i > j)
    p_sgn.append((-1) ** inv)
    p_spin.append(u)
p_idx, p_sgn = np.array(p_idx), np.array(p_sgn)
Pij = {}
for i in range(Np):
    for j in range(i + 1, Np):
        Pij[(i, j)], sbp = heis_dense([(i, j)], Np, 2)
spin_pos = [list(sbp.states).index(s) for s in p_spin]
I6 = np.eye(len(sbp))
O1 = Pij[(0, 1)] + Pij[(1, 2)] + Pij[(2, 3)] + Pij[(0, 3)]
O2 = Pij[(0, 2)] + Pij[(1, 3)]
R = Pij[(0, 1)] @ Pij[(2, 3)] + Pij[(0, 3)] @ Pij[(1, 2)] - Pij[(0, 2)] @ Pij[(1, 3)]
R = 0.5 * (R + R.T)
X = np.array([o.ravel() for o in (I6, O1, O2, R)]).T
Uplaq = np.array([10.0, 20.0, 40.0, 80.0, 160.0])
coef = []
for U in Uplaq:
    w, v = np.linalg.eigh(hubbard(ring_T(4), U, 2, 2).toarray())
    m = len(p_idx)
    A = v[p_idx, :m] * p_sgn[:, None]               # P |psi_n>, in spin language
    s_, u_ = np.linalg.eigh(A.T @ A)
    Ao = A @ u_ @ np.diag(s_ ** -0.5) @ u_.T         # symmetric orthonormalisation
    Heff_f = Ao @ np.diag(w[:m]) @ Ao.T              # des Cloizeaux effective H
    Heff = np.zeros_like(Heff_f)
    Heff[np.ix_(spin_pos, spin_pos)] = Heff_f
    check(np.allclose(np.linalg.eigvalsh(Heff), w[:m]), f"H_eff reproduces the 6 low levels at U = {U:.0f}")
    c, *_ = np.linalg.lstsq(X, Heff.ravel(), rcond=None)
    resid = np.abs(X @ c - Heff.ravel()).max()
    coef.append(c)
    print(f"  U = {U:5.0f}: J1*U/4t^2 = {c[1] * U / 4:.6f}  (J1-4t^2/U)U^3/t^4 = {(c[1] - 4 / U) * U ** 3:8.3f}"
          f"  J2 U^3/t^4 = {c[2] * U ** 3:6.3f}  K U^3/t^4 = {c[3] * U ** 3:7.3f}  resid = {resid:.1e}")
coef = np.array(coef)
# Richardson extrapolation in 1/U^2 from the two largest U
x1, x2 = Uplaq[-2], Uplaq[-1]
extr = lambda f1, f2: (x2 ** 2 * f2 - x1 ** 2 * f1) / (x2 ** 2 - x1 ** 2)
c1 = extr((coef[-2, 1] - 4 / x1) * x1 ** 3, (coef[-1, 1] - 4 / x2) * x2 ** 3)
c2 = extr(coef[-2, 2] * x1 ** 3, coef[-1, 2] * x2 ** 3)
cK = extr(coef[-2, 3] * x1 ** 3, coef[-1, 3] * x2 ** 3)
print(f"  extrapolated: J1 = 4t^2/U + ({c1:.3f}) t^4/U^3,  J2 = {c2:.3f} t^4/U^3,  K = {cK:.3f} t^4/U^3")
check(abs(c1 + 20) < 0.05 and abs(c2 - 4) < 0.02 and abs(cK - 80) < 0.1,
      "plaquette: J1 = 4t^2/U - 20t^4/U^3, J2 = 4t^4/U^3, K = 80t^4/U^3")

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
Ug = np.linspace(2, 40, 200)
ax[0].plot(Ug, (np.sqrt(Ug ** 2 + 16) - Ug) / 2 * Ug / 4, "k-", label="dimer exact")
ax[0].plot(Ug, 1 - 4 / Ug ** 2, "k--", label=r"$1-4t^2/U^2$ (4th order)")
for L, m in [(6, "o"), (8, "s")]:
    ax[0].plot(Uring, [Jfit[(L, U)] for U in Uring], m, label=f"ring L = {L} (lowest gap)")
ax[0].axhline(1, color="gray", lw=0.8)
ax[0].set_xlabel("U / t")
ax[0].set_ylabel(r"$J_{\rm eff} / (4t^2/U)$")
ax[0].set_ylim(0.5, 1.05)
ax[0].legend(fontsize=8)
ax[0].set_title("Superexchange J = 4t^2/U and corrections")
for L, c in [(6, "C0"), (8, "C1")]:
    ax[1].loglog(Uring, [err[(L, U)][0] for U in Uring], "o-", color=c, label=f"L={L}: Heisenberg J")
    ax[1].loglog(Uring, [err[(L, U)][1] for U in Uring], "s--", color=c, label=f"L={L}: J1-J2 (4th order)")
ax[1].loglog(Uring, 40 / Uring ** 3, "k:", label=r"$\propto U^{-3}$")
ax[1].loglog(Uring, 2000 / Uring ** 5, "k-.", label=r"$\propto U^{-5}$")
ax[1].set_xlabel("U / t")
ax[1].set_ylabel("max error in excitation energies")
ax[1].legend(fontsize=7)
ax[1].set_title("Spectrum: Hubbard vs spin models")
ax[2].semilogx(Uplaq, (coef[:, 1] - 4 / Uplaq) * Uplaq ** 3, "o-", label=r"$(J_1-4t^2/U)\,U^3/t^4$")
ax[2].semilogx(Uplaq, coef[:, 2] * Uplaq ** 3, "s-", label=r"$J_2\,U^3/t^4$")
ax[2].semilogx(Uplaq, coef[:, 3] * Uplaq ** 3, "^-", label=r"$K\,U^3/t^4$")
for yv in (-20, 4, 80):
    ax[2].axhline(yv, color="gray", lw=0.8, ls=":")
ax[2].set_xlabel("U / t")
ax[2].set_title("Plaquette: exact SW coefficients")
ax[2].legend(fontsize=8)
savefig(fig, 7, "exchange_vs_U")

print("=" * 70)
print("4. One hole on the 10-site square cluster: Hubbard vs t-J")
# sqrt10 x sqrt10 cluster: integer points modulo a1 = (3,1), a2 = (-1,3)
M = np.array([[3, 1], [-1, 3]])
Minv = np.linalg.inv(M)


def reduce(r):
    f = np.asarray(r) @ Minv
    f = f - np.floor(f + 1e-9)
    return tuple(np.rint(f @ M).astype(int))


sites = sorted({reduce((x, y)) for x in range(-6, 7) for y in range(-6, 7)})
Ns = len(sites)
sidx = {s: n for n, s in enumerate(sites)}
bonds = set()
for s in sites:
    for d in [(1, 0), (0, 1)]:
        j = sidx[reduce((s[0] + d[0], s[1] + d[1]))]
        bonds.add(tuple(sorted((sidx[s], j))))
bonds = sorted(bonds)
nbr = [sum(1 for b in bonds if n in b) for n in range(Ns)]
check(Ns == 10 and len(bonds) == 20 and all(z == 4 for z in nbr),
      "10-site cluster: 10 sites, 20 distinct bonds, coordination 4")
T10 = np.zeros((Ns, Ns))
for i, j in bonds:
    T10[i, j] = T10[j, i] = -1.0


def sector_tools(nup, ndn):
    """Hopping matrices (full and per bond) and double-occupancy counts."""
    su, sd = spinless_states(Ns, nup), spinless_states(Ns, ndn)
    Iu, Id = sp.identity(len(su)), sp.identity(len(sd))

    def kron_hop(Tm):
        return (sp.kron(Id, spinless_hop(Tm, su)) + sp.kron(spinless_hop(Tm, sd), Iu)).tocsr()

    Tfull = kron_hop(T10)
    Tb = []
    for i, j in bonds:
        Tm = np.zeros((Ns, Ns))
        Tm[i, j] = Tm[j, i] = -1.0
        Tb.append(kron_hop(Tm))
    ou = (su[:, None] >> np.arange(Ns)) & 1
    od = (sd[:, None] >> np.arange(Ns)) & 1
    D = (od[:, None, :] * ou[None, :, :]).sum(-1).ravel()
    return Tfull, Tb, D


def effective(Tfull, Tb, D, U):
    """t-J (two-site) and t-J + three-site Hamiltonians on the D = 0 subspace."""
    Pi = np.nonzero(D == 0)[0]
    Q1 = sp.diags((D == 1).astype(float))
    TP = Tfull[:, Pi]
    H0 = TP[Pi, :]
    H3 = H0 - (TP.T @ Q1 @ TP) / U
    H2 = H0.copy()
    for Tm in Tb:
        TmP = Tm[:, Pi]
        H2 = H2 - (TmP.T @ Q1 @ TmP) / U
    return H2.tocsr(), H3.tocsr()


# half filling first: H_eff must equal J sum (S.S - 1/4) with J = 4t^2/U
Tf5, Tb5, D5 = sector_tools(5, 5)
H2, H3 = effective(Tf5, Tb5, D5, 20.0)
eh = np.sort(np.linalg.eigvalsh(H3.toarray()))[:4]
Hh, _ = heis_dense(bonds, Ns, 5)
ehe = np.sort(np.linalg.eigvalsh(0.2 * Hh - 0.2 * 0.25 * len(bonds) * np.eye(len(Hh))))[:4]
check(np.allclose(eh, ehe), "half filling: P T Q T P/U = J sum(S.S - 1/4), J = 4t^2/U (lowest 4 levels)")
check(np.allclose(np.sort(np.linalg.eigvalsh(H2.toarray()))[:4], ehe),
      "half filling: three-site terms vanish (no hole to move)")

Tf, Tb, D = sector_tools(5, 4)
E_nag = -np.linalg.eigvalsh(T10).max()     # fully polarised: 9 spinless fermions = one hole at the band top
print(f"  Nagaoka (fully polarised, S = 9/2) energy: {E_nag:.5f} t (independent of U)")


def energies(U):
    Ehub = e0((Tf + sp.diags(U * D.astype(float))).tocsr())[0]
    H2, H3 = effective(Tf, Tb, D, U)
    return Ehub, e0(H2)[0], e0(H3)[0]


Uh = np.array([12.0, 16.0, 20.0, 24.0])
rows = []
for U in Uh:
    Ehub, E2, E3 = energies(U)
    rows.append((U, Ehub, E2, E3))
    print(f"  U = {U:4.0f}: E_Hubbard = {Ehub:.5f}   E_tJ = {E2:.5f} (diff {E2 - Ehub:+.4f})"
          f"   E_tJ+3site = {E3:.5f} (diff {E3 - Ehub:+.4f})")
rows = np.array(rows)
check(np.all(np.abs(rows[1:, 3] - rows[1:, 1]) < np.abs(rows[1:, 2] - rows[1:, 1])),
      "for U >= 16t, t-J + three-site is closer to Hubbard than plain t-J")


def u_nagaoka(which, lo=16.0, hi=48.0, steps=11):
    """Smallest U at which the ground state is the Nagaoka state (E0 = E_nag)."""
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if energies(mid)[which] < E_nag - 1e-7:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


Uc = [u_nagaoka(k) for k in range(3)]
print(f"  Nagaoka crossover on this cluster: U_c(Hubbard) = {Uc[0]:.2f} t,  "
      f"U_c(t-J) = {Uc[1]:.2f} t,  U_c(t-J+3site) = {Uc[2]:.2f} t")
check(abs(Uc[2] - Uc[0]) < abs(Uc[1] - Uc[0]),
      "three-site terms bring the Nagaoka crossover closer to the Hubbard value")
check(abs(energies(1.3 * Uc[0])[0] - E_nag) < 1e-7, "above U_c the Hubbard ground state has E = -4t (Nagaoka)")

Ug = np.linspace(10, 50, 17)
curves = np.array([energies(U) for U in Ug])
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.plot(Ug, curves[:, 0], "k-", lw=2, label="Hubbard (ED, 52920 states)")
ax.plot(Ug, curves[:, 1], "--", label="t-J (1260 states)")
ax.plot(Ug, curves[:, 2], "-.", label="t-J + three-site")
ax.axhline(E_nag, color="gray", lw=0.8, ls=":")
ax.text(34, E_nag - 0.15, "Nagaoka S = 9/2 (E = -4t)", color="gray")
for u, c in zip(Uc, ["k", "C0", "C1"]):
    ax.axvline(u, color=c, lw=0.7, ls=":")
ax.set_xlabel("U / t")
ax.set_ylabel(r"$E_0$(one hole) / t")
ax.set_title(r"One hole, 10-site cluster")
ax.legend(fontsize=8)
savefig(fig, 7, "tj_one_hole")

print("=" * 70)
print("5. Moriya: spin-orbit (spin-dependent) hopping on a dimer -> J, DM vector D, anisotropy Gamma")
# modes 0 = (1,up), 1 = (1,dn), 2 = (2,up), 3 = (2,dn); full 16-state Fock space
nm = 4
cops = []
for m in range(nm):
    C = np.zeros((1 << nm, 1 << nm))
    for st in range(1 << nm):
        if (st >> m) & 1:
            C[st ^ (1 << m), st] = (-1) ** bin(st & ((1 << m) - 1)).count("1")
    cops.append(C)
pauli = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]


def soc_dimer(t, lam, U):
    """H = sum_ab c^dag_{1a} T_ab c_{2b} + h.c. + U sum_i n_iup n_idn,
    with T = -(t 1 + i lam.sigma) (Hermitian H for real t, lam)."""
    Tm = -(t * np.eye(2) + 1j * sum(l * p for l, p in zip(lam, pauli)))
    H = np.zeros((1 << nm, 1 << nm), complex)
    for a in range(2):
        for b in range(2):
            H += cops[a].T @ cops[2 + b] * Tm[a, b]
    H = H + H.conj().T
    H += U * (cops[0].T @ cops[0] @ cops[1].T @ cops[1] + cops[2].T @ cops[2] @ cops[3].T @ cops[3])
    return H


two = [st for st in range(1 << nm) if bin(st).count("1") == 2]
single = [st for st in two if bin(st & 3).count("1") == 1]      # one electron per site
# c^dag_{1 s1} c^dag_{2 s2}|0> is already in site order -> no extra sign
spin_of = lambda st: 2 * (0 if st & 1 else 1) + (0 if (st >> 2) & 1 else 1)
Sa = [np.kron(p / 2, np.eye(2)) for p in pauli]
Sb = [np.kron(np.eye(2), p / 2) for p in pauli]
Xs = np.array([o.ravel() for o in [np.eye(4)] + [Sa[a] @ Sb[b] for a in range(3) for b in range(3)]]).T
t, lam, U = 1.0, np.array([0.2, -0.1, 0.3]), 400.0
Hd = soc_dimer(t, lam, U)[np.ix_(two, two)]
w, v = np.linalg.eigh(Hd)
A = v[[two.index(st) for st in single], :4]
s_, u_ = np.linalg.eigh(A.conj().T @ A)
Ao = A @ u_ @ np.diag(s_ ** -0.5) @ u_.conj().T
He = Ao @ np.diag(w[:4]) @ Ao.conj().T
Hs = np.zeros((4, 4), complex)
for i, a in enumerate(single):
    for j, b in enumerate(single):
        Hs[spin_of(a), spin_of(b)] = He[i, j]
cf, *_ = np.linalg.lstsq(Xs, Hs.ravel(), rcond=None)
Mx = cf[1:].real.reshape(3, 3)              # H = sum_ab M_ab S1^a S2^b + const
Jiso = np.trace(Mx) / 3
Dvec = 0.5 * np.array([Mx[1, 2] - Mx[2, 1], Mx[2, 0] - Mx[0, 2], Mx[0, 1] - Mx[1, 0]])
Gam = 0.5 * (Mx + Mx.T) - (4 * (t * t - lam @ lam) / U) * np.eye(3)
print(f"  t = {t}, lambda = {lam}, U = {U}")
print(f"  fitted D = {np.round(Dvec * U, 4)} / U   (Moriya: 8 t lambda = {8 * t * lam})")
print(f"  fitted symmetric part - J 1 = Gamma = \n{np.round(Gam * U, 4)} / U   (8 lambda_a lambda_b)")
check(np.allclose(Dvec * U, 8 * t * lam, atol=2e-3), "D = 8 t lambda / U (Moriya)")
check(np.allclose(Gam * U, 8 * np.outer(lam, lam), atol=2e-3), "Gamma_ab = 8 lambda_a lambda_b / U")
lev = np.linalg.eigvalsh(He)
print(f"  levels: {np.round(lev, 6)};  4(t^2+lambda^2)/U = {4 * (t * t + lam @ lam) / U:.6f}")
check(np.ptp(lev[1:]) < 1e-12 and abs((lev[1] - lev[0]) / (4 * (t * t + lam @ lam) / U) - 1) < 1e-3,
      "spectrum = singlet + degenerate triplet split by 4(t^2+lambda^2)/U (hidden SU(2), "
      "Shekhtman-Entin-Wohlman-Aharony)")

print("=" * 70)
print("6. Kagome J-D_z model (herbertsmithite-type DM) on 12- and 18-site clusters")


def kagome_oriented_bonds(L):
    """Nearest-neighbour bonds of a periodic kagome cluster, each ordered
    (i, j) so that i -> j runs anticlockwise around the triangle (up or down)
    the bond belongs to.  Every kagome bond belongs to exactly one triangle,
    so the uniform D_z pattern of Elhajal-Canals-Lacroix is well defined."""
    lat = lattices.kagome()
    cl = lat.cluster(L, t=1.0, pbc=True)
    pos, N = cl["pos"], cl["N"]
    A = np.array(lat.A)
    Lv = [L[0] * A[0], L[1] * A[1]]

    def mind(i, j):                       # minimum-image displacement i -> j
        ds = [pos[j] - pos[i] + m0 * Lv[0] + m1 * Lv[1]
              for m0 in (-1, 0, 1) for m1 in (-1, 0, 1)]
        return min(ds, key=np.linalg.norm)

    bl = sorted(set(cl["bonds"][1]))
    nb = {i: set() for i in range(N)}
    for i, j in bl:
        nb[i].add(j)
        nb[j].add(i)
    out = []
    for i, j in bl:
        dij = mind(i, j)
        tri = [k for k in nb[i] & nb[j]
               if np.linalg.norm(mind(i, k) - dij - mind(j, k)) < 1e-9]
        assert len(tri) == 1, "each kagome bond must sit in one triangle"
        dik = mind(i, tri[0])
        out.append((i, j) if dij[0] * dik[1] - dij[1] * dik[0] > 0 else (j, i))
    return N, out


def xxz_dm(obonds, N, nup, J=1.0, Dz=0.0):
    """Vectorised builder of J S_i.S_j + D_z (S_i x S_j)_z in a fixed-Sz sector.

    Using (S_i x S_j)_z = (i/2)(S+_i S-_j - S-_i S+_j) the transverse part is
    ((J + i D_z)/2) S+_i S-_j + h.c.: the DM term is a complex 'spin hopping'."""
    st = spinless_states(N, nup)
    dim = len(st)
    diag = np.zeros(dim)
    rows, cols, vals = [], [], []
    for i, j in obonds:
        si, sj = (st >> i) & 1, (st >> j) & 1
        diag += J * np.where(si == sj, 0.25, -0.25)
        for m, amp in (((si == 0) & (sj == 1), (J + 1j * Dz) / 2),     # S+_i S-_j
                       ((si == 1) & (sj == 0), (J - 1j * Dz) / 2)):    # S-_i S+_j
            rows.append(np.searchsorted(st, st[m] ^ ((1 << i) | (1 << j))))
            cols.append(np.nonzero(m)[0])
            vals.append(np.full(m.sum(), amp))
    rows.append(np.arange(dim))
    cols.append(np.arange(dim))
    vals.append(diag.astype(complex))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(dim, dim))


def kagome_dm_point(N, ob, Dz):
    """E0 (Sz=0), mean vector chirality kappa = <(S_i x S_j)_z>, Sz=1 gap."""
    H = xxz_dm(ob, N, N // 2, Dz=Dz)
    w, v = spla.eigsh(H, k=2, which="SA", tol=1e-11)
    g = v[:, np.argmin(w)]
    K = xxz_dm(ob, N, N // 2, J=0.0, Dz=1.0)      # sum of (S_i x S_j)_z
    kap = np.real(np.vdot(g, K @ g)) / len(ob)
    E1 = spla.eigsh(xxz_dm(ob, N, N // 2 + 1, Dz=Dz), k=1, which="SA", tol=1e-11)[0][0]
    return w.min(), kap, E1 - w.min()


kag = {}
for L, Dlist in [((2, 2), np.linspace(0.0, 0.3, 31)), ((2, 3), np.array([0.0, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2]))]:
    N, ob = kagome_oriented_bonds(L)
    check(len(ob) == 2 * N, f"kagome {N}-site cluster: {len(ob)} bonds = 2N (coordination 4)")
    res = np.array([kagome_dm_point(N, ob, D) for D in Dlist])
    kag[N] = (Dlist, res)
    for D, (E, k, gap) in zip(Dlist, res):
        if N == 18 or abs(D * 100 % 4) < 1e-9 or abs(D - 0.3) < 1e-9:
            print(f"  N = {N:2d}  D_z/J = {D:4.2f}: E0/N = {E / N:.6f} J   kappa = {k:+.4f}"
                  f"   Delta(Sz=1) = {gap:.4f} J")
    if N == 12:
        Href, _ = fock.heisenberg_hamiltonian(ob, N, nup=N // 2)
        check(abs(res[0, 0] - e0(Href)[0]) < 1e-9,
              "12-site kagome: D_z = 0 builder agrees with scslib Heisenberg ED")
    check(abs(res[0, 1]) < 1e-8, f"N = {N}: vector chirality vanishes at D_z = 0 (SU(2) singlet)")
    # Hellmann-Feynman: dE0/dD_z = sum_bonds <(S_i x S_j)_z> = 2N kappa
    D1 = Dlist[-1]
    Ep = kagome_dm_point(N, ob, D1 + 1e-4)[0]
    Em = kagome_dm_point(N, ob, D1 - 1e-4)[0]
    check(abs((Ep - Em) / 2e-4 - 2 * N * res[-1, 1]) < 1e-4,
          f"N = {N}: Hellmann-Feynman dE0/dD_z = sum <(S x S)_z> at D_z = {D1}")
    check(res[-1, 1] < -0.15, f"N = {N}: large D_z > 0 locks a uniform negative vector chirality (q = 0 order)")
D12, r12 = kag[12]
jump = D12[1:][np.argmax(np.abs(np.diff(r12[:, 1])))]
print(f"  12-site cluster: steepest change of kappa between D_z/J = {jump - 0.01:.2f} and {jump:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for N, mk in [(12, "o-"), (18, "s-")]:
    Dl, r = kag[N]
    ax[0].plot(Dl, -r[:, 1], mk, ms=4, label=f"N = {N}")
    ax[1].plot(Dl, r[:, 2], mk, ms=4, label=f"N = {N}")
for a in ax:
    a.axvspan(0.04, 0.08, color="C2", alpha=0.15, lw=0)
    a.set_xlabel(r"$D_z / J$")
    a.legend(fontsize=8)
ax[0].text(0.045, 0.02, "herbertsmithite\n(ESR range)", fontsize=7, color="C2")
ax[0].set_ylabel(r"$-\langle (\mathbf{S}_i\times\mathbf{S}_j)_z\rangle$")
ax[0].set_title("Kagome J-D model: vector chirality")
ax[1].set_ylabel(r"$E_0(S^z{=}1)-E_0(S^z{=}0)$  [J]")
ax[1].set_title("Lowest Sz = 1 excitation")
savefig(fig, 7, "kagome_dm")

print("=" * 70)
print("7. Goodenough-Kanamori: 180 and 90 degree cation-anion-cation superexchange")


def fermion_ops(nmodes):
    """Dense annihilation operators on the full 2^nmodes Fock space."""
    out = []
    for m in range(nmodes):
        C = np.zeros((1 << nmodes, 1 << nmodes))
        for st in range(1 << nmodes):
            if (st >> m) & 1:
                C[st ^ (1 << m), st] = (-1) ** bin(st & ((1 << m) - 1)).count("1")
        out.append(C)
    return out


def cac_cluster(geom, t, Delta, Ud, Up, JH=0.0):
    """Two metal d orbitals (one hole each) bridged by ligand p orbital(s).

    Modes: orbital o has modes 2o (up) and 2o+1 (down).
    180 deg: orbitals d1, p, d2      -- both metals hop into the same p.
    90 deg:  orbitals d1, px, py, d2 -- d1 hops only into px, d2 only into py;
             the two p orbitals carry Kanamori interactions U_p, U' = U_p - 2J_H,
             Hund J_H, spin flip and pair hopping.
    Returns J = E_triplet - E_singlet of the two-hole ground manifold."""
    norb = 3 if geom == 180 else 4
    c = fermion_ops(2 * norb)
    n = [ci.T @ ci for ci in c]
    H = np.zeros_like(n[0])
    links = [(0, 1), (2, 1)] if geom == 180 else [(0, 1), (3, 2)]
    for d, pp in links:
        for s_ in (0, 1):
            H += t * (c[2 * d + s_].T @ c[2 * pp + s_] + c[2 * pp + s_].T @ c[2 * d + s_])
    dorb = [0, 2] if geom == 180 else [0, 3]
    porb = [1] if geom == 180 else [1, 2]
    for o in dorb:
        H += Ud * n[2 * o] @ n[2 * o + 1]
    for o in porb:
        H += Delta * (n[2 * o] + n[2 * o + 1]) + Up * n[2 * o] @ n[2 * o + 1]
    if geom == 90:
        a, b = 1, 2
        Upr = Up - 2 * JH
        for s1 in (0, 1):
            for s2 in (0, 1):
                H += (Upr - (JH if s1 == s2 else 0.0)) * n[2 * a + s1] @ n[2 * b + s2]
        # spin flip and pair hopping: -J_H (c+_au c_ad c+_bd c_bu + c+_au c+_ad c_bu c_bd) + h.c.
        sf = c[2 * a].T @ c[2 * a + 1] @ c[2 * b + 1].T @ c[2 * b]
        ph = c[2 * a].T @ c[2 * a + 1].T @ c[2 * b] @ c[2 * b + 1]
        H += -JH * (sf + sf.T) + JH * (ph + ph.T)
    Ntot = sum(n)
    Sz = sum(0.5 * (n[2 * o] - n[2 * o + 1]) for o in range(norb))
    Sp = sum(c[2 * o].T @ c[2 * o + 1] for o in range(norb))
    S2 = Sp.T @ Sp + Sz @ Sz + Sz
    two = np.nonzero(np.isclose(np.diag(Ntot), 2))[0]
    w, v = np.linalg.eigh(H[np.ix_(two, two)])
    s2 = np.einsum("in,ij,jn->n", v[:, :4], S2[np.ix_(two, two)], v[:, :4])
    Es = w[:4][np.isclose(s2, 0)]
    Et = w[:4][np.isclose(s2, 2)]
    assert len(Es) == 1 and len(Et) == 3, "low manifold = one singlet + one triplet"
    return Et[0] - Es[0]


Delta, Ud, Up, JH = 3.0, 8.0, 4.0, 0.8
gk = []
for tpd in [0.2, 0.1, 0.05]:
    J180 = cac_cluster(180, tpd, Delta, Ud, Up)
    f180 = 4 * tpd ** 4 / Delta ** 2 * (1 / Ud + 2 / (2 * Delta + Up))
    J90 = cac_cluster(90, tpd, Delta, Ud, Up, JH)
    Upr = Up - 2 * JH
    f90 = -4 * tpd ** 4 / Delta ** 2 * 2 * JH / ((2 * Delta + Upr) ** 2 - JH ** 2)
    gk.append((J180 / f180, J90 / f90))
    print(f"  t_pd = {tpd:4.2f}: J180 = {J180:+.4e} (formula {f180:+.4e}, ratio {J180 / f180:.4f})"
          f"   J90 = {J90:+.4e} (formula {f90:+.4e}, ratio {J90 / f90:.4f})")
gk = np.array(gk)
print(f"  Delta = {Delta}, U_d = {Ud}, U_p = {Up}, J_H = {JH};  |J90/J180| at t_pd = 0.05: "
      f"{abs(J90 / J180):.3f}")
check(abs(gk[-1, 0] - 1) < 2e-3 and abs(gk[-1, 1] - 1) < 2e-3,
      "fourth-order 180/90 degree formulas reproduced as t_pd -> 0")
check(abs(gk[-1, 0] - 1) < abs(gk[0, 0] - 1) / 8, "180 degree: relative error falls as t_pd^2")
check(J180 > 0 > J90, "Goodenough-Kanamori: 180 deg antiferromagnetic, 90 deg ferromagnetic")

print(f"total runtime: {time.time() - T_START:.1f} s")
