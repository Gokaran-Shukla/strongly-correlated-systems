"""Lab 06 - The Hubbard model: exact limits, Lieb-Wu, Lieb's theorem, kagome.

Run from the repository root:

    python3 code/labs/ch06_hubbard_model.py

What it does
------------
1. Builds the Hubbard Hamiltonian with a fast vectorised Kronecker-product
   builder (H = 1 (x) T_up + T_dn (x) 1 + U D) and checks it against
   scslib.fock.hubbard_hamiltonian on a small cluster.
2. Two-site dimer: ED versus the closed form E0 = U/2 - sqrt(U^2/4 + 4t^2).
3. 1D chain at half filling: ED for L = 6, 8, 10, 12 (closed-shell boundary
   conditions) versus the Lieb-Wu Bethe-ansatz energy, obtained by numerical
   integration; charge gap from ED versus the exact Lieb-Wu (Ovchinnikov) gap.
4. Lieb lattice (2x2 cells, 12 sites, periodic): ground-state energies in every
   S^z sector -> ground-state spin S = (N_B - N_A)/2 = 2 (Lieb's theorem).
5. Kagome 2x2 cluster (12 sites): particle-hole asymmetry of a non-bipartite
   lattice and flat-band ferromagnetism when the flat band is the lowest band.

Conventions: H = sum_ij T_ij c^dag_i c_j + U sum_i n_iup n_idn, with the scslib
cluster hopping T_ij = -t on bonds (t = 1 unless stated), hbar = 1.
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
from scipy import integrate, special  # noqa: E402
from scipy.linalg import eigh_tridiagonal  # noqa: E402

from scslib import lattices, fock, greens  # noqa: E402,F401
from scslib.plotting import savefig, bandplot, plt  # noqa: E402,F401

T_START = time.time()


# ---------------------------------------------------------------- builder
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


def e0(H, k=1, tol=1e-11, maxit=600, seed=0):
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


def chain_T(L, twist=+1, t=1.0):
    """Ring of L sites; twist=+1 periodic, -1 antiperiodic boundary."""
    T = np.zeros((L, L))
    for i in range(L - 1):
        T[i, i + 1] = T[i + 1, i] = -t
    T[L - 1, 0] = T[0, L - 1] = -t * twist
    return T


# --------------------------------------------------------- Bethe ansatz
def lieb_wu_energy(U, t=1.0):
    """Ground-state energy per site of the half-filled 1D Hubbard chain,
    E0/L = -4t int_0^inf dw J0(w) J1(w) / (w [1 + exp(w U / 2t)])."""
    f = lambda w: special.j0(w) * special.j1(w) / (w * (1 + np.exp(w * U / (2 * t))))
    val, _ = integrate.quad(f, 0, 120 * t / U, limit=4000)
    return -4 * t * val


def lieb_wu_gap(U, t=1.0):
    """Charge (Mott) gap of the half-filled chain (Lieb-Wu / Ovchinnikov),
    Delta = (16 t^2/U) int_1^inf dy sqrt(y^2-1)/sinh(2 pi t y/U)."""
    f = lambda y: np.sqrt(y * y - 1) / np.sinh(2 * np.pi * t * y / U)
    val, _ = integrate.quad(f, 1, 1 + 60 * U / (2 * np.pi * t), limit=2000)
    return 16 * t * t / U * val


def check(cond, msg):
    assert cond, msg
    print(f"  check passed: {msg}")


# =================================================================== main
print("=" * 70)
print("1. Builder cross-check against scslib.fock.hubbard_hamiltonian")
rng = np.random.default_rng(6)
cl = lattices.kagome().cluster((2, 1))
Ttest = cl["T"] + np.diag(rng.uniform(-0.5, 0.5, cl["N"]))
H_ref, _ = fock.hubbard_hamiltonian(Ttest, 2.7, 3, 2)
H_new = hubbard(Ttest, 2.7, 3, 2)
check(abs(H_ref - H_new).max() < 1e-12, "Kronecker builder = scslib builder (6-site kagome strip)")

print("=" * 70)
print("2. Hubbard dimer: ED versus closed form")
for U in [0.0, 2.0, 8.0]:
    Ed = e0(hubbard(np.array([[0, -1.0], [-1.0, 0]]), U, 1, 1))[0]
    exact = U / 2 - np.sqrt(U ** 2 / 4 + 4)
    print(f"  U = {U:4.1f}: E0(ED) = {Ed:+.6f},  U/2 - sqrt(U^2/4+4t^2) = {exact:+.6f}")
    check(abs(Ed - exact) < 1e-12, f"dimer energy at U = {U}")

print("=" * 70)
print("3. Half-filled 1D chain: ED versus Lieb-Wu")
check(abs(lieb_wu_energy(1e-9 + 1e-3) - (-4 / np.pi)) < 2e-3,
      "Lieb-Wu integral -> -4t/pi = -1.2732 at U -> 0")
Us = [2.0, 4.0, 8.0]
Ls = [6, 8, 10, 12]
ED = {}
for U in Us:
    eLW = lieb_wu_energy(U)
    for L in Ls:
        # closed shell: N_up = L/2 odd -> periodic, even -> antiperiodic
        twist = +1 if (L // 2) % 2 == 1 else -1
        E = e0(hubbard(chain_T(L, twist), U, L // 2, L // 2))[0]
        ED[(U, L)] = E / L
        print(f"  U = {U:3.0f}  L = {L:2d} ({'PBC ' if twist > 0 else 'APBC'}): "
              f"E0/L = {E / L:+.6f}   Lieb-Wu = {eLW:+.6f}   diff = {E / L - eLW:+.2e}")
    # closed-shell finite-size error ~ 1/L^2: extrapolate from L = 10 and 12
    e_inf = (144 * ED[(U, 12)] - 100 * ED[(U, 10)]) / 44
    print(f"    1/L^2 extrapolation (L = 10, 12): e_inf = {e_inf:+.6f}  (error {e_inf - eLW:+.1e})")
    check(abs(e_inf - eLW) < 3e-3, f"extrapolated ED energy within 3e-3 t of Lieb-Wu at U = {U}")
# large-U check of the integral: E/L -> -4 ln2 t^2/U (Heisenberg chain, J = 4t^2/U)
check(abs(lieb_wu_energy(80.0) / (-4 * np.log(2) / 80) - 1) < 0.01,
      "Lieb-Wu energy -> -4 ln2 t^2/U at U = 80t")
check(abs(lieb_wu_gap(40.0) - (40 - 4 + 8 * np.log(2) / 40)) < 1e-3,
      "Lieb-Wu gap -> U - 4t + 8 ln2 t^2/U at U = 40t")

print("  charge gap Delta_c = E(N+1) + E(N-1) - 2E(N):")
gaps = {}
for U in [4.0, 8.0]:
    for L in [6, 8, 10]:
        twist = +1 if (L // 2) % 2 == 1 else -1
        T = chain_T(L, twist)
        EN = e0(hubbard(T, U, L // 2, L // 2))[0]
        Ep = e0(hubbard(T, U, L // 2 + 1, L // 2))[0]
        Em = e0(hubbard(T, U, L // 2, L // 2 - 1))[0]
        gaps[(U, L)] = Ep + Em - 2 * EN
        print(f"  U = {U:3.0f}  L = {L:2d}: Delta_c(ED) = {gaps[(U, L)]:.4f}   "
              f"Lieb-Wu (L = inf) = {lieb_wu_gap(U):.4f}")

# figure: energy versus U and finite-size trend
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
Ug = np.linspace(0.25, 16, 60)
ax[0].plot(Ug, [lieb_wu_energy(u) for u in Ug], "k-", label="Lieb-Wu (L = inf)")
ax[0].plot(Ug, -4 * np.log(2) / Ug, "k:", label=r"$-4\ln 2\, t^2/U$")
for L, m in zip(Ls, "osd^"):
    ax[0].plot(Us, [ED[(U, L)] for U in Us], m, label=f"ED L = {L}")
ax[0].set_ylim(-1.35, 0.02)
ax[0].set_xlabel("U / t")
ax[0].set_ylabel("E0 / L  (units of t)")
ax[0].legend(fontsize=8)
ax[0].set_title("Half-filled Hubbard chain")
for U, c in zip(Us, ["C0", "C1", "C2"]):
    x = 1 / np.array(Ls) ** 2
    ax[1].plot(x, [ED[(U, L)] - lieb_wu_energy(U) for L in Ls], "o-", color=c,
               label=f"U = {U:.0f}t")
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set_xlabel(r"$1/L^2$")
ax[1].set_ylabel(r"$E_0/L - e_{\rm LW}$")
ax[1].set_title("Finite-size error (closed-shell BC)")
ax[1].legend()
savefig(fig, 6, "chain_lieb_wu")

fig, ax = plt.subplots(figsize=(5.2, 4))
Ug = np.linspace(0.6, 12, 60)
ax.plot(Ug, [lieb_wu_gap(u) for u in Ug], "k-", label="Lieb-Wu gap")
ax.plot(Ug, Ug - 4, "k:", label="U - 4t")
for L, m in zip([6, 8, 10], "osd"):
    ax.plot([4, 8], [gaps[(4.0, L)], gaps[(8.0, L)]], m, label=f"ED L = {L}")
ax.set_ylim(-0.2, 8.5)
ax.set_xlabel("U / t")
ax.set_ylabel(r"$\Delta_c / t$")
ax.legend()
ax.set_title("Mott gap of the 1D chain")
savefig(fig, 6, "chain_mott_gap")

print("=" * 70)
print("4. Lieb's theorem on the Lieb lattice (2x2 cells, 12 sites, PBC)")
lieb = lattices.lieb()
cl = lieb.cluster((2, 2))
TL = cl["T"]
N = cl["N"]
# sublattice: corner sites (basis 0) = A, edge sites (basis 1, 2) = B
NA, NB = 4, 8
eps = np.sort(np.linalg.eigvalsh(TL))
print("  single-particle levels:", np.round(eps, 4))
nflat = int(np.sum(np.abs(eps) < 1e-9))
print(f"  zero-energy (flat-band) states: {nflat}  (N_B - N_A = {NB - NA})")
for U in [2.0, 4.0]:
    Es = {}
    for Sz in [0, 1, 2, 3]:
        Es[Sz] = e0(hubbard(TL, U, N // 2 + Sz, N // 2 - Sz))[0]
    print(f"  U = {U}: " + "  ".join(f"E0(Sz={s}) = {Es[s]:.6f}" for s in Es))
    check(abs(Es[0] - Es[2]) < 1e-7 and abs(Es[1] - Es[2]) < 1e-7 and Es[3] - Es[2] > 1e-3,
          f"E(Sz=0) = E(Sz=1) = E(Sz=2) < E(Sz=3): ground-state spin S = 2 at U = {U}")
    if U == 4.0:
        EsL = Es

print("=" * 70)
print("5. Kagome 2x2 cluster (12 sites, PBC)")
kag = lattices.kagome()
ck = kag.cluster((2, 2))
TK = ck["T"]            # T_ij = -t with t = +1: flat band at +2t (top)
Nk = ck["N"]
epsk = np.sort(np.linalg.eigvalsh(TK))
print("  single-particle levels (t = +1):", np.round(epsk, 4))
U = 4.0
# (a) particle-hole: E(t, Ne) = E(-t, 2N - Ne) + U (Ne - N) on ANY lattice
for (nu, nd) in [(2, 1), (3, 3)]:
    Ea = e0(hubbard(TK, U, nu, nd))[0]
    Eb = e0(hubbard(-TK, U, Nk - nu, Nk - nd))[0]
    Ne = nu + nd
    check(abs(Ea - (Eb + U * (Ne - Nk))) < 1e-8,
          f"particle-hole map E(t,{Ne}) = E(-t,{2 * Nk - Ne}) + U(Ne - N)")
    Ec = e0(hubbard(TK, U, Nk - nu, Nk - nd))[0]
    print(f"    Ne = {Ne}: E(t, Ne) = {Ea:.5f}   E(t, 2N-Ne) - U(N-Ne) = {Ec - U * (Nk - Ne):.5f}"
          "  (unequal: no particle-hole symmetry on kagome)")
# (b) flat-band ferromagnetism: put the flat band at the BOTTOM (t = -1)


def s_minus(vec, N, nu, nd):
    """Apply S^- = sum_i c^dag_{i dn} c_{i up} to a vector of the (nu, nd) sector."""
    su, sd = spinless_states(N, nu), spinless_states(N, nd)
    su2, sd2 = spinless_states(N, nu - 1), spinless_states(N, nd + 1)
    v = vec.reshape(len(sd), len(su))
    out = np.zeros((len(sd2), len(su2)))
    for i in range(N):
        mu_ = ((su >> i) & 1) == 1
        md_ = ((sd >> i) & 1) == 0
        sg_u = 1 - 2 * (popcount(su[mu_] & ((1 << i) - 1)) % 2)           # c_{i up}
        sg_d = 1 - 2 * ((nu - 1 + popcount(sd[md_] & ((1 << i) - 1))) % 2)  # c^dag_{i dn}
        iu = np.searchsorted(su2, su[mu_] ^ (1 << i))
        idn = np.searchsorted(sd2, sd[md_] | (1 << i))
        out[np.ix_(idn, iu)] += np.outer(sg_d, sg_u) * v[np.ix_(md_, mu_)]
    return out.ravel()


class Shifted:
    """H + lam * P, with P the projector on the span of the columns of Q."""

    def __init__(self, H, Q, lam=100.0):
        self.H, self.Q, self.lam, self.shape = H, Q, lam, H.shape

    def __matmul__(self, v):
        return self.H @ v + self.lam * (self.Q @ (self.Q.T @ v))

    def toarray(self):
        return self.H.toarray() + self.lam * self.Q @ self.Q.T


print("  flat band lowest (T -> -T, i.e. t = -1):")
nflat_k = int(np.sum(np.abs(epsk - 2.0) < 1e-9))
print(f"  flat-band states at E = -2|t|: {nflat_k}")
res = []
for Ne in range(2, 8):
    Es = {}
    for nu in range(Ne // 2 + Ne % 2, Ne + 1):
        Es[(2 * nu - Ne) / 2] = e0(hubbard(-TK, U, nu, Ne - nu))[0]
    Emin = min(Es.values())
    Smax_gs = max(S for S, E in Es.items() if abs(E - Emin) < 1e-7)
    # same with the flat band on top (t = +1): largest spin in the ground manifold
    Es2 = {}
    for nu in range(Ne // 2 + Ne % 2, Ne + 1):
        Es2[(2 * nu - Ne) / 2] = e0(hubbard(TK, U, nu, Ne - nu))[0]
    Smax2 = max(S for S, E in Es2.items() if abs(E - min(Es2.values())) < 1e-7)
    line = (f"    Ne = {Ne}: E0 = {Emin:.5f}, largest S in ground manifold = {Smax_gs:.1f} "
            f"(flat band on top: {Smax2:.1f})")
    nfm, gap_perp = 0, np.nan
    if Smax_gs == Ne / 2 and Ne <= nflat_k:
        # all fully polarised ground states (orbital degeneracy allowed) ...
        wf, vf = np.linalg.eigh(hubbard(-TK, U, Ne, 0).toarray())
        Q = vf[:, np.abs(wf - wf[0]) < 1e-8]
        nfm = Q.shape[1]
        # ... lowered to the smallest S^z with S^-; must stay eigenstates (SU(2))
        nu = Ne
        while nu - 1 >= Ne - (nu - 1):
            Q = np.column_stack([s_minus(Q[:, k], Nk, nu, Ne - nu) for k in range(Q.shape[1])])
            nu -= 1
        Hlow = hubbard(-TK, U, nu, Ne - nu)
        assert np.abs(Hlow @ Q - Emin * Q).max() < 1e-8, "S^- must commute with H"
        Q, _ = np.linalg.qr(Q)
        # lowest energy ORTHOGONAL to every fully polarised ground state
        E_perp = e0(Shifted(Hlow, Q))[0]
        gap_perp = E_perp - Emin
        line += f"; {nfm} S = {Ne / 2:.1f} multiplet(s); lowest state orthogonal to them: +{gap_perp:.4f}"
    print(line)
    res.append((Ne, Smax_gs, Smax2, nfm, gap_perp))
for Ne, S1, S2, nfm, gp in res:
    if 3 <= Ne <= nflat_k:
        check(gp > 1e-3, f"Ne = {Ne}: every ground state is fully polarised (S = {Ne / 2})")
check(res[nflat_k - 2][3] == 1, f"Ne = {nflat_k} (filled flat band): unique ferromagnetic multiplet (Mielke)")
check(res[0][4] < 1e-7, "Ne = 2: low-spin states are degenerate with the ferromagnet (dilute flat band)")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(range(4), [EsL[s] for s in range(4)], "o-")
ax[0].set_xticks(range(4))
ax[0].set_xlabel(r"$S^z$ sector")
ax[0].set_ylabel(r"lowest energy $E_0(S^z)$")
ax[0].set_title("Lieb 12-site cluster, U = 4t: S = 2")
r = np.array(res, dtype=float)
ax[1].plot(r[:, 0], r[:, 0] / 2, "k:", label="fully polarised")
ax[1].plot(r[:, 0], r[:, 1], "o-", label="flat band at bottom (t<0)")
ax[1].plot(r[:, 0], r[:, 2], "s--", label="flat band at top (t>0)")
ax[1].axvline(nflat_k, color="gray", lw=0.8)
ax[1].set_xlabel("electron number Ne (12-site kagome)")
ax[1].set_ylabel("largest S in ground manifold")
ax[1].set_title("Kagome 2x2, U = 4|t|")
ax[1].legend(fontsize=8)
savefig(fig, 6, "lieb_kagome_spin")

print(f"total runtime: {time.time() - T_START:.1f} s")
