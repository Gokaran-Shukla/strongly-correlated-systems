"""Lab 01 - Second quantisation as explicit matrices.

What this lab does
------------------
A. Builds fermionic annihilation operators c_m for M modes as explicit
   2^M x 2^M sparse matrices with the Jordan-Wigner construction
        c_m = Z_0 Z_1 ... Z_{m-1} a_m ,   Z = diag(1, -1),  a = |0><1|,
   (mode 0 is the least significant bit of the Fock-state integer, exactly the
   scslib convention) and verifies the canonical anticommutation relations
   (CAR) {c_i, c_j^dag} = delta_ij, {c_i, c_j} = 0 to machine precision.
   It also shows the truncation error of bosonic [b, b^dag] = 1.
B. Writes the Hubbard Hamiltonian
        H = sum_{ij,s} T_ij c^dag_{is} c_{js} + U sum_i n_{i up} n_{i dn}
   "by hand" from these matrices, cuts out a fixed-(N_up, N_dn) block and
   compares it element by element with scslib.fock.hubbard_hamiltonian, for a
   6-site ring and the 12-site (2x2) kagome cluster.
C. Checks Wick's theorem in the U = 0 ground state (a Slater determinant) and
   shows its failure at U > 0 (connected correlations); checks the
   Hartree-Fock energy formula of a Slater determinant and the variational
   bound E_exact <= E_HF.
D. Spin operators from fermions: su(2) algebra, [H, S^2] = 0, singlet ground
   state of the half-filled ring.
E. Particle-hole transformation: exact spectral identity on the bipartite
   ring, and why the non-bipartite kagome lattice maps t -> -t instead.
F. Hilbert-space dimensions of kagome clusters (12 ... 48 sites) - the reason
   Part III of the course exists.

Run from the repository root:  python3 code/labs/ch01_second_quantisation.py
"""
import os
import sys
import time
from math import comb

# One BLAS thread: the matrices here are small, and multithreaded BLAS on a
# busy machine can be 100x slower than single-threaded.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scslib import lattices, fock, greens  # noqa: E402
from scslib.plotting import savefig, plt  # noqa: E402

t_start = time.time()
np.random.seed(1)


def check(name, ok, detail=""):
    """Print a labelled check line and stop if the physics check fails."""
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    assert ok, name


# ---------------------------------------------------------------- section A
def jw_operators(M):
    """Return the list [c_0, ..., c_{M-1}] of sparse 2^M x 2^M matrices.

    The Fock state |n_{M-1} ... n_1 n_0> has integer label s = sum_m n_m 2^m.
    np.kron(A, B) puts A on the more significant bits, so the operator acting
    on mode m is  I x ... x I x a x Z x ... x Z  with m factors of Z on the
    right (the modes below m).  The string of Z's counts the occupied modes
    with smaller index: that is the fermionic sign.
    """
    a = sp.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))   # a|1> = |0>
    Z = sp.csr_matrix(np.diag([1.0, -1.0]))                 # (-1)^n
    I2 = sp.identity(2, format="csr")
    ops = []
    for m in range(M):
        op = sp.identity(1, format="csr")
        for l in range(M - 1, -1, -1):          # most significant first
            f = a if l == m else (Z if l < m else I2)
            op = sp.kron(op, f, format="csr")
        ops.append(op.tocsr())
    return ops


print("A. Jordan-Wigner fermions and the CAR")
M = 8
c = jw_operators(M)
cd = [op.T.conj().tocsr() for op in c]
Id = sp.identity(2 ** M, format="csr")
err_cd, err_cc = 0.0, 0.0
for i in range(M):
    for j in range(M):
        ac = c[i] @ cd[j] + cd[j] @ c[i] - (Id if i == j else 0 * Id)
        err_cd = max(err_cd, abs(ac).max() if ac.nnz else 0.0)
        cc = c[i] @ c[j] + c[j] @ c[i]
        err_cc = max(err_cc, abs(cc).max() if cc.nnz else 0.0)
print(f"  M = {M} modes, Fock dimension 2^M = {2**M}")
check("{c_i, c_j^dag} = delta_ij", err_cd < 1e-14, f"(max error {err_cd:.1e})")
check("{c_i, c_j} = 0", err_cc < 1e-14, f"(max error {err_cc:.1e})")

# The sign convention agrees with scslib.fock.fsign on random states
ok = True
for _ in range(200):
    s = np.random.randint(0, 2 ** M)
    m = np.random.randint(0, M)
    col = c[m][:, s].toarray().ravel()
    if (s >> m) & 1:
        ok &= col[s ^ (1 << m)] == fock.fsign(s, m) and np.count_nonzero(col) == 1
    else:
        ok &= np.count_nonzero(col) == 0
check("JW matrix elements = scslib fsign convention (200 random states)", ok)

# Order matters: c0^dag c1^dag |0> = - c1^dag c0^dag |0>
vac = np.zeros(2 ** M); vac[0] = 1.0
v01 = cd[0] @ (cd[1] @ vac)
v10 = cd[1] @ (cd[0] @ vac)
print(f"  c0^dag c1^dag|0> has amplitude {v01[3]:+.0f} on |..011>, "
      f"c1^dag c0^dag|0> has {v10[3]:+.0f}")
check("antisymmetry of two-fermion state", np.allclose(v01, -v10))

# Bosons: a truncated oscillator cannot satisfy [b, b^dag] = 1 exactly
nmax = 6
b = np.diag(np.sqrt(np.arange(1, nmax + 1)), k=1)
comm = b @ b.T - b.T @ b
print(f"  truncated boson (n_max = {nmax}): diag [b, b^dag] = {np.round(np.diag(comm), 6)}")
check("[b, b^dag] = 1 except in the last (truncated) level",
      np.allclose(np.diag(comm)[:-1], 1.0) and np.isclose(comm[-1, -1], -nmax))


# ---------------------------------------------------------------- section B
def hubbard_by_hand(T, U, V=0.0, mu=0.0):
    """Full-Fock-space Hubbard (+ nearest-neighbour V) Hamiltonian.

    Modes: (i, up) -> i, (i, dn) -> N + i, as in scslib.
    H = sum_{ij s} T_ij c^dag_{is} c_{js} + U sum_i n_iu n_id
        + V sum_{i<j, T_ij != 0} n_i n_j - mu N.
    """
    N = T.shape[0]
    cc = jw_operators(2 * N)
    ccd = [op.T.conj().tocsr() for op in cc]
    n = [ccd[m] @ cc[m] for m in range(2 * N)]
    H = sp.csr_matrix((4 ** N, 4 ** N))
    for i in range(N):
        for j in range(N):
            if T[i, j] != 0:
                for off in (0, N):              # spin up, spin down
                    H = H + T[i, j] * (ccd[i + off] @ cc[j + off])
    for i in range(N):
        H = H + U * (n[i] @ n[N + i]) - mu * (n[i] + n[N + i])
    if V:
        for i in range(N):
            for j in range(i + 1, N):
                if T[i, j] != 0:
                    H = H + V * ((n[i] + n[N + i]) @ (n[j] + n[N + j]))
    return H.tocsr(), cc, ccd


def sector_states(N, nup, ndn):
    """Sorted integer labels of Fock states with given (N_up, N_dn)."""
    s = np.arange(4 ** N)
    pc = np.vectorize(fock.popcount)
    up = pc(s & ((1 << N) - 1))
    dn = pc(s >> N)
    return s[(up == nup) & (dn == ndn)]


print("\nB. Hubbard Hamiltonian by hand vs scslib")
t, U = 1.0, 4.0
ring = lattices.chain().cluster((6,), t=t)
T_ring = ring["T"]
H_full, cR, cdR = hubbard_by_hand(T_ring, U)
for (nup, ndn) in [(3, 3), (2, 3), (1, 1)]:
    st = sector_states(6, nup, ndn)
    block = H_full[st][:, st].toarray()
    Hs, bas = fock.hubbard_hamiltonian(T_ring, U, nup, ndn)
    same_basis = np.array_equal(st, bas.states)
    diff = np.abs(block - Hs.toarray()).max()
    check(f"6-site ring, (N_up,N_dn)=({nup},{ndn}), dim {len(st)}: matrices identical",
          same_basis and diff < 1e-13, f"(max |diff| = {diff:.1e})")

# 12-site kagome cluster: full Fock space 4^12 = 16.7 million is too big to
# build by hand, so we compare one sector built from explicit operator
# algebra (apply_c) with the scslib builder.
kag = lattices.kagome().cluster((2, 2), t=t)
T_kag = kag["T"]
Nk = kag["N"]
nup, ndn = 2, 2
Hk, bk = fock.hubbard_hamiltonian(T_kag, U, nup, ndn)
print(f"  kagome 2x2 cluster: N = {Nk} sites, {len(kag['bonds'][1])} NN bonds, "
      f"sector ({nup},{ndn}) dim = {len(bk)}")
# Apply H to a random vector using H = sum T_ij c^dag_i c_j + U n n, built
# from apply_c (single-operator matrix elements only).
psi = np.random.randn(len(bk))
Hpsi = np.zeros_like(psi)
b_m_up = fock.spinful_basis(Nk, nup - 1, ndn)
b_m_dn = fock.spinful_basis(Nk, nup, ndn - 1)
for j in range(Nk):
    for off, bm in ((0, b_m_up), (Nk, b_m_dn)):
        cj = fock.apply_c(psi, bk, bm, j + off, dagger=False)
        for i in range(Nk):
            if T_kag[i, j] != 0:
                Hpsi += T_kag[i, j] * fock.apply_c(cj, bm, bk, i + off, dagger=True)
st = bk.states
docc = sum(((st >> i) & 1) * ((st >> (Nk + i)) & 1) for i in range(Nk))
Hpsi += U * docc * psi
diff = np.abs(Hpsi - Hk @ psi).max()
check("kagome 2x2: H psi from c^dag c algebra == scslib H psi", diff < 1e-12,
      f"(max |diff| = {diff:.1e})")
E_kag, _ = greens.ground_state(Hk)
print(f"  kagome 2x2, U={U}, (2,2): E0 = {E_kag[0]:.6f}")
# U = 0 check: E0 = sum of lowest single-particle levels
eps = np.linalg.eigvalsh(T_kag)
H0, _ = fock.hubbard_hamiltonian(T_kag, 0.0, nup, ndn)
E00 = greens.ground_state(H0)[0][0]
check("U=0: E0 = sum of lowest single-particle levels",
      abs(E00 - (eps[:nup].sum() + eps[:ndn].sum())) < 1e-10,
      f"({E00:.6f} vs {eps[:nup].sum() + eps[:ndn].sum():.6f})")
print(f"  single-particle levels of kagome 2x2 (t=1): {np.round(eps, 6)}")

# ---------------------------------------------------------------- section C
print("\nC. Wick's theorem and the Hartree-Fock energy (6-site ring, half filling)")
st33 = sector_states(6, 3, 3)


def embed(vec, states, dim):
    out = np.zeros(dim, complex)
    out[states] = vec
    return out


def ring_gs(Uval):
    Hs, _ = fock.hubbard_hamiltonian(T_ring, Uval, 3, 3)
    w, v = np.linalg.eigh(Hs.toarray())
    return w[0], embed(v[:, 0], st33, 4 ** 6), w[1] - w[0]


E0_free, gs_free, gap_free = ring_gs(0.0)
print(f"  U=0 ground state energy {E0_free:.6f} (closed shell, gap to next state {gap_free:.3f})")
rho = np.array([[gs_free.conj() @ (cdR[i] @ (cR[j] @ gs_free)) for j in range(12)]
                for i in range(12)])
# four-point function <c^dag_i c^dag_j c_k c_l> vs Wick
err4 = 0.0
for _ in range(60):
    i, j, k, l = np.random.randint(0, 12, 4)
    exact = gs_free.conj() @ (cdR[i] @ (cdR[j] @ (cR[k] @ (cR[l] @ gs_free))))
    wick = rho[i, l] * rho[j, k] - rho[i, k] * rho[j, l]
    err4 = max(err4, abs(exact - wick))
check("Wick: <c+_i c+_j c_k c_l> = rho_il rho_jk - rho_ik rho_jl (U=0, 60 random sets)",
      err4 < 1e-12, f"(max error {err4:.1e})")

E0_U, gs_U, _ = ring_gs(U)
rhoU = np.array([[gs_U.conj() @ (cdR[i] @ (cR[j] @ gs_U)) for j in range(12)]
                 for i in range(12)])
nn = []
for jsite in range(6):
    ex = (gs_U.conj() @ (cdR[0] @ cR[0] @ cdR[jsite] @ cR[jsite] @ gs_U)).real
    wk = (rhoU[0, 0] * rhoU[jsite, jsite] - abs(rhoU[0, jsite]) ** 2).real
    if jsite == 0:
        wk = rhoU[0, 0].real          # n^2 = n for fermions
    nn.append((jsite, ex, wk))
print("  U=4 same-spin <n_0up n_jup>: exact vs Wick(rho_U)  [Wick fails at U>0]")
for jsite, ex, wk in nn:
    print(f"    j={jsite}: exact {ex:.6f}   Wick {wk:.6f}   connected {ex - wk:+.6f}")
dup = (gs_U.conj() @ (cdR[0] @ cR[0] @ cdR[6] @ cR[6] @ gs_U)).real
print(f"  double occupancy <n_0up n_0dn>: U=0 -> 0.250000, U=4 -> {dup:.6f}")

# HF energy of the U=0 Slater determinant evaluated with the U=4 Hamiltonian
E_HF = (gs_free.conj() @ (H_full @ gs_free)).real
E_kin = (gs_free.conj() @ (hubbard_by_hand(T_ring, 0.0)[0] @ gs_free)).real
formula = E_kin + U * sum(rho[i, i].real * rho[6 + i, 6 + i].real for i in range(6))
check("<Phi|H|Phi> = E_kin + U sum_i <n_iu><n_id> for a Slater determinant",
      abs(E_HF - formula) < 1e-12, f"({E_HF:.6f} vs {formula:.6f})")
check("variational bound E_exact(U=4) <= E_HF", E0_U <= E_HF,
      f"(E_exact = {E0_U:.6f}, E_HF = {E_HF:.6f})")

# ---------------------------------------------------------------- section D
print("\nD. Spin operators built from fermions")
Sp = [cdR[i] @ cR[6 + i] for i in range(6)]          # S^+_i = c^dag_iu c_id
Sm = [op.T.conj() for op in Sp]
Sz = [0.5 * (cdR[i] @ cR[i] - cdR[6 + i] @ cR[6 + i]) for i in range(6)]
Sx = [0.5 * (Sp[i] + Sm[i]) for i in range(6)]
Sy = [-0.5j * (Sp[i] - Sm[i]) for i in range(6)]
comm = Sx[0] @ Sy[0] - Sy[0] @ Sx[0] - 1j * Sz[0]
check("[S^x_i, S^y_i] = i S^z_i", abs(comm).max() < 1e-14)
Stot = [sum(S) for S in (Sx, Sy, Sz)]
S2 = sum(S @ S for S in Stot)
cH = H_full @ S2 - S2 @ H_full
check("[H_Hubbard, S_tot^2] = 0", abs(cH).max() < 1e-12, f"(max {abs(cH).max():.1e})")
s2_gs = (gs_U.conj() @ (S2 @ gs_U)).real
check("half-filled ring ground state is a singlet: <S^2> = 0", abs(s2_gs) < 1e-10,
      f"(<S^2> = {s2_gs:.2e})")
Si = sum(S @ S for S in (Sx[0], Sy[0], Sz[0]))
m2 = (gs_U.conj() @ (Si @ gs_U)).real
print(f"  local moment <S_0^2> = {m2:.6f} (U=0 value 3/8 = 0.375, U->inf value 3/4)")

# ---------------------------------------------------------------- section E
print("\nE. Particle-hole transformation")


def spectrum(T, Uval, a, bdn):
    H, _ = fock.hubbard_hamiltonian(T, Uval, a, bdn)
    return np.linalg.eigvalsh(H.toarray())


# bipartite ring: spec(a,b) = spec(N-a, N-b) + U (a + b - N)
a_, b_ = 2, 1
lhs = spectrum(T_ring, U, a_, b_)
rhs = spectrum(T_ring, U, 6 - a_, 6 - b_) + U * (a_ + b_ - 6)
check("ring: spec(2,1) = spec(4,5) + U(a+b-N)", np.allclose(lhs, rhs),
      f"(E0: {lhs[0]:.6f} vs {rhs[0]:.6f})")
# kagome (non-bipartite): the transformation maps T -> -T
a_, b_ = 1, 2
lhs = spectrum(T_kag, U, a_, b_)
rhs_same = spectrum(T_kag, U, Nk - a_, Nk - b_) + U * (a_ + b_ - Nk)
rhs_flip = spectrum(-T_kag, U, Nk - a_, Nk - b_) + U * (a_ + b_ - Nk)
d_same = np.abs(lhs - rhs_same).max()
d_flip = np.abs(lhs - rhs_flip).max()
check("kagome: spec(T;1,2) = spec(-T;11,10) + U(a+b-N)", d_flip < 1e-9,
      f"(max diff {d_flip:.1e})")
check("kagome: the same identity with +T fails (not bipartite)", d_same > 1e-3,
      f"(max diff {d_same:.3f})")

# ---------------------------------------------------------------- section F
print("\nF. Hilbert-space dimensions")
Ns = np.array([3, 6, 9, 12, 18, 24, 27, 36, 48])
fock_dim = 4.0 ** Ns
hub_dim = np.array([comb(int(n), int(n) // 2) ** 2 for n in Ns], float)
spin_dim = np.array([comb(int(n), int(n) // 2) for n in Ns], float)
print("   N   4^N            Hubbard (N/2,N/2)    spin-1/2 S^z=0    one Hubbard vector")
for n, f, h, s_ in zip(Ns, fock_dim, hub_dim, spin_dim):
    mem = h * 8 / 2 ** 30
    print(f"  {n:2d}  {f:12.3e}   {h:14.4e}      {s_:12.4e}      {mem:10.3e} GiB")
check("12-site kagome Hubbard sector dim C(12,6)^2 = 853776", comb(12, 6) ** 2 == 853776)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].semilogy(Ns, fock_dim, "o-", label=r"full Fock space $4^N$")
ax[0].semilogy(Ns, hub_dim, "s-", label=r"Hubbard, $N_\uparrow=N_\downarrow=N/2$")
ax[0].semilogy(Ns, spin_dim, "^-", label=r"spin-1/2, $S^z_{tot}=0$")
ax[0].axhline(1e9, color="k", ls="--", lw=1)
ax[0].text(3, 2e9, "~1e9: one vector = 8 GB (complex: 16 GB)", fontsize=9)
for n in (12, 18, 27, 36):
    ax[0].axvline(n, color="C3", lw=0.6, alpha=0.5)
ax[0].set_xlabel("number of sites N (kagome clusters marked in red)")
ax[0].set_ylabel("Hilbert-space dimension")
ax[0].set_title("Exponential wall")
ax[0].legend(fontsize=9)

# Wick test panel: connected same-spin density correlation vs U on the ring
Us = np.linspace(0, 10, 11)
conn1, dbl = [], []
for Uv in Us:
    E, g_, _ = ring_gs(Uv)
    r = np.array([[g_.conj() @ (cdR[i] @ (cR[j] @ g_)) for j in range(12)] for i in range(12)])
    ex = (g_.conj() @ (cdR[0] @ cR[0] @ cdR[1] @ cR[1] @ g_)).real
    wk = (r[0, 0] * r[1, 1] - abs(r[0, 1]) ** 2).real
    conn1.append(ex - wk)
    dbl.append((g_.conj() @ (cdR[0] @ cR[0] @ cdR[6] @ cR[6] @ g_)).real)
ax[1].plot(Us, dbl, "o-", label=r"$\langle n_{0\uparrow}n_{0\downarrow}\rangle$ (exact)")
ax[1].axhline(0.25, color="C0", ls=":", lw=1, label="Slater determinant: 1/4")
ax[1].plot(Us, conn1, "s-", label=r"same-spin NN: exact $-$ Wick")
ax[1].set_xlabel("U / t")
ax[1].set_title("6-site Hubbard ring, half filling")
ax[1].legend(fontsize=9)
savefig(fig, 1, "hilbert_and_wick")
print(f"  double occupancy at U = 10: {dbl[-1]:.4f};  connected NN same-spin "
      f"correlation at U = 10: {conn1[-1]:+.4f}")

print(f"\nAll checks passed in {time.time() - t_start:.1f} s")
