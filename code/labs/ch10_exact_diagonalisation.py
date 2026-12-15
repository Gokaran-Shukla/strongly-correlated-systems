"""Lab 10 - Exact diagonalisation with symmetries and the Lanczos algorithm.

What this script does
---------------------
Part A  Momentum-resolved ED of the spin-1/2 Heisenberg ring (L = 20) written
        from scratch: bit-coded basis with fixed S^z, translation orbits,
        representatives, Bloch states and the block Hamiltonians H(k).
        Checks: union of all H(k) spectra = spectrum of the full S^z block
        (L = 12); ground-state momentum from the Marshall sign rule; energy
        per site against the Bethe-ansatz value 1/4 - ln 2.
Part B  The same machinery for the spinful Hubbard ring, including the
        fermionic sign of a translation.  Checked against scslib's plain ED.
Part C  A home-made Lanczos with and without reorthogonalisation:
        convergence of the lowest Ritz value and the appearance of ghost
        copies of converged eigenvalues when orthogonality is lost.
Part D  Dynamical spin structure factor S^zz(q, w) of the L = 20 ring from
        continued fractions, compared with the des Cloizeaux-Pearson
        lower edge w_L(q) = (pi/2) |sin q|.
Part E  Kagome Heisenberg antiferromagnet on 12- and 18-site tori:
        ground-state energy per site, spin gap and the number of singlets
        below the first triplet.

Run from the repository root:   python3 code/labs/ch10_exact_diagonalisation.py
"""
import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from scslib import lattices, fock, greens
from scslib.plotting import savefig, plt

T0 = time.time()
rng = np.random.default_rng(10)
E_BETHE = 0.25 - np.log(2.0)          # energy per site of the infinite chain


# =====================================================================
#  Part A: translation symmetry for a spin ring
# =====================================================================
def fixed_weight_states(L, n):
    """All L-bit integers with exactly n bits set, in increasing order."""
    s = np.array([sum(1 << m for m in c) for c in combinations(range(L), n)],
                 dtype=np.int64)
    return np.sort(s)


def translate(s, L, r=1):
    """Cyclic translation T^r: the bit on site i moves to site i + r."""
    mask = (1 << L) - 1
    r %= L
    return ((s << r) | (s >> (L - r))) & mask


class TranslationBasis:
    """Orbits of the translation group acting on a list of bit states.

    For every state s we store
      rep[s]   the representative (smallest integer in the orbit),
      shift[s] the number l of translations with T^l s = rep,
      R(rep)   the period: smallest R > 0 with T^R rep = rep.
    ``sign_fn(s, L)`` (optional) returns the fermionic sign of one
    translation acting on s; it is None for spins.
    """

    def __init__(self, states, L, sign_fn=None):
        self.L = L
        self.states = states
        n = len(states)
        orbit = np.empty((L + 1, n), dtype=np.int64)
        sgn = np.ones((L + 1, n), dtype=np.int64)     # sign of T^r acting on s
        cur, acc = states.copy(), np.ones(n, dtype=np.int64)
        for r in range(L + 1):
            orbit[r] = cur
            sgn[r] = acc
            if sign_fn is not None:
                acc = acc * sign_fn(cur, L)
            cur = self.T(cur)
        self.shift = np.argmin(orbit[:L], axis=0)      # T^l s = rep
        self.rep = orbit[self.shift, np.arange(n)]
        self.tsign = sgn[self.shift, np.arange(n)]     # sign of T^l on s
        reps = np.unique(self.rep)
        # period R (smallest r > 0 with T^r a = a) and the sign of T^R on a
        idx = np.searchsorted(states, reps)
        per = np.full(len(reps), L)
        sper = sgn[L, idx].copy()
        for r in range(L - 1, 0, -1):                  # smallest r wins
            hit = orbit[r, idx] == reps
            per[hit] = r
            sper[hit] = sgn[r, idx][hit]
        self.reps, self.period, self.psign = reps, per, sper
        self.full_index = {}

    def T(self, s):
        return translate(s, self.L)

    def sector(self, m):
        """Representatives allowed at k = 2 pi m / L.

        |a,k> = N^-1/2 sum_r e^{-ikr} T^r |a>  is non-zero iff
        e^{-ikR} * sign(T^R a) = 1."""
        k = 2 * np.pi * m / self.L
        ph = np.exp(-1j * k * self.period) * self.psign
        ok = np.abs(ph - 1.0) < 1e-9
        return self.reps[ok], self.period[ok]


class SpinRingBasis(TranslationBasis):
    def __init__(self, L, nup):
        super().__init__(fixed_weight_states(L, nup), L)
        self.mask = (1 << L) - 1


def heisenberg_k_block(tb, m, J=1.0):
    """H(k) of H = J sum_i S_i . S_{i+1} on a ring, k = 2 pi m / L.

    Off-diagonal element (derivation in Sec. 10.3):
      <b,k|H|a,k> = (J/2) e^{-ikl} sqrt(R_a / R_b),
    where b = T^l (flipped a) is the representative of the flipped state."""
    L = tb.L
    k = 2 * np.pi * m / L
    reps, per = tb.sector(m)
    dim = len(reps)
    pos = {int(r): n for n, r in enumerate(reps)}
    # diagonal part: J/4 (#parallel - #antiparallel bonds)
    diag = np.zeros(dim)
    rows, cols, vals = [np.arange(dim)], [np.arange(dim)], []
    sidx = np.searchsorted(tb.states, reps)
    for i in range(L):
        j = (i + 1) % L
        bi, bj = (reps >> i) & 1, (reps >> j) & 1
        diag += np.where(bi == bj, 0.25 * J, -0.25 * J)
        flip = bi != bj
        a = np.nonzero(flip)[0]
        s2 = reps[a] ^ ((1 << i) | (1 << j))
        n2 = np.searchsorted(tb.states, s2)
        b_rep, l = tb.rep[n2], tb.shift[n2]
        bpos = np.array([pos.get(int(x), -1) for x in b_rep], dtype=int)
        ok = bpos >= 0
        rows.append(bpos[ok]); cols.append(a[ok])
        vals.append(0.5 * J * np.exp(-1j * k * l[ok])
                    * np.sqrt(per[a[ok]] / per[bpos[ok]]))
    vals = [diag] + vals
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(dim, dim))
    return H, reps, per


def lowest(H, k=1):
    """Lowest eigenpairs of a (possibly complex) Hermitian sparse matrix."""
    if H.shape[0] <= 600:
        w, v = np.linalg.eigh(H.toarray())
        return w[:k], v[:, :k]
    w, v = spla.eigsh(H, k=k, which="SA", tol=1e-12)
    o = np.argsort(w)
    return w[o], v[:, o]


print("=" * 70)
print("Part A: momentum-resolved ED of the Heisenberg ring")
print("=" * 70)

# --- check 1: union of k-block spectra = full S^z = 0 spectrum (L = 12)
L = 12
tb = SpinRingBasis(L, L // 2)
spec_k = []
for m in range(L):
    H, reps, per = heisenberg_k_block(tb, m)
    assert np.allclose(H.toarray(), H.toarray().conj().T), "H(k) not Hermitian"
    spec_k.append(np.linalg.eigvalsh(H.toarray()))
spec_k = np.sort(np.concatenate(spec_k))
bonds = [(i, (i + 1) % L) for i in range(L)]
Hfull, _ = fock.heisenberg_hamiltonian(bonds, L, nup=L // 2)
spec_full = np.linalg.eigvalsh(Hfull.toarray())
print(f"L=12: sum of block dims = {len(spec_k)}  vs  full S^z=0 dim = {len(spec_full)}")
assert len(spec_k) == len(spec_full)
assert np.allclose(spec_k, spec_full, atol=1e-10)
print("check passed: union of the 12 momentum blocks reproduces the full spectrum")

# --- production run L = 20
L = 20
t1 = time.time()
tb20 = SpinRingBasis(L, L // 2)
tb20_up = SpinRingBasis(L, L // 2 + 1)
print(f"L=20: S^z=0 dim = {len(tb20.states)}, number of orbits = {len(tb20.reps)}")
E_s0, E_s1, dims, gs_vecs = [], [], [], {}
blocks = {}
for m in range(L // 2 + 1):
    H, reps, per = heisenberg_k_block(tb20, m)
    blocks[m] = (H, reps, per)
    w, v = lowest(H, 2)
    E_s0.append(w); dims.append(H.shape[0]); gs_vecs[m] = v[:, 0]
    H1, _, _ = heisenberg_k_block(tb20_up, m)
    E_s1.append(lowest(H1, 1)[0][0])
E_s0, E_s1 = np.array(E_s0), np.array(E_s1)
m0 = int(np.argmin(E_s0[:, 0]))
E0 = E_s0[m0, 0]
print(f"block dimensions for m = 0..10: {dims}")
print(f"ground state: E0 = {E0:.10f}, E0/L = {E0 / L:.8f}, momentum k = 2pi*{m0}/{L}")
print(f"Bethe ansatz (L -> inf): e = 1/4 - ln 2 = {E_BETHE:.8f}")
fs = E_BETHE - np.pi ** 2 / (12 * L ** 2)
print(f"with CFT correction -pi^2/(12 L^2): {fs:.8f}  (log corrections remain)")
assert m0 == 0, "Marshall: GS momentum must be 0 for L/2 even"
assert abs(E0 / L - fs) < 2e-3
print("check passed: GS momentum k = 0 (Marshall, L/2 even) and E0/L within 2e-3 of CFT estimate")
gap_triplet = E_s1 - E0
m_t = int(np.argmin(E_s1))
print(f"lowest triplet at k = 2pi*{m_t}/{L}, gap = {gap_triplet[m_t]:.6f}")
assert m_t == L // 2
print("check passed: lowest triplet at k = pi (spinon pair continuum edge)")
print(f"time for Part A: {time.time() - t1:.1f} s")

ks = 2 * np.pi * np.arange(L // 2 + 1) / L
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot(ks, E_s0[:, 0] - E0, "o", label=r"lowest $S^z=0$ level")
ax.plot(ks, E_s1 - E0, "s", mfc="none", label=r"lowest $S^z=1$ level")
qq = np.linspace(0, np.pi, 200)
ax.plot(qq, np.pi / 2 * np.abs(np.sin(qq)), "k-", lw=1,
        label=r"$\frac{\pi}{2}|\sin k|$ (dCP, $L\to\infty$)")
ax.plot(qq, np.pi * np.abs(np.sin(qq / 2)), "k--", lw=1,
        label=r"$\pi|\sin(k/2)|$ (upper edge)")
ax.set_xlabel("momentum $k$"); ax.set_ylabel(r"$E - E_0$  ($J$)")
ax.set_title(f"Heisenberg ring, L = {L}")
ax.legend(fontsize=8)
savefig(fig, 10, "heisenberg_ring_k_spectrum")


# =====================================================================
#  Part B: Hubbard ring with translation symmetry (fermion signs)
# =====================================================================
print("=" * 70)
print("Part B: Hubbard ring with translations")
print("=" * 70)


def hubbard_sign_T(s, L):
    """Fermionic sign of one translation acting on a spinful state.

    For each spin species with n particles the operator of site L-1
    becomes the operator of site 0 and must be moved to the front of the
    ordered product: n - 1 transpositions."""
    mask = (1 << L) - 1
    sign = np.ones(len(s), dtype=np.int64)
    for part in (s & mask, s >> L):
        n = np.array([bin(int(x)).count("1") for x in part])
        last = (part >> (L - 1)) & 1
        sign *= np.where((last == 1) & ((n - 1) % 2 == 1), -1, 1)
    return sign


class HubbardRingBasis(TranslationBasis):
    def __init__(self, L, nup, ndn):
        ups = fixed_weight_states(L, nup)
        dns = fixed_weight_states(L, ndn)
        states = np.sort((ups[:, None] | (dns[None, :] << L)).ravel())
        self.Ls = L
        super().__init__(states, L, sign_fn=hubbard_sign_T)

    def T(self, s):
        L = self.Ls
        mask = (1 << L) - 1
        return translate(s & mask, L) | (translate(s >> L, L) << L)


def popcount_arr(x):
    return np.array([bin(int(v)).count("1") for v in x])


def hubbard_k_block(tb, m, t=1.0, U=4.0):
    """H(k) of H = -t sum_{i,s} (c^dag_{i+1,s} c_{i,s} + h.c.) + U sum n_up n_dn."""
    L = tb.Ls
    k = 2 * np.pi * m / L
    reps, per = tb.sector(m)
    dim = len(reps)
    pos = {int(r): n for n, r in enumerate(reps)}
    mask = (1 << L) - 1
    diag = U * popcount_arr((reps & mask) & (reps >> L)).astype(float)
    rows, cols, vals = [np.arange(dim)], [np.arange(dim)], [diag]
    for off in (0, L):                       # spin up block, spin down block
        for i in range(L):
            j = (i + 1) % L
            for src, dst in ((i, j), (j, i)):
                ms, md = src + off, dst + off
                can = (((reps >> ms) & 1) == 1) & (((reps >> md) & 1) == 0)
                a = np.nonzero(can)[0]
                s = reps[a]
                # Jordan-Wigner sign: occupied modes strictly between ms and md
                lo, hi = min(ms, md), max(ms, md)
                between = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
                sg = np.where(popcount_arr(s & between) % 2 == 1, -1.0, 1.0)
                s2 = s ^ (1 << ms) ^ (1 << md)
                n2 = np.searchsorted(tb.states, s2)
                b_rep, l, ts = tb.rep[n2], tb.shift[n2], tb.tsign[n2]
                bpos = np.array([pos.get(int(x), -1) for x in b_rep], dtype=int)
                ok = bpos >= 0
                rows.append(bpos[ok]); cols.append(a[ok])
                vals.append(-t * sg[ok] * ts[ok] * np.exp(-1j * k * l[ok])
                            * np.sqrt(per[a[ok]] / per[bpos[ok]]))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(dim, dim))
    return H


Lh, Uh = 6, 4.0
tbh = HubbardRingBasis(Lh, Lh // 2, Lh // 2)
spec_k = []
for m in range(Lh):
    H = hubbard_k_block(tbh, m, U=Uh)
    assert np.allclose(H.toarray(), H.toarray().conj().T)
    spec_k.append(np.linalg.eigvalsh(H.toarray()))
spec_k = np.sort(np.concatenate(spec_k))
cl = lattices.chain().cluster((Lh,), t=1.0)
Hh, _ = fock.hubbard_hamiltonian(cl["T"], Uh, Lh // 2, Lh // 2)
spec_full = np.linalg.eigvalsh(Hh.toarray())
assert np.allclose(spec_k, spec_full, atol=1e-9)
print(f"L=6 Hubbard ring, U={Uh}: union of 6 k-blocks ({len(spec_k)} states) = full spectrum")
print("check passed: fermionic translation signs are right")

Lh = 10
t1 = time.time()
tbh = HubbardRingBasis(Lh, Lh // 2, Lh // 2)
Eh = []
for m in range(Lh // 2 + 1):
    H = hubbard_k_block(tbh, m, U=Uh)
    Eh.append(lowest(H, 1)[0][0])
Eh = np.array(Eh)
print(f"L=10 Hubbard ring, half filling, U={Uh}: full dim = {len(tbh.states)}")
print("lowest energy per momentum sector m = 0..5:", np.round(Eh, 6))
mh = int(np.argmin(Eh))
print(f"ground state E0 = {Eh[mh]:.8f} (E0/L = {Eh[mh] / Lh:.6f}) at k = 2pi*{mh}/{Lh}"
      f"  [{time.time() - t1:.1f} s]")
# For N_sigma = 5 (odd) the closed-shell condition gives a k = 0 ground state.
assert mh == 0
print("check passed: closed-shell (N_sigma odd) Hubbard ring has a k = 0 ground state")


# =====================================================================
#  Part C: Lanczos convergence, ghosts and reorthogonalisation
# =====================================================================
print("=" * 70)
print("Part C: Lanczos with and without reorthogonalisation")
print("=" * 70)


def lanczos(H, v0, nsteps, reorth=False):
    """Plain Lanczos; returns alpha, beta (and Krylov vectors if reorth).

    With reorth=True every new vector is Gram-Schmidt orthogonalised
    (twice) against all previous ones: 'full reorthogonalisation'."""
    v = v0 / np.linalg.norm(v0)
    V = [v] if reorth else None
    alpha, beta = [], []
    vprev, b = np.zeros_like(v), 0.0
    for n in range(nsteps):
        w = H @ v - b * vprev
        a = np.vdot(v, w).real
        w = w - a * v
        if reorth:
            for _ in range(2):
                for u in V:
                    w = w - np.vdot(u, w) * u
        b = np.linalg.norm(w)
        alpha.append(a); beta.append(b)
        vprev, v = v, w / b
        if reorth:
            V.append(v)
    return np.array(alpha), np.array(beta[:-1])


def ritz(alpha, beta, n):
    Tn = np.diag(alpha[:n]) + np.diag(beta[:n - 1], 1) + np.diag(beta[:n - 1], -1)
    return np.linalg.eigvalsh(Tn)


Hk0 = blocks[0][0]
ex = np.sort(spla.eigsh(Hk0, k=6, which="SA", tol=1e-13)[0])
v0 = rng.normal(size=Hk0.shape[0]) + 0j
nmax = 260
a_pl, b_pl = lanczos(Hk0, v0, nmax, reorth=False)
a_ro, b_ro = lanczos(Hk0, v0, 140, reorth=True)
steps = np.arange(2, nmax + 1)
err_pl = np.array([ritz(a_pl, b_pl, n)[0] - ex[0] for n in steps])
steps_ro = np.arange(2, 141)
err_ro = np.array([ritz(a_ro, b_ro, n)[0] - ex[0] for n in steps_ro])
n_conv = int(steps[np.argmax(err_pl < 1e-10)])
print(f"k=0 block of L=20 ring: dim {Hk0.shape[0]}, exact lowest levels {np.round(ex[:3], 8)}")
print(f"plain Lanczos reaches |E - E0| < 1e-10 after {n_conv} steps")


def count_copies(vals, target, tol=1e-8):
    return int(np.sum(np.abs(vals - target) < tol))


ghost_pl = [count_copies(ritz(a_pl, b_pl, n), ex[0]) for n in steps]
ghost_ro = [count_copies(ritz(a_ro, b_ro, n), ex[0]) for n in steps_ro]
print(f"copies of E0 among Ritz values after {nmax} plain steps: {ghost_pl[-1]}")
print(f"copies of E0 among Ritz values after 140 reorthogonalised steps: {ghost_ro[-1]}")
assert ghost_pl[-1] >= 2, "expected ghost copies without reorthogonalisation"
assert ghost_ro[-1] == 1
assert err_ro[-1] < 1e-10
print("check passed: ghosts appear without reorthogonalisation, none with it")

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
axs[0].semilogy(steps, np.maximum(err_pl, 1e-16), label="plain Lanczos")
axs[0].semilogy(steps_ro, np.maximum(err_ro, 1e-16), "--", label="full reorthogonalisation")
axs[0].set_xlabel("Lanczos steps $n$"); axs[0].set_ylabel(r"$E^{(n)}_0 - E_0$")
axs[0].set_title("ground-state convergence"); axs[0].legend()
axs[1].step(steps, ghost_pl, where="post", label="plain Lanczos")
axs[1].step(steps_ro, ghost_ro, "--", where="post", label="full reorthogonalisation")
axs[1].set_xlabel("Lanczos steps $n$")
axs[1].set_ylabel(r"Ritz values within $10^{-8}$ of $E_0$")
axs[1].set_title("ghost copies of the ground state"); axs[1].legend()
savefig(fig, 10, "lanczos_convergence")


# =====================================================================
#  Part D: S^zz(q, w) from continued fractions
# =====================================================================
print("=" * 70)
print("Part D: dynamical structure factor by continued fractions")
print("=" * 70)
L = 20
sts = tb20.states
nst = len(sts)
psi0_k, reps0, per0 = gs_vecs[0], blocks[0][1], blocks[0][2]
# embed the k=0 ground state in the full S^z=0 basis:  <s|b,k> = e^{ikl}/sqrt(R_b)
rep_pos0 = np.searchsorted(reps0, tb20.rep)
psi_full = psi0_k[rep_pos0] / np.sqrt(per0[rep_pos0])        # k = 0: no phase
assert abs(np.linalg.norm(psi_full) - 1) < 1e-10
szj = np.array([((sts >> j) & 1) - 0.5 for j in range(L)])     # (L, nst)
omega = np.linspace(0, 3.5, 700)
eta = 0.05
Sqw, w_low, weights, first_mom = [], [], [], []
for m in range(1, L // 2 + 1):
    q = 2 * np.pi * m / L
    # S^z_q = L^-1/2 sum_j e^{-iqj} S^z_j raises the momentum by q,
    # because T S^z_j T^-1 = S^z_{j+1} and T|k> = e^{ik}|k>.
    phase = np.exp(-1j * q * np.arange(L)) / np.sqrt(L)
    phi_full = (phase @ szj) * psi_full                       # S^z_q |GS>
    H, reps, per = blocks[m]
    # project onto |b,q>:  <b,q|s> = e^{-iql}/sqrt(R_b)
    rp = np.searchsorted(reps, tb20.rep)
    inside = (rp < len(reps)) & (reps[np.minimum(rp, len(reps) - 1)] == tb20.rep)
    phi_k = np.zeros(len(reps), complex)
    np.add.at(phi_k, rp[inside],
              np.exp(-1j * q * tb20.shift[inside]) / np.sqrt(per[rp[inside]])
              * phi_full[inside])
    assert abs(np.linalg.norm(phi_k) - np.linalg.norm(phi_full)) < 1e-8
    nrm2, a, b = greens.lanczos_coefficients(H, phi_k, niter=150)
    G = greens.continued_fraction(omega + E0 + 1j * eta, nrm2, a, b)
    Sqw.append(-G.imag / np.pi)
    weights.append(nrm2)
    first_mom.append(nrm2 * (a[0] - E0))          # <phi|(H - E0)|phi>
    w_low.append(np.linalg.eigvalsh(np.diag(a) + np.diag(b, 1) + np.diag(b, -1))[0] - E0)
Sqw = np.array(Sqw)
qs = 2 * np.pi * np.arange(1, L // 2 + 1) / L
print("q/pi    S(q) = <S^z_-q S^z_q>    lowest pole w_min    (pi/2) sin q")
for q, wt, wl in zip(qs, weights, w_low):
    print(f"{q / np.pi:5.2f}   {wt:10.5f}             {wl:8.5f}         {np.pi / 2 * np.sin(q):8.5f}")
# Zeroth moment: total weight = static S(q) = sum_r e^{iqr} <S^z_0 S^z_r>
p0 = np.abs(psi_full) ** 2
czz = np.array([np.sum(p0 * szj[0] * szj[r]) for r in range(L)])
Sq_real = np.array([np.sum(np.cos(q * np.arange(L)) * czz) for q in qs])
print(f"zeroth moment: max |weight - sum_r e^(iqr) <S^z_0 S^z_r>| = "
      f"{np.max(np.abs(np.array(weights) - Sq_real)):.2e}")
assert np.allclose(weights, Sq_real, atol=1e-10)
# First moment (f-sum rule): int w S(q,w) dw = -(2/3)(1 - cos q) E0/L
first = np.array(first_mom)
fsum = -(2.0 / 3.0) * (1 - np.cos(qs)) * E0 / L
print(f"f-sum rule: max |first moment - (-(2/3)(1-cos q) E0/L)| = {np.max(np.abs(first - fsum)):.2e}")
assert np.allclose(first, fsum, atol=1e-8)
print("check passed: zeroth and first frequency moments (static S(q), f-sum rule)")
assert abs(w_low[-1] - gap_triplet[L // 2]) < 1e-6
print("check passed: lowest S^zz pole at q=pi equals the triplet gap of Part A")

fig, ax = plt.subplots(figsize=(6, 4.2))
pc = ax.pcolormesh(qs / np.pi, omega, np.log10(Sqw.T + 1e-3), shading="nearest", cmap="magma")
ax.plot(qq / np.pi, np.pi / 2 * np.sin(qq), "c-", lw=1, label=r"$\frac{\pi}{2}\sin q$")
ax.plot(qq / np.pi, np.pi * np.sin(qq / 2), "c--", lw=1, label=r"$\pi\sin(q/2)$")
ax.set_xlabel(r"$q/\pi$"); ax.set_ylabel(r"$\omega$ ($J$)")
ax.set_title(r"$\log_{10} S^{zz}(q,\omega)$, L = 20, $\eta=0.05$")
fig.colorbar(pc, ax=ax); ax.legend(loc="upper left", fontsize=8)
savefig(fig, 10, "heisenberg_Sqw")


# =====================================================================
#  Part E: kagome Heisenberg antiferromagnet, 12 and 18 sites
# =====================================================================
print("=" * 70)
print("Part E: kagome Heisenberg antiferromagnet")
print("=" * 70)


def heisenberg_vectorised(bonds, N, nup, J=1.0):
    """H = J sum_<ij> S_i . S_j in the S^z = nup - N/2 block, vectorised over states.

    Same matrix as fock.heisenberg_hamiltonian (which loops in pure Python),
    but built bond by bond with numpy so that 18-site clusters take ~1 s."""
    st = fixed_weight_states(N, nup)
    dim = len(st)
    diag = np.zeros(dim)
    rows, cols, vals = [], [], []
    for i, j in bonds:
        bi, bj = (st >> i) & 1, (st >> j) & 1
        diag += np.where(bi == bj, 0.25 * J, -0.25 * J)
        a = np.nonzero(bi != bj)[0]
        b = np.searchsorted(st, st[a] ^ ((1 << i) | (1 << j)))
        rows.append(b); cols.append(a); vals.append(np.full(len(a), 0.5 * J))
    rows.append(np.arange(dim)); cols.append(np.arange(dim)); vals.append(diag)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(dim, dim))


kag = lattices.kagome()
results = {}
for Lc in [(2, 2), (3, 2)]:
    t1 = time.time()
    cl = kag.cluster(Lc, t=1.0)
    N = cl["N"]
    bonds = cl["bonds"][1]
    assert len(bonds) == 2 * N and len(set(bonds)) == len(bonds), "bond multiplicity"
    H0 = heisenberg_vectorised(bonds, N, N // 2)
    H1 = heisenberg_vectorised(bonds, N, N // 2 + 1)
    if N == 12:   # cross-check the vectorised builder against scslib
        Href, _ = fock.heisenberg_hamiltonian(bonds, N, nup=N // 2)
        assert abs(H0 - Href).max() < 1e-12
        print("check passed: vectorised builder = scslib heisenberg_hamiltonian (N = 12)")
    if N > 12:
        w0 = np.sort(spla.eigsh(H0, k=20, which="SA", tol=1e-10)[0])
        w1 = np.sort(spla.eigsh(H1, k=3, which="SA", tol=1e-10)[0])
    else:
        w0 = np.linalg.eigvalsh(H0.toarray())
        w1 = np.linalg.eigvalsh(H1.toarray())
    gap = w1[0] - w0[0]
    nsing = int(np.sum(w0 < w1[0] - 1e-8)) - 1     # singlets strictly between GS and triplet
    assert nsing < len(w0) - 2, "need more eigenvalues to count the singlets"
    results[N] = (w0[0] / N, gap, nsing)
    print(f"N = {N:2d} ({Lc[0]}x{Lc[1]} torus, {len(bonds)} bonds): E0/N = {w0[0] / N:.6f} J,"
          f" spin gap = {gap:.6f} J, singlets below triplet (excluding GS) = {nsing}"
          f"  [{time.time() - t1:.1f} s]")
    # bound: each triangle has E >= -3/4 J and the 2N/3 triangles cover all bonds
    assert w0[0] / N >= -0.5 - 1e-12
    assert w0[0] / N < -0.375                 # below the classical value -J/4 * 3/2
    results[f"spec{N}"] = (w0 - w0[0], w1 - w0[0])
print("check passed: -1/2 <= E0/N (triangle bound) and E0/N < classical -0.375")

fig, ax = plt.subplots(figsize=(5, 4))
for x, N in enumerate([12, 18]):
    s0, s1 = results[f"spec{N}"]
    s0 = s0[s0 < 1.2]
    ax.hlines(s0, x - 0.3, x - 0.02, color="C0")
    ax.hlines(s1[s1 < 1.2], x + 0.02, x + 0.3, color="C3")
ax.set_xticks([0, 1]); ax.set_xticklabels(["N = 12", "N = 18"])
ax.set_ylabel(r"$E - E_0$ ($J$)")
ax.set_title(r"kagome HAF: $S^z=0$ (blue) and $S^z=1$ (red) levels")
savefig(fig, 10, "kagome_spectra")

print(f"total runtime {time.time() - T0:.1f} s wall, {time.process_time():.1f} s CPU")
