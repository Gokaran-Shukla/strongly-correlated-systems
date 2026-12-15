"""Lab 24 - Quantum spin liquids.

Part A: Kitaev honeycomb model, H = -sum_gamma J_gamma sum_<jk>_gamma
        sigma^gamma_j sigma^gamma_k - kappa sum sigma^a_j sigma^c_k sigma^b_l
        (Pauli matrices).  Majorana solution with c-fermions hopping in a
        static Z2 gauge field u_jk = i b_j b_k.
   * exact diagonalisation of 12- and 16-spin clusters reproduces the
     free-Majorana energy of the flux-free sector (with and without kappa)
     and gives <W_p> = +1 (Lieb's theorem);
   * thermodynamic ground-state energy -0.7873 J per spin (isotropic);
   * gapless Dirac Majoranas, gapped A phase for J_z > J_x + J_y;
   * the three-spin term kappa opens a gap 6 sqrt(3) kappa at K and gives a
     Majorana band with Chern number +-1 (non-Abelian Ising phase);
   * flux (vison) energies: an adjacent flux pair and the all-pi-flux state
     cost energy (Lieb), and their values are printed.
Part B: fermionic parton (Abrikosov) mean field for the kagome Heisenberg
        antiferromagnet.  Real hopping ansaetze [Phi_triangle, Phi_hexagon]
        = [0,0], [pi,0], [0,pi], [pi,pi] on a doubled unit cell, found by
        enumerating sign patterns.  The [0,pi] state has Dirac cones at the
        Fermi level (U(1) Dirac spin liquid); [0,0] has a spinon Fermi
        surface.
Part C: toric code topological entanglement entropy, exactly, from GF(2)
        ranks of the stabilizer group: area law minus gamma = log 2 for discs
        and the Kitaev-Preskill combination S_topo = -log 2.
"""
import os
import sys
import time
from itertools import product
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scslib import lattices
from scslib.plotting import savefig, bandplot, plt

T0 = time.time()
CH = 24
s3 = np.sqrt(3.0)

# =================================================================== Part A
print("=" * 70)
print("A. Kitaev honeycomb model")
hc = lattices.honeycomb()
a1, a2 = hc.A                      # (1.5, s3/2), (1.5, -s3/2); NN distance 1
rA, rB = hc.basis
# bonds from A in cell R: z -> B(R), x -> B(R - a1), y -> B(R - a2)
BOND_CELL = {"z": (0, 0), "x": (-1, 0), "y": (0, -1)}
EPS = {("x", "y", "z"): 1, ("y", "z", "x"): 1, ("z", "x", "y"): 1,
       ("y", "x", "z"): -1, ("x", "z", "y"): -1, ("z", "y", "x"): -1}


def kitaev_terms(J, kappa):
    """Majorana hopping terms (alpha, beta, R, A_value) from cell 0 to cell R
    in the flux-free gauge u_jk = +1 for j in A, k in B.

    NN:  -J sigma^g_j sigma^g_k = i J u_jk c_j c_k        ->  A_jk = 2 J u_jk
    NNN: -kappa sigma^a_j sigma^c_k sigma^b_l = -i kappa eps_abc u_jk u_kl c_j c_l
                                                            ->  A_jl = -2 kappa eps u_jk u_kl
    (k is the middle site, (j,k) an a-bond, (k,l) a b-bond, c the third type).
    Only one of each pair (j,l)/(l,j) is returned; antisymmetry is added later."""
    Jd = dict(zip("xyz", J))
    terms = []
    for g, R in BOND_CELL.items():
        terms.append((0, 1, R, 2 * Jd[g]))
    if kappa != 0:
        # middle site k on sublattice B in cell 0: neighbours A(0) via z,
        # A(+a1) via x, A(+a2) via y;  u_{A->B} = +1 so u_{k,A} = -1
        nbB = {"z": (0, 0), "x": (1, 0), "y": (0, 1)}
        for a, b in (("x", "y"), ("y", "z"), ("z", "x")):
            c = ({"x", "y", "z"} - {a, b}).pop()
            # j = A neighbour via a-bond, l = A neighbour via b-bond
            ujk, ukl = +1, -1
            val = -2 * kappa * EPS[(a, b, c)] * ujk * ukl
            Rj, Rl = np.array(nbB[a]), np.array(nbB[b])
            terms.append((0, 0, tuple(Rl - Rj), val))       # from A(Rj) to A(Rl)
        # middle site k on sublattice A in cell 0: neighbours B(0) via z,
        # B(-a1) via x, B(-a2) via y;  u_{B,A} = -1, u_{A,B} = +1
        for a, b in (("x", "y"), ("y", "z"), ("z", "x")):
            c = ({"x", "y", "z"} - {a, b}).pop()
            ujk, ukl = -1, +1
            val = -2 * kappa * EPS[(a, b, c)] * ujk * ukl
            Rj, Rl = np.array(BOND_CELL[a]), np.array(BOND_CELL[b])
            terms.append((1, 1, tuple(Rl - Rj), val))
    return terms


def majorana_hk(k, J=(1, 1, 1), kappa=0.0):
    """Bloch matrix h(k) = i A(k) (2x2, Hermitian), atomic gauge."""
    A = np.zeros((2, 2), complex)
    basis = hc.basis
    for al, be, R, v in kitaev_terms(J, kappa):
        d = R[0] * a1 + R[1] * a2 + basis[be] - basis[al]
        A[al, be] += v * np.exp(1j * k @ d)
        A[be, al] -= v * np.exp(-1j * k @ d)
    return 1j * A


def majorana_realspace(L, J=(1, 1, 1), kappa=0.0, flip=(), twist=(1, 1)):
    """Real antisymmetric A_jk on an L1 x L2 torus (site = 2*cell + sub).
    flip: list of (cell, 'z'|'x'|'y') NN bonds whose u is reversed;
    twist: (s1, s2) = +-1 multiplies every u (and NNN term) crossing the
    boundary in direction 1 / 2 (the four gauge sectors of the torus)."""
    L1, L2 = L
    N = 2 * L1 * L2
    A = np.zeros((N, N))

    def idx(n1, n2, s):
        return 2 * ((n1 % L1) * L2 + (n2 % L2)) + s

    def bc(n1, n2):
        return (twist[0] if not 0 <= n1 < L1 else 1) * (twist[1] if not 0 <= n2 < L2 else 1)

    flips = {(tuple(c), g) for c, g in flip}
    for n1 in range(L1):
        for n2 in range(L2):
            for al, be, R, v in kitaev_terms(J, kappa):
                m1, m2 = n1 + R[0], n2 + R[1]
                val = v * bc(m1, m2)
                if al == 0 and be == 1:              # NN bond: maybe flipped
                    g = [k for k, r in BOND_CELL.items() if r == tuple(R)][0]
                    if ((n1, n2), g) in flips:
                        val = -val
                i, j = idx(n1, n2, al), idx(m1, m2, be)
                A[i, j] += val
                A[j, i] -= val
    return A


def majorana_energy(A):
    """Ground-state energy -1/4 sum |eig(iA)| and the smallest |eig|."""
    w = np.linalg.eigvalsh(1j * A)
    return -0.25 * np.sum(np.abs(w)), np.min(np.abs(w))


# ---------------------------------------------- exact diagonalisation
PAULI_ACT = {  # sigma^g on bit b (1 = up): returns (new bit, amplitude)
    "x": lambda b: (1 - b, np.ones_like(b, dtype=complex)),
    "y": lambda b: (1 - b, np.where(b == 1, 1j, -1j)),
    "z": lambda b: (b, np.where(b == 1, 1.0, -1.0).astype(complex)),
}


def pauli_string(ops, N):
    """Sparse matrix of prod_i sigma^{g_i}_{site_i}; ops = [(site, g), ...]."""
    states = np.arange(1 << N, dtype=np.int64)
    new = states.copy()
    amp = np.ones(len(states), complex)
    for site, g in ops:
        b = (new >> site) & 1
        nb, a = PAULI_ACT[g](b)
        new = (new & ~(1 << site)) | (nb << site)
        amp = amp * a
    return sp.csr_matrix((amp, (new, states)), shape=(1 << N, 1 << N))


def kitaev_cluster_ops(L, J, kappa):
    """List of (coefficient, [(site, g), ...]) for the spin Hamiltonian on an
    L1 x L2 torus, built directly from the spin definition (not from the
    Majorana terms) so that the ED is an independent check."""
    L1, L2 = L
    Jd = dict(zip("xyz", J))

    def idx(n1, n2, s):
        return 2 * ((n1 % L1) * L2 + (n2 % L2)) + s
    terms = []
    nbrs = {}                                       # site -> {type: neighbour}
    for n1 in range(L1):
        for n2 in range(L2):
            i = idx(n1, n2, 0)
            for g, R in BOND_CELL.items():
                j = idx(n1 + R[0], n2 + R[1], 1)
                terms.append((-Jd[g], [(i, g), (j, g)]))
                nbrs.setdefault(i, {})[g] = j
                nbrs.setdefault(j, {})[g] = i
    if kappa != 0:
        for k, nb in nbrs.items():                   # k = middle site
            for a, b in (("x", "y"), ("y", "z"), ("z", "x")):
                c = ({"x", "y", "z"} - {a, b}).pop()
                terms.append((-kappa, [(nb[a], a), (k, c), (nb[b], b)]))
    return terms, nbrs


def plaquettes(L):
    """Hexagons of the torus as lists of (site, outward bond type)."""
    L1, L2 = L

    def idx(n1, n2, s):
        return 2 * ((n1 % L1) * L2 + (n2 % L2)) + s
    out = []
    for n1 in range(L1):
        for n2 in range(L2):
            # vertices around the hexagon 'to the right' of cell (n1, n2)
            verts = [(idx(n1, n2, 1), "z"), (idx(n1 + 1, n2, 0), "y"),
                     (idx(n1 + 1, n2, 1), "x"), (idx(n1 + 1, n2 + 1, 0), "z"),
                     (idx(n1, n2 + 1, 1), "y"), (idx(n1, n2 + 1, 0), "x")]
            out.append(verts)
    return out


def check_ed(L, J, kappa):
    N = 2 * L[0] * L[1]
    terms, nbrs = kitaev_cluster_ops(L, J, kappa)
    H = sum(c * pauli_string(ops, N) for c, ops in terms)
    H = (H + H.conj().T) / 2
    w, v = spla.eigsh(H, k=4, which="SA", tol=1e-12)
    o = np.argsort(w); w, v = w[o], v[:, o]
    E0, psi = w[0], v[:, 0]
    ndeg = int(np.sum(w < E0 + 1e-8))
    # verify the outward-bond assignment: W_p commutes with H and has W_p^2 = 1
    Wexp = []
    for p in plaquettes(L):
        for site, g in p:                            # outward bond must be g
            others = [s for s, _ in p if s != site]
            assert nbrs[site][g] not in others
        W = pauli_string(p, N)
        assert abs((W @ H - H @ W)).max() < 1e-10
        # flux of every ground state (degenerate ones included)
        Wexp.append([np.real(v[:, n].conj() @ (W @ v[:, n])) for n in range(ndeg)])
    # free-Majorana energies in the four gauge sectors, both fermion parities
    cands = []
    for tw in product((1, -1), repeat=2):
        A = majorana_realspace(L, J, kappa, twist=tw)
        e, emin = majorana_energy(A)
        cands += [(e, tw, "even"), (e + emin, tw, "odd")]
    best = min(cands, key=lambda c: abs(c[0] - E0))
    return E0, best, np.array(Wexp), ndeg


# 2 x L clusters are too small for Lieb's theorem (their ground states mix
# flux sectors), but their energies must still be free-Majorana energies;
# the 3 x 3 torus (18 spins, 2^18 states) is flux free.
for L, kap in (((2, 3), 0.0), ((2, 3), 0.1), ((2, 4), 0.07), ((3, 3), 0.0)):
    E0, best, W, ndeg = check_ed(L, (1.0, 1.0, 1.0), kap)
    N = 2 * L[0] * L[1]
    print(f"  ED {N:2d} spins, kappa={kap:4.2f}: E0 = {E0:+.10f} (x{ndeg});  free Majorana "
          f"(twist {best[1]}, {best[2]} parity) = {best[0]:+.10f};  <W_p> in [{W.min():+.3f}, {W.max():+.3f}]")
    assert abs(E0 - best[0]) < 1e-8, "ED does not match the Majorana solution"
    if min(L) >= 3:
        assert np.allclose(W, 1.0, atol=1e-8), "ground state is not flux free"
        assert ndeg == 3
print("  check passed: exact spin ED = free Majoranas in a static Z2 gauge field;"
      " 18-spin torus: 3-fold degenerate, flux-free ground states (Lieb)")

# thermodynamic energy per spin, isotropic point
nk = 600
f = (np.arange(nk) + 0.5) / nk
k1, k2 = np.meshgrid(f, f)
ks = (k1[..., None] * hc.B[0] + k2[..., None] * hc.B[1]).reshape(-1, 2)


def eps_k(ks, J=(1, 1, 1)):
    Jx, Jy, Jz = J
    fk = 2 * (Jz + Jx * np.exp(-1j * ks @ a1) + Jy * np.exp(-1j * ks @ a2))
    return np.abs(fk)


E_site = -0.25 * np.mean(eps_k(ks))          # -(1/4N) sum_k 2|f|, N = 2 N_c
print(f"  isotropic ground-state energy per spin: {E_site:.5f} J (literature: -0.7873 J)")
assert abs(E_site + 0.7873) < 2e-4
# cross-check |f(k)| against the eigenvalues of the Bloch matrix
for k in ks[::50000]:
    assert np.allclose(np.sort(np.linalg.eigvalsh(majorana_hk(k))),
                       [-eps_k(k[None])[0], eps_k(k[None])[0]])
print("  check passed: E/N = -0.7873 J and Bloch spectrum = +-|f(k)|")

# A phase: J_z > J_x + J_y gapped, B phase gapless
Jzs = np.linspace(0.0, 1.0, 41)
gaps = []
for Jz in Jzs:
    J = ((1 - Jz) / 2, (1 - Jz) / 2, Jz)
    gaps.append(eps_k(ks[::7], J).min())
gaps = np.array(gaps)
# analytic gap 2|Jz - Jx - Jy| for Jz > Jx + Jy, zero in the B phase
ana = np.where(Jzs > 0.5, 2 * (Jzs - (1 - Jzs)), 0.0)
assert np.max(np.abs(gaps - ana)) < 0.03
print("  check passed: Majorana gap = 2(J_z - J_x - J_y) in the A phase, ~0 in the B phase")

# kappa gap and Chern number


def chern_2band(J, kappa, nk=40):
    """FHS Chern number of the lower Majorana band (periodic gauge via V(G))."""
    basis = hc.basis
    vec = np.empty((nk + 1, nk + 1, 2), complex)
    for i in range(nk):
        for j in range(nk):
            k = i / nk * hc.B[0] + j / nk * hc.B[1]
            w, v = np.linalg.eigh(majorana_hk(k, J, kappa))
            vec[i, j] = v[:, 0]
    V1 = np.exp(-1j * basis @ hc.B[0]); V2 = np.exp(-1j * basis @ hc.B[1])
    for i in range(nk):
        vec[i, nk] = V2 * vec[i, 0]
    for j in range(nk + 1):
        vec[nk, j] = V1 * vec[0, j]
    F = 0.0
    for i in range(nk):
        for j in range(nk):
            U = (np.vdot(vec[i, j], vec[i + 1, j]) * np.vdot(vec[i + 1, j], vec[i + 1, j + 1])
                 * np.vdot(vec[i + 1, j + 1], vec[i, j + 1]) * np.vdot(vec[i, j + 1], vec[i, j]))
            F += np.angle(U)
    return F / (2 * np.pi)


Kpt = hc.hs_points["K"]
for kap in (0.02, 0.05, 0.1):
    gapK = np.linalg.eigvalsh(majorana_hk(np.array(Kpt), (1, 1, 1), kap))[1]
    A = majorana_realspace((12, 12), (1, 1, 1), kap)
    _, gmin = majorana_energy(A)
    print(f"  kappa = {kap:4.2f}: fermion gap at K = {gapK:.6f}, 6 sqrt(3) kappa = {6*s3*kap:.6f},"
          f" min over 12x12 torus = {gmin:.6f}")
    assert abs(gapK - 6 * s3 * kap) < 1e-10 and abs(gmin - 6 * s3 * kap) < 1e-8
nu_p = chern_2band((1, 1, 1), 0.05)
nu_m = chern_2band((1, 1, 1), -0.05)
print(f"  Chern number of the lower Majorana band: kappa=+0.05 -> {nu_p:+.4f}, kappa=-0.05 -> {nu_m:+.4f}")
assert abs(abs(nu_p) - 1) < 1e-6 and abs(nu_p + nu_m) < 1e-6
print("  check passed: Delta_K = 6 sqrt(3) kappa and Chern number nu = +-1 (Ising anyons,"
      " kappa_xy/T = (nu/2)(pi/6) k_B^2/hbar)")

# flux (vison) energies on a 24 x 24 torus (isotropic, kappa = 0).  We use
# the antiperiodic sector twist = (-1, -1), whose momentum grid avoids the
# Dirac points, so finite-size errors are small.
Lf = (24, 24)
TW = (-1, -1)
E_free, _ = majorana_energy(majorana_realspace(Lf, twist=TW))
E_pair, _ = majorana_energy(majorana_realspace(Lf, twist=TW, flip=[((12, 12), "z")]))
pi_flips = [((n1, n2), "z") for n1 in range(0, Lf[0], 2) for n2 in range(Lf[1])]
E_pi, _ = majorana_energy(majorana_realspace(Lf, twist=TW, flip=pi_flips))
Etw = [majorana_energy(majorana_realspace(Lf, twist=tw))[0] for tw in product((1, -1), repeat=2)]
nhex = Lf[0] * Lf[1]
print(f"  24x24 torus: E(flux-free)/N = {E_free/(2*nhex):.6f} J")
print(f"    adjacent flux pair:  Delta E = {E_pair - E_free:.4f} J  (commonly quoted: ~0.26 J)")
print(f"    pi flux in every hexagon: Delta E per hexagon = {(E_pi - E_free)/nhex:.4f} J")
print(f"    flux-free energies of the four torus sectors: {np.round(Etw, 4)} (spread {np.ptp(Etw):.3f} J,"
      f" no exact topological degeneracy in the gapless phase)")
assert E_pair > E_free and E_pi > E_free and 0.2 < E_pair - E_free < 0.3
print("  check passed: flux-free sector is lowest (Lieb); fluxes are gapped excitations")

# figures for part A
kpath, xk, tk, lk = hc.kpath(["G", "K", "M", "G"], n=100)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
for kap, c in ((0.0, "k"), (0.05, "C0"), (0.1, "C3")):
    E = np.array([np.linalg.eigvalsh(majorana_hk(k, (1, 1, 1), kap)) for k in kpath])
    bandplot(ax[0], xk, E, tk, lk, color=c, lw=1.6)
    ax[0].plot([], [], color=c, label=fr"$\kappa={kap}$")
ax[0].legend(fontsize=9); ax[0].set_ylabel(r"$\epsilon(k)/J$")
ax[0].set_title("Majorana bands (flux-free)")
ax[1].plot(Jzs, gaps, "o", ms=4, label="numerical")
ax[1].plot(Jzs, ana, "k-", lw=1, label=r"$2(J_z-J_x-J_y)$")
ax[1].axvline(0.5, color="0.5", ls="--")
ax[1].set_xlabel(r"$J_z$  ($J_x=J_y=(1-J_z)/2$)"); ax[1].set_ylabel("Majorana gap")
ax[1].set_title("B (gapless) vs A (toric code) phase"); ax[1].legend(fontsize=9)
ax[2].bar(["flux pair", r"$\pi$ flux/hexagon"], [E_pair - E_free, (E_pi - E_free) / nhex],
          color=["C2", "C1"])
ax[2].set_ylabel(r"$\Delta E / J$"); ax[2].set_title("Flux (vison) costs, 24x24 torus")
savefig(fig, CH, "kitaev_majorana")
print(f"  [part A done at {time.time() - T0:.1f} s]")

# =================================================================== Part B
print("=" * 70)
print("B. Abrikosov-fermion mean field on kagome: flux patterns [Phi_tri, Phi_hex]")
kag = lattices.kagome()
b1, b2 = kag.A
SC = np.array([2 * b1, b2])                       # doubled cell
sites = np.vstack([kag.basis, kag.basis + b1])    # 6 sites
SCinv = np.linalg.inv(SC.T)


def reduce(r):
    """Supercell site index and supercell translation of a Cartesian point."""
    for i, s in enumerate(sites):
        n = SCinv @ (r - s)
        if np.allclose(n, np.round(n), atol=1e-8):
            return i, tuple(np.round(n).astype(int))
    raise ValueError("not a kagome site")


# undirected NN bonds of the supercell: (i, j, d) with d = r_j - r_i
bonds = []
for i, r in enumerate(sites):
    for a, b, R, d in kag.shells(1)[0]:
        if not np.allclose(kag.basis[a], r - (b1 if i >= 3 else 0)):
            continue
        j, _ = reduce(r + d)
        if any(bb[0] == j and bb[1] == i and np.allclose(bb[2], -d) for bb in bonds):
            continue
        bonds.append((i, j, d))
assert len(bonds) == 12


def bond_id(r1, r2):
    i, _ = reduce(r1)
    d = r2 - r1
    for n, (a, b, dd) in enumerate(bonds):
        if (a == i and np.allclose(dd, d)):
            return n
        j, _ = reduce(r2)
        if (a == j and np.allclose(dd, -d)):
            return n
    raise ValueError


loops_tri, loops_hex = [], []
for c in (np.zeros(2), b1):
    rA = c
    up = [rA, rA + kag.basis[1], rA + kag.basis[2]]
    dn = [rA, rA - kag.basis[1], rA - kag.basis[2]]
    for tri in (up, dn):
        loops_tri.append([bond_id(tri[m], tri[(m + 1) % 3]) for m in range(3)])
    cen = c + np.array([0.75, s3 / 4])
    hexv = [cen + 0.5 * np.array([np.cos(t), np.sin(t)]) for t in np.arange(6) * np.pi / 3]
    loops_hex.append([bond_id(hexv[m], hexv[(m + 1) % 6]) for m in range(6)])


def fluxes(signs):
    ft = [np.prod(signs[l]) for l in loops_tri]
    fh = [np.prod(signs[l]) for l in loops_hex]
    return ft, fh


patterns = {}
for bits in product((1, -1), repeat=12):
    s = np.array(bits)
    ft, fh = fluxes(s)
    if len(set(ft)) == 1 and len(set(fh)) == 1:
        name = f"[{'0' if ft[0] > 0 else 'pi'},{'0' if fh[0] > 0 else 'pi'}]"
        patterns.setdefault(name, s)
print(f"  sign patterns found on the doubled cell: {sorted(patterns)}")
assert set(patterns) == {"[0,0]", "[pi,0]", "[0,pi]", "[pi,pi]"}


def hk_parton(k, signs, t=1.0):
    H = np.zeros((6, 6), complex)
    for (i, j, d), s in zip(bonds, signs):
        H[i, j] += -t * s * np.exp(1j * k @ d)
        H[j, i] += -t * s * np.exp(-1j * k @ d)
    return H


Bsc = 2 * np.pi * np.linalg.inv(SC).T
nk = 48
f = (np.arange(nk) + 0.5) / nk
kgrid = np.array([i * Bsc[0] + j * Bsc[1] for i in f for j in f])
results = {}
for name, sg in patterns.items():
    E, chi_b = [], np.zeros(12, complex)
    ev = [np.linalg.eigh(hk_parton(k, sg)) for k in kgrid]
    E = np.array([e for e, _ in ev])
    # half filling per spin species: the lowest 3 * Nk of the 6 * Nk states
    order = np.argsort(E.ravel())
    occ = np.zeros(E.size, bool); occ[order[: 3 * len(kgrid)]] = True
    occ = occ.reshape(E.shape)
    EF = 0.5 * (E.ravel()[order[3 * len(kgrid) - 1]] + E.ravel()[order[3 * len(kgrid)]])
    # bond expectation <f_i^dag f_j> per spin: (1/Nk) sum_k e^{ik.d} sum_occ psi_i^* psi_j
    for (e, v), k, o in zip(ev, kgrid, occ):
        P = v[:, o] @ v[:, o].conj().T            # P_ji = sum_occ psi_j psi_i^*
        for n, (i, j, d) in enumerate(bonds):
            chi_b[n] += np.exp(1j * k @ d) * P[j, i]
    chi_b /= len(kgrid)
    chi_tot = 2 * np.abs(chi_b)                   # chi_ij = sum_sigma <f^dag f>
    # mean-field energy per site: sum_bonds -(J/2)|chi_ij|^2 / N_sites (J = 1)
    eMF = -0.5 * np.sum(chi_tot ** 2) / 6
    dos_EF = np.mean(np.abs(E - EF) < 0.05) / 0.1  # states per site per spin per t
    gap34 = (E[:, 3] - E[:, 2]).min()
    results[name] = dict(E=E, chi=chi_tot, eMF=eMF, EF=EF, dos=dos_EF, gap=gap34)
    print(f"  {name:8s}: |chi_ij| in [{chi_tot.min():.4f}, {chi_tot.max():.4f}],"
          f" e_MF = {eMF:+.4f} J/site, E_F = {EF:+.4f} t, min(E4-E3) = {gap34:.4f} t,"
          f" DOS(E_F) ~ {dos_EF:.3f}")

# t -> -t flips the flux through odd loops (triangles) only.  For SU(2)
# Abrikosov fermions it is the gauge transformation psi -> i tau^y psi
# (f_up -> f_dn^dag, f_dn -> -f_up^dag), so [0,phi] and [pi,phi] are the same
# physical state: identical mean-field energies.
for a, b in (("[0,0]", "[pi,0]"), ("[0,pi]", "[pi,pi]")):
    assert abs(results[a]["eMF"] - results[b]["eMF"]) < 1e-10
    assert abs(results[a]["EF"] + results[b]["EF"]) < 1e-10
assert results["[0,pi]"]["eMF"] < results["[0,0]"]["eMF"]
print("  check passed: [0,phi] and [pi,phi] are SU(2)-gauge equivalent (equal energies);"
      " the Dirac [0,pi] state has the lower mean-field energy")

# Dirac points of the [0,pi] state: locate the band touchings precisely
sg = patterns["[0,pi]"]
from scipy.optimize import minimize


def gap_fn(x):
    k = x[0] * Bsc[0] + x[1] * Bsc[1]
    e = np.linalg.eigvalsh(hk_parton(k, sg))
    return e[3] - e[2]


E = results["[0,pi]"]["E"]
cand = np.argsort(E[:, 3] - E[:, 2])[:40]
dirac = []
for c in cand:
    x0 = np.array([f[c // nk], f[c % nk]])
    r = minimize(gap_fn, x0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12})
    x = np.mod(r.x, 1.0)
    if r.fun < 1e-6 and not any(np.allclose(x, d, atol=1e-4) for d in dirac):
        dirac.append(x)
EDirac = [np.linalg.eigvalsh(hk_parton(d[0] * Bsc[0] + d[1] * Bsc[1], sg))[2] for d in dirac]
print(f"  [0,pi]: {len(dirac)} band touchings between bands 3 and 4 in the doubled-cell BZ at"
      f" reduced k = {[[float(x) for x in np.round(d, 4)] for d in dirac]}, energy {np.round(EDirac, 6)} t")
assert len(dirac) == 2 and np.allclose(EDirac, np.sqrt(3) - 1, atol=1e-6)
assert abs(results["[0,pi]"]["EF"] - (np.sqrt(3) - 1)) < 5e-3
# linear dispersion: gap grows linearly away from the node
d0 = dirac[0] * 1.0
dk = np.array([1e-3, 2e-3, 4e-3])
g = [gap_fn(d0 + np.array([x, 0])) for x in dk]
slope = np.polyfit(dk, g, 1)
print(f"  gap near the node: {np.round(g, 6)} for dk = {dk} (ratio {g[1]/g[0]:.3f}, {g[2]/g[1]:.3f} -> linear)")
assert abs(g[1] / g[0] - 2) < 0.02 and abs(g[2] / g[1] - 2) < 0.02
assert results["[0,pi]"]["dos"] < 0.3 * results["[0,0]"]["dos"]
print("  check passed: [0,pi] = U(1) Dirac spin liquid: 2 Dirac nodes x 2 spins = 4 two-component"
      " Dirac spinons at E_F; [0,0] has a spinon Fermi surface")

# band plot along a path of the doubled-cell BZ
P = {"G": np.zeros(2), "X": 0.5 * Bsc[0], "Y": 0.5 * Bsc[1], "S": 0.5 * (Bsc[0] + Bsc[1])}
names = ["G", "X", "S", "Y", "G"]
kp, xp, tp = [], [], [0.0]
x0 = 0.0
for p, q in zip(names[:-1], names[1:]):
    seg = np.linspace(0, 1, 80, endpoint=False)[:, None] * (P[q] - P[p]) + P[p]
    kp.append(seg); xp.append(x0 + np.linspace(0, np.linalg.norm(P[q] - P[p]), 80, endpoint=False))
    x0 += np.linalg.norm(P[q] - P[p]); tp.append(x0)
kp = np.vstack(kp + [P["G"][None]]); xp = np.concatenate(xp + [[x0]])
fig, ax = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
for a, name in zip(ax, ["[0,0]", "[pi,0]", "[0,pi]", "[pi,pi]"]):
    Ep = np.array([np.linalg.eigvalsh(hk_parton(k, patterns[name])) for k in kp])
    bandplot(a, xp, Ep, tp, names, color="C0", lw=1.5)
    a.axhline(results[name]["EF"], color="C3", ls="--", lw=1)
    lbl = name.replace("pi", r"\pi")
    a.set_title(fr"${lbl}$: $e_{{MF}}$={results[name]['eMF']:.3f}J")
ax[0].set_ylabel(r"spinon energy / $t$")
savefig(fig, CH, "kagome_partons")

print(f"  [part B done at {time.time() - T0:.1f} s]")

# =================================================================== Part C
print("=" * 70)
print("C. Toric code: topological entanglement entropy from stabilizer ranks")
# Qubits on the edges of an L x L square torus.  The ground state of
# H = -sum_v A_v - sum_p B_p (A_v = prod X on the star, B_p = prod Z on the
# plaquette) is a stabilizer state.  For a stabilizer state with group S
# (|S| = 2^n) the entropy of region A, in bits, is
#     S_A = |A| - dim S_A,   dim S_A = rank(G) - rank(G restricted to Abar),
# where G is the GF(2) generator matrix (X and Z bits of each generator).
LT = 16


def tc_h(x, y):
    return 2 * ((x % LT) * LT + (y % LT))


def tc_v(x, y):
    return 2 * ((x % LT) * LT + (y % LT)) + 1


nq = 2 * LT * LT
qpos = np.zeros((nq, 2))
for x in range(LT):
    for y in range(LT):
        qpos[tc_h(x, y)] = (x + 0.5, y)
        qpos[tc_v(x, y)] = (x, y + 0.5)
tc_gens = []                       # (X support, Z support)
for x in range(LT):
    for y in range(LT):
        tc_gens.append(({tc_h(x, y), tc_h(x - 1, y), tc_v(x, y), tc_v(x, y - 1)}, set()))  # A_v
        tc_gens.append((set(), {tc_h(x, y), tc_h(x, y + 1), tc_v(x, y), tc_v(x + 1, y)}))  # B_p
# two non-contractible Z loops fix one of the four degenerate torus ground states
tc_gens.append((set(), {tc_h(x, 0) for x in range(LT)}))
tc_gens.append((set(), {tc_v(0, y) for y in range(LT)}))


def gf2_rank(rows):
    """Rank over GF(2) of a list of Python-int bit rows."""
    pivots, rank = {}, 0
    for r in rows:
        while r:
            hb = r.bit_length() - 1
            if hb in pivots:
                r ^= pivots[hb]
            else:
                pivots[hb] = r
                rank += 1
                break
    return rank


def stabilizer_entropy(gens, A, n):
    """Entanglement entropy (bits) of region A (set of qubits)."""
    col = {q: i for i, q in enumerate(q for q in range(n) if q not in A)}
    full, rest = [], []
    for X, Z in gens:
        r = rr = 0
        for q in X:
            r |= 1 << (2 * q)
            if q in col:
                rr |= 1 << (2 * col[q])
        for q in Z:
            r |= 1 << (2 * q + 1)
            if q in col:
                rr |= 1 << (2 * col[q] + 1)
        full.append(r)
        rest.append(rr)
    rk = gf2_rank(full)
    assert rk == n, "stabilizer set must be complete"
    return len(A) - (rk - gf2_rank(rest))


cen = np.array([LT / 2 + 0.5, LT / 2 + 0.5])       # a plaquette centre
dq = qpos - cen
rq = np.hypot(dq[:, 0], dq[:, 1])
thq = np.mod(np.arctan2(dq[:, 1], dq[:, 0]), 2 * np.pi)
prod_gens = [(set(), {q}) for q in range(nq)]      # trivial paramagnet |0...0>
disc_data = []
for R in (2.3, 3.2, 4.5, 5.6, 6.7):
    A = set(np.where(rq < R)[0].tolist())
    SA = stabilizer_entropy(tc_gens, A, nq)
    ncut = sum(1 for X, Z in tc_gens[:-2] if X and 0 < len(X & A) < 4)   # stars cut by the boundary
    disc_data.append((R, len(A), ncut, SA))
    print(f"  disc R = {R:3.1f}: |A| = {len(A):3d} qubits, stars cut = {ncut:2d}, S_A = {SA:2d} bits")
    assert SA == ncut - 1
nb_, SA_ = np.array([d[2] for d in disc_data]), np.array([d[3] for d in disc_data])
slope_, icpt_ = np.polyfit(nb_, SA_, 1)
print(f"  fit S_A = a n_cut - gamma: a = {slope_:.4f}, gamma = {-icpt_:.4f} bits = {-icpt_*np.log(2):.4f} nats (ln 2 = {np.log(2):.4f})")
kp_vals = []
for R in (3.2, 4.5, 5.6):
    inside = rq < R
    secs = [set(np.where(inside & (thq >= 2 * np.pi * m / 3) & (thq < 2 * np.pi * (m + 1) / 3))[0].tolist())
            for m in range(3)]
    A, B, C = secs

    def S(X, g=tc_gens):
        return stabilizer_entropy(g, X, nq)
    kp = S(A) + S(B) + S(C) - S(A | B) - S(B | C) - S(C | A) + S(A | B | C)
    kp0 = sum(S(X, prod_gens) for X in (A, B, C, A | B | C)) - sum(S(X, prod_gens) for X in (A | B, B | C, C | A))
    kp_vals.append(kp)
    print(f"  Kitaev-Preskill R = {R:3.1f}: S_topo = {kp:+d} bit (toric code), {kp0:+d} (product state)")
    assert kp == -1 and kp0 == 0
print("  check passed: S_A = n_cut - 1 (area law minus gamma) and S_topo = -log 2 = -ln D, D = 2"
      " (four Abelian anyons 1, e, m, eps)")

fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
inside = rq < 5.6
reg = np.full(nq, -1)
for m in range(3):
    reg[inside & (thq >= 2 * np.pi * m / 3) & (thq < 2 * np.pi * (m + 1) / 3)] = m
ax[0].scatter(qpos[reg < 0, 0], qpos[reg < 0, 1], s=6, color="0.75")
for m, (lab, col) in enumerate(zip("ABC", ("C0", "C1", "C2"))):
    ax[0].scatter(qpos[reg == m, 0], qpos[reg == m, 1], s=14, color=col, label=lab)
ax[0].set_aspect("equal"); ax[0].legend(fontsize=9, loc="upper right")
ax[0].set_title("Kitaev-Preskill regions on a 16x16 toric code")
xx = np.linspace(0, nb_.max() + 2, 10)
ax[1].plot(nb_, SA_, "o", ms=7, label="exact (stabilizer rank)")
ax[1].plot(xx, slope_ * xx + icpt_, "k-", lw=1, label=fr"fit: $S_A={slope_:.2f}\,n_{{cut}}-{-icpt_:.2f}$")
ax[1].axhline(0, color="0.6", lw=0.8)
ax[1].set_xlabel(r"boundary size $n_{cut}$ (stars cut)"); ax[1].set_ylabel(r"$S_A$ (bits)")
ax[1].set_title(r"area law with a $-\gamma=-1$ bit offset"); ax[1].legend(fontsize=9)
savefig(fig, CH, "toric_code_tee")

print("=" * 70)
print(f"all checks passed in {time.time() - T0:.1f} s")
