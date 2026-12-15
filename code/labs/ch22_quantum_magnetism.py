"""Lab 22 - Quantum magnetism and spin waves.

A general linear-spin-wave-theory (LSWT) engine with Colpa diagonalisation,
applied to three test beds:

1. Square-lattice Neel antiferromagnet (La2CuO4 CuO2 planes):
   dispersion, zero-point reduction of the sublattice magnetisation,
   LSWT ground-state energy, one-magnon neutron intensity.
2. Triangular-lattice 120-degree antiferromagnet (non-collinear order):
   three-sublattice Colpa bands against the analytic single-Q formula.
3. Kagome ferromagnet with Dzyaloshinskii-Moriya interaction
   (Cu(1,3-bdc)-type): magnon bands, Berry curvature, Chern numbers
   and the magnon thermal Hall conductivity.

Conventions
-----------
H = sum_<ij> S_i^T J_ij S_j - h . sum_i S_i,  J_ij a 3x3 matrix per bond
(Heisenberg: J * identity; DM: D . (S_i x S_j)).  hbar = k_B = 1.
Holstein-Primakoff in the local frame (e1, e2, e3 = classical direction):
S_i ~ sqrt(S/2) (u_i^* a_i + u_i a_i^dag) + e3_i (S - a_i^dag a_i),
u_i = e1_i + i e2_i.  Bosonic BdG matrix in the basis
Psi_k = (a_k1..a_kn, a^dag_-k1..a^dag_-kn):
    H = E_cl + 1/2 sum_k Psi_k^dag H(k) Psi_k - 1/2 sum_k Tr A(k),
    H(k) = [[A(k), B(k)], [B(k)^dag, A(-k)^*]].
"""
import os
import sys
import time
from pathlib import Path

# one BLAS thread: the lab is meant for one core, and multithreaded BLAS
# makes ARPACK dramatically slower on a busy machine
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.special import spence
from scslib import lattices
from scslib.plotting import savefig, bandplot, plt

T0 = time.time()
CH = 22


# ============================================================ LSWT engine
def local_frame(n):
    """Right-handed frame (e1, e2, e3) with e3 = n (unit vector)."""
    e3 = np.asarray(n, float) / np.linalg.norm(n)
    trial = np.array([0.0, 0.0, 1.0]) if abs(e3[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = trial - (trial @ e3) * e3
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    return e1, e2, e3


def dm_matrix(D):
    """3x3 matrix M with S_i^T M S_j = D . (S_i x S_j)."""
    Dx, Dy, Dz = D
    return np.array([[0.0, Dz, -Dy], [-Dz, 0.0, Dx], [Dy, -Dx, 0.0]])


class LSWT:
    """Linear spin-wave theory for a commensurate magnetic unit cell.

    sites : (n, d) positions of the magnetic sites in the magnetic cell
    dirs  : (n, 3) classical spin directions
    bonds : list of (alpha, beta, dvec, J3x3); each physical bond ONCE,
            dvec = r_beta + R - r_alpha (Cartesian, d components)
    """

    def __init__(self, sites, dirs, bonds, S=0.5, h=(0.0, 0.0, 0.0)):
        self.sites = np.atleast_2d(np.asarray(sites, float))
        self.n = len(self.sites)
        self.S = S
        self.h = np.asarray(h, float)
        fr = [local_frame(d) for d in dirs]
        self.e3 = np.array([f[2] for f in fr])
        self.u = np.array([f[0] + 1j * f[1] for f in fr])
        self.bonds = [(a, b, np.asarray(d, float), np.asarray(J, float))
                      for a, b, d, J in bonds]

    def classical_energy(self):
        """Classical energy per magnetic unit cell."""
        S = self.S
        E = sum(S * S * self.e3[a] @ J @ self.e3[b] for a, b, d, J in self.bonds)
        return E - S * np.sum(self.e3 @ self.h)

    def blocks(self, k):
        n, S, u, e3 = self.n, self.S, self.u, self.e3
        A = np.zeros((n, n), complex)
        B = np.zeros((n, n), complex)
        for a, b, d, J in self.bonds:
            ph = np.exp(1j * np.dot(k, d))
            c1 = 0.5 * S * (u[a] @ J @ u[b].conj())       # a_a^dag a_b
            A[a, b] += c1 * ph
            A[b, a] += np.conj(c1 * ph)
            c2 = 0.5 * S * (u[a] @ J @ u[b])               # a_a^dag a_b^dag
            B[a, b] += c2 * ph
            B[b, a] += c2 / ph
            zz = S * (e3[a] @ J @ e3[b])                   # -S e3Je3 (n_a + n_b)
            A[a, a] -= zz
            A[b, b] -= zz
        A += np.diag(self.e3 @ self.h)                     # Zeeman: +h.e3 n
        return A, B

    def hamiltonian(self, k):
        k = np.asarray(k, float)
        A, B = self.blocks(k)
        Am, _ = self.blocks(-k)
        return np.block([[A, B], [B.conj().T, Am.conj()]]), A

    def colpa(self, k, eps=1e-9):
        """Colpa diagonalisation: returns omega (n,) ascending and the
        para-unitary T (2n, 2n) with Psi = T Phi, T^dag s3 T = s3,
        T^dag H T = diag(omega, omega(-k)).  eps regularises Goldstone modes."""
        H, A = self.hamiltonian(k)
        n = self.n
        H = H + eps * np.eye(2 * n)
        K = np.linalg.cholesky(H).conj().T          # H = K^dag K
        s3 = np.diag(np.r_[np.ones(n), -np.ones(n)])
        W = K @ s3 @ K.conj().T
        L, U = np.linalg.eigh(W)
        order = np.r_[np.argsort(-L)[:n][::-1], np.argsort(L)[:n][::-1]]
        # first block: positive eigenvalues ascending; second block: the
        # partners (negative eigenvalues) in matching order
        pos = np.sort(L[L > 0])
        L = L[order]
        U = U[:, order]
        E = s3 @ np.diag(L)
        T = np.linalg.solve(K, U @ np.sqrt(np.abs(E)))
        return pos, T, A

    def bands(self, ks, **kw):
        return np.array([self.colpa(k, **kw)[0] for k in ks])


# --------------------------------------------- Berry curvature (FHS method)
def fhs_chern(model, Bvec, nk=36, nbands=None):
    """Fukui-Hatsugai-Suzuki Chern numbers of the bosonic bands, using the
    sigma3 inner product <T_n(k)|s3|T_n(k')> on the particle columns.
    Returns Chern numbers, Berry flux per plaquette (nk, nk, n) and energies."""
    n = model.n
    nb = nbands or n
    s3 = np.diag(np.r_[np.ones(n), -np.ones(n)])
    vecs = np.empty((nk + 1, nk + 1, 2 * n, n), complex)
    ens = np.empty((nk, nk, n))
    for i in range(nk + 1):
        for j in range(nk + 1):
            k = (i % nk) / nk * Bvec[0] + (j % nk) / nk * Bvec[1]
            w, T, _ = model.colpa(k)
            vecs[i, j] = T[:, :n]
            if i < nk and j < nk:
                ens[i, j] = w
    # periodic gauge.  In the atomic gauge H(k+G) = V H(k) V^dag with
    # V = diag(e^{-iG.r_alpha}) on both particle and hole blocks, so the
    # boundary vectors are V(G) times the vectors at the opposite edge.
    def V(G):
        ph = np.exp(-1j * model.sites @ G)
        return np.r_[ph, ph][:, None]
    for i in range(nk):
        vecs[i, nk] = V(Bvec[1]) * vecs[i, 0]
    for j in range(nk + 1):
        vecs[nk, j] = V(Bvec[0]) * vecs[0, j]

    def link(v1, v2):
        z = np.einsum("an,ab,bn->n", v1.conj(), s3, v2)
        return z / np.abs(z)

    F = np.empty((nk, nk, n))
    for i in range(nk):
        for j in range(nk):
            U1 = link(vecs[i, j], vecs[i + 1, j])
            U2 = link(vecs[i + 1, j], vecs[i + 1, j + 1])
            U3 = link(vecs[i + 1, j + 1], vecs[i, j + 1])
            U4 = link(vecs[i, j + 1], vecs[i, j])
            F[i, j] = np.angle(U1 * U2 * U3 * U4)
    C = F.sum(axis=(0, 1)) / (2 * np.pi)
    return C[:nb], F, ens


def c2(rho):
    """c_2(rho) of Matsumoto-Murakami; Li2(-rho) = spence(1 + rho) in scipy."""
    rho = np.asarray(rho, float)
    return ((1 + rho) * np.log((1 + rho) / rho) ** 2 - np.log(rho) ** 2
            - 2 * spence(1 + rho))


# =================================================== 1. square AFM
print("=" * 70)
print("1. Square-lattice Neel antiferromagnet, H = J sum S_i.S_j")
J, S = 1.0, 0.5
a1m, a2m = np.array([1.0, 1.0]), np.array([1.0, -1.0])    # sqrt2 x sqrt2 cell
sq_sites = [[0.0, 0.0], [1.0, 0.0]]
sq_dirs = [[0, 0, 1], [0, 0, -1]]
Jm = J * np.eye(3)
sq_bonds = [(0, 1, d, Jm) for d in ([1, 0], [-1, 0], [0, 1], [0, -1])]
afm = LSWT(sq_sites, sq_dirs, sq_bonds, S=S)
Bm = 2 * np.pi * np.linalg.inv(np.array([a1m, a2m])).T


def omega_sq(k):
    g = 0.5 * (np.cos(k[..., 0]) + np.cos(k[..., 1]))
    return 4 * J * S * np.sqrt(np.abs(1 - g ** 2)), g


# (a) dispersion along the unfolded path, check against analytic
P = {"G": [0, 0], "X": [np.pi, 0], "M": [np.pi, np.pi], "Mp": [np.pi / 2, np.pi / 2]}
path = ["G", "X", "M", "G"]
pts = [np.array(P[p], float) for p in path]
kp, xp, ticks = [], [], [0.0]
x0 = 0.0
for p, q in zip(pts[:-1], pts[1:]):
    seg = np.linspace(0, 1, 120, endpoint=False)[:, None] * (q - p) + p
    kp.append(seg); xp.append(x0 + np.linspace(0, np.linalg.norm(q - p), 120, endpoint=False))
    x0 += np.linalg.norm(q - p); ticks.append(x0)
kp = np.vstack(kp + [pts[-1][None]]); xp = np.concatenate(xp + [[x0]])
wnum = afm.bands(kp)
wana, gam = omega_sq(kp)
err = np.max(np.abs(wnum - wana[:, None]))
print(f"  max |omega_Colpa - 4JS sqrt(1-gamma^2)| on path = {err:.2e}"
      " (largest next to Goldstone modes: eps = 1e-9 regulator)")
assert err < 2e-4, "square AFM dispersion does not match the analytic result"
print(f"  zone-boundary energy omega(pi,0) = {omega_sq(np.array([np.pi, 0]))[0]:.4f} J"
      f" (= zJS = {4*J*S:.4f} J at S=1/2; flat along X-M' in LSWT)")
print("  check passed: Colpa bands = analytic LSWT dispersion")

# (b) zero-point reduction and energy on a shifted grid of the magnetic BZ
nk = 48
f = (np.arange(nk) + 0.5) / nk
grid = np.array([[i * Bm[0] + j * Bm[1] for j in f] for i in f]).reshape(-1, 2)
dS_c, E_c = 0.0, 0.0
for k in grid:
    w, T, A = afm.colpa(k)
    n = afm.n
    dS_c += np.sum(np.abs(T[:n, n:]) ** 2) / n       # <a^dag a> per site
    E_c += 0.5 * (np.sum(w) - np.trace(A).real)       # zero-point, per cell
dS_c /= len(grid)
E_site_c = (afm.classical_energy() + E_c / len(grid)) / afm.n
# analytic integrals on the same (folded = equivalent) grid, and on a fine grid
w_g, g_g = omega_sq(grid)
dS_a = np.mean(0.5 * (1 / np.sqrt(1 - g_g ** 2) - 1))
nf = 1200
ff = (np.arange(nf) + 0.5) / nf * 2 * np.pi - np.pi
kx, ky = np.meshgrid(ff, ff)
gf = 0.5 * (np.cos(kx) + np.cos(ky))
dS_fine = np.mean(0.5 * (1 / np.sqrt(1 - gf ** 2) - 1))
sqrt_avg = np.mean(np.sqrt(1 - gf ** 2))
E_fine = -2 * J * S ** 2 - 2 * J * S * (1 - sqrt_avg)
print(f"  Colpa grid {nk}x{nk}: Delta S = {dS_c:.4f}, analytic same grid = {dS_a:.4f}")
print(f"  fine-grid analytic: Delta S = {dS_fine:.4f}  ->  <S^z> = {S - dS_fine:.4f} (S=1/2)")
print(f"  <sqrt(1-gamma^2)> = {sqrt_avg:.4f};  E_LSWT/N = {E_fine:.4f} J (Colpa grid: {E_site_c:.4f} J)")
print("  QMC reference (Sandvik 1997): m = 0.3070, E/N = -0.6694 J")
assert abs(dS_c - dS_a) < 2e-3
assert abs(dS_fine - 0.1966) < 2e-3, "LSWT zero-point reduction should be 0.197"
assert abs(E_fine + 0.658) < 2e-3, "LSWT energy should be -0.658 J"
assert abs(E_site_c - E_fine) < 3e-3
print("  check passed: Delta S = 0.197 and E/N = -0.658 J (textbook LSWT values)")

# (c) one-magnon neutron intensity S^xx(q) along the path, vs analytic
def sxx(model, q, comp=0):
    """One-magnon transverse intensity of the lab component `comp` at
    extended-zone momentum q, summed over branches, per site."""
    n = model.n
    w, T, _ = model.colpa(q)
    amp = np.zeros(n, complex)
    # Bloch phases use full site positions (atomic gauge), so the
    # extended-zone Fourier transform needs no extra e^{-iq.r_alpha}
    for al in range(n):
        ph = np.sqrt(model.S / 2)
        amp += ph * (model.u[al][comp].conj() * T[al, n:] + model.u[al][comp] * T[n + al, n:])
    return np.sum(np.abs(amp) ** 2) / n


Iq = np.array([sxx(afm, q) for q in kp])
I_ana = 0.5 * S * np.sqrt(np.clip((1 - gam) / np.maximum(1 + gam, 1e-12), 0, None))
mask = (np.abs(1 + gam) > 0.05) & (np.abs(1 - gam) > 0.05)
errI = np.max(np.abs(Iq[mask] - I_ana[mask]) / I_ana[mask])
print(f"  S^xx(q) one-magnon weight vs (S/2) sqrt((1-g)/(1+g)): max rel. error = {errI:.2e}")
assert errI < 1e-4
print("  check passed: neutron intensity diverges at Q=(pi,pi), vanishes at Gamma")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
bandplot(ax[0], xp, wnum[:, 0], ticks, ["G", "X", "M", "G"], color="C0", lw=2, label="Colpa (LSWT)")
ax[0].plot(xp, wana, "k--", lw=1, label=r"$4JS\sqrt{1-\gamma_k^2}$")
ax[0].set_ylabel(r"$\omega_k / J$"); ax[0].legend(fontsize=9)
ax[0].set_title("Square-lattice Heisenberg AFM, S = 1/2")
bandplot(ax[1], xp, Iq, ticks, ["G", "X", "M", "G"], color="C3", lw=2)
ax[1].set_yscale("log"); ax[1].set_ylabel(r"one-magnon $S^{xx}(\mathbf{q})$")
ax[1].set_title("Neutron intensity (transverse)")
savefig(fig, CH, "square_afm_lswt")

# =================================================== 2. triangular 120-degree AFM
print("=" * 70)
print("2. Triangular 120-degree antiferromagnet (3-sublattice Colpa)")
tri = lattices.triangular()
a1, a2 = tri.A
A1m, A2m = a1 + a2, 2 * a2 - a1                       # sqrt3 x sqrt3 cell
tsites = np.array([[0, 0], a1, 2 * a1])
# sublattice label of a triangular site n1 a1 + n2 a2 is (n1 - n2) mod 3
ang = [0.0, 2 * np.pi / 3, 4 * np.pi / 3]
tdirs = [[np.cos(t), np.sin(t), 0.0] for t in ang]
tbonds = []
for al in range(3):
    for dv in (a1, a2, a2 - a1):          # three bond directions, each bond once
        tgt = tsites[al] + dv
        # find which sublattice tgt belongs to
        n1, n2 = np.linalg.solve(tri.A.T, tgt)
        be = int(round(n1 - n2)) % 3
        tbonds.append((al, be, dv, J * np.eye(3)))
trimodel = LSWT(tsites, tdirs, tbonds, S=S)
Ecl = trimodel.classical_energy() / 3
print(f"  classical energy per site = {Ecl:.4f} J (expected -3JS^2/2 = {-1.5*J*S*S:.4f})")
assert abs(Ecl + 1.5 * J * S * S) < 1e-12

Q = np.array([4 * np.pi / 3, 0.0])


def omega_tri(k):
    g = (np.cos(k @ a1) + np.cos(k @ a2) + np.cos(k @ (a2 - a1))) / 3
    return 3 * J * S * np.sqrt(np.abs((1 - g) * (1 + 2 * g)))


ktri, xtri, ttri, ltri = tri.kpath(["G", "K", "M", "G"], n=90)
wtri = trimodel.bands(ktri)
wtri_ana = np.sort(np.array([[omega_tri(k), omega_tri(k + Q), omega_tri(k - Q)] for k in ktri]), axis=1)
etri = np.max(np.abs(wtri - wtri_ana))
print(f"  max |Colpa - {{w(k), w(k+Q), w(k-Q)}}| = {etri:.2e}")
assert etri < 1e-4
print("  check passed: non-collinear LSWT = single-Q rotating-frame formula")
# zero-point reduction of the ordered moment (3-sublattice grid)
Bt = 2 * np.pi * np.linalg.inv(np.array([A1m, A2m])).T
nk = 36
f = (np.arange(nk) + 0.5) / nk
dS_t = 0.0
for i in f:
    for j in f:
        w, T, _ = trimodel.colpa(i * Bt[0] + j * Bt[1])
        dS_t += np.sum(np.abs(T[:3, 3:]) ** 2) / 3
dS_t /= nk * nk
print(f"  LSWT zero-point reduction Delta S = {dS_t:.3f} (grid {nk}x{nk}); <S> = {S - dS_t:.3f}")
assert 0.24 < dS_t < 0.28
print("  check passed: Delta S ~ 0.26, larger than the square-lattice 0.197")

fig, ax = plt.subplots(figsize=(5.2, 3.8))
bandplot(ax, xtri, wtri, ttri, ltri, color="C2", lw=2)
ax.plot(xtri, [omega_tri(k) for k in ktri], "k--", lw=1, label=r"$\omega_{k}$ (unfolded)")
ax.set_ylabel(r"$\omega/J$"); ax.legend(fontsize=9)
ax.set_title(r"Triangular $120^\circ$ AFM, magnetic BZ")
savefig(fig, CH, "triangular_120_lswt")

# =================================================== 3. kagome FM with DM
print("=" * 70)
print("3. Kagome ferromagnet with DM: H = -J sum S.S + D sum nu_ij z.(S_i x S_j) - h sum S^z")
kag = lattices.kagome()
JF, S3 = 1.0, 1.0


def kagome_sites_near(r, tol=1e-6):
    """True if Cartesian point r is a kagome site (in any cell)."""
    for b in kag.basis:
        n = np.linalg.solve(kag.A.T, r - b)
        if np.allclose(n, np.round(n), atol=tol):
            return True
    return False


def kagome_fm(D, h=0.0, S=S3):
    """Bonds of the kagome FM.  nu_ij = +1 when i -> j runs anticlockwise
    around the triangle that contains the bond (up AND down triangles),
    giving an out-of-plane DM vector D nu_ij z (Elhajal-Canals-Lacroix)."""
    bonds = []
    for a, b, R, d in kag.shells(1)[0]:
        if a >= b:
            continue                      # each undirected bond exactly once
        ra = kag.basis[a]
        rb = ra + d
        mid = 0.5 * (ra + rb)
        perp = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        for sgn in (1, -1):               # third vertex of the bond's triangle
            v = mid + sgn * perp * np.sqrt(3) / 2 * np.linalg.norm(d)
            if kagome_sites_near(v):
                break
        c = (ra + rb + v) / 3             # triangle centre
        cross = np.cross(np.r_[ra - c, 0], np.r_[rb - c, 0])[2]
        nu = 1.0 if cross > 0 else -1.0
        M = -JF * np.eye(3) + dm_matrix([0, 0, nu * D])
        bonds.append((a, b, d, M))
    return LSWT(kag.basis, [[0, 0, 1]] * 3, bonds, S=S, h=(0, 0, h))


fm0 = kagome_fm(0.0)
kk, xk, tk, lk = kag.kpath(["G", "K", "M", "G"], n=90)
w0 = fm0.bands(kk)
tb = kag.bands(kk, t=1.0)                  # -adjacency: flat band at +2
e0 = np.max(np.abs(w0 - JF * S3 * (4 + tb)))
print(f"  D=0: max |omega - JS(4 + eps_TB)| = {e0:.2e} (flat magnon band at 6JS = {6*JF*S3})")
assert e0 < 1e-6
print("  check passed: kagome FM magnons = kagome tight binding (flat band at 6JS)")

D = 0.2
h = 0.1
fmD = kagome_fm(D, h=h)
wD = fmD.bands(kk)
C, F, ens = fhs_chern(fmD, kag.B, nk=30)
print(f"  D = {D} J, h = {h} J: band minima/maxima:")
for nb in range(3):
    print(f"    band {nb+1}: [{ens[..., nb].min():.4f}, {ens[..., nb].max():.4f}]  Chern = {C[nb]:+.4f}")
Cr = np.round(C).astype(int)
assert np.allclose(C, Cr, atol=1e-6) and Cr.sum() == 0
assert sorted(np.abs(Cr).tolist()) == [0, 1, 1] and Cr[1] == 0
print(f"  check passed: integer Chern numbers {Cr.tolist()} summing to zero")
Cm, _, _ = fhs_chern(kagome_fm(-D, h=h), kag.B, nk=30)
assert np.allclose(np.round(Cm), -Cr)
print("  check passed: D -> -D reverses all Chern numbers")

# Thermal Hall conductivity (Matsumoto-Murakami), per layer:
#   kappa_xy = -(k_B^2 T / hbar) sum_n int d^2k/(2pi)^2 c2(rho_n) Omega_n(k)
# With Omega d^2k -> F (FHS plaquette flux) the integral is a plain sum.
# T is measured in units of J/k_B, so the printed number is kappa_xy in
# units of k_B J / hbar (multiply by k_B/hbar * J to get W/K per layer).
Ts = np.linspace(0.05, 3.0, 40)


def kappa_xy(Fp, en, Tt):
    rho = 1.0 / np.expm1(en / Tt)
    return -Tt * np.sum(c2(rho) * Fp) / (2 * np.pi) ** 2


kxy = np.array([kappa_xy(F, ens, Tt) for Tt in Ts])
_, Fm, ensm = fhs_chern(kagome_fm(-D, h=h), kag.B, nk=30)
kxy_m = np.array([kappa_xy(Fm, ensm, Tt) for Tt in Ts])
for Tt in (0.25, 0.5, 1.0, 2.0, 3.0):
    i = np.argmin(np.abs(Ts - Tt))
    print(f"  T = {Ts[i]:.2f} J:  kappa_xy = {kxy[i]:+.4f} k_B J/hbar   (D -> -D: {kxy_m[i]:+.4f})")
assert abs(kxy[0]) < 1e-3 * np.max(np.abs(kxy))
assert np.allclose(kxy, -kxy_m, atol=1e-10)
print("  check passed: kappa_xy -> 0 as T -> 0 (gap from h) and is odd in D")

fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
bandplot(ax[0], xk, w0, tk, lk, color="0.5", lw=1.5)
bandplot(ax[0], xk, wD, tk, lk, color="C0", lw=2)
ax[0].set_ylabel(r"$\omega/JS$")
ax[0].set_title(f"kagome FM magnons: D=0 (grey), D={D}J, h={h}J")
for nb in range(3):
    ax[0].text(xk[-1] * 1.01, wD[-1, nb], f"C={Cr[nb]:+d}", fontsize=9, va="center")
im = ax[1].imshow(F[:, :, 0].T * nk * nk / (2 * np.pi), origin="lower", cmap="RdBu_r",
                  extent=[0, 1, 0, 1])
ax[1].set_xlabel(r"$k_1/|b_1|$"); ax[1].set_ylabel(r"$k_2/|b_2|$")
ax[1].set_title("Berry curvature, lowest band (arb.)")
fig.colorbar(im, ax=ax[1])
ax[2].plot(Ts, kxy, "C3", lw=2)
ax[2].plot(Ts, kxy_m, "C3--", lw=1, label=r"$D\to -D$")
ax[2].legend(fontsize=9)
ax[2].set_xlabel(r"$k_BT/J$"); ax[2].set_ylabel(r"$\kappa_{xy}$  ($k_B J/\hbar$ per layer)")
ax[2].set_title("Magnon thermal Hall conductivity")
savefig(fig, CH, "kagome_fm_dm_topology")

# =================================================== 4. order by disorder
print("=" * 70)
print("4. Order by disorder: J1-J2 square lattice, J2 = 0.8 J1 > J1/2, S = 1/2")
# Two interpenetrating Neel sublattices (A: even x+y, B: odd) with relative
# angle phi.  The J1 field on each site cancels, so E_cl does not depend on
# phi; the zero-point energy of the spin waves does.
J1, J2 = 1.0, 0.8
ob_sites = np.array([[0, 0], [1, 1], [1, 0], [0, 1]], float)
ob_A = np.array([[2.0, 0.0], [0.0, 2.0]])


def ob_index(r):
    for i, s0 in enumerate(ob_sites):
        n = np.linalg.solve(ob_A.T, r - s0)
        if np.allclose(n, np.round(n)):
            return i


def j1j2_model(phi):
    nA = np.array([1.0, 0, 0]); nB = np.array([np.cos(phi), np.sin(phi), 0])
    bonds = []
    for i, r in enumerate(ob_sites):
        for d, Jb in (((1, 0), J1), ((0, 1), J1), ((1, 1), J2), ((1, -1), J2)):
            d = np.array(d, float)
            bonds.append((i, ob_index(r + d), d, Jb * np.eye(3)))
    return LSWT(ob_sites, [nA, -nA, nB, -nB], bonds, S=0.5)


phis = np.linspace(0, np.pi, 13)
nk = 20
f = (np.arange(nk) + 0.5) / nk
Bob = 2 * np.pi * np.linalg.inv(ob_A).T
Ecl_ob, Ezp_ob = [], []
for phi in phis:
    m = j1j2_model(phi)
    Ez = 0.0
    for i in f:
        for j in f:
            w, T, Am = m.colpa(i * Bob[0] + j * Bob[1], eps=1e-7)
            Ez += 0.5 * (np.sum(w) - np.trace(Am).real)
    Ezp_ob.append(Ez / (nk * nk * 4))
    Ecl_ob.append(m.classical_energy() / 4)
Ezp_ob = np.array(Ezp_ob); Ecl_ob = np.array(Ecl_ob)
for phi, e in zip(phis[::3], Ezp_ob[::3]):
    print(f"  phi = {np.degrees(phi):5.1f} deg: E_cl/N = {Ecl_ob[0]:+.4f} J1, E_zp/N = {e:+.5f} J1")
assert np.ptp(Ecl_ob) < 1e-12
assert np.argmin(Ezp_ob) in (0, len(phis) - 1) and np.argmax(Ezp_ob) == len(phis) // 2
assert np.allclose(Ezp_ob, Ezp_ob[::-1], atol=1e-8)
print(f"  check passed: classical energy flat in phi; quantum zero-point energy selects collinear"
      f" stripes (phi = 0, pi), barrier {Ezp_ob.max() - Ezp_ob.min():.4f} J1 per site")

fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.plot(np.degrees(phis), Ezp_ob - Ezp_ob.min(), "o-", color="C4")
ax.set_xlabel(r"angle $\phi$ between the two Néel sublattices (deg)")
ax.set_ylabel(r"$E_{zp}(\phi)-E_{zp}^{min}$  ($J_1$ per site)")
ax.set_title(r"Order by disorder, $J_2=0.8J_1$, $S=1/2$")
savefig(fig, CH, "order_by_disorder_j1j2")

print("=" * 70)
print(f"all checks passed in {time.time() - T0:.1f} s")
