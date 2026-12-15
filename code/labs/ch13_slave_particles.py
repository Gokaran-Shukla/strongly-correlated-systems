"""Lab 13 - Gutzwiller approximation, Brinkman-Rice and a RISB saddle-point solver.

What this script does
---------------------
1. Builds the per-site, per-spin non-interacting kinetic energy T(n) of three
   test beds: the Bethe lattice (semicircular DOS, half-bandwidth D = 1), the
   square lattice and the kagome lattice (H = -t sum c^dag c, t = 1, so the
   kagome flat band sits at +2t, at the TOP of the spectrum).
2. Gutzwiller approximation (GA) for the paramagnetic one-band Hubbard model:
       E(d) = q(d, n) * 2T(n) + U d,
   minimised over the double occupancy d.  At half filling this is the
   Brinkman-Rice (BR) problem with U_c = 8 |2T| and Z = 1 - (U/U_c)^2.
3. A single-band rotationally-invariant slave-boson (RISB) solver written in
   the "embedding" form (quasiparticle problem + 2-site embedding problem).
   It reproduces BR at half filling and the GA away from half filling.
4. The same RISB machinery for two orbitals with a Kanamori interaction and
   different bandwidths: orbital-selective Mott physics and Hund's coupling.

Units: Bethe lattice energies in units of the half-bandwidth D; square and
kagome lattice energies in units of t.  hbar = k_B = 1, T = 0 throughout.

Run from the repository root:  python3 code/labs/ch13_slave_particles.py
"""
import os
import sys
import time
from pathlib import Path

# Small dense matrices: multithreaded BLAS only adds overhead (one core is enough).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import brentq, minimize_scalar, root

from scslib import lattices
from scslib.plotting import savefig, plt

t_start = time.time()


# ============================================================================
# 1. Non-interacting kinetic energies T(n) (per site, per spin)
# ============================================================================
class BetheDOS:
    """Semicircular DOS rho(e) = 2/(pi D^2) sqrt(D^2 - e^2)."""

    def __init__(self, D=1.0):
        self.D = D

    def N(self, e):        # integrated DOS (per spin) up to e
        x = np.clip(e / self.D, -1, 1)
        return 0.5 + (x * np.sqrt(1 - x * x) + np.arcsin(x)) / np.pi

    def eF(self, nsig):    # Fermi level for per-spin filling nsig
        return brentq(lambda e: self.N(e) - nsig, -self.D, self.D)

    def T(self, nsig):     # int_{-D}^{eF} e rho(e) de  (per spin)
        x = np.clip(self.eF(nsig) / self.D, -1, 1)
        return -2 * self.D / (3 * np.pi) * (1 - x * x) ** 1.5

    def rho(self, e):
        x = e / self.D
        return np.where(np.abs(x) < 1, 2 / (np.pi * self.D) * np.sqrt(np.abs(1 - x * x)), 0)


class LatticeDOS:
    """T(n) and eF(n) from all Bloch eigenvalues on an n_k x n_k grid."""

    def __init__(self, lat, nk=120, t=1.0):
        ks = lat.kgrid(nk, shift=True)
        self.e = np.sort(lat.bands(ks, t).ravel())          # all states, per spin
        self.cum = np.concatenate([[0.0], np.cumsum(self.e)]) / len(self.e)
        self.name = lat.name

    def T(self, nsig):     # per-site per-spin kinetic energy at filling nsig
        m = nsig * len(self.e)
        i = int(np.floor(m))
        frac = m - i
        extra = frac * self.e[min(i, len(self.e) - 1)] / len(self.e)
        return self.cum[i] + extra

    def eF(self, nsig):
        return self.e[min(int(nsig * len(self.e)), len(self.e) - 1)]


bethe = BetheDOS(1.0)
square = LatticeDOS(lattices.square(), nk=200)
kag = LatticeDOS(lattices.kagome(), nk=120)

# Check: Bethe half filling T = -2D/(3 pi); grid T agrees with closed form.
assert abs(bethe.T(0.5) + 2 / (3 * np.pi)) < 1e-12
print("check passed: Bethe T(n=1) = -2D/(3 pi) = %.6f" % bethe.T(0.5))
print("square lattice T(n=1) per spin = %.5f t   (exact -8/pi^2 = %.5f)"
      % (square.T(0.5), -8 / np.pi ** 2))
assert abs(square.T(0.5) + 8 / np.pi ** 2) < 2e-3      # -8t/pi^2 per spin
print("check passed: square-lattice T(n=1) = -8t/pi^2 per spin")
print("kagome lattice T(n=1) per spin = %.5f t" % kag.T(0.5))

# ============================================================================
# 2. Gutzwiller approximation (paramagnetic, one band)
# ============================================================================


def q_factor(d, n):
    """Gutzwiller hopping reduction q(d, n) for n_up = n_dn = n/2."""
    ns = n / 2
    e = 1 - n + d          # empty-site probability
    p = ns - d             # singly-occupied (one spin) probability
    num = (np.sqrt(max(e, 0) * max(p, 0)) + np.sqrt(max(d, 0) * max(p, 0))) ** 2
    return num / (ns * (1 - ns))


def ga_solve(U, n, dos):
    """Minimise E(d) = q(d,n) * 2T(n) + U d. Returns (Z, d, E)."""
    eps = 2 * dos.T(n / 2)                     # both spins, per site
    lo, hi = max(0.0, n - 1), n / 2
    f = lambda d: q_factor(d, n) * eps + U * d
    grid = np.linspace(lo, hi, 401)
    d0 = grid[np.argmin([f(x) for x in grid])]
    a, b = max(lo, d0 - (hi - lo) / 400), min(hi, d0 + (hi - lo) / 400)
    r = minimize_scalar(f, bounds=(a, b), method="bounded",
                        options={"xatol": 1e-13})
    d = r.x if f(r.x) <= f(d0) else d0
    return q_factor(d, n), d, f(d)


# --- Brinkman-Rice at half filling -----------------------------------------
Uc_bethe = 8 * abs(2 * bethe.T(0.5))
Uc_sq = 8 * abs(2 * square.T(0.5))
Uc_kag = 8 * abs(2 * kag.T(0.5))
print("\nBrinkman-Rice critical interactions U_c = 8 |eps_bar|:")
print("  Bethe  : U_c = %.5f D   (32/(3 pi) = %.5f)" % (Uc_bethe, 32 / (3 * np.pi)))
print("  square : U_c = %.4f t   (W = 8t, U_c/W = %.3f)" % (Uc_sq, Uc_sq / 8))
print("  kagome : U_c = %.4f t   (W = 6t, U_c/W = %.3f)" % (Uc_kag, Uc_kag / 6))
assert abs(Uc_bethe - 32 / (3 * np.pi)) < 1e-12

for U in [0.5, 1.5, 2.5, 3.2]:
    Z, d, E = ga_solve(U, 1.0, bethe)
    Zbr = max(0, 1 - (U / Uc_bethe) ** 2)
    dbr = max(0, 0.25 * (1 - U / Uc_bethe))
    assert abs(Z - Zbr) < 1e-6 and abs(d - dbr) < 1e-6, (U, Z, Zbr)
print("check passed: numerical GA minimisation = BR closed form Z = 1-(U/Uc)^2, "
      "d = (1-U/Uc)/4")

# ============================================================================
# 3. RISB / Kotliar-Ruckenstein saddle point, single band, embedding form
# ============================================================================


def fermion_ops(nmodes):
    """Dense annihilation operators c_m on the full 2^nmodes Fock space
    (Jordan-Wigner, bit m = mode m, same sign rule as scslib.fock)."""
    dim = 1 << nmodes
    ops = []
    for m in range(nmodes):
        C = np.zeros((dim, dim))
        for s in range(dim):
            if (s >> m) & 1:
                sign = -1 if bin(s & ((1 << m) - 1)).count("1") % 2 else 1
                C[s ^ (1 << m), s] = sign
        ops.append(C)
    return ops


def sector(nmodes, N):
    """Indices of Fock states with N particles."""
    return np.array([s for s in range(1 << nmodes) if bin(s).count("1") == N])


# Embedding modes for one band: 0 = c_up, 1 = c_dn, 2 = f_up, 3 = f_dn
C1 = fermion_ops(4)
S1 = sector(4, 2)          # half-filled embedding: N = number of spin-orbitals
cu, cd, fu, fd = C1
num = lambda a: a.T @ a


def embed_single(U, mu, D, lamc):
    """Ground state of the single-band embedding Hamiltonian
       H_emb = U n_up n_dn - mu n + sum_s [D (c_s^dag f_s + h.c.) + lamc f_s f_s^dag]
    in the N = 2 sector. Returns <f f^dag>, <c^dag f>, <n_up n_dn>."""
    H = U * num(cu) @ num(cd) - mu * (num(cu) + num(cd))
    for c, f in ((cu, fu), (cd, fd)):
        H = H + D * (c.T @ f + f.T @ c) + lamc * (f @ f.T)
    Hs = H[np.ix_(S1, S1)]
    w, v = np.linalg.eigh(Hs)
    g = np.zeros(16)
    g[S1] = v[:, 0]
    return g @ (fu @ fu.T) @ g, g @ (cu.T @ fu) @ g, g @ (num(cu) @ num(cd)) @ g


def risb_single(U, n, dos, x0=(1.0, None)):
    """Solve the RISB saddle point at fixed density n (paramagnet, T = 0).

    Unknowns x = (R, mu).  For given R:
      Delta   = n/2                         (quasiparticle density)
      lam     = -R^2 eF0                    (fixes the qp Fermi sea = bare one)
      D       = R T / sqrt(Delta(1-Delta))  (from dL/dR = 0)
      lam_c   = -lam - D R (1-2Delta)/sqrt(Delta(1-Delta))   (from dL/dDelta = 0)
    Residuals: <f f^dag>_emb - Delta,  <c^dag f>_emb - R sqrt(Delta(1-Delta)).
    Returns dict with Z = R^2, d, energy E = 2 R^2 T + U d."""
    Dl = n / 2
    s = np.sqrt(Dl * (1 - Dl))
    T, eF0 = dos.T(Dl), dos.eF(Dl)

    def pieces(R, mu):
        lam = -R * R * eF0
        D = R * T / s
        lamc = -lam - D * R * (1 - 2 * Dl) / s
        return embed_single(U, mu, D, lamc)

    def F(x):
        R, mu = x
        ff, cf, _ = pieces(R, mu)
        return [ff - Dl, cf - R * s]

    R0, mu0 = x0
    if mu0 is None:
        mu0 = U / 2
    sol = root(F, [R0, mu0], method="hybr", options={"xtol": 1e-12})
    R, mu = sol.x
    ff, cf, d = pieces(R, mu)
    res = np.max(np.abs(F(sol.x)))
    return {"Z": R * R, "R": R, "mu": mu, "d": d, "E": 2 * R * R * T + U * d,
            "res": res}


def risb_half_filling(U, dos):
    """At half filling (p-h symmetric DOS) mu = U/2, lam = lam_c = 0 and only
    R is unknown: <c^dag f>_emb(R) = R/2.  R = 0 is always a (Mott) root; we
    bracket the non-trivial metallic root if it exists."""
    T = dos.T(0.5)
    F = lambda R: embed_single(U, U / 2, 2 * R * T, 0.0)[1] - R / 2
    if F(1e-6) <= 0:           # no metallic root: Brinkman-Rice insulator
        return 0.0
    return brentq(F, 1e-6, 1.0, xtol=1e-14)


print("\nSingle-band RISB at half filling (Bethe lattice):")
print("   U/D     Z_RISB      Z_BR=1-(U/Uc)^2")
Us_h = np.linspace(0.0, 3.8, 39)
Z_risb_h = []
for U in Us_h:
    R = risb_half_filling(U, bethe) if U > 0 else 1.0
    Z_risb_h.append(R * R)
Z_risb_h = np.array(Z_risb_h)
Z_br = np.clip(1 - (Us_h / Uc_bethe) ** 2, 0, None)
for U, z1, z2 in list(zip(Us_h, Z_risb_h, Z_br))[::6]:
    print("  %5.2f   %.6f    %.6f" % (U, z1, z2))
err_h = np.max(np.abs(Z_risb_h - Z_br))
print("max |Z_RISB - Z_BR| over U in [0, 3.8] = %.2e" % err_h)
assert err_h < 1e-6
print("check passed: RISB saddle point reproduces Brinkman-Rice exactly")

# away from half filling: compare with the GA minimisation
print("\nSingle-band RISB away from half filling (Bethe lattice, n = 0.8):")
print("   U/D     Z_RISB     Z_GA       d_RISB     d_GA       E_RISB     E_GA")
n_dop = 0.8
Us_d = np.linspace(0.0, 12.0, 25)
x = (1.0, None)
Zr_d, Zg_d = [], []
for U in Us_d:
    r = risb_single(U, n_dop, bethe, x0=x)
    x = (r["R"], r["mu"])
    Zg, dg, Eg = ga_solve(U, n_dop, bethe)
    Zr_d.append(r["Z"]); Zg_d.append(Zg)
    assert r["res"] < 1e-9
    assert abs(r["Z"] - Zg) < 1e-5 and abs(r["E"] - Eg) < 1e-7, (U, r, Zg, Eg)
    if abs(U - round(U / 3) * 3) < 1e-9:
        print("  %5.2f   %.6f   %.6f   %.6f   %.6f   %.6f  %.6f"
              % (U, r["Z"], Zg, r["d"], dg, r["E"], Eg))
Zinf = (1 - n_dop) / (1 - n_dop / 2)
r_big = risb_single(400.0, n_dop, bethe, x0=x)
print("large-U limit: Z(U=400) = %.5f,  (1-n)/(1-n/2) = %.5f" % (r_big["Z"], Zinf))
assert abs(r_big["Z"] - Zinf) < 5e-3
print("check passed: RISB = GA off half filling; Z -> (1-n)/(1-n/2) as U -> inf")

# ============================================================================
# 4. GA for three lattices: Z(U) at n = 1 and Z(n) at fixed U
# ============================================================================
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
u = np.linspace(0, 1.2, 121)
for dos, Uc, lab, mk in ((bethe, Uc_bethe, "Bethe", "o"), (square, Uc_sq, "square", "s"),
                         (kag, Uc_kag, "kagome", "^")):
    Zs = [ga_solve(x * Uc, 1.0, dos)[0] for x in u[::10]]
    ax[0].plot(u[::10], Zs, mk, label=f"{lab} (GA numerics)", ms=5)
ax[0].plot(u, np.clip(1 - u ** 2, 0, None), "k-", lw=1, label=r"$1-(U/U_c)^2$")
ax[0].plot(Us_h / Uc_bethe, Z_risb_h, "r--", lw=1.5, label="Bethe, RISB solver")
ax[0].set_xlabel(r"$U/U_c$"); ax[0].set_ylabel(r"$Z$")
ax[0].set_title("Brinkman-Rice at half filling")
ax[0].legend(fontsize=8)

ns = np.linspace(0.02, 1.98, 99)
print("\nGA quasiparticle weight Z(n) at U = 1.5 U_c(n=1):")
for dos, Uc, lab in ((bethe, Uc_bethe, "Bethe"), (square, Uc_sq, "square"),
                     (kag, Uc_kag, "kagome (t>0, flat band on top)")):
    Zn = np.array([ga_solve(1.5 * Uc, n, dos)[0] for n in ns])
    ax[1].plot(ns, Zn, label=lab)
    i09 = np.argmin(np.abs(ns - 0.9)); i11 = np.argmin(np.abs(ns - 1.1))
    i17 = np.argmin(np.abs(ns - 1.7))
    print("  %-32s Z(0.9)=%.3f  Z(1.1)=%.3f  Z(1.7)=%.3f" % (lab, Zn[i09], Zn[i11], Zn[i17]))
ax[1].axvspan(4 / 3, 2, color="orange", alpha=0.15, label="kagome flat band filled")
ax[1].set_xlabel("electrons per site $n$"); ax[1].set_ylabel("$Z$")
ax[1].set_title(r"GA: $Z(n)$ at $U = 1.5\,U_c(n=1)$")
ax[1].legend(fontsize=8)
savefig(fig, 13, "ga_brinkman_rice")

# DOS figure
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
e = np.linspace(-1.1, 1.1, 400)
ax[0].plot(e, bethe.rho(e)); ax[0].set_title("Bethe (D = 1)")
for a, dos, rng in ((ax[1], square, (-4.2, 4.2)), (ax[2], kag, (-4.2, 2.3))):
    a.hist(dos.e, bins=300, range=rng, density=True, histtype="step")
    a.set_title(dos.name + " (t = 1)")
for a in ax:
    a.set_xlabel(r"$\epsilon$"); a.set_ylabel(r"$\rho(\epsilon)$")
ax[2].set_ylim(0, 1.0)
ax[2].annotate("flat band\n(delta, 1/3 weight)", xy=(2.0, 0.95), xytext=(0.2, 0.75),
               arrowprops=dict(arrowstyle="->"), fontsize=8)
savefig(fig, 13, "dos_test_beds")

# ============================================================================
# 5. Two-orbital RISB with Kanamori interaction: orbital-selective Mott physics
# ============================================================================
# modes: 0 = c1up, 1 = c1dn, 2 = c2up, 3 = c2dn, 4..7 = f with the same labels
C2 = fermion_ops(8)
c = C2[:4]
f = C2[4:]
n_ = [x.T @ x for x in c]


def kanamori(U, J):
    """Two-orbital Kanamori Hamiltonian with U' = U - 2J (rotational invariance)."""
    Up = U - 2 * J
    H = U * (n_[0] @ n_[1] + n_[2] @ n_[3])
    H = H + Up * (n_[0] @ n_[3] + n_[1] @ n_[2])              # opposite spins
    H = H + (Up - J) * (n_[0] @ n_[2] + n_[1] @ n_[3])        # equal spins
    # spin flip  -J (c1up^dag c1dn c2dn^dag c2up + h.c.)
    sf = c[0].T @ c[1] @ c[3].T @ c[2]
    # pair hopping  +J (c1up^dag c1dn^dag c2dn c2up + h.c.)
    ph = c[0].T @ c[1].T @ c[3] @ c[2]
    H = H - J * (sf + sf.T) + J * (ph + ph.T)
    return H


# Check the atomic two-electron spectrum: U-3J (x3), U-J (x2), U+J (x1)
Uchk, Jchk = 4.0, 0.7
phys = [s for s in range(256) if s < 16 and bin(s).count("1") == 2]
w2 = np.sort(np.linalg.eigvalsh(kanamori(Uchk, Jchk)[np.ix_(phys, phys)]))
expect = np.sort([Uchk - 3 * Jchk] * 3 + [Uchk - Jchk] * 2 + [Uchk + Jchk])
assert np.allclose(w2, expect)
print("\ncheck passed: Kanamori two-electron multiplets U-3J (x3), U-J (x2), U+J")

S2 = sector(8, 4)
P = lambda M: M[np.ix_(S2, S2)]          # project onto the half-filled sector
Ntot = sum(n_)
# Everything is linear in U, J, mu, D_1, D_2: precompute the 70 x 70 blocks once.
HU = P(kanamori(1.0, 0.0))
HJ = P(kanamori(0.0, 1.0))
NP = P(Ntot)
HYB = [P(c[0].T @ f[0] + f[0].T @ c[0] + c[1].T @ f[1] + f[1].T @ c[1]),
       P(c[2].T @ f[2] + f[2].T @ c[2] + c[3].T @ f[3] + f[3].T @ c[3])]
CF = [P(c[0].T @ f[0]), P(c[2].T @ f[2])]   # <c_{a,up}^dag f_{a,up}>


def embed_two(U, J, Dv):
    """Half-filled, p-h symmetric two-orbital embedding problem (70 states)."""
    mu = (3 * U - 5 * J) / 2               # p-h symmetric chemical potential
    H = U * HU + J * HJ - mu * NP + Dv[0] * HYB[0] + Dv[1] * HYB[1]
    w, v = np.linalg.eigh(H)
    return v[:, 0], w[1] - w[0]


def risb_two(U, J, W, x0):
    """Solve <c_a^dag f_a> = R_a/2 for R = (R1, R2), D_a = 2 R_a T_a."""
    Ta = [-2 * Wa / (3 * np.pi) for Wa in W]

    def F(R):
        R = np.abs(R)
        g, _ = embed_two(U, J, [2 * R[0] * Ta[0], 2 * R[1] * Ta[1]])
        return [g @ CF[0] @ g - R[0] / 2, g @ CF[1] @ g - R[1] / 2]

    sol = root(F, x0, method="hybr", options={"xtol": 1e-11})
    R = np.abs(sol.x)
    g, _ = embed_two(U, J, [2 * R[0] * Ta[0], 2 * R[1] * Ta[1]])
    assert abs(g @ NP @ g - 2.0) < 1e-7      # physical density n = 2 (half filling)
    return R, np.max(np.abs(F(sol.x)))


W = (1.0, 0.5)          # half-bandwidths of the wide and the narrow band
print("Two-orbital RISB, half filling, half-bandwidths W1 = 1, W2 = 0.5:")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for k, JU in enumerate((0.0, 0.25)):
    Us2 = np.linspace(0.05, 4.0, 80)
    R = np.array([0.99, 0.99])
    Z1, Z2 = [], []
    for U in Us2:
        R, res = risb_two(U, JU * U, W, R)
        if R[0] < 1e-5 and R[1] < 1e-5:
            R = np.zeros(2)
        Z1.append(R[0] ** 2); Z2.append(R[1] ** 2)
        R = np.maximum(R, 1e-3)                  # restart away from R = 0 root
    Z1, Z2 = np.array(Z1), np.array(Z2)
    ax[k].plot(Us2, Z1, "-", label=r"$Z_1$ (wide, $W_1=1$)")
    ax[k].plot(Us2, Z2, "--", label=r"$Z_2$ (narrow, $W_2=0.5$)")
    ax[k].set_xlabel(r"$U/W_1$"); ax[k].set_ylabel("$Z$")
    ax[k].set_title(f"two-orbital RISB, J/U = {JU}")
    ax[k].legend(fontsize=9)
    th = 1e-4
    Uc2_ = Us2[np.argmax(Z2 < th)] if np.any(Z2 < th) else np.nan
    Uc1_ = Us2[np.argmax(Z1 < th)] if np.any(Z1 < th) else np.nan
    print("  J/U = %.2f: narrow band Z2 < 1e-4 first at U = %.2f, wide band Z1 < 1e-4 "
          "first at U = %.2f" % (JU, Uc2_, Uc1_))
    for Uq in (1.0, 2.0, 3.0):
        i = np.argmin(np.abs(Us2 - Uq))
        print("      U = %.2f :  Z1 = %.4f   Z2 = %.4f" % (Us2[i], Z1[i], Z2[i]))
    if JU == 0.0:
        Z1_J0, Z2_J0, U_J0 = Z1, Z2, Us2
    else:
        Z1_J, Z2_J = Z1, Z2
# Physics checks: U -> 0 gives Z -> 1; Hund's coupling separates the transitions
assert Z1_J0[0] > 0.99 and Z2_J0[0] > 0.99
assert np.any((Z2_J < 1e-4) & (Z1_J > 0.05)), "expected an orbital-selective window"
print("check passed: J > 0 opens a window with Z2 = 0 and Z1 > 0 "
      "(orbital-selective Mott phase)")
savefig(fig, 13, "two_orbital_osmt")

print("\ntotal runtime %.1f s" % (time.time() - t_start))
