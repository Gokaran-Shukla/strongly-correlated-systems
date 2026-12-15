"""Lab 31 - Topology meets correlations.

Part A  Kagome lattice with a flux pattern (complex nearest-neighbour hopping
        t1 exp(i phi nu_ab)) plus real second (t2) and third (t3) neighbour
        hopping.  We optimise the flatness ratio  f = gap / bandwidth  of the
        lowest band and compute its Chern number with the
        Fukui-Hatsugai-Suzuki (FHS) lattice method.  This is the type of
        model used by Tang, Mei and Wen (2011) to propose fractional Chern
        insulators in a nearly flat Chern band.

Part B  Kane-Mele-Hubbard model on the honeycomb lattice, treated in
        Hartree-Fock mean field with antiferromagnetic order either along z
        (S^z conserved, spin Chern number defined) or in the plane (x).  We
        follow the magnetisation m(U), the charge gap and the spin Chern
        number C_s = (C_up - C_dn)/2 and locate the transition from the
        quantum spin Hall insulator to the topologically trivial
        antiferromagnetic insulator.

Conventions: H = - sum t c^dag c (scslib), hbar = e = 1, lattice constant of
the kagome Bravais lattice a = 1 (NN distance 1/2), honeycomb NN distance 1.
Bloch Hamiltonians are built in the *periodic* (lattice) gauge
H_ab(k) = sum_R t_ab(R) exp(i k.R), so that H(k + G) = H(k), which the FHS
method needs.
Run:  python3 code/labs/ch31_topology_correlations.py   (about 30 s)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import minimize, brentq

from scslib import lattices
from scslib.plotting import savefig, bandplot, plt

T0 = time.time()
np.random.seed(31)

# ---------------------------------------------------------------------------
# Generic helpers: Bloch Hamiltonians on k grids and the FHS Chern number
# ---------------------------------------------------------------------------


def bloch(ks, hoppings, nb):
    """H(k) for an array of k points (nk, 2) in the periodic gauge.

    ``hoppings`` is a list of (a, b, Rcart, amplitude): the term
    amplitude * c^dag_{a, 0} c_{b, R}, i.e. H_ab(k) += amplitude e^{i k.R}."""
    H = np.zeros((len(ks), nb, nb), complex)
    for a, b, R, amp in hoppings:
        H[:, a, b] += amp * np.exp(1j * ks @ R)
    return H


def fhs_chern(hfun, B, n=36, bands=(0,)):
    """Chern number of the band set ``bands`` by Fukui-Hatsugai-Suzuki.

    hfun(ks) returns H(k) (nk, nb, nb) and must be periodic in k.
    Link variables U_mu(k) = det <u(k)|u(k+mu)> on an n x n grid; the
    plaquette phase F = arg(U1(k) U2(k+1) U1(k+2)^* U2(k)^*) is minus the
    Berry flux through the plaquette, because U ~ exp(-i A.dk) with the
    connection A = i<u|grad u>.  We return C = -sum F / 2 pi, which is the
    Chern number in the convention Omega = curl A, A = i<u|grad u> (Xiao,
    Chang and Niu), the same convention as the Kubo formula of Lab 33.  It is
    an integer for any n and equals C once the grid resolves the curvature."""
    f = np.arange(n) / n
    f1, f2 = np.meshgrid(f, f, indexing="ij")
    ks = np.stack([f1.ravel(), f2.ravel()], 1) @ B
    _, V = np.linalg.eigh(hfun(ks))
    U = V[:, :, list(bands)].reshape(n, n, V.shape[1], len(bands))

    def link(shift_axis):
        Us = np.roll(U, -1, axis=shift_axis)
        M = np.einsum("ijab,ijac->ijbc", U.conj(), Us)
        d = np.linalg.det(M)
        return d / np.abs(d)

    U1, U2 = link(0), link(1)
    F = np.angle(U1 * np.roll(U2, -1, 0) * np.roll(U1, -1, 1).conj() * U2.conj())
    return -F.sum() / (2 * np.pi), -F


# ---------------------------------------------------------------------------
# Part A: kagome flux model and flat Chern band
# ---------------------------------------------------------------------------
kag = lattices.kagome()
SH = kag.shells(3)
# orientation nu_ab = +1 for a->b along A->B->C->A, which is counter-clockwise
# in BOTH up and down triangles (they are related by inversion), so the flux
# is 3 phi per triangle and -6 phi per hexagon: zero net flux per cell.
NU = {(0, 1): 1, (1, 2): 1, (2, 0): 1, (1, 0): -1, (2, 1): -1, (0, 2): -1}


def kagome_hoppings(phi, t2, t3, t1=1.0):
    hop = []
    for a, b, R, d in SH[0]:
        # c^dag_a c_b with phase e^{+i phi nu_ab}: Hermitian since nu_ba = -nu_ab
        hop.append((a, b, np.array(R) @ kag.A, -t1 * np.exp(1j * phi * NU[(a, b)])))
    for a, b, R, d in SH[1]:
        hop.append((a, b, np.array(R) @ kag.A, -t2))
    for a, b, R, d in SH[2]:
        hop.append((a, b, np.array(R) @ kag.A, -t3))
    return hop


def flatness(params, n=24):
    """Return (f, gap, width) for the lowest kagome band on an n x n grid."""
    phi, t2, t3 = params
    E = np.linalg.eigvalsh(bloch(kag.kgrid(n), kagome_hoppings(phi, t2, t3), 3))
    W = np.ptp(E[:, 0])
    gap = E[:, 1].min() - E[:, 0].max()
    return gap / W, gap, W


# A.1 check: phi = t2 = t3 = 0 reproduces scslib's kagome bands
ksp, xp, tk, lb = kag.kpath(["G", "K", "M", "G"], n=80)
E_ref = kag.bands(ksp, 1.0)
E_new = np.linalg.eigvalsh(bloch(ksp, kagome_hoppings(0, 0, 0), 3))
assert np.allclose(E_ref, E_new, atol=1e-10)
print("check passed: periodic-gauge kagome H(k) has the same bands as scslib")
assert abs(E_new[:, 2].max() - 2.0) < 1e-9 and abs(E_new[:, 2].min() - 2.0) < 1e-9
print("check passed: flat band at E = +2t for the pure NN model")

# A.2 two-parameter map f(phi, t2) at t3 = 0
phis = np.linspace(0.02, np.pi / 2, 40)
t2s = np.linspace(-0.6, 0.6, 49)
fmap = np.array([[flatness((p, s, 0.0), n=18)[0] for s in t2s] for p in phis])
i, j = np.unravel_index(np.argmax(fmap), fmap.shape)
best2 = (phis[i], t2s[j])
print(f"best on (phi, t2) grid, t3 = 0: phi = {best2[0]:.3f}, t2 = {best2[1]:.3f}, "
      f"f = {fmap[i, j]:.1f}")

# A.3 refine with t3 switched on (Nelder-Mead on the 3 parameters)
# multi-start over the initial t3: Nelder-Mead finds local optima only
res = None
for t3_init in (-0.15, -0.05, 0.05, 0.15):
    r = minimize(lambda p: -flatness(p)[0], [best2[0], best2[1], t3_init],
                 method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3})
    print(f"  start t3 = {t3_init:+.2f}: f = {-r.fun:6.1f} at "
          f"(phi, t2, t3) = ({r.x[0]:.3f}, {r.x[1]:.3f}, {r.x[2]:.3f})")
    if res is None or r.fun < res.fun:
        res = r
phi_o, t2_o, t3_o = res.x
f_o, g_o, W_o = flatness(res.x, n=60)
print(f"optimised: phi = {phi_o:.4f} ({phi_o/np.pi:.3f} pi), t2 = {t2_o:.4f}, "
      f"t3 = {t3_o:.4f}")
print(f"  lowest band width W = {W_o:.4f} t, gap = {g_o:.4f} t, "
      f"flatness f = {f_o:.1f}  (60x60 grid)")
assert f_o > 30, "flatness optimisation failed"

# A.4 Chern numbers by FHS
hk_opt = lambda ks: bloch(ks, kagome_hoppings(*res.x), 3)
C_flat, F_flat = fhs_chern(hk_opt, kag.B, n=36, bands=(0,))
C_all, _ = fhs_chern(hk_opt, kag.B, n=36, bands=(0, 1, 2))
C_mid, _ = fhs_chern(hk_opt, kag.B, n=36, bands=(1,))
C_top, _ = fhs_chern(hk_opt, kag.B, n=36, bands=(2,))
print(f"FHS Chern numbers (36x36): C1 = {C_flat:+.4f}, C2 = {C_mid:+.4f}, "
      f"C3 = {C_top:+.4f}, total = {C_all:+.4f}")
assert abs(C_flat - round(C_flat)) < 1e-8 and abs(round(C_flat)) == 1
assert abs(C_all) < 1e-8
print("check passed: flat band has |C| = 1 and the Chern numbers sum to zero")
C_coarse, _ = fhs_chern(hk_opt, kag.B, n=8, bands=(0,))
print(f"  FHS on a coarse 8x8 grid already gives C1 = {C_coarse:+.4f}")

# figure 1: flatness map + optimised bands + Berry curvature of flat band
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
im = ax[0].pcolormesh(t2s, phis / np.pi, fmap, shading="auto", cmap="magma")
fig.colorbar(im, ax=ax[0], label="flatness  gap / W")
ax[0].plot(best2[1], best2[0] / np.pi, "c*", ms=12)
ax[0].set_xlabel("$t_2/t_1$")
ax[0].set_ylabel(r"$\phi/\pi$")
ax[0].set_title("lowest band, $t_3=0$")
Eo = np.linalg.eigvalsh(hk_opt(ksp))
bandplot(ax[1], xp, Eo, tk, lb, color="C0")
ax[1].set_ylabel("E / $t_1$")
ax[1].set_title(f"optimised: f = {f_o:.0f}, C = {round(C_flat):+d}")
nfh = F_flat.shape[0]
im = ax[2].imshow((F_flat * nfh ** 2 / (2 * np.pi)).T, origin="lower",
                  extent=[0, 1, 0, 1], cmap="RdBu_r")
fig.colorbar(im, ax=ax[2], label=r"$F_{12}\,N^2/2\pi$")
ax[2].set_xlabel("$k_1$ (units of $b_1$)")
ax[2].set_ylabel("$k_2$ (units of $b_2$)")
ax[2].set_title("FHS field strength, flat band")
savefig(fig, 31, "kagome_flat_chern")

# ---------------------------------------------------------------------------
# Part B: Kane-Mele-Hubbard mean field
# ---------------------------------------------------------------------------
hc = lattices.honeycomb()
hsh = hc.shells(2)


def haldane_nu(a, d2):
    """nu_ij = sign of (d1 x d2)_z for the NNN hop a -> a + d2 via the
    intermediate NN site.  Returns +1 or -1."""
    for (a1, b1, R1, d1) in hsh[0]:
        if a1 != a:
            continue
        rest = d2 - d1
        if any(np.allclose(rest, dd) for (aa, bb, RR, dd) in hsh[0] if aa == b1):
            return int(np.sign(d1[0] * rest[1] - d1[1] * rest[0]))
    raise RuntimeError("no path")


NNN = [(a, b, np.array(R) @ hc.A, haldane_nu(a, d)) for a, b, R, d in hsh[1]]
NN = [(a, b, np.array(R) @ hc.A) for a, b, R, d in hsh[0]]
EPS = np.array([1.0, -1.0])          # staggering sign on sublattices A, B


def km_spin_block(ks, s, lam, M):
    """2x2 Bloch block for spin s = +1/-1 of H_KM + staggered Zeeman.

    H = -t sum_<ij> c^dag c + i lam sum_<<ij>> nu_ij s c^dag c
        - M s sum_i eps_i n_i,s  (M = U m / 2, z-axis Neel field)."""
    H = np.zeros((len(ks), 2, 2), complex)
    for a, b, R in NN:
        H[:, a, b] += -1.0 * np.exp(1j * ks @ R)
    for a, b, R, nu in NNN:
        H[:, a, b] += 1j * lam * nu * s * np.exp(1j * ks @ R)
    for a in range(2):
        H[:, a, a] += -M * s * EPS[a]
    return H


def km_full(ks, lam, M, axis):
    """4x4 Bloch Hamiltonian (spin up block, spin down block) with Neel
    field of size M along 'z' or 'x'."""
    H = np.zeros((len(ks), 4, 4), complex)
    H[:, :2, :2] = km_spin_block(ks, +1, lam, 0.0)
    H[:, 2:, 2:] = km_spin_block(ks, -1, lam, 0.0)
    for a in range(2):
        if axis == "z":
            H[:, a, a] += -M * EPS[a]
            H[:, 2 + a, 2 + a] += +M * EPS[a]
        else:   # -M eps_a sigma_x couples (a, up) and (a, down)
            H[:, a, 2 + a] += -M * EPS[a]
            H[:, 2 + a, a] += -M * EPS[a]
    return H


KG = hc.kgrid(36, shift=True)        # shifted grid: avoids sitting exactly on K


def mf_energy(m, U, lam, axis):
    """Mean-field energy per site at half filling, Eq. (31.29):
    E/N = (1/N) sum_occ eps + U/4 + U m^2/4, with M = U m / 2."""
    E = np.linalg.eigvalsh(km_full(KG, lam, U * m / 2, axis))
    eband = E[:, :2].sum() / (len(KG) * 2)       # 2 sites per cell, 2 bands filled
    return eband + U / 4 + U * m ** 2 / 4


def solve_m(U, lam, axis):
    """Minimise the HF energy over the staggered moment m in [0, 1]."""
    ms = np.linspace(0, 1, 41)
    Es = [mf_energy(m, U, lam, axis) for m in ms]
    k = int(np.argmin(Es))
    if k == 0:
        return 0.0, Es[0]
    r = minimize(lambda x: mf_energy(x[0], U, lam, axis), [ms[k]],
                 bounds=[(0, 1)], method="L-BFGS-B")
    return float(r.x[0]), float(r.fun)


lam = 0.1
mass_KM = 3 * np.sqrt(3) * lam
print(f"\nKane-Mele lambda = {lam}: Haldane mass at K = 3 sqrt(3) lambda = {mass_KM:.4f}, "
      f"QSH gap 6 sqrt(3) lambda = {2*mass_KM:.4f}")

# B.1 U = 0 checks: gap and spin Chern number
Kpt = np.array(hc.hs_points["K"])
eK = np.linalg.eigvalsh(km_spin_block(Kpt[None], +1, lam, 0.0))[0]
assert abs((eK[1] - eK[0]) - 2 * mass_KM) < 1e-9
Cup, _ = fhs_chern(lambda k: km_spin_block(k, +1, lam, 0.0), hc.B, 30, (0,))
Cdn, _ = fhs_chern(lambda k: km_spin_block(k, -1, lam, 0.0), hc.B, 30, (0,))
print(f"U = 0: gap at K = {eK[1]-eK[0]:.4f}, C_up = {Cup:+.3f}, C_dn = {Cdn:+.3f}")
assert round(Cup) == -round(Cdn) and abs(round(Cup)) == 1
print("check passed: QSH phase, C_up = -C_dn = +-1 (spin Chern number 1)")

def onset(lam_, axis, lo, hi, tol=2e-3):
    """Bisection for the smallest U with a non-zero HF moment (m > 1e-3)."""
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if solve_m(mid, lam_, axis)[0] > 1e-3:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# B.2 lambda = 0 check: honeycomb Hubbard mean-field U_c ~ 2.23 t
Us0 = np.linspace(1.8, 3.6, 19)
m0 = np.array([solve_m(U, 0.0, "z")[0] for U in Us0])
Uc0 = onset(0.0, "z", 1.8, 3.0)
print(f"lambda = 0: Neel moment appears at U_c = {Uc0:.3f} t on a 36x36 k grid "
      f"(thermodynamic-limit HF value about 2.23 t)")
assert 2.1 < Uc0 < 2.5

# B.3 lambda = 0.1: z vs x order, spin Chern number, gap
Us = np.linspace(1.5, 6.0, 31)
rows = []
for U in Us:
    mz, Ez = solve_m(U, lam, "z")
    mx, Ex = solve_m(U, lam, "x")
    ez = np.linalg.eigvalsh(km_full(KG, lam, U * mz / 2, "z"))
    ex = np.linalg.eigvalsh(km_full(KG, lam, U * mx / 2, "x"))
    gz = ez[:, 2].min() - ez[:, 1].max()
    gx = ex[:, 2].min() - ex[:, 1].max()
    M = U * mz / 2
    cu, _ = fhs_chern(lambda k: km_spin_block(k, +1, lam, M), hc.B, 24, (0,))
    cd, _ = fhs_chern(lambda k: km_spin_block(k, -1, lam, M), hc.B, 24, (0,))
    rows.append((U, mz, mx, Ez, Ex, gz, gx, 0.5 * (cu - cd)))
rows = np.array(rows)
print("\n   U     m_z     m_x    E_x-E_z    gap(z)   gap(x)  C_s(z)")
for r in rows[::3]:
    print(f"{r[0]:5.2f}  {r[1]:6.3f}  {r[2]:6.3f}  {r[4]-r[3]:+.2e}  {r[5]:7.4f}  "
          f"{r[6]:7.4f}  {r[7]:+.2f}")

Uc_x = onset(lam, "x", 1.5, 4.0)
Uc_z = onset(lam, "z", 1.5, 4.0)
# topological transition of the z-constrained state: U m_z / 2 = 3 sqrt(3) lambda
f_top = lambda U: U * solve_m(U, lam, "z")[0] / 2 - mass_KM
U_top = brentq(f_top, Uc_z, Uc_z + 1.0, xtol=1e-3)
print(f"\nonset of in-plane Neel order  U_c^x = {Uc_x:.3f} t")
print(f"onset of z-axis Neel order    U_c^z = {Uc_z:.3f} t")
print(f"z state: spin Chern number 1 -> 0 at U_top = {U_top:.3f} t "
      f"(U m_z/2 = 3 sqrt(3) lambda, gap closes at K or K')")
assert Uc_x < Uc_z <= U_top + 1e-3
mag = rows[:, 2] > 0.05
assert np.all(rows[mag, 4] <= rows[mag, 3] + 1e-7)
print("check passed: in-plane (x) Neel order has the lower HF energy "
      "(easy-plane anisotropy from SOC) and sets in first")
assert rows[:, 6].min() > 0.99 * rows[0, 6]
print(f"check passed: with x order the gap never closes "
      f"(min gap {rows[:, 6].min():.4f} t >= U=0 gap {rows[0, 6]:.4f} t);"
      " the QSH phase is lost by symmetry breaking, not by a gap closing")
assert np.all(np.abs(np.abs(rows[rows[:, 0] < Uc_z - 0.05, 7]) - 1) < 1e-6)
assert np.all(np.abs(rows[rows[:, 0] > U_top + 0.05, 7]) < 1e-6)
print("check passed: |C_s| = 1 below U_c^z and C_s = 0 above U_top")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(rows[:, 0], rows[:, 2], "s-", ms=3, label="$m_x$ (in-plane)")
ax[0].plot(rows[:, 0], rows[:, 1], "o--", ms=3, label="$m_z$")
ax[0].plot(Us0, m0, ":", color="gray", label=r"$m$, $\lambda=0$")
ax[0].set_xlabel("U / t"); ax[0].set_ylabel("staggered moment m")
ax[0].legend()
ax[1].plot(rows[:, 0], rows[:, 6], "s-", ms=3, label="x order")
ax[1].plot(rows[:, 0], rows[:, 5], "o--", ms=3, label="z order")
ax[1].axvline(U_top, color="k", ls="--", lw=0.8)
ax[1].set_xlabel("U / t"); ax[1].set_ylabel("charge gap / t")
ax[1].legend(); ax[1].set_title("gap closes only for z order")
ax[2].step(rows[:, 0], np.abs(rows[:, 7]), where="mid", color="C3")
ax[2].axvline(Uc_x, color="C0", ls=":", lw=1, label="$U_c^x$")
ax[2].axvline(U_top, color="k", ls="--", lw=0.8, label="$U_{top}$ (z)")
ax[2].set_xlabel("U / t"); ax[2].set_ylabel("$|C_s|$ (z order)")
ax[2].legend(fontsize=9)
savefig(fig, 31, "kane_mele_hubbard_mf")

print(f"\nall checks passed; runtime {time.time()-T0:.1f} s")
