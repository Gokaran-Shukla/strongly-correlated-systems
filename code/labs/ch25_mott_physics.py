"""Lab 25 - Mott insulators, charge-transfer insulators and spectral-weight transfer.

Three parts:

(a) Hubbard-I spectral functions on the square and kagome lattices.
    The atomic Green's function at half filling (mu = U/2, energies measured
    from mu) is G_at(w) = w / (w^2 - U^2/4); Hubbard-I replaces the band
    Green's function 1/(w - eps) by 1/(G_at(w)^-1 - eps).  For every band
    energy eps the two poles and their weights are known in closed form,
    so the density of states is an exact sum of weighted poles.

(b) A NiO-like cluster model: two e_g orbitals of a d8 ion (Kanamori U, J)
    plus one symmetry-adapted ligand orbital per e_g orbital, hopping T.
    Exact diagonalisation in the full 2^8 Fock space.  The charge-transfer
    energy Delta and the d-d repulsion U_dd = U + J are the Zaanen-Sawatzky-
    Allen (ZSA) parameters; the character of the first removal state tells
    Mott-Hubbard (d7-like) from charge-transfer (d8 L-like) insulators.

(c) Spectral-weight transfer on hole doping: a 6-site Hubbard ring at large
    U.  The low-energy addition weight per site grows like 2x (not x) - the
    hallmark of a doped Mott insulator (Eskes, Meinders and Sawatzky).

Run from the repository root:   python3 code/labs/ch25_mott_physics.py
"""
import os
import sys
import time

# one BLAS thread: the matrices are small and the lab must run on one core
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy.sparse as sp

from scslib import lattices, fock, greens
from scslib.plotting import savefig, plt

T0 = time.time()
np.random.seed(25)


def check(cond, msg):
    assert cond, "CHECK FAILED: " + msg
    print("  check passed:", msg)


# =====================================================================
# Small dense Fock-space toolkit (Jordan-Wigner), used in parts (b), (c)
# =====================================================================
def annihilators(nmodes):
    """Return list of sparse annihilation operators c_m on the full Fock
    space of ``nmodes`` modes.  Basis state |n> has bit m = occupation of m;
    c_m |n> = (-1)^(# occupied modes below m) |n - e_m>."""
    dim = 1 << nmodes
    states = np.arange(dim)
    ops = []
    for m in range(nmodes):
        occ = (states >> m) & 1
        src = states[occ == 1]
        dst = src ^ (1 << m)
        below = np.array([bin(s & ((1 << m) - 1)).count("1") for s in src])
        sgn = np.where(below % 2, -1.0, 1.0)
        ops.append(sp.csr_matrix((sgn, (dst, src)), shape=(dim, dim)))
    return ops


def number_sector(nmodes, n):
    """Indices of Fock states with exactly n particles."""
    s = np.arange(1 << nmodes)
    pc = np.array([bin(x).count("1") for x in s])
    return np.where(pc == n)[0]


# =====================================================================
# (a) Hubbard-I
# =====================================================================
print("\n(a) Hubbard-I spectral functions")


def hubbard_I_poles(eps, U):
    """Poles and weights of 1/(w - U^2/(4w) - eps) for an array of eps.
    w_pm = (eps +- sqrt(eps^2 + U^2))/2,  weight_pm = w_pm/(w_pm - w_mp)."""
    r = np.sqrt(eps**2 + U**2)
    wp, wm = 0.5 * (eps + r), 0.5 * (eps - r)
    with np.errstate(invalid="ignore", divide="ignore"):
        zp = np.where(r > 0, wp / r, 0.5)
    zm = 1.0 - zp
    return wp, wm, zp, zm


def dos_from_poles(w, poles, weights, eta):
    """sum_i z_i L(w - p_i) with Lorentzian L: bin the poles on the (uniform)
    w grid, then convolve with a Lorentzian kernel (fast and exact up to the
    bin width)."""
    out = np.zeros_like(w)
    dw = w[1] - w[0]
    edges = np.concatenate([w - dw / 2, [w[-1] + dw / 2]])
    for p, z in zip(poles, weights):
        h, _ = np.histogram(p, bins=edges, weights=z)
        kern = greens.lorentzian(np.arange(-len(w) + 1, len(w)) * dw, 0.0, eta)
        out += np.convolve(h, kern, mode="valid")
    return out


# square lattice band energies on a fine grid; kagome bands on a grid
sq = lattices.square()
ks_sq = sq.kgrid(120)
eps_sq = sq.bands(ks_sq, 1.0).ravel()
kag = lattices.kagome()
ks_kg = kag.kgrid(60)
eps_kg = kag.bands(ks_kg, 1.0).ravel()           # flat band at +2t
eps_kg_c = eps_kg - eps_kg.mean()                # centre the kagome DOS

w = np.linspace(-9, 9, 1801)
eta = 0.08
Us = [0.0, 2.0, 4.0, 8.0]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
gaps_sq = {}
for U in Us:
    for ax, eps, name in ((axes[0], eps_sq, "square"), (axes[1], eps_kg_c, "kagome")):
        wp, wm, zp, zm = hubbard_I_poles(eps, U)
        if U == 0:
            poles, wts = [eps], [np.ones_like(eps)]
        else:
            poles, wts = [wp, wm], [zp, zm]
        A = sum(dos_from_poles(w, [p], [z], eta) for p, z in zip(poles, wts)) / eps.size
        ax.plot(w, A + 0.0, label=f"U = {U:g}t")
        if U > 0:
            # total weight of each Hubbard band and the gap
            check(abs(zp.mean() + zm.mean() - 1) < 1e-12,
                  f"{name}, U={U:g}: pole weights sum to 1")
            if name == "square":
                gap = wp.min() - wm.max()
                gaps_sq[U] = gap
                D = np.abs(eps).max()
                print(f"  square U={U:g}t: UHB weight {zp.mean():.4f}, "
                      f"LHB weight {zm.mean():.4f}, gap {gap:.4f}t "
                      f"(formula sqrt(D^2+U^2)-D = {np.hypot(D, U) - D:.4f}t)")
                check(abs(zp.mean() - 0.5) < 1e-6, "p-h symmetric: each Hubbard band carries 1/2")
                check(abs(gap - (np.hypot(D, U) - D)) < 1e-6, "Hubbard-I gap = sqrt(D^2+U^2) - D")
            else:
                print(f"  kagome U={U:g}t: UHB weight {zp.mean():.4f}, "
                      f"gap {wp.min() - wm.max():.4f}t")
        ax.set_title(f"Hubbard-I DOS, {name} lattice")
        ax.set_xlabel(r"$\omega - \mu$ (units of $t$)")
for ax in axes:
    ax.set_ylabel(r"$A(\omega)$ per site and spin")
    ax.legend(fontsize=9)
savefig(fig, 25, "hubbard_I_dos")
check(all(g > 0 for g in gaps_sq.values()),
      "Hubbard-I opens a gap for every U > 0 (its known failure: no metal)")

# =====================================================================
# (b) NiO-like cluster: Mott-Hubbard vs charge-transfer
# =====================================================================
print("\n(b) d8 cluster model (2 e_g orbitals + 2 ligand orbitals)")
# mode order: d_a up, d_a dn, d_b up, d_b dn, L_a up, L_a dn, L_b up, L_b dn
NM = 8
C = annihilators(NM)
Cd = [c.T.tocsr() for c in C]
n = [Cd[m] @ C[m] for m in range(NM)]
d_modes = [0, 1, 2, 3]
L_modes = [4, 5, 6, 7]


def dmode(orb, spin):
    return 2 * orb + spin


def lmode(orb, spin):
    return 4 + 2 * orb + spin


# Pre-build every operator piece once, restricted to the N = 5, 6, 7 sectors.
# The Hamiltonian is linear in (eps_d, U, U', J, T), so each H is a cheap
# linear combination of small dense matrices.
def _pieces():
    a, b = 0, 1
    P = {}
    P["U"] = sum(n[dmode(o, 0)] @ n[dmode(o, 1)] for o in range(2))
    P["Up"] = sum(n[dmode(a, s)] @ n[dmode(b, s2)] for s in range(2) for s2 in range(2))
    P["Jpar"] = sum(n[dmode(a, s)] @ n[dmode(b, s)] for s in range(2))
    sf = Cd[dmode(a, 0)] @ C[dmode(a, 1)] @ Cd[dmode(b, 1)] @ C[dmode(b, 0)]
    ph = Cd[dmode(a, 0)] @ Cd[dmode(a, 1)] @ C[dmode(b, 1)] @ C[dmode(b, 0)]
    P["Jsfph"] = -(sf + sf.T) + (ph + ph.T)           # spin flip and pair hopping
    P["nd"] = sum(n[m] for m in d_modes)
    P["T"] = sum(Cd[dmode(o, s)] @ C[lmode(o, s)] + Cd[lmode(o, s)] @ C[dmode(o, s)]
                 for o in range(2) for s in range(2))
    return P


PIECES = _pieces()
SECT = {k: number_sector(NM, k) for k in (5, 6, 7)}
DENSE = {k: {name: M[idx][:, idx].toarray() for name, M in PIECES.items()}
         for k, idx in SECT.items()}


def cluster_H(U, J, Delta, T, N):
    """Kanamori e_g^2 cluster in the N-particle sector (dense).
    U' = U - 2J; parallel-spin inter-orbital pairs get U' - J.
    eps_d - eps_L is chosen so that E(d9 L) - E(d8) = Delta at T = 0:
    E(d8, triplet) = 2 eps_d + U - 3J, E(d9) = 3 eps_d + 3U - 5J
    => Delta = eps_d - eps_L + 2U - 2J.  We set eps_L = 0."""
    D = DENSE[N]
    eps_d = Delta - 2 * U + 2 * J
    return (U * D["U"] + (U - 2 * J) * D["Up"] - J * D["Jpar"] + J * D["Jsfph"]
            + eps_d * D["nd"] + T * D["T"])


def cluster_spectra(U, J, Delta, T, w=None, eta=0.15):
    """Gap, d occupancies and (if w is given) d/ligand-resolved spectra."""
    e6, v6 = np.linalg.eigh(cluster_H(U, J, Delta, T, 6))
    e5, v5 = np.linalg.eigh(cluster_H(U, J, Delta, T, 5))
    e7, v7 = np.linalg.eigh(cluster_H(U, J, Delta, T, 7))
    gap = e5[0] + e7[0] - 2 * e6[0]
    nd5 = v5[:, 0] @ DENSE[5]["nd"] @ v5[:, 0]
    nd6 = v6[:, 0] @ DENSE[6]["nd"] @ v6[:, 0]
    out = {}
    if w is not None:
        # ground-state manifold (the d8 triplet is threefold degenerate)
        g = np.where(e6 < e6[0] + 1e-8)[0]
        for label, Sx, ex, vx, ops, sign in (("rem", SECT[5], e5, v5, C, -1),
                                             ("add", SECT[7], e7, v7, Cd, +1)):
            Ad = np.zeros_like(w)
            AL = np.zeros_like(w)
            for gi in g:
                psi = np.zeros(1 << NM)
                psi[SECT[6]] = v6[:, gi]
                for modes, Aout in ((d_modes, Ad), (L_modes, AL)):
                    for m in modes:
                        amp = vx.T @ (ops[m] @ psi)[Sx]
                        wn = sign * (ex - e6[0])
                        for wk, ak in zip(wn, amp):
                            if abs(ak) > 1e-10:
                                Aout += ak**2 * greens.lorentzian(w, wk, eta)
            out[label] = (Ad / len(g), AL / len(g), ex[0])
    return out, gap, nd5, nd6


U, J = 7.0, 0.9                           # eV, typical Ni2+ scale (U_dd = U + J)
# T = 0 checks: gap = min(Delta, U + J)
for Delta in (3.0, 12.0):
    _, gap0, nd5, _ = cluster_spectra(U, J, Delta, 0.0)
    expect = min(Delta, U + J)
    print(f"  T=0, U={U}, J={J}, Delta={Delta}: gap {gap0:.4f} eV, "
          f"min(Delta, U+J) = {expect:.4f} eV, n_d(first removal) = {nd5:.3f}")
    check(abs(gap0 - expect) < 1e-9, f"T=0 gap equals min(Delta, U+J) for Delta={Delta}")

wgrid = np.linspace(-14, 14, 1401)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, Delta, title in ((axes[0], 12.0, "Mott-Hubbard ($\\Delta > U_{dd}$)"),
                         (axes[1], 3.0, "charge-transfer ($\\Delta < U_{dd}$)")):
    out, gap, nd5, nd6 = cluster_spectra(U, J, Delta, 2.0, wgrid)
    Ad_r, AL_r, _ = out["rem"]
    Ad_a, AL_a, _ = out["add"]
    ax.fill_between(wgrid, Ad_r, alpha=0.35, color="C0", label="removal, d")
    ax.plot(wgrid, AL_r, color="C1", label="removal, ligand")
    ax.fill_between(wgrid, Ad_a, alpha=0.35, color="C3", label="addition, d")
    ax.set_title(f"{title}\nT=2 eV, gap = {gap:.2f} eV, first removal n_d = {nd5:.2f}")
    ax.set_xlabel(r"excitation energy $\omega$ (eV, relative to $E_0(N)$)")
    print(f"  T=2: Delta={Delta}: gap {gap:.3f} eV, n_d(GS) = {nd6:.3f}, "
          f"n_d(first removal state) = {nd5:.3f}")
axes[0].set_ylabel("spectral weight (arb.)")
axes[0].legend(fontsize=8)
savefig(fig, 25, "cluster_spectra_MH_vs_CT")

# ZSA map: gap and character of the first removal state over (Delta, U)
Dv = np.linspace(0.5, 12, 24)
Uv = np.linspace(0.5, 12, 24)
GAP = np.zeros((len(Uv), len(Dv)))
CHR = np.zeros_like(GAP)
for i, Ui in enumerate(Uv):
    for j, Dj in enumerate(Dv):
        _, g_, nd5, _ = cluster_spectra(Ui, 0.13 * Ui, Dj, 2.0)
        GAP[i, j] = g_
        CHR[i, j] = nd5
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
im = axes[0].pcolormesh(Dv, Uv, GAP, shading="auto", cmap="viridis")
fig.colorbar(im, ax=axes[0], label="cluster gap (eV)")
axes[0].plot(Dv, Dv / 1.13, "w--", label=r"$\Delta = U_{dd} = U + J$")
axes[0].set_title("ZSA map: charge gap")
im = axes[1].pcolormesh(Dv, Uv, CHR, shading="auto", cmap="coolwarm")
fig.colorbar(im, ax=axes[1], label=r"$n_d$ of first removal state")
axes[1].plot(Dv, Dv / 1.13, "k--")
axes[1].set_title(r"character: $n_d\approx1$ Mott-Hubbard, $n_d\approx2$ CT")
for ax in axes:
    ax.set_xlabel(r"$\Delta$ (eV)")
    ax.set_ylabel(r"$U$ (eV), $J = 0.13U$, $T = 2$ eV")
axes[0].legend(fontsize=8, loc="lower right")
savefig(fig, 25, "zsa_map")
iMH = (np.abs(Uv - 3.0)).argmin(); jMH = (np.abs(Dv - 11.0)).argmin()
iCT = (np.abs(Uv - 11.0)).argmin(); jCT = (np.abs(Dv - 3.0)).argmin()
print(f"  ZSA map corners: (U={Uv[iMH]:.2f}, Delta={Dv[jMH]:.2f}) n_d={CHR[iMH, jMH]:.3f};"
      f"  (U={Uv[iCT]:.2f}, Delta={Dv[jCT]:.2f}) n_d={CHR[iCT, jCT]:.3f}")
check(CHR[iMH, jMH] < 1.4, "small U, large Delta: first removal state is d7-like (Mott-Hubbard)")
check(CHR[iCT, jCT] > 1.6, "large U, small Delta: first removal state is d8L-like (charge transfer)")

# =====================================================================
# (c) Spectral-weight transfer in a doped Mott insulator (6-site ring)
# =====================================================================
print("\n(c) spectral-weight transfer on hole doping, 6-site Hubbard ring")
Ns = 6
ring = lattices.chain().cluster((Ns,), t=1.0, pbc=True)
Tm = ring["T"]


def sector_eigs(U, nu, nd):
    H, b = fock.hubbard_hamiltonian(Tm, U, nu, nd)
    e, v = np.linalg.eigh(H.toarray())
    return e, v, b


def low_high_weights(U, Ne, w, eta=0.1):
    """Site- and spin-summed removal / addition spectra per site, averaged
    over the degenerate ground-state manifold (fixed S^z sector)."""
    nu, nd = (Ne + 1) // 2, Ne // 2
    e0, v0, b0 = sector_eigs(U, nu, nd)
    gs = np.where(e0 < e0[0] + 1e-8)[0]
    Arem = np.zeros_like(w); Aadd = np.zeros_like(w)
    wrem = wadd_low = wadd_high = 0.0
    for spin in (0, 1):
        # addition sector
        nu_a, nd_a = (nu + 1, nd) if spin == 0 else (nu, nd + 1)
        nu_r, nd_r = (nu - 1, nd) if spin == 0 else (nu, nd - 1)
        ea, va, ba = sector_eigs(U, nu_a, nd_a) if nu_a <= Ns and nd_a <= Ns else (None,) * 3
        er, vr, br = sector_eigs(U, nu_r, nd_r) if nu_r >= 0 and nd_r >= 0 else (None,) * 3
        for g in gs:
            for i in range(Ns):
                mode = i + spin * Ns
                if ea is not None:
                    phi = fock.apply_c(v0[:, g], b0, ba, mode, dagger=True)
                    amp2 = (va.T @ phi) ** 2
                    om = ea - e0[0]
                    low = om < 0.5 * U
                    wadd_low += amp2[low].sum(); wadd_high += amp2[~low].sum()
                    for o, a2 in zip(om, amp2):
                        if a2 > 1e-10:
                            Aadd += a2 * greens.lorentzian(w, o, eta)
                if er is not None:
                    phi = fock.apply_c(v0[:, g], b0, br, mode, dagger=False)
                    amp2 = (vr.T @ phi) ** 2
                    om = -(er - e0[0])
                    wrem += amp2.sum()
                    for o, a2 in zip(om, amp2):
                        if a2 > 1e-10:
                            Arem += a2 * greens.lorentzian(w, o, eta)
    norm = len(gs) * Ns
    return (Arem / norm, Aadd / norm, wrem / norm, wadd_low / norm,
            wadd_high / norm, len(gs))


wv = np.linspace(-6, 46, 2601)
fig, axes = plt.subplots(2, 1, figsize=(9, 6.5))
results = {}
for U, ax in ((40.0, axes[0]), (8.0, axes[1])):
    for Ne in (6, 5, 4):
        x = 1 - Ne / Ns
        Arem, Aadd, wr, wl, wh, ng = low_high_weights(U, Ne, wv)
        results[(U, Ne)] = (wr, wl, wh)
        print(f"  U={U:4.0f}t  x={x:.3f}: removal {wr:.4f} (=1-x {1 - x:.4f}), "
              f"low-energy addition {wl:.4f} (2x = {2 * x:.4f}, x = {x:.4f}), "
              f"UHB {wh:.4f}, GS degeneracy {ng}")
        check(abs(wr + wl + wh - 2.0) < 1e-8, f"U={U:g}, x={x:.2f}: total weight per site = 2")
        check(abs(wr - (1 - x)) < 1e-8, f"U={U:g}, x={x:.2f}: removal weight = n = 1 - x")
        ax.plot(wv, Arem + Aadd, label=f"x = {x:.2f}")
for Ne in (5, 4):
    x = 1 - Ne / Ns
    wl40 = results[(40.0, Ne)][1]
    wl8 = results[(8.0, Ne)][1]
    check(abs(wl40 - 2 * x) < 0.06, f"U=40t, x={x:.2f}: low-energy addition weight ~ 2x")
    check(wl8 > wl40, f"x={x:.2f}: smaller U transfers MORE weight to low energy (dynamical)")

axes[0].set_title("6-site Hubbard ring, U = 40t: LHB + low-energy states + UHB")
axes[1].set_title("U = 8t")
axes[1].set_xlabel(r"$\omega$ ($t$): removal $E_0(N)-E_n(N-1)$, addition $E_n(N+1)-E_0(N)$")
axes[1].set_xlim(-6, 14)
axes[0].set_xlim(-6, 46)
for ax in axes:
    ax.set_ylabel(r"$A(\omega)$ per site")
    ax.legend(fontsize=9)
savefig(fig, 25, "spectral_weight_transfer")

# summary figure: low-energy addition weight vs x
fig, ax = plt.subplots(figsize=(5, 3.8))
xs = np.array([0, 1 / 6, 2 / 6])
for U, mk in ((40.0, "o"), (8.0, "s")):
    ax.plot(xs, [results[(U, Ne)][1] for Ne in (6, 5, 4)], mk + "-", label=f"ED, U={U:g}t")
ax.plot(xs, 2 * xs, "k--", label="2x (U = infinity)")
ax.plot(xs, xs, "k:", label="x (rigid band)")
ax.set_xlabel("hole doping x")
ax.set_ylabel("low-energy addition weight per site")
ax.legend(fontsize=9)
savefig(fig, 25, "low_energy_weight_vs_x")

print(f"\nLab 25 finished in {time.time() - T0:.1f} s")
