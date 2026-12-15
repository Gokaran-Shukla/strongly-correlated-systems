"""Lab 19 - Density waves: Peierls chain, 2x2 bond order on kagome, cubic Landau theory.

Sections
--------
A. Peierls chain (SSH model, spin-1/2 electrons, half filling).
   * exact electronic energy of the dimerised chain via the complete elliptic
     integral E(m), checked against a brute-force k sum;
   * the delta^2 ln(1/delta) energy gain and the self-consistent dimerisation,
     compared with the weak-coupling formula  Delta = (8t/e) exp(-1/(2 lambda));
   * the 1D Lindhard function chi0(q, T): log divergence at q = 2kF and the
     Kohn anomaly (soft phonon) it produces.
B. Mean-field 3Q (2x2) bond order on the kagome lattice.
   * the C6-symmetric, purely M-point bond pattern  (hexagon, star, triangle)
     = (+1, -1, +1) * Delta  on the 2x2 supercell (12 sites, 24 bonds);
   * Delta > 0 strengthens the hexagon + isolated-triangle bonds (tri-hexagonal,
     TrH); Delta < 0 strengthens the 12 star bonds (star of David, SoD);
   * electronic energy E(Delta) at the two van Hove fillings, its even (Delta^2)
     and odd (Delta^3, the cubic Landau term) parts, the gap at E_F, and the
     variational mean-field solution F = E_el + Delta^2/g with its first-order jump.
C. Landau free energy with a cubic term,  f = a phi^2 + b phi^3 + c phi^4:
   first-order transition at a_c = b^2/(4c) with jump phi_c = -b/(2c), checked
   numerically, and 1Q versus 3Q competition for the hexagonal M-point order.

Conventions: hbar = k_B = 1, hopping t = 1, H = -sum t_ij c^dag_i c_j.
Run from the repository root:  python3 code/labs/ch19_density_waves.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy.special import ellipe  # noqa: E402
from scipy.optimize import minimize_scalar, brentq  # noqa: E402

from scslib import lattices  # noqa: E402
from scslib.plotting import savefig, plt  # noqa: E402

T0 = time.time()
CH = 19


def check(cond, msg):
    assert cond, "CHECK FAILED: " + msg
    print("  check passed:", msg)


# =============================================================================
# A. Peierls chain
# =============================================================================
print("=" * 72)
print("A. Peierls instability of the half-filled chain (SSH model)")
print("=" * 72)
t = 1.0


def e_el_exact(delta):
    """Electronic energy per site, BOTH spins, half filling, hoppings t(1 +- delta).

    E/N = 2 * ( -(2t/pi) E(m) ),  m = 1 - delta^2   (scipy's ellipe uses m = k^2).
    """
    return -2.0 * (2 * t / np.pi) * ellipe(1.0 - delta**2)


def e_el_ksum(delta, nk=20000):
    """Brute-force check: bands +-|t1 + t2 e^{ik}| in the 2-site cell, lower band full."""
    k = -np.pi + 2 * np.pi * (np.arange(nk) + 0.5) / nk
    t1, t2 = t * (1 + delta), t * (1 - delta)
    eps = np.abs(t1 + t2 * np.exp(1j * k))
    return 2.0 * (-eps.mean()) / 2.0      # 2 spins, energy per cell / 2 sites


for d in (0.0, 0.05, 0.2):
    check(abs(e_el_exact(d) - e_el_ksum(d)) < 1e-6,
          f"elliptic-integral energy equals k-sum at delta={d}")
check(abs(e_el_exact(0.0) + 4 / np.pi) < 1e-12, "E(0)/N = -4t/pi (two spins)")

# Small-delta expansion: Delta E = -(2t/pi) delta^2 (ln(4/delta) - 1/2)  (two spins)
deltas = np.logspace(-4, -0.5, 40)
dE = e_el_exact(deltas) - e_el_exact(0.0)
dE_asym = -(2 * t / np.pi) * deltas**2 * (np.log(4 / deltas) - 0.5)
rel = np.abs(dE / dE_asym - 1)
print(f"  relative error of delta^2 ln(4/delta) law at delta=1e-3: {rel[np.argmin(abs(deltas-1e-3))]:.2e}")
check(rel[deltas < 1e-2].max() < 1e-3, "delta^2 (ln(4/delta) - 1/2) law for delta < 0.01")


def e_tot(delta, lam):
    """Total energy per site: electrons + lattice, elastic = t delta^2 / (pi lambda)."""
    return e_el_exact(delta) + t * delta**2 / (np.pi * lam)


lams = np.linspace(0.12, 0.6, 25)
d_num, d_wc = [], []
for lam in lams:
    res = minimize_scalar(lambda d: e_tot(d, lam), bounds=(1e-12, 0.99),
                          method="bounded", options={"xatol": 1e-12})
    d_num.append(res.x)
    d_wc.append((4 / np.e) * np.exp(-1 / (2 * lam)))
d_num, d_wc = np.array(d_num), np.array(d_wc)
gap_num = 4 * t * d_num                       # full gap 2|t1 - t2| = 4 t delta
for lam in (0.15, 0.2, 0.3):
    i = np.argmin(abs(lams - lam))
    print(f"  lambda = {lams[i]:.3f}: delta* = {d_num[i]:.5f}  (weak coupling {d_wc[i]:.5f}),"
          f"  gap 2Delta = {gap_num[i]:.5f} t")
check(abs(d_num[0] / d_wc[0] - 1) < 0.01,
      "self-consistent dimerisation matches (4/e) exp(-1/(2 lambda)) at small lambda")
check(np.all(np.diff(d_num) > 0), "dimerisation grows monotonically with lambda")

# Lindhard function of the half-filled chain at q = 2 kF = pi and the Kohn anomaly
nk = 40000
k = -np.pi + 2 * np.pi * (np.arange(nk) + 0.5) / nk
eps = -2 * t * np.cos(k)                      # mu = 0 at half filling


def chi0_1d(q, T):
    """Static Lindhard function per site per spin, chi0 = (1/N) sum (f_k - f_k+q)/(e_k+q - e_k)."""
    e1, e2 = eps, -2 * t * np.cos(k + q)
    f1, f2 = 0.5 * (1 - np.tanh(e1 / (2 * T))), 0.5 * (1 - np.tanh(e2 / (2 * T)))
    de = e2 - e1
    small = np.abs(de) < 1e-10
    out = np.where(small, f1 * (1 - f1) / T, (f1 - f2) / np.where(small, 1, de))
    return out.mean()


Ts = np.array([0.4, 0.2, 0.1, 0.05, 0.025, 0.0125])
chi_pi = np.array([chi0_1d(np.pi, T) for T in Ts])
slope = np.polyfit(np.log(Ts[-3:]), chi_pi[-3:], 1)[0]
N0 = 1 / (2 * np.pi * t)
print(f"  chi0(2kF, T): " + ", ".join(f"T={T:g}: {c:.4f}" for T, c in zip(Ts, chi_pi)))
print(f"  d chi0(2kF)/d ln T = {slope:.4f};  -N(0) = {-N0:.4f}")
check(abs(slope / (-N0) - 1) < 0.02, "chi0(2kF,T) = N(0) ln(const/T): slope -N(0)")

qs = np.linspace(0.02, 2 * np.pi - 0.02, 300)
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
ax = axs[0]
ax.plot(deltas, -dE, "o", ms=3, label="exact (elliptic)")
ax.plot(deltas, -dE_asym, "-", label=r"$(2t/\pi)\delta^2[\ln(4/\delta)-1/2]$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"dimerisation $\delta$"); ax.set_ylabel(r"$-\Delta E_{\rm el}/N$ (units of t)")
ax.set_title("Peierls energy gain"); ax.legend(fontsize=8)
ax = axs[1]
ax.semilogy(1 / lams, gap_num, "o", ms=4, label="numerical minimum")
ax.semilogy(1 / lams, 4 * t * d_wc, "-", label=r"$(16t/e)\,e^{-1/(2\lambda)}$")
ax.set_xlabel(r"$1/\lambda$"); ax.set_ylabel(r"gap $2\Delta = 4t\delta$")
ax.set_title("Self-consistent Peierls gap"); ax.legend(fontsize=8)
ax = axs[2]
g_ph = 1 / chi0_1d(np.pi, 0.05)               # coupling chosen so T_P = 0.05 t
for T in (0.4, 0.15, 0.08, 0.05):
    chi = np.array([chi0_1d(q, T) for q in qs])
    w2 = np.sin(qs / 2) ** 2 * (1 - g_ph * chi)
    ax.plot(qs / np.pi, np.sqrt(np.clip(w2, 0, None)), label=f"T = {T} t")
ax.plot(qs / np.pi, np.abs(np.sin(qs / 2)), "k--", lw=0.8, label="bare")
ax.set_xlabel(r"$q/\pi$  ($2k_F = \pi$)"); ax.set_ylabel(r"$\omega_q/\omega_D$")
ax.set_title("Kohn anomaly (RPA phonon)"); ax.legend(fontsize=8)
savefig(fig, CH, "peierls_chain")

# =============================================================================
# B. 2x2 bond order on the kagome lattice
# =============================================================================
print("=" * 72)
print("B. Mean-field 3Q (2x2) bond order on the kagome lattice")
print("=" * 72)
lat = lattices.kagome()
A = lat.A
nb = lat.nb
S = 2                                         # 2x2 supercell
cells = [(i, j) for i in range(S) for j in range(S)]
nsite = S * S * nb                            # 12
h0 = 0.5 * (A[0] + A[1])                      # centre of the hexagon H0 (C6 centre)
Asc = S * A                                   # supercell vectors


def site_index(c, a):
    return (c[0] * S + c[1]) * nb + a


# directed NN bonds of the supercell: (i, j, d, class)
bonds = []
for c in cells:
    for a, b, R, d in lat.shells(1)[0]:
        tgt = np.array(c) + np.array(R)
        i = site_index(c, a)
        j = site_index(tuple(tgt % S), b)
        mid = np.array(c) @ A + lat.basis[a] + 0.5 * d
        # distance from nearest image of H0 (images at h0 + supercell lattice)
        dist = min(np.linalg.norm(mid - h0 - (n1 * Asc[0] + n2 * Asc[1]))
                   for n1 in range(-2, 3) for n2 in range(-2, 3))
        cls = 0 if dist < 0.5 else (1 if dist < 0.8 else 2)   # hexagon, star, triangle
        bonds.append((i, j, d, cls, a, b, c))
cls_arr = np.array([bd[3] for bd in bonds])
counts = [int(np.sum(cls_arr == s)) // 2 for s in range(3)]
print(f"  undirected bonds per 2x2 cell: hexagon H0 = {counts[0]}, star = {counts[1]},"
      f" isolated triangles = {counts[2]}")
check(counts == [6, 12, 6], "bond classes (6, 12, 6) in the 2x2 supercell")
FORM = np.array([1.0, -1.0, 1.0])            # pure-M, C6-symmetric 3Q bond pattern

# Purity check: for each primitive bond type (a, b, d) the average over the 4
# translations must vanish -> no Gamma-point component, only M points.
types = {}
for (i, j, d, cls, a, b, c) in bonds:
    key = (a, b, tuple(np.round(d, 6)))
    types.setdefault(key, []).append(FORM[cls])
check(all(abs(np.mean(v)) < 1e-12 for v in types.values()),
      "pattern (+1,-1,+1) has zero Gamma component for every bond type (pure 3Q)")
# Each bond type takes the values (+1,-1,-1,+1)-type pattern e^{i M.R}: check +-1 with mean 0
check(all(sorted(v) == [-1, -1, 1, 1] for v in types.values()),
      "each bond type is modulated as e^{i M.R} = +-1 (period-2 in both directions)")

# vectorised supercell Bloch Hamiltonian
I_idx = np.array([bd[0] for bd in bonds])
J_idx = np.array([bd[1] for bd in bonds])
D_vec = np.array([bd[2] for bd in bonds])
Bsc = 2 * np.pi * np.linalg.inv(Asc).T
NKS = 48
fr = (np.arange(NKS) + 0.5) / NKS
KS = np.array([[f1, f2] for f1 in fr for f2 in fr]) @ Bsc
PH = np.exp(1j * KS @ D_vec.T)               # (nk, nbonds)


def eig_sc(Delta, ks_ph=PH):
    """Eigenvalues (nk, 12) of the supercell Hamiltonian with bond order Delta."""
    tb = t + Delta * FORM[cls_arr]
    H = np.zeros((ks_ph.shape[0], nsite, nsite), complex)
    np.add.at(H, (slice(None), I_idx, J_idx), -tb[None, :] * ks_ph)
    return np.linalg.eigvalsh(H)


E0 = np.sort(eig_sc(0.0).ravel())
# compare with primitive-cell bands folded: same set of energies (zero order)
prim = lat.bands(np.array([[f1, f2] for f1 in (np.arange(2 * NKS) + 0.5) / (2 * NKS)
                           for f2 in (np.arange(2 * NKS) + 0.5) / (2 * NKS)]) @ lat.B)
check(abs(E0.mean() - prim.mean()) < 1e-10 and abs(E0.max() - 2.0) < 1e-9,
      "Delta = 0 supercell spectrum = folded kagome bands (flat band at +2t)")

NK_TOT = KS.shape[0]
FILL = {"m-type vHs (E=-2t, n=3/12)": 3 / 12, "p-type vHs (E=0, n=5/12)": 5 / 12}


def energy_and_gap(Delta, n):
    """Energy per site per spin at filling n (per site per spin), T = 0, and gap at E_F."""
    ev = np.sort(eig_sc(Delta).ravel())
    Ne = int(round(n * nsite * NK_TOT))
    return ev[:Ne].sum() / (nsite * NK_TOT), ev[Ne] - ev[Ne - 1], 0.5 * (ev[Ne] + ev[Ne - 1])


for name, n in FILL.items():
    _, _, mu0 = energy_and_gap(0.0, n)
    print(f"  {name}: E_F(Delta=0) = {mu0:+.4f} t")
check(abs(energy_and_gap(0.0, 5 / 12)[2] - 0.0) < 0.02 and
      abs(energy_and_gap(0.0, 3 / 12)[2] + 2.0) < 0.02,
      "fillings 5/12 and 3/12 put E_F at the M-point van Hove energies 0 and -2t")

Dgrid = np.linspace(-0.15, 0.15, 31)
results = {}
for name, n in FILL.items():
    E = np.array([energy_and_gap(D, n)[0] for D in Dgrid])
    E -= energy_and_gap(0.0, n)[0]
    Eeven = 0.5 * (E + E[::-1])
    Eodd = 0.5 * (E - E[::-1])
    msk = (np.abs(Dgrid) > 0) & (np.abs(Dgrid) <= 0.08)
    c3 = np.polyfit(Dgrid[msk], Eodd[msk], 5)[-4]     # coefficient of Delta^3
    gS = energy_and_gap(-0.1, n)[1]
    gT = energy_and_gap(+0.1, n)[1]
    results[name] = (E, Eeven, Eodd, c3, gS, gT)
    eS = energy_and_gap(-0.1, n)[0] - energy_and_gap(0.0, n)[0]
    eT = energy_and_gap(+0.1, n)[0] - energy_and_gap(0.0, n)[0]
    print(f"  {name}:")
    print(f"     E(SoD, Delta=-0.1) - E(0) = {eS:+.6f} t/site/spin;  gap at E_F = {gS:.4f} t")
    print(f"     E(TrH, Delta=+0.1) - E(0) = {eT:+.6f} t/site/spin;  gap at E_F = {gT:.4f} t")
    print(f"     cubic coefficient of E_el(Delta): c3 = {c3:+.4f} t/site/spin"
          f"  -> {'TrH (Delta>0)' if c3 < 0 else 'SoD (Delta<0)'} favoured by the cubic term")
    check(np.max(np.abs(Eodd[np.abs(Dgrid) < 0.03])) < np.max(np.abs(Eeven[np.abs(Dgrid) < 0.03])) + 1e-12,
          "odd part small compared with even part near Delta = 0 (Landau expansion sensible)")

# Variational mean field at the p-type vHs, finite temperature, grand canonical at mu = 0:
#   F(Delta, T) = 2 Omega_el(Delta, T) + Delta^2 / g      (2 spins; per site)
# Omega_el = -T/N sum ln(1 + exp(-(E - mu)/T)).  Finite T cuts off the van Hove
# log, so the transition is a genuine thermal one; the cubic term makes it first order.
name_p = "p-type vHs (E=0, n=5/12)"
g_mf, mu_mf = 0.35, 0.0
Dfine = np.linspace(-0.10, 0.10, 81)          # spacing 0.0025
EVS = [eig_sc(D).ravel() for D in Dfine]


def omega(ev, T, mu):
    return -T * np.logaddexp(0.0, -(ev - mu) / T).sum() / (nsite * NK_TOT)


Ts_mf = np.arange(0.080, 0.0099, -0.001)
Dstar, Fmin = [], []
for T in Ts_mf:
    F = np.array([2 * omega(ev, T, mu_mf) for ev in EVS]) + Dfine**2 / g_mf
    F -= F[40]                                 # F(Delta = 0)
    Dstar.append(Dfine[np.argmin(F)]); Fmin.append(F.min())
Dstar = np.array(Dstar)
i_on = np.argmax(np.abs(Dstar) > 0)
print(f"  finite-T mean field (g = {g_mf}, mu = 0): T_c = {Ts_mf[i_on]:.3f} t,"
      f" Delta*(T_c^-) = {Dstar[i_on]:+.4f} t, Delta*(T=0.01) = {Dstar[-1]:+.4f} t")
check(abs(Dstar[i_on]) >= 4 * (Dfine[1] - Dfine[0]) - 1e-12,
      "bond order switches on discontinuously (jump >= 4 grid steps: first order)")
check(np.sign(Dstar[i_on]) == -np.sign(results[name_p][3]),
      "sign of the ordered Delta* is the one selected by the cubic coefficient")

fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axs[0]
# draw the 2x2 pattern
for (i, j, d, cls, a, b, c) in bonds:
    r1 = np.array(c) @ A + lat.basis[a]
    r2 = r1 + d
    if cls == 1:
        col, lw = "tab:red", 3.0
    elif cls == 0:
        col, lw = "tab:blue", 3.0
    else:
        col, lw = "tab:green", 3.0
    ax.plot([r1[0], r2[0]], [r1[1], r2[1]], color=col, lw=lw, alpha=0.8)
ax.plot(*h0, "k*", ms=12)
ax.set_aspect("equal"); ax.set_title("2x2 bond classes: hexagon(blue) star(red)\n"
                                     "triangle(green); $\\Delta_b = (+1,-1,+1)\\Delta$", fontsize=9)
ax.set_xticks([]); ax.set_yticks([])
ax = axs[1]
for name, (E, Ee, Eo, c3, gS, gT) in results.items():
    ax.plot(Dgrid, E * 1e3, "o-", ms=3, label=name)
ax.axvline(0, color="k", lw=0.5)
ax.set_xlabel(r"$\Delta$  ($<0$: SoD,  $>0$: TrH)")
ax.set_ylabel(r"$E_{\rm el}(\Delta)-E_{\rm el}(0)$  ($10^{-3}$ t/site/spin)")
ax.set_title("Electronic energy of the 3Q bond order"); ax.legend(fontsize=7)
ax = axs[2]
ax.plot(Ts_mf, Dstar, "o", ms=3)
ax.set_xlabel("temperature T (t)"); ax.set_ylabel(r"$\Delta^*(T)$")
ax.set_title(f"p-type vHs, g = {g_mf}: first-order onset")
savefig(fig, CH, "kagome_2x2_bond_order")

# DOS for SoD vs TrH at the p-type vHs filling
fig, ax = plt.subplots(figsize=(6, 4))
bins = np.linspace(-4.2, 2.2, 400)
for D, lab in ((0.0, "no order"), (-0.1, "SoD (Delta=-0.1)"), (0.1, "TrH (Delta=+0.1)")):
    ev = eig_sc(D).ravel()
    h, e = np.histogram(ev, bins=bins, density=True)
    ax.plot(0.5 * (e[1:] + e[:-1]), h, label=lab, lw=1)
ax.axvline(0.0, color="k", ls=":", lw=0.8)
ax.axvline(-2.0, color="k", ls=":", lw=0.8)
ax.set_xlim(-4.2, 2.2); ax.set_ylim(0, 1.5)
ax.set_xlabel("E (t)"); ax.set_ylabel("DOS per site per spin")
ax.set_title("Kagome DOS with 2x2 bond order"); ax.legend(fontsize=8)
savefig(fig, CH, "kagome_2x2_dos")

# =============================================================================
# C. Landau theory with a cubic term
# =============================================================================
print("=" * 72)
print("C. Landau free energy with a cubic term")
print("=" * 72)
b, c = -1.0, 1.0


def fmin(a):
    res = minimize_scalar(lambda p: a * p**2 + b * p**3 + c * p**4, bounds=(-3, 3),
                          method="bounded", options={"xatol": 1e-10})
    # also compare with phi = 0
    return (res.x, res.fun) if res.fun < 0 else (0.0, 0.0)


a_scan = np.linspace(-0.2, 0.4, 601)
phis = np.array([fmin(a)[0] for a in a_scan])
a_c = b**2 / (4 * c)
i_c = np.where(phis > 1e-6)[0].max()
print(f"  numerical a_c = {a_scan[i_c]:.4f} (exact b^2/4c = {a_c:.4f}), "
      f"jump phi_c = {phis[i_c]:.4f} (exact -b/2c = {-b/(2*c):.4f})")
check(abs(a_scan[i_c] - a_c) < 2e-3 and abs(phis[i_c] + b / (2 * c)) < 0.02,
      "first-order transition at a_c = b^2/(4c) with jump -b/(2c)")
a_sp = 9 * b**2 / (32 * c)
print(f"  superheating spinodal (metastable ordered minimum disappears) at a = 9b^2/32c = {a_sp:.4f}")

# 1Q versus 3Q: F = alpha sum phi_i^2 + beta phi1 phi2 phi3 + u (sum phi_i^2)^2 + v sum phi_i^4
alpha_g, beta, u = -0.2, -0.3, 1.0


def F3(p, alpha, v):
    p1, p2, p3 = p
    s2 = p1**2 + p2**2 + p3**2
    return alpha * s2 + beta * p1 * p2 * p3 + u * s2**2 + v * (p1**4 + p2**4 + p3**4)


from scipy.optimize import minimize  # noqa: E402
rng = np.random.default_rng(1)
vs = np.linspace(-0.6, 0.6, 25)
ratio = []
for v in vs:
    best = None
    for _ in range(30):
        x0 = rng.normal(size=3) * 0.4
        r = minimize(F3, x0, args=(alpha_g, v), method="BFGS")
        if best is None or r.fun < best.fun:
            best = r
    p = np.sort(np.abs(best.x))[::-1]
    ratio.append(p[2] / p[0] if p[0] > 1e-6 else np.nan)
ratio = np.array(ratio)
print("  v      phi_min/phi_max   (1 = 3Q, 0 = 1Q)")
for v, rr in zip(vs[::4], ratio[::4]):
    print(f"  {v:+.2f}   {rr:.3f}")
check(ratio[-1] > 0.99 and ratio[0] < 0.05,
      "v > 0 (with cubic term) favours 3Q; strongly negative v favours 1Q")

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
ax = axs[0]
pp = np.linspace(-0.3, 0.9, 300)
for a in (0.35, 0.28125, 0.25, 0.2, 0.0):
    ax.plot(pp, a * pp**2 + b * pp**3 + c * pp**4, label=f"a = {a:g}")
ax.set_ylim(-0.08, 0.06); ax.set_xlabel(r"$\phi$"); ax.set_ylabel(r"$f(\phi)$")
ax.set_title(r"$f = a\phi^2 + b\phi^3 + c\phi^4$, $b=-1$, $c=1$"); ax.legend(fontsize=8)
ax = axs[1]
ax.plot(a_scan, phis)
ax.axvline(a_c, color="r", ls="--", lw=0.8, label=r"$a_c=b^2/4c$")
ax.set_xlabel("a"); ax.set_ylabel(r"$\phi_{\min}$"); ax.legend()
ax.set_title("Order parameter jumps at the first-order transition")
savefig(fig, CH, "landau_cubic")

print(f"\nLab 19 finished in {time.time() - T0:.1f} s")
