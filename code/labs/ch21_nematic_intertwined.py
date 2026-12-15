"""Lab 21 - Nematicity and intertwined orders.

Sections
--------
A. Mean-field Pomeranchuk (d-wave Fermi-surface) instability on the square lattice.
   Model:  H = sum_k,s eps_k n_ks - (g / 2N) (sum_k,s d_k n_ks)^2,  d_k = cos kx - cos ky.
   Mean field: eps_k -> eps_k - g Phi d_k,  Phi = (1/N) sum_k,s d_k <n_ks>.
   The linearised condition is  g chi_d = 1,  chi_d = (2/N) sum_k d_k^2 (-f'(eps_k)),
   enhanced near the van Hove filling.  At fixed mu the quartic Landau coefficient
   can be negative (first-order transition): we compute it and compare with the
   numerical minimisation, and plot the C4 -> C2 Fermi-surface distortion.
B. Ginzburg-Landau theory of a 3Q (M-point) CDW coupled to an E2 (two-component,
   3-state Potts) nematic order N = (N1, N2) on a hexagonal lattice:
     F = alpha sum phi_i^2 + beta phi1 phi2 phi3 + u (sum phi_i^2)^2 + v sum phi_i^4
       + a_N |N|^2 + c_N (N1^3 - 3 N1 N2^2) + b_N |N|^4
       - lam [ N1 (2 phi1^2 - phi2^2 - phi3^2)/sqrt6 + N2 (phi2^2 - phi3^2)/sqrt2 ].
   The isotropic 3Q state cannot induce N (the E2 bilinear vanishes for equal phi);
   above a critical coupling lam the system jumps (first order) to an anisotropic 3Q
   state (one strong, two weak components, N != 0) and then, continuously, to a 1Q
   stripe CDW, with N along one of the three Potts directions.  Integrating out N explains why:
   it renormalises the quartic anisotropy v -> v - lam^2/(4 aN).
C. Vestigial order: Monte Carlo of the Ashkin-Teller model, two Ising fields sigma, tau
   (think: two components of a primary order) with a four-spin coupling K.  For K > J
   the composite p = sigma tau (the "vestigial" order) orders at a higher temperature
   than sigma and tau themselves.  Moves: single flips of sigma or tau, and joint
   flips (sigma_i, tau_i) -> (-sigma_i, -tau_i).

Run from the repository root:  python3 code/labs/ch21_nematic_intertwined.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy.optimize import minimize, minimize_scalar  # noqa: E402

from scslib import lattices  # noqa: E402
from scslib.plotting import savefig, plt  # noqa: E402

T0 = time.time()
CH = 21


def check(cond, msg):
    assert cond, "CHECK FAILED: " + msg
    print("  check passed:", msg)


# =============================================================================
# A. Pomeranchuk instability
# =============================================================================
print("=" * 72)
print("A. Mean-field d-wave Pomeranchuk instability on the square lattice")
print("=" * 72)
sq = lattices.square()
t, tp, T = 1.0, -0.3, 0.05
kg = sq.kgrid(160, shift=True)
kx, ky = kg[:, 0], kg[:, 1]
eps0 = -2 * t * (np.cos(kx) + np.cos(ky)) - 4 * tp * np.cos(kx) * np.cos(ky)
dk = np.cos(kx) - np.cos(ky)
mu_vhs = 4 * tp                                 # saddle points (pi,0), (0,pi)


def omega(Phi, g, mu):
    """Grand potential per site (two spins) of the mean-field Hamiltonian."""
    e = eps0 - g * Phi * dk - mu
    return -2 * T * np.mean(np.logaddexp(0.0, -e / T)) + 0.5 * g * Phi**2


def chi_d(mu):
    e = eps0 - mu
    f = 0.5 * (1 - np.tanh(e / (2 * T)))
    return 2 * np.mean(dk**2 * f * (1 - f) / T)


def solve_phi(g, mu):
    res = minimize_scalar(lambda P: omega(P, g, mu), bounds=(0.0, 2.0), method="bounded",
                          options={"xatol": 1e-9})
    return res.x if omega(res.x, g, mu) < omega(0.0, g, mu) - 1e-12 else 0.0


mus = {"at vHs (mu = 4t')": mu_vhs, "away (mu = 4t' - 0.6t)": mu_vhs - 0.6}
gscan = np.linspace(0.2, 4.0, 77)
curves = {}
for name, mu in mus.items():
    gc = 1 / chi_d(mu)
    phis = np.array([solve_phi(g, mu) for g in gscan])
    curves[name] = (gc, phis)
    on = gscan[np.argmax(phis > 1e-4)]
    print(f"  {name}: chi_d = {chi_d(mu):.4f}/t, linearised g_c = 1/chi_d = {gc:.4f} t;"
          f" numerical onset g = {on:.3f} t")
    # stationarity check of the mean-field solution:  Phi = (2/N) sum d_k f(e_k - g Phi d_k)
    gtest = 1.3 * gc
    P = solve_phi(gtest, mu)
    e = eps0 - gtest * P * dk - mu
    rhs = 2 * np.mean(dk * 0.5 * (1 - np.tanh(e / (2 * T))))
    check(abs(P - rhs) < 1e-5, f"{name}: self-consistency Phi = 2<d f> at g = 1.3 g_c (Phi = {P:.4f})")
    # quartic Landau coefficient of the electronic grand potential at g = g_c:
    #   Omega(Phi) = ... + (2/24) g^4 <d^4 f3(eps)> Phi^4 ,  f3 = third derivative of f;
    #   negative -> first-order transition
    h = 1e-3
    fF = lambda x: 0.5 * (1 - np.tanh(x / (2 * T)))
    e = eps0 - mu
    f3 = (fF(e + 2 * h) - 2 * fF(e + h) + 2 * fF(e - h) - fF(e - 2 * h)) / (2 * h**3)
    c4 = (2 / 24) * gc**4 * np.mean(dk**4 * f3)
    curves[name] = (gc, phis, c4)
    print(f"     quartic Landau coefficient at g_c: c4 = {c4:+.4f} t"
          f" -> {'continuous' if c4 > 0 else 'first-order'} transition expected")

gc_v, phis_v, c4_v = curves["at vHs (mu = 4t')"]
gc_a, phis_a, c4_a = curves["away (mu = 4t' - 0.6t)"]
check(gc_v < gc_a, "van Hove singularity lowers the Pomeranchuk threshold g_c")
i_v, i_a = np.argmax(phis_v > 1e-4), np.argmax(phis_a > 1e-4)
print(f"  at vHs: onset g = {gscan[i_v]:.3f} (g_c = {gc_v:.3f}), Phi just above onset = {phis_v[i_v]:.3f}")
print(f"  away  : onset g = {gscan[i_a]:.3f} (g_c = {gc_a:.3f}), Phi just above onset = {phis_a[i_a]:.3f}")
check(c4_v > 0 and gscan[i_v] >= gc_v - 1e-9 and gscan[i_v] - gc_v < 0.051,
      "at the vHs: c4 > 0, continuous onset at g chi_d = 1 (within the g grid)")
check(c4_a < 0 and gscan[i_a] < gc_a and phis_a[i_a] > 0.1,
      "away from the vHs at fixed mu: c4 < 0, first-order jump before g chi_d = 1")

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
ax = axs[0]
for name, (gc, phis, _) in curves.items():
    l, = ax.plot(gscan, phis, "o-", ms=3, label=name)
    ax.axvline(gc, color=l.get_color(), ls="--", lw=0.8)
ax.set_xlabel("g (t)"); ax.set_ylabel(r"$\Phi = \langle d_k n_k\rangle$")
ax.set_title("d-wave Pomeranchuk order (dashed: $g\\chi_d=1$)"); ax.legend(fontsize=8)
ax = axs[1]
n = 300
x = np.linspace(-np.pi, np.pi, n)
X, Y = np.meshgrid(x, x)
E0 = -2 * t * (np.cos(X) + np.cos(Y)) - 4 * tp * np.cos(X) * np.cos(Y) - mu_vhs
gplot = 1.3 * gc_v
Pp = solve_phi(gplot, mu_vhs)
E1 = E0 - gplot * Pp * (np.cos(X) - np.cos(Y))
ax.contour(X / np.pi, Y / np.pi, E0, levels=[0], colors="k", linestyles="--")
ax.contour(X / np.pi, Y / np.pi, E1, levels=[0], colors="tab:red")
ax.set_aspect("equal"); ax.set_xlabel(r"$k_x/\pi$"); ax.set_ylabel(r"$k_y/\pi$")
ax.set_title(f"FS at the vHs: C4 (dashed) -> C2 (red), g = 1.3 g_c, $\\Phi$ = {Pp:.3f}", fontsize=10)
savefig(fig, CH, "pomeranchuk")

# =============================================================================
# B. GL theory: 3Q CDW coupled to a 3-state Potts nematic
# =============================================================================
print("=" * 72)
print("B. Ginzburg-Landau: 3Q CDW + E2 nematic (3-state Potts) coupling")
print("=" * 72)
s6, s2 = np.sqrt(6.0), np.sqrt(2.0)
PAR = dict(alpha=-0.5, beta=-0.3, u=1.0, v=0.3, aN=0.4, cN=0.1, bN=1.0)


def bilinear_E2(p):
    p1, p2, p3 = p
    return np.array([(2 * p1**2 - p2**2 - p3**2) / s6, (p2**2 - p3**2) / s2])


def F_GL(x, lam, P=PAR):
    p = x[:3]
    N1, N2 = x[3:]
    s = np.sum(p**2)
    F = P["alpha"] * s + P["beta"] * p[0] * p[1] * p[2] + P["u"] * s**2 + P["v"] * np.sum(p**4)
    NN = N1**2 + N2**2
    F += P["aN"] * NN + P["cN"] * (N1**3 - 3 * N1 * N2**2) + P["bN"] * NN**2
    F -= lam * np.dot([N1, N2], bilinear_E2(p))
    return F


def minimise(lam, P=PAR, nstart=20, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(nstart):
        x0 = rng.normal(size=5) * 0.5
        r = minimize(F_GL, x0, args=(lam, P), method="BFGS", options={"gtol": 1e-10})
        if best is None or r.fun < best.fun - 1e-12:
            best = r
    return best


# symmetry check: for equal amplitudes the E2 bilinear vanishes identically
check(np.allclose(bilinear_E2(np.array([0.3, 0.3, 0.3])), 0), "E2 bilinear vanishes for phi1=phi2=phi3")
lams = np.linspace(0.0, 3.0, 31)
rows = []
for lam in lams:
    r = minimise(lam)
    p = np.abs(r.x[:3])
    N = r.x[3:]
    angN = np.degrees(np.arctan2(N[1], N[0])) % 360 if np.hypot(*N) > 1e-4 else np.nan
    rows.append((lam, *np.sort(p)[::-1], np.hypot(*N), angN, r.fun))
rows = np.array(rows)
print("  lam    |phi|_max  |phi|_mid  |phi|_min   |N|     angle(N)   F")
for rr in rows[::3]:
    print(f"  {rr[0]:.2f}   {rr[1]:.4f}    {rr[2]:.4f}    {rr[3]:.4f}   {rr[4]:.4f}   {rr[5]:7.2f}   {rr[6]:+.5f}")
iso = rows[rows[:, 0] < 0.5]
check(np.all(iso[:, 4] < 1e-4) and np.all(iso[:, 1] - iso[:, 3] < 1e-4),
      "small lam: isotropic 3Q CDW (equal phi_i) with N = 0")
nem = rows[rows[:, 4] > 1e-3]
lam_c = nem[0, 0]
print(f"  coarse grid: nematic order first seen at lam = {lam_c:.2f} (refined below)")
# integrating out N at quadratic order: N = lam B / (2 aN) renormalises the quartic terms,
#   |B|^2 = sum phi^4 - (1/3) (sum phi^2)^2  ->  v_eff = v - lam^2/(4 aN), u_eff = u + lam^2/(12 aN)
lam0 = np.sqrt(4 * PAR["aN"] * PAR["v"])
print(f"  v_eff = v - lam^2/(4 aN) changes sign at lam = {lam0:.3f}; the cubic term beta keeps 3Q"
      f" stable somewhat beyond that")
pt = np.array([0.2, 0.5, -0.3])
B = bilinear_E2(pt)
check(abs(B @ B - (np.sum(pt**4) - np.sum(pt**2) ** 2 / 3)) < 1e-12,
      "identity |B|^2 = sum phi^4 - (1/3)(sum phi^2)^2 for the E2 bilinear")
check(lam_c > lam0, "3Q -> 1Q switch occurs only after v_eff < 0 (cubic term stabilises 3Q)")
# fine scan of the switching region: is there an intermediate anisotropic 3Q ("C2 3Q") state?
lam_f = np.arange(0.88, 1.0001, 0.005)
fine = []
for lam in lam_f:
    r = minimise(lam, nstart=24, seed=1)
    p = np.sort(np.abs(r.x[:3]))[::-1]
    N = r.x[3:]
    angN = np.degrees(np.arctan2(N[1], N[0])) % 360 if np.hypot(*N) > 1e-4 else np.nan
    fine.append((lam, *p, np.hypot(*N), angN, r.fun))
fine = np.array(fine)
print("  fine scan of the switching region:")
for rr in fine[::2]:
    print(f"  {rr[0]:.3f}   {rr[1]:.4f}    {rr[2]:.4f}    {rr[3]:.4f}   {rr[4]:.4f}   {rr[5]:7.2f}   {rr[6]:+.6f}")
# local stability of the isotropic 3Q state against an E2 (anisotropic) distortion:
#   E2 stiffness k_E = -beta phi + 4 v phi^2,  instability when lam^2 phi^2 / k_E = aN
phi3 = rows[0, 1]
kE = -PAR["beta"] * phi3 + 4 * PAR["v"] * phi3**2
lam_s = np.sqrt(PAR["aN"] * kE) / phi3
aniso = fine[(fine[:, 4] > 1e-3) & (fine[:, 3] > 1e-3)]
lam_1 = fine[fine[:, 4] > 1e-3][0, 0]
lam_2 = fine[(fine[:, 4] > 1e-3) & (fine[:, 3] < 1e-4)][0, 0]
print(f"  E2 stiffness of the isotropic 3Q state k_E = {kE:.4f}; local instability at lam_s = {lam_s:.3f}")
print(f"  anisotropic 3Q (all phi_i > 0, N != 0) for {aniso[0, 0]:.3f} <= lam <= {aniso[-1, 0]:.3f};"
      f" N appears at lam_1 = {lam_1:.3f}, 1Q from lam_2 = {lam_2:.3f}")
check(len(aniso) >= 2 and np.all(aniso[:, 2] - aniso[:, 3] < 1e-4) and np.all(aniso[:, 1] > aniso[:, 2] + 1e-3),
      "intermediate anisotropic 3Q state (one strong, two equal weak components) with N != 0")
check(lam_1 <= lam_s + 1e-9 and lam_1 > lam0,
      "nematic onset lam_1 precedes the local instability lam_s (first order) and follows v_eff = 0")
rows = np.array(sorted(np.vstack([rows, fine]).tolist(), key=lambda r: r[0]))
nem = rows[rows[:, 4] > 1e-3]
ang = nem[:, 5]
check(np.all(np.min(np.abs((ang[:, None] - np.arange(0, 360, 60)[None, :] + 180) % 360 - 180), axis=1) < 0.5),
      "nematic director points along a Potts direction (multiple of 60 degrees)")
check(np.all(nem[:, 1] - nem[:, 3] > 1e-3), "nematic phase has unequal CDW amplitudes (C6 -> C2)")

# Potts nematic alone: cubic term -> first-order in mean field
cN, bN = PAR["cN"], PAR["bN"]
aN_c = cN**2 / (4 * bN)
print(f"  pure Potts nematic F = aN N^2 - cN N^3 + bN N^4 along the best direction:"
      f" first order at aN = cN^2/(4 bN) = {aN_c:.4f}, jump |N| = cN/(2 bN) = {cN/(2*bN):.4f}")
# numerical check of the Potts jump
aNs = np.linspace(-0.01, 0.01, 401)
Nmins = []
for a in aNs:
    rr = minimize_scalar(lambda m: a * m**2 - cN * abs(m)**3 + bN * m**4, bounds=(0, 1), method="bounded",
                         options={"xatol": 1e-10})
    Nmins.append(rr.x if rr.fun < -1e-14 else 0.0)
Nmins = np.array(Nmins)
ic = np.where(Nmins > 1e-6)[0].max()
check(abs(aNs[ic] - aN_c) < 1e-4 and abs(Nmins[ic] - cN / (2 * bN)) < 3e-3,
      "3-state Potts nematic: mean-field first-order jump at aN = cN^2/(4bN)")

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
ax = axs[0]
ax.plot(rows[:, 0], rows[:, 1], label=r"$|\phi|_{\max}$")
ax.plot(rows[:, 0], rows[:, 2], "--", label=r"$|\phi|_{\rm mid}$")
ax.plot(rows[:, 0], rows[:, 3], ":", label=r"$|\phi|_{\min}$")
ax.plot(rows[:, 0], rows[:, 4], "k", lw=2, label=r"$|N|$")
ax.set_xlabel(r"CDW-nematic coupling $\lambda$"); ax.set_ylabel("amplitude")
ax.set_title("3Q CDW develops nematic order above $\\lambda_c$"); ax.legend(fontsize=8)
ax = axs[1]
ax.plot(aNs, Nmins)
ax.axvline(aN_c, color="r", ls="--", label=r"$c_N^2/4b_N$")
ax.set_xlabel(r"$a_N$"); ax.set_ylabel(r"$|N|$"); ax.legend()
ax.set_title("3-state Potts nematic: first order (mean field)")
savefig(fig, CH, "gl_cdw_nematic")

# =============================================================================
# C. Vestigial order: Ashkin-Teller Monte Carlo
# =============================================================================
print("=" * 72)
print("C. Vestigial order in the Ashkin-Teller model (Metropolis, checkerboard)")
print("=" * 72)
L = 24
rng = np.random.default_rng(7)
ii, jj = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
masks = [((ii + jj) % 2 == 0), ((ii + jj) % 2 == 1)]


def nbsum(a):
    return np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1)


def sweep(s, tau, beta, J, K):
    """One Metropolis sweep of sigma and tau (checkerboard, vectorised).
    H = - sum_<ij> [ J (s_i s_j + tau_i tau_j) + K s_i s_j tau_i tau_j ]."""
    for field in (0, 1):
        a, b = (s, tau) if field == 0 else (tau, s)
        for m in masks:
            h = J * nbsum(a) + K * b * nbsum(a * b)     # local field on a
            dE = 2 * a * h
            acc = (dE <= 0) | (rng.random(a.shape) < np.exp(-beta * np.clip(dE, 0, None)))
            flip = m & acc
            a[flip] *= -1
    # joint move: flip sigma_i and tau_i together (keeps p_i = sigma_i tau_i); without it
    # domains of sigma cannot coarsen once p is ordered and the simulation freezes.
    for m in masks:
        dE = 2 * J * (s * nbsum(s) + tau * nbsum(tau))
        acc = (dE <= 0) | (rng.random(s.shape) < np.exp(-beta * np.clip(dE, 0, None)))
        flip = m & acc
        s[flip] *= -1
        tau[flip] *= -1


def run_at(Ts, J, K, ntherm=300, nmeas=500):
    s = np.ones((L, L)); tau = np.ones((L, L))
    out = []
    for Tt in Ts:                                      # cool from high T, reuse configuration
        beta = 1 / Tt
        for _ in range(ntherm):
            sweep(s, tau, beta, J, K)
        ms, mp = [], []
        for n_ in range(nmeas):
            sweep(s, tau, beta, J, K)
            if n_ % 2 == 0:
                ms.append(0.5 * (abs(s.mean()) + abs(tau.mean())))
                mp.append(abs((s * tau).mean()))
        out.append((np.mean(ms), np.mean(mp)))
    return np.array(out)


Ts = np.linspace(3.0, 0.6, 13)
res_v = run_at(Ts, J=0.25, K=1.0)                      # vestigial window expected
res_d = run_at(Ts, J=1.0, K=0.0)                       # decoupled Ising copies
print("   T     |  J=0.25,K=1: m_sigma  m_(sigma tau) |  J=1,K=0: m_sigma  m_(sigma tau)")
for Tt, a, b in zip(Ts, res_v, res_d):
    print(f"  {Tt:.2f}  |        {a[0]:.3f}     {a[1]:.3f}        |       {b[0]:.3f}     {b[1]:.3f}")
win = (res_v[:, 1] > 0.7) & (res_v[:, 0] < 0.3)
print(f"  vestigial window (m_p > 0.7, m_sigma < 0.3) at T = {Ts[win]}")
check(win.sum() >= 2, "K > J: composite sigma*tau orders while sigma, tau stay disordered (vestigial phase)")
check(np.all(res_d[:, 1] <= res_d[:, 0] + 0.08),
      "K = 0: the composite never orders before the primary (no vestigial window)")
check(res_v[-1, 0] > 0.9 and res_v[-1, 1] > 0.9, "low T: both primary and composite order")

fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, res, ttl in ((axs[0], res_v, "J = 0.25, K = 1 (vestigial)"), (axs[1], res_d, "J = 1, K = 0 (decoupled)")):
    ax.plot(Ts, res[:, 0], "o-", label=r"primary $|\langle\sigma\rangle|$")
    ax.plot(Ts, res[:, 1], "s-", label=r"composite $|\langle\sigma\tau\rangle|$")
    ax.set_xlabel("T (units of K or J)"); ax.set_title(ttl); ax.legend(fontsize=8)
axs[0].set_ylabel(f"order parameter (L = {L})")
savefig(fig, CH, "vestigial_ashkin_teller")

print(f"\nLab 21 finished in {time.time() - T0:.1f} s")
