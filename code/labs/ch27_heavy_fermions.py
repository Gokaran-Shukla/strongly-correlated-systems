"""Lab 27 - Heavy fermions: Kondo-lattice slave-boson mean field and the
two-impurity RKKY-versus-Kondo competition.

(a) Kondo lattice  H = sum_k eps_k c^dag c + J_K sum_i S_i . s_i  on the
    square lattice (eps_k = -2t(cos kx + cos ky)), Read-Newns slave-boson
    (large-N) mean field.  With f-fermions, n_f = 1 and
        J_K S.s = -(J_K/2) (f^dag c)(c^dag f) + const,
    the decoupling V = -(J_K/2) sum_s <c^dag_s f_s> gives the hybridised bands
        E_pm(k) = [eps_k + lam +- sqrt((eps_k - lam)^2 + 4 V^2)] / 2
    and the saddle-point equations
        n_f = 1,   1 = (J_K/N_s) sum_k [f(E_-) - f(E_+)] / R_k,
        n_c + n_f = n_c + 1   (chemical potential mu).
    We solve them at a low temperature and report V, the hybridisation gap,
    the Fermi-surface volume (large Fermi surface!) and m*/m = 1/<u_k^2>_FS.

(b) Two-impurity Anderson model: two f orbitals (U_f, eps_f = -U_f/2)
    hybridised (V) with sites 0 and r of a periodic 6-site ring at half
    filling.  The ring has a closed shell (finite-size gap 2t at the Fermi
    level), which plays the role of the low-energy cutoff (like temperature).  ED of the 8-orbital, 8-electron problem.
    As J_K = 8 V^2/U_f grows, the impurity-impurity correlation <S1.S2>
    (RKKY) gives way to local Kondo correlations <S_f . s_c>.

Run from the repository root:   python3 code/labs/ch27_heavy_fermions.py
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
from scipy.optimize import brentq, fsolve

from scslib import lattices, fock, greens
from scslib.plotting import savefig, bandplot, plt

T0 = time.time()
np.random.seed(27)


def check(cond, msg):
    assert cond, "CHECK FAILED: " + msg
    print("  check passed:", msg)


# =====================================================================
# (a) Kondo lattice, slave-boson mean field
# =====================================================================
print("\n(a) Kondo-lattice slave-boson mean field (square lattice, t = 1)")
sq = lattices.square()
NK = 240
ks = sq.kgrid(NK)
eps = -2.0 * (np.cos(ks[:, 0]) + np.cos(ks[:, 1]))
TEMP = 0.004                                  # small temperature (units of t)


def fermi(e, mu):
    return greens.fermi(e - mu, 1.0 / TEMP)


def bands(V, lam):
    R = np.sqrt((eps - lam) ** 2 + 4 * V ** 2)
    return 0.5 * (eps + lam - R), 0.5 * (eps + lam + R), R


def equations(x, JK, nc):
    """Residuals of the three saddle-point equations, x = (V, lam, mu)."""
    V, lam, mu = x
    Em, Ep, R = bands(V, lam)
    fm, fp = fermi(Em, mu), fermi(Ep, mu)
    vm2 = 0.5 * (1 + (eps - lam) / R)         # f weight of the lower band
    vp2 = 1 - vm2
    nf = 2 * np.mean(vm2 * fm + vp2 * fp)      # factor 2: spin
    ntot = 2 * np.mean(fm + fp)
    gap_eq = JK * np.mean((fm - fp) / R) - 1.0
    return [gap_eq, nf - 1.0, ntot - (nc + 1.0)]


def solve_kl(JK, nc, guess=None):
    # bare chemical potential of the conduction band as a starting point
    mu0 = brentq(lambda m: 2 * np.mean(fermi(eps, m)) - nc, -4.5, 4.5)
    x0 = guess if guess is not None else [0.6, mu0, mu0]
    sol, info, ier, msg = fsolve(equations, x0, args=(JK, nc), full_output=True,
                                 xtol=1e-12)
    res = np.max(np.abs(equations(sol, JK, nc)))
    return sol, res, mu0


def observables(V, lam, mu):
    Em, Ep, R = bands(V, lam)
    um2 = 0.5 * (1 - (eps - lam) / R)          # c weight of the lower band
    # Fermi-surface average of the c weight (weight -df/dE), lower band
    w = fermi(Em, mu) * (1 - fermi(Em, mu))
    Zc = np.sum(w * um2) / max(np.sum(w), 1e-300)
    occ_lower = np.mean(Em < mu)
    direct_gap = np.min(Ep - Em)
    indirect_gap = Ep.min() - Em.max()
    return Zc, occ_lower, direct_gap, indirect_gap


JKs = np.array([4.0, 3.5, 3.0, 2.6, 2.3, 2.0, 1.8])
nc = 0.8
rows = []
sols = {}
guess = None
for JK in JKs:
    # continuation in J_K: start each solve from the previous solution
    (V, lam, mu), res, mu0 = solve_kl(JK, nc, guess)
    guess = [V, lam, mu]
    sols[JK] = (V, lam, mu)
    Zc, occ, dgap, igap = observables(V, lam, mu)
    rows.append((JK, V, lam, mu, Zc, occ, dgap, res))
    print(f"  J_K={JK:4.2f}t: V={V:.4f}, lam-mu={lam - mu:+.4f}, "
          f"m*/m={1 / Zc:6.2f}, lower-band filling={occ:.4f}, "
          f"direct gap 2V={dgap:.4f}, residual {res:.1e}")
rows = np.array(rows)
check(np.all(rows[:, 7] < 1e-8), "mean-field equations solved (residual < 1e-8)")
check(np.allclose(rows[:, 5], (1 + nc) / 2, atol=3e-3),
      "large Fermi surface: lower band holds (1 + n_c)/2 states per spin (Luttinger with f)")
check(np.allclose(rows[:, 6], 2 * rows[:, 1], rtol=1e-3),
      "minimum direct hybridisation gap equals 2V")
check(np.all(np.diff(rows[:, 1]) < 0) and np.all(np.diff(1 / rows[:, 4]) > 0),
      "V shrinks and m*/m grows as J_K decreases")
# exponential (Kondo-like) scale: ln V^2 vs 1/J_K is close to a straight line
p = np.polyfit(1 / rows[:, 0], np.log(rows[:, 1] ** 2), 1)
fit = np.polyval(p, 1 / rows[:, 0])
r2 = 1 - np.sum((np.log(rows[:, 1] ** 2) - fit) ** 2) / np.sum(
    (np.log(rows[:, 1] ** 2) - np.log(rows[:, 1] ** 2).mean()) ** 2)
print(f"  fit ln V^2 = a + b/J_K: b = {p[0]:.3f} t, R^2 = {r2:.5f}")
check(p[0] < 0 and r2 > 0.98, "V^2 ~ exp(-const/J_K): Kondo-like essential singularity")

# bare conduction-band DOS at the bare Fermi level, for comparison with the slope
_, _, mu0 = solve_kl(JKs[0], nc)
hist, edges = np.histogram(eps, bins=400, range=(-4, 4), density=True)
rho0 = hist[np.searchsorted(edges, mu0) - 1] / 1.0
print(f"  bare DOS per spin at mu0={mu0:.3f}: rho0 = {rho0:.4f}/t "
      f"(flat-band estimate of the slope: -1/rho0 = {-1 / rho0:.3f} t)")

# flat-DOS mean-field predictions (Section 27.5):  lam - mu = T_K,
#   V^2 = (lam - mu) / (2 rho0),   m*/m = 1 / (2 rho0 (lam - mu))
row_small = rows[-1]
lam_mu = row_small[2] - row_small[3]
pred_V2 = lam_mu / (2 * rho0)
pred_mass = 1 / (2 * rho0 * lam_mu)
print(f"  J_K={row_small[0]:.2f}t: V^2 = {row_small[1] ** 2:.4f} vs (lam-mu)/(2 rho0) = {pred_V2:.4f};"
      f"  m*/m = {1 / row_small[4]:.2f} vs 1/(2 rho0 (lam-mu)) = {pred_mass:.2f}")
check(abs(row_small[1] ** 2 / pred_V2 - 1) < 0.1 and abs(pred_mass * row_small[4] - 1) < 0.1,
      "small J_K: V^2 = T_K/(2 rho) and m*/m = 1/(2 rho T_K) of the flat-DOS theory (within 10%)")

# band structure figure for one coupling
JKplot = 2.3
V, lam, mu = sols[JKplot]
kpts, x, ticks, labels = sq.kpath(["G", "X", "M", "G"], n=150)
ek = -2.0 * (np.cos(kpts[:, 0]) + np.cos(kpts[:, 1]))
R = np.sqrt((ek - lam) ** 2 + 4 * V ** 2)
Em, Ep = 0.5 * (ek + lam - R), 0.5 * (ek + lam + R)
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
ax = axes[0]
bandplot(ax, x, ek - mu, ticks, labels, color="0.6", ls="--", label="bare c band")
ax.plot(x, Em - mu, "C0", lw=2, label=r"$E_-$")
ax.plot(x, Ep - mu, "C3", lw=2, label=r"$E_+$")
ax.axhline(lam - mu, color="C2", lw=1, label=r"$\lambda$ (renormalised f level)")
ax.axhline(0, color="k", lw=0.8)
ax.set_ylim(-1.5, 1.5)
ax.set_ylabel(r"$E - \mu$ ($t$)")
ax.set_title(f"hybridised bands, J_K = {JKplot}t, n_c = {nc}")
ax.legend(fontsize=7, loc="lower right")
ax = axes[1]
ax.plot(rows[:, 0], rows[:, 1], "o-", label="V")
ax.plot(rows[:, 0], 1 / rows[:, 4], "s-", label="m*/m")
ax.set_xlabel(r"$J_K/t$")
ax.set_yscale("log")
ax.legend()
ax.set_title("hybridisation and mass enhancement")
ax = axes[2]
ax.plot(1 / rows[:, 0], np.log(rows[:, 1] ** 2), "o", label="mean field")
ax.plot(1 / rows[:, 0], fit, "k--", label=f"slope {p[0]:.2f}t")
ax.set_xlabel(r"$t/J_K$")
ax.set_ylabel(r"$\ln V^2$")
ax.legend()
ax.set_title("Kondo scale ~ exp(-c/J_K)")
savefig(fig, 27, "kondo_lattice_mf")

# Fermi surfaces: small (c only, n_c) vs large (n_c + 1)
nk2 = 241
g = np.linspace(-np.pi, np.pi, nk2)
KX, KY = np.meshgrid(g, g)
EK = -2 * (np.cos(KX) + np.cos(KY))
Rk = np.sqrt((EK - lam) ** 2 + 4 * V ** 2)
EmK = 0.5 * (EK + lam - Rk)
fig, ax = plt.subplots(figsize=(4.6, 4.4))
ax.contour(KX, KY, EK - mu0, levels=[0], colors="0.5", linestyles="--")
ax.contour(KX, KY, EmK - mu, levels=[0], colors="C0")
ax.set_aspect("equal")
ax.set_title(f"small FS (grey, n_c={nc})\nlarge FS (blue, n_c+1={nc + 1})")
ax.set_xlabel("$k_x$"); ax.set_ylabel("$k_y$")
savefig(fig, 27, "small_vs_large_fs")
print(f"  bare FS encloses {np.mean(EK < mu0):.4f} of the BZ (n_c/2 = {nc / 2:.4f}); "
      f"heavy FS encloses {np.mean(EmK < mu):.4f} ((n_c+1)/2 = {(nc + 1) / 2:.4f})")

# Kondo insulator at n_c = 1
(Vi, lami, mui), resi, _ = solve_kl(2.3, 1.0, [sols[2.3][0], 0.0, 0.0])
_, occi, dgi, igi = observables(Vi, lami, mui)
print(f"  n_c = 1, J_K = 2.3t: V = {Vi:.4f}, indirect gap = {igi:.4f}t, "
      f"direct gap = {dgi:.4f}t, lower band filling = {occi:.4f}")
check(igi > 0 and abs(occi - 1) < 1e-6,
      "n_c = 1: lower hybridised band completely filled -> Kondo insulator, indirect gap > 0")

# =====================================================================
# (b) two-impurity Anderson cluster: RKKY versus Kondo
# =====================================================================
print("\n(b) two-impurity Anderson model on a 6-site ring (ED)")
L = 6
NO = L + 2                                     # orbitals: ring 0..5, f1 = 6, f2 = 7
F1, F2 = L, L + 1
Uf = 6.0


def two_imp_T(V, r, Uf):
    T = np.zeros((NO, NO))
    for i in range(L):
        j = (i + 1) % L
        T[i, j] = T[j, i] = -1.0               # periodic ring, t = 1
    T[F1, 0] = T[0, F1] = -V
    T[F2, r] = T[r, F2] = -V
    T[F1, F1] = T[F2, F2] = -Uf / 2            # symmetric Anderson impurities
    return T


bases = {}


def basis(nu, nd):
    if (nu, nd) not in bases:
        bases[(nu, nd)] = fock.spinful_basis(NO, nu, nd)
    return bases[(nu, nd)]


def SdotS(vec, i, j, nu=NO // 2, nd=NO // 2):
    """<S_i . S_j> (i != j) in a state of the (nu, nd) sector."""
    b0 = basis(nu, nd)
    st = b0.states
    zi = 0.5 * (((st >> i) & 1) - ((st >> (NO + i)) & 1))
    zj = 0.5 * (((st >> j) & 1) - ((st >> (NO + j)) & 1))
    szsz = float(np.sum(vec ** 2 * zi * zj))
    # S+_i S-_j = c^dag_{i up} c_{i dn} c^dag_{j dn} c_{j up}
    p = fock.apply_c(vec, b0, basis(nu - 1, nd), j, dagger=False)
    p = fock.apply_c(p, basis(nu - 1, nd), basis(nu - 1, nd + 1), NO + j, dagger=True)
    p = fock.apply_c(p, basis(nu - 1, nd + 1), basis(nu - 1, nd), NO + i, dagger=False)
    p = fock.apply_c(p, basis(nu - 1, nd), b0, i, dagger=True)
    return szsz + float(vec @ p)              # <S+S- + S-S+>/2 = <S+_i S-_j> (real GS)


def two_imp(V, r):
    T = two_imp_T(V, r, Uf)
    Uv = np.zeros(NO); Uv[F1] = Uv[F2] = Uf
    H, b = fock.hubbard_hamiltonian(T, Uv, NO // 2, NO // 2, basis=basis(NO // 2, NO // 2))
    e, v = greens.ground_state(H, k=4)
    gs = np.where(e < e[0] + 1e-7)[0]
    s12 = np.mean([SdotS(v[:, g], F1, F2) for g in gs])
    sk = np.mean([SdotS(v[:, g], F1, 0) for g in gs])
    return s12, sk, len(gs), e[1] - e[0]


Vs = np.array([0.15, 0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0])
JKs2 = 8 * Vs ** 2 / Uf
res = {}
for r, lab in ((1, "impurities on neighbouring sites (r = 1)"),
               (2, "impurities on next-nearest sites, same sublattice (r = 2)")):
    out = [two_imp(V, r) for V in Vs]
    res[r] = np.array(out)
    print(f"  {lab}:")
    for V, JK, (s12, sk, ng, de) in zip(Vs, JKs2, out):
        print(f"    V={V:4.2f} (J_K={JK:5.3f}t): <S1.S2>={s12:+.4f}, "
              f"<S_f1.s_c0>={sk:+.4f}, lowest gap {de:.3e}t")
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for r, mk, col in ((1, "o", "C0"), (2, "s", "C3")):
    ax.plot(JKs2, res[r][:, 0], mk + "-", color=col,
            label=rf"$\langle S_1\cdot S_2\rangle$, r={r}")
    ax.plot(JKs2, res[r][:, 1], mk + "--", color=col, mfc="none",
            label=rf"$\langle S_{{f1}}\cdot s_{{c0}}\rangle$, r={r}")
ax.axhline(-0.75, color="k", lw=0.6)
ax.axhline(0.25, color="k", lw=0.6)
ax.set_xscale("log")
ax.set_xlabel(r"$J_K = 8V^2/U_f$ ($t$)")
ax.set_ylabel("spin correlation")
ax.set_title("two-impurity Anderson cluster: RKKY vs Kondo")
ax.legend(fontsize=8)
savefig(fig, 27, "two_impurity_rkky_kondo")

r1 = res[1]
check(r1[0, 0] < -0.7, "small J_K, r=1: impurities lock into an RKKY singlet (<S1.S2> -> -3/4)")
check(abs(r1[-1, 0]) < abs(r1[0, 0]) and r1[-1, 1] < r1[0, 1],
      "large J_K: inter-impurity correlation weakens, local Kondo correlation strengthens")
r2 = res[2]
check(r2[0, 0] > 0.2, "small J_K, r=2 (same sublattice): ferromagnetic RKKY, triplet <S1.S2> -> +1/4")
check(abs(r2[-1, 0]) < 0.05 and abs(r1[-1, 0]) < 0.05,
      "large J_K: both impurities Kondo-screened, |<S1.S2>| < 0.05")
ratio = r1[1, 3] / r1[0, 3]
print(f"  r=1: lowest gap ratio between V=0.3 and V=0.15: {ratio:.2f} (V^4 scaling -> 16)")
check(14 < ratio < 18, "small V: RKKY splitting scales as V^4, i.e. J_RKKY ~ J_K^2")

print(f"\nLab 27 finished in {time.time() - T0:.1f} s")
