"""Lab 16 -- From first principles to models: toy cRPA, Loewdin downfolding, DFT+U.

Run from the repository root:

    python3 code/labs/ch16_ab_initio_downfolding.py

What the script does
--------------------
Part A  Emery (CuO2) three-band model -> one-band model.
        * exact Loewdin downfolding E = H_eff(E, k), checked against the exact
          antibonding band, and the identity Z(k) = |<d|psi_k>|^2;
        * effective hoppings t, t', t'' of the one-band model from the Fourier
          transform of the antibonding band.
Part B  Toy constrained RPA (cRPA) for the Emery model.
        * orbital-resolved static polarisation chi_ab(q), split into the
          target (antibonding -> antibonding) part and the rest;
        * W_r = [1 + V chi_rest]^-1 V  (partially screened, cRPA)
          W   = [1 + V chi_full]^-1 V  (fully screened, RPA);
        * the exact identity W = [1 + W_r chi_target]^-1 W_r is checked;
        * projection on a projected (Loewdin-orthonormalised) Wannier function
          gives U_bare > U_cRPA > U_RPA, and U_cRPA(i nu) -> U_bare at large nu.
Part C  Toy cRPA for a kagome "V3Sb" model: kagome V sites + one Sb-like site
        in the hexagon centre.  Target = the three kagome-derived bands.
        Screened on-site U and nearest-neighbour V on the V Wannier functions.
Part D  Toy DFT+U energy functional.
        * Dudarev functional = (U-J)/2 sum (n - n^2) = E_int - E_dc^FLL;
        * the AMF double counting = E_int at uniform occupations;
        * self-consistent DFT+U on a two-orbital (e_g-like) square lattice at
          half filling: the gap opens only when spin symmetry is broken.

Conventions: hbar = k_B = 1, energies in eV for Parts A-B (t_pd = 1.3 eV),
in units of t for Parts C-D.  Bloch Hamiltonians in the atomic gauge
H_ab(k) = sum_delta h_ab(delta) exp(i k.delta), delta = R + r_b - r_a.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import brentq
from scslib import lattices, fock, greens  # noqa: F401  (course-wide import)
from scslib.plotting import savefig, bandplot, plt

T0 = time.time()
rng = np.random.default_rng(16)


def check(cond, msg):
    assert cond, "CHECK FAILED: " + msg
    print("  check passed:", msg)


def fermi(e, T):
    return 0.5 * (1.0 - np.tanh(0.5 * np.asarray(e) / T))


# =============================================================================
# Generic multi-orbital tools (usable for any tight-binding model)
# =============================================================================
class TBModel:
    """Tight-binding model in the atomic gauge.

    hops : list of (a, b, delta(2,), amplitude)  -> H_ab(k) += amp * exp(i k.delta)
    The list must contain both directions of every bond (Hermiticity)."""

    def __init__(self, A, pos, onsite, hops):
        self.A = np.asarray(A, float)
        self.B = 2 * np.pi * np.linalg.inv(self.A).T
        self.pos = np.asarray(pos, float)
        self.n = len(pos)
        self.onsite = np.asarray(onsite, float)
        self.hops = hops

    def hk(self, ks):
        ks = np.atleast_2d(ks)
        H = np.zeros((len(ks), self.n, self.n), complex)
        for a in range(self.n):
            H[:, a, a] += self.onsite[a]
        for a, b, d, amp in self.hops:
            H[:, a, b] += amp * np.exp(1j * ks @ np.asarray(d))
        return H

    def eig(self, ks):
        return np.linalg.eigh(self.hk(ks))

    def kgrid(self, n):
        f = np.arange(n) / n
        fr = np.array([[x, y] for x in f for y in f])
        return fr @ self.B


def density_bubble(model, ks, q, mu, T, bands_in=None, nus=(0.0,)):
    """Orbital-resolved density bubble per spin,

        chi_ab(q, i nu) = (1/N) sum_k sum_{nm} A^a_mn conj(A^b_mn) *
                          (f(e_m(k-q)) - f(e_n(k))) (e_n - e_m) / ((e_n - e_m)^2 + nu^2)

    with A^a_mn = conj(u^m_a(k-q)) u^n_a(k)  (matrix element of rho_a(q)).
    bands_in: optional boolean mask (nb, nb) selecting which (m, n) band pairs
    are kept (used to separate target and rest polarisations).
    Returns array (len(nus), norb, norb)."""
    e1, u1 = model.eig(ks)               # k
    e2, u2 = model.eig(ks - q)           # k - q
    f1, f2 = fermi(e1 - mu, T), fermi(e2 - mu, T)
    # A[k, m, n, a] = conj(u2[k, a, m]) * u1[k, a, n]
    A = np.einsum("kam,kan->kmna", u2.conj(), u1)
    de = e1[:, None, :] - e2[:, :, None]           # e_n(k) - e_m(k-q)  [k, m, n]
    df = f2[:, :, None] - f1[:, None, :]           # f_m(k-q) - f_n(k)
    out = []
    for nu in nus:
        with np.errstate(divide="ignore", invalid="ignore"):
            w = df * de / (de ** 2 + nu ** 2)
        if nu == 0.0:
            # degenerate limit: -f'(e) = f(1-f)/T
            deg = np.abs(de) < 1e-9
            fn = np.broadcast_to(f1[:, None, :], de.shape)
            w = np.where(deg, fn * (1 - fn) / T, w)
        else:
            w = np.where(np.abs(de) < 1e-12, 0.0, w)
        if bands_in is not None:
            w = w * bands_in[None, :, :]
        X = A.reshape(-1, model.n)
        out.append((X.conj() * w.reshape(-1)[:, None]).T @ X / len(ks))
        # (conj(A^a) A^b) summed; Hermitian by construction
    return np.array(out).transpose(0, 2, 1)


def coulomb_q(model, q, Ulist, Vpairs):
    """Bare density-density interaction in the atomic gauge,
    V_ab(q) = U_a delta_ab + sum_{bonds a->b, delta} V exp(-i q.delta).
    This sign pairs consistently with chi_ab(q) = <rho_a(q) rho_b(q)^dag>:
    RPA reads W(q) = [1 + V(q) chi(q)]^-1 V(q) (with chi summed over spin)."""
    Vq = np.diag(np.asarray(Ulist, complex))
    for a, b, d, v in Vpairs:
        Vq[a, b] += v * np.exp(-1j * np.asarray(d) @ q)
    return Vq


def projected_wannier(model, ks, target, trial):
    """Projected (Loewdin-orthonormalised) Wannier functions, Wannier90-style
    'projection only' (no maximal localisation).  Returns C[k, a, n]: Bloch
    coefficients of Wannier function n on orbital a."""
    e, u = model.eig(ks)
    U = u[:, :, target]                             # (k, a, m)
    Amat = U.conj()[:, trial, :].transpose(0, 2, 1)  # A_mn = <psi_m|g_n> = conj(u_{g_n, m})
    S = np.einsum("kmn,kmp->knp", Amat.conj(), Amat)
    w, v = np.linalg.eigh(S)
    Sm12 = np.einsum("kij,kj,klj->kil", v, 1 / np.sqrt(w), v.conj())
    C = np.einsum("kam,kmn,knp->kap", U, Amat, Sm12)
    return C, w.min()


def wannier_density(model, ks, C, n, ncell):
    """|w_n(a, R)|^2 for cells |R_i| <= ncell; returns list of (a, R, weight)."""
    res = []
    for r1 in range(-ncell, ncell + 1):
        for r2 in range(-ncell, ncell + 1):
            R = r1 * model.A[0] + r2 * model.A[1]
            for a in range(model.n):
                amp = np.mean(C[:, a, n] * np.exp(1j * ks @ (R + model.pos[a])))
                res.append((a, R, abs(amp) ** 2))
    return res


def real_space_W(model, Wq, qs, a, b, delta):
    """W_ab(delta) = (1/Nq) sum_q W_ab(q) exp(+i q.delta)."""
    return np.real(np.mean(Wq[:, a, b] * np.exp(1j * qs @ delta)))


def project_U(model, Wq, qs, rho_n, rho_m, shift=np.zeros(2)):
    """Density-density matrix element <nn|W|mm> between Wannier densities
    rho_n (centred in cell 0) and rho_m (centred in cell `shift`)."""
    tot = 0.0
    big_n = [(a, R, w) for a, R, w in rho_n if w > 1e-5]
    big_m = [(b, R, w) for b, R, w in rho_m if w > 1e-5]
    # cache W_ab(delta) by rounded displacement
    cache = {}
    for a, R, wa in big_n:
        for b, Rp, wb in big_m:
            d = Rp + shift + model.pos[b] - R - model.pos[a]
            key = (a, b, round(d[0], 6), round(d[1], 6))
            if key not in cache:
                cache[key] = real_space_W(model, Wq, qs, a, b, d)
            tot += wa * wb * cache[key]
    return tot


# =============================================================================
# Part A -- Emery model and Loewdin downfolding
# =============================================================================
print("=" * 72)
print("Part A: Emery (CuO2) three-band model and Loewdin downfolding")
print("=" * 72)
eps_d, eps_p, tpd, tpp = 0.0, -3.0, 1.3, 0.65          # eV, electron language
Asq = np.eye(2)
pos_e = np.array([[0, 0], [0.5, 0], [0, 0.5]])            # d, px, py
hops = []
# d-px : lobes alternate in sign -> amplitudes +tpd at +x/2, -tpd at -x/2
for sgn, d in [(+1, (0.5, 0)), (-1, (-0.5, 0))]:
    hops += [(0, 1, np.array(d), sgn * tpd), (1, 0, -np.array(d), sgn * tpd)]
for sgn, d in [(-1, (0, 0.5)), (+1, (0, -0.5))]:
    hops += [(0, 2, np.array(d), sgn * tpd), (2, 0, -np.array(d), sgn * tpd)]
# px-py : sign pattern of p-p sigma overlaps (gives H = 4 tpp s_x s_y)
for sgn, d in [(+1, (-0.5, 0.5)), (-1, (0.5, 0.5)), (-1, (-0.5, -0.5)), (+1, (0.5, -0.5))]:
    hops += [(1, 2, np.array(d), -sgn * tpp), (2, 1, -np.array(d), -sgn * tpp)]
emery = TBModel(Asq, pos_e, [eps_d, eps_p, eps_p], hops)

# chemical potential: antibonding band half filled (one hole per Cu)
kg = emery.kgrid(64)
Eab_grid = emery.eig(kg)[0][:, 2]
mu_e = np.median(Eab_grid)
print(f"  antibonding band: [{Eab_grid.min():.3f}, {Eab_grid.max():.3f}] eV,"
      f" mu (half filling) = {mu_e:.4f} eV")

# t_pp = 0 analytic check of the Bloch Hamiltonian
em0 = TBModel(Asq, pos_e, [eps_d, eps_p, eps_p], [h for h in hops if {h[0], h[1]} != {1, 2}])
kt = rng.uniform(-np.pi, np.pi, (50, 2))
s2 = np.sin(kt[:, 0] / 2) ** 2 + np.sin(kt[:, 1] / 2) ** 2
Ean = (eps_d + eps_p) / 2 + np.sqrt(((eps_d - eps_p) / 2) ** 2 + 4 * tpd ** 2 * s2)
check(np.allclose(em0.eig(kt)[0][:, 2], Ean), "Emery t_pp=0 antibonding band = analytic formula")


def heff(omega, k):
    """Loewdin effective one-band Hamiltonian H_dd + H_dP (omega - H_PP)^-1 H_Pd."""
    H = emery.hk(k)[0]
    HPP = H[1:, 1:]
    G = np.linalg.inv(omega * np.eye(2) - HPP)
    return np.real(H[0, 0] + H[0, 1:] @ G @ H[1:, 0])


kpath = np.array([[0, 0], [np.pi, 0], [np.pi, np.pi], [0, 0]], float)
ks_p, xs_p = [], []
x0 = 0.0
for p, qq in zip(kpath[:-1], kpath[1:]):
    seg = np.linspace(0, 1, 60, endpoint=False)[:, None] * (qq - p) + p
    ks_p.append(seg); xs_p.append(x0 + np.linspace(0, np.linalg.norm(qq - p), 60, endpoint=False))
    x0 += np.linalg.norm(qq - p)
ks_p.append(kpath[-1:]); xs_p.append(np.array([x0]))
ks_p, xs_p = np.vstack(ks_p), np.concatenate(xs_p)
Ep, up = emery.eig(ks_p)
top_p = Ep[:, 1].max()

E_low = np.zeros(len(ks_p))      # self-consistent Loewdin
E_lin = np.zeros(len(ks_p))      # linearised at omega = mu
Z_low = np.zeros(len(ks_p))
for i, k in enumerate(ks_p):
    HPPmax = np.linalg.eigvalsh(emery.hk(k)[0][1:, 1:]).max()
    E_low[i] = brentq(lambda w: w - heff(w, k), HPPmax + 1e-6, 20.0, xtol=1e-14)
    E_lin[i] = heff(mu_e, k)
    h = 1e-6
    dS = (heff(E_low[i] + h, k) - heff(E_low[i] - h, k)) / (2 * h)
    Z_low[i] = 1.0 / (1.0 - dS)
err = np.max(np.abs(E_low - Ep[:, 2]))
print(f"  max |E_Loewdin(self-consistent) - E_exact| = {err:.2e} eV")
check(err < 1e-9, "self-consistent Loewdin band = exact antibonding band")
Zd = np.abs(up[:, 0, 2]) ** 2
check(np.max(np.abs(Z_low - Zd)) < 1e-6, "Z(k) = 1/(1 - dSigma/domega) = d weight of the band")
print(f"  linearised (omega = mu) band: max error = {np.max(np.abs(E_lin - Ep[:, 2])):.3f} eV;"
      f" error at E_F crossing ~ 0 by construction")

# effective hoppings from the Fourier transform of the antibonding band
n_ft = 64
kg = emery.kgrid(n_ft)
Eab = emery.eig(kg)[0][:, 2]
def tR(R):
    return -np.real(np.mean(Eab * np.exp(-1j * kg @ np.asarray(R, float))))
t1, t2, t3 = tR((1, 0)), tR((1, 1)), tR((2, 0))
print(f"  one-band hoppings: t = {t1:.4f} eV, t' = {t2:.4f} eV, t'' = {t3:.4f} eV,"
      f" t'/t = {t2 / t1:.3f}")
# t_pp = 0: only nearest neighbour at leading order, t ~ tpd^2/(E - eps_p)
Eab0 = em0.eig(kg)[0][:, 2]
t1_0 = -np.real(np.mean(Eab0 * np.exp(-1j * kg @ np.array([1.0, 0]))))
print(f"  t_pp = 0: t = {t1_0:.4f} eV vs second-order estimate tpd^2/(mu-eps_p)"
      f" = {tpd ** 2 / (mu_e - eps_p):.4f} eV")
check(t2 / t1 < 0, "t_pp of this sign gives t'/t < 0 (cuprate-like)")

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
ticks = [0, np.pi, 2 * np.pi, 2 * np.pi + np.pi * np.sqrt(2)]
for nb_ in range(3):
    ax[0].scatter(xs_p, Ep[:, nb_], c=np.abs(up[:, 0, nb_]) ** 2, cmap="coolwarm",
                  vmin=0, vmax=1, s=6)
ax[0].axhline(mu_e, color="k", ls=":", lw=0.8)
ax[0].set_xticks(ticks); ax[0].set_xticklabels([r"$\Gamma$", "X", "M", r"$\Gamma$"])
ax[0].set_ylabel("E (eV)"); ax[0].set_title("Emery model (colour = d weight)")
ax[1].plot(xs_p, Ep[:, 2], "k-", lw=3, label="exact antibonding")
ax[1].plot(xs_p, E_low, "y--", lw=1.5, label=r"Löwdin, $E=H_{\rm eff}(E)$")
ax[1].plot(xs_p, E_lin, "r-", lw=1.2, label=r"Löwdin at $\omega=\mu$")
ax[1].plot(xs_p, Z_low, "b-", lw=1.0, label=r"$Z(k)$")
ax[1].axhline(mu_e, color="k", ls=":", lw=0.8)
ax[1].set_xticks(ticks); ax[1].set_xticklabels([r"$\Gamma$", "X", "M", r"$\Gamma$"])
ax[1].legend(fontsize=8); ax[1].set_title("Downfolding to one band")
savefig(fig, 16, "emery_lowdin")

# =============================================================================
# Part B -- toy cRPA for the Emery model (target = antibonding band)
# =============================================================================
print("=" * 72)
print("Part B: toy cRPA, Emery model, target = antibonding band")
print("=" * 72)
T_e = 0.05                                   # eV, smearing temperature
nk = 24
ks = emery.kgrid(nk)
qs = ks.copy()                               # q grid = k grid (all q in first cell)
Ud, Up, Vpd = 9.0, 4.0, 1.0                  # bare interactions (eV), typical magnitudes
Vpairs = []
for h in hops:
    a, b, d, _ = h
    if {a, b} == {0, 1} or {a, b} == {0, 2}:
        Vpairs.append((a, b, d, Vpd))
nb = 3
target = [2]
mask_t = np.zeros((nb, nb)); mask_t[2, 2] = 1.0
mask_r = 1.0 - mask_t
nus = (0.0, 1.0, 3.0, 10.0, 30.0, 100.0)

Vq = np.array([coulomb_q(emery, q, [Ud, Up, Up], Vpairs) for q in qs])
chi_t = np.zeros((len(nus), len(qs), 3, 3), complex)
chi_r = np.zeros_like(chi_t)
for iq, q in enumerate(qs):
    chi_t[:, iq] = density_bubble(emery, ks, q, mu_e, T_e, mask_t, nus)
    chi_r[:, iq] = density_bubble(emery, ks, q, mu_e, T_e, mask_r, nus)
chi_f = chi_t + chi_r
I3 = np.eye(3)
Wr = np.array([[np.linalg.solve(I3 + 2 * Vq[i] @ chi_r[n, i], Vq[i]) for i in range(len(qs))]
               for n in range(len(nus))])
Wf = np.array([[np.linalg.solve(I3 + 2 * Vq[i] @ chi_f[n, i], Vq[i]) for i in range(len(qs))]
               for n in range(len(nus))])
# exact cRPA identity: W = [1 + W_r chi_t]^-1 W_r
W_id = np.array([np.linalg.solve(I3 + 2 * Wr[0, i] @ chi_t[0, i], Wr[0, i]) for i in range(len(qs))])
check(np.max(np.abs(W_id - Wf[0])) < 1e-10, "cRPA identity W = (1 + W_r chi_t)^-1 W_r")
check(np.max(np.abs(Wr[0] - Wr[0].conj().transpose(0, 2, 1))) < 1e-10, "W_r(q) Hermitian")
ev_chi = np.linalg.eigvalsh(chi_f[0])
check(ev_chi.min() > -1e-10, "static chi(q) positive semi-definite")
# compressibility sum rule: sum_ab chi_ab(q=0) (full) = density of states per spin
e_all = emery.eig(ks)[0]
dos = np.sum(fermi(e_all - mu_e, T_e) * (1 - fermi(e_all - mu_e, T_e)) / T_e) / len(ks)
check(abs(np.sum(chi_f[0, 0]).real - dos) < 1e-8, "sum_ab chi_ab(q=0) = N(E_F) per spin")

# projected Wannier function of the antibonding band, trial = Cu d
C, smin = projected_wannier(emery, ks, target, [0])
print(f"  min eigenvalue of overlap S(k) = {smin:.3f} (projection well defined if >> 0)")
rho = wannier_density(emery, ks, C, 0, 3)
wtot = sum(w for _, _, w in rho)
w_d0 = [w for a, R, w in rho if a == 0 and np.allclose(R, 0)][0]
print(f"  Wannier normalisation = {wtot:.6f}; weight on central Cu d = {w_d0:.3f}")
check(abs(wtot - 1) < 1e-4, "projected Wannier function normalised (|R| <= 3 cells kept)")


def Uloc(Wq_all, n):
    return project_U(emery, Wq_all[n], qs, rho, rho)


Ub = project_U(emery, Vq, qs, rho, rho)
Uc = [Uloc(Wr, n) for n in range(len(nus))]
Uf = [Uloc(Wf, n) for n in range(len(nus))]
Ub_nn = project_U(emery, Vq, qs, rho, rho, np.array([1.0, 0]))
Uc_nn = project_U(emery, Wr[0], qs, rho, rho, np.array([1.0, 0]))
Udd_c = np.mean(Wr[0][:, 0, 0]).real
print(f"  orbital-resolved static: W_r(dd, R=0) = {Udd_c:.3f} eV (bare U_d = {Ud})")
print(f"  one-band model (Wannier-projected):")
print(f"     U_bare = {Ub:.3f} eV,  U_cRPA(0) = {Uc[0]:.3f} eV,  U_RPA(0) = {Uf[0]:.3f} eV")
print(f"     V_bare(NN) = {Ub_nn:.3f} eV,  V_cRPA(NN) = {Uc_nn:.3f} eV")
for n, nu in enumerate(nus):
    print(f"     nu = {nu:6.1f} eV : U_cRPA = {Uc[n]:.3f}   U_RPA = {Uf[n]:.3f}")
check(Ub > Uc[0] > Uf[0], "U_bare > U_cRPA > U_RPA (static)")
check(all(np.diff(Uc) > -1e-9), "U_cRPA(i nu) increases monotonically with nu")
check(abs(Uc[-1] - Ub) / Ub < 0.05, "U_cRPA(i nu -> large) -> U_bare (within 5% at 100 eV)")

# =============================================================================
# Part C -- toy cRPA for a kagome V3Sb-like model
# =============================================================================
print("=" * 72)
print("Part C: toy cRPA, kagome V sites + hexagon-centre Sb site")
print("=" * 72)
kag = lattices.kagome()
pos_k = np.vstack([kag.basis, [[0.75, np.sqrt(3) / 4]]])   # 3 V + Sb at hexagon centre
eps_V, eps_S, t_VV, t_SV = 0.0, -6.0, 1.0, 0.3            # units of t
lat4 = lattices.Lattice("kagSb", kag.A, pos_k)
hops_k, Vp_k = [], []
for a, b, R, d in lat4.shells(1)[0]:                       # distance 1/2: V-V and Sb-V
    if a < 3 and b < 3:
        hops_k.append((a, b, d, -t_VV))
    else:
        hops_k.append((a, b, d, -t_SV))
kagsb = TBModel(kag.A, pos_k, [eps_V] * 3 + [eps_S], hops_k)
UV, US, VVV, VSV = 4.0, 3.0, 1.0, 1.0
for a, b, R, d in lat4.shells(1)[0]:
    Vp_k.append((a, b, d, VVV if (a < 3 and b < 3) else VSV))
nn_count = {(a): sum(1 for (x, y, R, d) in lat4.shells(1)[0] if x == a) for a in range(4)}
print(f"  coordination: V sites {nn_count[0]} (4 V + 2 Sb), Sb site {nn_count[3]} (6 V)")
check(nn_count[0] == 6 and nn_count[3] == 6, "kagome+centre geometry")

kM = np.array(kag.hs_points["M"])
EM = kagsb.eig(kM)[0][0]
mu_k = EM[2]                                # middle kagome-derived band at M: upper vHs
Ekg = kagsb.eig(kagsb.kgrid(48))[0]
print(f"  bands: Sb-like [{Ekg[:, 0].min():.2f}, {Ekg[:, 0].max():.2f}],"
      f" kagome-like [{Ekg[:, 1].min():.2f}, {Ekg[:, 3].max():.2f}];"
      f" gap = {Ekg[:, 1].min() - Ekg[:, 0].max():.2f} t; mu (upper vHs) = {mu_k:.3f} t")
check(Ekg[:, 1].min() > Ekg[:, 0].max(), "target (kagome) bands isolated from the Sb band")

T_k = 0.05
nk_k = 18
ks_k = kagsb.kgrid(nk_k)
qs_k = ks_k.copy()
mask_tk = np.zeros((4, 4)); mask_tk[1:, 1:] = 1.0
Vq_k = np.array([coulomb_q(kagsb, q, [UV] * 3 + [US], Vp_k) for q in qs_k])
chi_tk = np.array([density_bubble(kagsb, ks_k, q, mu_k, T_k, mask_tk)[0] for q in qs_k])
chi_rk = np.array([density_bubble(kagsb, ks_k, q, mu_k, T_k, 1 - mask_tk)[0] for q in qs_k])
I4 = np.eye(4)
Wr_k = np.array([np.linalg.solve(I4 + 2 * Vq_k[i] @ chi_rk[i], Vq_k[i]) for i in range(len(qs_k))])
Wf_k = np.array([np.linalg.solve(I4 + 2 * Vq_k[i] @ (chi_rk[i] + chi_tk[i]), Vq_k[i])
                 for i in range(len(qs_k))])
Ck, smin_k = projected_wannier(kagsb, ks_k, [1, 2, 3], [0, 1, 2])
print(f"  projected V Wannier functions: min overlap eigenvalue = {smin_k:.3f}")
rhoA = wannier_density(kagsb, ks_k, Ck, 0, 2)
rhoB = wannier_density(kagsb, ks_k, Ck, 1, 2)
wV = [w for a, R, w in rhoA if a == 0 and np.allclose(R, 0)][0]
wS = sum(w for a, R, w in rhoA if a == 3)
print(f"  Wannier function A: weight on own V site = {wV:.3f}, on Sb sites = {wS:.3f}")
res = {}
for name, Wq in [("bare", Vq_k), ("cRPA", Wr_k), ("RPA", Wf_k)]:
    U0 = project_U(kagsb, Wq, qs_k, rhoA, rhoA)
    V1 = project_U(kagsb, Wq, qs_k, rhoA, rhoB)        # B in the same cell: NN of A
    res[name] = (U0, V1)
    print(f"  {name:5s}: U = {U0:.3f} t,  V_NN = {V1:.3f} t,  V/U = {V1 / U0:.3f}")
check(res["bare"][0] > res["cRPA"][0] > res["RPA"][0], "kagome toy: U_bare > U_cRPA > U_RPA")

# how the cRPA reduction grows when the screening band comes closer (and mixes more)
print("  scan of the Sb level (t_SV = 0.5): screening grows as the gap to the target closes")
scan = []
for epsS in (-7.0, -6.0, -5.5):
    hops_s = [(a, b, d, (-t_VV if (a < 3 and b < 3) else -0.5)) for a, b, R, d in lat4.shells(1)[0]]
    ms = TBModel(kag.A, pos_k, [eps_V] * 3 + [epsS], hops_s)
    Es = ms.eig(ms.kgrid(36))[0]
    gap_s = Es[:, 1].min() - Es[:, 0].max()
    mu_s = ms.eig(kM)[0][0][2]
    ks_s = ms.kgrid(12)
    Vq_s = np.array([coulomb_q(ms, q, [UV] * 3 + [US], Vp_k) for q in ks_s])
    chr_s = np.array([density_bubble(ms, ks_s, q, mu_s, T_k, 1 - mask_tk)[0] for q in ks_s])
    Wr_s = np.array([np.linalg.solve(I4 + 2 * Vq_s[i] @ chr_s[i], Vq_s[i]) for i in range(len(ks_s))])
    Cs, _ = projected_wannier(ms, ks_s, [1, 2, 3], [0, 1, 2])
    rA = wannier_density(ms, ks_s, Cs, 0, 2)
    rB = wannier_density(ms, ks_s, Cs, 1, 2)
    Ub_s, Uc_s = project_U(ms, Vq_s, ks_s, rA, rA), project_U(ms, Wr_s, ks_s, rA, rA)
    Vb_s, Vc_s = project_U(ms, Vq_s, ks_s, rA, rB), project_U(ms, Wr_s, ks_s, rA, rB)
    scan.append(Uc_s / Ub_s)
    print(f"    eps_Sb = {epsS:5.1f} t: gap = {gap_s:5.2f} t, U_cRPA/U_bare = {Uc_s / Ub_s:.3f},"
          f" V_cRPA/V_bare = {Vc_s / Vb_s:.3f}, V_cRPA/U_cRPA = {Vc_s / Uc_s:.3f}")
check(scan[0] > scan[-1], "cRPA reduction grows when the screening band approaches the target")

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
ksp, xk, tk, lk = kag.kpath(["G", "K", "M", "G"], n=80)
Ek, uk = kagsb.eig(ksp)
for nb_ in range(4):
    ax[0].scatter(xk, Ek[:, nb_], c=np.abs(uk[:, 3, nb_]) ** 2, cmap="viridis_r", vmin=0,
                  vmax=1, s=5)
ax[0].axhline(mu_k, color="r", ls=":", lw=0.8)
ax[0].set_xticks(tk); ax[0].set_xticklabels([r"$\Gamma$", "K", "M", r"$\Gamma$"])
ax[0].set_title("kagome + centre site (colour = Sb weight)"); ax[0].set_ylabel("E / t")
labs = ["U (on-site)", "V (NN)"]
xx = np.arange(2)
for j, (name, c) in enumerate([("bare", "0.6"), ("cRPA", "C0"), ("RPA", "C3")]):
    ax[1].bar(xx + 0.27 * (j - 1), res[name], 0.27, color=c, label=name)
ax[1].set_xticks(xx); ax[1].set_xticklabels(labs); ax[1].set_ylabel("energy / t")
ax[1].legend(); ax[1].set_title("Wannier-projected interactions (kagome toy)")
savefig(fig, 16, "kagome_crpa")

fig, ax = plt.subplots(figsize=(5.5, 4))
nus_a = np.array(nus)
ax.semilogx(nus_a[1:], Uc[1:], "o-", label=r"$U_{\rm cRPA}(i\nu)$")
ax.semilogx(nus_a[1:], Uf[1:], "s-", label=r"$U_{\rm RPA}(i\nu)$")
ax.axhline(Ub, color="k", ls="--", label=r"$U_{\rm bare}$")
ax.axhline(Uc[0], color="C0", ls=":", label=r"$U_{\rm cRPA}(0)$")
ax.set_xlabel(r"$\nu$ (eV)"); ax.set_ylabel("U (eV)"); ax.legend()
ax.set_title("Frequency dependence, Emery one-band U")
savefig(fig, 16, "u_of_nu")

# =============================================================================
# Part D -- DFT+U toy functional
# =============================================================================
print("=" * 72)
print("Part D: DFT+U energy functional and double counting")
print("=" * 72)


def E_int(n, U, J):
    """Density-density interaction of a shell, n[sigma, m] diagonal occupations:
    (U/2) sum_{i != j} n_i n_j - (J/2) sum_sigma sum_{m != m'} n_m n_m'."""
    nf = n.ravel()
    e = 0.5 * U * (nf.sum() ** 2 - (nf ** 2).sum())
    for s in range(2):
        e -= 0.5 * J * (n[s].sum() ** 2 - (n[s] ** 2).sum())
    return e


def E_fll(N, Ns, U, J):
    return 0.5 * U * N * (N - 1) - 0.5 * J * sum(x * (x - 1) for x in Ns)


def E_amf(N, Ns, U, J, l):
    return 0.5 * U * N ** 2 - (U + 2 * l * J) / (2 * (2 * l + 1)) * sum(x ** 2 for x in Ns)


U_, J_ = 8.0, 0.9                      # eV, NiO-like magnitudes for the d shell
nd = rng.uniform(0, 1, (2, 5))
N, Ns = nd.sum(), nd.sum(axis=1)
dud = 0.5 * (U_ - J_) * np.sum(nd - nd ** 2)
check(abs(E_int(nd, U_, J_) - E_fll(N, Ns, U_, J_) - dud) < 1e-10,
      "E_int - E_dc^FLL = Dudarev (U-J)/2 sum(n - n^2)")
nint = np.zeros((2, 5)); nint[0, :] = 1; nint[1, :3] = 1      # d8 high spin
check(abs(E_int(nint, U_, J_) - E_fll(8, [5, 3], U_, J_)) < 1e-12,
      "FLL double counting = exact E_int for integer occupations")
nav = np.array([[5 / 5] * 5, [3 / 5] * 5])
check(abs(E_int(nav, U_, J_) - E_amf(8, [5, 3], U_, J_, 2)) < 1e-10,
      "AMF double counting = E_int at uniform (orbital-averaged) occupations")
print(f"  d8 (5 up, 3 down), U = {U_}, J = {J_} eV:  E_FLL = {E_fll(8, [5, 3], U_, J_):.3f} eV,"
      f"  E_AMF = {E_amf(8, [5, 3], U_, J_, 2):.3f} eV")
print(f"  Dudarev penalty for the integer d8 state = {0.5 * (U_ - J_) * np.sum(nint - nint ** 2):.1f}"
      f" eV; for uniform occupations = {0.5 * (U_ - J_) * np.sum(nav - nav ** 2):.3f} eV")

# self-consistent DFT+U on a two-orbital square lattice (e_g-like), half filling of e_g
sq = lattices.square()
nks = 40
kq = sq.kgrid(nks)
eps_k = -2 * (np.cos(kq[:, 0]) + np.cos(kq[:, 1]))      # t = 1, orbital-diagonal
Qv = np.array([np.pi, np.pi])
eps_kQ = -2 * (np.cos(kq[:, 0] + np.pi) + np.cos(kq[:, 1] + np.pi))
T_u = 0.02


def dftu_scf(Ueff, afm=True, scheme="dudarev", U=None, J=None, nit=400):
    """Mean-field DFT+U on the checkerboard (2-site) cell, 2 orbitals x 2 spins.
    occupations n[site, sigma, m]; returns gap, moment."""
    n = np.full((2, 2, 2), 0.5)
    if afm:
        n[0, 0] += 0.3; n[0, 1] -= 0.3; n[1, 0] -= 0.3; n[1, 1] += 0.3
    mu = 0.0
    for it in range(nit):
        Vpot = np.zeros((2, 2, 2))
        for s_ in range(2):
            for sg in range(2):
                if scheme == "dudarev":
                    Vpot[s_, sg] = Ueff * (0.5 - n[s_, sg])
                else:                     # Kanamori density-density + FLL double counting
                    Up_ = U - 2 * J
                    nn = n[s_]
                    for m in range(2):
                        mo = 1 - m
                        Vpot[s_, sg, m] = (U * nn[1 - sg, m] + Up_ * nn[1 - sg, mo]
                                           + (Up_ - J) * nn[sg, mo])
                    Ubar, Jbar = (U + Up_) / 2, 2 * J
                    Ntot, Nsg = nn.sum(), nn[sg].sum()
                    Vpot[s_, sg] -= Ubar * (Ntot - 0.5) - Jbar * (Nsg - 0.5)
        if not afm:
            Vpot[:] = Vpot.mean(axis=(0, 1), keepdims=True)
        # Bloch matrix for each spin and orbital: 2x2 in sublattice (A, B), folded BZ via
        # the (k, k+Q) basis: H = [[eps_k + (VA+VB)/2, (VA-VB)/2], [(VA-VB)/2, eps_k+Q + ...]]
        evals, wts = [], []
        for sg in range(2):
            for m in range(2):
                VA, VB = Vpot[0, sg, m], Vpot[1, sg, m]
                a0, d0 = 0.5 * (VA + VB), 0.5 * (VA - VB)
                Hk = np.zeros((len(kq), 2, 2))
                Hk[:, 0, 0] = eps_k + a0; Hk[:, 1, 1] = eps_kQ + a0
                Hk[:, 0, 1] = Hk[:, 1, 0] = d0
                e, v = np.linalg.eigh(Hk)
                evals.append(e); wts.append(v)
        allE = np.concatenate([e.ravel() for e in evals])
        # (k, k+Q) basis over the full BZ double counts every state:
        # electrons per site = sum f / (2 N) = 2 (half-filled e_g)
        mu = brentq(lambda m_: fermi(allE - m_, T_u).sum() / len(kq) / 2 - 2.0, -30, 30)
        nnew = np.zeros_like(n)
        c = 0
        for sg in range(2):
            for m in range(2):
                e, v = evals[c], wts[c]; c += 1
                f = fermi(e - mu, T_u)
                tot = np.sum(f) / len(kq) / 2            # per site
                stag = np.sum(f * (2 * v[:, 0, :] * v[:, 1, :])) / len(kq) / 2
                nnew[0, sg, m] = tot + stag
                nnew[1, sg, m] = tot - stag
        if np.max(np.abs(nnew - n)) < 1e-9:
            n = nnew
            break
        n = 0.5 * n + 0.5 * nnew
    E_all = np.sort(allE)
    nocc = 4 * len(kq)          # 2 electrons/site, every state counted twice
    gap = E_all[nocc] - E_all[nocc - 1]
    mom = abs(n[0, 0].sum() - n[0, 1].sum())
    return gap, mom, n


Ueffs = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
gaps_afm, gaps_pm, moms, gaps_kan, gaps_naive = [], [], [], [], []
for Ue in Ueffs:
    g, m_, nn_ = dftu_scf(Ue, afm=True)
    gaps_afm.append(g); moms.append(m_)
    gaps_pm.append(dftu_scf(Ue, afm=False)[0])
    J_k = 0.1 * Ue
    # (i) consistent mapping U_eff = U_av - J_av = U - 3J for an e_g shell
    gaps_kan.append(dftu_scf(None, afm=True, scheme="kanamori", U=Ue + 3 * J_k, J=J_k)[0])
    # (ii) naive mapping U_eff = U - J
    gaps_naive.append(dftu_scf(None, afm=True, scheme="kanamori", U=Ue + J_k, J=J_k)[0])
for Ue, ga, gp, gk, gn, m_ in zip(Ueffs, gaps_afm, gaps_pm, gaps_kan, gaps_naive, moms):
    print(f"  U_eff = {Ue:4.1f} t: AFM gap Dudarev = {ga:6.3f} t (m = {m_:.3f}); PM gap = {gp:.3f};"
          f" Kanamori+FLL gap = {gk:6.3f} (U-3J = U_eff), {gn:6.3f} (U-J = U_eff)")
check(np.allclose(gaps_kan, gaps_afm, atol=1e-6),
      "Kanamori+FLL = Dudarev when U_eff = U_av - J_av and no orbital polarisation")
check(gaps_pm[-1] < 0.05, "paramagnetic DFT+U stays metallic (no gap without symmetry breaking)")
check(gaps_afm[-1] > 3.0,
      "AFM DFT+U opens a large gap at large U_eff")
check(all(np.diff(gaps_afm[1:]) > 0), "AFM gap grows monotonically with U_eff")
check(gaps_afm[0] < 0.05 and moms[0] < 1e-3, "U_eff = 0 limit: no moment, no gap")
check(all(abs(g - Ue * m_ / 2) < 1e-6 for g, Ue, m_ in zip(gaps_afm, Ueffs, moms)),
      "Hartree-Fock Neel gap = U_eff * m_orbital (exact on the zone-boundary k points)")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
nn_ = np.linspace(0, 1, 101)
ax[0].plot(nn_, 0.5 * (U_ - J_) * (nn_ - nn_ ** 2), label=r"$E_U$ per spin-orbital")
ax[0].plot(nn_, (U_ - J_) * (0.5 - nn_), label=r"$V_{m\sigma}=(U-J)(1/2-n)$")
ax[0].axhline(0, color="k", lw=0.5); ax[0].set_xlabel(r"$n_{m\sigma}$"); ax[0].legend()
ax[0].set_title(f"Dudarev functional, U-J = {U_ - J_:.1f} eV")
ax[1].plot(Ueffs, gaps_afm, "o-", label="AFM, Dudarev")
ax[1].plot(Ueffs, gaps_kan, "s--", label=r"AFM, Kanamori+FLL, $U-3J=U_{\rm eff}$")
ax[1].plot(Ueffs, gaps_naive, "d:", label=r"AFM, Kanamori+FLL, $U-J=U_{\rm eff}$")
ax[1].plot(Ueffs, gaps_pm, "^-", label="paramagnetic DFT+U")
ax[1].set_xlabel(r"$U_{\rm eff}/t$"); ax[1].set_ylabel("gap / t"); ax[1].legend(fontsize=8)
ax[1].set_title("two-orbital square lattice, half-filled $e_g$")
savefig(fig, 16, "dftu_toy")

print(f"\nLab 16 finished in {time.time() - T0:.1f} s")
