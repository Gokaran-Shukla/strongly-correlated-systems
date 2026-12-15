"""Lab 32 - Spectroscopy of correlated matter.

Part A  Simulated ARPES.  A kagome band dispersing through E_F is dressed by
        a model self-energy (impurity + Fermi-liquid omega^2 + an Einstein
        boson of energy Omega_0 that produces a kink).  Re Sigma is obtained
        from Im Sigma by Kramers-Kronig.  We generate a noisy, resolution-
        broadened ARPES image, then do what an experimentalist does: fit
        momentum distribution curves (MDCs) with Lorentzians and extract
        Re Sigma(omega) and Im Sigma(omega), and compare with the input.
Part B  Quasiparticle interference (QPI) on the kagome lattice from a single
        point impurity, with the exact T-matrix.  We check the T-matrix
        against brute-force diagonalisation of a supercell, then show the
        sublattice interference: at the two van Hove energies the Bloch
        states at the three M points have different sublattice content, so
        an impurity on one sublattice produces different QPI peaks.
Part C  Optical conductivity of a Hubbard ring (N = 8, half filling) by
        exact diagonalisation + Lanczos: regular part sigma_reg(omega),
        Drude weight from the f-sum rule, and the transfer of spectral weight
        from omega = 0 to omega ~ U as U grows.

Units: energies in units of the hopping t (Parts B, C) or in eV (Part A,
with t = 0.4 eV), hbar = e = a = 1 in Part C.  scslib sign convention
H = -t sum c^dag c with t > 0.
Run:  python3 code/labs/ch32_spectroscopy.py    (about 15 s)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import hilbert
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from scslib import lattices, fock, greens
from scslib.plotting import savefig, plt

T0 = time.time()
rng = np.random.default_rng(32)
kag = lattices.kagome()

# ===========================================================================
# Part A: simulated ARPES and self-energy extraction
# ===========================================================================
t_eV = 0.4                      # kagome hopping (eV), typical order for V d bands
mu = -2.5 * t_eV                # chemical potential inside the lowest band
lam_b, Om0 = 0.6, 0.040         # boson coupling and energy (eV)
Gam0, beta2, wc = 0.010, 0.8, 0.5   # impurity width (eV), FL coefficient (1/eV), cutoff
kT = 8.617e-5 * 20              # 20 K
res_E = 0.005                   # Gaussian energy resolution (sigma, eV)

# --- self-energy on a wide grid; Re Sigma by Kramers-Kronig ---------------
w_big = np.linspace(-100, 100, 2 ** 22)    # wide: the FL Lorentzian tail is long
dw = w_big[1] - w_big[0]


def im_sigma(w):
    """Im Sigma^R(omega) < 0: impurity + capped FL omega^2 + Einstein boson
    (flat electronic DOS, T = 0):  -pi lam Om0 / 2  for |omega| > Om0.
    The boson step is smoothed over 1 meV (finite mode width); a sharp step
    on a discrete grid gives a few-per-cent error in the KK transform."""
    fl = beta2 * w ** 2 / (1 + (w / wc) ** 2)
    step = 0.5 * (1 + np.tanh((np.abs(w) - Om0) / 0.002))
    boson = 0.5 * np.pi * lam_b * Om0 * step
    return -(Gam0 + fl + boson)


ims_big = im_sigma(w_big)
tail = ims_big[0]                         # constant tail gives no Re part
# Re Sigma(w) = (1/pi) P int Im Sigma(w')/(w'-w) dw'  =  - H[Im Sigma](w),
# with scipy's hilbert() returning x + i H[x], H[x](t) = (1/pi) P int x/(t-s).
res_big = -np.imag(hilbert(ims_big - tail))
re_sigma = lambda w: np.interp(w, w_big, res_big)

slope0 = (re_sigma(1e-3) - re_sigma(-1e-3)) / 2e-3
lam_tot = lam_b + beta2 * wc              # analytic: -dReSigma/dw at 0
print(f"Kramers-Kronig: -dReSigma/domega(0) = {-slope0:.4f}, analytic "
      f"lambda + beta*wc = {lam_tot:.4f}")
assert abs(-slope0 - lam_tot) / lam_tot < 0.02
print("check passed: KK slope matches 1 + lambda mass enhancement")

# --- bare band along Gamma -> K of the kagome lowest band ------------------
G = np.zeros(2)
K = np.array(kag.hs_points["K"])
kline = np.linspace(0, 1, 801)
ks = G + kline[:, None] * (K - G)
kabs = kline * np.linalg.norm(K)
eps = t_eV * kag.bands(ks / 1.0, 1.0)[:, 0] - mu     # measured from E_F
iF = np.argmin(np.abs(eps))
kF, vF = kabs[iF], np.gradient(eps, kabs)[iF]
print(f"bare band: k_F = {kF:.4f} 1/a, v_F = {vF:.4f} eV a")

# --- ARPES intensity --------------------------------------------------------
w = np.linspace(-0.30, 0.05, 351)
SR = re_sigma(w)[:, None]
SI = im_sigma(w)[:, None]
A = -SI / np.pi / ((w[:, None] - eps[None, :] - SR) ** 2 + SI ** 2)
I = A * greens.fermi(w, 1 / kT)[:, None]            # matrix element set to 1
# Gaussian energy resolution (convolution along omega)
gk = np.exp(-0.5 * ((w - w.mean()) / res_E) ** 2)
gk /= gk.sum()
I = np.apply_along_axis(lambda c: np.convolve(c, gk, mode="same"), 0, I)
I = I / I.max() * 2000                              # counts
I = rng.poisson(I + 5.0).astype(float)               # shot noise + background

# --- MDC fits ---------------------------------------------------------------


def lor(k, amp, k0, g, bg):
    return amp * g ** 2 / ((k - k0) ** 2 + g ** 2) + bg


w_fit, km, gk_fit = [], [], []
p0 = [I.max(), kF, 0.02, 5.0]
for n in np.where((w > -0.20) & (w < -4 * kT))[0][::-1]:
    # moving window centred on the previous peak (the band disperses)
    win = np.abs(kabs - p0[1]) < 0.25
    y = I[n, win]
    p, _ = curve_fit(lor, kabs[win], y, p0=p0, maxfev=10000)
    p0 = p
    w_fit.append(w[n]); km.append(p[1]); gk_fit.append(abs(p[2]))
w_fit, km, gk_fit = map(np.array, (w_fit, km, gk_fit))
eps_km = np.interp(km, kabs, eps)
vk_m = np.interp(km, kabs, np.gradient(eps, kabs))
ReS_ext = w_fit - eps_km            # omega - eps(k_m)
ImS_ext = -np.abs(vk_m) * gk_fit    # - |v| * HWHM
err_re = np.sqrt(np.mean((ReS_ext - re_sigma(w_fit)) ** 2))
err_im = np.sqrt(np.mean((ImS_ext - im_sigma(w_fit)) ** 2))
print(f"MDC extraction ({len(w_fit)} cuts): rms error Re Sigma = {1e3*err_re:.2f} meV, "
      f"Im Sigma = {1e3*err_im:.2f} meV (max |Re Sigma| = "
      f"{1e3*np.abs(re_sigma(w_fit)).max():.1f} meV)")
assert err_re < 0.15 * np.abs(re_sigma(w_fit)).max()
# renormalised velocity from the low-energy MDC dispersion
lo = (w_fit > -0.6 * Om0)
v_star = np.polyfit(km[lo], w_fit[lo], 1)[0]
print(f"low-energy velocity v* = {v_star:.4f} eV a;  v_F/v* = {vF/v_star:.3f}  "
      f"(expected 1 + lambda_tot = {1+lam_tot:.3f})")
assert abs(vF / v_star - (1 + lam_tot)) / (1 + lam_tot) < 0.12
print("check passed: MDC dispersion gives the mass enhancement 1 + lambda")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
ax[0].pcolormesh(kabs, w * 1e3, I, shading="auto", cmap="Blues")
ax[0].plot(kabs, eps * 1e3, "k--", lw=1, label="bare band")
ax[0].plot(km, w_fit * 1e3, "r.", ms=3, label="MDC peaks")
ax[0].set_xlim(kF - 0.6, kF + 0.25); ax[0].set_ylim(-200, 30)
ax[0].set_xlabel("k along $\\Gamma$K (1/a)"); ax[0].set_ylabel("E - E$_F$ (meV)")
ax[0].legend(loc="lower right", fontsize=9); ax[0].set_title("simulated ARPES")
ax[1].plot(w * 1e3, -re_sigma(w) * 1e3, "k-", label="input -Re$\\Sigma$")
ax[1].plot(w_fit * 1e3, -ReS_ext * 1e3, "r.", ms=4, label="MDC -Re$\\Sigma$")
ax[1].plot(w * 1e3, -im_sigma(w) * 1e3, "b-", label="input -Im$\\Sigma$")
ax[1].plot(w_fit * 1e3, -ImS_ext * 1e3, "c.", ms=4, label="MDC -Im$\\Sigma$")
ax[1].axvline(-Om0 * 1e3, color="gray", ls=":")
ax[1].set_xlim(-200, 0); ax[1].set_xlabel("$\\omega$ (meV)")
ax[1].set_ylabel("meV"); ax[1].legend(fontsize=8)
ax[1].set_title("self-energy from MDC fits")
for dk in (-0.06, -0.03, 0.0, 0.03):
    j = np.argmin(np.abs(kabs - (kF + dk)))
    ax[2].plot(w * 1e3, I[:, j] + 300 * (dk / 0.03 + 2), lw=1,
               label=f"k - k$_F$ = {dk:+.2f}")
ax[2].axvline(-Om0 * 1e3, color="gray", ls=":")
ax[2].set_xlim(-200, 40); ax[2].set_xlabel("$\\omega$ (meV)")
ax[2].set_ylabel("EDC counts (offset)"); ax[2].legend(fontsize=8)
ax[2].set_title("EDCs: peak-dip-hump near the kink")
savefig(fig, 32, "arpes_self_energy")

# ===========================================================================
# Part B: T-matrix QPI on the kagome lattice
# ===========================================================================
SH = kag.shells(1)[0]
HOPS = [(a, b, np.array(R) @ kag.A, -1.0) for a, b, R, d in SH]   # periodic gauge


def hk_grid(L):
    kk = kag.kgrid(L)
    H = np.zeros((len(kk), 3, 3), complex)
    for a, b, R, amp in HOPS:
        H[:, a, b] += amp * np.exp(1j * kk @ R)
    return kk, H


def real_space_G(L, z):
    """G_ab(R) on an L x L torus, R = n1 A1 + n2 A2; returns (L, L, 3, 3)."""
    _, H = hk_grid(L)
    Gk = np.linalg.inv(z * np.eye(3)[None] - H).reshape(L, L, 3, 3)
    # (1/Nk) sum_k e^{+i k.R} G(k): numpy ifft2 has the + sign and the 1/N
    return np.fft.ifft2(Gk, axes=(0, 1))


def tmatrix_ldos(L, z, V, i0):
    """delta rho_a(R) for an impurity V on sublattice i0 of cell 0."""
    GR = real_space_G(L, z)
    Tm = V / (1 - V * GR[0, 0, i0, i0])
    Gm = GR[(-np.arange(L))[:, None] % L, (-np.arange(L))[None, :] % L]   # G(-R)
    dG = GR[:, :, :, i0] * Tm * Gm[:, :, i0, :]          # G_{a i0}(R) T G_{i0 a}(-R)
    return -np.imag(dG) / np.pi                            # (L, L, 3)


V_imp, eta = 1.0, 0.05
# B.1 exact check against supercell diagonalisation (L = 8, 192 sites)
Lc = 8
cl = kag.cluster((Lc, Lc), t=1.0)
z0 = -1.5 + 1j * eta
H0 = cl["T"].astype(complex)
i_imp = cl["index"]((0, 0), 0)
H1 = H0.copy(); H1[i_imp, i_imp] += V_imp
I_N = np.eye(cl["N"])
d_exact = -np.imag(np.diag(np.linalg.inv(z0 * I_N - H1) - np.linalg.inv(z0 * I_N - H0))) / np.pi
d_T = tmatrix_ldos(Lc, z0, V_imp, 0)
d_T_sites = np.array([d_T[c[0], c[1], a] for c in
                      [(x, y) for x in range(Lc) for y in range(Lc)] for a in range(3)])
diff = np.abs(d_T_sites - d_exact).max()
print(f"\nT-matrix vs supercell ED (192 sites): max |difference| in delta LDOS = {diff:.2e}")
assert diff < 1e-10
print("check passed: T-matrix is exact for a single impurity")

# B.2 sublattice content of the van Hove states at M1, M2, M3
Ms = {"M1": kag.B[0] / 2, "M2": kag.B[1] / 2, "M3": (kag.B[0] - kag.B[1]) / 2}
print("\nsublattice weights |u_a|^2 (A, B, C) of the Bloch states at M:")
for nm, kM in Ms.items():
    e, v = np.linalg.eigh(kag.hk(kM, 1.0))
    print(f"  {nm}: E = -2t: {np.round(np.abs(v[:, 0])**2, 3)}   "
          f"E = 0: {np.round(np.abs(v[:, 1])**2, 3)}")

# B.3 QPI maps
L = 36
cells = np.array([(x, y) for x in range(L) for y in range(L)])
pos = (cells @ kag.A)[:, None, :] + kag.basis[None, :, :]     # (L^2, 3, 2)
# wrap positions to be centred on the impurity (minimum image)
fr = cells.astype(float); fr[fr > L / 2] -= L
pos = (fr @ kag.A)[:, None, :] + kag.basis[None, :, :]
P = pos.reshape(-1, 2)
nq = 101
qmax = 1.2 * np.linalg.norm(kag.B[0])
qx = np.linspace(-qmax, qmax, nq)
Q = np.array([(a, b) for b in qx for a in qx])


def qpi(drho):
    """|delta rho(q)| with atomic positions (sublattice form factors kept)."""
    d = drho.reshape(-1)
    out = np.zeros(len(Q), complex)
    for s in range(0, len(Q), 1500):
        out[s:s + 1500] = np.exp(-1j * Q[s:s + 1500] @ P.T) @ d
    return np.abs(out).reshape(nq, nq)


def peak_at(Imap, qv, r=0.25):
    QQ = Q.reshape(nq, nq, 2)
    m = np.linalg.norm(QQ - qv, axis=2) < r
    return Imap[m].max()


energies = {"lower vHs E = -2t": -2.0, "upper vHs E = 0": 0.0}
maps = {}
print("\nQPI peak heights |delta rho(q)| at q = M_j (impurity on sublattice A):")
for lab, E in energies.items():
    dr = tmatrix_ldos(L, E + 1j * eta, V_imp, 0)
    maps[lab] = (dr, qpi(dr))
    pk = {nm: peak_at(maps[lab][1], qv) for nm, qv in Ms.items()}
    ref = np.median(maps[lab][1])
    print(f"  {lab:18s}: " + ", ".join(f"{nm} {pk[nm]/ref:6.2f}" for nm in pk)
          + "  (in units of the median of the map)")
    maps[lab] = maps[lab] + (pk, ref)
pk_lo, ref_lo = maps["lower vHs E = -2t"][2], maps["lower vHs E = -2t"][3]
pk_up, ref_up = maps["upper vHs E = 0"][2], maps["upper vHs E = 0"][3]
# At E = -2t the A-site impurity connects M1 <-> M2 (both have A weight), q = M3
assert pk_lo["M3"] / ref_lo > 2 * max(pk_lo["M1"], pk_lo["M2"]) / ref_lo
print("check passed: at E = -2t the A impurity gives the q = M3 peak but not M1, M2")
assert pk_lo["M3"] / ref_lo > 2 * pk_up["M3"] / ref_up
print("check passed: at E = 0 (sublattice-pure vHs) the inter-M peaks are suppressed")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
dr = maps["lower vHs E = -2t"][0]
sc = ax[0].scatter(P[:, 0], P[:, 1], c=dr.reshape(-1), s=12, cmap="RdBu_r",
                   vmin=-0.02, vmax=0.02)
ax[0].set_xlim(-5, 5); ax[0].set_ylim(-5, 5); ax[0].set_aspect("equal")
fig.colorbar(sc, ax=ax[0], label="$\\delta\\rho$")
ax[0].set_title("real space, E = -2t, impurity on A")
for k, lab in enumerate(energies):
    Im = maps[lab][1]
    im = ax[k + 1].imshow(np.log10(Im + 1e-4), origin="lower",
                          extent=[-qmax, qmax, -qmax, qmax], cmap="inferno")
    for nm, qv in Ms.items():
        for sgn in (1, -1):
            ax[k + 1].plot(*(sgn * qv), "co", mfc="none", ms=10)
        ax[k + 1].annotate(nm, qv, color="c", xytext=(4, 4), textcoords="offset points")
    ax[k + 1].set_title(f"QPI log|$\\delta\\rho(q)$|, {lab}")
    ax[k + 1].set_xlabel("$q_x$"); ax[k + 1].set_ylabel("$q_y$")
savefig(fig, 32, "kagome_qpi")

# ===========================================================================
# Part C: optical conductivity of the Hubbard ring vs U
# ===========================================================================
N, t = 8, 1.0
Tm = np.zeros((N, N))
dx = np.zeros((N, N))
for j in range(N):
    i = (j + 1) % N
    s = -1.0 if i == 0 else 1.0          # antiperiodic boundary: closed shell
    Tm[i, j] = Tm[j, i] = -t * s
    dx[i, j], dx[j, i] = 1.0, -1.0        # x_i - x_j for the bond
Kop, basis = fock.hubbard_hamiltonian(Tm, 0.0, N // 2, N // 2)
# current J = -dH/dA with T_ij -> T_ij e^{i A (x_i - x_j)}:  J_ij = -i T_ij dx_ij
Jop, _ = fock.hubbard_hamiltonian(-1j * Tm * dx, 0.0, N // 2, N // 2, basis=basis)
st = basis.states
dbl = np.array([fock.popcount(int(s) & (int(s) >> N) & ((1 << N) - 1)) for s in st])
Dop = sp.diags(dbl.astype(float))
assert abs(spla.norm(Jop - Jop.getH())) < 1e-12
print(f"\nHubbard ring N = {N}, half filling, dim = {len(basis)}")

eps1 = np.sort(np.linalg.eigvalsh(Tm))
K_free = 2 * eps1[:N // 2].sum() / N
wgrid = np.linspace(0.01, 24, 1200)
eta_o = 0.15
rowsC, spectra = [], {}
for U in (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0):
    H = (Kop + U * Dop).tocsr()
    v0 = np.random.default_rng(320).standard_normal(H.shape[0])   # deterministic start
    E, V = spla.eigsh(H, k=2, which="SA", v0=v0, tol=1e-13)
    o = np.argsort(E); E, V = E[o], V[:, o]
    gs, E0 = V[:, 0], E[0]
    assert E[1] - E0 > 1e-6, "ground state must be non-degenerate"
    Kexp = np.real(np.vdot(gs, Kop @ gs)) / N
    phi = Jop @ gs
    # J|0> is orthogonal to |0> (current has zero expectation); remove the
    # numerical residue so Lanczos cannot produce a spurious pole at Omega = 0
    phi = phi - gs * np.vdot(gs, phi)
    # regular weight  (pi/N) sum_n |<n|J|0>|^2 / (E_n - E0)
    if np.linalg.norm(phi) < 1e-10:
        Wreg = 0.0
        sig = np.zeros_like(wgrid)
    else:
        # Lanczos from phi = J|0>; the eigenvalues/eigenvectors of the
        # tridiagonal matrix give the poles Omega_i and weights |<i|J|0>|^2
        # (Gauss quadrature of the current spectral function).
        nrm2, a_l, b_l = greens.lanczos_coefficients(H, phi, niter=250)
        Tri = np.diag(a_l) + np.diag(b_l, 1) + np.diag(b_l, -1)
        th, vv = np.linalg.eigh(Tri)
        Om, wts = th - E0, nrm2 * np.abs(vv[0]) ** 2
        # Lanczos loss of orthogonality can create "ghost" Ritz values at the
        # ground-state energy with negligible weight; drop them explicitly
        keep = Om > 1e-6
        assert wts[~keep].sum() < 1e-10 * nrm2
        Om, wts = Om[keep], wts[keep]
        Wreg = np.pi / N * np.sum(wts / Om)
        # cross-check with conjugate gradient on (H - E0) x = phi (phi is
        # orthogonal to the ground state so the system is solvable)
        A_op = spla.LinearOperator(H.shape, matvec=lambda x: H @ x - E0 * x,
                                   dtype=complex)
        x, info = spla.cg(A_op, phi, rtol=1e-12, maxiter=5000)
        Wcg = np.pi / N * np.real(np.vdot(phi, x))
        assert abs(Wreg - Wcg) < 1e-6 * max(1, abs(Wcg))
        # sigma_reg(w) = (pi/N) sum_i |J_i0|^2 / Omega_i  delta_eta(w - Omega_i)
        sig = np.pi / N * (greens.lorentzian(wgrid[:, None], Om[None, :], eta_o)
                           * (wts / Om)[None, :]).sum(1)
    total = -np.pi * Kexp / 2           # f-sum:  int_0^inf Re sigma = (pi/2) <-K>/N
    D = (total - Wreg) / np.pi          # Re sigma = 2 pi D delta(omega) + sigma_reg
    rowsC.append((U, -Kexp, Wreg, total, D))
    spectra[U] = sig
rowsC = np.array(rowsC)
print("   U    -<K>/N   W_reg     W_total   D (Drude)   D/D(U=0)")
for r in rowsC:
    print(f"{r[0]:5.1f}  {r[1]:7.4f}  {r[2]:8.5f}  {r[3]:8.5f}  {r[4]:9.5f}  {r[4]/rowsC[0,4]:7.4f}")

assert abs(rowsC[0, 1] + K_free) < 1e-10 and rowsC[0, 2] < 1e-10
print("check passed: U = 0 has no regular weight and -<K>/N equals the free value "
      f"{-K_free:.4f}")
assert np.all(np.diff(rowsC[:, 1]) < 0)
print("check passed: kinetic energy (total weight) decreases monotonically with U")
# large-U check: -<K>/N -> (8 t^2/U)(1/4 - e_H), e_H = Heisenberg energy per site
bonds = [(j, (j + 1) % N) for j in range(N)]
Hh, _ = fock.heisenberg_hamiltonian(bonds, N, J=1.0, nup=N // 2)
eH = greens.ground_state(Hh)[0][0] / N
for U in (12.0, 16.0):
    pred = 8 / U * (0.25 - eH)
    ed = rowsC[rowsC[:, 0] == U, 1][0]
    print(f"U = {U:4.1f}: -<K>/N = {ed:.4f}, t-J prediction 8(1/4 - e_H)/U = {pred:.4f}"
          f"  (e_H = {eH:.4f})")
assert abs(ed - pred) / pred < 0.1
print("check passed: strong-coupling limit of the kinetic energy")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for U in (2.0, 4.0, 8.0, 12.0, 16.0):
    ax[0].plot(wgrid, spectra[U], label=f"U = {U:g}")
ax[0].set_xlabel("$\\omega / t$"); ax[0].set_ylabel("$\\sigma_{reg}(\\omega)$")
ax[0].set_title("regular optical conductivity, N = 8 ring")
ax[0].legend(fontsize=9)
ax[1].plot(rowsC[:, 0], rowsC[:, 3], "ko-", label="total = $(\\pi/2)\\langle -K\\rangle/N$")
ax[1].plot(rowsC[:, 0], np.pi * rowsC[:, 4], "s-", label="Drude $\\pi D$")
ax[1].plot(rowsC[:, 0], rowsC[:, 2], "^-", label="regular (finite $\\omega$)")
ax[1].set_xlabel("U / t"); ax[1].set_ylabel("integrated weight")
ax[1].legend(fontsize=9); ax[1].set_title("spectral-weight transfer")
savefig(fig, 32, "optical_weight_ed")

print(f"\nall checks passed; runtime {time.time()-T0:.1f} s")
