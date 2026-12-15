"""Lab 05 -- Second-order self-energy of the Hubbard model: Fermi-liquid signatures.

Run from the repository root:

    python3 code/labs/ch05_fermi_liquid.py

What it does
------------
Computes the exact second-order (in U) self-energy of the 2D Hubbard model at
T = 0 on the real frequency axis, for every momentum of an L x L lattice:

    Im Sigma(k, w) = -pi U^2 (1/N^2) sum_{k1,k2,k3} delta_{k1+k2-k3, k}
        [ (1-f1)(1-f2) f3 + f1 f2 (1-f3) ] delta(w - xi1 - xi2 + xi3)

using the real-space trick: the momentum constraint becomes a product in r,
the energy constraint a convolution in frequency,

    Gamma^>(r, w) = int A^>(r, v1) A^>(r, v2) A^<(-r, v3) delta(w - v1 - v2 + v3),

with A^>(r, v) = (1/N) sum_k e^{ik.r} (1 - f_k) delta(v - xi_k), etc.
Every delta function is broadened by a narrow Gaussian.

Then:
  * Im Sigma <= 0, and the exact moment  -(1/pi) int Im Sigma dw = U^2 n(1-n),
  * Im Sigma(k_F, w) ~ -b w^2 near w = 0 (phase-space argument), and the local
    part compared with the constant-DOS formula b_loc = (pi/2) U^2 rho0^3,
  * Re Sigma by Kramers-Kronig, quasiparticle residue Z = 1/(1 - dReSigma/dw),
    and a Matsubara estimate of Z from Sigma(i w_0),
  * the same for the three-band kagome Hubbard model (sublattice-matrix
    self-energy), projected onto the band that crosses E_F; Z varies along
    the Fermi surface because the sublattice content of the k_F states does.

Conventions: H = -t sum c^dag c + U sum n_up n_dn, t = 1, hbar = 1, T = 0.
The Hartree shift U n is absorbed into the chemical potential.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402

from scslib import lattices  # noqa: E402
from scslib.plotting import savefig, bandplot, plt  # noqa: E402

T0 = time.time()
U = 2.0          # Hubbard U in units of t
DNU = 0.02       # frequency grid spacing
SIG = 0.05       # Gaussian broadening of each delta function


def gaussian_weights(xi, grid, sig=SIG):
    """Rows: normalised Gaussians g(v - xi_k) on the frequency grid (density per unit v)."""
    w = np.exp(-0.5 * ((grid[None, :] - xi[:, None]) / sig) ** 2)
    return w / (np.sqrt(2 * np.pi) * sig)


def triple_convolution(Ag, Al, Al_minus_r, nnu):
    """Gamma^>(w) = (A^> * A^> * A^<(-v))(w) and Gamma^< along the last axis.

    Ag, Al: arrays (..., nnu) on the grid v = -W..W.  Al_minus_r is A^<(-r)
    (equal to Al for inversion-symmetric lattices).  Output grid: w = -3W..3W."""
    nfft = 1
    while nfft < 3 * nnu:
        nfft *= 2
    Fg = np.fft.rfft(Ag, nfft)
    Fl = np.fft.rfft(Al, nfft)
    Fl_rev = np.fft.rfft(Al_minus_r[..., ::-1], nfft)       # A^<(-r, -v)
    Fg_rev = np.fft.rfft(Ag[..., ::-1], nfft)               # A^>(-r, -v) (same symmetry)
    gam_gt = np.fft.irfft(Fg * Fg * Fl_rev, nfft)[..., : 3 * nnu - 2] * DNU ** 2
    gam_lt = np.fft.irfft(Fl * Fl * Fg_rev, nfft)[..., : 3 * nnu - 2] * DNU ** 2
    return gam_gt, gam_lt


def kramers_kronig(im, dw):
    """Re f(w_i) = (1/pi) sum_{j != i} Im f(w_j) dw / (w_j - w_i)  (discrete PV)."""
    n = len(im)
    x = np.arange(-n + 1, n) * dw
    ker = np.zeros_like(x)
    ker[x != 0] = 1.0 / x[x != 0]
    return -fftconvolve(im, ker, mode="same") * dw / np.pi


def z_from_kk(w, im):
    re = kramers_kronig(im, w[1] - w[0])
    i0 = np.argmin(np.abs(w))
    slope = (re[i0 + 1] - re[i0 - 1]) / (2 * (w[1] - w[0]))
    return re, slope, 1.0 / (1.0 - slope)


def z_matsubara(w, im, w0):
    """Z from the first Matsubara frequency w0 = pi T:  Sigma(i w0) from the
    spectral representation, Z ~ 1 / (1 - Im Sigma(i w0) / w0)."""
    rho = -im / np.pi
    im_iw = -w0 * np.trapezoid(rho / (w0 ** 2 + w ** 2), w)
    return 1.0 / (1.0 - im_iw / w0)


def fit_w2(w, im, wmax=0.3):
    """Fit Im Sigma = a - b w^2 + c w^3 on |w| < wmax (the cubic term absorbs
    particle-hole asymmetry); return a, b, c and R^2 of the fit."""
    sel = np.abs(w) < wmax
    A = np.vstack([np.ones(sel.sum()), -w[sel] ** 2, w[sel] ** 3]).T
    coef, *_ = np.linalg.lstsq(A, im[sel], rcond=None)
    fit = A @ coef
    r2 = 1 - np.sum((im[sel] - fit) ** 2) / np.sum((im[sel] - im[sel].mean()) ** 2)
    return coef[0], coef[1], coef[2], r2


# =====================================================================
# 1. Square lattice
# =====================================================================
print("=" * 70)
print(f"1. Square-lattice Hubbard model, second order in U = {U} t, T = 0")
print("=" * 70)
L = 96
mu = -1.0
kx = 2 * np.pi * np.arange(L) / L
KX, KY = np.meshgrid(kx, kx, indexing="ij")
xi = (-2 * (np.cos(KX) + np.cos(KY)) - mu).ravel()
occ = (xi < 0).astype(float)
n_sigma = occ.mean()
print(f"L = {L}, mu = {mu}: n_sigma = {n_sigma:.4f} (total density n = {2*n_sigma:.4f})")

M = int(np.ceil((np.abs(xi).max() + 6 * SIG) / DNU))
nu = np.arange(-M, M + 1) * DNU
nnu = len(nu)
g = gaussian_weights(xi, nu)                         # (N, nnu)
Ag_k = ((1 - occ)[:, None] * g).reshape(L, L, nnu)
Al_k = (occ[:, None] * g).reshape(L, L, nnu)
rho0 = gaussian_weights(xi, np.array([0.0])).mean()  # DOS at E_F per spin per site (broadened)
# A(r, v) = (1/N) sum_k e^{ik.r} A(k, v): inverse FFT over the k axes (real by inversion symmetry)
Ag_r = np.fft.ifft2(Ag_k, axes=(0, 1)).real
Al_r = np.fft.ifft2(Al_k, axes=(0, 1)).real
del Ag_k, Al_k, g
gam_gt, gam_lt = triple_convolution(Ag_r, Al_r, Al_r, nnu)
w = np.arange(-3 * M, 3 * M + 1) * DNU
win = np.abs(w) <= 4.0
# back to momentum space: Gamma(k, w) = sum_r e^{-ik.r} Gamma(r, w)
gam_k = np.fft.fft2(gam_gt[..., win] + gam_lt[..., win], axes=(0, 1)).real
imS_full_loc = -np.pi * U ** 2 * (gam_gt[0, 0] + gam_lt[0, 0])        # local Sigma, all w
imS = -np.pi * U ** 2 * gam_k                                         # (L, L, nw)
wv = w[win]
del Ag_r, Al_r

print(f"max Im Sigma over all k, w = {imS.max():.2e}  (must be <= 0 up to round-off)")
assert np.all(imS < 1e-8)
# moment sum rule, using the full frequency range of the local part and all k
mom_loc = -np.trapezoid(imS_full_loc, w) / np.pi
gk_all = np.fft.fft2(gam_gt + gam_lt, axes=(0, 1)).real
mom_k = np.pi * U ** 2 * gk_all.sum(axis=-1) * DNU / np.pi
del gk_all, gam_gt, gam_lt
exact = U ** 2 * n_sigma * (1 - n_sigma)
print(f"moment -(1/pi) int Im Sigma dw: local = {mom_loc:.6f}, over all k: "
      f"min {mom_k.min():.6f} max {mom_k.max():.6f};  exact U^2 n(1-n) = {exact:.6f}")
assert abs(mom_loc - exact) / exact < 1e-3
assert np.all(np.abs(mom_k - exact) / exact < 1e-3)
print("check passed: Im Sigma <= 0 and the second-moment sum rule U^2 n(1-n) holds at every k")

# Fermi-surface points along the diagonal (nodal) and along k_y = 0 (antinodal)
diag = np.array([xi.reshape(L, L)[i, i] for i in range(L // 2)])
i_d = np.argmin(np.abs(diag))
ax_ = xi.reshape(L, L)[: L // 2, 0]
i_a = np.argmin(np.abs(ax_))
kpts = {"diagonal k_F": (i_d, i_d), "axis k_F": (i_a, 0)}
res_sq = {}
for name, (i, j) in kpts.items():
    im = imS[i, j]
    a, b, c3, r2 = fit_w2(wv, im)
    re, slope, Z = z_from_kk(wv, im)
    Zm = z_matsubara(wv, im, np.pi * 0.02)
    res_sq[name] = (im, re, Z)
    print(f"{name}: k = ({kx[i]:.3f}, {kx[j]:.3f}), xi_k = {xi.reshape(L, L)[i, j]:+.4f}")
    print(f"   Im Sigma = a - b w^2 + c w^3 fit on |w|<0.3:  a = {a:.2e}, b = {b:.4f}, c = {c3:.4f},"
          f" R^2 = {r2:.5f}")
    print(f"   dRe Sigma/dw = {slope:.4f}  ->  Z = {Z:.4f};  Matsubara (w0 = pi*0.02) Z = {Zm:.4f}")
    assert r2 > 0.99 and abs(a) < 0.05 * b * 0.3 ** 2 + 2e-3
    assert 0.7 < Z < 1.0 and abs(Zm - Z) < 0.03
print("check passed: Im Sigma(k_F, w) ~ -b w^2 near the Fermi level; 0 < Z < 1")

# local self-energy vs the constant-DOS phase-space formula
a_l, b_l, c_l, r2_l = fit_w2(w, imS_full_loc, 0.2)
b_th = 0.5 * np.pi * U ** 2 * rho0 ** 3
print(f"local Sigma: b_loc = {b_l:.4f};  constant-DOS formula (pi/2) U^2 rho0^3 = {b_th:.4f}"
      f"  (rho0 = {rho0:.4f})")
assert abs(b_l - b_th) / b_th < 0.15
print("check passed: local w^2 coefficient matches the phase-space estimate")

# ratio test: Im Sigma(2w)/Im Sigma(w) -> 4
im_d = res_sq["diagonal k_F"][0]
i0 = np.argmin(np.abs(wv))
for wt in [0.1, 0.2]:
    j1 = i0 + int(round(wt / DNU))
    j2 = i0 + int(round(2 * wt / DNU))
    print(f"   Im Sigma(2w)/Im Sigma(w) at w = {wt}: {(im_d[j2] - im_d[i0]) / (im_d[j1] - im_d[i0]):.3f}"
          "  (4 for pure w^2)")

# Z over the whole Fermi surface (cells with |xi| small)
fs = np.argwhere(np.abs(xi.reshape(L, L)) < 0.06)
Zfs = np.array([z_from_kk(wv, imS[i, j])[2] for i, j in fs])
ang = np.degrees(np.arctan2(np.where(kx[fs[:, 1]] > np.pi, kx[fs[:, 1]] - 2 * np.pi, kx[fs[:, 1]]),
                            np.where(kx[fs[:, 0]] > np.pi, kx[fs[:, 0]] - 2 * np.pi, kx[fs[:, 0]])))
print(f"Z on the Fermi surface ({len(Zfs)} k points): min {Zfs.min():.4f}, max {Zfs.max():.4f}")

# ---------------------------------------------------------------- figure 1
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
for name, sty in zip(kpts, ["C0", "C3"]):
    im, re, Z = res_sq[name]
    ax[0, 0].plot(wv, im, sty, label=f"Im $\\Sigma$, {name}")
    ax[0, 0].plot(wv, re - re[i0], sty + "--", label=f"Re $\\Sigma-$Re$\\Sigma(0)$, Z={Z:.3f}")
ax[0, 0].set_xlabel(r"$\omega/t$")
ax[0, 0].set_ylabel(r"$\Sigma(k_F,\omega)/t$")
ax[0, 0].legend(fontsize=7)
ax[0, 0].set_title(f"square, U={U}t, n={2*n_sigma:.3f}: second-order $\\Sigma$")
ax[0, 1].plot(wv ** 2 * np.sign(wv), -im_d, "C0.", ms=3, label=r"$-$Im$\Sigma(k_F,\omega)$ diagonal")
a_d, b_d, c_d, _ = fit_w2(wv, im_d)
ww = np.linspace(-0.3, 0.3, 50)
ax[0, 1].plot(ww ** 2 * np.sign(ww), -(a_d - b_d * ww ** 2 + c_d * ww ** 3), "k-",
             label=rf"$a+b\omega^2-c\omega^3$, $b={b_d:.3f}$")
ax[0, 1].set_xlim(-0.2, 0.2)
ax[0, 1].set_ylim(0, 1.3 * b_d * 0.2 + 0.01)
ax[0, 1].set_xlabel(r"sign$(\omega)\,\omega^2$")
ax[0, 1].legend(fontsize=8)
ax[0, 1].set_title(r"Fermi-liquid $\omega^2$ law")
sc = ax[1, 0].scatter(ang, Zfs, c=ang, cmap="viridis", s=8)
ax[1, 0].set_xlabel("Fermi-surface angle (deg)")
ax[1, 0].set_ylabel("Z")
ax[1, 0].set_title("quasiparticle residue around the Fermi surface")
# spectral function at the diagonal k_F, with Sigma(k_F, 0) absorbed in mu
im, re, Z = res_sq["diagonal k_F"]
A = -np.imag(1.0 / (wv - (re - re[i0]) - 1j * (im - 1e-3))) / np.pi
ax[1, 1].plot(wv, A, "C0", label=r"$A(k_F,\omega)$")
ax[1, 1].set_xlim(-3, 3)
ax[1, 1].set_yscale("log")
ax[1, 1].set_ylim(1e-3, 1e3)
ax[1, 1].set_xlabel(r"$\omega/t$")
ax[1, 1].set_title(f"quasiparticle peak (weight Z={Z:.3f}) + incoherent tails")
savefig(fig, 5, "sigma2_square")

# =====================================================================
# 2. Kagome lattice (three sublattices)
# =====================================================================
print()
print("=" * 70)
print(f"2. Kagome Hubbard model, second order in U = {U} t (sublattice-matrix Sigma)")
print("=" * 70)
kag = lattices.kagome()
Lk = 60
muk = -0.25                        # E_F between the Dirac point (-t) and the p-type vHs (0)
# periodic-gauge Bloch Hamiltonian H_ab(k) = -t sum_R e^{i k.R}  (R = cell vector of the bond)
fr = np.array([[i / Lk, j / Lk] for i in range(Lk) for j in range(Lk)])
kk = fr @ kag.B
Hk = np.zeros((len(kk), 3, 3), complex)
for a, b, R, d in kag.shells(1)[0]:
    Hk[:, a, b] += -np.exp(1j * kk @ (np.array(R) @ kag.A))
Ek, Uk = np.linalg.eigh(Hk)
xik = Ek - muk
occk = (xik < 0).astype(float)
nk = len(kk)
n_sub = np.einsum("kan,kn->a", np.abs(Uk) ** 2, occk) / nk     # density per sublattice per spin
print(f"L = {Lk}, mu = {muk}: n_sigma per site = {occk.sum() / (3 * nk):.4f}, per sublattice = {np.round(n_sub, 4)}")
Mk = int(np.ceil((np.abs(xik).max() + 6 * SIG) / DNU))
nuk = np.arange(-Mk, Mk + 1) * DNU
nnk = len(nuk)
gk_ = gaussian_weights(xik.ravel(), nuk).reshape(nk, 3, nnk)
wk = np.arange(-3 * Mk, 3 * Mk + 1) * DNU
wink = np.abs(wk) <= 3.0
# "Im Sigma_ab(k, w)": the anti-Hermitian part (Sigma^R - Sigma^A)/(2i), a Hermitian 3x3 matrix
Sig = np.zeros((Lk, Lk, 3, 3, wink.sum()), complex)
mom = np.zeros((3, 3))                            # moments of the local (R = 0) part
A_r = {}
for a in range(3):
    for b in range(3):
        # A^{>,<}_ab(R, v) = (1/N) sum_k e^{ik.R} sum_n U_an U*_bn [1-f | f] g(v - xi_n)
        wab = (Uk[:, a, :] * Uk[:, b, :].conj())[:, :, None] * gk_
        Ag = np.einsum("knv,kn->kv", wab, 1 - occk).reshape(Lk, Lk, nnk)
        Al = np.einsum("knv,kn->kv", wab, occk).reshape(Lk, Lk, nnk)
        A_r[(a, b)] = (np.fft.ifft2(Ag, axes=(0, 1)), np.fft.ifft2(Al, axes=(0, 1)))
for (a, b), (Ag_ab, Al_ab) in A_r.items():
    assert np.abs(Ag_ab.imag).max() < 1e-9 * np.abs(Ag_ab).max() + 1e-12
    Agr, Alr = Ag_ab.real, Al_ab.real
    # A^<_ba(-R): transpose of sublattices and R -> -R
    Al_ba = A_r[(b, a)][1].real
    Al_ba_m = np.roll(Al_ba[::-1, ::-1], 1, axis=(0, 1))       # index -R mod L
    Ag_ba_m = np.roll(A_r[(b, a)][0].real[::-1, ::-1], 1, axis=(0, 1))
    nfft = 1
    while nfft < 3 * nnk:
        nfft *= 2
    Fg = np.fft.rfft(Agr, nfft)
    Fl = np.fft.rfft(Alr, nfft)
    gg = np.fft.irfft(Fg * Fg * np.fft.rfft(Al_ba_m[..., ::-1], nfft), nfft)[..., : 3 * nnk - 2]
    ll = np.fft.irfft(Fl * Fl * np.fft.rfft(Ag_ba_m[..., ::-1], nfft), nfft)[..., : 3 * nnk - 2]
    gam = (gg + ll) * DNU ** 2
    mom[a, b] = U ** 2 * gam[0, 0].sum() * DNU           # -(1/pi) int Im Sigma_ab(R=0) dw
    # Sigma_ab(k) = sum_R e^{-ik.R} Sigma_ab(R)
    Sig[:, :, a, b] = -np.pi * U ** 2 * np.fft.fft2(gam[..., wink], axes=(0, 1))
del A_r
wvk = wk[wink]
print("moment -(1/pi) int Im Sigma_ab(R=0, w) dw (local part, all frequencies):")
print(np.round(mom, 5))
exact_k = U ** 2 * n_sub * (1 - n_sub)
print(f"exact diagonal U^2 n_a(1-n_a) = {np.round(exact_k, 5)}")
assert np.allclose(np.diag(mom), exact_k, rtol=1e-3)
assert np.abs(mom - np.diag(np.diag(mom))).max() < 1e-3 * exact_k.max()
print("check passed: kagome moment sum rule (diagonal U^2 n_a(1-n_a), off-diagonal 0)")

# project onto the band crossing E_F (band index 1) at Fermi-surface points
band = 1
fsk = np.argwhere(np.abs(xik[:, band]) < 0.07)
Zk, wts, ims = [], [], []
i0k = np.argmin(np.abs(wvk))
for (ik,) in fsk:
    i, j = divmod(ik, Lk)
    u = Uk[ik, :, band]
    im_n = np.einsum("a,abw,b->w", u.conj(), Sig[i, j], u).real
    _, _, Zn = z_from_kk(wvk, im_n)
    ims.append(im_n)
    Zk.append(Zn)
    wts.append(np.abs(u) ** 2)
Zk, wts = np.array(Zk), np.array(wts)
ex_im = ims[0]
fs_im = np.mean(ims, axis=0)                     # Fermi-surface average (less finite-size noise)
a_k, b_k, c_k, r2_k = fit_w2(wvk, ex_im, 0.25)
a_f, b_f, c_f, r2_f = fit_w2(wvk, fs_im, 0.25)
print(f"kagome band-projected Im Sigma, single k_F point: a = {a_k:.2e}, b = {b_k:.4f}, c = {c_k:.4f}, R^2 = {r2_k:.5f}")
print(f"kagome band-projected Im Sigma, FS average      : a = {a_f:.2e}, b = {b_f:.4f}, c = {c_f:.4f}, R^2 = {r2_f:.5f}")
assert r2_f > 0.99
print(f"Z on the kagome Fermi surface ({len(Zk)} points): min {Zk.min():.4f}, max {Zk.max():.4f}")
corr = np.corrcoef(Zk, np.max(wts, axis=1))[0, 1]
print(f"correlation between Z(k_F) and sublattice purity max_a |u_a|^2: {corr:+.3f}")
assert np.all((Zk > 0.6) & (Zk < 1.0))
print("check passed: kagome Im Sigma ~ w^2 at k_F and 0 < Z < 1 along the Fermi surface")

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ksb, xsb, tkb, tlb = kag.kpath(["G", "K", "M", "G"], n=80)
bandplot(ax[0], xsb, kag.bands(ksb), tkb, tlb, color="k")
ax[0].axhline(muk, color="C3", ls="--", label=rf"$\mu={muk}t$")
ax[0].legend()
ax[0].set_title("kagome bands")
ax[1].plot(wvk, ex_im, "C0", lw=0.8, label=r"Im $\Sigma_{nn}(k_F,\omega)$, one $k_F$")
ax[1].plot(wvk, fs_im, "k", lw=1.2, label="Im $\\Sigma_{nn}$, FS average")
re_k, _, Zex = z_from_kk(wvk, ex_im)
ax[1].plot(wvk, re_k - re_k[i0k], "C3--", label=rf"Re $\Sigma$ (KK), Z={Zex:.3f}")
ax[1].set_xlabel(r"$\omega/t$")
ax[1].legend(fontsize=8)
ax[1].set_title(f"kagome, U={U}t, band-projected")
ax[2].plot(np.max(wts, axis=1), Zk, "C0o", ms=4)
ax[2].set_xlabel(r"sublattice purity $\max_a |u_a(k_F)|^2$")
ax[2].set_ylabel("Z")
ax[2].set_title(f"Z on the kagome Fermi surface (corr = {corr:+.2f})")
savefig(fig, 5, "sigma2_kagome")

print(f"\nall checks passed; runtime {time.time() - T0:.1f} s")
