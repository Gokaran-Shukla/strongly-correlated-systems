"""Lab 14 - Dynamical mean-field theory: IPT and ED solvers.

What this script does
---------------------
A. Matsubara-axis DMFT with the iterated-perturbation-theory (IPT) solver for
   the half-filled Hubbard model on the Bethe lattice (half-bandwidth D = 1,
   hopping t = D/2, self-consistency Delta(iw) = t^2 G(iw)).  It sweeps U up
   (starting from the metal) and down (starting from the insulator) at low T
   and shows the coexistence (hysteresis) region U_c1 < U < U_c2.
B. Real-frequency IPT at T = 0: spectral functions with the quasiparticle
   peak and the Hubbard bands; checks the sum rule and the pinning of A(0).
C. DMFT with an exact-diagonalisation (ED) solver: impurity + N_b = 4 bath
   sites, finite-temperature Lehmann representation, bath fitted on the
   Matsubara axis.  Compared with IPT.
D. ED-DMFT for the kagome lattice (t = 1, flat band at +2t) at half filling,
   using the exact kagome DOS in the self-consistency.

Units: Bethe lattice energies in units of D; kagome in units of t.
hbar = k_B = 1.  Run:  python3 code/labs/ch14_dmft.py
"""
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import minimize
from scipy.signal import fftconvolve, hilbert

from scslib import lattices, greens
from scslib.plotting import savefig, plt

t0 = time.time()
D = 1.0
tb = D / 2                       # Bethe hopping, Delta = tb^2 G

# ============================================================================
# Fourier transforms on the Matsubara axis
# ============================================================================


class Matsubara:
    """Fermionic Matsubara grid iw_n (n = 0..Nw-1) and imaginary-time grid
    tau_j = j beta/Nt (j = 0..Nt).  Transforms use only n >= 0 (G(-iw) = G(iw)*)."""

    def __init__(self, beta, Nw, Nt):
        self.beta, self.Nw, self.Nt = beta, Nw, Nt
        self.w = greens.matsubara(beta, Nw)
        self.iw = 1j * self.w
        self.tau = np.linspace(0, beta, Nt + 1)
        ph = np.outer(self.tau, self.w)
        self.cos, self.sin = np.cos(ph), np.sin(ph)              # (Nt+1, Nw)
        # Filon (piecewise-linear) weights for  int_0^beta e^{iw tau} f(tau)
        h = beta / Nt
        th = self.w * h
        self.h = h
        self.W = 2 * (1 - np.cos(th)) / th ** 2
        self.A0 = 1j / th - (np.exp(1j * th) - 1) / th ** 2
        self.E = np.exp(1j * ph).T                                # (Nw, Nt+1)

    def to_tau(self, G, c1=1.0):
        """G(tau) = (1/beta) sum_n e^{-iw tau} G(iw), with the 1/(iw) tail
        handled analytically: FT[c1/(iw)] = -c1/2 for 0 < tau < beta."""
        R = G - c1 / self.iw
        return (2 / self.beta) * (self.cos @ R.real + self.sin @ R.imag) - c1 / 2

    def to_iw(self, F):
        """F(iw_n) = int_0^beta e^{iw_n tau} F(tau) d tau (exact for linear F)."""
        inner = self.E[:, 1:-1] @ F[1:-1]
        # e^{i w_n beta} = -1 for fermions
        return self.h * (self.W * inner + self.A0 * F[0] - np.conj(self.A0) * F[-1])


def bethe_G0(iw):
    """Non-interacting Bethe-lattice G(iw) = 2/D^2 (z - sqrt(z^2 - D^2)), Im<0 for w>0."""
    z = iw
    return 2 / D ** 2 * (z - np.sqrt(z - D) * np.sqrt(z + D))


# --- check the transforms on a single level  G = 1/(iw - e) -----------------
mt = Matsubara(beta=50.0, Nw=512, Nt=2048)
e = 0.3
Gl = 1 / (mt.iw - e)
Gtau_exact = -np.exp(-e * mt.tau) / (1 + np.exp(-mt.beta * e))
err1 = np.max(np.abs(mt.to_tau(Gl)[1:-1] - Gtau_exact[1:-1]))
err2 = np.max(np.abs(mt.to_iw(Gtau_exact)[:100] - Gl[:100]))
print("FT checks (single level e = 0.3, beta = 50): max|G(tau) err| = %.1e, "
      "max|G(iw) err| = %.1e" % (err1, err2))
assert err1 < 2e-3 and err2 < 2e-3
print("check passed: Matsubara <-> imaginary-time transforms")

# ============================================================================
# A. IPT on the Matsubara axis
# ============================================================================


def ipt_matsubara(U, mt, G_init, mix=0.5, tol=1e-7, maxit=3000):
    """Half-filled IPT: Sigma(tau) = U^2 G0(tau)^3 (Hartree U/2 cancels mu = U/2).
    Returns G, Sigma and the number of iterations."""
    G = G_init.copy()
    for it in range(maxit):
        G0 = 1 / (mt.iw - tb ** 2 * G)               # cavity (Weiss) function
        G0t = mt.to_tau(G0)
        Sig = mt.to_iw(U ** 2 * G0t ** 3)
        Sig = 1j * Sig.imag                          # p-h symmetry: Re Sigma = 0
        Gnew = 1 / (1 / G0 - Sig)
        diff = np.max(np.abs(Gnew - G))
        G = mix * Gnew + (1 - mix) * G
        if diff < tol:
            break
    return G, Sig, it


def Z_of(Sig, mt):
    return 1 / (1 - Sig[0].imag / mt.w[0])


def docc(U, G, Sig, mt):
    """<n_up n_dn> = 1/4 + (1/U) T sum_n Sigma~(iw) G(iw) (Galitskii-Migdal)."""
    return 0.25 + (2 / mt.beta) * np.sum((Sig * G).real) / U


beta = 100.0
ms = Matsubara(beta=beta, Nw=600, Nt=2400)
G_metal = bethe_G0(ms.iw)
G_ins = 1 / (ms.iw - 1.0 / ms.iw)        # atomic-like start (U^2/4 = 1)

# U -> 0 check: IPT self-energy vanishes, G = semicircle G
Gt, St, _ = ipt_matsubara(0.0, ms, G_metal)
assert np.max(np.abs(Gt - G_metal)) < 1e-10
# weak-coupling check: Z = 1 - (dZ) U^2 with the second-order coefficient
Gw, Sw, _ = ipt_matsubara(0.2, ms, G_metal)
Gw2, Sw2, _ = ipt_matsubara(0.4, ms, G_metal)
r = (1 - Z_of(Sw2, ms)) / (1 - Z_of(Sw, ms))
print("weak coupling: (1-Z(0.4))/(1-Z(0.2)) = %.3f (expect ~4 for 1-Z ~ U^2)" % r)
assert 3.6 < r < 4.2
print("check passed: U = 0 limit and 1 - Z ~ U^2 at weak coupling")

Us = np.round(np.arange(2.2, 3.61, 0.05), 3)
res = {"up": [], "down": []}
G = G_metal.copy()
for U in Us:                                       # sweep up from the metal
    G, Sig, it = ipt_matsubara(U, ms, G)
    res["up"].append((Z_of(Sig, ms), docc(U, G, Sig, ms), -G[0].imag))
G = G_ins.copy()
for U in Us[::-1]:                                 # sweep down from the insulator
    G, Sig, it = ipt_matsubara(U, ms, G)
    res["down"].append((Z_of(Sig, ms), docc(U, G, Sig, ms), -G[0].imag))
up = np.array(res["up"]); dn = np.array(res["down"][::-1])
metal_up = up[:, 2] > 0.5 * 2 / np.pi * np.pi / 2       # -Im G(iw0) large = metal
metal_dn = dn[:, 2] > 0.5 * 2 / np.pi * np.pi / 2
Uc2 = Us[np.argmin(metal_up)] if not metal_up.all() else np.nan
Uc1 = Us[np.nonzero(metal_dn)[0].max() + 1] if metal_dn.any() else np.nan
print("\nIPT, Bethe lattice, beta = %.0f (T = %.3f D):" % (beta, 1 / beta))
print("   U     Z_up    Z_down   d_up    d_down   -ImG(iw0)_up  -ImG(iw0)_down")
for i in range(0, len(Us), 4):
    print("  %.2f  %.4f  %.4f   %.4f  %.4f    %.4f        %.4f"
          % (Us[i], up[i, 0], dn[i, 0], up[i, 1], dn[i, 1], up[i, 2], dn[i, 2]))
print("metal (from below) disappears at U_c2(T) ~ %.2f D; insulator (from above) "
      "disappears at U_c1(T) ~ %.2f D" % (Uc2, Uc1))
assert Uc1 < Uc2, "expected a coexistence region at this temperature"
print("check passed: hysteresis, U_c1 < U_c2 at T = %.3f D" % (1 / beta))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(Us, up[:, 0], "o-", ms=3, label="sweep up (metal start)")
ax[0].plot(Us, dn[:, 0], "s--", ms=3, label="sweep down (insulator start)")
ax[0].set_xlabel("$U/D$"); ax[0].set_ylabel(r"$Z = [1-\mathrm{Im}\Sigma(i\omega_0)/\omega_0]^{-1}$")
ax[0].set_title(f"IPT-DMFT, Bethe, T = {1/beta:.3f} D"); ax[0].legend(fontsize=9)
ax[1].plot(Us, up[:, 1], "o-", ms=3, label="sweep up")
ax[1].plot(Us, dn[:, 1], "s--", ms=3, label="sweep down")
ax[1].set_xlabel("$U/D$"); ax[1].set_ylabel(r"$d = \langle n_\uparrow n_\downarrow\rangle$")
ax[1].set_title("double occupancy: hysteresis"); ax[1].legend(fontsize=9)
savefig(fig, 14, "ipt_hysteresis")
tA = time.time() - t0
print("[part A: %.1f s]" % tA)

# ============================================================================
# B. Real-frequency IPT at T = 0
# ============================================================================
L, Nw_r = 8.0, 8001                              # odd, symmetric grid
w = np.linspace(-L, L, Nw_r)
dw = w[1] - w[0]
eta = 0.02


def bethe_G_real(zeta):
    """G = 2/D^2 (zeta - sqrt(zeta-D) sqrt(zeta+D)) for Im zeta > 0."""
    return 2 / D ** 2 * (zeta - np.sqrt(zeta - D) * np.sqrt(zeta + D))


def kk_real(imF):
    """Re F(w) = (1/pi) P int Im F(w')/(w'-w) dw' for a retarded F, via FFT."""
    pad = len(imF)
    x = np.concatenate([np.zeros(pad), imF, np.zeros(pad)])
    return -np.imag(hilbert(x))[pad:-pad]


# check KK on F = 1/(w + i*0.3)
Ftest = 1 / (w + 0.3j)
kk_err = np.max(np.abs(kk_real(Ftest.imag) - Ftest.real)[np.abs(w) < 4])
assert kk_err < 2e-2, kk_err
print("check passed: Kramers-Kronig (Hilbert) transform, max err %.1e" % kk_err)


def ipt_real(U, G_init, mix=0.3, tol=1e-6, maxit=800):
    G = G_init.copy()
    for it in range(maxit):
        G0 = 1 / (w + 1j * eta - tb ** 2 * G)
        A0 = -G0.imag / np.pi
        Ap = np.where(w > 0, A0, 0.0) + np.where(w == 0, 0.5 * A0, 0.0)
        Am = np.where(w < 0, A0, 0.0) + np.where(w == 0, 0.5 * A0, 0.0)
        # Im Sigma(w) = -pi U^2 [A+*A+*A+ (w) + A-*A-*A- (w)]   (T = 0, p-h symmetric)
        P = fftconvolve(fftconvolve(Ap, Ap, "same") * dw, Ap, "same") * dw
        M = fftconvolve(fftconvolve(Am, Am, "same") * dw, Am, "same") * dw
        imS = -np.pi * U ** 2 * (P + M)
        Sig = kk_real(imS) + 1j * imS
        Gnew = 1 / (1 / G0 - Sig)
        # enforce particle-hole symmetry G(-w) = -G(w)^*: without this an
        # antisymmetric numerical mode grows and drives the metal to the insulator
        Gnew = 0.5 * (Gnew - np.conj(Gnew[::-1]))
        diff = np.max(np.abs(Gnew - G)) / np.max(np.abs(G))
        G = mix * Gnew + (1 - mix) * G
        if diff < tol:
            break
    return G, Sig, it


Ur = [1.0, 2.0, 2.5, 3.0, 4.0]
spec = {}
G = bethe_G_real(w + 1j * eta)
for U in Ur:
    # metallic start from the previous U; the U = 4 run starts from an atomic-like G
    Gs = G if U < 3.5 else 1 / (w + 1j * eta - (U / 2) ** 2 / (w + 1j * 0.1))
    G, Sig, it = ipt_real(U, Gs)
    A = -G.imag / np.pi
    i0 = Nw_r // 2
    # The single grid point w = 0 is special (A_+ and A_- share it with weight 1/2,
    # so Im Sigma(0) = 0 there even in the insulator); replace it by the average of
    # its neighbours, which is the physical w -> 0 limit.
    A[i0] = 0.5 * (A[i0 - 1] + A[i0 + 1])
    spec[U] = (A, Sig)
    wt = np.sum(A) * dw
    dSig = np.gradient(Sig.real, dw)[i0]
    Zr = 1 / (1 - dSig) if U < 3.5 else 0.0
    wlow = np.sum(A[np.abs(w) < 0.2]) * dw
    print("  real-axis IPT U = %.1f: iterations %3d, int A = %.4f, pi*D*A(0)/2 = %.3f, "
          "weight in |w|<0.2: %.4f, Z = 1/(1 - dReSigma/dw) = %.3f"
          % (U, it, wt, np.pi * D * A[i0] / 2, wlow, Zr))
    assert abs(wt - 1) < 0.02
    if U < 3.0:
        assert abs(np.pi * D * A[i0] / 2 - 1) < 0.05, "Luttinger pinning A(0) = rho_0(0)"
    if U > 3.5:
        # insulator: only a narrow eta-artefact spike survives at w = 0
        assert wlow < 0.03
print("check passed: sum rule; metallic A(0) pinned to rho_0(0) = 2/(pi D); "
      "U = 4 insulating (low-energy weight ~ 0)")

fig, ax = plt.subplots(len(Ur), 1, figsize=(6.5, 9), sharex=True)
for a, U in zip(ax, Ur):
    a.plot(w, spec[U][0], lw=1.2)
    a.text(0.02, 0.75, f"U = {U} D", transform=a.transAxes)
    a.set_ylim(0, 0.75); a.set_ylabel(r"$A(\omega)$")
    a.axvline(U / 2, color="gray", lw=0.6, ls=":"); a.axvline(-U / 2, color="gray", lw=0.6, ls=":")
ax[-1].set_xlabel(r"$\omega/D$"); ax[-1].set_xlim(-4, 4)
ax[0].set_title("IPT-DMFT spectral function, Bethe lattice, T = 0")
savefig(fig, 14, "ipt_spectra")
print("[part B: %.1f s]" % (time.time() - t0 - tA))
tB = time.time() - t0

# ============================================================================
# C. ED solver: Anderson impurity with N_b bath sites, finite-T Lehmann
# ============================================================================
POP = np.array([bin(i).count("1") for i in range(1 << 12)])


class AIM_ED:
    """Single-impurity Anderson model, impurity = site 0, bath = sites 1..Nb.
    Mode (site i, up) = bit i, (site i, down) = bit Ns + i (scslib convention).
    H = sum_{l,s} e_l n_ls + sum_{l,s} V_l (c_0s^dag c_ls + h.c.)
        + U n_0up n_0dn - mu n_0 + eps_d n_0."""

    def __init__(self, Nb):
        self.Nb, self.Ns = Nb, Nb + 1
        Ns = self.Ns
        allst = np.arange(1 << (2 * Ns))
        nup = POP[allst & ((1 << Ns) - 1)]
        ndn = POP[allst >> Ns]
        self.sectors = {}
        for a in range(Ns + 1):
            for b in range(Ns + 1):
                self.sectors[(a, b)] = allst[(nup == a) & (ndn == b)]

    def H_sector(self, st, eps, V, U, mu, ed=0.0):
        Ns = self.Ns
        occ = lambda m: (st >> m) & 1
        diag = U * occ(0) * occ(Ns) + (ed - mu) * (occ(0) + occ(Ns))
        for l in range(1, Ns):
            diag = diag + eps[l - 1] * (occ(l) + occ(Ns + l))
        dim = len(st)
        H = np.diag(diag.astype(float))
        idx = {int(s): i for i, s in enumerate(st)}
        for off in (0, Ns):
            m0 = off
            for l in range(1, Ns):
                ml = off + l
                # c_{m0}^dag c_{ml}: needs ml occupied, m0 empty
                sel = np.nonzero(occ(ml) & (1 - occ(m0)))[0]
                for i in sel:
                    s = int(st[i])
                    sg = -1 if POP[s & ((1 << ml) - 1)] % 2 else 1
                    s1 = s ^ (1 << ml)
                    sg *= -1 if POP[s1 & ((1 << m0) - 1)] % 2 else 1
                    j = idx[s1 | (1 << m0)]
                    H[j, i] += sg * V[l - 1]
                    H[i, j] += sg * V[l - 1]
        return H

    def solve(self, eps, V, U, mu, beta, ed=0.0, wcut=40.0):
        """Diagonalise all sectors; return Lehmann poles/weights of G_00 (spin up)
        and thermal averages <n_0>, <n_0up n_0dn>."""
        Ns = self.Ns
        eig = {}
        for key, st in self.sectors.items():
            if len(st) == 0:
                continue
            w_, v_ = np.linalg.eigh(self.H_sector(st, eps, V, U, mu, ed))
            eig[key] = (w_, v_, st)
        E0 = min(x[0][0] for x in eig.values())
        Zp = sum(np.sum(np.exp(-beta * (x[0] - E0))) for x in eig.values())
        poles, wts = [], []
        n0 = d0 = 0.0
        for (a, b), (wa, va, sa) in eig.items():
            boltz = np.exp(-beta * (wa - E0)) / Zp
            # thermal averages of impurity occupations (diagonal in Fock basis)
            nup0 = ((sa >> 0) & 1).astype(float)
            ndn0 = ((sa >> Ns) & 1).astype(float)
            prob = va ** 2                               # (states, eigvecs)
            n0 += boltz @ (prob.T @ (nup0 + ndn0))
            d0 += boltz @ (prob.T @ (nup0 * ndn0))
            if (a + 1, b) not in eig:
                continue
            wb, vb, sb = eig[(a + 1, b)]
            # c_{0 up}^dag: mode 0 has no lower modes -> sign +1
            src = np.nonzero(((sa >> 0) & 1) == 0)[0]
            idxb = {int(s): i for i, s in enumerate(sb)}
            tgt = np.array([idxb[int(sa[i]) | 1] for i in src])
            M = vb[tgt, :].T @ va[src, :]                 # <m|c^dag|n>
            bb = np.exp(-beta * (wb - E0)) / Zp
            W = M ** 2 * (boltz[None, :] + bb[:, None])
            dE = wb[:, None] - wa[None, :]
            keep = W > 1e-12
            poles.append(dE[keep]); wts.append(W[keep])
        return np.concatenate(poles), np.concatenate(wts), n0, d0

    @staticmethod
    def G_iw(iw, poles, wts):
        return (wts[None, :] / (iw[:, None] - poles[None, :])).sum(1)


def hyb(iw, eps, V):
    return (V[None, :] ** 2 / (iw[:, None] - eps[None, :])).sum(1)


def fit_bath(iw, Delta, x0, Nfit, sym=True):
    """Least-squares fit of Delta(iw_n), n < Nfit, weight 1/w_n.
    sym=True: p-h symmetric bath (+-e1, +-e2) with (V1, V1, V2, V2)."""
    sel = slice(0, Nfit)
    wgt = 1 / iw[sel].imag

    def unpack(x):
        if sym:
            e1, e2, v1, v2 = x
            return np.array([e1, -e1, e2, -e2]), np.array([v1, v1, v2, v2])
        return x[:4], x[4:]

    def cost(x):
        eps, V = unpack(x)
        r = Delta[sel] - hyb(iw[sel], eps, V)
        return np.sum(wgt * np.abs(r) ** 2)

    r = minimize(cost, x0, method="L-BFGS-B")
    return unpack(r.x), r.x, r.fun


def ed_dmft(U, beta_ed, Delta_fn, mu, x0, sym=True, nit=25, mix=0.6,
            n_target=None, Nw=400, verbose=False):
    """Generic ED-DMFT loop. Delta_fn(iw, Sigma, mu) returns the new hybridisation
    from the lattice self-consistency. Returns a dict."""
    mt_ = Matsubara(beta_ed, Nw, 8)
    iw = mt_.iw
    aim = AIM_ED(4)
    x = np.array(x0, float)
    eps, V = (np.array([x[0], -x[0], x[1], -x[1]]), np.array([x[2], x[2], x[3], x[3]])) \
        if sym else (x[:4], x[4:])
    Delta = hyb(iw, eps, V)
    for it in range(nit):
        poles, wts, n0, d0 = aim.solve(eps, V, U, mu, beta_ed)
        G = AIM_ED.G_iw(iw, poles, wts)
        Sig = iw + mu - hyb(iw, eps, V) - 1 / G                # full Sigma (incl. Hartree)
        Dnew = Delta_fn(iw, Sig, mu)
        Delta = mix * Dnew + (1 - mix) * Delta
        if n_target is not None:
            mu += 0.7 * (n_target - n0)
        (eps, V), x, cost = fit_bath(iw, Delta, x, Nfit=min(Nw, int(6 * beta_ed / np.pi) + 1), sym=sym)
        if verbose:
            print(it, n0, mu, cost)
    poles, wts, n0, d0 = aim.solve(eps, V, U, mu, beta_ed)
    G = AIM_ED.G_iw(iw, poles, wts)
    Sig = iw + mu - hyb(iw, eps, V) - 1 / G
    return {"G": G, "Sig": Sig, "iw": iw, "n": n0, "d": d0, "mu": mu, "eps": eps, "V": V,
            "poles": poles, "wts": wts}


# Atomic-limit check of the ED solver: V = 0 gives G = 1/2 [1/(iw+U/2) + 1/(iw-U/2)]
aim = AIM_ED(4)
pl, wt_, n0, d0 = aim.solve(np.zeros(4) + 0.3, np.zeros(4), 2.0, 1.0, 50.0)
iwc = Matsubara(50.0, 20, 8).iw
Gat = 0.5 * (1 / (iwc + 1.0) + 1 / (iwc - 1.0))
assert np.max(np.abs(AIM_ED.G_iw(iwc, pl, wt_) - Gat)) < 1e-10 and abs(n0 - 1) < 1e-10
# U = 0 check: G_00 equals the resolvent of the one-body matrix
eps_t, V_t = np.array([-0.6, -0.2, 0.2, 0.6]), np.array([0.3, 0.25, 0.25, 0.3])
pl, wt_, _, _ = aim.solve(eps_t, V_t, 0.0, 0.0, 50.0)
G_ed = AIM_ED.G_iw(iwc, pl, wt_)
G_ex = 1 / (iwc - hyb(iwc, eps_t, V_t))
assert np.max(np.abs(G_ed - G_ex)) < 1e-10
print("check passed: ED solver reproduces the atomic limit and the U = 0 resolvent")

beta_ed = 100.0
def bethe_selfconsistency(iw, Sig, mu):
    """Bethe lattice: G_loc = int rho_0(e) /(iw + mu - Sigma - e); Delta = t^2 G_loc."""
    return tb ** 2 * bethe_G0(iw + mu - Sig)      # bethe_G0 needs Im z > 0: true here
print("\nED-DMFT (N_b = 4, beta = %.0f) vs IPT (beta = %.0f), Bethe lattice:" % (beta_ed, beta))
print("   U    Z_ED     Z_IPT    d_ED     d_IPT")
Ued = [1.0, 2.0, 2.5, 3.0, 3.5]
x = [0.3, 0.8, 0.25, 0.25]
ed_res = {}
ipt_cmp = {}
for U in Ued:
    r = ed_dmft(U, beta_ed, bethe_selfconsistency, U / 2, x, sym=True, nit=30)
    x = [abs(r["eps"][0]), abs(r["eps"][2]), abs(r["V"][0]), abs(r["V"][2])]
    Sig_t = r["Sig"] - U / 2
    Zed = 1 / (1 - Sig_t[0].imag / r["iw"][0].imag)
    i = np.argmin(np.abs(Us - U)) if U >= Us[0] else None
    Gi, Si, _ = ipt_matsubara(U, ms, bethe_G0(ms.iw))
    ipt_cmp[U] = (Gi, Si)
    Zi, di = Z_of(Si, ms), docc(U, Gi, Si, ms)
    ed_res[U] = r
    print("  %.1f  %.4f   %.4f   %.4f   %.4f" % (U, Zed, Zi, r["d"], di))
    assert abs(r["n"] - 1) < 1e-6, "half filling"
    if U <= 1.0:
        assert abs(Zed - Zi) < 0.03, "ED and IPT should agree at weak coupling"
    if U <= 2.0:
        assert abs(r["d"] - di) < 0.015, "double occupancies should be close"
print("check passed: ED-DMFT and IPT agree at weak coupling (Z) and for d up to U = 2D")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for U, c in zip(Ued, plt.cm.viridis(np.linspace(0, 0.9, len(Ued)))):
    r = ed_res[U]
    ax[0].plot(r["iw"].imag[:60], -r["G"].imag[:60], "o", ms=3, color=c, label=f"ED U={U}")
    Gi = ipt_cmp[U][0]
    m = ms.w < r["iw"].imag[59]
    ax[0].plot(ms.w[m], -Gi.imag[m], "-", color=c, lw=1)
    ax[1].plot(r["iw"].imag[:60], -(r["Sig"] - U / 2).imag[:60], "o", ms=3, color=c)
    ax[1].plot(ms.w[m], -ipt_cmp[U][1].imag[m], "-", color=c, lw=1, label=f"U={U}")
ax[0].set_xlabel(r"$\omega_n/D$"); ax[0].set_ylabel(r"$-\mathrm{Im}\,G(i\omega_n)$")
ax[0].set_title("ED (symbols) vs IPT (lines)"); ax[0].legend(fontsize=7)
ax[1].set_xlabel(r"$\omega_n/D$"); ax[1].set_ylabel(r"$-\mathrm{Im}\,\Sigma(i\omega_n)$")
ax[1].set_yscale("log"); ax[1].set_title("self-energy"); ax[1].legend(fontsize=7)
savefig(fig, 14, "ed_vs_ipt")
print("[part C: %.1f s]" % (time.time() - t0 - tB))
tC = time.time() - t0

# ============================================================================
# D. ED-DMFT on the kagome lattice (exact kagome DOS, half filling)
# ============================================================================
kag = lattices.kagome()
ek = np.sort(kag.bands(kag.kgrid(60, shift=True), 1.0).ravel())
hist, edges = np.histogram(ek, bins=600, range=(-4.0001, 2.0001))
eb = 0.5 * (edges[1:] + edges[:-1])
wb = hist / hist.sum()
print("\nkagome DOS: weight in the flat-band bin at E = +2t: %.4f (expect 1/3)" % wb[-1])
assert abs(wb[-1] - 1 / 3) < 1e-3


def kagome_selfconsistency(iw, Sig, mu):
    """G_loc(iw) = sum_b w_b / (iw + mu - eps_b - Sigma); Delta = iw + mu - Sigma - 1/G_loc."""
    Gl = (wb[None, :] / (iw[:, None] + mu - eb[None, :] - Sig[:, None])).sum(1)
    return iw + mu - Sig - 1 / Gl


Ukag = 6.0
mu0 = Ukag / 2 + 0.0
rk = ed_dmft(Ukag, 20.0, kagome_selfconsistency, mu0, [-1.5, -0.5, 0.5, 1.5, 0.8, 0.8, 0.8, 0.8],
             sym=False, nit=40, mix=0.5, n_target=1.0, Nw=300)
Sigk = rk["Sig"]
Zk = 1 / (1 - Sigk[0].imag / rk["iw"][0].imag)
print("kagome ED-DMFT at U = %.1f t, beta = 20/t: n = %.4f, mu = %.3f, Re Sigma(iw0) - U n/2 = %.3f, "
      "Z(iw0 estimate) = %.3f, d = %.4f" % (Ukag, rk["n"], rk["mu"], Sigk[0].real - Ukag / 2, Zk, rk["d"]))
assert abs(rk["n"] - 1) < 0.02
print("check passed: kagome DMFT converged to half filling")

# Lehmann spectrum of the converged impurity (broadened) for a quick look
wr = np.linspace(-8, 8, 801)
Ak = (rk["wts"][None, :] * greens.lorentzian(wr[:, None], rk["poles"][None, :], 0.25)).sum(1)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
ax[0].plot(rk["iw"].imag[:40], -Sigk.imag[:40], "o-", ms=3)
ax[0].set_xlabel(r"$\omega_n/t$"); ax[0].set_ylabel(r"$-\mathrm{Im}\,\Sigma(i\omega_n)$")
ax[0].set_title(f"kagome ED-DMFT, U = {Ukag} t, n = 1")
ax[1].plot(wr, Ak, label="impurity A(ω), ED poles broadened (η = 0.25t)")
eF_kag = np.median(ek)                      # U = 0 Fermi level at n = 1 (0.47t)
ax[1].hist(ek - eF_kag, bins=120, density=True, histtype="step",
           label="U = 0 kagome DOS, shifted so that $E_F(n=1)=0$", alpha=0.6)
ax[1].set_xlabel(r"$\omega/t$"); ax[1].set_ylim(0, 0.6); ax[1].legend(fontsize=7)
savefig(fig, 14, "kagome_ed_dmft")
print("[part D: %.1f s]" % (time.time() - t0 - tC))
print("\ntotal runtime %.1f s" % (time.time() - t0))
