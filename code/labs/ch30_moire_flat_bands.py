"""Lab 30 -- Moire flat bands: the Bistritzer-MacDonald continuum model.

Twisted bilayer graphene, one valley (K), one spin.  Momenta are measured
in units of k_theta = 2 |K| sin(theta/2) and energies in units of
hbar v k_theta, so the only parameters are

    alpha_1 = w1 / (hbar v k_theta),   alpha_0 = w0 / (hbar v k_theta).

Hamiltonian in the plane-wave basis
    layer 1: |k + G, sigma>,         kinetic  (k + G) . sigma
    layer 2: |k + G + q1, sigma>,    kinetic  (k + G + q1) . sigma
    tunnelling layer1(p) -> layer2(p + q_j) with
        T_j = w0 * 1 + w1 * (cos phi_j sigma_x + sin phi_j sigma_y),
        phi_j = 2 pi (j-1)/3,
        q_1 = (0,-1), q_2 = (sqrt3/2, 1/2), q_3 = (-sqrt3/2, 1/2).
We neglect the small +-theta/2 rotation of the Pauli matrices (standard
small-angle approximation; it makes the spectrum particle-hole symmetric).

What the lab does
  1. w = 0 check: bands are folded Dirac cones |k + G| exactly.
  2. Plane-wave truncation convergence of the flat-band energies.
  3. Dirac velocity v*/v vs alpha: numerics vs the BM formula
     (1 - 3 a1^2) / (1 + 3 (a0^2 + a1^2)).
  4. Chiral limit (w0 = 0): bandwidth vanishes at alpha ~ 0.586.
  5. Physical units: bandwidth of the two central bands vs twist angle;
     minimum near the first magic angle (~1.1 deg).

Run from the repository root:  python3 code/labs/ch30_moire_flat_bands.py
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")        # small dense matrices: one
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # thread is fastest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from scslib.plotting import savefig, plt  # noqa: E402

T0 = time.time()
CH = 30
s3 = np.sqrt(3.0)
q = np.array([[0.0, -1.0], [s3 / 2, 0.5], [-s3 / 2, 0.5]])     # q_1, q_2, q_3
b1, b2 = q[1] - q[0], q[2] - q[0]                              # moire reciprocal vectors
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
S0 = np.eye(2)
PHI = 2 * np.pi * np.arange(3) / 3


def gvectors(gmax):
    """Moire reciprocal vectors G = m b1 + n b2 with |G| <= gmax * |b|."""
    N = int(np.ceil(gmax)) + 2
    G = [m * b1 + n * b2 for m in range(-N, N + 1) for n in range(-N, N + 1)]
    G = np.array([g for g in G if np.linalg.norm(g) <= gmax * s3 + 1e-9])
    return G


class BM:
    """Bistritzer-MacDonald Hamiltonian for given (alpha0, alpha1, cutoff).

    Layer-1 plane waves k + G with |G| <= gmax|b|; layer-2 plane waves
    k + G + q1 with |G + q1| <= gmax|b|.  Truncating each layer around its
    own Dirac point keeps the C3 rotation about K_m (k = 0) exact, which
    protects the twofold degeneracy of the Dirac point at any cutoff."""

    def __init__(self, a0, a1, gmax=3.0):
        N = int(np.ceil(gmax)) + 3
        allG = np.array([m * b1 + n * b2 for m in range(-N, N + 1)
                         for n in range(-N, N + 1)])
        self.G1 = allG[np.linalg.norm(allG, axis=1) <= gmax * s3 + 1e-9]
        self.G2 = allG[np.linalg.norm(allG + q[0], axis=1) <= gmax * s3 + 1e-9]
        n1, n2 = len(self.G1), len(self.G2)
        self.n1, self.n2 = n1, n2
        self.nG = n1                           # kept for printing
        T = [a0 * S0 + a1 * (np.cos(p) * SX + np.sin(p) * SY) for p in PHI]
        # layer-1 state k+G_i couples to layer-2 state k+G_j+q1 when
        # (G_j + q1) - G_i = q_j   <=>   G_j - G_i = q_j - q_1
        Hint = np.zeros((2 * n1, 2 * n2), complex)
        for j in range(3):
            shift = q[j] - q[0]
            for i, Gi in enumerate(self.G1):
                d = np.linalg.norm(self.G2 - (Gi + shift), axis=1)
                m = np.argmin(d)
                if d[m] < 1e-8:
                    Hint[2 * i:2 * i + 2, 2 * m:2 * m + 2] += T[j]
        self.Hint = Hint
        # velocity operator dH/dk_x (block diagonal sigma_x)
        self.Dx = np.kron(np.eye(n1 + n2), SX)

    def h(self, k):
        n1, n2 = self.n1, self.n2
        p = np.vstack([k + self.G1, k + self.G2 + q[0]])
        H = np.kron(np.diag(p[:, 0]), SX) + np.kron(np.diag(p[:, 1]), SY)
        H[:2 * n1, 2 * n1:] = self.Hint
        H[2 * n1:, :2 * n1] = self.Hint.conj().T
        return H

    def bands(self, ks, nb=None):
        out = []
        for k in ks:
            w = np.linalg.eigvalsh(self.h(k))
            if nb:
                c = len(w) // 2
                w = w[c - nb:c + nb]
            out.append(w)
        return np.array(out)


def path(n=40):
    """K -> Gamma -> M -> K' in the moire zone (K = layer-1 Dirac point)."""
    Kp, Gm, Mm, Kpp = np.zeros(2), q[1], np.array([0, 0.5]), np.array([0, 1.0])
    pts = [Kp, Gm, Mm, Kpp]
    ks, x, ticks, x0 = [], [], [0.0], 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        seg = np.linspace(0, 1, n, endpoint=False)[:, None] * (b - a) + a
        ks.append(seg); x.append(x0 + np.linspace(0, 1, n, endpoint=False) * np.linalg.norm(b - a))
        x0 += np.linalg.norm(b - a); ticks.append(x0)
    ks.append(pts[-1][None]); x.append(np.array([x0]))
    return np.vstack(ks), np.concatenate(x), ticks, [r"$K_m$", r"$\Gamma_m$", r"$M_m$", r"$K'_m$"]


# -------------------------------------------------------------------------
print("=" * 72)
print("1. w = 0 check: folded Dirac cones")
print("=" * 72)
m0 = BM(0.0, 0.0, gmax=2.0)
kt = np.array([0.13, 0.21])
w = np.sort(np.linalg.eigvalsh(m0.h(kt)))
exact = np.sort(np.concatenate([np.linalg.norm(kt + m0.G1, axis=1),
                                -np.linalg.norm(kt + m0.G1, axis=1),
                                np.linalg.norm(kt + m0.G2 + q[0], axis=1),
                                -np.linalg.norm(kt + m0.G2 + q[0], axis=1)]))
assert np.allclose(w, exact)
print(f"check passed: {len(w)} eigenvalues equal +-|k+G| and +-|k+G+q1| "
      f"(nG = {m0.n1} + {m0.n2})")

# -------------------------------------------------------------------------
print("\n" + "=" * 72)
print("2. plane-wave truncation convergence (alpha0 = alpha1 = 0.5, energies at Gamma_m, M_m)")
print("=" * 72)
ref = None
conv = []
for gmax in (1.0, 2.0, 3.0, 4.0, 5.0):
    mod = BM(0.5, 0.5, gmax)
    e = np.concatenate([mod.bands([q[1]], nb=2)[0], mod.bands([np.array([0, .5])], nb=2)[0]])
    conv.append((gmax, mod.nG, e))
    print(f"  gmax = {gmax:.0f} |b|: nG = {mod.n1:3d}+{mod.n2:3d}, matrix {2*(mod.n1+mod.n2):4d}; "
          f"central bands at Gamma_m: {np.round(e[1:3], 5)}, at M_m: {np.round(e[5:7], 5)}")
err = np.max(np.abs(conv[-2][2] - conv[-1][2]))
err3 = np.max(np.abs(conv[2][2] - conv[-1][2]))
print(f"  change from gmax=4 to 5: {err:.2e}; from gmax=3 to 5: {err3:.2e}")
assert err3 < 1e-4
print("check passed: flat-band energies converged; we use gmax = 3 |b| below")

# -------------------------------------------------------------------------
print("\n" + "=" * 72)
print("3. Dirac velocity renormalisation")
print("=" * 72)
def vstar(a0, a1, gmax=3.0):
    """Signed renormalised Dirac velocity at K_m (units of v).

    Degenerate first-order perturbation theory in the two zero modes
    psi_1, psi_2 at k = 0:  E(k_x) = eigenvalues of k_x <psi_i|dH/dk_x|psi_j>.
    The sign is fixed by orienting the zero-mode basis along the bare
    layer-1, G = 0 sublattice orbitals A and B (Lowdin-orthonormalised)."""
    mod = BM(a0, a1, gmax)
    w, v = np.linalg.eigh(mod.h(np.zeros(2)))
    c = len(w) // 2
    assert abs(w[c] - w[c - 1]) < 1e-9, "Dirac point must stay degenerate"
    Z = v[:, c - 1:c + 1]
    i0 = np.argmin(np.linalg.norm(mod.G1, axis=1))
    C = Z @ Z.conj().T[:, [2 * i0, 2 * i0 + 1]]          # P|A>, P|B>
    ev, U = np.linalg.eigh(C.conj().T @ C)
    Ct = C @ U @ np.diag(ev ** -0.5) @ U.conj().T
    Mx = Ct.conj().T @ mod.Dx @ Ct
    # consistency: |v*| from a finite difference of the two central bands
    e = mod.bands([np.array([1e-5, 0.0])], nb=1)[0]
    assert abs(abs(Mx[0, 1]) - (e[1] - e[0]) / 2e-5) < 1e-3
    return Mx[0, 1].real


def v_bm(a0, a1):
    return (1 - 3 * a1**2) / (1 + 3 * (a0**2 + a1**2))


alphas = np.linspace(0.0, 0.75, 31)
v_iso = np.array([vstar(a, a) for a in alphas])
v_chi = np.array([vstar(0.0, a) for a in alphas])
print(" alpha   v*/v (w0=w1)  BM formula   v*/v (w0=0)  formula(w0=0)")
for a, vi, vc in zip(alphas[::5], v_iso[::5], v_chi[::5]):
    print(f" {a:5.3f}   {vi:+.4f}       {v_bm(a, a):+.4f}      {vc:+.4f}       {v_bm(0, a):+.4f}")
assert abs(v_iso[0] - 1) < 1e-6
# the BM formula is exact to O(alpha^2): the error should scale as alpha^4
d05 = vstar(0.05, 0.05) - v_bm(0.05, 0.05)
d10 = vstar(0.10, 0.10) - v_bm(0.10, 0.10)
print(f"v*_num - v*_BM: alpha=0.05 -> {d05:+.2e}, alpha=0.10 -> {d10:+.2e}, ratio {d10/d05:.1f} "
      f"(alpha^4 scaling predicts 16)")
assert abs(d05) < 5e-4 and 8 < d10 / d05 < 24
print("check passed: BM formula correct to O(alpha^2), error ~ alpha^4")


def first_zero(al, v):
    i = np.where(np.diff(np.sign(v)) != 0)[0][0]
    return al[i] - v[i] * (al[i + 1] - al[i]) / (v[i + 1] - v[i])


az_iso, az_chi = first_zero(alphas, v_iso), first_zero(alphas, v_chi)
print(f"first zero of v*: numerics alpha = {az_iso:.4f} (w0=w1), {az_chi:.4f} (w0=0); "
      f"BM formula: 1/sqrt3 = {1/s3:.4f}")
assert 0.55 < az_iso < 0.65 and 0.55 < az_chi < 0.62

# -------------------------------------------------------------------------
print("\n" + "=" * 72)
print("4. chiral limit: exactly flat bands at the magic alpha")
print("=" * 72)
kp, xp, tk, tl = path(24)


def bandwidth(a0, a1, gmax=3.0, kpts=kp):
    e = BM(a0, a1, gmax).bands(kpts, nb=1)
    return e[:, 1].max() - e[:, 0].min(), e


ach = np.linspace(0.580, 0.592, 13)
Wch = np.array([bandwidth(0.0, a)[0] for a in ach])
a_magic = ach[np.argmin(Wch)]
print(" alpha    bandwidth of the 2 central bands (units of hbar v k_theta)")
for a, W_ in zip(ach, Wch):
    print(f" {a:.4f}   {W_:.2e}")
print(f"minimum at alpha = {a_magic:.4f}: W = {Wch.min():.2e}")
assert abs(a_magic - 0.586) < 0.006 and Wch.min() < 2e-3
print("check passed: chiral-limit flat band at alpha ~ 0.586 (Tarnopolsky-Kruchkov-Vishwanath)")

# band structures
fig, ax = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
for axx, (a0, a1, ttl) in zip(ax, ((0.3, 0.3, r"$\alpha=0.3$"),
                                   (0.5, 0.5, r"$\alpha=0.5$"),
                                   (0.8 * 0.6, 0.6, r"$\alpha_1=0.6$, $w_0/w_1=0.8$"),
                                   (0.0, a_magic, rf"chiral, $\alpha={a_magic:.3f}$"))):
    e = BM(a0, a1, 3.0).bands(kp, nb=4)
    axx.plot(xp, e, "k-", lw=1)
    axx.plot(xp, e[:, 3:5], "C3-", lw=1.6)
    axx.set_xticks(tk); axx.set_xticklabels(tl)
    for t_ in tk:
        axx.axvline(t_, color="k", lw=0.4)
    axx.set_xlim(xp[0], xp[-1]); axx.set_ylim(-1.6, 1.6); axx.set_title(ttl)
ax[0].set_ylabel(r"$E/(\hbar v k_\theta)$")
savefig(fig, CH, "bm_bands")

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot(alphas, v_iso, "ko", ms=4, label=r"numerics $w_0=w_1$")
ax.plot(alphas, v_bm(alphas, alphas), "k-", label=r"BM: $(1-3\alpha^2)/(1+6\alpha^2)$")
ax.plot(alphas, v_chi, "C3s", ms=4, label=r"numerics $w_0=0$")
ax.plot(alphas, v_bm(0, alphas), "C3--", label=r"$(1-3\alpha^2)/(1+3\alpha^2)$")
ax.axhline(0, color="gray", lw=0.6)
ax.set_xlabel(r"$\alpha=w_1/(\hbar v k_\theta)$"); ax.set_ylabel(r"$v^*/v$")
ax.legend(fontsize=8)
savefig(fig, CH, "bm_velocity")

# -------------------------------------------------------------------------
print("\n" + "=" * 72)
print("5. physical units: bandwidth vs twist angle")
print("=" * 72)
a_cc = 2.46                      # graphene lattice constant (Angstrom)
hv = 6.0                         # hbar v in eV*Angstrom (illustrative; 5.9-6.6 in use)
w1_eV, ratio = 0.110, 0.8        # w1 = 110 meV (BM), w0/w1 = 0.8 (illustrative relaxation)
Kmag = 4 * np.pi / (3 * a_cc)
thetas = np.linspace(0.7, 1.6, 31)
kp2, _, _, _ = path(14)
Ws, Wc = [], []
for th in thetas:
    kth = 2 * Kmag * np.sin(np.radians(th) / 2)
    E0 = hv * kth                                   # eV
    a1 = w1_eV / E0
    Wd, _ = bandwidth(ratio * a1, a1, gmax=3.0, kpts=kp2)
    Ws.append(Wd * E0 * 1e3)                        # meV
    Wc.append(bandwidth(0.0, a1, gmax=3.0, kpts=kp2)[0] * E0 * 1e3)
Ws, Wc = np.array(Ws), np.array(Wc)
th_min, th_minc = thetas[np.argmin(Ws)], thetas[np.argmin(Wc)]
print(f"hbar v = {hv} eV A, a = {a_cc} A, w1 = {w1_eV*1e3:.0f} meV")
for th, W_, Wc_ in zip(thetas[::3], Ws[::3], Wc[::3]):
    kth = 2 * Kmag * np.sin(np.radians(th) / 2)
    print(f"  theta = {th:5.3f} deg: alpha1 = {w1_eV/(hv*kth):.3f}, "
          f"W(w0/w1=0.8) = {W_:7.2f} meV, W(chiral) = {Wc_:7.2f} meV")
print(f"bandwidth minimum: theta = {th_min:.3f} deg (w0/w1 = 0.8), "
      f"{th_minc:.3f} deg (chiral); min W = {Ws.min():.2f} meV, {Wc.min():.3f} meV")
theta_BM = np.degrees(2 * np.arcsin(w1_eV * s3 / hv / (2 * Kmag)))
print(f"BM first-order estimate (alpha = 1/sqrt3): theta = {theta_BM:.3f} deg")
assert 0.9 < th_min < 1.25 and 0.9 < th_minc < 1.25
print("check passed: bandwidth minimum near the first magic angle ~1.1 deg")

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.semilogy(thetas, Ws, "ko-", ms=3, label=r"$w_0/w_1=0.8$")
ax.semilogy(thetas, Wc, "C3s-", ms=3, label=r"chiral $w_0=0$")
ax.axvline(theta_BM, color="gray", ls="--", label=r"$\alpha=1/\sqrt{3}$")
ax.set_xlabel(r"twist angle $\theta$ (deg)"); ax.set_ylabel("central bandwidth (meV)")
ax.set_title(rf"BM model, $w_1={w1_eV*1e3:.0f}$ meV, $\hbar v={hv}$ eV$\,\AA$")
ax.legend(fontsize=8)
savefig(fig, CH, "bm_bandwidth_vs_theta")

print(f"\nall checks passed; runtime {time.time()-T0:.1f} s")
