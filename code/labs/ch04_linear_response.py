"""Lab 04 -- Linear response, Lindhard functions and Kubo conductivities.

Run from the repository root:

    python3 code/labs/ch04_linear_response.py

What it does
------------
1. Square lattice: static Lindhard function chi0(q) on the full Brillouin zone
   at half filling (perfect nesting at Q = (pi, pi)), its growth ~ ln^2(t/T),
   and the q -> 0 compressibility limit chi0(0) = dn/dmu.
2. Kagome lattice: the multi-orbital (sublattice-resolved) Lindhard matrix
   chi0_ab(q) at both van Hove fillings.  At the upper ("p-type", pure) van
   Hove filling the M-point states of the three inequivalent M points live on
   different sublattices, so the nesting peak of the naive band Lindhard
   function is strongly suppressed in chi0_ab ("sublattice interference").
3. Kagome optical conductivity from the Kubo formula: Drude weight computed
   two independent ways, the regular (interband) part, and the f-sum rule
   int_0^inf Re sigma = (pi/2) <tau_xx> / V.
4. Kramers-Kronig check on the current-current correlation function.
5. Hall conductivity of a kagome model with a staggered flux phi per triangle
   (Ohgushi-Murakami-Nagaosa type): Kubo/TKNN Berry curvature versus a
   gauge-invariant lattice (link-variable) Chern number.

Conventions: hbar = k_B = e = 1, hopping H = -t sum c^dag c with t = 1,
lattice constant a = 1 (kagome NN distance 1/2).  Susceptibilities are per
spin and per unit cell (multiply by 2 for both spins).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402

from scslib import lattices, greens  # noqa: E402,F401
from scslib.plotting import savefig, bandplot, plt  # noqa: E402

T0 = time.time()


# ---------------------------------------------------------------- helpers
def bloch_vec(lat, ks, t=1.0, phase=None):
    """Vectorised Bloch Hamiltonian H_ab(k) = -t sum_delta e^{i k.delta}
    (atomic gauge, same as Lattice.hk) for an array of k points (nk, d).

    ``phase`` (optional): dict {(a, b): phi} multiplying the a<-b hopping
    by e^{i phi} (and b<-a by e^{-i phi}) -- used for the flux model.
    Also returns dH/dk_x, dH/dk_y and d^2H/dk_x^2 (needed by the Kubo
    formulas: current vertex and diamagnetic vertex)."""
    nk = len(ks)
    nb = lat.nb
    H = np.zeros((nk, nb, nb), complex)
    Hx = np.zeros_like(H)
    Hy = np.zeros_like(H)
    Hxx = np.zeros_like(H)
    for a, b, R, d in lat.shells(1)[0]:
        ph = np.exp(1j * ks @ d) * (-t)
        if phase is not None:
            if (a, b) in phase:
                ph = ph * np.exp(1j * phase[(a, b)])
            elif (b, a) in phase:
                ph = ph * np.exp(-1j * phase[(b, a)])
        H[:, a, b] += ph
        Hx[:, a, b] += 1j * d[0] * ph
        Hy[:, a, b] += 1j * d[1] * ph
        Hxx[:, a, b] += -(d[0] ** 2) * ph
    return H, Hx, Hy, Hxx


def fermi(e, T):
    return greens.fermi(e, 1.0 / T)


def lindhard_weights(E1, E2, T):
    """F = -(f(E1) - f(E2)) / (E1 - E2), with the degenerate limit -f'(E).
    This is the static Lindhard kernel; it is >= 0."""
    f1, f2 = fermi(E1, T), fermi(E2, T)
    dE = E1 - E2
    small = np.abs(dE) < 1e-9
    out = np.empty(np.broadcast(E1, E2).shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[...] = -(f1 - f2) / np.where(small, 1.0, dE)
    deg = f1 * (1 - f1) / T                       # -f'(E) = f(1-f)/T
    out[small] = np.broadcast_to(deg, out.shape)[small]
    return out


def find_mu(E, n_target, T):
    """Chemical potential giving n_target electrons per spin per unit cell."""
    nk = E.shape[0]
    return brentq(lambda mu: fermi(E - mu, T).sum() / nk - n_target,
                  E.min() - 1, E.max() + 1, xtol=1e-13)


# =====================================================================
# 1. Square lattice Lindhard function
# =====================================================================
print("=" * 70)
print("1. Square lattice: static Lindhard function chi0(q)")
print("=" * 70)
sq = lattices.square()
nsq = 64
ksq = sq.kgrid(nsq)
eps = -2 * (np.cos(ksq[:, 0]) + np.cos(ksq[:, 1]))       # epsilon_k, t = 1
eps_g = eps.reshape(nsq, nsq)


def chi0_square_map(mu, T):
    """chi0(q) on the commensurate q grid (q = k-grid), per spin per site."""
    out = np.zeros((nsq, nsq))
    e = eps_g - mu
    for j1 in range(nsq):
        for j2 in range(nsq):
            ekq = np.roll(np.roll(e, -j1, 0), -j2, 1)      # epsilon_{k+q}
            out[j1, j2] = lindhard_weights(e, ekq, T).mean()
    return out


Tsq = 0.1
chi_sq = chi0_square_map(0.0, Tsq)
iQ = nsq // 2
print(f"T = {Tsq}:  chi0(q=0) = {chi_sq[0, 0]:.4f},  chi0(Q=(pi,pi)) = {chi_sq[iQ, iQ]:.4f}")
assert np.unravel_index(chi_sq.argmax(), chi_sq.shape) == (iQ, iQ), "max must be at Q"
print("check passed: global maximum of chi0(q) is at the nesting vector Q = (pi, pi)")

# q -> 0: chi0(0) = dn/dmu (compressibility, per spin)
dmu = 1e-4
dndmu = (fermi(eps - dmu, Tsq).mean() - fermi(eps + dmu, Tsq).mean()) / (2 * dmu)
print(f"dn/dmu (finite difference) = {dndmu:.6f}   chi0(q=0) = {chi_sq[0, 0]:.6f}")
assert abs(dndmu - chi_sq[0, 0]) < 1e-6
print("check passed: chi0(q -> 0) equals the compressibility dn/dmu")

# Growth of chi0(Q) with decreasing T (nesting + van Hove: ~ ln^2)
Ts = np.array([0.4, 0.2, 0.1, 0.05, 0.025])
chiQ = []
nbig = 512                                    # Q = (pi,pi): eps_{k+Q} = -eps_k
kb = (np.arange(nbig) + 0.5) / nbig * 2 * np.pi
KX, KY = np.meshgrid(kb, kb, indexing="ij")
eb = -2 * (np.cos(KX) + np.cos(KY))
for T in Ts:
    chiQ.append(lindhard_weights(eb, -eb, T).mean())
chiQ = np.array(chiQ)
print("T      chi0(Q)    chi0(Q)/ln^2(8/T)")
for T, c in zip(Ts, chiQ):
    print(f"{T:6.3f} {c:9.4f}   {c / np.log(8 / T) ** 2:.4f}")
assert np.all(np.diff(chiQ) > 0)
# chi0(Q) ~ c ln^2(A/T): sqrt(chi0) is linear in ln(1/T) with slope sqrt(c),
# and the analytic log-DOS estimate gives c = 1/(4 pi^2)
slope = np.polyfit(np.log(1 / Ts[-3:]), np.sqrt(chiQ[-3:]), 1)[0] ** 2
print(f"fit chi0(Q) = c ln^2(A/T):  c = {slope:.4f}  (analytic 1/(4 pi^2) = {1/(4*np.pi**2):.4f})")
assert abs(slope - 1 / (4 * np.pi ** 2)) / (1 / (4 * np.pi ** 2)) < 0.05
print("check passed: chi0(Q) grows like ln^2(1/T) with slope ~ 1/(4 pi^2)")

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
qq = np.arange(nsq) / nsq * 2 * np.pi
chi_shift = np.roll(np.roll(chi_sq, nsq // 2, 0), nsq // 2, 1)
qs = qq - np.pi
im = ax[0].pcolormesh(qs, qs, chi_shift.T, shading="auto", cmap="magma")
ax[0].set_aspect("equal")
ax[0].set_xlabel(r"$q_x$")
ax[0].set_ylabel(r"$q_y$")
ax[0].set_title(rf"square, $n=1$, $T={Tsq}t$: $\chi_0(\mathbf{{q}})$")
fig.colorbar(im, ax=ax[0])
ax[1].plot(np.log(8 / Ts) ** 2, chiQ, "o-", label=r"$\chi_0(Q)$")
ax[1].set_xlabel(r"$\ln^2(8t/T)$")
ax[1].set_ylabel(r"$\chi_0(\pi,\pi)$ per spin per site")
ax[1].set_title("perfect nesting + van Hove: $\\ln^2$ growth")
for T, c in zip(Ts, chiQ):
    ax[1].annotate(f"T={T}", (np.log(8 / T) ** 2, c), fontsize=8,
                   xytext=(4, -10), textcoords="offset points")
savefig(fig, 4, "chi0_square")

# =====================================================================
# 2. Kagome: sublattice-resolved Lindhard matrix
# =====================================================================
print()
print("=" * 70)
print("2. Kagome: multi-orbital Lindhard function and sublattice interference")
print("=" * 70)
kag = lattices.kagome()
nkg = 72                        # k grid (converged to <1% at T = 0.02t)
qstep = 3                       # q grid = every 3rd k-grid point (24 x 24)
nq = nkg // qstep
kk = kag.kgrid(nkg)
Hk, _, _, _ = bloch_vec(kag, kk)
Ek, Uk = np.linalg.eigh(Hk)                       # Ek (nk,3), Uk (nk, a, n)
Ek_g = Ek.reshape(nkg, nkg, 3)
Uk_g = Uk.reshape(nkg, nkg, 3, 3)
Bm = kag.B
rb = kag.basis
W1 = Uk_g[..., :, None, :] * Uk_g[..., None, :, :].conj()      # (k, a, b, n): U_an U*_bn

# M-point sublattice content of the two van Hove points
for lab in ["M"]:
    e, u = np.linalg.eigh(kag.hk(kag.hs_points[lab]))
    print(f"eigenvalues at M: {np.round(e, 6)}")
    print("sublattice weights |u_a|^2 of the E=-2t state:", np.round(np.abs(u[:, 0]) ** 2, 3))
    print("sublattice weights |u_a|^2 of the E= 0  state:", np.round(np.abs(u[:, 1]) ** 2, 3))
    assert np.isclose(np.max(np.abs(u[:, 1]) ** 2), 1.0)   # upper vHs: pure (p-type)
    assert np.isclose(np.max(np.abs(u[:, 0]) ** 2), 0.5)   # lower vHs: mixed (m-type)
print("check passed: upper vHs (E=0) is sublattice-pure, lower vHs (E=-2t) is mixed")


def chi0_kagome(j1, j2, mu, T, ext=(0, 0)):
    """3x3 matrix chi0_ab(q) for q = (j1/n) b1 + (j2/n) b2 + G_ext (atomic gauge).

    chi0_ab(q) = (1/N) sum_k sum_nm F_nm(k,q) U_an(k) U*_bn(k) U_bm(k+q) U*_am(k+q),
    with F the static Lindhard kernel.  The k+q eigenvectors are taken from
    the grid with the gauge factor u_a(k+G) = e^{-i G.r_a} u_a(k)."""
    i1 = np.arange(nkg)
    s1 = i1 + j1
    s2 = i1 + j2
    w1, w2 = s1 // nkg, s2 // nkg            # how many b1, b2 are wrapped
    E2 = Ek_g[s1 % nkg][:, s2 % nkg]         # (n, n, 3)
    U2 = Uk_g[s1 % nkg][:, s2 % nkg]         # (n, n, a, m)
    # G that was subtracted when wrapping (plus extended-zone shift)
    G = (w1[:, None, None] + ext[0]) * Bm[0] + (w2[None, :, None] + ext[1]) * Bm[1]
    phase = np.exp(-1j * G @ rb.T)           # (n, n, a)
    U2 = U2 * phase[..., None]
    F = lindhard_weights(Ek_g[..., :, None] - mu, E2[..., None, :] - mu, T)  # (n,n,n_band,m_band)
    W2 = U2[..., None, :, :] * U2[..., :, None, :].conj()          # (k, a, b, m): U_bm U*_am
    nk = nkg * nkg
    # sum_n W1[k,ab,n] F[k,n,m] as a batched matrix product, then contract with W2
    Y = np.matmul(W1.reshape(nk, 9, 3), F.reshape(nk, 3, 3))
    X = (Y * W2.reshape(nk, 9, 3)).sum(axis=(0, 2)).reshape(3, 3)
    return X / nk


Tk = 0.02
results = {}
for name, mu in [("upper vHs (p-type), E_F = 0", 0.0), ("lower vHs (m-type), E_F = -2t", -2.0)]:
    lam = np.zeros((nq, nq))
    naive = np.zeros((nq, nq))
    Xall = np.zeros((nq, nq, 3, 3), complex)
    band = 1 if mu == 0.0 else 0
    eb_ = Ek_g[..., band] - mu
    for j1 in range(nq):
        for j2 in range(nq):
            X = chi0_kagome(qstep * j1, qstep * j2, mu, Tk)
            Xall[j1, j2] = X
            lam[j1, j2] = np.linalg.eigvalsh(X).max()
            ekq = np.roll(np.roll(eb_, -qstep * j1, 0), -qstep * j2, 1)
            naive[j1, j2] = lindhard_weights(eb_, ekq, Tk).mean()
    results[mu] = (lam, naive, Xall)
    jM = (nq // 2, 0)                         # q = b1/2 is an M point
    print(f"{name}:  T = {Tk}")
    print(f"   naive band Lindhard  chi(Gamma) = {naive[0, 0]:.4f}  chi(M) = {naive[jM]:.4f}"
          f"  ratio M/Gamma = {naive[jM] / naive[0, 0]:.3f}")
    print(f"   lambda_max[chi0_ab]  chi(Gamma) = {lam[0, 0]:.4f}  chi(M) = {lam[jM]:.4f}"
          f"  ratio M/Gamma = {lam[jM] / lam[0, 0]:.3f}")
    print(f"   diagonal chi0_aa(M) = {np.round(np.diag(chi0_kagome(nkg // 2, 0, mu, Tk)).real, 4)}")

lam_p, naive_p, Xp = results[0.0]
lam_m, naive_m, _ = results[-2.0]
jM = (nq // 2, 0)
r_naive = naive_p[jM] / naive_p[0, 0]
r_p = lam_p[jM] / lam_p[0, 0]
r_m = lam_m[jM] / lam_m[0, 0]
assert r_naive > 1.2 and r_p < 1.02 and r_p < r_m < r_naive
print("check passed: at the p-type vHs the M-point nesting peak is suppressed by the")
print("              sublattice form factors (sublattice interference)")

# q = 0 sum rule: sum_ab chi0_ab(0) = dn/dmu per spin per cell
X0 = chi0_kagome(0, 0, 0.0, Tk)
dn = (fermi(Ek - 1e-4, Tk).sum() - fermi(Ek + 1e-4, Tk).sum()) / (2e-4 * len(Ek))
print(f"sum_ab chi0_ab(q=0) = {X0.sum().real:.6f}   dn/dmu = {dn:.6f}")
assert abs(X0.sum().real - dn) < 1e-6
print("check passed: kagome q -> 0 compressibility sum rule")

# Extended-zone density response sum_ab chi0_ab(q + G).  With atomic-position
# density operators n_a(q + G) = e^{-i G.r_a} n_a(q), hence
# chi0_ab(q + G) = e^{-i G.(r_a - r_b)} chi0_ab(q): no new k sums are needed.
pts, vals = [], []
for e1 in range(-3, 3):
    for e2 in range(-3, 3):
        for j1 in range(nq):
            for j2 in range(nq):
                G = e1 * Bm[0] + e2 * Bm[1]
                q = (j1 / nq) * Bm[0] + (j2 / nq) * Bm[1] + G
                if np.linalg.norm(q) > 2.2 * np.linalg.norm(Bm[0]):
                    continue
                ph = np.exp(-1j * G @ rb.T)
                pts.append(q)
                vals.append((ph[:, None] * Xp[j1, j2] * ph.conj()[None, :]).sum().real)
pts = np.array(pts)
vals = np.array(vals)
print(f"extended zone: {len(vals)} q points, physical chi_nn(q) in [{vals.min():.3f}, {vals.max():.3f}]")


def bz_hexagon(ax, B, **kw):
    """Draw the first Brillouin zone hexagon of a triangular Bravais lattice."""
    K = np.linalg.norm(B[0]) / np.sqrt(3)
    ang = np.arange(7) * np.pi / 3 + np.pi / 6 + np.arctan2(B[0][1], B[0][0])
    ax.plot(K * np.cos(ang), K * np.sin(ang), **kw)


def tile_plot(ax, data, title):
    """Plot a q-grid quantity (periodic in the BZ) over a few zones."""
    P, V = [], []
    for e1 in range(-2, 2):
        for e2 in range(-2, 2):
            for j1 in range(nq):
                for j2 in range(nq):
                    q = (j1 / nq + e1) * Bm[0] + (j2 / nq + e2) * Bm[1]
                    if np.linalg.norm(q) < 1.3 * np.linalg.norm(Bm[0]):
                        P.append(q)
                        V.append(data[j1, j2])
    P = np.array(P)
    tp = ax.tripcolor(P[:, 0], P[:, 1], V, shading="gouraud", cmap="magma")
    bz_hexagon(ax, Bm, color="w", lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlim(-9, 9)
    ax.set_ylim(-9, 9)
    ax.set_title(title, fontsize=10)
    return tp


fig, ax = plt.subplots(2, 3, figsize=(13, 8.5))
for row, (mu, lab) in enumerate([(0.0, "p-type vHs, $E_F=0$"), (-2.0, "m-type vHs, $E_F=-2t$")]):
    lam, naive, _ = results[mu]
    fig.colorbar(tile_plot(ax[row, 0], naive, f"naive band Lindhard\n{lab}"), ax=ax[row, 0])
    fig.colorbar(tile_plot(ax[row, 1], lam, r"$\lambda_{\max}[\chi^0_{ab}(\mathbf{q})]$" + f"\n{lab}"),
                 ax=ax[row, 1])
# line cut Gamma-K-M-Gamma for p-type case
path_lbl = ["G", "K", "M", "G"]
ksp, xsp, tks, tls = kag.kpath(path_lbl, n=nq // 2)
# map path points to the nearest q-grid point (K, M are commensurate with nq = 36)
frac = ksp @ np.linalg.inv(Bm)
jj = np.round(frac * nq).astype(int) % nq
for mu, sty, lab in [(0.0, "-", "p-type"), (-2.0, "--", "m-type")]:
    lam, naive, _ = results[mu]
    ax[0, 2].plot(xsp, naive[jj[:, 0], jj[:, 1]], "C0" + sty, label=f"naive band, {lab}")
    ax[0, 2].plot(xsp, lam[jj[:, 0], jj[:, 1]], "C3" + sty, label=r"$\lambda_{\max}$" + f", {lab}")
ax[0, 2].set_xticks(tks)
ax[0, 2].set_xticklabels([l.replace("G", r"$\Gamma$") for l in tls])
ax[0, 2].legend(fontsize=8)
ax[0, 2].set_title("cuts along $\\Gamma$-K-M-$\\Gamma$")
tp = ax[1, 2].tripcolor(pts[:, 0], pts[:, 1], vals, shading="gouraud", cmap="magma")
bz_hexagon(ax[1, 2], Bm, color="w", lw=0.8)
ax[1, 2].set_aspect("equal")
ax[1, 2].set_title("density response $\\sum_{ab}\\chi^0_{ab}(\\mathbf{q})$\n(extended zones, p-type)",
                   fontsize=10)
fig.colorbar(tp, ax=ax[1, 2])
savefig(fig, 4, "chi0_kagome")

# =====================================================================
# 3. Optical conductivity of kagome from the Kubo formula
# =====================================================================
print()
print("=" * 70)
print("3. Kagome optical conductivity, Drude weight and f-sum rule")
print("=" * 70)
nopt = 96
Topt = 0.05
ko = kag.kgrid(nopt)
H, Hx, Hy, Hxx = bloch_vec(kag, ko)
E, U = np.linalg.eigh(H)
Vc = abs(np.linalg.det(kag.A))                  # unit-cell area sqrt(3)/2
n_target = 0.30                                 # electrons per spin per site ~ between vHs
mu_o = find_mu(E, 3 * n_target, Topt)
print(f"filling {n_target} per spin per site -> mu = {mu_o:.4f} t")
Jx = np.einsum("kan,kab,kbm->knm", U.conj(), Hx, U)     # current vertex in band basis
tau = np.einsum("kan,kab,kbn->kn", U.conj(), Hxx, U).real   # <n|d^2h|n>
f = fermi(E - mu_o, Topt)
Nk = len(ko)
# diamagnetic term <tau_xx> per unit cell, both spins
tau_avg = 2 * np.sum(f * tau) / Nk
dE = E[:, :, None] - E[:, None, :]              # E_n - E_m
deg = np.abs(dE) < 1e-8
J2 = np.abs(Jx) ** 2
with np.errstate(divide="ignore", invalid="ignore"):
    Fnm = np.where(deg, 0.0, (f[:, :, None] - f[:, None, :]) / np.where(deg, 1, dE))
chi_inter0 = 2 * np.sum(J2 * Fnm) / Nk           # paramagnetic, interband, omega -> 0 (<= 0)
D_kubo = np.pi * (tau_avg + chi_inter0) / Vc     # Drude weight (Re sigma = D delta(w) + ...)
mfp = f * (1 - f) / Topt                         # -f'
D_fs = np.pi * 2 * np.sum(np.where(deg, J2, 0.0) * mfp[:, :, None]) / Nk / Vc   # Fermi surface
print(f"<tau_xx>/V (diamagnetic)            = {tau_avg / Vc:.6f}")
print(f"interband paramagnetic chi_JJ(0)/V  = {chi_inter0 / Vc:.6f}")
print(f"Drude weight, Kubo (dia + para)     = {D_kubo:.6f}")
print(f"Drude weight, Fermi surface v^2 f'  = {D_fs:.6f}")
assert abs(D_kubo - D_fs) / D_fs < 1e-4
print("check passed: two independent Drude-weight formulas agree")

# regular part: Re sigma_reg(w) = (pi / (w V)) sum_{n != m} |J_nm|^2 (f_n - f_m) delta(w - (E_m - E_n))
wmax = 8.0
dw = 0.005
wgrid = np.arange(-wmax, wmax + dw / 2, dw)
w_tr = (-dE).ravel()                            # transition energies E_m - E_n
sel = ~deg.ravel()                              # drop degenerate pairs (they belong to the Drude part)
w_tr = w_tr[sel]
# Re sigma_reg(w) = (pi/w) * sum_i amp_i delta(w - w_i),  amp_i = |J_nm|^2 (f_n - f_m) (2 spins, per area)
amp = 2 * J2.ravel()[sel] * ((f[:, :, None] - f[:, None, :]).ravel()[sel]) / Nk / Vc   # |J|^2 (f_n - f_m)
hist = np.zeros_like(wgrid)
idx = np.clip(np.round((w_tr + wmax) / dw).astype(int), 0, len(wgrid) - 1)
np.add.at(hist, idx, amp)
gw = 0.04
gk = np.exp(-0.5 * (np.arange(-400, 401) * dw / gw) ** 2)
gk /= gk.sum()
smooth = fftconvolve(hist / dw, gk, mode="same")          # sum |J|^2 (f_n-f_m) delta(w-w_i)
with np.errstate(divide="ignore", invalid="ignore"):
    sig_reg = np.pi * smooth / wgrid
sig_reg[np.abs(wgrid) < 1e-12] = 0.0
pos = wgrid > 0
int_reg_exact = np.pi * np.sum(amp / w_tr) / 2           # int_0^inf sigma_reg (exact sum)
int_reg_num = np.trapezoid(sig_reg[pos], wgrid[pos])
lhs = D_fs / 2 + int_reg_exact          # Fermi-surface Drude + interband
rhs = np.pi / 2 * tau_avg / Vc
print(f"int_0^inf sigma_reg dw: exact sum = {int_reg_exact:.6f}, numerical (broadened) = {int_reg_num:.6f}")
print(f"f-sum rule: D/2 + int sigma_reg = {lhs:.6f}   (pi/2) <tau_xx>/V = {rhs:.6f}")
assert abs(lhs - rhs) / rhs < 1e-4
assert abs(int_reg_num - int_reg_exact) / int_reg_exact < 0.03
print("check passed: optical f-sum rule (Drude + interband = diamagnetic term)")
frac_drude = (D_kubo / 2) / rhs
print(f"fraction of the sum rule in the Drude peak: {frac_drude:.3f}")

# kinetic-energy form of the sum rule on the square lattice (NN only: <tau_xx> = -<K_x>)
fs_ = fermi(eps - (-1.0), 0.05)
tau_sq = np.mean(fs_ * 2 * np.cos(ksq[:, 0]))            # d^2 eps/dkx^2 = 2 cos kx
Kx = np.mean(fs_ * (-2 * np.cos(ksq[:, 0])))
assert abs(tau_sq + Kx) < 1e-12
print(f"square lattice, NN hopping: <tau_xx> = {tau_sq:.5f} = -<K_x> = {-Kx:.5f}  (check passed)")

# cumulative sum-rule figure
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ksb, xsb, tkb, tlb = kag.kpath(["G", "K", "M", "G"], n=80)
bandplot(ax[0], xsb, kag.bands(ksb), tkb, tlb, color="k")
ax[0].axhline(mu_o, color="C3", ls="--", label=rf"$\mu={mu_o:.2f}t$")
ax[0].legend()
ax[0].set_ylabel("E / t")
ax[0].set_title("kagome bands")
ax[1].plot(wgrid[pos], sig_reg[pos], "C0")
ax[1].set_xlim(0, 7)
ax[1].set_xlabel(r"$\omega/t$")
ax[1].set_ylabel(r"Re $\sigma_{xx}^{\rm reg}(\omega)$  [$e^2/\hbar$]")
ax[1].set_title(rf"interband conductivity + Drude $D={D_kubo:.3f}$ (arrow)")
ax[1].annotate("", xy=(0.05, sig_reg[pos].max()), xytext=(0.05, 0),
               arrowprops=dict(arrowstyle="->", color="C3", lw=2))
cum = D_kubo / 2 + np.cumsum(sig_reg[pos]) * dw
ax[2].plot(wgrid[pos], cum / rhs, "C0", label=r"$[D/2+\int_0^\omega \sigma_{\rm reg}]/(\pi\langle\tau\rangle/2V)$")
ax[2].axhline(1, color="k", ls=":")
ax[2].axhline(frac_drude, color="C3", ls="--", label="Drude fraction")
ax[2].set_xlim(0, 7)
ax[2].set_ylim(0, 1.1)
ax[2].set_xlabel(r"$\omega/t$")
ax[2].legend(fontsize=8, loc="lower right")
ax[2].set_title("f-sum rule saturation")
savefig(fig, 4, "optical_kagome")

# =====================================================================
# 4. Kramers-Kronig check on chi_JJ(w)
# =====================================================================
print()
print("=" * 70)
print("4. Kramers-Kronig relation for the current-current correlator")
print("=" * 70)
# chi_JJ^inter(w) = sum_i c_i / (w + E_n - E_m + i eta),  c_i = |J|^2 (f_n - f_m)
eta = 0.08
W = 60.0
dwk = 0.01
wk = np.arange(-W, W + dwk / 2, dwk)
hist2 = np.zeros_like(wk)
idx2 = np.round((w_tr + W) / dwk).astype(int)       # pole at w = E_m - E_n
np.add.at(hist2, idx2, amp)
x = np.arange(-len(wk) + 1, len(wk)) * dwk
im_kernel = -eta / (x ** 2 + eta ** 2)               # Im 1/(x + i eta)
re_kernel = x / (x ** 2 + eta ** 2)                  # Re 1/(x + i eta)
im_chi = fftconvolve(hist2, im_kernel, mode="valid")
re_chi = fftconvolve(hist2, re_kernel, mode="valid")
# KK: Re chi(w) = (1/pi) P int dw' Im chi(w') / (w' - w)
pv = np.zeros_like(x)
nz = x != 0
pv[nz] = 1.0 / x[nz]                                  # kernel 1/(w' - w) with x = w - w'
re_kk = -fftconvolve(im_chi, pv, mode="same") * dwk / np.pi
win = np.abs(wk) < 8
err = np.max(np.abs(re_kk[win] - re_chi[win])) / np.max(np.abs(re_chi[win]))
print(f"max |Re chi_KK - Re chi_direct| / max|Re chi| on |w| < 8t: {err:.2e}")
assert err < 2e-2
print("check passed: Kramers-Kronig reconstructs Re chi_JJ from Im chi_JJ")
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(wk[win], im_chi[win] / Vc, "C0", label=r"Im $\chi_{JJ}(\omega)$")
ax.plot(wk[win], re_chi[win] / Vc, "C3", label=r"Re $\chi_{JJ}(\omega)$ direct")
ax.plot(wk[win][::25], re_kk[win][::25] / Vc, "k.", ms=3, label="Re from Kramers-Kronig")
ax.set_xlabel(r"$\omega/t$")
ax.set_ylabel(r"$\chi_{JJ}^{\rm inter}/V$")
ax.legend()
ax.set_title(rf"kagome, $\eta={eta}t$")
savefig(fig, 4, "kramers_kronig")

# =====================================================================
# 5. Hall conductivity, Berry curvature and TKNN
# =====================================================================
print()
print("=" * 70)
print("5. Kagome with flux phi per triangle: TKNN Hall conductivity")
print("=" * 70)
phi = 0.35
flux = {(0, 1): phi, (1, 2): phi, (2, 0): phi}   # A->B->C->A carries e^{i phi}
nch = 60
kc = kag.kgrid(nch)
Hc, Hcx, Hcy, _ = bloch_vec(kag, kc, phase=flux)
Ec, Uc = np.linalg.eigh(Hc)
gaps = [(Ec[:, 1].min() - Ec[:, 0].max()), (Ec[:, 2].min() - Ec[:, 1].max())]
print(f"phi = {phi}: direct gaps between bands 1-2 and 2-3: {gaps[0]:.4f}, {gaps[1]:.4f}")
assert min(gaps) > 0.05
vx = np.einsum("kan,kab,kbm->knm", Uc.conj(), Hcx, Uc)
vy = np.einsum("kan,kab,kbm->knm", Uc.conj(), Hcy, Uc)
dEc = Ec[:, :, None] - Ec[:, None, :]
offd = ~np.eye(3, dtype=bool)[None]
with np.errstate(divide="ignore", invalid="ignore"):
    term = np.where(offd, vx * np.transpose(vy, (0, 2, 1)) / np.where(offd, dEc, 1) ** 2, 0)
Omega = -2 * np.imag(term.sum(axis=2))           # Berry curvature Omega_n(k), (nk, 3)
area_bz = abs(np.linalg.det(Bm))
C_kubo = Omega.sum(axis=0) * area_bz / len(kc) / (2 * np.pi)
# lattice (link-variable) Chern number: gauge invariant, integer by construction
Ug = Uc.reshape(nch, nch, 3, 3)
# periodic gauge: u(k+G) = D_G u(k); remove atomic phases so links across the zone edge are right
Cl = []
for nband in range(3):
    u = Ug[..., nband]                            # (n, n, a)
    u1 = np.roll(u, -1, 0)
    u1[-1] = u1[-1] * np.exp(-1j * Bm[0] @ rb.T)[None, :]
    u2 = np.roll(u, -1, 1)
    u2[:, -1] = u2[:, -1] * np.exp(-1j * Bm[1] @ rb.T)[None, :]
    L1 = np.sum(u.conj() * u1, -1)
    L2 = np.sum(u.conj() * u2, -1)
    L2s = np.roll(L2, -1, 0)                       # L2 at k + d1
    L1s = np.roll(L1, -1, 1)                       # L1 at k + d2
    Fp = np.angle(L1 * L2s * L1s.conj() * L2.conj())
    Cl.append(-Fp.sum() / (2 * np.pi))
Cl = np.array(Cl)
print("band:            1        2        3")
print("C (Kubo/TKNN):  " + "  ".join(f"{c:+.4f}" for c in C_kubo))
print("C (link Chern): " + "  ".join(f"{c:+.4f}" for c in Cl))
assert np.allclose(Cl, np.round(Cl), atol=1e-6)
assert np.allclose(C_kubo, Cl, atol=0.02)
assert abs(Cl.sum()) < 1e-6
print("check passed: Kubo Berry-curvature integral = integer Chern number; sum over bands = 0")

# sigma_xy(mu) at low T in units of e^2/h: -sum_n (1/2pi) int f(E_n) Omega_n  (Eq. 4.27;
# the overall sign follows the chapter's conventions for the Peierls phase and Omega)
mus = np.linspace(-4.5, 2.5, 300)
sxy = [-np.sum(fermi(Ec - m, 0.01) * Omega) * area_bz / len(kc) / (2 * np.pi) for m in mus]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
kf, xf, tkf, tlf = kag.kpath(["G", "K", "M", "G"], n=80)
Hf, _, _, _ = bloch_vec(kag, kf, phase=flux)
bandplot(ax[0], xf, np.linalg.eigvalsh(Hf), tkf, tlf, color="k")
for nb_, c in enumerate(np.round(Cl).astype(int)):
    ax[0].text(xf[-1] * 1.02, np.linalg.eigvalsh(Hf)[0, nb_], f"C={c:+d}", fontsize=9)
ax[0].set_ylabel("E / t")
ax[0].set_title(rf"kagome with flux $\phi={phi}$ per bond")
ax[1].plot(mus, sxy, "C0")
ax[1].set_xlabel(r"$\mu/t$")
ax[1].set_ylabel(r"$\sigma_{xy}$  [$e^2/h$]")
ax[1].set_title("TKNN: quantised plateaus in the gaps")
savefig(fig, 4, "hall_kagome")

print(f"\nall checks passed; runtime {time.time() - T0:.1f} s")
