"""Lab 20 - Spin-fluctuation pairing: d-wave on the square lattice, d+id on the triangular lattice.

We solve the linearised gap equation on the Fermi surface,

    lambda Delta(k) = - sum_{k' in FS} w_k' V(k, k') Delta(k'),        (Eq. 20.x)

with the weight  w_k = dS_k / ((2 pi)^2 |v_k|)  (Fermi-surface density of states per
patch) and the Berk-Schrieffer / Scalapino RPA pairing interaction of the Hubbard model

    singlet:  V_s(q) = U + (3/2) U^2 chi_s(q) - (1/2) U^2 chi_c(q),
    triplet:  V_t(q) =   - (1/2) U^2 chi_s(q) - (1/2) U^2 chi_c(q),
    chi_s = chi0 / (1 - U chi0),   chi_c = chi0 / (1 + U chi0).

A positive eigenvalue lambda means an attractive channel; the largest one
wins and T_c ~ W exp(-1/lambda).  We classify the eigenvectors by the
irreducible representations of C4v (square) and C6v (triangular).

Sections
--------
A. Square lattice, t' = -0.3 t, hole-like FS near the van Hove filling:
   leading singlet is B1g (d_{x^2-y^2}); checks of irrep characters.
B. Triangular lattice near the M-point van Hove filling: the leading singlet is
   the two-dimensional E2 irrep (d_{x^2-y^2}, d_xy), degenerate to numerical
   accuracy; the quartic Ginzburg-Landau term computed in weak coupling
   selects the chiral combination d + i d, which gaps the whole Fermi surface.

Run from the repository root:  python3 code/labs/ch20_unconventional_sc.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from scslib import lattices  # noqa: E402
from scslib.plotting import savefig, plt  # noqa: E402

T0 = time.time()
CH = 20


def check(cond, msg):
    assert cond, "CHECK FAILED: " + msg
    print("  check passed:", msg)


def fermi(x, T):
    return 0.5 * (1.0 - np.tanh(x / (2 * T)))


# ----------------------------------------------------------------- generic tools
def chi0_grid(eps_func, B, n, T):
    """Static Lindhard function chi0(q) per spin on the n x n grid q = (i B1 + j B2)/n.

    chi0(q) = (1/N) sum_k [f(e_k) - f(e_k+q)] / (e_k+q - e_k)   (>= 0).
    The k grid equals the q grid, so k + q is a roll of the array.
    """
    fr = np.arange(n) / n
    F1, F2 = np.meshgrid(fr, fr, indexing="ij")
    K = F1[..., None] * B[0] + F2[..., None] * B[1]
    e = eps_func(K)
    f = fermi(e, T)
    df = f * (1 - f) / T                       # -f'(e), used when e_k+q = e_k
    chi = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            eq = np.roll(np.roll(e, -i, 0), -j, 1)
            fq = np.roll(np.roll(f, -i, 0), -j, 1)
            de = eq - e
            small = np.abs(de) < 1e-9
            chi[i, j] = np.where(small, df, (f - fq) / np.where(small, 1.0, de)).mean()
    return chi


def interp_periodic(grid, B, q):
    """Bilinear periodic interpolation of grid (defined on q = (i B1 + j B2)/n) at Cartesian q."""
    n = grid.shape[0]
    fr = np.linalg.solve(B.T, q.reshape(-1, 2).T).T * n      # fractional * n
    i0 = np.floor(fr).astype(int)
    x = fr - i0
    i0 %= n
    i1 = (i0 + 1) % n
    g00 = grid[i0[:, 0], i0[:, 1]]
    g10 = grid[i1[:, 0], i0[:, 1]]
    g01 = grid[i0[:, 0], i1[:, 1]]
    g11 = grid[i1[:, 0], i1[:, 1]]
    out = (g00 * (1 - x[:, 0]) * (1 - x[:, 1]) + g10 * x[:, 0] * (1 - x[:, 1])
           + g01 * (1 - x[:, 0]) * x[:, 1] + g11 * x[:, 0] * x[:, 1])
    return out.reshape(q.shape[:-1])


def fermi_surface(eps_func, center, nf, rmax_func, h=1e-6):
    """Points k_j on the FS along rays from `center` at angles theta_j = 2 pi (j+1/2)/nf.

    Returns k (nf, 2) and weights w_j = r_j dtheta / ((2 pi)^2 |d eps / d r|), the
    exact polar-coordinate form of  int d^2k/(2pi)^2 delta(eps_k).
    """
    th = 2 * np.pi * (np.arange(nf) + 0.5) / nf
    ks, ws = [], []
    for a in th:
        u = np.array([np.cos(a), np.sin(a)])
        g = lambda r: eps_func(center + r * u)
        r = brentq(g, 1e-6, rmax_func(a))
        der = (g(r + h) - g(r - h)) / (2 * h)
        ks.append(center + r * u)
        ws.append(r * (2 * np.pi / nf) / ((2 * np.pi) ** 2 * abs(der)))
    return np.array(ks), np.array(ws), th


def gap_eigen(kf, w, Vfunc, parity):
    """Diagonalise M = -sqrt(w) V_par sqrt(w), V_par = [V(k-k') +- V(k+k')]/2."""
    dq = kf[:, None, :] - kf[None, :, :]
    sq = kf[:, None, :] + kf[None, :, :]
    V = 0.5 * (Vfunc(dq) + parity * Vfunc(sq))
    sw = np.sqrt(w)
    M = -sw[:, None] * V * sw[None, :]
    lam, vec = np.linalg.eigh(M)
    order = np.argsort(lam)[::-1]
    lam, vec = lam[order], vec[:, order]
    gaps = vec / sw[:, None]                  # Delta(k) = phi / sqrt(w)
    return lam, gaps, vec


def character(vecs, perm):
    """Trace of the symmetry operation (a permutation of FS points) in the span of vecs."""
    return float(np.sum(vecs[perm, :] * vecs))


# =============================================================================
# A. Square lattice
# =============================================================================
print("=" * 72)
print("A. Square lattice: RPA spin-fluctuation pairing -> d_{x^2-y^2}")
print("=" * 72)
sq = lattices.square()
t, tp, mu = 1.0, -0.3, -1.0
Tq = 0.05


def eps_sq(k):
    kx, ky = k[..., 0], k[..., 1]
    return -2 * t * (np.cos(kx) + np.cos(ky)) - 4 * tp * np.cos(kx) * np.cos(ky) - mu


NQ = 64
chi_sq = chi0_grid(eps_sq, sq.B, NQ, Tq)
imax = np.unravel_index(np.argmax(chi_sq), chi_sq.shape)
qmax = (imax[0] * sq.B[0] + imax[1] * sq.B[1]) / NQ
print(f"  chi0 max = {chi_sq.max():.4f} at q = ({qmax[0]/np.pi:.3f}, {qmax[1]/np.pi:.3f}) pi;"
      f"  chi0(pi,pi) = {chi_sq[NQ//2, NQ//2]:.4f}")
U_sq = 0.95 / chi_sq.max()                     # 5 % from the Stoner instability
print(f"  U = {U_sq:.3f} t  (U chi0_max = 0.95)")
# density
kg = sq.kgrid(200, shift=True)
n_sq = 2 * fermi(eps_sq(kg), Tq).mean()
print(f"  filling n = {n_sq:.3f} electrons per site (vHs at mu = 4t' = {4*tp:.2f})")


def make_V(chi_grid, B, U):
    def Vs(q):
        c0 = interp_periodic(chi_grid, B, q)
        return U + 1.5 * U**2 * c0 / (1 - U * c0) - 0.5 * U**2 * c0 / (1 + U * c0)

    def Vt(q):
        c0 = interp_periodic(chi_grid, B, q)
        return -0.5 * U**2 * c0 / (1 - U * c0) - 0.5 * U**2 * c0 / (1 + U * c0)
    return Vs, Vt


Vs_sq, Vt_sq = make_V(chi_sq, sq.B, U_sq)
NF = 128
Mpt = np.array([np.pi, np.pi])
kf_sq, w_sq, th_sq = fermi_surface(eps_sq, Mpt, NF, lambda a: np.pi / max(abs(np.cos(a)), abs(np.sin(a))))
N0 = w_sq.sum()
print(f"  Fermi-surface DOS per spin N(0) = sum w = {N0:.4f} /t")
lam_s, gap_s, vec_s = gap_eigen(kf_sq, w_sq, Vs_sq, +1)
lam_t, gap_t, vec_t = gap_eigen(kf_sq, w_sq, Vt_sq, -1)
# discard the parity-forbidden (zero) modes: a singlet must be even, triplet odd
even = [i for i in range(NF) if abs(np.dot(vec_s[:, i], vec_s[(np.arange(NF) + NF // 2) % NF, i]) - 1) < 1e-6]
odd = [i for i in range(NF) if abs(np.dot(vec_t[:, i], vec_t[(np.arange(NF) + NF // 2) % NF, i]) + 1) < 1e-6]
lam_s, gap_s, vec_s = lam_s[even], gap_s[:, even], vec_s[:, even]
lam_t, gap_t, vec_t = lam_t[odd], gap_t[:, odd], vec_t[:, odd]

C4 = (np.arange(NF) + NF // 4) % NF             # theta -> theta + pi/2 (about M = about Gamma)
SD = (NF // 4 - 1 - np.arange(NF)) % NF          # mirror kx <-> ky : theta -> pi/2 - theta
SX = (NF // 2 - 1 - np.arange(NF)) % NF          # mirror kx -> -kx : theta -> pi - theta


def irrep_c4v(v):
    c4 = character(v[:, None], C4)
    sd = character(v[:, None], SD)
    tab = {(1, 1): "A1g (s)", (1, -1): "A2g (g)", (-1, -1): "B1g (d_x2-y2)", (-1, 1): "B2g (d_xy)"}
    return tab.get((int(round(c4)), int(round(sd))), "E/mixed")


print("  leading singlet eigenvalues and irreps:")
for i in range(4):
    print(f"     lambda = {lam_s[i]:+.4f}   {irrep_c4v(vec_s[:, i])}")
print(f"  leading triplet eigenvalue: lambda_t = {lam_t[0]:+.4f}")
check(irrep_c4v(vec_s[:, 0]) == "B1g (d_x2-y2)", "leading singlet channel is B1g d_{x^2-y^2}")
check(lam_s[0] > 0 and lam_s[0] > lam_t[0], "d-wave singlet beats every triplet channel")
# d-wave gap changes sign under q = (pi, pi): Delta(k + Q) = -Delta(k) approx, nodes on diagonals
dk = gap_s[:, 0] / np.max(np.abs(gap_s[:, 0]))
diag = [np.argmin(abs(th_sq - a)) for a in (np.pi / 4, 3 * np.pi / 4)]
print(f"  |Delta| on the zone diagonals (nodes): {np.abs(dk[diag]).max():.3f} (max 1)")
check(np.abs(dk[diag]).max() < 0.06, "d-wave nodes on the zone diagonals")
corr = np.corrcoef(dk, np.cos(kf_sq[:, 0]) - np.cos(kf_sq[:, 1]))[0, 1]
print(f"  overlap with cos kx - cos ky: {abs(corr):.3f}")

# weak coupling U -> 0: only the bare U (repulsive) is left in the s channel -> no s attraction
Vs0, _ = make_V(chi_sq, sq.B, 1e-3)
lam0, _, v0 = gap_eigen(kf_sq, w_sq, Vs0, +1)
s_ch = [i for i in range(NF) if irrep_c4v(v0[:, i]) == "A1g (s)"]
print(f"  U = 0.001: most negative s-wave eigenvalue = {lam0[s_ch].min():+.2e}  (= -U N(0) = {-1e-3*N0:+.2e})")
check(abs(lam0[s_ch].min() + 1e-3 * N0) < 1e-5, "U -> 0: s-wave eigenvalue -U N(0) (bare repulsion)")

fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
ax = axs[0]
ext = [0, 2, 0, 2]
ax.imshow(chi_sq.T, origin="lower", extent=ext, cmap="viridis")
ax.set_xlabel(r"$q_x/\pi$"); ax.set_ylabel(r"$q_y/\pi$"); ax.set_title(r"$\chi_0(\mathbf{q})$ square, $T=0.05t$")
ax = axs[1]
sc = ax.scatter(kf_sq[:, 0] / np.pi, kf_sq[:, 1] / np.pi, c=dk, cmap="RdBu_r", vmin=-1, vmax=1, s=18)
ax.set_aspect("equal"); ax.set_xlim(0, 2); ax.set_ylim(0, 2)
ax.set_title(r"leading gap: $d_{x^2-y^2}$"); ax.set_xlabel(r"$k_x/\pi$"); ax.set_ylabel(r"$k_y/\pi$")
plt.colorbar(sc, ax=ax)
ax = axs[2]
ax.plot(th_sq / np.pi, dk, label=r"$\Delta(\theta)$ RPA")
ref = np.cos(kf_sq[:, 0]) - np.cos(kf_sq[:, 1])
ax.plot(th_sq / np.pi, np.sign(corr) * ref / np.abs(ref).max(), "--", label=r"$\cos k_x-\cos k_y$")
ax.set_xlabel(r"FS angle about M ($\pi$)"); ax.set_ylabel("gap (normalised)"); ax.legend(fontsize=8)
ax.set_title(f"$\\lambda_d$ = {lam_s[0]:.3f}")
savefig(fig, CH, "square_dwave")

# =============================================================================
# B. Triangular lattice: E2 doublet and d + i d
# =============================================================================
print("=" * 72)
print("B. Triangular lattice near the van Hove filling: E2 doublet and d + i d")
print("=" * 72)
tri = lattices.triangular()
a_vec = np.array([[1, 0], [0.5, np.sqrt(3) / 2], [-0.5, np.sqrt(3) / 2]])
mu_t = 1.6                                       # vHs at E = +2t (M points), band top +3t
RATIO = 0.8                                      # U chi0_max (Stoner ratio) for the main run


def eps_tri(k):
    return -2 * t * sum(np.cos(k @ a) for a in a_vec) - mu_t


chi_tri_raw = chi0_grid(eps_tri, tri.B, 60, Tq)
# Bilinear interpolation on the oblique (B1, B2) grid is not C6v symmetric; we restore
# the exact point-group symmetry by averaging over the 12 operations of C6v.  Without
# this the E2 partners split by a few per cent (try it!).
OPS = []
for n_ in range(6):
    c_, s_ = np.cos(n_ * np.pi / 3), np.sin(n_ * np.pi / 3)
    R_ = np.array([[c_, -s_], [s_, c_]])
    OPS += [R_, R_ @ np.diag([1.0, -1.0])]


def chi_tri_sym(q):
    return sum(interp_periodic(chi_tri_raw, tri.B, q @ R_.T) for R_ in OPS) / len(OPS)


kg = tri.kgrid(150, shift=True)
n_tri = 2 * fermi(eps_tri(kg), Tq).mean()
print(f"  mu = {mu_t} t (vHs at 2t), filling n = {n_tri:.3f} per site; chi0 max = {chi_tri_raw.max():.4f}")
NF6 = 96
# rays from Gamma; the hexagonal BZ boundary is reached at r = (2pi/sqrt3) / cos(angle to nearest M)
rB = lambda a: (2 * np.pi / np.sqrt(3)) / np.cos((a % (np.pi / 3)) - np.pi / 6) * 0.999
kf_t, w_t, th_t = fermi_surface(eps_tri, np.zeros(2), NF6, rB)
half = (np.arange(NF6) + NF6 // 2) % NF6
C6 = (np.arange(NF6) + NF6 // 6) % NF6
MY = (NF6 - 1 - np.arange(NF6)) % NF6           # k_y -> -k_y : theta -> -theta


def irrep_c6v(vecs):
    """Label a 1D or 2D block of eigenvectors by its C6 and mirror (k_y -> -k_y) characters."""
    c6 = character(vecs, C6)
    my = character(vecs, MY)
    if vecs.shape[1] == 2:
        return {-1: "E2 (d)", 1: "E1 (p)"}.get(int(round(c6)), "?")
    tab = {(1, 1): "A1 (s)", (1, -1): "A2 (i)", (-1, 1): "B (f)", (-1, -1): "B (f)"}
    return tab.get((int(round(c6)), int(round(my))), "?")


def solve_tri(U):
    Vs = lambda q: (U + 1.5 * U**2 * chi_tri_sym(q) / (1 - U * chi_tri_sym(q))
                    - 0.5 * U**2 * chi_tri_sym(q) / (1 + U * chi_tri_sym(q)))
    Vt = lambda q: (-0.5 * U**2 * chi_tri_sym(q) / (1 - U * chi_tri_sym(q))
                    - 0.5 * U**2 * chi_tri_sym(q) / (1 + U * chi_tri_sym(q)))
    ls, gs, vs = gap_eigen(kf_t, w_t, Vs, +1)
    lt, gt, vt = gap_eigen(kf_t, w_t, Vt, -1)
    ev_i = [i for i in range(NF6) if abs(vs[:, i] @ vs[half, i] - 1) < 1e-6]
    od_i = [i for i in range(NF6) if abs(vt[:, i] @ vt[half, i] + 1) < 1e-6]
    return ls[ev_i], gs[:, ev_i], vs[:, ev_i], lt[od_i], gt[:, od_i], vt[:, od_i]


def leading_label(lam, vec):
    if abs(lam[0] - lam[1]) < 1e-6 * max(1, abs(lam[0])):
        return irrep_c6v(vec[:, :2])
    return irrep_c6v(vec[:, :1])


print("  channel ordering versus Stoner ratio U chi0_max (singlet; triplet):")
for r in (0.6, 0.7, 0.8, 0.9, 0.95):
    ls, _, vs, lt, _, vt = solve_tri(r / chi_tri_raw.max())
    print(f"     U chi0max = {r:.2f}: singlet {ls[0]:.4f} [{leading_label(ls, vs)}],"
          f" next {ls[2] if abs(ls[0]-ls[1]) < 1e-6 else ls[1]:.4f};  triplet {lt[0]:.4f} [{leading_label(lt, vt)}]")
U_tri = RATIO / chi_tri_raw.max()
print(f"  main run: U = {U_tri:.3f} t (U chi0_max = {RATIO})")
lam_ts, gap_ts, vec_ts, lam_tt, gap_tt, vec_tt = solve_tri(U_tri)
print("  leading singlet eigenvalues:", ", ".join(f"{x:+.4f}" for x in lam_ts[:4]))
print("  leading triplet eigenvalues:", ", ".join(f"{x:+.4f}" for x in lam_tt[:3]))
chi_C6 = character(vec_ts[:, :2], C6)
print(f"  character of C6 in the leading singlet pair: {chi_C6:+.3f}  (E2: -1, E1: +1)")
check(abs(lam_ts[0] - lam_ts[1]) < 1e-3 * abs(lam_ts[0]), "leading singlet is doubly degenerate")
check(abs(chi_C6 + 1) < 1e-3, "the degenerate pair transforms as E2 (d_{x^2-y^2}, d_xy)")
check(lam_ts[0] > lam_tt[0], "E2 singlet beats the leading triplet (f-wave / p-wave) channel")
check(lam_ts[0] > lam_ts[2], "E2 pair is the leading singlet channel at this U")

# choose the real basis: d1 ~ even under k_y -> -k_y (d_x2-y2-like), d2 odd (d_xy-like)
P = vec_ts[:, :2]
Rmy = P.T @ P[MY, :]                            # 2x2 representation of the mirror
wv, U2 = np.linalg.eigh(0.5 * (Rmy + Rmy.T))
phi1, phi2 = P @ U2[:, 1], P @ U2[:, 0]         # mirror eigenvalues +1 (d1) and -1 (d2)
d1, d2 = phi1 / np.sqrt(w_t), phi2 / np.sqrt(w_t)


def fs_avg(x):
    return np.sum(w_t * x) / np.sum(w_t)


nrm = np.sqrt(fs_avg(d1**2))
d1, d2 = d1 / nrm, d2 / np.sqrt(fs_avg(d2**2))
phases = np.linspace(0, np.pi, 61)
quart = []
for ph in phases:
    D = (d1 + np.exp(1j * ph) * d2) / np.sqrt(2)
    quart.append(fs_avg(np.abs(D) ** 4) / fs_avg(np.abs(D) ** 2) ** 2)
quart = np.array(quart)
D_chiral = (d1 + 1j * d2) / np.sqrt(2)
print(f"  <|D|^4>/<|D|^2>^2:  nematic (phase 0) = {quart[0]:.4f},  chiral (phase pi/2) = {quart[30]:.4f}")
print(f"  min |Delta| on the FS: nematic d1 = {np.min(np.abs(d1)):.3f}, chiral d+id = {np.min(np.abs(D_chiral)):.3f}")
check(np.argmin(quart) == 30, "weak-coupling quartic term is minimised by the chiral phase pi/2 (d + i d)")
check(np.min(np.abs(D_chiral)) > 0.3 and np.min(np.abs(d1)) < 0.1,
      "d + i d is nodeless on the FS while a single real d component has nodes")
# winding of the chiral gap phase around the FS: d+id has winding 2 (Chern number per spin 2 in this case)
dph = np.angle(np.roll(D_chiral, -1) / D_chiral)     # wrapped phase steps around the closed FS
wind = dph.sum() / (2 * np.pi)
print(f"  phase winding of d + i d around the Fermi surface: {wind:+.2f}")
# Harmonic content: in C6v the E2 irrep contains angular harmonics l = 2, 4, 8, 10, ...
# (l = +-2 mod 6), so d + i d can wind by +-2 or -+4 depending on which harmonic dominates.
h2 = abs(fs_avg(D_chiral * np.exp(-2j * th_t))) ** 2 + abs(fs_avg(D_chiral * np.exp(2j * th_t))) ** 2
h4 = abs(fs_avg(D_chiral * np.exp(-4j * th_t))) ** 2 + abs(fs_avg(D_chiral * np.exp(4j * th_t))) ** 2
nodes_d1 = int(np.sum(np.sign(d1) != np.sign(np.roll(d1, -1))))
print(f"  sign changes of the real partner d1 around the FS: {nodes_d1}")
print(f"  weight of l = 2 harmonics: {h2:.3f};  of l = 4 harmonics: {h4:.3f}")
check(abs(wind - round(wind)) < 1e-6 and int(round(abs(wind))) in (2, 4)
      and (int(round(wind)) % 6) in (2, 4),
      "winding is an integer = +-2 mod 6, as required for the E2 irrep")

fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
ax = axs[0]
sc = ax.scatter(kf_t[:, 0], kf_t[:, 1], c=d1, cmap="RdBu_r", s=14)
ax.set_aspect("equal"); ax.set_title(r"E2 partner 1 ($d_{x^2-y^2}$-like)")
plt.colorbar(sc, ax=ax)
ax = axs[1]
sc = ax.scatter(kf_t[:, 0], kf_t[:, 1], c=d2, cmap="RdBu_r", s=14)
ax.set_aspect("equal"); ax.set_title(r"E2 partner 2 ($d_{xy}$-like)")
plt.colorbar(sc, ax=ax)
ax = axs[2]
ax.plot(phases / np.pi, quart)
ax.set_xlabel(r"relative phase $\varphi/\pi$ of $d_1 + e^{i\varphi} d_2$")
ax.set_ylabel(r"$\langle|\Delta|^4\rangle/\langle|\Delta|^2\rangle^2$")
ax.set_title("weak-coupling quartic GL term: chiral wins")
savefig(fig, CH, "triangular_d_plus_id")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(th_t / np.pi, np.abs(D_chiral), label=r"$|d+id|$")
ax.plot(th_t / np.pi, np.abs(d1), label=r"$|d_1|$")
ax.plot(th_t / np.pi, np.abs(d2), label=r"$|d_2|$")
ax.set_xlabel(r"FS angle $\theta/\pi$"); ax.set_ylabel(r"$|\Delta(\theta)|$ (normalised)")
ax.legend(); ax.set_title("Chiral d + i d gaps the whole Fermi surface")
savefig(fig, CH, "triangular_gap_magnitude")

print(f"\nLab 20 finished in {time.time() - T0:.1f} s")
