"""Lab 17 -- Multi-orbital RPA: nesting, van Hove points and kagome sublattice interference.

Run from the repository root:

    python3 code/labs/ch17_rpa_instabilities.py

What the script does
--------------------
1. Sublattice character of the kagome Fermi surface at the two van Hove
   fillings (H = -t sum c^dag c, t = 1):
       p-type ("pure")  vHs at E = 0,   n = 5/12,
       m-type ("mixed") vHs at E = -2t, n = 3/12.
2. Generic static bubble chi_{ll'}(q) = <O_l(q) O_l'(q)^dag> for any set of
   one-body operators O_l(q) = sum_k c^dag_{k-q} F^l(k) c_k (site densities,
   real bond operators, bond currents), with the compressibility sum rule.
3. Maps of the largest eigenvalue of the sublattice density bubble chi0(q)
   over the Brillouin zone at both fillings and for the square lattice at
   half filling; critical on-site U of the spin channel, U_c = 1/max lambda.
4. Charge channels with nearest-neighbour V:
       site CDW (Hartree):  det[1 + (U + 2 V(q)) chi0(q)] = 0,
       bond order (Fock):   (V/2) lambda_max[chi_B(q)] = 1,
       loop currents:       (V/2) lambda_max[chi_J(q)] = 1,
   critical V at q = M for both fillings, and the character of the leading
   eigenvectors.
5. Temperature dependence of lambda_max: log^2 (perfect nesting + vHs) for the
   square lattice versus the sublattice-suppressed growth on kagome.

Conventions: hbar = k_B = 1, energies in units of t; chi is per spin and per
unit cell; Bloch Hamiltonians in the atomic gauge.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scslib import lattices, fock, greens  # noqa: F401
from scslib.plotting import savefig, bandplot, plt

T0 = time.time()


def check(cond, msg):
    assert cond, "CHECK FAILED: " + msg
    print("  check passed:", msg)


def fermi(e, T):
    return 0.5 * (1.0 - np.tanh(0.5 * np.asarray(e) / T))


# ----------------------------------------------------------------- models
kag = lattices.kagome()
sq = lattices.square()
BONDS = kag.shells(1)[0]                       # 12 directed NN bonds per cell (a, b, R, delta)
UNDIR = [(a, b, d) for a, b, R, d in BONDS if a < b]   # 6 undirected bonds per cell
assert len(UNDIR) == 6


def hk_kagome(ks, t=1.0):
    ks = np.atleast_2d(ks)
    H = np.zeros((len(ks), 3, 3), complex)
    for a, b, R, d in BONDS:
        H[:, a, b] += -t * np.exp(1j * ks @ d)
    return H


def hk_square(ks, t=1.0, tp=0.0):
    ks = np.atleast_2d(ks)
    e = -2 * t * (np.cos(ks[:, 0]) + np.cos(ks[:, 1])) - 4 * tp * np.cos(ks[:, 0]) * np.cos(ks[:, 1])
    return e[:, None, None].astype(complex)


def _bubble_core(e1, u1, e2, u2, Fk, mu, T, nk):
    f1, f2 = fermi(e1 - mu, T), fermi(e2 - mu, T)
    A = np.einsum("kam,lkab,kbn->lkmn", u2.conj(), Fk, u1, optimize=True)
    de = e1[:, None, :] - e2[:, :, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (f2[:, :, None] - f1[:, None, :]) / de
    fn = np.broadcast_to(f1[:, None, :], de.shape)
    w = np.where(np.abs(de) < 1e-9, fn * (1 - fn) / T, w)
    X = A.reshape(A.shape[0], -1)
    return (X * w.reshape(-1)) @ X.conj().T / nk


def bubble(hk, ks, q, F, mu, T):
    """Static bubble chi_{ll'}(q) = (1/N) sum_k sum_{mn} A^l_mn conj(A^l'_mn) w_mn,

        A^l_mn(k) = sum_ab conj(u^m_a(k-q)) F^l_ab(k, q) u^n_b(k),
        w_mn(k)   = [f(e_m(k-q)) - f(e_n(k))] / [e_n(k) - e_m(k-q)]  (>= 0),

    for operators O_l(q) = sum_k c^dag_{k-q} F^l(k, q) c_k.  F(ks, q) returns
    an array (nops, Nk, norb, norb).  Diagonalises H at k and k - q."""
    e1, u1 = np.linalg.eigh(hk(ks))
    e2, u2 = np.linalg.eigh(hk(ks - q))
    return _bubble_core(e1, u1, e2, u2, F(ks, q), mu, T, len(ks))


class GridBubble:
    """Same bubble for q on the k grid: eigenvectors are computed once and the
    k - q states are obtained by an index shift plus the atomic-gauge phase
    u_a(k + G) = exp(-i G.r_a) u_a(k)."""

    def __init__(self, hk, lat, n, pos):
        self.n, self.lat, self.pos = n, lat, np.asarray(pos)
        f = np.arange(n)
        self.I1, self.I2 = [x.ravel() for x in np.meshgrid(f, f, indexing="ij")]
        self.ks = np.column_stack([self.I1, self.I2]) / n @ lat.B
        self.e, self.u = np.linalg.eigh(hk(self.ks))

    def q_of(self, j1, j2):
        return np.array([j1, j2]) / self.n @ self.lat.B

    def __call__(self, j1, j2, F, mu, T):
        n = self.n
        i1, i2 = self.I1 - j1, self.I2 - j2              # k - q in grid units
        G = np.column_stack([np.floor_divide(i1, n), np.floor_divide(i2, n)]) @ self.lat.B
        idx = np.mod(i1, n) * n + np.mod(i2, n)
        ph = np.exp(-1j * G @ self.pos.T)                # (Nk, norb)
        u2 = ph[:, :, None] * self.u[idx]
        q = self.q_of(j1, j2)
        return _bubble_core(self.e, self.u, self.e[idx], u2, F(self.ks, q), mu, T, len(self.ks))


def F_density(norb):
    def F(ks, q):
        out = np.zeros((norb, len(ks), norb, norb), complex)
        for a in range(norb):
            out[a, :, a, a] = 1.0
        return out
    return F


def F_bonds(kind="real"):
    """Real bond operators B_l = sum_R e^{-iq(R+c_l)} (c^dag_a c_b + h.c.) or
    bond currents J_l = i(c^dag_a c_b - h.c.), c_l = bond centre."""
    ph = 1.0 if kind == "real" else 1j

    def F(ks, q):
        out = np.zeros((6, len(ks), 3, 3), complex)
        for l, (a, b, d) in enumerate(UNDIR):
            ex = np.exp(1j * (ks - q / 2) @ d)
            out[l, :, a, b] = ph * ex
            out[l, :, b, a] = np.conj(ph) * ex.conj()
        return out
    return F


def V_of_q(q, V=1.0):
    """NN interaction in the convention paired with chi(q) = <rho(q) rho(q)^dag>:
    V_ab(q) = sum_{delta: a->b} V exp(-i q.delta)  (see Chapter 16, Lab 16)."""
    M = np.zeros((3, 3), complex)
    for a, b, R, d in BONDS:
        M[a, b] += V * np.exp(-1j * q @ d)
    return M


def kgrid(lat, n):
    f = np.arange(n) / n
    return np.array([[x, y] for x in f for y in f]) @ lat.B


FILL = {"p": 0.0, "m": -2.0}           # chemical potentials of the two vHs
NAMES = {"p": "p-type vHs (E=0, n=5/12)", "m": "m-type vHs (E=-2t, n=3/12)"}
kM = np.array(kag.hs_points["M"])
kK = np.array(kag.hs_points["K"])

# =============================================================================
# 1. Fermi-surface sublattice character
# =============================================================================
print("=" * 72)
print("1. Sublattice character of the M-point states and the Fermi surface")
print("=" * 72)
eM, uM = np.linalg.eigh(hk_kagome(kM)[0])
for i, e in enumerate(eM):
    print(f"  M-point state E = {e:+.3f} t : sublattice weights {np.round(np.abs(uM[:, i]) ** 2, 3)}")
check(np.isclose(np.max(np.abs(uM[:, 1]) ** 2), 1.0), "E = 0 state at M lives on ONE sublattice (p-type)")
check(np.isclose(np.sort(np.abs(uM[:, 0]) ** 2)[-2:], 0.5).all(),
      "E = -2t state at M is shared by TWO sublattices (m-type)")

kfs = kgrid(kag, 180)
efs, ufs = np.linalg.eigh(hk_kagome(kfs))
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
cols = np.array([[0.85, 0.1, 0.1], [0.1, 0.6, 0.1], [0.1, 0.2, 0.9]])
for ax, key in zip(axes, ["p", "m"]):
    mu = FILL[key]
    for nb_ in range(3):
        sel = np.abs(efs[:, nb_] - mu) < 0.04
        w = np.abs(ufs[sel, :, nb_]) ** 2
        kk = kfs[sel]
        for G in [np.zeros(2), -kag.B[0], -kag.B[1], -kag.B[0] - kag.B[1]]:
            ax.scatter(kk[:, 0] + G[0], kk[:, 1] + G[1], c=w @ cols, s=1.5)
    hexv = np.array([[4 * np.pi / 3 * np.cos(np.pi / 3 * j), 4 * np.pi / 3 * np.sin(np.pi / 3 * j)]
                     for j in range(7)])
    ax.plot(hexv[:, 0], hexv[:, 1], "k-", lw=0.8)
    ax.set_xlim(-4.5, 4.5); ax.set_ylim(-4.2, 4.2); ax.set_aspect("equal")
    ax.set_title(NAMES[key] + "\nred/green/blue = sublattice A/B/C", fontsize=10)
savefig(fig, 17, "kagome_fs_sublattice")

# =============================================================================
# 2. Bubble checks
# =============================================================================
print("=" * 72)
print("2. Bubble machinery: sum rule, Hermiticity, positivity, gauge")
print("=" * 72)
T = 0.05
NK = 60                                    # divisible by 6: K and M lie on the grid
GBk = GridBubble(hk_kagome, kag, NK, kag.basis)
GBs = GridBubble(hk_square, sq, 120, [[0.0, 0.0]])
JM = (NK // 2, NK // 2)                    # grid coordinates of M
check(np.allclose(GBk.q_of(*JM), kM), "M = (1/2, 1/2) in reciprocal-lattice coordinates")
for key in ["p", "m"]:
    mu = FILL[key]
    chi_q0 = GBk(0, 0, F_density(3), mu, T)
    dos = np.sum(fermi(GBk.e - mu, T) * (1 - fermi(GBk.e - mu, T)) / T) / len(GBk.ks)
    print(f"  {NAMES[key]}: sum_ab chi_ab(0) = {np.sum(chi_q0).real:.5f}, thermal DOS = {dos:.5f}")
    check(abs(np.sum(chi_q0).real - dos) < 1e-10, "compressibility sum rule " + key)
chiM = GBk(*JM, F_density(3), 0.0, T)
chiM_direct = bubble(hk_kagome, GBk.ks, kM, F_density(3), 0.0, T)
check(np.allclose(chiM, chiM_direct, atol=1e-12), "grid shift + gauge phase = direct diagonalisation at k - q")
chiB_g = GBk(*JM, F_bonds("real"), 0.0, T)
chiB_d = bubble(hk_kagome, GBk.ks, kM, F_bonds("real"), 0.0, T)
check(np.allclose(chiB_g, chiB_d, atol=1e-12), "same for the bond operators")
check(np.allclose(chiM, chiM.conj().T) and np.linalg.eigvalsh(chiM).min() > -1e-12,
      "chi0(M) Hermitian and positive semi-definite")

# =============================================================================
# 3. chi0(q) maps and the spin channel
# =============================================================================
print("=" * 72)
print("3. lambda_max[chi0(q)] maps, spin-channel critical U")
print("=" * 72)


def fold_hex(q, lat):
    """All images q + G lying in a slightly enlarged first Brillouin zone."""
    out = []
    for m1 in (-1, 0, 1):
        for m2 in (-1, 0, 1):
            qq = q + m1 * lat.B[0] + m2 * lat.B[1]
            if lat.name == "kagome":
                r = 2 * np.pi / np.sqrt(3) * 1.04
                ok = all(abs(qq @ np.array([np.cos(np.pi / 6 + j * np.pi / 3),
                                             np.sin(np.pi / 6 + j * np.pi / 3)])) <= r for j in range(3))
            else:
                ok = np.all(np.abs(qq) <= np.pi * 1.04)
            if ok:
                out.append(qq)
    return out


step = 4
jgrid = [(j1, j2) for j1 in range(0, NK, step) for j2 in range(0, NK, step)]
lam_maps = {}
for key in ["p", "m"]:
    pts = []
    for j1, j2 in jgrid:
        lmax = np.linalg.eigvalsh(GBk(j1, j2, F_density(3), FILL[key], T))[-1]
        for qq in fold_hex(GBk.q_of(j1, j2), kag):
            pts.append((qq[0], qq[1], lmax))
    lam_maps[key] = np.array(pts)
pts = []
for j1 in range(0, 120, 6):
    for j2 in range(0, 120, 6):
        lmax = GBs(j1, j2, F_density(1), 0.0, T)[0, 0].real
        for qq in fold_hex(GBs.q_of(j1, j2), sq):
            pts.append((qq[0], qq[1], lmax))
lam_sqmap = np.array(pts)

# path Gamma-K-M-Gamma on the grid (K = (2/3, 1/3), M = (1/2, 1/2))
kp_idx = ([(2 * j, j) for j in range(20)] + [(40 - j, 20 + j) for j in range(10)]
          + [(30 - j, 30 - j) for j in range(31)])
kpath = np.array([GBk.q_of(*j) for j in kp_idx])
xk = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(kpath, axis=0), axis=1))])
tk = [xk[0], xk[20], xk[30], xk[-1]]
sp_idx = [(j, 0) for j in range(60)] + [(60, j) for j in range(60)] + [(60 - j, 60 - j) for j in range(61)]
spath = np.array([GBs.q_of(*j) for j in sp_idx])
xs_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(spath, axis=0), axis=1))])
ts_ = [xs_[0], xs_[60], xs_[120], xs_[-1]]
lam_path = {key: np.array([np.linalg.eigvalsh(GBk(*j, F_density(3), FILL[key], T))[-1]
                           for j in kp_idx]) for key in ["p", "m"]}
lam_spath = np.array([GBs(*j, F_density(1), 0.0, T)[0, 0].real for j in sp_idx])

Uc = {}
for key in ["p", "m"]:
    im_ = np.argmax(lam_maps[key][:, 2]); ip = np.argmax(lam_path[key])
    if lam_maps[key][im_, 2] >= lam_path[key][ip]:
        best, qbest = lam_maps[key][im_, 2], lam_maps[key][im_, :2]
    else:
        best, qbest = lam_path[key][ip], kpath[ip]
    Uc[key] = 1 / best
    print(f"  {NAMES[key]}: max lambda = {best:.4f} at q = ({qbest[0]:+.3f}, {qbest[1]:+.3f}),"
          f" |q| = {np.linalg.norm(qbest):.3f};  U_c(spin) = {Uc[key]:.3f} t")
lsq = max(lam_sqmap[:, 2].max(), lam_spath.max())
Uc["sq"] = 1 / lsq
iQ = 120
print(f"  square lattice, half filling: chi0(pi,pi) = {lam_spath[iQ]:.4f}, max = {lsq:.4f};"
      f"  U_c(spin) = {Uc['sq']:.3f} t  (bandwidth 8t)")
iM = 30
ratio_M = lam_path["p"][iM] / lam_path["m"][iM]
print(f"  lambda_max[chi0(M)]: p-type {lam_path['p'][iM]:.4f}, m-type {lam_path['m'][iM]:.4f},"
      f" ratio p/m = {ratio_M:.3f};  lambda_max chi0(Gamma): p {lam_path['p'][0]:.4f}, m {lam_path['m'][0]:.4f}")
nest = {key: lam_path[key][iM] / lam_path[key][0] for key in ["p", "m"]}
nest["sq"] = lam_spath[iQ] / lam_spath[0]
print(f"  nesting enhancement lambda(M or Q) / lambda(Gamma): kagome-p {nest['p']:.4f},"
      f" kagome-m {nest['m']:.4f}, square {nest['sq']:.4f}")
check(abs(nest["p"] - 1) < 1e-3, "p-type kagome: NO nesting enhancement of the on-site channel at M"
      " (sublattice interference)")
check(nest["m"] > nest["p"] and nest["sq"] > nest["m"],
      "nesting enhancement: square > kagome m-type > kagome p-type")
check(np.argmax(lam_spath) == iQ, "square lattice: chi0 peaks at Q = (pi, pi) (perfect nesting)")
check(Uc["sq"] < Uc["p"], "nesting + vHs make the square lattice far more unstable than p-type kagome")

fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
for a_, key in zip(ax[:2], ["p", "m"]):
    d = lam_maps[key]
    im = a_.tripcolor(d[:, 0], d[:, 1], d[:, 2], shading="gouraud", cmap="magma")
    a_.set_aspect("equal"); a_.set_title(r"$\lambda_{\max}[\chi_0(q)]$, " + NAMES[key], fontsize=9)
    a_.set_xlim(-4.3, 4.3); a_.set_ylim(-3.8, 3.8)
    plt.colorbar(im, ax=a_, shrink=0.8)
    for lab, pnt in kag.hs_points.items():
        a_.plot(*pnt, "c+", ms=9)
d = lam_sqmap
im = ax[2].tripcolor(d[:, 0], d[:, 1], d[:, 2], shading="gouraud", cmap="magma")
ax[2].set_aspect("equal"); ax[2].set_xlim(-np.pi, np.pi); ax[2].set_ylim(-np.pi, np.pi)
ax[2].set_title(r"$\chi_0(q)$, square lattice, $\mu=0$", fontsize=9)
plt.colorbar(im, ax=ax[2], shrink=0.8)
savefig(fig, 17, "chi0_maps")

# =============================================================================
# 4. Charge channels with NN V: site CDW vs bond order vs loop currents
# =============================================================================
print("=" * 72)
print("4. Charge channels with nearest-neighbour V at q = M")
print("=" * 72)


BLAB = ["ABC"[a] + "ABC"[b] for a, b, d in UNDIR]


def U_cross(chiD, Vc_bond, q=kM):
    """on-site U above which the site CDW needs a larger V than the bond order."""
    lo, hi = 0.0, 50.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        (lo, hi) = (mid, hi) if lam_site(chiD, q, mid, Vc_bond)[0] >= 1 else (lo, mid)
    return hi


def lam_site(chi, q, U, V):
    """largest eigenvalue of -chi^1/2 (U + 2V(q)) chi^1/2 ; instability when it reaches 1."""
    w, v = np.linalg.eigh(chi)
    s_ = v @ np.diag(np.sqrt(np.clip(w, 0, None))) @ v.conj().T
    M = U * np.eye(3) + 2 * V_of_q(q, V)
    ev, evec = np.linalg.eigh(-s_ @ M @ s_)
    return ev[-1], evec[:, -1]


results = {}
for key in ["p", "m"]:
    mu = FILL[key]
    chiD = GBk(*JM, F_density(3), mu, T)
    chiB = GBk(*JM, F_bonds("real"), mu, T)
    chiJ = GBk(*JM, F_bonds("imag"), mu, T)
    lb, vb = np.linalg.eigh(chiB)
    lj, vj = np.linalg.eigh(chiJ)
    Vc_bond, Vc_curr = 2 / lb[-1], 2 / lj[-1]
    Vc_site = {}
    for U in (0.0, 2.0, 4.0):
        lo, hi = 0.0, 40.0
        if lam_site(chiD, kM, U, hi)[0] < 1:
            Vc_site[U] = np.inf
        else:
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                (lo, hi) = (mid, hi) if lam_site(chiD, kM, U, mid)[0] < 1 else (lo, mid)
            Vc_site[U] = hi
    sw = np.abs(lam_site(chiD, kM, 0.0, Vc_site[0.0])[1]) ** 2 if np.isfinite(Vc_site[0.0]) else None
    results[key] = dict(Vc_bond=Vc_bond, Vc_curr=Vc_curr, Vc_site=Vc_site, vb=vb[:, -1],
                        lb=lb[-1], lj=lj[-1], lD=np.linalg.eigvalsh(chiD)[-1])
    print(f"  {NAMES[key]}:")
    print(f"     lambda_max chi0(M)  = {results[key]['lD']:.4f} -> U_c(spin at M) = {1 / results[key]['lD']:.3f} t")
    print(f"     lambda_max chi_B(M) = {lb[-1]:.4f} -> V_c(bond order)    = {Vc_bond:.3f} t")
    print(f"     lambda_max chi_J(M) = {lj[-1]:.4f} -> V_c(loop currents) = {Vc_curr:.3f} t")
    print(f"     site CDW at M: V_c = {Vc_site[0.0]:.3f} t (U = 0), {Vc_site[2.0]:.3f} t (U = 2t),"
          f" {Vc_site[4.0]:.3f} t (U = 4t)")
    Ustar = U_cross(chiD, Vc_bond)
    results[key]["Ustar"] = Ustar
    print(f"     bond order preempts site CDW for U > U* = {Ustar:.3f} t")
    wts = np.abs(vb[:, -1]) ** 2
    print("     leading bond eigenvector |c_l|^2 on bonds", " ".join(BLAB), ":",
          " ".join(f"{x:.3f}" for x in wts))
    if sw is not None:
        print("     site-CDW eigenvector sublattice weights:", " ".join(f"{x:.3f}" for x in sw))
check(results["p"]["Vc_bond"] < results["p"]["Vc_site"][4.0],
      "p-type vHs: bond order needs a smaller V than site CDW once U = 4t")
check(np.isclose(results["p"]["Vc_site"][4.0] - results["p"]["Vc_site"][0.0], 1.0, atol=1e-6),
      "site CDW at M: V_c(U) = V_c(0) + U/4 (eigenvector of V(M) with eigenvalue -2V)")
bwt = np.abs(results["p"]["vb"]) ** 2
check(sum(bwt[l] for l in range(6) if BLAB[l] == "BC") > 0.99,
      "p-type: the leading bond order at M (patch on A) lives on the B-C bonds (>99%)")
check(results["p"]["Vc_bond"] < results["m"]["Vc_bond"],
      "bond-order channel is stronger at the p-type than at the m-type vHs")
check(results["p"]["Vc_site"][2.0] > results["p"]["Vc_site"][0.0],
      "on-site U opposes site-centred charge order")

lamB_path = {key: np.array([np.linalg.eigvalsh(GBk(*j, F_bonds("real"), FILL[key], T))[-1]
                            for j in kp_idx]) for key in ["p", "m"]}
lamJ_path = np.array([np.linalg.eigvalsh(GBk(*j, F_bonds("imag"), 0.0, T))[-1] for j in kp_idx])
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for key, st in [("p", "-"), ("m", "--")]:
    ax[0].plot(xk, lam_path[key], st, label=NAMES[key])
    ax[1].plot(xk, lamB_path[key], st, label=NAMES[key] + ", real bonds")
ax[1].plot(xk, lamJ_path, ":", label="p-type, bond currents")
for a_ in ax[:2]:
    a_.set_xticks(tk); a_.set_xticklabels([r"$\Gamma$", "K", "M", r"$\Gamma$"]); a_.legend(fontsize=7)
ax[0].set_title(r"site-density channel $\lambda_{\max}[\chi_0(q)]$")
ax[1].set_title(r"bond channel $\lambda_{\max}[\chi_B(q)]$")
ax[2].plot(xs_, lam_spath, "k-")
ax[2].set_xticks(ts_); ax[2].set_xticklabels([r"$\Gamma$", "X", "M", r"$\Gamma$"])
ax[2].set_title(r"square lattice $\chi_0(q)$, $\mu=0$")
savefig(fig, 17, "chi_paths")

fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
cvec = results["p"]["vb"]
segs = []
for c1 in range(3):
    for c2 in range(3):
        R = c1 * kag.A[0] + c2 * kag.A[1]
        for l, (a, b, d) in enumerate(UNDIR):
            ra = R + kag.basis[a]
            segs.append((ra, d, cvec[l] * np.exp(1j * kM @ (ra + d / 2))))
amax = max(segs, key=lambda x: abs(x[2]))[2]
gph = np.conj(amax) / abs(amax)               # global phase: makes the modulation real
for ra, d, z in segs:
    amp = np.real(z * gph) / abs(amax)
    ax[0].plot([ra[0], ra[0] + d[0]], [ra[1], ra[1] + d[1]],
               color="C3" if amp > 1e-6 else ("C0" if amp < -1e-6 else "0.7"),
               lw=0.6 + 4 * abs(amp))
ax[0].set_aspect("equal"); ax[0].axis("off")
ax[0].set_title("leading real-bond eigenvector at $M$ (p-type)\nred / blue = opposite sign of"
                r" $\delta\langle c^\dagger c\rangle$, width = amplitude", fontsize=9)
labels_ = ["bond order", "loop current", "site CDW (U=4t)"]
xx = np.arange(3)
for j, key in enumerate(["p", "m"]):
    r_ = results[key]
    vals = [r_["Vc_bond"], r_["Vc_curr"], min(r_["Vc_site"][4.0], 40)]
    ax[1].bar(xx + 0.38 * (j - 0.5), vals, 0.38, label=NAMES[key])
ax[1].set_xticks(xx); ax[1].set_xticklabels(labels_); ax[1].set_ylabel(r"critical $V/t$ at $q=M$")
ax[1].legend(fontsize=8); ax[1].set_title(f"RPA/HF critical V, T = {T}t")
savefig(fig, 17, "kagome_bond_order")

# =============================================================================
# 5. Temperature dependence: log^2 versus sublattice-suppressed growth
# =============================================================================
print("=" * 72)
print("5. Temperature dependence of the leading eigenvalues")
print("=" * 72)
GBk96 = GridBubble(hk_kagome, kag, 96, kag.basis)
GBs240 = GridBubble(hk_square, sq, 240, [[0.0, 0.0]])
Ts = [0.2, 0.1, 0.05, 0.025]
rows = []
for Tt in Ts:
    G_ = GBk if Tt >= 0.05 else GBk96
    jm = (G_.n // 2, G_.n // 2)
    l_sq = GBs240(120, 120, F_density(1), 0.0, Tt)[0, 0].real
    l_pM = np.linalg.eigvalsh(G_(*jm, F_density(3), 0.0, Tt))[-1]
    l_mM = np.linalg.eigvalsh(G_(*jm, F_density(3), -2.0, Tt))[-1]
    l_pB = np.linalg.eigvalsh(G_(*jm, F_bonds("real"), 0.0, Tt))[-1]
    Us = U_cross(G_(*jm, F_density(3), 0.0, Tt), 2 / l_pB)
    rows.append((Tt, l_sq, l_pM, l_mM, l_pB, Us))
    print(f"  T = {Tt:5.3f}: square chi0(Q) = {l_sq:.4f} | kagome chi0(M): p {l_pM:.4f},"
          f" m {l_mM:.4f} | p-type chi_B(M) = {l_pB:.4f} | U* = {Us:.3f} t")
rows = np.array(rows)
growth = rows[-1, 1:5] / rows[0, 1:5]
print("  growth factor from T = 0.2 to 0.025:",
      f"square {growth[0]:.2f}, kagome-p site {growth[1]:.2f}, kagome-m site {growth[2]:.2f},"
      f" kagome-p bond {growth[3]:.2f}")
check(growth[0] > growth[1], "square-lattice chi0(Q) grows faster (log^2) than p-type kagome chi0(M)")
check(growth[3] > growth[1], "p-type kagome: bond channel grows faster than the on-site channel")
check(rows[-1, 5] < rows[0, 5], "U* (bond order beats site CDW) decreases on cooling")

fig, ax = plt.subplots(figsize=(5.6, 4))
lt = np.log(1 / rows[:, 0])
for j, lab in enumerate(["square $\\chi_0(Q)$", "kagome-p site $\\chi_0(M)$",
                         "kagome-m site $\\chi_0(M)$", "kagome-p bond $\\chi_B(M)$"]):
    ax.plot(lt, rows[:, j + 1], "o-", label=lab)
ax2 = ax.twinx(); ax2.plot(lt, rows[:, 5], "k--", label="U* (right axis)"); ax2.set_ylabel(r"$U^*/t$")
ax2.grid(False); ax2.legend(loc="center right", fontsize=8)
ax.set_xlabel(r"$\ln(t/T)$"); ax.set_ylabel(r"$\lambda_{\max}$ (per spin, per cell)")
ax.legend(fontsize=8); ax.set_title("growth of the leading bubbles")
savefig(fig, 17, "chi_vs_T")

print(f"\nLab 17 finished in {time.time() - T0:.1f} s")
