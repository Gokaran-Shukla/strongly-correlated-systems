"""Lab 15 - Beyond single-site DMFT: two-site cellular DMFT (CDMFT) with an ED solver.

What this script does
---------------------
For the half-filled one-dimensional Hubbard chain (t = 1) we compare
  * single-site DMFT (impurity + 5 bath sites, ED solver),
  * two-site cellular DMFT (2 cluster sites + 4 bath sites, ED solver),
  * the exact Bethe-ansatz (Lieb-Wu) ground state,
for the double occupancy d(U), the nearest-neighbour spin correlation and the
non-local self-energy Sigma_01(iw).  Both embedding calculations use the same
Hilbert space (6 sites, 12 spin-orbitals), so the comparison isolates the
effect of treating a non-local (inter-site) self-energy.

Why 1D: it is the hardest case for DMFT (non-local correlations are strongest)
and it has an exact solution to compare against.

Units: t = 1, hbar = k_B = 1.  Run:  python3 code/labs/ch15_beyond_dmft.py
"""
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import j0, j1

from scslib import greens
from scslib.plotting import savefig, plt

t_start = time.time()
t = 1.0

# ============================================================================
# 1. Exact benchmark: Lieb-Wu ground-state energy of the half-filled chain
# ============================================================================


def lieb_wu_energy(U):
    """E/N = -4t int_0^inf J0(x) J1(x) / (x [1 + exp(x U / 2t)]) dx."""
    if U == 0:
        return -4 * t / np.pi
    f = lambda x: j0(x) * j1(x) / (x * (1 + np.exp(x * U / (2 * t))))
    val = 0.0
    edges = np.linspace(0, 200 / max(U, 0.5) + 60, 200)
    for a, b in zip(edges[:-1], edges[1:]):
        val += quad(f, a, b, limit=200)[0]
    return -4 * t * val


def lieb_wu_docc(U, h=1e-3):
    """Hellmann-Feynman: d = <n_up n_dn> = d(E/N)/dU."""
    return (lieb_wu_energy(U + h) - lieb_wu_energy(U - h)) / (2 * h)


assert abs(lieb_wu_energy(0.0) + 4 / np.pi) < 1e-12
# strong coupling: E/N -> -4 ln2 t^2/U (Heisenberg chain with J = 4t^2/U)
e20 = lieb_wu_energy(20.0)
assert abs(e20 / (-4 * np.log(2) / 20) - 1) < 0.03
print("check passed: Lieb-Wu E(U=0) = -4t/pi; E(U=20) = %.5f vs -4 ln2/U = %.5f"
      % (e20, -4 * np.log(2) / 20))

# ============================================================================
# 2. A small, vectorised ED engine for "cluster + bath" Anderson models
# ============================================================================
NS = 6                     # total sites: correlated cluster + bath
NM = 2 * NS                # spin-orbitals; up i -> bit i, down i -> bit NS + i
POP = np.array([bin(i).count("1") for i in range(1 << NM)])
ALL = np.arange(1 << NM)
NUP = POP[ALL & ((1 << NS) - 1)]
NDN = POP[ALL >> NS]
SECTORS = {(a, b): ALL[(NUP == a) & (NDN == b)]
           for a in range(NS + 1) for b in range(NS + 1)}


_HOP_CACHE = {}


def hop_index(key, mi, mj):
    """Sparse form (rows, cols, signs) of c_mi^dag c_mj (mi != mj) in sector ``key``.
    Cached: the operator does not depend on any model parameter."""
    ck = (key, mi, mj)
    if ck not in _HOP_CACHE:
        st = SECTORS[key]
        occ_j = (st >> mj) & 1
        occ_i = (st >> mi) & 1
        sel = np.nonzero((occ_j == 1) & (occ_i == 0))[0]
        s = st[sel]
        sg = 1 - 2 * (POP[s & ((1 << mj) - 1)] % 2)          # c_mj sign
        s1 = s ^ (1 << mj)
        sg = sg * (1 - 2 * (POP[s1 & ((1 << mi) - 1)] % 2))   # c_mi^dag sign
        rows = np.searchsorted(st, s1 | (1 << mi))
        _HOP_CACHE[ck] = (rows, sel, sg.astype(float))
    return _HOP_CACHE[ck]


def hop_dense(key, mi, mj):
    rows, cols, sg = hop_index(key, mi, mj)
    n = len(SECTORS[key])
    M = np.zeros((n, n))
    M[rows, cols] = sg
    return M


def sector_H(key, h, U, corr):
    """H = sum_{ij,s} h_ij c_is^dag c_js + U sum_{i in corr} n_iup n_idn."""
    st = SECTORS[key]
    occ = lambda m: ((st >> m) & 1).astype(float)
    diag = np.zeros(len(st))
    for i in range(NS):
        diag += h[i, i] * (occ(i) + occ(NS + i))
    for i in corr:
        diag += U * occ(i) * occ(NS + i)
    H = np.diag(diag)
    for i in range(NS):
        for j in range(NS):
            if i != j and h[i, j] != 0:
                for off in (0, NS):
                    rows, cols, sg = hop_index(key, i + off, j + off)
                    H[rows, cols] += h[i, j] * sg
    return H


_CDAG_CACHE = {}


def cdag_index(key, m):
    """Sparse <(a+1,b)| c_m^dag |(a,b)> for an up-spin mode m < NS."""
    ck = (key, m)
    if ck not in _CDAG_CACHE:
        a, b = key
        st_from, st_to = SECTORS[key], SECTORS[(a + 1, b)]
        sel = np.nonzero(((st_from >> m) & 1) == 0)[0]
        s = st_from[sel]
        sg = 1 - 2 * (POP[s & ((1 << m) - 1)] % 2)
        _CDAG_CACHE[ck] = (np.searchsorted(st_to, s | (1 << m)), sel, sg.astype(float))
    return _CDAG_CACHE[ck]


def solve_ed(h, U, corr, beta, orbitals, emax=30.0):
    """Finite-temperature ED.  ``orbitals`` is a list of vectors u (length NS):
    we return Lehmann poles/weights of G_u = <c_u c_u^dag>, c_u = sum_i u_i c_i,up.
    Also returns <n_iup n_idn> for i in corr and <S_0 . S_1> (if 2 corr sites).
    Only states with Boltzmann weight > e^{-emax} enter thermal sums."""
    eig = {}
    for key, st in SECTORS.items():
        if len(st):
            w, v = np.linalg.eigh(sector_H(key, h, U, corr))
            eig[key] = (w, v)
    E0 = min(x[0][0] for x in eig.values())
    Zp = sum(np.sum(np.exp(-beta * (x[0] - E0))) for x in eig.values())
    poles = [[] for _ in orbitals]
    wts = [[] for _ in orbitals]
    docc = np.zeros(len(corr))
    ss01 = 0.0
    for (a, b), (wa, va) in eig.items():
        sa = SECTORS[(a, b)]
        pa = np.exp(-beta * (wa - E0)) / Zp
        ka = beta * (wa - E0) < emax                 # thermally relevant states
        if ka.any():
            prob = va[:, ka] ** 2
            for k, i in enumerate(corr):
                dd = (((sa >> i) & 1) * ((sa >> (NS + i)) & 1)).astype(float)
                docc[k] += pa[ka] @ (prob.T @ dd)
            if len(corr) == 2:
                i, j = corr
                szi = 0.5 * (((sa >> i) & 1) - ((sa >> (NS + i)) & 1))
                szj = 0.5 * (((sa >> j) & 1) - ((sa >> (NS + j)) & 1))
                # (c_iup^dag c_jup)(c_jdn^dag c_idn) = - S_i^+ S_j^-  (two anticommutations)
                Fl = hop_dense((a, b), i, j) @ hop_dense((a, b), NS + j, NS + i)
                O = np.diag(szi * szj) - 0.5 * (Fl + Fl.T)
                vk = va[:, ka]
                ss01 += pa[ka] @ np.einsum("ij,ik,kj->j", vk, O, vk)
        if (a + 1, b) not in eig:
            continue
        wb, vb = eig[(a + 1, b)]
        pb = np.exp(-beta * (wb - E0)) / Zp
        kb = beta * (wb - E0) < emax
        if not (ka.any() or kb.any()):
            continue
        for o, u in enumerate(orbitals):
            # sparse c_u^dag = sum_i u_i c_i^dag as one list of (row, col, value)
            R, C, X = [], [], []
            for i in range(NS):
                if u[i] != 0:
                    r_, c_, s_ = cdag_index((a, b), i)
                    R.append(r_); C.append(c_); X.append(u[i] * s_)
            R, C, X = np.concatenate(R), np.concatenate(C), np.concatenate(X)
            # weight (p_n + p_m): split into the two thermally restricted pieces
            if ka.any():           # n thermal, m arbitrary
                M = (vb[R, :] * X[:, None]).T @ va[C][:, ka]          # <m|c^dag|n>
                poles[o].append((wb[:, None] - wa[None, ka]).ravel())
                wts[o].append((M ** 2 * pa[None, ka]).ravel())
            if kb.any():           # m thermal, n arbitrary
                M = (vb[R][:, kb] * X[:, None]).T @ va[C, :]
                poles[o].append((wb[kb, None] - wa[None, :]).ravel())
                wts[o].append((M ** 2 * pb[kb, None]).ravel())
    out_p, out_w = [], []
    for o in range(len(orbitals)):
        p_, w_ = np.concatenate(poles[o]), np.concatenate(wts[o])
        k = w_ > 1e-13
        out_p.append(p_[k]); out_w.append(w_[k])
    return out_p, out_w, docc, ss01


def G_from(iw, poles, wts):
    return (wts[None, :] / (iw[:, None] - poles[None, :])).sum(1)


def hyb(iw, eps, V):
    return (V[None, :] ** 2 / (iw[:, None] - eps[None, :])).sum(1)


def fit(iw, Delta, x0, unpack, Nfit):
    sel = slice(0, Nfit)
    wgt = 1 / iw[sel].imag
    cost = lambda x: np.sum(wgt * np.abs(Delta[sel] - hyb(iw[sel], *unpack(x))) ** 2)
    r = minimize(cost, x0, method="L-BFGS-B")
    return r.x, r.fun


# --- ED engine checks ----------------------------------------------------------
# U = 0: G of an orbital equals the resolvent of the one-body matrix h.
rng = np.random.default_rng(7)
h_t = rng.normal(size=(NS, NS)); h_t = 0.3 * (h_t + h_t.T)
u_t = np.zeros(NS); u_t[0] = u_t[1] = 1 / np.sqrt(2)
pl, wt_, _, _ = solve_ed(h_t, 0.0, [0, 1], 30.0, [u_t])
iw_t = 1j * greens.matsubara(30.0, 10)
G_ex = np.array([u_t @ np.linalg.solve(z * np.eye(NS) - h_t, u_t) for z in iw_t])
assert np.max(np.abs(G_from(iw_t, pl[0], wt_[0]) - G_ex)) < 1e-10
# Isolated two-site Hubbard molecule (bath decoupled): S0.S1 -> -3/4 at large U
h_m = np.zeros((NS, NS)); h_m[0, 1] = h_m[1, 0] = -1.0
for l in range(2, NS):
    h_m[l, l] = 50.0                          # push the bath sites far away (empty)
h_m[0, 0] = h_m[1, 1] = -10.0                 # mu = U/2
_, _, d_m, ss_m = solve_ed(h_m, 20.0, [0, 1], 50.0, [u_t])
assert abs(ss_m + 0.75) < 0.01, ss_m
print("check passed: ED engine (U = 0 resolvent; two-site molecule singlet S0.S1 = %.4f)" % ss_m)

# ============================================================================
# 3. Single-site DMFT and two-site CDMFT for the half-filled chain
# ============================================================================
beta = 40.0
Nw = 300
iw = 1j * greens.matsubara(beta, Nw)
Nfit = int(5 * beta / np.pi) + 1             # fit up to w_n ~ 10 t
k1 = (np.arange(2000) + 0.5) * 2 * np.pi / 2000 - np.pi
ek1 = -2 * t * np.cos(k1)
K = (np.arange(1000) + 0.5) * np.pi / 1000 - np.pi / 2     # reduced zone of the dimerised cell


def dmft_chain(U, x0, nit=30, mix=0.6, tol=2e-4):
    """Single-site DMFT: impurity 0 + 5 bath sites, p-h symmetric bath
    (0, +-e1, +-e2), couplings (V0, V1, V1, V2, V2)."""
    mu = U / 2
    unpack = lambda x: (np.array([0.0, x[0], -x[0], x[1], -x[1]]),
                        np.array([x[2], x[3], x[3], x[4], x[4]]))
    x = np.array(x0, float)
    u0 = np.zeros(NS); u0[0] = 1.0
    Delta = hyb(iw, *unpack(x))
    for it in range(nit):
        eps, V = unpack(x)
        h = np.zeros((NS, NS)); h[0, 0] = -mu
        for l in range(5):
            h[1 + l, 1 + l] = eps[l]; h[0, 1 + l] = h[1 + l, 0] = V[l]
        (pl,), (wt,), d, _ = solve_ed(h, U, [0], beta, [u0])
        G = G_from(iw, pl, wt)
        Sig = iw + mu - hyb(iw, eps, V) - 1 / G
        Gloc = (1 / (iw[:, None] + mu - ek1[None, :] - Sig[:, None])).mean(1)
        Dnew = iw + mu - Sig - 1 / Gloc
        Delta = mix * Dnew + (1 - mix) * Delta
        xold = x
        x, cost = fit(iw, Delta, x, unpack, Nfit)
        if np.max(np.abs(x - xold)) < tol:
            break
    return {"d": d[0], "Sig": Sig, "x": x, "G": G, "cost": cost, "nit": it + 1}


def cdmft_chain(U, x0, nit=30, mix=0.6, tol=2e-4):
    """Two-site CDMFT.  Cluster sites 0,1; bonding (+) and antibonding (-)
    orbitals each couple to two bath sites.  Particle-hole symmetry maps the
    (+) bath onto the (-) bath with e -> -e, so only (e1, e2, V1, V2) are fitted."""
    mu = U / 2
    unpack = lambda x: (np.array([x[0], x[1]]), np.array([x[2], x[3]]))
    up = np.array([1, 1, 0, 0, 0, 0]) / np.sqrt(2)
    um = np.array([1, -1, 0, 0, 0, 0]) / np.sqrt(2)
    x = np.array(x0, float)
    Dp = hyb(iw, *unpack(x))
    ph = np.exp(2j * K)
    for it in range(nit):
        ep, Vp = unpack(x)
        em, Vm = -ep, Vp                       # p-h partner bath
        h = np.zeros((NS, NS))
        h[0, 0] = h[1, 1] = -mu
        h[0, 1] = h[1, 0] = -t
        for l in range(2):
            b = 2 + l                          # (+) bath sites 2, 3
            h[b, b] = ep[l]; h[0, b] = h[b, 0] = Vp[l] / np.sqrt(2); h[1, b] = h[b, 1] = Vp[l] / np.sqrt(2)
            b = 4 + l                          # (-) bath sites 4, 5
            h[b, b] = em[l]; h[0, b] = h[b, 0] = Vm[l] / np.sqrt(2); h[1, b] = h[b, 1] = -Vm[l] / np.sqrt(2)
        (plp, plm), (wtp, wtm), d, ss = solve_ed(h, U, [0, 1], beta, [up, um])
        Gp, Gm = G_from(iw, plp, wtp), G_from(iw, plm, wtm)
        # impurity G0^{-1} in the +- basis: iw + mu +- t - Delta_+-  (intra-cluster hop -t)
        Sp = iw + mu + t - hyb(iw, ep, Vp) - 1 / Gp
        Sm = iw + mu - t - hyb(iw, em, Vm) - 1 / Gm
        S00, S01 = 0.5 * (Sp + Sm), 0.5 * (Sp - Sm)
        # lattice: G_c = sum_K [ (iw+mu) - eps(K) - Sigma_c ]^{-1}, 2x2 in site basis
        #   M(K) = [[a, beta], [gamma, a]],  a = iw + mu - S00,
        #   beta = t(1 + e^{-2iK}) - S01,  gamma = t(1 + e^{2iK}) - S01
        a = iw[:, None] + mu - S00[:, None]
        bet = t * (1 + np.conj(ph))[None, :] - S01[:, None]
        gam = t * (1 + ph)[None, :] - S01[:, None]
        det = a * a - bet * gam
        G00 = (a / det).mean(1)
        G01 = (-bet / det).mean(1)
        G10 = (-gam / det).mean(1)
        assert np.max(np.abs(G01 - G10)) < 1e-10, "reflection symmetry of G_c"
        Gcp, Gcm = G00 + G01, G00 - G01
        Dp_new = iw + mu + t - Sp - 1 / Gcp
        Dp = mix * Dp_new + (1 - mix) * Dp
        xold = x
        x, cost = fit(iw, Dp, x, unpack, Nfit)
        if np.max(np.abs(x - xold)) < tol:
            break
    return {"nit": it + 1, "d": d.mean(), "S00": S00, "S01": S01, "ss01": ss, "x": x, "cost": cost,
            "Gcp": Gcp, "Gcm": Gcm}


Ulist = [1.0, 2.0, 4.0, 6.0, 8.0]
rows = []
x1 = [0.8, 2.0, 0.3, 0.5, 0.5]
x2 = [-0.8, 0.8, 0.6, 0.6]
print("\nHalf-filled Hubbard chain, beta = %.0f/t (T = %.3f t), 6-site Hilbert space" % (beta, 1 / beta))
print("   U    d_exact   d_DMFT   d_CDMFT   S0.S1_CDMFT   ImS00(iw0)  ReS01(iw0)  iterations  fit cost (DMFT, CDMFT)")
store = {}
for U in Ulist:
    r1 = dmft_chain(U, x1)
    x1 = r1["x"]
    r2 = cdmft_chain(U, x2)
    x2 = r2["x"]
    dex = lieb_wu_docc(U)
    rows.append((U, dex, r1["d"], r2["d"], r2["ss01"]))
    store[U] = (r1, r2)
    print("  %.1f   %.4f    %.4f   %.4f     %+.4f       %+.4f     %+.4f    %2d, %2d     (%.1e, %.1e)"
          % (U, dex, r1["d"], r2["d"], r2["ss01"], r2["S00"][0].imag, r2["S01"][0].real,
             r1["nit"], r2["nit"], r1["cost"], r2["cost"]))
rows = np.array(rows)
err1 = np.abs(rows[:, 2] - rows[:, 1])
err2 = np.abs(rows[:, 3] - rows[:, 1])
print("mean |d - d_exact|:  DMFT %.4f,  CDMFT %.4f" % (err1.mean(), err2.mean()))
assert err2.mean() < err1.mean(), "CDMFT should improve on DMFT in 1D"
assert np.all(np.diff(rows[:, 3]) < 0) and np.all(np.diff(rows[:, 1]) < 0)
assert rows[-1, 4] < -0.3, "strong nearest-neighbour singlet correlations at large U"
print("check passed: CDMFT is closer to the exact d(U) than single-site DMFT")
print("check passed: d(U) decreases monotonically; S0.S1 < -0.3 at U = 8t "
      "(Heisenberg chain value -ln2 + 1/4 = %.4f)" % (-np.log(2) + 0.25))

# ============================================================================
# 4. Figures
# ============================================================================
Uf = np.linspace(0.05, 9, 60)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(Uf, [lieb_wu_docc(u) for u in Uf], "k-", label="exact (Bethe ansatz, T = 0)")
ax[0].plot(rows[:, 0], rows[:, 2], "o--", label="single-site DMFT (ED, 5 bath)")
ax[0].plot(rows[:, 0], rows[:, 3], "s-", label="2-site CDMFT (ED, 4 bath)")
ax[0].set_xlabel("$U/t$"); ax[0].set_ylabel(r"$d=\langle n_\uparrow n_\downarrow\rangle$")
ax[0].set_title("1D Hubbard chain, half filling"); ax[0].legend(fontsize=8)
for U, c in zip([2.0, 4.0, 8.0], ["C0", "C1", "C2"]):
    r1, r2 = store[U]
    wn = iw.imag[:40]
    ax[1].plot(wn, -r1["Sig"][:40].imag, "o", ms=3, color=c, label=f"DMFT  -Im Σ, U={U}")
    ax[1].plot(wn, -r2["S00"][:40].imag, "-", color=c, label=f"CDMFT -Im Σ00, U={U}")
    ax[1].plot(wn, -r2["S01"][:40].real, ":", color=c, label=f"CDMFT -Re Σ01, U={U}")
ax[1].set_xlabel(r"$\omega_n/t$"); ax[1].set_ylabel("self-energy")
ax[1].set_ylim(0, 6)
ax[1].set_title("local vs non-local self-energy\n(DMFT at U=8 is insulating: its -Im Sigma diverges as w_n -> 0)", fontsize=10)
ax[1].legend(fontsize=6, ncol=1)
savefig(fig, 15, "cdmft_vs_dmft_1d")

print("\ntotal runtime %.1f s" % (time.time() - t_start))
