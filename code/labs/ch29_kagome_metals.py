"""Lab 29 -- Kagome metals: sublattice interference, susceptibilities and
tri-hexagonal bond order.

Model: three-band kagome tight binding (scslib convention, a = 1, NN
distance 1/2),
    H = - t  sum_<ij>  c^dag_i c_j  - t' sum_<<ij>> c^dag_i c_j ,
per spin.  With t > 0: flat band at +2t (for t' = 0), Dirac point at K at
E = -t, van Hove points at M at E = 0 ("upper", p-type) and E = -2t
("lower", m-type).  We verify the p/m character numerically.

Parts
  A. Bands with sublattice character; vHs fillings; DOS.
  B. Sublattice-resolved Fermi surfaces at the p-type and m-type vHs.
  C. Bare static susceptibility chi0_ab(q): band-only Lindhard vs the
     sublattice-resolved matrix relevant for on-site U.  Temperature scaling
     at q = M shows log^2 growth for m-type (with weight 1/4) and only a
     single-log growth for p-type: the "sublattice interference" mechanism.
  D. Tri-hexagonal (TrH, inverse star of David) 2x2 bond order: a
     self-consistent Fock mean field with NN repulsion V at the p-type vHs,
     band unfolding onto the 1x1 zone, and the Fermi-surface gap vs momentum.

Run from the repository root:  python3 code/labs/ch29_kagome_metals.py
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")        # many small matrices:
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one thread is fastest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from scslib import lattices  # noqa: E402
from scslib.plotting import savefig, bandplot, plt  # noqa: E402

T0 = time.time()
CH = 29
lat = lattices.kagome()
A, Bv = lat.A, lat.B
a1, a2 = A
SH = lat.shells(2)
T_NN, T_NNN = 1.0, -0.05          # t and t' used in Parts A, B, D (t' illustrative)


def hk_batch(ks, t=T_NN, tp=0.0):
    """Bloch Hamiltonians for many k at once (atomic gauge, as scslib.hk)."""
    H = np.zeros((len(ks), 3, 3), complex)
    for s, ts in ((1, t), (2, tp)):
        if ts == 0.0:
            continue
        for a, b, R, d in SH[s - 1]:
            H[:, a, b] += -ts * np.exp(1j * (ks @ d))
    return H


# consistency with scslib
kt = np.array([0.7, -1.3])
assert np.allclose(hk_batch(kt[None], 1.0, 0.3)[0], lat.hk(kt, {1: 1.0, 2: 0.3}))
print("check passed: vectorised H(k) = scslib Lattice.hk with shells {1,2}")

# =============================================================================
# Part A: bands, vHs character, fillings
# =============================================================================
print("=" * 72)
print("Part A: kagome bands and van Hove singularities")
print("=" * 72)
M = np.array(lat.hs_points["M"])
K = np.array(lat.hs_points["K"])
for tp in (0.0, T_NNN):
    w, v = np.linalg.eigh(hk_batch(M[None], T_NN, tp)[0])
    print(f"t'={tp:+.2f}: energies at M = {np.round(w, 4)}")
    for n in range(3):
        print(f"     band {n}: sublattice weights (A,B,C) = {np.round(np.abs(v[:, n])**2, 3)}")
w0, v0 = np.linalg.eigh(hk_batch(M[None], 1.0, 0.0)[0])
assert np.allclose(w0, [-2, 0, 2])
assert np.isclose(np.max(np.abs(v0[:, 1]) ** 2), 1.0), "upper vHs must be sublattice-pure"
assert np.isclose(np.max(np.abs(v0[:, 0]) ** 2), 0.5), "lower vHs must be mixed"
print("check passed: upper vHs (E=0) is p-type (pure), lower vHs (E=-2t) is m-type (mixed)")

ksg = lat.kgrid(240)
Eg = np.linalg.eigvalsh(hk_batch(ksg, T_NN, T_NNN))
Eg0 = np.linalg.eigvalsh(hk_batch(ksg, 1.0, 0.0))
E_p, E_m = 0.0, float(np.linalg.eigvalsh(hk_batch(M[None], T_NN, T_NNN)[0])[0])
for lab_, EE, ep, em in (("t'=0", Eg0, 0.0, -2.0), (f"t'={T_NNN}", Eg, E_p, E_m)):
    n_p = np.mean(EE < ep)     # fraction of all states below E (= n per site per spin)
    n_m = np.mean(EE < em)
    print(f"{lab_}: filling fraction at p-vHs = {n_p:.4f}, at m-vHs = {n_m:.4f}"
          f"  (electrons per site incl. spin: {2*n_p:.4f}, {2*n_m:.4f})")
nfill_p0 = np.mean(Eg0 < 0.0)
assert abs(nfill_p0 - 5 / 12) < 3e-3 and abs(np.mean(Eg0 < -2.0) - 1 / 4) < 3e-3
print("check passed: NN-only vHs fillings are 5/12 (p-type) and 1/4 (m-type) of all states")
NFILL_P = float(np.mean(Eg < E_p))     # used in Part D

ks, x, ticks, labels = lat.kpath(["G", "K", "M", "G"], n=120)
H = hk_batch(ks, T_NN, T_NNN)
w, v = np.linalg.eigh(H)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [2, 1]})
for n in range(3):
    col = np.abs(v[:, :, n]) ** 2            # (nk, 3) -> RGB
    ax[0].scatter(x, w[:, n], c=col, s=7)
bandplot(ax[0], x, w, ticks, labels, color="k", lw=0.3)
for e, name in ((E_p, "p-type vHs"), (E_m, "m-type vHs")):
    ax[0].axhline(e, ls="--", lw=0.8, color="gray")
    ax[0].text(x[-1] * 0.72, e + 0.08, name, fontsize=9)
ax[0].set_ylabel(r"$E/t$")
ax[0].set_title(rf"kagome, $t'={T_NNN}t$; colour = (A,B,C) sublattice weight as RGB")
h, ed = np.histogram(Eg.ravel(), bins=260, density=True)
ax[1].plot(h, 0.5 * (ed[1:] + ed[:-1]), "k")
ax[1].set_xlabel("DOS (1/t)"); ax[1].set_ylim(ax[0].get_ylim())
for e in (E_p, E_m):
    ax[1].axhline(e, ls="--", lw=0.8, color="gray")
savefig(fig, CH, "kagome_bands_sublattice")

# =============================================================================
# Part B: sublattice-resolved Fermi surfaces at the two vHs
# =============================================================================
nk = 300
f = np.arange(nk) / nk - 0.5
F1, F2 = np.meshgrid(f * 2, f * 2, indexing="ij")          # two BZ-widths
kxy = np.stack([F1.ravel(), F2.ravel()], 1) @ Bv
Ef = np.linalg.eigvalsh(hk_batch(kxy, T_NN, T_NNN)).reshape(nk, nk, 3)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 5))
for axx, (band, mu, name) in zip(axs, ((1, E_p, "p-type (upper) vHs"),
                                       (0, E_m, "m-type (lower) vHs"))):
    cs = axx.contour(kxy[:, 0].reshape(nk, nk), kxy[:, 1].reshape(nk, nk),
                     Ef[..., band], levels=[mu], colors="none")
    pts = np.vstack([p for p in cs.allsegs[0] if len(p)])
    _, vv = np.linalg.eigh(hk_batch(pts, T_NN, T_NNN))
    rgb = np.abs(vv[:, :, band]) ** 2
    axx.scatter(pts[:, 0], pts[:, 1], c=rgb, s=4)
    # first Brillouin zone hexagon
    corners = [K @ np.array([[np.cos(t_), np.sin(t_)], [-np.sin(t_), np.cos(t_)]])
               for t_ in np.arange(7) * np.pi / 3]
    axx.plot(*np.array(corners).T, "k-", lw=0.8)
    axx.set_xlim(-5, 5); axx.set_ylim(-5, 5); axx.set_aspect("equal")
    axx.set_title(f"{name}, E = {mu:+.3f} t\nRGB = weight on A, B, C")
    axx.set_xlabel(r"$k_x$"); axx.set_ylabel(r"$k_y$")
savefig(fig, CH, "kagome_fs_sublattice")
print("saved sublattice-resolved Fermi surfaces")

# =============================================================================
# Part C: bare susceptibility -- sublattice interference
# =============================================================================
print("\n" + "=" * 72)
print("Part C: bare static susceptibility chi0_ab(q), t' = 0")
print("=" * 72)


def chi0(qs, mu, t=1.0, tp=0.0, n=72, beta=40.0, band_only=None):
    """Static bare susceptibility per spin.

    chi0_ab(q) = -(1/N) sum_k sum_nm u_an(k) u*_bn(k) u_bm(k+q) u*_am(k+q)
                 * [f(e_n(k)) - f(e_m(k+q))] / [e_n(k) - e_m(k+q)]
    Returns (largest eigenvalue of chi0_ab, Lindhard of band ``band_only``
    with form factors set to one)."""
    kk = lat.kgrid(n)
    e, u = np.linalg.eigh(hk_batch(kk, t, tp))
    fe = 0.5 * (1 - np.tanh(0.5 * beta * (e - mu)))
    lam, lind = [], []
    for q in qs:
        e2, u2 = np.linalg.eigh(hk_batch(kk + q, t, tp))
        f2 = 0.5 * (1 - np.tanh(0.5 * beta * (e2 - mu)))
        de = e[:, :, None] - e2[:, None, :]
        df = fe[:, :, None] - f2[:, None, :]
        small = np.abs(de) < 1e-9
        dfde = beta * fe * (1 - fe)                     # -f'(e)
        L = np.where(small, np.broadcast_to(dfde[:, :, None], de.shape),
                     -df / np.where(small, 1.0, de))
        # form factors: F^n_ab(k) = u_an(k) u*_bn(k);  G^m_ab(k+q) = u*_am u_bm
        X = np.zeros((3, 3), complex)
        for n_ in range(3):
            Fn = u[:, :, None, n_] * np.conj(u[:, None, :, n_])
            for m_ in range(3):
                Gm = np.conj(u2[:, :, None, m_]) * u2[:, None, :, m_]
                X += np.tensordot(L[:, n_, m_], Fn * Gm, axes=(0, 0))
        X /= len(kk)
        lam.append(np.linalg.eigvalsh(0.5 * (X + X.conj().T))[-1])
        if band_only is not None:
            lind.append(L[:, band_only, band_only].mean())
    return np.array(lam), np.array(lind)


# U = 0 sum-rule-like check: at q -> 0 and high T, chi0_aa -> (beta/4) * n-weighted?
# Simpler exact check: trace of chi0_ab(q) summed over a=b equals the full
# Lindhard sum of |<n k|m k+q>|^2-weighted terms; at q = 0 and band_only, the
# intraband Lindhard equals the density of states smeared by -f'.
lamG, linG = chi0([np.array([1e-7, 0.0])], 0.0, n=72, beta=10.0, band_only=1)
kk = lat.kgrid(72)
e_ = np.linalg.eigvalsh(hk_batch(kk))
fe_ = 0.5 * (1 - np.tanh(5.0 * e_[:, 1]))
assert abs(linG[0] - np.mean(10.0 * fe_ * (1 - fe_))) < 1e-6
print("check passed: q->0 intraband Lindhard = thermally smeared DOS of the band")

kpq, xq, tq, lq = lat.kpath(["G", "K", "M", "G"], n=16)
kpq = kpq.copy(); kpq[0] += 1e-7; kpq[-1] += 1e-7
res = {}
for name, mu, bnd in (("p", 0.0, 1), ("m", -2.0, 0)):
    res[name] = chi0(kpq, mu, n=72, beta=40.0, band_only=bnd)
iM = 2 * 16
print(f"q = M: p-type  lambda_max = {res['p'][0][iM]:.4f}, band Lindhard = {res['p'][1][iM]:.4f}")
print(f"q = M: m-type  lambda_max = {res['m'][0][iM]:.4f}, band Lindhard = {res['m'][1][iM]:.4f}")
assert np.allclose(res["p"][1], res["m"][1], atol=1e-6)
print("check passed: band-only Lindhard identical at the two vHs (E -> -2t - E symmetry of NN bands)")

# temperature scaling at q = M
betas = [10.0, 20.0, 40.0, 80.0]
ngr = [72, 96, 120, 168]
TP, TM, TB = [], [], []
for b_, n_ in zip(betas, ngr):
    lp, lb = chi0([M], 0.0, n=n_, beta=b_, band_only=1)
    lm, _ = chi0([M], -2.0, n=n_, beta=b_, band_only=0)
    TP.append(lp[0]); TM.append(lm[0]); TB.append(lb[0])
TP, TM, TB = map(np.array, (TP, TM, TB))
print("beta     chi_p(M)   chi_m(M)   chi_band(M)")
for b_, p_, m_, bb in zip(betas, TP, TM, TB):
    print(f"{b_:5.0f}   {p_:.4f}    {m_:.4f}    {bb:.4f}")
dP, dM, dB = np.diff(TP), np.diff(TM), np.diff(TB)
print("increments per doubling of beta:")
print("   band :", np.round(dB, 4), "  (growing: log^2 T)")
print("   m    :", np.round(dM, 4), "  ratio to band:", np.round(dM / dB, 3))
print("   p    :", np.round(dP, 4), "  (nearly constant: single log T)")
assert np.all(np.diff(dB) > 0) and np.all(np.abs(dM / dB - 0.25) < 0.03)
assert abs(dP[-1] / dP[0] - 1) < 0.1 < dB[-1] / dB[0] - 1
print("check passed: m-type inherits 1/4 of the log^2 nesting; p-type only a single log")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(xq, res["p"][0], "C3-", label=r"p-type: $\lambda_{\max}[\chi^0_{ab}]$")
ax[0].plot(xq, res["m"][0], "C0-", label=r"m-type: $\lambda_{\max}[\chi^0_{ab}]$")
ax[0].plot(xq, res["p"][1], "k--", label="band-only Lindhard (both)")
ax[0].set_xticks(tq); ax[0].set_xticklabels([l.replace("G", r"$\Gamma$") for l in lq])
ax[0].set_ylabel(r"$\chi^0(q)$ per spin (1/t)"); ax[0].legend(fontsize=8)
ax[0].set_title(r"$T=t/40$, NN kagome at the two vHs")
lnb = np.log(betas)
ax[1].plot(lnb, TB, "ko-", label="band-only")
ax[1].plot(lnb, TM, "C0s-", label="m-type")
ax[1].plot(lnb, TP, "C3^-", label="p-type")
ax[1].set_xlabel(r"$\ln(t/T)$"); ax[1].set_ylabel(r"$\chi^0(M)$")
ax[1].legend(fontsize=8); ax[1].set_title("log vs log$^2$ growth at q = M")
savefig(fig, CH, "kagome_chi0")

# =============================================================================
# Part D: tri-hexagonal bond order in a 2x2 supercell
# =============================================================================
print("\n" + "=" * 72)
print("Part D: 2x2 tri-hexagonal bond order (Fock mean field), unfolding, FS gap")
print("=" * 72)
As = 2 * A                                     # supercell vectors
Bs = 2 * np.pi * np.linalg.inv(As).T
cells = [(0, 0), (1, 0), (0, 1), (1, 1)]
pos = np.array([np.array(c) @ A + lat.basis[a] for c in cells for a in range(3)])
sub = np.array([a for c in cells for a in range(3)])
NSC = len(pos)


def reduce(r):
    """Map a position into the supercell (fractional coords in [0,1))."""
    fr = np.linalg.solve(As.T, r)
    fr = fr - np.floor(fr + 1e-7)
    return fr @ As


def same(r1, r2):
    d = np.linalg.solve(As.T, r1 - r2)
    return np.allclose(d, np.round(d), atol=1e-6)


def site_of(r):
    for i, p in enumerate(pos):
        if same(p, r):
            return i
    raise ValueError(r)


# directed NN bonds (i -> j, vector d) and their undirected bond id
bonds, mids, bid = [], [], []
for i in range(NSC):
    for a, b, R, d in SH[0]:
        if a != sub[i]:
            continue
        j = site_of(pos[i] + d)
        m = pos[i] + d / 2
        for n_, mm in enumerate(mids):
            if same(mm, m):
                bid.append(n_)
                break
        else:
            mids.append(m); bid.append(len(mids) - 1)
        bonds.append((i, j, d))
bi = np.array([b[0] for b in bonds]); bj = np.array([b[1] for b in bonds])
bd = np.array([b[2] for b in bonds]); bid = np.array(bid)
NB = len(mids)
assert NB == 24 and len(bonds) == 48


def min_dist(m, c):
    return min(np.linalg.norm(m - c + np.array(s) @ As)
               for s in [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])


# hexagons (centres (a1+a2)/2 + R) and triangles (up: (a1+a2)/6 + R,
# down: a1 - (a1+a2)/6 + R) in the supercell; membership matrices
hexc = [np.array(c) @ A + (a1 + a2) / 2 for c in cells]
upc = (a1 + a2) / 6
tric = [np.array(c) @ A + upc for c in cells] + [np.array(c) @ A + a1 - upc for c in cells]
Hm = np.array([[min_dist(m, h) < np.sqrt(3) / 4 + 1e-6 for m in mids] for h in hexc], float)
Tm = np.array([[min_dist(m, h) < 1 / (4 * np.sqrt(3)) + 1e-6 for m in mids] for h in tric], float)
assert np.all(Hm.sum(1) == 6) and np.all(Tm.sum(1) == 3) and np.all(Tm.sum(0) == 1)

# TrH pattern: strong (+1) bonds = one hexagon + the two triangles not touching it
hexb = Hm[0] > 0
far = [k for k in range(8) if (Tm[k] * hexb).sum() == 0]
assert len(far) == 2
PAT = -np.ones(NB)
PAT[hexb] = 1.0
for k in far:
    PAT[Tm[k] > 0] = 1.0
print("TrH pattern: hexagon sums", Hm @ PAT, " triangle sums", Tm @ PAT)
# pure-M content: averaging the pattern over the four primitive translations
# inside the supercell must give zero (no q = 0 component on any bond type)
for i_b in range(NB):
    tot = 0.0
    for c in cells:
        shift = np.array(c) @ A
        j_b = [n_ for n_, mm in enumerate(mids) if same(mm, mids[i_b] + shift)][0]
        tot += PAT[j_b]
    assert abs(tot) < 1e-12
print("check passed: TrH pattern contains only the three M-point components (no q = 0 part)")


# directed NNN bonds of the supercell (uniform t')
nnn = [(i, site_of(pos[i] + d), d) for i in range(NSC)
       for a, b, R, d in SH[1] if a == sub[i]]
ni = np.array([b[0] for b in nnn]); nj = np.array([b[1] for b in nnn])
nd = np.array([b[2] for b in nnn])


def h_super(Ks, tb, tp=T_NNN):
    """Supercell Bloch Hamiltonian (atomic gauge), bond amplitudes tb on NN bonds.
    NNN hopping t' is kept uniform."""
    Hs = np.zeros((len(Ks), NSC, NSC), complex)
    ph = np.exp(1j * (Ks @ bd.T))
    np.add.at(Hs, (slice(None), bi, bj), -tb[bid][None, :] * ph)
    if tp != 0.0:
        np.add.at(Hs, (slice(None), ni, nj), -tp * np.exp(1j * (Ks @ nd.T)))
    return Hs


def kgrid_super(n):
    fr = np.arange(n) / n
    return np.array([(p, q) for p in fr for q in fr]) @ Bs


# check: uniform bonds -> supercell spectrum = folded primitive spectrum
Kt = np.array([[0.31, 0.77]])
es = np.linalg.eigvalsh(h_super(Kt, np.ones(NB))[0])
Gs = [np.array(c) @ Bv / 1.0 for c in [(0, 0)]]
fold = np.sort(np.concatenate([np.linalg.eigvalsh(
    hk_batch((Kt[0] + np.array(c) @ Bs)[None], T_NN, T_NNN)[0]) for c in cells]))
assert np.allclose(np.sort(es), fold)
print("check passed: undistorted 2x2 supercell spectrum = folded 1x1 bands")


def scf(V, nfill, delta0=0.05, beta=200.0, n=24, iters=250, mix=0.5):
    """Self-consistent Fock bond order for V sum_<ij> n_i n_j.

    Effective hopping on bond b: t_b = t + V * Re <c^dag_i c_j>_b (per spin).
    The Hartree (site-charge) part is dropped -- see the chapter."""
    Ks = kgrid_super(n)
    ph = np.exp(1j * (Ks @ bd.T))
    tb = T_NN + delta0 * PAT
    for it in range(iters):
        e, u = np.linalg.eigh(h_super(Ks, tb))
        es_ = np.sort(e.ravel())
        nst = int(round(nfill * es_.size))
        mu = 0.5 * (es_[nst - 1] + es_[nst])
        fo = 0.5 * (1 - np.tanh(0.5 * beta * (e - mu)))
        chi = np.zeros(NB); cnt = np.zeros(NB)
        for n_ in range(len(bonds)):
            c = np.mean(np.sum(fo * np.conj(u[:, bi[n_], :]) * u[:, bj[n_], :], 1) * ph[:, n_])
            chi[bid[n_]] += c.real; cnt[bid[n_]] += 1
        new = T_NN + V * chi / cnt
        if np.max(np.abs(new - tb)) < 1e-8:
            break
        tb = mix * new + (1 - mix) * tb
    d = tb - tb.mean()
    D = float(d @ PAT / (PAT @ PAT))
    resid = float(np.linalg.norm(d - D * PAT) / max(np.linalg.norm(d), 1e-14))
    return tb, D, mu, it, resid


print(f"p-type vHs filling with t'={T_NNN}: {NFILL_P:.4f} of all states")
Vs = [0.4, 1.2, 1.6]
Ds = []
for V in Vs:
    tb, D, mu, it, resid = scf(V, NFILL_P)
    Ds.append(D)
    print(f"V = {V:.1f} t: TrH amplitude Delta = {D:+.4f} t, <t_b> = {tb.mean():.4f}, "
          f"mu = {mu:+.4f}, iterations = {it}, non-TrH residual = {resid:.1e}")
Ds = np.array(Ds)
assert abs(Ds[0]) < 1e-4 and abs(Ds[-1]) > 1e-3
print("check passed: bond order absent at weak V, TrH-type bond order at strong V")

# use an illustrative, visible amplitude for the spectral analysis
DELTA = 0.03
tbD = T_NN + DELTA * PAT
print(f"\nspectral analysis with fixed illustrative Delta = {DELTA} t (TrH sign)")


def unfold(kpts, tb):
    """Energies (nk, 12) and unfolded weights onto primitive k (nk, 12).

    With K = k and atomic gauge, <k,a|K,J> = (1/2) sum_{s in a} psi_J(s), so
    W_J(k) = sum_a |sum_{s in a} psi_J(s)|^2 / 4."""
    e, u = np.linalg.eigh(h_super(kpts, tb))
    W = np.zeros_like(e)
    for a in range(3):
        W += np.abs(u[:, sub == a, :].sum(1)) ** 2 / 4.0
    return e, W


eU, WU = unfold(ks, tbD)
assert np.allclose(WU.sum(1), 3.0)
e0U, W0U = unfold(ks, np.ones(NB))
for kk_, (ee, ww) in enumerate(zip(e0U, W0U)):
    if kk_ % 40:
        continue
    pe = np.sort(ee[ww > 0.5])
    assert np.allclose(pe, np.linalg.eigvalsh(hk_batch(ks[kk_][None], T_NN, T_NNN)[0]), atol=1e-8)
print("check passed: unfolded weights sum to 3; at Delta = 0 they reproduce the 1x1 bands")

# splitting of the three M-point states (fold to Gamma_s of the 2x2 zone)
eMs = np.linalg.eigvalsh(h_super(M[None], tbD)[0])
near = np.sort(eMs[np.argsort(np.abs(eMs - E_p))[:3]]) - E_p
print(f"three p-type M states at Delta={DELTA}t, relative to E_vHs:", np.round(near, 5))
g_est = (near[-1] - near[0]) / 3
print(f"pattern (-2g, +g, +g) with |g| = {g_est:.5f} t = {g_est/DELTA:.3f} Delta ; sum = {near.sum():+.1e}")
assert abs(g_est / DELTA - 2.0) < 0.05 and abs(near.sum()) < 1e-3
print("check passed: C3-symmetric 3x3 coupling of the M states, |g| = 2 Delta to first order")

# spectral function along the path
omega = np.linspace(-3.2, 2.6, 500)
eta = 0.03
Akw = np.zeros((len(ks), len(omega)))
for j in range(NSC):
    Akw += WU[:, j, None] * eta / np.pi / ((omega[None, :] - eU[:, j, None]) ** 2 + eta**2)

# Fermi-surface gap vs angle around Gamma (original FS of band 1 at E_p)
tb_, _, mu_CDW, _, _ = scf(0.0, NFILL_P, delta0=DELTA, iters=1)   # mu for fixed pattern
phis = np.linspace(0, np.pi / 3, 61)        # one sextant; M at phi = 30 deg


def kF(phi):
    lo, hi = 0.0, np.linalg.norm(M)      # FS vertices sit at the M points
    u_ = np.array([np.cos(phi), np.sin(phi)])
    f_ = lambda r: np.linalg.eigvalsh(hk_batch((r * u_)[None], T_NN, T_NNN)[0])[1] - E_p
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f_(mid) > 1e-12:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) * u_


kFs = np.array([kF(p) for p in phis])
eF, WF = unfold(kFs, tbD)
gap = np.array([np.min(np.abs(e_[w_ > 0.25] - E_p)) for e_, w_ in zip(eF, WF)])
AF = np.sum(WF * eta / np.pi / ((eF - E_p) ** 2 + eta**2), 1)
AF0 = 1.0 / (np.pi * eta)
iMphi = np.argmin(np.abs(phis - np.pi / 6))
print(f"FS gap: at M direction (phi=30 deg) = {gap[iMphi]:.4f} t; "
      f"min over FS = {gap.min():.4f} t at phi = {np.degrees(phis[np.argmin(gap)]):.1f} deg")
print(f"spectral weight at E_F relative to normal state: at M {AF[iMphi]/AF0:.3f}, "
      f"max {AF.max()/AF0:.3f}")
assert gap[iMphi] > 2 * gap.min()
print("check passed: gap is momentum dependent and largest near the M (vHs) points")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
ax[0].imshow(Akw.T, origin="lower", aspect="auto", cmap="Greys",
             extent=[x[0], x[-1], omega[0], omega[-1]], vmax=np.percentile(Akw, 99))
ax[0].set_xticks(ticks); ax[0].set_xticklabels([l.replace("G", r"$\Gamma$") for l in labels])
ax[0].axhline(E_p, color="C3", lw=0.6, ls="--")
ax[0].set_ylabel(r"$\omega/t$"); ax[0].set_title(rf"unfolded $A(k,\omega)$, TrH $\Delta={DELTA}t$")
ax[1].plot(x, eU, "C0.", ms=1.0, alpha=0.3)
ax[1].scatter(np.repeat(x, NSC), eU.ravel(), s=6 * WU.ravel(), c="k")
ax[1].set_ylim(-0.45, 0.45); ax[1].axhline(E_p, color="C3", lw=0.6, ls="--")
ax[1].set_xticks(ticks); ax[1].set_xticklabels([l.replace("G", r"$\Gamma$") for l in labels])
ax[1].set_title("zoom: dot size = unfolded weight")
ax[2].plot(np.degrees(phis), gap, "k-", label=r"gap (states with $W>0.25$)")
ax2 = ax[2].twinx()
ax2.plot(np.degrees(phis), AF / AF0, "C3--", label=r"$A(k_F,E_F)/A_0$")
ax[2].set_xlabel(r"FS angle $\phi$ (deg); M at 30$^\circ$")
ax[2].set_ylabel(r"gap / t"); ax2.set_ylabel(r"$A(k_F,E_F)/A_0$", color="C3")
ax[2].set_title("momentum-dependent FS gapping")
savefig(fig, CH, "kagome_trh_unfolded")

fig, ax = plt.subplots(figsize=(5, 3.6))
ax.plot(Vs, np.abs(Ds), "ko-")
ax.set_xlabel(r"$V/t$"); ax.set_ylabel(r"$|\Delta|/t$ (TrH component)")
ax.set_title(rf"Fock mean field at p-type vHs, $T=t/200$")
savefig(fig, CH, "kagome_trh_vs_V")

print(f"\nall checks passed; runtime {time.time()-T0:.1f} s")
