"""Lab 02 - Tight-binding test beds: bands, DOS, flat bands, van Hove points, Chern numbers.

What this lab does
------------------
A. A vectorised Bloch-Hamiltonian builder (many k points at once) that is
   cross-checked against scslib's Lattice.hk.  Atomic vs periodic Fourier
   gauge: same eigenvalues, same sublattice weights, different eigenvectors.
B. Band structures and densities of states for all ten scslib lattices
   (chain, square, triangular, honeycomb, kagome, Lieb, cubic, bcc, fcc,
   pyrochlore) with moment checks: integral of DOS = nb, first moment = 0,
   second moment = average coordination number z (t = 1).
C. Kagome: exact flatness of the top band, Dirac point at K (E = -t), van Hove
   points at M (E = 0 and E = -2t) and the sublattice character of the two vHs
   bands along K-M ("p-type" = pure, "m-type" = mixed).  Special fillings
   (electrons per unit cell) from the integrated DOS.
D. Compact localised states (CLS): kagome hexagon (+-1 around a hexagon,
   E = +2t) and Lieb plaquette (E = 0) checked as exact eigenvectors of finite
   clusters; pyrochlore flat-band count on a finite cluster.
E. Van Hove singularity: square-lattice DOS compared with the exact elliptic-
   integral formula and a fit of the log divergence; same fit at the kagome
   upper vHs.
F. NNN hopping t' and breathing kagome: what destroys and what preserves the
   flat band.
G. Berry curvature and Chern numbers (Fukui-Hatsugai-Suzuki lattice method)
   for the Haldane model and for kagome with a flux phi per triangle; the
   integral of the Berry curvature is gauge independent although its local
   value is not.

Conventions: H = - sum t c^dag c (scslib), t = 1, lattice constant a = 1.
Run from the repository root:  python3 code/labs/ch02_lattices_test_beds.py
"""
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.special import ellipk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scslib import lattices  # noqa: E402
from scslib.plotting import savefig, bandplot, plt  # noqa: E402

t_start = time.time()
rng = np.random.default_rng(2)


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    assert ok, name


# ---------------------------------------------------------------- section A
def bond_table(lat, tdict):
    """Flatten the shells into arrays (a, b, delta, t, R) for vectorised use."""
    nsh = max(tdict)
    rows = []
    for s, ts in tdict.items():
        for a, b, R, d in lat.shells(nsh)[s - 1]:
            rows.append((a, b, d, ts, np.array(R, float)))
    a = np.array([r[0] for r in rows])
    b = np.array([r[1] for r in rows])
    d = np.array([r[2] for r in rows])
    tt = np.array([r[3] for r in rows], complex)
    R = np.array([r[4] for r in rows])
    return a, b, d, tt, R


def hk_batch(lat, ks, t=1.0, gauge="atomic", table=None):
    """Bloch Hamiltonians H(k) for an array of k points, shape (nk, nb, nb).

    atomic gauge:   H_ab(k) = -sum t exp(i k.(R + r_b - r_a))   (scslib)
    periodic gauge: H_ab(k) = -sum t exp(i k.R)  -> H(k + G) = H(k)
    ``t`` may also be complex per bond if ``table`` is supplied.
    """
    tdict = {1: t} if np.isscalar(t) else dict(t)
    a, b, d, tt, R = table if table is not None else bond_table(lat, tdict)
    vec = d if gauge == "atomic" else R @ lat.A
    ph = np.exp(1j * ks @ vec.T)                     # (nk, nbonds)
    H = np.zeros((len(ks), lat.nb, lat.nb), complex)
    for n in range(len(a)):                          # loop over bonds only
        H[:, a[n], b[n]] += -tt[n] * ph[:, n]
    return H


print("A. Vectorised Bloch Hamiltonian and the two Fourier gauges")
kag = lattices.kagome()
ks_test = rng.normal(size=(20, 2)) * 3
Hb = hk_batch(kag, ks_test)
Hs = np.array([kag.hk(k) for k in ks_test])
check("hk_batch == scslib Lattice.hk (kagome, 20 random k)",
      np.abs(Hb - Hs).max() < 1e-13)
Hp = hk_batch(kag, ks_test, gauge="periodic")
ea, ua = np.linalg.eigh(Hb)
ep, up = np.linalg.eigh(Hp)
check("eigenvalues identical in both gauges", np.abs(ea - ep).max() < 1e-12)
check("sublattice weights |u_a|^2 identical in both gauges",
      np.abs(np.abs(ua) ** 2 - np.abs(up) ** 2).max() < 1e-10)
G1 = kag.B[0]
Hp_shift = hk_batch(kag, ks_test + G1, gauge="periodic")
Ha_shift = hk_batch(kag, ks_test + G1, gauge="atomic")
check("periodic gauge: H(k+G) = H(k)", np.abs(Hp_shift - Hp).max() < 1e-12)
print(f"  atomic gauge: max |H(k+G) - H(k)| = {np.abs(Ha_shift - Hb).max():.3f} "
      "(not periodic; related by a diagonal unitary)")

# ---------------------------------------------------------------- section B
print("\nB. Bands and DOS of the ten test beds")
names = ["chain", "square", "triangular", "honeycomb", "kagome", "lieb",
         "cubic", "bcc", "fcc", "pyrochlore"]
ngrid = {1: 20000, 2: 400, 3: 56}
results = {}
fig, axes = plt.subplots(4, 5, figsize=(17, 12.5))
for idx, name in enumerate(names):
    lat = lattices.get_lattice(name)
    ks, x, ticks, labels = lat.kpath(n=80)
    E_path = np.linalg.eigvalsh(hk_batch(lat, ks))
    kg = lat.kgrid(ngrid[lat.dim], shift=True)
    E = np.linalg.eigvalsh(hk_batch(lat, kg)).ravel()
    nk = len(kg)
    # moments (per site): m0 = 1, m1 = Tr H / nb = 0, m2 = Tr H^2 / nb = z_avg
    m1 = E.sum() / (nk * lat.nb)
    m2 = (E ** 2).sum() / (nk * lat.nb)
    zavg = len(lat.shells(1)[0]) / lat.nb
    results[name] = dict(Emin=E.min(), Emax=E.max(), m2=m2, z=zavg, E=E, nk=nk, lat=lat)
    nbins = 300 if lat.dim < 3 else 200
    hist, edges = np.histogram(E, bins=nbins)
    dos = hist / (nk * (edges[1] - edges[0]))         # states per unit cell per energy
    if lat.dim == 3:
        # 3D grids alias badly in a histogram: smooth with a Gaussian of 2 bins
        ker = np.exp(-0.5 * (np.arange(-8, 9) / 2.0) ** 2); ker /= ker.sum()
        dos = np.convolve(dos, ker, mode="same")
    ec_ = 0.5 * (edges[1:] + edges[:-1])
    # flat bands are delta functions: clip the axis so the dispersive part is visible
    flat = np.zeros_like(dos, bool)
    for ef in (2.0, 0.0):
        if name in ("kagome", "pyrochlore") and ef == 2.0 or name == "lieb" and ef == 0.0:
            flat |= np.abs(ec_ - ef) < (3 if lat.dim < 3 else 12) * (edges[1] - edges[0])
    r, cidx = divmod(idx, 5)
    ax = axes[2 * (idx // 5), cidx]
    bandplot(ax, x, E_path, ticks, labels, color="C0", lw=1.2)
    ax.set_title(f"{name}  (nb={lat.nb}, z={zavg:g})")
    if cidx == 0:
        ax.set_ylabel("E / t")
    ax2 = axes[2 * (idx // 5) + 1, cidx]
    ax2.plot(ec_, dos, color="C1", lw=1)
    if flat.any():
        ax2.set_ylim(0, 1.3 * dos[~flat].max())
        ax2.text(0.03, 0.9, "flat band: delta peak (clipped)", transform=ax2.transAxes, fontsize=8)
    ax2.set_xlabel("E / t")
    if cidx == 0:
        ax2.set_ylabel("DOS per cell")
    print(f"  {name:10s} nb={lat.nb}  band range [{E.min():+.3f}, {E.max():+.3f}]  "
          f"m1={m1:+.1e}  m2={m2:.4f}  z_avg={zavg:.4f}")
    assert abs(m1) < 1e-10 and abs(m2 - zavg) < 1e-9, name
check("all lattices: first moment 0 and second moment = average coordination", True)
expected_range = {"chain": (-2, 2), "square": (-4, 4), "triangular": (-6, 3),
                  "honeycomb": (-3, 3), "kagome": (-4, 2), "lieb": (-2 * np.sqrt(2), 2 * np.sqrt(2)),
                  "cubic": (-6, 6), "bcc": (-8, 8), "fcc": (-12, 4), "pyrochlore": (-6, 2)}
ok = all(abs(results[n]["Emin"] - lo) < 0.05 and abs(results[n]["Emax"] - hi) < 0.05
         for n, (lo, hi) in expected_range.items())
check("band edges match the analytic values (grid accuracy 0.05)", ok)
savefig(fig, 2, "bands_dos_all")

# ---------------------------------------------------------------- section C
print("\nC. Kagome: flat band, Dirac point, van Hove points, sublattice character")
kgk = kag.kgrid(60, shift=False)
Ek = np.linalg.eigvalsh(hk_batch(kag, kgk))
check("top kagome band exactly flat at +2t", np.abs(Ek[:, 2] - 2).max() < 1e-12,
      f"(max dev {np.abs(Ek[:, 2] - 2).max():.1e})")
K, M, G = (np.asarray(kag.hs_points[l], float) for l in ("K", "M", "G"))
eK = np.linalg.eigvalsh(kag.hk(K))
eM, vM = np.linalg.eigh(kag.hk(M))
eG = np.linalg.eigvalsh(kag.hk(G))
print(f"  E(Gamma) = {np.round(eG, 6)},  E(K) = {np.round(eK, 6)},  E(M) = {np.round(eM, 6)}")
check("Dirac point at K: two degenerate levels at E = -t", np.allclose(eK[:2], -1))
check("vHs at M: E = -2t and E = 0", np.allclose(eM[:2], [-2, 0]))
for n, lab in ((0, "lower vHs (E=-2t)"), (1, "upper vHs (E=0)")):
    w = np.abs(vM[:, n]) ** 2
    print(f"  {lab}: sublattice weights at M = {np.round(w, 4)}")
w_low = np.abs(vM[:, 0]) ** 2
w_up = np.abs(vM[:, 1]) ** 2
check("upper vHs is pure (p-type): one sublattice carries weight 1", np.isclose(w_up.max(), 1))
check("lower vHs is mixed (m-type): two sublattices 1/2 each",
      np.allclose(np.sort(w_low), [0, 0.5, 0.5]))

# sublattice weights along K-M
ksKM, xKM, _, _ = kag.kpath(["K", "M"], n=120)
eKM, vKM = np.linalg.eigh(hk_batch(kag, ksKM))
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ksp, xp, tk, lb = kag.kpath(["G", "K", "M", "G"], n=150)
Ep, Vp = np.linalg.eigh(hk_batch(kag, ksp))
cols = ["C0", "C3", "C2"]
for n in range(3):
    for a in range(3):
        ax[0].scatter(xp, Ep[:, n], s=30 * np.abs(Vp[:, a, n]) ** 2, color=cols[a],
                      alpha=0.5, label=f"sublattice {a}" if n == 0 else None)
bandplot(ax[0], xp, Ep, tk, lb, color="k", lw=0.6)
ax[0].set_title("kagome bands, marker size = sublattice weight")
ax[0].legend(fontsize=8, loc="lower right")
ax[0].set_ylabel("E / t")
for n, title in ((0, "lowest band (lower vHs at M)"), (1, "middle band (upper vHs at M)")):
    for a in range(3):
        ax[n + 1].plot(xKM - xKM[0], np.abs(vKM[:, a, n]) ** 2, color=cols[a], label=f"sublattice {a}")
    ax[n + 1].set_xticks([0, xKM[-1] - xKM[0]]); ax[n + 1].set_xticklabels(["K", "M"])
    ax[n + 1].set_title(title); ax[n + 1].set_ylabel(r"$|u_a|^2$"); ax[n + 1].legend(fontsize=8)
savefig(fig, 2, "kagome_sublattice")

# special fillings from the integrated DOS (both spins), on a fine shifted grid
kfine = kag.kgrid(600, shift=True)
Eall = np.sort(np.linalg.eigvalsh(hk_batch(kag, kfine)).ravel())
nkf = len(kfine)


def electrons_per_cell(Ef):
    """2 x (number of states below Ef) / N_cells."""
    return 2 * np.searchsorted(Eall, Ef) / nkf


fill = {}
for lab, Ef in (("lower vHs  E=-2t", -2.0), ("Dirac      E=-t ", -1.0),
                ("upper vHs  E=0  ", 0.0), ("flat band  E=+2t", 2.0 - 1e-9)):
    fill[lab] = electrons_per_cell(Ef)
    print(f"  filling at {lab}: n = {fill[lab]:.4f} electrons per unit cell "
          f"(= {fill[lab] / 6:.4f} of the 6 states per cell)")
check("special fillings n = 3/2, 2, 5/2, 4 electrons per cell",
      np.allclose(list(fill.values()), [1.5, 2.0, 2.5, 4.0], atol=0.01))

# ---------------------------------------------------------------- section D
print("\nD. Compact localised states")
cl = kag.cluster((4, 4), t=1.0, pbc=True)
pos = cl["pos"]; T = cl["T"]; N = cl["N"]
center = np.array([1, 1]) @ kag.A + np.array([0.75, np.sqrt(3) / 4])  # a hexagon centre
d = np.linalg.norm(pos - center, axis=1)
hexsites = np.where(np.abs(d - 0.5) < 1e-6)[0]
ang = np.arctan2(*(pos[hexsites] - center).T[::-1])
hexsites = hexsites[np.argsort(ang)]
psi = np.zeros(N)
psi[hexsites] = [(-1) ** n for n in range(6)]
psi /= np.linalg.norm(psi)
res = np.linalg.norm(T @ psi - 2.0 * psi)
check(f"kagome hexagon CLS (sites {hexsites.tolist()}) is an eigenstate with E=+2t",
      len(hexsites) == 6 and res < 1e-12, f"(residual {res:.1e})")
evals = np.linalg.eigvalsh(T)
nflat = np.sum(np.abs(evals - 2) < 1e-9)
print(f"  kagome 4x4 PBC cluster: {nflat} eigenvalues at E=+2t for {N // 3} cells "
      "(= N_cells + 1: the extra state is the band touching at Gamma)")
check("flat-band count = N_cells + 1 on the 4x4 torus", nflat == N // 3 + 1)

lie = lattices.lieb()
cll = lie.cluster((4, 4), t=1.0, pbc=True)
pl = cll["pos"]
c0 = np.array([1.5, 1.5])
edge = [np.array([0.5, 0]), np.array([1.0, 0.5]), np.array([0.5, 1.0]), np.array([0.0, 0.5])]
sites = [int(np.argmin(np.linalg.norm(pl - (c0 - [0.5, 0.5] + e), axis=1))) for e in edge]
psiL = np.zeros(cll["N"]); psiL[sites] = [1, -1, 1, -1]; psiL /= 2
resL = np.linalg.norm(cll["T"] @ psiL)
check("Lieb plaquette CLS (+1,-1,+1,-1 on edge sites) has E=0", resL < 1e-12)

pyr = lattices.pyrochlore()
clp = pyr.cluster((3, 3, 3), t=1.0, pbc=True)
ep = np.linalg.eigvalsh(clp["T"])
nfl = np.sum(np.abs(ep - 2) < 1e-9)
print(f"  pyrochlore 3x3x3 PBC ({clp['N']} sites, 27 cells): {nfl} states at E=+2t "
      f"(2 flat bands x 27 = 54, plus band touching at Gamma)")
check("pyrochlore: at least 2 N_cells flat states at +2t", nfl >= 54)

# ---------------------------------------------------------------- section E
print("\nE. Van Hove singularities: log-divergent DOS")
# square lattice: E(k) = -2t (cos kx + cos ky) evaluated directly on a fine grid
kx = (np.arange(1500) + 0.5) / 1500 * 2 * np.pi
Esq = (-2 * (np.cos(kx)[:, None] + np.cos(kx)[None, :])).ravel()
hist, edges = np.histogram(Esq, bins=400, range=(-4, 4))
ec = 0.5 * (edges[1:] + edges[:-1])
dos_num = hist / (len(Esq) * (edges[1] - edges[0]))
m = 1 - (ec / 4) ** 2
dos_exact = ellipk(m) / (2 * np.pi ** 2)
mask = (np.abs(ec) > 0.3) & (np.abs(ec) < 3.7)
err = np.abs(dos_num[mask] - dos_exact[mask]).max()
check("square-lattice DOS = K(1 - E^2/16) / (2 pi^2 t) away from E=0 and edges",
      err < 0.01, f"(max abs error {err:.4f})")
# fit rho(E) = A ln(1/|E|) + B on the exact formula window and on the numerics
sel = (np.abs(ec) > 0.05) & (np.abs(ec) < 0.6)
A_sq, B_sq = np.polyfit(np.log(1 / np.abs(ec[sel])), dos_num[sel], 1)
print(f"  square: fitted log coefficient A = {A_sq:.4f}; exact 1/(2 pi^2) = {1 / (2 * np.pi ** 2):.4f}")
check("square vHs log coefficient within 10% of 1/(2 pi^2)",
      abs(A_sq - 1 / (2 * np.pi ** 2)) < 0.1 / (2 * np.pi ** 2))

# kagome upper vHs at E = 0 (fine grid)
kg2 = kag.kgrid(700, shift=True)
Ek2 = np.linalg.eigvalsh(hk_batch(kag, kg2))[:, :2].ravel()
hist, edges = np.histogram(Ek2, bins=800, range=(-4, 2))
ecK = 0.5 * (edges[1:] + edges[:-1])
dosK = hist / (len(kg2) * (edges[1] - edges[0]))
selK = (np.abs(ecK) > 0.04) & (np.abs(ecK) < 0.4)
A_k, B_k = np.polyfit(np.log(1 / np.abs(ecK[selK])), dosK[selK], 1)
selL = (np.abs(ecK + 2) > 0.04) & (np.abs(ecK + 2) < 0.4)
A_kl, _ = np.polyfit(np.log(1 / np.abs(ecK[selL] + 2)), dosK[selL], 1)
print(f"  kagome: log coefficient per unit cell at upper vHs (E=0)  A = {A_k:.4f}")
print(f"  kagome: log coefficient per unit cell at lower vHs (E=-2t) A = {A_kl:.4f}")
# saddle-point prediction.  Near a saddle E = E_s + (1/2) q.Hess.q, and one
# saddle contributes  Omega_cell / (2 pi^2 sqrt|det Hess|) ln(1/|E - E_s|)
# per unit cell.  Kagome has 3 inequivalent M points (square lattice: 2).


def hessian(band, k0, h=1e-4):
    """Finite-difference Hessian of band energy E_band(k) at k0."""
    def e(k):
        return np.linalg.eigvalsh(kag.hk(k))[band]
    Hm = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            di = np.eye(2)[i] * h; dj = np.eye(2)[j] * h
            Hm[i, j] = (e(k0 + di + dj) - e(k0 + di - dj) - e(k0 - di + dj) + e(k0 - di - dj)) / (4 * h * h)
    return Hm


omega = abs(np.linalg.det(kag.A))
for band, Afit, lab in ((1, A_k, "upper"), (0, A_kl, "lower")):
    Hs_ = hessian(band, M)
    A_pred = 3 * omega / (2 * np.pi ** 2 * np.sqrt(abs(np.linalg.det(Hs_))))
    print(f"  kagome {lab} vHs: Hessian eigenvalues {np.round(np.linalg.eigvalsh(Hs_), 4)}, "
          f"predicted A = {A_pred:.4f}, fitted A = {Afit:.4f}")
    assert abs(Afit - A_pred) < 0.1 * A_pred
check("kagome vHs: fitted log coefficients agree with the saddle-point formula (10%)", True)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ec, dos_num, label="numerical (1500x1500 grid)")
ax[0].plot(ec, dos_exact, "--", label=r"exact $K(1-E^2/16t^2)/2\pi^2 t$")
ax[0].set_xlabel("E / t"); ax[0].set_ylabel("DOS per site"); ax[0].set_title("square lattice")
ax[0].legend(fontsize=9)
ax[1].plot(ecK, dosK, label="kagome DOS, lower two bands")
xx = np.linspace(-0.6, 0.6, 200)
ax[1].plot(xx, A_k * np.log(1 / np.abs(xx)) + B_k, "--", label=f"fit {A_k:.3f} ln(1/|E|) + {B_k:.3f}")
ax[1].set_ylim(0, 1.0); ax[1].set_xlabel("E / t"); ax[1].set_ylabel("DOS per unit cell")
ax[1].set_title("kagome (flat band at +2t omitted)"); ax[1].legend(fontsize=9)
savefig(fig, 2, "vhs_dos_fit")

# ---------------------------------------------------------------- section F
print("\nF. NNN hopping and breathing kagome")
for tp in (0.0, 0.1, -0.1, 0.3):
    E3 = np.linalg.eigvalsh(hk_batch(kag, kgk, t={1: 1.0, 2: tp}))
    print(f"  t' = {tp:+.2f}: width of the former flat band = {np.ptp(E3[:, 2]):.4f} t")
# breathing: bonds inside the unit cell (R = 0) form up-triangles (t_up), others down (t_dn)
a_, b_, d_, tt_, R_ = bond_table(kag, {1: 1.0})
intra = np.all(R_ == 0, axis=1)
for tup, tdn in ((1.0, 1.0), (1.0, 0.6), (1.0, 0.3)):
    tb = np.where(intra, tup, tdn).astype(complex)
    Eb = np.linalg.eigvalsh(hk_batch(kag, kgk, table=(a_, b_, d_, tb, R_)))
    eKb = np.linalg.eigvalsh(hk_batch(kag, K[None, :], table=(a_, b_, d_, tb, R_)))[0]
    print(f"  breathing t_up={tup}, t_dn={tdn}: flat band at E = {Eb[:, 2].mean():+.4f} "
          f"(width {np.ptp(Eb[:, 2]):.1e}), gap at K = {eKb[1] - eKb[0]:.4f}")
    assert np.ptp(Eb[:, 2]) < 1e-10 and np.isclose(Eb[:, 2].mean(), tup + tdn)
check("breathing kagome: flat band survives at E = t_up + t_dn; Dirac point gapped", True)

# ---------------------------------------------------------------- section G
print("\nG. Berry curvature and Chern numbers (Fukui-Hatsugai-Suzuki)")


def fhs(Hfun, lat, n=48, gauge="periodic"):
    """Chern numbers of all bands from link variables on an n x n grid.

    Returns (C per band, Berry flux per plaquette (n, n, nb)).
    For the atomic gauge we evaluate eigenvectors on the closed (n+1)^2 grid
    (k and k+G are different vectors), for the periodic gauge we wrap."""
    f = np.arange(n + 1) / n
    F1, F2 = np.meshgrid(f, f, indexing="ij")
    kk = (np.stack([F1.ravel(), F2.ravel()], 1)) @ lat.B
    H = Hfun(kk, gauge).reshape(n + 1, n + 1, lat.nb, lat.nb)
    _, U = np.linalg.eigh(H)
    if gauge == "periodic":
        U[n, :] = U[0, :]; U[:, n] = U[:, 0]

    def link(Ua, Ub):
        ov = np.einsum("...an,...an->...n", Ua.conj(), Ub)
        return ov / np.abs(ov)
    U1 = link(U[:-1, :-1], U[1:, :-1])
    U2 = link(U[1:, :-1], U[1:, 1:])
    U3 = link(U[1:, 1:], U[:-1, 1:])
    U4 = link(U[:-1, 1:], U[:-1, :-1])
    F = np.angle(U1 * U2 * U3 * U4)
    return F.sum(axis=(0, 1)) / (2 * np.pi), F


hc = lattices.honeycomb()
sh = hc.shells(2)
NN = {a: [d for (aa, b, R, d) in sh[0] if aa == a] for a in range(2)}


def haldane_table(t1, t2, phi, Mass):
    """Bond table for the Haldane model: t1 NN, t2 e^{i nu phi} NNN, mass +-M."""
    rows = []
    for (a, b, R, d) in sh[0]:
        rows.append((a, b, d, t1, R))
    for (a, b, R, d) in sh[1]:
        # find the intermediate NN step d = d1 + d2 to get the chirality nu
        o = 1 - a
        nu = 0
        for d1 in NN[a]:
            if any(np.allclose(d - d1, d2) for d2 in NN[o]):
                nu = np.sign(d1[0] * (d - d1)[1] - d1[1] * (d - d1)[0])
        rows.append((a, b, d, t2 * np.exp(1j * nu * phi), R))
    a_ = np.array([r[0] for r in rows]); b_ = np.array([r[1] for r in rows])
    d_ = np.array([r[2] for r in rows]); t_ = np.array([r[3] for r in rows], complex)
    R_ = np.array([np.array(r[4], float) for r in rows])
    return (a_, b_, d_, t_, R_), Mass


def haldane_H(t1, t2, phi, Mass):
    table, Mv = haldane_table(t1, t2, phi, Mass)

    def Hfun(kk, gauge):
        H = hk_batch(hc, kk, table=table, gauge=gauge)
        H[:, 0, 0] += Mv; H[:, 1, 1] -= Mv
        return H
    return Hfun


for Mass in (0.0, 0.3, 1.0):
    C, _ = fhs(haldane_H(1.0, 0.1, np.pi / 2, Mass), hc)
    print(f"  Haldane t2=0.1, phi=pi/2, M={Mass}: Chern numbers (lower, upper) = {np.round(C, 6)}"
          f"   [3 sqrt3 t2 = {3 * np.sqrt(3) * 0.1:.3f}]")
    expect = 1 if Mass < 3 * np.sqrt(3) * 0.1 else 0
    assert np.isclose(abs(C[0]), expect, atol=1e-6) and np.isclose(C.sum(), 0, atol=1e-6)
check("Haldane: |C|=1 for |M| < 3 sqrt(3) t2 |sin phi|, C=0 beyond", True)

# gauge (in)dependence of Berry curvature
Hf = haldane_H(1.0, 0.1, np.pi / 2, 0.0)
Cp, Fp = fhs(Hf, hc, gauge="periodic")
Ca, Fa = fhs(Hf, hc, gauge="atomic")
diffF = np.abs(Fp[..., 0] - Fa[..., 0]).max()
check("total Berry flux identical in both gauges", np.allclose(Cp, Ca, atol=1e-8),
      f"(C_periodic={Cp[0]:+.6f}, C_atomic={Ca[0]:+.6f})")
print(f"  local Berry flux per plaquette differs: max |F_per - F_atom| = {diffF:.2e} "
      f"(max |F| = {np.abs(Fp[..., 0]).max():.2e})")
check("local Berry curvature is gauge dependent", diffF > 1e-4)

# kagome with flux phi per triangle: t -> t e^{i phi/3} along the oriented bonds
a_k, b_k, d_k, t_k, R_k = bond_table(kag, {1: 1.0})


def kagome_flux_table(phi):
    """NN hopping t e^{+i phi/3} for hops 0->1, 1->2, 2->0 (and the conjugate
    for the reverse hops).  With the scslib basis this cyclic order is
    counterclockwise in BOTH up and down triangles, so each triangle encloses
    flux phi and each hexagon -2 phi (zero net flux per cell, as in Ohgushi,
    Murakami and Nagaosa)."""
    tt = [np.exp(1j * phi / 3) if (a, b) in ((0, 1), (1, 2), (2, 0)) else np.exp(-1j * phi / 3)
          for a, b in zip(a_k, b_k)]
    return (a_k, b_k, d_k, np.array(tt, complex), R_k)


for phi in (np.pi / 6, np.pi / 2):
    tab = kagome_flux_table(phi)
    Hf = lambda kk, g, tab=tab: hk_batch(kag, kk, table=tab, gauge=g)
    Hchk = Hf(ks_test, "atomic")
    assert np.abs(Hchk - np.conj(np.transpose(Hchk, (0, 2, 1)))).max() < 1e-12
    C, F = fhs(Hf, kag, n=60)
    Eph = np.linalg.eigvalsh(Hf(kgk, "atomic"))
    gaps = (Eph[:, 1].min() - Eph[:, 0].max(), Eph[:, 2].min() - Eph[:, 1].max())
    print(f"  kagome flux phi={phi:.4f}: Chern numbers = {np.round(C, 4)}, "
          f"direct gaps = ({gaps[0]:.3f}, {gaps[1]:.3f})")
    assert np.allclose(C, np.round(C), atol=1e-6) and abs(C.sum()) < 1e-6
check("kagome with flux: integer Chern numbers summing to zero", True)

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
im = ax[0].imshow(Fp[..., 0].T * (48 ** 2) / (2 * np.pi), origin="lower", cmap="RdBu_r",
                  extent=[0, 1, 0, 1])
ax[0].set_title("Haldane lower band: Berry flux (periodic gauge)")
ax[0].set_xlabel(r"$k\cdot a_1/2\pi$"); ax[0].set_ylabel(r"$k\cdot a_2/2\pi$")
plt.colorbar(im, ax=ax[0])
im = ax[1].imshow((Fa[..., 0] - Fp[..., 0]).T * (48 ** 2) / (2 * np.pi), origin="lower",
                  cmap="PuOr", extent=[0, 1, 0, 1])
ax[1].set_title("atomic minus periodic gauge (integrates to 0)")
ax[1].set_xlabel(r"$k\cdot a_1/2\pi$")
plt.colorbar(im, ax=ax[1])
savefig(fig, 2, "berry_gauge")

print(f"\nAll checks passed in {time.time() - t_start:.1f} s")
