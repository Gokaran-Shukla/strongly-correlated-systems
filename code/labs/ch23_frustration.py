"""Lab 23 - Geometric frustration.

Three numerical experiments:

1. Classical Monte Carlo (Metropolis + over-relaxation, sublattice-parallel)
   for the nearest-neighbour Heisenberg antiferromagnet on the kagome and
   pyrochlore lattices, with the unfrustrated square lattice as a control.
   Low-T specific heat: square -> 1, kagome -> 11/12 (quartic weathervane
   modes, order by disorder), pyrochlore -> 3/4 (zero modes).  Kagome
   coplanarity (nematic) order parameter grows as T -> 0.
2. Luttinger-Tisza: eigenvalues of J(k) for kagome (one flat band at -2J),
   pyrochlore (two flat bands at -2J), J1-J2 square (minimum moves from
   (pi,pi) to (pi,0) at J2 = J1/2).
3. Exact diagonalisation of the spin-1/2 Heisenberg model on small
   frustrated (kagome, triangular) and unfrustrated (square) clusters:
   energies, triplet gaps, singlets below the triplet, structure factors.
4. Ice rules: exact count of 2-in-2-out states on a 32-site pyrochlore torus,
   and the residual entropy from Monte Carlo thermodynamic integration on
   256 sites, versus Pauling's estimate; ED of the spin-1/2 Kitaev honeycomb model on
   18 sites: conserved plaquette fluxes W_p and the Majorana ground-state
   energy.

Conventions: H = J sum_<ij> S_i.S_j, J = 1 > 0 (antiferromagnetic), classical
spins are unit vectors, k_B = 1.
"""
import os
import sys
import time
from pathlib import Path

# one BLAS thread: the lab is meant for one core, and multithreaded BLAS
# makes ARPACK dramatically slower on a busy machine
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scslib import lattices, fock
from scslib.plotting import savefig, bandplot, plt

T0 = time.time()
CH = 23
rng = np.random.default_rng(2023)


# ======================================================= 1. classical MC
def neighbour_table(lat, L):
    cl = lat.cluster(L, t=1.0)
    N = cl["N"]
    nbrs = [[] for _ in range(N)]
    for i, j in cl["bonds"][1]:
        nbrs[i].append(j)
        nbrs[j].append(i)
    z = len(nbrs[0])
    assert all(len(n) == z for n in nbrs), "irregular cluster"
    sub = np.arange(N) % lat.nb
    return np.array(nbrs), sub, cl["pos"], z


def random_spins(n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1)[:, None]


class HeisenbergMC:
    """Classical NN Heisenberg AFM, H = J sum_<ij> S_i.S_j, |S| = 1."""

    def __init__(self, lat, L, J=1.0, colours=None):
        self.nbr, self.sub, self.pos, self.z = neighbour_table(lat, L)
        self.N = len(self.sub)
        self.J = J
        self.S = random_spins(self.N)
        # colour classes: sites that share no bond (sublattices work for
        # kagome and pyrochlore; the square lattice uses the 2-colouring)
        if colours is None:
            colours = self.sub
        self.groups = [np.where(colours == c)[0] for c in np.unique(colours)]
        # parallel updates are exact only if no bond joins two sites of a group
        for i in range(self.N):
            assert all(colours[j] != colours[i] for j in self.nbr[i]), "bad colouring"
        self.step = 0.5

    def field(self, idx):
        return self.J * self.S[self.nbr[idx]].sum(axis=1)

    def energy(self):
        return 0.5 * np.sum(self.S * self.J * self.S[self.nbr].sum(axis=1))

    def metropolis(self, T):
        acc = 0
        for g in self.groups:
            h = self.field(g)
            new = self.S[g] + self.step * rng.normal(size=(len(g), 3))
            new /= np.linalg.norm(new, axis=1)[:, None]
            dE = np.sum((new - self.S[g]) * h, axis=1)
            ok = rng.random(len(g)) < np.exp(-np.clip(dE, 0, None) / T)
            self.S[g[ok]] = new[ok]
            acc += ok.sum()
        rate = acc / self.N
        # adapt the step to keep the acceptance near 50 per cent
        self.step *= 1.05 if rate > 0.5 else 0.95
        self.step = min(max(self.step, 1e-3), 2.0)
        return rate

    def overrelax(self):
        """Microcanonical reflection of each spin about its local field."""
        for g in self.groups:
            h = self.field(g)
            h2 = np.sum(h * h, axis=1)
            ok = h2 > 1e-12
            proj = np.sum(self.S[g] * h, axis=1)
            new = 2 * (proj / np.where(ok, h2, 1))[:, None] * h - self.S[g]
            self.S[g[ok]] = new[ok]


def coplanarity(S, tris):
    """Nematic order of triangle normals: 1 if all triangles lie in one
    common plane, ~0 if the planes are random."""
    a, b, c = S[tris[:, 0]], S[tris[:, 1]], S[tris[:, 2]]
    n = np.cross(a, b) + np.cross(b, c) + np.cross(c, a)
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15
    Q = (n[:, :, None] * n[:, None, :]).mean(axis=0) - np.eye(3) / 3
    return np.sqrt(1.5 * np.sum(Q * Q))


def order_M(S, sub, nb, pos, qs):
    """Sublattice-resolved structure-factor maximum, 1 for perfect
    commensurate order on the cluster, O(1/N) for a paramagnet."""
    N = len(S)
    best = 0.0
    for q in qs:
        ph = np.exp(1j * pos @ q)
        tot = 0.0
        for a in range(nb):
            m = (S[sub == a] * ph[sub == a][:, None]).sum(axis=0)
            tot += np.sum(np.abs(m) ** 2)
        best = max(best, nb * tot / N ** 2)
    return best


def run_mc(name, lat, L, temps, nsweep, ntherm, colours=None, tris=None, n_or=3):
    mc = HeisenbergMC(lat, L, colours=colours)
    if colours is None:
        nb = lat.nb
        sub_lbl = mc.sub
    else:
        nb, sub_lbl = 1, np.zeros(mc.N, int)
    # allowed momenta of the cluster
    Bc = lat.B / np.array(L)[:, None]
    qs = [np.array(m) @ Bc for m in np.ndindex(*L)]
    out = {"T": [], "C": [], "Cerr": [], "e": [], "cop": [], "M": []}
    for T in temps:
        # the three lowest temperatures get 2.5x longer runs: slow
        # zero-mode dynamics and the precise equipartition estimate
        boost = 2.5 if T <= sorted(temps)[2] else 1.0
        ntherm_T, nsweep_T = int(boost * ntherm), int(boost * nsweep)
        for _ in range(ntherm_T):
            mc.metropolis(T)
            for _ in range(n_or):
                mc.overrelax()
        Es, cps = [], []
        for s in range(nsweep_T):
            mc.metropolis(T)
            for _ in range(n_or):
                mc.overrelax()
            Es.append(mc.energy())
            if tris is not None and s % 10 == 0:
                cps.append(coplanarity(mc.S, tris))
        Es = np.array(Es)
        C = Es.var() / (mc.N * T * T)
        # error bar from 8 blocks
        blocks = np.array_split(Es, 8)
        Cb = np.array([b.var() / (mc.N * T * T) for b in blocks])
        out["T"].append(T)
        out["C"].append(C)
        out["Cerr"].append(Cb.std() / np.sqrt(len(Cb)))
        out["e"].append(Es.mean() / mc.N)
        out["cop"].append(np.mean(cps) if cps else np.nan)
        out["M"].append(order_M(mc.S, sub_lbl, nb, mc.pos, qs))
    for k in out:
        out[k] = np.array(out[k])
    print(f"  {name:10s} N = {mc.N:4d}, z = {mc.z}:  e(T_min) = {out['e'][-1]:+.4f} J,"
          f" C(T_min) = {out['C'][-1]:.3f} +- {out['Cerr'][-1]:.3f},  M(T_min) = {out['M'][-1]:.3f}")
    return out, mc


print("=" * 70)
print("1. Classical Monte Carlo, H = J sum S_i.S_j with unit vectors")
temps = np.r_[np.geomspace(2.0, 0.03, 7), [0.01, 0.005, 0.0025]]
sq = lattices.square()
kag = lattices.kagome()
pyr = lattices.pyrochlore()

# square lattice control: 2-colouring by checkerboard parity
Lsq = (10, 10)
csq = np.array([(x + y) % 2 for x in range(Lsq[0]) for y in range(Lsq[1])])
res_sq, _ = run_mc("square", sq, Lsq, temps, 800, 300, colours=csq, n_or=2)

Lk = (6, 6)
clk = kag.cluster(Lk)
tri_up = np.array([[clk["index"](c, 0), clk["index"](c, 1), clk["index"](c, 2)]
                   for c in np.ndindex(*Lk)])
res_k, mck = run_mc("kagome", kag, Lk, temps, 800, 300, tris=tri_up, n_or=2)
res_p, mcp = run_mc("pyrochlore", pyr, (3, 3, 3), temps, 800, 300, n_or=2)

# Low-T specific heat from equipartition: e(T) = e0 + C T for T -> 0, so
# C_eq = (e(T) - e0)/T at the three lowest temperatures.  This is far less
# noisy than the fluctuation formula Var(E)/(N T^2).
e0 = {"square": -2.0, "kagome": -1.0, "pyrochlore": -1.0}   # T = 0 energies per spin
Ceq = {}
for name, res in (("square", res_sq), ("kagome", res_k), ("pyrochlore", res_p)):
    c = (res["e"][-3:] - e0[name]) / res["T"][-3:]
    Ceq[name] = c
    print(f"  {name:10s} C_eq = (e - e0)/T at T = {res['T'][-3:]}: {np.round(c, 3)}")
print("  kagome coplanarity P(T): " + ", ".join(f"{T:.3g}:{p:.2f}" for T, p in zip(res_k['T'], res_k['cop'])))
assert abs(Ceq["square"][-1] - 1.0) < 0.03
print("  check passed: square C -> 1 (2 quadratic modes per spin, equipartition)")
# On the 108-site cluster the pyrochlore value sits a few per cent below 3/4:
# finite clusters have extra zero modes (it grows towards 3/4 with L).
assert 0.69 < Ceq["pyrochlore"][-1] < 0.77
print("  check passed: pyrochlore C ~ 3/4 (N/2 zero modes; finite-size value slightly lower)")
assert abs(Ceq["kagome"][-1] - 11 / 12) < 0.03
assert Ceq["pyrochlore"][-1] < Ceq["kagome"][-1] < Ceq["square"][-1]
print("  check passed: kagome C -> 11/12 (N/3 quartic weathervane modes); C_pyro < C_kag < C_sq")
assert res_k["cop"][-1] > 0.5 and res_k["cop"][0] < 0.3
assert res_k["cop"][-1] > res_k["cop"][-2] > res_k["cop"][-3]
print(f"  check passed: kagome coplanarity grows from {res_k['cop'][0]:.2f} (T=2) "
      f"to {res_k['cop'][-1]:.2f} (T={temps[-1]}) - order by disorder")
assert res_sq["M"][-1] > 0.9 and res_p["M"][-1] < 0.25
print("  check passed: square cluster fully ordered, pyrochlore without long-range order")

fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
for res, lbl, c in ((res_sq, "square", "k"), (res_k, "kagome", "C0"), (res_p, "pyrochlore", "C3")):
    ax[0].errorbar(res["T"], res["C"], yerr=res["Cerr"], fmt="o-", color=c, ms=4, label=lbl)
    ax[2].semilogx(res["T"], res["M"], "o-", color=c, ms=4, label=lbl)
for y, c in ((1, "k"), (11 / 12, "C0"), (0.75, "C3")):
    ax[0].axhline(y, color=c, ls=":", lw=1)
ax[0].set_xscale("log"); ax[0].set_xlabel("T/J"); ax[0].set_ylabel(r"$C/N$")
ax[0].legend(fontsize=9); ax[0].set_title("Specific heat (dotted: 1, 11/12, 3/4)")
ax[1].semilogx(res_k["T"], res_k["cop"], "o-", color="C0")
ax[1].set_xlabel("T/J"); ax[1].set_ylabel("coplanarity P")
ax[1].set_title("Kagome: order by disorder")
ax[2].set_xlabel("T/J"); ax[2].set_ylabel(r"$M = \max_q$ sublattice $S(q)/N$")
ax[2].set_title("Magnetic order on the cluster"); ax[2].legend(fontsize=9)
savefig(fig, CH, "classical_mc")
print(f"  [MC done at {time.time() - T0:.1f} s]")

# ======================================================= 2. Luttinger-Tisza
print("=" * 70)
print("2. Luttinger-Tisza eigenvalues of J(k) (J = 1)")


def lt_bands(lat, ks, J=1.0):
    # scslib hk gives -t sum e^{ik.delta}; J(k)_ab = J sum e^{ik.delta}
    return lat.bands(ks, t=-J)


kk, xk, tk, lk = kag.kpath(["G", "K", "M", "G"], n=80)
lk_b = lt_bands(kag, kk)
grid = kag.kgrid(30)
lk_g = lt_bands(kag, grid)
flat_k = np.ptp(lk_g[:, 0])
print(f"  kagome: lowest LT band in [{lk_g[:,0].min():.6f}, {lk_g[:,0].max():.6f}], width {flat_k:.1e}")
assert abs(lk_g[:, 0].mean() + 2) < 1e-10 and flat_k < 1e-10
kp, xp, tp, lp = pyr.kpath(["G", "X", "W", "L", "G", "K"], n=60)
lp_b = lt_bands(pyr, kp)
lp_g = lt_bands(pyr, pyr.kgrid(12))
print(f"  pyrochlore: two lowest bands widths {np.ptp(lp_g[:,0]):.1e}, {np.ptp(lp_g[:,1]):.1e} at {lp_g[:,0].mean():.6f}")
assert np.allclose(lp_g[:, :2], -2, atol=1e-10)
print("  check passed: flat LT minima (kagome 1 band, pyrochlore 2 bands at -2J):"
      " E_cl/N = lambda_min/2 = -J reached by every 'triangle/tetrahedron rule' state")
tri = lattices.triangular()
lt_tri = lt_bands(tri, tri.kgrid(60))
ktri = tri.kgrid(60)[np.argmin(lt_tri[:, 0])]
print(f"  triangular: lambda_min = {lt_tri.min():.6f} J (expected -3J at a K point, |k| = 4pi/3:"
      f" {np.linalg.norm(ktri):.4f}) -> E_cl/N = -3J/2 (120-degree state)")
assert abs(lt_tri.min() + 3.0) < 1e-10 and abs(np.linalg.norm(ktri) - 4 * np.pi / 3) < 1e-8

# J1-J2 square: lambda(k) = 2 J1 (cos kx + cos ky) + 4 J2 cos kx cos ky
J2s = np.linspace(0, 1, 101)
kgsq = sq.kgrid(64)
lmin, kmin = [], []
for J2 in J2s:
    lam = 2 * (np.cos(kgsq[:, 0]) + np.cos(kgsq[:, 1])) + 4 * J2 * np.cos(kgsq[:, 0]) * np.cos(kgsq[:, 1])
    i = np.argmin(lam)
    lmin.append(lam[i]); kmin.append(kgsq[i])
lmin = np.array(lmin)
neel = -4 + 4 * J2s
stripe = -4 * J2s
assert np.allclose(lmin, np.minimum(neel, stripe), atol=1e-10)
print("  J1-J2 square: lambda_min = min(-4J1 + 4J2, -4J2): Neel -> stripe at J2 = J1/2 (check passed)")

fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
bandplot(ax[0], xk, lk_b, tk, lk, color="C0", lw=2)
ax[0].set_title("kagome Luttinger-Tisza $J(k)$"); ax[0].set_ylabel(r"$\lambda(k)/J$")
bandplot(ax[1], xp, lp_b, tp, lp, color="C3", lw=2)
ax[1].set_title("pyrochlore Luttinger-Tisza $J(k)$")
ax[2].plot(J2s, neel, "C0", label=r"Néel $(\pi,\pi)$: $-4J_1+4J_2$")
ax[2].plot(J2s, stripe, "C1", label=r"stripe $(\pi,0)$: $-4J_2$")
ax[2].plot(J2s, lmin, "k:", lw=2, label="numerical minimum")
ax[2].axvline(0.5, color="0.5", ls="--")
ax[2].set_xlabel(r"$J_2/J_1$"); ax[2].set_ylabel(r"$\lambda_{min}/J_1$")
ax[2].legend(fontsize=8); ax[2].set_title(r"$J_1$-$J_2$ square lattice")
savefig(fig, CH, "luttinger_tisza")

# ======================================================= 3. ED of clusters
print("=" * 70)
print("3. Spin-1/2 exact diagonalisation (vectorised builder)")


def heis_sparse(bonds, N, nup, J=1.0):
    """Vectorised spin-1/2 Heisenberg H = J sum S_i.S_j in the S^z sector
    with nup up spins (bit = 1 means up)."""
    from itertools import combinations
    states = np.array(sorted(sum(1 << m for m in occ) for occ in combinations(range(N), nup)),
                      dtype=np.int64)
    dim = len(states)
    diag = np.zeros(dim)
    rows, cols, vals = [], [], []
    for i, j in bonds:
        si = (states >> i) & 1
        sj = (states >> j) & 1
        diag += J * np.where(si == sj, 0.25, -0.25)
        flip = np.where(si != sj)[0]
        new = states[flip] ^ ((1 << i) | (1 << j))
        rows.append(np.searchsorted(states, new)); cols.append(flip)
        vals.append(np.full(len(flip), 0.5 * J))
    rows = np.concatenate(rows + [np.arange(dim)])
    cols = np.concatenate(cols + [np.arange(dim)])
    vals = np.concatenate(vals + [diag])
    return sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim)), states


# validate the vectorised builder against scslib on a 12-site kagome cluster
c12 = kag.cluster((2, 2))
Hv, st = heis_sparse(c12["bonds"][1], 12, 6)
Hs, sb = fock.heisenberg_hamiltonian(c12["bonds"][1], 12, nup=6)
assert np.array_equal(st, sb.states) and abs(Hv - Hs).max() < 1e-14
print("  check passed: vectorised builder = scslib.fock.heisenberg_hamiltonian")


def analyse(name, lat, L, nlow=20):
    cl = lat.cluster(L)
    N = cl["N"]
    bonds = cl["bonds"][1]
    assert len(set(map(tuple, map(sorted, bonds)))) == len(bonds), "double bond"
    H0, st0 = heis_sparse(bonds, N, N // 2)
    H1, _ = heis_sparse(bonds, N, N // 2 + 1)
    k0 = min(nlow, H0.shape[0] - 2)
    w0, v0 = spla.eigsh(H0, k=k0, which="SA", tol=1e-10)
    o = np.argsort(w0); w0, v0 = w0[o], v0[:, o]
    w1 = spla.eigsh(H1, k=2, which="SA", tol=1e-10)[0]
    E0, ET = w0[0], w1.min()
    nsing = int(np.sum(w0 < ET - 1e-8))
    # static structure factor S(q) = (1/N) sum_ij e^{iq(ri-rj)} <S_i.S_j>
    # (SU(2): <S_i.S_j> = 3 <S^z_i S^z_j>)
    psi2 = np.abs(v0[:, 0]) ** 2
    z = ((st0[:, None] >> np.arange(N)[None, :]) & 1) - 0.5
    Czz = (z * psi2[:, None]).T @ z
    pos = cl["pos"]
    Bc = lat.B / np.array(L)[:, None]
    best = 0
    for m in np.ndindex(*L):
        q = np.array(m) @ Bc
        ph = np.exp(1j * pos @ q)
        Sq = 3 * np.real(ph.conj() @ Czz @ ph) / N
        best = max(best, Sq)
    print(f"  {name:12s} N={N:2d}: E0/N = {E0/N:+.6f} J, E0/bond = {E0/len(bonds):+.4f} J,"
          f" triplet gap = {ET-E0:.4f} J, singlets below triplet = {nsing - 1:2d},"
          f" max S(q)/N = {best/N:.3f}")
    return dict(E0=E0, N=N, gap=ET - E0, nsing=nsing - 1, Smax=best / N,
                levels=w0 - E0, ET=ET - E0)


r_sq = analyse("square 4x4", sq, (4, 4))
r_tri = analyse("triangular 6x3", tri, (6, 3))
r_k12 = analyse("kagome 2x2", kag, (2, 2))
r_k18 = analyse("kagome 3x2", kag, (3, 2), nlow=30)
assert abs(r_sq["E0"] / 16 + 0.701780) < 1e-5
print("  check passed: 4x4 square E0/N = -0.70178 J (textbook value)")
assert r_k18["E0"] / (2 * r_k18["N"]) > r_sq["E0"] / (2 * 16) - 1
assert r_k18["E0"] / 36 > r_tri["E0"] / 54 - 0.5   # sanity: per-bond energies finite
ebond = {k: r["E0"] / (r["N"] * z) for k, r, z in
         (("square", r_sq, 2), ("triangular", r_tri, 3), ("kagome", r_k18, 2))}
print("  energy per bond vs isolated singlet (-0.75 J): " +
      ", ".join(f"{k} {v:+.4f}" for k, v in ebond.items()))
assert r_k18["Smax"] < r_sq["Smax"]
print("  check passed: kagome structure factor peak smaller than square (no order)")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
for i, (r, lbl) in enumerate(((r_sq, "square 16"), (r_tri, "triangular 18"),
                              (r_k12, "kagome 12"), (r_k18, "kagome 18"))):
    lv = r["levels"]
    ax[0].hlines(lv, i - 0.3, i + 0.3, color="C0", lw=1)
    ax[0].hlines(r["ET"], i - 0.35, i + 0.35, color="C3", lw=2)
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["sq 16", "tri 18", "kag 12", "kag 18"])
ax[0].set_ylabel(r"$E - E_0$ ($S^z=0$ sector) / J"); ax[0].set_ylim(-0.05, 1.6)
ax[0].set_title("Low-lying spectra (red: lowest triplet)")
names = ["square", "triangular", "kagome"]
ax[1].bar(names, [r_sq["Smax"], r_tri["Smax"], r_k18["Smax"]], color=["k", "C2", "C0"])
ax[1].set_ylabel(r"$\max_q S(q)/N$"); ax[1].set_title("Ordering tendency on small clusters")
savefig(fig, CH, "ed_clusters")

# ======================================================= 4. ice rules and Kitaev
print("=" * 70)
print("4. Ice rules (Pauling) and the Kitaev honeycomb model")

# --- 4a. exact count of 2-in-2-out states on a 2x2x2 pyrochlore torus.
# Ising variable sigma = +1 if the spin points into its 'up' tetrahedron.
# Because each spin points out of the 'down' tetrahedron it shares, the ice
# rule is sum(sigma) = 0 on every tetrahedron, up and down.
Lp = (2, 2, 2)
cells = list(np.ndindex(*Lp))
cid = {c: n for n, c in enumerate(cells)}
Nsp = 4 * len(cells)
up_tets = np.array([[4 * cid[c] + a for a in range(4)] for c in cells])
dn_tets = []
for c in cells:
    t = [4 * cid[c]]                      # site 0 of cell c
    for a in range(1, 4):                 # site a of cell c - e_a
        cc = list(c); cc[a - 1] = (cc[a - 1] - 1) % Lp[a - 1]
        t.append(4 * cid[tuple(cc)] + a)
    dn_tets.append(t)
dn_tets = np.array(dn_tets)
assert len(np.unique(dn_tets)) == Nsp and all(len(set(t)) == 4 for t in dn_tets)
# the six 2-in-2-out states of one up tetrahedron
six = np.array([s for s in np.ndindex(2, 2, 2, 2) if sum(s) == 2]) * 2 - 1
choice = np.array(list(np.ndindex(*([6] * len(cells)))), dtype=np.int8)   # 6^8 rows
sigma = np.zeros((len(choice), Nsp), dtype=np.int8)
for u, tet in enumerate(up_tets):
    sigma[:, tet] = six[choice[:, u]]
ok = np.ones(len(choice), bool)
for tet in dn_tets:
    ok &= sigma[:, tet].sum(axis=1) == 0
n_ice = int(ok.sum())
pauling = 2.0 ** Nsp * (6 / 16) ** (Nsp // 2)
s_ex, s_P = np.log(n_ice) / Nsp, 0.5 * np.log(1.5)
print(f"  pyrochlore {Lp} torus, N = {Nsp}: ice states = {n_ice}, Pauling estimate = {pauling:.0f}")
print(f"  entropy per spin: exact (this torus) {s_ex:.4f}, Pauling (1/2)ln(3/2) = {s_P:.4f}")
print("  (the 2x2x2 torus over-counts: winding 'flux' sectors weigh heavily on a tiny torus)")
assert n_ice > pauling and s_ex < 0.5 * np.log(2)

# --- 4a'. thermodynamic integration, as in the Dy2Ti2O7 experiment:
# nearest-neighbour spin ice H = J sum_<ij> sigma_i sigma_j (J > 0 in the
# in/out variables) on a 4x4x4 torus (N = 256).  dS = beta dE gives
#   S(beta) = N ln 2 + beta E(beta) - int_0^beta E(b) db.
clp = pyr.cluster((4, 4, 4))
Np = clp["N"]
nb_p = [[] for _ in range(Np)]
for i, j in clp["bonds"][1]:
    nb_p[i].append(j); nb_p[j].append(i)
nb_p = np.array(nb_p)
assert nb_p.shape == (Np, 6)
sub_p = np.arange(Np) % 4
sig = rng.choice([-1, 1], size=Np)
betas = np.r_[np.linspace(0, 0.5, 11)[1:], np.linspace(0.6, 2.0, 15), np.linspace(2.25, 5, 12)]
Eb = [0.0]
for b in betas:
    es = []
    for sweep in range(1400):
        for a in range(4):
            g = np.where(sub_p == a)[0]
            dE = -2 * sig[g] * sig[nb_p[g]].sum(axis=1)   # E = J sum sigma sigma
            flip = rng.random(len(g)) < np.exp(-b * np.clip(dE, 0, None))
            sig[g[flip]] *= -1
        if sweep >= 400:
            es.append(0.5 * np.sum(sig * sig[nb_p].sum(axis=1)))
    Eb.append(np.mean(es) / Np)
Eb = np.array(Eb); bgrid = np.r_[0.0, betas]
integral = np.concatenate([[0], np.cumsum(0.5 * (Eb[1:] + Eb[:-1]) * np.diff(bgrid))])
S_T = np.log(2) + bgrid * Eb - integral
print(f"  MC spin ice N = {Np}: E/N at beta = 5: {Eb[-1]:+.5f} J (ice manifold: -1);"
      f" residual entropy S/N = {S_T[-1]:.4f} (Pauling {s_P:.4f})")
assert abs(Eb[-1] + 1) < 1e-3 and abs(S_T[-1] - s_P) < 0.012
print("  check passed: thermodynamic integration recovers Pauling's residual entropy")

# --- 4b. Kitaev model H = -K sum_<ij>_gamma sigma_i^gamma sigma_j^gamma on an
# 18-site honeycomb torus (Pauli matrices, K = 1).  Bond types for the scslib
# honeycomb (A at 0, B at (1,0)): A(c)-B(c) = z, A(c)-B(c-a1) = x, A(c)-B(c-a2) = y.
hon = lattices.honeycomb()
Lh = (3, 3)
cl_h = hon.cluster(Lh)
idx = cl_h["index"]
kbonds = []
for c in np.ndindex(*Lh):
    c = np.array(c)
    kbonds.append((idx(c, 0), idx(c, 1), "z"))
    kbonds.append((idx(c, 0), idx(tuple((c - [1, 0]) % Lh), 1), "x"))
    kbonds.append((idx(c, 0), idx(tuple((c - [0, 1]) % Lh), 1), "y"))
Nk = cl_h["N"]
assert sorted(tuple(sorted(b[:2])) for b in kbonds) == sorted(tuple(sorted(b)) for b in cl_h["bonds"][1])
states = np.arange(2 ** Nk, dtype=np.int64)          # bit = 1 means spin down
dimk = len(states)


def pauli_string(ops):
    """Sparse matrix of a product of Pauli operators {site: 'x'|'y'|'z'}."""
    flip = 0
    amp = np.ones(dimk, complex)
    for site, o in ops.items():
        b = (states >> site) & 1                    # 0 = up, 1 = down
        if o in "xy":
            flip |= 1 << site
        if o == "y":
            amp *= np.where(b == 0, 1j, -1j)        # sigma^y|up> = i|down>
        if o == "z":
            amp *= np.where(b == 0, 1.0, -1.0)
    return sp.csr_matrix((amp, (states ^ flip, states)), shape=(dimk, dimk))


Hk = sp.csr_matrix((dimk, dimk), dtype=complex)
for i, j, g in kbonds:
    Hk = Hk - pauli_string({i: g, j: g})
assert abs(Hk.imag).max() < 1e-14
Hk = Hk.real.tocsr()
# hexagonal plaquettes: centres sit at A(c) + (-1, 0); find the 6 sites at
# distance 1 (minimum image on the torus) and each site's outgoing bond type
Ls = np.array(Lh)[:, None] * hon.A
nbr_type = {}
for i, j, g in kbonds:
    nbr_type.setdefault(i, {})[j] = g
    nbr_type.setdefault(j, {})[i] = g
Wps = []
for c in np.ndindex(*Lh):
    ctr = np.array(c) @ hon.A + np.array([-1.0, 0.0])
    hexs = []
    for s_ in range(Nk):
        d = cl_h["pos"][s_] - ctr
        dmin = min(np.linalg.norm(d + m1 * Ls[0] + m2 * Ls[1])
                   for m1 in (-1, 0, 1) for m2 in (-1, 0, 1))
        if abs(dmin - 1) < 1e-8:
            hexs.append(s_)
    assert len(hexs) == 6
    ops = {}
    for s_ in hexs:
        out = [g for j, g in nbr_type[s_].items() if j not in hexs]
        assert len(out) == 1
        ops[s_] = out[0]
    Wps.append(pauli_string(ops).real.tocsr())
comm = max(abs(Hk @ W - W @ Hk).max() for W in Wps)
assert comm < 1e-12
print(f"  check passed: all {len(Wps)} plaquette operators W_p commute with H (max |[H,W_p]| = {comm:.1e})")
wk, vk = spla.eigsh(Hk, k=4, which="SA", tol=1e-10)
o = np.argsort(wk); wk, vk = wk[o], vk[:, o]
Wvals = np.array([vk[:, 0] @ (W @ vk[:, 0]) for W in Wps])
print(f"  ED (N = {Nk}): E0/N = {wk[0]/Nk:.5f} K, lowest levels E - E0 = {np.round(wk - wk[0], 4)}")
print(f"  <W_p> in the ground state: {np.round(Wvals, 6)}")
# infinite-lattice flux-free energy from Kitaev's Majorana solution:
# eps(q) = |f(q)|, f = 2 K (e^{i q.n1} + e^{i q.n2} + 1), E0/N = -(1/4) <|f|>_BZ
qq = 2 * np.pi * (np.arange(600) + 0.5) / 600
Q1, Q2 = np.meshgrid(qq, qq)
e_inf = -0.25 * np.mean(np.abs(2 * (np.exp(1j * Q1) + np.exp(1j * Q2) + 1)))
print(f"  Majorana solution, flux-free, infinite lattice: E0/N = {e_inf:.5f} K")
assert np.allclose(np.abs(Wvals), 1, atol=1e-6) and np.ptp(Wvals) < 1e-6
assert abs(wk[0] / Nk - e_inf) < 0.03
print("  check passed: ground state is an eigenstate of every W_p with one common flux,"
      " energy within finite-size error of the Majorana result")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
Tg = 1 / bgrid[1:]
ax[0].semilogx(Tg, S_T[1:], "o-", color="C0", ms=3, label="MC, N = 256")
ax[0].axhline(np.log(2), color="0.5", ls=":", lw=1, label="ln 2")
ax[0].axhline(s_P, color="C1", ls="--", lw=1.5, label=r"Pauling $\frac{1}{2}\ln\frac{3}{2}$")
ax[0].axhline(s_ex, color="C2", ls="-.", lw=1, label="exact count, N = 32 torus")
ax[0].set_xlabel("T/J"); ax[0].set_ylabel("S/N"); ax[0].legend(fontsize=8)
ax[0].set_title("Spin ice: residual entropy")
ax[1].hlines(wk - wk[0], 0.7, 1.3, color="C3")
ax[1].set_xlim(0, 2); ax[1].set_xticks([])
ax[1].set_ylabel(r"$E - E_0$ (units of K)")
ax[1].set_title(f"Kitaev N={Nk}: lowest levels, <W_p> = {Wvals.mean():+.3f}")
savefig(fig, CH, "ice_kitaev")

print("=" * 70)
print(f"all checks passed in {time.time() - T0:.1f} s")
