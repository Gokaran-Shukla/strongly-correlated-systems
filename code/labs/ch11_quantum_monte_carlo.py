"""Lab 11 - Determinant quantum Monte Carlo (BSS) and the sign problem.

What this script does
---------------------
Part A  A complete finite-temperature determinant QMC (Blankenbecler,
        Scalapino, Sugar) for the Hubbard model
            H = -t sum (c^dag_i c_j + h.c.) + U sum_i (n_iu - 1/2)(n_id - 1/2) - mu N
        with the discrete Hirsch Hubbard-Stratonovich field, single-spin-flip
        Metropolis updates with Sherman-Morrison updates of the equal-time
        Green's function, wrapping between time slices and QR (UDV)
        stabilisation.
Part B  Exact grand-canonical thermal averages of the same model by full
        diagonalisation of every (N_up, N_dn) sector, and a comparison with
        DQMC at two Trotter steps (error ~ dtau^2).
Part C  Error analysis: binning and the integrated autocorrelation time.
Part D  The average sign <s> versus beta: bipartite honeycomb at half filling
        (sign-free), the same honeycomb cluster away from half filling, and a
        frustrated kagome cluster.

Run from the repository root:   python3 code/labs/ch11_quantum_monte_carlo.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.linalg import expm, qr

from scslib import lattices, fock
from scslib.plotting import savefig, plt

T0 = time.time()


# =====================================================================
#  Stabilised matrix products and the equal-time Green's function
# =====================================================================
def udv_product(mats):
    """Return U, d, V with  mats[-1] @ ... @ mats[0] = U diag(d) V.

    The product is accumulated from the right with a QR decomposition after
    every factor, so that the widely different scales e^{+-beta W} live only
    in the vector d and never mix in floating point (Sec. 11.5)."""
    n = mats[0].shape[0]
    U, d, V = np.eye(n), np.ones(n), np.eye(n)
    for B in mats:
        M = (B @ U) * d                    # B U D
        Q, R, P = qr(M, pivoting=True)     # column-pivoted QR: M[:, P] = Q R
        dn = np.abs(np.diag(R))
        dn[dn == 0] = 1e-300
        Rn = R / dn[:, None]
        Pinv = np.empty_like(P); Pinv[P] = np.arange(n)
        V = Rn[:, Pinv] @ V                # M = Q D Rn P^T
        U, d = Q, dn
    return U, d, V


def green_from_udv(U, d, V):
    """G = (1 + U D V)^-1 computed stably (Loh et al.):
       1 + U D V = U [U^-1 V^-1 Db^-1 + Ds] Db V,  Db = max(d,1), Ds = min(d,1)."""
    Db = np.maximum(d, 1.0)
    Ds = np.minimum(d, 1.0)
    M = (U.T @ np.linalg.inv(V)) / Db[None, :] + np.diag(Ds)
    # G = V^-1 Db^-1 M^-1 U^T
    return np.linalg.solve(V, (np.linalg.solve(M, U.T)) / Db[:, None])


class DQMC:
    """Finite-temperature determinant QMC for a Hubbard cluster.

    T      : (N, N) hopping matrix (T_ij = -t on bonds)
    U, mu  : interaction and chemical potential (mu = 0 is half filling on a
             bipartite lattice in this particle-hole symmetric form)
    beta, dtau : inverse temperature and Trotter step, L = beta/dtau slices
    B_s(l) = e^{-dtau K} e^{s lam diag(x_l)},  K = T - mu,  cosh lam = e^{dtau U/2}
    """

    def __init__(self, T, U, mu, beta, dtau, nstab=8, seed=0):
        # U >= 0: spin-channel field, e^{s lam x (n_up - n_dn)}  -> B_up != B_dn
        # U <  0: charge-channel field, e^{lam x (n_up + n_dn - 1)} -> B_up = B_dn,
        #         weight = prod e^{-lam x} det(1 + B)^2 >= 0 for ANY lattice/filling
        self.charge = U < 0
        self.cs = {1: 1, -1: 1} if self.charge else {1: 1, -1: -1}
        self.N = T.shape[0]
        self.L = int(round(beta / dtau))
        self.dtau = beta / self.L
        self.U, self.mu, self.beta = U, mu, beta
        self.T = T
        K = T - mu * np.eye(self.N)
        self.eK = expm(-self.dtau * K)
        self.eKi = expm(self.dtau * K)
        self.lam = np.arccosh(np.exp(self.dtau * abs(U) / 2))
        self.rng = np.random.default_rng(seed)
        self.x = self.rng.choice([-1, 1], size=(self.L, self.N))
        self.nstab = nstab
        self.max_wrap_err = 0.0
        # symmetrised measurement: G~ = e^{+dtau K/2} G e^{-dtau K/2} turns the
        # asymmetric break-up e^{-dtau K} e^{V} into a symmetric one, so that
        # equal-time observables have O(dtau^2) Trotter errors
        self.eKh = expm(0.5 * self.dtau * K)
        self.eKhi = expm(-0.5 * self.dtau * K)
        self.sign = self.weight_sign()          # sign of the initial configuration

    def B(self, l, s):
        """B_s(l) = e^{-dtau K} e^{s lam x_l}  (s = +1 up, -1 down)."""
        c = self.cs[s]
        return self.eK * np.exp(c * self.lam * self.x[l])[None, :]

    def Binv(self, l, s):
        c = self.cs[s]
        return np.exp(-c * self.lam * self.x[l])[:, None] * self.eKi

    def green_scratch(self, l, s):
        """G_l = [1 + B_{l-1} ... B_0 B_{L-1} ... B_l]^-1 (product ends in e^{V_l})."""
        order = [(l + j) % self.L for j in range(self.L)]   # B_l first (rightmost)
        U, d, V = udv_product([self.B(m, s) for m in order])
        return green_from_udv(U, d, V), np.prod(np.sign(np.linalg.det(U)) *
                                                np.sign(np.linalg.det(V)))

    def weight_sign(self):
        """Sign of det(1+A_up) det(1+A_dn) computed from scratch."""
        sg = 1.0
        for s in (1, -1):
            U, d, V = udv_product([self.B(m, s) for m in range(self.L)])
            # det(1 + U D V) = det(U) det(U^T V^-1 + D) det(V)
            M = U.T @ np.linalg.inv(V) + np.diag(d)
            sg *= np.sign(np.linalg.det(U)) * np.sign(np.linalg.det(V)) * np.sign(
                np.linalg.det(M / np.maximum(d, 1.0)[None, :]))
        return sg

    def sweep(self, measure=None):
        """One sweep over all time slices and sites (Metropolis, single flips)."""
        lam, N = self.lam, self.N
        cu, cd = self.cs[1], self.cs[-1]          # +1,-1 (spin HS) or +1,+1 (charge HS)
        Gu = self.green_scratch(0, 1)[0]
        Gd = self.green_scratch(0, -1)[0]
        rand = self.rng.random((self.L, N))
        for l in range(self.L):
            if l > 0 and l % self.nstab == 0:
                Gsu, Gsd = self.green_scratch(l, 1)[0], self.green_scratch(l, -1)[0]
                self.max_wrap_err = max(self.max_wrap_err, np.max(np.abs(Gsu - Gu)),
                                        np.max(np.abs(Gsd - Gd)))
                Gu, Gd = Gsu, Gsd
            xl = self.x[l]
            for i in range(N):
                xi = xl[i]
                # flipping x -> -x multiplies e^{c lam x} by e^{-2 c lam x}
                du = np.exp(-2 * cu * lam * xi) - 1.0
                dd = np.exp(-2 * cd * lam * xi) - 1.0
                Ru = 1.0 + du * (1.0 - Gu[i, i])
                Rd = 1.0 + dd * (1.0 - Gd[i, i])
                ratio = Ru * Rd * (np.exp(2 * lam * xi) if self.charge else 1.0)
                if rand[l, i] < abs(ratio):
                    if ratio < 0:
                        self.sign = -self.sign
                    xl[i] = -xi
                    # G' = G - (dlt/R) (1 - G) e_i e_i^T G
                    col = -Gu[:, i]; col[i] += 1.0
                    Gu = Gu - (du / Ru) * np.outer(col, Gu[i, :])
                    col = -Gd[:, i]; col[i] += 1.0
                    Gd = Gd - (dd / Rd) * np.outer(col, Gd[i, :])
            if measure is not None:
                measure({1: self.eKh @ Gu @ self.eKhi, -1: self.eKh @ Gd @ self.eKhi})
            # wrap to the next slice: G_{l+1} = B_l G_l B_l^-1
            Gu = self.B(l, 1) @ Gu @ self.Binv(l, 1)
            Gd = self.B(l, -1) @ Gd @ self.Binv(l, -1)
        return Gu, Gd


def observables(G, T, bonds):
    """Equal-time observables for one HS configuration (Wick's theorem)."""
    N = T.shape[0]
    n = {s: 1.0 - np.diag(G[s]) for s in (1, -1)}
    dens = np.mean(n[1] + n[-1])
    docc = np.mean(n[1] * n[-1])
    # <c^dag_i c_j> = delta_ij - G_ji
    ekin = sum(np.sum(T * (np.eye(N) - G[s].T)) for s in (1, -1)) / N
    # nearest-neighbour <S^z_i S^z_j>
    szsz = 0.0
    for i, j in bonds:
        tot = 0.0
        for s1 in (1, -1):
            for s2 in (1, -1):
                v = n[s1][i] * n[s2][j]
                if s1 == s2:
                    v += -G[s1][j, i] * G[s1][i, j]      # (delta_ij - G_ji) G_ij, i != j
                tot += s1 * s2 * v
        szsz += 0.25 * tot
    return np.array([dens, docc, ekin, szsz / len(bonds)])


def run_dqmc(T, bonds, U, mu, beta, dtau, nwarm, nmeas, seed):
    q = DQMC(T, U, mu, beta, dtau, seed=seed)
    for _ in range(nwarm):
        q.sweep()
    data, signs = [], []
    for _ in range(nmeas):
        acc = []
        q.sweep(measure=lambda G: acc.append(observables(G, T, bonds)))
        # average over the L time slices of this sweep (all equivalent)
        data.append(q.sign * np.mean(acc, axis=0))
        signs.append(q.sign)
    return np.array(data), np.array(signs), q


# =====================================================================
#  Exact grand-canonical averages
# =====================================================================
def exact_thermal(T, bonds, U, mu, beta):
    """<dens>, <docc>, <ekin>/N, <S^z_i S^z_j>_nn for the DQMC Hamiltonian
       U (n_u - 1/2)(n_d - 1/2) - mu n  =  U n_u n_d - (mu + U/2) n + U/4."""
    N = T.shape[0]
    mu_eff = mu + U / 2
    Z, acc = 0.0, np.zeros(4)
    Emin = np.inf
    sectors = []
    for nu in range(N + 1):
        for nd in range(N + 1):
            H, basis = fock.hubbard_hamiltonian(T, U, nu, nd, mu=mu_eff)
            w, V = np.linalg.eigh(H.toarray())
            w = w + N * U / 4
            st = basis.states
            up = np.array([[(int(s) >> i) & 1 for i in range(N)] for s in st])
            dn = np.array([[(int(s) >> (N + i)) & 1 for i in range(N)] for s in st])
            d_op = np.sum(up * dn, axis=1) / N
            sz = 0.5 * (up - dn)
            szsz_op = np.mean([sz[:, i] * sz[:, j] for i, j in bonds], axis=0)
            P = np.abs(V) ** 2
            dvals = P.T @ d_op
            svals = P.T @ szsz_op
            ne = nu + nd
            # energy in DQMC form: E = Ekin + U sum (n_u n_d) - (mu+U/2) N_e + N U/4
            ekin = (w - U * N * dvals + mu_eff * ne - N * U / 4) / N
            sectors.append((w, ne / N, dvals, ekin, svals))
            Emin = min(Emin, w.min())
    for w, dens, dv, ek, sv in sectors:
        bw = np.exp(-beta * (w - Emin))
        Z += bw.sum()
        acc += np.array([dens * bw.sum(), bw @ dv, bw @ ek, bw @ sv])
    return acc / Z


def binning(x, nlev=8):
    """Error of the mean of a time series vs bin size 2^k."""
    out = []
    for k in range(nlev):
        b = 2 ** k
        nb = len(x) // b
        if nb < 8:
            break
        xb = x[: nb * b].reshape(nb, b).mean(axis=1)
        out.append((b, xb.std(ddof=1) / np.sqrt(nb)))
    return np.array(out)


def err(x, binsize=16):
    nb = len(x) // binsize
    xb = x[: nb * binsize].reshape(nb, binsize).mean(axis=1)
    return xb.std(ddof=1) / np.sqrt(nb)


# =====================================================================
#  Part A + B: DQMC vs exact for a 6-site Hubbard ring
# =====================================================================
print("=" * 70)
print("Parts A/B: DQMC versus exact diagonalisation, 6-site Hubbard ring")
print("=" * 70)
ring = lattices.chain().cluster((6,), t=1.0)
Tr, br = ring["T"], ring["bonds"][1]
U, mu, beta = 4.0, 0.0, 3.0
t1 = time.time()
ex = exact_thermal(Tr, br, U, mu, beta)
names = ["density n", "double occ. D", "E_kin / N", "<SzSz>_nn"]
print(f"U = {U}, mu = {mu}, beta = {beta}:  exact = "
      + ", ".join(f"{a} {b:.5f}" for a, b in zip(names, ex)) + f"  [{time.time() - t1:.1f} s]")

# U = 0 sanity check of the DQMC machinery: G must equal (1 + e^{-beta K})^-1
q0 = DQMC(Tr, 0.0, 0.3, beta, 0.1)
G0 = q0.green_scratch(0, 1)[0]
Gex = np.linalg.inv(np.eye(6) + expm(-beta * (Tr - 0.3 * np.eye(6))))
assert np.allclose(G0, Gex, atol=1e-10)
print("check passed: at U = 0 the stabilised G equals (1 + e^{-beta K})^-1")

res = {}
for dtau, nmeas in ((0.1, 960), (0.05, 480)):
    t1 = time.time()
    data, signs, q = run_dqmc(Tr, br, U, mu, beta, dtau, nwarm=100, nmeas=nmeas, seed=1)
    mean = data.mean(axis=0) / signs.mean()
    errs = np.array([err(data[:, k]) for k in range(4)])
    res[dtau] = (mean, errs, data)
    print(f"dtau = {dtau}: L = {q.L}, <sign> = {signs.mean():.3f}, max wrap error before "
          f"restabilisation = {q.max_wrap_err:.1e}  [{time.time() - t1:.1f} s]")
    for k in range(4):
        z = (mean[k] - ex[k]) / errs[k] if errs[k] > 1e-12 else 0.0
        print(f"    {names[k]:14s} DQMC {mean[k]: .5f} +- {errs[k]:.5f}   exact {ex[k]: .5f}"
              f"   diff/err = {z: .2f}")
    assert np.all(signs == 1), "bipartite half filling must be sign-free"
    assert q.max_wrap_err < 1e-6
# density is exactly 1 at mu = 0 by particle-hole symmetry, for every configuration
assert abs(res[0.1][0][0] - 1) < 1e-10
# Trotter-extrapolated (dtau^2) double occupancy and kinetic energy
for k in (1, 2, 3):
    m1, e1 = res[0.1][0][k], res[0.1][1][k]
    m2, e2 = res[0.05][0][k], res[0.05][1][k]
    mext = (4 * m2 - m1) / 3
    eext = np.sqrt(16 * e2 ** 2 + e1 ** 2) / 3
    print(f"    dtau->0 extrapolation of {names[k]:14s}: {mext: .5f} +- {eext:.5f}   exact {ex[k]: .5f}")
    assert abs(m2 - ex[k]) < 4 * e2 + 0.01
    assert abs(mext - ex[k]) < 4 * eext + 0.005
print("check passed: sign = 1, n = 1 exactly, DQMC agrees with ED within errors + Trotter")

# =====================================================================
#  Part C: binning analysis
# =====================================================================
print("=" * 70)
print("Part C: binning and autocorrelation")
print("=" * 70)
x = res[0.1][2][:, 1]
bins = binning(x)
naive = bins[0, 1]
plateau = bins[-2:, 1].mean()
# sigma^2_plateau = (1 + 2 tau_int) sigma^2_naive; clip statistical noise below zero
tau_int = max(0.0, 0.5 * ((plateau / naive) ** 2 - 1))
print("bin size   error of <D>")
for b, e in bins:
    print(f"{int(b):6d}   {e:.6f}")
print(f"integrated autocorrelation time of D (in sweeps): tau_int ~ {tau_int:.2f}")
assert plateau >= 0.8 * naive
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(x[:400], lw=0.7)
ax[0].axhline(ex[1], color="k", ls="--", label="exact")
ax[0].set_xlabel("measurement sweep"); ax[0].set_ylabel("double occupancy (sweep average)")
ax[0].legend()
ax[1].semilogx(bins[:, 0], bins[:, 1], "o-")
ax[1].set_xlabel("bin size (sweeps)"); ax[1].set_ylabel(r"error estimate $\sigma_{\bar D}$")
ax[1].set_title(r"binning: plateau $\Rightarrow$ reliable error")
savefig(fig, 11, "dqmc_binning")

fig, ax = plt.subplots(figsize=(5, 3.8))
dts = np.array([0.1, 0.05])
for k, mk in ((1, "o"), (3, "s")):
    ax.errorbar(dts ** 2, [res[d][0][k] for d in dts], [res[d][1][k] for d in dts],
                fmt=mk, capsize=3, label=f"DQMC {names[k]}")
    ax.axhline(ex[k], color="k", lw=0.8, ls="--")
ax.set_xlabel(r"$\Delta\tau^2$"); ax.set_ylabel("observable")
ax.set_title(r"6-site ring, $U=4$, $\beta=3$ (dashed: ED)")
ax.legend(fontsize=8)
savefig(fig, 11, "dqmc_vs_ed")

# =====================================================================
#  Part D: average sign
# =====================================================================
print("=" * 70)
print("Part D: the average sign")
print("=" * 70)
hon = lattices.honeycomb().cluster((2, 3), t=1.0)
kag = lattices.kagome().cluster((2, 2), t=1.0)
tri = lattices.triangular().cluster((3, 3), t=1.0)
for c in (hon, kag, tri):
    assert np.max(np.abs(c["T"])) == 1.0          # no doubled bonds on these tori
# kagome: with H = -t sum c^dag c and t > 0 the flat band is at +2t; mu = 0 in the
# particle-hole form is NOT half filling of this non-bipartite lattice.
cases = [("honeycomb N=12, U=4, mu=0 (half filling)", hon["T"], 4.0, 0.0),
         ("honeycomb N=12, U=4, mu=-1 (doped)", hon["T"], 4.0, -1.0),
         ("triangular N=9, U=4, mu=0", tri["T"], 4.0, 0.0),
         ("kagome N=12, U=4, mu=0", kag["T"], 4.0, 0.0),
         ("kagome N=12, U=-4, mu=0.5 (attractive)", kag["T"], -4.0, 0.5)]
betas = [2.0, 4.0, 6.0, 8.0]
dts = 0.25            # coarse Trotter step: the sign is a property of the discretised weight
sign_tab = {}
for name, Tm, Uc, m in cases:
    row = []
    for b in betas:
        q = DQMC(Tm, Uc, m, b, dts, seed=7)
        for _ in range(20):
            q.sweep()
        ss, dd = [], []
        for _ in range(100):
            acc = []
            q.sweep(measure=lambda G: acc.append(np.mean(2 - np.diag(G[1]) - np.diag(G[-1]))))
            ss.append(q.sign); dd.append(q.sign * np.mean(acc))
        # consistency: the running sign equals the sign recomputed from scratch
        assert q.sign == q.weight_sign()
        ss = np.array(ss)
        nmean = np.mean(dd) / ss.mean() if abs(ss.mean()) > 0.05 else np.nan
        row.append((ss.mean(), err(ss, 10), nmean))
    sign_tab[name] = row
    print(name)
    for b, (sv, e, n) in zip(betas, row):
        print(f"    beta = {b:3.1f}:  <sign> = {sv: .3f} +- {e:.3f}   <n> = {n:.3f}")
assert all(r[0] == 1.0 for r in sign_tab[cases[0][0]])
assert all(r[0] == 1.0 for r in sign_tab[cases[-1][0]])
assert sign_tab[cases[2][0]][-1][0] < 0.9 and sign_tab[cases[3][0]][-1][0] < 0.9
print("check passed: running sign = sign recomputed from scratch; half-filled honeycomb and")
print("              attractive kagome are sign-free; frustrated clusters have <sign> < 0.9 at beta = 8")

fig, ax = plt.subplots(figsize=(5.5, 4))
for (name, _, _, _), mk in zip(cases, "osd^v"):
    r = np.array(sign_tab[name])
    ax.errorbar(betas, r[:, 0], r[:, 1], fmt=mk + "-", capsize=3, label=name)
ax.set_xlabel(r"$\beta t$"); ax.set_ylabel(r"$\langle \mathrm{sign}\rangle$")
ax.set_title(r"DQMC average sign, $\Delta\tau = 0.25$")
ax.set_ylim(-0.1, 1.1); ax.legend(fontsize=8)
savefig(fig, 11, "dqmc_average_sign")

print(f"total runtime {time.time() - T0:.1f} s wall, {time.process_time():.1f} s CPU")
