"""Lab 34 - A small, reusable toolkit for finite-size extrapolation and error analysis.

Every correlated-electron paper that reports a number from a finite cluster
(ED, DMRG, QMC, DMFT on a cluster, ...) must answer two questions:

  1. What is the *statistical* error of each data point?   (binning, jackknife,
     bootstrap; correlated Monte-Carlo samples)
  2. What is the *systematic* error of the extrapolation L -> infinity?
     (choice of scaling form, fit window, number of correction terms)

This lab packages a few honest tools for both and applies them to a problem
with a known answer: the ground-state energy per site of the spin-1/2
Heisenberg chain, H = J sum_i S_i . S_{i+1} with periodic boundaries, whose
thermodynamic-limit value from the Bethe ansatz is

    e_inf = 1/4 - ln 2 = -0.443147180559945...   (J = 1)

Conformal field theory (central charge c = 1, spin-wave velocity v = pi/2)
predicts the leading finite-size correction for periodic chains,

    E0(L)/L = e_inf - pi v c / (6 L^2) + ...     (with log corrections),

and a lowest triplet gap Delta(L) ~ 2 pi v x / L with x = 1/2, i.e.
L Delta(L) -> pi^2/2 (approached only logarithmically slowly).

Sections
--------
A. A vectorised Sz = 0 Heisenberg builder, cross-checked against scslib.
B. ED energies for L = 8 ... 22, and E0(4) = -2 exact check.
C. Extrapolation: weighted polynomial fits in 1/L^2 over many fit windows
   and orders -> central value + systematic spread; central charge.
D. Synthetic "QMC-like" noise: parametric bootstrap of the fit and an
   interval-coverage test (are the error bars honest?).
E. Binning analysis of an autocorrelated AR(1) series with known tau_int.
F. Spin gap: why 1/L extrapolations with log corrections are dangerous.

Run from the repository root:  python3 code/labs/ch34_research_frontiers.py
"""
import os
# One BLAS thread: the lab is meant for one core, and oversubscribed threads
# make the sparse Lanczos runs much slower on a busy machine.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import time  # noqa: E402
import itertools  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scslib import lattices, fock, greens  # noqa: E402,F401
from scslib.plotting import savefig, bandplot, plt  # noqa: E402,F401

E_BETHE = 0.25 - np.log(2.0)          # Bethe-ansatz energy per site, J = 1
V_SPIN = np.pi / 2                     # des Cloizeaux-Pearson spin velocity
RNG = np.random.default_rng(20261215)  # fixed seed: reproducibility


# =====================================================================
# Toolkit part 1: fits with covariance
# =====================================================================
def polyfit_cov(x, y, sigma, order):
    """Weighted least-squares fit y = sum_k p_k x^k, k = 0..order.

    Returns (p, cov, chi2, dof).  If ``sigma`` is None all weights are 1 and
    the covariance is rescaled by chi2/dof (the usual 'unknown error' case)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    w = np.ones_like(y) if sigma is None else 1.0 / np.asarray(sigma, float)
    X = np.vander(x, order + 1, increasing=True)        # design matrix
    Xw, yw = X * w[:, None], y * w
    p, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    r = yw - Xw @ p
    chi2 = float(r @ r)
    dof = len(y) - (order + 1)
    cov = np.linalg.inv(Xw.T @ Xw)
    if sigma is None and dof > 0:
        cov *= chi2 / dof
    return p, cov, chi2, dof


def window_scan(L, y, sigma=None, orders=(1, 2), min_points_extra=1, Lmin_list=None):
    """Fit e(L) = p0 + p1/L^2 + p2/L^4 ... over many windows L >= Lmin.

    Returns a list of dicts (Lmin, order, e_inf, err, chi2/dof).  The spread
    of e_inf over acceptable fits is the *systematic* error."""
    L = np.asarray(L, float)
    out = []
    Lmin_list = Lmin_list if Lmin_list is not None else sorted(set(L))
    for Lmin in Lmin_list:
        m = L >= Lmin
        for order in orders:
            if m.sum() < order + 1 + min_points_extra:
                continue
            s = None if sigma is None else np.asarray(sigma)[m]
            p, cov, chi2, dof = polyfit_cov(1.0 / L[m] ** 2, y[m], s, order)
            out.append(dict(Lmin=int(Lmin), order=order, e=p[0],
                            err=np.sqrt(cov[0, 0]), p1=p[1],
                            chi2dof=chi2 / dof if dof > 0 else np.nan))
    return out


# =====================================================================
# Toolkit part 2: resampling
# =====================================================================
def parametric_bootstrap(x, y, sigma, order, nboot=2000, rng=RNG):
    """Resample y_i -> y_i + sigma_i * N(0,1), refit, return the samples of p0."""
    samples = np.empty(nboot)
    for b in range(nboot):
        yb = y + sigma * rng.standard_normal(len(y))
        samples[b] = polyfit_cov(x, yb, sigma, order)[0][0]
    return samples


def jackknife(data, estimator):
    """Delete-one jackknife of an arbitrary (possibly nonlinear) estimator."""
    data = np.asarray(data)
    n = len(data)
    full = estimator(data)
    loo = np.array([estimator(np.delete(data, i, axis=0)) for i in range(n)])
    mean_loo = loo.mean(axis=0)
    bias = (n - 1) * (mean_loo - full)
    err = np.sqrt((n - 1) / n * np.sum((loo - mean_loo) ** 2, axis=0))
    return full - bias, err


def binning_analysis(series, min_bins=64):
    """Error of the mean vs bin size 2^l for a correlated time series.

    Returns (bin_sizes, errors).  For a series with integrated
    autocorrelation time tau_int the errors plateau at
    sigma_naive * sqrt(2 tau_int)."""
    x = np.asarray(series, float)
    sizes, errs = [], []
    size = 1
    while len(x) >= min_bins:
        n = len(x)
        errs.append(np.std(x, ddof=1) / np.sqrt(n))
        sizes.append(size)
        x = 0.5 * (x[: 2 * (n // 2)][0::2] + x[: 2 * (n // 2)][1::2])
        size *= 2
    return np.array(sizes), np.array(errs)


def tau_int_from_binning(errs, plateau_levels=3):
    """tau_int = 0.5 (sigma_plateau / sigma_naive)^2, plateau = mean of the
    last ``plateau_levels`` levels that still have >= min_bins bins."""
    plateau = np.mean(errs[-plateau_levels:])
    return 0.5 * (plateau / errs[0]) ** 2, plateau


# =====================================================================
# Physics: vectorised Heisenberg chain in a fixed-Sz sector
# =====================================================================
def sector_states(L, nup):
    """All L-bit integers with nup set bits, sorted (Sz = nup - L/2)."""
    st = np.fromiter((sum(1 << m for m in c)
                      for c in itertools.combinations(range(L), nup)),
                     dtype=np.int64)
    st.sort()
    return st


def heisenberg_chain_sparse(L, nup, J=1.0):
    """H = J sum_i S_i.S_{i+1}, periodic, in the sector with nup up spins.

    Vectorised over basis states: each bond either contributes -J/4 on the
    diagonal and a spin flip of amplitude J/2 (antiparallel), or +J/4."""
    st = sector_states(L, nup)
    dim = len(st)
    diag = np.zeros(dim)
    rows, cols = [], []
    idx = np.arange(dim)
    for i in range(L):
        j = (i + 1) % L
        si = (st >> i) & 1
        sj = (st >> j) & 1
        anti = si != sj
        diag += np.where(anti, -0.25, 0.25) * J
        flipped = st[anti] ^ ((1 << i) | (1 << j))
        rows.append(np.searchsorted(st, flipped))
        cols.append(idx[anti])
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.full(len(rows), 0.5 * J)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim))
    H = H + sp.diags(diag)
    return H.tocsr()


def lowest(H):
    if H.shape[0] <= 400:
        return float(np.linalg.eigvalsh(H.toarray())[0])
    v0 = np.ones(H.shape[0]) / np.sqrt(H.shape[0])   # deterministic start
    return float(spla.eigsh(H, k=1, which="SA", v0=v0, tol=1e-12)[0][0])


def main():
    t_start = time.time()
    print("=" * 70)
    print("Lab 34: finite-size extrapolation and error-analysis toolkit")
    print("=" * 70)

    # -----------------------------------------------------------------
    # A. Cross-check the vectorised builder against scslib (benchmarking!)
    # -----------------------------------------------------------------
    for L in (6, 10):
        bonds = [(i, (i + 1) % L) for i in range(L)]
        Hs, _ = fock.heisenberg_hamiltonian(bonds, L, J=1.0, nup=L // 2)
        e_scs = greens.ground_state(Hs)[0][0]
        e_vec = lowest(heisenberg_chain_sparse(L, L // 2))
        print(f"[A] L={L:2d}: scslib E0 = {e_scs:.12f}, vectorised E0 = {e_vec:.12f}")
        assert abs(e_scs - e_vec) < 1e-9
    e4 = lowest(heisenberg_chain_sparse(4, 2))
    assert abs(e4 + 2.0) < 1e-12, "4-site ring must have E0 = -2J"
    print("[A] check passed: builders agree; 4-site ring E0 = -2J exactly")

    # -----------------------------------------------------------------
    # B. ED energies and triplet gaps
    # -----------------------------------------------------------------
    Ls = np.array([8, 10, 12, 14, 16, 18, 20, 22])
    E0, gap = [], []
    print("\n[B]  L     dim(Sz=0)      E0/L            L*Delta     time(s)")
    for L in Ls:
        t0 = time.time()
        H0 = heisenberg_chain_sparse(L, L // 2)
        e0 = lowest(H0)
        e1 = lowest(heisenberg_chain_sparse(L, L // 2 + 1))   # Sz = 1 triplet
        E0.append(e0 / L)
        gap.append(e1 - e0)
        print(f"     {L:2d}  {H0.shape[0]:9d}   {e0 / L:.10f}   {L * (e1 - e0):.6f}"
              f"   {time.time() - t0:6.2f}")
    E0, gap = np.array(E0), np.array(gap)
    assert np.all(np.diff(E0) > 0), "PBC energies per site should rise towards e_inf"
    assert np.all(E0 < E_BETHE), "PBC chain energies lie below e_inf"

    # -----------------------------------------------------------------
    # C. Deterministic extrapolation: window/order scan = systematic error
    # -----------------------------------------------------------------
    print("\n[C] fits of E0/L = e_inf + a/L^2 (+ b/L^4) over windows L >= Lmin")
    fits = window_scan(Ls, E0, sigma=None, orders=(1, 2), Lmin_list=[8, 10, 12, 14, 16])
    for f in fits:
        print(f"    Lmin={f['Lmin']:2d} order={f['order']}  e_inf={f['e']:.8f}"
              f"  (dev from Bethe {f['e'] - E_BETHE:+.2e})  a={f['p1']:.4f}")
    es = np.array([f["e"] for f in fits])
    e_central = np.median(es)
    e_sys = 0.5 * (es.max() - es.min())
    print(f"    central (median) e_inf = {e_central:.8f} +/- {e_sys:.1e} (half spread)")
    print(f"    Bethe ansatz     e_inf = {E_BETHE:.8f}")
    assert abs(e_central - E_BETHE) < max(2 * e_sys, 2e-5)
    # central charge from the 1/L^2 coefficient of the best (largest-L) linear fit
    a_lin = [f["p1"] for f in fits if f["order"] == 1][-1]
    c_est = -6 * a_lin / (np.pi * V_SPIN)
    print(f"    central charge from a = -pi v c/6:  c = {c_est:.3f} (CFT: 1, log corrections)")
    assert abs(c_est - 1.0) < 0.1
    print("[C] check passed: extrapolation brackets Bethe value; c ~ 1")

    # -----------------------------------------------------------------
    # D. Noisy 'QMC-like' data: bootstrap and coverage of error bars
    # -----------------------------------------------------------------
    print("\n[D] add Gaussian noise sigma to E0/L, fit, bootstrap; repeat to test coverage")
    x = 1.0 / Ls.astype(float) ** 2
    results = {}
    for sigma_val in (1e-4, 1e-6):
        sig = np.full(len(Ls), sigma_val)
        for order in (1, 2):
            hits1, hits2, chis = 0, 0, []
            ntrial = 200
            for _ in range(ntrial):
                y = E0 + sig * RNG.standard_normal(len(Ls))
                p, cov, chi2, dof = polyfit_cov(x, y, sig, order)
                err = np.sqrt(cov[0, 0])
                hits1 += abs(p[0] - E_BETHE) < err
                hits2 += abs(p[0] - E_BETHE) < 2 * err
                chis.append(chi2 / dof)
            results[(sigma_val, order)] = (hits1 / ntrial, hits2 / ntrial, np.mean(chis), err)
            print(f"    sigma={sigma_val:.0e} order={order}: 1-sigma coverage {hits1 / ntrial:.2f}"
                  f", 2-sigma {hits2 / ntrial:.2f}, <chi2/dof> = {np.mean(chis):8.2f},"
                  f" fit error = {err:.1e}")
    # large noise, order 2: statistics dominate -> honest coverage
    cov1, cov2, chi, _ = results[(1e-4, 2)]
    assert 0.55 < cov1 < 0.85 and cov2 > 0.85 and chi < 2.0
    # tiny noise, order 1: bias dominates -> error bars lie, chi2/dof screams
    cov1b, _, chib, _ = results[(1e-6, 1)]
    assert cov1b < 0.2 and chib > 10
    # tiny noise, order 2: chi2/dof ~ 1 yet the interval misses -> hidden bias
    cov1c, _, chic, _ = results[(1e-6, 2)]
    assert cov1c < 0.3 and chic < 1.5
    print("[D] check passed: honest coverage when noise dominates; chi2/dof flags bias"
          " for order 1 but NOT for order 2 (log corrections hide in a good chi2)")

    # one bootstrap distribution for the figure
    sig = np.full(len(Ls), 1e-4)
    yb0 = E0 + sig * RNG.standard_normal(len(Ls))
    boot = parametric_bootstrap(x, yb0, sig, 2, nboot=2000)
    p_once, cov_once, _, _ = polyfit_cov(x, yb0, sig, 2)
    print(f"    one data set: e_inf = {p_once[0]:.6f} +/- {np.sqrt(cov_once[0, 0]):.6f} (fit),"
          f" bootstrap std = {boot.std(ddof=1):.6f}")
    assert abs(boot.std(ddof=1) / np.sqrt(cov_once[0, 0]) - 1) < 0.1

    # -----------------------------------------------------------------
    # E. Binning analysis of a correlated series with known tau_int
    # -----------------------------------------------------------------
    print("\n[E] binning analysis of an AR(1) series x_t = phi x_{t-1} + noise")
    phi = 0.9
    n = 2 ** 21
    eps = RNG.standard_normal(n)
    # x_t = phi x_{t-1} + eps_t, started in the stationary distribution
    xs = lfilter([1.0], [1.0, -phi], eps, zi=[phi * RNG.standard_normal() / np.sqrt(1 - phi ** 2)])[0]
    xs += E_BETHE                               # pretend it is an energy estimator
    sizes, errs = binning_analysis(xs)
    tau_est, plateau = tau_int_from_binning(errs)
    tau_exact = 0.5 * (1 + phi) / (1 - phi)
    print(f"    naive error = {errs[0]:.3e},  plateau = {plateau:.3e}")
    print(f"    tau_int: binning {tau_est:.2f}, exact (1+phi)/(2(1-phi)) = {tau_exact:.2f}")
    assert abs(tau_est / tau_exact - 1) < 0.15
    # jackknife of a nonlinear estimator (ratio <x^2>/<x>^2 ) on binned data
    blocks = xs[: (n // 2048) * 2048].reshape(-1, 2048).mean(axis=1)
    jk_mean, jk_err = jackknife(blocks, lambda d: np.mean(d))
    print(f"    jackknife on 2048-blocks: mean = {jk_mean:.5f} +/- {jk_err:.5f}")
    assert abs(jk_err / plateau - 1) < 0.25
    print("[E] check passed: binning recovers tau_int; jackknife agrees with plateau")

    # -----------------------------------------------------------------
    # F. Spin gap: L*Delta drifts logarithmically -> naive fits mislead
    # -----------------------------------------------------------------
    print("\n[F] triplet gap: fit Delta(L) = d0 + d1/L + d2/L^2")
    xg = 1.0 / Ls.astype(float)
    pg, covg, _, _ = polyfit_cov(xg, gap, None, 2)
    print(f"    extrapolated gap d0 = {pg[0]:+.4f} +/- {np.sqrt(covg[0, 0]):.4f} (true: 0)")
    print(f"    L*Delta at L=22 = {Ls[-1] * gap[-1]:.4f}; CFT limit pi^2/2 = {np.pi ** 2 / 2:.4f}")
    assert abs(pg[0]) < 0.05
    nsig = abs(pg[0]) / np.sqrt(covg[0, 0])
    print(f"    the naive fit 'excludes' the exact gap 0 by {nsig:.0f} standard errors")
    assert nsig > 5        # statistical error bars of a wrong form are meaningless
    assert Ls[-1] * gap[-1] < np.pi ** 2 / 2   # approached from below

    # -----------------------------------------------------------------
    # Figures
    # -----------------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axs[0]
    ax.plot(x, E0, "o", color="C0", label="ED, PBC")
    xx = np.linspace(0, x.max() * 1.05, 200)
    for f in fits:
        if f["Lmin"] in (8, 14):
            m = Ls >= f["Lmin"]
            p = polyfit_cov(x[m], E0[m], None, f["order"])[0]
            ax.plot(xx, np.polyval(p[::-1], xx), lw=1,
                    label=f"order {f['order']}, L>={f['Lmin']}")
    ax.axhline(E_BETHE, color="k", ls="--", lw=1, label=r"Bethe $1/4-\ln 2$")
    ax.set_xlabel(r"$1/L^2$")
    ax.set_ylabel(r"$E_0/(JL)$")
    ax.set_title("Heisenberg chain: extrapolation in $1/L^2$")
    ax.legend(fontsize=8)
    ax = axs[1]
    lab = [f"{f['Lmin']},{f['order']}" for f in fits]
    ax.errorbar(range(len(fits)), (es - E_BETHE) * 1e6, fmt="s", color="C3")
    ax.axhline(0, color="k", lw=1)
    ax.axhspan((e_central - e_sys - E_BETHE) * 1e6, (e_central + e_sys - E_BETHE) * 1e6,
               color="C3", alpha=0.15, label="systematic band")
    ax.set_xticks(range(len(fits)))
    ax.set_xticklabels(lab, rotation=60, fontsize=8)
    ax.set_xlabel("fit (Lmin, order)")
    ax.set_ylabel(r"$(e_\infty^{fit}-e_{BA})\times 10^6$")
    ax.set_title("Fit-window scan")
    ax.legend(fontsize=8)
    savefig(fig, 34, "extrapolation")

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axs[0]
    ax.semilogx(sizes, errs / errs[0], "o-")
    ax.axhline(np.sqrt(2 * tau_exact), color="k", ls="--",
               label=r"$\sqrt{2\tau_{int}}$ exact")
    ax.set_xlabel("bin size")
    ax.set_ylabel(r"$\sigma_{bin}/\sigma_{naive}$")
    ax.set_title(r"Binning, AR(1) $\phi=0.9$")
    ax.legend(fontsize=8)
    ax = axs[1]
    ax.hist((boot - E_BETHE) * 1e4, bins=50, color="C2", alpha=0.8)
    ax.axvline(0, color="k", ls="--", label="Bethe")
    ax.set_xlabel(r"$(e_\infty^{boot}-e_{BA})\times 10^4$")
    ax.set_title(r"Bootstrap, $\sigma=10^{-4}$, order 2")
    ax.legend(fontsize=8)
    ax = axs[2]
    ax.plot(1.0 / Ls, Ls * gap, "o-", label=r"$L\Delta(L)$")
    ax.axhline(np.pi ** 2 / 2, color="k", ls="--", label=r"$\pi^2/2$")
    ax.set_xlabel(r"$1/L$")
    ax.set_xlim(0, None)
    ax.set_title("Triplet gap: log corrections")
    ax.legend(fontsize=8)
    savefig(fig, 34, "errors")

    print(f"\nall checks passed; total runtime {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
