"""Lab 03 - Green's functions, spectral functions and Matsubara sums.

What this lab does
------------------
A. Matsubara frequency sums done numerically and compared with the closed
   forms derived in the chapter (Fermi function, Bose function, the
   "Lindhard" pair sum), with and without subtraction of the 1/(i w_n) tail.
B. The Hubbard atom: G(i w_n), its density from a Matsubara sum versus the
   thermal average.
C. The Hubbard dimer at half filling: exact Lehmann poles and weights from full
   diagonalisation, compared with the Lanczos continued fraction; the exact
   self-energy Sigma_{b,a}(w) = U/2 + (U^2/4)/(w -+ 3t); second-order
   perturbation theory and the Hubbard-I approximation against the exact
   answer.
D. A 6-site Hubbard ring at half filling: momentum-resolved A(k, w), the
   spectral sum rule and the first two moments, the weight of the lowest addition
   peak at k = 2 pi/3 (a finite-size "Z"), and second-order Sigma vs exact.
E. The 12-site (2x2) kagome cluster with N_up = N_dn = 4 (2 electrons per
   unit cell, a closed shell at U = 0): local spectral function at U = 0
   (checked against the single-particle levels) and U = 4, with sum rule and
   first moment.  A small vectorised Hubbard builder is written here because
   the sectors (up to 392 040 states) are too large for the pure-Python one.
F. Why analytic continuation is ill-posed: singular values of the kernel
   K(i w_n, w) = 1/(i w_n - w), and two very different spectra whose
   Matsubara Green's functions agree to ~1e-3.

Conventions: H = -t sum c^dag c + U sum n_up n_dn (- mu N), t = 1, hbar = 1.
At T = 0 the ED energies are measured with mu = 0 unless stated: particle
poles at E_n(N+1) - E_0(N), hole poles at E_0(N) - E_m(N-1).
Run from the repository root:  python3 code/labs/ch03_greens_functions.py
"""
import os
import sys
import time
import itertools
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scslib import lattices, fock, greens  # noqa: E402
from scslib.plotting import savefig, plt  # noqa: E402

t_start = time.time()
rng = np.random.default_rng(3)


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    assert ok, name


# ---------------------------------------------------------------- section A
print("A. Matsubara sums vs closed forms")
beta = 10.0
nmax = 200000
wn = greens.matsubara(beta, nmax)                       # w_n >= 0
wn_all = np.concatenate([-wn[::-1], wn])                # symmetric set
for eps in (-0.7, 0.0, 0.4):
    # T sum_n e^{i w_n 0+} / (i w_n - eps): subtract the tail 1/(i w_n), whose
    # sum with the convergence factor is 1/2.
    raw = np.sum(1.0 / (1j * wn_all - eps)).real / beta                  # symmetric, no factor
    # subtract the tails 1/(i w_n) (sum: 1/2) and eps/(i w_n)^2 (sum: -eps beta/4)
    sub = (np.sum(1.0 / (1j * wn_all - eps) - 1.0 / (1j * wn_all) - eps / (1j * wn_all) ** 2).real
           / beta + 0.5 - eps * beta / 4)
    exact = greens.fermi(eps, beta)
    print(f"  eps={eps:+.1f}: symmetric raw sum + 1/2 = {raw + 0.5:.8f}, "
          f"tail-subtracted = {sub:.8f}, f(eps) = {exact:.8f}")
    assert abs(sub - exact) < 1e-10
check("fermionic sum T sum e^{iw0+}/(iw-eps) = f(eps)", True)
vm = 2 * np.pi * np.arange(-nmax, nmax + 1) / beta
for eps in (0.3, 1.1):
    s = np.sum(1.0 / (1j * vm - eps)).real / beta
    exact = -(greens.bose(eps, beta) + 0.5)
    print(f"  bosonic symmetric sum T sum 1/(i nu_m - eps), eps={eps}: {s:.8f}  vs  -(n_B + 1/2) = {exact:.8f}")
    assert abs(s - exact) < 1e-5
check("bosonic sum = -(n_B(eps) + 1/2) (symmetric summation)", True)
e1, e2 = -0.3, 0.8
pair_raw = np.sum(1.0 / ((1j * wn_all - e1) * (1j * wn_all - e2))).real / beta
# subtract the 1/(i w_n)^2 tail, whose full sum is T sum -1/w_n^2 = -beta/4
pair = np.sum(1.0 / ((1j * wn_all - e1) * (1j * wn_all - e2)) + 1.0 / wn_all ** 2).real / beta - beta / 4
lind = (greens.fermi(e1, beta) - greens.fermi(e2, beta)) / (e1 - e2)
print(f"  pair sum: raw {pair_raw:.10f}, tail-subtracted {pair:.10f}, (f1-f2)/(e1-e2) = {lind:.10f}")
check("pair sum T sum 1/((iw-e1)(iw-e2)) = (f1 - f2)/(e1 - e2)", abs(pair - lind) < 1e-9)
# convergence of the tail-subtracted vs raw sum with cutoff
cut = np.unique(np.logspace(1, 5, 25).astype(int))
err_raw, err_sub = [], []
eps = 0.4
for nc in cut:
    w = greens.matsubara(beta, nc)
    w2 = np.concatenate([-w[::-1], w])
    g = 1.0 / (1j * w2 - eps)
    # symmetric sum: the 1/(i w_n) tail cancels pairwise, error ~ 1/N from eps/w_n^2
    err_raw.append(abs(np.sum(g).real / beta + 0.5 - greens.fermi(eps, beta)))
    # also subtract the eps/(i w_n)^2 tail, whose full sum is -eps beta/4: error ~ 1/N^3
    corr = np.sum(g - 1.0 / (1j * w2) - eps / (1j * w2) ** 2).real / beta + 0.5 - eps * beta / 4
    err_sub.append(abs(corr - greens.fermi(eps, beta)))
print(f"  convergence at N = {cut[-1]}: symmetric sum error {err_raw[-1]:.1e}, "
      f"with 1/(iw)^2 tail removed {err_sub[-1]:.1e}")
assert err_sub[-1] < 1e-3 * err_raw[-1]

# ---------------------------------------------------------------- section B
print("\nB. Hubbard atom")
U, mu, beta_a = 4.0, 1.3, 5.0
Z = 1 + 2 * np.exp(beta_a * mu) + np.exp(-beta_a * (U - 2 * mu))
n_sig = (np.exp(beta_a * mu) + np.exp(-beta_a * (U - 2 * mu))) / Z
w = greens.matsubara(beta_a, 100000)
w2 = np.concatenate([-w[::-1], w])
G_at = (1 - n_sig) / (1j * w2 + mu) + n_sig / (1j * w2 + mu - U)
n_mats = np.sum(G_at - 1.0 / (1j * w2)).real / beta_a + 0.5
check("atom: T sum G(iw_n) e^{iw0+} = <n_sigma> (thermal)", abs(n_mats - n_sig) < 1e-5,
      f"({n_mats:.7f} vs {n_sig:.7f})")
hf = 1j * w2[-1] * G_at[-1]
check("atom: i w_n G(i w_n) -> 1 at large w_n (sum rule)", abs(hf - 1) < 1e-4,
      f"(|iwG - 1| = {abs(hf - 1):.1e})")


# ---------------------------------------------------------------- helpers
def sector_states(N, nup, ndn):
    ups = [sum(1 << m for m in c) for c in itertools.combinations(range(N), nup)]
    dns = [sum(1 << m for m in c) for c in itertools.combinations(range(N), ndn)]
    return np.sort(np.array([u | (d << N) for u in ups for d in dns], dtype=np.int64))


def parity_below(s, m):
    """(-1)^(number of occupied modes below m), vectorised."""
    return 1 - 2 * (np.bitwise_count(s & ((1 << m) - 1)) & 1).astype(np.int64)


def hopping_matrix(T, states):
    """Sparse sum_{ij s} T_ij c^dag_is c_js on a sorted array of states."""
    N = T.shape[0]
    rows, cols, vals = [], [], []
    for i in range(N):
        for j in range(N):
            if i == j or T[i, j] == 0:
                continue
            for off in (0, N):
                mi, mj = i + off, j + off
                sel = np.nonzero(((states >> mj) & 1).astype(bool) & ~((states >> mi) & 1).astype(bool))[0]
                s = states[sel]
                sg = parity_below(s, mj)
                s1 = s ^ (1 << mj)
                sg = sg * parity_below(s1, mi)
                s2 = s1 | (1 << mi)
                rows.append(np.searchsorted(states, s2)); cols.append(sel); vals.append(sg * T[i, j])
    rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
    dim = len(states)
    return sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim))


def double_occ(states, N):
    return sum(((states >> i) & 1) * ((states >> (N + i)) & 1) for i in range(N)).astype(float)


def apply_cvec(vec, s_from, s_to, mode, dagger):
    """Vectorised c / c^dag on a vector over sorted state arrays."""
    occ = ((s_from >> mode) & 1).astype(bool)
    sel = np.nonzero(~occ if dagger else occ)[0]
    s = s_from[sel]
    out = np.zeros(len(s_to), complex)
    out[np.searchsorted(s_to, s ^ (1 << mode))] = parity_below(s, mode) * vec[sel]
    return out


def lehmann_dense(T, U, nup, ndn, phi_coef, mu=0.0):
    """Exact T=0 poles/weights for the operator c^dag_phi = sum_j phi_j c^dag_{j up}.

    Returns (E0, particle poles, particle weights, hole poles, hole weights)."""
    N = T.shape[0]
    out = {}
    for key, (a, b) in (("0", (nup, ndn)), ("p", (nup + 1, ndn)), ("h", (nup - 1, ndn))):
        st = sector_states(N, a, b)
        H = (hopping_matrix(T, st) + sp.diags(U * double_occ(st, N) - mu * (a + b))).toarray()
        out[key] = (st, *np.linalg.eigh(H))
    st0, E, V = out["0"]
    E0, g = E[0], V[:, 0]
    assert E[1] - E[0] > 1e-8, "degenerate ground state"
    php = sum(phi_coef[j] * apply_cvec(g, st0, out["p"][0], j, True) for j in range(N))
    phh = sum(np.conj(phi_coef[j]) * apply_cvec(g, st0, out["h"][0], j, False) for j in range(N))
    wp = np.abs(out["p"][2].conj().T @ php) ** 2
    wh = np.abs(out["h"][2].conj().T @ phh) ** 2
    pp, wp = merge_poles(out["p"][1] - E0, wp)
    hp, wh = merge_poles(E0 - out["h"][1], wh)
    return E0, pp, wp, hp, wh


def merge_poles(e, w, tol=1e-8):
    """Sum the weights of degenerate poles (a degenerate eigenspace can split
    one physical pole over several eigenvectors)."""
    o = np.argsort(e)
    e, w = e[o], w[o]
    E, W = [e[0]], [w[0]]
    for x, y in zip(e[1:], w[1:]):
        if abs(x - E[-1]) < tol:
            W[-1] += y
        else:
            E.append(x); W.append(y)
    return np.array(E), np.array(W)


def sigma2(T, nocc, U, z):
    """Second-order self-energy matrix Sigma_ij(z) at T=0 around the U=0
    Slater determinant (paramagnetic, Hartree term excluded):
    U^2 sum_abc psi_a(i)psi_a(j)* psi_b(i)psi_b(j)* psi_c(j)psi_c(i)*
          [ fb_a fb_b f_c + f_a f_b fb_c ] / (z - e_a - e_b + e_c)."""
    e, psi = np.linalg.eigh(T)
    N = len(e)
    f = np.zeros(N); f[:nocc] = 1.0
    fb = 1 - f
    S = np.zeros((len(z), N, N), complex)
    for a in range(N):
        for b in range(N):
            for c in range(N):
                occ = fb[a] * fb[b] * f[c] + f[a] * f[b] * fb[c]
                if occ == 0:
                    continue
                M = (np.outer(psi[:, a], psi[:, a].conj()) * np.outer(psi[:, b], psi[:, b].conj())
                     * np.outer(psi[:, c].conj(), psi[:, c]))
                S += U ** 2 * occ * M[None] / (z - e[a] - e[b] + e[c])[:, None, None]
    return S


# ---------------------------------------------------------------- section C
print("\nC. Hubbard dimer at half filling (mu = U/2)")
t = 1.0
Td = np.array([[0, -t], [-t, 0]])
Ud = 4.0
res = {}
for name, coef, eps_k in (("bonding", np.array([1, 1]) / np.sqrt(2), -t),
                          ("antibonding", np.array([1, -1]) / np.sqrt(2), +t)):
    E0, pp, wp, hp, wh = lehmann_dense(Td, Ud, 1, 1, coef, mu=Ud / 2)
    keep_p, keep_h = wp > 1e-12, wh > 1e-12
    res[name] = (pp[keep_p], wp[keep_p], hp[keep_h], wh[keep_h])
    print(f"  {name:11s}: particle poles {np.round(pp[keep_p], 6)} weights {np.round(wp[keep_p], 6)}")
    print(f"  {'':11s}  hole poles     {np.round(hp[keep_h], 6)} weights {np.round(wh[keep_h], 6)}")
    check(f"{name}: sum rule (total weight 1)", abs(wp.sum() + wh.sum() - 1) < 1e-12)
    # exact formula for the poles: (w - eps_k)(w + 3 eps_k) = U^2/4 -> w = -eps_k +- sqrt(4t^2 + U^2/4)
    pred = np.sort([-eps_k + s * np.sqrt(4 * t ** 2 + Ud ** 2 / 4) for s in (1, -1)])
    got = np.sort(np.concatenate([pp[keep_p], hp[keep_h]]))
    check(f"{name}: poles = -eps_k +- sqrt(4t^2 + U^2/4)", np.allclose(got, pred),
          f"(pred {np.round(pred, 6)})")
    # self-energy from the Lehmann form at complex z
    z = np.array([0.3 + 0.5j, 1.7 + 0.2j, -2.0 + 0.1j])
    G = (wp[keep_p][None] / (z[:, None] - pp[keep_p][None])).sum(1) + \
        (wh[keep_h][None] / (z[:, None] - hp[keep_h][None])).sum(1)
    Sig = z + Ud / 2 - eps_k - 1 / G                      # G0^{-1} = z + mu - eps_k
    Sig_pred = Ud / 2 + Ud ** 2 / 4 / (z + 3 * eps_k)
    check(f"{name}: Sigma(z) = U/2 + (U^2/4)/(z + 3 eps_k)", np.allclose(Sig, Sig_pred),
          f"(max diff {np.abs(Sig - Sig_pred).max():.1e})")
    # second-order perturbation theory around the half-filled Slater determinant
    S2 = sigma2(Td, 1, Ud, z)
    S2k = np.einsum("i,zij,j->z", coef.conj(), S2, coef)
    check(f"{name}: second-order Sigma^(2) equals the exact Sigma - U/2 for the dimer",
          np.allclose(S2k, Sig - Ud / 2), f"(max diff {np.abs(S2k - (Sig - Ud / 2)).max():.1e})")
    # Hubbard-I: G = 1/(G_at^{-1}(w) - eps_k), G_at = 1/2 [1/(w+U/2) + 1/(w-U/2)]
    hub1 = np.array([eps_k / 2 + s * np.sqrt(eps_k ** 2 / 4 + Ud ** 2 / 4) for s in (-1, 1)])
    print(f"  {'':11s}  Hubbard-I poles {np.round(hub1, 6)}  (exact {np.round(pred, 6)})")

# Lanczos (scslib) vs exact Lehmann for the local G_11
H2, b2 = fock.hubbard_hamiltonian(Td, Ud, 1, 1, mu=Ud / 2)
E0d, Vd = greens.ground_state(H2)
E0d = E0d[0]; gd = Vd[:, 0]
Hp, bp = fock.hubbard_hamiltonian(Td, Ud, 2, 1, mu=Ud / 2)
Hh, bh = fock.hubbard_hamiltonian(Td, Ud, 0, 1, mu=Ud / 2)
eta = 0.08
wgrid = np.linspace(-6, 6, 1201)
z = wgrid + 1j * eta
Gl = greens.lanczos_green(Hp, fock.apply_c(gd, b2, bp, 0, True), E0d, z, +1) + \
    greens.lanczos_green(Hh, fock.apply_c(gd, b2, bh, 0, False), E0d, z, -1)
# local = average of bonding and antibonding
Gex = np.zeros_like(z)
for name in res:
    pp, wp, hp, wh = res[name]
    Gex += 0.5 * ((wp[None] / (z[:, None] - pp[None])).sum(1) + (wh[None] / (z[:, None] - hp[None])).sum(1))
check("dimer: Lanczos local G(w + i eta) == exact Lehmann sum", np.abs(Gl - Gex).max() < 1e-10,
      f"(max diff {np.abs(Gl - Gex).max():.1e})")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(wgrid, -Gl.imag / np.pi, label=r"Lanczos $A_{11}(\omega)$, $\eta=0.08$")
for name, col in (("bonding", "C1"), ("antibonding", "C2")):
    pp, wp, hp, wh = res[name]
    ax[0].vlines(np.concatenate([pp, hp]), 0, 0.5 * np.concatenate([wp, wh]) / (np.pi * eta),
                 color=col, lw=3, alpha=0.6, label=f"exact poles ({name})")
ax[0].set_xlabel(r"$\omega/t$"); ax[0].set_title(f"Hubbard dimer, U={Ud}, half filling")
ax[0].legend(fontsize=8)
wr = np.linspace(-6, 6, 2001) + 1j * 0.03
for name, eps_k, col in (("bonding", -t, "C1"), ("antibonding", t, "C2")):
    S = Ud / 2 + Ud ** 2 / 4 / (wr + 3 * eps_k)
    ax[1].plot(wr.real, S.real, color=col, label=f"Re $\\Sigma$ {name}")
    ax[1].plot(wr.real, -S.imag, color=col, ls="--", label=f"$-$Im $\\Sigma$ {name}")
ax[1].set_ylim(-6, 8); ax[1].set_xlabel(r"$\omega/t$"); ax[1].set_title("exact self-energy")
ax[1].legend(fontsize=8)
Us = np.linspace(0, 10, 101)
for eps_k, col, lab in ((-t, "C1", "bonding"), (t, "C2", "antibonding")):
    ex = np.array([[-eps_k + s * np.sqrt(4 * t ** 2 + u ** 2 / 4) for s in (-1, 1)] for u in Us])
    h1 = np.array([[eps_k / 2 + s * np.sqrt(eps_k ** 2 / 4 + u ** 2 / 4) for s in (-1, 1)] for u in Us])
    ax[2].plot(Us, ex, color=col, label=f"exact ({lab})")
    ax[2].plot(Us, h1, color=col, ls=":", label=f"Hubbard-I ({lab})")
ax[2].set_xlabel("U/t"); ax[2].set_ylabel(r"pole position $\omega/t$")
ax[2].set_title("dimer: exact vs Hubbard-I poles")
h, l = ax[2].get_legend_handles_labels()
ax[2].legend(h[::2], l[::2], fontsize=8)
savefig(fig, 3, "dimer_spectral")

# ---------------------------------------------------------------- section D
print("\nD. 6-site Hubbard ring at half filling")
N = 6
Tr = lattices.chain().cluster((N,), t=t)["T"]
kvals = 2 * np.pi * np.arange(N) / N
Ur = 4.0
spectra = {}
for m, k in enumerate(kvals):
    coef = np.exp(1j * k * np.arange(N)) / np.sqrt(N)
    E0, pp, wp, hp, wh = lehmann_dense(Tr, Ur, 3, 3, coef, mu=Ur / 2)
    spectra[m] = (pp, wp, hp, wh)
    assert abs(wp.sum() + wh.sum() - 1) < 1e-10
    # first moment: int w A_k(w) dw = eps_k + U <n_dn> - mu = eps_k + U/2 - U/2
    M1 = (pp * wp).sum() + (hp * wh).sum()
    eps_k = -2 * t * np.cos(k)
    assert abs(M1 - eps_k) < 1e-10, (M1, eps_k)
    # second moment: (eps_k - mu)^2 + 2 U n (eps_k - mu) + U^2 n = eps_k^2 + U^2/4 here
    M2 = (pp ** 2 * wp).sum() + (hp ** 2 * wh).sum()
    assert abs(M2 - (eps_k ** 2 + Ur ** 2 / 4)) < 1e-9, (M2, eps_k)
    print(f"  k = {m}*2pi/6: M0 = {wp.sum() + wh.sum():.10f}, M1 = {M1:+.6f} (eps_k = {eps_k:+.6f}), "
          f"M2 = {M2:.6f} (eps_k^2 + U^2/4 = {eps_k ** 2 + Ur ** 2 / 4:.6f})")
check("ring: sum rule int A(k,w) dw = 1 for all k", True)
check("ring: first moment int w A(k,w) dw = eps_k (mu = U/2, <n> = 1/2)", True)
check("ring: second moment int w^2 A(k,w) dw = eps_k^2 + U^2/4", True)
# lowest particle peak at k = 2 pi/3 (first empty k at U = 0)
for Uz in (0.0, 1.0, 2.0, 4.0, 8.0):
    coef = np.exp(1j * kvals[2] * np.arange(N)) / np.sqrt(N)
    E0, pp, wp, hp, wh = lehmann_dense(Tr, Uz, 3, 3, coef, mu=Uz / 2)
    sel = wp > 1e-8
    i0 = np.argmin(pp[sel])
    tot = wp.sum()
    print(f"  U={Uz:4.1f}: k=2pi/3 lowest addition peak at w={pp[sel][i0]:+.4f}, weight {wp[sel][i0]:.4f}"
          f" (total particle weight {tot:.4f}, number of poles with weight>1e-8: {sel.sum()})")
gap = []
# second-order self-energy vs exact for small U
zt = np.array([0.4j, 1.0j, 0.5 + 0.3j])
for Uz in (0.25, 0.5, 1.0):
    errs = []
    S2 = sigma2(Tr, 3, Uz, zt)
    for m, k in enumerate(kvals):
        coef = np.exp(1j * k * np.arange(N)) / np.sqrt(N)
        E0, pp, wp, hp, wh = lehmann_dense(Tr, Uz, 3, 3, coef, mu=Uz / 2)
        G = (wp[None] / (zt[:, None] - pp[None])).sum(1) + (wh[None] / (zt[:, None] - hp[None])).sum(1)
        Sig = zt + Uz / 2 - (-2 * t * np.cos(k)) - 1 / G - Uz / 2
        S2k = np.einsum("i,zij,j->z", coef.conj(), S2, coef)
        errs.append(np.abs(Sig - S2k).max() / np.abs(S2k).max())
    print(f"  U={Uz}: max relative difference |Sigma_exact - U/2 - Sigma^(2)| / |Sigma^(2)| = {max(errs):.4f}")
    gap.append(max(errs))
check("ring: Sigma^(2) is the leading term (relative error shrinks ~ U^2)", gap[0] < gap[1] < gap[2] and gap[0] < 0.1)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
wg = np.linspace(-6, 6, 1201)
eta = 0.06
for m in range(N // 2 + 1):
    pp, wp, hp, wh = spectra[m]
    A = (wp[None] * greens.lorentzian(wg[:, None], pp[None], eta)).sum(1) + \
        (wh[None] * greens.lorentzian(wg[:, None], hp[None], eta)).sum(1)
    ax[0].plot(wg, A + 1.2 * m, color=f"C{m}")
    ax[0].text(-5.8, 1.2 * m + 0.25, f"k = {m}·2π/6", fontsize=9)
    ax[0].axvline(-2 * t * np.cos(kvals[m]), ymin=0, ymax=1, color=f"C{m}", ls=":", lw=0.8)
ax[0].set_xlabel(r"$\omega/t$ (relative to $\mu=U/2$)"); ax[0].set_yticks([])
ax[0].set_title(f"6-site ring, U={Ur}: A(k, ω) (dotted: U=0 band energy)")

# ---------------------------------------------------------------- section E
print("\nE. 12-site kagome cluster, N_up = N_dn = 4 (2 electrons per unit cell)")
cl = lattices.kagome().cluster((2, 2), t=t)
Tk = cl["T"]; Nk = cl["N"]
eps_sp, psi_sp = np.linalg.eigh(Tk)
s0 = sector_states(Nk, 4, 4)
sp_ = sector_states(Nk, 5, 4)
sh = sector_states(Nk, 3, 4)
print(f"  sector dims: (4,4) {len(s0)}, (5,4) {len(sp_)}, (3,4) {len(sh)}")
tb = time.time()
K0, Kp, Kh = hopping_matrix(Tk, s0), hopping_matrix(Tk, sp_), hopping_matrix(Tk, sh)
D0, Dp, Dh = double_occ(s0, Nk), double_occ(sp_, Nk), double_occ(sh, Nk)
print(f"  vectorised builder: {time.time() - tb:.1f} s")
# cross-check the vectorised builder against scslib on a small sector
st_small = sector_states(Nk, 2, 1)
Hs_ref, b_ref = fock.hubbard_hamiltonian(Tk, 3.0, 2, 1)
Hs_vec = hopping_matrix(Tk, st_small) + sp.diags(3.0 * double_occ(st_small, Nk))
check("vectorised builder == scslib builder (kagome, sector (2,1))",
      np.array_equal(st_small, b_ref.states) and abs(Hs_ref - Hs_vec).max() < 1e-13)

wk = np.linspace(-7, 9, 1601)
eta_k = 0.1
Akag = {}
for Uk in (0.0, 4.0):
    H0 = (K0 + sp.diags(Uk * D0)).tocsr()
    Hpk = (Kp + sp.diags(Uk * Dp)).tocsr()
    Hhk = (Kh + sp.diags(Uk * Dh)).tocsr()
    vals, vecs = spla.eigsh(H0, k=2, which="SA", tol=1e-10)
    o = np.argsort(vals); E0k = vals[o[0]]; gk = vecs[:, o[0]]
    print(f"  U={Uk}: E0 = {E0k:.6f}, gap to next state in sector = {vals[o[1]] - vals[o[0]]:.4f}")
    if Uk == 0:
        check("U=0: E0 = 2 x (sum of 4 lowest levels)", abs(E0k - 2 * eps_sp[:4].sum()) < 1e-8,
              f"({2 * eps_sp[:4].sum():.6f})")
    site = 0
    php = apply_cvec(gk, s0, sp_, site, True)
    phh = apply_cvec(gk, s0, sh, site, False)
    zz = wk + 1j * eta_k
    G = greens.lanczos_green(Hpk, php, E0k, zz, +1, niter=150) + \
        greens.lanczos_green(Hhk, phh, E0k, zz, -1, niter=150)
    Akag[Uk] = -G.imag / np.pi
    M0 = np.vdot(php, php).real + np.vdot(phh, phh).real
    M1 = (np.vdot(php, Hpk @ php).real - E0k * np.vdot(php, php).real
          + E0k * np.vdot(phh, phh).real - np.vdot(phh, Hhk @ phh).real)
    n_dn = np.mean(((s0 >> (Nk + site)) & 1) * np.abs(gk) ** 2) * len(s0)
    print(f"  U={Uk}: zeroth moment {M0:.10f}, first moment {M1:.6f}, U<n_dn> = {Uk * n_dn:.6f}")
    check(f"U={Uk}: sum rule <{{c, c^dag}}> = 1", abs(M0 - 1) < 1e-10)
    check(f"U={Uk}: first moment = T_ii + U <n_i,dn>", abs(M1 - Uk * n_dn) < 1e-8)
    if Uk == 0:
        # U=0 poles are the single-particle levels with weights |psi_n(site)|^2
        A0 = (np.abs(psi_sp[site]) ** 2 * greens.lorentzian(wk[:, None], eps_sp[None], eta_k)).sum(1)
        check("U=0: Lanczos A_00(w) == sum_n |psi_n(0)|^2 delta(w - eps_n)",
              np.abs(A0 - Akag[0.0]).max() < 1e-6, f"(max diff {np.abs(A0 - Akag[0.0]).max():.1e})")
    # where is the chemical-potential window?
    Ep = spla.eigsh(Hpk, k=1, which="SA", tol=1e-10)[0][0]
    Eh = spla.eigsh(Hhk, k=1, which="SA", tol=1e-10)[0][0]
    print(f"  U={Uk}: mu+ = E0(N+1)-E0(N) = {Ep - E0k:.4f}, mu- = E0(N)-E0(N-1) = {E0k - Eh:.4f}, "
          f"charge gap = {Ep - E0k - (E0k - Eh):.4f}")

ax[1].plot(wk, Akag[0.0], label="U = 0")
ax[1].plot(wk, Akag[4.0], label="U = 4")
ax[1].set_xlabel(r"$\omega/t$ ($\mu=0$)"); ax[1].set_ylabel(r"$A_{00}(\omega)$")
ax[1].set_title(r"kagome 2x2 (12 sites), $N_\uparrow=N_\downarrow=4$, $\eta=0.1$")
ax[1].legend()
savefig(fig, 3, "ring_kagome_spectral")

# ---------------------------------------------------------------- section F
print("\nF. Analytic continuation is ill-posed")
beta_c = 20.0
nw = 64
wn_c = greens.matsubara(beta_c, nw)
w_real = np.linspace(-8, 8, 801)
dw = w_real[1] - w_real[0]
Kmat = 1.0 / (1j * wn_c[:, None] - w_real[None, :]) * dw
Kri = np.vstack([Kmat.real, Kmat.imag])
sv = np.linalg.svd(Kri, compute_uv=False)
print(f"  kernel 2*{nw} x {len(w_real)}: largest sv {sv[0]:.3e}, sv[10] {sv[10]:.3e}, "
      f"sv[20] {sv[20]:.3e}, #sv > 1e-12 * sv[0]: {np.sum(sv > 1e-12 * sv[0])}")


def gauss(x, x0, s):
    return np.exp(-0.5 * ((x - x0) / s) ** 2) / (np.sqrt(2 * np.pi) * s)


A1 = 0.5 * gauss(w_real, -2.0, 0.6) + 0.5 * gauss(w_real, 2.0, 0.6)
# A2: the same two bands carrying strong fine structure (oscillations of
# period 2 pi/8 ~ 0.8 t), symmetrised and normalised to one
A2 = A1 * (1 + 0.9 * np.cos(8 * (w_real - 2.0)))
A2 = 0.5 * (A2 + A2[::-1])
A2 /= A2.sum() * dw
G1 = Kmat @ A1
G2 = Kmat @ A2
dG = np.abs(G1 - G2).max()
dA = np.abs(A1 - A2).max()
print(f"  two spectra with max |A1 - A2| = {dA:.3f} (relative {dA / A1.max():.2f}) give "
      f"max |G1(iw_n) - G2(iw_n)| = {dG:.2e}")
check("very different A(w) give nearly identical G(i w_n) (ill-posedness)", dG < 0.01 * dA)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].loglog(cut, err_raw, "o-", label=r"symmetric sum ($1/i\omega_n$ tail cancels)")
ax[0].loglog(cut, np.maximum(err_sub, 1e-17), "s-", label=r"$\epsilon/(i\omega_n)^2$ tail also subtracted")
ax[0].set_xlabel(r"number of positive $\omega_n$"); ax[0].set_ylabel(r"$|T\sum - f(\epsilon)|$")
ax[0].set_title(r"Matsubara sum convergence ($\beta=10$, $\epsilon=0.4$)"); ax[0].legend(fontsize=8)
ax[1].semilogy(sv / sv[0], "o", ms=3)
ax[1].set_xlabel("index"); ax[1].set_ylabel("singular value / largest")
ax[1].set_title(r"kernel $1/(i\omega_n-\omega)$, $\beta=20$")
ax[2].plot(w_real, A1, label=r"$A_1$"); ax[2].plot(w_real, A2, label=r"$A_2$")
axin = ax[2].inset_axes([0.62, 0.55, 0.35, 0.4])
axin.plot(wn_c, G1.imag, "o", ms=2); axin.plot(wn_c, G2.imag, "-", lw=1)
axin.set_title(r"Im $G(i\omega_n)$", fontsize=8); axin.tick_params(labelsize=7)
ax[2].set_xlabel(r"$\omega$"); ax[2].set_title(f"same G(iω_n) to {dG:.0e}"); ax[2].legend(loc="upper left")
savefig(fig, 3, "matsubara_continuation")

print(f"\nAll checks passed in {time.time() - t_start:.1f} s")
