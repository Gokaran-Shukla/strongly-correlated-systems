"""Lab 08 - The Anderson impurity model and the Kondo effect.

Run from the repository root:

    python3 code/labs/ch08_anderson_kondo.py

What it does
------------
1. Exact diagonalisation of the single-impurity Anderson model in the "star"
   geometry (impurity + n_b bath levels), with a linear and a logarithmic
   (Wilson-like) discretisation of a flat band of half-width D = 1.
   The impurity spectral function A(omega) is computed with the Lanczos
   continued fraction (scslib.greens.lanczos_green).  U = 0 is checked against
   the exact resonant-level Green's function of the same discrete bath.
   Increasing U moves weight into Hubbard satellites at about +-U/2 while a
   central (Kondo) peak survives at omega = 0.
2. Anderson's Hartree-Fock theory of moment formation: phase boundary
   U rho_d(0) = 1 in the (x = -eps_d/U, U/(pi Delta)) plane; U_c = pi Delta
   at particle-hole symmetry.
3. Poor man's scaling: anisotropic one-loop flow of (g_z, g_perp) with the
   invariant g_z^2 - g_perp^2, the Kondo scale from the isotropic one- and
   two-loop flows (checked against the closed forms), and a Doniach plot.
4. The NRG idea: Lanczos mapping of Wilson's logarithmic star onto a chain
   (checked against Wilson's closed-form hoppings) and the rescaled level
   flow of a resonant level from the free-orbital to the strong-coupling
   fixed point.
5. STM: the tip LDOS of a resonant level is an exact Fano lineshape with
   q = t_d/(pi rho V t_c); hybridisation functions of an adatom on top of a
   kagome site and in the hexagon hollow, and the one-loop T_K versus the
   Fermi level (van Hove points, Dirac point, flat band).

Conventions: H_K = J S.s(0), s = (1/2) psi^dag sigma psi, g = rho J (rho =
1/2D per spin), l = ln(D0/D).  Delta = pi rho V^2 is the hybridisation width.
"""
import os

# Small dense LAPACK calls are much faster single-threaded on many machines.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import itertools  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
from scipy import optimize, integrate  # noqa: E402
from scipy.linalg import eigh_tridiagonal  # noqa: E402

from scslib import lattices, fock, greens  # noqa: E402,F401
from scslib.plotting import savefig, bandplot, plt  # noqa: E402,F401

T_START = time.time()


# ------------------------------------------- Fock-space builder (as in Lab 06)
def spinless_states(N, n):
    """Sorted integer bit-strings with n of N modes occupied."""
    return np.array(sorted(sum(1 << m for m in c)
                           for c in itertools.combinations(range(N), n)),
                    dtype=np.int64)


def popcount(x):
    """Vectorised popcount for int64 arrays."""
    x = np.array(x, dtype=np.int64)
    c = np.zeros_like(x)
    while np.any(x):
        c += x & 1
        x >>= 1
    return c


def spinless_hop(T, states):
    """Sparse matrix of sum_{i != j} T_ij c^dag_i c_j for spinless fermions.

    Jordan-Wigner sign: moving a fermion from j to i passes the occupied modes
    strictly between i and j, giving (-1)^(number of them)."""
    N = T.shape[0]
    dim = len(states)
    rows, cols, vals = [], [], []
    for i in range(N):
        for j in range(N):
            if i == j or T[i, j] == 0:
                continue
            m = (((states >> j) & 1) == 1) & (((states >> i) & 1) == 0)
            if not np.any(m):
                continue
            s = states[m]
            lo, hi = min(i, j), max(i, j)
            between = ((1 << hi) - 1) & ~((1 << (lo + 1)) - 1)
            sgn = 1 - 2 * (popcount(s & between) % 2)
            s2 = (s ^ (1 << j)) | (1 << i)
            rows.append(np.searchsorted(states, s2))
            cols.append(np.nonzero(m)[0])
            vals.append(sgn * T[i, j])
    if not rows:
        return sp.csr_matrix((dim, dim))
    return sp.csr_matrix((np.concatenate(vals),
                          (np.concatenate(rows), np.concatenate(cols))),
                         shape=(dim, dim))


def hubbard(T, U, nup, ndn):
    """Hubbard Hamiltonian in the (nup, ndn) sector, same basis ordering as
    scslib.fock.spinful_basis (down configuration = slow index).

    Because all up modes precede all down modes in the Jordan-Wigner order,
    a down-spin hop passes all up electrons twice (sign +1), so the hopping
    part is a plain Kronecker sum of two spinless problems."""
    N = T.shape[0]
    su, sd = spinless_states(N, nup), spinless_states(N, ndn)
    Tu, Td = spinless_hop(T, su), spinless_hop(T, sd)
    Uv = np.full(N, U, float) if np.isscalar(U) else np.asarray(U, float)
    ou = (su[:, None] >> np.arange(N)) & 1
    od = (sd[:, None] >> np.arange(N)) & 1
    diag = (od[:, None, :] * ou[None, :, :] * Uv).sum(-1)
    diag = diag + (od @ np.diag(T).real)[:, None] + (ou @ np.diag(T).real)[None, :]
    H = (sp.kron(sp.identity(len(sd)), Tu) + sp.kron(Td, sp.identity(len(su)))
         + sp.diags(diag.ravel()))
    return H.tocsr()


def e0(H, k=1, tol=1e-11, maxit=600, seed=0):
    """Lowest eigenvalue by plain Lanczos (no reorthogonalisation; loss of
    orthogonality only produces spurious copies of converged levels, which
    does not affect the lowest eigenvalue).  Dense for small matrices."""
    dim = H.shape[0]
    if dim <= 400:
        return np.linalg.eigvalsh(H.toarray())[:k]
    v = np.random.default_rng(seed).standard_normal(dim)
    v /= np.linalg.norm(v)
    vprev = np.zeros(dim)
    a, b = [], []
    beta, old = 0.0, np.inf
    for it in range(maxit):
        w = H @ v - beta * vprev
        alpha = v @ w
        w -= alpha * v
        a.append(alpha)
        beta = np.linalg.norm(w)
        if (it + 1) % 10 == 0 or beta < 1e-12:
            ev = eigh_tridiagonal(np.array(a), np.array(b[:len(a) - 1]),
                                  eigvals_only=True, select="i", select_range=(0, 0))[0]
            if abs(ev - old) < tol or beta < 1e-12:
                return np.array([ev])
            old = ev
        b.append(beta)
        vprev, v = v, w / beta
    raise RuntimeError("Lanczos did not converge")


def check(cond, msg):
    assert cond, msg
    print(f"  check passed: {msg}")


# ------------------------------------------------------------ the star model
def bath_linear(nb, D=1.0):
    """nb equal-width windows of [-D, D]; level at each window centre."""
    edges = np.linspace(-D, D, nb + 1)
    return 0.5 * (edges[1:] + edges[:-1]), np.diff(edges)


def bath_log(m, Lam=2.0, D=1.0):
    """Wilson-like windows +-[Lam^-(n+1), Lam^-n] D, n = 0..m-1, plus a central
    window [-Lam^-m, Lam^-m] D represented by a level at 0 -> 2m+1 levels."""
    eps, w = [0.0], [2 * D * Lam ** (-m)]
    for n in range(m):
        hi, lo = D * Lam ** (-n), D * Lam ** (-(n + 1))
        for sgn in (+1, -1):
            eps.append(sgn * 0.5 * (hi + lo))
            w.append(hi - lo)
    o = np.argsort(eps)
    return np.array(eps)[o], np.array(w)[o]


def star_T(ed, eps, w, Delta):
    """One-body matrix: site 0 = impurity (energy ed), sites 1.. = bath.
    V_n^2 = Delta w_n / pi reproduces Delta(omega) = pi sum V_n^2 delta(omega - eps_n)."""
    nb = len(eps)
    T = np.zeros((nb + 1, nb + 1))
    T[0, 0] = ed
    T[1:, 1:] = np.diag(eps)
    V = np.sqrt(Delta * w / np.pi)
    T[0, 1:] = T[1:, 0] = V
    return T, V


def ground(H):
    w, v = spla.eigsh(H, k=1, which="SA", tol=1e-12,
                      v0=np.random.default_rng(8).standard_normal(H.shape[0]))
    return w[0], v[:, 0]


def impurity_up(vec, N, nup, ndn, create):
    """Apply c^dag_{0 up} (create=True) or c_{0 up} to a vector in the (nup, ndn)
    sector.  The impurity up-spin is mode 0, so the Jordan-Wigner sign is +1."""
    su = spinless_states(N, nup)
    su2 = spinless_states(N, nup + (1 if create else -1))
    nd = len(spinless_states(N, ndn))
    occ = (su & 1) == 1
    keep = ~occ if create else occ
    tgt = np.searchsorted(su2, su[keep] ^ 1)
    out = np.zeros((nd, len(su2)))
    out[:, tgt] = vec.reshape(nd, len(su))[:, keep]
    return out.ravel()


def spectral(T, U, eta, omegas):
    """Impurity A(omega) at T = 0 at half filling (N electrons, N sites)."""
    N = T.shape[0]
    n = N // 2
    Ud = np.zeros(N)
    Ud[0] = U
    H = hubbard(T, Ud, n, n)
    E0, gs = ground(H)
    z = omegas + 1j * eta
    Hp = hubbard(T, Ud, n + 1, n)
    Hm = hubbard(T, Ud, n - 1, n)
    Gp = greens.lanczos_green(Hp, impurity_up(gs, N, n, n, True), E0, z, sign=+1)
    Gm = greens.lanczos_green(Hm, impurity_up(gs, N, n, n, False), E0, z, sign=-1)
    # double occupancy of the impurity <n_up n_dn>
    su = spinless_states(N, n)
    nd_occ = (su & 1).astype(float)
    p = (gs.reshape(len(su), len(su)) ** 2)
    docc = float(nd_occ @ p @ nd_occ)
    return -(Gp + Gm).imag / np.pi, Gp + Gm, docc, E0


# =================================================================== main
print("=" * 70)
print("1. Anderson model, star geometry, exact diagonalisation")
Delta = 0.1
D = 1.0
om = np.linspace(-1.5, 1.5, 1201)
eta = 0.04
baths = {"linear, 9 levels": bath_linear(9), "log (Lambda=2), 9 levels": bath_log(4)}
results = {}
for name, (eps, w) in baths.items():
    print(f"  bath: {name}: levels = {np.round(eps, 4)}")
    check(abs(w.sum() - 2 * D) < 1e-12, "window widths sum to the bandwidth 2D")
    for U in [0.0, 0.5, 1.0, 2.0]:
        T, V = star_T(-U / 2, eps, w, Delta)
        A, G, docc, E0 = spectral(T, U, eta, om)
        if U == 0.0:
            z = om + 1j * eta
            G0 = 1.0 / (z - 0.0 - np.sum(V[None, :] ** 2 / (z[:, None] - eps[None, :]), axis=1))
            check(np.abs(G - G0).max() < 1e-8,
                  "U = 0: Lanczos G equals exact resonant-level G of the discrete bath")
        weight = np.trapezoid(A, om)
        results[(name, U)] = (A, docc)
        print(f"    U = {U:3.1f} (U/pi Delta = {U / (np.pi * Delta):4.1f}): <n_up n_dn> = {docc:.4f}, "
              f"<(n_up-n_dn)^2> = {1 - 2 * docc:.4f}, A(0) = {A[len(om) // 2]:.3f}, "
              f"int A = {weight:.3f}")
        check(abs(np.interp(0.0, om, A) - np.interp(0.0, -om[::-1], A[::-1])) < 1e-6,
              f"particle-hole symmetry A(w) = A(-w) at U = {U}")
    d = [results[(name, U)][1] for U in [0.0, 0.5, 1.0, 2.0]]
    check(abs(d[0] - 0.25) < 1e-8 and all(np.diff(d) < 0),
          "double occupancy = 1/4 at U = 0 and decreases with U (local moment forms)")

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, name in zip(axes, baths):
    for U in [0.0, 0.5, 1.0, 2.0]:
        ax.plot(om, results[(name, U)][0], label=f"U = {U}")
    for U in [1.0, 2.0]:
        ax.axvline(U / 2, color="gray", lw=0.5, ls=":")
        ax.axvline(-U / 2, color="gray", lw=0.5, ls=":")
    ax.set_xlabel(r"$\omega / D$")
    ax.set_title(f"Anderson ED, {name}")
axes[0].set_ylabel(r"$A_d(\omega)$")
axes[0].axhline(1 / (np.pi * Delta), color="k", lw=0.6, ls="--")
axes[0].text(-1.45, 1 / (np.pi * Delta) + 0.1, r"$1/\pi\Delta$", fontsize=9)
axes[1].legend()
savefig(fig, 8, "anderson_ed_spectra")

print("=" * 70)
print("2. Anderson's Hartree-Fock theory of local-moment formation")


def n_hf(e):
    """Occupation of one spin species of a Lorentzian level at e (T = 0, mu = 0)."""
    return 0.5 - np.arctan(e / Delta) / np.pi


def hf_solve(ed, U, m0=0.9):
    """Iterate n_up = n(ed + U n_dn), n_dn = n(ed + U n_up) with damping."""
    nu, nd = 0.5 * (1 + m0), 0.5 * (1 - m0)
    for _ in range(20000):
        nu_new, nd_new = n_hf(ed + U * nd), n_hf(ed + U * nu)
        if abs(nu_new - nu) + abs(nd_new - nd) < 1e-13:
            break
        nu, nd = 0.7 * nu + 0.3 * nu_new, 0.7 * nd + 0.3 * nd_new
    return nu, nd


def boundary(x):
    """Critical U/(pi Delta) at x = -ed/U from the paramagnetic solution:
    U rho_d(0) = 1 with rho_d = (Delta/pi)/((ed + U n)^2 + Delta^2), n = n_up = n_dn."""
    def f(y):
        U = y * np.pi * Delta
        ed = -x * U
        n = optimize.brentq(lambda n: n - n_hf(ed + U * n), 0, 1)
        rho = Delta / np.pi / ((ed + U * n) ** 2 + Delta ** 2)
        return U * rho - 1
    return optimize.brentq(f, 0.5, 200)


yc = boundary(0.5)
print(f"  symmetric point x = 1/2: U_c/(pi Delta) = {yc:.8f}")
check(abs(yc - 1) < 1e-8, "U_c = pi Delta at particle-hole symmetry")
xs = np.linspace(0.02, 0.98, 49)
ys = np.array([boundary(x) for x in xs])
check(np.all(ys >= 1 - 1e-9) and abs(ys[24] - 1) < 1e-8, "boundary has its minimum U_c = pi Delta at x = 1/2")
Us = np.linspace(0.0, 4.0, 81) * np.pi * Delta
ms = []
for U in Us:
    nu, nd = hf_solve(-U / 2, U)
    ms.append(nu - nd)
ms = np.array(ms)
i_on = np.argmax(ms > 1e-4)
print(f"  HF moment m = n_up - n_dn first nonzero at U/(pi Delta) = {Us[i_on] / (np.pi * Delta):.3f}; "
      f"m(U = 2 pi Delta) = {ms[40]:.4f}, m(U = 4 pi Delta) = {ms[-1]:.4f}")
check(ms[19] < 1e-5 and ms[21] > 1e-3, "HF moment appears just above U = pi Delta")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(xs, ys, "k-")
ax[0].fill_between(xs, ys, 12, color="C1", alpha=0.3, label="magnetic (HF)")
ax[0].set_ylim(0, 12)
ax[0].set_xlabel(r"$x = -\varepsilon_d / U$")
ax[0].set_ylabel(r"$U / \pi\Delta$")
ax[0].set_title("Anderson HF phase diagram")
ax[0].legend()
ax[1].plot(Us / (np.pi * Delta), ms, "o-", ms=3)
ax[1].set_xlabel(r"$U / \pi\Delta$ (symmetric, $\varepsilon_d = -U/2$)")
ax[1].set_ylabel(r"HF moment $m = n_\uparrow - n_\downarrow$")
ax[1].set_title("Moment formation at U = pi Delta")
savefig(fig, 8, "anderson_hf")

print("=" * 70)
print("3. Poor man's scaling")


def flow(l, y):
    gz, gp = y
    return [gp * gp, gz * gp]          # dg_z/dl = g_perp^2, dg_perp/dl = g_z g_perp


fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
starts = [(gz, 0.05) for gz in np.linspace(-0.3, 0.3, 7)] + [(-0.1, 0.2), (-0.2, 0.1), (0.0, 0.15)]
for gz0, gp0 in starts:
    stop = lambda l, y: max(abs(y[0]), abs(y[1])) - 0.6
    stop.terminal = True
    sol = integrate.solve_ivp(flow, [0, 60], [gz0, gp0], events=stop, rtol=1e-10, atol=1e-12,
                              max_step=0.05)
    inv = sol.y[0] ** 2 - sol.y[1] ** 2
    assert np.abs(inv - inv[0]).max() < 1e-7
    ax[0].plot(sol.y[0], sol.y[1], "-", lw=1)
    ax[0].plot(gz0, gp0, "ko", ms=3)
print("  check passed: g_z^2 - g_perp^2 is conserved along every one-loop trajectory")
xx = np.linspace(-0.6, 0.6, 3)
ax[0].plot(xx, np.abs(xx), "k:", lw=0.8)
ax[0].set_xlim(-0.6, 0.6)
ax[0].set_ylim(0, 0.6)
ax[0].set_xlabel(r"$g_z = \rho J_z$")
ax[0].set_ylabel(r"$g_\perp = \rho J_\perp$")
ax[0].set_title("Anisotropic Kondo flow (D decreasing)")


def tk_numeric(g0, two_loop=False):
    """D0 exp(-l*) where the isotropic g(l) reaches 1."""
    f = (lambda l, g: [g[0] ** 2 - 0.5 * g[0] ** 3]) if two_loop else (lambda l, g: [g[0] ** 2])
    ev = lambda l, g: g[0] - 1.0
    ev.terminal = True
    sol = integrate.solve_ivp(f, [0, 1e4], [g0], events=ev, rtol=1e-12, atol=1e-14)
    return np.exp(-sol.t_events[0][0])


def tk_closed(g0, two_loop=False):
    if not two_loop:
        return np.exp(-(1 / g0 - 1))
    a = 0.5
    lstar = 1 / g0 - 1 + a * np.log(1 / g0) - a * np.log(1 - a) + a * np.log(1 - a * g0)
    return np.exp(-lstar)


g0s = np.array([0.05, 0.08, 0.1, 0.15, 0.2, 0.3])
for g0 in g0s:
    t1, t2 = tk_numeric(g0), tk_numeric(g0, True)
    print(f"  g0 = {g0:4.2f}: T_K/D0 one-loop = {t1:.4e} (closed {tk_closed(g0):.4e}),  "
          f"two-loop = {t2:.4e} (closed {tk_closed(g0, True):.4e})")
    check(abs(t1 / tk_closed(g0) - 1) < 1e-6 and abs(t2 / tk_closed(g0, True) - 1) < 1e-6,
          f"numerical flow reproduces closed-form T_K at g0 = {g0}")
r2 = np.array([tk_numeric(g, True) * np.exp(1 / g) for g in g0s])
sl = np.polyfit(np.log(g0s[:3]), np.log(r2[:3]), 1)[0]
print(f"  two-loop prefactor T_K e^(1/g0)/D0 ~ g0^{sl:.3f} at small g0")
check(abs(sl - 0.5) < 0.05, "two-loop T_K ~ D sqrt(g0) exp(-1/g0)")
# Anderson -> Kondo at the symmetric point: rho J = 8 Delta/(pi U); the Kondo
# coupling is generated at the scale of the charge excitations, D0 ~ U/2.
ratios = []
for UoD in [8.0, 12.0, 16.0, 24.0, 32.0]:
    U = UoD * Delta
    g0 = 8 * Delta / (np.pi * U)
    tk2 = 0.5 * U * tk_numeric(g0, True)
    th = np.sqrt(U * Delta / 2) * np.exp(-np.pi * U / (8 * Delta) + np.pi * Delta / (2 * U))
    ratios.append(tk2 / th)
    print(f"  Anderson U/Delta = {UoD:4.0f}: g0 = 8Delta/(pi U) = {g0:.3f}, T_K(two-loop, D0 = U/2) = "
          f"{tk2:.3e},  Haldane sqrt(U Delta/2) e^(-pi U/8Delta + pi Delta/2U) = {th:.3e},  ratio = {tk2 / th:.3f}")
print(f"  large-U limit of the ratio: e sqrt(2/pi) = {np.e * np.sqrt(2 / np.pi):.3f}")
check(abs(ratios[-1] / ratios[-2] - 1) < 0.05,
      "two-loop scaling and Haldane's formula share exponent and sqrt(U Delta) prefactor")

gg = np.linspace(0.04, 0.4, 200)
ax[1].semilogy(1 / gg, [tk_numeric(g) for g in gg], label="one loop")
ax[1].semilogy(1 / gg, [tk_numeric(g, True) for g in gg], "--", label="two loop")
ax[1].set_xlabel(r"$1/g_0 = 1/\rho J$")
ax[1].set_ylabel(r"$T_K / D_0$")
ax[1].set_title("Kondo scale")
ax[1].legend()
# Doniach: T_K = D exp(-1/g) versus T_RKKY ~ D g^2
ax[2].semilogy(gg, [tk_numeric(g) for g in gg], label=r"$T_K \sim D e^{-1/\rho J}$")
ax[2].semilogy(gg, gg ** 2, label=r"$T_{\rm RKKY} \sim \rho J^2$")
gc = optimize.brentq(lambda g: tk_numeric(g) - g ** 2, 0.05, 0.4)
ax[2].axvline(gc, color="k", ls=":")
ax[2].text(gc + 0.005, 1e-5, "QCP region", fontsize=9)
ax[2].set_xlabel(r"$g = \rho J$")
ax[2].set_title("Doniach diagram (schematic)")
ax[2].legend()
print(f"  Doniach crossing (schematic, T_K one-loop = g^2): g_c = {gc:.3f}")
savefig(fig, 8, "kondo_scaling")

print("=" * 70)
print("4. Wilson chain (the NRG idea)")


def wilson_chain(Lam, m, nchain):
    """Lanczos tridiagonalisation of Wilson's logarithmic star for a flat band.

    Star levels +-xi_n with xi_n = (1 + 1/Lam)/2 Lam^-n (centre of each window
    [Lam^-(n+1), Lam^-n]) and weights proportional to the window widths.
    Starting vector = normalised hybridising combination f_0.  Returns the
    chain hoppings t_0 .. t_{nchain-1} and on-site energies (zero by symmetry).
    Full re-orthogonalisation keeps double precision down to Lam^-m."""
    n = np.arange(m)
    xi = 0.5 * (1 + 1 / Lam) * Lam ** (-n.astype(float))
    eps = np.concatenate([xi, -xi])
    w = np.concatenate([Lam ** (-n.astype(float)) * (1 - 1 / Lam)] * 2)
    q = np.sqrt(w / w.sum())
    Q = [q]
    qprev, beta = np.zeros_like(q), 0.0
    a, b = [], []
    for _ in range(nchain):
        r = eps * q - beta * qprev
        alpha = q @ r
        r -= alpha * q
        for _rep in range(2):                      # full re-orthogonalisation
            for qq in Q:
                r -= (qq @ r) * qq
        beta = np.linalg.norm(r)
        a.append(alpha)
        b.append(beta)
        qprev, q = q, r / beta
        Q.append(q)
    return np.array(b), np.array(a)


def wilson_formula(Lam, k):
    """Wilson's closed form for the flat-band chain hoppings (D = 1)."""
    k = np.asarray(k, float)
    return ((1 + 1 / Lam) * (1 - Lam ** (-k - 1))
            / (2 * np.sqrt(1 - Lam ** (-2 * k - 1)) * np.sqrt(1 - Lam ** (-2 * k - 3)))
            * Lam ** (-k / 2))


Lam = 2.0
tn, en = wilson_chain(Lam, 44, 34)
tw = wilson_formula(Lam, np.arange(len(tn)))
print(f"  Lambda = {Lam}: t_0..t_5 = {np.round(tn[:6], 5)}")
print(f"  t_n Lambda^(n/2) for n = 10, 20, 30: "
      f"{tn[10] * Lam ** 5:.6f}, {tn[20] * Lam ** 10:.6f}, {tn[30] * Lam ** 15:.6f}; "
      f"(1 + 1/Lambda)/2 = {(1 + 1 / Lam) / 2:.6f}")
check(np.abs(tn[:30] / tw[:30] - 1).max() < 1e-6, "Lanczos chain hoppings equal Wilson's closed form")
check(np.abs(en[:30]).max() < 1e-12, "on-site chain energies vanish for a particle-hole symmetric band")

# Resonant level (U = 0) on the Wilson chain: the simplest "NRG flow".
# H_N = V (d^dag f_0 + h.c.) + sum_{n<N} t_n (f_n^dag f_{n+1} + h.c.); V^2 = 2 D Delta / pi.
Dl = 1e-2                         # resonance width; the crossover sits near N* ~ 12
Vc = np.sqrt(2 * Dl / np.pi)


def chain_levels(N, with_imp=True):
    """Single-particle levels of impurity + chain sites f_0..f_N (or chain alone)."""
    h = np.diag(tn[:N], 1) + np.diag(tn[:N], -1)
    if with_imp:
        h = np.pad(h, ((1, 0), (1, 0)))
        h[0, 1] = h[1, 0] = Vc
    return np.linalg.eigvalsh(h)


Ns = np.arange(1, 32)
flow = []
for N in Ns:
    e = chain_levels(N) * Lam ** ((N - 1) / 2)       # rescale by the last hopping scale
    flow.append(np.sort(e[e > 1e-12])[:4])
flow = np.array([np.pad(f, (0, 4 - len(f)), constant_values=np.nan) for f in flow])
Nstar = 2 * np.log((1 + 1 / Lam) / 2 / Dl) / np.log(Lam)
print(f"  resonant level Delta = {Dl}: crossover chain length N* ~ 2 ln(1/Delta)/ln(Lambda) = {Nstar:.1f}")
# fixed-point checks: small N -> free chain plus a decoupled zero mode;
#                     large N -> chain with f_0 removed (f_0 bound to d), rescaled the same way
def sc_deviation(Nl):
    """Max deviation of the lowest rescaled levels from the strong-coupling chain."""
    e_imp = np.sort(chain_levels(Nl))
    h_sc = np.diag(tn[1:Nl], 1) + np.diag(tn[1:Nl], -1)
    e_sc = np.sort(np.linalg.eigvalsh(h_sc))
    pi_ = e_imp[e_imp > 1e-12][:3] * Lam ** ((Nl - 1) / 2)
    ps_ = e_sc[e_sc > 1e-12][:3] * Lam ** ((Nl - 1) / 2)
    return pi_, ps_, np.abs(pi_ - ps_).max()


for Nl in (24, 28, 32):
    pos_imp, pos_sc, dev = sc_deviation(Nl)
    print(f"  N = {Nl}: lowest rescaled levels {np.round(pos_imp, 4)}  vs strong-coupling chain "
          f"{np.round(pos_sc, 4)}  (max deviation {dev:.4f})")
devs = [sc_deviation(Nl)[2] for Nl in (24, 28, 32)]
check(devs[2] < 1e-2 and devs[2] < devs[1] < devs[0],
      "spectrum flows into the strong-coupling fixed point (f_0 locked to d); deviation shrinks with N")
Ns_ = 3
e_fr = np.sort(chain_levels(Ns_, with_imp=False))
pos_fr = e_fr[e_fr > 1e-12][:2] * Lam ** ((Ns_ - 1) / 2)
pos_i = np.sort(chain_levels(Ns_))
pos_i = pos_i[pos_i > 1e-12][:2] * Lam ** ((Ns_ - 1) / 2)
print(f"  N = {Ns_}: rescaled levels {np.round(pos_i, 4)} vs free chain {np.round(pos_fr, 4)}")
check(np.abs(pos_i - pos_fr).max() < 2e-2, "small-N spectrum = free-orbital fixed point (impurity decoupled)")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
k = np.arange(len(tn))
ax[0].semilogy(k, tn, "o", ms=4, label="Lanczos")
ax[0].semilogy(k, tw, "-", lw=1, label="Wilson closed form")
ax[0].set_xlabel("chain site n")
ax[0].set_ylabel(r"$t_n / D$")
ax[0].set_title(r"Wilson chain, $\Lambda = 2$: $t_n \propto \Lambda^{-n/2}$")
ax[0].legend()
for j in range(3):
    ax[1].plot(Ns[Ns % 2 == 0], flow[Ns % 2 == 0, j], "o-", ms=3, color=f"C{j}")
    ax[1].plot(Ns[Ns % 2 == 1], flow[Ns % 2 == 1, j], "s--", ms=3, color=f"C{j}", alpha=0.6)
ax[1].axvline(Nstar, color="k", ls=":")
ax[1].set_xlabel("chain length N")
ax[1].set_ylabel(r"$\Lambda^{(N-1)/2}\,\epsilon$ (lowest levels)")
ax[1].set_title(r"Resonant-level flow: free orbital $\to$ strong coupling")
savefig(fig, 8, "wilson_chain")

print("=" * 70)
print("5. STM Fano lineshape and adatoms on a kagome surface")


def ldos_tip(om, ed, Dl, V, tc, td, rho=0.5):
    """LDOS of the tip-coupled combination psi = tc c_0 + td d for a resonant
    level in a wide flat band (g_0 = -i pi rho, real part neglected)."""
    z = om + 0j
    g0 = -1j * np.pi * rho
    Gdd = 1 / (z - ed + 1j * Dl)
    Gcd = g0 * V * Gdd
    Gcc = g0 + g0 * V * Gdd * V * g0
    return -(tc ** 2 * Gcc + 2 * tc * td * Gcd + td ** 2 * Gdd).imag / np.pi


def fano(om, A0, q, e0, G):
    e = (om - e0) / G
    return A0 * (q + e) ** 2 / (1 + e ** 2)


rho0 = 0.5
Vh = np.sqrt(0.05 / (np.pi * rho0))          # Delta = pi rho V^2 = 0.05
Dh = np.pi * rho0 * Vh ** 2
omf = np.linspace(-0.5, 0.5, 801)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for td in [0.0, 0.05, 0.1, 0.2, 0.5]:
    tc = 1.0
    L = ldos_tip(omf, 0.0, Dh, Vh, tc, td, rho0)
    q_th = td / (np.pi * rho0 * Vh * tc)
    p, _ = optimize.curve_fit(fano, omf, L, p0=[rho0, q_th + 0.1, 0.01, Dh * 1.2])
    print(f"  t_d/t_c = {td:4.2f}: q (theory t_d/(pi rho V t_c)) = {q_th:.4f}, q (fit) = {p[1]:.4f}, "
          f"Gamma (fit) = {p[3]:.4f} (Delta = {Dh:.4f})")
    check(abs(p[1] - q_th) < 1e-6 and abs(abs(p[3]) - Dh) < 1e-6,
          f"tip LDOS is an exact Fano lineshape with q = t_d/(pi rho V t_c) at t_d = {td}")
    ax[0].plot(omf / Dh, L / (rho0 * tc ** 2), label=f"q = {q_th:.2f}")
ax[0].set_xlabel(r"$(\omega - \varepsilon_d)/\Delta$")
ax[0].set_ylabel(r"$dI/dV$ (normalised)")
ax[0].set_title("Fano lineshapes")
ax[0].legend(fontsize=8)

# Kagome substrate: hybridisation seen by an adatom on top of an A site and in
# the hexagon hollow (symmetric combination of the 6 surrounding sites).
lat = lattices.kagome()
shell1 = lat.shells(1)[0]


def hk_all(ks, t=1.0):
    """Vectorised Bloch Hamiltonian (same convention as Lattice.hk)."""
    H = np.zeros((len(ks), lat.nb, lat.nb), complex)
    for a_, b_, R_, d_ in shell1:
        H[:, a_, b_] += -t * np.exp(1j * ks @ d_)
    return H


ks = lat.kgrid(150, shift=True)
Ek, Uk = np.linalg.eigh(hk_all(ks))
hcen = 0.5 * (lat.A[0] + lat.A[1])            # hexagon centre
nbrs = []
for i_ in range(-2, 3):
    for j_ in range(-2, 3):
        for b_ in range(lat.nb):
            pos = i_ * lat.A[0] + j_ * lat.A[1] + lat.basis[b_]
            if abs(np.linalg.norm(pos - hcen) - 0.5) < 1e-9:
                nbrs.append((b_, pos))
check(len(nbrs) == 6, "hexagon hollow has 6 nearest kagome sites")
u_top = np.zeros((len(ks), 3), complex)
u_top[:, 0] = 1.0
u_hol = np.zeros((len(ks), 3), complex)
for b_, pos in nbrs:
    u_hol[:, b_] += np.exp(1j * ks @ pos) / np.sqrt(6)
w_top = np.abs(np.einsum("kb,kbn->kn", u_top, Uk)) ** 2
w_hol = np.abs(np.einsum("kb,kbn->kn", u_hol, Uk)) ** 2
fb_top, fb_hol = w_top[:, 2].mean(), w_hol[:, 2].mean()
print(f"  flat-band (E = +2t) spectral weight: top site = {fb_top:.6f}, hollow site = {fb_hol:.4f}")
check(abs(w_top.sum(1).mean() - 1) < 1e-10 and abs(w_hol.sum(1).mean() - 1) < 1e-10,
      "adatom-orbital LDOS integrates to 1 for both sites")
check(abs(fb_top - 1 / 3) < 1e-3, "top site sees 1/3 flat-band weight (equal sublattice weights)")
# real-space cross-check of the hollow-site flat-band weight on a 12 x 12 cluster
cl = lat.cluster((12, 12), t=1.0, pbc=True)
ev, evec = np.linalg.eigh(cl["T"])
phi = np.zeros(cl["N"])
pos_all = cl["pos"]
L1, L2 = 12 * lat.A[0], 12 * lat.A[1]
hc = hcen + 5 * lat.A[0] + 5 * lat.A[1]
for idx in range(cl["N"]):
    for m1 in (-1, 0, 1):
        for m2 in (-1, 0, 1):
            if abs(np.linalg.norm(pos_all[idx] + m1 * L1 + m2 * L2 - hc) - 0.5) < 1e-9:
                phi[idx] = 1 / np.sqrt(6)
check(abs(phi @ phi - 1) < 1e-12, "real-space hollow orbital normalised")
flat = np.abs(ev - 2.0) < 1e-8
fb_hol_rs = float(((evec[:, flat].T @ phi) ** 2).sum())
print(f"  hollow-site flat-band weight from a 12x12 real-space cluster = {fb_hol_rs:.4f}")
check(abs(fb_hol_rs - fb_hol) < 1e-2, "k-space and real-space hollow-site flat-band weights agree")

eta_k = 0.03
omk = np.linspace(-4.3, 2.5, 1400)


def ldos(wts):
    """Lorentzian-broadened LDOS rho(omega) per spin."""
    out = np.zeros_like(omk)
    for n_ in range(3):
        hist, edges = np.histogram(Ek[:, n_], bins=2000, range=(-4.5, 2.5), weights=wts[:, n_])
        cen = 0.5 * (edges[1:] + edges[:-1])
        out += (hist[None, :] * eta_k / np.pi / ((omk[:, None] - cen[None, :]) ** 2 + eta_k ** 2)).sum(1)
    return out / len(ks)


r_top, r_hol = ldos(w_top), ldos(w_hol)
ax[1].plot(omk, r_top, label="top (A site)")
ax[1].plot(omk, r_hol, label="hexagon hollow")
for e_, lab_ in [(-2, "vHs"), (0, "vHs"), (2, "flat")]:
    ax[1].axvline(e_, color="gray", lw=0.6, ls=":")
ax[1].set_xlabel(r"$\omega / t$")
ax[1].set_ylabel(r"$\rho_{\rm orb}(\omega)$ per spin")
ax[1].set_title(r"Kagome: $\Delta(\omega) = \pi V^2 \rho_{\rm orb}(\omega)$")
ax[1].legend()
# Kondo scale from Schrieffer-Wolff at the symmetric point: rho J = 8 V^2 rho_orb(mu)/U
Vk, Uk_ = 0.6, 4.0
mus = np.linspace(-3.8, 1.8, 400)
rt, rh = np.interp(mus, omk, r_top), np.interp(mus, omk, r_hol)
gt, gh = 8 * Vk ** 2 * rt / Uk_, 8 * Vk ** 2 * rh / Uk_
TKt, TKh = 3.0 * np.exp(-1 / gt), 3.0 * np.exp(-1 / gh)
ax[2].semilogy(mus, TKt, label="top")
ax[2].semilogy(mus, TKh, label="hollow")
ax[2].set_ylim(1e-8, 3)
ax[2].set_xlabel(r"Fermi level $\mu / t$")
ax[2].set_ylabel(r"$T_K / t$ (one loop, $D_0 = 3t$)")
ax[2].set_title(r"$T_K$ tracks $\rho_{\rm orb}(\mu)$: vHs and flat band")
ax[2].legend()
for mu_ in [-2.0, -1.0, 0.0]:
    print(f"  mu = {mu_:+.1f} t: rho_top = {np.interp(mu_, omk, r_top):.3f}, rho_hollow = "
          f"{np.interp(mu_, omk, r_hol):.3f}, T_K/t (top) = {3 * np.exp(-1 / (8 * Vk**2 * np.interp(mu_, omk, r_top) / Uk_)):.2e}, "
          f"T_K/t (hollow) = {3 * np.exp(-1 / (8 * Vk**2 * np.interp(mu_, omk, r_hol) / Uk_)):.2e}")
check(np.interp(0.0, omk, r_top) > np.interp(-1.0, omk, r_top),
      "top-site LDOS at the upper vHs exceeds that at the Dirac point (rho -> 0 at E = -t)")
savefig(fig, 8, "fano_kagome")

print(f"total runtime: {time.time() - T_START:.1f} s")
