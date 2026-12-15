"""Lab 09 -- Hartree-Fock mean-field theory and where it fails.

Run from the repository root:

    python3 code/labs/ch09_mean_field.py

What it does
------------
1. Neel antiferromagnet of the half-filled square-lattice Hubbard model:
   self-consistent gap Delta(U) at T = 0 and T_N(U) from the exact DOS;
   weak-coupling form Delta ~ 32 t exp(-2 pi sqrt(t/U)) and the strong-coupling
   limits Delta -> U/2, T_N -> U/4.  Simple-cubic T_N^HF compared with the
   Heisenberg scale J = 4t^2/U (mean-field 1.5 J, QMC 0.946 J).
2. Ground-state U-n phase diagram of the square-lattice Hubbard model in
   Hartree-Fock (paramagnet, saturated or partial ferromagnet, commensurate
   Neel state) with the Stoner line U N_sigma(E_F) = 1.
3. Kagome flat-band ferromagnetism: HF Stoner instability for a flat band at
   the bottom (t < 0), and exact diagonalisation of the 12-site kagome cluster
   at N_e = N_cells + 1 confirming a fully polarised ground state for U > 0
   (Mielke-Tasaki).
4. Unrestricted (collinear) and generalised (non-collinear) Hartree-Fock on
   real-space clusters (8-site ring, 9-site triangular cluster) compared with
   exact diagonalisation energies from scslib; the 120-degree state.

Conventions: H = sum_ij T_ij c^dag c + U sum n_up n_dn, T_ij = -t, t = 1.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import ellipkm1  # noqa: E402

from scslib import lattices, fock, greens  # noqa: E402
from scslib.plotting import savefig, bandplot, plt  # noqa: E402

T0 = time.time()
rng = np.random.default_rng(9)

# =====================================================================
# 1. Neel state of the square lattice from the exact density of states
# =====================================================================
print("=" * 70)
print("1. Square-lattice Neel state: gap equation and T_N")
print("=" * 70)

# DOS per spin per site, rho(e) = K(m = 1 - e^2/16) / (2 pi^2 t); log singular at e = 0.
x = np.concatenate([np.geomspace(1e-14, 1e-3, 3000), np.linspace(1e-3, 1 - 1e-12, 6000)[1:]])
eps = 4 * x                                     # 0 < eps < 4t
rho = ellipkm1(eps ** 2 / 16) / (2 * np.pi ** 2)      # ellipkm1(p) = K(m = 1 - p)
norm = 2 * np.trapezoid(rho, eps)
print(f"DOS normalisation 2 int_0^4 rho = {norm:.6f}")
assert abs(norm - 1) < 1e-4


def gap_rhs(D, T=0.0):
    """(1/N) sum_k tanh(E/2T)/(2E) = int_0^4 rho(e) tanh(E/2T)/E de, E = sqrt(e^2 + D^2)."""
    E = np.sqrt(eps ** 2 + D ** 2)
    th = np.ones_like(E) if T == 0 else np.tanh(E / (2 * T))
    return np.trapezoid(rho * th / E, eps)


def delta_T0(U):
    return brentq(lambda D: gap_rhs(D) - 1 / U, 1e-12, 50 * U + 10, xtol=1e-14)


def T_neel(U):
    return brentq(lambda T: gap_rhs(0.0, T) - 1 / U, 1e-6, U, xtol=1e-12)


Us = np.array([0.8, 1.0, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20])
Ds = np.array([delta_T0(U) for U in Us])
TNs = np.array([T_neel(U) for U in Us])
print("   U      Delta      m=Delta/U   32 e^{-2pi sqrt(1/U)}   T_N     Delta/T_N")
for U, D, TN in zip(Us, Ds, TNs):
    print(f"{U:5.1f}  {D:9.5f}  {D / U:9.5f}  {32 * np.exp(-2 * np.pi / np.sqrt(U)):12.5f}"
          f"         {TN:8.5f}  {D / TN:7.3f}")
assert abs(Ds[-1] / Us[-1] - 0.5) < 0.01                   # m -> 1/2
assert abs(TNs[-1] / (Us[-1] / 4) - 1) < 0.02              # T_N -> U/4
ratio = Ds[:3] * np.exp(2 * np.pi / np.sqrt(Us[:3]))
print(f"Delta * exp(2 pi sqrt(t/U)) at U = 0.8, 1, 1.5: {np.round(ratio, 3)}  (analytic: 32 t)")
assert np.all(np.abs(ratio - 32) < 0.1)
print("check passed: weak-coupling Delta = 32 t exp(-2 pi sqrt(t/U)), strong-coupling Delta -> U/2, T_N -> U/4")

# Simple-cubic lattice: T_N^HF versus the Heisenberg scale
nc = 48
kc = 2 * np.pi * np.arange(nc) / nc
e3 = (-2 * (np.cos(kc)[:, None, None] + np.cos(kc)[None, :, None] + np.cos(kc)[None, None, :])).ravel()
e3 = np.abs(e3[np.abs(e3) > 1e-12])
w3 = np.ones_like(e3) / (nc ** 3)


def TN_cubic(U):
    f = lambda T: np.sum(w3 * np.tanh(e3 / (2 * T)) / (2 * e3)) - 1 / U
    return brentq(f, 1e-4, U)


Uc_list = np.array([4, 6, 8, 10, 12, 16, 20, 24])
TN3 = np.array([TN_cubic(U) for U in Uc_list])
print("simple cubic:   U   T_N^HF   U/4   1.5J(MF Heis)  0.946J(QMC Heis), J = 4t^2/U")
for U, TN in zip(Uc_list, TN3):
    J = 4 / U
    print(f"           {U:5.1f} {TN:7.3f} {U / 4:6.2f}   {1.5 * J:8.3f}     {0.946 * J:8.3f}")
assert np.all(np.diff(TN3) > 0)          # HF T_N keeps rising with U: the failure mode

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
Uf = np.linspace(0.8, 20, 80)
Df = np.array([delta_T0(U) for U in Uf])
TNf = np.array([T_neel(U) for U in Uf])
ax[0].plot(Uf, Df, "C0", label=r"$\Delta(T=0)$")
ax[0].plot(Uf, Uf / 2, "k:", label=r"$U/2$")
ax[0].plot(Uf[Uf < 4], 32 * np.exp(-2 * np.pi / np.sqrt(Uf[Uf < 4])), "C3--",
           label=r"$32t\,e^{-2\pi\sqrt{t/U}}$")
ax[0].plot(Uf, TNf, "C2", label=r"$T_N^{\rm HF}$")
ax[0].set_xlabel("U / t")
ax[0].set_ylim(0, 6)
ax[0].legend(fontsize=8)
ax[0].set_title("square lattice, n = 1")
ax[1].plot(Uf, Df / Uf, "C0", label="m = Delta/U")
ax[1].plot(Uf, Df / TNf, "C1", label=r"$\Delta/T_N$")
ax[1].axhline(0.5, color="k", ls=":")
ax[1].axhline(1.764, color="C1", ls=":", label="BCS 1.764")
ax[1].set_xlabel("U / t")
ax[1].legend(fontsize=8)
ax[1].set_ylim(0, 2.5)
ax[1].set_title("staggered moment and gap ratio")
Ucf = np.linspace(3, 24, 30)
ax[2].plot(Ucf, [TN_cubic(U) for U in Ucf], "C2", label=r"$T_N^{\rm HF}$ (cubic)")
ax[2].plot(Ucf, 1.5 * 4 / Ucf, "C0--", label=r"$1.5J$ (Heisenberg MF)")
ax[2].plot(Ucf, 0.946 * 4 / Ucf, "C3", label=r"$0.946J$ (Heisenberg QMC)")
ax[2].set_xlabel("U / t")
ax[2].set_ylabel(r"$T_N / t$")
ax[2].set_ylim(0, 2.5)
ax[2].legend(fontsize=8)
ax[2].set_title(r"3D: HF $T_N$ vs the true scale $J=4t^2/U$")
savefig(fig, 9, "neel_square_cubic")

# =====================================================================
# 2. U - n phase diagram (square lattice, T = 0)
# =====================================================================
print()
print("=" * 70)
print("2. Hartree-Fock U-n phase diagram of the square lattice (T = 0)")
print("=" * 70)
# Everything below uses the exact square-lattice DOS (no k-grid degeneracies,
# which would fake a Stoner instability inside degenerate shells).
eg = np.concatenate([-eps[::-1], eps])                  # full band -4..4
rg = np.concatenate([rho[::-1], rho])
Ncum = np.concatenate([[0], np.cumsum(0.5 * (rg[1:] + rg[:-1]) * np.diff(eg))])
Ecum = np.concatenate([[0], np.cumsum(0.5 * (rg[1:] * eg[1:] + rg[:-1] * eg[:-1]) * np.diff(eg))])
Ncum /= Ncum[-1]


def ekin(xf):
    """Kinetic energy per site of x (0..1) electrons of one spin (lowest states filled)."""
    return np.interp(xf, Ncum, Ecum)


def fermi_energy(xf):
    return np.interp(xf, Ncum, eg)


# Neel state at filling x = n/2 <= 1/2 per spin: fill the lower band -sqrt(e^2 + D^2)
# from |e| = 4 down to |e| = e0, with int_{e0}^4 rho = x.
Ntail = np.concatenate([[0], np.cumsum((0.5 * (rho[1:] + rho[:-1]) * np.diff(eps))[::-1])])[::-1]
Ntail = Ntail / (2 * Ntail[0])                          # int_{e}^{4} rho, normalised: Ntail(0) = 1/2
Dgrid = np.concatenate([[0.0], np.geomspace(1e-3, 10, 160)])


def e_afm_lower(xf, D):
    """Energy per site (one spin) of x electrons in the lower Neel band, gap parameter D."""
    E = np.sqrt(eps ** 2 + D ** 2)
    tail = np.concatenate([[0], np.cumsum((0.5 * (rho[1:] * E[1:] + rho[:-1] * E[:-1]) * np.diff(eps))[::-1])])[::-1]
    return -np.interp(xf, Ntail[::-1], tail[::-1])


ns = np.round(np.arange(0.05, 1.0001, 0.05), 3)
Ugrid = np.arange(0.0, 16.01, 0.25)
ms = np.linspace(0, 1, 401)                    # magnetisation as a fraction of its maximum
phase = np.zeros((len(ns), len(Ugrid)), int)  # 0 P, 1 F (any), 2 AF
mF = np.zeros_like(phase, float)
for i, n in enumerate(ns):
    half = n / 2
    eP = 2 * ekin(half)
    mmax = min(n, 2 - n) / 2
    mm = ms * mmax
    kinF = ekin(half + mm) + ekin(half - mm)
    sa = np.array([e_afm_lower(half, D) for D in Dgrid])     # per spin, per site
    for j, U in enumerate(Ugrid):
        E_P = eP + U * n ** 2 / 4
        eF = kinF + U * (n ** 2 / 4 - mm ** 2)
        E_F = eF.min()
        E_A = (2 * sa + (Dgrid ** 2 / U if U > 0 else np.where(Dgrid > 0, np.inf, 0))).min() + U * n ** 2 / 4
        Es = np.array([E_P, E_F, E_A])
        best = int(np.argmin(Es + np.array([0, 1e-9, 1e-9])))   # ties -> paramagnet
        phase[i, j] = best
        mF[i, j] = mm[eF.argmin()] / mmax if best == 1 else 0

# Stoner line from the exact DOS at E_F
EF = fermi_energy(ns / 2)
UStoner = 2 * np.pi ** 2 / ellipkm1(EF ** 2 / 16)       # 1 / rho(E_F)
print(" n     E_F     N_sig(E_F)  U_Stoner   phase at U = 2, 6, 12 (P/F/AF)")
lab = "PFA"
for i, n in enumerate(ns):
    js = [np.argmin(np.abs(Ugrid - u)) for u in (2, 6, 12)]
    print(f"{n:4.2f}  {EF[i]:7.3f}  {1 / UStoner[i]:8.4f}  {UStoner[i]:8.3f}     "
          + " ".join(lab[phase[i, j]] for j in js))
i1 = np.argmin(np.abs(ns - 1.0))
assert np.all(phase[i1, Ugrid >= 2] == 2), "Neel state must win at half filling"
assert phase[np.argmin(np.abs(ns - 0.3)), np.argmin(np.abs(Ugrid - 1))] == 0
assert np.any(phase == 1), "HF must give a ferromagnetic region at large U"
print("check passed: AF at n = 1, P at weak coupling and low density, F at large U")

# Stoner check: curvature of E_F(m) at m -> 0 changes sign at U = 1/N(E_F)
n_test = 0.5
dm = 0.004
curv0 = (ekin(n_test / 2 + dm) + ekin(n_test / 2 - dm) - 2 * ekin(n_test / 2)) / dm ** 2
U_curv = curv0                      # E(m) - E(0) = (curv0 - U) m^2 for small m
U_dos = UStoner[np.argmin(np.abs(ns - n_test))]
print(f"n = {n_test}: Stoner U_c from E(m) curvature = {U_curv:.3f}, from 1/N(E_F) = {U_dos:.3f}")
assert abs(U_curv - U_dos) / U_dos < 0.05
print("check passed: Stoner criterion U N_sigma(E_F) = 1")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
cmap = plt.matplotlib.colors.ListedColormap(["#eeeeee", "#f4a261", "#2a9d8f"])
ax[0].pcolormesh(Ugrid, ns, phase, cmap=cmap, vmin=-0.5, vmax=2.5, shading="nearest")
ax[0].plot(UStoner, ns, "k--", lw=1.2, label=r"Stoner $U N_\sigma(E_F)=1$")
ax[0].set_xlim(0, 16)
ax[0].set_xlabel("U / t")
ax[0].set_ylabel("n (electrons per site)")
ax[0].text(1.0, 0.3, "P", fontsize=14)
ax[0].text(12, 0.55, "F", fontsize=14)
ax[0].text(8, 0.95, "AF", fontsize=14, color="w")
ax[0].legend(loc="lower right", fontsize=8)
ax[0].set_title("HF phase diagram, square lattice (commensurate only)")
im = ax[1].pcolormesh(Ugrid, ns, mF, cmap="viridis", shading="nearest")
fig.colorbar(im, ax=ax[1], label=r"$m/m_{\max}$ in F region")
ax[1].set_xlabel("U / t")
ax[1].set_title("ferromagnetic polarisation (1 = saturated)")
savefig(fig, 9, "phase_diagram_Un")

# =====================================================================
# 3. Flat-band ferromagnetism on kagome
# =====================================================================
print()
print("=" * 70)
print("3. Kagome flat-band ferromagnetism (Mielke-Tasaki)")
print("=" * 70)
kag = lattices.kagome()
nkk = 90
Ekag = {}
for tsign in (-1.0, 1.0):
    Ekag[tsign] = np.sort(kag.bands(kag.kgrid(nkk), t=tsign).ravel())
nks = len(Ekag[1.0])
cumk = {s_: np.concatenate([[0], np.cumsum(E)]) / (nks / 3) for s_, E in Ekag.items()}  # per site


def ekin_k(xf, s_):
    """Kinetic energy per site, x electrons per site of one spin (kagome)."""
    return np.interp(xf, np.arange(nks + 1) / nks, cumk[s_])


n_k = 1 / 3                                   # one electron per unit cell = flat band of one spin
Uk_ = np.array([0.05, 0.1, 0.25, 0.5, 1, 2, 4, 6, 8])
mmax = n_k / 2
mm = np.linspace(0, 1, 501) * mmax
res3 = {}
for s_ in (-1.0, 1.0):
    out = []
    for U in Uk_:
        e = ekin_k(n_k / 2 + mm, s_) + ekin_k(n_k / 2 - mm, s_) + U * (n_k ** 2 / 4 - mm ** 2)
        out.append(mm[e.argmin()] / mmax)
    res3[s_] = np.array(out)
print("U        m/m_max (t=-1, flat band at bottom)   m/m_max (t=+1, dispersive)")
for U, a_, b_ in zip(Uk_, res3[-1.0], res3[1.0]):
    print(f"{U:5.2f}        {a_:6.3f}                              {b_:6.3f}")
assert np.all(res3[-1.0] > 0.99), "flat-band HF ferromagnet must be saturated for any U > 0"
assert res3[1.0][0] < 0.01
print("check passed: HF gives saturated ferromagnetism for any U > 0 when the flat band is at E_F")

# exact diagonalisation: 2x2 kagome cluster (12 sites), t = -1 (flat band at -2|t|)
cl = kag.cluster((2, 2), t=-1.0)
Tk = cl["T"]
ev = np.sort(np.linalg.eigvalsh(Tk))
nflat = int(np.sum(np.abs(ev + 2) < 1e-9))
print(f"12-site cluster: single-particle levels {np.round(ev, 4)}")
print(f"number of states at E = -2|t|: {nflat} (N_cells + 1 = 5)")
assert nflat == 5
Ne = nflat
ed_fm = {}
for U in (1.0, 4.0):
    row = []
    for nup, ndn in ((5, 0), (4, 1), (3, 2)):
        H, _ = fock.hubbard_hamiltonian(Tk, U, nup, ndn)
        k = 2 if H.shape[0] > 2 else 1
        E0, _ = greens.ground_state(H, k=k)
        row.append((nup, ndn, E0))
    ed_fm[U] = row
    for nup, ndn, E0 in row:
        print(f"U = {U}: S_z = {(nup - ndn) / 2:3.1f} sector, lowest two energies {np.round(E0, 6)}")
    E_sz12 = row[2][2]
    assert abs(E_sz12[0] - (-10.0)) < 1e-8 and abs(row[0][2][0] - (-10.0)) < 1e-8
    assert E_sz12[1] > -10.0 + 1e-4, "ground state must be non-degenerate within S_z = 1/2"
print("check passed: N_e = 5 ground state has E = -10|t| in every S_z sector and is unique")
print("              in S_z = 1/2  ->  total spin S = 5/2 (saturated ferromagnet), as Mielke proved")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
kp, xp, tp, lp = kag.kpath(["G", "K", "M", "G"], n=80)
bandplot(ax[0], xp, kag.bands(kp, t=-1.0), tp, lp, color="k")
ax[0].set_title("kagome with t = -1: flat band at the bottom")
ax[0].set_ylabel("E / |t|")
ax[1].semilogx(Uk_, res3[-1.0], "C3o-", label="flat band at $E_F$ (t = -1)")
ax[1].semilogx(Uk_, res3[1.0], "C0s-", label="dispersive band (t = +1)")
ax[1].set_xlabel("U / |t|")
ax[1].set_ylabel(r"$m/m_{\max}$")
ax[1].set_title("HF magnetisation at n = 1/3 per site")
ax[1].legend(fontsize=8)
savefig(fig, 9, "kagome_flatband_fm")

# =====================================================================
# 4. Unrestricted / generalised HF on clusters versus exact diagonalisation
# =====================================================================
print()
print("=" * 70)
print("4. Cluster Hartree-Fock (RHF, collinear UHF, non-collinear GHF) vs ED")
print("=" * 70)


def hf_cluster(T, U, Ne, kind="ghf", ntrial=6, maxit=4000, tol=1e-11, seed=0):
    """Self-consistent Hartree-Fock on a finite cluster with Ne electrons.

    Single-particle index p = i (spin up) and N + i (spin down);
    P_pq = <c^dag_q c_p>.  Energy E = tr(T P) + U sum_i (P_iu,iu P_id,id - |P_iu,id|^2).
    kind = 'uhf'  : collinear, S^z conserving; minimum over all N_up + N_dn = Ne
           'ghf'  : non-collinear; only Ne fixed.
    Returns (lowest energy found, P)."""
    N = T.shape[0]
    T2 = np.kron(np.eye(2), T).astype(complex)
    r = np.random.default_rng(seed)
    d = np.arange(N)

    def occupy(F, nup, ndn):
        if kind == "ghf":
            w, v = np.linalg.eigh(F)
            v = v[:, :Ne]
            return v @ v.conj().T
        P = np.zeros_like(F)
        for sgn, ns_ in ((0, nup), (1, ndn)):
            blk = slice(sgn * N, (sgn + 1) * N)
            w, v = np.linalg.eigh(F[blk, blk])
            v = v[:, :ns_]
            P[blk, blk] = v @ v.conj().T
        return P

    def fock_matrix(P):
        F = T2.copy()
        F[d, d] += U * P[N + d, N + d].real
        F[N + d, N + d] += U * P[d, d].real
        if kind == "ghf":
            F[d, N + d] += -U * P[d, N + d]
            F[N + d, d] += -U * P[N + d, d]
        return F

    def energy(P):
        return (np.trace(T2 @ P).real
                + U * np.sum(P[d, d].real * P[N + d, N + d].real - np.abs(P[d, N + d]) ** 2))

    if kind == "uhf":
        splits = [(nu, Ne - nu) for nu in range((Ne + 1) // 2, min(Ne, N) + 1)]
    else:
        splits = [((Ne + 1) // 2, Ne // 2)]
    best = (np.inf, None)
    for nup, ndn in splits:
        for trial in range(ntrial):
            # random initial magnetic pattern
            h = r.normal(size=(N, 3))
            if kind == "uhf":
                h[:, :2] = 0
            F = T2.copy()
            F[d, d] += -h[:, 2]
            F[N + d, N + d] += h[:, 2]
            F[d, N + d] += -(h[:, 0] - 1j * h[:, 1])
            F[N + d, d] += -(h[:, 0] + 1j * h[:, 1])
            P = occupy(F, nup, ndn)
            Eold = np.inf
            for it in range(maxit):
                Pn = occupy(fock_matrix(P), nup, ndn)
                P = 0.6 * P + 0.4 * Pn
                E = energy(P)
                if abs(E - Eold) < tol and np.abs(Pn - P).max() < 1e-7:
                    break
                Eold = E
            P = occupy(fock_matrix(P), nup, ndn)
            E = energy(P)
            if E < best[0]:
                best = (E, P)
    return best


def rhf_energy(T, U, nup, ndn):
    """Paramagnetic (restricted) HF for a translation-invariant cluster: the U = 0
    Fermi sea with uniform densities, E = E_kin + U N (nup/N)(ndn/N).  (For an
    open shell, running-wave orbitals keep the density uniform.)  This is also
    first-order perturbation theory in U."""
    e = np.sort(np.linalg.eigvalsh(T))
    return e[:nup].sum() + e[:ndn].sum() + U * nup * ndn / T.shape[0]


def ed_energy(T, U_list, nup, ndn):
    """Exact ground-state energies; H(U) = H0 + U * D with D the double occupancy."""
    H0, _ = fock.hubbard_hamiltonian(T, 0.0, nup, ndn)
    H1, _ = fock.hubbard_hamiltonian(T, 1.0, nup, ndn)
    D = H1 - H0
    return np.array([greens.ground_state(H0 + U * D, k=1)[0][0] for U in U_list])


clusters = {
    "8-site ring (half filling)": (lattices.chain().cluster((8,))["T"], 4, 4, [0, 1, 2, 4, 6, 8, 12]),
    "9-site triangular (half filling)": (lattices.triangular().cluster((3, 3))["T"], 5, 4,
                                         [0, 2, 4, 6, 8, 12]),
}
hf_res = {}
for name, (T, nup, ndn, Ul) in clusters.items():
    t1 = time.time()
    Eed = ed_energy(T, Ul, nup, ndn)
    rows = []
    for U, ee in zip(Ul, Eed):
        er = rhf_energy(T, U, nup, ndn)
        eu = hf_cluster(T, U, nup + ndn, "uhf")[0]
        eg, Pg = hf_cluster(T, U, nup + ndn, "ghf")
        rows.append((U, ee, er, eu, eg))
    hf_res[name] = np.array(rows)
    print(f"{name}   (ED dim {len(fock.spinful_basis(T.shape[0], nup, ndn))}, {time.time() - t1:.1f} s)")
    print("    U      E_ED       E_RHF      E_UHF      E_GHF    (E_GHF-E_ED)/|E_ED|")
    for U, ee, er, eu, eg in rows:
        print(f"  {U:5.1f} {ee:10.5f} {er:10.5f} {eu:10.5f} {eg:10.5f}   {(eg - ee) / abs(ee):8.4f}")
    R = hf_res[name]
    assert np.all(R[:, 2] >= R[:, 3] - 1e-7) and np.all(R[:, 3] >= R[:, 4] - 1e-7)
    assert np.all(R[:, 4] >= R[:, 1] - 1e-8), "HF energies are variational upper bounds"
    assert abs(R[0, 4] - R[0, 1]) < 1e-8 and abs(R[0, 2] - R[0, 1]) < 1e-8   # exact at U = 0
print("check passed: E_RHF >= E_UHF >= E_GHF >= E_ED for every U; all equal at U = 0")

# 120-degree state on the triangular cluster
Ttri = clusters["9-site triangular (half filling)"][0]
U120 = 12.0
eg, Pg = hf_cluster(Ttri, U120, 9, "ghf", ntrial=8)
N9 = 9
d = np.arange(N9)
Sx = Pg[N9 + d, d].real            # S^x_i = Re <c^dag_up c_dn> ; P_pq = <c^dag_q c_p>
Sy = -Pg[N9 + d, d].imag
Sz = 0.5 * (Pg[d, d].real - Pg[N9 + d, N9 + d].real)
S = np.vstack([Sx, Sy, Sz]).T
mag = np.linalg.norm(S, axis=1)
bonds = lattices.triangular().cluster((3, 3))["bonds"][1]
angs = np.array([np.degrees(np.arccos(np.clip(S[i] @ S[j] / (mag[i] * mag[j]), -1, 1))) for i, j in bonds])
print(f"GHF at U = {U120}: local moments |S_i| = {np.round(mag, 3)}")
print(f"angles between NN moments: mean {angs.mean():.2f} deg, min {angs.min():.2f}, max {angs.max():.2f}")
print(f"total spin |sum S_i| = {np.linalg.norm(S.sum(0)):.4f}")
assert np.all(np.abs(angs - 120) < 5), "GHF ground state should be the 120-degree state"
print("check passed: non-collinear HF finds the 120-degree state on the triangular cluster")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for k_, (name, R) in enumerate(hf_res.items()):
    ax[k_].plot(R[:, 0], R[:, 1], "ko-", label="ED (exact)")
    ax[k_].plot(R[:, 0], R[:, 2], "C0s--", label="RHF (paramagnetic, uniform)")
    ax[k_].plot(R[:, 0], R[:, 3], "C1^--", label="UHF (collinear)")
    ax[k_].plot(R[:, 0], R[:, 4], "C3v:", label="GHF (non-collinear)")
    ax[k_].set_xlabel("U / t")
    ax[k_].set_ylabel("ground-state energy / t")
    ax[k_].set_title(name)
    ax[k_].set_ylim(R[:, 1].min() - 1, 1.0)
    ax[k_].legend(fontsize=8)
pos = lattices.triangular().cluster((3, 3))["pos"]
for i, j in bonds:
    dvec = pos[j] - pos[i]
    if np.linalg.norm(dvec) < 1.01:
        ax[2].plot(*np.vstack([pos[i], pos[j]]).T, color="0.8", lw=1, zorder=0)
_, _, Vt = np.linalg.svd(S)                      # rotate the moments into their common plane
Sp = S @ Vt[:2].T
Sp = Sp / np.linalg.norm(Sp, axis=1)[:, None]  # unit arrows: all |S_i| are equal anyway
ang = np.degrees(np.arctan2(Sp[:, 1], Sp[:, 0]))
ang = (ang - ang[0] + 180) % 360 - 180           # angle relative to site 0: 0, +120 or -120
cols = np.where(np.abs(ang) < 60, "C0", np.where(ang > 0, "C3", "C2"))
ax[2].quiver(pos[:, 0], pos[:, 1], Sp[:, 0], Sp[:, 1], color=cols, angles="xy",
             scale_units="xy", scale=1.8, pivot="middle", width=0.012)
ax[2].scatter(pos[:, 0], pos[:, 1], c="k", s=12)
ax[2].set_xlim(pos[:, 0].min() - 0.5, pos[:, 0].max() + 0.5)
ax[2].set_ylim(pos[:, 1].min() - 0.5, pos[:, 1].max() + 0.5)
ax[2].set_aspect("equal")
ax[2].set_title(f"GHF moments, triangular 3x3, U = {U120:.0f}t\n(projected on their common plane)")
savefig(fig, 9, "hf_vs_ed")

print(f"\nall checks passed; runtime {time.time() - T0:.1f} s")
