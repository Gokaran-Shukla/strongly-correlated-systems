"""Lab 26 - Hund's coupling, atomic multiplets and the Janus face of J.

Atomic exact diagonalisation of the Kanamori Hamiltonian for M = 2 (e_g-like)
and M = 3 (t2g-like) degenerate orbitals:

  H = U sum_m n_mu n_md + U' sum_{m<m'} sum_{s s'} n_ms n_m's'
      - J sum_{m<m'} sum_s n_ms n_m's
      - J sum_{m != m'} d^dag_mu d_md d^dag_m'd d_m'u            (spin flip)
      + J sum_{m != m'} d^dag_mu d^dag_md d_m'd d_m'u            (pair hopping)

with the rotationally invariant choice U' = U - 2J.  We

(a) list the multiplets for every particle number N and compare with the
    closed-form Kanamori energies;
(b) compute the atomic charge gap Delta_at(N) = E(N+1) + E(N-1) - 2E(N)
    versus J/U and check U_eff = U - 3J away from half filling and
    U_eff = U + (M-1) J at half filling (the Janus face of J);
(c) contrast with the density-density ("Ising") Hund coupling, which breaks
    the spin-rotation symmetry and splits the multiplets;
(d) a "coherence" proxy: three orbitals coupled to one bath site each
    (a 12-mode Anderson cluster).  The lowest excitation energy of the
    cluster (a crude stand-in for the Kondo / coherence scale) drops with J
    at filling N_imp ~ 2 (Hund's metal regime), while the local moment grows.

Run from the repository root:   python3 code/labs/ch26_hunds_metals.py
"""
import os
import sys
import time

# one BLAS thread: the matrices are small and the lab must run on one core
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq

from scslib import greens  # noqa: F401  (kept for API uniformity)
from scslib.plotting import savefig, plt

T0 = time.time()
np.random.seed(26)


def check(cond, msg):
    assert cond, "CHECK FAILED: " + msg
    print("  check passed:", msg)


# ------------------------------------------------------------------ Fock tools
def annihilators(nmodes):
    """Sparse c_m on the full 2^nmodes Fock space, Jordan-Wigner signs."""
    dim = 1 << nmodes
    states = np.arange(dim)
    ops = []
    for m in range(nmodes):
        src = states[((states >> m) & 1) == 1]
        dst = src ^ (1 << m)
        below = np.array([bin(s & ((1 << m) - 1)).count("1") for s in src])
        ops.append(sp.csr_matrix((np.where(below % 2, -1.0, 1.0), (dst, src)),
                                 shape=(dim, dim)))
    return ops


def popcounts(nmodes):
    return np.array([bin(x).count("1") for x in range(1 << nmodes)])


def kanamori(C, orbs, U, J, Up=None, ising=False):
    """Kanamori interaction on the orbitals ``orbs``; mode of (orbital m,
    spin s) is 2*m + s.  Returns a sparse matrix on the Fock space of C."""
    Up = U - 2 * J if Up is None else Up
    Cd = [c.T.tocsr() for c in C]
    nop = lambda m, s: Cd[2 * m + s] @ C[2 * m + s]
    dim = C[0].shape[0]
    H = sp.csr_matrix((dim, dim))
    for m in orbs:
        H = H + U * nop(m, 0) @ nop(m, 1)
    for i, m in enumerate(orbs):
        for mp in orbs[i + 1:]:
            for s in (0, 1):
                for s2 in (0, 1):
                    H = H + (Up - (J if s == s2 else 0.0)) * nop(m, s) @ nop(mp, s2)
            if not ising:
                sf = Cd[2 * m] @ C[2 * m + 1] @ Cd[2 * mp + 1] @ C[2 * mp]
                ph = Cd[2 * m] @ Cd[2 * m + 1] @ C[2 * mp + 1] @ C[2 * mp]
                H = H - J * (sf + sf.T) + J * (ph + ph.T)
    return H.tocsr()


def spin_ops(C, orbs):
    """Total S^z, S^+ and S^2 of the orbitals ``orbs``."""
    Cd = [c.T.tocsr() for c in C]
    Sz = sum(0.5 * (Cd[2 * m] @ C[2 * m] - Cd[2 * m + 1] @ C[2 * m + 1]) for m in orbs)
    Sp = sum(Cd[2 * m] @ C[2 * m + 1] for m in orbs)
    S2 = Sp @ Sp.T + Sz @ Sz - Sz
    return Sz.tocsr(), Sp.tocsr(), S2.tocsr()


def multiplets(E, tol=1e-8):
    """Group sorted energies into (energy, degeneracy)."""
    E = np.sort(E)
    out = []
    for e in E:
        if out and abs(e - out[-1][0]) < tol:
            out[-1][1] += 1
        else:
            out.append([e, 1])
    return [(e, d) for e, d in out]


# ===================================================== (a) multiplets
print("\n(a) atomic multiplets of the Kanamori Hamiltonian")
U, J = 1.0, 0.15
atoms = {}
for M in (2, 3):
    C = annihilators(2 * M)
    pc = popcounts(2 * M)
    H = kanamori(C, list(range(M)), U, J)
    Sz, Sp, S2 = spin_ops(C, list(range(M)))
    atoms[M] = (C, pc, Sz, S2)
    print(f"  M = {M} orbitals, U = {U}, J = {J}  (U' = U - 2J)")
    for N in range(2 * M + 1):
        idx = np.where(pc == N)[0]
        h = H[idx][:, idx].toarray()
        e, v = np.linalg.eigh(h)
        s2 = np.einsum("ia,ij,ja->a", v, S2[idx][:, idx].toarray(), v)
        mult = multiplets(e)
        desc = []
        k = 0
        for en, dg in mult:
            S = abs(0.5 * (-1 + np.sqrt(1 + 4 * max(s2[k], 0.0))))
            desc.append(f"{en:+.3f}(x{dg}, S={S:.1f})")
            k += dg
        print(f"    N={N}: " + ", ".join(desc))

# closed-form checks for t2g (M = 3)
C, pc, Sz, S2 = atoms[3]
H3 = kanamori(C, [0, 1, 2], U, J)


def spec(H, pc, N):
    idx = np.where(pc == N)[0]
    return np.linalg.eigvalsh(H[idx][:, idx].toarray())


m2 = multiplets(spec(H3, pc, 2))
m3 = multiplets(spec(H3, pc, 3))
check([d for _, d in m2] == [9, 5, 1] and
      np.allclose([e for e, _ in m2], [U - 3 * J, U - J, U + 2 * J]),
      "t2g^2: 3T1 (x9) at U-3J, 1T2+1E (x5) at U-J, 1A1 (x1) at U+2J")
check([d for _, d in m3] == [4, 10, 6] and
      np.allclose([e for e, _ in m3], [3 * U - 9 * J, 3 * U - 6 * J, 3 * U - 4 * J]),
      "t2g^3: 4A2 (x4) at 3U-9J, 2E+2T1 (x10) at 3U-6J, 2T2 (x6) at 3U-4J")
C2, pc2, _, _ = atoms[2]
H2 = kanamori(C2, [0, 1], U, J)
m2e = multiplets(spec(H2, pc2, 2))
check([d for _, d in m2e] == [3, 2, 1] and
      np.allclose([e for e, _ in m2e], [U - 3 * J, U - J, U + J]),
      "e_g^2: 3A2 (x3) at U-3J, 1E (x2) at U-J, 1A1 (x1) at U+J")

# ===================================================== (b) Janus: charge gap
print("\n(b) atomic charge gap Delta_at(N) = E0(N+1) + E0(N-1) - 2 E0(N)")
Js = np.linspace(0, 0.3, 31)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, M in zip(axes, (2, 3)):
    Cm, pcm, _, _ = atoms[M]
    gaps = {N: [] for N in range(1, 2 * M)}
    for Jv in Js:
        Hm = kanamori(Cm, list(range(M)), U, Jv)
        E0 = [spec(Hm, pcm, N)[0] for N in range(2 * M + 1)]
        for N in range(1, 2 * M):
            gaps[N].append(E0[N + 1] + E0[N - 1] - 2 * E0[N])
    for N in range(1, 2 * M):
        ls = "-" if N == M else "--"
        ax.plot(Js / U, np.array(gaps[N]) / U, ls, lw=2, label=f"N = {N}")
    ax.plot(Js / U, 1 + (M - 1) * Js / U, "k:", lw=1, label=f"U+(M-1)J")
    ax.plot(Js / U, 1 - 3 * Js / U, "k-.", lw=1, label="U-3J")
    ax.set_title(f"M = {M} orbitals: atomic charge gap")
    ax.set_xlabel("J/U")
    ax.set_ylabel(r"$\Delta_{at}/U$")
    ax.legend(fontsize=8)
    g = {N: np.array(v) for N, v in gaps.items()}
    check(np.allclose(g[M], U + (M - 1) * Js), f"M={M}: half filling U_eff = U + (M-1)J")
    others = [N for N in range(1, 2 * M) if N != M]
    check(all(np.allclose(g[N], U - 3 * Js) for N in others),
          f"M={M}: all other fillings U_eff = U - 3J")
    i = np.argmin(np.abs(Js - 0.15))
    print(f"  M={M}, J/U=0.15: " +
          ", ".join(f"N={N}: {g[N][i]:.3f}U" for N in range(1, 2 * M)))
savefig(fig, 26, "janus_charge_gap")

# ===================================================== (c) Ising vs Kanamori
print("\n(c) density-density (Ising) Hund coupling versus full Kanamori, t2g")
Jv = np.linspace(0, 0.3, 61)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, ising, title in ((axes[0], False, "Kanamori (SU(2) invariant)"),
                         (axes[1], True, "density-density only")):
    lv = []
    for Jx in Jv:
        Hx = kanamori(C, [0, 1, 2], U, Jx, ising=ising)
        lv.append(spec(Hx, pc, 2))
    lv = np.array(lv)
    ax.plot(Jv, lv, "k-", lw=0.8)
    ax.set_title(r"$t_{2g}^2$ spectrum, " + title)
    ax.set_xlabel("J/U")
axes[0].set_ylabel("E / U")
savefig(fig, 26, "multiplets_t2g2")
Hd = kanamori(C, [0, 1, 2], U, J, ising=True)
md = multiplets(spec(Hd, pc, 2))
print("  density-density t2g^2 multiplets:",
      ", ".join(f"{e:+.3f}(x{d})" for e, d in md))
check([d for _, d in md] == [6, 6, 3] and
      np.allclose([e for e, _ in md], [U - 3 * J, U - 2 * J, U]),
      "Ising Hund t2g^2: levels U-3J (x6), U' = U-2J (x6), U (x3): the S=1, Sz=0 "
      "member is lost from the ground level, SU(2) broken")

# ===================================================== (d) coherence proxy
print("\n(d) 3-orbital Anderson cluster (1 bath site per orbital)")
# modes: impurity orbital m -> 2m, 2m+1 (m = 0,1,2); bath orbital m -> 6+2m, 7+2m
NM = 12
Cc = annihilators(NM)
Ccd = [c.T.tocsr() for c in Cc]
pcc = popcounts(NM)
Sz_i, Sp_i, S2_i = spin_ops(Cc, [0, 1, 2])
Sz_t, Sp_t, S2_t = spin_ops(Cc, [0, 1, 2, 3, 4, 5])
nimp = sum(Ccd[k] @ Cc[k] for k in range(6))
V = 0.25            # hybridisation (units of U)
eps_b = 0.0         # bath level at the chemical potential


def cluster(J, Ntot, eps_d):
    H = kanamori(Cc, [0, 1, 2], U, J)
    for m in range(3):
        for s in (0, 1):
            d, b = 2 * m + s, 6 + 2 * m + s
            H = H + eps_d * Ccd[d] @ Cc[d] + eps_b * Ccd[b] @ Cc[b]
            H = H + V * (Ccd[d] @ Cc[b] + Ccd[b] @ Cc[d])
    idx = np.where(pcc == Ntot)[0]
    h = H[idx][:, idx]
    e, v = spla.eigsh(h, k=12, which="SA", v0=np.ones(h.shape[0]))
    o = np.argsort(e)
    e, v = e[o], v[:, o]
    gs = v[:, 0]
    S2 = gs @ (S2_i[idx][:, idx] @ gs)
    nd = gs @ (nimp[idx][:, idx] @ gs)
    # first excitation above the (possibly degenerate) ground multiplet
    exc = e[e > e[0] + 1e-6]
    return e[0], exc[0] - e[0], S2, nd


cases = {"N_imp = 2 (Hund's metal side)": (5, None),
         "N_imp = 3 (half filling)": (6, None)}
Jgrid = np.linspace(0.0, 0.25, 11)
res = {}
for label, (Ntot, _) in cases.items():
    out = []
    for Jx in Jgrid:
        # tune eps_d so that the impurity holds exactly n_target electrons
        # (keeps the comparison at fixed filling as J changes)
        target = 2.0 if Ntot == 5 else 3.0
        Ha = kanamori(C, [0, 1, 2], U, Jx)
        E0 = [spec(Ha, pc, N)[0] for N in range(7)]
        eps0 = -0.5 * (E0[int(target) + 1] - E0[int(target) - 1])
        if Ntot == 6:
            eps_d = eps0          # particle-hole symmetric point: n_imp = 3
        else:
            f = lambda e: cluster(Jx, Ntot, e)[3] - target
            eps_d = brentq(f, eps0 - 0.6, eps0 + 0.6, xtol=1e-6)
        out.append(cluster(Jx, Ntot, eps_d))
    res[label] = np.array(out)
    print(f"  {label}:")
    for Jx, row in zip(Jgrid[::5], res[label][::5]):
        print(f"    J/U={Jx:.3f}: lowest excitation {row[1]:.4f}U, "
              f"<S_imp^2> = {row[2]:.3f}, n_imp = {row[3]:.3f}")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
for label, arr in res.items():
    axes[0].plot(Jgrid, arr[:, 1], "o-", label=label)
    axes[1].plot(Jgrid, arr[:, 2], "o-", label=label)
axes[0].set_ylabel("lowest cluster excitation / U")
axes[1].set_ylabel(r"$\langle \mathbf{S}_{imp}^2\rangle$")
for ax in axes:
    ax.set_xlabel("J/U")
    ax.legend(fontsize=8)
axes[0].set_title("coherence-scale proxy")
axes[1].set_title("local moment")
savefig(fig, 26, "cluster_coherence_proxy")
a2 = res["N_imp = 2 (Hund's metal side)"]
a3 = res["N_imp = 3 (half filling)"]
check(a2[-1, 1] < a2[0, 1], "N_imp~2: Hund's J lowers the low-energy (coherence) scale")
check(a2[-1, 2] > a2[0, 2], "N_imp~2: Hund's J increases the local moment <S^2>")
check(np.allclose(a2[:, 3], 2.0, atol=1e-4) and np.allclose(a3[:, 3], 3.0, atol=1e-6),
      "impurity filling held fixed (n_imp = 2 and 3) while J varies")

print(f"\nLab 26 finished in {time.time() - T0:.1f} s")
