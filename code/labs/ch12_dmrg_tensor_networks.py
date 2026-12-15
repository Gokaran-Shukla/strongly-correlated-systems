"""Lab 12 - A self-contained two-site finite DMRG for the spin-1/2 Heisenberg chain.

What this script does
---------------------
Part A  Builds the Heisenberg MPO (bond dimension 5), a random MPS, and runs
        two-site DMRG sweeps (variational optimisation of the MPS, Sec. 12.5)
        on an open chain.  Compares the L = 16 energy and half-chain
        entanglement entropy with exact diagonalisation.
Part B  Energy error versus discarded weight (truncation error) at L = 16:
        Delta E is proportional to the discarded weight.
Part C  Bulk energy per site from L = 16, 24, 32, 40 compared with the
        Bethe-ansatz value e = 1/4 - ln 2.
Part D  Entanglement entropy S(l) and the Calabrese-Cardy formula.
        Open chain (L = 40):  S(l) = (c/6) ln[(2L/pi) sin(pi l/L)] + s0 + staggered part.
        Periodic chain (L = 24, MPO with a long-range bond, checked against ED
        at L = 16):  S(l) = (c/3) ln[(L/pi) sin(pi l/L)] + s0', giving c ~ 1.

Run from the repository root:   python3 code/labs/ch12_dmrg_tensor_networks.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy.sparse.linalg as spla

from scslib import fock
from scslib.plotting import savefig, plt

T0 = time.time()
rng = np.random.default_rng(12)
E_BETHE = 0.25 - np.log(2.0)

# local spin-1/2 operators, basis (|up>, |down>)
Sz = np.diag([0.5, -0.5])
Sp = np.array([[0.0, 1.0], [0.0, 0.0]])
Sm = Sp.T
Id = np.eye(2)


# =====================================================================
#  MPO
# =====================================================================
def heisenberg_mpo(L, J=1.0, h=0.0, pbc=False):
    """MPO of H = J sum_i [ (S+_i S-_{i+1} + S-_i S+_{i+1})/2 + Sz_i Sz_{i+1} ] - h sum Sz.

    Each W has shape (w_left, w_right, d_out, d_in).  Lower-triangular form:
        W = [[ I,       0,        0,      0,     0 ],
             [ S+,      0,        0,      0,     0 ],
             [ S-,      0,        0,      0,     0 ],
             [ Sz,      0,        0,      0,     0 ],
             [ -h Sz, J/2 S-,   J/2 S+,  J Sz,   I ]]
    The left boundary is the last row, the right boundary the first column.
    With pbc=True three extra channels (5, 6, 7) carry S-, S+, Sz of site 0
    through the chain with identities and close the bond (L-1, 0) at the end:
    MPO bond dimension 8."""
    w = 8 if pbc else 5
    W = np.zeros((w, w, 2, 2))
    W[0, 0] = Id
    W[1, 0] = Sp
    W[2, 0] = Sm
    W[3, 0] = Sz
    W[4, 0] = -h * Sz
    W[4, 1] = 0.5 * J * Sm
    W[4, 2] = 0.5 * J * Sp
    W[4, 3] = J * Sz
    W[4, 4] = Id
    if pbc:
        W[5, 5] = W[6, 6] = W[7, 7] = Id
    Ws = [W.copy() for _ in range(L)]
    Ws[0] = W[4:5, :, :, :].copy()   # (1, w, d, d)
    Ws[-1] = W[:, 0:1, :, :].copy()  # (w, 1, d, d)
    if pbc:
        Ws[0][0, 5], Ws[0][0, 6], Ws[0][0, 7] = 0.5 * J * Sm, 0.5 * J * Sp, J * Sz
        Ws[-1][5, 0], Ws[-1][6, 0], Ws[-1][7, 0] = Sp, Sm, Sz
    return Ws


# =====================================================================
#  MPS utilities
# =====================================================================
def random_mps(L, D, d=2):
    """Random MPS with bond dimensions min(D, d^l, d^(L-l)), right-canonical."""
    dims = [1] + [min(D, d ** l, d ** (L - l)) for l in range(1, L)] + [1]
    M = [rng.normal(size=(dims[i], d, dims[i + 1])) for i in range(L)]
    # right-canonicalise with QR sweeps from the right: B B^dagger = 1
    for i in range(L - 1, 0, -1):
        Dl, dd, Dr = M[i].shape
        Q, R = np.linalg.qr(M[i].reshape(Dl, dd * Dr).T)
        M[i] = Q.T.reshape(-1, dd, Dr)
        M[i - 1] = np.tensordot(M[i - 1], R.T, axes=(2, 0))
    M[0] /= np.linalg.norm(M[0])
    return M


def update_left_env(Lenv, A, W):
    """L_{i+1}[a', w', a] = sum A*[b', s', a'] L[b', w, b] W[w, w', s', s] A[b, s, a]."""
    x = np.tensordot(Lenv, A, axes=(2, 0))            # (b', w, s, a)
    x = np.tensordot(x, W, axes=([1, 2], [0, 3]))     # (b', a, w', s')
    x = np.tensordot(A.conj(), x, axes=([0, 1], [0, 3]))   # (a', a, w')
    return x.transpose(0, 2, 1)


def update_right_env(Renv, B, W):
    """R_{i-1}[a', w, a] = sum B*[a', s', b'] W[w, w', s', s] B[a, s, b] R[b', w', b]."""
    x = np.tensordot(B, Renv, axes=(2, 2))            # (a, s, b', w')
    x = np.tensordot(x, W, axes=([1, 3], [3, 1]))     # (a, b', w, s')
    x = np.tensordot(B.conj(), x, axes=([1, 2], [3, 1]))   # (a', a, w)
    return x.transpose(0, 2, 1)


def apply_heff(theta, Lenv, W1, W2, Renv):
    """Two-site effective Hamiltonian acting on theta[a, s1, s2, c]."""
    x = np.tensordot(Lenv, theta, axes=(2, 0))        # (a', w, s1, s2, c)
    x = np.tensordot(x, W1, axes=([1, 2], [0, 3]))    # (a', s2, c, w1, s1')
    x = np.tensordot(x, W2, axes=([3, 1], [0, 3]))    # (a', c, s1', w2, s2')
    x = np.tensordot(x, Renv, axes=([1, 3], [2, 1]))  # (a', s1', s2', c')
    return x


def entropy(svals):
    p = svals ** 2
    p = p[p > 1e-16]
    p = p / p.sum()
    return float(-np.sum(p * np.log(p)))


# =====================================================================
#  Two-site DMRG
# =====================================================================
def dmrg(L, D, nsweeps=6, J=1.0, pbc=False, verbose=False, history=None):
    """Finite two-site DMRG.

    Returns (energy after each sweep, final MPS, S(l) on every bond, max
    discarded weight per sweep).  If a list is passed as ``history`` the
    energy after every local optimisation is appended to it."""
    W = heisenberg_mpo(L, J, pbc=pbc)
    M = random_mps(L, D)
    # right environments R[i] = environment to the right of site i
    R = [None] * (L + 1)
    R[L] = np.ones((1, 1, 1))
    for i in range(L - 1, 0, -1):
        R[i] = update_right_env(R[i + 1], M[i], W[i])
    Lenv = [None] * (L + 1)
    Lenv[0] = np.ones((1, 1, 1))
    energies, S_bond, trunc = [], np.zeros(L - 1), []

    def optimise(i, direction):
        """Optimise sites (i, i+1), split by SVD, keep D states."""
        theta0 = np.tensordot(M[i], M[i + 1], axes=(2, 0))   # (a, s1, s2, c)
        shp = theta0.shape
        n = int(np.prod(shp))
        Hop = spla.LinearOperator((n, n), dtype=float, matvec=lambda v: apply_heff(
            v.reshape(shp), Lenv[i], W[i], W[i + 1], R[i + 2]).ravel())
        if n <= 4:            # tiny edge problem: dense
            Hd = np.array([Hop @ e for e in np.eye(n)]).T
            w, v = np.linalg.eigh(Hd)
            e0, vec = w[0], v[:, 0]
        else:
            w, v = spla.eigsh(Hop, k=1, which="SA", v0=theta0.ravel(), tol=1e-10, ncv=min(n, 20))
            e0, vec = w[0], v[:, 0]
        theta = vec.reshape(shp[0] * shp[1], shp[2] * shp[3])
        U, s, Vt = np.linalg.svd(theta, full_matrices=False)
        keep = min(D, int(np.sum(s > 1e-14)))
        discarded = float(np.sum(s[keep:] ** 2))
        U, s, Vt = U[:, :keep], s[:keep], Vt[:keep]
        s = s / np.linalg.norm(s)
        S_bond[i] = entropy(s)
        if history is not None:
            history.append(e0)
        if direction == "right":
            M[i] = U.reshape(shp[0], shp[1], keep)
            M[i + 1] = (np.diag(s) @ Vt).reshape(keep, shp[2], shp[3])
            Lenv[i + 1] = update_left_env(Lenv[i], M[i], W[i])
        else:
            M[i] = (U @ np.diag(s)).reshape(shp[0], shp[1], keep)
            M[i + 1] = Vt.reshape(keep, shp[2], shp[3])
            R[i + 1] = update_right_env(R[i + 2], M[i + 1], W[i + 1])
        return e0, discarded

    for sweep in range(nsweeps):
        tr = 0.0
        for i in range(L - 1):                 # left -> right
            e0, dw = optimise(i, "right")
            tr = max(tr, dw)
        for i in range(L - 2, -1, -1):         # right -> left
            e0, dw = optimise(i, "left")
            tr = max(tr, dw)
        energies.append(e0)
        trunc.append(tr)
        if verbose:
            print(f"   sweep {sweep}: E = {e0:.12f}, max discarded weight {tr:.2e}")
    # final left -> right pass only to record S(l) on every bond consistently
    for i in range(L - 1):
        e0, _ = optimise(i, "right")
    energies.append(e0)
    return np.array(energies), M, S_bond.copy(), np.array(trunc)


# =====================================================================
#  Part A: DMRG vs ED at L = 16
# =====================================================================
print("=" * 70)
print("Part A: two-site DMRG versus exact diagonalisation (open chain, L = 16)")
print("=" * 70)
L = 16
t1 = time.time()
bonds = [(i, i + 1) for i in range(L - 1)]
Hed, sb = fock.heisenberg_hamiltonian(bonds, L, nup=L // 2)
w, v = spla.eigsh(Hed, k=1, which="SA", tol=1e-12)
E_ed = w[0]
# half-chain entanglement of the ED state: embed into the 2^L space
full = np.zeros(2 ** L)
full[sb.states] = v[:, 0]
# index s = sum_i b_i 2^i, so reshape(2^(L-l), 2^l) splits sites [l..L-1] | [0..l-1]
S_ed = entropy(np.linalg.svd(full.reshape(2 ** (L // 2), 2 ** (L // 2)), compute_uv=False))
print(f"ED:   E0 = {E_ed:.12f},  S(L/2) = {S_ed:.8f}   [{time.time() - t1:.1f} s]")
t1 = time.time()
steps = []
Ehist, M, S16, tr16 = dmrg(L, 32, nsweeps=5, verbose=True, history=steps)
steps = np.array(steps)
print(f"DMRG (D = 32): E0 = {Ehist[-1]:.12f},  S(L/2) = {S16[L // 2 - 1]:.8f}   [{time.time() - t1:.1f} s]")
print(f"|E_DMRG - E_ED| = {abs(Ehist[-1] - E_ed):.2e}")
assert abs(Ehist[-1] - E_ed) < 1e-6
assert abs(S16[L // 2 - 1] - S_ed) < 1e-3
assert np.all(np.diff(Ehist[:-1]) < 1e-9), "variational energy must not increase"
print("check passed: DMRG energy within 1e-6 of ED, S(L/2) within 1e-3, energy monotone")

# =====================================================================
#  Part B: truncation error
# =====================================================================
print("=" * 70)
print("Part B: energy error versus discarded weight (L = 16)")
print("=" * 70)
Ds = [4, 6, 8, 12, 16, 24]
dE, dw = [], []
for D in Ds:
    Eh, _, _, tr = dmrg(L, D, nsweeps=4)
    dE.append(Eh[-1] - E_ed)
    dw.append(tr[-1])
    print(f"D = {D:3d}: E - E_ED = {dE[-1]:.3e}   discarded weight (last sweep, max over bonds) = {dw[-1]:.3e}")
dE, dw = np.array(dE), np.array(dw)
assert np.all(dE > -1e-9), "DMRG is variational: E >= E_exact"
assert np.all(np.diff(dE) < 1e-9), "error decreases with D"
slope = np.polyfit(np.log(dw), np.log(dE), 1)[0]
print(f"log-log slope of dE vs discarded weight: {slope:.2f} (expect ~ 1)")
assert 0.7 < slope < 1.3
print("check passed: E >= E_exact, monotone in D, dE ~ discarded weight")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
nshow = 4 * (L - 1)
ax[0].semilogy(np.arange(1, nshow + 1), np.abs(steps[:nshow] - E_ed) + 1e-16, ".-")
for k in range(1, 4):
    ax[0].axvline(k * (L - 1) + 0.5, color="k", lw=0.5)
ax[0].set_xlabel("local two-site optimisation (half-sweeps separated)")
ax[0].set_ylabel(r"$E - E_\mathrm{ED}$")
ax[0].set_title("L = 16, D = 32: first two sweeps")
ax[1].loglog(dw, dE, "s-")
for D, x, y in zip(Ds, dw, dE):
    ax[1].annotate(f"D={D}", (x, y), textcoords="offset points", xytext=(4, -10), fontsize=8)
ax[1].set_xlabel("discarded weight"); ax[1].set_ylabel(r"$E(D) - E_\mathrm{ED}$")
ax[1].set_title("truncation error")
savefig(fig, 12, "dmrg_convergence")

# =====================================================================
#  Part C: bulk energy per site
# =====================================================================
print("=" * 70)
print("Part C: bulk energy per site versus the Bethe ansatz")
print("=" * 70)
Ls = [16, 24, 32, 40]
EL = {16: Ehist[-1]}
store = {}
for Lx in Ls[1:]:
    t1 = time.time()
    Eh, Mx, Sx, trx = dmrg(Lx, 32, nsweeps=4)
    EL[Lx] = Eh[-1]
    store[Lx] = (Sx, trx)
    print(f"L = {Lx}: E0 = {Eh[-1]:.10f}, E0/L = {Eh[-1] / Lx:.8f}, "
          f"max discarded weight {trx[-1]:.1e}   [{time.time() - t1:.1f} s]")
Lv = np.array(Ls, float)
Ev = np.array([EL[x] for x in Ls])
# open chain: E(L) = e L + e_surface + a / L + ...
coef = np.linalg.lstsq(np.vstack([Lv, np.ones_like(Lv), 1 / Lv]).T, Ev, rcond=None)[0]
print(f"fit E(L) = e L + e_s + a/L:  e = {coef[0]:.6f}, e_s = {coef[1]:.4f}, a = {coef[2]:.3f}")
print(f"Bethe ansatz e = 1/4 - ln 2 = {E_BETHE:.6f};  difference {coef[0] - E_BETHE:.1e}")
print(f"simple estimate [E(40) - E(24)]/16 = {(EL[40] - EL[24]) / 16:.6f}")
assert abs(coef[0] - E_BETHE) < 1e-3
print("check passed: extrapolated bulk energy per site within 1e-3 of the Bethe ansatz")

# =====================================================================
#  Part D: entanglement entropy and the central charge
# =====================================================================
print("=" * 70)
print("Part D: Calabrese-Cardy fit")
print("=" * 70)
Lx = 40
S40 = store[Lx][0]
ell = np.arange(1, Lx)
X = np.log(2 * Lx / np.pi * np.sin(np.pi * ell / Lx))
cs = {}
for parity, sel in (("even", ell % 2 == 0), ("odd", ell % 2 == 1)):
    # drop the 4 bonds nearest each edge (lattice corrections)
    m = sel & (ell >= 4) & (ell <= Lx - 4)
    p = np.polyfit(X[m], S40[ell[m] - 1], 1)
    cs[parity] = (6 * p[0], p[1])
    print(f"open chain L = 40, {parity:4s} l only: c = {6 * p[0]:.3f}, s0 = {p[1]:.3f}")
print("  -> the staggered part of S(l) of an open chain decays slowly; even and odd l")
print("     bracket c = 1 from above and below and converge only slowly with L")
assert abs(cs["even"][0] - 1.0) < 0.1 and cs["odd"][0] < 1.0 < cs["even"][0]

# periodic chain: no staggering, S(l) = (c/3) ln[(L/pi) sin(pi l/L)] + s0'
t1 = time.time()
Lp = 16
Hp, _ = fock.heisenberg_hamiltonian([(i, (i + 1) % Lp) for i in range(Lp)], Lp, nup=Lp // 2)
Ep_ed = spla.eigsh(Hp, k=1, which="SA", tol=1e-12)[0][0]
Ep = dmrg(Lp, 48, nsweeps=4, pbc=True)[0][-1]
print(f"periodic L = 16, D = 48: E_DMRG = {Ep:.9f}, E_ED = {Ep_ed:.9f}, diff {Ep - Ep_ed:.1e}")
assert abs(Ep - Ep_ed) < 1e-5
Lp, Dp = 24, 64
Ehp, Mp, Sp24, trp = dmrg(Lp, Dp, nsweeps=4, pbc=True)
ellp = np.arange(1, Lp)
Xp = np.log(Lp / np.pi * np.sin(np.pi * ellp / Lp))
mp = (ellp >= 3) & (ellp <= Lp - 3)
pp = np.polyfit(Xp[mp], Sp24[ellp[mp] - 1], 1)
c_pbc = 3 * pp[0]
print(f"periodic L = {Lp}, D = {Dp}: E0/L = {Ehp[-1] / Lp:.8f}, max discarded weight {trp[-1]:.1e}")
print(f"periodic chain CC fit: c = {c_pbc:.3f}, s0' = {pp[1]:.3f}   [{time.time() - t1:.1f} s]")
assert abs(c_pbc - 1.0) < 0.05
print("check passed: PBC DMRG = ED at L = 16; central charge c = 1 within 0.05 (periodic)")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(ell, S40, "o", ms=4, label="open, L = 40, D = 32")
xx = np.linspace(1, Lx - 1, 300)
for parity, col in (("even", "C1"), ("odd", "C2")):
    c, s0 = cs[parity]
    ax[0].plot(xx, c / 6 * np.log(2 * Lx / np.pi * np.sin(np.pi * xx / Lx)) + s0, color=col,
               label=f"CC fit ({parity} l): c = {c:.2f}")
ax[0].set_xlabel("subsystem size $l$"); ax[0].set_ylabel("$S(l)$")
ax[0].legend(fontsize=8); ax[0].set_title("entanglement entropy, open chain")
ax[1].plot(Xp, Sp24, "o", ms=4, label=f"periodic, L = {Lp}, D = {Dp}")
xx = np.linspace(Xp.min(), Xp.max(), 50)
ax[1].plot(xx, c_pbc / 3 * xx + pp[1], "k-", label=f"slope c/3, c = {c_pbc:.3f}")
ax[1].set_xlabel(r"$\ln[(L/\pi)\sin(\pi l/L)]$"); ax[1].set_ylabel("$S(l)$")
ax[1].set_title("periodic chain: no staggering"); ax[1].legend(fontsize=8)
savefig(fig, 12, "entanglement_cc")

fig, ax = plt.subplots(figsize=(5, 3.8))
ax.plot(1 / Lv, Ev / Lv, "o", label="DMRG $E_0/L$ (open)")
xs = np.linspace(0, 1 / 14, 100)
with np.errstate(divide="ignore"):
    ax.plot(xs, coef[0] + coef[1] * xs + coef[2] * xs ** 2, "-", label="fit $e + e_s/L + a/L^2$")
ax.axhline(E_BETHE, color="k", ls="--", label=r"$1/4-\ln 2$")
ax.set_xlabel("1/L"); ax.set_ylabel("energy per site")
ax.legend(fontsize=8)
savefig(fig, 12, "bulk_energy")

print(f"total runtime {time.time() - T0:.1f} s wall, {time.process_time():.1f} s CPU")
