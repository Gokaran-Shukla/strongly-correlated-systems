"""Lab 28 -- Cuprates and nickelates.

Three parts:

  A. Exact diagonalisation of a CuO4 plaquette of the three-band (Emery)
     model in HOLE language.  One hole = parent Cu d9; two holes = one doped
     hole.  We measure how much of the two-hole ground state is the
     Zhang-Rice singlet (ZRS), the singlet-triplet gap, the charge
     decomposition d8 / d9L / d10L2, and we check the ZRS binding energy
     against second-order perturbation theory.

  B. One-band t-t'-t'' Fermi surfaces of a CuO2 plane across doping, and
     the doping of the Lifshitz (van Hove) transition.

  C. A bilayer two-orbital (d_z2, d_x2-y2) tight-binding model with
     ILLUSTRATIVE parameters of the size reported for La3Ni2O7 under
     pressure: bands, Fermi surface, orbital fillings.

Run from the repository root:   python3 code/labs/ch28_cuprates_nickelates.py
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")        # many small matrices:
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one thread is fastest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from scslib import lattices, fock, greens  # noqa: E402,F401
from scslib.plotting import savefig, bandplot, plt  # noqa: E402

T0 = time.time()
CH = 28

# =============================================================================
# Part A: CuO4 plaquette, three-band model in hole language
# =============================================================================
# Orbitals (sites of the cluster): 0 = Cu d_x2-y2, 1..4 = O p_sigma at
# +x, +y, -x, -y.  We work in the gauge in which every Cu-O hopping has the
# same sign (the O orbital phases have been absorbed; see Section 28.2).  In
# this gauge the four O orbitals form a ring with uniform hopping, and the
# HOLE Hamiltonian is
#   H = Delta * sum_i n_p,i + t_pd sum_{i,s} (d^dag_s p_is + h.c.)
#       - t_pp sum_{<ij> ring, s} (p^dag_is p_js + h.c.)
#       + U_d n_d,up n_d,dn + U_p sum_i n_pi,up n_pi,dn
# with eps_d = 0 and eps_p = Delta > 0 (charge-transfer energy).
# The symmetric O combination b = (p1 + p2 + p3 + p4)/2 couples to d with
# amplitude 2 t_pd, and t_pp > 0 lowers its (hole) energy to Delta - 2 t_pp.

NS = 5  # sites of the plaquette


def plaquette_T(tpd, tpp, Delta):
    """Single-particle hole Hamiltonian (5x5) of the CuO4 plaquette."""
    T = np.zeros((NS, NS))
    for i in range(1, 5):
        T[0, i] = T[i, 0] = tpd
        T[i, i] = Delta
    ring = [1, 2, 3, 4]
    for a, b in zip(ring, ring[1:] + ring[:1]):
        T[a, b] = T[b, a] = -tpp
    return T


def two_hole_state(basis, m1, m2):
    """Vector of c^dag_m1 c^dag_m2 |0> expressed in ``basis``."""
    b0 = fock.FermionBasis(2 * NS, [(range(NS), 0), (range(NS, 2 * NS), 0)])
    vac = np.ones(1)
    up1 = m2 < NS
    b1 = fock.FermionBasis(2 * NS, [(range(NS), 1 if up1 else 0),
                                    (range(NS, 2 * NS), 0 if up1 else 1)])
    v1 = fock.apply_c(vac, b0, b1, m2, dagger=True)
    return fock.apply_c(v1, b1, basis, m1, dagger=True)


def zrs_vector(basis):
    """Zhang-Rice singlet (d_up^dag b_dn^dag - d_dn^dag b_up^dag)/sqrt2 |0>,
    b = (p1+p2+p3+p4)/2.  Spin up of site i is mode i, spin down is NS+i."""
    v = np.zeros(len(basis))
    for i in range(1, 5):
        v += 0.5 * two_hole_state(basis, 0, NS + i)        # d_up^dag p_i,dn^dag
        v -= 0.5 * two_hole_state(basis, NS + 0, i)        # d_dn^dag p_i,up^dag
    return v / np.sqrt(2.0)


def plaquette_ed(tpd, tpp, Delta, Ud, Up):
    """Return a dict of observables for one and two holes on CuO4."""
    T = plaquette_T(tpd, tpp, Delta)
    U = np.array([Ud] + [Up] * 4)
    out = {}
    # one hole (parent compound, Cu d9 + covalency)
    H1, b1 = fock.hubbard_hamiltonian(T, U, 1, 0)
    e1, v1 = np.linalg.eigh(H1.toarray())
    out["E1"] = e1[0]
    out["nd_1hole"] = float(sum(abs(v1[n, 0]) ** 2 for n, s in enumerate(b1.states)
                                if int(s) & 1))
    # two holes, S^z = 0 (contains singlets and the m=0 triplet)
    H2, b2 = fock.hubbard_hamiltonian(T, U, 1, 1)
    e2, v2 = np.linalg.eigh(H2.toarray())
    gs = v2[:, 0]
    # two holes, S^z = 1: pure triplets
    H2t, _ = fock.hubbard_hamiltonian(T, U, 2, 0)
    et = np.linalg.eigvalsh(H2t.toarray())
    out["E2_singlet"] = e2[0]
    out["E2_triplet"] = et[0]
    out["ZRS_weight"] = float(abs(np.vdot(zrs_vector(b2), gs)) ** 2)
    # charge decomposition: number of holes on Cu
    w = {0: 0.0, 1: 0.0, 2: 0.0}
    for n, s in enumerate(b2.states):
        s = int(s)
        ncu = (s & 1) + ((s >> NS) & 1)
        w[ncu] += abs(gs[n]) ** 2
    out["w_d10L2"], out["w_d9L"], out["w_d8"] = w[0], w[1], w[2]
    return out


print("=" * 72)
print("Part A: CuO4 plaquette (three-band model, hole language)")
print("=" * 72)

# --- check 1: U = 0 limit = two holes in the lowest one-hole level
T = plaquette_T(1.3, 0.65, 3.6)
eps = np.linalg.eigvalsh(T)
r0 = plaquette_ed(1.3, 0.65, 3.6, 0.0, 0.0)
assert abs(r0["E2_singlet"] - 2 * eps[0]) < 1e-10
print(f"check passed: U=0 two-hole energy {r0['E2_singlet']:.6f} = 2*eps_0 = {2*eps[0]:.6f}")

# --- check 2: ZRS binding energy vs second-order perturbation theory
# Small t_pd, t_pp = 0, U_p = 0: E_S - Delta -> -8 t^2 (1/Delta + 1/(U_d - Delta))
for tpd in (0.05, 0.1, 0.2):
    Delta, Ud = 3.0, 8.0
    r = plaquette_ed(tpd, 0.0, Delta, Ud, 0.0)
    # single-hole energy shifts must be removed: E_S(exact) - [E1 + Delta]
    # measures the extra binding of the second hole, to be compared with the
    # ZRS formula MINUS the single-hole covalency shift that the first hole
    # already has (E1 ~ -4 t^2/Delta).  We compare total energies directly:
    pert = Delta - 8 * tpd**2 * (1 / Delta + 1 / (Ud - Delta))
    # second order also contains hops of the d hole into the empty b state
    # for the d-b singlet (included above) -- nothing else couples at O(t^2).
    rel = abs((r["E2_singlet"] - Delta) - (pert - Delta)) / abs(pert - Delta)
    print(f"  t_pd={tpd:4.2f}: E_S-Delta exact={r['E2_singlet']-Delta:+.6f}"
          f"  2nd order={pert-Delta:+.6f}  rel.err={rel:.3e}")
assert rel < 0.05
print("check passed: ZRS energy approaches -8 t_pd^2 (1/Delta + 1/(U_d-Delta))")

# --- realistic (Hybertsen-type) parameters, in eV
par = dict(tpd=1.3, tpp=0.65, Delta=3.6, Ud=10.5, Up=4.0)
r = plaquette_ed(**par)
print("\nRealistic parameters (eV):", par)
print(f"  one hole : Cu d weight n_d = {r['nd_1hole']:.3f}")
print(f"  two holes: singlet E = {r['E2_singlet']:.4f}, lowest triplet E = {r['E2_triplet']:.4f}")
print(f"  singlet-triplet gap = {r['E2_triplet']-r['E2_singlet']:.4f} eV")
print(f"  ZRS weight |<ZRS|GS>|^2 = {r['ZRS_weight']:.3f}")
print(f"  weights: d8 = {r['w_d8']:.3f}, d9L = {r['w_d9L']:.3f}, d10L2 = {r['w_d10L2']:.3f}")
# On a single plaquette the d9L part of the A1 singlet ground state can only
# be d + b (b = symmetric O combination), so ZRS weight = d9L weight exactly.
assert abs(r["ZRS_weight"] - r["w_d9L"]) < 1e-10
print("check passed: on one plaquette |<ZRS|GS>|^2 equals the d9L weight (symmetry identity)")
assert r["E2_triplet"] - r["E2_singlet"] > 0.5, "ZRS should be well below the triplet"
assert r["ZRS_weight"] > 0.5
assert r["w_d9L"] > r["w_d8"], "doped hole should go to O, not Cu (charge-transfer)"
print("check passed: ground state is a singlet dominated by ZRS, holes go to O")

# --- scan over charge-transfer energy Delta
Deltas = np.linspace(0.5, 8.0, 31)
scan = [plaquette_ed(1.3, 0.65, D, 10.5, 4.0) for D in Deltas]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(Deltas, [s["ZRS_weight"] for s in scan], "k-", label="ZRS weight")
ax[0].plot(Deltas, [s["w_d9L"] for s in scan], "C0--", label=r"$d^9\underline{L}$")
ax[0].plot(Deltas, [s["w_d8"] for s in scan], "C3-.", label=r"$d^8$")
ax[0].plot(Deltas, [s["w_d10L2"] for s in scan], "C2:", label=r"$d^{10}\underline{L}^2$")
ax[0].axvline(3.6, color="gray", lw=0.8)
ax[0].set_xlabel(r"charge-transfer energy $\Delta$ (eV)")
ax[0].set_ylabel("weight in two-hole ground state")
ax[0].legend(fontsize=9)
ax[0].set_title(r"CuO$_4$: $t_{pd}=1.3$, $t_{pp}=0.65$, $U_d=10.5$, $U_p=4$")
ax[1].plot(Deltas, [s["E2_triplet"] - s["E2_singlet"] for s in scan], "k-")
ax[1].set_xlabel(r"$\Delta$ (eV)")
ax[1].set_ylabel("triplet - singlet (eV)")
ax[1].axvline(3.6, color="gray", lw=0.8)
ax[1].set_title("Zhang-Rice singlet-triplet gap")
savefig(fig, CH, "zrs_plaquette")

# =============================================================================
# Part B: t-t'-t'' Fermi surfaces across doping
# =============================================================================
print("\n" + "=" * 72)
print("Part B: one-band t-t'-t'' model of the CuO2 plane")
print("=" * 72)
sq = lattices.square()
# shells on the square lattice: 1 = (1,0), 2 = (1,1), 3 = (2,0)
# Electron language: eps_k = -2t(cx+cy) - 4t' cx cy - 2t''(c2x+c2y)
tpar = {1: 1.0, 2: -0.25, 3: 0.05}   # t'/t = -0.25, t''/t = +0.05 (illustrative)
nk = 400
kx = 2 * np.pi * (np.arange(nk) / nk) - np.pi
KX, KY = np.meshgrid(kx, kx, indexing="ij")


def eps_ttt(KX, KY, t, tp, tpp):
    return (-2 * t * (np.cos(KX) + np.cos(KY)) - 4 * tp * np.cos(KX) * np.cos(KY)
            - 2 * tpp * (np.cos(2 * KX) + np.cos(2 * KY)))


E = eps_ttt(KX, KY, tpar[1], tpar[2], tpar[3])
# cross-check the analytic dispersion against scslib's shell-based Bloch H
for kk in [(0.3, 1.1), (np.pi, 0.0), (2.0, -0.7)]:
    e_lib = sq.hk(np.array(kk), tpar)[0, 0].real
    assert abs(e_lib - eps_ttt(kk[0], kk[1], tpar[1], tpar[2], tpar[3])) < 1e-12
print("check passed: analytic t-t'-t'' dispersion = scslib shells {1,2,3}")
Es = np.sort(E.ravel())


def mu_for_n(n):
    """Chemical potential giving n electrons per site (both spins)."""
    idx = int(round(n / 2 * Es.size))
    return 0.5 * (Es[idx - 1] + Es[idx])


def n_for_mu(mu):
    return 2 * np.mean(E < mu)


# check: t'=t''=0 has its van Hove singularity exactly at half filling
E0 = eps_ttt(KX, KY, 1.0, 0.0, 0.0)
n_half = 2 * np.mean(E0 < 0.0 - 1e-12) + np.mean(np.abs(E0) < 1e-12)
assert abs(n_half - 1.0) < 1e-3
print("check passed: nearest-neighbour square lattice has vHs (E=0) at n = 1")

e_vhs = 4 * tpar[2] - 4 * tpar[3]      # eps(pi, 0)
p_vhs = 1 - n_for_mu(e_vhs)
print(f"vHs energy eps(pi,0) = 4t' - 4t'' = {e_vhs:+.3f} t ; Lifshitz hole doping p_vHs = {p_vhs:.3f}")
assert p_vhs > 0, "with t'<0 the vHs lies on the hole-doped side"

# sensitivity of the Lifshitz doping to t' and t'' (sign conventions for t''
# differ between papers: here a positive t'' enters as -2t''(cos2kx+cos2ky))
print("p_vHs for a few (t', t''):")
for tp_, tpp_ in [(-0.15, 0.0), (-0.25, 0.0), (-0.25, 0.05), (-0.30, 0.0),
                  (-0.30, -0.05), (-0.30, 0.10)]:
    Et = eps_ttt(KX, KY, 1.0, tp_, tpp_)
    print(f"   t'={tp_:+.2f} t''={tpp_:+.2f}:  eps_vHs={4*tp_-4*tpp_:+.2f}  "
          f"p_vHs={1-2*np.mean(Et < 4*tp_-4*tpp_):.3f}")

dopings = [-0.15, 0.0, 0.10, 0.20, p_vhs, 0.45]
fig, ax = plt.subplots(1, 1, figsize=(5.2, 5))
for i, p in enumerate(dopings):
    mu = mu_for_n(1 - p)
    ax.contour(KX / np.pi, KY / np.pi, E, levels=[mu], colors=[f"C{i}"], linewidths=1.5)
    ax.plot([], [], color=f"C{i}", label=f"p = {p:+.2f} (mu = {mu:+.2f} t)")
    print(f"  doping p = {p:+.3f}: mu = {mu:+.4f} t")
ax.set_aspect("equal")
ax.set_xlabel(r"$k_x/\pi$"); ax.set_ylabel(r"$k_y/\pi$")
ax.set_title(r"$t'=-0.25t$, $t''=0.05t$ (electron language)")
ax.legend(fontsize=8, loc="upper right")
savefig(fig, CH, "ttt_fermi_surfaces")

# density of states showing the vHs peak
fig, ax = plt.subplots(figsize=(5.5, 3.5))
h, edges = np.histogram(E.ravel(), bins=300, density=True)
ax.plot(0.5 * (edges[1:] + edges[:-1]), h, "k")
ax.axvline(e_vhs, color="C3", ls="--", label="vHs (pi,0)")
ax.axvline(mu_for_n(1.0), color="C0", ls=":", label="half filling")
ax.set_xlabel(r"$\varepsilon/t$"); ax.set_ylabel("DOS per spin (1/t)")
ax.legend(fontsize=9)
savefig(fig, CH, "ttt_dos")

# =============================================================================
# Part C: bilayer two-orbital model for La3Ni2O7-like bands
# =============================================================================
print("\n" + "=" * 72)
print("Part C: bilayer two-orbital (d_z2, d_x2-y2) model -- ILLUSTRATIVE parameters")
print("=" * 72)
# Basis per cell: (x1, z1, x2, z2), layer 1/2, x = d_x2-y2, z = d_z2.
# H_ll(k): eps_x - 2 tx (cx+cy) ;  eps_z - 2 tz (cx+cy) ;
#          x-z hybridisation  -2 V (cx - cy)   (d-wave form factor)
# Interlayer: z-z hopping t_perp (large, apical O), x-x small t_perp_x.
P = dict(tx=0.48, tz=0.11, V=0.24, tperp=0.63, tperp_x=0.0, ex=0.78, ez=0.41,
         ne=3.0)   # eV; ne = e_g electrons per cell (two Ni at d^7.5)
print("illustrative parameters (eV):", P)


def h_bilayer(kx, ky, p, layer_swap_check=False):
    cx, cy = np.cos(kx), np.cos(ky)
    hx = p["ex"] - 2 * p["tx"] * (cx + cy)
    hz = p["ez"] - 2 * p["tz"] * (cx + cy)
    hxz = -2 * p["V"] * (cx - cy)
    Hl = np.array([[hx, hxz], [hxz, hz]])
    Tp = np.array([[-p["tperp_x"], 0.0], [0.0, -p["tperp"]]])
    return np.block([[Hl, Tp], [Tp, Hl]])


# layer-swap symmetry: H commutes with sigma_x (layers) => bonding/antibonding
S = np.kron(np.array([[0, 1], [1, 0]]), np.eye(2))
Hk = h_bilayer(0.37, 1.21, P)
assert np.allclose(S @ Hk, Hk @ S)
print("check passed: H(k) commutes with layer exchange (bonding/antibonding sectors)")

nkb = 200
g = 2 * np.pi * np.arange(nkb) / nkb - np.pi
GX, GY = np.meshgrid(g, g, indexing="ij")
Hs = np.array([[h_bilayer(a, b, P) for b in g] for a in g])
ev, evec = np.linalg.eigh(Hs)
allE = np.sort(ev.ravel())
nst = int(round(P["ne"] / 2 * nkb * nkb))
EF = 0.5 * (allE[nst - 1] + allE[nst])
ne_check = 2 * np.mean(np.sum(ev < EF, axis=-1))
assert abs(ne_check - P["ne"]) < 2e-3
occ = (ev < EF).astype(float)
wx = np.sum(occ[..., None, :] * np.abs(evec) ** 2, axis=-1)   # (k,k,orb)
n_x = 2 * np.mean(wx[..., 0] + wx[..., 2])
n_z = 2 * np.mean(wx[..., 1] + wx[..., 3])
print(f"E_F = {EF:+.4f} eV for {P['ne']} e_g electrons per cell (checked: {ne_check:.4f})")
print(f"orbital fillings per Ni (both spins): n(d_x2-y2) = {n_x/2:.3f}, n(d_z2) = {n_z/2:.3f}")
# bonding-antibonding splitting of d_z2 at Gamma with V=0 equals 2 t_perp
P0 = dict(P, V=0.0)
eG = np.linalg.eigvalsh(h_bilayer(0, 0, P0))
print("check: at V=0, Gamma eigenvalues:", np.round(eG, 4))
zb = P["ez"] - 4 * P["tz"]
assert np.allclose(sorted([zb - P["tperp"], zb + P["tperp"]]),
                   sorted(eG[np.argsort(np.abs(eG - zb))[:2]]))
print("check passed: d_z2 bonding/antibonding split by 2 t_perp at V = 0")

# gamma pocket: top of the d_z2 bonding band at M = (pi, pi)
eM = np.linalg.eigvalsh(h_bilayer(np.pi, np.pi, P))
print("eigenvalues at M (eV):", np.round(eM, 4), " E_F =", round(EF, 4))
gamma_top = eM[np.argmin(np.abs(eM - (P["ez"] + 4 * P["tz"] - P["tperp"])))]
print(f"d_z2-bonding state at M: {gamma_top:+.4f} eV -> "
      f"{'above E_F: gamma hole pocket present' if gamma_top > EF else 'below E_F: no gamma pocket'}")

# scan t_perp: gamma pocket appears when the bonding d_z2 band is pushed through E_F
tps = np.linspace(0.2, 0.9, 15)
pocket = []
for tp in tps:
    Pp = dict(P, tperp=tp)
    Hs_p = np.array([[h_bilayer(a, b, Pp) for b in g[::4]] for a in g[::4]])
    evp = np.linalg.eigvalsh(Hs_p)
    allp = np.sort(evp.ravel())
    ns = int(round(Pp["ne"] / 2 * evp.shape[0] * evp.shape[1]))
    efp = 0.5 * (allp[ns - 1] + allp[ns])
    eMp = np.linalg.eigvalsh(h_bilayer(np.pi, np.pi, Pp))
    pocket.append(eMp[0] - efp)
print("t_perp scan: (t_perp, E[lowest band at M] - E_F):")
for tp, d in zip(tps[::2], pocket[::2]):
    print(f"   {tp:.2f}  {d:+.3f}")

# --- figures: bands with orbital character, Fermi surface
ks, x, ticks, labels = sq.kpath(["G", "X", "M", "G"], n=120)
bands, zchar = [], []
for k in ks:
    w, v = np.linalg.eigh(h_bilayer(k[0], k[1], P))
    bands.append(w)
    zchar.append(np.abs(v[1]) ** 2 + np.abs(v[3]) ** 2)
bands, zchar = np.array(bands), np.array(zchar)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
for n in range(4):
    sc = ax[0].scatter(x, bands[:, n] - EF, c=zchar[:, n], cmap="coolwarm", s=6, vmin=0, vmax=1)
bandplot(ax[0], x, np.zeros_like(x), ticks, labels, color="k", lw=0.6, ls="--")
ax[0].set_ylabel(r"$E-E_F$ (eV)")
ax[0].set_title(r"bilayer two-orbital model (colour = $d_{z^2}$ weight)")
fig.colorbar(sc, ax=ax[0])
for n in range(4):
    ax[1].contour(GX / np.pi, GY / np.pi, ev[..., n], levels=[EF], colors=[f"C{n}"])
    ax[1].plot([], [], color=f"C{n}", label=f"band {n}")
ax[1].set_aspect("equal"); ax[1].legend(fontsize=8)
ax[1].set_xlabel(r"$k_x/\pi$"); ax[1].set_ylabel(r"$k_y/\pi$")
ax[1].set_title("Fermi surface (illustrative parameters)")
savefig(fig, CH, "bilayer_nickelate")

print(f"\nall checks passed; runtime {time.time()-T0:.1f} s")
