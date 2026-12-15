"""Lab 33 - Transport, strange metals and Planckian dissipation.

Part A  Boltzmann conductivity of the kagome tight-binding model in the
        constant relaxation-time approximation, as a function of filling;
        low-density Drude check sigma = n tau / m*; Mott-Ioffe-Regel scale.
Part B  Intrinsic anomalous Hall conductivity of a gapped (flux) kagome
        model from the Kubo / Berry-curvature formula; plateaus equal to the
        sum of Chern numbers (checked against Fukui-Hatsugai-Suzuki).
Part C  The Sachdev-Ye-Kitaev (SYK, q = 4) model.
        C1  exact diagonalisation for N = 8 ... 14 Majoranas: level-spacing
            ratio <r> (GOE / GUE / GSE depending on N mod 8) and ground-state
            energy per Majorana.
        C2  the large-N Schwinger-Dyson (saddle-point) equations solved on the
            Matsubara axis; comparison with the conformal solution and with ED.

Units: hbar = e = k_B = 1; kagome lattice constant a = 1, hopping t = 1,
H = -t sum c^dag c (scslib convention).  SYK coupling J = 1 with
<J_ijkl^2> = 3! J^2 / N^3 and {chi_i, chi_j} = delta_ij.
Run:  python3 code/labs/ch33_transport_strange_metals.py   (about 40 s)
"""
import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from scslib import lattices, greens
from scslib.plotting import savefig, plt

T0 = time.time()
rng = np.random.default_rng(33)
kag = lattices.kagome()
ACELL = abs(np.linalg.det(kag.A))          # unit-cell area (sqrt(3)/2)

# ===========================================================================
# Part A: Boltzmann conductivity of the kagome model
# ===========================================================================


def bloch_and_grad(ks, hops, nb=3):
    """H(k), dH/dkx, dH/dky in the atomic gauge (phases e^{i k.delta}).

    hops: list of (a, b, delta_cart, amplitude).  The atomic gauge makes
    dH/dk the physical velocity operator of a tight-binding model with
    point-like orbitals at the basis positions."""
    H = np.zeros((len(ks), nb, nb), complex)
    Hx = np.zeros_like(H)
    Hy = np.zeros_like(H)
    for a, b, d, amp in hops:
        ph = amp * np.exp(1j * ks @ d)
        H[:, a, b] += ph
        Hx[:, a, b] += 1j * d[0] * ph
        Hy[:, a, b] += 1j * d[1] * ph
    return H, Hx, Hy


NU = {(0, 1): 1, (1, 2): 1, (2, 0): 1, (1, 0): -1, (2, 1): -1, (0, 2): -1}


def kagome_hops(phi=0.0, t=1.0):
    """NN kagome hopping with the flux phase of Lab 31 (phi = 0: plain)."""
    return [(a, b, np.array(d), -t * np.exp(1j * phi * NU[(a, b)]))
            for a, b, R, d in kag.shells(1)[0]]


nk = 240
ks = kag.kgrid(nk, shift=True)
H, Hx, Hy = bloch_and_grad(ks, kagome_hops())
E, U = np.linalg.eigh(H)
# Hellmann-Feynman band velocities v_n = <n| dH/dk |n>
vx = np.einsum("kan,kab,kbn->kn", U.conj(), Hx, U).real
vy = np.einsum("kan,kab,kbn->kn", U.conj(), Hy, U).real
assert np.allclose(E[:200], kag.bands(ks[:200], 1.0))   # atomic gauge = scslib


def boltzmann(mu, T):
    """sigma_ab / tau and filling n (electrons per cell, both spins).

    sigma_ab = 2 tau / (Nk A_cell) sum_{n k} v_a v_b (-df/de)."""
    x = (E - mu) / T
    mdf = 1 / (4 * T * np.cosh(0.5 * np.clip(x, -200, 200)) ** 2)
    pref = 2 / (len(ks) * ACELL)
    sxx = pref * np.sum(vx ** 2 * mdf)
    syy = pref * np.sum(vy ** 2 * mdf)
    sxy = pref * np.sum(vx * vy * mdf)
    n = 2 * np.sum(greens.fermi(E - mu, 1 / T)) / len(ks)
    return sxx, syy, sxy, n


Tb = 0.02
mus = np.linspace(-4.3, 2.3, 331)
res = np.array([boltzmann(m, Tb) for m in mus])
iso = np.max(np.abs(res[:, 0] - res[:, 1])) / res[:, 0].max()
print(f"Boltzmann (constant tau, T = {Tb} t, {nk}x{nk} k): "
      f"max |sxx - syy| / max sxx = {iso:.1e}, max |sxy| = {np.abs(res[:, 2]).max():.1e}")
assert iso < 1e-2 and np.abs(res[:, 2]).max() < 1e-2 * res[:, 0].max()
print("check passed: sigma is isotropic (C6 symmetry) and diagonal up to k-grid error")

# effective mass at the band bottom (Gamma, E = -4t) from the curvature
h = 1e-3
e0 = np.linalg.eigvalsh(kag.hk(np.zeros(2), 1.0))[0]
eh = np.linalg.eigvalsh(kag.hk(np.array([h, 0.0]), 1.0))[0]
mstar = h ** 2 / (2 * (eh - e0))
print(f"band bottom E = {e0:.4f} t, m* = {mstar:.4f} (1/(t a^2))")
for mu in (-3.9, -3.8):
    sxx, _, _, n = boltzmann(mu, Tb)
    drude = n / ACELL / mstar          # n per area * tau / m*  (tau = 1)
    print(f"  mu = {mu}: n = {n:.4f}/cell, sigma/tau = {sxx:.5f}, "
          f"Drude n tau/m* = {drude:.5f}, ratio = {sxx/drude:.4f}")
assert abs(sxx / drude - 1) < 0.05
print("check passed: low-density Boltzmann conductivity = Drude n e^2 tau / m*")
# flat band: zero velocity, so it carries no Boltzmann current
iflat = np.argmin(np.abs(mus - 2.0))
print(f"at mu = 2t (flat band): sigma/tau = {res[iflat, 0]:.4f}  vs peak "
      f"{res[:, 0].max():.4f} at n = {res[np.argmax(res[:, 0]), 3]:.3f}")

# Mott-Ioffe-Regel: l = v_F tau ~ a, i.e. tau_MIR = a / <|v|>_FS
mu_m = -2.0
x = (E - mu_m) / Tb
mdf = 1 / (4 * Tb * np.cosh(0.5 * np.clip(x, -200, 200)) ** 2)
vF = np.sqrt(np.sum((vx ** 2 + vy ** 2) * mdf) / np.sum(mdf))
sxx_m = boltzmann(mu_m, Tb)[0]
tau_mir = 1.0 / vF
sig_mir = sxx_m * tau_mir          # in units of e^2/hbar per layer
d_nm = 0.9                          # interlayer spacing, typical of AV3Sb5
rho_mir = d_nm * 1e-9 / (sig_mir * 2.434e-4) * 1e8   # micro-Ohm cm
print(f"MIR at mu = {mu_m} t (lower vHs): v_F = {vF:.3f} t a, sigma_2D(l = a) = "
      f"{sig_mir:.3f} e^2/hbar  ->  rho_MIR ~ {rho_mir:.0f} micro-Ohm cm for d = {d_nm} nm")
assert 50 < rho_mir < 2000

# ===========================================================================
# Part B: intrinsic anomalous Hall conductivity of a gapped kagome model
# ===========================================================================
phi = 0.15                          # weak flux: small gaps, AHE concentrated near them
nkb = 150
ksb = kag.kgrid(nkb, shift=True)
Hb, Hbx, Hby = bloch_and_grad(ksb, kagome_hops(phi))
Eb, Ub = np.linalg.eigh(Hb)
vxm = np.einsum("kam,kab,kbn->kmn", Ub.conj(), Hbx, Ub)
vym = np.einsum("kam,kab,kbn->kmn", Ub.conj(), Hby, Ub)
dE = Eb[:, :, None] - Eb[:, None, :]
np.einsum("kii->ki", dE)[:] = np.inf
# Omega_n = -2 Im sum_{m != n} <n|vx|m><m|vy|n> / (E_n - E_m)^2   (= curl A, A = i<u|grad u>)
Om = -2 * np.imag(np.einsum("knm,kmn->kn", vxm / dE ** 2, vym))
dA = abs(np.linalg.det(kag.B)) / len(ksb)          # k-space area per point
Cn = Om.sum(0) * dA / (2 * np.pi)
print(f"\nflux kagome, phi = {phi}: Kubo Chern numbers C_n = {np.round(Cn, 4)}")


def fhs(hfun, B, n, band):
    f = np.arange(n) / n
    f1, f2 = np.meshgrid(f, f, indexing="ij")
    kk = np.stack([f1.ravel(), f2.ravel()], 1) @ B
    _, V = np.linalg.eigh(hfun(kk))
    u = V[:, :, band].reshape(n, n, -1)
    l1 = np.einsum("ija,ija->ij", u.conj(), np.roll(u, -1, 0)); l1 /= abs(l1)
    l2 = np.einsum("ija,ija->ij", u.conj(), np.roll(u, -1, 1)); l2 /= abs(l2)
    F = np.angle(l1 * np.roll(l2, -1, 0) * np.roll(l1, -1, 1).conj() * l2.conj())
    return -F.sum() / (2 * np.pi)     # same convention as Lab 31


def h_periodic(kk):
    out = np.zeros((len(kk), 3, 3), complex)
    for a, b, R, d in kag.shells(1)[0]:
        out[:, a, b] += -np.exp(1j * phi * NU[(a, b)]) * np.exp(1j * kk @ (np.array(R) @ kag.A))
    return out


Cfhs = np.array([fhs(h_periodic, kag.B, 30, n) for n in range(3)])
print(f"FHS Chern numbers                       C_n = {np.round(Cfhs, 4)}")
assert np.allclose(np.round(Cn), Cfhs, atol=1e-6) and np.all(np.abs(Cn - np.round(Cn)) < 2e-2)
print("check passed: Kubo Berry curvature integrates to the FHS Chern numbers")

# sigma_xy(mu) = (e^2/h) sum_n int d^2k/(2 pi) f_n Omega_n   (T = 0.01)
Tb2 = 0.01
mus_b = np.linspace(Eb.min() - 0.2, Eb.max() + 0.2, 400)
sxy = np.array([(greens.fermi(Eb - m, 1 / Tb2) * Om).sum() * dA / (2 * np.pi)
                for m in mus_b])
gaps = [(Eb[:, 0].max(), Eb[:, 1].min()), (Eb[:, 1].max(), Eb[:, 2].min())]
for g, (lo, hi) in enumerate(gaps):
    mid = 0.5 * (lo + hi)
    val = np.interp(mid, mus_b, sxy)
    print(f"gap {g+1}: [{lo:.3f}, {hi:.3f}] t, sigma_xy(mid-gap) = {val:+.4f} e^2/h, "
          f"sum of C below = {Cfhs[:g+1].sum():+.0f}")
    assert abs(val - Cfhs[:g + 1].sum()) < 2e-2
print("check passed: quantised AHE plateaus in the gaps")
for m in (-2.5, -2.0, -1.4, 0.0, 1.0, 1.4):
    print(f"  metallic AHE: mu = {m:+.1f} t  ->  sigma_xy = {np.interp(m, mus_b, sxy):+.4f} e^2/h")
# convert a plateau of e^2/h per layer to 3D units for d = 1.0 nm stacking
d3 = 1.0e-9
print(f"one e^2/h per layer with interlayer spacing {d3*1e9:.1f} nm = "
      f"{3.874e-5/d3/100:.0f} S/cm")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
ax[0].plot(mus, res[:, 0], "C0-", label="$\\sigma_{xx}/\\tau$")
ax0b = ax[0].twiny()
ax[0].set_xlabel("$\\mu / t$"); ax[0].set_ylabel("$\\sigma_{xx}/\\tau$  ($e^2/\\hbar^2$ units)")
for x0, lab in ((-2, "lower vHs"), (-1, "Dirac"), (0, "upper vHs"), (2, "flat")):
    ax[0].axvline(x0, color="gray", lw=0.7, ls=":")
    ax[0].text(x0 - 0.05, res[:, 0].max() * 0.04, lab, rotation=90, fontsize=8,
               ha="right", va="bottom")
ax0b.set_xlim(ax[0].get_xlim())
tick_mu = [-4, -3, -2, -1, 0, 1, 2]
ax0b.set_xticks(tick_mu)
ax0b.set_xticklabels([f"{np.interp(m, mus, res[:, 3]):.1f}" for m in tick_mu])
ax0b.set_xlabel("filling n (electrons / cell)")
ax0b.grid(False)
Om_lo = Om[:, 0].reshape(nkb, nkb)
im = ax[1].imshow(Om_lo.T, origin="lower", extent=[0, 1, 0, 1], cmap="RdBu_r")
fig.colorbar(im, ax=ax[1], label="$\\Omega_1(k)$")
ax[1].set_xlabel("$k_1$ ($b_1$)"); ax[1].set_ylabel("$k_2$ ($b_2$)")
ax[1].set_title(f"Berry curvature, lowest band, $\\phi$ = {phi}")
ax[2].plot(mus_b, sxy, "C3-")
for lo, hi in gaps:
    ax[2].axvspan(lo, hi, color="gray", alpha=0.2)
ax[2].set_xlabel("$\\mu / t$"); ax[2].set_ylabel("$\\sigma_{xy}$  ($e^2/h$)")
ax[2].set_title("intrinsic AHE (Kubo-Berry)")
savefig(fig, 33, "kagome_boltzmann_ahe")

# ===========================================================================
# Part C1: SYK exact diagonalisation
# ===========================================================================


def majoranas(N):
    """gamma_a (gamma^2 = 1) for N Majoranas on N/2 qubits by Jordan-Wigner.

    Each gamma is a signed permutation: gamma|s> = phase[s] |s ^ mask>.
    gamma_{2j} = Z_0..Z_{j-1} X_j,  gamma_{2j+1} = Z_0..Z_{j-1} Y_j."""
    nq = N // 2
    s = np.arange(2 ** nq)
    out = []
    for j in range(nq):
        zs = (-1.0) ** np.array([bin(x & ((1 << j) - 1)).count("1") for x in s])
        bit = (s >> j) & 1
        out.append((1 << j, zs.astype(complex)))                  # X_j
        out.append((1 << j, zs * np.where(bit == 0, 1j, -1j)))    # Y_j
    return out


def mult(A, B):
    """Product A B of signed permutations (mask, phase)."""
    (mA, pA), (mB, pB) = A, B
    s = np.arange(len(pA))
    return (mA ^ mB, pB * pA[s ^ mB])


def to_dense(P):
    m, p = P
    D = len(p)
    M = np.zeros((D, D), complex)
    M[np.arange(D) ^ m, np.arange(D)] = p
    return M


# algebra check for N = 8
g8 = majoranas(8)
for a in range(8):
    for b in range(8):
        ac = to_dense(mult(g8[a], g8[b])) + to_dense(mult(g8[b], g8[a]))
        assert np.allclose(ac, 2 * (a == b) * np.eye(16))
print("\ncheck passed: Jordan-Wigner Majoranas obey {gamma_a, gamma_b} = 2 delta_ab")


class SYK:
    def __init__(self, N):
        self.N = N
        g = majoranas(N)
        self.quads = list(combinations(range(N), 4))
        masks, phases = [], []
        for (i, j, k, l) in self.quads:
            m, p = mult(mult(mult(g[i], g[j]), g[k]), g[l])
            masks.append(m); phases.append(p / 4.0)   # chi = gamma / sqrt 2
        self.masks = np.array(masks)
        self.phases = np.array(phases)
        self.D = 2 ** (N // 2)
        s = np.arange(self.D)
        par = np.array([bin(x).count("1") % 2 for x in s])
        self.even, self.odd = np.where(par == 0)[0], np.where(par == 1)[0]
        assert np.all([bin(m).count("1") % 2 == 0 for m in self.masks])

    def sample(self, rng):
        J = rng.normal(0, np.sqrt(6.0 / self.N ** 3), len(self.quads))
        H = np.zeros((self.D, self.D), complex)
        s = np.arange(self.D)
        rows = s[None, :] ^ self.masks[:, None]
        np.add.at(H, (rows.ravel(), np.broadcast_to(s, rows.shape).ravel()),
                  (J[:, None] * self.phases).ravel())
        return H, J


def r_ratio(levels):
    sp_ = np.diff(levels)
    return np.minimum(sp_[1:], sp_[:-1]) / np.maximum(sp_[1:], sp_[:-1])


targets = {0: ("GOE", 0.5307), 2: ("GUE", 0.5996), 4: ("GSE", 0.6744), 6: ("GUE", 0.5996)}
nsamp = {8: 3000, 10: 1500, 12: 600, 14: 250}
E0s, Eth_ed = {}, {}
spec14 = []
print("  N  N mod 8  ensemble   <r> (ED)   <r> (RMT)   E0/N  (J)")
for N in (8, 10, 12, 14):
    syk = SYK(N)
    rs, e0 = [], []
    H, J = syk.sample(rng)
    assert np.allclose(H, H.conj().T)
    trH2 = np.trace(H @ H).real / syk.D
    assert abs(trH2 - np.sum(J ** 2) / 16) < 1e-10         # (chi chi chi chi)^2 = 1/16
    assert np.allclose(H[np.ix_(syk.even, syk.odd)], 0)     # fermion parity conserved
    for _ in range(nsamp[N]):
        H, J = syk.sample(rng)
        ev = np.linalg.eigvalsh(H[np.ix_(syk.even, syk.even)])
        eo = np.linalg.eigvalsh(H[np.ix_(syk.odd, syk.odd)])
        if N % 8 == 4:                     # Kramers-like pairs inside a sector
            assert np.allclose(ev[0::2], ev[1::2], atol=1e-9)
            ev = ev[0::2]
        rs.append(r_ratio(ev))
        e0.append(min(ev.min(), eo.min()))
        if N == 14:
            spec14.append(np.concatenate([ev, eo]))
    rm = np.concatenate(rs).mean()
    E0s[N] = (np.mean(e0) / N, np.std(e0) / N / np.sqrt(len(e0)))
    ens, rt = targets[N % 8]
    print(f" {N:2d}     {N%8}      {ens}      {rm:.4f}     {rt:.4f}    "
          f"{E0s[N][0]:+.5f}({E0s[N][1]*1e5:.0f})")
    if N >= 10:
        assert abs(rm - rt) < 0.03, f"level statistics off for N = {N}"
print("check passed: level statistics follow the N mod 8 Altland-Zirnbauer pattern")
Ns = np.array(sorted(E0s))
e0n = np.array([E0s[n][0] for n in Ns])
# The exact disorder variance of H at finite N is smaller than its large-N
# value by s_N^2 = (N-1)(N-2)(N-3)/N^3 (number of quadruples C(N,4) times
# 3!/N^3).  Energies scale like J, so divide by s_N before extrapolating.
sN = np.sqrt((Ns - 1) * (Ns - 2) * (Ns - 3) / Ns ** 3)
fit_raw = np.polyfit(1 / Ns, e0n, 1)
fit = np.polyfit(1 / Ns, e0n / sN, 1)
print(f"raw linear fit  E0/N = a + b/N:          a = {fit_raw[1]:+.4f} J")
print(f"rescaled fit (E0/N)/s_N = a + b/N:       a = {fit[1]:+.4f} J, b = {fit[0]:+.4f} J")
print(f"  (s_N = {', '.join(f'{x:.3f}' for x in sN)} for N = {[int(n) for n in Ns]})")

# thermal energy per Majorana from ED for N = 14 at beta J = 2 (for C2)
spec14 = np.array(spec14)
beta_c = 2.0
s14 = np.sqrt(13 * 12 * 11 / 14 ** 3)
w_ = np.exp(-beta_c * (spec14 - spec14.min(1, keepdims=True)))
Eth_ed = np.mean((spec14 * w_).sum(1) / w_.sum(1)) / 14

# ===========================================================================
# Part C2: large-N Schwinger-Dyson equations
# ===========================================================================


def syk_sd(beta, J=1.0, L=2 ** 15, tol=1e-10, maxit=3000):
    """Solve G(iw)^{-1} = -i w - Sigma(iw),  Sigma(tau) = J^2 G(tau)^3.

    Midpoint tau grid tau_k = (k + 1/2) beta / L; Matsubara sums by FFT with
    the free part G0 = 1/(-iw)  <->  G0(tau) = 1/2 subtracted analytically."""
    k = np.arange(L)
    n = np.fft.fftfreq(L, 1.0 / L)
    wn = (2 * n + 1) * np.pi / beta
    dt = beta / L
    ph_f = np.exp(1j * np.pi * (2 * n + 1) / (2 * L))
    ph_k = np.exp(1j * np.pi * k / L)

    def to_w(f):
        return dt * L * ph_f * np.fft.ifft(f * ph_k)

    def to_tau(g):
        return (np.exp(-1j * np.pi * k / L) * np.fft.fft(g / ph_f)).real / beta

    G0w = 1.0 / (-1j * wn)
    Gt = 0.5 * np.ones(L)
    Gw = G0w.copy()
    x = 0.5
    diff_old = np.inf
    for it in range(maxit):
        Sw = to_w(J ** 2 * Gt ** 3)
        Gw_new = 1.0 / (-1j * wn - Sw)
        diff = np.abs(Gw_new - Gw).max()
        if diff > diff_old:
            x *= 0.7
        diff_old = diff
        Gw = (1 - x) * Gw + x * Gw_new
        Gt = 0.5 + to_tau(Gw - G0w)
        if diff < tol:
            break
    tau = (k + 0.5) * dt
    E = -(J ** 2 / 4) * np.sum(Gt ** 4) * dt          # E/N = -(J^2/q) int G^q
    return tau, Gt, E, it


b_conf = (1 / (4 * np.pi)) ** 0.25                 # b^4 = 1/(4 pi J^2)
print("\nSchwinger-Dyson (large N):")
print(" beta J   G(beta/2)   conformal   ratio    E/N (SD)   iterations")
sd = {}
for beta in (2.0, 10.0, 50.0, 100.0, 200.0):
    tau, Gt, Esd, it = syk_sd(beta)
    Gmid = np.interp(beta / 2, tau, Gt)
    Gc = b_conf * np.sqrt(np.pi / beta)
    sd[beta] = (tau, Gt, Esd)
    print(f" {beta:6.1f}   {Gmid:.5f}    {Gc:.5f}    {Gmid/Gc:.4f}   {Esd:+.6f}   {it}")
assert abs(sd[2.0][1][0] - 0.5) < 1e-2, "G(0+) must be 1/2"
assert abs(np.interp(100, sd[200.0][0], sd[200.0][1]) / (b_conf * np.sqrt(np.pi / 200)) - 1) < 0.1
print("check passed: G(tau) approaches the conformal solution at large beta J")
E2_eff = syk_sd(2.0, J=s14)[2]
print(f"beta J = 2: E/N from SD = {sd[2.0][2]:+.5f};  SD with J_eff = s_14 J: "
      f"{E2_eff:+.5f};  ED (N = 14, avg) = {Eth_ed:+.5f}")
assert abs(E2_eff - Eth_ed) / abs(Eth_ed) < 0.10
print("check passed: SD with the finite-N variance matches ED at beta J = 2")
# low-T extrapolation E(T) = E0 + c T^2 using beta = 100, 200
E100, E200 = sd[100.0][2], sd[200.0][2]
E0_sd = (4 * E200 - E100) / 3
print(f"SD ground-state energy (T^2 extrapolation from beta J = 100, 200): "
      f"E0/N = {E0_sd:+.5f} J;  rescaled ED extrapolation a = {fit[1]:+.5f} J")
assert abs(E0_sd - fit[1]) / abs(E0_sd) < 0.15
print("check passed: rescaled small-N ED extrapolates to within 15% of the large-N E0")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(1 / Ns, e0n, "o", label="ED $E_0/N$")
ax[0].plot(1 / Ns, e0n / sN, "s", label="ED $E_0/(N s_N)$")
xx = np.linspace(0, 0.13, 10)
ax[0].plot(xx, np.polyval(fit, xx), "--", label="linear fit in 1/N")
ax[0].axhline(E0_sd, color="k", lw=0.8, label="Schwinger-Dyson, large N")
ax[0].set_xlabel("1/N"); ax[0].set_ylabel("$E_0/N$  (J)")
ax[0].legend(fontsize=9); ax[0].set_title("SYK ground-state energy")
rr = np.linspace(0, 1, 200)
for nm, (bb, cc) in {"GOE": (1, 27 / 8), "GUE": (2, 81 * np.sqrt(3) / (4 * np.pi)),
                     "GSE": (4, 729 * np.sqrt(3) / (4 * np.pi))}.items():
    P = cc * (rr + rr ** 2) ** bb / (1 + rr + rr ** 2) ** (1 + 1.5 * bb)
    ax[1].plot(rr, 2 * P, label=f"{nm} (surmise)")
syk = SYK(12)
rs12 = []
for _ in range(400):
    H, _ = syk.sample(rng)
    ev = np.linalg.eigvalsh(H[np.ix_(syk.even, syk.even)])[0::2]
    rs12.append(r_ratio(ev))
syk = SYK(14)
rs14 = []
for _ in range(200):
    H, _ = syk.sample(rng)
    rs14.append(r_ratio(np.linalg.eigvalsh(H[np.ix_(syk.even, syk.even)])))
ax[1].hist(np.concatenate(rs12), bins=25, range=(0, 1), density=True, histtype="step",
           lw=2, label="ED N = 12")
ax[1].hist(np.concatenate(rs14), bins=25, range=(0, 1), density=True, histtype="step",
           lw=2, label="ED N = 14")
ax[1].set_xlabel("r"); ax[1].set_ylabel("P(r)"); ax[1].legend(fontsize=8)
ax[1].set_title("level-spacing ratios")
for beta in (10.0, 50.0, 200.0):
    tau, Gt, _ = sd[beta]
    ax[2].plot(tau / beta, Gt, label=f"SD, $\\beta J$ = {beta:g}")
    th = tau / beta
    ax[2].plot(th, b_conf * np.sqrt(np.pi / (beta * np.sin(np.pi * th))), "k:", lw=0.8)
ax[2].set_xlabel("$\\tau/\\beta$"); ax[2].set_ylabel("$G(\\tau)$")
ax[2].set_yscale("log"); ax[2].legend(fontsize=9)
ax[2].set_title("SD solution vs conformal (dotted)")
savefig(fig, 33, "syk_ed_sd")

print(f"\nall checks passed; runtime {time.time()-T0:.1f} s")
