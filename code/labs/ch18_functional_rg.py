"""Lab 18 -- Functional renormalisation group: two-patch parquet RG and N-patch fRG.

Run from the repository root:

    python3 code/labs/ch18_functional_rg.py

What the script does
--------------------
A. The one-loop flow of the antisymmetrised four-point vertex
       dGamma(1'2';12) = -1/2 sum_34 Gamma(1'2';34) dPi_pp(3,4) Gamma(34;12)
                         + sum_34 Gamma(1'4;13) dPi_ph(3,4) Gamma(32';42)
                         - sum_34 Gamma(2'4;13) dPi_ph(3,4) Gamma(31';42)
   with Pi_pp(3,4) = (1 - f3 - f4)/(e3 + e4) >= 0 and
        Pi_ph(3,4) = (f3 - f4)/(e3 - e4)     <= 0,
   implemented for generic (patch, spin) states.  Checks: antisymmetry, SU(2)
   form, agreement with the SU(2)-reduced flow (Eq. (18.10) of the chapter), and
   the exact Cooper-ladder limit.
B. Two-patch (saddle points (pi,0), (0,pi)) model of the square lattice at van
   Hove filling.  The flow equations for g1..g4 are DERIVED numerically from A
   by fitting the quadratic coefficients, printed, and compared with the
   literature form of Furukawa, Rice and Salmhofer (1998).  The ODEs are
   integrated for perfect nesting (antiferromagnet) and for nesting cut off
   at a scale y_n (d-wave superconductivity).
C. N-patch temperature-flow fRG (static, one loop, no self-energy) for the
   square-lattice Hubbard model: t' = 0 at half filling (AF) and a t' < 0
   case near the van Hove filling; eigen-analysis of the pairing and magnetic
   channels at the end of the flow.
D. Kagome check: initial three-patch couplings g1..g4 projected from on-site U
   and nearest-neighbour V at the p-type and m-type van Hove fillings
   (sublattice interference).

Conventions: hbar = k_B = 1, t = 1.  V(k1,k2,k3) is the amplitude of
c^dag_{k3 s} c^dag_{k4 s'} c_{k2 s'} c_{k1 s} in H_int = (1/2N) sum V ...
"""
import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.integrate import solve_ivp
from scslib import lattices, fock, greens  # noqa: F401
from scslib.plotting import savefig, bandplot, plt

T0 = time.time()
rng = np.random.default_rng(18)


def check(cond, msg):
    assert cond, "CHECK FAILED: " + msg
    print("  check passed:", msg)


def fermi(e, T):
    return 0.5 * (1.0 - np.tanh(0.5 * np.asarray(e) / T))


# =============================================================================
# A. Generic antisymmetrised one-loop flow on (patch, spin) states
# =============================================================================
print("=" * 72)
print("A. Generic one-loop flow for the antisymmetrised vertex")
print("=" * 72)
NP = 2                                    # patches A = 0 (pi,0), B = 1 (0,pi); momenta in Z2
STATES = [(P, s) for P in range(NP) for s in range(2)]   # index = 2P + s
NS = len(STATES)


def conserve(P1, P2, P3, P4):
    return (P1 + P2 - P3 - P4) % 2 == 0


def gamma_from_V(Vf):
    """Antisymmetrised Gamma(1'2';12) = V(k1,k2,k1') d(s1's1)d(s2's2)
                                      - V(k2,k1,k1') d(s1's2)d(s2's1)."""
    G = np.zeros((NS,) * 4)
    for i1p, i2p, i1, i2 in product(range(NS), repeat=4):
        (P1p, s1p), (P2p, s2p), (P1, s1), (P2, s2) = (STATES[i] for i in (i1p, i2p, i1, i2))
        if not conserve(P1, P2, P1p, P2p):
            continue
        val = 0.0
        if s1p == s1 and s2p == s2:
            val += Vf(P1, P2, P1p)
        if s1p == s2 and s2p == s1:
            val -= Vf(P2, P1, P1p)
        G[i1p, i2p, i1, i2] = val
    return G


def V_two_patch(g):
    g1, g2, g3, g4 = g

    def Vf(P1, P2, P3):
        P4 = (P1 + P2 - P3) % 2
        if P1 == P2 == P3:
            return g4
        if P1 == P2 and P3 != P1:
            return g3
        if P1 != P2 and P3 == P1:
            return g2
        if P1 != P2 and P3 == P2:
            return g1
        raise ValueError
    return Vf


def bubbles_2patch(d):
    """dPi/dy for the pair (3,4) as a function of their patches:
       pp: same patch -> total momentum 0 (d0); different -> Q (d3)
       ph: same patch -> transfer 0 (d2);       different -> Q (d1)
    Pi_pp grows (>0), Pi_ph = -chi decreases, so dPi_ph/dy = -d."""
    d0, d1, d2, d3 = d
    Lpp = np.zeros((NS, NS)); Lph = np.zeros((NS, NS))
    for i3, i4 in product(range(NS), repeat=2):
        same = STATES[i3][0] == STATES[i4][0]
        Lpp[i3, i4] = d0 if same else d3
        Lph[i3, i4] = -(d2 if same else d1)
    return Lpp, Lph


def rhs_generic(G, Lpp, Lph):
    """One-loop RHS (indices 1'2';12 -> a b ; c d)."""
    pp = -0.5 * np.einsum("abxy,xy,xycd->abcd", G, Lpp, G)
    # direct ph: Gamma(1'4;13) Lph(3,4) Gamma(3 2';4 2)
    d_ = np.einsum("aycx,xy,xbyd->abcd", G, Lph, G)
    # crossed: - Gamma(2'4;13) Lph(3,4) Gamma(3 1';4 2)
    c_ = -np.einsum("bycx,xy,xayd->abcd", G, Lph, G)
    return pp + d_ + c_


def extract_g(G):
    """g_i = Gamma(k3 up, k4 dn; k1 up, k2 dn) = V(k1, k2, k3)."""
    idx = lambda P, s: 2 * P + s
    g4 = G[idx(0, 0), idx(0, 1), idx(0, 0), idx(0, 1)]
    g3 = G[idx(1, 0), idx(1, 1), idx(0, 0), idx(0, 1)]
    g2 = G[idx(0, 0), idx(1, 1), idx(0, 0), idx(1, 1)]
    g1 = G[idx(1, 0), idx(0, 1), idx(0, 0), idx(1, 1)]
    return np.array([g1, g2, g3, g4])


# --- checks of the generic flow
gr = rng.normal(size=4)
G0 = gamma_from_V(V_two_patch(gr))
dr = rng.uniform(0.2, 1.0, 4)
R = rhs_generic(G0, *bubbles_2patch(dr))
check(np.allclose(R, -R.transpose(1, 0, 2, 3)) and np.allclose(R, -R.transpose(0, 1, 3, 2)),
      "RHS antisymmetric in (1'2') and in (12)")
gR = extract_g(R)
check(np.allclose(R, gamma_from_V(V_two_patch(gR))), "RHS keeps the SU(2) form (fully fixed by g1..g4)")


# SU(2)-reduced flow (chapter, Eq. (18.10)) on the 2-patch model, for comparison
def rhs_su2_2patch(g, d):
    Vf = V_two_patch(g)
    d0, d1, d2, d3 = d
    Lpp = lambda a, b: d0 if a == b else d3
    Lph = lambda a, b: -(d2 if a == b else d1)
    out = np.zeros(4)
    labels = [(0, 1, 1), (0, 1, 0), (0, 0, 1), (0, 0, 0)]   # (k1,k2,k3) for g1, g2, g3, g4
    for n, (k1, k2, k3) in enumerate(labels):
        k4 = (k1 + k2 - k3) % 2
        tot = 0.0
        for p in range(2):
            pp_ = (k1 + k2 - p) % 2
            tot += -Lpp(p, pp_) * Vf(k1, k2, p) * Vf(p, pp_, k3)
            p4 = (p + k1 - k3) % 2
            tot += Lph(p, p4) * (2 * Vf(k1, p, k3) * Vf(p4, k2, p) - Vf(p, k1, k3) * Vf(p4, k2, p)
                                 - Vf(k1, p, k3) * Vf(k2, p4, p))
            p4c = (p + k3 - k2) % 2
            tot += -Lph(p, p4c) * Vf(k1, p, p4c) * Vf(k2, p4c, p)
        out[n] = tot
    return out


check(np.allclose(rhs_su2_2patch(gr, dr), gR), "SU(2)-reduced flow equations = generic antisymmetrised flow")

# =============================================================================
# B. Two-patch parquet RG: derive the equations, integrate them
# =============================================================================
print("=" * 72)
print("B. Two-patch RG for the square lattice at van Hove filling")
print("=" * 72)


def rhs_g(g, d):
    return extract_g(rhs_generic(gamma_from_V(V_two_patch(g)), *bubbles_2patch(d)))


# fit dg_i/dy = sum_c d_c sum_{j<=k} C[c, i, j, k] g_j g_k
names = ["g1", "g2", "g3", "g4"]
C = np.zeros((4, 4, 4, 4))
for c in range(4):
    dvec = np.zeros(4); dvec[c] = 1.0
    for j in range(4):
        ej = np.zeros(4); ej[j] = 1
        C[c, :, j, j] = rhs_g(ej, dvec)
    for j in range(4):
        for k in range(j + 1, 4):
            ejk = np.zeros(4); ejk[j] = ejk[k] = 1
            C[c, :, j, k] = rhs_g(ejk, dvec) - C[c, :, j, j] - C[c, :, k, k]
# verify the quadratic form reproduces random points
gt = rng.normal(size=4); dt = rng.uniform(0, 1, 4)
pred = np.einsum("c,cijk,j,k->i", dt, C, gt, gt)
check(np.allclose(pred, rhs_g(gt, dt)), "flow is an exact quadratic form in g with coefficients C[c,i,j,k]")


def fmt_eq(i):
    terms = []
    for c in range(4):
        mono = []
        for j in range(4):
            for k in range(j, 4):
                v = C[c, i, j, k]
                if abs(v) > 1e-12:
                    m = names[j] + ("^2" if j == k else " " + names[k])
                    mono.append(f"{v:+g} {m}")
        if mono:
            terms.append(f"d{c}[" + " ".join(mono) + "]")
    return f"  d{names[i]}/dy = " + "  ".join(terms)


print("  Derived two-patch flow equations (d0: pp at 0, d1: ph at Q, d2: ph at 0, d3: pp at Q):")
for i in range(4):
    print(fmt_eq(i))


def rhs_frs(g, d):
    """Literature form (Furukawa, Rice, Salmhofer, PRL 81, 3195 (1998))."""
    g1, g2, g3, g4 = g
    d0, d1, d2, d3 = d
    return np.array([
        2 * d1 * g1 * (g2 - g1) + 2 * d2 * g1 * g4 - 2 * d3 * g1 * g2,
        d1 * (g2 ** 2 + g3 ** 2) + 2 * d2 * (g1 - g2) * g4 - d3 * (g1 ** 2 + g2 ** 2),
        -2 * d0 * g3 * g4 + 2 * d1 * g3 * (2 * g2 - g1),
        -d0 * (g3 ** 2 + g4 ** 2) + d2 * (g1 ** 2 + 2 * g1 * g2 - 2 * g2 ** 2 + g4 ** 2)])


mism = []
for c in range(4):
    dvec = np.zeros(4); dvec[c] = 1.0
    for trial in range(5):
        gg = rng.normal(size=4)
        if not np.allclose(rhs_frs(gg, dvec), rhs_g(gg, dvec), atol=1e-12):
            mism.append(c)
            break
print("  comparison with the literature form: channels that agree:",
      [f"d{c}" for c in range(4) if c not in mism], " differ:", [f"d{c}" for c in mism])
check(0 not in mism and 1 not in mism,
      "leading log^2 terms (d0: Cooper, d1: nesting) agree with Furukawa-Rice-Salmhofer")
check(np.allclose(rhs_g(np.array([0.3, -0.2, 0.5, 0.7]), [1, 0, 0, 0])[[0, 1]], 0),
      "pure Cooper channel does not renormalise g1, g2 (pairs with total momentum Q need d3)")

# exact Cooper ladder: g4 +- g3 obey dx/dy = -x^2 -> x(y) = x0/(1 + x0 y)
sol = solve_ivp(lambda y, g: rhs_g(g, [1, 0, 0, 0]), (0, 3.0), [0.0, 0.0, 0.4, 0.1],
                rtol=1e-10, atol=1e-12)
gfin = sol.y[:, -1]
for sgn, x0 in [(+1, 0.5), (-1, -0.3)]:
    x = gfin[3] + sgn * gfin[2]
    check(abs(x - x0 / (1 + x0 * 3.0)) < 1e-7, f"Cooper ladder exact: g4 {'+' if sgn > 0 else '-'} g3")


def channels(g):
    """Effective couplings in the ordering channels (positive and growing =
    instability for AF/FM-like spin channels; negative and growing for the
    others).  Derived in Section 18.6 from the mean-field decoupling."""
    g1, g2, g3, g4 = g
    return {"AF (SDW)": g2 + g3, "spin current": g2 - g3,
            "CDW": -(2 * g1 - g2 + g3), "d-density wave": -(2 * g1 - g2 - g3),
            "d-wave SC": -(g4 - g3), "s-wave SC": -(g4 + g3),
            "FM": g1 + g4}


def flow_2patch(g0, dfun, ymax=50.0, gmax=30.0):
    ev = lambda y, g: np.max(np.abs(g)) - gmax
    ev.terminal = True
    return solve_ivp(lambda y, g: rhs_g(g, dfun(y)), (0, ymax), g0, events=ev,
                     rtol=1e-8, atol=1e-10, dense_output=True, max_step=0.05)


U0 = 0.25                                         # dimensionless coupling N(0)U
g_init = np.array([U0] * 4)
cases = {
    "perfect nesting": lambda y: [1.0, 1.0, 0.5 / np.sqrt(1 + y), 0.5 / np.sqrt(1 + y)],
    "nesting cut at y_n = 1": lambda y: [1.0, 1.0 if y < 1 else np.sqrt(1 / y),
                                         0.5 / np.sqrt(1 + y), 0.5 / np.sqrt(1 + y)],
}
flows = {}
for name, dfun in cases.items():
    s_ = flow_2patch(g_init, dfun)
    yc = s_.t[-1]
    ch = channels(s_.y[:, -1])
    lead = max(ch, key=ch.get)
    flows[name] = (s_, lead, yc)
    print(f"  {name}: divergence at y_c = {yc:.3f};  Lambda_c/Lambda_0 = exp(-sqrt(y_c)) ="
          f" {np.exp(-np.sqrt(yc)):.3f};  leading channel: {lead}")
    print("     final channel couplings: " + ", ".join(f"{k} {v:+.1f}" for k, v in ch.items()))
check(flows["perfect nesting"][1] == "AF (SDW)", "perfect nesting: antiferromagnetism wins")
check(flows["nesting cut at y_n = 1"][1] == "d-wave SC", "nesting cut off: d-wave superconductivity wins")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a_, (name, (s_, lead, yc)) in zip(ax, flows.items()):
    yy = np.linspace(0, yc, 300)
    gy = s_.sol(yy)
    for i in range(4):
        a_.plot(yy, gy[i], label=names[i])
    a_.set_ylim(-12, 12); a_.set_xlabel(r"$y=\ln^2(\Lambda_0/\Lambda)$")
    a_.set_title(f"{name}: {lead}", fontsize=10); a_.legend(fontsize=8)
savefig(fig, 18, "two_patch_flow")

# =============================================================================
# C. N-patch temperature-flow fRG for the square-lattice Hubbard model
# =============================================================================
print("=" * 72)
print("C. N-patch temperature-flow fRG, square-lattice Hubbard model")
print("=" * 72)


class NPatchFRG:
    """Static one-loop temperature-flow fRG, SU(2) form, N angular patches.

    dV/dT = tau_pp + tau_d + tau_cr  with the bubbles' T derivatives summed
    over a fine k grid that is binned into patches (see chapter, Eqs. (18.10) and (18.13))."""

    def __init__(self, N, tp, mu, nfine=40):
        self.N, self.tp, self.mu = N, tp, mu
        f = (np.arange(nfine) + 0.5) / nfine * 2 * np.pi - np.pi
        PX, PY = np.meshgrid(f, f, indexing="ij")
        self.p = np.column_stack([PX.ravel(), PY.ravel()])
        self.kp = np.array([self.fs_point(2 * np.pi * i / N) for i in range(N)])
        self.patch_p = self.patch_of(self.p)
        self.ep = self.eps(self.p)
        # transfers: pp total momenta K_ij = k_i + k_j, ph transfers q_ij = k_j - k_i
        Kmat = self.kp[:, None, :] + self.kp[None, :, :]
        Qmat = self.kp[None, :, :] - self.kp[:, None, :]
        self.e_pp = self.eps(Kmat[:, :, None, :] - self.p[None, None])         # e(K - p)
        self.P_pp = self.patch_of(Kmat[:, :, None, :] - self.p[None, None])
        self.e_d = self.eps(self.p[None, None] - Qmat[:, :, None, :])          # e(p - q), q = k3 - k1
        self.P_d = self.patch_of(self.p[None, None] - Qmat[:, :, None, :])
        self.e_c = self.eps(self.p[None, None] + Qmat[:, :, None, :])          # e(p + q'), q' = k3 - k2
        self.P_c = self.patch_of(self.p[None, None] + Qmat[:, :, None, :])
        self.ipair = np.arange(N * N)[:, None]
        self.neg = np.array([self.patch_of(-self.kp[i:i + 1])[0] for i in range(N)])
        self.plusQ = np.array([self.patch_of(self.kp[i:i + 1] + np.pi)[0] for i in range(N)])

    def eps(self, k):
        return (-2 * (np.cos(k[..., 0]) + np.cos(k[..., 1]))
                - 4 * self.tp * np.cos(k[..., 0]) * np.cos(k[..., 1]) - self.mu)

    def fs_point(self, th):
        c, s = np.cos(th), np.sin(th)
        rmax = np.pi / max(abs(c), abs(s))
        lo, hi = 1e-6, rmax
        f = lambda r: self.eps(np.array([r * c, r * s]))
        if f(hi) < 0:              # no crossing: take the zone boundary
            return np.array([hi * c, hi * s])
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            (lo, hi) = (mid, hi) if f(mid) < 0 else (lo, mid)
        return np.array([hi * c, hi * s])

    def patch_of(self, k):
        k = np.mod(k + np.pi, 2 * np.pi) - np.pi
        th = np.arctan2(k[..., 1], k[..., 0])
        return np.mod(np.rint(th / (2 * np.pi / self.N)).astype(int), self.N)

    @staticmethod
    def dfdT(e, T):
        f = fermi(e, T)
        return e / T ** 2 * f * (1 - f)

    def dPi(self, T):
        """T derivatives of the bubbles, binned: L[i, j, a, b] (N^4) for pp, d, cr."""
        N, Np = self.N, len(self.p)
        e1 = self.ep[None, None, :]
        df1 = self.dfdT(e1, T)
        out = []
        for kind, e2, P2 in (("pp", self.e_pp, self.P_pp), ("ph", self.e_d, self.P_d),
                             ("ph", self.e_c, self.P_c)):
            df2 = self.dfdT(e2, T)
            if kind == "pp":
                den = e1 + e2
                with np.errstate(divide="ignore", invalid="ignore"):
                    val = -(df1 + df2) / den
            else:
                den = e1 - e2
                with np.errstate(divide="ignore", invalid="ignore"):
                    val = (df1 - df2) / den
            # degenerate limit: d/dT of f(1-f)/T  (sign: +for pp, -for ph)
            f = fermi(e1, T)
            lim = (e1 / T ** 3 * f * (1 - f) * (1 - 2 * f) - f * (1 - f) / T ** 2)
            lim = np.broadcast_to(lim, den.shape)
            val = np.where(np.abs(den) < 1e-8, lim if kind == "pp" else -lim, val)
            flat = (self.ipair * N * N + (self.patch_p[None, :] * N + P2.reshape(N * N, Np)))
            L = np.bincount(flat.ravel(), weights=val.reshape(N * N, Np).ravel(),
                            minlength=N ** 4) / Np
            out.append(L.reshape(N, N, N, N))
        return out

    def rhs(self, V, T):
        Lpp, Ld, Lc = self.dPi(T)
        t_pp = -np.einsum("ijab,ija,abk->ijk", Lpp, V, V, optimize=True)
        # tau_d: L indexed by (i1, i3); q = k3 - k1
        t_d = (2 * np.einsum("ikab,iak,bja->ijk", Ld, V, V, optimize=True)
               - np.einsum("ikab,aik,bja->ijk", Ld, V, V, optimize=True)
               - np.einsum("ikab,iak,jba->ijk", Ld, V, V, optimize=True))
        # tau_cr: L indexed by (i2, i3); q' = k3 - k2
        t_c = -np.einsum("jkab,iab,jba->ijk", Lc, V, V, optimize=True)
        return t_pp + t_d + t_c

    def flow(self, U, T_start=5.0, T_end=1e-3, vmax=25.0, step=0.04):
        V = np.full((self.N,) * 3, float(U))
        T = T_start
        hist = []
        while T > T_end:
            dT = -step * T
            k1 = self.rhs(V, T)
            k2 = self.rhs(V + 0.5 * dT * k1, T + 0.5 * dT)
            V = V + dT * k2
            T = T + dT
            hist.append((T, np.abs(V).max()))
            if np.abs(V).max() > vmax:
                break
        return V, T, np.array(hist)

    def analyse(self, V, U):
        """Channel eigenvalues of the GENERATED vertex V - U (the bare Hubbard
        vertex is momentum independent), divided by N (each patch carries a
        fraction 1/N of the Fermi surface).  Larger = more singular."""
        N = self.N
        V = (V - U) / N
        # pairing: P[i, j] = V(k_i, -k_i, k_j)
        P = np.array([[V[i, self.neg[i], j] for j in range(N)] for i in range(N)])
        P = 0.5 * (P + P.T)
        wp, vp = np.linalg.eigh(P)
        # magnetic: M_q[i, j] = V(k_i, k_j, k_j - q), q = Q (AF) and q = 0 (FM)
        MQ = np.array([[V[i, j, self.plusQ[j]] for j in range(N)] for i in range(N)])
        M0 = np.array([[V[i, j, j] for j in range(N)] for i in range(N)])
        wQ = np.linalg.eigvalsh(0.5 * (MQ + MQ.T)); w0 = np.linalg.eigvalsh(0.5 * (M0 + M0.T))
        # charge at Q: C[i, j] = 2 V(k_i, k_j, k_i + Q) - V(k_i, k_j, k_j - Q)
        CQ = np.array([[2 * V[i, j, self.plusQ[i]] - V[i, j, self.plusQ[j]] for j in range(N)]
                       for i in range(N)])
        wC = np.linalg.eigvalsh(0.5 * (CQ + CQ.T))
        dform = np.cos(self.kp[:, 0]) - np.cos(self.kp[:, 1])
        dform /= np.linalg.norm(dform)
        ovl = abs(vp[:, 0] @ dform)
        ch = {"pairing": -wp[0], "AF": wQ[-1], "FM": w0[-1], "CDW(Q)": -wC[0]}
        return ch, ovl, vp[:, 0]


runs = {}
CASES = {"t'=0, mu=0 (half filling)": (0.0, 0.0, 2.0),
         "t'=-0.25t, mu=-0.8t": (-0.25, -0.8, 3.0),
         "t'=-0.25t, mu=-1.1t": (-0.25, -1.1, 2.5)}
for label, (tp, mu, U) in CASES.items():
    t1 = time.time()
    fr = NPatchFRG(16, tp, mu, nfine=32)
    Vf, Tc, hist = fr.flow(U, step=0.06)
    ch, ovl, vec = fr.analyse(Vf, U)
    lead = max(ch, key=ch.get)
    runs[label] = (fr, Vf, Tc, hist, ch, ovl, vec, lead)
    print(f"  {label}, U = {U}t: max|V| > 25t at T_c ~ {Tc:.4f} t  [{time.time() - t1:.1f} s]")
    print("     channel eigenvalues of (V - U)/N: " + ", ".join(f"{k} {v:+.2f}" for k, v in ch.items())
          + f"\n     leading: {lead};  overlap of pairing eigenvector with cos kx - cos ky = {ovl:.3f}")

L1, L2, L3 = list(CASES)
frA = runs[L1][0]
check(np.allclose(frA.kp[0], [np.pi, 0]) and np.allclose(frA.kp[4], [0, np.pi], atol=1e-6),
      "patch centres include the saddle points (pi,0), (0,pi)")
check(runs[L1][7] == "AF", "t' = 0, half filling: antiferromagnetic instability")
check(runs[L2][7] == "pairing" and runs[L2][5] > 0.85,
      "t' = -0.25t, mu = -0.8t: pairing instability with d_{x^2-y^2} form factor")
check(runs[L3][7] == "FM", "t' = -0.25t, mu = -1.1t (just below the vHs): ferromagnetic tendency")
check(runs[L2][2] < runs[L1][2], "frustrated nesting: lower instability scale than perfect nesting")

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for label, r_ in runs.items():
    h = r_[3]
    ax[0].semilogx(h[:, 0], h[:, 1], label=label)
ax[0].invert_xaxis(); ax[0].set_xlabel("T / t"); ax[0].set_ylabel(r"max$|V|$ / t")
ax[0].legend(fontsize=8); ax[0].set_title("N = 16 patch flow")
for a_, (label, r_) in zip(ax[1:], [(L1, runs[L1]), (L2, runs[L2])]):
    fr, Vf = r_[0], r_[1]
    im = a_.imshow(Vf[:, :, 0], origin="lower", cmap="RdBu_r",
                   vmin=-np.abs(Vf[:, :, 0]).max(), vmax=np.abs(Vf[:, :, 0]).max())
    a_.set_xlabel("patch of $k_2$"); a_.set_ylabel("patch of $k_1$")
    a_.set_title(f"V(k1, k2, k3 = patch 0): {label}\nleading: {r_[7]}", fontsize=9)
    plt.colorbar(im, ax=a_, shrink=0.8)
savefig(fig, 18, "npatch_flow")

fig, ax = plt.subplots(figsize=(5, 4))
th = 360 * np.arange(16) / 16
for label, r_ in [(L1, runs[L1]), (L2, runs[L2])]:
    df_ = np.cos(r_[0].kp[:, 0]) - np.cos(r_[0].kp[:, 1])
    df_ /= np.linalg.norm(df_)
    sgn = np.sign(r_[6] @ df_) or 1.0
    l_, = ax.plot(th, sgn * r_[6], "o-", label=label + " (eigenvector)")
    ax.plot(th, df_, "--", color=l_.get_color(), lw=1, label=r"$\cos k_x-\cos k_y$ on its patches")
ax.set_xlabel("patch angle (deg)"); ax.set_ylabel("leading pairing eigenvector")
ax.legend(fontsize=7)
savefig(fig, 18, "pairing_form_factor")

# =============================================================================
# D. Kagome check: initial three-patch couplings from U and V
# =============================================================================
print("=" * 72)
print("D. Kagome: projected three-patch couplings at the two van Hove fillings")
print("=" * 72)
kag = lattices.kagome()
Ms = [np.array([np.pi, np.pi / np.sqrt(3)]), np.array([0.0, 2 * np.pi / np.sqrt(3)]),
      np.array([-np.pi, np.pi / np.sqrt(3)])]


def Wq(q, U, V):
    W = U * np.eye(3, dtype=complex)
    for a, b, Rv, d in kag.shells(1)[0]:
        W[a, b] += V * np.exp(-1j * q @ d)
    return W


def patch_couplings(band, U, V):
    """V(k1,k2,k3) = sum_ab W_ab(k1-k3) conj(u_a(k3)) u_a(k1) conj(u_b(k4)) u_b(k2)
    for k's at the three M points; u(k + G) = exp(-i G.r) u(k) (atomic gauge)."""
    us = [np.linalg.eigh(kag.hk(M))[1][:, band] for M in Ms]
    Binv = np.linalg.inv(kag.B)

    def u_of(k):
        for j, M in enumerate(Ms):
            n = (k - M) @ Binv
            if np.allclose(n, np.rint(n), atol=1e-9):
                G = k - M
                return np.exp(-1j * kag.basis @ G) * us[j]
        raise ValueError("not a patch momentum")

    def Vk(i1, i2, i3):
        k1, k2, k3 = Ms[i1], Ms[i2], Ms[i3]
        k4 = k1 + k2 - k3
        u1, u2, u3, u4 = us[i1], us[i2], us[i3], u_of(k4)
        W = Wq(k1 - k3, U, V)
        return np.real(np.einsum("a,a,b,b,ab->", u3.conj(), u1, u4.conj(), u2, W))
    return {"g4 (intra)": Vk(0, 0, 0), "g3 (pair hop)": Vk(0, 0, 1),
            "g2 (forward)": Vk(0, 1, 0), "g1 (exchange)": Vk(0, 1, 1)}


for (band, name) in [(1, "p-type (E = 0)"), (0, "m-type (E = -2t)")]:
    for (U, V) in [(1.0, 0.0), (0.0, 1.0)]:
        gc = patch_couplings(band, U, V)
        print(f"  {name:17s} U = {U}, V = {V}: " + ", ".join(f"{k} {v:+.3f}" for k, v in gc.items()))
gp_U = patch_couplings(1, 1.0, 0.0)
check(abs(gp_U["g4 (intra)"] - 1) < 1e-9 and max(abs(gp_U[k]) for k in
      ["g3 (pair hop)", "g2 (forward)", "g1 (exchange)"]) < 1e-9,
      "p-type: on-site U gives ONLY the intra-patch coupling (sublattice interference)")
gm_U = patch_couplings(0, 1.0, 0.0)
check(abs(gm_U["g4 (intra)"] - 0.5) < 1e-9 and abs(gm_U["g2 (forward)"] - 0.25) < 1e-9,
      "m-type: on-site U gives g4 = U/2 and inter-patch couplings U/4")
gp_V = patch_couplings(1, 0.0, 1.0)
check(abs(gp_V["g2 (forward)"]) > 0.1 or abs(gp_V["g1 (exchange)"]) > 0.1,
      "p-type: NN V generates the inter-patch couplings")

print(f"\nLab 18 finished in {time.time() - T0:.1f} s")
