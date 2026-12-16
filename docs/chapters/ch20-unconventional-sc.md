# Chapter 20 — Unconventional superconductivity

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch20-unconventional-sc/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch20-unconventional-sc/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Rederive BCS theory with a general pairing interaction $V_{\mathbf k\mathbf k'}$, in both the Bogoliubov and the Gor'kov (Nambu Green's function) languages, and reduce it to the linearised gap equation — an eigenvalue problem on the Fermi surface whose largest eigenvalue sets $T_c$.
    - Classify gap functions by the irreducible representations of $C_{4v}$, $C_{6v}$ and $D_{6h}$, build lattice harmonics with the projection operator, and use Pauli's principle to pair spin and parity.
    - Derive the spin-fluctuation (Berk–Schrieffer / Scalapino) pairing interaction from the Hubbard model and show why antiferromagnetic fluctuations give $d_{x^2-y^2}$ on the square lattice; understand the Kohn–Luttinger theorem.
    - Treat two-component order parameters on hexagonal lattices: why $E_2$ pairing is degenerate, and why weak coupling picks the chiral $d+id$ state that gaps the whole Fermi surface; relate the chirality to topology.
    - Know the menagerie: pair-density waves, odd-parity and spin-triplet pairing, topological superconductivity, and the (unsettled) pairing problem in kagome metals.
    - Solve the linearised gap equation with an RPA interaction numerically on the square and triangular lattices and check every symmetry statement with asserts.

**Prerequisites:** Chapters [3](ch03-greens-functions.md), [4](ch04-linear-response.md), [6](ch06-hubbard-model.md), [17](ch17-rpa-instabilities.md); [Appendix B](../appendices/b-symmetry.md) for group theory · **Lab:** `code/labs/ch20_unconventional_sc.py` · **Test beds:** square lattice (cuprate CuO2 planes), triangular lattice, kagome AV3Sb5, Sr2RuO4, UTe2, Fe-based superconductors

Conventions: $\hbar = k_B = 1$; $\xi_{\mathbf k} = \varepsilon_{\mathbf k}-\mu$; Matsubara frequencies $\omega_n = (2n+1)\pi T$; $\chi_0$ is the static Lindhard function per spin of Eq. (19.1), positive.

## 20.1 BCS theory with a general interaction

### 20.1.1 Mean-field (Bogoliubov) form

Start from the reduced pairing Hamiltonian, keeping only zero-momentum pairs:

$$
H = \sum_{\mathbf k\sigma}\xi_{\mathbf k}c^\dagger_{\mathbf k\sigma}c_{\mathbf k\sigma} + \frac1N\sum_{\mathbf k\mathbf k'}V_{\mathbf k\mathbf k'}\,c^\dagger_{\mathbf k\uparrow}c^\dagger_{-\mathbf k\downarrow}c_{-\mathbf k'\downarrow}c_{\mathbf k'\uparrow}. \tag{20.1}
$$

Here $V_{\mathbf k\mathbf k'}$ is the amplitude for scattering a pair $(\mathbf k'\uparrow,-\mathbf k'\downarrow)\to(\mathbf k\uparrow,-\mathbf k\downarrow)$; $V<0$ is attractive. Define the gap function

$$
\Delta_{\mathbf k} = -\frac1N\sum_{\mathbf k'}V_{\mathbf k\mathbf k'}\langle c_{-\mathbf k'\downarrow}c_{\mathbf k'\uparrow}\rangle. \tag{20.2}
$$

Mean-field decoupling ($AB\to\langle A\rangle B + A\langle B\rangle - \langle A\rangle\langle B\rangle$ with $A = c^\dagger c^\dagger$, $B = cc$) gives

$$
H_{\rm MF} = \sum_{\mathbf k}\Psi^\dagger_{\mathbf k}\begin{pmatrix}\xi_{\mathbf k} & -\Delta_{\mathbf k}\\ -\Delta^*_{\mathbf k} & -\xi_{\mathbf k}\end{pmatrix}\Psi_{\mathbf k} + \text{const},\qquad \Psi_{\mathbf k} = \begin{pmatrix}c_{\mathbf k\uparrow}\\ c^\dagger_{-\mathbf k\downarrow}\end{pmatrix},
$$

using $\xi_{-\mathbf k} = \xi_{\mathbf k}$. The Bogoliubov transformation $\gamma_{\mathbf k\uparrow} = u^*_{\mathbf k}c_{\mathbf k\uparrow} - v^*_{\mathbf k}c^\dagger_{-\mathbf k\downarrow}$ diagonalises it with quasiparticle energies $\pm E_{\mathbf k}$, $E_{\mathbf k} = \sqrt{\xi_{\mathbf k}^2 + \vert\Delta_{\mathbf k}\vert^2}$, and amplitudes $\vert u_{\mathbf k}\vert^2 = \frac12(1 + \xi_{\mathbf k}/E_{\mathbf k})$, $\vert v_{\mathbf k}\vert^2 = \frac12(1 - \xi_{\mathbf k}/E_{\mathbf k})$, $u_{\mathbf k}v^*_{\mathbf k} = \Delta_{\mathbf k}/(2E_{\mathbf k})$. The pair amplitude in the thermal state is

$$
\langle c_{-\mathbf k\downarrow}c_{\mathbf k\uparrow}\rangle = u_{\mathbf k}v^*_{\mathbf k}\big[1 - 2f(E_{\mathbf k})\big] = \frac{\Delta_{\mathbf k}}{2E_{\mathbf k}}\tanh\frac{E_{\mathbf k}}{2T}.
$$

Inserting into Eq. (20.2) gives the **BCS gap equation with a general kernel**:

$$
\boxed{\;\Delta_{\mathbf k} = -\frac1N\sum_{\mathbf k'}V_{\mathbf k\mathbf k'}\,\frac{\Delta_{\mathbf k'}}{2E_{\mathbf k'}}\tanh\frac{E_{\mathbf k'}}{2T}\;} \tag{20.3}
$$

Nothing in this equation requires $\Delta_{\mathbf k}$ to be constant. If $V_{\mathbf k\mathbf k'}$ is *repulsive everywhere* but strongly momentum dependent, a $\Delta_{\mathbf k}$ that changes sign can still solve it: the minus sign is compensated by the sign change of $\Delta$ between $\mathbf k$ and $\mathbf k'$. That one observation is the whole idea of unconventional pairing.

### 20.1.2 The Gor'kov formulation

In the Nambu basis define the matrix Green's function $\mathcal G(\mathbf k,\tau) = -\langle T_\tau\Psi_{\mathbf k}(\tau)\Psi^\dagger_{\mathbf k}(0)\rangle$. Its off-diagonal element is the anomalous (Gor'kov) function $F(\mathbf k,\tau) = -\langle T_\tau c_{\mathbf k\uparrow}(\tau)c_{-\mathbf k\downarrow}(0)\rangle$ (Gor'kov, 1958). For $H_{\rm MF}$ the equation of motion gives, in Matsubara frequency,

$$
\mathcal G^{-1}(\mathbf k,i\omega_n) = i\omega_n\mathbb 1 - \begin{pmatrix}\xi_{\mathbf k} & -\Delta_{\mathbf k}\\ -\Delta^*_{\mathbf k} & -\xi_{\mathbf k}\end{pmatrix}
\quad\Longrightarrow\quad
\mathcal G = \frac{-1}{\omega_n^2 + E_{\mathbf k}^2}\begin{pmatrix} i\omega_n + \xi_{\mathbf k} & -\Delta_{\mathbf k}\\ -\Delta^*_{\mathbf k} & i\omega_n - \xi_{\mathbf k}\end{pmatrix}.
$$

(Invert the $2\times2$ matrix: determinant $(i\omega_n)^2 - \xi^2 - \vert\Delta\vert^2 = -(\omega_n^2 + E^2)$.) So $F(\mathbf k,i\omega_n) = \Delta_{\mathbf k}/(\omega_n^2 + E_{\mathbf k}^2)$, and the self-consistency (20.2) reads

$$
\Delta_{\mathbf k} = -\frac{T}{N}\sum_{n}\sum_{\mathbf k'}V_{\mathbf k\mathbf k'}\,F(\mathbf k',i\omega_n). \tag{20.4}
$$

The Matsubara sum $T\sum_n 1/(\omega_n^2 + E^2) = \tanh(E/2T)/(2E)$ recovers Eq. (20.3). The Gor'kov form is the one that generalises: a frequency-dependent interaction (phonons, spin fluctuations) gives $\Delta(\mathbf k,i\omega_n)$ and the Eliashberg equations, and impurity scattering or a self-energy enter as corrections to $\mathcal G$.

## 20.2 The linearised gap equation as an eigenvalue problem

Just below $T_c$, $\Delta\to0$, so $E_{\mathbf k}\to\vert\xi_{\mathbf k}\vert$ and Eq. (20.3) becomes linear:

$$
\Delta_{\mathbf k} = -\frac1N\sum_{\mathbf k'}V_{\mathbf k\mathbf k'}\,\frac{\tanh(\xi_{\mathbf k'}/2T)}{2\xi_{\mathbf k'}}\,\Delta_{\mathbf k'}. \tag{20.5}
$$

The factor $\tanh(\xi/2T)/(2\xi)$ is the particle–particle bubble; it is peaked at the Fermi surface. If $V_{\mathbf k\mathbf k'}$ varies slowly on the scale $T$ in the direction normal to the Fermi surface, split $\frac1N\sum_{\mathbf k'}\to\int\frac{d^dk'}{(2\pi)^d}$ into an integral over $\xi$ and over the Fermi surface. Using $d^dk = dS_{\mathbf k}\,d\xi/\vert\mathbf v_{\mathbf k}\vert$:

$$
\frac1N\sum_{\mathbf k'}(\cdots)\approx\oint_{\rm FS}\frac{dS_{\mathbf k'}}{(2\pi)^d\vert\mathbf v_{\mathbf k'}\vert}\int_{-\Lambda}^{\Lambda}d\xi\,\frac{\tanh(\xi/2T)}{2\xi}(\cdots) = \ln\frac{1.13\Lambda}{T}\oint_{\rm FS}\frac{dS_{\mathbf k'}}{(2\pi)^d\vert\mathbf v_{\mathbf k'}\vert}(\cdots).
$$

Define the Fermi-surface measure $w_{\mathbf k} = dS_{\mathbf k}/[(2\pi)^d\vert\mathbf v_{\mathbf k}\vert]$ (it sums to the DOS per spin, $\sum w = N(0)$) and the dimensionless kernel

$$
\lambda\,\Delta(\mathbf k) = -\oint_{\rm FS} w_{\mathbf k'}\,V(\mathbf k,\mathbf k')\,\Delta(\mathbf k'). \tag{20.6}
$$

Eq. (20.5) then reads $\Delta = \lambda\ln(1.13\Lambda/T)\Delta$ for an eigenvector of Eq. (20.6), so each eigenvalue $\lambda_i>0$ gives a candidate transition at

$$
\boxed{\;T_c^{(i)} = 1.13\,\Lambda\,e^{-1/\lambda_i}\;} \tag{20.7}
$$

and the **largest positive eigenvalue wins**. Eq. (20.6) is a real symmetric eigenvalue problem after the substitution $\phi = \sqrt w\,\Delta$: $M_{ij} = -\sqrt{w_i}V_{ij}\sqrt{w_j}$. That is exactly what the lab diagonalises. Three practical remarks:

1. Each eigenvector belongs to one irreducible representation of the point group (because $V$ commutes with the symmetry operations), so the eigenvalue problem *classifies* the pairing state for you.
2. If $V(\mathbf k,\mathbf k')$ depends only on $\mathbf k-\mathbf k'$, singlet (even) gaps see $\frac12[V(\mathbf k-\mathbf k') + V(\mathbf k+\mathbf k')]$ and triplet (odd) gaps see $\frac12[V(\mathbf k-\mathbf k') - V(\mathbf k+\mathbf k')]$.
3. A constant repulsion $V = U$ contributes only to the fully symmetric channel: for any $\Delta$ that averages to zero over the Fermi surface, $\oint w\,U\,\Delta = 0$. Sign-changing gaps are blind to the on-site Hubbard repulsion. The lab checks the converse: at $U = 0.001t$ the most negative $s$-wave eigenvalue equals $-UN(0) = -2.55\times10^{-4}$.

## 20.3 Pairing symmetry: spin, parity and lattice irreps

### 20.3.1 Pauli's principle

The general pair amplitude is a $2\times2$ matrix in spin, conventionally written

$$
\hat\Delta(\mathbf k) = \big[\psi(\mathbf k) + \mathbf d(\mathbf k)\cdot\boldsymbol\sigma\big]\,i\sigma_y. \tag{20.8}
$$

Fermion antisymmetry $\Delta_{\sigma\sigma'}(\mathbf k) = -\Delta_{\sigma'\sigma}(-\mathbf k)$ for even-frequency pairing requires, since $i\sigma_y$ is antisymmetric and $\boldsymbol\sigma\,i\sigma_y$ symmetric,

$$
\psi(-\mathbf k) = \psi(\mathbf k)\;\;(\text{singlet, even}),\qquad \mathbf d(-\mathbf k) = -\mathbf d(\mathbf k)\;\;(\text{triplet, odd}).
$$

In a centrosymmetric crystal with weak spin–orbit coupling, parity and spin are good labels: even-parity states ($s$, $d$, $g$, $i$ …) are singlets and odd-parity states ($p$, $f$ …) are triplets. The $\mathbf d$-vector points perpendicular to the spin of the pair: $\mathbf d\parallel\hat z$ means pairs with $S_z = 0$.

### 20.3.2 Irreducible representations and the projection operator

For a point group $G$ with elements $g$ acting on momenta, a gap function transforms as $\Delta(\mathbf k)\to\Delta(g^{-1}\mathbf k)$ (times the spin rotation for triplets). Any function decomposes into irreps $\Gamma$ by the projection operator

$$
P_\Gamma\,\Delta(\mathbf k) = \frac{d_\Gamma}{\vert G\vert}\sum_{g\in G}\chi_\Gamma(g)^*\,\Delta(g^{-1}\mathbf k), \tag{20.9}
$$

with $d_\Gamma$ the dimension and $\chi_\Gamma$ the character. Character tables (classes in the column heads; $\sigma_v$ contain the $x$ axis, $\sigma_d$ the diagonals or, for $C_{6v}$, the directions at 30° to the $x$ axis):

| $C_{4v}$ | $E$ | $2C_4$ | $C_2$ | $2\sigma_v$ | $2\sigma_d$ | square-lattice harmonic |
|---|---|---|---|---|---|---|
| $A_1$ | 1 | 1 | 1 | 1 | 1 | $1$, $\cos k_x + \cos k_y$ ($s$, extended $s$) |
| $A_2$ | 1 | 1 | 1 | $-1$ | $-1$ | $\sin k_x\sin k_y(\cos k_x - \cos k_y)$ ($g$) |
| $B_1$ | 1 | $-1$ | 1 | 1 | $-1$ | $\cos k_x - \cos k_y$ ($d_{x^2-y^2}$) |
| $B_2$ | 1 | $-1$ | 1 | $-1$ | 1 | $\sin k_x\sin k_y$ ($d_{xy}$) |
| $E$ | 2 | 0 | $-2$ | 0 | 0 | $(\sin k_x,\sin k_y)$ ($p$) |

| $C_{6v}$ | $E$ | $2C_6$ | $2C_3$ | $C_2$ | $3\sigma_v$ | $3\sigma_d$ | hexagonal harmonic |
|---|---|---|---|---|---|---|---|
| $A_1$ | 1 | 1 | 1 | 1 | 1 | 1 | $s$, extended $s$ |
| $A_2$ | 1 | 1 | 1 | 1 | $-1$ | $-1$ | $i$-wave (12 nodes) |
| $B_1$ | 1 | $-1$ | 1 | $-1$ | 1 | $-1$ | $f$-wave |
| $B_2$ | 1 | $-1$ | 1 | $-1$ | $-1$ | 1 | $f$-wave (rotated) |
| $E_1$ | 2 | 1 | $-1$ | $-2$ | 0 | 0 | $(p_x, p_y)$ |
| $E_2$ | 2 | $-1$ | $-1$ | 2 | 0 | 0 | $(d_{x^2-y^2}, d_{xy})$ |

For the layered hexagonal crystals of interest (AV3Sb5, graphite intercalates) the full point group is $D_{6h} = D_6\times\{E, I\}$. Its irreps carry a parity label: $A_{1g}, A_{2g}, B_{1g}, B_{2g}, E_{1g}, E_{2g}$ (even) and the corresponding $u$ irreps (odd). For purely in-plane pairing, the in-plane $d$-wave doublet is $E_{2g}$, the in-plane $p$ doublet $E_{1u}$, the $f$-wave states $B_{1u}$/$B_{2u}$. $E_{1g}$ is an interlayer $d$-wave ($d_{xz}, d_{yz}$).

**Lattice harmonics on the triangular lattice.** With nearest-neighbour vectors $\mathbf a_1 = (1,0)$, $\mathbf a_2 = (\tfrac12,\tfrac{\sqrt3}{2})$, $\mathbf a_3 = (-\tfrac12,\tfrac{\sqrt3}{2})$ and $c_j = \cos(\mathbf k\cdot\mathbf a_j)$, $s_j = \sin(\mathbf k\cdot\mathbf a_j)$:

$$
\begin{aligned}
A_{1g}&: c_1 + c_2 + c_3, \\
E_{2g}&: \big(2c_1 - c_2 - c_3,\;\sqrt3(c_2 - c_3)\big)\quad[\text{like }(d_{x^2-y^2}, d_{xy})],\\
B_{u}\,(f)&: s_1 - s_2 + s_3,\\
E_{1u}&: \big(2s_1 + s_2 - s_3,\;\sqrt3(s_2 + s_3)\big)\quad[\text{like }(p_x,p_y)].
\end{aligned}
\tag{20.10}
$$

You can verify each line with Eq. (20.9) (Problem 20.3). Note that the $f$-wave combination changes sign under every 60° rotation, so it has six nodes on a Fermi surface around $\Gamma$, while each real $E_{2g}$ component has (at least) four.

!!! warning "Common mistake"
    "$d$-wave" on a hexagonal lattice is not a single state. $E_{2g}$ is two-dimensional, and the two components $d_{x^2-y^2}$ and $d_{xy}$ are degenerate at $T_c$ by symmetry. Which combination forms below $T_c$ — real (nematic, nodal) or complex $d\pm id$ (chiral, nodeless) — is decided by the quartic Ginzburg–Landau terms (Section 20.6), not by the linearised gap equation.

## 20.4 Spin-fluctuation pairing

### 20.4.1 The effective interaction from the Hubbard model

Consider $H = \sum\xi_{\mathbf k}c^\dagger c + U\sum_i n_{i\uparrow}n_{i\downarrow}$. At first order the pairing interaction of Eq. (20.1) is $V^{(1)} = U$: repulsive and momentum independent, invisible to sign-changing gaps (Section 20.2). The first momentum-dependent term appears at **second order**. Of the second-order diagrams for the scattering $(\mathbf k\uparrow,-\mathbf k\downarrow)\to(\mathbf k'\uparrow,-\mathbf k'\downarrow)$, the ones with on-site $U$ and opposite spins reduce to the exchange of a single particle–hole pair. Evaluating them for static external legs on the Fermi surface gives

$$
V^{(2)}_{\rm singlet}(\mathbf k,\mathbf k') = U^2\,\chi_0(\mathbf k - \mathbf k') \qquad(\text{even-parity part}). \tag{20.11}
$$

This is positive (repulsive) but largest where $\chi_0$ peaks. Summing ladders and bubble chains to all orders — the random-phase approximation for the particle–hole channels — organises the result by the spin of the exchanged fluctuation. The cleanest way to see the coefficients is to write the fluctuation-mediated interaction between two electrons with Pauli matrices $\boldsymbol\sigma_1,\boldsymbol\sigma_2$:

$$
V_{\rm eff}(\mathbf q) = U - \frac{U^2}{2}\chi_c(\mathbf q) - \frac{U^2}{2}\chi_s(\mathbf q)\;\boldsymbol\sigma_1\cdot\boldsymbol\sigma_2,\qquad
\chi_s = \frac{\chi_0}{1-U\chi_0},\quad \chi_c = \frac{\chi_0}{1+U\chi_0}. \tag{20.12}
$$

The spin–spin term is attractive for parallel spins and repulsive for antiparallel ones, like the exchange of a magnon (a "paramagnon"). Using $\boldsymbol\sigma_1\cdot\boldsymbol\sigma_2 = 2[S(S+1)] - 3 = -3$ in the singlet and $+1$ in the triplet:

$$
\boxed{\;V_s(\mathbf q) = U + \frac32U^2\chi_s(\mathbf q) - \frac12U^2\chi_c(\mathbf q),\qquad
V_t(\mathbf q) = -\frac12U^2\chi_s(\mathbf q) - \frac12U^2\chi_c(\mathbf q)\;} \tag{20.13}
$$

(the on-site $U$ drops out of the triplet channel because an odd gap has no on-site amplitude). This is the Berk–Schrieffer form (Berk and Schrieffer, 1966), used for the cuprates by Scalapino, Loh and Hirsch (1986) and reviewed by Scalapino (2012). Expanding in $U$: $V_s = U + U^2\chi_0 + O(U^3)$, consistent with Eq. (20.11).

!!! note "Honesty about the RPA vertex"
    The second-order term is unique. Beyond second order the split of the bare $U$ into charge and spin channels is ambiguous (a Fierz ambiguity), and slightly different RPA formulas appear in the literature, differing at $O(U^3)$. Near a magnetic instability all of them are dominated by the $\frac32U^2\chi_s$ term, so the leading pairing symmetry is robust, but numbers like $\lambda$ are not quantitative. The functional renormalisation group ([Chapter 18](ch18-functional-rg.md)) treats all channels on an equal footing and removes this ambiguity at the cost of more computation.

### 20.4.2 Why antiferromagnetic fluctuations give a sign-changing gap

Near an SDW instability at $\mathbf Q$ the singlet interaction $V_s(\mathbf q)\approx\frac32U^2\chi_s(\mathbf q)$ is large, positive and peaked at $\mathbf q = \mathbf Q$. Insert into Eq. (20.6):

$$
\lambda\Delta(\mathbf k)\approx -\frac32U^2\oint w_{\mathbf k'}\chi_s(\mathbf k-\mathbf k')\Delta(\mathbf k')\approx -\Big[\tfrac32U^2\chi_s(\mathbf Q)\,W_{\mathbf Q}\Big]\Delta(\mathbf k+\mathbf Q),
$$

where $W_{\mathbf Q}$ is the Fermi-surface weight within the peak. A positive $\lambda$ requires $\Delta(\mathbf k+\mathbf Q) = -\Delta(\mathbf k)$: **the gap changes sign between Fermi-surface points connected by $\mathbf Q$.** A minimal two-patch model makes this exact. With patches 1, 2 of equal weight $N$, intra-patch interaction $V_0$ and inter-patch $V_Q$,

$$
\lambda\begin{pmatrix}\Delta_1\\ \Delta_2\end{pmatrix} = -N\begin{pmatrix} V_0 & V_Q\\ V_Q & V_0\end{pmatrix}\begin{pmatrix}\Delta_1\\ \Delta_2\end{pmatrix}
\;\Rightarrow\;
\lambda_\pm = -N(V_0\pm V_Q),
$$

with eigenvectors $(1,\pm1)$. The sign-changing state $(1,-1)$ has $\lambda_- = N(V_Q - V_0)$, positive whenever $V_Q > V_0$, even if both are repulsive. On the square lattice near half filling $\mathbf Q = (\pi,\pi)$ connects the antinodal regions near $(\pi,0)$ and $(0,\pi)$; the sign change between them is the $B_{1g}$ gap $\cos k_x - \cos k_y$, whose nodes on the zone diagonals sit where $\mathbf Q$ does not connect large-weight regions. In the iron pnictides the same logic with $\mathbf Q = (\pi,0)$ connecting hole and electron pockets gives the $s_\pm$ state, which changes sign between pockets but belongs to $A_{1g}$.

## 20.5 $d$-wave on the square lattice

The lab solves Eq. (20.6) with $V_s$ of Eq. (20.13) for $\varepsilon_{\mathbf k} = -2t(\cos k_x+\cos k_y) - 4t'\cos k_x\cos k_y$, $t' = -0.3t$, $\mu = -t$ (a hole-like Fermi surface close to the van Hove filling, $n = 0.852$), $T = 0.05t$ and $U$ set to 95 % of the Stoner value, $U\chi_0^{\max} = 0.95$ ($U = 2.166t$). $\chi_0$ peaks at $(\pi,\pi)$ ($\chi_0^{\max} = 0.4386/t$). The leading eigenvalues are

| $\lambda$ | irrep |
|---|---|
| 1.864 | $B_{1g}$ ($d_{x^2-y^2}$) |
| 0.601 | $A_{2g}$ ($g$) |
| 0.489 | $B_{1g}$ (higher harmonic) |
| 0.193 | $B_{2g}$ ($d_{xy}$) |

and the leading triplet eigenvalue is $0.271$. The $d$-wave gap has nodes on the diagonals ($\vert\Delta\vert\le0.010$ of its maximum there) and an overlap of $0.955$ with $\cos k_x-\cos k_y$; the deviation comes from the steeper variation near the antinodes, where $\chi_s$ is largest (Figure 20.1). The value $\lambda = 1.86$ is far outside weak coupling — an artefact of being 5 % from the Stoner instability — so Eq. (20.7) must not be used to quote a $T_c$; the *symmetry* is the robust output.

**Cuprates.** Phase-sensitive experiments — SQUID interferometry and tricrystal rings with half-flux-quantum vortices — established $d_{x^2-y^2}$ pairing in the hole-doped cuprates (Tsuei and Kirtley, 2000). Whether spin fluctuations are the full mechanism remains debated, and in the doped 2D Hubbard model itself the competition between $d$-wave superconductivity and stripe orders is delicate (Chapter 28). Spin-fluctuation pairing is also the leading theory for heavy-fermion superconductors such as CeCoIn5 ($d$-wave) and for the Fe-based materials ($s_\pm$).

## 20.6 Two-component order parameters on hexagonal lattices: $d+id$ and $f$

### 20.6.1 Degeneracy and the Ginzburg–Landau functional

If the leading eigenvalue of Eq. (20.6) belongs to $E_2$, the gap below $T_c$ is $\Delta(\mathbf k) = \eta_1 d_1(\mathbf k) + \eta_2 d_2(\mathbf k)$ with two complex amplitudes. Normalise $\langle d_1^2\rangle = \langle d_2^2\rangle = 1$, $\langle d_1d_2\rangle = 0$ (Fermi-surface averages with weight $w$). The most general Ginzburg–Landau free energy to quartic order invariant under $C_{6v}$, time reversal ($\eta\to\eta^*$) and the U(1) phase is

$$
F = \alpha(T)\big(\vert\eta_1\vert^2 + \vert\eta_2\vert^2\big) + \beta_1\big(\vert\eta_1\vert^2 + \vert\eta_2\vert^2\big)^2 + \beta_2\,\vert\eta_1^2 + \eta_2^2\vert^2. \tag{20.14}
$$

(The doublet transforms like $(x^2 - y^2, 2xy)$, i.e. like $e^{\pm 2i\theta}$; the only independent quartic invariants of a two-component complex vector with this symmetry are $(\vert\eta\vert^2)^2$ and $\vert\boldsymbol\eta\cdot\boldsymbol\eta\vert^2$; a third candidate, $\vert\eta_1\vert^4 + \vert\eta_2\vert^4$, is not invariant under the 60° rotations that mix the components, and $(\vert\eta_1\vert^2 - \vert\eta_2\vert^2)^2 + (\eta_1^*\eta_2 + \eta_1\eta_2^*)^2$ reduces to the two above.) For fixed $\vert\eta\vert$:

- $\beta_2 > 0$: minimise $\vert\eta_1^2 + \eta_2^2\vert$, i.e. set it to zero: $(\eta_1,\eta_2)\propto(1,\pm i)$. **Chiral** $d\pm id$, breaks time reversal.
- $\beta_2 < 0$: maximise it: $\eta_1,\eta_2$ relatively real. **Nematic** $d$, breaks rotation ($C_6\to C_2$).

### 20.6.2 Weak coupling chooses chiral

For BCS-type mean field the quartic term is computed from the same bubble that gives Eq. (20.7) expanded to fourth order in $\Delta$:

$$
F_4 = \frac{7\zeta(3)N(0)}{16\pi^2T_c^2}\big\langle\vert\Delta(\mathbf k)\vert^4\big\rangle_{\rm FS}. \tag{20.15}
$$

(For a constant gap this is the textbook $\frac{b}{2}\vert\Delta\vert^4$ with $b = 7\zeta(3)N(0)/(8\pi^2T_c^2)$.) So, at fixed $\langle\vert\Delta\vert^2\rangle$, weak coupling prefers the state with the **smallest $\langle\vert\Delta\vert^4\rangle$** — the most uniform gap magnitude. On a circular Fermi surface with $d_1 = \sqrt2\cos2\theta$, $d_2 = \sqrt2\sin2\theta$:

$$
\text{nematic } (1,0):\;\langle\vert\Delta\vert^4\rangle = 4\langle\cos^42\theta\rangle = 4\cdot\tfrac38 = \tfrac32;\qquad
\text{chiral } \tfrac{1}{\sqrt2}(1,i):\;\vert\Delta\vert^2 = \tfrac12(d_1^2+d_2^2) = 1,\;\langle\vert\Delta\vert^4\rangle = 1 .
$$

The chiral state wins, $\beta_2>0$: it is nodeless and gains condensation energy everywhere on the Fermi surface. This is the weak-coupling argument behind chiral $d+id$ pairing in doped graphene near its van Hove filling (Nandkishore, Levitov and Chubukov, 2012; Kiesel et al., 2012) and in kagome Hubbard models near van Hove filling (Kiesel, Platt and Thomale, 2013; Wang et al., 2013). Strong coupling, disorder or a competing nematic order can reverse the sign of $\beta_2$.

The lab checks this on a realistic triangular-lattice Fermi surface: with the two RPA eigenvectors of the $E_2$ doublet it finds $\langle\vert\Delta\vert^4\rangle/\langle\vert\Delta\vert^2\rangle^2 = 1.663$ for the nematic combination and $1.109$ for the chiral one; the minimum over the relative phase is at exactly $\pi/2$.

### 20.6.3 $f$-wave

The $B_{1u}/B_{2u}$ $f$-wave state is the hexagonal analogue of a triplet $p$-wave with six sign changes; it is favoured by ferromagnetic-like or $\mathbf q\approx0$ fluctuations in the triplet channel [$V_t$ of Eq. (20.13) is attractive where $\chi_s$ is large] and appears in FRG phase diagrams of the honeycomb and kagome Hubbard models in some filling ranges. Being one-dimensional it is not degenerate and preserves time reversal (for a fixed $\mathbf d$).

## 20.7 The Kohn–Luttinger mechanism

Kohn and Luttinger (1965) showed that a *purely repulsive* interaction makes any Fermi liquid superconducting at low enough temperature. The argument is the content of Sections 20.2 and 20.4 taken to its logical end:

1. At first order, a short-range repulsion $U$ acts only in the fully symmetric channel (Section 20.2, remark 3).
2. At second order, $V^{(2)} = U^2\chi_0(\mathbf k-\mathbf k')$ depends on the angle between $\mathbf k$ and $\mathbf k'$. Decompose it in angular harmonics (Legendre polynomials in 3D, $e^{il\theta}$ in 2D): $V^{(2)}_l$.
3. The Lindhard function has a non-analyticity at $\vert\mathbf k - \mathbf k'\vert = 2k_F$ (the same singularity that gives Friedel oscillations and the Kohn anomaly). A non-analytic function has harmonics that decay only as a power of $l$, and Kohn and Luttinger showed that for large odd $l$ in 3D the coefficients are negative (attractive).
4. A single attractive channel suffices: $T_c\sim\varepsilon_Fe^{-1/\vert\lambda_l\vert}$ with $\lambda_l\propto U^2$, extremely small for an isotropic continuum (exponents like $l^4$).

On a lattice the second-order kernel has strong momentum structure from the start, and the effect is much larger: for the weakly repulsive 2D Hubbard model, an asymptotically exact weak-coupling solution gives $d$-wave near half filling and other channels elsewhere (Raghu, Kivelson and Scalapino, 2010). Near van Hove fillings on hexagonal lattices it gives $d+id$; with sublattice structure (kagome), the "sublattice interference" of the saddle-point states changes which channel wins. Lab 20 contains the Kohn–Luttinger limit implicitly: reduce `RATIO` to 0.2 and the leading channel is set by $U^2\chi_0$ alone.

## 20.8 Pair-density waves

A **pair-density wave** (PDW) is a superconductor whose pair amplitude has nonzero momentum and averages to zero:

$$
\Delta(\mathbf r) = \Delta_{\mathbf Q}e^{i\mathbf Q\cdot\mathbf r} + \Delta_{-\mathbf Q}e^{-i\mathbf Q\cdot\mathbf r}, \qquad \langle\Delta(\mathbf r)\rangle_{\mathbf r} = 0. \tag{20.16}
$$

The Fulde–Ferrell–Larkin–Ovchinnikov state in a Zeeman field is the classic example ($\mathbf Q$ set by the spin splitting of the Fermi surface). PDWs without a field have been proposed in strongly correlated systems — for the striped cuprate La$_{2-x}$Ba$_x$CuO$_4$ near $x = 1/8$, where layers appear to decouple, and in STM halo patterns in vortex cores. Because a PDW is not translation invariant, its bilinears carry momentum: $\Delta_{\mathbf Q}\Delta^*_{-\mathbf Q}$ is a CDW at $2\mathbf Q$, $\vert\Delta_{\mathbf Q}\vert^2 - \vert\Delta_{-\mathbf Q}\vert^2$ is a $\mathbf q=0$ TRS-odd or nematic order depending on the lattice, and $\Delta_{\mathbf Q}\Delta_{-\mathbf Q}$ is a uniform **charge-4e** condensate. These composite ("vestigial") orders, and why they may survive when the PDW itself is destroyed by fluctuations, are the subject of [Chapter 21](ch21-nematic-intertwined.md); the review by Agterberg et al. (2020) is the standard reference. In CsV3Sb5, STM has reported a spatial modulation of the superconducting gap with a $4a_0/3$ period, interpreted as a "roton PDW" (Chen et al., 2021); this is an intriguing but single-probe observation and should be treated as a claim under test.

## 20.9 Odd-parity, spin-triplet and topological superconductivity

### 20.9.1 Triplets and the $\mathbf d$-vector

For triplet pairing the $\mathbf d$-vector of Eq. (20.8) carries both orbital (odd function of $\mathbf k$) and spin information. The gap matrix satisfies $\hat\Delta\hat\Delta^\dagger = \vert\mathbf d\vert^2\mathbb 1 + i(\mathbf d\times\mathbf d^*)\cdot\boldsymbol\sigma$. A **unitary** state has $\mathbf d\times\mathbf d^* = 0$ and equal gaps for both spin species; a **non-unitary** state has a net spin polarisation of the pairs. Spin susceptibility is the classic diagnostic: for $\mathbf d\perp\mathbf H$ the Knight shift does not drop below $T_c$ (pairs can polarise), for $\mathbf d\parallel\mathbf H$ it does (Sigrist and Ueda, 1991).

Sr2RuO4 was long the poster child of chiral $p$-wave triplet pairing, $\mathbf d = \hat z(k_x\pm ik_y)$ (Mackenzie and Maeno, 2003). Revised NMR Knight-shift measurements showing a substantial drop of the spin susceptibility below $T_c$ (Pustogow et al., 2019) make this state very unlikely, and the pairing symmetry of Sr2RuO4 is again open — a cautionary tale about building a consensus on a single experiment. UTe2 is a current spin-triplet candidate (Ran et al., 2019).

### 20.9.2 Topology of BdG Hamiltonians

A superconductor in mean field is a free-fermion Bogoliubov–de Gennes (BdG) Hamiltonian with a built-in particle–hole symmetry, so it can be topological. For a 2D spinless chiral $p$-wave state, $h(\mathbf k) = \xi_{\mathbf k}\tau_z + \Delta_0(k_x\tau_x - k_y\tau_y)$ (Read and Green, 2000), the BdG Chern number is

$$
C = \frac{1}{4\pi}\int d^2k\;\hat{\mathbf n}\cdot(\partial_{k_x}\hat{\mathbf n}\times\partial_{k_y}\hat{\mathbf n}),\qquad \hat{\mathbf n} = \frac{(\mathrm{Re}\Delta_{\mathbf k}, -\mathrm{Im}\Delta_{\mathbf k}, \xi_{\mathbf k})}{E_{\mathbf k}}, \tag{20.17}
$$

which equals $\pm1$ in the weak-pairing phase ($\mu>0$) and 0 in the strong-pairing phase ($\mu<0$). More generally, **in the weak-pairing limit, for a single Fermi surface enclosing $\Gamma$, the Chern number per spin species equals the winding number of the phase of $\Delta_{\mathbf k}$ around the Fermi surface**: $\hat{\mathbf n}$ points to the south pole outside the Fermi surface, to the north pole inside, and sweeps the equator with the gap phase in between. A spin-singlet $d+id$ state with winding $\pm2$ therefore has $C = \pm4$ when both spins are counted, with that many chiral Majorana-type edge modes (or rather Bogoliubov edge modes, since singlet pairing keeps spin as a quantum number). The winding is not fixed by the irrep alone: the $E_2$ irrep of $C_6$ contains angular harmonics $l = \pm2 \pmod 6$, i.e. both $e^{2i\theta}$ and $e^{-4i\theta}$, so an "$E_2$ chiral" gap can wind by $+2$ or $-4$ depending on which harmonic dominates. The lab finds exactly this subtlety (Section 20.11).

Other routes to topological superconductivity — the 1D Kitaev chain with Majorana end modes (Kitaev, 2001), and $s$-wave pairing proximity-induced on the surface of a topological insulator (Fu and Kane, 2008) — are covered in [Chapter 31](ch31-topology-correlations.md).

## 20.10 Superconductivity in kagome metals: what is known and what is not

In AV3Sb5 superconductivity appears inside the charge-ordered state at $T_c\approx 0.9$–$1$ K (K, Rb) and about 2.5 K (Cs) at ambient pressure. Under pressure CsV3Sb5 shows a non-monotonic, "double-dome" $T_c$ as the charge order is suppressed — reported by several groups, with details that differ between samples. Beyond that, the experimental picture of the gap is **not settled**: different probes and groups have reported nodal and nodeless behaviour, single and multiple gaps, conventional-looking Hebel–Slichter features and unconventional features; a PDW-like modulation and claims of charge-4e/6e signatures in mesoscopic rings have been reported. Responsible statements are therefore:

- Theoretical work on kagome Hubbard models at van Hove filling (Kiesel, Platt and Thomale, 2013; Wang et al., 2013) predicts unconventional states ($d+id$ or $f$-wave depending on parameters), driven by the sublattice structure of the saddle points.
- The real materials have strong electron–phonon coupling and a reconstructed (2×2) Fermi surface below $T_{\rm CDW}$; any pairing theory has to work on that reconstructed Fermi surface, and phonon-mediated $s$-wave pairing is a serious contender.
- No pairing state of AV3Sb5 is established at the time of writing. A research contribution should predict an observable that discriminates (e.g. impurity dependence of $T_c$, the field-angle dependence of the specific heat, or the response of $T_c$ to strain).

!!! example "Kagome check"
    Sublattice interference: at the p-type van Hove filling the Bloch states at the three M points live on three *different* sublattices (Chapter 29). An on-site $U$ then cannot scatter a particle–hole pair from $\mathbf M_1$ to $\mathbf M_2$ (the particle and the hole would have to sit on the same site, but the two saddle-point states share no sublattice), so the M-point spin fluctuations that drive $E_2$ pairing in the single-orbital triangular model are suppressed, and the nearest-neighbour $V$, which couples different sublattices, becomes decisive. The triangular-lattice lab is the reference point; Problem 20.9 asks you to build the kagome version.

## 20.11 Worked examples

!!! example "Worked example 1 — channel ordering on the triangular lattice near the van Hove filling"
    Triangular lattice, $t=1$, $\mu = 1.6t$ (van Hove at $+2t$, filling $n = 1.264$), $T = 0.05t$, $\chi_0^{\max} = 0.3023/t$. Lab 20 scans the Stoner ratio $U\chi_0^{\max}$:

    | $U\chi_0^{\max}$ | leading singlet | $\lambda$ | next singlet | leading triplet |
    |---|---|---|---|---|
    | 0.60 | $E_2$ ($d$) | 0.0295 | 0.0190 | 0.0069 ($f$) |
    | 0.70 | $E_2$ | 0.0570 | 0.0408 | 0.0145 ($f$) |
    | 0.80 | $E_2$ | 0.1133 | 0.0951 | 0.0341 ($f$) |
    | 0.90 | $A_2$ ($i$) | 0.2735 | 0.2480 | 0.1071 ($f$) |
    | 0.95 | $A_2$ ($i$) | 0.5680 | 0.5086 | 0.2504 ($f$) |

    For moderate $U$ the $E_2$ doublet leads (degenerate to machine precision once the interpolated $\chi_0$ is symmetrised over $C_{6v}$); close to the magnetic instability an $A_2$ ("$i$-wave") singlet overtakes it. The lesson is not the specific crossover — RPA is not quantitative there — but that **channel ordering on hexagonal lattices is delicate**, which is why FRG ([Chapter 18](ch18-functional-rg.md)) is the method of choice for publication-quality phase diagrams.

!!! example "Worked example 2 — the two-component GL ground state from microscopic gaps"
    From the $E_2$ eigenvectors at $U\chi_0^{\max} = 0.8$ the lab builds $d_1$ (even under $k_y\to-k_y$) and $d_2$ (odd), normalises them on the Fermi surface and scans $\Delta = (d_1 + e^{i\varphi}d_2)/\sqrt2$. $\langle\vert\Delta\vert^4\rangle/\langle\vert\Delta\vert^2\rangle^2$ falls from $1.663$ ($\varphi = 0$, nematic) to $1.109$ ($\varphi = \pi/2$, chiral). So $\beta_2>0$ in Eq. (20.14) and the chiral state forms. The minimum of $\vert\Delta\vert$ on the Fermi surface is $0.694$ (in units where $\langle\vert\Delta\vert^2\rangle = 1$) for the chiral state and $0.046$ for the nematic one: the chiral state is fully gapped.

!!! example "Worked example 3 — what the winding number says"
    The chiral gap phase winds by $-4$ around the Fermi surface, and each real partner has 8 sign changes. The harmonic content explains it: the weight of $l=\pm4$ harmonics is $0.881$, of $l = \pm2$ only $0.002$. This RPA $E_2$ state is "$g$-like", with the gap sign alternating within each saddle-point patch — a consequence of the nesting of nearly parallel Fermi-surface segments near the van Hove filling. The irrep is $E_2$ in both cases; the topological invariant (in the weak-pairing picture, a Chern number of magnitude 4 per spin species, 8 in total, instead of 2 and 4 for a pure $l=2$ gap) is not.

## Lab 20 — Linearised gap equation with RPA spin fluctuations

Run from the repository root:

```bash
python3 code/labs/ch20_unconventional_sc.py
```

It takes about 12 s and prints 11 "check passed" lines. The building blocks are reusable:

- `chi0_grid(eps, B, n, T)` computes the static Lindhard function on the $n\times n$ grid of momenta $\mathbf q = (i\mathbf b_1 + j\mathbf b_2)/n$ by rolling the $k$ grid (the $k$ and $q$ grids coincide), with the $-f'(\varepsilon)$ limit where $\varepsilon_{\mathbf k+\mathbf q} = \varepsilon_{\mathbf k}$.
- `fermi_surface(eps, centre, nf, rmax)` finds $n_f$ Fermi-surface points on rays from a centre ($\Gamma$ or M) at angles $\theta_j = 2\pi(j+\frac12)/n_f$ and returns the exact polar weights $w_j = r_j\,\Delta\theta/[(2\pi)^2\vert\partial_r\varepsilon\vert]$ — Eq. (20.6)'s measure, summing to $N(0)$. The angular grid is chosen so that every rotation and mirror of the point group maps the grid onto itself; then symmetry characters can be computed as permutations.
- `gap_eigen(kf, w, V, parity)` builds $M = -\sqrt w\,V_{\rm par}\sqrt w$ with $V_{\rm par} = \frac12[V(\mathbf k - \mathbf k') \pm V(\mathbf k + \mathbf k')]$ and diagonalises it.
- `character(vecs, perm)` returns the trace of a symmetry operation in the span of eigenvectors — $+1$ or $-1$ for one-dimensional irreps, the irrep character for a degenerate pair.

**Part A (square lattice).** The output quoted in Section 20.5:

```text
chi0 max = 0.4386 at q = (1.000, 1.000) pi;  chi0(pi,pi) = 0.4386
U = 2.166 t  (U chi0_max = 0.95)
filling n = 0.852 electrons per site (vHs at mu = 4t' = -1.20)
Fermi-surface DOS per spin N(0) = sum w = 0.2547 /t
   lambda = +1.8640   B1g (d_x2-y2)
   lambda = +0.6008   A2g (g)
   lambda = +0.4891   B1g (d_x2-y2)
   lambda = +0.1931   B2g (d_xy)
leading triplet eigenvalue: lambda_t = +0.2711
|Delta| on the zone diagonals (nodes): 0.010 (max 1)
overlap with cos kx - cos ky: 0.955
U = 0.001: most negative s-wave eigenvalue = -2.55e-04  (= -U N(0) = -2.55e-04)
```

![square-lattice d-wave](../figures/ch20/square_dwave.png)

*Figure 20.1 — Left: $\chi_0(\mathbf q)$ at $T = 0.05t$, peaked at $(\pi,\pi)$. Centre: the leading eigenvector on the hole-like Fermi surface around M: $d_{x^2-y^2}$ with nodes on the diagonals. Right: the gap versus Fermi-surface angle compared with $\cos k_x - \cos k_y$.*

**Part B (triangular lattice).** The scan of Worked example 1, then for $U\chi_0^{\max} = 0.8$:

```text
leading singlet eigenvalues: +0.1133, +0.1133, +0.0951, +0.0833
leading triplet eigenvalues: +0.0341, +0.0241, +0.0241
character of C6 in the leading singlet pair: -1.000  (E2: -1, E1: +1)
<|D|^4>/<|D|^2>^2:  nematic (phase 0) = 1.6633,  chiral (phase pi/2) = 1.1089
min |Delta| on the FS: nematic d1 = 0.046, chiral d+id = 0.694
phase winding of d + i d around the Fermi surface: -4.00
sign changes of the real partner d1 around the FS: 8
weight of l = 2 harmonics: 0.002;  of l = 4 harmonics: 0.881
```

![triangular E2 and d+id](../figures/ch20/triangular_d_plus_id.png)

*Figure 20.2 — The two real partners of the $E_2$ doublet on the triangular-lattice Fermi surface ($\mu = 1.6t$) and the weak-coupling quartic coefficient versus the relative phase: the chiral combination ($\varphi = \pi/2$) minimises it.*

![gap magnitude](../figures/ch20/triangular_gap_magnitude.png)

*Figure 20.3 — $\vert\Delta\vert$ around the Fermi surface for the chiral state and for each real component: only the chiral state is nodeless.*

!!! warning "Common mistake (that the lab guards against)"
    Bilinear interpolation of $\chi_0$ on the oblique $(\mathbf b_1,\mathbf b_2)$ grid is not $C_{6v}$ symmetric. Without the explicit symmetrisation over the 12 group operations in `chi_tri_sym`, the two $E_2$ partners split by a few per cent and you might "discover" a nematic superconductor that is a numerical artefact. Always check that degeneracies required by symmetry are reproduced to machine precision before interpreting small splittings.

!!! tip "Try this"
    1. Lower `RATIO` (the Stoner ratio) to 0.3 and to 0.1 in part B: the eigenvalues scale as $U^2$ and you reach the Kohn–Luttinger regime. Does $E_2$ still lead?
    2. Move $\mu$ through the van Hove energy ($\mu\to2t$; switch the rays to start from the K points when the Fermi surface becomes hole pockets around K). Track the leading irrep.
    3. Replace the RPA vertex by the alternative form $U + U^2\chi_0/(1-U^2\chi_0^2) + U^3\chi_0^2/(1-U\chi_0)$ (Scalapino, Loh and Hirsch, 1986) and compare $\lambda$: the symmetry should not change, the numbers will.

## Quiz

**Q1 (single answer).** A momentum-independent repulsion $V_{\mathbf k\mathbf k'} = U>0$ in the linearised gap equation

- **A.** suppresses all pairing channels equally;
- **B.** contributes only to the fully symmetric ($A_{1g}$) channel;
- **C.** favours $d$-wave pairing;
- **D.** contributes only to triplet channels.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. With $V = U$ the right side of Eq. (20.6) is $-U\oint w\Delta$, proportional to the Fermi-surface average of $\Delta$.
    2. Any gap in a non-trivial irrep averages to zero, so it does not feel $U$ at all.
    3. Only the $A_{1g}$ channel gets the eigenvalue $-UN(0)<0$ (lab: $-2.55\times10^{-4}$ at $U = 10^{-3}t$). It does not favour $d$ (C) — it is simply invisible to it.

**Q2 (multiple answers).** For spin-singlet, even-frequency pairing in a centrosymmetric crystal,

- **A.** $\psi(-\mathbf k) = \psi(\mathbf k)$;
- **B.** $d_{x^2-y^2}$ is allowed;
- **C.** $p_x + ip_y$ is allowed;
- **D.** extended $s$-wave $\cos k_x + \cos k_y$ is allowed.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. Pauli: the singlet spin part is antisymmetric, so the orbital part must be even.
    2. $d$-wave and extended $s$ are even: allowed.
    3. $p$-wave is odd: it must be a triplet. C is false.

**Q3 (single answer).** On the square lattice, strong spin fluctuations at $\mathbf Q = (\pi,\pi)$ favour a gap with

- **A.** the same sign at $(\pi,0)$ and $(0,\pi)$;
- **B.** opposite signs at $(\pi,0)$ and $(0,\pi)$;
- **C.** no momentum dependence;
- **D.** nodes along $k_x = 0$ and $k_y = 0$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $V_s(\mathbf Q)$ is large and repulsive; a positive eigenvalue needs $\Delta(\mathbf k+\mathbf Q) = -\Delta(\mathbf k)$.
    2. $(\pi,0) + (\pi,\pi) = (2\pi,\pi)\equiv(0,\pi)$: these points are connected by $\mathbf Q$, so the signs are opposite.
    3. That is $d_{x^2-y^2}$, whose nodes lie on the diagonals, not on the axes (D describes $d_{xy}$).

**Q4 (single answer).** The coefficient of $U^2\chi_s$ in the singlet spin-fluctuation interaction is $+\frac32$ because

- **A.** there are three Pauli matrices and $\boldsymbol\sigma_1\cdot\boldsymbol\sigma_2 = -3$ in the singlet;
- **B.** of the Fierz ambiguity;
- **C.** of Hund's coupling;
- **D.** the triplet has $S = 1$ so $\frac32 = S + \frac12$.

??? success "Answer and line-by-line reasoning"
    **A.**

    1. The paramagnon-exchange interaction is $-\frac12U^2\chi_s\,\boldsymbol\sigma_1\cdot\boldsymbol\sigma_2$.
    2. $\boldsymbol\sigma_1\cdot\boldsymbol\sigma_2 = 2S(S+1) - 3$ equals $-3$ for $S=0$.
    3. $-\frac12\times(-3) = +\frac32$. The Fierz ambiguity (B) affects higher orders, not this coefficient's origin.

**Q5 (multiple answers).** For a two-component $E_{2g}$ order parameter with $F = \alpha\vert\eta\vert^2 + \beta_1\vert\eta\vert^4 + \beta_2\vert\eta_1^2+\eta_2^2\vert^2$,

- **A.** $\beta_2>0$ gives a time-reversal-breaking state;
- **B.** $\beta_2<0$ gives a nematic state;
- **C.** the two components have different $T_c$ in a hexagonal crystal;
- **D.** weak-coupling BCS theory gives $\beta_2>0$.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. $\beta_2>0$: $\eta\propto(1,\pm i)$, chiral, TRS broken.
    2. $\beta_2<0$: $\eta$ real, breaks $C_6$: nematic.
    3. C is false: the components are degenerate by symmetry; only strain or a nematic field splits them.
    4. D: Eq. (20.15) gives $\beta$'s from $\langle\vert\Delta\vert^4\rangle$, minimised by the chiral state (Problem 20.6 gives $\beta_2 = \beta_1/2$ on a circular FS).

**Q6 (single answer).** The Kohn–Luttinger mechanism needs

- **A.** an attractive bare interaction;
- **B.** phonons;
- **C.** a non-analytic (momentum-dependent) second-order vertex and a single attractive angular channel;
- **D.** a magnetic instability.

??? success "Answer and line-by-line reasoning"
    **C.**

    1. The bare interaction can be purely repulsive (A false); no phonons (B false).
    2. Second-order screening $U^2\chi_0(\mathbf k-\mathbf k')$ has a non-analyticity at $2k_F$; its angular harmonics include negative (attractive) ones.
    3. One attractive channel gives $T_c>0$. No proximity to magnetism is needed (D false), though it helps.

**Q7 (single answer).** In a 2D spin-singlet chiral superconductor with one Fermi surface around $\Gamma$ and gap phase winding $w$, the BdG Chern number in the weak-pairing limit is

- **A.** $w$; **B.** $2w$; **C.** 0; **D.** $w/2$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Per spin species the Chern number equals the winding of $\Delta$ around the Fermi surface (the pseudospin vector sweeps the sphere once per winding).
    2. Spin-singlet pairing has two copies (spin up with spin down and vice versa), so the total is $2w$.
    3. For $d+id$ with $w = 2$: $C = 4$.

**Q8 (multiple answers).** Which statements about pair-density waves are correct?

- **A.** The pair amplitude averages to zero in space.
- **B.** A PDW at $\pm\mathbf Q$ induces a CDW at $2\mathbf Q$.
- **C.** A PDW induces a uniform charge-4e order parameter $\Delta_{\mathbf Q}\Delta_{-\mathbf Q}$.
- **D.** A PDW requires a magnetic field.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: Eq. (20.16) has no $\mathbf q = 0$ component.
    2. B: $\Delta_{\mathbf Q}\Delta_{-\mathbf Q}^*$ carries momentum $2\mathbf Q$ and charge 0.
    3. C: $\Delta_{\mathbf Q}\Delta_{-\mathbf Q}$ carries momentum 0 and charge $4e$.
    4. D is false: FFLO needs a field; PDWs in correlated systems are proposed without one.

**Q9 (single answer).** The pairing symmetry of Sr2RuO4 is best described today as

- **A.** established chiral $p$-wave;
- **B.** established $s$-wave;
- **C.** open; chiral $p$-wave is disfavoured by revised Knight-shift data;
- **D.** established $d_{x^2-y^2}$ like the cuprates.

??? success "Answer and line-by-line reasoning"
    **C.**

    1. The chiral $p$-wave interpretation rested heavily on an unchanged Knight shift below $T_c$.
    2. Revised NMR measurements show a drop of the spin susceptibility (Pustogow et al., 2019), incompatible with that state.
    3. Several even- and odd-parity proposals compete; none is established.

**Q10 (single answer).** In Lab 20, why must the interpolated $\chi_0$ on the triangular lattice be symmetrised?

- **A.** To speed up the code.
- **B.** Because bilinear interpolation on an oblique grid breaks $C_{6v}$ and would split the $E_2$ doublet artificially.
- **C.** Because the Fermi surface is not hexagonal.
- **D.** To enforce time-reversal symmetry.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The $k$ grid itself is symmetric, but bilinear interpolation inside an oblique cell treats the two diagonals of the rhombus differently.
    2. The resulting kernel is not exactly invariant, so the symmetry-protected degeneracy is lifted by a few per cent.
    3. Averaging over the 12 group operations restores exact invariance.

## Practice problems

### Problem 20.1 — The Matsubara sum in the gap equation  (difficulty: ★☆☆)

Show that $T\sum_{n=-\infty}^{\infty}\frac{1}{\omega_n^2 + E^2} = \frac{\tanh(E/2T)}{2E}$ for fermionic $\omega_n = (2n+1)\pi T$.

??? success "Solution (line by line)"
    **Step 1.** Partial fractions: $\frac{1}{\omega_n^2+E^2} = \frac{1}{2E}\left[\frac{1}{E - i\omega_n} + \frac{1}{E + i\omega_n}\right]$.

    **Step 2.** Use the standard sums $T\sum_n\frac{e^{i\omega_n0^+}}{i\omega_n - \epsilon} = f(\epsilon)$ and $T\sum_n\frac{e^{-i\omega_n0^+}}{i\omega_n - \epsilon} = f(\epsilon) - 1$. The sum without a convergence factor is their average, $T\sum_n\frac{1}{i\omega_n - E} = f(E) - \frac12$, hence $T\sum_n\frac{1}{E - i\omega_n} = \frac12 - f(E)$. Relabelling $n\to-n-1$ ($\omega_n\to-\omega_n$) shows that $T\sum_n\frac{1}{E + i\omega_n}$ has the same value. (Each of the two terms is only conditionally convergent; their sum converges absolutely.)

    **Step 3.** Therefore

    $$
    T\sum_n\frac{1}{\omega_n^2+E^2} = \frac{1}{2E}\cdot2\left[\frac12 - f(E)\right] = \frac{1 - 2f(E)}{2E} = \boxed{\frac{\tanh(E/2T)}{2E}}
    $$

    **Sanity check.** $T\to0$: $\int\frac{d\omega}{2\pi}\frac{1}{\omega^2+E^2} = \frac{1}{2E}$ ✓. $E\to0$: $\tanh(E/2T)/(2E)\to 1/(4T)$, and $T\sum_n 1/\omega_n^2 = T\cdot\frac{2}{\pi^2T^2}\cdot\frac{\pi^2}{8} = \frac{1}{4T}$ ✓.

### Problem 20.2 — From the linearised gap equation to $T_c$  (difficulty: ★★☆)

For a separable interaction $V_{\mathbf k\mathbf k'} = -g\,\phi(\mathbf k)\phi(\mathbf k')$ with $\langle\phi^2\rangle_{\rm FS} = 1$ and $g>0$, solve Eq. (20.5) and find $T_c$. Then add a constant repulsion $U$ and show that $T_c$ of a $d$-wave $\phi$ is unchanged, while that of $s$-wave $\phi = 1$ is reduced to $\lambda_{\rm eff} = N(0)(g - U)$ (ignore retardation).

??? success "Solution (line by line)"
    **Step 1.** Ansatz $\Delta_{\mathbf k} = \Delta_0\phi(\mathbf k)$. Eq. (20.5): $\Delta_0\phi(\mathbf k) = g\phi(\mathbf k)\frac1N\sum_{\mathbf k'}\phi(\mathbf k')^2\frac{\tanh(\xi'/2T)}{2\xi'}\Delta_0$.

    **Step 2.** Fermi-surface reduction: $\frac1N\sum\phi^2\frac{\tanh}{2\xi} = N(0)\langle\phi^2\rangle\ln\frac{1.13\Lambda}{T}$.

    **Step 3.** $1 = gN(0)\ln(1.13\Lambda/T_c)$, so

    $$
    \boxed{T_c = 1.13\,\Lambda\,e^{-1/(gN(0))}}
    $$

    **Step 4.** Add $U$: the extra term is $-U\frac1N\sum_{\mathbf k'}\frac{\tanh}{2\xi'}\Delta_{\mathbf k'}\propto\langle\phi\rangle$. For $d$-wave $\langle\phi\rangle = 0$: no change.

    **Step 5.** For $\phi = 1$: $1 = (g - U)N(0)\ln(1.13\Lambda/T_c)$, i.e. $\lambda_{\rm eff} = N(0)(g - U)$.

    **Sanity check.** If $U > g$ there is no $s$-wave solution at all, but $d$-wave survives: the essence of unconventional pairing. (With retardation, $U$ is renormalised to the smaller Coulomb pseudopotential $\mu^*$, which is why phonon $s$-wave survives in real metals.)

### Problem 20.3 — Lattice harmonics and the $E_2$ character  (difficulty: ★★☆)

Using Eq. (20.10), show that under a 60° rotation $C_6$ the pair $(d_1, d_2) = (2c_1 - c_2 - c_3,\ \sqrt3(c_2 - c_3))$ transforms by a $2\times2$ matrix with trace $-1$, and that $f = s_1 - s_2 + s_3$ changes sign.

??? success "Solution (line by line)"
    **Step 1.** $C_6$ maps $\mathbf a_1\to\mathbf a_2$, $\mathbf a_2\to\mathbf a_3$, $\mathbf a_3\to-\mathbf a_1$. The transformed function is $\Delta(C_6^{-1}\mathbf k)$, and $(C_6^{-1}\mathbf k)\cdot\mathbf a_j = \mathbf k\cdot(C_6\mathbf a_j)$. Hence $c_1\to c_2$, $c_2\to c_3$, $c_3\to c_1$ (cosine is even) and $s_1\to s_2$, $s_2\to s_3$, $s_3\to -s_1$.

    **Step 2.** $d_1\to 2c_2 - c_3 - c_1$. Write it in the basis: try $d_1\to a d_1 + b d_2$. Matching the coefficients of $c_1$: $-1 = 2a$; of $c_2$: $2 = -a + \sqrt3 b$; of $c_3$: $-1 = -a - \sqrt3 b$. So $a = -\frac12$, $b = \frac{\sqrt3}{2}$ ✓ (both equations satisfied).

    **Step 3.** $d_2\to\sqrt3(c_3 - c_1)$. Try $c d_1 + e d_2$: $c_1$: $-\sqrt3 = 2c$; $c_2$: $0 = -c + \sqrt3e$; $c_3$: $\sqrt3 = -c - \sqrt3 e$. So $c = -\frac{\sqrt3}{2}$, $e = -\frac12$ ✓.

    **Step 4.** The matrix is $\begin{pmatrix}-\frac12 & -\frac{\sqrt3}2\\ \frac{\sqrt3}2 & -\frac12\end{pmatrix}$ (columns = images), a rotation by 120°:

    $$
    \boxed{\chi_{E_2}(C_6) = -\tfrac12-\tfrac12 = -1}
    $$

    **Step 5.** $f\to s_2 - s_3 + (-s_1) = -(s_1 - s_2 + s_3) = -f$: character $-1$, a $B$ irrep.

    **Sanity check.** The rotation by $120° = 2\times60°$ is what an $l=2$ object ($e^{2i\theta}$) does under a 60° rotation; the lab finds the same character, $-1.000$.

### Problem 20.4 — Three van Hove patches give an $E_2$ doublet  (difficulty: ★★☆)

Model the Fermi surface near the hexagonal van Hove filling by three patches at $\mathbf M_1,\mathbf M_2,\mathbf M_3$, each of weight $N$, with intra-patch interaction $V_0$ and inter-patch interaction $V_1$ (all repulsive). Find all eigenvalues of Eq. (20.6) and their eigenvectors. When is there an attractive channel?

??? success "Solution (line by line)"
    **Step 1.** The kernel is $-N\begin{pmatrix}V_0&V_1&V_1\\V_1&V_0&V_1\\V_1&V_1&V_0\end{pmatrix}$.

    **Step 2.** The symmetric vector $(1,1,1)$: eigenvalue $-N(V_0 + 2V_1) < 0$ (repulsive $s$-wave).

    **Step 3.** Vectors orthogonal to it, $(2,-1,-1)$ and $(0,1,-1)$: $V_0\cdot2 + V_1(-1-1) = 2(V_0 - V_1)$ etc., eigenvalue $-N(V_0 - V_1)$, **doubly degenerate**.

    $$
    \boxed{\lambda_{E_2} = N(V_1 - V_0)\ (\times2), \qquad \lambda_{A_1} = -N(V_0 + 2V_1)}
    $$

    **Step 4.** Attraction in the doublet if $V_1 > V_0$: inter-patch (momentum $\mathbf M$) scattering stronger than intra-patch — exactly what spin fluctuations peaked at M provide.

    **Sanity check.** The doublet $(2,-1,-1)$, $(0,1,-1)$ has the pattern of $d_{x^2-y^2}$ and $d_{xy}$ evaluated at the three M points; the degeneracy is the $E_2$ degeneracy. With $\beta_2>0$ the chiral combination $(1,\omega,\omega^2)$, $\omega = e^{2\pi i/3}$, forms.

### Problem 20.5 — Ground states of the two-component GL theory  (difficulty: ★★☆)

Minimise Eq. (20.14) for $\alpha<0$, $\beta_1>0$, and find the condensation energies of the chiral and nematic states. What condition ensures stability if $\beta_2<0$?

??? success "Solution (line by line)"
    **Step 1.** Write $\vert\eta\vert^2 = \rho$ and $\vert\eta_1^2+\eta_2^2\vert^2 = \kappa\rho^2$ with $0\le\kappa\le1$ ($\kappa=0$ chiral, $\kappa=1$ real).

    **Step 2.** $F = \alpha\rho + (\beta_1 + \kappa\beta_2)\rho^2$; minimum at $\rho = -\alpha/[2(\beta_1+\kappa\beta_2)]$, $F_{\min} = -\alpha^2/[4(\beta_1+\kappa\beta_2)]$.

    **Step 3.** For $\beta_2>0$ the lowest is $\kappa = 0$:

    $$
    \boxed{F_{\rm chiral} = -\frac{\alpha^2}{4\beta_1},\qquad F_{\rm nematic} = -\frac{\alpha^2}{4(\beta_1+\beta_2)}}
    $$

    **Step 4.** For $\beta_2<0$ the nematic state ($\kappa = 1$) wins; stability of the quartic form requires $\beta_1 + \beta_2 > 0$.

    **Sanity check.** At $\beta_2 = 0$ the two states are degenerate (accidental U(2) symmetry of the quartic term), as expected.

### Problem 20.6 — Weak-coupling $\beta_2$ on a circular Fermi surface  (difficulty: ★★★)

With $d_1 = \sqrt2\cos2\theta$, $d_2 = \sqrt2\sin2\theta$ and $F_4\propto\langle\vert\eta_1d_1 + \eta_2d_2\vert^4\rangle$, show that $\langle\vert\Delta\vert^4\rangle = (\vert\eta\vert^2)^2 + \frac12\vert\eta_1^2+\eta_2^2\vert^2$, i.e. $\beta_2 = \beta_1/2 > 0$.

??? success "Solution (line by line)"
    **Step 1.** Abbreviate $c = \cos2\theta$, $s = \sin2\theta$. Then $\vert\Delta\vert^2 = 2\big[\vert\eta_1\vert^2c^2 + \vert\eta_2\vert^2s^2 + (\eta_1\eta_2^* + \eta_1^*\eta_2)cs\big]$.

    **Step 2.** Square and average using $\langle c^4\rangle = \langle s^4\rangle = \frac38$, $\langle c^2s^2\rangle = \frac18$, $\langle c^3s\rangle = \langle cs^3\rangle = 0$:

    $$
    \langle\vert\Delta\vert^4\rangle = 4\Big[\tfrac38(\vert\eta_1\vert^4 + \vert\eta_2\vert^4) + \tfrac18\big((\eta_1\eta_2^*+\eta_1^*\eta_2)^2 + 2\vert\eta_1\vert^2\vert\eta_2\vert^2\big)\Big].
    $$

    **Step 3.** Let $A = \vert\eta_1\vert^4+\vert\eta_2\vert^4$, $P = \vert\eta_1\vert^2\vert\eta_2\vert^2$, $X = \eta_1^2\eta_2^{*2} + \mathrm{c.c.}$ Then $(\eta_1\eta_2^*+\mathrm{c.c.})^2 = X + 2P$ and the bracket is $\frac38A + \frac18X + \frac12P$.

    **Step 4.** The invariants are $I_1 = (\vert\eta\vert^2)^2 = A + 2P$ and $I_2 = \vert\eta_1^2+\eta_2^2\vert^2 = A + X$. Solve $aI_1 + bI_2 = \frac38A + \frac18X + \frac12P$: $b = \frac18$, $2a = \frac12$, $a + b = \frac38$ ✓.

    **Step 5.**

    $$
    \boxed{\langle\vert\Delta\vert^4\rangle = I_1 + \tfrac12 I_2}
    $$

    so $\beta_2/\beta_1 = \frac12>0$: chiral.

    **Sanity check.** Nematic $(1,0)$: $I_1 = I_2 = 1$, value $\frac32$; chiral $(1,i)/\sqrt2$: $I_1 = 1$, $I_2 = 0$, value 1 — the numbers in Section 20.6.2. On the lattice Fermi surface the lab finds the ratio $1.663/1.109 = 1.50$, remarkably close to the circular value.

### Problem 20.7 — Spin algebra of the pairing vertex  (difficulty: ★☆☆)

Starting from Eq. (20.12), derive Eq. (20.13), expand $V_s$ to order $U^3$, and verify that the $O(U^2)$ term equals the second-order result $U^2\chi_0$.

??? success "Solution (line by line)"
    **Step 1.** $\boldsymbol\sigma_1\cdot\boldsymbol\sigma_2 = 4\mathbf s_1\cdot\mathbf s_2 = 2[S(S+1) - \tfrac32]$: $-3$ (singlet), $+1$ (triplet).

    **Step 2.** Singlet: $V_s = U - \frac12U^2\chi_c + \frac32U^2\chi_s$. Triplet: $-\frac12U^2\chi_c - \frac12U^2\chi_s$ (dropping $U$, which cannot act on odd gaps).

    **Step 3.** Expand $\chi_s = \chi_0 + U\chi_0^2 + \dots$, $\chi_c = \chi_0 - U\chi_0^2 + \dots$:

    $$
    V_s = U + \tfrac32U^2(\chi_0 + U\chi_0^2) - \tfrac12U^2(\chi_0 - U\chi_0^2) + O(U^4) = \boxed{U + U^2\chi_0 + 2U^3\chi_0^2 + O(U^4)}
    $$

    **Step 4.** The $U^2$ coefficient is $\frac32 - \frac12 = 1$, matching Eq. (20.11).

    **Sanity check.** Triplet: $V_t = -U^2\chi_0 - U^3\cdot 0\cdot\chi_0^2 + \dots$ (the $\pm U\chi_0^2$ terms cancel): attractive at second order where $\chi_0$ is large, which is why ferromagnetic fluctuations favour triplet pairing.

### Problem 20.8 — How close to magnetism must you be?  (difficulty: ★★☆)

In the two-patch model take $V_0\approx0$ and $V_Q\approx\frac32U^2\chi_0/(1-U\chi_0)$ with $N\chi_0$ replaced by its value at $\mathbf Q$: $\lambda_d\approx\frac32 N U^2\chi_0/(1 - U\chi_0)$. For $N = 0.25/t$, $\chi_0 = 0.44/t$ (the square-lattice numbers of the lab), find the Stoner ratio $r = U\chi_0$ for which $\lambda_d = 0.3$, and estimate $T_c/\Lambda$.

??? success "Solution (line by line)"
    **Step 1.** Write $U = r/\chi_0$: $\lambda_d = \frac32N\frac{r^2}{\chi_0}\frac{1}{1-r}$.

    **Step 2.** $\frac32N/\chi_0 = 1.5\times0.25/0.44 = 0.852$. So $\lambda_d = 0.852\,r^2/(1-r)$.

    **Step 3.** Set $0.852r^2 = 0.3(1-r)$: $0.852r^2 + 0.3r - 0.3 = 0$, $r = [-0.3 + \sqrt{0.09 + 1.022}]/1.704 = (-0.3+1.055)/1.704 = 0.443$.

    **Step 4.** $T_c/\Lambda = 1.13\,e^{-1/0.3} = 1.13\times0.0357$:

    $$
    \boxed{r\approx0.44,\qquad T_c\approx0.04\,\Lambda}
    $$

    **Sanity check.** The patch model overestimates $\lambda$ (the whole patch weight sits at the peak); the lab's full calculation gives $\lambda_d = 1.86$ at $r = 0.95$, and the patch formula gives $0.852\times0.90/0.05 = 15$ there — far too large. Use it for trends only.

### Problem 20.9 — Sublattice interference on the kagome lattice  (difficulty: ★★★)

At the p-type van Hove filling of the nearest-neighbour kagome lattice the Bloch states at $\mathbf M_1,\mathbf M_2,\mathbf M_3$ live entirely on three different sublattices (call them A, B, C; check with scslib as in Lab 19). Consider a density–density interaction $H_{\rm int} = \frac{1}{2N_c}\sum_{\mathbf q}\sum_{ss'}V_{ss'}(\mathbf q)\rho_s(\mathbf q)\rho_{s'}(-\mathbf q)$, which contains the on-site $U$ ($V_{ss} = U$) and a nearest-neighbour $V$ (between different sublattices). (a) Show that the first-order amplitude for a pair to hop from $(\mathbf M_1\uparrow,-\mathbf M_1\downarrow)$ to $(\mathbf M_2\uparrow,-\mathbf M_2\downarrow)$ vanishes for *any* such interaction. (b) Show that the inter-patch particle–hole bubble that enters the RPA spin channel with on-site $U$ vanishes at the patch points, whereas an A–B interaction can still scatter a particle–hole pair between $\mathbf M_1$ and $\mathbf M_2$ in the exchange (bond) channel. (c) What does this imply for the mechanism of Lab 20 on the kagome lattice?

??? success "Solution (line by line)"
    **Step 1.** Write the patch states as $\vert\mathbf M_j\rangle = \sum_s u_s(\mathbf M_j)\vert\mathbf M_j, s\rangle$ with $\vert u_s(\mathbf M_1)\vert^2 = \delta_{sA}$, $\vert u_s(\mathbf M_2)\vert^2 = \delta_{sB}$, $\vert u_s(\mathbf M_3)\vert^2 = \delta_{sC}$.

    **Step 2.** $\rho_s(\mathbf q) = \sum_{\mathbf k}c^\dagger_{\mathbf k+\mathbf q,s}c_{\mathbf k,s}$ preserves the sublattice of the electron it acts on. In the pair-hopping matrix element each electron must go from a state on A (at $\pm\mathbf M_1$) to a state on B (at $\pm\mathbf M_2$); the amplitude of electron 1 contains $u_s(\mathbf M_2)^*u_s(\mathbf M_1)$, which is zero for every $s$:

    $$
    \boxed{\langle\mathbf M_2\uparrow,-\mathbf M_2\downarrow\vert H_{\rm int}\vert\mathbf M_1\uparrow,-\mathbf M_1\downarrow\rangle = 0}
    $$

    **Step 3.** In the RPA spin channel with on-site $U$, the bubble connecting the patches carries the sublattice-resolved weight $\sum_s\vert u_s(\mathbf M_1)\vert^2\vert u_s(\mathbf M_2)\vert^2 = 0$: the particle and the hole must sit on the same site, but the two patch states share no sublattice. The M-point spin fluctuations generated by $U$ are therefore strongly suppressed at the p-type vHs.

    **Step 4.** For an A–B interaction the Fock (exchange) contraction moves an electron from an A site to a neighbouring B site (Eq. 19.15), so the bond-channel vertex contains $u_A(\mathbf M_1)u_B(\mathbf M_2)^*\neq0$: $V$ scatters particle–hole pairs between the patches, i.e. it drives M-point *bond order* fluctuations.

    **Step 5.** Consequences: inter-patch pair scattering, needed for the $E_2$ attraction of Problem 20.4 ($V_1>V_0$), arises only at second order and from fluctuations that are themselves controlled by $V$ and by the residual sublattice mixing away from the patch centres. The single-orbital triangular-lattice picture of Lab 20 does not transfer directly; the kagome version needs sublattice-resolved $\chi_0$ and a nonzero $V$.

    **Sanity check.** This is the "sublattice interference" effect of Kiesel, Platt and Thomale (2013): it makes the kagome Hubbard model at the p-type van Hove filling unusually sensitive to $V$ and to bond orders (Chapter 19), in contrast to the triangular lattice, where the same nesting with on-site $U$ alone gives strong spin fluctuations.

## Research project — Pairing from bond-order and spin fluctuations on the reconstructed Fermi surface of CsV3Sb5

!!! info "At a glance"
    **Question:** Inside the 2×2(×2) charge-ordered state of CsV3Sb5, which pairing channels lead when the pairing kernel contains spin fluctuations, bond-order (charge) fluctuations and electron–phonon coupling, all computed on the *reconstructed* Fermi surface? Is the leading channel nodeless, nodal, or a near-degenerate pair, and how does this change as the charge order is suppressed by pressure or doping?
    **Test beds:** kagome CsV3Sb5 (and K, Rb analogues); controls: the triangular lattice of Lab 20 and the unreconstructed kagome lattice
    **Methods:** Wannier model (Chapter 16), sublattice-resolved RPA (Chapter 17), bond-order mean field from Lab 19, linearised gap equation (Eq. 20.6) with a multi-band kernel, optional DFPT electron–phonon coupling
    **Compute:** workstation (RPA on a 2×2 supercell with ~10^4 Fermi-surface points) to small cluster if electron–phonon matrix elements are included
    **Target journals:** Phys. Rev. B for a careful channel-by-channel study; a letter only if a sharp, testable prediction emerges (for example a pressure-driven change of gap structure with a definite thermodynamic signature)

### Why it matters
Section 20.10 summarised the experimental situation: superconductivity in CsV3Sb5 emerges from a charge-ordered metal, the reported gap structure differs between probes and samples, and the $T_c$ versus pressure curve is non-monotonic. Most minimal theories compute pairing on the *pristine* kagome Fermi surface near a van Hove filling. But at ambient pressure the superconductor lives inside the 2×2 order, whose gaps remove exactly the saddle-point regions that dominate those theories. A calculation that puts the bond order into the band structure first, and only then asks which pairing channel leads, is the minimal consistent treatment.

### The open question (what is not known, stated precisely)
Given (i) a Wannier model of CsV3Sb5, (ii) a 3Q bond order of the strength and sign fixed by experiment (or by the Lab 19 machinery), and (iii) a pairing kernel $V = V_{\rm sf} + V_{\rm bo} + V_{\rm ph}$: what are the leading eigenvalues and irreps of the linearised gap equation on the reconstructed Fermi surface, how close are the first few channels, and does the answer change qualitatively when the bond order is switched off (as under pressure)? Several groups have studied related problems with FRG, RPA and DFT-based electron–phonon calculations since 2021: **search arXiv for the latest work before starting, and reformulate the question around what is genuinely missing**. Do not assume that any experimental claim about the gap symmetry is settled.

### Plan, step by step (with checkpoints and the expected numbers at each)
1. **Reproduce Lab 20.** Square lattice: leading $B_{1g}$ with $\lambda = 1.864$ at the lab parameters. Triangular lattice: degenerate $E_2$ pair with $\lambda = 0.1133$ at $U\chi_0^{\max} = 0.8$, and the A2 channel overtaking at 0.9. *Checkpoint:* same numbers to three digits.
2. **Three-band kagome RPA.** Generalise `chi0_grid` to the sublattice-resolved $\chi^0_{ss',tt'}(\mathbf q)$ with band projectors; implement the multi-orbital RPA vertices (Graser et al. 2009 give the bookkeeping). *Checkpoint:* at the p-type vHs, the inter-patch spin bubble is strongly suppressed (Problem 20.9) and the leading channel depends on $V/U$, in qualitative agreement with Kiesel, Platt and Thomale (2013) and Wang et al. (2013).
3. **Fold to the 2×2 supercell.** Add the bond order $\Delta$ of Lab 19 (both signs) and recompute the Fermi surface and $\chi^0$ in the 12-band (or larger) supercell basis. *Checkpoint:* with $\Delta\to0$ the supercell results reproduce step 2 exactly (a strong test of the folding).
4. **Wannier model.** Replace the tight-binding bands by a V-$d$/Sb-$p$ Wannier model (Chapter 16). *Checkpoint:* the vHs energies and the Sb pocket at $\Gamma$ match DFT.
5. **Pairing kernel.** Build $V_{\rm sf}$ (RPA, Eq. 20.13 generalised), $V_{\rm bo}$ (charge/bond fluctuations from $V$), and, optionally, $V_{\rm ph}$ from DFPT. Solve Eq. (20.6) for the leading 6–8 eigenvalues, classify by irreps of the point group that survives the charge order. *Checkpoint:* eigenvectors transform as clean irreps (character within $10^{-3}$ of an integer, as in Lab 20).
6. **Scan.** Vary $\Delta$ from 0 to the experimental value, $U$ and $V$ within cRPA ranges, and electron count. Produce a map of leading channels with the gap between the first and second eigenvalue as a measure of robustness.
7. **Observables.** For the leading channels compute the low-$T$ superfluid density, specific heat and thermal conductivity in the clean limit, so that the result can be compared with data without claiming more than the comparison allows.

### What makes it publishable (the new result, figures the paper needs)
A controlled answer to "which channel leads, and by how much" *inside* the charge order, with the $\Delta\to0$ limit as a built-in control, is the new piece. Figures: reconstructed Fermi surface coloured by sublattice; leading eigenvalues versus $\Delta$ and versus $V/U$; gap functions of the two or three leading channels on the Fermi surface; predicted thermodynamic signatures. A clear negative result (for example "no channel is separated by more than 10 % from the next anywhere in the physical parameter range") is also worth reporting if it is properly converged.

### Risks, controls and how to know you are wrong
- *RPA double counting and vertex choice:* the singlet vertex of Eq. (20.13) is not unique beyond second order; compare with the bare second-order (Kohn–Luttinger) kernel and state which you use.
- *Fermi-surface discretisation* in a folded 2×2 zone with small pockets: converge the number of patches and check that the $\Delta\to0$ limit is reproduced.
- *Symmetry lowering:* if the bond order breaks $C_6$ (for example with 2×2×2 stacking, or nematicity, Chapter 21), $E_2$ splits; track how much.
- *Overclaiming:* mean-field $\lambda$ values do not give $T_c$; quote ratios and trends.
- If your leading channel changes with an unconverged parameter, you do not yet have a result.

### Starting point in this repository (which lab to extend and how)
Extend `code/labs/ch20_unconventional_sc.py`: keep `fermi_surface`, `gap_eigen` and the irrep projectors; replace `chi0_grid` by a sublattice-resolved version using the kagome bands from `scslib` (as in Lab 19, part B); reuse the 2×2 supercell construction of `code/labs/ch19_density_waves.py` to insert the bond order. The multi-orbital RPA follows [Chapter 17](ch17-rpa-instabilities.md); the Wannier input follows [Chapter 16](ch16-ab-initio-downfolding.md).

## Further reading

- J. Bardeen, L. N. Cooper and J. R. Schrieffer, *Phys. Rev.* **108**, 1175 (1957) — BCS theory.
- L. P. Gor'kov, *Sov. Phys. JETP* **7**, 505 (1958) — the Green-function formulation of superconductivity.
- W. Kohn and J. M. Luttinger, *Phys. Rev. Lett.* **15**, 524 (1965) — superconductivity from repulsion.
- N. F. Berk and J. R. Schrieffer, *Phys. Rev. Lett.* **17**, 433 (1966) — spin fluctuations suppress $s$-wave pairing.
- D. J. Scalapino, E. Loh and J. E. Hirsch, *Phys. Rev. B* **34**, 8190 (1986) — $d$-wave pairing near a spin-density-wave instability.
- D. J. Scalapino, *Rev. Mod. Phys.* **84**, 1383 (2012) — a common thread: the pairing interaction for unconventional superconductors.
- M. Sigrist and K. Ueda, *Rev. Mod. Phys.* **63**, 239 (1991) — the symmetry classification of unconventional superconducting states.
- C. C. Tsuei and J. R. Kirtley, *Rev. Mod. Phys.* **72**, 969 (2000) — phase-sensitive tests of $d$-wave pairing in the cuprates.
- S. Graser, T. A. Maier, P. J. Hirschfeld and D. J. Scalapino, *New J. Phys.* **11**, 025016 (2009) — multi-orbital RPA pairing calculations.
- S. Raghu, S. A. Kivelson and D. J. Scalapino, *Phys. Rev. B* **81**, 224505 (2010) — controlled weak-coupling (Kohn–Luttinger) pairing in the Hubbard model.
- R. Nandkishore, L. S. Levitov and A. V. Chubukov, *Nature Physics* **8**, 158 (2012) — chiral superconductivity near van Hove filling on the honeycomb lattice.
- M. L. Kiesel, C. Platt, W. Hanke, D. A. Abanin and R. Thomale, *Phys. Rev. B* **86**, 020507 (2012) — competing orders on the doped honeycomb lattice.
- M. L. Kiesel, C. Platt and R. Thomale, *Phys. Rev. Lett.* **110**, 126405 (2013); W.-S. Wang, Z.-Z. Li, Y.-Y. Xiang and Q.-H. Wang, *Phys. Rev. B* **87**, 115135 (2013) — the kagome Hubbard model at van Hove filling.
- A. P. Mackenzie and Y. Maeno, *Rev. Mod. Phys.* **75**, 657 (2003); A. Pustogow et al., *Nature* **574**, 72 (2019) — Sr2RuO4, and the NMR result that overturned the long-standing chiral-triplet interpretation.
- S. Ran et al., *Science* **365**, 684 (2019) — spin-triplet superconductivity candidate UTe2.
- N. Read and D. Green, *Phys. Rev. B* **61**, 10267 (2000); A. Yu. Kitaev, *Physics-Uspekhi* **44**, 131 (2001); L. Fu and C. L. Kane, *Phys. Rev. Lett.* **100**, 096407 (2008) — topological superconductivity and Majorana modes.
- D. F. Agterberg et al., *Annu. Rev. Condens. Matter Phys.* **11**, 231 (2020) — the physics of pair-density waves.
- H. Chen et al., *Nature* **599**, 222 (2021) — roton pair-density wave reported in CsV3Sb5.
- T. Neupert, M. M. Denner, J.-X. Yin, R. Thomale and M. Z. Hasan, *Nature Physics* **18**, 137 (2022) — review of charge order and superconductivity in kagome materials.
