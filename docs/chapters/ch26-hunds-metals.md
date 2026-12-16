# Chapter 26 — Hund's metals

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch26-hunds-metals/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch26-hunds-metals/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive the Kanamori Hamiltonian (intra-orbital $U$, inter-orbital $U'$, Hund's exchange $J$, spin flip and pair hopping) from the general two-body Coulomb operator, and prove the rotational-invariance condition $U' = U - 2J$.
    - Rewrite it in terms of $N$, $\mathbf{S}^2$ and $\mathbf{L}^2$, read off Hund's first two rules, and compute atomic multiplets of $e_g$ and $t_{2g}$ shells.
    - Derive the filling-dependent effective Coulomb repulsion $U_{\rm eff} = U - 3J$ (away from half filling) versus $U + (M-1)J$ (at half filling): the "Janus face" of $J$.
    - Explain why $J$ simultaneously suppresses coherence (low Kondo scale, spin freezing, bad-metal transport) and pushes the Mott transition to larger $U$, and how it decouples orbitals (orbital-selective physics).
    - Assess Sr$_2$RuO$_4$, iron pnictides/chalcogenides and, cautiously, kagome FeGe/CoSn/FeSn as Hund's metals, and design an ab initio study that places a family of materials on the Hund's-metal map.

**Prerequisites:** Chapters [1](ch01-second-quantisation.md), [8](ch08-anderson-kondo.md), [13](ch13-slave-particles.md), [14](ch14-dmft.md), [16](ch16-ab-initio-downfolding.md), [25](ch25-mott-physics.md) · **Lab:** `code/labs/ch26_hunds_metals.py` · **Test beds:** $t_{2g}$ and $e_g$ ions, Sr$_2$RuO$_4$/Ca$_2$RuO$_4$, FeSe and BaFe$_2$As$_2$ layers, kagome FeGe, FeSn, CoSn

Conventions: $\hbar = k_B = 1$. Orbital index $m = 1\dots M$ for $M$ degenerate orbitals, spin $\sigma$; $n_{m\sigma} = d^\dagger_{m\sigma}d_{m\sigma}$, $n_m = n_{m\uparrow} + n_{m\downarrow}$, $N = \sum_m n_m$. "Half filling" of the shell means $N = M$. All orbitals are real (cubic harmonics), which makes all interaction matrix elements real.

## 26.1 From the Coulomb operator to the Kanamori Hamiltonian

### 26.1.1 The general two-body interaction

For a set of localised orbitals $\phi_m(\mathbf{r})$ (Wannier functions of a transition-metal $d$ shell, [Chapter 16](ch16-ab-initio-downfolding.md)), the screened Coulomb interaction is

$$
H_{\rm int} = \frac12\sum_{mm'm''m'''}\sum_{\sigma\sigma'} U_{mm'm''m'''}\;
d^\dagger_{m\sigma}d^\dagger_{m'\sigma'}d_{m'''\sigma'}d_{m''\sigma},
\tag{26.1}
$$

$$
U_{mm'm''m'''} = \int\mathrm{d}\mathbf{r}\,\mathrm{d}\mathbf{r}'\;
\phi_m^*(\mathbf{r})\phi_{m'}^*(\mathbf{r}')\,W(\mathbf{r}-\mathbf{r}')\,\phi_{m''}(\mathbf{r})\phi_{m'''}(\mathbf{r}'),
$$

where $W$ is the (partially, e.g. cRPA) screened interaction. Note the index order: $m$ and $m''$ share the coordinate $\mathbf{r}$, $m'$ and $m'''$ share $\mathbf{r}'$.

**Kanamori's approximation** (J. Kanamori, *Prog. Theor. Phys.* **30**, 275 (1963)) keeps only matrix elements with at most two distinct orbital indices. For $M$ degenerate real orbitals there are four types:

| type | indices | value |
|---|---|---|
| intra-orbital | $m=m'=m''=m'''$ | $U$ |
| inter-orbital direct | $m = m''\neq m' = m'''$ | $U'$ |
| exchange | $m = m'''\neq m' = m''$ | $J$ |
| pair hopping | $m = m'\neq m'' = m'''$ | $J'$ |

For real orbitals $J' = J$ (both equal $\int\phi_m\phi_{m'}\,W\,\phi_m\phi_{m'}$). Terms with three or four distinct indices are not zero in general (they matter for $e_g$-$t_{2g}$ mixing in the full $d$ shell), but they vanish within a degenerate $t_{2g}$ or $e_g$ manifold in cubic symmetry up to small corrections; Problem 26.7 discusses when they matter.

### 26.1.2 Term by term

**(a) Intra-orbital.** With all four indices equal to $m$:

$$
\frac12 U\sum_{\sigma\sigma'} d^\dagger_{m\sigma}d^\dagger_{m\sigma'}d_{m\sigma'}d_{m\sigma}.
$$

The terms with $\sigma = \sigma'$ vanish ($d_{m\sigma}d_{m\sigma}=0$). The two terms with $\sigma\neq\sigma'$ are equal (swap both pairs: two sign changes), and $d^\dagger_{m\uparrow}d^\dagger_{m\downarrow}d_{m\downarrow}d_{m\uparrow} = n_{m\uparrow}n_{m\downarrow}$. Result: $U n_{m\uparrow}n_{m\downarrow}$.

**(b) Inter-orbital direct.** With $m''=m$, $m'''=m'$, $m\neq m'$:

$$
\frac12\sum_{m\neq m'}U'\sum_{\sigma\sigma'}d^\dagger_{m\sigma}d^\dagger_{m'\sigma'}d_{m'\sigma'}d_{m\sigma}
= \frac12\sum_{m\neq m'}U'\sum_{\sigma\sigma'}n_{m\sigma}n_{m'\sigma'}
= U'\sum_{m<m'}n_m n_{m'} .
$$

**(c) Exchange.** With $m''=m'$, $m'''=m$, the operator is $d^\dagger_{m\sigma}d^\dagger_{m'\sigma'}d_{m\sigma'}d_{m'\sigma}$. For $\sigma = \sigma'$, moving $d_{m\sigma}$ to the left of $d_{m'\sigma}$ gives a minus sign, so the operator equals $-n_{m\sigma}n_{m'\sigma}$. For $\sigma\neq\sigma'$, anticommute $d_{m\sigma'}$ past $d^\dagger_{m'\sigma'}$ (different modes, one sign):

$$
d^\dagger_{m\sigma}d^\dagger_{m'\sigma'}d_{m\sigma'}d_{m'\sigma} = -\,d^\dagger_{m\sigma}d_{m\sigma'}\;d^\dagger_{m'\sigma'}d_{m'\sigma}.
$$

For $\sigma=\uparrow$, $\sigma' = \downarrow$ this is $-S^+_mS^-_{m'}$ with $S^+_m = d^\dagger_{m\uparrow}d_{m\downarrow}$. Summing over ordered pairs $(m, m')$ and both spin orderings, each unordered pair gets $2(S^+_mS^-_{m'} + S^-_mS^+_{m'})$, which with the prefactor $\tfrac12 J$ gives

$$
-J\sum_{m<m'}\sum_\sigma n_{m\sigma}n_{m'\sigma}\;-\;J\sum_{m<m'}\left(d^\dagger_{m\uparrow}d_{m\downarrow}d^\dagger_{m'\downarrow}d_{m'\uparrow} + \mathrm{h.c.}\right).
$$

**(d) Pair hopping.** With $m'=m$, $m'''=m''$, $m\neq m''$: only $\sigma\neq\sigma'$ survives, the two spin orders are equal, and

$$
J'\sum_{m\neq m''}d^\dagger_{m\uparrow}d^\dagger_{m\downarrow}d_{m''\downarrow}d_{m''\uparrow} .
$$

**Collecting**, the Kanamori Hamiltonian is

$$
\boxed{
\begin{aligned}
H_K ={}& U\sum_m n_{m\uparrow}n_{m\downarrow}
+ U'\sum_{m<m'}\sum_{\sigma}n_{m\sigma}n_{m'\bar\sigma}
+ (U'-J)\sum_{m<m'}\sum_\sigma n_{m\sigma}n_{m'\sigma}\\
&- J\sum_{m\neq m'}d^\dagger_{m\uparrow}d_{m\downarrow}d^\dagger_{m'\downarrow}d_{m'\uparrow}
+ J\sum_{m\neq m'}d^\dagger_{m\uparrow}d^\dagger_{m\downarrow}d_{m'\downarrow}d_{m'\uparrow}
\end{aligned}}
\tag{26.2}
$$

with $J'=J$. The first line is the "density-density" (Ising-like) part; the second line contains the **spin-flip** and **pair-hopping** terms. Parallel spins in different orbitals feel $U' - J$, antiparallel spins $U'$: the exchange hole lowers the repulsion of parallel spins.

### 26.1.3 Rotational invariance: $U' = U - 2J$

In a spherical atom (and to good approximation within a cubic $t_{2g}$ or $e_g$ manifold) the interaction is invariant under rotations that mix degenerate orbitals. Take two degenerate orbitals $a = d_{xz}$, $b = d_{yz}$. A rotation by $45^\circ$ about $z$ maps $a\to a' = (a - b)/\sqrt2$, and $a'$ must have the same self-interaction $U$. Compute $U_{a'a'a'a'}$ for real orbitals:

$$
\begin{aligned}
U_{a'a'a'a'} &= \frac14\int\!\!\int [a - b]^2(\mathbf{r})\,W\,[a - b]^2(\mathbf{r}')\\
&= \frac14\int\!\!\int\left[a^2 + b^2 - 2ab\right](\mathbf{r})\,W\,\left[a^2 + b^2 - 2ab\right](\mathbf{r}') .
\end{aligned}
$$

Expanding: $a^2\!\cdot\! a^2\to U$, $b^2\!\cdot\! b^2\to U$, $a^2\!\cdot\! b^2$ and $b^2\!\cdot\! a^2\to U'$ each, $(2ab)\!\cdot\!(2ab)\to 4J$. The cross terms $a^2\!\cdot\!ab$ vanish because $ab = d_{xz}d_{yz}\propto xyz^2$ is odd under the mirror $x\to -x$ while $a^2$ is even. Hence

$$
U = \frac14\left(2U + 2U' + 4J\right) = \frac{U + U'}{2} + J
\quad\Longrightarrow\quad
\boxed{U' = U - 2J}
\tag{26.3}
$$

We use Eq. (26.3) throughout. Typical cRPA values for $3d$ and $4d$ $t_{2g}$ manifolds are $U$ of a few eV and $J\approx 0.3$–$0.9$ eV, with $J/U$ commonly in the range $0.1$–$0.2$ (the precise values depend on the Wannier window and screening scheme, [Chapter 16](ch16-ab-initio-downfolding.md)). $J$ is much less screened than $U$ because it is an exchange integral of short-range charge distributions.

!!! warning "Common mistake"
    Using a density-density (Ising) Hund's term because it is cheaper in QMC breaks spin-rotation symmetry. The lab shows the consequence for $t_{2g}^2$: with only density-density terms the ground level contains the $S_z = \pm1$ members of the triplet (6 states) but not $S_z = 0$, which is pushed to $U' = U - 2J$. Spin-freezing temperatures, quasiparticle weights and magnetic anisotropies can change quantitatively with this choice. If you must use it, say so and test against the full form.

### 26.1.4 The Kanamori Hamiltonian in terms of $N$, $\mathbf{S}$ and $\mathbf{L}$

Use two identities. First, for any two orbitals,

$$
\sum_\sigma n_{m\sigma}n_{m'\sigma} = 2S^z_mS^z_{m'} + \tfrac12 n_m n_{m'},
\tag{26.4}
$$

which follows from $n_\uparrow n'_\uparrow + n_\downarrow n'_\downarrow = \tfrac12[(n_\uparrow - n_\downarrow)(n'_\uparrow - n'_\downarrow) + (n_\uparrow + n_\downarrow)(n'_\uparrow + n'_\downarrow)]$. Therefore the parallel-spin density term plus the spin flip combine into a Heisenberg form:

$$
-J\sum_{m<m'}\sum_\sigma n_{m\sigma}n_{m'\sigma} - J\sum_{m<m'}(S^+_mS^-_{m'} + \mathrm{h.c.})
= -2J\sum_{m<m'}\mathbf{S}_m\cdot\mathbf{S}_{m'} - \frac{J}{2}\sum_{m<m'}n_m n_{m'} .
\tag{26.5}
$$

Second, $\mathbf{S}^2 = \sum_m\mathbf{S}_m^2 + 2\sum_{m<m'}\mathbf{S}_m\cdot\mathbf{S}_{m'}$ with $\mathbf{S}_m^2 = \tfrac34(n_m - 2n_{m\uparrow}n_{m\downarrow})$, and $\sum_{m<m'}n_mn_{m'} = \tfrac12[N^2 - \sum_m n_m^2]$ with $n_m^2 = n_m + 2n_{m\uparrow}n_{m\downarrow}$. Inserting these into Eq. (26.2) eliminates all $n_m n_{m'}$ and $\mathbf{S}_m\cdot\mathbf{S}_{m'}$ in favour of $N$ and $\mathbf{S}^2$; what is left (the intra-orbital doublon count and pair hopping) assembles, for the $t_{2g}$ shell with its effective orbital angular momentum $l = 1$, into $\mathbf{L}^2$. The result (A. Georges, L. de' Medici and J. Mravlje, *Annu. Rev. Condens. Matter Phys.* **4**, 137 (2013)) is

$$
H_K^{t_{2g}} = (U - 3J)\frac{N(N-1)}{2} - 2J\,\mathbf{S}^2 - \frac{J}{2}\mathbf{L}^2 + \frac52 J N .
\tag{26.6}
$$

The spin part of this derivation is carried out in Problem 26.2. Equation (26.6) is checked against exact diagonalisation in the lab for every multiplet of $t_{2g}^2$ and $t_{2g}^3$.

### 26.1.5 Hund's rules and the multiplets

Equation (26.6) contains Hund's first two rules as statements about energies:

1. **Maximise $S$** — the term $-2J\mathbf{S}^2$ favours the largest total spin compatible with the Pauli principle.
2. **Then maximise $L$** — among states of maximal $S$, $-\tfrac{J}{2}\mathbf{L}^2$ favours the largest $L$.

(The third rule, on spin-orbit coupling, is absent because $H_K$ has no $\lambda\,\mathbf{L}\cdot\mathbf{S}$; in $4d$ and $5d$ systems SOC must be added, [Chapter 31](ch31-topology-correlations.md).)

The $t_{2g}^2$ multiplets follow by inserting $(N, S, L)$:

| term | $S$ | $L$ | degeneracy | $E$ from Eq. (26.6) |
|---|---|---|---|---|
| $^3T_1$ | 1 | 1 | $3\times3 = 9$ | $(U-3J) - 4J - J + 5J = U - 3J$ |
| $^1T_2 + {}^1E$ | 0 | 2 | $1\times5 = 5$ | $(U-3J) - 3J + 5J = U - J$ |
| $^1A_1$ | 0 | 0 | 1 | $(U-3J) + 5J = U + 2J$ |

and $t_{2g}^3$: $^4A_2$ ($S = 3/2$, $L = 0$, 4 states) at $3U - 9J$; $^2E + {}^2T_1$ ($S = 1/2$, $L = 2$, 10 states) at $3U - 6J$; $^2T_2$ ($S=1/2$, $L = 1$, 6 states) at $3U - 4J$. Degeneracies add up to $\binom{6}{2} = 15$ and $\binom{6}{3}=20$. The lab output reproduces each line:

```text
M = 3 orbitals, U = 1.0, J = 0.15  (U' = U - 2J)
  N=2: +0.550(x9, S=1.0), +0.850(x5, S=0.0), +1.300(x1, S=0.0)
  N=3: +1.650(x4, S=1.5), +2.100(x10, S=0.5), +2.400(x6, S=0.5)
```

For the $e_g$ pair ($M=2$) the corresponding $N = 2$ levels are $^3A_2$ at $U - 3J$ (3 states), $^1E$ at $U - J$ (2) and $^1A_1$ at $U + J$ (1); the lab prints `+0.550(x3, S=1.0), +0.850(x2, S=0.0), +1.150(x1, S=0.0)`.

![t2g^2 spectrum versus J/U for the full Kanamori interaction (left) and for the density-density approximation (right). The full form gives three SU(2) multiplets with degeneracies 9, 5, 1; the density-density form gives levels U-3J (6), U-2J (6), U (3).](../figures/ch26/multiplets_t2g2.png)

## 26.2 The Janus face of Hund's coupling

### 26.2.1 Atomic charge gap at every filling

The atomic charge gap, the atomic analogue of Eq. (25.1) of [Chapter 25](ch25-mott-physics.md),

$$
\Delta_{\rm at}(N) = E_0(N+1) + E_0(N-1) - 2E_0(N),
\tag{26.7}
$$

controls the Mott tendency: in DMFT the critical $U_c$ for the Mott transition at filling $N$ scales roughly as $U_c\propto W$ once $\Delta_{\rm at}\sim W$. We now compute $E_0(N)$ for $M$ degenerate orbitals.

**Below half filling ($N\le M$).** Hund's first rule puts all $N$ electrons in different orbitals with parallel spins. This high-spin state ($S = N/2$, $S_z = S$) is an exact eigenstate of $H_K$ (the spin-flip and pair-hopping terms annihilate it), with energy from the density-density part: every pair has $U' - J = U - 3J$,

$$
E_0(N) = (U - 3J)\frac{N(N-1)}{2},\qquad N\le M.
\tag{26.8}
$$

**Above half filling ($N = M + k$, $0 < k\le M$).** Fill all $M$ orbitals with spin up and add $k$ spin-down electrons. The up-up pairs give $(U-3J)M(M-1)/2$, the down-down pairs $(U-3J)k(k-1)/2$, each down electron meets its own orbital's up electron ($U$) and $M-1$ other up electrons ($U' = U - 2J$ each):

$$
E_0(M+k) = (U-3J)\left[\frac{M(M-1)}{2} + \frac{k(k-1)}{2}\right] + kU + k(M-1)(U - 2J).
\tag{26.9}
$$

**Charge gap away from half filling.** For $2\le N\le M-1$, all three energies in Eq. (26.7) follow Eq. (26.8):

$$
\begin{aligned}
\Delta_{\rm at}(N) &= (U-3J)\left[\frac{(N+1)N}{2} + \frac{(N-1)(N-2)}{2} - N(N-1)\right]\\
&= (U-3J)\cdot\frac{N^2 + N + N^2 - 3N + 2 - 2N^2 + 2N}{2} = U - 3J .
\end{aligned}
\tag{26.10}
$$

The same result holds for $N=1$ ($E_0(0) = E_0(1) = 0$, $E_0(2) = U-3J$) and, by particle-hole symmetry, for every $N\neq M$.

**Charge gap at half filling.** Using Eq. (26.9) with $k=1$ and Eq. (26.8) with $N = M, M-1$:

$$
\begin{aligned}
E_0(M+1) - E_0(M) &= U + (M-1)(U-2J) = MU - 2(M-1)J,\\
E_0(M) - E_0(M-1) &= (U-3J)(M-1),\\
\Delta_{\rm at}(M) &= MU - 2(M-1)J - (M-1)U + 3(M-1)J = U + (M-1)J .
\end{aligned}
\tag{26.11}
$$

So

$$
\boxed{U_{\rm eff} =
\begin{cases}
U + (M-1)J, & N = M \text{ (half filling)},\\
U - 3J, & N \neq M .
\end{cases}}
\tag{26.12}
$$

For $t_{2g}$ ($M=3$) and $J/U = 0.15$ the lab prints `N=3: 1.300U` versus `0.550U` for all other fillings: Hund's coupling more than doubles the ratio of the half-filled to non-half-filled charge gaps.

![Atomic charge gap versus J/U for M = 2 (left) and M = 3 (right) degenerate orbitals with the full Kanamori interaction. Solid: half filling; dashed: all other fillings. Dotted and dash-dotted lines: U + (M-1)J and U - 3J.](../figures/ch26/janus_charge_gap.png)

### 26.2.2 Consequence 1: $J$ moves the Mott transition

Because $U_c$ for the Mott transition is set by $\Delta_{\rm at}$ compared with the bandwidth, Eq. (26.12) implies

- at half filling, $J$ **lowers** the critical $U_c$ (the system is more easily Mott insulating);
- away from half filling, $J$ **raises** $U_c$ (the system resists Mott localisation).

DMFT confirms this trend quantitatively (L. de' Medici, J. Mravlje and A. Georges, *Phys. Rev. Lett.* **107**, 256401 (2011)): for three orbitals with two electrons, $U_c$ grows with $J$, while at three electrons it drops.

### 26.2.3 Consequence 2: $J$ kills coherence

The second face is subtler. Away from half filling, at $U$ well below the (now larger) $U_c$, $J$ nevertheless makes the metal *more* correlated: smaller quasiparticle weight $Z$, much lower coherence temperature $T_{\rm coh}$, large fluctuating local moments, and bad-metal transport above $T_{\rm coh}$. The origin is the Kondo-like screening of the atomic multiplet by the conduction electrons ([Chapter 8](ch08-anderson-kondo.md)):

1. **Fewer degenerate states to resonate between.** At $J=0$ the atomic ground manifold for $N=2$, $M=3$ is all 15 two-electron states at energy $U$ — an SU(6)-like degeneracy, for which the Kondo scale is enhanced (for an SU($\mathcal{N}$) Kondo model $T_K\sim D\exp[-1/(\mathcal{N}\rho J_K)]$). Hund's coupling selects the 9-fold $^3T_1$ multiplet, reducing the effective degeneracy.

2. **Larger spin is harder to screen.** Projecting the hybridisation onto a high-spin multiplet of spin $S$ (Schrieffer-Wolff, Chapter 8) gives an effective Kondo coupling per screening channel reduced by a factor of order $1/(2S)$; since $T_K$ depends exponentially on $1/(\rho J_K)$, the Kondo scale is suppressed exponentially in $S$ (A. H. Nevidomskyy and P. Coleman, *Phys. Rev. Lett.* **103**, 147205 (2009)).

3. **Orbital fluctuations are blocked.** Moving charge between orbitals costs Hund's energy (Section 26.3), so the orbital degrees of freedom are quenched only at a higher scale than the spin; spin and orbital screening separate, with $T_K^{\rm spin}\ll T_K^{\rm orb}$ (K. M. Stadler, Z. P. Yin, J. von Delft, G. Kotliar and A. Weichselbaum, *Phys. Rev. Lett.* **115**, 136401 (2015)).

The combination — a metal far from the Mott transition that is nevertheless strongly correlated — is the **Hund's metal**. The concept emerged from DFT+DMFT work on iron pnictides (K. Haule and G. Kotliar, *New J. Phys.* **11**, 025021 (2009); Z. P. Yin, K. Haule and G. Kotliar, *Nat. Mater.* **10**, 932 (2011)) and ruthenates (J. Mravlje *et al.*, *Phys. Rev. Lett.* **106**, 096401 (2011)), and is reviewed by Georges, de' Medici and Mravlje (2013).

!!! note "Definition used in this course"
    A **Hund's metal** is a multi-orbital metal with filling $N\neq M$ (typically $N = M\pm 1$ or $M\pm 2$) whose correlation strength (small $Z$, low $T_{\rm coh}$, large paramagnetic local moment) is controlled mainly by $J$ rather than by proximity to a Mott transition. The operational test: increasing $J$ at fixed $U$ makes the metal more correlated, while increasing $U$ at fixed $J$ does not bring it close to a Mott insulator.

The lab gives a toy version of both faces. An impurity with three orbitals, each hybridised with one bath site (12 spin-orbitals), is diagonalised at fixed impurity filling $n_{\rm imp}=2$ (bath level tuned with a root finder) and at $n_{\rm imp}=3$. The lowest excitation energy of the cluster serves as a crude proxy for the coherence scale:

```text
N_imp = 2 (Hund's metal side):
  J/U=0.000: lowest excitation 0.3991U, <S_imp^2> = 1.127, n_imp = 2.000
  J/U=0.125: lowest excitation 0.3261U, <S_imp^2> = 1.480, n_imp = 2.000
  J/U=0.250: lowest excitation 0.2849U, <S_imp^2> = 1.750, n_imp = 2.000
N_imp = 3 (half filling):
  J/U=0.000: lowest excitation 0.4008U, <S_imp^2> = 1.268, n_imp = 3.000
  J/U=0.250: lowest excitation 0.1930U, <S_imp^2> = 2.340, n_imp = 3.000
```

At two electrons $J$ lowers the excitation scale by about 30 % between $J=0$ and $J = 0.25U$ and raises the local moment, even though the atomic charge gap at this filling *decreases* from $U$ to $0.25U$. A one-bath-site cluster cannot show exponential suppression or a true Kondo scale; the project at the end of the chapter says how to do this properly.

![Toy three-orbital Anderson cluster with one bath site per orbital. Left: lowest excitation energy (a proxy for the coherence scale) versus J/U at fixed impurity filling 2 and 3. Right: local moment of the impurity.](../figures/ch26/cluster_coherence_proxy.png)

### 26.2.4 Spin freezing

In the paramagnetic phase of the three-orbital Hubbard model at $N\approx 2$, CTQMC-DMFT finds a crossover line in the $(U, n)$ plane beyond which the local spin-spin correlation function $\langle S^z(\tau)S^z(0)\rangle$ no longer decays at $\tau = \beta/2$: the local moment appears "frozen" on the time scale $1/T$ (P. Werner, E. Gull, M. Troyer and A. J. Millis, *Phys. Rev. Lett.* **101**, 166405 (2008)). Near this line the self-energy on the Matsubara axis behaves as

$$
-\mathrm{Im}\,\Sigma(i\omega_n)\propto\omega_n^{\alpha},\qquad \alpha\approx\tfrac12,
\tag{26.13}
$$

instead of the Fermi-liquid $\alpha = 1$. The $\sqrt{\omega}$ regime is an intermediate-energy feature: at low enough $T$ the system eventually forms a Fermi liquid with a very small $T_{\rm coh}$. The spin-freezing crossover and the Hund's-metal incoherent regime are two descriptions of the same phenomenon: local moments that are screened only at very low temperature. Proposals that fluctuations near the spin-freezing line help unconventional superconductivity exist and are discussed in [Chapter 20](ch20-unconventional-sc.md).

!!! tip "How to diagnose Hund's-metal behaviour in a DMFT calculation"
    1. Compare $Z$ at $J=0$ and at the cRPA $J$ for fixed $U$: a Hund's metal shows a large drop.
    2. Plot $-\mathrm{Im}\,\Sigma(i\omega_n)$ on a log-log scale and look for an intermediate power $\approx 0.5$.
    3. Compute the local spin susceptibility $\chi_{\rm loc}(T) = \int_0^\beta\langle S^z(\tau)S^z(0)\rangle\,\mathrm{d}\tau$: Curie-like $\chi\sim\mu_{\rm eff}^2/T$ over a wide range indicates unscreened moments.
    4. Check that the same $U$ with $J$ at half filling gives a Mott insulator, while at the actual filling it does not.

## 26.3 Orbital decoupling and orbital-selective physics

### 26.3.1 The cost of inter-orbital charge fluctuations

Consider the half-filled high-spin state $\vert\uparrow,\uparrow,\dots,\uparrow\rangle$ of $M$ orbitals and move one electron from orbital $m'$ into orbital $m$, flipping its spin (the only way to put it there). Before: $E_0(M) = (U - 3J)M(M-1)/2$. After: $M-1$ up electrons in all orbitals except $m'$, plus a down electron in $m$:

$$
\begin{aligned}
E_{\rm after} &= (U-3J)\frac{(M-1)(M-2)}{2} + U + (M-2)(U - 2J),\\
E_{\rm after} - E_0(M) &= -(M-1)(U-3J) + U + (M-2)U - 2(M-2)J\\
&= 3(M-1)J - 2(M-2)J = (M+1)J .
\end{aligned}
\tag{26.14}
$$

The $U$'s cancel: inter-orbital charge transfer costs only Hund's energy, $(M+1)J$ ($4J$ for $t_{2g}$, $3J$ for $e_g$). In the metal, hopping processes that move electrons between orbitals on a site (via the lattice) are therefore suppressed relative to processes within one orbital. The orbitals **decouple**: each behaves as an almost independent single-band Hubbard model, coupled to the others mainly through the spin (L. de' Medici, *Phys. Rev. B* **83**, 205112 (2011)).

### 26.3.2 Orbital-selective Mott physics

Decoupled orbitals with different bandwidths, crystal-field energies or fillings localise at different $U$. In the extreme case some orbitals are Mott insulating while others remain metallic: the **orbital-selective Mott phase** (OSMP), first proposed for Ca$_{2-x}$Sr$_x$RuO$_4$ (V. I. Anisimov *et al.*, *Eur. Phys. J. B* **25**, 191 (2002)) and studied systematically in model DMFT (A. Koga, N. Kawakami, T. M. Rice and M. Sigrist, *Phys. Rev. Lett.* **92**, 216402 (2004)). Short of an OSMP, Hund's metals show strongly **orbital-differentiated** mass enhancements: in iron chalcogenides the $d_{xy}$ orbital (narrowest, closest to half filling) is the most renormalised (L. de' Medici, G. Giovannetti and M. Capone, *Phys. Rev. Lett.* **112**, 177001 (2014); M. Yi *et al.*, *Phys. Rev. Lett.* **110**, 067003 (2013) on a temperature-induced crossover toward orbital-selective behaviour in $A_x$Fe$_{2-y}$Se$_2$).

A useful slave-spin or RISB picture ([Chapter 13](ch13-slave-particles.md)): each orbital has its own $Z_m$; with $J=0$ inter-orbital fluctuations tie the $Z_m$ together, while with $J>0$ they separate and the most nearly half-filled orbital acquires the smallest $Z_m$.

!!! example "Kagome check"
    In kagome transition-metal compounds the local $d$ orbitals are split by the low-symmetry (often $D_{2h}$ or $C_{2v}$) site environment into five non-degenerate levels, and the kagome flat bands derive from specific orbitals ($d_{xz}/d_{yz}$-like or $d_{xy}/d_{x^2-y^2}$-like, depending on the compound). Orbital decoupling then suggests that a flat-band orbital close to half filling can be strongly renormalised (even orbital-selective Mott-like) while the others stay itinerant. Whether this happens in a given compound is a quantitative question that requires cRPA $U$, $J$ and multi-orbital DMFT, not a symmetry argument.

## 26.4 Materials

### 26.4.1 Sr$_2$RuO$_4$ — the cleanest Hund's metal

Ru$^{4+}$ is $4d^4$: four electrons in the $t_{2g}$ shell, i.e. $N = M + 1$ for $M=3$. The material is a quasi-2D Fermi liquid below about 25 K with three Fermi-surface sheets ($\alpha$, $\beta$ from $d_{xz/yz}$, $\gamma$ from $d_{xy}$) whose masses are enhanced by factors of roughly 3–5.5 over band theory, $d_{xy}$ being heaviest (A. P. Mackenzie and Y. Maeno, *Rev. Mod. Phys.* **75**, 657 (2003)). The $4d$ orbitals are extended and $U$ is only moderate (a few eV), so the material is far from a Mott transition in the sense of Eq. (26.12) ($U_{\rm eff} = U - 3J$ is small); nevertheless correlations are strong and $T_{\rm coh}$ is low. DFT+DMFT with the cRPA-scale $J\approx 0.4$ eV reproduces the masses and the coherence-incoherence crossover, and fails to do so at $J=0$ (Mravlje *et al.* 2011). Correlations also enhance the effective spin-orbit splitting near the Fermi level, as seen in high-resolution ARPES (A. Tamai *et al.*, *Phys. Rev. X* **9**, 021048 (2019)).

The sister compound Ca$_2$RuO$_4$ ([Chapter 25](ch25-mott-physics.md)) has the same $d^4$ count but a flattened octahedron: the crystal field fills $d_{xy}$ and leaves the $d_{xz/yz}$ pair half filled, where Eq. (26.12) says $J$ *helps* localisation. The pair Sr$_2$RuO$_4$ / Ca$_2$RuO$_4$ is the Janus effect in two real materials.

### 26.4.2 Iron pnictides and chalcogenides

Fe$^{2+}$ in the FeAs/FeSe layers is nominally $3d^6$, i.e. $N = M+1$ for the full $d$ shell ($M = 5$). DFT+DMFT finds moderate $U$ (a few eV in a $d$-only window) but sizeable $J\approx 0.8$–$0.9$ eV, mass enhancements of 2–5 that are strongly orbital-dependent, and large fluctuating moments seen as a broad local spin response in neutron scattering (Yin, Haule and Kotliar 2011). Correlations increase systematically toward the hole-doped side ($d^{5.5}$ in KFe$_2$As$_2$-type compounds, closer to half filling) and are largest on $d_{xy}$ in the chalcogenides. This filling trend — correlation strength controlled by the distance from $d^5$, not by $U/W$ alone — is a direct signature of the Hund's-metal picture.

!!! warning "Common mistake"
    "Weakly correlated because $U$ is small" is a wrong inference for Hund's metals. An LDA+$U$ argument based on $U/W$ alone will misclassify FeSe or Sr$_2$RuO$_4$. Always compute $J$ and check the filling relative to $M$.

### 26.4.3 Kagome FeGe, FeSn and CoSn — cautious examples

Kagome metals with $3d$ transition-metal kagome layers combine Hund's physics with flat bands:

- **FeSn** has nearly ideal Fe kagome layers, Dirac crossings and flat bands observed in ARPES (M. Kang *et al.*, *Nat. Mater.* **19**, 163 (2020)), and orders antiferromagnetically (ferromagnetic layers stacked antiferromagnetically) well above room temperature.
- **CoSn** is paramagnetic, with flat bands of mixed orbital character somewhat below $E_F$ (M. Kang *et al.*, *Nat. Commun.* **11**, 4004 (2020)).
- **FeGe** orders antiferromagnetically at about 400 K and develops a charge-density wave inside the magnetic phase near 100 K (X. Teng *et al.*, *Nature* **609**, 490 (2022)); the interplay of magnetism, CDW and flat-band van Hove points is under active study ([Chapter 29](ch29-kagome-metals.md)).

Why "cautious": (i) the formal $d$ count of Fe or Co in these intermetallics is ill-defined because of strong covalency with Sn/Ge $p$ states, so placing them on the $N$-versus-$M$ axis of Eq. (26.12) requires an explicit Wannier occupation; (ii) the large ordered moments mean that the paramagnetic Hund's-metal regime is only accessible above $T_N$; (iii) published DMFT studies differ in their choice of window and $J$, and mass enhancements are moderate. These materials are best regarded as **test beds** in which Hund's coupling, flat-band kinetic frustration and magnetism compete, not as established Hund's metals. The research project below turns this caution into a concrete study.

## 26.5 Worked examples

### Worked example 1: $U_{\rm eff}$ for Fe $d^6$ and Mn $d^5$

With five degenerate orbitals, $U = 4$ eV and $J = 0.8$ eV: $d^6$ ($N = M+1$) gives $U_{\rm eff} = U - 3J = 1.6$ eV, whereas $d^5$ ($N = M$) gives $U_{\rm eff} = U + 4J = 7.2$ eV. The factor of 4.5 explains why Mn$^{2+}$ compounds are robust Mott insulators while Fe$^{2+}$ pnictides with similar $U$ are (bad) metals. Real $d$ shells are not five-fold degenerate, but the trend survives crystal-field splittings small compared with $J$.

### Worked example 2: Inter-orbital charge transfer in $e_g^2$

For $M=2$ at half filling, Eq. (26.14) gives $(M+1)J = 3J$. Check directly: $\vert\uparrow,\uparrow\rangle$ has energy $U - 3J$; $\vert\uparrow\downarrow, 0\rangle$ has diagonal energy $U$, and is coupled by pair hopping $J$ to $\vert 0,\uparrow\downarrow\rangle$; the combinations $\vert\uparrow\downarrow,0\rangle\pm\vert 0,\uparrow\downarrow\rangle$ have energies $U\pm J$. The lower one, $U - J$ (one member of $^1E$), lies $2J$ above the triplet; the $3J$ of Eq. (26.14) is the diagonal cost $U - (U-3J)$ before pair hopping mixes the two doublon states. Pair hopping lowers one doublon combination by $J$ and raises the other by $J$, so the true excitation energies are $2J$ and $4J$, bracketing the diagonal estimate.

## Lab 26 — Kanamori atoms, the Janus effect and a coherence proxy

Run from the repository root:

```bash
python3 code/labs/ch26_hunds_metals.py
```

The script builds Jordan-Wigner annihilation operators on the full Fock space ($2^{2M}$ states for $M$ orbitals, $2^{12}$ for the cluster), assembles the Kanamori Hamiltonian Eq. (26.2) with $U' = U - 2J$, and diagonalises it sector by sector. It runs in about 12–15 s on one core and prints 11 `check passed` lines.

**(a) Multiplets.** For $M = 2$ and $M = 3$ at $U=1$, $J = 0.15$ it lists every level with its degeneracy and total spin (from $\langle\mathbf{S}^2\rangle$). Checks: $t_{2g}^2$ levels $U-3J$ (×9), $U - J$ (×5), $U+2J$ (×1); $t_{2g}^3$ levels $3U - 9J$ (×4), $3U-6J$ (×10), $3U - 4J$ (×6); $e_g^2$ levels $U-3J$ (×3), $U-J$ (×2), $U + J$ (×1).

**(b) Janus charge gap.** $\Delta_{\rm at}(N)$ for all $N$ and $J/U\in[0, 0.3]$ (figure above). Checks: half filling equals $U + (M-1)J$ and every other filling $U - 3J$, exactly, for both $M$. Printed at $J/U = 0.15$: $M=2$: `N=1: 0.550U, N=2: 1.150U, N=3: 0.550U`; $M=3$: `N=3: 1.300U` and $0.550U$ otherwise.

**(c) Density-density versus Kanamori.** Printed: `density-density t2g^2 multiplets: +0.550(x6), +0.700(x6), +1.000(x3)`, i.e. $U - 3J$, $U - 2J$, $U$ with degeneracies 6, 6, 3 — the Sz = 0 member of the triplet has been lost from the ground level.

**(d) Coherence proxy.** The three-orbital, one-bath-site-per-orbital cluster described in Section 26.2.3, with hybridisation $V = 0.25U$ and the impurity level tuned (by `brentq`) to keep $n_{\rm imp} = 2$ exactly; at $n_{\rm imp}=3$ the particle-hole symmetric level is used. Checks: $J$ lowers the excitation scale and raises $\langle\mathbf{S}^2_{\rm imp}\rangle$ at $n_{\rm imp}=2$; the filling stays fixed.

**Try this.**

1. Replace the $t_{2g}$ triplet by a non-degenerate one: add crystal-field energies $(0, 0, \delta)$ and recompute $\Delta_{\rm at}(N=2)$ versus $\delta/J$. When does the high-spin ground state of $t_{2g}^2$ give way to a low-spin one? (Compare with Ca$_2$RuO$_4$.)
2. Extend `kanamori` to $M = 5$ ($2^{10}$ Fock states) and verify $U_{\rm eff}(N=5) = U + 4J$ and $U_{\rm eff}(N=6) = U - 3J$, Worked example 1.
3. In part (d) add a second bath site per orbital (18 spin-orbitals is too many for the dense full-Fock approach; restrict to fixed $N$ and $S_z$ with a sparse builder) and check whether the $J$-suppression of the low-energy scale becomes stronger, as the Kondo argument predicts.

## Quiz

**Q1 (single answer).** For real orbitals, the pair-hopping amplitude $J'$ equals:

- **A.** $U - U'$
- **B.** $J$
- **C.** $2J$
- **D.** $0$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $J = \int\phi_m(\mathbf{r})\phi_{m'}(\mathbf{r}')W\phi_{m'}(\mathbf{r})\phi_m(\mathbf{r}')$ and $J' = \int\phi_m(\mathbf{r})\phi_m(\mathbf{r}')W\phi_{m'}(\mathbf{r})\phi_{m'}(\mathbf{r}')$.
    2. For real orbitals both integrands are $[\phi_m\phi_{m'}](\mathbf{r})\,W\,[\phi_m\phi_{m'}](\mathbf{r}')$.
    3. Hence $J' = J$. (A gives $2J$ under rotational invariance, which is C, not B.)

**Q2 (multiple answers).** Which statements about the Kanamori Hamiltonian with $U' = U - 2J$ are true?

- **A.** Two parallel spins in different orbitals repel with $U - 3J$.
- **B.** Two antiparallel spins in different orbitals repel with $U - 2J$.
- **C.** The spin-flip term is needed for SU(2) spin-rotation invariance.
- **D.** Pair hopping changes the total number of doubly occupied orbitals.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: $U' - J = U - 3J$.
    2. B: $U' = U - 2J$.
    3. C: without spin flip, $-J\sum n_{m\sigma}n_{m'\sigma}$ is only the $S^zS^z$ part of $-2J\mathbf{S}_m\cdot\mathbf{S}_{m'}$; the transverse part is the spin flip.
    4. D is false: pair hopping moves a doublon from $m'$ to $m$; the number of doubly occupied orbitals is conserved.

**Q3 (single answer).** The ground multiplet of $t_{2g}^2$ with Kanamori interaction is:

- **A.** $^1A_1$, 1 state
- **B.** $^3T_1$, 9 states
- **C.** $^1T_2 + {}^1E$, 5 states
- **D.** all 15 states degenerate for any $J$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Hund's first rule: maximal $S = 1$.
    2. Two electrons with $S=1$ must be in different orbitals: 3 orbital pairs = effective $L = 1$ (3 states), times 3 spin states.
    3. Energy $U - 3J$, lowest by Eq. (26.6). D holds only at $J = 0$.

**Q4 (single answer).** For $M = 3$ and $J/U = 0.2$, the ratio $\Delta_{\rm at}(N=3)/\Delta_{\rm at}(N=2)$ is:

- **A.** 1
- **B.** 1.4/0.4 = 3.5
- **C.** 1.2/0.8 = 1.5
- **D.** 0.4/1.4

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Half filling: $U + 2J = 1.4U$.
    2. $N=2$: $U - 3J = 0.4U$.
    3. Ratio $3.5$.

**Q5 (multiple answers).** The "Janus" character of Hund's coupling refers to:

- **A.** $J$ increasing the critical $U_c$ away from half filling.
- **B.** $J$ reducing the quasiparticle coherence away from half filling.
- **C.** $J$ reducing $U_c$ at half filling.
- **D.** $J$ changing sign between $3d$ and $4d$ materials.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A and B are the two faces away from half filling: further from the Mott insulator, yet more correlated.
    2. C: at half filling $U_{\rm eff} = U + (M-1)J$ grows, so the Mott transition occurs earlier.
    3. D is nonsense: $J>0$ is an exchange integral.

**Q6 (single answer).** Why does Hund's coupling suppress the Kondo (coherence) scale of a multi-orbital impurity?

- **A.** It increases the hybridisation.
- **B.** It selects a high-spin multiplet with reduced degeneracy whose larger spin is screened by a weaker effective coupling per channel, and $T_K$ depends exponentially on that coupling.
- **C.** It opens a charge gap.
- **D.** It makes the impurity non-magnetic.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $J$ reduces the ground-state degeneracy (e.g. 15 → 9 for $t_{2g}^2$), removing the SU($\mathcal{N}$) enhancement of $T_K$.
    2. Projecting the hybridisation on a spin-$S$ multiplet reduces the effective exchange by $\sim 1/(2S)$.
    3. $T_K\sim\exp[-1/(\rho J_{\rm eff})]$ amplifies the reduction exponentially. A, C, D are wrong (D is the opposite).

**Q7 (single answer).** Moving one electron between two orbitals of a half-filled high-spin $t_{2g}^3$ ion costs:

- **A.** $U$
- **B.** $U + 2J$
- **C.** $4J$
- **D.** $0$

??? success "Answer and line-by-line reasoning"
    **C.**

    1. Eq. (26.14) with $M = 3$: $(M+1)J = 4J$.
    2. The $U$ contributions cancel because the number of electrons is unchanged; only the Hund's energy of lost parallel pairs and of the new antiparallel arrangement remains.

**Q8 (multiple answers).** Which are expected signatures of a Hund's metal?

- **A.** A large paramagnetic local moment.
- **B.** A low coherence temperature with bad-metal resistivity above it.
- **C.** Strongly orbital-dependent mass enhancements.
- **D.** A charge gap of order $U$ in the paramagnetic phase.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: Hund's coupling builds and protects local moments.
    2. B: suppressed Kondo scale; incoherent transport above $T_{\rm coh}$.
    3. C: orbital decoupling separates the $Z_m$.
    4. D describes a Mott insulator, not a metal.

**Q9 (single answer).** Sr$_2$RuO$_4$ and Ca$_2$RuO$_4$ both have Ru $4d^4$. Why is one a correlated metal and the other a Mott insulator?

- **A.** Different $U$.
- **B.** In Ca$_2$RuO$_4$ the crystal field fills $d_{xy}$, leaving a half-filled $d_{xz/yz}$ pair where $J$ enhances $U_{\rm eff}$; in Sr$_2$RuO$_4$ the three $t_{2g}$ orbitals share four electrons ($N = M+1$), where $J$ reduces $U_{\rm eff}$.
- **C.** Sr is magnetic.
- **D.** Spin-orbit coupling vanishes in Ca$_2$RuO$_4$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The two compounds have similar $U$ and $J$ (A wrong).
    2. The octahedral distortion in Ca$_2$RuO$_4$ effectively changes $(N, M)$ from $(4, 3)$ to $(2, 2)$ in the active manifold.
    3. Eq. (26.12): half filling $\Rightarrow U + J$; $N = M+1\Rightarrow U - 3J$.

**Q10 (single answer).** In a CTQMC-DMFT study of a three-orbital model you find $-\mathrm{Im}\,\Sigma(i\omega_n)\propto\omega_n^{0.5}$ over a decade of Matsubara frequencies at $T = 0.01W$. The most appropriate interpretation is:

- **A.** A Fermi liquid with large $Z$.
- **B.** A spin-freezing / Hund's incoherent regime above a low coherence scale.
- **C.** A Mott insulator.
- **D.** A numerical artefact; physical self-energies are always linear.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. A Fermi liquid gives $-\mathrm{Im}\,\Sigma\propto\omega_n$ at small $\omega_n$.
    2. A Mott insulator gives $\Sigma\sim 1/(i\omega_n)$, diverging at small $\omega_n$.
    3. The $\sqrt{\omega}$ law is the spin-freezing signature (Werner *et al.* 2008); a Fermi liquid may still appear at lower $T$.

**Q11 (multiple answers).** Which statements about using a density-density Hund's term are correct?

- **A.** It breaks SU(2) spin symmetry.
- **B.** It changes the $t_{2g}^2$ ground-level degeneracy from 9 to 6.
- **C.** It leaves the half-filled charge gap $U + (M-1)J$ unchanged.
- **D.** It is exact for $e_g$ orbitals.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: no transverse spin terms.
    2. B: the lab shows 6 states at $U - 3J$.
    3. C: the high-spin states with $S_z = \pm S$ used in Eqs. (26.8)–(26.9) are eigenstates of the density-density part with the same energies, so the ground-state energies and the gaps are unchanged.
    4. D is false: spin flip and pair hopping exist for $e_g$ too.

## Practice problems

### Problem 26.1 — Two-orbital spectrum by hand  (difficulty: ★☆☆)

For $M = 2$ and $N = 2$, list the six two-electron states, write $H_K$ in this basis, and diagonalise it. Show the levels $U - 3J$ (×3), $U - J$ (×2), $U + J$ (×1).

??? success "Solution (line by line)"
    **Step 1.** States: $\vert\uparrow,\uparrow\rangle$, $\vert\downarrow,\downarrow\rangle$, $\vert\uparrow,\downarrow\rangle$, $\vert\downarrow,\uparrow\rangle$, $\vert\uparrow\downarrow,0\rangle$, $\vert0,\uparrow\downarrow\rangle$.

    **Step 2.** Parallel states: energy $U' - J = U - 3J$; no off-diagonal terms act on them.

    **Step 3.** $\{\vert\uparrow,\downarrow\rangle, \vert\downarrow,\uparrow\rangle\}$: diagonal $U' = U - 2J$, spin flip couples them with $-J$: eigenvalues $U - 2J\mp J$, i.e. $U - 3J$ (triplet $S_z = 0$, symmetric combination) and $U - J$ (singlet).

    **Step 4.** $\{\vert\uparrow\downarrow,0\rangle, \vert0,\uparrow\downarrow\rangle\}$: diagonal $U$, pair hopping $+J$: eigenvalues $U\pm J$.

    **Step 5.** Collect: $U-3J$ (×3), $U - J$ (×2: one from step 3, one from step 4), $U + J$ (×1).

    $$
    \boxed{E = U - 3J\ (3),\ \ U - J\ (2),\ \ U + J\ (1)}
    $$

    **Check.** Trace: $3(U-3J) + 2(U-J) + (U+J) = 6U - 10J$; direct trace of the diagonal: $2(U-3J) + 2(U-2J) + 2U = 6U - 10J$. ✓

### Problem 26.2 — The spin part of Eq. (26.6)  (difficulty: ★★☆)

Using Eq. (26.4) and $\mathbf{S}_m^2 = \tfrac34(n_m - 2n_{m\uparrow}n_{m\downarrow})$, show that the density-density plus spin-flip part of $H_K$ equals

$$
\left(U' - \tfrac{J}{2}\right)\sum_{m<m'}n_mn_{m'} - J\left[\mathbf{S}^2 - \tfrac34 N + \tfrac32\sum_m n_{m\uparrow}n_{m\downarrow}\right] + U\sum_m n_{m\uparrow}n_{m\downarrow}.
$$

??? success "Solution (line by line)"
    **Step 1.** Density-density inter-orbital part: $U'\sum_{m<m'}\sum_{\sigma\sigma'}n_{m\sigma}n_{m'\sigma'} - J\sum_{m<m'}\sum_\sigma n_{m\sigma}n_{m'\sigma} = U'\sum_{m<m'}n_mn_{m'} - J\sum_{m<m'}\sum_\sigma n_{m\sigma}n_{m'\sigma}$.

    **Step 2.** Add the spin flip and use Eq. (26.5): $-J\sum_\sigma nn - J(S^+S^- + \mathrm{h.c.}) = -2J\mathbf{S}_m\cdot\mathbf{S}_{m'} - \tfrac{J}{2}n_mn_{m'}$.

    **Step 3.** $2\sum_{m<m'}\mathbf{S}_m\cdot\mathbf{S}_{m'} = \mathbf{S}^2 - \sum_m\mathbf{S}_m^2 = \mathbf{S}^2 - \tfrac34 N + \tfrac32\sum_m n_{m\uparrow}n_{m\downarrow}$.

    **Step 4.** Combine:

    $$
    \boxed{\left(U'-\tfrac{J}{2}\right)\sum_{m<m'}n_mn_{m'} - J\left[\mathbf{S}^2 - \tfrac34N + \tfrac32\sum_m n_{m\uparrow}n_{m\downarrow}\right] + U\sum_m n_{m\uparrow}n_{m\downarrow}}
    $$

    **Check.** For $t_{2g}^2$, $^3T_1$ ($S = 1$, no doublons, $\sum n_mn_{m'} = 1$): $U - 2J - J/2 - J(2 - 3/2) = U - 3J$ ✓. The remaining pieces of Eq. (26.6) come from pair hopping plus the doublon terms, which build $-\tfrac{J}{2}\mathbf{L}^2$.

### Problem 26.3 — $E_0(N)$ for a full $d$ shell  (difficulty: ★★☆)

For $M = 5$ degenerate orbitals, $U = 4$ eV, $J = 0.7$ eV, compute $E_0(N)$ for $N = 4, 5, 6, 7$ from Eqs. (26.8)–(26.9) and the charge gaps $\Delta_{\rm at}(5)$ and $\Delta_{\rm at}(6)$.

??? success "Solution (line by line)"
    **Step 1.** $U - 3J = 1.9$ eV, $U - 2J = 2.6$ eV.

    **Step 2.** $E_0(4) = 1.9\times 6 = 11.4$ eV; $E_0(5) = 1.9\times10 = 19.0$ eV.

    **Step 3.** $E_0(6)$ ($k = 1$): $19.0 + 0 + 4 + 4\times2.6 = 33.4$ eV.

    **Step 4.** $E_0(7)$ ($k = 2$): $19.0 + 1.9\times1 + 2\times4 + 2\times4\times2.6 = 19.0 + 1.9 + 8 + 20.8 = 49.7$ eV.

    **Step 5.** $\Delta_{\rm at}(5) = 33.4 + 11.4 - 38.0 = 6.8$ eV $= U + 4J$ ✓. $\Delta_{\rm at}(6) = 49.7 + 19.0 - 66.8 = 1.9$ eV $= U - 3J$ ✓.

    $$
    \boxed{\Delta_{\rm at}(5) = 6.8\ \text{eV},\qquad \Delta_{\rm at}(6) = 1.9\ \text{eV}}
    $$

    **Check.** Ratio 3.6: the $d^5$ shell is far more Mott-prone, consistent with MnO being a robust insulator.

### Problem 26.4 — Rotational invariance for $e_g$  (difficulty: ★★☆)

For $e_g$ orbitals $a = d_{x^2-y^2}$ and $b = d_{3z^2-r^2}$, the analogue of the argument in Section 26.1.3 uses a rotation that maps $(a, b)$ to $(\cos\theta\,a + \sin\theta\,b, -\sin\theta\,a + \cos\theta\,b)$ with $\theta = 2\pi/3$ (a $C_3$ rotation about $[111]$). Show that $U' = U - 2J$ follows, and explain why the cross terms $\int a^2\,W\,ab$ vanish.

??? success "Solution (line by line)"
    **Step 1.** $a' = c\,a + s\,b$ with $c = \cos\theta$, $s = \sin\theta$; $a'^2 = c^2a^2 + s^2b^2 + 2cs\,ab$.

    **Step 2.** $U_{a'a'a'a'} = c^4U + s^4U + 2c^2s^2U' + 4c^2s^2J + (\text{cross terms})$.

    **Step 3.** The cross terms contain a single factor $ab$, e.g. $\int a^2(\mathbf{r})\,W\,[ab](\mathbf{r}')$. Under the $C_4$ rotation about $z$ ($x\to y$, $y\to -x$), $a = x^2 - y^2\to -a$ while $b\to b$, so $a^2$, $b^2$ are even and $ab$ is odd: every cross term vanishes. Then $U_{a'a'a'a'} = U$ requires $U(c^4 + s^4) + c^2s^2(2U' + 4J) = U$.

    **Step 4.** Use $c^4 + s^4 = 1 - 2c^2s^2$: $U - 2c^2s^2U + c^2s^2(2U' + 4J) = U$, i.e. $c^2s^2(-2U + 2U' + 4J) = 0$.

    **Step 5.** Since $cs\neq0$:

    $$
    \boxed{U' = U - 2J}
    $$

    **Check.** Same as for $t_{2g}$: the condition holds for any pair of orbitals mixed by a symmetry operation.

### Problem 26.5 — Effective Kondo coupling of a high-spin multiplet  (difficulty: ★★★)

An impurity with spin $S$ built from $2S$ singly occupied orbitals (Hund's coupled), each orbital hybridised with its own conduction channel with exchange $J_K$ in the single-orbital Schrieffer-Wolff sense, $H = J_K\sum_{m}\mathbf{s}_m\cdot\boldsymbol{\sigma}_m(0)$. Project onto the multiplet of maximal spin using the Wigner-Eckart theorem, $P\mathbf{s}_mP = \mathbf{S}/(2S)$, and estimate the ratio of Kondo scales $T_K(S)/T_K(1/2)$ for $\rho J_K = 0.1$, $S = 1$ and $S = 3/2$, using the single-channel estimate $T_K\sim D\exp[-1/(\rho J_{\rm eff})]$ for each channel.

??? success "Solution (line by line)"
    **Step 1.** Projection: $P H P = \frac{J_K}{2S}\mathbf{S}\cdot\sum_m\boldsymbol{\sigma}_m(0)$: each channel couples to the total spin with $J_{\rm eff} = J_K/(2S)$.

    **Step 2.** For $S = 1/2$ ($2S = 1$): $J_{\rm eff} = J_K$, $T_K\sim De^{-10}$.

    **Step 3.** For $S=1$: $J_{\rm eff} = J_K/2$, $T_K\sim De^{-20}$; ratio $e^{-10}\approx 4.5\times10^{-5}$.

    **Step 4.** For $S = 3/2$: $J_{\rm eff} = J_K/3$, $T_K\sim De^{-30}$; ratio $e^{-20}\approx 2\times10^{-9}$.

    $$
    \boxed{T_K(S)/T_K(1/2)\sim\exp\!\left[-\frac{2S - 1}{\rho J_K}\right]}
    $$

    **Check.** This crude single-channel estimate overstates the suppression: with $2S$ channels screening a spin $S$ the multi-channel prefactors and the sequential (orbital-by-orbital) screening soften it (Nevidomskyy and Coleman 2009). The qualitative result — exponential sensitivity to $S$ — survives and underlies the low $T_{\rm coh}$ of Hund's metals.

### Problem 26.6 — Orbital-decoupling energy away from half filling  (difficulty: ★★☆)

For $t_{2g}^2$ in the $^3T_1$ state $\vert\uparrow,\uparrow,0\rangle$, compute the diagonal energy cost of moving the electron of orbital 2 into orbital 1 (forming $\vert\uparrow\downarrow,0,0\rangle$ after a spin flip), and into orbital 3 without a spin flip ($\vert\uparrow,0,\uparrow\rangle$). Interpret.

??? success "Solution (line by line)"
    **Step 1.** Initial energy: $U - 3J$.

    **Step 2.** $\vert\uparrow\downarrow,0,0\rangle$: diagonal $U$. Cost $U - (U - 3J) = 3J$.

    **Step 3.** $\vert\uparrow,0,\uparrow\rangle$: still one parallel pair in different orbitals, energy $U - 3J$. Cost 0.

    $$
    \boxed{\Delta E = 3J \text{ (into an occupied orbital)},\qquad 0 \text{ (into an empty orbital)}}
    $$

    **Check.** Away from half filling, orbital fluctuations into empty orbitals cost nothing; that is why the $N=2$ atomic ground manifold is 9-fold ($S=1$ times $L=1$) and orbital (Kondo) screening remains possible. At half filling every transfer is into an occupied orbital, costing $(M+1)J$ (Eq. (26.14)) — orbital fluctuations are frozen.

### Problem 26.7 — When Kanamori is not enough  (difficulty: ★★☆)

The full $d$ shell in spherical symmetry is parametrised by Slater integrals $F^0, F^2, F^4$. Explain (a) why $J$ differs between $e_g$ and $t_{2g}$ pairs, (b) why three- and four-index terms appear in the full $d$ shell, and (c) which physical quantities are most sensitive to using Kanamori instead of the full Slater form.

??? success "Solution (line by line)"
    **Step 1 (a).** $J_{mm'} = \sum_k c^k(m,m')F^k$ with Gaunt coefficients $c^k$ that depend on the orbital pair; $e_g$-$e_g$, $t_{2g}$-$t_{2g}$ and $e_g$-$t_{2g}$ pairs have different angular overlaps.

    **Step 2 (b).** In the full shell, rotations mix $e_g$ and $t_{2g}$ only through combinations of several orbitals; rotational invariance then requires matrix elements with three or four distinct indices (e.g. $\langle xy, xz\vert W\vert yz, x^2-y^2\rangle$).

    **Step 3 (c).** Multiplet splittings of excited states (seen in XAS, RIXS), spin-state crossovers ($d^6$ high-spin versus low-spin), and orbital polarisation are sensitive; ground-state energies of high-spin states and $U_{\rm eff}$ trends are much less sensitive.

    $$
    \boxed{\text{Kanamori is exact for an isolated } t_{2g}\text{ or } e_g \text{ shell; use Slater form for the full } d \text{ shell}}
    $$

    **Check.** In cubic symmetry, restricted to $t_{2g}$, the Slater form reduces exactly to Kanamori with $U' = U - 2J$ (Georges *et al.* 2013).

### Problem 26.8 — Numerical: Janus effect with crystal field  (difficulty: ★★★, numerical)

Using the lab's `kanamori` function, add a crystal field $-\delta\,n_3$ (third orbital *lowered* by $\delta>0$, as $d_{xy}$ in the compressed octahedra of Ca$_2$RuO$_4$) to the $t_{2g}$ atom at $N = 4$. Compute $\Delta_{\rm at}(4)$ as a function of $\delta/J$ for $U = 1$, $J = 0.15$. Show that for large $\delta$ it tends to $U + J$ (half-filled two-orbital shell) and explain the Ca$_2$RuO$_4$ connection.

??? success "Solution (line by line)"
    **Step 1.** $H = H_K - \delta\sum_\sigma n_{3\sigma}$; diagonalise sectors $N = 3, 4, 5$; $\Delta_{\rm at}(4) = E_0(5) + E_0(3) - 2E_0(4)$. (The one-body term shifts each $E_0(N)$ by $-\delta\langle n_3\rangle$, which cancels in the second difference only when $\langle n_3\rangle$ is the same linear function of $N$ in all three sectors.)

    **Step 2.** $\delta = 0$: $\Delta = U - 3J = 0.55$ (Eq. (26.12), $N = M+1$).

    **Step 3.** $\delta\to\infty$: orbital 3 is doubly occupied in the ground states of $N = 3, 4, 5$, contributing the same $-2\delta$ plus interaction energies linear in the number of electrons in orbitals 1 and 2, which cancel in $\Delta_{\rm at}$. The active pair of orbitals holds $N - 2 = 1, 2, 3$ electrons: a two-orbital shell around half filling.

    **Step 4.** Hence $\Delta_{\rm at}(4)\to U_{\rm eff}^{M=2}(N=2) = U + J = 1.15$.

    $$
    \boxed{\Delta_{\rm at}(4): 0.55U\ (\delta = 0)\ \longrightarrow\ 1.15U\ (\delta\to-\infty)}
    $$

    **Numbers.** Running this with the lab's builder gives $\Delta_{\rm at}(4) = 0.55, 0.65, 0.85$ for $\delta = 0, 0.1, 0.3$ (linear rise $0.55 + \delta$ while the $N=3$ ground state is still the high-spin $^4A_2$), then $1.132, 1.139, 1.146, 1.149$ for $\delta = 0.6, 1, 3, 10$, approaching $1.15$ from below (virtual pair-hopping fluctuations into orbital 3 decay as $1/\delta$).

    **Check.** The crossover occurs when $\delta$ exceeds the Hund's energy that the $N=3$ high-spin state loses when orbital 3 is doubly occupied, a few $J$; the doubling of the gap mirrors the Sr$_2$RuO$_4$ → Ca$_2$RuO$_4$ change. Raising instead of lowering one orbital would leave a *completely filled* doublet at $N = 4$, i.e. a band insulator of the atom, not the Ca$_2$RuO$_4$ situation.

### Problem 26.9 — Hund's metal or Mott proximity?  (difficulty: ★★☆)

A DFT+DMFT study of a $t_{2g}^2$ material with $W = 2$ eV gives $Z = 0.3$ at $U = 2.5$ eV, $J = 0.4$ eV. At $J = 0$ (same $U$) $Z = 0.7$; at $J = 0.4$ eV and $N = 3$ the same model is a Mott insulator. Classify the material and estimate $U_{\rm eff}$ at its actual filling.

??? success "Solution (line by line)"
    **Step 1.** $U_{\rm eff}(N=2) = U - 3J = 2.5 - 1.2 = 1.3$ eV $< W$: atomic charge gap smaller than the bandwidth, far from a Mott transition.

    **Step 2.** $Z$ drops from 0.7 to 0.3 when $J$ is switched on at fixed $U$: correlations are $J$-driven.

    **Step 3.** At half filling $U_{\rm eff} = U + 2J = 3.3$ eV $> W$: Mott insulator, consistent with the Janus picture.

    $$
    \boxed{\text{Hund's metal},\ U_{\rm eff} = 1.3\ \text{eV}}
    $$

    **Check.** All three criteria of the definition in Section 26.2.3 are satisfied.

## Research project — Where do kagome transition-metal compounds sit on the Hund's-metal map?

!!! info "At a glance"
    **Question:** Using consistently downfolded $U$, $J$ and Wannier occupations, how strongly is the correlation strength of kagome $3d$ metals (FeSn, CoSn, FeGe, Fe$_3$Sn$_2$, Mn$_3$Sn and V-based 166 compounds such as ScV$_6$Sn$_6$) controlled by Hund's coupling, and which orbitals (if any) are pushed toward orbital-selective localisation? **Test beds:** kagome FeSn, CoSn, FeGe, ScV$_6$Sn$_6$; 2D FeSe as a Hund's-metal reference; 3D Sr$_2$RuO$_4$ as a calibration. **Methods:** DFT, Wannier90 (full $d$ manifold plus $p$ for checks), cRPA for $U$ and $J$, DFT+DMFT (CTQMC or ED solver) with full Kanamori interaction, paramagnetic and, where needed, magnetic. **Compute:** cluster, ~$10^4$–$10^5$ core-hours (CTQMC at low $T$ dominates). **Target journals:** Phys. Rev. B or Phys. Rev. Research for a systematic study; npj Quantum Materials or Phys. Rev. Lett. if a clear orbital-selective or Hund's-controlled trend is found and connected to experiment.

### Why it matters
Kagome metals are discussed mostly in terms of flat bands and van Hove singularities, i.e. kinetic-energy arguments. For $3d$ kagome compounds the Hund's coupling is of order 0.7–0.9 eV and could dominate the correlation strength, as in iron pnictides. Whether kagome flat-band physics is "Hund's-metal physics in disguise", or whether the flat-band kinetic frustration adds something new, is a sharp question with consequences for magnetism and CDW mechanisms ([Chapter 29](ch29-kagome-metals.md)).

### The open question
For each compound: (i) what are $Z_m$ (orbital-resolved) and $T_{\rm coh}$ at the cRPA $(U, J)$; (ii) how do they change when $J$ is set to zero at fixed $U$, and when $U$ is varied at fixed $J$ (the two-parameter Janus test); (iii) is there a spin-freezing regime above $T_N$; (iv) does the orbital that hosts the flat band have the smallest $Z_m$? Some kagome compounds have been studied with DMFT; **search arXiv thoroughly before starting**, then position your work as a systematic, protocol-consistent comparison or as a study of the compounds not yet covered.

### Plan, step by step
1. **Calibration on Sr$_2$RuO$_4$ and FeSe.** Reproduce published trends: $Z_{xy} < Z_{xz/yz}$ in Sr$_2$RuO$_4$ and orbital-differentiated $Z$ in FeSe, with your own Wannier/cRPA/DMFT pipeline. Checkpoint: mass enhancements in the range reported in the literature (Sr$_2$RuO$_4$ roughly 3–5).
2. **Downfolding the kagome compounds.** Wannier functions for the transition-metal $d$ manifold (and a $dp$ model for checking occupations). Record the Wannier $d$ occupation $N_d$ — this places each compound relative to half filling ($N_d$ vs 5). cRPA $U$ and $J$ in a $d$-only window. Checkpoint: $J$ of order 0.7–0.9 eV, $U$ a few eV; $N_d$ for Fe in FeSn/FeGe around 6–7 (covalency makes it non-integer).
3. **Atomic analysis (cheap, informative).** Use the lab's `kanamori` (extended to $M=5$ with crystal field from the Wannier on-site matrix) to compute $\Delta_{\rm at}(N_d)$ at the nearest integers and the multiplet structure. This gives the first placement on the Janus map.
4. **DMFT, paramagnetic.** Single-site DFT+DMFT with full Kanamori (and density-density for comparison) at several temperatures above $T_N$. Extract $Z_m$, $-\mathrm{Im}\,\Sigma_m(i\omega_n)$ exponents, $\chi_{\rm loc}(T)$.
5. **The Janus scan.** For each compound repeat step 4 for $J\in\{0, J_{\rm cRPA}/2, J_{\rm cRPA}\}$ at fixed $U$, and for $U\in\{0.75, 1, 1.25\}\times U_{\rm cRPA}$ at fixed $J$. Plot $1/Z$ versus $J$ and versus $U$: a Hund's metal shows strong $J$ dependence and weak $U$ dependence.
6. **Flat-band orbital.** Identify the orbital character of the flat band (Wannier projection along the flat-band k path) and correlate with the smallest $Z_m$.
7. **Experiment comparison.** Compare $1/Z_m$ with ARPES band renormalisations and the Sommerfeld coefficient where available.

### What makes it publishable
A protocol-consistent map of several kagome metals on the $(U, J, N_d)$ Hund's-metal diagram, with the two-parameter Janus test showing which compounds are Hund's metals, which are near Mott/OSMP, and whether the flat-band orbital is singled out. Required figures: $1/Z_m$ versus $J$ and $U$ for each compound; self-energy exponents; local susceptibility; a summary "Janus map" placing kagome compounds alongside Sr$_2$RuO$_4$ and FeSe.

### Risks, controls and how to know you are wrong
- **Magnetic order** in FeSn/FeGe at high $T$ restricts the paramagnetic analysis to high temperatures; report $T$ explicitly and do not compare paramagnetic $Z$ with low-$T$ ARPES in the ordered state without caveats.
- **Double counting and $N_d$**: test sensitivity (FLL versus AMF, or fixed $N_d$).
- **Density-density artefacts**: always compare with the full Kanamori form for at least one compound.
- **Control**: if your pipeline does not reproduce the Sr$_2$RuO$_4$ trend, fix it before analysing kagome compounds.

### Starting point in this repository
`code/labs/ch26_hunds_metals.py` provides the Kanamori builder and the atomic analysis (step 3). Extend `kanamori` to accept an orbital-dependent $U_{mm'}$, $J_{mm'}$ matrix (from cRPA) and an on-site crystal-field matrix; for step 4 connect to a DMFT code (Chapter 14 lab for the self-consistency loop; production runs need a CTQMC solver).

## Further reading

- A. Georges, L. de' Medici and J. Mravlje, "Strong correlations from Hund's coupling", *Annu. Rev. Condens. Matter Phys.* **4**, 137 (2013) — the reference review for this chapter.
- J. Kanamori, *Prog. Theor. Phys.* **30**, 275 (1963).
- S. Sugano, Y. Tanabe and H. Kamimura, *Multiplets of Transition-Metal Ions in Crystals* (Academic Press, 1970) — multiplets, Tanabe-Sugano diagrams.
- K. Haule and G. Kotliar, *New J. Phys.* **11**, 025021 (2009); Z. P. Yin, K. Haule and G. Kotliar, *Nat. Mater.* **10**, 932 (2011) — Hund's metals in iron pnictides.
- L. de' Medici, J. Mravlje and A. Georges, *Phys. Rev. Lett.* **107**, 256401 (2011) — the Janus effect.
- J. Mravlje *et al.*, *Phys. Rev. Lett.* **106**, 096401 (2011) — Sr$_2$RuO$_4$.
- P. Werner, E. Gull, M. Troyer and A. J. Millis, *Phys. Rev. Lett.* **101**, 166405 (2008) — spin freezing.
- L. de' Medici, *Phys. Rev. B* **83**, 205112 (2011) — orbital decoupling.
- A. Koga, N. Kawakami, T. M. Rice and M. Sigrist, *Phys. Rev. Lett.* **92**, 216402 (2004) — orbital-selective Mott transitions.
- K. M. Stadler *et al.*, *Phys. Rev. Lett.* **115**, 136401 (2015) — spin-orbital separation.
