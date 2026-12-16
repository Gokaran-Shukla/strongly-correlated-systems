# Chapter 21 — Nematicity and intertwined orders

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch21-nematic-intertwined/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch21-nematic-intertwined/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Define electronic nematic order as the breaking of a lattice rotation with translations intact, and classify it: an Ising ($\mathbb Z_2$) order parameter on the square lattice, and a two-component order parameter with a cubic invariant (three-state Potts, $\mathbb Z_3$) on hexagonal lattices.
    - Derive the Pomeranchuk instability, first in Landau Fermi-liquid language and then in a microscopic mean-field model, including the quartic Landau coefficient that decides whether the transition is continuous (at a van Hove singularity) or first order (away from it).
    - Derive the nemato-elastic Landau theory behind elastoresistance in Fe-based superconductors: Curie–Weiss nematic susceptibility, lattice "bootstrapping" of the structural transition and softening of the shear modulus.
    - Use symmetry to find the couplings between intertwined orders — superconductivity, pair-density waves, charge density waves, nematicity — and the composite (vestigial) orders they imply, including charge-4e and charge-6e condensates.
    - Couple a 3Q charge density wave on a hexagonal lattice to a Potts nematic and show when a $C_6$-symmetric charge order turns into a $C_2$ one; relate this, cautiously, to the kagome metals AV3Sb5.
    - Simulate vestigial order in the Ashkin–Teller model, where a composite orders at a higher temperature than its constituents.

**Prerequisites:** Chapters [17](ch17-rpa-instabilities.md), [19](ch19-density-waves.md), [20](ch20-unconventional-sc.md); [Appendix B](../appendices/b-symmetry.md) for group theory · **Lab:** `code/labs/ch21_nematic_intertwined.py` · **Test beds:** square lattice (cuprates, Fe pnictides and chalcogenides such as Ba(Fe1−xCox)2As2 and FeSe), kagome AV3Sb5, twisted bilayer graphene, doped Bi2Se3

Conventions: $\hbar = k_B = 1$; two spin species unless stated; $f(\epsilon)$ is the Fermi function; Landau coefficients written $a, b, c, u, v, \lambda$ are phenomenological and their values in the lab are illustrative, not fitted to any material.

## 21.1 What a nematic is

A liquid crystal is called nematic when its molecules align along a common axis (the director) without forming a lattice. An **electronic nematic** is the analogue for electrons in a crystal: the electronic state lowers the *point-group* symmetry of the crystal while preserving its *translations* (Kivelson, Fradkin and Emery, 1998; Fradkin et al., 2010). On the square lattice the 90° rotation $C_4$ is broken but $C_2$ survives; on the triangular, honeycomb or kagome lattice $C_6$ (or $C_3$) is broken down to $C_2$.

This definition has three consequences that we will use throughout.

1. **The order parameter is a $\mathbf q = 0$ quantity in a nontrivial irrep of the point group.** Any observable with that symmetry measures it: resistivity anisotropy, a quadrupolar Fermi-surface distortion, $n_{xz} - n_{yz}$, or the difference of spin correlations along $x$ and $y$.
2. **Nematic order always couples linearly to the lattice strain of the same symmetry.** So "electronic or structural?" asks which degree of freedom *drives* the transition, not which one is nonzero.
3. **A nematic is often the shadow of another order.** If a stripe magnet, a unidirectional charge density wave or a two-component superconductor melts, the rotational symmetry breaking it carried can survive: a *vestigial* nematic (Section 21.6).

### 21.1.1 Square lattice: Ising nematic

$D_{4h}$ has two one-dimensional irreps that are odd under $C_4$ and even under $C_2$: $B_{1g}$ (like $x^2 - y^2$, i.e. $\cos k_x - \cos k_y$) and $B_{2g}$ (like $xy$, i.e. $\sin k_x\sin k_y$). A nematic order parameter $N$ in either irrep changes sign under $C_4$: it is an Ising variable. The Landau free energy contains only even powers,

$$
F_{\rm Is}[N] = \frac a2(T - T_0)N^2 + \frac b4N^4, \tag{21.1}
$$

and the transition is in the Ising universality class (2D Ising for a single layer, 3D Ising for coupled layers) when it is continuous. The two irreps are physically distinct: $B_{1g}$ makes the bonds along $x$ and $y$ inequivalent, $B_{2g}$ makes the two diagonals inequivalent. In the Fe-based superconductors the nematic order makes the Fe–Fe bonds inequivalent; in the crystallographic (two-Fe) unit cell this is the $B_{2g}$ channel.

### 21.1.2 Hexagonal lattices: three-state Potts nematic

In $D_{6h}$ every one-dimensional irrep has $\chi(C_6) = \chi(C_2)$: a 1D character obeys $\chi(C_3)^3 = \chi(E) = 1$, and $\chi(C_3)$ is real for the 1D irreps of $D_{6h}$ (the mirrors make $C_3$ conjugate to $C_3^{-1}$), so $\chi(C_3) = 1$; then $\chi(C_6)^2 = \chi(C_3) = 1$ and $\chi(C_2) = \chi(C_6)^3 = \chi(C_6)$. So no 1D order parameter can break $C_6$ while keeping $C_2$. The quadrupolar functions $(x^2 - y^2, 2xy)$ form the two-dimensional irrep $E_{2g}$. Write the nematic order parameter as $\mathbf N = (N_1, N_2)$, or as a complex number $N = N_1 + iN_2 = \vert N\vert e^{i\vartheta}$. Under a rotation by $\theta$, $(x^2 - y^2) + i\,2xy = (x + iy)^2$ picks up $e^{\pm2i\theta}$, so

$$
C_6:\; N\to e^{2\pi i/3}N, \qquad \sigma_v:\; N\to N^*. \tag{21.2}
$$

The angle $\vartheta$ is *twice* the angle of the director (a director at $\theta_d$ and $\theta_d + \pi$ is the same state). Invariants built from $N$: $\vert N\vert^2$ and $\vert N\vert^4$ as always, and — new — the cubic $\mathrm{Re}\,N^3 = N_1^3 - 3N_1N_2^2$, which is invariant because $(e^{2\pi i/3})^3 = 1$ and is real under $N\to N^*$. ($\mathrm{Im}\,N^3$ is odd under the mirror and is excluded.) The Landau free energy is

$$
F_{\rm P}[\mathbf N] = a_N\vert N\vert^2 + c_N\,\mathrm{Re}\,N^3 + b_N\vert N\vert^4 = a_N\vert N\vert^2 + c_N\vert N\vert^3\cos3\vartheta + b_N\vert N\vert^4. \tag{21.3}
$$

The cubic term pins $\vartheta$ to three values: $\cos3\vartheta = -\mathrm{sgn}(c_N)$, i.e. $\vartheta\in\{60°, 180°, 300°\}$ for $c_N > 0$ and $\vartheta\in\{0°, 120°, 240°\}$ for $c_N < 0$. Three degenerate minima related by $C_3$: this is the **three-state Potts** (or $\mathbb Z_3$ clock) universality class. Two physical facts follow.

**Mean field is first order.** Along the best direction $F = a_NN^2 - \vert c_N\vert N^3 + b_NN^4$ ($N = \vert N\vert$). The ordered minimum becomes degenerate with $N = 0$ when $F = 0$ and $\partial_NF = 0$ simultaneously: $a_N - \vert c_N\vert N + b_NN^2 = 0$ and $2a_N - 3\vert c_N\vert N + 4b_NN^2 = 0$. Eliminating $a_N$ gives $N = \vert c_N\vert/2b_N$, hence

$$
\boxed{\;a_N^* = \frac{c_N^2}{4b_N},\qquad \Delta N = \frac{\vert c_N\vert}{2b_N}\;} \tag{21.4}
$$

This is the same algebra as for the 3Q density wave, Eq. (19.19). The lab checks this numerically (Lab 21).

**Fluctuations decide the true order.** The 2D three-state Potts model has a continuous transition (exactly solved; Wu, 1982), while in 3D the transition is weakly first order. So a monolayer Potts nematic can be continuous even though mean field says otherwise, and a bulk one is expected to be weakly first order.

The sign of $c_N$ matters physically. Take an $E_{2g}$ distortion of a hexagonal Fermi surface: $\vartheta = 0$ elongates it along $x$, $\vartheta = 180°$ compresses it along $x$ (elongates it in the perpendicular direction). These are *different* states — "one long axis" versus "one short axis" — and $c_N$ decides which family of three is the ground state. On the square lattice, by contrast, $N$ and $-N$ are related by $C_4$ and there is no such distinction.

## 21.2 The Pomeranchuk instability

### 21.2.1 Landau Fermi-liquid criterion

A Fermi liquid is stable only if every small deformation of its Fermi surface costs energy (Pomeranchuk, 1959). In 2D, parametrise a deformation by the shift of the quasiparticle energy at the Fermi surface, $u(\theta) = v_F\,\delta k_F(\theta) = \sum_\ell u_\ell e^{i\ell\theta}$. The energy change has a kinetic part — filling states above $\mu$ and emptying states below — and an interaction part from the Landau function $f(\theta - \theta')$. To second order (Problem 21.1),

$$
\delta E = \frac{N(0)}{2}\sum_\ell\big(1 + F_\ell\big)\vert u_\ell\vert^2, \qquad N(0)f(\theta) = \sum_\ell F_\ell e^{i\ell\theta}, \tag{21.5}
$$

with $N(0)$ the density of states at $E_F$ (both spins, per unit area) and $F_\ell$ the dimensionless Landau parameters in the 2D convention. Stability requires $1 + F_\ell > 0$ for every $\ell$ (in 3D the condition reads $1 + F_\ell/(2\ell + 1) > 0$). The $\ell = 0$ condition is compressibility ($F_0^s\to-1$ is phase separation), $\ell = 1$ in the spin-antisymmetric channel is the ferromagnetic Stoner condition, and **$\ell = 2$ in the charge channel is the nematic Pomeranchuk instability**: when $F_2^s\to-1$ the Fermi surface spontaneously becomes elliptical. On a lattice, $\ell = 2$ is replaced by the $B_{1g}$, $B_{2g}$ or $E_{2g}$ harmonic.

Near a continuous Pomeranchuk transition the order-parameter fluctuations are soft at $\mathbf q\to0$ and Landau-damped, and they destroy the quasiparticles over the whole Fermi surface except along the "cold" directions where the form factor vanishes: the nematic quantum critical point is a canonical route to non-Fermi-liquid behaviour (Oganesyan, Kivelson and Fradkin, 2001).

### 21.2.2 A microscopic model and its mean-field theory

The lab uses the simplest lattice model with a $d$-wave forward-scattering attraction (Halboth and Metzner, 2000, found this channel to be strongly enhanced near van Hove filling in the Hubbard model):

$$
H = \sum_{\mathbf k s}\varepsilon_{\mathbf k}n_{\mathbf ks} - \frac{g}{2N_s}\Big(\sum_{\mathbf ks}d_{\mathbf k}n_{\mathbf ks}\Big)^2, \qquad d_{\mathbf k} = \cos k_x - \cos k_y, \tag{21.6}
$$

with $\varepsilon_{\mathbf k} = -2t(\cos k_x + \cos k_y) - 4t'\cos k_x\cos k_y$, $N_s$ sites, and $g > 0$. The order parameter is $\Phi = N_s^{-1}\sum_{\mathbf ks}d_{\mathbf k}\langle n_{\mathbf ks}\rangle$, which is $B_{1g}$. Decoupling the interaction, $-\frac{g}{2N_s}D^2\to -g\Phi D + \frac{g N_s}{2}\Phi^2$ with $D = \sum d_{\mathbf k}n_{\mathbf k s}$, gives free fermions with a deformed dispersion $\varepsilon_{\mathbf k} - g\Phi d_{\mathbf k}$ and the grand potential per site

$$
\Omega(\Phi) = \frac g2\Phi^2 - \frac{2T}{N_s}\sum_{\mathbf k}\ln\!\big(1 + e^{-(\varepsilon_{\mathbf k} - g\Phi d_{\mathbf k} - \mu)/T}\big). \tag{21.7}
$$

**Expansion.** Let $x = g\Phi$. Then $\partial_x\Omega_{\rm el} = -\frac{2}{N_s}\sum_{\mathbf k}d_{\mathbf k}f(\varepsilon_{\mathbf k} - \mu - xd_{\mathbf k})$. Taylor-expanding $f$ in $x$ and using that $d_{\mathbf k}$ is odd under $C_4$ (so all odd moments $\langle d^{2n+1}F(\varepsilon)\rangle$ vanish for a $C_4$-symmetric $\varepsilon$),

$$
\Omega(\Phi) - \Omega(0) = \frac g2\big(1 - g\chi_d\big)\Phi^2 + c_4\Phi^4 + O(\Phi^6), \tag{21.8}
$$

$$
\chi_d = \frac{2}{N_s}\sum_{\mathbf k}d_{\mathbf k}^2\big(-f'(\xi_{\mathbf k})\big), \qquad c_4 = \frac{2}{24}\,g^4\,\frac{1}{N_s}\sum_{\mathbf k}d_{\mathbf k}^4f'''(\xi_{\mathbf k}), \tag{21.9}
$$

with $\xi_{\mathbf k} = \varepsilon_{\mathbf k} - \mu$ (Problem 21.2). The quadratic coefficient changes sign at the **Pomeranchuk condition** $g\chi_d = 1$: the $d$-wave-weighted density of states $\chi_d$ plays the role that $N(0)$ plays in the Stoner criterion.

**What decides the order of the transition.** At low $T$, $-f'(\xi)\to\delta(\xi)$ and $f'''(\xi)\to-\delta''(\xi)$, so

$$
c_4 \simeq -\frac{g^4}{12}\,\frac{d^2\rho_{d^4}}{d\mu^2}, \qquad \rho_{d^4}(\mu) = \frac1{N_s}\sum_{\mathbf k}d_{\mathbf k}^4\,\delta(\varepsilon_{\mathbf k} - \mu). \tag{21.10}
$$

If $\mu$ sits *at* a peak of the weighted density of states — the van Hove filling, where the saddle points at $(\pi,0)$ and $(0,\pi)$ have $d_{\mathbf k} = \pm2$ — the curvature is negative and $c_4 > 0$: a continuous transition at $g\chi_d = 1$. If $\mu$ sits on the *flank* of the logarithmic peak, the curvature of $-\ln\vert\mu - \mu_{\rm vH}\vert$ is positive, $c_4 < 0$, and the transition at fixed chemical potential is **first order**, occurring before $g\chi_d$ reaches 1. This is the mean-field result found in the lattice studies of Kee and collaborators (Khavkine et al., 2004): at low temperature the Pomeranchuk transition at fixed $\mu$ is generically first order, and at fixed density it turns into phase separation between nematic and isotropic regions; it becomes continuous only at higher temperature or when the transition is tuned through the van Hove point.

Physically: a $d$-wave deformation moves the two saddle points in opposite directions in energy ($\pm g\Phi\cdot 2$). If $\mu$ is at the saddle, both move away from $\mu$ and the gain saturates — a stabilising quartic term. If $\mu$ is below the saddle, one of the two moves *towards* $\mu$, and the gain accelerates — a destabilising quartic term that produces a jump.

Lab 21 finds exactly this, with $t' = -0.3t$, $T = 0.05t$: at the van Hove filling $\mu = 4t' = -1.2t$, $\chi_d = 1.7817/t$, $g_c = 0.5612t$, $c_4 = +1.4070t$ and a continuous onset; at $\mu = 4t' - 0.6t$, $\chi_d = 0.3589/t$, $g_c = 2.7861t$, $c_4 = -19.52t$, and $\Phi$ jumps from 0 to 0.387 at $g = 1.75t$, well before $g\chi_d = 1$.

## 21.3 Nematicity in the Fe-based superconductors

### 21.3.1 The phenomenon and the three candidate drivers

In the Fe-pnictide parent compounds (BaFe2As2 is the standard example) a tetragonal-to-orthorhombic transition at $T_s$ is followed, at or slightly below it, by stripe antiferromagnetism at $(\pi,0)$ or $(0,\pi)$ (one-Fe zone). Electron doping (Co for Fe) lowers and splits both transitions, and superconductivity appears where the nematic region ends. In FeSe the structural transition (near 90 K) occurs *without* magnetic order at ambient pressure. The lattice distortion is small while the electronic anisotropies (resistivity, ARPES, neutron spectra) are large — the first argument for an electronic driver.

Three degrees of freedom transform in the same irrep and therefore couple linearly:

- the **lattice**: orthorhombic strain $\varepsilon_{B_{2g}}$ (along the Fe–Fe bonds);
- the **orbitals**: $\phi_{\rm orb} = n_{xz} - n_{yz}$;
- the **spins**: $\phi_{\rm spin} = \langle\mathbf M_1^2\rangle - \langle\mathbf M_2^2\rangle$, where $\mathbf M_{1,2}$ are the stripe magnetisations at $(\pi,0)$ and $(0,\pi)$ — a vestigial nematic of stripe magnetism (Section 21.6).

Since all three are nonzero below $T_s$ whatever drives the transition, the question of mechanism can only be answered by asking which susceptibility diverges on its own (Fernandes, Chubukov and Schmalian, 2014). That is the logic of elastoresistance.

### 21.3.2 Nemato-elastic Landau theory and elastoresistance

Let $N$ be the electronic nematic order parameter (whatever its microscopic origin) and $\varepsilon$ the strain of the same symmetry. The free-energy density is

$$
F[N,\varepsilon] = \frac a2(T - \theta)N^2 + \frac b4N^4 - \lambda N\varepsilon + \frac{c_0}{2}\varepsilon^2 - \sigma\varepsilon, \tag{21.11}
$$

where $\theta$ is the transition temperature the electrons would have on their own, $\lambda$ the nemato-elastic coupling, $c_0$ the bare shear modulus and $\sigma$ an applied stress. Three results follow (Problem 21.3).

**(i) Clamped strain: Curie–Weiss.** In an elastoresistance experiment (Chu et al., 2012) the crystal is glued to a piezoelectric stack that imposes $\varepsilon$. Minimising over $N$ above $\theta$ at linear order gives $N = \lambda\varepsilon/[a(T - \theta)]$. If the resistivity anisotropy $\eta = (\rho_{xx} - \rho_{yy})/\rho$ is proportional to $N$, $\eta = \gamma N$, then

$$
\frac{d\eta}{d\varepsilon} = \frac{\gamma\lambda}{a(T - \theta)}\;\propto\;\chi_N^{\rm el}(T), \tag{21.12}
$$

a Curie–Weiss law with the *bare electronic* temperature $\theta$. Measured as a function of $T$ above $T_s$, the elastoresistance of Ba(Fe1−xCox)2As2 follows such a law over a wide range (Chu et al., 2012), and later work showed Curie–Weiss behaviour with $\theta\to0$ near optimal doping in several families (Kuo et al., 2016) — a signature of a nematic quantum critical point under the superconducting dome.

**(ii) Free lattice: bootstrapping.** Without imposed strain the lattice relaxes, $\varepsilon = (\lambda N + \sigma)/c_0$. Substituting back at $\sigma = 0$,

$$
F = \frac a2\Big(T - \theta - \frac{\lambda^2}{ac_0}\Big)N^2 + \frac b4N^4 \quad\Rightarrow\quad \boxed{\;T_s = \theta + \frac{\lambda^2}{ac_0}\;} \tag{21.13}
$$

The lattice raises the transition above the electronic one. Elastoresistance therefore finds $\theta < T_s$, and the difference measures $\lambda^2/(ac_0)$.

**(iii) Shear-modulus softening.** Integrating out $N$ instead, the effective modulus is $c_{\rm eff} = c_0 - \lambda^2\chi_N^{\rm el}$ with $\chi_N^{\rm el} = 1/[a(T - \theta)]$:

$$
\frac{c_{\rm eff}(T)}{c_0} = \frac{T - T_s}{T - \theta}. \tag{21.14}
$$

The shear modulus vanishes linearly at $T_s$ — measured softening of the corresponding elastic constant is a second, independent probe of the same nematic susceptibility.

A caution about interpretation: Eq. (21.12) assumes $\eta\propto N$ and ignores the strain dependence of the scattering rate unrelated to nematicity; the $A_{1g}$ (symmetric) response must be separated experimentally, and a Curie–Weiss fit says nothing by itself about whether spins or orbitals drive $N$.

### 21.3.3 Spin-driven nematicity in one paragraph

The classic microscopic example is the $J_1$–$J_2$ Heisenberg model on the square lattice with $J_2 > J_1/2$. Its classical ground states are two interpenetrating Néel sublattices with an arbitrary relative angle; thermal and quantum fluctuations select collinear states ("order by disorder"), i.e. the $(\pi,0)$ or $(0,\pi)$ stripes. The Ising variable $\sigma = \mathbf n_A\cdot\mathbf n_B$ distinguishes the two. In 2D the O(3) magnetisation cannot order at $T > 0$ (Mermin–Wagner), but the discrete $\sigma$ can: there is a finite-temperature Ising-nematic transition with no magnetic order (Chandra, Coleman and Larkin, 1990). This is the prototype of a vestigial order, treated in Section 21.6.

## 21.4 Intertwined orders

### 21.4.1 Competing, coexisting, intertwined

Phase diagrams of correlated materials usually contain several orders close in energy. If two orders merely compete, each suppresses the other through a biquadratic term $\kappa\vert\psi_1\vert^2\vert\psi_2\vert^2$ with $\kappa > 0$. Fradkin, Kivelson and Tranquada (2015) proposed a stronger notion for the cuprates: orders are **intertwined** when they arise from a common parent state and are *linearly* coupled by symmetry, so that one induces the other. The striped cuprates are the reference case: in La$_{2-x}$Ba$_x$CuO$_4$ near $x = 1/8$, spin stripes of period $8a$, charge stripes of period $4a$ and an apparent decoupling of superconducting layers occur together. The common parent proposed for them is a pair-density wave.

### 21.4.2 How to find the couplings: a symmetry recipe

1. List the order parameters with their momenta and their transformation under the symmetry operations: lattice translations $T_{\mathbf a}$, the point group, time reversal $\mathcal T$, and the U(1) gauge transformation $c\to e^{i\theta/2}c$ under which a charge-$2e$ pair amplitude picks up $e^{i\theta}$.
2. Write all products up to the order you need and keep those invariant under every operation. Translation invariance means the momenta add up to zero (or a reciprocal lattice vector); gauge invariance means the charges add up to zero.
3. A term *linear* in one order parameter and nonlinear in others means the latter **induce** the former; a term quadratic in each means competition or cooperation.

Apply this to a uniform $s$- or $d$-wave superconductor $\Delta_0$, a PDW with components $\Delta_{\pm\mathbf Q}$ (Eq. 20.16), a CDW $\rho_{\mathbf K}$ (with $\rho_{-\mathbf K} = \rho^*_{\mathbf K}$), and an Ising nematic $N$. The transformation rules are:

| Order | $T_{\mathbf a}$ | U(1) gauge | $\mathcal T$ | inversion |
|---|---|---|---|---|
| $\Delta_0$ | $\Delta_0$ | $e^{i\theta}\Delta_0$ | $\Delta_0^*$ | $\Delta_0$ |
| $\Delta_{\mathbf Q}$ | $e^{i\mathbf Q\cdot\mathbf a}\Delta_{\mathbf Q}$ | $e^{i\theta}\Delta_{\mathbf Q}$ | $\Delta_{-\mathbf Q}^*$ | $\Delta_{-\mathbf Q}$ |
| $\rho_{\mathbf K}$ | $e^{i\mathbf K\cdot\mathbf a}\rho_{\mathbf K}$ | $\rho_{\mathbf K}$ | $\rho_{\mathbf K}$ | $\rho_{-\mathbf K} = \rho_{\mathbf K}^*$ |
| $N$ | $N$ | $N$ | $N$ | $N$ |

The lowest-order invariants that are linear in one field are then

$$
\begin{aligned}
F_{\rm int} = {}& g_1\big[\rho_{2\mathbf Q}^*\,\Delta_{\mathbf Q}\Delta_{-\mathbf Q}^* + {\rm c.c.}\big] + g_2\big[\rho_{\mathbf Q}^*\,(\Delta_0^*\Delta_{\mathbf Q} + \Delta_{-\mathbf Q}^*\Delta_0) + {\rm c.c.}\big] \\
&+ g_3\big[\Delta_{4e}^*\,\Delta_{\mathbf Q}\Delta_{-\mathbf Q} + {\rm c.c.}\big] + g_4\,N\big(\vert\Delta_{\mathbf Q_x}\vert^2 + \vert\Delta_{-\mathbf Q_x}\vert^2 - \vert\Delta_{\mathbf Q_y}\vert^2 - \vert\Delta_{-\mathbf Q_y}\vert^2\big),
\end{aligned} \tag{21.15}
$$

where in the last term the PDW has components along both $\mathbf Q_x$ and $\mathbf Q_y$ on the square lattice. Read each term as a statement:

- a PDW at $\pm\mathbf Q$ induces a CDW at $2\mathbf Q$ ($g_1$) — the charge period is *half* the pair period, as in the stripe phenomenology;
- coexisting uniform SC and PDW induce a CDW at $\mathbf Q$ itself ($g_2$);
- a bidirectional pair of PDW components carries a translation-invariant composite of charge $4e$ ($g_3$);
- a unidirectional PDW (only $\pm\mathbf Q_x$) induces Ising nematic order ($g_4$).

Check one: under $T_{\mathbf a}$ the $g_1$ term becomes $e^{-2i\mathbf Q\cdot\mathbf a}e^{i\mathbf Q\cdot\mathbf a}e^{i\mathbf Q\cdot\mathbf a} = 1$ times itself; under U(1), $\Delta_{\mathbf Q}\Delta_{-\mathbf Q}^*$ is neutral. Both invariant. The same bookkeeping for a hexagonal lattice with three PDW components at $\mathbf Q_1 + \mathbf Q_2 + \mathbf Q_3 = 0$ allows the cubic term

$$
F_{6e} = g_6\big[\Delta_{6e}^*\,\Delta_{\mathbf Q_1}\Delta_{\mathbf Q_2}\Delta_{\mathbf Q_3} + {\rm c.c.}\big], \tag{21.16}
$$

a translation-invariant composite of three pairs: a **charge-6e** order parameter (Problem 21.7).

## 21.5 Higher-charge superconductivity: charge-4e and charge-6e

A condensate of objects with charge $q$ has a flux quantum $h/q$. Ordinary superconductors have $q = 2e$ and $\Phi_0 = h/2e$. A **charge-4e** condensate is a state in which $\langle\Delta\Delta\rangle\ne0$ while $\langle\Delta\rangle = 0$: quartets condense but pairs do not. Its signatures are flux quantisation in units of $h/4e$ (half the usual Little–Parks period in a ring) and the absence of the usual single-pair Josephson coupling to an ordinary superconductor. Charge-6e is defined analogously with $h/6e$.

Two routes to such states have been worked out theoretically.

1. **Melting a PDW** (Berg, Fradkin and Kivelson, 2009; Agterberg and Tsunetsugu, 2008). Write $\Delta_{\pm\mathbf Q} = \vert\Delta\vert e^{i(\theta\pm\varphi)}$, with $\theta$ the superconducting phase and $\varphi$ the sliding phase of the density wave. Then $\Delta_{\mathbf Q}\Delta_{-\mathbf Q}\propto e^{2i\theta}$ (charge-4e) and $\Delta_{\mathbf Q}\Delta_{-\mathbf Q}^*\propto e^{2i\varphi}$ (CDW at $2\mathbf Q$). Topological defects can disorder $\varphi$ (dislocations of the PDW) without disordering $e^{2i\theta}$, leaving a charge-4e superconductor; or disorder $\theta$ (vortices) without disordering $e^{2i\varphi}$, leaving a CDW. Single-valuedness of $\Delta_{\pm\mathbf Q}$ allows windings $(n_\theta, n_\varphi)$ of $(\theta,\varphi)$ in units of $2\pi$ that are both integers or both half-integers; the half-integer defect — a half vortex bound to a half dislocation — is the characteristic excitation of a PDW. For three PDW components on a hexagonal lattice the analogous argument leaves $\Delta_{\mathbf Q_1}\Delta_{\mathbf Q_2}\Delta_{\mathbf Q_3}$ ordered: charge-6e (Eq. 21.16).
2. **Melting a two-component superconductor.** For an $E$-irrep superconductor $\boldsymbol\eta = (\eta_1,\eta_2)$ (Section 20.6), the bilinears $\eta_1^2 + \eta_2^2$ (charge-4e, $s$-wave), $(\vert\eta_1\vert^2 - \vert\eta_2\vert^2, 2\,\mathrm{Re}\,\eta_1^*\eta_2)$ (nematic, charge neutral) and $2\,\mathrm{Im}\,\eta_1^*\eta_2$ (chirality, TRS-odd) can survive when the pair condensate does not. For a nematic superconductor this gives a route to charge-4e order (Fernandes and Fu, 2021), and in all cases a vestigial nematic or chiral metal above $T_c$ (Hecker and Schmalian, 2018).

Experimental status should be stated carefully. Flux-oscillation measurements in ring devices made from CsV3Sb5 flakes have been reported with periods that the authors interpreted as $h/4e$ and $h/6e$. Such measurements are difficult — the effective ring area, multiple loops, inhomogeneous superconductivity and vortex dynamics can all produce fractional periods — and the result needs independent reproduction. Treat charge-4e and charge-6e superconductivity in kagome metals as an open hypothesis, and check the latest literature for confirmations or alternative explanations.

## 21.6 Vestigial order

### 21.6.1 The idea

Let $\boldsymbol\psi$ be a multicomponent primary order parameter — two stripe magnetisations, two PDW components, the two components of an $E$-irrep superconductor. A bilinear $O = \boldsymbol\psi^\dagger\Gamma\boldsymbol\psi$ that transforms nontrivially breaks only *part* of the symmetry broken by $\boldsymbol\psi$. In mean field, $\langle O\rangle = \langle\boldsymbol\psi\rangle^\dagger\Gamma\langle\boldsymbol\psi\rangle$ vanishes whenever $\langle\boldsymbol\psi\rangle$ does, so $O$ orders exactly at the primary transition. Beyond mean field, $\langle O\rangle$ is the average of a *product*, which can be nonzero while $\langle\boldsymbol\psi\rangle = 0$. A phase with $\langle O\rangle\ne0$, $\langle\boldsymbol\psi\rangle = 0$ is a **vestigial** phase (Nie, Tarjus and Kivelson, 2014; Fernandes, Orth and Schmalian, 2019). The phase sequence on cooling is then: disordered → vestigial (composite orders, primary does not) → primary.

Vestigial phases need strong fluctuations of the primary order. Three common sources:

- **Low dimensionality.** Continuous symmetries cannot break at $T > 0$ in 2D, but the discrete symmetry of the composite can (the $J_1$–$J_2$ magnet of Section 21.3.3).
- **Frustration and near-degeneracy**, which spread the primary fluctuations over a large phase space.
- **Quenched disorder.** Impurities couple linearly to the phase of an incommensurate CDW (a random field for a continuous variable), which destroys its long-range order in $d\le4$ (the Imry–Ma argument). The Ising-nematic composite also feels disorder, through random strain, but a random field on a *discrete* order parameter destroys order only in $d\le2$. A vestigial nematic can therefore survive in 3D where the CDW has become short-ranged (Nie, Tarjus and Kivelson, 2014).

### 21.6.2 A preemptive nematic from Gaussian fluctuations

Here is the calculation behind the "spin-driven nematic" scenario of the Fe-based materials (Fernandes et al., 2012), stripped to its core. Two real fields $M_1, M_2$ (the stripe amplitudes at $(\pi,0)$ and $(0,\pi)$, treated as scalars for simplicity) have a Gaussian energy with mass $r$ (the distance to the magnetic transition) and a quartic coupling that favours one stripe over the other:

$$
F[M] = \int d^2x\,\Big[\tfrac12(\nabla M_1)^2 + \tfrac12(\nabla M_2)^2 + \tfrac r2\big(M_1^2 + M_2^2\big) - \tfrac g4\big(M_1^2 - M_2^2\big)^2\Big], \qquad g > 0. \tag{21.17}
$$

Decouple the last term with a field $\phi$ conjugate to $M_1^2 - M_2^2$: $-\frac g4(M_1^2 - M_2^2)^2\to-\frac\phi2(M_1^2 - M_2^2) + \frac{\phi^2}{4g}$. At the saddle point, $\phi = g\langle M_1^2 - M_2^2\rangle$ and the two fields have masses $r\mp\phi$. With classical (thermal) fluctuations in 2D, $\langle M_i^2\rangle = T\int\frac{d^2q}{(2\pi)^2}\frac{1}{q^2 + r_i}$, so

$$
\phi = gT\int\frac{d^2q}{(2\pi)^2}\Big[\frac{1}{q^2 + r - \phi} - \frac1{q^2 + r + \phi}\Big]\;\xrightarrow{\;\phi\to0\;}\;2g\phi\,T\int\frac{d^2q}{(2\pi)^2}\frac{1}{(q^2 + r)^2} = \frac{g T}{2\pi r}\,\phi. \tag{21.18}
$$

A nonzero solution first appears at $r_{\rm nem} = gT/2\pi > 0$, i.e. while the magnetic correlation length $\xi = r^{-1/2}$ is still finite: the nematic transition **preempts** magnetism (Problem 21.8). The mechanism is the infrared divergence of $\int d^dq\,(q^2 + r)^{-2}$ as $r\to0$ ($\propto1/r$ in 2D, $\propto r^{-1/2}$ in 3D): close enough to the magnetic instability, any $g > 0$ wins in this Gaussian treatment. It is most robust in 2D, where O(3) magnetic order is pushed to $T = 0$ while the Ising-nematic transition stays at finite $T$. A full treatment (O(3) spins, the isotropic quartic term that renormalises $r$ self-consistently, interlayer coupling; Fernandes et al., 2012) shows that the nematic and magnetic transitions can be split and second order, or merge into a single first-order transition — the two behaviours seen across the Fe-pnictide phase diagrams.

### 21.6.3 The Ashkin–Teller model

The cleanest lattice model of vestigial order is the Ashkin–Teller model (Ashkin and Teller, 1943): two Ising spins $\sigma_i, \tau_i$ per site of the square lattice with

$$
H = -\sum_{\langle ij\rangle}\Big[J\big(\sigma_i\sigma_j + \tau_i\tau_j\big) + K\,\sigma_i\sigma_j\tau_i\tau_j\Big]. \tag{21.19}
$$

Think of $\sigma$ and $\tau$ as the Néel orders of the two sublattices of the $J_1$–$J_2$ magnet; their product $p_i = \sigma_i\tau_i$ then says which stripe forms — the Ising nematic. Two limits are exact:

- $K = 0$: two decoupled 2D Ising models, $T_\sigma = 2J/\ln(1 + \sqrt2) = 2.269J$, and $\langle p\rangle = \langle\sigma\rangle\langle\tau\rangle$ orders exactly at the same temperature. No vestigial phase.
- $J = 0$: $H = -K\sum p_ip_j$ is an Ising model for $p$, which orders at $2.269K$, while $\sigma$ is completely free and never orders. The vestigial phase extends to $T = 0$.

For $K$ sufficiently larger than $J$ (roughly $K > J$ on the square lattice) there are two transitions: $p$ orders first, near $2.269K$ (slightly above, since $J$ adds to the effective $p$–$p$ coupling), and $\sigma, \tau$ order at a lower temperature. Inside the $p$-ordered phase, $\tau_i = p\,\sigma_i$ with uniform $p$, and Eq. (21.19) becomes $-2J\sum\sigma_i\sigma_j$ + const: an Ising model with coupling $2J$, so $T_\sigma\approx2.269\times2J$. The lab simulates $J = 0.25$, $K = 1$, for which these estimates give $T_p\approx2.3$ and $T_\sigma\approx1.13$.

## 21.7 Charge density wave meets nematic: the 3Q problem on hexagonal lattices

### 21.7.1 Symmetry of the coupling

Return to the real 3Q order of Chapter 19, $\phi_i$ at $\mathbf M_1,\mathbf M_2,\mathbf M_3$, with the Landau functional Eq. (19.18). Under translations $\phi_i\to\pm\phi_i$, so the squares $\phi_i^2$ are translation invariant, and under the point group they are permuted among themselves ($C_3$ cycles them; $C_2$, inversion and the mirrors through $\Gamma$ fix or swap them). A three-dimensional permutation representation decomposes into the trivial irrep, spanned by $\sum_i\phi_i^2$, and a two-dimensional one, which here is $E_{2g}$ (it is even under $C_2$ and inversion). An orthonormal basis of the $E_{2g}$ part is

$$
\mathbf B(\boldsymbol\phi) = \Big(\frac{2\phi_1^2 - \phi_2^2 - \phi_3^2}{\sqrt6},\;\frac{\phi_2^2 - \phi_3^2}{\sqrt2}\Big). \tag{21.20}
$$

The lowest-order invariant linking the CDW and the nematic is therefore bilinear in $\boldsymbol\phi$ and linear in $\mathbf N$, and the full functional is

$$
F[\boldsymbol\phi,\mathbf N] = F_{\rm 3Q}[\boldsymbol\phi] + F_{\rm P}[\mathbf N] - \lambda\,\mathbf N\cdot\mathbf B(\boldsymbol\phi), \tag{21.21}
$$

with $F_{\rm 3Q}$ from Eq. (19.18) and $F_{\rm P}$ from Eq. (21.3). Two observations carry most of the physics.

1. **An isotropic 3Q CDW does not induce nematicity.** For $\phi_1 = \phi_2 = \phi_3$, $\mathbf B = 0$: the star-of-David and tri-hexagonal patterns of Chapter 19 are $C_6$ symmetric and exert no field on $\mathbf N$. Nematic order requires either a 1Q (stripe) CDW, or an anisotropic 3Q state with unequal amplitudes, or an independent nematic instability.
2. **The nematic channel renormalises the CDW anisotropy.** If $\mathbf N$ is massive ($a_N > 0$), integrate it out at Gaussian order: $\mathbf N = \lambda\mathbf B/2a_N$, giving $-\lambda^2\vert\mathbf B\vert^2/4a_N$. Using the identity (Problem 21.5)

$$
\vert\mathbf B\vert^2 = \sum_i\phi_i^4 - \frac13\Big(\sum_i\phi_i^2\Big)^2, \tag{21.22}
$$

the quartic coefficients of Eq. (19.18) become

$$
v_{\rm eff} = v - \frac{\lambda^2}{4a_N}, \qquad u_{\rm eff} = u + \frac{\lambda^2}{12a_N}. \tag{21.23}
$$

Without the cubic term, $v > 0$ favours 3Q and $v < 0$ favours 1Q. Strong nemato-CDW coupling ($\lambda^2 > 4a_Nv$) therefore pushes the system towards a stripe CDW, which the cubic term $\beta\phi_1\phi_2\phi_3$ resists, because only the 3Q state gains energy from it.

### 21.7.2 The anisotropic 3Q state

Between "isotropic 3Q" and "1Q + nematic" the lab finds a third state: all three $\phi_i$ nonzero but unequal (one strong, two equal weak components), with $\mathbf N\ne0$ along a Potts direction. This is a $C_2$-symmetric 3Q charge order — exactly the kind of state discussed for the kagome metals. Its appearance can be understood from the local stability of the isotropic 3Q state. Expand about $\phi_i = \bar\phi$ with a distortion $\delta\boldsymbol\phi = \epsilon\,\hat{\mathbf e}$ in the $E_{2g}$ subspace ($\sum_i\delta\phi_i = 0$). Using the 3Q stationarity condition to eliminate $\alpha$, the quadratic energy of the distortion is $k_E\epsilon^2$ with (Problem 21.6)

$$
k_E = -\beta\bar\phi + 4v\bar\phi^2, \tag{21.24}
$$

and $\mathbf B = 2\bar\phi\,\epsilon\,\hat{\mathbf n}$ to linear order, where $\hat{\mathbf n}$ is the unit vector of $\mathbf B$-space matching $\hat{\mathbf e}$. Minimising $k_E\epsilon^2 - 2\lambda\bar\phi\epsilon\vert\mathbf N\vert + a_N\vert\mathbf N\vert^2$ over $\epsilon$ leaves $(a_N - \lambda^2\bar\phi^2/k_E)\vert\mathbf N\vert^2$: the isotropic 3Q state is locally unstable to the anisotropic one when

$$
\boxed{\;\lambda > \lambda_s = \frac{\sqrt{a_Nk_E}}{\bar\phi}\;} \tag{21.25}
$$

The cubic term enters $k_E$ with the sign that *stiffens* the 3Q state ($-\beta\bar\phi > 0$ for the sign of $\beta$ chosen by the order), which is why $\lambda_s$ lies above the value $\lambda_0 = \sqrt{4a_Nv}$ where $v_{\rm eff}$ changes sign. Because the cubic Potts term $c_N$ and the cubic terms of the CDW expansion are nonzero in the anisotropic direction, the actual transition into the anisotropic state is (weakly) first order and occurs somewhat before $\lambda_s$.

### 21.7.3 What this means for AV3Sb5 — stated cautiously

In CsV3Sb5 the 2×2 charge order sets in near 94 K. A range of probes — STM topographs and quasiparticle interference, transport and magnetotransport in rotating fields, elastoresistance, NMR and optical measurements — have reported twofold ($C_2$) anisotropies in the charge-ordered state (see Zhao et al., 2021, and Nie et al., 2022, for two influential examples; Nie et al. interpret their data as an electronic nematic of Potts type that develops within the CDW phase). The interpretation is not settled, for at least three reasons.

- **Stacking.** If the three-dimensional charge order has a 2×2×2 or 2×2×4 structure in which successive layers are shifted, the crystal symmetry is already lowered to orthorhombic (or lower) at the CDW transition. $C_2$ anisotropy is then not spontaneous nematicity but a structural consequence of the CDW. In the language of Eq. (21.21), the stacking pattern acts as a field on $\mathbf N$.
- **Strain and surfaces.** Small uniaxial strains from mounting, and surface reconstructions seen by STM, select one of three domains and can make an otherwise symmetric state look anisotropic.
- **Onset temperature.** Different experiments place the onset of $C_2$ behaviour at the CDW transition or at a lower temperature, and sample dependence is significant.

The Landau theory of this section turns these possibilities into distinct, testable predictions: a spontaneous Potts nematic should show a Curie–Weiss-like $E_{2g}$ elastoresistance above its own transition and a first-order (or 2D-Potts) onset, whereas a stacking-induced anisotropy should follow the CDW order parameter and show no separate divergence. The research project at the end of this chapter develops this into a calculation.

## 21.8 Worked examples

### Worked example 1 — Order parameter just above a continuous Pomeranchuk transition

*Problem.* At the van Hove filling the lab finds $\chi_d = 1.7817/t$ and $c_4 = +1.4070t$ evaluated at $g_c = 0.5612t$. Predict $\Phi$ at $g = 0.600t$ from Eq. (21.8) and compare with the numerical value $\Phi = 0.083$.

*Solution.* The quadratic coefficient is $A = \frac g2(1 - g\chi_d)$; at $g = 0.6t$, $g\chi_d = 0.6\times1.7817 = 1.0690$, so $A = 0.3\times(-0.0690) = -0.0207t$. The quartic coefficient scales as $g^4$ (Eq. 21.9): $c_4(0.6) = 1.4070\times(0.6/0.5612)^4 = 1.4070\times1.3066 = 1.838t$. Minimising $A\Phi^2 + c_4\Phi^4$ gives $\Phi^2 = -A/2c_4 = 0.0207/3.677 = 0.00563$, so

$$
\Phi\approx0.075.
$$

The numerical minimisation of the full $\Omega(\Phi)$ gives $0.083$: the two agree to about 10 %, and the difference comes from the $\Phi^6$ term at a reduced coupling $g\chi_d - 1\approx0.07$ that is not very small. *Sanity check:* $\Phi\propto(g - g_c)^{1/2}$ is the mean-field exponent; halving $g - g_c$ would reduce $\Phi$ by $\sqrt2$.

### Worked example 2 — Reading a nemato-elastic experiment

*Problem.* An elastoresistance experiment finds a Curie–Weiss temperature $\theta$ below the structural transition $T_s$. (a) What is $\lambda^2/(ac_0)$? (b) At what temperature above $T_s$ is the shear modulus reduced to half its bare value? (c) If the material is driven so that $\theta\to0$ by doping while $\lambda^2/(ac_0)$ stays fixed, where does the structural transition end?

*Solution.* (a) Eq. (21.13): $\lambda^2/(ac_0) = T_s - \theta$. (b) Eq. (21.14): $c_{\rm eff}/c_0 = \frac12$ when $T - T_s = \frac12(T - \theta)$, i.e. $T = 2T_s - \theta$, a distance $T_s - \theta$ above $T_s$. (c) $T_s = \theta + \lambda^2/(ac_0)$ stays positive when $\theta = 0$: the lattice coupling alone would keep a structural transition at $T_s = \lambda^2/(ac_0)$. The nematic quantum critical point is reached only when $\theta = -\lambda^2/(ac_0)$, i.e. the *bare electronic* Curie–Weiss temperature must be negative. This is why the coupling to the lattice cuts off nematic quantum criticality: the nemato-elastic coupling makes the nematic fluctuations at $\mathbf q\to0$ massive in most directions, a point emphasised in the theory of nematic quantum critical metals. *Sanity check:* with $\lambda = 0$, $T_s = \theta$ and $c_{\rm eff} = c_0$ at all $T$.

## Lab 21 — Pomeranchuk instability, CDW–nematic coupling and vestigial order

Run from the repository root:

```bash
python3 code/labs/ch21_nematic_intertwined.py
```

The script has three independent parts, writes three figures to `docs/figures/ch21/`, and asserts 17 physics checks. On a loaded four-core machine it ran in 36 s.

**Part A — mean-field Pomeranchuk instability.** The model is Eq. (21.6) with $t' = -0.3t$, $T = 0.05t$, on a shifted $160\times160$ $k$ grid. `omega(Phi, g, mu)` is Eq. (21.7) and is minimised over $\Phi$ for 77 values of $g$; `chi_d(mu)` is Eq. (21.9); the quartic coefficient $c_4$ is computed from a finite-difference third derivative of $f$. Printed output:

```text
  at vHs (mu = 4t'): chi_d = 1.7817/t, linearised g_c = 1/chi_d = 0.5612 t; numerical onset g = 0.600 t
     quartic Landau coefficient at g_c: c4 = +1.4070 t -> continuous transition expected
  away (mu = 4t' - 0.6t): chi_d = 0.3589/t, linearised g_c = 1/chi_d = 2.7861 t; numerical onset g = 1.750 t
     quartic Landau coefficient at g_c: c4 = -19.5243 t -> first-order transition expected
  at vHs: onset g = 0.600 (g_c = 0.561), Phi just above onset = 0.083
  away  : onset g = 1.750 (g_c = 2.786), Phi just above onset = 0.387
```

The checks verify the self-consistency $\Phi = 2\langle d_{\mathbf k}f\rangle$ of the minimiser at $g = 1.3g_c$ ($\Phi = 0.1761$ and $0.6313$), that the van Hove singularity lowers $g_c$, that the onset at the van Hove filling is continuous and within one grid step of $g\chi_d = 1$, and that away from it the order jumps to $\Phi = 0.387$ before $g\chi_d = 1$.

![Left: Pomeranchuk order parameter versus coupling at the van Hove filling (continuous onset at the dashed line g chi_d = 1) and away from it (first-order jump before g chi_d = 1). Right: Fermi surface at the van Hove filling without order (dashed, C4) and with d-wave Pomeranchuk order at g = 1.3 g_c (red, C2).](../figures/ch21/pomeranchuk.png)

The right panel shows what the order does: at the van Hove filling the undistorted Fermi surface passes through the saddle points $(\pm\pi,0)$, $(0,\pm\pi)$; with $\Phi = 0.176$ the surface opens along $k_y$ and closes along $k_x$ — a change of Fermi-surface topology produced by a $\mathbf q = 0$ order.

**Part B — 3Q CDW coupled to a Potts nematic.** `F_GL` is Eq. (21.21) with $\alpha = -0.5$, $\beta = -0.3$, $u = 1$, $v = 0.3$, $a_N = 0.4$, $c_N = 0.1$, $b_N = 1$, minimised by BFGS from random starts for 31 values of $\lambda\in[0,3]$ plus a fine scan of $\lambda\in[0.88, 1.00]$ in steps of 0.005. Output (abridged; amplitudes sorted, angle of $\mathbf N$ in degrees):

```text
  lam    |phi|_max  |phi|_mid  |phi|_min   |N|     angle(N)   F
  0.00   0.2868    0.2868    0.2868   0.0000       nan   -0.06348
  0.90   0.2868    0.2868    0.2868   0.0000       nan   -0.06348
  1.20   0.5351    0.0000    0.0000   0.2496    240.00   -0.07625
  3.00   0.9237    0.0000    0.0000   0.7015    240.00   -0.47281
  fine scan of the switching region:
  0.920   0.2868    0.2868    0.2868   0.0000       nan   -0.063477
  0.930   0.4445    0.1600    0.1600   0.1415    120.00   -0.063593
  0.940   0.4731    0.1130    0.1130   0.1682    240.00   -0.063838
  0.950   0.4960    0.0443    0.0443   0.1893    240.00   -0.064172
  0.960   0.5010    0.0000    0.0000   0.1948    240.00   -0.064566
  E2 stiffness of the isotropic 3Q state k_E = 0.1848; local instability at lam_s = 0.948
  anisotropic 3Q (all phi_i > 0, N != 0) for 0.925 <= lam <= 0.950; N appears at lam_1 = 0.925, 1Q from lam_2 = 0.955
  v_eff = v - lam^2/(4 aN) changes sign at lam = 0.693
  pure Potts nematic ... first order at aN = cN^2/(4 bN) = 0.0025, jump |N| = cN/(2 bN) = 0.0500
```

Read it from top to bottom. (1) For $\lambda\le0.92$ the ground state is the isotropic 3Q CDW with $\bar\phi = 0.2868$ and $\mathbf N = 0$, *even though* $v_{\rm eff}$ of Eq. (21.23) turned negative at $\lambda_0 = 0.693$: the cubic term holds the 3Q state together. (2) At $\lambda_1 = 0.925$ the system jumps into the anisotropic 3Q state (at $\lambda = 0.93$: amplitudes $0.4445, 0.1600, 0.1600$ and $\vert\mathbf N\vert = 0.1415$); the jump comes just before the local instability $\lambda_s = 0.948$ of Eq. (21.25), as expected for a first-order transition. (3) The two weak components shrink continuously and vanish at $\lambda_2 = 0.955$: a 1Q stripe CDW with $\mathbf N$ along a Potts direction. (4) Beyond that, $\phi$ and $\mathbf N$ grow together. The angle of $\mathbf N$ is always $0°$, $120°$ or $240°$ (different domains); with $c_N > 0$ the pure nematic would prefer $60°$, $180°$, $300°$, so here the CDW coupling, not the Potts cubic term, picks the direction. The checks verify Eq. (21.22), $\mathbf B = 0$ for equal amplitudes, $\lambda_0 < \lambda_1\le\lambda_s$, the anisotropic window, the Potts directions and Eq. (21.4).

![Left: CDW amplitudes and nematic order versus the CDW–nematic coupling lambda; the isotropic 3Q state gives way, through a narrow anisotropic 3Q window, to a 1Q CDW with nematic order. Right: mean-field 3-state Potts nematic alone, with its first-order jump at a_N = c_N^2/4b_N.](../figures/ch21/gl_cdw_nematic.png)

**Part C — vestigial order in the Ashkin–Teller model.** Metropolis Monte Carlo of Eq. (21.19) on a $24\times24$ lattice with checkerboard single flips plus joint flips $(\sigma_i,\tau_i)\to(-\sigma_i,-\tau_i)$ that keep $p_i$ (without them $\sigma$ domains freeze once $p$ has ordered); cooling from 3.0 to 0.6 with 300 + 500 sweeps per temperature. Output (abridged):

```text
   T     |  J=0.25,K=1: m_sigma  m_(sigma tau) |  J=1,K=0: m_sigma  m_(sigma tau)
  2.60  |        0.048     0.266        |       0.206     0.076
  2.40  |        0.046     0.521        |       0.364     0.174
  2.20  |        0.062     0.851        |       0.750     0.561
  2.00  |        0.068     0.932        |       0.912     0.832
  1.60  |        0.092     0.984        |       0.979     0.959
  1.40  |        0.151     0.994        |       0.991     0.982
  1.20  |        0.375     0.999        |       0.997     0.994
  1.00  |        0.910     1.000        |       0.999     0.999
  vestigial window (m_p > 0.7, m_sigma < 0.3) at T = [2.2 2.  1.8 1.6 1.4]
```

For $J = 0.25$, $K = 1$ the composite $p = \sigma\tau$ orders near $T\approx2.3$–$2.4$ while $\sigma$ stays near its finite-size background (0.04–0.09 for 576 spins) down to $T = 1.6$, rises to 0.151 at $T = 1.4$ and 0.375 at $T = 1.2$, and is ordered by $T = 1.0$ — just as the estimates of Section 21.6.3 ($T_p\approx2.3$, $T_\sigma\approx1.13$) predict. For the decoupled case $J = 1$, $K = 0$ both order together near the 2D Ising temperature 2.269, and $m_p\approx m_\sigma^2$ (at $T = 2.0$: $0.912^2 = 0.832$, measured 0.832).

![Monte Carlo order parameters of the Ashkin–Teller model on a 24 x 24 lattice. Left (J = 0.25, K = 1): the composite sigma*tau orders far above the primary sigma — a vestigial phase. Right (J = 1, K = 0): decoupled Ising models, composite and primary order together.](../figures/ch21/vestigial_ashkin_teller.png)

**Things to try.**

1. Part A: scan $\mu$ through the van Hove filling at several $T$ and map where $c_4$ changes sign; you should find a tricritical point on the $T$–$\mu$ phase boundary.
2. Part B: change the sign or size of $c_N$ and find whether the anisotropic 3Q state becomes "one weak, two strong" components.
3. Part C: compute Binder cumulants of $\sigma$ and $p$ for $L = 16, 24, 32$ and locate the two transitions by their crossings.

## Quiz

**Q1 (single answer).** An electronic nematic phase on the square lattice

- **A.** breaks translation symmetry and $C_4$;
- **B.** breaks $C_4$ down to $C_2$ and preserves translations;
- **C.** breaks time reversal;
- **D.** must be accompanied by magnetic order.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. "Nematic" means rotational symmetry breaking with translations intact (Section 21.1).
    2. A, a translation-breaking state, would be a smectic (stripe) phase, not a nematic.
    3. C and D are possible *additional* properties of some nematics but not part of the definition; FeSe is nematic without magnetic order.

**Q2 (multiple answers).** For an $E_{2g}$ nematic $N = N_1 + iN_2$ on a lattice with $D_{6h}$ symmetry, which terms may appear in the Landau free energy?

- **A.** $\vert N\vert^2$;
- **B.** $\mathrm{Re}\,N^2 = N_1^2 - N_2^2$;
- **C.** $\mathrm{Re}\,N^3 = N_1^3 - 3N_1N_2^2$;
- **D.** $\mathrm{Im}\,N^3$;
- **E.** $\vert N\vert^4$.

??? success "Answer and line-by-line reasoning"
    **A, C and E.**

    1. Under $C_6$, $N\to e^{2\pi i/3}N$ (Eq. 21.2). $\vert N\vert^2$, $\vert N\vert^4$ are invariant: A, E.
    2. $N^2\to e^{4\pi i/3}N^2$ is not invariant: B is excluded.
    3. $N^3\to N^3$ is invariant under $C_6$. Under the mirror $N\to N^*$, $\mathrm{Re}\,N^3$ is even and $\mathrm{Im}\,N^3$ odd: C allowed, D excluded.

**Q3 (single answer).** In mean field, the transition of a three-state Potts nematic is

- **A.** continuous with Ising exponents;
- **B.** first order, because of the cubic invariant;
- **C.** absent, because the order parameter has two components;
- **D.** continuous, with the order parameter rotating freely.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Along the best direction $F = a_NN^2 - \vert c_N\vert N^3 + b_NN^4$.
    2. A cubic term makes the ordered minimum degenerate with $N = 0$ while $a_N > 0$: a jump $\Delta N = \vert c_N\vert/2b_N$ at $a_N = c_N^2/4b_N$ (Eq. 21.4; lab: 0.0025 and 0.05).
    3. Beyond mean field the 2D Potts transition is continuous; mean field is not the last word, but the question asks about mean field.

**Q4 (numerical).** In Lab 21 at the van Hove filling, $\chi_d = 1.7817/t$. What is the linearised Pomeranchuk threshold $g_c$, and why is it smaller than at $\mu = 4t' - 0.6t$ ($\chi_d = 0.3589/t$)?

??? success "Answer and line-by-line reasoning"
    **$g_c = 1/\chi_d = 0.561t$** (versus $2.786t$ away from the van Hove filling).

    1. The quadratic coefficient of Eq. (21.8) changes sign at $g\chi_d = 1$.
    2. $\chi_d$ is the density of states weighted by $d_{\mathbf k}^2$. At the van Hove filling the Fermi surface passes through the saddle points $(\pi,0)$, $(0,\pi)$, where $d_{\mathbf k}^2 = 4$ is maximal *and* the density of states diverges logarithmically. Both factors enhance $\chi_d$.

**Q5 (multiple answers).** Which statements about the quartic coefficient $c_4$ of Eq. (21.9) are correct at low temperature?

- **A.** $c_4\propto-\rho''_{d^4}(\mu)$, the curvature of the $d^4$-weighted density of states.
- **B.** $c_4 > 0$ when $\mu$ is at a peak of the weighted density of states.
- **C.** $c_4 < 0$ implies a first-order transition at fixed $\mu$, before $g\chi_d = 1$.
- **D.** $c_4$ is always positive by stability of the Fermi liquid.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. $f'''\to-\delta''$ gives Eq. (21.10): A.
    2. At a maximum the curvature is negative: $c_4 > 0$, B (lab: $+1.4070t$ at the van Hove filling).
    3. With $c_4 < 0$ the $\Phi^4$ term is destabilising, the minimum appears at finite $\Phi$ before the quadratic coefficient changes sign: C (lab: jump to $\Phi = 0.387$ at $g = 1.75t < g_c = 2.786t$).
    4. D is false: the Fermi liquid's stability concerns the quadratic coefficient, not the sign of $c_4$.

**Q6 (single answer).** An elastoresistance measurement on a crystal clamped to a piezo stack, analysed with Eq. (21.11), measures above $T_s$

- **A.** the nematic susceptibility renormalised by the lattice, diverging at $T_s$;
- **B.** the bare electronic nematic susceptibility, diverging at $\theta < T_s$;
- **C.** the shear modulus;
- **D.** the magnetic susceptibility at $(\pi,0)$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. With imposed strain, the strain is not free to relax; minimising only over $N$ gives $N = \lambda\varepsilon/[a(T - \theta)]$.
    2. So $d\eta/d\varepsilon\propto1/(T - \theta)$ with the bare $\theta$ (Eq. 21.12), and $T_s = \theta + \lambda^2/ac_0 > \theta$ (Eq. 21.13).
    3. C is a different measurement probing the same physics (Eq. 21.14); D is not measured.

**Q7 (multiple answers).** A PDW with components $\Delta_{\pm\mathbf Q}$ (charge $2e$ each) implies by symmetry the composite orders

- **A.** $\Delta_{\mathbf Q}\Delta^*_{-\mathbf Q}$: a CDW at $2\mathbf Q$;
- **B.** $\Delta_{\mathbf Q}\Delta_{-\mathbf Q}$: a uniform condensate of charge $4e$;
- **C.** $\Delta_{\mathbf Q}\Delta^*_{\mathbf Q}$: a CDW at $2\mathbf Q$;
- **D.** $\Delta_{\mathbf Q}\Delta_{-\mathbf Q}$: a CDW at $\mathbf Q$.

??? success "Answer and line-by-line reasoning"
    **A and B.**

    1. Momenta add: $\mathbf Q - (-\mathbf Q) = 2\mathbf Q$ for A; $\mathbf Q + (-\mathbf Q) = 0$ for B.
    2. Charges add: A is neutral (a density), B carries $4e$.
    3. C is $\vert\Delta_{\mathbf Q}\vert^2$, uniform and neutral; D has zero momentum and charge $4e$, not a CDW.

**Q8 (single answer).** A ring made of a charge-6e superconductor shows magnetoresistance oscillations with flux period

- **A.** $h/2e$; **B.** $h/e$; **C.** $h/6e$; **D.** $h/3e$.

??? success "Answer and line-by-line reasoning"
    **C.**

    1. Single-valuedness of a condensate of charge $q$ around the ring quantises the fluxoid in units of $h/q$.
    2. $q = 6e$ gives $h/6e$, one third of the conventional period. (Experimentally, fractional periods can have other origins; see Section 21.5.)

**Q9 (multiple answers).** Which statements about vestigial order are correct?

- **A.** In mean-field theory a composite $\boldsymbol\psi^\dagger\Gamma\boldsymbol\psi$ orders exactly when $\boldsymbol\psi$ does.
- **B.** A vestigial phase needs strong fluctuations of the primary order.
- **C.** In the Ashkin–Teller model with $K > J$, $\langle\sigma\tau\rangle\ne0$ while $\langle\sigma\rangle = 0$ in an intermediate temperature window.
- **D.** A vestigial order breaks more symmetries than the primary order.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: in mean field $\langle O\rangle = \langle\boldsymbol\psi\rangle^\dagger\Gamma\langle\boldsymbol\psi\rangle$.
    2. B: only fluctuations make $\langle\boldsymbol\psi^\dagger\Gamma\boldsymbol\psi\rangle\ne0$ with $\langle\boldsymbol\psi\rangle = 0$ (Eq. 21.18 is an explicit example).
    3. C: the lab finds the window $T\in[1.4, 2.2]$ for $J = 0.25$, $K = 1$.
    4. D is backwards: the vestigial phase breaks a *subset* of the primary's symmetries.

**Q10 (single answer).** Why does an isotropic 3Q charge density wave ($\phi_1 = \phi_2 = \phi_3$) not induce nematic order through the coupling $-\lambda\mathbf N\cdot\mathbf B(\boldsymbol\phi)$?

- **A.** Because $\lambda$ must vanish by symmetry.
- **B.** Because $\mathbf B(\boldsymbol\phi)$, the $E_{2g}$ part of $(\phi_1^2,\phi_2^2,\phi_3^2)$, vanishes for equal amplitudes.
- **C.** Because the cubic term $\beta\phi_1\phi_2\phi_3$ cancels it.
- **D.** Because charge order and nematic order live at different momenta.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\mathbf B$ in Eq. (21.20) is a traceless combination of the squares; equal squares give zero.
    2. A is false: the coupling is allowed. C confuses the stiffness of the 3Q state (Eq. 21.24) with the coupling itself. D is false: $\mathbf B$ is built from $\phi_i^2$, which have zero momentum.

## Practice problems

### Problem 21.1 — The Pomeranchuk criterion in two dimensions  (difficulty: ★★☆)

A 2D isotropic Fermi liquid (both spins, area $A$) has Fermi momentum $k_F$, velocity $v_F$, density of states $N(0) = k_F/\pi v_F$ per unit area, and a spin-symmetric Landau function $f(\theta - \theta')$. Deform the Fermi surface by $\delta k_F(\theta)$, the same for both spins, and derive Eq. (21.5).

??? success "Solution (line by line)"
    **Step 1.** Write $u(\theta) = v_F\delta k_F(\theta)$. The energy to second order is $\delta E = \sum_{\mathbf k\sigma}(\varepsilon_{\mathbf k} - \mu)\delta n_{\mathbf k\sigma} + \frac{1}{2A}\sum_{\mathbf k\sigma,\mathbf k'\sigma'}f_{\mathbf k\mathbf k'}\delta n_{\mathbf k\sigma}\delta n_{\mathbf k'\sigma'}$.

    **Step 2 (kinetic term).** States between $k_F$ and $k_F + \delta k_F$ are filled (or emptied when $\delta k_F < 0$; the integrand $\varepsilon - \mu$ changes sign with it):

    $$
    \delta E_{\rm kin} = 2A\int\frac{d\theta}{(2\pi)^2}\int_{k_F}^{k_F + \delta k_F}k\,dk\,v_F(k - k_F) = 2A\frac{k_F v_F}{(2\pi)^2}\int d\theta\,\frac{\delta k_F^2}{2} = A\,\frac{N(0)}{2}\int\frac{d\theta}{2\pi}u(\theta)^2.
    $$

    **Step 3 (interaction term).** The excess density per unit angle is $2k_F\delta k_F/(2\pi)^2 = N(0)u(\theta)/2\pi$. Therefore

    $$
    \delta E_{\rm int} = \frac A2\int d\theta\,d\theta'\,\frac{N(0)u(\theta)}{2\pi}\frac{N(0)u(\theta')}{2\pi}f(\theta - \theta') = A\frac{N(0)}2\int\frac{d\theta}{2\pi}\frac{d\theta'}{2\pi}u(\theta)F(\theta - \theta')u(\theta'),
    $$

    with $F = N(0)f$.

    **Step 4 (Fourier).** With $u = \sum_\ell u_\ell e^{i\ell\theta}$ and $F = \sum_\ell F_\ell e^{i\ell\theta}$, $\int\frac{d\theta}{2\pi}u^2 = \sum_\ell\vert u_\ell\vert^2$ and the double integral equals $\sum_\ell F_\ell\vert u_\ell\vert^2$. Hence

    $$
    \boxed{\;\frac{\delta E}{A} = \frac{N(0)}{2}\sum_\ell\big(1 + F_\ell\big)\vert u_\ell\vert^2\;}
    $$

    Stability: $1 + F_\ell > 0$ for every $\ell$.

    **Sanity check.** $\ell = 0$ changes the density: $\delta E/A = \frac{N(0)}2(1 + F_0)u_0^2$ with $\delta n = N(0)u_0$ gives the inverse compressibility $\propto(1 + F_0)/N(0)$, the standard Fermi-liquid result. $\ell = 1$ is a rigid shift of the Fermi surface, i.e. a current-carrying state; for a Galilean-invariant 2D liquid $1 + F_1 = m^*/m$ in this convention, so the $\ell = 1$ condition is simply $m^* > 0$.

### Problem 21.2 — Landau expansion of the mean-field Pomeranchuk problem  (difficulty: ★★★)

Starting from Eq. (21.7), derive Eqs. (21.8)–(21.10). Explain why no odd powers of $\Phi$ appear on the square lattice, and why the analogous expansion for an $E_{2g}$ form factor on a hexagonal lattice has a cubic term.

??? success "Solution (line by line)"
    **Step 1.** Let $x = g\Phi$ and $\langle\cdot\rangle = N_s^{-1}\sum_{\mathbf k}$. Differentiating, $\partial_x\Omega_{\rm el} = -2\langle d f(\xi - xd)\rangle$.

    **Step 2.** Expand $f(\xi - xd) = f - xdf' + \frac{x^2d^2}{2}f'' - \frac{x^3d^3}{6}f''' + \dots$:

    $$
    \partial_x\Omega_{\rm el} = -2\langle df\rangle + 2x\langle d^2f'\rangle - x^2\langle d^3f''\rangle + \frac{x^3}{3}\langle d^4f'''\rangle.
    $$

    **Step 3.** On the square lattice $C_4$ maps $d_{\mathbf k}\to-d_{\mathbf k}$ and leaves $\xi_{\mathbf k}$ invariant, so every average of an odd power of $d$ vanishes: $\langle df\rangle = \langle d^3f''\rangle = 0$.

    **Step 4.** Integrate in $x$: $\Omega_{\rm el} - \Omega_{\rm el}(0) = x^2\langle d^2f'\rangle + \frac{x^4}{12}\langle d^4f'''\rangle$. With $\langle d^2f'\rangle = -\chi_d/2$ and the $\frac g2\Phi^2$ term,

    $$
    \boxed{\;\Omega - \Omega(0) = \frac g2(1 - g\chi_d)\Phi^2 + \frac{g^4}{12}\langle d^4f'''\rangle\Phi^4\;}
    $$

    which is Eq. (21.8) with $c_4 = \frac{2}{24}g^4\langle d^4f'''\rangle$.

    **Step 5.** At low $T$, $f'(\xi)\to-\delta(\xi)$, so $f'''\to-\delta''$ and $\langle d^4f'''\rangle = -\int d\epsilon\,\rho_{d^4}(\epsilon)\delta''(\epsilon - \mu) = -\rho''_{d^4}(\mu)$, giving Eq. (21.10).

    **Step 6 (hexagonal).** For an $E_{2g}$ form factor $d_1(\mathbf k)$, $C_3$ does not map $d_1\to-d_1$; instead $(d_1, d_2)$ rotate into each other and $\langle d_1^3\delta(\xi)\rangle$ need not vanish. Indeed $\langle(d_1 + id_2)^3\,\cdot\rangle$ is $C_3$ invariant, so the expansion contains $\mathrm{Re}\,N^3$ (Eq. 21.3) with a coefficient $\propto\langle\mathrm{Re}(d_1 + id_2)^3f''\rangle$.

    **Sanity check.** At the van Hove filling of the square lattice the lab finds $c_4 = +1.4070t > 0$ (peak, negative curvature), and $c_4 = -19.52t$ on the flank — the signs predicted by Step 5.

### Problem 21.3 — Nemato-elastic coupling  (difficulty: ★★☆)

Using Eq. (21.11), derive (a) the clamped-strain response Eq. (21.12), (b) $T_s$, Eq. (21.13), (c) the softening Eq. (21.14), and (d) the strain response to stress $d\varepsilon/d\sigma$ above $T_s$.

??? success "Solution (line by line)"
    **Step 1 (a).** At fixed $\varepsilon$ and small $N$, $\partial_NF = a(T - \theta)N - \lambda\varepsilon = 0$, so $N = \lambda\varepsilon/[a(T - \theta)]$ and $d\eta/d\varepsilon = \gamma\lambda/[a(T - \theta)]$.

    **Step 2 (b).** At $\sigma = 0$, $\partial_\varepsilon F = -\lambda N + c_0\varepsilon = 0$ gives $\varepsilon = \lambda N/c_0$. Substituting, $-\lambda N\varepsilon + \frac{c_0}2\varepsilon^2 = -\frac{\lambda^2N^2}{2c_0}$, so the quadratic coefficient is $\frac a2(T - \theta) - \frac{\lambda^2}{2c_0}$, which vanishes at

    $$
    \boxed{\;T_s = \theta + \frac{\lambda^2}{ac_0}\;}
    $$

    **Step 3 (c).** Instead eliminate $N$ at fixed $\varepsilon$ (above $T_s$): $-\lambda N\varepsilon + \frac a2(T - \theta)N^2\to-\frac{\lambda^2\varepsilon^2}{2a(T - \theta)}$. The effective modulus is $c_{\rm eff} = c_0 - \frac{\lambda^2}{a(T - \theta)}$, i.e. $\frac{c_{\rm eff}}{c_0} = \frac{T - \theta - \lambda^2/ac_0}{T - \theta} = \frac{T - T_s}{T - \theta}$.

    **Step 4 (d).** With stress, $\partial_\varepsilon F = 0$ gives $\sigma = c_{\rm eff}\varepsilon$, so

    $$
    \frac{d\varepsilon}{d\sigma} = \frac1{c_{\rm eff}} = \frac{1}{c_0}\frac{T - \theta}{T - T_s},
    $$

    which diverges at $T_s$ (not at $\theta$).

    **Sanity check.** Two different "susceptibilities" diverge at two different temperatures: the clamped one at $\theta$, the free one at $T_s$. This is the content of the statement that the lattice bootstraps the electronic transition.

### Problem 21.4 — Mean-field three-state Potts nematic  (difficulty: ★☆☆)

For Eq. (21.3) with $c_N = 0.1$, $b_N = 1$: (a) find the three ordered directions; (b) the first-order transition $a_N^*$ and the jump; (c) the spinodal $a_N^{\rm sp}$ below which the ordered state is metastable — i.e. the largest $a_N$ at which an ordered local minimum exists.

??? success "Solution (line by line)"
    **Step 1 (a).** $c_N\vert N\vert^3\cos3\vartheta$ is minimised at $\cos3\vartheta = -1$: $\vartheta = 60°, 180°, 300°$ (directors at $30°$, $90°$, $150°$).

    **Step 2 (b).** Along these directions $F = a_NN^2 - c_NN^3 + b_NN^4$. From Eq. (21.4), $a_N^* = c_N^2/4b_N = 0.0025$ and $\Delta N = c_N/2b_N = 0.05$ — the lab's values.

    **Step 3 (c).** A local minimum at $N > 0$ requires $\partial_NF/N = 2a_N - 3c_NN + 4b_NN^2 = 0$ to have real roots: $9c_N^2 - 32a_Nb_N\ge0$, so

    $$
    \boxed{\;a_N^{\rm sp} = \frac{9c_N^2}{32b_N} = 0.0028\;}
    $$

    **Sanity check.** $a_N^{\rm sp} > a_N^* > 0$: on cooling, the ordered minimum appears first (0.0028), becomes the ground state next (0.0025), and the disordered state becomes unstable last ($a_N = 0$) — the standard hysteresis window of a first-order transition, identical in form to the 3Q CDW in Chapter 19.

### Problem 21.5 — Integrating out the nematic: 1Q versus 3Q  (difficulty: ★★☆)

(a) Prove the identity Eq. (21.22). (b) Derive Eq. (21.23). (c) Set $\beta = 0$ and compare the energies of the 1Q state ($\phi_1\ne0$) and the isotropic 3Q state with the renormalised coefficients. Show that 1Q wins exactly when $v_{\rm eff} < 0$.

??? success "Solution (line by line)"
    **Step 1 (a).** $\vert\mathbf B\vert^2 = \frac{(2\phi_1^2 - \phi_2^2 - \phi_3^2)^2}{6} + \frac{(\phi_2^2 - \phi_3^2)^2}{2}$. Write $s_i = \phi_i^2$. Expanding, $\frac{4s_1^2 + s_2^2 + s_3^2 - 4s_1s_2 - 4s_1s_3 + 2s_2s_3}{6} + \frac{3s_2^2 + 3s_3^2 - 6s_2s_3}{6} = \frac{4(s_1^2 + s_2^2 + s_3^2) - 4(s_1s_2 + s_1s_3 + s_2s_3)}{6}$. With $(\sum s_i)^2 = \sum s_i^2 + 2\sum_{i<j}s_is_j$ this is $\frac23\big[\sum s_i^2 - \sum_{i<j}s_is_j\big] = \sum s_i^2 - \frac13(\sum s_i)^2$. $\checkmark$

    **Step 2 (b).** With $F_N = a_N\vert\mathbf N\vert^2 - \lambda\mathbf N\cdot\mathbf B$ (dropping $c_N$, $b_N$ at this order), $\mathbf N = \lambda\mathbf B/2a_N$ and $F_N = -\lambda^2\vert\mathbf B\vert^2/4a_N = -\frac{\lambda^2}{4a_N}\sum\phi_i^4 + \frac{\lambda^2}{12a_N}(\sum\phi_i^2)^2$. Adding to $u(\sum\phi^2)^2 + v\sum\phi^4$ gives Eq. (21.23).

    **Step 3 (c).** 1Q: $F = \alpha\phi^2 + (u + v)\phi^4$, minimum $-\alpha^2/4(u + v)$. Isotropic 3Q with $\phi_i = \phi$: $F = 3\alpha\phi^2 + (9u + 3v)\phi^4$, minimum $-9\alpha^2/4(9u + 3v) = -\alpha^2/4(u + v/3)$.

    **Step 4.** With renormalised coefficients, $u_{\rm eff} + v_{\rm eff} = u + v - \lambda^2/6a_N$ and $u_{\rm eff} + v_{\rm eff}/3 = u + v/3$ (unchanged — the isotropic 3Q state has $\mathbf B = 0$). 1Q wins when $u + v - \lambda^2/6a_N < u + v/3$, i.e.

    $$
    \boxed{\;\lambda^2 > 4a_Nv\quad\Longleftrightarrow\quad v_{\rm eff} < 0\;}
    $$

    **Sanity check.** Lab parameters: $\lambda_0 = \sqrt{4\times0.4\times0.3} = 0.693$, as printed. With $\beta\ne0$ the 3Q state gains extra energy and the switch moves to larger $\lambda$ (lab: anisotropic 3Q from 0.925, 1Q from 0.955).

### Problem 21.6 — Stiffness of the isotropic 3Q state and the anisotropic instability  (difficulty: ★★★)

Derive Eq. (21.24) and Eq. (21.25), and evaluate $k_E$ and $\lambda_s$ for the lab parameters ($\alpha = -0.5$, $\beta = -0.3$, $u = 1$, $v = 0.3$, $a_N = 0.4$, $\bar\phi = 0.2868$).

??? success "Solution (line by line)"
    **Step 1 (stationarity).** For $\phi_i = \bar\phi$, $F = 3\alpha\bar\phi^2 + \beta\bar\phi^3 + (9u + 3v)\bar\phi^4$. Then $\partial_{\bar\phi}F = 0$ gives $\alpha = -\frac{\beta\bar\phi}{2} - (6u + 2v)\bar\phi^2$.

    **Step 2 (second order in $\delta\phi$, with $\sum\delta\phi_i = 0$).**
    - $\alpha\sum\phi_i^2\to\alpha\sum\delta\phi_i^2$;
    - $\beta\phi_1\phi_2\phi_3\to\beta\bar\phi(\delta\phi_1\delta\phi_2 + \delta\phi_2\delta\phi_3 + \delta\phi_3\delta\phi_1) = -\frac{\beta\bar\phi}2\sum\delta\phi_i^2$, using $(\sum\delta\phi_i)^2 = 0$;
    - $u(\sum\phi_i^2)^2$: $\sum\phi_i^2 = 3\bar\phi^2 + \sum\delta\phi_i^2$ (linear term vanishes), so this gives $6u\bar\phi^2\sum\delta\phi_i^2$;
    - $v\sum\phi_i^4\to6v\bar\phi^2\sum\delta\phi_i^2$.

    **Step 3.** Sum and insert Step 1:

    $$
    k_E = \alpha - \frac{\beta\bar\phi}{2} + 6(u + v)\bar\phi^2 = -\beta\bar\phi - (6u + 2v)\bar\phi^2 + (6u + 6v)\bar\phi^2 = \boxed{-\beta\bar\phi + 4v\bar\phi^2}
    $$

    **Step 4 (coupling).** For $\delta\boldsymbol\phi = \epsilon(2,-1,-1)/\sqrt6$, $\delta B_1 = \frac{2\bar\phi}{\sqrt6}(2\delta\phi_1 - \delta\phi_2 - \delta\phi_3) = 2\bar\phi\epsilon$, $\delta B_2 = 0$. Minimising $k_E\epsilon^2 - 2\lambda\bar\phi\epsilon N_1 + a_NN_1^2$ over $\epsilon$ gives $(a_N - \lambda^2\bar\phi^2/k_E)N_1^2$, negative for $\lambda > \sqrt{a_Nk_E}/\bar\phi$.

    **Step 5 (numbers).** $-\beta\bar\phi = 0.3\times0.2868 = 0.0860$, $4v\bar\phi^2 = 1.2\times0.08225 = 0.0987$, $k_E = 0.1847$; $\lambda_s = \sqrt{0.4\times0.1847}/0.2868 = 0.2718/0.2868 = 0.948$.

    **Sanity check.** The lab prints $k_E = 0.1848$ and $\lambda_s = 0.948$, and finds the (first-order) onset of $\mathbf N$ slightly earlier, at $\lambda_1 = 0.925$.

### Problem 21.7 — Charge-6e from a three-component PDW  (difficulty: ★★☆)

A PDW on a hexagonal lattice has components $\Delta_{\mathbf Q_j}$, $j = 1,2,3$, with $\vert\mathbf Q_j\vert$ equal and the $\mathbf Q_j$ at 120° to each other. (a) Show that $\Delta_{\mathbf Q_1}\Delta_{\mathbf Q_2}\Delta_{\mathbf Q_3}$ is translation invariant and find its charge. (b) What are the composites $\Delta_{\mathbf Q_1}\Delta^*_{\mathbf Q_2}$? (c) For the M points of the kagome Brillouin zone, does the same argument work?

??? success "Solution (line by line)"
    **Step 1 (a).** Under $T_{\mathbf a}$ the product picks up $e^{i(\mathbf Q_1 + \mathbf Q_2 + \mathbf Q_3)\cdot\mathbf a}$. Three equal vectors at 120° sum to zero, so the phase is 1 for every $\mathbf a$. Under U(1) each factor gives $e^{i\theta}$: total $e^{3i\theta}$, i.e. three pairs, **charge $6e$**.

    **Step 2 (b).** $\Delta_{\mathbf Q_1}\Delta^*_{\mathbf Q_2}$ is neutral and carries momentum $\mathbf Q_1 - \mathbf Q_2$, of magnitude $\sqrt3\vert\mathbf Q\vert$: a CDW at the three wavevectors $\mathbf Q_i - \mathbf Q_j$.

    **Step 3 (c).** The M points $\mathbf M_1 = \mathbf b_1/2$, $\mathbf M_2 = \mathbf b_2/2$, $\mathbf M_3 = -(\mathbf b_1 + \mathbf b_2)/2$ sum to zero, so $\Delta_{\mathbf M_1}\Delta_{\mathbf M_2}\Delta_{\mathbf M_3}$ is a charge-6e invariant too. Moreover $2\mathbf M_i$ is a reciprocal lattice vector, so $\Delta_{\mathbf M_i}$ and $\Delta_{-\mathbf M_i}$ are the same component, and $\Delta_{\mathbf M_i}^2$ is a uniform charge-4e composite.

    $$
    \boxed{\;\Delta_{6e}\sim\Delta_{\mathbf Q_1}\Delta_{\mathbf Q_2}\Delta_{\mathbf Q_3},\qquad\text{flux quantum }h/6e\;}
    $$

    **Sanity check.** If the three components are locked to a uniform $\Delta_0$ (coexisting SC), $\Delta_0^*\Delta_{\mathbf Q_j}$ is a CDW at $\mathbf Q_j$ and the 6e composite is no longer the leading order: higher-charge phases require the charge-2e condensate to be *absent*.

### Problem 21.8 — A preemptive nematic from Gaussian fluctuations  (difficulty: ★★★)

(a) Derive Eq. (21.18) and the onset $r_{\rm nem} = gT/2\pi$ in 2D. (b) Repeat in 3D. (c) In 2D, the magnetic correlation length is $\xi = r^{-1/2}$. Express the condition for the nematic transition as a condition on $\xi$.

??? success "Solution (line by line)"
    **Step 1 (decoupling).** $-\frac g4X^2 = \min_\phi\big[-\frac\phi2X + \frac{\phi^2}{4g}\big]$ with $X = M_1^2 - M_2^2$; the minimum is at $\phi = gX$. In the saddle-point approximation $X\to\langle X\rangle$, and the quadratic action has masses $r_1 = r - \phi$, $r_2 = r + \phi$.

    **Step 2 (Gaussian averages).** For a classical field with energy $\frac12\int[(\nabla M)^2 + r_iM^2]$ at temperature $T$, $\langle M_i(x)^2\rangle = T\int\frac{d^dq}{(2\pi)^d}\frac1{q^2 + r_i}$.

    **Step 3 (linearise).** $\frac{1}{q^2 + r - \phi} - \frac1{q^2 + r + \phi}\approx\frac{2\phi}{(q^2 + r)^2}$, so $\phi = 2g\phi T I_d(r)$ with $I_d = \int\frac{d^dq}{(2\pi)^d}(q^2 + r)^{-2}$.

    **Step 4 (2D).** $I_2 = \frac1{2\pi}\int_0^\infty\frac{q\,dq}{(q^2 + r)^2} = \frac{1}{4\pi r}$. The condition $1 = 2gTI_2$ gives

    $$
    \boxed{\;r_{\rm nem} = \frac{gT}{2\pi}\;}
    $$

    **Step 5 (3D).** $I_3 = \frac1{2\pi^2}\int_0^\infty\frac{q^2dq}{(q^2 + r)^2} = \frac{1}{8\pi\sqrt r}$, so $1 = \frac{gT}{4\pi\sqrt r}$ and $r_{\rm nem} = (gT/4\pi)^2$ — still positive, but parametrically smaller (second order in $g$).

    **Step 6 (c).** In 2D, $\xi_{\rm nem}^2 = 1/r_{\rm nem} = 2\pi/gT$: the nematic orders once the magnetic correlation length reaches $\xi\sim\sqrt{2\pi/gT}$, i.e. at a *finite* magnetic correlation length.

    **Sanity check.** $g\to0$ gives $r_{\rm nem}\to0$: without the anisotropic quartic coupling there is no nematic, and both orders appear together (if at all). And $r_{\rm nem}\propto T$: the effect is driven by thermal fluctuations and disappears in this classical treatment as $T\to0$.

### Problem 21.9 — The Ashkin–Teller model: limits, estimates and a mean-field subtlety  (difficulty: ★★☆)

For Eq. (21.19) on the square lattice ($z = 4$): (a) show that ordering $p = \sigma\tau$ breaks only part of the global symmetry; (b) in a single-site mean-field theory with $m_\sigma = m_\tau = m$ and $m_p$ independent, find the transition of $p$ at $m = 0$ and that of $\sigma$ at $m_p = 1$; (c) explain why (b) gives a vestigial phase even though Q9 (A) says that mean field cannot.

??? success "Solution (line by line)"
    **Step 1 (a).** The symmetries are $\sigma\to-\sigma$, $\tau\to-\tau$ and $\sigma\leftrightarrow\tau$ (together the group $D_4$). $p$ is invariant under the exchange and the joint flip but odd under a single flip, so ordering $p$ breaks only that $\mathbb Z_2$.

    **Step 2 (b).** Replace neighbours by averages. The site Hamiltonian is $h = -z\big[J m(\sigma + \tau) + Km_p\,\sigma\tau\big]$ (dropping cross terms of higher order in small averages). At $m = 0$: $m_p = \tanh(zKm_p/T)$, so $T_p^{\rm MF} = zK = 4K$. At $m_p = 1$ ($\tau = \sigma$): $h = -2zJm\sigma$ + const, $m = \tanh(2zJm/T)$, so $T_\sigma^{\rm MF} = 2zJ = 8J$. For $J = 0.25$, $K = 1$: $T_p^{\rm MF} = 4$, $T_\sigma^{\rm MF} = 2$.

    **Step 3 (c).** Q9 (A) refers to the Landau theory of the *primary fields* $m_\sigma$, $m_\tau$ alone, where the composite is literally $m_\sigma m_\tau$. A single-site mean field instead treats the on-site product $\sigma_i\tau_i$ exactly, i.e. it promotes $p$ to an independent local degree of freedom with its own coupling $K$. That is legitimate here because $K$ is a microscopic coupling of $p$; in a model where the composite has no microscopic coupling of its own (Eq. 21.17), only fluctuations generate it.

    $$
    \boxed{\;T_p^{\rm MF} = zK,\qquad T_\sigma^{\rm MF}\big\vert_{m_p = 1} = 2zJ\;}
    $$

    **Sanity check.** Replacing $z\to2/\ln(1 + \sqrt2) = 2.269$ (the exact 2D Ising $T_c/J$) turns these into the estimates $T_p\approx2.27$, $T_\sigma\approx1.13$ quoted in Section 21.6.3 and confirmed by the lab; mean field overestimates both by the usual factor $4/2.269 = 1.76$.

## Research project — Spontaneous Potts nematic or stacking-induced anisotropy? Microscopic CDW–nematic couplings and $E_{2g}$ strain response in kagome AV3Sb5

!!! info "At a glance"
    **Question:** For realistic kagome band structures with the 2×2 charge order of AV3Sb5, what are the coefficients $a_N$, $c_N$ and $\lambda$ of Eq. (21.21), is the isotropic 3Q state close to the anisotropic-3Q instability of Eq. (21.25), and how does the $E_{2g}$ strain response (an elastoresistance proxy) differ between a spontaneous Potts nematic and a $C_2$ anisotropy imposed by 3D stacking of the CDW?
    **Test beds:** kagome CsV3Sb5 (and K, Rb analogues); controls: the nearest-neighbour kagome model of Lab 19, the square-lattice Pomeranchuk model of Lab 21
    **Methods:** bond-order mean field on 2×2 and 2×2×2 supercells (Lab 19), Landau-coefficient extraction by finite differences, $E_{2g}$ strain applied through hopping modulations, Wannier models from DFT (Chapter 16)
    **Compute:** workstation (tight-binding stages); small cluster only if Wannier models and DFT strain derivatives are computed from scratch
    **Target journals:** Phys. Rev. B for a careful coefficient study; a letter only if a sharp, falsifiable prediction emerges (for example a sign change of the $E_{2g}$ response at the CDW transition that distinguishes the scenarios)

### Why it matters
Section 21.7.3 described the unsettled interpretation of twofold anisotropy in CsV3Sb5. Phenomenological Landau theories can produce any of the observed behaviours by choosing coefficients; what is missing is a microscopic estimate of those coefficients, made in the same framework for the two competing scenarios. A calculation that says "for realistic bands, $\lambda$ is this large compared with $\lambda_s$, and the stacking field on $\mathbf N$ is this large", together with a distinct prediction for an $E_{2g}$ strain experiment, would make the debate testable.

### The open question (what is not known, stated precisely)
(i) In a microscopic model with the observed 2×2 charge order, is the isotropic 3Q state far from, near, or beyond the instability towards an anisotropic 3Q state? (ii) How large is the effective field on $\mathbf N$ produced by the stacking patterns proposed for the 3D charge order? (iii) Does the $E_{2g}$ strain response (computed as the anisotropy of the Drude weight or of the Fermi-surface quadrupole under $E_{2g}$ strain) show a separate Curie–Weiss divergence below $T_{\rm CDW}$ in either scenario? Many experimental and theoretical papers on nematicity and stacking in AV3Sb5 have appeared since 2021: **search arXiv for the latest work before starting, and reformulate the question around what is genuinely missing.**

### Plan, step by step (with checkpoints and the expected numbers at each)
1. **Reproduce Lab 21, part B.** *Checkpoint:* $\lambda_0 = 0.693$, $k_E = 0.1848$, $\lambda_s = 0.948$, anisotropic 3Q window $0.925\le\lambda\le0.950$, 1Q from $0.955$.
2. **Microscopic $k_E$.** In the Lab 19 supercell code (p- and m-type fillings), add an anisotropic bond order $\delta\boldsymbol\phi\propto(2,-1,-1)$ to the isotropic 3Q state and compute the energy change. *Checkpoint:* $k_E > 0$ at the fillings where Lab 19 found a stable 3Q state.
3. **Microscopic nematic channel.** Define $\mathbf N$ as an $E_{2g}$ modulation of nearest-neighbour hoppings (bond-nematic) and compute $a_N$ from the $E_{2g}$ bond susceptibility of the normal state (bubble with bond form factors, as in Chapter 17), $c_N$ from the third-order response, and $\lambda$ from the mixed derivative $\partial^3E/\partial N\,\partial\phi_i\,\partial\phi_j$. *Checkpoint:* the symmetry relations of Eq. (21.20) hold numerically (e.g. the mixed derivative vanishes for the combinations orthogonal to $\mathbf B$).
4. **Compare $\lambda$ with $\lambda_s$.** Using the microscopic $a_N$, $k_E$, $\bar\phi$, evaluate Eq. (21.25). Record its dependence on filling and on the nearest-neighbour interaction.
5. **Stacking.** Build a 2×2×2 supercell with two layers and an interlayer hopping; impose the stacking patterns discussed in the literature (in-phase, and shifted between layers) and compute the induced $\mathbf N$ at zero intrinsic nematic coupling. *Checkpoint:* in-phase stacking induces $\mathbf N = 0$; shifted stacking induces $\mathbf N\ne0$ along a Potts direction.
6. **$E_{2g}$ strain response.** Add an $E_{2g}$ strain through hopping modulations and compute $d\vert\mathbf N\vert/d\varepsilon$ and the anisotropy of the Drude weight versus temperature in a finite-temperature mean field across $T_{\rm CDW}$, for the two scenarios. *Expected:* a spontaneous nematic shows a Curie–Weiss-like rise towards its own transition; a stacking-induced anisotropy tracks the CDW order parameter.
7. **Wannier model.** Repeat steps 2–6 with a Wannier model of CsV3Sb5 (Chapter 16) and report which conclusions survive.

### What makes it publishable (the new result, figures the paper needs)
A table of microscopic Landau coefficients ($a_N$, $c_N$, $\lambda$, $k_E$, the stacking field) for model and Wannier bands; a figure placing the materials on the $(\lambda/\lambda_s$, stacking field) plane; temperature-dependent $E_{2g}$ responses for the two scenarios, with a clear qualitative difference that an experiment could check. A negative result — for example "the stacking field dominates by an order of magnitude for any realistic parameters" — is also worth reporting if it is converged and the assumptions are explicit.

### Risks, controls and how to know you are wrong
- *Mean field* overestimates ordering tendencies and misses Potts fluctuations; quote ratios ($\lambda/\lambda_s$), not absolute temperatures.
- *Domain averaging:* experiments on unstrained samples average over three Potts domains; any predicted response must be computed for a detwinning (strained) geometry.
- *Basis dependence:* "nematic order" defined on bonds, on orbitals or on the Fermi surface are different operators with the same symmetry; show that conclusions do not depend on the choice, or state which one you use.
- *Electron–phonon coupling* contributes to $\lambda$ and to the stacking energetics; a purely electronic calculation can be qualitatively wrong (Chapter 19).
- If your microscopic model does not reproduce a stable 2×2 3Q state in the first place, stop and fix that before computing nematic couplings.

### Starting point in this repository (which lab to extend and how)
Extend `code/labs/ch21_nematic_intertwined.py`, part B, by replacing the phenomenological coefficients with values computed from `code/labs/ch19_density_waves.py`, part B (2×2 supercell, bond classes, finite-temperature mean field). Add an $E_{2g}$ hopping modulation and a second layer. Use the RPA tools of [Chapter 17](ch17-rpa-instabilities.md) for the normal-state bond susceptibilities and [Chapter 16](ch16-ab-initio-downfolding.md) for Wannier models.

## Further reading

- I. Ia. Pomeranchuk, *Sov. Phys. JETP* **8**, 361 (1959) — stability of the Fermi liquid against Fermi-surface deformations.
- S. A. Kivelson, E. Fradkin and V. J. Emery, *Nature* **393**, 550 (1998) — electronic liquid-crystal phases of a doped Mott insulator.
- C. J. Halboth and W. Metzner, *Phys. Rev. Lett.* **85**, 5162 (2000) — $d$-wave Fermi-surface deformations in the Hubbard model.
- V. Oganesyan, S. A. Kivelson and E. Fradkin, *Phys. Rev. B* **64**, 195109 (2001) — quantum theory of a nematic Fermi fluid.
- I. Khavkine, C.-H. Chung, V. Oganesyan and H.-Y. Kee, *Phys. Rev. B* **70**, 155110 (2004) — first-order Pomeranchuk transitions in lattice models.
- E. Fradkin, S. A. Kivelson, M. J. Lawler, J. P. Eisenstein and A. P. Mackenzie, *Annu. Rev. Condens. Matter Phys.* **1**, 153 (2010) — nematic Fermi fluids in condensed matter.
- F. Y. Wu, *Rev. Mod. Phys.* **54**, 235 (1982) — the Potts model.
- J. Ashkin and E. Teller, *Phys. Rev.* **64**, 178 (1943) — the Ashkin–Teller model.
- P. Chandra, P. Coleman and A. I. Larkin, *Phys. Rev. Lett.* **64**, 88 (1990) — Ising transition in frustrated Heisenberg models.
- J.-H. Chu, H.-H. Kuo, J. G. Analytis and I. R. Fisher, *Science* **337**, 710 (2012) — divergent nematic susceptibility from elastoresistance.
- H.-H. Kuo, J.-H. Chu, J. C. Palmstrom, S. A. Kivelson and I. R. Fisher, *Science* **352**, 958 (2016) — nematic quantum criticality in optimally doped Fe-based superconductors.
- R. M. Fernandes, A. V. Chubukov, J. Knolle, I. Eremin and J. Schmalian, *Phys. Rev. B* **85**, 024534 (2012) — preemptive nematic order in the iron pnictides.
- R. M. Fernandes, A. V. Chubukov and J. Schmalian, *Nature Physics* **10**, 97 (2014) — what drives nematic order in iron-based superconductors?
- E. Fradkin, S. A. Kivelson and J. M. Tranquada, *Rev. Mod. Phys.* **87**, 457 (2015) — theory of intertwined orders in high-temperature superconductors.
- L. Nie, G. Tarjus and S. A. Kivelson, *Proc. Natl. Acad. Sci. USA* **111**, 7980 (2014) — quenched disorder and vestigial nematicity.
- R. M. Fernandes, P. P. Orth and J. Schmalian, *Annu. Rev. Condens. Matter Phys.* **10**, 133 (2019) — intertwined vestigial order in quantum materials.
- D. F. Agterberg and H. Tsunetsugu, *Nature Physics* **4**, 639 (2008); E. Berg, E. Fradkin and S. A. Kivelson, *Nature Physics* **5**, 830 (2009) — defects of PDWs and charge-4e superconductivity.
- D. F. Agterberg et al., *Annu. Rev. Condens. Matter Phys.* **11**, 231 (2020) — the physics of pair-density waves.
- R. M. Fernandes and L. Fu, *Phys. Rev. Lett.* **127**, 047001 (2021) — charge-4e superconductivity from multicomponent nematic pairing.
- M. Hecker and J. Schmalian, *npj Quantum Materials* **3**, 26 (2018) — vestigial nematic order and superconductivity in doped Bi2Se3.
- Y. Cao et al., *Science* **372**, 264 (2021) — nematicity and competing orders in magic-angle graphene.
- H. Zhao et al., *Nature* **599**, 216 (2021) — cascade of correlated electron states in CsV3Sb5 (STM).
- L. Nie et al., *Nature* **604**, 59 (2022) — charge-density-wave-driven electronic nematicity in CsV3Sb5.
- T. Neupert, M. M. Denner, J.-X. Yin, R. Thomale and M. Z. Hasan, *Nature Physics* **18**, 137 (2022) — review of charge order and superconductivity in kagome materials.
