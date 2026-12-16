# Chapter 17 — RPA, nesting, van Hove singularities and Fermi-surface instabilities

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch17-rpa-instabilities/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch17-rpa-instabilities/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive the multi-orbital random-phase approximation (RPA) for spin and charge channels with full orbital indices, starting from time-dependent Hartree–Fock.
    - State and use the generalised Stoner criterion: the leading eigenvalue of $U\chi_0(\mathbf q)$ and its eigenvector, which tells you *what* orders and not just *when*.
    - Derive the $\ln^2$ divergence of the square-lattice susceptibility from nesting plus a van Hove singularity, and contrast it with the kagome lattice.
    - Explain kagome sublattice interference: why p-type van Hove points suppress on-site channels and favour bond order driven by the nearest-neighbour Coulomb $V$.
    - Compute critical $U$ and $V$ for spin density waves, site charge order, bond order and loop currents at both kagome van Hove fillings.
    - Build the spin-fluctuation pairing vertex that Chapter [20](ch20-unconventional-sc.md) uses, and know when RPA cannot be trusted.

**Prerequisites:** Chapters [2](ch02-lattices-test-beds.md), [4](ch04-linear-response.md), [6](ch06-hubbard-model.md) and [9](ch09-mean-field.md) · **Lab:** `code/labs/ch17_rpa_instabilities.py` · **Test beds:** kagome AV3Sb5 (A = K, Rb, Cs), CsTi3Bi5, ScV6Sn6; square-lattice Hubbard model (cuprates); Fe-based layers.

A metal at weak to intermediate coupling does not know which order it wants until the susceptibilities tell it. The random-phase approximation is the simplest theory that answers the question quantitatively. It is mean-field theory in disguise, so its critical temperatures and couplings are too high and it misses the feedback between channels (Chapter [18](ch18-functional-rg.md) fixes that). Even so, it is the indispensable first calculation for any new material. It tells you which wave vectors, orbitals and bonds are involved, and it gives the leading eigenvector that later, more sophisticated methods must reproduce. This chapter develops RPA carefully enough that you can write a production multi-orbital code for kagome metals.

Conventions: $\hbar = k_B = 1$. The scslib kagome lattice has lattice constant 1, nearest-neighbour distance 1/2 and $H = -t\sum_{\langle ij\rangle\sigma}c^\dagger_{i\sigma}c_{j\sigma}$ with $t>0$. Its bands are a flat band at $+2t$, Dirac points at $K$ at $-t$, and van Hove points at $M$ at $E=0$ (filling $n = 5/12$ per site and spin) and at $E=-2t$ ($n = 3/12$). Susceptibilities are per spin and per unit cell unless stated otherwise.

## 17.1 Instabilities as divergent susceptibilities

Add a weak static field $h_l(\mathbf q)$ that couples to a one-body operator $O_l(\mathbf q)$:

$$
H' = -\frac{1}{N}\sum_l\Big[h_l(\mathbf q)O_l^\dagger(\mathbf q) + {\rm h.c.}\Big].
$$

Linear response (Chapter [4](ch04-linear-response.md)) gives $\langle O_l(\mathbf q)\rangle/N = \sum_{l'}\chi_{ll'}(\mathbf q)h_{l'}(\mathbf q)$ with the static susceptibility

$$
\chi_{ll'}(\mathbf q) = \frac1N\int_0^\beta d\tau\,\big\langle T_\tau O_l(\mathbf q,\tau)\,O_{l'}^\dagger(\mathbf q,0)\big\rangle_{\rm c}.
\tag{17.1}
$$

A second-order phase transition to a state with $\langle O\rangle\ne0$ shows up as a divergence of $\chi$ at the ordering wave vector: an infinitesimal field produces a finite response. In a matrix-valued $\chi$, the divergence occurs in one eigen-direction, and the eigenvector $c_l$ is the *order parameter's internal structure* — which orbitals, sublattices or bonds carry it, and with which relative signs.

The program of this chapter is therefore:

1. compute the non-interacting $\chi_0(\mathbf q)$ for a well-chosen set of operators;
2. dress it with the interaction in a self-consistent (RPA) way;
3. find the $\mathbf q$, channel and eigenvector for which $\chi$ diverges first as the interaction or temperature is varied.

## 17.2 The multi-orbital bare susceptibility

### 17.2.1 Bloch states and operators

Let $a, b, \dots$ label orbitals or sublattices in the unit cell. The Bloch Hamiltonian $H_{ab}(\mathbf k)$ (atomic gauge, Chapter [2](ch02-lattices-test-beds.md)) has eigenvectors $u^n_a(\mathbf k)$ and eigenvalues $\varepsilon_n(\mathbf k)$, so that $c_{\mathbf ka} = \sum_n u^n_a(\mathbf k)\gamma_{\mathbf kn}$. In the atomic gauge, $u_a(\mathbf k+\mathbf G) = e^{-i\mathbf G\cdot\mathbf r_a}u_a(\mathbf k)$. This phase matters when you shift $\mathbf k-\mathbf q$ back into the first Brillouin zone on a grid, and forgetting it is a classic bug. The lab's `GridBubble` class includes it and checks it against direct diagonalisation.

The most general particle–hole operator with momentum transfer $\mathbf q$ is

$$
O_l(\mathbf q) = \sum_{\mathbf k}\sum_{ab}c^\dagger_{\mathbf k-\mathbf q,a}\,F^l_{ab}(\mathbf k,\mathbf q)\,c_{\mathbf k b},
\tag{17.2}
$$

with a *form factor* $F^l$. Examples:

* **site (orbital) density** of sublattice $a$: $F_{bc} = \delta_{ab}\delta_{ac}$;
* **real bond operator** on a bond $\boldsymbol\delta$ from sublattice $a$ to sublattice $b$: $F_{ab} = e^{i(\mathbf k-\mathbf q/2)\cdot\boldsymbol\delta}$, $F_{ba} = F_{ab}^*$. This is the Fourier transform of $\sum_i(c^\dagger_ic_j + c^\dagger_jc_i)$ with the phase convention of the lab;
* **bond current**: $F_{ab} = i\,e^{i(\mathbf k-\mathbf q/2)\cdot\boldsymbol\delta}$, $F_{ba} = F_{ab}^*$, the Fourier transform of $-i\sum(c^\dagger_ic_j - c^\dagger_jc_i)$, up to an overall sign.

### 17.2.2 Evaluating the bubble

Transform Eq. (17.2) to band operators:

$$
O_l(\mathbf q) = \sum_{\mathbf k}\sum_{mn}A^l_{mn}(\mathbf k,\mathbf q)\,\gamma^\dagger_{\mathbf k-\mathbf q,m}\gamma_{\mathbf kn},\qquad
A^l_{mn} = \sum_{ab}u^{m*}_a(\mathbf k-\mathbf q)F^l_{ab}(\mathbf k,\mathbf q)u^n_b(\mathbf k).
\tag{17.3}
$$

For free fermions only the contraction that pairs $\gamma^\dagger_{\mathbf k-\mathbf q,m}\gamma_{\mathbf kn}$ in $O_l$ with $\gamma^\dagger_{\mathbf kn}\gamma_{\mathbf k-\mathbf q,m}$ in $O_{l'}^\dagger$ survives. For a single pair of states with energies $\varepsilon_m$, $\varepsilon_n$:

$$
\int_0^\beta d\tau\,\big\langle T_\tau\,\gamma_m^\dagger(\tau)\gamma_n(\tau)\,\gamma_n^\dagger\gamma_m\big\rangle
= \int_0^\beta d\tau\,e^{(\varepsilon_m-\varepsilon_n)\tau}f_m(1-f_n)
= \frac{f_m - f_n}{\varepsilon_n - \varepsilon_m},
$$

where the last step uses $f_m(1-f_n)(e^{\beta(\varepsilon_m-\varepsilon_n)} - 1) = f_n(1-f_m) - f_m(1-f_n) = f_n - f_m$. Hence

$$
\chi^0_{ll'}(\mathbf q) = \frac1N\sum_{\mathbf k}\sum_{mn}A^l_{mn}(\mathbf k,\mathbf q)\,A^{l'*}_{mn}(\mathbf k,\mathbf q)\,
\frac{f(\varepsilon_m(\mathbf k-\mathbf q)) - f(\varepsilon_n(\mathbf k))}{\varepsilon_n(\mathbf k) - \varepsilon_m(\mathbf k-\mathbf q)}.
\tag{17.4}
$$

The weight $w_{mn} = (f_m - f_n)/(\varepsilon_n - \varepsilon_m)$ is non-negative, and it tends to $\beta f(1-f)$ when the energies coincide. So $\chi^0$ is a Hermitian, positive semi-definite matrix. The lab checks both properties.

**Four-index form.** Writing out $A^l$ in Eq. (17.3) gives

$$
\chi^0_{ll'} = \sum_{abcd}F^l_{ab}F^{l'*}_{cd}\,\chi^0_{ab,cd},\qquad
\chi^0_{ab,cd}(\mathbf q) = \frac1N\sum_{\mathbf k,mn}u^{m*}_a(\mathbf k-\mathbf q)u^m_c(\mathbf k-\mathbf q)\,u^n_b(\mathbf k)u^{n*}_d(\mathbf k)\,w_{mn}.
\tag{17.5}
$$

This four-index object is the "orbital susceptibility" used in multi-orbital RPA codes (e.g. Graser et al., 2009, for the iron pnictides, with a different but equivalent index ordering — always check index conventions when you compare codes). The site-density bubble of the lab is $\chi^0_{ab} \equiv \chi^0_{aa,bb}$.

**Compressibility sum rule.** At $\mathbf q = 0$ the total density commutes with $H$, so only intraband terms survive and

$$
\sum_{ab}\chi^0_{aa,bb}(\mathbf 0) = \frac1N\sum_{\mathbf kn}\beta f(1-f) = \int d\varepsilon\,\rho(\varepsilon)\Big(-\frac{\partial f}{\partial\varepsilon}\Big),
\tag{17.6}
$$

the thermally broadened density of states per spin and unit cell. At $T = 0.05t$ the lab finds $0.68491$ for both kagome van Hove fillings, equal to the thermal DOS to all printed digits. That the two fillings give the same value is not an accident: the two van Hove points have the same logarithmic DOS.

## 17.3 RPA from time-dependent Hartree–Fock

### 17.3.1 One band

Consider the Hubbard model $H_U = U\sum_in_{i\uparrow}n_{i\downarrow}$ and a static external potential $\phi_\sigma(\mathbf q)$ coupling to $n_\sigma(\mathbf q)$. With the sign convention $\delta n_\sigma = -\chi_0\,\phi^{\rm eff}_\sigma$ ($\chi_0>0$), the Hartree potential seen by spin $\sigma$ is

$$
\phi^{\rm eff}_\sigma = \phi_\sigma + U\,\delta n_{-\sigma}.
$$

*Spin channel.* Put $\phi_\sigma = -\sigma h$ and look for $\delta n_\sigma = \sigma x$:
$\sigma x = -\chi_0(-\sigma h + U(-\sigma x))$, so $x = \chi_0 h + U\chi_0x$, and

$$
\chi_s(\mathbf q) = \frac{x}{h} = \frac{\chi_0(\mathbf q)}{1 - U\chi_0(\mathbf q)}.
\tag{17.7}
$$

*Charge channel.* Put $\phi_\sigma = \phi$ and $\delta n_\sigma = y$:
$y = -\chi_0(\phi + Uy)$, so

$$
\chi_c(\mathbf q) = \frac{-y}{\phi} = \frac{\chi_0(\mathbf q)}{1 + U\chi_0(\mathbf q)}.
\tag{17.8}
$$

The spin susceptibility diverges at $U\chi_0(\mathbf q) = 1$, which is the Stoner criterion (at $\mathbf q = 0$, $U\rho(E_F) = 1$ at $T = 0$). The charge susceptibility is suppressed by a repulsive $U$. Diagrammatically, Eqs. (17.7) and (17.8) sum the bubble chains (charge) and ladders (spin) of Chapter [4](ch04-linear-response.md). Time-dependent Hartree–Fock and these diagram sums are the same approximation.

### 17.3.2 Adding a nearest-neighbour interaction: Hartree and Fock channels

Add $H_V = V\sum_{\langle ij\rangle}n_in_j$ ($n_i = \sum_\sigma n_{i\sigma}$). Its mean-field decoupling has two parts.

**Hartree part.** $V n_in_j \to V(\langle n_i\rangle n_j + n_i\langle n_j\rangle)$. Every spin sees the *total* density change, so $\phi^{\rm eff}_{a\sigma}(\mathbf q) = \phi_{a} + U\delta n_{a,-\sigma} + \sum_bV_{ab}(\mathbf q)\sum_{\sigma'}\delta n_{b\sigma'}$, with

$$
V_{ab}(\mathbf q) = V\sum_{\boldsymbol\delta:a\to b}e^{-i\mathbf q\cdot\boldsymbol\delta}.
\tag{17.9}
$$

Repeating the charge calculation with sublattice matrices gives the site-charge instability condition

$$
\det\big[1 + (U + 2V(\mathbf q))\,\chi^0(\mathbf q)\big] = 0,
\tag{17.10}
$$

where the factor 2 is the spin sum in the Hartree term and $\chi^0$ is the sublattice-density bubble. A charge density wave requires an *attractive* eigenvalue of $U + 2V(\mathbf q)$, which a repulsive $V$ provides at wave vectors where $V(\mathbf q)$ has negative eigenvalues.

**Fock part.** $Vn_in_j \supset V\sum_\sigma c^\dagger_{i\sigma}c_{i\sigma}c^\dagger_{j\sigma}c_{j\sigma} \to -V\sum_\sigma\big[\chi_{ij}c^\dagger_{j\sigma}c_{i\sigma} + \chi^*_{ij}c^\dagger_{i\sigma}c_{j\sigma}\big] + {\rm const}$, with $\chi_{ij} = \langle c^\dagger_{i\sigma}c_{j\sigma}\rangle$. Write $\chi_{ij} = (B + iJ)/2$. Then, per spin,

$$
\chi_{ij}c^\dagger_jc_i + \chi_{ij}^*c^\dagger_ic_j = \frac B2\underbrace{(c^\dagger_ic_j + c^\dagger_jc_i)}_{b_{ij}} + \frac J2\underbrace{i(c^\dagger_jc_i - c^\dagger_ic_j)}_{j_{ij}},
$$

and $\langle b_{ij}\rangle = B$, $\langle j_{ij}\rangle = J$. The Fock field is $-\tfrac V2(B\,b_{ij} + J\,j_{ij})$ per spin. A small $\delta B$ induces $\delta B = \tfrac V2\chi_B\,\delta B$, where $\chi_B$ is the per-spin bubble of the real bond operators. The Fock channel does not involve a spin sum. The instability conditions are therefore

$$
\frac V2\,\lambda_{\max}\big[\chi_B(\mathbf q)\big] = 1\quad\text{(bond order)},\qquad
\frac V2\,\lambda_{\max}\big[\chi_J(\mathbf q)\big] = 1\quad\text{(loop currents)}.
\tag{17.11}
$$

The on-site $U$ does not enter the bond channels at this level: $U$ has no Fock contribution between different sites. In the lab, Eq. (17.10) and Eq. (17.11) are compared directly.

### 17.3.3 Multi-orbital Kanamori interaction

For several orbitals on one site with the Kanamori interaction (intra-orbital $U$, inter-orbital $U'$, Hund's $J$, pair hopping $J'$), write the RPA as

$$
\chi^s = \big[1 - \chi^0U^s\big]^{-1}\chi^0,\qquad
\chi^c = \big[1 + \chi^0U^c\big]^{-1}\chi^0,
\tag{17.12}
$$

where all objects are matrices in the composite index $(ab)$ of Eq. (17.5). The non-zero entries of the vertices are

$$
\begin{aligned}
U^s_{aa,aa} &= U, & U^s_{aa,bb} &= J, & U^s_{ab,ab} &= U', & U^s_{ab,ba} &= J',\\
U^c_{aa,aa} &= U, & U^c_{aa,bb} &= 2U' - J, & U^c_{ab,ab} &= -U' + 2J, & U^c_{ab,ba} &= J',
\end{aligned}
\tag{17.13}
$$

for $a\ne b$, with the index ordering of Eq. (17.5).

*Derivation of the density sector* ($aa,bb$ entries). Use the Ising part of the Kanamori interaction: $U$ between opposite spins in the same orbital, $U'$ between opposite spins in different orbitals and $U' - J$ between equal spins in different orbitals. The Hartree potential on $(a,\sigma)$ is

$$
\phi^{\rm eff}_{a\sigma} = U\delta n_{a,-\sigma} + U'\delta n_{b,-\sigma} + (U'-J)\delta n_{b\sigma}.
$$

* *Spin:* put $\delta n_{c\sigma} = \sigma x_c$. The potential becomes $-\sigma(Ux_a + Jx_b)$, so the spin vertex in the $(aa),(bb)$ block is $\begin{pmatrix}U&J\\J&U\end{pmatrix}$.
* *Charge:* put $\delta n_{c\sigma} = y_c$. The potential becomes $Uy_a + (2U' - J)y_b$.

The $(ab,ab)$ and $(ab,ba)$ entries come in the same way from the Fock (exchange) decoupling and the spin-flip and pair-hopping terms. They matter whenever $\chi^0_{ab,ab}$ (inter-orbital particle–hole pairs) is sizeable.

For the kagome lattice with one orbital per site, the sublattice index plays the role of the orbital index. The interaction is then purely $U$ on site, plus $V$ between sites, which enters through Eqs. (17.10) and (17.11).

## 17.4 The generalised Stoner criterion and the leading eigenvector

### 17.4.1 Statement

For a channel with vertex $\Gamma$ (for example $U^s$), the RPA susceptibility $[1 - \chi^0\Gamma]^{-1}\chi^0$ first diverges when

$$
\lambda_{\max}\big[\Gamma\chi^0(\mathbf q)\big] = 1.
\tag{17.14}
$$

Because $\chi^0$ is positive semi-definite, the eigenvalues of $\Gamma\chi^0$ are those of the Hermitian matrix $(\chi^0)^{1/2}\Gamma(\chi^0)^{1/2}$. They are real, so the criterion makes sense.

*Proof.* $\det[1 - \chi^0\Gamma] = 0$ if and only if $\chi^0\Gamma$ has eigenvalue 1. The matrices $\chi^0\Gamma$, $\Gamma\chi^0$ and $(\chi^0)^{1/2}\Gamma(\chi^0)^{1/2}$ have the same non-zero eigenvalues ($AB$ and $BA$ share them).

As the coupling grows from zero, the first eigenvalue to reach 1 decides the instability. Three outputs come with it:

* the ordering wave vector $\mathbf q^*$ (where $\lambda_{\max}$ is largest);
* the channel (spin, charge, bond, current, pairing);
* the eigenvector $c_l$, which is the order-parameter structure in orbital, sublattice or bond space.

For the on-site Hubbard interaction alone, $\Gamma = U\,\mathbb 1$ in the sublattice-density basis. Then $U_c = 1/\lambda_{\max}[\chi^0(\mathbf q^*)]$.

!!! tip "Practical rule"
    Always print the eigenvector, not just the eigenvalue. Two calculations can give the same $U_c$ and completely different orders. In the lab, the site-CDW eigenvector at $M$ has weights $(0, 0.5, 0.5)$ on sublattices A, B, C. The bond-order eigenvector at the p-type van Hove filling has 99.96% of its weight on the two B–C bonds. Those numbers *are* the physics.

### 17.4.2 Ordering at finite $\mathbf q$ in two dimensions

A divergence of $\chi^{\rm RPA}$ at finite $T$ in two dimensions contradicts the Mermin–Wagner theorem for continuous symmetries such as spin SU(2). RPA is a mean-field theory, so its "$T_c$" is a crossover scale below which fluctuations are strong. Section 17.9 discusses what to do about this.

## 17.5 Nesting and van Hove singularities

Two features of the band structure enhance $\chi^0(\mathbf q)$:

* **Nesting:** a vector $\mathbf Q$ maps large parts of the Fermi surface onto each other, with $\varepsilon(\mathbf k + \mathbf Q) = -\varepsilon(\mathbf k)$ near $E_F$.
* **Van Hove singularities (vHs):** saddle points of the dispersion, where $\rho(\varepsilon)$ diverges logarithmically in two dimensions.

### 17.5.1 The square lattice: $\ln^2$

Take $\varepsilon_{\mathbf k} = -2t(\cos k_x + \cos k_y)$ at half filling ($\mu = 0$). Then $\mathbf Q = (\pi,\pi)$ gives $\varepsilon_{\mathbf k+\mathbf Q} = -\varepsilon_{\mathbf k}$ for every $\mathbf k$ (perfect nesting), and the saddle points $(\pi,0)$, $(0,\pi)$ lie exactly at $E_F$. From Eq. (17.4) with one band:

$$
\chi^0(\mathbf Q) = \frac1N\sum_{\mathbf k}\frac{f(-\varepsilon_{\mathbf k}) - f(\varepsilon_{\mathbf k})}{2\varepsilon_{\mathbf k}} = \frac1N\sum_{\mathbf k}\frac{\tanh(\varepsilon_{\mathbf k}/2T)}{2\varepsilon_{\mathbf k}}
= \int d\varepsilon\,\rho(\varepsilon)\frac{\tanh(\varepsilon/2T)}{2\varepsilon}.
$$

Near the band centre the density of states per spin is $\rho(\varepsilon) = \frac{1}{2\pi^2t}K\big(\sqrt{1 - \varepsilon^2/16t^2}\big)\approx\frac{1}{2\pi^2t}\ln\frac{16t}{|\varepsilon|}$. Here we used $K(k)\approx\ln(4/k')$ for $k' = \sqrt{1-k^2}\to0$ and $k' = |\varepsilon|/4t$. Replace $\tanh(\varepsilon/2T)/(2\varepsilon)$ by $1/(2|\varepsilon|)$ for $|\varepsilon| > T$ and by a constant for $|\varepsilon| < T$ (leading-log accuracy). Then

$$
\chi^0(\mathbf Q)\simeq 2\int_T^{8t}\frac{d\varepsilon}{2\varepsilon}\,\frac{1}{2\pi^2t}\ln\frac{16t}{\varepsilon}
= \frac{1}{2\pi^2t}\Big[-\tfrac12\ln^2\frac{16t}{\varepsilon}\Big]_T^{8t}
\approx\frac{1}{4\pi^2t}\ln^2\frac{16t}{T}.
\tag{17.15}
$$

The *double* logarithm has two sources. One logarithm comes from nesting (the energy denominator $1/\varepsilon$), and the other from the vHs (the DOS). With nesting alone you get a single log, $\chi^0\sim\rho(E_F)\ln(W/T)$. With a vHs alone, at $\mathbf q = 0$, you also get a single log, $\chi^0(\mathbf 0)\sim\rho(\varepsilon\sim T)$.

Equation (17.15) gives $0.486$, $0.843$ and $1.058$ (in units of $1/t$) at $T = 0.2$, $0.05$ and $0.025t$. The lab's numerical values are $0.5063$, $0.8717$ and $1.0908$, within 4%. So the leading-log formula captures both the magnitude and the growth. As a result the square-lattice Hubbard model at half filling is antiferromagnetic in RPA for any $U$ as $T\to0$. At $T = 0.05t$ the lab finds $U_c = 1/0.8717 = 1.147t$, an eighth of the bandwidth.

### 17.5.2 The kagome lattice: three saddle points, two kinds

The kagome lattice has three inequivalent $M$ points, $M_1, M_2, M_3$. Any two of them differ by the third (modulo a reciprocal-lattice vector). So $\mathbf q = M_k$ connects the van Hove patches at $M_i$ and $M_j$. At first sight this looks like the square-lattice situation. Nesting is imperfect, but connecting saddle points should still give a strong enhancement. The sublattice structure of the states changes this.

At $M_1 = (\pi, \pi/\sqrt3)$, with $\boldsymbol\delta_{AB} = \mathbf a_1/2$, $\boldsymbol\delta_{AC} = \mathbf a_2/2$, $\boldsymbol\delta_{BC} = (\mathbf a_2 - \mathbf a_1)/2$ and $H_{ab}(\mathbf k) = -2t\cos(\mathbf k\cdot\boldsymbol\delta_{ab})$:

* $\mathbf k\cdot\boldsymbol\delta_{AB} = \pi/2$, so $H_{AB} = 0$;
* $\mathbf k\cdot\boldsymbol\delta_{AC} = \pi/2$, so $H_{AC} = 0$;
* $\mathbf k\cdot\boldsymbol\delta_{BC} = 0$, so $H_{BC} = -2t$.

Hence

$$
H(M_1) = \begin{pmatrix}0&0&0\\0&0&-2t\\0&-2t&0\end{pmatrix},\qquad
\begin{aligned}
E = 0:&\quad u = (1, 0, 0),\\
E = -2t:&\quad u = (0, 1, 1)/\sqrt2,\\
E = +2t:&\quad u = (0, 1, -1)/\sqrt2.
\end{aligned}
\tag{17.16}
$$

The lab prints exactly these sublattice weights. The van Hove state at $E = 0$ lives on *one* sublattice: it is the **p-type** ("pure") vHs at $n = 5/12$. The van Hove state at $E = -2t$ is shared between *two* sublattices: it is the **m-type** ("mixed") vHs at $n = 3/12$. By the $C_3$ symmetry, the pure states at $M_1$, $M_2$, $M_3$ live on three *different* sublattices.

![Kagome Fermi surfaces at the two van Hove fillings, coloured by sublattice character](../figures/ch17/kagome_fs_sublattice.png)

## 17.6 Sublattice interference

### 17.6.1 The on-site channel

The dominant contribution to the on-site bubble $\chi^0_{aa,bb}(\mathbf q = M_k)$ comes from $\mathbf k - \mathbf q$ near $M_i$ and $\mathbf k$ near $M_j$. By Eq. (17.5) it carries the factor

$$
u^{m*}_a(M_i)u^m_b(M_i)\;u^n_a(M_j)u^{n*}_b(M_j).
$$

* **p-type:** $u(M_i)$ is non-zero only on sublattice $s_i$, and $u(M_j)$ only on $s_j\ne s_i$. The factor needs $a = b = s_i$ *and* $a = b = s_j$, which is impossible, so it vanishes. The singular inter-patch contribution drops out of every on-site channel (spin or charge). What remains is the less singular intra-patch part and contributions from away from the patches.
* **m-type:** $u(M_i)$ lives on the two sublattices other than $s_i$, and $u(M_j)$ on the two other than $s_j$. They share exactly one sublattice, with weight $\tfrac12\cdot\tfrac12 = \tfrac14$. The inter-patch nesting is therefore partially effective.

This is the *sublattice interference* mechanism of Kiesel and Thomale (2012). The lab quantifies it with the "nesting enhancement" $\lambda_{\max}[\chi^0(M\ \text{or}\ \mathbf Q)]/\lambda_{\max}[\chi^0(\Gamma)]$:

| Model | $\lambda_{\max}\chi^0(\Gamma)$ | $\lambda_{\max}\chi^0(M\text{ or }\mathbf Q)$ | Enhancement | $U_c$ (spin) |
|---|---|---|---|---|
| kagome, p-type ($n = 5/12$) | 0.3144 | 0.3144 | 0.9999 | $3.180t$ |
| kagome, m-type ($n = 3/12$) | 0.2283 | 0.2484 | 1.0879 | $4.026t$ |
| square, $\mu = 0$ | — | 0.8717 | 2.9178 | $1.147t$ |

At the p-type filling, $\lambda_{\max}[\chi^0(\mathbf q)]$ is flat along $\Gamma$–$M$ and has its maximum at $\mathbf q = 0$. The leading spin instability in RPA is then *ferromagnetic-like* (or, more precisely, nearly degenerate along lines), not the $M$-point order that nesting would suggest. At the m-type filling the maximum sits near $M$ but is enhanced by only 9%. On the square lattice the enhancement is a factor of three.

!!! note "Do not over-read absolute values"
    $\lambda_{\max}\chi^0(M)$ is actually *larger* at the p-type filling ($0.3144$) than at the m-type filling ($0.2484$). What sublattice interference removes is the *nesting* enhancement, not the overall magnitude, which is set by the local DOS. The diagnostic is the $\mathbf q$-structure: $\lambda(M)/\lambda(\Gamma)$ and how $\lambda(M)$ grows on cooling.

![lambda_max of the on-site bubble over the Brillouin zone for p-type and m-type kagome and the square lattice](../figures/ch17/chi0_maps.png)

### 17.6.2 The bond channel

Now take a bond operator with form factor on the bond B–C. Its inter-patch matrix element between $M_i$ (on sublattice B) and $M_j$ (on sublattice C) is $u^*_B(M_i)F_{BC}u_C(M_j)\ne0$. Bond operators *connect* sublattices, so they collect exactly the inter-patch weight that on-site operators lose.

Take $\mathbf q = M_1$, whose own patch state lives on sublattice A. It connects the patches at $M_2$ and $M_3$, which live on B and C. So the leading bond-order eigenvector at $\mathbf q = M_1$ should live on the B–C bonds. The lab finds weights $0.49979$ on each of the two B–C bonds of the unit cell and about $10^{-4}$ on the four A–B and A–C bonds. At the m-type filling the bond eigenvector is spread over all bonds ($0.173$ on the four AB/AC bonds, $0.155$ on the two BC bonds).

## 17.7 Charge orders with nearest-neighbour $V$

### 17.7.1 Site CDW: the eigenvalue $-2V$ of $V(M)$

From Eq. (17.9) at $\mathbf q = M_1$, each sublattice pair is connected by two bonds $\pm\boldsymbol\delta_{ab}$, so $V_{ab}(M_1) = 2V\cos(M_1\cdot\boldsymbol\delta_{ab})$. Using the products computed above Eq. (17.16):

$$
V(M_1) = \begin{pmatrix}0&0&0\\0&0&2V\\0&2V&0\end{pmatrix},
$$

with eigenvalues $0$ (twice) and $\pm2V$. The attractive eigenvector, with eigenvalue $-2V$, is $(0, 1, -1)/\sqrt2$. It is a charge modulation on sublattices B and C with opposite signs, consistent with the printed site-CDW sublattice weights $(0, 0.5, 0.5)$.

Projected on this eigenvector, Eq. (17.10) becomes $1 + (U - 4V)\chi = 0$, where $\chi$ is the bubble in that direction. Therefore

$$
V_c^{\rm site}(U) = \frac{1/\chi + U}{4} = V_c^{\rm site}(0) + \frac U4.
\tag{17.17}
$$

The on-site repulsion *raises* the threshold for site charge order. The lab confirms Eq. (17.17) numerically:

* p-type: $V_c^{\rm site} = 0.795t$, $1.295t$ and $1.795t$ at $U = 0$, $2t$ and $4t$;
* m-type: $V_c^{\rm site} = 1.658t$, $2.158t$ and $2.658t$.

### 17.7.2 Bond order and loop currents

From Eq. (17.11) at $\mathbf q = M$:

| Filling | $\lambda_{\max}\chi_B(M)$ | $V_c^{\rm bond}$ | $\lambda_{\max}\chi_J(M)$ | $V_c^{\rm current}$ | $U^*$ |
|---|---|---|---|---|---|
| p-type | 1.4563 | $1.373t$ | 0.9200 | $2.174t$ | $2.313t$ |
| m-type | 1.1326 | $1.766t$ | 0.7354 | $2.720t$ | $0.433t$ |

Here $U^*$ is the on-site $U$ above which bond order needs a smaller $V$ than site order, from $V_c^{\rm bond} = V_c^{\rm site}(U^*)$. For the p-type filling, $1.373 = 0.795 + U^*/4$ gives $U^* = 2.31t$.

Three conclusions follow, all at $T = 0.05t$ and at the RPA level:

1. At the p-type van Hove filling the bond channel is much stronger than the on-site channel ($1.4563$ versus $0.3144$). For any realistic $U\gtrsim2.3t$, a repulsive $V$ drives *real bond order* at $M$ before it drives site charge order.
2. The bond channel is stronger at the p-type than at the m-type filling. The same sublattice purity that kills on-site nesting makes inter-sublattice bonds the natural carriers.
3. Loop currents (imaginary bond order) need a larger $V$ than real bond order in this nearest-neighbour model. Whether they can win in real materials depends on further-neighbour interactions, orbital structure and effects beyond RPA. This is an open, actively debated question (Chapters [19](ch19-density-waves.md) and [29](ch29-kagome-metals.md)).

![Leading bond-order pattern at M for the p-type filling, and critical V of site, bond and current channels](../figures/ch17/kagome_bond_order.png)

![Leading eigenvalues along the high-symmetry path in the site and bond channels](../figures/ch17/chi_paths.png)

!!! example "Kagome check"
    In AV3Sb5 the van Hove points near $E_F$ have, according to DFT, both p-type and m-type character on different V $d$ orbitals. Which one dominates the low-energy physics is material dependent, which is one reason why the charge order in these compounds remains debated. The minimal-model lesson is robust: p-type character plus a sizeable $V/U$ favours bond order at $M$. Do not, however, take the critical values above as material predictions. They belong to a one-orbital model at a fixed temperature.

### 17.7.3 Temperature dependence

Cooling enhances the channels at different rates (lab, section 5):

| $T/t$ | square $\chi^0(\mathbf Q)$ | kagome-p $\chi^0(M)$ | kagome-m $\chi^0(M)$ | kagome-p $\chi_B(M)$ | $U^*/t$ |
|---|---|---|---|---|---|
| 0.2 | 0.5063 | 0.2494 | 0.1694 | 0.8269 | 5.665 |
| 0.1 | 0.6768 | 0.2806 | 0.2058 | 1.1163 | 3.603 |
| 0.05 | 0.8717 | 0.3144 | 0.2484 | 1.4563 | 2.313 |
| 0.025 | 1.0908 | 0.3491 | 0.2971 | 1.8457 | 1.470 |

From $T = 0.2t$ to $0.025t$ the growth factors are:

* square lattice: 2.15 ($\ln^2$);
* kagome-p on-site: 1.40;
* kagome-m on-site: 1.75;
* kagome-p bond: 2.23.

The p-type bond channel grows as fast as the perfectly nested square lattice, because it recovers the inter-patch singularity. The p-type on-site channel grows only like a single log. As a consequence $U^*$ falls on cooling, so the region where bond order wins grows at low $T$.

![Growth of the leading bubbles on cooling](../figures/ch17/chi_vs_T.png)

## 17.8 Leading eigenvectors, 1Q versus 3Q, and the pairing vertex

### 17.8.1 One wave vector or three?

RPA treats each $\mathbf q$ separately. At the kagome vHs the three vectors $M_1$, $M_2$, $M_3$ are degenerate by symmetry, so RPA cannot tell a single-$\mathbf Q$ (stripe-like) bond order from the triple-$\mathbf Q$ "star of David" or "tri-hexagonal" patterns. That decision requires the Landau free energy to third and fourth order in the order parameters. In particular, a cubic term $\phi_1\phi_2\phi_3$ is allowed because $M_1 + M_2 + M_3 = 0$ modulo a reciprocal-lattice vector. Chapter [19](ch19-density-waves.md) derives these terms. RPA supplies the quadratic coefficient and the internal structure of each $\phi_i$.

### 17.8.2 Spin-fluctuation pairing vertex

Near a magnetic instability, the exchange of spin and charge fluctuations produces an effective pairing interaction. In the one-band Hubbard model, summing bubble and ladder diagrams in RPA gives the singlet and triplet vertices (Scalapino, Loh and Hirsch, 1986; Berk and Schrieffer, 1966 for the ferromagnetic case):

$$
\begin{aligned}
\Gamma_{\rm s}(\mathbf k,\mathbf k') &= U + \frac32U^2\chi_s(\mathbf k-\mathbf k') - \frac12U^2\chi_c(\mathbf k-\mathbf k'),\\
\Gamma_{\rm t}(\mathbf k,\mathbf k') &= -\frac12U^2\chi_s(\mathbf k-\mathbf k') - \frac12U^2\chi_c(\mathbf k-\mathbf k').
\end{aligned}
\tag{17.18}
$$

To second order in $U$, $\chi_s\approx\chi_c\approx\chi_0$ and $\Gamma_{\rm s}\approx U + U^2\chi_0(\mathbf k - \mathbf k')$. This is the Kohn–Luttinger result. In Chapter [18](ch18-functional-rg.md) the one-loop fRG reproduces it as a check.

Pairing follows from the linearised gap equation on the Fermi surface,

$$
\lambda\,g(\mathbf k) = -\oint_{\rm FS}\frac{dk'_\parallel}{(2\pi)^2|\mathbf v_{\mathbf k'}|}\,\Gamma(\mathbf k,\mathbf k')\,g(\mathbf k').
\tag{17.19}
$$

The largest positive $\lambda$ gives the leading pairing symmetry. A repulsive $\Gamma$ peaked at $\mathbf Q$ favours a gap that changes sign between $\mathbf k$ and $\mathbf k+\mathbf Q$. On the square lattice with $\mathbf Q = (\pi,\pi)$ this is $d_{x^2-y^2}$. The multi-orbital generalisation (Graser et al., 2009) is

$$
\Gamma_{ab,cd} = \Big[\tfrac32U^s\chi^sU^s + \tfrac12U^s - \tfrac12U^c\chi^cU^c + \tfrac12U^c\Big]_{ab,cd},
$$

projected onto the band at the Fermi surface. Chapter [20](ch20-unconventional-sc.md) solves Eq. (17.19) in detail.

Sublattice interference also shapes the pairing. With p-type patches, on-site spin fluctuations at $M$ are weak, and longer-range interactions (including $V$) become important. RPA- and fRG-type studies of the kagome Hubbard model at van Hove filling (Kiesel, Platt and Thomale, 2013; Wang et al., 2013; Wu et al., 2021) report unconventional pairing in parts of the phase diagram, competing with density waves. See Chapter [18](ch18-functional-rg.md) for the fRG picture.

## 17.9 Limitations of RPA

1. **No feedback between channels.** RPA sums one channel at a time. The particle–particle and the various particle–hole channels do not renormalise each other. Near a vHs, where all channels are logarithmically enhanced, this feedback decides the outcome: for example, pairing generated by spin fluctuations is *not* captured by a single RPA channel. The parquet and fRG approaches of Chapter [18](ch18-functional-rg.md) include it.
2. **Mean-field critical points.** RPA $T_c$ and $U_c$ are too high and too low, respectively. In two dimensions a continuous symmetry cannot break at $T > 0$ (Mermin and Wagner), but RPA predicts a finite $T_c$.
3. **No self-energy.** The bubble uses bare Green's functions. Self-consistent schemes (FLEX; Bickers, Scalapino and White, 1989) include a self-energy, but they are not conserving and crossing-symmetric at the same time. The two-particle self-consistent approach (TPSC; Vilk and Tremblay, 1997) enforces sum rules and the Pauli principle and respects Mermin–Wagner.
4. **Bare vs effective interactions.** If $U$, $V$ come from cRPA (Chapter [16](ch16-ab-initio-downfolding.md)), the screening from the model's own bands is supplied by your RPA. Do not use a fully screened $U$ in RPA, or the screening is counted twice.
5. **Strong coupling.** Near a Mott transition, or when $U$ exceeds the bandwidth, RPA is qualitatively wrong (Chapter [25](ch25-mott-physics.md)).
6. **Static interaction, static susceptibility.** The criteria above use $\omega = 0$. Dynamics, such as the retardation of the pairing glue, enter only through $\chi(\mathbf q, i\nu)$ in the gap equation.

Use RPA to find candidate orders and their structure. Use fRG, DMFT-based or numerical methods to decide between candidates that RPA finds to be close.

## 17.10 Worked examples

!!! example "Worked example 1 — Stoner criterion for a single parabolic band"
    In two dimensions with $\varepsilon_{\mathbf k} = k^2/2m$ the DOS per spin per area is $\rho = m/2\pi$, constant. At $T=0$, $\chi_0(\mathbf q\to0) = \rho$.

    *Step 1:* Eq. (17.7) diverges when $U\chi_0 = 1$.

    *Step 2:* for a lattice model with $\rho(E_F)$ per site and spin, the criterion is $U\rho(E_F) = 1$.

    $$
    \boxed{U_c = 1/\rho(E_F)}
    $$

    *Sanity check:* at a vHs $\rho(E_F)\to\infty$ at $T = 0$, so $U_c\to0$. At finite $T$ the thermal DOS is finite. At $T = 0.05t$ the kagome DOS is $0.68491$ per spin per cell, or $0.228$ per site. If all of it could be used coherently on one site, $U_c\approx1/0.228 = 4.4t$. The lab finds $U_c = 3.18t$ at the p-type filling, because the $\mathbf q = 0$ eigenvector is not uniform over the three sublattices.

!!! example "Worked example 2 — Bond versus site order at the p-type filling"
    *Given:* $\lambda_{\max}\chi_B(M) = 1.4563$ and $\chi = 0.3144$ for the site-CDW eigenvector (both from the lab, $T = 0.05t$).

    *Step 1:* from Eq. (17.11), $V_c^{\rm bond} = 2/1.4563 = 1.373t$.

    *Step 2:* from Eq. (17.17), $V_c^{\rm site}(U) = (3.181 + U)/4$.

    *Step 3:* bond order wins when $1.373 < (3.181+U)/4$, i.e. when $U > 4\times1.373 - 3.181 = 2.31t$.

    $$
    \boxed{U^* = 2.31t}
    $$

    *Sanity check:* the lab prints $U^* = 2.313t$. Taking $U = 4t$ and $V = 1.5t$ ($V/U = 0.375$), the bond channel ($V > 1.373t$) is unstable and the site channel ($V < 1.795t$) is not.

## Lab 17 — Multi-orbital RPA on the kagome and square lattices

Run from the repository root:

```bash
python3 code/labs/ch17_rpa_instabilities.py
```

It finishes in about 11 s on an idle laptop core (up to about 60 s on a heavily loaded machine) and checks 20 statements with `assert`. Momentum grids are $60\times60$ for kagome (so that $K$ and $M$ lie on the grid) and $120\times120$ for the square lattice, with denser grids at the lowest temperature. The lab is organised in five sections:

1. **Sublattice character.** Diagonalises $H(M)$ and checks Eq. (17.16). Plots the Fermi surfaces coloured by sublattice.
2. **Bubble machinery.** Implements Eq. (17.4) for arbitrary form factors. Checks the sum rule (Eq. 17.6), Hermiticity, positivity and the gauge phase of the grid shift.
3. **$\lambda_{\max}[\chi^0(\mathbf q)]$ maps** for both fillings and the square lattice. Computes the spin-channel $U_c$ and the nesting enhancements.
4. **Charge channels at $\mathbf q = M$.** Computes site CDW, bond order and loop currents with $V$; the critical values; $U^*$; and the leading eigenvectors.
5. **Temperature scan** from $T = 0.2t$ to $0.025t$.

!!! tip "Try this"
    1. Add a second-neighbour hopping $t'$ to the kagome model. Does the p-type character at $M$ survive? Check the sublattice weights and the nesting enhancement.
    2. Move $\mu$ slightly away from the p-type vHs, e.g. by $\pm0.1t$. How fast do $\lambda_{\max}\chi_B(M)$ and $U^*$ change? This is the sensitivity a real material calculation must report.
    3. Add a next-nearest-neighbour $V_2$ to the Fock channel (new bond operators on second-neighbour bonds). Can loop currents overtake real bond order?
    4. Use the four-index bubble Eq. (17.5) with the Kanamori vertices Eq. (17.13) for a two-orbital square-lattice model, and find how $J$ changes $U_c$ (compare Problem 17.6).

## Quiz

**Q1 (single answer).** In RPA the spin susceptibility of the one-band Hubbard model is $\chi_s = \chi_0/(1 - U\chi_0)$. Which approximation is this equivalent to?

- **A.** second-order perturbation theory
- **B.** linearised time-dependent Hartree–Fock
- **C.** exact diagonalisation of a two-site model
- **D.** dynamical mean-field theory

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The Hartree field $U\delta n_{-\sigma}$ responds self-consistently to the external field.
    2. Solving the linear equation gives the geometric series $\chi_0 + \chi_0U\chi_0 + \dots$, the RPA.
    3. A keeps only one term of the series. C and D are different approximations.

**Q2 (multiple answers).** Which statements about the static bare bubble $\chi^0_{ll'}(\mathbf q)$ of Eq. (17.4) are true?

- **A.** it is Hermitian
- **B.** it is positive semi-definite
- **C.** at $\mathbf q = 0$, summed over all site densities, it gives the thermal DOS
- **D.** it vanishes for interband transitions

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. $\chi^0 = \sum A A^\dagger w$ with $w\ge0$, a sum of positive semi-definite Hermitian matrices, so A and B hold.
    2. C is the compressibility sum rule, Eq. (17.6). The lab gives $0.68491$.
    3. D is false: interband terms contribute at $\mathbf q\ne0$, and for non-density operators also at $\mathbf q = 0$.

**Q3 (single answer).** Why does the square-lattice $\chi^0(\pi,\pi)$ at half filling grow as $\ln^2(t/T)$?

- **A.** because of spin–orbit coupling
- **B.** perfect nesting gives one logarithm and the van Hove singularity at $E_F$ gives a second
- **C.** because the Fermi surface is circular
- **D.** because of the Mermin–Wagner theorem

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\chi^0(\mathbf Q) = \int d\varepsilon\,\rho(\varepsilon)\tanh(\varepsilon/2T)/(2\varepsilon)$.
    2. The $1/\varepsilon$ factor comes from nesting and gives $\ln(t/T)$.
    3. $\rho\propto\ln(16t/|\varepsilon|)$ makes the integrand itself logarithmic, so the result is $\ln^2$ (Eq. 17.15).

**Q4 (single answer).** At the p-type kagome van Hove point, the state at $M_1$ lives on:

- **A.** all three sublattices equally
- **B.** one sublattice
- **C.** two sublattices
- **D.** no sublattice (it is a flat-band state)

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $H(M_1)$ in Eq. (17.16) has the $E = 0$ eigenvector $(1,0,0)$.
    2. The $E = -2t$ (m-type) state is $(0,1,1)/\sqrt2$, on two sublattices.

**Q5 (multiple answers).** Sublattice interference at the p-type filling:

- **A.** removes the inter-patch contribution to on-site susceptibilities at $\mathbf q = M$
- **B.** suppresses the bond-order channel at $M$
- **C.** makes the on-site $\lambda_{\max}\chi^0(\mathbf q)$ nearly constant along $\Gamma$–$M$
- **D.** means $\chi^0(M)$ is smaller at the p-type than at the m-type filling

??? success "Answer and line-by-line reasoning"
    **A and C.**

    1. A: the product of sublattice weights of two p-type patches vanishes.
    2. B is false: bond operators connect sublattices, and the bond channel is the strongest ($1.4563$).
    3. C: the lab's nesting enhancement is $0.9999$.
    4. D is false: $0.3144 > 0.2484$. What is removed is the nesting enhancement, not the magnitude.

**Q6 (single answer).** The condition for a site charge density wave at $\mathbf q = M$ with on-site $U$ and nearest-neighbour $V$ reads $1 + (U - 4V)\chi = 0$. Where does the $-4V$ come from?

- **A.** four nearest neighbours
- **B.** the eigenvalue $-2V$ of $V(M)$ times the spin factor 2 of the Hartree term
- **C.** the Fock term
- **D.** the coordination number of the kagome lattice divided by 3/2

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (17.10) contains $U + 2V(\mathbf q)$, where the 2 is the spin sum.
    2. $V(M_1)$ has eigenvalue $-2V$ on $(0,1,-1)/\sqrt2$, giving $U - 4V$.
    3. Kagome has four nearest neighbours per site, but that is a coincidence here: A has the wrong logic.

**Q7 (single answer).** The Fock decoupling of $Vn_in_j$ gives the bond-order condition $(V/2)\lambda_{\max}\chi_B = 1$. Why is there no factor of 2 for spin?

- **A.** the Fock term only couples equal spins and is diagonal in spin, so each spin species orders separately with the same condition
- **B.** because bond order is a spin singlet
- **C.** because $V$ is screened
- **D.** because $\chi_B$ already contains the spin sum

??? success "Answer and line-by-line reasoning"
    **A.**

    1. Exchange contracts $c^\dagger_{i\sigma}c_{j\sigma}$ with the same $\sigma$.
    2. The self-consistency $\delta B_\sigma = (V/2)\chi_B\delta B_\sigma$ holds for each $\sigma$.
    3. D is false: $\chi_B$ is per spin in our convention.

**Q8 (multiple answers).** At $T = 0.05t$ in the lab's one-orbital kagome model at the p-type filling, which of the following hold?

- **A.** real bond order at $M$ needs $V > 1.373t$
- **B.** loop currents need a smaller $V$ than real bond order
- **C.** at $U = 4t$ bond order preempts site CDW
- **D.** $U$ raises the site-CDW threshold by $U/4$

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: $2/1.4563 = 1.373$.
    2. B is false: $V_c^{\rm current} = 2.174t$.
    3. C: $1.373 < 1.795$.
    4. D is Eq. (17.17).

**Q9 (single answer).** Why can RPA not decide between single-$\mathbf Q$ and triple-$\mathbf Q$ bond order on kagome?

- **A.** because the three $M$ points are not degenerate
- **B.** RPA is quadratic in the order parameter; the choice is made by cubic and quartic Landau terms
- **C.** because RPA has no momentum dependence
- **D.** because bond order is not allowed in RPA

??? success "Answer and line-by-line reasoning"
    **B.**

    1. RPA gives the divergence of the quadratic coefficient, which is the same for all three symmetry-related $M_i$.
    2. The cubic term $\phi_1\phi_2\phi_3$ (allowed because $M_1+M_2+M_3\equiv0$) and the quartic terms select the pattern (Chapter 19).

**Q10 (single answer).** To second order in $U$, the singlet spin-fluctuation vertex of Eq. (17.18) reduces to:

- **A.** $U$
- **B.** $U + U^2\chi_0(\mathbf k - \mathbf k')$
- **C.** $U + \tfrac32U^2\chi_0$
- **D.** $U - U^2\chi_0$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Replace $\chi_s$ and $\chi_c$ by $\chi_0$.
    2. $\tfrac32 - \tfrac12 = 1$, so the vertex is $U + U^2\chi_0(\mathbf k-\mathbf k')$, the Kohn–Luttinger form.

**Q11 (multiple answers).** Which are genuine limitations of RPA?

- **A.** no feedback between particle–hole and particle–particle channels
- **B.** finite $T_c$ for a continuous symmetry in two dimensions
- **C.** it cannot give a momentum-dependent susceptibility
- **D.** using a fully screened $U$ double counts screening

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A and B are intrinsic to the method.
    2. D is a misuse to avoid: use partially screened (cRPA) interactions.
    3. C is false: RPA gives the full $\chi(\mathbf q)$.

## Practice problems

### Problem 17.1 — The kagome Bloch Hamiltonian at $M$  (difficulty: ★☆☆)

With $\mathbf a_1 = (1,0)$, $\mathbf a_2 = (\tfrac12,\tfrac{\sqrt3}2)$ and sublattices A at $0$, B at $\mathbf a_1/2$, C at $\mathbf a_2/2$, show that $H_{ab}(\mathbf k) = -2t\cos(\mathbf k\cdot\boldsymbol\delta_{ab})$ for $a\ne b$. Then derive Eq. (17.16) at $M_1 = (\pi,\pi/\sqrt3)$ and find the filling of the two van Hove points.

??? success "Solution (line by line)"
    **Step 1.** Each A site has B neighbours at $\pm\mathbf a_1/2$. In the atomic gauge, $H_{AB} = -t(e^{i\mathbf k\cdot\mathbf a_1/2} + e^{-i\mathbf k\cdot\mathbf a_1/2}) = -2t\cos(\mathbf k\cdot\mathbf a_1/2)$. The same argument works for AC ($\pm\mathbf a_2/2$) and BC ($\pm(\mathbf a_2 - \mathbf a_1)/2$).

    **Step 2.** At $M_1$: $\mathbf k\cdot\mathbf a_1 = \pi$ and $\mathbf k\cdot\mathbf a_2 = \pi/2 + \pi/2 = \pi$.

    **Step 3.** So $\cos(\pi/2) = 0$ for AB and AC, and $\cos((\pi-\pi)/2) = 1$ for BC. Hence $H_{BC} = -2t$.

    **Step 4.** The eigenvalues of the B–C block $\begin{pmatrix}0&-2t\\-2t&0\end{pmatrix}$ are $\mp2t$, with eigenvectors $(1,\pm1)/\sqrt2$. A decouples at $E = 0$.

    **Step 5.** Fillings. The two dispersive bands have the same shape as the honeycomb bands. The lower band is filled to its saddle point at $3/4$ of its states, so $n = \tfrac34\cdot\tfrac13 = \tfrac14$. The upper saddle point, after the full lower band, lies at $1/4$ of the second band: $n = \tfrac13 + \tfrac14\cdot\tfrac13 = \tfrac5{12}$.

    $$
    \boxed{E = 0:\ (1,0,0),\ n = 5/12;\qquad E = -2t:\ (0,1,1)/\sqrt2,\ n = 1/4}
    $$

    *Sanity check:* the trace of $H(M_1)$ is $0 = 0 - 2t + 2t$.

### Problem 17.2 — RPA for a Hubbard model with nearest-neighbour $V$  (difficulty: ★★☆)

For a one-band model with $U$ and $V(\mathbf q)$, derive the RPA charge susceptibility from time-dependent Hartree theory and show that a CDW at wave vector $\mathbf q$ requires $U + 2V(\mathbf q) < 0$ in the direction of the instability.

??? success "Solution (line by line)"
    **Step 1.** With an external potential $\phi$ on both spins, the effective potential is $\phi_\sigma^{\rm eff} = \phi + U\delta n_{-\sigma} + V(\mathbf q)(\delta n_\uparrow + \delta n_\downarrow)$.

    **Step 2.** By symmetry $\delta n_\sigma = y$, so $\phi^{\rm eff} = \phi + (U + 2V(\mathbf q))y$.

    **Step 3.** Response: $y = -\chi_0\phi^{\rm eff}$, which gives $y\,[1 + (U+2V(\mathbf q))\chi_0] = -\chi_0\phi$.

    **Step 4.** The susceptibility per spin is

    $$
    \chi_c = \frac{\chi_0}{1 + (U + 2V(\mathbf q))\chi_0}.
    $$

    **Step 5.** It diverges when $(U + 2V(\mathbf q))\chi_0 = -1$. Since $\chi_0 > 0$, this needs $U + 2V(\mathbf q) < 0$.

    $$
    \boxed{\chi_c = \frac{\chi_0}{1 + (U+2V(\mathbf q))\chi_0},\quad \text{CDW at } U + 2V(\mathbf q) = -1/\chi_0}
    $$

    *Sanity check:* on the square lattice $V(\mathbf Q) = -4V$ at $\mathbf Q = (\pi,\pi)$, which gives the familiar checkerboard condition $U - 8V = -1/\chi_0$, i.e. $V > U/8$ at strong nesting.

### Problem 17.3 — Leading-log $\chi^0(\mathbf Q)$ on the square lattice  (difficulty: ★★★)

Starting from $\rho(\varepsilon)\approx(2\pi^2t)^{-1}\ln(16t/|\varepsilon|)$, derive Eq. (17.15) and evaluate it at $T = 0.05t$. Compare with the lab's $0.8717/t$.

??? success "Solution (line by line)"
    **Step 1.** $\chi^0(\mathbf Q) = \int d\varepsilon\,\rho(\varepsilon)\frac{\tanh(\varepsilon/2T)}{2\varepsilon}$. The integrand is even in $\varepsilon$.

    **Step 2.** Leading-log approximation: $\tanh(\varepsilon/2T)\approx1$ for $\varepsilon > T$; cut the integral at $T$. Use the band edge $8t$ as the upper limit (the log form is poor there, but it contributes only to subleading terms).

    **Step 3.** $\chi^0\approx2\int_T^{8t}\frac{d\varepsilon}{2\varepsilon}\frac{1}{2\pi^2t}\ln\frac{16t}{\varepsilon}$.

    **Step 4.** Substitute $L = \ln(16t/\varepsilon)$, $dL = -d\varepsilon/\varepsilon$. Then $\chi^0\approx\frac{1}{2\pi^2t}\int_{\ln2}^{\ln(16t/T)}L\,dL = \frac{1}{4\pi^2t}\big[\ln^2(16t/T) - \ln^22\big]$.

    **Step 5.** At $T = 0.05t$: $\ln320 = 5.768$, $\ln^2 = 33.27$, minus $0.48 = 32.79$. Divided by $4\pi^2 = 39.48$, this gives $0.831/t$. Dropping the $\ln^22$ term gives $0.843/t$.

    $$
    \boxed{\chi^0(\mathbf Q)\approx\frac{1}{4\pi^2t}\ln^2\frac{16t}{T}\approx0.84/t\ \text{at}\ T = 0.05t}
    $$

    *Sanity check:* within 4% of the lab's $0.8717/t$. The difference comes from the crude treatment of $|\varepsilon|\lesssim T$.

### Problem 17.4 — $V(\mathbf q)$ on kagome at $M$ and the site CDW  (difficulty: ★★☆)

Compute $V_{ab}(M_1)$ from Eq. (17.9), find its eigenvalues, and use $\chi = 0.3144$ (p-type) to find $V_c^{\rm site}$ at $U = 0$ and $U = 4t$, and the crossover $U^*$ with bond order ($V_c^{\rm bond} = 1.373t$).

??? success "Solution (line by line)"
    **Step 1.** For each pair there are two bonds $\pm\boldsymbol\delta_{ab}$: $V_{ab} = V(e^{-i\mathbf q\cdot\boldsymbol\delta} + e^{i\mathbf q\cdot\boldsymbol\delta}) = 2V\cos(\mathbf q\cdot\boldsymbol\delta_{ab})$.

    **Step 2.** At $M_1$ the cosines are $0$ (AB), $0$ (AC) and $1$ (BC), as in Problem 17.1. So $V_{BC} = 2V$ and the rest vanish.

    **Step 3.** The eigenvalues are $0$ (on A) and $\pm2V$ on $(0,1,\pm1)/\sqrt2$.

    **Step 4.** In the attractive direction, Eq. (17.10) reads $1 + (U - 4V)\chi = 0$, so $V_c = (1/\chi + U)/4$.

    **Step 5.** $1/0.3144 = 3.181$. At $U = 0$: $V_c = 0.795t$. At $U = 4t$: $V_c = 1.795t$.

    **Step 6.** $U^* = 4\times1.373 - 3.181 = 2.31t$.

    $$
    \boxed{V_c^{\rm site} = 0.795t\ (U=0),\ 1.795t\ (U=4t);\quad U^* = 2.31t}
    $$

    *Sanity check:* all three agree with the lab's printout.

### Problem 17.5 — Fock decoupling and the factor $V/2$  (difficulty: ★★☆)

Show that the Fock decoupling of $V\sum_{\langle ij\rangle}n_in_j$ yields, per spin, $-\tfrac V2(B\,b_{ij} + J\,j_{ij})$ with $B = \langle b_{ij}\rangle$, $J = \langle j_{ij}\rangle$, $b_{ij} = c^\dagger_ic_j + c^\dagger_jc_i$, $j_{ij} = i(c^\dagger_jc_i - c^\dagger_ic_j)$. Then derive Eq. (17.11).

??? success "Solution (line by line)"
    **Step 1.** $n_in_j\supset\sum_\sigma c^\dagger_{i\sigma}c_{i\sigma}c^\dagger_{j\sigma}c_{j\sigma} = -\sum_\sigma c^\dagger_{i\sigma}c_{j\sigma}c^\dagger_{j\sigma}c_{i\sigma} + \sum_\sigma n_{i\sigma}$, after anticommuting $c_{i\sigma}$ past $c^\dagger_{j\sigma}c_{j\sigma}$ ($i\ne j$) and reordering.

    **Step 2.** Mean field: $c^\dagger_ic_jc^\dagger_jc_i\to\chi_{ij}c^\dagger_jc_i + \chi_{ji}c^\dagger_ic_j - |\chi_{ij}|^2$, with $\chi_{ij} = \langle c^\dagger_ic_j\rangle$ and $\chi_{ji} = \chi^*_{ij}$.

    **Step 3.** Write $\chi_{ij} = (B + iJ)/2$. Then $\langle b_{ij}\rangle = \chi_{ij} + \chi_{ij}^* = B$ and $\langle j_{ij}\rangle = i(\chi^*_{ij} - \chi_{ij}) = J$.

    **Step 4.** Expanding, $\chi_{ij}c^\dagger_jc_i + \chi^*_{ij}c^\dagger_ic_j = \tfrac B2b_{ij} + \tfrac J2j_{ij}$.

    **Step 5.** With the minus sign from Step 1, the Fock Hamiltonian per spin and bond is $-\tfrac V2(Bb_{ij} + Jj_{ij})$.

    **Step 6.** Linear response: a field $-h\,b$ induces $\delta B = \chi_Bh$. With $h = \tfrac V2\delta B$ self-consistency gives $\delta B = \tfrac V2\chi_B\delta B$. A non-zero solution appears at the largest eigenvalue.

    $$
    \boxed{\tfrac V2\lambda_{\max}[\chi_B(\mathbf q)] = 1}
    $$

    *Sanity check:* the lab's $V_c^{\rm bond} = 2/1.4563 = 1.373t$ is consistent with this normalisation.

### Problem 17.6 — Hund's coupling lowers the magnetic $U_c$  (difficulty: ★★☆)

For two degenerate orbitals with diagonal bubble $\chi^0_{aa,bb} = \chi\,\delta_{ab}$ (no inter-orbital mixing), find the spin-channel $U_c$ from the density sector of Eq. (17.13). Which eigenvector orders?

??? success "Solution (line by line)"
    **Step 1.** In the $(aa),(bb)$ sector, $U^s = \begin{pmatrix}U&J\\J&U\end{pmatrix}$ and $\chi^0 = \chi\mathbb 1$.

    **Step 2.** The eigenvalues of $U^s\chi^0$ are $(U\pm J)\chi$, with eigenvectors $(1,\pm1)/\sqrt2$.

    **Step 3.** The largest is $(U+J)\chi$, on $(1,1)$: equal moments in both orbitals, i.e. Hund's-rule alignment.

    **Step 4.** Criterion: $(U+J)\chi = 1$.

    $$
    \boxed{U_c = 1/\chi - J,\ \text{eigenvector } (1,1)/\sqrt2}
    $$

    *Sanity check:* $J = 0$ recovers the one-band Stoner criterion. A positive $J$ helps magnetism, which is why Hund's metals (Chapter [26](ch26-hunds-metals.md)) are magnetically soft.

### Problem 17.7 — Kohn–Luttinger from the spin-fluctuation vertex  (difficulty: ★★☆)

Expand Eq. (17.18) to order $U^2$ for singlet and triplet pairing. Which sign of the triplet vertex is attractive?

??? success "Solution (line by line)"
    **Step 1.** $\chi_s = \chi_0 + U\chi_0^2 + O(U^2)$ and $\chi_c = \chi_0 - U\chi_0^2 + O(U^2)$. To order $U^2$ in $\Gamma$ we need only $\chi_0$.

    **Step 2.** Singlet: $U + \tfrac32U^2\chi_0 - \tfrac12U^2\chi_0 = U + U^2\chi_0(\mathbf k-\mathbf k')$.

    **Step 3.** Triplet: $-\tfrac12U^2\chi_0 - \tfrac12U^2\chi_0 = -U^2\chi_0(\mathbf k-\mathbf k')$. The local $U$ drops out by Pauli exclusion.

    **Step 4.** In Eq. (17.19) pairing needs an effectively negative $\Gamma$ projected on $g$. The triplet vertex is negative and largest at small $\mathbf k - \mathbf k'$ if $\chi_0$ peaks at $\mathbf q = 0$, which favours triplet pairing near ferromagnetism.

    $$
    \boxed{\Gamma_{\rm s}\approx U + U^2\chi_0,\qquad \Gamma_{\rm t}\approx-U^2\chi_0}
    $$

    *Sanity check:* this is the Kohn–Luttinger mechanism. Chapter 18's fRG reproduces $U + U^2\chi_0(\mathbf k+\mathbf k')$ in the pairing channel; with $\mathbf k' \to -\mathbf k'$ this is the same object.

### Problem 17.8 — Counting interference weights  (difficulty: ★★☆)

Using the eigenvectors of Eq. (17.16) and their $C_3$ images, compute the inter-patch weight $\sum_{a}|u_a(M_i)|^2|u_a(M_j)|^2$ ($i\ne j$), which controls the on-site inter-patch bubble, for the p-type and the m-type vHs. Compute also the bond weight $|u_B(M_i)|^2|u_C(M_j)|^2$ for patches on B and C.

??? success "Solution (line by line)"
    **Step 1.** p-type: $|u(M_1)|^2 = (1,0,0)$, $|u(M_2)|^2 = (0,1,0)$, $|u(M_3)|^2 = (0,0,1)$ (one sublattice each, related by $C_3$).

    **Step 2.** On-site weight $\sum_a|u_a(M_i)|^2|u_a(M_j)|^2 = 0$ for $i\ne j$.

    **Step 3.** m-type: $|u(M_1)|^2 = (0,\tfrac12,\tfrac12)$, $|u(M_2)|^2 = (\tfrac12,0,\tfrac12)$, $|u(M_3)|^2 = (\tfrac12,\tfrac12,0)$.

    **Step 4.** On-site weight for $(M_1,M_2)$: only C is shared, so the weight is $\tfrac12\cdot\tfrac12 = \tfrac14$.

    **Step 5.** Bond weight for p-type patches on B and C: $1\cdot1 = 1$.

    $$
    \boxed{\text{on-site: } 0\ (\text{p}),\ \tfrac14\ (\text{m});\quad\text{bond: }1\ (\text{p})}
    $$

    *Sanity check:* this matches the lab's ordering of nesting enhancements (p $\approx1.00$ < m $1.09$ < square $2.92$) and the dominance of the p-type bond channel.

## Research project — Does sublattice interference survive in realistic multi-orbital kagome models?

!!! info "At a glance"
    **Question:** In multi-orbital tight-binding models of AV3Sb5 (and of CsTi3Bi5 for contrast) with ab initio $U$, $J$, $V$, which instability does multi-orbital RPA predict at the van Hove fillings, and how much of the one-orbital "p-type ⇒ bond order" logic survives orbital mixing, $k_z$ dispersion and the Sb pockets?
    **Test beds:** CsV3Sb5, KV3Sb5, RbV3Sb5; CsTi3Bi5; ScV6Sn6.
    **Methods:** Wannier models from DFT (Chapter 16), multi-orbital RPA with Kanamori + NN $V$ (this chapter), Hartree–Fock bond channels, leading-eigenvector analysis.
    **Compute:** workstation; a 15-orbital RPA on a $96\times96$ mesh at several $q$ is about core-hours, not core-days.
    **Target journals:** Physical Review B; Physical Review Research.

### Why it matters

The one-orbital kagome model explains why bond order may beat on-site orders at a p-type vHs. Real AV3Sb5 has several V $d$ orbitals near $E_F$, with van Hove points of both types close to each other. A quantitative multi-orbital calculation with ab initio interactions tests whether the minimal-model mechanism is the relevant one.

### The open question

**Search the latest arXiv literature first.** Multi-orbital RPA and fRG studies of AV3Sb5 exist, and the field moves quickly. Questions that are hard to settle and therefore worth asking:

1. How sensitive is the leading channel to the position of the chemical potential relative to the two vHs, given the uncertainty of DFT band positions (tens of meV)?
2. Does the leading eigenvector at $M$ live mainly on the V–V bonds, and with which orbital content?
3. Does including the Sb $p$ pocket change the answer?

### Plan, step by step

1. Reproduce the lab's one-orbital numbers ($V_c^{\rm bond} = 1.373t$, $U^* = 2.31t$ at $T = 0.05t$).
2. Build a Wannier model (from your own DFT, or published hopping parameters) and check its van Hove energies and sublattice/orbital character at $M$ (Eq. 17.16 generalised).
3. Implement Eq. (17.5) with the grid shift and gauge phase. Validate it against direct diagonalisation, and against the sum rule Eq. (17.6).
4. Add the Kanamori vertices, Eq. (17.13), and nearest-neighbour $V$ in both the Hartree and the Fock channels, for all orbital pairs.
5. Scan $\mu$ across both vHs and $T$ from $0.05$ to $0.01$ of the bandwidth. Record the leading eigenvalue and eigenvector in each channel at $\Gamma$, $M$ and $K$.
6. Use cRPA ranges for $U$, $J$, $V$ (Chapter 16) and propagate their uncertainty.
7. Compare CsV3Sb5 with CsTi3Bi5.

### What makes it publishable

A phase diagram with error bars in the space of $\mu$ and $V/U$ for realistic models, an analysis of the leading eigenvectors (bond and orbital content) that can be compared with experiment (e.g. the pattern seen in STM or X-ray), and a clear statement of where RPA's conclusion is robust. Publication is not guaranteed. The added value must be clear relative to existing work.

### Risks, controls and how to know you are wrong

* **Risk:** grid artefacts at low $T$. *Control:* converge $N_k$ until $\lambda_{\max}$ changes by less than 1%; use the lab's gauge check.
* **Risk:** double counting of screening. *Control:* use cRPA (partially screened) interactions only.
* **Risk:** RPA misses channel feedback. *Control:* compare with the fRG of Chapter 18 for the minimal model.
* **You are wrong if** the sum rule fails, $\chi^0$ has negative eigenvalues, or results change when you translate the unit cell (a gauge bug).

### Starting point in this repository

Extend `code/labs/ch17_rpa_instabilities.py`. `GridBubble` and the form-factor functions (`F_density`, `F_bonds`) already work for any number of orbitals. Replace `hk_kagome` by your Wannier Hamiltonian, add orbital indices to the bond form factors, and keep all the `check(...)` calls.

## Further reading

* D. J. Scalapino, E. Loh and J. E. Hirsch, *Phys. Rev. B* **34**, 8190 (1986) — spin-fluctuation-mediated $d$-wave pairing.
* N. F. Berk and J. R. Schrieffer, *Phys. Rev. Lett.* **17**, 433 (1966) — paramagnon exchange.
* S. Graser, T. A. Maier, P. J. Hirschfeld and D. J. Scalapino, *New J. Phys.* **11**, 025016 (2009) — multi-orbital RPA and pairing vertex.
* N. E. Bickers, D. J. Scalapino and S. R. White, *Phys. Rev. Lett.* **62**, 961 (1989) — FLEX.
* Y. M. Vilk and A.-M. S. Tremblay, *J. Phys. I France* **7**, 1309 (1997) — two-particle self-consistent approach.
* N. D. Mermin and H. Wagner, *Phys. Rev. Lett.* **17**, 1133 (1966).
* M. L. Kiesel and R. Thomale, *Phys. Rev. B* **86**, 121105(R) (2012) — sublattice interference in the kagome Hubbard model.
* M. L. Kiesel, C. Platt and R. Thomale, *Phys. Rev. Lett.* **110**, 126405 (2013) — unconventional Fermi-surface instabilities in the kagome Hubbard model.
* W.-S. Wang, Z.-Z. Li, Y.-Y. Xiang and Q.-H. Wang, *Phys. Rev. B* **87**, 115135 (2013) — competing orders on kagome at van Hove filling.
* X. Wu et al., *Phys. Rev. Lett.* **127**, 177001 (2021) — pairing in AV3Sb5, p-type and m-type van Hove points.
* M. M. Denner, R. Thomale and T. Neupert, *Phys. Rev. Lett.* **127**, 217601 (2021) — loop currents and charge order on kagome.
* T. Park, M. Ye and L. Balents, *Phys. Rev. B* **104**, 035142 (2021) — Landau theory of kagome charge order.
* B. R. Ortiz et al., *Phys. Rev. Materials* **3**, 094407 (2019); *Phys. Rev. Lett.* **125**, 247002 (2020) — discovery of AV3Sb5 and superconductivity in CsV3Sb5.
* G. D. Mahan, *Many-Particle Physics* (Springer) — RPA and response functions.
* P. Coleman, *Introduction to Many-Body Physics* (Cambridge University Press, 2015).
