# Chapter 05 — Fermi-liquid theory and its breakdown

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch05-fermi-liquid/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch05-fermi-liquid/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Formulate Landau's theory of quasiparticles and derive the effective mass, compressibility, spin susceptibility, Wilson ratio and Kadowaki-Woods relation from the Landau parameters.
    - Derive, from phase space alone, the Fermi-liquid decay rate $\propto\omega^2 + (\pi T)^2$, and explain why a $T^2$ resistivity needs umklapp (or interband) scattering.
    - Compute the second-order self-energy of the Hubbard model, prove its sum rule, extract the quasiparticle residue $Z$, and do it numerically for the square and kagome lattices.
    - State and use the Luttinger theorem, including the multiband count for kagome.
    - Understand how Fermi liquids fail: Luttinger liquids in 1D (bosonisation and spin-charge separation), the marginal Fermi liquid, and metallic quantum critical points in the Hertz-Millis framework, with real non-Fermi-liquid materials.

**Prerequisites:** [Chapter 3](ch03-greens-functions.md) (Green's functions, self-energy, Matsubara sums), [Chapter 4](ch04-linear-response.md) (susceptibilities, Kramers-Kronig) · **Lab:** `code/labs/ch05_fermi_liquid.py` · **Test beds:** square-lattice Hubbard model at small $U$, kagome Hubbard model (multiband, sublattice-resolved self-energy), the 1D chain (Luttinger liquid)

Conventions: $\hbar = k_B = 1$; $\xi_{\mathbf k} = \varepsilon_{\mathbf k} - \mu$; $N_\sigma(0)$ is the density of states (DOS) per spin at the Fermi level, $N(0) = 2N_\sigma(0)$. Retarded self-energy $\Sigma(\mathbf k,\omega)$ with $G^{-1} = \omega - \xi_{\mathbf k} - \Sigma$, so $\mathrm{Im}\,\Sigma\le 0$.

## 05.1 Adiabatic continuity and Landau quasiparticles

Most metals — Cu, Al, the heavy-fermion compound CeAl3 with masses hundreds of times the bare mass, liquid ${}^3$He — have a specific heat linear in $T$, a temperature-independent Pauli-like spin susceptibility, and a resistivity whose inelastic part goes as $T^2$. These are exactly the properties of a *free* Fermi gas, but with renormalised parameters. Landau's insight (1956–1957) is that they follow from one assumption:

> **Adiabatic continuity.** If the interaction is switched on slowly, the low-lying eigenstates of the interacting system evolve one-to-one from those of the free Fermi gas. They can be labelled by the same occupation numbers $n_{\mathbf k\sigma}$ of *quasiparticles*.

The ground state has a sharp Fermi surface with the same enclosed volume as the free gas (we prove this as the Luttinger theorem in Section 05.6). An excited state with a few quasiparticles is described by the deviation $\delta n_{\mathbf k\sigma} = n_{\mathbf k\sigma} - n^0_{\mathbf k\sigma}$. Landau expanded the energy to second order:

$$
E[\delta n] = E_0 + \sum_{\mathbf k\sigma}\xi_{\mathbf k}\,\delta n_{\mathbf k\sigma} + \frac{1}{2V}\sum_{\mathbf k\sigma,\mathbf k'\sigma'} f_{\mathbf k\sigma,\mathbf k'\sigma'}\,\delta n_{\mathbf k\sigma}\delta n_{\mathbf k'\sigma'} .
\tag{5.1}
$$

Here $\xi_{\mathbf k} = v_F^*(|\mathbf k| - k_F)$ near the Fermi surface defines the *quasiparticle* velocity $v_F^* = k_F/m^*$, and $f$ is the **Landau interaction function**: the energy of a quasiparticle depends on how many others are present. The energy of adding one quasiparticle in the presence of others is

$$
\tilde\varepsilon_{\mathbf k\sigma} = \frac{\delta E}{\delta n_{\mathbf k\sigma}} = \xi_{\mathbf k} + \frac1V\sum_{\mathbf k'\sigma'}f_{\mathbf k\sigma,\mathbf k'\sigma'}\delta n_{\mathbf k'\sigma'}.
\tag{5.2}
$$

**Why this can work: the quasiparticle lifetime.** A quasiparticle at energy $\xi$ above $E_F$ can decay by creating particle-hole pairs. In Section 05.3 we show that the rate is $\Gamma\propto\xi^2 + (\pi T)^2$. As $\xi, T\to0$, $\Gamma/\xi\to0$: the quasiparticle becomes arbitrarily well defined. The Fermi liquid is a theory of the *asymptotically* low-energy states, and the expansion (5.1) is controlled by $\delta n$ being concentrated near the Fermi surface.

**Spin and angular structure.** For a rotationally invariant, spin-isotropic system, $f$ depends only on the angle $\theta$ between $\mathbf k$ and $\mathbf k'$ (both on the Fermi surface) and on whether the spins are parallel:

$$
f_{\mathbf k\sigma,\mathbf k'\sigma'} = f^s(\theta) + \sigma\sigma' f^a(\theta),\qquad
F^{s,a}_l = N(0)\,f^{s,a}_l,\qquad
f^{s,a}(\theta) = \sum_l f^{s,a}_l P_l(\cos\theta)
\tag{5.3}
$$

in 3D, with $P_l$ Legendre polynomials and $N(0) = m^*k_F/\pi^2$ the total quasiparticle DOS. The dimensionless **Landau parameters** $F^s_l$ (spin-symmetric) and $F^a_l$ (spin-antisymmetric) are the phenomenological input of the theory. A Pomeranchuk instability of the Fermi surface occurs if any $F^{s,a}_l<-(2l+1)$; the $l = 0$ antisymmetric case is the Stoner instability of [Chapter 9](ch09-mean-field.md), and the $l = 2$ symmetric one is the electronic nematic of [Chapter 21](ch21-nematic-intertwined.md).

!!! note "What a quasiparticle is, in Green's-function language"
    Near the Fermi surface the one-particle Green's function of [Chapter 3](ch03-greens-functions.md) has the form

    $$
    G(\mathbf k,\omega) = \frac{Z_{\mathbf k}}{\omega - \xi^*_{\mathbf k} + i\Gamma_{\mathbf k}} + G_{\rm inc}(\mathbf k,\omega),
    $$

    a pole with residue $0<Z_{\mathbf k}\le1$ and a smooth incoherent part. The momentum distribution jumps by $Z_{k_F}$ at $k_F$. Landau theory is about the pole; $Z$ itself does not enter thermodynamics (it cancels between the DOS and the vertex) but it does enter photoemission and tunnelling.

## 05.2 Thermodynamics from Landau parameters

### Specific heat

At low $T$ the entropy of quasiparticles is the free-gas formula with $\xi_{\mathbf k}$, because the interaction term in Eq. (5.1) shifts energies but, at order $T$, does not change the counting:

$$
S = -\sum_{\mathbf k\sigma}\big[n\ln n + (1 - n)\ln(1 - n)\big],\qquad
C = \gamma T,\qquad \gamma = \frac{\pi^2}{3}N(0) = \frac{m^*k_F}{3}.
\tag{5.4}
$$

The linear coefficient measures the quasiparticle mass: $\gamma/\gamma_0 = m^*/m$ (at fixed density).

### Effective mass from Galilean invariance

In a translation- and Galilean-invariant system (an electron gas, ${}^3$He, but *not* electrons on a lattice), the total momentum equals the total mass current. Consider adding one quasiparticle at $\mathbf k$. Its momentum is $\mathbf k$ (momentum is conserved during adiabatic switching), so the mass current it carries is $\mathbf k/m$ with the *bare* mass. But in the quasiparticle picture the current is its group velocity plus the *backflow* of the other quasiparticles, whose energies shift according to Eq. (5.2):

$$
\frac{\mathbf k}{m} = \nabla_{\mathbf k}\tilde\varepsilon_{\mathbf k} - \frac1V\sum_{\mathbf k'\sigma'} f_{\mathbf k\sigma,\mathbf k'\sigma'}\,\nabla_{\mathbf k'}n^0_{\mathbf k'}.
\tag{5.5}
$$

Evaluate at $|\mathbf k| = k_F$, take the component along $\hat{\mathbf k}$, and use $\nabla_{\mathbf k'}n^0 = -\hat{\mathbf k}'\delta(\xi_{\mathbf k'})v^*_F$:

$$
\begin{aligned}
\frac{k_F}{m} &= \frac{k_F}{m^*} + v_F^*\sum_{\sigma'}\int\frac{d^3k'}{(2\pi)^3}f_{\mathbf k\sigma,\mathbf k'\sigma'}\cos\theta\,\delta(\xi_{\mathbf k'})\\
&= \frac{k_F}{m^*} + v_F^*\,\frac{N(0)}{2}\cdot 2\int\frac{d\Omega'}{4\pi}f^s(\theta)\cos\theta
= \frac{k_F}{m^*}\Big(1 + \frac{F_1^s}{3}\Big),
\end{aligned}
$$

using $\int\frac{d\Omega}{4\pi}P_l(\cos\theta)\cos\theta = \delta_{l1}/3$ and the fact that the $\sigma'$ sum kills $f^a$. Hence

$$
\frac{m^*}{m} = 1 + \frac{F_1^s}{3}\qquad\text{(3D, Galilean invariant)}.
\tag{5.6}
$$

On a lattice there is no such constraint: $m^*$ and $F^s_1$ are independent, and the effective mass gets contributions from the frequency dependence of the self-energy (Section 05.5).

### Compressibility and spin susceptibility

Apply a uniform shift of the chemical potential $\delta\mu$ (or a Zeeman field $h$ coupling as $-h\sigma$). The quasiparticle distribution shifts until $\tilde\varepsilon$ at the Fermi surface equals the new chemical potential. Taking $\delta n_{\mathbf k\sigma} = \delta(\xi_{\mathbf k})\,\delta\epsilon_\sigma$ (isotropic, $l = 0$):

$$
\delta\epsilon_\sigma = \delta\mu + h\sigma - \sum_{\sigma'}\big(f^s_0 + \sigma\sigma'f^a_0\big)N_\sigma(0)\,\delta\epsilon_{\sigma'} .
$$

The charge ($\delta\epsilon_\uparrow = \delta\epsilon_\downarrow$) and spin ($\delta\epsilon_\uparrow = -\delta\epsilon_\downarrow$) parts decouple:

$$
\delta\epsilon_{\rm c} = \frac{\delta\mu}{1 + F^s_0},\qquad \delta\epsilon_{\rm s} = \frac{h}{1 + F^a_0},
$$

and the responses are

$$
\frac{\partial n}{\partial\mu} = \frac{N(0)}{1 + F^s_0},\qquad
\chi = \mu_B^2\frac{N(0)}{1 + F^a_0}.
\tag{5.7}
$$

The compressibility $\kappa = n^{-2}\partial n/\partial\mu$ is enhanced by $m^*$ and suppressed by repulsion ($F^s_0>0$); the spin susceptibility is enhanced by $m^*$ and further by ferromagnetic exchange correlations ($F^a_0<0$). As $F^a_0\to-1$ the susceptibility diverges: the Stoner instability.

### Wilson ratio

The Wilson ratio removes the mass:

$$
R_W = \frac{\pi^2}{3\mu_B^2}\frac{\chi}{\gamma} = \frac{1}{1 + F^a_0}.
\tag{5.8}
$$

For free electrons $R_W = 1$. For the Kondo impurity ([Chapter 8](ch08-anderson-kondo.md)) Wilson's NRG gives exactly $R_W = 2$ (Wilson 1975), and heavy-fermion metals typically have $R_W$ between 1 and 2, the signature that the mass enhancement comes from local, spin-fluctuation physics. Liquid ${}^3$He has $R_W$ of roughly 3 to 4, increasing with pressure, reflecting nearly ferromagnetic correlations (Wheatley 1975 tabulates the Landau parameters).

### The Kadowaki-Woods ratio

If the same quasiparticles determine $\gamma\propto m^*$ and the $T^2$ coefficient of the resistivity, $\rho = \rho_0 + AT^2$, and if the scattering amplitude scales so that $A\propto(m^*)^2$ (Problem 5.10), the ratio $A/\gamma^2$ is material-independent within a class. Kadowaki and Woods (1986) found $A/\gamma^2\approx1.0\times10^{-5}\,\mu\Omega\,\mathrm{cm}\,(\mathrm{mol\,K/mJ})^2$ for many heavy-fermion compounds; transition metals fall on a line about 25 times lower. Jacko, Fjærestad and Powell (2009) showed that most of the scatter between material classes disappears once the carrier density, dimensionality and unit-cell volume are put in, yielding a nearly universal ratio. The Kadowaki-Woods ratio is a useful *test*: a material off the line has either a different scattering mechanism or non-Fermi-liquid physics.

!!! warning "Common mistake"
    $Z$ and $m^*$ are not the same thing. $m^*/m = (1 - \partial_\omega\mathrm{Re}\Sigma)/(1 + \partial_\xi\mathrm{Re}\Sigma)$. If $\Sigma$ is local (momentum independent, as in DMFT), $m^*/m = 1/Z$. If $\Sigma$ depends strongly on $\mathbf k$ — near a magnetic instability or in long-range-interacting systems — the two can differ substantially, and even $m^*<m$ is possible (the Hartree-Fock electron gas is the extreme example).

## 05.3 Phase space and the decay rate $\omega^2 + (\pi T)^2$

Consider a quasiparticle at energy $\omega$ above the Fermi level (all energies measured from $\mu$). The lowest-order decay process is: it scatters to $\varepsilon_1$, and excites a particle-hole pair, $\varepsilon_3\to\varepsilon_2$ (the hole at $\varepsilon_3$ is below $E_F$, the particle at $\varepsilon_2$ above). Energy conservation reads $\omega + \varepsilon_3 = \varepsilon_1 + \varepsilon_2$. By Fermi's golden rule, with a scattering amplitude $W$ that is smooth near the Fermi surface,

$$
\Gamma(\omega) = 2\pi|W|^2 N^3\!\int\!d\varepsilon_1 d\varepsilon_2 d\varepsilon_3\,\delta(\omega + \varepsilon_3 - \varepsilon_1 - \varepsilon_2)\,\Big[(1 - f_1)(1 - f_2)f_3 + f_1f_2(1 - f_3)\Big],
\tag{5.9}
$$

where $N$ stands for an angle-averaged DOS (the momentum constraints of the three-body phase space give constant angular factors in $d\geq2$ that we absorb into $|W|^2$). The first term is decay by emission; the second the reverse (the "hole" channel), present at $T>0$ and needed for the retarded self-energy.

**At $T = 0$.** The first term requires $\varepsilon_1,\varepsilon_2>0$ and $\varepsilon_3<0$, with $\varepsilon_1 + \varepsilon_2 = \omega + \varepsilon_3<\omega$. For fixed $\varepsilon_3\in(-\omega,0)$ the allowed $(\varepsilon_1,\varepsilon_2)$ lie on a segment of length $\omega + \varepsilon_3$:

$$
I(\omega, T = 0) = \int_{-\omega}^{0}d\varepsilon_3\,(\omega + \varepsilon_3) = \frac{\omega^2}{2}.
$$

The two Pauli restrictions (final states above $E_F$, initial hole below) each cut the phase space linearly in $\omega$: that is the whole origin of $\Gamma\propto\omega^2$.

**At finite $T$.** Define $I(\omega,T)$ as the triple integral in Eq. (5.9). We show $I = (\omega^2 + \pi^2T^2)/2$. Two identities for $f(x) = 1/(e^{\beta x} + 1)$ and $n(x) = 1/(e^{\beta x} - 1)$ do the work:

$$
\big(1 - f(a)\big)\big(1 - f(b)\big) = \big[1 + n(a + b)\big]\big[1 - f(a) - f(b)\big],
\tag{5.10}
$$

$$
f(a)\big[1 + n(b)\big] = f(a - b)\big[f(a) + n(b)\big].
\tag{5.11}
$$

(Verify both by multiplying out with $e^{\beta a}$ and $e^{\beta b}$.) Write $\Omega = \varepsilon_1 + \varepsilon_2$. Using Eq. (5.10) and $\int d\varepsilon_1[1 - f(\varepsilon_1) - f(\Omega - \varepsilon_1)] = \Omega$, the first term of Eq. (5.9) becomes

$$
I_1 = \int d\Omega\,\Omega\,\big[1 + n(\Omega)\big]\,f(\Omega - \omega)
= f(-\omega)\int d\Omega\,\Omega\,\big[f(\Omega - \omega) + n(\Omega)\big],
$$

where the second form follows from Eq. (5.11) with $a = \Omega - \omega$, $b = \Omega$. The last integrand decays at both ends, and the integral splits into three elementary pieces, $\pi^2T^2/6$ (Sommerfeld), $\omega^2/2$ (the zero-temperature phase space) and $\pi^2T^2/3$ (the Bose integral $2\int_0^\infty x\,n(x)dx$); Problem 5.3 does it line by line. The second term of Eq. (5.9) maps onto the first under $\Omega\to-\Omega$, $\omega\to-\omega$. Altogether

$$
I_1 = \frac{\omega^2 + \pi^2T^2}{2\,(1 + e^{-\beta\omega})},\qquad
I_2 = \frac{\omega^2 + \pi^2T^2}{2\,(1 + e^{\beta\omega})},\qquad
I = I_1 + I_2 = \frac{\omega^2 + \pi^2T^2}{2}.
\tag{5.12}
$$

So the **Fermi-liquid scattering rate** is

$$
\Gamma(\omega,T) = \pi|W|^2N^3\big[\omega^2 + (\pi T)^2\big].
\tag{5.13}
$$

The combination $\omega^2 + (\pi T)^2$ is a hallmark that optical spectroscopy can test directly: the optical scattering rate of a Fermi liquid follows $\omega^2 + (2\pi T)^2$ (the factor 2 comes from the convolution of two quasiparticle rates in the conductivity bubble), as observed for instance in Sr2RuO4 (see Basov et al. 2011 in [Chapter 4](ch04-linear-response.md)'s further reading for a review).

!!! example "Kagome check"
    For the local second-order self-energy of the Hubbard model with a constant DOS $\rho_0$ per spin, the matrix element is $W = U$ (only opposite spins interact) and $\mathrm{Im}\,\Sigma = -\Gamma/2$ gives

    $$
    \mathrm{Im}\,\Sigma(\omega,T) = -\frac{\pi}{2}U^2\rho_0^3\big[\omega^2 + (\pi T)^2\big].
    $$

    The lab tests this on the square lattice: the local (momentum-averaged) $\omega^2$ coefficient is $b_{\rm loc} = 0.0181$, against $(\pi/2)U^2\rho_0^3 = 0.0185$ for $\rho_0 = 0.1432$ at $n = 0.617$, $U = 2t$. On kagome, $\rho_0$ near the van Hove filling is large and the same formula predicts strongly enhanced scattering; this is one reason kagome metals near the vHs show large, anisotropic quasiparticle broadening.

**Dimensionality.** In 2D the angular integrals produce an extra $\ln$: $\mathrm{Im}\,\Sigma\propto\omega^2\ln(E_F/|\omega|)$, from nearly collinear forward and backward scattering. In 1D the phase space is so constrained that the pole is destroyed altogether (Section 05.7).

## 05.4 Transport: $T^2$ resistivity and the need for umklapp

The single-particle rate (5.13) suggests $\rho(T) = \rho_0 + AT^2$. But there is a catch. **Electron-electron collisions conserve total crystal momentum modulo reciprocal lattice vectors.** In a Galilean-invariant system with one parabolic band, a normal collision ($\mathbf k_1 + \mathbf k_2 = \mathbf k_3 + \mathbf k_4$) conserves the total current $\mathbf J\propto\sum\mathbf k/m$, and cannot relax it: the resistivity from electron-electron scattering is *zero*. A $T^2$ resistivity therefore requires one of:

- **Umklapp scattering**, $\mathbf k_1 + \mathbf k_2 = \mathbf k_3 + \mathbf k_4 + \mathbf G$ with $\mathbf G\neq0$. This needs a Fermi surface large enough that two points on it can differ by more than half a reciprocal-lattice vector: $2k_F\gtrsim G/2$ in the simplest picture. For a small Fermi pocket (low-density semimetals, doped SrTiO3) umklapp is absent and a $T^2$ term must come from elsewhere.
- **Multiband (Baber) scattering** between light and heavy carriers: momentum is transferred from the light band, which carries the current, to the heavy band, which relaxes it on impurities. This is the classic mechanism in transition metals ($s$ and $d$ electrons).
- **Non-parabolicity plus impurities**: on a lattice, current is not proportional to momentum, so normal collisions change $\mathbf J$ even without umklapp. In compensated metals ($n_e = n_h$) normal collisions alone also give a $T^2$ term.

The resistivity is then $\rho = \rho_0 + AT^2$ with $A\propto\Gamma/T^2\propto|W|^2N^3$ times a "momentum-relaxing" fraction. In strongly correlated metals (Sr2RuO4, heavy fermions, the kagome metals far from quantum criticality) $T^2$ holds below a coherence temperature $T_{\rm FL}$ that can be well below 1 K, and $A$ is enhanced together with $\gamma^2$ (Kadowaki-Woods).

!!! warning "Common mistake"
    Fitting $\rho = \rho_0 + AT^n$ over a decade above $T_{\rm FL}$ and calling $n<2$ "non-Fermi-liquid" is a classic error. Phonons ($T^5\to T$), crossover from coherent to incoherent transport, and the logarithmic 2D correction all bend the curve. A non-Fermi-liquid claim needs $n\neq 2$ persisting to the lowest temperatures together with corresponding thermodynamics ($C/T$ diverging) or spectroscopy.

## 05.5 Microscopic theory: the second-order self-energy

Landau theory is phenomenological. To compute $Z$, $m^*$ and $\Gamma$ for a model, we need the self-energy. For the Hubbard model $H = \sum_{\mathbf k\sigma}\xi_{\mathbf k}c^\dagger c + U\sum_i n_{i\uparrow}n_{i\downarrow}$ ([Chapter 6](ch06-hubbard-model.md)), first order in $U$ is the Hartree shift $Un_{-\sigma}$, which only moves $\mu$. The first non-trivial term is second order.

### The diagram

The second-order self-energy is the bubble of an opposite-spin particle-hole pair attached to the propagating electron. In Matsubara form ([Chapter 3](ch03-greens-functions.md)),

$$
\Sigma^{(2)}_\sigma(\mathbf k, i\omega_n) = -U^2\,\frac{T}{N}\sum_{\mathbf q,\nu_m}G^0_\sigma(\mathbf k - \mathbf q, i\omega_n - i\nu_m)\,\chi^0_{-\sigma}(\mathbf q, i\nu_m),
\tag{5.14}
$$

with $\chi^0$ the Lindhard function of Eq. (4.10) (with the sign convention $\chi^0\geq 0$, so the overall sign is negative). Performing the Matsubara sums and continuing $i\omega_n\to\omega + i0^+$ gives the spectral form

$$
\Sigma^{(2)}(\mathbf k,\omega) = \frac{U^2}{N^2}\sum_{\mathbf p,\mathbf q}
\frac{(1 - f_{\mathbf k - \mathbf q})(1 - f_{\mathbf p + \mathbf q})f_{\mathbf p} + f_{\mathbf k - \mathbf q}f_{\mathbf p + \mathbf q}(1 - f_{\mathbf p})}
{\omega + i0^+ - \xi_{\mathbf k - \mathbf q} - \xi_{\mathbf p + \mathbf q} + \xi_{\mathbf p}},
\tag{5.15}
$$

with $f_{\mathbf p} = f(\xi_{\mathbf p})$. The numerator is exactly the golden-rule weight of Eq. (5.9): electron $\mathbf k$ goes to $\mathbf k - \mathbf q$ and lifts an opposite-spin electron from $\mathbf p$ to $\mathbf p + \mathbf q$ (or the time-reversed hole process). Hence

$$
\mathrm{Im}\,\Sigma^{(2)}(\mathbf k,\omega) = -\frac{\pi U^2}{N^2}\sum_{\mathbf p,\mathbf q}\big[\ldots\big]\,\delta(\omega - \xi_{\mathbf k - \mathbf q} - \xi_{\mathbf p + \mathbf q} + \xi_{\mathbf p})\le0,
\tag{5.16}
$$

which is manifestly non-positive. Near $\omega = 0$ the phase-space argument of Section 05.3 applies and $\mathrm{Im}\,\Sigma^{(2)}\approx-b_{\mathbf k}\omega^2$.

### A sum rule

Integrate Eq. (5.16) over $\omega$: the delta function disappears, and

$$
-\frac1\pi\int d\omega\,\mathrm{Im}\,\Sigma^{(2)}(\mathbf k,\omega) = \frac{U^2}{N^2}\sum_{\mathbf p,\mathbf q}\Big[(1 - f_{\mathbf k - \mathbf q})(1 - f_{\mathbf p + \mathbf q})f_{\mathbf p} + f_{\mathbf k - \mathbf q}f_{\mathbf p + \mathbf q}(1 - f_{\mathbf p})\Big].
$$

Define $c(\mathbf q) = \frac1N\sum_{\mathbf p}f_{\mathbf p}(1 - f_{\mathbf p + \mathbf q})$. The second bracket, after $\mathbf p\to\mathbf p - \mathbf q$, gives $c(-\mathbf q)$, equal to $c(\mathbf q)$ for an inversion-symmetric band. Then $(1 - f_{\mathbf k - \mathbf q}) + f_{\mathbf k - \mathbf q} = 1$ and

$$
-\frac1\pi\int d\omega\,\mathrm{Im}\,\Sigma^{(2)}(\mathbf k,\omega) = \frac{U^2}{N}\sum_{\mathbf q}c(\mathbf q) = U^2\,n_\sigma(1 - n_\sigma),
\tag{5.17}
$$

independent of $\mathbf k$. This is the second-order piece of the exact high-frequency expansion $\Sigma(\omega)\to Un_{-\sigma} + U^2n_{-\sigma}(1 - n_{-\sigma})/\omega$, and it is the strongest test of a numerical implementation: the lab checks it at every $\mathbf k$ to six digits.

### Quasiparticle residue and mass

Expanding near the Fermi surface, $G^{-1}\approx\omega(1 - \partial_\omega\mathrm{Re}\Sigma) - \xi_{\mathbf k}(1 + \partial_\xi\mathrm{Re}\Sigma) - i\,\mathrm{Im}\Sigma$, gives a pole with

$$
Z_{\mathbf k} = \Big(1 - \frac{\partial\,\mathrm{Re}\,\Sigma(\mathbf k,\omega)}{\partial\omega}\Big|_{\omega = 0}\Big)^{-1},\qquad
\frac{m^*}{m_b} = \frac{1 - \partial_\omega\mathrm{Re}\Sigma}{1 + \partial_{\xi}\mathrm{Re}\Sigma},\qquad
\Gamma^*_{\mathbf k} = -Z_{\mathbf k}\,\mathrm{Im}\,\Sigma(\mathbf k,\omega).
\tag{5.18}
$$

where $m_b$ is the band mass. Since $\mathrm{Re}\,\Sigma$ follows from $\mathrm{Im}\,\Sigma$ by Kramers-Kronig ([Chapter 4](ch04-linear-response.md)), $\partial_\omega\mathrm{Re}\Sigma(0) = \frac1\pi\int d\omega'\,\mathrm{Im}\Sigma(\omega')/\omega'^2<0$, so $Z<1$ always: spectral weight moves from the quasiparticle pole into the incoherent tails, which carry total weight $1 - Z$.

A cheap alternative uses the lowest Matsubara frequency: $Z\approx[1 - \mathrm{Im}\,\Sigma(i\omega_0)/\omega_0]^{-1}$ with $\omega_0 = \pi T$. It is accurate when $\pi T$ is small compared to the scale on which $\Sigma$ varies, and it is what quantum Monte Carlo and DMFT practitioners usually quote ([Chapter 11](ch11-quantum-monte-carlo.md), [Chapter 14](ch14-dmft.md)).

### Multiband form

For a multi-orbital (or multi-sublattice) model with on-site $U$ on every site, the second-order self-energy is a matrix in the orbital index. In real space it is simplest: with the local Green's functions $G_{ab}(\mathbf R,\tau)$,

$$
\Sigma^{(2)}_{ab}(\mathbf R,\tau) = -U^2\,G_{ab}(\mathbf R,\tau)\,G_{ab}(\mathbf R,\tau)\,G_{ba}(-\mathbf R,-\tau),
\tag{5.19}
$$

where $(\mathbf R, a)$ and $(\mathbf 0, b)$ label the two sites (opposite spins on each line). This is the form the lab uses, on the real-frequency axis: the three products become a double convolution in frequency, done with fast Fourier transforms, and a single FFT over $\mathbf R$ brings $\Sigma_{ab}(\mathbf R)$ back to $\Sigma_{ab}(\mathbf k)$. The band-projected self-energy on band $n$ is $\Sigma_{nn}(\mathbf k) = \sum_{ab}u^*_{an}(\mathbf k)\Sigma_{ab}(\mathbf k)u_{bn}(\mathbf k)$. Its local part $\Sigma_{aa}(\mathbf R = 0)$ obeys the sum rule (5.17) sublattice by sublattice, and the off-diagonal local elements have zero integrated weight.

## 05.6 The Luttinger theorem

**Statement.** For an interacting system of fermions that is adiabatically connected to the non-interacting one (no broken symmetry, no topological order), the volume enclosed by the Fermi surface — defined as the locus where $G(\mathbf k,0)$ changes sign — counts the particles:

$$
2\sum_n\frac{\mathrm{Vol}\big(\{\mathbf k: G_n(\mathbf k,\omega = 0)>0\}\big)}{\mathrm{Vol(BZ)}} = n_{\rm cell}\pmod 2,
\tag{5.20}
$$

where $n_{\rm cell}$ is the electron number per unit cell and the factor 2 counts spin. Interactions may *deform* the Fermi surface, but they cannot change its volume.

**Outline of the Luttinger-Ward proof.** Write $n = \sum_{\mathbf k}\int\frac{d\omega}{2\pi i}e^{i\omega0^+}G(\mathbf k,i\omega)\cdot(\ldots)$ and use $G = \partial_{\omega}\ln G^{-1} + G\,\partial_\omega\Sigma$. The first term integrates to the number of $\mathbf k$ with $G^{-1}(\mathbf k,0)<0$, i.e. the Fermi volume. The second, $I_L = \sum_{\mathbf k}\int d\omega\,G\,\partial_\omega\Sigma$, vanishes because $\Sigma = \delta\Phi/\delta G$ derives from the Luttinger-Ward functional $\Phi[G]$, which is invariant under a shift of all frequency arguments. The argument is perturbative in that it needs $\Phi$ to exist; it fails, for instance, in a Mott insulator, where $G(\mathbf k,0)$ changes sign through *zeros* rather than poles (a "Luttinger surface"), and the naive count can be violated.

**Oshikawa's topological argument.** Oshikawa (2000) gave a non-perturbative derivation: thread one flux quantum through a torus and compare the momentum change computed (a) exactly, from the filling, and (b) in the Fermi-liquid description, from the Fermi volume. Consistency demands Eq. (5.20) *unless* the system has additional low-energy topological sectors. This opens the door to the **fractionalised Fermi liquid** (FL*), a metal with a "small" Fermi surface plus a spin liquid (Senthil, Sachdev and Vojta 2003), relevant to heavy-fermion and cuprate physics ([Chapter 27](ch27-heavy-fermions.md), [Chapter 28](ch28-cuprates-nickelates.md)).

### Multiband count for kagome

The kagome lattice has three sites per cell and three bands per spin: a lower dispersive band holding one electron per spin per cell, an upper dispersive band touching it at the Dirac points $K$, and the flat band. Equation (5.20) per spin reads

$$
\sum_{n = 1}^{3}\frac{\mathrm{Vol}(\mathrm{FS}_n)}{\mathrm{Vol(BZ)}} = 3\,n_{\sigma}^{\rm site}\pmod 1 .
\tag{5.21}
$$

At the upper van Hove filling, $n_\sigma^{\rm site} = 5/12$: band 1 is full, and band 2 must be exactly one quarter occupied. Indeed, its Fermi surface at $E = 0$ is the hexagon joining the six $M$ points; the occupied region lies *outside* it (near the $K$ points, where band 2 starts at $-t$), and the six corner triangles have area $1/4$ of the Brillouin zone (Problem 5.8). For the lab's filling, $\mu = -0.25t$, a $240\times240$ grid gives band occupations $1.0000$, $0.1164$, $0$, total $1.1164 = 3\times0.3721$, and the lab's interacting calculation finds $n_\sigma^{\rm site} = 0.3724$ (the difference comes from the broadening and the coarser grid). At second order in $U$ with a local Hartree shift absorbed in $\mu$, the Fermi surface deforms slightly through $\mathrm{Re}\,\Sigma(\mathbf k, 0)$ but its volume stays fixed: checking this numerically is one of the "try this" exercises.

!!! example "Kagome check"
    Flat bands challenge the theorem's usefulness rather than its validity. If $\mu$ lies in the flat band, the "Fermi surface" is the whole Brillouin zone at a single energy; any interaction splits the degeneracy and the outcome is decided by the interaction itself — often a ferromagnet ([Chapter 9](ch09-mean-field.md), Mielke-Tasaki) or a Wigner-crystal-like state. Luttinger's theorem then applies to the *ordered* state's reconstructed bands.

## 05.7 Breakdown I: one dimension and the Luttinger liquid

In 1D the Fermi "surface" is two points, $\pm k_F$. Two things go wrong for Landau theory.

1. **Phase space.** A particle-hole pair with small momentum $q$ near the right Fermi point has energy $\omega = v_Fq$ *exactly* (for a linear dispersion), independent of where in the Fermi sea it was made. Particle-hole pairs therefore behave like well-defined bosons with dispersion $\omega = v_F|q|$.
2. **Divergent vertex.** The second-order self-energy of a 1D metal has $\mathrm{Im}\,\Sigma\propto|\omega|$ (not $\omega^2$) and $\mathrm{Re}\,\Sigma\propto\omega\ln|\omega|$, so $Z\to0$ logarithmically — perturbation theory signals the destruction of the quasiparticle.

### Bosonisation in outline

Linearise the dispersion near $\pm k_F$ into right ($r = +$) and left ($r = -$) movers, and define the density operators $\rho_r(q) = \sum_kc^\dagger_{r,k+q}c_{r,k}$. Because the linearised Fermi sea is infinitely deep, these obey the anomalous commutator (Kac-Moody algebra)

$$
\big[\rho_r(-q),\rho_{r'}(q')\big] = \delta_{rr'}\delta_{qq'}\,\frac{rqL}{2\pi},
\tag{5.22}
$$

so the $\rho_r(q)$ are (rescaled) boson operators. The kinetic energy itself is quadratic in densities, $H_0 = \frac{\pi v_F}{L}\sum_{r,q\neq0}\rho_r(q)\rho_r(-q)$, and so is any density-density interaction. Introducing fields $\phi(x)$ and $\theta(x)$ with $\partial_x\phi = -\pi(\rho_+ + \rho_-)$ and $\partial_x\theta = \pi(\rho_+ - \rho_-)$, a spinless interacting 1D metal at low energies becomes the **Luttinger liquid**

$$
H = \frac{v}{2\pi}\int dx\,\Big[K(\partial_x\theta)^2 + \frac1K(\partial_x\phi)^2\Big],
\tag{5.23}
$$

a free boson with velocity $v$ and Luttinger parameter $K$ ($K = 1$ free, $K<1$ repulsive). The fermion operator is a vertex operator, $\psi_r\sim e^{i(r\phi - \theta)}$; correlation functions of exponentials of a free boson are power laws with $K$-dependent exponents. The occupation number has no jump at $k_F$:

$$
n(k)\approx\frac12 - c\,\mathrm{sign}(k - k_F)\,|k - k_F|^{\alpha},\qquad
\alpha = \frac{(K - 1)^2}{2K}\quad(\text{spinless}),
\tag{5.24}
$$

and the tunnelling DOS vanishes as $N(\omega)\propto|\omega|^\alpha$. There is no quasiparticle pole: $Z = 0$.

### Spin-charge separation

With spin, one bosonises each spin species and rotates to charge and spin fields, $\phi_{\rho,\sigma} = (\phi_\uparrow\pm\phi_\downarrow)/\sqrt2$. The Hamiltonian separates,

$$
H = H_\rho[\phi_\rho,\theta_\rho; v_\rho, K_\rho] + H_\sigma[\phi_\sigma,\theta_\sigma; v_\sigma, K_\sigma],
\tag{5.25}
$$

up to a marginally irrelevant backscattering term in the spin sector (for repulsion). Spin-rotation symmetry fixes $K_\sigma = 1$, and for the spinful case $\alpha = (K_\rho + K_\rho^{-1} - 2)/4$. An injected electron fractionalises into a **holon** moving at $v_\rho$ and a **spinon** moving at $v_\sigma<v_\rho$: the electron spectral function has two edges (or a power-law peak and an edge) instead of a single quasiparticle pole. For the 1D Hubbard model, $K_\rho$ decreases from 1 at $U = 0$ to $1/2$ as $U\to\infty$ and also as $n\to1$, where the chain becomes a Mott insulator with only the spin sector gapless (Schulz 1990).

**Experiments.** Angle-resolved photoemission on the chain cuprate SrCuO2 showed separate spinon and holon dispersions (Kim et al. 1996), and transport into carbon nanotubes showed power-law tunnelling conductance $G\propto T^\alpha$ (Bockrath et al. 1999). Higher-dimensional extensions ("sliding Luttinger liquids", coupled chains) remain a research topic; weak interchain hopping generally restores a Fermi liquid or produces an ordered state at low enough $T$.

## 05.8 Breakdown II: the marginal Fermi liquid

The normal state of optimally doped cuprates shows $\rho\propto T$ from a few kelvin up to hundreds of kelvin, an optical scattering rate linear in $\omega$, and photoemission linewidths linear in $\max(\omega,T)$. Varma, Littlewood, Schmitt-Rink, Abrahams and Ruckenstein (1989) proposed that a bosonic fluctuation spectrum with $\mathrm{Im}\,P(\mathbf q,\omega)\propto-N(0)\,\omega/T$ for $|\omega|<T$ and $-N(0)\,\mathrm{sign}\,\omega$ for $|\omega|>T$, *independent of $\mathbf q$*, couples to electrons. Inserting it into the one-loop self-energy gives

$$
\Sigma_{\rm MFL}(\omega) = \lambda\Big[\omega\ln\frac{x}{\omega_c} - i\frac{\pi}{2}x\Big],\qquad x = \max(|\omega|, T).
\tag{5.26}
$$

Consequences:

- $\partial_\omega\mathrm{Re}\,\Sigma\approx\lambda\ln(|\omega|/\omega_c)\to-\infty$, so $Z\approx[1 + \lambda\ln(\omega_c/|\omega|)]^{-1}\to0$ logarithmically: the quasiparticle is *marginally* defined, $\Gamma/\omega\sim\pi\lambda/2[\ln]^{-1}$.
- $\mathrm{Im}\,\Sigma\propto T$ at $\omega = 0$, so the transport rate is linear in $T$ (no momentum dependence means no need for special umklapp kinematics; all scattering relaxes current).
- The specific heat acquires $C/T\propto\ln(1/T)$.

The MFL is a phenomenology: the origin of the scale-invariant $\omega/T$ fluctuation spectrum is what any microscopic theory must explain. It sets a target for [Chapter 33](ch33-transport-strange-metals.md) on strange metals.

## 05.9 Breakdown III: metallic quantum critical points and Hertz-Millis theory

When a continuous magnetic transition is tuned to $T = 0$ by pressure, doping or field, the order-parameter fluctuations become soft at all scales and scatter electrons strongly. In the **Hertz-Millis** approach one integrates out the fermions to get an action for the order parameter $\phi$ alone,

$$
S[\phi] = \sum_{\mathbf q,\nu_n}\Big(r + q^2 + \frac{|\nu_n|}{\Gamma_{\mathbf q}}\Big)|\phi_{\mathbf q,\nu_n}|^2 + u\int\phi^4,
\tag{5.27}
$$

where the $|\nu_n|$ term is **Landau damping** from decay into particle-hole pairs (the imaginary part of the Lindhard function at small $\nu$). For an antiferromagnet with ordering vector $\mathbf Q$ connecting points on the Fermi surface, $\Gamma_{\mathbf q}$ is constant: dynamical exponent $z = 2$. For a ferromagnet, $\Gamma_{\mathbf q}\propto q$: $z = 3$. Time counts as $z$ extra dimensions, so the effective dimension is $d + z$. Since the $\phi^4$ theory has upper critical dimension 4, Hertz-Millis predicts mean-field-like critical behaviour for $d + z>4$: 3D AFM, 3D FM and 2D FM, with 2D AFM marginal.

Simple scaling (Problem 5.9) gives the thermodynamics; the free energy density scales as $f\sim T^{(d+z)/z}$, so $C/T\sim T^{(d - z)/z}$. Millis (1993) worked out the crossover phase diagram, and the commonly quoted predictions are:

| Case | $C/T$ | $\rho - \rho_0$ |
|---|---|---|
| 3D AFM, $z = 2$ | $\gamma_0 - a\sqrt T$ | $T^{3/2}$ |
| 2D AFM, $z = 2$ | $\ln(1/T)$ | $T$ |
| 3D FM, $z = 3$ | $\ln(1/T)$ | $T^{5/3}$ |
| 2D FM, $z = 3$ | $T^{-1/3}$ | $T^{4/3}$ |

(resistivity exponents assume enough disorder to short-circuit the "cold" parts of the Fermi surface; see the review by Löhneysen, Rosch, Vojta and Wölfle 2007).

**Where Hertz-Millis fails.** (i) In 2D the fermions cannot be integrated out safely: the Fermi surface itself is strongly renormalised at "hot spots" or everywhere, and controlled theories are a frontier. (ii) In some heavy-fermion compounds the Kondo screening itself is destroyed at the QCP ("local quantum criticality"), with a jump in the Fermi volume — beyond any order-parameter-only theory ([Chapter 27](ch27-heavy-fermions.md)).

## 05.10 Non-Fermi-liquid materials

- **YbRh2Si2.** A field-tuned AFM QCP with $\rho\propto T$ and $C/T\propto\ln(1/T)$ over a wide range, and evidence for a change of Fermi-surface volume across the QCP (Custers et al. 2003; see also Stewart 2001 for a survey of NFL f-electron systems).
- **MnSi under pressure.** The helimagnetic transition of this metallic magnet is suppressed by pressure, and beyond it the resistivity follows $T^{3/2}$ over a wide pressure range rather than $T^2$ (Pfleiderer, Julian and Lonzarich 2001) — a non-Fermi-liquid *phase*, not just a point, not explained by Hertz-Millis.
- **Cuprates and nickelates.** The strange-metal $\rho\propto T$ near optimal doping ([Chapter 28](ch28-cuprates-nickelates.md), [Chapter 33](ch33-transport-strange-metals.md)).
- **Sr2RuO4** is the counter-example: a clean multiband Fermi liquid with $\rho\propto T^2$ below a few tens of kelvin and quantum oscillations on all three Fermi-surface sheets with substantial, sheet-dependent mass enhancements (Mackenzie and Maeno 2003), the benchmark for theories of Hund's metals ([Chapter 26](ch26-hunds-metals.md)).
- **Kagome metals.** Flat bands and van Hove points near $E_F$ make kagome metals natural candidates for non-Fermi-liquid behaviour. A linear-in-$T$ resistivity and logarithmic specific heat tuned by flat-band proximity were reported in Ni3In (Ye et al., Nature Physics, 2024). Whether such observations reflect quantum criticality, flat-band "local moment" physics or something else is open ([Chapter 29](ch29-kagome-metals.md)).

## 05.11 Worked examples

**Example 1 — Reading Landau parameters off measurements.** Suppose a metal has $\gamma/\gamma_{\rm band} = 3$ and $\chi/\chi_{\rm band} = 6$ (Pauli susceptibility from the band DOS). Then $m^*/m_b = 3$, and from Eq. (5.7) $1/(1 + F_0^a) = 6/3 = 2$, so $F^a_0 = -1/2$ and $R_W = 2$. The magnetic enhancement is moderate; the mass enhancement is the dominant correlation effect. A value $R_W\approx 2$ is typical of Kondo-lattice heavy fermions.

**Example 2 — Weak-coupling numbers from the lab.** At $U = 2t$ and $n = 0.617$ on the square lattice, $Z = 0.949$ on the diagonal Fermi point and $0.949$ on the axis Fermi point, with a total variation $0.9486$–$0.9493$ around the Fermi surface. Since at second order $Z\approx1 + \partial_\omega\mathrm{Re}\,\Sigma$, the deviation $1 - Z\approx0.051$ should scale as $U^2$: at $U = t$ expect $1 - Z\approx0.013$. Far from half filling and van Hove points the self-energy is nearly local, so $m^*/m_b\approx1/Z\approx1.05$. The near-isotropy is a warning for model builders: momentum-dependent mass renormalisation needs proximity to an instability (nesting, vHs), which second-order theory captures only partially.

**Example 3 — The $\omega^2$ coefficient from the DOS.** Using the constant-DOS formula $b = (\pi/2)U^2\rho_0^3$ at $U = 2t$ and $\rho_0 = 0.1432/t$ gives $b = 0.0185/t$, and then the lifetime of a quasiparticle at $\omega = 0.1t$ (in units where $t = 0.5$ eV, $\omega = 50$ meV) is $\tau = 1/(2Z b\omega^2)\approx 1/(2\times0.95\times0.0185\times0.01)\,t^{-1}\approx2800/t$, about 3.7 ps for $t = 0.5$ eV. Weakly correlated metals have long-lived quasiparticles, and the lifetime at the Fermi level is set by impurities, not interactions.

## Lab 05 — Second-order self-energy of the square and kagome Hubbard models

Run from the repository root:

```bash
python3 code/labs/ch05_fermi_liquid.py
```

Runtime is 10–25 s. The script computes $\Sigma^{(2)}(\mathbf k,\omega)$ of Eq. (5.15) on the real frequency axis at $T = 0$, $U = 2t$, for every $\mathbf k$ of the grid, by the real-space method of Eq. (5.19):

1. Each delta function in the non-interacting spectral functions $A^>(\mathbf k,\nu)$, $A^<(\mathbf k,\nu)$ is replaced by a normalised Gaussian of width $0.05t$ on a frequency grid of spacing $0.02t$.
2. An inverse FFT over $\mathbf k$ gives $A^{\gtrless}(\mathbf R,\nu)$; the triple product of Eq. (5.19) becomes a double convolution in frequency, done by FFT.
3. A forward FFT over $\mathbf R$ gives $\mathrm{Im}\,\Sigma(\mathbf k,\omega)$; $\mathrm{Re}\,\Sigma$ follows by Kramers-Kronig.
4. $Z$ is extracted in two ways: from $\partial_\omega\mathrm{Re}\,\Sigma$ at $\omega = 0$ and from the lowest Matsubara frequency $\omega_0 = \pi\times0.02t$ (obtained from the spectral representation).
5. For kagome, the same is done with $3\times3$ sublattice matrices in the periodic gauge; the self-energy is projected on the band that crosses $E_F$.

**Square lattice ($L = 96$, $\mu = -t$, $n = 0.617$).** Selected output:

```text
max Im Sigma over all k, w = -1.00e-04  (must be <= 0 up to round-off)
moment -(1/pi) int Im Sigma dw: local = 0.853288, over all k: min 0.853288 max 0.853288;  exact U^2 n(1-n) = 0.853288
diagonal k_F: k = (1.309, 1.309), xi_k = -0.0353
   Im Sigma = a - b w^2 + c w^3 fit on |w|<0.3:  a = -2.77e-04, b = 0.0273, c = -0.0042, R^2 = 0.99748
   dRe Sigma/dw = -0.0538  ->  Z = 0.9489;  Matsubara (w0 = pi*0.02) Z = 0.9467
axis k_F: k = (2.094, 0.000), xi_k = -0.0000
   Im Sigma = a - b w^2 + c w^3 fit on |w|<0.3:  a = -2.62e-04, b = 0.0256, c = -0.0026, R^2 = 0.99694
   dRe Sigma/dw = -0.0534  ->  Z = 0.9493;  Matsubara (w0 = pi*0.02) Z = 0.9470
local Sigma: b_loc = 0.0181;  constant-DOS formula (pi/2) U^2 rho0^3 = 0.0185  (rho0 = 0.1432)
   Im Sigma(2w)/Im Sigma(w) at w = 0.1: 3.612  (4 for pure w^2)
Z on the Fermi surface (160 k points): min 0.9486, max 0.9493
```

The sum rule (5.17) holds at every $\mathbf k$ to six digits. The residual $a\approx-3\times10^{-4}$ is the Gaussian broadening (a finite "impurity" width), $10^{-2}$ of $b\omega^2$ at $\omega = 0.3t$. The ratio $\mathrm{Im}\,\Sigma(2\omega)/\mathrm{Im}\,\Sigma(\omega)$ (offset removed) is $3.61$ at both $\omega = 0.1t$ and $0.2t$, close to the value 4 of a pure $\omega^2$ law; the 10% deficit is at the level of the expected 2D logarithmic correction and of the finite resolution, which we do not attempt to separate here.

![Second-order self-energy, square lattice](../figures/ch05/sigma2_square.png)

*Figure 5.1 — Square-lattice Hubbard model at $U = 2t$, $n = 0.617$, second order. Top left: $\mathrm{Im}\,\Sigma$ (solid) and $\mathrm{Re}\,\Sigma - \mathrm{Re}\,\Sigma(0)$ (dashed) at two Fermi points. Top right: $-\mathrm{Im}\,\Sigma$ against $\mathrm{sign}(\omega)\,\omega^2$ — a straight "V" is the Fermi-liquid law. Bottom left: $Z$ around the Fermi surface. Bottom right: spectral function at $k_F$ on a log scale, a quasiparticle peak of weight $Z = 0.949$ on top of incoherent tails.*

**Kagome ($L = 60$, $\mu = -0.25t$, $n_\sigma = 0.372$ per site).** Output:

```text
exact diagonal U^2 n_a(1-n_a) = [0.93488 0.93488 0.93488]
check passed: kagome moment sum rule (diagonal U^2 n_a(1-n_a), off-diagonal 0)
kagome band-projected Im Sigma, single k_F point: a = -4.64e-04, b = 0.0400, c = -0.0302, R^2 = 0.99699
kagome band-projected Im Sigma, FS average      : a = -4.11e-04, b = 0.0365, c = -0.0334, R^2 = 0.99653
Z on the kagome Fermi surface (204 points): min 0.9708, max 0.9740
correlation between Z(k_F) and sublattice purity max_a |u_a|^2: -0.952
```

![Second-order self-energy, kagome](../figures/ch05/sigma2_kagome.png)

*Figure 5.2 — Kagome Hubbard model at $U = 2t$, $\mu = -0.25t$. Left: bands and chemical potential. Middle: band-projected $\mathrm{Im}\,\Sigma_{nn}$ at one Fermi point and averaged over the Fermi surface, and $\mathrm{Re}\,\Sigma$. Right: $Z(\mathbf k_F)$ against the sublattice purity $\max_a|u_a(\mathbf k_F)|^2$ of the Fermi-surface state.*

Two points to notice. First, the Fermi-surface states near the $M$ points (close to the p-type van Hove point, Section 04.5) are almost sublattice-pure (purity up to 0.9), while those near the Dirac points are mixed (purity 0.5). $Z$ is lower on the sublattice-pure part: correlation coefficient $-0.95$. Since purity and proximity to the van Hove point are correlated along this Fermi surface, the figure alone does not tell which one controls $Z$; Try-this 2 below separates them. Second, the anisotropy of $Z$ is small (0.971–0.974) at this weak coupling, but the *matrix* structure matters: the kagome sum rule is diagonal in sublattice, while the band-projected $\Sigma_{nn}$ inherits momentum dependence from the eigenvectors.

Checks asserted: $\mathrm{Im}\,\Sigma\le0$ at every $\mathbf k$ and $\omega$ (the printed maximum, $-1.0\times10^{-4}$, is strictly negative); the moment sum rule to relative accuracy $10^{-3}$ at every $\mathbf k$ (square) and for each sublattice (kagome), with off-diagonal local moments zero; $\omega^2$ fits with $R^2>0.99$ and an offset $a$ small compared with $b\omega^2$ at the window edge; $0<Z<1$ with the Kramers-Kronig and Matsubara estimates within 0.03 of each other; the local $\omega^2$ coefficient within 15% of $(\pi/2)U^2\rho_0^3$ (it agrees to 2%).

!!! tip "Try this"
    1. Move the square lattice towards half filling ($\mu\to0$). Watch $Z$ become anisotropic (lower at the antinodal points $(\pi,0)$, near the van Hove singularity) and $\mathrm{Im}\,\Sigma$ develop a $|\omega|$-like cusp at $(\pi,0)$: the precursor of the breakdown of second-order perturbation theory near nesting.
    2. On kagome, compare $\mu = -0.25t$ with $\mu = -0.6t$ (closer to the Dirac point). Plot $Z$ against both sublattice purity and $|\xi_{\mathbf k}|$-distance to the van Hove energy to separate the two effects.
    3. Check the Luttinger theorem at second order: compute $\mathrm{Re}\,\Sigma(\mathbf k,0)$ over the Brillouin zone, find the interacting Fermi surface $\xi_{\mathbf k} + \mathrm{Re}\,\Sigma(\mathbf k,0) = 0$ (with the chemical potential adjusted to keep $n$ fixed), and compare its area with the non-interacting one.

## Quiz

**Q1 (single answer).** The Landau quasiparticle concept is controlled at low energy because

- **A.** the interaction is weak.
- **B.** the decay rate vanishes faster than the excitation energy, $\Gamma\propto\xi^2$.
- **C.** the Fermi surface is spherical.
- **D.** the quasiparticle residue is close to one.

??? success "Answer and line-by-line reasoning"
    **B.** The interaction need not be weak (${}^3$He, heavy fermions), the Fermi surface can have any shape, and $Z$ can be small (heavy fermions have $Z\ll1$). What makes the theory asymptotically exact is $\Gamma/\xi\to0$ as $\xi\to0$, a consequence of Pauli blocking of phase space (Section 05.3).

**Q2 (multiple answers).** Which quantities are enhanced by a large effective mass $m^*$ at fixed Landau parameters $F^s_0$, $F^a_0$?

- **A.** The linear specific-heat coefficient $\gamma$.
- **B.** The spin susceptibility $\chi$.
- **C.** The Wilson ratio $R_W$.
- **D.** The compressibility $\partial n/\partial\mu$.

??? success "Answer and line-by-line reasoning"
    **A, B and D.** $\gamma\propto N(0)\propto m^*$ (Eq. (5.4)); $\chi$ and $\partial n/\partial\mu$ are $N(0)$ divided by $1 + F_0^{a,s}$ (Eq. (5.7)). $R_W = 1/(1 + F^a_0)$ is independent of $m^*$ (Eq. (5.8)).

**Q3 (single answer).** In a Galilean-invariant Fermi liquid with $F^s_1 = 6$, the effective mass is

- **A.** $m^* = 7m$.
- **B.** $m^* = 3m$.
- **C.** $m^* = 2m$.
- **D.** $m^* = m$.

??? success "Answer and line-by-line reasoning"
    **B.** $m^*/m = 1 + F^s_1/3 = 1 + 2 = 3$ by Eq. (5.6). Choice A forgets the factor $1/3$ from the angular average of $\cos\theta P_1(\cos\theta)$.

**Q4 (multiple answers).** A metal with a single small, nearly spherical Fermi pocket at the zone centre, far smaller than the Brillouin zone, is clean and Galilean-like. Which mechanisms can give a $T^2$ resistivity?

- **A.** Normal electron-electron scattering within the pocket.
- **B.** Umklapp scattering within the pocket.
- **C.** Scattering between this pocket and a second, heavier band.
- **D.** Electron-electron scattering combined with impurity scattering and a non-parabolic dispersion.

??? success "Answer and line-by-line reasoning"
    **C and D.** A conserves the current of a parabolic band. B is kinematically impossible for a small pocket (no two states differ by about half a reciprocal lattice vector). C is Baber scattering. D: when current is not proportional to momentum, normal collisions change it and impurities finish the relaxation.

**Q5 (single answer).** The Fermi-liquid single-particle scattering rate as a function of energy and temperature is proportional to

- **A.** $\omega^2 + T^2$.
- **B.** $\omega^2 + (\pi T)^2$.
- **C.** $\omega^2 + (2\pi T)^2$.
- **D.** $\max(\omega, T)^2$.

??? success "Answer and line-by-line reasoning"
    **B.** Eq. (5.12). The combination $(2\pi T)^2$ appears in the *optical* scattering rate, which convolves two single-particle rates; D is only the scaling, not the form.

**Q6 (multiple answers).** For the second-order Hubbard self-energy $\Sigma^{(2)}(\mathbf k,\omega)$:

- **A.** $\mathrm{Im}\,\Sigma^{(2)}\le0$ for all $\mathbf k$ and $\omega$.
- **B.** $-\frac1\pi\int\mathrm{Im}\,\Sigma^{(2)}d\omega = U^2n_\sigma(1 - n_\sigma)$ for every $\mathbf k$.
- **C.** $\mathrm{Im}\,\Sigma^{(2)}(\mathbf k,\omega)$ is independent of $\mathbf k$.
- **D.** At large $|\omega|$, $\Sigma^{(2)}\approx U^2n_\sigma(1 - n_\sigma)/\omega$.

??? success "Answer and line-by-line reasoning"
    **A, B and D.** A: Eq. (5.16) is a sum of positive weights times $-\pi\delta$. B: Eq. (5.17); the lab checks it. C: false; only the integral is $\mathbf k$-independent, while the shape varies (e.g. near nesting). D: at large $\omega$ expand the denominator of Eq. (5.15), $1/(\omega - \ldots)\approx1/\omega$, and the numerator sums to the moment.

**Q7 (single answer).** The lab finds, at $U = 2t$, $\partial_\omega\mathrm{Re}\,\Sigma = -0.0538$ at a Fermi point. The quasiparticle residue there is

- **A.** 0.946.
- **B.** 0.949.
- **C.** 1.054.
- **D.** 0.054.

??? success "Answer and line-by-line reasoning"
    **B.** $Z = 1/(1 + 0.0538) = 0.9489$. A is the linearised $1 - 0.0538$; C is $1/Z$, the mass enhancement for a local self-energy.

**Q8 (multiple answers).** Which statements about the Luttinger theorem are correct?

- **A.** It fixes the volume of the Fermi surface, not its shape.
- **B.** In a multiband system, it constrains the sum of the band Fermi volumes.
- **C.** It can be violated by a fractionalised Fermi liquid (FL*).
- **D.** It forbids $Z<1$.

??? success "Answer and line-by-line reasoning"
    **A, B and C.** A and B are the content of Eq. (5.20). C: Oshikawa's flux-threading argument allows a small Fermi surface when topologically ordered sectors absorb the momentum. D is unrelated: $Z$ is the weight of the pole, not the location of the Fermi surface.

**Q9 (single answer).** In a spinful Luttinger liquid with $K_\rho = 1/2$ and $K_\sigma = 1$, the momentum distribution near $k_F$ behaves as

- **A.** a step of height $Z = 1/2$.
- **B.** $|k - k_F|^{1/8}$ singularity with no jump.
- **C.** $|k - k_F|^{1/2}$ singularity with no jump.
- **D.** a smooth Fermi function at an effective temperature.

??? success "Answer and line-by-line reasoning"
    **B.** $\alpha = (K_\rho + 1/K_\rho - 2)/4 = (1/2 + 2 - 2)/4 = 1/8$ (Problem 5.11). There is no quasiparticle and no jump.

**Q10 (multiple answers).** The marginal Fermi liquid self-energy of Eq. (5.26) implies

- **A.** $Z\to0$ logarithmically as $\omega\to0$.
- **B.** a resistivity linear in $T$.
- **C.** $\mathrm{Im}\,\Sigma\propto\omega^2$.
- **D.** a well-defined Fermi surface in momentum space.

??? success "Answer and line-by-line reasoning"
    **A, B and D.** A: $\partial_\omega\mathrm{Re}\,\Sigma\sim\lambda\ln|\omega|$ diverges. B: $\mathrm{Im}\,\Sigma(0,T)\propto T$ for every $\mathbf k$. C is false (it is linear). D: the MFL keeps a sharp Fermi surface (the spectral function still peaks at $\xi_{\mathbf k} = 0$), which is why ARPES can measure MFL-like linewidths on a well-defined Fermi surface.

**Q11 (single answer).** In Hertz-Millis theory for an antiferromagnetic QCP in a 3D metal, the theory is above its upper critical dimension because

- **A.** $d = 3>2$.
- **B.** $d + z = 5>4$ with $z = 2$ from Landau damping.
- **C.** $d + z = 6>4$ with $z = 3$.
- **D.** the Fermi surface is three-dimensional.

??? success "Answer and line-by-line reasoning"
    **B.** For an AFM, Landau damping is $|\nu|/\Gamma$ with $\Gamma$ constant at $\mathbf q\approx\mathbf Q$, so $z = 2$; the effective dimension is $d + z = 5$, above the upper critical dimension 4 of the $\phi^4$ theory. C applies to a ferromagnet ($z = 3$).

## Practice problems

### Problem 5.1 — Landau parameters from measurements  (difficulty: ★☆☆)

A metal (treat it as isotropic) has, relative to the values computed from its DFT band structure: $\gamma/\gamma_b = 2.5$, $\chi/\chi_b = 7.5$ and $(\partial n/\partial\mu)/(\partial n/\partial\mu)_b = 0.5$. Find $m^*/m_b$, $F^a_0$, $F^s_0$ and $R_W$. If the system were Galilean invariant with $m_b = m$, what would $F^s_1$ be?

??? success "Solution (line by line)"
    **Step 1.** $\gamma\propto N(0)\propto m^*$, so $m^*/m_b = 2.5$.

    **Step 2.** $\chi/\chi_b = (m^*/m_b)/(1 + F^a_0)$, so $1 + F^a_0 = 2.5/7.5 = 1/3$ and $F^a_0 = -2/3$.

    **Step 3.** $(\partial n/\partial\mu)/(\ldots)_b = (m^*/m_b)/(1 + F^s_0) = 0.5$, so $1 + F^s_0 = 5$ and $F^s_0 = 4$.

    **Step 4.** $R_W = 1/(1 + F^a_0) = 3$.

    **Step 5.** Galilean invariance: $F^s_1 = 3(m^*/m - 1) = 4.5$.

    $$
    \boxed{m^*/m_b = 2.5,\quad F^a_0 = -\tfrac23,\quad F^s_0 = 4,\quad R_W = 3,\quad F^s_1 = 4.5.}
    $$

    **Sanity check.** Both $1 + F_0^{s,a}>0$: the Fermi liquid is stable against $l = 0$ Pomeranchuk instabilities. A strongly repulsive $F^s_0$ with an attractive $F^a_0$ is the typical pattern of a nearly ferromagnetic, nearly localised liquid such as ${}^3$He.

### Problem 5.2 — Spin susceptibility from the Landau energy  (difficulty: ★☆☆)

Using Eq. (5.1) with $\delta n_{\mathbf k\sigma}$ describing rigid shifts $\pm\delta$ of the spin-up and spin-down Fermi levels, derive $\chi = \mu_B^2N(0)/(1 + F^a_0)$ by energy minimisation in a field $B$, and show that the paramagnet is unstable if $F^a_0<-1$.

??? success "Solution (line by line)"
    **Step 1.** Shifting the $\sigma$ Fermi level by $\sigma\delta$ adds $\delta N_\sigma/V = N_\sigma(0)\sigma\delta$ particles per volume, where $N_\sigma = N(0)/2$. The band (first-order) energy cost per volume, from filling states between $0$ and $\sigma\delta$, is $\sum_\sigma N_\sigma\delta^2/2 = N_\sigma\delta^2$.

    **Step 2.** Interaction term: $\frac{1}{2}\sum_{\sigma\sigma'}(f^s_0 + \sigma\sigma'f^a_0)(N_\sigma\sigma\delta)(N_\sigma\sigma'\delta) = \frac12N_\sigma^2\delta^2\big[f^s_0\sum_{\sigma\sigma'}\sigma\sigma' + f^a_0\sum_{\sigma\sigma'}1\big] = 2N_\sigma^2f^a_0\delta^2$.

    **Step 3.** With $F^a_0 = N(0)f^a_0 = 2N_\sigma f^a_0$, the total is $N_\sigma\delta^2(1 + F^a_0)$.

    **Step 4.** Zeeman energy: $-BM$ with $M = \mu_B\sum_\sigma\sigma\,\delta N_\sigma/V = 2\mu_BN_\sigma\delta$. Minimise $E(\delta) = N_\sigma(1 + F^a_0)\delta^2 - 2\mu_BBN_\sigma\delta$: $\delta = \mu_BB/(1 + F^a_0)$.

    **Step 5.** $M = 2\mu_B^2N_\sigma B/(1 + F^a_0)$, so

    $$
    \boxed{\chi = \frac{\mu_B^2N(0)}{1 + F^a_0}.}
    $$

    **Step 6.** If $1 + F^a_0<0$, $E(\delta)$ at $B = 0$ is a downward parabola: spontaneous polarisation (to be stabilised by higher-order terms). This is the Stoner criterion of [Chapter 9](ch09-mean-field.md) in Landau language.

    **Sanity check.** $F^a_0 = 0$ gives the Pauli result $\mu_B^2N(0)$. In Hubbard-model RPA, $F^a_0 = -UN_\sigma(0)$, and the criterion becomes $UN_\sigma(0) = 1$.

### Problem 5.3 — The finite-temperature phase-space integral  (difficulty: ★★☆)

Show that $J(\omega)\equiv\int_{-\infty}^\infty d\Omega\,\Omega\,[f(\Omega - \omega) + n(\Omega)] = (\omega^2 + \pi^2T^2)/2$ and hence complete the derivation of Eq. (5.12). Use $\int_0^\infty x f(x)dx = \pi^2T^2/12$ and $\int_0^\infty x\,n(x)dx = \pi^2T^2/6$.

??? success "Solution (line by line)"
    **Step 1.** Add and subtract step functions so that each piece converges (take $\omega>0$; $\omega<0$ is analogous):

    $$
    J = \int\!\Omega\big[f(\Omega - \omega) - \theta(\omega - \Omega)\big]d\Omega + \int\!\Omega\big[\theta(\omega - \Omega) - \theta(-\Omega)\big]d\Omega + \int\!\Omega\big[n(\Omega) + \theta(-\Omega)\big]d\Omega.
    $$

    **Step 2.** First piece, $\Omega = x + \omega$: $\int(x + \omega)[f(x) - \theta(-x)]dx$. The $\omega$ part vanishes because $f(x) - \theta(-x)$ is odd. The $x$ part: for $x>0$ it is $xf(x)$; for $x<0$ it is $x[f(x) - 1] = -x f(-x)$; with $x\to-x$ both give $\int_0^\infty xf(x)dx$. Total $2\cdot\pi^2T^2/12 = \pi^2T^2/6$.

    **Step 3.** Second piece: the bracket is 1 for $0<\Omega<\omega$, so it gives $\int_0^\omega\Omega\,d\Omega = \omega^2/2$.

    **Step 4.** Third piece: for $\Omega>0$, $\Omega n(\Omega)$; for $\Omega<0$, $\Omega[n(\Omega) + 1] = -\Omega\,n(-\Omega)$ (using $n(-x) = -1 - n(x)$), which after $\Omega\to-\Omega$ is again $\Omega n(\Omega)$. Total $2\cdot\pi^2T^2/6 = \pi^2T^2/3$.

    **Step 5.** Sum: $J = \pi^2T^2/6 + \omega^2/2 + \pi^2T^2/3 = (\omega^2 + \pi^2T^2)/2$.

    **Step 6.** From the text, $I_1 = f(-\omega)J(\omega) = \frac{\omega^2 + \pi^2T^2}{2(1 + e^{-\beta\omega})}$. For the second term of Eq. (5.9), $f_1f_2(1 - f_3)$: the identity $f(a)f(b) = n(a + b)[1 - f(a) - f(b)]$ (Eq. (5.10) with $a, b\to-a,-b$) gives $\int d\varepsilon_1f_1f_2 = \Omega\,n(\Omega)$, so $I_2 = \int d\Omega\,\Omega\,n(\Omega)[1 - f(\Omega - \omega)]$. Substituting $\Omega\to-\Omega$ and using $n(-x) = -1 - n(x)$, $1 - f(-x) = f(x)$: $I_2 = \int d\Omega\,\Omega[1 + n(\Omega)]f(\Omega + \omega) = I_1(-\omega)$.

    **Step 7.** $I_1 + I_2 = \frac{\omega^2 + \pi^2T^2}{2}\big[f(-\omega) + f(\omega)\big]$ and $f(\omega) + f(-\omega) = 1$:

    $$
    \boxed{I(\omega,T) = \frac{\omega^2 + \pi^2T^2}{2}.}
    $$

    **Sanity check.** $T = 0$ gives $\omega^2/2$, the geometric result of Section 05.3. The result is even in $\omega$, as it must be for particle-hole symmetric phase space.

### Problem 5.4 — Local self-energy, its $\omega^2$ coefficient and $Z$  (difficulty: ★★☆)

Approximate the momentum sums in Eq. (5.16) by three independent energy integrals with a constant DOS $\rho_0$ per spin per site. (a) Show that $\mathrm{Im}\,\Sigma(\omega) = -\frac{\pi}{2}U^2\rho_0^3(\omega^2 + \pi^2T^2)$. (b) Model the full $\mathrm{Im}\,\Sigma$ at $T = 0$ as $-b\omega^2$ for $|\omega|<\Lambda$ and zero outside; find $Z$. (c) Use the lab's numbers to infer the effective $\Lambda$.

??? success "Solution (line by line)"
    **Step 1 (a).** The local approximation replaces $\frac{1}{N^2}\sum_{\mathbf p,\mathbf q}F(\xi_{\mathbf k - \mathbf q},\xi_{\mathbf p + \mathbf q},\xi_{\mathbf p})$ by $\rho_0^3\int d\varepsilon_1d\varepsilon_2d\varepsilon_3F(\varepsilon_1,\varepsilon_2,\varepsilon_3)$ (valid if $\mathbf k - \mathbf q$, $\mathbf p + \mathbf q$ and $\mathbf p$ are effectively uncorrelated, as in high dimensions).

    **Step 2.** Then Eq. (5.16) is $-\pi U^2\rho_0^3I(\omega,T)$, and Problem 5.3 gives

    $$
    \mathrm{Im}\,\Sigma(\omega) = -\frac{\pi}{2}U^2\rho_0^3(\omega^2 + \pi^2T^2).
    $$

    **Step 3 (b).** Kramers-Kronig, $\mathrm{Re}\,\Sigma(\omega) = \frac1\pi P\int\frac{\mathrm{Im}\,\Sigma(\omega')}{\omega' - \omega}d\omega'$, differentiated at $\omega = 0$:

    $$
    \partial_\omega\mathrm{Re}\,\Sigma(0) = \frac1\pi\int\frac{\mathrm{Im}\,\Sigma(\omega')}{\omega'^2}d\omega' = \frac1\pi\int_{-\Lambda}^{\Lambda}(-b)\,d\omega' = -\frac{2b\Lambda}{\pi}.
    $$

    (The integrand is regular at $\omega' = 0$ because $\mathrm{Im}\,\Sigma\propto\omega'^2$.)

    **Step 4.**

    $$
    \boxed{Z = \frac{1}{1 + 2b\Lambda/\pi} = \frac{1}{1 + U^2\rho_0^3\Lambda}.}
    $$

    **Step 5 (c).** The lab has $\partial_\omega\mathrm{Re}\,\Sigma = -0.0538$, $U = 2$, $\rho_0 = 0.1432$: $U^2\rho_0^3 = 4\times0.002937 = 0.01175$, so $\Lambda\approx0.0538/0.01175\approx4.6t$.

    **Sanity check.** $\Lambda = 4.6t$ is a fraction of the three-particle bandwidth ($3\times8t$) and of the order of the single-particle bandwidth $8t$, sensible since $\mathrm{Im}\,\Sigma$ deviates from $\omega^2$ well before its edges. $Z$ depends on the *whole* spectrum of $\mathrm{Im}\,\Sigma$, while the lifetime depends only on its low-energy curvature: they are independent pieces of information.

### Problem 5.5 — Exact high-frequency tail of the self-energy  (difficulty: ★★★)

For the Hubbard model, the spectral moments $M_p = \int\omega^pA(\mathbf k,\omega)d\omega$ equal $\langle\{[\ldots[c_{\mathbf k\sigma},H],\ldots,H],c^\dagger_{\mathbf k\sigma}\}\rangle$ with $p$ commutators. Show $M_0 = 1$, $M_1 = \varepsilon_{\mathbf k} + Un_{-\sigma}$, $M_2 = \varepsilon_{\mathbf k}^2 + 2\varepsilon_{\mathbf k}Un_{-\sigma} + U^2n_{-\sigma}$, and deduce $\Sigma(\mathbf k,\omega)\to Un_{-\sigma} + U^2n_{-\sigma}(1 - n_{-\sigma})/\omega$ exactly. Compare with Eq. (5.17).

??? success "Solution (line by line)"
    **Step 1.** $M_0 = \langle\{c,c^\dagger\}\rangle = 1$.

    **Step 2.** Commutators: $[c_{\mathbf k\sigma},H_0] = \varepsilon_{\mathbf k}c_{\mathbf k\sigma}$ and, in real space, $[c_{i\sigma},Un_{i\uparrow}n_{i\downarrow}] = Un_{i,-\sigma}c_{i\sigma}$. Fourier transforming, $[c_{\mathbf k\sigma},H_U] = \frac{U}{\sqrt N}\sum_ie^{-i\mathbf k\cdot\mathbf r_i}n_{i,-\sigma}c_{i\sigma}\equiv U\,d_{\mathbf k}$.

    **Step 3.** $M_1 = \varepsilon_{\mathbf k} + U\langle\{d_{\mathbf k},c^\dagger_{\mathbf k\sigma}\}\rangle$. Since $\{n_{i,-\sigma}c_{i\sigma},c^\dagger_{j\sigma}\} = \delta_{ij}n_{i,-\sigma}$, $\{d_{\mathbf k},c^\dagger_{\mathbf k}\} = \frac1N\sum_in_{i,-\sigma}$ with expectation $n_{-\sigma}$. So $M_1 = \varepsilon_{\mathbf k} + Un_{-\sigma}$.

    **Step 4.** $M_2 = \langle\{[c,H],[H,c^\dagger]\}\rangle$ (from the Jacobi identity). With $[c,H] = \varepsilon c + Ud$ and $[H,c^\dagger] = \varepsilon c^\dagger + Ud^\dagger$: $M_2 = \varepsilon^2 + 2\varepsilon U n_{-\sigma} + U^2\langle\{d,d^\dagger\}\rangle$, and $\{n_{i,-\sigma}c_{i\sigma},c^\dagger_{j\sigma}n_{j,-\sigma}\} = \delta_{ij}n_{i,-\sigma}^2 = \delta_{ij}n_{i,-\sigma}$, giving $U^2n_{-\sigma}$.

    **Step 5.** At large $\omega$, $G = \sum_pM_p/\omega^{p+1}$. With $\Sigma\approx\Sigma_0 + \Sigma_1/\omega$, $G = [\omega - \varepsilon - \Sigma]^{-1} = \frac1\omega + \frac{\varepsilon + \Sigma_0}{\omega^2} + \frac{(\varepsilon + \Sigma_0)^2 + \Sigma_1}{\omega^3} + \ldots$

    **Step 6.** Matching: $\Sigma_0 = M_1 - \varepsilon = Un_{-\sigma}$ and $\Sigma_1 = M_2 - M_1^2 = U^2n_{-\sigma} - U^2n_{-\sigma}^2$:

    $$
    \boxed{\Sigma(\mathbf k,\omega)\xrightarrow{|\omega|\to\infty}Un_{-\sigma} + \frac{U^2n_{-\sigma}(1 - n_{-\sigma})}{\omega}.}
    $$

    **Step 7.** Because $\Sigma(\omega) - \Sigma_0$ is analytic in the upper half-plane and decays as $\Sigma_1/\omega$, its spectral weight is $-\frac1\pi\int\mathrm{Im}\,\Sigma\,d\omega = \Sigma_1$. Eq. (5.17) is the $O(U^2)$ part of this exact statement (with the non-interacting $n$).

    **Sanity check.** The coefficient vanishes for an empty or full band (no one to scatter with) and is maximal at half filling, $U^2/4$, equal to the atomic-limit value: in the atomic limit $\Sigma = U/2 + U^2/(4\omega)$ exactly at half filling.

### Problem 5.6 — The marginal Fermi liquid  (difficulty: ★★☆)

From Eq. (5.26): (a) compute $Z(\omega)$ for $|\omega|>T$ and show it vanishes logarithmically; (b) show the transport rate is linear in $T$; (c) find the ratio of the quasiparticle width to its energy.

??? success "Solution (line by line)"
    **Step 1 (a).** For $|\omega|>T$, $x = |\omega|$ and $\mathrm{Re}\,\Sigma = \lambda\omega\ln(|\omega|/\omega_c)$. Differentiate: $\partial_\omega\mathrm{Re}\,\Sigma = \lambda[\ln(|\omega|/\omega_c) + 1]$.

    **Step 2.** $Z^{-1} = 1 - \partial_\omega\mathrm{Re}\,\Sigma = 1 - \lambda + \lambda\ln(\omega_c/|\omega|)$:

    $$
    \boxed{Z(\omega) = \frac{1}{1 - \lambda + \lambda\ln(\omega_c/|\omega|)}\xrightarrow{\omega\to0}0.}
    $$

    **Step 3 (b).** At $\omega = 0$, $x = T$ and $\mathrm{Im}\,\Sigma = -\pi\lambda T/2$, independent of $\mathbf k$; the transport rate is $1/\tau = -2\mathrm{Im}\,\Sigma = \pi\lambda T$ (no vertex correction is needed for momentum-independent scattering). Drude: $\rho = m/(ne^2\tau) = \frac{\pi\lambda m}{ne^2}T$.

    **Step 4 (c).** Quasiparticle width $\Gamma^* = -Z\,\mathrm{Im}\,\Sigma = Z\pi\lambda|\omega|/2$ and energy $\omega$: $\Gamma^*/|\omega| = \frac{\pi\lambda/2}{1 - \lambda + \lambda\ln(\omega_c/|\omega|)}\to0$, but only logarithmically.

    **Sanity check.** The ratio $\Gamma^*/\omega$ vanishing defines a "marginal" quasiparticle; compare the Fermi liquid, where it vanishes linearly, and the Luttinger liquid, where there is no pole.

### Problem 5.7 — $Z$ versus $m^*$ for a momentum-dependent self-energy  (difficulty: ★☆☆)

Near the Fermi surface, $\Sigma(\mathbf k,\omega)\approx-\alpha\omega + \beta\xi_{\mathbf k} - ib\omega^2$ with $\alpha,\beta,b$ real. Find $Z$, $m^*/m_b$ and the quasiparticle dispersion. When is $m^*<m_b$?

??? success "Solution (line by line)"
    **Step 1.** The pole condition is $\omega - \xi_{\mathbf k} - \mathrm{Re}\,\Sigma = 0$: $\omega(1 + \alpha) = \xi_{\mathbf k}(1 + \beta)$.

    **Step 2.** Dispersion $\xi^*_{\mathbf k} = \frac{1 + \beta}{1 + \alpha}\xi_{\mathbf k}$, so the velocity is reduced by $(1 + \beta)/(1 + \alpha)$.

    **Step 3.** $Z = 1/(1 - \partial_\omega\mathrm{Re}\,\Sigma) = 1/(1 + \alpha)$.

    $$
    \boxed{Z = \frac{1}{1 + \alpha},\qquad\frac{m^*}{m_b} = \frac{1 + \alpha}{1 + \beta}.}
    $$

    **Step 4.** $m^*<m_b$ when $\beta>\alpha$: a strong momentum dependence that *steepens* the dispersion (Fock exchange in the electron gas does this).

    **Sanity check.** For a local self-energy $\beta = 0$, and $m^*/m_b = 1/Z$: the DMFT relation. Our lab has $\beta\neq0$ but tiny, since $Z$ varies by less than $10^{-3}$ around the Fermi surface.

### Problem 5.8 — Luttinger count at the kagome van Hove fillings  (difficulty: ★★☆)

For the nearest-neighbour kagome model ($t>0$, bands $-4t\ldots-t$, $-t\ldots2t$, flat at $2t$), the constant-energy contours at both van Hove energies ($-2t$ and $0$) are the hexagon joining the six $M$ points. Using the Luttinger count, find the filling per site at each van Hove energy, and confirm against Lab 04 and Lab 05.

??? success "Solution (line by line)"
    **Step 1.** The Brillouin zone is a regular hexagon whose vertices are the $K$ points and whose edge midpoints are the $M$ points. The hexagon joining the $M$ points has circumradius equal to the apothem of the BZ, i.e. $\cos30° = \sqrt3/2$ times the BZ circumradius.

    **Step 2.** Areas of similar figures scale as the square of linear size: inner hexagon $=(\sqrt3/2)^2 = 3/4$ of the BZ; the six corner triangles around the $K$ points share $1/4$.

    **Step 3 (lower vHs, $E = -2t$).** Band 1 has its minimum at $\Gamma$ and maximum $-t$ at $K$. The occupied states ($E<-2t$) are inside the $M$-hexagon: volume $3/4$. Filling per spin per cell $3/4$, per site $1/4$.

    **Step 4 (upper vHs, $E = 0$).** Band 1 is full (volume 1). Band 2 has its minimum $-t$ at $K$ and maximum $2t$ at $\Gamma$, so occupied states are *outside* the hexagon: volume $1/4$. Total $5/4$ per spin per cell:

    $$
    \boxed{n_\sigma^{\rm site} = \tfrac14\ (E = -2t),\qquad n_\sigma^{\rm site} = \tfrac{5}{12}\ (E = 0).}
    $$

    **Step 5.** Check: a $240^2$ grid gives band occupations $(0.7465, 0, 0)$ at $\mu = -2t$ and $(1, 0.2502, 0)$ at $\mu = 0$, i.e. $0.2488$ and $0.4167$ per site, the deviations being the logarithmic DOS sampled on a finite grid.

    **Sanity check.** Both fillings are those at which the RPA and fRG studies of kagome Hubbard models find their richest phase diagrams; $5/12$ per spin per site is the "upper van Hove filling" often quoted for AV3Sb5 models.

### Problem 5.9 — Hertz-Millis scaling of the specific heat  (difficulty: ★★☆)

For the Gaussian action (5.27) at the critical point ($r = 0$), argue that the free-energy density scales as $f\propto T^{(d + z)/z}$ and derive $C/T$ for the four cases of the table in Section 05.9.

??? success "Solution (line by line)"
    **Step 1.** At $r = 0$ the characteristic frequency of a mode of wavevector $q$ is $\nu_q\sim\Gamma_qq^2\propto q^z$.

    **Step 2.** At temperature $T$, modes with $\nu_q\lesssim T$ are thermally excited: $q\lesssim q_T\propto T^{1/z}$. Their number per volume is $\propto q_T^d\propto T^{d/z}$, each contributing free energy of order $T$: $f\propto T\cdot T^{d/z} = T^{(d + z)/z}$.

    **Step 3.** $C = -T\partial^2_Tf\propto T^{d/z}$, so $C/T\propto T^{(d - z)/z}$.

    **Step 4.** 3D AFM ($z = 2$): exponent $1/2$, a $\sqrt T$ term on top of the regular fermionic $\gamma_0$: $C/T = \gamma_0 - a\sqrt T$ (the sign of $a$ follows from the full calculation). 2D AFM ($z = 2$) and 3D FM ($z = 3$): exponent 0, i.e. marginal, and the momentum integral $\int^{\Lambda}dq\,q^{d-1}/q^z$ at $d = z$ produces $\ln(1/T)$. 2D FM ($z = 3$): $T^{-1/3}$.

    $$
    \boxed{\frac{C}{T}\propto T^{(d - z)/z}:\quad\gamma_0 - a\sqrt T,\ \ \ln\tfrac1T,\ \ \ln\tfrac1T,\ \ T^{-1/3}.}
    $$

    **Sanity check.** Whenever $C/T$ diverges, the quasiparticle mass diverges at the QCP: the Fermi liquid on either side has $m^*\to\infty$ as the control parameter approaches criticality, consistent with Kadowaki-Woods $A\propto\gamma^2$ diverging too.

### Problem 5.10 — Why $A\propto\gamma^2$: the Kadowaki-Woods argument  (difficulty: ★★☆)

Use $\Gamma = \pi|W|^2N^3(\pi T)^2$ and the Drude formula. Assume the scattering amplitude is at its strong-coupling ("unitary") value $|W|\sim1/N$. Show $A\propto(m^*)^2\propto\gamma^2$ at fixed carrier density.

??? success "Solution (line by line)"
    **Step 1.** With $|W|\sim c/N$: $\Gamma\sim\pi c^2N(\pi T)^2\propto N\,T^2\propto m^*T^2$.

    **Step 2.** Drude: $\rho = m^*/(ne^2\tau)$ with $1/\tau\sim2\Gamma$ (up to the momentum-relaxing fraction). So $\rho\propto m^*\cdot m^*T^2$.

    **Step 3.** $A\propto(m^*)^2$ and $\gamma\propto m^*$, so

    $$
    \boxed{\frac{A}{\gamma^2} = \text{const}\quad(\text{fixed }n,\ \text{fixed umklapp fraction}).}
    $$

    **Sanity check.** If instead $W$ were a bare, mass-independent interaction, $\Gamma\propto N^3$ and $A\propto(m^*)^4$: the Kadowaki-Woods ratio would not be constant. Its observed approximate constancy within heavy-fermion compounds is evidence that the effective interaction is renormalised to the scale of the (narrow) quasiparticle bandwidth. The dependence on $n$ and dimensionality is the correction identified by Jacko, Fjærestad and Powell.

### Problem 5.11 — Luttinger-liquid exponents  (difficulty: ★★☆)

With $H$ of Eq. (5.23), $\langle[\phi(x) - \phi(0)]^2\rangle = K\ln(x/a)$ and $\langle[\theta(x) - \theta(0)]^2\rangle = K^{-1}\ln(x/a)$ at $T = 0$. Using $\psi_+\sim e^{i(\phi - \theta)}$ and Gaussian averaging, find the exponent of the equal-time Green's function and the exponent $\alpha$ of $n(k)$ and of the tunnelling DOS. Repeat for spin-$\frac12$ fermions with $K_\sigma = 1$, and evaluate for $K_\rho = 1/2$.

??? success "Solution (line by line)"
    **Step 1.** For a Gaussian field, $\langle e^{iA}\rangle = e^{-\langle A^2\rangle/2}$. With $A = \Delta\phi - \Delta\theta$, the cross term $\langle\Delta\phi\Delta\theta\rangle$ contributes only a phase (chirality), so

    $$
    |G(x)|\sim e^{-\frac12(K + K^{-1})\ln(x/a)} = (a/x)^{(K + K^{-1})/2}.
    $$

    **Step 2.** Free fermions ($K = 1$) give $1/x$. Write $|G|\sim x^{-1-\alpha}$: $\alpha = \frac{K + K^{-1}}{2} - 1 = \frac{(K - 1)^2}{2K}$.

    **Step 3.** The Fourier transform of $x^{-1-\alpha}e^{ik_Fx}$ near $k_F$ is $\mathrm{const} - c\,\mathrm{sign}(k - k_F)|k - k_F|^\alpha$: no jump for $\alpha>0$. The local Green's function in time decays as $\tau^{-1-\alpha}$, so the tunnelling DOS is $N(\omega)\propto|\omega|^\alpha$.

    **Step 4.** With spin, $\phi_{\uparrow,\downarrow} = (\phi_\rho\pm\phi_\sigma)/\sqrt2$ (same for $\theta$), so each sector contributes with weight $1/2$: total exponent $\frac14(K_\rho + K_\rho^{-1}) + \frac14(K_\sigma + K_\sigma^{-1})$. With $K_\sigma = 1$: $\alpha = \frac{K_\rho + K_\rho^{-1} - 2}{4}$.

    **Step 5.** $K_\rho = 1/2$:

    $$
    \boxed{\alpha_{\rm spinful} = \frac{1/2 + 2 - 2}{4} = \frac18.}
    $$

    **Sanity check.** $\alpha$ is invariant under $K\to1/K$ and vanishes only at $K = 1$, so any interaction, attractive or repulsive, destroys the jump. The small value $1/8$ explains why $n(k)$ of the strongly repulsive Hubbard chain still *looks* step-like in numerics: a power law with exponent $1/8$ needs exponentially large systems to distinguish from a jump.

## Research project — Momentum- and sublattice-resolved quasiparticle renormalisation in kagome metals near van Hove filling

!!! info "At a glance"
    - **Question:** How strongly do the quasiparticle residue $Z_{\mathbf k}$ and scattering rate vary around the Fermi surface of kagome metals near a van Hove filling, and how much of the variation is set by sublattice purity versus density of states?
    - **Test beds:** nearest-neighbour kagome Hubbard model (Lab 05) → kagome with $t'$ and longer-range Coulomb $V$ → Wannier models of AV3Sb5 or other kagome metals.
    - **Methods:** second-order perturbation theory (Lab 05), then self-consistent second order (GF2) and FLEX or GW-like ladder resummations ([Chapter 15](ch15-beyond-dmft.md), [Chapter 17](ch17-rpa-instabilities.md)); comparison with DMFT's local $Z$ ([Chapter 14](ch14-dmft.md)).
    - **Compute:** laptop for the minimal model; a workstation for multi-orbital Wannier models.
    - **Target journals:** Physical Review B; Physical Review Research.

### Why it matters

ARPES on kagome metals measures momentum-dependent band renormalisation and linewidths, and different groups have reported different degrees of correlation for the van Hove states. A local self-energy (DMFT) predicts $m^*/m = 1/Z$ for every $\mathbf k$ in a given orbital; any *momentum* anisotropy that does not follow orbital content signals non-local correlations. Kagome is a uniquely clean test because the sublattice content of Fermi-surface states varies strongly and smoothly around the Fermi surface (Lab 05 Fig. 5.2).

### The open question

Does the Fermi-surface anisotropy of $Z$ and of $\mathrm{Im}\,\Sigma$ in realistic kagome models follow sublattice purity (a form-factor effect), the proximity to the van Hove energy (a density-of-states effect), or the nesting of van Hove states (a vertex effect)? And does it survive beyond second order? **Search the latest arXiv listings for kagome self-energy, quasiparticle renormalisation and ARPES linewidth studies before starting; parts of this may already have been done.**

### Plan, step by step

1. Use Lab 05 to map $Z(\mathbf k_F)$ and $b(\mathbf k_F)$ (the $\omega^2$ coefficient) for a sweep of $\mu$ from the Dirac point to the upper van Hove point at $U = 1, 2, 3\,t$.
2. Separate the effects: at fixed $\mu$, artificially vary sublattice content (add sublattice-dependent on-site energies that shift purity at fixed DOS) and, conversely, vary the DOS at fixed purity (add $t'$).
3. Go self-consistent (GF2) and then add the particle-hole ladder (FLEX) to see whether the second-order trends persist when spin fluctuations at $M$ are included. Monitor the Luttinger count (try-this 3) as a consistency check.
4. Compare the local part of $\Sigma$ with single-site DMFT (from [Chapter 14](ch14-dmft.md)'s lab) to quantify non-locality.
5. For a Wannier model of a real material, compute momentum-dependent $Z$ and linewidths on the experimentally measured Fermi-surface cuts; compare qualitatively with published ARPES figures without inventing numbers.

### What makes it publishable

A clean separation of form-factor, DOS and vertex effects in the quasiparticle anisotropy, with a controlled weak-coupling expansion and a validated extension beyond it, together with a concrete, falsifiable prediction for ARPES (which Fermi-surface segments should be most renormalised).

### Risks, controls and how to know you are wrong

- *Perturbation theory near the vHs.* Second order fails when $U\rho_0\gtrsim1$; near the vHs $\rho_0$ diverges logarithmically. Control: report $U\rho_0(T)$ and stop where it approaches 1, or use resummations.
- *Broadening artefacts.* The Gaussian width sets a floor $a$ on $\mathrm{Im}\,\Sigma$; keep $a\ll b\omega^2$ in the fit window (the lab asserts this) and extrapolate in the width.
- *Gauge.* Sublattice purity is gauge-invariant, but band projection requires consistent eigenvectors; use the periodic gauge for real-space convolutions, as the lab does, and check the sublattice sum rule.
- *Competing orders.* Near the vHs, an instability (CDW, SDW) can preempt the Fermi liquid. Monitor RPA eigenvalues ([Chapter 4](ch04-linear-response.md)); a growing $\lambda_{\max}$ tells you the Fermi-liquid analysis is about to become irrelevant.

### Starting point in this repository

`code/labs/ch05_fermi_liquid.py` (functions `triple_convolution`, `kramers_kronig`, `z_from_kk`, `z_matsubara`, `fit_w2`) and the kagome periodic-gauge construction in its Section 2; `code/labs/ch04_linear_response.py` for the susceptibilities that diagnose nearby instabilities. Continue in [Chapter 29](ch29-kagome-metals.md).

## Further reading

- D. Pines and P. Nozières, *The Theory of Quantum Liquids*, Vol. 1 (Benjamin, 1966) — Landau theory from the source.
- G. Baym and C. Pethick, *Landau Fermi-Liquid Theory* (Wiley, 1991) — compact and complete, including ${}^3$He.
- A. A. Abrikosov, L. P. Gor'kov and I. E. Dzyaloshinskii, *Methods of Quantum Field Theory in Statistical Physics* (Dover) — the microscopic justification of Landau theory.
- P. Coleman, *Introduction to Many-Body Physics* (Cambridge, 2015) — Fermi liquids, Luttinger theorem and heavy fermions in a modern style.
- R. Shankar, "Renormalization-group approach to interacting fermions", Rev. Mod. Phys. **66**, 129 (1994) — why the Fermi liquid is a stable fixed point.
- J. C. Wheatley, "Experimental properties of superfluid ${}^3$He", Rev. Mod. Phys. **47**, 415 (1975) — including Landau parameters of the normal liquid.
- K. G. Wilson, "The renormalization group: critical phenomena and the Kondo problem", Rev. Mod. Phys. **47**, 773 (1975) — the Wilson ratio of the Kondo impurity.
- K. Kadowaki and S. B. Woods, Solid State Commun. **58**, 507 (1986); A. C. Jacko, J. O. Fjærestad and B. J. Powell, Nature Physics **5**, 422 (2009) — the Kadowaki-Woods ratio and its generalisation.
- J. M. Luttinger, Phys. Rev. **119**, 1153 (1960); J. M. Luttinger and J. C. Ward, Phys. Rev. **118**, 1417 (1960) — the Luttinger theorem.
- M. Oshikawa, "Topological approach to Luttinger's theorem and the Fermi surface of a Kondo lattice", Phys. Rev. Lett. **84**, 3370 (2000); T. Senthil, S. Sachdev and M. Vojta, "Fractionalized Fermi liquids", Phys. Rev. Lett. **90**, 216403 (2003).
- F. D. M. Haldane, "'Luttinger liquid theory' of one-dimensional quantum fluids", J. Phys. C **14**, 2585 (1981); T. Giamarchi, *Quantum Physics in One Dimension* (Oxford, 2004).
- H. J. Schulz, "Correlation exponents and the metal-insulator transition in the one-dimensional Hubbard model", Phys. Rev. Lett. **64**, 2831 (1990).
- C. Kim *et al.*, "Observation of spin-charge separation in one-dimensional SrCuO2", Phys. Rev. Lett. **77**, 4054 (1996); M. Bockrath *et al.*, "Luttinger-liquid behaviour in carbon nanotubes", Nature **397**, 598 (1999).
- C. M. Varma, P. B. Littlewood, S. Schmitt-Rink, E. Abrahams and A. E. Ruckenstein, "Phenomenology of the normal state of Cu-O high-temperature superconductors", Phys. Rev. Lett. **63**, 1996 (1989).
- J. A. Hertz, Phys. Rev. B **14**, 1165 (1976); A. J. Millis, Phys. Rev. B **48**, 7183 (1993) — itinerant quantum criticality.
- H. v. Löhneysen, A. Rosch, M. Vojta and P. Wölfle, "Fermi-liquid instabilities at magnetic quantum phase transitions", Rev. Mod. Phys. **79**, 1015 (2007); G. R. Stewart, "Non-Fermi-liquid behavior in d- and f-electron metals", Rev. Mod. Phys. **73**, 797 (2001).
- J. Custers *et al.*, "The break-up of heavy electrons at a quantum critical point", Nature **424**, 524 (2003); C. Pfleiderer, S. R. Julian and G. G. Lonzarich, "Non-Fermi-liquid nature of the normal state of itinerant-electron ferromagnets", Nature **414**, 427 (2001).
- A. P. Mackenzie and Y. Maeno, "The superconductivity of Sr2RuO4 and the physics of spin-triplet pairing", Rev. Mod. Phys. **75**, 657 (2003).
