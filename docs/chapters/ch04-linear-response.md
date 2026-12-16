# Chapter 04 — Linear response, Kubo formulas and susceptibilities

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch04-linear-response/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch04-linear-response/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive the Kubo formula for any observable and prove the analytic properties of retarded correlation functions (causality, Kramers-Kronig, spectral positivity).
    - Prove the fluctuation-dissipation theorem and use it to connect calculated susceptibilities to neutron, RIXS and optical experiments.
    - Derive the Lindhard function from the Matsubara bubble, in single-band and multi-orbital (sublattice-resolved) form, and evaluate its static limits (compressibility, Pauli susceptibility).
    - Build the optical conductivity from paramagnetic and diamagnetic currents, prove the f-sum rule and compute the Drude weight two independent ways.
    - Derive the TKNN (Berry-curvature) formula for the Hall conductivity and verify Chern-number quantisation numerically.
    - Understand *sublattice interference* at the kagome van Hove points and why a band-only Lindhard function gives the wrong answer for CsV3Sb5-type metals.

**Prerequisites:** Chapters [1](ch01-second-quantisation.md), [2](ch02-lattices-test-beds.md), [3](ch03-greens-functions.md) · **Lab:** `code/labs/ch04_linear_response.py` · **Test beds:** square lattice (perfect nesting), kagome at both van Hove fillings, kagome with flux (Chern bands)

Conventions in this chapter: $\hbar = k_B = 1$; the electron charge is set to $e = 1$ unless written explicitly; the hopping Hamiltonian is $H_0 = -t\sum_{\langle ij\rangle\sigma} c^\dagger_{i\sigma}c_{j\sigma}$ with $t>0$; $N$ is the number of unit cells, $V_c$ the unit-cell volume (area in 2D) and $V = NV_c$. Fourier transforms on the lattice are $c_{\mathbf k a} = N^{-1/2}\sum_{\mathbf R} e^{-i\mathbf k\cdot(\mathbf R + \mathbf r_a)} c_{\mathbf R a}$ (atomic gauge, as in scslib, see [Chapter 2](ch02-lattices-test-beds.md)).

## 04.1 The linear-response problem and the Kubo formula

Almost every experiment on a correlated material is a linear-response experiment: a weak probe field couples to an operator of the system, and we measure the change of some other operator. Neutrons couple to the spin density, light to the current, an STM tip to the local electron operator, a magnetic field to the magnetisation. The purpose of linear-response theory is to express the measured response *entirely in terms of equilibrium correlation functions of the unperturbed system*. That is what makes many-body theory testable.

Let the system be described by a time-independent Hamiltonian $H$ (including all interactions) in thermal equilibrium, $\rho_0 = e^{-\beta H}/Z$. At $t = -\infty$ we switch on a perturbation

$$
H'(t) = B\,F(t),
\tag{4.1}
$$

where $B$ is a Hermitian operator and $F(t)$ a classical c-number field. We want $\delta\langle A\rangle(t) = \langle A\rangle_t - \langle A\rangle_0$ to first order in $F$.

**Step 1: interaction picture.** Write the density matrix in the interaction picture with respect to $H$, $\rho_I(t) = e^{iHt}\rho(t)e^{-iHt}$. The von Neumann equation $i\partial_t\rho = [H + H', \rho]$ becomes

$$
i\partial_t \rho_I(t) = [H'_I(t), \rho_I(t)], \qquad H'_I(t) = e^{iHt}H'(t)e^{-iHt} = B_I(t)F(t).
$$

**Step 2: integrate to first order.** With $\rho_I(-\infty) = \rho_0$ (which commutes with $H$),

$$
\rho_I(t) = \rho_0 - i\int_{-\infty}^{t}dt'\,[B_I(t'), \rho_0]\,F(t') + O(F^2).
$$

**Step 3: take the expectation value.** $\langle A\rangle_t = \mathrm{Tr}[\rho(t)A] = \mathrm{Tr}[\rho_I(t)A_I(t)]$, hence

$$
\delta\langle A\rangle(t) = -i\int_{-\infty}^{t}dt'\,\mathrm{Tr}\big([B_I(t'),\rho_0]A_I(t)\big)F(t').
$$

**Step 4: cyclic trace.** $\mathrm{Tr}([B,\rho_0]A) = \mathrm{Tr}(B\rho_0 A - \rho_0 B A) = \mathrm{Tr}(\rho_0[A, B])$. Therefore

$$
\delta\langle A\rangle(t) = \int_{-\infty}^{\infty}dt'\,C^R_{AB}(t-t')F(t'),
\qquad
C^R_{AB}(t) = -i\theta(t)\big\langle [A(t), B(0)]\big\rangle_0 .
\tag{4.2}
$$

This is the **Kubo formula**. The retarded correlation function depends only on $t-t'$ because $\rho_0$ is stationary, so in frequency space

$$
\delta\langle A\rangle(\omega) = C^R_{AB}(\omega)F(\omega),\qquad
C^R_{AB}(\omega) = \int_{-\infty}^{\infty} dt\, e^{i(\omega + i0^+)t}C^R_{AB}(t).
\tag{4.3}
$$

The $+i0^+$ is not a trick: it is the statement that the field was switched on adiabatically in the past, and it makes the Fourier integral converge because $C^R(t)$ vanishes for $t<0$.

!!! note "Sign conventions: $C^R$ versus $\chi$"
    Many books define the *susceptibility* with the opposite sign, $\chi_{AB}(\omega) = -C^R_{AB}(\omega)$, because physical fields usually enter as $H' = -B F$ (for example $-h M^z$ or $-\mu N$). Then $\delta\langle A\rangle = \chi_{AB}F$ and static susceptibilities of stable systems are positive. In this course: **$C^R$ denotes the Kubo correlator of Eq. (4.2); $\chi = -C^R$**. The Lindhard function $\chi_0$ below is positive in the static limit, and the lab uses this sign.

**Matsubara route.** In practice we compute the imaginary-time correlator

$$
C_{AB}(i\omega_n) = -\int_0^\beta d\tau\, e^{i\omega_n\tau}\langle T_\tau A(\tau)B(0)\rangle,
\tag{4.4}
$$

with bosonic $\omega_n = 2\pi n/\beta$ if $A, B$ are bilinears. The Lehmann representation of the next section shows that $C^R_{AB}(\omega) = C_{AB}(i\omega_n\to\omega + i0^+)$: *the retarded function is the analytic continuation of the Matsubara function from the upper imaginary axis*. Every diagrammatic susceptibility in this course (RPA in [Chapter 17](ch17-rpa-instabilities.md), FLEX, DMFT vertex corrections in [Chapter 15](ch15-beyond-dmft.md)) is first computed on the Matsubara axis and then continued.

## 04.2 Spectral representation, causality and Kramers-Kronig

**Lehmann representation.** Insert complete sets of eigenstates $H|n\rangle = E_n|n\rangle$ into Eq. (4.2). For $t>0$,

$$
\langle A(t)B\rangle = \frac{1}{Z}\sum_{mn}e^{-\beta E_n}A_{nm}B_{mn}e^{i(E_n - E_m)t},
\qquad
\langle BA(t)\rangle = \frac{1}{Z}\sum_{mn}e^{-\beta E_m}A_{nm}B_{mn}e^{i(E_n-E_m)t}.
$$

Fourier transforming with the convergence factor, $-i\int_0^\infty dt\, e^{i(\omega + E_n - E_m + i0^+)t} = 1/(\omega + E_n - E_m + i0^+)$, gives

$$
C^R_{AB}(\omega) = \frac{1}{Z}\sum_{mn}\frac{A_{nm}B_{mn}\,(e^{-\beta E_n} - e^{-\beta E_m})}{\omega + E_n - E_m + i0^+}.
\tag{4.5}
$$

The Matsubara function of Eq. (4.4) gives the identical expression with $\omega + i0^+\to i\omega_n$, which proves the continuation rule.

**Causality and analyticity.** Because $C^R(t) = 0$ for $t<0$, $C^R(\omega) = \int_0^\infty dt\, e^{i\omega t}C^R(t)$ is analytic in the upper half-plane $\mathrm{Im}\,\omega>0$ (the exponential $e^{-\mathrm{Im}\,\omega\, t}$ only improves convergence). It also decays as $|\omega|\to\infty$ there (by Eq. (4.5), as $1/\omega$). Apply Cauchy's theorem to $C^R(\omega')/(\omega' - \omega)$ on a contour along the real axis closed in the upper half-plane, with a small semicircle around $\omega' = \omega$:

$$
0 = P\!\int_{-\infty}^\infty d\omega'\,\frac{C^R(\omega')}{\omega'-\omega} - i\pi C^R(\omega).
$$

Taking real and imaginary parts gives the **Kramers-Kronig relations**

$$
\mathrm{Re}\,C^R(\omega) = \frac{1}{\pi}P\!\int_{-\infty}^{\infty}d\omega'\,\frac{\mathrm{Im}\,C^R(\omega')}{\omega'-\omega},
\qquad
\mathrm{Im}\,C^R(\omega) = -\frac{1}{\pi}P\!\int_{-\infty}^{\infty}d\omega'\,\frac{\mathrm{Re}\,C^R(\omega')}{\omega'-\omega}.
\tag{4.6}
$$

The lab verifies the first relation numerically for the current-current correlator of kagome (Section Lab 04, Fig. "kramers_kronig").

**Spectral function and positivity.** For $B = A^\dagger$ define $\chi''(\omega) = -\mathrm{Im}\,C^R_{AA^\dagger}(\omega)$. Using $1/(x+i0^+) = P(1/x) - i\pi\delta(x)$ in Eq. (4.5),

$$
\chi''(\omega) = \frac{\pi}{Z}\sum_{mn}|A_{nm}|^2 e^{-\beta E_n}\big(1 - e^{-\beta\omega}\big)\,\delta(\omega - (E_m - E_n)).
\tag{4.7}
$$

Every term has the sign of $1 - e^{-\beta\omega}$, so $\omega\chi''(\omega)\ge 0$. This is the statement that a passive system absorbs energy: the power absorbed from a field $F(t) = F_0\cos\omega t$ is $\frac{1}{2}\omega\chi''(\omega)F_0^2 \geq 0$. A calculation that violates this inequality (common with careless analytic continuation or uncontrolled vertex truncations) is wrong.

## 04.3 The fluctuation-dissipation theorem

Define the **dynamic structure factor** (the quantity measured by inelastic scattering)

$$
S_{AA^\dagger}(\omega) = \int_{-\infty}^{\infty}dt\, e^{i\omega t}\langle A(t)A^\dagger(0)\rangle
= \frac{2\pi}{Z}\sum_{mn}e^{-\beta E_n}|A_{nm}|^2\delta(\omega - (E_m - E_n)).
\tag{4.8}
$$

Comparing with Eq. (4.7), the two sums are identical except for the factor $\pi(1-e^{-\beta\omega})$. Hence

$$
S(\omega) = \frac{2\chi''(\omega)}{1 - e^{-\beta\omega}} = 2\big[1 + n_B(\omega)\big]\chi''(\omega).
\tag{4.9}
$$

This is the **fluctuation-dissipation theorem (FDT)**: the spectrum of equilibrium fluctuations ($S$) is fixed by the dissipative part of the response ($\chi''$). Three consequences we use constantly:

1. **Detailed balance.** Since $\chi''(-\omega) = -\chi''(\omega)$ for $B = A^\dagger$ Hermitian-paired correlators, $S(-\omega) = e^{-\beta\omega}S(\omega)$: neutron energy-loss and energy-gain intensities differ by a Boltzmann factor. Experimentalists use this to calibrate temperature and separate magnetic from nuclear scattering.
2. **Classical limit.** For $\omega\ll T$, $1 + n_B\approx T/\omega$ and $S(\omega) \approx 2T\chi''(\omega)/\omega$. Integrating over frequency with the Kramers-Kronig relation at $\omega = 0$ gives the *static* sum rule $\int\frac{d\omega}{2\pi}S(\omega) = \langle AA^\dagger\rangle \approx T\chi(\omega = 0)$, the classical equipartition statement $\langle|\delta M|^2\rangle = T\chi$.
3. **Neutron cross section.** For magnetic neutron scattering, $d^2\sigma/d\Omega dE \propto |F(\mathbf q)|^2\sum_{\alpha\beta}(\delta_{\alpha\beta} - \hat q_\alpha\hat q_\beta)S^{\alpha\beta}(\mathbf q,\omega)$, so a calculated $\chi''_{\alpha\beta}(\mathbf q,\omega)$ (from RPA, DMFT or ED) is directly comparable to data after multiplying by $2[1+n_B(\omega)]$ and the magnetic form factor. See [Chapter 32](ch32-spectroscopy.md).

!!! warning "Common mistake"
    Comparing a computed $\chi''(\mathbf q,\omega)$ at $T=0$ with a neutron intensity measured at $T$ without the Bose factor. At low energy and finite $T$ the factor $1 + n_B(\omega)\approx T/\omega$ is large and changes the line shape qualitatively, e.g. it turns a linear-in-$\omega$ paramagnon $\chi''$ into a constant intensity.

## 04.4 Density and spin susceptibilities: the Lindhard function

### Derivation from the bubble

Take non-interacting electrons in a single band, $H_0 = \sum_{\mathbf k\sigma}\xi_{\mathbf k}c^\dagger_{\mathbf k\sigma}c_{\mathbf k\sigma}$ with $\xi_{\mathbf k} = \varepsilon_{\mathbf k} - \mu$. The spin-$\sigma$ density operator at wavevector $\mathbf q$ is

$$
\rho_{\sigma}(\mathbf q) = \sum_{\mathbf R}e^{-i\mathbf q\cdot\mathbf R}n_{\mathbf R\sigma} = \sum_{\mathbf k}c^\dagger_{\mathbf k\sigma}c_{\mathbf k+\mathbf q,\sigma}.
$$

We need $C_{\rho\rho}(\mathbf q, i\nu_n) = -\frac{1}{N}\int_0^\beta d\tau\,e^{i\nu_n\tau}\langle T_\tau\rho_\sigma(\mathbf q,\tau)\rho_\sigma(-\mathbf q,0)\rangle$ (normalised per unit cell).

**Step 1: Wick's theorem.** The connected part of $\langle T_\tau c^\dagger_{\mathbf k}(\tau)c_{\mathbf k+\mathbf q}(\tau)c^\dagger_{\mathbf k'}(0)c_{\mathbf k'-\mathbf q}(0)\rangle$ is the single contraction $\langle T_\tau c_{\mathbf k+\mathbf q}(\tau)c^\dagger_{\mathbf k'}(0)\rangle\langle T_\tau c_{\mathbf k'-\mathbf q}(0)c^\dagger_{\mathbf k}(\tau)\rangle$ with one sign from reordering the fermions; momentum conservation sets $\mathbf k' = \mathbf k + \mathbf q$:

$$
C_{\rho\rho}(\mathbf q,\tau) = \frac{1}{N}\sum_{\mathbf k}\mathcal G_{\mathbf k+\mathbf q}(\tau)\,\mathcal G_{\mathbf k}(-\tau),
\qquad \mathcal G_{\mathbf k}(\tau) = -\langle T_\tau c_{\mathbf k}(\tau)c^\dagger_{\mathbf k}\rangle .
$$

**Step 2: Matsubara sum.** With $\mathcal G_{\mathbf k}(i\omega_m) = 1/(i\omega_m - \xi_{\mathbf k})$,

$$
C_{\rho\rho}(\mathbf q, i\nu_n) = \frac{1}{N\beta}\sum_{\mathbf k, m}\frac{1}{i\omega_m - \xi_{\mathbf k}}\,\frac{1}{i\omega_m + i\nu_n - \xi_{\mathbf k+\mathbf q}}.
$$

**Step 3: evaluate the frequency sum** by partial fractions, $\frac{1}{(z-a)(z+i\nu - b)} = \frac{1}{a - b + i\nu}\big[\frac{1}{z-a} - \frac{1}{z+i\nu-b}\big]$, and $\frac{1}{\beta}\sum_m\frac{e^{i\omega_m0^+}}{i\omega_m - a} = f(a)$ with $f(a+ i\nu_n) = f(a)$ for bosonic $\nu_n$:

$$
C_{\rho\rho}(\mathbf q, i\nu_n) = \frac{1}{N}\sum_{\mathbf k}\frac{f(\xi_{\mathbf k}) - f(\xi_{\mathbf k+\mathbf q})}{i\nu_n + \xi_{\mathbf k} - \xi_{\mathbf k+\mathbf q}}.
$$

**Step 4: continue** $i\nu_n\to\omega + i0^+$ and flip the sign ($\chi = -C^R$). The **Lindhard function** per spin and per unit cell is

$$
\chi_0(\mathbf q,\omega) = -\frac{1}{N}\sum_{\mathbf k}\frac{f(\xi_{\mathbf k}) - f(\xi_{\mathbf k+\mathbf q})}{\omega + \xi_{\mathbf k} - \xi_{\mathbf k+\mathbf q} + i0^+}.
\tag{4.10}
$$

In the static limit every term $-(f_{\mathbf k} - f_{\mathbf k+\mathbf q})/(\xi_{\mathbf k} - \xi_{\mathbf k+\mathbf q})$ is non-negative because $f$ is decreasing, so $\chi_0(\mathbf q, 0)\geq 0$. The charge (density) susceptibility of both spins is $2\chi_0$; the longitudinal spin susceptibility is $\chi_{zz} = \frac{1}{4}\cdot 2\chi_0$ for $S^z = \frac12(n_\uparrow - n_\downarrow)$ (or $2\mu_B^2\chi_0$ for the magnetisation $M^z = -\mu_B(n_\uparrow - n_\downarrow)$ with $g = 2$).

### Static limits: compressibility and Pauli susceptibility

At $\mathbf q\to 0$ with $\omega = 0$ (the *static* or thermodynamic limit, taken in this order),

$$
\chi_0(\mathbf q\to 0, 0) = -\frac{1}{N}\sum_{\mathbf k}\frac{\partial f}{\partial\xi_{\mathbf k}} = \frac{\partial n_\sigma}{\partial\mu}\xrightarrow{T\to 0} N_\sigma(E_F),
\tag{4.11}
$$

the density of states per spin per unit cell at the Fermi level. Two thermodynamic quantities follow:

- **Compressibility**: $\partial n/\partial\mu = 2\chi_0(0,0) = 2N_\sigma(E_F)$ for free electrons.
- **Pauli susceptibility**: a Zeeman field $h$ shifts $\xi_{\mathbf k\sigma}\to\xi_{\mathbf k}\mp\mu_B h$, so $M = \mu_B(n_\uparrow - n_\downarrow) = 2\mu_B^2 N_\sigma(E_F)h$, i.e. $\chi_P = 2\mu_B^2N_\sigma(E_F)$, exactly $2\mu_B^2\chi_0(0,0)$.

The opposite order of limits, $\omega\to 0$ after $\mathbf q = 0$, gives zero: at $\mathbf q = 0$ the density operator commutes with $H_0$ (particle number is conserved), so it has no dynamics. This **non-commutativity of limits** is the first of several we meet; the Drude weight below is another.

The lab checks Eq. (4.11) on both test beds: for the square lattice at half filling and $T = 0.1t$ it prints `dn/dmu (finite difference) = 0.263627   chi0(q=0) = 0.263627`, and for kagome `sum_ab chi0_ab(q=0) = 0.862711   dn/dmu = 0.862710`.

### Nesting and van Hove singularities: the square lattice

For the nearest-neighbour square lattice, $\varepsilon_{\mathbf k} = -2t(\cos k_x + \cos k_y)$ and at half filling ($\mu = 0$) the Fermi surface is the square $|k_x| + |k_y| = \pi$. The vector $\mathbf Q = (\pi,\pi)$ satisfies $\varepsilon_{\mathbf k+\mathbf Q} = -\varepsilon_{\mathbf k}$ for *every* $\mathbf k$ (**perfect nesting**). Then Eq. (4.10) at $\omega = 0$ becomes

$$
\chi_0(\mathbf Q, 0) = \frac{1}{N}\sum_{\mathbf k}\frac{1 - 2f(\varepsilon_{\mathbf k})}{2\varepsilon_{\mathbf k}}
= \int d\varepsilon\,\rho(\varepsilon)\frac{\tanh(\beta\varepsilon/2)}{2\varepsilon},
\tag{4.12}
$$

where $\rho(\varepsilon)$ is the DOS per spin per site. The same integral is the BCS gap equation kernel: perfect nesting turns the particle-hole channel into a Cooper-like log. But the square lattice adds a second log: the van Hove singularity at $\varepsilon = 0$ gives $\rho(\varepsilon)\approx\frac{1}{2\pi^2t}\ln\frac{16t}{|\varepsilon|}$. Cutting the $\tanh$ at $|\varepsilon|\sim T$,

$$
\chi_0(\mathbf Q,0)\approx\frac{1}{2\pi^2t}\int_{T}^{4t}\frac{d\varepsilon}{\varepsilon}\ln\frac{16t}{\varepsilon}
= \frac{1}{4\pi^2t}\Big[\ln^2\frac{16t}{T} - \ln^2 4\Big]\simeq\frac{1}{4\pi^2t}\ln^2\frac{A t}{T}.
\tag{4.13}
$$

The lab fits $\chi_0(\mathbf Q,T) = c\ln^2(A/T)$ to its data at $T = 0.1, 0.05, 0.025$ and finds `c = 0.0256  (analytic 1/(4 pi^2) = 0.0253)`. The $\ln^2$ divergence means that any $U>0$ produces an antiferromagnetic instability at a finite mean-field temperature in the half-filled square lattice; we solve that problem exactly at the mean-field level in [Chapter 9](ch09-mean-field.md).

![Square-lattice Lindhard function](../figures/ch04/chi0_square.png)

*Figure 4.1 — Left: static $\chi_0(\mathbf q)$ of the half-filled square lattice at $T = 0.1t$ (the corners are $\mathbf Q = (\pi,\pi)$; the bright ridges are the lines of partial nesting). Right: $\chi_0(\mathbf Q)$ versus $\ln^2(8t/T)$ is a straight line: perfect nesting plus a logarithmic van Hove DOS.*

### The electron gas

For a parabolic band in $d$ dimensions the sum in Eq. (4.10) can be done analytically (Problem 4.2). In 3D, with $x = q/2k_F$,

$$
\chi_0(q, 0) = N_\sigma(E_F)\left[\frac12 + \frac{1 - x^2}{4x}\ln\left|\frac{1+x}{1-x}\right|\right],
\tag{4.14}
$$

which is smooth but has a logarithmic singularity in its derivative at $q = 2k_F$. That singularity is the origin of Friedel oscillations around impurities, of the RKKY interaction between local moments ([Chapter 27](ch27-heavy-fermions.md)), and of Kohn anomalies in phonon spectra. In 2D the static Lindhard function is *flat*, $\chi_0 = N_\sigma(E_F)$ for all $q\le 2k_F$, and in 1D it diverges logarithmically at $2k_F$ (the Peierls instability, Problem 4.3). The general lesson: *instabilities are decided by Fermi-surface geometry (nesting), the density of states (van Hove points), and, in multi-orbital systems, by the orbital make-up of the states that are nested*. The last point is the subject of the next section.

## 04.5 Multi-orbital Lindhard function and form factors

### Derivation

For a lattice with $n_b$ orbitals or sublattices per cell (kagome: $n_b = 3$), the Bloch Hamiltonian $h_{ab}(\mathbf k)$ is diagonalised by $h(\mathbf k)u_n(\mathbf k) = E_n(\mathbf k)u_n(\mathbf k)$, and $c_{\mathbf k a} = \sum_n u_{an}(\mathbf k)\gamma_{\mathbf k n}$. The natural observables are orbital-resolved densities

$$
\rho_a(\mathbf q) = \sum_{\mathbf R}e^{-i\mathbf q\cdot(\mathbf R + \mathbf r_a)}n_{\mathbf R a} = \sum_{\mathbf k}c^\dagger_{\mathbf k a}c_{\mathbf k+\mathbf q,a}.
$$

Repeating Steps 1–4 above with $c_{\mathbf k a} = \sum_n u_{an}\gamma_{\mathbf kn}$ and $\langle\gamma^\dagger_{\mathbf kn}\gamma_{\mathbf kn'}\rangle = \delta_{nn'}f(E_n)$, the bubble acquires four eigenvector factors:

$$
\chi^0_{ab}(\mathbf q,\omega) = -\frac{1}{N}\sum_{\mathbf k}\sum_{nm}
\frac{f(E_n(\mathbf k)) - f(E_m(\mathbf k+\mathbf q))}{\omega + E_n(\mathbf k) - E_m(\mathbf k+\mathbf q) + i0^+}\,
u_{an}(\mathbf k)u^*_{bn}(\mathbf k)\,u_{bm}(\mathbf k+\mathbf q)u^*_{am}(\mathbf k+\mathbf q).
\tag{4.15}
$$

The product of eigenvector components is the **orbital (sublattice) form factor** of the particle-hole pair. Three remarks that matter in practice:

1. **Gauge.** In the atomic gauge, $h(\mathbf k+\mathbf G) = D_{\mathbf G}h(\mathbf k)D^\dagger_{\mathbf G}$ with $(D_{\mathbf G})_{aa} = e^{-i\mathbf G\cdot\mathbf r_a}$, so when $\mathbf k+\mathbf q$ leaves the zone the eigenvectors must be multiplied by $e^{-i\mathbf G\cdot\mathbf r_a}$. The lab does exactly this when it wraps $\mathbf k+\mathbf q$ back onto its grid. Consequently $\chi^0_{ab}(\mathbf q+\mathbf G) = e^{-i\mathbf G\cdot(\mathbf r_a - \mathbf r_b)}\chi^0_{ab}(\mathbf q)$: the *physical* density response $\sum_{ab}\chi^0_{ab}(\mathbf q)$ is **not** periodic in the first Brillouin zone, but has an extended-zone structure (Fig. 4.2, bottom right), as an X-ray or electron scattering experiment would see.
2. **Eigenvalues are gauge invariant.** The eigenvalues of the $n_b\times n_b$ matrix $\chi^0(\mathbf q)$ are periodic. For an on-site Hubbard interaction, the RPA spin susceptibility is $\chi^{s}(\mathbf q) = [1 - U\chi^0(\mathbf q)]^{-1}\chi^0(\mathbf q)$ (matrix inverse; derived in [Chapter 17](ch17-rpa-instabilities.md)), so the instability criterion is $U\lambda_{\max}[\chi^0(\mathbf q)] = 1$. *The largest eigenvalue $\lambda_{\max}(\mathbf q)$, not the band Lindhard function, decides where the instability occurs.*
3. **Trace versus eigenvalue.** $\mathrm{Tr}\,\chi^0$ and $\sum_{ab}\chi^0_{ab}$ are often plotted; they are not what the on-site RPA sees. Use $\lambda_{\max}$ and the corresponding eigenvector (which tells you which sublattices order).

### Kagome: two kinds of van Hove points and sublattice interference

The kagome tight-binding model with $H = -t\sum c^\dagger c$ and $t>0$ (scslib convention: flat band at $+2t$, Dirac points at $K$ at $-t$) has two van Hove energies at the three inequivalent $M$ points: $E = -2t$ (lower) and $E = 0$ (upper). The lab diagonalises $h(\mathbf k_M)$ and prints

```text
eigenvalues at M: [-2.  0.  2.]
sublattice weights |u_a|^2 of the E=-2t state: [0.  0.5 0.5]
sublattice weights |u_a|^2 of the E= 0  state: [1. 0. 0.]
```

At the **upper** van Hove point each $M$-point eigenstate lives on a *single* sublattice ("p-type", for pure), and the three inequivalent $M_1, M_2, M_3$ points carry the three different sublattices. At the **lower** van Hove point the state at $M_1$ lives on the *other two* sublattices with equal weight ("m-type", mixed). This was pointed out by Kiesel and Thomale and has become central to the theory of AV3Sb5 (A = K, Rb, Cs), whose density-functional band structures have van Hove points of both types close to $E_F$.

Now look at Eq. (4.15) at $\mathbf q = \mathbf M_1 - \mathbf M_2$ (which is itself an $M$ vector). The dominant nesting contribution pairs states near $M_1$ with states near $M_2$. At the p-type vHs, $u(\mathbf k_{M_1})$ is non-zero only on sublattice $A$ and $u(\mathbf k_{M_2})$ only on $B$. The form factor for $\chi^0_{aa}$ is $|u_a(M_1)|^2|u_a(M_2)|^2 = 0$ for every $a$, and for $a\neq b$ it contains $u_a(M_1)u_b^*(M_1) = 0$. **The van Hove-to-van Hove contribution to the on-site susceptibility vanishes identically**: the two halves of the nested pair do not live on the same site, and an on-site $U$ cannot scatter between them. This is **sublattice interference**. It suppresses on-site-$U$-driven $M$-point spin order and relatively enhances the role of nearest-neighbour interactions $V$ (which couple different sublattices) — one reason why bond orders and charge orders are natural candidates at the p-type filling ([Chapter 19](ch19-density-waves.md), [Chapter 29](ch29-kagome-metals.md)).

The lab makes this quantitative at $T = 0.02t$ on a $72\times 72$ $k$-grid (converged to better than 1%):

```text
upper vHs (p-type), E_F = 0:  T = 0.02
   naive band Lindhard  chi(Gamma) = 0.8627  chi(M) = 1.0560  ratio M/Gamma = 1.224
   lambda_max[chi0_ab]  chi(Gamma) = 0.3652  chi(M) = 0.3614  ratio M/Gamma = 0.990
lower vHs (m-type), E_F = -2t:  T = 0.02
   naive band Lindhard  chi(Gamma) = 0.8627  chi(M) = 1.0560  ratio M/Gamma = 1.224
   lambda_max[chi0_ab]  chi(Gamma) = 0.2876  chi(M) = 0.3146  ratio M/Gamma = 1.094
```

The "naive band Lindhard function" (Eq. (4.10) for the band that hosts the vHs, ignoring form factors) is the same for both fillings — the two bands are mirror images of each other about $E = -t$ — and shows a 22% nesting enhancement at $M$. With the form factors, the p-type case has **no** enhancement at $M$ ($\lambda_{\max}$ ratio 0.990), while the m-type case keeps part of it (1.094). Note also the absolute scale: the band-only function overestimates the on-site susceptibility by more than a factor of two, so a "Stoner/RPA estimate" based on band DOS alone would grossly overestimate $U_c$-related instabilities.

![Kagome sublattice interference](../figures/ch04/chi0_kagome.png)

*Figure 4.2 — Kagome static susceptibilities at $T = 0.02t$. Top row: p-type (upper) van Hove filling; bottom row: m-type (lower) van Hove filling. Left: band-only Lindhard function; middle: largest eigenvalue of the sublattice matrix $\chi^0_{ab}(\mathbf q)$; the white hexagon is the first Brillouin zone. Top right: cuts along $\Gamma$-K-M-$\Gamma$ (the naive curves for the two fillings coincide). Bottom right: the physical density response $\sum_{ab}\chi^0_{ab}(\mathbf q)$ in extended zones for the p-type case, showing the non-periodic extended-zone structure.*

!!! example "Kagome check"
    In CsV3Sb5 the charge order sets in near 90 K–95 K with a $2\times 2$ in-plane superstructure, i.e. ordering wavevectors at the three $M$ points (see Ortiz *et al.* 2020 and the review literature cited in [Chapter 29](ch29-kagome-metals.md)). Angle-resolved photoemission resolves both p-type and m-type van Hove points near $E_F$ (Kang *et al.*, *Nature Physics* 2022; Hu *et al.*, *Nature Communications* 2022). The multi-orbital Lindhard function is the *first* calculation to do when you build a Wannier model of such a material: it tells you which van Hove point can drive $M$-point order through on-site interactions and which needs off-site ones.

## 04.6 Sum rules for the density response

Sum rules are exact constraints that survive interactions. They are the cheapest and most powerful checks on many-body calculations.

**The f-sum rule (continuum).** Consider $\int\frac{d\omega}{\pi}\,\omega\chi''_{\rho\rho}(\mathbf q,\omega)$ with $\chi''(\omega) = -\mathrm{Im}\,C^R_{\rho_{\mathbf q}\rho_{-\mathbf q}}$. From Eq. (4.7),

$$
\int_{-\infty}^\infty\frac{d\omega}{\pi}\,\omega\chi''(\omega) = \frac{1}{Z}\sum_{mn}e^{-\beta E_n}|(\rho_{\mathbf q})_{nm}|^2(E_m - E_n)(1 - e^{-\beta(E_m-E_n)})
= \big\langle[[\rho_{\mathbf q}, H],\rho_{-\mathbf q}]\big\rangle,
\tag{4.16}
$$

where the last equality follows by writing out the double commutator in the eigenbasis (do it: the two terms of the bracket correspond to the $1$ and $e^{-\beta(E_m - E_n)}$ pieces). For electrons with kinetic energy $p^2/2m$ and *any* density-dependent interaction, only the kinetic term fails to commute with $\rho_{\mathbf q} = \sum_j e^{-i\mathbf q\cdot\mathbf r_j}$, and $[[\rho_{\mathbf q}, H],\rho_{-\mathbf q}] = N_e q^2/m$. Therefore

$$
\int_{-\infty}^{\infty}\frac{d\omega}{\pi}\,\omega\,\chi''_{\rho\rho}(\mathbf q,\omega) = \frac{N_e q^2}{m},
\tag{4.17}
$$

independent of interactions. On a lattice, the double commutator is instead proportional to the expectation value of the kinetic energy along $\mathbf q$ (Problem 4.4 and Section 04.7): spectral weight is *not* conserved when interactions reduce the kinetic energy — this is precisely how optics measures correlation strength.

**Compressibility sum rule.** For a stable system, $\lim_{\mathbf q\to 0}\chi_{\rho\rho}(\mathbf q, 0) = \partial n/\partial\mu$, the compressibility. In an interacting Fermi liquid this is $2N^*(E_F)/(1 + F_0^s)$ ([Chapter 5](ch05-fermi-liquid.md)). Approximate theories (RPA, DMFT with local vertices) satisfy it only if they are *conserving* in the Baym-Kadanoff sense; checking it is a standard test of a new code.

## 04.7 Optical conductivity from the Kubo formula

### Paramagnetic and diamagnetic currents on a lattice

On a lattice the vector potential enters through the Peierls substitution $c^\dagger_ic_j\to c^\dagger_ic_je^{i\int_j^i\mathbf A\cdot d\mathbf l}$. For a uniform $\mathbf A$ this is $h(\mathbf k)\to h(\mathbf k + \mathbf A)$ in the Bloch Hamiltonian (charge absorbed into $\mathbf A$). Expanding to second order,

$$
H(\mathbf A) = H + \sum_\alpha J_\alpha A_\alpha + \frac12\sum_{\alpha\beta}\tau_{\alpha\beta}A_\alpha A_\beta + O(A^3),
\qquad
J_\alpha = \sum_{\mathbf k}c^\dagger_{\mathbf k}\,\partial_\alpha h(\mathbf k)\,c_{\mathbf k},\quad
\tau_{\alpha\beta} = \sum_{\mathbf k}c^\dagger_{\mathbf k}\,\partial_\alpha\partial_\beta h(\mathbf k)\,c_{\mathbf k}.
\tag{4.18}
$$

Here $\partial_\alpha = \partial/\partial k_\alpha$ and the sums include spin. $J_\alpha$ is the **paramagnetic current** and $\tau_{\alpha\beta}$ the **diamagnetic (stress) tensor**, the lattice analogue of $N_e/m$. For a continuum, $h = k^2/2m$ gives $\tau_{\alpha\beta} = \delta_{\alpha\beta}N_e/m$. For nearest-neighbour hopping, each bond $\boldsymbol\delta$ contributes $-t e^{i\mathbf k\cdot\boldsymbol\delta}$ to $h$, so $\partial_x^2$ multiplies it by $-\delta_x^2$: on the square lattice ($\delta_x^2 = 1$ for $x$-bonds, 0 for $y$-bonds) this gives $\tau_{xx} = -K_x$, minus the kinetic energy of the $x$-bonds. The lab checks it: `<tau_xx> = 0.36341 = -<K_x> = 0.36341`.

The physical current is $\mathbf j = -\partial H/\partial\mathbf A = -\mathbf J - \tau\mathbf A$.

### The Kubo formula for $\sigma(\omega)$

Treat $H' = \sum_\alpha J_\alpha A_\alpha(t)$ as the perturbation of Eq. (4.1) with $B = J_\beta$ and $F = A_\beta$. To first order,

$$
\langle j_\alpha\rangle(\omega) = -\langle\tau_{\alpha\beta}\rangle A_\beta(\omega) - C^R_{J_\alpha J_\beta}(\omega)A_\beta(\omega).
$$

With $\mathbf E = -\partial_t\mathbf A$, i.e. $\mathbf A(\omega) = \mathbf E(\omega)/(i\omega)$, and dividing by the volume to get a current density,

$$
\sigma_{\alpha\beta}(\omega) = \frac{i}{V(\omega + i0^+)}\Big[\langle\tau_{\alpha\beta}\rangle + C^R_{J_\alpha J_\beta}(\omega)\Big].
\tag{4.19}
$$

This is exact for any interacting lattice model (interactions enter through the eigenstates in the correlator and the expectation value). For non-interacting bands, using Eq. (4.15) with $A = J_\alpha$, $B = J_\beta$ at $\mathbf q = 0$,

$$
C^R_{J_\alpha J_\beta}(\omega) = 2\sum_{\mathbf k}\sum_{nm}\frac{J^\alpha_{nm}(\mathbf k)J^\beta_{mn}(\mathbf k)\,[f(E_n) - f(E_m)]}{\omega + E_n - E_m + i0^+},
\qquad J^\alpha_{nm} = \langle u_n|\partial_\alpha h|u_m\rangle,
\tag{4.20}
$$

where the factor 2 is spin. (The lab calls this object `chi_JJ`.) Note that at $\mathbf q = 0$ the intraband terms $n = m$ vanish identically, since $f(E_n) - f(E_n) = 0$.

### Drude weight and the regular part

Use $\frac{1}{\omega + i0^+} = P\frac1\omega - i\pi\delta(\omega)$ in Eq. (4.19) for $\alpha = \beta = x$:

$$
\mathrm{Re}\,\sigma_{xx}(\omega) = D\,\delta(\omega) + \sigma^{\rm reg}_{xx}(\omega),
\qquad
D = \frac{\pi}{V}\Big[\langle\tau_{xx}\rangle + \mathrm{Re}\,C^R_{J_xJ_x}(\omega\to 0)\Big],
\qquad
\sigma^{\rm reg}_{xx}(\omega) = -\frac{\mathrm{Im}\,C^R_{J_xJ_x}(\omega)}{V\omega}.
\tag{4.21}
$$

$D$ is the **Drude weight** (charge stiffness). For non-interacting bands at $\mathbf q = 0$, only interband terms survive in $C^R$, and Eq. (4.20) gives

$$
\sigma^{\rm reg}_{xx}(\omega) = \frac{2\pi}{V\omega}\sum_{\mathbf k}\sum_{n\neq m}|J^x_{nm}|^2\,[f(E_n) - f(E_m)]\,\delta(\omega - (E_m - E_n)).
\tag{4.22}
$$

**Intraband form of $D$.** The Drude weight in Eq. (4.21) is a difference of two large terms. A second, independent formula follows from the *effective-mass theorem*: differentiating $E_n = \langle u_n|h|u_n\rangle$ twice and using first-order perturbation theory for $\partial_x u_n$,

$$
\partial_x^2E_n = \langle u_n|\partial_x^2h|u_n\rangle + 2\sum_{m\neq n}\frac{|J^x_{nm}|^2}{E_n - E_m}.
\tag{4.23}
$$

Multiply by $f(E_n)$, sum over $n$ and $\mathbf k$; the second term becomes $\sum_{n\neq m}|J^x_{nm}|^2(f_n - f_m)/(E_n - E_m) = \frac12\mathrm{Re}\,C^R_{JJ}(0)$ (per spin). Hence $\frac{V D}{2\pi} = \sum_{\mathbf k n}f(E_n)\,\partial_x^2E_n$ per spin. Integrating by parts over the Brillouin zone (no boundary terms on a torus),

$$
D = \frac{2\pi}{V}\sum_{\mathbf k n}\Big(-\frac{\partial f}{\partial E_n}\Big)\big(\partial_xE_n\big)^2
= \frac{2\pi}{V}\sum_{\mathbf kn}\delta(E_n - \mu)\,v_{n,x}^2\quad(T\to 0).
\tag{4.24}
$$

The Drude weight of a band metal is a Fermi-surface property: the Fermi-surface average of $v_x^2$ times the DOS. For a parabolic band it reduces to $D = \pi n e^2/m$ (restoring $e$), and $\omega_p^2 = 4D$ in Gaussian units gives the plasma frequency $\omega_p^2 = 4\pi ne^2/m$.

The lab computes Eq. (4.21) (diamagnetic plus interband paramagnetic) and Eq. (4.24) (Fermi surface) for kagome at 0.30 electrons per spin per site ($\mu = -1.6928t$, $T = 0.05t$, $96\times96$ grid):

```text
<tau_xx>/V (diamagnetic)            = 0.700169
interband paramagnetic chi_JJ(0)/V  = -0.477118
Drude weight, Kubo (dia + para)     = 0.700737
Drude weight, Fermi surface v^2 f'  = 0.700737
```

The two agree to six digits. Why so well on a finite grid? The integration-by-parts step uses $\sum_n f(E_n)\partial_xE_n = \partial_x\mathrm{Tr}\,F(h(\mathbf k))$ with $F' = f$, and $\mathrm{Tr}\,F(h(\mathbf k))$ is an analytic periodic function of $\mathbf k$ even through band crossings; the discrete sum of its derivative vanishes exponentially fast in grid size.

### The f-sum rule for the conductivity

Integrate Eq. (4.21) over all frequencies. The regular part gives $-\frac{1}{V}\int d\omega\,\mathrm{Im}\,C^R(\omega)/\omega = -\frac{\pi}{V}\mathrm{Re}\,C^R(0)$ by the Kramers-Kronig relation (4.6) at $\omega = 0$. Adding the Drude term,

$$
\int_{-\infty}^{\infty}d\omega\,\mathrm{Re}\,\sigma_{xx}(\omega) = \frac{\pi}{V}\langle\tau_{xx}\rangle,
\qquad
\int_{0}^{\infty}d\omega\,\mathrm{Re}\,\sigma_{xx}(\omega) = \frac{\pi}{2V}\langle\tau_{xx}\rangle .
\tag{4.25}
$$

This is the **optical f-sum rule** for a lattice model. It is exact with interactions, but the right-hand side is the *interacting* expectation value of the diamagnetic tensor, i.e. essentially the (negative) kinetic energy. In a continuum it becomes the universal $\pi n e^2/2m$. On a lattice, correlations reduce $\langle-K\rangle$ and therefore the total low-energy optical weight; comparing measured weight with the band value, $K_{\rm exp}/K_{\rm band}$, is a standard experimental measure of correlation strength (Basov *et al.*, *Rev. Mod. Phys.* **83**, 471 (2011)).

In the lab, using the *Fermi-surface* Drude weight (so the check is not circular):

```text
int_0^inf sigma_reg dw: exact sum = 0.749455, numerical (broadened) = 0.749731
f-sum rule: D/2 + int sigma_reg = 1.099823   (pi/2) <tau_xx>/V = 1.099823
fraction of the sum rule in the Drude peak: 0.319
```

Only 32% of the kagome optical weight sits in the Drude peak at this filling; the rest is interband, with a strong peak at $\omega\approx 2t$ (Fig. 4.3). In real kagome metals the Drude/interband partition and its temperature dependence across the charge-density-wave transition are measured by infrared spectroscopy; a calculation of this partition from a Wannier model is the first step towards interpreting such data.

![Kagome optical conductivity and f-sum rule](../figures/ch04/optical_kagome.png)

*Figure 4.3 — Kagome at 0.30 electrons per spin per site. Left: bands and chemical potential. Middle: regular (interband) optical conductivity in units of $e^2/\hbar$ (Gaussian broadening $0.04t$) and the Drude weight $D = 0.701$ (arrow). Right: cumulative spectral weight normalised by the f-sum value $\pi\langle\tau_{xx}\rangle/2V$; it saturates at 1 once all interband transitions (up to $6t$) are included.*

!!! warning "Common mistake: the order of limits"
    The Drude weight is the $\omega\to0$ limit taken *at* $\mathbf q = 0$ (uniform field, then slow). The **superfluid weight** $D_s$ is the $\mathbf q\to 0$ limit of the *static* transverse current response (static field, then long wavelength). For a normal metal $D_s = 0$ but $D>0$; for a superconductor both are non-zero; for an insulator both vanish. Scalapino, White and Zhang, *Phys. Rev. B* **47**, 7995 (1993) give the criteria in a form directly usable with QMC data. Mixing the limits is the most common error in computing $D$ numerically.

**Interactions and the Mott insulator.** Kohn (*Phys. Rev.* **133**, A171 (1964)) showed that $D$ can be computed from the ground-state energy's response to a twist $\Phi$ of the boundary conditions, $D\propto\partial^2E_0/\partial\Phi^2$. An insulator — band or Mott — has $D = 0$ because its ground state is insensitive to the twist. A Mott insulator has a large $\langle-K\rangle$ (virtual hopping still lowers the energy) but zero Drude weight: the entire sum-rule weight of Eq. (4.25) moves to the Hubbard bands at $\omega\sim U$. Tracking this transfer is the optical signature of the Mott transition ([Chapter 25](ch25-mott-physics.md)).

## 04.8 Hall conductivity, Berry curvature and TKNN

The antisymmetric part of Eq. (4.19) is the Hall conductivity. For a band insulator ($\mu$ in a gap), the diamagnetic term is symmetric and drops out of $\sigma_{xy} - \sigma_{yx}$, and $C^R_{J_xJ_y}(\omega)$ has no Drude part. Expand Eq. (4.20) to first order in $\omega$:

$$
\sigma_{xy}(\omega\to 0) = \frac{i}{V}\frac{d}{d\omega}C^R_{J_xJ_y}\Big|_{\omega = 0}
= -\frac{i}{V}\sum_{\mathbf k}\sum_{n\neq m}\frac{J^x_{nm}J^y_{mn}(f_n - f_m)}{(E_n - E_m)^2}
$$

per spin. Split the double sum into $f_n$ and $f_m$ pieces and relabel $n\leftrightarrow m$ in the second: it becomes $-\frac{i}{V}\sum_{\mathbf k n}f_n\sum_{m\neq n}\frac{J^x_{nm}J^y_{mn} - J^y_{nm}J^x_{mn}}{(E_n - E_m)^2}$. Define the **Berry curvature**

$$
\Omega_n(\mathbf k) = i\big(\langle\partial_xu_n|\partial_yu_n\rangle - \langle\partial_yu_n|\partial_xu_n\rangle\big)
= -2\,\mathrm{Im}\sum_{m\neq n}\frac{J^x_{nm}J^y_{mn}}{(E_n - E_m)^2},
\tag{4.26}
$$

where the second form uses $\langle u_m|\partial_\alpha u_n\rangle = J^\alpha_{mn}/(E_n - E_m)$ for $m\neq n$. Since $J^x_{mn}J^y_{nm} = (J^x_{nm}J^y_{mn})^*$, the bracket is $2i\,\mathrm{Im}(J^x_{nm}J^y_{mn})$ and the inner sum equals $-i\Omega_n$. Collecting the factors, $\sigma_{xy} = -V^{-1}\sum_{\mathbf kn}f_n\Omega_n$ per spin. Restoring $e$ and $\hbar$ and using $V^{-1}\sum_{\mathbf k}\to\int d^2k/(2\pi)^2$,

$$
\sigma_{xy} = -\frac{e^2}{\hbar}\sum_n\int_{\rm BZ}\frac{d^2k}{(2\pi)^2}f(E_n(\mathbf k))\,\Omega_n(\mathbf k)
= -\frac{e^2}{h}\sum_{n\ \rm filled}C_n,
\qquad C_n = \frac{1}{2\pi}\int_{\rm BZ}d^2k\,\Omega_n(\mathbf k)\in\mathbb Z.
\tag{4.27}
$$

The overall sign depends on conventions (the sign of the charge in the Peierls phase, the orientation of the axes, the sign convention for $\Omega$); the magnitude $e^2/h$ per unit Chern number does not.

This is the **TKNN formula** (Thouless, Kohmoto, Nightingale and den Nijs, *Phys. Rev. Lett.* **49**, 405 (1982)). $C_n$ is an integer because it is the Chern number of the line bundle of Bloch states over the Brillouin-zone torus: $\Omega_n$ is the curl of the Berry connection $\mathcal A_n = i\langle u_n|\nabla_{\mathbf k}u_n\rangle$, and the integral over a closed surface counts the phase windings of the gauge transformation needed to patch $u_n$ smoothly — an integer (Xiao, Chang and Niu, *Rev. Mod. Phys.* **82**, 1959 (2010)).

For a metal, Eq. (4.27) with $f$ at the Fermi level gives the **intrinsic anomalous Hall conductivity** (not quantised), the mechanism behind the giant anomalous Hall effects of the kagome magnets Co3Sn2S2 (Liu *et al.*, *Nature Physics* **14**, 1125 (2018)), Fe3Sn2 (Ye *et al.*, *Nature* **555**, 638 (2018)) and Mn3Sn (Nakatsuji, Kiyohara and Higo, *Nature* **527**, 212 (2015)). In these materials it is a Berry-curvature hot spot near gapped Dirac or Weyl crossings, not a Fermi-surface property, that dominates.

**Kagome with flux.** The lab attaches a phase $e^{i\phi}$ to every nearest-neighbour hop in the cyclic direction $A\to B\to C\to A$ of both up and down triangles (flux $3\phi$ per triangle, $-6\phi$ per hexagon, zero per unit cell), the model of Ohgushi, Murakami and Nagaosa (*Phys. Rev. B* **62**, R6065 (2000)) for spin-chirality-induced Hall effects in kagome magnets. All three bands become isolated (gaps $1.188t$ at $\phi = 0.35$). It computes $C_n$ two ways: from the Kubo/Berry-curvature integral Eq. (4.26)–(4.27), and from the gauge-invariant lattice (link-variable) method of Fukui, Hatsugai and Suzuki (*J. Phys. Soc. Jpn.* **74**, 1674 (2005)), which is an integer on any grid:

```text
band:            1        2        3
C (Kubo/TKNN):  +1.0000  +0.0000  -1.0000
C (link Chern): +1.0000  -0.0000  -1.0000
```

![Kagome Chern bands and quantised Hall conductivity](../figures/ch04/hall_kagome.png)

*Figure 4.4 — Left: kagome bands with a phase $\phi = 0.35$ per bond and their Chern numbers. Right: $\sigma_{xy}(\mu)$ at $T = 0.01t$; it is quantised at $-e^2/h$ (Eq. (4.27), our sign convention) when $\mu$ lies in either gap ($C_1 = 1$ and $C_1 + C_2 = 1$) and is not quantised inside bands.*

!!! tip "Link-variable Chern numbers in your own Wannier code"
    For a Wannier Hamiltonian, compute $U_\mu(\mathbf k) = \langle u_n(\mathbf k)|u_n(\mathbf k + \boldsymbol\delta_\mu)\rangle/|\ldots|$ on a grid, multiply around each plaquette and take the phase. Remember to apply the atomic-gauge phase $e^{-i\mathbf G\cdot\mathbf r_a}$ to links that cross the zone boundary (the lab shows how). The answer is exactly integer for any grid fine enough that no plaquette phase exceeds $\pi$.

## 04.9 Worked examples

**Example 1 — Pauli susceptibility of kagome at a van Hove filling.** At the upper vHs ($\mu = 0$), the DOS diverges logarithmically, so $\chi_0(0,0) = \partial n_\sigma/\partial\mu$ grows as $\ln(t/T)$. The lab's value at $T = 0.02t$ is $0.8627$ per spin per unit cell (three sites). Converting: $\chi_P = 2\mu_B^2\times0.8627/t$ per cell. For $t\approx 0.5$ eV (a typical order for the effective V-$d$ kagome hopping in DFT-derived models) this is about $3.5\,\mu_B^2/\mathrm{eV}$ per cell, a Pauli susceptibility of the same order as a heavy transition-metal paramagnet. The lesson: at a vHs, Stoner-type enhancements are strong even for moderate $U$ — but, by Section 04.5, the *staggered* $M$-point response at the p-type filling is not.

**Example 2 — Why $\lambda_{\max}$ and not the trace.** At $\mathbf q = M$ for the p-type filling the lab prints `diagonal chi0_aa(M) = [0.2402 0.1416 0.2402]`. The diagonal elements differ because the $M_1$ wavevector singles out one sublattice. The trace is $0.622$, but $\lambda_{\max} = 0.361$: the off-diagonal elements are negative and partly cancel. An RPA estimate based on the trace would overestimate the instability by 70%.

**Example 3 — The f-sum rule as a code test.** Before computing $\sigma(\omega)$ from a 30-band Wannier Hamiltonian, compute $\langle\tau_{xx}\rangle$ directly from $\partial_x^2h(\mathbf k)$ (finite differences of the Fourier-interpolated $h$ are fine) and compare with $D + 2\int_0^{\infty}\sigma^{\rm reg}$. An error at the per-cent level usually means an inconsistency between the position operator convention (atomic vs periodic gauge, "tight-binding approximation" for $\mathbf r$) used in $J$ and in $\tau$. This is the same consistency issue that affects orbital Hall and orbital magnetisation calculations from Wannier functions.

## Lab 04 — Lindhard maps, optical sum rules, Kramers-Kronig and TKNN

Run from the repository root:

```bash
python3 code/labs/ch04_linear_response.py
```

It finishes in roughly 15–40 s on one core and writes five figures to `docs/figures/ch04/`. What it does, section by section:

1. **Square lattice.** $\chi_0(\mathbf q)$ of Eq. (4.10) on a $64\times64$ grid at half filling, the compressibility check of Eq. (4.11), and the $\ln^2$ growth of $\chi_0(\mathbf Q)$ of Eq. (4.13) on a $512\times512$ grid (Fig. 4.1).
2. **Kagome, multi-orbital.** The $3\times3$ matrix $\chi^0_{ab}(\mathbf q)$ of Eq. (4.15), with the atomic-gauge phase for wrapped $\mathbf k+\mathbf q$, at both van Hove fillings; maps of $\lambda_{\max}(\mathbf q)$ against the band-only Lindhard function, and the extended-zone density response obtained from $\chi^0_{ab}(\mathbf q+\mathbf G) = e^{-i\mathbf G\cdot(\mathbf r_a - \mathbf r_b)}\chi^0_{ab}(\mathbf q)$ (Fig. 4.2).
3. **Optical conductivity.** Diamagnetic tensor, interband Kubo conductivity, two Drude-weight formulas, f-sum rule (Fig. 4.3).
4. **Kramers-Kronig.** The interband current correlator with Lorentzian broadening $\eta = 0.08t$; its real part reconstructed from its imaginary part by a discrete principal-value integral over $|\omega|<60t$ (Fig. 4.5).
5. **TKNN.** Chern numbers of the kagome flux model, Kubo versus link variables, and $\sigma_{xy}(\mu)$ (Fig. 4.4).

Checks the script asserts (all pass): maximum of $\chi_0$ at $\mathbf Q$; $\chi_0(0) = \partial n/\partial\mu$ to $10^{-6}$ (square and kagome); $\ln^2$ coefficient within 5% of $1/4\pi^2$; p-type vHs is sublattice-pure and m-type is mixed; $M/\Gamma$ ratio of $\lambda_{\max}$ suppressed at the p-type filling; Drude weights agree to $10^{-4}$; f-sum rule to $10^{-4}$; broadened numerical integral within 3% of the exact interband weight; $\langle\tau_{xx}\rangle = -\langle K_x\rangle$ on the square lattice; Kramers-Kronig error below 2% (it prints `9.18e-03`); Chern numbers integer, Kubo = link to 0.02, sum over bands zero.

![Kramers-Kronig check](../figures/ch04/kramers_kronig.png)

*Figure 4.5 — Interband current-current correlator of kagome (0.30 electrons per spin per site, $\eta = 0.08t$): imaginary part, real part computed directly, and real part reconstructed by Kramers-Kronig (dots).*

**What to look for.** In Fig. 4.2 compare the brightness of the $M$ points in the left (band-only) and middle ($\lambda_{\max}$) panels of the top row: the $M$ points are hot in the band-only map and not in the orbital-resolved map. In the bottom row (m-type) they stay moderately hot. In Fig. 4.3, note how slowly the f-sum rule saturates: weight at $\omega\approx 4t$–$6t$ still matters, so a truncated basis or energy window in a realistic calculation will miss part of the sum rule.

!!! tip "Try this"
    1. Move the kagome filling slightly away from the p-type vHs ($\mu = \pm0.2t$) and watch the $\lambda_{\max}$ peak move from $\Gamma$/$M$ to incommensurate positions along $\Gamma$-$M$. Plot the peak position versus $\mu$.
    2. Add a next-nearest-neighbour hopping $t' = -0.1t$ (pass `{1: 1.0, 2: -0.1}` to the Bloch builder after generalising `bloch_vec` to loop over shells). $t'$ destroys the perfect sublattice purity at $M$; quantify how fast the suppression ratio $\lambda_{\max}(M)/\lambda_{\max}(\Gamma)$ recovers.
    3. Replace the flux model by a Haldane-type next-nearest-neighbour phase on the honeycomb lattice and reproduce $C = \pm1$; then make $\mu$ cross a band and observe the non-quantised anomalous Hall conductivity of a Chern metal.

## Quiz

**Q1 (single answer).** The retarded correlation function $C^R_{AB}(\omega)$ is analytic in the upper half of the complex $\omega$ plane because

- **A.** the Hamiltonian is Hermitian.
- **B.** $C^R_{AB}(t)$ vanishes for $t<0$.
- **C.** the system is in thermal equilibrium.
- **D.** $A$ and $B$ are bosonic operators.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $C^R(\omega) = \int_0^\infty dt\,e^{i\omega t}C^R(t)$ only involves $t>0$ because of $\theta(t)$.
    2. For $\mathrm{Im}\,\omega>0$, $|e^{i\omega t}| = e^{-\mathrm{Im}\,\omega\,t}$ decays for $t>0$, so the integral converges and can be differentiated under the integral sign: analyticity.
    3. A, C, D are true in many cases but are not the reason; a non-equilibrium steady state with a causal response is still analytic in the upper half-plane.

**Q2 (multiple answers).** Which of the following are consequences of the fluctuation-dissipation theorem $S(\omega) = 2[1+n_B(\omega)]\chi''(\omega)$?

- **A.** $S(-\omega) = e^{-\beta\omega}S(\omega)$.
- **B.** At $T = 0$, $S(\omega) = 0$ for $\omega<0$.
- **C.** $\chi''(\omega)$ is independent of temperature.
- **D.** For $\omega\ll T$, $S(\omega)\approx 2T\chi''(\omega)/\omega$.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: $\chi''$ is odd, and $1 + n_B(-\omega) = -n_B(\omega) = -e^{-\beta\omega}[1 + n_B(\omega)]$; multiply out to get $S(-\omega) = e^{-\beta\omega}S(\omega)$. True.
    2. B: at $T = 0$ the system cannot give energy to the probe; formally $1 + n_B(\omega)\to\theta(\omega)$. True.
    3. C: false; $\chi''$ itself depends on $T$ through the thermal occupation of states (Eq. (4.7)).
    4. D: $1 + n_B(\omega)\approx T/\omega$ for $|\omega|\ll T$. True.

**Q3 (single answer).** The static Lindhard function of a 2D parabolic band, $\chi_0(q,0)$, for $q<2k_F$ is

- **A.** zero.
- **B.** $N_\sigma(E_F)$, independent of $q$.
- **C.** proportional to $\ln|q - 2k_F|$.
- **D.** proportional to $q^2$.

??? success "Answer and line-by-line reasoning"
    **B.** Problem 4.2 derives $\chi_0 = N_\sigma(E_F)$ for $q\le 2k_F$ and a square-root decrease beyond. The flatness has physical consequences: the 2D RKKY interaction and Friedel oscillations come entirely from the square-root singularity at $2k_F$.

**Q4 (multiple answers).** In the multi-orbital Lindhard function of Eq. (4.15), which statements are correct?

- **A.** Its eigenvalues as a function of $\mathbf q$ are periodic in the reciprocal lattice.
- **B.** $\sum_{ab}\chi^0_{ab}(\mathbf q)$ (atomic gauge) is periodic in the first Brillouin zone.
- **C.** For on-site $U$, the RPA instability condition is $U\lambda_{\max}[\chi^0(\mathbf q)] = 1$.
- **D.** At $\mathbf q = 0$, $\sum_{ab}\chi^0_{ab}$ equals $\partial n_\sigma/\partial\mu$ per unit cell.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: $\chi^0(\mathbf q+\mathbf G) = D_{\mathbf G}\chi^0(\mathbf q)D^\dagger_{\mathbf G}$ is a unitary transformation, so eigenvalues are unchanged. True.
    2. B: the phases $e^{-i\mathbf G\cdot(\mathbf r_a - \mathbf r_b)}$ change the sum; the physical density response has an extended-zone structure (Fig. 4.2, bottom right). False.
    3. C: the RPA geometric series $\chi^0 + \chi^0U\chi^0 + \ldots = [1 - U\chi^0]^{-1}\chi^0$ diverges when an eigenvalue of $U\chi^0$ reaches 1. True.
    4. D: $\sum_{ab}u_{an}u^*_{bn}u_{bm}u^*_{am} = |\sum_a u^*_{am}u_{an}|^2 = \delta_{nm}$ at $\mathbf q = 0$, leaving $-\sum f'$. True (the lab checks it).

**Q5 (single answer).** At the upper (p-type) van Hove filling of the nearest-neighbour kagome model, the contribution of scattering between two inequivalent $M$ points to the *on-site* particle-hole susceptibility is

- **A.** maximal, because these states are perfectly nested.
- **B.** zero, because the two states live on different sublattices.
- **C.** zero, because the two states have different energies.
- **D.** negative.

??? success "Answer and line-by-line reasoning"
    **B.** Both states are at $E = 0$ and they are nested, so A would be right for the band-only function, but the form factor $u_a(M_1)u_b^*(M_1)u_b(M_2)u_a^*(M_2)$ vanishes for every $a, b$ because $u(M_1)$ and $u(M_2)$ have disjoint sublattice support. C is false (same energy). D is false: $\lambda_{\max}$ is positive.

**Q6 (multiple answers).** Which statements about the optical f-sum rule on a lattice are true?

- **A.** $\int_0^\infty\mathrm{Re}\,\sigma_{xx}d\omega = \frac{\pi}{2V}\langle\tau_{xx}\rangle$ holds with interactions.
- **B.** The right-hand side is the same with and without interactions.
- **C.** For nearest-neighbour hopping on the square lattice, $\langle\tau_{xx}\rangle = -\langle K_x\rangle$.
- **D.** In a Mott insulator, the integral is zero.

??? success "Answer and line-by-line reasoning"
    **A and C.**

    1. A: the derivation used only Eq. (4.19) and Kramers-Kronig. True.
    2. B: $\langle\tau_{xx}\rangle$ is evaluated in the interacting state and is reduced by correlations. False.
    3. C: $\partial_x^2$ of $-te^{ik_x}$ is $te^{ik_x}$, so $\tau_{xx}$ is minus the $x$-bond kinetic energy. True.
    4. D: the Drude weight vanishes but the weight moves to the Hubbard bands at $\omega\sim U$; the integral equals $\pi\langle-K_x\rangle/2V>0$. False.

**Q7 (single answer).** The Drude weight of a non-interacting multi-band metal can be written as a Fermi-surface integral of $v_x^2$ because

- **A.** interband transitions do not exist at $\mathbf q = 0$.
- **B.** the diamagnetic term vanishes in a metal.
- **C.** the interband paramagnetic term cancels the non-Fermi-surface part of the diamagnetic term via the effective-mass theorem.
- **D.** the Drude weight is defined as the intraband part by convention.

??? success "Answer and line-by-line reasoning"
    **C.** Eq. (4.23) expresses $\langle u_n|\partial^2_xh|u_n\rangle$ as $\partial^2_xE_n$ minus interband terms; these cancel the interband $\mathrm{Re}\,C^R(0)$ in Eq. (4.21) exactly, leaving $\sum f\partial_x^2E$, which integrates by parts to the Fermi-surface form. A and B are false (the lab shows both terms are large: $0.700$ and $-0.477$). D is false: $D$ is defined by Eq. (4.21).

**Q8 (multiple answers).** Which are true for the TKNN formula?

- **A.** It requires the Fermi level to lie in a gap for $\sigma_{xy}$ to be quantised.
- **B.** The Chern numbers of all bands of a finite tight-binding model sum to zero.
- **C.** The Berry curvature is gauge invariant while the Berry connection is not.
- **D.** A band with $C\neq0$ can be described by exponentially localised, symmetric Wannier functions.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: with $\mu$ in a band, $\sigma_{xy}$ is the (non-quantised) Fermi-sea integral of $\Omega$. True.
    2. B: the sum of all bands is the Chern number of the trivial bundle $\mathbb C^{n_b}$ over the torus. True; the lab asserts it.
    3. C: under $u\to e^{i\theta(\mathbf k)}u$, $\mathcal A\to\mathcal A - \nabla\theta$, while $\Omega = \nabla\times\mathcal A$ is unchanged. True.
    4. D: a non-zero Chern number is the obstruction to a smooth periodic gauge, hence to exponentially localised Wannier functions for that band alone. False.

**Q9 (single answer).** A paramagnetic insulator with a large gap $\Delta$ but strong virtual hopping (a Mott insulator) has

- **A.** $D>0$ and $\langle-K\rangle = 0$.
- **B.** $D = 0$ and $\langle-K\rangle>0$.
- **C.** $D = 0$ and $\langle-K\rangle = 0$.
- **D.** $D>0$ and $\langle-K\rangle>0$.

??? success "Answer and line-by-line reasoning"
    **B.** Insulators have $D = 0$ (Kohn: no sensitivity to twisted boundary conditions). But virtual hopping processes of order $t^2/U$ lower the energy, so the kinetic energy is negative and $\langle\tau\rangle>0$; the sum-rule weight sits at $\omega\sim U$.

**Q10 (multiple answers).** The static susceptibility of the half-filled square lattice at $\mathbf Q = (\pi,\pi)$ diverges as $T\to0$ because of

- **A.** perfect nesting, $\varepsilon_{\mathbf k+\mathbf Q} = -\varepsilon_{\mathbf k}$.
- **B.** the logarithmic van Hove singularity at $E_F$.
- **C.** the Pauli principle.
- **D.** Galilean invariance.

??? success "Answer and line-by-line reasoning"
    **A and B.** Nesting alone (with a constant DOS) gives a single $\ln(1/T)$, as in BCS; the van Hove DOS $\propto\ln(1/|\varepsilon|)$ multiplies it into $\ln^2(1/T)$, Eq. (4.13). C and D are irrelevant (and there is no Galilean invariance on a lattice).

**Q11 (single answer).** You compute $\sigma(\omega)$ from a Wannier model and find $D + 2\int_0^\infty\sigma^{\rm reg}d\omega$ is 8% larger than $\pi\langle\tau_{xx}\rangle/V$. The most likely cause is

- **A.** a missing Bose factor.
- **B.** an inconsistent definition of the current operator (position convention) between $J$ and $\tau$, or a truncated frequency window.
- **C.** the violation of causality by the Wannier model.
- **D.** the absence of interactions.

??? success "Answer and line-by-line reasoning"
    **B.** The sum rule is an identity once $J = \partial h$ and $\tau = \partial^2h$ are derived from the *same* $h(\mathbf k)$ with the same embedding of orbital positions, and the frequency integral covers all transitions. A applies to scattering, not conductivity; C is impossible for a Hermitian model; D is irrelevant (the identity holds for free electrons too).

## Practice problems

### Problem 4.1 — Positivity and the static susceptibility  (difficulty: ★☆☆)

Using the Lehmann representation, show that for any operator $A$ the static susceptibility $\chi_{AA^\dagger}(\omega = 0) = -C^R_{AA^\dagger}(0)$ is real and non-negative.

??? success "Solution (line by line)"
    **Step 1.** From Eq. (4.5) at $\omega = 0$ with $B = A^\dagger$, $A_{nm}B_{mn} = |A_{nm}|^2$:

    $$
    C^R(0) = \frac1Z\sum_{mn}|A_{nm}|^2\frac{e^{-\beta E_n} - e^{-\beta E_m}}{E_n - E_m + i0^+}.
    $$

    **Step 2.** For $E_n\neq E_m$ the $i0^+$ can be dropped; the fraction $(e^{-\beta E_n} - e^{-\beta E_m})/(E_n - E_m)$ is negative because $e^{-\beta E}$ is a decreasing function of $E$.

    **Step 3.** For $E_n = E_m$ the numerator vanishes exactly, so these terms do not contribute (the static isothermal susceptibility additionally contains them as $\beta|A_{nm}|^2e^{-\beta E_n}$, which is also non-negative; that is the difference between the Kubo and isothermal susceptibilities).

    **Step 4.** Hence

    $$
    \boxed{\chi_{AA^\dagger}(0) = \frac1Z\sum_{E_n\neq E_m}|A_{nm}|^2\frac{e^{-\beta E_n} - e^{-\beta E_m}}{E_m - E_n}\geq 0.}
    $$

    **Sanity check.** For $A = \rho_{\mathbf q}$ of free electrons this reduces to the Lindhard function of Eq. (4.10) at $\omega = 0$, term by term non-negative.

### Problem 4.2 — The 2D Lindhard function  (difficulty: ★★☆)

For a 2D parabolic band $\xi_k = k^2/2m - \mu$ at $T = 0$, show that $\chi_0(q,0) = N_\sigma(E_F)$ for $q\le 2k_F$ and $\chi_0(q,0) = N_\sigma(E_F)\big[1 - \sqrt{1 - (2k_F/q)^2}\big]$ for $q>2k_F$, where $N_\sigma(E_F) = m/2\pi$ per unit area.

??? success "Solution (line by line)"
    **Step 1.** Symmetrise Eq. (4.10) at $\omega = 0$ by relabelling $\mathbf k\to-\mathbf k-\mathbf q$ in the second term:

    $$
    \chi_0(q) = 2\int\frac{d^2k}{(2\pi)^2}\frac{f(\xi_{\mathbf k})}{\xi_{\mathbf k+\mathbf q} - \xi_{\mathbf k}},\qquad
    \xi_{\mathbf k+\mathbf q} - \xi_{\mathbf k} = \frac{q^2 + 2kq\cos\theta}{2m}.
    $$

    **Step 2.** Angular integral, using $\int_0^{2\pi}\frac{d\theta}{a + b\cos\theta} = \frac{2\pi}{\sqrt{a^2 - b^2}}\,\mathrm{sign}(a)$ for $|a|>|b|$ and the principal value $0$ for $|a|<|b|$, with $a = q^2$, $b = 2kq$:

    $$
    \int_0^{2\pi}\frac{d\theta}{q^2 + 2kq\cos\theta} = \frac{2\pi}{q\sqrt{q^2 - 4k^2}}\ \ (k<q/2),\qquad 0\ \ (k>q/2).
    $$

    **Step 3.** Radial integral over the Fermi sea $k<k_F$:

    $$
    \chi_0(q) = \frac{2\cdot 2m}{(2\pi)^2}\int_0^{\min(k_F, q/2)}k\,dk\,\frac{2\pi}{q\sqrt{q^2 - 4k^2}}
    = \frac{2m}{\pi q}\cdot\frac{1}{4}\Big[q - \sqrt{q^2 - 4\min(k_F,q/2)^2}\Big].
    $$

    (Use $\int k\,dk/\sqrt{q^2 - 4k^2} = -\frac14\sqrt{q^2 - 4k^2}$.)

    **Step 4.** If $q\le 2k_F$ the upper limit is $q/2$ and the square root vanishes: $\chi_0 = \frac{2m}{\pi q}\frac{q}{4} = \frac{m}{2\pi}$. If $q>2k_F$:

    $$
    \boxed{\chi_0(q,0) = \frac{m}{2\pi}\Big[1 - \theta(q - 2k_F)\sqrt{1 - (2k_F/q)^2}\Big].}
    $$

    **Sanity check.** $q\to0$ gives $m/2\pi = N_\sigma(E_F)$, the compressibility; $q\to\infty$ gives $\chi_0\approx\frac{m}{2\pi}\frac{2k_F^2}{q^2} = \frac{2n_\sigma}{q^2/2m}$ with $n_\sigma = k_F^2/4\pi$: each occupied state contributes $2/(q^2/2m)$ (two denominators, $\pm\mathbf q$), as expected when the excitation energy is dominated by the recoil $q^2/2m$.

### Problem 4.3 — Peierls divergence in 1D  (difficulty: ★★☆)

For a 1D band linearised near $\pm k_F$ with velocity $v_F$, show that $\chi_0(2k_F, 0)\approx\frac{1}{2\pi v_F}\ln\frac{c\,\Lambda}{T}$ per spin per unit length, where $\Lambda$ is an energy cutoff and $c$ a number of order one. Compare the prefactor with $\chi_0(q\to0) = N_\sigma(E_F)$.

??? success "Solution (line by line)"
    **Step 1.** Near $k = -k_F + p$, $\xi_k\approx -v_Fp$; then $k + 2k_F = k_F + p$ has $\xi\approx +v_Fp$. So $\xi_{k+2k_F} = -\xi_k$: the left Fermi point is perfectly nested onto the right one.

    **Step 2.** Only $k$ near $-k_F$ contributes a singular term (for $k$ near $+k_F$, $k+2k_F$ is far from the Fermi sea's edge). With $\xi_{k+Q} = -\xi_k$ the summand of Eq. (4.10) is $[f(\xi) - f(-\xi)]/(-2\xi) = \tanh(\xi/2T)/(2\xi)$.

    **Step 3.** Convert $\int dp/2\pi = \int d\xi/(2\pi v_F)$ over $|\xi|<\Lambda$; the integrand is even:

    $$
    \chi_0(2k_F) = \frac{1}{2\pi v_F}\int_{-\Lambda}^{\Lambda}d\xi\,\frac{\tanh(\xi/2T)}{2\xi} = \frac{1}{2\pi v_F}\int_0^{\Lambda}d\xi\,\frac{\tanh(\xi/2T)}{\xi}.
    $$

    **Step 4.** The integral is the BCS one, $\int_0^\Lambda\frac{\tanh(x/2T)}{x}dx = \ln\frac{2e^{\gamma}\Lambda}{\pi T}$ for $\Lambda\gg T$ ($\gamma$ is Euler's constant):

    $$
    \boxed{\chi_0(2k_F,0) = \frac{1}{2\pi v_F}\ln\frac{2e^\gamma\Lambda}{\pi T}\approx\frac{N_\sigma(E_F)}{2}\ln\frac{1.13\,\Lambda}{T},\qquad N_\sigma(E_F) = \frac{1}{\pi v_F}.}
    $$

    **Sanity check.** The exact 1D free-electron result $\chi_0(q) = \frac{m}{\pi q}\ln\big|\frac{q + 2k_F}{q - 2k_F}\big|$ gives $N_\sigma(E_F) = m/\pi k_F$ at $q\to0$ and $\frac{1}{2\pi v_F}\ln\frac{4k_F}{|q - 2k_F|}$ near $2k_F$: the same prefactor $N_\sigma/2$, because only one of the two Fermi points is the "particle" side of each nested pair. Any electron-phonon coupling then gives a Peierls transition at $T_P\sim\Lambda e^{-1/\lambda}$, the particle-hole analogue of BCS, which is why quasi-1D metals are charge-density-wave prone ([Chapter 19](ch19-density-waves.md)).

### Problem 4.4 — Lattice f-sum rule for the density response  (difficulty: ★★☆)

For the single-band tight-binding model $H = \sum_{\mathbf k}\varepsilon_{\mathbf k}c^\dagger_{\mathbf k}c_{\mathbf k}$ plus any density-density interaction, show that $\langle[[\rho_{\mathbf q},H],\rho_{-\mathbf q}]\rangle = \sum_{\mathbf k}\langle n_{\mathbf k}\rangle(\varepsilon_{\mathbf k+\mathbf q} + \varepsilon_{\mathbf k-\mathbf q} - 2\varepsilon_{\mathbf k})$, and that for small $\mathbf q$ along $x$ with nearest-neighbour hopping on the square lattice this equals $q^2\langle\tau_{xx}\rangle = -q^2\langle K_x\rangle$.

??? success "Solution (line by line)"
    **Step 1.** Density-density interactions commute with $\rho_{\mathbf q}$, so only the kinetic term matters. With $\rho_{\mathbf q} = \sum_{\mathbf k}c^\dagger_{\mathbf k}c_{\mathbf k+\mathbf q}$ and $[c^\dagger_ac_b, c^\dagger_cc_d] = \delta_{bc}c^\dagger_ac_d - \delta_{ad}c^\dagger_cc_b$:

    $$
    [\rho_{\mathbf q},H] = \sum_{\mathbf k}(\varepsilon_{\mathbf k+\mathbf q} - \varepsilon_{\mathbf k})c^\dagger_{\mathbf k}c_{\mathbf k+\mathbf q}.
    $$

    **Step 2.** Commute again with $\rho_{-\mathbf q} = \sum_{\mathbf p}c^\dagger_{\mathbf p}c_{\mathbf p-\mathbf q}$:

    $$
    [[\rho_{\mathbf q},H],\rho_{-\mathbf q}] = \sum_{\mathbf k}(\varepsilon_{\mathbf k+\mathbf q} - \varepsilon_{\mathbf k})\big(c^\dagger_{\mathbf k}c_{\mathbf k} - c^\dagger_{\mathbf k+\mathbf q}c_{\mathbf k+\mathbf q}\big).
    $$

    **Step 3.** Shift $\mathbf k\to\mathbf k - \mathbf q$ in the second term and take the expectation value:

    $$
    \boxed{\langle[[\rho_{\mathbf q},H],\rho_{-\mathbf q}]\rangle = \sum_{\mathbf k}\langle n_{\mathbf k}\rangle\big(\varepsilon_{\mathbf k+\mathbf q} + \varepsilon_{\mathbf k-\mathbf q} - 2\varepsilon_{\mathbf k}\big).}
    $$

    **Step 4.** For small $\mathbf q = q\hat x$: $\varepsilon_{\mathbf k+\mathbf q} + \varepsilon_{\mathbf k-\mathbf q} - 2\varepsilon_{\mathbf k}\approx q^2\partial_x^2\varepsilon_{\mathbf k}$, so the right side is $q^2\sum\langle n_{\mathbf k}\rangle\partial_x^2\varepsilon_{\mathbf k} = q^2\langle\tau_{xx}\rangle$. For $\varepsilon = -2t(\cos k_x + \cos k_y)$, $\partial_x^2\varepsilon = 2t\cos k_x$, which is minus the $x$-part of $\varepsilon$, giving $-q^2\langle K_x\rangle$.

    **Sanity check.** For a parabolic band $\partial_x^2\varepsilon = 1/m$ and we recover $N_eq^2/m$ of Eq. (4.17). On the lattice, at the band bottom (low density) $2t\cos k_x\approx 2t = 1/m^*$ with $m^* = 1/2t$, consistent.

### Problem 4.5 — Drude weight of the 1D chain  (difficulty: ★☆☆)

For spinful electrons on a chain with $\varepsilon_k = -2t\cos k$ (lattice constant 1) at $T = 0$ and Fermi wavevector $k_F$, compute $D$ (a) from the Fermi-surface formula (4.24) and (b) from $D = \pi\langle\tau_{xx}\rangle/V$ (single band, no interband terms). Show they agree.

??? success "Solution (line by line)"
    **Step 1 (a).** $v_k = 2t\sin k$. With $V = N$ and $\frac1N\sum_k\to\int\frac{dk}{2\pi}$:

    $$
    D = 2\pi\int\frac{dk}{2\pi}\delta(\varepsilon_k - \mu)v_k^2 = \sum_{k=\pm k_F}\frac{v_{k}^2}{|v_{k}|} = 2v_F = 4t\sin k_F.
    $$

    **Step 2 (b).** $\partial_k^2\varepsilon_k = 2t\cos k$. Both spins:

    $$
    \frac{\pi}{N}\langle\tau\rangle = \pi\cdot 2\int_{-k_F}^{k_F}\frac{dk}{2\pi}2t\cos k = \frac{2\pi}{2\pi}\cdot 4t\sin k_F = 4t\sin k_F.
    $$

    **Step 3.**

    $$
    \boxed{D = 4t\sin k_F = 2v_F}
    $$

    from both routes.

    **Sanity check.** $D\to0$ for an empty ($k_F = 0$) or full ($k_F = \pi$) band, and is maximal at half filling, where $\langle-K\rangle$ is maximal. For the interacting half-filled Hubbard chain, $D = 0$ for any $U>0$ (Mott insulator) even though $\langle-K\rangle>0$.

### Problem 4.6 — Drude model, Kramers-Kronig and the sum rule  (difficulty: ★☆☆)

The Drude conductivity is $\sigma(\omega) = \frac{D}{\pi}\frac{1}{\Gamma - i\omega}$. Show that (a) it is analytic in the upper half-plane, (b) $\int_{-\infty}^\infty\mathrm{Re}\,\sigma\,d\omega = D$, and (c) $\mathrm{Re}\,\sigma\to D\delta(\omega)$ as $\Gamma\to0$.

??? success "Solution (line by line)"
    **Step 1.** The only pole is at $\omega = -i\Gamma$, in the lower half-plane for $\Gamma>0$: analytic above. Causal.

    **Step 2.** $\mathrm{Re}\,\sigma = \frac{D}{\pi}\frac{\Gamma}{\Gamma^2 + \omega^2}$, and $\int_{-\infty}^\infty\frac{\Gamma\,d\omega}{\Gamma^2 + \omega^2} = \pi$. Hence

    $$
    \boxed{\int_{-\infty}^{\infty}\mathrm{Re}\,\sigma(\omega)\,d\omega = D.}
    $$

    **Step 3.** $\frac{1}{\pi}\frac{\Gamma}{\Gamma^2 + \omega^2}$ is a normalised Lorentzian of width $\Gamma$, which tends to $\delta(\omega)$.

    **Sanity check.** Scattering redistributes the Drude weight over a width $\Gamma$ but does not change it: in Eq. (4.25), only $\langle\tau\rangle$ fixes the total. Weak impurity scattering cannot change the kinetic energy at first order.

### Problem 4.7 — Interband conductivity of a massive Dirac cone  (difficulty: ★★★)

For $h(\mathbf k) = v(k_x\sigma_x + k_y\sigma_y) + m\sigma_z$ with $\mu$ in the gap and $T = 0$, show that per cone and per spin

$$
\mathrm{Re}\,\sigma_{xx}(\omega) = \frac{e^2}{16\hbar}\Big(1 + \frac{4m^2}{\omega^2}\Big)\theta(\omega - 2|m|).
$$

??? success "Solution (line by line)"
    **Step 1.** Eigenvalues $\pm\varepsilon$, $\varepsilon = \sqrt{v^2k^2 + m^2}$. The current vertex is $J_x = e\,\partial_xh = ev\sigma_x$.

    **Step 2.** For $h = \mathbf d\cdot\boldsymbol\sigma$, $|\langle+|\sigma_x|-\rangle|^2 = 1 - d_x^2/|\mathbf d|^2$. Here $d_x = vk\cos\phi$:

    $$
    |J^x_{-+}|^2 = e^2v^2\Big(1 - \frac{v^2k^2\cos^2\phi}{\varepsilon^2}\Big).
    $$

    **Step 3.** Eq. (4.22) per spin (drop the factor 2), with $f_- = 1$, $f_+ = 0$, $E_+ - E_- = 2\varepsilon$:

    $$
    \mathrm{Re}\,\sigma = \frac{\pi}{\omega}\int\frac{k\,dk\,d\phi}{(2\pi)^2}e^2v^2\Big(1 - \frac{v^2k^2\cos^2\phi}{\varepsilon^2}\Big)\delta(\omega - 2\varepsilon).
    $$

    **Step 4.** Angular average $\int_0^{2\pi}d\phi\cos^2\phi = \pi$:

    $$
    \mathrm{Re}\,\sigma = \frac{\pi e^2v^2}{\omega}\frac{1}{2\pi}\int k\,dk\Big(1 - \frac{v^2k^2}{2\varepsilon^2}\Big)\delta(\omega - 2\varepsilon).
    $$

    **Step 5.** Change variables: $k\,dk = \varepsilon\,d\varepsilon/v^2$, $\delta(\omega - 2\varepsilon) = \frac12\delta(\varepsilon - \omega/2)$, and $v^2k^2 = \varepsilon^2 - m^2$:

    $$
    \mathrm{Re}\,\sigma = \frac{e^2}{2\omega}\cdot\frac{\varepsilon}{2}\cdot\frac{\varepsilon^2 + m^2}{2\varepsilon^2}\Big|_{\varepsilon = \omega/2} = \frac{e^2}{2\omega}\cdot\frac{\omega}{4}\cdot\frac12\Big(1 + \frac{4m^2}{\omega^2}\Big).
    $$

    **Step 6.** Restoring $\hbar$:

    $$
    \boxed{\mathrm{Re}\,\sigma_{xx}(\omega) = \frac{e^2}{16\hbar}\Big(1 + \frac{4m^2}{\omega^2}\Big)\theta(\omega - 2|m|).}
    $$

    **Sanity check.** For $m = 0$, four cones (two valleys, two spins) give $e^2/4\hbar$, the universal optical conductivity of graphene. At threshold $\omega = 2|m|$ the conductivity jumps to $e^2/8\hbar$: a step, not a square-root onset, because the joint DOS of a 2D massive Dirac cone is constant. The gapped Dirac points of kagome Fe3Sn2 and Co3Sn2S2 give exactly such steps on top of the interband background.

### Problem 4.8 — Hall conductivity of a massive Dirac cone  (difficulty: ★★☆)

For the same $h(\mathbf k)$, show that the Berry curvature of the lower band is $\Omega_-(\mathbf k) = \frac{mv^2}{2\varepsilon^3}$ (in the convention of Eq. (4.26), up to an overall sign that depends on orientation) and that $\int\frac{d^2k}{2\pi}\Omega_- = \frac12\mathrm{sign}(m)$.

??? success "Solution (line by line)"
    **Step 1.** For a two-band $h = \mathbf d\cdot\boldsymbol\sigma$, the standard result (from Eq. (4.26) with $J^\alpha = \partial_\alpha\mathbf d\cdot\boldsymbol\sigma$) is $\Omega_\mp = \pm\frac{1}{2}\hat{\mathbf d}\cdot(\partial_x\hat{\mathbf d}\times\partial_y\hat{\mathbf d})$.

    **Step 2.** With $\mathbf d = (vk_x, vk_y, m)$: $\partial_x\mathbf d = (v,0,0)$, $\partial_y\mathbf d = (0,v,0)$, $\mathbf d\cdot(\partial_x\mathbf d\times\partial_y\mathbf d) = mv^2$, and $\hat{\mathbf d}\cdot(\partial_x\hat{\mathbf d}\times\partial_y\hat{\mathbf d}) = \mathbf d\cdot(\partial_x\mathbf d\times\partial_y\mathbf d)/|\mathbf d|^3$:

    $$
    \Omega_- = \frac{mv^2}{2\varepsilon^3}.
    $$

    **Step 3.** Integrate with $d^2k = 2\pi k\,dk$ and $k\,dk = \varepsilon\,d\varepsilon/v^2$:

    $$
    \int\frac{d^2k}{2\pi}\Omega_- = \int_{|m|}^\infty\varepsilon\,d\varepsilon\frac{m}{2\varepsilon^3} = \frac{m}{2|m|}.
    $$

    $$
    \boxed{\frac{1}{2\pi}\int d^2k\,\Omega_- = \tfrac12\mathrm{sign}(m).}
    $$

    **Sanity check.** A single Dirac cone carries half a Chern number; a lattice model always has an even number of cones (fermion doubling) and the halves add to an integer. In the kagome flux model of the lab, the gapped Dirac cones at $K$ and $K'$ have the same sign of mass and together give $|C| = 1$ for the bottom band.

### Problem 4.9 — The $\ln^2$ coefficient  (difficulty: ★★☆)

Using $\rho(\varepsilon) = \frac{1}{2\pi^2t}\ln\frac{16t}{|\varepsilon|}$ and approximating $\tanh(\varepsilon/2T)/\varepsilon\approx\theta(\varepsilon - aT)/\varepsilon$, derive the coefficient $c$ in $\chi_0(\mathbf Q,T)\approx c\ln^2(A t/T)$ and explain why fitting $\sqrt{\chi_0}$ against $\ln(1/T)$ is a better way to extract $c$ from data than fitting $\chi_0$ against $\ln^2(1/T)$.

??? success "Solution (line by line)"
    **Step 1.** By symmetry of $\rho$, Eq. (4.12) is $\chi_0 = \int_0^{4t}d\varepsilon\,\rho(\varepsilon)\tanh(\varepsilon/2T)/\varepsilon\approx\frac{1}{2\pi^2t}\int_{aT}^{4t}\frac{d\varepsilon}{\varepsilon}\ln\frac{16t}{\varepsilon}$.

    **Step 2.** Substitute $u = \ln(16t/\varepsilon)$, $d\varepsilon/\varepsilon = -du$:

    $$
    \chi_0\approx\frac{1}{2\pi^2t}\int_{\ln 4}^{\ln(16t/aT)}u\,du = \frac{1}{4\pi^2t}\Big[\ln^2\frac{16t}{aT} - \ln^24\Big].
    $$

    **Step 3.** $\boxed{c = \dfrac{1}{4\pi^2t}\approx 0.0253/t.}$

    **Step 4.** Write $\ln^2(At/T) = \ln^2(1/T) + 2\ln A\ln(1/T) + \ln^2A$. The cross term is comparable to the leading term at accessible temperatures ($\ln A\approx 3$, $\ln(1/T)\approx 3$), so a straight-line fit of $\chi_0$ against $\ln^2(1/T)$ gives roughly *twice* $c$ (try it with the lab's numbers: the local slope is about $0.05$). By contrast $\sqrt{\chi_0} = \sqrt c\,[\ln(1/T) + \ln A]$ is exactly linear in $\ln(1/T)$, and its slope squared is $c$; the lab gets $0.0256$.

    **Sanity check.** Units: $c$ has units of 1/energy, like a DOS. Subleading logs are a generic trap in fitting "$\ln^2$" or "$T\ln T$" laws to finite-temperature data, e.g. in strange-metal phenomenology.

### Problem 4.10 — Sublattice purity at the three M points  (difficulty: ★★☆)

For the kagome model of scslib, show that at the $M$ point $\mathbf k = \frac12(\mathbf b_1 + \mathbf b_2) = (\pi,\pi/\sqrt3)$ the eigenvector with $E = 0$ is localised on one sublattice, and identify which sublattice for each of the three $M$ points. Conclude that the on-site form factor for scattering $M_i\to M_j$ ($i\neq j$) at the upper vHs vanishes.

??? success "Solution (line by line)"
    **Step 1.** In the atomic gauge, $h_{ab}(\mathbf k) = -2t\cos(\mathbf k\cdot\boldsymbol\delta_{ab})$ for $a\neq b$, where $\boldsymbol\delta_{ab} = \mathbf r_b - \mathbf r_a$ is the NN vector inside the up-triangle ($|\boldsymbol\delta| = \frac12$), and $h_{aa} = 0$.

    **Step 2.** With scslib's $\mathbf r_A = (0,0)$, $\mathbf r_B = (\frac12, 0)$, $\mathbf r_C = (\frac14,\frac{\sqrt3}{4})$ and $\mathbf k = (\pi,\pi/\sqrt3)$: $\mathbf k\cdot\boldsymbol\delta_{AB} = \pi/2$, $\mathbf k\cdot\boldsymbol\delta_{AC} = \pi/4 + \pi/4 = \pi/2$, $\mathbf k\cdot\boldsymbol\delta_{BC} = -\pi/4 + \pi/4 = 0$.

    **Step 3.** Hence $h_{AB} = h_{AC} = -2t\cos(\pi/2) = 0$ and $h_{BC} = -2t$:

    $$
    h(M) = \begin{pmatrix}0&0&0\\0&0&-2t\\0&-2t&0\end{pmatrix}.
    $$

    **Step 4.** Eigenvalues: $0$ with eigenvector $(1,0,0)$ (pure $A$), and $\mp2t$ with $(0,1,\pm1)/\sqrt2$ (mixed $B,C$). This is exactly what the lab prints.

    **Step 5.** By the $C_3$ rotation that cycles $A\to B\to C$ and $M_1\to M_2\to M_3$, the $E = 0$ state at the other two $M$ points is pure $B$ (at $\frac12\mathbf b_1$) and pure $C$ (at $\frac12\mathbf b_2$); a direct diagonalisation with scslib confirms this assignment. The form factor for $\chi^0_{ab}$ between $M_i$ and $M_j$ contains $u_a(M_i)u^*_b(M_i)u_b(M_j)u^*_a(M_j)$; it is non-zero only if $a = b$ is the support of *both* states, impossible for $i\neq j$:

    $$
    \boxed{u_a(M_i)u_b^*(M_i)u_b(M_j)u_a^*(M_j) = 0\quad\forall\,a,b,\ i\neq j\ \text{(p-type vHs)}.}
    $$

    **Sanity check.** At the m-type vHs ($E = -2t$), $u(M_1) = (0,1,1)/\sqrt2$ and $u(M_2)$ is supported on a different pair, which shares one sublattice with the first: the form factor for that common sublattice is $\frac12\cdot\frac12 = \frac14\neq0$. Hence only partial suppression, as the lab finds ($M/\Gamma$ ratio 1.094 versus 0.990).

## Research project — Sublattice-resolved susceptibilities and optical weight in kagome metals

!!! info "At a glance"
    - **Question:** In realistic multi-orbital Wannier models of the kagome metals AV3Sb5 (A = K, Rb, Cs) and the related titanium-based CsTi3Bi5, how much of the bare particle-hole enhancement at the $M$ points survives the orbital/sublattice form factors, and does the answer correlate with whether a charge-density wave is observed?
    - **Test beds:** nearest-neighbour kagome (Lab 04) → kagome with $t'$ and a second orbital per site → published or self-constructed Wannier Hamiltonians of the materials.
    - **Methods:** multi-orbital Lindhard function, Eq. (4.15); RPA eigenvalue analysis with Hubbard-Kanamori $U$, $J$ ([Chapter 17](ch17-rpa-instabilities.md)); optical conductivity and sum rules, Eqs. (4.21)–(4.25).
    - **Compute:** a workstation; $\chi^0_{ab}(\mathbf q)$ for 20–30 orbitals on a $96^2\times k_z$ grid is hours on one node with batched matrix products like those in the lab.
    - **Target journals:** Physical Review B; Physical Review Research. A clear negative or positive answer tied to materials trends could go further, but do not plan on it.

### Why it matters

The AV3Sb5 family shows charge order at $\mathbf q = M$ (and its $2\times2$ or $2\times2\times2$ variants), superconductivity, and many proposals of exotic time-reversal-breaking order. Early theory for the kagome Hubbard model (Kiesel and Thomale 2012; Kiesel, Platt and Thomale 2013) emphasised that van Hove points can be *sublattice-pure*, which suppresses local-interaction instabilities at $M$ (Section 04.5). ARPES and DFT work on CsV3Sb5 (for example the papers by Kang et al. and by Hu et al. in 2022) discussed van Hove points of *both* sublattice types near $E_F$. Whether the bare electronic susceptibility is even peaked at $M$ in the real materials, once form factors are included, is the question of whether the charge order is Fermi-surface driven at all.

### The open question

Does the form-factor-resolved $\lambda_{\max}[\chi^0(\mathbf q)]$ (and the RPA-enhanced charge and spin susceptibilities) of realistic models peak at $M$ for the vanadium compounds and not for compounds without CDW, or is the $M$-point instability instead driven by phonons and longer-range interactions? The literature contains arguments on several sides. **Before starting, search the latest arXiv listings (cond-mat.str-el and cond-mat.supr-con) for "kagome", "AV3Sb5", "CsTi3Bi5", "susceptibility", "Lindhard" and "nesting": this field moves quickly, and parts of this question may already be answered.**

### Plan, step by step

1. Reproduce Lab 04's p-type/m-type contrast, then add $t'$ and an on-site energy difference between sublattices and map the $M/\Gamma$ ratio of $\lambda_{\max}$ as a function of $t'$ and filling.
2. Obtain a Wannier Hamiltonian for CsV3Sb5 (V $d$ plus Sb $p$) from your own DFT+Wannier90 calculation ([Chapter 16](ch16-ab-initio-downfolding.md)) or a published one that comes with data files. Check that its bands and van Hove energies agree with the DFT bands.
3. Compute $\chi^0_{ab}(\mathbf q)$ including $k_z$, with the atomic-gauge phase factors, on a $\mathbf q$-path and on the full $\mathbf q_\parallel$ plane at $q_z = 0,\pi/c$.
4. Diagonalise and record $\lambda_{\max}(\mathbf q)$, its eigenvector's orbital content, and the band-only (naive) Lindhard function for comparison.
5. Add Kanamori interactions and compute RPA charge and spin susceptibilities; locate the leading instability and its $\mathbf q$ as $U$ grows.
6. Repeat for the other AV3Sb5 compounds and for CsTi3Bi5, and under the strain or pressure that experiments use to tune the CDW.
7. Independently, compute the optical conductivity of the same models and the partition of the f-sum rule into Drude and interband pieces; compare the Drude fraction to published optical data qualitatively (do not invent numbers: use the published papers' figures).

### What makes it publishable

A systematic, reproducible comparison across a materials family, with the form factors done correctly (gauge, $k_z$, orbital content), and a clear statement of whether nesting at $M$ survives. Either outcome is informative. Release the code and Wannier files.

### Risks, controls and how to know you are wrong

- *Gauge errors.* Check the $\mathbf q = 0$ sum rule $\sum_{ab}\chi^0_{ab} = \partial n/\partial\mu$ and the extended-zone periodicity $\chi^0(\mathbf q+\mathbf G) = D_{\mathbf G}\chi^0D_{\mathbf G}^\dagger$, as the lab does.
- *Convergence.* Van Hove peaks are sensitive to $T$ and $k$-grid. Show convergence of the $M/\Gamma$ ratio with grid size at fixed $T$, and show the $T$ dependence.
- *Wannier-model sensitivity.* Van Hove energies shift by tens of meV between functionals; scan the chemical potential by $\pm50$ meV and report the robustness of the conclusion.
- *RPA limitations.* RPA overestimates instabilities and ignores vertex corrections. Treat the RPA $U_c$ as qualitative and, for the minimal model, compare with fRG ([Chapter 18](ch18-functional-rg.md)) where results exist.
- *Phonons.* A purely electronic answer cannot rule out lattice-driven CDW. State clearly that the result is about the electronic susceptibility only.

### Starting point in this repository

`code/labs/ch04_linear_response.py`: functions `chi0_kagome` (batched multi-orbital bubble), `bloch_vec` (Bloch Hamiltonian and its derivatives for optics), and the extended-zone phase construction. `scslib.lattices.kagome()` supplies the geometry and the atomic-gauge $h(\mathbf k)$. [Chapter 17](ch17-rpa-instabilities.md) and [Chapter 29](ch29-kagome-metals.md) continue this line.

## Further reading

- R. Kubo, "Statistical-mechanical theory of irreversible processes. I", J. Phys. Soc. Jpn. **12**, 570 (1957) — the original Kubo formula.
- G. D. Mahan, *Many-Particle Physics* (Springer, 3rd ed. 2000) — Chapters on linear response and the electron gas; Lindhard function in all dimensions.
- G. F. Giuliani and G. Vignale, *Quantum Theory of the Electron Liquid* (Cambridge, 2005) — the most careful treatment of response functions, sum rules and the Lindhard function.
- H. Bruus and K. Flensberg, *Many-Body Quantum Theory in Condensed Matter Physics* (Oxford, 2004) — Kubo formula, conductivity and the Lindhard function at textbook level.
- D. J. Scalapino, S. R. White and S. C. Zhang, "Insulator, metal, or superconductor: the criteria", Phys. Rev. B **47**, 7995 (1993) — Drude weight versus superfluid stiffness on a lattice.
- W. Kohn, "Theory of the insulating state", Phys. Rev. **133**, A171 (1964) — the Drude weight as the response to a twist.
- D. N. Basov, R. D. Averitt, D. van der Marel, M. Dressel and K. Haule, "Electrodynamics of correlated electron materials", Rev. Mod. Phys. **83**, 471 (2011) — optical sum rules as a measure of correlations.
- D. J. Thouless, M. Kohmoto, M. P. Nightingale and M. den Nijs, "Quantized Hall conductance in a two-dimensional periodic potential", Phys. Rev. Lett. **49**, 405 (1982) — the TKNN formula.
- D. Xiao, M.-C. Chang and Q. Niu, "Berry phase effects on electronic properties", Rev. Mod. Phys. **82**, 1959 (2010) — Berry curvature, anomalous Hall effect.
- T. Fukui, Y. Hatsugai and H. Suzuki, "Chern numbers in discretized Brillouin zone", J. Phys. Soc. Jpn. **74**, 1674 (2005) — the link-variable method used in the lab.
- K. Ohgushi, S. Murakami and N. Nagaosa, "Spin anisotropy and quantum Hall effect in the kagomé lattice", Phys. Rev. B **62**, R6065 (2000) — the flux kagome model.
- M. L. Kiesel and R. Thomale, Phys. Rev. B **86**, 121105(R) (2012), and M. L. Kiesel, C. Platt and R. Thomale, Phys. Rev. Lett. **110**, 126405 (2013) — sublattice interference at kagome van Hove filling.
- B. R. Ortiz *et al.*, "CsV3Sb5: a Z2 topological kagome metal with a superconducting ground state", Phys. Rev. Lett. **125**, 247002 (2020).
- E. Liu *et al.*, "Giant anomalous Hall effect in a ferromagnetic kagome-lattice semimetal", Nature Physics **14**, 1125 (2018) — Co3Sn2S2; L. Ye *et al.*, "Massive Dirac fermions in a ferromagnetic kagome metal", Nature **555**, 638 (2018) — Fe3Sn2.
- S. Nakatsuji, N. Kiyohara and T. Higo, "Large anomalous Hall effect in a non-collinear antiferromagnet at room temperature", Nature **527**, 212 (2015) — Mn3Sn, a kagome antiferromagnet with Berry-curvature Hall response.
