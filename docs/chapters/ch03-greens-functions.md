# Chapter 03 — Green's functions, spectral functions and the Matsubara formalism

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch03-greens-functions/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch03-greens-functions/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Define the retarded, advanced, time-ordered and imaginary-time one-particle Green's functions, and derive their Lehmann representations at zero and finite temperature from scratch.
    - Read a spectral function: positivity, the sum rule, the first and second moments for the Hubbard model, and what ARPES and STM measure.
    - Evaluate fermionic and bosonic Matsubara sums by contour integration, including the convergence factor and tail subtraction that every numerical code needs.
    - Explain why analytic continuation from $i\omega_n$ to $\omega + i0^+$ is unique in principle but ill-posed in practice, and quantify it with a singular-value decomposition.
    - Define the self-energy through the Dyson equation, extract the quasiparticle weight $Z$ and the lifetime, and state the Luttinger theorem and its conditions.
    - Solve exactly the Hubbard atom, the Hubbard dimer and the Hubbard-I approximation; derive the second-order self-energy diagram; and apply all of it to a 12-site kagome cluster.

**Prerequisites:** Chapters [1](ch01-second-quantisation.md), [2](ch02-lattices-test-beds.md) · **Lab:** `code/labs/ch03_greens_functions.py` · **Test beds:** Hubbard atom and dimer, 6-site Hubbard ring, 12-site kagome cluster; materials context AV$_3$Sb$_5$, FeGe, Sr$_2$RuO$_4$, SrVO$_3$, cuprates

Conventions: $\hbar = k_B = 1$. We work in the grand-canonical ensemble and write $H$ for $H - \mu N$ unless the distinction matters. The Hubbard model is

$$
H = \sum_{ij\sigma} T_{ij}\, c^\dagger_{i\sigma}c_{j\sigma} + U\sum_i n_{i\uparrow}n_{i\downarrow} - \mu\sum_{i\sigma}n_{i\sigma},
\qquad T_{ij} = -t \ \text{for nearest neighbours},
$$

with dispersion $\varepsilon_{\mathbf k}$ (eigenvalues of $T$). Fourier conventions: $G(\omega) = \int dt\, e^{i\omega t}G(t)$; $G(i\omega_n) = \int_0^\beta d\tau\, e^{i\omega_n\tau}G(\tau)$ and $G(\tau) = T\sum_n e^{-i\omega_n\tau}G(i\omega_n)$ with $\omega_n = (2n+1)\pi T$ (fermions) and $\nu_m = 2m\pi T$ (bosons). $0^+$ is a positive infinitesimal. For the kagome lattice we use the scslib sign ($t>0$, flat band at $E = +2t$, Dirac points at $-t$, van Hove points at $0$ and $-2t$).

---

## 03.1 Why the one-particle Green's function

A DFT band structure is a list of single-particle energies $\varepsilon_{n\mathbf k}$. Experiments do not measure those. Angle-resolved photoemission (ARPES) removes an electron with momentum $\mathbf k$ and records the energy it costs; inverse photoemission adds one; scanning tunnelling spectroscopy (STS) adds or removes electrons locally at bias $V$. All three probe the same object: the amplitude for an added or removed electron to propagate, which is the one-particle Green's function. In a non-interacting system an added electron in a Bloch state is an exact eigenstate and propagates forever; the Green's function has a single pole at $\varepsilon_{\mathbf k}$. In an interacting system the added electron excites the rest of the system, its amplitude decays, its weight spreads over many final states, and part of it moves to energies of order $U$ away (Hubbard bands). The Green's function records all of this, and the self-energy $\Sigma$ isolates the part caused by interactions.

The vocabulary of this chapter — $G$, $A(\mathbf k,\omega)$, $\Sigma$, $Z$, Matsubara frequencies — is used in every later chapter: in the Kubo formulas of [Chapter 4](ch04-linear-response.md), in Fermi-liquid theory ([Chapter 5](ch05-fermi-liquid.md)), in the impurity and DMFT chapters ([8](ch08-anderson-kondo.md), [14](ch14-dmft.md)), and in the interpretation of ARPES on kagome metals ([Chapters 29](ch29-kagome-metals.md) and [32](ch32-spectroscopy.md)).

## 03.2 Definitions

### 03.2.1 Real-time Green's functions

Let $c_\alpha$ annihilate an electron in a single-particle state $\alpha$ (site and spin, Bloch state, Wannier orbital ...). Heisenberg operators are $O(t) = e^{iHt}Oe^{-iHt}$ and $\langle\cdots\rangle = \mathrm{Tr}\,(e^{-\beta H}\cdots)/\mathcal Z$ with $\mathcal Z = \mathrm{Tr}\,e^{-\beta H}$. Define

$$
\begin{aligned}
G^R_{\alpha\beta}(t) &= -i\,\theta(t)\,\langle\{c_\alpha(t), c^\dagger_\beta(0)\}\rangle, \\
G^A_{\alpha\beta}(t) &= +i\,\theta(-t)\,\langle\{c_\alpha(t), c^\dagger_\beta(0)\}\rangle, \\
G^T_{\alpha\beta}(t) &= -i\,\langle \mathcal T\, c_\alpha(t)c^\dagger_\beta(0)\rangle
 = -i\theta(t)\langle c_\alpha(t)c^\dagger_\beta\rangle + i\theta(-t)\langle c^\dagger_\beta c_\alpha(t)\rangle,
\end{aligned}
\tag{03.1}
$$

where $\mathcal T$ orders later times to the left and gives a minus sign for each exchange of two fermion operators. The **greater** and **lesser** functions $G^>_{\alpha\beta}(t) = -i\langle c_\alpha(t)c^\dagger_\beta\rangle$ and $G^<_{\alpha\beta}(t) = +i\langle c^\dagger_\beta c_\alpha(t)\rangle$ are the building blocks: $G^R = \theta(t)(G^> - G^<)$, $G^T = \theta(t)G^> + \theta(-t)G^<$.

Interpretation. $G^>$ is the amplitude that an electron added in state $\beta$ at time 0 is found in state $\alpha$ at time $t$; $G^<$ is the analogous amplitude for a hole (removed electron). $G^R$ is causal: it is the response of $\langle c_\alpha\rangle$ to a source coupled to $c^\dagger_\beta$, and it is what linear response produces ([Chapter 4](ch04-linear-response.md)). $G^T$ is what perturbation theory at $T = 0$ produces (Wick's theorem works for time-ordered products). Their Fourier transforms differ only in where the poles sit relative to the real axis, as we now show.

### 03.2.2 The free particle

For $H = \sum_\alpha \xi_\alpha c^\dagger_\alpha c_\alpha$ with $\xi_\alpha = \varepsilon_\alpha - \mu$, the Heisenberg equation $i\partial_t c_\alpha = [c_\alpha, H] = \xi_\alpha c_\alpha$ gives $c_\alpha(t) = e^{-i\xi_\alpha t}c_\alpha$. Then $\{c_\alpha(t), c^\dagger_\alpha\} = e^{-i\xi_\alpha t}$ and

$$
G^R_\alpha(t) = -i\theta(t)e^{-i\xi_\alpha t}.
$$

Its Fourier transform needs a convergence factor $e^{-0^+t}$ (which is what causality means in frequency space):

$$
G^R_\alpha(\omega) = -i\int_0^\infty dt\, e^{i(\omega - \xi_\alpha + i0^+)t} = \frac{1}{\omega - \xi_\alpha + i0^+} .
\tag{03.2}
$$

In the same way $G^A_\alpha(\omega) = 1/(\omega - \xi_\alpha - i0^+)$. For the time-ordered function, $\langle c_\alpha c^\dagger_\alpha\rangle = 1 - f(\xi_\alpha)$ and $\langle c^\dagger_\alpha c_\alpha\rangle = f(\xi_\alpha)$ give

$$
G^T_\alpha(\omega) = \frac{1 - f(\xi_\alpha)}{\omega - \xi_\alpha + i0^+} + \frac{f(\xi_\alpha)}{\omega - \xi_\alpha - i0^+},
\tag{03.3}
$$

so at $T = 0$ the pole is below the axis for an empty state and above it for a filled one.

## 03.3 The Lehmann representation and the spectral function

### 03.3.1 Derivation

Insert complete sets of exact eigenstates $H|n\rangle = E_n|n\rangle$ (energies of $H - \mu N$) into $G^>$:

$$
\begin{aligned}
\langle c_\alpha(t)c^\dagger_\beta\rangle
&= \frac1{\mathcal Z}\sum_{n,m} e^{-\beta E_n}\langle n|e^{iHt}c_\alpha e^{-iHt}|m\rangle\langle m|c^\dagger_\beta|n\rangle \\
&= \frac1{\mathcal Z}\sum_{n,m} e^{-\beta E_n}e^{i(E_n - E_m)t}\langle n|c_\alpha|m\rangle\langle m|c^\dagger_\beta|n\rangle .
\end{aligned}
$$

Similarly

$$
\langle c^\dagger_\beta c_\alpha(t)\rangle
= \frac1{\mathcal Z}\sum_{n,m} e^{-\beta E_m}e^{i(E_n - E_m)t}\langle n|c_\alpha|m\rangle\langle m|c^\dagger_\beta|n\rangle ,
$$

where in the second line we relabelled $n\leftrightarrow m$ so that both expressions contain the same matrix elements. Adding them,

$$
\langle\{c_\alpha(t),c^\dagger_\beta\}\rangle = \frac1{\mathcal Z}\sum_{n,m}\left(e^{-\beta E_n} + e^{-\beta E_m}\right)e^{-i(E_m - E_n)t}\langle n|c_\alpha|m\rangle\langle m|c^\dagger_\beta|n\rangle .
$$

Multiply by $-i\theta(t)$ and Fourier transform exactly as in Eq. (03.2):

$$
\boxed{\;G^R_{\alpha\beta}(\omega) = \frac1{\mathcal Z}\sum_{n,m}\frac{\langle n|c_\alpha|m\rangle\langle m|c^\dagger_\beta|n\rangle\left(e^{-\beta E_n} + e^{-\beta E_m}\right)}{\omega + E_n - E_m + i0^+}\;}
\tag{03.4}
$$

This is the **Lehmann representation**. Every pole sits at an exact excitation energy $E_m - E_n$ between a state $n$ and a state $m$ with one more electron. All poles are in the lower half-plane, so $G^R(\omega)$ is analytic in the upper half-plane — the frequency-space statement of causality.

### 03.3.2 The spectral function

Using $1/(x + i0^+) = \mathcal P(1/x) - i\pi\delta(x)$, define

$$
A_{\alpha\beta}(\omega) = -\frac{1}{2\pi i}\left[G^R_{\alpha\beta}(\omega) - G^A_{\alpha\beta}(\omega)\right]
= \frac1{\mathcal Z}\sum_{n,m}\langle n|c_\alpha|m\rangle\langle m|c^\dagger_\beta|n\rangle\left(e^{-\beta E_n} + e^{-\beta E_m}\right)\delta(\omega + E_n - E_m).
\tag{03.5}
$$

For a diagonal element ($\alpha = \beta$) the matrix-element product is $\vert\langle m|c^\dagger_\alpha|n\rangle\vert^2\ge0$, so

$$
A_{\alpha\alpha}(\omega) = -\frac1\pi\,\mathrm{Im}\,G^R_{\alpha\alpha}(\omega) \ \ge\ 0 .
\tag{03.6}
$$

The matrix $A_{\alpha\beta}(\omega)$ is Hermitian and positive semidefinite at every $\omega$ (sandwich it between any vector $u$: the same argument gives $\vert\langle m|\sum_\beta u_\beta c^\dagger_\beta|n\rangle\vert^2\ge0$). Because $G^R$ is analytic in the upper half-plane and decays as $1/\omega$, it is fully determined by $A$:

$$
G^R(\omega) = \int d\omega'\,\frac{A(\omega')}{\omega - \omega' + i0^+},\qquad
G(z) = \int d\omega'\,\frac{A(\omega')}{z - \omega'} \ \ (z\notin\mathbb R).
\tag{03.7}
$$

The second form defines one analytic function $G(z)$ in the whole complex plane except the real axis; $G^R$ and $G^A$ are its boundary values from above and below. The real and imaginary parts of $G^R$ are therefore related by a Kramers-Kronig transform, $\mathrm{Re}\,G^R(\omega) = \mathcal P\!\int d\omega' A(\omega')/(\omega - \omega')$.

### 03.3.3 Occupation, photoemission and the fluctuation-dissipation relation

The lesser function has the same matrix elements with the weight $e^{-\beta E_m}$ alone. On the delta function $E_m = E_n + \omega$, so $e^{-\beta E_m} = e^{-\beta\omega}e^{-\beta E_n}$ and $e^{-\beta E_m}/(e^{-\beta E_n} + e^{-\beta E_m}) = 1/(e^{\beta\omega} + 1) = f(\omega)$. Hence

$$
G^<_{\alpha\alpha}(\omega) = 2\pi i\,f(\omega)A_{\alpha\alpha}(\omega),\qquad
G^>_{\alpha\alpha}(\omega) = -2\pi i\,[1 - f(\omega)]A_{\alpha\alpha}(\omega).
\tag{03.8}
$$

(Fourier transform $G^<(t) = i\langle c^\dagger_\alpha c_\alpha(t)\rangle$ term by term: each $e^{-i(E_m - E_n)t}$ becomes $2\pi\delta(\omega + E_n - E_m)$.) The function $f(\omega)A(\omega)$ is the removal (occupied) spectrum and $[1 - f(\omega)]A(\omega)$ the addition spectrum. This is the one-particle fluctuation-dissipation theorem. Integrating,

$$
\langle n_\alpha\rangle = \int d\omega\, f(\omega)\,A_{\alpha\alpha}(\omega).
\tag{03.9}
$$

In the sudden approximation the ARPES intensity is $I(\mathbf k,\omega)\propto\vert M\vert^2 f(\omega)A(\mathbf k,\omega)$ (matrix element $M$, resolution and background aside, see [Chapter 32](ch32-spectroscopy.md)), and at low temperature the STS differential conductance is $dI/dV\propto\sum_\alpha\vert\phi_\alpha(\mathbf r)\vert^2 A_{\alpha\alpha}(eV)$ near the tip position. On kagome metals such as CsV$_3$Sb$_5$, ARPES has resolved the van Hove singularities at the M points close to $\varepsilon_F$ and STS maps the local density of states with sublattice resolution; both are Eq. (03.5) evaluated for the real material.

### 03.3.4 Zero temperature

At $T = 0$ only $n = 0$ (the ground state, energy $E_0$ in the $N$-particle sector) contributes to the first exponential and only $m = 0$ to the second. Write $E^{N\pm1}_m$ for the energies of $H$ (without $-\mu N$) and measure $\omega$ from $\mu$:

$$
A_{\alpha\alpha}(\omega) = \sum_m \vert\langle m^{N+1}|c^\dagger_\alpha|0\rangle\vert^2\,\delta\!\left(\omega - (E^{N+1}_m - E_0 - \mu)\right) + \sum_m\vert\langle m^{N-1}|c_\alpha|0\rangle\vert^2\,\delta\!\left(\omega - (E_0 - E^{N-1}_m - \mu)\right).
\tag{03.10}
$$

The first sum (addition, "particle" branch) lives at $\omega>0$ when $\mu$ lies between $\mu_- = E_0 - E^{N-1}_0$ and $\mu_+ = E^{N+1}_0 - E_0$; the second (removal, "hole" branch) at $\omega<0$. The **charge gap** of a finite system is $\Delta_c = \mu_+ - \mu_-$. Equation (03.10) is exactly what the Lanczos routine `greens.lanczos_green` computes from the vectors $c^\dagger_\alpha|0\rangle$ and $c_\alpha|0\rangle$ ([Chapter 10](ch10-exact-diagonalisation.md)).

## 03.4 Sum rules and moments

### 03.4.1 The zeroth moment

Integrate Eq. (03.5) over $\omega$; the delta function disappears and

$$
\int d\omega\,A_{\alpha\beta}(\omega) = \frac1{\mathcal Z}\sum_{n,m}\left(e^{-\beta E_n}\langle n|c_\alpha|m\rangle\langle m|c^\dagger_\beta|n\rangle + e^{-\beta E_m}\langle m|c^\dagger_\beta|n\rangle\langle n|c_\alpha|m\rangle\right) = \langle\{c_\alpha, c^\dagger_\beta\}\rangle = \delta_{\alpha\beta}.
\tag{03.11}
$$

Every orthonormal orbital carries exactly one unit of spectral weight, whatever the interaction. Interactions only redistribute it. The same argument with factors $\omega^p$ inside the sum gives the general moment

$$
M^{(p)}_{\alpha\beta} = \int d\omega\,\omega^p A_{\alpha\beta}(\omega) = \left\langle\left\{\mathcal L^p c_\alpha,\ c^\dagger_\beta\right\}\right\rangle,
\qquad \mathcal L O \equiv [O, H],
\tag{03.12}
$$

because $\langle n|\mathcal L^p c_\alpha|m\rangle = (E_m - E_n)^p\langle n|c_\alpha|m\rangle$, and on the delta function $E_m - E_n = \omega$.

### 03.4.2 First and second moments of the Hubbard model

Compute $\mathcal L c_{i\sigma} = [c_{i\sigma}, H]$ term by term. For a one-body term, $[c_{i\sigma}, c^\dagger_{j\sigma'}c_{l\sigma'}] = \delta_{ij}\delta_{\sigma\sigma'}c_{l\sigma'}$, so $[c_{i\sigma}, \sum T_{jl}c^\dagger_jc_l] = \sum_l T_{il}c_{l\sigma}$. For the interaction, $n_{i\bar\sigma}$ commutes with $c_{i\sigma}$ and $[c_{i\sigma}, n_{i\sigma}] = c_{i\sigma}$, so $[c_{i\sigma}, Un_{i\uparrow}n_{i\downarrow}] = Un_{i\bar\sigma}c_{i\sigma}$. Altogether

$$
\mathcal L c_{i\sigma} = \sum_l (T_{il} - \mu\delta_{il})c_{l\sigma} + U\,n_{i\bar\sigma}c_{i\sigma}.
\tag{03.13}
$$

Go to momentum space, $c_{\mathbf k\sigma} = N^{-1/2}\sum_i e^{-i\mathbf k\cdot\mathbf r_i}c_{i\sigma}$, and define $B_{\mathbf k} = N^{-1/2}\sum_i e^{-i\mathbf k\cdot\mathbf r_i}n_{i\bar\sigma}c_{i\sigma}$, so that $\mathcal Lc_{\mathbf k\sigma} = \xi_{\mathbf k}c_{\mathbf k\sigma} + UB_{\mathbf k}$ with $\xi_{\mathbf k} = \varepsilon_{\mathbf k} - \mu$. Three anticommutators are needed:

1. $\{c_{\mathbf k\sigma}, c^\dagger_{\mathbf k\sigma}\} = 1$.
2. $\{B_{\mathbf k}, c^\dagger_{\mathbf k\sigma}\} = N^{-1}\sum_{ij}e^{-i\mathbf k\cdot(\mathbf r_i - \mathbf r_j)}n_{i\bar\sigma}\{c_{i\sigma}, c^\dagger_{j\sigma}\} = N^{-1}\sum_i n_{i\bar\sigma}$, with expectation value $n_{\bar\sigma}$ (density per site of the opposite spin, translation invariance assumed).
3. $\{B_{\mathbf k}, B^\dagger_{\mathbf k}\}$: for $i\ne j$, $\{n_{i\bar\sigma}c_{i\sigma}, n_{j\bar\sigma}c^\dagger_{j\sigma}\} = n_{i\bar\sigma}n_{j\bar\sigma}\{c_{i\sigma}, c^\dagger_{j\sigma}\} = 0$; for $i = j$ it is $n^2_{i\bar\sigma} = n_{i\bar\sigma}$. So the expectation is again $n_{\bar\sigma}$.

The first moment is $\langle\{\mathcal Lc_{\mathbf k}, c^\dagger_{\mathbf k}\}\rangle$, and the second moment can be written $\langle\{\mathcal L c_{\mathbf k}, (\mathcal L c_{\mathbf k})^\dagger\}\rangle$ (move one $\mathcal L$ across using $\langle[A,H]\rangle$-type cyclicity: $\langle\{[[c,H],H], c^\dagger\}\rangle = \langle\{[c,H],[H,c^\dagger]\}\rangle$ because $\mathrm{Tr}\,\rho[X,H] = 0$ for $\rho\propto e^{-\beta H}$). Therefore

$$
\boxed{\;\begin{aligned}
M^{(0)}_{\mathbf k} &= 1,\\
M^{(1)}_{\mathbf k} &= \xi_{\mathbf k} + U n_{\bar\sigma},\\
M^{(2)}_{\mathbf k} &= \xi_{\mathbf k}^2 + 2U n_{\bar\sigma}\,\xi_{\mathbf k} + U^2 n_{\bar\sigma}.
\end{aligned}\;}
\tag{03.14}
$$

The first moment is the Hartree-Fock energy: the centre of gravity of $A(\mathbf k,\omega)$ is shifted by the mean field $Un_{\bar\sigma}$ and is *not* renormalised by correlations. The variance $M^{(2)} - (M^{(1)})^2 = U^2n_{\bar\sigma}(1 - n_{\bar\sigma})$ is the spread produced by charge fluctuations; at half filling it is $U^2/4$, i.e. the weight is split into structures separated by about $U$. These identities hold for any lattice and are a stringent check of any numerical spectrum (Lab 03 part D verifies them to $10^{-9}$).

!!! tip "Moments as high-frequency expansion"
    Expanding Eq. (03.7) for large $\vert z\vert$, $G(z) = \sum_{p\ge0}M^{(p)}/z^{p+1}$. So the moments fix the tail of $G(i\omega_n)$: $G(i\omega_n) = 1/i\omega_n + M^{(1)}/(i\omega_n)^2 + \dots$. Every Matsubara code subtracts these tails before Fourier transforming (Section 03.5.4).

## 03.5 Imaginary time and the Matsubara formalism

### 03.5.1 Why imaginary time

At finite temperature the density matrix $e^{-\beta H}$ is an evolution operator in imaginary time $t = -i\tau$, $\tau\in[0,\beta]$. Writing both the dynamics and the thermal weight with one operator lets us build a single perturbation theory (Wick's theorem holds for $\tau$-ordered products in a thermal state of a quadratic Hamiltonian) and makes Quantum Monte Carlo possible ([Chapter 11](ch11-quantum-monte-carlo.md)). Define $O(\tau) = e^{H\tau}Oe^{-H\tau}$ (note $c^\dagger(\tau)$ is *not* the adjoint of $c(\tau)$) and

$$
G_{\alpha\beta}(\tau) = -\langle T_\tau\, c_\alpha(\tau)c^\dagger_\beta(0)\rangle
= -\theta(\tau)\langle c_\alpha(\tau)c^\dagger_\beta\rangle + \theta(-\tau)\langle c^\dagger_\beta c_\alpha(\tau)\rangle,\qquad -\beta<\tau<\beta.
\tag{03.15}
$$

### 03.5.2 Antiperiodicity

For $-\beta<\tau<0$, use cyclicity of the trace:

$$
\begin{aligned}
G(\tau) &= \frac1{\mathcal Z}\mathrm{Tr}\left[e^{-\beta H}c^\dagger_\beta\, e^{H\tau}c_\alpha e^{-H\tau}\right]
= \frac1{\mathcal Z}\mathrm{Tr}\left[e^{H\tau}c_\alpha e^{-H\tau}e^{-\beta H}c^\dagger_\beta\right] \\
&= \frac1{\mathcal Z}\mathrm{Tr}\left[e^{-\beta H}\,e^{H(\tau+\beta)}c_\alpha e^{-H(\tau+\beta)}c^\dagger_\beta\right]
= -G(\tau + \beta),
\end{aligned}
$$

since $\tau + \beta\in(0,\beta)$ and $G(\tau+\beta) = -\langle c_\alpha(\tau+\beta)c^\dagger_\beta\rangle$. So $G(\tau) = -G(\tau+\beta)$: fermionic Green's functions are **antiperiodic** with period $\beta$ (bosonic ones are periodic). An antiperiodic function on $[-\beta,\beta]$ has a Fourier series containing only the odd harmonics $e^{-i\omega_n\tau}$ with $\omega_n = (2n+1)\pi/\beta$:

$$
G(\tau) = T\sum_{n=-\infty}^{\infty}e^{-i\omega_n\tau}G(i\omega_n),\qquad
G(i\omega_n) = \int_0^\beta d\tau\,e^{i\omega_n\tau}G(\tau).
\tag{03.16}
$$

### 03.5.3 Matsubara Lehmann representation

For $0<\tau<\beta$, $G(\tau) = -\mathcal Z^{-1}\sum_{nm}e^{-\beta E_n}e^{(E_n - E_m)\tau}\langle n|c_\alpha|m\rangle\langle m|c^\dagger_\beta|n\rangle$. The $\tau$ integral is elementary,

$$
\int_0^\beta d\tau\,e^{(i\omega_n + E_n - E_m)\tau} = \frac{e^{(i\omega_n + E_n - E_m)\beta} - 1}{i\omega_n + E_n - E_m} = \frac{-e^{\beta(E_n - E_m)} - 1}{i\omega_n + E_n - E_m},
$$

using $e^{i\omega_n\beta} = -1$. Multiplying by $-e^{-\beta E_n}$ gives $(e^{-\beta E_n} + e^{-\beta E_m})/(i\omega_n + E_n - E_m)$. Comparing with Eq. (03.4),

$$
\boxed{\;G(i\omega_n) = \int d\omega\,\frac{A(\omega)}{i\omega_n - \omega} = G(z)\big\vert_{z = i\omega_n}.\;}
\tag{03.17}
$$

The Matsubara Green's function and the retarded Green's function are the *same* analytic function $G(z)$ of Eq. (03.7), evaluated at $z = i\omega_n$ and at $z = \omega + i0^+$. Two useful consequences: $G(i\omega_n)^* = G(-i\omega_n)$ for diagonal elements, and $G(\tau = 0^-) = \langle c^\dagger_\alpha c_\alpha\rangle = n_\alpha$, which in frequency space reads

$$
n_\alpha = T\sum_n e^{i\omega_n 0^+}G_{\alpha\alpha}(i\omega_n).
\tag{03.18}
$$

The factor $e^{i\omega_n0^+}$ is not cosmetic: $G\sim1/i\omega_n$ at large $\vert\omega_n\vert$, the bare sum converges only conditionally, and the convergence factor says which of the two limits $\tau\to0^\pm$ is meant.

### 03.5.4 Frequency sums by contour integration

The Fermi function $f(z) = 1/(e^{\beta z} + 1)$ has simple poles at $z = i\omega_n$. Near one, $e^{\beta z} = -e^{\beta(z - i\omega_n)}\approx-1-\beta(z - i\omega_n)$, so

$$
\mathrm{Res}_{z = i\omega_n} f(z) = -\frac1\beta = -T .
$$

Let $F(z)$ be analytic except at isolated poles $z_j$ off the imaginary axis, and decaying fast enough. Let $C$ be a contour hugging the imaginary axis counter-clockwise around each $i\omega_n$. Then

$$
T\sum_n F(i\omega_n) = -\oint_C\frac{dz}{2\pi i}F(z)f(z).
$$

Now inflate $C$ into a circle at infinity, which (if $Ff\to0$ faster than $1/\vert z\vert$) contributes nothing, minus small clockwise circles around each $z_j$. A clockwise circle gives $-\mathrm{Res}$, so

$$
\boxed{\;T\sum_n F(i\omega_n) = \sum_j \mathrm{Res}_{z = z_j}\left[F(z)f(z)\right].\;}
\tag{03.19}
$$

For bosons, $n_B(z) = 1/(e^{\beta z} - 1)$ has residue $+T$ at $z = i\nu_m$, and the same steps give $T\sum_m F(i\nu_m) = -\sum_j\mathrm{Res}[F(z)n_B(z)]$.

**Example 1: the occupation.** Take $F(z) = e^{z0^+}/(z - \xi)$. For $\mathrm{Re}\,z\to+\infty$, $f(z)\sim e^{-\beta z}$ beats $e^{z0^+}$; for $\mathrm{Re}\,z\to-\infty$, $f\to1$ but $e^{z0^+}\to0$. The arc vanishes and

$$
T\sum_n\frac{e^{i\omega_n0^+}}{i\omega_n - \xi} = f(\xi).
\tag{03.20}
$$

With the opposite factor $e^{-i\omega_n0^+}$ one must use $-f(-z) = f(z) - 1$ instead, and finds $f(\xi) - 1$. The symmetric sum without any factor is the average, $f(\xi) - \tfrac12 = -\tfrac12\tanh(\beta\xi/2)$. The bosonic analogue is $T\sum_m e^{i\nu_m0^+}/(i\nu_m - \xi) = -n_B(\xi)$, and the symmetric bosonic sum is $-(n_B(\xi) + \tfrac12) = -\tfrac12\coth(\beta\xi/2)$.

**Example 2: the pair sum.** Partial fractions, $\frac{1}{(z-\xi_1)(z-\xi_2)} = \frac{1}{\xi_1 - \xi_2}\left[\frac{1}{z - \xi_1} - \frac{1}{z - \xi_2}\right]$, and Eq. (03.20) applied to each term (the convergence factors cancel because the product decays as $1/z^2$) give

$$
T\sum_n\frac{1}{(i\omega_n - \xi_1)(i\omega_n - \xi_2)} = \frac{f(\xi_1) - f(\xi_2)}{\xi_1 - \xi_2}.
\tag{03.21}
$$

With $\xi_2\to\xi_{\mathbf k+\mathbf q}$ and an external bosonic frequency, this is the Lindhard function of [Chapters 4](ch04-linear-response.md) and [17](ch17-rpa-instabilities.md).

**Numerical tail subtraction.** On a computer one sums a finite number of frequencies. For $g_n = 1/(i\omega_n - \xi)$ the symmetric partial sum has error $\sim\xi/(\beta\cdot\omega_{\max})$ because the next term of the expansion $g_n = 1/i\omega_n + \xi/(i\omega_n)^2 + \xi^2/(i\omega_n)^3 + \dots$ is not summed to infinity. The cure is to subtract the known tails and add back their exact sums: $T\sum_n 1/(i\omega_n)$ (with $e^{i\omega_n0^+}$) $=\tfrac12$ and

$$
T\sum_{n\in\mathbb Z}\frac{1}{(i\omega_n)^2} = -T\sum_n\frac{\beta^2}{(2n+1)^2\pi^2} = -T\frac{\beta^2}{\pi^2}\cdot2\cdot\frac{\pi^2}{8} = -\frac\beta4 .
\tag{03.22}
$$

Lab 03 part A shows that subtracting both tails reduces the error at $N = 10^5$ positive frequencies from $2.0\times10^{-6}$ to machine precision. The moments of Eq. (03.14) supply the tail coefficients of any interacting $G$.

!!! warning "Common mistake"
    Fourier transforming a numerical $G(i\omega_n)$ to $G(\tau)$ without subtracting the $1/i\omega_n$ tail produces Gibbs oscillations and a wrong jump $G(0^+) - G(0^-) = -1$. Always subtract $1/i\omega_n$ (and preferably the next moment), transform the smooth remainder numerically, and add back the analytic transform $-1/2$ of $1/i\omega_n$ for $0<\tau<\beta$.

## 03.6 Analytic continuation and why it is ill-posed

### 03.6.1 Uniqueness in principle

Quantum Monte Carlo and most finite-temperature methods deliver $G(i\omega_n)$ or $G(\tau)$; experiments and intuition need $A(\omega)$. Equation (03.17) says that both are values of one function $G(z)$. The theorem of Baym and Mermin guarantees that the continuation is unique: there is exactly one function analytic in the upper half-plane, decaying as $1/z$, that takes the values $G(i\omega_n)$ at all Matsubara points. Replacing $i\omega_n\to\omega + i0^+$ in an *analytic formula* (such as the atomic $G$ below) is therefore legitimate.

### 03.6.2 Ill-posedness in practice

With noisy data on finitely many points the situation is completely different. Write the problem as a linear equation for $A$:

$$
G(i\omega_n) = \int d\omega\,K(i\omega_n,\omega)A(\omega),\qquad K(i\omega_n,\omega) = \frac{1}{i\omega_n - \omega},
\tag{03.23}
$$

or, in imaginary time, $G(\tau) = -\int d\omega\,\frac{e^{-\tau\omega}}{1 + e^{-\beta\omega}}A(\omega)$. Discretise $\omega$ on a grid and decompose the kernel matrix as $K = U s V^T$. Then $A = \sum_\ell v_\ell\,(u_\ell\cdot G)/s_\ell$. The singular values $s_\ell$ decay exponentially, because the kernel is smooth: a feature of $A(\omega)$ narrower than about $\pi T$, or located at $\vert\omega\vert\gg T$, changes $G(i\omega_n)$ only exponentially little. Any noise $\delta G$ is amplified by $1/s_\ell$. Lab 03 part F makes this concrete for $\beta = 20$, 64 Matsubara frequencies and an 801-point real grid on $[-8, 8]$:

```text
kernel 2*64 x 801: largest sv 6.439e-01, sv[10] 5.973e-03, sv[20] 6.092e-06, #sv > 1e-12 * sv[0]: 38
two spectra with max |A1 - A2| = 0.286 (relative 0.86) give max |G1(iw_n) - G2(iw_n)| = 1.32e-03
```

Only 38 of 128 directions survive at double precision; with QMC noise of $10^{-4}$ only about 15 are usable. Two spectra that differ by 86 % of their peak height — one smooth, one with strong oscillatory fine structure — produce Matsubara data that agree to $1.3\times10^{-3}$, below typical Monte Carlo error bars.

![Matsubara sums and analytic continuation](../figures/ch03/matsubara_continuation.png)

*Figure 03.1 — Left: error of the Matsubara sum $T\sum_n 1/(i\omega_n - \epsilon)$ versus the number of frequencies, with only the symmetric pairing (circles, error $\propto1/N$) and with the $\epsilon/(i\omega_n)^2$ tail also subtracted (squares). Centre: singular values of the continuation kernel at $\beta = 20$. Right: two very different spectra $A_1$, $A_2$ whose $\mathrm{Im}\,G(i\omega_n)$ (inset) are indistinguishable.*

### 03.6.3 What people do

* **Padé approximants** [Vidberg and Serene 1977]: fit a rational function through the Matsubara points and evaluate it at $\omega + i0^+$. Exact for a finite sum of poles and excellent for precise (e.g. ED or analytic) data; unstable for noisy data.
* **Maximum entropy (MaxEnt)** [Jarrell and Gubernatis 1996]: choose $A\ge0$ that maximises $\alpha S[A] - \chi^2[A]/2$ with $S$ the entropy relative to a default model. Bayesian, robust, but it smooths sharp features.
* **Stochastic and sparse-modelling methods** average many spectra compatible with the data or work in the singular-value basis.
* **Nevanlinna continuation** [Fei, Yeh and Gull 2021] enforces exactly the analytic structure ($-G$ maps the upper half-plane into itself) proved in Section 03.7.3.

!!! warning "Common mistake"
    Interpreting fine structure of a continued spectrum — a small shoulder, a kink, a narrow pseudogap — without checking that it is required by the data. Controls: vary the default model, the number of frequencies and the noise level; compare quantities that need no continuation (e.g. $-\mathrm{Im}\,\Sigma(i\omega_0)$, $G(\tau = \beta/2)$, which is proportional to the spectral weight within $\sim T$ of $\varepsilon_F$).

## 03.7 The self-energy and the Dyson equation

### 03.7.1 Equation of motion

For any two fermionic operators $A$, $B$ define $G_{AB}(z) = \int d\omega\,\rho_{AB}(\omega)/(z-\omega)$ through the Lehmann formula with $c_\alpha\to A$, $c^\dagger_\beta\to B$. Split $z = (z + E_n - E_m) + (E_m - E_n)$ in the numerator of each Lehmann term. The first piece cancels the denominator and the double sum gives $\langle\{A,B\}\rangle$, exactly as in Eq. (03.11). In the second piece $(E_m - E_n)\langle n|A|m\rangle = \langle n|[A,H]|m\rangle$. Hence

$$
z\,G_{AB}(z) = \langle\{A, B\}\rangle + G_{[A,H],B}(z).
\tag{03.24}
$$

Apply this to $A = c_{i\sigma}$, $B = c^\dagger_{j\sigma}$ with Eq. (03.13):

$$
\sum_l\left[(z + \mu)\delta_{il} - T_{il}\right]G_{lj}(z) = \delta_{ij} + U\,F_{ij}(z),\qquad F_{ij}(z) = G_{n_{i\bar\sigma}c_{i\sigma},\,c^\dagger_{j\sigma}}(z).
\tag{03.25}
$$

The left-hand side is $[G_0^{-1}G]_{ij}$ with $G_0(z) = (z + \mu - T)^{-1}$. The interaction produces a new, higher Green's function $F$. **Define** the self-energy matrix by $UF(z) = \Sigma(z)G(z)$. Then

$$
\boxed{\;G = G_0 + G_0\,\Sigma\,G\quad\Longleftrightarrow\quad G^{-1}(z) = G_0^{-1}(z) - \Sigma(z),\qquad G(\mathbf k, z) = \frac{1}{z - \xi_{\mathbf k} - \Sigma(\mathbf k, z)}\;}
\tag{03.26}
$$

(the last form for a single band with translation invariance). This is the **Dyson equation**. It is a definition, $\Sigma = G_0^{-1} - G^{-1}$; its content is that $\Sigma$ is usually much simpler than $G$: local in DMFT, a low-order diagram at weak coupling, a single pole in the Hubbard atom and the dimer. If the "interaction" were a one-body potential $V$, then $F = VG$ and $\Sigma = V$ exactly — the self-energy is the effective, energy-dependent potential felt by one added particle.

### 03.7.2 High-frequency expansion

Expand $G = 1/z + M^{(1)}/z^2 + M^{(2)}/z^3 + O(z^{-4})$ (Section 03.4). Then

$$
G^{-1} = z\left(1 + \frac{M^{(1)}}{z} + \frac{M^{(2)}}{z^2}\right)^{-1} = z - M^{(1)} - \frac{M^{(2)} - (M^{(1)})^2}{z} + O(z^{-2}).
$$

Subtracting from $G_0^{-1} = z - \xi_{\mathbf k}$ and using Eq. (03.14):

$$
\Sigma(\mathbf k, z) = \underbrace{U n_{\bar\sigma}}_{\Sigma_\infty\ (\text{Hartree})} + \frac{U^2 n_{\bar\sigma}(1 - n_{\bar\sigma})}{z} + O(z^{-2}).
\tag{03.27}
$$

The constant is the Hartree shift; the $1/z$ coefficient is fixed by the local charge fluctuations. Both are exact and $\mathbf k$-independent for the Hubbard model. Every DMFT or QMC code should check its $\Sigma(i\omega_n)$ against Eq. (03.27) at large $\omega_n$.

### 03.7.3 Analytic properties: $\mathrm{Im}\,\Sigma^R\le0$

Take a single orbital (or $\mathbf k$ state), $z = x + iy$ with $y>0$. From Eq. (03.7),

$$
\mathrm{Im}\,G(z) = -y\int d\omega'\frac{A(\omega')}{\vert z - \omega'\vert^2}<0,
\qquad
\mathrm{Im}\,G^{-1}(z) = -\frac{\mathrm{Im}\,G(z)}{\vert G(z)\vert^2} = \frac{y\int d\omega' A(\omega')\vert z-\omega'\vert^{-2}}{\left\vert\int d\omega' A(\omega')(z - \omega')^{-1}\right\vert^2}.
$$

By the Cauchy-Schwarz inequality with the normalised weight $A$ ($\int A = 1$, Eq. 03.11), $\left\vert\int A\,(z - \omega')^{-1}\right\vert^2\le\int A\,\vert z - \omega'\vert^{-2}$. Therefore $\mathrm{Im}\,G^{-1}(z)\ge y$ and

$$
\mathrm{Im}\,\Sigma(z) = \mathrm{Im}\left[z - \xi - G^{-1}(z)\right] = y - \mathrm{Im}\,G^{-1}(z)\ \le\ 0\qquad(y>0).
\tag{03.28}
$$

Letting $y\to0^+$: $\mathrm{Im}\,\Sigma^R(\omega)\le0$. A continued or approximate self-energy with $\mathrm{Im}\,\Sigma^R>0$ anywhere is unphysical (it would describe a quasiparticle whose amplitude grows). Together with analyticity and Eq. (03.27), $\Sigma(z) - \Sigma_\infty$ has its own spectral representation with a non-negative weight of total integral $U^2n_{\bar\sigma}(1-n_{\bar\sigma})$.

## 03.8 Quasiparticles: weight $Z$, mass and lifetime

Near a solution $E_{\mathbf k}$ of $E_{\mathbf k} - \xi_{\mathbf k} - \mathrm{Re}\,\Sigma^R(\mathbf k, E_{\mathbf k}) = 0$ expand the denominator of Eq. (03.26) to first order in $\omega - E_{\mathbf k}$:

$$
\omega - \xi_{\mathbf k} - \Sigma^R(\mathbf k,\omega) \approx (\omega - E_{\mathbf k})\left(1 - \partial_\omega\mathrm{Re}\,\Sigma^R\big\vert_{E_{\mathbf k}}\right) - i\,\mathrm{Im}\,\Sigma^R(\mathbf k, E_{\mathbf k}).
$$

Dividing numerator and denominator by $1 - \partial_\omega\mathrm{Re}\Sigma$:

$$
G^R(\mathbf k,\omega)\approx\frac{Z_{\mathbf k}}{\omega - E_{\mathbf k} + i\Gamma_{\mathbf k}} + G_{\text{inc}},\qquad
Z_{\mathbf k} = \left(1 - \frac{\partial\,\mathrm{Re}\,\Sigma^R(\mathbf k,\omega)}{\partial\omega}\Big\vert_{E_{\mathbf k}}\right)^{-1},\qquad
\Gamma_{\mathbf k} = -Z_{\mathbf k}\,\mathrm{Im}\,\Sigma^R(\mathbf k, E_{\mathbf k}).
\tag{03.29}
$$

The spectral function contains a Lorentzian of weight $Z_{\mathbf k}$ and half width $\Gamma_{\mathbf k}$; the remaining weight $1 - Z_{\mathbf k}$ (sum rule, Eq. 03.11) is in the incoherent part $G_{\text{inc}}$ — Hubbard bands, satellites, multi-particle continua. In time, $G^R(\mathbf k,t)\approx-iZ_{\mathbf k}e^{-iE_{\mathbf k}t - \Gamma_{\mathbf k}t}$: the added electron survives with probability $\propto e^{-2\Gamma_{\mathbf k}t}$, a lifetime $\tau_{\mathbf k} = 1/(2\Gamma_{\mathbf k})$. The concept is useful when $\Gamma_{\mathbf k}\ll\vert E_{\mathbf k}\vert$, which in a Fermi liquid holds near $\varepsilon_F$ because $-\mathrm{Im}\,\Sigma^R\propto\omega^2 + \pi^2T^2$ ([Chapter 5](ch05-fermi-liquid.md)).

Write the spectral representation of Section 03.7.3 as $\Sigma^R(\omega) = \Sigma_\infty + \int d\omega'\,\Gamma(\omega')/(\omega - \omega' + i0^+)$ with $\Gamma = -\mathrm{Im}\,\Sigma^R/\pi\ge0$. Then $\partial_\omega\mathrm{Re}\,\Sigma^R(0) = -\int d\omega'\,\Gamma(\omega')/\omega'^2\le0$, finite in a Fermi liquid because $\Gamma\propto\omega'^2$ near $\varepsilon_F$. Hence $0<Z\le1$. Differentiating the pole condition along $\mathbf k$ gives the renormalised velocity

$$
\mathbf v^*_{\mathbf k} = \nabla_{\mathbf k}E_{\mathbf k} = Z_{\mathbf k}\left(\nabla_{\mathbf k}\xi_{\mathbf k} + \nabla_{\mathbf k}\mathrm{Re}\,\Sigma\right),\qquad
\frac{m^*}{m} = \frac{1}{Z}\quad\text{if }\Sigma\text{ is }\mathbf k\text{-independent}.
\tag{03.30}
$$

**Matsubara estimate.** At low $T$ in a Fermi liquid, $\mathrm{Im}\,\Sigma(i\omega_n)\approx(1 - Z^{-1})\omega_n$ for small $\omega_n$ (continue the linear real-axis behaviour $\mathrm{Re}\Sigma\approx(1 - Z^{-1})\omega$ to $\omega\to i\omega_n$). The standard estimator is therefore

$$
Z\approx\left(1 - \frac{\mathrm{Im}\,\Sigma(i\omega_0)}{\omega_0}\right)^{-1},
\tag{03.31}
$$

which requires no continuation and becomes exact as $T\to0$.

!!! example "Kagome check"
    In real materials $Z$ is read off ARPES as the ratio of the measured to the DFT Fermi velocity (when $\Sigma$ is roughly $\mathbf k$-independent). Correlated transition-metal oxides give the scale: SrVO$_3$ shows a mass enhancement of roughly 2 with a lower Hubbard band roughly 1.5-2 eV below $\varepsilon_F$; Sr$_2$RuO$_4$ has quasiparticle masses of roughly 3-5 times the band mass from quantum oscillations [Mackenzie and Maeno 2003]. In the AV$_3$Sb$_5$ kagome metals the V-$d$ bands near $\varepsilon_F$ are only moderately renormalised compared with DFT, whereas in kagome compounds whose flat band lies close to $\varepsilon_F$ (FeGe, Fe$_3$Sn$_2$, CoSn-type) the flat-band states are strongly affected by correlations. A finite cluster has no continuum, so there "$Z$" means the weight of the lowest addition pole; Lab 03 part D computes it for a ring (Section 03.12).

## 03.9 Exact examples

### 03.9.1 The Hubbard atom

One site, $H = Un_\uparrow n_\downarrow - \mu(n_\uparrow + n_\downarrow)$. Four eigenstates: $\vert0\rangle$ (energy 0), $\vert\uparrow\rangle$, $\vert\downarrow\rangle$ (energy $-\mu$) and $\vert\uparrow\downarrow\rangle$ (energy $U - 2\mu$); $\mathcal Z = 1 + 2e^{\beta\mu} + e^{-\beta(U - 2\mu)}$. The operator $c^\dagger_\uparrow$ connects $\vert0\rangle\to\vert\uparrow\rangle$ (excitation energy $-\mu$) and $\vert\downarrow\rangle\to\vert\uparrow\downarrow\rangle$ (energy $U - \mu$), both with unit matrix elements up to sign. Eq. (03.4) then gives

$$
G_{\text{at}}(z) = \frac{1 - n}{z + \mu} + \frac{n}{z + \mu - U},\qquad
n = \langle n_\downarrow\rangle = \frac{e^{\beta\mu} + e^{-\beta(U-2\mu)}}{\mathcal Z}.
\tag{03.32}
$$

The weight of each pole is a thermal probability: $1 - n$ that the opposite spin is absent (add at cost $-\mu$), $n$ that it is present (add at cost $U - \mu$). Now compute $\Sigma = G_0^{-1} - G^{-1}$ with $G_0^{-1} = z + \mu\equiv a$:

$$
\begin{aligned}
G_{\text{at}} &= \frac{(1-n)(a - U) + na}{a(a - U)} = \frac{a - U(1-n)}{a(a - U)},\\
\Sigma_{\text{at}} &= a - \frac{a(a-U)}{a - U(1-n)} = \frac{aUn}{a - U(1-n)}
= Un + \frac{U^2n(1-n)}{z + \mu - U(1-n)}.
\end{aligned}
\tag{03.33}
$$

It has exactly the high-frequency form Eq. (03.27), with the sum of the series contained in a single pole. At half filling ($\mu = U/2$, $n = 1/2$),

$$
\Sigma_{\text{at}}(z) = \frac U2 + \frac{U^2}{4z},\qquad G_{\text{at}}(z) = \frac{1}{2}\left[\frac{1}{z + U/2} + \frac{1}{z - U/2}\right].
\tag{03.34}
$$

$\Sigma$ diverges at $z = 0$ and $G(0) = 0$: the Mott insulator has a **zero** of the Green's function where the metal had a pole. This is the simplest example of a Luttinger surface (Section 03.11).

### 03.9.2 Hubbard-I

Hubbard's first approximation (1963) replaces the lattice self-energy by the atomic one, $\Sigma(\mathbf k, z)\approx\Sigma_{\text{at}}(z)$, equivalently $G(\mathbf k, z) = [G_{\text{at}}^{-1}(z) - \varepsilon_{\mathbf k}]^{-1}$. At half filling, with Eq. (03.34) and $\omega$ measured from $\mu$:

$$
G^{-1}(\mathbf k, z) = \frac{z^2 - U^2/4}{z} - \varepsilon_{\mathbf k} = 0\ \Rightarrow\ 
E_\pm(\mathbf k) = \frac{\varepsilon_{\mathbf k}}{2}\pm\sqrt{\frac{\varepsilon_{\mathbf k}^2}{4} + \frac{U^2}{4}}.
\tag{03.35}
$$

Two "Hubbard bands", each with half the bare bandwidth at large $U$ and weights $\frac12(1\pm\varepsilon_{\mathbf k}/\sqrt{\varepsilon_{\mathbf k}^2 + U^2})$ (Problem 03.3). For a band $\varepsilon\in[-W/2, W/2]$, the top of $E_-$ is at $\varepsilon = W/2$ and the bottom of $E_+$ at $\varepsilon = -W/2$, giving a gap $2\left(\sqrt{W^2/16 + U^2/4} - W/4\right)>0$ for *every* $U>0$. Hubbard-I therefore describes the strong-coupling spectrum but never a metal at half filling, has no quasiparticle peak, and violates the Luttinger theorem away from half filling. It is still used as an impurity "solver" for localized $4f$ shells in DFT+DMFT.

### 03.9.3 The Hubbard dimer: an exact self-energy with momentum dependence

Two sites, hopping $-t$, $\mu = U/2$, two electrons. Use the bonding and antibonding orbitals $b_\sigma = (c_{1\sigma} + c_{2\sigma})/\sqrt2$, $a_\sigma = (c_{1\sigma} - c_{2\sigma})/\sqrt2$ — the "momenta" $k = 0$ and $k = \pi$ — with $\varepsilon_b = -t$, $\varepsilon_a = +t$.

**Step 1: the two-electron ground state.** It is a spin singlet, even under the site exchange $1\leftrightarrow2$ (under which $b\to b$, $a\to-a$). The only even singlets are $\vert bb\rangle = b^\dagger_\uparrow b^\dagger_\downarrow\vert0\rangle$ and $\vert aa\rangle = a^\dagger_\uparrow a^\dagger_\downarrow\vert0\rangle$. Expand both in site operators:

$$
\vert bb\rangle = \tfrac12\left(c^\dagger_{1\uparrow}c^\dagger_{1\downarrow} + c^\dagger_{2\uparrow}c^\dagger_{2\downarrow} + c^\dagger_{1\uparrow}c^\dagger_{2\downarrow} + c^\dagger_{2\uparrow}c^\dagger_{1\downarrow}\right)\vert0\rangle,\qquad
\vert aa\rangle = \tfrac12\left(c^\dagger_{1\uparrow}c^\dagger_{1\downarrow} + c^\dagger_{2\uparrow}c^\dagger_{2\downarrow} - c^\dagger_{1\uparrow}c^\dagger_{2\downarrow} - c^\dagger_{2\uparrow}c^\dagger_{1\downarrow}\right)\vert0\rangle.
$$

The interaction $U\sum_in_{i\uparrow}n_{i\downarrow}$ gives $U$ on the doubly occupied (ionic) components and 0 on the covalent ones. Both states have ionic part $\frac12(c^\dagger_{1\uparrow}c^\dagger_{1\downarrow} + c^\dagger_{2\uparrow}c^\dagger_{2\downarrow})\vert0\rangle$ of norm squared $\frac12$, so $\langle bb\vert V\vert bb\rangle = \langle aa\vert V\vert aa\rangle = \langle aa\vert V\vert bb\rangle = U/2$. In the basis $\{\vert bb\rangle,\vert aa\rangle\}$ (and before subtracting $2\mu = U$):

$$
H_2 = \begin{pmatrix}-2t + U/2 & U/2\\ U/2 & 2t + U/2\end{pmatrix},\qquad
E^{(2)}_0 = \frac U2 - c,\quad c\equiv\sqrt{4t^2 + \frac{U^2}{4}}.
\tag{03.36}
$$

The ground state is $\vert0\rangle = u\vert bb\rangle - v\vert aa\rangle$ with $u^2 = \frac12(1 + 2t/c)$, $v^2 = \frac12(1 - 2t/c)$ (from the first row, $(c - 2t)u = (U/2)v$, and $(c-2t)(c+2t) = U^2/4$). At $U = 0$, $u = 1$: the Fermi sea. As $U\to\infty$, $u = v = 1/\sqrt2$: the Heitler-London singlet with no double occupancy.

**Step 2: one- and three-electron states.** With one electron, $b^\dagger_\sigma\vert0\rangle$ and $a^\dagger_\sigma\vert0\rangle$ have energies $\mp t$ and no interaction. With three electrons every configuration has exactly one doubly occupied site, so $V = U$ identically and $b^\dagger_\uparrow a^\dagger_\uparrow a^\dagger_\downarrow\vert0\rangle$, $a^\dagger_\uparrow b^\dagger_\uparrow b^\dagger_\downarrow\vert0\rangle$ have energies $t + U$ and $-t + U$.

**Step 3: poles and weights for $k = 0$.** Removing: $b_\uparrow\vert0\rangle = u\,b^\dagger_\downarrow\vert{\rm vac}\rangle$ (the $\vert aa\rangle$ part is annihilated), weight $u^2$, pole at $\omega = E^{(2)}_0 - E^{(1)} - \mu = (U/2 - c) - (-t) - U/2 = t - c$. Adding: $b^\dagger_\uparrow\vert0\rangle = -v\,b^\dagger_\uparrow a^\dagger_\uparrow a^\dagger_\downarrow\vert{\rm vac}\rangle$, weight $v^2$, pole at $\omega = (t + U) - (U/2 - c) - U/2 = t + c$. So

$$
G(k{=}0, z) = \frac{u^2}{z - t + c} + \frac{v^2}{z - t - c},
\qquad\text{and}\qquad G(k{=}\pi, z) = \frac{u^2}{z + t - c} + \frac{v^2}{z + t + c}
\tag{03.37}
$$

by particle-hole symmetry. The weights sum to 1 (Eq. 03.11) and the first moment is $u^2(t - c) + v^2(t + c) = t - c(u^2 - v^2) = t - 2t = -t = \varepsilon_b$, as Eq. (03.14) demands at half filling.

**Step 4: the self-energy.** Put Eq. (03.37) over a common denominator:

$$
G(0,z) = \frac{u^2(z - t - c) + v^2(z - t + c)}{(z - t)^2 - c^2} = \frac{z - t - c\,(u^2 - v^2)}{(z-t)^2 - c^2} = \frac{z - 3t}{(z-t)^2 - c^2},
$$

using $u^2 - v^2 = 2t/c$. Expand the denominator: $(z - t)^2 - c^2 = z^2 - 2tz - 3t^2 - U^2/4 = (z + t)(z - 3t) - U^2/4$. Hence

$$
G^{-1}(0,z) = z + t - \frac{U^2/4}{z - 3t}.
$$

With $G_0^{-1} = z - \varepsilon_b = z + t$ (the Hartree term $U/2$ cancels $\mu = U/2$), $\tilde\Sigma = G_0^{-1} - G^{-1} = (U^2/4)/(z - 3t)$. Repeating for $k = \pi$ (or using particle-hole symmetry) gives the general result

$$
\boxed{\;\Sigma(k, z) = \frac U2 + \frac{U^2/4}{z + 3\varepsilon_k}\,,\qquad \varepsilon_{0} = -t,\ \varepsilon_\pi = +t .\;}
\tag{03.38}
$$

Check: the poles of $G = 1/(z - \varepsilon_k - \tilde\Sigma)$ solve $(z - \varepsilon_k)(z + 3\varepsilon_k) = U^2/4$, i.e. $z = -\varepsilon_k\pm\sqrt{4\varepsilon_k^2 + U^2/4} = -\varepsilon_k\pm c$, as found in Step 3. The high-frequency tail $\tilde\Sigma\approx U^2/(4z)$ agrees with Eq. (03.27) for $n_{\bar\sigma} = 1/2$. The lab output confirms all of this (for $U = 4t$, $c = 2\sqrt2\,t$):

```text
bonding    : particle poles [3.828427] weights [0.146447]
             hole poles     [-1.828427] weights [0.853553]
[PASS] bonding: Sigma(z) = U/2 + (U^2/4)/(z + 3 eps_k) (max diff 2.4e-15)
[PASS] bonding: second-order Sigma^(2) equals the exact Sigma - U/2 for the dimer (max diff 4.5e-15)
             Hubbard-I poles [-2.561553  1.561553]  (exact [-1.828427  3.828427])
```

The weights are $v^2 = \frac12(1 - 1/\sqrt2) = 0.146447$ and $u^2 = 0.853553$.

!!! note "What the dimer teaches"
    1. The exact $\Sigma$ is a single pole, but its position $-3\varepsilon_k$ depends on $k$: the self-energy is **non-local**. Hubbard-I ($\Sigma = U/2 + U^2/4z$) misses exactly this shift; its poles $\varepsilon_k/2\pm\sqrt{\varepsilon_k^2/4 + U^2/4}$ are wrong at every $U$ (Lab: $-2.56$, $1.56$ versus exact $-1.83$, $3.83$ at $U = 4t$ for $k = 0$).
    2. The exact poles $-\varepsilon_k\pm c$ disperse *opposite* to the bare band: the upper Hubbard state at $k = 0$ lies above the one at $k = \pi$. The added electron or hole moves in a singlet (antiferromagnetic) background — a two-site precursor of the spin-polaron physics of doped Mott insulators.
    3. Because $\tilde\Sigma$ is $O(U^2)$ with no higher terms, second-order perturbation theory (Section 03.10) is *exact* for the dimer — checked in the lab to $4.5\times10^{-15}$. Odd orders vanish for any half-filled bipartite cluster (Problem 03.4); higher even orders do not.
    4. The residue of the quasiparticle pole at $k=0$, $u^2 = \frac12(1 + 2t/c)$, equals $Z = (1 - \partial_\omega\tilde\Sigma)^{-1}$ evaluated at the pole (Problem 03.5).

![Hubbard dimer](../figures/ch03/dimer_spectral.png)

*Figure 03.2 — Hubbard dimer at half filling. Left: local spectral function $A_{11}(\omega)$ at $U = 4t$ from Lanczos (line, $\eta = 0.08$) and the exact Lehmann poles of the bonding and antibonding channels (bars). Centre: exact $\mathrm{Re}\,\Sigma$ and $-\mathrm{Im}\,\Sigma$ (with $0^+ = 0.03$) for both channels; the poles at $\omega = \pm3t$. Right: pole positions versus $U$, exact (solid) and Hubbard-I (dotted).*

## 03.10 Feynman diagrams: a first look and the second-order self-energy

### 03.10.1 The expansion

Split $H = H_0 + V$ with $H_0$ quadratic (here $T - \mu N$) and $V = U\sum_l n_{l\uparrow}n_{l\downarrow}$. Define interaction-picture operators $O_I(\tau) = e^{H_0\tau}Oe^{-H_0\tau}$. Differentiating $S(\tau) = e^{H_0\tau}e^{-H\tau}$ gives $\partial_\tau S = -V_I(\tau)S$, solved by the time-ordered exponential

$$
e^{-\beta H} = e^{-\beta H_0}\,S(\beta),\qquad S(\beta) = T_\tau\exp\left(-\int_0^\beta d\tau'\,V_I(\tau')\right).
$$

Inserting this into Eq. (03.15) and dividing by $\mathcal Z/\mathcal Z_0 = \langle S(\beta)\rangle_0$:

$$
G_{ij}(\tau) = -\frac{\left\langle T_\tau\,S(\beta)\,c_{i}(\tau)c^\dagger_{j}(0)\right\rangle_0}{\langle S(\beta)\rangle_0}
= -\sum_{m=0}^\infty\frac{(-1)^m}{m!}\int_0^\beta d\tau_1\cdots d\tau_m\left\langle T_\tau V_I(\tau_1)\cdots V_I(\tau_m)c_i(\tau)c^\dagger_j(0)\right\rangle_{0,\ \text{connected}}.
\tag{03.39}
$$

Two theorems make this a diagrammatic expansion. **Wick's theorem**: for a quadratic $H_0$, a $T_\tau$-ordered thermal average of creation and annihilation operators equals the sum over all complete pairings, each pairing $\langle T_\tau c_a(\tau_a)c^\dagger_b(\tau_b)\rangle_0 = -G^0_{ab}(\tau_a - \tau_b)$, times the sign of the permutation needed to bring paired operators next to each other. **Linked-cluster theorem**: the denominator cancels every term containing a piece disconnected from the external points, so only connected pairings remain. Each pairing is drawn as a diagram: lines for $G^0$, dots for the interaction vertices. A closed fermion loop carries a factor $-1$.

### 03.10.2 First order: Hartree

With $m = 1$ the external $c_{i\sigma}(\tau)$ and $c^\dagger_{j\sigma}(0)$ must pair with the $\sigma$ operators of $n_{l\sigma}(\tau_1)n_{l\bar\sigma}(\tau_1)$, and $n_{l\bar\sigma}$ pairs with itself, giving $\langle n_{l\bar\sigma}\rangle_0$. Result: $\Sigma^{(1)}_{lm} = \delta_{lm}Un_{\bar\sigma}$ — the Hartree term, the first term of Eq. (03.27). For the on-site interaction there is no Fock (exchange) term, because $V$ couples only opposite spins. At half filling on a particle-hole symmetric lattice, $Un_{\bar\sigma} = U/2$ is exactly cancelled by $\mu = U/2$; away from it, one absorbs the Hartree shift into $G^0$ (self-consistent Hartree) and drops all "tadpole" insertions from higher orders.

### 03.10.3 Second order: derivation

For $m = 2$ the prefactor is $-\frac{1}{2!}(-1)^2 = -\frac12$, and the two vertices can be interchanged, giving a factor 2 that cancels the $\frac12$:

$$
G^{(2)}_{ij}(\tau) = -U^2\sum_{lm}\int d\tau_1 d\tau_2\,\Big\langle T_\tau\, c_{i\sigma}(\tau)\,[c^\dagger_{l\sigma}c_{l\sigma}](\tau_1)\,[c^\dagger_{m\sigma}c_{m\sigma}](\tau_2)\,c^\dagger_{j\sigma}(0)\Big\rangle_0\,\Big\langle T_\tau[c^\dagger_{l\bar\sigma}c_{l\bar\sigma}](\tau_1)[c^\dagger_{m\bar\sigma}c_{m\bar\sigma}](\tau_2)\Big\rangle_0 ,
$$

where the spin-$\sigma$ and spin-$\bar\sigma$ operators factorise because $H_0$ conserves each spin. Take the non-tadpole pairings.

* Spin $\sigma$: pair $(c_i(\tau), c^\dagger_l(\tau_1))$, $(c_l(\tau_1), c^\dagger_m(\tau_2))$, $(c_m(\tau_2), c^\dagger_j(0))$. The operators are already adjacent, so the sign is $+$ and the product is $(-G^0_{il})(-G^0_{lm})(-G^0_{mj}) = -G^0_{il}(\tau - \tau_1)G^0_{lm}(\tau_1 - \tau_2)G^0_{mj}(\tau_2)$.
* Spin $\bar\sigma$: pair $(c_l(\tau_1), c^\dagger_m(\tau_2))$, giving $-G^0_{lm}(\tau_1 - \tau_2)$, and the remaining $\langle T_\tau c^\dagger_l(\tau_1)c_m(\tau_2)\rangle_0 = -\langle T_\tau c_m(\tau_2)c^\dagger_l(\tau_1)\rangle_0 = +G^0_{ml}(\tau_2 - \tau_1)$. Product: $-G^0_{lm}(\tau_1 - \tau_2)G^0_{ml}(\tau_2 - \tau_1)$ — the minus sign of the closed loop.

Multiplying, $G^{(2)} = -U^2\int\int G^0_{il}(\tau - \tau_1)\left[G^0_{lm}G^0_{lm}G^0_{ml}\right](\tau_1 - \tau_2)\,G^0_{mj}(\tau_2)$. Comparing with the second-order term of Dyson's equation, $G^0\Sigma G^0$ (a double convolution in $\tau$):

$$
\boxed{\;\Sigma^{(2)}_{lm,\sigma}(\tau) = -U^2\,G^0_{lm,\sigma}(\tau)\,G^0_{lm,\bar\sigma}(\tau)\,G^0_{ml,\bar\sigma}(-\tau).\;}
\tag{03.40}
$$

Diagrammatically: the electron emits an opposite-spin particle-hole pair at $\tau_2$ and reabsorbs it at $\tau_1$ (the "sunset" or bubble diagram).

### 03.10.4 Frequency representation

Diagonalise $H_0$: $G^0_{lm}(\tau) = \sum_a\psi_a(l)\psi^*_a(m)g_a(\tau)$, where for $0<\tau<\beta$, $g_a(\tau) = -(1 - f_a)e^{-\xi_a\tau}$ and $g_a(-\tau) = f_ae^{\xi_a\tau}$ ($f_a = f(\xi_a)$). Then for $0<\tau<\beta$

$$
-U^2 g_a(\tau)g_b(\tau)g_c(-\tau) = -U^2(1 - f_a)(1 - f_b)f_c\,e^{-(\xi_a + \xi_b - \xi_c)\tau}.
$$

Transform with $\int_0^\beta d\tau\,e^{(i\omega_n - E)\tau} = -(1 + e^{-\beta E})/(i\omega_n - E)$ (using $e^{i\omega_n\beta} = -1$), $E = \xi_a + \xi_b - \xi_c$:

$$
U^2(1 - f_a)(1 - f_b)f_c\left(1 + e^{-\beta(\xi_a + \xi_b - \xi_c)}\right)\frac{1}{i\omega_n - E}.
$$

Now use $(1 - f)e^{-\beta\xi} = f$ and $fe^{\beta\xi} = 1 - f$: the second term becomes $f_af_b(1 - f_c)$. Therefore

$$
\Sigma^{(2)}_{lm}(i\omega_n) = U^2\sum_{abc}\psi_a(l)\psi^*_a(m)\,\psi_b(l)\psi^*_b(m)\,\psi_c(m)\psi^*_c(l)\;
\frac{(1 - f_a)(1 - f_b)f_c + f_af_b(1 - f_c)}{i\omega_n - \xi_a - \xi_b + \xi_c}.
\tag{03.41}
$$

The numerator has a transparent meaning: two particles and one hole above the Fermi sea (first term) or two holes and one particle (second term). For a single band with translation invariance, $a, b, c$ become momenta with $\mathbf k = \mathbf k_a + \mathbf k_b - \mathbf k_c$ and

$$
\Sigma^{(2)}(\mathbf k, i\omega_n) = \frac{U^2}{N^2}\sum_{\mathbf k_b,\mathbf k_c}\frac{(1 - f_a)(1 - f_b)f_c + f_af_b(1-f_c)}{i\omega_n - \xi_{\mathbf k_a} - \xi_{\mathbf k_b} + \xi_{\mathbf k_c}},\qquad \mathbf k_a = \mathbf k - \mathbf k_b + \mathbf k_c .
\tag{03.42}
$$

On the real axis $-\mathrm{Im}\,\Sigma^{(2)R}(\mathbf k,\omega) = \pi\frac{U^2}{N^2}\sum[\ldots]\,\delta(\omega - \xi_a - \xi_b + \xi_c)\ge0$: the decay rate is the phase space for creating a particle-hole pair, which at $T = 0$ vanishes as $\omega^2$ for a Fermi surface without special features ([Chapter 5](ch05-fermi-liquid.md)). Near a van Hove singularity — at the M points of the kagome lattice — the phase space is enhanced and the $\omega^2$ law acquires logarithmic corrections; this is one motivation for the research project of this chapter.

**Check on the atom.** One level at $\xi = 0$ with $f = \frac12$ (half filling, Hartree absorbed): Eq. (03.41) gives $U^2(\frac18 + \frac18)/i\omega_n = U^2/(4i\omega_n)$, which is the exact $\tilde\Sigma_{\text{at}}$ of Eq. (03.34). So the signs of Eq. (03.40) are right and, for the half-filled atom, second order is exact. Away from half filling it is not (Problem 03.7).

!!! note "Skeleton diagrams and conserving approximations"
    Replacing every $G^0$ in a diagram by the full $G$ and keeping only diagrams without self-energy insertions ("skeletons") reorganises the series. Luttinger and Ward showed that the skeleton diagrams derive from a functional $\Phi[G]$ with $\Sigma = \delta\Phi/\delta G$, and the grand potential is $\Omega = -T\,\mathrm{Tr}\ln(-G^{-1}) - T\,\mathrm{Tr}\,\Sigma G + \Phi[G]$. Any approximation defined by a truncated $\Phi$ (Hartree-Fock, self-consistent second order, GW, FLEX) is *conserving* in the sense of Baym and Kadanoff: it respects particle-number, momentum and energy conservation in its response functions. DMFT ([Chapter 14](ch14-dmft.md)) is the approximation $\Phi\approx\sum_i\phi[G_{ii}]$.

## 03.11 The Luttinger theorem

**Statement.** For a translation-invariant system of fermions at $T = 0$ whose ground state is adiabatically connected to the non-interacting one (and, more generally, whenever the conditions below hold), the number of electrons per spin and unit cell equals the fraction of the Brillouin zone where $G(\mathbf k,\omega = 0) > 0$:

$$
\boxed{\;n_\sigma = \sum_{\text{bands}}\int_{\rm BZ}\frac{d^d k}{V_{\rm BZ}}\,\theta\big(\mathrm{Re}\,G_\sigma(\mathbf k, 0)\big)\;}
\tag{03.43}
$$

(for several bands, count the positive eigenvalues of the Hermitian matrix $G(\mathbf k, 0)$). In a Fermi liquid $G(\mathbf k,0) = -1/(\xi_{\mathbf k} + \Sigma(\mathbf k,0))$ changes sign only at the Fermi surface, and Eq. (03.43) says that **the Fermi-surface volume is not changed by interactions**, even though its shape can be.

**Derivation of the structure.** At $T = 0$, $n_\sigma = \sum_{\mathbf k}\int_{-\infty}^0 d\omega\,A(\mathbf k,\omega)$ per site (Eq. 03.9). Use the identity, valid for $G^{-1} = \omega - \xi - \Sigma$,

$$
G = \partial_\omega\ln G^{-1} + G\,\partial_\omega\Sigma,
$$

which follows from $\partial_\omega\ln G^{-1} = (1 - \partial_\omega\Sigma)G$. Then

$$
n_\sigma = -\frac1\pi\mathrm{Im}\sum_{\mathbf k}\int_{-\infty}^0 d\omega\,\partial_\omega\ln G^{R,-1}(\mathbf k,\omega) \;-\; \frac1\pi\mathrm{Im}\sum_{\mathbf k}\int_{-\infty}^0 d\omega\,G^R\,\partial_\omega\Sigma^R .
$$

The first integral is a difference of arguments of $G^{R,-1} = \omega - \xi - \mathrm{Re}\Sigma + i\vert\mathrm{Im}\Sigma\vert$. At $\omega\to-\infty$ it is a large negative number just above the real axis, argument $\pi$. At $\omega = 0$, where $\mathrm{Im}\,\Sigma^R(\mathbf k, 0) = 0^-$ in a Fermi liquid, it is $-\xi_{\mathbf k} - \mathrm{Re}\Sigma(\mathbf k,0) + i0^+$, argument 0 if this is positive (an occupied state) and $\pi$ if negative. So the first term counts $\theta(-\xi_{\mathbf k} - \mathrm{Re}\Sigma(\mathbf k,0)) = \theta(\mathrm{Re}\,G(\mathbf k,0))$. The second term, the "Luttinger integral" $I_L$, vanishes order by order in skeleton perturbation theory: Luttinger and Ward showed that $I_L$ is the change of $\Phi[G]$ under a uniform shift of all internal frequencies, which is zero because $\Phi$ is a sum of closed diagrams in which every internal frequency is integrated. This gives Eq. (03.43).

**Conditions and caveats.**

1. $\mathrm{Im}\,\Sigma(\mathbf k, 0) = 0$ (no residual scattering at $\varepsilon_F$) and existence of $\Phi[G]$ — both perturbative assumptions.
2. Eq. (03.43) counts sign changes of $G(\mathbf k,0)$ through **poles** (Fermi surface) and through **zeros** (where $\Sigma$ diverges: "Luttinger surfaces"). The half-filled atom, Eq. (03.34), has $\Sigma\propto1/\omega$ and a zero of $G$ at $\omega = 0$; in a Mott insulator with particle-hole symmetry the zeros make up the count [Dzyaloshinskii 2003]. Away from particle-hole symmetry, counterexamples in which the Luttinger integral is non-zero for Mott insulators are known; treat zero-counting with care.
3. A topological proof by Oshikawa (2000) derives the Fermi-surface volume from flux insertion for any Fermi liquid, and shows that a "small" Fermi surface that violates the count requires additional topological order. This is the language of the large versus small Fermi surface debate in heavy fermions ([Chapter 27](ch27-heavy-fermions.md)) and cuprates ([Chapter 28](ch28-cuprates-nickelates.md)).

!!! example "Kagome check"
    In CsV$_3$Sb$_5$ ARPES and quantum oscillations see Fermi pockets whose total volume must, by Eq. (03.43), match the electron count of the normal state; correlations can move pockets across the van Hove energy (a Lifshitz-type change of shape) but not change the total volume. In the charge-density-wave phase the unit cell is enlarged and the count is done in the reconstructed (folded) zone. A Luttinger count is a cheap consistency check of any DFT+$\Sigma$ calculation: integrate $\theta(\mathrm{Re}\,G(\mathbf k,0))$ over the zone and compare with the filling.

## 03.12 Finite clusters: a ring and a kagome cluster

Exact diagonalisation of small clusters gives exact Lehmann representations, so every statement above can be checked to machine precision. Two systems are used in the lab.

**The 6-site Hubbard ring at half filling** (allowed momenta $k = 2\pi m/6$, $\varepsilon_k = -2t\cos k$). For each $k$ the lab verifies $M^{(0)} = 1$, $M^{(1)} = \varepsilon_k$ and $M^{(2)} = \varepsilon_k^2 + U^2/4$ (Eq. 03.14 with $\mu = U/2$, $n_{\bar\sigma} = \frac12$):

```text
k = 0*2pi/6: M0 = 1.0000000000, M1 = -2.000000 (eps_k = -2.000000), M2 = 8.000000 (eps_k^2 + U^2/4 = 8.000000)
k = 1*2pi/6: M0 = 1.0000000000, M1 = -1.000000 (eps_k = -1.000000), M2 = 5.000000 (eps_k^2 + U^2/4 = 5.000000)
```

At $U = 0$ the state $k = 2\pi/3$ is the lowest empty one, and adding an electron there is a single pole of weight 1. With interactions the weight of the lowest addition pole — the finite-size analogue of $Z$ — drops and the pole moves up:

| $U/t$ | lowest addition pole $\omega/t$ | its weight | total addition weight | poles with weight $>10^{-8}$ |
|---|---|---|---|---|
| 0 | 1.0000 | 1.0000 | 1.0000 | 1 |
| 1 | 1.0080 | 0.9833 | 0.9923 | 10 |
| 2 | 1.0443 | 0.9336 | 0.9677 | 15 |
| 4 | 1.3138 | 0.7599 | 0.8689 | 16 |
| 8 | 2.6791 | 0.4775 | 0.6947 | 16 |

The loss of weight $1 - Z$ is $0.0167$ at $U = t$ and $0.0664$ at $U = 2t$: a ratio of $3.98$, i.e. $1 - Z\propto U^2$ at weak coupling, as second-order perturbation theory predicts. Weight also leaks from the addition to the removal side (total addition weight $0.69$ at $U = 8t$), because the ground state is no longer a Slater determinant. The second-order self-energy, Eq. (03.41), is compared with the exact $\tilde\Sigma = \Sigma - U/2$ at three complex frequencies:

```text
U=0.25: max relative difference |Sigma_exact - U/2 - Sigma^(2)| / |Sigma^(2)| = 0.0038
U=0.5: max relative difference |Sigma_exact - U/2 - Sigma^(2)| / |Sigma^(2)| = 0.0151
U=1.0: max relative difference |Sigma_exact - U/2 - Sigma^(2)| / |Sigma^(2)| = 0.0607
```

The relative error grows by a factor of 4 for each doubling of $U$, so the remainder is $O(U^4)$, not $O(U^3)$: the third-order term vanishes, for the symmetry reason proved in Problem 03.4.

**The 12-site kagome cluster** ($2\times2$ unit cells, periodic boundaries) with $N_\uparrow = N_\downarrow = 4$, i.e. 2 electrons per unit cell or $n = 2/3$ per site. The cluster's momenta are $\Gamma$ and the three M points; with the scslib sign ($t>0$) the single-particle levels are $-4t$ ($\Gamma$, lowest band), $-2t$ (three M points, lowest band: the lower van Hove energy), $0$ (three M points, middle band: the upper van Hove energy) and $+2t$ (five states: flat band at $\Gamma$ and M, and the band touching it at $\Gamma$). Four up electrons fill $-4t$ and the three $-2t$ states, a closed shell with $E_0 = 2(-4 - 3\cdot2)t = -20t$. In the infinite lattice this filling puts $\varepsilon_F$ at the Dirac points ($-t$), which the $2\times2$ cluster does not contain — hence its finite-size gap $2t$. (By the particle-hole transformation $c\to c^\dagger$, the same cluster describes the opposite sign of $t$ at $n = 4/3$.) The sectors have up to 392 040 states, so the lab builds the Hamiltonian with a vectorised routine (cross-checked against `fock.hubbard_hamiltonian` on a small sector) and uses Lanczos:

```text
sector dims: (4,4) 245025, (5,4) 392040, (3,4) 108900
U=0.0: E0 = -20.000000, gap to next state in sector = 2.0000
U=0.0: mu+ = E0(N+1)-E0(N) = -0.0000, mu- = E0(N)-E0(N-1) = -2.0000, charge gap = 2.0000
U=4.0: E0 = -16.057748, gap to next state in sector = 1.4924
U=4.0: zeroth moment 1.0000000000, first moment 1.333333, U<n_dn> = 1.333333
U=4.0: mu+ = E0(N+1)-E0(N) = 1.0496, mu- = E0(N)-E0(N-1) = -0.9131, charge gap = 1.9627
```

Three observations. (i) The Hartree estimate of the ground-state energy is $-20t + U\cdot12\cdot(1/3)^2 = -14.667t$; the exact $-16.058t$ is lower by $1.39t$, the correlation energy. (ii) The first moment of the local spectral function is $U\langle n_{\downarrow}\rangle = 4\cdot\frac13 = 1.3333$, exactly Eq. (03.14) for a local $c_i$ ($T_{ii} = 0$, $\mu = 0$). (iii) The charge gap barely changes ($2.0\to1.96t$): at this filling and cluster size the gap is a shell (finite-size) gap, not a Mott gap. What $U$ does is to shift the whole spectrum by the Hartree term, transfer weight to high energies and fragment the peaks.

![Ring and kagome cluster spectra](../figures/ch03/ring_kagome_spectral.png)

*Figure 03.3 — Left: $A(k,\omega)$ of the 6-site Hubbard ring at $U = 4t$, half filling, $\omega$ measured from $\mu = U/2$; dotted lines mark the $U = 0$ energies $\varepsilon_k$. Right: local spectral function $A_{00}(\omega)$ of the 12-site kagome cluster with $N_\uparrow = N_\downarrow = 4$ at $U = 0$ (four peaks at $-4, -2, 0, 2\,t$ with weights $1:3:3:5$ in units of $1/12$) and $U = 4t$ (spectrum shifted by $\approx U/3$, fragmented, with a weak tail extending to $\omega\approx8t$); broadening $\eta = 0.1t$.*

## 03.13 Worked examples

### Worked example 03.1 — Occupation of the Hubbard atom from a Matsubara sum

Take $U = 4$, $\mu = 1.3$, $\beta = 5$ (units of $t$ or eV, it does not matter). From Eq. (03.32), $e^{\beta\mu} = e^{6.5} = 665.14$ and $e^{-\beta(U - 2\mu)} = e^{-7} = 9.1\times10^{-4}$, so $\mathcal Z = 1331.28$ and $n = (665.14 + 0.0009)/1331.28 = 0.4996248$. The atom is almost exactly singly occupied because $\mu$ sits well inside the gap $(0, U)$. Lab 03 part B evaluates $T\sum_n[G_{\text{at}}(i\omega_n) - 1/i\omega_n] + \frac12$ with $10^5$ positive frequencies and obtains $0.4996265$; the difference $1.7\times10^{-6}$ is the truncation error of the unsubtracted $1/(i\omega_n)^2$ tail, of order $M^{(1)}/(\pi N)\sim10^{-6}$ — another instance of Eq. (03.22). The same code confirms $i\omega_nG(i\omega_n)\to1$ (deviation $5.6\times10^{-6}$ at the last frequency), the zeroth-moment sum rule.

### Worked example 03.2 — The local spectrum of the kagome cluster at $U = 0$

At $U = 0$ the local Green's function is $G_{00}(z) = \sum_n\vert\psi_n(0)\vert^2/(z - \varepsilon_n)$. All 12 sites of the periodic $2\times2$ cluster are equivalent by translations and the $C_3$ rotations of the kagome lattice, so for any degenerate level of multiplicity $d_n$, $\sum_{\text{deg}}\vert\psi(0)\vert^2 = d_n/12$. The weights are therefore $1/12$, $3/12$, $3/12$, $5/12$ at $-4t$, $-2t$, $0$, $2t$. With Lorentzian broadening $\eta = 0.1t$ the peak heights are $w/(\pi\eta) = 0.27,\ 0.80,\ 0.80,\ 1.33$ — exactly what Figure 03.3 shows, and the lab checks the Lanczos result against this formula to $7\times10^{-12}$. The large weight at $+2t$ is the flat band: five of the twelve states, a $5/12$ share instead of the $1/3$ of an infinite lattice because the cluster also places the touching dispersive band's $\Gamma$ state at $+2t$.

## Lab 03 — Matsubara sums, exact Green's functions and the limits of continuation

Run from the repository root:

```bash
OMP_NUM_THREADS=1 python3 code/labs/ch03_greens_functions.py
```

Runtime: about 50 s on one core (most of it is part E). The script prints `[PASS]` lines for every assertion and writes the three figures of this chapter to `docs/figures/ch03/`. Its six parts:

**A. Matsubara sums** (Section 03.5.4): fermionic, bosonic and pair sums against Eqs. (03.20)-(03.21) with tail subtraction (for $\epsilon = 0.4$, $\beta = 10$: raw symmetric sum $+\frac12$ gives $0.01798722$, tail-subtracted $0.01798621 = f(\epsilon)$; pair sum $-0.8656716152$ exact to $10^{-9}$). Figure 03.1, left.

**B. Hubbard atom** (Worked example 03.1).

**C. Hubbard dimer** (Section 03.9.3): poles, weights, exact $\Sigma$, $\Sigma^{(2)}$ and Hubbard-I; scslib's Lanczos continued fraction equals the exact Lehmann sum to $3.8\times10^{-14}$. Figure 03.2.

**D. 6-site ring** and **E. 12-site kagome cluster** (Section 03.12; part E uses a vectorised builder for sectors up to 392 040 states, cross-checked against `fock.hubbard_hamiltonian`). Figure 03.3.

**F. Ill-posedness** (Section 03.6). Figure 03.1, centre and right.

What to look for: in Figure 03.2 (left) the local spectral function is the average of the bonding and antibonding channels, and the large peaks at $\pm1.83t$ are the "quasiparticle" poles with weight $0.854$ in their own channel; the small peaks at $\pm3.83t$ carry the Hubbard-band weight $0.146$. In Figure 03.2 (right) note how badly Hubbard-I misses the exact dispersion of the poles at intermediate $U$. In Figure 03.3 (left) note that the strongest peak at each $k$ stays close to the dotted $U = 0$ energy (the first moment is exactly $\varepsilon_k$), while satellites appear at larger $\vert\omega\vert$ (between about $3t$ and $5t$ here).

!!! tip "Try this"
    1. **Odd orders.** In part D, replace the ring by a 3-site triangle (the kagome building block, not bipartite) with $N_\uparrow = N_\downarrow = 1$, a closed shell for $t>0$. Use the Hartree term $U\langle n_{\downarrow}\rangle = U/3$ in place of $U/2$ when you form $\tilde\Sigma = \Sigma - U/3$, and build $\Sigma^{(2)}$ from Hartree-shifted levels (equivalently, evaluate Eq. (03.41) at $z - U/3$); otherwise the uniform Hartree shift itself produces spurious $O(U^3)$ differences. Repeat the $\Sigma^{(2)}$ comparison at $U = 0.25, 0.5, 1$: does the relative error now scale as $U$ (third order present) rather than $U^2$?
    2. **Hubbard-I on the ring.** Compute the Hubbard-I spectrum $E_\pm(k)$ of Eq. (03.35) for the six ring momenta at $U = 4t$ and overlay it on Figure 03.3 (left). Which peaks does it capture, and which (the strong low-energy ones) does it miss?
    3. **Padé versus exact.** Evaluate the exact dimer $G(i\omega_n)$ at $\beta = 20$ on 32 Matsubara points, add Gaussian noise of $10^{-6}$, $10^{-4}$, $10^{-2}$, and continue with a Padé approximant (Vidberg-Serene recursion, about 30 lines of numpy). At which noise level do you lose the satellites at $\pm3.83t$?

## Quiz

**Q1 (single answer).** All poles of $G^R_{\alpha\alpha}(\omega)$ lie

- **A.** on the real axis at the single-particle energies $\varepsilon_\alpha$
- **B.** in the lower half-plane, at exact excitation energies $E_m - E_n$ between states differing by one electron
- **C.** in the upper half-plane for occupied states and in the lower half-plane for empty states
- **D.** on the imaginary axis at the Matsubara frequencies

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (03.4): every term is $\propto1/(\omega + E_n - E_m + i0^+)$, a pole at $E_m - E_n - i0^+$.
    2. $\langle m|c^\dagger_\alpha|n\rangle\ne0$ requires $N_m = N_n + 1$.
    3. A is the non-interacting special case. C describes the time-ordered function at $T = 0$, Eq. (03.3). D confuses $G(z)$ with the points where $G(i\omega_n)$ is sampled; $G(z)$ is analytic there.

**Q2 (multiple answers).** Which statements about $A(\mathbf k,\omega) = -\frac1\pi\mathrm{Im}\,G^R(\mathbf k,\omega)$ hold for any Hamiltonian?

- **A.** $A(\mathbf k,\omega)\ge0$.
- **B.** $\int A(\mathbf k,\omega)\,d\omega = 1$.
- **C.** $\int\omega A(\mathbf k,\omega)\,d\omega = \xi_{\mathbf k}$.
- **D.** $\int f(\omega)A(\mathbf k,\omega)\,d\omega = \langle n_{\mathbf k\sigma}\rangle$.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: diagonal Lehmann weights are squared moduli, Eq. (03.6).
    2. B: the anticommutator sum rule, Eq. (03.11).
    3. C is false: Eq. (03.14) gives $\xi_{\mathbf k} + Un_{\bar\sigma}$ for the Hubbard model; the Hartree shift enters.
    4. D: fluctuation-dissipation, Eq. (03.9).

**Q3 (single answer).** Why does the frequency sum $T\sum_n G(i\omega_n)$ need the factor $e^{i\omega_n0^+}$?

- **A.** to make the sum converge absolutely
- **B.** because $G\sim1/i\omega_n$, the sum is only conditionally convergent, and the factor selects $G(\tau = 0^-) = n$ rather than $G(0^+) = n - 1$
- **C.** to convert fermionic into bosonic frequencies
- **D.** it is only needed at $T = 0$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $G(i\omega_n)\to1/i\omega_n$, so $\sum_n$ converges only if positive and negative $n$ are paired.
    2. $G(\tau)$ jumps by $-1$ at $\tau = 0$; the Fourier series at the jump gives the average $n - \frac12$.
    3. $e^{i\omega_n0^+}$ corresponds to $\tau = 0^-$: the sum becomes $n$ (Eq. 03.18). A is wrong (it is still not absolutely convergent), C and D are unrelated.

**Q4 (multiple answers).** Analytic continuation of numerical $G(i\omega_n)$ is hard because:

- **A.** the kernel $1/(i\omega_n - \omega)$ has exponentially decaying singular values
- **B.** the continuation is not unique even for exact data on all $\omega_n$
- **C.** features of $A(\omega)$ much narrower than $T$ barely change $G(i\omega_n)$
- **D.** noise is amplified by the inverse singular values

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A and D: Lab F finds $s_{20}/s_0\approx10^{-5}$ at $\beta = 20$; an inverse multiplies noise by $1/s_\ell$.
    2. C: Lab F's $A_1$ and $A_2$ differ by 86 % yet give $G$ equal to $1.3\times10^{-3}$.
    3. B is false: with exact data on all $\omega_n$ the continuation is unique; the problem is ill-conditioning, not non-uniqueness.

**Q5 (single answer).** For the Hubbard model the large-frequency expansion of the self-energy is $\Sigma(i\omega_n) = Un_{\bar\sigma} + C/i\omega_n + \dots$ with

- **A.** $C = U^2n_{\bar\sigma}$
- **B.** $C = U^2n_{\bar\sigma}(1 - n_{\bar\sigma})$
- **C.** $C = U^2/4$ always
- **D.** $C = 0$ because $\Sigma$ is static at high frequency

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (03.27): $C = M^{(2)} - (M^{(1)})^2$ from Eq. (03.14).
    2. $M^{(2)} - (M^{(1)})^2 = \xi^2 + 2Un\xi + U^2n - (\xi + Un)^2 = U^2n(1-n)$.
    3. C holds only at half filling.

**Q6 (multiple answers).** In a Fermi liquid with $\Sigma^R(\mathbf k,\omega)$ independent of $\mathbf k$:

- **A.** $Z = (1 - \partial_\omega\mathrm{Re}\,\Sigma^R)^{-1}_{\omega = 0}$ lies between 0 and 1.
- **B.** $m^*/m = 1/Z$.
- **C.** The quasiparticle width is $\Gamma = -\mathrm{Im}\,\Sigma^R(E_{\mathbf k})$ without a factor $Z$.
- **D.** The incoherent part of $A(\mathbf k,\omega)$ carries weight $1 - Z$.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: $\partial_\omega\mathrm{Re}\Sigma^R(0)\le0$ from the spectral representation (Section 03.8).
    2. B: Eq. (03.30) with $\nabla_{\mathbf k}\Sigma = 0$.
    3. C is false: $\Gamma = -Z\,\mathrm{Im}\Sigma^R$, Eq. (03.29).
    4. D: the sum rule fixes the total weight to 1.

**Q7 (single answer).** The exact self-energy of the half-filled Hubbard dimer is $\Sigma(k,z) = U/2 + (U^2/4)/(z + 3\varepsilon_k)$. Hubbard-I replaces it by $U/2 + U^2/(4z)$. The main physics Hubbard-I misses is

- **A.** the Hartree shift
- **B.** the non-locality ($k$-dependence) of $\Sigma$ produced by the intersite singlet correlation
- **C.** the sum rule
- **D.** the $1/z$ tail

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Both expressions have the same Hartree term and the same $U^2/(4z)$ tail at large $z$, and both conserve the sum rule.
    2. They differ in the pole position, $-3\varepsilon_k$ versus 0, i.e. in the $k$-dependence.
    3. That dependence comes from the singlet ground state $u\vert bb\rangle - v\vert aa\rangle$, i.e. from intersite correlations the atomic self-energy cannot know.

**Q8 (multiple answers).** Which statements about the second-order diagram, Eq. (03.40), are correct?

- **A.** It contains one closed fermion loop of the opposite spin, hence a factor $-1$.
- **B.** For the on-site Hubbard model it is the only second-order skeleton diagram once Hartree tadpoles are absorbed.
- **C.** It is exact for the half-filled Hubbard atom and the half-filled dimer.
- **D.** Its imaginary part on the real axis can be positive.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: the $\bar\sigma$ bubble gives $-G^0_{lm}G^0_{ml}$.
    2. B: there is no exchange term for an interaction between opposite spins only.
    3. C: checked analytically (Section 03.10.4) and in Lab C ($4.5\times10^{-15}$).
    4. D is false: $-\mathrm{Im}\Sigma^{(2)R}$ is a sum of non-negative occupation factors times delta functions.

**Q9 (single answer).** In a particle-hole symmetric Mott insulator, the Luttinger count Eq. (03.43) is satisfied because

- **A.** there is a Fermi surface hidden inside the gap
- **B.** $G(\mathbf k, 0)$ changes sign through zeros (divergences of $\Sigma$) on a "Luttinger surface"
- **C.** the Luttinger theorem does not apply to insulators at all
- **D.** $\mathrm{Im}\,\Sigma(\mathbf k,0)\ne0$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. In the atomic limit $\Sigma = U/2 + U^2/4\omega$ diverges at $\omega = 0$, so $G(0) = 0$ (Eq. 03.34).
    2. Eq. (03.43) counts sign changes of $\mathrm{Re}\,G(\mathbf k,0)$, which occur through poles *or* zeros.
    3. A is false (no poles at $\omega = 0$ in an insulator); C is too strong; D would invalidate the derivation rather than rescue it.

**Q10 (single answer).** For the 12-site kagome cluster at $N_\uparrow = N_\downarrow = 4$, the first moment of $A_{00}(\omega)$ at $U = 4t$ equals $1.3333t$. This number is

- **A.** the quasiparticle energy at $\varepsilon_F$
- **B.** $U\langle n_{0\downarrow}\rangle = 4t\times\frac13$, the Hartree shift (with $T_{00} = 0$, $\mu = 0$)
- **C.** the charge gap
- **D.** a finite-size artefact that vanishes in the thermodynamic limit

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (03.14) for a local operator: $M^{(1)} = T_{ii} - \mu + U\langle n_{i\bar\sigma}\rangle$.
    2. Four down electrons on twelve sites: $\langle n_{0\downarrow}\rangle = 1/3$.
    3. The identity is exact for any size, so D is false; A and C are different quantities (the charge gap printed by the lab is $1.96t$).

## Practice problems

### Problem 03.1 — Time-ordered versus retarded at $T = 0$  (difficulty: ★☆☆)

Show that at $T = 0$, with $\omega$ measured from $\mu$, $G^T(\omega) = \mathrm{Re}\,G^R(\omega) + i\,\mathrm{sgn}(\omega)\,\mathrm{Im}\,G^R(\omega)$.

??? success "Solution (line by line)"
    **Step 1.** Insert eigenstates into Eq. (03.1) at $T = 0$ exactly as in Section 03.3.1. The $\theta(t)$ term contains particle poles $\omega_p = E^{N+1}_m - E_0 - \mu$ and, after Fourier transformation with $e^{-0^+t}$, gives $w_p/(\omega - \omega_p + i0^+)$. The $\theta(-t)$ term needs $e^{+0^+t}$ and gives hole poles $w_h/(\omega - \omega_h - i0^+)$, $\omega_h = E_0 - E^{N-1}_m - \mu$.

    **Step 2.** For $\mu_-<\mu<\mu_+$ all $\omega_p>0$ and all $\omega_h<0$.

    **Step 3.** $G^R$ has $+i0^+$ on every pole, Eq. (03.4). Real parts: both are $\mathcal P\sum w/(\omega - \omega_j)$, equal.

    **Step 4.** Imaginary parts: $\mathrm{Im}\,G^R = -\pi\sum_j w_j\delta(\omega - \omega_j) = -\pi A(\omega)$; $\mathrm{Im}\,G^T = -\pi\sum_p w_p\delta(\omega - \omega_p) + \pi\sum_hw_h\delta(\omega - \omega_h)$. The first sum is non-zero only for $\omega>0$, the second only for $\omega<0$. Hence

    $$
    \boxed{\mathrm{Im}\,G^T(\omega) = \mathrm{sgn}(\omega)\,\mathrm{Im}\,G^R(\omega),\qquad \mathrm{Re}\,G^T = \mathrm{Re}\,G^R .}
    $$

    **Sanity check.** For one level, Eq. (03.3) at $T = 0$ reproduces this: the pole sits below the axis if empty ($\xi>0$) and above it if filled ($\xi<0$).

### Problem 03.2 — A bosonic frequency sum  (difficulty: ★☆☆)

Show that $T\sum_{m\in\mathbb Z}\frac{2\Omega}{\nu_m^2 + \Omega^2} = \coth\frac{\beta\Omega}{2}$, the sum that gives the equal-time phonon (or any harmonic-mode) fluctuation $\langle x^2\rangle\propto2n_B(\Omega) + 1$.

??? success "Solution (line by line)"
    **Step 1.** Partial fractions: $\frac{1}{i\nu_m - \Omega} - \frac{1}{i\nu_m + \Omega} = \frac{2\Omega}{(i\nu_m)^2 - \Omega^2} = -\frac{2\Omega}{\nu_m^2 + \Omega^2}$.

    **Step 2.** The summand $\sim\nu_m^{-2}$ is absolutely summable, so we may sum the two pieces with the same (symmetric) prescription. From Section 03.5.4, $T\sum_m^{\rm sym}\frac{1}{i\nu_m - \epsilon} = -\left(n_B(\epsilon) + \tfrac12\right)$.

    **Step 3.** Therefore $T\sum_m\frac{2\Omega}{\nu_m^2 + \Omega^2} = \left(n_B(\Omega) + \tfrac12\right) - \left(n_B(-\Omega) + \tfrac12\right) = n_B(\Omega) - n_B(-\Omega)$.

    **Step 4.** $n_B(-\Omega) = 1/(e^{-\beta\Omega} - 1) = -1 - n_B(\Omega)$, so

    $$
    \boxed{T\sum_m\frac{2\Omega}{\nu_m^2 + \Omega^2} = 2n_B(\Omega) + 1 = \coth\frac{\beta\Omega}{2}.}
    $$

    **Sanity check.** $T\to0$: the sum becomes $\int\frac{d\nu}{2\pi}\frac{2\Omega}{\nu^2 + \Omega^2} = 1 = \coth\infty$. High $T$: the $m = 0$ term $2T/\Omega$ dominates, and $\coth(\beta\Omega/2)\approx2T/\Omega$. ✓

### Problem 03.3 — Hubbard-I weights and moments  (difficulty: ★★☆)

At half filling the Hubbard-I Green's function is $G(\mathbf k,z) = z/(z^2 - \varepsilon_{\mathbf k}z - U^2/4)$. Find the weights of the two poles and show that Hubbard-I reproduces the exact moments $M^{(0)}, M^{(1)}, M^{(2)}$ of Eq. (03.14).

??? success "Solution (line by line)"
    **Step 1.** Poles $E_\pm = (\varepsilon\pm R)/2$ with $R = \sqrt{\varepsilon^2 + U^2}$; $E_+ - E_- = R$.

    **Step 2.** Residues: $w_\pm = E_\pm/(E_\pm - E_\mp) = \pm E_\pm/R$, i.e.

    $$
    \boxed{w_\pm = \frac12\left(1\pm\frac{\varepsilon_{\mathbf k}}{\sqrt{\varepsilon_{\mathbf k}^2 + U^2}}\right).}
    $$

    **Step 3.** $M^{(0)} = w_+ + w_- = 1$.

    **Step 4.** $M^{(1)} = w_+E_+ + w_-E_- = \frac{(\varepsilon + R)^2 - (\varepsilon - R)^2}{4R} = \varepsilon$. Exact at half filling: $\xi + Un = \varepsilon - U/2 + U/2 = \varepsilon$. ✓

    **Step 5.** $M^{(2)} = \frac{(R + \varepsilon)^3 + (R - \varepsilon)^3}{8R} = \frac{2R^3 + 6R\varepsilon^2}{8R} = \frac{R^2 + 3\varepsilon^2}{4} = \varepsilon^2 + \frac{U^2}{4}$. Exact: $\varepsilon^2 + U^2/4$ (Lab D). ✓

    **Sanity check.** $U\to0$: $w_+\to1$ for $\varepsilon>0$, the free pole. Hubbard-I is a "two-pole approximation" that by construction respects the first three moments; its failure is in the poles' positions (no quasiparticle), not in the moments.

### Problem 03.4 — Odd orders vanish on a half-filled bipartite lattice  (difficulty: ★★★)

Let the hopping connect only sublattice A to sublattice B, and take $\mu = U/2$ at half filling. Show that $\tilde\Sigma_\uparrow = \Sigma_\uparrow - U/2$ is an even function of $U$, so all odd orders of perturbation theory for $\tilde\Sigma$ vanish. Explain the $U^2$ scaling of the error of $\Sigma^{(2)}$ in Lab 03 part D.

??? success "Solution (line by line)"
    **Step 1.** Rewrite the interaction: $Un_{i\uparrow}n_{i\downarrow} - \frac U2(n_{i\uparrow} + n_{i\downarrow}) = U(n_{i\uparrow} - \tfrac12)(n_{i\downarrow} - \tfrac12) - \frac U4$.

    **Step 2.** Define the unitary (Shiba) transformation $P$: $c_{i\uparrow}\to c_{i\uparrow}$, $c_{i\downarrow}\to\eta_ic^\dagger_{i\downarrow}$ with $\eta_i = +1$ on A, $-1$ on B.

    **Step 3.** Down hopping: $c^\dagger_{i\downarrow}c_{j\downarrow}\to\eta_i\eta_jc_{i\downarrow}c^\dagger_{j\downarrow} = -\eta_i\eta_jc^\dagger_{j\downarrow}c_{i\downarrow}$ ($i\ne j$). For neighbours $\eta_i\eta_j = -1$, so the term becomes $c^\dagger_{j\downarrow}c_{i\downarrow}$ and the Hermitian hopping operator is invariant.

    **Step 4.** $n_{i\downarrow}\to1 - n_{i\downarrow}$, so $(n_{i\downarrow} - \frac12)\to-(n_{i\downarrow} - \frac12)$ and $PH(U)P^\dagger = H(-U)$ up to a constant.

    **Step 5.** $G_\uparrow$ involves only up-spin operators, which $P$ leaves unchanged. At any $T$, $\mathrm{Tr}[e^{-\beta H(U)}\cdots] = \mathrm{Tr}[e^{-\beta H(-U)}\cdots]$ by inserting $P^\dagger P$, so $G_\uparrow(z;U) = G_\uparrow(z;-U)$. (At $T = 0$ with a unique ground state the same holds; $P$ maps the sector $N_\downarrow = N_{\rm sites}/2$ onto itself.)

    **Step 6.** $\tilde\Sigma_\uparrow = (z - T) - G_\uparrow^{-1}$, because $G_0^{-1} = z + U/2 - T$ and we subtract $U/2$. The right-hand side is even in $U$:

    $$
    \boxed{\tilde\Sigma_\uparrow(z;U) = \tilde\Sigma_\uparrow(z;-U)\ \Rightarrow\ \tilde\Sigma = U^2\Sigma_2 + U^4\Sigma_4 + \dots}
    $$

    **Step 7.** Hence $\tilde\Sigma - \Sigma^{(2)} = O(U^4)$ and the relative error is $O(U^2)$: it should grow by 4 per doubling of $U$. Lab D: $0.0038\to0.0151\to0.0607$, ratios $3.97$ and $4.02$. ✓

    **Sanity check.** The 6-site ring and the dimer are bipartite; the kagome lattice is not (its triangles frustrate the A/B sign), so on kagome clusters odd orders survive and particle-hole symmetry is absent — one reason the kagome spectrum in Figure 03.3 is asymmetric about any $\mu$.

### Problem 03.5 — The quasiparticle residue of the dimer  (difficulty: ★★☆)

For the bonding channel of the half-filled dimer, compute $Z = (1 - \partial_\omega\tilde\Sigma)^{-1}$ at the removal pole $\omega = t - c$ and show that it equals the exact weight $u^2 = \frac12(1 + 2t/c)$. Evaluate at $U = 4t$.

??? success "Solution (line by line)"
    **Step 1.** $\tilde\Sigma(\omega) = \frac{U^2/4}{\omega - 3t}$, so $\partial_\omega\tilde\Sigma = -\frac{U^2/4}{(\omega - 3t)^2}$.

    **Step 2.** At $\omega = t - c$: $\omega - 3t = -(c + 2t)$, so $(\omega - 3t)^2 = (c + 2t)^2$.

    **Step 3.** With $U^2/4 = c^2 - 4t^2 = (c - 2t)(c + 2t)$:

    $$
    Z^{-1} = 1 + \frac{(c - 2t)(c + 2t)}{(c + 2t)^2} = \frac{(c + 2t) + (c - 2t)}{c + 2t} = \frac{2c}{c + 2t}.
    $$

    **Step 4.** $\boxed{Z = \frac{c + 2t}{2c} = \frac12\left(1 + \frac{2t}{c}\right) = u^2.}$ At $U = 4t$, $c = 2\sqrt2\,t$ and $Z = \frac12(1 + 1/\sqrt2) = 0.8536$, the lab's hole weight $0.853553$. ✓

    **Sanity check.** For a *pole* of $G$ (not just a Lorentzian approximation) the expansion in Eq. (03.29) is exact: the residue is $1/\partial_\omega G^{-1} = 1/(1 - \partial_\omega\tilde\Sigma)$. $U\to0$: $Z\to1$; $U\to\infty$: $Z\to\frac12$.

### Problem 03.6 — Fermi-liquid lifetime and the Matsubara estimator  (difficulty: ★★☆)

Take $\Sigma^R(\omega) = -\lambda\omega - i\gamma(\omega^2 + \pi^2T^2)$ with $\lambda = 1$, $\gamma = 0.5\ \mathrm{eV}^{-1}$, $\mathbf k$-independent. (a) Find $Z$ and the scattering rate $\Gamma$ of a quasiparticle at $\varepsilon_F$ at $T = 100$ K, and the lifetime $\tau = \hbar/2\Gamma$. (b) Continue $\Sigma$ to $i\omega_n$ at $T\to0$ and evaluate the estimator Eq. (03.31) at the lowest frequency $\omega_0 = \pi T$. What is its systematic error?

??? success "Solution (line by line)"
    **Step 1.** $Z = (1 - \partial_\omega\mathrm{Re}\Sigma)^{-1} = 1/(1 + \lambda) = 0.5$.

    **Step 2.** $k_BT = 8.62$ meV at 100 K, so $-\mathrm{Im}\,\Sigma(0) = \gamma\pi^2(k_BT)^2 = 0.5\times9.87\times7.43\times10^{-5} = 3.67\times10^{-4}$ eV.

    **Step 3.** $\Gamma = Z\times3.67\times10^{-4} = 1.83\times10^{-4}$ eV $= 0.18$ meV, and $\tau = \hbar/2\Gamma = 6.58\times10^{-16}\ \mathrm{eV\,s}/(3.67\times10^{-4}\ \mathrm{eV}) = 1.8\times10^{-12}$ s.

    **Step 4.** Continuation (at $T\to0$, $\omega_n>0$): the function $\Sigma(z) = -\lambda z - i\gamma z^2$ is analytic in the upper half-plane and equals $-\lambda\omega - i\gamma\omega^2$ on the real axis. At $z = i\omega_n$ it gives $-i\lambda\omega_n + i\gamma\omega_n^2$, so $\mathrm{Im}\,\Sigma(i\omega_n) = -\lambda\omega_n + \gamma\omega_n^2$.

    **Step 5.** $1 - \mathrm{Im}\Sigma(i\omega_0)/\omega_0 = 1 + \lambda - \gamma\omega_0$, so

    $$
    \boxed{Z_{\rm est} = \frac{1}{1 + \lambda - \gamma\pi k_BT}\approx Z\left(1 + Z\gamma\pi k_BT\right).}
    $$

    At 100 K, $\gamma\pi k_BT = 0.0135$ and $Z_{\rm est} = 0.5034$ versus $Z = 0.5$: a 0.7 % overestimate that vanishes linearly as $T\to0$.

    **Sanity check.** $\Gamma\ll k_BT$ here ($0.18$ vs $8.6$ meV): coherent quasiparticles. $\mathrm{Im}\,\Sigma(i\omega_n)<0$ for small $\omega_n>0$, as required by Eq. (03.28) continued to the imaginary axis.

### Problem 03.7 — Second order versus exact for the atom away from half filling  (difficulty: ★★☆)

For the Hubbard atom at temperature $T$ with density per spin $n$, use a Hartree-shifted reference level $\xi_0 = -\mu + Un$ whose Fermi factor is $f(\xi_0) = n$. Compute $\Sigma^{(2)}$ from Eq. (03.41) and compare with the exact $\Sigma_{\text{at}} - Un$ of Eq. (03.33).

??? success "Solution (line by line)"
    **Step 1.** One orbital, so $a = b = c$ and the wave-function factors are 1. Denominator: $z - \xi_0 - \xi_0 + \xi_0 = z - \xi_0$.

    **Step 2.** Numerator: $(1 - n)^2n + n^2(1 - n) = n(1 - n)$.

    **Step 3.** $\Sigma^{(2)}(z) = \dfrac{U^2n(1 - n)}{z + \mu - Un}$.

    **Step 4.** Exact: $\Sigma_{\text{at}} - Un = \dfrac{U^2n(1-n)}{z + \mu - U(1 - n)}$.

    **Step 5.** Same weight $U^2n(1-n)$ (fixed by the moments, Eq. 03.27), poles differing by $U(1 - 2n)$:

    $$
    \boxed{\Sigma^{(2)} = \Sigma_{\text{at}} - Un\quad\Longleftrightarrow\quad n = \tfrac12 .}
    $$

    **Sanity check.** $n\to0$ or $1$: both vanish (no charge fluctuations). The discrepancy away from half filling is why "IPT" for DMFT needs the ad-hoc interpolation of Kajueter and Kotliar away from half filling ([Chapter 14](ch14-dmft.md)).

### Problem 03.8 — The semicircular density of states  (difficulty: ★★☆)

For $A(\omega) = \frac{2}{\pi D^2}\sqrt{D^2 - \omega^2}$ ($\vert\omega\vert<D$), show that $G(z) = \frac{2}{D^2}\left(z - \sqrt{z^2 - D^2}\right)$, that it satisfies $\frac{D^2}{4}G^2 - zG + 1 = 0$, and find $M^{(0)}, M^{(1)}, M^{(2)}$.

??? success "Solution (line by line)"
    **Step 1.** Choose the branch of $\sqrt{z^2 - D^2}$ that behaves as $+z$ at large $\vert z\vert$, with its cut on $[-D, D]$. Then $G(z)$ is analytic off the cut and $\sim1/z$: it is of the form Eq. (03.7).

    **Step 2.** Boundary value: for $z = \omega + i0^+$, $\vert\omega\vert<D$, $\sqrt{z^2 - D^2} = +i\sqrt{D^2 - \omega^2}$ (continuity from large positive imaginary $z$). So $G^R = \frac{2}{D^2}(\omega - i\sqrt{D^2-\omega^2})$ and $-\frac1\pi\mathrm{Im}\,G^R = A(\omega)$. ✓

    **Step 3.** Quadratic: $\left(\frac{D^2}{2}G - z\right)^2 = z^2 - D^2\Rightarrow\frac{D^4}{4}G^2 - D^2zG + D^2 = 0$, i.e. $\frac{D^2}{4}G^2 - zG + 1 = 0$, or $G = 1/(z - \frac{D^2}{4}G)$ — the Bethe-lattice self-consistency of [Chapter 14](ch14-dmft.md).

    **Step 4.** Expand: $\sqrt{z^2 - D^2} = z - \frac{D^2}{2z} - \frac{D^4}{8z^3} - \dots$, so $G = \frac1z + \frac{D^2}{4z^3} + \dots$

    $$
    \boxed{M^{(0)} = 1,\quad M^{(1)} = 0,\quad M^{(2)} = D^2/4.}
    $$

    **Sanity check.** Direct integration: $\int\omega^2A\,d\omega = \frac{2}{\pi D^2}\cdot\frac{\pi D^4}{8} = D^2/4$. ✓ For a lattice, $M^{(2)} = \sum_jt_{0j}^2$, the sum of squared hoppings out of a site.

### Problem 03.9 — Lanczos coefficients are moments  (difficulty: ★★☆)

Let $\vert\phi\rangle = c^\dagger_\alpha\vert0\rangle$ (unnormalised) with $\vert0\rangle$ the ground state. The Lanczos recursion started from $\vert\phi\rangle$ produces $\Vert\phi\Vert^2$, $a_0$ and $b_0$ (scslib `lanczos_coefficients`). Express them through the particle-branch moments $M^{(p)}_+ = \sum_mw_m\omega_m^p$ ($\omega_m = E^{N+1}_m - E_0$), and show how the lab's checks of the total zeroth and first moments in part E follow.

??? success "Solution (line by line)"
    **Step 1.** $\Vert\phi\Vert^2 = \langle0\vert c_\alpha c^\dagger_\alpha\vert0\rangle = \sum_m\vert\langle m\vert c^\dagger_\alpha\vert0\rangle\vert^2 = M^{(0)}_+$.

    **Step 2.** $a_0 = \langle\phi\vert H\vert\phi\rangle/\Vert\phi\Vert^2 = \sum_mw_mE^{N+1}_m/M^{(0)}_+$, so $a_0 - E_0 = M^{(1)}_+/M^{(0)}_+$.

    **Step 3.** $b_0^2 = \Vert(H - a_0)\phi\Vert^2/\Vert\phi\Vert^2 = M^{(2)}_+/M^{(0)}_+ - (M^{(1)}_+/M^{(0)}_+)^2$, the variance of the particle branch:

    $$
    \boxed{\Vert\phi\Vert^2 = M^{(0)}_+,\quad a_0 - E_0 = \frac{M^{(1)}_+}{M^{(0)}_+},\quad b_0^2 = \frac{M^{(2)}_+}{M^{(0)}_+} - \left(\frac{M^{(1)}_+}{M^{(0)}_+}\right)^2.}
    $$

    **Step 4.** For the hole branch $\vert\chi\rangle = c_\alpha\vert0\rangle$ the poles are at $E_0 - E^{N-1}_m$, so its first moment is $E_0\Vert\chi\Vert^2 - \langle\chi\vert H\vert\chi\rangle$. The total moments are $M^{(0)} = \Vert\phi\Vert^2 + \Vert\chi\Vert^2$ and $M^{(1)} = \langle\phi\vert H - E_0\vert\phi\rangle - \langle\chi\vert H - E_0\vert\chi\rangle$ — exactly the expressions in Lab E, which give $1.0000000000$ and $1.333333$ at $U = 4t$.

    **Sanity check.** A continued fraction truncated after $n$ levels reproduces the first $2n$ moments exactly, which is why Lanczos spectra converge fastest in their integrated properties and slowest in fine structure.

### Problem 03.10 — Levels of the $2\times2$ kagome cluster  (difficulty: ★★☆)

Using $H_{ab}(\mathbf k) = -2t\cos(\mathbf k\cdot\boldsymbol\delta_{ab})$ for the kagome lattice (sublattice offsets $\boldsymbol\delta_{12} = \mathbf a_1/2$, $\boldsymbol\delta_{13} = \mathbf a_2/2$, $\boldsymbol\delta_{23} = (\mathbf a_2 - \mathbf a_1)/2$), find all 12 single-particle levels of the periodic $2\times2$ cluster. Verify $E_0 = -20t$, $\mu_+ = 0$, $\mu_- = -2t$ at $U = 0$ for $N_\uparrow = N_\downarrow = 4$, and the Hartree estimate at $U = 4t$.

??? success "Solution (line by line)"
    **Step 1.** A $2\times2$ periodic cluster allows $\mathbf k$ with $\mathbf k\cdot2\mathbf a_i\in2\pi\mathbb Z$: $\Gamma$ and the three M points $\mathbf b_1/2$, $\mathbf b_2/2$, $(\mathbf b_1 + \mathbf b_2)/2$.

    **Step 2.** At $\Gamma$ every off-diagonal element is $-2t$: $H = -2t(J - \mathbb 1)$ with $J$ the all-ones matrix (eigenvalues $3, 0, 0$). Levels: $-4t$, $+2t$, $+2t$.

    **Step 3.** At $M = \mathbf b_1/2$ ($\mathbf b_1\cdot\mathbf a_1 = 2\pi$, $\mathbf b_1\cdot\mathbf a_2 = 0$): $\mathbf k\cdot\boldsymbol\delta_{12} = \pi/2$, $\mathbf k\cdot\boldsymbol\delta_{13} = 0$, $\mathbf k\cdot\boldsymbol\delta_{23} = -\pi/2$. Only $H_{13} = -2t$ survives: levels $-2t, 0, +2t$. The other two M points are related by $C_3$.

    **Step 4.** All levels: $-4t\,(\times1)$, $-2t\,(\times3)$, $0\,(\times3)$, $+2t\,(\times5)$.

    **Step 5.** Four electrons per spin fill $-4t$ and the three $-2t$ states: $E_0 = 2(-4 - 6)t = -20t$. Adding one electron costs the next level, $\mu_+ = 0$; removing one returns $\mu_- = -2t$. ✓ (Lab: $-20.000000$, $-0.0000$, $-2.0000$.)

    **Step 6.** Hartree at $U = 4t$: $\langle n_{i\uparrow}\rangle = \langle n_{i\downarrow}\rangle = \frac13$ on every site, so

    $$
    \boxed{E_0^{\rm H} = -20t + U\cdot12\cdot\tfrac19 = -14.667t,}
    $$

    above the exact $-16.058t$ by $1.39t$ — the correlation energy, as the variational principle requires (Hartree-Fock is a variational upper bound).

    **Sanity check.** The trace of the hopping matrix is zero: $-4 - 6 + 0 + 10 = 0$. ✓

## Research project — Momentum and sublattice structure of the self-energy at kagome van Hove fillings

!!! info "At a glance"
    **Question:** How anisotropic are the quasiparticle weight $Z_{\mathbf k}$ and the scattering rate $\Gamma_{\mathbf k}$ around the Fermi surface of the kagome Hubbard model at the two van Hove fillings, and how much of that anisotropy is controlled by the sublattice character of the van Hove states?
    **Test beds:** single-orbital kagome Hubbard model (both van Hove fillings, with and without next-nearest-neighbour hopping $t'$); square lattice as a control (one van Hove point, no sublattice structure); a Wannier model of the V-$d$ states of CsV$_3$Sb$_5$ (or CsTi$_3$Bi$_5$) built from your own DFT/Wannier90 calculation.
    **Methods:** second-order perturbation theory in the sublattice (or orbital) basis, Eq. (03.40), evaluated in real space and imaginary time with FFTs and directly on the real axis; exact diagonalisation of the 12-site cluster as a benchmark (this chapter's lab); optionally self-consistent second order (GF2) or FLEX ([Chapter 15](ch15-beyond-dmft.md)) as a check on self-consistency effects.
    **Compute:** laptop for the single-orbital model on $48\times48$ to $96\times96$ grids; workstation (tens to a few hundred core-hours) for the multi-orbital Wannier model and temperature scans.
    **Target journals:** Phys. Rev. B for a careful model study with benchmarks; Phys. Rev. Research or npj Quantum Materials only if the material calculation yields a clear, testable ARPES prediction (e.g. a linewidth anisotropy pattern) that differs from what a local (DMFT) self-energy gives.

### Why it matters

ARPES on AV$_3$Sb$_5$ resolves van Hove singularities at the M points close to $\varepsilon_F$, with quasiparticle linewidths and renormalisations that vary around the Fermi surface. Single-site DMFT ([Chapter 14](ch14-dmft.md)) gives a $\mathbf k$-independent $\Sigma(\omega)$ and therefore cannot describe such anisotropy by construction. The kagome lattice adds a twist absent in cuprate-like square lattices: the van Hove states have a definite sublattice character — at one van Hove filling each M-point state lives on a single sublattice ("pure" type), at the other the states mix sublattices ("mixed" type). With the scslib sign you can see this in Problem 03.10, Step 3: at $\mathbf b_1/2$ only sublattices 1 and 3 are coupled, so the $E = 0$ state (upper van Hove energy) sits purely on sublattice 2, while the $E = -2t$ state (lower van Hove energy) is a bonding mixture of sublattices 1 and 3. For an on-site $U$, scattering between van Hove points requires the two electrons to meet on the same site, so the sublattice character of the states suppresses or allows specific scattering channels (the sublattice-interference mechanism of Kiesel and Thomale, studied there for instabilities). The lowest-order consequence for the *single-particle* self-energy is exactly the second-order diagram derived in this chapter, which makes this a clean, checkable calculation.

### The open question

Stated precisely: for the kagome Hubbard model at $U\lesssim W/2$, (i) what are $Z_{\mathbf k_F}$ and $\Gamma_{\mathbf k_F}(T)$ as functions of the Fermi-surface angle at the pure and mixed van Hove fillings; (ii) how does the frequency dependence of $-\mathrm{Im}\,\Sigma(\mathbf k_F,\omega)$ deviate from $\omega^2$ near M, and is the deviation weaker at the pure van Hove filling as sublattice interference suggests; (iii) for a realistic multi-orbital model of CsV$_3$Sb$_5$ with cRPA interaction parameters, what anisotropy pattern of linewidths results? Second-order and FLEX-type calculations on kagome models, and ARPES linewidth analyses of AV$_3$Sb$_5$, exist in the literature. **Search arXiv thoroughly (kagome self-energy, kagome second-order perturbation theory, AV3Sb5 ARPES linewidth, sublattice interference) before you start**, and define your contribution relative to what you find — for example the systematic sublattice-resolved $Z_{\mathbf k}$ map with ED benchmarks, or the materials prediction.

### Plan, step by step

1. **Real-space, imaginary-time engine.** Compute $G^0_{ab}(\mathbf R,\tau)$ on an $L\times L$ grid from the Bloch eigenvectors (subtract the $1/i\omega_n$ tail, Section 03.5.4), form $\Sigma^{(2)}_{ab}(\mathbf R,\tau) = -U^2G^0_{ab}(\mathbf R,\tau)^2G^0_{ba}(-\mathbf R,-\tau)$ for opposite spins, and Fourier transform back. *Checkpoint:* for the dimer and the 6-site ring, agreement with `sigma2` of the lab (Eq. 03.41) to $10^{-8}$; the tail $\Sigma^{(2)}(i\omega_n)\to U^2n(1-n)/i\omega_n$ (Eq. 03.27) to $10^{-4}$ at the largest $\omega_n$.
2. **Benchmark against ED.** On the 12-site kagome cluster of Lab 03 part E, compute the exact $\tilde\Sigma(\mathbf k, z)$ at $\Gamma$ and M (use $c^\dagger_{\mathbf k a}$ built from the cluster's Bloch functions, a $3\times3$ sublattice matrix) for $U = 0.25$-$1\,t$ and compare with your $\Sigma^{(2)}$. *Expected:* relative errors growing roughly as $U$ (non-bipartite lattice; Problem 03.4), of a few per cent at $U = t$. This fixes where second order is trustworthy.
3. **Real-axis $\mathrm{Im}\,\Sigma$.** Evaluate $-\mathrm{Im}\,\Sigma^{(2)R}_{ab}(\mathbf k,\omega)$ directly as a sum over two-particle-one-hole states with Lorentzian or tetrahedron broadening; obtain $\mathrm{Re}\,\Sigma$ by Kramers-Kronig. No analytic continuation is needed. *Checkpoint:* $-\mathrm{Im}\,\Sigma\ge0$ everywhere, and $\mathrm{Re}\,\Sigma$ from Kramers-Kronig agrees with the Matsubara result continued by Padé (Section 03.6) to within the Padé error.
4. **Square-lattice control.** At and away from the van Hove filling, reproduce the known qualitative behaviour (enhanced, non-$\omega^2$ scattering near the van Hove points; ordinary $\omega^2$ far from them). This validates the code and calibrates the effect size.
5. **Kagome maps.** For both van Hove fillings, plot $Z_{\mathbf k_F}$ and $\Gamma_{\mathbf k_F}(T)$ versus Fermi-surface angle, resolve them by sublattice weight of the Fermi-surface state, and repeat with $t' = \pm0.1t$ to move the van Hove point off $\varepsilon_F$. *Expected outcome to test:* stronger anisotropy at the mixed than at the pure van Hove filling if sublattice interference dominates.
6. **Material model.** Generalise Eq. (03.40) to multi-orbital Kanamori interactions ($U$, $U'$, $J$; the diagram set grows to include same-spin bubbles with $U' - J$). Use a Wannier model of CsV$_3$Sb$_5$ near $\varepsilon_F$ and interaction values from cRPA (your own or published, with ranges). Predict the linewidth anisotropy around the Fermi surface at temperatures above the CDW transition and compare with published ARPES linewidths where available.

### What makes it publishable

A controlled, benchmarked map of $Z_{\mathbf k}$ and $\Gamma_{\mathbf k}$ for the kagome lattice that shows quantitatively how sublattice character shapes single-particle lifetimes, contrasted with the square lattice and with a local self-energy; plus a materials prediction. Figures: (a) ED versus $\Sigma^{(2)}$ benchmark versus $U$; (b) $-\mathrm{Im}\,\Sigma(\mathbf k_F,\omega)$ at several Fermi-surface points, log-log; (c) polar plots of $Z_{\mathbf k_F}$ and $\Gamma_{\mathbf k_F}$ for the two van Hove fillings; (d) the same for CsV$_3$Sb$_5$ with an ARPES comparison if data exist.

### Risks, controls and how to know you are wrong

* *Perturbation theory near a van Hove singularity is not controlled*: logarithms grow as $T\to0$ and the system tends towards CDW or other instabilities. Control: work at $T$ above the instability of the corresponding RPA/FRG analysis ([Chapters 17](ch17-rpa-instabilities.md), [18](ch18-functional-rg.md)), report the $T$ dependence, and compare with self-consistent GF2 or FLEX. If results change qualitatively under self-consistency, say so.
* *Finite-size and broadening artefacts* on the real axis. Control: converge in $L$ and $\eta$ together ($\eta\gtrsim$ level spacing near $\varepsilon_F$); cross-check against the Matsubara data.
* *Wrong signs or factors* in the multi-orbital diagrams. Control: the $1/i\omega_n$ tail must equal the exact second moment of each orbital; the atomic limit and the half-filled bipartite limit (odd orders vanish) must be reproduced.
* *Over-interpretation.* A second-order calculation predicts trends, not numbers, at $U\sim W$. State the regime of validity established in step 2.

### Starting point in this repository

`code/labs/ch03_greens_functions.py`: `sigma2` implements Eq. (03.41) in a dense eigenbasis and `lehmann_dense` gives exact Lehmann data for small sectors; part E contains a vectorised sparse Hubbard builder and the Lanczos Green's function for the 12-site kagome cluster. Build the $\tau$-space FFT engine of step 1 as a new module, test it against `sigma2` on the ring, then add $\mathbf k$-resolved ED Green's functions to part E using the cluster Bloch states from `lattices.kagome().cluster((2, 2))` and the lattice geometry from `lattices.kagome()`.

---

## Further reading

* A. L. Fetter and J. D. Walecka, *Quantum Theory of Many-Particle Systems* (McGraw-Hill 1971; Dover reprint) — Green's functions, Lehmann representation, finite-temperature formalism.
* G. D. Mahan, *Many-Particle Physics* (3rd ed., Kluwer/Plenum 2000) — Matsubara sums, diagrams, spectral functions in great detail.
* H. Bruus and K. Flensberg, *Many-Body Quantum Theory in Condensed Matter Physics* (Oxford University Press 2004) — the most readable modern introduction; good exercises.
* A. A. Abrikosov, L. P. Gor'kov and I. E. Dzyaloshinski, *Methods of Quantum Field Theory in Statistical Physics* (Prentice-Hall 1963; Dover reprint) — the classic.
* R. D. Mattuck, *A Guide to Feynman Diagrams in the Many-Body Problem* (2nd ed., McGraw-Hill 1976; Dover reprint) — the gentlest route into diagrams.
* J. W. Negele and H. Orland, *Quantum Many-Particle Systems* (Addison-Wesley 1988) — path integrals and the coherent-state formulation of the same material.
* P. Coleman, *Introduction to Many-Body Physics* (Cambridge University Press 2015) — Green's functions, Luttinger-Ward functional and strongly correlated applications.
* J. Hubbard, *Proc. R. Soc. Lond. A* **276**, 238 (1963) — the Hubbard model and the Hubbard-I approximation.
* J. M. Luttinger and J. C. Ward, *Phys. Rev.* **118**, 1417 (1960); J. M. Luttinger, *Phys. Rev.* **119**, 1153 (1960) — the Luttinger-Ward functional and the Fermi-surface theorem.
* G. Baym and L. P. Kadanoff, *Phys. Rev.* **124**, 287 (1961); G. Baym, *Phys. Rev.* **127**, 1391 (1962) — conserving approximations.
* G. Baym and N. D. Mermin, *J. Math. Phys.* **2**, 232 (1961) — uniqueness of the analytic continuation.
* M. Oshikawa, *Phys. Rev. Lett.* **84**, 3370 (2000) — topological derivation of the Luttinger count.
* I. Dzyaloshinskii, *Phys. Rev. B* **68**, 085113 (2003) — Luttinger surfaces of zeros in non-Fermi liquids and Mott insulators.
* H. J. Vidberg and J. W. Serene, *J. Low Temp. Phys.* **29**, 179 (1977) — Padé continuation.
* M. Jarrell and J. E. Gubernatis, *Phys. Rep.* **269**, 133 (1996) — maximum-entropy continuation of QMC data.
* J. Fei, C.-N. Yeh and E. Gull, *Phys. Rev. Lett.* **126**, 056402 (2021) — Nevanlinna analytic continuation.
* A. Damascelli, Z. Hussain and Z.-X. Shen, *Rev. Mod. Phys.* **75**, 473 (2003) — ARPES and the spectral function.
* A. P. Mackenzie and Y. Maeno, *Rev. Mod. Phys.* **75**, 657 (2003) — Sr$_2$RuO$_4$, including its quasiparticle masses.
* M. L. Kiesel and R. Thomale, *Phys. Rev. B* **86**, 121105(R) (2012) — sublattice interference in the kagome Hubbard model.
