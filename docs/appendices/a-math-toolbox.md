# Appendix A — Mathematical toolbox

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/appendices/a-math-toolbox/](https://gokaran-shukla.github.io/strongly-correlated-systems/appendices/a-math-toolbox/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

This appendix collects the mathematical tools used throughout the course, each with its conventions stated once and a short worked example. Units: $\hbar = k_B = 1$ unless stated. Equations are numbered (A.k).

## A.1 Fourier conventions

### A.1.1 Lattice Fourier transforms

For a Bravais lattice of $N$ cells with sites $\mathbf r_j$ (one orbital per cell; for several orbitals add a sublattice index $a$ and use $\mathbf r_j = \mathbf R + \mathbf r_a$):

$$
c_{\mathbf k} = \frac{1}{\sqrt N}\sum_j e^{-i\mathbf k\cdot\mathbf r_j}c_j,\qquad
c_j = \frac{1}{\sqrt N}\sum_{\mathbf k\in{\rm BZ}} e^{i\mathbf k\cdot\mathbf r_j}c_{\mathbf k}.
\tag{A.1}
$$

The completeness relations are $\sum_j e^{i(\mathbf k-\mathbf k')\cdot\mathbf r_j} = N\delta_{\mathbf k\mathbf k'}$ and $\sum_{\mathbf k} e^{i\mathbf k\cdot(\mathbf r_j-\mathbf r_l)} = N\delta_{jl}$, and in the thermodynamic limit

$$
\frac1N\sum_{\mathbf k}F(\mathbf k) \;\to\; \frac{V_{\rm cell}}{(2\pi)^d}\int_{\rm BZ}d^d k\,F(\mathbf k) .
\tag{A.2}
$$

**Worked example (hopping).** With $H = -t\sum_j\sum_{\boldsymbol\delta}c^\dagger_j c_{j+\boldsymbol\delta}$, where the sum over $\boldsymbol\delta$ runs over all (directed) nearest-neighbour vectors, insert Eq. (A.1):

$$
\sum_j c^\dagger_j c_{j+\boldsymbol\delta} = \frac1N\sum_{j,\mathbf k,\mathbf k'}e^{-i\mathbf k\cdot\mathbf r_j}e^{i\mathbf k'\cdot(\mathbf r_j+\boldsymbol\delta)}c^\dagger_{\mathbf k}c_{\mathbf k'} = \sum_{\mathbf k}e^{i\mathbf k\cdot\boldsymbol\delta}c^\dagger_{\mathbf k}c_{\mathbf k},
$$

so $H = \sum_{\mathbf k}\varepsilon_{\mathbf k}c^\dagger_{\mathbf k}c_{\mathbf k}$ with $\varepsilon_{\mathbf k} = -t\sum_{\boldsymbol\delta}e^{i\mathbf k\cdot\boldsymbol\delta}$. For the square lattice, $\varepsilon_{\mathbf k} = -2t(\cos k_x + \cos k_y)$. This is the convention of `scslib.lattices` (`Lattice.hk`), which uses the "atomic" gauge with $\boldsymbol\delta = \mathbf R + \mathbf r_b - \mathbf r_a$ for multi-site cells.

### A.1.2 Time and frequency

$$
f(t) = \int_{-\infty}^{\infty}\frac{d\omega}{2\pi}e^{-i\omega t}f(\omega),\qquad
f(\omega) = \int_{-\infty}^{\infty}dt\,e^{i\omega t}f(t).
\tag{A.3}
$$

With this sign, a causal function ($f(t) = 0$ for $t<0$) has $f(\omega)$ analytic in the **upper** half plane. The retarded Green's function is $G^R(t) = -i\theta(t)\langle\{c(t),c^\dagger\}\rangle$; for a free level $G^R(\omega) = 1/(\omega + i0^+ - \xi)$ and the spectral function is $A(\omega) = -\frac1\pi{\rm Im}\,G^R(\omega)$.

### A.1.3 Imaginary time and Matsubara frequencies

For $0<\tau<\beta$,

$$
G(\tau) = -\langle T_\tau c(\tau)c^\dagger(0)\rangle,\qquad
G(i\omega_n) = \int_0^\beta d\tau\,e^{i\omega_n\tau}G(\tau),\qquad
G(\tau) = \frac1\beta\sum_n e^{-i\omega_n\tau}G(i\omega_n),
\tag{A.4}
$$

with fermionic $\omega_n = (2n+1)\pi/\beta$ and bosonic $\nu_m = 2m\pi/\beta$ (`scslib.greens.matsubara`). Fermionic functions are antiperiodic, $G(\tau-\beta) = -G(\tau)$.

**Worked example (free fermion).** For $H = \xi c^\dagger c$, $c(\tau) = e^{-\xi\tau}c$ and $G(\tau) = -(1-n_F(\xi))e^{-\xi\tau}$ for $0<\tau<\beta$. Then

$$
G(i\omega_n) = -(1-n_F)\int_0^\beta e^{(i\omega_n-\xi)\tau}d\tau = -(1-n_F)\frac{e^{i\omega_n\beta}e^{-\xi\beta}-1}{i\omega_n-\xi}
= (1-n_F)\frac{1+e^{-\beta\xi}}{i\omega_n-\xi} = \frac{1}{i\omega_n-\xi},
$$

using $e^{i\omega_n\beta} = -1$ and $(1-n_F)(1+e^{-\beta\xi}) = 1$.

## A.2 Matsubara sums by contour integration

The Fermi and Bose functions have simple poles at the Matsubara frequencies:

$$
n_F(z) = \frac{1}{e^{\beta z}+1}:\ {\rm Res}_{z=i\omega_n} = -\frac1\beta;\qquad
n_B(z) = \frac{1}{e^{\beta z}-1}:\ {\rm Res}_{z=i\nu_m} = +\frac1\beta .
$$

(Near $z = i\omega_n$, $e^{\beta z} = -e^{\beta(z-i\omega_n)}\approx -1-\beta(z-i\omega_n)$, so $n_F\approx -1/[\beta(z-i\omega_n)]$.)

Let $g(z)$ be analytic except for isolated poles $z_p$ off the imaginary axis, and decay fast enough (with a convergence factor if needed) that $g(z)n_F(z)$ vanishes on a large circle. Integrate $g(z)n_F(z)$ along contours encircling the imaginary axis counter-clockwise, then deform them to encircle the poles of $g$ clockwise:

$$
\oint\frac{dz}{2\pi i}g(z)n_F(z) = -\frac1\beta\sum_n g(i\omega_n) = -\sum_p{\rm Res}\big[g(z)n_F(z)\big]_{z_p}.
$$

Hence

$$
\frac1\beta\sum_n g(i\omega_n) = \sum_p{\rm Res}\big[g(z)n_F(z)\big]_{z_p},\qquad
\frac1\beta\sum_m g(i\nu_m) = -\sum_p{\rm Res}\big[g(z)n_B(z)\big]_{z_p}.
\tag{A.5}
$$

**Example 1 (occupation).** $G(\tau=0^-) = \langle c^\dagger c\rangle$ requires the factor $e^{i\omega_n0^+}$; with $g(z) = e^{z0^+}/(z-\xi)$ (the factor makes $g\,n_F$ decay in both half planes),

$$
\frac1\beta\sum_n\frac{e^{i\omega_n0^+}}{i\omega_n-\xi} = n_F(\xi).
\tag{A.6}
$$

**Example 2 (BCS kernel).** $g(z) = -1/(z^2-\xi^2)$, so $g(i\omega_n) = 1/(\omega_n^2+\xi^2)$; residues at $\pm\xi$ give $-n_F(\xi)/(2\xi)$ and $+n_F(-\xi)/(2\xi)$:

$$
\frac1\beta\sum_n\frac{1}{\omega_n^2+\xi^2} = \frac{1-2n_F(\xi)}{2\xi} = \frac{\tanh(\beta\xi/2)}{2\xi}.
\tag{A.7}
$$

**Example 3 (Lindhard bubble).** With $g(z) = 1/[(z-\xi_1)(z+i\nu_m-\xi_2)]$, poles at $\xi_1$ and $\xi_2-i\nu_m$, and $n_F(\xi_2-i\nu_m) = n_F(\xi_2)$:

$$
\frac1\beta\sum_n\frac{1}{(i\omega_n-\xi_{\mathbf k})(i\omega_n+i\nu_m-\xi_{\mathbf k+\mathbf q})}
= \frac{n_F(\xi_{\mathbf k})-n_F(\xi_{\mathbf k+\mathbf q})}{i\nu_m+\xi_{\mathbf k}-\xi_{\mathbf k+\mathbf q}} .
\tag{A.8}
$$

The static Lindhard function $\chi_0(\mathbf q) = \frac1N\sum_{\mathbf k}\frac{n_F(\xi_{\mathbf k})-n_F(\xi_{\mathbf k+\mathbf q})}{\xi_{\mathbf k+\mathbf q}-\xi_{\mathbf k}}$ (per spin) follows with the sign convention $\chi_0 = -\frac{1}{N\beta}\sum GG$; it is positive and tends to the density of states at $E_F$ as $q\to0$ at $T=0$.

**Example 4 (bosonic).** $g(z) = -1/(z^2-\omega_0^2)$ with Eq. (A.5) and $n_B(-x) = -1-n_B(x)$:

$$
\frac1\beta\sum_m\frac{1}{\nu_m^2+\omega_0^2} = \frac{1+2n_B(\omega_0)}{2\omega_0} = \frac{\coth(\beta\omega_0/2)}{2\omega_0}.
\tag{A.9}
$$

!!! warning "Common mistake"
    Forgetting the convergence factor. $\sum_n 1/(i\omega_n-\xi)$ converges only conditionally; its value depends on whether $\tau\to0^+$ ($-(1-n_F)$) or $\tau\to0^-$ ($+n_F$) is meant. Physical densities need $e^{i\omega_n0^+}$.

## A.3 Wick's theorem

For a Hamiltonian quadratic in fermion (or boson) operators, the thermal expectation of a time-ordered product of creation and annihilation operators equals the sum over all complete pairings ("contractions") of products of two-point functions, each term with the sign $(-1)^P$ of the permutation that brings paired operators next to each other (for bosons all signs are $+$). For four fermion operators,

$$
\langle a_1a_2a_3a_4\rangle = \langle a_1a_2\rangle\langle a_3a_4\rangle - \langle a_1a_3\rangle\langle a_2a_4\rangle + \langle a_1a_4\rangle\langle a_2a_3\rangle .
\tag{A.10}
$$

The theorem holds because the density matrix $e^{-\beta H_0}$ is Gaussian; Section A.4 gives the generating-function proof.

**Worked example 1 (density correlation in a Fermi gas).** With $\langle c^\dagger_{\mathbf k}c_{\mathbf k'}\rangle = \delta_{\mathbf k\mathbf k'}n_{\mathbf k}$ and $\langle c_{\mathbf k}c^\dagger_{\mathbf k'}\rangle = \delta_{\mathbf k\mathbf k'}(1-n_{\mathbf k})$:

$$
\langle c^\dagger_{\mathbf k}c_{\mathbf k}c^\dagger_{\mathbf k'}c_{\mathbf k'}\rangle = n_{\mathbf k}n_{\mathbf k'} + \delta_{\mathbf k\mathbf k'}n_{\mathbf k}(1-n_{\mathbf k}).
$$

The second term (pairing operators 1–4 and 2–3, an even permutation) is the occupation fluctuation of a single level.

**Worked example 2 (Hartree–Fock decoupling of the Hubbard term).** For $n_\uparrow n_\downarrow = c^\dagger_\uparrow c_\uparrow c^\dagger_\downarrow c_\downarrow$ in a Gaussian state,

$$
\langle n_\uparrow n_\downarrow\rangle = \langle n_\uparrow\rangle\langle n_\downarrow\rangle + \langle c^\dagger_\uparrow c_\downarrow\rangle\langle c_\uparrow c^\dagger_\downarrow\rangle = \langle n_\uparrow\rangle\langle n_\downarrow\rangle - \vert\langle c^\dagger_\uparrow c_\downarrow\rangle\vert^2,
$$

(pairing 1–4, 2–3 is an even permutation; $\langle c_\uparrow c^\dagger_\downarrow\rangle = -\langle c^\dagger_\downarrow c_\uparrow\rangle$). The corresponding mean-field Hamiltonian ([Chapter 9](../chapters/ch09-mean-field.md)) is

$$
n_\uparrow n_\downarrow \approx \langle n_\uparrow\rangle n_\downarrow + n_\uparrow\langle n_\downarrow\rangle - \langle n_\uparrow\rangle\langle n_\downarrow\rangle
- \langle c^\dagger_\uparrow c_\downarrow\rangle c^\dagger_\downarrow c_\uparrow - \langle c^\dagger_\downarrow c_\uparrow\rangle c^\dagger_\uparrow c_\downarrow + \vert\langle c^\dagger_\uparrow c_\downarrow\rangle\vert^2 ,
$$

whose expectation value reproduces the Wick result.

## A.4 Gaussian and Grassmann integrals

**Real Gaussian** ($A$ real symmetric, positive definite, $n\times n$):

$$
\int d^nx\,\exp\Big(-\tfrac12\mathbf x^TA\mathbf x + \mathbf J^T\mathbf x\Big) = \frac{(2\pi)^{n/2}}{\sqrt{\det A}}\exp\Big(\tfrac12\mathbf J^TA^{-1}\mathbf J\Big).
\tag{A.11}
$$

Proof: complete the square, $\mathbf x = \mathbf y + A^{-1}\mathbf J$, and diagonalise $A$. Differentiating twice with respect to $\mathbf J$ at $\mathbf J=0$ gives $\langle x_ix_j\rangle = (A^{-1})_{ij}$ and, more generally, Wick's theorem for bosonic fields.

**Complex Gaussian** ($A$ with positive-definite Hermitian part; measure $d\bar z\,dz/(2\pi i) = d\,{\rm Re}z\,d\,{\rm Im}z/\pi$):

$$
\int\prod_i\frac{d\bar z_i\,dz_i}{2\pi i}\exp\big(-\bar{\mathbf z}^TA\mathbf z + \bar{\mathbf J}^T\mathbf z + \bar{\mathbf z}^T\mathbf J\big) = \frac{1}{\det A}\exp\big(\bar{\mathbf J}^TA^{-1}\mathbf J\big).
\tag{A.12}
$$

**Grassmann Gaussian.** Grassmann numbers anticommute, $\eta_i\eta_j = -\eta_j\eta_i$ (so $\eta^2=0$), and integration is defined by $\int d\eta\,1 = 0$, $\int d\eta\,\eta = 1$. Then $\int d\bar\eta\,d\eta\,e^{-a\bar\eta\eta} = \int d\bar\eta\,d\eta(1-a\bar\eta\eta) = a$, and in general

$$
\int\prod_i d\bar\eta_i\,d\eta_i\,\exp\big(-\bar{\boldsymbol\eta}^TA\boldsymbol\eta + \bar{\boldsymbol\xi}^T\boldsymbol\eta + \bar{\boldsymbol\eta}^T\boldsymbol\xi\big) = \det A\,\exp\big(\bar{\boldsymbol\xi}^TA^{-1}\boldsymbol\xi\big).
\tag{A.13}
$$

The determinant appears in the numerator for fermions and in the denominator for bosons — the origin of the fermion determinant in determinant QMC ([Chapter 11](../chapters/ch11-quantum-monte-carlo.md)).

**Worked example (one fermionic level).** The coherent-state path integral for $H = \xi c^\dagger c$ in Matsubara space is $Z = \int\mathcal D(\bar\psi,\psi)\exp\big[-\sum_n\bar\psi_n(-i\omega_n+\xi)\psi_n\big] = \prod_n\beta(-i\omega_n+\xi)$ (the factors of $\beta$ come from the normalised measure). To evaluate the infinite product, differentiate the logarithm with the convergence factor fixed by the time ordering:

$$
\frac{\partial\ln Z}{\partial\xi} = \sum_n\frac{e^{i\omega_n0^+}}{-i\omega_n+\xi} = -\beta\cdot\frac1\beta\sum_n\frac{e^{i\omega_n0^+}}{i\omega_n-\xi} = -\beta n_F(\xi),
$$

by Eq. (A.6). Integrating, $\ln Z = \ln(1+e^{-\beta\xi}) + C$, and $C=0$ because $Z\to1$ (empty level) as $\xi\to+\infty$. So $Z = 1 + e^{-\beta\xi}$, the correct two-state partition function.

## A.5 Hubbard–Stratonovich transformations

**Continuous.** From Eq. (A.11) with $n=1$, $A = 1$, $J = \sqrt{a}\,O$ for an operator or Grassmann bilinear $O$ that commutes with itself:

$$
e^{\frac a2O^2} = \int_{-\infty}^{\infty}\frac{d\phi}{\sqrt{2\pi}}\,e^{-\frac12\phi^2 + \sqrt a\,\phi\,O}\qquad(a>0).
\tag{A.14}
$$

An attractive quadratic interaction becomes a fermion bilinear coupled to an auxiliary field. For the Hubbard interaction use $n_\sigma^2 = n_\sigma$: with $m = n_\uparrow - n_\downarrow$ and $n = n_\uparrow + n_\downarrow$,

$$
m^2 = n - 2n_\uparrow n_\downarrow\;\Rightarrow\; Un_\uparrow n_\downarrow = \frac U2 n - \frac U2 m^2 .
$$

In the imaginary-time path integral, $\exp\big[\frac U2\int_0^\beta d\tau\,m(\tau)^2\big] = \int\mathcal D\phi\,\exp\big[-\int_0^\beta d\tau\big(\frac{\phi^2}{2U} - \phi\,m\big)\big]$. The fermions are now free in a fluctuating magnetic field $\phi(\tau)$. The saddle point $\partial/\partial\phi = 0$ gives $\phi = U\langle m\rangle$: Stoner mean-field theory. The choice of channel (spin $m^2$, charge $n^2$, pairing $\Delta^\dagger\Delta$) is not unique — the "Fierz ambiguity" — and mean-field results depend on it; the exact integral does not.

**Discrete (Hirsch, 1983).** For one site and Trotter step $\Delta\tau$, with $\cosh\lambda = e^{\Delta\tau U/2}$ ($U>0$),

$$
e^{-\Delta\tau U(n_\uparrow-\frac12)(n_\downarrow-\frac12)} = \frac12e^{-\Delta\tau U/4}\sum_{s=\pm1}e^{\lambda s(n_\uparrow-n_\downarrow)} .
\tag{A.15}
$$

*Check on all four states.* Empty or doubly occupied: left side $e^{-\Delta\tau U/4}$ because $(n_\uparrow-\frac12)(n_\downarrow-\frac12) = \frac14$; right side $\frac12e^{-\Delta\tau U/4}\cdot2$. Singly occupied: the product is $-\frac14$, left side $e^{\Delta\tau U/4}$; right side $\frac12e^{-\Delta\tau U/4}(e^\lambda+e^{-\lambda}) = e^{-\Delta\tau U/4}\cosh\lambda = e^{\Delta\tau U/4}$. ✓

## A.6 Kramers–Kronig relations

Let $\chi(\omega)$ be the Fourier transform of a causal response function, analytic in the upper half plane and vanishing as $\vert\omega\vert\to\infty$. For real $\omega$, Cauchy's formula on a contour along the real axis closed in the upper half plane gives

$$
\chi(\omega) = \frac{1}{2\pi i}\int_{-\infty}^{\infty}d\omega'\frac{\chi(\omega')}{\omega'-\omega-i0^+}.
$$

With $\frac{1}{x-i0^+} = \mathcal P\frac1x + i\pi\delta(x)$:

$$
\chi(\omega) = \frac{1}{2\pi i}\mathcal P\!\!\int d\omega'\frac{\chi(\omega')}{\omega'-\omega} + \frac12\chi(\omega)
\;\Rightarrow\;
\chi(\omega) = \frac{1}{i\pi}\mathcal P\!\!\int d\omega'\frac{\chi(\omega')}{\omega'-\omega}.
$$

Taking real and imaginary parts,

$$
{\rm Re}\,\chi(\omega) = \frac1\pi\mathcal P\!\!\int_{-\infty}^{\infty}d\omega'\frac{{\rm Im}\,\chi(\omega')}{\omega'-\omega},\qquad
{\rm Im}\,\chi(\omega) = -\frac1\pi\mathcal P\!\!\int_{-\infty}^{\infty}d\omega'\frac{{\rm Re}\,\chi(\omega')}{\omega'-\omega}.
\tag{A.16}
$$

**Worked example (Drude conductivity).** $\sigma(\omega) = \sigma_0/(1-i\omega\tau)$ has its pole at $\omega = -i/\tau$, in the lower half plane, as causality requires with the convention (A.3). ${\rm Re}\,\sigma = \sigma_0/(1+\omega^2\tau^2)$. Using the Hilbert transform of a Lorentzian, $\frac1\pi\mathcal P\!\int\frac{dx'}{x-x'}\frac{a}{x'^2+a^2} = \frac{x}{x^2+a^2}$, with $a = 1/\tau$:

$$
{\rm Im}\,\sigma(\omega) = \frac1\pi\mathcal P\!\!\int d\omega'\frac{{\rm Re}\,\sigma(\omega')}{\omega-\omega'} = \sigma_0 a\frac{\omega}{\omega^2+a^2} = \frac{\sigma_0\,\omega\tau}{1+\omega^2\tau^2},
$$

which is indeed ${\rm Im}[\sigma_0/(1-i\omega\tau)]$. **Sum rule:** $\int_0^\infty{\rm Re}\,\sigma\,d\omega = \sigma_0\pi/(2\tau)$, which with $\sigma_0 = ne^2\tau/m$ is the f-sum rule $\pi ne^2/(2m)$ ([Chapter 4](../chapters/ch04-linear-response.md)).

## A.7 Analytic continuation

QMC and many DMFT solvers produce $G(\tau)$ or $G(i\omega_n)$; experiments measure real-frequency spectra. The spectral representation

$$
G(i\omega_n) = \int d\omega\frac{A(\omega)}{i\omega_n-\omega},\qquad
G(\tau) = -\int d\omega\,\frac{e^{-\tau\omega}}{1+e^{-\beta\omega}}A(\omega)\quad(0<\tau<\beta)
\tag{A.17}
$$

defines a linear map $K$ from $A$ to the data. Its singular values decay roughly exponentially, so inverting it amplifies noise without bound: the problem is ill posed, and every method adds prior information.

### A.7.1 Padé approximants

Fit a rational function through the $N$ data points $u_i = G(z_i)$, $z_i = i\omega_i$, written as a continued fraction (Vidberg and Serene, 1977):

$$
C_N(z) = \cfrac{a_1}{1+\cfrac{a_2(z-z_1)}{1+\cfrac{a_3(z-z_2)}{1+\dots}}},\qquad
g_1(z_i) = u_i,\quad g_p(z) = \frac{g_{p-1}(z_{p-1}) - g_{p-1}(z)}{(z-z_{p-1})\,g_{p-1}(z)},\quad a_p = g_p(z_p).
\tag{A.18}
$$

Then evaluate at $z = \omega + i\eta$. A minimal implementation (indices from 0):

```python
import numpy as np

def pade_coeffs(z, u):
    """Vidberg-Serene continued-fraction coefficients a_p from data u(z_i)."""
    n = len(z)
    g = np.zeros((n, n), complex)
    g[0] = u
    for p in range(1, n):
        g[p, p:] = (g[p-1, p-1] - g[p-1, p:]) / ((z[p:] - z[p-1]) * g[p-1, p:])
    return np.diag(g).copy()

def pade_eval(a, z, w):
    """C(w) = a0/(1 + a1(w - z0)/(1 + a2(w - z1)/(1 + ...)))."""
    A = np.ones_like(w, dtype=complex)
    for i in range(len(a) - 1, 0, -1):
        A = 1 + a[i] * (w - z[i-1]) / A
    return a[0] / A
```

**Worked example.** For $G(i\omega_n) = 0.4/(i\omega_n+1) + 0.6/(i\omega_n-1.5)$ at $\beta = 50$ with 40 noise-free Matsubara points, the continuation reproduces $G(\omega+0.05i)$ on $[-3,3]$ to about $10^{-12}$. With relative noise of even $10^{-6}$ spurious poles appear; Padé is used for very precise data (e.g. ED or high-precision CTQMC) and with averaging over subsets of points.

### A.7.2 Maximum entropy

MaxEnt (Jarrell and Gubernatis, 1996) chooses the $A(\omega)\ge0$ that minimises

$$
Q[A] = \frac12\chi^2[A] - \alpha S[A],\qquad
\chi^2 = \sum_{ij}(G_i - (KA)_i)\,C^{-1}_{ij}\,(G_j - (KA)_j),\qquad
S = \int d\omega\Big[A - m - A\ln\frac{A}{m}\Big],
\tag{A.19}
$$

with $C$ the covariance of the data (from binning/jackknife, Chapter 34), $m(\omega)$ a default model, and $\alpha$ fixed by a Bayesian criterion (classic MaxEnt) or averaged over (Bryan's method). Correct covariances are essential; MaxEnt with underestimated errors produces sharp, false features.

!!! tip "What to trust"
    Robust features are those that survive changes of default model, of $\alpha$ criterion, and of the method (MaxEnt vs Padé vs stochastic continuation): positions of well-separated peaks, gaps, spectral weight in broad windows. Fine structure and widths of high-energy features are generally not robust.

## A.8 Useful integrals and expansions

**Gaussian moments.** $\int_{-\infty}^\infty e^{-ax^2}dx = \sqrt{\pi/a}$, $\langle x^{2n}\rangle = (2n-1)!!/(2a)^n$.

**Bose and Fermi integrals** ($s>1$ for Bose, $s>0$ for Fermi):

$$
\int_0^\infty\frac{x^{s-1}}{e^x-1}dx = \Gamma(s)\zeta(s),\qquad
\int_0^\infty\frac{x^{s-1}}{e^x+1}dx = (1-2^{1-s})\Gamma(s)\zeta(s).
\tag{A.20}
$$

Special values: $\int_0^\infty\frac{x}{e^x-1}dx = \frac{\pi^2}{6}$, $\int_0^\infty\frac{x^3}{e^x-1}dx = \frac{\pi^4}{15}$, $\int_0^\infty\frac{x}{e^x+1}dx = \frac{\pi^2}{12}$, $\int_{-\infty}^\infty\frac{x^2e^x}{(e^x+1)^2}dx = \frac{\pi^2}{3}$.

**Sommerfeld expansion.** For smooth $H(\varepsilon)$,

$$
\int_{-\infty}^\infty H(\varepsilon)n_F(\varepsilon-\mu)d\varepsilon = \int_{-\infty}^\mu H(\varepsilon)d\varepsilon + \frac{\pi^2}{6}T^2H'(\mu) + O(T^4).
\tag{A.21}
$$

With $N(0)$ the density of states per spin, it gives the electronic specific heat $C = \frac{2\pi^2}{3}N(0)T$ and the Pauli susceptibility $\chi_{\rm Pauli} = 2\mu_B^2N(0)$.

**BCS logarithm.** For $\Lambda\gg T$,

$$
\int_0^\Lambda\frac{\tanh(\xi/2T)}{\xi}d\xi = \ln\frac{2e^\gamma\Lambda}{\pi T} + O(T/\Lambda),\qquad \frac{2e^\gamma}{\pi}\approx1.134,
\tag{A.22}
$$

with Euler's constant $\gamma = 0.5772$; together with Eq. (A.7) this gives $T_c = 1.134\,\Lambda\,e^{-1/(N(0)V)}$.

**Densities of states (per spin).** Free electrons: 2D $N(\varepsilon) = m/(2\pi\hbar^2)$ per unit area; 3D $N(\varepsilon) = \frac{1}{4\pi^2}\big(\frac{2m}{\hbar^2}\big)^{3/2}\sqrt\varepsilon$ per unit volume, i.e. $mk_F/(2\pi^2\hbar^2)$ at $E_F$. Square lattice, $\varepsilon_{\mathbf k} = -2t(\cos k_x+\cos k_y)$, near the van Hove energy: $N(\varepsilon)\approx\frac{1}{2\pi^2t}\ln\frac{16t}{\vert\varepsilon\vert}$ per site. The kagome van Hove points (at $E=0$ and $E=-2t$ in the course convention) are also logarithmic saddle points.

**Static Lindhard functions** (free electrons, $T=0$, $x = q/2k_F$, per spin, normalised by $N(0)$): in 3D $\chi_0/N(0) = \frac12 + \frac{1-x^2}{4x}\ln\big\vert\frac{1+x}{1-x}\big\vert$; in 2D $\chi_0/N(0) = 1$ for $x\le1$ and $1-\sqrt{1-1/x^2}$ for $x>1$.

**Lorentzians.** $L_\eta(x) = \frac{\eta/\pi}{x^2+\eta^2}$ (`scslib.greens.lorentzian`) is normalised; $L_{\eta_1}*L_{\eta_2} = L_{\eta_1+\eta_2}$; $\lim_{\eta\to0}L_\eta = \delta$.

**Angular averages.** In 3D $\langle\hat n_i\hat n_j\rangle = \delta_{ij}/3$, $\langle\hat n_i\hat n_j\hat n_k\hat n_l\rangle = (\delta_{ij}\delta_{kl}+\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk})/15$; in 2D $\langle\hat n_i\hat n_j\rangle = \delta_{ij}/2$.

## References for this appendix

- A. Altland and B. Simons, *Condensed Matter Field Theory* (Cambridge University Press, 2nd ed. 2010) — Gaussian and Grassmann integrals, Hubbard–Stratonovich.
- J. W. Negele and H. Orland, *Quantum Many-Particle Systems* (Addison-Wesley, 1988) — coherent-state path integrals.
- H. Bruus and K. Flensberg, *Many-Body Quantum Theory in Condensed Matter Physics* (Oxford University Press, 2004) — Matsubara sums, Wick's theorem.
- J. E. Hirsch, *Phys. Rev. B* **28**, 4059 (1983) — discrete Hubbard–Stratonovich transformation.
- H. J. Vidberg and J. W. Serene, *J. Low Temp. Phys.* **29**, 179 (1977) — Padé continuation.
- M. Jarrell and J. E. Gubernatis, *Phys. Rep.* **269**, 133 (1996) — maximum entropy.
