# Chapter 08 — The Anderson impurity model and the Kondo effect

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch08-anderson-kondo/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch08-anderson-kondo/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Write down the single-impurity Anderson model, derive its hybridisation function and solve the resonant level ($U = 0$) and atomic ($V = 0$) limits exactly, including the Friedel sum rule.
    - Derive Anderson's Hartree-Fock criterion for local-moment formation, $U\rho_d(0) = 1$, and explain why the resulting "phase transition" is an artefact.
    - Carry out the Schrieffer-Wolff transformation to the Kondo model, compute Kondo's logarithm in the $T$-matrix, and derive the Kondo temperature from poor man's scaling at one and two loops.
    - State and use Nozières' local Fermi-liquid theory (unitary phase shift, Wilson ratio $R_W = 2$) and the pinning of the Kondo resonance; explain Wilson's numerical renormalisation group (logarithmic discretisation, Wilson chain, fixed points).
    - Compare the Kondo and RKKY scales (Doniach), and model STM Fano lineshapes of magnetic adatoms, including adatoms on kagome surfaces where the hybridisation function inherits van Hove points and the flat band.

**Prerequisites:** Chapters [1](ch01-second-quantisation.md), [3](ch03-greens-functions.md), [5](ch05-fermi-liquid.md), [6](ch06-hubbard-model.md) · **Lab:** `code/labs/ch08_anderson_kondo.py` · **Test beds:** Co and Fe adatoms on Cu/Au/Ag surfaces, Ce and Yb ions in metals, adatoms on a kagome surface (top and hollow sites), the impurity problem of DMFT

Conventions: $\hbar = k_B = 1$. Conduction electrons have a flat density of states $\rho$ **per spin** on $[-D, D]$, so $\rho = 1/(2D)$, with the Fermi level at $\varepsilon = 0$. Spin operators are $\mathbf S$ for the impurity and $\mathbf s(0) = \tfrac12\psi^\dagger(0)\boldsymbol\sigma\psi(0)$ for the conduction electrons at the impurity site. The Kondo Hamiltonian is $H_K = J\,\mathbf S\cdot\mathbf s(0)$; $J > 0$ is antiferromagnetic. The dimensionless coupling is $g = \rho J$, and $\ell = \ln(D_0/D)$ is the RG "time".

---

## 08.1 The single-impurity Anderson model

### 08.1.1 Why an impurity problem

Put one Fe atom into Cu, one Co atom on a Au(111) surface, or one Ce ion into LaAl$_2$. The $3d$ or $4f$ shell of the impurity is narrow and strongly correlated; the host is a good metal. Three facts were known by the early 1960s and are the reason this chapter exists:

1. Some transition-metal impurities carry a Curie moment at high temperature and some do not (Fe in Cu does; Fe in Al does not).
2. Dilute magnetic alloys show a **resistivity minimum**: on cooling, the resistivity first drops (phonons freeze out) and then rises again, logarithmically in $T$.
3. At the lowest temperatures the moment disappears from the susceptibility, which saturates to a large Pauli-like constant.

Anderson's model [Anderson 1961] explains (1); Kondo's calculation [Kondo 1964] explains (2); Wilson's numerical renormalisation group [Wilson 1975] and Nozières' Fermi-liquid theory [Nozières 1974] explain (3). The same model is, in addition, the *engine* of dynamical mean-field theory: every DMFT calculation of a kagome metal, of SrVO$_3$ or of a heavy fermion solves an Anderson impurity model with a self-consistent bath ([Chapter 14](ch14-dmft.md)). Understanding it exactly is therefore not a historical exercise.

### 08.1.2 The Hamiltonian

$$
H = \sum_{\mathbf k\sigma}\varepsilon_{\mathbf k}c^\dagger_{\mathbf k\sigma}c_{\mathbf k\sigma}
+ \varepsilon_d\sum_\sigma n_{d\sigma} + U n_{d\uparrow}n_{d\downarrow}
+ \sum_{\mathbf k\sigma}\left(V_{\mathbf k}c^\dagger_{\mathbf k\sigma}d_\sigma + V^*_{\mathbf k}d^\dagger_\sigma c_{\mathbf k\sigma}\right).
\tag{08.1}
$$

* $\varepsilon_{\mathbf k}$: host band, measured from the Fermi level.
* $\varepsilon_d$: energy of the impurity level ($\varepsilon_d < 0$ for a level below $E_F$).
* $U$: on-site Coulomb repulsion on the impurity only. The conduction electrons are non-interacting — this is the defining simplification.
* $V_{\mathbf k} = \langle \mathbf k\vert H\vert d\rangle$: hybridisation matrix element. If the impurity sits at $\mathbf R = 0$ and couples to a local orbital $\phi$ of the host, $V_{\mathbf k} = V\,\phi(\mathbf k)/\sqrt N$, with $N$ the number of host cells.

The model has a U(1) charge symmetry ($N_{tot}$ conserved), SU(2) spin symmetry, and, when $\varepsilon_d = -U/2$ and the band is symmetric, particle-hole symmetry. Its parameter space is three-dimensional: $(\varepsilon_d/\Delta, U/\Delta, D/\Delta)$ at $T = 0$, with $\Delta$ the hybridisation width defined below.

!!! note "Multi-orbital reality"
    A Co adatom has five $3d$ orbitals, Hund's coupling $J_H$ and crystal fields; a Ce ion has fourteen $4f$ spin-orbitals with strong spin-orbit coupling. The single-orbital model (08.1) captures the universal low-energy physics (one screened spin-1/2 doublet). Multi-orbital effects — Hund's rule suppression of $T_K$, underscreening, orbital Kondo effects — are discussed in [Chapter 26](ch26-hunds-metals.md) and [Chapter 27](ch27-heavy-fermions.md).

---

## 08.2 The hybridisation function and the resonant level

### 08.2.1 Integrating out the host

The host enters the impurity physics only through one function. Write the equations of motion for the retarded Green's functions at $U = 0$, $G_{dd}(z) = \langle\langle d_\sigma; d^\dagger_\sigma\rangle\rangle_z$ and $G_{\mathbf kd}(z) = \langle\langle c_{\mathbf k\sigma}; d^\dagger_\sigma\rangle\rangle_z$ ($z = \omega + i0^+$). The equation of motion $z\langle\langle A;B\rangle\rangle = \langle\{A,B\}\rangle + \langle\langle[A,H];B\rangle\rangle$ gives, using $[d_\sigma, H_0] = \varepsilon_d d_\sigma + \sum_{\mathbf k}V^*_{\mathbf k}c_{\mathbf k\sigma}$ and $[c_{\mathbf k\sigma}, H_0] = \varepsilon_{\mathbf k}c_{\mathbf k\sigma} + V_{\mathbf k}d_\sigma$:

$$
\begin{aligned}
(z - \varepsilon_d)\,G_{dd} &= 1 + \sum_{\mathbf k}V^*_{\mathbf k}\,G_{\mathbf kd},\\
(z - \varepsilon_{\mathbf k})\,G_{\mathbf kd} &= V_{\mathbf k}\,G_{dd}.
\end{aligned}
$$

Insert the second line into the first:

$$
G^0_{dd}(z) = \frac{1}{z - \varepsilon_d - \Delta(z)},\qquad
\Delta(z) = \sum_{\mathbf k}\frac{\vert V_{\mathbf k}\vert^2}{z - \varepsilon_{\mathbf k}} .
\tag{08.2}
$$

$\Delta(z)$ is the **hybridisation function**. Its imaginary part on the real axis is

$$
-\mathrm{Im}\,\Delta(\omega + i0^+) = \pi\sum_{\mathbf k}\vert V_{\mathbf k}\vert^2\delta(\omega - \varepsilon_{\mathbf k}) \equiv \Delta(\omega),
\tag{08.3}
$$

a positive function that tells the impurity how many host states of energy $\omega$ it can mix with, weighted by $\vert V\vert^2$. With $V_{\mathbf k} = V\phi(\mathbf k)/\sqrt N$, $\Delta(\omega) = \pi V^2\rho_\phi(\omega)$, where $\rho_\phi$ is the local density of states (LDOS) of the host orbital the impurity couples to. **This is the only way the lattice enters**: a kagome substrate, a Cu(111) surface state, or a DMFT bath are all specified by $\Delta(\omega)$ alone. For a flat band and $\vert\omega\vert < D$,

$$
\Delta(\omega + i0^+) = V^2\rho\ln\left\vert\frac{D+\omega}{D-\omega}\right\vert - i\pi\rho V^2
\ \xrightarrow{D\to\infty}\ -i\Delta,\qquad \Delta \equiv \pi\rho V^2 .
\tag{08.4}
$$

The real part (a level shift) vanishes at $\omega = 0$ and is dropped in the **wide-band limit** $D\gg\Delta$.

### 08.2.2 The resonant level

In the wide-band limit the $U = 0$ impurity spectral function is a Lorentzian of half-width $\Delta$:

$$
A^0_d(\omega) = -\frac1\pi\mathrm{Im}\,G^0_{dd}(\omega + i0^+) = \frac1\pi\frac{\Delta}{(\omega - \varepsilon_d)^2 + \Delta^2}.
\tag{08.5}
$$

The occupation per spin at $T = 0$ is

$$
n^0_{d\sigma} = \int_{-\infty}^0 A^0_d(\omega)\,d\omega
= \frac1\pi\left[\arctan\frac{\omega - \varepsilon_d}{\Delta}\right]_{-\infty}^{0}
= \frac12 - \frac1\pi\arctan\frac{\varepsilon_d}{\Delta}.
\tag{08.6}
$$

### 08.2.3 Phase shift and the Friedel sum rule (non-interacting)

Define the phase shift as the phase of the inverse Green's function at the Fermi level,

$$
G^0_{dd}(0 + i0^+) = \frac{1}{-\varepsilon_d + i\Delta} = \frac{-\varepsilon_d - i\Delta}{\varepsilon_d^2 + \Delta^2},\qquad
\delta_\sigma \equiv \frac\pi2 - \arctan\frac{\varepsilon_d}{\Delta}.
$$

Step by step:

1. Comparing with Eq. (08.6), $\delta_\sigma = \pi n^0_{d\sigma}$. This is the **Friedel sum rule** for the resonant level: the number of electrons bound by the impurity equals the phase shift divided by $\pi$, per spin.
2. $\sin^2\delta_\sigma = \cos^2(\arctan(\varepsilon_d/\Delta)) = \Delta^2/(\varepsilon_d^2 + \Delta^2)$.
3. Therefore $A^0_d(0) = \frac{1}{\pi\Delta}\frac{\Delta^2}{\varepsilon_d^2 + \Delta^2}$, i.e.

$$
A_d(0) = \frac{\sin^2\delta_\sigma}{\pi\Delta},\qquad \delta_\sigma = \pi n_{d\sigma}.
\tag{08.7}
$$

Equation (08.7) will survive the interaction (Section 08.9). The conduction electrons scattering off the impurity acquire the phase shift $\delta_\sigma$; the impurity $T$-matrix is $T(\omega) = \vert V\vert^2 G_{dd}(\omega)$, and at the Fermi level $\pi\rho\,T(0) = -\sin\delta\,e^{i\delta}$. The scattering is maximal, $\vert\pi\rho T\vert = 1$, at $\delta = \pi/2$: the **unitary limit**.

!!! example "Kagome check"
    For an adatom on a kagome surface, $\Delta(\omega) = \pi V^2\rho_\phi(\omega)$ is not flat. It inherits the logarithmic van Hove peaks at the M points, the vanishing LDOS at the Dirac point, and a $\delta$-function-like peak from the flat band. Which of these the adatom *sees* depends on where it sits: Lab 08 shows that a top-site adatom sees exactly $1/3$ of the flat-band weight, while a hexagon-hollow adatom sees only $0.128$ of it. Everything in this chapter that depends on "$\rho$" must then be read as "$\rho_\phi$ near the Fermi level".

---

## 08.3 The atomic limit

Set $V = 0$. The impurity has four states:

| state | $\vert 0\rangle$ | $\vert\sigma\rangle = d^\dagger_\sigma\vert0\rangle$ | $\vert\uparrow\downarrow\rangle$ |
|---|---|---|---|
| energy | $0$ | $\varepsilon_d$ | $2\varepsilon_d + U$ |

The singly occupied doublet is the ground state when $\varepsilon_d < 0$ (removing the electron costs $-\varepsilon_d > 0$) and $\varepsilon_d + U > 0$ (adding a second costs $\varepsilon_d + U > 0$). The **local-moment window** is therefore

$$
-U < \varepsilon_d < 0, \qquad\text{with charge-excitation energies } E_- = -\varepsilon_d,\ E_+ = \varepsilon_d + U .
\tag{08.8}
$$

At the particle-hole symmetric point $\varepsilon_d = -U/2$ both excitation energies equal $U/2$.

**Atomic Green's function.** In the paramagnetic doublet ($T \ll E_\pm$), the Lehmann representation ([Chapter 3](ch03-greens-functions.md)) gives

$$
G^{at}_{d\sigma}(z) = \frac{1 - n_{-\sigma}}{z - \varepsilon_d} + \frac{n_{-\sigma}}{z - \varepsilon_d - U},
\tag{08.9}
$$

with $n_{-\sigma} = 1/2$ in the doublet. Derivation for the first term: removing a $\sigma$ electron from $\vert\sigma\rangle$ (probability 1/2 that the doublet has spin $\sigma$) gives $\vert0\rangle$ at excitation energy $\varepsilon_d$; adding a $\sigma$ electron to $\vert -\sigma\rangle$ (probability 1/2) gives $\vert\uparrow\downarrow\rangle$ at energy $\varepsilon_d + U$. Two peaks of weight 1/2: the **Hubbard satellites**, at $\pm U/2$ when symmetric.

**Curie law.** The doublet is degenerate, so its susceptibility diverges as $T\to0$. With the Zeeman term $H_Z = -h(n_{d\uparrow} - n_{d\downarrow})$, $h = g\mu_BB/2$, the doublet splits by $2h$, the magnetisation is $m = \langle n_\uparrow - n_\downarrow\rangle = \tanh(\beta h)$, and $\chi = \partial m/\partial h\vert_{h=0} = 1/T$ in these units. A free moment gives $\chi\propto 1/T$; the Kondo effect will cut this off at $T\sim T_K$.

With $V\neq0$ the atomic states acquire widths. The empty and doubly occupied states are virtual states at energy $E_\pm$ above the doublet — this is the starting point of the Schrieffer-Wolff transformation (Section 08.5) — and the levels broaden by $\sim\Delta$.

---

## 08.4 Anderson's Hartree-Fock theory of moment formation

### 08.4.1 Mean-field equations

Decouple the interaction as in [Chapter 9](ch09-mean-field.md):

$$
U n_{d\uparrow}n_{d\downarrow}\ \to\ U\langle n_{d\downarrow}\rangle n_{d\uparrow} + U\langle n_{d\uparrow}\rangle n_{d\downarrow} - U\langle n_{d\uparrow}\rangle\langle n_{d\downarrow}\rangle .
$$

Each spin then sees a resonant level at $E_\sigma = \varepsilon_d + U\langle n_{d,-\sigma}\rangle$, and Eq. (08.6) closes the loop:

$$
n_\sigma = \frac12 - \frac1\pi\arctan\frac{\varepsilon_d + U n_{-\sigma}}{\Delta},\qquad \sigma = \uparrow,\downarrow .
\tag{08.10}
$$

A paramagnetic solution $n_\uparrow = n_\downarrow = n$ always exists. The question is whether a magnetic solution $n_\uparrow\neq n_\downarrow$ appears.

### 08.4.2 The instability criterion

Linearise about the paramagnetic solution: $n_\sigma = n + \sigma m/2$. Expand the arctangent,

$$
n + \frac{\sigma m}{2} = \frac12 - \frac1\pi\arctan\frac{\varepsilon_d + Un}{\Delta} - \frac1\pi\frac{\Delta}{(\varepsilon_d + Un)^2 + \Delta^2}\cdot\frac{U}{\Delta}\cdot\left(-\frac{\sigma m}{2}\right) + O(m^3).
$$

The zeroth-order terms cancel by the paramagnetic equation. At first order,

$$
\frac{\sigma m}{2} = U\rho_d(0)\,\frac{\sigma m}{2},\qquad
\rho_d(0) = \frac1\pi\frac{\Delta}{(\varepsilon_d + Un)^2 + \Delta^2}.
$$

A non-zero $m$ first becomes possible when

$$
\boxed{\;U\rho_d(0) = 1\;}
\tag{08.11}
$$

the **Anderson criterion**, the impurity analogue of the Stoner criterion. At particle-hole symmetry, $\varepsilon_d + U/2 = 0$, so $\rho_d(0) = 1/(\pi\Delta)$ and

$$
U_c = \pi\Delta .
\tag{08.12}
$$

Away from symmetry $\vert\varepsilon_d + Un\vert > 0$ lowers $\rho_d(0)$ and $U_c$ increases. Plotting $U_c/\pi\Delta$ against $x = -\varepsilon_d/U$ gives the famous U-shaped boundary, minimal at $x = 1/2$ (Fig. 08.1). Lab 08 solves Eq. (08.10) and finds $U_c/(\pi\Delta) = 1.00000000$ at $x = 1/2$, the moment $m = n_\uparrow - n_\downarrow = 0.742$ at $U = 2\pi\Delta$ and $0.887$ at $U = 4\pi\Delta$.

![Anderson HF phase diagram and moment](../figures/ch08/anderson_hf.png)

*Figure 08.1 — Left: Hartree-Fock phase boundary $U\rho_d(0) = 1$ in the plane $(x = -\varepsilon_d/U,\ U/\pi\Delta)$. Right: HF moment at the symmetric point; it appears continuously at $U = \pi\Delta$.*

### 08.4.3 What is right and what is wrong

**Right:** the crossover scale. For $U\gg\pi\Delta$ the impurity is singly occupied most of the time; charge fluctuations are suppressed; a moment of nearly $\mu_B$ exists on time scales shorter than $1/T_K$. The ratio $U/\pi\Delta$ decides whether Fe in a given host is "magnetic" at room temperature, which is why the criterion organised the experimental data of the 1960s.

**Wrong:** the symmetry breaking. A single impurity is a zero-dimensional system; it cannot break a continuous symmetry spontaneously. The HF solution is a static approximation to a moment that in reality fluctuates — the up and down configurations are connected by spin-flip processes through the conduction band. Those processes are exactly what the Kondo effect is. The exact ground state of Eq. (08.1) is a **singlet for every $U$**, and the local moment is a finite-temperature, finite-frequency phenomenon.

The exact diagonalisation in Lab 08 shows the smooth crossover: the impurity double occupancy falls from $0.2500$ at $U = 0$ to $0.1424$, $0.0779$, $0.0294$ at $U = 0.5, 1, 2$ (with $\Delta = 0.1D$, nine-level linear bath), so the local-moment indicator $\langle(n_\uparrow - n_\downarrow)^2\rangle = 1 - 2\langle n_\uparrow n_\downarrow\rangle$ rises smoothly through $0.715, 0.844, 0.941$ — no transition at $U = \pi\Delta\approx0.31$.

!!! warning "Common mistake"
    Using Hartree-Fock or DFT+U on a single magnetic adatom and concluding "the adatom carries a moment, hence no Kondo effect". The mean-field moment is the *precondition* for the Kondo effect, not evidence against it. Whether the moment is screened at experimental temperatures is decided by $T_K$, which no static theory can compute.

---

## 08.5 The Schrieffer-Wolff transformation: from Anderson to Kondo

### 08.5.1 Strategy

Deep in the local-moment window ($V\ll E_\pm$) the impurity is singly occupied in all low-energy states. The empty and doubly occupied configurations appear only as *virtual* intermediate states. Eliminating them to second order in $V$ gives an effective Hamiltonian acting in the subspace with $n_d = 1$ [Schrieffer and Wolff 1966]. Formally one writes $H = H_0 + H_1$ ($H_1$ = hybridisation), chooses an anti-Hermitian $S$ with $[S, H_0] = -H_1$, and expands $e^{S}He^{-S} = H_0 + \tfrac12[S, H_1] + O(V^3)$. To the order we need this is identical to second-order degenerate perturbation theory,

$$
H_{eff} = P H_1\,\frac{1}{E_0 - H_0}\,H_1 P,
\tag{08.13}
$$

with $P$ the projector on $n_d = 1$ and $E_0$ the unperturbed energy of the initial state. I evaluate Eq. (08.13) for conduction electrons near the Fermi level ($\varepsilon_{\mathbf k},\varepsilon_{\mathbf k'}\approx0$) and take $V_{\mathbf k} = V/\sqrt N$ real.

### 08.5.2 The two virtual processes

**Process (a): through $d^0$.** First the $d$ electron (spin $\sigma$) hops into an empty band state $\mathbf k$: operator $V_{\mathbf k}c^\dagger_{\mathbf k\sigma}d_\sigma$. The intermediate state has lost $\varepsilon_d$ and gained $\varepsilon_{\mathbf k}\approx0$, so $E_0 - E_{int} = \varepsilon_d$. Then an electron $\mathbf k'\sigma'$ fills the impurity: $V_{\mathbf k'}d^\dagger_{\sigma'}c_{\mathbf k'\sigma'}$. Hence

$$
H_a = \frac{V^2}{N\varepsilon_d}\sum_{\mathbf k\mathbf k'\sigma\sigma'}d^\dagger_{\sigma'}c_{\mathbf k'\sigma'}c^\dagger_{\mathbf k\sigma}d_\sigma .
$$

Use $c_{\mathbf k'\sigma'}c^\dagger_{\mathbf k\sigma} = \delta_{\mathbf k\mathbf k'}\delta_{\sigma\sigma'} - c^\dagger_{\mathbf k\sigma}c_{\mathbf k'\sigma'}$. The $\delta$ term gives a constant in the $n_d = 1$ subspace. In the other term move the bilinear $c^\dagger c$ (two fermion operators, no sign) to the left:

$$
H_a = -\frac{V^2}{N\varepsilon_d}\sum c^\dagger_{\mathbf k\sigma}c_{\mathbf k'\sigma'}\;d^\dagger_{\sigma'}d_\sigma + \text{const}
= \frac{V^2}{N\vert\varepsilon_d\vert}\sum c^\dagger_{\mathbf k\sigma}c_{\mathbf k'\sigma'}\;d^\dagger_{\sigma'}d_\sigma + \text{const}.
$$

**Process (b): through $d^2$.** First an electron $\mathbf k'\sigma'$ hops onto the occupied impurity, $E_0 - E_{int} = -(\varepsilon_d + U)$; then the $d$ electron of spin $\sigma$ leaves into $\mathbf k$:

$$
H_b = -\frac{V^2}{N(\varepsilon_d + U)}\sum c^\dagger_{\mathbf k\sigma}d_\sigma d^\dagger_{\sigma'}c_{\mathbf k'\sigma'}
= -\frac{V^2}{N(\varepsilon_d + U)}\sum c^\dagger_{\mathbf k\sigma}c_{\mathbf k'\sigma'}\left(\delta_{\sigma\sigma'} - d^\dagger_{\sigma'}d_\sigma\right).
$$

(Moving $c_{\mathbf k'\sigma'}$ past $d_\sigma d^\dagger_{\sigma'}$, two fermion operators, costs no sign.)

### 08.5.3 Spin algebra

In the singly occupied subspace,

$$
d^\dagger_{\sigma'}d_\sigma = \tfrac12\delta_{\sigma\sigma'} + \mathbf S\cdot\boldsymbol\sigma_{\sigma\sigma'} .
\tag{08.14}
$$

Check two components: $\sigma = \sigma' = \uparrow$ gives $n_{d\uparrow} = \tfrac12 + S_z$ ✓; $\sigma = \uparrow,\sigma' = \downarrow$ gives $d^\dagger_\downarrow d_\uparrow = S^-$, and $\mathbf S\cdot\boldsymbol\sigma_{\uparrow\downarrow} = S_x - iS_y = S^-$ ✓. Substituting into $H_a + H_b$ and collecting, with $\sum_{\mathbf k\mathbf k'}c^\dagger_{\mathbf k}\boldsymbol\sigma c_{\mathbf k'} = N\,\psi^\dagger(0)\boldsymbol\sigma\psi(0) = 2N\,\mathbf s(0)$:

$$
\boxed{\;H_{eff} = J\,\mathbf S\cdot\mathbf s(0) + K\sum_\sigma\psi^\dagger_\sigma(0)\psi_\sigma(0),\quad
J = 2V^2\left[\frac{1}{\vert\varepsilon_d\vert} + \frac{1}{\varepsilon_d + U}\right],\quad
K = \frac{V^2}{2}\left[\frac{1}{\vert\varepsilon_d\vert} - \frac{1}{\varepsilon_d + U}\right].\;}
\tag{08.15}
$$

Three remarks.

1. **$J > 0$ always.** Both virtual processes are only possible if the conduction electron and the impurity electron form a singlet (Pauli principle in the $d^2$ state; in the $d^0$ route the returning electron must restore the spin). Singlet formation lowers the energy: the exchange is antiferromagnetic. This is *kinetic exchange*, the same mechanism as superexchange in [Chapter 7](ch07-strong-coupling.md).
2. **At particle-hole symmetry** $\varepsilon_d = -U/2$: $K = 0$ and

$$
J = \frac{8V^2}{U},\qquad g_0 = \rho J = \frac{8\Delta}{\pi U}.
\tag{08.16}
$$

3. **Validity.** Eq. (08.15) requires $V\ll\vert\varepsilon_d\vert, \varepsilon_d + U$ and holds for conduction electrons with energies $\vert\varepsilon\vert\ll E_\pm$. The natural UV cutoff of the Kondo model derived this way is therefore $D_0\sim\min(E_+, E_-)$, not the bandwidth $D$. Lab 08 uses $D_0 = U/2$ when comparing with Haldane's formula.

The **Kondo model** is

$$
H_K = \sum_{\mathbf k\sigma}\varepsilon_{\mathbf k}c^\dagger_{\mathbf k\sigma}c_{\mathbf k\sigma} + J\,\mathbf S\cdot\mathbf s(0),
\qquad g = \rho J .
\tag{08.17}
$$

---

## 08.6 Kondo's logarithm

### 08.6.1 The T-matrix to second order

Scattering of a conduction electron $\mathbf k\sigma\to\mathbf k'\sigma'$ at energy $\varepsilon$ off the impurity is described by the $T$-matrix $T = H_K + H_K(\varepsilon - H_0)^{-1}H_K + \dots$. Write $H_K = \frac{J}{2N}\sum S^a c^\dagger_{\mathbf k'}\sigma^a c_{\mathbf k}$ (sum over $a = x,y,z$). First order:

$$
T^{(1)} = \frac J2\,\mathbf S\cdot\boldsymbol\sigma .
$$

Second order has two time orderings:

* **Particle channel.** The incoming electron scatters into an empty intermediate state $\mathbf q$ (factor $1 - f_{\mathbf q}$), then into $\mathbf k'$. Spin operators act in the order $S^b$ then $S^a$; along the electron line the Pauli matrices multiply as $\sigma^a\sigma^b$. Energy denominator $1/(\varepsilon - \varepsilon_{\mathbf q})$.
* **Hole channel.** First an electron from the occupied state $\mathbf q$ (factor $f_{\mathbf q}$) scatters into $\mathbf k'$, then the incoming $\mathbf k$ electron drops into the hole at $\mathbf q$. The impurity spin operators now act in the **opposite** order, while the conduction-spin matrices still multiply as $\sigma^a\sigma^b$ along the line $\mathbf k\to\mathbf q\to\mathbf k'$. The intermediate energy is $\varepsilon + \varepsilon - \varepsilon_{\mathbf q}$, so the denominator is $1/(\varepsilon_{\mathbf q} - \varepsilon)$, and reordering the fermion operators gives an extra $-1$: net $+1/(\varepsilon - \varepsilon_{\mathbf q})$.

Therefore

$$
T^{(2)} = \left(\frac J2\right)^2\frac1N\sum_{\mathbf q}\frac{\sigma^a\sigma^b}{\varepsilon - \varepsilon_{\mathbf q}}\left[(1 - f_{\mathbf q})S^aS^b + f_{\mathbf q}S^bS^a\right].
$$

Split the product into anticommutator and commutator, $S^aS^b = \tfrac12\{S^a,S^b\} + \tfrac12[S^a,S^b]$:

$$
(1 - f)S^aS^b + fS^bS^a = \tfrac12\{S^a,S^b\} + \tfrac12(1 - 2f)[S^a,S^b].
$$

**The anticommutator term** has no Fermi factor. It is what a potential scatterer would give; summed over $\mathbf q$ it produces only a smooth, non-singular correction. **The commutator term** is special to a quantum spin: $[S^a,S^b] = i\epsilon_{abc}S^c$, and with $\sigma^a\sigma^b = \delta_{ab} + i\epsilon_{abd}\sigma^d$,

$$
\tfrac12\sigma^a\sigma^b[S^a,S^b] = \tfrac{i}{2}\epsilon_{abc}\,i\epsilon_{abd}\,\sigma^dS^c = -\tfrac12\cdot2\,\delta_{cd}\,\sigma^dS^c = -\mathbf S\cdot\boldsymbol\sigma .
$$

The remaining momentum sum, at $T = 0$ and for $\vert\varepsilon\vert\ll D$, is

$$
\frac1N\sum_{\mathbf q}\frac{1 - 2f_{\mathbf q}}{\varepsilon - \varepsilon_{\mathbf q}}
= \rho\left[\int_0^D\frac{dx}{\varepsilon - x} - \int_{-D}^0\frac{dx}{\varepsilon - x}\right]
= -2\rho\ln\frac{D}{\vert\varepsilon\vert} .
$$

Putting it together,

$$
T = \frac J2\left[1 + \rho J\ln\frac{D}{\vert\varepsilon\vert} + \dots\right]\mathbf S\cdot\boldsymbol\sigma .
\tag{08.18}
$$

The Fermi sea does not cancel out: a quantum spin remembers the order in which it was flipped, and the Fermi factors of particle and hole channels survive with opposite signs. The coefficient of $\mathbf S\cdot\boldsymbol\sigma$ behaves like a **running coupling** $J(\varepsilon) = J[1 + \rho J\ln(D/\vert\varepsilon\vert)]$ that *grows* for $J > 0$ as $\varepsilon\to0$.

### 08.6.2 The resistivity minimum

At finite temperature $\vert\varepsilon\vert\to T$. The transport rate is $1/\tau\propto c_{imp}\vert T\vert^2$, and $\langle(\mathbf S\cdot\boldsymbol\sigma)^2\rangle = S(S+1)$-type factors give

$$
\rho_{imp}(T) = \rho_B\left[1 + 2\rho J\ln\frac{D}{T} + O(J^2)\right],\qquad \rho_B\propto c_{imp}J^2S(S+1).
\tag{08.19}
$$

Adding phonons, $\rho(T) = aT^5 + \rho_{imp}(T)$, the minimum is at $5aT^4 = 2c\rho_BJ/T$, i.e. $T_{min}\propto (c_{imp})^{1/5}$ — Kondo's explanation of the weak concentration dependence of $T_{min}$ in dilute alloys. But Eq. (08.19) diverges at low $T$: perturbation theory breaks down when $\rho J\ln(D/T)\sim1$, i.e. at

$$
T\sim T_K = D\,e^{-1/\rho J}.
\tag{08.20}
$$

This is the **Kondo problem**: what happens below $T_K$?

---

## 08.7 Poor man's scaling and the Kondo temperature

### 08.7.1 The idea

Anderson's "poor man's scaling" [Anderson 1970] reinterprets Eq. (08.18): integrate out conduction states in thin shells at the band edges, $D - \delta D<\vert\varepsilon_{\mathbf q}\vert<D$, and absorb their effect into a renormalised coupling $J(D - \delta D)$, so that low-energy scattering amplitudes are unchanged.

### 08.7.2 Derivation for the anisotropic model

Allow different longitudinal and transverse couplings,

$$
H_K = \frac{1}{2N}\sum\left[J_zS^z c^\dagger\sigma^zc + J_\perp\left(S^xc^\dagger\sigma^xc + S^yc^\dagger\sigma^yc\right)\right],
$$

i.e. couplings $J_a = (J_\perp, J_\perp, J_z)$. Eliminate the upper shell (particle intermediate states, $\varepsilon_{\mathbf q}\approx D$, $1 - f = 1$) and the lower shell (hole intermediate states, $\varepsilon_{\mathbf q}\approx-D$, $f = 1$). For external energies $\vert\varepsilon\vert\ll D$:

$$
\delta T = \frac14\sum_{ab}J_aJ_b\,\sigma^a\sigma^b\left[\frac{\rho\,\delta D}{\varepsilon - D}S^aS^b + \frac{\rho\,\delta D}{\varepsilon + D}S^bS^a\right]
\approx -\frac{\rho\,\delta D}{4D}\sum_{ab}J_aJ_b\,\sigma^a\sigma^b[S^a,S^b].
$$

Evaluate the commutator sum component by component, using $\sum_{ab}J_aJ_b\,\epsilon_{abc}\epsilon_{abd} = \delta_{cd}\cdot2\prod_{a\neq c}J_a$:

$$
\sum_{ab}J_aJ_b\,\sigma^a\sigma^b[S^a,S^b] = -\sum_{ab}J_aJ_b\,\epsilon_{abc}\epsilon_{abd}\,\sigma^dS^c
= -2\left[J_\perp^2\sigma^zS^z + J_zJ_\perp(\sigma^xS^x + \sigma^yS^y)\right].
$$

So the shell elimination adds $\frac{\rho\delta D}{2D}[J_\perp^2\sigma^zS^z + J_zJ_\perp(\sigma^xS^x+\sigma^yS^y)]$ to the vertex $\frac12[J_z\sigma^zS^z + J_\perp(\dots)]$. Matching coefficients, with $d\ell = \delta D/D$:

$$
\frac{dg_z}{d\ell} = g_\perp^2,\qquad \frac{dg_\perp}{d\ell} = g_zg_\perp,\qquad g_{z,\perp} = \rho J_{z,\perp},\quad \ell = \ln\frac{D_0}{D}.
\tag{08.21}
$$

### 08.7.3 The flow diagram

Multiply the first equation by $g_z$ and the second by $g_\perp$ and subtract:

$$
\frac{d}{d\ell}\left(g_z^2 - g_\perp^2\right) = 2g_zg_\perp^2 - 2g_\perp g_zg_\perp = 0 .
$$

The flow lines are hyperbolae $g_z^2 - g_\perp^2 = C$ (Fig. 08.2, left). Three regions:

* **Ferromagnetic, $g_z\le-\vert g_\perp\vert$.** $g_\perp\to0$, $g_z\to -\sqrt{C}$: the coupling scales to a line of fixed points with zero spin flip. The spin decouples logarithmically: asymptotic freedom, a free moment at $T = 0$.
* **Antiferromagnetic, $g_z>-\vert g_\perp\vert$.** All flows run to strong coupling, $g_z, g_\perp\to\infty$, and approach the isotropic diagonal: SU(2) symmetry is *emergent*.
* The separatrix $g_z = -\vert g_\perp\vert$ ends at the origin. The structure is that of the Kosterlitz-Thouless flow; the anisotropic Kondo model maps onto the spin-boson model and the Coulomb gas.

Lab 08 integrates Eq. (08.21) and checks that $g_z^2 - g_\perp^2$ is conserved along every trajectory to $10^{-7}$.

### 08.7.4 Isotropic flow and $T_K$

For $g_z = g_\perp = g$:

$$
\frac{dg}{d\ell} = g^2\ \Rightarrow\ \frac{1}{g(\ell)} = \frac{1}{g_0} - \ell\ \Rightarrow\ g(\ell) = \frac{g_0}{1 - g_0\ell}.
\tag{08.22}
$$

The coupling diverges at $\ell^* = 1/g_0$, i.e. at the scale $D^* = D_0e^{-1/g_0}$. Define $T_K$ as the scale where $g$ becomes of order one ($g(\ell^*) = 1$ in the lab):

$$
T_K = D_0\,e^{-(1/g_0 - 1)}\simeq D_0\,e^{-1/\rho J}.
\tag{08.23}
$$

Two properties follow immediately.

1. **Non-perturbative.** $e^{-1/g}$ has an essential singularity at $g = 0$; every term of the power series in $g$ vanishes. No finite order of perturbation theory gives $T_K$.
2. **Universality.** $D_0$ and $g_0$ enter only through $T_K$: $D_0e^{-1/g_0}$ is an RG invariant of Eq. (08.22). All low-energy properties are universal functions of $T/T_K$, $\omega/T_K$, $h/T_K$.

**Two loops.** The next order gives $dg/d\ell = g^2 - \tfrac12g^3$. Separate variables:

$$
\ell^* = \int_{g_0}^{1}\frac{dg}{g^2(1 - g/2)} = \left[-\frac1g - \frac12\ln\frac{1 - g/2}{g}\right]_{g_0}^{1}
\ \Rightarrow\ T_K\propto D_0\sqrt{g_0}\,e^{-1/g_0}.
\tag{08.24}
$$

Lab 08 integrates both flows and reproduces the closed forms (e.g. $g_0 = 0.1$: one loop $T_K/D_0 = 1.2341\times10^{-4}$, two loops $2.8312\times10^{-5}$), and fits the two-loop prefactor $T_Ke^{1/g_0}/D_0\propto g_0^{0.518}$ at small $g_0$, consistent with $\sqrt{g_0}$.

**Haldane's formula.** Substituting Eq. (08.16) into Eq. (08.24) with $D_0\sim U/2$ gives, at the symmetric point,

$$
T_K\sim\sqrt{\frac{U\Delta}{2}}\;\exp\left(-\frac{\pi U}{8\Delta} + \frac{\pi\Delta}{2U}\right),
\tag{08.25}
$$

the form derived by Haldane [Haldane 1978] from scaling of the Anderson model itself (the $\pi\Delta/2U$ term is a correction from the charge fluctuations). The lab compares: the ratio "two-loop scaling with $D_0 = U/2$" / Eq. (08.25) is $1.944, 2.013, 2.049, 2.088, 2.107$ for $U/\Delta = 8, 12, 16, 24, 32$, approaching the constant $e\sqrt{2/\pi} = 2.169$. Exponent and $\sqrt{U\Delta}$ prefactor agree; the constant depends on how $T_K$ is defined (half-width of the resonance, $\chi(0) = 1/(4T_K)$, Wilson's definition ...). Always state your definition.

![Kondo scaling](../figures/ch08/kondo_scaling.png)

*Figure 08.2 — Left: anisotropic one-loop flow, Eq. (08.21), with the separatrices $g_\perp = \vert g_z\vert$ (dotted). Middle: one- and two-loop $T_K$. Right: a schematic Doniach comparison of $T_K\sim De^{-1/g}$ with $T_{RKKY}\sim Dg^2$ (Section 08.11).*

!!! tip "Exponential sensitivity"
    Since $\ln T_K\approx -\pi U/(8\Delta)$, a 10% change of $\Delta$ at $U/\Delta = 16$ changes $T_K$ by a factor $e^{0.1\cdot 2\pi}\approx1.9$. This is why $T_K$ of the same adatom varies by large factors between substrates, adsorption sites and even neighbouring terraces — and why computing $T_K$ from first principles to better than a factor of a few is a genuine research problem.

---

## 08.8 Strong coupling: Nozières' local Fermi liquid

### 08.8.1 The strong-coupling fixed point

Follow the flow to $g\to\infty$. Put the conduction electrons on Wilson's chain (Section 08.10): the impurity couples to the first site $f_0$ with $J\,\mathbf S\cdot\mathbf s_0$. For $J\gg t_0$ the impurity and the electron on $f_0$ form a **singlet** with energy $-3J/4$; any other occupation of $f_0$ costs $\sim J$. At low energy:

1. Site $f_0$ is frozen into the singlet; the remaining electrons live on the chain $f_1, f_2,\dots$ and cannot hop onto $f_0$ (that would break the singlet).
2. A chain with its first site removed has the scattering phase shift $\delta = \pi/2$ at the Fermi level (Problem 08.6).
3. The impurity spin has disappeared from the low-energy spectrum: the susceptibility is finite, $\chi(0)\sim1/T_K$.

The $T = 0$ fixed point is therefore a **Fermi liquid** of conduction electrons with a phase shift $\delta = \pi/2$ — the unitary limit — and no free spin. Virtual excitations of the singlet ($\sim t_0^2/J$) generate *irrelevant* operators at this fixed point: a residual interaction between quasiparticles at the impurity site, of order $1/T_K$.

### 08.8.2 Nozières' phenomenology

Expand the phase shift of a quasiparticle of energy $\varepsilon$ and spin $\sigma$ in its energy and in the occupation changes of the others [Nozières 1974]:

$$
\delta_\sigma(\varepsilon) = \delta_0 + \alpha\,\varepsilon - \phi\sum_{\varepsilon'}\delta n_{\varepsilon',-\sigma}+\dots,\qquad\delta_0 = \frac\pi2 .
\tag{08.26}
$$

Two parameters $\alpha,\phi$, both $\propto 1/T_K$. **Nozières' argument** fixes their ratio: the Kondo resonance is tied to the Fermi level. If the chemical potential is shifted by $\delta\mu$ and all states up to the new Fermi level are filled, nothing physical changes for the impurity, so the phase shift at the new Fermi level must be unchanged:

$$
\alpha\,\delta\mu - \phi\,\rho\,\delta\mu = 0\ \Rightarrow\ \alpha = \phi\rho .
\tag{08.27}
$$

**Specific heat.** The impurity adds $\delta\rho_{imp}(\varepsilon) = \frac1\pi\frac{d\delta_\sigma}{d\varepsilon} = \alpha/\pi$ states per spin (the Friedel/Krein formula), so $\gamma_{imp} = \frac{\pi^2}{3}\cdot2\cdot\frac{\alpha}{\pi}$.

**Susceptibility.** In a field the spin-$\sigma$ Fermi level moves by $\sigma h$ ($\sigma = \pm1$) and the $-\sigma$ electrons change their number by $-\sigma\rho h$. Then

$$
\delta_\sigma = \delta_0 + \alpha\sigma h + \phi\rho\,\sigma h = \delta_0 + 2\alpha\,\sigma h ,
$$

and the impurity magnetisation $m_{imp} = (\delta_\uparrow - \delta_\downarrow)/\pi = 4\alpha h/\pi$. Without the $\phi$ term it would be $2\alpha h/\pi$. Relative to a non-interacting resonant level (whose $\chi/\gamma$ ratio defines the normalisation), the **Wilson ratio** is

$$
R_W = \frac{\chi_{imp}/\chi_{0}}{\gamma_{imp}/\gamma_{0}} = \frac{\alpha + \phi\rho}{\alpha} = 2 .
\tag{08.28}
$$

$R_W = 2$ is exact for the spin-1/2 Kondo model (it was first obtained numerically by Wilson). It is the fingerprint of the residual interaction: charge fluctuations are frozen ($\chi_c = 0$) while spin fluctuations are enhanced.

**Low-temperature forms** (universal, with $T_K$ defined by the coefficient): resistivity $\rho(T) = \rho_u[1 - (\pi T/T_K)^2 c + \dots]$ with $\rho_u$ the unitary value; impurity spectral function $A_d(\omega)\simeq A_d(0)[1 - c'(\omega/T_K)^2]$; $\chi_{imp}(T) = \chi_{imp}(0)[1 - c''(T/T_K)^2]$. The $T^2$ and $\omega^2$ laws are those of a Fermi liquid ([Chapter 5](ch05-fermi-liquid.md)) with an energy scale $T_K$ instead of $E_F$ — the prototype of the heavy Fermi liquid of [Chapter 27](ch27-heavy-fermions.md).

---

## 08.9 The Kondo resonance and the Friedel sum rule

### 08.9.1 Langreth's theorem

For the interacting model the impurity Green's function is $G_d = [\omega - \varepsilon_d - \Delta(\omega) - \Sigma(\omega)]^{-1}$. At $T = 0$ a Fermi liquid has $\mathrm{Im}\,\Sigma(0) = 0$ and $\mathrm{Im}\,\Sigma(\omega)\propto\omega^2$. The Friedel sum rule, proved to all orders using the Luttinger-Ward functional [Langreth 1966], states

$$
n_{d\sigma} = \frac{\delta_\sigma}{\pi},\qquad
\delta_\sigma = \frac\pi2 - \arctan\frac{\varepsilon_d + \mathrm{Re}\,\Sigma(0)}{\Delta},
\tag{08.29}
$$

and therefore, exactly as in Eq. (08.7),

$$
A_d(0) = \frac{\sin^2(\pi n_{d\sigma})}{\pi\Delta}.
\tag{08.30}
$$

At particle-hole symmetry $n_{d\sigma} = 1/2$, so $A_d(0) = 1/(\pi\Delta)$ **independent of $U$**. The interaction cannot change the height of the spectral function at the Fermi level; it can only narrow the peak.

### 08.9.2 The three-peak spectral function

Combine Eq. (08.30) with the atomic limit. For $U\gg\pi\Delta$:

* two **Hubbard satellites** of weight $\approx 1/2$ each, at $\varepsilon_d$ and $\varepsilon_d + U$, of width $\sim 2\Delta$;
* a narrow **Kondo (Abrikosov-Suhl) resonance** at $\omega = 0$, of height $1/(\pi\Delta)$ and width $\sim T_K$, hence weight $Z\sim\pi\times\text{height}\times\text{width}\sim T_K/\Delta\ll1$.

The weight $Z$ is the quasiparticle residue, $Z = [1 - \partial_\omega\mathrm{Re}\Sigma(0)]^{-1}$, and the resonance is $A_d(\omega)\approx\frac{Z}{\pi}\frac{Z\Delta}{\omega^2 + (Z\Delta)^2}$ near $\omega = 0$: a Lorentzian of width $\tilde\Delta = Z\Delta\sim T_K$ and height $1/(\pi\Delta)$. This is the same three-peak structure DMFT finds for the Hubbard model near the Mott transition ([Chapter 14](ch14-dmft.md)).

### 08.9.3 What a small exact diagonalisation can and cannot show

Lab 08 diagonalises the Anderson model with nine bath levels ("star" geometry) and computes $A_d(\omega)$ with the Lanczos continued fraction (broadening $\eta = 0.04D$, $\Delta = 0.1D$).

![ED spectra of the Anderson model](../figures/ch08/anderson_ed_spectra.png)

*Figure 08.3 — Impurity spectral function from ED for a linear (left) and logarithmic (right) discretisation of the band into nine levels. Dotted lines: $\pm U/2$ for $U = 1, 2$. Dashed (left panel): the exact continuum Friedel value $1/(\pi\Delta)$ at $\omega = 0$.*

What the figure shows:

* **Satellites.** For $U = 2D$ two sharp peaks appear near $\pm1.2D$ — the atomic excitations at $\pm U/2$, pushed outwards by level repulsion with the discrete bath (in the continuum they would sit near $\pm U/2$ with width $\sim2\Delta$).
* **A central peak survives** at all $U$ and particle-hole symmetry $A(\omega) = A(-\omega)$ holds to $10^{-6}$.
* **But $A(0)$ is not pinned.** The lab prints $A(0) = 1.368, 1.240, 0.955, 0.472$ for $U = 0, 0.5, 1, 2$ (linear bath) and $1.870, 1.577, 1.029, 0.388$ (logarithmic bath), while the exact continuum value is $1/(\pi\Delta) = 3.18$ for all $U$. Even at $U = 0$ the finite bath splits the resonance into two peaks near $\pm0.07D$ (the impurity level hybridises with the bath level at $\omega = 0$).

The reason is simple: the Kondo resonance has width $T_K$, and the nine-level bath has level spacing $\sim0.1$-$0.2D$ near the Fermi level. As soon as $T_K$ is smaller than the level spacing, a finite cluster cannot represent the resonance. With $\Delta = 0.1$ and $U = 2$, Eq. (08.25) gives $T_K\sim10^{-3}D$, two orders of magnitude below the lowest bath energy. The logarithmic bath helps (its levels at $\pm0.094D$ are closer to $E_F$), and the lab's U = 0 check confirms that the Lanczos Green's function equals the exact resonant-level Green's function of the discrete bath to $10^{-8}$ — the method is right; the *bath* is too coarse. This is precisely the problem Wilson solved.

!!! warning "Common mistake"
    Reading a small-bath ED or a coarse DMFT-ED spectrum as evidence that "$A(0)$ is suppressed by correlations" in a metallic impurity problem. If the system is a Fermi liquid with particle-hole symmetry, Eq. (08.30) fixes $A(0)$; a lower value is a discretisation or broadening artefact.

---

## 08.10 The numerical renormalisation group: the idea

Wilson's NRG [Wilson 1975; Krishna-murthy, Wilkins and Wilson 1980] is the method that solves the Kondo and Anderson models non-perturbatively at all temperatures. Its three steps are worth understanding in detail, because the same logic (energy-scale separation, a chain geometry, iterative truncation) reappears in DMRG ([Chapter 12](ch12-dmrg-tensor-networks.md)) and in impurity solvers for DMFT.

### 08.10.1 Logarithmic discretisation

The Kondo logarithm, Eq. (08.18), gets equal contributions from every energy *decade*. Divide the band into intervals

$$
\pm\left[\Lambda^{-(n+1)}D,\ \Lambda^{-n}D\right],\qquad n = 0,1,2,\dots,\qquad \Lambda>1 ,
\tag{08.31}
$$

and in each interval keep only the one combination of conduction states that couples to the impurity (the interval average); the other combinations decouple from the impurity at this level and their neglect is the only approximation, controlled by $\Lambda\to1$. The resulting "star" Hamiltonian has levels $\pm\xi_n$ with $\xi_n = \frac12(1 + \Lambda^{-1})\Lambda^{-n}D$ for a flat band (the centre of each interval) and hybridisations $\gamma_n^2\propto$ interval width.

### 08.10.2 The Wilson chain

The impurity couples to one normalised combination $f_0 = \sum_n\gamma_na_n/(\sum_n\gamma_n^2)^{1/2}$. Apply the Lanczos algorithm ([Chapter 10](ch10-exact-diagonalisation.md)) to the one-body star Hamiltonian starting from $f_0$: it generates an orthonormal basis $f_0, f_1, \dots$ in which the bath is a semi-infinite tight-binding chain,

$$
H_{bath} = \sum_{n\ge0}\sum_\sigma\left[\epsilon_nf^\dagger_{n\sigma}f_{n\sigma} + t_n\left(f^\dagger_{n\sigma}f_{n+1,\sigma} + \text{h.c.}\right)\right],
\tag{08.32}
$$

with $\epsilon_n = 0$ for a particle-hole symmetric band. For a flat band the hoppings are known in closed form,

$$
t_n = D\,\frac{(1 + \Lambda^{-1})(1 - \Lambda^{-n-1})}{2\sqrt{1 - \Lambda^{-2n-1}}\sqrt{1 - \Lambda^{-2n-3}}}\,\Lambda^{-n/2}
\ \xrightarrow{n\gg1}\ \frac{1 + \Lambda^{-1}}{2}\,D\,\Lambda^{-n/2}.
\tag{08.33}
$$

The impurity couples only to $f_0$, with $V_{eff}^2 = \sum_{\mathbf k}\vert V_{\mathbf k}\vert^2 = 2D\Delta/\pi$.

![Wilson chain](../figures/ch08/wilson_chain.png)

*Figure 08.4 — Left: Wilson-chain hoppings from Lanczos tridiagonalisation of the logarithmic star ($\Lambda = 2$, dots) and Eq. (08.33) (line). Right: rescaled lowest single-particle levels of a resonant level ($U = 0$, $\Delta = 0.01D$) on the chain, versus chain length $N$; solid/dashed for even/odd $N$. The dotted line marks $N^*$.*

Lab 08 performs the Lanczos mapping with full re-orthogonalisation and finds $t_0,\dots,t_5 = 0.56695, 0.43201, 0.33469, 0.24981, 0.18186, 0.13055$ (in units of $D$), agreeing with Eq. (08.33) to better than $10^{-6}$ for the first 30 sites, and $t_n\Lambda^{n/2} = 0.749634, 0.750000, 0.750000$ at $n = 10, 20, 30$, against $(1 + \Lambda^{-1})/2 = 0.75$.

### 08.10.3 Iterative diagonalisation

Because $t_n\propto\Lambda^{-n/2}$, site $n + 1$ is a *small* perturbation on the spectrum of sites $0..n$. Define the rescaled chain Hamiltonians

$$
H_N = \Lambda^{(N-1)/2}\left[H_{imp} + V_{eff}\sum_\sigma(d^\dagger_\sigma f_{0\sigma} + \text{h.c.}) + \sum_{n=0}^{N-1}t_n\sum_\sigma(f^\dagger_{n\sigma}f_{n+1,\sigma} + \text{h.c.})\right],
$$

so that the lowest levels of $H_N$ are $O(1)$. The recursion is

$$
H_{N+1} = \sqrt\Lambda\,H_N + \Lambda^{N/2}t_N\sum_\sigma\left(f^\dagger_{N\sigma}f_{N+1,\sigma} + \text{h.c.}\right).
\tag{08.34}
$$

At each step: (i) build $H_{N+1}$ in the product basis of the kept eigenstates of $H_N$ and the four states of site $N+1$; (ii) diagonalise, block by block in the conserved quantum numbers $(Q, S, S_z)$; (iii) keep the lowest $M_K$ states (typically $10^3$ for one channel) and discard the rest. The truncation is justified because high-energy states of $H_N$ hybridise with the new site only through a coupling smaller by $\Lambda^{-1/2}$. Physical quantities at temperature $T_N\sim\Lambda^{-(N-1)/2}D$ are computed from the spectrum at step $N$.

### 08.10.4 Fixed points and the flow

Plot the lowest rescaled levels of $H_N$ against $N$. Where they stop changing, the system sits near a **fixed point** of the RG transformation $H_N\to H_{N+2}$ (two steps, because even and odd chains differ). For the Anderson model one sees, from high to low temperature,

1. the **free-orbital** fixed point ($T\gg U,\Delta$: impurity decoupled, all four states equivalent),
2. the **local-moment** fixed point ($T_K\ll T\ll U$: a free spin-1/2 weakly coupled to the chain, with $J$ slowly growing — this is where poor man's scaling lives),
3. the **strong-coupling** fixed point ($T\ll T_K$: $f_0$ locked into a singlet, spectrum equal to that of a chain with one site removed, phase shift $\pi/2$).

The crossover from 2 to 3 defines $T_K$. Its location in $N$ is $N_K\approx 2\ln(D/T_K)/\ln\Lambda$.

**The $U = 0$ flow in Lab 08.** A resonant level has no local-moment regime, but it shows the crossover from the free-orbital to the strong-coupling fixed point at the scale $\Delta$, which makes it the cleanest illustration of the method. With $\Delta = 0.01D$ the crossover is at $N^*\approx2\ln[(1 + \Lambda^{-1})D/(2\Delta)]/\ln\Lambda = 12.5$. The lab finds:

* at $N = 3$, rescaled levels $0.521, 1.4948$ versus $0.5093, 1.4903$ for the free chain — the free-orbital fixed point, up to small corrections $\sim\Delta\Lambda^{N/2}$ from the relevant hybridisation;
* at $N = 24, 28, 32$, rescaled levels approaching the spectrum of the chain with $f_0$ removed, $0.4917, 1.4821, 3.0003$, with maximal deviations $0.0687$, $0.0177$, $0.0044$: an irrelevant perturbation dying off as $\Lambda^{-N/2}/\Delta$.

In the full interacting NRG the same picture holds, with $T_K$ replacing $\Delta$ and a local-moment plateau in between.

!!! note "Modern NRG"
    Production NRG adds $z$-averaging over interleaved discretisations, the full-density-matrix construction of spectral functions, and corrections to the $\Lambda$-dependent normalisation of the hybridisation. Multi-orbital problems (three or more channels) become expensive because $M_K$ must grow exponentially with the number of channels; this is why CT-QMC dominates multi-orbital DMFT. The standard review is Bulla, Costi and Pruschke (2008). The exact Bethe-ansatz solutions [Andrei, Furuya and Lowenstein 1983; Tsvelick and Wiegmann 1983] give thermodynamics in closed form and confirm the NRG results (including $R_W = 2$).

---

## 08.11 Two impurities: RKKY versus Kondo

### 08.11.1 The RKKY interaction

Take two impurity spins at $\mathbf R_1$ and $\mathbf R_2$, $H' = J\,\mathbf S_1\cdot\mathbf s(\mathbf R_1) + J\,\mathbf S_2\cdot\mathbf s(\mathbf R_2)$. Treat $\mathbf S_1$ as a local magnetic field acting on the conduction electrons: $J\mathbf S_1\cdot\mathbf s = -\mathbf h\cdot\mathbf s$ with $\mathbf h = -J\mathbf S_1$. Linear response gives a spin polarisation at $\mathbf R_2$,

$$
\langle\mathbf s(\mathbf R_2)\rangle = \chi_s(\mathbf R)\,\mathbf h = -J\chi_s(\mathbf R)\,\mathbf S_1,\qquad\mathbf R = \mathbf R_2 - \mathbf R_1,
$$

where $\chi_s$ is the static non-local spin susceptibility of $\mathbf s = \frac12\psi^\dagger\boldsymbol\sigma\psi$. Spin 2 feels this polarisation through its own coupling, so to second order in $J$

$$
H_{RKKY} = J_{RKKY}(\mathbf R)\,\mathbf S_1\cdot\mathbf S_2,\qquad
J_{RKKY}(\mathbf R) = -J^2\chi_s(\mathbf R) = -\frac{J^2}{2}\chi_0(\mathbf R),
\tag{08.35}
$$

with $\chi_0(\mathbf R) = \frac1N\sum_{\mathbf q}e^{i\mathbf q\cdot\mathbf R}\chi_0(\mathbf q)$ the Fourier transform of the Lindhard function per spin ([Chapter 4](ch04-linear-response.md)); the factor $1/2$ is $\frac14\times2$ spin species. This is the Ruderman-Kittel-Kasuya-Yosida interaction [Ruderman and Kittel 1954; Kasuya 1956; Yosida 1957]. For free electrons in three dimensions, the $2k_F$ singularity of $\chi_0(\mathbf q)$ produces Friedel oscillations,

$$
J_{RKKY}(R)\propto J^2\rho\,F(2k_FR),\qquad F(x) = \frac{x\cos x - \sin x}{x^4},
\tag{08.36}
$$

with a positive proportionality constant: ferromagnetic at short distance ($F\approx-1/(3x)<0$), oscillating with period $\pi/k_F$ and decaying as $R^{-3}$. In two dimensions the long-distance form is $\propto\sin(2k_FR)/R^2$. On a lattice, nesting and van Hove singularities reshape $\chi_0(\mathbf R)$ strongly; on kagome the sublattice structure of the Bloch states makes $J_{RKKY}$ depend on which sublattices the two spins couple to ([Chapter 29](ch29-kagome-metals.md)).

### 08.11.2 Competition of scales

The RKKY energy is $T_{RKKY}\sim\rho J^2 = g^2/\rho = 2Dg^2$; the Kondo energy is $T_K\sim De^{-1/g}$. For small $g$, $g^2\gg e^{-1/g}$: magnetic coupling wins and the two spins lock into a ferro- or antiferromagnetic pair before either is screened. For larger $g$ Kondo screening wins and each spin forms its own singlet. The crossing defines the **Doniach** criterion [Doniach 1977]; with the schematic choice $T_{RKKY} = Dg^2$, Lab 08 finds the crossing at $g_c = 0.285$ (Fig. 08.2, right). The number is not meaningful by itself — prefactors are model dependent — but the structure is: a power law against an essential singularity always crosses.

For the two-impurity Kondo model the competition is resolved in detail by NRG: with particle-hole symmetry there is an unstable fixed point (a quantum critical point) at $J_{RKKY}$ of order a few $T_K$ separating a "local singlet" phase from a "Kondo-screened" phase [Jones, Varma and Wilkins 1988]; generic perturbations that break the symmetry turn it into a crossover. For a dense lattice of moments (the Kondo lattice) the same competition produces the Doniach phase diagram of heavy fermions, with a magnetic quantum critical point between an RKKY-ordered metal and a heavy Fermi liquid (CeCu$_{6-x}$Au$_x$, YbRh$_2$Si$_2$, CeCoIn$_5$) — the subject of [Chapter 27](ch27-heavy-fermions.md).

---

## 08.12 Magnetic adatoms and STM: Fano lineshapes, and kagome surfaces

### 08.12.1 Tunnelling into an impurity

A scanning tunnelling microscope measures, at low temperature and for a featureless tip, $dI/dV(V)\propto\rho_\psi(eV)$, the LDOS of the combination of sample states the tip couples to. Above an adatom the tip couples both to the adatom orbital ($t_d$) and directly to the substrate conduction states at the same point ($t_c$):

$$
\psi = t_c\,c_0 + t_d\,d,\qquad c_0 = \psi(\mathbf R = 0).
$$

The STM signal is $\rho_\psi = -\frac1\pi\mathrm{Im}[t_c^2G_{cc} + 2t_ct_dG_{cd} + t_d^2G_{dd}]$ — the two tunnelling paths **interfere**. This is the origin of the asymmetric lineshapes first seen for Co on Au(111) [Madhavan *et al.* 1998] and Ce on Ag(111) [Li *et al.* 1998].

### 08.12.2 Derivation of the Fano formula

Use the resonant level in the wide-band limit: local conduction Green's function $g_0 = -i\pi\rho$, and, from the equations of motion of Section 08.2,

$$
G_{dd} = \frac{1}{\omega - \varepsilon_d + i\Delta},\qquad G_{cd} = g_0VG_{dd},\qquad G_{cc} = g_0 + g_0VG_{dd}Vg_0 .
$$

Let $\epsilon = (\omega - \varepsilon_d)/\Delta$, so $G_{dd} = (\epsilon - i)/[\Delta(1 + \epsilon^2)]$. Term by term:

1. $-\frac1\pi\mathrm{Im}\,t_d^2G_{dd} = \frac{t_d^2}{\pi\Delta}\frac{1}{1 + \epsilon^2}$.
2. $G_{cd} = -i\pi\rho V\frac{\epsilon - i}{\Delta(1+\epsilon^2)} = \pi\rho V\frac{-1 - i\epsilon}{\Delta(1+\epsilon^2)}$, so $-\frac1\pi\mathrm{Im}\,2t_ct_dG_{cd} = \frac{2t_ct_d\rho V}{\Delta}\frac{\epsilon}{1+\epsilon^2}$.
3. $g_0VG_{dd}Vg_0 = -\pi^2\rho^2V^2G_{dd} = -\pi\rho\Delta G_{dd} = -\pi\rho\frac{\epsilon - i}{1 + \epsilon^2}$ (using $\pi\rho V^2 = \Delta$). Then $\mathrm{Im}\,G_{cc} = -\pi\rho + \frac{\pi\rho}{1+\epsilon^2} = -\pi\rho\frac{\epsilon^2}{1+\epsilon^2}$, and $-\frac1\pi\mathrm{Im}\,t_c^2G_{cc} = t_c^2\rho\frac{\epsilon^2}{1+\epsilon^2}$.

Factor out $t_c^2\rho$ and define

$$
q = \frac{t_d}{\pi\rho V t_c}.
$$

Since $\frac{2t_ct_d\rho V}{\Delta} = t_c^2\rho\cdot2q$ and $\frac{t_d^2}{\pi\Delta} = t_c^2\rho\,q^2$,

$$
\boxed{\;\rho_\psi(\omega) = t_c^2\rho\,\frac{(\epsilon + q)^2}{1 + \epsilon^2},\qquad\epsilon = \frac{\omega - \varepsilon_d}{\Delta},\qquad q = \frac{t_d}{\pi\rho Vt_c}.\;}
\tag{08.37}
$$

This is Fano's lineshape [Fano 1961]. $q\to\infty$: a Lorentzian peak (tip talks only to the adatom). $q = 0$: a symmetric dip, an *antiresonance* (tip talks only to the substrate, which is depleted at the resonance by scattering). $q\sim1$: the characteristic asymmetric "wiggle". For the Kondo resonance the same algebra applies near $\omega = 0$ with $\varepsilon_d\to\varepsilon_K$ (a small offset from $E_F$) and $\Delta\to\Gamma_K\sim T_K$, and with $q$ modified by the real part of $g_0$ and by the quasiparticle weight [Újsághy *et al.* 2000]. Experiments fit Eq. (08.37) plus a background and quote $\Gamma_K$ (or $T_K$ derived from it) and $q$; the temperature dependence of the fitted width, which must saturate at $\sim T_K$ for $T\ll T_K$, distinguishes a Kondo resonance from a bare $d$ level.

Lab 08 evaluates $\rho_\psi$ from the Green's functions and fits Eq. (08.37): for $t_d/t_c = 0, 0.05, 0.1, 0.2, 0.5$ (with $\rho = 0.5$, $\Delta = 0.05$) the fitted $q = 0.0000, 0.1784, 0.3568, 0.7136, 1.7841$ equals $t_d/(\pi\rho Vt_c)$ and the fitted width equals $\Delta = 0.0500$ to $10^{-6}$.

![Fano lineshapes and kagome adatoms](../figures/ch08/fano_kagome.png)

*Figure 08.5 — Left: Fano lineshapes, Eq. (08.37). Middle: LDOS of the orbital an adatom couples to on a kagome lattice ($H = -t\sum c^\dagger c$, $t>0$; flat band at $+2t$, van Hove points at $0$ and $-2t$, Dirac point at $-t$), for a top-site adatom (couples to one A site) and a hexagon-hollow adatom (symmetric combination of the six surrounding sites); broadening $0.03t$. Right: one-loop $T_K = D_0e^{-1/\rho J}$ with $\rho J = 8V^2\rho_{orb}(\mu)/U$ ($V = 0.6t$, $U = 4t$, $D_0 = 3t$) as a function of the Fermi level.*

### 08.12.3 Kagome surfaces: the adsorption site selects the bath

On a kagome substrate the hybridisation function $\Delta(\omega) = \pi V^2\rho_\phi(\omega)$ depends on the orbital $\phi$ the adatom couples to. Two simple cases (Lab 08, part 5):

* **Top site.** $\phi$ = one kagome site. By the threefold symmetry every band has weight $1/3$ on each sublattice, so the adatom sees the full kagome DOS divided by three: the lab finds flat-band weight $0.333321$ (exactly $1/3$ up to the $k$-grid).
* **Hexagon hollow.** $\phi = \frac{1}{\sqrt6}\sum_{j\in\text{hexagon}}c_j$. The flat band of kagome is built from localised hexagon states with *alternating* signs around the hexagon; the symmetric combination is orthogonal to the alternating state of its own hexagon and overlaps only with those of the neighbouring hexagons. The lab finds a flat-band weight of only $0.1280$ (cross-checked by a $12\times12$ real-space cluster, $0.1280$).

The van Hove points are sublattice-selective as well. In the convention used here ($t>0$), the eigenvector at each M point of the upper van Hove energy $E = 0$ lives on a single sublattice ("sublattice-pure"), while at the lower van Hove energy $E = -2t$ it is shared by two sublattices ("sublattice-mixed"). The hollow orbital, which picks up the symmetric combination of all six sites, therefore sees the two van Hove points very differently. Lab 08 prints the LDOS (per spin, broadened) and the one-loop Kondo scale:

| Fermi level | $\rho_{top}$ | $\rho_{hollow}$ | $T_K/t$ (top) | $T_K/t$ (hollow) |
|---|---|---|---|---|
| $\mu = -2t$ (lower vHs) | 0.248 | 0.104 | $1.1\times10^{-2}$ | $4.5\times10^{-6}$ |
| $\mu = -t$ (Dirac point) | 0.011 | 0.004 | $\sim10^{-54}$ | $\sim10^{-166}$ |
| $\mu = 0$ (upper vHs) | 0.248 | 0.300 | $1.1\times10^{-2}$ | $2.9\times10^{-2}$ |

Three lessons.

1. **Site selectivity is exponential.** A factor 2.4 in $\rho_\phi$ at the lower van Hove filling becomes a factor $\sim2500$ in $T_K$.
2. **The Dirac point is a pseudogap Kondo problem.** With $\rho(\omega)\propto\vert\omega\vert$ there is no Kondo screening at weak coupling at all; screening requires $J$ above a critical value and the transition is a quantum critical point [Withoff and Fradkin 1990]. The tiny one-loop numbers in the table only say "unscreened"; the residual LDOS at $\mu = -t$ is the broadening.
3. **The flat band is not a normal bath.** When $\mu$ lies in the flat band, $\rho_\phi(\mu)$ is huge and one-loop scaling predicts a large $T_K$ (right panel), but the flat-band electrons are themselves strongly correlated (and may order ferromagnetically); the impurity problem then has to be solved together with the correlations of the host — the setting of DMFT and of the research project below.

!!! note "Sign conventions for real kagome metals"
    With $H = -t\sum c^\dagger c$ and $t>0$ the flat band sits at the *top* of the kagome manifold. Many papers on AV$_3$Sb$_5$, FeGe, CoSn and Fe$_3$Sn$_2$ use the opposite sign (flat band at the bottom) or include multiple $d$ orbitals; the statements above are about sublattice structure and survive the change of sign, but the energies $\pm2t$ swap. Always check which sublattice character the van Hove point nearest $E_F$ has in a Wannier model of the actual compound ([Chapter 2](ch02-lattices-test-beds.md), [Chapter 29](ch29-kagome-metals.md)).

Other substrates. On noble-metal (111) surfaces the Shockley surface state adds a 2D bath; the quantum mirage experiment, in which the Kondo signature of a Co atom at one focus of an elliptical corral reappeared at the empty focus, showed that the surface state carries the Kondo signal [Manoharan, Lutz and Eigler 2000]. Thin insulating decoupling layers reduce $V$ and $T_K$; ferromagnetic hosts split the resonance; superconducting hosts produce Yu-Shiba-Rusinov states ([Chapter 20](ch20-unconventional-sc.md)). Review: Ternes, Heinrich and Schneider (2009).

---

## 08.13 Worked examples

### Worked example 08.1 — Kondo temperature of a 3d adatom, and its sensitivity

Take $U = 3$ eV, $\Delta = 0.2$ eV, symmetric point. Eq. (08.25):

$$
\frac{\pi U}{8\Delta} = \frac{3\pi}{1.6} = 5.890,\quad \frac{\pi\Delta}{2U} = \frac{0.2\pi}{6} = 0.105,\quad \sqrt{U\Delta/2} = \sqrt{0.3} = 0.548\text{ eV}.
$$

$$
T_K\approx 0.548\,e^{-5.785}\text{ eV} = 0.548\times3.07\times10^{-3}\text{ eV} = 1.68\text{ meV}\approx 20\text{ K}.
$$

Now increase $\Delta$ by 10%, to $0.22$ eV: $\pi U/8\Delta = 5.355$, $\pi\Delta/2U = 0.115$, $\sqrt{0.33} = 0.574$ eV, so $T_K\approx0.574\,e^{-5.240} = 3.0$ meV $\approx35$ K. A 10% change of hybridisation nearly doubles $T_K$. The same coupling in one-loop form with $D_0 = U/2$: $g_0 = 8\Delta/(\pi U) = 0.170$, $T_K = 1.5\,e^{-1/0.170}$ eV $= 4.2$ meV $\approx 48$ K — a factor 2.4 above Haldane's value, which is the size of the "prefactor ambiguity" between definitions. Exponents are reliable; prefactors are not.

### Worked example 08.2 — Which tunnelling path dominates?

A measured Fano fit gives $q = 0.7$ and $\Gamma_K = 5$ meV. From Eq. (08.37), $t_d/t_c = \pi\rho Vq$; with $\Delta = \pi\rho V^2$ this is $t_d/t_c = q\sqrt{\pi\rho\Delta}$. For $\rho\approx0.2$ eV$^{-1}$ (an order-of-magnitude s-p metal LDOS per spin per atom) and $\Delta\approx0.2$ eV, $\sqrt{\pi\rho\Delta} = \sqrt{0.126} = 0.35$, so $t_d/t_c\approx0.25$: the tip couples more strongly to the substrate than to the localised $d$ orbital, as expected for a compact $3d$ orbital buried under the tip apex's s-wave. The value of $q$ alone cannot give $T_K$; the *width* does.

---

## Lab 08 — Anderson impurity, scaling, Wilson chains and Fano lineshapes

Run from the repository root:

```bash
OMP_NUM_THREADS=1 python3 code/labs/ch08_anderson_kondo.py
```

It runs in about 12-25 s on one core and prints 41 "check passed" lines. It writes five figures into `docs/figures/ch08/`.

**Part 1 — ED of the Anderson model** (`anderson_ed_spectra.png`, Fig. 08.3). The impurity plus nine bath levels (linear or logarithmic windows of a flat band) are diagonalised in the half-filled sector with a vectorised Fock builder, and $A_d(\omega)$ is obtained from the Lanczos continued fraction of `scslib.greens.lanczos_green`. Checks: the window widths sum to $2D$; at $U = 0$ the Lanczos Green's function equals the exact resonant-level Green's function of the discrete bath to $10^{-8}$; $A(\omega) = A(-\omega)$; the double occupancy is $1/4$ at $U = 0$ and decreases monotonically. Printed: $\langle n_\uparrow n_\downarrow\rangle = 0.2500, 0.1424, 0.0779, 0.0294$ (linear) and $0.2500, 0.1355, 0.0707, 0.0257$ (log) for $U = 0, 0.5, 1, 2$.

**Part 2 — Anderson HF** (`anderson_hf.png`, Fig. 08.1): phase boundary and symmetric-point moment; checks $U_c = \pi\Delta$ to $10^{-8}$ and the onset of $m$ (numbers in Section 08.4).

**Part 3 — Poor man's scaling** (`kondo_scaling.png`, Fig. 08.2): the invariant $g_z^2 - g_\perp^2$; one- and two-loop $T_K$ against the closed forms (agreement to $10^{-6}$); the $\sqrt{g_0}$ prefactor; Haldane's formula; the Doniach crossing (numbers in Sections 08.7 and 08.11).

**Part 4 — Wilson chain** (`wilson_chain.png`, Fig. 08.4): Lanczos mapping checked against Eq. (08.33); resonant-level flow between the two fixed points (Section 08.10).

**Part 5 — Fano and kagome** (`fano_kagome.png`, Fig. 08.5): Fano fit recovering $q = t_d/(\pi\rho Vt_c)$; top and hollow orbital LDOS on kagome with a real-space cross-check; the $T_K(\mu)$ table of Section 08.12.3.

**What to look for.** (i) In Fig. 08.3, the central peak is too low and split even at $U = 0$: the bath is too coarse for the scale $T_K$ — compare the log and linear baths. (ii) In Fig. 08.2, all antiferromagnetic trajectories bend onto the diagonal. (iii) In Fig. 08.4, even and odd $N$ flow to *different* fixed spectra; one always compares $N$ with $N+2$. (iv) In Fig. 08.5, the hollow-site $T_K$ is far below the top-site one at the lower van Hove filling and above it at the upper one.

!!! tip "Try this"
    1. **Better baths.** In part 1 replace `bath_log(4)` by `bath_log(5)` (11 bath levels, 12 sites; the half-filled sector has $924^2\approx8.5\times10^5$ states, so run only $U = 0$ and $U = 1$ and expect a few minutes). Does $A(0)$ move towards $1/(\pi\Delta)$, and does the $U = 0$ splitting of the central peak shrink?
    2. **Ferromagnetic Kondo.** In part 3 start a trajectory at $(g_z, g_\perp) = (-0.2, 0.1)$ and integrate far: confirm that $g_\perp\to0$ and $g_z\to-\sqrt{0.03}$.
    3. **Your own substrate.** In part 5 replace the kagome lattice by `lattices.honeycomb()` (graphene) and compute $\rho_\phi(\omega)$ for top and hollow adatoms. The hollow site of graphene couples to a symmetric combination of six sites that is orthogonal to the Dirac states at K — check that $\rho_{hollow}(\omega)\propto\vert\omega\vert^3$ near the Dirac point (the coupling vanishes linearly at K), while $\rho_{top}\propto\vert\omega\vert$.

---

## Quiz

**Q1 (single answer).** The hybridisation function $\Delta(\omega) = \pi\sum_{\mathbf k}\vert V_{\mathbf k}\vert^2\delta(\omega - \varepsilon_{\mathbf k})$ of an adatom on a substrate is

- **A.** the total DOS of the substrate times $\pi V^2$
- **B.** $\pi V^2$ times the LDOS of the substrate orbital the adatom couples to
- **C.** the adatom spectral function
- **D.** independent of the adsorption site

??? success "Answer and line-by-line reasoning"
    **B.**

    1. With $V_{\mathbf k} = V\phi(\mathbf k)/\sqrt N$, $\sum_{\mathbf k}\vert V_{\mathbf k}\vert^2\delta(\omega - \varepsilon_{\mathbf k}) = V^2\rho_\phi(\omega)$, the LDOS of orbital $\phi$.
    2. A is only true if $\phi$ has equal weight on all bands (e.g. a one-band lattice with one site per cell).
    3. C confuses the bath with the impurity: $A_d$ is computed *from* $\Delta$.
    4. D is false: Lab 08 finds flat-band weight $1/3$ for a top site and $0.128$ for a hollow site on kagome.

**Q2 (multiple answers).** In Anderson's Hartree-Fock theory at the particle-hole symmetric point:

- **A.** A moment appears for $U>\pi\Delta$.
- **B.** The moment appears discontinuously.
- **C.** The predicted moment is static and breaks SU(2) symmetry.
- **D.** The exact ground state of the impurity model is magnetic for $U>\pi\Delta$.

??? success "Answer and line-by-line reasoning"
    **A and C.**

    1. A: $U\rho_d(0) = 1$ with $\rho_d(0) = 1/(\pi\Delta)$ gives $U_c = \pi\Delta$.
    2. B is false: the linearised equation shows a continuous onset ($m\propto\sqrt{U - U_c}$ near threshold), as in Fig. 08.1.
    3. C is true: that is what mean-field theory does.
    4. D is false: the exact ground state is a Kondo singlet for every $U$; a zero-dimensional system cannot break a continuous symmetry.

**Q3 (single answer).** At the symmetric point the Schrieffer-Wolff coupling is $J = 8V^2/U$. If $V$ is doubled, $T_K$ (with $D_0$ fixed):

- **A.** doubles
- **B.** quadruples
- **C.** changes by the factor $e^{3/(4\rho J)}$ with $\rho J$ the original coupling
- **D.** is unchanged

??? success "Answer and line-by-line reasoning"
    **C.**

    1. $J\to4J$, so $1/(\rho J)\to1/(4\rho J)$.
    2. $T_K = D_0e^{-1/\rho J}$ becomes $D_0e^{-1/(4\rho J)}$.
    3. The ratio is $e^{1/\rho J - 1/(4\rho J)} = e^{3/(4\rho J)}$ — an exponentially large factor, not a power.

**Q4 (single answer).** Why does a potential scatterer not produce a $\ln T$ term in the resistivity at second order, while a quantum spin does?

- **A.** Potential scattering is first order only.
- **B.** For potential scattering the particle and hole channels combine to remove the Fermi factors; for a spin they enter with the commutator $[S^a,S^b]$ multiplied by $1 - 2f$.
- **C.** Spin scattering has a larger matrix element.
- **D.** The log comes from the density of states.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $(1 - f)S^aS^b + fS^bS^a = \frac12\{S^a,S^b\} + \frac12(1 - 2f)[S^a,S^b]$.
    2. For commuting operators (potential scattering) only the first term exists and has no Fermi factor; $\sum_{\mathbf q}1/(\varepsilon - \varepsilon_{\mathbf q})$ is smooth at $\varepsilon = 0$.
    3. The commutator term carries $1 - 2f_{\mathbf q} = \mathrm{sgn}(\varepsilon_{\mathbf q})$, which makes the sum $-2\rho\ln(D/\vert\varepsilon\vert)$.

**Q5 (multiple answers).** Which statements about the one-loop flow $dg_z/d\ell = g_\perp^2$, $dg_\perp/d\ell = g_zg_\perp$ are correct?

- **A.** $g_z^2 - g_\perp^2$ is invariant.
- **B.** For $g_z<-\vert g_\perp\vert$ the spin-flip coupling scales to zero.
- **C.** For antiferromagnetic couplings the flow approaches the isotropic line.
- **D.** $T_K$ is analytic in $g$ at $g = 0$.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: $\frac{d}{d\ell}(g_z^2 - g_\perp^2) = 2g_zg_\perp^2 - 2g_\perp^2g_z = 0$.
    2. B: on the ferromagnetic side the hyperbolae end on the $g_\perp = 0$ axis.
    3. C: as both grow, $g_z^2 - g_\perp^2 = C$ fixed means $g_z/g_\perp\to1$.
    4. D is false: $e^{-1/g}$ has an essential singularity.

**Q6 (single answer).** The Wilson ratio $R_W = 2$ of the Kondo model reflects:

- **A.** two spin species
- **B.** the residual quasiparticle interaction at the strong-coupling fixed point, constrained by the pinning of the resonance to the Fermi level
- **C.** the factor $2$ in $J = 2V^2[\dots]$
- **D.** particle-hole symmetry only

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Without the $\phi$ term in Eq. (08.26), $\chi$ and $\gamma$ would both be set by $\alpha$ and $R_W = 1$.
    2. Nozières' condition $\alpha = \phi\rho$ doubles the spin response: $R_W = (\alpha + \phi\rho)/\alpha = 2$.
    3. It holds away from particle-hole symmetry too (in the Kondo limit), so D is not the reason.

**Q7 (single answer).** In a symmetric Anderson model with $U = 10\pi\Delta$, the $T = 0$ spectral function at $\omega = 0$ is

- **A.** $\approx0$ because the moment is formed
- **B.** $1/(\pi\Delta)$
- **C.** $1/(\pi\Delta)\times T_K/\Delta$
- **D.** $1/(\pi U)$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Friedel sum rule, Eq. (08.30), with $n_{d\sigma} = 1/2$: $A_d(0) = \sin^2(\pi/2)/(\pi\Delta)$.
    2. The interaction narrows the resonance to width $\sim T_K$ (weight $\sim T_K/\Delta$, option C confuses weight and height) but cannot change its height.

**Q8 (multiple answers).** Wilson's chain mapping:

- **A.** relies on the logarithmic discretisation to make $t_n$ decrease as $\Lambda^{-n/2}$
- **B.** is exact for any $\Lambda$ once the discretised star is given
- **C.** makes the impurity couple to every chain site
- **D.** justifies truncating high-energy states because each new site is a perturbation of relative size $\Lambda^{-1/2}$

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A and D: Eq. (08.33) and the recursion (08.34).
    2. B: Lanczos tridiagonalisation of a finite one-body matrix is an exact basis change (the lab reproduces Eq. (08.33) to $10^{-6}$); the approximation is the discretisation itself.
    3. C is false: the impurity couples only to $f_0$, which is the whole point.

**Q9 (single answer).** An STM spectrum on a Kondo adatom is a symmetric *dip* at $E_F$. In Fano language,

- **A.** $q\to\infty$, the tip couples only to the adatom
- **B.** $q\approx0$, the tip couples mainly to the substrate
- **C.** $q = 1$
- **D.** the adatom is not in the Kondo regime

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (08.37) with $q = 0$: $\rho_\psi\propto\epsilon^2/(1 + \epsilon^2)$, a symmetric antiresonance.
    2. $q = t_d/(\pi\rho Vt_c)$ is small when $t_d\ll t_c$.
    3. D does not follow: the lineshape says which path dominates, not whether there is a resonance.

**Q10 (multiple answers).** For two Kondo impurities a distance $R$ apart in a metal:

- **A.** $J_{RKKY}\propto J^2$ while $\ln T_K\propto-1/J$.
- **B.** At weak coupling RKKY always wins.
- **C.** $J_{RKKY}(R)$ oscillates with wavevector $2k_F$ in a free-electron metal.
- **D.** The RKKY interaction is always antiferromagnetic.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: Eqs. (08.35) and (08.23).
    2. B: $g^2\gg e^{-1/g}$ as $g\to0$.
    3. C: Eq. (08.36).
    4. D is false: the sign oscillates, and it is ferromagnetic at short distance in the free-electron form.

**Q11 (single answer).** An adatom on a kagome surface has its Fermi level exactly at the Dirac energy. The single-impurity Kondo problem is then

- **A.** the ordinary Kondo problem with a smaller $T_K$
- **B.** a pseudogap Kondo problem, with screening only above a critical coupling
- **C.** always screened because of the flat band
- **D.** impossible because $\Delta(\omega)$ vanishes everywhere

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Near the Dirac point $\rho_\phi(\omega)\propto\vert\omega\vert$, so $\Delta(\omega)\propto\vert\omega\vert$.
    2. Poor man's scaling with $\rho\to\rho(D)\propto D$ gives $dg/d\ell = -g + g^2$: weak coupling flows to zero; screening needs $g>g_c$ [Withoff and Fradkin 1990].
    3. The flat band is $3t$ away and does not enter the low-energy flow (C); $\Delta(\omega)$ is non-zero away from $\omega = 0$ (D).

---

## Practice problems

### Problem 08.1 — Resonant level and the Friedel sum rule  (difficulty: ★☆☆)

A non-interacting impurity level sits at $\varepsilon_d = -\Delta$ in a wide flat band. Find $n_{d\sigma}$, the phase shift $\delta_\sigma$ and $A_d(0)$, and check Eq. (08.7).

??? success "Solution (line by line)"
    **Step 1.** Eq. (08.6): $n_{d\sigma} = \frac12 - \frac1\pi\arctan(-1) = \frac12 + \frac14 = \frac34$.

    **Step 2.** Phase shift $\delta_\sigma = \frac\pi2 - \arctan(\varepsilon_d/\Delta) = \frac\pi2 + \frac\pi4 = \frac{3\pi}4$, so $\delta_\sigma/\pi = 3/4 = n_{d\sigma}$ ✓.

    **Step 3.** Directly from the Lorentzian, Eq. (08.5):

    $$
    A_d(0) = \frac1\pi\frac{\Delta}{\Delta^2 + \Delta^2} = \frac{1}{2\pi\Delta}.
    $$

    **Step 4.** From Eq. (08.7): $\sin^2(3\pi/4)/(\pi\Delta) = \frac{1}{2\pi\Delta}$ ✓.

    $$
    \boxed{n_{d\sigma} = \tfrac34,\quad\delta_\sigma = \tfrac{3\pi}{4},\quad A_d(0) = \frac{1}{2\pi\Delta}}
    $$

    **Sanity check.** As $\varepsilon_d\to-\infty$, $n\to1$, $\delta\to\pi$, $A(0)\to0$: a deep level is filled and does not scatter at $E_F$.

### Problem 08.2 — The real part of the hybridisation function  (difficulty: ★☆☆)

For a flat band of half-width $D$ derive Eq. (08.4) for $\mathrm{Re}\,\Delta(\omega)$ and estimate the level shift of an impurity level at $\varepsilon_d = -D/2$ to first order in $V^2$.

??? success "Solution (line by line)"
    **Step 1.** $\Delta(\omega + i0^+) = V^2\rho\int_{-D}^{D}\frac{d\varepsilon}{\omega - \varepsilon + i0^+}$. Use $\frac{1}{x + i0^+} = \mathcal P\frac1x - i\pi\delta(x)$.

    **Step 2.** Imaginary part: $-i\pi V^2\rho$ for $\vert\omega\vert<D$, i.e. $-i\Delta$.

    **Step 3.** Principal value:

    $$
    \mathcal P\int_{-D}^{D}\frac{d\varepsilon}{\omega - \varepsilon} = \Big[-\ln\vert\omega - \varepsilon\vert\Big]_{-D}^{D} = \ln\left\vert\frac{D + \omega}{D - \omega}\right\vert .
    $$

    **Step 4.** The renormalised level solves $\omega = \varepsilon_d + \mathrm{Re}\,\Delta(\omega)$; to first order $\delta\varepsilon_d = \mathrm{Re}\,\Delta(\varepsilon_d)$:

    $$
    \delta\varepsilon_d = V^2\rho\ln\frac{D/2}{3D/2} = -V^2\rho\ln3 = -\frac{\ln3}{\pi}\Delta\approx-0.35\,\Delta.
    $$

    $$
    \boxed{\mathrm{Re}\,\Delta(\omega) = \frac{\Delta}{\pi}\ln\left\vert\frac{D+\omega}{D-\omega}\right\vert,\qquad\delta\varepsilon_d(-D/2)\approx-0.35\,\Delta}
    $$

    **Sanity check.** The level is pushed down, away from the larger number of band states above it (level repulsion); $\mathrm{Re}\,\Delta(0) = 0$ for a symmetric band, so the wide-band limit is exact at the Fermi level.

### Problem 08.3 — Anderson's boundary away from particle-hole symmetry  (difficulty: ★★☆)

Show that the HF boundary can be written parametrically and find the range of $x = -\varepsilon_d/U$ in which a moment forms at $U = 2\pi\Delta$.

??? success "Solution (line by line)"
    **Step 1.** Let $E = \varepsilon_d + Un$ be the paramagnetic HF level ($n = n_\uparrow = n_\downarrow$). The criterion (08.11) reads

    $$
    \frac{U}{\pi}\frac{\Delta}{E^2 + \Delta^2} = 1\ \Rightarrow\ E^2 = \frac{U\Delta}{\pi} - \Delta^2 .
    $$

    **Step 2.** Self-consistency: $n = \frac12 - \frac1\pi\arctan(E/\Delta)$, and then $\varepsilon_d = E - Un$, i.e. $x = n - E/U$.

    **Step 3.** At $U = 2\pi\Delta$: $E^2 = 2\Delta^2 - \Delta^2 = \Delta^2$, so $E = \pm\Delta$.

    **Step 4.** $E = +\Delta$: $n = \frac12 - \frac14 = \frac14$, $x = \frac14 - \frac{1}{2\pi} = 0.0908$. $E = -\Delta$: $n = \frac34$, $x = \frac34 + \frac1{2\pi} = 0.9092$.

    $$
    \boxed{0.091 < x < 0.909\ \text{at}\ U = 2\pi\Delta}
    $$

    **Sanity check.** The interval is symmetric about $x = 1/2$ (particle-hole symmetry maps $x\to1-x$), and in Fig. 08.1 the boundary crosses $U/\pi\Delta = 2$ near $x\approx0.09$ and $0.91$. For $U<\pi\Delta$, $E^2<0$: no solution, no moment anywhere ✓.

### Problem 08.4 — Schrieffer-Wolff away from symmetry  (difficulty: ★★☆)

Take $\varepsilon_d = -1$ eV, $U = 4$ eV, $V = 0.5$ eV, and a flat band with $\rho = 0.25$ eV$^{-1}$ per spin. Compute $\Delta$, $J$, $K$, $\rho J$, and a one-loop $T_K$ with $D_0 = \vert\varepsilon_d\vert$. Comment on the validity of the expansion.

??? success "Solution (line by line)"
    **Step 1.** $\Delta = \pi\rho V^2 = \pi\times0.25\times0.25 = 0.196$ eV.

    **Step 2.** Eq. (08.15): $J = 2V^2\left[\frac{1}{1} + \frac{1}{3}\right] = 0.5\times\frac43 = 0.667$ eV.

    **Step 3.** $K = \frac{V^2}{2}\left[1 - \frac13\right] = 0.125\times\frac23 = 0.083$ eV.

    **Step 4.** $\rho J = 0.25\times0.667 = 0.167$, $\rho K = 0.021$.

    **Step 5.** The smaller charge-excitation energy is $E_- = \vert\varepsilon_d\vert = 1$ eV, so $D_0\approx1$ eV and

    $$
    T_K\approx 1\,\text{eV}\times e^{-1/0.167} = e^{-6.0}\ \text{eV} = 2.5\times10^{-3}\ \text{eV}\approx29\ \text{K}.
    $$

    $$
    \boxed{J = 0.67\ \text{eV},\ K = 0.083\ \text{eV},\ \rho J = 0.17,\ T_K\sim30\ \text{K}}
    $$

    **Sanity check.** $K\to0$ when $\vert\varepsilon_d\vert = \varepsilon_d + U$ (symmetric point) ✓. The expansion parameter $V/\vert\varepsilon_d\vert = 0.5$ is not small: charge fluctuations (mixed valence) will renormalise these numbers, and $n_d$ deviates from 1. The *order of magnitude* of $T_K$ is what such estimates give.

### Problem 08.5 — The resistivity minimum  (difficulty: ★☆☆)

The resistivity of a dilute alloy is $\rho(T) = aT^5 + c_{imp}\left[\rho_0 - \rho_1\ln(T/D)\right]$ with $a,\rho_0,\rho_1>0$. Find $T_{min}$ and its dependence on $c_{imp}$. By what factor does $T_{min}$ change if $c_{imp}$ doubles?

??? success "Solution (line by line)"
    **Step 1.** $\frac{d\rho}{dT} = 5aT^4 - \frac{c_{imp}\rho_1}{T}$.

    **Step 2.** Setting it to zero: $5aT^5 = c_{imp}\rho_1$.

    **Step 3.** $\frac{d^2\rho}{dT^2} = 20aT^3 + c_{imp}\rho_1/T^2>0$: a minimum.

    $$
    \boxed{T_{min} = \left(\frac{c_{imp}\rho_1}{5a}\right)^{1/5}\propto c_{imp}^{1/5}}
    $$

    **Step 4.** Doubling $c_{imp}$ multiplies $T_{min}$ by $2^{1/5} = 1.149$.

    **Sanity check.** The weak (one-fifth power) concentration dependence is what made Kondo's explanation convincing: a cooperative effect between impurities would scale very differently. $\rho_1>0$ requires $J>0$ (antiferromagnetic), Eq. (08.19).

### Problem 08.6 — Why the strong-coupling phase shift is $\pi/2$  (difficulty: ★★☆)

A semi-infinite chain $H = -t\sum_{n\ge0}(f^\dagger_nf_{n+1} + \text{h.c.})$ is at half filling. Remove site $0$ (as the Kondo singlet does at strong coupling). Show that the electrons on the remaining chain acquire a phase shift $\pi/2$ at the Fermi level, and check the Friedel sum rule.

??? success "Solution (line by line)"
    **Step 1.** Try $\psi_n = \sin(k(n+1))$, $E = -2t\cos k$, $0<k<\pi$. Bulk equation: $-t(\psi_{n-1} + \psi_{n+1}) = -2t\cos k\,\psi_n$ ✓ by $\sin(a - k) + \sin(a + k) = 2\sin a\cos k$. Boundary ($n = 0$): $-t\psi_1 = E\psi_0$ is the bulk equation with $\psi_{-1} = 0$ ✓.

    **Step 2.** With site 0 removed, the chain starts at $n = 1$ and the boundary condition becomes $\psi_0 = 0$: $\psi_n = \sin(kn)$.

    **Step 3.** Far from the end, $\sin(kn) = \sin(k(n+1) - k)$: the standing wave is shifted by $-k$ relative to the original. A phase shift is defined modulo $\pi$, so $\delta(k) = \pi - k$.

    **Step 4.** At half filling $E_F = 0$, i.e. $k_F = \pi/2$:

    $$
    \boxed{\delta(k_F) = \frac{\pi}{2}}
    $$

    **Step 5.** Friedel: the change in the number of states per spin below $E_F$ is $\delta/\pi = 1/2$ (modulo 1). Removing one site from a half-filled band removes exactly half an electron per spin ✓ — the electron bound in the Kondo singlet.

    **Sanity check.** At the band bottom ($k\to0$) the phase shift $\to\pi\equiv0$: states far from $E_F$ are not affected, consistent with the low-energy nature of the Kondo effect.

### Problem 08.7 — Kondo temperature of the anisotropic model  (difficulty: ★★★)

Integrate Eq. (08.21) for $g_\perp>\vert g_z\vert$ and find the scale $\ell^*$ at which the couplings diverge. Evaluate for $(g_z, g_\perp) = (0.05, 0.1)$ and compare with the isotropic cases $g = 0.05$ and $g = 0.1$.

??? success "Solution (line by line)"
    **Step 1.** The invariant: $g_z^2 - g_\perp^2 = C<0$. Write $c = \sqrt{-C}$, so $g_\perp^2 = g_z^2 + c^2$.

    **Step 2.** The $g_z$ equation closes: $\frac{dg_z}{d\ell} = g_z^2 + c^2$.

    **Step 3.** Separate: $\frac{dg_z}{g_z^2 + c^2} = d\ell\ \Rightarrow\ \frac1c\left[\arctan\frac{g_z}{c}\right]_{g_{z0}}^{g_z} = \ell$.

    **Step 4.** $g_z\to\infty$ when the arctangent reaches $\pi/2$:

    $$
    \boxed{\ell^* = \frac{1}{c}\left[\frac\pi2 - \arctan\frac{g_{z0}}{c}\right],\qquad T_K = D_0e^{-\ell^*}}
    $$

    **Step 5.** Numbers: $c = \sqrt{0.01 - 0.0025} = 0.05\sqrt3 = 0.0866$; $\arctan(0.05/0.0866) = \arctan(1/\sqrt3) = \pi/6$; $\ell^* = (\pi/3)/0.0866 = 12.09$, $T_K/D_0 = 5.6\times10^{-6}$.

    **Step 6.** Isotropic one loop (divergence at $\ell^* = 1/g_0$): $g = 0.1$ gives $\ell^* = 10$, $T_K/D_0 = 4.5\times10^{-5}$; $g = 0.05$ gives $\ell^* = 20$, $2.1\times10^{-9}$. The anisotropic case lies in between.

    **Sanity check.** Isotropic limit $c\to0$ with $g_{z0} = g>0$: $\frac\pi2 - \arctan(g/c)\approx c/g$, so $\ell^*\to1/g$ ✓.

### Problem 08.8 — Bookkeeping for an NRG run  (difficulty: ★☆☆)

You want $T_K/D = 10^{-4}$ resolved with $\Lambda = 2$ and $\Lambda = 3$. (a) At which chain length $N_K$ does the crossover appear? (b) What is the hopping $t_{N_K}$? (c) Why can one not simply diagonalise the chain of length $N_K$ exactly?

??? success "Solution (line by line)"
    **Step 1.** $T_N\sim t_N\sim\Lambda^{-N/2}D$, so $N_K = 2\ln(D/T_K)/\ln\Lambda$.

    **Step 2.** $\Lambda = 2$: $N_K = 2\times9.21/0.693 = 26.6$. $\Lambda = 3$: $N_K = 2\times9.21/1.099 = 16.8$.

    **Step 3.** Eq. (08.33) asymptotically: $t_N\approx\frac{1 + \Lambda^{-1}}{2}\Lambda^{-N/2}D$. $\Lambda = 2$, $N = 27$: $0.75\times2^{-13.5}D = 6.5\times10^{-5}D$. $\Lambda = 3$, $N = 17$: $0.667\times3^{-8.5}D = 5.9\times10^{-5}D$. Both are $\sim T_K$, as they must be.

    **Step 4.** The many-body Hilbert space of impurity plus $N + 1$ chain sites has $4^{N+2}$ states: $4^{29}\approx3\times10^{17}$ for $\Lambda = 2$. Iterative truncation to $M_K\sim10^3$ states per step reduces each step to diagonalising matrices of size $4M_K$ (smaller, block by block).

    $$
    \boxed{N_K\approx27\ (\Lambda = 2),\quad N_K\approx17\ (\Lambda = 3)}
    $$

    **Sanity check.** Larger $\Lambda$ reaches low energies in fewer steps but with a coarser discretisation; production runs use $\Lambda = 2$-$4$ with $z$-averaging.

### Problem 08.9 — The Doniach crossing  (difficulty: ★★☆)

With the lab's schematic definitions $T_K/D = e^{-(1/g - 1)}$ and $T_{RKKY}/D = g^2$, find $g_c$ analytically by fixed-point iteration, and show which crossing is the physical one.

??? success "Solution (line by line)"
    **Step 1.** Equate and take logs, with $x = 1/g$: $-(x - 1) = -2\ln x$, i.e.

    $$
    x = 1 + 2\ln x .
    $$

    **Step 2.** Two solutions: $x = 1$ (i.e. $g = 1$) trivially, and one with $x>1$.

    **Step 3.** Iterate $x_{n+1} = 1 + 2\ln x_n$ from $x_0 = 3$: $3.197$, $3.324$, $3.403$, $3.449$, $3.476$, ... The map has slope $2/x\approx0.57<1$ near the root, so it converges, to $x^* = 3.513$ (check: $1 + 2\ln3.513 = 1 + 2\times1.2564 = 3.513$ ✓).

    **Step 4.**

    $$
    \boxed{g_c = 1/x^* = 0.285}
    $$

    in agreement with Lab 08. The root $g = 1$ is outside the weak-coupling regime where either formula holds (and is unstable under the iteration, slope $2>1$).

    **Sanity check.** For $g<g_c$, e.g. $g = 0.1$: $T_K = e^{-9} = 1.2\times10^{-4}$ and $T_{RKKY} = 10^{-2}$, RKKY dominates ✓.

### Problem 08.10 — Bridge-site adatom on kagome  (difficulty: ★★☆, numerical)

An adatom on the bridge between nearest-neighbour kagome sites A and B couples to $\phi_\pm = (c_A\pm c_B)/\sqrt2$. (a) Show analytically that the flat-band weights satisfy $w_+ + w_- = 2/3$. (b) Modify part 5 of the lab to compute $w_\pm$ and deduce the flat-band projector element $P_{AB} = \langle A\vert P_{flat}\vert B\rangle$. (c) Interpret the sign.

??? success "Solution (line by line)"
    **Step 1.** $w_\pm = \langle\phi_\pm\vert P_{flat}\vert\phi_\pm\rangle = \frac12\left[P_{AA} + P_{BB}\pm2\,\mathrm{Re}P_{AB}\right]$.

    **Step 2.** By the threefold symmetry each sublattice carries $1/3$ of every band (top-site result of the lab), so $P_{AA} = P_{BB} = 1/3$ and $w_\pm = \frac13\pm\mathrm{Re}P_{AB}$.

    **Step 3.** Adding: $w_+ + w_- = 2/3$, independent of $P_{AB}$.

    **Step 4.** Numerically (replace `u_hol` by the two-site combination with the Bloch phases $e^{i\mathbf k\cdot\mathbf r_j}$ of the A site at $(0,0)$ and the B site at $(1/2,0)$): $w_+ = 0.1667$, $w_- = 0.5000$ (we obtained these on a $150\times150$ shifted grid; the sum $0.6667$ checks Step 3).

    $$
    \boxed{w_+ = \tfrac16,\quad w_- = \tfrac12,\quad P_{AB} = -\tfrac16}
    $$

    **Step 5.** $P_{AB}<0$: flat-band states have opposite signs on neighbouring sites — the alternating hexagon states. An adatom coupling to the *antisymmetric* bridge combination sees the flat band strongly; one coupling symmetrically (as an s orbital centred on the bridge would) sees it weakly.

    **Sanity check.** $\vert P_{AB}\vert\le\sqrt{P_{AA}P_{BB}} = 1/3$ (Cauchy-Schwarz) ✓; $w_\pm\in[0,1]$ ✓.

---

## Research project — Site-, filling- and CDW-resolved Kondo screening of magnetic adatoms on kagome metal surfaces

!!! info "At a glance"
    **Question:** How do the Kondo temperature and the STM Fano lineshape of a 3$d$ adatom depend on the adsorption site (top, bridge, hollow) and on the position of the Fermi level relative to the sublattice-pure and sublattice-mixed van Hove points and the flat band of a kagome metal surface, and how do they change across a charge-density-wave transition of the host?
    **Test beds:** single-orbital kagome lattice (Lab 08) as the model; a Wannier model of the termination of CsV$_3$Sb$_5$ or CsTi$_3$Bi$_5$ as the material; Cu(111) or Au(111) (no van Hove physics near $E_F$) as a control.
    **Methods:** tight-binding and Wannier hybridisation functions $\Delta_{mm'}(\omega)$; single-orbital NRG built on the Wilson-chain code of Lab 08; multi-orbital CT-HYB or NRG (existing open-source codes) for a five-orbital adatom; DFT slab + adatom supercells to obtain $V$ and the crystal field; cRPA or constrained DFT for $U$ and $J_H$ ([Chapter 16](ch16-ab-initio-downfolding.md)).
    **Compute:** model part: laptop. DFT slabs with adatoms: cluster, $10^3$-$10^4$ core-hours. Multi-orbital CT-HYB scans: $10^3$-$10^4$ core-hours.
    **Target journals:** Phys. Rev. B for the systematic model and materials study; Phys. Rev. Lett. or Nature Communications only if the work yields a sharp, experimentally confirmed signature (for instance a site-selective or CDW-induced change of $T_K$ measured in STM).

### Why it matters

Kagome metals combine three non-generic features of the conduction bath in one band structure: van Hove singularities with distinct sublattice character, Dirac points, and a flat band. A magnetic adatom is a local probe of exactly these features, because its $T_K$ depends exponentially on $\Delta(\omega)$ near $E_F$, and $\Delta(\omega)$ depends on which combination of substrate sites the adatom couples to. STM on AV$_3$Sb$_5$ surfaces is a mature field, so a quantitative prediction of site-dependent Kondo signatures is testable.

### The open question

Precisely: for a 3$d$ adatom on a kagome termination, (i) what is the ratio of $T_K$ between adsorption sites, and is it dominated by the sublattice interference found in Lab 08 (e.g. the hollow/top ratio of $\rho_\phi$ at the two van Hove fillings), (ii) how do $q$ and $\Gamma_K$ of the Fano lineshape change across the CDW transition of the host (in CsV$_3$Sb$_5$ the CDW sets in near 94 K and gaps parts of the Fermi surface near the M points), and (iii) whether Hund's coupling on the adatom suppresses $T_K$ enough to make the site dependence unobservable. Related work on adatoms on graphene, topological insulators and other kagome or Dirac surfaces exists; **search arXiv thoroughly (kagome adatom Kondo, CsV3Sb5 STM impurity, Kondo van Hove, pseudogap Kondo) before starting**, and position your work relative to what you find. Do not assume the question is open.

### Plan, step by step

1. **Reproduce Lab 08, part 5**, and extend it to the bridge sites (Problem 08.10). *Checkpoint:* flat-band weights $1/3$ (top), $0.128$ (hollow), $1/6$ and $1/2$ (bridge $\pm$).
2. **Single-orbital NRG from a general $\Delta(\omega)$.** Generalise `wilson_chain` to an arbitrary hybridisation function: discretise $\Delta(\omega)$ logarithmically around $E_F$ (weights $\int\Delta$ over each interval, energies $\int\omega\Delta/\int\Delta$), tridiagonalise, and implement iterative diagonalisation with $(Q,S_z)$ blocks and $M_K\approx500$-$1000$. *Checkpoint:* for a flat band, reproduce $A_d(0) = 1/(\pi\Delta)$ at the symmetric point within a few percent, $R_W = 2$, and Haldane's exponent $\pi U/8\Delta$ in $\ln T_K$.
3. **Site- and filling-resolved $T_K$** for the kagome model: $T_K(\mu)$ for top, bridge$\pm$ and hollow sites, $U/t = 2$-$6$, $V/t = 0.3$-$1$. *Expected:* the one-loop ordering of Lab 08 (hollow below top at the lower van Hove filling, above at the upper), with prefactors changed by NRG; the pseudogap window near the Dirac filling with a critical coupling.
4. **Fano lineshapes.** Add a tip model: $\psi = t_cc_{\phi'} + t_dd$ with $\phi'$ the substrate orbital under the tip apex, compute $\rho_\psi(\omega)$ from the NRG $T$-matrix, and fit Eq. (08.37). Report $q$ and $\Gamma_K$ for each site.
5. **CDW.** Replace the kagome bath by a $2\times2$ bond-order (star-of-David or tri-hexagonal) mean-field model ([Chapter 19](ch19-density-waves.md)) and recompute $\Delta(\omega)$ and $T_K$ as the CDW gap grows. *Checkpoint:* $\Delta(\omega)$ integrates to $\pi V^2$ before and after.
6. **Material.** For one compound, build a Wannier model of the surface termination (slab), place Co or Fe adatoms at high-symmetry sites in DFT, extract $V_{m}$ and the crystal-field splitting by projecting onto adatom $d$ orbitals, and solve the five-orbital Anderson model with CT-HYB at accessible temperatures; estimate $T_K$ from the temperature dependence of $\chi_{loc}$ or of the quasiparticle weight. Compare sites.
7. **Two adatoms (optional).** Compute the sublattice-resolved RKKY coupling on the kagome surface from Eq. (08.35) and map $J_{RKKY}(\mathbf R)/T_K$ for dimers — a local Doniach diagram.

### What makes it publishable

A quantitative, site-resolved prediction ($T_K$, $q$, $\Gamma_K$) for a concrete kagome surface, with the physical mechanism (sublattice interference of van Hove and flat-band states in $\Delta(\omega)$) cleanly isolated by the model calculation, and a prediction for the change across the CDW transition. Figures: $\rho_\phi(\omega)$ for all sites; $T_K(\mu)$ per site (model); Fano spectra per site and temperature; $T_K$ versus CDW order parameter; materials table with $U$, $J_H$, $V$, $T_K$.

### Risks, controls and how to know you are wrong

* *Exponential sensitivity.* $T_K$ depends exponentially on $V^2/U$; quote ratios between sites (more robust than absolute values) and give error bars from varying $U$, $J_H$ and the projection scheme.
* *Multi-orbital physics.* Hund's coupling can reduce $T_K$ by orders of magnitude and produce underscreened or spin-frozen regimes ([Chapter 26](ch26-hunds-metals.md)); always compare the single-orbital and five-orbital results.
* *NRG discretisation.* Check $\Lambda$ and $z$-averaging convergence; reproduce flat-band benchmarks.
* *Surface physics.* The termination (Cs or Sb layer), surface reconstructions and surface states can dominate $\Delta(\omega)$; DFT slabs must be converged in thickness.
* *Host correlations.* If $E_F$ lies in a flat band, the bath is itself correlated and the non-interacting-bath assumption fails; restrict claims to dispersive fillings or embed the problem in DMFT.

### Starting point in this repository

`code/labs/ch08_anderson_kondo.py`: part 4 (`wilson_chain`, `chain_levels`) is the skeleton of the NRG; part 5 (`hk_all`, `u_hol`, `ldos`) computes site-resolved hybridisation functions. Write a function that takes $(\omega, \Delta(\omega))$ from part 5, produces Wilson-chain parameters, and passes them to an iterative diagonaliser built with the Fock-space helpers at the top of the lab. Lab 14 (`code/labs/ch14_dmft.py`) shows how to wrap an impurity solver in a self-consistency loop if you later need DMFT for the host.

---

## Further reading

* A. C. Hewson, *The Kondo Problem to Heavy Fermions* (Cambridge University Press, 1993) — the standard monograph; Chapters 1-5 cover this chapter in depth.
* P. Coleman, *Introduction to Many-Body Physics* (Cambridge University Press, 2015) — chapters on local moments, the Kondo effect and heavy fermions, with a modern RG viewpoint.
* P. W. Anderson, *Phys. Rev.* **124**, 41 (1961) — localized magnetic states in metals; the model and the HF criterion.
* J. Kondo, *Prog. Theor. Phys.* **32**, 37 (1964) — the logarithm and the resistivity minimum.
* J. R. Schrieffer and P. A. Wolff, *Phys. Rev.* **149**, 491 (1966) — from Anderson to Kondo.
* D. C. Langreth, *Phys. Rev.* **150**, 516 (1966) — the Friedel sum rule for the interacting impurity.
* P. W. Anderson, *J. Phys. C* **3**, 2436 (1970) — poor man's scaling.
* P. Nozières, *J. Low Temp. Phys.* **17**, 31 (1974) — the local Fermi liquid.
* K. G. Wilson, *Rev. Mod. Phys.* **47**, 773 (1975) — the renormalisation group and the Kondo problem.
* H. R. Krishna-murthy, J. W. Wilkins and K. G. Wilson, *Phys. Rev. B* **21**, 1003 (1980) — NRG for the Anderson model.
* F. D. M. Haldane, *Phys. Rev. Lett.* **40**, 416 (1978) — scaling of the Anderson model.
* N. Andrei, K. Furuya and J. H. Lowenstein, *Rev. Mod. Phys.* **55**, 331 (1983); A. M. Tsvelick and P. B. Wiegmann, *Adv. Phys.* **32**, 453 (1983) — Bethe-ansatz solutions.
* R. Bulla, T. A. Costi and T. Pruschke, *Rev. Mod. Phys.* **80**, 395 (2008) — the NRG review (Wilson-chain formulas, spectral functions).
* M. A. Ruderman and C. Kittel, *Phys. Rev.* **96**, 99 (1954); T. Kasuya, *Prog. Theor. Phys.* **16**, 45 (1956); K. Yosida, *Phys. Rev.* **106**, 893 (1957) — the RKKY interaction.
* S. Doniach, *Physica B+C* **91**, 231 (1977) — the Kondo lattice and the competition with RKKY.
* B. A. Jones, C. M. Varma and J. W. Wilkins, *Phys. Rev. Lett.* **61**, 125 (1988) — the two-impurity Kondo problem.
* D. Withoff and E. Fradkin, *Phys. Rev. Lett.* **64**, 1835 (1990) — the pseudogap Kondo problem.
* U. Fano, *Phys. Rev.* **124**, 1866 (1961) — interference lineshapes.
* V. Madhavan, W. Chen, T. Jamneala, M. F. Crommie and N. S. Wingreen, *Science* **280**, 567 (1998); J. Li, W.-D. Schneider, R. Berndt and B. Delley, *Phys. Rev. Lett.* **80**, 2893 (1998) — the first STM observations of single-adatom Kondo resonances.
* O. Újsághy, J. Kroha, L. Szunyogh and A. Zawadowski, *Phys. Rev. Lett.* **85**, 2557 (2000) — theory of the Fano lineshape of STM Kondo spectra.
* H. C. Manoharan, C. P. Lutz and D. M. Eigler, *Nature* **403**, 512 (2000) — the quantum mirage.
* M. Ternes, A. J. Heinrich and W.-D. Schneider, *J. Phys.: Condens. Matter* **21**, 053001 (2009) — review of Kondo spectroscopy of single adatoms.
