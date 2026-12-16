# Chapter 22 — Quantum magnetism and spin waves

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch22-quantum-magnetism/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch22-quantum-magnetism/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    * Write down the Heisenberg model with anisotropies and Dzyaloshinskii-Moriya (DM) terms, and know which statements about it are exact (ferromagnetic ground state, one-magnon states, Lieb-Mattis, Mermin-Wagner).
    * Derive the Holstein-Primakoff and Schwinger-boson representations and linear spin-wave theory (LSWT) for ferromagnets and antiferromagnets, including the Bogoliubov transformation, the zero-point reduction of the ordered moment and the ground-state energy.
    * Build a **general** LSWT for any commensurate (collinear or non-collinear) order with Colpa's para-unitary diagonalisation, and run it on the square, triangular and kagome lattices.
    * Explain order by disorder as a fluctuation free energy, and compute a quantum example.
    * Compute magnon Berry curvature, Chern numbers and the magnon thermal Hall conductivity of a kagome ferromagnet with DM interaction.
    * Connect LSWT output to the inelastic neutron cross-section $S(\mathbf q,\omega)$.

**Prerequisites:** [Chapter 1](ch01-second-quantisation.md), [Chapter 4](ch04-linear-response.md), [Chapter 7](ch07-strong-coupling.md), [Chapter 9](ch09-mean-field.md) · **Lab:** `code/labs/ch22_quantum_magnetism.py` · **Test beds:** square-lattice CuO$_2$ planes (La$_2$CuO$_4$), triangular $120^\circ$ antiferromagnets, kagome ferromagnets with DM (Cu(1,3-bdc), Co$_3$Sn$_2$S$_2$, Fe$_3$Sn$_2$), the non-collinear kagome antiferromagnet Mn$_3$Sn, $J_1$-$J_2$ square magnets

Conventions: $\hbar = k_B = 1$; lattice constants are 1 unless stated; $\mathbf S_i$ are spin-$S$ operators with $[S^a_i, S^b_j] = i\delta_{ij}\epsilon_{abc}S^c_i$; Fourier transforms $a_i = N^{-1/2}\sum_{\mathbf k} e^{i\mathbf k\cdot\mathbf r_i} a_{\mathbf k}$ use the **full site position** $\mathbf r_i$ (the "atomic gauge" of scslib, see [Chapter 2](ch02-lattices-test-beds.md)). For a lattice with coordination $z$ and nearest-neighbour vectors $\boldsymbol\delta$ we define $\gamma_{\mathbf k} = z^{-1}\sum_{\boldsymbol\delta} e^{i\mathbf k\cdot\boldsymbol\delta}$.

## 22.1 The Heisenberg model: origin, symmetries and exact results

### 22.1.1 Where the model comes from

In [Chapter 7](ch07-strong-coupling.md) we derived, from the half-filled Hubbard model at $U \gg t$, the effective Hamiltonian

$$
H = \sum_{\langle ij\rangle} J_{ij}\left(\mathbf S_i\cdot\mathbf S_j - \tfrac14 n_i n_j\right), \qquad J_{ij} = \frac{4t_{ij}^2}{U}.
\tag{22.1}
$$

At half filling $n_i = 1$ and the second term is a constant. Real magnets add three ingredients. (i) Ferromagnetic direct exchange and Hund's-rule-driven superexchange (Goodenough-Kanamori rules), which can make $J_{ij} < 0$. (ii) Spin-orbit coupling, which produces the **Dzyaloshinskii-Moriya** (DM) interaction $\mathbf D_{ij}\cdot(\mathbf S_i\times\mathbf S_j)$ and symmetric anisotropic exchange. Moriya's perturbative estimate is $|\mathbf D| \sim (\Delta g/g) J$, and his symmetry rules state that $\mathbf D_{ij} = 0$ if the bond centre is an inversion centre, that $\mathbf D_{ij}$ is perpendicular to a mirror plane containing the bond, and so on. (iii) Single-ion anisotropy $A (S^z_i)^2$ for $S \geq 1$. The general bilinear spin Hamiltonian therefore reads

$$
H = \sum_{\langle ij\rangle} \mathbf S_i^{T}\,\mathsf J_{ij}\,\mathbf S_j + \sum_i \mathbf S_i^{T}\mathsf A_i\mathbf S_i - \mathbf h\cdot\sum_i \mathbf S_i ,
\tag{22.2}
$$

where $\mathsf J_{ij}$ is a real $3\times3$ matrix. Its symmetric isotropic part is the Heisenberg $J$, its antisymmetric part is the DM vector, with

$$
\mathbf D\cdot(\mathbf S_i\times\mathbf S_j) = \mathbf S_i^{T}\begin{pmatrix} 0 & D_z & -D_y \\ -D_z & 0 & D_x \\ D_y & -D_x & 0\end{pmatrix}\mathbf S_j ,
\tag{22.3}
$$

and the traceless symmetric part is the anisotropic (Kitaev, $\Gamma$, ...) exchange that dominates [Chapter 23](ch23-frustration.md) and [Chapter 24](ch24-spin-liquids.md). We use $\mathbf h$ for $g\mu_B\mathbf B$. In first-principles work these matrices come from DFT via the magnetic force theorem or from Wannier Hamiltonians ([Chapter 16](ch16-ab-initio-downfolding.md)); the lab engine below takes them as input in exactly the form of Eq. (22.2).

### 22.1.2 Symmetries and exact statements

The isotropic Heisenberg model $H = \sum J_{ij}\mathbf S_i\cdot\mathbf S_j$ commutes with the total spin $\mathbf S_{\rm tot} = \sum_i\mathbf S_i$: it has global SU(2) symmetry. A few exact results are worth knowing because every approximation must respect them.

**Ferromagnet.** For $H = -J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j$ with $J > 0$, the fully polarised state $|F\rangle = |S, S, \dots, S\rangle$ is an exact ground state, because each bond operator $\mathbf S_i\cdot\mathbf S_j \leq S^2$ and $|F\rangle$ saturates every bond simultaneously. Its energy is $E_0 = -J N_b S^2$ with $N_b = Nz/2$ bonds. All $2NS + 1$ states of the multiplet with $S_{\rm tot} = NS$ are degenerate.

**One-magnon states of the ferromagnet are exact.** Write the bond as $\mathbf S_i\cdot\mathbf S_j = S^z_iS^z_j + \tfrac12(S^+_iS^-_j + S^-_iS^+_j)$ and define $|i\rangle = (2S)^{-1/2} S^-_i|F\rangle$. On $|i\rangle$ the diagonal part changes only the $z$ bonds touching site $i$; each changes from $S^2$ to $S(S-1)$, so

$$
-J\sum_{\langle lm\rangle}S^z_lS^z_m|i\rangle = (E_0 + JzS)|i\rangle .
$$

The transverse part moves the deviation: $S^-_jS^+_i S^-_i|F\rangle = 2S\,S^-_j|F\rangle$, therefore

$$
-\frac J2\sum_{\langle lm\rangle}(S^+_lS^-_m + S^-_lS^+_m)|i\rangle = -JS\sum_{\boldsymbol\delta}|i+\boldsymbol\delta\rangle .
$$

The Fourier combination $|\mathbf k\rangle = N^{-1/2}\sum_i e^{i\mathbf k\cdot\mathbf r_i}|i\rangle$ is then an exact eigenstate,

$$
H|\mathbf k\rangle = \left[E_0 + \omega_{\mathbf k}\right]|\mathbf k\rangle, \qquad \omega_{\mathbf k} = JzS\left(1 - \gamma_{\mathbf k}\right),
\tag{22.4}
$$

for any lattice with inversion symmetry (so that $\gamma_{\mathbf k}$ is real). At small $k$, $\omega_{\mathbf k} \simeq \rho_s k^2$: the ferromagnetic magnon is **quadratic**, a consequence of the fact that the order parameter $\mathbf S_{\rm tot}$ is itself conserved.

**Antiferromagnet on a bipartite lattice.** For $J_{ij} > 0$ only between sublattices A and B, the Marshall sign rule and the Lieb-Mattis theorem state that the ground state of a finite cluster is a unique singlet for $|A| = |B|$, with total spin $\big||A| - |B|\big|S$ in general; the Néel state is **not** an eigenstate. Long-range order appears only in the thermodynamic limit, through a "tower of states" of quasi-degenerate low-energy multiplets whose energies scale as $S_{\rm tot}(S_{\rm tot}+1)/(2\chi N)$ (Anderson's tower; [Chapter 10](ch10-exact-diagonalisation.md)).

**Mermin-Wagner.** A continuous symmetry cannot be broken at $T > 0$ in $d \leq 2$ with short-range interactions. The 2D Heisenberg magnets that order in real materials (La$_2$CuO$_4$ at $T_N \approx 300$ K) do so because of weak interlayer coupling and anisotropy; their 2D correlation length grows exponentially as $T \to 0$.

!!! note "Why spin waves work even for $S = 1/2$"
    LSWT is formally an expansion in $1/S$, yet for the $S = 1/2$ square-lattice antiferromagnet it predicts an ordered moment within about one per cent of quantum Monte Carlo (Section 22.4). The reason is that quantum fluctuations are weak in 2D and 3D unfrustrated lattices; the expansion parameter is effectively $1/(zS)$. Frustration and low dimension make LSWT fail: that is the subject of the next two chapters.

## 22.2 Boson representations of spin

### 22.2.1 Holstein-Primakoff

Pick a local quantisation axis $\mathbf e_3$ along the classical spin direction and two perpendicular unit vectors $\mathbf e_1, \mathbf e_2$ with $\mathbf e_1\times\mathbf e_2 = \mathbf e_3$. Holstein and Primakoff map the $2S+1$ states $S^{z'} = S, S-1, \dots$ onto boson occupations $n = a^\dagger a = 0, 1, \dots$:

$$
S^{z'} = S - a^\dagger a, \qquad S^{+'} = \sqrt{2S - a^\dagger a}\;a, \qquad S^{-'} = a^\dagger\sqrt{2S - a^\dagger a}.
\tag{22.5}
$$

*Check of the algebra.* Using $[a, f(a^\dagger a)] = [f(n+1) - f(n)]a$,

$$
\begin{aligned}
[S^{+'}, S^{-'}] &= \sqrt{2S - n}\,a\,a^\dagger\sqrt{2S - n} - a^\dagger(2S - n)a \\
&= (2S - n)(n + 1) - n(2S - n + 1) \\
&= 2S - 2n = 2S^{z'} ,
\end{aligned}
$$

where in the second line we used $a a^\dagger = n + 1$ and $a^\dagger f(n) a = n f(n-1)$. The physical subspace is $n \leq 2S$; the square root makes $S^{+'}$ annihilate $n = 0$ and $S^{-'}$ annihilate $n = 2S$. Expanding the root in $n/2S$:

$$
S^{+'} = \sqrt{2S}\left(a - \frac{a^\dagger a a}{4S} + O(S^{-2})\right).
$$

To leading order the transverse components are linear in bosons. Combining $S^{x'} = (S^{+'} + S^{-'})/2$ and $S^{y'} = (S^{+'} - S^{-'})/2i$ gives the compact form used in the general theory:

$$
\mathbf S_i \simeq \sqrt{\frac S2}\left(\mathbf u_i^{*}\,a_i + \mathbf u_i\,a_i^\dagger\right) + \mathbf e_{3,i}\left(S - a_i^\dagger a_i\right), \qquad \mathbf u_i = \mathbf e_{1,i} + i\,\mathbf e_{2,i}.
\tag{22.6}
$$

To verify: $\sqrt{S/2}\,[(\mathbf e_1 - i\mathbf e_2)a + (\mathbf e_1 + i\mathbf e_2)a^\dagger] = \sqrt{2S}\,[\mathbf e_1(a + a^\dagger)/2 + \mathbf e_2(a - a^\dagger)/2i]$, which is $\mathbf e_1 S^{x'} + \mathbf e_2 S^{y'}$ at leading order.

The Dyson-Maleev representation $S^{+'} = \sqrt{2S}(a - a^\dagger a a/2S)$, $S^{-'} = \sqrt{2S}a^\dagger$ is exact on the physical subspace and non-Hermitian; it is convenient for interacting spin-wave theory but gives the same quadratic theory.

### 22.2.2 Schwinger bosons

Introduce two bosons $b_\uparrow, b_\downarrow$ per site and set

$$
S^+ = b^\dagger_\uparrow b_\downarrow, \qquad S^- = b^\dagger_\downarrow b_\uparrow, \qquad S^z = \tfrac12\left(b^\dagger_\uparrow b_\uparrow - b^\dagger_\downarrow b_\downarrow\right), \qquad b^\dagger_\uparrow b_\uparrow + b^\dagger_\downarrow b_\downarrow = 2S .
\tag{22.7}
$$

*Check.* $[S^+, S^-] = [b^\dagger_\uparrow b_\downarrow, b^\dagger_\downarrow b_\uparrow] = b^\dagger_\uparrow b_\uparrow [b_\downarrow, b^\dagger_\downarrow] + b^\dagger_\downarrow [b^\dagger_\uparrow, b_\uparrow] b_\downarrow \cdot(-1)\cdot(-1)$; doing it carefully, $b^\dagger_\uparrow b_\downarrow b^\dagger_\downarrow b_\uparrow - b^\dagger_\downarrow b_\uparrow b^\dagger_\uparrow b_\downarrow = n_\uparrow(n_\downarrow + 1) - n_\downarrow(n_\uparrow + 1) = n_\uparrow - n_\downarrow = 2S^z$. The representation is SU(2) symmetric: $(b_\uparrow, b_\downarrow)$ is a spinor. The constraint must be imposed with a Lagrange multiplier $\lambda_i$, which becomes a dynamical U(1) gauge field. For the antiferromagnet one rewrites

$$
\mathbf S_i\cdot\mathbf S_j = -\tfrac12 A^\dagger_{ij}A_{ij} + S^2, \qquad A_{ij} = b_{i\uparrow}b_{j\downarrow} - b_{i\downarrow}b_{j\uparrow},
\tag{22.8}
$$

(valid on the constrained subspace; Problem 22.3) and decouples $A^\dagger A$ in a pairing field. This is the Arovas-Auerbach mean-field theory: ordered phases appear as Bose condensation of the spinons, and disordered phases (gapped spinons) are spin liquids. Schwinger bosons are the bosonic parton construction we return to in [Chapter 24](ch24-spin-liquids.md); here we use Holstein-Primakoff.

## 22.3 Linear spin-wave theory of the ferromagnet

Insert Eq. (22.6) with $\mathbf e_3 = \hat z$ on every site into $H = -J\sum\mathbf S_i\cdot\mathbf S_j$ and keep terms up to quadratic order. With $\mathbf u_i = \mathbf u = \hat x + i\hat y$ for all $i$, the products are $\mathbf u\cdot\mathbf u = 0$, $\mathbf u\cdot\mathbf u^* = 2$, and $\hat z\cdot\mathbf u = 0$. The bond operator becomes

$$
\mathbf S_i\cdot\mathbf S_j \simeq S^2 - S(n_i + n_j) + S(a_i^\dagger a_j + a_j^\dagger a_i).
$$

Summing over bonds and Fourier transforming, $\sum_{\langle ij\rangle}(a_i^\dagger a_j + {\rm h.c.}) = \sum_{\mathbf k} z\gamma_{\mathbf k}\,a^\dagger_{\mathbf k}a_{\mathbf k}$ and $\sum_{\langle ij\rangle}(n_i + n_j) = z\sum_{\mathbf k}a^\dagger_{\mathbf k}a_{\mathbf k}$, so

$$
H = E_0 + \sum_{\mathbf k}\omega_{\mathbf k}\,a^\dagger_{\mathbf k}a_{\mathbf k} + O(S^0), \qquad \omega_{\mathbf k} = JzS(1 - \gamma_{\mathbf k}),
\tag{22.9}
$$

identical to the exact one-magnon result Eq. (22.4).

### 22.3.1 Bloch's $T^{3/2}$ law and Mermin-Wagner

The magnetisation per site is $m(T) = S - N^{-1}\sum_{\mathbf k} n_B(\omega_{\mathbf k})$. In 3D with $\omega \simeq \rho k^2$ ($\rho = JS$ for the simple cubic lattice, where $1 - \gamma_{\mathbf k} \simeq k^2/6$ and $z = 6$):

$$
\begin{aligned}
\Delta m &= \int\frac{d^3k}{(2\pi)^3}\frac{1}{e^{\rho k^2/T} - 1} = \frac{1}{2\pi^2}\int_0^\infty\frac{k^2\,dk}{e^{\rho k^2/T}-1} \\
&= \frac{1}{2\pi^2}\cdot\frac12\left(\frac T\rho\right)^{3/2}\int_0^\infty\frac{x^{1/2}dx}{e^x - 1}
= \frac{1}{4\pi^2}\left(\frac T\rho\right)^{3/2}\Gamma(\tfrac32)\zeta(\tfrac32) \\
&= \frac{\zeta(3/2)}{8\pi^{3/2}}\left(\frac{T}{\rho}\right)^{3/2},
\end{aligned}
\tag{22.10}
$$

where we substituted $x = \rho k^2/T$, so $k^2dk = \tfrac12(T/\rho)^{3/2}x^{1/2}dx$, and used $\Gamma(3/2) = \sqrt\pi/2$. In 2D the same steps give $\int d^2k\,(2\pi)^{-2}\,n_B = (T/4\pi\rho)\int_0^\infty dx/(e^x - 1)$, which diverges logarithmically at $x \to 0$: the assumed order is destroyed at any $T > 0$, the spin-wave form of Mermin-Wagner.

### 22.3.2 The kagome ferromagnet has a flat magnon band

For the kagome lattice ($z = 4$, three sites per cell) the same algebra gives a $3\times3$ magnon Hamiltonian

$$
H_{\alpha\beta}(\mathbf k) = 4JS\,\delta_{\alpha\beta} - JS\sum_{\boldsymbol\delta:\alpha\to\beta}e^{i\mathbf k\cdot\boldsymbol\delta} = JS\left[4 + h^{\rm TB}_{\alpha\beta}(\mathbf k)\right],
\tag{22.11}
$$

where $h^{\rm TB}$ is the scslib kagome tight-binding matrix with $t = 1$ (flat band at $+2$, bottom at $-4$). The magnon spectrum is the electronic kagome spectrum shifted and scaled: a Goldstone mode $\omega = 0$ at $\Gamma$, Dirac points at K at $\omega = 3JS$ and a **flat band at $6JS$**. The lab checks this to $10^{-9}$. The flat magnon band has the same origin as the electronic one (localised hexagon modes, [Chapter 2](ch02-lattices-test-beds.md)); with DM interaction it becomes topological (Section 22.8).

## 22.4 Linear spin-wave theory of the collinear antiferromagnet

Take $H = J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j$ with $J > 0$ on a bipartite lattice, Néel order along $\hat z$ on A and $-\hat z$ on B. Rotate the spins on B by $\pi$ about $\hat x$, $(S^x, S^y, S^z) \to (S^x, -S^y, -S^z)$, so that every spin points up in its local frame. For $i \in$ A, $j \in$ B,

$$
\mathbf S_i\cdot\mathbf S_j = -S^z_i\tilde S^z_j + \tfrac12\left(S^+_i\tilde S^+_j + S^-_i\tilde S^-_j\right),
$$

where we used $S^xS^x - S^yS^y = \tfrac12(S^+S^+ + S^-S^-)$. Now apply Holstein-Primakoff on all sites with $S^z = S - n$, $S^+ \simeq \sqrt{2S}a$:

$$
\mathbf S_i\cdot\mathbf S_j \simeq -S^2 + S(n_i + n_j) + S\left(a_ia_j + a_i^\dagger a_j^\dagger\right).
$$

Summing over the $Nz/2$ bonds and Fourier transforming with $\sum_{\langle ij\rangle}a_ia_j = \tfrac z2\sum_{\mathbf k}\gamma_{\mathbf k}a_{\mathbf k}a_{-\mathbf k}$:

$$
H = -\frac{NzJS^2}{2} + \sum_{\mathbf k}\left[A\,a^\dagger_{\mathbf k}a_{\mathbf k} + \frac{B_{\mathbf k}}{2}\left(a_{\mathbf k}a_{-\mathbf k} + a^\dagger_{\mathbf k}a^\dagger_{-\mathbf k}\right)\right], \qquad A = zJS,\quad B_{\mathbf k} = zJS\gamma_{\mathbf k}.
\tag{22.12}
$$

### 22.4.1 Bogoliubov transformation, step by step

The pair terms do not conserve the boson number, so we look for new bosons

$$
a_{\mathbf k} = u_{\mathbf k}\alpha_{\mathbf k} - v_{\mathbf k}\alpha^\dagger_{-\mathbf k}, \qquad u_{\mathbf k} = \cosh\theta_{\mathbf k},\quad v_{\mathbf k} = \sinh\theta_{\mathbf k},
\tag{22.13}
$$

which preserve $[\alpha_{\mathbf k}, \alpha^\dagger_{\mathbf k}] = 1$ because $u^2 - v^2 = 1$. Symmetrise the number term as $\tfrac A2(a^\dagger_{\mathbf k}a_{\mathbf k} + a^\dagger_{-\mathbf k}a_{-\mathbf k})$. Substituting:

$$
a^\dagger_{\mathbf k}a_{\mathbf k} + a^\dagger_{-\mathbf k}a_{-\mathbf k} = \cosh2\theta\,(n_{\mathbf k} + n_{-\mathbf k}) - \sinh2\theta\,(\alpha_{\mathbf k}\alpha_{-\mathbf k} + {\rm h.c.}) + 2\sinh^2\theta,
$$

$$
a_{\mathbf k}a_{-\mathbf k} + {\rm h.c.} = \cosh2\theta\,(\alpha_{\mathbf k}\alpha_{-\mathbf k} + {\rm h.c.}) - \sinh2\theta\,(1 + n_{\mathbf k} + n_{-\mathbf k}),
$$

where $n_{\mathbf k} = \alpha^\dagger_{\mathbf k}\alpha_{\mathbf k}$ and we used $\alpha_{\mathbf k}\alpha^\dagger_{\mathbf k} = 1 + n_{\mathbf k}$, $2uv = \sinh2\theta$, $u^2 + v^2 = \cosh2\theta$. The anomalous terms cancel if

$$
-\frac A2\sinh2\theta + \frac{B}{2}\cosh2\theta = 0 \quad\Longrightarrow\quad \tanh2\theta_{\mathbf k} = \frac{B_{\mathbf k}}{A} = \gamma_{\mathbf k}.
\tag{22.14}
$$

Then $\cosh2\theta = A/\omega$, $\sinh2\theta = B/\omega$ with $\omega = \sqrt{A^2 - B^2}$, and the coefficient of $(n_{\mathbf k} + n_{-\mathbf k})$ becomes $\tfrac12(A\cosh2\theta - B\sinh2\theta) = \tfrac12(A^2 - B^2)/\omega = \omega/2$. The constant is $A\sinh^2\theta - \tfrac B2\sinh2\theta = \tfrac12(A\cosh2\theta - A - B\sinh2\theta) = \tfrac12(\omega - A)$. Altogether

$$
H = -\frac{NzJS^2}{2} + \sum_{\mathbf k}\frac{\omega_{\mathbf k} - A}{2} + \sum_{\mathbf k}\omega_{\mathbf k}\,\alpha^\dagger_{\mathbf k}\alpha_{\mathbf k}, \qquad \omega_{\mathbf k} = zJS\sqrt{1 - \gamma_{\mathbf k}^2}.
\tag{22.15}
$$

The sum runs over the full Brillouin zone of the original (unrotated, one-site) lattice. On the square lattice $\gamma_{\mathbf k} = \tfrac12(\cos k_x + \cos k_y)$, so $\omega_{\mathbf k} = 4JS\sqrt{1 - \gamma_{\mathbf k}^2}$ vanishes linearly at $\Gamma$ and at $\mathbf Q = (\pi,\pi)$: two Goldstone modes with velocity $c = 2\sqrt2 JS$, as expected for a broken SU(2) $\to$ U(1) with two transverse directions. Along the magnetic zone boundary $k_x + k_y = \pi$ one has $\gamma_{\mathbf k} = 0$ and the LSWT dispersion is **flat** at $zJS = 2J$ (for $S = 1/2$).

### 22.4.2 Zero-point reduction and ground-state energy

The sublattice magnetisation is $\langle S^z\rangle = S - \langle a^\dagger_ia_i\rangle$. At $T = 0$, $\langle a^\dagger_{\mathbf k}a_{\mathbf k}\rangle = v_{\mathbf k}^2 = \tfrac12(\cosh2\theta - 1)$, so

$$
\Delta S \equiv S - \langle S^z\rangle = \frac1N\sum_{\mathbf k}\frac12\left[\frac{1}{\sqrt{1 - \gamma_{\mathbf k}^2}} - 1\right] \approx 0.1966\ \ (\text{square lattice}).
\tag{22.16}
$$

The integrand diverges as $1/k$ at the Goldstone points, which is integrable in 2D but makes the integral converge slowly on a grid; the lab finds $0.1912$ on a $48\times48$ magnetic-zone grid and $0.1963$ on a $1200\times1200$ grid. The ground-state energy per site follows from Eq. (22.15):

$$
\frac{E_0}{N} = -2JS^2 - 2JS\left(1 - \overline{\sqrt{1 - \gamma_{\mathbf k}^2}}\right) \approx -2JS^2 - 0.316\,JS,
\tag{22.17}
$$

with $\overline{\sqrt{1-\gamma^2}} = 0.8421$ (lab). For $S = 1/2$: $E_0/N = -0.658J$ and $\langle S^z\rangle = 0.303$. Quantum Monte Carlo (Sandvik, 1997) gives $E_0/N = -0.6694J$ and $m = 0.3070$. LSWT is remarkably good; corrections at order $1/S$ (interacting spin waves) bring the numbers into near agreement.

!!! example "Material check: La$_2$CuO$_4$"
    The CuO$_2$ planes of La$_2$CuO$_4$ realise the $S = 1/2$ square-lattice antiferromagnet with $J$ of order 0.1 eV (published fits give values in the range of roughly 100-150 meV depending on whether ring exchange is included; see [Chapter 7](ch07-strong-coupling.md)). Inelastic neutron scattering (Coldea *et al.*, 2001) maps the full magnon dispersion. Two deviations from LSWT are instructive: the zone-boundary dispersion between $(\pi,0)$ and $(\pi/2,\pi/2)$ is not flat, and the intensity at $(\pi,0)$ is anomalous. The first is explained by ring exchange and $1/S$ corrections; the second has been discussed as a sign of fractionalised (spinon-like) excitations at high energy. Both are research-level topics.

!!! warning "Common mistake"
    Using the one-site Brillouin zone in Eq. (22.15) but the magnetic (two-site) zone in a numerical LSWT, and then comparing sums: the two-site calculation has two degenerate branches $\omega(\mathbf k)$ and $\omega(\mathbf k + \mathbf Q)$ in a zone of half the area. The totals agree only if you count both branches.

## 22.5 General LSWT: Colpa's para-unitary diagonalisation

Real magnets have several sites per magnetic cell, non-collinear order and anisotropic $\mathsf J_{ij}$. The Bogoliubov trick of Section 22.4 must then be generalised to an $n$-site problem.

### 22.5.1 Constructing the quadratic form

Let the magnetic unit cell contain $n$ sites $\alpha$ with classical directions $\mathbf e_{3,\alpha}$ and frames $\mathbf u_\alpha = \mathbf e_{1,\alpha} + i\mathbf e_{2,\alpha}$. Assume the classical state is a stationary point (no linear terms); then substituting Eq. (22.6) into Eq. (22.2) and keeping quadratic terms, each bond $(\alpha\to\beta, \boldsymbol\delta)$, counted once, contributes

$$
\frac S2\Big[\mathbf u_\alpha^{T}\mathsf J\mathbf u_\beta^{*}\,a_\alpha^\dagger a_\beta + \mathbf u_\alpha^{\dagger}\mathsf J\mathbf u_\beta\,a_\beta^\dagger a_\alpha + \mathbf u_\alpha^{T}\mathsf J\mathbf u_\beta\,a_\alpha^\dagger a_\beta^\dagger + {\rm h.c.}\Big] - S\,\mathbf e_{3,\alpha}^{T}\mathsf J\mathbf e_{3,\beta}\,(n_\alpha + n_\beta),
\tag{22.18}
$$

and the Zeeman term adds $(\mathbf h\cdot\mathbf e_{3,\alpha})\,n_\alpha$. In the basis $\Psi_{\mathbf k} = (a_{\mathbf k1},\dots,a_{\mathbf kn}, a^\dagger_{-\mathbf k1},\dots,a^\dagger_{-\mathbf kn})^T$:

$$
H = E_{\rm cl} + \frac12\sum_{\mathbf k}\Psi^\dagger_{\mathbf k}\,\mathsf H(\mathbf k)\,\Psi_{\mathbf k} - \frac12\sum_{\mathbf k}{\rm Tr}\,A(\mathbf k), \qquad \mathsf H(\mathbf k) = \begin{pmatrix} A(\mathbf k) & B(\mathbf k) \\ B(\mathbf k)^\dagger & A(-\mathbf k)^{*}\end{pmatrix},
\tag{22.19}
$$

with

$$
\begin{aligned}
A_{\alpha\beta}(\mathbf k) &\mathrel{+}= \tfrac S2\,\mathbf u_\alpha^{T}\mathsf J\mathbf u_\beta^{*}\,e^{i\mathbf k\cdot\boldsymbol\delta}, \quad A_{\beta\alpha} \mathrel{+}= ({\rm c.c.}), \\
B_{\alpha\beta}(\mathbf k) &\mathrel{+}= \tfrac S2\,\mathbf u_\alpha^{T}\mathsf J\mathbf u_\beta\,e^{i\mathbf k\cdot\boldsymbol\delta}, \quad B_{\beta\alpha}(\mathbf k) \mathrel{+}= \tfrac S2\,\mathbf u_\alpha^{T}\mathsf J\mathbf u_\beta\,e^{-i\mathbf k\cdot\boldsymbol\delta}, \\
A_{\alpha\alpha} &\mathrel{+}= -S\,\mathbf e_{3,\alpha}^{T}\mathsf J\mathbf e_{3,\beta}, \quad A_{\beta\beta} \mathrel{+}= -S\,\mathbf e_{3,\alpha}^{T}\mathsf J\mathbf e_{3,\beta}.
\end{aligned}
\tag{22.20}
$$

The lower-right block is $A(-\mathbf k)^*$ because reordering $a_{-\mathbf k}a^\dagger_{-\mathbf k} = a^\dagger_{-\mathbf k}a_{-\mathbf k} + 1$ and relabelling $\mathbf k \to -\mathbf k$ must reproduce $\sum a^\dagger A a$; the commutator constants are the $-\tfrac12\sum{\rm Tr}A$ in Eq. (22.19). This is exactly what `LSWT.blocks` in the lab implements (it is the scheme of Toth and Lake's SpinW, written out by hand).

### 22.5.2 Why a unitary diagonalisation is wrong

We want new bosons $\Phi_{\mathbf k} = (b_{\mathbf k1},\dots,b^\dagger_{-\mathbf kn})^T$ with $\Psi = T\Phi$. The bosonic commutators $[\Psi_i, \Psi_j^\dagger] = (\sigma_3)_{ij}$, $\sigma_3 = {\rm diag}(1_n, -1_n)$, are preserved only if

$$
T^\dagger\sigma_3 T = \sigma_3 \qquad (\text{para-unitarity}),
\tag{22.21}
$$

so the eigenvalue problem is not that of $\mathsf H$ but of $\sigma_3\mathsf H$, which is not Hermitian. Its eigenvalues come in pairs $\pm\omega$; the physical energies are the positive ones.

### 22.5.3 Colpa's algorithm and its proof

Colpa (1978) showed that if $\mathsf H$ is **positive definite** (the classical state is a stable minimum), a para-unitary $T$ exists that makes $T^\dagger\mathsf HT$ diagonal and positive:

1. Cholesky factorise $\mathsf H = K^\dagger K$ ($K$ upper triangular, invertible).
2. Form the Hermitian matrix $W = K\sigma_3K^\dagger$ and diagonalise it, $W = U L U^\dagger$. By Sylvester's law of inertia $W$ has the signature of $\sigma_3$: $n$ positive and $n$ negative eigenvalues. Order $L = {\rm diag}(\omega_1,\dots,\omega_n, -\bar\omega_1,\dots,-\bar\omega_n)$.
3. Let $E = \sigma_3L$ (all entries positive) and $T = K^{-1}UE^{1/2}$.

*Proof that it works.* First, $T^\dagger\mathsf HT = E^{1/2}U^\dagger K^{-\dagger}K^\dagger KK^{-1}UE^{1/2} = E$, diagonal. Second, since $W^{-1} = K^{-\dagger}\sigma_3K^{-1}$,

$$
T^\dagger\sigma_3T = E^{1/2}U^\dagger K^{-\dagger}\sigma_3K^{-1}UE^{1/2} = E^{1/2}L^{-1}E^{1/2} = EL^{-1} = \sigma_3 ,
\tag{22.22}
$$

because $E$ and $L$ are diagonal and $E = \sigma_3L$. Third, with $\Psi = T\Phi$, $\tfrac12\Psi^\dagger\mathsf H\Psi = \tfrac12\Phi^\dagger E\Phi = \sum_m\omega_m(\mathbf k)\,(b^\dagger_{\mathbf km}b_{\mathbf km} + \tfrac12)$ after relabelling the hole block. Hence

$$
E_0 = E_{\rm cl} + \frac12\sum_{\mathbf k}\left[\sum_{m=1}^{n}\omega_m(\mathbf k) - {\rm Tr}A(\mathbf k)\right], \qquad \langle a^\dagger_{\mathbf k\alpha}a_{\mathbf k\alpha}\rangle_{T=0} = \sum_{m=1}^{n}\left|T_{\alpha,n+m}(\mathbf k)\right|^2 .
\tag{22.23}
$$

Goldstone modes make $\mathsf H$ only positive semi-definite. The lab adds $\epsilon = 10^{-9}$ to the diagonal; the energies near the Goldstone points then carry an error of order $\sqrt{\epsilon\,zJS}$, which is why the lab quotes $6\times10^{-5}$ as the largest deviation from the analytic dispersion. If Cholesky fails with a larger $\epsilon$, the classical state is **not** a minimum: an imaginary magnon frequency signals the instability. That is a feature, not a bug.

!!! tip "Equivalent diagonalisations"
    The paraunitary eigenvectors are also the right eigenvectors of $\sigma_3\mathsf H$. Diagonalising $\sigma_3\mathsf H$ with a general eigensolver works but loses the guaranteed normalisation $T^\dagger\sigma_3T = \sigma_3$ and is fragile near degeneracies; Colpa's method reduces the problem to a Hermitian one.

## 22.6 Non-collinear orders

### 22.6.1 The triangular $120^\circ$ antiferromagnet

On the triangular lattice the classical ground state of $J\sum\mathbf S_i\cdot\mathbf S_j$ has the three spins of every triangle at $120^\circ$, wave vector $\mathbf Q = \mathrm K = (4\pi/3, 0)$, energy $-\tfrac32JS^2$ per site. Because all sites are equivalent up to a rotation about $\hat z$, one can use a rotating local frame: $\mathbf e_{3,i}$ in the plane at angle $\mathbf Q\cdot\mathbf r_i$, $\mathbf e_{1,i} = \hat z$, $\mathbf e_{2,i} = \mathbf e_{3,i}\times\hat z$. For a bond with relative angle $\theta$ ($\cos\theta = -1/2$),

$$
\mathbf S_i\cdot\mathbf S_j = S^{x'}_iS^{x'}_j + \cos\theta\left(S^{y'}_iS^{y'}_j + S^{z'}_iS^{z'}_j\right) + \sin\theta\left(S^{z'}_iS^{y'}_j - S^{y'}_iS^{z'}_j\right),
$$

where the $\sin\theta$ terms are linear in bosons and cancel on summing over the bonds of a site (the classical state is stationary). Insert $S^{x'} = \sqrt{S/2}(a + a^\dagger)$, $S^{y'} = -i\sqrt{S/2}(a - a^\dagger)$, $S^{z'} = S - n$:

$$
\begin{aligned}
\mathbf S_i\cdot\mathbf S_j &\simeq \frac S2(a_i + a_i^\dagger)(a_j + a_j^\dagger) + \frac S4(a_i - a_i^\dagger)(a_j - a_j^\dagger) - \frac{S^2}{2} + \frac S2(n_i + n_j) \\
&= -\frac{S^2}{2} + \frac S2(n_i + n_j) + \frac S4\left(a_i^\dagger a_j + a_j^\dagger a_i\right) + \frac{3S}{4}\left(a_ia_j + a_i^\dagger a_j^\dagger\right).
\end{aligned}
$$

With $z = 6$ and the Fourier identities of Section 22.4 this gives Eq. (22.12) with

$$
A_{\mathbf k} = 3JS\left(1 + \tfrac12\gamma_{\mathbf k}\right), \qquad B_{\mathbf k} = \tfrac92JS\gamma_{\mathbf k}, \qquad \omega_{\mathbf k} = \sqrt{A_{\mathbf k}^2 - B_{\mathbf k}^2} = 3JS\sqrt{(1 - \gamma_{\mathbf k})(1 + 2\gamma_{\mathbf k})},
\tag{22.24}
$$

using $(1 + \gamma/2)^2 - \tfrac94\gamma^2 = 1 + \gamma - 2\gamma^2 = (1-\gamma)(1+2\gamma)$. Zeros at $\Gamma$ ($\gamma = 1$) and at $\pm\mathrm K$ ($\gamma = -\tfrac12$): three Goldstone modes, because the $120^\circ$ state breaks SU(2) completely. The rotating-frame momentum $\mathbf k$ is related to the laboratory one by shifts of $\pm\mathbf Q$; a three-sublattice calculation in the magnetic cell therefore finds the three branches $\{\omega_{\mathbf k}, \omega_{\mathbf k+\mathbf Q}, \omega_{\mathbf k-\mathbf Q}\}$. The lab confirms this with Colpa to $7\times10^{-5}$ (Goldstone regulator) and finds $\Delta S = 0.255$ on a $36\times36$ grid (the converged LSWT value is about 0.26): for $S = 1/2$ only about half of the classical moment survives. Interacting spin-wave theory adds a cubic vertex that exists only in non-collinear states and causes **spontaneous magnon decay** (Zhitomirsky and Chernyshev, 2013), a qualitative failure of LSWT.

### 22.6.2 The kagome $q = 0$ state, DM interactions and Mn$_3$Sn

On kagome the classical Heisenberg antiferromagnet has a macroscopically degenerate ground-state manifold (any state with zero total spin on every triangle; [Chapter 23](ch23-frustration.md)). LSWT about the coplanar $q = 0$ state has an exactly **flat zero-energy band** (Harris, Kallin and Berlinsky, 1992): the "weathervane" modes that rotate the spins of a hexagon about their common axis at no cost. Any additional interaction lifts it. The most important in real kagome compounds is the out-of-plane DM component $D_z\hat z$ on every bond, with the same sign going anticlockwise around both up and down triangles (Elhajal, Canals and Lacroix, 2002). It selects the $q = 0$ state with a definite vector chirality and gaps the flat band, the gap growing as a fractional power of $D$ rather than linearly. An in-plane DM component cants the spins out of the plane ("umbrella" states).

In the metallic kagome antiferromagnet **Mn$_3$Sn** the Mn moments form an inverse-triangular $q = 0$ structure in each kagome plane, stabilised by DM and single-ion anisotropy. This non-collinear order breaks time-reversal symmetry in a way that allows a large anomalous Hall effect without net magnetisation (Nakatsuji, Kiyohara and Higo, 2015). LSWT with Eqs. (22.19)-(22.23) is the standard tool to fit its spin waves; the itinerant electrons add damping that LSWT omits.

## 22.7 Order by disorder

When a classical model has an accidental ground-state degeneracy (not required by symmetry), fluctuations choose. The free energy of harmonic fluctuations about a ground state $\mathcal C$ is

$$
F(\mathcal C) = E_{\rm cl} + \underbrace{\frac12\sum_{\mathbf k, m}\omega_m(\mathbf k;\mathcal C)}_{\text{quantum, } T = 0} \qquad\text{or}\qquad F(\mathcal C) = E_{\rm cl} + T\sum_{\mathbf k,m}\ln\frac{\omega_m(\mathbf k;\mathcal C)}{T}\quad(\text{classical}),
\tag{22.25}
$$

the second from the Gaussian integral over the classical spin deviations. Both prefer states with **softer** spectra, often the collinear or coplanar ones, because they have more low-lying modes. The mechanism was introduced by Villain and co-workers (1980) and developed by Shender and Henley (1989).

**Worked case: the $J_1$-$J_2$ square lattice at $J_2 > J_1/2$.** Classically, the $J_2$ bonds make each of the two interpenetrating $\sqrt2\times\sqrt2$ sublattices (even and odd $x + y$) a Néel antiferromagnet. The $J_1$ field on each site from the other sublattice is $J_1S(\mathbf n_B - \mathbf n_B - \mathbf n_B + \mathbf n_B)$... more precisely, each site has two $J_1$ neighbours with spin $+S\mathbf n_B$ and two with $-S\mathbf n_B$, so the classical $J_1$ energy vanishes for **any** angle $\phi$ between $\mathbf n_A$ and $\mathbf n_B$. Part 4 of the lab builds the four-site magnetic cell, runs Colpa for each $\phi$ and evaluates the zero-point energy of Eq. (22.23). Output for $J_2 = 0.8J_1$, $S = 1/2$:

| $\phi$ | $E_{\rm cl}/N$ | $E_{\rm zp}/N$ |
|---|---|---|
| $0^\circ$ | $-0.4000J_1$ | $-0.17116J_1$ |
| $45^\circ$ | $-0.4000J_1$ | $-0.15950J_1$ |
| $90^\circ$ | $-0.4000J_1$ | $-0.14917J_1$ |
| $180^\circ$ | $-0.4000J_1$ | $-0.17116J_1$ |

Quantum fluctuations select the collinear **stripe** states ($\phi = 0, \pi$) with a barrier of $0.022J_1$ per site. The stripe order breaks the $C_4$ lattice symmetry; at finite temperature the Ising-like choice between $(\pi,0)$ and $(0,\pi)$ survives even when the spin order cannot (Mermin-Wagner), giving a **nematic** transition (Chandra, Coleman and Larkin, 1990), a theme of [Chapter 21](ch21-nematic-intertwined.md) and of the iron pnictides.

![Order by disorder](../figures/ch22/order_by_disorder_j1j2.png)

## 22.8 Magnon topology: the kagome ferromagnet with DM

### 22.8.1 DM interaction as a magnon gauge field

Take $H = -J\sum\mathbf S_i\cdot\mathbf S_j + \sum D\nu_{ij}\hat z\cdot(\mathbf S_i\times\mathbf S_j) - h\sum S^z_i$, with $\nu_{ij} = +1$ if $i \to j$ runs anticlockwise around the triangle containing the bond. For spins along $\hat z$ we need $(\mathbf S_i\times\mathbf S_j)_z = S^x_iS^y_j - S^y_iS^x_j$. From $S^+_iS^-_j = S^x_iS^x_j + S^y_iS^y_j + i(S^y_iS^x_j - S^x_iS^y_j)$:

$$
(\mathbf S_i\times\mathbf S_j)_z = \frac i2\left(S^+_iS^-_j - S^-_iS^+_j\right).
$$

The transverse part of the bond is then

$$
-\frac J2\left(S^+_iS^-_j + {\rm h.c.}\right) + \frac{iD\nu_{ij}}{2}\left(S^+_iS^-_j - {\rm h.c.}\right) = -\frac{\sqrt{J^2 + D^2}}{2}\left(e^{-i\nu_{ij}\phi}S^+_iS^-_j + {\rm h.c.}\right), \qquad \tan\phi = \frac DJ .
$$

With $S^+_iS^-_j \simeq 2S\,a_ia_j^\dagger$ the magnon Hamiltonian is

$$
H_2 = \sum_i(4JS + h)\,n_i - S\sqrt{J^2 + D^2}\sum_{\langle ij\rangle}\left(e^{-i\nu_{ij}\phi}\,a_j^\dagger a_i + {\rm h.c.}\right).
\tag{22.26}
$$

The DM interaction is a **U(1) gauge field for magnons**: a magnon going anticlockwise around any triangle picks up the phase $-3\phi$, and around a hexagon $+6\phi$ (the hexagon bonds are traversed clockwise with respect to the triangles they belong to), so the total flux per unit cell vanishes, as it must for a Hamiltonian with lattice periodicity. This is the magnon analogue of the Haldane model.

*Goldstone mode check.* At $\Gamma$ each pair of sites is connected by one bond in an up triangle and one in a down triangle with opposite orientation, so the $\Gamma$-point hopping matrix has off-diagonal elements $2\cos\phi$ and largest eigenvalue $4\cos\phi$. The lowest magnon energy is $4JS + h - 4S\sqrt{J^2 + D^2}\cos\phi = h$, because $\sqrt{J^2 + D^2}\cos\phi = J$. The U(1) symmetry about $\hat z$ survives the DM term, so the Goldstone mode survives, gapped only by $h$. The lab prints a band minimum of exactly $0.1000 = h$.

### 22.8.2 Berry curvature, Chern numbers and edge magnons

For a particle-conserving magnon Hamiltonian the Berry curvature of band $n$ is the usual $\Omega_n(\mathbf k) = i\left(\langle\partial_{k_x}u_n|\partial_{k_y}u_n\rangle - {\rm c.c.}\right)$ and the Chern number is $C_n = (2\pi)^{-1}\int_{\rm BZ}\Omega_n\,d^2k$. For a general bosonic BdG Hamiltonian the inner product carries the metric, $\langle u|\sigma_3|u'\rangle$ (Shindou *et al.*, 2013). The lab computes $C_n$ with the Fukui-Hatsugai-Suzuki lattice method, which needs only overlaps of eigenvectors at neighbouring $\mathbf k$ and is gauge-invariant by construction. One subtlety: in the atomic gauge $\mathsf H(\mathbf k + \mathbf G) = V\mathsf H(\mathbf k)V^\dagger$ with $V = {\rm diag}(e^{-i\mathbf G\cdot\mathbf r_\alpha})$, so the eigenvectors on the far edge of the zone must be set to $V$ times those on the near edge. Forgetting this gives spurious Berry flux along the zone boundary (we made exactly this mistake in a first version of the lab).

The bulk-boundary correspondence predicts chiral edge magnons in each gap, with net number equal to the sum of Chern numbers below the gap.

### 22.8.3 Magnon thermal Hall effect

Magnons carry no charge but carry heat; a Berry curvature bends their wave packets and produces a transverse heat current. Katsura, Nagaosa and Lee (2010) predicted the effect; Matsumoto and Murakami (2011) derived the correct formula including the edge (magnetisation) current,

$$
\kappa_{xy} = -\frac{k_B^2T}{\hbar V}\sum_{\mathbf k}\sum_n c_2\big(\rho_n(\mathbf k)\big)\,\Omega_n(\mathbf k), \qquad c_2(\rho) = (1 + \rho)\left(\ln\frac{1 + \rho}{\rho}\right)^2 - (\ln\rho)^2 - 2\,{\rm Li}_2(-\rho),
\tag{22.27}
$$

where $\rho_n = 1/(e^{\omega_n/T} - 1)$. $c_2$ grows monotonically from 0 (for $\rho \to 0$) to $\pi^2/3$ (for $\rho \to \infty$): low-energy magnons weigh most. The first observation was in the pyrochlore ferromagnet Lu$_2$V$_2$O$_7$ (Onose *et al.*, 2010); in the kagome ferromagnet Cu(1,3-bdc) both the thermal Hall effect (Hirschberger *et al.*, 2015) and the topological magnon bands measured by neutrons (Chisnell *et al.*, 2015) were reported.

![Kagome ferromagnet with DM](../figures/ch22/kagome_fm_dm_topology.png)

*Figure: left, kagome magnon bands for $D = 0$ (grey, flat band at $6JS$) and $D = 0.2J$, $h = 0.1J$ (blue) with Chern numbers; centre, Berry curvature of the lowest band, concentrated near K and K' where the DM term gaps the Dirac points; right, $\kappa_{xy}(T)$ and its sign reversal under $D \to -D$.*

## 22.9 Inelastic neutron scattering and $S(\mathbf q,\omega)$

The magnetic neutron cross-section (Squires; Lovesey) is

$$
\frac{d^2\sigma}{d\Omega\,dE} \propto \frac{k_f}{k_i}\,|F(\mathbf q)|^2\sum_{ab}\left(\delta_{ab} - \hat q_a\hat q_b\right)S^{ab}(\mathbf q,\omega),
\tag{22.28}
$$

$$
S^{ab}(\mathbf q,\omega) = \frac{1}{2\pi N}\int dt\,e^{i\omega t}\sum_{ij}e^{-i\mathbf q\cdot(\mathbf r_i - \mathbf r_j)}\langle S^a_i(t)S^b_j(0)\rangle .
$$

$F$ is the magnetic form factor and the polarisation factor shows that neutrons see only spin components perpendicular to $\mathbf q$. At $T = 0$, inserting a complete set of states, $S^{ab}(\mathbf q,\omega) = \sum_f\langle0|S^a_{-\mathbf q}|f\rangle\langle f|S^b_{\mathbf q}|0\rangle\,\delta(\omega - E_f + E_0)/N$, with $S_{\mathbf q} = \sum_ie^{-i\mathbf q\cdot\mathbf r_i}\mathbf S_i$. Within LSWT only the linear part of Eq. (22.6) creates one magnon: the transverse fluctuation $\delta\mathbf S_i = \sqrt{S/2}(\mathbf u_i^*a_i + \mathbf u_ia_i^\dagger)$. Using $\Psi = T\Phi$, the one-magnon weight of branch $m$ in component $a$ is

$$
S^{aa}_{1\rm m}(\mathbf q) = \frac1n\left|\sum_{\alpha=1}^{n}\sqrt{\frac S2}\left[u^{a*}_\alpha T_{\alpha,n+m}(\mathbf q) + u^a_\alpha T_{n+\alpha,n+m}(\mathbf q)\right]\right|^2 ,
\tag{22.29}
$$

valid in the atomic gauge for any extended-zone $\mathbf q$ (no extra phase is needed because the Bloch phases already contain the site positions; the lab first had an extra $e^{-i\mathbf q\cdot\mathbf r_\alpha}$, which gave wrong intensities). For the square-lattice antiferromagnet, $(u_{\mathbf k} - v_{\mathbf k})^2 = (1 - \gamma_{\mathbf k})/\sqrt{1 - \gamma_{\mathbf k}^2}$, so

$$
S^{xx}_{1\rm m}(\mathbf q) = \frac S2\sqrt{\frac{1 - \gamma_{\mathbf q}}{1 + \gamma_{\mathbf q}}},
\tag{22.30}
$$

which vanishes at $\Gamma$ (the total spin is conserved, so a uniform transverse rotation creates no excitation) and diverges at $\mathbf Q = (\pi,\pi)$. The lab reproduces Eq. (22.30) to a relative error of $4\times10^{-9}$. Beyond LSWT: the longitudinal component $S^{zz}$ creates **two** magnons, producing a continuum; in one dimension there are no magnons at all and the response is a two-spinon continuum (des Cloizeaux-Pearson lower boundary $\omega = \tfrac\pi2J|\sin q|$ for the $S = 1/2$ chain), a first example of fractionalisation that [Chapter 24](ch24-spin-liquids.md) generalises.

## 22.10 Worked examples

### Example 22.1 — From Hubbard parameters to a magnon bandwidth

A kagome Mott insulator has an effective single-band description with $t \approx 0.1$ eV and $U \approx 2$ eV (illustrative numbers; for real compounds use cRPA, [Chapter 16](ch16-ab-initio-downfolding.md)). Then $J = 4t^2/U = 4(0.01)/2 = 0.02$ eV $= 20$ meV $\approx 230$ K. If the same compound were a **ferromagnet** with $|J| = 20$ meV and $S = 1/2$, Eq. (22.11) would put the flat magnon band at $6|J|S = 60$ meV, the Dirac point at $3|J|S = 30$ meV, and the band width of the dispersive bands from 0 to 60 meV. A DM interaction $D = 0.1|J| = 2$ meV gives $\phi = \arctan(0.1) \approx 0.0997$ rad and opens gaps at K and $\Gamma$ of order $2\sqrt3 S\sqrt{J^2 + D^2}\sin\phi\cdot$(geometry factor) - a few meV, which is resolvable by modern inelastic neutron scattering.

### Example 22.2 — Moment reduction across lattices

With the lab, compare $\Delta S$: square lattice ($z = 4$) $0.197$, triangular ($z = 6$ but frustrated, non-collinear) $\approx 0.26$. Coordination alone would suggest a *smaller* correction on the triangular lattice; frustration more than compensates. For the simple cubic antiferromagnet ($z = 6$), the same integral Eq. (22.16) with $\gamma_{\mathbf k} = \tfrac13(\cos k_x + \cos k_y + \cos k_z)$ gives $\Delta S \approx 0.078$ (Problem 22.6), which is why 3D unfrustrated magnets are nearly classical.

### Example 22.3 — Colpa on the triangular lattice in the lab

The lab builds the $\sqrt3\times\sqrt3$ cell with sites $0, \mathbf a_1, 2\mathbf a_1$ at angles $0, 2\pi/3, 4\pi/3$; a triangular site $n_1\mathbf a_1 + n_2\mathbf a_2$ belongs to sublattice $(n_1 - n_2)\bmod 3$. It adds each of the three bond directions once per site, checks $E_{\rm cl}/N = -0.3750J$ ($= -\tfrac32JS^2$), and compares the three Colpa branches with $\{\omega_{\mathbf k},\omega_{\mathbf k\pm\mathbf Q}\}$ of Eq. (22.24).

## Lab 22 — General spin-wave theory with Colpa diagonalisation

Run from the repository root:

```bash
python3 code/labs/ch22_quantum_magnetism.py
```

It runs in about 8 s. The `LSWT` class takes site positions, classical directions, a list of bonds with $3\times3$ exchange matrices (so Heisenberg, DM and anisotropic exchange are all allowed), a spin length $S$ and a field, and returns Colpa energies and para-unitary eigenvectors. Four applications follow.

**1. Square-lattice antiferromagnet** (two-site magnetic cell). Printed output:

```
max |omega_Colpa - 4JS sqrt(1-gamma^2)| on path = 6.32e-05 (largest next to Goldstone modes)
zone-boundary energy omega(pi,0) = 2.0000 J (= zJS at S=1/2; flat along X-M' in LSWT)
Colpa grid 48x48: Delta S = 0.1912, analytic same grid = 0.1912
fine-grid analytic: Delta S = 0.1963  ->  <S^z> = 0.3037 (S=1/2)
<sqrt(1-gamma^2)> = 0.8421;  E_LSWT/N = -0.6579 J (Colpa grid: -0.6579 J)
S^xx(q) one-magnon weight vs (S/2) sqrt((1-g)/(1+g)): max rel. error = 4.46e-09
```

![Square AFM](../figures/ch22/square_afm_lswt.png)

**2. Triangular $120^\circ$ state** (three-site cell): $E_{\rm cl}/N = -0.3750J$, Colpa vs Eq. (22.24) agree to $6.7\times10^{-5}$, $\Delta S = 0.255$ ($36\times36$ grid), $\langle S\rangle = 0.245$.

![Triangular LSWT](../figures/ch22/triangular_120_lswt.png)

**3. Kagome ferromagnet** ($S = 1$, $J = 1$). At $D = 0$ the bands equal $JS(4 + \epsilon_{\rm TB})$ to $10^{-9}$. At $D = 0.2J$, $h = 0.1J$:

```
band 1: [0.1000, 2.7536]  Chern = -1
band 2: [3.4464, 5.4072]  Chern =  0
band 3: [6.1000, 6.7928]  Chern = +1
T = 0.50 J:  kappa_xy = +0.0266 k_B J/hbar   (D -> -D: -0.0266)
T = 1.03 J:  kappa_xy = +0.1635 k_B J/hbar
T = 3.00 J:  kappa_xy = +0.4252 k_B J/hbar
```

The overall sign of the Chern numbers depends on the orientation convention for $\nu_{ij}$ and on the sign convention of $\Omega$; the robust statements, all asserted, are that the Chern numbers are integers, sum to zero, are $(\mp1, 0, \pm1)$ and reverse with $D$, and that $\kappa_{xy}$ is odd in $D$ and vanishes as $T \to 0$ when $h$ gaps the spectrum.

**4. Order by disorder** in the $J_1$-$J_2$ model (table in Section 22.7).

What to look for: the $1/k$ divergence of the square-lattice neutron intensity at $(\pi,\pi)$; the small Berry curvature of the lowest kagome band away from K, which is why $\kappa_{xy}$ is tiny below $T \approx 0.3J$; the flatness of $E_{\rm cl}(\phi)$ against the clear minimum of $E_{\rm zp}(\phi)$.

!!! tip "Try this"
    1. Replace the out-of-plane DM by an in-plane component in `kagome_fm` and watch the Colpa step: if the collinear state is no longer a classical minimum, Cholesky fails, telling you to re-optimise the classical state first.
    2. Feed the `LSWT` class the kagome antiferromagnet in the $q = 0$ state, $J > 0$ with directions at $0, 120^\circ, 240^\circ$. You will need $\epsilon \sim 10^{-6}$ because of the flat zero band; then add $D_z$ and measure how the flat band lifts as a function of $D$ (fit a power law).
    3. Increase $J_2/J_1$ in Part 4 towards $0.5$ and record the barrier; LSWT breaks down near $J_2 = J_1/2$, where $\Delta S$ diverges (see [Chapter 23](ch23-frustration.md)).

## Quiz

**Q1 (single answer).** For the ferromagnet $H = -J\sum\mathbf S_i\cdot\mathbf S_j$ ($J > 0$), which statement is exact (not just LSWT)?

- **A.** The ordered moment is reduced from $S$ by zero-point fluctuations.
- **B.** One-magnon states $|\mathbf k\rangle$ are exact eigenstates with $\omega_{\mathbf k} = JzS(1 - \gamma_{\mathbf k})$.
- **C.** Two-magnon states are exact eigenstates with energy $\omega_{\mathbf k} + \omega_{\mathbf k'}$.
- **D.** The magnon dispersion is linear at small $k$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. A is false: the fully polarised state is an exact eigenstate; there are no zero-point fluctuations in a ferromagnet.
    2. B is true: Section 22.1.2 shows $H|\mathbf k\rangle = (E_0 + \omega_{\mathbf k})|\mathbf k\rangle$ exactly.
    3. C is false: two magnons interact (they cannot occupy the same site twice for $S = 1/2$, and the $S^zS^z$ term gives an attraction); bound states exist (Bethe's two-magnon bound states).
    4. D is false: $\omega \simeq \rho k^2$ because the order parameter is conserved.

**Q2 (multiple answers).** In LSWT of the square-lattice antiferromagnet, which are true?

- **A.** The ground state of Eq. (22.15) contains virtual magnon pairs $(\mathbf k, -\mathbf k)$ of the original bosons.
- **B.** $\omega_{\mathbf k}$ vanishes at $\Gamma$ and at $(\pi,\pi)$.
- **C.** The LSWT dispersion is flat between $(\pi,0)$ and $(\pi/2,\pi/2)$.
- **D.** $\Delta S$ is finite because the integrand of Eq. (22.16) is bounded.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: the $\alpha$ vacuum has $\langle a^\dagger_{\mathbf k}a_{\mathbf k}\rangle = v_{\mathbf k}^2 > 0$, created by the $a^\dagger_{\mathbf k}a^\dagger_{-\mathbf k}$ terms. True.
    2. B: $\gamma = \pm1$ at those points, so $\sqrt{1-\gamma^2} = 0$. True.
    3. C: on $k_x + k_y = \pi$, $\cos k_y = -\cos k_x$, so $\gamma = 0$ and $\omega = zJS$. True.
    4. D: the integrand diverges as $1/k$ near the Goldstone points; it is integrable in 2D, not bounded. False.

**Q3 (single answer).** Why can't one diagonalise the bosonic BdG matrix $\mathsf H(\mathbf k)$ with an ordinary unitary transformation?

- **A.** $\mathsf H(\mathbf k)$ is not Hermitian.
- **B.** A unitary transformation does not preserve bosonic commutation relations of $\Psi$; one needs $T^\dagger\sigma_3T = \sigma_3$.
- **C.** Bosons have no Pauli principle, so eigenvalues can be negative.
- **D.** Unitary transformations cannot mix $a$ and $a^\dagger$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. A is false: $\mathsf H$ is Hermitian by construction.
    2. B is the point: $[\Psi,\Psi^\dagger] = \sigma_3$ must be preserved, which defines para-unitarity.
    3. C confuses issues; the physical energies are positive when $\mathsf H > 0$.
    4. D is false in principle (unitaries can mix them) but such mixings break the commutators, which is B again.

**Q4 (single answer).** In Colpa's algorithm the Cholesky step fails at some $\mathbf k$ even with a regulator $\epsilon = 10^{-6}$. The most likely meaning is:

- **A.** A numerical bug in numpy.
- **B.** The assumed classical state is not a local minimum; some magnon frequency is imaginary.
- **C.** The system has Goldstone modes.
- **D.** The spin length $S$ is too small.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Cholesky requires positive definiteness; a negative eigenvalue of $\mathsf H$ means the quadratic energy decreases along some direction: the state is unstable.
    2. Goldstone modes (C) give zero eigenvalues, cured by a small $\epsilon$.
    3. $S$ only scales $\mathsf H$ (D is false); A is unlikely.

**Q5 (multiple answers).** Which statements about the triangular $120^\circ$ LSWT are correct?

- **A.** There are three Goldstone modes, at $\Gamma$ and $\pm\mathrm K$ in the rotating frame.
- **B.** The cubic magnon vertex vanishes as in collinear states.
- **C.** In the three-sublattice magnetic zone one sees $\omega_{\mathbf k}$, $\omega_{\mathbf k+\mathbf Q}$, $\omega_{\mathbf k-\mathbf Q}$.
- **D.** $\Delta S$ is larger than on the square lattice.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: $\gamma = 1$ at $\Gamma$ and $\gamma = -1/2$ at $\pm\mathrm K$ zero Eq. (22.24); three modes because SU(2) is fully broken. True.
    2. B: false; non-collinearity mixes $S^{z'}$ and $S^{x'}$ under rotation, producing cubic terms $\propto\sin\theta$ at second order, the origin of magnon decay.
    3. C: the rotating frame is related to the magnetic cell by momentum shifts of $\pm\mathbf Q$. True; the lab checks it.
    4. D: $0.26$ vs $0.197$. True.

**Q6 (single answer).** The kagome ferromagnet with $D = 0$ has a flat magnon band because:

- **A.** Magnons have infinite mass at $T = 0$.
- **B.** The magnon hopping problem is the kagome tight-binding problem, whose destructive interference produces localised hexagon modes.
- **C.** The DM interaction localises magnons.
- **D.** Of order by disorder.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (22.11) shows $H_{\rm mag} = JS(4 + h^{\rm TB})$; the flat band of $h^{\rm TB}$ comes from hexagon-localised states with alternating signs.
    2. A is meaningless; C is wrong ($D$ makes the band dispersive and topological); D is about selection among degenerate classical states.

**Q7 (multiple answers).** For the kagome FM with out-of-plane DM, which are true?

- **A.** The DM term acts as a flux $-3\phi$ per triangle for magnons.
- **B.** The net flux per unit cell is zero.
- **C.** The Goldstone mode is gapped by $D$ even at $h = 0$.
- **D.** The Chern numbers reverse under $D \to -D$.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: from Eq. (22.26), three anticlockwise hops each give $e^{-i\phi}$. True.
    2. B: two triangles contribute $-6\phi$, the hexagon $+6\phi$. True.
    3. C: false; U(1) spin rotation about $\hat z$ is preserved, and the $\Gamma$-point check gives $\omega = h$.
    4. D: $D \to -D$ is $\phi \to -\phi$, complex conjugation of the magnon Hamiltonian, which reverses $\Omega$. True (the lab asserts it).

**Q8 (single answer).** In Eq. (22.27) the low-temperature $\kappa_{xy}$ of a magnet whose lowest band has $C = -1$ but small Berry curvature near its minimum is:

- **A.** Quantised to $-\tfrac{\pi}{6}k_B^2T/h$.
- **B.** Exponentially or power-law small, controlled by the Berry curvature of the thermally populated states.
- **C.** Independent of $T$.
- **D.** Zero by Onsager reciprocity.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Bosons do not fill bands, so there is no quantisation (A false): only states with $\omega \lesssim T$ contribute through $c_2(\rho)$.
    2. With a field gap, $\rho \sim e^{-\omega/T}$ gives exponential suppression; the lab shows $\kappa_{xy} = 0.0019$ at $T = 0.28J$ compared with $0.43$ at $3J$.
    3. Onsager relations require $\kappa_{xy}(\mathbf B) = -\kappa_{xy}(-\mathbf B)$, not zero (D false).

**Q9 (single answer).** Which neutron signature is *not* captured by LSWT of an ordered magnet?

- **A.** The one-magnon dispersion.
- **B.** The divergence of transverse intensity at the ordering wave vector.
- **C.** A two-magnon continuum in the longitudinal channel.
- **D.** The polarisation factor $\delta_{ab} - \hat q_a\hat q_b$.

??? success "Answer and line-by-line reasoning"
    **C.**

    1. A and B follow from Eq. (22.29); D is kinematics of the neutron-spin coupling.
    2. $S^{zz}$ involves $a^\dagger a$, quadratic in bosons, so it creates two magnons; this appears only at next order (it is computable from the LSWT eigenvectors, but it is not in the one-magnon formula).

**Q10 (multiple answers).** Order by disorder:

- **A.** requires an accidental (not symmetry-enforced) ground-state degeneracy;
- **B.** selects the states with the stiffest fluctuation spectrum;
- **C.** can be driven by thermal or quantum fluctuations;
- **D.** in the $J_1$-$J_2$ model at $J_2 > J_1/2$ selects collinear stripes.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: symmetry-related states are exactly degenerate to all orders and cannot be selected. True.
    2. B: false; fluctuation free energy is lowest for *softer* spectra (more low-lying modes).
    3. C: Eq. (22.25) gives both versions. True.
    4. D: the lab shows minima at $\phi = 0, \pi$. True.

**Q11 (single answer).** Schwinger bosons differ from Holstein-Primakoff bosons in that they:

- **A.** are fermions;
- **B.** keep SU(2) symmetry manifest at the cost of a local constraint and an emergent U(1) gauge field;
- **C.** require choosing a classical direction;
- **D.** cannot describe ordered states.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. They are bosons (A false) forming an SU(2) spinor, so no direction is chosen (C false).
    2. The constraint $n_\uparrow + n_\downarrow = 2S$ is enforced by a Lagrange multiplier, the time component of a U(1) gauge field.
    3. Order appears as spinon condensation (D false).

**Q12 (single answer).** In a numerical LSWT you find $\Delta S > S$. The correct interpretation is:

- **A.** The ordered moment is negative.
- **B.** LSWT has broken down; the assumed order is destroyed by fluctuations (or the classical state was wrong).
- **C.** A numerical error.
- **D.** The system is ferromagnetic.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\Delta S$ is a first-order correction; once it exceeds $S$ the expansion is meaningless.
    2. This happens near classical degeneracies (e.g. $J_1$-$J_2$ at $J_2 = J_1/2$, kagome) and signals a quantum disordered state, the subject of Chapters 23-24.

## Practice problems

### Problem 22.1 — Holstein-Primakoff commutator  (difficulty: ★☆☆)

Show from Eq. (22.5) that $[S^{z'}, S^{+'}] = S^{+'}$.

??? success "Solution (line by line)"
    **Step 1.** $S^{z'} = S - n$, so $[S^{z'}, S^{+'}] = -[n, \sqrt{2S - n}\,a]$.

    **Step 2.** $\sqrt{2S - n}$ commutes with $n$, so $[n, \sqrt{2S-n}\,a] = \sqrt{2S - n}\,[n, a] = -\sqrt{2S - n}\,a$, using $[n, a] = -a$.

    **Step 3.** Hence

    $$
    \boxed{[S^{z'}, S^{+'}] = \sqrt{2S - n}\,a = S^{+'}}
    $$

    **Check.** $S^{+'}$ lowers $n$ by one, i.e. raises $S^{z'}$ by one, as a raising operator must.

### Problem 22.2 — Spin-wave velocity  (difficulty: ★☆☆)

Expand Eq. (22.15) for the square lattice near $\Gamma$ and near $(\pi,\pi)$ and find the spin-wave velocity $c$. Evaluate it for $J = 0.13$ eV, $S = 1/2$ and lattice constant $a = 3.8$ Å, in units of eV Å.

??? success "Solution (line by line)"
    **Step 1.** Near $\Gamma$: $\gamma \simeq 1 - k^2/4$ (since $\cos k \simeq 1 - k^2/2$ and $\gamma$ averages two cosines), so $1 - \gamma^2 \simeq 2(1-\gamma) = k^2/2$.

    **Step 2.** $\omega \simeq 4JS\sqrt{k^2/2} = 2\sqrt2\,JS\,k$. Near $(\pi,\pi)$, $\gamma \simeq -1 + q^2/4$ with $\mathbf q = \mathbf k - \mathbf Q$, giving the same velocity.

    **Step 3.** Restoring the lattice constant,

    $$
    \boxed{c = 2\sqrt2\,JSa}
    $$

    **Step 4.** Numbers: $c = 2.828 \times 0.13 \times 0.5 \times 3.8 \approx 0.70$ eV Å.

    **Check.** Units eV Å are those of $\hbar c$; interacting spin-wave theory multiplies $c$ by a factor of about 1.16 for $S = 1/2$ (the "quantum renormalisation"), which is how experimental $J$ values are usually extracted.

### Problem 22.3 — Schwinger-boson bond operator  (difficulty: ★★☆)

Prove Eq. (22.8) for $S = 1/2$ on the physical subspace ($n_{i\uparrow} + n_{i\downarrow} = 1$).

??? success "Solution (line by line)"
    **Step 1.** $A^\dagger_{ij}A_{ij} = (b^\dagger_{j\downarrow}b^\dagger_{i\uparrow} - b^\dagger_{j\uparrow}b^\dagger_{i\downarrow})(b_{i\uparrow}b_{j\downarrow} - b_{i\downarrow}b_{j\uparrow})$.

    **Step 2.** Expand into four terms; for $i \neq j$ operators on different sites commute:

    $$
    A^\dagger A = n_{i\uparrow}n_{j\downarrow} + n_{i\downarrow}n_{j\uparrow} - b^\dagger_{i\uparrow}b_{i\downarrow}b^\dagger_{j\downarrow}b_{j\uparrow} - b^\dagger_{i\downarrow}b_{i\uparrow}b^\dagger_{j\uparrow}b_{j\downarrow}.
    $$

    **Step 3.** Identify $S^+_i = b^\dagger_{i\uparrow}b_{i\downarrow}$, $S^-_j = b^\dagger_{j\downarrow}b_{j\uparrow}$: the last two terms are $-(S^+_iS^-_j + S^-_iS^+_j)$.

    **Step 4.** With one boson per site, $n_\uparrow = \tfrac12 + S^z$, $n_\downarrow = \tfrac12 - S^z$, so $n_{i\uparrow}n_{j\downarrow} + n_{i\downarrow}n_{j\uparrow} = \tfrac12 - 2S^z_iS^z_j$.

    **Step 5.** Therefore $A^\dagger A = \tfrac12 - 2\left[S^z_iS^z_j + \tfrac12(S^+_iS^-_j + S^-_iS^+_j)\right] = \tfrac12 - 2\,\mathbf S_i\cdot\mathbf S_j$, i.e.

    $$
    \boxed{\mathbf S_i\cdot\mathbf S_j = -\tfrac12A^\dagger_{ij}A_{ij} + \tfrac14 = -\tfrac12 A^\dagger_{ij}A_{ij} + S^2}
    $$

    **Check.** On a singlet $A^\dagger A$ has eigenvalue 2 (the singlet is $A^\dagger|0\rangle/\sqrt2$), giving $\mathbf S_i\cdot\mathbf S_j = -1 + \tfrac14 = -\tfrac34$. Correct.

### Problem 22.4 — Bloch law for a kagome-layer ferromagnet  (difficulty: ★★☆)

A layered kagome ferromagnet has in-plane magnon dispersion $\omega \simeq \rho k_\parallel^2$ and a weak interlayer coupling giving $\omega \simeq \rho k_\parallel^2 + \rho_\perp k_z^2$. Show that the $T^{3/2}$ law holds for $T \ll \rho_\perp/c^2$ ($c$ the interlayer spacing) and that $\Delta m$ crosses over to $T\ln(T/T^*)$-type 2D behaviour at higher $T$. Give the prefactor in the 3D regime.

??? success "Solution (line by line)"
    **Step 1.** Rescale $k_z = \sqrt{\rho/\rho_\perp}\,q_z$; then $\omega = \rho(k_\parallel^2 + q_z^2)$ is isotropic and $d^3k = \sqrt{\rho/\rho_\perp}\,d^3q$.

    **Step 2.** As long as the thermal wave vector $\sqrt{T/\rho_\perp}$ is smaller than the zone boundary $\pi/c$ in the $z$ direction, the integral may be extended to infinity and Eq. (22.10) gives

    $$
    \boxed{\Delta m = v_0\frac{\zeta(3/2)}{8\pi^{3/2}}\frac{T^{3/2}}{\rho\sqrt{\rho_\perp}}}
    $$

    with $v_0$ the volume per spin.

    **Step 3.** For $T \gg \rho_\perp/c^2$ the $k_z$ integral covers the full zone: each $k_z$ contributes a 2D integral $(T/4\pi\rho)\int dx/(e^{x + \rho_\perp k_z^2/T} - 1)$, which is $-(T/4\pi\rho)\ln(1 - e^{-\rho_\perp k_z^2/T})$, logarithmically large for small $k_z$; the result grows like $T\ln(T/\rho_\perp)$.

    **Check.** As $\rho_\perp \to 0$ the 3D prefactor diverges, consistent with Mermin-Wagner in 2D.

### Problem 22.5 — Bogoliubov constant  (difficulty: ★★☆)

Verify the constant $\tfrac12(\omega_{\mathbf k} - A)$ in Eq. (22.15) and use it to show that $E_0 \leq E_{\rm cl}$.

??? success "Solution (line by line)"
    **Step 1.** From the substitution: constant $= A v^2 - B uv = A\sinh^2\theta - \tfrac B2\sinh2\theta$.

    **Step 2.** $\sinh^2\theta = (\cosh2\theta - 1)/2$, so the constant is $\tfrac12(A\cosh2\theta - B\sinh2\theta - A)$.

    **Step 3.** With $\cosh2\theta = A/\omega$, $\sinh2\theta = B/\omega$: $A\cosh2\theta - B\sinh2\theta = (A^2 - B^2)/\omega = \omega$.

    **Step 4.** Hence the constant is $\tfrac12(\omega - A)$ and

    $$
    \boxed{E_0 - E_{\rm cl} = \tfrac12\sum_{\mathbf k}\left(\omega_{\mathbf k} - A\right) \leq 0}
    $$

    since $\omega = \sqrt{A^2 - B^2} \leq A$.

    **Check.** For $B = 0$ (no pair terms) the correction vanishes, as for the ferromagnet. Quantum fluctuations lower the energy below the classical Néel value, consistent with the variational principle (the Néel state is a trial state with energy $E_{\rm cl}$).

### Problem 22.6 — Cubic antiferromagnet  (difficulty: ★★☆, numerical)

Compute $\Delta S$ from Eq. (22.16) for the simple cubic lattice ($\gamma = \tfrac13\sum_a\cos k_a$) with a midpoint grid of $n^3$ points for $n = 40, 80$. Estimate the converged value and the moment of an $S = 1/2$ cubic antiferromagnet.

??? success "Solution (line by line)"
    **Step 1.** Code: `k = (np.arange(n)+0.5)/n*2*np.pi - np.pi; kx,ky,kz = np.meshgrid(k,k,k); g = (np.cos(kx)+np.cos(ky)+np.cos(kz))/3; dS = np.mean(0.5*(1/np.sqrt(1-g**2)-1))`.

    **Step 2.** In 3D the singularity $1/k$ is weaker relative to the phase space $k^2dk$, so the grid converges fast; one obtains values that settle near 0.078.

    **Step 3.** Result:

    $$
    \boxed{\Delta S_{\rm cubic} \approx 0.078, \qquad \langle S^z\rangle \approx 0.42 \ \ (S = 1/2)}
    $$

    **Check.** Smaller than the square-lattice 0.197, as expected for higher dimension and coordination; the trend agrees with Example 22.2. (Run the snippet: the quoted value is the commonly cited LSWT number, and your grid result should approach it.)

### Problem 22.7 — DM flux and gap at K  (difficulty: ★★★)

For the kagome FM magnon Hamiltonian Eq. (22.26) at $h = 0$, write the $3\times3$ Bloch matrix at K in the atomic gauge, and show that the Dirac degeneracy at $3JS$ (for $D = 0$) splits by $\Delta_K = 2\sqrt3\,S\sqrt{J^2 + D^2}\,\sin\phi = 2\sqrt3\,SD$.

??? success "Solution (line by line)"
    **Step 1.** Write $t = S\sqrt{J^2 + D^2}$. For a pair $(\alpha,\beta)$ the up-triangle bond $\alpha\to\beta$ with displacement $\boldsymbol\delta$ carries $e^{-i\nu\phi}$ and the down-triangle bond carries displacement $-\boldsymbol\delta$ and the opposite orientation, so $H_{\alpha\beta}(\mathbf k) = -t\left(e^{-i\nu\phi}e^{i\mathbf k\cdot\boldsymbol\delta} + e^{i\nu\phi}e^{-i\mathbf k\cdot\boldsymbol\delta}\right) = -2t\cos(\mathbf k\cdot\boldsymbol\delta - \nu\phi)$.

    **Step 2.** At K $= (4\pi/3, 0)$ the three NN vectors ($|\boldsymbol\delta| = 1/2$) give $\mathbf k\cdot\boldsymbol\delta \in \{2\pi/3, \pi/3, -\pi/3\}$ for the pairs (A,B), (A,C), (B,C) with the orientation chosen anticlockwise in the up triangle. The off-diagonal elements are real numbers $-2t\cos(\theta_{\alpha\beta} - \phi)$.

    **Step 3.** For $\phi = 0$ they are $-2t(-\tfrac12), -2t(\tfrac12), -2t(\tfrac12)$, i.e. $(t, -t, -t)$: a real symmetric matrix with eigenvalues $(-2t, t, t)$ relative to the diagonal; the degenerate pair is the Dirac point.

    **Step 4.** For small $\phi$, expand $\cos(\theta - \phi) = \cos\theta + \phi\sin\theta$; the perturbation $\delta H_{\alpha\beta} = -2t\phi\sin\theta_{\alpha\beta}$, with $\sin\theta = (\tfrac{\sqrt3}{2}, \tfrac{\sqrt3}{2}, -\tfrac{\sqrt3}{2})$, projected on the degenerate doublet splits it by $\sqrt3\cdot 2t\phi\cdot$(matrix element). Carrying out the exact diagonalisation of the $3\times3$ circulant-like matrix gives eigenvalues $4JS - 2t\cos(\phi + 2\pi m/3 + \pi/3)\cdot$ ..., and the doublet splits as

    $$
    \boxed{\Delta_K = 2\sqrt3\,t\sin\phi = 2\sqrt3\,S D}
    $$

    **Step 5.** Numerical check with the lab: $S = 1$, $D = 0.2$: $2\sqrt3\times0.2 = 0.693$, and the lab's band edges at K are $2.7536$ and $3.4464$, whose difference is $0.6928$. Agreement.

    **Check.** Linear in $D$ and independent of $J$ (because $t\sin\phi = SD$ exactly). The sign of $D$ does not change the gap, only the Chern numbers.

### Problem 22.8 — Thermal Hall at high temperature  (difficulty: ★★★)

Show that as $T \to \infty$, $\kappa_{xy}/T \to 0$ for a magnon system with a bounded spectrum, even though $c_2 \to \pi^2/3$. (Hint: use $\sum_n\Omega_n(\mathbf k) = 0$ and expand $c_2$ for large $\rho$.)

??? success "Solution (line by line)"
    **Step 1.** For $T \gg \omega$, $\rho \simeq T/\omega - \tfrac12$. Expand $c_2(\rho) = \pi^2/3 - g(\rho)$ with $g \to 0$; one finds $c_2(\rho) \simeq \pi^2/3 - (1 + \ln\rho)/\rho\cdot$(const) + ..., i.e. $c_2 \simeq \pi^2/3 - O(\omega\ln(T/\omega)/T)$.

    **Step 2.** The constant $\pi^2/3$ multiplies $\sum_n\Omega_n(\mathbf k)$, which vanishes at every $\mathbf k$ (the sum of Berry curvatures of all bands is zero).

    **Step 3.** Hence $\kappa_{xy} \propto T\sum_{n,\mathbf k}\Omega_n\cdot O(\omega_n\ln T/T) = O(\ln T)$ at most, and

    $$
    \boxed{\kappa_{xy}/T \to 0 \quad (T \to \infty)}
    $$

    **Check.** The lab's $\kappa_{xy}$ grows ever more slowly between $T = 2J$ and $3J$ ($0.350 \to 0.425$), so $\kappa_{xy}/T$ decreases. In real materials LSWT is no longer valid at $T \sim J$; there the result is qualitative.

### Problem 22.9 — Zero-point energy as order-by-disorder potential  (difficulty: ★★☆, numerical)

Using Part 4 of the lab, compute $E_{\rm zp}(\phi)$ for $J_2/J_1 = 0.6, 0.8, 1.2$. Fit $E_{\rm zp}(\phi) = a - b\cos^2\phi - c\cos^4\phi$ and report how the barrier $E_{\rm zp}(\pi/2) - E_{\rm zp}(0)$ depends on $J_1^2/J_2$.

??? success "Solution (line by line)"
    **Step 1.** Change `J2` in `j1j2_model` and rerun the loop (about 3 s each).

    **Step 2.** At $J_2 = 0.8$ the lab gives a barrier $0.0220J_1$ per site.

    **Step 3.** Perturbatively in $J_1/J_2$, the sublattice coupling enters the spin-wave energies at second order, so the barrier should scale as

    $$
    \boxed{\Delta E_{\rm zp} \propto \frac{J_1^2}{J_2}\,S\quad(J_2 \gg J_1)}
    $$

    (Henley's result). Plot $\Delta E_{\rm zp}J_2/J_1^2$ against $J_2/J_1$; it should approach a constant at large $J_2$ and deviate near $J_2 = J_1/2$ where LSWT breaks down.

    **Check.** The fit should give $b > 0$ (collinear preferred) at every $J_2 > J_1/2$; the deviation from pure $\cos^2\phi$ is visible in the lab table ($E(45^\circ)$ is not the mean of $E(0)$ and $E(90^\circ)$).

## Research project — Topological magnons in kagome magnets from first-principles exchange

!!! info "At a glance"
    **Question:** Do realistic, DFT-derived exchange and DM parameters of layered kagome magnets (e.g. Fe$_3$Sn$_2$, Co$_3$Sn$_2$S$_2$, Cu-based kagome insulators) produce topological magnon bands, and what magnon thermal Hall conductivity and neutron signatures follow, including the effect of interlayer coupling and magnon-magnon interactions?
    **Test beds:** kagome Co$_3$Sn$_2$S$_2$ and Fe$_3$Sn$_2$ (metallic ferromagnets), Cu(1,3-bdc)-type insulating kagome FM (benchmark), 2D CrI$_3$-type honeycomb FM (control).
    **Methods:** DFT + Wannier90 + magnetic-force-theorem exchange (TB2J-type, or the reader's own code), general LSWT (this lab), FHS Chern numbers, Eq. (22.27), optional $1/S$ corrections.
    **Compute:** workstation; DFT and Wannier steps $\sim 10^3$-$10^4$ core-hours per compound on a cluster; LSWT minutes.
    **Target journals:** Phys. Rev. B for a careful materials study; npj Quantum Materials or npj Computational Materials if a predictive, experimentally testable result emerges; Phys. Rev. Lett. only for a qualitatively new mechanism.

### Why it matters

Topological magnons promise dissipationless chiral edge spin waves and a probe of Berry curvature through heat transport. Most theory uses toy parameters ($D/J$ chosen by hand). For metallic kagome magnets the exchange is long-ranged (RKKY-like) and the DM vectors are not fixed by symmetry in magnitude; whether the topological gaps are large enough to be seen by neutrons, and whether they survive damping by itinerant electrons, are materials questions that first-principles exchange can address.

### The open question

Before starting, search arXiv for the latest work on "topological magnons Co3Sn2S2", "Fe3Sn2 spin waves", "magnon thermal Hall kagome" and "Wannier exchange DM": the field moves quickly and parts of this may have been done. A precise version of the question that, to our knowledge, is not fully settled: *for a given kagome magnet, with all symmetry-allowed $\mathsf J_{ij}$ (including anisotropic symmetric exchange and DM) up to several neighbour shells computed from first principles, what are the magnon Chern numbers and topological gaps, and how robust are they to the parameter uncertainty of the DFT exchange (choice of $U$, magnetic configuration used for the force theorem)?*

### Plan, step by step

1. **Benchmark LSWT.** Reproduce the lab results; then reproduce a literature kagome FM spectrum with published parameters (Cu(1,3-bdc) from Chisnell *et al.*). *Checkpoint:* the flat-band position $6JS$ at $D = 0$ and the gap at K $= 2\sqrt3 SD$ (Problem 22.7).
2. **Exchange from DFT.** For Co$_3$Sn$_2$S$_2$ (out-of-plane FM, small moment $\approx 0.3\,\mu_B$/Co reported) compute $\mathsf J_{ij}$ up to 5-6 shells with SOC. *Checkpoint:* the mean-field Curie temperature $T_C^{\rm MF} = \tfrac{S(S+1)}{3}\sum_jJ_{0j}$ should be within a factor 1.5-2 of the experimental $T_C$ (mean field overestimates).
3. **Classical ground state.** Verify the FM state is a minimum of the full classical energy (Luttinger-Tisza on the $\mathsf J(\mathbf k)$ matrix, [Chapter 23](ch23-frustration.md)); if Colpa fails, re-optimise.
4. **LSWT and topology.** Compute bands on a 3D $k$ mesh including interlayer couplings. For each $k_z$ plane compute Chern numbers; look for Weyl magnon points where they change.
5. **Observables.** $\kappa_{xy}(T)$ from Eq. (22.27) (3D version: sum over $k_z$), $S(\mathbf q,\omega)$ from Eq. (22.29) along paths accessible to neutrons.
6. **Uncertainty quantification.** Repeat with $U$ varied over a reasonable range and with exchanges from two magnetic reference states; report which topological statements are robust.
7. **Beyond LSWT (optional, strong paper).** Compute the leading $1/S$ (Hartree-Fock) renormalisation of the bands and the Landau damping from the Stoner continuum (metallic case) using the electronic Wannier Hamiltonian; ask whether the topological gaps exceed the linewidths.

### What makes it publishable

A first-principles, uncertainty-aware prediction of magnon Chern numbers and $\kappa_{xy}$ for a specific kagome magnet that experimentalists can test, with $S(\mathbf q,\omega)$ maps; or the demonstration that for a class of metallic kagome magnets damping washes out the topology. Figures: exchange vs distance, magnon bands with Chern numbers per $k_z$, Berry curvature maps, $\kappa_{xy}(T)$ with error bands, simulated neutron intensities.

### Risks, controls and how to know you are wrong

* The magnetic force theorem around a single reference state can be inaccurate for itinerant magnets; control by comparing two reference states and total-energy mapping.
* LSWT with a small moment ($S_{\rm eff} \ll 1$) is quantitatively unreliable; present robust qualitative statements (Chern numbers, ordering of bands) and treat absolute energies with caution.
* Sign conventions for DM and Berry curvature are easy to get wrong: verify that $D \to -D$ reverses all Chern numbers and that the total Chern number is zero.
* If your $\kappa_{xy}$ is dominated by the lowest band near $\Gamma$, check convergence of the $k$ mesh there.

### Starting point in this repository

Extend `code/labs/ch22_quantum_magnetism.py`: the `LSWT` class already accepts arbitrary $3\times3$ $\mathsf J_{ij}$ on arbitrary bonds; write a reader for your exchange file that produces the `bonds` list, add a third dimension to `fhs_chern` (loop over $k_z$), and reuse `kappa_xy`. The Wannier tooling of [Chapter 16](ch16-ab-initio-downfolding.md) provides the electronic side.

## Further reading

* A. Auerbach, *Interacting Electrons and Quantum Magnetism* (Springer, 1994): spin coherent states, Holstein-Primakoff and Schwinger bosons.
* T. Holstein and H. Primakoff, *Phys. Rev.* **58**, 1098 (1940).
* P. W. Anderson, *Phys. Rev.* **86**, 694 (1952); R. Kubo, *Phys. Rev.* **87**, 568 (1952): spin-wave theory of antiferromagnets.
* J. H. P. Colpa, *Physica A* **93**, 327 (1978): diagonalisation of the quadratic boson Hamiltonian.
* S. Toth and B. Lake, *J. Phys.: Condens. Matter* **27**, 166002 (2015): general LSWT (SpinW).
* E. Manousakis, *Rev. Mod. Phys.* **63**, 1 (1991): the square-lattice $S = 1/2$ antiferromagnet.
* A. W. Sandvik, *Phys. Rev. B* **56**, 11678 (1997): QMC energy and moment of the square-lattice antiferromagnet.
* D. P. Arovas and A. Auerbach, *Phys. Rev. B* **38**, 316 (1988): Schwinger-boson mean-field theory.
* A. V. Chubukov, S. Sachdev and T. Senthil, *J. Phys.: Condens. Matter* **6**, 8891 (1994): triangular-lattice antiferromagnet.
* M. E. Zhitomirsky and A. L. Chernyshev, *Rev. Mod. Phys.* **85**, 219 (2013): magnon decays.
* A. B. Harris, C. Kallin and A. J. Berlinsky, *Phys. Rev. B* **45**, 2899 (1992): kagome spin waves.
* M. Elhajal, B. Canals and C. Lacroix, *Phys. Rev. B* **66**, 014422 (2002): DM in kagome antiferromagnets.
* C. L. Henley, *Phys. Rev. Lett.* **62**, 2056 (1989); P. Chandra, P. Coleman and A. I. Larkin, *Phys. Rev. Lett.* **64**, 88 (1990): order by disorder and the $J_1$-$J_2$ nematic.
* H. Katsura, N. Nagaosa and P. A. Lee, *Phys. Rev. Lett.* **104**, 066403 (2010); R. Matsumoto and S. Murakami, *Phys. Rev. Lett.* **106**, 197202 (2011): magnon thermal Hall effect.
* Y. Onose *et al.*, *Science* **329**, 297 (2010): magnon Hall effect in Lu$_2$V$_2$O$_7$.
* A. Mook, J. Henk and I. Mertig, *Phys. Rev. B* **89**, 134409 (2014): topological magnons on the kagome lattice.
* R. Chisnell *et al.*, *Phys. Rev. Lett.* **115**, 147201 (2015); M. Hirschberger *et al.*, *Phys. Rev. Lett.* **115**, 106603 (2015): Cu(1,3-bdc).
* R. Shindou, R. Matsumoto, S. Murakami and J. Ohe, *Phys. Rev. B* **87**, 174427 (2013): Berry curvature of bosonic BdG bands.
* S. Nakatsuji, N. Kiyohara and T. Higo, *Nature* **527**, 212 (2015): Mn$_3$Sn.
* G. L. Squires, *Introduction to the Theory of Thermal Neutron Scattering* (Cambridge); S. W. Lovesey, *Theory of Neutron Scattering from Condensed Matter* (Oxford).
