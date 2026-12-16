# Chapter 24 — Quantum spin liquids

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch24-spin-liquids/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch24-spin-liquids/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - State what a quantum spin liquid is (and is not) in terms of long-range entanglement, fractionalised excitations and emergent gauge fields, and use the Lieb-Schultz-Mattis-Oshikawa-Hastings theorem to decide when a featureless gapped state is forbidden.
    - Build parton constructions (Abrikosov fermions, Schwinger bosons), derive the bond identities that turn the Heisenberg model into a mean-field problem, and identify the SU(2) gauge redundancy that produces Z$_2$, U(1) and SU(2) spin liquids; understand the idea of the projective symmetry group.
    - Solve the Kitaev honeycomb model exactly with Majorana fermions, derive its spectrum, phases, the field-induced Chern band and the half-quantised thermal Hall conductance, and map its gapped phase onto the toric code.
    - Compute anyon statistics and the topological entanglement entropy $\gamma = \ln\mathcal D$ for the toric code exactly, and know what it diagnoses.
    - Read the kagome Heisenberg antiferromagnet debate (gapped Z$_2$ versus gapless U(1) Dirac) without over-claiming, construct the [0,π] Dirac state, and judge experimental claims on herbertsmithite, $\alpha$-RuCl$_3$ and the triangular organics.

**Prerequisites:** Chapters [1](ch01-second-quantisation.md), [2](ch02-lattices-test-beds.md), [7](ch07-strong-coupling.md), [13](ch13-slave-particles.md), [22](ch22-quantum-magnetism.md), [23](ch23-frustration.md) · **Lab:** `code/labs/ch24_spin_liquids.py` · **Test beds:** kagome Heisenberg antiferromagnet (herbertsmithite), honeycomb Kitaev model ($\alpha$-RuCl$_3$, iridates), triangular lattice ($\kappa$-(BEDT-TTF)$_2$Cu$_2$(CN)$_3$, EtMe$_3$Sb[Pd(dmit)$_2$]$_2$), square-lattice toric code

Conventions: $\hbar = k_B = 1$ unless a formula is meant for comparison with experiment. Spin-1/2 operators $\mathbf S = \boldsymbol\sigma/2$. The Heisenberg model is $H = J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j$ with $J>0$ antiferromagnetic. The Kitaev model is written, as in Kitaev's paper and in the lab, with **Pauli matrices**: $H = -\sum_\gamma J_\gamma\sum_{\gamma\text{-bonds}}\sigma^\gamma_j\sigma^\gamma_k$; converting to $S = \sigma/2$ multiplies energies per bond by 1/4 ($K = 4J$ in the spin convention $H = -K\sum S^\gamma S^\gamma$). Kagome conventions are those of `scslib` (lattice constant 1, NN distance 1/2).

---

## 24.1 What a quantum spin liquid is

### 24.1.1 A negative definition is not enough

The oldest definition is negative: a quantum spin liquid (QSL) is a magnet with strong exchange $J$ that does not order — no Néel or spiral moment, no spin-glass freezing — down to $T\ll J$. That definition fails twice. First, a *valence-bond solid* (VBS), in which spins pair into singlets arranged in a crystal pattern, is also non-magnetic, yet it breaks lattice symmetry and is a conventional, short-range-entangled phase. Second, disorder can make any magnet look featureless.

The modern definition is positive. A QSL is a ground state of a spin system that

1. breaks no symmetry (spin rotation, lattice, time reversal unless stated), and
2. is **long-range entangled**: it cannot be deformed into a product state by a finite-depth local unitary circuit,

and, as consequences, has **fractionalised excitations** (spin-1/2 *spinons*, gauge-flux *visons*, Majorana fermions, anyons) coupled to an **emergent gauge field**. Gapped QSLs have topological order: a ground-state degeneracy on the torus that depends on topology, anyonic statistics, and a universal correction $-\gamma$ to the area law of entanglement (Section 24.6). Gapless QSLs (U(1) Dirac, spinon Fermi surface) have gapless fractionalised matter coupled to a deconfined gauge field.

### 24.1.2 The Lieb-Schultz-Mattis-Oshikawa-Hastings constraint

Why should a magnet without order be exotic at all? Because of a theorem. Consider a lattice with U(1) spin-rotation symmetry (conserved $S^z_{\rm tot}$) and translation symmetry, with spin $S$ per site and $n_s$ sites per unit cell. Lieb, Schultz and Mattis proved in 1D, and Oshikawa (by flux insertion) and Hastings (rigorously) extended to $d$ dimensions, that

> if $n_s S$ is half-odd-integer (an odd number of spin-1/2 per unit cell), the ground state cannot be simultaneously unique, gapped and symmetric.

The flux-insertion argument in one paragraph: put the system on a torus of $L_1\times L_2$ cells with $L_2$ odd, and adiabatically thread $2\pi$ of "spin flux" (a twist of the $S^z$-rotation boundary condition) through the hole along direction 1. The final Hamiltonian is gauge-equivalent to the initial one via the large gauge transformation $U = \exp[\frac{2\pi i}{L_1}\sum_j x_j(S^z_j + S)]$, where $x_j\in\{1,\dots,L_1\}$ is the cell coordinate of spin $j$. Translating by one cell shifts every $x_j$ by one (the spins that wrap around the boundary pick up $e^{2\pi i(S^z_j+S)} = 1$), so

$$
T_1UT_1^{-1} = U\,\exp\Big[-\frac{2\pi i}{L_1}\sum_j(S^z_j+S)\Big] = U\,e^{-2\pi i\,(S^z_{\rm tot}+SN)/L_1}.
$$

In the sector $S^z_{\rm tot} = 0$, with $N = n_sL_1L_2$, the phase is $e^{-2\pi i\,n_sSL_2}$: the state $U\vert\Psi_0\rangle$ has crystal momentum shifted by $2\pi n_sSL_2$, which is $\pi$ (mod $2\pi$) when $n_sS$ is half-odd and $L_2$ is odd. If the gap stayed open during the insertion, $U\vert\Psi_0\rangle$ would be a second low-energy state, orthogonal to $\vert\Psi_0\rangle$ because its momentum differs — so the system is either gapless, or symmetry-breaking (degenerate), or has a topological degeneracy.

!!! example "Kagome check"
    The kagome lattice has $n_s = 3$ spin-1/2 per unit cell, so $n_sS = 3/2$: the theorem applies. Herbertsmithite ZnCu$_3$(OH)$_6$Cl$_2$ (three Cu$^{2+}$ per kagome cell) therefore cannot have a featureless, unique, gapped ground state. If it neither orders nor breaks lattice symmetry, it is either gapless (e.g. a U(1) Dirac spin liquid) or topologically ordered (e.g. a Z$_2$ spin liquid). The honeycomb lattice ($n_s = 2$) is *not* constrained — and the Kitaev model has no spin-rotation symmetry anyway.

### 24.1.3 Resonating valence bonds

Anderson's 1973 proposal for the triangular antiferromagnet, revived in 1987 for the cuprates, was the **resonating-valence-bond** (RVB) state. Let $|c\rangle$ be a product of singlets $[ij] = (|\!\uparrow_i\downarrow_j\rangle - |\!\downarrow_i\uparrow_j\rangle)/\sqrt2$ covering every site once (a dimer covering $c$). The RVB state is

$$
|\mathrm{RVB}\rangle = \sum_{c} A_c\,|c\rangle ,
\tag{24.1}
$$

with amplitudes $A_c$ that do not single out a pattern. If $A_c$ favours short bonds, it is a short-range RVB; allowing long bonds with power-law amplitudes gives long-range RVB states that can be critical or even ordered.

Three facts make the RVB picture precise.

* **Spinons.** Breaking one singlet and separating the two spin-1/2 ends costs a finite energy that does *not* grow with separation if the background of resonating singlets can rearrange around them (a "liquid" of dimers). Each end carries $S = 1/2$ and no charge: a spinon. In a VBS the separation costs energy proportional to distance — confinement.
* **Visons.** For short-range RVB on a non-bipartite lattice, the number of dimers crossing a line, mod 2, is conserved by local dimer moves. A state that weights coverings with sign $(-1)^{\#\text{crossings}}$ of a cut ending at a plaquette is an excitation carrying Z$_2$ flux: a vison. This topological parity is also why the torus has four nearly degenerate sectors.
* **Quantum dimer models.** Rokhsar and Kivelson replaced the spins by orthogonal dimer coverings with Hamiltonian $H = \sum_p[-t(|\,=\,\rangle\langle\,\Vert\,| + \mathrm{h.c.}) + v(|\,=\,\rangle\langle\,=\,| + |\,\Vert\,\rangle\langle\,\Vert\,|)]$. At the RK point $v = t$ the equal-amplitude superposition of all coverings in a sector is an exact zero-energy ground state (each plaquette term is $t$ times a projector onto the antisymmetric combination, which annihilates the equal superposition). On the square lattice the RK point is a critical point between solids; on the triangular lattice Moessner and Sondhi showed it lies inside an extended gapped Z$_2$ RVB phase. On the kagome lattice the dimer model has an exactly solvable Z$_2$ point (Misguich, Serban and Pasquier).

The RVB wavefunction is hard to compute with directly. Parton constructions give the same states as Gutzwiller-projected Slater determinants and make the gauge structure explicit.

---

## 24.2 Parton constructions

### 24.2.1 Abrikosov (Schwinger) fermions

Write each spin-1/2 as a bilinear of two fermions $f_{i\uparrow}, f_{i\downarrow}$:

$$
\mathbf S_i = \frac12\sum_{\alpha\beta} f^\dagger_{i\alpha}\boldsymbol\sigma_{\alpha\beta}f_{i\beta},\qquad
n_i \equiv \sum_\alpha f^\dagger_{i\alpha}f_{i\alpha} = 1 .
\tag{24.2}
$$

The fermion Fock space per site is 4-dimensional (empty, $\uparrow$, $\downarrow$, doubly occupied); the constraint $n_i = 1$ selects the physical 2-dimensional spin space. Check $[S^x, S^y] = iS^z$: the operators $f^\dagger_\alpha f_\beta$ obey $[f^\dagger_\alpha f_\beta, f^\dagger_\gamma f_\delta] = \delta_{\beta\gamma}f^\dagger_\alpha f_\delta - \delta_{\alpha\delta}f^\dagger_\gamma f_\beta$, so the map $M\mapsto f^\dagger M f$ is a Lie-algebra homomorphism and the Pauli algebra carries over.

**The bond identity.** Define the bond operator $\hat\chi_{ij} = \sum_\alpha f^\dagger_{i\alpha}f_{j\alpha}$. Then, for $i\neq j$,

$$
\begin{aligned}
\hat\chi_{ij}\hat\chi_{ji}
&= \sum_{\alpha\beta}f^\dagger_{i\alpha}f_{j\alpha}f^\dagger_{j\beta}f_{i\beta}\\
&= \sum_{\alpha\beta}f^\dagger_{i\alpha}\big(\delta_{\alpha\beta}-f^\dagger_{j\beta}f_{j\alpha}\big)f_{i\beta}\\
&= n_i - \sum_{\alpha\beta}\big(f^\dagger_{i\alpha}f_{i\beta}\big)\big(f^\dagger_{j\beta}f_{j\alpha}\big),
\end{aligned}
$$

where in the last line we moved $f_{i\beta}$ two places to the left (two anticommutations, sign $+1$). Now use the completeness relation of Pauli matrices, $\sum_a\sigma^a_{\alpha\beta}\sigma^a_{\gamma\delta} = 2\delta_{\alpha\delta}\delta_{\beta\gamma} - \delta_{\alpha\beta}\delta_{\gamma\delta}$, which gives $\sum_{\alpha\beta}(f^\dagger_{i\alpha}f_{i\beta})(f^\dagger_{j\beta}f_{j\alpha}) = \tfrac12[4\,\mathbf S_i\cdot\mathbf S_j + n_in_j]$. Therefore

$$
\mathbf S_i\cdot\mathbf S_j = -\frac12\,\hat\chi_{ij}\hat\chi_{ji} + \frac{n_i}{2} - \frac{n_in_j}{4}
\;\xrightarrow{\,n=1\,}\; -\frac12\,\hat\chi^\dagger_{ij}\hat\chi_{ij} + \frac14 .
\tag{24.3}
$$

Check on two sites: the singlet has $\mathbf S_1\cdot\mathbf S_2 = -3/4$, so $\hat\chi^\dagger\hat\chi$ must be 2 on it; the triplet has $+1/4$, so $\hat\chi^\dagger\hat\chi = 0$ — a triplet cannot be written as a fermion hopping back and forth in a spin-symmetric way. The antiferromagnetic exchange *wants* fermion hopping.

A second identity uses the pairing operator $\hat\Delta_{ij} = f_{i\uparrow}f_{j\downarrow} - f_{i\downarrow}f_{j\uparrow}$ (a singlet pair): at $n=1$, $\mathbf S_i\cdot\mathbf S_j = -\frac12\hat\Delta^\dagger_{ij}\hat\Delta_{ij} + \frac14$ as well (Problem 24.2). Both channels are needed to see the full gauge structure.

**Mean-field theory.** Decouple Eq. (24.3) with $\chi_{ij} = \langle\hat\chi_{ij}\rangle$ and enforce the constraint on average with a Lagrange multiplier $\lambda_i$:

$$
H_{\rm MF} = \sum_{\langle ij\rangle}\Big[-\frac J2\big(\chi_{ji}\hat\chi_{ij} + \chi_{ij}\hat\chi_{ji}\big) + \frac J2\vert\chi_{ij}\vert^2\Big] + \sum_i\lambda_i(n_i - 1) + \text{(pairing terms)} .
\tag{24.4}
$$

This is a free-fermion problem with hopping $t_{ij} = -J\chi_{ji}/2$: the spinons move with an amplitude set by $J$, not by the electronic $t$. Self-consistency $\chi_{ij} = \langle\hat\chi_{ij}\rangle_{\rm MF}$ closes the loop. Taking the expectation value, $\langle H_{\rm MF}\rangle = \sum_{\langle ij\rangle}(-J/2)\vert\chi_{ij}\vert^2$ (each bond: $-J\vert\chi\vert^2 + J\vert\chi\vert^2/2$). This number, $e_{\rm MF}$, is what the lab compares between ansätze. It is *not* a variational energy of a spin state: the fermion state violates $n_i = 1$ locally. The physical trial state is the **Gutzwiller projection**

$$
|\Psi_{\rm spin}\rangle = P_G\,|\Psi_{\rm MF}\rangle ,\qquad P_G = \prod_i n_i(2-n_i),
$$

whose energy must be computed by variational Monte Carlo. Projected Fermi-sea states reproduce, for example, the Gutzwiller-projected nearest-neighbour RVB states of Eq. (24.1).

### 24.2.2 Schwinger bosons

Alternatively, write the spin with two bosons:

$$
\mathbf S_i = \frac12 b^\dagger_i\boldsymbol\sigma b_i,\qquad n^b_i = b^\dagger_{i\uparrow}b_{i\uparrow} + b^\dagger_{i\downarrow}b_{i\downarrow} = 2S .
\tag{24.5}
$$

Now any spin $S$ is allowed. The antiferromagnetic bond operator is $\hat A_{ij} = b_{i\uparrow}b_{j\downarrow} - b_{i\downarrow}b_{j\uparrow}$, and the identity (Arovas-Auerbach) is

$$
\mathbf S_i\cdot\mathbf S_j = -\frac12\hat A^\dagger_{ij}\hat A_{ij} + S^2 .
\tag{24.6}
$$

Check it for $S = 1/2$. The singlet is $\vert s\rangle = \hat A^\dagger_{12}\vert0\rangle/\sqrt2$. Compute $\hat A_{12}\hat A^\dagger_{12}\vert0\rangle$: the diagonal terms $b_{1\uparrow}b_{2\downarrow}b^\dagger_{2\downarrow}b^\dagger_{1\uparrow}\vert0\rangle = \vert0\rangle$ and $b_{1\downarrow}b_{2\uparrow}b^\dagger_{2\uparrow}b^\dagger_{1\downarrow}\vert0\rangle = \vert0\rangle$, while the cross terms vanish, so $\hat A\hat A^\dagger\vert0\rangle = 2\vert0\rangle$. Then $\hat A\vert s\rangle = \sqrt2\vert0\rangle$, $\hat A^\dagger\hat A\vert s\rangle = 2\vert s\rangle$, and Eq. (24.6) gives $-1 + 1/4 = -3/4$. ✓ A triplet is annihilated by $\hat A$, giving $+1/4$. ✓

The mean field $\mathcal A_{ij} = \langle\hat A_{ij}\rangle$ pairs bosons into singlets; the result is a gapped bosonic-spinon spin liquid if the spinon gap stays open, and **magnetic order** when it closes and $b$ condenses (the condensate $\langle b\rangle$ is the ordered moment's spinor). This makes Schwinger bosons natural near ordered phases. On the kagome lattice Sachdev used them to describe a Z$_2$ spin liquid adjacent to the $\mathbf q = 0$ and $\sqrt3\times\sqrt3$ orders of Chapter [23](ch23-frustration.md) (S. Sachdev, *Phys. Rev. B* **45**, 12377 (1992)). Note the pairing $\mathcal A_{ij}$ has charge 2 under the U(1) gauge transformation $b_i\to e^{i\theta_i}b_i$: whenever $\mathcal A_{ij}\neq0$ on bonds forming odd loops, the gauge group is reduced to Z$_2$.

### 24.2.3 The gauge redundancy and the SU(2) structure of fermionic partons

Equation (24.2) is invariant under $f_{i\alpha}\to e^{i\theta_i}f_{i\alpha}$: a local U(1) redundancy. For fermions at $n = 1$ there is more. Define the Nambu doublet

$$
\psi_i = \begin{pmatrix}\psi_{i1}\\ \psi_{i2}\end{pmatrix} = \begin{pmatrix} f_{i\uparrow}\\ f^\dagger_{i\downarrow}\end{pmatrix}.
$$

Then the spin operators are SU(2)-invariant functions of $\psi_i$:

* $S^z_i = \frac12(f^\dagger_{\uparrow}f_\uparrow - f^\dagger_\downarrow f_\downarrow) = \frac12(f^\dagger_\uparrow f_\uparrow + f_\downarrow f^\dagger_\downarrow - 1) = \frac12(\psi^\dagger_i\psi_i - 1)$, invariant under $\psi_i\to W_i\psi_i$, $W_i\in SU(2)$;
* $S^+_i = f^\dagger_\uparrow f_\downarrow = \psi^\dagger_{i1}\psi^\dagger_{i2} = \frac12\epsilon_{ab}\psi^\dagger_{ia}\psi^\dagger_{ib}$, invariant because $\epsilon_{ab}W_{aa'}W_{bb'} = \det(W)\,\epsilon_{a'b'} = \epsilon_{a'b'}$.

The constraints become the three generators of this SU(2):

$$
\psi^\dagger_i\tau^3\psi_i = n_i - 1 = 0,\qquad \psi^\dagger_i\tau^1\psi_i = f^\dagger_{i\uparrow}f^\dagger_{i\downarrow} + \mathrm{h.c.} = 0,\qquad \psi^\dagger_i\tau^2\psi_i = 0 .
\tag{24.7}
$$

The mean-field Hamiltonian with both hopping and singlet pairing takes the compact form

$$
H_{\rm MF} = -\frac{J}{2}\sum_{\langle ij\rangle}\big(\psi^\dagger_i u_{ij}\psi_j + \mathrm{h.c.}\big) + \sum_i\lambda^a_i\,\psi^\dagger_i\tau^a\psi_i,\qquad
u_{ij} = \begin{pmatrix}\chi^*_{ij} & \Delta_{ij}\\ \Delta^*_{ij} & -\chi_{ij}\end{pmatrix},
\tag{24.8}
$$

and under the gauge transformation $\psi_i\to W_i\psi_i$ the ansatz transforms as

$$
u_{ij}\;\to\; W_i\,u_{ij}\,W^\dagger_j .
\tag{24.9}
$$

Two ansätze related by Eq. (24.9) give the **same physical spin state after projection**, because $P_G$ commutes with $W_i$ (Eq. (24.7) generators annihilate the physical subspace). Concretely, the transformation $W_i = i\tau^2$ on every site maps $f_\uparrow\to f^\dagger_\downarrow$, $f_\downarrow\to -f^\dagger_\uparrow$, and changes a real hopping ansatz $\chi_{ij}\to-\chi_{ij}$. Flipping the sign of every hopping adds $\pi$ flux to every odd loop, so on the kagome lattice the ansätze $[\Phi_\triangle,\Phi_{\rm hex}]$ and $[\Phi_\triangle+\pi,\Phi_{\rm hex}]$ are the same state. The lab verifies the consequence: equal mean-field energies and a mirrored spectrum ($E_F\to -E_F$).

### 24.2.4 Gauge-invariant data: fluxes and the invariant gauge group

Because $u_{ij}$ is gauge-dependent, physical information sits in gauge-invariant combinations — the **Wilson loops**

$$
P_{\mathcal C} = u_{i_1i_2}u_{i_2i_3}\cdots u_{i_ni_1} .
\tag{24.10}
$$

For a pure-hopping ansatz, $u_{ij}\propto\tau^3$-diagonal and the U(1) part of $P_{\mathcal C}$ is the phase $e^{i\Phi_{\mathcal C}}$ of $\chi_{i_1i_2}\chi_{i_2i_3}\cdots$: the flux through $\mathcal C$ seen by the spinons.

The **invariant gauge group** (IGG) is the set of gauge transformations $\{W_i\}$ that leave a given ansatz unchanged. It classifies the low-energy gauge field:

* **SU(2):** e.g. the $\pi$-flux state on the square lattice, whose $u_{ij}$ can be chosen proportional to the identity times $i$ — any global $W$ leaves it invariant.
* **U(1):** pure hopping, so every $u_{ij}$ is a combination of $\tau^0$ and $\tau^3$ only, e.g. the kagome [0,π] state: $W_i = e^{i\theta\tau^3}$ leaves it invariant.
* **Z$_2$:** hopping plus pairing such that the Wilson loops through a site point in non-collinear directions in $\tau$-space: only $W_i = \pm1$ survive.

Fluctuations of $u_{ij}$ around the saddle point that are generated by the IGG are massless gauge bosons (for continuous IGG) or a discrete gauge field (Z$_2$). This is the *emergent gauge field* of the spin liquid: the redundancy is not physical, but its low-energy dynamics are.

---

## 24.3 Emergent gauge fields and the three families of spin liquids

### 24.3.1 Where the gauge field comes from

Write $\chi_{ij} = \vert\chi\vert e^{ia_{ij}}$ around a U(1) saddle point. Under $f_i\to e^{i\theta_i}f_i$, $a_{ij}\to a_{ij}+\theta_i-\theta_j$: $a_{ij}$ is a compact lattice vector potential, and $\lambda_i$ plays the role of the scalar potential $a_0$ (it enforces Gauss's law $n_i = 1$, i.e. one unit of gauge charge per site). Integrating out the high-energy spinons generates the lattice Maxwell action

$$
S_{\rm gauge} = \frac{1}{g^2}\int d\tau\sum\Big[(\partial_\tau a_{ij} - a_{0,i} + a_{0,j})^2 - K\cos(\text{curl}\,a)_{p}\Big] ,
$$

with the compactness ($a\equiv a + 2\pi$) built in. The bare action has no Maxwell term at all — the gauge field is "infinitely strongly coupled" at the lattice scale — and whatever stiffness it acquires comes from the matter. This is why the fate of a parton mean-field state is a question about strongly coupled gauge theory.

### 24.3.2 The three families

**Z$_2$ spin liquids.** If spinon pairing $\Delta_{ij}$ (fermions) or $\mathcal A_{ij}$ (bosons) condenses, the U(1) gauge field is Higgsed down to Z$_2$. A 2+1D Z$_2$ gauge theory has a stable deconfined phase. Its gapped excitations are: bosonic or fermionic spinons (Z$_2$ gauge charge "e"), visons (Z$_2$ flux "m"), and their bound state (with opposite exchange statistics to the spinon). The torus has $4$ degenerate ground states (two independent Z$_2$ fluxes through the two holes). The toric code of Section 24.5 is the simplest exactly solvable member.

**U(1) spin liquids.** With an unbroken U(1) IGG, the gauge field is a compact U(1) field. In 2+1D pure compact U(1) gauge theory is always confining (Polyakov): instantons (monopoles, events where $2\pi$ flux appears through a plaquette) proliferate, give the photon a mass and confine spinons into spin-1 or spin-0 bound states. The escape route is gapless matter: with $N_f$ flavours of two-component Dirac fermions, monopole operators acquire a large scaling dimension $\propto N_f$ and can become irrelevant. The resulting state is a **U(1) Dirac spin liquid** (algebraic spin liquid, QED$_3$ with $N_f$ flavours), a critical phase with power-law spin correlations at several momenta (M. Hermele, T. Senthil, M. P. A. Fisher, P. A. Lee, N. Nagaosa and X.-G. Wen, *Phys. Rev. B* **70**, 214437 (2004)). Whether $N_f = 4$ — the physical case on the kagome and triangular lattices — is large enough, and whether all symmetry-allowed monopoles are forbidden, is a lattice-specific question that has been studied actively. With a spinon *Fermi surface* (proposed for the triangular organics), the U(1) gauge field is overdamped by the Fermi sea, giving non-Fermi-liquid thermodynamics such as $C\propto T^{2/3}$ in the simplest Eliashberg-like treatment (Lee and Nagaosa; Chapter [33](ch33-transport-strange-metals.md)).

**Chiral spin liquids.** If time reversal is broken, the spinons can fill a Chern band and the gauge field acquires a Chern-Simons term. The result is a gapped state with chiral edge modes and anyons — Kalmeyer and Laughlin's bosonic $\nu = 1/2$ Laughlin state of spins is the prototype; the field-induced phase of the Kitaev model (Section 24.4.5) is a non-Abelian cousin.

### 24.3.3 Projective symmetry groups (the idea)

How many distinct Z$_2$ spin liquids are there with a given lattice symmetry? Wen's insight (X.-G. Wen, *Phys. Rev. B* **65**, 165113 (2002)) is that a symmetric *physical* state only requires the ansatz to be invariant *up to a gauge transformation*:

$$
u_{g(i)g(j)} = G_g(g(i))\,u_{ij}\,G^\dagger_g(g(j))\quad\text{for every lattice symmetry } g .
\tag{24.11}
$$

The set of all pairs $(G_g, g)$ forms the **projective symmetry group** (PSG), an extension of the symmetry group by the IGG. Different PSGs cannot be connected without a phase transition, so they label distinct spin liquids ("quantum orders").

The simplest example shows the logic. Take translations $T_1, T_2$ on a square lattice and IGG $=$ Z$_2$. Translations commute physically, $T_1T_2T_1^{-1}T_2^{-1} = 1$, but projectively the combination need only be an IGG element:

$$
G_{T_1}G_{T_2}G^{-1}_{T_1}G^{-1}_{T_2} = \eta_{12} \in \{+1,-1\}.
$$

$\eta_{12} = +1$: spinons see no flux per unit cell; $\eta_{12} = -1$: they see $\pi$ flux per unit cell, which forces a doubled *spinon* unit cell even though the spin state is translation invariant. The kagome [0,π] state of the lab is exactly such a case: the hexagon carries $\pi$ flux and the triangles 0, so a doubled cell is needed for the spinon Hamiltonian, but all gauge-invariant quantities are periodic in the original cell. The PSG classification of Z$_2$ states with fermionic spinons on the kagome lattice finds 20 symmetric states (Y.-M. Lu, Y. Ran and P. A. Lee, *Phys. Rev. B* **83**, 224413 (2011)); one of them, adjacent to the [0,π] Dirac state, figured prominently in the kagome debate.

!!! note "What the PSG gives you in practice"
    A PSG tells you how spinons transform under lattice symmetries, including fractional quantum numbers (e.g. $T_1T_2 = -T_2T_1$ acting on a single spinon). These *symmetry fractionalisation* patterns are measurable in principle: they constrain where the lower edge of the two-spinon continuum in $S(\mathbf q,\omega)$ can have minima, and they determine which monopole operators are symmetry-allowed in a U(1) state.

---

## 24.4 The Kitaev honeycomb model: an exact solution

### 24.4.1 The model

Put spin-1/2 on the honeycomb lattice and label the three bond directions $x, y, z$. The Kitaev model (A. Kitaev, *Ann. Phys.* **321**, 2 (2006)) is

$$
H_K = -J_x\sum_{x\text{-bonds}}\sigma^x_j\sigma^x_k - J_y\sum_{y\text{-bonds}}\sigma^y_j\sigma^y_k - J_z\sum_{z\text{-bonds}}\sigma^z_j\sigma^z_k .
\tag{24.12}
$$

Each site has exactly one bond of each type, and on each bond only the matching spin component couples. The interactions are maximally frustrated (*exchange* frustration, not geometric): $\sigma^x_1\sigma^x_2$ and $\sigma^y_1\sigma^y_3$ share site 1 and anticommute.

**Conserved plaquettes.** For each hexagon $p$ with sites $1\dots6$ define

$$
W_p = \sigma^{x}_1\sigma^{y}_2\sigma^{z}_3\sigma^{x}_4\sigma^{y}_5\sigma^{z}_6 ,
$$

where on each site we take the Pauli component of the bond that points *out of* the hexagon. Any bond term $\sigma^\gamma_j\sigma^\gamma_k$ either lies on the hexagon (then at each of its two sites it anticommutes with the outward component of $W_p$, two sign changes, so it commutes) or touches it at one site through the outward bond (same component, commutes) or not at all. So $[W_p, H_K] = 0$, $W_p^2 = 1$, $W_p = \pm1$. There are $N/2$ hexagons for $N$ spins, so the Hilbert space splits into $2^{N/2}$ flux sectors, each of dimension $\sim2^{N/2}$: still exponentially large, but a free-fermion problem as we now show.

### 24.4.2 Majorana representation

Represent each spin by four Majorana fermions $b^x_j, b^y_j, b^z_j, c_j$ ($\{\,\eta_\mu,\eta_\nu\} = 2\delta_{\mu\nu}$, $\eta^\dagger = \eta$):

$$
\sigma^\gamma_j = i\,b^\gamma_j c_j ,\qquad D_j \equiv b^x_jb^y_jb^z_jc_j = 1 \ \text{(physical subspace)}.
\tag{24.13}
$$

Four Majoranas span a 4-dimensional Fock space (two complex fermions); $D_j = \pm1$ splits it into two copies of the spin space. In the physical subspace the spin algebra holds: $(\sigma^\gamma)^2 = i^2 b^\gamma c b^\gamma c = -(-b^\gamma b^\gamma cc) = 1$, distinct $\sigma^\alpha,\sigma^\beta$ anticommute, and

$$
\sigma^x\sigma^y\sigma^z = (ib^xc)(ib^yc)(ib^zc) = -i\,b^xc\,b^yc\,b^zc = -i\,b^x(-b^y)b^zc = i\,D \to i ,
$$

using $cb^yc = -b^ycc = -b^y$. This matches $\sigma^x\sigma^y\sigma^z = i$ for Pauli matrices.

Now a bond term. For a $\gamma$-bond $(j,k)$,

$$
\sigma^\gamma_j\sigma^\gamma_k = (ib^\gamma_jc_j)(ib^\gamma_kc_k) = -b^\gamma_jc_jb^\gamma_kc_k = +b^\gamma_jb^\gamma_kc_jc_k = -i\,\hat u_{jk}\,c_jc_k,\qquad
\hat u_{jk}\equiv i\,b^\gamma_jb^\gamma_k ,
$$

where we anticommuted $c_j$ past $b^\gamma_k$ (one sign) and used $b_jb_k = -i\hat u_{jk}$. Hence

$$
H_K = \frac{i}{4}\sum_{j,k}A_{jk}\,c_jc_k,\qquad A_{jk} = 2J_{\gamma_{jk}}\hat u_{jk}\ (\text{and } A_{kj} = -A_{jk}),
\tag{24.14}
$$

where the double sum over ordered pairs counts each bond twice: $\frac i4(A_{jk}c_jc_k + A_{kj}c_kc_j) = \frac i2 A_{jk}c_jc_k = iJ\hat u_{jk}c_jc_k$, matching $-J\sigma^\gamma_j\sigma^\gamma_k$.

The crucial facts:

1. $\hat u_{jk}$ is Hermitian, $\hat u^2_{jk} = 1$, and it commutes with $H_K$ and with every other $\hat u$: each $b^\gamma_j$ appears in exactly one bond operator. So we may replace $\hat u_{jk}\to u_{jk} = \pm1$: **the $c$ Majoranas hop in a static Z$_2$ gauge field.**
2. $D_j$ anticommutes with $b^\gamma_j$ and $c_j$, so it flips the three $u_{jk}$ on bonds attached to $j$ and $c_j\to -c_j$: $D_j$ is the Z$_2$ gauge transformation, and the physical state is obtained by the projector $P = \prod_j(1+D_j)/2$.
3. The gauge-invariant content of $\{u_{jk}\}$ is the set of plaquette fluxes. With $j\in A$, $k\in B$ along each bond, $W_p = \prod_{(jk)\in\partial p}u_{jk}$ (Kitaev 2006: substitute $\sigma^z = -ib^xb^y$ and its cyclic partners, valid for $D_j = 1$, into $W_p$ and regroup the $b$'s bond by bond). That this product is gauge invariant is Problem 24.4; the lab checks the identification numerically, since the flux-free ED ground states have $\langle W_p\rangle = +1$ and match the $u_{jk} = +1$ Majorana energy.

For fixed $\{u\}$, $iA$ is a Hermitian, purely imaginary matrix; its eigenvalues come in pairs $\pm\varepsilon_m$. Writing $c = \sqrt2\sum_m(\phi_m a_m + \phi^*_m a^\dagger_m)$ in terms of the eigenvectors with $\varepsilon_m>0$ gives

$$
H_K = \sum_{m}\varepsilon_m\Big(a^\dagger_ma_m - \frac12\Big),\qquad
E_0(\{u\}) = -\frac12\sum_{\varepsilon_m>0}\varepsilon_m = -\frac14\sum_{\text{all eig}}\vert\varepsilon\vert .
\tag{24.15}
$$

### 24.4.3 The flux-free spectrum

Lieb's theorem on flux phases (E. H. Lieb, *Phys. Rev. Lett.* **73**, 2158 (1994)) implies that the ground state lies in the sector with $W_p = +1$ for all hexagons. Choose the gauge $u_{jk} = +1$ for $j\in A$, $k\in B$. Then the problem is translation invariant with a two-site unit cell. Using the lab's honeycomb ($\mathbf a_1 = (3/2, \sqrt3/2)$, $\mathbf a_2 = (3/2,-\sqrt3/2)$, NN distance 1; the $z$-bond connects A and B in the same cell, $x$ and $y$ bonds reach the B sites of cells $-\mathbf a_1$ and $-\mathbf a_2$), the Bloch matrix is

$$
h(\mathbf k) = \begin{pmatrix} 0 & i f(\mathbf k)\\ -if^*(\mathbf k) & 0\end{pmatrix},\qquad
f(\mathbf k) = 2\big(J_z + J_xe^{-i\mathbf k\cdot\mathbf a_1} + J_ye^{-i\mathbf k\cdot\mathbf a_2}\big),
\tag{24.16}
$$

with eigenvalues $\pm\vert f(\mathbf k)\vert$. Each $\mathbf k$ in the full Brillouin zone contributes one positive eigenvalue of $iA$, so $\varepsilon(\mathbf k) = \vert f(\mathbf k)\vert$ is the Majorana excitation energy (there are $N_c = N/2$ of them, i.e. one complex fermion per unit cell, as it should be for two Majoranas per cell), and

$$
\frac{E_0}{N} = -\frac{1}{2N}\sum_{\mathbf k\in BZ}\vert f(\mathbf k)\vert = -\frac14\big\langle\vert f(\mathbf k)\vert\big\rangle_{BZ}.
\tag{24.17}
$$

At the isotropic point $J_x = J_y = J_z = J$ this gives $E_0/N = -0.7873\,J$ (the lab reproduces $-0.78730$ on a $600\times600$ grid). In spin units, $H = -K\sum S^\gamma S^\gamma$, this is $-0.1968\,K$ per spin.

**Dirac Majoranas.** At $J_x = J_y = J_z$, $f(\mathbf k) = 2J(1 + e^{-i\mathbf k\cdot\mathbf a_1} + e^{-i\mathbf k\cdot\mathbf a_2})$ is the graphene structure factor; it vanishes at the zone corners K and K$'$, with $\vert f\vert\approx 3J\vert\mathbf q\vert$ (velocity $v = 3J$ in units of the NN distance). The spin model is a gapless Z$_2$ spin liquid with Dirac Majorana fermions.

**Phases.** The zero of $f$ requires three complex numbers of moduli $J_x, J_y, J_z$ to close a triangle, possible iff the triangle inequalities $\vert J_x\vert\le\vert J_y\vert+\vert J_z\vert$ etc. hold. Inside this triangle in parameter space (the **B phase**) the Majoranas are gapless; outside (three **A phases**) they are gapped, e.g. for $J_z > J_x + J_y$ the minimum of $\vert f\vert$ is at the $\mathbf k$ where both exponentials equal $-1$:

$$
\Delta_{\rm A} = 2\,(J_z - J_x - J_y) .
\tag{24.18}
$$

Figure 24.1 (middle) confirms Eq. (24.18) along $J_x = J_y = (1-J_z)/2$.

### 24.4.4 Fluxes are gapped excitations

Flipping one $u_{jk}$ creates fluxes in the two hexagons sharing the bond; the Majorana spectrum readjusts and the energy rises. The lab computes on a $24\times24$ torus: an adjacent flux pair costs $\Delta E = 0.264\,J$, and the "$\pi$ flux in every hexagon" configuration costs $0.067\,J$ per hexagon — both positive, as Lieb's theorem demands. Fluxes are static (they commute with $H_K$): in the pure Kitaev model a vison is an infinitely heavy particle. This makes the spin structure factor peculiar: $\sigma^\gamma_j = ib^\gamma_jc_j$ anticommutes with $\hat u_{jk}$ on the $\gamma$-bond at $j$, so acting with it flips that bond variable and creates fluxes in the two hexagons sharing the bond. Consequently $\langle\sigma^\alpha_i(t)\sigma^\beta_j(0)\rangle$ vanishes unless $i = j$, or $i,j$ are nearest neighbours on an $\alpha$-bond with $\alpha = \beta$ (G. Baskaran, S. Mandal and R. Shankar, *Phys. Rev. Lett.* **98**, 247201 (2007)): the static spin correlations are strictly short-ranged even though the Majoranas are gapless. The dynamical structure factor is a broad continuum above a flux gap — the signature looked for in neutron scattering on $\alpha$-RuCl$_3$.

### 24.4.5 A magnetic field: Chern bands, Ising anyons and the half-quantised thermal Hall effect

A field $\mathbf h$ breaks time reversal. At third order in perturbation theory it generates the three-spin term

$$
H_\kappa = -\kappa\sum_{(jkl)}\sigma^x_j\sigma^y_k\sigma^z_l,\qquad \kappa\sim\frac{h_xh_yh_z}{\Delta_v^2},
\tag{24.19}
$$

with $\Delta_v$ of order the flux gap (Kitaev 2006, up to a numerical factor), summed over the paths $j$-$k$-$l$ of two bonds of different types meeting at $k$. In Majoranas it is again quadratic (Problem 24.5): $\sigma^x_j\sigma^y_k\sigma^z_l \propto \hat u_{jk}\hat u_{kl}\,c_jc_l$, a **second-neighbour Majorana hopping** with an imaginary amplitude, i.e. Haldane's model for Majoranas. In the flux-free gauge the Bloch matrix acquires a diagonal mass term $\pm\Delta(\mathbf k)\tau^3$ with $\Delta(\mathbf k) = 4\kappa[\sin(\mathbf k\cdot\mathbf n_1) - \sin(\mathbf k\cdot\mathbf n_2) + \sin(\mathbf k\cdot(\mathbf n_2-\mathbf n_1))]$ for appropriate bond vectors $\mathbf n_{1,2}$; at K its magnitude is $4\kappa\cdot\frac{3\sqrt3}{2}$, so

$$
\Delta_K = 6\sqrt3\,\kappa .
\tag{24.20}
$$

The lab finds $\Delta_K = 0.207846, 0.519615, 1.039230$ for $\kappa = 0.02, 0.05, 0.10$, equal to $6\sqrt3\kappa$ to 10 digits, and the same value as the minimum gap of a $12\times12$ torus (so the gap sits at K). The mass has opposite signs at K and K$'$ (because $\Delta(-\mathbf k) = -\Delta(\mathbf k)$), so the lower Majorana band carries **Chern number** $\nu = \pm1$ — the lab's Fukui-Hatsugai-Suzuki calculation gives $\nu = +1.0000$ for $\kappa = +0.05$ and $-1.0000$ for $\kappa = -0.05$.

Kitaev's "16-fold way" states that a Z$_2$ gauge theory coupled to Majoranas with Chern number $\nu$ has anyon content determined by $\nu$ mod 16. For odd $\nu$ the vortex (flux) binds an unpaired Majorana zero mode and is a **non-Abelian Ising anyon** $\sigma$ with quantum dimension $\sqrt2$; fusion rules $\sigma\times\sigma = 1 + \psi$, $\psi\times\psi = 1$, $\sigma\times\psi = \sigma$. For $\nu = 0$ we get the Abelian toric code (Section 24.5).

A Chern number $\nu$ of a Majorana band implies $\nu$ chiral **Majorana** edge modes, i.e. a chiral central charge $c = \nu/2$. Each chiral mode carries an energy current $J_E = c\,\frac{\pi}{12}\,T^2$ (in units $\hbar = k_B = 1$; derived in Problem 24.6), so

$$
\frac{\kappa_{xy}}{T} = c\,\frac{\pi}{6}\frac{k_B^2}{\hbar} = \frac{\nu}{2}\,\frac{\pi}{6}\frac{k_B^2}{\hbar}\quad\text{(per layer)} .
\tag{24.21}
$$

Half of the quantum $\pi k_B^2/(6\hbar)$ of an integer quantum Hall edge: this is the "half-quantised thermal Hall effect" that experiments on $\alpha$-RuCl$_3$ have looked for (Section 24.8.2).

!!! warning "Common mistake"
    $\kappa_{xy}/T$ quantisation is a statement about the *edge* in the limit $T\to0$ with the bulk gapped and phonons decoupled. In a real material, heat is carried by phonons, which can (i) dominate $\kappa_{xx}$, (ii) themselves have a Hall response, and (iii) equilibrate with the edge modes — which is in fact *needed* to observe a quantised value in a bulk thermal measurement (Vinkler-Aviv and Rosch; Ye, Halász, Savary and Balents argued this in 2018). A plateau at the right height is evidence, not proof.

---

## 24.5 Anyons and the toric code

### 24.5.1 The model

Put qubits on the edges of a square lattice. For each vertex $v$ (star) and each plaquette $p$ define

$$
A_v = \prod_{e\ni v}X_e,\qquad B_p = \prod_{e\in\partial p}Z_e,\qquad
H_{\rm TC} = -J_e\sum_vA_v - J_m\sum_pB_p .
\tag{24.22}
$$

A star and a plaquette share either zero or two edges, so $[A_v, B_p] = 0$: all terms commute, and the ground state has $A_v = B_p = +1$ everywhere.

**Ground-state degeneracy on a torus.** For an $L\times L$ torus there are $n = 2L^2$ qubits, $L^2$ stars and $L^2$ plaquettes, with two relations $\prod_vA_v = 1$ and $\prod_pB_p = 1$ (each edge appears twice). Independent constraints: $2L^2 - 2$. The ground space has dimension $2^{n-(2L^2-2)} = 4$. The four states are distinguished by the eigenvalues of the two **non-contractible Wilson loops** $W^Z_{1,2} = \prod_{e\in\mathcal C_{1,2}}Z_e$ along the two cycles — which commute with $H$ but cannot be written as products of $B_p$. No local operator distinguishes the four states: topological degeneracy.

### 24.5.2 Excitations and statistics

* A string of $Z$ operators along a path on the lattice anticommutes with $A_v$ at its two ends: it creates two **e** particles (gauge charges); each violated star raises the energy by $2J_e$.
* A string of $X$ operators on edges crossed by a path on the dual lattice creates two **m** particles (fluxes) at the end plaquettes.
* $\epsilon = e\times m$.

**Mutual statistics.** Create an $m$ at plaquette $p_0$ and an $e$ nearby. Move $e$ around a closed loop $\mathcal C$ enclosing $p_0$. The operator applied is $\prod_{e\in\mathcal C}Z_e = \prod_{p\in\text{inside}}B_p$ (the interior edges appear twice). Acting on the state with $B_{p_0} = -1$ and all other $B_p = +1$ inside, it gives $-1$. So braiding $e$ around $m$ gives a phase $-1$: they are mutual semions. The same argument with an $\epsilon$ exchanged with itself (a $2\pi$ rotation of a composite of $e$ and $m$ is one braid of $e$ around $m$) gives a self-statistics $-1$: **$\epsilon$ is a fermion** made of two bosons. In spin-liquid language: $e$ = spinon (here bosonic), $m$ = vison, $\epsilon$ = fermionic spinon. Which of $e$ and $\epsilon$ carries spin $1/2$ depends on the realisation; Schwinger-boson and Abrikosov-fermion Z$_2$ spin liquids can be the same phase with the roles exchanged.

The quantum dimensions are all 1, so the total quantum dimension is

$$
\mathcal D = \sqrt{\sum_a d_a^2} = \sqrt{1+1+1+1} = 2 .
$$

### 24.5.3 The toric code inside the Kitaev model

In the A phase $J_z\gg J_x, J_y$, each $z$-bond is in its low-energy doublet $\{\vert\!\uparrow\uparrow\rangle, \vert\!\downarrow\downarrow\rangle\}$, an effective qubit. The $x$- and $y$-bond terms flip these doublets to the high-energy space. The first non-constant term in degenerate perturbation theory appears at fourth order, from going around a hexagon through its two $x$- and two $y$-bonds, and is a product of four effective Pauli operators on the four $z$-dimers around a hexagon:

$$
H_{\rm eff} = -\frac{J_x^2J_y^2}{16\,J_z^3}\sum_pQ_p ,
\tag{24.23}
$$

(Kitaev 2006), which after a site-dependent basis rotation is exactly the toric code with $J_e = J_m$ on the square lattice formed by the $z$-dimers. The B-phase-to-A-phase transition at $J_z = J_x+J_y$ is where the Majorana gap of Eq. (24.18) closes.

---

## 24.6 Topological entanglement entropy

For a gapped ground state and a region $A$ with smooth boundary of length $L$, the von Neumann entropy of the reduced density matrix obeys

$$
S_A = -\mathrm{Tr}\,\rho_A\ln\rho_A = \alpha L - \gamma + O(1/L),\qquad \gamma = \ln\mathcal D ,
\tag{24.24}
$$

where $\alpha$ is non-universal and $\gamma$ is universal (Kitaev and Preskill; Levin and Wen, both *Phys. Rev. Lett.* **96** (2006), pages 110404 and 110405). Trivial phases have $\gamma = 0$; the toric code and any Z$_2$ spin liquid $\gamma = \ln2$; the Ising (non-Abelian Kitaev) phase also $\gamma = \ln2$ since $\mathcal D^2 = 1 + 1 + (\sqrt2)^2 = 4$; the chiral $\nu = 1/2$ bosonic Laughlin (Kalmeyer-Laughlin) state $\gamma = \frac12\ln2$.

**Exact derivation for the toric code.** Write the ground state as $\vert\Psi\rangle\propto\prod_v(1+A_v)\vert0\cdots0\rangle$ (all $Z_e = +1$; the $B_p$ are automatically $+1$ on this state; one fixes the torus sector with the Wilson loops). Expanding the product, $\vert\Psi\rangle$ is the equal-weight sum of $g\vert0\rangle$ over all elements $g$ of the group $\mathcal G$ generated by the $A_v$. Classify stars relative to a region $A$ of edges: *inside* (all four edges in $A$), *outside*, and *cut* ($n_{\rm cut}$ of them). The Schmidt decomposition is labelled by the action of the cut stars on $A$. There are $2^{n_{\rm cut}}$ subsets of cut stars, but one combination acts trivially: the product of all stars that touch $A$ (inside and cut) is the identity on $A$, because every edge of $A$ has both endpoint stars in that set ($X^2 = 1$). The product of the $A$-parts of all cut stars therefore equals a product of inside stars, which is absorbed into the $A$-internal sum. Hence $2^{n_{\rm cut}-1}$ equally weighted, orthogonal Schmidt states, and

$$
S_A = (n_{\rm cut} - 1)\ln2 .
\tag{24.25}
$$

The "$-1$" is $-\gamma$: it comes from a *global* constraint along the whole boundary, which no local modification removes.

**Isolating $\gamma$.** In a real calculation (DMRG, PEPS, VMC) the area-law coefficient is unknown and corners contribute constants. The Kitaev-Preskill construction divides a disc into three sectors $A, B, C$ meeting at a point and forms

$$
S_{\rm topo} = S_A + S_B + S_C - S_{AB} - S_{BC} - S_{CA} + S_{ABC} = -\gamma ,
\tag{24.26}
$$

in which every boundary segment and every corner appears with total coefficient zero. Levin and Wen use instead a difference of annuli. A third route, used in DMRG on cylinders, is to compute $S$ for cuts of increasing circumference $L_y$ and extrapolate $S(L_y) = \alpha L_y - \gamma$ to $L_y = 0$; one must also make sure to select a minimally entangled ground state, otherwise the result depends on the sector.

The lab computes Eqs. (24.25) and (24.26) exactly for the 16×16 toric code (Figure 24.3): $S_A = n_{\rm cut} - 1$ bits for five discs, and $S_{\rm topo} = -1$ bit for three sizes of the Kitaev-Preskill disc, while a product state gives 0.

!!! warning "Common mistake"
    A non-zero $\gamma$ extracted from a fit is easily produced by finite circumference, by a symmetry-broken state with degenerate partners, or by a wrong choice of ground state on the cylinder. Conversely, gapless states (the U(1) Dirac spin liquid) have additional universal, possibly logarithmic, corrections, and Eq. (24.24) does not apply. Treat a fitted $\gamma\approx\ln2$ as consistent with Z$_2$ topological order only when the gap, the absence of order, and the stability of $\gamma$ under changes of geometry are also established.

---

## 24.7 The kagome Heisenberg antiferromagnet

### 24.7.1 Why kagome

The classical kagome Heisenberg antiferromagnet $H = J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j$ has an extensively degenerate ground-state manifold: any configuration with $\mathbf S_1+\mathbf S_2+\mathbf S_3 = 0$ on every triangle (Chapter [23](ch23-frustration.md)). For $S = 1/2$ the quantum problem has no small parameter. Exact diagonalisation on up to 48 sites, DMRG on cylinders, variational Monte Carlo with projected partons, tensor networks and series expansions have all been applied. The ground-state energy is now known accurately — DMRG and other methods give about $-0.438\,J$ per site (S. Yan, D. A. Huse and S. R. White, *Science* **332**, 1173 (2011); S. Depenbrock, I. P. McCulloch and U. Schollwöck, *Phys. Rev. Lett.* **109**, 067201 (2012)) — but the *nature* of the state has been debated for over a decade. LSM-Oshikawa-Hastings tells us the options for a symmetric state: gapped topological order or gaplessness.

### 24.7.2 The U(1) Dirac candidate: the [0,π] state

Hastings (*Phys. Rev. B* **63**, 014413 (2000)) and Ran, Hermele, Lee and Wen (*Phys. Rev. Lett.* **98**, 117205 (2007)) studied real nearest-neighbour hopping ansätze with flux $\Phi_\triangle$ through each triangle and $\Phi_{\rm hex}$ through each hexagon. Since a unit cell contains two triangles and one hexagon, the flux per unit cell is $2\Phi_\triangle + \Phi_{\rm hex}$; with $\Phi_{\rm hex} = \pi$ the spinon unit cell must be doubled. For a real ansatz with $\vert\chi_{ij}\vert = \chi$,

$$
H_{\rm MF} = -t\sum_{\langle ij\rangle,\sigma}s_{ij}\big(f^\dagger_{i\sigma}f_{j\sigma} + \mathrm{h.c.}\big),\qquad s_{ij} = \pm1,\qquad \prod_{\triangle}s = e^{i\Phi_\triangle},\ \prod_{\rm hex}s = e^{i\Phi_{\rm hex}},
\tag{24.27}
$$

at half filling (one fermion per site, i.e. 3 of the 6 bands of the doubled cell filled per spin). The magnitude $t = J\chi/2$ only sets the energy scale; for uniform $\vert\chi\vert$ the self-consistency only fixes $\chi$ from the occupied eigenvectors, which do not depend on $t$. The four inequivalent real patterns are [0,0], [π,0], [0,π], [π,π], and by the SU(2) argument of Section 24.2.3 only two are physically distinct: [0,0]$\equiv$[π,0] and [0,π]$\equiv$[π,π].

The lab enumerates all $2^{12}$ sign patterns on the 12 bonds of the doubled cell and finds exactly these four uniform flux patterns. Its results (Figure 24.2):

| ansatz | $\vert\chi_{ij}\vert$ | $e_{\rm MF}$ ($J$/site) | $E_F$ ($t$) | DOS at $E_F$ |
|---|---|---|---|---|
| [0,0] | 0.4321-0.4323 | $-0.1868$ | $+0.4679$ | 0.140 |
| [π,0] | 0.4321-0.4323 | $-0.1868$ | $-0.4679$ | 0.140 |
| [0,π] | 0.4428 | $-0.1960$ | $+0.7314$ | 0.006 |
| [π,π] | 0.4428 | $-0.1960$ | $-0.7314$ | 0.006 |

* **[0,0]** has a spinon Fermi surface (finite DOS at $E_F$; the small spread of $\vert\chi\vert$ comes from the finite $k$-grid).
* **[0,π]** has the lower mean-field energy, the Fermi level exactly at band touchings. A Nelder-Mead search finds exactly two touchings between bands 3 and 4 in the doubled-cell zone, at reduced coordinates $(0.5, 0.25)$ and $(0.5, 0.75)$, at energy $(\sqrt3-1)t = 0.732051\,t$, and the gap grows linearly away from them ($0.00513, 0.01026, 0.02052$ for displacements $0.001, 0.002, 0.004$ in reduced units). Two Dirac nodes times two spin species: $N_f = 4$ two-component Dirac fermions coupled to a U(1) gauge field. This is the **U(1) Dirac spin liquid** (also called algebraic spin liquid).

After Gutzwiller projection Ran *et al.* found an energy of about $-0.429\,J$ per site for the [0,π] state, close to but above the DMRG value — remarkable for a wavefunction with no free parameters, and the reason this state is taken seriously. Later VMC work (Y. Iqbal, F. Becca, S. Sorella and D. Poilblanc, *Phys. Rev. B* **87**, 060405 (2013)) found the projected Dirac state to be locally stable against opening Z$_2$ gaps, with Lanczos-improved energies close to DMRG.

### 24.7.3 The Z$_2$ candidate

Yan, Huse and White's DMRG on wide cylinders (2011) found a singlet ground state with a finite spin gap of order 0.1 $J$, no order, and short correlation lengths, interpreted as a gapped Z$_2$ spin liquid. Depenbrock, McCulloch and Schollwöck (2012) and H.-C. Jiang, Z. Wang and L. Balents (*Nature Phys.* **8**, 902 (2012)) extracted a topological entanglement entropy consistent with $\gamma = \ln 2$. Z$_2$ states close to [0,π] in the PSG classification (Lu, Ran and Lee 2011), and Schwinger-boson Z$_2$ states (Sachdev 1992), are natural candidates for this phase.

### 24.7.4 The current state of the debate (stated cautiously)

Subsequent work moved the balance. DMRG with flux insertion on cylinders (Y.-C. He, M. P. Zaletel, M. Oshikawa and F. Pollmann, *Phys. Rev. X* **7**, 031020 (2017)) found spectral flow and finite-size behaviour consistent with Dirac cones, and tensor-network calculations (H. J. Liao *et al.*, *Phys. Rev. Lett.* **118**, 137202 (2017)) found evidence for a gapless state. Large-scale ED (A. M. Läuchli, J. Sudan and R. Moessner, *Phys. Rev. B* **100**, 155142 (2019)) gives the low-lying spectra on clusters up to 48 sites and highlights how strong the finite-size effects are. A fair summary as of this writing:

* the energy is known to about $10^{-3}J$, so the candidates are separated by tiny energy differences, comparable to typical finite-size and truncation errors;
* the gapped Z$_2$ interpretation of the early DMRG and the gapless Dirac interpretation are both still argued for in the literature, with the Dirac picture gaining support from several methods since about 2017;
* small perturbations ($J_2$, $J_3$, Dzyaloshinskii-Moriya, Ising anisotropy) can tip the balance and induce chiral spin liquids or magnetic order.

**Do not state either as settled.** Before using either assumption in a materials paper, search arXiv for the latest work (kagome Heisenberg antiferromagnet Dirac, Z$_2$, DMRG, VMC, neural-network states).

!!! example "Kagome check — what the debate means for experiments"
    A U(1) Dirac spin liquid predicts gapless excitations, $C\propto T^2$, power-law correlations and $1/T_1\propto T^{\eta}$-type NMR power laws (with exponents that are not known exactly), and a two-spinon continuum with minima at specific momenta fixed by the PSG. A gapped Z$_2$ state predicts activated $C$ and $1/T_1$ below a spin gap of order a few percent of $J$, and vison excitations visible only indirectly. Real kagome materials add DM interactions, anisotropy and disorder; on the scale of these tiny energy differences they matter.

---

## 24.8 Experiments

### 24.8.1 Herbertsmithite ZnCu$_3$(OH)$_6$Cl$_2$

Herbertsmithite (synthesised as a pure kagome compound by M. P. Shores, E. A. Nytko, B. M. Bartlett and D. G. Nocera, *J. Am. Chem. Soc.* **127**, 13462 (2005)) has Cu$^{2+}$ $S = 1/2$ kagome planes separated by non-magnetic Zn layers, with $J$ commonly estimated at about 17 meV ($\approx 190$ K). It shows no magnetic order or freezing down to tens of mK in muon spin rotation (P. Mendels *et al.*, *Phys. Rev. Lett.* **98**, 077204 (2007)) and susceptibility (J. S. Helton *et al.*, *Phys. Rev. Lett.* **98**, 107204 (2007)), and inelastic neutron scattering on single crystals revealed a broad continuum of spin excitations rather than magnons (T.-H. Han *et al.*, *Nature* **492**, 406 (2012)). The complications:

* **Cu/Zn site disorder:** a fraction of the interlayer Zn sites are occupied by Cu (estimates of order 15% appear in the literature); these nearly free spins dominate low-$T$ susceptibility and specific heat.
* **DM interaction:** ESR estimates a DM vector of several percent of $J$ (A. Zorko *et al.*, *Phys. Rev. Lett.* **101**, 026405 (2008)); numerical work suggests that a DM component above about $0.1J$ would induce $\mathbf q = 0$ order (O. Cépas, C. M. Fong, P. W. Leung and C. Lhuillier, *Phys. Rev. B* **78**, 140405 (2008)).
* **Gapped or gapless?** $^{17}$O NMR was interpreted as a small spin gap in the intrinsic kagome response (M. Fu, T. Imai, T.-H. Han and Y. S. Lee, *Science* **350**, 655 (2015)), while later NMR work argued for a gapless ground state (P. Khuntia *et al.*, *Nature Phys.* **16**, 469 (2020)). This mirrors the theoretical debate and is not resolved.

### 24.8.2 $\alpha$-RuCl$_3$ and the thermal Hall controversy

Jackeli and Khaliullin (*Phys. Rev. Lett.* **102**, 017205 (2009)) showed that edge-sharing octahedra of heavy $d^5$ ions with strong spin-orbit coupling give $j_{\rm eff} = 1/2$ moments whose superexchange contains a large bond-dependent Kitaev term, because the two Cu-O-Cu-like exchange paths for the isotropic part interfere destructively. $\alpha$-RuCl$_3$ became the leading candidate (K. W. Plumb *et al.*, *Phys. Rev. B* **90**, 041112 (2014)). At zero field it orders in a zigzag pattern at $T_N\approx7$ K, because of additional Heisenberg and off-diagonal ($\Gamma$, $\Gamma'$) couplings; neutron scattering shows a continuum above the magnons that has been interpreted as "proximate Kitaev" physics (A. Banerjee *et al.*, *Nature Mater.* **15**, 733 (2016)). An in-plane field of roughly 7-8 T suppresses the order.

In the field-induced disordered regime, Y. Kasahara *et al.* (*Nature* **559**, 227 (2018)) reported a plateau of $\kappa_{xy}/T$ close to the half-quantised value of Eq. (24.21), and T. Yokoi *et al.* (*Science* **373**, 568 (2021)) reported that the sign depends on the in-plane field direction in the way expected for a Kitaev chiral spin liquid. Other groups found that $\kappa_{xy}$ is sample-dependent and not robustly quantised (e.g. J. A. N. Bruin *et al.*, *Nature Phys.* **18**, 401 (2022)), and alternative explanations attribute the signal to topological magnons or phonons (e.g. P. Czajka *et al.*, *Nature Mater.* **22**, 36 (2023)). The status, at the time of writing, is that the half-quantised plateau has not been established as a reproducible, sample-independent property. The lesson for theorists: compute $\kappa_{xy}$ for *all* candidate carriers (Majoranas, magnons in the polarised phase, phonons with spin-lattice coupling), not just for the one you like.

### 24.8.3 Triangular-lattice organics

$\kappa$-(BEDT-TTF)$_2$Cu$_2$(CN)$_3$ is a Mott insulator of molecular dimers on a nearly isotropic triangular lattice with $J\sim250$ K. Y. Shimizu, K. Miyagawa, K. Kanoda, M. Maesato and G. Saito (*Phys. Rev. Lett.* **91**, 107001 (2003)) found no magnetic order by NMR down to 32 mK. EtMe$_3$Sb[Pd(dmit)$_2$]$_2$ is a similar dimer Mott insulator. Specific-heat and thermal-conductivity measurements (S. Yamashita *et al.*, *Nature Phys.* **4**, 459 (2008); M. Yamashita *et al.*, *Science* **328**, 1246 (2010)) suggested gapless excitations, including a residual linear term $\kappa_{xx}/T$ in the dmit salt that was interpreted as itinerant spinons — a spinon Fermi surface. Later thermal-conductivity measurements by two groups did not find the residual term (P. Bourgeois-Hope *et al.*, *Phys. Rev. X* **9**, 041051 (2019); J. M. Ni *et al.*, *Phys. Rev. Lett.* **123**, 247204 (2019)), and for the Cu$_2$(CN)$_3$ salt evidence for a gapped, possibly valence-bond-ordered low-temperature state has been reported (B. Miksch *et al.*, *Science* **372**, 276 (2021)). These materials sit close to the Mott transition (Chapter [25](ch25-mott-physics.md)), so ring exchange (Chapter [7](ch07-strong-coupling.md)) is important; that is the physical motivation for the spinon-Fermi-surface proposal.

### 24.8.4 How to identify a spin liquid: a checklist

No single measurement proves a QSL. A credible case combines:

1. **Absence of order and freezing** down to $T\ll J$: zero-field $\mu$SR (no oscillations, no static fields), NMR line widths, neutron Bragg peaks, ac susceptibility. Quote the frustration ratio $f = \vert\Theta_{\rm CW}\vert/T_N$ only as a first hint.
2. **Fractionalisation in spectra:** a continuum in $S(\mathbf q,\omega)$ that persists to low energy, with a lower edge consistent with two-spinon kinematics. Disorder and magnon decay (Chapter [22](ch22-quantum-magnetism.md)) also make continua.
3. **Thermodynamics with the right power law:** $C(T)$, $1/T_1(T)$ (gapless: power laws; gapped: activation). Subtract nuclear Schottky and orphan-spin contributions carefully.
4. **Transport of fractionalised heat carriers:** $\kappa_{xx}/T$ residual (itinerant gapless), quantised $\kappa_{xy}/T$ (chiral). Separate phonons using field and sample dependence.
5. **Materials control:** site disorder, stoichiometry and sample dependence. "Disorder-induced mimicry" of a spin liquid is a real effect (Z. Zhu, P. A. Maksimov, S. R. White and A. L. Chernyshev, *Phys. Rev. Lett.* **119**, 157201 (2017), for YbMgGaO$_4$).
6. **A Hamiltonian.** Fit exchanges independently — e.g. from spin waves in the field-polarised phase, or from first principles (Chapter [16](ch16-ab-initio-downfolding.md)) — and check that the fitted model has a QSL ground state in reliable numerics. Without this step one cannot say *which* spin liquid.

---

## 24.9 Worked examples

### Worked example 24.1 — The flux-free energy of the Kitaev model on a 3×3 torus

**Task.** Check, on the 18-spin torus, that the exact ground state is in the flux-free sector and that its energy equals the Majorana prediction.

**Step 1.** Build $H_K$ directly from Pauli strings ($2^{18} = 262144$ states) and find the lowest four states with Lanczos. The lab finds $E_0 = -14.2915026221\,J$, three-fold degenerate.

**Step 2.** Measure each $W_p$ in each ground state: all equal $+1.000$. This is Lieb's theorem at work on a finite torus.

**Step 3.** On a torus the gauge field has two global Z$_2$ holonomies, implemented as periodic/antiperiodic boundary conditions (twists $s_1, s_2 = \pm1$) for the Majoranas. Compute Eq. (24.15) for the four twists and both fermion parities (the odd-parity state costs the smallest $\varepsilon_m$). The minimum over these 8 candidates closest to $E_0$ is the twist $(-1,+1)$, even parity: $-14.2915026221\,J$ — identical to 10 digits.

**Interpretation.** The three-fold degeneracy is the finite-size remnant of the topological sectors; in the gapless B phase there is no exact topological degeneracy in the thermodynamic limit (the lab's $24\times24$ torus shows a spread of $0.127\,J$ between sectors). The parity constraint (the projector $P$ allows only one fermion parity per gauge sector) is why both parities must be considered.

### Worked example 24.2 — Why the [0,π] Fermi level sits at a Dirac point

**Task.** Show that half filling of the [0,π] state is exactly at the band touchings.

**Step 1.** Count states: the doubled cell has 6 sites, so 6 bands per spin; half filling (one fermion per site with two spin species) is 3 bands per spin.

**Step 2.** The lab finds bands 3 and 4 touch at two points and nowhere else; band 3 is entirely below band 4 elsewhere (the minimum direct gap on a $48\times48$ grid missing the nodes is $0.0925\,t$).

**Step 3.** Therefore $E_F$ must lie at the touching energy, $E_F = (\sqrt3-1)t$; the computed $E_F = 0.7314\,t$ on the grid differs only because the finite grid misses the nodes (the DOS vanishes linearly at $E_F$).

**Step 4.** Low-energy theory: expand around each node, $H\approx v(\tau^xq_x + \tau^yq_y)$ for each node and spin: $N_f = 4$ Dirac fermions, coupled to the U(1) gauge field $a_\mu$ generated by phase fluctuations of $\chi_{ij}$. That is QED$_3$ with $N_f = 4$.

### Worked example 24.3 — An order-of-magnitude estimate for $\kappa_{xy}$

The half-quantum per layer is $\kappa^{2D}_{xy}/T = \frac{\pi}{12}\frac{k_B^2}{\hbar} = \frac{\pi\,(1.381\times10^{-23})^2}{12\times1.055\times10^{-34}}\ {\rm W\,K^{-2}} = 4.73\times10^{-13}\ {\rm W\,K^{-2}}$. To compare with a bulk measurement, divide by the interlayer spacing $d$: for $d\approx0.57$ nm (the order of the RuCl$_3$ layer spacing), $\kappa_{xy}/T\approx 8\times10^{-4}\ {\rm W\,K^{-2}\,m^{-1}}$. This is a small number compared with typical phononic $\kappa_{xx}/T$, which is why the measurement is difficult.

---

## Lab 24 — Kitaev Majoranas, kagome partons and toric-code entanglement

Run from the repository root:

```bash
OMP_NUM_THREADS=1 python3 code/labs/ch24_spin_liquids.py
```

It finishes in about 40-55 s on one core (the 18-spin exact diagonalisation and the $24\times24$ flux calculations dominate) and writes three figures to `docs/figures/ch24/`.

**Part A — Kitaev honeycomb model.** Builds the spin Hamiltonian directly from Pauli strings (independent of the Majorana algebra) on $2\times3$, $2\times4$ and $3\times3$ tori, with and without the three-spin term $\kappa$, and compares the exact ground-state energy with the free-Majorana energies of all four gauge twists and both fermion parities. Printed:

```text
ED 12 spins, kappa=0.00: E0 = -9.8002827002 (x2);  free Majorana (twist (-1, -1), even parity) = -9.8002827002;  <W_p> in [-0.271, +0.198]
ED 12 spins, kappa=0.10: E0 = -10.0057486011 (x1);  free Majorana (twist (-1, -1), even parity) = -10.0057486011;  <W_p> in [+1.000, +1.000]
ED 16 spins, kappa=0.07: E0 = -13.0981135054 (x1);  free Majorana (twist (-1, 1), even parity) = -13.0981135054;  <W_p> in [+1.000, +1.000]
ED 18 spins, kappa=0.00: E0 = -14.2915026221 (x3);  free Majorana (twist (-1, 1), even parity) = -14.2915026221;  <W_p> in [+1.000, +1.000]
isotropic ground-state energy per spin: -0.78730 J (literature: -0.7873 J)
kappa = 0.05: fermion gap at K = 0.519615, 6 sqrt(3) kappa = 0.519615, min over 12x12 torus = 0.519615
Chern number of the lower Majorana band: kappa=+0.05 -> +1.0000, kappa=-0.05 -> -1.0000
24x24 torus: E(flux-free)/N = -0.787314 J
  adjacent flux pair:  Delta E = 0.2642 J
  pi flux in every hexagon: Delta E per hexagon = 0.0669 J
```

The 12-spin torus at $\kappa = 0$ is too small for Lieb's theorem (its degenerate ground states mix flux sectors, so $\langle W_p\rangle$ is not $\pm1$), but its energy is still exactly a free-Majorana energy. Checks asserted: ED = Majoranas to $10^{-8}$; flux-free 18-spin ground state; $E_0/N = -0.7873$; Majorana gap $2(J_z-J_x-J_y)$; $\Delta_K = 6\sqrt3\kappa$; $\nu = \pm1$; positive flux costs.

![Kitaev Majoranas](../figures/ch24/kitaev_majorana.png)

*Figure 24.1. Left: Majorana bands $\pm\vert f(\mathbf k)\vert$ along Γ-K-M-Γ in the flux-free sector; $\kappa$ opens a gap $6\sqrt3\kappa$ at K. Middle: Majorana gap along $J_x = J_y = (1-J_z)/2$; it vanishes in the B phase and equals $2(J_z-J_x-J_y)$ in the A (toric-code) phase. Right: cost of an adjacent flux pair and of $\pi$ flux in every hexagon on a $24\times24$ torus.*

**Part B — Abrikosov-fermion mean field on kagome.** Enumerates the $2^{12}$ sign patterns on the doubled cell, keeps those with uniform triangle and hexagon fluxes, solves the spinon bands at half filling on a $48\times48$ grid, computes $\vert\chi_{ij}\vert$ and $e_{\rm MF} = -\frac J2\sum\vert\chi\vert^2/N$, and locates the Dirac points of [0,π]. Numbers in the table of Section 24.7.2.

![kagome parton bands](../figures/ch24/kagome_partons.png)

*Figure 24.2. Spinon bands of the four uniform-flux real ansätze on the doubled kagome cell (dashed: Fermi level at half filling). [0,0] and [π,0] are mirror images (SU(2) gauge equivalent) with a spinon Fermi surface; [0,π] and [π,π] are mirror images with Dirac points at $E_F$ (visible between X and S) and lower mean-field energy.*

**Part C — Toric code entanglement.** The ground state is a stabilizer state, so entanglement entropies are exact integers (in bits) computable by GF(2) linear algebra: $S_A = \vert A\vert - [\mathrm{rank}(G) - \mathrm{rank}(G_{\bar A})]$, with $G$ the binary generator matrix and $G_{\bar A}$ its restriction to the complement. Printed:

```text
disc R = 2.3: |A| =  32 qubits, stars cut = 12, S_A = 11 bits
disc R = 3.2: |A| =  60 qubits, stars cut = 16, S_A = 15 bits
disc R = 4.5: |A| = 120 qubits, stars cut = 24, S_A = 23 bits
disc R = 5.6: |A| = 208 qubits, stars cut = 32, S_A = 31 bits
disc R = 6.7: |A| = 276 qubits, stars cut = 36, S_A = 35 bits
fit S_A = a n_cut - gamma: a = 1.0000, gamma = 1.0000 bits = 0.6931 nats (ln 2 = 0.6931)
Kitaev-Preskill R = 3.2: S_topo = -1 bit (toric code), +0 (product state)
```

![toric code TEE](../figures/ch24/toric_code_tee.png)

*Figure 24.3. Left: the three Kitaev-Preskill sectors on a 16×16 toric code (dots are qubits on edge midpoints). Right: exact $S_A$ of discs against the number of cut stars; the intercept is $-\gamma = -1$ bit $= -\ln 2$.*

**What to look for.** (i) The ED-Majorana agreement is exact; any discrepancy means a bond-type or gauge-sign error, and the lab uses that as its main consistency test. (ii) The [0,π] Dirac points are at generic-looking reduced momenta because the spinon cell is doubled; in the original Brillouin zone they map to symmetry-related points. (iii) The toric-code intercept is an *integer*, not a fit result: Eq. (24.25) is exact.

**Try this.**

1. *Anisotropic Kitaev model.* Change `J` in `majorana_realspace` to $(0.2, 0.2, 0.6)$ and repeat the flux-pair calculation. In the A phase the flux gap should approach the toric-code value $2\times 2J_{\rm eff}$ with $J_{\rm eff}$ from Eq. (24.23) — check how close it gets.
2. *Vison binding a Majorana zero mode.* With $\kappa = 0.1$, flip a line of $u$'s to create two well-separated fluxes on a $24\times24$ torus and look at the smallest eigenvalues of $iA$: two near-zero modes localised at the fluxes signal the Ising anyon $\sigma$.
3. *Z$_2$ on kagome.* Add singlet pairing $\Delta_{ij}$ on second-neighbour bonds to the [0,π] ansatz using a $12\times12$ Bogoliubov-de Gennes matrix and check that the Dirac nodes gap out; compute how the gap scales with $\Delta$.

---

## Quiz

**Q1 (single answer).** Which of the following is the most defensible definition of a gapped quantum spin liquid?

- **A.** A magnet with Curie-Weiss temperature much larger than its ordering temperature.
- **B.** A symmetric ground state with long-range entanglement, topological ground-state degeneracy on the torus and fractionalised (anyonic) excitations.
- **C.** Any magnet with a continuum in inelastic neutron scattering.
- **D.** A valence-bond solid.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. A is an experimental hint (frustration) that is also satisfied by spin glasses and by systems with weak interlayer coupling.
    2. B states the positive, intrinsic properties that define topological order.
    3. C: continua also arise from magnon decay and disorder.
    4. D: a VBS breaks lattice symmetry and is short-range entangled — the classic *non*-spin-liquid paramagnet.

**Q2 (multiple answers).** The Lieb-Schultz-Mattis-Oshikawa-Hastings theorem forbids a unique, gapped, symmetric ground state for:

- **A.** the spin-1/2 kagome Heisenberg antiferromagnet.
- **B.** the spin-1/2 honeycomb Heisenberg antiferromagnet.
- **C.** the spin-1/2 triangular Heisenberg antiferromagnet.
- **D.** the spin-1 kagome Heisenberg antiferromagnet.

??? success "Answer and line-by-line reasoning"
    **A and C.**

    1. Kagome: 3 spin-1/2 per cell, $n_sS = 3/2$, half-odd: constrained.
    2. Honeycomb: 2 per cell, $n_sS = 1$: not constrained.
    3. Triangular: 1 per cell, $n_sS = 1/2$: constrained.
    4. Spin-1 kagome: $3\times1 = 3$, integer: not constrained (a trivial gapped state is allowed).

**Q3 (single answer).** In the Abrikosov-fermion representation, the U(1) gauge redundancy is enlarged to SU(2) because:

- **A.** the spin has SU(2) symmetry.
- **B.** at half filling ($n_i = 1$) the spin operators are invariant under rotations mixing $f_{i\uparrow}$ with $f^\dagger_{i\downarrow}$.
- **C.** the Hubbard $U$ is large.
- **D.** the lattice is bipartite.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The doublet $\psi_i = (f_{i\uparrow}, f^\dagger_{i\downarrow})$ satisfies $S^z = (\psi^\dagger\psi - 1)/2$ and $S^+ = \frac12\epsilon_{ab}\psi^\dagger_a\psi^\dagger_b$, both invariant under $\psi\to W\psi$.
    2. The physical spin SU(2) (A) is a different, global symmetry that acts on the other index.
    3. C and D are irrelevant: the gauge structure is a property of the representation.

**Q4 (multiple answers).** Which statements about the Kitaev honeycomb model are true?

- **A.** The plaquette operators $W_p$ commute with $H$ and with each other.
- **B.** In each flux sector the model reduces to free Majorana fermions.
- **C.** The isotropic ground state has gapless Dirac Majoranas.
- **D.** The model is SU(2) spin-rotation invariant.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: shown in Section 24.4.1 by counting anticommuting factors.
    2. B: Eq. (24.14) with static $u_{jk}$.
    3. C: $f(\mathbf k)$ vanishes at K, K$'$ when the triangle inequalities hold.
    4. D: bond-dependent Ising couplings break spin rotation completely.

**Q5 (single answer).** For $J_x = J_y = 0.2$, $J_z = 0.6$ (Pauli convention, Eq. (24.12)) the Majorana gap is

- **A.** 0
- **B.** 0.2
- **C.** 0.4
- **D.** 1.2

??? success "Answer and line-by-line reasoning"
    **C.**

    1. Check the phase: $J_z = 0.6 > J_x + J_y = 0.4$, so we are in the A phase, which is gapped (A is wrong).
    2. Eq. (24.18): $\Delta_{\rm A} = 2(J_z - J_x - J_y) = 2\times0.2 = 0.4$.
    3. B (0.2) is the common error of dropping the factor 2 that comes from $A_{jk} = 2Ju_{jk}$, i.e. from $f = 2(J_z + J_xe^{-i\mathbf k\cdot\mathbf a_1} + J_ye^{-i\mathbf k\cdot\mathbf a_2})$.
    4. D (1.2) is $2J_z$, the gap obtained by ignoring $J_x$ and $J_y$ altogether; the transverse couplings reduce it.

**Q6 (single answer).** The three-spin term $\kappa$ in the Kitaev model:

- **A.** creates static fluxes.
- **B.** is a second-neighbour Majorana hopping that opens a gap $6\sqrt3\kappa$ at K with opposite masses at K and K$'$, giving Chern number $\pm1$.
- **C.** moves the Dirac points but leaves them gapless.
- **D.** breaks the Z$_2$ gauge structure.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\sigma^x_j\sigma^y_k\sigma^z_l\propto u_{jk}u_{kl}c_jc_l$: still quadratic in $c$ with static $u$, so A and D are false.
    2. The mass $\Delta(\mathbf k)$ is odd in $\mathbf k$, so it has opposite signs at K and K$'$: Haldane-type, $\nu = \pm1$ (C is false).
    3. The lab confirms $\Delta_K = 6\sqrt3\kappa$ and $\nu = \pm1$.

**Q7 (multiple answers).** In the toric code:

- **A.** the ground-state degeneracy on a torus is 4.
- **B.** $e$ and $m$ are both bosons, with mutual braiding phase $-1$.
- **C.** $\epsilon = e\times m$ is a fermion.
- **D.** the ground states are distinguished by a local order parameter.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: $2^{2L^2 - (2L^2-2)} = 4$.
    2. B: each is created by a string that commutes with its own type; braiding $e$ around $m$ applies $\prod B_p$ inside the loop, giving $-1$.
    3. C: exchange of two composites includes one full braid of $e$ around $m$, so $-1$.
    4. D: only non-contractible Wilson loops distinguish them; that is the point of topological order.

**Q8 (single answer).** The topological entanglement entropy of the non-Abelian (Ising) phase of the Kitaev model is

- **A.** 0
- **B.** $\frac12\ln2$
- **C.** $\ln2$
- **D.** $\ln3$

??? success "Answer and line-by-line reasoning"
    **C.**

    1. Anyons: $1$, $\psi$ ($d = 1$), $\sigma$ ($d = \sqrt2$).
    2. $\mathcal D^2 = 1 + 1 + 2 = 4$, $\mathcal D = 2$.
    3. $\gamma = \ln\mathcal D = \ln2$ — the same as the toric code, so $\gamma$ alone cannot tell these two phases apart.
    4. $\frac12\ln2$ is the Kalmeyer-Laughlin chiral spin liquid.

**Q9 (multiple answers).** About the kagome mean-field ansätze of the lab:

- **A.** [0,π] and [π,π] give the same Gutzwiller-projected spin state.
- **B.** [0,π] requires a doubled spinon unit cell although the spin state is translation invariant.
- **C.** [0,0] has a spinon Fermi surface at half filling.
- **D.** The mean-field energy $e_{\rm MF}$ is a variational upper bound to the Heisenberg energy.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: $W_i = i\tau^2$ flips every hopping sign and adds $\pi$ to every triangle; projection is gauge invariant.
    2. B: $\pi$ flux per unit cell from the hexagon; translations act projectively on spinons.
    3. C: finite DOS at $E_F$ ($0.140$ in the lab).
    4. D is false: the unprojected state violates the constraint; only projected energies (VMC) are variational.

**Q10 (single answer).** A U(1) spin liquid in 2+1 dimensions without gapless matter:

- **A.** is stable for any lattice.
- **B.** is unstable to confinement by monopole (instanton) proliferation.
- **C.** becomes a chiral spin liquid automatically.
- **D.** is the same as a Z$_2$ spin liquid.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Compact U(1) gauge theory in 2+1D confines (Polyakov): monopoles gap the photon.
    2. Gapless Dirac matter can make monopoles irrelevant; Higgsing to Z$_2$ via pairing is another escape.
    3. C requires broken time reversal and a Chern-Simons term; D is a different gauge group.

**Q11 (multiple answers).** Which are legitimate reasons for caution about the half-quantised $\kappa_{xy}$ in $\alpha$-RuCl$_3$?

- **A.** Phonons can carry a thermal Hall signal.
- **B.** Topological magnons in the field-polarised state can give $\kappa_{xy}\neq0$.
- **C.** Reports differ between samples and groups.
- **D.** Majorana edge modes cannot carry heat.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A, B: alternative carriers; both are actively discussed.
    2. C: the main empirical issue.
    3. D is false: chiral Majorana edges carry heat with $c = 1/2$ (Eq. (24.21)).

**Q12 (single answer).** An experiment finds no order to 50 mK in a kagome copper mineral with $J\approx190$ K, a broad neutron continuum, and a Curie tail in $\chi(T)$ below 10 K. The most important additional control is:

- **A.** measuring the Curie-Weiss temperature more precisely.
- **B.** quantifying site disorder (orphan spins) and separating its contribution from the intrinsic kagome response.
- **C.** computing the classical ground state.
- **D.** measuring the room-temperature resistivity.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The Curie tail signals nearly free spins, e.g. Cu on interlayer sites in herbertsmithite.
    2. Without separating them, low-$T$ $C(T)$, $\chi$ and NMR cannot be attributed to the kagome planes.
    3. A, C, D do not address the low-energy ambiguity.

---
## Practice problems

### Problem 24.1 — Two spins: parton mean field versus projection  (difficulty: ★☆☆)

For $H = J\,\mathbf S_1\cdot\mathbf S_2$ with Abrikosov fermions, (a) solve the mean-field problem Eq. (24.4) self-consistently and give the mean-field energy including the constant of Eq. (24.3); (b) Gutzwiller-project the mean-field state and compute its exact energy.

??? success "Solution (line by line)"
    **Step 1.** One bond, so $H_{\rm MF} = -\frac J2\chi(\hat\chi_{12}+\hat\chi_{21}) + \frac J2\chi^2 + \frac J4$ for real $\chi$. The single-particle hopping is $-\frac J2\chi$ between two sites: bonding orbital $b_\sigma = (f_{1\sigma}+f_{2\sigma})/\sqrt2$ at energy $-J\chi/2$, antibonding at $+J\chi/2$.

    **Step 2.** Two fermions (one per site on average) fill the bonding orbital with both spins. Then $\langle f^\dagger_{1\sigma}f_{2\sigma}\rangle = \frac12$ for each $\sigma$, so $\chi = \sum_\sigma\langle f^\dagger_{1\sigma}f_{2\sigma}\rangle = 1$: self-consistent.

    **Step 3.** Mean-field energy: $-\frac J2\chi^2 + \frac J4 = -\frac J2 + \frac J4 = -\frac J4$.

    **Step 4.** The mean-field state is $b^\dagger_\uparrow b^\dagger_\downarrow\vert0\rangle = \frac12(f^\dagger_{1\uparrow}+f^\dagger_{2\uparrow})(f^\dagger_{1\downarrow}+f^\dagger_{2\downarrow})\vert0\rangle$. Expanding gives four terms; the projector $P_G$ keeps the two with one fermion per site: $\frac12(f^\dagger_{1\uparrow}f^\dagger_{2\downarrow} + f^\dagger_{2\uparrow}f^\dagger_{1\downarrow})\vert0\rangle = \frac12(f^\dagger_{1\uparrow}f^\dagger_{2\downarrow} - f^\dagger_{1\downarrow}f^\dagger_{2\uparrow})\vert0\rangle$, which is the singlet with norm$^2 = 1/2$.

    **Step 5.** The projected state is the exact singlet, energy $\boxed{E_{\rm proj} = -\tfrac34 J}$ versus $\boxed{E_{\rm MF} = -\tfrac14 J}$.

    **Sanity check.** The projection kept only half of the weight (norm$^2$ 1/2): the unprojected state has 50% charge fluctuations, which is why $e_{\rm MF}$ is not variational and why only projected energies (VMC) should be compared with ED or DMRG.

### Problem 24.2 — The pairing form of the exchange  (difficulty: ★★☆)

Show that at $n_1 = n_2 = 1$, $\mathbf S_1\cdot\mathbf S_2 = -\frac12\hat\Delta^\dagger_{12}\hat\Delta_{12} + \frac14$ with $\hat\Delta_{12} = f_{1\uparrow}f_{2\downarrow} - f_{1\downarrow}f_{2\uparrow}$.

??? success "Solution (line by line)"
    **Step 1.** In the physical subspace there are four states: the singlet $\vert s\rangle = \frac{1}{\sqrt2}(f^\dagger_{1\uparrow}f^\dagger_{2\downarrow} - f^\dagger_{1\downarrow}f^\dagger_{2\uparrow})\vert0\rangle$ and three triplets. Both sides commute with total spin, so it suffices to check one singlet and one triplet.

    **Step 2.** $\hat\Delta^\dagger_{12} = f^\dagger_{2\downarrow}f^\dagger_{1\uparrow} - f^\dagger_{2\uparrow}f^\dagger_{1\downarrow} = -(f^\dagger_{1\uparrow}f^\dagger_{2\downarrow} - f^\dagger_{1\downarrow}f^\dagger_{2\uparrow})$, so $\vert s\rangle = -\hat\Delta^\dagger_{12}\vert0\rangle/\sqrt2$.

    **Step 3.** $\hat\Delta_{12}\hat\Delta^\dagger_{12}\vert0\rangle$: the diagonal products give $f_{1\uparrow}f_{2\downarrow}f^\dagger_{2\downarrow}f^\dagger_{1\uparrow}\vert0\rangle = \vert0\rangle$ and $f_{1\downarrow}f_{2\uparrow}f^\dagger_{2\uparrow}f^\dagger_{1\downarrow}\vert0\rangle = \vert0\rangle$; cross terms annihilate the vacuum. So $\hat\Delta\hat\Delta^\dagger\vert0\rangle = 2\vert0\rangle$ and $\hat\Delta^\dagger\hat\Delta\vert s\rangle = 2\vert s\rangle$.

    **Step 4.** Singlet: $-\frac12\cdot2 + \frac14 = -\frac34$ ✓. Triplet $\vert\!\uparrow\uparrow\rangle = f^\dagger_{1\uparrow}f^\dagger_{2\uparrow}\vert0\rangle$: $\hat\Delta$ needs one up and one down, so $\hat\Delta\vert\!\uparrow\uparrow\rangle = 0$ and the right side is $\frac14$ ✓.

    **Result.** $\boxed{\mathbf S_1\cdot\mathbf S_2 = -\tfrac12\hat\Delta^\dagger_{12}\hat\Delta_{12} + \tfrac14\ \text{on } n_1=n_2=1}$, so both $\chi$ and $\Delta$ channels decouple the same exchange — the SU(2) gauge symmetry in another guise.

    **Sanity check.** Averaging the two forms gives the SU(2)-symmetric decoupling $-\frac14(\hat\chi^\dagger\hat\chi + \hat\Delta^\dagger\hat\Delta) + \frac14$, which treats hopping and pairing on an equal footing — the starting point of the SU(2) formulation of Section 24.2.3.

### Problem 24.3 — Schwinger-boson Casimir  (difficulty: ★☆☆)

Show that with $\mathbf S = \frac12b^\dagger\boldsymbol\sigma b$ and $n^b = 2S$, $\mathbf S^2 = S(S+1)$.

??? success "Solution (line by line)"
    **Step 1.** $S^z = \frac12(n_\uparrow - n_\downarrow)$, $S^+ = b^\dagger_\uparrow b_\downarrow$, $S^- = b^\dagger_\downarrow b_\uparrow$.

    **Step 2.** $\mathbf S^2 = (S^z)^2 + \frac12(S^+S^- + S^-S^+)$. Compute $S^+S^- = b^\dagger_\uparrow b_\downarrow b^\dagger_\downarrow b_\uparrow = n_\uparrow(n_\downarrow + 1)$ and $S^-S^+ = n_\downarrow(n_\uparrow+1)$.

    **Step 3.** $\mathbf S^2 = \frac14(n_\uparrow - n_\downarrow)^2 + n_\uparrow n_\downarrow + \frac12(n_\uparrow + n_\downarrow) = \frac14(n_\uparrow+n_\downarrow)^2 + \frac12(n_\uparrow+n_\downarrow)$.

    **Step 4.** With $n = 2S$: $\boxed{\mathbf S^2 = \frac n2\Big(\frac n2 + 1\Big) = S(S+1)}$.

    **Sanity check.** $n = 1$ gives $3/4$ for spin 1/2 ✓; $n = 0$ gives a spin-0 site, the "holon" of the slave-boson language. Unlike fermions, bosons allow any $S$, which is why Schwinger-boson theory has a large-$N$/large-$S$ control parameter.

### Problem 24.4 — Z$_2$ gauge transformations in the Kitaev model  (difficulty: ★☆☆)

Show that $D_j = b^x_jb^y_jb^z_jc_j$ anticommutes with each of the four Majoranas at $j$, commutes with all spin operators, and flips the three $\hat u_{jk}$ on the bonds at $j$. Deduce that the plaquette product $\prod_{(jk)\in\partial p}\hat u_{jk}$ is gauge invariant.

??? success "Solution (line by line)"
    **Step 1.** Moving $b^x_j$ through $D_j$: $b^x_jD_j = b^x_jb^x_jb^y_jb^z_jc_j$, while $D_jb^x_j = b^x_jb^y_jb^z_jc_jb^x_j = -b^x_j\,b^x_jb^y_jb^z_jc_j$ after three anticommutations (sign $(-1)^3$). So $\{D_j, b^x_j\} = 0$; identically for $b^y, b^z, c$ (each passes through three others). $D_j$ commutes with Majoranas on other sites (even number, four, of anticommutations).

    **Step 2.** $\sigma^\gamma_j = ib^\gamma_jc_j$ is a product of two operators that each anticommute with $D_j$: it commutes. So $D_j$ acts trivially on spins — it is a gauge transformation.

    **Step 3.** $\hat u_{jk} = ib^\gamma_jb^\gamma_k$ contains exactly one Majorana at $j$: $D_j\hat u_{jk}D_j = -\hat u_{jk}$. And $D_jc_jD_j = -c_j$.

    **Step 4.** A hexagon passes through $j$ using two of its three bonds, so $D_j$ flips two factors of the plaquette product: $\boxed{\prod_{\partial p}\hat u\to(+1)\prod_{\partial p}\hat u}$, gauge invariant. A site not on $p$ flips none.

    **Sanity check.** The Majorana hopping term $i\hat u_{jk}c_jc_k$ is also invariant ($\hat u_{jk}$ and $c_j$ both change sign), as it must be since it equals $-\sigma^\gamma_j\sigma^\gamma_k$.

### Problem 24.5 — The three-spin term is a Majorana hopping  (difficulty: ★★☆)

Let $j$-$k$ be an $x$-bond and $k$-$l$ a $z$-bond. Show that in the physical subspace $\sigma^x_j\sigma^y_k\sigma^z_l = -i\,\hat u_{jk}\hat u_{kl}\,c_jc_l$ with $\hat u_{jk} = ib^x_jb^x_k$, $\hat u_{kl} = ib^z_kb^z_l$.

??? success "Solution (line by line)"
    **Step 1.** Eliminate $c_k$: $D_k = 1$ implies $c_k = (b^x_kb^y_kb^z_k)^{-1} = b^z_kb^y_kb^x_k$. Then $\sigma^y_k = ib^y_kc_k = ib^y_kb^z_kb^y_kb^x_k = -ib^z_kb^y_kb^y_kb^x_k = -ib^z_kb^x_k$.

    **Step 2.** Product: $(ib^x_jc_j)(-ib^z_kb^x_k)(ib^z_lc_l) = i\,b^x_jc_jb^z_kb^x_kb^z_lc_l$, using $i\cdot(-i)\cdot i = i$.

    **Step 3.** Reorder. Move $b^x_k$ left past $b^z_k$ and $c_j$ (two swaps, $+$): $b^x_jb^x_kc_jb^z_kb^z_lc_l$. Move $c_j$ right past $b^z_k$ and $b^z_l$ (two swaps, $+$): $b^x_jb^x_kb^z_kb^z_lc_jc_l$.

    **Step 4.** Substitute $b^x_jb^x_k = -i\hat u_{jk}$ and $b^z_kb^z_l = -i\hat u_{kl}$: $i(-i)(-i)\hat u_{jk}\hat u_{kl}c_jc_l$, i.e.

    $$
    \boxed{\sigma^x_j\sigma^y_k\sigma^z_l = -i\,\hat u_{jk}\hat u_{kl}\,c_jc_l}
    $$

    **Step 5.** Hence $-\kappa\sigma^x_j\sigma^y_k\sigma^z_l = i\kappa\,u_{jk}u_{kl}c_jc_l$: a second-neighbour hopping between $j$ and $l$ (same sublattice) with an amplitude that is purely imaginary in the $c$-basis — the Haldane mass.

    **Sanity check.** The operator is Hermitian: $(-iu u c_jc_l)^\dagger = i\,c_lc_j\,uu = -i\,uu\,c_jc_l$ ✓ ($u$'s commute with $c$'s and $c_lc_j = -c_jc_l$). The lab's `kitaev_terms` uses exactly this with the Levi-Civita sign for the other bond orderings, and ED confirms it to $10^{-8}$.

### Problem 24.6 — The thermal Hall quantum of a chiral edge  (difficulty: ★★☆)

A chiral edge carries one complex fermion mode $\varepsilon = vk$. Compute the energy current at temperature $T$ (relative to $T = 0$) and $\kappa_{xy}/T$. Repeat for a single Majorana mode.

??? success "Solution (line by line)"
    **Step 1.** Energy current of a 1D chiral mode: $J_E = \int\frac{dk}{2\pi}\,v\,\varepsilon_k\,n_F(\varepsilon_k)$ (with $\hbar = 1$). Change variable $d\varepsilon = v\,dk$: $J_E = \frac{1}{2\pi}\int d\varepsilon\,\varepsilon\,n_F(\varepsilon)$ — the velocity cancels.

    **Step 2.** Subtract the $T = 0$ value: $\Delta J_E = \frac{1}{2\pi}\Big[\int_0^\infty\varepsilon n_F\,d\varepsilon + \int_{-\infty}^0\varepsilon(n_F - 1)\,d\varepsilon\Big] = \frac{2}{2\pi}\int_0^\infty\frac{\varepsilon\,d\varepsilon}{e^{\varepsilon/T}+1}$, using $1 - n_F(-\varepsilon) = n_F(\varepsilon)$.

    **Step 3.** $\int_0^\infty x/(e^x+1)\,dx = \pi^2/12$, so $\Delta J_E = \frac{1}{\pi}\frac{\pi^2T^2}{12} = \frac{\pi T^2}{12}$.

    **Step 4.** In a Hall bar the two edges at temperatures $T$ and $T+\delta T$ carry opposite currents; the net is $\delta J_E = \frac{\pi T}{6}\delta T$, so $\kappa_{xy} = \frac{\pi}{6}T$: in SI units $\boxed{\kappa_{xy}/T = \frac{\pi}{6}\frac{k_B^2}{\hbar} = \frac{\pi^2k_B^2}{3h}}$ for $c = 1$.

    **Step 5.** A Majorana mode is half a complex fermion (its $k$ and $-k$ components are not independent), so it carries half the current: $\boxed{\kappa_{xy}/T = \frac12\cdot\frac{\pi}{6}\frac{k_B^2}{\hbar}}$, Eq. (24.21) with $\nu = 1$.

    **Sanity check.** Numerically $\frac{\pi}{6}k_B^2/\hbar = 9.46\times10^{-13}$ W K$^{-2}$, twice the value in Worked example 24.3 ✓. The result is independent of $v$, as a quantised quantity must be.

### Problem 24.7 — Specific heat of the U(1) Dirac spin liquid  (difficulty: ★★☆)

(a) Show that one two-component Dirac fermion $\varepsilon = \pm v\vert\mathbf k\vert$ in 2D at $\mu = 0$ has $C/A = \frac{9\zeta(3)}{2\pi}\frac{T^2}{v^2}$ ($\hbar = k_B = 1$). (b) For the kagome [0,π] state, $N_f = 4$; the lab gives a mean-field Dirac velocity $v\approx0.71\,t\,a$ along one direction, with $t = J\chi/2$ and $\chi = 0.4428$. Estimate $C$ per Cu at $T = 0.01J$ in units of $k_B$.

??? success "Solution (line by line)"
    **Step 1.** Particle and hole branches contribute equally at $\mu = 0$, so $E(T) - E(0) = 2A\int\frac{d^2k}{(2\pi)^2}\frac{vk}{e^{vk/T}+1}$.

    **Step 2.** Polar coordinates: $= \frac{2A}{2\pi}\int_0^\infty k\,dk\,\frac{vk}{e^{vk/T}+1} = \frac{A}{\pi v^2}\int_0^\infty\frac{\varepsilon^2\,d\varepsilon}{e^{\varepsilon/T}+1} = \frac{A}{\pi v^2}\cdot\frac32\zeta(3)\,T^3$, using $\int_0^\infty x^2/(e^x+1)dx = \frac32\zeta(3)$.

    **Step 3.** $C = \partial E/\partial T$: $\boxed{C/A = \frac{9\zeta(3)}{2\pi}\frac{T^2}{v^2}}$ per two-component Dirac fermion.

    **Step 4.** Numbers. $t = 0.4428J/2 = 0.2214J$, $v\approx0.71\times0.2214\,J a = 0.157\,Ja$. Area per Cu: the kagome cell area is $\frac{\sqrt3}{2}a^2$ for 3 Cu, so $A/N = 0.2887a^2$.

    **Step 5.** $C/N = 4\times\frac{9\times1.202}{2\pi}\times\frac{(0.01)^2}{0.157^2}\times0.2887 = 4\times1.722\times4.06\times10^{-3}\times0.2887\approx\boxed{8\times10^{-3}\,k_B}$ per Cu at $T = 0.01J$ (about 2 K for herbertsmithite).

    **Sanity check.** $C\propto T^2$ — dimensionally $[T^2/v^2]$ = inverse area ✓. Mean-field theory is not quantitative: the true spinon velocity differs from $J\chi/2$-based estimates, gauge fluctuations modify the coefficient, and in the material the orphan-spin Schottky contribution at this temperature is much larger — which is exactly why such power laws are hard to see.

### Problem 24.8 — Projective translations with π flux  (difficulty: ★★☆)

On a square lattice let spinons hop with $\pi$ flux per plaquette, in the gauge $\chi_{\mathbf r,\mathbf r+\hat x} = \chi$, $\chi_{\mathbf r,\mathbf r+\hat y} = (-1)^{x}\chi$. Find gauge transformations $G_{1,2}$ such that $G_iT_i$ leaves the ansatz invariant, and show $G_1T_1G_2T_2(G_1T_1)^{-1}(G_2T_2)^{-1} = -1$ on a spinon.

??? success "Solution (line by line)"
    **Step 1.** $T_2$ ($y\to y+1$): the ansatz depends only on $x$, so $G_2 = 1$.

    **Step 2.** $T_1$ ($x\to x+1$) maps $\chi_{\mathbf r,\mathbf r+\hat y} = (-1)^x\chi$ to $(-1)^{x-1}\chi$ at the image: every vertical bond changes sign. Undo with $G_1(\mathbf r) = (-1)^y$: under $f_{\mathbf r}\to(-1)^yf_{\mathbf r}$, a vertical bond ($y$ and $y+1$) gets a factor $(-1)^{2y+1} = -1$ and a horizontal bond $(-1)^{2y} = 1$ ✓.

    **Step 3.** Act on a single spinon at $\mathbf r = (x,y)$: $G_2T_2$ moves it to $(x,y+1)$; $G_1T_1$ moves it to $(x+1, y)$ with phase $(-1)^{y}$ evaluated at the image.

    **Step 4.** Path 1: first $G_2T_2$ then $G_1T_1$: phase $(-1)^{y+1}$. Path 2: first $G_1T_1$ then $G_2T_2$: phase $(-1)^y$. Ratio: $\boxed{(G_1T_1)(G_2T_2) = -(G_2T_2)(G_1T_1)}$ on spinons.

    **Step 5.** Consequence: a spinon state $\vert\psi\rangle$ at momentum $k_y$ and $(G_1T_1)\vert\psi\rangle$ has $k_y+\pi$ with the same energy: every spinon band is doubled in the reduced zone — the "magnetic translation" degeneracy, and the reason the lab uses a doubled kagome cell for [0,π].

    **Sanity check.** On a gauge-invariant (spin) operator, built from pairs of spinons, the two signs cancel: physical translations commute ✓. This sign is the Z$_2$ PSG invariant $\eta_{12} = -1$.

### Problem 24.9 — Why the Kitaev A phase is a toric code  (difficulty: ★★★)

Set $J_x = J_y = 0$, $J_z > 0$. (a) Give the ground-state degeneracy for $N$ spins. (b) Treating $V = -J_x\sum\sigma^x\sigma^x - J_y\sum\sigma^y\sigma^y$ perturbatively, show that every order below four gives a constant, and that the first non-trivial term is a product over the four $z$-dimers around a hexagon, with coefficient $\propto J_x^2J_y^2/J_z^3$.

??? success "Solution (line by line)"
    **Step 1.** Each $z$-bond is minimised by $\sigma^z_j\sigma^z_k = +1$: two states $\vert\!\uparrow\uparrow\rangle,\vert\!\downarrow\downarrow\rangle$. With $N/2$ $z$-bonds, the degeneracy is $\boxed{2^{N/2}}$; each dimer is an effective qubit $\tilde\tau$, and the gap to flipping one dimer to $\sigma^z\sigma^z = -1$ is $2J_z$.

    **Step 2.** An $x$- or $y$-bond term flips one spin on each of the two *different* dimers it touches, taking both out of the low-energy space. A product of bond terms returns to the low-energy space only if every dimer is flipped at both sites or at neither.

    **Step 3.** Think of dimers as vertices and $x$, $y$ bonds as edges of the resulting square lattice (each dimer has four $x/y$ bonds). The condition of Step 2 requires that the chosen bonds, with multiplicity, form a set in which each *site* of each dimer is hit an even number of times, or both sites an odd number of times. Order 1 and 3 cannot satisfy this; order 2 is the same bond twice, $(\sigma^x\sigma^x)^2 = 1$: a constant.

    **Step 4.** The smallest non-trivial closed set is the four $x/y$ bonds of one hexagon (two $x$, two $y$), which enter and leave each of the four dimers around it once at each site. In the effective qubit language its action is a product of one Pauli operator on each of the four dimers — call it $Q_p$ — at fourth order: $H^{(4)}_{\rm eff} = -J_{\rm eff}\sum_pQ_p$, with $J_{\rm eff}\propto J_x^2J_y^2/J_z^3$ (four matrix elements over three energy denominators of order $J_z$).

    **Step 5.** The full calculation (Kitaev 2006) gives $\boxed{J_{\rm eff} = \frac{J_x^2J_y^2}{16J_z^3}}$; the $Q_p$ on the square lattice of dimers commute, square to one, and alternate between the two sublattices of plaquettes as stars and plaquettes of the toric code after a basis rotation.

    **Sanity check.** $Q_p$ is just $W_p$ projected onto the dimer space — it must be, since $W_p$ is conserved. For $J_x = J_y = 0.2$, $J_z = 0.6$ we get $J_{\rm eff}\approx4.6\times10^{-4}$: anyons are very weakly bound in this limit, while the fermion gap is $0.4$ (Q5).

---

## Research project — Which spinon state for a real kagome magnet? Parton energetics and spectra with $J_2$ and Dzyaloshinskii-Moriya interactions

!!! info "At a glance"
    **Question:** For the spin-1/2 kagome Heisenberg model with second-neighbour exchange $J_2$ and an out-of-plane DM interaction $D_z$ (the leading perturbations in herbertsmithite-type and Zn-barlowite-type materials), which projected parton state — U(1) Dirac [0,π], its nearby Z$_2$ descendants, chiral states, or $\mathbf q = 0$ order — has the lowest variational energy, and what dynamical structure factor $S(\mathbf q,\omega)$ does it predict?
    **Test beds:** kagome $J_1$-$J_2$-$D_z$ model; herbertsmithite ZnCu$_3$(OH)$_6$Cl$_2$ as the materials anchor; the triangular-lattice $J_1$-$J_2$ model (another proposed Dirac spin liquid) as a control; the Kitaev honeycomb model as an exactly solvable validation of the code.
    **Methods:** parton mean field with general PSG ansätze (hopping, pairing, complex phases); Gutzwiller-projected variational Monte Carlo (VMC) with Slater determinants or Pfaffians; ED for 18-36 sites from Chapter [10](ch10-exact-diagonalisation.md) as a benchmark; mean-field and projected (Gutzwiller-projected excitations) $S(\mathbf q,\omega)$.
    **Compute:** mean-field scans: laptop, minutes. VMC on 48-192 sites: workstation, $10^2$-$10^3$ core-hours. ED benchmarks up to 36 sites: workstation with large memory.
    **Target journals:** Phys. Rev. B for a careful variational phase diagram with spectra; Phys. Rev. Lett. or npj Quantum Materials only if the predicted spectral signature is sharp, new, and confronted with existing neutron or RIXS data.

### Why it matters

The pure kagome Heisenberg model is a hard numerical problem (Section 24.7), but real materials are not the pure model. Herbertsmithite has DM interactions of several percent of $J$, and related compounds have different $J_2$ and anisotropies. A map of which spinon state wins as a function of $(J_2, D_z)$, together with a concrete spectral fingerprint for each, connects the theoretical debate to measurable quantities: the momentum positions of the lower edge of the two-spinon continuum, its low-energy weight distribution, and the field and temperature dependence of these features.

### The open question

Precisely: in the window $\vert J_2\vert\le0.1J$, $0\le D_z\le0.15J$, (i) where are the variational phase boundaries between the U(1) Dirac state, its Z$_2$ descendants and $\mathbf q = 0$ order, and (ii) how does $D_z$ — which in the parton language adds complex phases to the spinon hopping, i.e. a flux through the triangles — change the spinon spectrum (does it gap the Dirac nodes, and with what Chern number)? Variational, DMRG and ED studies of $J_2$ and DM perturbations exist (start from the references of Section 24.7 and Cépas *et al.* 2008), so **search arXiv (kagome Dirac spin liquid DM, kagome J2 variational Monte Carlo, kagome chiral spin liquid) for the latest work before starting**, and pick the sub-question that is still open, for example the spectral fingerprints rather than the phase diagram itself.

### Plan, step by step

1. **Generalise Lab 24 part B** to a Bogoliubov-de Gennes ansatz on the doubled cell: $12\times12$ Nambu matrix with complex $\chi_{ij}$ on first and second neighbours and singlet $\Delta_{ij}$. *Checkpoint:* with $\Delta = 0$ reproduce the [0,π] Dirac points at $(\sqrt3-1)t$ and $e_{\rm MF} = -0.1960J$.
2. **Add $D_z$ at mean-field level.** The DM term $D_z\hat z\cdot(\mathbf S_i\times\mathbf S_j)$ couples to the imaginary part of $\chi_{ij}$ (Problem: derive the identity for $\mathrm{Im}\,\hat\chi$ analogous to Eq. (24.3)). Compute the spinon spectrum versus $D_z$, the gap at the Dirac nodes and the Chern numbers of the occupied bands (reuse `chern_2band` generalised to many bands). *Expected:* a mass term for the Dirac fermions; determine its sign structure carefully.
3. **Write a VMC code.** Metropolis sampling of spin configurations with amplitudes given by determinants of the up- and down-spinon orbitals (or Pfaffians with pairing), fast determinant updates. *Checkpoint 1:* reproduce the projected [0,π] energy reported by Ran *et al.* (about $-0.429J$ per site) on an $L = 8$ ($N = 192$) torus. *Checkpoint 2:* on 18 or 27 sites compare VMC energies with your ED energies; optimise ansatz parameters with stochastic reconfiguration.
4. **Variational phase diagram.** Optimise each ansatz family on a grid of $(J_2, D_z)$, including a magnetically ordered Jastrow-Slater wavefunction for $\mathbf q = 0$. Report energy differences with error bars and finite-size scaling.
5. **Spectra.** Compute the mean-field two-spinon $S(\mathbf q,\omega)$ for each winning ansatz and, if feasible, the projected one in the basis of Gutzwiller-projected particle-hole excitations. Compare with ED $S(\mathbf q,\omega)$ (continued-fraction Lanczos, Chapter [10](ch10-exact-diagonalisation.md)) on the largest feasible cluster.
6. **Materials comparison.** Use published estimates of $J$, $J_2$, $D_z$ for herbertsmithite (or obtain them from DFT and energy mapping, Chapter [16](ch16-ab-initio-downfolding.md)) and compare the predicted continuum edges with published neutron data.

### What makes it publishable

A controlled variational phase diagram in the $(J_2, D_z)$ plane with error bars and finite-size scaling; the spinon spectra of each phase with an identified, robust fingerprint (e.g. specific momenta of continuum minima or a DM-induced gap scale); and a direct comparison with ED spectra. Figures: phase diagram; energy versus parameter with uncertainties; mean-field and projected $S(\mathbf q,\omega)$; ED versus VMC benchmarks; Chern numbers and edge spectra for any chiral phase.

### Risks, controls and how to know you are wrong

* *Variational bias.* VMC can only rank the states you try. Control: include ordered and chiral trial states; compare with ED on small clusters, and with DMRG results in the literature where available.
* *Finite size.* Dirac states have strong finite-size effects (the nodes may or may not sit on the $k$-grid). Control: use several boundary conditions (periodic/antiperiodic for spinons) and sizes.
* *Mean-field spectra are not physical spectra.* Gauge fluctuations modify spinon continua. Control: present mean-field $S(\mathbf q,\omega)$ only as a guide to kinematics (edges and minima, which are fixed by the PSG), and use projected excitations or ED for weights.
* *Materials disorder.* Orphan spins and anisotropy dominate low-$T$ data; restrict comparisons to energies well above the disorder scale.

### Starting point in this repository

`code/labs/ch24_spin_liquids.py`, Part B: `bonds`, `patterns`, `hk_parton` and the flux bookkeeping (`loops_tri`, `loops_hex`) already handle the doubled cell. Generalise `hk_parton` to complex and second-neighbour amplitudes and to a Nambu basis; reuse Part A's `chern_2band` pattern (Fukui-Hatsugai-Suzuki) for multiband Chern numbers. Validate any new VMC code first on the Kitaev model (Part A), where exact energies of every flux sector are available from `majorana_energy`.

---

## Further reading

* P. W. Anderson, *Mater. Res. Bull.* **8**, 153 (1973); P. W. Anderson, *Science* **235**, 1196 (1987) — resonating valence bonds.
* D. S. Rokhsar and S. A. Kivelson, *Phys. Rev. Lett.* **61**, 2376 (1988); R. Moessner and S. L. Sondhi, *Phys. Rev. Lett.* **86**, 1881 (2001) — quantum dimer models and the Z$_2$ RVB phase.
* M. Oshikawa, *Phys. Rev. Lett.* **84**, 1535 (2000); M. B. Hastings, *Phys. Rev. B* **69**, 104431 (2004) — Lieb-Schultz-Mattis in higher dimensions.
* I. Affleck and J. B. Marston, *Phys. Rev. B* **37**, 3774 (1988); D. P. Arovas and A. Auerbach, *Phys. Rev. B* **38**, 316 (1988); N. Read and S. Sachdev, *Phys. Rev. Lett.* **66**, 1773 (1991) — fermionic and bosonic large-$N$ partons.
* X.-G. Wen, *Phys. Rev. B* **65**, 165113 (2002); X.-G. Wen, *Quantum Field Theory of Many-Body Systems* (Oxford University Press, 2004) — projective symmetry groups and quantum order.
* P. A. Lee, N. Nagaosa and X.-G. Wen, *Rev. Mod. Phys.* **78**, 17 (2006) — slave particles and gauge theories (with the cuprate context of Chapter [28](ch28-cuprates-nickelates.md)).
* M. Hermele, T. Senthil, M. P. A. Fisher, P. A. Lee, N. Nagaosa and X.-G. Wen, *Phys. Rev. B* **70**, 214437 (2004) — stability of U(1) spin liquids.
* A. Kitaev, *Ann. Phys.* **303**, 2 (2003) — the toric code; A. Kitaev, *Ann. Phys.* **321**, 2 (2006) — the honeycomb model, Ising anyons, the 16-fold way (the primary source for Sections 24.4-24.5).
* A. Kitaev and J. Preskill, *Phys. Rev. Lett.* **96**, 110404 (2006); M. Levin and X.-G. Wen, *Phys. Rev. Lett.* **96**, 110405 (2006) — topological entanglement entropy.
* Y. Ran, M. Hermele, P. A. Lee and X.-G. Wen, *Phys. Rev. Lett.* **98**, 117205 (2007); S. Yan, D. A. Huse and S. R. White, *Science* **332**, 1173 (2011); Y.-C. He, M. P. Zaletel, M. Oshikawa and F. Pollmann, *Phys. Rev. X* **7**, 031020 (2017) — the kagome debate.
* L. Savary and L. Balents, *Rep. Prog. Phys.* **80**, 016502 (2017); Y. Zhou, K. Kanoda and T.-K. Ng, *Rev. Mod. Phys.* **89**, 025003 (2017); C. Broholm *et al.*, *Science* **367**, eaay0668 (2020) — reviews of theory and experiment.
* H. Takagi, T. Takayama, G. Jackeli, G. Khaliullin and S. E. Nagler, *Nature Rev. Phys.* **1**, 264 (2019); J. Knolle and R. Moessner, *Annu. Rev. Condens. Matter Phys.* **10**, 451 (2019) — Kitaev materials and how to look for spin liquids.
* S. Sachdev, *Quantum Phases of Matter* (Cambridge University Press, 2023) — gauge theories of spin liquids at graduate level.
