# Chapter 31 — Topology meets correlations

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch31-topology-correlations/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch31-topology-correlations/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive the Berry connection, Berry curvature and Chern number from the Kubo formula, and compute Chern and $\mathbb{Z}_2$ invariants of lattice models on a computer with the Fukui-Hatsugai-Suzuki (FHS) method.
    - State and use the Green's-function invariants of interacting insulators (Volovik-Ishikawa-Matsuyama, Wang-Qi-Zhang) and the "topological Hamiltonian" $H_t(\mathbf k)=-G^{-1}(\mathbf k,i\omega=0)$, including where they can fail.
    - Solve the Kane-Mele-Hubbard model in Hartree-Fock, and explain why the quantum spin Hall phase can disappear with or without a gap closing depending on the direction of the magnetic order.
    - Explain interaction-driven topological phases (the "topological Mott insulator" proposal), flat Chern bands, the flatness ratio and quantum geometry, and why they are the stage for fractional Chern insulators.
    - Connect correlated Weyl physics (pyrochlore iridates, Weyl-Kondo semimetals, the magnetic kagome Weyl semimetal Co3Sn2S2) to the anomalous Hall effect from Berry curvature.

**Prerequisites:** Chapters [2](ch02-lattices-test-beds.md), [3](ch03-greens-functions.md), [4](ch04-linear-response.md), [9](ch09-mean-field.md); helpful: [14](ch14-dmft.md), [29](ch29-kagome-metals.md), [30](ch30-moire-flat-bands.md) · **Lab:** `code/labs/ch31_topology_correlations.py` · **Test beds:** kagome flux model, honeycomb Kane-Mele-Hubbard model, pyrochlore iridates $R_2$Ir$_2$O$_7$, Co3Sn2S2, Fe3Sn2, Mn3Sn, twisted MoTe2.

Band topology is a property of single-particle Bloch states, and correlated electrons do not have single-particle Bloch states. This chapter shows how that tension is resolved: Green's-function invariants survive interactions, interaction-driven order can create or destroy topology, and in flat bands the band topology decides which many-body state wins. The kagome lattice, with Dirac points, a flat band and van Hove singularities in one three-band model, is the test bed.

Conventions: $\hbar=e=k_B=1$ unless stated. Hopping Hamiltonians follow scslib, $H=-\sum t\,c^\dagger c$ with $t>0$. For the kagome lattice the lattice constant is $a=1$ and the nearest-neighbour (NN) distance is $1/2$; the honeycomb lattice has NN distance 1. Bloch states are $\psi_{n\mathbf k}(\mathbf r)=e^{i\mathbf k\cdot\mathbf r}u_{n\mathbf k}(\mathbf r)$.

## 31.1 Band topology: a recap with derivations

### 31.1.1 Berry phase, connection and curvature

Let $H(\boldsymbol\lambda)$ depend on parameters $\boldsymbol\lambda$ (later: crystal momentum $\mathbf k$) and let $|n(\boldsymbol\lambda)\rangle$ be a non-degenerate eigenstate. Transport $\boldsymbol\lambda$ slowly around a closed loop $\mathcal C$. The adiabatic theorem gives

$$
|\psi(t)\rangle = e^{i\gamma_n(t)}\,e^{-i\int_0^t E_n(t')dt'}\,|n(\boldsymbol\lambda(t))\rangle .
$$

Insert this into $i\partial_t|\psi\rangle=H|\psi\rangle$ and project on $\langle n|$:

$$
-\dot\gamma_n + E_n + i\langle n|\partial_t n\rangle = E_n
\quad\Rightarrow\quad
\dot\gamma_n = i\langle n|\nabla_{\boldsymbol\lambda} n\rangle\cdot\dot{\boldsymbol\lambda}.
$$

Integrating once around $\mathcal C$ defines the **Berry phase** and **Berry connection**

$$
\gamma_n=\oint_{\mathcal C}\mathbf A_n\cdot d\boldsymbol\lambda ,\qquad
\mathbf A_n(\boldsymbol\lambda)=i\langle n|\nabla_{\boldsymbol\lambda} n\rangle .
\tag{31.1}
$$

$\mathbf A_n$ is real because $\nabla\langle n|n\rangle=0$ implies $\langle n|\nabla n\rangle$ is purely imaginary. Under a gauge change $|n\rangle\to e^{i\chi(\boldsymbol\lambda)}|n\rangle$ the connection shifts, $\mathbf A_n\to\mathbf A_n-\nabla\chi$, and $\gamma_n$ changes by $-\oint\nabla\chi\cdot d\boldsymbol\lambda=-2\pi m$ with integer $m$ (the state must be single valued). So $\gamma_n$ is gauge invariant modulo $2\pi$. In two parameters Stokes' theorem gives $\gamma_n=\int_S\Omega_n\,d^2\lambda$ with the **Berry curvature**

$$
\Omega_n = \partial_{1}A_{n,2}-\partial_{2}A_{n,1}
= i\big(\langle\partial_1 n|\partial_2 n\rangle-\langle\partial_2 n|\partial_1 n\rangle\big)
= -2\,\mathrm{Im}\,\langle\partial_1 n|\partial_2 n\rangle .
\tag{31.2}
$$

A form that needs no derivatives of eigenvectors follows from differentiating $H|m\rangle=E_m|m\rangle$ and projecting on $\langle n|$ with $n\neq m$: $\langle n|\partial_\mu m\rangle=\langle n|\partial_\mu H|m\rangle/(E_m-E_n)$. Insert a resolution of the identity into Eq. (31.2); the $m=n$ term is real and drops out of the imaginary part:

$$
\Omega_n=-2\,\mathrm{Im}\sum_{m\neq n}\frac{\langle n|\partial_1 H|m\rangle\langle m|\partial_2 H|n\rangle}{(E_n-E_m)^2}.
\tag{31.3}
$$

This is the formula the Lab 33 code uses. It is manifestly gauge invariant and singular only where bands touch.

### 31.1.2 From the Kubo formula to the Chern number (TKNN)

Take a band insulator in two dimensions with Bloch Hamiltonian $H(\mathbf k)$, velocity operator $v_\mu=\partial_{k_\mu}H$ and area $\mathcal A$. The static limit of the Kubo formula of [Chapter 4](ch04-linear-response.md) for non-interacting electrons, written in the sign convention we use in this course, is

$$
\sigma_{xy}=\frac{e^2}{\hbar}\,\frac{1}{\mathcal A}\sum_{\mathbf k}\sum_{n}^{\rm occ}\sum_{m}^{\rm unocc}
\frac{-2\,\mathrm{Im}\big[\langle n|v_x|m\rangle\langle m|v_y|n\rangle\big]}{(E_n-E_m)^2}.
$$

The sum over unoccupied $m$ can be extended to all $m\neq n$: for $n,m$ both occupied, the $(n,m)$ and $(m,n)$ terms have the same denominator, and $\langle m|v_x|n\rangle\langle n|v_y|m\rangle=\big(\langle n|v_x|m\rangle\langle m|v_y|n\rangle\big)^*$, so their imaginary parts cancel. Comparing with Eq. (31.3), the summand becomes $\Omega_n(\mathbf k)$. With $\frac{1}{\mathcal A}\sum_{\mathbf k}\to\int d^2k/(2\pi)^2$ and $e^2/(2\pi\hbar)=e^2/h$,

$$
\sigma_{xy}=\frac{e^2}{h}\sum_{n}^{\rm occ}C_n,\qquad
C_n=\frac{1}{2\pi}\int_{\rm BZ}\Omega_n(\mathbf k)\,d^2k ,
\tag{31.4}
$$

in the sign convention we use throughout the course (the one of Xiao, Chang and Niu, with $\mathbf A=i\langle u|\nabla_{\mathbf k} u\rangle$ and $\sigma_{xy}=(e^2/h)\sum C$). This is the Thouless-Kohmoto-Nightingale-den Nijs (TKNN) result. $C_n$ is an integer because the Brillouin zone is a torus without boundary: dividing it into two patches with smooth gauges, $\int\Omega$ equals the winding of the transition function around the patch boundary divided by $2\pi$, which is an integer.

!!! warning "Common mistake: signs"
    The carrier charge, the definition $\mathbf A=\pm i\langle u|\nabla u\rangle$ and the orientation ($xy$ vs $yx$) are three independent sign conventions, and papers differ. The labs check FHS against the Kubo formula, so relative signs in this course are consistent; compare magnitudes and relative signs with papers, not absolute signs.

### 31.1.3 The massive Dirac fermion and the Haldane model

Near a band touching, $H=v(k_x\sigma_x+k_y\sigma_y)+m\sigma_z$, i.e. $H=\mathbf d(\mathbf k)\cdot\boldsymbol\sigma$ with $\mathbf d=(vk_x,vk_y,m)$. For any two-band model the lower band has curvature

$$
\Omega_-=\frac{1}{2}\,\hat{\mathbf d}\cdot\big(\partial_{k_x}\hat{\mathbf d}\times\partial_{k_y}\hat{\mathbf d}\big),
\tag{31.5}
$$

(the solid angle swept by $\hat{\mathbf d}$, up to sign convention). For the Dirac model $\Omega_-=\frac{v^2 m}{2(v^2k^2+m^2)^{3/2}}$. Integrate over the plane in polar coordinates and substitute $u=v^2k^2$, $du=2v^2k\,dk$, so that $2\pi k\,dk\,v^2=\pi\,du$:

$$
\begin{aligned}
\frac{1}{2\pi}\int d^2k\,\Omega_-
&=\frac{1}{2\pi}\int_0^\infty \pi\,du\,\frac{m}{2(u+m^2)^{3/2}}
=\frac{m}{4}\Big[-2(u+m^2)^{-1/2}\Big]_0^\infty\\
&=\frac{m}{4}\cdot\frac{2}{|m|}=\frac{\mathrm{sgn}(m)}{2}.
\end{aligned}
$$

A single massive Dirac cone contributes half a Chern number. A lattice model has Dirac cones in pairs (fermion doubling), so a lattice Chern number is $C=\frac12\sum_{\rm valleys}\chi_v\,\mathrm{sgn}(m_v)$ with valley chiralities $\chi_v=\pm1$. In graphene the two valleys $K,K'$ have opposite chirality. A sublattice potential (Semenoff mass) gives $m_K=m_{K'}$ and $C=0$. Haldane's complex next-nearest-neighbour (NNN) hopping $t_2e^{\pm i\phi}$ gives $m_K=-m_{K'}=3\sqrt3\,t_2\sin\phi$ and $C=\pm1$. With both,

$$
C=\tfrac12\big[\mathrm{sgn}(M+3\sqrt3 t_2\sin\phi)-\mathrm{sgn}(M-3\sqrt3 t_2\sin\phi)\big]
\tag{31.6}
$$

up to an overall sign: the Chern insulator survives while the Haldane mass beats the Semenoff mass $M$, and the transition happens by closing the gap at one valley. **Topological transitions of non-interacting band insulators require a gap closing.** We will see interactions evade this.

### 31.1.4 Time reversal and the $\mathbb Z_2$ invariant

Time reversal for spin-1/2 is $\Theta=i\sigma_y K$ with $\Theta^2=-1$; Kramers' theorem makes every level at a time-reversal-invariant momentum (TRIM) doubly degenerate. A time-reversal-invariant insulator has total $C=0$, but it can still be topological. The Kane-Mele model is two time-reversed copies of the Haldane model:

$$
H_{\rm KM}=-t\sum_{\langle ij\rangle\sigma}c^\dagger_{i\sigma}c_{j\sigma}
+i\lambda\sum_{\langle\langle ij\rangle\rangle}\nu_{ij}\,c^\dagger_{i}s^z c_{j},
\qquad \nu_{ij}=\mathrm{sgn}(\mathbf d_1\times\mathbf d_2)_z ,
\tag{31.7}
$$

where $\mathbf d_1,\mathbf d_2$ are the two NN bonds traversed from $j$ to $i$. When $S^z$ is conserved, spin up is a Haldane model with $C_\uparrow$ and spin down has $C_\downarrow=-C_\uparrow$, so the **spin Chern number** $C_s=(C_\uparrow-C_\downarrow)/2=\pm1$, and the gap at $K$ is $6\sqrt3\lambda$ (the lab checks this: for $\lambda=0.1t$ it prints a gap of $1.0392\,t$). The robust invariant, which survives $S^z$-breaking perturbations such as Rashba coupling, is the $\mathbb Z_2$ index $\nu$. For inversion-symmetric crystals Fu and Kane showed

$$
(-1)^\nu=\prod_{\Gamma_i\in{\rm TRIM}}\ \prod_{m}^{\rm occ/2}\xi_{2m}(\Gamma_i),
\tag{31.8}
$$

with $\xi=\pm1$ the parity eigenvalues of one member of each occupied Kramers pair. When $S^z$ is conserved, $\nu=C_s\bmod 2$.

### 31.1.5 Computing Chern numbers on a grid: FHS

Discretise the BZ into $N\times N$ points $\mathbf k_{ij}$ and define link variables for the band (or set of bands) of interest,

$$
U_\mu(\mathbf k)=\frac{\det\langle u(\mathbf k)|u(\mathbf k+\hat\mu)\rangle}{\vert\det\langle u(\mathbf k)|u(\mathbf k+\hat\mu)\rangle\vert},
\qquad
F_{12}(\mathbf k)=\arg\big[U_1(\mathbf k)U_2(\mathbf k+\hat1)U_1(\mathbf k+\hat2)^{*}U_2(\mathbf k)^{*}\big],
\tag{31.9}
$$

where $\arg\in(-\pi,\pi]$. For small steps $U_\mu\simeq e^{\delta k\langle u|\partial_\mu u\rangle}=e^{-iA_\mu\delta k}$, so $F_{12}\simeq-\Omega\,\delta k^2$ and $C=-\frac{1}{2\pi}\sum_{\mathbf k}F_{12}(\mathbf k)$. Arbitrary eigenvector phases cancel around each plaquette, and the sum is an exact integer for *any* $N$ (each link appears twice with opposite orientation, so only branch-cut multiples of $2\pi$ survive); it equals $C$ once no plaquette encloses flux of magnitude $\pi$ or more. **The Bloch Hamiltonian must be periodic, $H(\mathbf k+\mathbf G)=H(\mathbf k)$.** The "atomic" gauge of `scslib.lattices.hk` (phases $e^{i\mathbf k\cdot\boldsymbol\delta}$ with intra-cell positions) is not, so the lab uses the periodic gauge, phases $e^{i\mathbf k\cdot\mathbf R}$; the two have identical eigenvalues and Chern numbers but different local Berry curvature.

## 31.2 Topological invariants of interacting systems

### 31.2.1 Why Bloch-band formulas fail and what replaces them

With interactions there are no single-particle eigenstates. Two routes survive. The **many-body Chern number** of Niu, Thouless and Wu twists boundary conditions by angles $(\theta_x,\theta_y)$ and computes the Berry curvature of the many-body ground state on the torus of twists; it is exact but needs the full ground state (ED or DMRG). The **Green's-function** route uses only the one-particle Green's function $G(\mathbf k,i\omega)$, which methods like DMFT, cluster DMFT, QMC and $GW$ produce routinely.

For a gapped interacting insulator in $2+1$ dimensions, the Hall conductance from the Kubo formula, evaluated to all orders and using Ward identities (Ishikawa and Matsuyama; Volovik), is $\sigma_{xy}=(e^2/h)N_2$ with

$$
N_2=\frac{1}{24\pi^2}\int d\omega\,d^2k\;\epsilon^{\mu\nu\rho}\,
\mathrm{Tr}\big[G\,\partial_\mu G^{-1}\,G\,\partial_\nu G^{-1}\,G\,\partial_\rho G^{-1}\big],
\tag{31.10}
$$

where $(\mu,\nu,\rho)$ run over $(\omega,k_x,k_y)$ with $G=G(\mathbf k,i\omega)$. $N_2$ is the winding number of the map $(\omega,\mathbf k)\mapsto G\in GL(n,\mathbb C)$; it is an integer as long as $G$ has neither poles nor zeros on the integration domain (no gapless excitations and no zeros of $\det G$).

### 31.2.2 The topological Hamiltonian

Equation (31.10) is a three-dimensional integral over frequency. Wang and Zhang showed that it can be collapsed. Write $G^{-1}(\mathbf k,i\omega)=i\omega-H_0(\mathbf k)-\Sigma(\mathbf k,i\omega)$ and consider the one-parameter family

$$
G_s^{-1}(\mathbf k,i\omega)=(1-s)\,G^{-1}(\mathbf k,i\omega)+s\,\big[i\omega+G^{-1}(\mathbf k,0)\big],\qquad s\in[0,1].
$$

Step 1. For $s=1$, $G_1^{-1}=i\omega-H_t(\mathbf k)$ with

$$
H_t(\mathbf k)\equiv -G^{-1}(\mathbf k,i\omega=0)=H_0(\mathbf k)+\Sigma(\mathbf k,0).
\tag{31.11}
$$

Step 2. $G^{-1}(\mathbf k,i\omega)$ is Hermitian-plus-$i\times$(positive-definite) structure: for a Lehmann representation, $\mathrm{Im}\,G^{-1}(\mathbf k,i\omega)$ has the sign of $\omega$ for $\omega\ne0$, and $G^{-1}(\mathbf k,0)$ is Hermitian. Hence for every $s$ the eigenvalues of $G_s^{-1}$ have non-zero imaginary part at $\omega\neq0$, and at $\omega=0$, $G_s^{-1}=G^{-1}(\mathbf k,0)$ is the same for all $s$ and has no zero eigenvalue in a gapped phase. So $\det G_s^{-1}\neq0$ along the whole path.

Step 3. $N_2$ is a homotopy invariant, so $N_2[G]=N_2[G_1]$, and for the non-interacting form $G_1$ the frequency integral is elementary and gives back the TKNN formula for the eigenvectors of $H_t$. Therefore

$$
N_2[G]=\sum_{n:\ \epsilon_n^t(\mathbf k)<0}C_n[H_t],
\tag{31.12}
$$

the sum of Chern numbers of the "occupied" (negative-eigenvalue) bands of the topological Hamiltonian. The same argument applies to the $\mathbb Z_2$ invariant (with the Fu-Kane parity formula applied to $H_t$ at the TRIM). This is how DFT+DMFT and QMC studies compute invariants in practice: obtain $\Sigma(\mathbf k,0)$, which for a local self-energy is a $\mathbf k$-independent matrix, add it to the Wannier Hamiltonian, and run FHS on $H_t$.

!!! warning "Where the topological Hamiltonian can mislead"
    1. **Zeros of $G$.** In a Mott insulator $\Sigma(\mathbf k,\omega)$ can diverge, $\Sigma\sim\Delta^2/\omega$, so $G$ has *zeros*. Then $H_t$ has eigenvalues at infinity, and invariants can change through zeros rather than poles (Gurarie). The bulk-boundary correspondence for Green's-function zeros does not imply physical edge states.
    2. **Fractionalised phases.** Fractional Chern insulators and topologically ordered states are not captured by any single-particle invariant: their $\sigma_{xy}$ is fractional and requires many-body methods.
    3. **Approximate self-energies.** A DMFT self-energy is local; $H_t$ then differs from $H_0$ by $\mathbf k$-independent shifts and splittings, so DMFT can only renormalise masses and level splittings, not create Berry curvature from nothing.

!!! example "Kagome check"
    In Fe3Sn2 or Co3Sn2S2, local correlations renormalise the $d$ bands ($Z<1$) and shift orbital energies ($\mathrm{Re}\,\Sigma(0)$). The shift can move a Weyl point or massive Dirac point relative to $E_F$ and so change the measured anomalous Hall conductivity, while the Chern numbers of $H_t$ stay fixed.

## 31.3 The Kane-Mele-Hubbard model

### 31.3.1 Model and symmetries

$$
H_{\rm KMH}=H_{\rm KM}+U\sum_i n_{i\uparrow}n_{i\downarrow},
\tag{31.13}
$$

at half filling on the honeycomb lattice. Symmetries: $U(1)$ charge, time reversal, $S^z$ conservation (so the spin symmetry is $U(1)\rtimes\mathbb Z_2$, not $SU(2)$), and the lattice point group. At $\lambda=0$ the half-filled honeycomb Hubbard model is a semimetal up to a Néel transition; unbiased auxiliary-field QMC (sign-free on the bipartite lattice) puts it at $U_c\approx3.8$–$3.9\,t$, while Hartree-Fock gives $U_c^{\rm HF}\approx2.2t$. With $\lambda>0$ there is no sign problem either (spin up and spin down are complex conjugates of each other, so the fermion determinant is $|\det|^2$), and QMC (Hohenadler, Lang and Assaad) established a quantum spin Hall (QSH) insulator at small $U$ and an antiferromagnetic (AFM) insulator with **in-plane** order at large $U$.

### 31.3.2 Why the order is in-plane: strong coupling

At large $U$ the NNN term $i\lambda\nu_{ij}s^z$ is a spin-dependent hopping $t^\sigma_{ij}=i\lambda\nu_{ij}\sigma$. For a hopping $t_\sigma=|t|e^{i\sigma\theta}$, second-order perturbation theory (as in [Chapter 7](ch07-strong-coupling.md)) gives

$$
H_{ij}^{\rm eff}=\frac{4|t|^2}{U}\Big[S_i^zS_j^z+\cos2\theta\,(S_i^xS_j^x+S_i^yS_j^y)+\sin2\theta\,(\mathbf S_i\times\mathbf S_j)_z-\tfrac14\Big].
$$

(derived in Problem 31.3). For Kane-Mele $\theta=\pi/2$, so $\cos2\theta=-1$, $\sin2\theta=0$:

$$
H_{\rm eff}=J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j
+J_2\sum_{\langle\langle ij\rangle\rangle}\big(S_i^zS_j^z-S_i^xS_j^x-S_i^yS_j^y\big),
\qquad J=\frac{4t^2}{U},\ J_2=\frac{4\lambda^2}{U}.
\tag{31.14}
$$

In the Néel state NNN spins are parallel. For order along $z$ the $J_2$ term costs $+J_2/4$ per NNN bond; for in-plane order it gains $-J_2/4$. So the SOC generates an **easy-plane** anisotropy and the order is in the $xy$ plane, as found by Rachel and Le Hur in mean field and confirmed by QMC.

### 31.3.3 Hartree-Fock decoupling

Decouple $Un_{i\uparrow}n_{i\downarrow}$ in all channels (Hartree and Fock), with a uniform density $\langle n_i\rangle=1$ and a staggered moment $\langle\mathbf S_i\rangle=\epsilon_i\frac m2\hat{\mathbf e}$, $\epsilon_{A/B}=\pm1$:

$$
Un_{i\uparrow}n_{i\downarrow}\ \to\ \frac U2 n_i-2U\langle\mathbf S_i\rangle\cdot\mathbf S_i+U\langle\mathbf S_i\rangle^2-\frac U4 .
$$

Check for $\hat{\mathbf e}=\hat z$: with $\langle n_{i\sigma}\rangle=(1+\sigma\epsilon_i m)/2$ the Hartree form $U(\langle n_\uparrow\rangle n_\downarrow+\langle n_\downarrow\rangle n_\uparrow-\langle n_\uparrow\rangle\langle n_\downarrow\rangle)$ equals $\frac U2n_i-\frac{U\epsilon_im}{2}(n_{i\uparrow}-n_{i\downarrow})-\frac U4(1-m^2)$, which matches because $-2U\langle S^z\rangle S^z=-\frac{U\epsilon_im}{2}(n_\uparrow-n_\downarrow)$ and $U\langle S\rangle^2-U/4=Um^2/4-U/4$. The mean-field Hamiltonian is therefore $H_{\rm KM}-M\sum_i\epsilon_i\,\hat{\mathbf e}\cdot\boldsymbol\sigma_i$ with $M=Um/2$, and the energy per site at half filling is

$$
\frac{E(m)}{N}=\frac1N\sum_{\rm occ}\varepsilon_{\mathbf k}(M)+\frac U4+\frac{Um^2}{4},\qquad M=\frac{Um}{2}.
\tag{31.15}
$$

Minimising Eq. (31.15) over $m$ is equivalent to the self-consistency $m=\langle n_\uparrow-n_\downarrow\rangle_A$ (Hellmann-Feynman). The lab minimises it directly for $\hat{\mathbf e}=\hat x$ and $\hat{\mathbf e}=\hat z$.

### 31.3.4 Gap closing or not: the algebra of masses

Expand around a Dirac point. Use Pauli matrices $\tau$ (valley), $\sigma$ (sublattice), $s$ (spin). The low-energy Hamiltonian is

$$
H=v(\tau_zk_x\sigma_x+k_y\sigma_y)+m_{\rm KM}\,\tau_z\sigma_zs_z-M\,\sigma_z(\hat{\mathbf e}\cdot\mathbf s),
\qquad m_{\rm KM}=3\sqrt3\lambda .
$$

**$z$ order.** Both mass terms are diagonal in $s_z$ and $\tau_z$. In the sector $(\tau,s)$ the mass is $m_{\tau s}=\tau s\,m_{\rm KM}-sM$. It vanishes for $\tau=+1$ (spin up) or $\tau=-1$ (spin down) when

$$
M=\frac{Um}{2}=3\sqrt3\lambda ,
\tag{31.16}
$$

and the gap closes: this is a conventional topological transition, $C_s:1\to0$, through a Dirac point in each spin sector.

**In-plane order.** $\sigma_z s_x$ anticommutes with $\tau_z\sigma_zs_z$ (because $s_x$ anticommutes with $s_z$ and the $\sigma_z$ factors commute) and with the kinetic terms (which contain $\sigma_x,\sigma_y$). Squaring $H$ gives $E^2=v^2k^2+m_{\rm KM}^2+M^2$: the gap $2\sqrt{m_{\rm KM}^2+M^2}$ **never closes**. The QSH state is nevertheless destroyed the moment $M\neq0$, because the in-plane Néel order breaks time reversal *and* the $U(1)$ spin rotation that protects $C_s$: the invariant is not defined in the ordered phase. A symmetry-protected topological phase can end by symmetry breaking without a gap closing.

The lab reproduces both scenarios. Its printed numbers for $\lambda=0.1t$: in-plane order sets in at $U_c^x=2.661t$, $z$ order at $U_c^z=3.120t$ (it is never the ground state), and the $z$-constrained state loses $C_s$ at $U_{\rm top}=3.137t$, where Eq. (31.16) holds. With $\lambda=0$ the same code gives $U_c=2.266t$ on its $36\times36$ grid, close to the thermodynamic-limit Hartree-Fock value $\approx2.23t$.

!!! note "Mean field versus QMC"
    Hartree-Fock overestimates order: QMC puts the QSH-to-AFM transition at considerably larger $U$ (see the published phase diagrams). The HF *topology* — QSH at small $U$, in-plane AFM at large $U$ — is right, and QMC finds the magnetic transition consistent with 3D XY universality, as expected for an easy-plane order parameter in 2+1 dimensions.

## 31.4 Interaction-driven topological phases

### 31.4.1 The topological Mott insulator idea

Raghu, Qi, Honerkamp and Zhang asked whether interactions alone could *generate* the complex NNN hopping of the Haldane or Kane-Mele models in a system with no spin-orbit coupling. Consider spinless (or spinful) fermions on the honeycomb lattice with NN and NNN repulsion,

$$
H=-t\sum_{\langle ij\rangle}(c^\dagger_ic_j+{\rm h.c.})+V_1\sum_{\langle ij\rangle}n_in_j+V_2\sum_{\langle\langle ij\rangle\rangle}n_in_j .
$$

Decouple $V_2$ in the Fock (exchange) channel: $V_2n_in_j\to-V_2\big(\chi_{ij}c^\dagger_jc_i+{\rm h.c.}\big)+V_2|\chi_{ij}|^2$ with bond order parameter $\chi_{ij}=\langle c^\dagger_ic_j\rangle$. A purely imaginary $\chi_{ij}=i\eta\,\nu_{ij}$ with the Haldane sign pattern turns the mean-field Hamiltonian into the Haldane model with $t_2\sin\phi\to V_2\eta$. The gain in energy comes from opening a gap at the Dirac points. In the spinful version the analogous spin-dependent decoupling gives a Kane-Mele term, hence the name **topological Mott insulator** (TMI): a topological phase whose band topology is a spontaneously broken symmetry (time reversal for the Chern version, spin rotation for the QSH version).

The argument is energetically delicate. The Dirac density of states vanishes, so the mass appears only above a threshold $V_2^c$, where $V_1$ and $V_2$ also drive charge-density-wave and Kekulé orders that gap the Dirac points without topology. ED and DMRG studies of the spinless honeycomb model (search arXiv for "topological Mott insulator honeycomb") found that these orders pre-empt the quantum anomalous Hall state in the simplest model. The idea survives where competing orders are weaker or the band touching is quadratic (finite density of states, weak-coupling instability).

!!! example "Kagome check"
    The kagome flat band touches the quadratic band at $\Gamma$ ($E=+2t$ here). A quadratic touching has a finite density of states, so weak interactions already produce log-divergent susceptibilities toward gap-opening orders, including Haldane-like imaginary bond order; unbiased numerics find it competing with charge and bond orders. The loop-current proposals for AV3Sb5 ([Chapters 19](ch19-density-waves.md) and [29](ch29-kagome-metals.md)) are a close cousin: $\mathrm{Im}\,\chi_{ij}\neq0$ breaks time reversal and carries Berry curvature.

### 31.4.2 Interaction-driven transitions out of topological phases

Section 31.3 gives the general lesson. Interactions can end a topological phase (i) by renormalising band parameters until a gap closes, (ii) by symmetry breaking that removes the protecting symmetry, with no gap closing, or (iii) through *zeros* of $G$ at a Mott transition. They can also reduce the classification itself: Fidkowski and Kitaev showed that the $\mathbb Z$ classification of a class of 1D superconductors collapses to $\mathbb Z_8$ with interactions.

## 31.5 Flat Chern bands and fractional Chern insulators

### 31.5.1 Why flat Chern bands

The fractional quantum Hall effect needs (i) a partially filled band, (ii) interactions large compared with the bandwidth, and (iii) the right "quantum geometry" — that of a Landau level. A **flat Chern band** in a lattice supplies all three without a magnetic field. When such a band is partially filled, the many-body problem is the interaction projected onto the band:

$$
H_{\rm proj}=\frac{1}{2\mathcal A}\sum_{\mathbf q}V(\mathbf q)\,\bar\rho(\mathbf q)\bar\rho(-\mathbf q),\qquad
\bar\rho(\mathbf q)=\sum_{\mathbf k}\langle u_{\mathbf k}|u_{\mathbf k+\mathbf q}\rangle\,c^\dagger_{\mathbf k}c_{\mathbf k+\mathbf q}.
\tag{31.17}
$$

The form factors $\langle u_{\mathbf k}|u_{\mathbf k+\mathbf q}\rangle$ carry all information about the Bloch states. For small $\mathbf q$,

$$
\langle u_{\mathbf k}|u_{\mathbf k+\mathbf q}\rangle\simeq\exp\Big[-iq_\mu A_\mu-\tfrac12 q_\mu q_\nu\,g_{\mu\nu}(\mathbf k)+\ldots\Big],
$$

where $g_{\mu\nu}=\mathrm{Re}\,\langle\partial_\mu u|(1-|u\rangle\langle u|)|\partial_\nu u\rangle$ is the quantum metric and $\Omega=-2\,\mathrm{Im}\langle\partial_x u|(1-|u\rangle\langle u|)|\partial_y u\rangle$ the Berry curvature. Both come from the quantum geometric tensor, and positivity of $Q_{\mu\nu}=\langle\partial_\mu u|(1-P)|\partial_\nu u\rangle$ gives the inequality

$$
\mathrm{tr}\,g(\mathbf k)\ \ge\ |\Omega(\mathbf k)| .
\tag{31.18}
$$

For the lowest Landau level both sides are constant and equal. The projected density operators of the lowest Landau level obey the Girvin-MacDonald-Platzman (GMP) algebra; the algebra of $\bar\rho(\mathbf q)$ in a Chern band reproduces it to leading order in $q$ only if $\Omega$ is uniform. Numerical studies found FCIs most stable when the bandwidth is small compared with the interaction, $\Omega(\mathbf k)$ is nearly uniform, and the trace condition is nearly saturated — the "ideal band" criteria now used to screen moiré and kagome bands.

### 31.5.2 The flatness ratio

For a band separated from the rest of the spectrum by a gap $\Delta$,

$$
f=\frac{\Delta}{W},\qquad W=\max_{\mathbf k}\varepsilon_{\mathbf k}-\min_{\mathbf k}\varepsilon_{\mathbf k}.
\tag{31.19}
$$

An FCI requires $W\ll V\ll\Delta$: interactions must dominate the bandwidth but not mix in remote bands. Tang, Mei and Wen showed in 2011 that the kagome lattice with a flux on the NN bonds and real further-neighbour hoppings gives a Chern band with a large flatness ratio, and argued (with Sun, Gu, Katsura and Das Sarma, and Neupert, Santos, Chamon and Mudry, in companion papers) that a 1/3-filled flat Chern band hosts a lattice analogue of the $\nu=1/3$ Laughlin state. Exact diagonalisation (Sheng, Gu, Sun and Sheng; Regnault and Bernevig) confirmed FCIs: three quasi-degenerate torus ground states, spectral flow with Hall conductance $1/3$, and entanglement spectra with quasihole counting.

### 31.5.3 The kagome flux model

Put a phase on each NN bond, oriented $A\to B\to C\to A$:

$$
H=-t_1\sum_{\langle ij\rangle}\big(e^{i\phi\nu_{ij}}c^\dagger_ic_j+{\rm h.c.}\big)
-t_2\sum_{\langle\langle ij\rangle\rangle}c^\dagger_ic_j-t_3\sum_{\langle\langle\langle ij\rangle\rangle\rangle}c^\dagger_ic_j ,
\tag{31.20}
$$

with $\nu_{ij}=+1$ for $(i,j)$ in the cyclic order and $-1$ against it. The up triangle $A(0,0)\to B(\tfrac12,0)\to C(\tfrac14,\tfrac{\sqrt3}{4})$ is traversed counterclockwise; the down triangle is its image under inversion, and inversion in two dimensions is a rotation by $\pi$, which preserves orientation, so the same rule is counterclockwise there too. The flux through each triangle is $3\phi$ and through each hexagon $-6\phi$; the total per unit cell (two triangles and one hexagon) is zero. Like the Haldane model, it is a Chern insulator without net field; the same flux arises from the Berry phase of conduction electrons in a non-coplanar (chiral) spin texture on the kagome lattice (Ohgushi, Murakami and Nagaosa). The third-neighbour term $t_3$ here contains all bonds of length $a$ between sites of the same sublattice: the ones that pass straight through a site and the ones that cross a hexagon.

With $t_2=t_3=\phi=0$, the band structure is the familiar flat band at $E=+2t_1$ touching a quadratic band at $\Gamma$, with Dirac points at $K$ ($E=-t_1$). With $\phi\neq0$ all band touchings gap out. The bands acquire Chern numbers, and further-neighbour hoppings can be tuned to make the *lowest* band extremely flat. The lab optimises $f$ numerically and computes $C$ with FHS: see Lab 31 below.

### 31.5.4 Experiments

In 2023 several groups observed the fractional quantum anomalous Hall effect — FCIs at zero field — in twisted bilayer MoTe2 (Cai et al.; Zeng et al.; Park et al.; Xu et al.), and in 2024 Lu et al. observed it in rhombohedral pentalayer graphene on hBN ([Chapter 30](ch30-moire-flat-bands.md)). The flat bands that ARPES sees in the crystalline kagome metals CoSn, FeSn and Fe3Sn2 are neither isolated nor partially filled at an FCI-friendly filling, so they are not FCI candidates as they stand.

## 31.6 Pyrochlore iridates and correlated Weyl semimetals

### 31.6.1 Weyl nodes as monopoles of Berry curvature

In three dimensions, a twofold band crossing at $\mathbf k_0$ needs no symmetry: three parameters $\mathbf k$ can tune three Pauli coefficients through zero. Near it

$$
H=\chi\,v\,(\mathbf k-\mathbf k_0)\cdot\boldsymbol\sigma ,\qquad \chi=\pm1 .
\tag{31.21}
$$

The lower band has $\mathbf A$ of a Dirac monopole and curvature $\boldsymbol\Omega_-=\chi\,\hat{\mathbf q}/(2q^2)$ with $\mathbf q=\mathbf k-\mathbf k_0$ (sign convention as in Eq. (31.5)). The flux through a sphere around the node is $\oint\boldsymbol\Omega\cdot d\mathbf S=\chi\,\frac{1}{2q^2}\,4\pi q^2=2\pi\chi$: a Weyl node is a source or sink of Berry flux with charge $\chi$. Since the BZ is closed, the total charge vanishes (Nielsen-Ninomiya): Weyl nodes come in pairs of opposite chirality. A 2D slice at fixed $k_z$ between a pair of nodes has Chern number $\pm1$, which gives (i) Fermi-arc surface states connecting the projections of the nodes and (ii) an intrinsic anomalous Hall conductivity proportional to the node separation, $\sigma_{xy}=\frac{e^2}{h}\frac{\Delta k_z}{2\pi}$ per pair (with $E_F$ at the nodes).

### 31.6.2 Pyrochlore iridates

In $R_2$Ir$_2$O$_7$ ($R$ = rare earth or Y) the Ir$^{4+}$ ions sit on a pyrochlore lattice. Strong spin-orbit coupling splits the $t_{2g}$ levels into a filled $j_{\rm eff}=3/2$ quartet and a half-filled $j_{\rm eff}=1/2$ doublet, whose bandwidth is narrow enough that a moderate $U$ matters. Wan, Turner, Vishwanath and Savrasov computed the band structure with LSDA+$U$ and found, as $U$ increases: a metal, then a Weyl semimetal with all-in-all-out (AIAO) magnetic order and 24 Weyl nodes, then an AIAO Mott insulator. The Weyl phase is the window where the AIAO order is strong enough to split the quadratic band touching at $\Gamma$ into Weyl nodes but not strong enough to annihilate them. The correlated Weyl semimetal exists only because of the magnetic order, which is itself driven by $U$: topology and correlation are entangled. Experimentally the iridates show metal-insulator transitions concomitant with AIAO order, but direct spectroscopic confirmation of the Weyl phase has been difficult because its window in $U$ is narrow.

### 31.6.3 Weyl-Kondo semimetals

In heavy-fermion compounds ([Chapter 27](ch27-heavy-fermions.md)) the Kondo effect builds narrow quasiparticle bands of width $\sim T_K$. Without inversion symmetry and with strong $f$-electron spin-orbit coupling, these heavy bands can cross at Weyl nodes very close to $E_F$, with velocities $v$ reduced by the Kondo renormalisation. Lai, Grefe, Paschen and Si proposed this **Weyl-Kondo semimetal** for noncentrosymmetric Ce3Bi4Pd3 and predicted a specific heat $C\propto T^3/v^3$ with a huge prefactor; Dzsaber and collaborators reported such a $T^3$ term and, later, a spontaneous Hall response. Here the topological band structure belongs to the *renormalised* quasiparticles, i.e. to $H_t$ of Section 31.2.

## 31.7 The magnetic kagome Weyl semimetal Co3Sn2S2 and the anomalous Hall effect

### 31.7.1 Anomalous velocity and the intrinsic AHE

Semiclassically, the band velocity of a wave packet acquires an anomalous term,

$$
\dot{\mathbf r}=\frac{\partial\varepsilon_n}{\hbar\,\partial\mathbf k}-\dot{\mathbf k}\times\boldsymbol\Omega_n(\mathbf k),\qquad
\hbar\dot{\mathbf k}=-e\mathbf E .
\tag{31.22}
$$

Summed over occupied states it gives a Hall current independent of the scattering time — the **intrinsic** anomalous Hall effect of Karplus and Luttinger, $\sigma_{xy}^{\rm int}\propto\sum_n\int d^3k\,f_n\Omega_{n,z}$. Time reversal forces $\Omega_n(\mathbf k)=-\Omega_n(-\mathbf k)$ and kills it. The curvature is largest where SOC splits near-degenerate bands (gapped nodal lines, Weyl nodes), so the intrinsic AHE probes band topology near $E_F$. [Chapter 33](ch33-transport-strange-metals.md) computes $\sigma_{xy}(\mu)$ for the kagome flux model and treats the extrinsic mechanisms.

### 31.7.2 Co3Sn2S2

Co3Sn2S2 is a layered shandite with Co kagome layers. It orders ferromagnetically below $T_C\approx175$ K with a small out-of-plane moment (about $0.3\,\mu_B$ per Co). DFT predicted, and ARPES and STM confirmed, a magnetic Weyl semimetal: the exchange splitting leaves one spin species with nodal lines near $E_F$, spin-orbit coupling gaps them except at Weyl points, and Fermi-arc surface states were imaged (Liu et al. and Morali et al., 2019). The anomalous Hall conductivity is large, of order $10^3$ S/cm, and the Hall angle $\sigma_{xy}/\sigma_{xx}$ reaches 10-20 per cent (Liu et al. 2018; Wang et al. 2018). DFT Berry-curvature calculations reproduce its size, supporting an intrinsic origin.

Correlations matter because the Weyl points sit within tens of meV of $E_F$ and $\sigma_{xy}$ integrates a sharply peaked curvature, so modest band renormalisations can change it by tens of per cent; and the small-moment itinerant ferromagnetism that creates the Weyl phase is itself a correlation problem.

!!! example "Kagome check: the family"
    - **Fe3Sn2**: ferromagnetic bilayer kagome with massive Dirac fermions (Ye et al. 2018) and a spin-orbit tunable flat band (Yin et al. 2018).
    - **Mn3Sn**: a noncollinear antiferromagnet on kagome layers with a large room-temperature AHE despite a tiny net moment (Nakatsuji, Kiyohara and Higo, 2015); the order, a cluster magnetic octupole, breaks the symmetries that would cancel the curvature.
    - **AV3Sb5**: no long-range magnetic order, yet a large AHE is reported in the charge-ordered state; see [Chapter 33](ch33-transport-strange-metals.md) for why this must be stated cautiously.

## 31.8 Worked examples

### Worked example 31.1 — The Chern number of the kagome flux model at small $\phi$

Take $t_2=t_3=0$ and small $\phi>0$. At $\phi=0$ the lowest two bands touch at the Dirac points $K,K'$ ($E=-t_1$) and the upper two at $\Gamma$ (the quadratic touching at $E=+2t_1$). A small flux gaps both.

**Step 1 (Dirac points).** Project $H$ onto the two degenerate states at $K$. To first order in $\phi$ the phase factors $e^{\pm i\phi}\approx1\pm i\phi$ add a term $-i\phi t_1\nu_{ij}$, which is odd under time reversal and acts as a Haldane mass of opposite sign at $K$ and $K'$, because time reversal maps $K\to K'$ and flips the sign of an imaginary hopping. The lowest band therefore has $|C_1|=\frac12+\frac12=1$.

**Step 2 (quadratic touching).** A quadratic band touching carries Berry flux $\pm2\pi$ distributed between the two bands. Gapping it with a T-breaking mass transfers Chern number $\pm1$ between the middle and the top band.

**Step 3 (sum rule).** $C_1+C_2+C_3=0$, because the sum is the Chern number of the full $3\times3$ space, which is trivial. With $C_1=\pm1$ and the flux transferred at $\Gamma$, the result is $(C_1,C_2,C_3)=(\pm1,0,\mp1)$ — which is what Lab 33 prints for $\phi=0.15$: Kubo and FHS both give $(+1,0,-1)$.

### Worked example 31.2 — Flatness ratio from printed numbers

The lab prints, for the optimised parameters $\phi=0.6800$ ($0.216\pi$), $t_2=-0.0242\,t_1$, $t_3=-0.1228\,t_1$: bandwidth $W=0.0068\,t_1$ and gap $\Delta=1.9595\,t_1$, hence $f=\Delta/W=289$. With $t_1\approx0.3$ eV (the order of a $d$-band kagome hopping), $W\approx2$ meV and $\Delta\approx0.6$ eV. An FCI requires an interaction scale $V$ with $W\ll V\ll\Delta$: a nearest-neighbour repulsion of 50-100 meV would satisfy both inequalities by a wide margin. The fine tuning lies elsewhere: real kagome materials do not have purely imaginary flux phases or these further-neighbour ratios, and their flat bands are not isolated.

## Lab 31 — Flat Chern bands and the Kane-Mele-Hubbard transition

Run from the repository root:

```bash
python3 code/labs/ch31_topology_correlations.py
```

It takes about 30 s of CPU time and writes two figures to `docs/figures/ch31/`.

**What the script does.** *Part A* builds Eq. (31.20) in the periodic gauge, checks it against `lattices.kagome().bands` at $\phi=t_2=t_3=0$, scans the flatness on a $(\phi,t_2)$ grid at $t_3=0$, refines all three parameters with Nelder-Mead from four starts (the landscape has several local optima), and computes Chern numbers with FHS. *Part B* minimises the Hartree-Fock energy (31.15) of the Kane-Mele-Hubbard model with a Néel field along $x$ or $z$, computes the gap and, for $z$ order, $C_\uparrow$ and $C_\downarrow$; onsets are found by bisection and $U_{\rm top}$ by root-finding on $Um_z/2-3\sqrt3\lambda$.

![Kagome flat Chern band](../figures/ch31/kagome_flat_chern.png)

*Left:* flatness of the lowest band at $t_3=0$; the best grid point (star) gives $f=16.1$ at $\phi=0.736$, $t_2=-0.175$. *Middle:* bands of the optimised model. *Right:* the FHS field strength of the flat band, i.e. its Berry curvature times the plaquette area, in units of $2\pi/N^2$. It is far from uniform even though the band is nearly flat.

**Numbers printed (this run).**

| quantity | value |
|---|---|
| best $f$ on the $(\phi,t_2)$ grid, $t_3=0$ | 16.1 at $\phi=0.736$, $t_2=-0.175$ |
| optimised $(\phi,t_2,t_3)$ | $(0.6800,\,-0.0242,\,-0.1228)$, $\phi=0.216\pi$ |
| bandwidth $W$, gap $\Delta$ | $0.0068\,t_1$, $1.9595\,t_1$ |
| flatness $f$ ($60\times60$ grid) | 289.3 |
| one local optimum (start $t_3=+0.15$) | $f=31.9$ |
| FHS Chern numbers ($36\times36$) | $C_1=+1,\ C_2=0,\ C_3=-1$ |
| FHS on an $8\times8$ grid | $C_1=+1$ |

![Kane-Mele-Hubbard mean field](../figures/ch31/kane_mele_hubbard_mf.png)

*Left:* staggered moment for in-plane ($m_x$) and $z$ ($m_z$) order at $\lambda=0.1t$, and for $\lambda=0$ (dotted). *Middle:* charge gap. With $z$ order the gap closes at $U_{\rm top}$; with in-plane order it only grows. *Right:* $|C_s|$ of the $z$-constrained state.

Printed numbers for $\lambda=0.1t$: QSH gap at $K$ $6\sqrt3\lambda=1.0392\,t$ (the minimum on the shifted $36\times36$ grid is $1.0512\,t$, since the grid misses $K$); $C_\uparrow=-1$, $C_\downarrow=+1$ at $U=0$; $U_c=2.266\,t$ at $\lambda=0$; $U_c^x=2.661\,t$; $U_c^z=3.120\,t$; $U_{\rm top}=3.137\,t$; and $E_x-E_z=-1.28\times10^{-2}\,t$ per site at $U=3.30\,t$.

Checks that pass (asserted): the periodic-gauge kagome Hamiltonian equals scslib's; the flat band has $|C|=1$ and the Chern numbers sum to zero; the QSH phase has $C_\uparrow=-C_\downarrow=\pm1$; the $\lambda=0$ HF transition lies between $2.1t$ and $2.5t$; in-plane order has the lower energy and sets in first; with in-plane order the gap never drops below its $U=0$ value; $|C_s|=1$ below $U_c^z$ and $0$ above $U_{\rm top}$.

**What to look for.** The flat band's curvature is concentrated in two lobes, so a flat Chern band is not automatically a good FCI host (Eq. (31.18)); the FHS integer is exact even on an $8\times8$ grid; and the two order directions end the QSH phase differently, as derived in Section 31.3.4.

!!! tip "Try this"
    1. Add a cost $-\lambda_\Omega\,\sigma(\Omega)/\bar\Omega$ to the optimisation, where $\sigma(\Omega)$ is the standard deviation of the curvature over the BZ, and find parameters that make the curvature uniform at the price of some flatness. Plot both figures of merit along the Pareto front.
    2. Replace the $z$ or $x$ Néel field by a canted one, $\hat{\mathbf e}=(\sin\theta,0,\cos\theta)$, and plot $E(\theta)$ at $U=4t$. Fit it to $K_{\rm eff}\cos^2\theta$ and compare $K_{\rm eff}$ with the strong-coupling estimate from Eq. (31.14), which is of order $J_2\propto\lambda^2/U$ per NNN bond.

## Quiz

**Q1 (single answer).** The FHS lattice Chern number of an isolated band computed on an $N\times N$ grid is

- **A.** an integer only in the limit $N\to\infty$;
- **B.** an integer for any $N$, equal to the true Chern number once no plaquette encloses Berry flux of magnitude $\pi$ or more;
- **C.** a real number that converges as $1/N^2$;
- **D.** an integer only if the eigenvectors are chosen in a smooth gauge.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Each link appears in two plaquettes with opposite orientation, so $\sum F_{12}$ is a sum of branch-cut multiples of $2\pi$: an integer for any $N$ (A, C wrong).
    2. Eigenvector phases cancel in every plaquette product, so no smooth gauge is needed (D wrong).
    3. The integer equals $C$ once every plaquette flux lies in $(-\pi,\pi]$. Lab 31 gets $C=1$ on an $8\times8$ grid.

**Q2 (multiple answers).** Which statements about the topological Hamiltonian $H_t(\mathbf k)=-G^{-1}(\mathbf k,0)$ are true?

- **A.** It equals $H_0(\mathbf k)+\Sigma(\mathbf k,\omega=0)$.
- **B.** Its eigenvalues are the quasiparticle energies measured by ARPES.
- **C.** The Chern numbers of its negative-eigenvalue bands give the Hall conductance of a gapped interacting insulator.
- **D.** It is always well defined in a Mott insulator.

??? success "Answer and line-by-line reasoning"
    **A and C.**

    1. A: $G^{-1}=i\omega-H_0-\Sigma$; at $\omega=0$, $-G^{-1}=H_0+\Sigma(\mathbf k,0)$. True.
    2. B: quasiparticle poles solve $\omega-H_0-\mathrm{Re}\,\Sigma(\mathbf k,\omega)=0$ at finite $\omega$ and are weighted by $Z$; $H_t$ uses $\Sigma$ at zero frequency only. False in general; it agrees only for quasiparticles at $E_F$.
    3. C: this is the Wang-Zhang theorem, Eq. (31.12). True.
    4. D: in a Mott insulator $\Sigma(\mathbf k,0)$ can diverge (zeros of $G$), so $H_t$ can have infinite eigenvalues. False.

**Q3 (single answer).** In the Kane-Mele-Hubbard model with in-plane Néel order of size $M$, the gap at the Dirac point is

- **A.** $2|m_{\rm KM}-M|$
- **B.** $2\sqrt{m_{\rm KM}^2+M^2}$
- **C.** $2(m_{\rm KM}+M)$
- **D.** zero at $M=m_{\rm KM}$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The in-plane Néel term $\sigma_zs_x$ anticommutes with the Kane-Mele mass $\tau_z\sigma_zs_z$ and with the kinetic terms.
    2. Mutually anticommuting terms add in quadrature: $H^2=v^2k^2+m_{\rm KM}^2+M^2$.
    3. The gap at $k=0$ is $2\sqrt{m_{\rm KM}^2+M^2}$ and never closes. A and D describe the $z$-ordered case.

**Q4 (multiple answers).** Why is the Néel order of the Kane-Mele-Hubbard model in-plane?

- **A.** Spin-orbit coupling produces an easy-plane NNN exchange $J_2(S^zS^z-S^xS^x-S^yS^y)$ at strong coupling.
- **B.** In-plane order anticommutes with the QSH mass and so gains more band energy in mean field.
- **C.** The Mermin-Wagner theorem forbids $z$ order at $T=0$.
- **D.** The model has full $SU(2)$ symmetry.

??? success "Answer and line-by-line reasoning"
    **A and B.**

    1. A follows from Eq. (31.14) with $\theta=\pi/2$. True.
    2. B: with anticommuting masses the gap grows as $\sqrt{m_{\rm KM}^2+M^2}$, lowering the occupied band energy more than a commuting mass, which partly *cancels* $m_{\rm KM}$ in one spin sector. True; the lab finds $E_x<E_z$.
    3. C: Mermin-Wagner concerns continuous symmetries at $T>0$; it says nothing about $T=0$ order. False.
    4. D: SOC reduces $SU(2)$ to $U(1)$. False.

**Q5 (single answer).** The flux pattern of the kagome flux model (phase $\phi$ on each NN bond, oriented $A\to B\to C$) has flux per unit cell

- **A.** $3\phi$
- **B.** $6\phi$
- **C.** $0$
- **D.** $-6\phi$

??? success "Answer and line-by-line reasoning"
    **C.**

    1. Each triangle has three bonds traversed in the same rotational sense: flux $3\phi$.
    2. Up and down triangles have the same sense (they are related by inversion, a $\pi$ rotation in 2D): $3\phi+3\phi=6\phi$.
    3. The hexagon is bounded by bonds of both triangles traversed in the opposite sense: $-6\phi$.
    4. Total $0$: the model is a Chern insulator without net field, like Haldane's.

**Q6 (multiple answers).** Which conditions favour a fractional Chern insulator in a partially filled Chern band?

- **A.** Bandwidth much smaller than the interaction scale.
- **B.** Interaction scale much smaller than the gap to other bands.
- **C.** Nearly uniform Berry curvature.
- **D.** Chern number zero.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A and B: the hierarchy $W\ll V\ll\Delta$ — otherwise a Fermi sea wins, or remote bands mix and Eq. (31.17) fails.
    2. C: uniform curvature (and near-saturation of $\mathrm{tr}\,g\ge|\Omega|$) makes the projected density algebra resemble the GMP algebra.
    3. D: Laughlin-type FCIs need $C\neq0$.

**Q7 (single answer).** A Weyl node of chirality $\chi$ has Berry flux through a surrounding sphere equal to

- **A.** $\pi\chi$
- **B.** $2\pi\chi$
- **C.** $4\pi\chi$
- **D.** 0

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\boldsymbol\Omega=\chi\hat{\mathbf q}/(2q^2)$.
    2. Flux $=\chi\cdot\frac{1}{2q^2}\cdot4\pi q^2=2\pi\chi$.
    3. Equivalently, the Chern number of a sphere around the node is $\chi$.

**Q8 (multiple answers).** In the Wan-Turner-Vishwanath-Savrasov picture of $R_2$Ir$_2$O$_7$:

- **A.** The Weyl phase requires all-in-all-out magnetic order.
- **B.** Increasing $U$ goes metal, then Weyl semimetal, then Mott insulator.
- **C.** Weyl nodes are protected by inversion symmetry alone.
- **D.** The relevant band is the $j_{\rm eff}=1/2$ manifold of Ir.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A, B: AIAO order breaks time reversal and splits the quadratic touching into Weyl nodes; LSDA+$U$ gives metal, Weyl semimetal, Mott insulator with increasing $U$.
    2. C: false; Weyl nodes need no symmetry, and inversion plus time reversal would forbid them.
    3. D: strong SOC isolates the half-filled $j_{\rm eff}=1/2$ band.

**Q9 (single answer).** The intrinsic anomalous Hall conductivity of a metal is

- **A.** proportional to the scattering time $\tau$;
- **B.** independent of $\tau$ and given by a Fermi-sea integral of Berry curvature;
- **C.** nonzero in any metal with spin-orbit coupling;
- **D.** quantised.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The anomalous velocity in Eq. (31.22) does not involve $\tau$; the current is a Fermi-sea integral of $f\Omega$.
    2. C is false: with time reversal $\Omega(\mathbf k)=-\Omega(-\mathbf k)$ and the integral vanishes.
    3. D: quantised only with $E_F$ in a gap.

**Q10 (multiple answers).** Which statements about interaction-driven ("topological Mott") quantum anomalous Hall states are correct?

- **A.** A Fock decoupling of NNN repulsion can generate an imaginary NNN hopping.
- **B.** The resulting state spontaneously breaks time reversal.
- **C.** At a Dirac point a mass appears for arbitrarily weak interaction.
- **D.** At a quadratic band touching a weak-coupling instability is possible.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: yes, $\chi_{ij}=i\eta\nu_{ij}$.
    2. B: an imaginary bond order is odd under time reversal.
    3. C: false; the Dirac density of states vanishes, so there is a finite threshold.
    4. D: a quadratic touching has a finite DOS and log-divergent susceptibilities, so weak-coupling instabilities are possible.

## Practice problems

### Problem 31.1 — Chern numbers of the Qi-Wu-Zhang model  (difficulty: ★★☆)

For $H(\mathbf k)=\mathbf d\cdot\boldsymbol\sigma$ with $\mathbf d=(\sin k_x,\sin k_y,m+\cos k_x+\cos k_y)$ on the square lattice, find the Chern number of the lower band for all $m$ using Dirac-point expansions and Eq. (31.5).

??? success "Solution (line by line)"
    **Step 1 (gap closings).** The gap is $2|\mathbf d|$. $d_x=d_y=0$ requires $k_x,k_y\in\{0,\pi\}$. Then $d_z=m+2$ at $(0,0)$, $m-2$ at $(\pi,\pi)$ and $m$ at $(0,\pi)$ and $(\pi,0)$. Phase boundaries: $m=-2,0,2$.

    **Step 2 (expand around each point).** Write $\mathbf k=\mathbf K_i+\mathbf q$ and use $\sin(\pi+q)=-q$:

    $$
    \begin{aligned}
    (0,0):&\ \mathbf d\simeq(q_x,q_y,m+2), & \chi=+1\\
    (\pi,\pi):&\ \mathbf d\simeq(-q_x,-q_y,m-2), & \chi=+1\\
    (\pi,0):&\ \mathbf d\simeq(-q_x,q_y,m), & \chi=-1\\
    (0,\pi):&\ \mathbf d\simeq(q_x,-q_y,m), & \chi=-1
    \end{aligned}
    $$

    where $\chi=\mathrm{sgn}\det(\partial d_a/\partial q_b)_{a,b=x,y}$.

    **Step 3 (jumps).** $C$ can change only where the gap closes. When the mass $m_i$ of a Dirac point with chirality $\chi_i$ changes sign, $C$ jumps by $\chi_i\,\Delta\mathrm{sgn}(m_i)/2$, because a massive Dirac cone carries $\chi\,\mathrm{sgn}(m)/2$ (computed below Eq. (31.5)). Hence $C(m)=\frac12\sum_i\chi_i\,\mathrm{sgn}(m_i)+c_0$ with a constant $c_0$. For $m\gg2$, $\hat{\mathbf d}\approx\hat z$ everywhere and $C=0$; the sum there is $\frac12[1+1-2]=0$, so $c_0=0$.

    **Step 4 (sum).**

    $$
    C=\tfrac12\big[\mathrm{sgn}(m+2)+\mathrm{sgn}(m-2)-2\,\mathrm{sgn}(m)\big].
    $$

    For $0<m<2$: $\frac12[1-1-2]=-1$. For $-2<m<0$: $\frac12[1-1+2]=+1$. For $|m|>2$: $\frac12[\pm1\pm1\mp2]=0$.

    $$
    \boxed{C=-\mathrm{sgn}(m)\ \text{for}\ 0<|m|<2,\qquad C=0\ \text{for}\ |m|>2}
    $$

    **Sanity check.** For $|m|\gg1$, $\hat{\mathbf d}\approx\pm\hat z$ everywhere and sweeps no solid angle, so $C=0$. The change of $C$ at each boundary equals the number of Dirac points closing there times their chirality: at $m=0$, two points with $\chi=-1$ close, and $C$ jumps by 2. The overall sign is convention dependent.

### Problem 31.2 — Haldane masses at $K$ and $K'$  (difficulty: ★★☆)

In Haldane's model the NNN hopping is $t_2e^{i\phi}$ along the three NNN vectors $\mathbf b_{1,2,3}$ on sublattice A (and $t_2e^{-i\phi}$ on B), with $\sum_i\mathbf b_i=0$. Show that $h_z(\mathbf k)=M-2t_2\sin\phi\sum_i\sin(\mathbf k\cdot\mathbf b_i)$ and evaluate it at $K$ and $K'$ for the scslib honeycomb lattice (NN distance 1).

??? success "Solution (line by line)"
    **Step 1.** On A, the NNN term is $t_2\sum_i(e^{i\phi}e^{i\mathbf k\cdot\mathbf b_i}+e^{-i\phi}e^{-i\mathbf k\cdot\mathbf b_i})=2t_2\sum_i\cos(\mathbf k\cdot\mathbf b_i+\phi)$. On B the phase is reversed: $2t_2\sum_i\cos(\mathbf k\cdot\mathbf b_i-\phi)$.

    **Step 2.** Split into identity and $\sigma_z$ parts: $h_0=2t_2\cos\phi\sum_i\cos(\mathbf k\cdot\mathbf b_i)$ and

    $$
    h_z=M+\tfrac12\big[2t_2\textstyle\sum\cos(\mathbf k\cdot\mathbf b_i+\phi)-2t_2\sum\cos(\mathbf k\cdot\mathbf b_i-\phi)\big]
    =M-2t_2\sin\phi\textstyle\sum_i\sin(\mathbf k\cdot\mathbf b_i).
    $$

    **Step 3 (vectors).** With $\mathbf a_1=(\tfrac32,\tfrac{\sqrt3}{2})$, $\mathbf a_2=(\tfrac32,-\tfrac{\sqrt3}{2})$ take $\mathbf b_1=\mathbf a_1$, $\mathbf b_2=-\mathbf a_2=(-\tfrac32,\tfrac{\sqrt3}{2})$, $\mathbf b_3=\mathbf a_2-\mathbf a_1=(0,-\sqrt3)$; they sum to zero.

    **Step 4 (at $K$).** $K=(\tfrac{2\pi}{3},\tfrac{2\pi}{3\sqrt3})$: $K\cdot\mathbf b_1=\pi+\tfrac\pi3=\tfrac{4\pi}{3}$, $K\cdot\mathbf b_2=-\pi+\tfrac\pi3=-\tfrac{2\pi}{3}$, $K\cdot\mathbf b_3=-\tfrac{2\pi}{3}$. Each sine equals $-\tfrac{\sqrt3}{2}$, so $\sum\sin=-\tfrac{3\sqrt3}{2}$.

    **Step 5.** $K'=-K$ flips every sine.

    $$
    \boxed{h_z(K)=M+3\sqrt3\,t_2\sin\phi,\qquad h_z(K')=M-3\sqrt3\,t_2\sin\phi}
    $$

    **Sanity check.** At $\phi=0$ (time-reversal symmetric) both masses equal $M$ and $C=0$. The Chern insulator needs $|M|<3\sqrt3|t_2\sin\phi|$, as in Eq. (31.6). Which valley carries which sign depends on the orientation convention for $\mathbf b_i$.

### Problem 31.3 — Exchange from a spin-dependent complex hopping  (difficulty: ★★★)

Two sites, one electron each, Hubbard $U$, and hopping $H_t=\sum_\sigma(t_\sigma c^\dagger_{i\sigma}c_{j\sigma}+{\rm h.c.})$ with $t_\sigma=|t|e^{i\sigma\theta}$. Derive the effective spin Hamiltonian to order $|t|^2/U$ and show that it reduces to Eq. (31.14) for the Kane-Mele term.

??? success "Solution (line by line)"
    **Step 1.** Second-order degenerate perturbation theory: $H_{\rm eff}=-\frac1U P H_tQH_tP$, with $P$ the projector on singly occupied states. Only processes that create and remove one doublon contribute:

    $$
    PH_tQH_tP=\sum_{\sigma\sigma'}\Big[t_\sigma t_{\sigma'}^*\,c^\dagger_{i\sigma}c_{j\sigma}c^\dagger_{j\sigma'}c_{i\sigma'}+t^*_\sigma t_{\sigma'}\,c^\dagger_{j\sigma}c_{i\sigma}c^\dagger_{i\sigma'}c_{j\sigma'}\Big].
    $$

    **Step 2 (reorder the first term).** Moving $c_{i\sigma'}$ two places left gives a $+$ sign: $c^\dagger_{i\sigma}c_{i\sigma'}\,c_{j\sigma}c^\dagger_{j\sigma'}$, and $c_{j\sigma}c^\dagger_{j\sigma'}=\delta_{\sigma\sigma'}-c^\dagger_{j\sigma'}c_{j\sigma}$.

    **Step 3 (evaluate).** Using $|t_\sigma|=|t|$ and one electron per site:

    $$
    \sum_{\sigma\sigma'}t_\sigma t^*_{\sigma'}c^\dagger_{i\sigma}c_{i\sigma'}(\delta_{\sigma\sigma'}-c^\dagger_{j\sigma'}c_{j\sigma})
    =|t|^2-|t|^2\sum_\sigma n_{i\sigma}n_{j\sigma}-|t|^2\big(e^{2i\theta}S^+_iS^-_j+e^{-2i\theta}S^-_iS^+_j\big),
    $$

    where $t_\uparrow t_\downarrow^*=|t|^2e^{2i\theta}$ and $c^\dagger_{i\uparrow}c_{i\downarrow}=S^+_i$. With $\sum_\sigma n_{i\sigma}n_{j\sigma}=\frac12+2S^z_iS^z_j$, the first term is $|t|^2\big[\frac12-2S^z_iS^z_j-(e^{2i\theta}S^+_iS^-_j+{\rm h.c.})\big]$.

    **Step 4.** The second term is the first with $i\leftrightarrow j$ and $\theta\to-\theta$, which gives the same operator. Hence

    $$
    H_{\rm eff}=\frac{4|t|^2}{U}\Big[S^z_iS^z_j+\tfrac12\big(e^{2i\theta}S^+_iS^-_j+e^{-2i\theta}S^-_iS^+_j\big)-\tfrac14\Big].
    $$

    **Step 5 (Cartesian form).** $\frac12(S^+_iS^-_j+S^-_iS^+_j)=S^x_iS^x_j+S^y_iS^y_j$ and $\frac12(S^+_iS^-_j-S^-_iS^+_j)=-i(\mathbf S_i\times\mathbf S_j)_z$, so

    $$
    \boxed{H_{\rm eff}=\frac{4|t|^2}{U}\Big[S^z_iS^z_j+\cos2\theta\,(S^x_iS^x_j+S^y_iS^y_j)+\sin2\theta\,(\mathbf S_i\times\mathbf S_j)_z-\tfrac14\Big]}
    $$

    **Step 6 (Kane-Mele).** $t_\sigma=i\lambda\nu\sigma=\lambda e^{i\sigma(\pi/2)\nu}$, so $\theta=\pm\pi/2$, $\cos2\theta=-1$, $\sin2\theta=0$: Eq. (31.14) with $J_2=4\lambda^2/U$.

    **Sanity check.** $\theta=0$ gives the Heisenberg form $\frac{4t^2}{U}(\mathbf S_i\cdot\mathbf S_j-\frac14)$. A uniform phase $\theta$ can be gauged away by rotating spins about $z$ by $2\theta$ on one site; indeed the result is a $z$-rotated Heisenberg exchange, with the same spectrum.

### Problem 31.4 — Hartree-Fock stationarity is self-consistency  (difficulty: ★★☆)

Show that $dE/dm=0$ for Eq. (31.15) is equivalent to $m=\langle n_\uparrow-n_\downarrow\rangle_A$ evaluated in the mean-field ground state with field $M=Um/2$, and derive the Stoner-like criterion for the onset of order.

??? success "Solution (line by line)"
    **Step 1.** $E(m)/N=e_b(M)+\frac U4+\frac{Um^2}{4}$ with $e_b(M)=\frac1N\sum_{\rm occ}\varepsilon(M)$ and $M=Um/2$.

    **Step 2 (Hellmann-Feynman).** The mean-field Hamiltonian contains $-M\sum_i\epsilon_i\sigma^z_i$, so $\frac{de_b}{dM}=-\frac1N\sum_i\epsilon_i\langle\sigma^z_i\rangle\equiv-\bar m(M)$, the actual staggered moment.

    **Step 3.** $\frac{1}{N}\frac{dE}{dm}=\frac U2\frac{de_b}{dM}+\frac{Um}{2}=\frac U2\big(m-\bar m(M)\big)$.

    **Step 4.** Setting it to zero:

    $$
    \boxed{m=\bar m(Um/2)}
    $$

    which is the self-consistency condition.

    **Step 5 (onset).** For small $m$, $\bar m\simeq\chi_0 M=\chi_0Um/2$, with $\chi_0$ the staggered susceptibility of the non-interacting system (per site, for field $M$). Then $E/N\simeq{\rm const}+\frac{Um^2}{4}\big(1-\frac{U\chi_0}{2}\big)$, so order appears when $\frac{U\chi_0}{2}>1$.

    **Sanity check.** For the honeycomb lattice at $\lambda=0$, $\chi_0$ is finite (the Dirac DOS vanishes), giving a finite $U_c$ ($2.266t$ in the lab). In the QSH phase the gap makes $\chi_0$ smaller still, so $U_c$ increases ($2.661t$ for in-plane order). A Fermi surface with perfect nesting would give $\chi_0=\infty$ and $U_c=0$.

### Problem 31.5 — Anomalous Hall conductivity from a Weyl pair  (difficulty: ★☆☆)

A magnetic Weyl semimetal has one pair of Weyl nodes separated by $\Delta k_z=0.1$ Å$^{-1}$, with $E_F$ at the nodes. Estimate $\sigma_{xy}$ in S/cm. Co3Sn2S2 has three pairs and $\sigma_{xy}\sim10^3$ S/cm; comment.

??? success "Solution (line by line)"
    **Step 1.** Slices at fixed $k_z$ between the nodes are Chern insulators with $|C|=1$; outside, $C=0$. Summing over slices, $\sigma_{xy}=\frac{e^2}{h}\int\frac{dk_z}{2\pi}C(k_z)=\frac{e^2}{h}\frac{\Delta k_z}{2\pi}$.

    **Step 2.** $e^2/h=3.874\times10^{-5}$ S and $\Delta k_z=0.1$ Å$^{-1}=10^9$ m$^{-1}$:

    $$
    \sigma_{xy}=3.874\times10^{-5}\times\frac{10^9}{2\pi}\ {\rm S/m}=6.2\times10^3\ {\rm S/m}.
    $$

    **Step 3.** Convert: $1$ S/cm $=100$ S/m.

    $$
    \boxed{\sigma_{xy}\approx62\ {\rm S/cm\ per\ pair}}
    $$

    **Step 4 (comment).** Three such pairs give $\sim200$ S/cm, below the measured $\sim10^3$ S/cm: much of the curvature in Co3Sn2S2 comes from SOC-gapped nodal lines near $E_F$, not only from the nodes, and only a full Berry-curvature integration of a Wannier Hamiltonian gives the number.

    **Sanity check.** Units: $(e^2/h)\times$ inverse length $=$ S/m. A Chern-insulator film one atomic layer per $c$-axis spacing $d$ gives $(e^2/h)/d$; for $d=1$ nm that is $387$ S/cm (printed by Lab 33). The Weyl result is the same formula with $1/d\to\Delta k/2\pi$.

### Problem 31.6 — The monopole field of a Weyl node  (difficulty: ★★☆)

Using the solid-angle formula for two-band models, show that $\boldsymbol\Omega_-=\chi\,\hat{\mathbf q}/(2q^2)$ for $H=\chi v\,\mathbf q\cdot\boldsymbol\sigma$.

??? success "Solution (line by line)"
    **Step 1.** In 3D the curvature is a vector, $\Omega^a=\frac12\epsilon^{abc}\,\frac12\,\hat{\mathbf d}\cdot(\partial_b\hat{\mathbf d}\times\partial_c\hat{\mathbf d})$; its $z$ component is $\frac12\hat{\mathbf d}\cdot(\partial_x\hat{\mathbf d}\times\partial_y\hat{\mathbf d})$, as in Eq. (31.5).

    **Step 2.** $\hat{\mathbf d}=\chi\hat{\mathbf q}$, so the triple product picks up $\chi^3=\chi$.

    **Step 3.** $\partial_x\hat{\mathbf q}=(\mathbf e_x-\hat{\mathbf q}\hat q_x)/q$ and similarly for $y$. In the triple product with $\hat{\mathbf q}$, all terms containing $\hat{\mathbf q}$ inside the cross product vanish (they are perpendicular to $\hat{\mathbf q}$ after the cross product). Hence $\hat{\mathbf q}\cdot(\partial_x\hat{\mathbf q}\times\partial_y\hat{\mathbf q})=\hat{\mathbf q}\cdot(\mathbf e_x\times\mathbf e_y)/q^2=\hat q_z/q^2$.

    **Step 4.** $\Omega^z=\chi\hat q_z/(2q^2)$, and by rotational symmetry

    $$
    \boxed{\boldsymbol\Omega_-=\chi\,\frac{\hat{\mathbf q}}{2q^2}}
    $$

    **Sanity check.** Flux through a sphere: $\chi\frac{1}{2q^2}4\pi q^2=2\pi\chi$, i.e. Chern number $\chi$, independent of $v$ and of the sphere radius, as it must be for a topological charge.

### Problem 31.7 — A local self-energy in the Haldane model  (difficulty: ★★☆)

A Haldane insulator acquires a local self-energy $\Sigma_a(\omega)=\Sigma_a^{(0)}+(1-Z_a^{-1})\omega+O(\omega^2)$ on sublattice $a=A,B$. Using the topological Hamiltonian, find the condition for $C\neq0$, and show that the quasiparticle weights $Z_a$ do not enter it.

??? success "Solution (line by line)"
    **Step 1.** $H_t=H_0+\Sigma(\omega=0)=H_0+\mathrm{diag}(\Sigma_A^{(0)},\Sigma_B^{(0)})$.

    **Step 2.** The difference $\Sigma_A^{(0)}-\Sigma_B^{(0)}\equiv2\delta$ adds to the Semenoff mass: $M\to M+\delta$. The average shifts the chemical potential and does not affect topology in the gapped phase.

    **Step 3.** By Eq. (31.6) and Problem 31.2,

    $$
    \boxed{C\neq0\iff |M+\delta|<3\sqrt3\,|t_2\sin\phi|,\qquad \delta=\tfrac12\big(\Sigma^{(0)}_A-\Sigma^{(0)}_B\big)}
    $$

    **Step 4.** $Z_a$ multiplies $\omega$ and vanishes at $\omega=0$, so it is absent from $H_t$. Physically $Z$ rescales the quasiparticle dispersion and gap, $E_{\rm qp}\approx Z\,\epsilon_t$, which cannot change the sign of a mass.

    **Sanity check.** A Hartree shift from a staggered density, $\Sigma^{(0)}_a=Un_{a,\bar\sigma}$, is exactly of this form: interactions that enhance a charge imbalance drive the Chern insulator into the trivial CDW insulator, by the same gap closing as an external $M$.

### Problem 31.8 — Wilson loops and hybrid Wannier centres  (difficulty: ★★★)

Define $\theta(k_y)=-\mathrm{Im}\ln\prod_{j=0}^{N-1}\langle u(k_{x,j},k_y)|u(k_{x,j+1},k_y)\rangle$ with $k_{x,N}\equiv k_{x,0}+2\pi$ (periodic gauge). Show that $C=\frac{1}{2\pi}\big[\theta(2\pi)-\theta(0)\big]$ counted with its winding, explain what $\theta/2\pi$ means physically, and describe how the same construction gives the $\mathbb Z_2$ index.

??? success "Solution (line by line)"
    **Step 1.** $\theta(k_y)=\oint A_x\,dk_x$ is the Berry phase along a non-contractible loop at fixed $k_y$ (the discrete product converges to it, with the sign convention of Eq. (31.9)).

    **Step 2.** Consider the strip $[0,2\pi]\times[k_y,k_y+\delta]$. Stokes: $\int_{\rm strip}\Omega\,d^2k=\theta(k_y+\delta)-\theta(k_y)+\big[\int A_y\,dk_y\big]_{k_x=2\pi}-\big[\int A_y\,dk_y\big]_{k_x=0}$. In the periodic gauge the last two terms cancel.

    **Step 3.** Sum the strips over $k_y\in[0,2\pi]$: $\int_{\rm BZ}\Omega=\theta(2\pi)-\theta(0)$, where $\theta$ is followed continuously (not reduced mod $2\pi$). Since $k_y=0$ and $2\pi$ are the same loop, the difference is $2\pi\times$ (winding number).

    $$
    \boxed{C=\frac{1}{2\pi}\oint dk_y\,\frac{d\theta}{dk_y}=\text{winding number of }\theta(k_y)}
    $$

    **Step 4 (meaning).** $\bar x(k_y)=\frac{a}{2\pi}\theta(k_y)$ is the centre of the hybrid Wannier function localised in $x$ and extended in $y$ (King-Smith-Vanderbilt). A Chern band pumps the Wannier centre by $C$ lattice constants when $k_y$ advances by $2\pi$: Laughlin's pump.

    **Step 5 ($\mathbb Z_2$).** With time reversal, use the $2\times2$ Wilson-loop matrix of a Kramers pair; its eigenphases $\theta_{1,2}(k_y)$ are degenerate at $k_y=0,\pi$. Between them the pair either reconnects with itself ($\nu=0$) or switches partners ($\nu=1$): the parity of crossings of a reference line between $0$ and $\pi$ is $\nu$.

    **Sanity check.** For a trivial atomic insulator, $\theta$ is constant ($\bar x$ at the atom). For the lab's flat band, $\theta$ winds once ($C=1$). This Wilson-loop method needs no inversion symmetry, unlike Eq. (31.8).

## Research project — Quantum geometry versus flatness: what stabilises a fractional Chern insulator in a kagome Chern band?

!!! info "At a glance"
    **Question:** Which single-particle indicator — flatness $f$, curvature fluctuation $\sigma_\Omega$, or trace-condition violation $T=\int(\mathrm{tr}\,g-|\Omega|)$ — best predicts the FCI gap at 1/3 filling of the kagome flux-model Chern band with NN and NNN repulsion, and where does charge order take over? **Test beds:** kagome flux model (Lab 31 parameters as a start); checkerboard and Haldane flat-band models as controls. **Methods:** band projection, momentum-resolved ED, flux insertion, entanglement spectra, projected Hartree-Fock. **Compute:** workstation; a full scan is a few hundred core-hours. **Target journals:** Phys. Rev. B; Phys. Rev. Lett. only if a transferable criterion emerges and is validated on a second model family.

### Why it matters

FCIs are now observed in moiré materials, and "ideal quantum geometry" is used to rank candidate bands, but most criteria were tested on a few models with a single interaction. A quantitative map of FCI gap versus geometric indicators across a continuous family, with the competing charge orders identified, would tell materials theorists which band-structure numbers to compute when screening kagome-derived or moiré Chern bands.

### The open question (what is not known, stated precisely)

For projected NN+NNN repulsion on the lowest band of Eq. (31.20) at filling $\nu=1/3$: (a) as a function of $(\phi,t_2,t_3)$, where are the boundaries between the FCI, a $\sqrt3\times\sqrt3$ or other CDW, and a Fermi-liquid-like state? (b) Is the many-body gap better predicted by $f$, by $\sigma_\Omega$, or by $T$? There is a large literature on FCIs in flat-band models: **search arXiv for "fractional Chern insulator kagome", "quantum geometry fractional Chern insulator", "trace condition" and "ideal band" before starting**, and recast the question if part of it has been answered.

### Plan, step by step (with checkpoints and the expected numbers at each)

1. **Reproduce Lab 31.** Checkpoint: $f\approx289$, $C=+1$ at $(0.680,-0.024,-0.123)$.
2. **Quantum geometry.** Compute $Q_{\mu\nu}=\mathrm{Tr}[P\,\partial_\mu P\,\partial_\nu P]$ from the projector $P(\mathbf k)$ by finite differences (gauge invariant). Checkpoint: $\int\Omega/2\pi=1$ to $10^{-6}$ and $\mathrm{tr}\,g\ge|\Omega|$ everywhere.
3. **Parameter set.** Trace the Pareto front of $f$ versus $\sigma_\Omega$ (Try-this 1) and pick 20-40 points along and across it.
4. **Projected interaction.** Build NN (and NNN) repulsion with the form factors of Eq. (31.17), keeping the small dispersion. Checkpoint: at $\nu=1$ the filled band is an exact eigenstate with the Hartree-Fock energy.
5. **ED.** Clusters with $N_c=12,18,24$ cells, $N_e=N_c/3$, momentum blocks. Checkpoint in the FCI regime: three quasi-degenerate ground states in the momentum sectors predicted by the generalised Pauli principle, with a gap stable from $N_c=12$ to $24$.
6. **Diagnostics.** Spectral flow under flux insertion, many-body Chern number, particle-entanglement counting; structure factors and projected HF for CDWs.
7. **Regression.** Fit the gap (or an FCI label) to $f$, $\sigma_\Omega$, $T$ with cross-validation across clusters; quote the cluster-to-cluster spread as uncertainty.

### What makes it publishable (the new result, figures the paper needs)

A phase diagram over the model family showing the FCI region and its CDW competitors; the many-body gap plotted against each geometric indicator, showing which one collapses the data; finite-size evidence (spectra, spectral flow, entanglement counting) at representative points. A quantitative negative result ("no single indicator works; this combination does") is also publishable.

### Risks, controls and how to know you are wrong

- *Finite-size artefacts:* use clusters that contain the competing CDW wavevectors; otherwise CDWs are frustrated and FCIs look too stable.
- *Band mixing:* projection needs $V\ll\Delta$; check with two-band ED at a few points.
- *Misidentification:* a threefold degeneracy can be a three-sublattice CDW. Structure factors and spectral flow distinguish them (a CDW does not pump charge).
- *Control:* first reproduce a published FCI point of a standard model (e.g. the checkerboard flat-band model).

### Starting point in this repository

Extend `code/labs/ch31_topology_correlations.py`: `kagome_hoppings` and `bloch` give the band and eigenvectors; `fhs_chern` gives $C$. Write a momentum-resolved Fock basis for spinless fermions in one band (a bit string of length $N_c$ with fixed total momentum), reusing the ideas of [Chapter 10](ch10-exact-diagonalisation.md); the scslib Hubbard builder is real-space and not suitable here.

## Further reading

- D. J. Thouless, M. Kohmoto, M. P. Nightingale and M. den Nijs, *Phys. Rev. Lett.* **49**, 405 (1982); F. D. M. Haldane, *Phys. Rev. Lett.* **61**, 2015 (1988); C. L. Kane and E. J. Mele, *Phys. Rev. Lett.* **95**, 226801 (2005).
- T. Fukui, Y. Hatsugai and H. Suzuki, *J. Phys. Soc. Jpn.* **74**, 1674 (2005) — the FHS method.
- D. Xiao, M.-C. Chang and Q. Niu, *Rev. Mod. Phys.* **82**, 1959 (2010) — Berry phases (the sign conventions of this course).
- B. A. Bernevig with T. L. Hughes, *Topological Insulators and Topological Superconductors* (Princeton, 2013).
- Z. Wang, X.-L. Qi and S.-C. Zhang, *Phys. Rev. Lett.* **105**, 256803 (2010); Z. Wang and S.-C. Zhang, *Phys. Rev. X* **2**, 031008 (2012); V. Gurarie, *Phys. Rev. B* **83**, 085426 (2011) — Green's-function invariants.
- S. Raghu, X.-L. Qi, C. Honerkamp and S.-C. Zhang, *Phys. Rev. Lett.* **100**, 156401 (2008); S. Rachel and K. Le Hur, *Phys. Rev. B* **82**, 075106 (2010); M. Hohenadler, T. C. Lang and F. F. Assaad, *Phys. Rev. Lett.* **106**, 100403 (2011); S. Rachel, *Rep. Prog. Phys.* **81**, 116501 (2018).
- E. Tang, J.-W. Mei and X.-G. Wen, *Phys. Rev. Lett.* **106**, 236802 (2011); N. Regnault and B. A. Bernevig, *Phys. Rev. X* **1**, 021014 (2011); S. A. Parameswaran, R. Roy and S. L. Sondhi, *C. R. Physique* **14**, 816 (2013) — flat Chern bands and FCIs.
- X. Wan, A. M. Turner, A. Vishwanath and S. Y. Savrasov, *Phys. Rev. B* **83**, 205101 (2011); N. P. Armitage, E. J. Mele and A. Vishwanath, *Rev. Mod. Phys.* **90**, 015001 (2018) — Weyl semimetals.
- E. Liu et al., *Nat. Phys.* **14**, 1125 (2018); N. Morali et al., *Science* **365**, 1286 (2019) — Co3Sn2S2; S. Nakatsuji, N. Kiyohara and T. Higo, *Nature* **527**, 212 (2015) — Mn3Sn.
