# Chapter 02 — Tight binding, Wannier functions and the lattice test beds (kagome, Lieb, honeycomb, pyrochlore ...)

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch02-lattices-test-beds/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch02-lattices-test-beds/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive tight-binding Bloch Hamiltonians in the two Fourier gauges and say precisely which quantities depend on the gauge.
    - Explain Wannier functions and maximally localised Wannier functions, and how a Wannier90 `hr.dat` becomes a model Hamiltonian.
    - Compute bands and densities of states of all ten test beds (chain, square, triangular, honeycomb, kagome, Lieb, cubic, bcc, fcc, pyrochlore) and check them with exact moment sum rules.
    - Derive the kagome spectrum in closed form: flat band, Dirac points, van Hove points, their sublattice ($p$-type vs $m$-type) character, and the special fillings relevant to AV$_3$Sb$_5$.
    - Construct compact localised states and count flat-band states with the line-graph argument (kagome, pyrochlore) and sublattice imbalance (Lieb).
    - Compute Berry curvature and Chern numbers on a grid (Haldane model, kagome with flux) and show that local Berry curvature is gauge dependent while the Chern number is not.

**Prerequisites:** [Chapter 1](ch01-second-quantisation.md) · **Lab:** `code/labs/ch02_lattices_test_beds.py` · **Test beds:** chain, square, triangular, honeycomb, kagome, Lieb, cubic, bcc, fcc, pyrochlore

Conventions (identical to scslib): $H = -\sum_{s}t_s\sum_{\langle ij\rangle_s}(c^\dagger_ic_j + \mathrm{h.c.})$ with $t_s>0$ for shell $s$; nearest-neighbour $t\equiv t_1 = 1$ unless stated; lattice constant $a = 1$ (kagome nearest-neighbour distance $1/2$); spin is suppressed (all bands doubly degenerate). Electron counts "per unit cell" include both spins.

## 2.1 Tight binding and Bloch's theorem

Let $\vert\mathbf R a\rangle$ be an orthonormal orbital (a Wannier function, Section 2.2) on sublattice $a$ of cell $\mathbf R$, at position $\mathbf R + \mathbf r_a$. A tight-binding Hamiltonian is a matrix $T_{\mathbf Ra,\mathbf R'b}$ in this basis that depends only on $\mathbf R' - \mathbf R$. The lattice translations $\hat T_{\mathbf L}$ commute with $H$, so eigenstates can be chosen with $\hat T_{\mathbf L}\psi = e^{-i\mathbf k\cdot\mathbf L}\psi$: this is Bloch's theorem. Chapter 1 (Eq. (1.16)) derived the Bloch Hamiltonian in the **atomic gauge**,

$$
H^{\mathrm{at}}_{ab}(\mathbf k) = \sum_{\mathbf R}T_{\mathbf 0a,\mathbf Rb}\,e^{i\mathbf k\cdot(\mathbf R + \mathbf r_b - \mathbf r_a)},
\tag{2.1}
$$

which is what `Lattice.hk` returns. The **periodic gauge** omits the intra-cell positions,

$$
H^{\mathrm{per}}_{ab}(\mathbf k) = \sum_{\mathbf R}T_{\mathbf 0a,\mathbf Rb}\,e^{i\mathbf k\cdot\mathbf R}.
\tag{2.2}
$$

Comparing the two term by term,

$$
H^{\mathrm{per}}(\mathbf k) = D(\mathbf k)\,H^{\mathrm{at}}(\mathbf k)\,D^\dagger(\mathbf k),\qquad D(\mathbf k) = \mathrm{diag}\big(e^{i\mathbf k\cdot\mathbf r_a}\big).
\tag{2.3}
$$

### 2.1.1 What depends on the gauge, and what does not

Because $D$ is unitary, the eigenvalues $\varepsilon_n(\mathbf k)$ are identical and the eigenvectors are related by $u^{\mathrm{per}}_n = Du^{\mathrm{at}}_n$. Consequences:

1. **Gauge invariant:** band energies, DOS, Fermi surfaces, occupations, and the sublattice weights $\vert u_{an}(\mathbf k)\vert^2$ (a diagonal phase does not change moduli). The lab checks all of these on 20 random $\mathbf k$ points.
2. **Periodicity:** $H^{\mathrm{per}}(\mathbf k+\mathbf G) = H^{\mathrm{per}}(\mathbf k)$ exactly, while $H^{\mathrm{at}}(\mathbf k + \mathbf G) = D_{\mathbf G}^\dagger H^{\mathrm{at}}(\mathbf k) D_{\mathbf G}$ with $D_{\mathbf G} = \mathrm{diag}(e^{i\mathbf G\cdot\mathbf r_a})$. The lab finds $\max\vert H^{\mathrm{at}}(\mathbf k+\mathbf G) - H^{\mathrm{at}}(\mathbf k)\vert = 3.994$ for kagome.
3. **Berry connection:** with $\mathcal A_n = i\langle u_n\vert\nabla_{\mathbf k}u_n\rangle$,

    $$
    \mathcal A^{\mathrm{per}}_n = i\langle u^{\mathrm{at}}_n\vert D^\dagger\nabla_{\mathbf k}(Du^{\mathrm{at}}_n)\rangle = \mathcal A^{\mathrm{at}}_n - \sum_a\vert u_{an}\vert^2\,\mathbf r_a ,
    \tag{2.4}
    $$

    because $D^\dagger\nabla_{\mathbf k}D = i\,\mathrm{diag}(\mathbf r_a)$. The difference is the band's average intra-cell position.
4. **Berry curvature** $\Omega_n = \nabla_{\mathbf k}\times\mathcal A_n$ therefore differs **locally** by $\nabla_{\mathbf k}\times\sum_a\vert u_{an}\vert^2\mathbf r_a$. But $\sum_a\vert u_{an}(\mathbf k)\vert^2\mathbf r_a$ is periodic in $\mathbf k$, and the integral of the curl of a periodic function over the Brillouin-zone torus vanishes by Stokes' theorem. So the **Chern number is gauge invariant** while the curvature map is not. The lab finds $C = -1.000000$ in both gauges for the Haldane model, while the plaquette fluxes differ by up to $4.5\times10^{-3}$ (out of a maximum of $2.8\times10^{-2}$).
5. **Form factors.** The density operator $\rho_{\mathbf q} = \sum_{\mathbf R a}e^{-i\mathbf q\cdot(\mathbf R + \mathbf r_a)}n_{\mathbf Ra}$ has band matrix elements $\langle u^{\mathrm{at}}_m(\mathbf k+\mathbf q)\vert u^{\mathrm{at}}_n(\mathbf k)\rangle$ in the atomic gauge, but $\langle u^{\mathrm{per}}_m(\mathbf k+\mathbf q)\vert D(\mathbf q)^\dagger\vert u^{\mathrm{per}}_n(\mathbf k)\rangle$ in the periodic gauge. Mixing gauges here is the classic error in RPA susceptibilities and structure factors of multi-site lattices (Chapter 17).

!!! warning "Common mistake: Wannier90 `hr.dat` is in the periodic gauge"
    Wannier90's `seedname_hr.dat` lists $H_{mn}(\mathbf R)$ between Wannier functions in cell $\mathbf 0$ and cell $\mathbf R$, so $\sum_{\mathbf R}e^{i\mathbf k\cdot\mathbf R}H(\mathbf R)$ is Eq. (2.2). Band energies are fine either way, but Berry curvatures, orbital/spin Hall conductivities and $\mathbf q$-dependent susceptibilities need the Wannier centres ($\mathbf r_a$, from `seedname_centres.xyz` or `_tb.dat`) to be inserted consistently. Bena and Montambaux (2009) discuss the same issue for graphene.

## 2.2 Wannier functions and maximal localisation

Given Bloch states $\vert\psi_{m\mathbf k}\rangle$ of a group of $J$ bands, Wannier functions are

$$
\vert w_{n\mathbf R}\rangle = \frac{V_{\mathrm{cell}}}{(2\pi)^d}\int_{\mathrm{BZ}}d\mathbf k\;e^{-i\mathbf k\cdot\mathbf R}\sum_{m=1}^{J}U^{(\mathbf k)}_{mn}\vert\psi_{m\mathbf k}\rangle ,
\tag{2.5}
$$

for any unitary $U^{(\mathbf k)}$, smooth and periodic in $\mathbf k$. They are orthonormal ($\langle w_{n\mathbf R}\vert w_{n'\mathbf R'}\rangle = \delta_{nn'}\delta_{\mathbf R\mathbf R'}$, by Parseval) and span the same space as the Bloch bands, but their shape depends on $U^{(\mathbf k)}$. Marzari and Vanderbilt (1997) fixed the gauge by minimising the total spread

$$
\Omega = \sum_n\big[\langle w_{n\mathbf 0}\vert r^2\vert w_{n\mathbf 0}\rangle - \vert\langle w_{n\mathbf 0}\vert\mathbf r\vert w_{n\mathbf 0}\rangle\vert^2\big] = \Omega_{\mathrm I} + \tilde\Omega .
\tag{2.6}
$$

$\Omega_{\mathrm I}$ is gauge invariant (it measures the quantum-geometric "size" of the band subspace, the integral of the trace of the quantum metric), and only $\tilde\Omega$ is minimised. In practice all matrix elements are computed from overlaps $M^{(\mathbf k,\mathbf b)}_{mn} = \langle u_{m\mathbf k}\vert u_{n\mathbf k+\mathbf b}\rangle$ on a discrete mesh (the `.mmn` file) and initial projections (the `.amn` file). For bands entangled with others (the usual case for $d$ bands of kagome metals crossing Sb $p$ bands), **disentanglement** [Souza, Marzari and Vanderbilt (2001)] first extracts an optimally smooth $J$-dimensional subspace from a larger outer window, keeping states in a frozen inner window exactly.

The resulting model is the input of everything in Parts II-IV:

$$
H_{mn}(\mathbf R) = \langle w_{m\mathbf 0}\vert\hat H_{\mathrm{KS}}\vert w_{n\mathbf R}\rangle,
\tag{2.7}
$$

and it is exactly the $T_{\mathbf 0a,\mathbf Rb}$ of Eq. (2.2), with orbital indices instead of sublattice indices.

!!! tip "Sanity checks on a Wannier model you will use for many-body work"
    (1) Interpolated bands reproduce DFT inside the frozen window to a few meV. (2) Spreads are compact (well below a lattice constant squared for $d$ orbitals) and $H(\mathbf R)$ is essentially real for projections that respect time reversal. (3) Wannier centres sit at the expected sites (for AV$_3$Sb$_5$: V kagome sites). (4) The model respects the crystal symmetries to the accuracy you need (symmetry-adapted Wannier functions exist in Wannier90 for this). (5) The orbital character of each van Hove point is the one DFT shows. Chapter 16 adds cRPA interaction parameters on top of this basis.

!!! note "Topological obstruction"
    A group of bands with non-zero total Chern number cannot be represented by exponentially localised, orthonormal Wannier functions that span exactly those bands (see the review by Marzari et al. 2012). This is why a Chern band (Section 2.8) or a fragile-topological flat band of twisted bilayer graphene must be modelled with more orbitals than bands.

## 2.3 The test beds: bands and densities of states

### 2.3.1 Closed forms

For one site per cell, $\varepsilon(\mathbf k) = -t\sum_{\boldsymbol\delta}e^{i\mathbf k\cdot\boldsymbol\delta}$ over the $z$ nearest-neighbour vectors:

| lattice | $\varepsilon(\mathbf k)/t$ | range | $z$ |
|---|---|---|---|
| chain | $-2\cos k$ | $[-2,2]$ | 2 |
| square | $-2(\cos k_x + \cos k_y)$ | $[-4,4]$ | 4 |
| triangular | $-2[\cos k_1 + \cos k_2 + \cos(k_1 - k_2)]$, $k_i = \mathbf k\cdot\mathbf a_i$ | $[-6,3]$ | 6 |
| cubic | $-2(\cos k_x+\cos k_y+\cos k_z)$ | $[-6,6]$ | 6 |
| bcc | $-8\cos\frac{k_x}{2}\cos\frac{k_y}{2}\cos\frac{k_z}{2}$ | $[-8,8]$ | 8 |
| fcc | $-4(\cos\frac{k_x}{2}\cos\frac{k_y}{2} + \text{2 perms})$ | $[-12,4]$ | 12 |

The triangular and fcc ranges are asymmetric because these lattices are not bipartite (Chapter 1, Section 1.9): there is no particle-hole symmetry $\varepsilon\to-\varepsilon$. For the **honeycomb** lattice (NN distance 1), $H(\mathbf k) = -t\begin{pmatrix}0 & f\\ f^* & 0\end{pmatrix}$ with $f = \sum_{\boldsymbol\delta}e^{i\mathbf k\cdot\boldsymbol\delta}$ over the three bonds from A to B, so $\varepsilon_\pm = \pm t\vert f(\mathbf k)\vert\in[-3t,3t]$, with Dirac points at $K$ where $f = 0$ and velocity $v = 3t/2$ (the lab's numerical derivative gives $1.5$). For the **Lieb** lattice (corner site at the origin, edge sites at $(\tfrac12,0)$ and $(0,\tfrac12)$),

$$
H(\mathbf k) = -2t\begin{pmatrix}0 & \cos\frac{k_x}2 & \cos\frac{k_y}2\\ \cos\frac{k_x}2 & 0 & 0\\ \cos\frac{k_y}2 & 0 & 0\end{pmatrix},\qquad
\varepsilon = 0,\ \pm2t\sqrt{\cos^2\tfrac{k_x}2 + \cos^2\tfrac{k_y}2},
\tag{2.8}
$$

with range $\pm2\sqrt2\,t$ and a flat band at $E=0$ that touches a Dirac-like cone at $M$.

### 2.3.2 Moment sum rules: a check you should always run

For a lattice with $n_b$ sites per cell define the DOS per site $\rho(E) = \frac{1}{n_bN_c}\sum_{\mathbf kn}\delta(E - \varepsilon_n(\mathbf k))$. Its moments are traces,

$$
\int dE\,E^p\rho(E) = \frac{1}{n_bN_c}\mathrm{Tr}\,H^p .
\tag{2.9}
$$

For $p = 0$ this is $1$. For $p = 1$ it is the average on-site energy, $0$ here. For $p = 2$, $(H^2)_{ii} = \sum_jT_{ij}T_{ji} = z_it^2$, so

$$
m_2 = \langle z\rangle\,t^2 ,
\tag{2.10}
$$

the average coordination. The lab computes all three for every lattice on fine grids (20000 points in 1D, $400^2$ in 2D, $56^3$ in 3D) and finds $m_1\sim 10^{-16}$ and $m_2 = 2, 4, 6, 3, 4, 2.6667, 6, 8, 12, 6$ for chain, square, triangular, honeycomb, kagome, Lieb ($8/3$: corners have $z=4$, edge sites $z=2$), cubic, bcc, fcc and pyrochlore, exactly the coordination numbers. Band edges agree with the table to grid accuracy.

![Bands and DOS of all test beds](../figures/ch02/bands_dos_all.png)

*Bands along the default high-symmetry paths and DOS per unit cell for the ten scslib lattices. Flat bands are delta functions and their peaks are clipped. 3D DOS are smoothed over two bins.*

What to see in the figure: the 1D inverse-square-root band-edge singularities; logarithmic van Hove peaks in 2D (square at $E=0$, triangular at $E=2t$, honeycomb at $\pm t$, kagome at $-2t$ and $0$); the linear DOS of Dirac points (honeycomb at $0$, kagome at $-t$); the flat-band delta functions (kagome and pyrochlore at $+2t$, Lieb at $0$); and in 3D only kinks (cubic) or weak singularities, except where flat or nearly flat lines appear (the fcc band top along $X$-$W$, and the strong bcc peak at the band centre $E = 0$, a known divergent singularity of the nearest-neighbour bcc model).

## 2.4 The kagome lattice in closed form

With the scslib basis $\mathbf r_0 = \mathbf 0$, $\mathbf r_1 = \mathbf a_1/2$, $\mathbf r_2 = \mathbf a_2/2$ ($\mathbf a_1 = (1,0)$, $\mathbf a_2 = (\tfrac12,\tfrac{\sqrt3}2)$), the nearest-neighbour vectors are $\pm\mathbf a_1/2$ (0-1), $\pm\mathbf a_2/2$ (0-2) and $\pm(\mathbf a_2-\mathbf a_1)/2$ (1-2). In the atomic gauge each pair of opposite bonds gives a cosine, and the Bloch Hamiltonian is **real**:

$$
H(\mathbf k) = -2t\begin{pmatrix}0 & c_1 & c_2\\ c_1 & 0 & c_3\\ c_2 & c_3 & 0\end{pmatrix},\qquad c_i = \cos\theta_i,\quad \theta_1 = \tfrac{\mathbf k\cdot\mathbf a_1}{2},\ \theta_2 = \tfrac{\mathbf k\cdot\mathbf a_2}{2},\ \theta_3 = \theta_2 - \theta_1 .
\tag{2.11}
$$

**Step 1 (characteristic polynomial).** Write $H = -2tA$. For a symmetric $3\times3$ matrix with zero diagonal, $\det(\lambda - A) = \lambda^3 - S\lambda - 2P$ with $S = c_1^2+c_2^2+c_3^2$, $P = c_1c_2c_3$.

**Step 2 (a trigonometric identity).** Because $\theta_3 = \theta_2 - \theta_1$, $S - 2P = 1$ for all $\mathbf k$. Proof: $c_3^2 - 2c_1c_2c_3 = c_3(c_3 - 2c_1c_2) = c_3(\sin\theta_1\sin\theta_2 - \cos\theta_1\cos\theta_2) = -\cos(\theta_2-\theta_1)\cos(\theta_2+\theta_1) = -(\cos^2\theta_1 - \sin^2\theta_2)$; adding $c_1^2 + c_2^2$ gives $\cos^2\theta_2 + \sin^2\theta_2 = 1$.

**Step 3 (factorise).** Then $\lambda = -1$ is always a root: $-1 + S - 2P = 0$. Dividing, $\lambda^3 - S\lambda - 2P = (\lambda+1)(\lambda^2 - \lambda + 1 - S)$, so the other roots are $\lambda = \tfrac12(1\pm\sqrt{4S-3})$. In energies $E = -2t\lambda$:

$$
\boxed{E_{\mathrm{flat}} = +2t,\qquad E_\pm(\mathbf k) = -t\Big(1\pm\sqrt{4S(\mathbf k) - 3}\Big)}
\tag{2.12}
$$

**Step 4 (special points).** At $\Gamma$, $S = 3$: $E = -4t$ and $+2t$ (the dispersive band touches the flat band). At $K = (4\pi/3, 0)$: $c_1 = -\tfrac12$, $c_2 = c_3 = \tfrac12$, $S = \tfrac34$: $E_\pm = -t$ (Dirac point). At $M = (\pi,\pi/\sqrt3)$: $c_1 = c_2 = 0$, $c_3 = 1$, $S = 1$: $E = -2t$ and $0$ (van Hove points). The lab prints exactly $E(\Gamma) = (-4,2,2)$, $E(K) = (-1,-1,2)$, $E(M) = (-2,0,2)$ and finds the top band flat to $2.7\times10^{-15}$.

**Step 5 (Dirac velocity).** Near $K$ set $\theta_i = \theta_i^{(0)} + \delta_i$. Using $\cos^2(\theta+\delta) = \cos^2\theta - \sin2\theta\,\delta - \cos2\theta\,\delta^2 + \dots$, the linear terms cancel ($\delta_1 - \delta_2 + \delta_3 = 0$) and each $\cos2\theta^{(0)}_i = -\tfrac12$, so $4S - 3 = 2(\delta_1^2+\delta_2^2+\delta_3^2) = \tfrac34\vert\mathbf q\vert^2$. Hence

$$
E_\pm\approx -t \mp \tfrac{\sqrt3}{2}\,t\,\vert\mathbf q\vert ,\qquad v = \tfrac{\sqrt3}{2}ta,
\tag{2.13}
$$

which the lab's finite difference reproduces ($0.8660$).

### 2.4.1 The flat band and its compact localised states

**Flat-band eigenvector.** One checks row by row (using $\sin(\alpha\pm\beta)$ formulas) that

$$
v_{\mathrm{flat}}(\mathbf k) = \big(\sin\theta_3,\,-\sin\theta_2,\,\sin\theta_1\big)
\tag{2.14}
$$

satisfies $Av = -v$. For example, row 0: $c_1(-\sin\theta_2) + c_2\sin\theta_1 = \sin(\theta_1 - \theta_2) = -\sin\theta_3$. It vanishes at $\Gamma$, which is where the band touching occurs.

**Compact localised state.** Fourier transforming Eq. (2.14) back to real space gives a state supported on a single hexagon with alternating amplitudes $\pm1$. Direct check: a site on the hexagon has two hexagon neighbours, both with the opposite amplitude, so $(H\psi)_i = -t(-\psi_i - \psi_i) = 2t\psi_i$. A site outside the hexagon that touches it belongs to a triangle containing two adjacent hexagon sites with amplitudes $+1$ and $-1$: $(H\psi)_j = -t(1-1) = 0$. So $H\psi = 2t\psi$ exactly. The lab builds this state on a $4\times4$ torus (sites 16, 27, 29, 19, 18, 17) and finds residual $0$. This is destructive interference: hopping out of the hexagon is cancelled at every exit, a mechanism discussed for kagome and many related lattices by Sutherland (1986), Mielke (1991) and Bergman, Wu and Balents (2008).

### 2.4.2 Counting flat-band states: the line-graph argument

Hexagon states are linearly dependent on a torus, so counting them needs care. The kagome lattice is the **line graph** of the honeycomb lattice: kagome sites are the midpoints of honeycomb bonds, and two kagome sites are neighbours iff their honeycomb bonds share a vertex (a triangle centre). Let $B$ be the unsigned incidence matrix of the honeycomb lattice ($B_{v e} = 1$ if vertex $v$ ends bond $e$). Then

$$
(B^{\mathsf T}B)_{ee'} = \begin{cases}2 & e = e'\\ 1 & e, e'\ \text{share a vertex}\\ 0&\text{otherwise}\end{cases}\quad\Rightarrow\quad A_{\mathrm{kag}} = B^{\mathsf T}B - 2\cdot\mathbb 1 .
\tag{2.15}
$$

Since $B^{\mathsf T}B\succeq 0$, every eigenvalue of $A_{\mathrm{kag}}$ is $\geq -2$, i.e. $E = -tA\leq +2t$: the flat band is the **top** of the spectrum. The flat-band states are exactly $\ker B$, whose dimension is (number of kagome sites) $-\,\mathrm{rank}\,B$. For a connected bipartite graph $\mathrm{rank}\,B = V - 1$ ($V$ vertices). On a torus with $N_c$ cells, $V = 2N_c$ and there are $3N_c$ kagome sites, so

$$
\dim(\text{flat}) = 3N_c - (2N_c - 1) = N_c + 1 .
\tag{2.16}
$$

$N_c$ states form the flat band, and the extra one is the band-touching state at $\Gamma$ (in real space, a non-contractible loop state winding around the torus [Bergman, Wu and Balents (2008)]). The lab finds 17 states at $+2t$ on the $4\times4$ torus. The **pyrochlore** lattice is the line graph of the diamond lattice ($V = 2N_c$ diamond sites, $4N_c$ pyrochlore sites), giving $2N_c + 1$ flat states at $+2t$: two flat bands touching the dispersive bands at $\Gamma$. The lab finds 55 on a $3\times3\times3$ torus ($2\times27 + 1$).

**Lieb lattice.** The Lieb lattice is bipartite with sublattice A = corners (one per cell) and B = edge sites (two per cell). $H$ maps B to A only, so its restriction $H_{AB}$ is a $1\times2$ matrix at each $\mathbf k$; its kernel on B has dimension at least $2 - 1 = 1$. This sublattice-imbalance argument [Lieb (1989)] gives one flat band at $E = 0$ for any (even random) A-B hopping. Its CLS lives on the four edge sites around a plaquette with signs $(+,-,+,-)$: each corner site sees two of them with opposite signs. The lab checks $H\psi = 0$ to $10^{-12}$.

![Kagome sublattice character](../figures/ch02/kagome_sublattice.png)

*Left: kagome bands with marker size proportional to the weight on each sublattice. Middle and right: sublattice weights of the two dispersive bands along $K$-$M$. At $M$ the middle band (upper van Hove point, $E=0$) is purely on one sublattice ($p$-type) and the lowest band (lower van Hove point, $E=-2t$) is shared equally by the other two ($m$-type). The jumps at $K$ come from the two-fold degeneracy of the Dirac point, where the eigenvectors are not unique.*

## 2.5 Van Hove singularities and Dirac points

### 2.5.1 The logarithmic DOS of a saddle point

Near a saddle point $\mathbf k_s$ in 2D, $\varepsilon = \varepsilon_s + \tfrac12\mathbf q^{\mathsf T}\mathcal H\mathbf q$ with Hessian eigenvalues $h_1>0>h_2$. Rescale $u = \sqrt{h_1/2}\,q_1$, $v = \sqrt{\vert h_2\vert/2}\,q_2$, so $\varepsilon - \varepsilon_s = u^2 - v^2$ and $d^2q = du\,dv/\sqrt{\vert h_1h_2\vert/4}$. The DOS per unit cell (one spin) contributed by this saddle within a momentum cutoff $\Lambda$ is

$$
\begin{aligned}
\rho_s(E) &= \frac{\Omega_{\mathrm{cell}}}{(2\pi)^2}\frac{2}{\sqrt{\vert\det\mathcal H\vert}}\int du\,dv\,\delta(E - \varepsilon_s - u^2 + v^2)\\
&= \frac{\Omega_{\mathrm{cell}}}{2\pi^2\sqrt{\vert\det\mathcal H\vert}}\int_{-\Lambda}^{\Lambda}\frac{dv}{2\sqrt{\epsilon + v^2}}\cdot 2
\;\xrightarrow{\ \epsilon\to0\ }\;\frac{\Omega_{\mathrm{cell}}}{2\pi^2\sqrt{\vert\det\mathcal H\vert}}\ln\frac{1}{\vert\epsilon\vert} + \text{const},
\end{aligned}
\tag{2.17}
$$

with $\epsilon = E - \varepsilon_s>0$ (the $u$ integral gave the two roots $u = \pm\sqrt{\epsilon+v^2}$, each with weight $1/(2\vert u\vert)$, and $\int_{-\Lambda}^{\Lambda}dv/\sqrt{\epsilon+v^2} = 2\,\mathrm{asinh}(\Lambda/\sqrt\epsilon)\approx\ln(4\Lambda^2/\epsilon)$). Multiply by the number of inequivalent saddles.

**Square lattice.** Saddles at $X = (\pi,0)$ and $(0,\pi)$ with $\mathcal H = \mathrm{diag}(-2t, 2t)$, $\Omega = 1$: coefficient $2\times 1/(2\pi^2\cdot 2t) = 1/(2\pi^2t) = 0.0507/t$. The exact DOS is $\rho(E) = K(1 - E^2/16t^2)/(2\pi^2 t)$ with $K(m)$ the complete elliptic integral of parameter $m$. The lab's histogram on a $1500^2$ grid agrees with it to $0.004$ and a fit of $A\ln(1/\vert E\vert) + B$ gives $A = 0.0509$.

**Kagome.** Three inequivalent $M$ points, $\Omega_{\mathrm{cell}} = \sqrt3/2$, and the lab's finite-difference Hessians at $M$ have eigenvalues $(-0.5, 1.5)t$ for both van Hove bands ($\det = -0.75t^2$). Eq. (2.17) predicts

$$
A_{\mathrm{kag}} = \frac{3\cdot\sqrt3/2}{2\pi^2\sqrt{0.75}\,t} = \frac{3}{2\pi^2 t} = 0.1520/t
$$

per unit cell at both $E=0$ and $E=-2t$; the fit gives $0.1549$ (2% higher, from the finite fit window and higher-order terms).

![Van Hove fits](../figures/ch02/vhs_dos_fit.png)

*Left: square-lattice DOS from a $1500\times1500$ grid against the exact elliptic-integral formula. Right: kagome DOS of the two dispersive bands with the log fit at the upper van Hove point.*

!!! note "Why van Hove points matter for correlations"
    A log-divergent DOS at $E_F$ makes every weak-coupling susceptibility $\chi\sim\rho\ln(\Lambda/T)$ grow, and when the saddle points are connected by nesting vectors (the three $M$ points of a hexagonal zone are connected by the three $M$ vectors themselves) one gets $\ln^2$ divergences in particle-hole and particle-particle channels at once. This is the starting point of the RPA/FRG analysis of AV$_3$Sb$_5$ in Chapters 17-20 and of the $2\times2$ charge order in Chapter 19.

### 2.5.2 Sublattice interference: $p$-type and $m$-type van Hove points

At $M = (\pi,\pi/\sqrt3)$, Eq. (2.11) is $A = \begin{pmatrix}0&0&0\\0&0&1\\0&1&0\end{pmatrix}$. Its eigenvectors are

$$
\lambda = 0:\ (1,0,0)\ \ (E = 0),\qquad \lambda = +1:\ \tfrac1{\sqrt2}(0,1,1)\ \ (E = -2t),\qquad \lambda = -1:\ \tfrac1{\sqrt2}(0,1,-1)\ \ (E = +2t).
\tag{2.18}
$$

The **upper** van Hove state is entirely on sublattice 0: it is "pure", or **$p$-type**. The **lower** van Hove state is shared by sublattices 1 and 2: "mixed", **$m$-type**. The lab prints sublattice weights $(1,0,0)$ and $(0,0.5,0.5)$. The three $M$ points are related by $C_3$ rotations that cyclically permute the sublattices, so at the upper van Hove filling the three patches live on **three different sublattices** [Kiesel and Thomale (2012)].

Consequence for interactions: an on-site $U$ scatters a pair of electrons only if both sit on the same site. A process transferring electrons between patches $M_1$ and $M_2$ at the $p$-type filling needs amplitude on the same sublattice in both patches, which vanishes. So local $U$ is ineffective for the inter-patch nesting channels that drive density waves, and nearest-neighbour $V$ (which couples different sublattices) becomes decisive. At the $m$-type filling the patches share a sublattice pairwise and this suppression is only partial. This **sublattice interference** is why kagome Hubbard models at the two van Hove fillings behave differently (Chapters 17 and 18), and why density-functional studies of CsV$_3$Sb$_5$ classify each van Hove point by its sublattice character [Kang et al. (2022); Hu et al. (2022)].

Along the zone boundary $K$-$M$ the lab finds that the lowest band has **zero** weight on sublattice 0 everywhere (middle panel of the figure): the $K$-$M$ line is invariant under a mirror that fixes sublattice 0 and exchanges 1 and 2, and the lowest band carries the mirror eigenvalue that forbids sublattice-0 weight. The middle band moves continuously from mixed character near $K$ to pure sublattice 0 at $M$.

## 2.6 Special fillings and the AV$_3$Sb$_5$ connection

Integrating the DOS of Eq. (2.12) (the lab uses a $600^2$ grid) gives the electron counts per unit cell (both spins) at which $E_F$ hits each special energy:

| energy | feature | $n$ per cell | fraction of 6 |
|---|---|---|---|
| $-2t$ | lower ($m$-type) vHs | $1.4989\approx 3/2$ | $1/4$ |
| $-t$ | Dirac point at $K$ | $2.0000$ | $1/3$ |
| $0$ | upper ($p$-type) vHs | $2.5000$ | $5/12$ |
| $+2t$ | bottom of flat band | $4.0000$ | $2/3$ |

The fillings $1/4$ and $5/12$ are the two "van Hove fillings" of the kagome Hubbard literature; with $t\to -t$ they map to $3/4$ and $7/12$ (Chapter 1, Problem 1.5).

**Mapping to materials.** In AV$_3$Sb$_5$ (A = K, Rb, Cs) the V atoms form ideal kagome nets, and DFT and ARPES show several van Hove points of V $d$ bands at $M$ within a few hundred meV of $E_F$, of both $p$ and $m$ character [Kang et al. (2022); Hu et al. (2022)]. CsV$_3$Sb$_5$ orders into a $2\times2$ charge density wave at about $94$ K and superconducts below about $2.5$ K [Ortiz et al. (2020)]. The single-orbital kagome model at $n\approx 5/2$ (or $3/2$) is the minimal caricature of this situation; it misses the multi-orbital character and the Sb $p$ states, which is why Wannier models with many orbitals (Section 2.2) are used for quantitative work. Other kagome families place $E_F$ near other special energies: flat-band and Dirac physics are emphasised in FeSn and Fe$_3$Sn$_2$ [Kang et al. (2020); Ye et al. (2018)], and magnetic Weyl physics in Co$_3$Sn$_2$S$_2$ [Liu et al. (2018)].

## 2.7 Longer-range hopping and the breathing kagome lattice

**Next-nearest-neighbour hopping.** Adding $t'$ (shell 2) destroys the exact cancellation behind the hexagon CLS, because an electron can now leave the hexagon along second-neighbour paths that are not paired. The lab finds the former flat band acquires width $6\vert t'\vert$ ($0.6t$ for $t' = \pm0.1t$, $1.8t$ for $t' = 0.3t$). In real materials, flat bands are therefore never perfectly flat; what matters is the ratio of the residual width to the interaction scale.

**Breathing kagome.** Let up triangles have hopping $t_\triangle$ and down triangles $t_\nabla$ (in scslib's basis, bonds inside a unit cell form the up triangles). Both CLS arguments still work: a hexagon site has one neighbour on the hexagon through an up triangle and one through a down triangle, both with the opposite amplitude, so $(H\psi)_i = (t_\triangle + t_\nabla)\psi_i$, while an outside site still sees a cancelling pair. Hence

$$
E_{\mathrm{flat}} = t_\triangle + t_\nabla ,
\tag{2.19}
$$

and the flat band survives breathing. The Dirac points are gapped, with gap $3\vert t_\triangle - t_\nabla\vert$: the lab prints flat bands at $1.6t$ and $1.3t$ (widths $\sim 4\times10^{-15}$) and gaps $1.2t$ and $2.1t$ for $t_\nabla = 0.6t$ and $0.3t$. Breathing distortions occur in real compounds (for example in Nb$_3$Cl$_8$-type cluster magnets and in the $2\times2$ "star of David" and "tri-hexagonal" distortions of the AV$_3$Sb$_5$ charge order, which make some bonds stronger than others).

## 2.8 Berry curvature and Chern numbers

For an isolated band $n$, the Chern number is

$$
C_n = \frac{1}{2\pi}\int_{\mathrm{BZ}}d^2k\;\Omega_n(\mathbf k),\qquad \Omega_n = \partial_{k_x}\mathcal A_{n,y} - \partial_{k_y}\mathcal A_{n,x}.
\tag{2.20}
$$

Numerically, derivatives of eigenvectors are ill defined (each eigenvector has an arbitrary phase). Fukui, Hatsugai and Suzuki (2005) avoid this with gauge-invariant link variables on a grid $\mathbf k_{ij}$,

$$
U_\mu(\mathbf k) = \frac{\langle u(\mathbf k)\vert u(\mathbf k + \hat\mu)\rangle}{\vert\langle u(\mathbf k)\vert u(\mathbf k+\hat\mu)\rangle\vert},\qquad
F(\mathbf k) = \arg\big[U_1(\mathbf k)U_2(\mathbf k+\hat1)U_1(\mathbf k+\hat2)^{-1}U_2(\mathbf k)^{-1}\big]\in(-\pi,\pi],
\tag{2.21}
$$

and $C = \frac{1}{2\pi}\sum_{\mathbf k}F(\mathbf k)$, which is an exact integer for any grid fine enough that no plaquette flux exceeds $\pi$. Each $F$ is unchanged by $u\to e^{i\phi(\mathbf k)}u$ because every $u$ appears once as a bra and once as a ket.

**Haldane model.** On the honeycomb lattice add second-neighbour hopping $t_2e^{i\nu\phi}$ with $\nu = \pm1$ the chirality of the path, and a sublattice mass $\pm M$ [Haldane (1988)]. The net flux per cell is zero, but time reversal is broken, and the gaps at $K$ and $K'$ are $2\vert M \mp 3\sqrt3t_2\sin\phi\vert$. The bands have $C = \pm1$ when $\vert M\vert<3\sqrt3\,t_2\vert\sin\phi\vert$ and $C = 0$ otherwise. The lab ($t_2 = 0.1t$, $\phi = \pi/2$, threshold $0.520t$) finds $C = (-1, +1)$ for $M = 0$ and $0.3t$, and $C = 0$ for $M = t$. The overall sign depends on the orientation convention for $\nu$.

**Kagome with flux.** Give every nearest-neighbour hop $0\to1\to2\to0$ the phase $e^{i\phi/3}$, so each triangle (up and down) encloses flux $\phi$ and each hexagon $-2\phi$, zero net flux per cell. This is the model of Ohgushi, Murakami and Nagaosa (2000), introduced for spin-chirality-induced anomalous Hall effects. All three bands separate and the lab finds Chern numbers $(-1, 0, +1)$ (bottom to top) for $\phi = \pi/6$ and $\pi/2$, with direct gaps $0.602t$ and $1.732t$. The flat band becomes a $C = +1$ band with finite width: a minimal "topological flat band" of the kind that motivates fractional Chern insulator studies (Chapter 31).

![Berry curvature and gauge](../figures/ch02/berry_gauge.png)

*Left: Berry flux of the lower Haldane band in the periodic gauge ($t_2 = 0.1t$, $\phi = \pi/2$, $M = 0$; scaled so the zone average equals $C$), concentrated near $K$ and $K'$. Right: the difference between the atomic-gauge and periodic-gauge fluxes, which is large locally but integrates to zero, Eq. (2.4).*

## 2.9 Three dimensions: pyrochlore flat bands

The pyrochlore lattice (corner-sharing tetrahedra, four sites per fcc cell) is the 3D analogue of kagome. With $H = -t\sum$ its four bands are two exactly flat bands at $E = +2t$ and two dispersive bands spanning $[-6t, 2t]$ that touch the flat bands quadratically at $\Gamma$ (lab: band range $[-5.999, 2.000]$, $m_2 = 6$). The line-graph argument (diamond lattice) explains the two flat bands and their $2N_c+1$ count, and the CLS are hexagonal rings lying in kagome planes perpendicular to the $\langle111\rangle$ directions. Pyrochlore-based correlated materials include the pyrochlore iridates $R_2$Ir$_2$O$_7$ (spin-orbit-coupled $5d$ electrons, Chapter 31) and the pyrochlore spin ices and quantum magnets of Chapters 23-24, where the same corner-sharing geometry produces classical and quantum frustration.

## 2.10 Worked examples

### Worked example 1 — Kagome special fillings from the band formula

Show that the Dirac filling is exactly $n = 2$ per cell. **Step 1.** The lowest band $E_+$ (Eq. (2.12) with the $+$ sign) runs from $-4t$ ($\Gamma$) to $-t$ ($K$) and is separated from the middle band $E_-$ only at $K$. **Step 2.** Filling the lowest band completely with both spins gives $2$ electrons per cell. **Step 3.** The lowest band reaches $-t$ only at $K$, and the middle band starts at $-t$ at $K$, so $E_F = -t$ corresponds to exactly one full band: $\boxed{n = 2}$, as the lab finds ($2.0000$).

### Worked example 2 — Why the kagome flat band is at the top

From Eq. (2.15), $H = -tA_{\mathrm{kag}} = 2t - tB^{\mathsf T}B$. Since $B^{\mathsf T}B$ is positive semidefinite, $H\leq 2t$, with equality on $\ker B$. **Physical reading:** $B\psi$ is the vector of sums of amplitudes on each triangle; flat-band states are those whose amplitudes sum to zero on every triangle, which is exactly the "cancelling exits" argument of the hexagon CLS. With $t<0$ (or for holes) the flat band is at the bottom.

### Worked example 3 — Gauge check of a Wannier model

You read a three-orbital kagome `hr.dat` and compute $\vert u_{an}(M)\vert^2$ with and without inserting Wannier centres. By Section 2.1.1 the sublattice weights must agree; if they do not, the orbital ordering in your code differs from the file. Then compute the Berry curvature of the flux model in both gauges: the maps differ (right panel of the Berry figure) but the Chern numbers agree. A mismatch in Chern numbers signals a bug, not a gauge effect.

## Lab 02 — Bands, DOS, flat bands, van Hove points and Chern numbers

```bash
python3 code/labs/ch02_lattices_test_beds.py
```

Runtime about 10 s. Sections A-G of the script correspond to Sections 2.1-2.8:

- **A.** `hk_batch(lat, ks, t, gauge)` builds $H(\mathbf k)$ for thousands of $\mathbf k$ at once from the bond table `lat.shells()`, matches `Lattice.hk` to $10^{-13}$, and verifies the gauge statements of Section 2.1.1.
- **B.** Bands and DOS of all ten lattices with the moment checks of Eq. (2.10) (first figure).
- **C.** Kagome special points, flatness, $p$/$m$ sublattice weights at $M$, weights along $K$-$M$ (second figure) and the special fillings table of Section 2.6.
- **D.** Hexagon and Lieb CLS as exact eigenvectors of finite tori; flat-state counts $N_c + 1 = 17$ (kagome $4\times4$) and $2N_c+1 = 55$ (pyrochlore $3\times3\times3$).
- **E.** Square-lattice DOS against the elliptic-integral formula and log fits at the square and kagome van Hove points with the saddle-point prediction of Eq. (2.17) (third figure).
- **F.** $t'$ and breathing kagome (Section 2.7).
- **G.** Fukui-Hatsugai-Suzuki Chern numbers for the Haldane and kagome-flux models, and the gauge comparison (fourth figure).

!!! tip "Try this"
    1. Kagome with $t' = -0.1t$ and $t'' $ (shell 3) chosen to re-flatten the band: scan `t={1: 1, 2: tp, 3: tpp}` and minimise the width of the top band. Is there a line in the $(t',t'')$ plane where the band stays exactly flat? (Hint: think about which longer-range hoppings can be written as $B^{\mathsf T}\tilde B$ on the line graph.)
    2. Add a staggered sublattice potential `onsite=[d, 0, 0]` to kagome and watch the $p$-type van Hove point at $E = 0$ move linearly in $d$ while the $m$-type one at $-2t$ does not (first-order perturbation theory with the weights of Eq. (2.18)).
    3. Compute the Chern numbers of the kagome-flux model for $\phi$ close to $\pi$. Where do gaps close, and do the Chern numbers change sign?

## Quiz

**Q1 (single answer).** A three-orbital kagome Wannier model is Fourier transformed once with Eq. (2.1) and once with Eq. (2.2). Which quantity can differ between the two calculations?

- **A.** The density of states.
- **B.** The sublattice weight $\vert u_{an}(\mathbf k)\vert^2$.
- **C.** The Berry curvature $\Omega_n(\mathbf k)$ at a given $\mathbf k$.
- **D.** The Chern number of an isolated band.

??? success "Answer and line-by-line reasoning"
    **C.**

    1. The two Hamiltonians are unitarily related by the diagonal $D(\mathbf k)$, Eq. (2.3): eigenvalues (hence DOS, A) agree.
    2. A diagonal phase leaves moduli unchanged (B).
    3. The Berry connection shifts by $-\sum_a\vert u_a\vert^2\mathbf r_a$, Eq. (2.4), whose curl is generally non-zero: C differs.
    4. The shift is periodic in $\mathbf k$, so its curl integrates to zero over the BZ: D agrees (the lab finds $-1.000000$ in both gauges).

**Q2 (multiple answers).** Which statements about the nearest-neighbour kagome model with $H = -t\sum c^\dagger c$, $t>0$, are true?

- **A.** The flat band lies at $E = +2t$ and touches a dispersive band at $\Gamma$.
- **B.** The Dirac points at $K$ lie at $E = -t$.
- **C.** Both van Hove points at $M$ are $p$-type.
- **D.** The Bloch Hamiltonian in the atomic gauge is real.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A and B follow from Eq. (2.12) at $\Gamma$ and $K$.
    2. C is false: Eq. (2.18) shows the $E = 0$ point is $p$-type and the $E=-2t$ point is $m$-type.
    3. D: opposite bonds combine into cosines, Eq. (2.11).

**Q3 (single answer).** The second moment $\int E^2\rho(E)\,dE$ of the nearest-neighbour Lieb lattice DOS per site is

- **A.** $4t^2$
- **B.** $8t^2/3$
- **C.** $2t^2$
- **D.** $3t^2$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. By Eq. (2.10), $m_2 = \langle z\rangle t^2$.
    2. Corners have $z = 4$, the two edge sites $z = 2$: $\langle z\rangle = (4+2+2)/3 = 8/3$.
    3. The lab prints $2.6667$.

**Q4 (single answer).** How many exact eigenstates at $E = +2t$ does the nearest-neighbour kagome model have on an $L\times L$ torus?

- **A.** $L^2$
- **B.** $L^2 + 1$
- **C.** $2L^2$
- **D.** $3L^2 - 1$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (2.16): $\dim\ker B = 3N_c - \mathrm{rank}\,B$ with $\mathrm{rank}\,B = 2N_c - 1$ for the connected bipartite honeycomb graph.
    2. So $N_c + 1 = L^2+1$: the flat band plus the band-touching state at $\Gamma$.
    3. The lab finds 17 for $L = 4$.

**Q5 (multiple answers).** Which perturbations keep the kagome flat band exactly flat?

- **A.** Breathing ($t_\triangle\neq t_\nabla$).
- **B.** Second-neighbour hopping $t'$.
- **C.** A uniform chemical potential.
- **D.** A staggered potential on one sublattice.

??? success "Answer and line-by-line reasoning"
    **A and C.**

    1. A: the hexagon CLS still cancels at every exit, Eq. (2.19); the lab prints widths $\sim10^{-15}$.
    2. B: second-neighbour paths are not cancelled; width $6\vert t'\vert$ in the lab.
    3. C shifts all bands rigidly.
    4. D: the CLS has weight on all three sublattices, so a sublattice potential mixes it with dispersive states; the band disperses.

**Q6 (single answer).** The DOS per unit cell of the kagome model near the upper van Hove energy behaves as $A\ln(1/\vert E\vert)$ with $A$ equal to

- **A.** $1/(2\pi^2t)$
- **B.** $3/(2\pi^2t)$
- **C.** $1/(\pi^2t)$
- **D.** It diverges as a power law, not a log.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (2.17) per saddle: $\Omega/(2\pi^2\sqrt{\vert\det\mathcal H\vert})$ with $\Omega = \sqrt3/2$ and $\det\mathcal H = -0.75t^2$, i.e. $1/(2\pi^2 t)$.
    2. Three inequivalent $M$ points: $3/(2\pi^2t) = 0.152/t$.
    3. The lab fit gives $0.155$. A is the square-lattice coefficient per site.

**Q7 (single answer).** At the $p$-type van Hove filling of kagome, on-site $U$ is ineffective for scattering between different $M$ patches because

- **A.** the DOS vanishes at $M$.
- **B.** the three patch states live on three different sublattices.
- **C.** $U$ is screened to zero by the flat band.
- **D.** the $M$ points are not connected by nesting vectors.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (2.18) and $C_3$ symmetry: each $M_i$ state at $E = 0$ is entirely on sublattice $i$.
    2. On-site $U$ couples densities on the same site, so its inter-patch matrix elements contain $\sum_a\vert u_a(M_i)\vert^2\vert u_a(M_j)\vert^2 = 0$ (Problem 2.6).
    3. A is false (the DOS diverges), D is false (the $M$ points are perfectly nested by $M$ vectors).

**Q8 (multiple answers).** For the Fukui-Hatsugai-Suzuki method, Eq. (2.21):

- **A.** Each plaquette flux is independent of the phase choice of the eigenvectors.
- **B.** The sum of fluxes is an integer multiple of $2\pi$ on a closed grid.
- **C.** It requires a smooth gauge to be constructed first.
- **D.** It fails if the band of interest is degenerate with another band somewhere in the zone.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: every eigenvector appears once as a bra and once as a ket in the plaquette product.
    2. B: on a closed grid each link appears in two plaquettes with opposite orientation, so the product of all plaquette phases is $1$ and the sum of their arguments is $2\pi\times$integer.
    3. C is false: that is the point of the method.
    4. D: for degenerate bands one must use the non-Abelian (determinant) version for the whole group.

**Q9 (single answer).** The pyrochlore lattice with $H = -t\sum c^\dagger c$ has

- **A.** one flat band at $-2t$.
- **B.** two flat bands at $+2t$.
- **C.** two flat bands at $-2t$.
- **D.** no flat band, only a quadratic band touching.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Pyrochlore is the line graph of diamond, so $A = B^{\mathsf T}B - 2$ and $E = -tA\leq 2t$.
    2. $\dim\ker B = 4N_c - (2N_c - 1)$: two flat bands plus one touching state.
    3. The lab finds 55 states at $+2t$ on 27 cells and band range $[-6, 2]$.

**Q10 (single answer).** In a Wannier90 calculation of CsV$_3$Sb$_5$ you obtain V $d$ bands with a non-zero total Chern number for the chosen group of bands. What does this imply?

- **A.** Nothing; Wannier90 will converge as usual.
- **B.** Exponentially localised Wannier functions spanning exactly these bands do not exist; enlarge the band window or orbital set.
- **C.** The DFT calculation must be wrong.
- **D.** Disentanglement always removes the Chern number.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. A Chern number is an obstruction to a smooth periodic gauge over the whole zone, which exponentially localised Wannier functions would provide (Section 2.2).
    2. The physical bands are fine (C false); the fix is to include more bands (for example with disentanglement over a larger window) so that the total Chern number of the Wannierised set is zero.
    3. Disentanglement cannot remove topology from a fixed set of isolated bands (D false).

## Practice problems

### Problem 2.1 — Dirac velocity of graphene  (difficulty: ★☆☆)

For the honeycomb lattice with NN distance $a$ and hopping $t$, expand $f(\mathbf k) = \sum_{\boldsymbol\delta}e^{i\mathbf k\cdot\boldsymbol\delta}$ around $K$ and find the Dirac velocity.

??? success "Solution (line by line)"
    **Step 1.** With $\boldsymbol\delta_1 = a(1,0)$, $\boldsymbol\delta_{2,3} = a(-\tfrac12,\pm\tfrac{\sqrt3}2)$ and $K = (\tfrac{2\pi}{3a},\tfrac{2\pi}{3\sqrt3a})$, the phases $K\cdot\boldsymbol\delta_j$ are $\tfrac{2\pi}3$, $0$ and $-\tfrac{2\pi}{3}$, so $f(K) = e^{2\pi i/3} + 1 + e^{-2\pi i/3} = 0$.

    **Step 2.** For $\mathbf k = K + \mathbf q$, $f\approx i\sum_j e^{iK\cdot\boldsymbol\delta_j}(\mathbf q\cdot\boldsymbol\delta_j)$.

    **Step 3.** With $\omega = e^{2\pi i/3}$ the sum is $a q_x\big[\omega - \tfrac12 - \tfrac{\bar\omega}2\big] + \tfrac{\sqrt3}{2}aq_y\big[1-\bar\omega\big]$. Using $\omega = -\tfrac12 + \tfrac{\sqrt3}2 i$: the first bracket is $-\tfrac34 + \tfrac{3\sqrt3}{4}i = \tfrac32\omega$, the second term is $\tfrac34(\sqrt3 + i)aq_y = \tfrac32 e^{i\pi/6}aq_y = -i\tfrac32\omega\, aq_y$. Hence $f \approx i\tfrac{3a}{2}\omega(q_x - iq_y)$ and $\vert f\vert = \tfrac{3a}2\vert\mathbf q\vert$.

    **Step 4.** $E_\pm = \pm t\vert f\vert$:

    $$
    \boxed{v = \tfrac32 ta}
    $$

    **Check.** A finite difference, $\vert f(K+\mathbf q)\vert/\vert\mathbf q\vert$ with $\vert\mathbf q\vert = 10^{-5}$ in any direction, gives $1.5000$ for $a = 1$; and in units of the lattice constant $\sqrt3a$ this is the familiar $v = \frac{\sqrt3}{2}t\,(\sqrt3 a)$. ✓

### Problem 2.2 — Higher moments of the kagome DOS  (difficulty: ★★☆)

Using $m_p = \frac{1}{n_bN_c}\mathrm{Tr}\,H^p$, compute $m_3$ and $m_4$ for the nearest-neighbour kagome lattice by counting closed walks, and interpret the sign of $m_3$.

??? success "Solution (line by line)"
    **Step 1.** $H = -tA$, so $m_p = (-t)^p\times$(closed walks of length $p$ per site).

    **Step 2 ($p = 3$).** A closed 3-walk is a triangle. Each site belongs to 2 triangles, each traversed in 2 directions: 4 walks. $m_3 = -4t^3$.

    **Step 3 ($p = 4$).** Walks $i\to j\to i\to k\to i$: $z^2 = 16$. Walks $i\to j\to k\to j\to i$ with $k\neq i$: $z(z-1) = 12$. Genuine 4-cycles: none (kagome loops are triangles and hexagons). Total 28.

    $$
    \boxed{m_3 = -4t^3,\qquad m_4 = 28t^4}
    $$

    **Step 4 (interpretation).** $m_3<0$ means the DOS is skewed with a long tail to negative energies and weight piled up at positive energies, consistent with the band from $-4t$ to the flat band at $+2t$.

    **Check.** A quick numerical average over a $60^2$ grid gives exactly $-4.0$ and $28.0$. ✓

### Problem 2.3 — Lieb lattice zero modes on a torus  (difficulty: ★★☆)

How many $E = 0$ eigenstates does the nearest-neighbour Lieb lattice have on an $L\times L$ torus? Distinguish even and odd $L$.

??? success "Solution (line by line)"
    **Step 1.** $H = \begin{pmatrix}0 & H_{AB}\\ H_{AB}^\dagger & 0\end{pmatrix}$ with $N_A = N_c$, $N_B = 2N_c$. The number of zero modes is $(N_A - r) + (N_B - r)$ with $r = \mathrm{rank}\,H_{AB}$.

    **Step 2.** In momentum space $H_{AB}(\mathbf k) = -2t(\cos\tfrac{k_x}2,\cos\tfrac{k_y}2)$ has rank 1 except where both cosines vanish, at $M = (\pi,\pi)$.

    **Step 3.** The torus momenta are $k = 2\pi m/L$; $M$ is included iff $L$ is even. So $r = N_c - 1$ (even $L$) or $N_c$ (odd $L$).

    $$
    \boxed{\#(E = 0) = 3N_c - 2r = \begin{cases}N_c + 2 & L\ \text{even}\\ N_c & L\ \text{odd}\end{cases}}
    $$

    **Check.** Numerically: $L = 3,4,5,6$ give $9, 18, 25, 38$. ✓

### Problem 2.4 — Triangular-lattice van Hove coefficient  (difficulty: ★★☆)

The triangular band $\varepsilon = -2t[\cos k_1 + \cos k_2 + \cos(k_1-k_2)]$ has saddle points at the three $M$ points with $\varepsilon_M = 2t$ and Hessian eigenvalues $(-3t, t)$ (lattice constant 1). Find the coefficient of $\ln(1/\vert E - 2t\vert)$ in the DOS per site.

??? success "Solution (line by line)"
    **Step 1.** Eq. (2.17) per saddle: $\Omega/(2\pi^2\sqrt{\vert\det\mathcal H\vert})$.

    **Step 2.** $\Omega = \sqrt3/2$, $\vert\det\mathcal H\vert = 3t^2$, so per saddle $\frac{\sqrt3/2}{2\pi^2\sqrt3\,t} = \frac{1}{4\pi^2t}$.

    **Step 3.** Three inequivalent $M$ points:

    $$
    \boxed{A = \frac{3}{4\pi^2t}\approx 0.0760/t}
    $$

    **Check.** Units: DOS per energy. Compare with the square lattice $1/(2\pi^2t) = 0.0507/t$: the triangular peak at $2t$ is stronger, visible in the lab's DOS panel. ✓

### Problem 2.5 — DOS near the kagome Dirac point  (difficulty: ★★☆)

Using Eq. (2.13), find the DOS per unit cell (one spin) near $E = -t$ and the electron count deviation $\delta n$ (both spins) for $E_F = -t + \epsilon$.

??? success "Solution (line by line)"
    **Step 1.** One Dirac cone $E = E_D\pm v\vert\mathbf q\vert$ contributes $\frac{\Omega}{(2\pi)^2}2\pi q\,\frac{dq}{dE} = \frac{\Omega\vert\epsilon\vert}{2\pi v^2}$ per cell.

    **Step 2.** Two cones ($K$, $K'$), $\Omega = \sqrt3/2$, $v = \sqrt3t/2$:

    $$
    \rho(\epsilon) = \frac{\Omega\vert\epsilon\vert}{\pi v^2} = \frac{(\sqrt3/2)\vert\epsilon\vert}{\pi\cdot\tfrac34t^2} = \boxed{\frac{2\vert\epsilon\vert}{\sqrt3\pi t^2}\approx 0.368\,\frac{\vert\epsilon\vert}{t^2}}
    $$

    **Step 3.** Integrating and multiplying by 2 for spin: $\delta n = \mathrm{sgn}(\epsilon)\,\frac{2\epsilon^2}{\sqrt3\pi t^2}$.

    **Check.** Counting states of Eq. (2.12) within $\vert E + t\vert < 0.1t$ on a $1200^2$ grid gives $\rho$-slope $0.368$, against $2/(\sqrt3\pi) = 0.3676$; the kagome DOS panel of the lab vanishes linearly at $E = -t$. ✓

### Problem 2.6 — Sublattice interference in numbers  (difficulty: ★★☆)

Define the patch-projected on-site interaction $g_{ij} = U\sum_a\vert u_a(M_i)\vert^2\vert u_a(M_j)\vert^2$ between van Hove states at $M_i$ and $M_j$. Compute $g_{ii}$ and $g_{i\neq j}$ at the $p$-type and $m$-type van Hove points.

??? success "Solution (line by line)"
    **Step 1 ($p$-type).** $\vert u(M_i)\vert^2 = \mathbf e_i$ (sublattice $i$ only). Then $g_{ii} = U$, $g_{i\neq j} = 0$.

    **Step 2 ($m$-type).** $\vert u(M_1)\vert^2 = (0,\tfrac12,\tfrac12)$ and its $C_3$ images $(\tfrac12,0,\tfrac12)$, $(\tfrac12,\tfrac12,0)$. Then $g_{ii} = U(\tfrac14+\tfrac14) = U/2$ and $g_{i\neq j} = U\cdot\tfrac14 = U/4$.

    $$
    \boxed{p:\ (g_{ii},g_{ij}) = (U, 0),\qquad m:\ (g_{ii}, g_{ij}) = (U/2, U/4)}
    $$

    **Check.** The total $\sum_j g_{ij} = U$ in both cases, as it must since $\sum_a\vert u_a(M_i)\vert^2\sum_j\vert u_a(M_j)\vert^2 = \sum_a\vert u_a(M_i)\vert^2\cdot 1$ (each sublattice carries total weight 1 over the three patches). ✓

### Problem 2.7 — Chern number of the Haldane model from Dirac masses  (difficulty: ★★★)

The massive Dirac Hamiltonian $h = v(\chi q_x\sigma_x + q_y\sigma_y) + m\sigma_z$ with chirality $\chi = \pm1$ has lower-band Berry curvature $\Omega = -\chi\frac{mv^2}{2(v^2q^2+m^2)^{3/2}}$. (a) Integrate it over the plane. (b) Use it to derive the Haldane phase diagram, given masses $m_{K} = M - 3\sqrt3t_2\sin\phi$ and $m_{K'} = M + 3\sqrt3t_2\sin\phi$ and opposite chiralities at $K$ and $K'$.

??? success "Solution (line by line)"
    **Step 1 (integral).** With $u = q^2$, $d^2q = \pi\,du$ and $\int_0^\infty\frac{du}{(v^2u+m^2)^{3/2}} = \frac{2}{v^2\vert m\vert}$, so $\int d^2q\,\Omega = -\chi\frac{mv^2}{2}\,\pi\,\frac{2}{v^2\vert m\vert} = -\pi\chi\,\mathrm{sgn}(m)$.

    **Step 2.** Each Dirac point contributes $\frac{1}{2\pi}\times(-\pi\chi\,\mathrm{sgn}\,m) = -\tfrac{\chi}2\mathrm{sgn}\,m$ to $C$ (regions far from the Dirac points contribute nothing in the low-energy limit, because the gap closing only changes $C$ through these points).

    **Step 3.** With $\chi_K = +1$, $\chi_{K'} = -1$:

    $$
    \boxed{C = -\tfrac12\big[\mathrm{sgn}(m_K) - \mathrm{sgn}(m_{K'})\big]}
    $$

    **Step 4.** If $\vert M\vert > 3\sqrt3t_2\vert\sin\phi\vert$, both masses have the sign of $M$ and $C = 0$. Otherwise they have opposite signs and $C = \pm1$.

    **Check.** This is the condition the lab confirms ($C = -1$ at $M = 0, 0.3t$; $0$ at $M = t$ for threshold $0.52t$); the overall sign depends on conventions for $\chi$ and $\phi$. ✓

### Problem 2.8 — Breathing-kagome flat band  (difficulty: ★☆☆)

Show that the hexagon state with amplitudes $\pm1$ is an eigenstate of the breathing kagome Hamiltonian with $E = t_\triangle + t_\nabla$, and explain why the flat band survives but the Dirac point does not.

??? success "Solution (line by line)"
    **Step 1 (hexagon sites).** Going round a hexagon, its edges belong alternately to up and down triangles. A hexagon site $i$ has one hexagon neighbour via an up-triangle bond and one via a down-triangle bond, both with amplitude $-\psi_i$. Its other two neighbours are not on the hexagon (amplitude 0). So $(H\psi)_i = -t_\triangle(-\psi_i) - t_\nabla(-\psi_i) = (t_\triangle + t_\nabla)\psi_i$.

    **Step 2 (outside sites).** An outside site adjacent to the hexagon belongs to one triangle that contains two neighbouring hexagon sites with amplitudes $+1$ and $-1$; both bonds have the same type. $(H\psi)_j = -t(1 - 1) = 0$.

    $$
    \boxed{H\psi = (t_\triangle + t_\nabla)\psi}
    $$

    **Step 3 (Dirac point).** The Dirac degeneracy at $K$ is protected by the inversion-like symmetry that exchanges up and down triangles; breathing breaks it and opens the gap $3\vert t_\triangle - t_\nabla\vert$ printed by the lab. The CLS argument needs no such symmetry.

    **Check.** $t_\triangle = t_\nabla = t$ gives $2t$. ✓

## Research project — A Wannier-based census of van Hove singularities, sublattice character and flatness across kagome metals

!!! info "At a glance"
    **Question:** For the known families of kagome metals, which van Hove singularities and flat bands lie within reach of $E_F$, what is their sublattice/orbital ($p$, $m$ or mixed-orbital) character, how strong are their DOS singularities (Hessians), and which interaction channels (local $U$ vs non-local $V$) do these descriptors favour?
    **Test beds:** AV$_3$Sb$_5$ (A = K, Rb, Cs), CsTi$_3$Bi$_5$, ScV$_6$Sn$_6$ and other $R$V$_6$Sn$_6$, FeGe, FeSn, CoSn, Co$_3$Sn$_2$S$_2$ (paramagnetic or magnetic as appropriate); 2D control: a cuprate CuO$_2$ plane; 3D control: a pyrochlore compound.
    **Methods:** DFT + Wannier90 (with disentanglement), the analysis tools of this chapter (sublattice projections, Hessians, log coefficients, Chern/Berry curvature), optionally cRPA ([Chapter 16](ch16-ab-initio-downfolding.md)).
    **Compute:** workstation to small cluster; a few hundred to a few thousand core-hours for 15-30 compounds.
    **Target journals:** Phys. Rev. Materials or Phys. Rev. B for a careful census; npj Computational Materials if released as an open, reproducible database with automated descriptors.

### Why it matters

[Chapters 17](ch17-rpa-instabilities.md)-[21](ch21-nematic-intertwined.md) show that kagome instabilities depend on (i) how close $E_F$ is to a van Hove singularity, (ii) the sublattice character of the saddle ($p$ vs $m$), and (iii) the strength of the log singularity and of non-local interactions. Experimental families differ in all three. A uniform, reproducible descriptor set computed from first principles would let theory papers pick realistic parameters and let experimentalists compare compounds on one footing.

### The open question

For each compound: the list of saddle points within $\pm0.5$ eV of $E_F$ at $M$ (and elsewhere), their energies, Hessians, multi-orbital sublattice projections, and the patch-projected interaction ratios of Problem 2.6 generalised to multi-orbital Wannier functions. Several DFT studies already characterise individual compounds (e.g. CsV$_3$Sb$_5$); **search arXiv for the latest work before starting**, since such surveys may exist or be in progress, and define your contribution precisely (for example the uniform descriptor set plus cRPA ratios).

### Plan, step by step

1. **Reproduce the minimal model** in the lab: $p$/$m$ weights $(1,0,0)$ and $(0,\tfrac12,\tfrac12)$, Hessian eigenvalues $(-0.5,1.5)t$, $A = 3/(2\pi^2t)$. *Checkpoint:* exact agreement.
2. **One compound end to end (CsV$_3$Sb$_5$).** Relax or take the experimental structure, run DFT with and without SOC, Wannierise V $d$ + Sb $p$ with a frozen window around $E_F$. *Checkpoint:* interpolated bands match DFT within a few meV in the window; Wannier centres on V and Sb sites.
3. **Descriptors.** Locate saddles by solving $\nabla_{\mathbf k}\varepsilon_n = 0$ from the Wannier interpolation; compute Hessians by finite differences (as in the lab), log coefficients (Eq. (2.17)), and the weight of each saddle state on the three kagome sublattices summed over orbitals. *Checkpoint:* $p$-type and $m$-type saddles at $M$ consistent with published DFT for CsV$_3$Sb$_5$.
4. **Interaction ratios.** Compute $g_{ij}$ (Problem 2.6) with orbital-resolved weights; if feasible, run cRPA for $U$ and $V$ and form patch-projected $U$ and $V$ couplings. *Checkpoint:* $g_{i\neq j}/g_{ii}\approx0$ for nearly pure $p$-type saddles.
5. **Census.** Automate steps 2-4 for 15-30 compounds; add Berry-curvature hot spots near $E_F$ (FHS on Wannier bands) and flat-band widths. *Checkpoint:* known qualitative differences between families are reproduced (for example which compounds have flat bands near $E_F$).
6. **Analysis.** Correlate descriptors with reported ordering tendencies (charge order, magnetism, superconductivity), cautiously and with the experimental literature cited carefully.

### What makes it publishable

A uniform, open dataset and code; a figure classifying all compounds in a plane spanned by (distance of the strongest saddle from $E_F$) and (sublattice purity); orbital-resolved patch interaction ratios; and a clear, falsifiable statement about which compounds are "$p$-type van Hove" systems where non-local $V$ should control the physics.

### Risks, controls and how to know you are wrong

- **Wannier non-uniqueness:** disentanglement choices change projections slightly. Control: vary the windows and report the spread of descriptors.
- **Functional dependence:** saddle energies shift by tens of meV with functional, SOC and structure. Control: report results for at least two settings.
- **Over-reach:** descriptors are not predictions of order. Phrase correlations as such.

### Starting point in this repository

Extend `hk_batch` in `code/labs/ch02_lattices_test_beds.py` to read a Wannier90 `hr.dat` (periodic gauge) plus Wannier centres (to switch to the atomic gauge), then reuse the Hessian, sublattice-weight and FHS functions of the lab unchanged.

## Further reading

- N. Marzari and D. Vanderbilt, *Phys. Rev. B* **56**, 12847 (1997); I. Souza, N. Marzari and D. Vanderbilt, *Phys. Rev. B* **65**, 035109 (2001); N. Marzari et al., *Rev. Mod. Phys.* **84**, 1419 (2012) — maximally localised Wannier functions.
- G. Pizzi et al., *J. Phys.: Condens. Matter* **32**, 165902 (2020) — Wannier90 as a community code.
- D. Vanderbilt, *Berry Phases in Electronic Structure Theory* (Cambridge, 2018) — gauges, Berry curvature, Wannier functions.
- C. Bena and G. Montambaux, *New J. Phys.* **11**, 095003 (2009) — the two tight-binding Fourier conventions.
- B. Sutherland, *Phys. Rev. B* **34**, 5208 (1986); A. Mielke, *J. Phys. A* **24**, 3311 (1991); E. H. Lieb, *Phys. Rev. Lett.* **62**, 1201 (1989); D. L. Bergman, C. Wu and L. Balents, *Phys. Rev. B* **78**, 125104 (2008) — flat bands, localised states and band touchings.
- D. Leykam, A. Andreanov and S. Flach, *Adv. Phys. X* **3**, 1473052 (2018) — review of flat-band lattices.
- M. L. Kiesel and R. Thomale, *Phys. Rev. B* **86**, 121105(R) (2012) — sublattice interference in the kagome Hubbard model.
- M. Kang et al., *Nat. Phys.* **18**, 301 (2022); Y. Hu et al., *Nat. Commun.* **13**, 2220 (2022) — van Hove singularities of CsV$_3$Sb$_5$ and their sublattice character.
- B. R. Ortiz et al., *Phys. Rev. Lett.* **125**, 247002 (2020) — CsV$_3$Sb$_5$, a kagome superconductor with charge order.
- M. Kang et al., *Nat. Mater.* **19**, 163 (2020) (FeSn); L. Ye et al., *Nature* **555**, 638 (2018) (Fe$_3$Sn$_2$); E. Liu et al., *Nat. Phys.* **14**, 1125 (2018) (Co$_3$Sn$_2$S$_2$).
- F. D. M. Haldane, *Phys. Rev. Lett.* **61**, 2015 (1988); T. Fukui, Y. Hatsugai and H. Suzuki, *J. Phys. Soc. Jpn.* **74**, 1674 (2005); K. Ohgushi, S. Murakami and N. Nagaosa, *Phys. Rev. B* **62**, R6065 (2000); D. Xiao, M.-C. Chang and Q. Niu, *Rev. Mod. Phys.* **82**, 1959 (2010).
