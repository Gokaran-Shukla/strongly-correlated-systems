# Appendix B — Symmetry and group theory for the test beds

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/appendices/b-symmetry/](https://gokaran-shukla.github.io/strongly-correlated-systems/appendices/b-symmetry/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

Group theory answers three questions that recur in every chapter: which states must be degenerate, which matrix elements must vanish, and into which symmetry classes an order parameter (a density wave, a bond order, a superconducting gap) can fall. This appendix gives the tools, the character tables for the point groups of the course's test beds, the decomposition of kagome site and bond orders, pairing-symmetry tables, and the basics of time reversal and spin–orbit coupling.

!!! warning "Conventions differ between tables"
    Labels such as $B_1$/$B_2$ in $C_{4v}$ and $C_{6v}$, or $C_2'$/$C_2''$ and $\sigma_v$/$\sigma_d$ in $D_{6h}$, depend on how the axes and mirror planes are chosen. This appendix always states which mirror is meant. When you compare with a paper or with the Bilbao Crystallographic Server, check the convention, not just the label.

## B.1 Representations and characters in five formulas

A representation $D$ of a group $G$ (order $\vert G\vert$) assigns a matrix $D(g)$ to each element, with $D(g_1g_2) = D(g_1)D(g_2)$. Its character is $\chi(g) = {\rm Tr}\,D(g)$, a class function. For irreducible representations (irreps) $\Gamma$ of dimension $d_\Gamma$:

$$
\frac{1}{\vert G\vert}\sum_{g}\chi_\Gamma(g)^*\chi_{\Gamma'}(g) = \delta_{\Gamma\Gamma'},\qquad \sum_\Gamma d_\Gamma^2 = \vert G\vert .
\tag{B.1}
$$

A reducible representation decomposes as $D = \bigoplus_\Gamma n_\Gamma\Gamma$ with multiplicities

$$
n_\Gamma = \frac{1}{\vert G\vert}\sum_g\chi_\Gamma(g)^*\chi_D(g) .
\tag{B.2}
$$

The projector onto the $\Gamma$ component of any function $f$ is

$$
P_\Gamma f = \frac{d_\Gamma}{\vert G\vert}\sum_g\chi_\Gamma(g)^*\,(g f).
\tag{B.3}
$$

Products of representations have characters $\chi_{D_1\otimes D_2} = \chi_{D_1}\chi_{D_2}$, and the **selection rule** follows: $\langle\psi_a\vert O\vert\psi_b\rangle$ with $\psi_a\in\Gamma_a$, $O\in\Gamma_O$, $\psi_b\in\Gamma_b$ can be non-zero only if $\Gamma_a^*\otimes\Gamma_O\otimes\Gamma_b$ contains the identity irrep. In **Landau theory** an order parameter that appears at a continuous transition belongs to a single irrep (of the space group); the free energy contains only invariant combinations of its components.

**How to compute characters of a permutation representation** (sites, bonds, orbitals): the character of $g$ is the number of objects mapped to themselves, each counted with the factor by which it is multiplied (a sign for an oriented bond reversed by $g$; a phase $e^{i\mathbf G\cdot\mathbf r}$ at finite wave vector, see Section B.4).

## B.2 Point groups of the test beds

| Test bed | Example materials | Point group (layer or crystal) | Notes |
|---|---|---|---|
| Square lattice (CuO2 plane) | cuprates, infinite-layer nickelates | $C_{4v}$ (2D) / $D_{4h}$ (layered crystal) | $d_{x^2-y^2}$ is $B_{1g}$ |
| Triangular, honeycomb, kagome layers | AV3Sb5 (P6/mmm), CsTi3Bi5, ScV6Sn6, FeGe, graphene | $C_{6v}$ (2D) / $D_{6h}$ | kagome site symmetry $D_{2h}$ (2D: $C_{2v}$) |
| Cubic perovskite, rock salt | SrVO3, NiO (paramagnetic) | $O_h$ | $e_g\oplus t_{2g}$ crystal-field splitting |
| Pyrochlore | pyrochlore iridates and magnets (Fd$\bar3$m) | $O_h$ (crystal) | pyrochlore site symmetry $D_{3d}$ |
| Tetrahedral coordination | zincblende, tetrahedral sites in spinels | $T_d$ | $e\oplus t_2$, inverted relative to $O_h$ |

## B.3 Character tables

### $C_{4v}$ (order 8)

| | $E$ | $2C_4$ | $C_2$ | $2\sigma_v$ | $2\sigma_d$ | basis functions |
|---|---|---|---|---|---|---|
| $A_1$ | 1 | 1 | 1 | 1 | 1 | $z$, $x^2+y^2$ |
| $A_2$ | 1 | 1 | 1 | −1 | −1 | $R_z$, $xy(x^2-y^2)$ |
| $B_1$ | 1 | −1 | 1 | 1 | −1 | $x^2-y^2$ |
| $B_2$ | 1 | −1 | 1 | −1 | 1 | $xy$ |
| $E$ | 2 | 0 | −2 | 0 | 0 | $(x,y)$, $(xz,yz)$ |

Here $\sigma_v$ are the mirrors containing the $x$ and $y$ axes and $\sigma_d$ the diagonal mirrors. $D_{4h} = D_4\otimes C_i$: each irrep comes in a $g$ (even under inversion) and $u$ (odd) version with the same characters on the proper rotations.

### $C_{6v}$ (order 12)

We take the hexagon centre as origin; $\sigma_v$ are the three mirrors through hexagon **vertices** (for the kagome lattice: through sites) and $\sigma_d$ the three mirrors through **edge midpoints**.

| | $E$ | $2C_6$ | $2C_3$ | $C_2$ | $3\sigma_v$ | $3\sigma_d$ | basis functions |
|---|---|---|---|---|---|---|---|
| $A_1$ | 1 | 1 | 1 | 1 | 1 | 1 | $z$, $x^2+y^2$ |
| $A_2$ | 1 | 1 | 1 | 1 | −1 | −1 | $R_z$ |
| $B_1$ | 1 | −1 | 1 | −1 | 1 | −1 | one of $x(x^2-3y^2)$, $y(3x^2-y^2)$ |
| $B_2$ | 1 | −1 | 1 | −1 | −1 | 1 | the other one |
| $E_1$ | 2 | 1 | −1 | −2 | 0 | 0 | $(x,y)$, $(xz,yz)$ |
| $E_2$ | 2 | −1 | −1 | 2 | 0 | 0 | $(x^2-y^2,\,2xy)$ |

Which of the two cubic harmonics is $B_1$ depends on whether the $x$ axis points to a vertex or to an edge midpoint: the function that vanishes on a mirror line is odd under that mirror. With vertices along $\pm x$ (at angles $0°, 60°, \dots$), $y(3x^2-y^2)$ vanishes on the vertex mirrors (at angles $0°$, $60°$, $120°$) and is therefore $B_2$ in the table above, and $x(x^2-3y^2)$ is $B_1$.

### $D_{6h}$ (order 24)

$D_{6h} = D_6\otimes C_i$. $D_6$ has classes $E, 2C_6, 2C_3, C_2, 3C_2', 3C_2''$ with the same character table as $C_{6v}$ (the two groups are isomorphic, with $C_2'$ and $C_2''$ playing the roles of the two mirror classes). Each element of the second half of $D_{6h}$ is $i$ times an element of $D_6$: $i\,C_6\in S_3$, $i\,C_3\in S_6$, $i\,C_2 = \sigma_h$, and $i\,C_2'$, $i\,C_2''$ are the vertical mirrors perpendicular to the respective twofold axes.

| | $E$ | $2C_6$ | $2C_3$ | $C_2$ | $3C_2'$ | $3C_2''$ | $i$ | $2S_3$ | $2S_6$ | $\sigma_h$ | $3\sigma(\perp C_2')$ | $3\sigma(\perp C_2'')$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $A_{1g}$ | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| $A_{2g}$ | 1 | 1 | 1 | 1 | −1 | −1 | 1 | 1 | 1 | 1 | −1 | −1 |
| $B_{1g}$ | 1 | −1 | 1 | −1 | 1 | −1 | 1 | −1 | 1 | −1 | 1 | −1 |
| $B_{2g}$ | 1 | −1 | 1 | −1 | −1 | 1 | 1 | −1 | 1 | −1 | −1 | 1 |
| $E_{1g}$ | 2 | 1 | −1 | −2 | 0 | 0 | 2 | 1 | −1 | −2 | 0 | 0 |
| $E_{2g}$ | 2 | −1 | −1 | 2 | 0 | 0 | 2 | −1 | −1 | 2 | 0 | 0 |
| $A_{1u}$ | 1 | 1 | 1 | 1 | 1 | 1 | −1 | −1 | −1 | −1 | −1 | −1 |
| $A_{2u}$ | 1 | 1 | 1 | 1 | −1 | −1 | −1 | −1 | −1 | −1 | 1 | 1 |
| $B_{1u}$ | 1 | −1 | 1 | −1 | 1 | −1 | −1 | 1 | −1 | 1 | −1 | 1 |
| $B_{2u}$ | 1 | −1 | 1 | −1 | −1 | 1 | −1 | 1 | −1 | 1 | 1 | −1 |
| $E_{1u}$ | 2 | 1 | −1 | −2 | 0 | 0 | −2 | −1 | 1 | 2 | 0 | 0 |
| $E_{2u}$ | 2 | −1 | −1 | 2 | 0 | 0 | −2 | 1 | 1 | −2 | 0 | 0 |

Basis functions: $A_{1g}$: $1$, $x^2+y^2$, $z^2$; $A_{2g}$: $R_z$; $E_{1g}$: $(xz, yz)$, $(R_x,R_y)$; $E_{2g}$: $(x^2-y^2, 2xy)$; $A_{2u}$: $z$; $E_{1u}$: $(x,y)$; $B_{1u}$, $B_{2u}$: $x(x^2-3y^2)$ and $y(3x^2-y^2)$ (assignment depends on the axes, as for $C_{6v}$); $E_{2u}$: $(z(x^2-y^2), 2xyz)$.

**From $C_{6v}$ to $D_{6h}$ for in-plane orders.** A quantity living in a single kagome plane is even under $\sigma_h$, so its parity under $i = C_2\sigma_h$ equals its $C_2$ character. Thus $A_1\to A_{1g}$, $A_2\to A_{2g}$, $E_2\to E_{2g}$, $E_1\to E_{1u}$, and the $C_{6v}$ irreps $B_{1,2}$ (with $\chi(C_2) = -1$) become $u$-type $B$ irreps of $D_{6h}$.

### $O$ and $O_h$ (orders 24 and 48)

| $O$ | $E$ | $8C_3$ | $3C_2$ | $6C_4$ | $6C_2'$ | basis functions ($O_h$ label) |
|---|---|---|---|---|---|---|
| $A_1$ | 1 | 1 | 1 | 1 | 1 | $x^2+y^2+z^2$ ($A_{1g}$) |
| $A_2$ | 1 | 1 | 1 | −1 | −1 | $xyz$ ($A_{2u}$) |
| $E$ | 2 | −1 | 2 | 0 | 0 | $(2z^2-x^2-y^2,\ \sqrt3(x^2-y^2))$ ($E_g$, the $e_g$ orbitals) |
| $T_1$ | 3 | 0 | −1 | 1 | −1 | $(x,y,z)$ ($T_{1u}$); $(R_x,R_y,R_z)$ ($T_{1g}$) |
| $T_2$ | 3 | 0 | −1 | −1 | 1 | $(yz,zx,xy)$ ($T_{2g}$, the $t_{2g}$ orbitals) |

Here $3C_2$ are the rotations by $\pi$ about the cube axes ($C_4^2$) and $6C_2'$ those about face diagonals. $O_h = O\otimes C_i$.

### $T_d$ (order 24)

$T_d$ is isomorphic to $O$, with $6S_4$ in place of $6C_4$ and $6\sigma_d$ in place of $6C_2'$; the character table is the same. The basis functions differ: $(x,y,z)$ and $(yz,zx,xy)$ both belong to $T_2$, and $(R_x,R_y,R_z)$ to $T_1$.

### Worked example: crystal-field splitting of $d$ orbitals in $O_h$

The character of a rotation by angle $\varphi$ in the angular-momentum-$l$ representation is

$$
\chi_l(\varphi) = \frac{\sin\big((l+\frac12)\varphi\big)}{\sin(\varphi/2)} .
\tag{B.4}
$$

For $l = 2$: $\chi(0) = 5$; $C_3$ ($\varphi = 2\pi/3$): $\sin(5\pi/3)/\sin(\pi/3) = -1$; $C_2$ ($\pi$): $\sin(5\pi/2)/\sin(\pi/2) = 1$; $C_4$ ($\pi/2$): $\sin(5\pi/4)/\sin(\pi/4) = -1$; $C_2'$: 1. So $\chi = (5,-1,1,-1,1)$ on $(E, 8C_3, 3C_2, 6C_4, 6C_2')$. By Eq. (B.2):

$$
n_E = \tfrac{1}{24}(10 + 8 + 6) = 1,\quad n_{T_2} = \tfrac1{24}(15 - 3 + 6 + 6) = 1,
$$

and all others vanish ($n_{T_1} = \frac1{24}(15-3-6-6) = 0$, $n_{A_1} = \frac1{24}(5-8+3-6+6) = 0$). Since $d$ orbitals are even, $d = E_g\oplus T_{2g}$: the $e_g$ doublet and $t_{2g}$ triplet of SrVO3, NiO and the iridates.

## B.4 The kagome lattice: little groups and order-parameter decompositions

### B.4.1 Little groups and site symmetries

For the kagome layer (layer group with point group $D_{6h}$; 2D point group $C_{6v}$) with the course conventions ($\mathbf a_1 = (1,0)$, $\mathbf a_2 = (\frac12,\frac{\sqrt3}{2})$, sites at $(0,0)$, $(\frac12,0)$, $(\frac14,\frac{\sqrt3}{4})$; hexagon centre at $\frac12(\mathbf a_1+\mathbf a_2)$):

| Point | 2D little group (about hexagon centre) | 3D (layer) |
|---|---|---|
| $\Gamma$ | $C_{6v}$ | $D_{6h}$ |
| K | $C_{3v}$ (mirrors through sites) | $D_{3h}$ |
| M | $C_{2v}$ ($E$, $C_2$, one site mirror, one edge mirror) | $D_{2h}$ |

Site symmetries: kagome site $C_{2v}$ (3D: $D_{2h}$); hexagon centre $C_{6v}$ ($D_{6h}$); triangle centre $C_{3v}$ ($D_{3h}$).

### B.4.2 Characters at finite wave vector

For a density $\rho_a(\mathbf q)$ on sublattice $a$ at wave vector $\mathbf q$ and an element $g$ of the little group, $g\mathbf q = \mathbf q + \mathbf G$ with a reciprocal lattice vector $\mathbf G$. If $g$ maps sublattice $a$ to itself, it contributes $e^{i\mathbf G\cdot\mathbf r_a}$ to the character (positions measured from the origin of $g$, here the hexagon centre); otherwise it contributes zero. For bonds, use bond midpoints instead of $\mathbf r_a$, and for oriented bonds (currents, i.e. imaginary hopping modulations) multiply by $-1$ when $g$ reverses the bond's orientation. The characters below were obtained this way (they are easily recomputed with a twenty-line script on top of `scslib.lattices.kagome()`):

| | $E$ | $2C_6$ | $2C_3$ | $C_2$ | $3\sigma_v$ (sites) | $3\sigma_d$ (edges) |
|---|---|---|---|---|---|---|
| sites, $\Gamma$ | 3 | 0 | 0 | 3 | 1 | 1 |
| bonds, $\Gamma$ | 6 | 0 | 0 | 0 | 0 | 2 |
| currents, $\Gamma$ | 6 | 0 | 0 | 0 | 0 | −2 |

| | $E$ | $C_2$ | $\sigma$ (sites) | $\sigma$ (edges) |
|---|---|---|---|---|
| sites, M | 3 | −1 | 1 | 1 |
| bonds, M | 6 | 0 | 0 | 2 |
| currents, M | 6 | 0 | 0 | −2 |

At K (little group $C_{3v}$, classes $E$, $2C_3$, $3\sigma$ through sites) the characters are sites $(3,0,1)$, bonds $(6,0,0)$, currents $(6,0,0)$.

### B.4.3 Decompositions

Applying Eq. (B.2):

**$\Gamma$ point ($\mathbf q = 0$, translation-invariant orders):**

$$
\begin{aligned}
\text{sites:}&\quad A_1\oplus E_2 \;\;(\to A_{1g}\oplus E_{2g}),\\
\text{bonds (real):}&\quad A_1\oplus B_2\oplus E_1\oplus E_2 \;\;(\to A_{1g}\oplus B_u\oplus E_{1u}\oplus E_{2g}),\\
\text{currents (imaginary, TRS-odd):}&\quad A_2\oplus B_1\oplus E_1\oplus E_2 \;\;(\to A_{2g}\oplus B_u'\oplus E_{1u}\oplus E_{2g}),
\end{aligned}
\tag{B.5}
$$

with $B_1$/$B_2$ as in the $C_{6v}$ table above ($B_2$: $\chi(\sigma_v)=-1$, $\chi(\sigma_d)=+1$). For example, for bonds: $n_{A_1} = \frac1{12}(6+3\cdot2) = 1$, $n_{B_2} = \frac1{12}(6+3\cdot2) = 1$, $n_{B_1} = \frac1{12}(6-3\cdot2) = 0$, $n_{E_1} = n_{E_2} = \frac1{12}(12) = 1$.

Physical content: the site $E_2$ mode is a sublattice charge imbalance that breaks $C_6$ to $C_2$ without enlarging the cell — a nematic order. The bond $B_2$ mode is the **breathing** distortion (up triangles strong, down triangles weak), odd under the site mirrors (which exchange up and down triangles) and under inversion through a hexagon centre. The current $A_2$ mode is a uniform flux pattern with zero net flux per cell that preserves all rotations but breaks time reversal and the vertical mirrors; it carries an orbital magnetisation along $z$ ($A_{2g}$ is the representation of $R_z$).

**M point (one arm of the star, little group $C_{2v}$):** label the $C_{2v}$ irreps by their characters on (E, $C_2$, $\sigma_{\rm site}$, $\sigma_{\rm edge}$): $A_1 = (1,1,1,1)$, $A_2 = (1,1,-1,-1)$, $B_s = (1,-1,1,-1)$, $B_e = (1,-1,-1,1)$. Then

$$
\begin{aligned}
\text{sites:}&\quad A_1\oplus B_s\oplus B_e,\\
\text{bonds:}&\quad 2A_1\oplus A_2\oplus B_s\oplus 2B_e,\\
\text{currents:}&\quad A_1\oplus 2A_2\oplus 2B_s\oplus B_e .
\end{aligned}
\tag{B.6}
$$

The three site components at M fall into three *different* one-dimensional irreps, so they cannot mix: an M-point charge modulation lives on symmetry-distinguished sublattices — the group-theoretical face of the sublattice interference of [Chapter 29](../chapters/ch29-kagome-metals.md). A 2×2 order combines the three M arms; the three components of a given little-group irrep form a three-dimensional irrep of the space group, and the 3Q orders (e.g. Star-of-David and tri-hexagonal patterns of a real bond order, which differ by the overall sign of the order parameter) are particular directions in that three-dimensional space selected by cubic terms in the Landau free energy.

**K point:** sites $A_1\oplus E$; bonds $A_1\oplus A_2\oplus2E$; currents $A_1\oplus A_2\oplus2E$ ($\sqrt3\times\sqrt3$ orders).

!!! example "Kagome check"
    Every decomposition must have total dimension equal to the number of objects: at $\Gamma$, $1+2 = 3$ sites and $1+1+2+2 = 6$ bonds; at M, $1+1+1 = 3$ and $2+1+1+2 = 6$. A quick numerical check with the projector Eq. (B.3) on random bond patterns is a good unit test for any code that classifies orders.

## B.5 Pairing-symmetry tables

For a single band with inversion symmetry and negligible spin–orbit coupling, the gap function factorises into an orbital part $\psi(\mathbf k)$ (spin singlet, even in $\mathbf k$) or $\mathbf d(\mathbf k)$ (spin triplet, odd in $\mathbf k$). The orbital part belongs to an irrep of the point group; lattice harmonics give the lowest-order representatives.

**Square lattice, $D_{4h}$ (in-plane harmonics):**

| Irrep | Name | Lattice harmonic | Spin |
|---|---|---|---|
| $A_{1g}$ | $s$, extended $s$ | $1$, $\cos k_x+\cos k_y$ | singlet |
| $B_{1g}$ | $d_{x^2-y^2}$ | $\cos k_x-\cos k_y$ | singlet |
| $B_{2g}$ | $d_{xy}$ | $\sin k_x\sin k_y$ | singlet |
| $A_{2g}$ | $g$ | $\sin k_x\sin k_y(\cos k_x-\cos k_y)$ | singlet |
| $E_u$ | $p$ | $(\sin k_x,\sin k_y)$ | triplet |

**Hexagonal lattices (triangular, honeycomb, kagome), $D_{6h}$, in-plane, written with continuum harmonics in $(k_x,k_y)$:**

| Irrep | Name | Harmonic | Spin |
|---|---|---|---|
| $A_{1g}$ | $s$ (incl. extended $s$, $s_\pm$) | $1$, $k_x^2+k_y^2$ | singlet |
| $E_{2g}$ | $d$ (chiral $d+id$ possible) | $(k_x^2-k_y^2,\,2k_xk_y)$, chiral: $(k_x\pm ik_y)^2$ | singlet |
| $A_{2g}$ | $i$ | $k_xk_y(k_x^2-3k_y^2)(3k_x^2-k_y^2)$ | singlet |
| $E_{1u}$ | $p$ (chiral $p+ip$ possible) | $(k_x,k_y)$ | triplet |
| $B_{1u}$ / $B_{2u}$ | $f$ | $k_x(k_x^2-3k_y^2)$ / $k_y(3k_x^2-k_y^2)$ (axis-dependent) | triplet |

Irreps not listed ($E_{1g}$, $B_{1g}$, $A_{2u}$, ...) need $k_z$ dependence (e.g. $E_{1g}\sim(k_xk_z,k_yk_z)$) and are relevant for 3D Fermi surfaces such as Sr2RuO4's discussion of interlayer pairing. **Cubic, $O_h$:** $A_{1g}$ ($s$), $E_g$ ($d$: $2k_z^2-k_x^2-k_y^2$, $k_x^2-k_y^2$), $T_{2g}$ ($d$: $k_xk_y$, $k_yk_z$, $k_zk_x$), $T_{1u}$ ($p$: $k_x,k_y,k_z$).

!!! note "Multi-orbital and multi-sublattice pairing"
    In the kagome lattice the gap is a $3\times3$ matrix in sublattice space, $\Delta_{ab}(\mathbf k)$, and transforms under the product of the sublattice (permutation) representation and the momentum representation. A gap that is "$s$-wave" in band language may be built from bond pairing amplitudes that transform non-trivially on the bonds (Eq. B.5); the classification is by the irrep of the full gap matrix. With strong spin–orbit coupling, singlet and triplet mix within the same irrep and the tables must be built with double-group (pseudospin) representations.

## B.6 Time reversal, Kramers degeneracy and spin–orbit coupling

**Time reversal.** For spin-1/2 electrons $\Theta = -i\sigma_yK$ ($K$ = complex conjugation), so $\Theta^2 = -1$. Because $\Theta$ is antiunitary and $\Theta^2=-1$, every energy level of a time-reversal-invariant Hamiltonian with an odd number of electrons is at least twofold degenerate (**Kramers' theorem**): if $\Theta\psi = c\psi$ then $\Theta^2\psi = \Theta(c\psi) = c^*\Theta\psi = \vert c\vert^2\psi = -\psi$, impossible. In a crystal, $\Theta$ maps $(\mathbf k,\uparrow)\to(-\mathbf k,\downarrow)$, so $E_n(\mathbf k) = E_{\bar n}(-\mathbf k)$; with inversion $P$ also present, $PT$ maps $\mathbf k\to\mathbf k$ and $(PT)^2 = -1$ gives twofold degeneracy at every $\mathbf k$. Without inversion (noncentrosymmetric crystals, interfaces) spin–orbit coupling splits bands except at time-reversal-invariant momenta.

**Order parameters and $\Theta$.** Densities and real bond orders are $\Theta$-even; currents, magnetisation and imaginary bond orders are $\Theta$-odd. The full classification of magnetic or loop-current orders therefore uses irreps of the point group combined with the $\pm$ character under $\Theta$ (magnetic groups). Two orders in the same point-group irrep but with opposite $\Theta$ parity do not couple bilinearly.

**Double groups.** Spinors change sign under a $2\pi$ rotation: Eq. (B.4) with $j=\frac12$ gives $\chi(\varphi) = \sin\varphi/\sin(\varphi/2) = 2\cos(\varphi/2)$, so $\chi(2\pi) = -2$. The double group contains $\bar E$ (rotation by $2\pi$) and twice as many elements; its extra ("spinor") irreps describe states of half-integer angular momentum. For $O_h$ the spinor irreps are the two two-dimensional $\Gamma_6$, $\Gamma_7$ and the four-dimensional $\Gamma_8$ (each with $g$ and $u$ versions); for $D_{6h}$ they are the three two-dimensional $\Gamma_7$, $\Gamma_8$, $\Gamma_9$.

**Worked example: $t_{2g}$ with spin–orbit coupling.** The $t_{2g}$ orbitals behave as an effective $l = 1$ with $\mathbf L_{\rm eff} = -\mathbf L$ (projected angular momentum). Coupling to spin, $T_{2g}\otimes\Gamma_6^+ = \Gamma_7^+\oplus\Gamma_8^+$: a doublet ($j_{\rm eff} = \frac12$) and a quartet ($j_{\rm eff} = \frac32$). With $H_{\rm SO} = \lambda\,\mathbf L\cdot\mathbf S = -\lambda\,\mathbf L_{\rm eff}\cdot\mathbf S$ and $\lambda>0$, the doublet lies $\frac32\lambda$ above the quartet. For $d^5$ ions (Ir$^{4+}$, Ru$^{3+}$) the quartet is full and one hole occupies the $j_{\rm eff}=\frac12$ doublet — the starting point for Kitaev materials such as $\alpha$-RuCl3 and the honeycomb iridates ([Chapter 23](../chapters/ch23-frustration.md)).

*Derivation of the splitting.* $\mathbf L_{\rm eff}\cdot\mathbf S = \frac12[j(j+1) - l(l+1) - s(s+1)]$ with $l=1$, $s=\frac12$: for $j = \frac32$ it is $\frac12$, for $j=\frac12$ it is $-1$. So $H_{\rm SO} = -\lambda\mathbf L_{\rm eff}\cdot\mathbf S$ gives $-\frac\lambda2$ (quartet) and $+\lambda$ (doublet); the splitting is $\frac32\lambda$. ✓

## References for this appendix

- M. S. Dresselhaus, G. Dresselhaus and A. Jorio, *Group Theory: Application to the Physics of Condensed Matter* (Springer, 2008).
- C. J. Bradley and A. P. Cracknell, *The Mathematical Theory of Symmetry in Solids* (Oxford University Press, 1972).
- M. Sigrist and K. Ueda, *Rev. Mod. Phys.* **63**, 239 (1991) — symmetry classification of unconventional superconducting states.
- The Bilbao Crystallographic Server (character tables, little groups, site symmetries) — use it to check conventions.
