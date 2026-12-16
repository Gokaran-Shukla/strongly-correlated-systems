# Chapter 23 — Geometric frustration: triangular, kagome, pyrochlore and Kitaev

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch23-frustration/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch23-frustration/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Measure frustration with the Curie-Weiss temperature and the frustration parameter $f = \vert\Theta_{CW}\vert/T_N$, and derive $\Theta_{CW}$ for any lattice.
    - Rewrite the Heisenberg model on corner-sharing lattices as a sum of squares (the triangle and tetrahedron rules), count the ground states with Maxwell's argument and show why kagome and pyrochlore have an extensive ground-state manifold.
    - Use the Luttinger-Tisza method, and see that the flat bands of $J(\mathbf k)$ on kagome and pyrochlore are the same linear algebra as the electronic flat bands of [Chapter 2](ch02-lattices-test-beds.md).
    - Explain order by disorder (kagome coplanarity, the $J_1$-$J_2$ square lattice), the Coulomb phase with its pinch points, spin ice and its emergent magnetic monopoles.
    - Solve the key structure of the Kitaev honeycomb model (conserved fluxes, Majorana energy) and connect it to $\alpha$-RuCl$_3$; place herbertsmithite, Mn$_3$Sn, Fe$_3$Sn$_2$ and the pyrochlore oxides on the frustration map.
    - Run classical Monte Carlo, Luttinger-Tisza and small-cluster exact diagonalisation codes and read their numbers.

**Prerequisites:** Chapters [2](ch02-lattices-test-beds.md), [7](ch07-strong-coupling.md), [9](ch09-mean-field.md), [10](ch10-exact-diagonalisation.md), [11](ch11-quantum-monte-carlo.md), [22](ch22-quantum-magnetism.md) · **Lab:** `code/labs/ch23_frustration.py` · **Test beds:** kagome (herbertsmithite, Mn$_3$Sn, Fe$_3$Sn$_2$), triangular, $J_1$-$J_2$ square, pyrochlore (Dy$_2$Ti$_2$O$_7$, Ho$_2$Ti$_2$O$_7$, pyrochlore iridates), honeycomb Kitaev ($\alpha$-RuCl$_3$)

Conventions: $k_B = \hbar = 1$. The Heisenberg model is written $H = \sum_{\langle ij\rangle} J_{ij}\,\mathbf S_i\cdot\mathbf S_j$, so $J>0$ is antiferromagnetic (AFM). Each bond is counted once in $\sum_{\langle ij\rangle}$; in $\frac12\sum_{ij}$ both orders are counted. Classical spins are unit vectors ($\vert\mathbf S\vert = 1$) unless a spin length $S$ is written explicitly. The coordination number is $z$. The kagome lattice has lattice constant $a = 1$ and nearest-neighbour distance $1/2$, as in `scslib`.

---

## 23.1 What frustration is

### 23.1.1 Competing bonds

A spin system is *frustrated* when no configuration minimises the energy of every bond at the same time. The simplest example is three Ising spins $\sigma_i = \pm1$ on a triangle with $H = J(\sigma_1\sigma_2 + \sigma_2\sigma_3 + \sigma_3\sigma_1)$, $J>0$. Each bond wants antiparallel spins, but around an odd loop that is impossible: at least one bond is always "unhappy". Of the $2^3 = 8$ states, the two fully polarised ones have energy $+3J$ and the other six all have energy $-J$. The ground state is **six-fold degenerate** instead of two-fold (time reversal). This degeneracy, multiplied over a lattice, is the source of everything in this chapter.

Toulouse made this precise: a plaquette is frustrated if $\prod_{\langle ij\rangle\in p}\mathrm{sgn}(-J_{ij})<0$; for a uniform AFM every odd loop is frustrated. This is **geometric frustration**: the frustration comes from the lattice, not from disorder. The triangular, kagome and pyrochlore lattices are built from triangles. A second kind, **exchange frustration**, comes from competing couplings on an unfrustrated lattice (the $J_1$-$J_2$ square lattice, Section 23.7) or from bond-dependent anisotropic couplings (the Kitaev model, Section 23.8), where different bonds want the spin pointing along different axes.

### 23.1.2 The Curie-Weiss temperature

At high temperature every magnet is a paramagnet with susceptibility $\chi(T) = C/(T-\Theta_{CW})$. Let us derive $\Theta_{CW}$ for the Heisenberg model in a uniform field $\mathbf h$, $H = \sum_{\langle ij\rangle}J_{ij}\mathbf S_i\cdot\mathbf S_j - \mathbf h\cdot\sum_i\mathbf S_i$, using the molecular-field approximation, which gives the exact leading $1/T$ correction to the Curie law.

**Step 1.** A free spin $S$ in a field $\mathbf h$ at high $T$ has $\langle\mathbf S\rangle = \chi_0\mathbf h$ with

$$
\chi_0 = \frac{S(S+1)}{3T},
$$

because $\langle S^z\rangle = \mathrm{Tr}\,S^z e^{\beta h S^z}/\mathrm{Tr}\,e^{\beta hS^z} \approx \beta h\,\mathrm{Tr}(S^z)^2/(2S+1) = \beta h\,S(S+1)/3$.

**Step 2.** In the molecular field each spin feels $\mathbf h_{\rm eff} = \mathbf h - \sum_j J_{ij}\langle\mathbf S_j\rangle$. For a uniform magnetisation $\mathbf m = \langle\mathbf S_i\rangle$ and $z$ neighbours with coupling $J$:

$$
\mathbf m = \chi_0\,(\mathbf h - zJ\,\mathbf m)\quad\Longrightarrow\quad \mathbf m = \frac{\chi_0}{1+zJ\chi_0}\,\mathbf h .
$$

**Step 3.** Insert $\chi_0$:

$$
\chi = \frac{S(S+1)/3}{T + zJS(S+1)/3}
\equiv \frac{C}{T - \Theta_{CW}},\qquad
\boxed{\Theta_{CW} = -\frac{zJ\,S(S+1)}{3}}
\tag{23.1}
$$

For a lattice with several couplings, $zJ\to\sum_j J_{ij}$. For classical unit vectors replace $S(S+1)\to1$. A negative $\Theta_{CW}$ signals AFM interactions; $\vert\Theta_{CW}\vert$ measures the overall interaction scale. The same result follows exactly from the first term of the high-temperature series, $\chi T/C = 1 + \Theta_{CW}/T + O(T^{-2})$.

Examples for spin-1/2 ($S(S+1) = 3/4$): square ($z=4$) $\Theta_{CW} = -J$; kagome ($z=4$) $\Theta_{CW} = -J$; triangular ($z=6$) and pyrochlore ($z=6$) $\Theta_{CW} = -3J/2$.

### 23.1.3 The frustration parameter

In an unfrustrated antiferromagnet, mean-field theory predicts ordering at $T_N^{\rm MF} = \vert\Theta_{CW}\vert$ (for a bipartite lattice, Eq. (23.1) with $J\to-J$ in the staggered channel). Fluctuations lower $T_N$ by a factor of order one in 3D. In a frustrated magnet the molecular field cannot be satisfied on all bonds and $T_N$ is pushed far below $\vert\Theta_{CW}\vert$. Ramirez defined the empirical **frustration parameter**

$$
f = \frac{\vert\Theta_{CW}\vert}{T_N}.
\tag{23.2}
$$

Values $f\lesssim 3$ are ordinary; $f\gtrsim10$ signals strong frustration; $f\to\infty$ (no order down to the lowest temperatures reached) is where spin liquids are sought ([Chapter 24](ch24-spin-liquids.md)). The window $T_N < T < \vert\Theta_{CW}\vert$ is the **cooperative paramagnet** (or classical spin liquid): spins are strongly correlated but not ordered.

!!! example "Kagome check"
    Herbertsmithite ZnCu$_3$(OH)$_6$Cl$_2$ is a spin-1/2 kagome antiferromagnet with a nearest-neighbour exchange of order $J\sim 15$-$20$ meV (about 170-230 K) and no magnetic order down to tens of millikelvin, so $f$ is larger than $10^3$. Mn$_3$Sn, a kagome metal, orders already at $T_N\approx 420$ K in a $120^\circ$ structure: its frustration is relieved by further-neighbour, anisotropic and Dzyaloshinskii-Moriya couplings. Fe$_3$Sn$_2$ is a kagome *ferromagnet*: with $J<0$ the triangles are not frustrated at all. The lattice is the same; the sign and range of the couplings decide.

!!! warning "Common mistake"
    $\Theta_{CW}$ from a fit depends on the fitting window. Fits must be made well above $\vert\Theta_{CW}\vert$, after subtracting core diamagnetism and van Vleck terms, and they mix all couplings into one number. Never read a large $f$ as proof of a spin liquid; disorder, small anisotropies and slow dynamics (spin freezing) all matter.

---

## 23.2 Cluster rules: triangles and tetrahedra

### 23.2.1 Writing the Hamiltonian as a sum of squares

Consider a lattice made of **corner-sharing clusters** $c$ of $q$ sites, such that (i) every nearest-neighbour bond belongs to exactly one cluster and (ii) every site belongs to exactly two clusters. Kagome is made of corner-sharing triangles ($q = 3$); pyrochlore of corner-sharing tetrahedra ($q=4$). Define the total spin of a cluster

$$
\mathbf S_c = \sum_{i\in c}\mathbf S_i .
$$

**Step 1.** Square it:

$$
\mathbf S_c^2 = \sum_{i\in c}\mathbf S_i^2 + 2\sum_{i<j\in c}\mathbf S_i\cdot\mathbf S_j
= qS^2 + 2\sum_{i<j\in c}\mathbf S_i\cdot\mathbf S_j ,
$$

where $\mathbf S_i^2 = S^2$ for classical spins (for quantum spins, $S(S+1)$).

**Step 2.** Because every bond belongs to exactly one cluster, $\sum_{\langle ij\rangle} = \sum_c\sum_{i<j\in c}$, hence

$$
\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j = \frac12\sum_c\left(\mathbf S_c^2 - qS^2\right).
$$

**Step 3.** The number of clusters is $N_c = 2N/q$ (each site is in two clusters, each cluster has $q$ sites). Therefore

$$
\boxed{H = \frac J2\sum_c\mathbf S_c^2 - J N S^2}
\tag{23.3}
$$

for the classical model (replace $S^2\to S(S+1)$ in the constant for quantum spins).

**Step 4.** For $J>0$ every term is non-negative, so the classical ground-state energy is $E_0 = -JNS^2$, reached by **every** configuration with

$$
\mathbf S_c = 0\quad\text{on every triangle (kagome) or tetrahedron (pyrochlore).}
\tag{23.4}
$$

This is the **triangle rule** (kagome: three spins at $120^\circ$ in a plane) and the **tetrahedron rule** (pyrochlore: four spins summing to zero, which leaves more freedom: two pairs of antiparallel spins with arbitrary relative angle are one example). For unit vectors, $E_0/N = -J$ on both lattices; the lab finds $e(T_{\min}) = -0.9977J$ (kagome) and $-0.9982J$ (pyrochlore) at $T = 0.0025J$, approaching $-J$ linearly in $T$.

Equation (23.3) explains why frustration produces degeneracy: the energy depends only on $N_c$ cluster vectors, while the configuration has $N$ spins. A local constraint, not a global order, defines the ground state.

### 23.2.2 Edge-sharing triangles: the triangular lattice

On the triangular lattice each bond belongs to **two** triangles (one up, one down), and there are $2N$ triangles. Repeating Step 2 with this double counting,

$$
\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j = \frac14\sum_\Delta\left(\mathbf S_\Delta^2 - 3S^2\right),\qquad
H = \frac J4\sum_\Delta\mathbf S_\Delta^2 - \frac32 JNS^2 .
\tag{23.5}
$$

Setting $\mathbf S_\Delta = 0$ on all up *and* down triangles fixes the state completely up to a global rotation: the three-sublattice $120^\circ$ Néel state with $E_0/N = -\tfrac32J$. The constraints now outnumber the degrees of freedom (Section 23.3), so the triangular lattice orders. This is why the triangular lattice is "frustrated but ordered" both classically and for spin 1/2.

### 23.2.3 Quantum bounds from the same identity

The identity (23.3) also gives rigorous lower bounds for quantum spins. For spin 1/2, three spins on a triangle have total spin $S_\Delta\in\{1/2, 3/2\}$, so $\mathbf S_\Delta^2 = S_\Delta(S_\Delta+1)\ge 3/4$. On kagome:

$$
\frac{E_0}{N}\ \ge\ \frac J2\cdot\frac{2}{3}\cdot\frac34 - \frac34 J = -\frac J2 .
\tag{23.6}
$$

The lab's 18-site cluster gives $E_0/N = -0.447126J$, above the bound, as it must be. Large-scale DMRG gives about $-0.438J$ for the infinite lattice [Yan, Huse and White 2011]. The bound cannot be saturated, because $S_\Delta = 1/2$ on every triangle is impossible when triangles share spins; this impossibility is the quantum version of frustration.

---

## 23.3 Counting ground states

### 23.3.1 Maxwell counting

Moessner and Chalker estimated the dimension of the ground-state manifold by counting degrees of freedom minus constraints, as Maxwell did for the rigidity of frames.

* **Degrees of freedom.** An $n$-component unit vector has $n-1$ free parameters, so $F = N(n-1)$.
* **Constraints.** Each cluster imposes $\mathbf S_c = 0$, that is $n$ equations, so $K = nN_c = 2nN/q$.
* **Estimate.** $D = F - K$.

$$
D = N(n-1) - \frac{2nN}{q}.
\tag{23.7}
$$

| lattice | $q$ | Heisenberg ($n=3$) | XY ($n = 2$) | Ising ($n=1$) |
|---|---|---|---|---|
| triangular (edge sharing, $K = 2N\cdot n$) | 3 | $D = -4N$: ordered | $D = -3N$: ordered | finite entropy |
| kagome | 3 | $D = 0$: marginal | $D = -N/3$ | finite entropy |
| pyrochlore | 4 | $D = N/2$: extensive | $D = 0$: marginal | finite entropy |

For Heisenberg pyrochlore the ground-state manifold has an **extensive number of continuous zero modes**. Kagome is marginal: the count gives zero, yet there are still extensively many ground states, because the constraints are not all independent in special (coplanar) configurations. Counting is a heuristic (constraints can be dependent), but it predicts the right behaviour for all the cases here and the lab confirms it through the specific heat.

### 23.3.2 Kagome ground states: coplanar states and three-colourings

Take a coplanar kagome ground state. Each triangle has three spins at $120^\circ$, so every spin points along one of three directions, which we label A, B, C. The triangle rule says each triangle has one A, one B, one C. The number of such labelings is the number of **three-colourings** of the kagome lattice, equivalently of the bonds of the honeycomb lattice (kagome sites sit on honeycomb bonds), a problem solved exactly by Baxter; it grows exponentially with $N$. Two simple members are the $\mathbf q = 0$ state (each sublattice one colour) and the $\sqrt3\times\sqrt3$ state.

Between these coplanar states there are continuous paths. Take a closed loop of alternating A and B spins (the shortest is a hexagon). Rotating all its A and B spins by the same angle about the C axis keeps every triangle's sum zero, because each triangle touched by the loop contains one A, one B and the C spin on the rotation axis. These are the **weathervane modes**. They cost no energy, so the manifold is connected and continuous, even though the naive count $D$ is zero.

### 23.3.3 Ising versions: finite entropy

For Ising spins ($n=1$) the constraint $\sum_{i\in c}\sigma_i = 0$ cannot hold for odd $q$, and for $q=3$ the rule becomes "two up and one down or vice versa" (energy $-J$ per triangle). The ground states form a finite fraction of all states: the residual entropy per spin is $\ln 2$ times a number between 0 and 1. Wannier found $S_0\approx0.338$ per spin for the triangular Ising AFM; the pyrochlore Ising problem with "two in, two out" is spin ice (Section 23.6), with Pauling's entropy $\tfrac12\ln\tfrac32\approx0.2027$.

---

## 23.4 The Luttinger-Tisza method and its flat bands

### 23.4.1 Derivation

Write a general bilinear Heisenberg model on a lattice with Bravais vectors $\mathbf R$ and basis sites $a$ at $\mathbf b_a$:

$$
H = \frac12\sum_{\mathbf R a,\mathbf R' b}J_{ab}(\mathbf R'-\mathbf R)\,\mathbf S_{\mathbf R a}\cdot\mathbf S_{\mathbf R'b}.
$$

**Step 1 (Fourier transform).** With $N_{\rm cell}$ unit cells and

$$
\mathbf S_a(\mathbf k) = \frac{1}{\sqrt{N_{\rm cell}}}\sum_{\mathbf R}e^{-i\mathbf k\cdot(\mathbf R+\mathbf b_a)}\mathbf S_{\mathbf Ra},\qquad
J_{ab}(\mathbf k) = \sum_{\boldsymbol\delta_{ab}}J_{ab}\,e^{i\mathbf k\cdot\boldsymbol\delta_{ab}},
$$

where $\boldsymbol\delta_{ab}$ runs over the bond vectors from an $a$ site to its $b$ neighbours, the Hamiltonian becomes

$$
H = \frac12\sum_{\mathbf k}\sum_{ab}J_{ab}(\mathbf k)\,\mathbf S_a(\mathbf k)^*\cdot\mathbf S_b(\mathbf k).
\tag{23.8}
$$

$J(\mathbf k)$ is a Hermitian $n_b\times n_b$ matrix, exactly the Bloch Hamiltonian of a tight-binding model with hopping $-t\to J$. In `scslib`, `lat.bands(ks, t=-J)` returns its eigenvalues $\lambda_\nu(\mathbf k)$.

**Step 2 (relax the constraint).** The true ("strong") constraint is $\vert\mathbf S_i\vert = 1$ on every site. Replace it by the "weak" constraint $\sum_i\vert\mathbf S_i\vert^2 = N$, which by Parseval is $\sum_{\mathbf k a}\vert\mathbf S_a(\mathbf k)\vert^2 = N$. Minimising a quadratic form on a sphere gives its smallest eigenvalue:

$$
H\ \ge\ \frac{\lambda_{\min}}{2}\sum_{\mathbf k a}\vert\mathbf S_a(\mathbf k)\vert^2 = \frac{N\lambda_{\min}}{2},\qquad
\lambda_{\min} = \min_{\mathbf k,\nu}\lambda_\nu(\mathbf k).
\tag{23.9}
$$

**Step 3 (check the strong constraint).** If a linear combination of eigenvectors at $\lambda_{\min}$ gives unit-length spins on every site, it is an exact ground state and $E_0 = N\lambda_{\min}/2$. On a Bravais lattice ($n_b = 1$) this always works: the planar spiral $\mathbf S_{\mathbf R} = \hat x\cos(\mathbf Q\cdot\mathbf R) + \hat y\sin(\mathbf Q\cdot\mathbf R)$ built from $\pm\mathbf Q$ has unit length everywhere. On non-Bravais lattices the bound may not be reached; then Eq. (23.9) is only a lower bound and one needs generalised LT (adding site-dependent Lagrange multipliers) or numerics.

**Triangular lattice.** $J(\mathbf k) = 2J\sum_{i=1}^3\cos(\mathbf k\cdot\mathbf a_i)$ with $\mathbf a_1 = (1,0)$, $\mathbf a_2 = (\tfrac12,\tfrac{\sqrt3}{2})$, $\mathbf a_3 = \mathbf a_2-\mathbf a_1$. At $\mathbf K = (4\pi/3, 0)$ the three phases are $4\pi/3$, $2\pi/3$, $-2\pi/3$, all with cosine $-1/2$, so $\lambda_{\min} = -3J$ and $E_0/N = -\tfrac32J$: the $120^\circ$ spiral, in agreement with Eq. (23.5). The lab finds $\lambda_{\min} = -3.000000J$ at $\vert\mathbf k\vert = 4.1888 = 4\pi/3$.

### 23.4.2 Flat bands from corner sharing

For a corner-sharing lattice, define the site-cluster **incidence matrix** $M_{ic} = 1$ if site $i$ belongs to cluster $c$, else 0. Then

$$
(MM^T)_{ij} = \sum_c M_{ic}M_{jc} =
\begin{cases} 2 & i = j\ \ (\text{two clusters per site})\\ 1 & i,j \text{ nearest neighbours}\\ 0 & \text{otherwise,}\end{cases}
$$

so the nearest-neighbour coupling matrix is

$$
\boxed{J_{ij} = J\left[(MM^T)_{ij} - 2\delta_{ij}\right]}
\tag{23.10}
$$

which is Eq. (23.3) in matrix form. In $\mathbf k$ space $M(\mathbf k)$ is an $n_b\times n_c$ matrix ($n_c = 2$ clusters per unit cell: one up and one down triangle or tetrahedron). $M(\mathbf k)M(\mathbf k)^\dagger$ is positive semi-definite with rank at most $n_c = 2$, so it has at least $n_b - 2$ zero eigenvalues at **every** $\mathbf k$:

* kagome: $n_b = 3$, one **flat band** at $\lambda = -2J$;
* pyrochlore: $n_b = 4$, **two flat bands** at $\lambda = -2J$.

These are the minimum of $J(\mathbf k)$, so $E_0/N \ge -J$, and since triangle/tetrahedron-rule states reach $-J$, the LT bound is exact here, with an enormous degeneracy: any state whose Fourier components live entirely in the flat bands and satisfies the strong constraint is a ground state. The flat bands are the LT image of the constraint $M^T\mathbf S = 0$, i.e. $\mathbf S_c = 0$.

The nonzero eigenvalues of $MM^\dagger$ equal those of the $2\times2$ matrix $M^\dagger M$, which is the hopping matrix of the lattice of cluster centres (honeycomb for kagome, diamond for pyrochlore) plus $q$ on the diagonal. For kagome this gives

$$
\lambda_{\pm}(\mathbf k) = J\left[1\pm\sqrt{3+2\sum_{i=1}^{3}\cos(\mathbf k\cdot\mathbf a_i)}\right],\qquad \lambda_0 = -2J ,
\tag{23.11}
$$

with $\lambda_+ = 4J$ at $\Gamma$, the Dirac crossing $\lambda_\pm = J$ at K and the saddle points $0$ and $2J$ at M. At $\Gamma$ the square root equals 3 and $\lambda_- = -2J$: the dispersive band **touches** the flat band. This quadratic band touching is forced by the rank drop of $M^\dagger M(\mathbf 0)$, whose eigenvector $(1,-1)$ (up minus down triangle) annihilates the constraint. The same touching appears in the electronic kagome band structure: Eq. (23.11) with $J\to-t$ is the kagome tight-binding spectrum of [Chapter 2](ch02-lattices-test-beds.md) (flat band at $+2t$, Dirac point at $-t$, van Hove points at $0$ and $-2t$). Mielke's line-graph construction is the electronic version of this argument, and it is why flat bands appear in kagome metals (Fe$_3$Sn$_2$, CoSn, FeGe) as well as in kagome magnets.

![Luttinger-Tisza eigenvalues: kagome (one flat band at -2J touching at Gamma), pyrochlore (two flat bands), and the J1-J2 square-lattice minimum](../figures/ch23/luttinger_tisza.png)

### 23.4.3 The localised hexagon mode

The flat band has a real-space eigenvector localised on one hexagon: amplitudes $v_i = +1,-1,+1,-1,+1,-1$ around the hexagon and zero elsewhere. Check $(Av)_i$ with $A$ the adjacency matrix:

* a hexagon site has two hexagon neighbours with the opposite sign, so $(Av)_i = -2v_i$;
* a site outside the hexagon that touches it belongs to a triangle with two *consecutive* hexagon sites, amplitudes $+1$ and $-1$, so $(Av)_i = 0 = -2v_i$.

Hence $Av = -2v$. For electrons ($H = -tA$) this is the compact localised state at $E = +2t$; for spins it is the profile of the weathervane mode: the deviation $\delta\mathbf S_i\propto v_i\,(\hat{\mathbf C}\times\mathbf S_i)$ on an A-B hexagon. There is one hexagon per unit cell. On a torus the $N_{\rm cell}$ hexagon states have one linear dependence (a suitably signed sum of all of them vanishes), and two extra loop states winding around the torus make up the count; together they give the $N_{\rm cell}$ flat-band states plus the one extra state of the band touching at $\Gamma$ [Bergman, Wu and Balents 2008].

!!! tip "One matrix, two problems"
    When you meet a lattice built from corner-sharing simplices (kagome, pyrochlore, checkerboard, hyperkagome, the Lieb-like "decorated" lattices), write $J = MM^T - 2$ and count the rank. The same matrix gives the electronic flat bands of the hopping model with the opposite sign. Kagome metals and kagome magnets share this linear algebra.

### 23.4.4 $J_1$-$J_2$ square lattice

On the square lattice with nearest ($J_1$) and diagonal ($J_2$) couplings,

$$
J(\mathbf k) = 2J_1(\cos k_x + \cos k_y) + 4J_2\cos k_x\cos k_y .
$$

At $(\pi,\pi)$: $\lambda = -4J_1 + 4J_2$ (Néel). At $(\pi,0)$: $\lambda = -4J_2$ (stripe, or columnar). The two cross at $J_2 = J_1/2$; the lab confirms numerically that $\lambda_{\min} = \min(-4J_1+4J_2,\ -4J_2)$ on a $64\times64$ grid. At exactly $J_2 = J_1/2$ the minimum is degenerate along the whole lines $k_x = \pi$ and $k_y = \pi$: a line degeneracy, the hallmark of maximal frustration in this model. For $J_2 > J_1/2$ the classical ground state has more freedom than the LT spiral suggests: the two interpenetrating Néel sublattices (A and B, each coupled only by $J_2$) are decoupled at the mean-field level, so their relative angle is free. Fluctuations fix it (Section 23.5.3).

---

## 23.5 Order by disorder

### 23.5.1 The free-energy argument

Suppose the ground-state manifold contains states $\alpha$ not related by symmetry. At low $T$ expand around each:

$$
H \approx E_0 + \frac12\sum_n \omega_n^{(\alpha)}\,x_n^2 + \dots,
$$

with $x_n$ the normal coordinates of small deviations. The classical partition function restricted to the neighbourhood of $\alpha$ is

$$
Z_\alpha \propto e^{-\beta E_0}\prod_n\int dx_n\,e^{-\beta\omega_n^{(\alpha)}x_n^2/2} = e^{-\beta E_0}\prod_n\sqrt{\frac{2\pi T}{\omega_n^{(\alpha)}}},
$$

so

$$
F_\alpha = E_0 - \frac{N_{\rm modes}T}{2}\ln(2\pi T) + \frac T2\sum_n\ln\omega_n^{(\alpha)} .
\tag{23.12}
$$

The state with the **softest spectrum** (smallest $\sum_n\ln\omega_n$) has the lowest free energy: entropy selects it. This is **order by disorder** [Villain, Bidaux, Carton and Conte 1980]. Quantum fluctuations do the same through the zero-point energy $\frac12\sum_n\omega_n^{(\alpha)}$ of linear spin waves ([Chapter 22](ch22-quantum-magnetism.md)), which may select a different state.

If some $\omega_n^{(\alpha)} = 0$ at harmonic order, the Gaussian integral diverges and one must go to quartic order. For a mode with $H\approx a x^4$:

$$
\int dx\,e^{-\beta a x^4} = \Gamma(5/4)\,2\,(\beta a)^{-1/4}\propto T^{1/4},
$$

compared with $T^{1/2}$ for a quadratic mode. At low $T$, $T^{1/4}\gg T^{1/2}$: a quartic mode carries far more phase space. **States with more zero modes win.**

### 23.5.2 Kagome: coplanarity and the 11/12 specific heat

Chalker, Holdsworth and Shender showed that every coplanar kagome ground state has one zero-frequency harmonic mode per triangle pair, i.e. $N/3$ zero modes forming a flat band of spin waves (the weathervane modes, Section 23.3.2), and that these modes are quartic. A generic non-coplanar ground state has fewer soft modes. Therefore:

**Step 1 (equipartition).** Each quadratic mode contributes $T/2$ to the energy, each quartic mode $T/4$ (from $\langle a x^4\rangle = T/4$ for a $x^4$ potential, by the same scaling argument as the virial theorem).

**Step 2 (count).** There are $2N$ modes in total ($N$ unit vectors, two angles each). In a coplanar state $N/3$ are quartic and $2N - N/3 = 5N/3$ quadratic.

**Step 3 (specific heat).**

$$
\frac{E - E_0}{N} = \frac{5}{3}\cdot\frac T2 + \frac13\cdot\frac T4 = \frac{11}{12}\,T
\quad\Longrightarrow\quad
\boxed{\frac{C}{N} = \frac{11}{12}}
\tag{23.13}
$$

compared with $C/N = 1$ for an ordinary (square-lattice) antiferromagnet. The deficit $1/12$ is a thermodynamic fingerprint of the selection of coplanar states.

**Pyrochlore.** By Eq. (23.7) the manifold has $D = N/2$ true zero modes (flat at all orders along the manifold, so they contribute nothing to $E-E_0$ as $T\to0$). The remaining $2N - N/2 = 3N/2$ modes are quadratic:

$$
\frac CN = \frac12\cdot\frac32 = \frac34 .
\tag{23.14}
$$

Moessner and Chalker showed that on pyrochlore the zero modes are so numerous that no state is selected: the classical Heisenberg pyrochlore antiferromagnet stays disordered down to $T = 0$, a **classical spin liquid**.

The lab measures these exponents with Monte Carlo ([Lab 23](#lab-23-frustration-in-numbers)): the low-$T$ estimate $C_{\rm eq} = (e - e_0)/T$ is $0.997$, $0.998$, $0.986$ (square), $0.938$, $0.924$, $0.931$ (kagome) and $0.725$, $0.720$, $0.719$ (pyrochlore) at $T = 0.01, 0.005, 0.0025J$, close to $1$, $11/12 = 0.917$ and $3/4$.

**Which coplanar state?** The harmonic analysis does not distinguish between coplanar states. Anharmonic (and, for quantum spins, $1/S$) corrections favour the $\sqrt3\times\sqrt3$ pattern of correlations; for the classical model this selection is extremely weak and develops only at very low temperature [Huse and Rutenberg 1992]. In materials, small further-neighbour couplings decide: in Problem 23.5 you show that an AFM $J_2$ selects $\mathbf q = 0$ and a FM $J_2$ selects $\sqrt3\times\sqrt3$.

### 23.5.3 $J_1$-$J_2$ square lattice: collinear selection

For $J_2 > J_1/2$, take the two Néel sublattices A and B with staggered moments $\mathbf n_A$, $\mathbf n_B$ at angle $\theta$. The classical energy is independent of $\theta$, because the $J_1$ field from the four B neighbours of an A site cancels (two point along $\mathbf n_B$, two along $-\mathbf n_B$). Fluctuations break this: a small deviation of the B spins around an A site no longer cancels, and integrating it out at second order in $J_1$ produces an effective biquadratic coupling

$$
E_{\rm eff}(\theta) = -\gamma\,\frac{J_1^2}{J_2}\,(\mathbf n_A\cdot\mathbf n_B)^2,\qquad\gamma>0 ,
\tag{23.15}
$$

with a dimensionless $\gamma$ of thermal ($\gamma\propto T/J_2$) or quantum (relative size $\propto1/S$) origin [Henley 1989]. It is minimised by $\theta = 0$ or $\pi$: the **collinear stripe states** with wave vectors $(\pi,0)$ or $(0,\pi)$. The choice between them breaks the lattice $C_4$ rotation down to $C_2$: an Ising-nematic order that survives in 2D at finite temperature even though spin rotation symmetry cannot break (Chandra, Coleman and Larkin). This is the spin origin of nematicity discussed for iron pnictides in [Chapter 21](ch21-nematic-intertwined.md).

The sign follows from a short argument. Let the B spins fluctuate transversely, $\mathbf S_B = \mathbf n_B + \delta\mathbf S_B$ with $\delta\mathbf S_B\perp\mathbf n_B$ and variance $\sigma^2$ per transverse component ($\sigma^2\propto T/J_2$ thermally). The static parts of the $J_1$ field on an A site cancel, leaving a fluctuating field $\mathbf h = J_1\sum_B(\pm)\delta\mathbf S_B$. Only the component of $\mathbf h$ perpendicular to $\mathbf n_A$ can tilt the A spin, whose stiffness is set by its $J_2$ molecular field; second-order perturbation theory lowers the energy by $\propto\langle\vert\mathbf h_\perp\vert^2\rangle/J_2$. The plane of $\delta\mathbf S_B$ is perpendicular to $\mathbf n_B$; the projection of $\mathbf n_A$ onto that plane has length $\sin\theta$, so the variance of $\delta\mathbf S_B\cdot\mathbf n_A$ is $\sigma^2\sin^2\theta$ and

$$
\langle\vert\mathbf h_\perp\vert^2\rangle\ \propto\ J_1^2\left(2\sigma^2 - \sigma^2\sin^2\theta\right) = J_1^2\sigma^2\left(1+\cos^2\theta\right).
$$

The energy gain is largest for $\cos^2\theta = 1$, and its $\theta$ dependence is exactly the biquadratic form (23.15), with $\gamma\propto\sigma^2\propto T/J_2$. Collinear sublattices let *both* transverse fluctuations of B act as torques on A; a perpendicular arrangement wastes one of them. Problem 23.7 makes this estimate quantitative for one A spin.

!!! note "Quantum $J_1$-$J_2$ model"
    For spin 1/2, Néel order is destroyed already for $J_2/J_1\gtrsim0.4$, and stripe order sets in for $J_2/J_1\gtrsim0.6$. The intermediate window has no magnetic order; whether it is a plaquette valence-bond solid, a gapless spin liquid or both (in sub-windows) is still debated, with DMRG, tensor-network and variational studies giving partly different answers. Li$_2$VOSiO$_4$ is an early material realisation in the stripe regime [Melzi *et al.* 2000].

---

## 23.6 The Coulomb phase, spin ice and emergent gauge fields

### 23.6.1 A divergence-free field from the tetrahedron rule

The centres of the pyrochlore tetrahedra form a diamond lattice, and every pyrochlore site is the midpoint of a diamond bond. Orient each diamond bond from its up-tetrahedron end to its down-tetrahedron end with unit vector $\hat{\mathbf e}_i$. For each spin component $\alpha$ define a lattice vector field living on the diamond bonds,

$$
\mathbf B^\alpha(\mathbf r_i) = S_i^\alpha\,\hat{\mathbf e}_i .
$$

The lattice divergence at the centre of an up tetrahedron (all four bonds point outward) is $\sum_{i\in c}S_i^\alpha$; at a down tetrahedron (all four point inward) it is $-\sum_{i\in c}S_i^\alpha$. The tetrahedron rule (23.4) is therefore

$$
\nabla\cdot\mathbf B^\alpha = 0\quad\text{for}\ \alpha = x,y,z .
\tag{23.16}
$$

The ground-state manifold is the set of divergence-free ("magnetic") fields: a **Gauss law** emerges from frustration. A divergence-free field can be written as a curl, $\mathbf B = \nabla\times\mathbf A$, so the low-energy theory has a U(1) gauge redundancy $\mathbf A\to\mathbf A+\nabla\chi$.

### 23.6.2 Entropic free energy and pinch points

Coarse-grain $\mathbf B$ over many tetrahedra. Most microscopic ground states have a small coarse-grained field, because a large field requires many spins to align and that costs entropy. The simplest free energy consistent with this is Gaussian:

$$
\beta F[\mathbf B] = \frac{K}{2}\int d^3r\,\vert\mathbf B(\mathbf r)\vert^2 ,\qquad \nabla\cdot\mathbf B = 0 ,
\tag{23.17}
$$

with an entropic stiffness $K$ of order one per tetrahedron. Now derive the correlation function.

**Step 1.** In Fourier space the constraint reads $\mathbf q\cdot\mathbf B(\mathbf q) = 0$: only the components perpendicular to $\mathbf q$ fluctuate.

**Step 2.** Without the constraint, equipartition gives $\langle B_\mu(\mathbf q)B_\nu(-\mathbf q)\rangle = K^{-1}\delta_{\mu\nu}$. Projecting onto the transverse subspace with $P_{\mu\nu}(\mathbf q) = \delta_{\mu\nu} - q_\mu q_\nu/q^2$:

$$
\boxed{\langle B_\mu(\mathbf q)B_\nu(-\mathbf q)\rangle = \frac1K\left(\delta_{\mu\nu} - \frac{q_\mu q_\nu}{q^2}\right)}
\tag{23.18}
$$

**Step 3 (pinch points).** Equation (23.18) is non-analytic at $\mathbf q = 0$: its value depends on the direction of $\mathbf q$ but not on its length. For example $\langle B_xB_x\rangle$ is $1/K$ for $\mathbf q\parallel\hat y$ and $0$ for $\mathbf q\parallel\hat x$. Since spin correlations at wave vectors near reciprocal-lattice vectors $\mathbf G$ map onto $\mathbf B$ correlations near $\mathbf q = 0$, the neutron structure factor shows bow-tie shaped **pinch points** at certain $\mathbf G$, with a width limited only by the density of defects (violations of the Gauss law) [Isakov, Gregor, Moessner and Sondhi 2004; Henley 2005].

**Step 4 (real space).** Fourier transforming the transverse projector gives the field of a dipole:

$$
\langle B_\mu(\mathbf r)B_\nu(\mathbf 0)\rangle\ \propto\ \frac{3\hat r_\mu\hat r_\nu - \delta_{\mu\nu}}{r^3}\qquad(r\to\infty),
\tag{23.19}
$$

so spin correlations decay as a power law $r^{-3}$, not exponentially, even though there is no order. This state is the **Coulomb phase** [Henley 2010]. In LT language the pinch points come from the touching of the flat bands with the dispersive band at $\Gamma$ (Section 23.4.2): the projector onto the flat bands is non-analytic exactly there.

### 23.6.3 Spin ice

In Dy$_2$Ti$_2$O$_7$ and Ho$_2$Ti$_2$O$_7$ the rare-earth moments are large ($\sim10\,\mu_B$) and the crystal field forces them to point along the local $\langle111\rangle$ axis joining the centres of the two tetrahedra they share [Harris, Bramwell, McMorrow, Zeiske and Godfrey 1997]. Write $\mathbf S_i = \sigma_i\hat{\mathbf e}_i$ with $\sigma_i = +1$ if the moment points into its up tetrahedron.

**Step 1 (local geometry).** The four unit vectors from the centre of a regular tetrahedron to its corners have mutual scalar products $-1/3$ (e.g. $(1,1,1)\cdot(1,-1,-1)/3 = -1/3$). The local "in" axes of the four sites of an up tetrahedron are minus these vectors, so $\hat{\mathbf e}_i\cdot\hat{\mathbf e}_j = -1/3$ as well.

**Step 2 (effective Ising model).** A ferromagnetic nearest-neighbour coupling $-J_F\sum\mathbf S_i\cdot\mathbf S_j$ ($J_F>0$) becomes

$$
H = -J_F\sum_{\langle ij\rangle}\sigma_i\sigma_j\,\hat{\mathbf e}_i\cdot\hat{\mathbf e}_j = \frac{J_F}{3}\sum_{\langle ij\rangle}\sigma_i\sigma_j ,
\tag{23.20}
$$

an **antiferromagnetic** Ising model in the $\sigma$ variables. Ferromagnetism plus local anisotropy produces frustration. (In the real materials the nearest-neighbour superexchange is antiferromagnetic and the dominant term is the dipolar interaction; the effective nearest-neighbour coupling, dipolar part included, is ferromagnetic in the sense of Eq. (23.20) [den Hertog and Gingras 2000].)

**Step 3 (ice rule).** Using Eq. (23.3) with Ising spins, $H = \frac{J_F}{6}\sum_c\left(\sum_{i\in c}\sigma_i\right)^2 + {\rm const}$, minimised by $\sum_{i\in c}\sigma_i = 0$: **two in, two out** on every tetrahedron, the analogue of the Bernal-Fowler rule for protons in water ice.

**Step 4 (Pauling's estimate).** There are $2^N$ configurations and $N/2$ tetrahedra. Of the 16 states of one tetrahedron, $\binom42 = 6$ satisfy the rule. Treating the tetrahedra as independent filters,

$$
\Omega\approx2^N\left(\frac{6}{16}\right)^{N/2},\qquad
\frac{S_0}{N} = \ln2 + \frac12\ln\frac38 = \frac12\ln\frac32\approx0.2027 .
\tag{23.21}
$$

Ramirez and co-workers measured the magnetic specific heat of Dy$_2$Ti$_2$O$_7$, integrated $C/T$ from low temperature to well above the ordering scale, and found that the entropy released falls short of $R\ln2$ by close to Pauling's value [Ramirez *et al.* 1999]. The lab repeats this "experiment" numerically: thermodynamic integration of Monte Carlo data for Eq. (23.20) on 256 spins gives $S_0/N = 0.2077$, against Pauling's $0.2027$; series expansions for the ice problem give a value about one per cent above Pauling's estimate (Nagle 1966).

### 23.6.4 Magnetic monopoles

Flip one spin in an ice state. Its two tetrahedra become 3-in-1-out and 1-in-3-out: in the language of Eq. (23.16) they carry divergence $\pm2$, a pair of opposite **emergent charges**. Further flips move them apart without violating the ice rule elsewhere, so they are deconfined quasiparticles. In the dumbbell picture of Castelnovo, Moessner and Sondhi, each moment is replaced by a pair of opposite magnetic charges at the tetrahedron centres; the ice rule makes the net charge of every tetrahedron zero, and a defect carries a *real* magnetic charge interacting through the magnetic Coulomb law, $V(r) = \mu_0Q_mQ_m'/(4\pi r)$ [Castelnovo, Moessner and Sondhi 2008]. Even without dipolar forces, Eq. (23.17) gives defects an entropic Coulomb interaction $\propto T/(Kr)$.

!!! note "Quantum spin ice"
    Adding transverse terms ($S^+_iS^-_j$ exchange) to Eq. (23.20) makes the ice manifold tunnel. Degenerate perturbation theory gives ring exchange around hexagons, and the low-energy theory becomes compact U(1) quantum electrodynamics with emergent photons. Candidate materials include Yb, Tb, Pr and Ce pyrochlores. This is a quantum spin liquid and is treated in [Chapter 24](ch24-spin-liquids.md).

---

## 23.7 The Kitaev honeycomb model and Kitaev materials

### 23.7.1 The model and its conserved fluxes

Kitaev's model lives on the honeycomb lattice. Each site has three bonds, labelled $\gamma = x, y, z$ by direction, and the coupling on a $\gamma$ bond involves only the $\gamma$ component of the spins. With Pauli matrices $\sigma = 2\mathbf S$:

$$
H_K = -\sum_{\gamma}K_\gamma\sum_{\langle ij\rangle_\gamma}\sigma_i^\gamma\sigma_j^\gamma .
\tag{23.22}
$$

This is **exchange frustration**: a spin cannot satisfy its $x$ bond (which wants $\sigma^x$ fixed) and its $z$ bond (which wants $\sigma^z$ fixed) at once, because $\sigma^x$ and $\sigma^z$ do not commute. Classically, the model also has an extensive ground-state degeneracy.

For each hexagon $p$ define

$$
W_p = \prod_{j\in p}\sigma_j^{\gamma_{\rm out}(j)} ,
\tag{23.23}
$$

where $\gamma_{\rm out}(j)$ is the label of the one bond of site $j$ that leaves the hexagon. Around a hexagon the outgoing labels are $x,y,z,x,y,z$, so $W_p = \sigma_1^x\sigma_2^y\sigma_3^z\sigma_4^x\sigma_5^y\sigma_6^z$ in a suitable numbering.

**Claim.** $[H_K, W_p] = 0$ for every $p$, and $[W_p, W_{p'}] = 0$.

**Proof, bond by bond.** Take a bond $\langle ij\rangle_\gamma$.

1. *Both sites on the hexagon* (an edge of $p$). At $i$, $W_p$ contains $\sigma_i^{\gamma_{\rm out}(i)}$ with $\gamma_{\rm out}(i)\ne\gamma$ (the edge bond is not the outgoing one), so $\sigma_i^\gamma$ anticommutes with it. The same holds at $j$. Two anticommutations give a commutation.
2. *One site on the hexagon*, with the bond being its outgoing bond. Then $W_p$ contains $\sigma_i^\gamma$ at $i$, which commutes with $\sigma_i^\gamma$, and nothing at $j$.
3. *No site on the hexagon.* Trivially commuting.

Two hexagons share either nothing or one edge (two sites); on a shared edge each of the two sites carries different Pauli components in $W_p$ and $W_{p'}$, giving two anticommutations, hence commutation. $\square$

Since $W_p^2 = 1$, each $W_p = \pm1$ is a conserved $\mathbb Z_2$ flux: the Hilbert space splits into flux sectors, $2^{N/2}$ of them (one hexagon per two sites), and within each sector the model is quadratic in Majorana fermions. Kitaev showed that writing $\sigma^\alpha_j = ib^\alpha_jc_j$ with four Majoranas per site, the bond operators $u_{ij} = ib_i^\gamma b_j^\gamma$ commute with $H$ and with each other, and

$$
H = \frac i4\sum_{jk}A_{jk}\,c_jc_k,\qquad A_{jk} = 2K_\gamma u_{jk}.
$$

By Lieb's theorem the ground state is in the flux-free sector, where for the isotropic model ($K_\gamma = K$) the spectrum is that of graphene: $\varepsilon(\mathbf q) = \vert f(\mathbf q)\vert$ with $f(\mathbf q) = 2K(e^{i\mathbf q\cdot\mathbf n_1} + e^{i\mathbf q\cdot\mathbf n_2} + 1)$, and

$$
\frac{E_0}{N} = -\frac14\left\langle\vert f(\mathbf q)\vert\right\rangle_{\rm BZ} .
\tag{23.24}
$$

The lab evaluates Eq. (23.24) on a $600\times600$ grid, $E_0/N = -0.78730K$, and compares with exact diagonalisation of Eq. (23.22) on an 18-site torus: $E_0/N = -0.79397K$, a two-fold quasi-degenerate ground state, and $\langle W_p\rangle = +1$ on all nine hexagons, i.e. the flux-free sector. The isotropic point is a gapless spin liquid with Majorana Dirac cones; a magnetic field breaking time reversal opens a gap and gives a non-Abelian chiral spin liquid with a half-quantised thermal Hall conductance $\kappa_{xy}/T = \tfrac12\cdot\tfrac{\pi}{6}$ in units of $k_B^2/\hbar$ [Kitaev 2006]. The spin-liquid physics is developed in [Chapter 24](ch24-spin-liquids.md); here the point is that bond-dependent couplings are a second route to frustration.

### 23.7.2 Where Kitaev couplings come from: Jackeli-Khaliullin

Jackeli and Khaliullin showed how Eq. (23.22) arises in real materials. Take a $d^5$ ion (Ir$^{4+}$, Ru$^{3+}$) in an octahedron with strong spin-orbit coupling: the $t_{2g}$ hole forms a $j_{\rm eff} = 1/2$ Kramers doublet. Put such octahedra on a honeycomb lattice sharing **edges**, so each metal-ligand-metal bond angle is close to $90^\circ$. There are two superexchange paths through the two ligands of the shared edge. For the isotropic (Heisenberg) part of the $j_{\rm eff}=1/2$ exchange the two paths interfere destructively and cancel, while the bond-directional part survives: on a bond whose shared edge is perpendicular to the cubic axis $\gamma$, only $S^\gamma S^\gamma$ remains [Jackeli and Khaliullin 2009]. The three bond directions of the honeycomb lattice correspond to the three cubic axes, giving Eq. (23.22). Corrections from direct $d$-$d$ hopping, distortions and trigonal fields produce a Heisenberg term $J$, a symmetric off-diagonal term $\Gamma$ ($S^\alpha S^\beta + S^\beta S^\alpha$ on a $\gamma$ bond), and third-neighbour $J_3$: the "$JK\Gamma$" models used for real compounds.

### 23.7.3 $\alpha$-RuCl$_3$ and relatives

$\alpha$-RuCl$_3$ is a layered van der Waals honeycomb magnet of Ru$^{3+}$ ($4d^5$) ions in edge-sharing RuCl$_6$ octahedra. It orders in a **zigzag** antiferromagnetic pattern at $T_N\approx7$ K in good crystals (stacking faults give additional transitions at higher temperature), so it is not a spin liquid at zero field. The zigzag order shows that $K$, $\Gamma$ and $J_3$ are all appreciable; most estimates have a ferromagnetic $K$ of order several meV and a sizeable positive $\Gamma$, but the published parameter sets differ substantially. Inelastic neutron scattering shows a broad continuum above the spin waves, interpreted as a "proximate Kitaev spin liquid" signature [Banerjee *et al.* 2016]. An in-plane field of about 7-8 T suppresses the order; reports of a half-quantised thermal Hall plateau in the field-induced phase remain disputed, with later experiments not reproducing it or attributing the signal to phonons and magnons. Na$_2$IrO$_3$ and $\alpha$-Li$_2$IrO$_3$ are other honeycomb candidates, also ordered; see Takagi *et al.* (2019) for a review.

!!! warning "Common mistake"
    "Kitaev material" does not mean "Kitaev spin liquid". All established Kitaev candidates order magnetically at zero field. The question is how close they are to the spin liquid, and whether a field, pressure or chemical tuning can reach it.

---

## 23.8 Real frustrated magnets: kagome and pyrochlore families

### 23.8.1 Kagome insulators: herbertsmithite

Herbertsmithite ZnCu$_3$(OH)$_6$Cl$_2$ has perfect kagome planes of Cu$^{2+}$ ($S = 1/2$) separated by nonmagnetic Zn layers. It shows no magnetic order or spin freezing down to at least 50 mK [Helton *et al.* 2007], and inelastic neutron scattering on single crystals finds a broad continuum of spin excitations [Han *et al.* 2012], the expected signature of fractionalised spinons. Complications: a fraction of the interlayer Zn sites (of order 5-15 per cent in the literature) is occupied by Cu, producing nearly free "orphan" spins that dominate the low-$T$ susceptibility; a Dzyaloshinskii-Moriya interaction of a few per cent of $J$ is allowed by the lattice symmetry; and whether the ground state is gapped or gapless is still debated (review: Norman 2016). The lab's small-cluster ED shows the generic features of the spin-1/2 kagome AFM: 13 singlets below the first triplet on 18 sites, and a structure-factor peak ten times smaller than on the square lattice.

### 23.8.2 Kagome metals with ordered moments: Mn$_3$Sn and Fe$_3$Sn$_2$

**Mn$_3$Sn** (and Mn$_3$Ge) has Mn kagome bilayers with an antiferromagnetic $120^\circ$ order below $T_N\approx420$ K of the "inverse triangular" type, stabilised by a small anisotropy and DM interaction, with a tiny net moment. Despite the near-zero magnetisation it shows a large anomalous Hall effect at room temperature [Nakatsuji, Kiyohara and Higo 2015]: the $120^\circ$ order breaks the right symmetries and its Berry curvature (linked to Weyl points) acts like that of a ferromagnet. Its order parameter is best described as a cluster magnetic octupole, which is why it is a prime example of how frustrated orders feed into topological and spintronic responses ([Chapter 31](ch31-topology-correlations.md)). The frustration here is relieved, not absent: the $120^\circ$ state is exactly the triangle-rule state of Section 23.2, selected from the degenerate manifold by further-neighbour and anisotropic couplings.

**Fe$_3$Sn$_2$** has Fe kagome bilayers with ferromagnetic order up to about 640 K and a spin reorientation at lower temperature. With ferromagnetic $J$ the triangles are not frustrated; the kagome geometry shows up instead in the *electronic* structure, as massive Dirac fermions and flat-band features seen by ARPES and quantum oscillations [Ye *et al.* 2018]. Equation (23.11) explains why the same lattice gives spin frustration for AFM coupling and electronic flat bands for hopping: both are the spectrum of the same incidence matrix.

**Itinerant frustration.** In metals the exchange is long ranged (RKKY) and the LT method with a realistic $J(\mathbf k)$ from DFT is the natural first step: the minimum of $J(\mathbf k)$ gives the ordering vector, and a nearly flat minimum warns of incommensurate or multi-$\mathbf q$ states. Kagome metals such as FeGe (an antiferromagnet with a charge-density wave below its Néel temperature) and the RMn$_6$Sn$_6$ family (spiral and fan phases) are active test beds; see [Chapter 29](ch29-kagome-metals.md).

### 23.8.3 Pyrochlore oxides and spinels

The pyrochlore oxides $R_2M_2$O$_7$ contain two interpenetrating pyrochlore lattices ($R$ and $M$), and the $B$ sites of spinels $AB_2X_4$ also form a pyrochlore lattice. The family spans most of this chapter (review: Gardner, Gingras and Greedan 2010):

* **Classical spin ice:** Dy$_2$Ti$_2$O$_7$, Ho$_2$Ti$_2$O$_7$ (Section 23.6).
* **Order by disorder:** Er$_2$Ti$_2$O$_7$, an XY pyrochlore whose ordered state has been argued to be selected by quantum fluctuations.
* **Quantum spin ice candidates:** Yb$_2$Ti$_2$O$_7$, Tb$_2$Ti$_2$O$_7$, Pr- and Ce-based pyrochlores.
* **Heisenberg-like antiferromagnets:** Gd$_2$Ti$_2$O$_7$ ($S = 7/2$, dipolar), and Cr spinels such as ZnCr$_2$O$_4$, where neutron scattering found local hexagonal spin clusters in the cooperative paramagnet [Lee *et al.* 2002].
* **Pyrochlore iridates** $R_2$Ir$_2$O$_7$: the Ir $j_{\rm eff}=1/2$ moments order in the "all-in-all-out" structure (each tetrahedron all in or all out, alternating), which satisfies no ice rule but is selected by DM interactions; it was the setting for the first proposal of a Weyl semimetal [Wan, Turner, Vishwanath and Savrasov 2011].

Viewed along $[111]$, the pyrochlore lattice is a stack of alternating kagome and triangular layers. A field along $[111]$ pins the triangular-layer spins of spin ice and leaves a "kagome ice" with its own residual entropy: one of the cleanest experimental links between the two lattices of this chapter.

---

## 23.9 Worked example

### Worked example 23.1 — Two kagome ground states and their energies

Take the $\mathbf q = 0$ state (sublattice $a$ points along $\hat{\mathbf n}_a$, the three directions at $120^\circ$ in a plane) and the $\sqrt3\times\sqrt3$ state. In both, every triangle contains three different directions, so $\mathbf S_\Delta = \hat{\mathbf n}_1+\hat{\mathbf n}_2+\hat{\mathbf n}_3 = 0$ and by Eq. (23.3) $E/N = -J$. Check directly: each spin has $z = 4$ neighbours, all at $120^\circ$, so each bond has energy $J\cos120^\circ = -J/2$, and there are $zN/2 = 2N$ bonds: $E = 2N\cdot(-J/2) = -NJ$. $\checkmark$ The two states differ only in their *second*-neighbour correlations, which is why $J_2$ (Problem 23.5) or fluctuations (Section 23.5.2) are needed to choose.

---

## Lab 23 — Frustration in numbers

Run from the repository root:

```bash
OMP_NUM_THREADS=1 python3 code/labs/ch23_frustration.py
```

Runtime: about 40 s on one core (36-40 s in our runs). The script has four parts and stops with an `AssertionError` if any physics check fails.

**1. Classical Monte Carlo** for $H = J\sum\mathbf S_i\cdot\mathbf S_j$ with unit vectors: Metropolis updates (step size adapted to about 50 per cent acceptance) plus two over-relaxation sweeps per step (reflection of each spin about its local field, which costs no energy and decorrelates the zero modes). Sites that share no bond are updated in parallel (sublattices for kagome and pyrochlore, the checkerboard colouring for the square control). Clusters: square $10\times10$, kagome $6\times6\times3 = 108$ sites, pyrochlore $3\times3\times3\times4 = 108$ sites; ten temperatures from $2J$ to $0.0025J$.

```text
  square     N =  100, z = 4:  e(T_min) = -1.9975 J, C(T_min) = 0.985 +- 0.053,  M(T_min) = 0.998
  kagome     N =  108, z = 4:  e(T_min) = -0.9977 J, C(T_min) = 0.947 +- 0.043,  M(T_min) = 0.078
  pyrochlore N =  108, z = 6:  e(T_min) = -0.9982 J, C(T_min) = 0.703 +- 0.038,  M(T_min) = 0.079
  square     C_eq = (e - e0)/T at T = [0.01   0.005  0.0025]: [0.997 0.998 0.986]
  kagome     C_eq = (e - e0)/T at T = [0.01   0.005  0.0025]: [0.938 0.924 0.931]
  pyrochlore C_eq = (e - e0)/T at T = [0.01   0.005  0.0025]: [0.725 0.72  0.719]
  kagome coplanarity P(T): 2:0.15, 0.993:0.16, 0.493:0.17, 0.245:0.16, 0.122:0.16, 0.0604:0.16, 0.03:0.16, 0.01:0.32, 0.005:0.51, 0.0025:0.64
```

![Classical MC: specific heat with the equipartition values 1, 11/12, 3/4; kagome coplanarity order parameter; sublattice structure-factor order parameter](../figures/ch23/classical_mc.png)

What to look for: (i) the low-$T$ specific heat sits at three different plateaus, $1$, $\approx11/12$ and $\approx3/4$, exactly the mode counting of Section 23.5.2 (the fluctuation estimate $\mathrm{Var}(E)/NT^2$ is noisy; the equipartition estimate $(e-e_0)/T$ is much sharper). The pyrochlore value $0.72$ is a few per cent below $3/4$ because a finite periodic cluster has extra zero modes. (ii) The kagome coplanarity order parameter $P$ (a nematic order parameter built from the normals of the triangles, $P=1$ if all triangles share one plane) stays at its random value $\approx0.16$ down to $T\approx0.03J$ and then rises to $0.64$: order by disorder sets in only at $T\lesssim10^{-2}J$, two decades below $\vert\Theta_{CW}\vert$. (iii) The square cluster is fully ordered ($M = 0.998$) while kagome and pyrochlore stay at the paramagnetic level $M\approx0.08$ even at $T = 0.0025J$: there is no long-range spin order, only nematic coplanarity on kagome.

**2. Luttinger-Tisza** (figure in Section 23.4.2). The kagome lowest band has width $3.6\times10^{-15}$ at $-2J$; the two lowest pyrochlore bands have widths $2.9\times10^{-15}$ and $3.1\times10^{-15}$ at $-2J$; the triangular minimum is $-3.000000J$ at $\vert\mathbf k\vert = 4.1888$; the $J_1$-$J_2$ minimum switches from Néel to stripe at $J_2 = J_1/2$.

**3. Spin-1/2 ED** with a vectorised sparse builder (validated against `scslib.fock.heisenberg_hamiltonian` on 12 sites):

```text
  square 4x4   N=16: E0/N = -0.701780 J, E0/bond = -0.3509 J, triplet gap = 0.5786 J, singlets below triplet =  0, max S(q)/N = 0.277
  triangular 6x3 N=18: E0/N = -0.581108 J, E0/bond = -0.1937 J, triplet gap = 0.5653 J, singlets below triplet =  0, max S(q)/N = 0.137
  kagome 2x2   N=12: E0/N = -0.453740 J, E0/bond = -0.2269 J, triplet gap = 0.3827 J, singlets below triplet =  6, max S(q)/N = 0.033
  kagome 3x2   N=18: E0/N = -0.447126 J, E0/bond = -0.2236 J, triplet gap = 0.2846 J, singlets below triplet = 13, max S(q)/N = 0.035
```

![Low-lying S^z = 0 spectra (red: lowest triplet) and the largest structure-factor peak per site](../figures/ch23/ed_clusters.png)

The square $4\times4$ value $-0.701780J$ is the textbook result and is asserted. On kagome the low singlet spectrum fills in below the triplet as $N$ grows (6 singlets on 12 sites, 13 on 18): a precursor of the singlet "sea" seen in larger ED studies of the kagome AFM.

**4. Ice rules and the Kitaev model.**

```text
  pyrochlore (2, 2, 2) torus, N = 32: ice states = 2970, Pauling estimate = 657
  entropy per spin: exact (this torus) 0.2499, Pauling (1/2)ln(3/2) = 0.2027
  MC spin ice N = 256: E/N at beta = 5: -1.00000 J (ice manifold: -1); residual entropy S/N = 0.2077 (Pauling 0.2027)
  check passed: all 9 plaquette operators W_p commute with H (max |[H,W_p]| = 0.0e+00)
  ED (N = 18): E0/N = -0.79397 K, lowest levels E - E0 = [0.     0.     0.2169 0.2705]
  <W_p> in the ground state: [1. 1. 1. 1. 1. 1. 1. 1. 1.]
  Majorana solution, flux-free, infinite lattice: E0/N = -0.78730 K
```

![Left: spin-ice entropy from thermodynamic integration of MC data; right: lowest levels of the 18-site Kitaev model](../figures/ch23/ice_kitaev.png)

The exact count on the 32-site torus (all $6^8$ up-tetrahedron choices checked against the down-tetrahedron rule) *over*-counts strongly: on such a small torus the winding sectors (net flux of $\mathbf B$ through the torus) carry a large share of the states. The 256-site thermodynamic integration, $S(\beta) = N\ln2 + \beta E(\beta) - \int_0^\beta E\,d\beta'$, lands within 2.5 per cent of Pauling. For Kitaev, every $W_p$ commutes with $H$ to machine precision, the ground state is flux-free, and the 18-site energy is within 1 per cent of the Majorana result.

**Try this.**

1. Add a second-neighbour coupling to the kagome MC (`lat.cluster(L, t={1: 1.0, 2: 1.0})` gives the $J_2$ bonds) with $J_2 = \pm0.05J$, and measure the structure factor at $\Gamma$ and K: you should see $\mathbf q = 0$ for $J_2>0$ and $\sqrt3\times\sqrt3$ for $J_2<0$ (Problem 23.5).
2. Apply a field $h$ to the classical kagome model ($-h\sum S^z_i$). Find the 1/3 magnetisation plateau-like anomaly at $h = 2J$ (each triangle "up-up-down") and check how $C$ changes.
3. In part 4, set $K_z = 3K_x = 3K_y$ and watch the Kitaev ED gap open (the gapped phase needs $\vert K_z\vert > \vert K_x\vert + \vert K_y\vert$); compare with Eq. (23.24) evaluated for anisotropic $K_\gamma$.

---

## Quiz

**Q1 (single answer).** A spin-1/2 antiferromagnet has $\Theta_{CW} = -200$ K and orders at $T_N = 4$ K. Its frustration parameter is

- **A.** 0.02
- **B.** 50
- **C.** 196
- **D.** cannot be defined without knowing $z$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $f = \vert\Theta_{CW}\vert/T_N = 200/4 = 50$ (Eq. (23.2)).
    2. $z$ enters $\Theta_{CW}$ itself, not the ratio, so D is wrong.
    3. $f = 50\gg10$: strongly frustrated.

**Q2 (multiple answers).** For the classical nearest-neighbour Heisenberg AFM on kagome, which are ground states?

- **A.** The $\mathbf q = 0$ coplanar $120^\circ$ state.
- **B.** The $\sqrt3\times\sqrt3$ coplanar state.
- **C.** A non-coplanar state obtained from a coplanar one by a weathervane rotation of one hexagon.
- **D.** The collinear up-up-down state.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. Ground states are exactly the states with $\mathbf S_\Delta = 0$ on every triangle (Eq. (23.4)).
    2. A and B have three directions at $120^\circ$ on every triangle.
    3. C: the weathervane rotation keeps every triangle sum zero (Section 23.3.2), so it is a ground state even though it is non-coplanar.
    4. D has $\vert\mathbf S_\Delta\vert = 1$, energy $+J/2\cdot1$ per triangle above the minimum; it is a ground state only in a field $h = 2J$.

**Q3 (single answer).** Maxwell counting for $n$-component spins on pyrochlore gives $D = N(n-1) - nN/2$. For which $n$ is the ground-state manifold extensive?

- **A.** $n = 1$ only
- **B.** $n = 2$ only
- **C.** $n = 3$ (and larger)
- **D.** none

??? success "Answer and line-by-line reasoning"
    **C.**

    1. $n = 3$: $D = 2N - 3N/2 = N/2>0$.
    2. $n = 2$: $D = N - N = 0$, marginal.
    3. $n = 1$: the formula does not apply to discrete spins (no continuous modes), although Ising spin ice has a finite *entropy*. For $n>3$, $D = N(n-2)/2$ grows.

**Q4 (single answer).** The low-$T$ specific heat per spin of the classical kagome Heisenberg AFM is $11/12$ because

- **A.** $1/12$ of the spins are frozen
- **B.** $N/3$ of the $2N$ modes are quartic and contribute $T/4$ instead of $T/2$
- **C.** the system orders at $T = J/12$
- **D.** the lattice has 12 sites per unit cell

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Quadratic modes: $T/2$ each; quartic: $T/4$ each.
    2. $(5N/3)(T/2) + (N/3)(T/4) = 11NT/12$, Eq. (23.13).
    3. A, C and D are not true (kagome has three sites per cell). The lab measures $0.92$-$0.94$.

**Q5 (multiple answers).** The Luttinger-Tisza method

- **A.** always gives a lower bound on the classical ground-state energy.
- **B.** is exact for any Heisenberg model on a Bravais lattice.
- **C.** is exact for the nearest-neighbour kagome AFM.
- **D.** gives the exact quantum ground-state energy for spin 1/2.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: relaxing $\vert\mathbf S_i\vert = 1$ to $\sum_i\vert\mathbf S_i\vert^2 = N$ enlarges the space, so the minimum can only drop (Eq. (23.9)).
    2. B: a single-$\mathbf Q$ planar spiral satisfies the strong constraint.
    3. C: the bound $-J$ is reached by triangle-rule states.
    4. D: LT is a classical method; quantum energies differ (e.g. $-0.447J$ vs $-0.25J$ per site for $S = 1/2$ kagome on 18 sites, $S^2 = 1/4$).

**Q6 (single answer).** Why does the kagome LT spectrum have exactly one flat band?

- **A.** Because of time-reversal symmetry.
- **B.** Because $J = MM^T - 2$ with $M$ the site-triangle incidence matrix of rank at most 2 per unit cell, and there are 3 sites per cell.
- **C.** Because the kagome lattice is bipartite.
- **D.** Because of the Dirac point at K.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (23.10): $MM^\dagger(\mathbf k)$ is $3\times3$ with rank $\le2$, so one zero eigenvalue at every $\mathbf k$, i.e. $\lambda = -2J$ everywhere.
    2. C is false: kagome is not bipartite (it has triangles).
    3. A and D do not produce flat bands.

**Q7 (single answer).** Pinch points in the structure factor of a Coulomb phase signal

- **A.** long-range magnetic order
- **B.** a divergence-free coarse-grained field with transverse Gaussian correlations
- **C.** a spin gap
- **D.** phonon softening

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The tetrahedron rule is $\nabla\cdot\mathbf B = 0$ (Eq. (23.16)).
    2. Gaussian fluctuations under this constraint give the transverse projector (23.18), non-analytic at $\mathbf q = 0$: pinch points.
    3. There is no Bragg peak (A), and correlations are power law, not gapped (C).

**Q8 (multiple answers).** In spin ice Ho$_2$Ti$_2$O$_7$:

- **A.** The moments are Ising-like along local $\langle111\rangle$ axes.
- **B.** An effective ferromagnetic coupling produces the ice rule because $\hat{\mathbf e}_i\cdot\hat{\mathbf e}_j = -1/3$.
- **C.** The residual entropy is $\ln 2$ per spin.
- **D.** A single flipped spin creates two tetrahedra violating the ice rule.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: crystal-field anisotropy (Section 23.6.3).
    2. B: Eq. (23.20) turns $-J_F\mathbf S\cdot\mathbf S$ into $+\frac{J_F}{3}\sigma\sigma$.
    3. C is false: Pauling's value is $\frac12\ln\frac32\approx0.20$.
    4. D: the two tetrahedra sharing the spin become 3-1 and 1-3: a monopole-antimonopole pair.

**Q9 (single answer).** For the classical $J_1$-$J_2$ square AFM at $J_2 = 0.7J_1$, fluctuations select

- **A.** a $90^\circ$ canted state between the two Néel sublattices
- **B.** collinear stripes at $(\pi,0)$ or $(0,\pi)$
- **C.** the Néel state
- **D.** nothing: the model remains disordered at $T = 0$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. For $J_2>J_1/2$ the classical ground states are two decoupled Néel sublattices at arbitrary angle.
    2. The fluctuation energy (23.15) favours $(\mathbf n_A\cdot\mathbf n_B)^2 = 1$: collinear.
    3. The collinear states are the stripe states, which also break $C_4$ (Ising nematic).

**Q10 (multiple answers).** In the Kitaev honeycomb model

- **A.** the plaquette operators $W_p$ commute with $H$ and with each other.
- **B.** the ground state is in the flux-free sector.
- **C.** the spin-spin correlation $\langle\sigma_i^\alpha\sigma_j^\alpha\rangle$ is non-zero for third neighbours.
- **D.** the low-energy excitations of the isotropic model are Majorana fermions with Dirac cones.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: proved bond by bond in Section 23.7.1.
    2. B: Lieb's theorem; the lab finds $\langle W_p\rangle = +1$ on all 9 plaquettes.
    3. C is false: a spin operator on a site flips the fluxes of adjacent plaquettes; only nearest-neighbour $\gamma$-$\gamma$ correlations (and on-site) survive, so correlations vanish beyond nearest neighbours.
    4. D: the flux-free Majorana spectrum is graphene-like.

---

## Practice problems

### Problem 23.1 — Curie-Weiss temperature with further neighbours  (difficulty: ★☆☆)

A spin-1/2 kagome antiferromagnet has $J_1$ (4 neighbours) and $J_2$ (4 neighbours). (a) Derive $\Theta_{CW}$. (b) A fit gives $\Theta_{CW} = -300$ K and $J_2 = 0$; what $J_1$ does Eq. (23.1) imply? (c) Why might this differ from $J_1$ obtained by fitting the full $\chi(T)$ with a high-temperature series?

??? success "Solution (line by line)"
    **Step 1.** In Eq. (23.1) replace $zJ$ by $\sum_jJ_{ij} = 4J_1 + 4J_2$ and use $S(S+1) = 3/4$:

    $$
    \Theta_{CW} = -\frac{(4J_1+4J_2)\cdot\frac34}{3} = -(J_1+J_2).
    $$

    **Step 2.** With $J_2 = 0$: $J_1 = -\Theta_{CW} = 300$ K $\approx 26$ meV.

    **Step 3.** $\Theta_{CW}$ is only the leading $1/T$ coefficient. If the fit window is not at $T\gg\vert\Theta_{CW}\vert$, higher-order terms, impurity Curie tails and temperature-independent backgrounds shift the fitted value, often by tens of per cent; a full series or exact-diagonalisation fit of $\chi(T)$ uses all orders.

    $$
    \boxed{\Theta_{CW} = -(J_1+J_2),\qquad J_1\approx300\ {\rm K}}
    $$

    *Check:* units are energy = temperature ($k_B = 1$); sign negative for AFM.

### Problem 23.2 — Quantum lower bound on the triangular lattice  (difficulty: ★★☆)

Use Eq. (23.5) to prove $E_0/N\ge-\tfrac34J$ for the spin-1/2 triangular Heisenberg AFM, compare with the classical value and the lab's 18-site ED energy.

??? success "Solution (line by line)"
    **Step 1.** For quantum spins the identity reads $\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j = \frac14\sum_\Delta\left(\mathbf S_\Delta^2 - 3\cdot\frac34\right)$ over $2N$ triangles.

    **Step 2.** Three spins-1/2 have $S_\Delta\in\{\frac12,\frac32\}$, so $\mathbf S_\Delta^2\ge\frac12\cdot\frac32 = \frac34$.

    **Step 3.**

    $$
    E_0\ \ge\ \frac J4\cdot2N\left(\frac34-\frac94\right) = -\frac34JN .
    $$

    **Step 4.** Classical $120^\circ$ state with $\vert\mathbf S\vert = 1/2$: $3N$ bonds of energy $\frac14\cos120^\circ J = -J/8$, total $-\frac38JN$. ED (18 sites): $-0.581108J$.

    $$
    \boxed{-0.75J\ \le\ E_0/N\approx-0.58J\ <\ -0.375J\ (\text{classical})}
    $$

    *Check:* the quantum energy must lie below the classical one (the classical state is a variational state) and above the bound; both hold.

### Problem 23.3 — The kagome Luttinger-Tisza bands  (difficulty: ★★☆)

Using the incidence matrix, derive Eq. (23.11). Use the kagome basis $\mathbf b_0 = 0$, $\mathbf b_1 = \mathbf a_1/2$, $\mathbf b_2 = \mathbf a_2/2$ and up/down triangles centred inside each cell.

??? success "Solution (line by line)"
    **Step 1.** The up triangle of cell $\mathbf R$ contains sites $0,1,2$ of that cell, at $\mathbf R$, $\mathbf R+\mathbf b_1$, $\mathbf R+\mathbf b_2$. The down triangle touching site 0 of cell $\mathbf R$ contains site 1 of cell $\mathbf R - \mathbf a_1$ and site 2 of cell $\mathbf R - \mathbf a_2$, at positions $\mathbf R - \mathbf b_1$ and $\mathbf R - \mathbf b_2$ (all three pairwise distances are $1/2$).

    **Step 2.** Fourier transform with site positions. Up triangle $\to$ column $(e^{i\mathbf k\cdot\mathbf b_0},e^{i\mathbf k\cdot\mathbf b_1},e^{i\mathbf k\cdot\mathbf b_2})$; down triangle $\to(e^{i\mathbf k\cdot\mathbf b_0},e^{-i\mathbf k\cdot\mathbf b_1},e^{-i\mathbf k\cdot\mathbf b_2})$ (the down-triangle sites sit at $-\mathbf b_a$ relative to site 0). These two columns form $M(\mathbf k)$.

    **Step 3.** $M^\dagger M$ is $2\times2$: diagonal entries $3$ (three unit-modulus entries), off-diagonal

    $$
    g(\mathbf k) = \sum_a e^{-2i\mathbf k\cdot\mathbf b_a} = 1 + e^{-i\mathbf k\cdot\mathbf a_1} + e^{-i\mathbf k\cdot\mathbf a_2}.
    $$

    **Step 4.** Eigenvalues $3\pm\vert g\vert$, with $\vert g\vert^2 = 3 + 2[\cos\mathbf k\cdot\mathbf a_1 + \cos\mathbf k\cdot\mathbf a_2 + \cos\mathbf k\cdot(\mathbf a_2-\mathbf a_1)]$.

    **Step 5.** $J(\mathbf k) = J(MM^\dagger - 2)$ has eigenvalues $J(3\pm\vert g\vert - 2)$ and $J(0-2)$:

    $$
    \boxed{\lambda_\pm = J\left(1\pm\vert g(\mathbf k)\vert\right),\qquad\lambda_0 = -2J}
    $$

    which is Eq. (23.11) with $\mathbf a_3 = \mathbf a_2 - \mathbf a_1$.

    *Check:* $\Gamma$: $\vert g\vert = 3$, $\lambda = 4J, -2J, -2J$ (trace $= 0$ = $3\times$ zero on-site term, correct). K: $g = 0$, Dirac point at $J$. This matches the lab's kagome panel.

### Problem 23.4 — Pauling estimates for Ising antiferromagnets  (difficulty: ★★☆)

Apply Pauling's independent-cluster estimate to (a) the kagome Ising AFM and (b) the triangular Ising AFM. Compare with the exact values, about $0.502$ (kagome) and $0.338$ (triangular, Wannier). Why is one estimate excellent and the other poor?

??? success "Solution (line by line)"
    **Step 1.** Ground-state rule: every triangle has two spins one way and one the other; $6$ of the $8$ triangle states.

    **Step 2 (kagome).** $N$ spins, $2N/3$ triangles:

    $$
    \frac{S}{N} = \ln2 + \frac23\ln\frac68 = 0.6931 - 0.1918 = 0.5014 .
    $$

    **Step 3 (triangular).** $N$ spins, $2N$ triangles:

    $$
    \frac SN = \ln2 + 2\ln\frac34 = \ln\frac98 = 0.1178 .
    $$

    **Step 4.** Pauling treats clusters as independent. On a corner-sharing lattice two clusters share one site and the tree-like approximation is very good ($0.5014$ vs $0.502$). On the edge-sharing triangular lattice neighbouring triangles share a *bond*, so their constraints are strongly correlated and the estimate fails by a factor of three.

    $$
    \boxed{s_{\rm kag}^{\rm P} = 0.501,\qquad s_{\rm tri}^{\rm P} = 0.118}
    $$

    *Check:* both are below $\ln2$ and positive.

### Problem 23.5 — Selecting $\mathbf q = 0$ or $\sqrt3\times\sqrt3$ with $J_2$  (difficulty: ★★☆)

Add a second-neighbour coupling $J_2$ (distance $\sqrt3/2$, four neighbours) to the classical kagome AFM. Compute the energies of the $\mathbf q=0$ and $\sqrt3\times\sqrt3$ states and decide which wins for each sign of $J_2$. Compare with LT.

??? success "Solution (line by line)"
    **Step 1.** Second neighbours are next-nearest sites around a hexagon. Each site is on two hexagons and has two such partners on each: four in total.

    **Step 2.** In the $\mathbf q = 0$ state every hexagon reads ABCABC, so second neighbours differ in colour: $\mathbf S_i\cdot\mathbf S_k = -1/2$. In the $\sqrt3\times\sqrt3$ state every hexagon reads ABABAB, so second neighbours have the same colour: $\mathbf S_i\cdot\mathbf S_k = +1$.

    **Step 3.** Energy per spin $= \frac12\left[4J_1(-\tfrac12) + 4J_2\,c\right]$:

    $$
    \frac{E_{q=0}}N = -J_1 - J_2,\qquad \frac{E_{\sqrt3}}N = -J_1 + 2J_2 .
    $$

    **Step 4.** $E_{q=0} < E_{\sqrt3}$ iff $-J_2<2J_2$, i.e. $J_2>0$.

    $$
    \boxed{J_2>0\ (\text{AFM}):\ \mathbf q = 0;\qquad J_2<0\ (\text{FM}):\ \sqrt3\times\sqrt3}
    $$

    **Step 5 (LT check).** With `lat.bands(k, {1: -1, 2: -J2})` the lowest eigenvalues are $-2.2$ at $\Gamma$ and $-1.6$ at K for $J_2 = 0.1$, and $-1.8$ at $\Gamma$, $-2.4$ at K for $J_2 = -0.1$. Since $E/N = \lambda/2$: $-1.1 = -1-0.1$ and $-1.2 = -1 + 2(-0.1)$. $\checkmark$

    *Check:* at $J_2 = 0$ both energies are $-J_1$ (degenerate), as they must be.

### Problem 23.6 — Monopole energy and density in spin ice  (difficulty: ★★☆)

For $H = J_{\rm eff}\sum\sigma_i\sigma_j$ on pyrochlore ($J_{\rm eff}>0$), (a) compute the energy cost of one spin flip in an ice state, (b) the cost per monopole, (c) estimate the monopole density per tetrahedron at $T\ll J_{\rm eff}$, ignoring interactions.

??? success "Solution (line by line)"
    **Step 1.** Per tetrahedron, $H_c = \frac{J_{\rm eff}}2\left[(\textstyle\sum\sigma)^2 - 4\right]$. Ice: $\sum\sigma = 0$, $H_c = -2J_{\rm eff}$. 3-1: $\sum\sigma = \pm2$, $H_c = 0$.

    **Step 2.** A flip changes two tetrahedra from ice to 3-1: $\Delta E = 2\times2J_{\rm eff} = 4J_{\rm eff}$; per monopole $\Delta = 2J_{\rm eff}$.

    **Step 3.** Treat each tetrahedron as independent with 6 ice states (energy $-2J_{\rm eff}$) and 8 states with one defect (energy $0$, four 3-in-1-out plus four 1-in-3-out). The probability that a tetrahedron hosts a monopole:

    $$
    n\approx\frac{8e^{0}}{6e^{2\beta J_{\rm eff}} + 8}\approx\frac43\,e^{-2J_{\rm eff}/T}.
    $$

    $$
    \boxed{\Delta E_{\rm flip} = 4J_{\rm eff},\quad n\simeq\tfrac43e^{-2J_{\rm eff}/T}}
    $$

    *Check:* at $T = 0.5J_{\rm eff}$, $n\approx0.024$; at $T = 0.2J_{\rm eff}$, $n\approx6\times10^{-5}$, which is why the lab's $E/N$ is $-1.00000$ at $\beta = 5$ and why single-spin-flip dynamics freezes in real spin ices at low $T$.

### Problem 23.7 — Collinear selection for one spin  (difficulty: ★★★)

An A spin of the $J_1$-$J_2$ model sits in a static molecular field $h_0\hat{\mathbf n}_A$ ($h_0 = 4J_2$) and feels the fluctuating field $\mathbf h = J_1\sum_{B}\pm\delta\mathbf S_B$ from its four B neighbours, with $\delta\mathbf S_B\perp\mathbf n_B$ and independent Gaussian components of variance $\sigma^2$. Show that its average energy shift is proportional to $-\frac{J_1^2\sigma^2}{h_0}(1+\cos^2\theta)$, where $\theta$ is the angle between $\mathbf n_A$ and $\mathbf n_B$, and conclude.

??? success "Solution (line by line)"
    **Step 1.** Write the A spin's energy as $-\mathbf S_A\cdot(h_0\hat{\mathbf n}_A + \mathbf h)$, with the orientation convention chosen so that the static field points along $\hat{\mathbf n}_A$. In equilibrium the spin aligns with the total field.

    **Step 2.** Expand: $\vert h_0\hat{\mathbf n}_A + \mathbf h\vert = h_0 + h_\parallel + \frac{\vert\mathbf h_\perp\vert^2}{2h_0} + \dots$, so aligning with the total field lowers the energy by $\vert\mathbf h_\perp\vert^2/(2h_0)$ beyond the linear term, whose average vanishes.

    **Step 3.** $\langle\vert\mathbf h_\perp\vert^2\rangle = J_1^2\sum_B\langle\vert\delta\mathbf S_{B\perp}\vert^2\rangle = 4J_1^2\langle\vert\delta\mathbf S_B\vert^2 - (\delta\mathbf S_B\cdot\hat{\mathbf n}_A)^2\rangle$.

    **Step 4.** $\langle\vert\delta\mathbf S_B\vert^2\rangle = 2\sigma^2$. The plane of $\delta\mathbf S_B$ is $\perp\hat{\mathbf n}_B$; the projection of $\hat{\mathbf n}_A$ onto it has length $\sin\theta$, so $\langle(\delta\mathbf S_B\cdot\hat{\mathbf n}_A)^2\rangle = \sigma^2\sin^2\theta$.

    **Step 5.**

    $$
    \langle\Delta E\rangle = -\frac{4J_1^2\sigma^2(2-\sin^2\theta)}{2h_0} = -\frac{2J_1^2\sigma^2}{h_0}(1+\cos^2\theta)
    = -\frac{J_1^2\sigma^2}{2J_2}(1+\cos^2\theta).
    $$

    $$
    \boxed{\langle\Delta E\rangle(\theta) = {\rm const} - \frac{J_1^2\sigma^2}{2J_2}\cos^2\theta}
    $$

    **Step 6.** Minimum at $\cos^2\theta = 1$: collinear stripes, Eq. (23.15) with $\gamma\propto\sigma^2\propto T/J_2$.

    *Check:* the effect vanishes for $J_1\to0$ (decoupled sublattices) and for $T\to0$ classically ($\sigma^2\to0$).

### Problem 23.8 — Spin correlations in the Kitaev model are ultra-short-ranged  (difficulty: ★★★)

Let $\vert\psi\rangle$ be an eigenstate of all $W_p$. Show that $\langle\sigma_i^\alpha\rangle = 0$ and that $\langle\sigma_i^\alpha\sigma_j^\beta\rangle = 0$ unless $i = j$ or $i,j$ are nearest neighbours joined by a bond of type $\alpha = \beta$.

??? success "Solution (line by line)"
    **Step 1.** Site $i$ lies on three hexagons. Its $\alpha$ bond is an edge of two of them and the outgoing bond of the third. By the argument of Section 23.7.1, $\sigma_i^\alpha$ commutes with $W_p$ of the third hexagon and **anticommutes** with $W_p$ of the two hexagons sharing the $\alpha$ bond.

    **Step 2.** If an operator $O$ anticommutes with some $W_p$ and $W_p\vert\psi\rangle = w\vert\psi\rangle$ ($w = \pm1$):

    $$
    \langle\psi\vert O\vert\psi\rangle = \frac1{w^2}\langle\psi\vert W_pOW_p\vert\psi\rangle = -\langle\psi\vert O\vert\psi\rangle = 0 .
    $$

    So $\langle\sigma_i^\alpha\rangle = 0$.

    **Step 3.** $\sigma_i^\alpha\sigma_j^\beta$ anticommutes with $W_p$ for each hexagon in the *symmetric difference* of the two flipped pairs. That set is empty only if both operators flip the same pair of hexagons, i.e. the $\alpha$ bond of $i$ and the $\beta$ bond of $j$ are the same bond: $i,j$ nearest neighbours with $\alpha = \beta = \gamma_{ij}$ (or $i = j$, $\alpha = \beta$).

    $$
    \boxed{\langle\sigma_i^\alpha\sigma_j^\beta\rangle\ne0\ \text{only for}\ i = j\ \text{or}\ \langle ij\rangle_\alpha,\ \alpha = \beta}
    $$

    *Check:* the lab's ground state has $\langle W_p\rangle = +1$ exactly, so the theorem applies; the energy $-0.794K$ per site equals $-\frac32\langle\sigma_i^\gamma\sigma_j^\gamma\rangle_{\rm NN}$ (1.5 bonds per site), giving $\langle\sigma\sigma\rangle_{\rm NN}\approx0.53$.

---

## Research project — How close is a real kagome magnet to the degenerate point? An ab initio frustration map

!!! info "At a glance"
    **Question:** For a family of kagome magnets, where do the first-principles exchange parameters place each compound relative to the degenerate nearest-neighbour kagome point, which perturbation (further-neighbour exchange, DM interaction, anisotropy, interlayer coupling) selects its observed order, and how large is the fluctuation (order-by-disorder) contribution to that selection and to $T_N$?
    **Test beds:** kagome Mn$_3$Sn (or Mn$_3$Ge), FeGe, one RMn$_6$Sn$_6$ compound, Fe$_3$Sn$_2$ (ferromagnetic control), herbertsmithite (insulating, $S=1/2$ control where the classical treatment must fail); pyrochlore iridate as a 3D cross-check if time allows.
    **Methods:** DFT + Wannier functions; exchange from the magnetic force theorem (Green's-function method on the Wannier Hamiltonian) and total-energy mapping as a control; generalised Luttinger-Tisza; classical Monte Carlo with over-relaxation and parallel tempering; harmonic spin waves.
    **Compute:** DFT and exchange extraction: cluster, $10^3$-$10^4$ core-hours for five compounds. LT and MC: workstation, $10^2$-$10^3$ core-hours.
    **Target journals:** Phys. Rev. B or Phys. Rev. Materials for a careful systematic study; npj Computational Materials if the frustration descriptors are shown to predict ordering behaviour across a larger set of compounds.

### Why it matters

Kagome metals combine flat bands, van Hove points and magnetism, and their magnetic structures (the $120^\circ$ order of Mn$_3$Sn behind its anomalous Hall effect, the antiferromagnet with a charge-density wave in FeGe, the spirals of RMn$_6$Sn$_6$) are the background on which their electronic and topological properties are discussed. The classical nearest-neighbour kagome AFM is infinitely degenerate (Sections 23.2-23.5); every real compound is a perturbed version of it. A quantitative, uniform answer to "which perturbation wins, and by how much" connects DFT, the theory of this chapter and the experiments.

### The open question

Precisely: for each compound, compute (i) the full set of isotropic and anisotropic exchange parameters to at least third neighbours in plane plus the leading interlayer couplings; (ii) the LT spectrum $\lambda_\nu(\mathbf k)$ and two descriptors: the bandwidth $W_0$ of the lowest LT band relative to the total LT bandwidth (a "flatness" measure; $W_0 = 0$ at the degenerate point) and the gap between the LT minimum and the next competing $\mathbf k$; (iii) the Monte Carlo $T_N$ and ordered state; and (iv) the theory frustration parameter $\vert\Theta_{CW}\vert/T_N^{\rm MC}$ with $\Theta_{CW}$ from Eq. (23.1) generalised to all couplings. Exchange calculations exist for several of these compounds individually; **search arXiv (kagome exchange interactions DFT, Mn3Sn exchange, FeGe exchange, RMn6Sn6 spiral, kagome Luttinger-Tisza) before starting**, and define your contribution as the uniform methodology and the descriptors, not as the first calculation of any single compound.

### Plan, step by step

1. **Reproduce the lab.** Run `code/labs/ch23_frustration.py`. *Checkpoint:* $C_{\rm eq}\approx0.92$-$0.94$ on the 108-site kagome cluster at $T\le0.01J$; flat LT band at $-2J$ to machine precision.
2. **Generalise the model.** Add $J_2$, the two inequivalent distance-1 couplings ($J_{3}$ across a hexagon and $J_{3}'$ along a straight line through a site; `lat.shells` puts them in one shell, so split them by checking whether the middle point is a lattice site), an out-of-plane DM vector $D_z$, an XXZ or single-ion anisotropy and an interlayer $J_c$. The LT matrix becomes $3n_b\times3n_b$ once anisotropy enters. *Checkpoint:* Problem 23.5: $\lambda_{\min}(\Gamma) = -2.2J_1$, $\lambda_{\min}({\rm K}) = -1.6J_1$ for $J_2 = 0.1J_1$; the sign of $D_z$ selects the vector chirality of the $120^\circ$ state.
3. **Exchange from DFT.** For each compound, Wannierise the magnetic $d$ manifold (with ligand states as needed) and compute $J_{ij}$, $\mathbf D_{ij}$ and the symmetric anisotropic exchange with the magnetic force theorem, from at least two reference magnetic states. Control with total-energy mapping on supercells for the leading couplings. *Checkpoint:* Fe$_3$Sn$_2$ must come out ferromagnetic; the LT minimum for Mn$_3$Sn must be at $\Gamma$ (in-plane $\mathbf q = 0$) with the inverse-triangular chirality once $D_z$ and anisotropy are included.
4. **Classical MC.** Parallel tempering plus over-relaxation, $L = 12$-$24$ in plane with several layers. Locate $T_N$ by the Binder-cumulant crossing; identify the state from the structure factor and the vector chirality. *Expected:* classical MC with DFT exchanges typically gives $T_N$ within tens of per cent of experiment for large-moment Mn and Fe compounds; deviations larger than a factor of two signal a problem with the exchange extraction.
5. **Fluctuation selection.** Where the LT minimum is (nearly) degenerate between competing states, compute the harmonic free energy of each (Eq. (23.12)) and compare with MC: is the observed state selected by energy or by entropy? *Checkpoint:* the nearest-neighbour limit must reproduce coplanar selection.
6. **Descriptors and map.** Tabulate $W_0$, the LT gap, $\vert\Theta_{CW}\vert/T_N^{\rm MC}$ and the experimental $f$. The herbertsmithite control should sit at $W_0\approx0$ with a classical $T_N$ far below $\vert\Theta_{CW}\vert$, and illustrate where a quantum treatment ([Chapters 10](ch10-exact-diagonalisation.md), [12](ch12-dmrg-tensor-networks.md), [24](ch24-spin-liquids.md)) is mandatory.

### What makes it publishable

A uniform, controlled pipeline (same functional, same $U$ protocol, same exchange extraction) across a family, two simple descriptors that quantify proximity to the degenerate kagome point, and a clear statement, compound by compound, of which perturbation selects the order and whether fluctuations matter. Figures: LT spectra for all compounds on one scale; MC $C(T)$ and order parameters; a "frustration map" with $W_0$ on one axis and $\vert\Theta_{CW}\vert/T_N$ on the other; table of exchanges with both extraction methods.

### Risks, controls and how to know you are wrong

* *Exchange depends on the reference state and on $U$.* Control: two reference states, two values of $U$, total-energy mapping; report the spread as an uncertainty and propagate it to $T_N$.
* *RKKY tails in metals.* Control: converge $\Theta_{CW}$ and the LT minimum with the cut-off radius; truncation can move the ordering vector.
* *Classical spins.* Fine for $S\ge1$ local moments at the level of $T_N$ (with a known overestimate from the $S(S+1)$ vs $S^2$ choice: state which you use); wrong for $S = 1/2$ herbertsmithite, which is why it is a control.
* *Slow MC near degeneracy.* Control: over-relaxation, parallel tempering, several seeds, and equipartition checks like the lab's $11/12$.
* *Itinerancy.* A Heisenberg model may be a poor description of a metal close to a Stoner instability; compare the DFT energy of a few non-collinear states with the model's prediction.

### Starting point in this repository

`code/labs/ch23_frustration.py`, parts 1 and 2. `HeisenbergMC` already handles any neighbour table, colour classes for parallel updates and over-relaxation; extend `field()` to a sum over shells with couplings, add the DM term as $\mathbf D_{ij}\cdot(\mathbf S_i\times\mathbf S_j)$ in the local field, and use a colouring valid for all bonds included. For LT, `lat.bands(ks, {1: -J1, 2: -J2})` gives the isotropic part; build the anisotropic $3n_b\times3n_b$ matrix yourself from the cluster bond list. The exchange extraction itself is outside this repository; [Chapter 16](ch16-ab-initio-downfolding.md) describes the Wannier and cRPA steps that precede it.

---

## Further reading

* C. Lacroix, P. Mendels and F. Mila (eds.), *Introduction to Frustrated Magnetism* (Springer, 2011) — the standard graduate text; chapters on order by disorder, kagome, pyrochlore and spin ice.
* A. P. Ramirez, *Annu. Rev. Mater. Sci.* **24**, 453 (1994) — strongly geometrically frustrated magnets and the frustration parameter.
* L. Balents, *Nature* **464**, 199 (2010) — spin liquids in frustrated magnets (bridge to Chapter 24).
* J. M. Luttinger and L. Tisza, *Phys. Rev.* **70**, 954 (1946) — the Luttinger-Tisza method.
* G. H. Wannier, *Phys. Rev.* **79**, 357 (1950) — the triangular Ising antiferromagnet.
* P. W. Anderson, *Phys. Rev.* **102**, 1008 (1956) — ice-like degeneracy on the pyrochlore (spinel B-site) lattice.
* J. Villain, R. Bidaux, J.-P. Carton and R. Conte, *J. Phys. (Paris)* **41**, 1263 (1980) — order by disorder.
* C. L. Henley, *Phys. Rev. Lett.* **62**, 2056 (1989) — ordering due to disorder in the $J_1$-$J_2$ model; P. Chandra, P. Coleman and A. I. Larkin, *Phys. Rev. Lett.* **64**, 88 (1990) — Ising-nematic transition.
* J. T. Chalker, P. C. W. Holdsworth and E. F. Shender, *Phys. Rev. Lett.* **68**, 855 (1992); D. A. Huse and A. D. Rutenberg, *Phys. Rev. B* **45**, 7536 (1992) — classical kagome, coplanarity, $11/12$.
* R. Moessner and J. T. Chalker, *Phys. Rev. Lett.* **80**, 2929 (1998) and *Phys. Rev. B* **58**, 12049 (1998) — Maxwell counting, pyrochlore classical spin liquid.
* D. L. Bergman, C. Wu and L. Balents, *Phys. Rev. B* **78**, 125104 (2008) — flat bands and band touching from real-space topology.
* S. V. Isakov, K. Gregor, R. Moessner and S. L. Sondhi, *Phys. Rev. Lett.* **93**, 167204 (2004); C. L. Henley, *Phys. Rev. B* **71**, 014424 (2005); C. L. Henley, *Annu. Rev. Condens. Matter Phys.* **1**, 179 (2010) — dipolar correlations, pinch points, the Coulomb phase.
* L. Pauling, *J. Am. Chem. Soc.* **57**, 2680 (1935) — the ice entropy; J. F. Nagle, *J. Math. Phys.* **7**, 1484 (1966) — series for the ice entropy.
* M. J. Harris, S. T. Bramwell, D. F. McMorrow, T. Zeiske and K. W. Godfrey, *Phys. Rev. Lett.* **79**, 2554 (1997); A. P. Ramirez, A. Hayashi, R. J. Cava, R. Siddharthan and B. S. Shastry, *Nature* **399**, 333 (1999); B. C. den Hertog and M. J. P. Gingras, *Phys. Rev. Lett.* **84**, 3430 (2000) — spin ice.
* C. Castelnovo, R. Moessner and S. L. Sondhi, *Nature* **451**, 42 (2008) — magnetic monopoles in spin ice.
* J. S. Gardner, M. J. P. Gingras and J. E. Greedan, *Rev. Mod. Phys.* **82**, 53 (2010) — magnetic pyrochlore oxides.
* A. Kitaev, *Ann. Phys.* **321**, 2 (2006) — the honeycomb model, exact solution.
* G. Jackeli and G. Khaliullin, *Phys. Rev. Lett.* **102**, 017205 (2009) — Kitaev couplings in iridates.
* A. Banerjee *et al.*, *Nat. Mater.* **15**, 733 (2016) — proximate Kitaev behaviour in $\alpha$-RuCl$_3$; H. Takagi, T. Takayama, G. Jackeli, G. Khaliullin and S. E. Nagler, *Nat. Rev. Phys.* **1**, 264 (2019) — review of Kitaev materials.
* J. S. Helton *et al.*, *Phys. Rev. Lett.* **98**, 107204 (2007); T.-H. Han *et al.*, *Nature* **492**, 406 (2012); M. R. Norman, *Rev. Mod. Phys.* **88**, 041002 (2016) — herbertsmithite.
* S. Yan, D. A. Huse and S. R. White, *Science* **332**, 1173 (2011) — DMRG for the spin-1/2 kagome AFM.
* S. Nakatsuji, N. Kiyohara and T. Higo, *Nature* **527**, 212 (2015) — anomalous Hall effect in Mn$_3$Sn.
* L. Ye *et al.*, *Nature* **555**, 638 (2018) — massive Dirac fermions in kagome Fe$_3$Sn$_2$.
* S.-H. Lee *et al.*, *Nature* **418**, 856 (2002) — emergent spin clusters in the spinel ZnCr$_2$O$_4$.
* X. Wan, A. M. Turner, A. Vishwanath and S. Y. Savrasov, *Phys. Rev. B* **83**, 205101 (2011) — all-in-all-out order and Weyl semimetal in pyrochlore iridates.
* R. Melzi *et al.*, *Phys. Rev. Lett.* **85**, 1318 (2000) — Li$_2$VOSiO$_4$, a $J_1$-$J_2$ square-lattice magnet.
