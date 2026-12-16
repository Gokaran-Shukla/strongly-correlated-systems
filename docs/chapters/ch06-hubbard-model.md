# Chapter 06 — The Hubbard model: limits, symmetries and exact results

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch06-hubbard-model/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch06-hubbard-model/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive the Hubbard model from the Coulomb interaction written in a Wannier basis, and say precisely which integrals are dropped and why.
    - Attach realistic numbers ($t$, $U$, $U/W$) to cuprates, vanadates, organics, kagome metals and moiré flat bands.
    - Prove the charge U(1), spin SU(2), particle–hole and $\eta$-pairing symmetries, and use them to organise the spectrum.
    - Solve the atomic limit and the two-site dimer exactly, and state and use Lieb's theorem, Lieb–Mattis, Nagaoka and flat-band ferromagnetism.
    - Quote and evaluate the Lieb–Wu Bethe-ansatz energy and Mott gap of the 1D chain and benchmark exact diagonalisation against them.
    - Write the extended (U–V) and multi-orbital Hubbard–Kanamori models, and explain what changes on non-bipartite lattices such as kagome and triangular.

**Prerequisites:** Chapters [1](ch01-second-quantisation.md), [2](ch02-lattices-test-beds.md), [3](ch03-greens-functions.md) · **Lab:** `code/labs/ch06_hubbard_model.py` · **Test beds:** 1D chain, Lieb lattice, kagome, square, triangular

The Hubbard model is to correlated electrons what the harmonic oscillator is to quantum mechanics: the simplest Hamiltonian that contains the essential competition, here between delocalisation (band energy, scale $t$) and local repulsion (scale $U$). Almost every later chapter either solves it with a new method (mean field in [Chapter 9](ch09-mean-field.md), ED in [Chapter 10](ch10-exact-diagonalisation.md), QMC in [Chapter 11](ch11-quantum-monte-carlo.md), DMFT in [Chapter 14](ch14-dmft.md), FRG in [Chapter 18](ch18-functional-rg.md)) or derives it, with realistic parameters, from first principles ([Chapter 16](ch16-ab-initio-downfolding.md)). This chapter collects what is known *exactly*, because exact results are the benchmarks every approximation must pass.

**Conventions.** $\hbar = k_B = 1$. The hopping Hamiltonian is $H_t = \sum_{ij\sigma} T_{ij} c^\dagger_{i\sigma} c_{j\sigma}$ with $T_{ij} = -t$ on nearest-neighbour bonds ($t>0$ unless stated), exactly as `scslib` builds it. On the kagome lattice with this sign the flat band sits at $E=+2t$ (top of the spectrum). Spin operators are $\mathbf S_i = \tfrac12 \sum_{\sigma\sigma'} c^\dagger_{i\sigma}\boldsymbol\sigma_{\sigma\sigma'}c_{i\sigma'}$.

## 6.1 From the Coulomb interaction to the Hubbard model

### 6.1.1 The Hamiltonian in a Wannier basis

Start from electrons in a periodic potential with the full Coulomb interaction $v(\mathbf r - \mathbf r') = e^2/(4\pi\varepsilon_0 |\mathbf r - \mathbf r'|)$. Choose a set of localised Wannier functions $w_i(\mathbf r)$, one per site $i$ for now (one orbital per site; the multi-orbital case is in Section 6.8). The field operator is $\psi_\sigma(\mathbf r) = \sum_i w_i(\mathbf r) c_{i\sigma}$, and inserting it into the second-quantised Hamiltonian of [Chapter 1](ch01-second-quantisation.md) gives

$$
H = \sum_{ij\sigma} T_{ij}\, c^\dagger_{i\sigma} c_{j\sigma}
+ \frac12 \sum_{ijkl}\sum_{\sigma\sigma'} \langle ij|v|kl\rangle\,
c^\dagger_{i\sigma} c^\dagger_{j\sigma'} c_{l\sigma'} c_{k\sigma},
\tag{6.1}
$$

with the one-body matrix element $T_{ij} = \int w_i^*(\mathbf r)\,[-\nabla^2/2m + V_{\rm ion}(\mathbf r)]\, w_j(\mathbf r)\,d\mathbf r$ and the two-body integral

$$
\langle ij|v|kl\rangle = \int d\mathbf r\, d\mathbf r'\;
w_i^*(\mathbf r)\, w_j^*(\mathbf r')\, v(\mathbf r - \mathbf r')\, w_k(\mathbf r)\, w_l(\mathbf r') .
\tag{6.2}
$$

Equation (6.1) is exact within the chosen band manifold; nothing has been thrown away yet except the bands not represented by the $w_i$ (their effect is to screen $v$, see Section 6.1.3).

### 6.1.2 Classifying the integrals

Because the $w_i$ are localised, the integrals fall off quickly with the distances between the four sites. For one orbital per site, the largest ones involve at most two distinct sites $i \neq j$ (Hubbard, 1963):

| integral | name | operator it generates |
|---|---|---|
| $U = \langle ii\vert v\vert ii\rangle$ | on-site (Hubbard) repulsion | $U\, n_{i\uparrow}n_{i\downarrow}$ |
| $V_{ij} = \langle ij\vert v\vert ij\rangle$ | inter-site density–density | $V_{ij}\, n_i n_j$ |
| $J^F_{ij} = \langle ij\vert v\vert ji\rangle$ | direct (Coulomb) exchange | $-J^F_{ij}\,(2\mathbf S_i\cdot\mathbf S_j + \tfrac12 n_i n_j)$ |
| $X_{ij} = \langle ii\vert v\vert ij\rangle$ | bond charge / density-assisted hopping | $X_{ij}\,(c^\dagger_{i\sigma}c_{j\sigma}+{\rm h.c.})(n_{i,-\sigma}+n_{j,-\sigma})$ |
| $P_{ij} = \langle ii\vert v\vert jj\rangle$ | pair hopping | $P_{ij}\,(c^\dagger_{i\uparrow}c^\dagger_{i\downarrow}c_{j\downarrow}c_{j\uparrow} + {\rm h.c.})$ |

Let us derive the two least obvious rows. For the exchange integral the relevant part of Eq. (6.1) is

$$
\frac12\sum_{i\neq j}\sum_{\sigma\sigma'} J^F_{ij}\, c^\dagger_{i\sigma}c^\dagger_{j\sigma'}c_{i\sigma'}c_{j\sigma}.
$$

Anticommute $c_{i\sigma'}$ to the left past $c^\dagger_{j\sigma'}$ (different modes, sign $-1$):

$$
c^\dagger_{i\sigma}c^\dagger_{j\sigma'}c_{i\sigma'}c_{j\sigma}
= - c^\dagger_{i\sigma}c_{i\sigma'}\, c^\dagger_{j\sigma'}c_{j\sigma}.
$$

The spin identity $\sum_{\sigma\sigma'} c^\dagger_{i\sigma}c_{i\sigma'}c^\dagger_{j\sigma'}c_{j\sigma} = 2\mathbf S_i\cdot\mathbf S_j + \tfrac12 n_i n_j$ (Problem 6.1) then gives

$$
H_{J^F} = -\sum_{\langle ij\rangle} J^F_{ij}\left(2\mathbf S_i\cdot\mathbf S_j + \tfrac12 n_in_j\right),
\tag{6.3}
$$

a *ferromagnetic* coupling (Hund's rule between sites). For pair hopping only $\sigma'\neq\sigma$ survives in $c^\dagger_{i\sigma}c^\dagger_{i\sigma'}c_{j\sigma'}c_{j\sigma}$ (Pauli), and the two spin orders give the same operator, so $\tfrac12\sum_{i\ne j}P_{ij}\cdot 2\, c^\dagger_{i\uparrow}c^\dagger_{i\downarrow}c_{j\downarrow}c_{j\uparrow}$ results. For real Wannier functions $P_{ij} = J^F_{ij}$.

**Sizes.** Hubbard's original estimates for the narrow 3d bands of transition metals were, in round numbers, $U \sim 20$ eV, $V \sim 6$ eV, $X \sim 0.5$ eV and $J^F \sim 1/40$ eV for the *bare* integrals. The hierarchy $U \gg V \gg X \gg J^F$ follows from the overlap structure: $U$ and $V$ involve only densities $|w_i|^2$ and decay like $1/R$; $X$ needs one overlap density $w_i^* w_j$; $J^F$ and $P$ need two.

### 6.1.3 Screening, and why $U$ alone survives

The bare $U$ of order 20 eV is never what the electrons feel. Electrons in bands *not* included in the model (oxygen p states, other d orbitals, s–p bands) polarise and reduce the effective interaction. Constrained RPA ([Chapter 16](ch16-ab-initio-downfolding.md)) computes exactly this partially screened interaction,

$$
W_r(\omega) = \left[1 - v\,P_r(\omega)\right]^{-1} v ,
\tag{6.4}
$$

where $P_r$ is the polarisation with all transitions *inside* the target manifold removed. Typical static values for 3d oxides are a few eV. The long-range tail $V_{ij}$ is screened even more efficiently in metals, which is the usual (heuristic) justification for keeping only the on-site term:

$$
\boxed{H = -\sum_{ij\sigma} t_{ij}\left(c^\dagger_{i\sigma}c_{j\sigma}+{\rm h.c.}\right)
+ U\sum_i n_{i\uparrow}n_{i\downarrow} - \mu\sum_{i\sigma} n_{i\sigma}.}
\tag{6.5}
$$

!!! warning "Common mistake"
    "The Hubbard $U$" is not a property of an atom. It depends on which bands you keep: a one-band model of the cuprate $d_{x^2-y^2}$ band, a three-band Cu–O model and a five-orbital Cu d model have different $U$ (and different $t$). Always quote $U$ together with the model it belongs to. The same holds for kagome metals: a model of the V $d$ shell of CsV$_3$Sb$_5$ and a model of the few bands near the van Hove points need different interactions.

!!! note "When the neglected terms come back"
    The inter-site $V$ is essential for charge order and bond order (Section 6.7 and [Chapter 19](ch19-density-waves.md)); $X$ breaks particle–hole symmetry and has been discussed for hole superconductivity; $J^F$ and pair hopping become the Hund's coupling $J$ once several orbitals sit on one atom (Section 6.8, [Chapter 26](ch26-hunds-metals.md)).

## 6.2 Typical parameters for real materials

The dimensionless control parameter is $U/W$, where $W$ is the bandwidth of the correlated band ($W = 4t$ in 1D, $8t$ on the square lattice, $6t$ for the kagome dispersive bands plus a flat band). Representative, model-dependent ranges (from cRPA, constrained LDA and spectroscopy; treat them as "typical", not definitive):

| system | correlated states | hopping / width | $U$ | regime |
|---|---|---|---|---|
| La$_2$CuO$_4$ (one-band model) | Cu $d_{x^2-y^2}$–O $p$ antibonding band | $t \approx 0.35$–$0.45$ eV | $U/t \approx 8$–$12$ | Mott (charge-transfer) insulator |
| SrVO$_3$ | V $t_{2g}$, $d^1$ | $W \approx 2$–$2.5$ eV | $\approx 3$–$5$ eV | correlated metal, $m^*/m \approx 2$ |
| NiO | Ni $e_g$, $d^8$ | $W$ of a few eV | $\approx 7$–$9$ eV | charge-transfer insulator |
| $\kappa$-(BEDT-TTF)$_2X$ | dimer orbital on a triangular lattice | $t \sim 50$ meV | $U/t \sim 6$–$10$ | near the Mott transition |
| herbertsmithite ZnCu$_3$(OH)$_6$Cl$_2$ | Cu $d^9$ on kagome | small | $U \gg t$ | Mott insulator, $J \approx 15$–$17$ meV |
| AV$_3$Sb$_5$ (A = K, Rb, Cs) | V $d$ on kagome | $W$ of several eV | a few eV, strongly screened | weak to intermediate coupling metal |
| twisted bilayer graphene | moiré flat bands | $W \lesssim 10$ meV | tens of meV | $U/W \gtrsim 1$ |

!!! example "Kagome check"
    For the kagome metals AV$_3$Sb$_5$ the van Hove singularities at M lie close to $E_F$, and the physics is usually discussed at weak-to-intermediate coupling (RPA, FRG; [Chapters 17](ch17-rpa-instabilities.md) and [18](ch18-functional-rg.md)). For kagome *insulators* such as herbertsmithite the opposite limit applies: one hole per Cu, $U\gg t$, and the low-energy physics is a spin model ([Chapter 7](ch07-strong-coupling.md)). The same lattice therefore appears at both ends of the $U/W$ axis, which is why it is the running test bed of this course.

## 6.3 Symmetries

Symmetries label eigenstates, produce degeneracies, protect exact statements and reduce the cost of ED. We prove each one.

### 6.3.1 Charge U(1)

$N = \sum_{i\sigma} n_{i\sigma}$ commutes with every term of Eq. (6.5): hopping moves one electron, the interaction and $\mu N$ are diagonal in occupation numbers. Hence $[H, N] = 0$ and $H$ is invariant under $c_{i\sigma}\to e^{i\theta}c_{i\sigma}$. Separately, $N_\uparrow$ and $N_\downarrow$ are conserved (the hopping is spin diagonal), which is what the `(nup, ndn)` sectors of `scslib` exploit.

### 6.3.2 Spin SU(2)

The total spin $\mathbf S = \sum_i \mathbf S_i$ obeys $[\mathbf S, H_t]=0$ because $\sum_\sigma c^\dagger_{i\sigma}c_{j\sigma}$ is a scalar under spin rotations. For the interaction, use the single-site identity

$$
\mathbf S_i^2 = \tfrac34\left(n_i - 2 n_{i\uparrow}n_{i\downarrow}\right),
\tag{6.6}
$$

proved by checking the four states of a site: $|0\rangle$ and $|\uparrow\downarrow\rangle$ have $\mathbf S_i^2 = 0$ and $n_i - 2n_{i\uparrow}n_{i\downarrow} = 0$; $|\sigma\rangle$ has $\mathbf S_i^2 = 3/4$ and $n_i - 2n_{i\uparrow}n_{i\downarrow} = 1$. Therefore

$$
U\sum_i n_{i\uparrow}n_{i\downarrow} = \frac U2 N - \frac{2U}{3}\sum_i \mathbf S_i^2 ,
\tag{6.7}
$$

which is manifestly rotation invariant. Equation (6.7) also says that $U>0$ favours *local moments* ($\mathbf S_i^2$ large) without choosing their direction: the moment directions are decided by the much smaller superexchange of [Chapter 7](ch07-strong-coupling.md).

### 6.3.3 Particle–hole symmetry on bipartite lattices

A lattice is bipartite if its sites split into A and B with hopping only between A and B (chain, square, honeycomb, Lieb, cubic). Define $\epsilon_i = +1$ on A and $-1$ on B and the transformation

$$
c_{i\sigma} \;\to\; \epsilon_i\, c^\dagger_{i\sigma}.
\tag{6.8}
$$

Hopping: for $i\in A$, $j\in B$,

$$
c^\dagger_{i\sigma}c_{j\sigma} \to \epsilon_i\epsilon_j\, c_{i\sigma}c^\dagger_{j\sigma} = -\epsilon_i\epsilon_j\, c^\dagger_{j\sigma}c_{i\sigma} = c^\dagger_{j\sigma}c_{i\sigma},
$$

so $H_t$ (a sum of a term and its Hermitian conjugate) is invariant. Interaction: $n_{i\sigma}\to 1-n_{i\sigma}$ gives

$$
n_{i\uparrow}n_{i\downarrow} \to 1 - n_{i\uparrow} - n_{i\downarrow} + n_{i\uparrow}n_{i\downarrow}.
$$

With $N_s$ sites the full Hamiltonian maps as

$$
H(\mu) \to H_t + U\sum_i n_{i\uparrow}n_{i\downarrow} - (U-\mu)N + (U-2\mu)N_s .
\tag{6.9}
$$

It is invariant (up to a constant) when $U - \mu = \mu$, i.e. at $\mu = U/2$. Consequences: (i) at $\mu = U/2$ the system is exactly half filled at every temperature; (ii) the spectral function obeys $A_{ii}(\omega) = A_{ii}(-\omega)$ (measured from $\mu$); (iii) energies at $N$ and $2N_s - N$ electrons are related by $E(2N_s-N) = E(N) + U(N_s - N)$.

!!! warning "Common mistake"
    On *any* lattice the map (6.8) with $\epsilon_i = 1$ sends $t \to -t$ (check the hopping algebra above with $\epsilon_i\epsilon_j = +1$). It is a symmetry only if the sign of $t$ can be gauged away, which requires a bipartite lattice. On kagome and triangular lattices $t$ and $-t$ are physically different systems; the lab verifies $E_t(N_e) = E_{-t}(2N_s - N_e) + U(N_e - N_s)$ to machine precision on a 12-site kagome cluster and shows that $E_t(N_e)$ and $E_t(2N_s - N_e)$ are *not* related.

A second transformation acts on one spin species only (Shiba): $c_{i\downarrow}\to\epsilon_i c^\dagger_{i\downarrow}$, $c_{i\uparrow}\to c_{i\uparrow}$. It maps $U\to -U$ and exchanges spin and charge: $S^z_i \leftrightarrow \tfrac12(n_i - 1)$ and $S^+_i \leftrightarrow \epsilon_i c^\dagger_{i\uparrow}c^\dagger_{i\downarrow}$. Antiferromagnetism of the repulsive model at half filling becomes coexisting charge-density-wave and s-wave pairing of the attractive model.

### 6.3.4 $\eta$-pairing and SO(4)

On a bipartite lattice define (Yang, 1989)

$$
\eta^\dagger = \sum_i \epsilon_i\, c^\dagger_{i\uparrow}c^\dagger_{i\downarrow},\qquad
\eta = (\eta^\dagger)^\dagger,\qquad
\eta^z = \tfrac12 (N - N_s).
\tag{6.10}
$$

These obey SU(2) commutation relations ($[\eta^+,\eta^-]=2\eta^z$, Problem 6.2). Now compute commutators with $H$:

1. *Interaction.* On one site, $c^\dagger_{i\uparrow}c^\dagger_{i\downarrow}$ acts only on the empty site and produces a doubly occupied one, so $n_{i\uparrow}n_{i\downarrow}c^\dagger_{i\uparrow}c^\dagger_{i\downarrow} = c^\dagger_{i\uparrow}c^\dagger_{i\downarrow}$ and $c^\dagger_{i\uparrow}c^\dagger_{i\downarrow}n_{i\uparrow}n_{i\downarrow}=0$. Hence $[U\sum_j n_{j\uparrow}n_{j\downarrow},\eta^\dagger] = U\eta^\dagger$.
2. *Chemical potential.* $[-\mu N, \eta^\dagger] = -2\mu\eta^\dagger$.
3. *Hopping.* A direct calculation for one bond gives
   $[\sum_\sigma(c^\dagger_{i\sigma}c_{j\sigma}+c^\dagger_{j\sigma}c_{i\sigma}),\ \epsilon_ic^\dagger_{i\uparrow}c^\dagger_{i\downarrow}+\epsilon_jc^\dagger_{j\uparrow}c^\dagger_{j\downarrow}] = (\epsilon_i+\epsilon_j)(c^\dagger_{i\uparrow}c^\dagger_{j\downarrow}+c^\dagger_{j\uparrow}c^\dagger_{i\downarrow})$,
   which vanishes because $\epsilon_i = -\epsilon_j$ on every bond.

Therefore

$$
[H, \eta^\dagger] = (U - 2\mu)\,\eta^\dagger .
\tag{6.11}
$$

At $\mu = U/2$ the Hamiltonian commutes with both SU(2) algebras, spin and $\eta$; together they form SO(4) $\cong$ SU(2)$\times$SU(2)/$\mathbb Z_2$ (Yang and Zhang, 1990). For any $\mu$, Eq. (6.11) says that if $|\psi\rangle$ is an eigenstate with energy $E$, then $(\eta^\dagger)^m|\psi\rangle$ (if nonzero) is an eigenstate with energy $E + m(U-2\mu)$. The "$\eta$-pairing states" $(\eta^\dagger)^m|0\rangle$ have off-diagonal long-range order with momentum $(\pi,\pi)$, but for $U>0$ they are excited states (Quiz Q4), so they do not imply superconductivity of the ground state.

## 6.4 Exact limits

### 6.4.1 $U = 0$: the band limit

With $U=0$, $H = \sum_{\mathbf k\sigma}(\varepsilon_{\mathbf k}-\mu)c^\dagger_{\mathbf k\sigma}c_{\mathbf k\sigma}$ and the ground state is the Fermi sea. For the 1D chain at half filling, $\varepsilon_k = -2t\cos k$, the occupied states are $|k|<\pi/2$, and

$$
\frac{E_0}{L} = 2\int_{-\pi/2}^{\pi/2}\frac{dk}{2\pi}(-2t\cos k) = -\frac{4t}{\pi} \approx -1.2732\,t .
\tag{6.12}
$$

This is the $U\to 0$ limit of the Lieb–Wu formula (Section 6.6), and the lab checks it numerically.

### 6.4.2 $t = 0$: the atomic limit

A single site has four states: $|0\rangle$ (energy 0), $|\sigma\rangle$ (energy $-\mu$, twice) and $|\uparrow\downarrow\rangle$ (energy $U-2\mu$). The Lehmann representation of [Chapter 3](ch03-greens-functions.md) with $Z = 1 + 2e^{\beta\mu} + e^{-\beta(U-2\mu)}$ gives

$$
G_\sigma(i\omega_n) = \frac{1 - \langle n_{-\sigma}\rangle}{i\omega_n + \mu} + \frac{\langle n_{-\sigma}\rangle}{i\omega_n + \mu - U}.
\tag{6.13}
$$

The derivation: the transition $|0\rangle\to|\sigma\rangle$ (weight $\langle(1-n_\sigma)(1-n_{-\sigma})\rangle$) and $|{-\sigma}\rangle\to|\uparrow\downarrow\rangle$ (weight $\langle (1-n_\sigma) n_{-\sigma}\rangle$) have excitation energies $-\mu$ and $U-\mu$; the reverse (removal) processes contribute the same poles with weights $\langle n_\sigma (1-n_{-\sigma})\rangle$ and $\langle n_\sigma n_{-\sigma}\rangle$. Summing weights per pole, $1-\langle n_{-\sigma}\rangle$ and $\langle n_{-\sigma}\rangle$ remain. At half filling ($\mu = U/2$, $\langle n_{-\sigma}\rangle = 1/2$) the spectral function is two delta functions at $\omega = \pm U/2$: the lower and upper Hubbard bands, separated by $U$. With $N_s$ sites and $t=0$ the half-filled ground state is $2^{N_s}$-fold degenerate (any spin configuration). Small $t$ lifts this degeneracy at order $t^2/U$; that is the whole subject of [Chapter 7](ch07-strong-coupling.md).

### 6.4.3 The two-site Hubbard model (dimer), solved exactly

Take two sites, $H = -t\sum_\sigma(c^\dagger_{1\sigma}c_{2\sigma}+{\rm h.c.}) + U\sum_i n_{i\uparrow}n_{i\downarrow}$, two electrons, $S^z=0$. Basis:

$$
|a\rangle = c^\dagger_{1\uparrow}c^\dagger_{2\downarrow}|0\rangle,\quad
|b\rangle = c^\dagger_{1\downarrow}c^\dagger_{2\uparrow}|0\rangle,\quad
|D_1\rangle = c^\dagger_{1\uparrow}c^\dagger_{1\downarrow}|0\rangle,\quad
|D_2\rangle = c^\dagger_{2\uparrow}c^\dagger_{2\downarrow}|0\rangle.
$$

Act with the hopping on $|a\rangle$. Moving the down electron from 2 to 1: $c_{2\downarrow}c^\dagger_{1\uparrow}c^\dagger_{2\downarrow}|0\rangle = -c^\dagger_{1\uparrow}|0\rangle$, then $c^\dagger_{1\downarrow}(-c^\dagger_{1\uparrow})|0\rangle = |D_1\rangle$. Moving the up electron from 1 to 2: $c^\dagger_{2\uparrow}c_{1\uparrow}|a\rangle = |D_2\rangle$. So $H_t|a\rangle = -t(|D_1\rangle + |D_2\rangle)$. The same steps give $H_t|b\rangle = +t(|D_1\rangle+|D_2\rangle)$. In the symmetry-adapted basis

$$
|S\rangle = \tfrac{1}{\sqrt2}(|a\rangle - |b\rangle),\quad
|T_0\rangle = \tfrac{1}{\sqrt2}(|a\rangle + |b\rangle),\quad
|D_\pm\rangle = \tfrac{1}{\sqrt2}(|D_1\rangle \pm |D_2\rangle),
$$

the Hamiltonian is block diagonal: $H|T_0\rangle = 0$, $H|D_-\rangle = U|D_-\rangle$, and in the $\{|S\rangle, |D_+\rangle\}$ block

$$
H = \begin{pmatrix} 0 & -2t \\ -2t & U\end{pmatrix},\qquad
E_\pm = \frac U2 \pm \sqrt{\frac{U^2}{4}+4t^2}.
\tag{6.14}
$$

The ground state is the singlet with $E_0 = U/2 - \sqrt{U^2/4+4t^2}$; the three triplet states have $E=0$. The singlet–triplet splitting

$$
J_{\rm dimer} = 0 - E_0 = \sqrt{\frac{U^2}{4}+4t^2}-\frac U2 = \frac{4t^2}{U} - \frac{16t^4}{U^3} + O\!\left(\frac{t^6}{U^5}\right)
\tag{6.15}
$$

is the exact superexchange of the dimer, the seed of [Chapter 7](ch07-strong-coupling.md). By Hellmann–Feynman the double occupancy is $\langle n_{1\uparrow}n_{1\downarrow}+n_{2\uparrow}n_{2\downarrow}\rangle = \partial E_0/\partial U = \tfrac12 - \tfrac{U}{4\sqrt{U^2/4+4t^2}}$, which goes from $1/2$ at $U=0$ (uncorrelated) to $2t^2/U^2$ at large $U$.

## 6.5 Exact theorems on magnetism

### 6.5.1 Marshall sign and Lieb–Mattis

For the Heisenberg model $H = J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j$ ($J>0$) on a bipartite lattice, rotate every B spin by $\pi$ about $z$: $S^\pm_j \to -S^\pm_j$ for $j\in B$. In the $S^z$ basis the off-diagonal elements $\tfrac J2(S^+_iS^-_j + {\rm h.c.})$ become $-\tfrac J2(\ldots)$, i.e. all non-positive. In each connected $S^z$ sector the Perron–Frobenius theorem then says the lowest state is unique and has strictly positive amplitudes in the rotated basis (Marshall's sign rule: in the original basis the sign is $(-1)^{N_\uparrow(B)}$). Lieb and Mattis (1962) used this to show that the ground state has total spin

$$
S_0 = \tfrac12 \left| N_A - N_B \right| ,
\tag{6.16}
$$

and that $E_0(S)$ increases monotonically for $S\ge S_0$ (ordering of energy levels). The argument: the positive ground state of each $S^z$ sector overlaps with a positive reference state of known spin, which fixes $S$.

### 6.5.2 Lieb's theorem for the Hubbard model

Lieb (1989) extended this to the Hubbard model itself, at any $U>0$:

!!! note "Lieb's theorem"
    Let the lattice be bipartite and connected, with arbitrary real hoppings between A and B (any range, any magnitude, but no A–A or B–B hopping), on-site $U_i>0$, and $N = N_A + N_B$ electrons (half filling). Then the ground state is unique up to the trivial $(2S+1)$-fold degeneracy and has spin $S = \tfrac12|N_A - N_B|$.

The proof uses *spin-reflection positivity*: writing a state as a matrix $W_{\alpha\beta}$ over up- and down-configurations, the energy becomes a functional with $E(|W|)\le E(W)$, so a positive semidefinite ground state exists, and connectivity gives uniqueness. Note its strength: it holds at *all* $U>0$, not only in the Heisenberg limit.

**The Lieb lattice.** The Lieb lattice (CuO$_2$-plane geometry: Cu corners A plus O edge sites B) has $N_A = 1$, $N_B = 2$ per cell, so Lieb's theorem predicts a *ferrimagnetic* ground state with $S = N_{\rm cells}/2$ for any $U>0$. The non-interacting spectrum has a flat band at $E=0$ with $N_B - N_A$ states (Chapter 2); at half filling it is exactly half filled, and the interaction polarises it. The lab confirms $S=2$ on a 12-site (2×2-cell) periodic cluster at $U = 2t$ and $4t$, even though this cluster has two *extra* accidental zero modes (6 instead of 4). Electronic Lieb lattices have been built atom by atom, for example with CO molecules on Cu(100) (Slot *et al.*, 2017; Drost *et al.*, 2017).

### 6.5.3 Nagaoka ferromagnetism

Consider $U = \infty$ and *one* hole away from half filling ($N = N_s - 1$). Nagaoka (1966) and Thouless (1965) showed that, under conditions on the lattice, the ground state is the *fully polarised* ferromagnet. Tasaki's clean formulation: write $H = \sum_{xy\sigma} t_{xy}c^\dagger_{x\sigma}c_{y\sigma}$ (note the sign: $t_{xy}$ is the matrix element itself); if $t_{xy}\ge 0$ for all $x\neq y$ and the lattice satisfies a connectivity condition (exchanging two spins can be achieved by moving the hole around loops), then the ground states include the $S_{\max} = N/2$ multiplet. The mechanism is kinetic: in a ferromagnetic background the hole moves freely and gains the full bandwidth, while in any other background its motion scrambles the spins and interferes destructively.

Two remarks connect this to later chapters. (i) On a bipartite lattice the sign of $t_{xy}$ is a gauge choice, so Nagaoka applies to both signs; the lab of [Chapter 7](ch07-strong-coupling.md) finds the Nagaoka state ($E=-4t$, $S = 9/2$) as the exact ground state of one hole on a 10-site square cluster for $U \gtrsim 30t$. (ii) On kagome and triangular lattices the sign matters: in the `scslib` convention ($T_{ij} = -t$), $t_{xy}\ge 0$ means $t \le 0$, which is the sign that puts the kagome flat band at the *bottom*. Whether Nagaoka survives a finite hole density in the thermodynamic limit is not settled by the theorem, and numerical work suggests the fully polarised state is unstable beyond small doping on the square lattice.

### 6.5.4 Flat-band ferromagnetism (Mielke, Tasaki)

If the lowest single-particle band is exactly flat, then putting electrons into it with parallel spins costs no kinetic energy *and* no interaction energy, since parallel spins cannot doubly occupy a site. So the fully polarised state has energy $N\varepsilon_{\rm flat}$, the minimum allowed by the kinetic energy alone, and is therefore a ground state for any $U\geq 0$. Mielke (for line graphs such as kagome) and Tasaki (for decorated lattices) proved that when $N$ equals the number of flat-band states and $U>0$, the fully polarised multiplet is the *unique* ground state (under connectivity conditions on the localised flat-band states). Below complete filling the situation is subtler: electrons placed in *non-overlapping* localised states (on kagome, hexagon "plaquette" states) never meet, so their spins are free and low-spin states can be exactly degenerate with the ferromagnet. Ferromagnetism at partial flat-band filling is therefore a statement about overlap and percolation of the localised states, not a theorem for all fillings. The lab shows both faces: on the 12-site kagome cluster with the flat band at the bottom (5 flat-band states: $N_{\rm cells}+1$, because of the band touching at $\Gamma$), $N_e=2$ has 3 singlets degenerate with 10 triplets, while for $N_e=3,4,5$ *every* ground state is fully polarised, with a gap of $0.047$, $0.142$ and $0.314\,|t|$ to the lowest state orthogonal to the ferromagnetic multiplets; at $N_e=5$ the ferromagnetic multiplet is unique, and at $N_e = 6$ the ground state collapses to $S=0$. Kagome materials with flat bands close to $E_F$ (for example CoSn, FeSn, Fe$_3$Sn$_2$) are natural places to ask how much of this survives dispersion, spin–orbit coupling and multi-orbital physics.

Finally, recall what cannot happen: by Mermin–Wagner the 2D Hubbard model has no Néel transition at $T>0$ (inter-layer coupling or anisotropy restores it in real materials), and in 1D even $T=0$ order is only quasi-long-ranged.

## 6.6 The one-dimensional Hubbard model: Lieb–Wu

In 1D the Hubbard model with nearest-neighbour hopping is integrable. Lieb and Wu (1968) solved it by Bethe ansatz. For $N$ electrons with $M$ down spins, the charge rapidities $k_j$ and spin rapidities $\lambda_\alpha$ satisfy

$$
\begin{aligned}
L k_j &= 2\pi I_j - \sum_{\beta=1}^{M} 2\arctan\!\left(\frac{4(\sin k_j - \lambda_\beta)}{U/t}\right),\\
\sum_{j=1}^{N} 2\arctan\!\left(\frac{4(\lambda_\alpha-\sin k_j)}{U/t}\right) &= 2\pi J_\alpha + \sum_{\beta=1}^{M}2\arctan\!\left(\frac{2(\lambda_\alpha - \lambda_\beta)}{U/t}\right),
\end{aligned}
\tag{6.17}
$$

with $E = -2t\sum_j\cos k_j$ and quantum numbers $I_j, J_\alpha$. In the thermodynamic limit at half filling the ground state gives the closed form

$$
\boxed{\frac{E_0}{L} = -4t\int_0^\infty \frac{d\omega}{\omega}\,\frac{J_0(\omega)\,J_1(\omega)}{1+e^{\omega U/2t}}}
\tag{6.18}
$$

with Bessel functions $J_0, J_1$. Checks: at $U=0$ the denominator is 2 and $\int_0^\infty J_0J_1\,d\omega/\omega = 2/\pi$, giving $-4t/\pi$ (Eq. 6.12). At large $U$ only $\omega\lesssim 2t/U$ contributes, where $J_0(\omega)J_1(\omega)/\omega\approx 1/2$; expanding the Fermi-like factor in powers of $e^{-\omega U/2t}$ (Problem 6.5) gives $E_0/L \to -4\ln 2\,t^2/U$, which is the Bethe-ansatz energy of the Heisenberg chain, $J(\tfrac14 - \ln 2)$, with $J = 4t^2/U$, after subtracting the constant $J/4$ per bond carried by the $-\tfrac14 n_in_j$ term of [Chapter 7](ch07-strong-coupling.md).

**The Mott gap.** The charge gap $\Delta_c = E_0(N+1)+E_0(N-1)-2E_0(N)$ at half filling is

$$
\Delta_c = \frac{16t^2}{U}\int_1^\infty dy\,\frac{\sqrt{y^2-1}}{\sinh(2\pi t y/U)}.
\tag{6.19}
$$

It is positive for *every* $U>0$: the half-filled 1D Hubbard chain is a Mott insulator at arbitrarily weak coupling. The asymptotes are

$$
\Delta_c \simeq \frac{8}{\pi}\sqrt{tU}\,e^{-2\pi t/U}\quad (U\ll t),\qquad
\Delta_c \simeq U - 4t + 8\ln 2\,\frac{t^2}{U}\quad (U\gg t).
\tag{6.20}
$$

The weak-coupling gap is exponentially small, which no finite order of perturbation theory captures; the mechanism is *umklapp* scattering, two right-movers scattering into two left-movers with momentum transfer $4k_F = 2\pi$, which is allowed only at half filling. The strong-coupling gap is $U$ minus the kinetic energy gained by the added particle and hole, each of which moves in a band of width $4t$ ($U - 2\cdot 2t$). Spin excitations, by contrast, are gapless (spinons), and the low-energy theory is a Luttinger liquid in the spin sector only: spin–charge separation. Away from half filling both sectors are gapless.

!!! tip "Use the exact 1D results as unit tests"
    Any new solver or variational ansatz should reproduce Eqs. (6.18) and (6.19); the lab's `lieb_wu_energy` and `lieb_wu_gap` evaluate them.

## 6.7 The extended Hubbard model

Adding the inter-site density–density term,

$$
H_{UV} = H_{\rm Hub} + \sum_{\langle ij\rangle} V\, n_in_j ,
\tag{6.21}
$$

introduces a competition between spin order and charge order. In the atomic limit at half filling compare two configurations on a lattice with coordination $z$:

* one electron per site (the spin-density-wave or Mott state): every bond has $n_in_j = 1$, there are $z/2$ bonds per site, so $E/N_s = zV/2$;
* alternating empty and doubly occupied sites (CDW): half the sites cost $U$, every bond has $n_in_j = 2\cdot 0 = 0$, so $E/N_s = U/2$.

The CDW wins when $U < zV$. In 1D ($z=2$) the transition is near $U = 2V$, both at strong and (by g-ology) at weak coupling, with a bond-order-wave phase in a narrow window around the line at intermediate coupling. On the kagome lattice, $V$ is believed to be crucial for the charge-bond orders of AV$_3$Sb$_5$: at the van Hove fillings the Fermi-surface states at the three M points live on *different* sublattices ("sublattice interference", Kiesel and Thomale, 2012; Kiesel, Platt and Thomale, 2013), which suppresses the effect of on-site $U$ on the nesting channels and promotes the role of nearest-neighbour $V$. We return to this in [Chapters 17](ch17-rpa-instabilities.md), [18](ch18-functional-rg.md) and [29](ch29-kagome-metals.md).

## 6.8 Multi-orbital Hubbard–Kanamori model

When several orbitals $m = 1,\dots,M$ (for example the three $t_{2g}$ orbitals) sit on one atom, the same classification of Section 6.1.2 applied to on-site integrals gives intra-orbital $U = \langle mm|v|mm\rangle$, inter-orbital $U' = \langle mm'|v|mm'\rangle$, Hund's exchange $J = \langle mm'|v|m'm\rangle$ and pair hopping $J' = \langle mm|v|m'm'\rangle$. The Kanamori Hamiltonian is

$$
\begin{aligned}
H_K ={}& U\sum_m n_{m\uparrow}n_{m\downarrow}
+ U'\sum_{m<m'}\sum_{\sigma} n_{m\sigma}n_{m',-\sigma}
+ (U'-J)\sum_{m<m'}\sum_\sigma n_{m\sigma}n_{m'\sigma}\\
&- J\sum_{m\neq m'} c^\dagger_{m\uparrow}c_{m\downarrow}c^\dagger_{m'\downarrow}c_{m'\uparrow}
+ J'\sum_{m\neq m'} c^\dagger_{m\uparrow}c^\dagger_{m\downarrow}c_{m'\downarrow}c_{m'\uparrow}.
\end{aligned}
\tag{6.22}
$$

For real orbitals $J' = J$. Requiring invariance under orbital rotations (exact for $t_{2g}$ or $e_g$ within the cubic approximation, Problem 6.8) fixes

$$
U' = U - 2J .
\tag{6.23}
$$

**Two electrons in $t_{2g}$.** The 15 states split into (Problem 6.8) a high-spin triplet ($S=1$, orbital $T_1$, 9 states) at $U - 3J$; five singlets at $U - J$ (three inter-orbital singlets at $U'+J$ plus two intra-orbital combinations); and one fully symmetric intra-orbital singlet at $U + 2J$. Hund's rule (maximal spin first) is visible as the $2J$ splitting between the lowest two multiplets. Hund's coupling is the reason why "Hund's metals" (Fe pnictides, Sr$_2$RuO$_4$, and arguably several kagome metals with partially filled $d$ shells such as FeGe) are strongly correlated at moderate $U$ ([Chapter 26](ch26-hunds-metals.md)). The full $d$-shell (Slater) form with parameters $F^0, F^2, F^4$ reduces to Kanamori for $t_{2g}$ with $U = F^0 + \tfrac{4}{49}(F^2+F^4)$ and $J = \tfrac{3}{49}F^2 + \tfrac{20}{441}F^4$; this is the parametrisation used in most DFT+DMFT codes.

## 6.9 Non-bipartite lattices: kagome and triangular

Everything special about bipartite lattices fails on the triangular and kagome lattices:

1. **No particle–hole symmetry.** $t\to -t$ is not a gauge transformation; the electron- and hole-doped sides are different materials. On kagome with $T_{ij}=-t$, $t>0$, the flat band sits at the top ($+2t$, hole-like); with $t<0$ at the bottom. In AV$_3$Sb$_5$ the relevant physics is near the van Hove points, not the flat band, but in CoSn-type and FeSn-type compounds flat bands lie close to $E_F$.
2. **No Lieb or Lieb–Mattis theorem.** Antiferromagnetic exchange is frustrated: the Heisenberg limit of the half-filled triangular lattice orders in a 120° structure, while the kagome Heisenberg model is a leading spin-liquid candidate ([Chapters 23](ch23-frustration.md) and [24](ch24-spin-liquids.md)). In the Hubbard model at intermediate $U$ the triangular lattice is believed to host a non-magnetic insulating phase between metal and 120° order (relevant to the $\kappa$-organics), although its nature is still debated.
3. **No $\eta$-pairing SU(2).** The staggered sign $\epsilon_i$ of Eq. (6.10) does not exist on a lattice with odd loops.
4. **Odd loops and flux.** Hopping around a triangle with a phase gives a third-order scalar spin chirality term $\propto \sin\Phi\,\mathbf S_1\cdot(\mathbf S_2\times\mathbf S_3)\, t^3/U^2$; with real hoppings ($\Phi=0$) this term vanishes ([Chapter 7](ch07-strong-coupling.md)).
5. **Sign-dependent kinetic magnetism.** Nagaoka and flat-band ferromagnetism appear for one sign of $t$ and not the other (Section 6.5).

## 6.10 Worked examples

!!! example "Worked example 1 — Ground-state spin of a Lieb cluster without a computer"
    The 2×2-cell periodic Lieb cluster has 4 corner sites (A) and 8 edge sites (B). By Lieb's theorem the half-filled ground state has $S = (8-4)/2 = 2$, so the ground-state energy must be the same in sectors $S^z = 0,1,2$ and strictly higher in $S^z = 3$. The lab finds, at $U=4t$: $E_0(S^z=0) = E_0(1) = E_0(2) = -7.337767\,t$ and $E_0(3) = -6.825239\,t$.

!!! example "Worked example 2 — Particle–hole asymmetry on kagome"
    On the 12-site kagome cluster at $U = 4t$ ($t>0$), three electrons have $E_t(3) = -9.56054\,t$. For three *holes* (21 electrons) the lab prints $E_t(21) - 9U = -6.00000\,t$, i.e. $E_t(21) = 30\,t$. If the model were particle–hole symmetric these two numbers ($-9.56$ and $-6.00$) would coincide; they do not. The value $-6t$ is exact: by Problem 6.4, three holes in the $t>0$ model are three electrons in the $t<0$ model, which go into the flat band at $-2|t|$ with parallel spins and pay no $U$ — flat-band ferromagnetism appearing in the hole-doped kagome Hubbard model.

## Lab 06 — Exact limits, Lieb–Wu, Lieb's theorem and kagome flat bands

Run from the repository root:

```bash
python3 code/labs/ch06_hubbard_model.py
```

Because `scslib` orders all up modes before all down modes, a down-spin hop picks up no extra sign, so $H = \mathbb 1\otimes T_\uparrow + T_\downarrow\otimes\mathbb 1 + U D$ is a Kronecker sum of two spinless problems; the lab's vectorised builder is checked against `scslib.fock.hubbard_hamiltonian` and builds the 853 776-dimensional 12-site sector in about a second. The script runs in 35–55 s and prints "check passed" for every assertion.

**1. Dimer.** ED reproduces Eq. (6.14): $E_0 = -2.000000$, $-1.236068$, $-0.472136$ (units of $t$) at $U = 0, 2, 8$.

**2. Chain versus Lieb–Wu.** With closed-shell boundary conditions (periodic when $L/2$ is odd, antiperiodic when even) the finite-size error is smooth in $1/L^2$:

| $U/t$ | $L=6$ | $L=8$ | $L=10$ | $L=12$ | $1/L^2$ extrapolation | Lieb–Wu (6.18) |
|---|---|---|---|---|---|---|
| 2 | −0.901576 | −0.875548 | −0.863842 | −0.857596 | −0.843401 | −0.844374 |
| 4 | −0.611451 | −0.591381 | −0.583432 | −0.579704 | −0.571230 | −0.573729 |
| 8 | −0.341355 | −0.334084 | −0.331500 | −0.330239 | −0.327372 | −0.327531 |

The extrapolation from only $L=10, 12$ lands within $3\times 10^{-3}t$ of the exact result (checked by assertion). The lab also checks the integral against $-4t/\pi$ at $U\to0$ and $-4\ln2\,t^2/U$ at $U = 80t$, and the gap integral against $U - 4t + 8\ln 2\,t^2/U$ at $U = 40t$ (agreement to $10^{-4}$).

![Ground-state energy of the half-filled Hubbard chain from ED compared with Lieb–Wu, and the finite-size error versus 1/L².](../figures/ch06/chain_lieb_wu.png)

The charge gap converges much more slowly: at $U = 4t$, $\Delta_c = 2.6275, 2.2050, 1.9622\,t$ for $L = 6, 8, 10$ against the exact $1.2867\,t$; at $U = 8t$, $5.3581, 5.1382, 5.0222$ against $4.6795$. Energies converge fast, gaps slowly (Quiz Q6).

![Mott gap of the 1D Hubbard chain: Lieb–Wu formula and ED estimates.](../figures/ch06/chain_mott_gap.png)

**3. Lieb's theorem.** The 12-site Lieb cluster has single-particle levels $\pm2\sqrt2$, $\pm 2$ (twice) and six zero modes. At $U=2t$: $E_0(S^z=0,1,2) = -9.945234\,t$, $E_0(3) = -9.753238\,t$; at $U = 4t$ the values quoted in Worked example 1. Both confirm $S = 2$.

**4. Kagome.** The 12-site cluster ($t=+1$) has levels $-4$, $-2$ (×3), $0$ (×3), $+2$ (×5). The particle–hole identity holds to $10^{-8}$. For each $N_e$ the lab finds the lowest energy in every $S^z$ sector and reports the largest spin present in the ground manifold. For the flat band at the bottom it then goes further: it takes *all* fully polarised ground states, lowers them to the smallest $S^z$ with $S^- = \sum_i c^\dagger_{i\downarrow}c_{i\uparrow}$ (checking that they stay eigenstates, as SU(2) demands), and computes the lowest energy *orthogonal* to them with a projector penalty. At $U = 4|t|$:

| $N_e$ | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| largest $S$ in ground manifold, flat band at bottom ($t<0$) | 1 | 3/2 | 2 | 5/2 | 0 | 1/2 |
| number of fully polarised ground multiplets | 10 | 10 | 5 | 1 | – | – |
| gap to lowest state orthogonal to them ($\vert t\vert$) | 0.0000 | 0.0467 | 0.1417 | 0.3137 | – | – |
| largest $S$ in ground manifold, flat band at top ($t>0$) | 0 | 1/2 | 1 | 3/2 | 1 | 1/2 |

Read the bottom-band rows as follows. The ground energy is exactly $N_e\cdot(-2|t|)$ for $N_e\le5$; the numbers of polarised multiplets are $\binom{5}{N_e}$ (choose which flat-band states to fill). At $N_e=2$ three singlets are exactly degenerate with them (two electrons in non-overlapping hexagon states do not interact), so the dilute flat band is *not* ferromagnetic. For $N_e=3,4,5$ every ground state is fully polarised, and at $N_e = 5$ (complete flat-band filling) the ferromagnet is unique, as Mielke's theorem requires. The top row is *not* ferromagnetism: with $t>0$ the 3-fold degenerate level at $-2t$ is a finite-size "shell", and partially filling a degenerate shell gives Hund's-rule-like maximal spin within the shell ($N_e = 5$: two electrons in the $-4t$ level, three in the shell, $S = 3/2$). Distinguishing true ferromagnetism from degeneracies and shell effects is the first thing a referee will ask about any cluster calculation.

![Left: lowest energy per S^z sector of the Lieb cluster (S = 2). Right: largest spin in the ground manifold of the 12-site kagome cluster versus electron number, for both signs of t.](../figures/ch06/lieb_kagome_spin.png)

!!! tip "Try this"
    1. Replace the closed-shell boundary conditions by plain periodic ones for all $L$ and watch the finite-size error become non-monotonic. Explain using the $U=0$ levels.
    2. Add a next-nearest-neighbour hopping $t_2$ to the Lieb cluster (A–A or B–B). Lieb's theorem no longer applies: find the $t_2$ at which the ground-state spin changes.
    3. On the kagome cluster with the flat band at the bottom, add a small $t_2$ (use `lat.cluster((2,2), t={1: -1.0, 2: t2})`) and track the largest $N_e$ that stays fully polarised. This is the starting point of the research project.

## Quiz

**Q1 (single answer).** Which two-body integral generates the leading *ferromagnetic* coupling between two different sites in a one-orbital model?

- **A.** $\langle ii|v|ii\rangle$
- **B.** $\langle ij|v|ij\rangle$
- **C.** $\langle ij|v|ji\rangle$
- **D.** $\langle ii|v|ij\rangle$

??? success "Answer and line-by-line reasoning"
    **C.**

    1. A is $U$, an on-site repulsion; it produces no inter-site spin coupling by itself (superexchange comes from $U$ *together with* hopping, at second order).
    2. B is the direct density–density $V$, spin independent.
    3. C is the exchange integral; after anticommuting operators it becomes $-J^F(2\mathbf S_i\cdot\mathbf S_j + \tfrac12 n_in_j)$, Eq. (6.3), which lowers the energy of parallel spins.
    4. D is the bond-charge term, a density-assisted hopping, not a spin coupling.

**Q2 (multiple answers).** For the Hubbard model on the square lattice at $\mu = U/2$, which statements are exact?

- **A.** The density is exactly one electron per site at any temperature.
- **B.** The local spectral function satisfies $A(\omega) = A(-\omega)$.
- **C.** The ground state has $S=0$ for any $U>0$ on a finite cluster with $N_A = N_B$.
- **D.** The ground state is Néel ordered at $T>0$.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: the particle–hole map (6.8) is a symmetry at $\mu=U/2$ and sends $n\to 2-n$, so $\langle n\rangle = 1$.
    2. B: the same map relates electron addition and removal, giving the mirror symmetry of $A(\omega)$.
    3. C: Lieb's theorem with $N_A = N_B$ gives $S = 0$ (and uniqueness).
    4. D: Mermin–Wagner forbids continuous symmetry breaking at $T>0$ in 2D; there is no Néel order, only a growing correlation length.

**Q3 (single answer).** What is the exact singlet–triplet gap of the Hubbard dimer at $U = 8t$?

- **A.** $0.5\,t$
- **B.** $0.472\,t$
- **C.** $0.469\,t$
- **D.** $8\,t$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The exact gap is $\sqrt{U^2/4+4t^2} - U/2 = \sqrt{16+4}-4 = 4.4721 - 4 = 0.4721\,t$.
    2. A is the leading-order $4t^2/U$; C is the fourth-order $4t^2/U - 16t^4/U^3 = 0.5 - 0.03125$; both are approximations.
    3. D is the charge (doublon) energy scale, not the spin gap.

**Q4 (multiple answers).** Which of the following are true for the $\eta$ operators of Eq. (6.10)?

- **A.** $[H,\eta^\dagger] = (U-2\mu)\eta^\dagger$ on bipartite lattices.
- **B.** The ground state of the repulsive model at half filling is an $\eta$-pairing state.
- **C.** $\eta^\dagger$ commutes with the hopping because $\epsilon_i+\epsilon_j = 0$ on every bond.
- **D.** On the kagome lattice an analogous staggered $\eta^\dagger$ commutes with the hopping.

??? success "Answer and line-by-line reasoning"
    **A and C.**

    1. A is Eq. (6.11).
    2. B is false: the half-filled $\eta$ state $(\eta^\dagger)^{N_s/2}|0\rangle$ consists only of doubly occupied and empty sites, so $\langle H_t + U\sum n_\uparrow n_\downarrow\rangle = UN_s/2$. Any configuration with one electron per site has expectation value 0 for the same operator, so by the variational principle the ground state lies at least $UN_s/2$ lower: the $\eta$ states are highly excited for $U>0$.
    3. C is the explicit commutator in Section 6.3.4.
    4. D fails: the kagome lattice has triangles, so no assignment $\epsilon_i = \pm 1$ with $\epsilon_i = -\epsilon_j$ on every bond exists.

**Q5 (single answer).** The half-filled 1D Hubbard chain at $U = 0.5t$ is

- **A.** a metal, because $U$ is smaller than the bandwidth.
- **B.** a Mott insulator with an exponentially small charge gap.
- **C.** a band insulator.
- **D.** a ferromagnet.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Lieb–Wu gives $\Delta_c>0$ for every $U>0$ (Eq. 6.19).
    2. At small $U$, $\Delta_c \approx (8/\pi)\sqrt{tU}\,e^{-2\pi t/U} \sim 10^{-5}t$ for $U=0.5t$; tiny but nonzero.
    3. The gap comes from umklapp scattering, not from a band gap, so C is wrong; the ground state is a singlet (Lieb–Mattis), so D is wrong.

**Q6 (single answer).** Why does the charge gap from ED of 6–10-site chains *overestimate* the Lieb–Wu gap much more than the energy per site is in error?

- **A.** Because ED is variational for the gap.
- **B.** Because the gap is a difference of total energies whose $O(1)$ finite-size corrections do not cancel, and the charge correlation length exceeds $L$ at small $U$.
- **C.** Because the Lieb–Wu formula is only valid for $U > 4t$.
- **D.** Because of the fermion sign problem.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The energy per site has corrections $O(1/L^2)$, but $\Delta_c$ involves total energies, so their $O(1/L)$ pieces survive.
    2. The quasiparticle that carries charge has size $\xi\sim v/\Delta_c$, which at $U = 4t$ is several lattice spacings, comparable to $L$.
    3. A: ED gives exact eigenvalues of a finite system; "variational for the gap" is meaningless. C: Eq. (6.19) holds for all $U>0$. D: ED has no sign problem.

**Q7 (multiple answers).** Which statements about Lieb's theorem are correct?

- **A.** It requires $U$ to be large compared to $t$.
- **B.** It allows long-range A–B hopping.
- **C.** It predicts $S = N_{\rm cells}/2$ for the half-filled Lieb lattice.
- **D.** It applies to the half-filled kagome lattice.

??? success "Answer and line-by-line reasoning"
    **B and C.**

    1. A: the theorem holds for every $U>0$.
    2. B: any real hoppings connecting A and B are allowed, as long as the graph stays bipartite and connected.
    3. C: $N_A = N_{\rm cells}$, $N_B = 2N_{\rm cells}$, so $S = N_{\rm cells}/2$.
    4. D: kagome is not bipartite.

**Q8 (single answer).** For $t_{2g}$ orbitals with Kanamori parameters, the energy of the high-spin two-electron triplet relative to the fully symmetric intra-orbital singlet is

- **A.** $-J$
- **B.** $-2J$
- **C.** $-5J$
- **D.** $-3J$

??? success "Answer and line-by-line reasoning"
    **C.**

    1. Triplet: $U' - J = U - 3J$.
    2. Symmetric intra-orbital singlet: $U + 2J$ (diagonal $U$ plus pair hopping $J$ to the two other doubly occupied orbitals).
    3. Difference: $(U-3J)-(U+2J) = -5J$.

**Q9 (multiple answers).** On the 12-site kagome cluster with the flat band at the bottom ($U=4|t|$), the lab finds that every ground state is fully polarised for $N_e = 3,4,5$, but not for $N_e = 2$. Which statements are correct?

- **A.** Parallel-spin electrons in the flat band cost neither kinetic nor interaction energy beyond $N_e\varepsilon_{\rm flat}$.
- **B.** The cluster has 5 flat-band states because of the band touching at $\Gamma$.
- **C.** At $N_e = 2$ the electrons can sit in non-overlapping localised states, so their relative spin orientation costs nothing.
- **D.** The $N_e=3,4,5$ result is a finite-size shell effect, like the $t>0$ row.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: localised flat-band states can be combined into a Slater determinant of parallel spins with no double occupancy, so $\langle U\rangle = 0$ and the kinetic energy is at its minimum $N_e\varepsilon_{\rm flat}$; the lab finds $E_0 = -2|t|N_e$ exactly.
    2. B: $N_{\rm cells} = 4$ localised states plus one from the quadratic touching at $\Gamma$; the lab counts 5.
    3. C: on the 2×2 torus some pairs of hexagon states share no site; two electrons in them do not interact whatever their spins, which is why 3 singlets are degenerate with the 10 triplets.
    4. D: no. When the localised states are forced to overlap ($N_e\ge3$ here), Pauli exclusion plus $U$ selects the ferromagnet (the gaps $0.047$–$0.314|t|$ to all other states are not shell degeneracies); at complete filling this is Mielke's theorem. The $t>0$ row is the shell effect.

**Q10 (single answer).** In the atomic limit at half filling the local Green's function has poles at

- **A.** $\omega = 0$ only.
- **B.** $\omega = \pm U/2$.
- **C.** $\omega = \pm U$.
- **D.** $\omega = \pm 2t$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (6.13) at $\mu = U/2$ and $\langle n_{-\sigma}\rangle = 1/2$ gives $G = \tfrac12/(\omega + U/2) + \tfrac12/(\omega - U/2)$.
    2. Poles sit at $\pm U/2$, each with weight 1/2: the two Hubbard bands, separated by $U$.

## Practice problems

### Problem 6.1 — A spin identity  (difficulty: ★☆☆)

Prove $\sum_{\sigma\sigma'} c^\dagger_{i\sigma}c_{i\sigma'}c^\dagger_{j\sigma'}c_{j\sigma} = 2\mathbf S_i\cdot\mathbf S_j + \tfrac12 n_in_j$ for $i\neq j$.

??? success "Solution (line by line)"
    **Step 1.** Use the Pauli completeness relation $\sum_a \sigma^a_{\alpha\beta}\sigma^a_{\gamma\delta} = 2\delta_{\alpha\delta}\delta_{\beta\gamma} - \delta_{\alpha\beta}\delta_{\gamma\delta}$.

    **Step 2.** Write $4\mathbf S_i\cdot\mathbf S_j = \sum_a\sum_{\alpha\beta\gamma\delta} c^\dagger_{i\alpha}\sigma^a_{\alpha\beta}c_{i\beta}\,c^\dagger_{j\gamma}\sigma^a_{\gamma\delta}c_{j\delta}$.

    **Step 3.** Insert Step 1:

    $$
    4\mathbf S_i\cdot\mathbf S_j = 2\sum_{\alpha\beta}c^\dagger_{i\alpha}c_{i\beta}c^\dagger_{j\beta}c_{j\alpha} - n_in_j .
    $$

    **Step 4.** Rearrange:

    $$
    \boxed{\sum_{\alpha\beta}c^\dagger_{i\alpha}c_{i\beta}c^\dagger_{j\beta}c_{j\alpha} = 2\mathbf S_i\cdot\mathbf S_j + \tfrac12 n_in_j.}
    $$

    **Check.** Two parallel spins ($|\uparrow\uparrow\rangle$): left side, only $\alpha=\beta=\uparrow$ contributes, value 1; right side $2\cdot\tfrac14+\tfrac12 = 1$. ✓

### Problem 6.2 — The $\eta$ algebra  (difficulty: ★☆☆)

Show that $\eta^+ = \eta^\dagger$, $\eta^- = \eta$ and $\eta^z = \tfrac12(N - N_s)$ satisfy $[\eta^+,\eta^-] = 2\eta^z$.

??? success "Solution (line by line)"
    **Step 1.** Since different sites commute (pairs of fermion operators are bosonic) and $\epsilon_i^2 = 1$,

    $$
    [\eta^+,\eta^-] = \sum_i [c^\dagger_{i\uparrow}c^\dagger_{i\downarrow}, c_{i\downarrow}c_{i\uparrow}].
    $$

    **Step 2.** On one site, $c^\dagger_{\uparrow}c^\dagger_{\downarrow}c_{\downarrow}c_{\uparrow} = n_\uparrow n_\downarrow$ and $c_\downarrow c_\uparrow c^\dagger_\uparrow c^\dagger_\downarrow = (1-n_\uparrow)(1-n_\downarrow)$.

    **Step 3.** The difference is $n_\uparrow n_\downarrow - 1 + n_\uparrow + n_\downarrow - n_\uparrow n_\downarrow = n_i - 1$.

    **Step 4.** Summing over sites:

    $$
    \boxed{[\eta^+,\eta^-] = N - N_s = 2\eta^z.}
    $$

    **Check.** Empty lattice: $\eta^z = -N_s/2$, the lowest weight of a spin-$N_s/2$ $\eta$-multiplet, consistent with being able to add $N_s$ pairs.

### Problem 6.3 — Dimer spectrum and double occupancy  (difficulty: ★★☆)

For the Hubbard dimer at half filling, (a) list all six two-electron eigenvalues; (b) compute the ground-state double occupancy $d = \langle\sum_i n_{i\uparrow}n_{i\downarrow}\rangle$ and its large-$U$ limit; (c) evaluate at $U = 8t$.

??? success "Solution (line by line)"
    **Step 1.** Sectors $S^z = \pm1$: one state each, $|\uparrow,\uparrow\rangle$ and $|\downarrow,\downarrow\rangle$, no hopping possible (Pauli), $E = 0$.

    **Step 2.** $S^z=0$: from Section 6.4.3, $E = 0$ ($T_0$), $E = U$ ($D_-$), and $E_\pm = U/2\pm\sqrt{U^2/4+4t^2}$.

    **Step 3.** Full list: $\{E_-, 0, 0, 0, U, E_+\}$; the three zeros form the triplet.

    **Step 4.** Hellmann–Feynman: $d = \partial E_-/\partial U = \tfrac12 - \tfrac{U/4}{\sqrt{U^2/4+4t^2}}$.

    **Step 5.** Large $U$: $\sqrt{U^2/4+4t^2} = \tfrac U2(1 + 8t^2/U^2 + \ldots)$, so $d \approx \tfrac12 - \tfrac12(1 - 8t^2/U^2) = 4t^2/U^2$. Per site:

    $$
    \boxed{d/2 \to 2t^2/U^2.}
    $$

    **Step 6.** At $U = 8t$: $\sqrt{16+4} = 4.4721$, $d = 0.5 - 2/4.4721 = 0.5 - 0.4472 = 0.0528$.

    **Check.** $U=0$: $d = 1/2$, i.e. $1/4$ per site $= \langle n_\uparrow\rangle\langle n_\downarrow\rangle$ for uncorrelated electrons. ✓

### Problem 6.4 — Particle–hole relation on any lattice  (difficulty: ★★☆)

Using $c_{i\sigma}\to c^\dagger_{i\sigma}$ (no staggering), prove $E_t(N_e) = E_{-t}(2N_s-N_e) + U(N_e - N_s)$. Use it to compute the energy of 21 electrons on the 12-site kagome cluster at $U = 4t$, $t>0$, given that three electrons in the $t<0$ model have $E = -6t$.

??? success "Solution (line by line)"
    **Step 1.** Hopping: $c^\dagger_ic_j\to c_ic^\dagger_j = -c^\dagger_jc_i$ ($i\ne j$), so $-t\sum(c^\dagger_ic_j + {\rm h.c.}) \to +t\sum(c^\dagger_jc_i + {\rm h.c.})$: $t\to -t$.

    **Step 2.** Interaction: $n_{i\uparrow}n_{i\downarrow}\to 1 - n_i + n_{i\uparrow}n_{i\downarrow}$, so $U\sum n_{i\uparrow}n_{i\downarrow}\to U\sum n_{i\uparrow}n_{i\downarrow} - UN' + UN_s$, where $N' = 2N_s - N_e$ is the new particle number.

    **Step 3.** Hence $E_t(N_e) = E_{-t}(N') - UN' + UN_s = E_{-t}(2N_s - N_e) + U(N_e - N_s)$.

    **Step 4.** We want $E_t(21)$. Apply the identity with $N_e = 21$ and the roles of $t$ and $-t$ exchanged: $E_t(21) = E_{-t}(3) + U(21-12) = -6t + 9U$.

    **Step 5.** At $U = 4t$:

    $$
    \boxed{E_t(21) = -6t + 36t = 30t.}
    $$

    **Check.** The lab prints $E_t(2N_s - N_e) - U(N_s - N_e) = -6.00000$ for $N_e = 3$, i.e. $E_t(21) = -6 + 4\cdot 9 = 30$. ✓

### Problem 6.5 — Large-$U$ limit of the Lieb–Wu energy  (difficulty: ★★★)

Show that Eq. (6.18) gives $E_0/L\to -4\ln 2\,t^2/U$ for $U\gg t$.

??? success "Solution (line by line)"
    **Step 1.** Expand $\frac{1}{1+e^{x}} = \sum_{n\ge1}(-1)^{n+1}e^{-nx}$, $x = \omega U/2t$.

    **Step 2.** For large $U$ only small $\omega\lesssim 2t/U$ matter, so expand $J_0(\omega)J_1(\omega)/\omega = \tfrac12 + O(\omega^2)$.

    **Step 3.** Then

    $$
    \frac{E_0}{L}\approx -4t\cdot\frac12\sum_{n\ge1}(-1)^{n+1}\int_0^\infty e^{-n\omega U/2t}\,d\omega = -2t\sum_{n\ge1}\frac{(-1)^{n+1}}{n}\,\frac{2t}{U}.
    $$

    **Step 4.** $\sum_{n\ge1}(-1)^{n+1}/n = \ln 2$, hence

    $$
    \boxed{\frac{E_0}{L}\to -4\ln 2\,\frac{t^2}{U}.}
    $$

    **Step 5.** Interpretation: the Heisenberg chain with $J = 4t^2/U$ has $e = J(\tfrac14 - \ln 2)$ per bond; the strong-coupling Hamiltonian is $J(\mathbf S_i\cdot\mathbf S_j - \tfrac14)$ ([Chapter 7](ch07-strong-coupling.md)), so $e - J/4 = -J\ln 2 = -4\ln2\,t^2/U$. ✓

    **Check.** The lab compares Eq. (6.18) at $U = 80t$ with this limit and finds agreement within 1%.

### Problem 6.6 — CDW versus Mott in the extended Hubbard model  (difficulty: ★★☆)

In the atomic limit ($t=0$) at half filling, find where a charge-ordered state beats the one-electron-per-site (Mott/SDW) state (a) on the square lattice and (b) on the triangular lattice, comparing a stripe CDW (rows alternately doubly occupied and empty) with a three-sublattice pattern of occupations $(2,1,0)$.

??? success "Solution (line by line)"
    **Step 1.** Mott state: every bond has $n_in_j = 1$ and there are $z/2$ bonds per site, so $E/N_s = zV/2$: $2V$ (square, $z=4$), $3V$ (triangular, $z=6$).

    **Step 2.** Square, checkerboard CDW: half the sites cost $U$, every bond joins a doubly occupied and an empty site, $E/N_s = U/2$. CDW wins for $U/2 < 2V$:

    $$
    U_c^{\rm sq} = 4V = zV .
    $$

    **Step 3.** Triangular, stripe CDW: each site has 2 neighbours in its own row and 4 in adjacent rows; per site there is one in-row bond. In the doubly occupied rows the in-row bonds cost $2\cdot2\,V = 4V$; half the sites are in such rows, so $E/N_s = U/2 + \tfrac12\cdot4V = U/2 + 2V$.

    **Step 4.** Triangular, $(2,1,0)$ on the three sublattices: one site in three is doubly occupied, so $U/3$ per site. Every bond joins two different sublattices and there is one bond of each type (AB, BC, CA) per site, costing $2\cdot1$, $1\cdot0$, $0\cdot2$ in units of $V$: $E/N_s = U/3 + 2V$.

    **Step 5.** $(2,1,0)$ beats the stripe for any $U>0$. It beats the Mott state when $U/3 + 2V < 3V$:

    $$
    \boxed{U_c^{\rm tri} = 3V \;<\; zV = 6V.}
    $$

    **Step 6.** Interpretation: geometric frustration of the charge order (no perfect two-sublattice pattern) pushes the charge-ordered region to larger $V/U$, and favours partially filled ("1") sites — the classical seed of the charge frustration discussed for triangular and kagome systems.

    **Check.** In 1D ($z=2$) Step 2 gives $U_c = 2V$, the known strong-coupling boundary of the extended Hubbard chain. ✓

### Problem 6.7 — Why $U' = U - 2J$  (difficulty: ★★★)

Consider two orbitals $a,b$ related by a rotation. Show that invariance of the two-electron interaction under the orbital rotation $c_a\to(c_a+c_b)/\sqrt2$, $c_b\to(c_b - c_a)/\sqrt2$ for the *same spin* states forces $U' = U - 2J$ when $J' = J$.

??? success "Solution (line by line)"
    **Step 1.** Take the state with one up and one down electron in orbital $a$: $|aa\rangle = c^\dagger_{a\uparrow}c^\dagger_{a\downarrow}|0\rangle$, energy $U$.

    **Step 2.** Rotate: $c^\dagger_{a\sigma}\to(c^\dagger_{a\sigma}+c^\dagger_{b\sigma})/\sqrt2$. The rotated state is $\tfrac12(c^\dagger_{a\uparrow}+c^\dagger_{b\uparrow})(c^\dagger_{a\downarrow}+c^\dagger_{b\downarrow})|0\rangle = \tfrac12(|aa\rangle + |bb\rangle + c^\dagger_{a\uparrow}c^\dagger_{b\downarrow}|0\rangle + c^\dagger_{b\uparrow}c^\dagger_{a\downarrow}|0\rangle)$.

    **Step 3.** Its energy expectation must again be $U$. Compute with Eq. (6.22): diagonal parts give $\tfrac14(U + U + U' + U')$; pair hopping between $|aa\rangle$ and $|bb\rangle$ gives $2\cdot\tfrac14 J'$; spin flip between $c^\dagger_{a\uparrow}c^\dagger_{b\downarrow}|0\rangle$ and $c^\dagger_{b\uparrow}c^\dagger_{a\downarrow}|0\rangle$ gives $2\cdot\tfrac14 J$ (the sign: $-J c^\dagger_{a\uparrow}c_{a\downarrow}c^\dagger_{b\downarrow}c_{b\uparrow}$ acting on $c^\dagger_{b\uparrow}c^\dagger_{a\downarrow}|0\rangle$ gives $+J\,c^\dagger_{a\uparrow}c^\dagger_{b\downarrow}|0\rangle$ after reordering).

    **Step 4.** So $\tfrac12(U + U') + \tfrac12(J + J') = U$.

    **Step 5.** With $J' = J$:

    $$
    \boxed{U' = U - 2J.}
    $$

    **Check.** $J = 0$ gives $U' = U$: an orbital-independent (density-only) interaction, trivially invariant. ✓

### Problem 6.8 — Two-electron multiplets of $t_{2g}$  (difficulty: ★★★)

Derive the spectrum $\{U-3J\ (\times9),\ U-J\ (\times5),\ U+2J\ (\times1)\}$ of Eq. (6.22) with $U'=U-2J$, $J'=J$, for two electrons in three orbitals.

??? success "Solution (line by line)"
    **Step 1.** Count: $\binom{6}{2} = 15$ states.

    **Step 2.** Parallel spins in different orbitals ($3$ orbital pairs × $S^z = \pm1$): diagonal $U' - J$, no off-diagonal term connects them. These are $S^z=\pm1$ members of three triplets.

    **Step 3.** Antiparallel spins in different orbitals $a\ne b$: two states $c^\dagger_{a\uparrow}c^\dagger_{b\downarrow}|0\rangle$, $c^\dagger_{a\downarrow}c^\dagger_{b\uparrow}|0\rangle$, diagonal $U'$, spin-flip element $-J$ in the basis where the triplet combination has $U'-J$ and the singlet $U'+J$. Three pairs: 3 more triplet states (completing 9 at $U'-J = U-3J$) and 3 singlets at $U'+J = U-J$.

    **Step 4.** Doubly occupied orbitals: three states, diagonal $U$, pair hopping $J$ between each pair: matrix $U\mathbb 1 + J(\mathbf 1\mathbf 1^T - \mathbb 1)$. Eigenvalues: $U + 2J$ (symmetric vector) and $U - J$ (twice).

    **Step 5.** Total:

    $$
    \boxed{U-3J\ (9),\quad U-J\ (3+2 = 5),\quad U+2J\ (1).}
    $$

    **Check.** Trace: $9(U-3J)+5(U-J)+(U+2J) = 15U - 30J$; the trace of the Hamiltonian is $3U + 12U' - 6J = 15U - 24J - 6J = 15U - 30J$ (three intra-orbital states, twelve inter-orbital states with average $U'$ minus $J$ for the six parallel ones). ✓

## Research project — Stability of kagome flat-band ferromagnetism in realistic models

!!! info "At a glance"
    **Question:** How robust is flat-band ferromagnetism of the kagome Hubbard model against the perturbations present in real flat-band kagome materials (further-neighbour hopping, nearest-neighbour repulsion $V$, multi-orbital character), and where does it turn into a different state?
    **Test beds:** kagome CoSn/FeSn-type flat bands, the Lieb lattice (control), 3D pyrochlore flat bands (extension)
    **Methods:** ED with momentum and $S^z$ symmetry (up to 18–27 sites), DMRG on cylinders, Wannier-based hopping from DFT
    **Compute:** workstation for ED (tens to hundreds of core-hours); cluster for DMRG (~$10^3$–$10^4$ core-hours)
    **Target journals:** Phys. Rev. B for a careful phase diagram; Phys. Rev. Lett. or npj Quantum Materials only if a qualitatively new phase or a materials prediction with experimental relevance emerges

### Why it matters

Flat bands quench kinetic energy so that interactions dominate at any $U$. Mielke–Tasaki theorems give rigorous ferromagnetism for ideal flat bands, but real kagome flat bands (CoSn, FeSn, Fe$_3$Sn$_2$ and related compounds) are dispersive at the 10–100 meV scale, multi-orbital, and hybridised with other bands. Whether a material near flat-band filling should be ferromagnetic, a spin-density wave, or something more exotic depends on how far it is from the ideal limit — a quantitative question with a clear numerical answer.

### The open question (what is not known, stated precisely)

For the one-orbital kagome Hubbard model $H(t, t_2, t_3, U, V)$ at flat-band filling fractions $\nu$ between 0 and 1 of the flat band, determine the region of the $(t_2/t, V/U, U/t)$ space where the ground state is fully polarised, partially polarised, or a singlet, and how the boundary scales with system size. Then ask whether hopping parameters fitted to real flat-band kagome materials fall inside or outside. Parts of this question (perturbed flat bands, Tasaki's "nearly flat band" results, DMRG for specific fillings) have been addressed; **search arXiv and the literature carefully before starting**, and reformulate the question around what is genuinely missing (for example, the role of $V$, finite doping away from complete flat-band filling, or material-specific hoppings).

### Plan, step by step (with checkpoints and the expected numbers at each)

1. **Reproduce the lab.** 12-site cluster, $t<0$, $U=4|t|$: degenerate singlets at $N_e = 2$; all ground states fully polarised for $N_e = 3,4,5$ with gaps $0.0467$, $0.1417$, $0.3137\,|t|$ to the orthogonal complement; $S=0$ at $N_e=6$. *Checkpoint:* identical numbers. Use the "gap to the orthogonal complement" (not just the largest spin present) as your order-parameter-free diagnostic throughout.
2. **Add momentum symmetry.** Implement translation eigenstates to reach 18-site (3×2) and 27-site (3×3) clusters in each $(N_\uparrow,N_\downarrow,\mathbf k)$ sector. *Checkpoint:* $U=0$ energies equal sums of Bloch energies; the flat band has $N_{\rm cells}+1$ states on clusters that contain $\Gamma$.
3. **Perturb with $t_2$.** For $t_2/|t| \in [-0.3, 0.3]$ find the critical $U_c(t_2, N_e)$ for full polarisation. *Expected:* $U_c\to0$ as $t_2\to0$ at $N_e\le N_{\rm flat}$, and $U_c$ growing with $|t_2|$, with a sign asymmetry because $t_2$ bends the flat band differently at $\Gamma$ and K.
4. **Add $V$.** Repeat at $V/U = 0.1$–$0.4$. *Expected:* $V$ favours charge order of the localised hexagon states and should compete with polarisation near commensurate fillings (for example 1/3 of the flat band).
5. **DMRG on cylinders** (width 4–6 unit cells) at selected points to check that cluster boundaries are not artefacts. *Checkpoint:* agreement with ED energies per site within a few $10^{-3}|t|$ at overlapping sizes.
6. **Materials step.** Fit $t, t_2, t_3$ to the flat band of a Wannier model of a chosen material (you know how to do this with Wannier90), place the material on the phase diagram, and discuss the multi-orbital caveats.

### What makes it publishable (the new result, figures the paper needs)

Figures: $U_c$ versus $t_2$ with finite-size scaling; the $V$-driven competing phase (structure factors); DMRG confirmation; a materials map. The new result is the *location of real materials* relative to the ideal-flat-band limit, with honest error bars.

### Risks, controls and how to know you are wrong

* *Shell effects*: on small clusters degenerate $U=0$ shells mimic ferromagnetism (the $t>0$ row of the lab). Control: compare clusters with different shapes; require consistency of $S$ versus $N_e$ across sizes.
* *Boundary conditions*: use twisted boundary averaging for energies.
* *Multi-orbital physics*: a one-orbital model may miss Hund's-driven ferromagnetism; state this limitation, and if possible repeat a few points with a two-orbital model.
* You are wrong if the polarisation boundary moves by more than its claimed error between 18 and 27 sites.

### Starting point in this repository (which lab to extend and how)

Start from `code/labs/ch06_hubbard_model.py`, section 5. The `hubbard()` builder accepts any hopping matrix, so `kag.cluster((L1, L2), t={1: -1.0, 2: t2})` gives the $t$–$t_2$ model immediately. Add $V$ as a diagonal term (it is diagonal in the occupation basis, like $U$). For momentum symmetry, see the ED techniques of [Chapter 10](ch10-exact-diagonalisation.md); for DMRG, [Chapter 12](ch12-dmrg-tensor-networks.md).

## Further reading

* J. Hubbard, *Proc. R. Soc. A* **276**, 238 (1963) — the model and the estimates of the two-body integrals.
* E. H. Lieb and F. Y. Wu, *Phys. Rev. Lett.* **20**, 1445 (1968) — Bethe-ansatz solution in 1D.
* F. H. L. Essler, H. Frahm, F. Göhmann, A. Klümper and V. E. Korepin, *The One-Dimensional Hubbard Model* (Cambridge University Press, 2005) — everything about the 1D model, including the gap formula.
* E. H. Lieb and D. Mattis, *J. Math. Phys.* **3**, 749 (1962); W. Marshall, *Proc. R. Soc. A* **232**, 48 (1955).
* E. H. Lieb, *Phys. Rev. Lett.* **62**, 1201 (1989) — Lieb's theorem.
* Y. Nagaoka, *Phys. Rev.* **147**, 392 (1966); D. J. Thouless, *Proc. Phys. Soc.* **86**, 893 (1965).
* H. Tasaki, *J. Phys.: Condens. Matter* **10**, 4353 (1998) — rigorous results, including Nagaoka and flat-band ferromagnetism.
* C. N. Yang, *Phys. Rev. Lett.* **63**, 2144 (1989); C. N. Yang and S. C. Zhang, *Mod. Phys. Lett. B* **4**, 759 (1990) — $\eta$-pairing and SO(4).
* M. L. Kiesel and R. Thomale, *Phys. Rev. B* **86**, 121105(R) (2012); M. L. Kiesel, C. Platt and R. Thomale, *Phys. Rev. Lett.* **110**, 126405 (2013) — kagome Hubbard model at van Hove filling.
* A. Georges, L. de' Medici and J. Mravlje, *Annu. Rev. Condens. Matter Phys.* **4**, 137 (2013) — Hund's coupling and the Kanamori Hamiltonian.
* P. Fazekas, *Lecture Notes on Electron Correlation and Magnetism* (World Scientific, 1999) — a careful textbook treatment of everything in this chapter.
