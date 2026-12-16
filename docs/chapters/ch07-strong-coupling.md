# Chapter 07 — Strong-coupling expansions: Heisenberg, t-J and ring exchange

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch07-strong-coupling/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch07-strong-coupling/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive the Schrieffer-Wolff transformation for a degenerate low-energy manifold, to second order in full and with the structure of the fourth order, and know how to transform operators as well as the Hamiltonian.
    - Obtain the Heisenberg model with $J = 4t^2/U$ and the $t$-$J$ model *including* the three-site (correlated-hopping) terms, and decide when the three-site terms matter.
    - Write down the fourth-order Hamiltonian (further-neighbour exchange and four-spin ring exchange), use the permutation-operator language, and judge its relevance for cuprates and triangular-lattice organics.
    - Derive Anderson superexchange, the charge-transfer channel and the Goodenough-Kanamori rules (antiferromagnetic $180^\circ$, ferromagnetic $90^\circ$ bonds) from a cation-anion-cation cluster.
    - Derive Moriya's Dzyaloshinskii-Moriya (DM) vector and symmetric anisotropy from spin-orbit coupled hopping, outline the Jackeli-Khaliullin route to the Kitaev interaction, and build effective spin models for kagome magnets such as herbertsmithite.
    - Check all of the above numerically: exact diagonalisation (ED) of Hubbard rings, plaquettes and a 10-site cluster with one hole, and an ED study of the kagome $J$-$D_z$ model.

**Prerequisites:** Chapters [1](ch01-second-quantisation.md), [2](ch02-lattices-test-beds.md), [6](ch06-hubbard-model.md); helpful: [10](ch10-exact-diagonalisation.md) · **Lab:** `code/labs/ch07_strong_coupling.py` · **Test beds:** Hubbard dimer, rings and plaquettes; square-lattice CuO$_2$ planes (La$_2$CuO$_4$); triangular organics ($\kappa$-(ET)$_2$Cu$_2$(CN)$_3$); kagome herbertsmithite ZnCu$_3$(OH)$_6$Cl$_2$; honeycomb Kitaev candidates (Na$_2$IrO$_3$, $\alpha$-RuCl$_3$)

Conventions: $\hbar = k_B = 1$. The one-band Hubbard model is

$$
H = T + U\sum_i n_{i\uparrow}n_{i\downarrow},\qquad
T = \sum_{ij\sigma}T_{ij}\,c^\dagger_{i\sigma}c_{j\sigma},\qquad T_{ij} = -t \text{ on nearest-neighbour bonds},
\tag{7.1}
$$

as in `scslib` (`cl["T"]`). $t>0$ unless stated. Spin operators $\mathbf S_i = \tfrac12\sum_{\alpha\beta}c^\dagger_{i\alpha}\boldsymbol\sigma_{\alpha\beta}c_{i\beta}$; $D_i$ counts doubly occupied sites, $D = \sum_i n_{i\uparrow}n_{i\downarrow}$. $\mathcal P$ projects onto the low-energy subspace and $\mathcal Q = 1-\mathcal P$.

---

## 7.1 Why the atomic limit needs degenerate perturbation theory

Set $t = 0$ in Eq. (7.1) at half filling ($N_e = N$ electrons on $N$ sites). The lowest energy, $E = 0$, is reached by every configuration with exactly one electron per site, and there are $2^N$ of them: each site carries a free spin-$\tfrac12$. All configurations with $D$ doubly occupied sites (and therefore $D$ empty sites) cost $DU$. The spectrum is a set of highly degenerate "Hubbard levels" at $0, U, 2U, \dots$

Now switch on $t\ll U$. Ordinary (non-degenerate) Rayleigh-Schrödinger perturbation theory is useless: it would require choosing a zeroth-order state among $2^N$ degenerate ones, and the correct choice (some strongly entangled spin state) is precisely what we want to find. The right question is instead:

> *What operator, acting only inside the $2^N$-dimensional manifold of singly occupied configurations, has the same low-energy spectrum as $H$?*

That operator is the **effective Hamiltonian** $H_{\rm eff}$. Its leading term is the Heisenberg model; subleading terms are further-neighbour and multi-spin exchange; away from half filling it becomes the $t$-$J$ model. All of these are statements about one canonical transformation, which we now derive.

!!! note "Why this chapter matters for a DFT practitioner"
    Every exchange constant you extract from DFT (total-energy mapping, magnetic-force theorem, Green's-function methods) is a number the strong-coupling expansion predicts from hoppings and interactions. The expansion tells you which couplings must exist, how they scale with $U$ and bond angle, and when a two-spin Heisenberg model is not enough.

---

## 7.2 The Schrieffer-Wolff transformation

### 7.2.1 Setting up the problem

Split the Hamiltonian as $H = H_0 + V$, where $H_0$ has a degenerate (or nearly degenerate) low-energy subspace $\mathcal P$ separated by a gap $\Delta E$ from the rest, and $V$ is small, $\Vert V\Vert\ll\Delta E$. For the Hubbard model $H_0 = UD$, $V = T$, $\Delta E = U$.

Decompose $V$ into a **block-diagonal** part and a **block-off-diagonal** part:

$$
V_d = \mathcal P V\mathcal P + \mathcal Q V\mathcal Q,\qquad V_{od} = \mathcal P V\mathcal Q + \mathcal Q V\mathcal P .
\tag{7.2}
$$

We look for a unitary $e^{S}$ with $S^\dagger = -S$ such that the transformed Hamiltonian

$$
\tilde H = e^{S}He^{-S}
$$

has **no** matrix elements between $\mathcal P$ and $\mathcal Q$, order by order in $V$. Then $\mathcal P\tilde H\mathcal P$ is the effective Hamiltonian: its eigenvalues are exactly the low-lying eigenvalues of $H$, and its eigenvectors are the transformed (dressed) low-energy states.

### 7.2.2 The Baker-Campbell-Hausdorff expansion

Expand

$$
\tilde H = H + [S,H] + \frac{1}{2!}[S,[S,H]] + \frac{1}{3!}[S,[S,[S,H]]] + \dots
\tag{7.3}
$$

Write $S = S_1 + S_2 + \dots$ with $S_n = O(V^n)$. Insert $H = H_0 + V_d + V_{od}$ and collect orders:

$$
\begin{aligned}
O(V^0):&\quad H_0,\\
O(V^1):&\quad V_d + V_{od} + [S_1,H_0],\\
O(V^2):&\quad [S_1,V_d] + [S_1,V_{od}] + [S_2,H_0] + \tfrac12[S_1,[S_1,H_0]].
\end{aligned}
$$

**First-order condition.** Kill the off-diagonal first-order term:

$$
[S_1,H_0] = -V_{od}.
\tag{7.4}
$$

We choose $S_1$ to be block-off-diagonal (it has to be: it must undo $V_{od}$). Then the first-order part of $\tilde H$ is just $V_d$.

**Second order.** Use Eq. (7.4) in the last term: $\tfrac12[S_1,[S_1,H_0]] = -\tfrac12[S_1,V_{od}]$. The second-order part becomes

$$
[S_1,V_d] + \tfrac12[S_1,V_{od}] + [S_2,H_0].
$$

Classify the blocks. A product of a block-off-diagonal and a block-diagonal operator is block-off-diagonal; a product of two block-off-diagonal operators is block-diagonal. Hence $[S_1,V_d]$ is off-diagonal and $\tfrac12[S_1,V_{od}]$ is diagonal. Choose $S_2$ (off-diagonal) with $[S_2,H_0] = -[S_1,V_d]$ to remove the off-diagonal piece. What remains to second order is

$$
\boxed{\;\tilde H = H_0 + V_d + \tfrac12[S_1,V_{od}] + O(V^3)\;}
\tag{7.5}
$$

### 7.2.3 Matrix elements

Work in the eigenbasis of $H_0$, $H_0|n\rangle = E_n|n\rangle$. Equation (7.4) reads

$$
\langle m|S_1|n\rangle(E_n - E_m) = -\langle m|V_{od}|n\rangle
\quad\Longrightarrow\quad
\langle m|S_1|n\rangle = \frac{\langle m|V|n\rangle}{E_m - E_n}
$$

for $m,n$ in different blocks (zero otherwise). Now take $a,b\in\mathcal P$ and insert a complete set of $\mathcal Q$ states $|m\rangle$:

$$
\begin{aligned}
\langle a|\tfrac12[S_1,V_{od}]|b\rangle
&= \tfrac12\sum_{m\in\mathcal Q}\Big(\langle a|S_1|m\rangle\langle m|V|b\rangle - \langle a|V|m\rangle\langle m|S_1|b\rangle\Big)\\
&= \tfrac12\sum_{m\in\mathcal Q}\langle a|V|m\rangle\langle m|V|b\rangle\left[\frac{1}{E_a - E_m} + \frac{1}{E_b - E_m}\right].
\end{aligned}
\tag{7.6}
$$

This is the standard second-order effective Hamiltonian. It is Hermitian (the bracket is symmetric in $a\leftrightarrow b$), and if $E_a = E_b = E_0$ it reduces to the familiar $\sum_m V_{am}V_{mb}/(E_0 - E_m)$.

!!! warning "Common mistake"
    Using $\sum_m V_{am}V_{mb}/(E_a - E_m)$ when the $\mathcal P$ levels are *not* exactly degenerate gives a non-Hermitian $H_{\rm eff}$. The symmetrised denominators of Eq. (7.6) are what the canonical transformation gives. Away from half filling $\mathcal P T\mathcal P\neq0$ splits the $\mathcal P$ manifold, but as long as that splitting is $\ll U$ one may set $E_a = E_b$ in the denominators at leading order.

### 7.2.4 Higher orders and the "exact" Schrieffer-Wolff transformation

Continuing Eq. (7.3) to fourth order is mechanical but long. For a perfectly degenerate $\mathcal P$ with energy $E_0$ and $\mathcal P V\mathcal P = 0$ (half filling), the result is (Takahashi's form)

$$
\begin{aligned}
H^{(3)}_{\rm eff} &= \mathcal P V R V R V\mathcal P,\\
H^{(4)}_{\rm eff} &= \mathcal P V R V R V R V\mathcal P - \tfrac12\Big(\mathcal P V R^2 V\mathcal P V R V\mathcal P + \mathcal P V R V\mathcal P V R^2 V\mathcal P\Big),
\end{aligned}
\qquad R = \frac{\mathcal Q}{E_0 - H_0}.
\tag{7.7}
$$

The first term of $H^{(4)}$ is the "connected" chain of four hops through excited states; the second ("renormalisation") term corrects the normalisation of the dressed states and removes disconnected (size-extensive-violating) pieces.

There is an all-orders version that is ideal for numerics and used in Lab 07. Let $|\psi_n\rangle$, $n = 1,\dots,d_{\mathcal P}$, be the exact low-energy eigenstates of $H$ with energies $E_n$ (the states adiabatically connected to $\mathcal P$). Their projections $|\phi_n\rangle = \mathcal P|\psi_n\rangle$ span $\mathcal P$ but are not orthonormal. Let $A$ be the $d_{\mathcal P}\times d_{\mathcal P}$ matrix of components of $|\phi_n\rangle$ and orthonormalise symmetrically, $A_o = A(A^\dagger A)^{-1/2}$. Then

$$
H_{\rm eff} = A_o\,\mathrm{diag}(E_n)\,A_o^\dagger
\tag{7.8}
$$

(des Cloizeaux). It is Hermitian, has exactly the eigenvalues $E_n$, and its eigenvectors are as close as possible to the projections $\mathcal P|\psi_n\rangle$; one can show that it coincides with the Schrieffer-Wolff effective Hamiltonian order by order. Fitting Eq. (7.8) to a basis of spin operators gives exchange constants with *no* truncation error, which is how the lab obtains the fourth-order coefficients to five digits.

### 7.2.5 Operators must be transformed too

Every observable must be rotated by the same unitary: $O_{\rm eff} = \mathcal P e^{S}Oe^{-S}\mathcal P$. Forgetting this is the most common error in using spin models. Example: the double occupancy $\langle D\rangle$ is zero in *any* spin state, yet in the Hubbard ground state it is of order $t^2/U^2$. The quickest correct route is the Hellmann-Feynman theorem: $\langle D\rangle = \partial E_0/\partial U$, and with $E_0 = \langle H_{\rm eff}\rangle$ from Section 7.3,

$$
\langle D\rangle = \frac{\partial}{\partial U}\left[\frac{4t^2}{U}\sum_{\langle ij\rangle}\Big\langle\mathbf S_i\cdot\mathbf S_j - \tfrac14\Big\rangle\right]
= -\frac{4t^2}{U^2}\sum_{\langle ij\rangle}\Big\langle\mathbf S_i\cdot\mathbf S_j - \tfrac14\Big\rangle \;\ge 0 .
\tag{7.9}
$$

Similarly the electron spectral function of a Mott insulator, the optical conductivity and RIXS intensities all require transformed operators.

---

## 7.3 Half filling: the Heisenberg model

### 7.3.1 Second-order effective Hamiltonian

At half filling $\mathcal P$ = singly occupied configurations, $E_a = 0$ for all $a\in\mathcal P$, and $\mathcal P T\mathcal P = 0$ (any hop out of a singly occupied configuration creates a doublon-holon pair). The intermediate states reached by one hop have $D = 1$, $E_m = U$. Equation (7.6) gives

$$
H_{\rm eff} = -\frac{1}{U}\,\mathcal P T\mathcal Q T\mathcal P = -\frac1U\,\mathcal P T^2\mathcal P .
\tag{7.10}
$$

(The second form uses $\mathcal P T\mathcal P = 0$.) Now evaluate $T^2$ on a bond. A process contributing to Eq. (7.10) moves an electron $j\to i$ and then one electron $i\to j$ back (it must return, to restore single occupancy). Write the two-site term with the spin identity, valid in the singly occupied subspace,

$$
c^\dagger_{i\alpha}c_{i\beta} = \Big[\tfrac12\mathbb 1 + \mathbf S_i\cdot\boldsymbol\sigma\Big]_{\beta\alpha}\qquad(n_i = 1).
\tag{7.11}
$$

(Check: $\alpha=\beta=\uparrow$ gives $n_{i\uparrow} = \tfrac12 + S^z_i$; $\alpha=\uparrow,\beta=\downarrow$ gives $c^\dagger_{i\uparrow}c_{i\downarrow} = S^+_i = [\mathbf S\cdot\boldsymbol\sigma]_{\downarrow\uparrow}$ because $\sigma^x_{\downarrow\uparrow} = 1$, $\sigma^y_{\downarrow\uparrow} = i$.) The process "electron $\beta$ hops $j\to i$, then electron $\alpha$ hops $i\to j$" has operator

$$
(-t)^2\,c^\dagger_{j\alpha}c_{i\alpha}\,c^\dagger_{i\beta}c_{j\beta}
= t^2\,\big(c_{i\alpha}c^\dagger_{i\beta}\big)\big(c^\dagger_{j\alpha}c_{j\beta}\big),
$$

where the pair $c_{i\alpha}c^\dagger_{i\beta}$ is bosonic and can be moved freely. On a singly occupied site $i$ (before the first hop), $c_{i\alpha}c^\dagger_{i\beta} = \delta_{\alpha\beta} - c^\dagger_{i\beta}c_{i\alpha} = [\tfrac12 - \mathbf S_i\cdot\boldsymbol\sigma]_{\alpha\beta}$, and by Eq. (7.11) $c^\dagger_{j\alpha}c_{j\beta} = [\tfrac12 + \mathbf S_j\cdot\boldsymbol\sigma]_{\beta\alpha}$. Summing over $\alpha,\beta$:

$$
t^2\,\mathrm{Tr}\Big[\big(\tfrac12 - \mathbf S_i\cdot\boldsymbol\sigma\big)\big(\tfrac12 + \mathbf S_j\cdot\boldsymbol\sigma\big)\Big]
= t^2\Big[\tfrac12 - 2\,\mathbf S_i\cdot\mathbf S_j\Big],
$$

using $\mathrm{Tr}\,\mathbb 1 = 2$, $\mathrm{Tr}\,\sigma^a = 0$, $\mathrm{Tr}\,\sigma^a\sigma^b = 2\delta_{ab}$. The reverse process ($i\to j\to i$) gives the same. Multiplying by $-1/U$ and adding both:

$$
\boxed{\;H_{\rm eff} = J\sum_{\langle ij\rangle}\Big(\mathbf S_i\cdot\mathbf S_j - \tfrac14\Big),\qquad J = \frac{4t^2}{U}\;}
\tag{7.12}
$$

with the sum over bonds (each bond once). Four checks:

1. **Pauli principle.** For parallel spins $\mathbf S_i\cdot\mathbf S_j = \tfrac14$ and the bond energy vanishes: the hop is Pauli-blocked. Only the singlet ($\mathbf S_i\cdot\mathbf S_j = -\tfrac34$) gains $-J$.
2. **Dimer.** The exact dimer splitting is $E_T - E_S = \tfrac12(\sqrt{U^2+16t^2} - U) = 4t^2/U - 16t^4/U^3 + \dots$ (Problem 7.1). Lab 07 part 1 prints $0.124515$ at $U = 32t$ versus $4t^2/U = 0.125$ and $4t^2/U - 16t^4/U^3 = 0.124512$.
3. **Sign of $t$.** $J\propto t^2$: the sign of $t$ and any gauge phase drop out at this order.
4. **Antiferromagnetic.** $J>0$ always. This is *kinetic exchange* (Anderson 1959): the singlet can lower its energy by virtual hopping, the triplet cannot.

The constant $-J/4$ per bond is usually dropped at half filling, but it matters for the $t$-$J$ model, where it becomes $-\tfrac J4 n_in_j$.

### 7.3.2 Numbers for real materials

For the CuO$_2$ planes of La$_2$CuO$_4$ a one-band description has an effective $t\approx 0.4$ eV and $J\approx 0.13$ eV; Eq. (7.12) then implies an effective $U\approx 4t^2/J\approx 5$ eV, i.e. $U/t\approx 12$. These are typical, often-quoted numbers; the one-band $U$ is an *effective* charge-transfer gap scale (Section 7.6), not the bare Cu $3d$ Coulomb repulsion. For herbertsmithite the kagome exchange is $J\approx 17$ meV (about 190 K), almost an order of magnitude smaller than for La$_2$CuO$_4$ because the Cu-O-Cu angle and longer paths reduce the effective hopping.

### 7.3.3 How good is $J = 4t^2/U$? The lab's ring test

Lab 07 part 2 diagonalises the half-filled Hubbard ring of $L = 6$ and $L = 8$ sites and takes the lowest $\binom{L}{L/2}$ levels in the $S^z = 0$ sector (these are the "spin" levels below the upper Hubbard band). It compares *all* their excitation energies with (a) the Heisenberg model with $J = 4t^2/U$ and (b) the fourth-order chain model of Section 7.5,

$$
J_1 = \frac{4t^2}{U} - \frac{16t^4}{U^3},\qquad J_2 = \frac{4t^4}{U^3}.
$$

The maximal error falls as $U^{-2.94}$ ($L = 6$) and $U^{-2.98}$ ($L = 8$) for (a) — i.e. as $t^4/U^3$, the first neglected order — and as $U^{-4.87}$ and $U^{-4.91}$ for (b), i.e. as $t^6/U^5$. This is a stringent test: it checks the operator content of the expansion, not just one number.

### 7.3.4 Odd orders and the scalar chirality

At third order, Eq. (7.7), the doublon must travel around a closed loop of three bonds and annihilate with its holon. On a bipartite lattice there are no odd loops and $H^{(3)} = 0$. On a triangle the process is a cyclic permutation of the three spins with amplitude proportional to $t_{12}t_{23}t_{31}$; if the hoppings carry a gauge-invariant flux $\Phi$, the two orientations come with $e^{\pm i\Phi}$. Using the identities of Problem 7.5,

$$
P_{123} + P_{132} = 2\big(\mathbf S_1\cdot\mathbf S_2 + \mathbf S_2\cdot\mathbf S_3 + \mathbf S_3\cdot\mathbf S_1\big) + \tfrac12,\qquad
P_{123} - P_{132} = -4i\,\mathbf S_1\cdot(\mathbf S_2\times\mathbf S_3),
$$

the real part of the amplitude would renormalise $J$ and the imaginary part produces a **scalar spin chirality** term. At half filling the real part must vanish. The particle-hole transformation $c_{i\sigma}\to c^\dagger_{i\sigma}$ maps $T\to -T^{T}$, i.e. a bond phase $\varphi\to\pi-\varphi$ and the triangle flux $\Phi\to\pi-\Phi$ (mod $2\pi$); it maps the half-filled $\mathcal P$ space onto itself and the spin operators onto a globally $\pi$-rotated copy, under which both $\mathbf S_i\cdot\mathbf S_j$ and $\mathbf S_1\cdot(\mathbf S_2\times\mathbf S_3)$ are invariant. A third-order term $c_1\cos\Phi\sum\mathbf S\cdot\mathbf S + c_2\sin\Phi\,\mathbf S_1\cdot(\mathbf S_2\times\mathbf S_3)$ must therefore be invariant under $\cos\Phi\to-\cos\Phi$, $\sin\Phi\to\sin\Phi$, so $c_1 = 0$: the doublon and holon paths cancel in the real part. Only

$$
H^{(3)} = \pm\frac{24\,t^3\sin\Phi}{U^2}\,\mathbf S_1\cdot(\mathbf S_2\times\mathbf S_3)
\tag{7.13}
$$

survives (sign fixed by the orientation convention). A numerical check on a triangle at $U = 200t$ with the des Cloizeaux fit of Eq. (7.8) gives $7.0920$ against $24\sin0.3 = 7.0925$ for $\Phi = 0.3$, and a $J$ coefficient $JU/t^2 = 4.0000$ with no $t^3/U^2$ correction (Lab 07 "try this" 2 sets up the analogous calculation on a plaquette). With real hoppings ($\Phi = 0$) the third order vanishes, so on triangular and kagome lattices without a magnetic field the first correction to Eq. (7.12) is fourth order. A magnetic field or a spin-orbit induced flux turns Eq. (7.13) on; it is the microscopic origin of chiral spin-liquid proposals in triangular and kagome Mott insulators.

---

## 7.4 Away from half filling: the $t$-$J$ model and its three-site terms

### 7.4.1 Derivation

With $N_e<N$ electrons the low-energy subspace $\mathcal P$ is "no double occupancy", $D = 0$. Now $\mathcal P T\mathcal P\neq 0$: holes move without changing $D$. Split the hopping into pieces that change $D$ by $0,+1,-1$ using $1 = n_{i,-\sigma} + (1-n_{i,-\sigma})$ on both ends of each hop:

$$
\begin{aligned}
T_0 &= -t\sum_{\langle ij\rangle\sigma}\Big[(1-n_{i,-\sigma})c^\dagger_{i\sigma}c_{j\sigma}(1-n_{j,-\sigma}) + n_{i,-\sigma}c^\dagger_{i\sigma}c_{j\sigma}n_{j,-\sigma} + \text{h.c.}\Big],\\
T_{+} &= -t\sum_{i\ne j\,\rm nn,\sigma} n_{i,-\sigma}\,c^\dagger_{i\sigma}c_{j\sigma}\,(1-n_{j,-\sigma}),\qquad T_- = T_+^\dagger .
\end{aligned}
\tag{7.14}
$$

$T_+$ creates a doublon at $i$ from a singly occupied $i$; $T_-$ destroys one. Acting on $\mathcal P$, $\mathcal P T\mathcal P = \mathcal P T_0\mathcal P$ and $\mathcal Q T\mathcal P = T_+\mathcal P$. With $E_a\approx E_b$ (valid when the hole kinetic energy $\ll U$), Eq. (7.6) gives

$$
H_{\rm eff} = \mathcal P T_0\mathcal P - \frac1U\,\mathcal P T_- T_+\mathcal P + O\!\left(\frac{t^3}{U^2}\right).
\tag{7.15}
$$

Expand the product. The doublon is created at site $i$ by an electron $\sigma$ arriving from neighbour $j$ (site $i$ already holds $-\sigma$), and destroyed by an electron $\sigma'$ leaving $i$ for a neighbour $k$. To return to $\mathcal P$, site $k$ must end up singly occupied, so $k$ is either the site $j$ just vacated ($k = j$) or a site that held a hole ($k\ne j$):

$$
\mathcal P T_-T_+\mathcal P = t^2\sum_{i}\sum_{j,k\in{\rm nn}(i)}\sum_{\sigma\sigma'}
\mathcal P\,c^\dagger_{k\sigma'}c_{i\sigma'}n_{i,-\sigma'}\;n_{i,-\sigma}c^\dagger_{i\sigma}c_{j\sigma}\,\mathcal P .
$$

Two cases for the outgoing spin:

* $\sigma' = \sigma$: the same electron (spin) leaves. $c_{i\sigma}n_{i,-\sigma}n_{i,-\sigma}c^\dagger_{i\sigma} = n_{i,-\sigma}(1-n_{i\sigma})$, which on $\mathcal P$ states with site $i$ singly occupied by $-\sigma$ equals $n_{i,-\sigma}$. Term: $c^\dagger_{k\sigma}n_{i,-\sigma}c_{j\sigma}$.
* $\sigma' = -\sigma$: the *other* electron leaves. $c^\dagger_{k,-\sigma}c_{i,-\sigma}n_{i\sigma}n_{i,-\sigma}c^\dagger_{i\sigma}c_{j\sigma}\to c^\dagger_{k,-\sigma}c_{i,-\sigma}c^\dagger_{i\sigma}c_{j\sigma} = -c^\dagger_{k,-\sigma}c^\dagger_{i\sigma}c_{i,-\sigma}c_{j\sigma}$.

Therefore, with $t^2/U = J/4$,

$$
\boxed{\;
\begin{aligned}
H_{t\text{-}J+3} = &-t\sum_{\langle ij\rangle\sigma}\big(\tilde c^\dagger_{i\sigma}\tilde c_{j\sigma} + \text{h.c.}\big)
+ J\sum_{\langle ij\rangle}\Big(\mathbf S_i\cdot\mathbf S_j - \tfrac14 n_in_j\Big)\\
&-\frac{J}{4}\sum_i\sum_{\substack{j\ne k\\ j,k\in{\rm nn}(i)}}\sum_\sigma
\Big(\tilde c^\dagger_{k\sigma}n_{i,-\sigma}\tilde c_{j\sigma} - \tilde c^\dagger_{k,-\sigma}\tilde c^\dagger_{i\sigma}\tilde c_{i,-\sigma}\tilde c_{j\sigma}\Big)
\end{aligned}\;}
\tag{7.16}
$$

with projected operators $\tilde c_{i\sigma} = c_{i\sigma}(1-n_{i,-\sigma})$. The $j = k$ terms of the double sum were separated out and give the exchange term: for $j = k$,

$$
\sum_\sigma\Big(n_{j\sigma}n_{i,-\sigma} - c^\dagger_{j,-\sigma}c_{j\sigma}\,c^\dagger_{i\sigma}c_{i,-\sigma}\Big) = \tfrac12 n_in_j - 2S^z_iS^z_j - \big(S^+_iS^-_j + S^-_iS^+_j\big) = \tfrac12n_in_j - 2\,\mathbf S_i\cdot\mathbf S_j ,
$$

and each bond appears twice (either end can be the doublon site), so $-\tfrac J4\cdot 2(\tfrac12n_in_j - 2\mathbf S_i\cdot\mathbf S_j) = J(\mathbf S_i\cdot\mathbf S_j - \tfrac14n_in_j)$. At half filling Eq. (7.16) reduces to Eq. (7.12), and the three-site terms vanish identically because they need a hole at $j$ or $k$ — Lab 07 part 4 checks both statements on the 10-site cluster.

The term **"$t$-$J$ model"** usually means Eq. (7.16) *without* the last line. That truncation is not a controlled approximation: the three-site terms are of the same order, $J$, as the exchange. They are dropped for two reasons: (i) they only act when a hole is present, so their total weight is $\propto\delta J$ at hole density $\delta$, smaller than the exchange energy $\propto J$; (ii) they complicate numerics. Whether they matter depends on the question.

!!! tip "Physical picture of the three-site term"
    A hole at $k$, a spin at $i$ and a spin at $j$: the electron at $j$ hops through the occupied site $i$ to the empty site $k$, via a virtual doublon. If the two spins form a singlet the amplitude is enhanced. The term is a *correlated hopping* that is favoured in an antiferromagnetic background — it lowers the energy of holes moving within the same sublattice, and it is precisely the piece that gives the hole an effective next-nearest-neighbour hopping in Zhang-Rice-type descriptions of the cuprates.

### 7.4.2 One hole on a 10-site cluster: Hubbard vs $t$-$J$

Lab 07 part 4 puts one hole on the $\sqrt{10}\times\sqrt{10}$ square cluster ($N_\uparrow = 5$, $N_\downarrow = 4$). The Hubbard Hilbert space has $\binom{10}{5}\binom{10}{4} = 52\,920$ states; the $t$-$J$ space (no double occupancy) has $10!/(5!\,4!\,1!) = 1260$. Both effective models are built *inside* the same Fock space as $\mathcal PT\mathcal P - U^{-1}\sum_b\mathcal P T_b\mathcal Q T_b\mathcal P$ ($t$-$J$: only same-bond processes) and $\mathcal PT\mathcal P - U^{-1}\mathcal P T\mathcal Q T\mathcal P$ ($t$-$J$ + three-site), which removes any doubt about signs. Printed ground-state energies:

| $U/t$ | $E_{\rm Hubbard}$ | $E_{t\text{-}J}$ (diff) | $E_{t\text{-}J+3}$ (diff) |
|---|---|---|---|
| 12 | $-5.42746$ | $-5.42522$ ($+0.0022$) | $-5.62859$ ($-0.2011$) |
| 16 | $-4.81748$ | $-4.73343$ ($+0.0841$) | $-4.89521$ ($-0.0777$) |
| 20 | $-4.44901$ | $-4.35280$ ($+0.0962$) | $-4.48347$ ($-0.0345$) |
| 24 | $-4.20703$ | $-4.13961$ ($+0.0674$) | $-4.22452$ ($-0.0175$) |

For $U\ge16t$ the full second-order model is systematically closer to the Hubbard result, with an error that shrinks roughly as $1/U^2$ as expected for the next order. Plain $t$-$J$ has an error that does *not* shrink at this rate (it is the truncation error of the three-site term, which is $O(t^2/U)$). The accidental near-agreement of plain $t$-$J$ at $U = 12t$ is a cancellation, not accuracy.

The cluster also shows the **Nagaoka** state: for large $U$ the ground state becomes fully polarised ($S = 9/2$), with energy $-4t$ independent of $U$ (one hole at the top of the spinless band; in a fully polarised background both the exchange and the three-site terms vanish, Problem 7.4). The crossover values printed by the lab are

$$
U_c^{\rm Hubbard} = 29.99t,\qquad U_c^{t\text{-}J} = 28.96t,\qquad U_c^{t\text{-}J+3} = 30.84t.
$$

The three-site terms move the crossover in the right direction and closer to the exact value. A finite cluster cannot decide the fate of Nagaoka ferromagnetism in the thermodynamic limit; see [Chapter 6](ch06-hubbard-model.md).

![One hole on the 10-site square cluster: exact Hubbard ground-state energy versus the t-J model with and without three-site terms. Vertical dotted lines mark where each model's ground state becomes the Nagaoka state with E = -4t.](../figures/ch07/tj_one_hole.png)

!!! example "Kagome check"
    On the kagome lattice the three-site processes are especially important because every site $i$ has neighbours $j,k$ that are also neighbours of each other (they share a triangle). The three-site term then competes directly with the nearest-neighbour hopping $\tilde c^\dagger_k\tilde c_j$ on the same bond, with a sign that depends on the spin state of $i$. Doped kagome Mott insulators (a long-sought route to unconventional superconductivity, for which chemical doping of herbertsmithite-type compounds has been attempted) should therefore be modelled with Eq. (7.16) in full, and the sign of $t$ matters because the kagome lattice is not bipartite.

---

## 7.5 Fourth order: further-neighbour and ring exchange

### 7.5.1 Process counting and the permutation language

At half filling every term of $H^{(2n)}_{\rm eff}$ corresponds to a sequence of $2n$ hops that starts and ends in $\mathcal P$. When the electrons are back to one per site, the net effect on the *spins* is a permutation of the spins along the sites visited. This is the Dirac-Thouless picture: the effective Hamiltonian is a sum of **permutation operators** over closed or retraced paths,

$$
H_{\rm eff} = \sum_{\rm paths}\;A_{\rm path}\,P_{\rm path},
$$

with amplitudes $A\propto t^{2n}/U^{2n-1}$ whose signs follow from the fermion statistics of the hopping electrons. For spin $\tfrac12$ every permutation can be written in spin operators. The two identities needed here are

$$
P_{ij} = 2\,\mathbf S_i\cdot\mathbf S_j + \tfrac12
\tag{7.17}
$$

(Dirac; check on the triplet, $P_{ij} = +1$, $\mathbf S_i\cdot\mathbf S_j = \tfrac14$, and on the singlet, $P_{ij} = -1$, $\mathbf S_i\cdot\mathbf S_j = -\tfrac34$), and for the cyclic permutation of four spins around a plaquette $1\to2\to3\to4\to1$

$$
P_{1234} + P_{1234}^{-1} = 4\Big[(\mathbf S_1\cdot\mathbf S_2)(\mathbf S_3\cdot\mathbf S_4) + (\mathbf S_1\cdot\mathbf S_4)(\mathbf S_2\cdot\mathbf S_3) - (\mathbf S_1\cdot\mathbf S_3)(\mathbf S_2\cdot\mathbf S_4)\Big] + \sum_{i<j}\mathbf S_i\cdot\mathbf S_j + \tfrac14 ,
\tag{7.18}
$$

where the sum runs over all six pairs. I verified Eq. (7.18) numerically on the 16-dimensional space of four spins (maximal deviation $0$). The four-spin combination in square brackets is the **ring-exchange operator** $R_\square$.

At fourth order three types of processes appear:

1. **Two-site** (hop back and forth twice on one bond): corrects $J$ on that bond. The isolated dimer gives $-16t^4/U^3$.
2. **Three-site** (a path $i$-$j$-$k$ with $i\ne k$): generates an exchange $\propto 4t^4/U^3$ between $i$ and $k$, which are second or third neighbours depending on the geometry, and corrections to the bonds $ij$, $jk$.
3. **Four-site** (a closed square plaquette): generates the cyclic permutations $P_{1234}^{\pm1}$, i.e. ring exchange, plus corrections to all six pairs.

### 7.5.2 Coefficients

Collecting all contributions gives, for the three geometries tested in Lab 07:

| geometry | $J_1$ | $J_2$ | $J_3$ | $K$ (coefficient of $R_\square$) |
|---|---|---|---|---|
| chain | $\dfrac{4t^2}{U} - \dfrac{16t^4}{U^3}$ | $\dfrac{4t^4}{U^3}$ (2nd neighbour) | — | — |
| single plaquette (4-ring) | $\dfrac{4t^2}{U} - \dfrac{20t^4}{U^3}$ | $\dfrac{4t^4}{U^3}$ (diagonal) | — | $\dfrac{80t^4}{U^3}$ |
| square lattice | $\dfrac{4t^2}{U} - \dfrac{24t^4}{U^3}$ | $\dfrac{4t^4}{U^3}$ (diagonal) | $\dfrac{4t^4}{U^3}$ (straight, distance 2) | $\dfrac{80t^4}{U^3}$ |

The square-lattice row is the classic result of Takahashi (1977) and of MacDonald, Girvin and Yoshioka (1988):

$$
H^{(4)}_{\square} = J_1\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j + J_2\sum_{\langle\langle ij\rangle\rangle}\mathbf S_i\cdot\mathbf S_j + J_3\sum_{\langle\langle\langle ij\rangle\rangle\rangle}\mathbf S_i\cdot\mathbf S_j + K\sum_{\square}R_\square .
\tag{7.19}
$$

The three rows are mutually consistent, which is a useful check on the counting: the chain row contains the two-site ($-16$) and three-site pieces; a plaquette adds $-4t^4/U^3$ to each of its four bonds, so a single plaquette gives $-16-4 = -20$; on the square lattice every bond belongs to two plaquettes, giving $-16 - 2\times4 = -24$. The diagonal coupling $J_2 = 4t^4/U^3$ is generated inside a plaquette (both two-step paths between diagonal corners lie in the same plaquette), and the straight-line $J_3 = 4t^4/U^3$ is the chain's second-neighbour term.

Lab 07 part 3 extracts the plaquette row with no perturbative truncation, by fitting the exact des Cloizeaux Hamiltonian Eq. (7.8) of the half-filled 4-site Hubbard ring to $\{1,\ \sum_{\rm sides}\mathbf S_i\cdot\mathbf S_j,\ \sum_{\rm diag}\mathbf S_i\cdot\mathbf S_j,\ R_\square\}$. Printed coefficients:

| $U/t$ | $(J_1 - 4t^2/U)U^3/t^4$ | $J_2U^3/t^4$ | $KU^3/t^4$ | fit residual |
|---|---|---|---|---|
| 10 | $-17.545$ | $4.423$ | $62.860$ | $9.1\times10^{-4}$ |
| 20 | $-19.258$ | $4.118$ | $75.011$ | $3.7\times10^{-5}$ |
| 40 | $-19.804$ | $4.030$ | $78.699$ | $1.2\times10^{-6}$ |
| 80 | $-19.950$ | $4.007$ | $79.671$ | $3.9\times10^{-8}$ |
| 160 | $-19.988$ | $4.002$ | $79.918$ | $1.2\times10^{-9}$ |

A Richardson extrapolation in $1/U^2$ from the two largest $U$ gives $-20.000$, $4.000$ and $80.000$. Note also how badly the fourth-order *formula* does at $U = 10t$: the exact $K$ is $63\,t^4/U^3$, 21% below $80\,t^4/U^3$, because sixth-order terms are not small there. The fit residual is not zero because sixth-order processes generate operators outside the $\{1,O_1,O_2,R_\square\}$ basis; it falls roughly as $U^{-5}$.

![Left: dimer and ring exchange in units of 4t^2/U. Middle: maximal error of all spin excitation energies of Hubbard rings compared with the Heisenberg model (slope -3) and the fourth-order J1-J2 model (slope -5). Right: exact Schrieffer-Wolff coefficients of the plaquette converging to -20, 4 and 80.](../figures/ch07/exchange_vs_U.png)

### 7.5.3 Ring exchange in the cuprates

Equation (7.19) has a measurable consequence. In linear spin-wave theory of the nearest-neighbour Heisenberg model on the square lattice the magnon energy is the same at $(\pi,0)$ and $(\pi/2,\pi/2)$: the magnetic zone boundary is flat. Inelastic neutron scattering on La$_2$CuO$_4$ (Coldea *et al.*, 2001) found a clear dispersion *along* the zone boundary. The fourth-order terms of Eq. (7.19), in particular $K$, produce exactly such a dispersion, and the fit requires a ring exchange that is a sizeable fraction of $J$. The ratio predicted by the expansion,

$$
\frac{K}{J_1} = \frac{80t^4/U^3}{4t^2/U - 24t^4/U^3} = \frac{20\,(t/U)^2}{1 - 6\,(t/U)^2},
\tag{7.20}
$$

is $0.21$ at $U/t = 10$ and $0.67$ at $U/t = 6$ (Worked example 7.1). A ring exchange that is a sizeable fraction of $J$ is therefore natural at the *moderate* one-band $U/t$ of the cuprates: the expansion still converges, but the fourth-order terms are not a small correction, and the large coefficient 80 (compared with 4 for $J_2$, $J_3$) makes $K$ the dominant one. Whether the zone-boundary physics is fully captured by ring exchange or also signals fractionalised high-energy excitations is a research-level question ([Chapter 22](ch22-quantum-magnetism.md), [Chapter 28](ch28-cuprates-nickelates.md)).

### 7.5.4 Ring exchange on the triangular lattice: organics and 1T-TaS$_2$

The triangular lattice has no square plaquettes but rhombi made of two triangles; at fourth order the four sites of each rhombus are permuted cyclically. In permutation language the effective Hamiltonian studied by Motrunich (2005) is

$$
H = J_2\sum_{\langle ij\rangle}P_{ij} + J_4\sum_{\rm rhombi}\big(P_{1234} + P_{1234}^{-1}\big),\qquad J_4 = \frac{20t^4}{U^3},
\tag{7.21}
$$

where $J_4 = K/4$ by Eq. (7.18). The organic Mott insulators $\kappa$-(ET)$_2$Cu$_2$(CN)$_3$ and EtMe$_3$Sb[Pd(dmit)$_2$]$_2$ are half-filled, nearly isotropic triangular systems close to the Mott transition (pressure of a few kbar makes them metallic or superconducting), so $t/U$ is not small and ring exchange is substantial. Motrunich showed variationally that a moderate $J_4/J_2$ favours a spin liquid with a spinon Fermi surface over the $120^\circ$ Néel state, and Lee and Lee (2005) discussed the same state from the gauge-theory side. Yang, Läuchli, Mila and Schmidt (2010) pushed the strong-coupling expansion of the triangular Hubbard model to high order and analysed the resulting spin model. The Star-of-David Mott insulator 1T-TaS$_2$ is another triangular candidate. Lesson: **near a Mott transition the nearest-neighbour Heisenberg model is the wrong starting point**; keep multi-spin terms or work with the Hubbard model directly ([Chapter 25](ch25-mott-physics.md)).

!!! example "Kagome check"
    On the kagome lattice the smallest closed loops are triangles (three sites) and hexagons (six sites). There is no four-site plaquette, so the fourth-order Hamiltonian contains further-neighbour exchanges (second neighbours across a bow-tie vertex and third neighbours along straight lines through a site, both $\propto 4t^4/U^3$) and three-spin corrections on triangles, but the first genuine *ring* exchange appears at sixth order, around hexagons. Third-order chirality terms on triangles, Eq. (7.13), need a flux. This is one reason why the nearest-neighbour kagome Heisenberg model is a better approximation for kagome Cu minerals at large $U/t$ than its square-lattice counterpart is for the cuprates.

---

## 7.6 Superexchange in oxides: Anderson, charge transfer and Goodenough-Kanamori

### 7.6.1 From one band to cation-anion-cation

In transition-metal oxides and halides the metal $d$ orbitals do not overlap directly; they hybridise through a ligand ($p$ orbital of O, F, Cl). Kramers (1934) and Anderson (1950) called the resulting coupling **superexchange**, and Anderson (1959) recast it as kinetic exchange. Consider the minimal cluster $d_1$-$p$-$d_2$ in **hole language** (Cu$^{2+}$ is $d^9$ = one $d$ hole; O$^{2-}$ is $p^6$ = no $p$ hole):

$$
H = \Delta\sum_\sigma n^p_\sigma + U_p\,n^p_\uparrow n^p_\downarrow + U_d\sum_{i=1,2}n^d_{i\uparrow}n^d_{i\downarrow} + t_{pd}\sum_{i\sigma}\big(d^\dagger_{i\sigma}p_\sigma + \text{h.c.}\big),
\tag{7.22}
$$

with two holes. $\Delta$ is the charge-transfer energy (cost of moving a hole from $d$ to $p$), $U_d$ and $U_p$ are on-site repulsions. The ground manifold at $t_{pd} = 0$ has one hole on each metal: four spin states. The splitting $J = E_T - E_S$ appears at fourth order in $t_{pd}$. There are two families of processes.

**(a) Mott-Hubbard channel.** Hole 1 goes $d_1\to p$ (energy $\Delta$), then $p\to d_2$ (doubly occupied $d_2$, energy $U_d$, allowed only in the singlet), then back. This is the one-band problem with an effective hopping $t_{\rm eff} = t_{pd}^2/\Delta$. Singlet amplitude: from $\vert{\uparrow\downarrow}\rangle$ and $\vert{\downarrow\uparrow}\rangle$ the two paths into $\vert d_2^{\uparrow\downarrow}\rangle$ add, $\langle d_2^{\uparrow\downarrow}\vert V R V\vert S\rangle = \sqrt2\,t_{pd}^2/(-\Delta)$; the same for $d_1^{\uparrow\downarrow}$. With the energy denominator $-U_d$,

$$
E_S^{(a)} = 2\times\frac{2t_{pd}^4/\Delta^2}{-U_d} = -\frac{4t_{pd}^4}{\Delta^2U_d},\qquad E_T^{(a)} = 0 .
$$

**(b) Charge-transfer channel.** Both holes move onto the ligand (energy $2\Delta + U_p$; in a single $p$ orbital they must form a singlet). From $\vert S\rangle$, two orderings ($d_1$ first or $d_2$ first) each contribute $t_{pd}^2/(-\Delta)$, and the two spin components add: $\langle p^{\uparrow\downarrow}\vert VRV\vert S\rangle = 2\sqrt2\,t_{pd}^2/(-\Delta)$, so

$$
E_S^{(b)} = \frac{8t_{pd}^4/\Delta^2}{-(2\Delta+U_p)},\qquad E_T^{(b)} = 0 .
$$

All other fourth-order processes (a hole going to $p$ and returning to its own site, and the renormalisation terms of Eq. (7.7)) are spin independent and cancel in $E_T - E_S$. Hence

$$
\boxed{\;J_{180^\circ} = \frac{4t_{pd}^4}{\Delta^2}\left[\frac{1}{U_d} + \frac{2}{2\Delta + U_p}\right] > 0\;}
\tag{7.23}
$$

When $\Delta\gg U_d$ (Mott-Hubbard insulators, early transition metals) the first term dominates and $J\approx 4t_{\rm eff}^2/U_d$. When $\Delta<U_d$ (charge-transfer insulators: late transition-metal oxides such as NiO and the cuprates, in the Zaanen-Sawatzky-Allen classification) the second term competes and the effective one-band "$U$" is set by $\Delta$, not by $U_d$. Lab 07 part 7 diagonalises the cluster exactly for $\Delta = 3$, $U_d = 8$, $U_p = 4$ and finds $J/J_{\rm formula} = 0.9795$, $0.9948$, $0.9987$ at $t_{pd} = 0.2$, $0.1$, $0.05$: the relative error falls as $t_{pd}^2$.

### 7.6.2 The $90^\circ$ bond and Hund's coupling on the ligand

If the metal-ligand-metal angle is $90^\circ$, the two metal orbitals hybridise with **orthogonal** ligand orbitals ($p_x$ and $p_y$). The Mott-Hubbard channel is now absent (a hole cannot go from $d_1$ to $d_2$ through orthogonal orbitals), and in the charge-transfer channel the two holes sit in *different* $p$ orbitals. Their energy depends on their spin through Hund's coupling $J_H$ on the ligand: with the Kanamori parametrisation (inter-orbital repulsion $U' = U_p - 2J_H$), the triplet costs $2\Delta + U' - J_H$ and the singlet $2\Delta + U' + J_H$. Each spin state has four orderings (who goes first, who returns first), each contributing $t_{pd}^4/[(-\Delta)(-E_{\rm int})(-\Delta)]$, and the holes return to their own metals, so the spin state is preserved:

$$
E_{T,S} = -\frac{4t_{pd}^4}{\Delta^2}\,\frac{1}{2\Delta + U' \mp J_H}
\quad\Longrightarrow\quad
\boxed{\;J_{90^\circ} = E_T - E_S = -\frac{4t_{pd}^4}{\Delta^2}\,\frac{2J_H}{(2\Delta+U')^2 - J_H^2} < 0\;}
\tag{7.24}
$$

The coupling is **ferromagnetic** and small: it is proportional to the ligand Hund's coupling. Lab 07 part 7 (same parameters, $J_H = 0.8$) finds the ratio to Eq. (7.24) equal to $0.9740$, $0.9934$, $0.9983$, and $\vert J_{90}/J_{180}\vert = 0.070$.

### 7.6.3 The Goodenough-Kanamori rules

The rules (Goodenough 1955-1963, Kanamori 1959) summarise these mechanisms for partially filled $d$ shells:

1. **Half-filled to half-filled, $180^\circ$ bond:** strong antiferromagnetic (Eq. 7.23). Examples: NiO ($e_g^2$ on Ni$^{2+}$, $T_N\approx 523$ K), the CuO$_2$ planes of La$_2$CuO$_4$, perovskite LaFeO$_3$.
2. **Half-filled to half-filled, $90^\circ$ bond:** weak ferromagnetic (Eq. 7.24), often competing with a direct metal-metal antiferromagnetic exchange. Examples: edge-sharing CuO$_2$ chains (Li$_2$CuO$_2$, CuGeO$_3$), where the sign of the nearest-neighbour exchange depends sensitively on the Cu-O-Cu angle near $90^\circ$-$100^\circ$.
3. **Half-filled to empty orbital:** weak ferromagnetic, through Hund's coupling on the *metal*. Minimal derivation: the electron of half-filled orbital $a$ on site 1 hops (amplitude $t_{ab}$) into empty orbital $b$ on site 2, whose orbital $a$ is occupied. The intermediate state on site 2 has energy $U' - J_H$ if the two spins are parallel and $U' + J_H$ in the singlet. Hence $E_T = -t_{ab}^2/(U'-J_H)$, $E_S = -t_{ab}^2/(U'+J_H)$ and

$$
J = -\frac{2t_{ab}^2J_H}{U'^2 - J_H^2} < 0 .
\tag{7.25}
$$

This is also the mechanism of orbital-order-driven ferromagnetism in Kugel-Khomskii models (e.g. the ferromagnetic planes of LaMnO$_3$ and KCuF$_3$).

For intermediate angles $J$ interpolates; it changes sign somewhere between $90^\circ$ and $180^\circ$ depending on all parameters. Herbertsmithite has a Cu-O-Cu angle far from $90^\circ$ (close to $120^\circ$), which is why its kagome exchange is antiferromagnetic.

!!! warning "Common mistake"
    The one-band Hubbard model ignores the direct (potential) exchange integral $K_{ij} = \int\!\!\int\phi_i(\mathbf r)\phi_j(\mathbf r')\,\frac{e^2}{\vert\mathbf r - \mathbf r'\vert}\,\phi_j(\mathbf r)\phi_i(\mathbf r')$, which is always ferromagnetic and gives $J = 4t^2/U - 2K_{ij}$. For $90^\circ$ bonds, where the kinetic part is weak, $K_{ij}$ can decide the sign.

---

## 7.7 Spin-orbit coupling: Dzyaloshinskii-Moriya and symmetric anisotropy

### 7.7.1 Moriya's derivation for a dimer

Spin-orbit coupling makes hopping spin dependent. For a single-orbital dimer with time-reversal symmetry the most general hopping is

$$
H_{\rm hop} = \sum_{\alpha\beta}c^\dagger_{1\alpha}\,T_{\alpha\beta}\,c_{2\beta} + \text{h.c.},\qquad T = -\big(t\,\mathbb 1 + i\boldsymbol\lambda\cdot\boldsymbol\sigma\big),\quad t,\boldsymbol\lambda\ \text{real}.
\tag{7.26}
$$

($\boldsymbol\lambda$ is first order in spin-orbit coupling; it is odd under exchange of the sites, as required by Hermiticity and time reversal.) The second-order calculation of Section 7.3.1 goes through with $t^2\,\delta\to T$: the $2\to1\to2$ process gives $-\frac1U\mathrm{Tr}\big[T^\dagger(\tfrac12 - \mathbf S_1\cdot\boldsymbol\sigma)T(\tfrac12 + \mathbf S_2\cdot\boldsymbol\sigma)\big]$. The overall sign of $T$ is irrelevant, so use $T = t + i\boldsymbol\lambda\cdot\boldsymbol\sigma$. We need two identities:

$$
T^\dagger T = (t - i\boldsymbol\lambda\cdot\boldsymbol\sigma)(t + i\boldsymbol\lambda\cdot\boldsymbol\sigma) = t^2 + \lambda^2,
$$

and, for any vector $\mathbf a$ (using $(\mathbf a\cdot\boldsymbol\sigma)(\mathbf b\cdot\boldsymbol\sigma) = \mathbf a\cdot\mathbf b + i(\mathbf a\times\mathbf b)\cdot\boldsymbol\sigma$ twice),

$$
T^\dagger(\mathbf a\cdot\boldsymbol\sigma)T = \Big[(t^2 - \lambda^2)\,\mathbf a + 2t\,\boldsymbol\lambda\times\mathbf a + 2(\boldsymbol\lambda\cdot\mathbf a)\boldsymbol\lambda\Big]\cdot\boldsymbol\sigma \equiv (\tilde R\,\mathbf a)\cdot\boldsymbol\sigma .
$$

$\tilde R = (t^2 + \lambda^2)\,\mathcal R$ where $\mathcal R$ is a rotation by angle $2\arctan(\lambda/t)$ about $\hat{\boldsymbol\lambda}$. Then

$$
\mathrm{Tr}\Big[T^\dagger\big(\tfrac12 - \mathbf S_1\cdot\boldsymbol\sigma\big)T\big(\tfrac12 + \mathbf S_2\cdot\boldsymbol\sigma\big)\Big]
= \frac{t^2+\lambda^2}{2} - 2\,(\tilde R\mathbf S_1)\cdot\mathbf S_2 = \frac{t^2+\lambda^2}{2} - 2\,\mathbf S_1\cdot\tilde R^{T}\mathbf S_2 .
$$

The reverse process gives the same expression (it has $\boldsymbol\lambda\to-\boldsymbol\lambda$ and $1\leftrightarrow2$, which together reproduce $\tilde R^T$). Adding both, multiplying by $-1/U$ and writing $\tilde R^T = (t^2-\lambda^2)\mathbb 1 - 2t[\boldsymbol\lambda\times] + 2\boldsymbol\lambda\boldsymbol\lambda^T$, with $-2t\,\mathbf S_1\cdot(\boldsymbol\lambda\times\mathbf S_2) = 2t\,\boldsymbol\lambda\cdot(\mathbf S_1\times\mathbf S_2)$:

$$
\boxed{\;H_{\rm eff} = J\,\mathbf S_1\cdot\mathbf S_2 + \mathbf D\cdot(\mathbf S_1\times\mathbf S_2) + \mathbf S_1\cdot\Gamma\,\mathbf S_2 + \text{const},\qquad
J = \frac{4(t^2-\lambda^2)}{U},\ \ \mathbf D = \frac{8t\boldsymbol\lambda}{U},\ \ \Gamma_{ab} = \frac{8\lambda_a\lambda_b}{U}\;}
\tag{7.27}
$$

This is Moriya's result (1960): the antisymmetric **Dzyaloshinskii-Moriya** interaction is *first* order in spin-orbit coupling, $D/J\sim\lambda/t$, and the symmetric **pseudo-dipolar anisotropy** $\Gamma$ is second order, $\Gamma/J\sim(\lambda/t)^2$. Since $\lambda/t\sim\Delta g/g$ (the same matrix elements shift the $g$ factor), Moriya's estimates are

$$
\frac{D}{J}\sim\frac{\Delta g}{g},\qquad \frac{\Gamma}{J}\sim\Big(\frac{\Delta g}{g}\Big)^2 .
\tag{7.28}
$$

Lab 07 part 5 builds the dimer with $t = 1$, $\boldsymbol\lambda = (0.2,-0.1,0.3)$, $U = 400$, extracts $H_{\rm eff}$ with Eq. (7.8) and fits all nine $M_{ab}$ in $\sum M_{ab}S^a_1S^b_2$. It prints $\mathbf D\,U = (1.6, -0.8, 2.3999)$ against $8t\boldsymbol\lambda = (1.6, -0.8, 2.4)$, and $\Gamma U$ equal to $8\lambda_a\lambda_b$ to four digits.

### 7.7.2 Hidden SU(2) and why anisotropy needs frustration of rotations

Because $\tilde R^T$ is a scaled rotation, Eq. (7.27) can be written $H_{\rm eff} = \frac{4(t^2+\lambda^2)}{U}\,\mathbf S_1\cdot(\mathcal R^T\mathbf S_2) + \text{const}$: a *Heisenberg* coupling in a locally rotated frame. The spectrum of a single bond is therefore a singlet and an exactly degenerate triplet, split by $4(t^2+\lambda^2)/U$; the lab prints levels $(-0.0114, 0, 0, 0)$ against $4(t^2+\lambda^2)/U = 0.011400$. This **hidden SU(2)** (Shekhtman, Entin-Wohlman and Aharony, 1992) means that $\Gamma$ partly compensates $\mathbf D$. Real anisotropy (spin-wave gaps, weak ferromagnetism) arises only when the local rotations required on different bonds cannot be made consistent — on loops, or when several orbitals and Hund's coupling are involved. Keep this in mind when fitting magnon data: dropping $\Gamma$ while keeping $\mathbf D$ overestimates anisotropy effects.

### 7.7.3 Moriya's symmetry rules

For a bond between sites at $\mathbf r_A$ and $\mathbf r_B$ with midpoint $C$:

1. inversion centre at $C$: $\mathbf D = 0$;
2. mirror plane perpendicular to $AB$ through $C$: $\mathbf D$ lies in that plane;
3. mirror plane containing $A$ and $B$: $\mathbf D$ is perpendicular to that plane;
4. two-fold axis perpendicular to $AB$ through $C$: $\mathbf D\perp$ that axis;
5. $n$-fold axis ($n\ge2$) along $AB$: $\mathbf D\parallel AB$.

On a flat kagome layer the layer is a mirror plane containing every bond, so by rule 3 $\mathbf D = D_z\hat z$; with the mirror perpendicular to each bond (rule 2) this is consistent. Buckling of the layer (as in herbertsmithite) removes the in-plane mirror and allows an in-plane component $D_p$. A uniform $D_z$ with the same sense of circulation in up and down triangles is the symmetry-allowed pattern (Elhajal, Canals and Lacroix 2002). Dzyaloshinskii's original application was weak ferromagnetism in $\alpha$-Fe$_2$O$_3$; in La$_2$CuO$_4$ the orthorhombic tilt of the octahedra allows a DM term that cants the Néel moments slightly.

---

## 7.8 The Kitaev interaction from Jackeli-Khaliullin (outline)

Kitaev's honeycomb model (2006)

$$
H_K = K\sum_{\gamma = x,y,z}\ \sum_{\langle ij\rangle\in\gamma}S^\gamma_iS^\gamma_j
\tag{7.29}
$$

couples a *different* spin component on each of the three bond directions and is exactly solvable, with a $\mathbb Z_2$ spin-liquid ground state ([Chapter 24](ch24-spin-liquids.md)). Jackeli and Khaliullin (2009) showed how such bond-dependent couplings arise in a strong-coupling expansion. The steps:

1. **Spin-orbit entangled moments.** Ir$^{4+}$ ($5d^5$) and Ru$^{3+}$ ($4d^5$) in octahedral coordination have one hole in the $t_{2g}$ shell. Strong spin-orbit coupling splits $t_{2g}$ into $j_{\rm eff} = 3/2$ (filled) and $j_{\rm eff} = 1/2$ (one hole). The $j_{\rm eff} = 1/2$ Kramers doublet is the pseudospin $\tilde{\mathbf S}$; its wave function mixes orbitals and spins, e.g. $\vert\tilde\uparrow\rangle\propto\vert yz,\downarrow\rangle + i\vert xz,\downarrow\rangle + \vert xy,\uparrow\rangle$.
2. **Edge-sharing geometry.** Neighbouring octahedra share an edge; the metal-ligand-metal angle is $\approx90^\circ$ and there are *two* ligand paths. On a $z$ bond, ligand-mediated hopping connects $xz$ on one site with $yz$ on the other (and vice versa).
3. **Destructive interference.** Projected onto $j_{\rm eff} = 1/2$, the two paths' hopping amplitudes cancel. The isotropic kinetic exchange $\propto t^2/U$ vanishes at this order — the opposite of a $180^\circ$ bond, which gives a Heisenberg pseudospin coupling plus small anisotropies (as in Sr$_2$IrO$_4$).
4. **Hund's coupling in the intermediate multiplets.** Including the multiplet structure of the excited $d^4$ ($t_{2g}^4$) configuration with Hund's coupling $J_H$ leaves a bond-dependent Ising term: on a $\gamma$ bond only $\tilde S^\gamma_i\tilde S^\gamma_j$ survives, with $K\sim -\,(t^2/U)(J_H/U)$ (ferromagnetic in this mechanism). Since the three bonds of a honeycomb site have three different $\gamma$, Eq. (7.29) follows.
5. **Real materials** have additional terms from direct $d$-$d$ hopping and trigonal distortion: a Heisenberg $J$ (Chaloupka, Jackeli and Khaliullin 2010), the symmetric off-diagonal $\Gamma$ term $\Gamma(\tilde S^\alpha_i\tilde S^\beta_j + \tilde S^\beta_i\tilde S^\alpha_j)$ on a $\gamma$ bond (Rau, Lee and Kee 2014), and further-neighbour $J_3$. Na$_2$IrO$_3$ and $\alpha$-RuCl$_3$ order magnetically at low temperature (zigzag order), so these extra terms matter; the $J$-$K$-$\Gamma$-$J_3$ parametrisation is now standard (review: Winter *et al.* 2017).

The point for this chapter: *the Kitaev interaction is a strong-coupling exchange constant like any other*, computed with the same Eq. (7.6) once the multiplet structure of the intermediate states is included. Exact-cluster downfolding (Eq. 7.8 applied to a two-site multi-orbital Hubbard-Kanamori model with spin-orbit coupling) is the cleanest way to get all of $J, K, \Gamma, \Gamma'$ from Wannier hoppings; it is the multi-orbital generalisation of Lab 07 part 5.

---

## 7.9 Effective spin models of kagome magnets

### 7.9.1 Herbertsmithite and its family

Herbertsmithite ZnCu$_3$(OH)$_6$Cl$_2$ (first synthesised as a pure phase by Shores *et al.* 2005) consists of kagome layers of Cu$^{2+}$ ($d^9$, $S = \tfrac12$) separated by non-magnetic Zn$^{2+}$ layers. The minimal model is

$$
H = J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j + \sum_{\langle ij\rangle}\mathbf D_{ij}\cdot(\mathbf S_i\times\mathbf S_j) + \dots,\qquad \mathbf D_{ij} = D_z\hat z + D_p\hat{\mathbf n}_{ij},
\tag{7.30}
$$

with $J\approx17$ meV, the bonds oriented anticlockwise around each triangle, and further-neighbour couplings small. Electron-spin-resonance analysis (Zorko *et al.* 2008) gives $D_z\approx0.08J$ and a smaller in-plane component. Moriya's estimate Eq. (7.28) with a typical Cu$^{2+}$ $g$ anisotropy, $\Delta g/g\sim0.1$, gives the same order of magnitude. No magnetic order is observed down to the lowest temperatures measured, and neutron scattering shows a continuum of excitations (Han *et al.* 2012), the hallmark of a spin-liquid candidate. Two caveats are essential: Cu/Zn antisite disorder at the several-percent level puts magnetic Cu on the interlayer Zn sites (orphan spins dominate low-$T$ susceptibility), and the DM term is a relevant perturbation. ED studies (Cépas *et al.* 2008) found that $D_z$ beyond a critical value of order $0.1J$ drives the kagome antiferromagnet into $q = 0$ order with coplanar $120^\circ$ spins, so herbertsmithite would sit close to, but on the disordered side of, a quantum critical point. See Norman (2016) for a review.

Related compounds illustrate how chemistry tunes Eq. (7.30): kapellasite (a polymorph of the same formula) has a ferromagnetic nearest-neighbour coupling and competing further-neighbour exchanges across the hexagons; barlowite Cu$_4$(OH)$_6$FBr and its Zn-substituted variants try to reduce the interlayer disorder; Cu(1,3-bdc), a metal-organic *ferromagnetic* kagome magnet with DM, has topological magnon bands (Chisnell *et al.* 2015; [Chapter 22](ch22-quantum-magnetism.md)).

### 7.9.2 What the $D_z$ term does: the lab's kagome study

Lab 07 part 6 builds the $J$-$D_z$ model on the 12-site ($2\times2$) and 18-site ($2\times3$) periodic kagome clusters. Each bond is oriented anticlockwise around its unique triangle, and the DM term is written as a complex spin-flip amplitude using $(\mathbf S_i\times\mathbf S_j)_z = \tfrac i2(S^+_iS^-_j - S^-_iS^+_j)$:

$$
J\,\mathbf S_i\cdot\mathbf S_j + D_z(\mathbf S_i\times\mathbf S_j)_z = J S^z_iS^z_j + \Big(\frac{J + iD_z}{2}\,S^+_iS^-_j + \text{h.c.}\Big).
\tag{7.31}
$$

The DM term is a *phase* $\arctan(D_z/J)$ on the spin-flip hopping, exactly like a flux for hard-core bosons. The lab prints:

| $D_z/J$ | $E_0/N$ ($N = 12$) | $\kappa$ ($N=12$) | $E_0/N$ ($N = 18$) | $\kappa$ ($N=18$) | $\Delta_{S^z=1}$ ($N=18$) |
|---|---|---|---|---|---|
| 0.00 | $-0.453740$ | $0.0000$ | $-0.447126$ | $0.0000$ | $0.2846$ |
| 0.04 | $-0.453769$ | $-0.0007$ | $-0.447690$ | $-0.0701$ | $0.2617$ |
| 0.08 | $-0.459505$ | $-0.1647$ | $-0.456185$ | $-0.1401$ | $0.2229$ |
| 0.20 | $-0.507485$ | $-0.2196$ | $-0.501231$ | $-0.2114$ | $0.2076$ |

where $\kappa = \langle(\mathbf S_i\times\mathbf S_j)_z\rangle$ per oriented bond (energies in units of $J$). At $D_z = 0$, $\kappa = 0$ exactly (SU(2)-singlet ground state); a positive $D_z$ locks a *negative* uniform vector chirality, approaching the classical $q = 0$ value $-\sqrt3/8 = -0.2165$ (and slightly exceeding it in magnitude at large $D_z$ thanks to quantum fluctuations). On the 12-site cluster $\kappa$ jumps between $D_z/J = 0.06$ and $0.07$ (a level crossing); on the 18-site cluster it rises smoothly. The ESR window for herbertsmithite lies exactly in the region where the small clusters change character, which illustrates why the question "spin liquid or $q = 0$ order?" for $D_z\approx0.08J$ needs large-scale methods ([Chapter 12](ch12-dmrg-tensor-networks.md)). The Hellmann-Feynman identity $dE_0/dD_z = \sum_{\rm bonds}\kappa$ is checked by finite differences.

![Kagome J-Dz model on 12- and 18-site clusters: uniform vector chirality (left) and the lowest Sz = 1 excitation energy (right) as functions of Dz/J. The shaded band is the range of Dz/J discussed for herbertsmithite.](../figures/ch07/kagome_dm.png)

### 7.9.3 Kagome metals are not strong-coupling magnets

The metallic kagome magnets (Fe$_3$Sn$_2$, Mn$_3$Sn, FeGe, Co$_3$Sn$_2$S$_2$) have local moments coupled through itinerant electrons; their exchange constants come from DFT mapping or RKKY-type physics, not from a $t/U$ expansion. Nevertheless the *symmetry* content of this chapter carries over unchanged: Moriya's rules fix the allowed DM pattern (it selects the inverse-triangular $120^\circ$ order of Mn$_3$Sn), and Eq. (7.30) is the natural parametrisation of their spin waves. The AV$_3$Sb$_5$ family is weakly correlated and is treated in Chapters [17](ch17-rpa-instabilities.md), [18](ch18-functional-rg.md) and [29](ch29-kagome-metals.md).

---

## 7.10 Worked examples

### Worked example 7.1 — How big is ring exchange in a cuprate-like square lattice?

Evaluate Eq. (7.19) at two values of $U/t$.

* $U/t = 10$: $J_1 = \tfrac{4t^2}{U}\big(1 - 6\tfrac{t^2}{U^2}\big) = 0.4t\times0.94 = 0.376t$; $J_2 = J_3 = 4t^4/U^3 = 0.004t$; $K = 80t^4/U^3 = 0.08t$. Hence $K/J_1 = 0.08/0.376 = 0.21$, in agreement with Eq. (7.20), $20\times0.01/0.94 = 0.21$, while $J_2/J_1 = J_3/J_1 = 0.011$.
* $U/t = 6$: $J_1 = 0.667t\times(1 - 6/36) = 0.556t$; $K = 80/216\,t = 0.370t$; $K/J_1 = 0.67$; $J_2/J_1 = 0.033$.

Lessons: (i) $K/J_1\approx20(t/U)^2$ is twenty times larger than the further-neighbour ratios, so ring exchange is the first correction to worry about on the square lattice. (ii) At $U/t\lesssim6$ the fourth-order expansion itself is unreliable (compare the plaquette table: at $U = 10t$ the exact $K$ is already 21% below $80t^4/U^3$).

### Worked example 7.2 — Reading exchange constants off an exact cluster

Given exact low-energy eigenstates of a cluster, Eq. (7.8) produces $H_{\rm eff}$ as a $d_{\mathcal P}\times d_{\mathcal P}$ matrix. To extract couplings, choose a basis of operators $\{O_k\}$ allowed by symmetry, flatten each to a vector, and solve the linear least-squares problem $H_{\rm eff}\approx\sum_kc_kO_k$. The fit residual measures the operator content you omitted. In the lab: for the plaquette the residual is $3.9\times10^{-8}$ at $U = 80t$, which is consistent with omitted sixth-order operators of size $\sim t^6/U^5 = 3\times10^{-10}$ times a combinatorial factor; for the SOC dimer the nine-component fit is exact. *Always report the residual* — it is your error bar.

### Worked example 7.3 — Classical energy of the kagome $q = 0$ state with $D_z$

In the coplanar $q = 0$ state the three spins of every triangle are at $120^\circ$. For an anticlockwise bond $i\to j$, $(\mathbf S_i\times\mathbf S_j)_z = S^2\sin(\theta_j - \theta_i) = \pm S^2\sin120^\circ = \pm\frac{\sqrt3}{8}$ for $S = \tfrac12$, with the sign set by the sense of rotation of the spins (the vector chirality). $\mathbf S_i\cdot\mathbf S_j = S^2\cos120^\circ = -\tfrac18$. With $2N$ bonds,

$$
\frac{E_{\rm cl}}{N} = 2\Big(-\frac J8 \pm \frac{\sqrt3}{8}D_z\Big) = -\frac J4 \pm\frac{\sqrt3}{4}D_z .
$$

For $D_z>0$ the negative chirality wins, with slope $dE/dD_z = -\sqrt3/4 = -0.433$ per site. The quantum result from the lab at $D_z = 0.3J$ ($N = 12$) has slope $2\kappa = -0.462$ per site: same sign and similar size, as expected deep in the ordered regime.

---

## Lab 07 — Strong coupling by exact diagonalisation

Run from the repository root:

```bash
OMP_NUM_THREADS=1 python3 code/labs/ch07_strong_coupling.py
```

It finishes in about 60 s on one core (59.3 s in my run) and writes three figures to `docs/figures/ch07/`. It uses its own vectorised Fock-space builder (the `scslib` builders are kept for cross-checks) and prints a `check passed` line for every assertion. The seven parts:

1. **Hubbard dimer.** $E_T - E_S$ from ED versus $\tfrac12(\sqrt{U^2+16t^2}-U)$ (exact to $10^{-12}$), $4t^2/U$ and $4t^2/U - 16t^4/U^3$.
2. **Rings $L = 6, 8$.** All $\binom{L}{L/2}$ spin levels of the Hubbard model versus the Heisenberg and fourth-order $J_1$-$J_2$ models; asserts the error exponents $-3$ and $-5$ (printed: $-2.94$, $-2.98$ and $-4.87$, $-4.91$). The effective $J$ from the lowest gap, in units of $4t^2/U$, is $0.917$ at $U = 8t$ and $0.998$ at $U = 48t$ for $L = 8$.
3. **Plaquette.** Exact des Cloizeaux $H_{\rm eff}$, Eq. (7.8), decomposed into $J_1$, $J_2$, $K$; asserts the extrapolated $-20$, $4$, $80$ (Section 7.5.2).
4. **One hole on the 10-site cluster.** Hubbard (52 920 states, Lanczos) versus $t$-$J$ and $t$-$J$ + three-site (1260 states), all built from the same hopping operators; asserts that at half filling $\mathcal PT\mathcal QT\mathcal P/U$ equals $J\sum(\mathbf S\cdot\mathbf S - \tfrac14)$, that the three-site terms vanish there, that the full second-order model is closer to Hubbard for $U\ge16t$, and locates the Nagaoka crossover (Section 7.4.2).
5. **Moriya dimer.** Spin-dependent hopping $t + i\boldsymbol\lambda\cdot\boldsymbol\sigma$; asserts $\mathbf D = 8t\boldsymbol\lambda/U$, $\Gamma_{ab} = 8\lambda_a\lambda_b/U$ and the hidden-SU(2) spectrum (Section 7.7).
6. **Kagome $J$-$D_z$ model** on 12 and 18 sites; asserts agreement with the `scslib` Heisenberg builder at $D_z = 0$, vanishing chirality at $D_z = 0$, Hellmann-Feynman $dE_0/dD_z = \sum\kappa$, and chirality locking at large $D_z$ (Section 7.9.2).
7. **Goodenough-Kanamori clusters** ($180^\circ$ and $90^\circ$); asserts Eqs. (7.23) and (7.24) as $t_{pd}\to0$ with relative error $\propto t_{pd}^2$, and the signs (Section 7.6).

Figures: `exchange_vs_U.png` (Section 7.5.2), `tj_one_hole.png` (Section 7.4.2), `kagome_dm.png` (Section 7.9.2).

**What to look for.** In `exchange_vs_U.png` (middle panel) the two families of straight lines have slopes $-3$ and $-5$ on the log-log plot: each order of the expansion buys two powers of $t/U$. In the left panel the $L = 6$ ring at $U = 8t$ gives $J_{\rm eff}/(4t^2/U) = 1.018>1$ while $L = 8$ gives $0.917$: on the 6-ring, plausibly the cyclic exchange around the whole ring (which appears at sixth order) is not negligible at $U = 8t$; this finite-size effect disappears at large $U$. In `tj_one_hole.png`, note that the $t$-$J$ + three-site curve lies *below* the exact Hubbard curve: a truncated effective Hamiltonian is not variational, so "lower energy" does not mean "better model".

**Try this.**

1. Put one hole on the 12-site kagome cluster in part 4 (Hubbard dimension $\binom{12}{6}\binom{12}{5} = 731\,808$: feasible with the lab's vectorised builder, but slow). For which sign of $t$ do the three-site terms matter most, and which sign gives Nagaoka-like ferromagnetism?
2. In part 3 add a uniform flux $\Phi$ through the plaquette (complex $T_{ij}$) and fit an extra operator, the scalar chirality summed over the four triangles of the plaquette. Confirm that its coefficient is odd in $\Phi$ and starts at order $t^4/U^3$ for a square loop (there is no third-order term on a bipartite loop).
3. In part 6 add an in-plane DM component $D_p$ (this breaks $S^z$ conservation: you must work in the full $2^{12}$ space) and study how the $S^z = 1$ "gap" and the chirality change for $D_p = 0.01J$-$0.03J$.

---

## Quiz

**Q1 (single answer).** Why does ordinary Rayleigh-Schrödinger perturbation theory in $t$ fail for the half-filled Hubbard model at $U\gg t$?

- **A.** Because $t$ is not small compared with $U$.
- **B.** Because the unperturbed ground state is $2^N$-fold degenerate and the correct zeroth-order state is unknown.
- **C.** Because the first-order energy shift diverges.
- **D.** Because the Hubbard model has no gap at $t = 0$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. At $t = 0$ every singly occupied configuration has $E = 0$: $2^N$ degenerate states.
    2. Non-degenerate perturbation theory needs a unique zeroth-order state; here the right one is an entangled spin state found only by diagonalising $H_{\rm eff}$.
    3. A is the opposite of the assumption; C is false ($\mathcal PT\mathcal P = 0$ at half filling, so the first-order shift is zero, not divergent); D is false (the gap to $D = 1$ states is $U$).

**Q2 (multiple answers).** In the Schrieffer-Wolff construction of Section 7.2:

- **A.** $S$ is anti-Hermitian and block-off-diagonal at first order.
- **B.** $[S_1,V_d]$ contributes to $H_{\rm eff}$ at second order.
- **C.** $H_{\rm eff} = H_0 + V_d + \tfrac12[S_1,V_{od}]$ to second order.
- **D.** Observables must be transformed with the same unitary.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: $e^S$ unitary requires $S^\dagger = -S$; it must undo $V_{od}$, so it connects $\mathcal P$ and $\mathcal Q$.
    2. B is false: off-diagonal $\times$ diagonal is off-diagonal; it is removed by $S_2$.
    3. C is Eq. (7.5).
    4. D: Section 7.2.5; e.g. the double occupancy, Eq. (7.9).

**Q3 (single answer).** For the half-filled Hubbard model the bond energy of two *parallel* spins at second order is

- **A.** $-4t^2/U$
- **B.** $-2t^2/U$
- **C.** $0$
- **D.** $+4t^2/U$

??? success "Answer and line-by-line reasoning"
    **C.**

    1. $J(\mathbf S_i\cdot\mathbf S_j - \tfrac14)$ with $\mathbf S_i\cdot\mathbf S_j = \tfrac14$ for the triplet gives 0.
    2. Physically, the virtual hop would put two parallel spins on one orbital — forbidden by Pauli.
    3. A is the singlet value ($\mathbf S_i\cdot\mathbf S_j = -\tfrac34$).

**Q4 (multiple answers).** The three-site terms of the $t$-$J$ model, Eq. (7.16):

- **A.** are of the same order in $t/U$ as the exchange term.
- **B.** vanish identically at half filling.
- **C.** vanish in a fully polarised background.
- **D.** only renormalise the nearest-neighbour hopping amplitude.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: their prefactor is $J/4 = t^2/U$.
    2. B: they need a hole at $j$ (or at $k$); there is none at half filling. The lab asserts this.
    3. C: the first term needs $n_{i,-\sigma} = 1$ for the hopping spin $\sigma$, the second needs opposite spins at $i$ and $j$; both are zero if all spins are parallel (Problem 7.4).
    4. D is false: they move a hole between *second or third* neighbours $j$ and $k$ (through $i$), with a spin-dependent amplitude.

**Q5 (single answer).** The exact plaquette fit of Lab 07 gives $J_1 = 4t^2/U - 20t^4/U^3$, but on the infinite square lattice the coefficient is $-24$. The difference is because:

- **A.** the plaquette has periodic boundary conditions.
- **B.** each square-lattice bond belongs to two plaquettes, each contributing $-4t^4/U^3$.
- **C.** the ring exchange is absent on the infinite lattice.
- **D.** the plaquette has a different $J_2$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Two-site processes give $-16$ in both cases.
    2. Each plaquette a bond belongs to adds $-4$; one plaquette: $-20$; two plaquettes: $-24$.
    3. C and D are false: $K = 80$ and $J_2 = 4$ in both.

**Q6 (multiple answers).** Which statements about the third-order term of the half-filled Hubbard model are correct?

- **A.** It vanishes on bipartite lattices.
- **B.** On a triangle with real hoppings it renormalises $J$ by $\propto t^3/U^2$.
- **C.** On a triangle with flux $\Phi$ it gives a scalar chirality $\propto\sin\Phi\,t^3/U^2$.
- **D.** Its sign depends on the sign of $t$ when $\Phi\neq0$.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: an odd number of hops cannot close a loop on a bipartite lattice.
    2. B is false: particle-hole symmetry ($\Phi\to\pi-\Phi$) kills the $\cos\Phi$ part (Section 7.3.4); the numerical triangle check gives $JU/t^2 = 4.0000$ with no $t^3/U^2$ correction.
    3. C: Eq. (7.13).
    4. D: $t\to-t$ on all three bonds multiplies $t_{12}t_{23}t_{31}$ by $-1$, i.e. $\Phi\to\Phi+\pi$, and $\sin(\Phi+\pi) = -\sin\Phi$: the chirality coefficient changes sign.

**Q7 (single answer).** In a charge-transfer insulator ($\Delta < U_d$), the $180^\circ$ superexchange Eq. (7.23) is dominated by:

- **A.** the direct $d$-$d$ overlap.
- **B.** the channel with both holes on the ligand, $\propto 2/(2\Delta + U_p)$.
- **C.** the Hund's coupling on the ligand.
- **D.** spin-orbit coupling.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Compare $1/U_d$ with $2/(2\Delta + U_p)$: for $\Delta = 3.5$, $U_p = 4$, $U_d = 10$ eV the second is $0.18$ eV$^{-1}$, the first $0.10$ eV$^{-1}$.
    2. C enters only for orthogonal ligand orbitals ($90^\circ$).
    3. A and D are not in Eq. (7.22).

**Q8 (multiple answers).** Moriya's result for a single bond with spin-orbit hopping $t + i\boldsymbol\lambda\cdot\boldsymbol\sigma$:

- **A.** $\vert\mathbf D\vert/J\approx2\lambda/t$ to leading order.
- **B.** $\Gamma$ is second order in $\lambda$.
- **C.** The single-bond spectrum is anisotropic (the triplet splits).
- **D.** $\mathbf D = 0$ if the bond midpoint is an inversion centre.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: $D/J = 8t\lambda/[4(t^2-\lambda^2)]\approx2\lambda/t$.
    2. B: $\Gamma_{ab} = 8\lambda_a\lambda_b/U$.
    3. C is false: hidden SU(2) — the lab prints a threefold-degenerate triplet.
    4. D: inversion maps $\boldsymbol\lambda\to-\boldsymbol\lambda$ and also fixes the bond, so $\boldsymbol\lambda = 0$ (Moriya's rule 1).

**Q9 (single answer).** In the Jackeli-Khaliullin mechanism the isotropic Heisenberg exchange of $j_{\rm eff} = \tfrac12$ moments across a $90^\circ$ edge-shared bond is suppressed because:

- **A.** the hopping is zero by symmetry.
- **B.** the two ligand paths interfere destructively in the $j_{\rm eff} = \tfrac12$ channel.
- **C.** $U$ is infinite for $5d$ ions.
- **D.** the Kitaev term absorbs it.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The two Ir-O-Ir paths connect $xz\leftrightarrow yz$ with amplitudes that cancel once projected onto the $j_{\rm eff} = \tfrac12$ doublet.
    2. A is false (orbital hoppings are large); C is false ($5d$ $U$ is relatively small); D is not a mechanism.

**Q10 (multiple answers).** For the kagome $J$-$D_z$ model (Lab 07 part 6):

- **A.** $D_z$ can be written as a phase on the spin-flip amplitude.
- **B.** At $D_z = 0$ the uniform vector chirality vanishes.
- **C.** For $D_z > 0$ (anticlockwise bonds) the ground state prefers negative vector chirality.
- **D.** The 12-site cluster proves that herbertsmithite is a spin liquid.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: Eq. (7.31), phase $\arctan(D_z/J)$.
    2. B: the singlet ground state is SU(2) invariant; a vector expectation value must vanish. Printed $\kappa = 0.0000$.
    3. C: $E = \dots + D_z\sum\kappa$ is lowered by $\kappa<0$; printed $\kappa = -0.2196$ at $D_z = 0.2J$.
    4. D is false: the 12- and 18-site clusters behave differently around $D_z\approx0.06$-$0.08J$; no conclusion about the thermodynamic limit follows.

---

## Practice problems

### Problem 7.1 — The dimer to sixth order  (difficulty: ★☆☆)

The half-filled Hubbard dimer has singlet energy $E_S = \tfrac12(U - \sqrt{U^2+16t^2})$ and triplet energy $E_T = 0$. Expand $J_{\rm ex} = E_T - E_S$ to order $t^6/U^5$ and compare with the lab at $U = 8t$.

??? success "Solution (line by line)"
    **Step 1.** Write $J_{\rm ex} = \tfrac U2\big(\sqrt{1+x} - 1\big)$ with $x = 16t^2/U^2$.

    **Step 2.** $\sqrt{1+x} - 1 = \tfrac x2 - \tfrac{x^2}{8} + \tfrac{x^3}{16} - \dots$

    **Step 3.** Insert: $\tfrac U2\cdot\tfrac{8t^2}{U^2} = \tfrac{4t^2}{U}$; $\tfrac U2\cdot\tfrac{256t^4}{8U^4} = \tfrac{16t^4}{U^3}$; $\tfrac U2\cdot\tfrac{4096t^6}{16U^6} = \tfrac{128t^6}{U^5}$.

    $$
    \boxed{J_{\rm ex} = \frac{4t^2}{U} - \frac{16t^4}{U^3} + \frac{128t^6}{U^5} - \dots}
    $$

    **Step 4 (check).** At $U = 8t$: $0.5 - 0.03125 + 0.00391 = 0.47266$, versus the exact $0.472136$ printed by the lab; the remaining $5\times10^{-4}$ is the next (eighth-order) term. The second-order value $0.5$ is 6% too large, consistent with the left panel of `exchange_vs_U.png`.

### Problem 7.2 — Double occupancy in the Mott insulator  (difficulty: ★☆☆)

Using Eq. (7.9), compute the double occupancy per site $d = \langle D\rangle/N$ of the half-filled square-lattice Hubbard model at large $U$, given the Heisenberg ground-state energy $e_0 = -0.6694J$ per site (quantum Monte Carlo). Evaluate it for $U = 12t$. Repeat for the chain using the Bethe-ansatz value $\langle\mathbf S_i\cdot\mathbf S_{i+1}\rangle = \tfrac14 - \ln2$.

??? success "Solution (line by line)"
    **Step 1.** Square lattice: two bonds per site, so $\langle\mathbf S_i\cdot\mathbf S_j\rangle = e_0/(2J) = -0.3347$ per bond.

    **Step 2.** Per site, $\sum_{\rm bonds}\langle\mathbf S\cdot\mathbf S - \tfrac14\rangle/N = 2(-0.3347 - 0.25) = -1.1694$.

    **Step 3.** Eq. (7.9): $d = -\tfrac{4t^2}{U^2}\times(-1.1694) = 4.68\,t^2/U^2$.

    $$
    \boxed{d_\square\approx4.68\,\frac{t^2}{U^2},\qquad d_\square(U = 12t)\approx0.033}
    $$

    **Step 4 (chain).** One bond per site, $\langle\mathbf S\cdot\mathbf S - \tfrac14\rangle = -\ln2$, so $\boxed{d_{\rm chain} = 4\ln2\,t^2/U^2\approx2.77\,t^2/U^2}$.

    **Step 5 (sanity).** $d>0$ as it must; it is small compared with the uncorrelated value $1/4$; and it is larger on the square lattice because there are more bonds per site and the bonds are more singlet-like than in a classical Néel state ($\langle\mathbf S\cdot\mathbf S\rangle = -\tfrac14$ would give $4t^2/U^2$).

### Problem 7.3 — The Schrieffer-Wolff generator of the Hubbard model  (difficulty: ★★☆)

With $H_0 = UD$ and $T = T_0 + T_+ + T_-$ (Eq. 7.14), show that $S_1 = (T_+ - T_-)/U$ satisfies Eq. (7.4), and recover Eq. (7.15).

??? success "Solution (line by line)"
    **Step 1.** $T_+$ raises $D$ by one: $DT_+ = T_+(D+1)$. Hence $[T_+,D] = T_+D - DT_+ = -T_+$. Similarly $[T_-,D] = +T_-$, $[T_0,D] = 0$.

    **Step 2.** $V_{od}$ consists of the parts that change $D$: $V_{od} = T_+ + T_-$ (restricted to the $\mathcal P$-$\mathcal Q$ blocks; inside $\mathcal Q$ the parts that change $D$ between $D = 1$ and $D = 2$ are higher-energy corrections we can ignore at this order).

    **Step 3.** $[S_1,H_0] = \tfrac{U}{U}\big([T_+,D] - [T_-,D]\big) = -T_+ - T_- = -V_{od}$. ✓

    **Step 4.** $\tfrac12[S_1,V_{od}] = \tfrac{1}{2U}[T_+ - T_-,T_+ + T_-] = \tfrac{1}{2U}\big([T_+,T_-] - [T_-,T_+]\big) = \tfrac1U\big(T_+T_- - T_-T_+\big)$.

    **Step 5.** Project on $\mathcal P$ ($D = 0$): $T_-\mathcal P = 0$ (nothing to destroy), so $\mathcal PT_+T_-\mathcal P = 0$ and

    $$
    \boxed{\mathcal P\tilde H\mathcal P = \mathcal PT_0\mathcal P - \frac1U\mathcal PT_-T_+\mathcal P}
    $$

    which is Eq. (7.15). **Check:** at half filling $T_0$ annihilates $\mathcal P$ and the result is Eq. (7.10).

### Problem 7.4 — Why Nagaoka's energy is the same in all three models  (difficulty: ★★☆)

Show that in a fully polarised state with one hole, the exchange term and both three-site terms of Eq. (7.16) give zero, so that the Hubbard, $t$-$J$ and $t$-$J$+three-site energies of the Nagaoka state coincide (as the lab finds: $E = -4t$ for all three on the 10-site cluster).

??? success "Solution (line by line)"
    **Step 1 (exchange).** For two occupied neighbours $\mathbf S_i\cdot\mathbf S_j = \tfrac14$ and $n_in_j = 1$: $J(\tfrac14 - \tfrac14) = 0$. Bonds touching the hole have $n_in_j = 0$ and $\mathbf S\cdot\mathbf S = 0$. So the exchange term vanishes.

    **Step 2 (first three-site term).** $\tilde c^\dagger_{k\sigma}n_{i,-\sigma}\tilde c_{j\sigma}$ requires an electron of spin $\sigma$ at $j$ and spin $-\sigma$ at $i$. All spins are $\uparrow$, so $n_{i\downarrow} = 0$ whenever $\sigma = \uparrow$, and there is no $\downarrow$ electron to move when $\sigma = \downarrow$. Zero.

    **Step 3 (second three-site term).** $\tilde c^\dagger_{k,-\sigma}\tilde c^\dagger_{i\sigma}\tilde c_{i,-\sigma}\tilde c_{j\sigma}$ requires spin $-\sigma$ at $i$ and spin $\sigma$ at $j$: opposite spins. Zero.

    **Step 4.** Only $\mathcal PT_0\mathcal P$ survives: spinless fermions with one hole. On the $\sqrt{10}\times\sqrt{10}$ cluster, $9$ fermions fill all single-particle states except the top one, at $+4t$ (the point $(\pi,\pi)$ belongs to this cluster). Since $\mathrm{Tr}\,T = 0$,

    $$
    \boxed{E_{\rm Nagaoka} = 0 - 4t = -4t}
    $$

    **Step 5 (exactness).** In the Hubbard model the polarised state also has no double occupancy at any $U$ (Pauli), so $E = -4t$ is exact for all $U$, as the lab asserts.

### Problem 7.5 — Three-spin permutations and the scalar chirality  (difficulty: ★★☆)

Using $P_{ij} = 2\mathbf S_i\cdot\mathbf S_j + \tfrac12$ and $P_{123} = P_{12}P_{23}$, $P_{132} = P_{23}P_{12}$, prove the two identities quoted in Section 7.3.4.

??? success "Solution (line by line)"
    **Step 1.** For spin $\tfrac12$, $S^aS^b = \tfrac14\delta_{ab} + \tfrac i2\epsilon_{abc}S^c$ on the same site.

    **Step 2.** $(\mathbf S_1\cdot\mathbf S_2)(\mathbf S_2\cdot\mathbf S_3) = \sum_{ab}S^a_1S^b_3\,S^a_2S^b_2 = \tfrac14\mathbf S_1\cdot\mathbf S_3 + \tfrac i2\sum_{abc}\epsilon_{abc}S^a_1S^c_2S^b_3$.

    **Step 3.** $(\mathbf S_2\cdot\mathbf S_3)(\mathbf S_1\cdot\mathbf S_2) = \sum_{ab}S^a_1S^b_3\,S^b_2S^a_2 = \tfrac14\mathbf S_1\cdot\mathbf S_3 + \tfrac i2\sum_{abc}\epsilon_{bac}S^a_1S^c_2S^b_3$.

    **Step 4.** Sum: $\{\mathbf S_1\cdot\mathbf S_2,\mathbf S_2\cdot\mathbf S_3\} = \tfrac12\mathbf S_1\cdot\mathbf S_3$. Difference: $[\mathbf S_1\cdot\mathbf S_2,\mathbf S_2\cdot\mathbf S_3] = i\sum\epsilon_{abc}S^a_1S^c_2S^b_3 = -i\,\mathbf S_1\cdot(\mathbf S_2\times\mathbf S_3)$.

    **Step 5.** $P_{12}P_{23} + P_{23}P_{12} = 4\{\mathbf S_1\cdot\mathbf S_2,\mathbf S_2\cdot\mathbf S_3\} + 2(\mathbf S_1\cdot\mathbf S_2 + \mathbf S_2\cdot\mathbf S_3) + \tfrac12$, so

    $$
    \boxed{P_{123} + P_{132} = 2(\mathbf S_1\cdot\mathbf S_2 + \mathbf S_2\cdot\mathbf S_3 + \mathbf S_3\cdot\mathbf S_1) + \tfrac12}
    $$

    **Step 6.** $P_{12}P_{23} - P_{23}P_{12} = 4[\mathbf S_1\cdot\mathbf S_2,\mathbf S_2\cdot\mathbf S_3]$, so $\boxed{P_{123} - P_{132} = -4i\,\mathbf S_1\cdot(\mathbf S_2\times\mathbf S_3)}$.

    **Step 7 (check).** On the fully polarised state all permutations give $+1$: left side $2$, right side $2\times\tfrac34 + \tfrac12 = 2$. ✓ The chirality vanishes on it, consistent with $P_{123} = P_{132}$ there. ✓

### Problem 7.6 — Superexchange numbers for a CuO$_2$ plane  (difficulty: ★★☆)

Take representative charge-transfer parameters for the cuprates, $t_{pd} = 1.3$ eV, $\Delta = 3.5$ eV, $U_d = 10$ eV, $U_p = 4$ eV (published estimates vary by tens of percent). (a) Evaluate Eq. (7.23). (b) Running the lab's `cac_cluster(180, 1.3, 3.5, 10.0, 4.0)` gives the exact three-orbital cluster value $J = 0.158$ eV. Explain the discrepancy, and compare with the measured $J\approx0.13$ eV of La$_2$CuO$_4$.

??? success "Solution (line by line)"
    **Step 1.** $t_{pd}^4 = 2.856$ eV$^4$, $\Delta^2 = 12.25$ eV$^2$, so $4t_{pd}^4/\Delta^2 = 0.933$ eV$^2$.

    **Step 2.** Bracket: $1/U_d + 2/(2\Delta+U_p) = 0.100 + 2/11 = 0.282$ eV$^{-1}$.

    **Step 3.** $\boxed{J_{\rm 4th} = 0.263\ \text{eV}}$; the charge-transfer channel contributes 65% of it.

    **Step 4.** The expansion parameter is $(t_{pd}/\Delta)^2 = 0.14$, multiplied by combinatorial factors of order several at sixth order; the series is converging but slowly, and the fourth-order value overestimates the exact cluster result ($0.158$ eV) by 66%. Higher orders (delocalisation of the hole onto O, which is the Zhang-Rice physics) reduce $J$.

    **Step 5.** The exact cluster value is within about 20% of experiment, which is as good as such a minimal model can be; the remaining difference involves other O orbitals, longer-range hopping and the precise parameters. **Lesson:** for real oxides use exact cluster diagonalisation (Eq. 7.8) on the multi-orbital model, not the fourth-order formula.

### Problem 7.7 — Moriya's rotation identity  (difficulty: ★★☆)

Prove $T^\dagger(\mathbf a\cdot\boldsymbol\sigma)T = [(t^2-\lambda^2)\mathbf a + 2t\boldsymbol\lambda\times\mathbf a + 2(\boldsymbol\lambda\cdot\mathbf a)\boldsymbol\lambda]\cdot\boldsymbol\sigma$ for $T = t + i\boldsymbol\lambda\cdot\boldsymbol\sigma$, and show that the right-hand side is $(t^2+\lambda^2)$ times a rotation of $\mathbf a$ by the angle $\theta = 2\arctan(\lambda/t)$ about $\hat{\boldsymbol\lambda}$.

??? success "Solution (line by line)"
    **Step 1.** Expand: $(t - i\boldsymbol\lambda\cdot\boldsymbol\sigma)(\mathbf a\cdot\boldsymbol\sigma)(t + i\boldsymbol\lambda\cdot\boldsymbol\sigma) = t^2\mathbf a\cdot\boldsymbol\sigma + it\big[(\mathbf a\cdot\boldsymbol\sigma)(\boldsymbol\lambda\cdot\boldsymbol\sigma) - (\boldsymbol\lambda\cdot\boldsymbol\sigma)(\mathbf a\cdot\boldsymbol\sigma)\big] + (\boldsymbol\lambda\cdot\boldsymbol\sigma)(\mathbf a\cdot\boldsymbol\sigma)(\boldsymbol\lambda\cdot\boldsymbol\sigma)$.

    **Step 2.** Commutator: $(\mathbf a\cdot\boldsymbol\sigma)(\boldsymbol\lambda\cdot\boldsymbol\sigma) - (\boldsymbol\lambda\cdot\boldsymbol\sigma)(\mathbf a\cdot\boldsymbol\sigma) = 2i(\mathbf a\times\boldsymbol\lambda)\cdot\boldsymbol\sigma$, so the middle term is $it\cdot2i(\mathbf a\times\boldsymbol\lambda)\cdot\boldsymbol\sigma = 2t(\boldsymbol\lambda\times\mathbf a)\cdot\boldsymbol\sigma$.

    **Step 3.** Triple product: $(\boldsymbol\lambda\cdot\boldsymbol\sigma)(\mathbf a\cdot\boldsymbol\sigma) = \boldsymbol\lambda\cdot\mathbf a + i(\boldsymbol\lambda\times\mathbf a)\cdot\boldsymbol\sigma$; multiply on the right by $\boldsymbol\lambda\cdot\boldsymbol\sigma$: $(\boldsymbol\lambda\cdot\mathbf a)\boldsymbol\lambda\cdot\boldsymbol\sigma + i[(\boldsymbol\lambda\times\mathbf a)\cdot\boldsymbol\lambda + i((\boldsymbol\lambda\times\mathbf a)\times\boldsymbol\lambda)\cdot\boldsymbol\sigma]$. The scalar term vanishes; $(\boldsymbol\lambda\times\mathbf a)\times\boldsymbol\lambda = \lambda^2\mathbf a - (\boldsymbol\lambda\cdot\mathbf a)\boldsymbol\lambda$. Total: $[2(\boldsymbol\lambda\cdot\mathbf a)\boldsymbol\lambda - \lambda^2\mathbf a]\cdot\boldsymbol\sigma$.

    **Step 4.** Add the three pieces: the claimed identity. ✓

    **Step 5 (rotation).** Write $t = \rho\cos\phi$, $\lambda = \rho\sin\phi$, $\rho^2 = t^2+\lambda^2$. For $\mathbf a\parallel\hat{\boldsymbol\lambda}$ the result is $(t^2 - \lambda^2 + 2\lambda^2)\mathbf a = \rho^2\mathbf a$. For $\mathbf a\perp\hat{\boldsymbol\lambda}$ it is $\rho^2[\cos2\phi\,\mathbf a + \sin2\phi\,\hat{\boldsymbol\lambda}\times\mathbf a]$, a rotation by $2\phi$. Hence

    $$
    \boxed{T^\dagger(\mathbf a\cdot\boldsymbol\sigma)T = \rho^2\,(\mathcal R_{\hat{\boldsymbol\lambda}}(2\phi)\mathbf a)\cdot\boldsymbol\sigma,\qquad \phi = \arctan(\lambda/t)}
    $$

    **Check:** $T/\rho = e^{i\phi\hat{\boldsymbol\lambda}\cdot\boldsymbol\sigma}$ is an SU(2) matrix, and conjugation by an SU(2) element rotates $\boldsymbol\sigma$ by twice its angle — the double cover.

### Problem 7.8 — Moriya's rules on honeycomb and kagome  (difficulty: ★★☆)

For a single flat layer, determine which DM components are allowed on (a) nearest-neighbour honeycomb bonds, (b) second-neighbour honeycomb bonds, (c) nearest-neighbour kagome bonds. What changes when the layer is buckled?

??? success "Solution (line by line)"
    **Step 1 (a).** The midpoint of a honeycomb nearest-neighbour bond is an inversion centre of the flat layer (it exchanges the A and B sublattices). Rule 1: $\boxed{\mathbf D_{\rm NN} = 0}$.

    **Step 2 (b).** Second neighbours belong to the same sublattice; the midpoint is not an inversion centre (inversion maps the bond onto a bond of the other sublattice). The layer is a mirror plane containing the bond: rule 3 gives $\boxed{\mathbf D_{\rm NNN}\parallel\hat z}$, with opposite signs for the two sublattices and for clockwise/anticlockwise paths — the spin analogue of the Kane-Mele / Haldane term.

    **Step 3 (c).** Kagome bond midpoints are not inversion centres (inversion centres sit on the sites and at hexagon centres). The layer mirror (rule 3) gives $\mathbf D\parallel\hat z$; the perpendicular mirror through the midpoint (rule 2) requires $\mathbf D$ to lie in that plane, which contains $\hat z$: consistent. $\boxed{\mathbf D_{\rm kagome} = D_z\hat z}$, uniform when bonds are oriented anticlockwise in every triangle.

    **Step 4 (buckling).** Without the layer mirror rule 3 no longer applies; rule 2 still forces $\mathbf D$ into the perpendicular mirror plane, so an in-plane component $D_p$ perpendicular to the bond appears (herbertsmithite), while the honeycomb NN bond keeps $\mathbf D = 0$ only if inversion survives the buckling.

### Problem 7.9 — $D_z$ is a flux  (difficulty: ★★★)

Using Eq. (7.31), show that on an open chain the $D_z$ term can be removed by a site-dependent spin rotation about $z$, and that on a kagome triangle it cannot. Compute the gauge-invariant "flux" per triangle for herbertsmithite ($D_z = 0.08J$) and the energy scale it sets.

??? success "Solution (line by line)"
    **Step 1.** Eq. (7.31): the spin-flip amplitude on an oriented bond $i\to j$ is $\tfrac12\sqrt{J^2+D_z^2}\,e^{i\varphi}$, $\varphi = \arctan(D_z/J)$; $S^z_iS^z_j$ is unchanged, so the model is an XXZ model with $J_\perp = \sqrt{J^2+D_z^2}$, $J_z = J$, and a bond phase $\varphi$.

    **Step 2.** A rotation by $\theta_j$ about $z$ at site $j$ maps $S^+_j\to e^{i\theta_j}S^+_j$, hence $S^+_iS^-_j\to e^{i(\theta_i-\theta_j)}S^+_iS^-_j$. On a chain choose $\theta_j = \theta_{j-1} + \varphi$: every bond phase is cancelled. Only the XXZ anisotropy $J_\perp/J = \sqrt{1+(D_z/J)^2}$ remains — second order in $D_z$, as hidden SU(2) suggests.

    **Step 3.** On a triangle with all bonds oriented anticlockwise, the gauge transformation changes the phases by $\theta_i-\theta_j$, which sum to zero around the loop. The invariant is $\Phi_\triangle = 3\varphi$.

    **Step 4.** $\varphi = \arctan0.08 = 0.0798$ rad, so $\boxed{\Phi_\triangle\approx0.24\ \text{rad}}$ per triangle (the same in up and down triangles).

    **Step 5 (scale).** The energy gained by choosing a vector chirality is linear in $D_z$: classically $\tfrac{\sqrt3}{4}D_z\approx0.035J$ per site (Worked example 7.3). This competes with the tiny energy differences ($\lesssim0.01J$ per site on the clusters of the lab) between candidate spin-liquid and ordered states, which is why $D_z\approx0.08J$ is not negligible.

---

## Research project — Exact-cluster spin Hamiltonians for kagome Cu minerals: how far beyond $4t^2/U$?

!!! info "At a glance"
    **Question:** For the kagome Cu$^{2+}$ minerals (herbertsmithite, Zn-barlowite, kapellasite and related compounds), what are the complete low-energy spin Hamiltonians — $J_1$, further-neighbour $J_2$, $J_3$, $J_d$, the DM vectors ($D_z$, $D_p$), the symmetric anisotropy and three-spin terms — when they are computed *without* perturbative truncation from multi-orbital Wannier models, and where does each compound sit in the phase diagram of the resulting model?
    **Test beds:** kagome herbertsmithite ZnCu$_3$(OH)$_6$Cl$_2$ and kapellasite (2D kagome); the square-lattice La$_2$CuO$_4$ as a control where neutron data constrain $J$ and $K$; optionally 1T-TaS$_2$ (triangular) for ring exchange.
    **Methods:** DFT + Wannier90 (Cu $d_{x^2-y^2}$-like and ligand O/Cl $p$ orbitals, with spin-orbit coupling); cRPA or constrained-LDA estimates of $U_d$, $U_p$, $\Delta$ ([Chapter 16](ch16-ab-initio-downfolding.md)); exact diagonalisation of multi-site $d$-$p$ clusters and the des Cloizeaux projection Eq. (7.8); ED/DMRG of the resulting spin model ([Chapters 10](ch10-exact-diagonalisation.md), [12](ch12-dmrg-tensor-networks.md)).
    **Compute:** DFT/Wannier: workstation, tens to hundreds of core-hours. Cluster downfolding: laptop to workstation (two-to-four Cu clusters with bridging ligands stay below $10^6$ states if the ligand orbitals are restricted). Spin-model ED on 18-36 sites or DMRG cylinders: cluster, $10^3$-$10^4$ core-hours.
    **Target journals:** Phys. Rev. B for a careful methodological and materials study; Phys. Rev. Research or npj Quantum Materials if the derived Hamiltonian makes a sharp, testable prediction (for example that one compound lies on the ordered side of the DM-driven transition, or a specific ESR/neutron signature).

### Why it matters

Kagome Cu minerals are among the best spin-liquid candidates, but every interpretation of their data rests on an assumed spin Hamiltonian. Exchange constants are usually obtained by DFT total-energy mapping (which mixes in DFT+U artefacts and rarely gives DM vectors reliably) or by fitting susceptibility and ESR with a few parameters. The strong-coupling machinery of this chapter, applied to *ab initio* multi-orbital models, gives all couplings at once, including those that are hard to fit (DM components, symmetric anisotropy, three-spin and ring terms), each with a controlled error (the fit residual of Worked example 7.2).

### The open question

Precisely: when the full ligand-mediated, spin-orbit-coupled cluster problem is solved exactly, (i) how large are $D_z/J_1$, $D_p/J_1$ and the further-neighbour couplings for each compound, and how do they compare with ESR-derived values? (ii) Does the hidden-SU(2) compensation (Section 7.7.2) reduce the *effective* anisotropy below the naive Moriya estimate? (iii) On which side of the $D_z$-driven transition (Section 7.9.1) does each compound fall once all terms are included? Several DFT and model studies of herbertsmithite and kapellasite couplings exist; **search arXiv thoroughly (herbertsmithite exchange DFT, kagome Dzyaloshinskii-Moriya ab initio, barlowite exchange) before starting**, and define your contribution relative to them (the distinctive element here is exact-cluster, non-perturbative downfolding with error bars).

### Plan, step by step

1. **Control: La$_2$CuO$_4$.** Build a $d$-$p$ Wannier model (Cu $d_{x^2-y^2}$, O $p_\sigma$), estimate $U_d$, $U_p$, $\Delta$, downfold a Cu$_4$O$_4$ plaquette with Eq. (7.8) and fit $J_1$, $J_2$, $K$. *Checkpoint:* $J_1$ of order $0.1$-$0.15$ eV and a ring exchange that is a sizeable fraction of $J_1$; if $J_1$ is off by a factor of two, revisit $\Delta$ (the most sensitive parameter, Problem 7.6).
2. **Herbertsmithite, no SOC.** Wannier model for one kagome layer (Cu $d$ plus O $p$, and Cl $p$ if it contributes). Downfold a Cu$_3$ triangle with its bridging O, and a Cu$_4$ bow-tie. Fit $J_1$ and the further-neighbour couplings. *Checkpoint:* $J_1$ of order 15-20 meV; further neighbours at the few-percent level.
3. **Add spin-orbit coupling.** Repeat step 2 with SOC in the Wannier hoppings (spinor Wannier functions) and fit the 3×3 exchange tensor per bond: $J$, $\mathbf D$, $\Gamma$. *Checkpoint:* $\mathbf D$ obeys Moriya's rules (Problem 7.8); $D_z/J$ of order $0.05$-$0.1$. Verify the hidden-SU(2) structure on a single bond (Lab 07 part 5 is the template).
4. **Three-spin terms.** Fit the scalar chirality and the $\mathbf S_i\cdot(\mathbf S_j\times\mathbf S_k)$-type DM-generated terms on triangles; they must vanish without SOC and without field (Section 7.3.4).
5. **Repeat for kapellasite and Zn-barlowite**, highlighting how bond angles change the sign and size of $J_1$ (Goodenough-Kanamori, Section 7.6).
6. **Phase diagram placement.** For each compound, ED on 18-, 27- and 36-site clusters (extend Lab 07 part 6 with $D_p$ in the full $S^z$-non-conserving space for $\le24$ sites, and use DMRG beyond) to compute the vector chirality, spin gap and structure factor; compare the trend with $D_z/J$ from step 3.
7. **Experimental comparison.** Predict ESR linewidth trends (DM-dominated), high-temperature susceptibility (Curie-Weiss $\theta$ from the full Hamiltonian) and, where available, compare with inelastic neutron data.

### What makes it publishable

A table of complete, error-barred spin Hamiltonians for several kagome compounds from one consistent, non-perturbative method; a demonstration (control case) that the method reproduces La$_2$CuO$_4$ ring exchange; and a phase-diagram placement that either supports or challenges the spin-liquid interpretation for at least one compound. Figures: (1) $J$, $D_z$, $D_p$ versus Cu-O-Cu angle across compounds; (2) convergence of couplings with cluster size and with the fit residual; (3) comparison of exact-cluster versus fourth-order-formula couplings; (4) ED/DMRG order parameters versus the derived $D_z/J$ with each compound marked.

### Risks, controls and how to know you are wrong

* *Parameter sensitivity.* $J\propto t_{pd}^4/\Delta^2$ is extremely sensitive to $\Delta$. Control: report all couplings for a range of $\Delta$ and $U_d$ consistent with cRPA/spectroscopy; quote ratios ($D/J$, $J_2/J_1$), which are more robust.
* *Cluster size.* Couplings must converge as the cluster grows (triangle vs bow-tie vs hexagon). Control: compare the same coupling extracted from different clusters.
* *Double counting and screening.* DFT-based $U$ and $\Delta$ include screening that the cluster also generates. Control: follow Chapter 16's conventions; test with constrained-RPA values for the $d$-$p$ model specifically.
* *Disorder.* Real samples have Cu/Zn antisite disorder; your model is for the ideal crystal. State this; optionally estimate the coupling of an interlayer Cu to the kagome layer with the same method.
* *You are wrong if* the La$_2$CuO$_4$ control gives $J_1$ outside a factor of 1.5 of experiment, or Moriya's rules are violated by the fitted $\mathbf D$ (a sign or orientation bug).

### Starting point in this repository

`code/labs/ch07_strong_coupling.py`: part 3 (`des Cloizeaux` projection and operator fit on a plaquette), part 5 (spin-dependent hopping and the 3×3 exchange-tensor fit) and part 7 (`cac_cluster`, the $d$-$p$-$d$ cluster) are the three ingredients. Generalise `cac_cluster` to take arbitrary hopping matrices from a Wannier90 `_hr.dat` file (restricted to the cluster's orbitals), keep the full Fock space with a fixed particle number, and reuse the fitting code of part 5 for each bond. Part 6 (`kagome_oriented_bonds`, `xxz_dm`) is the starting point for the spin-model ED.

---

## Further reading

* P. W. Anderson, *Phys. Rev.* **79**, 350 (1950); *Phys. Rev.* **115**, 2 (1959) — superexchange and kinetic exchange.
* J. Kanamori, *J. Phys. Chem. Solids* **10**, 87 (1959); J. B. Goodenough, *Magnetism and the Chemical Bond* (Interscience, 1963) — the Goodenough-Kanamori rules.
* J. R. Schrieffer and P. A. Wolff, *Phys. Rev.* **149**, 491 (1966); S. Bravyi, D. P. DiVincenzo and D. Loss, *Ann. Phys.* **326**, 2793 (2011) — the canonical transformation and its rigorous formulation.
* J. des Cloizeaux, *Nucl. Phys.* **20**, 321 (1960) — the effective Hamiltonian of Eq. (7.8).
* M. Takahashi, *J. Phys. C* **10**, 1289 (1977); A. H. MacDonald, S. M. Girvin and D. Yoshioka, *Phys. Rev. B* **37**, 9753 (1988) — the $t/U$ expansion to fourth order and ring exchange.
* K. A. Chao, J. Spałek and A. M. Oleś, *J. Phys. C* **10**, L271 (1977) — the $t$-$J$ model with three-site terms.
* F. C. Zhang and T. M. Rice, *Phys. Rev. B* **37**, 3759 (1988) — from the $d$-$p$ model to an effective one-band model for the cuprates.
* R. Coldea *et al.*, *Phys. Rev. Lett.* **86**, 5377 (2001) — spin waves and ring exchange in La$_2$CuO$_4$.
* O. I. Motrunich, *Phys. Rev. B* **72**, 045105 (2005); S.-S. Lee and P. A. Lee, *Phys. Rev. Lett.* **95**, 036403 (2005); H.-Y. Yang, A. M. Läuchli, F. Mila and K. P. Schmidt, *Phys. Rev. Lett.* **105**, 267204 (2010) — ring exchange and spin liquids on the triangular lattice.
* I. Dzyaloshinsky, *J. Phys. Chem. Solids* **4**, 241 (1958); T. Moriya, *Phys. Rev.* **120**, 91 (1960) — antisymmetric exchange.
* L. Shekhtman, O. Entin-Wohlman and A. Aharony, *Phys. Rev. Lett.* **69**, 836 (1992) — hidden symmetry of Moriya's exchange.
* A. Kitaev, *Ann. Phys.* **321**, 2 (2006); G. Jackeli and G. Khaliullin, *Phys. Rev. Lett.* **102**, 017205 (2009); J. Chaloupka, G. Jackeli and G. Khaliullin, *Phys. Rev. Lett.* **105**, 027204 (2010); J. G. Rau, E. K.-H. Lee and H.-Y. Kee, *Phys. Rev. Lett.* **112**, 077204 (2014); S. M. Winter *et al.*, *J. Phys.: Condens. Matter* **29**, 493002 (2017) — Kitaev materials.
* M. P. Shores, E. A. Nytko, B. M. Bartlett and D. G. Nocera, *J. Am. Chem. Soc.* **127**, 13462 (2005); J. S. Helton *et al.*, *Phys. Rev. Lett.* **98**, 107204 (2007); A. Zorko *et al.*, *Phys. Rev. Lett.* **101**, 026405 (2008); T.-H. Han *et al.*, *Nature* **492**, 406 (2012); M. R. Norman, *Rev. Mod. Phys.* **88**, 041002 (2016) — herbertsmithite.
* M. Elhajal, B. Canals and C. Lacroix, *Phys. Rev. B* **66**, 014422 (2002); O. Cépas, C. M. Fong, P. W. Leung and C. Lhuillier, *Phys. Rev. B* **78**, 140405(R) (2008) — DM interactions on the kagome lattice.
* A. Auerbach, *Interacting Electrons and Quantum Magnetism* (Springer, 1994); P. Fazekas, *Lecture Notes on Electron Correlation and Magnetism* (World Scientific, 1999); D. I. Khomskii, *Transition Metal Compounds* (Cambridge, 2014) — textbook treatments of everything in this chapter.
