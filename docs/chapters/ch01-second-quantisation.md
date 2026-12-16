# Chapter 01 — Second quantisation and many-body Hilbert spaces

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch01-second-quantisation/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch01-second-quantisation/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Build Fock space for bosons and fermions and derive the (anti)commutation relations from the action of the operators on occupation-number states.
    - Write any one- or two-body operator in second-quantised form, with the derivation, and change single-particle basis (plane waves, Bloch, Wannier) without losing a sign.
    - Fix a fermion ordering, represent fermions as explicit matrices with the Jordan-Wigner construction and check the anticommutation relations numerically.
    - State and use Wick's theorem for Slater determinants and derive the Hartree-Fock energy of any Slater determinant.
    - Build spin operators from fermions, perform particle-hole transformations, and see why the kagome lattice (non-bipartite) behaves differently from the square lattice.
    - Write the Hubbard and extended Hubbard Hamiltonians from a Wannier basis and estimate the Hilbert-space dimension of 12-, 18-, 27- and 36-site kagome clusters, which is why Part III of the course exists.

**Prerequisites:** first-quantised quantum mechanics, linear algebra · **Lab:** `code/labs/ch01_second_quantisation.py` · **Test beds:** Hubbard dimer, 6-site ring, 12-site kagome cluster

Throughout the course $\hbar = k_B = 1$. Fermion operators are written $c$, boson operators $b$. Spin is $\sigma \in \{\uparrow,\downarrow\}$ and $\bar\sigma$ is the opposite spin.

## 1.1 Why second quantisation

In first quantisation an $N$-electron state is an antisymmetric function $\Psi(x_1,\dots,x_N)$ with $x = (\mathbf r, \sigma)$. With a single-particle basis $\{\phi_\alpha\}$ the natural antisymmetric states are Slater determinants,

$$
\Phi_{\alpha_1\dots\alpha_N}(x_1,\dots,x_N) = \frac{1}{\sqrt{N!}}\det\big[\phi_{\alpha_i}(x_j)\big]_{i,j=1}^{N}.
\tag{1.1}
$$

This is correct but clumsy: the particle number is fixed (while photoemission and the grand-canonical ensemble change it), two-body matrix elements are sums over $N!^2$ permutations, and indistinguishability is imposed by hand. Second quantisation removes all three problems. It works in **Fock space**, the direct sum of all $N$-particle spaces,

$$
\mathcal F = \bigoplus_{N=0}^{\infty} \mathcal H_N^{(\pm)},
\tag{1.2}
$$

where $\mathcal H_N^{(+)}$ ($\mathcal H_N^{(-)}$) is the symmetric (antisymmetric) subspace of the $N$-fold tensor product. The exchange symmetry is moved into the algebra of creation and annihilation operators, and every Hamiltonian becomes a polynomial in these operators.

## 1.2 Bosons: occupation numbers and commutators

Choose an orthonormal single-particle basis $\{\phi_\alpha\}$. A symmetric $N$-boson state is fully specified by how many bosons occupy each orbital. Write it as $\vert n_1, n_2, \dots\rangle$ with $\sum_\alpha n_\alpha = N$. Define the annihilation operator of mode $\alpha$ by

$$
b_\alpha \vert \dots, n_\alpha, \dots\rangle = \sqrt{n_\alpha}\,\vert \dots, n_\alpha - 1, \dots\rangle .
\tag{1.3}
$$

Its adjoint follows from $\langle n'\vert b^\dagger_\alpha \vert n\rangle = \langle n\vert b_\alpha\vert n'\rangle^*$, which is non-zero only for $n' = n+1$ and equals $\sqrt{n+1}$:

$$
b^\dagger_\alpha \vert \dots, n_\alpha, \dots\rangle = \sqrt{n_\alpha+1}\,\vert \dots, n_\alpha + 1, \dots\rangle .
$$

Now compute the commutator on a basis state, dropping the other modes:

$$
\begin{aligned}
b_\alpha b_\alpha^\dagger \vert n\rangle &= \sqrt{n+1}\, b_\alpha \vert n+1\rangle = (n+1)\vert n\rangle,\\
b_\alpha^\dagger b_\alpha \vert n\rangle &= \sqrt{n}\, b^\dagger_\alpha \vert n-1\rangle = n\vert n\rangle,\\
[b_\alpha, b^\dagger_\alpha]\vert n\rangle &= \vert n\rangle .
\end{aligned}
$$

Operators of different modes act on different factors and commute, so

$$
[b_\alpha, b^\dagger_\beta] = \delta_{\alpha\beta},\qquad [b_\alpha, b_\beta] = [b^\dagger_\alpha, b^\dagger_\beta] = 0,
\tag{1.4}
$$

and $\hat n_\alpha = b^\dagger_\alpha b_\alpha$ counts bosons in mode $\alpha$. Every state is generated from the vacuum,

$$
\vert n_1, n_2,\dots\rangle = \prod_\alpha \frac{(b^\dagger_\alpha)^{n_\alpha}}{\sqrt{n_\alpha!}}\,\vert 0\rangle ,
$$

and since the $b^\dagger$ commute, the order of the product is irrelevant: symmetry under exchange is automatic.

!!! warning "Common mistake: truncated bosons"
    On a computer the boson occupation must be cut at some $n_{\max}$. The truncated matrices cannot satisfy Eq. (1.4): taking the trace of $[b,b^\dagger]$ gives $0$ for any finite matrices, while the trace of the identity is $n_{\max}+1$. The lab finds $\mathrm{diag}\,[b,b^\dagger] = (1,1,1,1,1,1,-6)$ for $n_{\max}=6$: the error sits entirely in the last level, which is why phonon or Holstein calculations must check convergence in $n_{\max}$.

## 1.3 Fermions: anticommutators and the ordering convention

For fermions each orbital is either empty or full, $n_\alpha \in \{0,1\}$. A basis state needs one extra piece of information that bosons did not: an **ordering** of the orbitals. Number the modes $0, 1, \dots, M-1$ and define

$$
\vert n_0 n_1 \dots n_{M-1}\rangle = (c^\dagger_0)^{n_0}(c^\dagger_1)^{n_1}\cdots(c^\dagger_{M-1})^{n_{M-1}}\vert 0\rangle .
\tag{1.5}
$$

The fermionic operators obey the canonical anticommutation relations (CAR)

$$
\{c_\alpha, c^\dagger_\beta\} = \delta_{\alpha\beta},\qquad \{c_\alpha, c_\beta\} = \{c^\dagger_\alpha, c^\dagger_\beta\} = 0 .
\tag{1.6}
$$

The second relation with $\alpha=\beta$ gives $(c^\dagger_\alpha)^2 = 0$: Pauli exclusion is built into the algebra. Exchanging two creation operators gives a minus sign, $c^\dagger_\alpha c^\dagger_\beta = -c^\dagger_\beta c^\dagger_\alpha$, which is the antisymmetry of Eq. (1.1).

**Action on a basis state.** To apply $c^\dagger_m$ to the state (1.5) we must move it to its slot. It anticommutes past each $c^\dagger_l$ with $l<m$ that is present. Each passage gives a factor $-1$, so

$$
c^\dagger_m \vert \dots n_m \dots\rangle = (1 - n_m)\,(-1)^{\sum_{l<m} n_l}\,\vert \dots 1_m \dots\rangle,\qquad
c_m \vert \dots n_m \dots\rangle = n_m\,(-1)^{\sum_{l<m} n_l}\,\vert \dots 0_m \dots\rangle .
\tag{1.7}
$$

This is precisely the convention of `scslib.fock`: a Fock state is a Python integer whose bit $m$ is $n_m$, and `fsign(s, m)` returns $(-1)^{\text{number of occupied modes below } m}$. For spinful fermions on $N$ sites the course uses

$$
(i,\uparrow) \mapsto \text{mode } i,\qquad (i,\downarrow)\mapsto \text{mode } N+i .
$$

!!! note "Why the ordering does not matter physically"
    Another ordering only changes the sign of some basis states (a diagonal unitary), so all eigenvalues and expectation values are unchanged. What matters is using **one** ordering consistently for all operators; mixing two is the most common source of wrong fermionic signs.

### 1.3.1 The Jordan-Wigner representation

Equation (1.7) can be written as a tensor product of $2\times 2$ matrices. On one mode, in the basis $(\vert 0\rangle, \vert 1\rangle)$, define

$$
a = \begin{pmatrix} 0 & 1\\ 0 & 0\end{pmatrix},\qquad
Z = \begin{pmatrix} 1 & 0\\ 0 & -1\end{pmatrix} = (-1)^{n} = 1 - 2n .
$$

Then the Jordan-Wigner representation [Jordan and Wigner (1928)] is

$$
c_m = Z_0 Z_1 \cdots Z_{m-1}\, a_m ,
\tag{1.8}
$$

where $Z_l$ and $a_m$ act on modes $l$ and $m$ and the identity on all other modes. The string of $Z$'s produces exactly the sign $(-1)^{\sum_{l<m}n_l}$ of Eq. (1.7).

**Proof of the CAR.** On a single mode one checks directly $\{a, a^\dagger\} = 1$, $a^2 = 0$, and

$$
Z a = a,\qquad aZ = -a \quad\Rightarrow\quad \{Z, a\} = 0 ,
$$

because $a$ maps $\vert 1\rangle$ to $\vert 0\rangle$, so $Za\vert 1\rangle = \vert 0\rangle$ while $aZ\vert 1\rangle = -\vert 0\rangle$. Write $S_m = Z_0\cdots Z_{m-1}$, with $S_m^2 = 1$.

*Same mode:* $c_m c_m^\dagger + c_m^\dagger c_m = S_m a_m a_m^\dagger S_m + a_m^\dagger S_m S_m a_m = a_m a_m^\dagger + a^\dagger_m a_m = 1$, since $S_m$ acts on other modes and commutes with $a_m$.

*Different modes, $i<j$:* write $S_j = S_i Z_i P$ with $P = Z_{i+1}\cdots Z_{j-1}$. Then

$$
\begin{aligned}
c_i c_j^\dagger &= S_i a_i\, a_j^\dagger S_j = S_i a_i a_j^\dagger S_i Z_i P = a_i Z_i\, P a_j^\dagger ,\\
c_j^\dagger c_i &= a_j^\dagger S_j\, S_i a_i = a_j^\dagger S_i Z_i P S_i a_i = Z_i a_i\, P a_j^\dagger ,
\end{aligned}
$$

where in each line we used that $S_i$ commutes with everything on modes $\geq i$ and squares to one, and that operators on different modes commute. Adding the two lines,

$$
\{c_i, c_j^\dagger\} = \{a_i, Z_i\}\,P a_j^\dagger = 0 .
$$

The same steps give $\{c_i,c_j\} = 0$. The lab builds these $2^M\times 2^M$ matrices for $M = 8$ and finds the CAR satisfied with a maximum error of exactly $0$, and every matrix element equal to scslib's `fsign`.

!!! tip "Jordan-Wigner in one and two dimensions"
    In a chain ordered along the chain, nearest-neighbour hopping has an empty string and maps onto local spin operators (Quiz Q10). On a 2D lattice (kagome) any ordering is a snake and some bonds carry long strings: still exact, just non-local. ED codes never build the string; they count bits with `popcount`, which is Eq. (1.7).

## 1.4 One-body operators

A one-body operator in first quantisation is $F = \sum_{n=1}^{N} f(x_n)$, for example the kinetic energy plus a lattice potential. We now show that, on all of Fock space,

$$
\hat F = \sum_{\alpha\beta} \langle \alpha\vert f\vert\beta\rangle\, c^\dagger_\alpha c_\beta ,
\tag{1.9}
$$

with $\langle\alpha\vert f\vert\beta\rangle = \int dx\,\phi_\alpha^*(x) f(x)\phi_\beta(x)$ (for fermions; the bosonic proof is identical with all signs $+$).

**Step 1: action of $F$ on a determinant.** Insert $f\vert\beta\rangle = \sum_\alpha \vert\alpha\rangle\langle\alpha\vert f\vert\beta\rangle$ into each factor of the determinant built from occupied orbitals $\beta_1,\dots,\beta_N$. Because $F$ is symmetric under permutations of particles, it acts on the antisymmetrised product row by row:

$$
F\,\Phi_{\beta_1\dots\beta_N} = \sum_{k=1}^{N}\sum_\alpha \langle\alpha\vert f\vert\beta_k\rangle\, \Phi_{\beta_1\dots\beta_{k-1}\,\alpha\,\beta_{k+1}\dots\beta_N},
$$

that is, $F$ replaces one occupied orbital $\beta_k$ by $\alpha$ **in the same position** of the determinant, in all possible ways.

**Step 2: action of $c^\dagger_\alpha c_\beta$ on the same state.** In second quantisation the determinant is $c^\dagger_{\beta_1}\cdots c^\dagger_{\beta_N}\vert 0\rangle$. Using $c_\beta c^\dagger_{\beta_k} = \delta_{\beta\beta_k} - c^\dagger_{\beta_k}c_\beta$ repeatedly, move $c_\beta$ to the right until it hits the vacuum ($c_\beta\vert 0\rangle = 0$):

$$
c_\beta\, c^\dagger_{\beta_1}\cdots c^\dagger_{\beta_N}\vert 0\rangle = \sum_{k=1}^{N} (-1)^{k-1}\delta_{\beta\beta_k}\, c^\dagger_{\beta_1}\cdots \widehat{c^\dagger_{\beta_k}}\cdots c^\dagger_{\beta_N}\vert 0\rangle ,
$$

where the hat means "omitted". Now apply $c^\dagger_\alpha$ on the left and move it back to position $k$: it passes $k-1$ operators, giving another $(-1)^{k-1}$. The two signs cancel:

$$
c^\dagger_\alpha c_\beta\, c^\dagger_{\beta_1}\cdots c^\dagger_{\beta_N}\vert 0\rangle = \sum_{k} \delta_{\beta\beta_k}\, c^\dagger_{\beta_1}\cdots c^\dagger_{\alpha}{}_{(\text{slot }k)}\cdots c^\dagger_{\beta_N}\vert 0\rangle .
$$

**Step 3: compare.** Multiplying by $\langle\alpha\vert f\vert\beta\rangle$ and summing over $\alpha,\beta$ reproduces Step 1 term by term. Since the determinants span every $\mathcal H_N$ and the right-hand side of Eq. (1.9) conserves $N$, Eq. (1.9) holds on all of $\mathcal F$. $\square$

Two special cases are used constantly. The number operator ($f=1$) is $\hat N = \sum_\alpha c^\dagger_\alpha c_\alpha$, and a tight-binding Hamiltonian in an orthonormal orbital basis is

$$
\hat H_0 = \sum_{ij\sigma} T_{ij}\, c^\dagger_{i\sigma}c_{j\sigma},\qquad T_{ij} = -t_{ij}\ (i\neq j),
\tag{1.10}
$$

with hopping amplitudes $t_{ij}>0$ for the sign convention $H = -t\sum c^\dagger c$ used by scslib.

## 1.5 Two-body operators

A pair interaction is $V = \tfrac12\sum_{n\neq m} v(x_n, x_m)$. The cleanest derivation goes through the density.

**Step 1: write $V$ through the density.** With $\rho(x) = \sum_n \delta(x - x_n)$,

$$
\sum_{n\neq m} v(x_n,x_m) = \int dx\,dy\, v(x,y)\,\big[\rho(x)\rho(y) - \delta(x-y)\rho(x)\big],
$$

because $\rho(x)\rho(y)$ contains the unwanted diagonal terms $n = m$, which the second term removes.

**Step 2: second-quantise the density.** $\rho(x)$ is a one-body operator, so by Eq. (1.9) $\hat\rho(x) = \psi^\dagger(x)\psi(x)$ with the **field operator** $\psi(x) = \sum_\alpha\phi_\alpha(x)c_\alpha$ (Section 1.6).

**Step 3: normal order.** Using $\psi(x)\psi^\dagger(y) = \delta(x-y) - \psi^\dagger(y)\psi(x)$,

$$
\begin{aligned}
\psi^\dagger(x)\psi(x)\psi^\dagger(y)\psi(y) &= \delta(x-y)\,\psi^\dagger(x)\psi(y) - \psi^\dagger(x)\psi^\dagger(y)\psi(x)\psi(y)\\
&= \delta(x-y)\,\psi^\dagger(x)\psi(x) + \psi^\dagger(x)\psi^\dagger(y)\psi(y)\psi(x).
\end{aligned}
$$

The first term cancels the self-interaction term of Step 1 exactly. Therefore

$$
\hat V = \frac12\int dx\,dy\; v(x,y)\,\psi^\dagger(x)\psi^\dagger(y)\psi(y)\psi(x).
\tag{1.11}
$$

**Step 4: expand in the orbital basis.** Inserting $\psi(x) = \sum_\alpha \phi_\alpha(x) c_\alpha$:

$$
\hat V = \frac12\sum_{\alpha\beta\gamma\delta} V_{\alpha\beta\gamma\delta}\; c^\dagger_\alpha c^\dagger_\beta c_\delta c_\gamma,\qquad
V_{\alpha\beta\gamma\delta} = \int dx\,dy\;\phi^*_\alpha(x)\phi^*_\beta(y)\,v(x,y)\,\phi_\gamma(x)\phi_\delta(y).
\tag{1.12}
$$

Note the order $c_\delta c_\gamma$: the operator that annihilates the particle at $y$ stands to the left. Getting this order wrong flips the sign of all exchange terms.

!!! example "Kagome check: what the indices mean in a Wannier basis"
    In a basis of Wannier orbitals $w_{i\sigma}(\mathbf r)$ (one per kagome site, for example the V $d$ orbital that forms the van Hove bands of CsV$_3$Sb$_5$), $V_{ii\,ii}$ with opposite spins is the Hubbard $U$, $V_{ij\,ij}$ with $i,j$ nearest neighbours is the inter-site repulsion $V$, $V_{ij\,ji}$ is the direct exchange $J$ and $V_{ii\,jj}$ is pair hopping. Chapter 16 computes these numbers from first principles (cRPA); here we only need the structure.

## 1.6 Field operators and changes of basis

The field operator $\psi(x) = \sum_\alpha\phi_\alpha(x)c_\alpha$ annihilates a particle at $x$. From the CAR and completeness $\sum_\alpha \phi_\alpha(x)\phi^*_\alpha(y) = \delta(x-y)$,

$$
\{\psi(x),\psi^\dagger(y)\} = \sum_{\alpha\beta}\phi_\alpha(x)\phi^*_\beta(y)\{c_\alpha,c^\dagger_\beta\} = \sum_\alpha\phi_\alpha(x)\phi^*_\alpha(y) = \delta(x-y).
\tag{1.13}
$$

The field operator does not depend on the basis. This gives the transformation rule between two orthonormal bases $\{\phi_\alpha\}$ and $\{\chi_a\}$: equate $\sum_\alpha\phi_\alpha c_\alpha = \sum_a \chi_a d_a$ and project on $\chi_a^*$,

$$
d_a = \sum_\alpha \langle \chi_a\vert\phi_\alpha\rangle\, c_\alpha \equiv \sum_\alpha U^*_{\alpha a} c_\alpha,\qquad d^\dagger_a = \sum_\alpha U_{\alpha a}c^\dagger_\alpha,\qquad U_{\alpha a} = \langle\phi_\alpha\vert\chi_a\rangle .
\tag{1.14}
$$

Because $U$ is unitary, $\{d_a, d_b^\dagger\} = \sum_\alpha U^*_{\alpha a}U_{\alpha b} = \delta_{ab}$: unitary changes of single-particle basis preserve the CAR. A one-body operator transforms as a matrix, $f \to U^\dagger f U$.

### 1.6.1 Bloch and Wannier operators

On a lattice with Bravais vectors $\mathbf R$, sublattice positions $\mathbf r_a$ and $N_c$ unit cells, define

$$
c_{\mathbf R a} = \frac{1}{\sqrt{N_c}}\sum_{\mathbf k} e^{i\mathbf k\cdot(\mathbf R + \mathbf r_a)}\, c_{\mathbf k a},\qquad
c_{\mathbf k a} = \frac{1}{\sqrt{N_c}}\sum_{\mathbf R} e^{-i\mathbf k\cdot(\mathbf R + \mathbf r_a)}\, c_{\mathbf R a}.
\tag{1.15}
$$

This is the **atomic gauge** (the phase uses the actual site position), which scslib uses. Insert Eq. (1.15) into a translation-invariant hopping $\sum T_{\mathbf R a,\mathbf R' b}c^\dagger_{\mathbf R a}c_{\mathbf R' b}$ with $T$ depending only on $\mathbf R' - \mathbf R$:

$$
\begin{aligned}
\hat H_0 &= \frac{1}{N_c}\sum_{\mathbf k\mathbf k'}\sum_{ab}\sum_{\mathbf R\mathbf R'} T_{\mathbf R a,\mathbf R' b}\; e^{-i\mathbf k\cdot(\mathbf R+\mathbf r_a)}e^{i\mathbf k'\cdot(\mathbf R' + \mathbf r_b)}\, c^\dagger_{\mathbf k a}c_{\mathbf k' b}\\
&= \sum_{\mathbf k}\sum_{ab} H_{ab}(\mathbf k)\,c^\dagger_{\mathbf k a}c_{\mathbf k b},\qquad
H_{ab}(\mathbf k) = \sum_{\mathbf R'} T_{\mathbf 0 a,\mathbf R' b}\; e^{i\mathbf k\cdot(\mathbf R' + \mathbf r_b - \mathbf r_a)} ,
\end{aligned}
\tag{1.16}
$$

where the sum over $\mathbf R$ at fixed $\boldsymbol\Delta = \mathbf R'-\mathbf R$ produced $N_c\delta_{\mathbf k\mathbf k'}$. With $T = -t$ on each bond this is exactly `Lattice.hk`. The other choice (the **periodic gauge**, $e^{i\mathbf k\cdot\mathbf R}$ only) gives a Bloch Hamiltonian that differs by the diagonal unitary $\mathrm{diag}(e^{i\mathbf k\cdot\mathbf r_a})$. [Chapter 2](ch02-lattices-test-beds.md) explains which quantities care.

Diagonalising $H(\mathbf k)u_n(\mathbf k) = \varepsilon_n(\mathbf k)u_n(\mathbf k)$ defines band operators $\gamma_{\mathbf k n} = \sum_a u^*_{a n}(\mathbf k)\,c_{\mathbf k a}$, a special case of Eq. (1.14), and $\hat H_0 = \sum_{\mathbf k n}\varepsilon_n(\mathbf k)\gamma^\dagger_{\mathbf k n}\gamma_{\mathbf k n}$. Wannier operators are the inverse Fourier transform of band operators with a chosen gauge, $w_{\mathbf R n} = N_c^{-1/2}\sum_{\mathbf k}e^{-i\mathbf k\cdot\mathbf R}\sum_m U^{(\mathbf k)}_{mn}\gamma_{\mathbf k m}$. The gauge matrices $U^{(\mathbf k)}$ are what Wannier90 optimises.

## 1.7 Slater determinants and Wick's theorem

A **Slater determinant** in second quantisation is a product of creation operators of orthonormal orbitals,

$$
\vert\Phi\rangle = d^\dagger_1 d^\dagger_2\cdots d^\dagger_N\vert 0\rangle,\qquad d^\dagger_a = \sum_i \varphi_a(i)\,c^\dagger_i .
\tag{1.17}
$$

Its one-particle density matrix is

$$
\rho_{ij} \equiv \langle\Phi\vert c^\dagger_i c_j\vert\Phi\rangle = \sum_{a=1}^{N}\varphi^*_a(i)\varphi_a(j),
\tag{1.18}
$$

a projector: $\rho^2 = \rho$, $\mathrm{Tr}\,\rho = N$. (Proof: in the $d$ basis $\langle d^\dagger_a d_b\rangle = \delta_{ab}$ for $a\leq N$, zero otherwise; transform with Eq. (1.14).)

!!! note "Wick's theorem for Slater determinants"
    For a Slater determinant (and, by Gaudin's theorem, for any thermal state of a quadratic Hamiltonian) every expectation value of a product of creation and annihilation operators equals the sum over all complete pairings into contractions $\langle c^\dagger_i c_j\rangle$, each with the sign of the permutation that brings the paired operators next to each other. For four operators:

    $$
    \langle c^\dagger_i c^\dagger_j c_k c_l\rangle = \rho_{il}\rho_{jk} - \rho_{ik}\rho_{jl}.
    \tag{1.19}
    $$

**Proof sketch.** Both sides of Eq. (1.19) are multilinear in the four operators, so it is enough to prove it in the natural-orbital basis $\{d_a\}$ and transform back with Eq. (1.14). In that basis $\vert\Phi\rangle$ is a single occupation-number state with $n_a = 1$ for $a\leq N$ and $0$ otherwise, and $\rho = \mathrm{diag}(n_a)$. The expectation $\langle d^\dagger_a d^\dagger_b d_c d_d\rangle$ is non-zero only if the annihilated orbitals $\{c,d\}$ are occupied and the created ones $\{a,b\}$ refill exactly them, so $\{a,b\} = \{c,d\}$ with $a\neq b$. Two cases:

- $a = d$, $b = c$: $d^\dagger_a d^\dagger_b d_b d_a = \hat n_a\hat n_b$ (move $d_a$ two places to the left, no net sign), giving $n_a n_b$.
- $a = c$, $b = d$: $d^\dagger_a d^\dagger_b d_a d_b = -\hat n_a \hat n_b$ (one transposition), giving $-n_an_b$.

Hence $\langle d^\dagger_a d^\dagger_b d_c d_d\rangle = n_an_b(\delta_{ad}\delta_{bc} - \delta_{ac}\delta_{bd}) = \rho_{ad}\rho_{bc} - \rho_{ac}\rho_{bd}$, which is Eq. (1.19) in the $d$ basis. The $2n$-operator case follows by the same counting and is a Pfaffian of contractions. $\square$

The lab checks Eq. (1.19) for 60 random index sets in the $U=0$ ground state of the half-filled 6-site ring (a closed-shell Slater determinant) with maximum error $6.6\times 10^{-17}$, and then shows it **failing** in the interacting ground state at $U=4t$: the nearest-neighbour same-spin correlation $\langle n_{0\uparrow}n_{1\uparrow}\rangle$ is $0.1173$ exactly but $0.1803$ from Wick's formula with the exact $\rho$. The difference, $-0.0630$, is a *connected* correlation that no single Slater determinant can produce.

### 1.7.1 The Hartree-Fock energy of a Slater determinant

Take a general Hamiltonian $\hat H = \sum_{ij}h_{ij}c^\dagger_ic_j + \tfrac12\sum_{ijkl}V_{ijkl}c^\dagger_ic^\dagger_jc_lc_k$ (indices include spin). Apply Wick's theorem to $\langle c^\dagger_ic^\dagger_jc_lc_k\rangle$, which is Eq. (1.19) with $k\leftrightarrow l$ relabelled: $\rho_{ik}\rho_{jl} - \rho_{il}\rho_{jk}$. Then

$$
E_{\mathrm{HF}}[\rho] = \sum_{ij}h_{ij}\rho_{ij} + \frac12\sum_{ijkl}V_{ijkl}\big(\rho_{ik}\rho_{jl} - \rho_{il}\rho_{jk}\big),
\tag{1.20}
$$

the **Hartree** (direct) term minus the **Fock** (exchange) term. For the Hubbard interaction $U\sum_i n_{i\uparrow}n_{i\downarrow}$ (Section 1.10) and a determinant without spin mixing ($\langle c^\dagger_{i\uparrow}c_{i\downarrow}\rangle = 0$), the exchange term vanishes because it pairs opposite spins, and

$$
E_{\mathrm{HF}} = \sum_{ij\sigma}T_{ij}\rho^{\sigma}_{ij} + U\sum_i \rho^{\uparrow}_{ii}\rho^{\downarrow}_{ii}.
\tag{1.21}
$$

The lab evaluates $\langle\Phi\vert\hat H(U=4t)\vert\Phi\rangle$ for the $U=0$ Slater determinant of the half-filled ring by brute force in the $4^6$-dimensional Fock space and obtains $-2.000000$, identical to Eq. (1.21): $E_{\mathrm{kin}} = -8t$ plus $U\times 6\times\tfrac14 = 6t$. The exact ground-state energy is $-3.668706\,t$, below it, as the variational principle demands. [Chapter 9](ch09-mean-field.md) minimises Eq. (1.20) over all determinants.

## 1.8 Spin operators from fermions

The spin of the electron at site $i$ is the one-body operator $\mathbf S = \tfrac12\boldsymbol\sigma$ restricted to that site. By Eq. (1.9),

$$
\mathbf S_i = \frac12\sum_{ss'} c^\dagger_{is}\,\boldsymbol\sigma_{ss'}\,c_{is'},\qquad
S^+_i = c^\dagger_{i\uparrow}c_{i\downarrow},\quad S^-_i = c^\dagger_{i\downarrow}c_{i\uparrow},\quad S^z_i = \tfrac12(n_{i\uparrow}-n_{i\downarrow}).
\tag{1.22}
$$

**The su(2) algebra.** All commutators of bilinears follow from one identity, obtained by using the CAR twice:

$$
[c^\dagger_a c_b, c^\dagger_c c_d] = \delta_{bc}\,c^\dagger_a c_d - \delta_{ad}\,c^\dagger_c c_b .
\tag{1.23}
$$

(Write $c^\dagger_ac_bc^\dagger_cc_d = \delta_{bc}c^\dagger_ac_d - c^\dagger_ac^\dagger_cc_bc_d$ and $c^\dagger_cc_dc^\dagger_ac_b = \delta_{ad}c^\dagger_cc_b - c^\dagger_cc^\dagger_ac_dc_b$; the four-operator terms are equal because $c^\dagger_ac^\dagger_c c_bc_d = c^\dagger_cc^\dagger_ac_dc_b$ after two transpositions.) Then

$$
[S^+_i, S^-_i] = [c^\dagger_{i\uparrow}c_{i\downarrow}, c^\dagger_{i\downarrow}c_{i\uparrow}] = n_{i\uparrow} - n_{i\downarrow} = 2S^z_i,
$$

which is equivalent to $[S^x_i,S^y_i] = iS^z_i$ (checked numerically in the lab). Bilinears on different sites commute, so total spin $\mathbf S = \sum_i\mathbf S_i$ obeys the same algebra.

**The local moment.** A key quantity for magnetism is

$$
\langle\mathbf S_i^2\rangle = \tfrac34\big(\langle n_i\rangle - 2\langle n_{i\uparrow}n_{i\downarrow}\rangle\big),
\tag{1.24}
$$

derived as follows. $(S^z)^2 = \tfrac14(n_\uparrow - n_\downarrow)^2 = \tfrac14(n_\uparrow + n_\downarrow - 2n_\uparrow n_\downarrow)$ using $n^2 = n$. Next $S^+S^- = c^\dagger_\uparrow c_\downarrow c^\dagger_\downarrow c_\uparrow = n_\uparrow(1 - n_\downarrow)$ and $S^-S^+ = n_\downarrow(1-n_\uparrow)$, so $\tfrac12(S^+S^-+S^-S^+) = \tfrac12(n - 2n_\uparrow n_\downarrow)$. Adding, $\mathbf S^2 = (S^z)^2 + \tfrac12(S^+S^-+S^-S^+) = \tfrac34(n - 2n_\uparrow n_\downarrow)$. At half filling ($n=1$) the moment interpolates between $3/8$ for an uncorrelated metal (double occupancy $1/4$) and $3/4$ for a Mott insulator (no double occupancy). In the 6-site ring at $U=4t$ the lab finds $\langle\mathbf S_0^2\rangle = 0.5834$ and double occupancy $0.1111$, consistent with Eq. (1.24) to all printed digits.

The Hubbard Hamiltonian commutes with $\mathbf S^2_{\mathrm{tot}}$ (the lab finds $\Vert[H,\mathbf S^2]\Vert = 0$ exactly) because hopping is spin independent and $n_{i\uparrow}n_{i\downarrow}$ is a scalar. The half-filled ring ground state is a singlet, $\langle\mathbf S^2_{\mathrm{tot}}\rangle = 7\times 10^{-19}$ in the lab.

## 1.9 The particle-hole transformation

Define, for both spins,

$$
\tilde c_{i\sigma} = \eta_i\, c^\dagger_{i\sigma},\qquad \eta_i = \pm 1 .
\tag{1.25}
$$

This is a canonical transformation: $\{\tilde c_{i\sigma},\tilde c^\dagger_{j\sigma'}\} = \eta_i\eta_j\{c^\dagger_{i\sigma},c_{j\sigma'}\} = \delta_{ij}\delta_{\sigma\sigma'}$. It maps the empty state to the full one and $n_{i\sigma}\to 1 - n_{i\sigma}$.

**Hopping.** With $T$ real and symmetric,

$$
c^\dagger_i c_j \;\to\; \eta_i\eta_j\, c_i c^\dagger_j = -\eta_i\eta_j\, c^\dagger_j c_i\quad (i\neq j)\quad\Rightarrow\quad \sum_{ij}T_{ij}c^\dagger_ic_j \to \sum_{ij}(-\eta_i\eta_jT_{ij})\,c^\dagger_ic_j .
$$

If the lattice is **bipartite** (square, honeycomb, chain with even length, Lieb, cubic) choose $\eta = +1$ on sublattice A and $-1$ on B; every bond connects A to B, so $-\eta_i\eta_j T_{ij} = T_{ij}$ and the kinetic energy is invariant. On a **non-bipartite** lattice (triangular, kagome, fcc, pyrochlore) there is no such choice: an odd loop (a triangle) would need $\eta_i\eta_j = -1$ on all three bonds, impossible. Taking $\eta_i = 1$, the transformation maps $T\to -T$, i.e. $t\to -t$.

**Interaction.** $U n_{i\uparrow}n_{i\downarrow}\to U(1-n_{i\uparrow})(1-n_{i\downarrow}) = Un_{i\uparrow}n_{i\downarrow} - U n_i + U$. Summing over sites,

$$
\hat H(T) \;\to\; \hat H(\pm T) - U\hat N + UN .
$$

A state with $(N_\uparrow,N_\downarrow) = (a,b)$ maps to one with $(N-a, N-b)$, where $\hat N = 2N - a - b$. Therefore the spectra obey

$$
\mathrm{spec}\,H(T)\big\vert_{a,b} = \mathrm{spec}\,H(\pm T)\big\vert_{N-a,N-b} + U(a+b-N),
\tag{1.26}
$$

with $+T$ for bipartite lattices and $-T$ in general. The lab verifies Eq. (1.26) for the ring (sector $(2,1)$ versus $(4,5)$, ground-state energies $-4.274172$ on both sides) and for the 12-site kagome cluster with $-T$ (sector $(1,2)$ versus $(11,10)$, maximum difference $1.3\times 10^{-13}$), while the same identity with $+T$ fails by $3.56t$.

!!! example "Kagome check: the sign of $t$ is physics"
    With $H = -t\sum c^\dagger c$ and $t>0$ the kagome flat band is at the **top** of the spectrum ($E = +2t$), and the van Hove points at $M$ sit at $E = 0$ and $E = -2t$ ([Chapter 2](ch02-lattices-test-beds.md)). The particle-hole transformation maps electron filling $n$ (per unit cell, both spins) to $6 - n$ **and** $t\to -t$, which puts the flat band at the bottom. So "the kagome flat band is at the top" and "the flat band is at the bottom for holes" are the same statement. In real kagome metals the effective sign depends on the orbitals and the hybridisation paths involved, so always state which convention a model uses.

At half filling on a bipartite lattice, Eq. (1.26) says the spectrum is symmetric about $\mu = U/2$. Writing the interaction as $U\sum_i(n_{i\uparrow}-\tfrac12)(n_{i\downarrow}-\tfrac12)$ makes this manifest: it differs from $Un_{i\uparrow}n_{i\downarrow}$ by $-\tfrac U2 n_i + \tfrac U4$, i.e. by the chemical potential $\mu = U/2$ and a constant. A second transformation acting on one spin species only, $c_{i\downarrow}\to\eta_ic^\dagger_{i\downarrow}$, maps the repulsive Hubbard model on a bipartite lattice to the attractive one and exchanges spin and charge (pairing) sectors; it underlies Yang's $\eta$-pairing and is used in [Chapter 6](ch06-hubbard-model.md).

## 1.10 The Hubbard and extended Hubbard Hamiltonians

Start from the electronic Hamiltonian in a basis of orthonormal Wannier orbitals $w_{i}(\mathbf r)$ (one per site, spin $\sigma$), which by Eqs. (1.9) and (1.12) is

$$
\hat H = \sum_{ij\sigma}T_{ij}c^\dagger_{i\sigma}c_{j\sigma} + \frac12\sum_{ijkl}\sum_{\sigma\sigma'}V_{ijkl}\,c^\dagger_{i\sigma}c^\dagger_{j\sigma'}c_{l\sigma'}c_{k\sigma},
\tag{1.27}
$$

with $V_{ijkl} = \int d\mathbf r\,d\mathbf r'\,w_i^*(\mathbf r)w_j^*(\mathbf r')v(\mathbf r-\mathbf r')w_k(\mathbf r)w_l(\mathbf r')$ (screened, in practice). If the Wannier functions are well localised, the matrix elements fall off rapidly. Keep the largest ones:

- **On-site** $i=j=k=l$: $\tfrac12 V_{iiii}\sum_{\sigma\sigma'}c^\dagger_{i\sigma}c^\dagger_{i\sigma'}c_{i\sigma'}c_{i\sigma}$. For $\sigma=\sigma'$ the term vanishes ($c_{i\sigma}^2=0$). The two terms $\sigma\neq\sigma'$ are equal and give $U\,n_{i\uparrow}n_{i\downarrow}$ with $U = V_{iiii}$.
- **Density-density between neighbours** $k=i$, $l=j$, $i\neq j$: $\tfrac12\sum_{i\neq j}V_{ijij}\,n_in_j$ after normal ordering, i.e. $V\sum_{\langle ij\rangle}n_in_j$ with $V = V_{ijij}$ for nearest neighbours (each bond counted once).
- **Direct exchange** $V_{ijji}$, **pair hopping** $V_{iijj}$ and **bond-charge (correlated hopping)** $V_{iiij}$: usually an order of magnitude smaller for well-separated orbitals; they matter for multi-orbital physics (Hund's coupling, [Chapter 26](ch26-hunds-metals.md)).

Keeping $T$ and $U$ only gives the **Hubbard model** [Hubbard (1963)],

$$
\hat H = -\sum_{ij\sigma}t_{ij}\,c^\dagger_{i\sigma}c_{j\sigma} + U\sum_i n_{i\uparrow}n_{i\downarrow} - \mu\sum_i n_i ,
\tag{1.28}
$$

and adding $V$ gives the **extended Hubbard model**,

$$
\hat H_{\mathrm{ext}} = \hat H + V\sum_{\langle ij\rangle}n_in_j .
\tag{1.29}
$$

The extended model is not a luxury on kagome. Sublattice interference at the $p$-type van Hove filling suppresses the effect of on-site $U$ on the nesting-driven instabilities, so that $V$ decides between bond order, charge density waves and pairing [Kiesel, Platt and Thomale (2013); Wang et al. (2013)]. This is a recurring theme in Chapters [17](ch17-rpa-instabilities.md), [18](ch18-functional-rg.md) and [29](ch29-kagome-metals.md). For realistic magnitudes in a given compound use constrained-RPA results ([Chapter 16](ch16-ab-initio-downfolding.md)) rather than textbook numbers; for $3d$ transition-metal compounds bare-to-screened $U$ values of a few eV are typical.

!!! warning "Common mistake: double counting the bond sum"
    $\sum_{\langle ij\rangle}$ counts each bond once, $\sum_{i\neq j}$ twice. `cluster(...)["bonds"]` lists each bond once ($i<j$); the hopping matrix `T` is symmetric.

## 1.11 How big is the many-body Hilbert space?

For $N$ sites and one orbital per site, Fock space has $4^N$ states. The Hubbard Hamiltonian conserves $N_\uparrow$ and $N_\downarrow$ separately, so it is block diagonal with blocks of dimension

$$
D(N; N_\uparrow, N_\downarrow) = \binom{N}{N_\uparrow}\binom{N}{N_\downarrow}.
\tag{1.30}
$$

For a spin-1/2 Heisenberg model (the $U\to\infty$ limit at half filling, [Chapter 7](ch07-strong-coupling.md)) the dimension at $S^z_{\mathrm{tot}}=0$ is $\binom{N}{N/2}$. Stirling's formula gives $\binom{N}{N/2}\approx 2^N\sqrt{2/(\pi N)}$, so the half-filled Hubbard block grows like $4^N/N$. The lab prints:

| $N$ | $4^N$ | Hubbard $(\lfloor N/2\rfloor,\lfloor N/2\rfloor)$ | spin-1/2, $S^z=0$ | one real Hubbard vector |
|---|---|---|---|---|
| 12 | $1.68\times 10^{7}$ | $8.54\times 10^{5}$ | $924$ | 6.4 MiB |
| 18 | $6.87\times 10^{10}$ | $2.36\times 10^{9}$ | $4.86\times 10^{4}$ | 17.6 GiB |
| 27 | $1.80\times 10^{16}$ | $4.02\times 10^{14}$ | $2.01\times 10^{7}$ | $3.0\times 10^{6}$ GiB |
| 36 | $4.72\times 10^{21}$ | $8.24\times 10^{19}$ | $9.08\times 10^{9}$ | $6.1\times 10^{11}$ GiB |
| 48 | $7.92\times 10^{28}$ | $1.04\times 10^{27}$ | $3.22\times 10^{13}$ | $7.7\times 10^{18}$ GiB |

![Hilbert-space dimensions and the failure of Wick's theorem](../figures/ch01/hilbert_and_wick.png)

*Left: Hilbert-space dimension versus number of sites; red lines mark common kagome cluster sizes (12, 18, 27, 36). Right: double occupancy and the connected nearest-neighbour same-spin density correlation in the half-filled 6-site Hubbard ring.*

Symmetries (translations, point group, spin) reduce a block by a factor of order $10$-$10^3$ but do not change the exponential. The 36-site kagome Heisenberg cluster ($9\times 10^9$ states before symmetries) has been studied by exact diagonalisation, and Läuchli, Sudan and Moessner (2019) pushed the spin-1/2 kagome antiferromagnet to 48 sites using all lattice symmetries on supercomputers. For the **Hubbard** model, 18 kagome sites at half filling is already $2.4\times 10^9$ states before symmetries.

This exponential wall is the reason Part III exists. Every method in it is a controlled way to avoid storing the full vector: Lanczos stores a few vectors instead of a matrix ([Chapter 10](ch10-exact-diagonalisation.md)), quantum Monte Carlo samples ([Chapter 11](ch11-quantum-monte-carlo.md)), DMRG compresses low-entanglement states ([Chapter 12](ch12-dmrg-tensor-networks.md)), slave particles and DMFT replace the lattice by a solvable auxiliary problem ([Chapters 13](ch13-slave-particles.md) and [14](ch14-dmft.md)), and RPA/FRG resum selected diagrams ([Chapters 17](ch17-rpa-instabilities.md) and [18](ch18-functional-rg.md)).

## 1.12 Worked examples

### Worked example 1 — The Hubbard dimer at half filling

Two sites, $\hat H = -t\sum_\sigma(c^\dagger_{1\sigma}c_{2\sigma} + \mathrm{h.c.}) + U\sum_i n_{i\uparrow}n_{i\downarrow}$, $N_\uparrow = N_\downarrow = 1$. The block has dimension $\binom21^2 = 4$. Using the ordering $(1\uparrow, 2\uparrow, 1\downarrow, 2\downarrow)$ define

$$
\vert a\rangle = c^\dagger_{1\uparrow}c^\dagger_{1\downarrow}\vert 0\rangle,\quad
\vert b\rangle = c^\dagger_{2\uparrow}c^\dagger_{2\downarrow}\vert 0\rangle,\quad
\vert c\rangle = c^\dagger_{1\uparrow}c^\dagger_{2\downarrow}\vert 0\rangle,\quad
\vert d\rangle = c^\dagger_{2\uparrow}c^\dagger_{1\downarrow}\vert 0\rangle .
$$

**Step 1 (hopping matrix elements).** $c^\dagger_{2\downarrow}c_{1\downarrow}\vert a\rangle = c^\dagger_{2\downarrow}c_{1\downarrow}c^\dagger_{1\uparrow}c^\dagger_{1\downarrow}\vert 0\rangle = -c^\dagger_{2\downarrow}c^\dagger_{1\uparrow}c_{1\downarrow}c^\dagger_{1\downarrow}\vert 0\rangle = -c^\dagger_{2\downarrow}c^\dagger_{1\uparrow}\vert0\rangle = +c^\dagger_{1\uparrow}c^\dagger_{2\downarrow}\vert 0\rangle = \vert c\rangle$. Similarly $c^\dagger_{2\uparrow}c_{1\uparrow}\vert a\rangle = \vert d\rangle$. So $\hat H\vert a\rangle = U\vert a\rangle - t(\vert c\rangle + \vert d\rangle)$, and by the $1\leftrightarrow 2$ symmetry $\hat H\vert b\rangle = U\vert b\rangle - t(\vert c\rangle + \vert d\rangle)$.

**Step 2 (reduce by symmetry).** The combinations $\vert\pm\rangle = (\vert a\rangle\pm\vert b\rangle)/\sqrt2$ and $\vert s\rangle = (\vert c\rangle + \vert d\rangle)/\sqrt2$ give $\hat H\vert -\rangle = U\vert -\rangle$, $\hat H (\vert c\rangle - \vert d\rangle) = 0$ (this is the $S^z = 0$ member of the triplet), and in the $(\vert +\rangle,\vert s\rangle)$ block

$$
H = \begin{pmatrix} U & -2t\\ -2t & 0\end{pmatrix}\quad\Rightarrow\quad
E_\pm = \frac{U\pm\sqrt{U^2 + 16t^2}}{2}.
$$

**Step 3 (ground state).** $\boxed{E_0 = \tfrac12\big(U - \sqrt{U^2+16t^2}\big)}$, which is the value tested in `tests/test_scslib.py`. For $U\gg t$, $E_0\approx -4t^2/U$: the singlet gains the superexchange energy $J = 4t^2/U$ relative to the triplet at $E=0$, the first appearance of [Chapter 7](ch07-strong-coupling.md).

**Step 4 (double occupancy).** By Hellmann-Feynman, $\sum_i\langle n_{i\uparrow}n_{i\downarrow}\rangle = \partial E_0/\partial U = \tfrac12(1 - U/\sqrt{U^2+16t^2})$, which goes from $1/2$ (one quarter per site) at $U=0$ to $\approx 4t^2/U^2$ at large $U$.

### Worked example 2 — Counting the 12-site kagome cluster

The $2\times 2$ kagome torus has $N = 12$ sites and 24 nearest-neighbour bonds (coordination 4, $12\times4/2$). Its single-particle spectrum, printed by the lab, is $\{-4, -2^{(3)}, 0^{(3)}, 2^{(5)}\}$ in units of $t$: the four allowed momenta are $\Gamma$ and the three $M$ points, giving $-4, 2, 2$ at $\Gamma$ and $-2, 0, 2$ at each $M$. Five states at $+2t$ = four flat-band states plus the band touching at $\Gamma$ (Chapter 2 explains the "+1"). At $N_\uparrow = N_\downarrow = 2$ the lowest single-particle level is filled and one of the three degenerate $-2t$ levels is half filled per spin: the $U=0$ ground state is degenerate, a classic difficulty of small kagome clusters. The lab finds the $U=0$ energy $-12t = 2\times(-4-2)t$ and, at $U=4t$, $E_0 = -11.317915\,t$ in this 4356-dimensional sector.

## Lab 01 — Fermions as matrices, and the Hubbard model built twice

Run from the repository root:

```bash
python3 code/labs/ch01_second_quantisation.py
```

It runs in about 5 s and prints a `[PASS]` line for every physics check. What it does:

1. **Jordan-Wigner matrices (Section 1.3.1).** `jw_operators(M)` builds $c_0,\dots,c_{M-1}$ as sparse $2^M\times 2^M$ matrices with `np.kron`, putting mode 0 on the least significant bit so that the integer label of a basis state is $\sum_m n_m 2^m$, exactly as in `scslib.fock`. For $M=8$ it checks $\{c_i,c_j^\dagger\} = \delta_{ij}$ and $\{c_i,c_j\} = 0$ (maximum error $0.0$), compares 200 random matrix elements with `fock.fsign`, and confirms $c_0^\dagger c_1^\dagger\vert 0\rangle = -c_1^\dagger c_0^\dagger\vert 0\rangle$ (amplitudes $+1$ and $-1$ on $\vert\dots 011\rangle$). It also shows that a truncated boson has $\mathrm{diag}[b,b^\dagger] = (1,1,1,1,1,1,-6)$ for $n_{\max}=6$.
2. **Hubbard by hand (Section 1.10).** `hubbard_by_hand(T, U, V)` writes Eq. (1.28) (plus an optional $V$ term) as a sum of products of these matrices in the full $4^N$-dimensional Fock space, cuts out the $(N_\uparrow,N_\downarrow)$ block and compares it **element by element** with `fock.hubbard_hamiltonian`. For the 6-site ring the blocks $(3,3)$, $(2,3)$ and $(1,1)$ (dimensions 400, 300, 36) agree with maximum difference $0.0$. For the 12-site kagome cluster the full Fock space ($1.7\times 10^7$) is too large to build by hand, so the lab applies $\sum T_{ij}c^\dagger_ic_j + U\sum n_{i\uparrow}n_{i\downarrow}$ to a random vector using only single-operator matrix elements (`fock.apply_c`) and compares with scslib's $H\psi$: difference $3.6\times 10^{-15}$.
3. **Wick and Hartree-Fock (Section 1.7).** Checks Eq. (1.19) in the $U=0$ ring ground state (error $6.6\times10^{-17}$), shows its failure at $U=4t$, and verifies Eq. (1.21): $\langle\Phi\vert H(U=4t)\vert\Phi\rangle = -2.000000\,t$ against the exact $E_0 = -3.668706\,t$.
4. **Spin, particle-hole and dimensions (Sections 1.8, 1.9, 1.11)** as quoted in those sections.

The figure's right panel shows the ring's double occupancy falling from $1/4$ to $0.0261$ at $U=10t$, while the connected nearest-neighbour same-spin correlation grows to $-0.1331$.

The printed same-spin correlations at $U=4t$ (Section 1.7 quotes $j=1$) alternate in sign along the ring ($-0.063$, $+0.032$, $-0.039$ for $j = 1,2,3$): the precursor of antiferromagnetic correlations that grow with $U$.

!!! tip "Try this"
    1. Turn on the nearest-neighbour repulsion: call `hubbard_by_hand(T_ring, U=0, V=2.0)` and compare the ground-state charge correlations $\langle n_0 n_j\rangle$ with $V=0$. At large $V/t$ the half-filled ring should develop alternating charge order ($n = 2,0,2,0,\dots$ per site) when $V > U/2$ roughly; locate the crossover at $U = 4t$.
    2. Replace the ring by the 12-site kagome cluster in Section C and repeat the Wick test with $N_\uparrow=N_\downarrow=4$ (a closed shell, see Worked example 2 and Lab 03). Is the $U=0$ ground state unique? What happens for $N_\uparrow = N_\downarrow = 3$?
    3. Change the mode ordering to $(1\uparrow,1\downarrow,2\uparrow,2\downarrow,\dots)$ in `hubbard_by_hand` and convince yourself that the spectrum is unchanged while individual matrix elements change sign.

## Quiz

**Q1 (multiple answers).** Which statements follow directly from the CAR, Eq. (1.6)?

- **A.** $(c^\dagger_\alpha)^2 = 0$.
- **B.** $\hat n_\alpha = c^\dagger_\alpha c_\alpha$ has eigenvalues $0$ and $1$ only.
- **C.** $[\hat n_\alpha,\hat n_\beta] = 0$.
- **D.** $c^\dagger_\alpha c^\dagger_\beta\vert 0\rangle$ is symmetric under $\alpha\leftrightarrow\beta$.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: $\{c^\dagger_\alpha,c^\dagger_\alpha\} = 2(c^\dagger_\alpha)^2 = 0$.
    2. B: $\hat n^2 = c^\dagger c c^\dagger c = c^\dagger(1 - c^\dagger c)c = \hat n$, so eigenvalues satisfy $\lambda^2 = \lambda$.
    3. C: by Eq. (1.23) with $a=b=\alpha$, $c=d=\beta$: $[\hat n_\alpha,\hat n_\beta] = \delta_{\alpha\beta}(c^\dagger_\alpha c_\beta - c^\dagger_\beta c_\alpha) = 0$.
    4. D: it is antisymmetric, $c^\dagger_\alpha c^\dagger_\beta = -c^\dagger_\beta c^\dagger_\alpha$.

**Q2 (single answer).** With the ordering of Eq. (1.5) and three modes all occupied, $\vert 111\rangle = c^\dagger_0c^\dagger_1c^\dagger_2\vert 0\rangle$. What is $c_1\vert 111\rangle$?

- **A.** $+\vert 101\rangle$
- **B.** $-\vert 101\rangle$
- **C.** $0$
- **D.** $+\vert 011\rangle$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. By Eq. (1.7) the sign is $(-1)^{n_0} = -1$ because one occupied mode (mode 0) lies below mode 1.
    2. Directly: $c_1c^\dagger_0c^\dagger_1c^\dagger_2\vert0\rangle = -c^\dagger_0c_1c^\dagger_1c^\dagger_2\vert 0\rangle = -c^\dagger_0(1 - c^\dagger_1c_1)c^\dagger_2\vert0\rangle = -c^\dagger_0c^\dagger_2\vert 0\rangle = -\vert 101\rangle$.
    3. The mode removed is 1, so D (which empties mode 0) is wrong.

**Q3 (single answer).** In $\hat V = \tfrac12\sum V_{\alpha\beta\gamma\delta}c^\dagger_\alpha c^\dagger_\beta c_\delta c_\gamma$ with $V_{\alpha\beta\gamma\delta} = \int\phi^*_\alpha(x)\phi^*_\beta(y)v\,\phi_\gamma(x)\phi_\delta(y)$, which matrix element multiplies the **Hartree** (direct) energy in a Slater determinant with occupied orbitals $a,b$?

- **A.** $V_{abab}$
- **B.** $V_{abba}$
- **C.** $V_{aabb}$
- **D.** $V_{baab}$ only

??? success "Answer and line-by-line reasoning"
    **A.**

    1. In Eq. (1.20) the Hartree term is $V_{ijkl}\rho_{ik}\rho_{jl}$: the first creation index equals the first annihilation index of the integral ($\gamma = \alpha$), the second equals the second ($\delta = \beta$).
    2. In natural orbitals this gives $V_{abab} = \int\vert\phi_a(x)\vert^2v\vert\phi_b(y)\vert^2$, the classical Coulomb energy of two charge clouds.
    3. $V_{abba}$ is the exchange integral (B), which enters with a minus sign; C is pair hopping.

**Q4 (multiple answers).** Wick's theorem in the form "sum over pairwise contractions $\langle c^\dagger c\rangle$" holds exactly for:

- **A.** Any Slater determinant.
- **B.** The thermal state $e^{-\beta\hat H_0}/Z$ of any quadratic, number-conserving $\hat H_0$.
- **C.** The ground state of the Hubbard model at $U = 4t$.
- **D.** The Gutzwiller-projected Fermi sea.

??? success "Answer and line-by-line reasoning"
    **A and B.**

    1. A was proved in Section 1.7.
    2. B is Gaudin's finite-temperature Wick theorem; the thermal state of a quadratic Hamiltonian is Gaussian.
    3. C fails: the lab's connected correlation $-0.063$ is non-zero.
    4. D fails: projection removes double occupancy, a non-Gaussian constraint (the projected state has $\langle n_{i\uparrow}n_{i\downarrow}\rangle = 0 \neq \langle n_{i\uparrow}\rangle\langle n_{i\downarrow}\rangle$).

**Q5 (single answer).** For a paramagnetic, spin-unpolarised Slater determinant of the Hubbard model with uniform density $n$ per site (both spins), the Hartree-Fock interaction energy per site is

- **A.** $Un^2$
- **B.** $Un^2/4$
- **C.** $Un/2$
- **D.** $0$, because the Fock term cancels the Hartree term

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (1.21): $U\rho^\uparrow_{ii}\rho^\downarrow_{ii}$ with $\rho^\sigma_{ii} = n/2$.
    2. So $U(n/2)^2 = Un^2/4$. At half filling, $U/4$, which matches $6\times U/4 = 6t$ in the lab for $U = 4t$.
    3. The Fock term pairs equal spins and the Hubbard interaction acts only between opposite spins, so D is false.

**Q6 (single answer).** At half filling the local moment $\langle\mathbf S_i^2\rangle$ of the Hubbard model

- **A.** is $3/4$ for all $U$.
- **B.** goes from $3/8$ at $U = 0$ to $3/4$ at $U\to\infty$.
- **C.** goes from $0$ at $U=0$ to $3/4$ at $U\to\infty$.
- **D.** goes from $3/4$ at $U = 0$ to $3/8$ at $U\to\infty$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (1.24) with $n = 1$: $\tfrac34(1 - 2d)$.
    2. At $U = 0$ (uncorrelated, $d = 1/4$): $3/8$. As $U\to\infty$, $d\to 0$: $3/4$.
    3. The lab's $0.5834$ at $U = 4t$ lies between.

**Q7 (multiple answers).** On which lattices does the particle-hole transformation (1.25) leave the nearest-neighbour hopping invariant (with a suitable choice of $\eta_i$)?

- **A.** Square
- **B.** Honeycomb
- **C.** Kagome
- **D.** Lieb

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. The condition is bipartiteness: every bond connects A and B, so $\eta_i\eta_j = -1$ on every bond.
    2. Square, honeycomb and Lieb are bipartite (in the Lieb lattice the corner sites form one sublattice, the edge-centre sites the other).
    3. Kagome contains triangles (odd loops), so it is not bipartite; the transformation maps $t\to -t$, as verified in the lab.

**Q8 (single answer).** What is the dimension of the $(N_\uparrow,N_\downarrow) = (6,6)$ sector of the Hubbard model on an 18-site kagome cluster (two electrons per unit cell, the Dirac filling)?

- **A.** $\binom{18}{12}\approx 1.9\times10^4$
- **B.** $\binom{18}{6}^2\approx 3.4\times 10^8$
- **C.** $\binom{36}{12}\approx 1.3\times 10^9$
- **D.** $4^{18}\approx 6.9\times 10^{10}$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (1.30): $\binom{18}{6}\binom{18}{6}$.
    2. $\binom{18}{6} = 18564$, and $18564^2 = 344\,622\,096\approx 3.4\times 10^8$.
    3. C counts states with 12 electrons and no fixed $S^z$ (it includes all $N_\uparrow+N_\downarrow = 12$ sectors), D is all of Fock space.

**Q9 (single answer).** From the exact dimer ground-state energy $E_0 = \tfrac12(U - \sqrt{U^2+16t^2})$, the energy difference between the triplet ($E = 0$) and the singlet at $U\gg t$ is

- **A.** $2t^2/U$
- **B.** $4t^2/U$
- **C.** $t^2/U$
- **D.** $U$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Expand $\sqrt{U^2 + 16t^2} = U\sqrt{1 + 16t^2/U^2}\approx U + 8t^2/U$.
    2. $E_0\approx\tfrac12(U - U - 8t^2/U) = -4t^2/U$.
    3. The triplet energy is $0$, so the splitting is $J = 4t^2/U$, the superexchange of [Chapter 7](ch07-strong-coupling.md).

**Q10 (multiple answers).** About the Jordan-Wigner representation $c_m = Z_0\cdots Z_{m-1}a_m$:

- **A.** It is exact for any lattice, in any dimension, for any mode ordering.
- **B.** In one dimension with modes ordered along the chain, nearest-neighbour hopping becomes a local spin operator.
- **C.** In two dimensions it is impossible because the strings do not commute.
- **D.** ED codes implement it implicitly by counting occupied bits below a mode.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: the proof in Section 1.3.1 used only the ordering, not the geometry.
    2. B: $c^\dagger_ic_{i+1} = a^\dagger_iZ_ia_{i+1} = a^\dagger_ia_{i+1}$ (since $a^\dagger_iZ_i = a^\dagger_i$), i.e. $\sigma^+_i\sigma^-_{i+1}$: local.
    3. C is false: the map is exact in 2D, just non-local for some bonds.
    4. D: `fsign` and `popcount` compute the string's eigenvalue on a basis state.

## Practice problems

### Problem 1.1 — Bosonic commutators and coherent states  (difficulty: ★☆☆)

(a) Show that $[b,(b^\dagger)^n] = n(b^\dagger)^{n-1}$. (b) Use it to show that $\vert z\rangle = e^{-\vert z\vert^2/2}e^{zb^\dagger}\vert 0\rangle$ is an eigenstate of $b$ with eigenvalue $z$, and compute $\langle z\vert\hat n\vert z\rangle$.

??? success "Solution (line by line)"
    **Step 1 (induction for (a)).** For $n = 1$ it is $[b,b^\dagger] = 1$. Assume it for $n$. Then

    $$
    [b,(b^\dagger)^{n+1}] = [b,(b^\dagger)^n]b^\dagger + (b^\dagger)^n[b,b^\dagger] = n(b^\dagger)^{n-1}b^\dagger + (b^\dagger)^n = (n+1)(b^\dagger)^n .
    $$

    **Step 2 (exponential).** Summing the series, $[b, e^{zb^\dagger}] = \sum_n \frac{z^n}{n!}n(b^\dagger)^{n-1} = z\,e^{zb^\dagger}$.

    **Step 3 (eigenvalue).** $b\,e^{zb^\dagger}\vert 0\rangle = [b,e^{zb^\dagger}]\vert 0\rangle + e^{zb^\dagger}b\vert 0\rangle = z\,e^{zb^\dagger}\vert 0\rangle$.

    **Step 4 (normalisation and $\langle\hat n\rangle$).** $e^{zb^\dagger}\vert 0\rangle = \sum_n \frac{z^n}{\sqrt{n!}}\vert n\rangle$ has squared norm $\sum_n\vert z\vert^{2n}/n! = e^{\vert z\vert^2}$, fixing the prefactor. Then $\langle z\vert b^\dagger b\vert z\rangle = \Vert b\vert z\rangle\Vert^2 = \vert z\vert^2$:

    $$
    \boxed{\langle z\vert\hat n\vert z\rangle = \vert z\vert^2}
    $$

    **Check.** $z = 0$ gives the vacuum with $\langle n\rangle = 0$. ✓

### Problem 1.2 — Number conservation  (difficulty: ★☆☆)

Show that $[\hat N, c^\dagger_\alpha] = c^\dagger_\alpha$ and $[\hat N, c_\alpha] = -c_\alpha$, and deduce that the general Hamiltonian (1.27) commutes with $\hat N$.

??? success "Solution (line by line)"
    **Step 1.** Use $[AB,C] = A\{B,C\} - \{A,C\}B$, valid for any operators:

    $$
    [c^\dagger_\beta c_\beta, c^\dagger_\alpha] = c^\dagger_\beta\{c_\beta,c^\dagger_\alpha\} - \{c^\dagger_\beta,c^\dagger_\alpha\}c_\beta = \delta_{\alpha\beta}c^\dagger_\alpha .
    $$

    **Step 2.** Summing over $\beta$: $[\hat N,c^\dagger_\alpha] = c^\dagger_\alpha$. Taking the adjoint: $[\hat N, c_\alpha] = -c_\alpha$.

    **Step 3.** For a product of $p$ creation and $q$ annihilation operators, the Leibniz rule gives $[\hat N, X] = (p - q)X$. Every term of Eq. (1.27) has $p = q$ (one and one, or two and two), so

    $$
    \boxed{[\hat N,\hat H] = 0}
    $$

    **Check.** A pairing term $c^\dagger c^\dagger$ has $p - q = 2$ and does not conserve $N$, as expected for a BCS mean-field Hamiltonian. ✓

### Problem 1.3 — The Hubbard interaction in momentum space  (difficulty: ★★☆)

On a Bravais lattice with $N$ sites, $c_{i\sigma} = N^{-1/2}\sum_{\mathbf k}e^{i\mathbf k\cdot\mathbf R_i}c_{\mathbf k\sigma}$. Show that

$$
U\sum_i n_{i\uparrow}n_{i\downarrow} = \frac UN\sum_{\mathbf k\mathbf k'\mathbf q}c^\dagger_{\mathbf k+\mathbf q\uparrow}c^\dagger_{\mathbf k'-\mathbf q\downarrow}c_{\mathbf k'\downarrow}c_{\mathbf k\uparrow}.
$$

??? success "Solution (line by line)"
    **Step 1 (substitute).** $n_{i\uparrow}n_{i\downarrow} = c^\dagger_{i\uparrow}c_{i\uparrow}c^\dagger_{i\downarrow}c_{i\downarrow}$; operators of different spin anticommute, and moving $c_{i\uparrow}$ past the pair $c^\dagger_{i\downarrow}c_{i\downarrow}$ costs no sign, so $n_{i\uparrow}n_{i\downarrow} = c^\dagger_{i\uparrow}c^\dagger_{i\downarrow}c_{i\downarrow}c_{i\uparrow}$.

    **Step 2 (Fourier).** Insert the transforms with momenta $\mathbf p_1,\mathbf p_2$ (created) and $\mathbf p_3,\mathbf p_4$ (annihilated):

    $$
    \sum_i n_{i\uparrow}n_{i\downarrow} = \frac{1}{N^2}\sum_{\mathbf p_1\dots\mathbf p_4}\Big(\sum_i e^{i(-\mathbf p_1-\mathbf p_2+\mathbf p_3+\mathbf p_4)\cdot\mathbf R_i}\Big)c^\dagger_{\mathbf p_1\uparrow}c^\dagger_{\mathbf p_2\downarrow}c_{\mathbf p_3\downarrow}c_{\mathbf p_4\uparrow}.
    $$

    **Step 3 (momentum conservation).** $\sum_ie^{i\mathbf Q\cdot\mathbf R_i} = N\delta_{\mathbf Q,\mathbf G}$, so $\mathbf p_1 + \mathbf p_2 = \mathbf p_3 + \mathbf p_4$ modulo a reciprocal vector. Set $\mathbf p_4 = \mathbf k$, $\mathbf p_3 = \mathbf k'$, $\mathbf p_1 = \mathbf k + \mathbf q$, $\mathbf p_2 = \mathbf k' - \mathbf q$:

    $$
    \boxed{U\sum_i n_{i\uparrow}n_{i\downarrow} = \frac UN\sum_{\mathbf k\mathbf k'\mathbf q}c^\dagger_{\mathbf k+\mathbf q\uparrow}c^\dagger_{\mathbf k'-\mathbf q\downarrow}c_{\mathbf k'\downarrow}c_{\mathbf k\uparrow}}
    $$

    **Check.** The $\mathbf q = 0$ term is exactly $\frac UN\hat N_\uparrow\hat N_\downarrow$, i.e. the Hartree energy $UNn_\uparrow n_\downarrow$ of Q5. ✓ (For a multi-site unit cell such as kagome, the same steps give sublattice form factors $u^*_{a}(\mathbf k+\mathbf q)u_a(\mathbf k)$ in the band basis; this is the origin of sublattice interference, Chapter 2.)

### Problem 1.4 — Local moment from the lab  (difficulty: ★☆☆)

The lab prints $\langle\mathbf S_0^2\rangle = 0.583401$ for the half-filled 6-site ring at $U=4t$. (a) Predict the double occupancy. (b) Compare with the printed $0.111066$. (c) What would a Slater determinant give?

??? success "Solution (line by line)"
    **Step 1.** Eq. (1.24) with $n = 1$: $d = \tfrac12\big(1 - \tfrac43\langle\mathbf S^2\rangle\big)$.

    **Step 2.** $\tfrac43\times 0.583401 = 0.777868$, so $d = \tfrac12(0.222132) = 0.111066$.

    $$
    \boxed{d = 0.111066}
    $$

    **Step 3.** This equals the printed value to all six digits. A paramagnetic Slater determinant at half filling has $d = \rho^\uparrow_{ii}\rho^\downarrow_{ii} = 1/4$ and moment $3/8$.

    **Check.** $0.111 < 0.25$: the interaction suppresses double occupancy, as it must. ✓

### Problem 1.5 — Particle-hole map of the kagome fillings  (difficulty: ★★☆)

For the kagome tight-binding model with $H = -t\sum c^\dagger c$, $t>0$, the special fillings (electrons per unit cell, both spins) are $n = 3/2$ (lower van Hove), $2$ (Dirac), $5/2$ (upper van Hove) and $4$ (bottom of the flat band). Find the corresponding fillings and energies in the model with $t\to -t$, and explain why papers on AV$_3$Sb$_5$ sometimes quote "5/12 filling" and sometimes "1/4 filling" for physically related van Hove points.

??? success "Solution (line by line)"
    **Step 1.** The particle-hole transformation maps $n\to 6 - n$ and $t\to -t$; energies map $E\to -E$ (spectrum of $-H$).

    **Step 2.** Bands of the $-t$ model: flat band at $-2t$ (bottom), Dirac points at $+t$, van Hove points at $0$ and $+2t$.

    **Step 3.** The map gives: lower vHs $n = 3/2\to 9/2$ at $E = +2t$; Dirac $2\to 4$ at $E = +t$; upper vHs $5/2\to 7/2$ at $E = 0$; flat-band bottom $4\to 2$ (top of the flat band, now completely filled at $n = 2$).

    $$
    \boxed{(3/2, 2, 5/2, 4)\ \text{with}\ t\ \to\ (9/2, 4, 7/2, 2)\ \text{with}\ -t}
    $$

    **Step 4.** As fractions of the 6 states per cell, $n = 5/2$ is $5/12$ and $n = 3/2$ is $1/4$; in the kagome Hubbard literature the two van Hove points are referred to as $1/4$ and $5/12$ filling. Which one is relevant for a compound depends on the sign of the effective hopping and the orbital (sublattice) character of the band at $E_F$, so both appear.

    **Check.** Total states $6$: $3/2 + 9/2 = 6$. ✓

### Problem 1.6 — Hartree-Fock energy of the kagome Fermi sea  (difficulty: ★★☆)

For the paramagnetic $U = 0$ ground state of the kagome Hubbard model at Dirac filling ($n = 2$ electrons per unit cell), write the Hartree-Fock energy per unit cell in terms of the kinetic energy $e_{\mathrm{kin}}$ per cell. Then explain why, at this filling, the HF energy of the **Slater determinant** cannot capture the energy gain of a local-moment state.

??? success "Solution (line by line)"
    **Step 1.** Per site, $\rho^\sigma_{ii} = n_{\mathrm{site}}/2$ with $n_{\mathrm{site}} = 2/3$, so $\rho^\sigma_{ii} = 1/3$.

    **Step 2.** Eq. (1.21) per site: $U\times(1/3)^2 = U/9$. Three sites per cell:

    $$
    \boxed{E_{\mathrm{HF}}/N_c = e_{\mathrm{kin}} + \frac U3}
    $$

    **Step 3.** A local moment requires $\langle n_{i\uparrow}n_{i\downarrow}\rangle < \langle n_{i\uparrow}\rangle\langle n_{i\downarrow}\rangle$ without breaking spin symmetry, i.e. a negative connected correlation. A single Slater determinant without spin mixing has $\langle n_{i\uparrow}n_{i\downarrow}\rangle = \rho^\uparrow_{ii}\rho^\downarrow_{ii}$ exactly (Eq. (1.19) with no exchange between opposite spins), so it can reduce double occupancy only by breaking spin symmetry (magnetic order, [Chapter 9](ch09-mean-field.md)).

    **Check.** At $U = 0$ the formula reduces to the kinetic energy. ✓

### Problem 1.7 — Is an 18-site kagome Hubbard calculation feasible?  (difficulty: ★★☆)

Estimate the memory for a Lanczos ground-state calculation of the 18-site kagome Hubbard model at Dirac filling ($N_\uparrow=N_\downarrow=6$), with and without translation symmetry (6 unit cells), assuming three double-precision real vectors and on-the-fly matrix-vector products.

??? success "Solution (line by line)"
    **Step 1.** $D = \binom{18}{6}^2 = 18564^2 = 3.446\times10^8$.

    **Step 2.** One real vector: $8D$ bytes $= 2.76\times 10^9$ B $\approx 2.6$ GiB; three vectors $\approx 7.7$ GiB.

    **Step 3.** Translation symmetry: each momentum sector has dimension $\approx D/6 = 5.7\times 10^7$, but the vectors are complex for momenta other than $\Gamma$ and $M$-type ones: $16\times 5.7\times 10^7\approx 0.9$ GB each, about 2.7 GB for three.

    $$
    \boxed{\approx 8\ \text{GiB without symmetry},\ \approx 3\ \text{GB per momentum sector with translations}}
    $$

    **Check.** The half-filled 18-site case ($\binom{18}{9}^2 = 2.4\times 10^9$) is 7 times larger, matching the lab's 17.6 GiB per vector. ✓

### Problem 1.8 — Spinless fermions at 1/3 filling with strong $V$  (difficulty: ★★★)

Consider spinless fermions on the kagome lattice with $H = V\sum_{\langle ij\rangle}n_in_j$ ($t = 0$) at filling $1/3$ (one particle per three sites). Show that the minimum energy is $0$, reached exactly when every triangle contains one particle, and that these configurations are in one-to-one correspondence with dimer coverings of the honeycomb lattice.

??? success "Solution (line by line)"
    **Step 1 (bonds and triangles).** Each kagome bond belongs to exactly one triangle (up or down). So $\sum_{\langle ij\rangle}n_in_j = \sum_\triangle\binom{n_\triangle}{2}$, where $n_\triangle\in\{0,1,2,3\}$ is the number of particles on the triangle.

    **Step 2 (average occupation).** There are $N_c$ cells, $3N_c$ sites, $2N_c$ triangles, $N_c$ particles. Each site belongs to two triangles, so $\sum_\triangle n_\triangle = 2N_c$, i.e. the mean $n_\triangle$ is $1$.

    **Step 3 (minimum).** $\binom{n}{2}\geq 0$ with equality iff $n\leq 1$. If some triangle had $n_\triangle = 0$, another would need $n_\triangle\geq 2$ to keep the mean at $1$, costing at least $V$. So $E_{\min} = 0$ iff $n_\triangle = 1$ for all triangles.

    **Step 4 (dimers).** The centres of kagome triangles form a honeycomb lattice, and each kagome site is the midpoint of a honeycomb bond. Occupying a kagome site = placing a dimer on that honeycomb bond. "One particle per triangle" = "every honeycomb vertex touched by exactly one dimer", the definition of a dimer covering.

    $$
    \boxed{E_{\min} = 0\ \Leftrightarrow\ n_\triangle = 1\ \forall\triangle\ \Leftrightarrow\ \text{honeycomb dimer coverings}}
    $$

    **Check.** The number of honeycomb dimer coverings grows exponentially with system size, so the $t = 0$ ground state is macroscopically degenerate; hopping $t$ lifts it at order $t^3/V^2$ via ring processes around hexagons, the physics of fractional charges on kagome studied by Fulde, Pollmann and co-workers. ✓

## Research project — Charge, bond and spin correlations of the extended Hubbard model on kagome clusters at the van Hove and Dirac fillings: an exact benchmark for weak-coupling theories

!!! info "At a glance"
    **Question:** On finite kagome clusters that contain the $M$ points, how do the ground-state charge-bond and spin correlations at the $2\times 2$ ordering vectors depend on $U/t$ and $V/t$ at the $p$-type (upper) and $m$-type (lower) van Hove fillings, and how well do RPA/mean-field predictions survive at intermediate coupling?
    **Test beds:** kagome (minimal model for AV$_3$Sb$_5$, CsTi$_3$Bi$_5$, ScV$_6$Sn$_6$); square lattice at its van Hove filling as a control; optional breathing kagome.
    **Methods:** symmetry-adapted Fock-space ED (translations, spin flip, point group), Lanczos; comparison with Hartree-Fock and RPA on the same cluster momenta.
    **Compute:** 12 sites on a laptop (minutes); 18- and 24-site spinless or partially symmetric spinful runs on a workstation or a small cluster node (tens to hundreds of core-hours).
    **Target journals:** Phys. Rev. B for a careful benchmark with a phase diagram; a striking qualitative finding (e.g. a robust bond-order regime absent in RPA) might suit Phys. Rev. Research or npj Quantum Materials.

### Why it matters

Most theory of kagome metals at van Hove filling (RPA, FRG, mean-field bond order; Chapters 17-19) is weak coupling and predicts a competition between charge-bond order, spin-density waves and pairing controlled by sublattice interference and by $V/U$. Exact cluster results are the only unbiased check at intermediate coupling.

### The open question

Precisely: for the extended Hubbard model (1.29) on kagome clusters with periodic boundary conditions containing the three $M$ points (the $2\times 2$ torus of this chapter, and larger clusters with $M$ points), compute as functions of $U\in[0,8t]$ and $V\in[0,3t]$ at fillings $n = 3/2$ and $n = 5/2$ per cell (and $n = 2$ as a control):

- the charge structure factor $N(\mathbf q) = \frac1N\sum_{ij}e^{i\mathbf q\cdot(\mathbf r_i-\mathbf r_j)}\langle n_in_j\rangle_c$ resolved by sublattice,
- the bond-bond correlation of $B_{ij} = \sum_\sigma(c^\dagger_{i\sigma}c_{j\sigma}+\mathrm{h.c.})$ at $\mathbf q = M$,
- the spin structure factor $S(\mathbf q)$,
- and where the ground-state quantum numbers (momentum, point-group irrep, total spin) change.

Many partial answers exist (ED, DMRG and FRG studies of kagome Hubbard and $t$-$V$ models); you must **search arXiv for the latest work before starting**, because the field moves quickly, and frame the project as a systematic benchmark that fills a specific gap you have verified, not as a guaranteed first result.

### Plan, step by step

1. **Reproduce this chapter's lab** and extend `hubbard_by_hand` with the $V$ term on the 12-site torus. *Checkpoint:* at $U = V = 0$ and $N_\uparrow = N_\downarrow = 4$ the energy is $-20t$ (Lab 03 prints this); at $t = 0$, $V>0$ the energies are classical and can be enumerated.
2. **Write a vectorised sector builder** (Lab 03 shows one, using `np.bitwise_count` and `np.searchsorted`) and add translation symmetry with momentum-resolved representative states. *Checkpoint:* the momentum-resolved spectra concatenate to the full-sector spectrum on 12 sites to $10^{-10}$.
3. **12-site phase diagram.** At $n = 5/2$ ($N_\uparrow = N_\downarrow = 5$, dimension $\binom{12}{5}^2 = 627\,264$) and $n = 3/2$ ($N_\uparrow = N_\downarrow = 3$, dimension $48\,400$, open shell at $U = 0$, see Worked example 2), scan $U$ and $V$ on a grid of $\sim 10\times 10$ points. *Checkpoint:* level crossings of the ground-state quantum numbers; $N(M)$ and bond correlations versus $V$ at fixed $U$.
4. **Weak-coupling comparison on the same cluster.** Compute RPA charge and spin susceptibilities on the cluster momenta (Chapter 17 machinery) and unrestricted Hartree-Fock on the same 12 sites. *Checkpoint:* at small $U, V$ the ED structure factors and RPA agree to $O(U^2)$.
5. **Larger clusters.** Spinless ($t$-$V$) model on 24 and 27 sites, and spinful 18-site clusters with translation and spin-flip symmetry; check which momenta each cluster contains. *Checkpoint:* finite-size trends of the order-parameter correlations (the 12-site cluster alone cannot decide long-range order).
6. **Control:** repeat steps 3-4 for the square lattice at its van Hove filling (4×4 cluster), where the weak-coupling story is well studied.

### What makes it publishable

A clean, reproducible exact phase diagram with quantified finite-size effects, a direct comparison to RPA/HF on identical momenta that pinpoints where weak coupling fails (in $U$ and $V$), and a clear statement about the role of sublattice interference at $p$-type versus $m$-type filling. Figures: (i) ground-state quantum-number map in the $(U,V)$ plane for both fillings; (ii) sublattice-resolved $N(\mathbf q)$ and bond correlations at $M$ versus $V$; (iii) ED versus RPA susceptibility ratios; (iv) finite-size scaling for the clusters you could reach. Release the code and data.

### Risks, controls and how to know you are wrong

- **Shell effects:** small clusters have degenerate $U = 0$ levels. Control: use twisted boundary conditions or average over boundary twists; report results only for quantities stable under twists.
- **Too few momenta:** the 12-site torus contains $\Gamma$ and the three $M$ points but no $K$ point; Dirac physics is absent. State this explicitly.
- **Mistaken signs:** always reproduce the $U = 0$ spectrum and the particle-hole identity (1.26) with $T\to -T$ after every code change.

### Starting point in this repository

Begin with `code/labs/ch01_second_quantisation.py` (operator algebra, extended Hubbard by hand, particle-hole checks) and the vectorised builder `hopping_matrix` in `code/labs/ch03_greens_functions.py`. Clusters come from `lattices.kagome().cluster((L1, L2))`; the sublattice of site $i$ is `i % 3`.

## Further reading

- J. W. Negele and H. Orland, *Quantum Many-Particle Systems* (Addison-Wesley) — second quantisation and coherent states, carefully done.
- A. L. Fetter and J. D. Walecka, *Quantum Theory of Many-Particle Systems* (McGraw-Hill / Dover) — Chapter 1 derives Eqs. (1.9) and (1.12) in the same spirit.
- H. Bruus and K. Flensberg, *Many-Body Quantum Theory in Condensed Matter Physics* (Oxford) — readable introduction with many exercises.
- P. Coleman, *Introduction to Many-Body Physics* (Cambridge) — modern perspective, strong on spin and Fock-space methods.
- P. Jordan and E. Wigner, *Z. Phys.* **47**, 631 (1928) — the original Jordan-Wigner paper.
- G. C. Wick, *Phys. Rev.* **80**, 268 (1950) — Wick's theorem.
- J. Hubbard, *Proc. R. Soc. Lond. A* **276**, 238 (1963) — the Hubbard model and estimates of its parameters.
- M. L. Kiesel, C. Platt and R. Thomale, *Phys. Rev. Lett.* **110**, 126405 (2013) — the kagome Hubbard model at van Hove filling and the role of $V$.
- W.-S. Wang, Z.-Z. Li, Y.-Y. Xiang and Q.-H. Wang, *Phys. Rev. B* **87**, 115135 (2013) — competing orders on the kagome lattice at van Hove filling.
- A. M. Läuchli, J. Sudan and R. Moessner, *Phys. Rev. B* **100**, 155142 (2019) — state-of-the-art ED of the spin-1/2 kagome antiferromagnet up to 48 sites.
- E. Dagotto, *Rev. Mod. Phys.* **66**, 763 (1994) — classic review of exact diagonalisation for correlated electrons.
