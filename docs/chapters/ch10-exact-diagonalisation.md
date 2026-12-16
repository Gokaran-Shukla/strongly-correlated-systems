# Chapter 10 — Exact diagonalisation and Lanczos methods

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch10-exact-diagonalisation/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch10-exact-diagonalisation/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Build and index many-body bases with bit operations, combinatorial ranking and Lin tables, for spins and for fermions with correct Jordan-Wigner signs.
    - Use every conserved quantity you can find (particle number, $S^z$, spin inversion, translations, point groups) and derive the momentum-block Hamiltonian $H(k)$ including the fermionic sign of a translation.
    - Derive the Lanczos algorithm, explain its convergence (Kaniel-Paige), the loss of orthogonality, ghost eigenvalues and the cures (full, selective and partial reorthogonalisation).
    - Compute dynamical correlation functions as continued fractions and finite-temperature properties with the finite-temperature Lanczos method (FTLM).
    - Control finite-size effects with twisted boundary conditions, twist averaging and scaling laws (tower of states, $1/L^2$ conformal corrections).
    - Read the exact-diagonalisation literature on the kagome Heisenberg antiferromagnet critically and reproduce the 12- and 18-site numbers yourself.

**Prerequisites:** Chapters [1](ch01-second-quantisation.md), [3](ch03-greens-functions.md), [6](ch06-hubbard-model.md), [7](ch07-strong-coupling.md) · **Lab:** `code/labs/ch10_exact_diagonalisation.py` · **Test beds:** Heisenberg and Hubbard rings, kagome Heisenberg antiferromagnet (herbertsmithite), kagome Hubbard model at van Hove filling (AV$_3$Sb$_5$)

Exact diagonalisation (ED) is the method that every other method in this course is tested against. It makes no approximation beyond the finite size of the cluster: given a Hamiltonian on $N$ sites, it produces eigenvalues and eigenvectors to machine precision, and from them any static or dynamical observable. Its only enemy is the exponential growth of the Hilbert space. A good ED code is therefore an exercise in bookkeeping: use every symmetry, store nothing you can recompute, and use iterative eigensolvers that need only matrix-vector products. This chapter teaches that bookkeeping in enough detail that you can write a research-grade code, and it explains what ED has (and has not) taught us about the kagome antiferromagnet.

## 10.1 The size of the problem

For spin-$\tfrac12$ on $N$ sites the Hilbert space has dimension $2^N$; for a single-band Hubbard model it is $4^N$. Fixing conserved quantities cuts this down. With $N_\uparrow$ up spins among $N$ sites,

$$
D_{S^z} = \binom{N}{N_\uparrow}, \qquad D_{\rm Hubbard}(N_\uparrow, N_\downarrow) = \binom{N}{N_\uparrow}\binom{N}{N_\downarrow}.
\tag{10.1}
$$

Stirling's formula gives $\binom{N}{N/2} \simeq 2^N \sqrt{2/(\pi N)}$, so the $S^z = 0$ block is only a factor $\sqrt{\pi N/2}$ smaller than the full space. Translations divide by roughly $N_c$ (the number of unit cells), and a point group of order $|G|$ divides by roughly $|G|$. A 48-site kagome cluster has $\binom{48}{24} \approx 3.2 \times 10^{13}$ states at $S^z = 0$; with 48 translations times 12 point-group operations times spin inversion, the largest symmetry block is of order $3\times 10^{10}$, which is the frontier of what has been done on supercomputers. A vector of $3\times 10^{10}$ doubles needs 240 GB. For the Hubbard model the frontier is around 20 sites at half filling.

!!! note "Rule of thumb"
    A Lanczos run needs three or four vectors of the block dimension $D$. On a laptop with 16 GB you can handle $D \approx 5 \times 10^8$ in double precision with a matrix-free code; with the Hamiltonian stored as a sparse matrix (about $N_{\rm bonds}/2$ non-zeros per row for spins) the limit drops to $D \approx 10^7$-$10^8$.

## 10.2 Basis construction and indexing

### 10.2.1 Bit representation

A spin-$\tfrac12$ configuration is a binary word: bit $i$ is 1 if site $i$ is up. For fermions with spin we use $2N$ modes; in this course (and in `scslib`) mode $i$ is $(i,\uparrow)$ and mode $N+i$ is $(i,\downarrow)$, so a state is the integer $s = s_\uparrow + 2^N s_\downarrow$. All the operations an ED code needs are bit operations:

| operation | bit expression |
|---|---|
| occupation of mode $m$ | `(s >> m) & 1` |
| flip the spins on bond $(i,j)$ | `s ^ ((1 << i) \vert (1 << j))` |
| particle number | popcount of `s` |
| fermions below mode $m$ | popcount of `s & ((1 << m) - 1)` |
| translation on a ring of $L$ sites | `((s << 1) \vert (s >> (L-1))) & (2^L - 1)` |

### 10.2.2 Fermionic signs

We order creation operators by mode index, $|s\rangle = (c^\dagger_{m_1})^{n_{m_1}} (c^\dagger_{m_2})^{n_{m_2}} \cdots |0\rangle$ with $m_1 < m_2 < \dots$. Applying $c_m$ requires anticommuting it past all occupied modes with index smaller than $m$:

$$
c_m |s\rangle = (-1)^{\sum_{m'<m} n_{m'}}\, n_m\, |s - 2^m\rangle .
\tag{10.2}
$$

For a hop $c^\dagger_i c_j$ with $i \neq j$ we apply Eq. (10.2) twice: first $c_j$ (sign from modes below $j$), then $c^\dagger_i$ on the new state (sign from modes below $i$, with mode $j$ already empty). The two strings cancel except for the modes strictly between $i$ and $j$:

$$
c^\dagger_i c_j |s\rangle = (-1)^{\sum_{\min(i,j) < m < \max(i,j)} n_m}\, |s'\rangle,
\tag{10.3}
$$

which is the rule used in the lab. Because of our ordering, a spin-down hop on bond $(i,j)$ only counts spin-down electrons between $i$ and $j$; the spin-up block sits entirely below and is never crossed.

### 10.2.3 From state to index

The basis of a fixed-$S^z$ block is a sorted list of integers with fixed popcount. Given a state $s$ produced by $H$ we need its position. Three standard options:

1. **Binary search** in the sorted list: $O(\log D)$ per lookup, no extra memory. This is what `np.searchsorted` does in the lab.
2. **Combinatorial ranking.** The rank of a word with set bits at positions $p_1 < p_2 < \dots < p_n$ among all words with $n$ bits set is $\sum_{k=1}^{n} \binom{p_k}{k}$ (the combinatorial number system). It costs $O(n)$ and no memory beyond a table of binomials.
3. **Lin tables** (H. Q. Lin, 1990). Split the word into a high half $s_h$ and low half $s_l$ of $N/2$ bits each. Enumerate the basis in order and store two arrays $J_h[s_h]$ and $J_l[s_l]$ of size $2^{N/2}$ such that

    $$
    \text{index}(s) = J_h[s_h] + J_l[s_l].
    \tag{10.4}
    $$

    For each allowed $s_h$ the allowed low halves are those with popcount $n - \text{popcount}(s_h)$; $J_l[s_l]$ is the rank of $s_l$ among low words of its popcount, and $J_h[s_h]$ is the number of basis states with a smaller high word. The lookup is two memory reads, and the tables cost $2\cdot 2^{N/2}$ integers ($2 \times 2^{24}$ for $N = 48$: trivial).

For the Hubbard model the natural index is the product $i = i_\uparrow D_\downarrow + i_\downarrow$, so only the two single-species tables are needed.

## 10.3 Conserved quantities and symmetry sectors

A symmetry $g$ with $[H, g] = 0$ lets us diagonalise $H$ separately in each eigenspace of $g$. Abelian symmetries (particle number, $S^z$, translations) label sectors by a single quantum number. Non-abelian groups (point groups, SU(2)) label sectors by irreducible representations.

### 10.3.1 Particle number and $S^z$

These are built in: we only enumerate states with fixed $(N_\uparrow, N_\downarrow)$ or fixed $N_\uparrow$. At zero field, levels with total spin $S$ appear in every block with $|S^z| \le S$. A useful consequence: **every eigenvalue of the $S^z = 0$ block that lies below the lowest eigenvalue of the $S^z = 1$ block is a singlet.** The lab uses this to count singlets below the first triplet on kagome clusters without ever constructing $\mathbf S^2$.

### 10.3.2 Spin inversion and total spin

At $S^z = 0$ the global spin flip $P$ (all bits inverted) commutes with an SU(2)-symmetric $H$ and has eigenvalue $(-1)^{N/2 + S}$ on a state of total spin $S$ (for even $N$). The $P = +1$ and $P = -1$ blocks halve the dimension and separate even and odd $S$. Full SU(2) can be imposed with spin-adapted bases (Young tableaux, Clebsch-Gordan coupling), but most production codes do not: they impose $S^z$ and $P$ and identify $S$ afterwards from $\langle \mathbf S^2\rangle$ or by comparing blocks.

### 10.3.3 Translations and momentum sectors

Let $T$ translate every site by one lattice vector, $T c^\dagger_{j} T^{-1} = c^\dagger_{j+1}$, on a periodic cluster with $L$ translations, $T^L = 1$. The eigenvalues of $T$ are $e^{ik}$ with $k = 2\pi m/L$.

**Orbits and representatives.** Acting with $T^r$ on a basis state $|a\rangle$ gives another basis state up to a sign (the sign appears only for fermions; see below): $T^r|a\rangle = \sigma_r(a) |T^r a\rangle$. The set $\{T^r a\}$ is the orbit of $a$; we pick as **representative** the smallest integer in the orbit. The **period** $R_a$ is the smallest $R > 0$ with $T^R a = a$; it divides $L$.

**Bloch states.** Define

$$
|a, k\rangle = \frac{1}{\sqrt{\mathcal N_a}} \sum_{r=0}^{L-1} e^{-ikr}\, T^r |a\rangle .
\tag{10.5}
$$

Acting with $T$ and shifting the summation index,

$$
T|a,k\rangle = \frac{1}{\sqrt{\mathcal N_a}} \sum_{r} e^{-ikr} T^{r+1}|a\rangle = e^{ik}\, \frac{1}{\sqrt{\mathcal N_a}} \sum_{r'} e^{-ikr'} T^{r'}|a\rangle = e^{ik}|a,k\rangle,
$$

so $|a,k\rangle$ has momentum $k$. Now group the sum into $L/R_a$ blocks of length $R_a$. Using $T^{R_a}|a\rangle = \sigma_{R_a}(a)|a\rangle$,

$$
\sum_{r=0}^{L-1} e^{-ikr}T^r|a\rangle = \Big[\sum_{n=0}^{L/R_a - 1} \big(e^{-ikR_a}\sigma_{R_a}(a)\big)^n\Big] \sum_{r=0}^{R_a-1} e^{-ikr}T^r|a\rangle .
$$

The bracket is a geometric sum. It vanishes unless $e^{-ikR_a}\sigma_{R_a}(a) = 1$, in which case it equals $L/R_a$. Hence

$$
|a,k\rangle \neq 0 \iff e^{-ikR_a}\,\sigma_{R_a}(a) = 1, \qquad \mathcal N_a = \frac{L^2}{R_a}.
\tag{10.6}
$$

(The norm: $R_a$ distinct orthonormal states, each with amplitude $L/R_a$, give $\langle a,k|a,k\rangle = R_a (L/R_a)^2/\mathcal N_a$, which is 1 for $\mathcal N_a = L^2/R_a$.) For spins $\sigma \equiv 1$ and the condition is $kR_a \in 2\pi\mathbb Z$, i.e. $mR_a \equiv 0 \pmod L$.

**Matrix elements.** Write $H = \sum_j h_j$ with $[H,T] = 0$. Acting on the representative, $H|a\rangle = \sum_\ell h_\ell(a)\, |s_\ell\rangle$, where the $h_\ell$ contain all Jordan-Wigner signs. Each new state $s_\ell$ belongs to some orbit with representative $b_\ell$, reached by $l_\ell$ translations: $T^{l_\ell}|s_\ell\rangle = \sigma_{l_\ell}(s_\ell)|b_\ell\rangle$, so $|s_\ell\rangle = \sigma_{l_\ell}(s_\ell) T^{-l_\ell}|b_\ell\rangle$. Using $[H,T]=0$,

$$
\begin{aligned}
H|a,k\rangle &= \frac{1}{\sqrt{\mathcal N_a}}\sum_r e^{-ikr} T^r H|a\rangle
= \frac{1}{\sqrt{\mathcal N_a}}\sum_\ell h_\ell(a)\,\sigma_{l_\ell}(s_\ell) \sum_r e^{-ikr} T^{r-l_\ell}|b_\ell\rangle \\
&= \sum_\ell h_\ell(a)\,\sigma_{l_\ell}(s_\ell)\, e^{-ikl_\ell} \sqrt{\frac{\mathcal N_{b_\ell}}{\mathcal N_a}}\;|b_\ell, k\rangle ,
\end{aligned}
$$

where in the last line we substituted $r' = r - l_\ell$. With $\mathcal N_a = L^2/R_a$:

$$
\boxed{\;\langle b,k|H|a,k\rangle = \sum_{\ell:\, b_\ell = b} h_\ell(a)\,\sigma_{l_\ell}(s_\ell)\, e^{-ikl_\ell}\sqrt{\frac{R_a}{R_b}}\;}
\tag{10.7}
$$

If $b_\ell$ is not allowed at this $k$ (Eq. 10.6 fails) the term drops out: the component is cancelled by the destructive sum. Eq. (10.7) is exactly the line `vals.append(... np.exp(-1j * k * l) * np.sqrt(per[a] / per[b]))` in the lab.

**The fermionic sign of a translation.** For one spin species with $n$ particles on a ring, $T$ maps $c^\dagger_j \to c^\dagger_{j+1}$. In $|s\rangle = c^\dagger_{j_1}\cdots c^\dagger_{j_n}|0\rangle$ ($j_1 < \dots < j_n$) nothing happens to the order unless $j_n = L-1$, which becomes site 0 and must be moved from the last to the first position, past $n-1$ operators:

$$
\sigma_1(s) = \begin{cases} (-1)^{n-1} & \text{if site } L-1 \text{ is occupied},\\ +1 & \text{otherwise.}\end{cases}
\tag{10.8}
$$

For spinful fermions the two species are translated separately and the signs multiply; with the ordering "all up modes, then all down modes" the down block never crosses the up block. $\sigma_r$ is the product of $\sigma_1$ along the orbit.

!!! warning "Common mistake"
    Forgetting Eq. (10.8) gives a Hamiltonian that is still Hermitian and still has the right size, but whose spectrum is wrong in the momentum sectors with odd-period orbits. Always check that the union of all $H(k)$ spectra reproduces the spectrum of the unsymmetrised block on a small cluster. The lab does this for the 12-site Heisenberg ring and the 6-site Hubbard ring.

### 10.3.4 Point groups

On a 2D cluster the translation group is $\mathbb Z_{L_1}\times\mathbb Z_{L_2}$ and the Bloch construction is the same with $r \to (r_1, r_2)$. On top of translations a cluster may be invariant under a point group $G$ (rotations and reflections). At momentum $\mathbf k$ only the **little group** $G_{\mathbf k} = \{g \in G : g\mathbf k \equiv \mathbf k\}$ acts within the sector. For an irreducible representation $\Gamma$ of $G_{\mathbf k}$ with character $\chi_\Gamma(g)$, the projector is

$$
P_\Gamma = \frac{d_\Gamma}{|G_{\mathbf k}|}\sum_{g\in G_{\mathbf k}} \chi_\Gamma(g)^*\, g ,
\tag{10.9}
$$

and the symmetrised states are $P_\Gamma \sum_{\mathbf r} e^{-i\mathbf k\cdot\mathbf r} T_{\mathbf r}|a\rangle$. For one-dimensional irreps the Bloch construction generalises directly: the orbit is now under the full space group, the representative is the smallest element of the space-group orbit, the norm involves the stabiliser of $a$, and the phase $e^{-ikl}$ in Eq. (10.7) becomes $\chi_\Gamma(g)^*\,e^{-i\mathbf k\cdot\mathbf r}$ for the group element $(g, \mathbf r)$ that maps $s_\ell$ to its representative. Higher-dimensional irreps are usually handled by choosing an abelian subgroup and diagonalising, then reading off degeneracies.

!!! example "Kagome check"
    The 36-site kagome cluster used by Leung and Elser and by Waldtmann *et al.* has the full $C_{6v}$ point group at $\Gamma$, and its 12 translations. Ground states of kagome clusters are usually labelled like $\Gamma.A_1$; the irrep labels of the low-lying singlets and triplets are the fingerprints that are compared with field theories of spin liquids (Dirac spin liquid, $\mathbb Z_2$ liquids). Without point-group resolution you cannot make that comparison.

### 10.3.5 The Marshall sign rule

On a bipartite lattice with sublattices $A$ and $B$ and antiferromagnetic couplings only between $A$ and $B$, rotate the spins on $B$ by $\pi$ about $z$: $S^\pm_j \to -S^\pm_j$ for $j \in B$. This multiplies each basis state by $(-1)^{N_\uparrow^B}$ and flips the sign of every off-diagonal matrix element $\tfrac J2 (S^+_iS^-_j + {\rm h.c.})$, which becomes $-\tfrac J2(\dots) \le 0$. The rotated $H$ has non-positive off-diagonal elements in a connected basis, so by the Perron-Frobenius theorem its ground state has strictly positive amplitudes. In the original basis

$$
\psi_0(s) = (-1)^{N_\uparrow^B(s)}\, |\psi_0(s)| .
\tag{10.10}
$$

Two consequences used later. (i) For the Heisenberg ring with even $L$, $T$ exchanges $A$ and $B$; at $S^z = 0$ one finds $T\psi_0 = (-1)^{L/2}\psi_0$, so the ground-state momentum is $0$ for $L/2$ even and $\pi$ for $L/2$ odd. (ii) The same positivity is what makes quantum Monte Carlo sign-free for bipartite magnets ([Chapter 11](ch11-quantum-monte-carlo.md)). On the kagome and triangular lattices there is no such rule, which is one reason why ED remains essential there.

## 10.4 Sparse Hamiltonians and matrix-free codes

With the basis and the index in hand there are two ways to use $H$.

1. **Store it** in compressed sparse row (CSR) format: for spin models each row has about $1 + z N/2 \cdot \tfrac12$ non-zeros (half the bonds are antiparallel on average), each costing 12 bytes (value + column index). This is what the lab does with `scipy.sparse`; it is fast for $D \lesssim 10^7$.
2. **Matrix-free** ("on the fly"): implement $w = Hv$ by looping over basis states and bonds, computing the target index with the Lin table each time. Memory is then just the Lanczos vectors. Distributed-memory codes split the basis across nodes and the main cost becomes communication.

For complex $H(k)$ at $k \neq 0, \pi$ the vectors are complex. At $k = 0$ and $k = \pi$ and with real point-group characters the blocks are real, which saves a factor of two in memory and four in arithmetic.

## 10.5 The Lanczos algorithm

### 10.5.1 Krylov spaces and the three-term recurrence

We want the lowest eigenpairs of a Hermitian $D\times D$ matrix $H$ without ever storing more than a few vectors. Start from a normalised $|v_0\rangle$ that overlaps the ground state. The **Krylov space** of order $n$ is

$$
\mathcal K_n = \text{span}\{|v_0\rangle, H|v_0\rangle, \dots, H^{n-1}|v_0\rangle\}.
$$

Because the power method $H^n|v_0\rangle$ converges to the extremal eigenvector, the best approximation to it within $\mathcal K_n$ is excellent once $n$ is moderately large. We build an orthonormal basis of $\mathcal K_n$ by Gram-Schmidt. Suppose $|v_0\rangle, \dots, |v_n\rangle$ are orthonormal and $|v_j\rangle \in \mathcal K_{j+1}$. The next vector is obtained from $H|v_n\rangle$ by removing components along all previous vectors:

$$
\beta_{n+1}|v_{n+1}\rangle = H|v_n\rangle - \sum_{j=0}^{n} |v_j\rangle\langle v_j|H|v_n\rangle .
$$

Now the key observation: $\langle v_j|H|v_n\rangle = \langle Hv_j|v_n\rangle$ and $H|v_j\rangle \in \mathcal K_{j+2}$, which is orthogonal to $|v_n\rangle$ if $j+2 \le n$, i.e. $j \le n-2$. So only $j = n$ and $j = n-1$ survive. Define

$$
\alpha_n = \langle v_n|H|v_n\rangle, \qquad \beta_n = \langle v_{n-1}|H|v_n\rangle = \langle v_n|H|v_{n-1}\rangle^* .
$$

From the previous step $H|v_{n-1}\rangle = \beta_n|v_n\rangle + \alpha_{n-1}|v_{n-1}\rangle + \beta_{n-1}|v_{n-2}\rangle$, so $\langle v_n|H|v_{n-1}\rangle = \beta_n$, which is real and positive by construction (it is a norm). Therefore

$$
\boxed{\;\beta_{n+1}|v_{n+1}\rangle = H|v_n\rangle - \alpha_n|v_n\rangle - \beta_n|v_{n-1}\rangle\;}
\tag{10.11}
$$

with $\beta_0 = 0$ and $\beta_{n+1} = \| H|v_n\rangle - \alpha_n|v_n\rangle - \beta_n|v_{n-1}\rangle\|$. In this basis $H$ is tridiagonal:

$$
T_n = \begin{pmatrix} \alpha_0 & \beta_1 & & \\ \beta_1 & \alpha_1 & \beta_2 & \\ & \beta_2 & \ddots & \beta_{n-1} \\ & & \beta_{n-1} & \alpha_{n-1}\end{pmatrix}.
\tag{10.12}
$$

The eigenvalues $\theta^{(n)}_i$ of $T_n$ (the **Ritz values**) approximate the extremal eigenvalues of $H$; if $T_n y = \theta y$, the **Ritz vector** is $|\tilde\psi\rangle = \sum_j y_j|v_j\rangle$. Since $\theta^{(n)}_0 = \min_{\psi \in \mathcal K_n}\langle\psi|H|\psi\rangle/\langle\psi|\psi\rangle$ and $\mathcal K_n \subset \mathcal K_{n+1}$, the lowest Ritz value decreases monotonically to $E_0$: Lanczos is variational.

**Cost.** Each step is one matrix-vector product plus a few vector operations, and needs only $|v_{n-1}\rangle$, $|v_n\rangle$ and the work vector. To obtain the ground-state vector without storing all $|v_j\rangle$, run Lanczos twice from the same $|v_0\rangle$: the first pass gives $T_n$ and $y$; the second regenerates the $|v_j\rangle$ and accumulates $\sum_j y_j|v_j\rangle$.

**Residual.** From Eq. (10.11), $H|\tilde\psi\rangle - \theta|\tilde\psi\rangle = \beta_n y_{n-1}|v_n\rangle$, so the residual norm is $|\beta_n y_{n-1}|$, available for free from $T_n$. This is the stopping criterion of production codes.

### 10.5.2 Convergence: the Kaniel-Paige estimate

Expand $|v_0\rangle = \sum_i c_i |E_i\rangle$. Any vector of $\mathcal K_n$ is $p(H)|v_0\rangle$ with $p$ a polynomial of degree $n-1$. Choose $p(x) = C_{n-1}\big(1 + 2\frac{x - E_1}{E_1 - E_{\max}}\big)$, where $C_m$ is the Chebyshev polynomial, which is bounded by 1 on $[E_1, E_{\max}]$ and grows as fast as possible outside. Inserting it in the Rayleigh quotient one finds

$$
\theta_0^{(n)} - E_0 \le (E_{\max} - E_0)\,\frac{\tan^2\angle(v_0, E_0)}{C_{n-1}(1 + 2\gamma)^2}, \qquad \gamma = \frac{E_1 - E_0}{E_{\max} - E_1}.
\tag{10.13}
$$

For large $n$, $C_{n-1}(1+2\gamma) \approx \tfrac12 e^{2(n-1)\sqrt{\gamma}}$, so the error decreases as $e^{-4n\sqrt\gamma}$. The relevant quantity is the gap $E_1 - E_0$ divided by the bandwidth, and it enters as a **square root**: Lanczos converges much faster than the power method (whose error goes like $e^{-2n\gamma}$). For the 20-site Heisenberg ring the lab finds convergence to $10^{-10}$ in about 30 steps (Section "Lab 10").

!!! tip "Degeneracies"
    Single-vector Lanczos in exact arithmetic finds only one vector per degenerate eigenspace (the projection of $|v_0\rangle$). Degenerate multiplets are found by restarting with a vector orthogonal to the converged ones, by block Lanczos, or simply by resolving the degeneracy with symmetries. A ground state that is degenerate between two momenta, or between two point-group irreps, is resolved automatically by symmetry blocks.

### 10.5.3 Loss of orthogonality and ghost eigenvalues

In floating-point arithmetic the three-term recurrence does not keep the $|v_j\rangle$ orthogonal. Paige's analysis (1970s) shows the mechanism: orthogonality is lost precisely **in the direction of Ritz vectors that have converged.** Once $\theta^{(n)}_0$ has converged to $E_0$, rounding errors reintroduce a component along $|E_0\rangle$ into new Lanczos vectors; the recurrence then "re-finds" $E_0$ and $T_n$ develops a second, third, ... copy of the same eigenvalue. These are **ghosts** (or spurious copies). They are copies of true eigenvalues, not wrong numbers, but they wreck multiplicity counts and, more dangerously, can be mistaken for genuine near-degeneracies (for example, an apparent quasi-degenerate ground state on a frustrated cluster).

Cures, in increasing cleverness:

1. **Full reorthogonalisation.** Store all $|v_j\rangle$ and orthogonalise each new vector against all of them (twice, "twice is enough"). Cost $O(nD)$ memory and $O(n^2 D)$ time; fine for $n \lesssim 200$ and moderate $D$. Used in the lab.
2. **Selective reorthogonalisation** (Parlett and Scott): orthogonalise only against converged Ritz vectors, which are the only directions where orthogonality is lost.
3. **Partial reorthogonalisation** (Simon): monitor the loss of orthogonality with a cheap recurrence for $\langle v_j|v_{n+1}\rangle$ and reorthogonalise only when it exceeds $\sqrt{\epsilon_{\rm mach}}$.
4. **Thick-restart / implicitly restarted Lanczos** (ARPACK, which `scipy.sparse.linalg.eigsh` calls): keep a small number of Ritz vectors, restart, and keep the Krylov space small. This is the practical choice when you need a few eigenpairs.

For the ground-state energy alone the ghosts are harmless: the lowest Ritz value is still correct. For spectral functions computed by continued fractions they are also harmless (the weights of ghost copies add up to the true weight). They matter when you count states.

### 10.5.4 Davidson and other alternatives

The Davidson method expands the subspace with a preconditioned residual $(\mathrm{diag}(H) - \theta)^{-1}(H - \theta)|\tilde\psi\rangle$. For diagonally dominant problems (quantum chemistry, strongly interacting Hubbard models at large $U$) it converges in fewer iterations than Lanczos, at the cost of storing the subspace. DMRG codes ([Chapter 12](ch12-dmrg-tensor-networks.md)) use Lanczos or Davidson for the local eigenproblem.

## 10.6 Dynamical correlation functions: continued fractions

We want, at $T=0$,

$$
G_{A}(z) = \langle \psi_0 | A^\dagger \frac{1}{z - (H - E_0)} A |\psi_0\rangle, \qquad z = \omega + i\eta,
\tag{10.14}
$$

whose imaginary part gives the spectral function $-\tfrac1\pi \text{Im}\,G_A(\omega + i0^+) = \sum_n |\langle n|A|\psi_0\rangle|^2\delta(\omega - E_n + E_0)$. Examples: $A = c_{\mathbf k\sigma}$ or $c^\dagger_{\mathbf k\sigma}$ (single-particle spectral function, ARPES/STM, [Chapter 3](ch03-greens-functions.md)) and $A = S^z_{\mathbf q}$ (dynamical structure factor, inelastic neutron scattering, [Chapter 32](ch32-spectroscopy.md)).

**Derivation.** Start Lanczos from $|v_0\rangle = A|\psi_0\rangle/\sqrt{\langle\psi_0|A^\dagger A|\psi_0\rangle}$. In the Lanczos basis $H$ is the tridiagonal $T$ of Eq. (10.12), and $G_A(z) = \|A\psi_0\|^2\, [(z + E_0 - T)^{-1}]_{00}$. The $(0,0)$ element of the inverse of a tridiagonal matrix follows from the Schur complement. Partition $M = z + E_0 - T$ into the first row/column and the rest, $M = \begin{pmatrix} m_{00} & b^T \\ b & M'\end{pmatrix}$ with $m_{00} = z + E_0 - \alpha_0$ and $b = (-\beta_1, 0, 0,\dots)^T$. The block inversion formula gives

$$
[M^{-1}]_{00} = \frac{1}{m_{00} - b^T M'^{-1} b} = \frac{1}{z + E_0 - \alpha_0 - \beta_1^2 [M'^{-1}]_{00}} .
$$

$M'$ has the same tridiagonal structure starting at $\alpha_1$, so we iterate:

$$
G_A(z) = \frac{\langle\psi_0|A^\dagger A|\psi_0\rangle}{z + E_0 - \alpha_0 - \dfrac{\beta_1^2}{z + E_0 - \alpha_1 - \dfrac{\beta_2^2}{z + E_0 - \alpha_2 - \cdots}}} .
\tag{10.15}
$$

This is `greens.continued_fraction` in `scslib`. A few comments:

* The first $2n$ frequency **moments** $\int \omega^p A(\omega)\,d\omega$ of the spectral function are reproduced exactly by the first $n$ levels of the fraction. In particular the zeroth moment is $\langle A^\dagger A\rangle$ and the first is $\langle A^\dagger (H - E_0) A\rangle = \|A\psi_0\|^2(\alpha_0 - E_0)$. The lab uses both as checks (static structure factor and f-sum rule).
* $n \approx 100$-$200$ levels are usually plenty; the ghosts of Section 10.5.3 are harmless here.
* The broadening $\eta$ is a presentation device. A finite cluster has a discrete spectrum; never interpret line shapes narrower than the level spacing. The **correction-vector** method computes $(z + E_0 - H)^{-1}A|\psi_0\rangle$ by solving a linear system at each $\omega$ and gives more accurate line shapes at a chosen $\omega$.
* The hole part of a Green's function ($A = c$ acting to the left in time) gives $\frac{1}{z + (H - E_0)}$; `greens.lanczos_green(..., sign=-1)` implements it.

## 10.7 Finite temperature: the finite-temperature Lanczos method

Full diagonalisation gives thermodynamics directly but is limited to $D \lesssim 5\times 10^4$. The **finite-temperature Lanczos method** (FTLM) of Jaklič and Prelovšek combines two ideas.

**(i) Stochastic trace.** For a random vector $|r\rangle$ with independent components of zero mean and unit variance (for example random phases), $\mathbb E[\langle r|X|r\rangle] = \text{Tr}\,X$, and the relative error of the average over $R$ vectors scales as $1/\sqrt{R\,D_{\rm eff}}$, where $D_{\rm eff} = Z/e^{-\beta E_0}$ counts the thermally accessible states. This is "quantum typicality": at high temperature a single random vector already gives a good trace.

**(ii) Lanczos quadrature.** Run $M$ Lanczos steps from $|r\rangle$; with Ritz values $\theta_j$ and Ritz vectors $|\phi_j\rangle$,

$$
\langle r|e^{-\beta H}|r\rangle \approx \sum_{j=0}^{M-1} e^{-\beta\theta_j}\,|\langle r|\phi_j\rangle|^2 ,
\tag{10.16}
$$

which is exact for any polynomial of degree $< 2M$ (Gauss quadrature). Together:

$$
Z \approx \frac{D}{R}\sum_{r=1}^{R}\sum_{j} e^{-\beta\theta^{(r)}_j}|\langle r|\phi^{(r)}_j\rangle|^2, \qquad
\langle O\rangle \approx \frac{1}{Z}\frac{D}{R}\sum_{r,j} e^{-\beta\theta^{(r)}_j}\langle r|\phi^{(r)}_j\rangle\langle\phi^{(r)}_j|O|r\rangle .
\tag{10.17}
$$

(For many symmetry sectors, sum Eq. (10.17) over sectors with the appropriate $D_s$.) FTLM works from infinite temperature down to the temperature where only a handful of states contribute; there the statistical error grows and one switches to the **low-temperature Lanczos method** (LTLM), which uses a symmetric form $\langle r|e^{-\beta H/2} O e^{-\beta H/2}|r\rangle$ to reduce fluctuations. FTLM has been applied to kagome clusters to compute the specific heat and susceptibility; the low-temperature part is sensitive to the many low-lying singlets discussed in Section 10.10.

## 10.8 Twisted boundary conditions

Thread a flux $\phi$ through the torus: $c_{j+L} = e^{i\phi}c_j$. Equivalently, multiply every hopping that crosses the boundary by $e^{\pm i\phi}$, or by a gauge transformation, multiply **every** hopping along the twisted direction by $e^{i\phi/L}$ (for spin models, $S^+_iS^-_{i+1} \to e^{i\phi/L}S^+_iS^-_{i+1}$). Three uses:

1. **Charge and spin stiffness.** The ground-state energy curvature $D_c = \frac{L}{2}\frac{\partial^2 E_0}{\partial\phi^2}\big|_{\phi=0}$ (up to convention-dependent factors) is the Drude weight. It distinguishes metals from insulators on a finite cluster (Kohn's criterion) and is how ED identifies the Mott transition ([Chapter 25](ch25-mott-physics.md)).
2. **More momenta.** A twist shifts the allowed momenta $k = (2\pi m + \phi)/L$. Scanning $\phi$ fills in a band structure on a small cluster.
3. **Twist averaging.** Averaging observables over $\phi$ (for fermions, over a grid of twists in each direction) suppresses shell effects of small metallic clusters, because it effectively replaces the discrete Fermi sea of the cluster by the continuum one. It is especially useful at van Hove fillings of kagome metals, where an untwisted 12- or 27-site cluster may or may not contain the M points depending on its shape.

For a twist to be compatible with translation symmetry it must be distributed uniformly as above; the Bloch construction then goes through unchanged with the twisted $H$.

## 10.9 Finite-size scaling

ED numbers mean nothing without an extrapolation strategy. The main laws:

* **Gapped phases:** energies per site converge exponentially, $e(L) = e_\infty + O(e^{-L/\xi})$. Gaps also converge exponentially once $L \gg \xi$.
* **1D critical (Luttinger liquid / CFT) systems:** on a ring of length $L$ with velocity $v$ and central charge $c$,

    $$
    \frac{E_0(L)}{L} = e_\infty - \frac{\pi c\, v}{6 L^2} + \dots, \qquad \Delta(L) \propto \frac{2\pi v\, x}{L},
    \tag{10.18}
    $$

    with $x$ a scaling dimension. For the Heisenberg chain $v = \pi J/2$, $c = 1$, so the correction is $-\pi^2 J/(12L^2)$, and there are logarithmic corrections from a marginal operator. The lab checks this.
* **Continuous-symmetry breaking in 2D (e.g. the square-lattice Néel state):** the lowest level of each total spin $S$ forms the **Anderson tower of states**, $E_0(S) - E_0(0) \approx \frac{S(S+1)}{2\chi N}$, with $\chi$ the uniform susceptibility per site; the energy per site goes as $e_\infty - a/N^{3/2}$, and the order parameter squared approaches its limit as $1/\sqrt N$. Seeing a tower with the right symmetry quantum numbers is the ED signature of magnetic order (Bernu, Lhuillier and Pierre for the triangular lattice).
* **Spin liquids:** a gapped $\mathbb Z_2$ liquid on a torus has a fourfold (topological) ground-state degeneracy that becomes exact exponentially fast; a gapless Dirac spin liquid has gaps scaling as $1/L$ with specific quantum numbers. On accessible sizes these are hard to distinguish.

!!! warning "Common mistake"
    Extrapolating a gap linearly in $1/N$ from three clusters of different shapes. Different clusters have different symmetries and different numbers of nearest-neighbour hexagons, triangles, loops winding around the torus... The scatter between shapes is often larger than the trend. Always show all clusters and fit only within a family with comparable geometry.

## 10.10 What ED tells us about the kagome Heisenberg antiferromagnet

The nearest-neighbour spin-$\tfrac12$ kagome Heisenberg antiferromagnet (KHAF), $H = J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j$, is the model behind herbertsmithite ZnCu$_3$(OH)$_6$Cl$_2$ and related minerals ([Chapter 23](ch23-frustration.md), [Chapter 24](ch24-spin-liquids.md)). Statements that are firmly established by ED:

1. **No conventional order on accessible clusters.** Spin-spin correlations decay rapidly with distance, and there is no Anderson tower of states with the quantum numbers of the $\mathbf q = 0$ or $\sqrt3\times\sqrt3$ 120° states (Lecheminant *et al.* 1997; Waldtmann *et al.* 1998).
2. **An anomalous number of singlets below the first triplet.** On the 36-site cluster there are well over a hundred singlet levels inside the singlet-triplet gap, and the number grows with $N$ much faster than for an ordered magnet (Waldtmann *et al.* 1998). Whether this signals a valence-bond crystal, a gapless spin liquid or simply a very small singlet gap is not settled by ED alone. The lab reproduces the qualitative feature already at 12 and 18 sites.
3. **Ground-state energy per site** of large clusters is close to $-0.438J$ (36 sites; Läuchli, Sudan and Sørensen 2011 extended ED to larger clusters, and Läuchli, Sudan and Moessner 2019 analysed a 48-site spectrum). These energies agree with DMRG on wide cylinders to the third decimal ([Chapter 12](ch12-dmrg-tensor-networks.md)).
4. **The spin gap is small and strongly cluster-dependent.** Finite-cluster gaps of order $0.1$-$0.2\,J$ are typical of 36-48 sites; ED cannot decide between a small finite gap and a gapless state.

What ED does **not** settle: the nature of the ground state in the thermodynamic limit. DMRG on cylinders (Yan, Huse and White 2011; Depenbrock, McCulloch and Schollwöck 2012) found evidence for a gapped $\mathbb Z_2$ spin liquid, while later DMRG (He, Zaletel, Oshikawa and Pollmann 2017) and tensor-network work (Liao *et al.* 2017) argued for a gapless $U(1)$ Dirac spin liquid; the 48-site ED of Läuchli *et al.* (2019) favours neither cleanly and discusses alternatives. Treat this as an open problem, and check the latest literature.

!!! example "Kagome check: why ED stays relevant"
    The low-lying spectrum of a 36- or 42-site cluster resolved by momentum and point-group irrep is a fingerprint against which field theories make sharp predictions (for example, the quantum numbers of monopole excitations of the Dirac spin liquid on a torus). That comparison is only possible with ED, and it is a natural research direction for a reader who can write a symmetry-adapted code (see the research project).

## 10.11 Worked examples

### Worked example 10.1 — The two-site Hubbard model by symmetries

Two sites, $H = -t\sum_\sigma(c^\dagger_{1\sigma}c_{2\sigma} + {\rm h.c.}) + U\sum_i n_{i\uparrow}n_{i\downarrow}$, at half filling with $S^z = 0$. Basis (modes $1\uparrow = 0$, $2\uparrow = 1$, $1\downarrow = 2$, $2\downarrow = 3$, creation operators ordered by mode):

$$
|1\rangle = c^\dagger_{1\uparrow}c^\dagger_{1\downarrow}|0\rangle,\;
|2\rangle = c^\dagger_{2\uparrow}c^\dagger_{2\downarrow}|0\rangle,\;
|3\rangle = c^\dagger_{1\uparrow}c^\dagger_{2\downarrow}|0\rangle,\;
|4\rangle = c^\dagger_{2\uparrow}c^\dagger_{1\downarrow}|0\rangle .
$$

**Step 1 (matrix elements).** $c^\dagger_{2\downarrow}c_{1\downarrow}|1\rangle$: mode of $1\downarrow$ is 2, of $2\downarrow$ is 3; Eq. (10.3) counts occupied modes strictly between 2 and 3: none, sign $+$, result $|3\rangle$. So $\langle 3|H|1\rangle = -t$. Similarly $c^\dagger_{2\uparrow}c_{1\uparrow}|1\rangle$: modes 0 and 1, nothing between: gives $c^\dagger_{2\uparrow}c^\dagger_{1\downarrow}|0\rangle = |4\rangle$, element $-t$. By the same rule every hopping element is $-t$.

**Step 2 (inversion symmetry).** The site exchange $P: 1\leftrightarrow 2$ maps $|1\rangle\leftrightarrow|2\rangle$ and $|3\rangle = c^\dagger_{1\uparrow}c^\dagger_{2\downarrow}|0\rangle \to c^\dagger_{2\uparrow}c^\dagger_{1\downarrow}|0\rangle = |4\rangle$ (already in mode order, no sign). Its eigenstates are $|\pm_d\rangle = (|1\rangle \pm |2\rangle)/\sqrt2$ and $|\pm_s\rangle = (|3\rangle \pm |4\rangle)/\sqrt2$.

**Step 3 (blocks).** With all four hopping elements equal to $-t$:

$$
\langle +_s|H|+_d\rangle = \tfrac12\,(4)(-t) = -2t, \qquad
\langle -_s|H|-_d\rangle = \tfrac12\,(-t + t + t - t) = 0 .
$$

The odd sector is diagonal: $E = U$ for $|-_d\rangle$ and $E = 0$ for $|-_s\rangle = (c^\dagger_{1\uparrow}c^\dagger_{2\downarrow} + c^\dagger_{1\downarrow}c^\dagger_{2\uparrow})|0\rangle/\sqrt2$, the $S^z = 0$ member of the triplet. The even sector is

$$
H_+ = \begin{pmatrix} U & -2t \\ -2t & 0\end{pmatrix}, \qquad E_\pm = \frac{U \pm \sqrt{U^2 + 16t^2}}{2} .
$$

**Step 4 (check).** For $U \gg t$, $E_- \approx -4t^2/U = -J$ with $J = 4t^2/U$: the singlet lies $J$ below the triplet at $E = 0$, exactly as in the Heisenberg dimer $J\,\mathbf S_1\cdot\mathbf S_2$ (singlet $-3J/4$, triplet $+J/4$). ✓

### Worked example 10.2 — The four-site Heisenberg ring by momentum

$L = 4$, $S^z = 0$: six states. Orbits under $T$: $\{0011, 0110, 1100, 1001\}$ (representative $0011 = 3$, period 4) and $\{0101, 1010\}$ (representative $0101 = 5$, period 2). Allowed momenta: orbit 3 at all $k = 0, \pi/2, \pi, 3\pi/2$; orbit 5 only where $2k \in 2\pi\mathbb Z$, i.e. $k = 0, \pi$.

* Diagonal: $3 = 0011$ has two antiparallel bonds and two parallel ones: $J(2\cdot\frac14 - 2\cdot\frac14) = 0$. $5 = 0101$: four antiparallel bonds, $-J$.
* Off-diagonal from $a = 5$: flipping any of the four bonds of $0101$ gives a state in orbit 3, each reached from the representative by some $l$. Flipping bond $(0,1)$ gives $0110 = 6 = T^1(0011)$... we need $l$ with $T^l\,6 = 3$: $T^3\,6 = 3$, so $l = 3$. Going round the four bonds gives $l = 3, 0, 1, 2$ (one each). With Eq. (10.7):

$$
\langle 3,k|H|5,k\rangle = \frac J2\sqrt{\frac{2}{4}}\sum_{l=0}^{3}e^{-ikl} = \frac{J}{2\sqrt2}\cdot 4\,\delta_{k,0} .
$$

* Flipping the two antiparallel bonds of the representative $0011$, namely $(1,2)$ and $(3,0)$, gives $0101$ ($l = 0$) and $1010$ ($l = 1$), both in orbit 5, so $\langle 5,k|H|3,k\rangle = \frac J2\sqrt{\frac42}(1 + e^{-ik})$, which equals $\sqrt2 J$ at $k=0$ (Hermiticity check ✓) and vanishes at $k = \pi$. Orbit 3 never connects to itself.
* $k = 0$: $H(0) = \begin{pmatrix} 0 & \sqrt2 J \\ \sqrt2 J & -J\end{pmatrix}$, eigenvalues from $\lambda^2 + J\lambda - 2J^2 = 0$: $\lambda = J, -2J$.
* $k = \pi$: $H(\pi) = \mathrm{diag}(0, -J)$. $k = \pm\pi/2$: only orbit 3 is allowed, $H = (0)$.

The ground state $E_0 = -2J$ is at $k = 0$ ($L/2 = 2$ even, Marshall ✓), $E_0/L = -0.5J$. The six eigenvalues $\{-2J, -J, 0, 0, 0, J\}$ are two singlets ($-2J$ at $k=0$, $0$ at $k=\pi$), the $S^z=0$ members of three triplets ($-J$ at $k = \pi$, $0$ at $k = \pm\pi/2$) and the quintet ($J$ at $k=0$; it is the ferromagnetic state with energy $4\cdot J/4$). Counting: $2 + 3\cdot 3 + 5 = 16 = 2^4$ ✓. The sum of the eigenvalues, $-2J$, equals the trace of the block (the two Néel states contribute $-J$ each, the other four zero) ✓.

### Worked example 10.3 — Two Lanczos steps by hand

Take $H = J(\mathbf S_1\cdot\mathbf S_2 + \mathbf S_2\cdot\mathbf S_3)$ (open three-site chain), $S^z = \tfrac12$, start from $|v_0\rangle = |{\uparrow\downarrow\uparrow}\rangle$. In this block $\{|{\downarrow\uparrow\uparrow}\rangle, |{\uparrow\downarrow\uparrow}\rangle, |{\uparrow\uparrow\downarrow}\rangle\}$:

$$
H = J\begin{pmatrix} 0 & \tfrac12 & 0\\ \tfrac12 & -\tfrac12 & \tfrac12 \\ 0 & \tfrac12 & 0\end{pmatrix}.
$$

**Step 1.** $\alpha_0 = \langle v_0|H|v_0\rangle = -J/2$. $H|v_0\rangle - \alpha_0|v_0\rangle = \tfrac J2(|{\downarrow\uparrow\uparrow}\rangle + |{\uparrow\uparrow\downarrow}\rangle)$, norm $\beta_1 = J/\sqrt2$, $|v_1\rangle = (|{\downarrow\uparrow\uparrow}\rangle + |{\uparrow\uparrow\downarrow}\rangle)/\sqrt2$.

**Step 2.** $H|v_1\rangle = \tfrac{J}{\sqrt2}|v_0\rangle$, so $\alpha_1 = 0$ and $H|v_1\rangle - \alpha_1|v_1\rangle - \beta_1|v_0\rangle = 0$: $\beta_2 = 0$, the Krylov space closed (the third state $|{\downarrow\uparrow\uparrow}\rangle - |{\uparrow\uparrow\downarrow}\rangle$ is odd under reflection and decouples). $T_2 = \begin{pmatrix} -J/2 & J/\sqrt2 \\ J/\sqrt2 & 0\end{pmatrix}$, eigenvalues $\frac{-J/2 \pm \sqrt{J^2/4 + 2J^2}}{2} = \frac{-J \pm 3J}{4}$: $E_0 = -J$ (the $S=\tfrac12$ ground state) and $E = J/2$ (a member of the $S = 3/2$ quartet, energy $J(\tfrac14+\tfrac14)$). ✓ Lanczos found the exact answer in the symmetric sector in two steps because $|v_0\rangle$ was reflection-even: the starting vector automatically restricts Lanczos to its symmetry sector.

## Lab 10 — Momentum-resolved ED, Lanczos and the kagome antiferromagnet

Run from the repository root:

```bash
python3 code/labs/ch10_exact_diagonalisation.py
```

It runs in about 17 s of CPU time on one core and writes four figures to `docs/figures/ch10/`. The script contains no black boxes: the translation-symmetry code (orbits, representatives, periods, Bloch states, Eq. (10.7) and the fermionic sign Eq. (10.8)) is written out in about 150 lines.

**Part A — Heisenberg ring with translations.** The class `TranslationBasis` computes for every basis state its representative, the number of translations $l$ that reach it, and for every representative its period $R$ and the sign $\sigma_R$. `heisenberg_k_block` assembles $H(k)$ with Eq. (10.7). First check: for $L = 12$ the union of the 12 momentum blocks (924 states in total) reproduces the full $S^z = 0$ spectrum to $10^{-10}$. Then the production run, $L = 20$: the $S^z = 0$ block of dimension 184 756 splits into 9252 orbits, and the block dimensions for $m = 0,\dots,10$ are

```text
[9252, 9225, 9250, 9225, 9250, 9226, 9250, 9225, 9250, 9225, 9252]
```

(close to $184756/20 = 9238$, but not equal: orbits with period $R < L$ are allowed only at some $k$). The printed results:

```text
ground state: E0 = -8.9043865299, E0/L = -0.44521933, momentum k = 2pi*0/20
Bethe ansatz (L -> inf): e = 1/4 - ln 2 = -0.44314718
with CFT correction -pi^2/(12 L^2): -0.44520335  (log corrections remain)
lowest triplet at k = 2pi*10/20, gap = 0.217946
```

The ground state sits at $k=0$ as the Marshall rule predicts for $L/2 = 10$ even, and the energy per site agrees with Eq. (10.18) to $1.6\times10^{-5}$. The triplet gap $0.218J$ at $k=\pi$ is a finite-size gap; it closes as $\sim 1/L$ (with logarithmic corrections) because the chain is critical.

![Lowest singlet and triplet levels per momentum](../figures/ch10/heisenberg_ring_k_spectrum.png)

The figure shows the lowest $S^z = 0$ and $S^z = 1$ level in every momentum sector against the des Cloizeaux-Pearson dispersion $\frac\pi2|\sin k|$ (lower edge of the two-spinon continuum) and the upper edge $\pi|\sin(k/2)|$. Already at $L = 20$ the lowest triplets follow the lower edge to within a few per cent.

**Part B — Hubbard ring with translations.** The same machinery with the sign of Eq. (10.8). On $L = 6$, $U = 4t$ at half filling the union of the six blocks (400 states) equals the plain ED spectrum: the fermionic signs are right. On $L = 10$ (full dimension 63 504) the lowest energy per sector $m = 0,\dots,5$ is

```text
[-5.834323 -5.068065 -4.534224 -4.421963 -4.775595 -5.434855]
ground state E0 = -5.83432264 (E0/L = -0.583432) at k = 2pi*0/10
```

With $N_\sigma = 5$ electrons per spin (odd) the non-interacting Fermi sea is a closed shell and the ground state has $k=0$, as asserted.

**Part C — Lanczos convergence and ghosts.** A home-made Lanczos is run on the $k = 0$ block of the $L=20$ ring (dimension 9252) with and without full reorthogonalisation.

```text
plain Lanczos reaches |E - E0| < 1e-10 after 29 steps
copies of E0 among Ritz values after 260 plain steps: 6
copies of E0 among Ritz values after 140 reorthogonalised steps: 1
```

![Lanczos convergence and ghosts](../figures/ch10/lanczos_convergence.png)

Left: the error of the lowest Ritz value falls exponentially and is identical with and without reorthogonalisation; the ground-state energy is never spoiled by the loss of orthogonality. Right: the number of Ritz values within $10^{-8}$ of $E_0$. Without reorthogonalisation a new copy of $E_0$ appears every few tens of steps after convergence; these are the ghosts of Section 10.5.3. With full reorthogonalisation there is exactly one.

**Part D — dynamical structure factor.** The $k=0$ ground state is embedded in the full $S^z=0$ basis using $\langle s|b,k\rangle = e^{ikl}/\sqrt{R_b}$, $S^z_q$ is applied, the result is projected onto the momentum-$q$ block and a continued fraction (Eq. 10.15) gives $S^{zz}(q,\omega)$:

```text
q/pi    S(q) = <S^z_-q S^z_q>    lowest pole w_min    (pi/2) sin q
 0.10      0.02828              0.49681          0.48540
 0.50      0.16994              1.66797          1.57080
 0.90      0.55715              0.68596          0.48540
 1.00      1.14470              0.21795          0.00000
zeroth moment: max |weight - sum_r e^(iqr) <S^z_0 S^z_r>| = 6.94e-16
f-sum rule: max |first moment - (-(2/3)(1-cos q) E0/L)| = 3.31e-14
```

![Dynamical structure factor of the L=20 Heisenberg ring](../figures/ch10/heisenberg_Sqw.png)

The weight lives between the lower edge $\frac\pi2\sin q$ and the upper edge $\pi\sin(q/2)$ of the two-spinon continuum, and piles up at $q = \pi$ (the static structure factor $S(\pi) = 1.14$ grows logarithmically with $L$). The two sum rules are satisfied to machine precision, and the lowest pole at $q=\pi$ equals the triplet gap of Part A, an internal consistency check between two different codes paths.

**Part E — kagome Heisenberg antiferromagnet.** The $2\times2$ (12-site, 24 bonds) and $3\times2$ (18-site, 36 bonds) kagome tori from `lattices.kagome().cluster`. A vectorised Hamiltonian builder (checked against `fock.heisenberg_hamiltonian` on 12 sites) makes the 18-site blocks ($\binom{18}{9} = 48620$ and $\binom{18}{10} = 43758$) quick:

```text
N = 12 (2x2 torus, 24 bonds): E0/N = -0.453740 J, spin gap = 0.382668 J, singlets below triplet (excluding GS) = 6
N = 18 (3x2 torus, 36 bonds): E0/N = -0.447126 J, spin gap = 0.284567 J, singlets below triplet (excluding GS) = 13
```

![Low-lying spectra of 12- and 18-site kagome clusters](../figures/ch10/kagome_spectra.png)

Three things to notice. (i) $E_0/N$ decreases in magnitude with $N$ towards the large-cluster value $\approx -0.438J$; small clusters overbind because short loops around the torus favour particular singlet coverings. (ii) The spin gap also decreases with $N$. (iii) Already on these tiny clusters there are 6 and 13 singlets between the ground state and the first triplet, the small-cluster precursor of the famous singlet "sea" of the 36-site cluster. Do not over-interpret these numbers: the $2\times 2$ torus is so small that a hexagon wraps around it, and the $3\times2$ cluster lacks the full hexagonal symmetry. They are the starting point for the research project below, not results.

!!! tip "Try this"
    1. Change `bonds` in Part E to include a second-neighbour coupling $J_2$ (use `cl = kag.cluster(Lc, t={1: 1.0, 2: 1.0})` and `cl["bonds"][2]`) and follow the number of singlets below the triplet as $J_2$ goes from $-0.2J$ to $+0.2J$.
    2. Add a twist $e^{i\phi/L}$ to the spin-flip terms of `heisenberg_k_block` and compute the spin stiffness of the $L = 20$ ring from $\partial^2E_0/\partial\phi^2$.
    3. In Part C, replace full reorthogonalisation by selective reorthogonalisation against the converged Ritz vector only, and check that the ghosts disappear at a fraction of the cost.

## Quiz

**Q1 (single answer).** The $S^z=0$ block of a 36-site spin-$\tfrac12$ cluster with 36 translations and a point group of order 12 has, in the largest symmetry sector, a dimension closest to

- **A.** $2.5\times10^{6}$
- **B.** $2\times10^{7}$
- **C.** $2\times10^{9}$
- **D.** $9\times10^{9}$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\binom{36}{18} = 9.08\times10^{9}$.
    2. Translations divide by about 36: $2.5\times10^{8}$.
    3. The point group divides by about 12: $2.1\times10^{7}$. Spin inversion would give another factor 2.
    4. A ignores neither factor correctly; C and D forget the point group or both symmetries.

**Q2 (multiple answers).** Which statements about the momentum-block construction are correct?

- **A.** Every representative appears in every momentum sector.
- **B.** A representative with period $R$ appears (for spins) only at momenta with $kR \in 2\pi\mathbb Z$.
- **C.** The matrix element between Bloch states contains $\sqrt{R_a/R_b}$.
- **D.** For fermions, a translation can produce a minus sign that changes which momenta a given orbit contributes to.

??? success "Answer and line-by-line reasoning"
    **B, C and D.**

    1. A is false: Eq. (10.6) removes orbits with $e^{-ikR}\sigma_R \neq 1$.
    2. B is Eq. (10.6) with $\sigma = 1$.
    3. C follows from the norms $\mathcal N = L^2/R$ in Eq. (10.7).
    4. D: with $\sigma_R = -1$ the allowed momenta shift by $\pi/R$; e.g. an orbit of period $R = L$ with $\sigma_L = -1$ is allowed at $k = (2\pi m + \pi)/L$, not at $k = 2\pi m/L$.

**Q3 (single answer).** Lanczos is started from a vector that is exactly orthogonal to the true ground state because of a symmetry (e.g. it lives in the wrong momentum sector). In exact arithmetic the lowest Ritz value converges to

- **A.** the ground-state energy anyway
- **B.** the lowest energy in the symmetry sector of the start vector
- **C.** the average of the two lowest levels
- **D.** nothing: Lanczos breaks down

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\mathcal K_n$ is spanned by $H^m|v_0\rangle$, and $H$ preserves the symmetry sector, so the whole Krylov space lies in that sector.
    2. The Ritz values are variational in that sector and converge to its lowest level.
    3. In floating point, rounding can eventually introduce a tiny component of the true ground state and the true $E_0$ may appear after many iterations; this is another reason to block-diagonalise explicitly rather than rely on luck.

**Q4 (multiple answers).** Ghost eigenvalues in plain Lanczos

- **A.** are spurious copies of eigenvalues that have already converged
- **B.** shift the converged ground-state energy by $O(\sqrt{\epsilon_{\rm mach}})$
- **C.** appear because orthogonality is lost along converged Ritz vectors
- **D.** spoil the counting of degeneracies

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A and C: Paige's theorem; the lab shows copies of $E_0$ appearing after convergence.
    2. B is false: the lab's left panel is identical with and without reorthogonalisation; the ghost sits on top of the true value.
    3. D: a ghost looks like an exact degeneracy and can be mistaken for physics.

**Q5 (single answer).** The Kaniel-Paige bound says the error of the lowest Ritz value after $n$ steps decreases roughly as

- **A.** $e^{-2n\gamma}$
- **B.** $e^{-4n\sqrt\gamma}$
- **C.** $1/n^2$
- **D.** $e^{-n}$ independent of the spectrum

??? success "Answer and line-by-line reasoning"
    **B.**

    1. With $\gamma = (E_1 - E_0)/(E_{\max} - E_1)$, Eq. (10.13) gives $1/C_{n-1}(1+2\gamma)^2$.
    2. For large $n$, $C_{n-1}(1+2\gamma) \approx \frac12 e^{2(n-1)\,\text{arccosh}(1+2\gamma)}$ and $\text{arccosh}(1+2\gamma) \approx 2\sqrt\gamma$.
    3. So the error goes as $e^{-4n\sqrt\gamma}$. A is the power method.

**Q6 (single answer).** The continued fraction built from $n$ Lanczos levels started at $A|\psi_0\rangle$ reproduces exactly

- **A.** the first $n$ poles of the spectral function
- **B.** the first $2n$ frequency moments of the spectral function
- **C.** the spectral function at $\omega = 0$
- **D.** nothing exactly; it is an approximation from the first step

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The moments are $\mu_p = \langle v_0|(H - E_0)^p|v_0\rangle\|A\psi_0\|^2$.
    2. $\langle v_0|H^p|v_0\rangle = [T^p]_{00}$ for the infinite tridiagonal matrix; for $p \le 2n-1$ only the first $n$ rows/columns of $T$ enter (a path of length $p$ starting and ending at 0 cannot go further than $p/2$ steps away).
    3. So the truncated fraction has the exact moments $\mu_0,\dots,\mu_{2n-1}$. The lab checks $\mu_0$ and $\mu_1$.

**Q7 (multiple answers).** On the $L = 20$ Heisenberg ring the $S^z = 0$ block has 184 756 states and the $k=0$ block 9252. Which statements are right?

- **A.** $9252 > 184756/20$ because orbits with short periods are counted in fewer sectors.
- **B.** The $k = 0$ block contains all orbits, including those with period $R < 20$.
- **C.** The $k = \pi$ block has the same dimension as $k=0$ by accident.
- **D.** Summing the block dimensions over all 20 momenta gives 184 756.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. B: at $k=0$ the condition $kR \in 2\pi\mathbb Z$ holds for any $R$.
    2. A: short-period orbits contribute only $R$ states to the total but appear in $k=0$; so $k=0$ is above average.
    3. D: the momentum blocks are a decomposition of the $S^z = 0$ space; each orbit of period $R$ contributes to exactly $R$ momenta.
    4. C is false as stated: $k=\pi$ also accepts every even period, and for $L = 20$ all short periods ($R = 2, 4, 10$) are even, so the two dimensions agree for a reason, not by accident.

**Q8 (single answer).** On a 2D cluster with a Néel-ordered ground state in the thermodynamic limit, the lowest energy in each total-spin sector behaves as

- **A.** $E_0(S) - E_0(0) \propto S/N$
- **B.** $E_0(S) - E_0(0) \propto S(S+1)/N$
- **C.** $E_0(S) - E_0(0) \propto S^2/\sqrt N$
- **D.** $E_0(S) - E_0(0)$ independent of $N$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The order parameter of a finite system rotates as a quantum rotor with moment of inertia $I = \chi N$.
    2. A rotor has $E(S) = S(S+1)/(2I)$.
    3. This tower of states collapses as $1/N$, faster than the magnon gap $\propto 1/\sqrt N$, which is how ED identifies order.

**Q9 (multiple answers).** Twisted boundary conditions are useful because

- **A.** the second derivative of $E_0$ with respect to the twist gives a stiffness (Drude weight)
- **B.** they allow momenta not on the cluster's reciprocal grid
- **C.** averaging over twists reduces shell effects in small metallic clusters
- **D.** they remove the fermion sign problem

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: Kohn's formula for the Drude weight.
    2. B: $k = (2\pi m + \phi)/L$.
    3. C: twist averaging samples the continuum Fermi sea.
    4. D is unrelated: ED has no sign problem, and in QMC twists usually make it worse.

**Q10 (single answer).** On the 18-site kagome cluster the lab finds 13 eigenvalues in the $S^z = 0$ block between $E_0$ and the lowest $S^z = 1$ eigenvalue. These levels are

- **A.** certainly singlets
- **B.** certainly triplets
- **C.** a mixture of singlets and quintets
- **D.** ghosts

??? success "Answer and line-by-line reasoning"
    **A.**

    1. A level with $S \ge 1$ has members in every $S^z$ block with $|S^z|\le S$, at the same energy (SU(2) symmetry, zero field).
    2. Every level with $S\ge1$ therefore appears in the $S^z = 1$ block, whose lowest eigenvalue is above these 13 levels.
    3. So they must have $S = 0$. D is excluded because `eigsh` (implicitly restarted Lanczos) does not produce ghosts.

**Q11 (multiple answers).** Which statements about the kagome Heisenberg antiferromagnet are established by ED?

- **A.** Accessible clusters show no tower of states of a 120° ordered state.
- **B.** There are many singlets below the first triplet on the 36-site cluster.
- **C.** ED has proven that the ground state is a gapped $\mathbb Z_2$ spin liquid.
- **D.** The energy per site on the largest clusters is close to $-0.438J$.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A and B: Lecheminant *et al.* (1997), Waldtmann *et al.* (1998).
    2. D: 36-48-site ED (Läuchli and coworkers), consistent with DMRG.
    3. C is false: the nature of the ground state is debated between gapped $\mathbb Z_2$ and gapless Dirac spin liquids; ED alone cannot decide.

**Q12 (single answer).** You add a Dzyaloshinskii-Moriya interaction $\mathbf D_{ij}\cdot(\mathbf S_i\times\mathbf S_j)$ with $\mathbf D \parallel \hat z$ to the kagome model. Which conserved quantity survives?

- **A.** total $\mathbf S^2$
- **B.** total $S^z$
- **C.** spin inversion at $S^z = 0$ combined with nothing else
- **D.** none of the spin quantum numbers

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $D^z(S^x_iS^y_j - S^y_iS^x_j) = \frac{i D^z}{2}(S^+_iS^-_j - S^-_iS^+_j)$ conserves $S^z_i + S^z_j$.
    2. It breaks SU(2), so A fails.
    3. Under spin inversion ($S^\pm \to S^\mp$) this term changes sign, so C alone fails; it can be combined with a spatial reflection that reverses $\mathbf D$.

## Practice problems

### Problem 10.1 — Lin table by hand  (difficulty: ★☆☆)

Build the Lin tables for $N = 4$ spins with $N_\uparrow = 2$, splitting into high bits (sites 2, 3) and low bits (sites 0, 1). Give $J_h$, $J_l$ and check that the index of $1010_2$ is correct.

??? success "Solution (line by line)"
    **Step 1.** Basis in increasing order: $0011=3$, $0101=5$, $0110=6$, $1001=9$, $1010=10$, $1100=12$, indices 0 to 5.

    **Step 2.** Group by the high half $s_h = s \gg 2$: $s_h = 0$ ($00$): low half must have 2 bits: $\{11\}$, one state. $s_h = 1$ ($01$) and $s_h = 2$ ($10$): low half has one bit: $\{01, 10\}$, two states each. $s_h = 3$: low half $00$, one state.

    **Step 3.** $J_h[s_h]$ = number of basis states with smaller high half: $J_h[0] = 0$, $J_h[1] = 1$, $J_h[2] = 3$, $J_h[3] = 5$.

    **Step 4.** $J_l[s_l]$ = rank of $s_l$ among low words with the same popcount: $J_l[00] = 0$, $J_l[01] = 0$, $J_l[10] = 1$, $J_l[11] = 0$.

    **Step 5.** $1010_2$: $s_h = 10_2 = 2$, $s_l = 10_2$; index $= J_h[2] + J_l[10] = 3 + 1 = 4$. In the list, $10$ is at position 4. ✓

    $$
    \boxed{J_h = (0,1,3,5),\quad J_l = (0,0,1,0),\quad \text{index}(1010_2) = 4}
    $$

    Sanity check: the largest index is $J_h[3] + J_l[00] = 5 = D - 1$. ✓

### Problem 10.2 — Orbit counting  (difficulty: ★☆☆)

For the $L = 6$ ring at $S^z = 0$ ($\binom63 = 20$ states), list the orbits and their periods and give the dimension of each momentum block $k = 2\pi m/6$.

??? success "Solution (line by line)"
    **Step 1.** A period $R$ must divide 6 and a state of period $R$ is made of $6/R$ copies of an $R$-bit pattern with $3R/6 = R/2$ up spins: $R \in \{2, 6\}$ ($R = 1, 3$ would need half-integer counts).

    **Step 2.** $R = 2$: pattern $01$ repeated: $010101$ and $101010$, one orbit of size 2.

    **Step 3.** The remaining $20 - 2 = 18$ states form orbits of size 6: three orbits (representatives $000111$, $001011$, $001101$).

    **Step 4.** Momentum blocks: an $R=6$ orbit contributes to every $m$; the $R=2$ orbit contributes when $2k\in2\pi\mathbb Z$, i.e. $m = 0, 3$.

    $$
    \boxed{\dim H(k) = (4, 3, 3, 4, 3, 3)\quad \text{for } m = 0,\dots,5}
    $$

    Check: $4+3+3+4+3+3 = 20$. ✓

### Problem 10.3 — The fermionic translation sign  (difficulty: ★★☆)

(a) Using Eq. (10.8), show that $T^L = 1$ on every $n$-particle basis state of a ring of genuine fermions, so the many-body momenta are $k = 2\pi m/L$ for any $n$. (b) A spin-$\tfrac12$ XY ring, $H = \frac J2\sum_{j=0}^{L-1}(S^+_jS^-_{j+1} + {\rm h.c.})$ with $j+1$ taken mod $L$, is mapped to fermions by Jordan-Wigner, $S^+_j = c^\dagger_j\,e^{i\pi\sum_{l<j}n_l}$. Show that the boundary bond becomes $-\frac J2(-1)^{N}(c^\dagger_{L-1}c_0 + {\rm h.c.})$ and conclude which boundary condition the fermions see.

??? success "Solution (line by line)"
    **Step 1.** One application of $T$ moves every particle one site to the right. Only a particle on site $L-1$ crosses the boundary, and then Eq. (10.8) gives a sign $(-1)^{n-1}$.

    **Step 2.** In $L$ applications every one of the $n$ particles crosses the boundary exactly once and returns to its starting site, so the state is unchanged and the accumulated sign is

    $$
    T^L = \big[(-1)^{n-1}\big]^{n} = (-1)^{n(n-1)} = +1,
    $$

    because $n(n-1)$ is even. Hence the eigenvalues $e^{ik}$ of $T$ satisfy $e^{ikL} = 1$: $k = 2\pi m/L$ for every $n$.

    **Step 3.** For (b), on the boundary bond $S^+_{L-1}S^-_0 = c^\dagger_{L-1}e^{i\pi\sum_{l<L-1}n_l}c_0$. Acting on a state with $N$ fermions, after $c_0$ removes one fermion from site 0 and given that site $L-1$ must be empty for $c^\dagger_{L-1}$, the string counts the remaining $N - 1$ fermions:

    $$
    S^+_{L-1}S^-_0 = (-1)^{N-1}c^\dagger_{L-1}c_0 .
    $$

    **Step 4.** The bulk bonds give $S^+_jS^-_{j+1} = c^\dagger_jc_{j+1}$ (no fermion between neighbours). Comparing the boundary term with a bulk term $c^\dagger_{L-1}c_L$ defines $c_L \equiv (-1)^{N-1}c_0$:

    $$
    \boxed{c_L = -(-1)^{N}c_0:\ \text{periodic for odd } N,\ \text{antiperiodic for even } N}
    $$

    **Check and lesson.** For genuine fermions (Hubbard rings, part a) no such twist appears; the signs of Eq. (10.8) are exactly what keeps $T^L = 1$. The $N$-dependent twist belongs to spin models written as fermions. Confusing the two is a classic source of wrong momenta; the lab's 6-site Hubbard check catches it.

### Problem 10.4 — The f-sum rule for the Heisenberg chain  (difficulty: ★★☆)

For $H = J\sum_i \mathbf S_i\cdot\mathbf S_{i+1}$ on a ring and $S^z_q = L^{-1/2}\sum_j e^{-iqj}S^z_j$, prove $\int_0^\infty \omega\,S^{zz}(q,\omega)\,d\omega = -\frac23(1-\cos q)\frac{E_0}{L}$, the identity checked in the lab.

??? success "Solution (line by line)"
    **Step 1.** With $S^{zz}(q,\omega) = \sum_n|\langle n|S^z_q|0\rangle|^2\delta(\omega - E_n + E_0)$,

    $$
    f(q) \equiv \int\omega S^{zz}d\omega = \langle 0|S^z_{-q}(H - E_0)S^z_q|0\rangle = \langle 0|S^z_{-q}[H, S^z_q]|0\rangle,
    $$

    using $(S^z_q)^\dagger = S^z_{-q}$ and $H|0\rangle = E_0|0\rangle$.

    **Step 2.** Expand the double commutator and use $H|0\rangle = E_0|0\rangle$:

    $$
    \langle[[S^z_{-q},H],S^z_q]\rangle = \langle S^z_{-q}(H-E_0)S^z_q\rangle + \langle S^z_{q}(H-E_0)S^z_{-q}\rangle = f(q) + f(-q) = 2f(q),
    $$

    where $f(-q) = f(q)$ by reflection symmetry. So $f = \tfrac12\langle[[S^z_{-q},H],S^z_q]\rangle$.

    **Step 3.** Only the transverse part fails to commute with $S^z$. From $[S^z_j, S^\pm_i] = \pm\delta_{ij}S^\pm_i$:

    $$
    [S^z_{\pm q}, S^+_iS^-_{i+1}] = L^{-1/2}\big(e^{\mp iqi} - e^{\mp iq(i+1)}\big)S^+_iS^-_{i+1}.
    $$

    **Step 4.** Hence

    $$
    [[S^z_{-q}, S^+_iS^-_{i+1}], S^z_q] = -\frac1L\big(e^{iqi} - e^{iq(i+1)}\big)\big(e^{-iqi} - e^{-iq(i+1)}\big)S^+_iS^-_{i+1} = -\frac{2(1-\cos q)}{L}S^+_iS^-_{i+1},
    $$

    and the same for $S^-_iS^+_{i+1}$ (both factors change sign).

    **Step 5.** With $H_{xy} = \frac J2\sum_i(S^+_iS^-_{i+1} + S^-_iS^+_{i+1}) = J\sum_i(S^x_iS^x_{i+1} + S^y_iS^y_{i+1})$:

    $$
    f(q) = \frac12\cdot\Big(-\frac{2(1-\cos q)}{L}\Big)\,\langle H_{xy}\rangle = -\frac{(1-\cos q)}{L}\langle H_{xy}\rangle .
    $$

    **Step 6.** The ground state is an SU(2) singlet, so the three components contribute equally: $\langle H_{xy}\rangle = \frac23 E_0$.

    $$
    \boxed{\int_0^\infty\omega\, S^{zz}(q,\omega)\,d\omega = -\frac23(1-\cos q)\frac{E_0}{L}}
    $$

    **Check.** It vanishes at $q=0$ ($S^z_{\rm tot}$ is conserved) and is positive because $E_0<0$. The lab verifies it to $3\times10^{-14}$ for all $q$.

### Problem 10.5 — Lanczos iteration count for a kagome cluster  (difficulty: ★★☆)

On the 18-site kagome cluster the lab finds $E_1 - E_0 \approx 0.03J$ (the first excited singlet) while the spectrum spans roughly $[-8J, +9J]$. Estimate from Eq. (10.13) how many Lanczos steps are needed to converge $E_0$ to $10^{-10}$ if $|\langle v_0|E_0\rangle|^2 \approx 10^{-4}$. What does this imply for ghosts?

??? success "Solution (line by line)"
    **Step 1.** $\gamma = (E_1 - E_0)/(E_{\max} - E_1) \approx 0.03/17 \approx 1.8\times10^{-3}$, $\sqrt\gamma \approx 0.042$.

    **Step 2.** $\tan^2\angle(v_0,E_0) = (1 - |c_0|^2)/|c_0|^2 \approx 10^{4}$, $E_{\max} - E_0 \approx 17J$.

    **Step 3.** Require $17\cdot10^{4}\cdot 4e^{-4(n-1)\sqrt\gamma} \le 10^{-10}$, i.e. $4(n-1)\sqrt\gamma \ge \ln(6.8\times10^{15}) \approx 36.5$.

    $$
    \boxed{n \approx 1 + \frac{36.5}{4\times0.042} \approx 220}
    $$

    **Step 4.** After convergence, ghosts appear; at about 220 steps on a small gap problem you will typically see a ghost of $E_0$ and possibly of $E_1$. Since the first excited level is a near-degenerate singlet, mistaking a ghost of $E_0$ for a second singlet would corrupt the singlet count. Use reorthogonalisation or ARPACK (as the lab does).

    **Check.** The bound is pessimistic (it ignores that the spectrum near $E_{\max}$ is sparse); in practice convergence is 2-3 times faster, but the order of magnitude (100-200 steps) is right for small-gap frustrated clusters.

### Problem 10.6 — Spin stiffness of the Heisenberg ring from a twist  (difficulty: ★★★)

Apply a uniform twist to the XY part, $\frac J2\sum_i(e^{i\phi/L}S^+_iS^-_{i+1} + {\rm h.c.})$, and define the spin stiffness by $E_0(\phi) - E_0(0) = \frac{\rho_s}{2}\frac{\phi^2}{L} + O(\phi^4)$. Show that

$$
\rho_s = -\frac{\langle K\rangle}{L} - \frac{2}{L}\sum_{n\neq0}\frac{|\langle n|j_s|0\rangle|^2}{E_n - E_0},\qquad
K = \frac J2\sum_i(S^+_iS^-_{i+1}+{\rm h.c.}),\quad j_s = -\frac{iJ}{2}\sum_i(S^+_iS^-_{i+1}-{\rm h.c.}),
$$

and explain the two terms.

??? success "Solution (line by line)"
    **Step 1.** Expand $e^{\pm i\phi/L} = 1 \pm i\phi/L - \phi^2/(2L^2) + O(\phi^3)$:

    $$
    H(\phi) = H - \frac{\phi}{L}\,j_s - \frac{\phi^2}{2L^2}\,K + O(\phi^3).
    $$

    (The $O(\phi)$ term is $\frac{i\phi}{L}\frac J2\sum(S^+S^- - S^-S^+) = -\frac\phi L j_s$ with $j_s$ as defined; $j_s$ is Hermitian.)

    **Step 2.** Perturbation theory to order $\phi^2$: first order in the $\phi^2$ term, second order in the $\phi$ term,

    $$
    E_0(\phi) = E_0 - \frac{\phi}{L}\langle j_s\rangle - \frac{\phi^2}{2L^2}\langle K\rangle - \frac{\phi^2}{L^2}\sum_{n\ne0}\frac{|\langle n|j_s|0\rangle|^2}{E_n - E_0}.
    $$

    **Step 3.** $\langle j_s\rangle = 0$: $j_s$ is odd under time reversal (or under the reflection $i\to -i$) and the ground state is non-degenerate and invariant.

    **Step 4.** Compare with $\frac{\rho_s}{2}\frac{\phi^2}{L}$:

    $$
    \boxed{\rho_s = -\frac{\langle K\rangle}{L} - \frac{2}{L}\sum_{n\ne0}\frac{|\langle n|j_s|0\rangle|^2}{E_n-E_0}}
    $$

    **Step 5.** Interpretation. The first (diamagnetic) term is positive because the transverse bond energy $\langle K\rangle$ of an antiferromagnet is negative. The second (paramagnetic, current-current) term is negative. $\rho_s$ is the spin analogue of the Drude weight: for the Heisenberg chain it stays finite as $L\to\infty$ (a Luttinger liquid), while for a gapped chain (dimerised, or the spin-1 Haldane chain) it vanishes exponentially with $L$.

    **Check.** Units of energy; $\rho_s\to0$ as $J\to0$; for a single ferromagnetic-like product state with no fluctuations the paramagnetic term vanishes. Lab variation 2 computes $\rho_s$ numerically from $E_0(\phi)$.

### Problem 10.7 — FTLM error estimate  (difficulty: ★★☆)

You run FTLM on the 36-site kagome cluster in the $S^z=0$ sector ($D\approx 9\times10^9$ before symmetries). At $T = J$, the thermally accessible number of states is roughly $D_{\rm eff} = e^{N s(T)}$ with entropy per site $s(T = J)\approx 0.5$. Estimate the relative statistical error of $Z$ with $R = 1$ and $R = 20$ random vectors; then repeat for $T = 0.05J$ where $s \approx 0.1$.

??? success "Solution (line by line)"
    **Step 1.** Typicality: relative error $\approx 1/\sqrt{R\,D_{\rm eff}}$.

    **Step 2.** $T = J$: $D_{\rm eff} = e^{36\times0.5} = e^{18}\approx 6.6\times10^7$. $R = 1$: $1.2\times10^{-4}$; $R=20$: $2.7\times10^{-5}$.

    **Step 3.** $T = 0.05J$: $D_{\rm eff} = e^{3.6}\approx 37$. $R = 1$: $0.16$; $R = 20$: $0.037$.

    $$
    \boxed{\delta Z/Z \approx 10^{-4}\ (T = J),\qquad \approx 4\%\ (T = 0.05J,\ R = 20)}
    $$

    **Step 4.** Lesson: FTLM is essentially exact at intermediate $T$ with a single vector and becomes noisy only when a handful of levels dominate, which on kagome happens at the lowest-temperature specific-heat features. There, LTLM or exact low-lying levels must be used.

    **Check.** Both limits are sensible: at $T\to\infty$, $D_{\rm eff}\to D$ and the error is $D^{-1/2}\sim10^{-5}$ with one vector.

### Problem 10.8 — Finite-size scaling of the Heisenberg chain  (difficulty: ★★☆)

Using the lab's $E_0(L=20) = -8.9043865299$ and Eq. (10.18) with $v = \pi J/2$, $c=1$, estimate $e_\infty$ and compare with $1/4 - \ln 2$. Then estimate the gap at $L=40$ from the lab's $\Delta(20) = 0.2179J$ assuming $\Delta \propto 1/L$, and comment.

??? success "Solution (line by line)"
    **Step 1.** $e_\infty \approx E_0/L + \pi^2/(12L^2) = -0.44521933 + 0.82247/400 = -0.44521933 + 0.00205617 = -0.44316316$.

    **Step 2.** Compare: $1/4 - \ln2 = -0.44314718$. Difference $1.6\times10^{-5}$, i.e. the $1/L^2$ law captures 99% of the finite-size correction; the remainder comes from logarithmic corrections of the marginally irrelevant operator.

    **Step 3.** Gap: $\Delta(40)\approx 0.2179\times 20/40 = 0.109J$.

    $$
    \boxed{e_\infty \approx -0.443163,\qquad \Delta(40)\approx 0.11J}
    $$

    **Step 4.** Comment. Conformal field theory predicts $\Delta(L) = 2\pi v x/L$ with $x = 1/2$ for the SU(2)$_1$ spin operator, i.e. $\Delta = \pi^2 J/(2L) = 0.247J$ at $L = 20$. The lab's $0.218J$ is 12% lower: the marginally irrelevant operator produces logarithmic corrections that vanish only as $1/\ln L$. So at $L = 40$ expect something between the naive $0.109J$ and the CFT value $0.123J$; DMRG ([Chapter 12](ch12-dmrg-tensor-networks.md)) can settle it.

### Problem 10.9 — Hilbert-space budget for the kagome Hubbard model  (difficulty: ★☆☆)

The $2\times2$ kagome cluster (12 sites) contains the three M points. At the upper van Hove filling $n_\sigma = 5/12$ per spin and site, how large is the Hubbard Hilbert space? With 4 translations and the point group at M of order 4, how large is a typical symmetry block, and how much memory does a Lanczos run with 4 complex vectors need?

??? success "Solution (line by line)"
    **Step 1.** $N_\uparrow = N_\downarrow = 5$: $D = \binom{12}{5}^2 = 792^2 = 627\,264$.

    **Step 2.** Translations: $/4 \to 1.6\times10^5$. Little group of M (order 4): $/4 \to \approx 3.9\times10^4$.

    **Step 3.** Memory: $4 \times 3.9\times10^4\times16$ bytes $\approx 2.5$ MB, plus the sparse Hamiltonian ($\approx 3.9\times10^4\times 50$ non-zeros $\times 24$ bytes $\approx 50$ MB).

    $$
    \boxed{D = 627\,264,\quad D_{\rm block}\approx 4\times10^{4},\quad \text{memory} \sim 50\ \text{MB}}
    $$

    **Check.** Laptop-sized, even without the point group. The 27-site cluster at the same filling would have $\binom{27}{11}^2\approx 1.3\times10^{14}$ states: out of reach, which is why 12-site results must be read with twist averaging (research project).

## Research project — Twist-averaged ED of the kagome Hubbard model at van Hove filling

!!! info "At a glance"
    **Question:** On small kagome clusters with twist averaging, which correlations (bond order, charge order, spin order, pairing) dominate in the extended Hubbard model at the upper van Hove filling, and how do they compare with RPA/FRG predictions for AV$_3$Sb$_5$-type models? **Test beds:** kagome $t$-$U$-$V$ model (AV$_3$Sb$_5$, CsTi$_3$Bi$_5$ as material motivation), Lieb and honeycomb clusters as controls. **Methods:** symmetry-adapted ED (translations, point group, $S^z$), twist averaging, Lanczos static and dynamical correlations. **Compute:** workstation; a 12-site cluster at $n_\sigma = 5/12$ needs $\sim 10^5$-dimensional blocks per twist and 10-100 twists (a few core-days with a compiled code; a vectorised Python code from the lab is enough for a first pass). **Target journals:** Phys. Rev. B for a careful benchmark; a stronger claim (e.g. robust bond order) would need larger clusters or a second method.

### Why it matters
Weak-coupling theories of kagome metals at van Hove filling (RPA, FRG; [Chapters 17](ch17-rpa-instabilities.md) and [18](ch18-functional-rg.md)) predict a competition between charge bond order, spin bond order, charge density waves and unconventional superconductivity, controlled by $U$ and the nearest-neighbour $V$, with the sublattice interference of the van Hove states as the key ingredient (Kiesel and Thomale, Phys. Rev. B **86**, 121105 (2012); Kiesel, Platt and Thomale, Phys. Rev. Lett. **110**, 126405 (2013); Wang, Jiang, Ying and Lee, Phys. Rev. B **87**, 115135 (2013)). Unbiased numbers at intermediate coupling are scarce because QMC has a sign problem on kagome ([Chapter 11](ch11-quantum-monte-carlo.md)) and DMRG on cylinders at finite doping is expensive.

### The open question
Do the leading correlations found by weak-coupling methods survive at $U \sim 3$-$6t$ (the cRPA range often quoted for V-$d$ orbitals in AV$_3$Sb$_5$ is model-dependent; use your own cRPA numbers, [Chapter 16](ch16-ab-initio-downfolding.md)) in an exact treatment of the smallest cluster that contains the M points, once shell effects are removed by twist averaging? Search arXiv for the latest small-cluster and DMRG studies of the kagome Hubbard model at van Hove filling before starting; some of this may already be done.

### Plan, step by step
1. **Reproduce the lab.** Extend `HubbardRingBasis` to a 2D `TranslationBasis` on the $2\times 2$ kagome cluster ($\mathbb Z_2\times\mathbb Z_2$ translations). *Checkpoint:* union of the four momentum blocks equals the plain ED spectrum at $N_\uparrow = N_\downarrow = 3$ (dimension $220^2 = 48\,400$).
2. **Add twists** $(\phi_1,\phi_2)$ through the uniform-gauge prescription of Section 10.8. *Checkpoint:* at $U = V = 0$ the twist-averaged kinetic energy approaches the infinite-lattice value at the same filling to better than 1% with a $10\times10$ twist grid.
3. **Add the point group** at $\Gamma$ and M (little group of order 4 at M). *Checkpoint:* degeneracies of the non-interacting levels match the band-structure degeneracies at the twisted momenta.
4. **Production.** Grid in $U/t \in [0, 6]$, $V/t\in[0, 2]$ at $n_\sigma = 5/12$. For each twist compute the ground state, the static charge and spin structure factors at $\Gamma$ and M, the bond-bond correlation function (bond order), and singlet pairing correlations on NN bonds. *Expected numbers:* at $U = V = 0$ the structure factors are the Lindhard values of the twisted Fermi sea; with increasing $V$ the charge structure factor at M should grow if a $2\times 2$ charge order is favoured.
5. **Dynamical checks.** Compute the charge and spin susceptibilities $\chi(\mathbf q, \omega\to0)$ from continued fractions and compare their ratios with RPA on the same twisted cluster (you can compute RPA exactly on the same finite momentum grid).
6. **Controls.** Repeat on a 12-site Lieb cluster (no van Hove interference) and on a honeycomb cluster.

### What makes it publishable
A phase-diagram-like map of dominant correlations versus $(U, V)$ with error estimates from the twist distribution, and a quantitative comparison with RPA/FRG computed on the same finite momentum grid, so that differences can be attributed to correlations and not to finite size. Figures: (i) twist-averaged structure factors versus $U$ at fixed $V$; (ii) bond-order correlations in real space; (iii) ED versus RPA ratio plots.

### Risks, controls and how to know you are wrong
* **Finite size.** 12 sites is tiny. Control: compare the twist-averaged non-interacting quantities to the infinite-lattice values; repeat on an 18-site cluster at a nearby filling where possible; never claim long-range order, only dominant correlations.
* **Filling mismatch.** On a finite cluster with twists the "van Hove filling" is not sharp. Scan $N_\sigma$ = 4, 5, 6 on 12 sites.
* **Bugs in signs.** Always check symmetric-block spectra against unsymmetrised ED on a smaller filling.
* If weak-coupling and ED agree everywhere, that is itself a publishable benchmark; if they disagree, check convergence in twists first.

### Starting point in this repository
`code/labs/ch10_exact_diagonalisation.py`: generalise `TranslationBasis.T` to two commuting translations (store two shifts $l_1, l_2$ and the product sign), reuse `hubbard_k_block` with the kagome bond list from `lattices.kagome().cluster((2, 2))`, and add the twist phases to the hopping values. Compare with the RPA code you will write in [Chapter 17](ch17-rpa-instabilities.md).

## Further reading

* E. Dagotto, "Correlated electrons in high-temperature superconductors", *Rev. Mod. Phys.* **66**, 763 (1994) — the classic review including ED and continued fractions.
* A. Weiße and H. Fehske, "Exact diagonalization techniques", in *Computational Many-Particle Physics*, Lecture Notes in Physics **739** (Springer, 2008).
* A. W. Sandvik, "Computational studies of quantum spin systems", *AIP Conf. Proc.* **1297**, 135 (2010) — momentum-state construction in the same notation as this chapter.
* H. Q. Lin, "Exact diagonalization of quantum-spin models", *Phys. Rev. B* **42**, 6561 (1990) — the two-table indexing.
* C. Lanczos, *J. Res. Natl. Bur. Stand.* **45**, 255 (1950); B. N. Parlett, *The Symmetric Eigenvalue Problem* (SIAM) — convergence, loss of orthogonality, selective reorthogonalisation.
* E. R. Gagliano and C. A. Balseiro, *Phys. Rev. Lett.* **59**, 2999 (1987) — dynamical correlations by continued fractions.
* J. Jaklič and P. Prelovšek, *Phys. Rev. B* **49**, 5065 (1994); *Adv. Phys.* **49**, 1 (2000) — the finite-temperature Lanczos method.
* B. Bernu, C. Lhuillier and L. Pierre, *Phys. Rev. Lett.* **69**, 2590 (1992) — tower of states for the triangular antiferromagnet.
* P. W. Leung and V. Elser, *Phys. Rev. B* **47**, 5459 (1993); P. Lecheminant, B. Bernu, C. Lhuillier, L. Pierre and P. Sindzingre, *Phys. Rev. B* **56**, 2521 (1997); Ch. Waldtmann *et al.*, *Eur. Phys. J. B* **2**, 501 (1998) — ED of the kagome antiferromagnet.
* A. M. Läuchli, J. Sudan and E. S. Sørensen, *Phys. Rev. B* **83**, 212401 (2011); A. M. Läuchli, J. Sudan and R. Moessner, *Phys. Rev. B* **100**, 155142 (2019) — large-scale ED of kagome clusters.
* S. Yan, D. A. Huse and S. R. White, *Science* **332**, 1173 (2011); Y.-C. He, M. P. Zaletel, M. Oshikawa and F. Pollmann, *Phys. Rev. X* **7**, 031020 (2017) — the DMRG side of the kagome story ([Chapter 12](ch12-dmrg-tensor-networks.md)).
