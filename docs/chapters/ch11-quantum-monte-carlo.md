# Chapter 11 — Quantum Monte Carlo and the sign problem

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch11-quantum-monte-carlo/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch11-quantum-monte-carlo/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Set up Markov-chain Monte Carlo correctly (detailed balance, ergodicity, autocorrelations) and estimate honest error bars by binning and jackknife.
    - Map a quantum lattice model to a classical sampling problem by the path integral, world lines and the stochastic series expansion (SSE).
    - Derive determinant QMC (Blankenbecler-Scalapino-Sugar) from scratch: Trotter decomposition, Hubbard-Stratonovich field, the fermion determinant, single-flip updates of the equal-time Green's function, wrapping and numerical stabilisation.
    - Prove why the half-filled Hubbard model on bipartite lattices and attractive Hubbard models are sign-free, and why the kagome, triangular and doped models are not.
    - Outline continuous-time impurity solvers (CT-INT, CT-HYB) and analytic continuation by maximum entropy, and know what can go wrong in each.

**Prerequisites:** Chapters [1](ch01-second-quantisation.md), [3](ch03-greens-functions.md), [6](ch06-hubbard-model.md), [10](ch10-exact-diagonalisation.md) · **Lab:** `code/labs/ch11_quantum_monte_carlo.py` · **Test beds:** Hubbard rings and honeycomb clusters (sign-free), triangular and kagome Hubbard clusters (sign problem), attractive Hubbard model on kagome (sign-free flat-band superconductivity)

Quantum Monte Carlo (QMC) methods trade the exponential Hilbert space of exact diagonalisation for a sum over configurations that can be sampled stochastically. When every configuration has a positive weight, QMC is numerically exact (statistical errors only, plus controlled discretisation errors) and scales polynomially: thousands of sites for bipartite antiferromagnets, hundreds for the half-filled Hubbard model. When weights can be negative, the **sign problem** makes the statistical error grow exponentially with system size and inverse temperature. Since frustrated lattices (kagome, triangular, pyrochlore) and doped Mott insulators are exactly the systems this course cares about, understanding precisely when the sign problem appears, and when it can be avoided, is part of a correlated-electron theorist's basic equipment.

## 11.1 Classical Monte Carlo and Markov chains

### 11.1.1 Importance sampling

We want $\langle O\rangle = \sum_c w(c)\,O(c)/\sum_c w(c)$ with $w(c) \ge 0$ over an astronomically large set of configurations $c$. Sampling configurations with probability $p(c) = w(c)/Z$ and averaging $O$ gives an unbiased estimate with error $\sigma_O/\sqrt{M_{\rm eff}}$, where $\sigma_O^2 = \langle O^2\rangle - \langle O\rangle^2$ and $M_{\rm eff}$ is the number of statistically independent samples. The error is independent of the size of configuration space: that is the whole point.

### 11.1.2 Markov chains and detailed balance

We cannot sample $p(c)$ directly, so we build a Markov chain with transition probabilities $P(c\to c')$ whose stationary distribution is $p$. Sufficient conditions:

1. **Ergodicity:** every configuration can be reached from every other in a finite number of steps.
2. **Stationarity:** $\sum_c p(c)P(c\to c') = p(c')$, guaranteed by **detailed balance**

    $$
    p(c)\,P(c\to c') = p(c')\,P(c'\to c).
    \tag{11.1}
    $$

Split $P = A\,T$ into a proposal $T(c\to c')$ and an acceptance $A$. The **Metropolis-Hastings** choice

$$
A(c\to c') = \min\Big[1,\ \frac{w(c')\,T(c'\to c)}{w(c)\,T(c\to c')}\Big]
\tag{11.2}
$$

satisfies Eq. (11.1): if the bracket is less than one, $p(c)T(c\to c')\frac{w(c')T(c'\to c)}{w(c)T(c\to c')} = p(c')T(c'\to c)\cdot 1$. The heat-bath choice $A = \frac{w(c')}{w(c)+w(c')}$ (for symmetric $T$) also works. In DQMC the proposal is "flip one auxiliary spin", $T$ is symmetric, and $A = \min(1, |R|)$ with $R = w(c')/w(c)$ the determinant ratio.

### 11.1.3 Autocorrelations

Successive Markov-chain samples are correlated. For a time series $O_t$ define the normalised autocorrelation $A_O(t) = \frac{\langle O_sO_{s+t}\rangle - \langle O\rangle^2}{\sigma_O^2}$ and the integrated autocorrelation time

$$
\tau_{\rm int} = \frac12 + \sum_{t=1}^{\infty} A_O(t)
\quad\Rightarrow\quad
\sigma^2_{\bar O} = \frac{\sigma_O^2}{M}\,2\tau_{\rm int}.
\tag{11.3}
$$

(Some authors define $\tau_{\rm int}$ without the $\tfrac12$, so that $\sigma^2_{\bar O} = \frac{\sigma_O^2}{M}(1+2\tau_{\rm int})$; the lab uses that convention.) Near phase transitions local updates suffer **critical slowing down**, $\tau \sim \xi^z$ with $z\approx 2$; cluster algorithms (Swendsen-Wang, Wolff, and their quantum descendants, the loop and worm algorithms) reduce $z$ dramatically.

### 11.1.4 Binning and jackknife

**Binning.** Group $M$ measurements into $M/k$ bins of length $k$ and compute the naive error of the bin averages. For $k\gg\tau_{\rm int}$ the bins are independent and the error estimate reaches a **plateau** equal to the true error. No plateau means the run is too short.

**Jackknife.** For a non-linear function of averages, e.g. the ratio $\langle Os\rangle/\langle s\rangle$ needed with a sign problem, form $n$ jackknife estimates $f_j$ by leaving out bin $j$, and use

$$
\sigma_f^2 = \frac{n-1}{n}\sum_{j=1}^{n}(f_j - \bar f)^2 .
\tag{11.4}
$$

This propagates correlations between numerator and denominator correctly and also removes the $O(1/n)$ bias of the ratio.

## 11.2 From quantum to classical: path integrals and world lines

### 11.2.1 Trotter-Suzuki decomposition

Write $H = H_1 + H_2$ with each part easy to exponentiate. With $\Delta\tau = \beta/L_\tau$,

$$
e^{-\beta H} = \big(e^{-\Delta\tau H_1}e^{-\Delta\tau H_2}\big)^{L_\tau} + O(\Delta\tau^2\beta).
\tag{11.5}
$$

Why $\Delta\tau^2$ and not $\Delta\tau$? By the Baker-Campbell-Hausdorff formula $e^{-\Delta\tau H_1}e^{-\Delta\tau H_2} = e^{-\Delta\tau H + \frac{\Delta\tau^2}{2}[H_1,H_2] + O(\Delta\tau^3)}$. The commutator term is anti-Hermitian; under the trace and the cyclic product it contributes to the free energy only at order $\Delta\tau^2$ (the symmetric splitting $e^{-\Delta\tau H_1/2}e^{-\Delta\tau H_2}e^{-\Delta\tau H_1/2}$ is equal to the asymmetric product up to a similarity transformation, and has no $O(\Delta\tau^2)$ term in the exponent). Equal-time observables measured in the asymmetric product **do** have $O(\Delta\tau)$ errors unless one measures with the similarity-transformed Green's function; the lab does this.

### 11.2.2 World lines for the XXZ chain

For a spin chain, split bonds into even and odd ($H = H_{\rm even} + H_{\rm odd}$, each a sum of commuting two-site terms: the "checkerboard" decomposition). Insert complete sets of $S^z$ states between all factors:

$$
Z \approx \sum_{\{\alpha_k\}}\prod_{k}\langle\alpha_{k+1}|e^{-\Delta\tau H_{\rm odd/even}}|\alpha_k\rangle .
$$

Each matrix element factorises into two-site "plaquette" weights. A configuration is a set of **world lines**: the up spins trace continuous lines in the (space, imaginary-time) plane because $S^z_{\rm tot}$ is conserved. For $H_b = J(S^x_iS^x_j + S^y_iS^y_j) + J_zS^z_iS^z_j$ the plaquette weights are

$$
\langle\uparrow\uparrow|e^{-\Delta\tau H_b}|\uparrow\uparrow\rangle = e^{-\Delta\tau J_z/4},\quad
\langle\uparrow\downarrow|e^{-\Delta\tau H_b}|\uparrow\downarrow\rangle = e^{\Delta\tau J_z/4}\cosh\tfrac{\Delta\tau J}{2},\quad
\langle\downarrow\uparrow|e^{-\Delta\tau H_b}|\uparrow\downarrow\rangle = -e^{\Delta\tau J_z/4}\sinh\tfrac{\Delta\tau J}{2}.
\tag{11.6}
$$

The hopping plaquette is negative for antiferromagnetic $J>0$. On a bipartite lattice, a closed world-line configuration has an even number of hops (each world line returns to its starting position, and on a periodic bipartite lattice the total number of exchanges is even), so the product of signs is $+1$; equivalently the Marshall rotation of Section 10.3.5 makes all weights positive. On a triangle an up spin can hop around the loop with three exchanges: negative weight. This is the bosonic/spin version of the sign problem.

### 11.2.3 Stochastic series expansion

The SSE (Sandvik) avoids the Trotter error by Taylor-expanding $e^{-\beta H}$:

$$
Z = \sum_\alpha\sum_{n=0}^\infty\frac{\beta^n}{n!}\langle\alpha|(-H)^n|\alpha\rangle .
\tag{11.7}
$$

Write the Heisenberg antiferromagnet as $H = -J\sum_b(H_{1,b} - H_{2,b}) + \text{const}$ with the diagonal $H_{1,b} = \tfrac14 - S^z_iS^z_j$ (non-negative) and the off-diagonal $H_{2,b} = \tfrac12(S^+_iS^-_j + S^-_iS^+_j)$. Expanding $(-H)^n$ gives sequences $S_n$ of bond operators; on a bipartite lattice the number of $H_{2}$'s in any non-vanishing term is even, so the sign $(-1)^{n_2}$ is $+1$ and

$$
Z = \sum_\alpha\sum_n\sum_{S_n}\frac{\beta^n J^n}{n!}\Big\langle\alpha\Big|\prod_{p=1}^{n}H_{a_p,b_p}\Big|\alpha\Big\rangle \ge 0 .
$$

Practical SSE pads the operator string to a fixed length $M$ with identities (weight factor $(M-n)!/M!$) so that the configuration is a list of $M$ slots. Two updates:

* **Diagonal update:** at each slot, insert a diagonal operator on a random bond $b$ (if the slot is an identity) or remove one, with Metropolis probabilities derived from Eq. (11.2):

    $$
    P_{\rm insert} = \min\Big[1,\frac{\beta N_b\,\langle\alpha(p)|H_{1,b}|\alpha(p)\rangle}{M-n}\Big],\qquad
    P_{\rm remove} = \min\Big[1,\frac{M-n+1}{\beta N_b\,\langle\alpha(p)|H_{1,b}|\alpha(p)\rangle}\Big].
    \tag{11.8}
    $$

* **Operator-loop (directed-loop) update:** build a closed loop through the linked list of operator vertices and flip all spins on it, converting diagonal to off-diagonal operators and back. Loops are non-local and have short autocorrelation times even at criticality.

Estimators are simple: $E = -\langle n\rangle/\beta$ (plus the constant), $C = \langle n^2\rangle - \langle n\rangle^2 - \langle n\rangle$, uniform susceptibility $\chi = \beta\langle (S^z_{\rm tot})^2\rangle/N$. SSE handles $10^4$-$10^5$ spins for unfrustrated magnets, which is how the square-lattice Heisenberg sublattice magnetisation ($m \approx 0.307$) and quantum critical points of dimerised antiferromagnets are known so accurately.

!!! example "Kagome check"
    For the kagome Heisenberg antiferromagnet, SSE has a severe sign problem: each triangle allows odd exchange cycles. QMC can treat the **XXZ kagome model with ferromagnetic transverse coupling** (sign-free, relevant to hard-core bosons and the kagome supersolid literature) but not the antiferromagnetic Heisenberg case; that is why DMRG ([Chapter 12](ch12-dmrg-tensor-networks.md)) and ED ([Chapter 10](ch10-exact-diagonalisation.md)) carry the kagome spin-liquid story.

## 11.3 Determinant QMC (Blankenbecler-Scalapino-Sugar)

### 11.3.1 Trotter decomposition of the Hubbard model

Take

$$
H = \underbrace{\sum_{ij\sigma}T_{ij}c^\dagger_{i\sigma}c_{j\sigma} - \mu\sum_{i\sigma}n_{i\sigma}}_{H_K = \sum_\sigma c^\dagger_\sigma K c_\sigma} + \underbrace{U\sum_i(n_{i\uparrow}-\tfrac12)(n_{i\downarrow}-\tfrac12)}_{H_V},
\tag{11.9}
$$

with $K = T - \mu\mathbb 1$. In this particle-hole symmetric form, $\mu = 0$ is half filling on a bipartite lattice. Trotter: $Z = \mathrm{Tr}\prod_{l=1}^{L_\tau}e^{-\Delta\tau H_K}e^{-\Delta\tau H_V} + O(\Delta\tau^2)$.

### 11.3.2 The discrete Hubbard-Stratonovich transformation

$H_V$ is quartic. Hirsch's discrete transformation replaces it, site by site and slice by slice, by a bilinear coupled to an Ising field $x = \pm1$:

$$
e^{-\Delta\tau U(n_\uparrow-\frac12)(n_\downarrow-\frac12)} = \frac12 e^{-\Delta\tau U/4}\sum_{x=\pm1}e^{\lambda x(n_\uparrow - n_\downarrow)},\qquad \cosh\lambda = e^{\Delta\tau U/2}.
\tag{11.10}
$$

**Proof** (check all four occupation states). If $n_\uparrow = n_\downarrow$ (empty or doubly occupied), the left side is $e^{-\Delta\tau U/4}$ and the right side is $\tfrac12e^{-\Delta\tau U/4}(1+1)$. If $n_\uparrow\neq n_\downarrow$, the left side is $e^{+\Delta\tau U/4}$ and the right side is $\tfrac12e^{-\Delta\tau U/4}(e^\lambda + e^{-\lambda}) = e^{-\Delta\tau U/4}\cosh\lambda = e^{-\Delta\tau U/4}e^{\Delta\tau U/2}$. ✓

For $U>0$ the field couples to the spin $n_\uparrow - n_\downarrow$ ("spin channel"). For $U<0$ one uses the charge channel, $\frac12e^{-\Delta\tau|U|/4}\sum_x e^{\lambda x(n_\uparrow + n_\downarrow - 1)}$ with $\cosh\lambda = e^{\Delta\tau|U|/2}$ (same four-state check).

### 11.3.3 Tracing out the fermions

After the transformation every time slice contains only bilinears: $e^{-\Delta\tau H_K}\,e^{\sum_i\lambda x_{il}(n_{i\uparrow}-n_{i\downarrow})}$. The key identity:

!!! note "Trace of a product of one-body exponentials"
    For one-body operators $\hat A_l = \sum_{ij}c^\dagger_i(A_l)_{ij}c_j$,

    $$
    \mathrm{Tr}\Big[e^{\hat A_1}e^{\hat A_2}\cdots e^{\hat A_L}\Big] = \det\big(\mathbb 1 + e^{A_1}e^{A_2}\cdots e^{A_L}\big).
    \tag{11.11}
    $$

    *Proof.* (i) One-body operators close under commutation, $[c^\dagger Ac, c^\dagger Bc] = c^\dagger[A,B]c$, so by BCH $e^{\hat A}e^{\hat B} = e^{\hat C}$ with $e^C = e^Ae^B$. Iterating, the product equals $e^{\hat C}$ with $e^{C} = e^{A_1}\cdots e^{A_L}$. (ii) Diagonalise $C = W\,\mathrm{diag}(\epsilon_n)W^{-1}$; then $\hat C = \sum_n\epsilon_n f^\dagger_nf_n$ in the transformed modes and $\mathrm{Tr}\,e^{\hat C} = \prod_n(1 + e^{\epsilon_n}) = \det(1 + e^C)$, because each mode is empty or occupied. ∎

Spin up and spin down decouple for a given field $\{x\}$. Define for each slice

$$
B_\sigma(l) = e^{-\Delta\tau K}\,e^{\sigma\lambda X_l},\qquad X_l = \mathrm{diag}(x_{1l},\dots,x_{Nl}),
\tag{11.12}
$$

with $\sigma = \pm1$. Then

$$
Z = \Big(\tfrac12e^{-\Delta\tau U/4}\Big)^{NL_\tau}\sum_{\{x\}}\ \prod_{\sigma=\pm}\det\big(\mathbb 1 + B_\sigma(L_\tau)\cdots B_\sigma(1)\big) \equiv \sum_{\{x\}} w(\{x\}).
\tag{11.13}
$$

The fermions have been integrated out exactly; the remaining sum over $2^{NL_\tau}$ Ising configurations is sampled by Monte Carlo. If $w \ge 0$ for all $\{x\}$, there is no sign problem.

### 11.3.4 The equal-time Green's function

For a fixed field the fermions are free, so every correlation function follows from the one-body Green's function via Wick's theorem. At the time slice "between" $B(l-1)$ and $B(l)$ (precisely, with the product cyclically starting at slice $l$):

$$
G_\sigma(l) \equiv \langle c_{i\sigma}c^\dagger_{j\sigma}\rangle_{\{x\}} = \big[\mathbb 1 + B_\sigma(l-1)\cdots B_\sigma(1)B_\sigma(L_\tau)\cdots B_\sigma(l)\big]^{-1}_{ij}.
\tag{11.14}
$$

(Derivation: differentiate $\ln\det(1 + e^{C})$ with respect to a source $\epsilon\,c^\dagger_jc_i$ inserted in the trace at that slice; one finds $\langle c^\dagger_jc_i\rangle = [(1+e^{-C'})^{-1}]_{ij}$ with $e^{C'}$ the cyclically shifted product, hence $\langle c_ic^\dagger_j\rangle = \delta_{ij} - \langle c^\dagger_jc_i\rangle = [(1 + e^{C'})^{-1}]_{ij}$.) Wick's theorem for fixed $\{x\}$ gives, for example,

$$
\langle n_{i\uparrow}n_{i\downarrow}\rangle_{\{x\}} = (1 - G_{\uparrow,ii})(1 - G_{\downarrow,ii}),\qquad
\langle n_{i\sigma}n_{j\sigma}\rangle_{\{x\}} = (1 - G_{\sigma,ii})(1 - G_{\sigma,jj}) + (\delta_{ij} - G_{\sigma,ji})G_{\sigma,ij}.
\tag{11.15}
$$

### 11.3.5 Single spin flips: the Sherman-Morrison update

Propose flipping $x_{il}\to -x_{il}$ at the slice $l$ where $G(l)$ is known. With the product in Eq. (11.14) ending (on the right) with $e^{\sigma\lambda X_l}$, the flip multiplies it from the right by $\mathbb 1 + \Delta_\sigma$ with

$$
\Delta_\sigma = \delta_\sigma\,e_ie_i^T,\qquad \delta_\sigma = e^{-2\sigma\lambda x_{il}} - 1.
\tag{11.16}
$$

Write $A = B(l-1)\cdots B(l)$ so $G = (1+A)^{-1}$ and $A' = A(1+\Delta)$. Then

$$
1 + A' = (1+A) + A\Delta = (1+A)\big[1 + GA\Delta\big] = (1+A)\big[1 + (1-G)\Delta\big],
$$

using $GA = 1 - G$. Two consequences:

1. **Acceptance ratio.** $\det(1+A')/\det(1+A) = \det[1 + (1-G)\Delta] = 1 + \delta_\sigma(1 - G_{\sigma,ii})$ because $\Delta$ has rank one. Hence

    $$
    R = \prod_\sigma R_\sigma,\qquad R_\sigma = 1 + \delta_\sigma\big(1 - G_{\sigma,ii}\big).
    \tag{11.17}
    $$

2. **Green's function update.** $G' = [1 + (1-G)\Delta]^{-1}G$. By the Sherman-Morrison formula $(1 + uv^T)^{-1} = 1 - \frac{uv^T}{1+v^Tu}$ with $u = \delta_\sigma(1-G)e_i$, $v = e_i$:

    $$
    G'_{jk} = G_{jk} - \frac{\delta_\sigma}{R_\sigma}\,\big(\delta_{ji} - G_{ji}\big)\,G_{ik}.
    \tag{11.18}
    $$

    Cost $O(N^2)$ per accepted flip instead of $O(N^3)$ for a recomputation.

**Wrapping.** After all sites of slice $l$ are visited, move to slice $l+1$ by

$$
G(l+1) = B(l)\,G(l)\,B(l)^{-1},
\tag{11.19}
$$

which follows directly from Eq. (11.14) since $B(l)A_lB(l)^{-1} = A_{l+1}$. A full sweep costs $O(N^3L_\tau)$, and the total cost of a run scales as $N^3\beta$: polynomial.

### 11.3.6 Measurement with the symmetric Green's function

Equal-time observables computed from $G(l)$ of the asymmetric product $B = e^{-\Delta\tau K}e^{V}$ carry an $O(\Delta\tau)$ error because $G(l)$ is the Green's function of a non-Hermitian splitting. The cure is to measure with

$$
\tilde G(l) = e^{\Delta\tau K/2}\,G(l)\,e^{-\Delta\tau K/2},
\tag{11.20}
$$

which is the Green's function of the symmetric product $e^{-\Delta\tau K/2}e^{V}e^{-\Delta\tau K/2}$. The lab's Trotter extrapolation in $\Delta\tau^2$ relies on this.

## 11.4 Numerical stabilisation

The product $B(L_\tau)\cdots B(1)$ has singular values from $e^{-\beta E_{\max}}$ to $e^{+\beta E_{\max}}$ (with $E_{\max}$ of order the bandwidth plus $U$). Already at $\beta t = 5$ on a square lattice the ratio exceeds $10^{15}$ and the small scales, which determine $G$, are lost in double precision when the matrices are multiplied naively.

**UDV decomposition.** Accumulate the product with a QR decomposition after each (or every few) factors:

$$
B(l)\,U_{l-1}D_{l-1}V_{l-1} = \underbrace{(B(l)U_{l-1}D_{l-1})}_{=\,Q R}V_{l-1} = Q\,D\,\underbrace{(D^{-1}R)V_{l-1}}_{V_l},
\tag{11.21}
$$

where $D = |\mathrm{diag}(R)|$ (column-pivoted QR makes $D^{-1}R$ well conditioned). $U$ is orthogonal, $V$ is well conditioned, and all scales live in the diagonal $D$.

**Inverting stably.** Split $D = D_bD_s$ with $D_b = \max(D,1)$ and $D_s = \min(D,1)$ (elementwise). Then

$$
1 + UDV = U\big[U^{-1}V^{-1}D_b^{-1} + D_s\big]D_bV
\;\Rightarrow\;
G = V^{-1}D_b^{-1}\big[U^{-1}V^{-1}D_b^{-1} + D_s\big]^{-1}U^{-1}.
\tag{11.22}
$$

The matrix in brackets has entries of order one: the large scales were divided out and the small ones are bounded by one. This is `green_from_udv` in the lab.

**Recompute periodically.** The wrapping Eq. (11.19) also loses accuracy; recompute $G$ from scratch every $n_{\rm stab}$ slices and monitor the difference between the wrapped and the recomputed $G$. The lab prints this "wrap error" ($8\times10^{-11}$ at $\Delta\tau = 0.1$ with $n_{\rm stab} = 8$); if it ever exceeds about $10^{-6}$, make $n_{\rm stab}$ smaller.

## 11.5 The sign problem

### 11.5.1 Definition and why it is exponential

If $w(c)$ can be negative, sample with $|w|$ and carry the sign $s(c) = \mathrm{sign}\,w(c)$:

$$
\langle O\rangle = \frac{\sum_c w\,O}{\sum_c w} = \frac{\langle O\,s\rangle_{|w|}}{\langle s\rangle_{|w|}}.
\tag{11.23}
$$

The average sign is a ratio of two partition functions:

$$
\langle s\rangle_{|w|} = \frac{Z}{Z_{|w|}} = e^{-\beta N(f - f_{|w|})} .
\tag{11.24}
$$

The free-energy density difference $\Delta f = f - f_{|w|} > 0$ is intensive, so $\langle s\rangle$ decays **exponentially in $\beta N$**, and the relative error of $\langle s\rangle$ from $M$ samples is $\frac{\sqrt{\langle s^2\rangle - \langle s\rangle^2}}{\sqrt M\langle s\rangle}\approx\frac{e^{\beta N\Delta f}}{\sqrt M}$. To keep a fixed error, the number of samples must grow exponentially. Troyer and Wiese showed that a generic solution of the sign problem would solve NP-complete problems, so there is no general cure; but the sign problem is **representation dependent**, and many specific models can be made sign-free by a clever basis or decoupling.

### 11.5.2 Why the half-filled bipartite Hubbard model is sign-free

Take a bipartite lattice ($\epsilon_i = +1$ on sublattice A, $-1$ on B), hopping only between A and B, and $\mu = 0$ in Eq. (11.9). Consider the particle-hole transformation **of the down spins only**:

$$
c_{i\downarrow} \to \epsilon_i\,d^\dagger_i .
\tag{11.25}
$$

**Step 1 (hopping).** $c^\dagger_{i\downarrow}c_{j\downarrow} \to \epsilon_i\epsilon_j\,d_id^\dagger_j = -\epsilon_i\epsilon_j\,d^\dagger_jd_i$ for $i\neq j$. For an A-B bond $\epsilon_i\epsilon_j = -1$, so the hopping term is unchanged in form: $T_{ij}c^\dagger_{i\downarrow}c_{j\downarrow}\to T_{ij}d^\dagger_jd_i$, and with $T$ real symmetric this is $\sum T_{ij}d^\dagger_id_j$.

**Step 2 (coupling).** $n_{i\downarrow} = 1 - n^d_i$, so $e^{-\lambda x n_{i\downarrow}} = e^{-\lambda x}e^{+\lambda x n^d_i}$.

**Step 3 (determinant).** The spin-down trace becomes a trace over $d$ fermions with exactly the up-spin matrices, times a scalar:

$$
\det\big(1 + B_\downarrow(L_\tau)\cdots B_\downarrow(1)\big) = e^{-\lambda\sum_{il}x_{il}}\,\det\big(1 + B_\uparrow(L_\tau)\cdots B_\uparrow(1)\big).
\tag{11.26}
$$

**Step 4 (sign).** $B_\uparrow$ is real, so its determinant is real, and

$$
w(\{x\}) \propto e^{-\lambda\sum x}\,\big[\det(1 + B_\uparrow\cdots B_\uparrow)\big]^2 \ge 0 .
$$

∎ Note what was used: (i) only A-B hoppings (a next-nearest-neighbour $t'$ breaks Step 1); (ii) $\mu = 0$ (a chemical potential breaks particle-hole symmetry, so **doping** introduces a sign problem); (iii) real hoppings. Spin-orbit coupling with time-reversal symmetry gives an analogous guarantee (Wu and Zhang): if the two determinants are complex conjugates, their product is $|\det|^2\ge0$.

!!! warning "Common mistake"
    "The 2D Hubbard model has a sign problem" is too coarse. At half filling with only NN hopping on the square, honeycomb or Lieb lattice it has none; with $t'$ (all realistic cuprate models), away from half filling, or on non-bipartite lattices it does. The sign problem is a property of the model **and** of the chosen representation.

### 11.5.3 Why kagome, triangular and doped systems have a sign problem

On the kagome and triangular lattices there is no assignment $\epsilon_i = \pm1$ with $\epsilon_i\epsilon_j = -1$ on all bonds: each triangle is an odd loop. The transformation of Eq. (11.25) then maps the down-spin hopping to $-T$ on at least one bond per triangle. Equivalently, with $\epsilon_i = 1$ everywhere it maps $T\to -T$ on **all** bonds, and the down-spin determinant becomes that of the model with the opposite sign of $t$, whose spectrum is the mirror image (on kagome, the flat band moves from the top to the bottom). The two determinants are no longer related and their product can be negative. Physically, fermion exchanges around odd loops have amplitudes of both signs. The lab measures this: $\langle s\rangle$ drops to $0.38\pm0.11$ at $\beta t = 8$ on a 9-site triangular cluster and to $0.70\pm0.09$ on a 12-site kagome cluster at $U = 4t$, while the half-filled honeycomb cluster stays at exactly 1.

Doping a bipartite lattice ($\mu\ne0$) breaks Step 3 and the sign drops too (to $0.68\pm0.09$ on the doped honeycomb cluster at $\beta t = 8$ in the lab). For the doped square-lattice Hubbard model at strong coupling ($U\approx 8t$, $n\approx 0.85$-$0.9$) the sign problem limits DQMC to temperatures well above those where stripes and superconductivity are believed to set in (see the multi-method benchmark of LeBlanc *et al.* 2015).

### 11.5.4 Sign-free models that matter for this course

* **Attractive Hubbard model, any lattice, any filling** (charge-channel decoupling, $B_\uparrow = B_\downarrow$, $w\propto\det^2$). This makes flat-band superconductivity on kagome and Lieb lattices accessible to exact QMC; the lab confirms $\langle s\rangle = 1$ on a 12-site kagome cluster at $U = -4t$. This is the research project of this chapter.
* **Half-filled Hubbard on bipartite lattices**: square, honeycomb (semimetal-antiferromagnet transition at $U_c\approx3.8t$, Gross-Neveu criticality; Sorella and Tosatti 1992; Assaad and Herbut 2013), Lieb (flat-band ferrimagnetism, consistent with Lieb's theorem).
* **Kramers-symmetric models** (Wu-Zhang), **Majorana-positive models** (Li, Jiang and Yao), and many "designer" models of fermions coupled to Ising or $O(N)$ order parameters for metallic quantum criticality.
* **Spin models**: bipartite antiferromagnets, all ferromagnets, XXZ models with ferromagnetic transverse exchange on any lattice (hard-core bosons).

## 11.6 Continuous-time impurity solvers (outline)

For a single impurity (the Anderson model of [Chapter 8](ch08-anderson-kondo.md), or the DMFT impurity problem of [Chapter 14](ch14-dmft.md)) continuous-time methods avoid the Trotter error by expanding the partition function in a part of the action and sampling the resulting diagrams.

**CT-INT (interaction expansion, Rubtsov, Savkin and Lichtenstein).** Write $S = S_0 + U\int_0^\beta d\tau\,(n_\uparrow(\tau) - \alpha_\uparrow)(n_\downarrow(\tau) - \alpha_\downarrow)$, with small shifts $\alpha$ that reduce the sign problem, and expand in $U$:

$$
\frac{Z}{Z_0} = \sum_{n=0}^\infty\frac{(-U)^n}{n!}\int_0^\beta d\tau_1\cdots d\tau_n\prod_\sigma\det\mathbf D^\sigma_n(\tau_1,\dots,\tau_n),
\tag{11.27}
$$

with $(\mathbf D^\sigma_n)_{kk'} = \mathcal G_{0\sigma}(\tau_k - \tau_{k'}) - \alpha_\sigma\delta_{kk'}$, $\mathcal G_0$ the bath Green's function. Monte Carlo inserts and removes vertices; determinant ratios are computed with fast updates as in Section 11.3.5. The average order is $\langle n\rangle \approx \beta U\times O(1)$, so the cost grows as $(\beta U)^3$: efficient at weak to intermediate coupling and for clusters. CT-AUX (Gull *et al.*) combines this expansion with an auxiliary Ising field.

**CT-HYB (hybridisation expansion, Werner *et al.*).** Expand in the hybridisation $\Delta(\tau)$ between impurity and bath instead:

$$
\frac{Z}{Z_{\rm bath}} = \sum_{n}\int\prod_k d\tau_kd\tau'_k\ \mathrm{Tr}_{\rm loc}\Big[T_\tau e^{-\beta H_{\rm loc}}\prod_k c(\tau_k)c^\dagger(\tau'_k)\Big]\ \det\mathbf\Delta_n,
\tag{11.28}
$$

with $(\mathbf\Delta_n)_{kk'} = \Delta(\tau_k - \tau'_{k'})$. The local trace treats the full atomic Hamiltonian (multiplets, Hund's coupling $J_H$, spin-orbit) exactly; the expansion order decreases as $U$ grows. CT-HYB is the workhorse of DFT+DMFT for Hund's metals and $f$-electron systems ([Chapters 16](ch16-ab-initio-downfolding.md), [26](ch26-hunds-metals.md)) and is the natural impurity solver for the five-orbital V or Ti $d$ shells of kagome metals. Its limitations: the cost of the local trace grows exponentially with the number of orbitals, and off-diagonal hybridisations (low symmetry, spin-orbit) bring back a sign problem.

## 11.7 Analytic continuation

QMC gives imaginary-time data $G(\tau)$ or $G(i\omega_n)$ with error bars. The spectral function satisfies

$$
G(\tau) = \int_{-\infty}^{\infty}d\omega\,K(\tau,\omega)A(\omega),\qquad K(\tau,\omega) = \frac{e^{-\tau\omega}}{1 + e^{-\beta\omega}}\quad(0<\tau<\beta).
\tag{11.29}
$$

The kernel is extremely smooth: its singular values decay exponentially, so tiny changes in $G(\tau)$ (within the error bars) correspond to huge changes in $A(\omega)$. Inverting Eq. (11.29) is ill-posed, and some prior information must be added.

**Maximum entropy (MaxEnt).** Bayesian inference: maximise

$$
Q[A] = \alpha S[A] - \tfrac12\chi^2[A],\qquad S = -\int d\omega\,A(\omega)\ln\frac{A(\omega)}{m(\omega)},\qquad
\chi^2 = \sum_{ij}(G_i - \bar G_i[A])\,C^{-1}_{ij}\,(G_j - \bar G_j[A]),
\tag{11.30}
$$

where $m(\omega)$ is a default model, $C$ the covariance matrix of the QMC data (from binning or jackknife; **correlated** errors between $\tau$ points must be included), and $\alpha$ is fixed by "classic" MaxEnt or averaged over (Bryan's method). MaxEnt gives the most probable smooth spectrum compatible with the data; it systematically broadens sharp features and can shift weight at high frequency.

**Alternatives:** stochastic analytic continuation (sampling spectra with $e^{-\chi^2/2\Theta}$, Sandvik), Padé approximants on Matsubara data (accurate data needed), Nevanlinna analytic continuation (enforces causality exactly; Fei, Yeh and Gull). **Practical rules:** never continue data whose error bars you have not checked by binning; compare at least two methods; trust spectral weights and positions of well-separated peaks, not line shapes or gaps smaller than $\sim T$.

## 11.8 Worked examples

### Worked example 11.1 — The Hubbard atom in DQMC with one time slice

One site, $K = -\mu$, $L_\tau = 1$, $\Delta\tau = \beta$. Then $B_\sigma = e^{\beta\mu}e^{\sigma\lambda x}$ (numbers, not matrices) and

$$
w(x) = \tfrac12 e^{-\beta U/4}\big(1 + e^{\beta\mu + \lambda x}\big)\big(1 + e^{\beta\mu - \lambda x}\big).
$$

**Step 1.** Sum over $x = \pm1$:

$$
\sum_xw(x) = e^{-\beta U/4}\Big[1 + 2e^{\beta\mu}\cosh\lambda + e^{2\beta\mu}\Big] = e^{-\beta U/4}\Big[1 + 2e^{\beta\mu + \beta U/2} + e^{2\beta\mu}\Big].
$$

**Step 2.** Compare with the exact $Z = \sum_{\rm states}e^{-\beta E}$ of $H = U(n_\uparrow - \frac12)(n_\downarrow - \frac12) - \mu(n_\uparrow + n_\downarrow)$: energies $U/4$ (empty), $-U/4 - \mu$ (twice, singly occupied), $U/4 - 2\mu$ (double). $Z = e^{-\beta U/4}[1 + 2e^{\beta U/2 + \beta\mu} + e^{2\beta\mu}]$. ✓ Identical: for a single site $H_K$ and $H_V$ commute and there is no Trotter error at all.

**Step 3 (sign).** Both factors are positive for every $x$ and every $\mu$: no sign problem for the atom, as for any single-site problem.

### Worked example 11.2 — Acceptance ratio for a single flip

At $\Delta\tau = 0.1$, $U = 4t$: $\cosh\lambda = e^{0.2} = 1.2214$, so $\lambda = \text{arccosh}(1.2214) = 0.6411$. The current field at site $i$ is $x = +1$, which by Eq. (11.10) favours $n_\uparrow > n_\downarrow$.

**Step 1.** For the flip $x\to -x$: $\delta_\uparrow = e^{-2\lambda} - 1 = 0.2775 - 1 = -0.7225$ and $\delta_\downarrow = e^{+2\lambda} - 1 = 3.6033 - 1 = 2.6033$.

**Step 2 (a formed moment along the field).** Suppose $\langle n_\uparrow\rangle = 1 - G_{\uparrow,ii} = 0.9$ and $\langle n_\downarrow\rangle = 0.1$. Then

$$
R_\uparrow = 1 - 0.7225\times0.9 = 0.3498,\qquad R_\downarrow = 1 + 2.6033\times0.1 = 1.2603,\qquad R = 0.441 .
$$

The flip that would point the field against an existing moment is accepted with probability 0.44 only.

**Step 3 (an unpolarised site).** If $G_{\uparrow,ii} = G_{\downarrow,ii} = \tfrac12$,

$$
R = \big(1 + \tfrac12\delta_\uparrow\big)\big(1 + \tfrac12\delta_\downarrow\big) = \frac{(1 + e^{-2\lambda})(1 + e^{2\lambda})}{4} = \cosh^2\lambda = 1.492 > 1 .
$$

**Step 4 (interpretation and check).** A field $x = +1$ on its own polarises the site (for an isolated atom with one slice, $\langle n_\uparrow\rangle = e^{\lambda}/(1+e^{\lambda}) > \tfrac12$). If the site is nevertheless unpolarised, the surroundings oppose the field, and the field "costs" weight; flipping it is favoured. As $\Delta\tau\to0$, $\lambda\to\sqrt{\Delta\tau U}\to0$ and every ratio tends to 1, as it must when the field decouples. ✓

### Worked example 11.3 — Where the sign guarantee fails: from a bond to a triangle

A two-site bond is bipartite, so Eq. (11.26) applies at $\mu = 0$ for any field: $\langle s\rangle = 1$. The smallest non-bipartite cluster is the triangle. With three sites the transformation of Eq. (11.25) cannot keep all three hoppings, and the lab's 9-site triangular cluster indeed shows $\langle s\rangle < 1$ from $\beta t = 4$ on. The general lesson: one odd loop in the hopping graph is enough to destroy the guarantee, though the actual severity depends on $U$, $\beta$, filling and cluster size.

## Lab 11 — A working DQMC code, checked against exact diagonalisation

Run from the repository root:

```bash
python3 code/labs/ch11_quantum_monte_carlo.py
```

It takes about one minute of CPU time on one core and writes three figures to `docs/figures/ch11/`. The class `DQMC` is a complete finite-temperature BSS code in about 150 lines: Eq. (11.12) for the $B$ matrices (spin channel for $U>0$, charge channel for $U<0$), Eqs. (11.17)-(11.18) for the updates, Eq. (11.19) for wrapping, Eqs. (11.21)-(11.22) for stabilisation and Eq. (11.20) for symmetric measurements.

**Parts A/B — DQMC versus exact thermal averages.** The model is a 6-site Hubbard ring, $U = 4t$, $\mu = 0$, $\beta t = 3$. The exact grand-canonical averages come from full diagonalisation of all 49 $(N_\uparrow, N_\downarrow)$ sectors (4096 states). A first check at $U = 0$ verifies that the stabilised $G$ equals $(1 + e^{-\beta K})^{-1}$. Then two DQMC runs with $\Delta\tau = 0.1$ (960 measurement sweeps) and $\Delta\tau = 0.05$ (480 sweeps):

```text
exact = density n 1.00000, double occ. D 0.10291, E_kin / N -0.93888, <SzSz>_nn -0.09029
dtau = 0.1: L = 30, <sign> = 1.000, max wrap error before restabilisation = 7.7e-11
    double occ. D  DQMC  0.10582 +- 0.00070   exact  0.10291   diff/err =  4.16
    E_kin / N      DQMC -0.95315 +- 0.00602   exact -0.93888   diff/err = -2.37
    <SzSz>_nn      DQMC -0.08939 +- 0.00287   exact -0.09029   diff/err =  0.32
dtau = 0.05: L = 60, <sign> = 1.000, max wrap error before restabilisation = 3.1e-12
    double occ. D  DQMC  0.10371 +- 0.00162   exact  0.10291   diff/err =  0.49
    E_kin / N      DQMC -0.95021 +- 0.01312   exact -0.93888   diff/err = -0.86
    <SzSz>_nn      DQMC -0.09767 +- 0.00269   exact -0.09029   diff/err = -2.74
    dtau->0 extrapolation of double occ. D :  0.10300 +- 0.00218   exact  0.10291
    dtau->0 extrapolation of E_kin / N     : -0.94923 +- 0.01761   exact -0.93888
    dtau->0 extrapolation of <SzSz>_nn     : -0.10043 +- 0.00371   exact -0.09029
```

![DQMC vs ED as a function of the Trotter step](../figures/ch11/dqmc_vs_ed.png)

How to read this. The density is exactly 1 in every configuration (particle-hole symmetry, Eq. 11.26). At $\Delta\tau = 0.1$ the double occupancy is $4\sigma$ above the exact value: this is the Trotter error, of order $(\Delta\tau)^2 U t^2\sim 3\times10^{-3}$, and it shrinks by about a factor of four at $\Delta\tau = 0.05$. The $\Delta\tau^2$ extrapolation $(4D_{0.05} - D_{0.1})/3 = 0.1030\pm0.0022$ agrees with the exact $0.1029$. The kinetic energy agrees within $1\sigma$ after extrapolation. The nearest-neighbour spin correlation at $\Delta\tau = 0.05$ is $2.7\sigma$ from the exact value; with only 480 sweeps such a deviation happens a few per cent of the time, and doubling the run length is the honest way to decide (try it). This is what real QMC validation looks like: compare to exact results where you can, extrapolate controllable errors, and do not over-interpret a $2$-$3\sigma$ fluctuation in one observable.

**Part C — binning.** The double-occupancy time series (one value per sweep, averaged over the 30 time slices) and its binning analysis:

```text
bin size   error of <D>
     1   0.000781
     4   0.000916
    16   0.000700
    64   0.000770
```

![Binning analysis](../figures/ch11/dqmc_binning.png)

The error estimate is flat within noise from bin size 1: at $\beta t = 3$ on six sites, consecutive sweeps are essentially uncorrelated, and the integrated autocorrelation time is consistent with zero. At low temperature near magnetic ordering, or for the staggered structure factor, the plateau sets in only at bin sizes of tens to hundreds of sweeps; always check.

**Part D — the average sign.** $U = 4t$ (and $U = -4t$), $\Delta\tau = 0.25$, 100 measurement sweeps per point:

```text
                                        beta=2   beta=4        beta=6        beta=8
honeycomb N=12, U=4, mu=0 (half fill)   1.000    1.000         1.000         1.000
honeycomb N=12, U=4, mu=-1 (doped)      1.000    1.000         0.800(67)     0.680(90)
triangular N=9, U=4, mu=0               1.000    0.840(72)     0.480(177)    0.380(113)
kagome N=12, U=4, mu=0                  1.000    0.980(20)     0.740(103)    0.700(86)
kagome N=12, U=-4, mu=0.5 (attractive)  1.000    1.000         1.000         1.000
```

![Average sign versus inverse temperature](../figures/ch11/dqmc_average_sign.png)

Exactly as Section 11.5 predicts: the half-filled bipartite cluster and the attractive kagome cluster are sign-free for every configuration (asserted), while doping and frustration produce a sign that decays with $\beta$. These clusters are small; the decay is exponential in $\beta N$ (Eq. 11.24), so on a 100-site kagome cluster the same physics makes $\langle s\rangle$ unusably small already at $\beta t\approx 2$-$3$. The script also asserts that the sign accumulated by the Metropolis updates equals the sign of $\det(1 + B_\uparrow)\det(1 + B_\downarrow)$ recomputed from scratch.

!!! tip "Try this"
    1. Set `nstab = 1000` (no restabilisation) and $\beta t = 8$ in Part A and watch the wrap error and the observables go wrong; then restore stabilisation.
    2. Add a next-nearest-neighbour hopping $t' = -0.3t$ to the honeycomb cluster at $\mu = 0$ and measure $\langle s\rangle$: particle-hole symmetry is gone (Step 1 of Section 11.5.2 fails).
    3. On the kagome cluster at $U = -4t$, measure the s-wave pair correlation $P_s = \frac1N\sum_{ij}\langle\Delta^\dagger_i\Delta_j\rangle$ with $\Delta_i = c_{i\downarrow}c_{i\uparrow}$ (Wick: $\langle\Delta^\dagger_i\Delta_j\rangle = G_{\uparrow,ji}\,G_{\downarrow,ji}$ up to $\delta_{ij}$ terms you must derive) as a function of $\mu$, sweeping the chemical potential through the flat band. This is the first step of the research project.

## Quiz

**Q1 (single answer).** Detailed balance with the Metropolis rule requires that the proposal probability $T(c\to c')$ is

- **A.** symmetric, always
- **B.** included in the acceptance ratio if it is not symmetric
- **C.** proportional to $w(c')$
- **D.** irrelevant

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (11.2) contains $T(c'\to c)/T(c\to c')$; for symmetric proposals (single spin flip) this is 1.
    2. For asymmetric proposals (e.g. SSE insertion/removal, where there are $M - n$ empty slots but only one operator to remove) the ratio must be kept, which is where the factors $(M-n)$ in Eq. (11.8) come from.
    3. C is the heat-bath idea for the acceptance, not a requirement on $T$.

**Q2 (multiple answers).** Which statements about the Trotter error in DQMC are correct?

- **A.** The partition function has an $O(\Delta\tau^2)$ error for the asymmetric splitting.
- **B.** Equal-time observables measured with $G(l)$ of the asymmetric splitting have an $O(\Delta\tau)$ error.
- **C.** Measuring with $e^{\Delta\tau K/2}Ge^{-\Delta\tau K/2}$ removes the $O(\Delta\tau)$ error.
- **D.** The Trotter error vanishes for $U = 0$.

??? success "Answer and line-by-line reasoning"
    **A, B, C and D.**

    1. A: the asymmetric and symmetric products are related by a similarity transformation under the cyclic trace, and the symmetric one has no $O(\Delta\tau^2)$ term in the exponent.
    2. B and C: Section 11.3.6.
    3. D: at $U=0$ there is only $H_K$ and no splitting. The lab's $U=0$ check is exact to $10^{-10}$.

**Q3 (single answer).** The cost of a DQMC simulation of $N$ sites at inverse temperature $\beta$ (fixed $\Delta\tau$, sign-free) scales as

- **A.** $e^{N}$
- **B.** $N^3\beta$
- **C.** $N^2\beta^2$
- **D.** $N\beta^3$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. One sweep visits $N L_\tau$ fields, each update costs $O(N^2)$ (Eq. 11.18): $O(N^3L_\tau)$.
    2. Wrapping and stabilisation also cost $O(N^3)$ per slice.
    3. With $L_\tau = \beta/\Delta\tau$: $O(N^3\beta)$.

**Q4 (multiple answers).** In which cases is DQMC (with the standard discrete HS transformation in the appropriate channel) free of the sign problem?

- **A.** Repulsive Hubbard, square lattice, NN hopping, half filling
- **B.** Repulsive Hubbard, square lattice, $t' \ne 0$, half filling
- **C.** Attractive Hubbard, kagome lattice, any filling
- **D.** Repulsive Hubbard, honeycomb, $n = 0.9$

??? success "Answer and line-by-line reasoning"
    **A and C.**

    1. A: Eq. (11.26).
    2. B: $t'$ connects sites of the same sublattice; the particle-hole transformation flips its sign, so the two determinants differ.
    3. C: charge channel, $B_\uparrow = B_\downarrow$, weight $\propto\det^2$; the lab confirms.
    4. D: doping breaks particle-hole symmetry.

**Q5 (single answer).** The average sign behaves as $\langle s\rangle\sim e^{-\beta N\Delta f}$. Doubling both $N$ and $\beta$ changes the number of samples needed for fixed relative error by a factor

- **A.** 4
- **B.** $e^{2\beta N\Delta f}$
- **C.** $e^{6\beta N\Delta f}$
- **D.** 16

??? success "Answer and line-by-line reasoning"
    **C.**

    1. Relative error $\approx 1/(\sqrt M\langle s\rangle)$, so $M\propto\langle s\rangle^{-2} = e^{2\beta N\Delta f}$.
    2. With $\beta N\to 4\beta N$: $M\propto e^{8\beta N\Delta f}$.
    3. The ratio is $e^{6\beta N\Delta f}$. (Plus the polynomial factor from the cost per sweep.)

**Q6 (multiple answers).** Why does the kagome Hubbard model have a sign problem in DQMC?

- **A.** The lattice contains odd loops (triangles), so no sublattice sign $\epsilon_i$ with $\epsilon_i\epsilon_j = -1$ on every bond exists.
- **B.** The flat band makes the determinant singular.
- **C.** The particle-hole transformation of the down spins maps $t\to-t$ on at least some bonds, so the two determinants are unrelated.
- **D.** The kagome lattice has three sites per unit cell.

??? success "Answer and line-by-line reasoning"
    **A and C.**

    1. A and C are the argument of Section 11.5.3.
    2. B: $\det(1+B)$ is never singular because $B$ has positive-definite factors ($1 + B$ has no zero eigenvalue for the Hermitian case); flat bands make physics interesting, not determinants singular.
    3. D: the Lieb lattice also has three sites per cell and is sign-free at half filling, because it is bipartite.

**Q7 (single answer).** In the SSE, the estimator of the internal energy is

- **A.** $-\langle n\rangle/\beta$ (plus the constant added to $H$)
- **B.** $\langle n\rangle\beta$
- **C.** $\langle n^2\rangle/\beta^2$
- **D.** the average diagonal matrix element

??? success "Answer and line-by-line reasoning"
    **A.**

    1. $Z = \sum_n\frac{\beta^n}{n!}\langle(-H)^n\rangle_{\rm tr}$, so $E = -\partial_\beta\ln Z = -\frac1Z\sum_n\frac{n\beta^{n-1}}{n!}(\cdots) = -\langle n\rangle/\beta$.
    2. The constant comes from writing $H$ in terms of non-negative bond operators.

**Q8 (multiple answers).** Which statements about CT-HYB are correct?

- **A.** It expands in the hybridisation between impurity and bath.
- **B.** The full local multiplet structure (Hund's coupling, spin-orbit) is treated exactly in the local trace.
- **C.** The average expansion order grows with $U$.
- **D.** It is the standard impurity solver for multi-orbital DFT+DMFT.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A, B, D: Section 11.6.
    2. C is false: at large $U$ the impurity is more atomic and the hybridisation expansion order decreases; it is CT-INT whose order grows with $U$.

**Q9 (single answer).** Analytic continuation of $G(\tau)$ to $A(\omega)$ is ill-posed because

- **A.** $G(\tau)$ is noisy
- **B.** the kernel $K(\tau,\omega)$ has exponentially decaying singular values
- **C.** $A(\omega)$ can be negative
- **D.** Matsubara frequencies are discrete

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Noise (A) alone would not be a problem for a well-conditioned kernel.
    2. Because the singular values of $K$ decay exponentially, components of $A$ along small singular vectors are invisible in $G(\tau)$ within the noise.
    3. C is false for fermionic diagonal spectra ($A\ge0$), which MaxEnt exploits.

**Q10 (multiple answers).** A binning analysis shows the error estimate still rising at the largest bin size you can afford. You should

- **A.** quote the largest value as the error
- **B.** run longer or use a better update
- **C.** conclude the autocorrelation time is longer than your largest bin
- **D.** report the naive (bin size 1) error

??? success "Answer and line-by-line reasoning"
    **B and C.**

    1. No plateau means you do not know the error; the largest value is only a lower bound (A is dishonest without saying so).
    2. D underestimates the error by a factor $\sqrt{2\tau_{\rm int}}$.

**Q11 (single answer).** The lab measures $\langle s\rangle = 0.70\pm0.09$ on a 12-site kagome cluster at $\beta t = 8$. Assuming $\langle s\rangle = e^{-\beta N\Delta f}$, estimate $\langle s\rangle$ on a 48-site kagome cluster at the same $\beta$, $U$ and filling.

- **A.** 0.70
- **B.** 0.24
- **C.** 0.017
- **D.** $10^{-6}$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\beta N\Delta f = -\ln0.70 = 0.357$ for $N = 12$.
    2. For $N = 48$: four times larger, $1.43$; $\langle s\rangle = e^{-1.43} = 0.24$.
    3. This is a rough extrapolation (cluster shape and filling matter), but it shows why kagome DQMC is limited to modest $\beta$ and sizes. At $\beta t = 16$ on 48 sites the same estimate gives $\approx 0.06$.

**Q12 (single answer).** Equation (11.26) shows that, at half filling on a bipartite lattice, $\det(1+B_\downarrow) = e^{-\lambda\sum x}\det(1+B_\uparrow)$. A direct consequence is

- **A.** $\langle n_{i\uparrow}\rangle = \langle n_{i\downarrow}\rangle$ in every configuration
- **B.** $G_\downarrow$ is determined by $G_\uparrow$ in every configuration, $G_{\downarrow,ij} = \delta_{ij} - \epsilon_i\epsilon_jG_{\uparrow,ji}$
- **C.** the double occupancy is zero
- **D.** the spin correlations vanish

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Under Eq. (11.25) $\langle c_{i\downarrow}c^\dagger_{j\downarrow}\rangle = \epsilon_i\epsilon_j\langle d^\dagger_id_j\rangle = \epsilon_i\epsilon_j(\delta_{ij} - \langle d_jd^\dagger_i\rangle)$ and the $d$ fermions have the up-spin Green's function.
    2. Hence $G_{\downarrow,ij} = \epsilon_i\epsilon_j(\delta_{ij} - G_{\uparrow,ji}) = \delta_{ij} - \epsilon_i\epsilon_jG_{\uparrow,ji}$.
    3. On the diagonal $1 - G_{\downarrow,ii} = G_{\uparrow,ii}$, so $\langle n_{i\uparrow}\rangle + \langle n_{i\downarrow}\rangle = 1$ in every configuration (which is why the lab's density is exactly 1), not A. Production codes use B to halve the cost.

## Practice problems

### Problem 11.1 — Charge-channel Hubbard-Stratonovich identity  (difficulty: ★☆☆)

Prove that for $U<0$, $e^{-\Delta\tau U(n_\uparrow - \frac12)(n_\downarrow - \frac12)} = \frac12e^{-\Delta\tau|U|/4}\sum_{x=\pm1}e^{\lambda x(n_\uparrow + n_\downarrow - 1)}$ with $\cosh\lambda = e^{\Delta\tau|U|/2}$, and show that the resulting DQMC weight is non-negative on any lattice and at any filling.

??? success "Solution (line by line)"
    **Step 1.** Write $U = -|U|$. The left side is $e^{+\Delta\tau|U|(n_\uparrow-\frac12)(n_\downarrow-\frac12)}$.

    **Step 2.** States with $n_\uparrow = n_\downarrow$ (empty, double): $(n_\uparrow-\frac12)(n_\downarrow-\frac12) = +\frac14$, left side $e^{\Delta\tau|U|/4}$; right side: $n_\uparrow + n_\downarrow - 1 = \mp1$, so $\frac12e^{-\Delta\tau|U|/4}(e^{\lambda} + e^{-\lambda}) = e^{-\Delta\tau|U|/4}\cosh\lambda = e^{\Delta\tau|U|/4}$. ✓

    **Step 3.** Singly occupied: left side $e^{-\Delta\tau|U|/4}$; right side $n_\uparrow + n_\downarrow - 1 = 0$, so $\frac12e^{-\Delta\tau|U|/4}\cdot2$. ✓

    **Step 4.** The field couples identically to both spins: $B_\uparrow(l) = B_\downarrow(l) = e^{-\Delta\tau K}e^{\lambda X_l}$, and a scalar factor $e^{-\lambda\sum_ix_{il}}$ per slice. Hence

    $$
    \boxed{w(\{x\}) = \Big(\tfrac12e^{-\Delta\tau|U|/4}\Big)^{NL_\tau}e^{-\lambda\sum_{il}x_{il}}\big[\det(1 + B(L_\tau)\cdots B(1))\big]^2 \ge 0}
    $$

    for real $K$, i.e. any lattice and any $\mu$ (the hopping matrix enters only through $K$, and nothing required bipartiteness).

    **Check.** The flip ratio in the lab includes the scalar factor $e^{2\lambda x}$ (the code's `np.exp(2 * lam * xi) if self.charge`). With complex hoppings (magnetic flux, spin-orbit), the square becomes $|\det|^2$ only if $B_\downarrow = B_\uparrow^*$, i.e. with time-reversal symmetry.

### Problem 11.2 — The determinant identity for one mode  (difficulty: ★☆☆)

Verify Eq. (11.11) for a single fermionic mode with $\hat A_l = a_lc^\dagger c$, and for two modes with $\hat A = c^\dagger Ac$, $A = \begin{pmatrix}0&\theta\\\theta&0\end{pmatrix}$.

??? success "Solution (line by line)"
    **Step 1.** One mode: $e^{a_1n}\cdots e^{a_Ln} = e^{(\sum a_l)n}$; trace over $n\in\{0,1\}$: $1 + e^{\sum a_l}$. Right side: $\det(1 + e^{a_1}\cdots e^{a_L}) = 1 + e^{\sum a_l}$. ✓

    **Step 2.** Two modes: eigenvalues of $A$ are $\pm\theta$ with eigenvectors $(1,\pm1)/\sqrt2$, so $\hat A = \theta f^\dagger_+f_+ - \theta f^\dagger_-f_-$.

    **Step 3.** $\mathrm{Tr}\,e^{\hat A} = (1 + e^\theta)(1 + e^{-\theta}) = 2 + 2\cosh\theta$.

    **Step 4.** $e^A = \begin{pmatrix}\cosh\theta&\sinh\theta\\\sinh\theta&\cosh\theta\end{pmatrix}$, $\det(1 + e^A) = (1+\cosh\theta)^2 - \sinh^2\theta = 1 + 2\cosh\theta + \cosh^2\theta - \sinh^2\theta = 2 + 2\cosh\theta$.

    $$
    \boxed{\mathrm{Tr}\,e^{\hat A} = \det(1 + e^{A}) = 2(1 + \cosh\theta)}
    $$

    **Check.** At $\theta = 0$: 4, the dimension of the two-mode Fock space. ✓

### Problem 11.3 — The Sherman-Morrison update  (difficulty: ★★☆)

Starting from $G = (1+A)^{-1}$ and $A' = A(1 + \delta e_ie_i^T)$, derive Eqs. (11.17) and (11.18) and verify numerically (in a few lines of numpy) on a random $4\times4$ matrix $A$ with positive eigenvalues.

??? success "Solution (line by line)"
    **Step 1.** $1 + A' = 1 + A + \delta Ae_ie_i^T$. Factor $(1+A)$ out on the left: $1 + A' = (1+A)[1 + \delta(1+A)^{-1}Ae_ie_i^T] = (1+A)[1 + \delta(1 - G)e_ie_i^T]$, using $(1+A)^{-1}A = 1 - (1+A)^{-1} = 1 - G$.

    **Step 2.** Determinant lemma: $\det(1 + uv^T) = 1 + v^Tu$. With $u = \delta(1-G)e_i$, $v = e_i$: $\det(1 + A')/\det(1+A) = 1 + \delta(1 - G)_{ii} = 1 + \delta(1 - G_{ii})$. This is Eq. (11.17).

    **Step 3.** Inverse: $G' = [1 + uv^T]^{-1}G = \Big[1 - \frac{uv^T}{1 + v^Tu}\Big]G$, so $G'_{jk} = G_{jk} - \frac{\delta}{R}[(1-G)e_i]_j\,G_{ik} = G_{jk} - \frac\delta R(\delta_{ji} - G_{ji})G_{ik}$.

    $$
    \boxed{R = 1 + \delta(1 - G_{ii}),\qquad G'_{jk} = G_{jk} - \frac{\delta}{R}(\delta_{ji} - G_{ji})G_{ik}}
    $$

    **Step 4 (numerical check).**

    ```python
    import numpy as np
    rng = np.random.default_rng(0)
    M = rng.normal(size=(4, 4)); A = M @ M.T + 0.1 * np.eye(4)
    G = np.linalg.inv(np.eye(4) + A); i, d = 2, 0.7
    Ap = A @ (np.eye(4) + d * np.outer(np.eye(4)[i], np.eye(4)[i]))
    R = 1 + d * (1 - G[i, i])
    print(np.linalg.det(np.eye(4) + Ap) / np.linalg.det(np.eye(4) + A) - R)   # ~1e-16
    col = -G[:, i].copy(); col[i] += 1
    print(np.abs(G - d / R * np.outer(col, G[i]) - np.linalg.inv(np.eye(4) + Ap)).max())
    ```

    Both printed numbers are at the $10^{-15}$ level. **Check:** $\delta = 0$ gives $R = 1$, $G' = G$.

### Problem 11.4 — Trotter error of the Hubbard dimer  (difficulty: ★★☆)

For the symmetric splitting, the leading Trotter correction to the free energy is of order $\Delta\tau^2$ times expectation values of the double commutators $[H_K,[H_K,H_V]]$ and $[H_V,[H_V,H_K]]$, with numerical prefactors between $\frac1{24}$ and $\frac1{12}$. Without computing the commutators, estimate the size of the Trotter error in the double occupancy for the lab's 6-site ring at $\Delta\tau = 0.1$ and $0.05$, and compare with the lab.

??? success "Solution (line by line)"
    **Step 1.** The leading error is $O(\Delta\tau^2)$ with a prefactor built from double commutators, each of order $t^2U$ or $tU^2$ (energy cubed).

    **Step 2.** The double occupancy is $D = \partial F/\partial U$ per site. Differentiating $\delta F/N\sim c\,\Delta\tau^2(t^2U + tU^2)$ with $c\sim\frac{1}{12}$ to $\frac1{24}$ gives $\delta D\sim c\,\Delta\tau^2(t^2 + 2tU)$.

    **Step 3.** With $t = 1$, $U = 4$: $t^2 + 2tU = 9$. At $\Delta\tau = 0.1$: $\delta D\sim 9\times0.01\times(\frac1{24}\text{ to }\frac1{12}) = 0.004$ to $0.008$. At $\Delta\tau = 0.05$: four times smaller, $0.001$ to $0.002$.

    $$
    \boxed{\delta D(\Delta\tau = 0.1)\sim 5\times10^{-3},\qquad \delta D(0.05)\sim 1.3\times10^{-3}}
    $$

    **Step 4.** The lab finds $D_{0.1} - D_{\rm exact} = 0.0029\pm0.0007$ and $D_{0.05} - D_{\rm exact} = 0.0008\pm0.0016$, consistent with the estimate at the factor-of-two level and with the $\Delta\tau^2$ scaling. **Check:** sign and size are plausible; for a quantitative answer extrapolate numerically, as the lab does.

### Problem 11.5 — SSE for a single dimer  (difficulty: ★★☆)

For $H = J\mathbf S_1\cdot\mathbf S_2$, write $-H = J(H_1 - H_2) - J/4$ with $H_1 = \frac14 - S^z_1S^z_2$, $H_2 = \frac12(S^+_1S^-_2 + {\rm h.c.})$. (a) Show that in the SSE only even numbers of $H_2$ appear. (b) Compute $Z$ by summing the series exactly and check against $Z = e^{3\beta J/4} + 3e^{-\beta J/4}$.

??? success "Solution (line by line)"
    **Step 1.** $H_2$ flips $|{\uparrow\downarrow}\rangle\leftrightarrow|{\downarrow\uparrow}\rangle$; a non-zero trace needs the state to return to itself, so the number of $H_2$ is even. With $J>0$ the sign $(-1)^{n_2}$ is $+1$: no sign problem for a bipartite bond.

    **Step 2.** In the antiparallel subspace $\{|{\uparrow\downarrow}\rangle,|{\downarrow\uparrow}\rangle\}$, $H_1 = \frac12\mathbb 1$ and $H_2 = \frac12\sigma^x$, so $H_1 - H_2 = \frac12(1 - \sigma^x)$ with eigenvalues $0$ (triplet $S^z=0$) and $1$ (singlet). In the parallel subspace $H_1 = H_2 = 0$.

    **Step 3.** The series: $\mathrm{Tr}\,e^{\beta J(H_1 - H_2)} = 2\cdot1\ (\text{parallel}) + e^{0} + e^{\beta J} = 3 + e^{\beta J}$.

    **Step 4.** Restore the constant: $Z = e^{-\beta J/4}(3 + e^{\beta J}) = 3e^{-\beta J/4} + e^{3\beta J/4}$.

    $$
    \boxed{Z = e^{3\beta J/4} + 3e^{-\beta J/4}}
    $$

    **Check.** Singlet at $-3J/4$, triplet at $+J/4$. ✓ The SSE energy estimator $-\langle n\rangle/\beta - J/4$ gives $E = -\partial_\beta\ln Z$ in this example (do the sum $\sum_n\frac{n(\beta J)^n}{n!}$ to see it).

### Problem 11.6 — Average sign and accessible temperatures for kagome  (difficulty: ★★☆)

Assume $\langle s\rangle = e^{-\beta N\Delta f}$ with $\Delta f$ fixed by the lab's 12-site kagome result $\langle s\rangle = 0.70$ at $\beta t = 8$. You need $\langle s\rangle\ge0.05$ for a useful calculation. What is the lowest temperature reachable on $N = 27$, $48$ and $108$ sites? Compare with the CDW temperature of CsV$_3$Sb$_5$ ($\approx 94$ K) for $t\approx0.5$ eV, as a rough scale.

??? success "Solution (line by line)"
    **Step 1.** $\Delta f = -\ln(0.70)/(8\cdot12) = 0.357/96 = 3.71\times10^{-3}\,t$.

    **Step 2.** Condition $\beta N\Delta f\le\ln20 = 3.0$: $\beta_{\max} = 3.0/(N\Delta f)$.

    **Step 3.** $N = 27$: $\beta_{\max}t = 3.0/(27\times3.71\times10^{-3}) = 30$. $N = 48$: $16.8$. $N = 108$: $7.5$.

    $$
    \boxed{T_{\min}\approx t/30,\ t/17,\ t/7.5\ \ (N = 27, 48, 108)}
    $$

    **Step 4.** With $t\approx0.5$ eV $\approx5800$ K: $T_{\min}\approx190$ K, $340$ K, $770$ K. All are above 94 K.

    **Check and caveat.** $\Delta f$ depends on $U$, filling and $\beta$ itself (it is the free-energy difference at that temperature), so this is an order-of-magnitude estimate; but it explains why unbiased finite-temperature QMC on kagome metals cannot reach the CDW, and why weak-coupling methods, DMFT and DMRG are used instead.

### Problem 11.7 — Jackknife for a ratio  (difficulty: ★★☆)

You have $n = 10$ bins of $(\langle Os\rangle_j, \langle s\rangle_j)$. Write the jackknife estimator for $\langle O\rangle = \langle Os\rangle/\langle s\rangle$ and its error, and show that the jackknife removes the $O(1/n)$ bias of the naive ratio of means.

??? success "Solution (line by line)"
    **Step 1.** Leave-one-out means: $\overline{Os}^{(j)} = \frac{1}{n-1}\sum_{k\ne j}(Os)_k$, $\bar s^{(j)}$ similarly; $f_j = \overline{Os}^{(j)}/\bar s^{(j)}$; $\bar f = \frac1n\sum f_j$.

    **Step 2.** Error: $\sigma^2_f = \frac{n-1}{n}\sum_j(f_j - \bar f)^2$ (Eq. 11.4). The factor $n-1$ compensates for the leave-one-out samples being highly correlated.

    **Step 3.** Bias: for a smooth $f(\bar x)$ of a mean over $m$ samples, $\mathbb E f(\bar x) = f(\mu) + \frac{b}{m} + O(m^{-2})$. The full estimate $f_{\rm all}$ has bias $b/n$, each $f_j$ has bias $b/(n-1)$.

    **Step 4.** The combination $f_{\rm JK} = nf_{\rm all} - (n-1)\bar f$ has bias $n\frac bn - (n-1)\frac{b}{n-1} = 0$ at $O(1/n)$.

    $$
    \boxed{f_{\rm JK} = n f_{\rm all} - (n-1)\bar f,\qquad \sigma_f^2 = \frac{n-1}{n}\sum_j(f_j-\bar f)^2}
    $$

    **Check.** If $s\equiv1$ (no sign problem), $f_j$ are leave-one-out means of $O$ and the formula reduces to the standard error of the mean. ✓

### Problem 11.8 — Pair correlations in the attractive Hubbard model from Wick's theorem  (difficulty: ★★★)

In a fixed HS configuration of the charge-channel DQMC, derive $\langle\Delta^\dagger_i\Delta_j\rangle$ for $\Delta_i = c_{i\downarrow}c_{i\uparrow}$ in terms of $G_\uparrow$ and $G_\downarrow$, including $i = j$.

??? success "Solution (line by line)"
    **Step 1.** $\Delta^\dagger_i\Delta_j = c^\dagger_{i\uparrow}c^\dagger_{i\downarrow}c_{j\downarrow}c_{j\uparrow}$. Reorder: $= c^\dagger_{i\uparrow}c_{j\uparrow}\,c^\dagger_{i\downarrow}c_{j\downarrow}$ (moving $c_{j\uparrow}$ past two operators: sign $+1$; moving it past $c^\dagger_{i\downarrow}$ and $c_{j\downarrow}$, both different spin, gives $(-1)^2$).

    **Step 2.** For fixed $\{x\}$ the two spins are independent free fermions, so the expectation factorises: $\langle c^\dagger_{i\uparrow}c_{j\uparrow}\rangle\langle c^\dagger_{i\downarrow}c_{j\downarrow}\rangle$.

    **Step 3.** $\langle c^\dagger_{i\sigma}c_{j\sigma}\rangle = \delta_{ij} - \langle c_{j\sigma}c^\dagger_{i\sigma}\rangle = \delta_{ij} - G_{\sigma,ji}$.

    $$
    \boxed{\langle\Delta^\dagger_i\Delta_j\rangle_{\{x\}} = (\delta_{ij} - G_{\uparrow,ji})(\delta_{ij} - G_{\downarrow,ji})}
    $$

    In the charge channel $G_\uparrow = G_\downarrow$, so it is $(\delta_{ij} - G_{ji})^2$.

    **Step 4.** The s-wave pair structure factor is $P_s = \frac1N\sum_{ij}\langle\Delta^\dagger_i\Delta_j\rangle$; at $i = j$ the term is $(1 - G_{ii})^2 = \langle n_{i\uparrow}\rangle\langle n_{i\downarrow}\rangle$ = the double occupancy for this configuration. ✓ **Check:** at $U = 0$ and $T\to0$ in a large system $P_s$ stays $O(1)$; in a superconductor it grows $\propto N$ (off-diagonal long-range order) below $T_c$ in 3D, or as a power of $N$ below $T_{\rm BKT}$ in 2D.

## Research project — Flat-band superconductivity on kagome and Lieb lattices from sign-free DQMC

!!! info "At a glance"
    **Question:** For the attractive Hubbard model with a flat band (kagome, Lieb), how do the superfluid weight $D_s$ and the BKT temperature depend on filling of the flat band, on $|U|$ and on the quantum geometry of the flat-band states, and when does the mean-field "quantum-metric" prediction fail? **Test beds:** kagome (flat band touching a dispersive band at $\Gamma$), Lieb (flat band touching at M), a breathing-kagome or $t$-$t'$ kagome variant where the flat band is isolated; materials motivation from flat-band kagome compounds and moiré systems ([Chapter 30](ch30-moire-flat-bands.md)). **Methods:** sign-free DQMC (charge channel), superfluid weight from current-current correlations, BKT analysis, comparison with BCS mean field. **Compute:** workstation to small cluster: $N\sim 48$-$192$ sites, $\beta t$ up to $\sim 20$ (roughly $10^3$-$10^4$ core-hours with a compiled DQMC code). **Target journals:** Phys. Rev. B; a clear statement about the validity of the geometric bound at strong coupling could fit Phys. Rev. Lett. or npj Quantum Materials if it is new.

### Why it matters
In a flat band the conventional BCS superfluid weight $\propto 1/m^*$ vanishes, yet mean-field theory predicts a finite superfluid weight proportional to $|U|$ times an integral of the quantum metric of the flat-band Bloch states (Peotta and Törmä, Nat. Commun. **6**, 8944 (2015)). This links superconductivity to band geometry and is central to the discussion of twisted bilayer graphene and of kagome flat-band materials. Because the attractive Hubbard model is sign-free on any lattice (Problem 11.1), the mean-field prediction can be tested exactly at finite temperature.

### The open question
How accurate is the geometric (mean-field) superfluid weight at intermediate and strong coupling and at finite temperature for kagome, where the flat band touches a dispersive band (so the "isolated flat band" assumptions of the simplest theories fail)? How does $T_{\rm BKT}$ scale with $|U|$ and with partial flat-band filling? Several DQMC studies of flat-band superconductivity exist: search arXiv (keywords: flat band, superfluid weight, quantum metric, determinant quantum Monte Carlo, kagome, Lieb) and identify precisely which lattices, fillings and observables have not been covered before you start.

### Plan, step by step
1. **Validate.** Use the lab's charge-channel DQMC on the 12-site kagome cluster; compare density, double occupancy and $P_s$ with ED (the lab's `exact_thermal` works up to 6-8 sites for a full grand-canonical check; use a 6-site Lieb fragment or a 2-unit-cell kagome strip). *Checkpoint:* agreement within $2\sigma$ after $\Delta\tau^2$ extrapolation.
2. **Superfluid weight estimator.** Implement the Scalapino-White-Zhang criterion: the superfluid weight is proportional to $-\langle k_x\rangle - \Lambda^T_{xx}$, where $\langle k_x\rangle$ is the kinetic energy of the $x$-bonds and $\Lambda^T_{xx} = \lim_{q_y\to0}\Lambda_{xx}(q_x = 0, q_y, i\omega_m = 0)$ is the transverse current-current correlation function; derive the estimator for the three-site kagome unit cell yourself with Wick's theorem (it needs the time-displaced Green's function $G(\tau, 0)$, so implement that with the same UDV stabilisation) and take the normalisation from Scalapino, White and Zhang (1993). *Checkpoint:* at $U = 0$ and low $T$, $D_s$ equals the band-theory Drude weight of the same cluster; at high $T$ it goes to zero.
3. **Mean-field reference.** Compute the BCS mean-field superfluid weight including the geometric contribution on the same lattice and filling (multi-band BdG with the full Bloch states).
4. **Production.** Kagome with $|U|/t\in\{1, 2, 4, 6\}$, chemical potential scanned through the flat band (with the `scslib` sign convention, $H = -t\sum c^\dagger c$ with $t>0$ puts the flat band at $+2t$), $L = 4, 6, 8$ ($N = 48, 108, 192$), $\beta t$ from 2 to 20. Repeat for Lieb.
5. **BKT analysis.** Locate $T_{\rm BKT}$ from the universal jump $D_s(T_{\rm BKT}) = \frac{2T_{\rm BKT}}{\pi}$ (Nelson-Kosterlitz) with finite-size scaling; cross-check with the pair structure factor scaling $P_s\propto L^{2-\eta}$, $\eta = 1/4$.

### What makes it publishable
Exact (sign-free) finite-temperature data for $D_s(T)$ and $T_{\rm BKT}$ versus flat-band filling and $|U|$ on kagome, quantitatively compared with the geometric mean-field theory, with a clear statement of where and why they differ (e.g. touching dispersive band, pairing fluctuations at weak $|U|$, phase separation or CDW competition at commensurate fillings). Figures: $D_s(T)$ curves with the BKT line; $T_{\rm BKT}$ versus $\nu$ (flat-band filling) for kagome vs Lieb; ratio of DQMC to mean-field $D_s$ versus $|U|$.

### Risks, controls and how to know you are wrong
* **Competing orders.** At some commensurate fillings the attractive model has degenerate CDW and SC orders (an SU(2) pseudospin symmetry at half filling on bipartite lattices); measure the CDW structure factor too.
* **Finite-size effects** are severe for BKT; use at least three sizes and the universal-jump criterion consistently.
* **Trotter error** in current correlations: extrapolate in $\Delta\tau^2$ for a few points.
* **Autocorrelation** grows near $T_{\rm BKT}$; check binning plateaus (Part C of the lab).
* If your $D_s$ at $U = 0$ does not reproduce the band Drude weight, the estimator or the twist/current definition is wrong.

### Starting point in this repository
`code/labs/ch11_quantum_monte_carlo.py`: the `DQMC` class already supports $U<0$ (charge channel). Add (i) the time-displaced Green's function $G(\tau,0) = B(\tau)\cdots B(1)G(0)$ with the same UDV stabilisation; (ii) the paramagnetic current operator on kagome bonds and its correlation function; (iii) a vectorised or compiled inner loop (the pure-Python update is fine for $N\lesssim 50$ but not for production). The lattice comes from `lattices.kagome().cluster((L, L))`.

## Further reading

* R. Blankenbecler, D. J. Scalapino and R. L. Sugar, *Phys. Rev. D* **24**, 2278 (1981) — the determinant method.
* J. E. Hirsch, *Phys. Rev. B* **28**, 4059 (1983) (discrete HS transformation); *Phys. Rev. B* **31**, 4403 (1985) (2D Hubbard model).
* S. R. White, D. J. Scalapino, R. L. Sugar, E. Y. Loh, J. E. Gubernatis and R. T. Scalettar, *Phys. Rev. B* **40**, 506 (1989) — stabilisation and 2D Hubbard results.
* E. Y. Loh *et al.*, *Phys. Rev. B* **41**, 9301 (1990) — the sign problem; M. Troyer and U.-J. Wiese, *Phys. Rev. Lett.* **94**, 170201 (2005) — NP-hardness.
* C. Wu and S.-C. Zhang, *Phys. Rev. B* **71**, 155115 (2005) — sufficient condition for absence of the sign problem.
* F. F. Assaad and H. G. Evertz, "World-line and determinantal quantum Monte Carlo methods for spins, phonons and electrons", in *Computational Many-Particle Physics*, Lecture Notes in Physics **739** (Springer, 2008).
* A. W. Sandvik, *Phys. Rev. B* **59**, R14157 (1999); O. F. Syljuåsen and A. W. Sandvik, *Phys. Rev. E* **66**, 046701 (2002) — SSE with operator and directed loops.
* A. N. Rubtsov, V. V. Savkin and A. I. Lichtenstein, *Phys. Rev. B* **72**, 035122 (2005); P. Werner *et al.*, *Phys. Rev. Lett.* **97**, 076405 (2006); E. Gull *et al.*, *Rev. Mod. Phys.* **83**, 349 (2011) — continuous-time solvers.
* M. Jarrell and J. E. Gubernatis, *Phys. Rep.* **269**, 133 (1996) — maximum entropy.
* D. J. Scalapino, S. R. White and S. C. Zhang, *Phys. Rev. B* **47**, 7995 (1993) — superfluid weight and Drude weight from QMC.
* J. P. F. LeBlanc *et al.* (Simons Collaboration), *Phys. Rev. X* **5**, 041041 (2015) — benchmark of many methods for the 2D Hubbard model.
* J. Gubernatis, N. Kawashima and P. Werner, *Quantum Monte Carlo Methods* (Cambridge University Press, 2016); F. Becca and S. Sorella, *Quantum Monte Carlo Approaches for Correlated Systems* (Cambridge University Press, 2017).
