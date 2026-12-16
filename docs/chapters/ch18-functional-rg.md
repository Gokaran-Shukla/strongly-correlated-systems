# Chapter 18 — The functional renormalisation group

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch18-functional-rg/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch18-functional-rg/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive the two exact functional flow equations, Polchinski's (for the Wilsonian effective interaction) and Wetterich's (for the one-particle-irreducible effective action), and see why fermionic fRG almost always uses the second.
    - Expand the Wetterich equation in vertices, truncate it at one loop, and write the flow of the antisymmetrised four-point vertex and its SU(2)-reduced form explicitly, with every sign fixed.
    - Choose a regulator (momentum, $\Omega$, temperature or interaction flow) knowing what each one does to ferromagnetic and small-$\mathbf q$ fluctuations.
    - Discretise the vertex in N patches, derive the two-patch "g-ology" equations of the square-lattice van Hove problem, and read off AF versus $d$-wave pairing.
    - Set up the channel decomposition and the truncated-unity fRG (TU-FRG) in matrix form, including the orbital (sublattice) indices you need for kagome.
    - Diagnose the instability from the diverging vertex, extract order-parameter form factors, and state clearly what one-loop fRG can and cannot claim.

**Prerequisites:** Chapters [3](ch03-greens-functions.md), [4](ch04-linear-response.md), [5](ch05-fermi-liquid.md), [9](ch09-mean-field.md), [17](ch17-rpa-instabilities.md) · **Lab:** `code/labs/ch18_functional_rg.py` · **Test beds:** square lattice (van Hove filling, $t$-$t'$ Hubbard), kagome at the p-type and m-type van Hove fillings, AV$_3$Sb$_5$

Conventions: $\hbar = k_B = 1$. A momentum-frequency label $k = (\mathbf k, i\omega_n)$; $\int_k \equiv \frac{T}{N}\sum_{\mathbf k, n}$. Free propagator $G_0(k) = 1/(i\omega_n - \xi_{\mathbf k})$ with $\xi_{\mathbf k} = \varepsilon_{\mathbf k} - \mu$. Square lattice: $\varepsilon_{\mathbf k} = -2t(\cos k_x + \cos k_y) - 4t'\cos k_x\cos k_y$. Kagome: scslib convention $H = -t\sum c^\dagger c$, $t>0$, upper (p-type) van Hove singularity at $E = 0$ ($n = 5/12$ per spin and site), lower (m-type) at $E = -2t$ ($n = 3/12$), flat band at $+2t$ (Chapter [17](ch17-rpa-instabilities.md), Eq. (17.16)). Interaction written as

$$
H_{\rm int} = \frac{1}{2N}\sum_{\mathbf k_1\mathbf k_2\mathbf k_3}\sum_{\sigma\sigma'} V(\mathbf k_1,\mathbf k_2,\mathbf k_3)\,
c^\dagger_{\mathbf k_3\sigma}c^\dagger_{\mathbf k_4\sigma'}c_{\mathbf k_2\sigma'}c_{\mathbf k_1\sigma},\qquad \mathbf k_4 = \mathbf k_1 + \mathbf k_2 - \mathbf k_3 ,
$$

so the Hubbard model has $V = U$. With these conventions **a positive vertex is repulsive**, and every divergence of the flow is a divergence of $V$, not of $-V$.

---

## 18.1 Why a renormalisation group for itinerant fermions

Chapter [17](ch17-rpa-instabilities.md) found instabilities by looking for the first eigenvalue of $U\chi^0(\mathbf q)$ (or of the pairing kernel) to reach one. Each RPA sums one infinite class of diagrams, either bubbles or ladders, and ignores how the classes feed each other. That is a good approximation when one channel is much more singular than the others. At a van Hove filling it is not.

On the square lattice at $\mu = 0$, $t' = 0$, two bubbles diverge as $\ln^2(\Lambda_0/\Lambda)$ simultaneously. The particle-particle bubble at zero total momentum is one; the particle-hole bubble at $\mathbf Q = (\pi,\pi)$ is the other ([Chapter 17](ch17-rpa-instabilities.md), Section 17.5.1). Antiferromagnetic fluctuations act as an attraction in the $d_{x^2-y^2}$ Cooper channel, and pairing fluctuations feed back on the particle-hole vertex. On kagome the three van Hove points $M_{1,2,3}$ are connected by the $M$ vectors, spin, charge, bond and pairing channels all couple to the same patches, and sublattice interference decides which couplings exist at all.

A scheme is needed that

1. treats all channels on equal footing, without deciding in advance which one wins,
2. resolves the momentum dependence of the vertex well enough to tell $s$, $d$, $f$ or bond order apart, and
3. is controlled at weak coupling, where the logarithms rather than the bare $U$ decide the outcome.

The renormalisation group integrates out fermions shell by shell towards the Fermi surface; each step is a small one-loop correction to the current vertex, so the channels exchange information continuously. In the functional RG (fRG) you follow the full (discretised) momentum-dependent vertex. The flow either stays finite (a Fermi liquid with renormalised interactions) or diverges at a scale $\Lambda_c$, and the momentum structure of the diverging vertex tells you which order wants to form.

!!! note "What fRG adds to RPA, in one sentence"
    One-loop fRG with a static vertex contains RPA in every channel and the ladder in the Cooper channel as special cases (Section 18.4.4), and in addition it contains the feedback between channels ("parquet-like" mixing), which is exactly what turns antiferromagnetic fluctuations into $d$-wave pairing.

---

## 18.2 Exact flow equations: Polchinski and Wetterich

### 18.2.1 The regulated theory

Write the grand-canonical partition function as a Grassmann integral,

$$
Z = \int\mathcal D\bar\psi\mathcal D\psi\; e^{-S[\bar\psi,\psi]},\qquad
S = -(\bar\psi, G_0^{-1}\psi) + V[\bar\psi,\psi],
$$

with $(\bar\psi, G_0^{-1}\psi) = \sum_k\bar\psi_k(i\omega_n - \xi_{\mathbf k})\psi_k$ and $V$ the interaction. Now introduce a flow parameter $\Lambda$ by replacing the free propagator with a regulated one:

$$
G_0(k)\ \longrightarrow\ G_0^\Lambda(k) = \Theta^\Lambda(k)\,G_0(k),\qquad
\Theta^{\Lambda_0} = 0,\quad \Theta^{\Lambda\to 0} = 1 .
\tag{18.1}
$$

$\Theta^\Lambda$ suppresses the modes "above" the scale $\Lambda$ in some sense still to be chosen (Section 18.5). At $\Lambda_0$ nothing propagates and the effective vertices equal the bare ones. At $\Lambda = 0$ the full theory is recovered. All the physics is in the path between.

### 18.2.2 The Polchinski equation

Consider first a bosonic field $\phi$ with Gaussian measure of covariance (propagator) $C$; the fermionic case differs only by signs. Let $C^\Lambda$ be the covariance of the high-energy modes, those *above* the scale $\Lambda$: $C^{\Lambda_0} = 0$ (nothing integrated yet) and $C^{\Lambda\to0} = C$ (everything integrated). The **Wilsonian effective interaction** $\mathcal V^\Lambda$ is the interaction felt by the remaining low-energy field $\phi$ after the high-energy part $\chi$ has been integrated out:

$$
e^{-\mathcal V^\Lambda[\phi]} = \int d\mu_{C^\Lambda}(\chi)\; e^{-V[\phi + \chi]},\qquad \mathcal V^{\Lambda_0} = V ,
$$

where $d\mu_D$ is the normalised Gaussian measure with covariance $D$. (Some authors use the complementary covariance $C - C^\Lambda$; the equation below changes only by the sign of $\dot C$.)

The only identity needed is the "heat equation" of Gaussian integrals. For any function $F$,

$$
\frac{\partial}{\partial C_{ij}}\int d\mu_C(\chi)\,F(\phi + \chi) = \frac12\,\partial_i\partial_j\int d\mu_C(\chi)\,F(\phi + \chi),
$$

which follows by Fourier transforming $F$: $\int d\mu_C\,e^{i p\cdot(\phi+\chi)} = e^{ip\cdot\phi - \frac12 p\cdot C p}$, whose $C_{ij}$ derivative is $-\frac12 p_ip_j$ times itself, the same as $\frac12\partial_i\partial_j$ acting on $e^{ip\cdot\phi}$. Differentiate with respect to $\Lambda$, using $\partial_\Lambda C^\Lambda \equiv \dot C^\Lambda$:

$$
\partial_\Lambda e^{-\mathcal V^\Lambda} = \frac12\dot C^\Lambda_{ij}\,\partial_i\partial_j e^{-\mathcal V^\Lambda}
= \frac12\dot C^\Lambda_{ij}\left[\partial_i\mathcal V^\Lambda\,\partial_j\mathcal V^\Lambda - \partial_i\partial_j\mathcal V^\Lambda\right]e^{-\mathcal V^\Lambda}.
$$

Dividing by $-e^{-\mathcal V^\Lambda}$ gives the **Polchinski equation**

$$
\partial_\Lambda\mathcal V^\Lambda[\phi] = \frac12\,\mathrm{Tr}\!\left[\dot C^\Lambda\,\frac{\delta^2\mathcal V^\Lambda}{\delta\phi\delta\phi}\right]
-\frac12\left(\frac{\delta\mathcal V^\Lambda}{\delta\phi},\,\dot C^\Lambda\,\frac{\delta\mathcal V^\Lambda}{\delta\phi}\right).
\tag{18.2}
$$

The first term is a one-loop "tadpole" closing two legs of one vertex with the scale propagator $\dot C$. The second is a *tree* term joining two vertices by one $\dot C$ line. Expanding $\mathcal V^\Lambda$ in powers of $\phi$ gives the flow of the connected, amputated $m$-point functions. Because of the tree term, the flow of the four-point function involves the six-point function at tree level *and* the four-point function times itself only through reducible trees. The effective interaction defined this way is not one-particle irreducible. For fermions the same derivation goes through with Grassmann derivatives; the loop term gets a minus sign (closed fermion loop) and the ordering of derivatives matters.

Eq. (18.2) is Polchinski's exact RG equation [Polchinski 1984], an exact version of Wilson's momentum-shell integration and the natural tool for rigorous work; Salmhofer and Honerkamp [2001] derived fermionic one-loop flows both from it and from the 1PI version below.

### 18.2.3 The Wetterich equation (bosonic derivation)

The one-particle-irreducible (1PI) formulation is better suited to approximations, because the self-energy and the full propagator appear naturally. Again start with a boson. Add to the action a regulator term $\Delta S^\Lambda = \frac12(\phi, R^\Lambda\phi)$ that gives the low-energy modes a large "mass" at large $\Lambda$ and vanishes at $\Lambda = 0$. Define

$$
Z^\Lambda[J] = \int\mathcal D\phi\; e^{-S[\phi] - \Delta S^\Lambda[\phi] + (J,\phi)},\qquad W^\Lambda[J] = \ln Z^\Lambda[J].
$$

**Step 1 (flow of W at fixed J).** Only $\Delta S^\Lambda$ depends on $\Lambda$:

$$
\partial_\Lambda W^\Lambda[J] = -\frac12\left\langle(\phi,\dot R^\Lambda\phi)\right\rangle_J
= -\frac12\mathrm{Tr}\left[\dot R^\Lambda W^{(2)}\right] - \frac12(\varphi,\dot R^\Lambda\varphi),
$$

where $\varphi = \delta W/\delta J = \langle\phi\rangle_J$ and we used $\langle\phi_i\phi_j\rangle_J = W^{(2)}_{ij} + \varphi_i\varphi_j$.

**Step 2 (Legendre transform).** Define the effective average action

$$
\Gamma^\Lambda[\varphi] = -W^\Lambda[J] + (J,\varphi) - \frac12(\varphi,R^\Lambda\varphi),\qquad J = J^\Lambda[\varphi].
$$

The last term removes the regulator from $\Gamma$ so that $\Gamma^{\Lambda\to0}$ is the ordinary effective action and $\Gamma^{\Lambda_0}\approx S$.

**Step 3 (flow of $\Gamma$ at fixed $\varphi$).** Differentiating, the terms proportional to $\partial_\Lambda J$ cancel by the Legendre property $\delta W/\delta J = \varphi$:

$$
\partial_\Lambda\Gamma^\Lambda[\varphi] = -\partial_\Lambda W^\Lambda\big\vert_J - \frac12(\varphi,\dot R^\Lambda\varphi)
= \frac12\mathrm{Tr}\left[\dot R^\Lambda W^{(2)}\right].
$$

**Step 4 (replace $W^{(2)}$).** From $\delta\Gamma/\delta\varphi = J - R^\Lambda\varphi$ we get $\Gamma^{(2)} + R^\Lambda = \delta J/\delta\varphi = (W^{(2)})^{-1}$. Hence the **Wetterich equation** [Wetterich 1993]

$$
\partial_\Lambda\Gamma^\Lambda[\varphi] = \frac12\,\mathrm{Tr}\!\left[\dot R^\Lambda\left(\Gamma^{(2)\Lambda}[\varphi] + R^\Lambda\right)^{-1}\right].
\tag{18.3}
$$

It is exact, it has a one-loop *form* (one trace, one full field-dependent propagator), and all of the complexity is hidden in the field dependence of $\Gamma^{(2)}[\varphi]$.

### 18.2.4 The fermionic Wetterich equation

For complex Grassmann fields with the regulator inserted in the quadratic part, $-(\bar\psi, (G_0^\Lambda)^{-1}\psi)$, three things change. (i) A Gaussian Grassmann integral gives $\det$ instead of $\det^{-1/2}$, so the factor $\frac12$ disappears when $\psi$ and $\bar\psi$ are treated as independent; (ii) the closed loop gives a minus sign; (iii) when the fields are non-zero, $\Gamma^{(2)}$ is a matrix in the space $(\psi,\bar\psi)$ and the trace becomes a supertrace. In the compact notation of Metzner *et al.* [2012],

$$
\partial_\Lambda\Gamma^\Lambda[\psi,\bar\psi] = -\left(\bar\psi,\dot Q^\Lambda_0\psi\right) - \frac12\,\mathrm{Tr}\!\left[\dot{\mathbf Q}^\Lambda_0\left(\boldsymbol\Gamma^{(2)\Lambda}[\psi,\bar\psi]\right)^{-1}\right],
\tag{18.4}
$$

with $Q_0^\Lambda = (G_0^\Lambda)^{-1}$, $\mathbf Q_0^\Lambda = \mathrm{diag}(Q_0^\Lambda, -Q_0^{\Lambda T})$ and $\boldsymbol\Gamma^{(2)}$ the $2\times2$ block matrix of second functional derivatives. A quick check: for free fermions $\Gamma^\Lambda[0] = -\ln Z^\Lambda$ and the Grassmann Gaussian integral gives $\ln Z^\Lambda = \mathrm{Tr}\ln(-Q_0^\Lambda)$ + const, so $\partial_\Lambda\Gamma^\Lambda[0] = -\mathrm{Tr}[\dot Q_0^\Lambda G_0^\Lambda]$. In the convention of Eq. (18.4) the zero-field inverse is $(\boldsymbol\Gamma^{(2)})^{-1} = \mathrm{diag}(G_0, -G_0^T)$, and $-\frac12\mathrm{Tr}[\mathrm{diag}(\dot Q_0, -\dot Q_0^T)\,\mathrm{diag}(G_0,-G_0^T)] = -\mathrm{Tr}[\dot Q_0G_0]$, the same result. Integrated from $\Lambda_0$ to $0$ it gives the free grand potential $\Omega = -T\sum_{\mathbf k}\ln(1 + e^{-\xi_{\mathbf k}/T})$ up to a constant.

---

## 18.3 Vertex expansion and truncation

### 18.3.1 Expanding in the fields

Expand the effective action in powers of the fields:

$$
\Gamma^\Lambda[\psi,\bar\psi] = \Gamma^{(0)\Lambda} - \sum_k\bar\psi_k\left[(G^\Lambda(k))^{-1}\right]\psi_k
+\frac{1}{(2!)^2}\sum_{k_1'k_2'k_1k_2}\Gamma^{(4)\Lambda}(k_1',k_2';k_1,k_2)\,\bar\psi_{k_1'}\bar\psi_{k_2'}\psi_{k_2}\psi_{k_1} + \dots
$$

with $(G^\Lambda)^{-1} = (G^\Lambda_0)^{-1} - \Sigma^\Lambda$. The labels include spin; $\Gamma^{(4)}$ is antisymmetric under $k_1'\leftrightarrow k_2'$ and under $k_1\leftrightarrow k_2$. Write $\boldsymbol\Gamma^{(2)}[\psi,\bar\psi] = -\mathbf G^{-1} + \tilde{\boldsymbol\Gamma}[\psi,\bar\psi]$, where $\tilde{\boldsymbol\Gamma}$ collects everything at least quadratic in the fields. The geometric series

$$
\left(-\mathbf G^{-1} + \tilde{\boldsymbol\Gamma}\right)^{-1} = -\mathbf G - \mathbf G\tilde{\boldsymbol\Gamma}\mathbf G - \mathbf G\tilde{\boldsymbol\Gamma}\mathbf G\tilde{\boldsymbol\Gamma}\mathbf G - \dots
$$

turns Eq. (18.4) into a hierarchy. It is convenient to define the **single-scale propagator**

$$
S^\Lambda = -G^\Lambda\,\dot Q_0^\Lambda\,G^\Lambda = \partial_\Lambda G^\Lambda\big\vert_{\Sigma\ \text{fixed}},
\tag{18.5}
$$

which is concentrated on the modes being integrated out at scale $\Lambda$ (for a sharp momentum cutoff it lives exactly on the shell $\vert\xi_{\mathbf k}\vert = \Lambda$). Comparing coefficients of $\bar\psi\psi$ and $\bar\psi\bar\psi\psi\psi$ gives the first two flow equations:

$$
\partial_\Lambda\Sigma^\Lambda(k) = \int_p S^\Lambda(p)\,\Gamma^{(4)\Lambda}(k,p;k,p),
\tag{18.6}
$$

$$
\partial_\Lambda\Gamma^{(4)\Lambda} = \underbrace{\Gamma^{(4)}\circ\partial_\Lambda\!\left[G^\Lambda G^\Lambda\right]_{\Sigma\ \text{fixed}}\circ\Gamma^{(4)}}_{\text{one-loop, three channels}} \;+\;\underbrace{\int_p S^\Lambda(p)\,\Gamma^{(6)\Lambda}(\dots,p;\dots,p)}_{\text{tadpole with }\Gamma^{(6)}} .
\tag{18.7}
$$

Equation (18.6) is the Hartree-Fock diagram with $G\to S$ and the bare vertex replaced by the running one. In Eq. (18.7) the product $\partial_\Lambda[GG] = SG + GS$ arises because the second-order term of the geometric series contains $\dot Q$ next to either of the two $G$'s. The three channels (particle-particle, direct and crossed particle-hole) are the three ways to contract two four-point vertices with two lines; their explicit form is Eq. (18.8). The hierarchy does not close: $\Gamma^{(4)}$ needs $\Gamma^{(6)}$, which needs $\Gamma^{(8)}$, and so on.

### 18.3.2 The level-2 truncation

The standard fermionic fRG sets $\Gamma^{(6)} = 0$. It is justified at weak coupling: the bare $\Gamma^{(6)}$ is zero, and the one generated by the flow is of third order in the coupling and involves one more loop with restricted phase space. The truncation is the main approximation of the method. Three refinements are common.

1. **Katanin substitution** [Katanin 2004]. Replace $S^\Lambda$ by the full derivative $\partial_\Lambda G^\Lambda = S^\Lambda + G^\Lambda\dot\Sigma^\Lambda G^\Lambda$ in Eq. (18.7). This includes the part of the $\Gamma^{(6)}$ term that contains self-energy insertions. It makes the Cooper ladder with a self-consistent Hartree-Fock self-energy exact and improves Ward identities. With $\Sigma = 0$ it changes nothing.
2. **Static vertex.** Ignore the frequency dependence of $\Gamma^{(4)}$ and evaluate it at $\omega = 0$. Then every Matsubara sum in the loop can be done analytically (Section 18.4.3).
3. **No self-energy.** Set $\Sigma = 0$. The quasiparticle weight and Fermi-surface shifts are then neglected. Most instability studies (including the kagome ones discussed below) do this.

The truncation "level 2, static, $\Sigma = 0$" is what is usually called **one-loop fRG for Fermi-surface instabilities**. Its applicability condition is weak to intermediate coupling, $U$ up to about the half bandwidth, and it should not be trusted near a Mott transition.

---

## 18.4 The one-loop flow of the four-point vertex

### 18.4.1 The antisymmetrised equation

Abbreviate $\Gamma \equiv \Gamma^{(4)\Lambda}$ and use numbers for momentum-frequency-spin labels. Define the two loop kernels

$$
L^{\rm pp}(3,4) = \partial_\Lambda\left[G(3)G(4)\right],\qquad L^{\rm ph}(3,4) = \partial_\Lambda\left[G(3)G(4)\right],
$$

which differ in which momenta and frequencies are fixed: in $L^{\rm pp}$ the sum of $3$ and $4$ is fixed by the external legs, in $L^{\rm ph}$ their difference. The one-loop, level-2 flow is

$$
\boxed{\;
\begin{aligned}
\partial_\Lambda\Gamma(1'2';12) = &-\frac12\sum_{34}\Gamma(1'2';34)\,L^{\rm pp}(3,4)\,\Gamma(34;12)\\
&+\sum_{34}\Gamma(1'4;13)\,L^{\rm ph}(3,4)\,\Gamma(32';42)\\
&-\sum_{34}\Gamma(2'4;13)\,L^{\rm ph}(3,4)\,\Gamma(31';42)\;
\end{aligned}}
\tag{18.8}
$$

The first line is the particle-particle (Cooper) channel, the second the direct particle-hole channel (transfer $1-1'$), the third the crossed particle-hole channel (transfer $1-2'$), which is the second with $1'\leftrightarrow2'$ and therefore carries a minus sign. The $\frac12$ in the pp term avoids double counting the two identical intermediate particles. You can check the signs on three exact limits, which the lab does:

* **Antisymmetry.** The right-hand side of Eq. (18.8) is antisymmetric in $(1'2')$ and in $(12)$ if $\Gamma$ is. The pp term is manifestly so; the two ph terms map into each other under $1'\leftrightarrow2'$.
* **Cooper ladder.** Keep only the pp term. With a $\Lambda$-independent vertex at the start and the bubble $\Pi^{\rm pp}$ accumulated from $0$, the solution is the ladder sum $\Gamma = V(1 + \Pi^{\rm pp}V)^{-1}$ in the singlet and triplet subspaces (Problem 18.2).
* **RPA.** Keep only the crossed ph term for a contact interaction (the magnetic channel of Section 18.7.4) and you recover $U/(1 - U\chi^0)$ (Problem 18.3).

### 18.4.2 SU(2) symmetry: from $\Gamma$ to $V(\mathbf k_1,\mathbf k_2,\mathbf k_3)$

With spin rotation invariance, the antisymmetrised vertex is fixed by one function of three momenta (frequencies are suppressed in the static approximation):

$$
\Gamma(k_1'\sigma_1', k_2'\sigma_2'; k_1\sigma_1, k_2\sigma_2)
= V(k_1,k_2,k_1')\,\delta_{\sigma_1'\sigma_1}\delta_{\sigma_2'\sigma_2}
- V(k_2,k_1,k_1')\,\delta_{\sigma_1'\sigma_2}\delta_{\sigma_2'\sigma_1} .
\tag{18.9}
$$

The component $\Gamma(k_3\!\uparrow, k_4\!\downarrow; k_1\!\uparrow, k_2\!\downarrow) = V(k_1,k_2,k_3)$ is the amplitude defined in the conventions box. The symmetry $V(k_1,k_2,k_3) = V(k_2,k_1,k_4)$ (exchange both particles) follows from the antisymmetry of $\Gamma$, and hermiticity of $H_{\rm int}$ gives $V(k_1,k_2,k_3) = V^*(k_3,k_4,k_1)$.

To get the SU(2) flow, insert Eq. (18.9) into Eq. (18.8) with external spins $(\uparrow\downarrow;\uparrow\downarrow)$ and do the spin sums. Here are the three terms in full.

**pp term.** Intermediate spins $(s_3,s_4) = (\uparrow,\downarrow)$ give $V(k_3,k_4,k_1')\,V(k_1,k_2,k_3)$. $(s_3,s_4) = (\downarrow,\uparrow)$ gives $(-V(k_4,k_3,k_1'))(-V(k_2,k_1,k_3))$; relabelling $3\leftrightarrow4$ (the kernel is symmetric) and using $V(k_2,k_1,k_4) = V(k_1,k_2,k_3)$ makes it equal to the first. The two cancel the $\frac12$.

**Direct ph term.** Only $s_3 = s_4 = s$ survives. For $s = \uparrow$ the product is $[V(k_1,k_3,k_1') - V(k_3,k_1,k_1')]\,V(k_4,k_2,k_3)$, for $s = \downarrow$ it is $V(k_1,k_3,k_1')\,[V(k_4,k_2,k_3) - V(k_2,k_4,k_3)]$. Adding gives $2VV - VV - VV$: the factor 2 is the spin sum of a closed fermion loop.

**Crossed ph term.** Only $(s_3,s_4) = (\downarrow,\uparrow)$ survives, giving $-V(k_3,k_1,k_2')V(k_2,k_4,k_3)$ and, with $V(k_3,k_1,k_2') = V(k_1,k_3,k_3+k_1-k_2')$, a single product.

Renaming the outgoing momentum $k_1'\to k_3$ and the loop momentum $p$, the result is

$$
\boxed{\;
\begin{aligned}
\partial_\Lambda V(k_1,k_2,k_3) = &-\int_p L^{\rm pp}(p, k_1+k_2-p)\,V(k_1,k_2,p)\,V(p,k_1+k_2-p,k_3)\\
&+\int_p L^{\rm ph}(p,p+k_1-k_3)\Big[2V(k_1,p,k_3)V(p+k_1-k_3,k_2,p)\\
&\qquad\qquad - V(p,k_1,k_3)V(p+k_1-k_3,k_2,p) - V(k_1,p,k_3)V(k_2,p+k_1-k_3,p)\Big]\\
&-\int_p L^{\rm ph}(p,p+k_3-k_2)\,V(k_1,p,p+k_3-k_2)\,V(k_2,p+k_3-k_2,p)\;
\end{aligned}}
\tag{18.10}
$$

We call the three lines $\tau_{\rm pp}$, $\tau_{\rm d}$ and $\tau_{\rm cr}$. They depend on the transfer momenta $\mathbf k_1+\mathbf k_2$, $\mathbf k_1-\mathbf k_3$ and $\mathbf k_3-\mathbf k_2$ respectively. This is the equation solved in the N-patch part of the lab and in most of the square-lattice and kagome literature [Zanchi and Schulz 2000; Halboth and Metzner 2000; Honerkamp *et al.* 2001]. Part A of the lab verifies that Eq. (18.10) equals Eq. (18.8) on random input to machine precision.

### 18.4.3 The static loop kernels

For a static vertex the frequency sums in Eq. (18.10) act only on the two propagators. With $G(\mathbf p, i\omega_n) = \Theta^\Lambda/(i\omega_n - \xi)$ and $\Theta^\Lambda$ independent of frequency (momentum or interaction cutoffs), the two basic sums are, for $\xi_3 = \xi_{\mathbf p}$ and $\xi_4$ the partner,

$$
\Pi^{\rm pp}(3,4) \equiv T\sum_n\frac{1}{(i\omega_n - \xi_3)(-i\omega_n - \xi_4)} = \frac{1 - f(\xi_3) - f(\xi_4)}{\xi_3 + \xi_4}\ \ge 0,
$$

$$
\Pi^{\rm ph}(3,4) \equiv T\sum_n\frac{1}{(i\omega_n - \xi_3)(i\omega_n - \xi_4)} = \frac{f(\xi_3) - f(\xi_4)}{\xi_3 - \xi_4}\ \le 0 .
\tag{18.11}
$$

(Problem 18.1 derives both by contour summation.) In the momentum-cutoff schemes $L = \partial_\Lambda[\Theta^\Lambda_3\Theta^\Lambda_4]\,\Pi(3,4)$. In the temperature flow (Section 18.5.3) $L = \partial_T\Pi(3,4)$. Note the opposite signs: $\Pi^{\rm ph} = -\chi^0$ is the *negative* of the usual Lindhard function. A repulsive $V$ is therefore suppressed by the pp loop and enhanced by the ph loops, as it must be.

!!! warning "Common mistake: the degenerate limit"
    When $\xi_3 = \xi_4$ (always the case for the $\mathbf q = 0$ particle-hole bubble and for $\mathbf p$ on the Fermi surface in the pp bubble at zero total momentum) both expressions are $0/0$ numerically. Use the limits $\Pi^{\rm ph}\to f'(\xi) = -f(1-f)/T$ and $\Pi^{\rm pp}\to\tanh(\xi/2T)/(2\xi)\to 1/(4T)$ at $\xi\to0$. The lab replaces $\vert\xi_3\pm\xi_4\vert<10^{-8}$ by the analytic $T$ derivative of these limits. Forgetting this produces NaNs at exactly the momenta that matter most.

### 18.4.4 What is in, and what is not

Expand the solution of Eq. (18.10) in powers of the bare $U$. At second order, all three channels contribute with the bare vertex: this is exact second-order perturbation theory for the static vertex. At third order, the pp term contains $U\,\Pi^{\rm pp}\,(U\Pi^{\rm ph}U)$: a ladder rung made of a particle-hole bubble. This is the Kohn-Luttinger mechanism of Chapter [17](ch17-rpa-instabilities.md) and Chapter [20](ch20-unconventional-sc.md), here generated automatically. At higher orders one-loop fRG contains all ladders and bubble chains and a large subset of parquet diagrams, but not all of them: the $\Gamma^{(6)}$ neglect removes some overlapping diagrams. The multiloop extension of Kugler and von Delft [2018] restores the full parquet approximation order by order in loop number.

---

## 18.5 Cutoff schemes

The flow parameter is a choice. Exact flows reach the same $\Lambda = 0$ answer for any regulator; truncated flows do not, and the regulator determines which fluctuations are visible at a given stage of the flow. Four choices dominate the fermionic literature.

### 18.5.1 Momentum (band-energy) cutoff

$$
\Theta^\Lambda(\mathbf k) = \Theta\!\left(\vert\xi_{\mathbf k}\vert - \Lambda\right)\quad\text{(sharp)},\qquad
\Theta^\Lambda(\mathbf k) = \chi\!\left(\vert\xi_{\mathbf k}\vert/\Lambda\right)\quad\text{(smooth)},
\tag{18.12}
$$

with $\chi(x)\to1$ for $x\gg1$ and $\to0$ for $x\ll1$. The single-scale propagator lives on (or near) the shell $\vert\xi_{\mathbf k}\vert = \Lambda$. It is the scheme closest to Wilson's picture and was used in the first N-patch studies [Zanchi and Schulz 2000; Halboth and Metzner 2000; Honerkamp *et al.* 2001].

The weakness: the particle-hole bubble at small $\mathbf q$ needs one state just below and one just above the Fermi surface, at energies $\vert\xi\vert\lesssim v_F q$. With a sharp cutoff both lines must have $\vert\xi\vert>\Lambda$, so for $v_Fq<\Lambda$ this phase space is removed until the very end of the flow:

$$
\Pi^{\rm ph}_\Lambda(\mathbf q\to0) \to \int_{\vert\xi\vert>\Lambda}d\xi\,N(\xi)\,f'(\xi) \xrightarrow{T\to0} 0 .
$$

Forward scattering and ferromagnetic fluctuations are therefore systematically underestimated (Problem 18.8).

### 18.5.2 Frequency ($\Omega$) cutoff

Husemann and Salmhofer [2009] introduced

$$
G^\Omega(\mathbf k, i\omega) = \frac{\omega^2}{\omega^2 + \Omega^2}\,\frac{1}{i\omega - \xi_{\mathbf k}} .
$$

It regularises in frequency, which treats small and large $\mathbf q$ alike because every momentum keeps its low-frequency weight suppressed in the same way. Matsubara sums must now be done numerically (or analytically for the rational regulator), which makes this scheme natural when the vertex carries frequency dependence.

### 18.5.3 Temperature flow

Honerkamp and Salmhofer [2001] used the temperature itself as the flow parameter. Rescale the fields as $\psi\to T^{3/4}\psi$. Then the quadratic part of the action becomes $T^{-1/2}(i\omega_n - \xi)$, i.e. the "propagator" is $G^T = T^{1/2}/(i\omega_n - \xi)$, the quartic part becomes temperature independent, and a loop $T\sum_n GG$ turns into $\sum_n G^TG^T$. The flow equation keeps the form of Eq. (18.10) with

$$
L^{\rm pp}_T(3,4) = \frac{d}{dT}\,\Pi^{\rm pp}(3,4),\qquad L^{\rm ph}_T(3,4) = \frac{d}{dT}\,\Pi^{\rm ph}(3,4),
\tag{18.13}
$$

the temperature derivatives of the physical bubbles of Eq. (18.11), integrated from a high $T_0$ (several bandwidths, where all bubbles are small) down to the physical $T$. Its two advantages are decisive for instability studies: (i) every $\mathbf q$, including $\mathbf q\to0$, is treated alike, so ferromagnetism is not suppressed; (ii) the flow can be stopped at any $T$ and the result *is* the one-loop vertex at that temperature, so the divergence scale $T_c$ is directly a (mean-field-like) transition-temperature estimate. Its cost: you cannot go below the temperature where the vertex diverges, and the shell structure of the momentum cutoff (useful for interpretation) is lost.

The lab uses the temperature flow with $\partial_T f(\xi) = \frac{\xi}{T^2}f(1-f)$, so for example

$$
\frac{d}{dT}\Pi^{\rm pp}(3,4) = -\frac{\partial_Tf(\xi_3) + \partial_Tf(\xi_4)}{\xi_3 + \xi_4}.
$$

### 18.5.4 Interaction flow

Honerkamp, Rohe, Andergassen and Enss [2004] scaled the whole propagator, $G^g = g^{1/2}G$, with $g$ running from $0$ to $1$. After rescaling the vertex by $g$, the flow equation is Eq. (18.10) with $L = \partial_g[g\,\Pi]= \Pi$: the flow is in the coupling strength at fixed $T$. It requires no extra integrals and treats all momenta alike; it is also the cheapest way to run "RPA-like" comparisons at fixed temperature.

!!! tip "Which scheme for a kagome TU-FRG code?"
    Use the temperature flow (or the interaction flow at fixed low $T$) as your production scheme: both keep $\mathbf q\to0$ fluctuations, which is essential at the p-type kagome filling, where the leading on-site susceptibility is near $\mathbf q = 0$ (Chapter [17](ch17-rpa-instabilities.md), Section 17.6.1). Keep a smooth momentum cutoff as a cross-check: a channel that wins only in one scheme is not a robust prediction.

---

## 18.6 N-patch discretisation and the two-patch model

### 18.6.1 Patching

Eq. (18.10) is an integro-differential equation for a function of three momenta (six numbers in 2D). The **N-patch scheme** reduces it by two observations. (i) Near an instability the flow is driven by states within $\sim\Lambda$ of the Fermi surface. (ii) The dependence of $V$ on the momentum *perpendicular* to the Fermi surface is irrelevant in the RG sense (its scaling dimension is negative, as in Shankar's analysis [Shankar 1994]). So:

1. Divide the Brillouin zone into $N$ angular sectors ("patches") around a centre (here $\Gamma$ for the square lattice).
2. In each patch choose a representative momentum $\mathbf k_i$ on the Fermi surface.
3. Approximate $V(\mathbf k_1,\mathbf k_2,\mathbf k_3)\approx V(i_1,i_2,i_3)$, where $i_j$ is the patch containing $\mathbf k_j$; $\mathbf k_4$ is not independent, and $i_4$ is the patch containing $\mathbf k_1+\mathbf k_2-\mathbf k_3$ (folded back into the zone).
4. Do the loop integrals over the *full* $\mathbf p$ (a fine grid), binning $\mathbf p$ and its partner into patches.

The vertex becomes an $N^3$ array. The bubble kernels become $N^4$ arrays $L^X[i,j;a,b]$, where $(i,j)$ labels the external pair that fixes the transfer and $(a,b)$ the patches of the two internal lines. The right-hand side of Eq. (18.10) is then a set of tensor contractions costing $O(N^5)$; the binning costs $O(N^2 N_{\rm fine})$ per step. For $N = 16$ and a $32^2$ fine grid (the lab) a full temperature flow takes a few seconds. Production N-patch codes use $N = 48$-$96$ patches.

!!! warning "Common mistake: momentum conservation in patch space"
    The patch of $\mathbf k_4 = \mathbf k_1+\mathbf k_2-\mathbf k_3$ computed from the *patch centres* is generally not on the Fermi surface. Assigning it to the nearest angular patch is an approximation that slightly breaks the exact symmetries $V(1,2,3) = V(2,1,4)$. Symmetrise the vertex after every step, or at least monitor the violation; it is a standard source of spurious small eigenvalues.

### 18.6.2 The two-patch model of the square lattice

Take the square lattice at van Hove filling. The density of states is dominated by the two saddle points $A = (\pi,0)$ and $B = (0,\pi)$. Keep only these two patches. Because $2A\equiv2B\equiv A+B+\mathbf Q\equiv0$ modulo reciprocal lattice vectors (with $\mathbf Q = (\pi,\pi) = A + B$), momentum conservation leaves four independent couplings:

$$
g_1 = V(A,B,B),\quad g_2 = V(A,B,A),\quad g_3 = V(A,A,B),\quad g_4 = V(A,A,A),
\tag{18.14}
$$

and those related by $A\leftrightarrow B$. In words: $g_1$ exchanges the two particles between patches (transfer $\mathbf Q$ between $k_1$ and $k_3$), $g_2$ is forward scattering between patches (transfer $0$), $g_3$ is the umklapp/pair-hopping process moving a pair from $A$ to $B$, and $g_4$ is intra-patch.

**Scales.** Four bubbles appear. With an energy cutoff $\Lambda$ and $\Lambda_0\sim t$,

* $\Pi^{\rm pp}(\mathbf 0)\simeq\frac{c}{2}\ln^2(\Lambda_0/\Lambda)$ (BCS log times van Hove log),
* $-\Pi^{\rm ph}(\mathbf Q)\simeq\frac{c}{2}\ln^2(\Lambda_0/\Lambda)$ at perfect nesting ($t' = 0$, $\mu = 0$),
* $-\Pi^{\rm ph}(\mathbf 0)$ and $\Pi^{\rm pp}(\mathbf Q)$ grow only as $\ln(\Lambda_0/\Lambda)$.

Use $y = \ln^2(\Lambda_0/\Lambda)$ as the RG time and measure couplings in units of $1/c$. Then $d\Pi^{\rm pp}(\mathbf 0)/dy = \frac{c}{2}$ is constant, while a single-log bubble $\Pi = c'\sqrt y$ has $d\Pi/dy = c'/(2\sqrt y)$. Define the ratios

$$
d_0 = 1,\qquad d_1(y) = \frac{d[-\Pi^{\rm ph}(\mathbf Q)]/dy}{d\Pi^{\rm pp}(\mathbf 0)/dy},\qquad d_2(y),\,d_3(y)\propto\frac{1}{\sqrt y}.
$$

$d_1 = 1$ at perfect nesting; when nesting is spoiled at a scale $y_n$ (by $t'$ or doping), $d_1$ falls off like $\sqrt{y_n/y}$ for $y>y_n$.

**Flow equations.** Insert two-patch $V$'s into Eq. (18.10), with $L^{\rm pp}\to d_0$ for a pair in the same patch, $d_3$ for a pair in different patches, and $L^{\rm ph}\to -d_2$ (same patch), $-d_1$ (different patches); the minus sign is the sign of $\Pi^{\rm ph}$. The result, which part B of the lab *derives numerically* from the generic Eq. (18.8) and prints, is

$$
\begin{aligned}
\frac{dg_1}{dy} &= 2d_1g_1(g_2 - g_1) + 2d_2g_1g_4 - 2d_3g_1g_2,\\
\frac{dg_2}{dy} &= d_1(g_2^2 + g_3^2) + 2d_2(g_1 - g_2)g_4 - d_3(g_1^2 + g_2^2),\\
\frac{dg_3}{dy} &= -2d_0g_3g_4 + 2d_1g_3(2g_2 - g_1),\\
\frac{dg_4}{dy} &= -d_0(g_3^2 + g_4^2) + d_2(g_1^2 + 2g_1g_2 - 2g_2^2 + g_4^2).
\end{aligned}
\tag{18.15}
$$

These agree term by term with Furukawa, Rice and Salmhofer [1998] (who wrote them in the same notation; earlier versions are due to Schulz [1987] and Dzyaloshinskii). Worked example 18.1 derives the $dg_3/dy$ line by hand.

### 18.6.3 Which order? Channel couplings from a Fierz decomposition

A divergent set of $g_i$ is not yet a phase. To read off the order, decompose the interaction in each candidate channel. Two kinds of bilinear exist for a particle-hole order at wave vector $\mathbf Q$:

* the **direct** pairing $(c^\dagger_{k_3\sigma}c_{k_1\sigma})(c^\dagger_{k_4\sigma'}c_{k_2\sigma'})$, which contains only the spin-diagonal (charge) structure;
* the **exchange** pairing $(c^\dagger_{k_4\sigma'}c_{k_1\sigma})(c^\dagger_{k_3\sigma}c_{k_2\sigma'})$, which by the Fierz identity $\delta_{\alpha\beta}\delta_{\gamma\delta} = \frac12\delta_{\alpha\delta}\delta_{\gamma\beta} + \frac12\boldsymbol\sigma_{\alpha\delta}\cdot\boldsymbol\sigma_{\gamma\beta}$ contributes to both charge and spin, with a relative minus sign from reordering the operators.

The effective coupling of a charge order is therefore $\propto 2V_{\rm dir} - V_{\rm exch}$ (repulsive if positive) and of a spin order $\propto V_{\rm exch}$ (attractive in the spin channel if positive). For the two-patch model at transfer $\mathbf Q$, the direct elements (those with $\mathbf k_3 = \mathbf k_1 + \mathbf Q$) are $g_1$ and $g_3$, the exchange elements (with $\mathbf k_4 = \mathbf k_1 + \mathbf Q$) are $g_2$ and $g_3$. With an $s$-like form factor ($+1$ on both patches) one adds them; with a $d$-like one ($+1$ on $A$, $-1$ on $B$) one subtracts. A $d$-form bilinear at $\mathbf Q$ is anti-Hermitian ($O_d^\dagger = -O_d$, because $f(\mathbf k + \mathbf Q) = -f(\mathbf k)$); its Hermitian order parameter is $iO_d$, a *current*, which flips the sign of its coupling. For pairing, the pair amplitudes $b_P = c_{-P\downarrow}c_{P\uparrow}$ on the two patches see the matrix $\begin{pmatrix}g_4&g_3\\g_3&g_4\end{pmatrix}$ with eigenvalues $g_4\pm g_3$. Collecting everything, with "larger positive = more unstable":

$$
\begin{aligned}
&\text{AF (SDW at }\mathbf Q):\ g_2 + g_3, &&\text{spin current}:\ g_2 - g_3,\\
&\text{CDW at }\mathbf Q:\ -(2g_1 - g_2 + g_3), &&d\text{-density wave (orbital currents)}:\ -(2g_1 - g_2 - g_3),\\
&s\text{-wave SC}:\ -(g_4 + g_3), &&d_{x^2-y^2}\text{-wave SC}:\ -(g_4 - g_3),\\
&\text{FM }(\mathbf q = 0):\ g_1 + g_4 .
\end{aligned}
\tag{18.16}
$$

The structure is the point: **AF needs $g_3>0$ growing; $d$-wave pairing needs $g_3>0$ growing and $g_4<0$**. A positive pair-hopping $g_3$ is repulsive for an $s$-wave pair but *attractive* for the sign-changing pair $\Delta_A = -\Delta_B$. The nesting term $2d_1g_3(2g_2-g_1)$ in Eq. (18.15) makes $g_3$ grow, and the Cooper term $-d_0g_4^2$ then drives $g_4$ negative. That is the one-loop RG version of "spin fluctuations glue $d$-wave pairs".

The lab integrates Eq. (18.15) from $g_i = 0.25$:

```text
perfect nesting: divergence at y_c = 2.310;  Lambda_c/Lambda_0 = exp(-sqrt(y_c)) = 0.219;  leading channel: AF (SDW)
   final channel couplings: AF (SDW) +44.3, spin current -15.7, CDW -16.7, d-density wave +43.3, d-wave SC +43.3, s-wave SC -16.7, FM -12.8
nesting cut at y_n = 1: divergence at y_c = 2.638;  Lambda_c/Lambda_0 = exp(-sqrt(y_c)) = 0.197;  leading channel: d-wave SC
   final channel couplings: AF (SDW) +41.5, spin current -18.5, CDW -19.0, d-density wave +41.0, d-wave SC +48.2, s-wave SC -11.8, FM -17.9
```

![Two-patch flows: perfect nesting (AF) and nesting cut off at y_n = 1 (d-wave SC)](../figures/ch18/two_patch_flow.png)

Note how close the AF, $d$-density-wave and $d$-wave channels are at perfect nesting ($44.3$, $43.3$, $43.3$). In the two-patch model with $d_1 = d_0$ these three are degenerate at leading order (an approximate SO(5)-type structure); the subleading $d_2$, $d_3$ terms split them. Cutting the nesting removes the AF advantage, and $d$-wave pairing takes over. This is the qualitative phase diagram of the weak-coupling square-lattice Hubbard model near van Hove filling, already in four ODEs.

---

## 18.7 Channel decomposition and truncated-unity fRG

### 18.7.1 Why patching is not enough

Patching treats all three momentum arguments with the same, coarse angular resolution. But near an instability the vertex is singular in *one* combination: the transfer momentum of the leading channel ($\mathbf k_1+\mathbf k_2$ for pairing, $\mathbf k_1-\mathbf k_3$ or $\mathbf k_3-\mathbf k_2$ for density waves). A coarse patch grid cannot resolve an incommensurate peak at $\mathbf Q - \delta\mathbf q$, and it handles the radial and $\mathbf k_4$ projection crudely. Multi-orbital systems (kagome has three sublattices) make it worse: patching works in the band basis, where the Bloch phases introduce gauge issues.

### 18.7.2 Channel decomposition

Husemann and Salmhofer [2009] proposed splitting the vertex according to the three terms of Eq. (18.10). Write

$$
V(k_1,k_2,k_3) = V^{(0)}(k_1,k_2,k_3) + \Phi^{P}_{\mathbf k_1+\mathbf k_2}(k_1,k_3) + \Phi^{C}_{\mathbf k_3-\mathbf k_2}(k_1,k_2) + \Phi^{D}_{\mathbf k_1-\mathbf k_3}(k_1,k_2),
\tag{18.17}
$$

with $\Phi^X = 0$ at $\Lambda_0$ and $\dot\Phi^P = \tau_{\rm pp}$, $\dot\Phi^C = \tau_{\rm cr}$, $\dot\Phi^D = \tau_{\rm d}$. Each $\tau$ depends on its transfer momentum $\mathbf q$ in a singular way (it is a loop with fixed $\mathbf q$ between two vertices) but only weakly on the remaining two "fermionic" momenta. So:

* the **bosonic** argument $\mathbf q$ is kept on a fine grid ($N_q$ points, e.g. $24\times24$ or $48\times48$);
* the **fermionic** arguments are expanded in a small set of form factors.

### 18.7.3 Form factors and the truncated unity

Choose an orthonormal set $\{f_m(\mathbf k)\}$ on the Brillouin zone, for instance lattice harmonics ordered by the length of the real-space bond they describe:

$$
f_m(\mathbf k) = e^{i\mathbf k\cdot\mathbf R_m},\qquad \frac1N\sum_{\mathbf k}f_m^*(\mathbf k)f_n(\mathbf k) = \delta_{mn},\qquad \sum_{m}f_m(\mathbf k)f_m^*(\mathbf k') = N\delta_{\mathbf k\mathbf k'} .
$$

The last relation (completeness) holds only if *all* $N$ form factors are kept. Expanding each channel function,

$$
\Phi^X_{\mathbf q}(\mathbf k,\mathbf k') \approx \sum_{m,n=1}^{N_{\rm ff}} f_m(\mathbf k)\,X_{mn}(\mathbf q)\,f_n^*(\mathbf k'),
\tag{18.18}
$$

and inserting the completeness relation, truncated to the same $N_{\rm ff}$ functions, between the two vertices of each loop is the **truncated unity** [Lichtenstein *et al.* 2017]. Physically, keeping form factors up to the $n$-th shell assumes that the order parameters and the effective interactions they generate extend over at most $n$ bonds in real space.

### 18.7.4 The flow as matrix products

Take the pp term at fixed $\mathbf q = \mathbf k_1+\mathbf k_2$. Define the **pp projection of the full vertex**

$$
\hat P_{mn}(\mathbf q) = \frac{1}{N^2}\sum_{\mathbf k\mathbf k'}f_m^*(\mathbf k)\,V(\mathbf k,\mathbf q-\mathbf k,\mathbf k')\,f_n(\mathbf k'),
$$

so that $V(\mathbf k,\mathbf q-\mathbf k,\mathbf k')\approx\sum_{mn}f_m(\mathbf k)\hat P_{mn}(\mathbf q)f_n^*(\mathbf k')$. Substitute into $\tau_{\rm pp}$ of Eq. (18.10):

$$
\tau_{\rm pp} = -\int_p\sum_{m a}f_m(\mathbf k_1)\hat P_{ma}f_a^*(\mathbf p)\;L^{\rm pp}(p,q-p)\;\sum_{bn}f_b(\mathbf p)\hat P_{bn}f_n^*(\mathbf k_3).
$$

The $\mathbf p$ integral now only involves the form factors and the kernel. The same manipulation for the crossed term (using $V(k_2,p+q,p) = V(p+q,k_2,k_2+q)$) and for the direct term gives, with $\hat C$ and $\hat D$ the analogous projections in the crossed and direct representations, $V(\mathbf k,\mathbf k',\mathbf k'+\mathbf q)$ and $V(\mathbf k,\mathbf k',\mathbf k-\mathbf q)$,

$$
\boxed{\;
\begin{aligned}
\dot P(\mathbf q) &= -\hat P(\mathbf q)\,\mathcal L^{\rm pp}(\mathbf q)\,\hat P(\mathbf q),\\
\dot C(\mathbf q) &= -\hat C(\mathbf q)\,\mathcal L^{\rm ph}(\mathbf q)\,\hat C(\mathbf q),\\
\dot D(\mathbf q) &= 2\hat D\,\mathcal L^{\rm ph}\hat D - \hat C\,\mathcal L^{\rm ph}\hat D - \hat D\,\mathcal L^{\rm ph}\hat C,
\end{aligned}}
\tag{18.19}
$$

with the form-factor bubbles

$$
\mathcal L^{\rm pp}_{ab}(\mathbf q) = \int_p f_a^*(\mathbf p)\,L^{\rm pp}(p,q-p)\,f_b(\mathbf p),\qquad
\mathcal L^{\rm ph}_{ab}(\mathbf q) = \int_p f_a^*(\mathbf p)\,L^{\rm ph}(p,p+q)\,f_b(\mathbf p+\mathbf q).
$$

Two combinations decouple completely. The **magnetic** channel $M = C$ and the **density** channel $K = 2D - C$ obey

$$
\dot M = -\hat M\,\mathcal L^{\rm ph}\,\hat M,\qquad \dot K = \hat K\,\mathcal L^{\rm ph}\,\hat K,\qquad \hat K = 2\hat D - \hat C,
\tag{18.20}
$$

(expand $\hat K\mathcal L\hat K$ to check). Since $\mathcal L^{\rm ph}\le0$ along a flow that builds up $\vert\Pi^{\rm ph}\vert$, a positive magnetic coupling grows and a positive density coupling is screened. If the projections contained only the channel itself and only the local form factor, Eqs. (18.19)-(18.20) would integrate to the RPA in each channel: $M = U/(1 - U\chi^0)$ and $K = U/(1 + U\chi^0)$ for the Hubbard model, with $\chi^0 = -\Pi^{\rm ph}$. **All of the physics beyond RPA sits in the projections**: $\hat P(\mathbf q)$ contains $U + P(\mathbf q)$ *plus* the projections of $C$ and $D$ into the pp representation, and similarly for $\hat C$ and $\hat D$. These inter-channel projections are how a growing $M(\mathbf Q)$ appears as a $d$-wave attraction in $\hat P(\mathbf 0)$.

**Implementing the projections.** For plane-wave form factors each projection is a linear map that shifts momentum arguments; for example the contribution of $C$ to $\hat P$ is

$$
\hat P^{[C]}_{mn}(\mathbf q) = \frac{1}{N^2}\sum_{\mathbf k\mathbf k'}f_m^*(\mathbf k)\,f_n(\mathbf k')\,\Phi^C_{\mathbf k'-\mathbf q+\mathbf k}(\mathbf k,\mathbf q-\mathbf k).
$$

Substituting the expansion (18.18) of $\Phi^C$ and doing the $\mathbf k$, $\mathbf k'$ sums turns it into a sum over $\mathbf q'$ of $C_{ab}(\mathbf q')$ times phase factors $e^{i\mathbf q'\cdot(\dots)}$ built from the $\mathbf R_m$, which can be precomputed as an $N_q\times N_q$ sparse-in-form-factor tensor, or evaluated as a Fourier transform to real space and back. Write a brute-force version first (direct double sum over a small $\mathbf k$ grid) and test the fast version against it on random $C_{ab}(\mathbf q)$; that unit test catches nearly every indexing error.

### 18.7.5 Orbitals: what changes for kagome

In a multi-orbital (multi-sublattice) basis the vertex carries four orbital indices, $V_{o_1o_2o_3o_4}(\mathbf k_1,\mathbf k_2,\mathbf k_3)$, and the propagator is a matrix, $G_{oo'}(\mathbf k, i\omega) = \sum_b u^b_o(\mathbf k)u^{b*}_{o'}(\mathbf k)/(i\omega - \xi_b(\mathbf k))$. The TU equations keep the form (18.19) with composite indices: a channel matrix element becomes $X_{(o_1o_3m),(o_2o_4n)}(\mathbf q)$ (pairing the orbitals of each bilinear), and the bubbles become

$$
\mathcal L^{\rm ph}_{(o_1o_2a),(o_3o_4b)}(\mathbf q) = \int_p f_a^*(\mathbf p)\,\partial\!\left[G_{o_1o_3}(p)\,G_{o_4o_2}(p+q)\right]f_b(\mathbf p+\mathbf q)
$$

(and similarly for pp). Three practical consequences:

1. **No gauge problem.** Everything is in the sublattice basis; Bloch phases appear only inside $G$. The sublattice interference of Chapter [17](ch17-rpa-instabilities.md) is generated automatically by the orbital structure of $G_{oo'}$.
2. **Form factors as Bravais vectors.** On kagome the nearest-neighbour bonds connect sublattices either within a unit cell ($\mathbf R = 0$) or to the neighbouring cells ($\mathbf R = \mathbf a_1, \mathbf a_2, \mathbf a_1-\mathbf a_2$ and their negatives). The seven form factors $\mathbf R\in\{0,\pm\mathbf a_1,\pm\mathbf a_2,\pm(\mathbf a_1-\mathbf a_2)\}$ with all orbital pairs contain every on-site and every nearest-neighbour bond bilinear, so they can represent site, bond and loop-current orders and nearest-neighbour pairing. Composite dimension: $3\times3\times7 = 63$.
3. **Interaction input.** On-site $U$: $V_{oooo} = U$. Nearest-neighbour $V$: density-density between sublattices $o\ne o'$, which enters $D$-type (direct) elements with the bond's Bravais vector. Hund's coupling and pair hopping for multi-orbital ($d_{xz}/d_{yz}$-type) kagome models go in the same way.

Memory and cost for a realistic kagome grid are estimated in Problem 18.7.

---

## 18.8 Reading the instability from the diverging vertex

One-loop fRG at weak coupling ends in one of two ways. Either the vertex stays of order $U$ down to the lowest $T$ (or $\Lambda$), and the system is a Fermi liquid down to that scale; or some components grow without bound at a finite scale $\Lambda_c$ ($T_c$ in the temperature flow). The divergence signals the breakdown of the symmetric-phase expansion, not a physical infinity. The procedure to extract the order is:

1. **Stop criterion.** Stop when $\max\vert V\vert$ exceeds $V_{\max}$, a few bandwidths (the lab uses $25t$). The growth near $\Lambda_c$ is so steep that $\Lambda_c$ depends only weakly on $V_{\max}$; quote it and check that doubling it changes $\Lambda_c$ by a few per cent.
2. **Leading channel and wave vector.** In TU-FRG, find $X\in\{P, M, K\}$ and $\mathbf q_c$ where the largest eigenvalue magnitude of $X(\mathbf q)$ sits. In N-patch fRG, build channel matrices from the generated vertex $V - V^{(0)}$, as in Eq. (18.16) but with patch indices; for example the pairing matrix at zero total momentum and the magnetic matrix at transfer $\mathbf q$ are

    $$
    \mathcal P_{ij} = \frac1N V(\mathbf k_i,-\mathbf k_i,\mathbf k_j),\qquad
    \mathcal M^{\mathbf q}_{ij} = \frac1N V(\mathbf k_i,\mathbf k_j,\mathbf k_j+\mathbf q),
    \tag{18.21}
    $$

    and the leading instability is the most negative eigenvalue of $\mathcal P$ or the most positive of $\mathcal M^{\mathbf q}$ (charge: most negative of $2V_{\rm dir} - V_{\rm exch}$). The $1/N$ is the Fermi-surface weight of each patch.
3. **Form factor and symmetry.** The eigenvector of the leading eigenvalue is the order-parameter form factor. Fourier transform it to real space (or read it off in form-factor space) and classify it by the irreducible representations of the point group: $C_{4v}$ for the square lattice ($d_{x^2-y^2} = B_1$), $C_{6v}$ for the kagome layer ($d$-wave pair $= E_2$, $f$-wave $= B_1$ or $B_2$, $p$-wave $= E_1$). A two-dimensional irrep means a degenerate pair of eigenvalues; the combination realised below $T_c$ ($d+id$ versus a nematic real combination, 1Q versus 3Q density waves) is **not** decided by the flow. It requires a Ginzburg-Landau or mean-field analysis with fRG-derived couplings (Chapters [19](ch19-density-waves.md), [21](ch21-nematic-intertwined.md)).
4. **Competition.** Report the ratio of leading to subleading eigenvalue at $\Lambda_c$. Close to one, the honest statement is "nearly degenerate", not a phase boundary.
5. **Beyond $\Lambda_c$.** For the gap or ordered moment, continue with anomalous vertices, or feed the vertex just above $\Lambda_c$ into a mean-field calculation for the remaining modes ("RG + MF", Reiss, Rohe and Metzner [2007]).

!!! warning "Common mistake: identifying $\Lambda_c$ with $T_c$"
    One-loop fRG without self-energy or order-parameter fluctuations gives a mean-field-like scale. In 2D a continuous-symmetry magnet orders only at $T = 0$ (Mermin-Wagner); the fRG $T_c$ marks where strong fluctuations set in. Use it to compare parameter sets, not to predict an experimental $T_c$.

---

## 18.9 Results: the square lattice near van Hove filling

The two-dimensional $t$-$t'$ Hubbard model at weak coupling is the benchmark every fRG code should reproduce. The established one-loop picture, from the N-patch studies of Zanchi and Schulz [2000], Halboth and Metzner [2000], Honerkamp, Salmhofer, Furukawa and Rice [2001] and the temperature-flow study of Honerkamp and Salmhofer [2001] (see the review by Metzner *et al.* [2012] for a synthesis), is:

* **$t' = 0$, half filling:** perfect nesting plus van Hove singularity; the flow diverges in the antiferromagnetic channel at $\mathbf Q = (\pi,\pi)$.
* **Away from perfect nesting** (doping, or $t'\ne0$ at a filling where $\mathbf Q$ no longer nests): $d_{x^2-y^2}$ pairing becomes leading, at a lower scale. Near the crossover the flow shows several channels (AF, $d$-wave, $d$-density wave and forward scattering) growing together; Honerkamp *et al.* [2001] called this the "saddle-point regime" and argued that it can describe a non-Fermi-liquid state with partially truncated Fermi surface.
* **Large $\vert t'\vert$ at or near the van Hove filling:** ferromagnetic tendencies appear. They are seen clearly only with a regulator that keeps $\mathbf q\to0$ particle-hole fluctuations (temperature or $\Omega$ flow), which is how Honerkamp and Salmhofer [2001] found a ferromagnetic regime for sufficiently negative $t'$ near van Hove filling.

Part C of the lab reproduces all three trends with a 16-patch temperature flow (fine grid $32\times32$):

```text
t'=0, mu=0 (half filling), U = 2.0t: max|V| > 25t at T_c ~ 0.0896 t
   channel eigenvalues of (V - U)/N: pairing +5.45, AF +19.58, FM +0.58, CDW(Q) +0.00
   leading: AF;  overlap of pairing eigenvector with cos kx - cos ky = 0.812
t'=-0.25t, mu=-0.8t, U = 3.0t: max|V| > 25t at T_c ~ 0.0179 t
   channel eigenvalues of (V - U)/N: pairing +5.84, AF +4.43, FM +0.22, CDW(Q) +0.35
   leading: pairing;  overlap of pairing eigenvector with cos kx - cos ky = 0.900
t'=-0.25t, mu=-1.1t, U = 2.5t: max|V| > 25t at T_c ~ 0.0055 t
   channel eigenvalues of (V - U)/N: pairing +0.82, AF +1.14, FM +16.36, CDW(Q) +1.72
   leading: FM;  overlap of pairing eigenvector with cos kx - cos ky = 0.000
```

For $t' = -0.25t$ the van Hove energy is $\varepsilon(\pi,0) = 4t' = -t$, so $\mu = -0.8t$ lies between half filling and the van Hove filling and $\mu = -1.1t$ just below it. Even at half filling the subleading pairing eigenvector already has $d$-wave shape (overlap $0.81$): the AF fluctuations are building the $d$-wave attraction before AF itself diverges.

![N = 16 patch temperature flow: growth of max|V| and the vertex V(k1, k2, k3 = patch 0) at the end of the flow](../figures/ch18/npatch_flow.png)

The middle panel shows the AF vertex: large values when $\mathbf k_1$ or $\mathbf k_2$ is at $(0,\pm\pi)$ (patches 4 and 12) and $\mathbf k_3$ at $(\pi,0)$, i.e. scattering with transfer $\mathbf Q$ between the saddle points. In the right panel the structure is similar but the strong negative entries (blue) at $\mathbf k_2 = -\mathbf k_1$-like configurations are the Cooper channel: the pairing interaction is attractive for momenta related by $90°$ with a sign change, the $d$-wave signature.

![Leading pairing eigenvector versus patch angle, compared with cos kx - cos ky on the same patch points](../figures/ch18/pairing_form_factor.png)

!!! tip "Benchmark checklist for your own code"
    Before running kagome, your code (N-patch or TU) must reproduce on the square lattice: (i) AF at $t' = 0$, $\mu = 0$ with $\mathbf q_c = (\pi,\pi)$; (ii) $d_{x^2-y^2}$ pairing for $t' = -0.25t$ at a filling between half filling and van Hove filling; (iii) a monotonic decrease of $T_c$ as nesting is spoiled; (iv) at $U\to0$, $T_c\to0$ faster than any power of $U$; (v) for a TU code, convergence of $T_c$ and of the leading eigenvalue with $N_{\rm ff}$ (on-site only, then first, second and third shells).

---

## 18.10 Results: the kagome lattice at van Hove filling

### 18.10.1 Sublattice interference in the patch couplings

At the kagome van Hove fillings the Fermi surface passes through the three saddle points $M_{1,2,3}$, any two of which differ by the third. A three-patch model has couplings of the same four types as Eq. (18.14): intra-patch $g_4$, inter-patch forward $g_2$, exchange $g_1$ and pair hopping $g_3$. Their *initial values* follow from projecting the sublattice-basis interaction onto the Bloch states $u(\mathbf k)$ of the van Hove band:

$$
V(\mathbf k_1,\mathbf k_2,\mathbf k_3) = \sum_{ab}W_{ab}(\mathbf k_1-\mathbf k_3)\,u_a^*(\mathbf k_3)u_a(\mathbf k_1)\,u_b^*(\mathbf k_4)u_b(\mathbf k_2),\qquad
W_{ab}(\mathbf q) = U\delta_{ab} + V\!\!\sum_{\boldsymbol\delta\in ab}e^{-i\mathbf q\cdot\boldsymbol\delta},
\tag{18.22}
$$

where the sum over $\boldsymbol\delta$ runs over the two nearest-neighbour bond vectors between sublattices $a\ne b$. Part D of the lab evaluates it with the scslib eigenvectors (in the atomic gauge, $u(\mathbf k+\mathbf G) = e^{-i\mathbf G\cdot\mathbf r}u(\mathbf k)$):

```text
p-type (E = 0)    U = 1.0, V = 0.0: g4 (intra) +1.000, g3 (pair hop) +0.000, g2 (forward) +0.000, g1 (exchange) +0.000
p-type (E = 0)    U = 0.0, V = 1.0: g4 (intra) +0.000, g3 (pair hop) +0.000, g2 (forward) +2.000, g1 (exchange) +0.000
m-type (E = -2t)  U = 1.0, V = 0.0: g4 (intra) +0.500, g3 (pair hop) -0.250, g2 (forward) +0.250, g1 (exchange) +0.250
m-type (E = -2t)  U = 0.0, V = 1.0: g4 (intra) +1.000, g3 (pair hop) +0.000, g2 (forward) +1.500, g1 (exchange) +0.000
```

At the **p-type** filling every patch state lives on a single, different sublattice. On-site $U$ can only scatter two electrons on the same sublattice, so it produces *only* the intra-patch coupling $g_4 = U$. Nearest-neighbour $V$ couples different sublattices, so it produces only the inter-patch forward term $g_2 = 2V$ (two bonds per sublattice pair). The exchange and pair-hopping couplings, which in the square-lattice problem drive both AF and $d$-wave pairing, start at zero. At the **m-type** filling the patch states share one sublattice with weight $\frac12\cdot\frac12$, and $U$ gives $g_4 = U/2$ and $\vert g_{1,2,3}\vert = U/4$.

There is a simple structural consequence. Suppose only intra-patch couplings are non-zero. In any one-loop diagram for a coupling with external legs on two different patches, some vertex must carry external legs on two different patches, because each intra-patch vertex has all four legs, including its two internal ones, on one patch, and the two internal lines connect the two vertices. So **within any patch model, a purely intra-patch vertex never generates inter-patch couplings at one loop.** At the p-type filling with on-site $U$ only, the van Hove patches are decoupled at the level of the leading logarithms; inter-patch couplings enter only through the less singular contributions away from the saddle points, or through $V$. This is the RG version of the sublattice interference of Kiesel and Thomale [2012], and the reason why nearest-neighbour $V$ and longer-range terms play a much larger role on kagome than on the square lattice.

!!! warning "Common mistake: the sign of the pair hopping"
    The m-type value $g_3 = -U/4$ depends on the phase convention for the Bloch states at the patch points: $\mathbf k_4 = 2M_1 - M_2$ is equivalent to $M_2$ only up to a reciprocal lattice vector, and the atomic and periodic gauges differ there by sublattice-dependent signs. The eigenvalues of the patch pairing matrix are gauge invariant, but which eigenvector is "$s$" and which is "$d$" in patch space is not. Always identify a pairing symmetry by transforming the eigenvector to the sublattice basis and real space, never from the sign of $g_3$ alone. In a TU code in the sublattice basis the problem does not arise.

### 18.10.2 What fRG has found on kagome

The first fRG studies of the kagome Hubbard model at van Hove filling were by Kiesel, Platt and Thomale [2013] (N-patch fRG with on-site $U$ and nearest-neighbour $V$) and by Wang, Li, Xiang and Wang [2013] (singular-mode fRG, a channel-decomposed scheme closely related to TU-FRG). Both found a rich competition of instabilities as a function of $V/U$, including spin and charge bond orders, density waves and unconventional ($d+id$-type and $f$-wave) superconductivity, with the sublattice structure of the patch states strongly suppressing the on-site-driven channels at the p-type filling. The details of the phase diagrams (which order where, and with which $V/U$ boundaries) differ between the two works and depend on the scheme; read both papers for them rather than relying on a summary. After the discovery of AV$_3$Sb$_5$, fRG and RPA studies of models built for these compounds (for example Wu *et al.* [2021] on the pairing symmetry and Denner, Thomale and Neupert [2021] on the charge order) used the same machinery with multi-orbital, ab-initio-derived hopping.

Two lessons carry over directly to a kagome TU-FRG code:

1. The leading instability at the p-type filling is decided by subleading, non-patch contributions and by $V$. A code that does not resolve momenta away from the saddle points (two- or three-patch) is not sufficient there; this is exactly what TU-FRG with a fine $\mathbf q$ grid is for.
2. Bond-centred orders need form factors that live on bonds. A TU calculation with only the on-site form factor cannot represent charge bond order or loop currents and will report the wrong leading channel. Include at least the nearest-neighbour Bravais shell (Section 18.7.5).

---

## 18.11 Limitations and extensions

* **Truncation.** Neglecting $\Gamma^{(6)}$ makes one-loop fRG a weak-coupling method. For $U$ comparable to the bandwidth results are qualitative. Multiloop fRG [Kugler and von Delft 2018] converges to the parquet approximation and removes the regulator dependence of that approximation; it is more expensive by a factor that grows with the loop number.
* **Self-energy and frequency dependence.** Static, $\Sigma = 0$ flows miss quasiparticle renormalisation, incoherence and retardation. Frequency-dependent TU-FRG and Katanin-type schemes with self-energy exist but cost much more.
* **Strong coupling.** fRG has no Mott physics at one loop. Starting the flow from the DMFT solution (DMF$^2$RG, Taranto *et al.* [2014]) is one way to combine local correlations with the momentum structure from fRG (see Chapter [15](ch15-beyond-dmft.md)).
* **Ordered phases.** The symmetric flow stops at $\Lambda_c$. Symmetry-broken flows (with anomalous vertices) or RG+MF are needed below.
* **Regulator dependence.** Truncated flows depend on the cutoff scheme; the momentum cutoff suppresses ferromagnetism. Report results from at least two schemes for any claim near a phase boundary.
* **Discretisation.** Patch number, $N_q$ and $N_{\rm ff}$ must all be converged; incommensurate orders need fine $\mathbf q$ grids.
* **Missing couplings.** Long-range Coulomb and electron-phonon interactions can be added to the bare vertex; a purely electronic fRG cannot settle the role of phonons in kagome charge order.

---

## 18.12 Worked examples

### Worked example 18.1 — The nesting term in $dg_3/dy$

Evaluate Eq. (18.10) for $V(A,A,B) = g_3$ ($\mathbf k_1 = \mathbf k_2 = A$, $\mathbf k_3 = \mathbf k_4 = B$).

**pp term**, total momentum $2A\equiv0$, so both internal lines are in the same patch ($L^{\rm pp}\to d_0$): $-d_0[V(A,A,A)V(A,A,B) + V(A,A,B)V(B,B,B)] = -2d_0g_4g_3$.

**Direct ph term**, transfer $\mathbf k_1 - \mathbf k_3 = \mathbf Q$, internal lines in different patches ($L^{\rm ph}\to -d_1$). For $p = A$ ($p+\mathbf Q = B$): $2V(A,A,B)V(B,A,A) - V(A,A,B)V(B,A,A) - V(A,A,B)V(A,B,A) = 2g_3g_1 - g_3g_1 - g_3g_2$, using $V(B,A,A) = g_1$ and $V(A,B,A) = g_2$. For $p = B$: $2V(A,B,B)V(A,A,B) - V(B,A,B)V(A,A,B) - V(A,B,B)V(A,A,B) = g_1g_3 - g_2g_3$. Sum times $-d_1$: $2d_1g_3(g_2 - g_1)$.

**Crossed ph term**, transfer $\mathbf k_3 - \mathbf k_2 = \mathbf Q$, $L^{\rm ph}\to-d_1$: $-(-d_1)[V(A,A,B)V(A,B,A) + V(A,B,A)V(A,A,B)] = 2d_1g_2g_3$.

**Total:** $dg_3/dy = -2d_0g_3g_4 + 2d_1g_3(2g_2 - g_1)$, the third line of Eq. (18.15). $\checkmark$

---

## Lab 18 — Two-patch RG, N-patch temperature flow and kagome patch couplings

Run from the repository root:

```bash
OMP_NUM_THREADS=1 python3 code/labs/ch18_functional_rg.py
```

Runtime: about 22 s on one core (the script reports "Lab 18 finished in 22.3 s"). Four parts:

**A. The generic antisymmetrised flow**, Eq. (18.8), on (patch, spin) states with static kernels. It checks that the right-hand side is antisymmetric, that it keeps the SU(2) form of Eq. (18.9), and that it equals the SU(2)-reduced Eq. (18.10) on random couplings. Use this function as the reference implementation for any faster code you write.

**B. Two-patch RG.** The script does not type in Eq. (18.15); it *derives* the quadratic coefficients from part A by evaluating the flow on unit vectors in coupling space, prints them, and compares with the Furukawa-Rice-Salmhofer form (all four channels agree). It checks the exact Cooper ladder (Problem 18.2) and integrates the two cases of Section 18.6.3, producing `two_patch_flow.png`.

**C. N-patch temperature flow** for the $t$-$t'$ Hubbard model: $N = 16$ angular patches with centres on the Fermi surface (patch 0 at $(\pi,0)$, patch 4 at $(0,\pi)$), loop integrals on a $32\times32$ grid binned into patches, Eq. (18.13) for the kernels with the degenerate limits handled analytically, second-order Runge-Kutta in $\ln T$ from $T_0 = 5t$, stop at $\max\vert V\vert = 25t$. It then builds the channel matrices of Eq. (18.21) and prints the numbers quoted in Section 18.9. Figures: `npatch_flow.png`, `pairing_form_factor.png`.

**D. Kagome patch couplings** from Eq. (18.22) at both van Hove fillings, for $U$ and $V$ separately (Section 18.10.1).

All 18 physics checks pass (they are `assert`s that print "check passed"): antisymmetry and SU(2) form of the flow, equality of Eqs. (18.8) and (18.10), agreement with the literature two-patch equations, the exact Cooper ladder, AF at perfect nesting and $d$-wave pairing when nesting is cut (two-patch and N-patch), the ferromagnetic tendency below the van Hove filling, the lower scale for frustrated nesting, and the kagome patch couplings of Section 18.10.1.

What to look for: in `npatch_flow.png` the half-filled flow (blue) diverges at the highest temperature ($T_c\approx0.090t$ for $U = 2t$); the $d$-wave case (orange) shows a slow build-up followed by a kink when pairing takes over ($T_c\approx0.018t$ even with the larger $U = 3t$); the ferromagnetic case (green) stays flat for a long time and then shoots up close to $T_c\approx0.0055t$. The N = 16 results are a demonstration, not converged numbers: the coarse grid shifts $T_c$ by tens of per cent.

Try this:

1. Set `NPatchFRG(24, ...)` and `nfine=48` and rerun part C. Which numbers move: the channel ranking or the $T_c$ values? (Expect the ranking to be stable and $T_c$ to change.)
2. Scan $\mu$ from $-0.6t$ to $-1.2t$ at $t' = -0.25t$, $U = 3t$, and plot the leading eigenvalue of each channel at $T_c$ versus $\mu$: you should see the $d$-wave to ferromagnet crossover around the van Hove filling $\mu = -t$.
3. Generalise part A to three patches with momenta in $\mathbb Z_2\times\mathbb Z_2$ ($M_1+M_2\equiv M_3$), start from the p-type couplings of part D with $V = 0$, and verify the statement of Section 18.10.1 that no inter-patch coupling is generated. Then switch on $V$ and see which couplings grow.

---

## Quiz

**Q1 (single answer).** Why do most fermionic fRG studies use the 1PI (Wetterich) hierarchy rather than the Polchinski equation?

- **A.** Only the Wetterich equation is exact.
- **B.** The 1PI vertices contain the self-energy and full propagator naturally, and the level-2 truncation keeps the one-loop channel structure without tree terms.
- **C.** The Polchinski equation cannot be written for Grassmann fields.
- **D.** The Wetterich equation needs no regulator.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. A is false: both Eqs. (18.2) and (18.3)/(18.4) are exact.
    2. B is the practical reason: the flow of $\Sigma$ and $\Gamma^{(4)}$ in Eqs. (18.6)-(18.7) has the full $G$ in loops, and neglecting $\Gamma^{(6)}$ leaves the familiar pp and ph bubbles.
    3. C is false: Salmhofer and Honerkamp used the fermionic Polchinski equation.
    4. D is false: the regulator $R^\Lambda$ is the whole construction.

**Q2 (multiple answers).** Which of these are approximations?

- **A.** Setting $\Gamma^{(6)} = 0$.
- **B.** The Wetterich equation itself.
- **C.** Evaluating the vertex at zero frequency.
- **D.** Replacing the radial momentum dependence by the Fermi-surface value (patching).

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: the level-2 truncation (Section 18.3.2).
    2. B: exact (Section 18.2.3).
    3. C: the static approximation drops retardation.
    4. D: justified by RG irrelevance but still an approximation.

**Q3 (single answer).** With the conventions of this chapter, a constant repulsive $V>0$ in the pp term of Eq. (18.10) alone:

- **A.** grows and diverges.
- **B.** decreases logarithmically (Coulomb pseudopotential effect).
- **C.** stays constant.
- **D.** changes sign at a finite scale.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\Pi^{\rm pp}\ge0$ grows as the flow proceeds, so $dV = -V\,d\Pi^{\rm pp}\,V<0$.
    2. The solution $V/(1 + V\Pi^{\rm pp})$ decreases but never changes sign.
    3. This is the screening of a repulsion in the Cooper channel (the Morel-Anderson $\mu^*$).

**Q4 (multiple answers).** A sharp momentum-shell cutoff:

- **A.** suppresses particle-hole fluctuations at $\mathbf q\to0$ until $\Lambda < v_Fq/2$.
- **B.** underestimates ferromagnetic tendencies.
- **C.** gives the same truncated flow as the temperature cutoff.
- **D.** is cured, for this problem, by the temperature or $\Omega$ flow.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: both lines must lie outside the shell; at $T = 0$ they cannot straddle the Fermi surface if $\vert\xi_{\mathbf k+\mathbf q}-\xi_{\mathbf k}\vert<2\Lambda$ (Problem 18.8).
    2. B follows: ferromagnetism is the $\mathbf q = 0$ ph channel.
    3. C is false: truncated flows depend on the regulator.
    4. D: those schemes treat all $\mathbf q$ alike (Section 18.5).

**Q5 (single answer).** In the two-patch model, which coupling must grow positive for *both* antiferromagnetism and $d$-wave pairing to win?

- **A.** $g_1$ **B.** $g_2$ **C.** $g_3$ **D.** $g_4$

??? success "Answer and line-by-line reasoning"
    **C.**

    1. AF coupling: $g_2 + g_3$; $d$-wave: $g_3 - g_4$ (Eq. (18.16)).
    2. $g_3$ enters both with a plus sign; positive pair hopping between $(\pi,0)$ and $(0,\pi)$ is attractive for $\Delta_A = -\Delta_B$.
    3. The nesting term $2d_1g_3(2g_2 - g_1)$ is what makes $g_3$ grow.

**Q6 (multiple answers).** In TU-FRG:

- **A.** each channel function depends on a bosonic transfer momentum, kept on a fine grid.
- **B.** the fermionic momentum dependence is expanded in a truncated set of form factors.
- **C.** inserting the truncated unity between two vertices is exact for any $N_{\rm ff}$.
- **D.** inter-channel feedback enters through the projections $\hat P$, $\hat C$, $\hat D$ of the full vertex.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A and B: Eqs. (18.17)-(18.18).
    2. C is false: completeness needs all $N$ form factors; truncation is the approximation.
    3. D: Section 18.7.4; without the projections each channel would be an RPA.

**Q7 (single answer).** If $\hat M$ and $\hat K$ in Eq. (18.20) are replaced by their own channel only, with the on-site form factor only, the flow integrates to:

- **A.** second-order perturbation theory.
- **B.** the RPA in the magnetic and density channels, $U/(1\mp U\chi^0)$.
- **C.** the parquet approximation.
- **D.** DMFT.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\dot M = -M\dot\Pi M$ with $M(\Lambda_0) = U$ gives $M = U/(1 + U\Pi^{\rm ph}) = U/(1 - U\chi^0)$.
    2. $\dot K = K\dot\Pi K$ gives $K = U/(1 - U\Pi^{\rm ph}) = U/(1 + U\chi^0)$.
    3. These are the RPA spin and charge vertices (Problem 18.3).

**Q8 (multiple answers).** At the p-type kagome van Hove filling with on-site $U$ only:

- **A.** the initial inter-patch couplings $g_1$, $g_2$, $g_3$ vanish.
- **B.** a one-loop patch flow starting from intra-patch couplings only cannot generate inter-patch couplings.
- **C.** the leading instability is necessarily ferromagnetic.
- **D.** a calculation that resolves momenta away from the saddle points (e.g. TU-FRG) is needed to decide the instability.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: lab part D, Eq. (18.22): each patch state lives on its own sublattice.
    2. B: the diagrammatic argument of Section 18.10.1.
    3. C does not follow: the outcome depends on non-patch contributions and on $V$.
    4. D follows from B.

**Q9 (single answer).** Your kagome TU-FRG finds a doubly degenerate leading pairing eigenvalue in the $E_2$ irrep. What can you conclude from the flow alone?

- **A.** The state is $d+id$.
- **B.** The state is a real nematic $d$-wave.
- **C.** The pairing is $d$-wave like; the combination below $T_c$ needs a Ginzburg-Landau or mean-field analysis.
- **D.** Nothing, since degeneracies are numerical artefacts.

??? success "Answer and line-by-line reasoning"
    **C.**

    1. The symmetric flow fixes the irrep, not the combination.
    2. The quartic GL terms (often favouring the chiral $d+id$ that gaps the whole Fermi surface) decide between A and B.
    3. D is false: the degeneracy is enforced by $C_{6v}$.

**Q10 (single answer).** At $t' = 0$, half filling, the lab's leading pairing eigenvector has overlap $0.81$ with $\cos k_x-\cos k_y$, yet AF wins. This means:

- **A.** the code is wrong.
- **B.** AF fluctuations already generate a $d$-wave attraction, but the AF channel diverges first.
- **C.** the ground state is a $d$-wave superconductor.
- **D.** the pairing eigenvalue is positive and therefore repulsive.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The pairing eigenvalue (5.45) is sizeable and has $d$ shape.
    2. The AF eigenvalue (19.58) is larger, so the flow is AF-dominated.
    3. When nesting is spoiled (orange case) the same mechanism makes pairing leading.

---

## Practice problems

### Problem 18.1 — The static bubbles  (difficulty: ★★☆)

Derive Eq. (18.11) by contour summation and find the limits $\xi_3 = \xi_4 = \xi$ of both, and their values at $\xi = 0$.

??? success "Solution (line by line)"
    **Step 1 (summation rule).** $f(z) = (e^{z/T}+1)^{-1}$ has simple poles at $z = i\omega_n$ with residue $-T$. For $h(z)$ decaying faster than $1/\vert z\vert$, the contour integral of $h(z)f(z)$ over a large circle vanishes, so the sum of all residues is zero:

    $$
    T\sum_n h(i\omega_n) = \sum_{z_j\,\in\,\text{poles of }h}\mathrm{Res}[h,z_j]\,f(z_j).
    $$

    **Step 2 (ph).** $h(z) = [(z-\xi_3)(z-\xi_4)]^{-1}$ has residues $1/(\xi_3-\xi_4)$ at $\xi_3$ and $1/(\xi_4-\xi_3)$ at $\xi_4$:

    $$
    \Pi^{\rm ph} = \frac{f(\xi_3) - f(\xi_4)}{\xi_3 - \xi_4}.
    $$

    **Step 3 (pp).** $h(z) = [(z-\xi_3)(-z-\xi_4)]^{-1} = -[(z-\xi_3)(z+\xi_4)]^{-1}$ has residues $-1/(\xi_3+\xi_4)$ at $\xi_3$ and $+1/(\xi_3+\xi_4)$ at $-\xi_4$. With $f(-\xi_4) = 1 - f(\xi_4)$:

    $$
    \Pi^{\rm pp} = \frac{-f(\xi_3) + 1 - f(\xi_4)}{\xi_3 + \xi_4} = \frac{1 - f(\xi_3) - f(\xi_4)}{\xi_3+\xi_4}.
    $$

    **Step 4 (limits).** For $\xi_4\to\xi_3 = \xi$ the ph quotient becomes a derivative, and the pp one is evaluated directly:

    $$
    \boxed{\Pi^{\rm ph}\to f'(\xi) = -\frac{f(1-f)}{T},\qquad \Pi^{\rm pp}\to\frac{1-2f(\xi)}{2\xi} = \frac{\tanh(\xi/2T)}{2\xi}}
    $$

    At $\xi = 0$: $\Pi^{\rm ph} = -1/(4T)$ and $\Pi^{\rm pp} = 1/(4T)$.

    **Check.** Signs: $1-f_3-f_4$ has the sign of $\xi_3+\xi_4$, so $\Pi^{\rm pp}\ge0$; $f$ is decreasing, so $\Pi^{\rm ph}\le0$. Both scale as $1/T$ at the Fermi level, which after the momentum integral gives the $\ln(1/T)$ (and $\ln^2$ at a van Hove point) of Section 18.6.2. $\checkmark$

### Problem 18.2 — The Cooper ladder is exact in the pp-only flow  (difficulty: ★★☆)

Treat $\Gamma$ in the pp channel at fixed total momentum as a matrix in the relative momentum, $\dot\Gamma = -\Gamma\dot\Pi\Gamma$, with $\Pi(\Lambda_0) = 0$ and $\Gamma(\Lambda_0) = V$. Show that $\Gamma(\Lambda) = V[1 + \Pi(\Lambda)V]^{-1}$.

??? success "Solution (line by line)"
    **Step 1.** Use $\frac{d}{d\Lambda}\Gamma^{-1} = -\Gamma^{-1}\dot\Gamma\Gamma^{-1}$.

    **Step 2.** Insert the flow: $\frac{d}{d\Lambda}\Gamma^{-1} = -\Gamma^{-1}(-\Gamma\dot\Pi\Gamma)\Gamma^{-1} = \dot\Pi$.

    **Step 3.** Integrate: $\Gamma^{-1}(\Lambda) = V^{-1} + \Pi(\Lambda)$.

    **Step 4.** Invert:

    $$
    \boxed{\Gamma(\Lambda) = (V^{-1} + \Pi)^{-1} = V(1 + \Pi V)^{-1}}
    $$

    **Check.** Expanding gives $V - V\Pi V + V\Pi V\Pi V - \dots$, the ladder series. For a negative eigenvalue $-\vert v\vert$ of $V$ the denominator vanishes at $\Pi = 1/\vert v\vert$, the BCS instability. For two patches the eigenvalues are $g_4\pm g_3$, reproducing the lab's "Cooper ladder exact" checks: with $g_3 = 0.4$, $g_4 = 0.1$ the $s$ combination falls from $0.5$ to $0.2$ at $y = 3$ while the $d$ combination $-0.3$ runs away at $y = 1/0.3$. $\checkmark$

### Problem 18.3 — RPA from the magnetic and density channels  (difficulty: ★★☆)

For the Hubbard model keep only the on-site form factor and only the channel's own contribution in $\hat M$ and $\hat K$ of Eq. (18.20). (a) Integrate both flows. (b) Show that $M$ diverges when $U\chi^0(\mathbf q) = 1$. (c) Verify that $\hat K(\Lambda_0) = U$.

??? success "Solution (line by line)"
    **Step 1 (initial values).** At $\Lambda_0$, $C = D = 0$ so $\hat C = \hat D = U$ (on-site projection of the constant $U$), hence $\hat M = U$ and $\hat K = 2U - U = U$. This answers (c).

    **Step 2 (magnetic).** $\dot M = -M\dot\Pi^{\rm ph}M$ is the same matrix ODE as in Problem 18.2 with $\Pi\to\Pi^{\rm ph}$: $M = U/(1 + U\Pi^{\rm ph})$.

    **Step 3 (density).** $\dot K = +K\dot\Pi^{\rm ph}K$ has the opposite sign: $\frac{d}{d\Lambda}K^{-1} = -\dot\Pi^{\rm ph}$, so $K = U/(1 - U\Pi^{\rm ph})$.

    **Step 4.** With $\chi^0 = -\Pi^{\rm ph}\ge0$:

    $$
    \boxed{M(\mathbf q) = \frac{U}{1 - U\chi^0(\mathbf q)},\qquad K(\mathbf q) = \frac{U}{1 + U\chi^0(\mathbf q)}}
    $$

    $M$ diverges at $U\chi^0(\mathbf q) = 1$, the Stoner criterion of Chapter [17](ch17-rpa-instabilities.md). This answers (a) and (b).

    **Check.** $U\to0$: both $\to U$. The charge vertex is screened, the spin vertex enhanced, as in RPA. $\checkmark$

### Problem 18.4 — Fierz decomposition for AF and $d$-wave pairing  (difficulty: ★★☆)

Using the two-patch couplings, derive (a) the AF coupling $g_2 + g_3$ and (b) the pair-channel eigenvalues $g_4\pm g_3$, identifying which eigenvector is $d_{x^2-y^2}$.

??? success "Solution (line by line)"
    **Step 1 (exchange elements at $\mathbf Q$).** In $c^\dagger_{k_3\sigma}c^\dagger_{k_4\sigma'}c_{k_2\sigma'}c_{k_1\sigma}$, the exchange bilinear is $c^\dagger_{k_4\sigma'}c_{k_1\sigma}$ with transfer $\mathbf k_4 - \mathbf k_1 = \mathbf Q$. For $\mathbf k_1 = A$, $\mathbf k_4 = B$, momentum conservation gives $\mathbf k_3 = \mathbf k_2 + \mathbf Q$: either $(\mathbf k_2,\mathbf k_3) = (A,B)$, coupling $V(A,A,B) = g_3$, or $(B,A)$, coupling $V(A,B,A) = g_2$.

    **Step 2 (Fierz).** $\delta_{\sigma_3\sigma_1}\delta_{\sigma_4\sigma_2}$ rewritten in the exchange pairing contains $\frac12\boldsymbol\sigma_{\sigma_4\sigma_1}\cdot\boldsymbol\sigma_{\sigma_3\sigma_2}$; reordering the operators gives an extra minus sign, so the interaction contains $-c\,(g_2 + g_3)\,\mathbf S_{\mathbf Q}\cdot\mathbf S_{-\mathbf Q}$, with a positive constant $c$, for the $s$-form spin density $\mathbf S_{\mathbf Q} = \sum_{P}c^\dagger_{P+\mathbf Q}\boldsymbol\sigma c_P$.

    **Step 3.** A negative coefficient of $\mathbf S_{\mathbf Q}\cdot\mathbf S_{-\mathbf Q}$ favours $\langle\mathbf S_{\mathbf Q}\rangle\ne0$; so the AF coupling is

    $$
    \boxed{\lambda_{\rm AF}\propto g_2 + g_3}
    $$

    **Step 4 (pairing).** With $b_P = c_{-P\downarrow}c_{P\uparrow}$ ($-A\equiv A$), the terms $V(P,-P,P')$ give $\sum_{PP'}V(P,-P,P')b^\dagger_{P'}b_P$ with $V(A,A,A) = g_4$, $V(A,A,B) = g_3$. The matrix $\begin{pmatrix}g_4&g_3\\g_3&g_4\end{pmatrix}$ has eigenvectors $(1,1)$ with $g_4+g_3$ and $(1,-1)$ with $g_4-g_3$.

    **Step 5.** $\cos k_x - \cos k_y$ is $-2$ at $A$ and $+2$ at $B$: the $(1,-1)$ vector is $d_{x^2-y^2}$. Its coupling $g_4 - g_3$ is attractive when $g_3>g_4$:

    $$
    \boxed{\lambda_d = -(g_4 - g_3),\qquad\lambda_s = -(g_4+g_3)}
    $$

    **Check.** For the bare Hubbard model $g_3 = g_4 = U$: $\lambda_d = 0$, $\lambda_s = -2U$ (repulsive). The $d$ channel is attractive only once the flow has made $g_3>g_4$. $\checkmark$

### Problem 18.5 — Kagome patch couplings by hand  (difficulty: ★★☆)

Using $u(M_1) = (1,0,0)$ for the p-type state and $u(M_1) = (0,1,1)/\sqrt2$ for the m-type state (and their $C_3$ images on the other patches), evaluate Eq. (18.22) for (a) $g_4$ and $g_2$ with on-site $U$ at both fillings, and (b) $g_2$ with nearest-neighbour $V$ at the p-type filling.

??? success "Solution (line by line)"
    **Step 1 (on-site U).** $W_{ab} = U\delta_{ab}$, so $V(\mathbf k_1,\mathbf k_2,\mathbf k_3) = U\sum_a u_a^*(\mathbf k_3)u_a(\mathbf k_1)u_a^*(\mathbf k_4)u_a(\mathbf k_2)$.

    **Step 2 ($g_4$).** All momenta at $M_1$: $g_4 = U\sum_a\vert u_a\vert^4$. p-type: $1$. m-type: $2\times(1/2)^2 = 1/2$. So $g_4 = U$ and $U/2$.

    **Step 3 ($g_2$, forward).** $\mathbf k_3 = \mathbf k_1 = M_1$, $\mathbf k_4 = \mathbf k_2 = M_2$: $g_2 = U\sum_a\vert u_a(M_1)\vert^2\vert u_a(M_2)\vert^2$. p-type: the states live on different sublattices, so $0$. m-type: they share one sublattice: $\frac12\cdot\frac12 = \frac14$.

    **Step 4 (NN V, p-type).** For $g_2$ the transfer is $\mathbf k_1 - \mathbf k_3 = 0$, $W_{ab}(0) = 2V$ for $a\ne b$ (two bonds per pair). Only $a = s_1$, $b = s_2$ contribute, with weight $1$:

    $$
    \boxed{g_2^{\rm p}(V) = 2V,\quad g_4^{\rm p} = U,\quad g_4^{\rm m} = U/2,\quad g_2^{\rm m}(U) = U/4}
    $$

    **Check.** These are the lab's printed values ($+2.000$, $+1.000$, $+0.500$, $+0.250$). $\checkmark$

### Problem 18.6 — How much does a van Hove singularity raise $\Lambda_c$?  (difficulty: ★★☆)

A Cooper channel with dimensionless attraction $g$ ($x(0) = -g$) flows as $dx/dy = -x^2$. Compare $\Lambda_c/\Lambda_0$ when (a) $y = \ln(\Lambda_0/\Lambda)$ (constant DOS) and (b) $y = \ln^2(\Lambda_0/\Lambda)$ (van Hove), for $g = 0.1$ and $g = 0.25$.

??? success "Solution (line by line)"
    **Step 1.** $x(y) = -g/(1 - gy)$ diverges at $y_c = 1/g$.

    **Step 2 (a).** $\ln(\Lambda_0/\Lambda_c) = 1/g$: $\Lambda_c = \Lambda_0e^{-1/g}$ (BCS).

    **Step 3 (b).** $\ln^2(\Lambda_0/\Lambda_c) = 1/g$: $\Lambda_c = \Lambda_0e^{-1/\sqrt g}$.

    **Step 4 (numbers).**

    $$
    \boxed{g = 0.1:\ e^{-10} = 4.5\times10^{-5}\ \text{vs}\ e^{-3.16} = 0.042;\qquad g = 0.25:\ e^{-4} = 0.018\ \text{vs}\ e^{-2} = 0.135}
    $$

    **Check.** The van Hove enhancement is exponential in $1/\sqrt g$; it is why van Hove fillings are favoured for weak-coupling instabilities. The lab's two-patch runs ($g_i = 0.25$ with all channels) diverge at $y_c = 2.31$-$2.64$, i.e. *earlier* than the pure Cooper estimate $y_c = 4$, because nesting accelerates the flow. $\checkmark$

### Problem 18.7 — Cost of a kagome TU-FRG step  (difficulty: ★☆☆)

Three sublattices, seven Bravais form factors, $N_q = 24^2$ transfer momenta, a fine loop grid of $N_p = 96^2$ points. Estimate (a) the memory of one channel, (b) the operations for one evaluation of all bubbles $\mathcal L(\mathbf q)$, (c) the operations for the matrix products of Eq. (18.19).

??? success "Solution (line by line)"
    **Step 1.** Composite dimension $D = 3\cdot3\cdot7 = 63$; one channel: $N_qD^2 = 576\times3969 = 2.29\times10^6$ complex numbers $\times16$ bytes $= 37$ MB.

    **Step 2.** Each bubble element is a sum over $N_p$ points of products of orbital $G$ factors and form factors. Per $\mathbf q$: $N_pD^2 = 9216\times3969 = 3.7\times10^7$; for all $\mathbf q$: $2.1\times10^{10}$, times the number of band pairs in the analytic Matsubara sum ($3\times3 = 9$): $\sim2\times10^{11}$ operations.

    **Step 3.** Matrix products: $N_q\times O(D^3) = 576\times2.5\times10^5 = 1.4\times10^8$, negligible.

    $$
    \boxed{\sim37\ \text{MB per channel},\quad\sim10^{11}\ \text{operations per bubble evaluation},\quad\text{products negligible}}
    $$

    **Check.** At $\sim10^{10}$ operations/s (vectorised, one node), one step takes tens of seconds; a flow of 100-300 steps takes hours. The bubbles dominate, so parallelise over $\mathbf q$ and exploit $C_{6v}$ to reduce $N_q$ by up to 12. $\checkmark$

### Problem 18.8 — The sharp cutoff kills the $\mathbf q\to0$ particle-hole bubble  (difficulty: ★★☆)

With $\Theta^\Lambda = \Theta(\vert\xi\vert - \Lambda)$, show that at $T = 0$ the regulated $\Pi^{\rm ph}_\Lambda(\mathbf q)$ vanishes for $\vert\xi_{\mathbf k+\mathbf q} - \xi_{\mathbf k}\vert<2\Lambda$ for all $\mathbf k$, and compare with the unregulated $\Pi^{\rm ph}(\mathbf q\to0) = -N(0)$.

??? success "Solution (line by line)"
    **Step 1.** $\Pi^{\rm ph}_\Lambda(\mathbf q) = \frac1N\sum_{\mathbf k}\Theta(\vert\xi_{\mathbf k}\vert-\Lambda)\Theta(\vert\xi_{\mathbf k+\mathbf q}\vert-\Lambda)\frac{f(\xi_{\mathbf k}) - f(\xi_{\mathbf k+\mathbf q})}{\xi_{\mathbf k}-\xi_{\mathbf k+\mathbf q}}$.

    **Step 2.** At $T = 0$ the numerator is non-zero only if $\xi_{\mathbf k}$ and $\xi_{\mathbf k+\mathbf q}$ have opposite signs.

    **Step 3.** Both satisfy $\vert\xi\vert>\Lambda$. Opposite signs then require $\vert\xi_{\mathbf k+\mathbf q}-\xi_{\mathbf k}\vert>2\Lambda$.

    **Step 4.** For small $q$, $\vert\xi_{\mathbf k+\mathbf q}-\xi_{\mathbf k}\vert\le v_{\max}q$; so for $v_{\max}q<2\Lambda$ every term vanishes:

    $$
    \boxed{\Pi^{\rm ph}_\Lambda(\mathbf q) = 0\quad\text{for } v_{\max}q<2\Lambda,\ T = 0}
    $$

    whereas without regulator $\Pi^{\rm ph}(\mathbf q\to0) = \frac1N\sum_{\mathbf k}f'(\xi_{\mathbf k}) = -N(0)$.

    **Check.** The uniform (compressibility, Stoner) response is reached only in the limit $\Lambda\to0$ *after* $q\to0$; with the order $q\to0$ first it never appears. In the temperature flow $\Pi^{\rm ph}_T(\mathbf q\to0) = \frac1N\sum f'(\xi)$ at every $T$, so ferromagnetism is visible. $\checkmark$

---

## Research project — A convergence-controlled TU-FRG phase diagram of kagome models at the two van Hove fillings

!!! info "At a glance"
    **Question:** For the kagome Hubbard model with on-site $U$ and nearest-neighbour $V$, and then for an ab-initio multi-orbital model of one AV$_3$Sb$_5$-type compound, which Fermi-surface instability leads at the p-type and m-type van Hove fillings, and which of these conclusions survive convergence in form factors, momentum resolution and choice of regulator?
    **Test beds:** kagome single-orbital model (both van Hove fillings); square lattice as benchmark; a Wannier model of CsV$_3$Sb$_5$ or CsTi$_3$Bi$_5$ (3D stacking optional, $k_z$ as a check).
    **Methods:** one-loop TU-FRG in the sublattice basis (temperature flow and interaction flow), N-patch fRG as a cross-check, Ginzburg-Landau analysis of degenerate leading eigenvectors, cRPA parameters from Chapter [16](ch16-ab-initio-downfolding.md).
    **Compute:** code development and square/kagome benchmarks on a workstation; full phase diagrams with $N_q = 24^2$-$36^2$ and 13 form factors: $10^3$-$10^4$ core-hours on a cluster.
    **Target journals:** Phys. Rev. B for a controlled method-plus-phase-diagram paper; Phys. Rev. Research or npj Quantum Materials if the material-specific part makes a clear, testable prediction (for example a pairing symmetry or a bond-order pattern that differs between two compounds).

### Why it matters

AV$_3$Sb$_5$ and related kagome metals have van Hove singularities near the Fermi level, charge order and unconventional superconductivity (Chapter [29](ch29-kagome-metals.md)), and weak-coupling fRG is a main tool to discuss them. The early kagome fRG phase diagrams differ in details, and at the p-type filling the conclusions rest on contributions away from the saddle points (Section 18.10.1), exactly where patch schemes are weakest. A phase diagram with documented convergence in $N_{\rm ff}$, $N_q$ and regulator would be a useful reference.

### The open question

Stated precisely: at the p-type and m-type fillings, for $0\le V/U\le0.6$ and $U$ up to about the bandwidth, (i) what is the leading instability (channel, $\mathbf q_c$, irrep) and its scale $T_c$; (ii) which boundaries move by more than their uncertainty when $N_{\rm ff}$ is increased from the on-site form factor to the first and second Bravais shells, and when the temperature flow is replaced by the interaction flow; (iii) does a realistic multi-orbital model, in which the van Hove states are not purely of one sublattice, behave like the p-type or like the m-type idealisation? Several groups have studied related questions with fRG, RPA and other methods; **search arXiv thoroughly (kagome functional renormalization group, truncated unity, AV3Sb5 fRG, kagome van Hove instabilities) before starting**, and define your contribution relative to what you find. Do not assume any of these questions is unanswered.

### Plan, step by step

1. **Reproduce the lab.** Run Lab 18 and do "Try this" 3 (three-patch kagome flow). *Checkpoint:* the p-type patch couplings $g_4 = U$, $g_2 = 2V$, and no inter-patch coupling generated from $g_4$ alone.
2. **Single-orbital TU-FRG on the square lattice.** Implement Eqs. (18.17)-(18.20) with the temperature flow, including the brute-force projection test of Section 18.7.4. *Checkpoints:* AF at $t' = 0$, $\mu = 0$ with $\mathbf q_c = (\pi,\pi)$; $d_{x^2-y^2}$ pairing at $t' = -0.25t$, $\mu = -0.8t$, $U = 3t$; $T_c$ values within a factor of about two of the lab's N-patch numbers ($0.090t$ and $0.018t$), which are themselves unconverged; with only the channel's own projection, exact agreement with RPA $U/(1 - U\chi^0)$ to numerical precision.
3. **Kagome TU-FRG in the sublattice basis**, $V = 0$. *Checkpoints:* at $U = 0^+$ no flow; the leading eigenvectors transform as irreps of $C_{6v}$ to $10^{-8}$; at the m-type filling, the leading on-site spin channel near $M$, consistent with the RPA of Chapter [17](ch17-rpa-instabilities.md) at small $U$.
4. **Add $V$ and scan.** Phase diagram in $(V/U, U)$ at both fillings, with $N_{\rm ff}\in\{1, 7, 13\}$ and $N_q\in\{12^2, 18^2, 24^2\}$. *Checkpoint:* bond orders appear only once nearest-neighbour form factors are included; report the leading-to-subleading eigenvalue ratio at each point.
5. **Regulator comparison.** Repeat a cut through the phase diagram with the interaction flow and with a smooth momentum cutoff. Mark regions where the leading channel depends on the scheme.
6. **Degenerate orders.** For $E$-irrep pairing and 3Q density waves, derive the quartic Ginzburg-Landau coefficients (fermion-loop integrals with the fRG form factors) and decide $d+id$ versus nematic, 1Q versus 3Q.
7. **Material.** Build a Wannier model (from your own DFT + Wannier90) of one compound, project cRPA $U$, $V$ (Chapter [16](ch16-ab-initio-downfolding.md)), and run the TU-FRG at the DFT filling and at fillings shifted by $\pm$ small doping.

### What makes it publishable

The deliverable is a phase diagram with error bars in the sense of discretisation and scheme dependence, which the early studies did not attempt systematically, plus a clear statement of what changes from the idealised p/m-type limits to a real material. Figures: (a) phase diagrams for both fillings with convergence shading; (b) $T_c$ versus $N_{\rm ff}$ and $N_q$ at representative points; (c) real-space pictures of the leading order parameters; (d) scheme comparison; (e) the material calculation with its van Hove sublattice weights.

### Risks, controls and how to know you are wrong

* *Projection bugs* produce plausible but wrong phase diagrams. Control: the brute-force projection test and the RPA limit (step 2).
* *Unresolved van Hove points.* The $\ln^2$ singularities need fine loop grids near $M$. Control: adaptive refinement around the saddle points; $T_c$ must converge.
* *Weak-coupling limits.* For $U$ beyond about the bandwidth one-loop results are not reliable; state the range and do not extrapolate.
* *Missing ingredients.* Phonons, long-range Coulomb and $k_z$ dispersion matter for real AV$_3$Sb$_5$; say that the result concerns the electronic model.
* *Symmetry check.* Any leading eigenvector that is not an irrep of $C_{6v}$ signals a discretisation or indexing error.

### Starting point in this repository

`code/labs/ch18_functional_rg.py`: part A (`rhs_generic`) is the reference flow for any patch discretisation; part C (`NPatchFRG`) contains the temperature-flow kernels with the degenerate limits (`dPi`) that a TU code reuses for $\mathcal L(\mathbf q)$; part D (`patch_couplings`) gives the band-projected initial vertex for cross-checks. The kagome Bloch Hamiltonian and Bravais shells come from `scslib.lattices.kagome()` (`hk`, `shells`). The RPA code of Lab 17 is the check of step 2.

---

## Further reading

* J. Polchinski, *Nucl. Phys. B* **231**, 269 (1984) — the exact Wilsonian flow equation.
* C. Wetterich, *Phys. Lett. B* **301**, 90 (1993) — the exact flow of the effective average action.
* T. R. Morris, *Int. J. Mod. Phys. A* **9**, 2411 (1994) — the exact RG equation and its expansions.
* R. Shankar, *Rev. Mod. Phys.* **66**, 129 (1994) — RG for interacting fermions; why only Fermi-surface couplings matter.
* M. Salmhofer and C. Honerkamp, *Prog. Theor. Phys.* **105**, 1 (2001) — fermionic RG flows: technique and theory.
* W. Metzner, M. Salmhofer, C. Honerkamp, V. Meden and K. Schönhammer, *Rev. Mod. Phys.* **84**, 299 (2012) — the standard review of fermionic fRG; read it alongside this chapter.
* P. Kopietz, L. Bartosch and F. Schütz, *Introduction to the Functional Renormalization Group*, Lecture Notes in Physics **798** (Springer, 2010).
* N. Dupuis *et al.*, *Phys. Rep.* **910**, 1 (2021) — the nonperturbative fRG and its applications.
* H. J. Schulz, *Europhys. Lett.* **4**, 609 (1987); N. Furukawa, T. M. Rice and M. Salmhofer, *Phys. Rev. Lett.* **81**, 3195 (1998) — two-patch RG at the van Hove filling.
* D. Zanchi and H. J. Schulz, *Phys. Rev. B* **61**, 13609 (2000); C. J. Halboth and W. Metzner, *Phys. Rev. B* **61**, 7364 (2000) — first N-patch fRG for the 2D Hubbard model.
* C. Honerkamp, M. Salmhofer, N. Furukawa and T. M. Rice, *Phys. Rev. B* **63**, 035109 (2001) — N-patch fRG, the saddle-point regime.
* C. Honerkamp and M. Salmhofer, *Phys. Rev. B* **64**, 184516 (2001) — temperature-flow RG; superconductivity versus ferromagnetism.
* C. Honerkamp, D. Rohe, S. Andergassen and T. Enss, *Phys. Rev. B* **70**, 235115 (2004) — the interaction-flow scheme.
* A. A. Katanin, *Phys. Rev. B* **70**, 115109 (2004) — the Katanin substitution and Ward identities.
* C. Husemann and M. Salmhofer, *Phys. Rev. B* **79**, 195125 (2009) — channel decomposition and the $\Omega$ scheme.
* J. Lichtenstein, D. Sánchez de la Peña, D. Rohe, E. Di Napoli, C. Honerkamp and S. A. Maier, *Comput. Phys. Commun.* **213**, 100 (2017) — high-performance TU-FRG.
* C. Platt, W. Hanke and R. Thomale, *Adv. Phys.* **62**, 453 (2013) — fRG for multi-orbital Fermi-surface instabilities.
* J. Reiss, D. Rohe and W. Metzner, *Phys. Rev. B* **75**, 075110 (2007) — RG + mean-field for antiferromagnetism and $d$-wave pairing.
* F. B. Kugler and J. von Delft, *Phys. Rev. Lett.* **120**, 057403 (2018) — multiloop fRG and the parquet approximation.
* C. Taranto, S. Andergassen, J. Bauer, K. Held, A. Katanin, W. Metzner, G. Rohringer and A. Toschi, *Phys. Rev. Lett.* **112**, 196402 (2014) — DMF$^2$RG.
* M. L. Kiesel and R. Thomale, *Phys. Rev. B* **86**, 121105(R) (2012) — sublattice interference in the kagome Hubbard model.
* M. L. Kiesel, C. Platt and R. Thomale, *Phys. Rev. Lett.* **110**, 126405 (2013) — fRG for the kagome Hubbard model at van Hove filling.
* W.-S. Wang, Z.-Z. Li, Y.-Y. Xiang and Q.-H. Wang, *Phys. Rev. B* **87**, 115135 (2013) — competing orders on the kagome lattice at van Hove filling.
* X. Wu *et al.*, *Phys. Rev. Lett.* **127**, 177001 (2021); M. M. Denner, R. Thomale and T. Neupert, *Phys. Rev. Lett.* **127**, 217601 (2021) — weak-coupling analyses of pairing and charge order in AV$_3$Sb$_5$.
