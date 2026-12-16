# Chapter 15 — Beyond DMFT: non-local correlations

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch15-beyond-dmft/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch15-beyond-dmft/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Identify precisely what single-site DMFT throws away: the momentum dependence of the self-energy, non-local two-particle vertices, critical fluctuations, non-local Coulomb interactions and non-local order parameters such as $d$-wave pairing.
    - Write the equations of cellular DMFT (CDMFT) and the dynamical cluster approximation (DCA), including periodisation, and know how they converge with cluster size.
    - Understand the diagrammatic extensions — dual fermions, the dynamical vertex approximation (D$\Gamma$A) and TRILEX — as expansions around DMFT built from local vertices, and the Bethe-Salpeter equation that underlies all of them.
    - Treat non-local Coulomb interactions with extended DMFT (EDMFT), and combine DMFT with first-principles many-body perturbation theory (GW+DMFT, QSGW+DMFT) with a diagrammatically controlled double counting.
    - Run a two-site CDMFT with an exact-diagonalisation solver for the 1D Hubbard chain, compare it with single-site DMFT and the exact Bethe-ansatz solution, and read off the non-local self-energy.

**Prerequisites:** Chapters [4](ch04-linear-response.md), [10](ch10-exact-diagonalisation.md), [13](ch13-slave-particles.md), [14](ch14-dmft.md) · **Lab:** `code/labs/ch15_beyond_dmft.py` · **Test beds:** 1D Hubbard chain (exact Bethe ansatz), 2D square-lattice Hubbard model (cuprate model), kagome Hubbard model (van Hove points and flat band), SrVO$_3$ (GW+DMFT)

Conventions as in Chapter [14](ch14-dmft.md): $\hbar = k_B = 1$; $G(\tau) = -\langle T_\tau c(\tau)c^\dagger(0)\rangle$; fermionic $\nu_n = (2n+1)\pi/\beta$, bosonic $\omega_m = 2m\pi/\beta$; $k = (\mathbf k, i\nu_n)$ and $q = (\mathbf q, i\omega_m)$ are four-vectors and $\sum_k \equiv \frac{1}{\beta N}\sum_{\mathbf k, n}$ unless stated otherwise. The Hubbard model is $H = \sum_{ij\sigma}t_{ij}c^\dagger_{i\sigma}c_{j\sigma} + U\sum_i n_{i\uparrow}n_{i\downarrow} - \mu\sum_{i\sigma}n_{i\sigma}$, and for the chain $t_{i,i\pm1} = -t$, $\varepsilon_k = -2t\cos k$.

---

## 15.1 What single-site DMFT misses

### 15.1.1 How fast non-local terms vanish

The locality of the self-energy in DMFT is exact only for $d\to\infty$. With the Metzner-Vollhardt scaling $t\propto d^{-1/2}$, the inter-site propagator falls off as $G_{ij}\propto d^{-\Vert\mathbf R_i - \mathbf R_j\Vert/2}$, where $\Vert\cdot\Vert$ is the Manhattan distance in lattice units, and the lowest-order skeleton diagram for the inter-site self-energy contains three such propagators, so

$$
\Sigma_{ij}\propto d^{-3\Vert\mathbf R_i - \mathbf R_j\Vert/2} .
\tag{15.1}
$$

The leading correction to DMFT is therefore a nearest-neighbour self-energy, suppressed but not small in $d = 2$ or $3$, and huge in $d = 1$. All methods in this chapter start from DMFT and restore some of what Eq. (15.1) discards.

### 15.1.2 The list of omissions

1. **Momentum dependence of $\Sigma(\mathbf k,\omega)$.** In DMFT, quasiparticle renormalisation $Z$ and scattering rate are the same everywhere on the Fermi surface. Angle-resolved photoemission on cuprates shows the opposite: coherent nodal quasiparticles and incoherent, gapped antinodal states (the pseudogap). A $\mathbf k$-independent $\Sigma$ cannot produce this.
2. **Short-range spin and charge correlations.** DMFT treats the surroundings of a site as a featureless bath. Nearest-neighbour singlet formation, which carries the superexchange energy $J = 4t^2/U$ per bond, is absent in the paramagnetic DMFT solution: in the paramagnetic Mott insulator of DMFT the local moments are uncorrelated and carry entropy $\ln 2$ per site down to $T = 0$.
3. **Non-local order parameters.** An anomalous self-energy in single-site DMFT is local, $\Sigma^{\rm an}_{ii}$, which supports only $s$-wave pairing. A $d_{x^2-y^2}$ order parameter lives on the bonds, $\langle c_{i\uparrow}c_{i+\hat x\downarrow}\rangle = -\langle c_{i\uparrow}c_{i+\hat y\downarrow}\rangle$, so it requires at least a $2\times2$ cluster or a momentum-dependent vertex.
4. **Critical fluctuations.** Susceptibilities in DMFT are built with a local irreducible vertex (Section 15.3.1). Phase transitions therefore have mean-field exponents, and DMFT predicts a finite Néel temperature even in two dimensions, in violation of the Mermin-Wagner theorem.
5. **Non-local Coulomb interaction.** A Hubbard model with only on-site $U$ has no long-range screening, no plasmons and no inter-site charge order. Real materials have $V_{ij}\neq0$, and $U$ itself is screened dynamically.
6. **Two-particle vertex corrections.** Response functions in DMFT come with only local vertex corrections. For the optical conductivity on lattices where the current vertex is odd in $\mathbf k$ (for example hypercubic lattices with nearest-neighbour hopping), the vertex corrections vanish altogether in DMFT, so the conductivity is a simple bubble of dressed Green's functions.

| Method | What is treated non-locally | Locality assumption | Main cost |
|---|---|---|---|
| CDMFT | $\Sigma_{ij}$ within a real-space cluster | none inside the cluster; zero outside | cluster impurity solver |
| DCA | $\Sigma(\mathbf K)$ on $N_c$ momentum patches | $\Sigma$ constant within a patch | cluster impurity solver |
| Dual fermions | full $\Sigma(\mathbf k,\nu)$ via a diagrammatic series | impurity vertices as building blocks | impurity two-particle vertex |
| D$\Gamma$A | full $\Sigma(\mathbf k,\nu)$ via ladders or parquet | fully irreducible (or channel-irreducible) vertex is local | vertex; parquet solver |
| TRILEX | $\Sigma(\mathbf k,\nu)$, $P(\mathbf q,\omega)$ | three-leg vertex is local | impurity with retarded interaction |
| EDMFT | charge or spin fluctuations from $V_{ij}$ or $J_{ij}$ | $\Sigma$ and polarisation local | impurity with retarded interaction |
| GW+DMFT | non-local part of $\Sigma$ and $P$ at GW level | local part beyond GW from impurity | GW on the full basis + impurity |

---

## 15.2 Cluster extensions: CDMFT and DCA

Both cluster methods replace the single impurity by a cluster of $N_c$ sites coupled to a self-consistent bath. They differ in how the lattice is tiled.

### 15.2.1 Cellular DMFT

Tile the lattice with identical clusters of $N_c$ sites (for the chain, $N_c = 2$: sites $0, 1$ of each supercell). Let $\tilde{\mathbf R}$ be the superlattice vectors, $\tilde{\mathbf k}$ the momenta of the reduced Brillouin zone, and define the $N_c\times N_c$ hopping matrix

$$
\hat t(\tilde{\mathbf k})_{ab} = \sum_{\tilde{\mathbf R}} t_{a,\,b+\tilde{\mathbf R}}\,e^{i\tilde{\mathbf k}\cdot\tilde{\mathbf R}} ,\qquad
\hat t_c = \frac{1}{\tilde N}\sum_{\tilde{\mathbf k}}\hat t(\tilde{\mathbf k}) ,
\tag{15.2}
$$

where $\hat t_c$ is the hopping inside one cluster. CDMFT [Kotliar, Savrasov, Pálsson and Biroli 2001; Lichtenstein and Katsnelson 2000] approximates the lattice self-energy by a matrix $\hat\Sigma_c(i\nu_n)$ that is the same in every cluster and independent of $\tilde{\mathbf k}$. The loop is:

$$
\hat G_c(i\nu_n) = \frac{1}{\tilde N}\sum_{\tilde{\mathbf k}}\Big[(i\nu_n + \mu)\hat 1 - \hat t(\tilde{\mathbf k}) - \hat\Sigma_c(i\nu_n)\Big]^{-1},
\tag{15.3}
$$

$$
\hat{\mathcal G}_0^{-1}(i\nu_n) = \hat G_c^{-1}(i\nu_n) + \hat\Sigma_c(i\nu_n),\qquad
\hat\Delta(i\nu_n) = (i\nu_n + \mu)\hat1 - \hat t_c - \hat{\mathcal G}_0^{-1}(i\nu_n) .
\tag{15.4}
$$

The cluster impurity model has the intra-cluster hopping $\hat t_c$, the interaction on each cluster site, and a matrix hybridisation $\hat\Delta$. Its solution gives a new $\hat\Sigma_c = \hat{\mathcal G}_0^{-1} - \hat G_{imp}^{-1}$, and the loop closes when $\hat G_{imp} = \hat G_c$. For $N_c = 1$ this is Chapter 14's DMFT.

**Periodisation.** CDMFT breaks the lattice translation symmetry down to the superlattice. To obtain a lattice $\Sigma(\mathbf k)$ one Fourier-transforms the cluster quantities:

$$
\Sigma(\mathbf k, i\nu_n) = \frac{1}{N_c}\sum_{a,b}e^{-i\mathbf k\cdot(\mathbf r_a - \mathbf r_b)}\,\Sigma_{c,ab}(i\nu_n) .
\tag{15.5}
$$

Periodising $\Sigma$ works well in metals. In a Mott insulator the gap is carried by poles of the self-energy, and the resulting zeros of $G$ are better captured by periodising the cumulant $\hat M = [(i\nu_n + \mu)\hat1 - \hat\Sigma_c]^{-1}$ with the same formula and then forming $G(\mathbf k) = [M(\mathbf k)^{-1} - \varepsilon_{\mathbf k}]^{-1}$ (Problem 15.4). The choice changes $\mathbf k$-resolved spectra but not cluster-local quantities such as the double occupancy.

### 15.2.2 The dynamical cluster approximation

DCA [Hettler, Tahvildar-Zadeh, Jarrell, Pruschke and Krishnamurthy 1998] works in momentum space. Divide the Brillouin zone into $N_c$ patches $P_{\mathbf K}$ centred on cluster momenta $\mathbf K$, and approximate

$$
\Sigma(\mathbf k, i\nu_n)\approx\Sigma(\mathbf K, i\nu_n)\quad\text{for }\mathbf k\in P_{\mathbf K}.
\tag{15.6}
$$

The coarse-grained Green's function and Weiss field are

$$
\bar G(\mathbf K, i\nu_n) = \frac{N_c}{N}\sum_{\tilde{\mathbf k}\in P_{\mathbf K}}\frac{1}{i\nu_n + \mu - \varepsilon_{\mathbf K+\tilde{\mathbf k}} - \Sigma(\mathbf K, i\nu_n)},\qquad
\mathcal G_0^{-1}(\mathbf K) = \bar G^{-1}(\mathbf K) + \Sigma(\mathbf K) .
\tag{15.7}
$$

The cluster impurity is now translation invariant with periodic boundary conditions and coarse-grained hopping $\bar\varepsilon_{\mathbf K} = \frac{N_c}{N}\sum_{\tilde{\mathbf k}\in P_{\mathbf K}}\varepsilon_{\mathbf K+\tilde{\mathbf k}}$, which is smaller in magnitude than the bare hopping (Problem 15.2). No periodisation is needed, but $\Sigma(\mathbf k)$ is piecewise constant, which produces artificial steps on the Fermi surface for small $N_c$.

### 15.2.3 Convergence, cost and what cluster size buys

* **Convergence with linear cluster size $L_c$.** For cluster-averaged quantities, DCA errors scale as $1/L_c^2$ and CDMFT errors as $1/L_c$, because CDMFT has open boundaries with the bath; quantities measured on the central sites of a CDMFT cluster converge faster [Maier, Jarrell, Pruschke and Hettler 2005].
* **Solvers.** ED with Lanczos handles cluster plus bath of about $12$-$16$ sites (for instance a $2\times2$ plaquette with eight bath sites). Continuous-time QMC (CT-INT, CT-AUX, CT-HYB) reaches larger clusters at finite temperature; the fermion sign problem limits low temperatures away from half filling, more severely as $N_c$ grows.
* **What size buys.** $N_c = 2$ captures the nearest-neighbour singlet and the bonding-antibonding splitting; $2\times2$ in 2D is the smallest cluster with a $d$-wave order parameter and the antinodal/nodal distinction; $8$-$16$ site DCA clusters resolve the Fermi-surface anisotropy of the pseudogap. Long-period stripes and long correlation lengths are beyond reach.

### 15.2.4 The two-site chain in the bonding/antibonding basis

For the chain with $N_c = 2$ and superlattice spacing $2$, the reduced zone is $K\in[-\pi/2,\pi/2)$ and

$$
\hat t(K) = \begin{pmatrix}0 & -t(1 + e^{-2iK})\\ -t(1 + e^{2iK}) & 0\end{pmatrix},\qquad \hat t_c = \begin{pmatrix}0 & -t\\ -t & 0\end{pmatrix}.
\tag{15.8}
$$

Cluster reflection symmetry ($0\leftrightarrow1$) makes $\Sigma_{00} = \Sigma_{11}$ and $\Sigma_{01} = \Sigma_{10}$, so the bonding ($+$) and antibonding ($-$) combinations $c_\pm = (c_0\pm c_1)/\sqrt2$ diagonalise all cluster matrices:

$$
\Sigma_\pm = \Sigma_{00}\pm\Sigma_{01},\qquad G_\pm = G_{00}\pm G_{01},\qquad \Delta_\pm(i\nu_n) = i\nu_n + \mu\pm t - \Sigma_\pm - G_\pm^{-1}.
\tag{15.9}
$$

Each channel couples to its own bath. At half filling, particle-hole symmetry maps the $+$ bath onto the $-$ bath with $\varepsilon\to-\varepsilon$, so only one channel's bath needs to be fitted. This is exactly the construction in the lab (Worked example 15.1).

---

## 15.3 Diagrammatic extensions

Cluster methods are limited to short distances. Diagrammatic extensions keep the single-site impurity but use its two-particle vertex to build long-range correlations. The common language is the Bethe-Salpeter equation.

### 15.3.1 Two-particle quantities and the Bethe-Salpeter equation

Define the generalised susceptibility in the particle-hole channel $r$ (density $d$ or magnetic $m$), with fermionic frequencies $\nu,\nu'$ and bosonic transfer $q = (\mathbf q,\omega)$, as a matrix $\chi_{r,q}^{\nu\nu'}$, and the bare bubble

$$
\chi^{\nu\nu'}_{0,q} = -\beta\,\delta_{\nu\nu'}\frac1N\sum_{\mathbf k}G(\mathbf k,\nu)\,G(\mathbf k+\mathbf q,\nu+\omega) .
\tag{15.10}
$$

The Bethe-Salpeter equation in channel $r$ reads, in matrix notation over $\nu,\nu'$ (with $1/\beta$ factors absorbed into the matrix product; conventions for these factors differ between papers, see Rohringer *et al.* 2018),

$$
\chi_{r,q} = \chi_{0,q} + \chi_{0,q}\,\Gamma_{r,q}\,\chi_{r,q}\quad\Longleftrightarrow\quad \chi_{r,q} = \left[\chi_{0,q}^{-1} - \Gamma_{r,q}\right]^{-1},
\tag{15.11}
$$

where $\Gamma_r$ is the vertex irreducible in channel $r$. The physical susceptibility is $\chi_r(q) = \beta^{-2}\sum_{\nu\nu'}\chi^{\nu\nu'}_{r,q}$. The full vertex $F$ is related to $\Gamma_r$ by $F = \Gamma_r + \Gamma_r\chi_0F$, and the parquet decomposition writes

$$
F = \Lambda + \Phi_{ph} + \Phi_{\overline{ph}} + \Phi_{pp},
\tag{15.12}
$$

with $\Lambda$ the fully irreducible vertex and $\Phi_r$ the reducible parts in the three channels.

**DMFT susceptibilities.** In infinite dimensions the irreducible vertex is local, so the lattice susceptibility of DMFT is

$$
\chi^{\rm DMFT}_{r,q} = \left[\chi_{0,q}^{-1} - \Gamma_r^{\rm loc}\right]^{-1},\qquad
\Gamma_r^{\rm loc} = \left(\chi_{0}^{\rm loc}\right)^{-1} - \left(\chi_r^{\rm loc}\right)^{-1},
\tag{15.13}
$$

with $\chi_0^{\rm loc}$ and $\chi_r^{\rm loc}$ measured on the impurity at the DMFT fixed point. The momentum dependence enters only through the bubble $\chi_{0,q}$. A phase transition is signalled when the leading eigenvalue of $\Gamma_r^{\rm loc}\chi_{0,q}$ reaches $1$ at some $\mathbf q$. Because $\Gamma^{\rm loc}$ does not know about long-wavelength fluctuations, this criterion has the Stoner/RPA structure and produces mean-field behaviour and a finite $T_N$ in 2D (Problem 15.6).

### 15.3.2 Dual fermions

The dual-fermion method [Rubtsov, Katsnelson and Lichtenstein 2008] writes the lattice action exactly as a sum of impurity actions plus a non-local remainder:

$$
S[\bar c,c] = \sum_i S_{imp}[\bar c_i,c_i] - \sum_{\mathbf k\nu\sigma}\bar c_{\mathbf k\nu\sigma}\left(\Delta_\nu - \varepsilon_{\mathbf k}\right)c_{\mathbf k\nu\sigma},
\tag{15.14}
$$

where $S_{imp}$ contains the DMFT hybridisation $\Delta_\nu$ and the interaction. A Hubbard-Stratonovich transformation of the second term introduces dual fields $f$; integrating out the original fermions site by site produces a dual action with

$$
\tilde G_0(\mathbf k,\nu) = G^{\rm DMFT}(\mathbf k,\nu) - g_\nu,\qquad G^{\rm DMFT}(\mathbf k,\nu) = \left[g_\nu^{-1} + \Delta_\nu - \varepsilon_{\mathbf k}\right]^{-1},
\tag{15.15}
$$

where $g_\nu$ is the impurity Green's function, and dual interactions given by the impurity's *full* (reducible) vertices: the lowest is the two-particle vertex $\gamma^{(4)}$ with amputated legs. The lattice Green's function follows exactly from the dual self-energy $\tilde\Sigma$:

$$
G(\mathbf k,\nu) = \left[\left(g_\nu + g_\nu\tilde\Sigma(\mathbf k,\nu)g_\nu\right)^{-1} + \Delta_\nu - \varepsilon_{\mathbf k}\right]^{-1} .
\tag{15.16}
$$

Three facts make the scheme useful:

1. With $\tilde\Sigma = 0$, Eq. (15.16) is DMFT. The condition that the local dual propagator vanishes, $\sum_{\mathbf k}\tilde G_0(\mathbf k,\nu) = 0$, is exactly the DMFT self-consistency (Problem 15.5). Dual fermions are therefore a systematic expansion *around* DMFT.
2. The expansion parameter is not $U$ but the dual vertex times dual propagators, which is small both at weak coupling (vertex $\sim U$) and at strong coupling (dual propagators small because $G^{\rm DMFT}\approx g$).
3. Second-order dual diagrams and dual ladder sums give momentum-dependent self-energies and long-range spin fluctuations. Usually $\Delta_\nu$ is re-adjusted so that the local part of the *dual* Green's function vanishes order by order.

### 15.3.3 The dynamical vertex approximation

D$\Gamma$A [Toschi, Katanin and Held 2007] is the two-particle analogue of DMFT. DMFT assumes the one-particle irreducible vertex (the self-energy) is local; D$\Gamma$A assumes the two-particle fully irreducible vertex $\Lambda$ of Eq. (15.12) is local, takes it from the DMFT impurity, and builds $F$, and from it $\Sigma(\mathbf k,\nu)$, on the lattice.

* **Parquet D$\Gamma$A** solves the full parquet equations with $\Lambda = \Lambda^{\rm loc}$. This treats all three channels and their mutual feedback, at high numerical cost.
* **Ladder D$\Gamma$A** assumes the channel-irreducible vertices $\Gamma_d$, $\Gamma_m$ are local and sums ladders in the density and magnetic channels as in Eq. (15.11). The self-energy follows from the equation of motion (Schwinger-Dyson equation), schematically

$$
\Sigma(k) = \frac{Un}{2} - U\sum_{k',q}F^{\nu\nu'\omega}_{\uparrow\downarrow,\mathbf q}\,G(k')\,G(k'+q)\,G(k+q),
\tag{15.17}
$$

with $F_{\uparrow\downarrow} = \frac12(F_d - F_m)$ built from the ladders. In 2D the bare ladder diverges at the DMFT Néel temperature; a "Moriya-$\lambda$" correction of the magnetic ladder denominator, fixed by a sum rule on the local susceptibility, removes the spurious transition and restores the Mermin-Wagner behaviour.

### 15.3.4 TRILEX

TRILEX [Ayral and Parcollet 2015] assumes instead that the three-leg (fermion-boson) vertex $\Lambda(\nu,\omega)$ is local. With bosonic propagators $W$ in the relevant channels, schematically (channel and spin factors omitted)

$$
\Sigma(\mathbf k,\nu) = -\sum_{\mathbf q,\omega}G(\mathbf k+\mathbf q,\nu+\omega)\,W(\mathbf q,\omega)\,\Lambda(\nu,\omega),\qquad
P(\mathbf q,\omega) = \sum_{\mathbf k,\nu}G(\mathbf k,\nu)\,G(\mathbf k+\mathbf q,\nu+\omega)\,\Lambda(\nu,\omega),
\tag{15.18}
$$

with $\Lambda$ computed in an impurity model with a retarded interaction. With $\Lambda = 1$ this is GW in each channel (Section 15.5); with local $G$ and $W$ it reduces to an EDMFT-like scheme. TRILEX is cheaper than D$\Gamma$A (one fermionic and one bosonic frequency instead of two fermionic and one bosonic) and naturally includes long-range spin and charge fluctuations.

### 15.3.5 What is local in each method

The hierarchy is cleanest stated as "which object is assumed to be local": DMFT — $\Sigma$; EDMFT — $\Sigma$ and $P$; TRILEX — the three-leg vertex; ladder D$\Gamma$A — the channel-irreducible four-leg vertex; parquet D$\Gamma$A — the fully irreducible four-leg vertex; dual fermions — none exactly, but the series is built from local impurity vertices. Each step up costs one more frequency index and adds a class of non-local diagrams.

---

## 15.4 Non-local Coulomb interaction: extended DMFT

The extended Hubbard model adds an inter-site density interaction:

$$
H = \sum_{ij\sigma}t_{ij}c^\dagger_{i\sigma}c_{j\sigma} + U\sum_i n_{i\uparrow}n_{i\downarrow} + \frac12\sum_{i\neq j}V_{ij}n_in_j,\qquad v_{\mathbf q} = U + V_{\mathbf q} .
\tag{15.19}
$$

EDMFT [Sengupta and Georges 1995; Si and Smith 1996] treats the fluctuations generated by $V_{ij}$ on the same footing as the hopping: in a large-$d$ scaling where $V_{ij}$ contributes at the same order as $t_{ij}$, the local physics is an impurity with a retarded density-density interaction,

$$
S_{imp} = -\int_0^\beta\!\!d\tau d\tau'\sum_\sigma\bar c_\sigma(\tau)\mathcal G_0^{-1}(\tau-\tau')c_\sigma(\tau') + \frac12\int_0^\beta\!\!d\tau d\tau'\,n(\tau)\,\mathcal U(\tau-\tau')\,n(\tau') .
\tag{15.20}
$$

The lattice quantities are a Green's function with local $\Sigma$ and a screened interaction with local polarisation $P$:

$$
G(\mathbf k,i\nu_n) = \frac{1}{i\nu_n + \mu - \varepsilon_{\mathbf k} - \Sigma(i\nu_n)},\qquad
W(\mathbf q,i\omega_m) = \frac{v_{\mathbf q}}{1 - v_{\mathbf q}P(i\omega_m)} .
\tag{15.21}
$$

From the impurity, $\Sigma = \mathcal G_0^{-1} - G_{imp}^{-1}$ and $P = \mathcal U^{-1} - W_{imp}^{-1}$, with $W_{imp} = \mathcal U - \mathcal U\chi_{imp}\mathcal U$ and $\chi_{imp}(\tau) = \langle n(\tau)n(0)\rangle - \langle n\rangle^2$. The two self-consistency conditions are

$$
\sum_{\mathbf k}G(\mathbf k) = G_{imp},\qquad \sum_{\mathbf q}W(\mathbf q) = W_{imp},
\qquad\text{updates: }\ \mathcal G_0^{-1} = G_{loc}^{-1} + \Sigma,\quad \mathcal U^{-1} = W_{loc}^{-1} + P.
\tag{15.22}
$$

Physics: $\mathcal U(i\omega_m)$ interpolates between the bare $U$ at high frequency and a screened value at low frequency. A retarded interaction of this form is also what phonons produce (Problem 15.7), and the same impurity solvers (CT-HYB with retarded interactions) handle both. EDMFT describes the transition to inter-site charge order driven by $V$ and the reduction of the effective $U$ by non-local screening. The spin version, with $J_{ij}\mathbf S_i\cdot\mathbf S_j$ in place of $V_{ij}n_in_j$, gave the "local quantum criticality" scenario for Kondo lattices [Si, Rabello, Ingersent and Smith 2001], discussed in Chapter [27](ch27-heavy-fermions.md).

Limitations: $P$ is local, so the screened interaction has the momentum dependence of $v_{\mathbf q}$ only through Eq. (15.21), and plasmons come out with an RPA-like dispersion built on a local polarisation. Combining EDMFT with GW cures this.

---

## 15.5 GW, GW+DMFT and QSGW+DMFT

### 15.5.1 GW in one paragraph

Hedin's equations close the many-body problem in terms of $G$, $W$, $P$, $\Sigma$ and a three-leg vertex $\Lambda$. Setting $\Lambda = 1$ gives the GW approximation:

$$
P(\mathbf q,i\omega_m) = \frac{2}{\beta N}\sum_{\mathbf k,n}G(\mathbf k,i\nu_n)\,G(\mathbf k+\mathbf q,i\nu_n+i\omega_m),\qquad
W = \frac{v}{1 - vP},\qquad
\Sigma(\mathbf k,i\nu_n) = -\frac{1}{\beta N}\sum_{\mathbf q,m}G(\mathbf k+\mathbf q,i\nu_n+i\omega_m)\,W(\mathbf q,i\omega_m) .
\tag{15.23}
$$

The factor 2 is the spin sum; with these signs $P<0$ in the static limit and $W$ is screened. GW is the standard first-principles method for band gaps of semiconductors and for plasmon satellites. It is exact to first order in $W$, describes long-range screening well, but misses the strong local correlations that produce Hubbard bands and Mott insulators.

### 15.5.2 GW+DMFT

GW+DMFT [Biermann, Aryasetiawan and Georges 2003; see also Sun and Kotliar 2002] combines non-local GW with local EDMFT on a set of correlated orbitals:

$$
\Sigma(\mathbf k,i\nu_n) = \Sigma_{GW}(\mathbf k,i\nu_n) - \Sigma_{GW}^{\rm loc}(i\nu_n) + \Sigma_{imp}(i\nu_n),\qquad
P(\mathbf q,i\omega_m) = P_{GW}(\mathbf q,i\omega_m) - P_{GW}^{\rm loc}(i\omega_m) + P_{imp}(i\omega_m) .
\tag{15.24}
$$

Here "loc" means the local (on-site, correlated-orbital) projection of the GW diagrams evaluated with the local $G$ and $W$, and $\Sigma_{imp}$, $P_{imp}$ come from an EDMFT impurity problem with $\mathcal G_0$ and $\mathcal U$ fixed by Eq. (15.22). The structure has a decisive advantage over DFT+DMFT: the **double counting is defined diagrammatically** — the local GW diagrams are subtracted because the impurity already contains them — instead of being an *ad hoc* correction to a DFT exchange-correlation potential. In practice, fully self-consistent GW+DMFT for real materials is demanding; common simplifications are one-shot GW for the non-local part, a static or frequency-dependent $U$ from constrained RPA (Chapter [16](ch16-ab-initio-downfolding.md)), and self-consistency only in the local part.

### 15.5.3 QSGW and QSGW+DMFT

Quasiparticle self-consistent GW [van Schilfgaarde, Kotani and Faleev 2006] chooses the best static, Hermitian one-body Hamiltonian $H_0$ for a GW calculation by requiring self-consistency in the form

$$
V^{\rm xc} = \frac12\sum_{ij}|\psi_i\rangle\,\mathrm{Re}\left[\Sigma_{ij}(\varepsilon_i) + \Sigma_{ij}(\varepsilon_j)\right]\langle\psi_j| ,
\tag{15.25}
$$

where $\psi_i$, $\varepsilon_i$ are eigenstates of $H_0$ and $\mathrm{Re}$ denotes the Hermitian part. The result does not depend on a DFT starting point and gives better band widths and gaps than one-shot GW on DFT. QSGW+DMFT [Choi, Kutepov, Haule, van Schilfgaarde and Kotliar 2016] uses the QSGW band structure as the one-body part, projects onto correlated orbitals, and solves DMFT with a double counting taken as the local part of the GW self-energy. It removes the main DFT-dependent ambiguities of DFT+DMFT, while the non-local self-energy stays at the QSGW level.

**When does it matter?** Whenever non-local exchange and screening change the one-body bands appreciably (band widths of $sp$ states, charge-transfer energies, gaps of $d^0$ or $d^{10}$ compounds) or when $U$ is strongly frequency dependent. For a moderately correlated $t_{2g}^1$ perovskite such as SrVO$_3$, the standard test case for these methods, the local DMFT physics dominates the low-energy quasiparticle renormalisation, while the non-local and dynamical-screening terms change bandwidths and high-energy satellites; this is why SrVO$_3$ has been used to compare DFT+DMFT, GW+DMFT and QSGW+DMFT.

---

## 15.6 What cluster methods have established for the 2D Hubbard model

The square-lattice Hubbard model is the testing ground for all methods of this chapter. Collaborative benchmarks [LeBlanc *et al.* 2015] compared many algorithms on the same parameters. The following points are robust across methods and groups. Treat anything more specific as a research question and read the current literature.

1. **$d$-wave pairing correlations.** Cluster DMFT and DCA on clusters with at least $2\times2$ sites find, for intermediate coupling and hole doping up to roughly $0.2$, a $d_{x^2-y^2}$ superconducting solution below a temperature that is dome-shaped as a function of doping. A systematic DCA study with clusters up to $26$ sites [Maier, Jarrell, Schulthess, Kent and White 2005] found that the $d$-wave transition temperature stays finite as the cluster grows, and analyses of the pairing vertex attribute the pairing mainly to spin fluctuations.
2. **Momentum-selective pseudogap.** At low hole doping and intermediate-to-strong coupling, cluster methods find a suppression of low-energy spectral weight near the antinodes $(\pi,0)$ while nodal quasiparticles near $(\pi/2,\pi/2)$ survive [Gull, Ferrero, Parcollet, Georges and Millis 2010]. At weak to intermediate coupling, a multi-method comparison traced the pseudogap at half filling to the growth of the antiferromagnetic correlation length [Schäfer *et al.* 2021].
3. **Mott transition.** Short-range singlet correlations stabilise the insulator: in cluster DMFT the paramagnetic Mott transition at half filling occurs at a smaller $U$ than in single-site DMFT, and its character (single-site: Brinkman-Rice-like quasiparticle collapse; cluster: momentum-selective, with singlet formation) changes.
4. **Ground-state competition.** The ground state of the doped model at strong coupling is a close competition between $d$-wave superconductivity and stripe (charge and spin density wave) orders. DMRG, AFQMC and embedding methods found stripes in the underdoped regime of the pure model [Zheng *et al.* 2017], and calculations with $t' = 0$ have reported that the ground state there is not superconducting, with next-nearest-neighbour hopping $t'$ playing a decisive role [Qin *et al.* 2020; review: Qin, Schäfer, Andergassen, Corboz and Gull 2022]. Small-cluster DMFT cannot accommodate long-period stripes, so a small-cluster $d$-wave solution does not settle the ground state.

The lesson for method choice: cluster DMFT is reliable for short-range physics and finite-temperature, momentum-resolved spectra; questions about ground-state orders with long periods need methods that handle long distances (DMRG on cylinders, AFQMC, or diagrammatic extensions).

---

## 15.7 Kagome and flat bands beyond single-site DMFT

For the kagome lattice in the scslib convention ($t>0$, flat band at $+2t$), the lower van Hove energy $-2t$ is reached at filling $n = 1/2$ electrons per site, the Dirac point $-t$ at $n = 2/3$, the upper van Hove energy $0$ at $n = 5/6$, and the flat band starts filling at $n = 4/3$. Single-site DMFT (Chapter [14](ch14-dmft.md)) sees only the DOS. Three features of kagome physics are invisible to it:

* **Sublattice interference.** The van Hove states at the M points are concentrated on one sublattice ("p-type") or mixed ("m-type"). Interactions between van Hove electrons on neighbouring sites are then suppressed or enhanced in a way that depends on which sublattice they live on. A local $\Sigma$ applied equally to all three sublattices cannot distinguish the cases. The smallest cluster that can is the three-site unit cell (a triangle), and the natural approach is a $3\times3$ CDMFT self-energy $\hat\Sigma_{ab}$ with $a,b$ sublattice indices.
* **Compact localised states.** The flat band is built from states localised on hexagons with alternating signs. Correlations among them (flat-band ferromagnetism, Wigner-crystal-like order at fractional fillings) need at least a hexagon cluster or a method with momentum-dependent vertices.
* **Charge bond order.** The $2\times2$ charge order of AV$_3$Sb$_5$ is driven by non-local interactions and van Hove nesting. This is a $\mathbf q\neq0$ instability; the natural tools are RPA and fRG at weak coupling (Chapter [17](ch17-rpa-instabilities.md)) and, at stronger coupling, EDMFT/GW+EDMFT with $V_{ij}$ or ladder D$\Gamma$A.

A methodological warning specific to kagome: a three-site cluster made of one "up" triangle treats the up-triangle bonds inside the cluster and the down-triangle bonds through the bath. This breaks the up-down (inversion) symmetry of the lattice, as if the lattice were "breathing". Results must be checked by symmetrising (for instance averaging the two tilings) or by DCA, which keeps translation symmetry. This is part of the research project.

---

## 15.8 Choosing a method

| Question | First choice | Why |
|---|---|---|
| Momentum-resolved spectra, pseudogap, $T>0$ | DCA or CDMFT with CT-QMC | controlled at short range |
| $d$-wave pairing tendencies | DCA/CDMFT ($N_c\ge4$), pairing vertex analysis | need bond order parameter |
| Long-wavelength spin fluctuations, Mermin-Wagner | ladder D$\Gamma$A, dual fermions, TRILEX | non-local ladders |
| Non-local Coulomb, charge order | EDMFT, GW+EDMFT | retarded $\mathcal U$, screening |
| Real material, band structure matters | QSGW+DMFT or GW+DMFT | controlled double counting |
| 1D chains, ladders | DMRG (Chapter [12](ch12-dmrg-tensor-networks.md)) | cluster DMFT converges slowly in 1D |

---

## 15.9 Worked examples

### Worked example 15.1 — The CDMFT lattice Green's function for the two-site chain

**Task.** Derive the $2\times2$ lattice Green's function used in the lab and check it at $U = 0$.

**Step 1.** With $\zeta\equiv i\nu_n + \mu$ and Eq. (15.8), the matrix to invert at reduced momentum $K$ is

$$
\hat M(K) = \zeta\hat1 - \hat t(K) - \hat\Sigma_c = \begin{pmatrix}a & b_K\\ c_K & a\end{pmatrix},\quad a = \zeta - \Sigma_{00},\ b_K = t(1 + e^{-2iK}) - \Sigma_{01},\ c_K = t(1 + e^{2iK}) - \Sigma_{01}.
$$

**Step 2.** The inverse of a $2\times2$ matrix gives

$$
G_{00}(K) = \frac{a}{a^2 - b_Kc_K},\qquad G_{01}(K) = \frac{-b_K}{a^2 - b_Kc_K},\qquad G_{10}(K) = \frac{-c_K}{a^2 - b_Kc_K}.
$$

**Step 3.** Average over $K\in[-\pi/2,\pi/2)$. Under $K\to-K$, $b_K\leftrightarrow c_K$ while $a^2 - b_Kc_K$ is invariant, so the averages of $G_{01}$ and $G_{10}$ coincide (the lab asserts this to $10^{-10}$).

**Step 4.** Check at $U = 0$: $b_Kc_K = t^2|1 + e^{2iK}|^2 = 4t^2\cos^2K$, so $G_{00} = \overline{\zeta/(\zeta^2 - 4t^2\cos^2K)} = \overline{\tfrac12[(\zeta - 2t\cos K)^{-1} + (\zeta + 2t\cos K)^{-1}]}$. The two terms are the chain dispersion $\mp2t\cos k$ folded into the reduced zone, so $G_{00}$ is the local Green's function of the chain. ✓

**Step 5.** The bath update uses $\Delta_+ = \zeta + t - \Sigma_+ - (G_{00} + G_{01})^{-1}$ from Eq. (15.9); the $-$ channel follows by particle-hole symmetry.

### Worked example 15.2 — Reading the double occupancy from spin correlations

**Task.** At strong coupling, relate the double occupancy of the half-filled chain to the nearest-neighbour spin correlation, and use the relation to interpret the lab's $U = 8t$ numbers.

**Step 1.** At $U\gg t$, second-order perturbation theory gives the Heisenberg model $H_{\rm eff} = J\sum_{\langle ij\rangle}(\mathbf S_i\cdot\mathbf S_j - \tfrac14)$ with $J = 4t^2/U$ (Chapter [6](ch06-hubbard-model.md)).

**Step 2.** The chain has one bond per site, so $E/N = J(\langle\mathbf S_i\cdot\mathbf S_{i+1}\rangle - \tfrac14)$.

**Step 3.** Hellmann-Feynman: $d = \partial(E/N)/\partial U$. At leading order $\langle\mathbf S\cdot\mathbf S\rangle$ does not depend on $U$, and $\partial J/\partial U = -J/U$, so

$$
d\simeq\frac{4t^2}{U^2}\left(\frac14 - \langle\mathbf S_i\cdot\mathbf S_{i+1}\rangle\right).
$$

**Step 4.** Three cases at $U = 8t$ ($4t^2/U^2 = 1/16$):

* Uncorrelated spins (the paramagnetic DMFT insulator): $\langle\mathbf S\cdot\mathbf S\rangle = 0$, $d\simeq1/64 = 0.0156$. The lab's DMFT gives $0.0180$.
* Exact Heisenberg chain: $\langle\mathbf S\cdot\mathbf S\rangle = \tfrac14 - \ln2$, $d\simeq\ln 2/16 = 0.0433$. The exact Lieb-Wu value at $U = 8t$ is $0.0366$; the difference is the next order in $t/U$.
* CDMFT: the intra-cluster bond has $\langle\mathbf S_0\cdot\mathbf S_1\rangle = -0.6836$, much more singlet-like than the exact $-0.4431$. If the inter-cluster bond carried no spin correlation (an assumption, not something the lab measures), the bond average would be $-0.342$ and $d\simeq0.037$, close to the CDMFT value $0.0350$.

**Lesson.** DMFT misses the double occupancy at strong coupling because it has no inter-site singlets. The two-site cluster gets $d$ nearly right by putting an over-strong singlet on half the bonds and little on the others, which is a valence-bond-solid caricature of the critical Heisenberg chain. Local observables can be accurate even when the correlation pattern is not.

---

## Lab 15 — Two-site cellular DMFT versus single-site DMFT for the Hubbard chain

**Script:** `code/labs/ch15_beyond_dmft.py` (runtime about $20$ s on one core). **Figure:** `docs/figures/ch15/cdmft_vs_dmft_1d.png`.

**Why the chain.** In 1D, non-local correlations are strongest and DMFT is at its worst, and the Bethe ansatz [Lieb and Wu 1968] gives the exact ground-state energy

$$
\frac{E}{N} = -4t\int_0^\infty dx\,\frac{J_0(x)J_1(x)}{x\left[1 + e^{xU/2t}\right]},\qquad d = \frac{\partial(E/N)}{\partial U},
\tag{15.26}
$$

so every approximation can be graded. The half-filled chain is a Mott insulator for any $U>0$.

**What the script does.**

**A. Exact benchmark.** Evaluates Eq. (15.26) by adaptive quadrature and $d$ by a centred difference. Checks: $E(0) = -4t/\pi$, and $E(U = 20t) = -0.13730t$ within $3\%$ of the Heisenberg limit $-4\ln2\,t^2/U = -0.13863t$.

**B. ED engine.** A vectorised finite-temperature ED for six sites (twelve spin-orbitals), with cached sparse creation operators per $(N_\uparrow,N_\downarrow)$ sector and Lehmann sums restricted to thermally relevant states. Checks: at $U = 0$ the Green's function of an arbitrary orbital equals the one-body resolvent to $10^{-10}$; an isolated two-site molecule at $U = 20t$ has $\langle\mathbf S_0\cdot\mathbf S_1\rangle = -0.7426$, close to the singlet value $-3/4$.

**C. DMFT versus CDMFT at $\beta = 40/t$.** Both calculations use the same Hilbert space: single-site DMFT has the impurity plus five bath sites (particle-hole symmetric levels $0,\pm\varepsilon_1,\pm\varepsilon_2$); CDMFT has two cluster sites plus two bath sites in each of the bonding and antibonding channels, the antibonding bath being the particle-hole mirror of the bonding one. The bath is fitted to the self-consistent hybridisation on the first Matsubara frequencies (up to $\omega_n\approx10t$) with weight $1/\omega_n$. The printed output:

```text
check passed: Lieb-Wu E(U=0) = -4t/pi; E(U=20) = -0.13730 vs -4 ln2/U = -0.13863
check passed: ED engine (U = 0 resolvent; two-site molecule singlet S0.S1 = -0.7426)

Half-filled Hubbard chain, beta = 40/t (T = 0.025 t), 6-site Hilbert space
   U    d_exact   d_DMFT   d_CDMFT   S0.S1_CDMFT   ImS00(iw0)  ReS01(iw0)  iterations  fit cost (DMFT, CDMFT)
  1.0   0.2154    0.2235   0.2158     -0.2223       -0.0024     -0.0198     9, 10     (8.3e-04, 6.7e-01)
  2.0   0.1755    0.1969   0.1822     -0.2893       -0.0094     -0.0994     6, 11     (1.4e-03, 2.0e-01)
  4.0   0.1002    0.1431   0.1053     -0.5190       -0.0373     -0.8313     9, 14     (4.2e-03, 4.3e-03)
  6.0   0.0582    0.0877   0.0575     -0.6361       -0.0808     -2.4573    14, 12     (3.1e-03, 4.3e-04)
  8.0   0.0366    0.0180   0.0350     -0.6836       -0.1413     -4.7932    30, 10     (9.8e-06, 7.1e-05)
mean |d - d_exact|:  DMFT 0.0241,  CDMFT 0.0029
check passed: CDMFT is closer to the exact d(U) than single-site DMFT
check passed: d(U) decreases monotonically; S0.S1 < -0.3 at U = 8t (Heisenberg chain value -ln2 + 1/4 = -0.4431)
```

![Left: double occupancy of the half-filled Hubbard chain from the Bethe ansatz, single-site DMFT and two-site CDMFT. Right: imaginary part of the local self-energy (DMFT and CDMFT) and the real part of the inter-site CDMFT self-energy on the Matsubara axis.](../figures/ch15/cdmft_vs_dmft_1d.png)

**Reading the results.**

1. **Double occupancy.** The mean absolute error falls from $0.0241$ (DMFT) to $0.0029$ (CDMFT), an eightfold improvement with the *same* number of ED orbitals. DMFT overestimates $d$ at $U = 2$-$6t$ because its paramagnetic metal has no singlet correlations, which in the exact solution suppress charge fluctuations, and underestimates it at $U = 8t$, where it has become a Mott insulator of uncorrelated moments (Worked example 15.2).
2. **The non-local self-energy carries the physics.** At $U = 8t$ the local CDMFT self-energy is small, $\mathrm{Im}\Sigma_{00}(i\omega_0) = -0.14t$, while the inter-site part is large and almost real, $\mathrm{Re}\Sigma_{01}(i\omega_0) = -4.79t$. In the bonding/antibonding basis this means $\Sigma_\pm\approx\pm\Sigma_{01}$: the self-energy pushes the bonding level down and the antibonding level up, opening the gap. For an isolated Hubbard dimer, Problem 15.3 gives $\Sigma_{01}(0) = -U^2/12t = -5.33t$ at $U = 8t$, close to the embedded value. In DMFT the same gap needs a divergent local $\mathrm{Im}\Sigma$ (dots in the right panel, off scale at small $\omega_n$).
3. **Spin correlations.** $\langle\mathbf S_0\cdot\mathbf S_1\rangle$ grows from $-0.22$ at $U = t$ to $-0.68$ at $U = 8t$, overshooting the Heisenberg chain's $-0.4431$: a two-site cluster favours a dimer singlet.
4. **Caveats visible in the output.** (i) The CDMFT bath fit is poor at $U\le2t$ (costs $0.67$ and $0.20$): two bath levels per channel cannot represent the hybridisation of the half-filled chain's bonding channel when it is dominated by the band structure. The double occupancy is still accurate there because at weak coupling it is fixed mostly by the cluster's own hopping. (ii) The lab runs at $T = 0.025t$ while Eq. (15.26) is a $T = 0$ result; the thermal correction to $d$ is small at this temperature (it is quadratic in $T$ in a metal, and $T\ll J = 0.5t$ at $U = 8t$), but it is not zero. (iii) Convergence is reached in $6$-$30$ iterations with mixing $0.6$; DMFT at $U = 8t$ needs the most because it passes through the metal-insulator crossover.

**Try it yourself.** (a) Change `beta` to $20$ and $80$ and check how $d$ moves. (b) Measure $\langle\mathbf S_0\cdot\mathbf S_1\rangle$ also in DMFT by building the lattice $G_{01}$ — what is the analogue? (c) Periodise $\Sigma_c$ with Eq. (15.5) and with the cumulant, and plot $A(k,\omega\approx0)$ at $U = 8t$ using a Padé continuation; compare with Problem 15.4.

---

## Quiz

**Q1 (single answer).** Which of the following *cannot* occur in single-site paramagnetic or superconducting DMFT of the one-band Hubbard model?

- **A.** A first-order Mott transition
- **B.** Hubbard bands with a quasiparticle peak in between
- **C.** A $d_{x^2-y^2}$ superconducting state
- **D.** Quasiparticle renormalisation $Z<1$

??? success "Answer and line-by-line reasoning"
    **C.**

    1. A, B, D are the core results of Chapter 14.
    2. A $d$-wave gap changes sign between $\hat x$ and $\hat y$ bonds, so the anomalous self-energy must be non-local.
    3. Single-site DMFT has only a local anomalous self-energy, which is $s$-wave.

**Q2 (multiple answers).** Which statements about CDMFT and DCA are correct?

- **A.** CDMFT breaks the lattice translation symmetry down to the superlattice; DCA does not.
- **B.** DCA's self-energy is piecewise constant in $\mathbf k$.
- **C.** The CDMFT cluster impurity has periodic boundary conditions.
- **D.** For $N_c = 1$ both reduce to single-site DMFT.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: CDMFT's $\hat\Sigma_c$ is a real-space matrix on a tile; DCA works with cluster momenta and keeps translation invariance.
    2. B: Eq. (15.6).
    3. C is false: CDMFT clusters have open boundaries, connected to the bath; DCA clusters have periodic boundaries.
    4. D: with one site, Eqs. (15.3) and (15.7) both become the DMFT self-consistency.

**Q3 (single answer).** In the lab, CDMFT gives $\langle\mathbf S_0\cdot\mathbf S_1\rangle = -0.6836$ at $U = 8t$, more negative than the Heisenberg chain value $-0.4431$, yet its double occupancy ($0.0350$) is close to the exact one ($0.0366$). The best explanation:

- **A.** The Bethe-ansatz value is wrong at finite temperature.
- **B.** The cluster puts an over-strong singlet on the intra-cluster bond and weak correlations across clusters; the bond-averaged correlation, which controls $d$, comes out reasonable.
- **C.** Double occupancy does not depend on spin correlations.
- **D.** The bath fit is poor at $U = 8t$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Worked example 15.2: $d\simeq(4t^2/U^2)(\tfrac14 - \overline{\langle\mathbf S\cdot\mathbf S\rangle})$ with the bond average.
    2. A dimerised pattern (one strong, one weak bond) can give a similar average to the uniform critical chain.
    3. A: thermal corrections at $T = 0.025t\ll J$ are small. C contradicts the formula. D: the fit cost at $U = 8t$ is $7\times10^{-5}$, the best in the table.

**Q4 (multiple answers).** In the dual-fermion method:

- **A.** Setting the dual self-energy to zero reproduces DMFT.
- **B.** The bare dual propagator is $G^{\rm DMFT}(\mathbf k,\nu) - g_\nu$.
- **C.** The expansion parameter is the bare $U$.
- **D.** The dual interactions are the impurity's full vertices.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: Eq. (15.16) with $\tilde\Sigma = 0$.
    2. B: Eq. (15.15).
    3. C is false: the series is in dual vertices times dual propagators, which is small also at strong coupling.
    4. D: integrating out the original fermions site by site generates the impurity's reducible vertices.

**Q5 (single answer).** Parquet D$\Gamma$A assumes locality of:

- **A.** The self-energy
- **B.** The full two-particle vertex $F$
- **C.** The fully two-particle-irreducible vertex $\Lambda$
- **D.** The polarisation

??? success "Answer and line-by-line reasoning"
    **C.**

    1. D$\Gamma$A lifts DMFT's locality from one-particle to two-particle irreducibility.
    2. $F$ (B) contains ladders that become long-ranged near instabilities, so it cannot be local.
    3. A is DMFT; D is part of EDMFT.

**Q6 (single answer).** In DMFT the lattice spin susceptibility $\chi(\mathbf q,\omega)$ is obtained from:

- **A.** The impurity susceptibility alone
- **B.** A Bethe-Salpeter equation with the lattice bubble and the local irreducible vertex of the impurity
- **C.** The RPA with the bare $U$
- **D.** The Fourier transform of $G(\mathbf k)$ only

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (15.13): $\chi_q = [\chi_{0,q}^{-1} - \Gamma^{\rm loc}]^{-1}$.
    2. A has no $\mathbf q$ dependence; C replaces the frequency-dependent $\Gamma^{\rm loc}$ by $U$, which is only the weak-coupling limit; D ignores vertex corrections.

**Q7 (multiple answers).** Concerning antiferromagnetism in the 2D Hubbard model:

- **A.** Single-site DMFT gives a finite Néel temperature.
- **B.** The Mermin-Wagner theorem forbids a finite Néel temperature.
- **C.** A Moriya-$\lambda$-corrected ladder D$\Gamma$A is designed to remove the spurious DMFT transition.
- **D.** Cluster DMFT with a $2\times2$ cluster gives the exact Néel temperature.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: the local-vertex ladder diverges at finite $T$ (Problem 15.6).
    2. B: continuous spin symmetry in 2D at $T>0$.
    3. C: the $\lambda$ correction modifies the magnetic ladder so that a sum rule holds, which suppresses the divergence.
    4. D is false: small clusters are still mean-field beyond the cluster size.

**Q8 (single answer).** In EDMFT the retarded interaction $\mathcal U(i\omega_m)$:

- **A.** Equals $U + V$ at all frequencies
- **B.** Tends to the bare $U$ at high frequency and is reduced at low frequency by screening from non-local charge fluctuations
- **C.** Is always larger at low frequency
- **D.** Is unrelated to $W_{loc}$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. At high frequency nothing can screen, so $\mathcal U\to U$.
    2. At low frequency the bath of non-local charge fluctuations screens the on-site interaction.
    3. D is false: $\mathcal U^{-1} = W_{loc}^{-1} + P$, Eq. (15.22).

**Q9 (single answer).** The double counting in GW+DMFT is:

- **A.** The Hartree energy of the correlated orbitals
- **B.** The local projection of the GW self-energy and polarisation, subtracted because the impurity already contains those diagrams
- **C.** The fully localised limit formula of DFT+U
- **D.** Zero

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (15.24): $\Sigma_{GW}^{\rm loc}$ and $P_{GW}^{\rm loc}$ are subtracted.
    2. The impurity (EDMFT) contains all local diagrams, including the local GW ones.
    3. A and C are DFT+DMFT prescriptions.

**Q10 (single answer).** What distinguishes QSGW from one-shot GW on top of DFT?

- **A.** QSGW includes vertex corrections.
- **B.** QSGW determines the one-body Hamiltonian self-consistently from the static Hermitian part of the GW self-energy, so the result does not depend on the DFT starting point.
- **C.** QSGW is a cluster method.
- **D.** QSGW uses the bare Coulomb interaction without screening.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (15.25) defines the quasiparticle potential.
    2. A: QSGW is still GW ($\Lambda = 1$). C and D are false.

**Q11 (multiple answers).** Which statements about the 2D Hubbard model are well established by cluster and related methods?

- **A.** Cluster DMFT/DCA find $d$-wave superconducting solutions at intermediate coupling and moderate hole doping.
- **B.** Cluster methods find a pseudogap that suppresses antinodal spectral weight before nodal weight.
- **C.** A $2\times2$ CDMFT calculation settles whether the ground state is striped or superconducting.
- **D.** Stripe order competes closely with $d$-wave superconductivity in the ground state at strong coupling.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A, B: Section 15.6, points 1 and 2.
    2. C is false: long-period stripes do not fit in a $2\times2$ cluster.
    3. D: Section 15.6, point 4.

---

## Practice problems

### Problem 15.1 — Periodising the two-site cluster self-energy  (difficulty: ★☆☆)

Use Eq. (15.5) for the two-site chain cluster ($\mathbf r_0 = 0$, $\mathbf r_1 = 1$) with $\Sigma_{00} = \Sigma_{11}$, $\Sigma_{01} = \Sigma_{10}$ to obtain $\Sigma(k)$. Check $k = 0$ and $k = \pi$.

??? success "Solution (line by line)"
    **Step 1.** $\Sigma(k) = \frac12[\Sigma_{00} + \Sigma_{11} + \Sigma_{01}e^{-ik(0-1)} + \Sigma_{10}e^{-ik(1-0)}]$.

    **Step 2.** $= \frac12[2\Sigma_{00} + \Sigma_{01}(e^{ik} + e^{-ik})] = \Sigma_{00} + \Sigma_{01}\cos k$.

    $$
    \boxed{\Sigma(k) = \Sigma_{00} + \Sigma_{01}\cos k}
    $$

    **Step 3.** $k = 0$: $\Sigma_{00} + \Sigma_{01} = \Sigma_+$ (bonding). $k = \pi$: $\Sigma_{00} - \Sigma_{01} = \Sigma_-$ (antibonding).

    **Sanity check.** The bonding orbital $(c_0 + c_1)/\sqrt2$ is the $k = 0$ combination and the antibonding one is $k = \pi$, so the periodised self-energy interpolates between the two cluster eigenvalues. ✓ At the Fermi points $k_F = \pm\pi/2$ only $\Sigma_{00}$ survives, which matters in Problem 15.4.

### Problem 15.2 — DCA coarse-graining for $N_c = 2$ in 1D  (difficulty: ★☆☆)

Divide the chain's Brillouin zone into the patches $|k|<\pi/2$ ($K = 0$) and $|k|>\pi/2$ ($K = \pi$). Compute the coarse-grained dispersion $\bar\varepsilon_K$ and the effective DCA cluster hopping $t_c$ defined by $\bar\varepsilon_K = -2t_c\cos K$. Compare with CDMFT.

??? success "Solution (line by line)"
    **Step 1.** $\bar\varepsilon_0 = \frac{1}{\pi}\int_{-\pi/2}^{\pi/2}(-2t\cos k)\,dk = -\frac{2t}{\pi}[\sin k]_{-\pi/2}^{\pi/2} = -\frac{4t}{\pi}$.

    **Step 2.** By $k\to k+\pi$, $\bar\varepsilon_\pi = +\frac{4t}{\pi}$.

    **Step 3.** $-2t_c\cos0 = -4t/\pi$ gives

    $$
    \boxed{t_c = \frac{2t}{\pi}\approx0.637\,t}
    $$

    **Step 4.** In CDMFT the intra-cluster hopping is the bare $t$ (Eq. 15.8), and the rest of the kinetic energy enters through the bath.

    **Sanity check.** $\bar\varepsilon_0 + \bar\varepsilon_\pi = 0 = \sum_k\varepsilon_k$, as coarse-graining preserves the first moment. The DCA hopping is reduced because averaging $\cos k$ over a patch is smaller than its maximum. ✓

### Problem 15.3 — Self-energy of the Hubbard dimer  (difficulty: ★★☆)

For the isolated two-site Hubbard model with hopping $-t$, at half filling with $\mu = U/2$ and $T = 0$, show that the bonding and antibonding self-energies are

$$
\Sigma_\pm(\omega) = \frac U2 + \frac{U^2}{4(\omega\mp3t)} .
$$

Deduce $\Sigma_{01}(\omega = 0)$ and compare with the lab at $U = 8t$.

??? success "Solution (line by line)"
    **Step 1 (ground state).** Write $H' = H - \frac U2 N$. In the molecular-orbital basis, the two-electron singlet states without net momentum are $|bb\rangle$ (both in the bonding orbital, kinetic energy $-2t$) and $|aa\rangle$ (antibonding, $+2t$). The interaction has $\langle bb|U\sum n_\uparrow n_\downarrow|bb\rangle = \langle aa|\cdots|aa\rangle = \langle bb|\cdots|aa\rangle = U/2$. So in this subspace, with $-U$ from $-\frac U2N$:

    $$
    H' = \begin{pmatrix}-2t - U/2 & U/2\\ U/2 & 2t - U/2\end{pmatrix},\qquad E_0 = -\frac U2 - R,\quad R = \sqrt{4t^2 + U^2/4},
    $$

    with ground state $\alpha|bb\rangle - \beta|aa\rangle$, $\alpha^2 = \frac12(1 + 2t/R)$, $\beta^2 = \frac12(1 - 2t/R)$.

    **Step 2 (Lehmann).** Removing a bonding electron from $\alpha|bb\rangle$ leaves one electron in $b$: energy $-t - U/2$, excitation $\omega = E_0 - E_1 = t - R$, weight $\alpha^2$. Adding a bonding electron to $-\beta|aa\rangle$ gives $b^1a^2$: kinetic $t$, interaction $U$, total $t - U/2$, excitation $\omega = t + R$, weight $\beta^2$.

    **Step 3.** With $x = \omega - t$:

    $$
    G_+(\omega) = \frac{\alpha^2}{x + R} + \frac{\beta^2}{x - R} = \frac{x - R(\alpha^2 - \beta^2)}{x^2 - R^2} = \frac{x - 2t}{x^2 - R^2}.
    $$

    **Step 4.** $G_+^{-1} = \frac{x^2 - R^2}{x - 2t}$. With $x - 2t = \omega - 3t$ and $x^2 - R^2 = (\omega + t)(\omega - 3t) - U^2/4$:

    $$
    G_+^{-1} = \omega + t - \frac{U^2}{4(\omega - 3t)} .
    $$

    **Step 5.** The non-interacting bonding level is $-t$ measured from $\mu$ after removing the Hartree shift, so $G_+^{-1} = \omega + t - \tilde\Sigma_+$ and $\Sigma_+ = U/2 + U^2/[4(\omega - 3t)]$. Particle-hole symmetry gives $\Sigma_-$ with $3t\to-3t$. $\boxed{\Sigma_\pm(\omega) = \tfrac U2 + \tfrac{U^2}{4(\omega\mp3t)}}$

    **Step 6.** $\Sigma_{01} = \frac12(\Sigma_+ - \Sigma_-) = \frac{U^2}{8}\cdot\frac{6t}{\omega^2 - 9t^2}$, so

    $$
    \boxed{\Sigma_{01}(0) = -\frac{U^2}{12t}}
    $$

    which is $-5.33t$ at $U = 8t$. The embedded cluster in the lab gives $\mathrm{Re}\Sigma_{01}(i\omega_0) = -4.79t$: the bath screens the dimer value somewhat.

    **Sanity check.** $\Sigma_{00} - U/2 = \frac{U^2}{8}\frac{2\omega}{\omega^2 - 9t^2}\to\frac{U^2}{4\omega}$ at large $\omega$, the exact tail $U^2n_\sigma(1 - n_\sigma)/\omega$ with $n_\sigma = 1/2$. ✓ The dimer is small enough to check numerically: diagonalising the 16-dimensional Fock space reproduces $\Sigma_+$ to machine precision.

### Problem 15.4 — Periodisation and the Luttinger surface  (difficulty: ★★★)

Use the dimer self-energy of Problem 15.3 (subtract $U/2$, i.e. set $\tilde\Sigma_\pm(0) = \mp U^2/12t$) as the CDMFT self-energy of the half-filled chain. At $\omega = 0$ and $k_F = \pi/2$ compute $G(k_F, 0)$ (a) with $\Sigma$-periodisation and (b) with cumulant periodisation. Which describes a Mott insulator?

??? success "Solution (line by line)"
    **Step 1.** At $\omega = 0$: $\tilde\Sigma_{00}(0) = 0$, $\tilde\Sigma_{01}(0) = -U^2/12t$.

    **Step 2 (a).** Problem 15.1: $\tilde\Sigma(k_F) = \tilde\Sigma_{00} + \tilde\Sigma_{01}\cos(\pi/2) = 0$, and $\varepsilon_{k_F} = 0$. Then $G(k_F,0) = [0 - 0 - 0]^{-1}$ diverges: a pole at $\omega = 0$, i.e. a metallic Fermi surface. This contradicts the insulating cluster.

    **Step 3 (b).** Cumulants in the $\pm$ basis: $M_\pm(0) = [0 - \tilde\Sigma_\pm(0)]^{-1} = \pm12t/U^2$, so $M_{00} = 0$ and $M_{01} = 12t/U^2$.

    **Step 4.** Periodise: $M(k) = M_{00} + M_{01}\cos k = (12t/U^2)\cos k$, so $M(k_F) = 0$.

    **Step 5.** $G(k_F,0) = [M(k_F)^{-1} - \varepsilon_{k_F}]^{-1} = 1/\infty = 0$:

    $$
    \boxed{\text{(a) } G(k_F,0) = \infty\ \text{(spurious pole)},\qquad \text{(b) } G(k_F,0) = 0\ \text{(zero: Luttinger surface)}}
    $$

    **Step 6.** A Mott insulator has zeros of $G(\mathbf k,0)$ where the metal had its Fermi surface. Cumulant periodisation (b) produces them; $\Sigma$-periodisation (a) does not.

    **Sanity check.** Away from $k_F$, $M(k)\neq0$ and $G(k,0) = [U^2/(12t\cos k) + 2t\cos k]^{-1}$ is finite with no pole at $\omega = 0$: no Fermi surface anywhere. ✓

### Problem 15.5 — Lowest-order dual fermions are DMFT  (difficulty: ★★☆)

Show that $G^{\rm DMFT}(\mathbf k,\nu) - g_\nu = -g_\nu\left[g_\nu + (\Delta_\nu - \varepsilon_{\mathbf k})^{-1}\right]^{-1}g_\nu$ and that $\sum_{\mathbf k}\tilde G_0(\mathbf k,\nu) = 0$ is the DMFT self-consistency condition.

??? success "Solution (line by line)"
    **Step 1.** Let $A = \Delta_\nu - \varepsilon_{\mathbf k}$ (scalar for one band). $G^{\rm DMFT} = (g^{-1} + A)^{-1} = g(1 + Ag)^{-1}$.

    **Step 2.** $G^{\rm DMFT} - g = g[(1 + Ag)^{-1} - 1] = -g\frac{Ag}{1 + Ag} = -\frac{g^2}{A^{-1} + g}$.

    $$
    \boxed{\tilde G_0 = -g\,(g + A^{-1})^{-1}g}
    $$

    **Step 3.** $\sum_{\mathbf k}\tilde G_0 = \sum_{\mathbf k}G^{\rm DMFT}(\mathbf k) - g_\nu = G_{loc} - g_\nu$.

    **Step 4.** With $\Sigma_\nu = i\nu + \mu - \Delta_\nu - g_\nu^{-1}$ (impurity Dyson equation), $g^{-1} + \Delta - \varepsilon_{\mathbf k} = i\nu + \mu - \varepsilon_{\mathbf k} - \Sigma$, so $G^{\rm DMFT}$ is the DMFT lattice Green's function. $G_{loc} = g$ is the DMFT self-consistency.

    **Sanity check.** In the atomic limit $\varepsilon_{\mathbf k}\to0$ with $\Delta\to0$, $A\to0$ and $\tilde G_0\to0$: no dual fermions, as there is no non-locality. ✓

### Problem 15.6 — Local vertex and a finite Néel temperature in 2D  (difficulty: ★★☆)

Approximate the static DMFT ladder by $\chi(\mathbf Q) = \chi_0(\mathbf Q)/[1 - \Gamma\chi_0(\mathbf Q)]$ with a constant local vertex $\Gamma>0$, and the bare staggered bubble of the half-filled square lattice by $\chi_0(\mathbf Q, T) = a\ln^2(bt/T)$ with constants $a, b>0$ (perfect nesting plus van Hove). Find $T_N$. Why does this violate the Mermin-Wagner theorem, and what must a better theory change?

??? success "Solution (line by line)"
    **Step 1.** Instability: $\Gamma\chi_0(\mathbf Q,T_N) = 1$.

    **Step 2.** $a\Gamma\ln^2(bt/T_N) = 1\Rightarrow\ln(bt/T_N) = (a\Gamma)^{-1/2}$.

    $$
    \boxed{T_N = bt\,\exp\!\left(-\frac{1}{\sqrt{a\Gamma}}\right) > 0}
    $$

    **Step 3.** The Mermin-Wagner theorem forbids breaking a continuous symmetry at $T>0$ in 2D: long-wavelength spin waves destroy the order. The ladder with a local vertex contains no feedback of the growing fluctuations on themselves; it is mean-field-like.

    **Step 4.** A better theory must let the fluctuations renormalise the denominator: e.g. the Moriya-$\lambda$ correction replaces $1 - \Gamma\chi_0(\mathbf q)$ by $1 - \Gamma\chi_0(\mathbf q) + \lambda$ with $\lambda(T)$ fixed by the local sum rule $\sum_{\mathbf q}\chi(\mathbf q) = \chi_{loc}$, which keeps $\chi(\mathbf Q)$ finite at all $T>0$ in 2D, giving an exponentially large but finite correlation length.

    **Sanity check.** As $\Gamma\to0$, $T_N\to0$ faster than any power: weak coupling gives an exponentially small (but finite) mean-field $T_N$, as in the RPA of Chapter [17](ch17-rpa-instabilities.md). ✓

### Problem 15.7 — A retarded interaction from phonons  (difficulty: ★★☆)

Add to the Hubbard impurity a local Holstein phonon, $H_{ph} = \omega_0b^\dagger b + g\,n\,(b + b^\dagger)$. Integrate out the phonon and show that the impurity acquires the retarded interaction of Eq. (15.20) with

$$
\mathcal U(i\omega_m) = U - \frac{2g^2\omega_0}{\omega_m^2 + \omega_0^2} .
$$

Give the static and high-frequency limits.

??? success "Solution (line by line)"
    **Step 1.** Let $\phi = b + b^\dagger$. Its free propagator is $D_0(\tau) = -\langle T_\tau\phi(\tau)\phi(0)\rangle_0$, with $D_0(i\omega_m) = \frac{2\omega_0}{(i\omega_m)^2 - \omega_0^2} = -\frac{2\omega_0}{\omega_m^2 + \omega_0^2}$.

    **Step 2.** The coupling enters the action as $g\int d\tau\,n(\tau)\phi(\tau)$. For a Gaussian field, $\langle e^{-g\int n\phi}\rangle_0 = \exp\left[\frac{g^2}{2}\int\!\!\int n(\tau)\langle T\phi(\tau)\phi(\tau')\rangle_0n(\tau')\right]$.

    **Step 3.** With $\langle T\phi\phi\rangle_0 = -D_0$, the effective action gains $+\frac12\int\!\!\int n(\tau)\,g^2D_0(\tau - \tau')\,n(\tau')$.

    **Step 4.** Comparing with $\frac12\int\!\!\int n\,\mathcal U\,n$ and adding the instantaneous $U$:

    $$
    \boxed{\mathcal U(i\omega_m) = U + g^2D_0(i\omega_m) = U - \frac{2g^2\omega_0}{\omega_m^2 + \omega_0^2}}
    $$

    **Step 5.** $\omega_m = 0$: $\mathcal U = U - 2g^2/\omega_0$ (the bipolaron binding of the Lang-Firsov transformation). $\omega_m\to\infty$: $\mathcal U\to U$.

    **Sanity check.** Exchanging a boson lowers the effective interaction at low energy and cannot change it at energies far above $\omega_0$; units $g^2/\omega_0$ = energy. ✓

### Problem 15.8 — ED cost of a kagome triangle cluster  (difficulty: ★☆☆)

A three-site kagome cluster with two bath sites per cluster site has $9$ sites, i.e. $18$ spin-orbitals. (a) What is the dimension of the full Fock space and of the largest $(N_\uparrow,N_\downarrow)$ sector? (b) Estimate the memory for one dense double-precision Hamiltonian block of that sector and the time for full diagonalisation at $10^{10}$ flop/s, assuming $\sim\frac{10}{3}D^3$ flops. (c) What should you do instead?

??? success "Solution (line by line)"
    **Step 1 (a).** Fock space $2^{18} = 262144$. Sector dimension $\binom{9}{N_\uparrow}\binom{9}{N_\downarrow}$; largest at $N_\uparrow,N_\downarrow\in\{4,5\}$: $\binom94 = 126$, so $D = 126^2 = 15876$.

    **Step 2 (b).** Memory: $D^2\times8\,\mathrm{B} = 2.5\times10^8\times8 \approx 2.0\,\mathrm{GB}$. Time: $\frac{10}{3}(1.59\times10^4)^3\approx1.3\times10^{13}$ flops, about $1300$ s per sector per iteration.

    $$
    \boxed{D_{max} = 15876,\ \sim2\,\mathrm{GB},\ \sim20\ \mathrm{min\ per\ sector}}
    $$

    **Step 3 (c).** Use a sparse Hamiltonian and Lanczos (for instance `scipy.sparse.linalg.eigsh`) for the lowest states, and the continued-fraction or band-Lanczos method for $G(i\nu_n)$; at low $T$ only a few sectors contribute.

    **Sanity check.** The six-site lab has $\binom63^2 = 400$ as its largest sector, which full diagonalisation handles in milliseconds; going from 6 to 9 sites multiplies $D$ by about 40 and the dense cost by $6\times10^4$. ✓

### Problem 15.9 — When GW+DMFT reduces to DMFT  (difficulty: ★☆☆)

Show that if the GW self-energy and polarisation are momentum independent (as they are for a Hubbard model in $d\to\infty$), Eq. (15.24) reduces to EDMFT, and with $V_{ij} = 0$ to DMFT.

??? success "Solution (line by line)"
    **Step 1.** If $\Sigma_{GW}(\mathbf k,\nu) = \Sigma_{GW}(\nu)$, its local projection is itself: $\Sigma_{GW}^{\rm loc} = \Sigma_{GW}$.

    **Step 2.** Eq. (15.24): $\Sigma = \Sigma_{GW} - \Sigma_{GW} + \Sigma_{imp} = \Sigma_{imp}$; likewise $P = P_{imp}$.

    **Step 3.** With local $\Sigma$ and $P$, Eqs. (15.21)-(15.22) are EDMFT.

    **Step 4.** With $V_{ij} = 0$, $v_{\mathbf q} = U$ and $W_{loc}$ is determined by $U$ and $P$; the impurity sees an instantaneous $U$ only if one does not iterate the bosonic self-consistency. Standard DMFT corresponds to fixing $\mathcal U = U$.

    $$
    \boxed{\Sigma = \Sigma_{imp},\ P = P_{imp}\ \Rightarrow\ \text{EDMFT}\ (\text{DMFT for }\mathcal U\equiv U)}
    $$

    **Sanity check.** The subtraction in Eq. (15.24) is designed so that no local diagram is counted twice; in a purely local theory the GW part must drop out entirely. ✓

---

## Research project — Unit-cell cluster DMFT for the kagome Hubbard model at the van Hove filling

!!! info "At a glance"
    **Question:** How large and how sublattice-dependent is the non-local self-energy of the kagome Hubbard model at the upper van Hove filling, and does it qualitatively change the single-site DMFT picture of quasiparticle renormalisation on the Fermi surface?
    **Test beds:** single-orbital kagome Hubbard model at $n = 5/6$ (upper van Hove energy for $t>0$) and $n = 1/2$ (lower van Hove energy), with and without a nearest-neighbour $V$; the square lattice at its van Hove filling as a control.
    **Methods:** three-site (unit-cell) CDMFT with an ED/Lanczos solver; single-site DMFT from Lab 14 as a reference; second-order perturbation theory with a momentum-dependent self-energy as a weak-coupling check; optionally a DCA or CT-QMC cross-check on a workstation.
    **Compute:** ED-CDMFT with 9-12 sites and Lanczos: laptop to workstation, hours to days per parameter scan. CT-QMC cross-checks: $10^2$-$10^3$ core-hours.
    **Target journals:** Phys. Rev. B for a careful methods-plus-physics study; Phys. Rev. Research if the sublattice-resolved self-energy produces a clear, testable momentum anisotropy of the quasiparticle weight on the Fermi surface.

### Why it matters

Kagome metals such as AV$_3$Sb$_5$ have van Hove singularities near the Fermi level whose wavefunctions live on particular sublattices. Weak-coupling theories (RPA, fRG) show that this sublattice structure strongly affects which orders win, and single-site DMFT is blind to it. A controlled strong-coupling method that keeps the sublattice structure of the self-energy fills the gap between these two descriptions and predicts how the quasiparticle weight should vary around the Fermi surface, which ARPES can measure.

### The open question

Precisely: in unit-cell CDMFT at $U$ of the order of the bandwidth, what is $\hat\Sigma_{ab}(i\omega_n)$ on the triangle, how does the periodised $Z(\mathbf k)$ vary along the Fermi surface at $n = 5/6$ and $n = 1/2$, and does the anisotropy track the sublattice character of the Bloch states? Kagome Hubbard models have been studied with many methods (DMFT, cluster DMFT, fRG, DMRG, QMC); **search arXiv (kagome cluster DMFT, kagome Hubbard van Hove, kagome sublattice interference) before starting**, and position your work against what exists, for instance by focusing on the momentum anisotropy of $Z$ or on the effect of $V$.

### Plan, step by step

1. **Extend the lab's ED engine** to $N_S = 9$ sites with sparse matrices and Lanczos (Problem 15.8). *Checkpoint:* at $U = 0$ reproduce the resolvent check of Lab 15 B to $10^{-10}$.
2. **Unit-cell CDMFT equations.** With the triangle as cluster, $\hat t(\tilde{\mathbf k})$ is the $3\times3$ kagome Bloch matrix and the reduced zone is the full kagome Brillouin zone. Implement Eqs. (15.3)-(15.4) with a $3\times3$ bath fit (two bath sites per sublattice, respecting $C_3$). *Checkpoint:* at $U = 0$ the cluster $\hat G_c$ equals the $\mathbf k$-sum of the bare Bloch Green's function, and the bath fit cost is small.
3. **Single-site reference.** Run Lab 14's ED-DMFT at the same $U$, $n$, $T$. Compare $Z$, the double occupancy and $\mathrm{Im}\Sigma(i\omega_0)$.
4. **Non-local self-energy.** Report $\Sigma_{aa}$ and $\Sigma_{ab}$ versus $U$ at $n = 5/6$ and $n = 1/2$; periodise with both $\Sigma$ and cumulant schemes and plot $Z(\mathbf k)$ along the Fermi surface, colour-coded by sublattice weight.
5. **Symmetry control.** The up-triangle tiling breaks inversion. Repeat with down triangles and average, or compare with a 3-site DCA in which translation symmetry is exact. Quantify the difference.
6. **Weak-coupling check.** At small $U$ compute the second-order self-energy $\Sigma^{(2)}_{ab}(\mathbf k, i\omega_n)$ on a fine $\mathbf k$ mesh and compare its unit-cell-local part with CDMFT.
7. **Add $V$.** With nearest-neighbour $V$ treated at Hartree level on the cluster (or via EDMFT), check how the non-local self-energy and the tendency to charge order change.

### What makes it publishable

A clean, controlled comparison of single-site and unit-cell cluster DMFT on the kagome lattice, with an explicit demonstration (or refutation) that sublattice interference produces a measurable anisotropy of $Z(\mathbf k)$ at the van Hove fillings, including the symmetry control of step 5 and the weak-coupling check of step 6. Figures: $\Sigma_{ab}(i\omega_n)$ panels; $Z(\mathbf k)$ along the Fermi surface; DMFT versus CDMFT tables; dependence on bath size.

### Risks, controls and how to know you are wrong

* *Bath too small.* Two bath sites per cluster site may not represent a van Hove DOS. Control: increase the bath (Lanczos), compare fit costs, check that conclusions survive.
* *Ordering.* At van Hove fillings, magnetic or charge order may preempt the paramagnetic solution. Control: compute cluster susceptibilities to small symmetry-breaking fields and report where the paramagnetic solution is unstable.
* *Periodisation artefacts.* $Z(\mathbf k)$ depends on the scheme. Control: report both schemes and cluster-local quantities, which are scheme independent.
* *Inversion breaking by the cluster tiling.* Control: step 5.
* *You are wrong if* the CDMFT anisotropy disappears when the tiling is symmetrised or when the bath is enlarged.

### Starting point in this repository

`code/labs/ch15_beyond_dmft.py`: `solve_ed` (finite-temperature Lehmann ED with sector caching), `cdmft_chain` (a complete CDMFT loop for a two-site cluster in a symmetry-adapted basis), `fit`. `code/labs/ch14_dmft.py`: the kagome Bloch Hamiltonian and DOS used in part D, and the single-site ED-DMFT loop with chemical-potential control. Generalise `solve_ed` from dense sector diagonalisation to Lanczos before going to 9 sites.

---

## Further reading

* A. Georges, G. Kotliar, W. Krauth and M. J. Rozenberg, *Rev. Mod. Phys.* **68**, 13 (1996) — DMFT review, including the scaling of non-local quantities with dimension.
* T. Maier, M. Jarrell, T. Pruschke and M. H. Hettler, *Rev. Mod. Phys.* **77**, 1027 (2005) — quantum cluster theories (CDMFT, DCA); convergence with cluster size.
* G. Kotliar, S. Y. Savrasov, G. Pálsson and G. Biroli, *Phys. Rev. Lett.* **87**, 186401 (2001) — cellular DMFT.
* A. I. Lichtenstein and M. I. Katsnelson, *Phys. Rev. B* **62**, R9283 (2000) — cluster DMFT for $d$-wave superconductivity.
* M. H. Hettler, A. N. Tahvildar-Zadeh, M. Jarrell, T. Pruschke and H. R. Krishnamurthy, *Phys. Rev. B* **58**, R7475 (1998) — the dynamical cluster approximation.
* G. Rohringer, H. Hafermann, A. Toschi, A. A. Katanin, A. E. Antipov, M. I. Katsnelson, A. I. Lichtenstein, A. N. Rubtsov and K. Held, *Rev. Mod. Phys.* **90**, 025003 (2018) — diagrammatic extensions of DMFT; the reference for vertex conventions.
* A. N. Rubtsov, M. I. Katsnelson and A. I. Lichtenstein, *Phys. Rev. B* **77**, 033101 (2008) — dual fermions.
* A. Toschi, A. A. Katanin and K. Held, *Phys. Rev. B* **75**, 045118 (2007) — the dynamical vertex approximation.
* T. Ayral and O. Parcollet, *Phys. Rev. B* **92**, 115109 (2015) — TRILEX.
* H. Kajueter? — no; for EDMFT read A. M. Sengupta and A. Georges, *Phys. Rev. B* **52**, 10295 (1995) and Q. Si and J. L. Smith, *Phys. Rev. Lett.* **77**, 3391 (1996).
* Q. Si, S. Rabello, K. Ingersent and J. L. Smith, *Nature* **413**, 804 (2001) — local quantum criticality in EDMFT.
* P. Sun and G. Kotliar, *Phys. Rev. B* **66**, 085120 (2002) — EDMFT and GW.
* S. Biermann, F. Aryasetiawan and A. Georges, *Phys. Rev. Lett.* **90**, 086402 (2003) — GW+DMFT.
* M. van Schilfgaarde, T. Kotani and S. Faleev, *Phys. Rev. Lett.* **96**, 226402 (2006) — quasiparticle self-consistent GW.
* S. Choi, A. Kutepov, K. Haule, M. van Schilfgaarde and G. Kotliar, *npj Quantum Materials* **1**, 16001 (2016) — QSGW+DMFT.
* T. A. Maier, M. Jarrell, T. C. Schulthess, P. R. C. Kent and J. B. White, *Phys. Rev. Lett.* **95**, 237001 (2005) — $d$-wave superconductivity in DCA with increasing cluster size.
* E. Gull, M. Ferrero, O. Parcollet, A. Georges and A. J. Millis, *Phys. Rev. B* **82**, 155101 (2010) — momentum-space anisotropy and pseudogaps in cluster DMFT.
* T. Schäfer *et al.*, *Phys. Rev. X* **11**, 011058 (2021) — multi-method study of the pseudogap and spin fluctuations in the 2D Hubbard model.
* J. P. F. LeBlanc *et al.*, *Phys. Rev. X* **5**, 041041 (2015) — benchmarks of many algorithms for the 2D Hubbard model.
* B.-X. Zheng *et al.*, *Science* **358**, 1155 (2017) — stripe order in the underdoped 2D Hubbard model.
* M. Qin *et al.*, *Phys. Rev. X* **10**, 031016 (2020) — ground state of the pure 2D Hubbard model.
* M. Qin, T. Schäfer, S. Andergassen, P. Corboz and E. Gull, *Annu. Rev. Condens. Matter Phys.* **13**, 275 (2022) — computational perspective on the Hubbard model.
* E. H. Lieb and F. Y. Wu, *Phys. Rev. Lett.* **20**, 1445 (1968) — exact solution of the 1D Hubbard model.
