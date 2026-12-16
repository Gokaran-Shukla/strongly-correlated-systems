# Chapter 16 — From first principles to models: Wannier, cRPA, DFT+U and DFT+DMFT

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch16-ab-initio-downfolding/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch16-ab-initio-downfolding/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Explain precisely why Kohn–Sham DFT with local or semilocal functionals fails for partially filled, localised $d$ and $f$ shells, and what a low-energy lattice model is supposed to fix.
    - Construct (maximally localised) Wannier functions, choose a correlated subspace and energy windows, and read off tight-binding parameters, including for entangled bands as in the kagome metals AV3Sb5.
    - Derive Löwdin downfolding and the constrained random-phase approximation (cRPA) from scratch, including the exact identity behind "no double counting of screening", the frequency dependence of $U(\omega)$ and the disentanglement problem.
    - Derive the DFT+U functionals (Liechtenstein and Dudarev) and the double-counting terms (FLL and AMF), and understand what DFT+U can and cannot do.
    - Set up one-shot and charge-self-consistent DFT+DMFT and know where the double counting enters.
    - Run a VASP + Wannier90 + cRPA workflow for a kagome metal, extract Kanamori $U$, $U'$, $J$ and the nearest-neighbour $V$, and recognise the common pitfalls.

**Prerequisites:** Chapters [2](ch02-lattices-test-beds.md), [3](ch03-greens-functions.md), [4](ch04-linear-response.md), [9](ch09-mean-field.md) and [14](ch14-dmft.md) · **Lab:** `code/labs/ch16_ab_initio_downfolding.py` · **Test beds:** kagome AV3Sb5 (A = K, Rb, Cs), CsTi3Bi5, ScV6Sn6; the CuO2 plane (Emery model); SrVO3; NiO.

Every model calculation in this course — RPA, fRG, DMFT, ED, DMRG — needs numbers: hoppings $t_{ij}$, interactions $U$, $J$, $V$. This chapter is about where those numbers come from. The short answer is: hoppings from Wannier functions of a density-functional band structure, interactions from a *constrained* screening calculation, and the two glued together with a careful bookkeeping of what has already been counted. The long answer occupies the rest of the chapter. If you intend to compute $U$, $J$ and $V$ for kagome metals yourself, sections 16.2, 16.4 and 16.8 are the core; read them twice.

## 16.1 Why density-functional theory is not enough

### 16.1.1 Kohn–Sham in one page

Kohn–Sham DFT writes the ground-state energy of $N$ electrons in an external potential $v_{\rm ext}$ as a functional of the density,

$$
E[n] = T_s[n] + \int d^3r\, v_{\rm ext}(\mathbf r) n(\mathbf r) + E_H[n] + E_{xc}[n],
\qquad E_H = \frac12\int\!\!\int \frac{n(\mathbf r)n(\mathbf r')}{|\mathbf r-\mathbf r'|},
\tag{16.1}
$$

where $T_s$ is the kinetic energy of a fictitious non-interacting system with the same density. Minimising with respect to orbitals $\phi_i$ under the constraint $\langle\phi_i|\phi_j\rangle=\delta_{ij}$ gives the Kohn–Sham equations

$$
\Big[-\tfrac12\nabla^2 + v_{\rm ext} + v_H + v_{xc}\Big]\phi_i = \varepsilon_i\phi_i,\qquad
v_{xc}=\frac{\delta E_{xc}}{\delta n},\qquad n=\sum_i f_i|\phi_i|^2 .
\tag{16.2}
$$

The theory is exact for the ground-state density and energy if $E_{xc}$ is exact. The Kohn–Sham eigenvalues $\varepsilon_i$ have no rigorous meaning as excitation energies, apart from the highest occupied one (which equals minus the ionisation energy for the exact functional). In practice $E_{xc}$ is approximated by LDA or GGA, both built from the homogeneous electron gas.

### 16.1.2 Three failures that matter for correlated shells

**(a) Self-interaction and delocalisation error.** The Hartree energy of a single electron in orbital $\phi$, $\frac12\int\!\!\int|\phi|^2|\phi|^2/|\mathbf r-\mathbf r'|$, is nonzero; in exact theory $E_{xc}$ cancels it exactly, in LDA/GGA only partially. A localised $d$ orbital therefore "feels itself" and is pushed up in energy and spread out.

**(b) Missing derivative discontinuity.** For the exact functional, the total energy $E(N)$ as a function of a *fractional* electron number is piecewise linear between integers (Perdew, Parr, Levy and Balduz, 1982). Its slope jumps at integer $N$:

$$
\frac{\partial E}{\partial N}\Big|_{N^+} - \frac{\partial E}{\partial N}\Big|_{N^-} = I - A = E_{\rm gap}^{\rm fund}.
\tag{16.3}
$$

LDA and GGA give a smooth, convex $E(N)$ with no jump, so the Kohn–Sham gap underestimates the fundamental gap. For an open $d$ shell the curvature $\partial^2E/\partial N_d^2>0$ of the approximate functional is exactly the spurious term a "$+U$" correction removes (section 16.6).

**(c) A single Slater determinant cannot describe local moments without order.** A paramagnetic Mott insulator has fluctuating local moments and a charge gap. A spin-restricted Kohn–Sham calculation describes it as a partially filled band, i.e. a metal. Breaking spin symmetry (antiferromagnetic order) can open a gap, but for the wrong reason, and the gap closes again above the Néel temperature in the calculation but not in the experiment.

!!! example "Three test beds"
    * **NiO** is antiferromagnetic below about 520 K and insulating well above it, with an optical gap of roughly 4 eV. Non-magnetic LDA gives a metal; antiferromagnetic LDA gives a gap of only a few tenths of an eV. Zaanen, Sawatzky and Allen (1985) classified it as a charge-transfer insulator: the lowest charge excitation is O $2p\to$ Ni $3d$.
    * **SrVO3** is a cubic $d^1$ metal. The LDA $t_{2g}$ bands around $E_F$ are well separated from O $2p$ and $e_g$ states, and photoemission sees a quasiparticle band narrowed by a factor of roughly two relative to LDA plus a lower Hubbard band near $-1.5$ eV that LDA lacks. It is the standard benchmark for DFT+DMFT.
    * **Kagome AV3Sb5.** DFT describes the Fermi surface (V $d$ bands with van Hove points near $E_F$ at $M$, plus Sb $p$ pockets) reasonably well. Correlations are moderate. The open questions (charge order, its symmetry, pairing; Chapter [29](ch29-kagome-metals.md)) are Fermi-surface instabilities whose outcome depends sensitively on the *ratios* $U/t$, $V/U$, $J/U$. This is why a reliable cRPA is valuable here.

### 16.1.3 The downfolding programme

The goal is an effective Hamiltonian acting only in a small "correlated" or "target" subspace $\mathcal C$ (e.g. the V $3d$ orbitals of a kagome net):

$$
H_{\rm eff} = \sum_{\mathbf R\mathbf R'}\sum_{mm'\sigma} t_{mm'}(\mathbf R'-\mathbf R)\,c^\dagger_{\mathbf R m\sigma}c_{\mathbf R'm'\sigma}
+ \frac12\sum_{\{\mathbf R\},\{m\},\sigma\sigma'} U_{m_1m_2m_3m_4}^{\mathbf R_1\mathbf R_2\mathbf R_3\mathbf R_4}
c^\dagger_{\mathbf R_1m_1\sigma}c^\dagger_{\mathbf R_2m_2\sigma'}c_{\mathbf R_4m_4\sigma'}c_{\mathbf R_3m_3\sigma}
- H_{\rm dc}.
\tag{16.4}
$$

Three questions define the programme:

1. **Basis:** which localised orbitals span $\mathcal C$? (Wannier functions, section 16.2.)
2. **One-body part:** what are $t_{mm'}$, and do they already contain interaction effects? (Yes — the Kohn–Sham potential contains Hartree and an approximate exchange-correlation contribution. This is the origin of the double counting $H_{\rm dc}$.)
3. **Two-body part:** what are the matrix elements $U$ of the interaction *screened by everything outside* $\mathcal C$, but not by $\mathcal C$ itself? (cRPA, section 16.4.)

The matrix element of a two-body interaction $w(\mathbf r,\mathbf r')$ between Wannier functions $w_{\mathbf Rm}(\mathbf r)$ is

$$
U_{m_1m_2m_3m_4}^{\mathbf R_1\mathbf R_2\mathbf R_3\mathbf R_4}
= \int\!\!\int d^3r\,d^3r'\; w^*_{\mathbf R_1m_1}(\mathbf r)\,w^*_{\mathbf R_2m_2}(\mathbf r')\,
w(\mathbf r,\mathbf r')\,w_{\mathbf R_3m_3}(\mathbf r)\,w_{\mathbf R_4m_4}(\mathbf r').
\tag{16.5}
$$

With $w = 1/|\mathbf r-\mathbf r'|$ this is the bare Coulomb integral (typically 15–25 eV on-site for $3d$ orbitals); with $w = W_r$, the partially screened interaction, it is the Hubbard $U$ of the model (a few eV). The on-site density–density element ($m_1=m_3$, $m_2=m_4$, all $\mathbf R$ equal) is $U_{mm'}$; the exchange element ($m_1=m_4$, $m_2=m_3$) is $J_{mm'}$; the inter-site density–density element between neighbouring sites is $V$.

## 16.2 Wannier functions and the correlated subspace

### 16.2.1 Definition and gauge freedom

Let $\psi_{n\mathbf k}$ be Bloch eigenstates. For an isolated group of $J$ bands, Wannier functions are

$$
|w_{n\mathbf R}\rangle = \frac{V_{\rm cell}}{(2\pi)^d}\int_{\rm BZ} d^dk\; e^{-i\mathbf k\cdot\mathbf R}\sum_{m=1}^{J} U^{(\mathbf k)}_{mn}|\psi_{m\mathbf k}\rangle ,
\tag{16.6}
$$

where $U^{(\mathbf k)}$ is any $J\times J$ unitary matrix, smooth and periodic in $\mathbf k$. Every choice of $U^{(\mathbf k)}$ gives an orthonormal set spanning the same space — this is the *gauge freedom*. On a discrete $N_k$ mesh the integral becomes $N_k^{-1}\sum_{\mathbf k}$, and the Wannier functions are periodic with the supercell of the mesh (so the mesh must be dense enough that the functions decay inside it).

The hoppings of the tight-binding model follow directly:

$$
t_{nm}(\mathbf R) = \langle w_{n\mathbf 0}|H|w_{m\mathbf R}\rangle
= \frac1{N_k}\sum_{\mathbf k} e^{-i\mathbf k\cdot\mathbf R}\big[U^{(\mathbf k)\dagger}\,{\rm diag}(\varepsilon_{\mathbf k})\,U^{(\mathbf k)}\big]_{nm}.
\tag{16.7}
$$

(Here $t$ is the matrix element itself; in the convention $H=-\sum t\,c^\dagger c$ of scslib it carries the opposite sign.) For a single isolated band, $U$ is a phase and $t(\mathbf R) = N_k^{-1}\sum_{\mathbf k}\varepsilon_{\mathbf k}e^{-i\mathbf k\cdot\mathbf R}$: the hoppings are the Fourier coefficients of the band. The lab uses exactly this to extract $t$, $t'$, $t''$ of the one-band cuprate model.

### 16.2.2 Projection and Löwdin orthonormalisation

The simplest smooth gauge comes from projection onto trial orbitals $g_n$ (atomic-like $d$ or $p$ functions centred on the right atoms):

$$
A^{(\mathbf k)}_{mn} = \langle\psi_{m\mathbf k}|g_n\rangle,\qquad
|\tilde\phi_{n\mathbf k}\rangle = \sum_m |\psi_{m\mathbf k}\rangle A^{(\mathbf k)}_{mn}.
\tag{16.8}
$$

The $\tilde\phi$ are smooth in $\mathbf k$ (the $g_n$ do not depend on $\mathbf k$) but not orthonormal: their overlap is $S = A^\dagger A$. Löwdin orthonormalisation sets

$$
U^{(\mathbf k)} = A^{(\mathbf k)}\big[S^{(\mathbf k)}\big]^{-1/2}.
\tag{16.9}
$$

*Check of unitarity.* $U^\dagger U = S^{-1/2}A^\dagger A S^{-1/2} = S^{-1/2}SS^{-1/2} = 1$. 

*Why this choice.* Among all unitary $U$, $A S^{-1/2}$ is the one closest to $A$ in the Frobenius norm. Write the polar decomposition $A = U_p P$ with $P = (A^\dagger A)^{1/2} = S^{1/2}$ positive and $U_p$ unitary; then $\|A - U\|^2 = {\rm Tr}(A^\dagger A) + J - 2\,{\rm Re\,Tr}(U^\dagger A)$, and ${\rm Re\,Tr}(U^\dagger U_p P) \le {\rm Tr}P$ with equality iff $U = U_p = AS^{-1/2}$. So the projected Wannier functions are "as close as possible to the trial orbitals". The method fails where $S$ becomes singular, i.e. where some trial orbital has nearly zero weight in the chosen bands; the smallest eigenvalue of $S^{(\mathbf k)}$ over the mesh is the diagnostic. In the lab, projecting the antibonding band of the CuO2 model onto Cu $d$ gives $\min_{\mathbf k}{\rm eig}\,S = 0.527$, and projecting the three kagome-derived bands of the toy "V3Sb" model onto V sites gives $0.847$: both safe.

### 16.2.3 Maximal localisation

Marzari and Vanderbilt (1997) defined the spread

$$
\Omega = \sum_n\big[\langle w_{n\mathbf 0}|r^2|w_{n\mathbf 0}\rangle - |\langle w_{n\mathbf 0}|\mathbf r|w_{n\mathbf 0}\rangle|^2\big] = \Omega_I + \tilde\Omega,
\tag{16.10}
$$

where $\Omega_I = \sum_n\langle r^2\rangle_n - \sum_{n,m,\mathbf R}|\langle w_{m\mathbf R}|\mathbf r|w_{n\mathbf 0}\rangle|^2$ is gauge invariant and $\tilde\Omega = \sum_n\sum_{(m,\mathbf R)\ne(n,\mathbf 0)}|\langle w_{m\mathbf R}|\mathbf r|w_{n\mathbf 0}\rangle|^2$ depends on the gauge. To see the split, insert the resolution of identity $\sum_{m\mathbf R}|w_{m\mathbf R}\rangle\langle w_{m\mathbf R}|$ (complete within the band space) between the two $\mathbf r$ operators in $\langle\mathbf r\rangle_n^2$-type terms. Minimising $\tilde\Omega$ with respect to $U^{(\mathbf k)}$, using the overlap matrices $M^{(\mathbf k,\mathbf b)}_{mn} = \langle u_{m\mathbf k}|u_{n\mathbf k+\mathbf b}\rangle$ on a finite-difference stencil $\mathbf b$, gives maximally localised Wannier functions (MLWFs). These are the `.mmn` (overlaps) and `.amn` (projections) files that a DFT code writes for Wannier90.

For correlated-electron work, maximal localisation is a means, not an end. What you need is (i) Wannier functions with clear atomic $d$ (or $f$) character centred on the correlated atom, (ii) the correct symmetry, (iii) exact reproduction of the bands near $E_F$. Projected Wannier functions often satisfy all three; MLWFs can drift off-centre or mix orbital characters, which spoils the identification of $U$, $U'$, $J$. Many DFT+DMFT codes deliberately use projected local orbitals.

### 16.2.4 Entangled bands and disentanglement

In most real materials the target bands are entangled with others. In AV3Sb5 the V $d$ bands cross and hybridise with Sb $p$ bands; in SrVO3 the $t_{2g}$ manifold is isolated, which is why it is the textbook case. Souza, Marzari and Vanderbilt (2001) select, at each $\mathbf k$, a $J$-dimensional subspace from the $N_{\mathbf k}\ge J$ Bloch states inside an *outer* (disentanglement) window, by minimising $\Omega_I$; states inside an *inner* (frozen) window are kept exactly, so the bands there are reproduced. The rules of thumb:

* **Frozen window:** must contain $E_F$ and the bands whose physics you want exactly (the van Hove points, the Fermi pockets). Do not put a frozen window where the number of bands inside exceeds $J$ at any $\mathbf k$ — the code will stop or give garbage.
* **Outer window:** wide enough to contain all states with appreciable target character, narrow enough to exclude unrelated bands.
* **Check:** overlay the Wannier-interpolated bands on DFT; inspect the spreads and centres; check that hoppings respect the crystal symmetry (e.g. the six nearest-neighbour V–V hoppings of the kagome net must be equal up to orbital-dependent signs fixed by symmetry).

### 16.2.5 Choosing the correlated subspace

The choice of $\mathcal C$ defines the model, and different choices give *different, equally legitimate* parameters:

| Model | Target subspace | What screens $U$ | Typical consequence |
|---|---|---|---|
| "$d$-only" (e.g. SrVO3 $t_{2g}$, CuO2 one-band, kagome V $d$) | the $d$-like bands near $E_F$ | everything else, including $p\to d$ transitions | small $U$ (a few eV), extended Wannier functions with ligand tails |
| "$d$–$dp$" | $d$ orbitals of a $d+p$ Wannier set, but only $d$ is interacting | only bands outside the $d+p$ window | larger $U$, compact $d$ orbitals; double counting more important |
| "$dp$–$dp$" | $d$ and $p$ both in the model, both interacting | bands outside the window | largest set of parameters, needs $U_p$, $U_{pd}$ |

A key lesson from the lab (Part B): the Wannier function of the CuO2 antibonding band has only $0.697$ of its weight on the central Cu $d$ orbital, the rest on the four O neighbours. Its *bare* on-site interaction is therefore $4.873$ eV although the bare $U_d$ on the Cu orbital was 9 eV: the spread of the orbital alone halves $U$, before any screening.

!!! warning "Common mistake"
    Comparing a "$U$" from one paper with a "$U$" from another without checking the target subspace, the Wannier construction and the frequency ($U(\omega=0)$ or an effective static value) is meaningless. Always state the model your $U$ belongs to.

## 16.3 Löwdin downfolding

### 16.3.1 Exact partitioning

Split the one-particle Hilbert space into the target part $P$ and the rest $Q$:

$$
H = \begin{pmatrix} H_{PP} & H_{PQ}\\ H_{QP} & H_{QQ}\end{pmatrix},\qquad
\begin{pmatrix} H_{PP} & H_{PQ}\\ H_{QP} & H_{QQ}\end{pmatrix}
\begin{pmatrix}\psi_P\\ \psi_Q\end{pmatrix} = E\begin{pmatrix}\psi_P\\ \psi_Q\end{pmatrix}.
$$

The second row gives $\psi_Q = (E - H_{QQ})^{-1}H_{QP}\psi_P$. Substituting into the first row:

$$
\Big[H_{PP} + H_{PQ}(E - H_{QQ})^{-1}H_{QP}\Big]\psi_P \equiv H_{\rm eff}(E)\,\psi_P = E\,\psi_P .
\tag{16.11}
$$

This is exact (Löwdin, 1951). The price is energy dependence: $\Sigma(E) \equiv H_{PQ}(E-H_{QQ})^{-1}H_{QP}$ is a "hybridisation self-energy". Eigenvalues are the roots of $\det[E - H_{\rm eff}(E)] = 0$.

**Weight of the $P$ component.** Normalise $\langle\psi|\psi\rangle = |\psi_P|^2 + |\psi_Q|^2 = 1$. Since $\psi_Q = (E-H_{QQ})^{-1}H_{QP}\psi_P$,

$$
|\psi_Q|^2 = \psi_P^\dagger H_{PQ}(E-H_{QQ})^{-2}H_{QP}\psi_P = -\psi_P^\dagger\,\frac{\partial\Sigma}{\partial E}\,\psi_P,
$$

because $\partial_E (E - H_{QQ})^{-1} = -(E-H_{QQ})^{-2}$. For a one-dimensional $P$ space,

$$
Z \equiv |\psi_P|^2 = \frac{1}{1 - \partial\Sigma/\partial E}.
\tag{16.12}
$$

This is the one-body analogue of the quasiparticle weight. The lab verifies Eq. (16.12) for the CuO2 model to $10^{-6}$ at every $\mathbf k$.

### 16.3.2 Linearisation and the effective hopping

Expanding around a reference energy $E_0$ (usually $E_F$), $H_{\rm eff}(E) \approx H_{PP} + \Sigma(E_0) + (E - E_0)\Sigma'(E_0)$, we obtain a generalised eigenvalue problem; with $Z = (1-\Sigma')^{-1}$ the effective Hamiltonian is $\tilde H = Z^{1/2}[H_{PP} + \Sigma(E_0) - E_0\Sigma'(E_0)]Z^{1/2}$. This is accurate near $E_0$ and wrong far from it.

!!! example "Worked example: CuO2 (Emery) model to one band"
    Take Cu $d_{x^2-y^2}$ at the origin, O $p_x$ at $(\tfrac12,0)$, O $p_y$ at $(0,\tfrac12)$ (lattice constant 1), site energies $\varepsilon_d$, $\varepsilon_p$, and Cu–O hopping $t_{pd}$ with the alternating signs of the $p$ lobes. In the atomic gauge,
    
    $$
    H(\mathbf k) = \begin{pmatrix}\varepsilon_d & 2it_{pd}s_x & -2it_{pd}s_y\\ -2it_{pd}s_x & \varepsilon_p & 4t_{pp}s_xs_y\\ 2it_{pd}s_y & 4t_{pp}s_xs_y & \varepsilon_p\end{pmatrix},\qquad s_{x,y} = \sin\frac{k_{x,y}}{2}.
    $$
    
    For $t_{pp}=0$, $H_{QQ} = \varepsilon_p\mathbb 1$ and Eq. (16.11) gives
    
    $$
    H_{\rm eff}(E,\mathbf k) = \varepsilon_d + \frac{4t_{pd}^2(s_x^2+s_y^2)}{E-\varepsilon_p}
    = \varepsilon_d + \frac{2t_{pd}^2}{E-\varepsilon_p}\big(2 - \cos k_x - \cos k_y\big).
    $$
    
    Comparing with a one-band dispersion $\varepsilon_0 - 2t(\cos k_x+\cos k_y)$: $t = t_{pd}^2/(E-\varepsilon_p)$, the familiar second-order superexchange-like hopping through oxygen. Solving $E = H_{\rm eff}(E,\mathbf k)$ exactly gives $E_\pm = \tfrac{\varepsilon_d+\varepsilon_p}{2}\pm\sqrt{(\tfrac{\varepsilon_d-\varepsilon_p}{2})^2 + 4t_{pd}^2(s_x^2+s_y^2)}$, the antibonding ($+$) and bonding ($-$) bands; the lab checks this formula.

With $\varepsilon_d = 0$, $\varepsilon_p=-3$ eV, $t_{pd}=1.3$ eV and $t_{pp}=0.65$ eV (typical magnitudes, not a fit to any compound), the lab finds the half-filled antibonding band at $\mu = 1.6617$ eV, and the Fourier coefficients of that band give

$$
t = 0.4325\ \text{eV},\quad t' = -0.0299\ \text{eV},\quad t'' = 0.0329\ \text{eV},\quad t'/t = -0.069 .
$$

For $t_{pp} = 0$ the exact one-band $t = 0.2953$ eV, while the second-order estimate $t_{pd}^2/(\mu - \varepsilon_p) = 0.3625$ eV is 23% too large because $t_{pd}/\Delta \approx 0.43$ is not small. The linearised Löwdin band at $\omega=\mu$ crosses $E_F$ correctly but is off by up to 3.1 eV at the band top (figure below). Real cuprates have $|t'/t|$ of roughly 0.2–0.4 in LDA-derived one-band models; Pavarini et al. (2001) traced the material dependence of $t'$ to the Cu $4s$ and apical-oxygen channels, which our three-band toy omits. The toy's small $t'$ is a feature of the model, not a mistake.

![Emery model bands with Cu d weight, and exact vs linearised Löwdin downfolding with Z(k)](../figures/ch16/emery_lowdin.png)

### 16.3.3 Löwdin for interactions

The same partitioning applied to a *many-body* Hamiltonian, with $P$ a low-energy sector of Fock space, gives energy-dependent effective interactions: the Schrieffer–Wolff transformation that yields $J = 4t^2/U$ in Chapter [7](ch07-strong-coupling.md) is its second-order version. cRPA is the diagrammatic, infinite-order (but RPA-level) version for the *screening* of the interaction by the $Q$ space.

## 16.4 The constrained random-phase approximation

### 16.4.1 Screened interaction in RPA

Take the bare Coulomb interaction $v$. In the random-phase approximation the screened interaction is

$$
W = v + vPW \quad\Longrightarrow\quad W = (1 - vP)^{-1}v,
\tag{16.13}
$$

with the irreducible polarisation $P$ approximated by the bubble of Kohn–Sham Green's functions. All quantities are matrices in space (or in a product basis) and functions of frequency. In the Bloch basis (Adler–Wiser form),

$$
P(\mathbf r,\mathbf r';\omega) = \sum_{\mathbf k\mathbf k'}\sum_{nn'}
\frac{(f_{n\mathbf k} - f_{n'\mathbf k'})\,\psi^*_{n\mathbf k}(\mathbf r)\psi_{n'\mathbf k'}(\mathbf r)\psi^*_{n'\mathbf k'}(\mathbf r')\psi_{n\mathbf k}(\mathbf r')}{\omega + \varepsilon_{n\mathbf k} - \varepsilon_{n'\mathbf k'} + i\eta\,{\rm sgn}(\varepsilon_{n'\mathbf k'}-\varepsilon_{n\mathbf k})},
\tag{16.14}
$$

per spin (multiply by 2 for spin-degenerate bands). Derivation in one line: $P(1,2) = -iG(1,2)G(2,1)$ with $G$ diagonal in the Kohn–Sham basis; the frequency convolution of two poles gives the occupation difference over the energy difference (Chapter [4](ch04-linear-response.md), where the same algebra produced the Lindhard function).

### 16.4.2 The cRPA construction and its exact identity

Divide the transitions in Eq. (16.14) into those with *both* $n$ and $n'$ in the target bands ($P_d$) and all others ($P_r$): $P = P_d + P_r$. Define the partially screened interaction

$$
W_r = (1 - vP_r)^{-1}v .
\tag{16.15}
$$

**Claim.** The fully screened $W$ is obtained from $W_r$ by screening with $P_d$ only:

$$
W = (1 - W_rP_d)^{-1}W_r .
\tag{16.16}
$$

*Proof.* From Eq. (16.13), $W^{-1} = v^{-1} - P = v^{-1} - P_r - P_d$. From Eq. (16.15), $W_r^{-1} = v^{-1} - P_r$. Hence $W^{-1} = W_r^{-1} - P_d$, i.e. $W = (W_r^{-1} - P_d)^{-1} = (1 - W_rP_d)^{-1}W_r$. $\square$

The physical reading is the whole point of cRPA (Aryasetiawan et al., 2004): if the low-energy model uses $U = W_r$ as its interaction and its own electrons screen it (at RPA level) by $P_d$, the result is the full $W$ — the screening by the target electrons is *not* counted twice. Any many-body method applied to the model (DMFT, RPA, fRG) then supplies the target-space screening in its own, better-than-RPA way. The lab checks Eq. (16.16) to $10^{-10}$ for the CuO2 model.

!!! note "Why exclude $d\to d$ but keep $d\to r$"
    Transitions from a target band to a non-target band (or the reverse) are included in $P_r$. They change the occupation of the target subspace by one electron and are not described by the model Hamiltonian, which conserves the number of electrons in $\mathcal C$; so their screening must be built into $U$.

### 16.4.3 The model interaction

Projecting onto the target Wannier functions (Eq. 16.5 with $w = W_r$) gives the full frequency-dependent four-index tensor. For a local, density–density analysis one usually quotes

$$
U_{mm'}(\omega) = \langle w_m w_{m'}|W_r(\omega)|w_m w_{m'}\rangle,\qquad
J_{mm'}(\omega) = \langle w_m w_{m'}|W_r(\omega)|w_{m'}w_m\rangle,
\tag{16.17}
$$

and their averages. For an $M$-orbital shell (Kanamori parametrisation, with $m\ne m'$ sums over $M(M-1)$ terms):

$$
\mathcal U = \frac1M\sum_m U_{mm},\qquad
\mathcal U' = \frac{1}{M(M-1)}\sum_{m\ne m'}U_{mm'},\qquad
\mathcal J = \frac{1}{M(M-1)}\sum_{m\ne m'}J_{mm'},
\tag{16.18}
$$

and the Slater-type (Hubbard) averages used in DFT+U:

$$
U_{\rm av} = \frac{1}{M^2}\sum_{mm'}U_{mm'},\qquad
U_{\rm av} - J_{\rm av} = \frac{1}{M(M-1)}\sum_{m\ne m'}\big(U_{mm'} - J_{mm'}\big).
\tag{16.19}
$$

For a full $d$ shell with Slater integrals, $U_{\rm av} = F^0$ and $J_{\rm av} = (F^2+F^4)/14$; with spherical symmetry $\mathcal U' = \mathcal U - 2\mathcal J$ holds exactly for $t_{2g}$ and $e_g$ subshells in the Kanamori form. Note that $\mathcal U$, $U_{\rm av}$ and $\mathcal U'$ are *different numbers*; mixing them up is a common source of factor-of-1.5 errors in $J/U$.

Inter-site interactions come from the same tensor with Wannier functions on different sites, e.g. $V = \langle w_{\mathbf 0 m}w_{\mathbf R m'}|W_r|w_{\mathbf 0 m}w_{\mathbf R m'}\rangle$. For kagome metals the nearest-neighbour $V$ between V sites is essential (Chapters [17](ch17-rpa-instabilities.md), [18](ch18-functional-rg.md), [19](ch19-density-waves.md)); compute it in the same run.

### 16.4.4 Frequency dependence

$W_r(\omega)$ interpolates between the static screened value at $\omega=0$ and the bare $v$ at $\omega\to\infty$. On the imaginary axis this interpolation is monotonic. To see it, use the spectral representation of the screening part, $W_r(i\nu) - v = \int_0^\infty\frac{d\omega'}{\pi}\,{\rm Im}W_r(\omega')\,\frac{2\omega'}{\nu^2+\omega'^2}$, with ${\rm Im}W_r(\omega')\le0$ for $\omega'>0$ (for a stable, causal system): each term is negative and shrinks in magnitude as $\nu$ grows, so $W_r(i\nu)$ increases monotonically to $v$. On the real axis, $U(\omega)$ shows structure at the energies of the screening excitations, notably a plasmon-like pole in the rest subspace (typically 10–20 eV in transition-metal compounds), above which $U(\omega)$ approaches the bare value.

The lab computes $U(i\nu)$ for the one-band CuO2 model (projected onto its Wannier function): $3.677$ eV at $\nu=0$, $3.700$ at 1 eV, $3.855$ at 3 eV, $4.458$ at 10 eV, $4.805$ at 30 eV and $4.866$ at 100 eV, against the bare $4.873$ eV — monotonic, as proven. The fully screened RPA value runs from $0.739$ eV at $\nu = 0$ (metallic screening by the target band itself) up to the same bare value.

![Frequency dependence of the cRPA and RPA interaction of the one-band CuO2 toy model](../figures/ch16/u_of_nu.png)

What to do with $U(\omega)$? (i) Use $U(0)$ in a static model — the standard choice, which *underestimates* correlation, because the high-frequency part of $U$ is larger. (ii) Solve the impurity problem with a retarded interaction (possible in CT-HYB; Werner and Millis, 2010). (iii) Use an effective static $U$ plus a renormalisation of the bandwidth by a bosonic factor $Z_B<1$ (Casula, Rubtsov and Biermann, 2012), which captures the plasmon satellites' spectral-weight transfer. For RPA/fRG studies of Fermi-surface instabilities (Chapters 17–18), the static $U(0)$, $V(0)$ are the natural inputs because only low energies matter — but remember that the ratio $V/U$ can be frequency dependent too.

### 16.4.5 The disentanglement problem in cRPA

Equation (16.15) assumes we can say which transitions are "inside" the target. With entangled bands this is ambiguous: a Bloch state near $E_F$ may be 70% V $d$ and 30% Sb $p$. Three practical answers:

1. **Disentangled-band cRPA** (Miyake, Aryasetiawan and Imada, 2009). Use the Wannier-disentangled subspace $\{\tilde\psi_{n\mathbf k}\}$ (the $J$ states selected by Wannier90) as the target bands, orthogonalise the remaining states to it, and exclude transitions within the disentangled subspace. Clean definition, but the "rest" bands are now modified Bloch states.
2. **Projector (weighted) cRPA** (Şaşıoğlu, Friedrich and Blügel, 2011, and related schemes). Weight each transition by the probability that both states are in the target subspace, $P_d \propto \sum |\langle\psi_n|\mathcal P_{\mathcal C}|\psi_n\rangle|\cdot|\langle\psi_{n'}|\mathcal P_{\mathcal C}|\psi_{n'}\rangle|$ (with variants). Smooth, but not uniquely defined.
3. **Band-index exclusion in a window.** Exclude transitions between all bands inside an energy window. Simple, often unreliable when the window cuts through hybridised bands.

The danger is always the same: if part of a low-energy (even zero-energy, metallic) target transition leaks into $P_r$, the partially screened $W_r$ becomes strongly reduced — $U$ comes out too small, in extreme cases even negative at small $\omega$. Report which scheme you used, and test the sensitivity (section 16.8).

### 16.4.6 Toy cRPA in the lab: what the numbers teach

**CuO2 one-band model** (target = antibonding band; bare on-site interactions $U_d = 9$, $U_p = 4$, $V_{pd} = 1$ eV, all typical magnitudes). The orbital-resolved static $W_r$ on the Cu orbital is $6.534$ eV. Projected on the antibonding Wannier function: $U_{\rm bare} = 4.873$ eV, $U_{\rm cRPA} = 3.677$ eV, $U_{\rm RPA} = 0.739$ eV; nearest-neighbour $V_{\rm bare} = 0.140$ eV and $V_{\rm cRPA} = 0.155$ eV. Two lessons: cRPA removes about a quarter of the (already orbital-diluted) bare $U$, while full RPA, which also includes the metallic target screening, would leave almost nothing — that part belongs to the model solver. And $V$ can *increase* slightly under partial screening, because screening redistributes charge onto neighbouring O sites; inter-site $V$ is not simply "$U$ times a constant".

**Kagome V3Sb toy model.** A kagome net of "V" sites ($t=1$, NN $V$-site hopping) with one "Sb" site at each hexagon centre ($\varepsilon_{\rm Sb} = -6t$, $t_{\rm SV} = 0.3t$), bare $U_V = 4t$, $U_{\rm Sb}=3t$, nearest-neighbour $V = 1t$ for both V–V and Sb–V pairs; target = the three kagome-derived bands, filled to the upper (p-type) van Hove point. The Sb band lies $2.48t$ below the target bands. Projected onto the V Wannier functions (98.5% weight on their own V site): bare $U = 3.910t$, $V_{\rm NN} = 0.800t$; cRPA $U = 3.874t$, $V_{\rm NN} = 0.800t$; RPA $U = 1.561t$, $V_{\rm NN} = 0.206t$. Screening by a *single, filled, weakly hybridised* band is tiny (1%). Moving the Sb level up (with $t_{\rm SV} = 0.5t$) increases it only slowly: $U_{\rm cRPA}/U_{\rm bare} = 0.989, 0.983, 0.978$ for $\varepsilon_{\rm Sb} = -7, -6, -5.5\,t$ (gaps $3.87, 3.09, 2.74\,t$). In real AV3Sb5 the strong reduction of $U$ comes from *many* channels close to $E_F$: other V $d$ orbitals, Sb $p$ bands that cross $E_F$, and the large dielectric response of the metallic environment. A real cRPA therefore matters, and its outcome is sensitive to the disentanglement scheme precisely because those screening channels are entangled with the target.

![Kagome toy model with a hexagon-centre site, and Wannier-projected bare, cRPA and RPA interactions](../figures/ch16/kagome_crpa.png)

## 16.5 Constrained LDA and linear response

### 16.5.1 Constrained DFT

The older route to $U$ (Dederichs and co-workers in the 1980s; Anisimov and Gunnarsson, 1991) computes total energies with the $d$ occupation $n_d$ of one site held fixed by a constraining potential, with hopping out of the $d$ orbital switched off or the $d$ states treated as core-like. Then

$$
U = \frac{\partial^2 E}{\partial n_d^2} = \frac{\partial\varepsilon_d}{\partial n_d}\approx \varepsilon_d(n_d + \tfrac12) - \varepsilon_d(n_d - \tfrac12),
\tag{16.20}
$$

where the middle equality is Janak's theorem ($\partial E/\partial n_i = \varepsilon_i$) and the last is the transition-state approximation. All other electrons relax self-consistently, so the result is a *fully* screened-by-the-rest $U$ — conceptually close to cRPA, but with the screening computed in DFT (beyond RPA) and with the ambiguities of how the constraint is imposed.

### 16.5.2 Linear-response $U$

Cococcioni and de Gironcoli (2005) made this practical: apply a small potential shift $\alpha$ to the $d$ projector of site $I$, $\Delta V = \alpha\,\mathcal P_I$, and measure the response of the occupations $n_J$. Two responses: the bare $\chi^0_{IJ} = \partial n_J/\partial\alpha_I$ from the first (non-self-consistent) Kohn–Sham iteration, and the self-consistent $\chi_{IJ}$. Then

$$
U = \big(\chi_0^{-1} - \chi^{-1}\big)_{II}.
\tag{16.21}
$$

*Derivation (one site, schematic).* Write the energy as a function of the site occupation as $E(n) = E_{\rm band}(n) + E_{\rm Hxc}(n)$. Apply the perturbation $\alpha n$ and minimise: $E'(n) + \alpha = 0$, so $dn/d\alpha = -1/E''(n)$. Sign conventions aside (both responses are negative), the self-consistent response measures the full curvature, $|\chi|^{-1} = E''_{\rm band} + E''_{\rm Hxc}$, while the bare response, where the Hartree–xc potential is not allowed to relax, measures only $|\chi_0|^{-1} = E''_{\rm band}$. Their difference is the curvature produced by the Hartree–exchange–correlation interaction of the localised electrons, $E''_{\rm Hxc}$ — precisely the spurious curvature that a $+U$ term of the form $\frac U2 n(1-n)$ (curvature $-U$) must cancel to restore piecewise linearity. With the signed responses this reads $U = \chi_0^{-1} - \chi^{-1}$, Eq. (16.21). Because self-consistent screening reduces the response, $|\chi| < |\chi_0|$ and $U>0$. Supercells are needed to isolate the perturbed site; density-functional perturbation theory removes that need (Timrov, Marzari and Cococcioni, 2018).

!!! note "cLDA versus cRPA"
    Linear-response $U$ answers "what $U$ restores piecewise linearity of the approximate functional for these projectors?" — the right question for DFT+U. cRPA answers "what is the interaction of the low-energy model screened by everything else?" — the right question for DMFT, RPA and fRG on a model. They need not agree, and published comparisons (e.g. Aryasetiawan et al., 2006) show differences of several eV in some metals. Use the one that matches your downstream method.

## 16.6 DFT+U

### 16.6.1 The general (Liechtenstein) functional

DFT+U adds a Hartree–Fock-like treatment of a local Hubbard term for the correlated shell of each site $I$, and subtracts what DFT already contains:

$$
E_{\rm DFT+U} = E_{\rm DFT}[n] + E_{\rm Hub}[\{n^{I\sigma}\}] - E_{\rm dc}[\{N^{I\sigma}\}],
\tag{16.22}
$$

with local occupation matrices $n^{I\sigma}_{mm'} = \sum_{\mathbf kv}f_{\mathbf kv}\langle\psi^\sigma_{\mathbf kv}|\mathcal P^I_{m'm}|\psi^\sigma_{\mathbf kv}\rangle$ and $N^{I\sigma} = {\rm Tr}\,n^{I\sigma}$. The rotationally invariant form (Liechtenstein, Anisimov and Zaanen, 1995) is

$$
E_{\rm Hub} = \frac12\sum_{\{m\},\sigma}\Big[\langle m,m''|v_{ee}|m',m'''\rangle n^\sigma_{mm'}n^{-\sigma}_{m''m'''}
+ \big(\langle m,m''|v_{ee}|m',m'''\rangle - \langle m,m''|v_{ee}|m''',m'\rangle\big)n^\sigma_{mm'}n^\sigma_{m''m'''}\Big],
\tag{16.23}
$$

the Hartree–Fock energy of the screened local interaction, parametrised by Slater integrals ($F^0 = U$, $F^2$, $F^4$ from $J$ with a fixed ratio $F^4/F^2\approx0.625$ for $3d$).

### 16.6.2 The Dudarev (simplified) functional — derived

Keep only the spherically averaged interaction: every pair of different spin-orbitals interacts with $U$, and same-spin pairs gain an exchange $-J$. For diagonal occupations $n_{m\sigma}$:

$$
E_{\rm int} = \frac U2\sum_{(m\sigma)\ne(m'\sigma')}n_{m\sigma}n_{m'\sigma'} - \frac J2\sum_\sigma\sum_{m\ne m'}n_{m\sigma}n_{m'\sigma}
= \frac U2\Big[N^2 - \sum_{m\sigma}n_{m\sigma}^2\Big] - \frac J2\sum_\sigma\Big[N_\sigma^2 - \sum_m n_{m\sigma}^2\Big].
\tag{16.24}
$$

For *integer* occupations $n_{m\sigma}\in\{0,1\}$ we have $n^2=n$, so $\sum n^2 = N$ and $\sum_m n_{m\sigma}^2 = N_\sigma$:

$$
E_{\rm int}^{\rm integer} = \frac U2N(N-1) - \frac J2\sum_\sigma N_\sigma(N_\sigma-1) \equiv E_{\rm dc}^{\rm FLL}.
\tag{16.25}
$$

This is the *fully localised limit* (FLL) double counting: the assumption is that DFT already contains the interaction energy as a smooth function of $N_\sigma$ that coincides with the atomic value at integer filling. Subtracting:

$$
E_{\rm int} - E_{\rm dc}^{\rm FLL} = \frac U2\Big[N - \sum n_{m\sigma}^2\Big] - \frac J2\sum_\sigma\Big[N_\sigma - \sum_m n_{m\sigma}^2\Big]
= \frac{U-J}{2}\sum_{m\sigma}\big(n_{m\sigma} - n_{m\sigma}^2\big).
\tag{16.26}
$$

In rotationally invariant matrix form, $E_U = \frac{U-J}{2}\sum_\sigma{\rm Tr}[n^\sigma - n^\sigma n^\sigma]$ (Dudarev et al., 1998). The lab verifies Eq. (16.26) to $10^{-10}$ for random occupations. The functional penalises fractional occupations: it vanishes for idempotent $n^\sigma$ and is maximal, $(U-J)/8$ per spin-orbital, at $n=\tfrac12$.

**Potential.** Differentiating,

$$
V^\sigma_{mm'} = \frac{\partial E_U}{\partial n^\sigma_{m'm}} = (U-J)\Big(\frac12\delta_{mm'} - n^\sigma_{mm'}\Big).
\tag{16.27}
$$

An occupied orbital ($n\to1$) is pushed down by $(U-J)/2$, an empty one up by $(U-J)/2$: a gap of order $U_{\rm eff}\equiv U-J$ opens — *if* the occupations are already polarised.

### 16.6.3 FLL versus AMF double counting

The *around mean field* (AMF) double counting (Czyżyk and Sawatzky, 1994) assumes instead that DFT contains the interaction energy of a state with *uniform* orbital occupations $n_{m\sigma} = N_\sigma/(2l+1)$. Inserting that into Eq. (16.24):

$$
\begin{aligned}
E_{\rm dc}^{\rm AMF} &= \frac U2\Big[N^2 - \sum_\sigma\frac{N_\sigma^2}{2l+1}\Big] - \frac J2\sum_\sigma\Big[N_\sigma^2 - \frac{N_\sigma^2}{2l+1}\Big]\\
&= \frac U2 N^2 - \frac{U + 2lJ}{2(2l+1)}\sum_\sigma N_\sigma^2 .
\end{aligned}
\tag{16.28}
$$

The lab checks both identities ("FLL = $E_{\rm int}$ at integer occupations", "AMF = $E_{\rm int}$ at uniform occupations"). For a $d^8$ high-spin shell ($N_\uparrow=5$, $N_\downarrow=3$) with $U=8$ eV, $J=0.9$ eV: $E^{\rm FLL}_{\rm dc} = 212.300$ eV and $E^{\rm AMF}_{\rm dc} = 216.560$ eV; the Dudarev penalty is $0$ for the integer state and $4.260$ eV for uniform occupations. FLL is the natural choice for localised, insulating systems (NiO, MnO, rare-earth $4f$); AMF for moderately correlated metals where orbital polarisation is weak. Neither is exact; the double counting is a genuine source of uncertainty (section 16.7.3).

### 16.6.4 What DFT+U does and does not do

* It **opens gaps only together with symmetry breaking** (spin, orbital or charge order). In the lab's two-orbital square-lattice "$e_g$" model at half filling, paramagnetic DFT+U stays metallic for every $U_{\rm eff}$ from 0 to $10t$, while the antiferromagnetic solution has gaps $0.752$, $2.763$, $4.964$, $7.142$, $9.277\,t$ at $U_{\rm eff}=2,4,6,8,10\,t$, exactly equal to $U_{\rm eff}\,m_{\rm orb}$ (the Hartree–Fock Néel gap).
* The **mapping to the full functional matters.** With a Kanamori interaction plus FLL double counting, the same gaps are reproduced exactly when $U_{\rm eff} = U_{\rm av} - J_{\rm av}$ (for an $e_g$ shell $U_{\rm av} - J_{\rm av} = U - 3J$); setting naively $U - J = U_{\rm eff}$ gives smaller gaps, $5.403\,t$ instead of $7.142\,t$ at $U_{\rm eff} = 8t$ in the lab.
* It **cannot** describe paramagnetic Mott insulators, quasiparticle renormalisation, Hubbard bands coexisting with a quasiparticle peak, or the temperature dependence of local moments. That is DMFT's job.
* It is a **total-energy method**, often used pragmatically to fix structures, magnetic ground states and band gaps; $U$ is then a parameter to be justified (linear response) and its influence tested.

![Dudarev functional and potential; gap versus U_eff for AFM and paramagnetic DFT+U](../figures/ch16/dftu_toy.png)

## 16.7 DFT+DMFT

### 16.7.1 The construction

DFT+DMFT (Anisimov et al., 1997; Lichtenstein and Katsnelson, 1998; review by Kotliar et al., 2006) replaces the static Hartree–Fock treatment of DFT+U by the dynamical mean-field theory of Chapter [14](ch14-dmft.md). Three ingredients are needed:

1. **Projectors** $P^{I}_{m,\nu}(\mathbf k) = \langle\chi^I_m|\psi_{\nu\mathbf k}\rangle$ from Kohn–Sham states $\nu$ inside an energy window $\mathcal W$ to localised orbitals $\chi^I_m$ of correlated site $I$ (Wannier functions, or projected local orbitals orthonormalised within $\mathcal W$; Amadon et al., 2008).
2. **Upfolding** of the local self-energy into the band basis and computing the lattice Green's function:

$$
G_{\nu\nu'}(\mathbf k, i\omega_n) = \Big[(i\omega_n + \mu - \varepsilon_{\nu\mathbf k})\delta_{\nu\nu'} - \sum_I\sum_{mm'}P^{I*}_{m\nu}(\mathbf k)\big(\Sigma^I_{mm'}(i\omega_n) - \Sigma^{I}_{\rm dc}\delta_{mm'}\big)P^I_{m'\nu'}(\mathbf k)\Big]^{-1}.
\tag{16.29}
$$

3. **Local Green's function and impurity problem:** $G^I_{\rm loc} = \sum_{\mathbf k}P^I G P^{I\dagger}/N_k$; the Weiss field $\mathcal G_0^{-1} = G_{\rm loc}^{-1} + \Sigma$; solve the Anderson impurity model with the interaction $U_{m_1m_2m_3m_4}$ (from cRPA, or parametrised by $U$, $J$); obtain a new $\Sigma$; iterate with $\mu$ adjusted to the total electron count in $\mathcal W$.

### 16.7.2 One-shot versus charge self-consistent

* **One-shot (post-processing):** DFT density and Kohn–Sham potential fixed; only the DMFT loop is iterated. Cheap, transparent, standard for a first study.
* **Charge self-consistent (CSC):** from the DMFT Green's function compute the new density, $n(\mathbf r) = T\sum_{n\mathbf k}\sum_{\nu\nu'}\psi_{\nu\mathbf k}(\mathbf r)G_{\nu'\nu}(\mathbf k,i\omega_n)\psi^*_{\nu'\mathbf k}(\mathbf r)e^{i\omega_n0^+}$, rebuild the Kohn–Sham potential, recompute projectors, repeat (e.g. Haule, Yee and Kim, 2010). CSC matters when correlations redistribute charge between correlated and uncorrelated orbitals (charge-transfer systems, $f$-electron materials, structural relaxation under correlation). For an isolated, nearly unchanged $t_{2g}$ manifold like SrVO3 the difference is usually small.

### 16.7.3 Double counting in DFT+DMFT

The term $\Sigma_{\rm dc}$ in Eq. (16.29) removes the part of the interaction already contained in DFT. The common choices are the derivatives of the energies in Eqs. (16.25) and (16.28), e.g. for FLL without spin polarisation

$$
\Sigma_{\rm dc}^{\rm FLL} = U_{\rm av}\Big(N_d - \tfrac12\Big) - J_{\rm av}\Big(\tfrac{N_d}{2} - \tfrac12\Big),
\tag{16.30}
$$

with $N_d$ either the DFT occupation or the self-consistent DMFT occupation. Because a uniform shift of the correlated levels relative to the ligand levels changes the charge-transfer energy, the double counting controls, e.g., the position of the O $2p$ band relative to the lower Hubbard band in NiO and the $d$ occupation in nickelates. Haule (2015) proposed an "exact" double counting for the case in which the local interaction is screened in a well-defined way; in practice one should treat the double counting as a source of systematic uncertainty and show how results change across FLL, AMF and a fixed-$N_d$ choice.

!!! warning "Common mistake"
    Using a cRPA $U$ computed for a "$d$-only" model (screened by $p\to d$ transitions) inside a "$d$–$dp$" DFT+DMFT calculation with a $d+p$ energy window, where the $p$ electrons are explicitly present. The $U$ then screens too much: $p\to d$ screening is counted once in $U$ and once in the hybridisation. Match the cRPA target space to the DMFT window.

### 16.7.4 What DMFT adds for kagome metals

In AV3Sb5 correlations are moderate and the debated physics is long-wavelength (charge order at the $M$ points, $2\times2$ and its stacking). DMFT captures local renormalisations — orbital-dependent $Z$, Hund's coupling effects across the five V $d$ orbitals — that feed into the effective bandwidth, i.e. into $U/W$ and $V/W$ used in RPA or fRG. A practical route is (i) cRPA for $U$, $J$, $V$; (ii) DMFT (or simpler: an estimate of $Z$) to renormalise the bands; (iii) RPA/fRG on the renormalised model with the static interaction. Each step introduces assumptions that must be stated.

## 16.8 Typical interaction parameters and a practical workflow

### 16.8.1 Orders of magnitude (read with care)

The numbers below are *indicative ranges* collected from widely cited cRPA and constrained-DFT studies; individual papers differ by method, target space, Wannier construction and code. Treat them as sanity checks for your own calculations, not as input values.

| Material | Model | $U$ (eV) | $J$ (eV) | Remarks |
|---|---|---|---|---|
| SrVO3 | V $t_{2g}$ only ("$t_{2g}$–$t_{2g}$") | roughly 3–4 | roughly 0.6–0.7 | static cRPA; $U(\omega)$ rises strongly above a few eV (see Vaugier, Jiang and Biermann, 2012, and references therein) |
| SrVO3 | V $d$ in a $d+p$ window | substantially larger (several eV more) | similar | depends on window |
| NiO | Ni $d$ ($d$–$dp$ or linear response) | roughly 6–8 | roughly 0.9–1 | values of about 8 eV are common in DFT+DMFT studies; linear-response GGA values are similar in magnitude |
| AV3Sb5 | V $d$ (various) | a few eV | below 1 eV | published values vary with the target space and disentanglement; consult the current literature |

!!! warning "Do not copy numbers across models"
    For AV3Sb5 I deliberately do not quote specific values: published cRPA numbers exist, but they differ in target space (V $d$ only, V $d$ + Sb $p$, three-orbital kagome subsets), and the ratio $V/U$ — which decides between bond order and on-site orders in Chapter 17 — is especially model dependent. Your own calculation, done carefully and reported with its definitions, is worth more than any quoted value.

### 16.8.2 A VASP + Wannier90 + cRPA workflow for a kagome metal

The steps below describe the logic; exact tag names, file names and defaults change between VASP versions, so check the VASP wiki and the Wannier90 user guide for the version you run. I name tags only where they are long-standing; verify each one.

**Step 0 — structure and convergence.** Use the experimental structure (or a relaxed one with a documented functional). For CsV3Sb5 the pristine $P6/mmm$ structure is the natural parent. Converge the plane-wave cutoff and $k$ mesh for the DFT bands; check the Fermi surface and the van Hove energies at $M$ against published DFT and ARPES. Decide on spin–orbit coupling: it is small for V $d$ but relevant for Sb $p$; including it doubles the Wannier problem.

**Step 1 — non-self-consistent run with many empty bands.** cRPA needs many unoccupied states (the polarisation converges slowly with the number of bands). Typical practice is several times the number of occupied bands. Converge $U$ with respect to this number.

**Step 2 — Wannier functions.** Through the VASP–Wannier90 interface (`LWANNIER90`) write `.amn`, `.mmn`, `.eig`. Choose projections, e.g. `V:d` (15 orbitals for three V per cell), or `V:d; Sb:p` for a $d+p$ window. Choose `dis_win_min/max` (outer) and `dis_froz_min/max` (frozen) windows: the frozen window should cover $E_F$ and the van Hove points but should not contain more bands than Wannier functions at any $\mathbf k$. Check: interpolated bands vs DFT (both on a path and on a dense mesh at $E_F$), spreads, centres, symmetry of hoppings, and the band-character projections.

**Step 3 — rotate to a symmetry-adapted local frame.** The five V $d$ orbitals of the kagome lattice are naturally expressed in a *local* frame for each sublattice (the three V sites are related by $C_3$). Use local axes (Wannier90 projections accept `z=`, `x=` axes per site) so that the orbital labels and the interaction matrix are the same on the three sites. Without it, $U_{mm'}$ matrices look different on each site and comparisons become error-prone.

**Step 4 — cRPA.** In VASP this is done with the `ALGO = CRPA` family of options (check the wiki for the current variants, e.g. for disentangled bands, and for how the target space is defined from the Wannier projection). The output contains the bare and screened Coulomb matrices $U_{ijkl}$ and $V_{ijkl}$ in the Wannier basis (files such as `UIJKL` and `VIJKL`; check your version) and possibly frequency-dependent data. Request inter-site elements for the nearest V–V pair.

**Step 5 — extract model parameters.** From the four-index tensor compute $\mathcal U$, $\mathcal U'$, $\mathcal J$ (Eq. 16.18), the Slater averages (Eq. 16.19), the nearest-neighbour $V$ (averaged over orbitals or as a matrix), and $U(\omega)$ if available. Report all definitions.

**Step 6 — convergence and sensitivity.** Converge $U$ in $k$ mesh (the cRPA $k$ mesh can be coarser than DFT, but test), number of bands, and the plane-wave cutoff for the response function. Then vary the *method* choices: frozen window, disentanglement scheme (Section 16.4.5), target space. Report a spread, not a single number.

**Step 7 — use the parameters downstream.** For the RPA and fRG studies of Chapters [17](ch17-rpa-instabilities.md) and [18](ch18-functional-rg.md) you need the low-energy model at the van Hove filling: either a 15-orbital V $d$ model or a minimal model (e.g. the three orbitals that dominate the van Hove points), with interactions projected consistently. The ratio $V/U$ and the character of the van Hove states (p-type or m-type, Chapter 17) together decide which instability wins.

### 16.8.3 Pitfalls checklist

1. **Metallic leakage.** If target bands are not cleanly separated, low-energy target transitions may leak into $P_r$, giving an unphysically small (even negative) static $U$. Symptoms: strong dependence on the frozen window; $U(\omega)$ with a pole near $\omega=0$.
2. **Too few empty bands.** $U$ appears too large; converge.
3. **Double counting of screening between target and solver.** Match cRPA target to the model solved (Section 16.7.3 warning).
4. **Wrong average.** Mixing $\mathcal U$ (intra-orbital), $U_{\rm av}$ (Slater) and $\mathcal U'$ (inter-orbital). State which one you report.
5. **Local frame.** Without symmetry-adapted local axes, comparisons between sites and orbitals are wrong.
6. **Spin–orbit and magnetism.** cRPA is usually done in the non-magnetic, sometimes non-relativistic state; state it.
7. **Static vs dynamic.** $U(0)$ underestimates correlations; if you report it, say so.
8. **Structure.** Using a structure in the charge-ordered phase changes the bands and the screening; use the pristine structure for the parent model.
9. **Wannier tails.** Strongly hybridised V $d$ Wannier functions have large Sb tails: bare $U$ is reduced by the orbital spread alone (as in the CuO2 toy, Section 16.2.5).
10. **Units and conventions.** Hoppings in $H = -t\sum c^\dagger c$ versus matrix elements $t = \langle H\rangle$ differ by sign; the sign of $t$ matters for which van Hove point is p-type or m-type.

## 16.9 Worked examples

!!! example "Worked example 1 — screening of a single orbital by a single other orbital"
    Two orbitals on one site: target $d$ and rest $s$, bare interaction $v$ the same for all pairs ($v_{dd} = v_{ss} = v_{ds} = v$), and a static polarisation only in the rest space, $P_r = -\chi_s$ on the $s$ orbital with $\chi_s > 0$. In the two-orbital density basis, $v = v\begin{pmatrix}1&1\\1&1\end{pmatrix}$ and $P_r = \begin{pmatrix}0&0\\0&-\chi_s\end{pmatrix}$.

    *Step 1:* $1 - vP_r = \begin{pmatrix}1 & v\chi_s\\ 0 & 1 + v\chi_s\end{pmatrix}$.

    *Step 2:* its inverse is $\begin{pmatrix}1 & -\frac{v\chi_s}{1+v\chi_s}\\ 0 & \frac{1}{1+v\chi_s}\end{pmatrix}$.

    *Step 3:* $W_r = (1-vP_r)^{-1}v$; the $dd$ element is $v\big(1 - \frac{v\chi_s}{1+v\chi_s}\big) = \frac{v}{1+v\chi_s}$.

    $$
    \boxed{U_d = \frac{v}{1 + v\chi_s}}
    $$

    *Sanity check:* $\chi_s\to0$ gives $U_d\to v$ (no screening); $\chi_s\to\infty$ gives $U_d\to 1/\chi_s\to0$ (perfect metallic screening). For $v = 20$ eV and $\chi_s = 0.2$ eV$^{-1}$ this gives $U_d = 20/5 = 4$ eV — a fivefold reduction typical of the gap between bare and screened $3d$ interactions.

!!! example "Worked example 2 — Dudarev gap of a two-orbital antiferromagnet"
    In the Hartree–Fock limit at large $U_{\rm eff}$, each site has one spin-$\uparrow$ electron in each of two orbitals, occupations $n_\uparrow = (1+m)/2$, $n_\downarrow = (1-m)/2$ per orbital, $m\to1$. By Eq. (16.27), $V_\uparrow = U_{\rm eff}(\tfrac12 - \tfrac{1+m}2) = -U_{\rm eff}m/2$, $V_\downarrow = +U_{\rm eff}m/2$. The splitting of the local levels is $V_\downarrow - V_\uparrow = U_{\rm eff}m$. On the zone boundary where the kinetic energy vanishes, this splitting is the gap: $\Delta = U_{\rm eff}\,m$, where $m$ is the moment *per orbital*. The lab prints the site moment of both orbitals, $m = 1.785$ at $U_{\rm eff} = 8t$, so $m_{\rm orb} = 0.8925$ and $\Delta = 8\times0.8925 = 7.14t$, matching the printed gap $7.142t$.

## Lab 16 — Downfolding, toy cRPA and DFT+U

Run from the repository root:

```bash
python3 code/labs/ch16_ab_initio_downfolding.py
```

It finishes in roughly 13–36 s depending on the machine and checks 25 statements with `assert`. What it does:

* **Part A — Löwdin downfolding of the Emery model.** Builds the three-band CuO2 model, verifies the analytic $t_{pp}=0$ bands, solves $E = H_{\rm eff}(E)$ self-consistently (agreement with exact diagonalisation $2.6\times10^{-15}$ eV), verifies $Z = 1/(1-\partial\Sigma/\partial\omega)$, linearises at $\mu$ (max error 3.1 eV far from $E_F$), and Fourier-transforms the antibonding band into $t$, $t'$, $t''$.
* **Part B — toy cRPA.** With bare $U_d=9$, $U_p=4$, $V_{pd}=1$ eV it computes the orbital-resolved bubble $\chi(\mathbf q, i\nu)$ on a $24\times24$ mesh at $T = 0.05$ eV, separates target (antibonding band) and rest transitions, verifies $W = (1-W_rP_d)^{-1}W_r$, the compressibility sum rule, Hermiticity and positivity, builds the projected Wannier function, and prints bare, cRPA and RPA $U$ and $V$, and $U(i\nu)$.
* **Part C — kagome toy cRPA.** Kagome V sites plus a hexagon-centre Sb site; the three kagome bands are the target; prints $U$, $V$, $V/U$ (bare, cRPA, RPA) and scans the Sb level.
* **Part D — DFT+U.** Verifies Eq. (16.26), the FLL and AMF identities, computes the $d^8$ double-counting energies, and runs self-consistent Hartree–Fock DFT+U on a two-orbital square lattice with checkerboard order for $U_{\rm eff} = 0\dots10t$ in Dudarev and Kanamori+FLL schemes.

!!! tip "Exercises with the lab"
    1. Set $t_{pp} = 0$ in Part A and confirm that $t'$ and $t''$ vanish. Why do they?
    2. In Part B, include the bonding band in the target space (a "$dp$" model with one interacting orbital). How do $U_{\rm cRPA}$ and the $U(i\nu)$ curve change?
    3. In Part C, raise $\varepsilon_{\rm Sb}$ until the Sb band overlaps the target bands. Watch the minimum overlap eigenvalue and the cRPA $U$. At what point does the band-index target definition break down?
    4. In Part D, use the naive mapping $U - J = U_{\rm eff}$ and explain the difference in the gaps from Eq. (16.19).

## Quiz

**Q1 (single answer).** A spin-restricted LDA calculation of NiO above its Néel temperature gives a metal. The main reason is:

- **A.** LDA overestimates the lattice constant
- **B.** a single Slater determinant without symmetry breaking cannot describe a paramagnetic Mott/charge-transfer insulator
- **C.** the O $2p$ bands are too narrow
- **D.** spin–orbit coupling is missing

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Paramagnetic NiO has fluctuating local moments and a charge gap.
    2. A Kohn–Sham determinant with equal spin-up and spin-down occupations puts the $e_g$ electrons into partially filled bands — a metal.
    3. The derivative-discontinuity and self-interaction errors (Section 16.1.2) make this worse, but the structural reason is B.
    4. A, C and D are at most small corrections.

**Q2 (single answer).** In cRPA, which transitions are removed from the polarisation used to compute $W_r$?

- **A.** all transitions involving any target band
- **B.** transitions with both initial and final states in the target bands
- **C.** transitions with energy below a cutoff
- **D.** interband transitions only

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $P_d$ contains only target→target transitions; Eq. (16.15) uses $P_r = P - P_d$.
    2. Transitions between target and rest bands change the target electron number, which the model cannot describe, so they must screen $U$ — A is wrong.
    3. C and D are not the definition; a target→target transition can be interband (e.g. between two $t_{2g}$ bands).

**Q3 (multiple answers).** Which statements about the identity $W = (1-W_rP_d)^{-1}W_r$ are true?

- **A.** it follows from $W^{-1} = v^{-1} - P_r - P_d$
- **B.** it holds only in the static limit
- **C.** it means the model solver, if it were RPA, would reproduce the full RPA $W$
- **D.** it requires the target bands to be isolated

??? success "Answer and line-by-line reasoning"
    **A and C.**

    1. A is the proof in Section 16.4.2.
    2. The algebra holds at every frequency, so B is false.
    3. C is the physical meaning: no screening is double counted.
    4. D is false: the identity holds for any split $P = P_r + P_d$; isolation matters only for *defining* the split unambiguously.

**Q4 (single answer).** In Löwdin downfolding, the quantity $Z = 1/(1 - \partial\Sigma/\partial E)$ equals:

- **A.** the quasiparticle weight of the interacting model
- **B.** the weight of the eigenvector in the target ($P$) space
- **C.** the hybridisation strength
- **D.** the ratio of bandwidths

??? success "Answer and line-by-line reasoning"
    **B.**

    1. From $\psi_Q = (E-H_{QQ})^{-1}H_{QP}\psi_P$, the $Q$ norm is $-\psi_P^\dagger\Sigma'\psi_P$.
    2. Normalisation gives $|\psi_P|^2(1-\Sigma') = 1$ for a one-dimensional $P$.
    3. It is the one-body analogue of a quasiparticle weight, but not that of an interacting model, so A is wrong.

**Q5 (multiple answers).** The Dudarev correction $\frac{U-J}{2}\sum_\sigma{\rm Tr}[n^\sigma - n^\sigma n^\sigma]$ vanishes when:

- **A.** $n^\sigma$ is idempotent
- **B.** all eigenvalues of $n^\sigma$ are 0 or 1
- **C.** all occupations equal $\tfrac12$
- **D.** $U = J$

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. Idempotent means $n^2 = n$, so the trace vanishes; A and B say the same thing.
    2. At $n = \tfrac12$ the penalty is *maximal*, $(U-J)/8$ per spin-orbital, so C is false.
    3. If $U = J$ the prefactor vanishes, so D is true (and physically odd: it is why "$U_{\rm eff}$" is the only parameter).

**Q6 (multiple answers).** Which statements about double counting are correct?

- **A.** FLL equals the exact interaction energy for integer orbital occupations
- **B.** AMF equals the interaction energy of uniformly occupied orbitals
- **C.** FLL and AMF coincide for any occupation
- **D.** for a $d^8$ high-spin shell with $U=8$, $J=0.9$ eV the AMF energy exceeds FLL by 4.26 eV

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A is Eq. (16.25), B is Eq. (16.28).
    2. They differ in general, so C is false.
    3. D is the lab's number, $216.560 - 212.300 = 4.260$ eV (Problem 16.4 derives it).

**Q7 (single answer).** On the imaginary-frequency axis the partially screened $U(i\nu)$:

- **A.** oscillates
- **B.** decreases monotonically to zero
- **C.** increases monotonically to the bare value
- **D.** is constant

??? success "Answer and line-by-line reasoning"
    **C.**

    1. $W_r(i\nu) - v = \int_0^\infty\frac{d\omega'}{\pi}{\rm Im}W_r(\omega')\frac{2\omega'}{\nu^2+\omega'^2}$ with ${\rm Im}W_r\le0$.
    2. Each term is negative and shrinks as $\nu$ grows.
    3. The lab shows $3.677\to4.866$ eV against a bare $4.873$ eV.

**Q8 (single answer).** When projecting Bloch states onto trial orbitals, the smallest eigenvalue of $S(\mathbf k) = A^\dagger A$ over the Brillouin zone approaches zero. This means:

- **A.** the Wannier functions are maximally localised
- **B.** some trial orbital has almost no weight in the chosen bands at some $\mathbf k$, and Löwdin orthonormalisation becomes ill-defined
- **C.** the bands are metallic
- **D.** spin–orbit coupling is strong

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $U = AS^{-1/2}$ needs $S$ invertible.
    2. A near-zero eigenvalue means a combination of trial orbitals is (almost) orthogonal to the band space.
    3. The fix is to change the projections, the band window, or to disentangle.

**Q9 (single answer).** In linear-response DFT+U, the Hubbard $U$ is:

- **A.** $\chi - \chi_0$
- **B.** $\chi_0^{-1} - \chi^{-1}$
- **C.** $\chi^{-1}$
- **D.** the derivative of the Kohn–Sham gap

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\chi^{-1}$ is the full curvature, $\chi_0^{-1}$ the band (non-self-consistent) curvature.
    2. Their difference is the Hartree–xc curvature, the spurious term a $+U$ cancels.

**Q10 (single answer).** You compute $U$ by cRPA for a "$d$-only" model of a charge-transfer oxide (target = $d$-like bands), then use it in DFT+DMFT with a $d+p$ window. What goes wrong?

- **A.** nothing
- **B.** $p\to d$ screening is counted twice, so correlations are underestimated
- **C.** $U$ is too large
- **D.** the double counting vanishes

??? success "Answer and line-by-line reasoning"
    **B.**

    1. In the $d$-only cRPA, $p\to d$ transitions are in $P_r$ and screen $U$.
    2. In a $d+p$ DMFT window the $p$ states are explicit and screen again through hybridisation.
    3. $U$ should be computed for a $d$–$dp$ target instead (larger value).

**Q11 (multiple answers).** In the lab's kagome toy model the cRPA reduction of $U$ is only about 1%. Which reasons apply?

- **A.** only one screening band, fully occupied
- **B.** that band lies about $2.5t$ below the target bands
- **C.** the Sb–V hybridisation is weak
- **D.** cRPA always gives small reductions

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. Screening needs transitions with large matrix elements and small energy denominators.
    2. One filled band at $2.5t$ distance with $t_{\rm SV} = 0.3t$ gives little of either.
    3. D is false: in real transition-metal compounds the cRPA $U$ is several times smaller than the bare value; the lab's scan shows the reduction growing as the gap closes.

## Practice problems

### Problem 16.1 — Löwdin for a two-level problem  (difficulty: ★☆☆)

A $d$ level at $0$ couples with $V = 1.5$ eV to a $p$ level at $-\Delta = -3$ eV. (a) Find the exact upper eigenvalue. (b) Show that the self-consistent Löwdin equation gives the same value. (c) Compare with second-order perturbation theory. (d) Compute $Z$ from Eq. (16.12) and verify that it equals the $d$ weight.

??? success "Solution (line by line)"
    1. $H = \begin{pmatrix}0 & V\\ V & -\Delta\end{pmatrix}$; eigenvalues $E_\pm = -\tfrac\Delta2 \pm\sqrt{\tfrac{\Delta^2}{4} + V^2}$.
    2. Numbers: $E_+ = -1.5 + \sqrt{2.25 + 2.25} = -1.5 + 2.1213 = 0.6213$ eV.
    3. Löwdin: $H_{\rm eff}(E) = 0 + V^2/(E+\Delta)$; solve $E(E+\Delta) = V^2$, i.e. $E^2 + 3E - 2.25 = 0$.
    4. Positive root: $E = (-3 + \sqrt{9+9})/2 = 0.6213$ eV — identical, as it must be (the partitioning is exact).
    5. Second order: $E\approx V^2/\Delta = 0.75$ eV, 21% too high, because $V/\Delta = 0.5$ is not small.
    6. $\Sigma(E) = V^2/(E+\Delta)$, $\Sigma'(E) = -V^2/(E+\Delta)^2 = -2.25/3.6213^2 = -0.17157$.
    7. $Z = 1/(1 + 0.17157) = 0.85355$.
    8. Eigenvector: $\psi_p = V\psi_d/(E+\Delta) = 0.41421\,\psi_d$, so the $d$ weight is $1/(1+0.41421^2) = 1/1.17157 = 0.85355$.

    $$
    \boxed{E_+ = 0.6213\ \text{eV},\quad Z = |\psi_d|^2 = 0.8536}
    $$

    *Sanity check:* $\Delta\to\infty$ gives $E_+\to V^2/\Delta\to0$ and $Z\to1$.

### Problem 16.2 — Bare $U$ of an extended Wannier function  (difficulty: ★★☆)

The lab's CuO2 Wannier function has weight $w_d = 0.697$ on Cu $d$ and, to a good approximation, the remaining $0.303$ spread equally over the four nearest O $p$ orbitals. Bare interactions: $U_d = 9$, $U_p = 4$, $V_{pd} = 1$ eV between a Cu and its nearest O, all others zero. Estimate the bare on-site $U$ of the one-band model, neglecting off-diagonal (overlap) densities.

??? success "Solution (line by line)"
    1. With density-like weights $w_i$ on orbitals $i$, $U \approx\sum_{ij}w_iw_jv_{ij}$.
    2. $d$–$d$: $w_d^2U_d = 0.697^2\times9 = 0.4858\times9 = 4.372$ eV.
    3. $p$–$p$ on the same O: four oxygens, each $w_p = 0.303/4 = 0.0758$: $4\times0.0758^2\times4 = 0.092$ eV.
    4. $d$–$p$: both orderings, all four O are nearest neighbours of the central Cu: $2\times0.697\times0.303\times1 = 0.422$ eV.
    5. Sum: $4.372 + 0.092 + 0.422 = 4.886$ eV.

    $$
    \boxed{U_{\rm bare}\approx 4.89\ \text{eV}}
    $$

    *Sanity check:* the lab computes $4.873$ eV with the full Wannier function; the 0.3% difference comes from the tails beyond the nearest O. The spread of the orbital alone almost halves $U$ relative to $U_d = 9$ eV.

### Problem 16.3 — cRPA identity in a two-orbital model  (difficulty: ★★☆)

Two orbitals ($d$ target, $s$ rest) with uniform bare interaction $v$ (all four matrix elements equal), static polarisations $P_r = {\rm diag}(0,-\chi_s)$ and $P_d = {\rm diag}(-\chi_d,0)$. Compute $W_{dd}$ directly from $W = (1-vP)^{-1}v$ and via cRPA, and show they agree.

??? success "Solution (line by line)"
    1. $vP = -v\begin{pmatrix}\chi_d & \chi_s\\ \chi_d & \chi_s\end{pmatrix}$, so $1 - vP = \begin{pmatrix}1+v\chi_d & v\chi_s\\ v\chi_d & 1+v\chi_s\end{pmatrix}$.
    2. Determinant: $(1+v\chi_d)(1+v\chi_s) - v^2\chi_d\chi_s = 1 + v\chi_d + v\chi_s$.
    3. Inverse first row: $\frac{1}{\det}(1+v\chi_s,\ -v\chi_s)$.
    4. Multiply by $v\begin{pmatrix}1&1\\1&1\end{pmatrix}$: $W_{dd} = \frac{v(1+v\chi_s - v\chi_s)}{\det} = \frac{v}{1+v(\chi_d+\chi_s)}$.
    5. cRPA: from Worked example 1, $W_{r,dd} = u = v/(1+v\chi_s)$.
    6. Screening by the target only acts on the $d$ orbital: $W_{dd} = u/(1+u\chi_d)$.
    7. Substitute: $\frac{v/(1+v\chi_s)}{1 + v\chi_d/(1+v\chi_s)} = \frac{v}{1+v\chi_s+v\chi_d}$.

    $$
    \boxed{W_{dd} = \frac{v}{1+v(\chi_d+\chi_s)}\ \text{by both routes}}
    $$

    *Sanity check:* screening adds in the denominator; $\chi_d = 0$ recovers $U = W_{r,dd}$.

### Problem 16.4 — FLL, AMF and the Dudarev penalty for $d^8$  (difficulty: ★★☆)

For $N_\uparrow = 5$, $N_\downarrow = 3$, $U = 8$ eV, $J = 0.9$ eV and $l = 2$: (a) compute $E^{\rm FLL}_{\rm dc}$ and $E^{\rm AMF}_{\rm dc}$; (b) compute the Dudarev penalty for uniform occupations and compare with $E^{\rm AMF} - E^{\rm FLL}$.

??? success "Solution (line by line)"
    1. FLL, Eq. (16.25): $\frac U2N(N-1) = 4\times8\times7 = 224$; $\frac J2\sum_\sigma N_\sigma(N_\sigma-1) = 0.45\times(20+6) = 11.7$; $E^{\rm FLL} = 212.300$ eV.
    2. AMF, Eq. (16.28): $\frac U2N^2 = 256$; $\frac{U+2lJ}{2(2l+1)} = \frac{8+3.6}{10} = 1.16$; $\sum N_\sigma^2 = 25 + 9 = 34$; $E^{\rm AMF} = 256 - 39.44 = 216.560$ eV.
    3. Difference: $4.260$ eV.
    4. Uniform occupations: $n_\uparrow = 5/5 = 1$, $n_\downarrow = 3/5 = 0.6$.
    5. Dudarev: $\frac{U-J}2\sum(n-n^2) = 3.55\times[5\times0 + 5\times(0.6-0.36)] = 3.55\times1.2 = 4.260$ eV.

    $$
    \boxed{E^{\rm AMF}-E^{\rm FLL} = 4.260\ \text{eV} = E_U^{\rm Dudarev}(\text{uniform})}
    $$

    *Sanity check:* consistent with Eq. (16.26): $E_{\rm int} - E^{\rm FLL}$ is the Dudarev term, and at uniform occupations $E_{\rm int} = E^{\rm AMF}$. The lab prints the same three numbers.

### Problem 16.5 — Dudarev potential and maximal penalty  (difficulty: ★☆☆)

Show that the Dudarev penalty per spin-orbital is maximal at $n = \tfrac12$ and find its value, then find the level splitting between a fully occupied and an empty orbital.

??? success "Solution (line by line)"
    1. $e(n) = \frac{U_{\rm eff}}{2}(n - n^2)$; $e'(n) = \frac{U_{\rm eff}}{2}(1-2n) = 0$ at $n=\tfrac12$.
    2. $e''<0$, so it is a maximum: $e(\tfrac12) = \frac{U_{\rm eff}}{2}\cdot\frac14 = U_{\rm eff}/8$.
    3. Potential, Eq. (16.27): $V(n) = U_{\rm eff}(\tfrac12 - n)$.
    4. $V(1) = -U_{\rm eff}/2$, $V(0) = +U_{\rm eff}/2$.

    $$
    \boxed{e_{\max} = U_{\rm eff}/8,\qquad V(0) - V(1) = U_{\rm eff}}
    $$

    *Sanity check:* this is the Mott–Hubbard splitting $U$ of the atomic limit with $J$ subtracted.

### Problem 16.6 — Linear response $U$ in a one-site model  (difficulty: ★☆☆)

Take $E(n) = \frac a2n^2 + \frac b2n^2 + \alpha n$ with $a,b>0$, where $a$ is the band curvature and $b$ the Hartree–xc curvature. Compute $\chi_0$ (only $a$ responds) and $\chi$ and show $U = \chi_0^{-1} - \chi^{-1} = b$.

??? success "Solution (line by line)"
    1. Full minimisation: $(a+b)n + \alpha = 0$, so $\chi = dn/d\alpha = -1/(a+b)$.
    2. Bare (non-self-consistent): the Hartree–xc potential is frozen, $an + \alpha = 0$, so $\chi_0 = -1/a$.
    3. $\chi_0^{-1} - \chi^{-1} = -a + (a+b) = b$.

    $$
    \boxed{U = b}
    $$

    *Sanity check:* $|\chi| < |\chi_0|$ because the interaction stiffens the response; $U>0$.

### Problem 16.7 — Frequency dependence in a single-pole model  (difficulty: ★★☆)

Let the rest-space dielectric function be $\epsilon_r(i\nu) = 1 + \frac{\omega_p^2}{\nu^2 + \omega_0^2}$, with $W_r = v/\epsilon_r$. Take $v = 20$ eV, $\omega_0 = 5$ eV, $\omega_p = 15$ eV. Compute $U(0)$, $U(i\cdot15\ \text{eV})$, $U(i\infty)$ and show monotonic growth.

??? success "Solution (line by line)"
    1. $W_r(i\nu) = v\frac{\nu^2+\omega_0^2}{\nu^2+\omega_0^2+\omega_p^2}$.
    2. $\nu = 0$: $20\times\frac{25}{250} = 2.0$ eV.
    3. $\nu = 15$ eV: $20\times\frac{250}{475} = 10.53$ eV.
    4. $\nu\to\infty$: $20$ eV.
    5. $\partial_\nu W_r = v\frac{2\nu\,\omega_p^2}{(\nu^2+\omega_0^2+\omega_p^2)^2}\ge0$.

    $$
    \boxed{U(0) = 2.0,\ U(15i) = 10.5,\ U(i\infty) = 20\ \text{eV}}
    $$

    *Sanity check:* a static $U(0)$ misses that half of the bare interaction is restored at the scale of the bandwidth of the screening excitations.

### Problem 16.8 — Kanamori and Slater averages for an $e_g$ shell  (difficulty: ★★☆)

In the Kanamori parametrisation for $M=2$ orbitals ($U_{mm} = U$, $U_{mm'} = U - 2J$, $J_{mm'} = J$ for $m\ne m'$), compute $U_{\rm av}$, $U_{\rm av} - J_{\rm av}$ and $J_{\rm av}$, and explain the lab's mapping $U_{\rm eff} = U - 3J$.

??? success "Solution (line by line)"
    1. $U_{\rm av} = \frac14(2U + 2(U-2J)) = U - J$.
    2. $U_{\rm av} - J_{\rm av} = \frac12\sum_{m\ne m'}(U_{mm'} - J_{mm'})/1 = (U - 2J) - J = U - 3J$ (there are $M(M-1) = 2$ terms, each $U-3J$).
    3. $J_{\rm av} = (U-J) - (U-3J) = 2J$.

    $$
    \boxed{U_{\rm av} = U-J,\quad J_{\rm av} = 2J,\quad U_{\rm eff} = U_{\rm av}-J_{\rm av} = U-3J}
    $$

    *Sanity check:* the lab's Kanamori+FLL gaps equal the Dudarev gaps only with $U - 3J = U_{\rm eff}$; with $U - J = U_{\rm eff}$ they are smaller ($5.403t$ versus $7.142t$ at $U_{\rm eff} = 8t$).

## Research project — Honest ab initio $U$, $J$ and $V$ for kagome metals

!!! info "At a glance"
    - **Question:** How large are the partially screened on-site $U$, Hund's $J$ and nearest-neighbour $V$ in AV3Sb5, CsTi3Bi5 and ScV6Sn6, how sensitive are they to the target space and disentanglement scheme, and does the uncertainty change the RPA/fRG verdict on the leading instability?
    - **Test beds:** CsV3Sb5, KV3Sb5, RbV3Sb5; CsTi3Bi5 (no charge order in the same structure type); ScV6Sn6.
    - **Methods:** DFT (VASP or another code with a cRPA implementation), Wannier90 with disentanglement, cRPA with several target definitions, downstream RPA (Chapter 17) and TU-FRG (Chapter 18).
    - **Compute:** moderate to large: cRPA with many empty bands on a mid-sized cluster; the downstream RPA runs on a workstation.
    - **Target journals:** Physical Review B, Physical Review Materials, npj Computational Materials.

### Why it matters

Kagome-metal theory (Chapters [17](ch17-rpa-instabilities.md), [18](ch18-functional-rg.md), [19](ch19-density-waves.md), [29](ch29-kagome-metals.md)) predicts competing bond order, loop currents, charge and spin density waves and unconventional superconductivity, with the winner depending on $V/U$ and $J/U$ and on the p-type or m-type character of the van Hove points. The ratios are usually chosen by hand. A careful, reproducible ab initio estimate with error bars turns a phase diagram into a prediction.

### The open question

Before starting, **search the latest arXiv literature** for cRPA and constrained-DFT studies of AV3Sb5 and related kagome compounds; several exist, and the question is no longer "what is $U$" but "how robust are the ratios and what do they imply". Specifically: (i) is $V/U$ for the V $d$ orbitals forming the van Hove points large enough to stabilise bond order in RPA/fRG, given the uncertainty? (ii) How does the answer differ between CsV3Sb5 and CsTi3Bi5?

### Plan, step by step

1. Reproduce the DFT band structure and the van Hove energies for CsV3Sb5; compare with published DFT and ARPES.
2. Build three Wannier models: (A) 15 V $d$ orbitals; (B) V $d$ + Sb $p$; (C) a minimal model of the orbitals dominating the van Hove points. Use symmetry-adapted local frames.
3. Run cRPA for each, with at least two disentanglement schemes where possible; converge in bands and $k$ mesh.
4. Extract $\mathcal U$, $\mathcal U'$, $\mathcal J$, $V_{\rm NN}$ (matrix and averages), and $U(\omega)$.
5. Project interactions onto the van Hove states (as in the lab of Chapter 18) to obtain the effective patch couplings.
6. Feed models (A) and (C) into the multi-orbital RPA of Chapter 17 and, if available, a TU-FRG; map the leading instability across the uncertainty range.
7. Repeat for CsTi3Bi5 and ScV6Sn6 and compare.

### What makes it publishable

A clear statement of what is new compared with the existing literature (which you must check first), quantified uncertainties on the ratios, and a downstream consequence: "within the ab initio uncertainty, the leading weak-coupling instability is X in CsV3Sb5 and Y in CsTi3Bi5". Publication is not guaranteed; a negative result (the ratios are too uncertain to decide) is still useful if documented carefully.

### Risks, controls and how to know you are wrong

* **Risk:** metallic leakage makes $U$ unphysically small. *Control:* vary the frozen window; check $U(\omega)$ near $\omega=0$.
* **Risk:** model (C) misses screening by the other V $d$ orbitals. *Control:* compare its interactions with model (A) projected onto the same states.
* **Risk:** the downstream RPA verdict depends on things other than $U$, $V$ (e.g. the exact filling). *Control:* scan the filling around the van Hove points.
* **You are wrong if** your $U$ changes by more than its quoted uncertainty when you change a convergence parameter, or if your interpolated bands do not reproduce DFT at $E_F$.

### Starting point in this repository

`code/labs/ch16_ab_initio_downfolding.py` contains a working, transparent implementation of the polarisation with target exclusion, projected Wannier functions and the projection of $W_r$ onto them; use it to test your understanding of every step on small models before running the production calculation. `code/labs/ch17_rpa_instabilities.py` and `code/labs/ch18_functional_rg.py` take the resulting parameters.

## Further reading

* N. Marzari and D. Vanderbilt, *Phys. Rev. B* **56**, 12847 (1997) — maximally localised Wannier functions.
* I. Souza, N. Marzari and D. Vanderbilt, *Phys. Rev. B* **65**, 035109 (2001) — disentanglement.
* N. Marzari, A. A. Mostofi, J. R. Yates, I. Souza and D. Vanderbilt, *Rev. Mod. Phys.* **84**, 1419 (2012) — review.
* G. Pizzi et al., *J. Phys.: Condens. Matter* **32**, 165902 (2020) — Wannier90 v3.
* F. Aryasetiawan, M. Imada, A. Georges, G. Kotliar, S. Biermann and A. I. Lichtenstein, *Phys. Rev. B* **70**, 195104 (2004) — cRPA.
* F. Aryasetiawan, K. Karlsson, O. Jepsen and U. Schönberger, *Phys. Rev. B* **74**, 125106 (2006) — cRPA versus constrained LDA.
* T. Miyake, F. Aryasetiawan and M. Imada, *Phys. Rev. B* **80**, 155134 (2009) — cRPA for entangled bands.
* E. Şaşıoğlu, C. Friedrich and S. Blügel, *Phys. Rev. B* **83**, 121101(R) (2011) — weighted cRPA.
* L. Vaugier, H. Jiang and S. Biermann, *Phys. Rev. B* **86**, 165105 (2012) — Hubbard $U$ and Hund's $J$ across transition-metal oxides.
* M. Imada and T. Miyake, *J. Phys. Soc. Jpn.* **79**, 112001 (2010) — review of downfolding.
* P. Werner and A. J. Millis, *Phys. Rev. Lett.* **104**, 146401 (2010); M. Casula, A. Rubtsov and S. Biermann, *Phys. Rev. B* **85**, 035115 (2012) — frequency-dependent $U$.
* V. I. Anisimov and O. Gunnarsson, *Phys. Rev. B* **43**, 7570 (1991); M. Cococcioni and S. de Gironcoli, *Phys. Rev. B* **71**, 035105 (2005); I. Timrov, N. Marzari and M. Cococcioni, *Phys. Rev. B* **98**, 085127 (2018) — constrained and linear-response $U$.
* V. I. Anisimov, J. Zaanen and O. K. Andersen, *Phys. Rev. B* **44**, 943 (1991); A. I. Liechtenstein, V. I. Anisimov and J. Zaanen, *Phys. Rev. B* **52**, R5467 (1995); S. L. Dudarev et al., *Phys. Rev. B* **57**, 1505 (1998); M. T. Czyżyk and G. A. Sawatzky, *Phys. Rev. B* **49**, 14211 (1994) — DFT+U and double counting.
* B. Himmetoglu, A. Floris, S. de Gironcoli and M. Cococcioni, *Int. J. Quantum Chem.* **114**, 14 (2014) — DFT+U review.
* V. I. Anisimov, A. I. Poteryaev, M. A. Korotin, A. O. Anokhin and G. Kotliar, *J. Phys.: Condens. Matter* **9**, 7359 (1997) — first LDA+DMFT.
* G. Kotliar, S. Y. Savrasov, K. Haule, V. S. Oudovenko, O. Parcollet and C. A. Marianetti, *Rev. Mod. Phys.* **78**, 865 (2006) — DFT+DMFT review.
* B. Amadon et al., *Phys. Rev. B* **77**, 205112 (2008) — projected local orbitals; K. Haule, C.-H. Yee and K. Kim, *Phys. Rev. B* **81**, 195107 (2010) — charge self-consistent DFT+DMFT; K. Haule, *Phys. Rev. Lett.* **115**, 196403 (2015) — exact double counting.
* E. Pavarini, S. Biermann, A. Poteryaev, A. I. Lichtenstein, A. Georges and O. K. Andersen, *Phys. Rev. Lett.* **92**, 176403 (2004) — LDA+DMFT for $d^1$ perovskites; A. Sekiyama et al., *Phys. Rev. Lett.* **93**, 156402 (2004) — bulk-sensitive photoemission of SrVO3/CaVO3.
* E. Pavarini, I. Dasgupta, T. Saha-Dasgupta, O. Jepsen and O. K. Andersen, *Phys. Rev. Lett.* **87**, 047003 (2001) — material dependence of $t'$ in cuprates.
* V. J. Emery, *Phys. Rev. Lett.* **58**, 2794 (1987); J. Zaanen, G. A. Sawatzky and J. W. Allen, *Phys. Rev. Lett.* **55**, 418 (1985).
* J. P. Perdew, R. G. Parr, M. Levy and J. L. Balduz, *Phys. Rev. Lett.* **49**, 1691 (1982) — derivative discontinuity.
* P.-O. Löwdin, *J. Chem. Phys.* **19**, 1396 (1951) — partitioning.
* R. M. Martin, L. Reining and D. M. Ceperley, *Interacting Electrons* (Cambridge University Press, 2016).
* The Jülich *Autumn School on Correlated Electrons* lecture-note volumes (E. Pavarini et al., eds.) — free, detailed chapters on Wannier functions, cRPA and DFT+DMFT.
