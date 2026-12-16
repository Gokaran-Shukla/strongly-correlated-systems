# Chapter 32 — Spectroscopy of correlated matter: ARPES, STM, optics, RIXS, neutrons

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch32-spectroscopy/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch32-spectroscopy/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive what each major probe measures — the one-particle spectral function $A(\mathbf k,\omega)$, the local density of states, the current-current correlator, the dynamical spin structure factor $S(\mathbf q,\omega)$, local fields and relaxation rates, and Fermi-surface areas — from linear response and Fermi's golden rule.
    - Extract self-energies from ARPES by momentum- and energy-distribution-curve analysis, and read kinks as electron-boson coupling, with Kramers-Kronig consistency.
    - Compute quasiparticle interference for a lattice impurity exactly with the T-matrix, and explain the sublattice interference of kagome van Hove states.
    - Use optical sum rules to quantify correlations through the kinetic-energy ratio and spectral-weight transfer, and check them on an exact-diagonalisation cluster.
    - Know what RIXS, inelastic neutrons, μSR, NMR and quantum oscillations measure and what each has told us about kagome metals such as AV3Sb5, FeGe and Co3Sn2S2.

**Prerequisites:** Chapters [3](ch03-greens-functions.md), [4](ch04-linear-response.md), [5](ch05-fermi-liquid.md), [10](ch10-exact-diagonalisation.md); helpful: [22](ch22-quantum-magnetism.md), [29](ch29-kagome-metals.md) · **Lab:** `code/labs/ch32_spectroscopy.py` · **Test beds:** kagome AV3Sb5, FeSn/CoSn, Fe3Sn2, Co3Sn2S2, herbertsmithite; cuprates, iron pnictides, Sr2RuO4 as reference cases.

Theory meets experiment through response functions. Every probe in this chapter couples weakly to the sample, so it measures a correlation function of the unperturbed system — and the art is to know *which* correlation function, at which momenta and energies, and with which matrix elements. A computational physicist who knows this can turn a DFT+DMFT or RPA calculation into a predicted spectrum and can tell when an experimental claim is model independent and when it is not.

Conventions: $\hbar=k_B=1$ in derivations (restored for numbers); energies measured from the chemical potential; scslib's kagome model $H=-t\sum c^\dagger c$, $t>0$, flat band at $+2t$, van Hove points at $M$ at $E=0$ and $E=-2t$.

## 32.1 One map for all probes

Write the probe-sample coupling as $H'=\sum_{\mathbf q}g_{\mathbf q}(t)\,\hat O_{\mathbf q}^\dagger+{\rm h.c.}$, where $\hat O$ is a sample operator. Fermi's golden rule gives the transition rate for energy transfer $\omega$ and momentum transfer $\mathbf q$:

$$
\Gamma(\mathbf q,\omega)=2\pi|g_{\mathbf q}|^2\sum_{i,f}\frac{e^{-\beta E_i}}{Z}\,|\langle f|\hat O_{\mathbf q}|i\rangle|^2\,\delta(\omega-E_f+E_i)
=|g_{\mathbf q}|^2\,S_O(\mathbf q,\omega),
\tag{32.1}
$$

which defines the dynamical structure factor of $\hat O$. The fluctuation-dissipation theorem ([Chapter 4](ch04-linear-response.md)) relates it to the imaginary part of the retarded susceptibility, $S_O(\mathbf q,\omega)=\frac{2}{1-e^{-\beta\omega}}\chi_O''(\mathbf q,\omega)$. The probes differ by $\hat O$:

| probe | operator $\hat O$ | measures | resolution (typical) |
|---|---|---|---|
| ARPES | $c_{\mathbf k\sigma}$ (removes an electron) | $A(\mathbf k,\omega)f(\omega)$ times matrix elements | 1-20 meV, 0.005 Å$^{-1}$ |
| STM ($dI/dV$) | $c_\sigma(\mathbf r)$ at the tip position | LDOS $\rho(\mathbf r,\omega)$ | sub-meV at low $T$, atomic in space |
| optics | current $j_x(\mathbf q\to0)$ | $\mathrm{Re}\,\sigma(\omega)$ | $\mu$eV to eV, $q\approx0$ |
| INS | spin density $S^\alpha_{\mathbf q}$ (and nuclear density) | $S^{\alpha\beta}(\mathbf q,\omega)$ | 0.01-10 meV, whole BZ |
| RIXS | effective $\sum e^{i\mathbf q\cdot\mathbf r}d^\dagger(\ldots)d$ via a core hole | charge, orbital, spin, lattice excitations | 20-100 meV, limited $\mathbf q$ |
| μSR, NMR | local field at the muon or nucleus | static moments; $\chi''(\mathbf q,\omega\to0)$ summed over $\mathbf q$ | — |
| quantum oscillations | free energy in a field | extremal FS areas, $m^*$, Berry phase | — |

ARPES and STM measure *one-particle* quantities; optics, neutrons and RIXS measure *two-particle* quantities (particle-hole pairs, spin flips); NMR and μSR are local and low-frequency.

## 32.2 ARPES

### 32.2.1 The sudden approximation

A photon of energy $h\nu$ excites an electron from the sample into a free-electron final state with kinetic energy $E_{\rm kin}$ and in-plane momentum

$$
k_\parallel=\frac{\sqrt{2mE_{\rm kin}}}{\hbar}\sin\theta\ \approx\ 0.5123\,\sqrt{E_{\rm kin}[\mathrm{eV}]}\,\sin\theta\ \ \text{Å}^{-1},
\tag{32.2}
$$

conserved modulo a reciprocal-lattice vector because the surface is translationally invariant in-plane. In the **sudden approximation** the photoelectron leaves before the remaining $N-1$ electrons relax, so the final state factorises: $|f\rangle=a^\dagger_{\mathbf p}|m^{N-1}\rangle$ with $a^\dagger_{\mathbf p}$ creating the outgoing electron. With $H_{\rm int}=\sum_{\mathbf p\mathbf k}M_{\mathbf p\mathbf k}\,a^\dagger_{\mathbf p}c_{\mathbf k}$ (dipole coupling of the photon field), Fermi's golden rule gives

$$
I(\mathbf k,E_{\rm kin})\propto\sum_{m,i}\frac{e^{-\beta E_i}}{Z}\,|M_{\mathbf p\mathbf k}|^2\,|\langle m^{N-1}|c_{\mathbf k}|i^N\rangle|^2\,\delta\big(E_{\rm kin}+\Phi+E_m^{N-1}-E_i^N-h\nu\big).
$$

Define $\omega=E_{\rm kin}+\Phi-h\nu$ (binding energy, negative below $E_F$). The sum over $m$ is the electron-removal part of the spectral function:

$$
\boxed{I(\mathbf k,\omega)=I_0(\mathbf k,h\nu,\boldsymbol\epsilon)\,f(\omega)\,A(\mathbf k,\omega)}\ \otimes\ R(\Delta\omega,\Delta k)+B,
\tag{32.3}
$$

with $A=-\frac1\pi\mathrm{Im}\,G^R$, $f$ the Fermi function, $I_0\propto|M|^2$, a resolution function $R$ and a background $B$. The identity $\sum_m|\langle m|c_{\mathbf k}|i\rangle|^2\delta(\omega-E_i+E_m)=A(\mathbf k,\omega)f(\omega)$ (thermally averaged) follows from the Lehmann representation of [Chapter 3](ch03-greens-functions.md).

!!! warning "What the sudden approximation does not cover"
    At low photon energy the photoelectron is slow and interacts with the hole it leaves behind; satellites and intensities then change. Final-state effects broaden $k_\perp$ (the photoelectron has a short escape depth), so $k_z$ is ill-defined in 3D materials and the measured spectrum is a $k_z$-average weighted by the final-state lifetime. Photon-energy scans determine $k_z$ only approximately, using an "inner potential" $V_0$ fitted to the periodicity.

### 32.2.2 Matrix elements

$M_{\mathbf p\mathbf k}\propto\langle\mathbf p|\boldsymbol\epsilon\cdot\hat{\mathbf p}|\phi_{\mathbf k}\rangle$ depends on photon polarisation $\boldsymbol\epsilon$, photon energy and the orbital character of the initial state. With the detector in a mirror plane of the crystal, the final plane wave is even under the mirror; the matrix element is non-zero only if $\boldsymbol\epsilon\cdot\hat{\mathbf p}\,|\phi\rangle$ is even, so an orbital odd under the mirror is seen only with polarisation odd (perpendicular to the plane). Polarisation switching therefore maps orbital character — e.g. separating V $d_{xz/yz}$ from $d_{xy}/d_{x^2-y^2}$ in AV3Sb5. On multi-sublattice lattices like kagome, interference between sublattices adds a $\mathbf k$-dependent structure factor $|\sum_a u_a(\mathbf k)e^{-i\mathbf k\cdot\mathbf r_a}|^2$ that can suppress a band in whole BZ regions ("dark corridors" in graphene). Intensity is not spectral weight.

### 32.2.3 EDCs, MDCs and self-energy extraction

Write $G^R(\mathbf k,\omega)=[\omega-\varepsilon_{\mathbf k}-\Sigma(\mathbf k,\omega)]^{-1}$, so

$$
A(\mathbf k,\omega)=\frac{1}{\pi}\,\frac{-\Sigma''(\omega)}{\big(\omega-\varepsilon_{\mathbf k}-\Sigma'(\omega)\big)^2+\Sigma''(\omega)^2},
\tag{32.4}
$$

with $\Sigma=\Sigma'+i\Sigma''$, $\Sigma''<0$. An **EDC** is $A$ at fixed $\mathbf k$ versus $\omega$; an **MDC** is $A$ at fixed $\omega$ versus $k$ along a cut.

Assume (i) $\Sigma$ depends on $\omega$ but not on $k$ across the cut, and (ii) $\varepsilon_k\simeq v_0(k-k_F)$ is linear. Then, at fixed $\omega$,

$$
A(k,\omega)=\frac{1}{\pi}\frac{-\Sigma''/v_0^2}{\big(k-k_m(\omega)\big)^2+\big(\Sigma''/v_0\big)^2},\qquad
k_m(\omega)=k_F+\frac{\omega-\Sigma'(\omega)}{v_0}.
\tag{32.5}
$$

The MDC is an exact Lorentzian in $k$ with peak position $k_m$ and half width at half maximum $\Gamma_k=|\Sigma''|/v_0$. Inverting,

$$
\Sigma'(\omega)=\omega-\varepsilon(k_m(\omega)),\qquad \Sigma''(\omega)=-|v_0|\,\Gamma_k(\omega).
\tag{32.6}
$$

The EDC is *not* a Lorentzian in $\omega$ because $\Sigma$ depends on $\omega$; this is why self-energy analyses fit MDCs. The price is that Eq. (32.6) needs the bare band $\varepsilon_k$, which is not measured. Common choices are a DFT band, a parabola fitted to the high-energy MDC dispersion, or a self-consistent choice that makes $\Sigma'$ and $\Sigma''$ Kramers-Kronig partners.

**Kramers-Kronig.** $\Sigma^R(\omega)$ is analytic in the upper half plane and decays at large $|\omega|$ (after subtracting a constant), so

$$
\Sigma'(\omega)=\frac{1}{\pi}\,\mathcal P\!\!\int d\omega'\,\frac{\Sigma''(\omega')}{\omega'-\omega}.
\tag{32.7}
$$

Differentiating at $\omega=0$ with $\Sigma''$ even in $\omega$ gives the mass enhancement $1+\lambda=1-\partial_\omega\Sigma'|_0=1-\frac1\pi\int d\omega'\,\frac{\Sigma''(\omega')-\Sigma''(0)}{\omega'^2}$. The renormalised Fermi velocity is $v^*=v_0/(1+\lambda)$ and the quasiparticle weight $Z=1/(1+\lambda)$ for a $k$-independent $\Sigma$.

### 32.2.4 Kinks from a bosonic mode

Couple electrons with a flat density of states to an Einstein mode of energy $\Omega_0$ with Eliashberg function $\alpha^2F(\nu)=\frac{\lambda\Omega_0}{2}\delta(\nu-\Omega_0)$, normalised so that $\lambda=2\int d\nu\,\alpha^2F(\nu)/\nu$. At $T=0$ the Migdal self-energy has imaginary part

$$
\Sigma''(\omega)=-\pi\int_0^\infty d\nu\,\alpha^2F(\nu)\big[\theta(\omega-\nu)+\theta(-\omega-\nu)\big]=-\frac{\pi\lambda\Omega_0}{2}\,\theta(|\omega|-\Omega_0):
$$

an electron can emit a boson only if it has energy $|\omega|>\Omega_0$ to spare. Insert into Eq. (32.7):

$$
\begin{aligned}
\Sigma'(\omega)&=-\frac{\lambda\Omega_0}{2}\Big[\int_{\Omega_0}^{\Lambda}\frac{d\omega'}{\omega'-\omega}+\int_{-\Lambda}^{-\Omega_0}\frac{d\omega'}{\omega'-\omega}\Big]
=-\frac{\lambda\Omega_0}{2}\Big[\ln\Big|\frac{\Lambda-\omega}{\Omega_0-\omega}\Big|+\ln\Big|\frac{\Omega_0+\omega}{\Lambda+\omega}\Big|\Big]\\
&\xrightarrow{\Lambda\to\infty}\ -\frac{\lambda\Omega_0}{2}\ln\Big|\frac{\Omega_0+\omega}{\Omega_0-\omega}\Big|.
\end{aligned}
\tag{32.8}
$$

For $|\omega|\ll\Omega_0$: $\Sigma'\simeq-\lambda\omega$, slope $-\lambda$, so the dispersion is flattened by $1+\lambda$ below $\Omega_0$ and returns to the bare band above: a **kink** at $\Omega_0$, with a log singularity of $\Sigma'$ at $|\omega|=\Omega_0$ (broadened in real materials by the mode's dispersion and by temperature). Kinks at 50-80 meV in cuprate nodal dispersions were the classic example; their origin (phonons versus spin fluctuations) was debated for years because Eq. (32.8) does not care what the boson is. Spectral analysis via the Eliashberg function extracted from $\Sigma'$ is the standard way to discriminate.

!!! example "Kagome check"
    In AV3Sb5, ARPES resolves van Hove singularities at $M$ close to $E_F$. Kang and co-workers classified them as "p-type" (sublattice-pure) and "m-type" (sublattice-mixed) — the two kinds derived in Section 32.3.4 — which matters for the nesting and the charge order ([Chapter 29](ch29-kagome-metals.md)). Kinks are also reported in kagome metals; when you read one, ask which bare band was assumed in Eq. (32.6) and whether $\Sigma'$ and $\Sigma''$ satisfy Eq. (32.7). In FeSn, CoSn and Fe3Sn2, ARPES sees flat-band features whose $k$-dependence of intensity is dominated by the kagome sublattice interference of Section 32.2.2.

## 32.3 STM and quasiparticle interference

### 32.3.1 Tunnelling and the LDOS

In Bardeen's transfer-Hamiltonian theory the current from tip to sample at bias $V$ is

$$
I(V)=\frac{4\pi e}{\hbar}\int d\epsilon\,\big[f(\epsilon-eV)-f(\epsilon)\big]\,\rho_t(\epsilon-eV)\,\rho_s(\mathbf r_0,\epsilon)\,|M|^2 .
$$

Tersoff and Hamann showed that for an $s$-wave tip, $|M|^2\rho_t$ is constant and the sample factor is the LDOS at the tip centre $\mathbf r_0$. At low $T$, $dI/dV\propto\rho_s(\mathbf r_0,eV)$. Two caveats: the measured LDOS is that of the *vacuum tail* of the wavefunctions (which filters orbitals with small in-plane extent), and the normalisation depends on the set-point current, which can imprint a spurious energy dependence ("set-point effect").

### 32.3.2 The T-matrix for a single impurity

Add a point impurity at site $\mathbf 0$ of sublattice $i_0$: $H=H_0+V|\mathbf 0 i_0\rangle\langle\mathbf 0 i_0|$. Dyson's equation iterates exactly because $V$ has rank one:

$$
\begin{aligned}
G&=G^0+G^0VG^0+G^0VG^0VG^0+\ldots\\
G(\mathbf r a,\mathbf r'b;\omega)&=G^0(\mathbf r a,\mathbf r'b)+G^0(\mathbf r a,\mathbf 0i_0)\,T(\omega)\,G^0(\mathbf 0i_0,\mathbf r'b),\\
T(\omega)&=V\big[1+VG^0_{\rm loc}+(VG^0_{\rm loc})^2+\ldots\big]=\frac{V}{1-VG^0_{i_0i_0}(\mathbf 0,\mathbf 0;\omega)}.
\end{aligned}
\tag{32.9}
$$

The LDOS change is

$$
\delta\rho_a(\mathbf r,\omega)=-\frac1\pi\mathrm{Im}\Big[G^0_{a i_0}(\mathbf r,\omega)\,T(\omega)\,G^0_{i_0a}(-\mathbf r,\omega)\Big],
\tag{32.10}
$$

with $G^0_{ab}(\mathbf R,\omega)=\frac1{N}\sum_{\mathbf k}e^{i\mathbf k\cdot\mathbf R}[(\omega+i\eta-H_0(\mathbf k))^{-1}]_{ab}$ in the periodic gauge, where $\mathbf R$ is the cell separation. This is exact for one impurity in a non-interacting host. The lab checks it to $10^{-15}$ against brute-force inversion on a 192-site kagome supercell. A pole of $T$ outside the band ($1=VG^0_{\rm loc}$) is a bound state; inside the band, $T$ produces a resonance.

### 32.3.3 QPI: from real space to scattering vectors

The Fourier transform of $\delta\rho$ — with the true atomic positions, so sublattice form factors survive — is the QPI map:

$$
\delta\rho(\mathbf q,\omega)=\sum_{\mathbf R,a}e^{-i\mathbf q\cdot(\mathbf R+\mathbf r_a)}\,\delta\rho_a(\mathbf R,\omega)
=-\frac{1}{2\pi i}\big[\Lambda(\mathbf q,\omega)-\Lambda^*(-\mathbf q,\omega)\big],
\tag{32.11}
$$

$$
\Lambda(\mathbf q,\omega)=\frac1N\sum_{\mathbf k}\sum_a e^{-i\mathbf q\cdot\mathbf r_a}\,G^0_{a i_0}(\mathbf k+\mathbf q,\omega)\,T(\omega)\,G^0_{i_0 a}(\mathbf k,\omega).
$$

Since $G^0$ is large near the constant-energy contour $\varepsilon_{\mathbf k}=\omega$, $\Lambda$ is dominated by pairs $(\mathbf k,\mathbf k+\mathbf q)$ both on the contour, weighted by the density of states at each — the **joint density of states** approximation. Points where the contour is flat or the velocity small (van Hove points, band edges) dominate; this is the "octet model" used for cuprate $d$-wave QPI. The JDOS ignores the matrix structure: coherence factors in a superconductor and sublattice/orbital content in a multi-orbital metal can suppress a scattering vector that the JDOS predicts. That is the kagome story.

### 32.3.4 Sublattice interference at the kagome van Hove points

Take $H_{ab}(\mathbf k)=-2t\cos(\mathbf k\cdot\boldsymbol\delta_{ab})$ (atomic gauge) with NN vectors $\boldsymbol\delta_{AB}=(\tfrac12,0)$, $\boldsymbol\delta_{AC}=(\tfrac14,\tfrac{\sqrt3}{4})$, $\boldsymbol\delta_{BC}=(-\tfrac14,\tfrac{\sqrt3}{4})$. With $\mathbf b_1=2\pi(1,-1/\sqrt3)$, the zone-boundary point $M_1=\mathbf b_1/2=(\pi,-\pi/\sqrt3)$ gives

$$
M_1\cdot\boldsymbol\delta_{AB}=\tfrac\pi2,\quad M_1\cdot\boldsymbol\delta_{AC}=0,\quad M_1\cdot\boldsymbol\delta_{BC}=-\tfrac\pi2
\ \Rightarrow\
H(M_1)=-2t\begin{pmatrix}0&0&1\\0&0&0\\1&0&0\end{pmatrix}.
\tag{32.12}
$$

So at $M_1$: the $E=0$ state lives entirely on sublattice B, and the $E=\mp2t$ states are $(A\pm C)/\sqrt2$, mixed between A and C. By $C_3$ symmetry, at $M_2$ the $E=0$ state lives on C and at $M_3$ on A. The lab prints exactly this table. In our sign convention the **upper van Hove singularity ($E=0$) is "p-type" (sublattice pure)** and the **lower one ($E=-2t$) is "m-type" (sublattice mixed)**. (With the opposite sign of $t$ the roles of the energies swap; what matters is the sublattice content.)

Consequences, all visible in the lab's QPI maps:

1. At the p-type vHs, an impurity on sublattice A couples only to the patch $M_3$ whose state lives on A; scattering between different $M$ patches (wavevectors $\mathbf q=M_i-M_j\equiv M_k$) needs both states to have weight on A and is suppressed. The lab finds QPI peaks at $\mathbf q=M_{1,2,3}$ of only $0.64,0.70,0.86$ times the map median at $E=0$.
2. At the m-type vHs, an A impurity couples $M_1$ (A+C) and $M_2$ (A+B), which share A, so it produces scattering at $\mathbf q=M_1-M_2\equiv M_3$, but not at $M_1$ or $M_2$. The lab finds peaks $4.96$ (at $M_3$) versus $1.30$ (at $M_{1,2}$).
3. The same physics suppresses the *interaction* vertex for inter-patch scattering at a p-type vHs (Kiesel and Thomale): local Hubbard $U$ cannot scatter a pair between patches whose states live on different sites, which favours longer-range interactions and bond orders in the charge-ordered kagome metals.

Sublattice-resolved QPI is therefore a direct experimental test of which vHs sits at $E_F$, provided the impurity site is known (STM topographs often show it).

!!! example "Kagome check"
    STM on AV3Sb5 sees the $2\times2$ charge order, an additional $1\times4$ stripe on some surfaces, and claims of chirality of the charge order that depend on magnetic field direction (Jiang et al. 2021 for KV3Sb5; Zhao et al. and Chen et al. 2021 for CsV3Sb5, which also reported a pair-density-wave modulation in the superconducting state). Some of these claims, especially chirality and field switching, have not been reproduced by all groups; treat them as open. On Fe3Sn2, STM resolved a flat-band-related peak with a large, anisotropic response to magnetic field (Yin et al. 2018).

## 32.4 Optical conductivity and spectral-weight transfer

### 32.4.1 Kubo formula and the f-sum rule

For a tight-binding model $H=\sum_{ij}T_{ij}c^\dagger_ic_j$ in a uniform vector potential $A$ along $x$, the Peierls substitution is $T_{ij}\to T_{ij}e^{iA(x_i-x_j)}$. Expanding to second order,

$$
H(A)=H-AJ_x-\frac{A^2}{2}K_x+O(A^3),\qquad J_x=-i\sum_{ij}T_{ij}(x_i-x_j)c^\dagger_ic_j,\qquad K_x=\sum_{ij}T_{ij}(x_i-x_j)^2c^\dagger_ic_j .
$$

$J_x$ is the paramagnetic current; $K_x$ is the kinetic energy of the bonds projected on $x$ (for unit-length bonds along $x$ it is just their kinetic energy, so $\langle K_x\rangle<0$). The total current $j=-\partial H/\partial A=J_x+AK_x$ has a diamagnetic part. With $A(t)\propto e^{-i\omega t}$, $E=i\omega A$, and Kubo linear response $\delta\langle J_x\rangle=\Pi(\omega)A$, where

$$
\Pi(\omega)=\sum_{n\neq0}|\langle n|J_x|0\rangle|^2\Big[\frac{1}{\Omega_n-\omega-i0^+}+\frac{1}{\Omega_n+\omega+i0^+}\Big],\qquad \Omega_n=E_n-E_0,
$$

the conductivity per site is

$$
\sigma(\omega)=\frac{\langle j\rangle}{NE}=\frac{i}{N(\omega+i0^+)}\Big[\langle -K_x\rangle-\Pi(\omega)\Big].
$$

Taking the real part:

$$
\mathrm{Re}\,\sigma(\omega)=2\pi D\,\delta(\omega)+\underbrace{\frac{\pi}{N}\sum_{n\neq0}\frac{|\langle n|J_x|0\rangle|^2}{\Omega_n}\big[\delta(\omega-\Omega_n)+\delta(\omega+\Omega_n)\big]}_{\sigma_{\rm reg}(\omega)},
\tag{32.13}
$$

$$
D=\frac{1}{2N}\Big[\langle -K_x\rangle-2\sum_{n\neq0}\frac{|\langle n|J_x|0\rangle|^2}{\Omega_n}\Big].
\tag{32.14}
$$

Integrating Eq. (32.13) over $\omega>0$ (half of the $\delta(\omega)$ weight counts):

$$
\boxed{\int_0^\infty d\omega\,\mathrm{Re}\,\sigma(\omega)=\frac{\pi}{2}\,\frac{\langle -K_x\rangle}{N}}
\tag{32.15}
$$

— the **restricted (single-band) f-sum rule**. In the continuum the same algebra with $[x,[H,x]]=-1/m$ gives $\frac{\pi}{2}\frac{ne^2}{m}$, a constant. In a lattice model the total weight equals the kinetic energy, which *decreases* as correlations localise electrons. Equation (32.14) is the Shastry-Sutherland form of the Drude weight; equivalently $D=\frac{1}{2N}\partial^2E_0/\partial\Phi^2$ for a flux $\Phi$ threading the ring (Kohn).

### 32.4.2 Spectral-weight transfer and the kinetic-energy ratio

As $U$ grows, weight moves from the Drude peak to an incoherent band near $\omega\sim U$ (the Hubbard bands in the particle-hole channel) and the total shrinks. Experimentally, integrate $\mathrm{Re}\,\sigma$ up to a cutoff $\omega_c$ that excludes interband transitions and compare with the band-theory kinetic energy:

$$
\frac{K_{\rm exp}}{K_{\rm band}}=\frac{\int_0^{\omega_c}\mathrm{Re}\,\sigma_{\rm exp}\,d\omega}{\int_0^{\omega_c}\mathrm{Re}\,\sigma_{\rm DFT}\,d\omega}.
$$

Qazilbash and co-workers (2009) compiled this ratio: close to 1 for simple metals, about $0.3$-$0.5$ for iron pnictides, smaller for underdoped cuprates, and zero in Mott insulators. It is one of the cleanest experimental measures of correlation strength. Lab 32 computes the same decomposition exactly for a Hubbard ring.

### 32.4.3 Extended Drude analysis

Write $\sigma(\omega)=\frac{\omega_p^2}{4\pi}\frac{1}{1/\tau(\omega)-i\omega[1+\lambda(\omega)]}$ (Gaussian units), defining a frequency-dependent scattering rate and mass enhancement from the measured complex $\sigma$. It is the optical analogue of Eq. (32.6) and is used to look for $\omega/T$ scaling in strange metals ([Chapter 33](ch33-transport-strange-metals.md)).

## 32.5 RIXS in outline

In resonant inelastic X-ray scattering the photon energy is tuned to an absorption edge ($L_3$ for $3d$ transition metals: $2p\to3d$). The amplitude is second order in the photon-matter coupling $D$ (the Kramers-Heisenberg formula):

$$
\frac{d^2\sigma}{d\Omega\,d\omega}\propto\sum_f\Big|\sum_{m}\frac{\langle f|D'^{\dagger}|m\rangle\langle m|D|i\rangle}{E_i+\omega_{\rm in}-E_m+i\Gamma_m}\Big|^2\delta(E_i+\omega_{\rm in}-\omega_{\rm out}-E_f),
\tag{32.16}
$$

where $|m\rangle$ are intermediate states with a core hole of lifetime $1/\Gamma_m$ (about 0.3-0.5 eV width at $3d$ $L$ edges). Two simplifications make it usable. In the **fast-collision approximation** ($\Gamma_m$ large compared with the intermediate-state dynamics), the sum over $m$ collapses to an effective operator and RIXS measures a dynamical structure factor of a local operator — for spin flips at Cu $L_3$, approximately $S^{\perp}(\mathbf q,\omega)$ (Ament, van Veenendaal, Devereaux, Hill and van den Brink). Strong spin-orbit coupling of the $2p$ core hole allows the spin flip. And momentum transfer $\mathbf q=\mathbf k_{\rm in}-\mathbf k_{\rm out}$ is limited by the photon momentum at soft X-ray energies (at the Cu $L_3$ edge, 931 eV, at most $2k\approx0.94$ Å$^{-1}$), so only part of the BZ is reachable.

RIXS measured paramagnons in doped cuprates (Le Tacon et al. 2011) where neutrons were difficult, and it resolves orbital ($dd$) excitations, charge order (resonant elastic scattering) and phonons. For kagome metals RIXS and resonant X-ray diffraction track the $2\times2$ charge order and its 3D stacking; the V $L$ edge has a short core-hole lifetime that complicates the analysis.

## 32.6 Inelastic neutron scattering and $S(\mathbf q,\omega)$

Neutrons scatter magnetically from the electron spin density. In the dipole approximation, for spin-only moments,

$$
\frac{d^2\sigma}{d\Omega\,dE'}=(\gamma r_0)^2\,\frac{k'}{k}\Big[\frac g2F(\mathbf q)\Big]^2e^{-2W}\sum_{\alpha\beta}\big(\delta_{\alpha\beta}-\hat q_\alpha\hat q_\beta\big)S^{\alpha\beta}(\mathbf q,\omega),
\tag{32.17}
$$

with $(\gamma r_0)^2=0.2905$ barn, magnetic form factor $F(\mathbf q)$ (the Fourier transform of the unpaired-electron density of one ion), Debye-Waller factor $e^{-2W}$, and the dynamical structure factor

$$
S^{\alpha\beta}(\mathbf q,\omega)=\frac{1}{2\pi N}\int dt\,e^{i\omega t}\sum_{ij}e^{i\mathbf q\cdot(\mathbf r_i-\mathbf r_j)}\langle S_i^\alpha(0)S_j^\beta(t)\rangle .
$$

Three properties are used constantly:

1. **Only spin components perpendicular to $\mathbf q$ scatter** (the polarisation factor $\delta_{\alpha\beta}-\hat q_\alpha\hat q_\beta$), so measuring at several $\mathbf q$ determines moment directions.
2. **Detailed balance and fluctuation-dissipation:** $S(\mathbf q,-\omega)=e^{-\beta\omega}S(\mathbf q,\omega)$ and $S(\mathbf q,\omega)=\frac{1}{\pi}\frac{\chi''(\mathbf q,\omega)}{1-e^{-\beta\omega}}$ (in units with the moment factors absorbed).
3. **Total-moment sum rule:** $\frac1N\sum_{\mathbf q}\int d\omega\sum_\alpha S^{\alpha\alpha}(\mathbf q,\omega)=S(S+1)$ per site. Integrating the measured intensity tells you whether you have found all the spectral weight: in a spin liquid most of it is in a continuum rather than in sharp magnons.

Linear spin-wave theory ([Chapter 22](ch22-quantum-magnetism.md)) gives sharp modes $\omega(\mathbf q)$ with weights; a continuum of fractionalised spinons — as reported for the kagome antiferromagnet herbertsmithite (Han et al. 2012) — is the signature of a spin liquid ([Chapter 24](ch24-spin-liquids.md)), though disorder and impurity spins complicate its interpretation.

## 32.7 Muon spin rotation

Spin-polarised positive muons stop at interstitial sites and precess in the local field $B_{\rm loc}$ with angular frequency $\omega_\mu=\gamma_\mu B_{\rm loc}$, $\gamma_\mu/2\pi=135.5$ MHz/T. The positron from the decay is emitted preferentially along the muon spin, so the time-dependent asymmetry measures the muon polarisation $P(t)$.

**Zero-field Kubo-Toyabe function.** Suppose static random fields with independent Gaussian components of width $\Delta/\gamma_\mu$. A muon whose spin starts along $z$ in a field at angle $\theta$ to $z$ has $P_z(t)=\cos^2\theta+\sin^2\theta\cos(\gamma_\mu Bt)$. Averaging over the 3D Gaussian distribution of $\mathbf B$:

$$
G_{\rm KT}(t)=\frac13+\frac23\big(1-\Delta^2t^2\big)e^{-\Delta^2t^2/2}.
\tag{32.18}
$$

(The $1/3$ is the average of $\cos^2\theta$; the second term is $\frac23$ times the average of $\cos(\gamma_\mu Bt)$ over a Maxwell distribution of $|B|$.) A spontaneous internal field from long-range order gives coherent oscillations; a small *increase* of $\Delta$ below a transition, beyond the nuclear dipolar value, is the zero-field μSR signature of time-reversal symmetry breaking.

!!! example "Kagome check"
    Zero-field μSR on AV3Sb5 reported an increase of the relaxation rate at the charge-order transition, interpreted as time-reversal symmetry breaking by loop currents (Mielke et al. 2022 for KV3Sb5), with a further enhancement below $T_c$ in some reports. The effect is a change of a few μs$^{-1}$ or less in relaxation rates, comparable with nuclear dipolar contributions that can themselves change through a lattice distortion; Kerr-effect measurements disagree with each other. State it as an open question.

## 32.8 NMR: Knight shift and $1/T_1T$

A nucleus with gyromagnetic ratio $\gamma_n$ couples to the electron spin via the hyperfine interaction $H_{\rm hf}=\gamma_n\hbar\,\mathbf I\cdot\sum_{\mathbf q}A(\mathbf q)\mathbf S_{-\mathbf q}$.

**Knight shift.** In a field $B$, the electron spin polarisation $\langle S^z\rangle=\chi_sB/(g\mu_B)$ shifts the resonance by

$$
K=\frac{A(\mathbf 0)\,\chi_s}{g\mu_B}\quad(\text{per spin, consistent units}),
\tag{32.19}
$$

so $K(T)$ tracks the *spin* susceptibility at the probed site. Plotting $K$ against bulk $\chi$ ("Clogston-Jaccarino plot") separates the spin part from orbital (van Vleck) and diamagnetic contributions. Below a singlet superconducting $T_c$, the spin part of $K$ drops (Yosida function).

**Spin-lattice relaxation.** Golden rule with $H_{\rm hf}$ and the fluctuation-dissipation theorem at $\omega_0\ll T$ (Moriya):

$$
\frac{1}{T_1T}\propto\sum_{\mathbf q}|A_\perp(\mathbf q)|^2\,\frac{\chi''_\perp(\mathbf q,\omega_0)}{\omega_0}.
\tag{32.20}
$$

For non-interacting electrons $\chi''(\mathbf q,\omega)/\omega$ summed over $\mathbf q$ is $\propto\rho(E_F)^2$, and with $K\propto\rho(E_F)$ the **Korringa relation** follows:

$$
T_1TK^2=\frac{\hbar}{4\pi k_B}\Big(\frac{\gamma_e}{\gamma_n}\Big)^2\equiv\mathcal S_0 .
$$

Deviations measure correlations: $T_1TK^2/\mathcal S_0<1$ signals antiferromagnetic fluctuations (they enhance $\chi''$ at large $\mathbf q$ without enhancing $K$), $>1$ ferromagnetic ones. Because $A(\mathbf q)$ is site dependent, nuclei on different sublattices filter different $\mathbf q$ — the NMR analogue of the sublattice interference of Section 32.3.4. Below a fully gapped $s$-wave $T_c$, $1/T_1$ shows a Hebel-Slichter coherence peak followed by an activated drop; nodal pairing gives power laws.

!!! example "Kagome check"
    NMR/NQR on V and Sb nuclei in CsV3Sb5 resolves the charge order as line splittings at $T_{\rm CDW}$, and a Hebel-Slichter peak below $T_c$ was reported (Mu et al. 2021), which argues for a nodeless gap.

## 32.9 Quantum oscillations and the effective mass

In a field $B$, closed orbits are quantised (Onsager): the $k$-space area enclosed by an orbit at energy $\epsilon$ satisfies $A_k(\epsilon)=\frac{2\pi eB}{\hbar}(n+\gamma)$ with $\gamma=\frac12-\frac{\phi_B}{2\pi}$ ($\phi_B$ is the Berry phase of the orbit). Every time a Landau tube crosses an extremal cross-section of the Fermi surface, the DOS at $E_F$ oscillates. Oscillations are periodic in $1/B$ with frequency

$$
F=\frac{\hbar}{2\pi e}\,A_{\rm ext}\qquad(F[\mathrm T]\approx1.0476\times10^{4}\ A_{\rm ext}[\text{Å}^{-2}]).
\tag{32.21}
$$

**Lifshitz-Kosevich thermal damping.** Each harmonic $p$ of the oscillating DOS is $\propto\cos(2\pi p(\epsilon-\mu)/\hbar\omega_c+\ldots)$ with $\omega_c=eB/m^*$. At temperature $T$, the observable is a convolution with $-\partial f/\partial\epsilon=\frac{\beta}{4}\mathrm{sech}^2(\beta\epsilon/2)$, whose Fourier transform is

$$
\int d\epsilon\,\frac\beta4\,\mathrm{sech}^2\Big(\frac{\beta\epsilon}{2}\Big)e^{i\tau\epsilon}=\frac{\pi\tau/\beta}{\sinh(\pi\tau/\beta)} .
$$

With $\tau=2\pi p/\hbar\omega_c$ this gives

$$
R_T=\frac{X}{\sinh X},\qquad X=\frac{2\pi^2pk_BT}{\hbar\omega_c}=\frac{2\pi^2pk_Bm^*T}{\hbar eB}\approx14.69\,p\,\frac{m^*}{m_e}\frac{T[\mathrm K]}{B[\mathrm T]}.
\tag{32.22}
$$

Fitting the $T$ dependence of an amplitude to Eq. (32.22) gives $m^*$ for each orbit — the thermodynamic effective mass, including all many-body renormalisations at $E_F$. The Dingle factor $R_D=\exp(-2\pi^2pk_BT_Dm^*/\hbar eB)$ gives the quantum scattering time $\tau_q=\hbar/2\pi k_BT_D$.

!!! example "Kagome check"
    In CsV3Sb5 quantum oscillations show many small frequencies (tens to hundreds of T), which are attributed to Fermi-surface reconstruction by the $2\times2$ (and $c$-axis modulated) charge order (Ortiz et al. 2021). Comparing measured frequencies and masses with DFT of the *reconstructed* structure is a strong test of charge-order models; claims of nontrivial Berry phases from Landau-level fan plots are sensitive to the analysis and should be checked against the Zeeman and spin-splitting factors.

## 32.10 What each probe sees in kagome metals

| question about a kagome metal | ARPES | STM/QPI | optics | INS/RIXS | μSR/NMR | QO |
|---|---|---|---|---|---|---|
| vHs energy and sublattice type | **yes** (p/m via polarisation) | **yes** (sublattice-resolved QPI) | indirectly | — | — | — |
| CDW gap and its momentum dependence | **yes** | gap maps | gap edge in $\sigma(\omega)$ | phonons, soft modes | line splitting | reconstructed FS |
| time-reversal breaking in CDW | dichroism (contested) | field-switchable chirality (contested) | Kerr (contested) | — | ZF-μSR (contested) | — |
| correlation strength | $Z$, kinks | — | $K_{\rm exp}/K_{\rm band}$ | — | Korringa ratio | $m^*/m_b$ |
| magnetism (FeGe, Fe3Sn2, Co3Sn2S2) | exchange-split bands | spin-polarised STM | magneto-optics | **magnons**, spin excitations | local moments, order | spin-split orbits |
| superconducting gap | yes (laser ARPES) | yes (gap maps, PDW) | — | — | Hebel-Slichter, $K(T)$ | — |

The repeating lesson: claims that rest on a single probe and a small signal (time-reversal breaking, chirality) remain contested; quantities that several probes measure consistently (vHs positions, CDW wavevector and gap scale, moderate correlation strength) are robust.

## 32.11 Worked examples

**Worked example 32.1 — Size of a kink.** An Einstein mode at $\Omega_0=40$ meV couples with $\lambda=0.6$. (a) How large is the step in $|\Sigma''|$? (b) What is $\Sigma'$ at $\omega=-20$ meV? (c) By how much is the band shifted there?

*Step 1.* $|\Sigma''|$ jumps by $\pi\lambda\Omega_0/2=\pi(0.6)(40)/2=37.7$ meV at $|\omega|=\Omega_0$. That adds $2\times37.7=75$ meV to the EDC full width, or $37.7/v_0$ to the MDC half width.

*Step 2.* $\lambda\Omega_0/2=12$ meV. At $\omega=-20$ meV, $|(\Omega_0+\omega)/(\Omega_0-\omega)|=20/60=1/3$, so Eq. (32.8) gives $\Sigma'=-12\ln(1/3)=+13.2$ meV.

*Step 3.* The MDC peak sits at $\varepsilon(k_m)=\omega-\Sigma'=-33.2$ meV on the bare band. So the measured state at $-20$ meV "belongs" to a bare energy 13 meV deeper: occupied states are pulled towards $E_F$. The linear estimate $\Sigma'\simeq-\lambda\omega=12$ meV is 10% low because the logarithm is already curving at $\omega/\Omega_0=1/2$.

**Worked example 32.2 — Mass and orbit size from quantum oscillations.** A frequency $F=500$ T has amplitude ratio $R_T(0.5\,{\rm K})/R_T(2\,{\rm K})$ measured at $B=10$ T. Predict the ratio for $m^*=1.5\,m_e$ and find the orbit's size.

*Step 1.* $X=14.69\,(1.5)(T/10)$: $X(0.5)=1.102$ and $X(2)=4.407$.

*Step 2.* $R_T=X/\sinh X$: $R(0.5)=1.102/1.339=0.823$ and $R(2)=4.407/41.0=0.1075$. The ratio is $7.66$. Inverting a measured ratio for $m^*$ is a one-variable root find. In practice, fit all temperatures at once.

*Step 3.* $A_{\rm ext}=F/1.0476\times10^4=0.0477$ Å$^{-2}$. For a circular orbit $k_F=\sqrt{A/\pi}=0.123$ Å$^{-1}$, about 3% of the BZ area (1.51 Å$^{-2}$) of a hexagonal lattice with $a=5.5$ Å. Pockets this small are what charge-order reconstruction produces in CsV3Sb5.

**Worked example 32.3 — Reading an optical sum rule.** Lab 32's Hubbard ring at $U=4t$ has $-\langle K\rangle/N=1.0179$ against $1.3066$ at $U=0$, and Drude weight $D=0.2261$ against $0.6533$.

*Step 1.* Total weight ratio: $1.0179/1.3066=0.78$. This is the "$K_{\rm exp}/K_{\rm band}$" an optics experiment would report if the cutoff captured the Hubbard-band transitions.

*Step 2.* Coherent fraction: the Drude part on $\omega>0$ is $\pi D=0.710$ out of $W_{\rm total}=1.599$, i.e. 44%. The other 56% ($W_{\rm reg}=0.889$) sits at $\omega\sim U$.

*Step 3.* Lesson: a moderate reduction of the total weight hides a large transfer from coherent to incoherent weight. If the cutoff $\omega_c$ stopped below the Hubbard band, the "measured" ratio would be $0.71/2.05=0.35$, a very different number. Always state $\omega_c$.

## Lab 32 — Simulated ARPES, kagome QPI and optical spectral weight

Run `python3 code/labs/ch32_spectroscopy.py` from the repository root (about 10-15 s on an idle workstation). It has three parts, each with assertions.

**Part A: ARPES and self-energy extraction.** The lowest kagome band (with $t=0.4$ eV, $\mu=-2.5t$) along $\Gamma\to K$ is dressed by

$$
\Sigma''(\omega)=-\Big[\Gamma_0+\frac{\beta\omega^2}{1+(\omega/\omega_c)^2}+\frac{\pi\lambda\Omega_0}{2}\,s(|\omega|-\Omega_0)\Big],
$$

with $\Gamma_0=10$ meV, $\beta=0.8$ eV$^{-1}$, $\omega_c=0.5$ eV, $\lambda=0.6$, $\Omega_0=40$ meV and $s$ a step smoothed over 2 meV. $\Sigma'$ comes from Eq. (32.7) by a discrete Hilbert transform on a $2^{22}$-point grid. The analytic mass enhancement is $\lambda_{\rm tot}=\lambda+\beta\omega_c=1.0$. The code builds $I=f\,A\otimes R+$ background with 5 meV Gaussian resolution at 20 K and Poisson noise, then fits 194 MDCs with Lorentzians and applies Eq. (32.6).

```text
Kramers-Kronig: -dReSigma/domega(0) = 1.0014, analytic lambda + beta*wc = 1.0000
bare band: k_F = 2.6337 1/a, v_F = 0.3872 eV a
MDC extraction (194 cuts): rms error Re Sigma = 2.85 meV, Im Sigma = 6.05 meV (max |Re Sigma| = 73.8 meV)
low-energy velocity v* = 0.1867 eV a;  v_F/v* = 2.073  (expected 1 + lambda_tot = 2.000)
```

![Lab 32 Part A: simulated ARPES image of a kagome band with an Einstein-mode kink and the MDC peak positions (left); real and imaginary parts of the self-energy extracted from MDC fits compared with the input (centre); EDCs near k_F showing the peak-dip-hump structure at the mode energy (right).](../figures/ch32/arpes_self_energy.png)

$\Sigma'$ is recovered to 3 meV, about 4% of its maximum, including the kink. $\Sigma''$ is worse, and in a systematic direction: below $\Omega_0$ the extracted $|\Sigma''|$ is 15-25 meV, not the input 10 meV. The cause is energy resolution. A Gaussian of width $\delta E$ along $\omega$ smears the MDC peak over $\delta E/v^*$ in $k$, and since $v^*=v_0/(1+\lambda)$, the extracted $|\Sigma''|=v_0\Gamma_k$ is inflated by roughly $(1+\lambda)\delta E$. This is why low-energy scattering rates from ARPES carry large systematic errors unless resolution is deconvolved. The extracted $v_F/v^*=2.07$ is within 4% of $1+\lambda_{\rm tot}$. The EDCs (right panel) show the peak-dip-hump lineshape familiar from cuprates: a sharp peak inside $\Omega_0$, a dip where $|\Sigma''|$ jumps, and a broad hump at higher binding energy that follows the bare band.

**Part B: kagome QPI.** The T-matrix (Eqs. 32.9-32.10) with an on-site impurity $V$ on sublattice A is checked against brute-force inversion of a 192-site supercell: maximum difference $6.7\times10^{-16}$. The sublattice weights at the three $M$ points reproduce Section 32.3.4:

```text
  M1: E = -2t: [0.5 0.  0.5]   E = 0: [0. 1. 0.]
  M2: E = -2t: [0.5 0.5 0. ]   E = 0: [0. 0. 1.]
  M3: E = -2t: [0.  0.5 0.5]   E = 0: [1. 0. 0.]
```

QPI maps on a $36\times36$ lattice with true atomic positions give peak heights at $\mathbf q=M_j$ (in units of the median of the map):

| energy | $M_1$ | $M_2$ | $M_3$ |
|---|---|---|---|
| $E=-2t$ (m-type) | 1.30 | 1.30 | 4.96 |
| $E=0$ (p-type) | 0.64 | 0.70 | 0.86 |

![Lab 32 Part B: real-space LDOS change around an impurity on sublattice A at E = -2t (left) and QPI maps log|delta rho(q)| at the lower (centre) and upper (right) van Hove energies; circles mark the M points.](../figures/ch32/kagome_qpi.png)

At the m-type vHs only $\mathbf q=M_3=M_1-M_2$ lights up, the pair of patches that share sublattice A. At the p-type vHs all inter-$M$ peaks fall below the median. A JDOS calculation would show strong peaks at all three $M$ points at both energies.

**Part C: optical spectral weight from ED.** An 8-site Hubbard ring at half filling with antiperiodic boundary conditions (Hilbert space 4900). $\sigma_{\rm reg}$ comes from a Lanczos continued fraction started on $J_x|0\rangle$. Its tridiagonal matrix is diagonalised to give poles $\Omega_n$ and weights, so Eq. (32.13) is evaluated pole by pole without the $1/\omega$ instability. (Lanczos loses orthogonality after many steps and can produce a spurious Ritz value at $E_0$; the code projects the ground state out of $J_x|0\rangle$, drops any pole with $\Omega<10^{-6}$ after checking that its weight is negligible, and cross-checks $W_{\rm reg}$ against a conjugate-gradient solution of $(H-E_0)x=J_x|0\rangle$.) $D$ follows from Eq. (32.15).

```text
   U    -<K>/N   W_reg     W_total   D (Drude)   D/D(U=0)
  0.0   1.3066   0.00000   2.05234    0.65328    1.0000
  1.0   1.2894   0.04757   2.02538    0.62956    0.9637
  2.0   1.2348   0.23564   1.93961    0.54239    0.8303
  4.0   1.0179   0.88856   1.59888    0.22610    0.3461
  6.0   0.7923   1.07393   1.24457    0.05432    0.0831
  8.0   0.6347   0.95613   0.99699    0.01301    0.0199
 10.0   0.5258   0.81450   0.82597    0.00365    0.0056
 12.0   0.4473   0.69886   0.70263    0.00120    0.0018
 16.0   0.3428   0.53795   0.53854    0.00019    0.0003
U = 12.0: -<K>/N = 0.4473, t-J prediction 8(1/4 - e_H)/U = 0.4709  (e_H = -0.4564)
U = 16.0: -<K>/N = 0.3428, t-J prediction 8(1/4 - e_H)/U = 0.3532
```

![Optical conductivity of the 8-site Hubbard ring: regular part for several U (left) and decomposition of the f-sum-rule weight into Drude and incoherent parts versus U (right).](../figures/ch32/optical_weight_ed.png)

Three lessons. (i) $W_{\rm reg}$ is not monotonic: it grows while weight moves from the Drude peak to the Hubbard band, then falls as $4t^2/U$ once nearly all the weight is incoherent and the total shrinks. (ii) At large $U$ the kinetic energy follows the strong-coupling result $-\langle K\rangle/N\to(8t^2/U)(\tfrac14-e_H)$, with $e_H$ the Heisenberg energy per site, to within 5% at $U=12$ and 3% at $U=16$. (iii) The 1D half-filled Hubbard chain is a Mott insulator for any $U>0$ in the thermodynamic limit. The finite Drude weight at small $U$ is a finite-size effect, which you can confirm by checking that $D$ decreases with $N$ in Problem 32.8.

??? tip "Try this"
    1. In Part A, set the resolution to 1 meV and confirm the extracted $|\Sigma''|$ below $\Omega_0$ approaches 10 meV.
    2. In Part B, put the impurity on sublattice B and predict before running which $M$ peak lights up at $E=-2t$.
    3. In Part C, switch to periodic boundary conditions and explain why $D$ at small $U$ becomes anomalous for $N=8$ (the free ground state is then an open shell, degenerate at $k=\pm\pi/2$).

## Quiz

**Q1 (single answer).** In the sudden approximation ARPES measures

- **A.** $A(\mathbf k,\omega)$ for all $\omega$;
- **B.** $A(\mathbf k,\omega)f(\omega)$ times a matrix element, convolved with resolution;
- **C.** the joint density of states;
- **D.** $\mathrm{Im}\,\chi(\mathbf k,\omega)$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Photoemission removes an electron, so only the occupied part, weighted by $f(\omega)$, appears. A is wrong.
    2. The sum over final states of $|\langle m|c_{\mathbf k}|i\rangle|^2$ is the removal spectral function, Eq. (32.3).
    3. The dipole matrix element and resolution multiply and convolve it. C and D are particle-hole (two-particle) quantities.

**Q2 (multiple answers).** Why are self-energies extracted from MDCs rather than EDCs?

- **A.** With a $k$-independent $\Sigma$ and a linear band, the MDC is an exact Lorentzian in $k$.
- **B.** The EDC lineshape is distorted by the $\omega$ dependence of $\Sigma$ and by the Fermi function.
- **C.** MDCs do not need any assumption about the bare band.
- **D.** The MDC background is roughly constant in $k$ over a narrow window.

??? success "Answer and line-by-line reasoning"
    **A, B, D.**

    1. Eq. (32.5) shows A.
    2. At fixed $k$, $\Sigma(\omega)$ varies across the peak, and $f(\omega)$ cuts it near $E_F$, so B holds.
    3. Eq. (32.6) needs $\varepsilon(k)$ to turn $k_m$ into $\Sigma'$. C is false, and this is the main systematic error.
    4. D is true over a narrow $k$ window and is why a constant background is fitted.

**Q3 (single answer).** An Einstein mode at $\Omega_0$ with coupling $\lambda$ produces at $T=0$:

- **A.** a step in $\Sigma''$ at $\Omega_0$ and a logarithmic peak in $|\Sigma'|$ at $\Omega_0$;
- **B.** a peak in $\Sigma''$ at $\Omega_0$ and a step in $\Sigma'$;
- **C.** a velocity enhancement by $1+\lambda$ below $\Omega_0$;
- **D.** no feature unless the mode is magnetic.

??? success "Answer and line-by-line reasoning"
    **A.**

    1. Emission becomes possible for $|\omega|>\Omega_0$, giving a step in $\Sigma''$.
    2. The Kramers-Kronig transform of a step is the logarithm in Eq. (32.8), singular at $\Omega_0$.
    3. The velocity is *reduced* by $1+\lambda$ (C wrong). The kink does not identify the boson (D wrong).

**Q4 (single answer).** The T-matrix for a point impurity of strength $V$ has a bound state when

- **A.** $VG^0_{\rm loc}(\omega)=1$ for real $\omega$ outside the band;
- **B.** $V$ exceeds the bandwidth for any lattice;
- **C.** $\mathrm{Im}\,G^0_{\rm loc}=0$ inside the band;
- **D.** $V<0$ only.

??? success "Answer and line-by-line reasoning"
    **A.**

    1. $T=V/(1-VG^0_{\rm loc})$ has a pole where the denominator vanishes.
    2. Outside the band, $G^0_{\rm loc}$ is real and monotonic, so the condition can be met. The pole is a true bound state.
    3. In 1D and 2D, where $G^0_{\rm loc}$ diverges at a band edge, a bound state forms for any $V$ of the right sign, so B is not the general criterion. A repulsive $V$ binds above the band, so D is wrong.

**Q5 (multiple answers).** In scslib's kagome model at the $M_1$ point:

- **A.** the $E=0$ state lives entirely on sublattice B;
- **B.** the $E=-2t$ state is $(A+C)/\sqrt2$;
- **C.** an impurity on sublattice A scatters strongly between $M_1$ and $M_2$ at $E=0$;
- **D.** at $E=-2t$, an A impurity gives a QPI peak at $\mathbf q=M_3$.

??? success "Answer and line-by-line reasoning"
    **A, B, D.**

    1. Eq. (32.12) gives A and B. Lab 32 prints $[0,1,0]$ and $[0.5,0,0.5]$.
    2. At $E=0$ the $M_1$ and $M_2$ states live on B and C, with zero weight on A. The A impurity cannot connect them, so C is false.
    3. At $-2t$, $M_1$ and $M_2$ both contain A, so $\mathbf q=M_1-M_2\equiv M_3$ is allowed. The lab finds a peak 4.96 times the median.

**Q6 (single answer).** The restricted f-sum rule of a one-band lattice model states that $\int_0^\infty\mathrm{Re}\,\sigma\,d\omega$ equals

- **A.** $\pi ne^2/2m$ independent of interactions;
- **B.** $\frac\pi2\langle-K_x\rangle/N$, which decreases as correlations localise electrons;
- **C.** $\pi D$;
- **D.** zero in a Mott insulator.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (32.15).
    2. A is the continuum (all-band) sum rule.
    3. C omits the regular part. D is wrong because in a Mott insulator the weight moves to $\omega\sim U$ and is not zero (Lab 32: $W_{\rm total}=0.54$ at $U=16$).

**Q7 (multiple answers).** In inelastic neutron scattering:

- **A.** only spin components perpendicular to $\mathbf q$ contribute;
- **B.** $S(\mathbf q,-\omega)=e^{-\beta\omega}S(\mathbf q,\omega)$;
- **C.** the integrated intensity over all $\mathbf q$ and $\omega$ gives $S(S+1)$ per site;
- **D.** the magnetic form factor grows with $|\mathbf q|$.

??? success "Answer and line-by-line reasoning"
    **A, B, C.**

    1. A is the polarisation factor in Eq. (32.17).
    2. B is detailed balance.
    3. C is the total-moment sum rule.
    4. $F(\mathbf q)$ is the Fourier transform of a localised density, so it *decreases* with $|\mathbf q|$. D is false.

**Q8 (single answer).** The Korringa ratio $T_1TK^2/\mathcal S_0$ well below 1 indicates

- **A.** ferromagnetic fluctuations;
- **B.** antiferromagnetic fluctuations at large $\mathbf q$;
- **C.** a conventional superconductor;
- **D.** an orbital (van Vleck) Knight shift.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $1/T_1T$ sums $\chi''(\mathbf q)/\omega$ over all $\mathbf q$; $K$ measures only $\chi(\mathbf q=0)$.
    2. Antiferromagnetic fluctuations enhance the former but not the latter, so $1/T_1T$ is large compared with $K^2$ and the ratio $T_1TK^2$ is small.
    3. Ferromagnetic fluctuations do the opposite (A gives a ratio above 1).

**Q9 (single answer).** The Lifshitz-Kosevich temperature factor $R_T=X/\sinh X$ arises from

- **A.** Landau-level broadening by impurities;
- **B.** the Fourier transform of $-\partial f/\partial\epsilon$ evaluated at the oscillation "time" $2\pi p/\omega_c$;
- **C.** the Zeeman splitting;
- **D.** the Berry phase.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The oscillatory DOS term is convolved with the thermal window.
    2. The Fourier transform of $\frac\beta4\mathrm{sech}^2(\beta\epsilon/2)$ is $(\pi\tau/\beta)/\sinh(\pi\tau/\beta)$, which gives Eq. (32.22).
    3. A gives the Dingle factor. C gives the spin factor $\cos(\pi pgm^*/2m_e)$. D shifts the phase.

**Q10 (multiple answers).** Which statements about the kagome-metal literature are fair?

- **A.** The $2\times2$ charge order of AV3Sb5 is seen by STM, X-rays, NMR and quantum oscillations.
- **B.** Time-reversal-symmetry breaking in the charge-ordered state is established beyond doubt by μSR.
- **C.** ARPES resolves van Hove singularities near $E_F$ at $M$ and distinguishes their sublattice character.
- **D.** Chirality of the charge order seen by STM is reproduced by all groups.

??? success "Answer and line-by-line reasoning"
    **A, C.**

    1. A: several probes agree on the existence and wavevector of the charge order.
    2. B: the μSR signal is small and contested, and other probes disagree, so this is not established.
    3. C: Kang et al. (2022) did this.
    4. D: chirality and its field switching have not been reproduced by all groups.

## Practice problems

### Problem 32.1 — Kramers-Kronig of a Fermi-liquid self-energy  (difficulty: ★★☆)

Take $\Sigma''(\omega)=-\beta\omega^2/(1+\omega^2/\omega_c^2)$ (the capped Fermi-liquid form of Lab 32). Show that $-\partial_\omega\Sigma'(0)=\beta\omega_c$.

??? success "Solution (line by line)"
    **Step 1 (formula).** From Eq. (32.7), differentiating under the integral at $\omega=0$ and subtracting $\Sigma''(0)$ (a constant has zero Hilbert transform) to make the integral converge:

    $$
    -\partial_\omega\Sigma'(0)=-\frac1\pi\int_{-\infty}^{\infty}d\omega'\,\frac{\Sigma''(\omega')-\Sigma''(0)}{\omega'^2}.
    $$

    **Step 2 (insert).** $\Sigma''(0)=0$, so the integrand is $-\beta/(1+\omega'^2/\omega_c^2)$:

    $$
    -\partial_\omega\Sigma'(0)=\frac{\beta}{\pi}\int_{-\infty}^{\infty}\frac{d\omega'}{1+\omega'^2/\omega_c^2}=\frac{\beta}{\pi}\,\pi\omega_c .
    $$

    **Step 3 (result).**

    $$
    \boxed{-\partial_\omega\Sigma'(0)=\beta\omega_c}
    $$

    **Step 4 (cross-check with an analytic function).** $\Sigma(\omega)=-i\beta\omega_c^2-\dfrac{\beta\omega_c^3}{\omega+i\omega_c}$ has its only pole at $\omega=-i\omega_c$, so it is analytic in the upper half plane. Using $\frac{1}{\omega+i\omega_c}=\frac{\omega-i\omega_c}{\omega^2+\omega_c^2}$, its imaginary part is $-\beta\omega_c^2+\beta\omega_c^4/(\omega^2+\omega_c^2)=-\beta\omega^2/(1+\omega^2/\omega_c^2)$, as required. Its real part is $-\beta\omega_c^3\,\omega/(\omega^2+\omega_c^2)$, whose slope at 0 is $-\beta\omega_c$.

    **Sanity check.** With $\beta=0.8$ eV$^{-1}$ and $\omega_c=0.5$ eV this gives 0.4. Added to the boson $\lambda=0.6$, that is the lab's $\lambda_{\rm tot}=1.0$; the lab's numerical transform gives 1.0014. The derivative formula of Step 1 never needs the analytic continuation.

### Problem 32.2 — MDC width and lifetime  (difficulty: ★☆☆)

An MDC at $\omega=-50$ meV has HWHM $0.02$ Å$^{-1}$, and the bare velocity is $v_0=2$ eV Å. Find $|\Sigma''|$, the quasiparticle lifetime and the mean free path if $v^*=1$ eV Å.

??? success "Solution (line by line)"
    **Step 1.** $|\Sigma''|=v_0\Gamma_k=2\times0.02=0.04$ eV.

    **Step 2.** The quasiparticle pole sits at width $Z|\Sigma''|$ with $Z=v^*/v_0=0.5$ (for a $k$-independent $\Sigma$). The decay rate of $|G|^2$ gives the lifetime $\tau=\hbar/(2Z|\Sigma''|)=6.58\times10^{-16}\,{\rm eV\,s}/0.04\,{\rm eV}=16$ fs. (Some authors drop the 2 or the $Z$; say which convention you use.)

    **Step 3.** Mean free path: $\ell=v^*\tau$ with $v^*/\hbar=1\,{\rm eV\,Å}/6.58\times10^{-16}\,{\rm eV\,s}=1.52\times10^{15}$ Å/s, so $\ell=1.52\times10^{15}\times1.65\times10^{-14}=25$ Å.

    **Step 4 (check from the MDC alone).** A Lorentzian of HWHM $\Gamma_k$ in $k$ is an amplitude $e^{-\Gamma_k|x|}$ in real space, i.e. an intensity decay length $1/(2\Gamma_k)=25$ Å. The MDC width measures $\ell$ directly, with no need for $v_0$.

    $$
    \boxed{|\Sigma''|=40\ {\rm meV},\quad \tau\approx16\ {\rm fs},\quad \ell\approx25\ \text{Å}}
    $$

    **Sanity check.** 25 Å is about five lattice spacings: a strongly scattered but still coherent quasiparticle at 50 meV.

### Problem 32.3 — Kagome $M$-point Hamiltonian  (difficulty: ★★☆)

Using $H_{ab}=-2t\cos(\mathbf k\cdot\boldsymbol\delta_{ab})$, compute $H(M_2)$ with $M_2=\mathbf b_2/2$, $\mathbf b_2=2\pi(0,2/\sqrt3)$, and find which sublattice carries the $E=0$ state.

??? success "Solution (line by line)"
    **Step 1.** $M_2=(0,2\pi/\sqrt3)$.

    **Step 2.** $M_2\cdot\boldsymbol\delta_{AB}=0$. $M_2\cdot\boldsymbol\delta_{AC}=\frac{2\pi}{\sqrt3}\frac{\sqrt3}{4}=\frac\pi2$. $M_2\cdot\boldsymbol\delta_{BC}=\frac\pi2$.

    **Step 3.** $\cos0=1$ and $\cos\frac\pi2=0$, so only $H_{AB}=H_{BA}=-2t$ survives:

    $$
    H(M_2)=-2t\begin{pmatrix}0&1&0\\1&0&0\\0&0&0\end{pmatrix}.
    $$

    **Step 4.** Eigenstates: $(A\pm B)/\sqrt2$ at $\mp2t$ and pure C at $E=0$.

    $$
    \boxed{E=0\ \text{state on sublattice C at }M_2}
    $$

    **Sanity check.** Lab 32 prints $[0,0,1]$ for $M_2$ at $E=0$ and $[0.5,0.5,0]$ at $-2t$.

### Problem 32.4 — Bound state of a kagome impurity in the flat band  (difficulty: ★★★)

Show that for the kagome lattice, $G^0_{\rm loc}(\omega)$ has a pole at $\omega=2t$ with residue $1/3$ per site, and deduce that $T(\omega)$ vanishes at $\omega=2t$ for any $V\neq0$. Interpret.

??? success "Solution (line by line)"
    **Step 1.** $G^0_{aa}(\omega)=\frac1N\sum_{\mathbf k,n}\frac{|u_{na}(\mathbf k)|^2}{\omega-\varepsilon_n(\mathbf k)}$. The flat band $n=3$ has $\varepsilon=2t$ for all $\mathbf k$.

    **Step 2.** By $C_3$ symmetry, $\frac1N\sum_{\mathbf k}|u_{3a}|^2$ is the same for $a=A,B,C$ and the three sum to 1, so each is $1/3$. Hence $G^0_{aa}\simeq\frac{1/3}{\omega-2t}+$ regular.

    **Step 3.** $T=V/(1-VG^0_{\rm loc})$. As $\omega\to2t$, $G^0_{\rm loc}\to\infty$ and $T\to-1/G^0_{\rm loc}\to0$.

    $$
    \boxed{T(2t)=0\ \text{for any }V}
    $$

    **Step 4 (interpretation).** The flat band is spanned by localised hexagon states. Those not touching the impurity site are exact eigenstates of $H_0+V$, and only a measure-zero combination is affected. The LDOS change at $2t$ comes from the pole structure of $G^0TG^0$, not from $T$. In practice, flat-band QPI is dominated by the impurity's effect on nearby hexagon states, a real-space rather than a $\mathbf q$-space picture.

    **Sanity check.** The weight $1/3$ per site is the flat band's share of the 3-band DOS: one band out of three.

### Problem 32.5 — Drude weight of free fermions on a ring  (difficulty: ★★☆)

For free spinful fermions on an $N$-site ring with hopping $t$ (no interactions), show $W_{\rm reg}=0$ and $D=-\langle K\rangle/(2N)$. Evaluate $-\langle K\rangle/N$ at half filling for $N\to\infty$ and compare with the lab's 1.3066 for $N=8$ (APBC).

??? success "Solution (line by line)"
    **Step 1.** $J_x=\sum_{k\sigma}2t\sin k\,n_{k\sigma}$ is diagonal in the momentum basis, so $J_x|0\rangle\propto|0\rangle$ and $\langle n|J_x|0\rangle=0$ for $n\neq0$. Hence $W_{\rm reg}=0$, and Eq. (32.14) gives $D=-\langle K\rangle/(2N)$.

    **Step 2.** At half filling, $-\langle K\rangle/N=\frac{2}{N}\sum_{|k|<\pi/2}2t\cos k\to2\int_{-\pi/2}^{\pi/2}\frac{dk}{2\pi}2t\cos k=\frac{4t}{\pi}=1.2732t$.

    **Step 3.** For $N=8$ with APBC, $k=\pm\pi/8,\pm3\pi/8$ are occupied (two spins each): $-\langle K\rangle/N=\frac{2\cdot2t}{8}\cdot2[\cos(\pi/8)+\cos(3\pi/8)]=\frac{t}{2}\cdot2(0.9239+0.3827)=1.3066t$.

    $$
    \boxed{-\langle K\rangle/N=1.3066\ (N=8),\ \to4/\pi=1.2732\ (N\to\infty)}
    $$

    **Sanity check.** Matches the lab's $U=0$ row exactly, and $D=0.65328$ is half of it.

### Problem 32.6 — Neutron sum rule for a spin-1/2 dimer  (difficulty: ★★☆)

Two spins-1/2 with $H=J\mathbf S_1\cdot\mathbf S_2$, $J>0$, at $T=0$. Compute $S^{zz}(\mathbf q,\omega)$ and verify the total-moment sum rule.

??? success "Solution (line by line)"
    **Step 1.** The ground state is the singlet $|s\rangle$ at $-3J/4$. The triplet is at $+J/4$, gap $J$.

    **Step 2.** $S^z_{\mathbf q}=\frac{1}{\sqrt2}(S_1^ze^{-i\mathbf q\cdot\mathbf r_1}+S_2^ze^{-i\mathbf q\cdot\mathbf r_2})$ (normalised by $\sqrt N$, $N=2$). On the singlet, $S_1^z|s\rangle=-S_2^z|s\rangle=\frac12|t_0\rangle$.

    **Step 3.** $\langle t_0|S^z_{\mathbf q}|s\rangle=\frac{1}{2\sqrt2}(e^{-i\mathbf q\cdot\mathbf r_1}-e^{-i\mathbf q\cdot\mathbf r_2})$, with modulus squared $\frac{1}{8}\cdot2(1-\cos\mathbf q\cdot\mathbf d)=\frac14(1-\cos\mathbf q\cdot\mathbf d)$.

    **Step 4.** $S^{zz}(\mathbf q,\omega)=\frac14(1-\cos\mathbf q\cdot\mathbf d)\,\delta(\omega-J)$.

    **Step 5.** Sum rule: average over $\mathbf q$ (the cosine averages to zero) to get $\frac14$ per component. Times three components gives $\frac34=S(S+1)$.

    $$
    \boxed{S^{zz}=\tfrac14(1-\cos\mathbf q\cdot\mathbf d)\,\delta(\omega-J)}
    $$

    **Sanity check.** The intensity vanishes at $\mathbf q=0$ because total spin is conserved, and the $\mathbf q$ modulation measures the dimer length. This is how dimers are identified in INS.

### Problem 32.7 — Kubo-Toyabe from a Gaussian field distribution  (difficulty: ★★☆)

Derive Eq. (32.18).

??? success "Solution (line by line)"
    **Step 1.** For a field $\mathbf B$ at polar angle $\theta$, $P_z(t)=\cos^2\theta+\sin^2\theta\cos\omega t$ with $\omega=\gamma_\mu B$.

    **Step 2.** For isotropic Gaussian components of width $\Delta$ (in frequency units), the orientation is uniform: $\langle\cos^2\theta\rangle=\frac13$ and $\langle\sin^2\theta\rangle=\frac23$, independent of $|\omega|$.

    **Step 3.** $|\omega|$ has the Maxwell distribution $p(\omega)=\sqrt{\frac2\pi}\frac{\omega^2}{\Delta^3}e^{-\omega^2/2\Delta^2}$.

    **Step 4.** $\langle\cos\omega t\rangle=\sqrt{\frac2\pi}\frac{1}{\Delta^3}\int_0^\infty\omega^2e^{-\omega^2/2\Delta^2}\cos\omega t\,d\omega$. Use $\int_0^\infty e^{-\omega^2/2\Delta^2}\cos\omega t\,d\omega=\sqrt{\frac\pi2}\Delta e^{-\Delta^2t^2/2}$ and $\omega^2\cos\omega t=-\partial_t^2\cos\omega t$:

    $$
    \langle\cos\omega t\rangle=-\frac{1}{\Delta^2}\partial_t^2e^{-\Delta^2t^2/2}=(1-\Delta^2t^2)e^{-\Delta^2t^2/2}.
    $$

    **Step 5.** Combine:

    $$
    \boxed{G_{\rm KT}(t)=\tfrac13+\tfrac23(1-\Delta^2t^2)e^{-\Delta^2t^2/2}}
    $$

    **Sanity check.** $G(0)=1$. The minimum is at $\Delta t=\sqrt3$. $G\to1/3$ at long times, the static "1/3 tail" that distinguishes static from dynamic fields.

### Problem 32.8 — Finite-size Drude weight  (difficulty: ★★★, computational)

Modify Lab 32 Part C to $N=6$ and $N=10$ at half filling ($N=10$ has dimension 63504). Use closed-shell boundary conditions: antiperiodic for $N=4m$, periodic for $N=4m+2$. Compute $D(U=4)$ and decide whether it extrapolates to zero.

??? success "Solution (line by line)"
    **Step 1.** Replace `N = 8` and build `Tm`, `dx` the same way; for periodic boundaries set the boundary sign `s` to $+1$. For $N=10$ use `eigsh` on the sparse matrix. Lanczos with about 150 steps converges $\sigma_{\rm reg}$.

    **Step 2.** Record $D(U=4)$ for $N=6,8,10$. $N=8$ gives $0.2261$ (lab). In a Mott insulator with charge gap $\Delta_c$, the Drude weight falls off as $e^{-N/\xi}$ with $\xi\sim v/\Delta_c$.

    **Step 3.** Plot $\ln D$ against $N$. A straight line with negative slope means an insulator. Saturation at a finite value would mean a metal.

    $$
    \boxed{D(N)\propto e^{-N/\xi}\ \Rightarrow\ D\to0}
    $$

    **Sanity check.** For $U=4t$ the Lieb-Wu charge gap is about $1.3t$, so $\xi$ is a few sites. Three sizes give a rough $\xi$. With open-shell boundary conditions the free ground state is degenerate and $D$ can even come out negative.

## Research project — Sublattice-resolved QPI as a fingerprint of charge order in AV3Sb5

!!! info "At a glance"
    **Question:** Can sublattice-resolved QPI near the $M$-point van Hove singularities distinguish candidate $2\times2$ charge orders in AV3Sb5 (real bond order, imaginary loop-current order, mixtures; star-of-David versus tri-hexagonal)? **Test beds:** a multi-orbital kagome model of CsV3Sb5 fitted to DFT (from published Wannier fits, or your own if you run DFT), with Lab 32's three-band model as a control. **Methods:** mean-field $2\times2$ order on a 12-site unit cell, exact T-matrix QPI with true orbital positions and Wannier tails, comparison with published STM maps. **Compute:** workstation; DFT and Wannierisation (optional) a few hundred core-hours. **Target journals:** Phys. Rev. B; npj Quantum Materials if the fingerprint is robust against tip and orbital assumptions.

### Why it matters

The symmetry of the charge order in AV3Sb5 — whether it breaks time reversal, whether it is chiral — is the central contested question in the field. STM sees the charge order, but QPI interpretation has relied on JDOS arguments that ignore exactly the sublattice structure that, Section 32.3.4 shows, decides which scattering vectors appear. A calculation that predicts distinct, testable QPI patterns for each candidate order would turn existing and future STM data into a discriminating measurement.

### The open question (what is not known, stated precisely)

For each candidate $2\times2$ order with gap scale fixed to the experimental CDW gap (tens of meV): (a) which $\mathbf q$ peaks, at which energies, and on which sublattice-resolved maps, differ between real and imaginary orders by more than the expected noise? (b) Do these differences survive Wannier tails (STM measures the vacuum tail, not the site), multiple orbitals and realistic impurity potentials? There is a substantial QPI and STM literature on AV3Sb5: **search arXiv for "CsV3Sb5 quasiparticle interference", "kagome sublattice interference" and "loop current STM" before starting**, and recast the question if part of it has been answered.

### Plan, step by step

1. Reproduce Lab 32 Part B. *Checkpoint:* T-matrix versus supercell difference below $10^{-12}$; at $E=-2t$ the $M_3$ peak is about 5 times the median and the $M_{1,2}$ peaks about 1.3. Then add a $2\times2$ supercell with bond modulation $\delta t_{ij}$ (real, tri-hexagonal or star-of-David) or $i\delta t_{ij}$ (loop currents) of the symmetric patterns in the literature. *Checkpoint:* the spectrum has gaps at the folded $M$ points that grow linearly with the bond modulation, and the real orders preserve time reversal (the QPI map is symmetric under $\mathbf q\to-\mathbf q$ for any single impurity).
2. Generalise the T-matrix to the 12-band supercell. $G^0$ is now $12\times12$. Use Eq. (32.11) with the true atomic positions and check against a brute-force supercell of at least $48\times48$ cells.
3. Compute QPI at energies through the CDW gap for impurities on each inequivalent site. Average over impurity sites with plausible weights.
4. Replace on-site LDOS by an orbital-tail model: a Gaussian or Slater orbital per site evaluated at tip height $z$ (a Tersoff-Hamann continuum LDOS). Check which features survive.
5. Move to a DFT-derived multi-orbital model (V $d$ and Sb $p$) and repeat 3-4 for the most discriminating energies.
6. Compare with published QPI maps. Identify which candidate orders are inconsistent with the data and which are indistinguishable.

### What makes it publishable

A table of "distinguishing observables" — specific $\mathbf q$, energies and sublattice maps — with quantitative contrast ratios for each candidate order, robust to the orbital-tail and impurity models, and a direct confrontation with at least one published data set. A negative result is also publishable if carefully documented: QPI cannot distinguish real from imaginary order at the experimental resolution.

### Risks, controls and how to know you are wrong

- *Risk:* features depend on the impurity potential. *Control:* scan $V$ from weak to unitary and over site types, and report only features stable across the scan.
- *Risk:* the three-band model misses the Sb $p$ and V $d$ orbital structure. *Control:* steps 4-5. Never claim a fingerprint seen only in the three-band model.
- *Risk:* time-reversal-odd orders produce QPI differences only through $\mathbf q\to-\mathbf q$ asymmetry, which STM drift and setup effects mimic. *Control:* predict which symmetry of the map changes, and quantify the asymmetry against an estimate of drift.
- *How to know you are wrong:* the T-matrix and supercell results disagree, the CDW spectrum lacks the expected gaps, or the result changes when the BZ sampling is doubled.

### Starting point in this repository

`code/labs/ch32_spectroscopy.py` Part B (functions `hk_grid`, `real_space_G`, `tmatrix_ldos`, `qpi`, `peak_at`); `code/scslib/lattices.py` for the kagome geometry and supercells; [Chapter 19](ch19-density-waves.md) for mean-field density waves; [Chapter 29](ch29-kagome-metals.md) for the candidate orders.

## Further reading

- A. Damascelli, Z. Hussain and Z.-X. Shen, "Angle-resolved photoemission studies of the cuprate superconductors", Rev. Mod. Phys. **75**, 473 (2003). The sudden approximation, matrix elements and lineshape analysis.
- J. A. Sobota, Y. He and Z.-X. Shen, "Angle-resolved photoemission studies of quantum materials", Rev. Mod. Phys. **93**, 025006 (2021).
- J. Tersoff and D. R. Hamann, "Theory of the scanning tunneling microscope", Phys. Rev. B **31**, 805 (1985).
- J. E. Hoffman et al., "Imaging quasiparticle interference in Bi2Sr2CaCu2O8+δ", Science **297**, 1148 (2002); Q.-H. Wang and D.-H. Lee, Phys. Rev. B **67**, 020511 (2003) (T-matrix QPI).
- D. N. Basov, R. D. Averitt, D. van der Marel, M. Dressel and K. Haule, "Electrodynamics of correlated electron materials", Rev. Mod. Phys. **83**, 471 (2011); M. M. Qazilbash et al., Nat. Phys. **5**, 647 (2009) (kinetic-energy ratio).
- M. Dressel and G. Grüner, *Electrodynamics of Solids* (Cambridge University Press, 2002).
- L. J. P. Ament, M. van Veenendaal, T. P. Devereaux, J. P. Hill and J. van den Brink, "Resonant inelastic x-ray scattering studies of elementary excitations", Rev. Mod. Phys. **83**, 705 (2011); M. Le Tacon et al., Nat. Phys. **7**, 725 (2011).
- G. L. Squires, *Introduction to the Theory of Thermal Neutron Scattering* (Cambridge University Press); T.-H. Han et al., Nature **492**, 406 (2012) (herbertsmithite continuum).
- C. P. Slichter, *Principles of Magnetic Resonance* (Springer, 3rd ed. 1990); D. Shoenberg, *Magnetic Oscillations in Metals* (Cambridge University Press, 1984).
- S. L. Kiesel and R. Thomale, "Sublattice interference in the kagome Hubbard model", Phys. Rev. B **86**, 121105 (2012).
- M. Kang et al., "Twofold van Hove singularity and origin of charge order in topological kagome superconductor CsV3Sb5", Nat. Phys. **18**, 301 (2022).
- Y.-X. Jiang et al., Nat. Mater. **20**, 1353 (2021); H. Zhao et al., Nature **599**, 216 (2021); H. Chen et al., Nature **599**, 222 (2021) (STM on AV3Sb5).
- C. Mielke III et al., "Time-reversal symmetry-breaking charge order in a kagome superconductor", Nature **602**, 245 (2022) — read alongside later work that questions the interpretation.
- C. Mu et al., Chin. Phys. Lett. **38**, 077402 (2021) (NMR/NQR on CsV3Sb5); B. R. Ortiz et al., Phys. Rev. X **11**, 041030 (2021) (quantum oscillations).
- M. Kang et al., Nat. Mater. **19**, 163 (2020) (FeSn); J.-X. Yin et al., Nature **562**, 91 (2018) (Fe3Sn2).
