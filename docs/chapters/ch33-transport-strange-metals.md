# Chapter 33 — Transport, strange metals and Planckian dissipation

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch33-transport-strange-metals/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch33-transport-strange-metals/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive Drude and Boltzmann transport in the relaxation-time approximation, compute the conductivity of a kagome band, and see where the quasiparticle picture must fail: the Mott-Ioffe-Regel limit.
    - Separate the temperature laws of resistivity ($T^2$, $T^5$, $T$) by their microscopic origin, and state carefully what "Planckian dissipation" and "strange metal" mean and do not mean.
    - Use the Hall effect, the Hall angle and the Wiedemann-Franz law as diagnostics, and know their classic violations.
    - Derive the large-$N$ saddle point of the Sachdev-Ye-Kitaev model, its conformal solution and its Planckian decay rate, and check it against exact diagonalisation.
    - Compute the intrinsic anomalous Hall conductivity from Berry curvature, compare with Co3Sn2S2 and Mn3Sn, assess the giant anomalous Hall claims in AV3Sb5, and meet the thermal Hall effect of neutral excitations.

**Prerequisites:** Chapters [4](ch04-linear-response.md), [5](ch05-fermi-liquid.md), [31](ch31-topology-correlations.md); helpful: [10](ch10-exact-diagonalisation.md), [27](ch27-heavy-fermions.md), [28](ch28-cuprates-nickelates.md), [29](ch29-kagome-metals.md) · **Lab:** `code/labs/ch33_transport_strange_metals.py` · **Test beds:** kagome tight-binding model; kagome metals AV3Sb5, Co3Sn2S2, Mn3Sn; cuprates, heavy fermions and graphene as reference cases; the SYK model.

Transport is the oldest and the most widely available probe of correlated metals, and the one whose interpretation is most model dependent. A resistivity curve is a single number per temperature, compressed from the whole spectrum of excitations. This chapter builds the standard machinery (Drude, Boltzmann, Kubo), and uses it to ask what transport can and cannot tell us about correlations — especially in "strange metals", where the machinery itself is in doubt.

Conventions: $\hbar=e=k_B=1$ in derivations unless restored; scslib's kagome model $H=-t\sum c^\dagger c$, $t>0$, lattice constant $a=1$; Berry curvature $\Omega=\nabla\times\mathbf A$ with $\mathbf A=i\langle u|\nabla u\rangle$, as in [Chapter 31](ch31-topology-correlations.md).

## 33.1 Drude: the template

Treat carriers of charge $-e$, mass $m$ and density $n$ as classical particles that lose their momentum at rate $1/\tau$:

$$
\frac{d\mathbf p}{dt}=-e(\mathbf E+\mathbf v\times\mathbf B)-\frac{\mathbf p}{\tau}.
\tag{33.1}
$$

At $\mathbf B=0$ and $\mathbf E\propto e^{-i\omega t}$, $\mathbf p=-e\tau\mathbf E/(1-i\omega\tau)$, and $\mathbf j=-ne\mathbf p/m$ gives

$$
\sigma(\omega)=\frac{ne^2\tau/m}{1-i\omega\tau},\qquad \mathrm{Re}\,\sigma(\omega)=\frac{ne^2\tau}{m}\frac{1}{1+\omega^2\tau^2}.
\tag{33.2}
$$

Its integral is $\int_0^\infty\mathrm{Re}\,\sigma\,d\omega=\frac\pi2\frac{ne^2}{m}$, independent of $\tau$: the f-sum rule of [Chapter 32](ch32-spectroscopy.md). In the clean limit the weight collapses to $\pi(ne^2/m)\delta(\omega)$, a Drude weight $D=ne^2/2m$ in the normalisation of Eq. (32.14).

In a static field $\mathbf B=B\hat z$, the steady state of Eq. (33.1) gives a resistivity tensor with $\rho_{xx}=m/(ne^2\tau)$, independent of $B$ (no magnetoresistance for one band), and $\rho_{yx}=-B/(ne)$, so the Hall coefficient is

$$
R_H=\frac{\rho_{yx}}{B}=-\frac{1}{ne}.
\tag{33.3}
$$

Two lessons survive every refinement below. The resistivity measures the *ratio* $m/n\tau$, never $\tau$ alone. The Hall coefficient of one isotropic band measures $n$ and nothing else. Everything interesting happens when these simplifications fail.

## 33.2 Boltzmann transport and the relaxation-time approximation

### 33.2.1 The linearised equation

Let $f_{n\mathbf k}(\mathbf r,t)$ be the distribution of band-$n$ quasiparticles with velocity $\mathbf v_{n\mathbf k}=\nabla_{\mathbf k}\varepsilon_{n\mathbf k}$. The semiclassical equations $\dot{\mathbf r}=\mathbf v$ and $\dot{\mathbf k}=-\mathbf E-\mathbf v\times\mathbf B$ (charge $-1$) give the Boltzmann equation

$$
\partial_tf+\mathbf v\cdot\nabla_{\mathbf r}f+\dot{\mathbf k}\cdot\nabla_{\mathbf k}f=I[f].
\tag{33.4}
$$

In the **relaxation-time approximation** (RTA), $I[f]=-(f-f^0)/\tau_{\mathbf k}$. For a uniform static $\mathbf E$ and $\mathbf B=0$, write $f=f^0+\delta f$ and keep first order: $-\mathbf E\cdot\mathbf v\,\partial_\varepsilon f^0=-\delta f/\tau$, so $\delta f=\tau\,\mathbf E\cdot\mathbf v\,\partial_\varepsilon f^0$. The current $\mathbf j=-2\int\frac{d^dk}{(2\pi)^d}\sum_n\mathbf v\,\delta f$ (factor 2 for spin) gives

$$
\boxed{\sigma_{ab}=2e^2\sum_n\int\frac{d^dk}{(2\pi)^d}\,\tau_{n\mathbf k}\,v^a_{n\mathbf k}v^b_{n\mathbf k}\Big(-\frac{\partial f^0}{\partial\varepsilon}\Big)_{\varepsilon_{n\mathbf k}}}.
\tag{33.5}
$$

At low $T$, $-\partial f^0/\partial\varepsilon\to\delta(\varepsilon-\mu)$ and $\sigma$ is a Fermi-surface integral. For constant $\tau$ and a parabolic band, $\int v_x^2\delta(\varepsilon-\mu)=n/(m\cdot2)$ per spin, and Eq. (33.5) reduces to Drude, $\sigma=ne^2\tau/m$ (Problem 33.1).

### 33.2.2 What the RTA leaves out

1. **Transport versus single-particle rates.** The correct linearised collision integral for elastic impurity scattering gives a transport rate $1/\tau_{\rm tr}=\int W_{\mathbf k\mathbf k'}(1-\cos\theta_{\mathbf k\mathbf k'})$. Forward scattering does not relax current. The ARPES width (Chapter 32) and the quantum-oscillation Dingle temperature measure the single-particle rate $1/\tau=\int W$ instead, which is larger. Diagrammatically, the difference is the vertex correction to the current bubble.
2. **Momentum conservation.** Electron-electron collisions conserve total crystal momentum unless they are Umklapp processes, or unless several bands with different velocities are involved. A single parabolic band with only normal e-e scattering has *infinite* conductivity even though every quasiparticle has a finite lifetime. In a lattice like kagome, Umklapp processes are available once the Fermi surface is large enough that $\mathbf k_1+\mathbf k_2-\mathbf k_3-\mathbf k_4=\mathbf G$ can be satisfied. Near the van Hove filling they are abundant.
3. **Coherence.** Eq. (33.4) needs wavepackets smaller than the mean free path, i.e. $k_F\ell\gg1$. This sets the Mott-Ioffe-Regel limit of Section 33.4.

### 33.2.3 The kagome band (Lab 33 Part A)

Lab 33 evaluates Eq. (33.5) for the three-band kagome model on a $240\times240$ grid with constant $\tau$, using Hellmann-Feynman velocities $v^a_n=\langle u_n|\partial_aH|u_n\rangle$. Three results:

- $\sigma$ is isotropic, as $C_6$ symmetry requires for a rank-2 tensor: $|\sigma_{xx}-\sigma_{yy}|/\max\sigma_{xx}=1.5\times10^{-3}$, grid error only.
- Near the band bottom ($E=-4t$ at $\Gamma$) the band is parabolic with $m^*=2/(ta^2)$ (Problem 33.1), and Boltzmann reproduces Drude: at $\mu=-3.9t$, $\sigma/\tau=0.03157$ against $n\tau/m^*=0.03218$ (ratio 0.981). The 2% deficit is the onset of non-parabolicity.
- The conductivity per unit $\tau$ peaks at $0.4037$ at filling $n=1.206$ electrons per cell ($\mu\approx-2.3t$), just below the lower van Hove filling ($n=1.5$), where the Fermi surface is long and its velocity still large; a second, equal peak sits just above the upper van Hove energy. At the van Hove energies themselves the Fermi-surface velocity is reduced near the $M$ points, and at the Dirac energy $-t$ the Fermi surface shrinks to points. It is essentially zero ($0.0044$, from thermal smearing) when $\mu$ sits in the flat band at $+2t$, because the flat band has zero velocity.

The last point is a reminder that a large density of states does not mean a good metal. In a kagome metal with $E_F$ near a flat band, transport is carried by the dispersive bands, while thermodynamics (specific heat, susceptibility) is dominated by the flat band. The Kadowaki-Woods ratio below is then not expected to be universal.

## 33.3 Temperature laws of the resistivity

### 33.3.1 Fermi liquid: $\rho=\rho_0+AT^2$

In a Fermi liquid ([Chapter 5](ch05-fermi-liquid.md)), the quasiparticle decay rate from electron-electron collisions is set by phase space. A quasiparticle at energy $\omega$ can scatter only with partners within $\sim\max(\omega,T)$ of the Fermi surface, and the final states are restricted the same way, so

$$
\frac{1}{\tau(\omega,T)}\propto\frac{\omega^2+\pi^2T^2}{E_F}\quad(\text{3D, up to log corrections in 2D}).
\tag{33.6}
$$

If Umklapp or multiband scattering lets these collisions relax current, $\rho-\rho_0=AT^2$. Heavier quasiparticles have a smaller $E_F^*$ and larger $A$. Kadowaki and Woods observed that $A/\gamma^2$, with $\gamma$ the Sommerfeld coefficient, is roughly the same across many heavy-fermion compounds, $A/\gamma^2\approx1.0\times10^{-5}\ \mu\Omega\,{\rm cm\,(mol\,K/mJ)^2}$. Both $A\propto(m^*)^2$ and $\gamma\propto m^*$ follow from a single renormalisation, so the ratio is mass independent. It is not universal: it depends on carrier density, dimensionality and degeneracy, and generalised versions account for these. It works best as a consistency check that the same quasiparticles carry heat and charge.

### 33.3.2 Phonons: Bloch-Grüneisen

For electron-phonon scattering, $\rho\propto T^5$ well below the Debye temperature $\Theta_D$ (phase space $T^3$ times $(1-\cos\theta)\sim T^2$ for small-angle scattering) and $\rho\propto T$ above about $\Theta_D/5$, where every phonon mode is classically populated with occupation $T/\omega_q$. **T-linear resistivity by itself is therefore not exotic.** It is exotic when it persists down to temperatures far below any phonon scale, as near quantum critical points.

### 33.3.3 Strange metals

The term "strange metal" is used for metals whose resistivity is linear in $T$ over a wide range extending to low temperature, typically next to a quantum critical point or across a range of doping, with no sign of a $T^2$ regime: optimally and overdoped cuprates, several heavy-fermion compounds at field- or pressure-tuned critical points, iron-based superconductors and, in some reports, twisted bilayer graphene. Common features reported, not all present in every material: $\rho=\rho_0+A_1T$ without saturation, sometimes passing through the MIR value (Section 33.4); a Hall response not explained by one Drude band; magnetoresistance with unusual $B/T$ scaling; and optical conductivity with $\omega/T$ scaling at low energies. There is no accepted theory. Proposals include quantum critical fluctuations of an order parameter, "marginal Fermi liquid" phenomenology, strongly coupled holographic models, and models with spatially random interactions (the Yukawa-SYK models of Section 33.8).

## 33.4 The Mott-Ioffe-Regel limit and bad metals

Quasiparticle transport needs a mean free path longer than the wavelength, $k_F\ell\gtrsim1$, or at least longer than the lattice spacing, $\ell\gtrsim a$. For a 2D isotropic band with two spins, $n=k_F^2/2\pi$, $\ell=v_F\tau=\hbar k_F\tau/m$, and

$$
\sigma_{2D}=\frac{ne^2\tau}{m}=\frac{k_F^2}{2\pi}\frac{e^2\tau}{m}=\frac{e^2}{2\pi\hbar}k_F\ell=\frac{e^2}{h}\,k_F\ell .
\tag{33.7}
$$

So $k_F\ell\sim1$ means a sheet conductance of order $e^2/h=(25.8\ {\rm k\Omega})^{-1}$. For a layered material with layer spacing $d$, $\rho_{\rm MIR}\sim hd/e^2$, a few hundred $\mu\Omega$cm for $d\sim1$ nm. In 3D, $\sigma=e^2k_F^2\ell/(3\pi^2\hbar)$.

Lab 33 makes this concrete for the kagome band at the lower van Hove filling ($\mu=-2t$): the Fermi-surface averaged velocity is $v_F=0.606\,ta/\hbar$, and setting $\ell=a$ (i.e. $\tau=a/v_F$) in Eq. (33.5) gives $\sigma_{2D}=0.577\,e^2/\hbar$ per layer. With an interlayer spacing $d=0.9$ nm, typical of AV3Sb5, this is $\rho_{\rm MIR}\approx641\ \mu\Omega$cm. The number depends on the choice $\ell=a$ versus $k_F\ell=1$, so treat it as an order of magnitude.

Two behaviours are seen when the extrapolated resistivity reaches this scale:

- **Saturation.** In many intermetallics (A15 compounds are the classic case), $\rho(T)$ bends over and saturates near $\rho_{\rm MIR}$. Saturation is natural in a picture where the Drude weight is fixed and $\tau$ cannot fall below $a/v_F$.
- **Bad metals.** In cuprates, ruthenates, some iron pnictides and fullerides, $\rho$ keeps rising linearly through $\rho_{\rm MIR}$ with no feature (Emery and Kivelson coined the term; Hussey, Takenaka and Takagi reviewed the evidence). The optical sum rule explains how this is possible without a meaningful $\ell<a$: the Drude weight itself falls with temperature, as spectral weight moves to high energy (Chapter 32), so $\rho\propto1/(D\tau)$ grows because $D$ shrinks and not only because $\tau$ does. Gunnarsson, Calandra and Han showed in model calculations that saturation or its absence is controlled by the $T$ dependence of the kinetic energy. In a bad metal, quasiparticles do not exist at high $T$ and the Boltzmann equation has no foundation. DMFT ([Chapter 14](ch14-dmft.md)) captures this crossover.

## 33.5 Planckian dissipation, stated carefully

Write the T-linear scattering rate as

$$
\frac{\hbar}{\tau}=\alpha\,k_BT .
\tag{33.8}
$$

The **Planckian** scale is $\alpha\sim1$: the rate at which a system at temperature $T$ with no other energy scale can lose phase coherence, $\tau_P=\hbar/k_BT\approx7.6\times10^{-12}\,{\rm s}/T[{\rm K}]$, or $25$ fs at 300 K. Bruin, Sakai, Perry and Mackenzie (2013) took the measured T-linear slopes of many metals, combined them with quantum-oscillation masses and densities through the Drude formula, and found $\alpha$ of order 1 in all of them — including conventional metals whose T-linear resistivity is due to phonons. Legros et al. (2019) reported $\alpha\approx1$ in several cuprates near their critical dopings, with $m^*$ from specific heat.

What this establishes and what it does not:

1. **The extraction is model dependent.** Eq. (33.8) is inferred from $\rho=m^*/(ne^2\tau)$. It assumes a Drude form with the thermodynamic mass and the full carrier density, and an isotropic rate. Angle-dependent magnetoresistance in a cuprate (Grissonnanche et al. 2021) found a T-linear, isotropic component of the rate with $\alpha\approx1$ in addition to an anisotropic elastic part, which supports the picture in that material.
2. **"Planckian" is a scale, not a theorem.** There is no proven universal bound $\alpha\le1$ on transport rates. Bounds have been proposed on related quantities, such as the chaos (Lyapunov) exponent $\lambda_L\le2\pi k_BT/\hbar$ of Maldacena, Shenker and Stanford, and diffusivity bounds, but the connection to the transport rate is not universal.
3. **$\alpha\sim1$ in phonon metals shows the coincidence is broader than strange metals.** Above $\Theta_D/5$, $\hbar/\tau=2\pi\lambda_{\rm tr}k_BT$ with $\lambda_{\rm tr}\sim0.2$-$1$, giving $\alpha\sim1$-$6$.

The SYK model of Section 33.8 is the cleanest example in which a Planckian rate $\propto T$ with a universal coefficient follows from solvable many-body physics, with no quasiparticles and no phonons. The reviews of Hartnoll and Mackenzie (2022) and Phillips, Hussey and Abbamonte (2022) give two complementary perspectives.

## 33.6 The Hall effect and the Hall angle

### 33.6.1 More than one band

With several bands $i$ of density $n_i$, charge sign $s_i=\pm1$ and mobility $\mu_i=e\tau_i/m_i$, conductivities add: $\sigma_i=n_ie\mu_i$. At low field,

$$
R_H=\frac{\sum_is_in_i\mu_i^2}{e\big(\sum_in_i\mu_i\big)^2},
\tag{33.9}
$$

so $R_H$ is a mobility-weighted average and can be small or change sign even when the carrier density is large. A compensated semimetal with $n_e=n_h$ has $R_H\propto(\mu_h^2-\mu_e^2)$ and a large non-saturating magnetoresistance. Kagome metals have several Fermi-surface sheets of both signs near the van Hove filling, so a single-band reading of $R_H$ is rarely safe.

### 33.6.2 Ong's geometric picture

For a 2D Fermi surface of arbitrary shape and $\mathbf k$-dependent $\tau$, the weak-field Boltzmann Hall conductivity has an elegant form (Ong 1991): define the scattering-path vector $\boldsymbol\ell_{\mathbf k}=\mathbf v_{\mathbf k}\tau_{\mathbf k}$. As $\mathbf k$ goes once round the Fermi surface, $\boldsymbol\ell_{\mathbf k}$ traces a closed curve of signed area $A_\ell$, and

$$
\sigma_{xy}^{2D}=\frac{2e^2}{h}\,\frac{A_\ell}{\ell_B^2},\qquad\ell_B^2=\frac{\hbar}{eB}.
\tag{33.10}
$$

Concave sections of the Fermi surface contribute negative area ("hole-like"). Anisotropic scattering can thus change the sign of $R_H$ without any change in the Fermi surface. This is one reason Hall data near van Hove singularities, where the curvature changes sign, are hard to interpret.

### 33.6.3 The Hall angle

In optimally doped cuprates, $\rho_{xx}\propto T$ while the Hall angle obeys $\cot\theta_H=\sigma_{xx}/\sigma_{xy}\approx A+CT^2$ (Chien, Wang and Ong 1991). In Drude theory, $\cot\theta_H=1/\omega_c\tau$ and should have the same $T$ dependence as $\rho$. Two different temperature laws suggested two different relaxation rates, a "transport" and a "Hall" rate (Anderson's proposal). Alternatives include anisotropic scattering on the Fermi surface ("hot" and "cold" spots), which via Eq. (33.10) produces different apparent $T$ dependences. The phenomenon is robust; its interpretation is not settled.

## 33.7 The Wiedemann-Franz law and its violations

Heat current $\mathbf j_Q=\sum(\varepsilon-\mu)\mathbf v\,\delta f$. In a temperature gradient with zero electric current, the RTA with an *energy-independent* $\tau$ gives the electronic thermal conductivity

$$
\kappa=2\int\frac{d^dk}{(2\pi)^d}\,\tau\,v_x^2\,\frac{(\varepsilon-\mu)^2}{T}\Big(-\frac{\partial f^0}{\partial\varepsilon}\Big)
$$

(the zero-current correction is of order $(T/E_F)^2$). The Sommerfeld integral $\int dx\,x^2(-\partial_xf)=\pi^2T^2/3$ with $x=\varepsilon-\mu$ then gives

$$
\boxed{\frac{\kappa}{\sigma T}=L_0=\frac{\pi^2}{3}\Big(\frac{k_B}{e}\Big)^2=2.44\times10^{-8}\ {\rm W\,\Omega\,K^{-2}}}
\tag{33.11}
$$

(Problem 33.3). The law holds whenever the *same* elastic process relaxes charge and heat — rigorously as $T\to0$ for elastic impurity scattering in a Fermi liquid, whatever the band structure.

**How it fails.**

- *Inelastic small-angle scattering.* A collision that moves an electron slightly across the Fermi surface changes the heat current a lot (energy changes sign relative to $\mu$) but the charge current little. So at intermediate $T$, $L<L_0$ in ordinary metals. Phonons and electron-electron scattering both do this.
- *Hydrodynamics.* When momentum-conserving collisions dominate, charge and heat currents decouple. In graphene near charge neutrality, Crossno et al. (2016) measured $L$ exceeding $L_0$ by more than an order of magnitude, the signature of a Dirac fluid.
- *Quantum criticality.* A $T\to0$ violation would signal the breakdown of Landau quasiparticles. Tanatar et al. (2007) reported a direction-dependent violation in CeCoIn5 near its field-tuned critical point. Pfau et al. (2012) reported a violation in YbRh2Si2, but later measurements disputed it, and the extrapolation to $T=0$ is delicate (phonon and magnon heat currents must be subtracted). In overdoped cuprates, the law was found to hold at $T\to0$. Treat any claimed $T\to0$ violation as provisional until reproduced.

## 33.8 The SYK model and Planckian scattering

### 33.8.1 The model

$N$ Majorana fermions, $\{\chi_i,\chi_j\}=\delta_{ij}$, with all-to-all random four-body couplings:

$$
H=\sum_{i<j<k<l}J_{ijkl}\,\chi_i\chi_j\chi_k\chi_l,\qquad\overline{J_{ijkl}}=0,\quad\overline{J_{ijkl}^2}=\frac{3!\,J^2}{N^3}.
\tag{33.12}
$$

The variance is chosen so that the energy is extensive. The model was introduced in a related spin form by Sachdev and Ye (1993) and in this Majorana form by Kitaev. Maldacena and Stanford (2016) give the standard detailed analysis. It is exactly solvable at large $N$, has no quasiparticles, a finite zero-temperature entropy, and maximal chaos.

### 33.8.2 The large-$N$ saddle point, step by step

**Step 1 (replicas not needed).** At large $N$ the disorder average of $\ln Z$ equals that of $Z$ to leading order, so average the path integral $Z=\int D\chi\,e^{-S}$ with $S=\int d\tau\big[\frac12\chi_i\partial_\tau\chi_i+H\big]$.

**Step 2 (Gaussian average).** $\overline{e^{-\int J_{ijkl}O_{ijkl}}}=e^{\frac12\overline{J^2}(\int O)^2}$ gives a bilocal interaction:

$$
\overline{Z}=\int D\chi\,\exp\Big[-\int\frac12\chi_i\partial_\tau\chi_i+\frac{3!J^2}{2N^3}\sum_{i<j<k<l}\iint d\tau d\tau'\,\chi_i\chi_j\chi_k\chi_l(\tau)\,\chi_i\chi_j\chi_k\chi_l(\tau')\Big].
$$

Reordering the Grassmann products gives $\sum_{i<j<k<l}(\chi_i\chi_j\chi_k\chi_l)(\tau)(\chi_i\chi_j\chi_k\chi_l)(\tau')=\frac{1}{4!}\big(\sum_i\chi_i(\tau)\chi_i(\tau')\big)^4$ up to subleading terms, so the exponent depends on $\chi$ only through $\frac1N\sum_i\chi_i(\tau)\chi_i(\tau')$.

**Step 3 (introduce $G$ and $\Sigma$).** Insert $1=\int DG\,\delta\big(NG(\tau,\tau')-\sum_i\chi_i(\tau)\chi_i(\tau')\big)$, writing the delta function with a Lagrange multiplier $\Sigma(\tau,\tau')$. The fermions now appear quadratically and can be integrated out, leaving

$$
\frac{S[G,\Sigma]}{N}=-\ln\mathrm{Pf}(\partial_\tau-\Sigma)+\frac12\iint d\tau d\tau'\Big[\Sigma(\tau,\tau')G(\tau,\tau')-\frac{J^2}{4}G(\tau,\tau')^4\Big].
\tag{33.13}
$$

**Step 4 (saddle point).** $N$ multiplies the whole action, so at large $N$ the integral is dominated by its stationary point. Varying $\Sigma$ and $G$:

$$
G(i\omega_n)^{-1}=-i\omega_n-\Sigma(i\omega_n),\qquad\Sigma(\tau)=J^2G(\tau)^3 .
\tag{33.14}
$$

These are the Schwinger-Dyson (SD) equations. They are the sum of all "melon" diagrams — exactly the diagrams that survive the disorder average at leading order in $1/N$. Here $G(\tau)=\langle T\chi(\tau)\chi(0)\rangle$ with $G(0^+)=\frac12$, and the free solution is $G_0(i\omega)=1/(-i\omega)$.

### 33.8.3 The conformal solution

At low frequency, $|\omega|\ll J$, drop $-i\omega$ in Eq. (33.14): $G(i\omega)\Sigma(i\omega)=-1$ and $\Sigma(\tau)=J^2G(\tau)^3$. Try $G(\tau)=b\,\mathrm{sgn}(\tau)/|\tau|^{2\Delta}$; power counting ($G\Sigma$ dimensionless requires $2\Delta+3\cdot2\Delta=2$) gives $\Delta=\frac14$. The coefficient follows from the Fourier transforms of the power laws (Problem 33.6):

$$
G_c(\tau)=b\,\frac{\mathrm{sgn}(\tau)}{|\tau|^{1/2}},\qquad b^4=\frac{1}{4\pi J^2}.
\tag{33.15}
$$

The dropped $-i\omega$ term breaks an emergent reparametrisation symmetry $\tau\to f(\tau)$ of the IR equations. Using the map $\tau\to\tan(\pi\tau/\beta)$ from the line to the thermal circle gives the finite-temperature solution

$$
G_c(\tau)=b\Big[\frac{\pi}{\beta\sin(\pi\tau/\beta)}\Big]^{1/2},\qquad0<\tau<\beta.
\tag{33.16}
$$

### 33.8.4 Planckian decay without quasiparticles

Continue Eq. (33.16) to real time, $\tau\to it$: $\sin(\pi it/\beta)=i\sinh(\pi t/\beta)$, so for $t\gg\beta$

$$
|G^R(t)|\propto\Big[\frac{\pi T}{\sinh(\pi Tt)}\Big]^{1/2}\sim e^{-\pi Tt/2}.
\tag{33.17}
$$

The decay rate is $2\pi\Delta T=\pi T/2$, independent of $J$: the only scale is temperature. This is Planckian decay in its purest form. Three related facts:

- The spectral function obeys $\omega/T$ scaling, $A(\omega,T)=\frac{1}{\sqrt{JT}}\,\Phi(\omega/T)$, obtained by Fourier transforming Eq. (33.16) after continuation. $\Phi$ is smooth, with width of order $T$ and no quasiparticle peak.
- The zero-temperature entropy is finite, $S_0/N\approx0.2324$ per Majorana, from the large-$N$ free energy. The order of limits matters: it is the $T\to0$ limit taken after $N\to\infty$. At finite $N$ the ground state is non-degenerate, but the many-body level spacing is exponentially small, $\sim e^{-S_0N}$.
- The out-of-time-order correlator grows with Lyapunov exponent $\lambda_L=2\pi T$ at strong coupling, saturating the Maldacena-Shenker-Stanford bound.

**Energy.** The internal energy follows from the saddle-point action without solving for any eigenstate:

$$
\frac{E}{N}=-\frac{J^2}{q}\int_0^\beta d\tau\,G(\tau)^q,\qquad q=4.
\tag{33.18}
$$

The derivation uses a scaling argument. Multiplying all couplings by $\lambda$ multiplies $H$ by $\lambda$, which is equivalent to $\beta\to\lambda\beta$; for the disorder-averaged $\ln Z$ it is equivalent to $J^2\to\lambda^2J^2$. Hence $\langle H\rangle=-\frac{2J^2}{\beta}\partial_{J^2}\ln Z$, and at the saddle only the explicit $J^2$ in Eq. (33.13) contributes (Problem 33.7).

### 33.8.5 From a dot to a metal

A single SYK dot has no spatial structure and no conductivity. Lattices of SYK dots coupled by random hopping (Song, Jian and Balents 2017) produce a crossover from a Fermi liquid at $T\ll E_c$ (a coherence scale set by the inter-dot hopping) to an incoherent metal with T-linear resistivity above $E_c$. A related class of 2D models — itinerant fermions coupled to a critical boson by spatially random Yukawa couplings — gives T-linear resistivity down to $T\to0$ with a Planckian coefficient, at large $N$ (Patel, Guo, Esterlis and Sachdev 2023). Whether these models capture real strange metals is open. They establish that "no quasiparticles + T-linear + Planckian" is internally consistent. The review of Chowdhury, Georges, Parcollet and Sachdev (2022) covers the field.

### 33.8.6 SYK at finite $N$: level statistics

Exact diagonalisation at small $N$ tests chaos directly. Choose a Jordan-Wigner representation of $N$ Majoranas on $N/2$ complex fermions. $H$ conserves fermion parity, so diagonalise each parity block. The spectrum of a chaotic Hamiltonian has random-matrix level repulsion. The symmetry class is set by an antiunitary particle-hole operator $P$ and depends on $N\bmod8$ (You, Ludwig and Xu 2017; García-García and Verbaarschot 2016): GOE for $N\equiv0$, GUE for $N\equiv2,6$ (where $P$ maps one parity block to the other, so each block alone has no antiunitary symmetry), and GSE for $N\equiv4$ (with a twofold Kramers-like degeneracy). A convenient diagnostic that needs no unfolding is the ratio of consecutive spacings, $r_n=\min(s_n,s_{n+1})/\max(s_n,s_{n+1})$, with $\langle r\rangle=0.5307$ (GOE), 0.5996 (GUE), 0.6744 (GSE) and 0.3863 for Poisson statistics (Atas et al. 2013).

## 33.9 The intrinsic anomalous Hall effect

### 33.9.1 Berry curvature as an anomalous velocity

In a band with Berry curvature, the semiclassical velocity acquires an anomalous term ([Chapter 31](ch31-topology-correlations.md), Eq. 31.22), $\dot{\mathbf r}=\nabla_{\mathbf k}\varepsilon-\dot{\mathbf k}\times\boldsymbol\Omega$. With $\dot{\mathbf k}=-e\mathbf E/\hbar$, the anomalous current summed over occupied states gives, in 2D,

$$
\sigma_{xy}=\frac{e^2}{\hbar}\sum_n\int\frac{d^2k}{(2\pi)^2}\,f_{n\mathbf k}\,\Omega_n(\mathbf k)\ \ \longrightarrow\ \ \frac{e^2}{h}\sum_{n\ {\rm occ}}C_n\ \text{in a gap},
\tag{33.19}
$$

with the sign conventions of Eq. (31.4). The Kubo formula gives the same result as a sum over interband matrix elements,

$$
\Omega_n(\mathbf k)=-2\,\mathrm{Im}\sum_{m\neq n}\frac{\langle n|\partial_xH|m\rangle\langle m|\partial_yH|n\rangle}{(\varepsilon_n-\varepsilon_m)^2},
\tag{33.20}
$$

which is how Lab 33 computes it. Unlike Eq. (33.5), Eq. (33.19) involves *all* occupied states, not just the Fermi surface, and no $\tau$: this is the **intrinsic** contribution. (Haldane showed that the non-quantised part can be rewritten as a Fermi-surface Berry phase.)

### 33.9.2 Intrinsic versus extrinsic

Disorder adds **skew scattering** (asymmetric scattering from spin-orbit coupled impurities, $\sigma_{xy}^{\rm skew}\propto\sigma_{xx}$, dominant in very clean samples) and **side jump** (a coordinate shift at each scattering event, independent of $\tau$ and so hard to separate from the intrinsic term). Nagaosa et al. (2010) summarise a widely used empirical classification: for $\sigma_{xx}\gtrsim10^6$ S/cm skew scattering dominates; for $10^4\lesssim\sigma_{xx}\lesssim10^6$ S/cm the AHE is roughly independent of $\sigma_{xx}$ and usually intrinsic; for poorer conductors $\sigma_{xy}\propto\sigma_{xx}^{\sim1.6}$. A scaling plot of $\sigma_{xy}$ against $\sigma_{xx}$ across temperatures or samples is the first test of whether a measured AHE is intrinsic.

### 33.9.3 Kagome magnets

- **Co3Sn2S2**, a ferromagnetic kagome Weyl semimetal ($T_C\approx175$ K): an AHE of order $10^3$ S/cm, insensitive to $\sigma_{xx}$, and in good agreement with DFT Berry-curvature calculations, which locate the curvature at gapped nodal lines and Weyl points near $E_F$ (Liu et al. 2018).
- **Mn3Sn**, a non-collinear antiferromagnet on kagome layers: an AHE of tens of S/cm at room temperature with almost no net magnetisation (Nakatsuji, Kiyohara and Higo 2015). The AHE comes from the symmetry of the magnetic order (a "cluster octupole" that breaks the same symmetries as a ferromagnet), not from a moment. Berry curvature does not need a magnetisation, only broken time reversal plus the right crystalline symmetry.
- **Scale.** Lab 33 converts one conductance quantum per layer with 1 nm spacing to $387$ S/cm. An intrinsic AHE of $10^3$ S/cm therefore means a few $e^2/h$ per layer — large but within what Berry curvature near small gaps can deliver.

### 33.9.4 The giant AHE claims in AV3Sb5

Yang et al. (2020) reported a large anomalous-Hall-like signal in KV3Sb5 below the charge-order transition, of order $10^4$ S/cm. Yu et al. (2021) reported similar behaviour in CsV3Sb5. These materials show no long-range magnetic order, so the claims prompted much discussion. The facts and the caveats:

- The signal is an antisymmetric-in-field, nonlinear component of $\rho_{yx}(B)$ at low field. It was extracted by subtracting a linear ordinary Hall background. In a multiband metal, the ordinary Hall response is itself nonlinear in $B$ (Eq. (33.9) at finite $\mu_iB$), so the separation is model dependent.
- The authors interpreted the signal as extrinsic (skew scattering, possibly from frustrated local moments or from time-reversal-breaking charge order). An intrinsic interpretation would need a Berry curvature from a time-reversal-breaking order parameter — such as the loop-current order discussed in [Chapter 29](ch29-kagome-metals.md) — whose existence is itself contested (Chapter 32, Section 32.7).
- A magnitude of $10^4$ S/cm is about 25 $e^2/h$ per layer by the conversion above, too large for an intrinsic contribution from small CDW gaps unless enhanced by unusual band features.

The honest summary: a large, nonlinear, low-field Hall signal appears below the charge-order transition. Whether it is anomalous in the strict sense, and what generates it, are open questions. The research project of this chapter is a computational test of one interpretation.

## 33.10 The thermal Hall effect

The thermal Hall conductivity $\kappa_{xy}$ (a transverse heat current in a longitudinal temperature gradient and a magnetic field) is sensitive to *neutral* excitations: magnons, phonons and, in spin liquids, emergent fermions. For bosons with band Berry curvature, Katsura, Nagaosa and Lee (2010) and Matsumoto and Murakami (2011) derived

$$
\kappa_{xy}=-\frac{k_B^2T}{\hbar V}\sum_{n,\mathbf k}c_2(\rho_{n\mathbf k})\,\Omega_n(\mathbf k),\qquad c_2(\rho)=\int_0^\rho\Big[\ln\Big(\frac{1+t}{t}\Big)\Big]^2dt,
\tag{33.21}
$$

with $\rho$ the Bose occupation. The magnon thermal Hall effect was observed in the pyrochlore ferromagnet Lu2V2O7 (Onose et al. 2010). Two later threads involve correlations directly:

- **Cuprates.** A large negative $\kappa_{xy}$ appears in the pseudogap phase (Grissonnanche et al. 2019) and is now largely attributed to phonons, whose chirality is induced by the electronic environment. Its microscopic mechanism is under study.
- **Kitaev candidate $\alpha$-RuCl3.** For a chiral spin liquid with Majorana edge modes, $\kappa_{xy}/T$ is quantised at half the thermal conductance quantum per layer, $\frac{1}{2}\frac{\pi}{6}\frac{k_B^2}{\hbar}$. Kasahara et al. (2018) reported such a plateau in an in-plane field. Later measurements on other samples did not all reproduce it and proposed phonon or magnon explanations (Czajka et al. 2021 reported oscillations in the longitudinal thermal conductivity). The plateau's existence and origin remain debated.

In kagome magnets, Eq. (33.21) predicts a magnon thermal Hall effect whenever Dzyaloshinskii-Moriya interactions give the magnon bands Berry curvature — kagome ferromagnets and the Cu kagome materials have been studied for this reason.

## 33.11 Worked examples

**Worked example 33.1 — The Planckian slope.** Estimate $d\rho/dT$ for $\hbar/\tau=k_BT$ in a layered metal with one carrier per square plaquette of side $a=3.8$ Å, layer spacing $d=6.6$ Å and $m^*=3m_e$.

*Step 1.* $\rho=m^*/(ne^2\tau)=\frac{m^*}{ne^2}\frac{\alpha k_BT}{\hbar}$, so $d\rho/dT=\alpha k_Bm^*/(ne^2\hbar)$.

*Step 2.* $n=1/(a^2d)=1/(1.444\times10^{-19}\times6.6\times10^{-10})\ {\rm m^{-3}}=1.05\times10^{28}$ m$^{-3}$.

*Step 3.* $k_Bm^*=1.381\times10^{-23}\times2.733\times10^{-30}=3.77\times10^{-53}$. $ne^2\hbar=1.05\times10^{28}\times2.567\times10^{-38}\times1.055\times10^{-34}=2.84\times10^{-44}$. Ratio: $1.33\times10^{-9}$ $\Omega$m/K.

*Step 4.* $\boxed{d\rho/dT\approx0.13\,\alpha\ \mu\Omega{\rm cm/K}}$. Measured slopes are usually quoted per sheet ($d\rho_\square/dT$) to remove $d$. The point of the exercise is that an "$\alpha$" is only as good as the $m^*$ and $n$ that enter it.

**Worked example 33.2 — The Lorenz number.** $L_0=\frac{\pi^2}{3}(k_B/e)^2=3.290\times(8.617\times10^{-5}\,{\rm V/K})^2=2.443\times10^{-8}$ W$\Omega$K$^{-2}$. A metal with $\rho=1\ \mu\Omega$cm at 10 K that obeys the law has $\kappa_e=L_0T/\rho=2.443\times10^{-8}\times10/10^{-8}=24$ W/(m K).

**Worked example 33.3 — Which SYK ensemble?** For $N=10$ Majoranas, $N\bmod8=2$, so GUE. Lab 33 measures $\langle r\rangle=0.6008$ against 0.5996. For $N=12$ ($\bmod8=4$) each level is doubly degenerate. Removing the degeneracy before computing $r$ gives $0.6784$, against GSE 0.6744. Keeping the degenerate pairs would give $r=0$ for half the ratios, a nonsense value that is a common bug.

## Lab 33 — Boltzmann conductivity, intrinsic AHE, and SYK

Run `python3 code/labs/ch33_transport_strange_metals.py` from the repository root (about 30 s on an idle workstation, up to 60 s on a loaded one).

**Part A: Boltzmann conductivity of the kagome model.** Eq. (33.5) with constant $\tau$ at $T=0.02t$ on a $240\times240$ grid, versus $\mu$ from $-4.3t$ to $2.3t$.

```text
Boltzmann (constant tau, T = 0.02 t, 240x240 k): max |sxx - syy| / max sxx = 1.5e-03, max |sxy| = 5.3e-04
band bottom E = -4.0000 t, m* = 2.0000 (1/(t a^2))
  mu = -3.9: n = 0.0557/cell, sigma/tau = 0.03157, Drude n tau/m* = 0.03218, ratio = 0.9810
  mu = -3.8: n = 0.1122/cell, sigma/tau = 0.06252, Drude n tau/m* = 0.06480, ratio = 0.9649
at mu = 2t (flat band): sigma/tau = 0.0044  vs peak 0.4037 at n = 1.206
MIR at mu = -2.0 t (lower vHs): v_F = 0.606 t a, sigma_2D(l = a) = 0.577 e^2/hbar  ->  rho_MIR ~ 641 micro-Ohm cm for d = 0.9 nm
```

**Part B: intrinsic AHE.** The kagome model with a phase $\phi=0.15$ on every nearest-neighbour bond (the flux model of Chapter 31) has three bands with Chern numbers computed both from Eq. (33.20) on a $150\times150$ grid and by the FHS method:

```text
flux kagome, phi = 0.15: Kubo Chern numbers C_n = [ 1.  0. -1.]
FHS Chern numbers                       C_n = [ 1. -0. -1.]
gap 1: [-1.248, -0.729] t, sigma_xy(mid-gap) = +1.0000 e^2/h, sum of C below = +1
gap 2: [1.460, 1.978] t, sigma_xy(mid-gap) = +1.0000 e^2/h, sum of C below = +1
  metallic AHE: mu = -2.5 t  ->  sigma_xy = +0.0324 e^2/h
  metallic AHE: mu = -2.0 t  ->  sigma_xy = +0.1435 e^2/h
  metallic AHE: mu = -1.4 t  ->  sigma_xy = +0.6138 e^2/h
  metallic AHE: mu = +0.0 t  ->  sigma_xy = +0.2869 e^2/h
  metallic AHE: mu = +1.0 t  ->  sigma_xy = +0.7112 e^2/h
  metallic AHE: mu = +1.4 t  ->  sigma_xy = +0.9884 e^2/h
one e^2/h per layer with interlayer spacing 1.0 nm = 387 S/cm
```

In both gaps $\sigma_{xy}$ is quantised at $e^2/h$. In the metallic regions it varies continuously and is largest close to the band edges that bound the gaps, where the Berry curvature is concentrated. A small gap means large curvature over a small region, which is why the AHE of real magnets is dominated by near-degeneracies close to $E_F$.

![Lab 33 Parts A and B: Boltzmann conductivity per unit relaxation time and filling versus chemical potential for the kagome band, with Drude comparison near the band bottom; Berry curvature and intrinsic anomalous Hall conductivity of the flux kagome model, showing quantised plateaus in the gaps.](../figures/ch33/kagome_boltzmann_ahe.png)

**Part C: SYK.** C1 builds Eq. (33.12) for $N=8$-14 from Jordan-Wigner Majoranas, stored as signed permutations for speed, and checks $\{\gamma_a,\gamma_b\}=2\delta_{ab}$ (with $\chi=\gamma/\sqrt2$). It diagonalises both parity blocks for many disorder samples (3000 at $N=8$, down to 250 at $N=14$) and computes $\langle r\rangle$ in the middle half of each spectrum, and the ground-state energy. C2 solves Eq. (33.14) on $2^{15}$ imaginary-time points by FFT with the free part $G_0(\tau)=\frac12$ subtracted analytically, and evaluates Eq. (33.18).

```text
  N  N mod 8  ensemble   <r> (ED)   <r> (RMT)   E0/N  (J)
  8     0      GOE      0.5274     0.5307    -0.04782(12)
 10     2      GUE      0.6008     0.5996    -0.04843(10)
 12     4      GSE      0.6784     0.6744    -0.04794(10)
 14     6      GUE      0.6028     0.5996    -0.04846(10)
raw linear fit  E0/N = a + b/N:          a = -0.0489 J
rescaled fit (E0/N)/s_N = a + b/N:       a = -0.0426 J, b = -0.2558 J
  (s_N = 0.640, 0.710, 0.757, 0.791 for N = [8, 10, 12, 14])

Schwinger-Dyson (large N):
 beta J   G(beta/2)   conformal   ratio    E/N (SD)   iterations
    2.0   0.45450    0.66567    0.6828   -0.024364   24
   10.0   0.27919    0.29770    0.9378   -0.039023   24
   50.0   0.13168    0.13313    0.9891   -0.040554   28
  100.0   0.09363    0.09414    0.9946   -0.040611   560
  200.0   0.06639    0.06657    0.9973   -0.040625   84
beta J = 2: E/N from SD = -0.02436;  SD with J_eff = s_14 J: -0.01647;  ED (N = 14, avg) = -0.01787
SD ground-state energy (T^2 extrapolation from beta J = 100, 200): E0/N = -0.04063 J;  rescaled ED extrapolation a = -0.04258 J
```

![Lab 33 Part C: SYK ground-state energy per Majorana versus 1/N, raw and rescaled by the finite-N variance factor, with the large-N Schwinger-Dyson value (left); distribution of level-spacing ratios for N = 12 and 14 against the GSE and GUE Wigner-like surmises (centre); Schwinger-Dyson G(tau) against the conformal solution at several beta J (right).](../figures/ch33/syk_ed_sd.png)

Reading the results:

1. **Level statistics** follow the $N\bmod8$ pattern within 1%. This is a direct numerical signature of quantum chaos and of the antiunitary symmetry structure.
2. **The SD solution approaches the conformal form**: $G(\beta/2)/G_c(\beta/2)=0.68$ at $\beta J=2$, rising to $0.997$ at $\beta J=200$. The ground-state energy extrapolated in $T^2$ (as appropriate for a quantity whose low-$T$ correction is quadratic) is $E_0/N=-0.04063J$, consistent with the large-$N$ value quoted by Maldacena and Stanford.
3. **Finite-$N$ ED does not converge naively to large $N$.** The raw ED energies, about $-0.048J$, lie *below* the large-$N$ value. The reason is that the number of terms is $\binom N4$, not $N^4/4!$, so the effective variance at finite $N$ is reduced by $s_N^2=\frac{(N-1)(N-2)(N-3)}{N^3}$, while other $1/N$ corrections push the energy the other way. Rescaling by $s_N$ before extrapolating in $1/N$ gives $-0.0426J$, within 5% of the SD value. At $\beta J=2$ the SD energy computed with $J_{\rm eff}=s_{14}J$ ($-0.0165$) matches the $N=14$ ED thermal energy ($-0.0179$) within 8%. Taking the "obvious" extrapolation of raw small-$N$ data would mislead by 20%.

??? tip "Try this"
    1. In Part A, replace constant $\tau$ by $\tau\propto1/\rho(\varepsilon)$ (scattering rate proportional to the density of states, as for point impurities in the Born approximation) and see how the van Hove peak in $\sigma(\mu)$ changes.
    2. In Part B, add a staggered potential to close and reopen a gap, and follow $\sigma_{xy}$ through the transition.
    3. In Part C, compute the spectral form factor $|\sum_ne^{-iE_nt}|^2$ averaged over samples at $N=12$ and look for the "ramp" characteristic of random-matrix spectra (Cotler et al. 2017).

## Quiz

**Q1 (single answer).** For one parabolic band with constant $\tau$, the Boltzmann conductivity in the RTA equals

- **A.** $ne^2\tau/m$, the Drude value;
- **B.** $ne^2\tau/m$ times $(1-\cos\theta)$;
- **C.** zero, because $\int v_x\,\partial_\varepsilon f^0=0$;
- **D.** $e^2/h$ times $k_F\ell$ only in 3D.

??? success "Answer and line-by-line reasoning"
    **A.**

    1. Eq. (33.5) with $\tau$ constant is $\tau$ times a Fermi-surface integral of $v_x^2$.
    2. For a parabolic band that integral is $n/m$ (Problem 33.1).
    3. C confuses $v_x$ with $v_x^2$. D holds in 2D (Eq. 33.7), not 3D.

**Q2 (multiple answers).** Which processes can give a finite resistivity from electron-electron scattering?

- **A.** Normal scattering in a single parabolic band.
- **B.** Umklapp scattering.
- **C.** Scattering between bands with different velocities or masses.
- **D.** Electron-electron scattering combined with impurity scattering (breaking Galilean invariance).

??? success "Answer and line-by-line reasoning"
    **B, C, D.**

    1. Normal collisions in one parabolic band conserve total momentum, so total current, so they cannot relax it. A is wrong.
    2. Umklapp transfers momentum to the lattice (B).
    3. Multiband scattering and the interplay with impurities break the proportionality between momentum and current (C, D). The latter gives deviations from Matthiessen's rule.

**Q3 (single answer).** A 2D metal has sheet resistance $R_\square=26$ k$\Omega$. Its $k_F\ell$ is about

- **A.** 0.01;
- **B.** 1;
- **C.** 100;
- **D.** cannot be estimated without $m^*$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (33.7): $\sigma_\square=(e^2/h)k_F\ell$, so $k_F\ell=(h/e^2)/R_\square=25.8/26\approx1$.
    2. No mass is needed for a circular Fermi surface. This is why sheet resistance is the natural MIR measure.

**Q4 (multiple answers).** Which statements about "Planckian dissipation" are accurate?

- **A.** It refers to $\hbar/\tau\approx\alpha k_BT$ with $\alpha$ of order 1.
- **B.** It is a proven upper bound on all transport scattering rates.
- **C.** Conventional metals with phonon T-linear resistivity also give $\alpha$ of order 1.
- **D.** Extracting $\alpha$ from $\rho(T)$ requires assumptions about $m^*$ and $n$.

??? success "Answer and line-by-line reasoning"
    **A, C, D.**

    1. A is the definition.
    2. B is false. A bound is proven for the chaos exponent, not for transport rates.
    3. C was a finding of Bruin et al. (2013).
    4. D: $\rho$ gives $m^*/n\tau$.

**Q5 (single answer).** The Wiedemann-Franz law with $L=L_0$ holds at $T\to0$ in a Fermi liquid because

- **A.** phonons carry no heat;
- **B.** elastic impurity scattering relaxes charge and heat currents at the same rate;
- **C.** electron-electron scattering is absent;
- **D.** the Fermi surface is spherical.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Elastic scattering does not change energy, so the heat and charge carried by a quasiparticle decay together.
    2. A, C, D are not needed (phonon heat must be subtracted, but it is not the reason). Inelastic scattering at finite $T$ gives $L<L_0$.

**Q6 (single answer).** In the large-$N$ SYK model with $q=4$, the fermion scaling dimension $\Delta$ (defined by $G(\tau)\propto|\tau|^{-2\Delta}$ at long times, $T=0$) is

- **A.** $1/2$, as for free fermions;
- **B.** $1/4$, independent of $J$;
- **C.** $1/3$;
- **D.** set by the ratio $\omega/J$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $G\Sigma=-1$ is dimensionless in frequency. $G(\omega)\sim\omega^{2\Delta-1}$ and $\Sigma(\omega)\sim\omega^{(q-1)2\Delta-1}$, so $2\Delta+(q-1)2\Delta-2=0$ gives $\Delta=1/q=1/4$.
    2. $J$ enters only the prefactor $b$ (D wrong). A is the free value, which describes the short-time regime $|\tau|\ll1/J$ only.

**Q7 (single answer).** The level-spacing ratio for SYK with $N=12$ Majoranas, after removing the exact twofold degeneracy, should be closest to

- **A.** 0.386;
- **B.** 0.531;
- **C.** 0.600;
- **D.** 0.674.

??? success "Answer and line-by-line reasoning"
    **D.**

    1. $12\bmod8=4$, the GSE class.
    2. GSE gives $\langle r\rangle=0.6744$. Lab 33 measures 0.6784.

**Q8 (multiple answers).** The intrinsic anomalous Hall conductivity

- **A.** is a property of all occupied states, not only of the Fermi surface;
- **B.** is quantised in units of $e^2/h$ per layer when $E_F$ lies in a gap of a 2D system;
- **C.** requires a net magnetisation;
- **D.** does not depend on $\tau$.

??? success "Answer and line-by-line reasoning"
    **A, B, D.**

    1. Eq. (33.19) integrates over occupied states (A) and gives the Chern number in a gap (B). Lab 33: $+1.0000\,e^2/h$ in both gaps.
    2. Mn3Sn shows that a non-collinear antiferromagnet with almost no moment has an AHE. C is wrong.
    3. D: no $\tau$ appears.

**Q9 (single answer).** The low-field nonlinear Hall signal in KV3Sb5 and CsV3Sb5 is best described as

- **A.** an established intrinsic AHE from loop-current order;
- **B.** a large signal below the charge-order transition whose separation from the multiband ordinary Hall effect, and whose origin, are debated;
- **C.** an artefact with no reproducible signal;
- **D.** a quantised AHE.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Several groups see a large nonlinear low-field signal, so C goes too far.
    2. Its interpretation depends on subtracting a multiband ordinary Hall background and on a contested time-reversal-breaking order, so A goes too far.
    3. Nothing is quantised in a metal (D wrong).

**Q10 (single answer).** The thermal Hall effect is especially useful in insulating magnets because

- **A.** neutral excitations (magnons, phonons, emergent fermions) carry heat and can show Berry-curvature or chiral responses that the electrical Hall effect cannot see;
- **B.** it measures the charge density;
- **C.** it is always quantised;
- **D.** phonons never contribute.

??? success "Answer and line-by-line reasoning"
    **A.**

    1. Insulators have no electrical Hall response, but neutral carriers still carry heat.
    2. It is quantised only for chiral topological edge modes (C wrong), and phonons often dominate (D wrong).

## Practice problems

### Problem 33.1 — Effective mass at the kagome band bottom and the Drude limit  (difficulty: ★★☆)

(a) Show that near $\Gamma$ the lowest kagome band is $E\approx-4t+\frac{t}{4}k^2$, so $m^*=2/(ta^2)$ ($\hbar=1$). (b) Show that Eq. (33.5) with constant $\tau$ gives $\sigma=n\tau/m^*$ for a parabolic band in 2D.

??? success "Solution (line by line)"
    **Step 1.** With $H_{ab}=-2t\cos(\mathbf k\cdot\boldsymbol\delta_{ab})$, the eigenvalues are $E=-t\big[1\pm\sqrt{4\sum_{\boldsymbol\delta}\cos^2(\mathbf k\cdot\boldsymbol\delta)-3}\big]$ for the dispersive bands and $+2t$ for the flat band.

    **Step 2.** Expand: $\cos^2x\approx1-x^2$. The three NN vectors have length $\frac12$ at $120°$, so $\sum_{\boldsymbol\delta}(\mathbf k\cdot\boldsymbol\delta)^2=\frac32\cdot\frac14k^2=\frac38k^2$.

    **Step 3.** $4\sum\cos^2-3\approx9-\frac32k^2$ and $\sqrt{9-\frac32k^2}\approx3-\frac14k^2$, so the lower band is $E\approx-t(4-\frac14k^2)=-4t+\frac t4k^2$.

    **Step 4.** $\frac{k^2}{2m^*}=\frac t4k^2\Rightarrow m^*=\frac{2}{t}$.

    **Step 5 (Drude).** For $\varepsilon=k^2/2m^*$: $v_x=k_x/m^*$. Then $2\int\frac{d^2k}{(2\pi)^2}v_x^2\delta(\varepsilon-\mu)=2\cdot\frac{1}{2}\cdot\frac{k_F^2}{m^{*2}}\cdot\frac{m^*}{2\pi}=\frac{k_F^2}{2\pi m^*}=\frac{n}{m^*}$, using $\langle v_x^2\rangle=v_F^2/2$, $\rho(\mu)=m^*/2\pi$ per spin, and $n=k_F^2/2\pi$.

    $$
    \boxed{m^*=2/(ta^2),\qquad\sigma=n\tau/m^*}
    $$

    **Sanity check.** Lab 33 measures $m^*=2.0000$ and $\sigma/(n\tau/m^*)=0.981$ at $\mu=-3.9t$, where $n$ is per area (per cell divided by $\sqrt3/2$).

### Problem 33.2 — The MIR resistivity of a layered metal  (difficulty: ★☆☆)

Using $\sigma_{2D}=(e^2/h)k_F\ell$, estimate $\rho_{\rm MIR}$ for $k_F\ell=1$ and $d=0.9$ nm, and compare with Lab 33's $641\ \mu\Omega$cm for $\ell=a$.

??? success "Solution (line by line)"
    **Step 1.** $\sigma_{2D}=e^2/h=3.874\times10^{-5}$ S.

    **Step 2.** $\rho=d/\sigma_{2D}=0.9\times10^{-9}/3.874\times10^{-5}=2.32\times10^{-5}$ $\Omega$m $=2320\ \mu\Omega$cm.

    **Step 3.** The lab's criterion $\ell=a$ is less strict. At the van Hove filling $k_Fa\approx\pi$ or more, so $k_F\ell\approx3.6$ and $\rho$ is about 3.6 times smaller, consistent with $641\ \mu\Omega$cm.

    $$
    \boxed{\rho_{\rm MIR}\approx2300\ \mu\Omega{\rm cm}\ (k_F\ell=1),\quad\approx640\ \mu\Omega{\rm cm}\ (\ell=a)}
    $$

    **Sanity check.** "The MIR limit" is a range, not a number. State the criterion whenever you claim a material exceeds it.

### Problem 33.3 — The Lorenz number from the Sommerfeld expansion  (difficulty: ★★☆)

Derive Eq. (33.11).

??? success "Solution (line by line)"
    **Step 1.** Define $\mathcal L^{(\nu)}=2\int\frac{d^dk}{(2\pi)^d}\tau v_x^2(\varepsilon-\mu)^\nu(-\partial_\varepsilon f^0)$. Then $\sigma=e^2\mathcal L^{(0)}$, the thermoelectric coefficient involves $\mathcal L^{(1)}$, and the open-circuit thermal conductivity is $\kappa=\frac1T\big[\mathcal L^{(2)}-(\mathcal L^{(1)})^2/\mathcal L^{(0)}\big]$.

    **Step 2.** Write $\mathcal L^{(\nu)}=\int d\varepsilon\,\Sigma(\varepsilon)(\varepsilon-\mu)^\nu(-\partial_\varepsilon f^0)$ with the transport function $\Sigma(\varepsilon)=2\int\tau v_x^2\delta(\varepsilon-\varepsilon_{\mathbf k})$, smooth near $\mu$.

    **Step 3.** Sommerfeld: $\int dx\,x^\nu(-\partial_xf)=1,0,\pi^2T^2/3$ for $\nu=0,1,2$. So $\mathcal L^{(0)}\approx\Sigma(\mu)$, $\mathcal L^{(1)}\approx\frac{\pi^2T^2}{3}\Sigma'(\mu)$, $\mathcal L^{(2)}\approx\frac{\pi^2T^2}{3}\Sigma(\mu)$.

    **Step 4.** The $(\mathcal L^{(1)})^2$ term is $O(T^4)$, negligible. So $\kappa\approx\frac{\pi^2T}{3}\Sigma(\mu)$ and $\kappa/(\sigma T)=\pi^2/(3e^2)$, i.e. with $k_B$ restored:

    $$
    \boxed{L_0=\frac{\pi^2}{3}\Big(\frac{k_B}{e}\Big)^2=2.44\times10^{-8}\ {\rm W\Omega K^{-2}}}
    $$

    **Sanity check.** No band-structure detail survives, only the assumption that the same $\tau(\varepsilon)$, smooth on the scale $T$, enters both currents.

### Problem 33.4 — Two-band Hall coefficient  (difficulty: ★★☆)

An electron band ($n_e$, $\mu_e$) and a hole band ($n_h$, $\mu_h$). Derive Eq. (33.9) at low field and show that $R_H=0$ for $n_e\mu_e^2=n_h\mu_h^2$.

??? success "Solution (line by line)"
    **Step 1.** For each band, Drude gives $\sigma_{xx}^i=\sigma_i/(1+\mu_i^2B^2)$ and $\sigma_{xy}^i=s_i\sigma_i\mu_iB/(1+\mu_i^2B^2)$, with $\sigma_i=n_ie\mu_i$ and sign $s_e=-1$, $s_h=+1$ (with $\sigma_{xy}$ defined so that holes give $R_H>0$).

    **Step 2.** Conductivities add. At low $B$: $\sigma_{xx}\approx\sigma_e+\sigma_h$ and $\sigma_{xy}\approx B(n_he\mu_h^2-n_ee\mu_e^2)$.

    **Step 3.** Invert: $\rho_{yx}\approx\sigma_{xy}/\sigma_{xx}^2$, so

    $$
    R_H=\frac{\rho_{yx}}{B}=\frac{n_h\mu_h^2-n_e\mu_e^2}{e(n_e\mu_e+n_h\mu_h)^2}.
    $$

    **Step 4.** $R_H=0$ when $n_h\mu_h^2=n_e\mu_e^2$, even if $n_e\neq n_h$.

    $$
    \boxed{R_H=\frac{\sum_is_in_i\mu_i^2}{e(\sum_in_i\mu_i)^2}}
    $$

    **Sanity check.** With one band, $R_H=s/(ne)$, Eq. (33.3). A sign change of $R_H$ with temperature can come from a change in the mobility ratio alone.

### Problem 33.5 — Extracting $\alpha$  (difficulty: ★☆☆)

A metal with $n=10^{28}$ m$^{-3}$ and $m^*=5m_e$ (from specific heat) has $d\rho/dT=0.5\ \mu\Omega$cm/K. Find $\alpha$ in $\hbar/\tau=\alpha k_BT$.

??? success "Solution (line by line)"
    **Step 1.** From Worked example 33.1, $d\rho/dT=\alpha k_Bm^*/(ne^2\hbar)$.

    **Step 2.** $k_Bm^*=1.381\times10^{-23}\times4.555\times10^{-30}=6.29\times10^{-53}$. $ne^2\hbar=10^{28}\times2.567\times10^{-38}\times1.055\times10^{-34}=2.708\times10^{-44}$. Ratio: $2.32\times10^{-9}$ $\Omega$m/K $=0.232\ \mu\Omega$cm/K per unit $\alpha$.

    **Step 3.** $\alpha=0.5/0.232$.

    $$
    \boxed{\alpha\approx2.2}
    $$

    **Sanity check.** Order 1. If only a fraction of the carriers were mobile, the true $n$ would be smaller and $\alpha$ smaller: the number is only as good as the inputs.

### Problem 33.6 — The SYK conformal coefficient  (difficulty: ★★★)

Derive $b^4=1/(4\pi J^2)$ in Eq. (33.15), using $\int_0^\infty x^{s-1}\sin x\,dx=\Gamma(s)\sin(\pi s/2)$ for $-1<s<1$ and the Fourier convention $G(i\omega)=\int d\tau\,e^{i\omega\tau}G(\tau)$.

??? success "Solution (line by line)"
    **Step 1 (G).** $G(\tau)=b\,\mathrm{sgn}\tau\,|\tau|^{-1/2}$ is odd, so $G(i\omega)=2ib\int_0^\infty\sin(\omega\tau)\tau^{-1/2}d\tau=2ib\,\mathrm{sgn}\omega\,|\omega|^{-1/2}\Gamma(\tfrac12)\sin\tfrac\pi4=ib\sqrt{2\pi}\,\mathrm{sgn}\omega\,|\omega|^{-1/2}$.

    **Step 2 (Σ).** $\Sigma(\tau)=J^2b^3\,\mathrm{sgn}\tau\,|\tau|^{-3/2}$. With $s=-\frac12$: $\Gamma(-\frac12)\sin(-\frac\pi4)=(-2\sqrt\pi)(-\frac{1}{\sqrt2})=\sqrt{2\pi}$, so $\Sigma(i\omega)=2iJ^2b^3\sqrt{2\pi}\,\mathrm{sgn}\omega\,|\omega|^{1/2}$.

    **Step 3 (IR equation).** $G\Sigma=(i)(2i)\,b\cdot J^2b^3\cdot2\pi=-4\pi J^2b^4$.

    **Step 4.** Setting $G\Sigma=-1$:

    $$
    \boxed{b^4=\frac{1}{4\pi J^2}}
    $$

    **Sanity check.** Convention: the free $G_0(\tau)=\frac12\mathrm{sgn}\tau$ transforms to $i/\omega=1/(-i\omega)$, consistent with Eq. (33.14). Numerically, $b=(4\pi)^{-1/4}=0.5311$ and $G_c(\beta/2)=b\sqrt{\pi/\beta}=0.2977$ at $\beta J=10$, the "conformal" column of Lab 33.

### Problem 33.7 — The SYK energy from the action  (difficulty: ★★★)

Derive Eq. (33.18) for general $q$, where the interaction term in Eq. (33.13) is $-\frac{J^2}{2q}G^q$.

??? success "Solution (line by line)"
    **Step 1 (scaling).** Multiply every coupling by $\lambda$: $H\to\lambda H$, so $Z(\beta,\lambda J)=Z(\lambda\beta,J)$. Differentiating at $\lambda=1$: $\partial_\lambda\ln Z=\beta\partial_\beta\ln Z=-\beta\langle H\rangle$. For the disorder-averaged $\ln Z$, which depends on the couplings only through the variance $J^2$, the same rescaling is $J^2\to\lambda^2J^2$, so $\partial_\lambda=2J^2\partial_{J^2}$. Hence $\langle H\rangle=-\frac{2J^2}{\beta}\partial_{J^2}\ln Z$.

    **Step 2 (saddle).** $\ln Z=-S[G_*,\Sigma_*]$. Stationarity in $G$ and $\Sigma$ means only the explicit $J^2$ dependence contributes: $\partial_{J^2}\frac{\ln Z}{N}=\frac{1}{2q}\iint d\tau d\tau'\,G(\tau-\tau')^q=\frac{\beta}{2q}\int_0^\beta d\tau\,G(\tau)^q$, using time-translation invariance.

    **Step 3.** $\frac{\langle H\rangle}{N}=-\frac{2J^2}{\beta}\cdot\frac{\beta}{2q}\int_0^\beta d\tau\,G(\tau)^q=-\frac{J^2}{q}\int_0^\beta d\tau\,G(\tau)^q$.

    $$
    \boxed{\frac EN=-\frac{J^2}{q}\int_0^\beta G(\tau)^q\,d\tau}
    $$

    **Sanity check.** For $q=4$ at small $\beta J$, $G\approx\frac12$ and $E/N\approx-\frac{J^2\beta}{4\cdot16}=-\beta J^2/64$, the high-temperature expansion $E\approx-\beta\,\mathrm{Tr}H^2/\mathrm{Tr}1$: each of the $\binom N4\approx N^4/24$ terms contributes $\overline{J_A^2}\,\mathrm{Tr}(O_A^2)/\mathrm{Tr}1=\frac{6J^2}{N^3}\cdot\frac1{16}$, giving $NJ^2/64$. Lab 33's SD value at $\beta J=2$, $-0.0244$, is below $-2/64=-0.031$ in magnitude, as the next order of the expansion requires.

### Problem 33.8 — Boltzmann Hall coefficient of the kagome band  (difficulty: ★★★, computational)

Extend Lab 33 Part A to the weak-field Hall conductivity in the RTA, $\sigma_{xy}=-2e^3B\tau^2\int\frac{d^2k}{(2\pi)^2}(-\partial_\varepsilon f^0)\,v_x\big(v_x\partial_{k_y}-v_y\partial_{k_x}\big)v_y$, and plot $R_H=\sigma_{xy}/(B\sigma_{xx}^2)$ against $\mu$. Predict where $R_H$ changes sign.

??? success "Solution (line by line)"
    **Step 1.** Second-order iteration of the Boltzmann equation in $\mathbf B$ gives the quoted formula (the Jones-Zener form). The derivatives of $\mathbf v$ are the inverse effective-mass tensor, available from finite differences of the lab's Hellmann-Feynman velocities, or analytically from $\partial_a\partial_bH$ plus interband terms.

    **Step 2.** Near the band bottom, $\partial_av_b=\delta_{ab}/m^*$ and the formula gives $R_H=-1/(ne)$ (electron-like).

    **Step 3.** At the lower van Hove filling $\mu=-2t$, the Fermi surface is the hexagon connecting the $M$ points, where the curvature changes sign. Beyond it the Fermi surface encloses the $K$ points and is hole-like. So $R_H$ changes sign close to $\mu=-2t$. With constant $\tau$ the zero is not exactly at the vHs, because the integral weights the whole Fermi surface.

    **Step 4.** Repeat for the upper band around $\mu=0$ (upper vHs). The upper dispersive band runs from the Dirac point at $-t$ to the flat-band touching at $+2t$, so it is electron-like just above $-t$, hole-like below $+2t$, and $R_H$ changes sign near $\mu=0$.

    $$
    \boxed{R_H\ \text{changes sign near each van Hove filling, } \mu\approx-2t\text{ and }\mu\approx0}
    $$

    **Sanity check.** At low density $R_H\to-1/(ne)$, using the lab's $n$ per area. Doubling the $k$ grid should not move the zeros by more than the thermal width $T=0.02t$.

## Research project — Can time-reversal-breaking charge order account for the anomalous Hall signal in AV3Sb5?

!!! info "At a glance"
    **Question:** What intrinsic anomalous Hall conductivity do the candidate time-reversal-breaking $2\times2$ charge orders of AV3Sb5 produce, as a function of order-parameter size, filling and temperature, and can any of them reach the magnitude and field dependence of the reported low-field Hall signal? **Test beds:** three-band kagome model (Lab 33) as a warm-up; a multi-orbital tight-binding model fitted to DFT for CsV3Sb5 (published or your own Wannier fit). **Methods:** mean-field $2\times2$ loop-current and mixed real/imaginary bond orders; Kubo-Berry curvature (Eq. 33.20) on dense grids with adaptive refinement; Boltzmann ordinary Hall for the background; optional orbital magnetisation. **Compute:** workstation; dense Brillouin-zone integrations at small CDW gaps need $10^6$-$10^7$ $k$-points, a few CPU-days. **Target journals:** Phys. Rev. B; Phys. Rev. Research.

### Why it matters

The question of whether the charge order of AV3Sb5 breaks time reversal is central to the kagome-metal field, and transport is one of the few bulk probes. A quantitative statement — "loop-current order of amplitude $\eta$ gives at most $X$ S/cm" — would turn a qualitative debate into a test. It also tests a general claim, that small gaps from weak order can produce large Berry curvature.

### The open question (what is not known, stated precisely)

For each symmetry-allowed time-reversal-breaking $2\times2$ order (pure imaginary, or real plus imaginary components) in a realistic band structure: (a) What is $\sigma_{xy}^{\rm int}(\eta,\mu,T)$, and is it dominated by a few near-degeneracies? (b) Does the predicted field dependence (via domain alignment and Zeeman coupling to the orbital moment) resemble the measured nonlinear low-field signal, or does a multiband ordinary Hall background fit the data as well? There is a substantial literature on AV3Sb5 loop currents and AHE: **search arXiv for "CsV3Sb5 anomalous Hall", "kagome loop current Berry curvature" and "orbital magnetization kagome charge density wave" before starting**, and recast the question if part of it has been answered.

### Plan, step by step

1. Warm-up: add a $2\times2$ imaginary bond order to the three-band kagome model at the van Hove filling (12-band supercell). Compute Chern numbers by FHS and $\sigma_{xy}(\mu)$ by Eq. (33.20), reusing Lab 33 Part B. *Checkpoint:* with the order switched off, Eq. (33.19) gives $\sigma_{xy}=0$ to grid precision, because time reversal forces $\Omega(\mathbf k)=-\Omega(-\mathbf k)$; with a uniform flux $\phi=0.15$ instead, the plateaus are $+1.0000\,e^2/h$ as in Lab 33. Verify plateau quantisation if the order opens a full gap.
2. Map $\sigma_{xy}$ against the order amplitude $\eta$ at fixed $\mu$. *Checkpoint:* check the expected linear-in-$\eta$ behaviour at small $\eta$ where it is symmetry-allowed, and find where it saturates.
3. Move to a DFT-fitted multi-orbital model. Converge the BZ integral with adaptive refinement around near-degeneracies, and report convergence explicitly.
4. Fix $\eta$ by matching the CDW gap measured by ARPES or STM (Chapter 32) and compute $\sigma_{xy}$ per layer in S/cm with the real interlayer spacing.
5. Independently, fit published $\rho_{yx}(B)$ curves with a two- or three-band ordinary Hall model (Eq. 33.9 at finite $\mu_iB$) to quantify how much "anomalous" signal survives.
6. Compare the two: is an intrinsic contribution of the computed size distinguishable from the multiband fit?

### What makes it publishable

A converged, symmetry-resolved table of intrinsic AHE for each candidate order in a realistic band structure, with uncertainties from the order amplitude and the band model, and a clear statement of whether the reported signal can be intrinsic. If the answer is "no for all candidates within the gap constraint", that is a useful negative result constraining interpretations.

### Risks, controls and how to know you are wrong

- *Risk:* unconverged BZ integrals near small gaps. *Control:* the integral of $\Omega$ over a band must be an integer (FHS check); refine until the metallic $\sigma_{xy}$ changes by less than 5%.
- *Risk:* the result depends on unknown order-parameter details. *Control:* scan the symmetry-allowed family and report envelopes, not single numbers.
- *Risk:* extrinsic contributions dominate experimentally. *Control:* state that the calculation bounds only the intrinsic part. Compare $\sigma_{xy}$ against $\sigma_{xx}$ scaling in published data.
- *How to know you are wrong:* the warm-up model fails the FHS integer check, $\sigma_{xy}$ is non-zero for a time-reversal-symmetric order, or the results change under a gauge choice of the supercell.

### Starting point in this repository

`code/labs/ch33_transport_strange_metals.py` Parts A and B (`bloch_and_grad`, Kubo curvature, `fhs`); `code/labs/ch31_topology_correlations.py` for flux models and FHS; `code/scslib/lattices.py` for supercells; [Chapter 29](ch29-kagome-metals.md) for the candidate orders; [Chapter 32](ch32-spectroscopy.md) for the experimental gap scales.

## Further reading

- N. W. Ashcroft and N. D. Mermin, *Solid State Physics* (Holt, Rinehart and Winston, 1976), chapters 1, 12-13 (Drude, semiclassical dynamics and Boltzmann transport).
- J. M. Ziman, *Electrons and Phonons* (Oxford University Press, 1960).
- K. Kadowaki and S. B. Woods, Solid State Commun. **58**, 507 (1986).
- V. J. Emery and S. A. Kivelson, "Superconductivity in bad metals", Phys. Rev. Lett. **74**, 3253 (1995); N. E. Hussey, K. Takenaka and H. Takagi, Phil. Mag. **84**, 2847 (2004); O. Gunnarsson, M. Calandra and J. E. Han, Rev. Mod. Phys. **75**, 1085 (2003).
- J. A. N. Bruin, H. Sakai, R. S. Perry and A. P. Mackenzie, "Similarity of scattering rates in metals showing T-linear resistivity", Science **339**, 804 (2013); A. Legros et al., Nat. Phys. **15**, 142 (2019); G. Grissonnanche et al., Nature **595**, 667 (2021).
- S. A. Hartnoll and A. P. Mackenzie, "Colloquium: Planckian dissipation in metals", Rev. Mod. Phys. **94**, 041002 (2022); P. W. Phillips, N. E. Hussey and P. Abbamonte, "Stranger than metals", Science **377**, eabh4273 (2022).
- N. P. Ong, Phys. Rev. B **43**, 193 (1991) (geometric Hall conductivity); T. R. Chien, Z. Z. Wang and N. P. Ong, Phys. Rev. Lett. **67**, 2088 (1991) (Hall angle).
- J. Crossno et al., Science **351**, 1058 (2016); M. A. Tanatar, J. Paglione, C. Petrovic and L. Taillefer, Science **316**, 1320 (2007); H. Pfau et al., Nature **484**, 493 (2012).
- S. Sachdev and J. Ye, Phys. Rev. Lett. **70**, 3339 (1993); J. Maldacena and D. Stanford, "Remarks on the Sachdev-Ye-Kitaev model", Phys. Rev. D **94**, 106002 (2016); J. Maldacena, S. H. Shenker and D. Stanford, JHEP **2016**(08), 106 (2016) (chaos bound).
- Y.-Z. You, A. W. W. Ludwig and C. Xu, Phys. Rev. B **95**, 115150 (2017); A. M. García-García and J. J. M. Verbaarschot, Phys. Rev. D **94**, 126010 (2016); J. S. Cotler et al., JHEP **2017**(05), 118 (2017); Y. Y. Atas, E. Bogomolny, O. Giraud and G. Roux, Phys. Rev. Lett. **110**, 084101 (2013).
- X.-Y. Song, C.-M. Jian and L. Balents, Phys. Rev. Lett. **119**, 216601 (2017); A. A. Patel, H. Guo, I. Esterlis and S. Sachdev, Science **382**, 431 (2023); D. Chowdhury, A. Georges, O. Parcollet and S. Sachdev, Rev. Mod. Phys. **94**, 035004 (2022).
- N. Nagaosa, J. Sinova, S. Onoda, A. H. MacDonald and N. P. Ong, "Anomalous Hall effect", Rev. Mod. Phys. **82**, 1539 (2010).
- E. Liu et al., "Giant anomalous Hall effect in a ferromagnetic kagome-lattice semimetal", Nat. Phys. **14**, 1125 (2018); S. Nakatsuji, N. Kiyohara and T. Higo, Nature **527**, 212 (2015).
- S.-Y. Yang et al., Sci. Adv. **6**, eabb6003 (2020); F. H. Yu et al., Phys. Rev. B **104**, L041103 (2021).
- H. Katsura, N. Nagaosa and P. A. Lee, Phys. Rev. Lett. **104**, 066403 (2010); Y. Onose et al., Science **329**, 297 (2010); R. Matsumoto and S. Murakami, Phys. Rev. Lett. **106**, 197202 (2011).
- G. Grissonnanche et al., Nature **571**, 376 (2019); Y. Kasahara et al., Nature **559**, 227 (2018); P. Czajka et al., Nat. Phys. **17**, 915 (2021).
