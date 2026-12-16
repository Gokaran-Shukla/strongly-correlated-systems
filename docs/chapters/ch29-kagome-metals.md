# Chapter 29 — Kagome metals

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch29-kagome-metals/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch29-kagome-metals/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive the kagome band structure in closed form, locate its flat band, Dirac points and the two van Hove singularities, and prove which vHs is sublattice-pure (p-type) and which is sublattice-mixed (m-type).
    - Derive the **sublattice-interference** mechanism: why on-site $U$ cannot exploit van Hove nesting at a p-type vHs, why the m-type vHs inherits exactly one quarter of the $\log^2$ divergence, and why nearest-neighbour $V$ then favours bond order.
    - Build a $2\times2$ tri-hexagonal (TrH) bond order, solve a Fock mean-field theory for it, unfold its bands onto the $1\times1$ zone and compute the momentum-dependent Fermi-surface gap.
    - Know the materials: AV$_3$Sb$_5$ (structure, multiple vHs, $2\times2\times2$/$2\times2\times4$ charge order, superconductivity, contested time-reversal-symmetry breaking and nematicity), CsTi$_3$Bi$_5$, FeGe, ScV$_6$Sn$_6$ and the $RV_6$Sn$_6$ family, Co$_3$Sn$_2$S$_2$, Fe$_3$Sn$_2$, Mn$_3$Sn, FeSn and CoSn.
    - State precisely what is understood and what is open, and plan an *ab initio* (cRPA + RPA/FRG) study that could decide between electronic and phonon-driven scenarios across CsV$_3$Sb$_5$, CsTi$_3$Bi$_5$ and the 166 family.

**Prerequisites:** Chapters [2](ch02-lattices-test-beds.md), [4](ch04-linear-response.md), [9](ch09-mean-field.md), [16](ch16-ab-initio-downfolding.md), [17](ch17-rpa-instabilities.md), [18](ch18-functional-rg.md), [19](ch19-density-waves.md), [20](ch20-unconventional-sc.md), [21](ch21-nematic-intertwined.md) · **Lab:** `code/labs/ch29_kagome_metals.py` · **Test beds:** kagome AV$_3$Sb$_5$ (A = K, Rb, Cs), CsTi$_3$Bi$_5$, FeGe, ScV$_6$Sn$_6$, Co$_3$Sn$_2$S$_2$, Fe$_3$Sn$_2$, Mn$_3$Sn, FeSn, CoSn

Conventions: scslib kagome lattice, $\mathbf a_1 = (1,0)$, $\mathbf a_2 = (\tfrac12,\tfrac{\sqrt3}{2})$, sublattices A at $0$, B at $\mathbf a_1/2$, C at $\mathbf a_2/2$ (nearest-neighbour distance $\tfrac12$). Per spin,

$$
H_0 = -t\sum_{\langle ij\rangle}c^\dagger_ic_j - t'\sum_{\langle\langle ij\rangle\rangle}c^\dagger_ic_j,\qquad t>0,
$$

so the flat band lies at $+2t$ (for $t'=0$). For the $d$-orbital bands of AV$_3$Sb$_5$ the effective sign of $t$ depends on the orbital, and fillings must be translated accordingly ($t\to-t$ maps the spectrum $E\to-E$ for $t'=0$ but leaves eigenvectors, hence p/m character, unchanged). $\hbar=k_B=1$. "Filling" means the fraction of all states (both spins) that are occupied.

## 29.1 Why kagome metals

The kagome lattice — corner-sharing triangles — packs three geometric features into one band structure ([Chapter 2](ch02-lattices-test-beds.md)):

1. a **flat band** from destructive interference on hexagons;
2. **Dirac points** at $K$;
3. **van Hove singularities** (vHs) at the three $M$ points, with a special sublattice texture.

Each feature gives a different correlated-electron problem: flat bands give ferromagnetism and Wigner-crystal-like or fractional-Chern physics (as in moiré systems, [Chapter 30](ch30-moire-flat-bands.md)); Dirac points with magnetism give Weyl semimetals and large anomalous Hall effects (Co$_3$Sn$_2$S$_2$, Mn$_3$Sn); vHs at the Fermi level give Fermi-surface instabilities, density waves and unconventional superconductivity (AV$_3$Sb$_5$). Since 2018 the field has grown from a theorist's model into a materials family studied by every spectroscopy in [Chapter 32](ch32-spectroscopy.md). This chapter is the materials hub for the kagome thread of the course.

## 29.2 The kagome band structure in closed form

### 29.2.1 Nearest neighbours

The three nearest-neighbour vectors joining sublattices are $\boldsymbol\delta_{AB} = \mathbf a_1/2$, $\boldsymbol\delta_{AC} = \mathbf a_2/2$ and $\boldsymbol\delta_{BC} = (\mathbf a_2 - \mathbf a_1)/2$, each appearing with both signs (bond in the up triangle and in the down triangle). In the atomic gauge ($H_{ab}(\mathbf k) = -\sum e^{i\mathbf k\cdot\boldsymbol\delta}$ over bonds $a\to b$, as in `Lattice.hk`)

$$
H(\mathbf k) = -2t\begin{pmatrix} 0 & c_1 & c_2\\ c_1 & 0 & c_3\\ c_2 & c_3 & 0\end{pmatrix},\qquad
c_1 = \cos\theta_1,\ c_2 = \cos\theta_2,\ c_3 = \cos\theta_3,
\tag{29.1}
$$

with $\theta_1 = \mathbf k\cdot\mathbf a_1/2$, $\theta_2 = \mathbf k\cdot\mathbf a_2/2$, $\theta_3 = \mathbf k\cdot(\mathbf a_2 - \mathbf a_1)/2 = \theta_2-\theta_1$.

**Step 1: the flat band.** Call the matrix in Eq. (29.1) $\Lambda$. Then

$$
\det(\Lambda + 1) = 1 + 2c_1c_2c_3 - c_1^2 - c_2^2 - c_3^2 .
$$

Using $\theta_3 = \theta_2-\theta_1$ and the identity $\cos^2\theta_1 + \cos^2\theta_2 + \cos^2(\theta_2-\theta_1) - 2\cos\theta_1\cos\theta_2\cos(\theta_2-\theta_1) = 1$ (expand $\cos(\theta_2-\theta_1)$ and collect), $\det(\Lambda+1) = 0$ for every $\mathbf k$. So $\lambda=-1$ is an eigenvalue of $\Lambda$ everywhere, i.e.

$$
E_{\rm flat} = +2t .
\tag{29.2}
$$

**Step 2: the dispersive bands.** $\operatorname{tr}\Lambda = 0$ gives $\lambda_+ + \lambda_- = 1$; $\det\Lambda = 2c_1c_2c_3 = (-1)\lambda_+\lambda_-$ gives $\lambda_+\lambda_- = -2c_1c_2c_3$. Hence $\lambda_\pm = \tfrac12\pm\sqrt{\tfrac14 + 2c_1c_2c_3}$ and

$$
E_\pm(\mathbf k) = -t \mp t\sqrt{1 + 8c_1c_2c_3}.
\tag{29.3}
$$

**Step 3: special points.** At $\Gamma$, $c_i=1$: $E = -4t, 2t, 2t$ (band touching with the flat band). At $K=(4\pi/3,0)$: $c_1 = -\tfrac12$, $c_2=c_3 = \tfrac12$, so $1 + 8c_1c_2c_3 = 0$ and $E_\pm = -t$: the **Dirac point**. At $M = (\pi,\pi/\sqrt3)$: $\theta_1 = \theta_2 = \pi/2$, $c_1=c_2=0$, $c_3=1$: $E = -2t$ and $0$ — the two **van Hove energies** — and $2t$.

### 29.2.2 Sublattice character at the vHs: p-type and m-type

At this $M$ point,

$$
\Lambda(M) = \begin{pmatrix}0&0&0\\0&0&1\\0&1&0\end{pmatrix},
$$

with eigenvectors

$$
\begin{aligned}
(1,0,0)&:\ \lambda=0,\ E = 0 &&\text{(pure on A: \textbf{p-type})},\\
\tfrac{1}{\sqrt2}(0,1,1)&:\ \lambda = 1,\ E = -2t &&\text{(mixed B, C: \textbf{m-type})},\\
\tfrac{1}{\sqrt2}(0,1,-1)&:\ \lambda=-1,\ E = +2t &&\text{(flat band)}.
\end{aligned}
\tag{29.4}
$$

The other two $M$ points are related by $C_3$, which cyclically permutes A, B, C. So the **upper vHs** ($E=0$) has its three $M$-point states living on **three different sublattices** (p-type: "pure"), while the **lower vHs** ($E=-2t$) has states each spread over two sublattices, with every pair of $M$ points sharing exactly one sublattice (m-type: "mixed"). This classification is due to Kiesel and Thomale (2012); the lab prints the sublattice weights $(1,0,0)$ and $(0,\tfrac12,\tfrac12)$ and asserts them.

With $t'\neq0$ the little group of $M$ keeps the three eigenvectors of Eq. (29.4) as eigenvectors (they belong to different irreducible representations), and the lab finds that the p-type energy stays exactly at $E=0$ while the m-type moves to $-2t + 2t'$ ($-2.1t$ for $t'=-0.05t$).

### 29.2.3 Filling of the van Hove points — exactly

The condition $c_1c_2c_3 = 0$ defines three pairs of straight lines $\mathbf k\cdot\mathbf a_1 = \pm\pi$, $\mathbf k\cdot\mathbf a_2 = \pm\pi$, $\mathbf k\cdot(\mathbf a_2-\mathbf a_1)=\pm\pi$. They form a hexagon with apothem $\pi$ whose vertices are the six $M$ points. The Brillouin zone is a hexagon of apothem $|M| = 2\pi/\sqrt3$, so the $M$-hexagon has area fraction $(\pi\sqrt3/2\pi)^2 = 3/4$ of the zone.

* **Upper vHs** ($E=0$). From Eq. (29.3), the middle band is $E = -t + t\sqrt{1+8c_1c_2c_3}$: it equals $0$ on the hexagon, $+2t$ at $\Gamma$ inside it and $-t$ at $K$ outside. States with $E<0$ in the middle band fill the outside: $1/4$ of the zone. Adding the full lowest band, the filling is $(1 + \tfrac14)/3 = 5/12$.
* **Lower vHs** ($E=-2t$). The lowest band is $-4t$ at $\Gamma$ and $-t$ at $K$; $E<-2t$ inside the hexagon: $3/4$ of the zone, filling $\tfrac{3/4}{3} = \tfrac14$.

$$
n_{\rm vHs}^{(p)} = \frac{5}{12},\qquad n_{\rm vHs}^{(m)} = \frac14 .
\tag{29.5}
$$

The lab finds $0.4168$ and $0.2489$ on a $240\times240$ grid (and asserts $5/12$, $1/4$ to $3\times10^{-3}$). Both Fermi surfaces are the **same perfect hexagon** connecting the $M$ points, perfectly nested by the three vectors $\mathbf Q_\alpha$ joining $M$ points. The difference between them is entirely in the eigenvectors.

![Kagome bands with sublattice character and DOS](../figures/ch29/kagome_bands_sublattice.png)

*Lab figure: bands for $t'=-0.05t$, coloured by the (A, B, C) weight as (red, green, blue). The p-type vHs at $E=0$ is pure-coloured at $M$; the m-type at $E=-2.1t$ is a two-colour mixture. Right: DOS with the two logarithmic peaks and the flat-band delta function.*

## 29.3 Sublattice interference

### 29.3.1 The bare susceptibility with form factors

For a multi-orbital (here multi-sublattice) system the static bare susceptibility per spin is a matrix ([Chapter 17](ch17-rpa-instabilities.md)):

$$
\chi^0_{ab}(\mathbf q) = -\frac1N\sum_{\mathbf k}\sum_{nm} u_{an}(\mathbf k)u^*_{bn}(\mathbf k)\,u_{bm}(\mathbf k+\mathbf q)u^*_{am}(\mathbf k+\mathbf q)\,\frac{f(\varepsilon_{n\mathbf k}) - f(\varepsilon_{m,\mathbf k+\mathbf q})}{\varepsilon_{n\mathbf k} - \varepsilon_{m,\mathbf k+\mathbf q}},
\tag{29.6}
$$

with $u_{an}(\mathbf k)$ the sublattice-$a$ component of band $n$. For an on-site Hubbard interaction the RPA spin susceptibility is $\chi^{\rm RPA} = \chi^0(1 - U\chi^0)^{-1}$ as a $3\times3$ matrix in sublattice space, and the Stoner instability occurs when the **largest eigenvalue** $\lambda_{\max}[\chi^0(\mathbf q)]$ reaches $1/U$. Compare this with the "band-only" Lindhard function of the vHs band, $\chi_{\rm band}(\mathbf q)$, obtained by setting all form factors to one — the quantity one would naively look at when spotting nesting in a Fermi surface plot.

### 29.3.2 Where the $\log^2$ comes from

At a vHs the DOS diverges as $\ln(1/|\varepsilon|)$. Nesting between two saddle points $M_\alpha$ and $M_\beta$ connected by $\mathbf Q_{\alpha\beta}$ produces, in the intraband Lindhard function, a double logarithm:

$$
\chi_{\rm band}(\mathbf Q) \simeq \frac{c}{t}\ln^2\frac{t}{T} + O\!\left(\ln\frac tT\right),
\tag{29.7}
$$

one log from the saddle-point DOS and one from the perfect nesting of the hyperbolic regions near the two saddles. (The derivation is in [Chapter 17](ch17-rpa-instabilities.md): linearise around the two saddle points, $\varepsilon_{\alpha}\approx k_x^2 - k_y^2$ and $\varepsilon_\beta\approx -(k_x^2 - k_y^2)$ in rotated frames, and integrate.)

Now restore the form factors. The $\log^2$ comes only from $\mathbf k$ near $M_\alpha$ and $\mathbf k+\mathbf Q$ near $M_\beta$, where the eigenvectors are those of Eq. (29.4). The form-factor product in Eq. (29.6) for $a=b$ (the diagonal elements, which dominate the eigenvalue at weak coupling) is then

$$
F_{aa} = |u_a(M_\alpha)|^2\,|u_a(M_\beta)|^2 .
\tag{29.8}
$$

* **p-type.** $u(M_A) = (1,0,0)$, $u(M_B) = (0,1,0)$: $F_{aa} = 0$ for every $a$. **The $\log^2$ term is cancelled exactly.** What remains are single-log contributions (from the vicinity of one saddle with non-saddle partners, and from interband terms).
* **m-type.** $u(M_1) = (0,\tfrac{1}{\sqrt2},\tfrac1{\sqrt2})$, $u(M_2) = (\tfrac1{\sqrt2},0,\tfrac1{\sqrt2})$: only $a = C$ survives with $F_{CC} = \tfrac12\cdot\tfrac12 = \tfrac14$.

$$
\boxed{\chi^0_{\rm p}(M)\sim\ln\frac tT,\qquad \chi^0_{\rm m}(M)\simeq\frac14\,\chi_{\rm band}(M) + O\!\left(\ln\frac tT\right)}
\tag{29.9}
$$

This is the **sublattice interference** mechanism (Kiesel and Thomale 2012; Kiesel, Platt and Thomale 2013). The lab tests it quantitatively. Because subleading single-log terms contaminate absolute values, it compares **increments** per doubling of $\beta = 1/T$, in which the $\log^2$ term shows up as growing increments and a single log as constant increments:

```text
beta     chi_p(M)   chi_m(M)   chi_band(M)
   10   0.2806    0.2058    0.6250
   20   0.3144    0.2484    0.7920
   40   0.3491    0.2970    0.9857
   80   0.3842    0.3519    1.2047
increments per doubling of beta:
   band : [0.167  0.1937 0.219 ]   (growing: log^2 T)
   m    : [0.0425 0.0487 0.0548]   ratio to band: [0.255 0.251 0.25 ]
   p    : [0.0338 0.0347 0.0351]   (nearly constant: single log T)
```

The m-type increments are $0.250$–$0.255$ of the band-only ones — the factor $1/4$ of Eq. (29.9) — while the p-type increments are constant to 4%: a pure single logarithm. (In the NN model the band-only Lindhard is *identical* at the two vHs, because the two dispersive bands of Eq. (29.3) are mirror images about $E=-t$; the lab asserts this. So the whole difference is form factors.)

![Bare susceptibility at the p- and m-type vHs](../figures/ch29/kagome_chi0.png)

*Left: $\lambda_{\max}[\chi^0_{ab}(\mathbf q)]$ along $\Gamma$-K-M-$\Gamma$ at $T = t/40$ compared with the band-only Lindhard function. The large $M$ peak of the naive Lindhard function is strongly reduced in both cases, and at the p-type vHs the physical eigenvalue is essentially flat between M and $\Gamma$ ($0.349$ at $M$ vs $0.986$ band-only). Right: temperature dependence at $\mathbf q=M$.*

### 29.3.3 Consequences for interactions

Write the extended Hubbard model

$$
H = H_0 + U\sum_i n_{i\uparrow}n_{i\downarrow} + V\sum_{\langle ij\rangle}n_in_j .
\tag{29.10}
$$

1. **On-site $U$ at the p-type vHs** cannot use the $M$-point nesting: the states being nested live on different sites. Spin-density-wave and on-site charge-density-wave instabilities are weakened; $q=0$ (intra-unit-cell) orders and ferromagnetism become competitive.
2. **Nearest-neighbour $V$** couples sites on *different* sublattices. In the bond (Fock) channel it involves $u_a(M_\alpha)u^*_b(M_\beta)$ with $a\neq b$, exactly the combination that is maximal for p-type states. So at the p-type vHs, $V$ drives **bond order** with $M$-point wave vectors — the $2\times2$ charge bond order invoked for AV$_3$Sb$_5$.
3. For the **m-type** vHs, $U$ keeps a quarter of the nesting and spin-density-wave tendencies survive.

Functional renormalisation group studies of Eq. (29.10) at van Hove filling (Kiesel, Platt and Thomale 2013; Wang, Li, Xiang and Wang 2013) found a rich competition between ferromagnetism, intra-unit-cell spin order, spin and charge bond orders and unconventional superconductivity ($d+id$ and $f$-wave), with the sublattice texture deciding which wins. When AV$_3$Sb$_5$ was discovered, these predictions became the starting point for the analysis of its charge order (Denner, Thomale and Neupert 2021; Park, Ye and Balents 2021; Lin and Nandkishore 2021).

!!! warning "Common mistake"
    Plotting a Fermi surface coloured by band index, seeing perfect hexagonal nesting at the vHs, and concluding "nesting-driven SDW". Colour the Fermi surface by **sublattice** (lab Part B) before drawing any conclusion. The same caution applies to multi-orbital *ab initio* susceptibilities: always compute $\chi^0$ in the orbital basis with form factors, and diagonalise it.

![Sublattice-resolved Fermi surfaces at the two vHs](../figures/ch29/kagome_fs_sublattice.png)

*Lab figure: extended-zone Fermi surfaces at the p-type (left) and m-type (right) vHs for $t'=-0.05t$, RGB = (A, B, C) weight. Left: each straight segment is single-coloured and opposite segments connected by $\mathbf Q_\alpha$ carry different colours. Right: each segment is a two-colour mixture.*

## 29.4 AV$_3$Sb$_5$: structure and electronic structure

### 29.4.1 Structure

KV$_3$Sb$_5$, RbV$_3$Sb$_5$ and CsV$_3$Sb$_5$ (Ortiz *et al.* 2019) crystallise in $P6/mmm$. The V atoms form an ideal kagome net in the V$_3$Sb plane, with one Sb (Sb1) at the centre of each V hexagon. Above and below lie honeycomb layers of Sb2 that cap the V triangles, and the alkali ions form triangular layers between V$_3$Sb$_5$ slabs. The compounds are quasi-2D metals; the V $d$ manifold is partially filled and strongly hybridised with Sb $p$, so a formal valence count is of limited use. CsV$_3$Sb$_5$ was identified as a $\mathbb Z_2$ topological metal with superconductivity (Ortiz *et al.* 2020).

### 29.4.2 Orbitals and multiple van Hove singularities

In a local frame with $x$ pointing from each V to the hexagon centre, the V $d$ orbitals split by site symmetry ($D_{2h}$) into $d_{z^2}$, $d_{x^2-y^2}$, $d_{xy}$, $d_{xz}$, $d_{yz}$. Each orbital, placed on the three kagome sublattices, produces its own kagome-like set of three bands, distorted and hybridised by Sb. DFT and ARPES (Kang *et al.* 2022; Hu *et al.* 2022) identified **several vHs within roughly $0.1$–$0.2$ eV of $E_F$ at the $M$ point**, of both sublattice types:

* at least one **p-type** vHs (sublattice-pure at $M$) close to $E_F$;
* at least one **m-type** vHs (sublattice-mixed) also close to $E_F$;
* in Hu *et al.*, a vHs with a flattened, higher-order saddle along one direction.

The two groups attribute these vHs to different V $d$ orbitals (combinations of $d_{xz}/d_{yz}$ and of $d_{xy}/d_{x^2-y^2}$/$d_{z^2}$ in the local frame), and the precise energies depend on the alkali, on $k_z$, on surface vs bulk and on doping. Do not quote a single "the vHs of CsV$_3$Sb$_5$": compute the sublattice weights at $M$ for each band of your own Wannier model, as in lab Part A. This multiplicity is one reason why different minimal models of AV$_3$Sb$_5$ reach different conclusions.

### 29.4.3 Fermi surface

The Fermi surface of CsV$_3$Sb$_5$ (DFT + ARPES) consists of: (i) a circular electron pocket at $\Gamma$ of Sb $p_z$ character; (ii) a large hexagonal sheet of V $d$ character close to the vHs at $M$; (iii) small triangular pockets around $K$ from the Dirac-like V bands. The vHs at $M$ near $E_F$ are what makes the system susceptible to $M$-point ($2\times2$) order.

## 29.5 Charge order in AV$_3$Sb$_5$

### 29.5.1 Facts

All three compounds undergo a charge-density-wave (CDW) transition at $T_{\rm CDW}\approx 78$ K (K), $\approx 100$–$105$ K (Rb) and $\approx 94$ K (Cs). In-plane the order is $2\times2$ (wave vectors at the three $M$ points); along $c$ it doubles ($2\times2\times2$) or, in CsV$_3$Sb$_5$, $2\times2\times4$ stacking has also been reported, with sample and cooling dependence. The transition is weakly first order in CsV$_3$Sb$_5$. The associated lattice distortion is small (V displacements of order $10^{-2}$ Å), and inelastic x-ray scattering found no strong softening of acoustic phonons (H. Li *et al.* 2021), arguing against a conventional soft-phonon (Peierls) picture, though optical-phonon and electron-phonon-coupling contributions are significant in DFT (Tan *et al.* 2021). ARPES and STM show gaps of order 10–20 meV opening most strongly near the $M$ points, i.e. **momentum-dependent, partial** gapping of the Fermi surface.

### 29.5.2 Landau theory of three-$\mathbf Q$ order

Let $\phi_\alpha$ ($\alpha=1,2,3$) be real order parameters for a real (time-reversal-even) charge or bond modulation at $\mathbf Q_\alpha = M_\alpha$. Since $2\mathbf Q_\alpha\in G$, the $\phi_\alpha$ are real. Since $\mathbf Q_1+\mathbf Q_2+\mathbf Q_3\in G$, a **cubic** invariant is allowed:

$$
F = a\sum_\alpha\phi_\alpha^2 + b\,\phi_1\phi_2\phi_3 + c_1\Big(\sum_\alpha\phi_\alpha^2\Big)^2 + c_2\sum_{\alpha<\beta}\phi_\alpha^2\phi_\beta^2 + \dots
\tag{29.11}
$$

**Step 1: the 3Q state.** For $c_2<0$ (or when the cubic term dominates) the minimum has $|\phi_\alpha| = \phi$ for all three. The signs enter only through $s = \operatorname{sgn}(\phi_1\phi_2\phi_3)$, which is invariant under lattice translations (a translation flips the signs of two of the three components). The cubic term chooses $s = -\operatorname{sgn}b$; the two choices are the **star-of-David** (SoD) and **tri-hexagonal** (TrH, "inverse star of David") patterns.

**Step 2: first-order transition.** With $\phi_\alpha = s_\alpha\phi$, $F(\phi) = 3a\phi^2 - |b|\phi^3 + C\phi^4$ with $C = 9c_1 + 3c_2$. The transition occurs when a second minimum at $\phi^*\neq0$ becomes degenerate with $\phi=0$: $F(\phi^*) = 0$ and $F'(\phi^*) = 0$. Dividing by $\phi^{*2}$ and $\phi^*$ respectively:

$$
3a - |b|\phi^* + C\phi^{*2} = 0,\qquad 6a - 3|b|\phi^* + 4C\phi^{*2} = 0 .
$$

Twice the first minus the second gives $|b|\phi^* - 2C\phi^{*2} = 0$, so

$$
\phi^* = \frac{|b|}{2C},\qquad a_c = \frac{|b|^2}{12C}.
\tag{29.12}
$$

The order parameter jumps from $0$ to $|b|/(2C)$ at $a_c>0$: a **first-order** transition, as observed. This is the same Landau structure as the 3-state Potts model and the $\sqrt3\times\sqrt3$ orders on the triangular lattice.

### 29.5.3 Mean-field bond order from $V$

Decouple the NN interaction of Eq. (29.10) in the Fock (bond) channel:

$$
Vn_in_j \to -V\sum_\sigma\left(\langle c^\dagger_{j\sigma}c_{i\sigma}\rangle c^\dagger_{i\sigma}c_{j\sigma} + {\rm h.c.}\right) + V\sum_\sigma|\langle c^\dagger_{i\sigma}c_{j\sigma}\rangle|^2 + (\text{Hartree}).
\tag{29.13}
$$

Comparing with $-t\,c^\dagger_ic_j$, the effective hopping on bond $ij$ becomes

$$
t_{ij}^{\rm eff} = t + V\,\chi_{ij},\qquad \chi_{ij} = \langle c^\dagger_{j\sigma}c_{i\sigma}\rangle .
\tag{29.14}
$$

The modulation $\delta t_{ij} = V(\chi_{ij} - \bar\chi)$ with the TrH pattern is the bond order parameter $\Delta$. The lab solves Eq. (29.14) self-consistently on a $2\times2$ supercell ($12$ sites, $24$ bonds, $24\times24$ supercell $k$ grid, $T=t/200$, Hartree terms dropped) at the p-type vHs filling for $t'=-0.05t$:

```text
V = 0.4 t: TrH amplitude Delta = +0.0000 t
V = 1.2 t: TrH amplitude Delta = +0.0036 t
V = 1.6 t: TrH amplitude Delta = +0.0159 t
```

with a residual non-TrH component of $\sim2\%$ of the modulation. At weak $V$ there is no order at this temperature; above a threshold the TrH bond order develops continuously in this simple mean field. The threshold $V/t\sim1$ is a property of this Fock-only, perfectly-nested model at this $T$; it is not a material prediction.

![TrH amplitude versus V](../figures/ch29/kagome_trh_vs_V.png)

### 29.5.4 Unfolding and the $M$-point gap

**The $M$-point splitting.** In the $2\times2$ zone the three $M$ points fold onto $\Gamma_s$. For the p-type vHs the three degenerate states $|M_A\rangle,|M_B\rangle,|M_C\rangle$ (each on one sublattice) are coupled by the bond order. $C_3$ permutes them cyclically and the TrH pattern is $C_3$-symmetric, so the effective $3\times3$ Hamiltonian is circulant with real off-diagonal $g$:

$$
H_M = \begin{pmatrix}0&g&g\\g&0&g\\g&g&0\end{pmatrix}\ \Rightarrow\ E = 2g,\ -g,\ -g .
\tag{29.15}
$$

The matrix element: $|M_A\rangle = N^{-1/2}\sum_{\mathbf R}e^{iM_A\cdot\mathbf R}c^\dagger_{\mathbf R A}$ connects to $|M_B\rangle$ only through AB bonds. Each A site has two AB bonds, and in the TrH pattern the $M$-point phase factors make all $2N$ contributions add coherently with magnitude $\Delta$, so $|g| = 2\Delta$. The lab confirms: at $\Delta = 0.03t$ the three states sit at $(-0.12, +0.06, +0.06)t$, i.e. $g = -2\Delta$, the singlet pushed down by $4\Delta$ and the doublet up by $2\Delta$.

**Unfolding.** Supercell eigenstates $|K,J\rangle$ are projected on primitive Bloch states $|\mathbf k,a\rangle$. With the atomic gauge and $K=\mathbf k$ the overlap is simply

$$
\langle\mathbf k,a|\mathbf k,J\rangle = \frac{1}{\sqrt{N_c}}\sum_{s\in a}\psi_J(s),\qquad W_J(\mathbf k) = \frac{1}{N_c}\sum_a\Big|\sum_{s\in a}\psi_J(s)\Big|^2,
\tag{29.16}
$$

with $N_c = 4$ primitive cells per supercell. **Derivation:** the supercell Bloch state is $N_{sc}^{-1/2}\sum_{\mathbf R_{sc},s}e^{i\mathbf K\cdot(\mathbf R_{sc}+\mathbf r_s)}\psi_J(s)|\mathbf R_{sc}+\mathbf r_s\rangle$ and the primitive one $N^{-1/2}\sum_{\mathbf R}e^{i\mathbf k\cdot(\mathbf R+\mathbf r_a)}|\mathbf R+\mathbf r_a\rangle$; for $\mathbf K = \mathbf k$ all phases cancel, the sum over $\mathbf R_{sc}$ gives $N_{sc}$, and $N_{sc}/\sqrt{NN_{sc}} = N_c^{-1/2}$. The sum rule $\sum_JW_J(\mathbf k) = 3$ and the $\Delta=0$ limit (weights 0 or 1 on the folded bands) are asserted in the lab.

![Unfolded spectral function and FS gap for TrH order](../figures/ch29/kagome_trh_unfolded.png)

*Left: unfolded $A(\mathbf k,\omega)$ ($\eta = 0.03t$) for TrH order $\Delta = 0.03t$. Middle: zoom near the vHs; dot size is the unfolded weight. Right: gap (black, states with $W>0.25$) and $A(\mathbf k_F,E_F)$ relative to the normal state (red) around the original Fermi surface. The gap is $0.060t = 2\Delta$ at $M$ and only $0.016t$ along $\Gamma$-K; the Fermi-level weight is $15\%$ of normal at $M$ but $72\%$ at $\phi=0$.*

This is the toy version of the ARPES observation: the CDW gap is concentrated at the vHs, and states away from $M$ are only weakly affected because nesting is imperfect for $t'\neq0$.

### 29.5.5 Time-reversal-symmetry breaking and loop currents — stated cautiously

If the bond order parameter is complex, $\delta t_{ij} = \Delta_R\,\eta^R_{ij} + i\Delta_I\,\eta^I_{ij}$ with real patterns $\eta$, the imaginary part carries bond currents. From the continuity equation for $n_i$ with $H = -\sum t_{ij}c^\dagger_ic_j$, the current from $j$ to $i$ is

$$
\frac{d\langle n_i\rangle}{dt} = \sum_jJ_{j\to i},\qquad J_{j\to i} = i\left(t_{ij}\langle c^\dagger_ic_j\rangle - t^*_{ij}\langle c^\dagger_jc_i\rangle\right) = -2\,\operatorname{Im}\left(t_{ij}\langle c^\dagger_ic_j\rangle\right),
\tag{29.17}
$$

nonzero only if $t_{ij}\langle c^\dagger_ic_j\rangle$ is complex. Loop-current ("chiral flux") phases on the kagome lattice break time reversal and produce staggered fluxes through triangles and hexagons with zero net flux per cell; they were proposed as the explanation of a TRS-breaking charge order (Feng, Jiang, Wang and Hu 2021; Denner, Thomale and Neupert 2021).

**Experiments.** Muon spin relaxation reported an enhancement of the internal-field distribution below $T_{\rm CDW}$, interpreted as TRS breaking (Mielke *et al.* 2022). Early STM reported a chirality of the charge order switchable by magnetic field (Jiang *et al.* 2021), and transport reported field-switchable chiral responses (Guo *et al.* 2022). However, high-resolution polar Kerr effect measurements found no spontaneous Kerr signal at the CDW transition (Saykin *et al.* 2023), and other STM groups did not reproduce the field-switchable chirality. **The status of TRS breaking in AV$_3$Sb$_5$ is unresolved**: the reader should treat it as a contested hypothesis and look at the most recent experiments before using it as a premise.

### 29.5.6 Nematicity — stated cautiously

Several probes indicate that $C_6$ (or $C_3$) rotation symmetry is broken to $C_2$ at or below $T_{\rm CDW}$: elastoresistance and other transport measurements (Nie *et al.* 2022), STM (H. Li *et al.* 2022, in KV$_3$Sb$_5$), and optical measurements discussed as three-state nematicity (Xu *et al.* 2022). A natural explanation is the $\pi$-phase-shifted stacking of the $2\times2$ order between layers (in the $2\times2\times2$ or $\times4$ structures), which can lower the symmetry even if each layer is $C_6$-symmetric. Whether there is an additional electronic nematic phase below $T_{\rm CDW}$, and at what temperature, remains debated; the answer appears to depend on sample and on the probe's sensitivity to bulk vs surface.

## 29.6 Superconductivity in AV$_3$Sb$_5$

At ambient pressure $T_c\approx0.9$ K (K, Rb) and $\approx2.5$ K (Cs). Under pressure CsV$_3$Sb$_5$ shows a double-dome $T_c(P)$ with a maximum of about $8$ K near $2$ GPa, while the CDW is suppressed. Facts and claims:

* Gap structure: thermal transport and penetration depth have been interpreted both as nodal and as nodeless; many recent measurements favour a nodeless (possibly anisotropic, multigap) gap in the bulk, but disorder dependence and multiple Fermi sheets make this subtle.
* **Pair density wave.** STM on CsV$_3$Sb$_5$ reported a $4a/3$ spatial modulation of the superconducting gap and coherence peak, interpreted as a "roton" pair density wave (Chen *et al.* 2021). PDW order intertwined with the $2\times2$ CDW is a natural consequence of Landau coupling between a uniform condensate, the CDW and a PDW ([Chapter 21](ch21-nematic-intertwined.md)), but the bulk nature and the origin of the modulation remain under study.
* **Pairing mechanism.** Weak-coupling FRG/RPA for vHs fillings predicts unconventional pairing ($d+id$, $f$-wave) from electronic fluctuations; DFT electron-phonon calculations give a conventional $T_c$ of the right order of magnitude in some treatments. A consensus has not been reached.

## 29.7 CsTi$_3$Bi$_5$ and the "no-CDW" control

CsTi$_3$Bi$_5$ and RbTi$_3$Bi$_5$ are isostructural to AV$_3$Sb$_5$ with Ti on the kagome net and Bi replacing Sb. They superconduct at a few kelvin **without** any charge-density-wave transition. Their bands near $E_F$ include a flat-band-like feature and vHs that sit further from $E_F$ than in AV$_3$Sb$_5$ (Ti has one fewer $d$ electron than V). STM and other probes have been interpreted as **electronic nematicity in the absence of CDW**, possibly orbital-selective (H. Li *et al.* 2023); this interpretation is still being tested.

The value of CsTi$_3$Bi$_5$ for theory is as a **control**: any mechanism proposed for the $2\times2$ order of CsV$_3$Sb$_5$ must also explain its absence in CsTi$_3$Bi$_5$. Natural differences to quantify: distance of the p-type vHs from $E_F$, sublattice/orbital purity of the vHs, $V/U$ ratio from cRPA, and electron-phonon coupling. This is the backbone of the research project.

## 29.8 The wider kagome family

| Material | Kagome layer | Ordering | Key physics |
|---|---|---|---|
| FeGe (B35) | Fe | AFM ($T_N\approx 410$ K), CDW $\approx 100$ K | CDW inside a magnetic phase, $2\times2\times2$ (Teng *et al.* 2022) |
| ScV$_6$Sn$_6$ | V (bilayer kagome) | CDW $\approx 92$ K | $\sqrt3\times\sqrt3\times3$ order, unlike AV$_3$Sb$_5$ (Arachchige *et al.* 2022) |
| $R$V$_6$Sn$_6$ ($R$ = Y, Gd, Tb ...) | V | mostly no CDW; $R$ magnetism | control family for ScV$_6$Sn$_6$ |
| Co$_3$Sn$_2$S$_2$ | Co | FM $T_C\approx 175$ K | magnetic Weyl semimetal, giant AHE (Liu *et al.* 2018; Morali *et al.* 2019) |
| Fe$_3$Sn$_2$ | Fe (bilayer) | FM, $T_C$ well above room temperature | massive Dirac fermions (Ye *et al.* 2018), flat bands |
| Mn$_3$Sn | Mn | non-collinear AFM, $T_N\approx 420$ K | large AHE in an antiferromagnet (Nakatsuji *et al.* 2015) |
| FeSn | Fe | AFM | Dirac fermions and flat bands (Kang *et al.* 2020) |
| CoSn | Co | paramagnet | topological flat bands near $E_F$ (Kang *et al.* 2020) |

Three lessons from this table:

1. **ScV$_6$Sn$_6$ vs $R$V$_6$Sn$_6$.** In the HfFe$_6$Ge$_6$-type 166 structure only the smallest $R$ (Sc) shows a CDW, with wave vector $(\tfrac13,\tfrac13,\tfrac13)$ in reciprocal lattice units, not at $M$, and with large displacements of the $R$ and Sn atoms along $c$. This points to a lattice (rattling, size-driven) mechanism rather than vHs nesting of the V kagome bands, despite the similar V kagome bands. The reader's cRPA study of ThV$_6$Sn$_6$ and related 166 compounds fits naturally here: the question is which members have vHs near $E_F$ with what sublattice type, and whether their interaction parameters favour an electronic instability.
2. **FeGe** shows that a CDW can emerge *inside* a magnetically ordered kagome metal, coupling to the ordered moment (an enhancement of the moment at the CDW was reported). The vHs in the spin-polarised bands are near $E_F$ in DFT; the role of Ge dimerisation along $c$ is a major subject of current work.
3. **Magnetic kagome metals** (Co$_3$Sn$_2$S$_2$, Mn$_3$Sn, Fe$_3$Sn$_2$) connect to [Chapter 31](ch31-topology-correlations.md): the Dirac points of Eq. (29.3), gapped by spin-orbit coupling in a ferromagnet, generate Berry curvature and large intrinsic anomalous Hall conductivity. In Co$_3$Sn$_2$S$_2$ the Weyl points near $E_F$ were imaged by ARPES and STM.

## 29.9 Minimal and orbital-resolved models

### 29.9.1 Three-band model with $t'$

Eq. (29.1) plus NNN hopping is the minimal model. $t'$ breaks the perfect nesting of the hexagon and the particle-hole-like symmetry between the two vHs; its sign and size control how much of the FS is gapped (lab Part D). Typical effective models for AV$_3$Sb$_5$ use $|t'|/t$ of a few percent to ~0.1 and place $E_F$ near the p-type vHs.

### 29.9.2 Orbital-resolved models

A single orbital per site cannot capture both p- and m-type vHs near $E_F$. Orbital-resolved models place two orbitals per V site (e.g. a $d_{xz}$-like and a $d_{xy}$-like orbital in the local frame), with the inter-orbital hopping constrained by the site symmetry, and fit the vHs energies and types to DFT. A $6$-band model of this kind reproduces the p-type/m-type pair near $E_F$. Sb $p$ orbitals (in particular Sb1 $p_z$, which forms the $\Gamma$ pocket) can be added for $k_z$ physics. When writing such a model:

* decide the local frame on each sublattice and rotate orbitals consistently (a $d_{xz}$ on sublattice A is not the global $d_{xz}$ on B);
* check that $C_6$ and mirror symmetries are respected by constructing the hopping from symmetry-adapted bond integrals (Slater-Koster or symmetrised Wannier90 output);
* verify vHs types numerically by printing sublattice weights at $M$, exactly as lab Part A does.

### 29.9.3 Extended Hubbard model and its parameters

For the interaction, Eq. (29.10) generalises to Kanamori interactions on each V site ([Chapter 26](ch26-hunds-metals.md)) plus inter-site $V$. cRPA ([Chapter 16](ch16-ab-initio-downfolding.md)) for AV$_3$Sb$_5$ finds strongly screened interactions; what matters for bond order is the **ratio $V/U$** and how much of $V$ survives in the relevant orbitals. Different downfolding choices (V $d$ only vs V $d$ + Sb $p$ window, disentanglement) change these ratios substantially; reporting both is essential.

## 29.10 What is understood and what is open

**Understood (with reasonable consensus):**

* The kagome geometry places vHs with distinct sublattice textures at $M$; in AV$_3$Sb$_5$ several such vHs lie near $E_F$.
* The CDW is $2\times2$ in-plane with a three-$\mathbf Q$ structure, weakly first order, with gaps concentrated near $M$.
* Superconductivity coexists with and competes with the CDW; the pressure phase diagram has two domes.
* Sublattice interference qualitatively changes which interactions matter at a p-type vHs.

**Open (sharp questions):**

1. **Mechanism of the CDW.** What fraction of the $2\times2$ instability comes from electronic interactions (vHs + $V$, via the bond channel) versus electron-phonon coupling? A sharp test: predict $T_{\rm CDW}$ or the CDW gap within one framework for CsV$_3$Sb$_5$ *and* predict no CDW for CsTi$_3$Bi$_5$ *with the same method and comparable ab initio parameters*.
2. **TrH vs SoD and the stacking.** Which in-plane pattern is realised (DFT tends to favour TrH in the ground state; experiments suggest that SoD/TrH combinations stacked along $c$ may coexist) and what selects $2\times2\times2$ vs $2\times2\times4$?
3. **Time reversal.** Is there an imaginary (loop-current) component of the order parameter in the bulk? Theory can sharpen this by computing the size of predicted signals (Kerr angle, μSR field) for a given $\Delta_I$.
4. **Pairing symmetry and the PDW.** Is the superconductivity conventional, and is the $4a/3$ modulation a bulk PDW?
5. **The 166 family.** Why does only ScV$_6$Sn$_6$ order among the $R$V$_6$Sn$_6$, and could other members (or chemical substitutions such as those the reader's cRPA explores for ThV$_6$Sn$_6$) be tuned to a vHs-driven instability?
6. **Correlation strength.** How large are the mass renormalisations and orbital-selective effects (DFT+DMFT studies suggest moderate correlations for AV$_3$Sb$_5$), and does correlation shift the vHs relative to $E_F$?

## 29.11 Worked examples

### Worked example 1: the van Hove fillings from geometry

Done in Sec. 29.2.3: the zero set of $c_1c_2c_3$ is the $M$-hexagon of area $3/4$ of the zone, giving $5/12$ (p-type) and $1/4$ (m-type). For $t\to-t$ (flat band at the bottom) the fillings become $1-\tfrac5{12} = \tfrac7{12}$ and $1-\tfrac14 = \tfrac34$.

### Worked example 2: why $|g| = 2\Delta$

Take the TrH pattern with $\delta t_b = \pm\Delta$. The coupling $\langle M_B|\delta H|M_A\rangle = -\frac1N\sum_{b\in AB}\delta t_b\,e^{-iM_B\cdot\mathbf r_{B(b)}}e^{iM_A\cdot\mathbf r_{A(b)}}$. There are $2N$ AB bonds. The phase factor $e^{i(M_A\cdot\mathbf r_A - M_B\cdot\mathbf r_B)}$ is $\pm1$ and varies with the cell as $e^{i(M_A-M_B)\cdot\mathbf R}$, i.e. as the $M_C$ component of the bond pattern; the TrH pattern contains this component with full weight on AB bonds, so every term has the same sign and $|g| = \frac1N\cdot2N\cdot\Delta = 2\Delta$. The lab's $g/\Delta = 2.000$ confirms it to all printed digits.

### Worked example 3: CDW gap estimate for CsV$_3$Sb$_5$

If ARPES shows a gap of $\approx 20$ meV at $M$ and the effective V-$d$ hopping is $t\approx 0.3$–$0.5$ eV, then in the TrH toy model the $M$-point gap between the singlet and the doublet is $6\Delta$ and the gap from $E_F$ is of order $2\Delta$–$4\Delta$, so $\Delta\approx5$–$10$ meV, i.e. $\Delta/t\approx0.01$–$0.03$: the lab's $\Delta=0.03t$ is at the upper end of this range. A bond-hopping modulation of 1–3% is consistent with the small V displacements observed.

## Lab 29 — Sublattice interference, susceptibilities and tri-hexagonal bond order

Run from the repository root:

```bash
python3 code/labs/ch29_kagome_metals.py
```

The script runs in about 15 s (one core) and has four parts, each with assertions.

* **Part A** builds $H(\mathbf k)$ with NN and NNN shells (cross-checked against `lattices.kagome().hk`), prints the sublattice weights at $M$ and asserts the p/m classification and the fillings $5/12$ and $1/4$. With $t'=-0.05t$ the fillings become $0.4267$ (p) and $0.2443$ (m).
* **Part B** plots the sublattice-resolved Fermi surfaces (figure in Sec. 29.3).
* **Part C** computes $\lambda_{\max}[\chi^0_{ab}(\mathbf q)]$ with full form factors, Eq. (29.6), and the band-only Lindhard function; asserts the $q\to0$ intraband limit (thermal DOS), the identity of the band-only functions at the two vHs, the ratio $0.25\pm0.03$ of $\log^2$ increments for m-type and the constancy of the p-type increments. At $T = t/40$: $\lambda_{\max} = 0.349$ (p), $0.297$ (m), band-only $0.986$ at $\mathbf q = M$.
* **Part D** builds the TrH pattern geometrically (strong bonds = one hexagon + the two triangles not touching it; the lab prints hexagon sums $[6,-2,-2,-2]$ and triangle sums $[-1,-1,-1,3,-1,3,-1,-1]$), asserts that it has no $q=0$ component, solves the Fock mean field for three $V$ values, unfolds the bands and computes the FS gap.

**Try this.**

1. Change the sign of `DELTA` (SoD instead of TrH). The $M$-point splitting becomes $(+2g,-g,-g)$ reversed; compare the gap at $E_F$ at the p-type filling. Which pattern gains more band energy?
2. Set `T_NNN = 0` and rerun Part D: with perfect nesting the whole hexagonal FS gaps. Then increase $|t'|$ and watch the gap become concentrated at $M$.
3. Move to the m-type vHs (filling `np.mean(Eg < E_m)`) and repeat the mean-field with $V$ only: does TrH bond order still develop? Add an on-site $U$ in the spin channel (Hartree-Fock) and compare.
4. Restore the Hartree terms in `scf` (site-charge modulation from $V$) and check whether the bond order threshold moves.

## Quiz

**Q1 (single answer).** In the NN kagome model with $H=-t\sum c^\dagger c$, $t>0$, the state at the upper vHs at one $M$ point is:

- **A.** equally spread over the three sublattices.
- **B.** localised on a single sublattice.
- **C.** spread over two sublattices with equal weight.
- **D.** localised on the hexagon centre.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. At $M=(\pi,\pi/\sqrt3)$, $c_1=c_2=0$, $c_3=1$.
    2. The $E=0$ eigenvector of $\Lambda(M)$ is $(1,0,0)$: sublattice A only.
    3. C describes the lower (m-type) vHs; A and D are not eigenstates.

**Q2 (multiple answers).** Which follow from Eq. (29.3)?

- **A.** The two dispersive bands are symmetric about $E=-t$.
- **B.** Dirac points occur where $1 + 8c_1c_2c_3 = 0$.
- **C.** The flat band touches the upper dispersive band at $\Gamma$.
- **D.** Each dispersive band has a bandwidth of $6t$.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: $E_\pm + t = \mp t\sqrt{\cdots}$.
    2. B: the square root vanishes, $E_+ = E_-$.
    3. C: at $\Gamma$, $\sqrt9 = 3$, $E_- = -t + 3t = 2t$ = flat-band energy.
    4. D: false. The lower band runs from $-4t$ ($\Gamma$) to $-t$ ($K$), the middle band from $-t$ to $2t$: each has width $3t$; only the whole spectrum spans $6t$.

**Q3 (single answer).** The p-type susceptibility at $\mathbf q = M$ grows only as $\ln(1/T)$ because:

- **A.** the DOS is not logarithmic at the p-type vHs.
- **B.** the nested saddle points carry weight on different sublattices, so the on-site form factor kills the $\log^2$ term.
- **C.** the Fermi surface is not nested.
- **D.** $t'\neq0$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Both vHs have the same logarithmic DOS and the same nested hexagonal FS in the NN model (the lab shows identical band-only functions).
    2. The difference is $F_{aa} = |u_a(M_\alpha)|^2|u_a(M_\beta)|^2 = 0$ for p-type.
    3. Part C of the lab uses $t'=0$, so D is irrelevant.

**Q4 (single answer).** What fraction of the band-only $\log^2$ coefficient does the m-type vHs inherit for on-site interactions?

- **A.** 1
- **B.** 1/2
- **C.** 1/4
- **D.** 0

??? success "Answer and line-by-line reasoning"
    **C.**

    1. Two m-type $M$ states share one sublattice with amplitude $1/\sqrt2$ each.
    2. $F_{CC} = \tfrac12\times\tfrac12 = \tfrac14$.
    3. The lab measures increment ratios $0.255, 0.251, 0.250$.

**Q5 (multiple answers).** Why is a cubic term allowed in the Landau free energy of $2\times2$ order on the kagome lattice?

- **A.** $\mathbf Q_1+\mathbf Q_2+\mathbf Q_3$ is a reciprocal lattice vector.
- **B.** The order parameters are real.
- **C.** Time reversal is broken.
- **D.** The lattice lacks inversion symmetry.

??? success "Answer and line-by-line reasoning"
    **A and B.**

    1. A: momentum conservation modulo $G$ permits $\phi_1\phi_2\phi_3$.
    2. B: with $2\mathbf Q_\alpha\in G$, $\phi_\alpha$ are real and the product is a real scalar invariant under translations (which flip two signs).
    3. C, D: false; the kagome lattice is centrosymmetric and the term exists for a TRS-even order.

**Q6 (single answer).** Which statement about the TrH and SoD patterns is correct?

- **A.** They have different wave vectors.
- **B.** They differ by the sign of $\phi_1\phi_2\phi_3$.
- **C.** They are related by a lattice translation.
- **D.** One breaks time reversal.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Both are 3Q orders at the $M$ points.
    2. Translations flip two of the three signs, leaving the product invariant, so they cannot connect TrH and SoD (C false).
    3. The product's sign distinguishes them; both are real (D false).

**Q7 (multiple answers).** In lab Part D with $\Delta = 0.03t$ and $t' = -0.05t$:

- **A.** The gap at $M$ is $2\Delta$.
- **B.** The Fermi-level spectral weight vanishes everywhere on the original Fermi surface.
- **C.** The Fermi-level spectral weight is reduced most strongly at $M$.
- **D.** The sum of unfolded weights at each $\mathbf k$ is 3.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: printed gap $0.060t = 2\Delta$ (the doublet at $+g$ from $E_F$).
    2. B: false. Away from $M$ the gap shrinks to $0.016t$, below the broadening $\eta = 0.03t$, and $A(\mathbf k_F,E_F)$ stays at up to $72\%$ of its normal value: the gapping is partial.
    3. C: $15\%$ at $M$ vs $72\%$ maximum.
    4. D: asserted sum rule.

**Q8 (single answer).** What is the most defensible statement about time-reversal-symmetry breaking in AV$_3$Sb$_5$?

- **A.** It is established by μSR, Kerr and STM.
- **B.** It is excluded by all experiments.
- **C.** Some experiments (μSR, some STM and transport) were interpreted as TRS breaking, while high-resolution Kerr measurements found no spontaneous signal; the issue is unresolved.
- **D.** TRS breaking is required by the $2\times2$ structure.

??? success "Answer and line-by-line reasoning"
    **C.**

    1. Mielke *et al.* (μSR) and Jiang *et al.* (STM) reported signatures; Saykin *et al.* (Kerr) did not see a signal.
    2. A real $2\times2$ order (TrH/SoD) preserves TRS, so D is false.

**Q9 (single answer).** Why is CsTi$_3$Bi$_5$ valuable for theory of AV$_3$Sb$_5$?

- **A.** It has the same CDW at a higher temperature.
- **B.** It is isostructural but has no CDW, providing a negative control for any proposed mechanism.
- **C.** It is magnetic.
- **D.** It is an insulator.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Same structure, different $d$ count and vHs positions.
    2. A mechanism that predicts a CDW in both is falsified by CsTi$_3$Bi$_5$.

**Q10 (multiple answers).** Which statements about ScV$_6$Sn$_6$ are consistent with the text?

- **A.** Its CDW has the same $2\times2$ in-plane wave vector as CsV$_3$Sb$_5$.
- **B.** Its CDW wave vector is $(\tfrac13,\tfrac13,\tfrac13)$.
- **C.** Most other $R$V$_6$Sn$_6$ do not show a CDW.
- **D.** Large $c$-axis displacements of $R$ and Sn atoms are involved.

??? success "Answer and line-by-line reasoning"
    **B, C and D.**

    1. A is false: $\sqrt3\times\sqrt3\times3$, not $2\times2$.
    2. B, C, D summarise Sec. 29.8.

**Q11 (single answer).** In the Fock decoupling Eq. (29.14), a positive $V$ increases the hopping on bonds with:

- **A.** larger bond expectation $\chi_{ij}$.
- **B.** smaller $\chi_{ij}$.
- **C.** any $\chi_{ij}$ equally.
- **D.** no effect.

??? success "Answer and line-by-line reasoning"
    **A.**

    1. $t^{\rm eff}_{ij} = t + V\chi_{ij}$: stronger bonds get stronger — the self-reinforcing mechanism of bond order.
    2. The uniform part of $\chi$ only renormalises $t$ (the lab prints $\langle t_b\rangle = 1.088$–$1.353$).

**Q12 (single answer).** A DFT Wannier model of a new kagome compound puts a vHs 10 meV below $E_F$. Before predicting an SDW from the Lindhard function you should first:

- **A.** compute the band-only Lindhard function on a finer grid.
- **B.** determine the sublattice (orbital) character of the vHs states at the three $M$ points and compute $\chi^0_{ab}$ with form factors.
- **C.** add $t''$.
- **D.** compute the phonons.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. For a p-type vHs the band-only Lindhard function overestimates the on-site susceptibility at $M$ by a factor of about 3 at $T = t/40$ (lab) and misses the $\log^2$ cancellation entirely.
    2. Phonons (D) matter for the CDW question but not for this specific error.

## Practice problems

### Problem 29.1 — The flat-band identity  (difficulty: ★☆☆)

Prove $\cos^2\theta_1 + \cos^2\theta_2 + \cos^2(\theta_2-\theta_1) - 2\cos\theta_1\cos\theta_2\cos(\theta_2-\theta_1) = 1$.

??? success "Solution (line by line)"
    **Step 1.** Let $C = \cos(\theta_2-\theta_1) = c_1c_2 + s_1s_2$ with $s_i = \sin\theta_i$.

    **Step 2.** $C^2 - 2c_1c_2C = C(C - 2c_1c_2) = (c_1c_2 + s_1s_2)(s_1s_2 - c_1c_2) = s_1^2s_2^2 - c_1^2c_2^2$.

    **Step 3.** Total: $c_1^2 + c_2^2 + s_1^2s_2^2 - c_1^2c_2^2$.

    **Step 4.** Write $s_1^2s_2^2 = (1-c_1^2)(1-c_2^2) = 1 - c_1^2 - c_2^2 + c_1^2c_2^2$. Adding:

    $$
    \boxed{c_1^2 + c_2^2 + 1 - c_1^2 - c_2^2 + c_1^2c_2^2 - c_1^2c_2^2 = 1}
    $$

    **Sanity check:** at $\theta_1=\theta_2=0$: $1+1+1-2 = 1$.

### Problem 29.2 — Dirac velocity  (difficulty: ★★☆)

Expand Eq. (29.3) near $K$ and show $E_\pm\approx -t\mp v|\mathbf p|$ with $v = t\sqrt3/2$ (in units with $a=1$).

??? success "Solution (line by line)"
    **Step 1.** At $K$: $\theta_1 = 2\pi/3$, $\theta_2 = \pi/3$, $\theta_3 = -\pi/3$. Let $\mathbf k = K+\mathbf p$; $\delta\theta_1 = p_x/2$, $\delta\theta_2 = (p_x/2 + \sqrt3p_y/2)/2$, $\delta\theta_3 = \delta\theta_2 - \delta\theta_1$.

    **Step 2.** $c_1c_2c_3 = -\tfrac18 + \delta$ with $\delta = \sum_i\frac{\partial(c_1c_2c_3)}{\partial\theta_i}\delta\theta_i$, but at the Dirac point the first-order term vanishes (the minimum of $1+8c_1c_2c_3$ is zero). So expand to second order: $1 + 8c_1c_2c_3 \approx \kappa|\mathbf p|^2$.

    **Step 3.** By $C_3$ symmetry the quadratic form is isotropic; evaluate along $p_y = 0$: $\theta_1 = 2\pi/3 + p/2$, $\theta_2 = \pi/3 + p/4$, $\theta_3 = -\pi/3 - p/4$. Then $c_2c_3 = \cos(\pi/3 + p/4)\cos(\pi/3 + p/4) = \cos^2(\pi/3+p/4)$, $c_1 = \cos(2\pi/3 + p/2) = 2\cos^2(\pi/3+p/4) - 1$. Let $x = \cos^2(\pi/3 + p/4)$: $1 + 8x(2x-1) = 16x^2 - 8x + 1 = (4x-1)^2$.

    **Step 4.** With $u = \pi/3 + p/4$: $dx/du = -\sin 2u = -\sin(2\pi/3) = -\sqrt3/2$ at $p=0$, and $du = p/4$, so $x\approx\frac14 - \frac{\sqrt3 p}{8}$. Then $4x - 1 = -\sqrt3p/2$ and $\sqrt{1+8c_1c_2c_3} = \sqrt3|p|/2$.

    **Step 5.**

    $$
    \boxed{E_\pm\approx -t\mp\frac{\sqrt3}{2}t|\mathbf p|,\qquad v = \frac{\sqrt3}{2}t}
    $$

    **Sanity check:** with NN distance $d = 1/2$, $v = \sqrt3 t d$, the same form as graphene's $v = \frac32td_{\rm CC}$ up to the lattice-specific factor; units energy × length.

### Problem 29.3 — Fillings for the other sign of $t$  (difficulty: ★☆☆)

For $H = +t\sum c^\dagger c$ ($t>0$, flat band at the bottom), find the fillings of both vHs and their types.

??? success "Solution (line by line)"
    **Step 1.** $H\to-H$ maps $E\to-E$ with unchanged eigenvectors.

    **Step 2.** The p-type vHs stays at $E=0$, the m-type moves to $E = +2t$. The flat band is at $-2t$.

    **Step 3.** Fillings: states below $E$ in the new spectrum = states above $-E$ in the old. So $n^{(p)} = 1 - \tfrac5{12} = \tfrac7{12}$ and $n^{(m)} = 1 - \tfrac14 = \tfrac34$.

    $$
    \boxed{n^{(p)} = 7/12\ (\text{p-type}),\quad n^{(m)} = 3/4\ (\text{m-type})}
    $$

    **Sanity check:** the p-type state remains sublattice-pure — the type is a property of eigenvectors.

### Problem 29.4 — Form factor for a general vHs  (difficulty: ★★☆)

Suppose the vHs eigenvectors at $M_A$, $M_B$, $M_C$ are $u_\alpha = (\cos\vartheta\,e_\alpha + \sin\vartheta\,e^{\perp}_\alpha)$ — interpolating between pure ($\vartheta=0$) and mixed — where $e_\alpha$ is the unit vector on sublattice $\alpha$ and $e^\perp_\alpha = (e_\beta+e_\gamma)/\sqrt2$. Compute $\sum_aF_{aa}$ for the pair $(M_A, M_B)$ as a function of $\vartheta$.

??? success "Solution (line by line)"
    **Step 1.** Components: $u_A = (\cos\vartheta, \sin\vartheta/\sqrt2, \sin\vartheta/\sqrt2)$; $u_B = (\sin\vartheta/\sqrt2, \cos\vartheta, \sin\vartheta/\sqrt2)$.

    **Step 2.** $F_{AA} = \cos^2\vartheta\cdot\tfrac12\sin^2\vartheta$, $F_{BB} = \tfrac12\sin^2\vartheta\cos^2\vartheta$, $F_{CC} = \tfrac14\sin^4\vartheta$.

    **Step 3.**

    $$
    \boxed{\sum_aF_{aa} = \sin^2\vartheta\cos^2\vartheta + \tfrac14\sin^4\vartheta}
    $$

    **Sanity check:** $\vartheta=0$ (p-type): 0. $\vartheta=\pi/2$ (m-type): $1/4$. Intermediate characters (from orbital mixing or $t'$) interpolate smoothly — the "sublattice interference" is not all-or-nothing in real materials.

### Problem 29.5 — First-order jump  (difficulty: ★★☆)

With Eq. (29.12), take $a = a_0(T - T_0)$. Find $T_{\rm CDW} - T_0$ and the latent heat per unit volume $L = T_{\rm CDW}\Delta s$.

??? success "Solution (line by line)"
    **Step 1.** $a_c = |b|^2/(12C)$ gives $T_{\rm CDW} = T_0 + |b|^2/(12Ca_0)$.

    **Step 2.** Entropy $s = -\partial F/\partial T = -a_0\cdot3\phi^2$; in the ordered phase at $T_{\rm CDW}$, $\phi = \phi^* = |b|/(2C)$.

    **Step 3.** $\Delta s = s_{\rm normal} - s_{\rm CDW} = 3a_0\phi^{*2} = 3a_0|b|^2/(4C^2)$.

    **Step 4.**

    $$
    \boxed{T_{\rm CDW} = T_0 + \frac{|b|^2}{12Ca_0},\qquad L = T_{\rm CDW}\,\frac{3a_0|b|^2}{4C^2}}
    $$

    **Sanity check:** $b\to0$ gives a continuous transition ($T_{\rm CDW}\to T_0$, $L\to0$).

### Problem 29.6 — Loop current on a triangle  (difficulty: ★★☆)

Three sites on a triangle with hopping $t e^{i\varphi/3}$ on each bond (counterclockwise), one electron. Find the ground state, its energy and the circulating current as functions of the flux $\varphi$.

??? success "Solution (line by line)"
    **Step 1.** $H = -t\sum_{j}(e^{i\varphi/3}c^\dagger_{j+1}c_j + {\rm h.c.})$. Plane waves $c_m = 3^{-1/2}\sum_je^{-2\pi imj/3}c_j$, $m=0,\pm1$.

    **Step 2.** $\varepsilon_m = -2t\cos\left(\frac{2\pi m + \varphi}{3}\right)$.

    **Step 3.** For small $\varphi$ the ground state is $m=0$, $E_0 = -2t\cos(\varphi/3)$.

    **Step 4.** Current $I = -\partial E_0/\partial\varphi$ (in units of $e/\hbar$) $= -\frac{2t}{3}\sin(\varphi/3)$.

    $$
    \boxed{E_0 = -2t\cos\frac{\varphi}{3},\qquad I = -\frac{2t}{3}\sin\frac{\varphi}{3}}
    $$

    **Sanity check:** $I$ is odd in $\varphi$ and vanishes at $\varphi=0$: currents require broken TRS. Loop-current orders on the kagome lattice are self-consistent versions with fluxes of opposite sign on up and down triangles.

### Problem 29.7 — Unfolding sum rule  (difficulty: ★★☆)

Prove $\sum_JW_J(\mathbf k) = 3$ from Eq. (29.16).

??? success "Solution (line by line)"
    **Step 1.** $\sum_JW_J = \frac{1}{N_c}\sum_a\sum_J\sum_{s,s'\in a}\psi_J(s)\psi^*_J(s')$.

    **Step 2.** Completeness of supercell eigenvectors: $\sum_J\psi_J(s)\psi^*_J(s') = \delta_{ss'}$.

    **Step 3.** So $\sum_JW_J = \frac{1}{N_c}\sum_a N_c = 3$ (each sublattice has $N_c$ sites in the supercell).

    $$
    \boxed{\sum_JW_J(\mathbf k) = 3}
    $$

    **Sanity check:** the number of primitive bands; asserted numerically in the lab.

### Problem 29.8 — Estimating $V$ needed for bond order (numerical)  (difficulty: ★★★)

Using the lab, find the critical $V_c(T)$ for TrH bond order at the p-type filling for $T = t/100, t/200, t/400$ (use `scf` with `beta`). Plot $V_c$ vs $\ln(t/T)$ and interpret.

??? success "Solution (line by line)"
    **Step 1.** For each $T$, scan $V$ in steps of $0.1t$ with a small seed (`delta0=0.02`) and identify the smallest $V$ with $|\Delta|>10^{-4}$. Increase the $k$ grid ($n=36$) at the lowest $T$ so that $T$ exceeds the level spacing near $E_F$.

    **Step 2.** In the linearised theory, $V_c^{-1} = \lambda_{\rm bond}(T)$, the leading eigenvalue of the bond susceptibility. For a p-type vHs and $t'\ne0$, nesting is cut off by $t'$, so $\lambda_{\rm bond}$ grows at most like $\ln^2$ down to $T\sim|t'|$ scales and then saturates.

    **Step 3.** Expected outcome: $V_c$ decreases with decreasing $T$, roughly linearly in $1/\ln^2(t/T)$ at higher $T$, and levels off at the lowest $T$.

    $$
    \boxed{V_c(T)\approx[\lambda_{\rm bond}(T)]^{-1},\ \text{decreasing and saturating as } T\to0}
    $$

    **Sanity check:** at $T=t/200$ the lab gives no order at $V=0.4t$ and order at $1.2t$, so $V_c\in(0.4,1.2)t$; the scan should land in this interval.

### Problem 29.9 — Anomalous Hall estimate for a gapped kagome Dirac point  (difficulty: ★★☆)

A ferromagnetic kagome layer has spin-orbit-gapped Dirac points with mass $m$ and velocity $v$ at $K$ and $K'$ with the same sign of mass. With $E_F$ in the gap, what is $\sigma_{xy}$ per layer? Estimate the 3D value for a layer spacing $d = 1$ nm.

??? success "Solution (line by line)"
    **Step 1.** A massive 2D Dirac cone contributes $\sigma_{xy} = \operatorname{sgn}(m)\frac{e^2}{2h}$ when $E_F$ is in the gap ([Chapter 31](ch31-topology-correlations.md)).

    **Step 2.** Two valleys with equal sign: $\sigma_{xy}^{2D} = e^2/h$ (a Chern number $C=1$ per spin channel that is polarised).

    **Step 3.** 3D: $\sigma^{3D}_{xy} = \sigma^{2D}/d = (3.87\times10^{-5}\ {\rm S})/(10^{-9}\ {\rm m}) = 3.9\times10^4$ S/m $= 387$ $\Omega^{-1}$cm$^{-1}$.

    $$
    \boxed{\sigma^{3D}_{xy}\approx 4\times10^{2}\ \Omega^{-1}{\rm cm}^{-1}}
    $$

    **Sanity check:** the order of magnitude of the giant intrinsic AHE reported in Co$_3$Sn$_2$S$_2$ (about $10^3\ \Omega^{-1}$cm$^{-1}$); real materials have $E_F$ not exactly in the gap and several bands.

## Research project — One ab initio model for CsV$_3$Sb$_5$, CsTi$_3$Bi$_5$ and the 166 family: does sublattice-resolved van Hove physics decide who orders?

!!! info "At a glance"
    **Question:** With cRPA interactions and orbital-resolved Wannier models, does a single RPA/TU-FRG framework (plus DFPT electron-phonon coupling as a separate channel) predict $2\times2$ bond order in CsV$_3$Sb$_5$, no order in CsTi$_3$Bi$_5$, and which (if any) of ThV$_6$Sn$_6$, ScV$_6$Sn$_6$ and other $R$V$_6$Sn$_6$ are close to an electronic instability?
    **Test beds:** kagome CsV$_3$Sb$_5$, CsTi$_3$Bi$_5$, ScV$_6$Sn$_6$, ThV$_6$Sn$_6$ (and YV$_6$Sn$_6$ as a non-ordering 166 control).
    **Methods:** DFT + Wannier90 ($d$ only and $d+p$ windows); cRPA ($U$, $J$, $V_{\rm NN}$, $V_{\rm NNN}$); orbital-resolved $\chi^0$ with form factors; RPA in charge, spin and bond channels; truncated-unity FRG ([Chapter 18](ch18-functional-rg.md)); DFPT for $\lambda_{\mathbf q}$ at $M$ and $L$.
    **Compute:** cluster; DFT+Wannier+cRPA ~$10^4$ core-hours for four compounds; TU-FRG ~$10^3$–$10^4$; DFPT ~$10^4$.
    **Target journals:** Phys. Rev. B for the systematic study; Phys. Rev. Lett., npj Quantum Materials or Nature Communications if the framework makes a successful, non-trivial prediction (e.g. a 166 compound or a doping level with a predicted $2\times2$ instability).

### Why it matters

Most theoretical papers on AV$_3$Sb$_5$ study one compound with model parameters. A mechanism that is correct must explain *negative* cases too. CsTi$_3$Bi$_5$ (no CDW) and the $R$V$_6$Sn$_6$ (mostly no CDW, and a different CDW in ScV$_6$Sn$_6$) are ideal controls, and the reader already has the cRPA and RPA/FRG pipelines.

### The open question

Precisely: *Is there a single, ab initio-parameterised electronic criterion — for example the leading bond-channel eigenvalue at $M$ computed with full orbital form factors and cRPA $V/U$ — that is above threshold for CsV$_3$Sb$_5$ and below it for CsTi$_3$Bi$_5$ and YV$_6$Sn$_6$, and how much electron-phonon coupling must be added to reach the observed $T_{\rm CDW}$?* Several groups have computed parts of this (DFT phonons, cRPA, FRG for model parameters). Search arXiv thoroughly (AV3Sb5 cRPA, CsTi3Bi5 FRG, kagome functional renormalization ab initio, ScV6Sn6 mechanism, RV6Sn6 electronic structure) before starting; the systematic cross-material comparison with one framework may or may not have been done by the time you read this.

### Plan, step by step

1. **Wannier models.** For each compound, DFT (experimental structures), Wannierise (i) V/Ti $d$ only, (ii) $d$ + Sb/Bi/Sn $p$. *Checkpoint:* reproduce the DFT bands within 10 meV near $E_F$; print the sublattice/orbital weights at the three $M$ points for every band within $\pm0.3$ eV, and classify each vHs as p-type, m-type or mixed (generalising lab Part A). Expected: p- and m-type vHs within $\sim0.1$ eV of $E_F$ in CsV$_3$Sb$_5$, further away in CsTi$_3$Bi$_5$.
2. **cRPA.** Compute on-site Kanamori parameters and inter-site $V$ for both windows. *Checkpoint:* screened $U$ of the order of a few eV and $V_{\rm NN}$ clearly smaller than $U$; record your values for both windows, because their spread is part of the result.
3. **Bare and RPA susceptibilities.** Generalise lab Part C to orbitals and $k_z$. Compute the leading eigenvalues in the spin, charge and bond channels at $M$ and $L$. *Checkpoint:* for the NN kagome limit you must recover the lab's p/m increments.
4. **TU-FRG.** Run the multi-orbital TU-FRG with cRPA initial conditions; identify the leading instability and its critical scale $\Lambda_c$ for each compound and for doping (rigid band $\pm0.05$ e/f.u.).
5. **Electron-phonon channel.** DFPT for $\lambda_{\mathbf q}$ at $M$ and $L$; add the phonon-mediated interaction to the bond/charge channel (e.g. as a frequency-independent attraction at the RPA level) and see whether the combined criterion separates ordering from non-ordering compounds.
6. **Predictions.** For ThV$_6$Sn$_6$ and other 166 candidates: is any member, or a doped version, predicted to have an $M$-point electronic instability? Give the doping/strain at which the leading eigenvalue crosses threshold.

### What makes it publishable

A cross-material, single-framework result: a plot of the leading bond-channel eigenvalue (with and without phonons) for all compounds, separating orderers from non-orderers, and at least one prediction. Figures: sublattice-resolved Fermi surfaces for each material; $\lambda(\mathbf q)$ maps; FRG flows; a "phase diagram" in the plane ($V/U$, vHs distance from $E_F$) with each material placed on it.

### Risks, controls and how to know you are wrong

* **Control 1:** the framework must *not* predict $M$-point order for YV$_6$Sn$_6$ and CsTi$_3$Bi$_5$; if it does, the electronic criterion is not discriminating.
* **Control 2:** the NN kagome limit and the lab's numbers must be reproduced by your multi-orbital code.
* **Risk:** $k_z$ dispersion and Sb $p_z$ states make 2D models unreliable; include $k_z$ from the start.
* **Risk:** cRPA double-counts screening in FRG; state the choice (e.g. use cRPA from the $d$-only window, or constrained FRG starting scale) and test sensitivity.
* **How you know you are wrong:** if the predicted ordering tendency is dominated by a channel that experiments rule out (e.g. SDW at $M$ in CsV$_3$Sb$_5$), revisit the form factors and the double counting.

### Starting point in this repository

Lab 29: `chi0` (Part C) is the template for the orbital-resolved susceptibility — replace `hk_batch` by your Wannier Hamiltonian $H(\mathbf k)$ read from `wannier90_hr.dat`, keep the form factors, and add an orbital index. `scf` and `unfold` (Part D) let you test any candidate order parameter quickly at mean-field level and produce ARPES-comparable unfolded spectra.

## Further reading

* B. R. Ortiz *et al.*, *Phys. Rev. Mater.* **3**, 094407 (2019) — discovery of AV$_3$Sb$_5$.
* B. R. Ortiz *et al.*, *Phys. Rev. Lett.* **125**, 247002 (2020) — CsV$_3$Sb$_5$, a $\mathbb Z_2$ topological kagome metal with superconductivity.
* M. L. Kiesel and R. Thomale, *Phys. Rev. B* **86**, 121105(R) (2012) — sublattice interference.
* M. L. Kiesel, C. Platt and R. Thomale, *Phys. Rev. Lett.* **110**, 126405 (2013) — FRG of the kagome Hubbard model.
* W.-S. Wang, Z.-Z. Li, Y.-Y. Xiang and Q.-H. Wang, *Phys. Rev. B* **87**, 115135 (2013) — competing orders at van Hove filling.
* M. M. Denner, R. Thomale and T. Neupert, *Phys. Rev. Lett.* **127**, 217601 (2021) — charge order in AV$_3$Sb$_5$.
* T. Park, M. Ye and L. Balents, *Phys. Rev. B* **104**, 035142 (2021) — saddle points and Landau theory.
* Y.-P. Lin and R. M. Nandkishore, *Phys. Rev. B* **104**, 045122 (2021) — complex charge density waves at van Hove singularities.
* X. Feng, K. Jiang, Z. Wang and J. Hu, *Sci. Bull.* **66**, 1384 (2021) — chiral flux phase.
* H. Tan, Y. Liu, Z. Wang and B. Yan, *Phys. Rev. Lett.* **127**, 046401 (2021) — DFT of the CDW.
* M. Kang *et al.*, *Nature Phys.* **18**, 301 (2022) — twofold van Hove singularity in CsV$_3$Sb$_5$.
* Y. Hu *et al.*, *Nature Commun.* **13**, 2220 (2022) — rich nature of the van Hove singularities.
* H. Li *et al.*, *Phys. Rev. X* **11**, 031050 (2021) — CDW without acoustic phonon anomaly.
* Y.-X. Jiang *et al.*, *Nature Mater.* **20**, 1353 (2021) — chiral charge order (STM).
* C. Mielke III *et al.*, *Nature* **602**, 245 (2022) — μSR evidence for TRS breaking.
* D. R. Saykin *et al.*, *Phys. Rev. Lett.* **131**, 016901 (2023) — high-resolution Kerr effect.
* C. Guo *et al.*, *Nature* **611**, 461 (2022) — switchable chiral transport.
* L. Nie *et al.*, *Nature* **604**, 59 (2022) — CDW-driven nematicity.
* Y. Xu *et al.*, *Nature Phys.* **18**, 1470 (2022) — three-state nematicity and Kerr effect.
* H. Li *et al.*, *Nature Phys.* **18**, 265 (2022) — rotation symmetry breaking in KV$_3$Sb$_5$.
* H. Chen *et al.*, *Nature* **599**, 222 (2021) — roton pair density wave.
* H. Li *et al.*, *Nature Phys.* **19**, 1591 (2023) — nematicity without CDW in CsTi$_3$Bi$_5$.
* T. Neupert, M. M. Denner, J.-X. Yin, R. Thomale and M. Z. Hasan, *Nature Phys.* **18**, 137 (2022) — review.
* J.-X. Yin, B. Lian and M. Z. Hasan, *Nature* **612**, 647 (2022) — review of topological kagome magnets and superconductors.
* X. Teng *et al.*, *Nature* **609**, 490 (2022) — CDW in antiferromagnetic FeGe.
* H. W. S. Arachchige *et al.*, *Phys. Rev. Lett.* **129**, 216402 (2022) — CDW in ScV$_6$Sn$_6$.
* E. Liu *et al.*, *Nature Phys.* **14**, 1125 (2018) — giant AHE in Co$_3$Sn$_2$S$_2$.
* N. Morali *et al.*, *Science* **365**, 1286 (2019) — Fermi arcs in Co$_3$Sn$_2$S$_2$.
* L. Ye *et al.*, *Nature* **555**, 638 (2018) — massive Dirac fermions in Fe$_3$Sn$_2$.
* S. Nakatsuji, N. Kiyohara and T. Higo, *Nature* **527**, 212 (2015) — AHE in Mn$_3$Sn.
* M. Kang *et al.*, *Nature Mater.* **19**, 163 (2020) — Dirac fermions and flat bands in FeSn.
* M. Kang *et al.*, *Nature Commun.* **11**, 4004 (2020) — topological flat bands in CoSn.
