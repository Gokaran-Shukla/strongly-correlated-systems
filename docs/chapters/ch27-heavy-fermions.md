# Chapter 27 — Heavy fermions and the Kondo lattice

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch27-heavy-fermions/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch27-heavy-fermions/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Formulate the periodic Anderson model (PAM) and derive the Kondo lattice model from it by a Schrieffer-Wolff transformation, $J_K = 8V^2/U_f$ at the symmetric point.
    - Derive the RKKY interaction and the Doniach competition between Kondo screening and magnetic order, and connect it to the large-versus-small Fermi-surface question (Luttinger's theorem with $f$ electrons).
    - Solve the Read-Newns slave-boson mean-field theory of the Kondo lattice: hybridised bands, the hybridisation gap, $T_K = De^{-1/(\rho J_K)}$, $V^2 = DT_K$ and $m^*/m = D/T_K$; recover these numbers from the lab.
    - Explain heavy masses, the Kadowaki-Woods ratio, heavy-fermion quantum criticality (spin-density-wave versus Kondo-breakdown scenarios) and heavy-fermion superconductivity, using YbRh$_2$Si$_2$, CeCu$_{6-x}$Au$_x$ and CeCoIn$_5$.
    - Judge Kondo insulators (SmB$_6$, cautiously) and flat-band systems (twisted bilayer graphene as a topological heavy-fermion problem, kagome flat bands) as heavy-fermion analogues.

**Prerequisites:** Chapters [3](ch03-greens-functions.md), [5](ch05-fermi-liquid.md), [8](ch08-anderson-kondo.md), [13](ch13-slave-particles.md), [22](ch22-quantum-magnetism.md) · **Lab:** `code/labs/ch27_heavy_fermions.py` · **Test beds:** square-lattice Kondo lattice, two-impurity Anderson cluster, CeCoIn$_5$, YbRh$_2$Si$_2$, CeCu$_{6-x}$Au$_x$, SmB$_6$, twisted bilayer graphene, kagome flat bands

Conventions: $\hbar = k_B = 1$. Conduction electrons $c_{\mathbf{k}\sigma}$ with dispersion $\varepsilon_\mathbf{k}$ measured from the chemical potential where stated; $\rho$ is the conduction density of states **per spin per site** at the Fermi level; for a flat band of half-width $D$, $\rho = 1/(2D)$. Local moments $\mathbf{S}_i$; the conduction spin density at site $i$ is $\mathbf{s}_i = \tfrac12\sum_{\alpha\beta}c^\dagger_{i\alpha}\boldsymbol{\sigma}_{\alpha\beta}c_{i\beta}$. Antiferromagnetic Kondo coupling means $J_K>0$ in $J_K\mathbf{S}_i\cdot\mathbf{s}_i$.

## 27.1 What makes a fermion heavy

Heavy-fermion compounds are intermetallics of Ce, Yb, U (and a few Pr, Np, Pu) with partially filled $4f$ or $5f$ shells. At high temperature the $f$ electrons behave as local moments: Curie-Weiss susceptibility, a resistivity rising on cooling as $-\ln T$ (single-ion Kondo scattering). Below a coherence temperature $T^*$ of order 10–100 K the moments are absorbed into the Fermi sea, and a Fermi liquid with enormous effective mass appears:

- Sommerfeld coefficients $\gamma = C/T$ of several hundred to over a thousand mJ mol$^{-1}$K$^{-2}$ (CeAl$_3$, CeCu$_2$Si$_2$, UBe$_{13}$), versus about 1 mJ mol$^{-1}$K$^{-2}$ for a simple metal: $m^*/m\sim 10^2$–$10^3$.
- A Pauli susceptibility enhanced by the same factor, with a Wilson ratio $R_W = \pi^2\chi/(3\mu_B^2\gamma)$ of order 1–2, as for a Fermi liquid of heavy quasiparticles ([Chapter 5](ch05-fermi-liquid.md)).
- A resistivity $\rho(T) = \rho_0 + AT^2$ with a huge $A$.
- de Haas-van Alphen orbits with heavy cyclotron masses, and Fermi surfaces that count the $f$ electrons.

The classic reviews are G. R. Stewart, *Rev. Mod. Phys.* **56**, 755 (1984) and the book by A. C. Hewson, *The Kondo Problem to Heavy Fermions* (Cambridge University Press, 1993). The first heavy-fermion superconductor, CeCu$_2$Si$_2$, was found by F. Steglich *et al.*, *Phys. Rev. Lett.* **43**, 1892 (1979).

The single-impurity physics is in [Chapter 8](ch08-anderson-kondo.md): a local moment coupled antiferromagnetically to a Fermi sea is screened below $T_K = De^{-1/(\rho J_K)}$, leaving a Fermi liquid with a resonance of width $T_K$ at $E_F$. The lattice question is what happens when *every* unit cell has a moment.

## 27.2 Models

### 27.2.1 The periodic Anderson model

$$
H_{\rm PAM} = \sum_{\mathbf{k}\sigma}\varepsilon_\mathbf{k}c^\dagger_{\mathbf{k}\sigma}c_{\mathbf{k}\sigma}
+ \varepsilon_f\sum_{i\sigma}n^f_{i\sigma}
+ U_f\sum_i n^f_{i\uparrow}n^f_{i\downarrow}
+ V\sum_{i\sigma}\left(c^\dagger_{i\sigma}f_{i\sigma} + f^\dagger_{i\sigma}c_{i\sigma}\right).
\tag{27.1}
$$

One $f$ orbital per site (real Ce $4f^1$ has a $J = 5/2$ sextet split by the crystal field into Kramers doublets; the lowest doublet plays the role of the spin-1/2 here). Local hybridisation $V$ is the simplest choice; real hybridisation is $\mathbf{k}$-dependent and carries the symmetry of the $f$ orbitals, which matters for topology (Section 27.8).

At $U_f = 0$ the PAM is quadratic and its bands are those of the mean-field theory of Section 27.5 with $\lambda\to\varepsilon_f$, $V$ bare. The interacting problem in the **Kondo regime** $\varepsilon_f < \mu < \varepsilon_f + U_f$, $V^2\rho\ll\vert\varepsilon_f - \mu\vert, \varepsilon_f + U_f - \mu$ has $n_f\approx 1$ and local moments.

### 27.2.2 Schrieffer-Wolff: from PAM to the Kondo lattice

In the Kondo regime, charge fluctuations of the $f$ shell are virtual. Second-order perturbation theory in $V$ (the Schrieffer-Wolff transformation, derived for one site in [Chapter 8](ch08-anderson-kondo.md)) has two virtual channels for each site: $f^1\to f^0$ (an $f$ electron hops out, energy cost $\mu - \varepsilon_f$) and $f^1\to f^2$ (a conduction electron hops in, cost $\varepsilon_f + U_f - \mu$). The spin-dependent part of the effective Hamiltonian is

$$
H_{\rm KL} = \sum_{\mathbf{k}\sigma}\varepsilon_\mathbf{k}c^\dagger_{\mathbf{k}\sigma}c_{\mathbf{k}\sigma} + J_K\sum_i\mathbf{S}_i\cdot\mathbf{s}_i,
\qquad
J_K = 2V^2\left[\frac{1}{\mu - \varepsilon_f} + \frac{1}{\varepsilon_f + U_f - \mu}\right].
\tag{27.2}
$$

At the particle-hole symmetric point $\varepsilon_f - \mu = -U_f/2$:

$$
J_K = 2V^2\left[\frac{2}{U_f} + \frac{2}{U_f}\right] = \frac{8V^2}{U_f}.
\tag{27.3}
$$

This is the **Kondo lattice model** (KLM). The lab uses Eq. (27.3) to label the axis of the two-impurity calculation. (The prefactor depends on the normalisation of $\mathbf{s}$; with $\mathbf{s} = \tfrac12c^\dagger\boldsymbol{\sigma}c$ the factor is 2 as written.) The derivation also generates a potential-scattering term, which we drop.

### 27.2.3 Two energy scales from one coupling

The coupling $J_K$ does two things.

**(i) Kondo screening.** For one site, the poor-man's scaling of [Chapter 8](ch08-anderson-kondo.md) gives

$$
T_K\simeq D\,e^{-1/(\rho J_K)} .
\tag{27.4}
$$

**(ii) RKKY interaction.** A moment at $\mathbf{R}_1$ polarises the conduction electrons, and the polarisation is felt by a moment at $\mathbf{R}_2$. Treat $h^a = J_K S_1^a$ as a static local field acting on $s^a(\mathbf{R}_1)$. Define the static non-local spin susceptibility of the conduction electrons by the linear response to a perturbation $\mathbf{h}\cdot\mathbf{s}(\mathbf{R}_1)$:

$$
\langle s^a(\mathbf{R}_2)\rangle = -\chi_s(\mathbf{R}_2 - \mathbf{R}_1)\,h^a .
$$

(The minus sign makes $\chi_s>0$ for the local response: a field $\mathbf{h}\cdot\mathbf{s}$ lowers the energy for $\mathbf{s}$ antiparallel to $\mathbf{h}$.) The induced spin density at $\mathbf{R}_2$ couples to $\mathbf{S}_2$:

$$
J_K\mathbf{S}_2\cdot\langle\mathbf{s}(\mathbf{R}_2)\rangle = -J_K^2\,\chi_s(\mathbf{R}_{12})\,\mathbf{S}_1\cdot\mathbf{S}_2 .
$$

Second-order perturbation theory gives $E^{(2)} = -\tfrac12\sum_{ij}h_i\chi_{ij}h_j$; the two cross terms $(1,2)$ and $(2,1)$ give exactly the line above (the diagonal terms are constants). Hence

$$
H_{\rm RKKY} = J_{\rm RKKY}(\mathbf{R}_{12})\,\mathbf{S}_1\cdot\mathbf{S}_2,\qquad
J_{\rm RKKY}(\mathbf{R}) = -J_K^2\,\chi_s(\mathbf{R}),
\tag{27.5}
$$

with

$$
\chi_s(\mathbf{q}) = \frac{1}{2N}\sum_\mathbf{k}\frac{f(\varepsilon_\mathbf{k}) - f(\varepsilon_{\mathbf{k}+\mathbf{q}})}{\varepsilon_{\mathbf{k}+\mathbf{q}} - \varepsilon_\mathbf{k}},\qquad
\chi_s(\mathbf{q}\to0) = \frac{\rho}{2}.
\tag{27.6}
$$

The sign of $J_{\rm RKKY}$ follows the oscillations of $\chi_s(\mathbf{R})$ ($\propto\cos(2k_FR)/R^d$ at large $R$ in a free-electron metal), so the RKKY coupling is ferromagnetic at short distance and oscillates. Its magnitude scales as

$$
T_{\rm RKKY}\sim c\,\rho J_K^2 ,
\tag{27.7}
$$

with a material-dependent prefactor $c$.

**A lattice example.** On a bipartite lattice at half filling the RKKY coupling between sites of opposite sublattices is antiferromagnetic and between equal sublattices ferromagnetic. The lab checks exactly this on a 6-site ring: at small $V$ two impurities on neighbouring sites form a singlet ($\langle\mathbf{S}_1\cdot\mathbf{S}_2\rangle = -0.7481$ at $J_K = 0.03t$, the singlet value being $-3/4$), and on next-nearest sites a triplet ($+0.2494$, triplet value $+1/4$). The singlet-triplet splitting grows by a factor $16.38$ when $V$ doubles ($V^4\propto J_K^2$, Eq. (27.7)).

## 27.3 The Doniach phase diagram

### 27.3.1 The argument

Equations (27.4) and (27.7) depend very differently on $x = \rho J_K$:

$$
\frac{T_K}{T_{\rm RKKY}}\propto\frac{e^{-1/x}}{x^2}.
\tag{27.8}
$$

For small $x$ the essential singularity makes $T_K$ tiny and RKKY wins: the moments order magnetically (usually antiferromagnetically) before they can be screened. For larger $x$ Kondo screening sets in first and a paramagnetic heavy Fermi liquid forms. Between them lies a quantum phase transition at $x_c$ where $T_K\approx T_{\rm RKKY}$ (S. Doniach, *Physica B+C* **91**, 231 (1977)).

Schematically, in the $(x, T)$ plane: $T_N(x)$ first rises as $\rho J_K^2$, reaches a maximum, and is pushed to zero at $x_c$ by Kondo screening; above $x_c$ the coherence temperature of the heavy Fermi liquid rises as $T_K$. Pressure is the usual experimental knob: it increases hybridisation, so in Ce compounds (where $4f^1$ is the magnetic state) pressure moves the system toward the Kondo side; in Yb compounds ($4f^{13}$, a hole analogue) pressure tends to stabilise magnetism.

### 27.3.2 What the cluster shows

The two-impurity Anderson cluster of the lab (two $f$ orbitals with $U_f = 6t$ coupled by $V$ to sites of a 6-site ring) is the smallest system with both effects. Table of the lab output for neighbouring impurities ($r=1$):

| $J_K = 8V^2/U_f$ | $\langle\mathbf{S}_1\cdot\mathbf{S}_2\rangle$ | $\langle\mathbf{S}_{f1}\cdot\mathbf{s}_{c0}\rangle$ |
|---|---|---|
| $0.030t$ | $-0.7481$ | $-0.0024$ |
| $0.333t$ | $-0.7250$ | $-0.0291$ |
| $1.333t$ | $-0.5869$ | $-0.1459$ |
| $2.613t$ | $-0.3473$ | $-0.2936$ |
| $5.333t$ | $-0.1188$ | $-0.3986$ |
| $12.0t$ | $-0.0329$ | $-0.4211$ |

At small $J_K$ the impurities form an inter-impurity (RKKY) singlet and ignore the conduction electrons; at large $J_K$ each impurity forms a local Kondo singlet with its conduction site and the inter-impurity correlation disappears. The crossover near $J_K\approx 2t$ is set by the finite-size gap ($2t$) of the 6-site ring, which plays the role of an infrared cutoff (like temperature) for Kondo screening. The two largest $V$ values are outside the Schrieffer-Wolff regime ($V\sim U_f/2$) and should be read as "strong hybridisation", not as a precise $J_K$.

!!! note "Two impurities are not a lattice"
    The two-impurity Kondo model has its own famous physics: for particle-hole symmetric conduction bands an unstable fixed point separates the RKKY-singlet and Kondo-screened phases (B. A. Jones, C. M. Varma and J. W. Wilkins, *Phys. Rev. Lett.* **61**, 125 (1988)); without that symmetry the two regimes are connected by a crossover. The lattice problem adds the Fermi-surface volume question (next section), which no impurity model can address.

## 27.4 Large and small Fermi surfaces

### 27.4.1 Luttinger's theorem with local moments

Luttinger's theorem states that the volume enclosed by the Fermi surface of a Fermi liquid counts all electrons (mod filled bands). For the PAM in the Kondo regime the $f$ electrons are electrons, so a paramagnetic Fermi liquid adiabatically connected to $U_f = 0$ has

$$
\frac{2V_{\rm FS}}{(2\pi)^d}v_{\rm cell} = n_c + n_f = n_c + 1 \pmod 2 .
\tag{27.9}
$$

For the Kondo lattice model the $f$ electrons are replaced by spins, and it is not obvious that they should count. M. Oshikawa (*Phys. Rev. Lett.* **84**, 3370 (2000)) showed by a flux-threading argument that in a Fermi liquid phase of the KLM without symmetry breaking or topological order the Fermi volume must count $n_c + 1$: the **large Fermi surface**. The spins are "dissolved" into the Fermi sea as composite heavy fermions.

The alternatives are (i) a magnetically ordered state with a doubled unit cell, whose Fermi surface counts only $n_c$ in the reduced zone (the "small" Fermi surface reconstructed by the order), and (ii) a paramagnetic metal with a small Fermi surface, which Oshikawa's argument permits only if the spins form a spin liquid with topological order — the **fractionalised Fermi liquid** FL$^*$ (T. Senthil, S. Sachdev and M. Vojta, *Phys. Rev. Lett.* **90**, 216403 (2003)).

The lab shows the two volumes for $n_c = 0.8$:

```text
bare FS encloses 0.3966 of the BZ (n_c/2 = 0.4000); heavy FS encloses 0.8972 ((n_c+1)/2 = 0.9000)
```

(the small deviations come from the finite temperature $T = 0.004t$ and the $240\times240$ grid).

![Square-lattice Kondo lattice at n_c = 0.8: the small Fermi surface of the bare conduction band (grey dashed) and the large heavy Fermi surface of the hybridised lower band (blue), enclosing (n_c + 1)/2 of the Brillouin zone per spin.](../figures/ch27/small_vs_large_fs.png)

### 27.4.2 Why it matters experimentally

A jump of the Fermi volume across a quantum critical point is a sharp test of the "Kondo breakdown" scenario (Section 27.6). Quantum oscillations in CeRhIn$_5$ under pressure show a change of the Fermi surface near the pressure where antiferromagnetism disappears (H. Shishido, R. Settai, H. Harima and Y. Ōnuki, *J. Phys. Soc. Jpn.* **74**, 1103 (2005)), and the Hall coefficient of YbRh$_2$Si$_2$ shows a crossover that sharpens toward a jump as $T\to0$ at the field-tuned critical point (S. Paschen *et al.*, *Nature* **432**, 881 (2004)).

## 27.5 Slave-boson mean-field theory of the Kondo lattice

### 27.5.1 Fermionic representation and decoupling

Represent each local spin by Abrikosov fermions, $\mathbf{S}_i = \tfrac12 f^\dagger_{i\alpha}\boldsymbol{\sigma}_{\alpha\beta}f_{i\beta}$, with the constraint $n^f_i = 1$. Using the completeness relation $\sum_a\sigma^a_{\alpha\beta}\sigma^a_{\gamma\delta} = 2\delta_{\alpha\delta}\delta_{\beta\gamma} - \delta_{\alpha\beta}\delta_{\gamma\delta}$:

$$
\begin{aligned}
\mathbf{S}_i\cdot\mathbf{s}_i &= \frac14\sum f^\dagger_\alpha f_\beta c^\dagger_\gamma c_\delta\,\sigma^a_{\alpha\beta}\sigma^a_{\gamma\delta}
= \frac14\left[2\sum_{\alpha\beta}f^\dagger_\alpha f_\beta c^\dagger_\beta c_\alpha - n^f n^c\right].
\end{aligned}
$$

Reorder the first term (site index dropped): $f^\dagger_\alpha f_\beta c^\dagger_\beta c_\alpha = f^\dagger_\alpha f_\beta(\delta_{\alpha\beta} - c_\alpha c^\dagger_\beta) = \delta_{\alpha\beta}f^\dagger_\alpha f_\beta - f^\dagger_\alpha c_\alpha c^\dagger_\beta f_\beta$, where in the last step we moved $c_\alpha$ to the left of $f_\beta$ (one sign) and absorbed it. Summing over $\alpha,\beta$:

$$
\mathbf{S}\cdot\mathbf{s} = -\frac12\left(\sum_\alpha f^\dagger_\alpha c_\alpha\right)\left(\sum_\beta c^\dagger_\beta f_\beta\right) + \frac{n^f}{2} - \frac{n^fn^c}{4}.
\tag{27.10}
$$

With $n^f = 1$ the last two terms are a constant and a shift of the conduction chemical potential. The Kondo interaction is therefore an attraction in the "hybridisation channel" $B_i = \sum_\beta c^\dagger_{i\beta}f_{i\beta}$:

$$
J_K\mathbf{S}_i\cdot\mathbf{s}_i \simeq -\frac{J_K}{2}B_i^\dagger B_i .
\tag{27.11}
$$

Decouple with the mean field $\langle B_i\rangle$ (a Hubbard-Stratonovich field that becomes the slave boson in the large-$N$ formulation; N. Read and D. M. Newns, *J. Phys. C* **16**, 3273 (1983); P. Coleman, *Phys. Rev. B* **29**, 3035 (1984)):

$$
-\frac{J_K}{2}B^\dagger B\;\to\; V\,B^\dagger + V^*B + \frac{2\vert V\vert^2}{J_K},\qquad
V = -\frac{J_K}{2}\langle B\rangle = -\frac{J_K}{2}\sum_\sigma\langle c^\dagger_\sigma f_\sigma\rangle .
\tag{27.12}
$$

Enforce $\langle n^f\rangle = 1$ with a Lagrange multiplier $\lambda$. Taking $V$ real and uniform, the mean-field Hamiltonian is

$$
H_{\rm MF} = \sum_{\mathbf{k}\sigma}\begin{pmatrix}c^\dagger_{\mathbf{k}\sigma} & f^\dagger_{\mathbf{k}\sigma}\end{pmatrix}
\begin{pmatrix}\varepsilon_\mathbf{k} & V\\ V & \lambda\end{pmatrix}
\begin{pmatrix}c_{\mathbf{k}\sigma}\\ f_{\mathbf{k}\sigma}\end{pmatrix}
+ N_s\left(\frac{2V^2}{J_K} - \lambda\right).
\tag{27.13}
$$

It is a PAM with $U_f = 0$, a renormalised $f$ level $\lambda$ and a renormalised hybridisation $V$. Physically, $\lambda$ is the position of the Kondo resonance and $V$ its coupling to the band.

### 27.5.2 Bands and eigenvectors

Diagonalising the $2\times2$ block:

$$
E_\pm(\mathbf{k}) = \frac{\varepsilon_\mathbf{k} + \lambda}{2}\pm\frac{R_\mathbf{k}}{2},\qquad R_\mathbf{k} = \sqrt{(\varepsilon_\mathbf{k} - \lambda)^2 + 4V^2}.
\tag{27.14}
$$

The conduction weight of the lower band is $u_\mathbf{k}^2 = \tfrac12[1 - (\varepsilon_\mathbf{k} - \lambda)/R_\mathbf{k}]$, the $f$ weight $v_\mathbf{k}^2 = 1 - u_\mathbf{k}^2$, and $u_\mathbf{k}v_\mathbf{k} = -V/R_\mathbf{k}$ (lower band; $+V/R_\mathbf{k}$ for the upper band). The **direct hybridisation gap** $\min_\mathbf{k}[E_+ - E_-] = 2V$ occurs at $\varepsilon_\mathbf{k} = \lambda$; the indirect gap between the top of $E_-$ and the bottom of $E_+$ is much smaller when the conduction band is wide. By the Hellmann-Feynman theorem the quasiparticle velocity is reduced by the conduction weight:

$$
\frac{\partial E_-}{\partial\varepsilon_\mathbf{k}} = u_\mathbf{k}^2
\quad\Rightarrow\quad
\frac{m^*}{m} = \frac{1}{u_{\mathbf{k}_F}^2}.
\tag{27.15}
$$

### 27.5.3 Saddle-point equations

Minimising the free energy with respect to $V$ and making it stationary with respect to $\lambda$ (with $\mu$ fixed by $n_c$):

$$
\begin{aligned}
1 &= \frac{J_K}{N_s}\sum_\mathbf{k}\frac{f(E_{-,\mathbf{k}}) - f(E_{+,\mathbf{k}})}{R_\mathbf{k}}, &&\text{(gap equation)}\\
1 &= \frac{2}{N_s}\sum_\mathbf{k}\left[v_\mathbf{k}^2f(E_{-,\mathbf{k}}) + u_\mathbf{k}^2f(E_{+,\mathbf{k}})\right], &&\text{(constraint } n_f = 1)\\
n_c + 1 &= \frac{2}{N_s}\sum_\mathbf{k}\left[f(E_{-,\mathbf{k}}) + f(E_{+,\mathbf{k}})\right]. &&\text{(total number)}
\end{aligned}
\tag{27.16}
$$

The gap equation follows from Eq. (27.12): $\sum_\sigma\langle c^\dagger f\rangle = 2\cdot(-V/R)$ per occupied lower-band state, so $V = -\tfrac{J_K}{2}\cdot\tfrac{1}{N_s}\sum_\mathbf{k}2(-V/R_\mathbf{k})$, and dividing by $V$ gives the first line.

### 27.5.4 Analytic solution for a flat band at $T = 0$

Take $\rho = 1/(2D)$ on $[-D, D]$, measure energies from $\mu = 0$, and assume (to be checked) $0 < \lambda\ll V\ll D$. The lower band crosses $\mu$ where $E_-(\varepsilon) = 0$, i.e. $(\varepsilon - 0)(\lambda - 0) = V^2$:

$$
\varepsilon_F^* = \frac{V^2}{\lambda}.
\tag{27.17}
$$

All states with $\varepsilon < V^2/\lambda$ are in the occupied lower band; the upper band is empty.

**Constraint.** With $x = \varepsilon - \lambda$, $v^2 = \tfrac12(1 + x/\sqrt{x^2 + 4V^2})$ and $\int v^2\,\mathrm{d}x = \tfrac12[x + \sqrt{x^2+4V^2}]$. At the upper limit $x_u = V^2/\lambda - \lambda$ we use $(a - b)^2 + 4ab = (a+b)^2$ with $a = V^2/\lambda$, $b = \lambda$, $ab = V^2$: $\sqrt{x_u^2 + 4V^2} = V^2/\lambda + \lambda$, so the antiderivative equals $V^2/\lambda$. At the lower limit $x\approx -D$ it is $\approx V^2/D\ll V^2/\lambda$. Hence

$$
1 = 2\rho\frac{V^2}{\lambda}\quad\Rightarrow\quad \lambda = 2\rho V^2 = \frac{V^2}{D}.
\tag{27.18}
$$

**Gap equation.** $\int\mathrm{d}x/\sqrt{x^2 + 4V^2} = \ln(x + \sqrt{x^2+4V^2})$. Upper limit: $\ln(2V^2/\lambda)$. Lower limit ($x\approx -D$): $\ln(\sqrt{D^2 + 4V^2} - D)\approx\ln(2V^2/D)$. Therefore

$$
1 = J_K\rho\ln\frac{D}{\lambda}\quad\Rightarrow\quad
\boxed{\lambda = D\,e^{-1/(\rho J_K)}\equiv T_K}
\tag{27.19}
$$

The renormalised $f$ level sits at the Kondo temperature above the Fermi energy: the Kondo resonance. Combining with Eq. (27.18):

$$
V^2 = \frac{T_K}{2\rho} = DT_K,
\qquad
\frac{m^*}{m} = \frac{1}{u_{k_F}^2} = \frac{V^2 + \lambda^2}{\lambda^2}\simeq\frac{V^2}{T_K^2} = \frac{1}{2\rho T_K} = \frac{D}{T_K}.
\tag{27.20}
$$

(The conduction weight at $\varepsilon_F^*$: $u^2 = \tfrac12[1 - (a - b)/(a + b)] = b/(a+b) = \lambda^2/(V^2 + \lambda^2)$.) The assumptions $\lambda\ll V\ll D$ hold because $V = \sqrt{DT_K}$ is the geometric mean of $T_K$ and $D$.

Equations (27.19)–(27.20) are the central mean-field results: an exponentially small coherence scale, a hybridisation gap $2V = 2\sqrt{DT_K}$ much larger than $T_K$, and a mass enhancement $D/T_K$. The density of states at the Fermi level is enhanced by the same factor, $\rho^* = \rho/u^2$.

!!! warning "Common mistake"
    At finite temperature the mean-field $V$ vanishes at a sharp $T\sim T_K$; this is an artefact. In reality the hybridisation crosses over smoothly and the coherence temperature $T^*$ of the lattice can differ from the single-ion $T_K$. Mean-field theory also cannot produce magnetism (it is the large-$N$ saddle point, where RKKY is a $1/N$ effect), so it describes only the Kondo side of the Doniach diagram.

### 27.5.5 What the lab finds

The lab solves Eqs. (27.16) on a $240\times240$ square-lattice grid at $T = 0.004t$, $n_c = 0.8$, with continuation in $J_K$:

```text
J_K=4.00t: V=1.6046, lam-mu=+0.6033, m*/m=  8.07, lower-band filling=0.8998, direct gap 2V=3.2091
J_K=3.00t: V=1.1160, lam-mu=+0.3208, m*/m= 13.11, lower-band filling=0.8998, direct gap 2V=2.2320
J_K=2.00t: V=0.6175, lam-mu=+0.1076, m*/m= 34.19, lower-band filling=0.8994, direct gap 2V=1.2349
J_K=1.80t: V=0.5182, lam-mu=+0.0772, m*/m= 46.54, lower-band filling=0.8981, direct gap 2V=1.0364
fit ln V^2 = a + b/J_K: b = -7.359 t, R^2 = 0.99621
bare DOS per spin at mu0=-0.425: rho0 = 0.1458/t (flat-band estimate of the slope: -1/rho0 = -6.857 t)
J_K=1.80t: V^2 = 0.2685 vs (lam-mu)/(2 rho0) = 0.2646;  m*/m = 46.54 vs 1/(2 rho0 (lam-mu)) = 44.42
```

Every flat-band prediction is confirmed: $\ln V^2$ is linear in $1/J_K$ with slope $-7.36t$, close to $-1/\rho_0 = -6.86t$ (Eq. (27.19) with $V^2\propto T_K$); at the smallest coupling $V^2 = 0.2685$ versus $(\lambda - \mu)/(2\rho_0) = 0.2646$ and $m^*/m = 46.5$ versus $1/(2\rho_0(\lambda-\mu)) = 44.4$; and the lower band holds $(1 + n_c)/2 = 0.9$ states per spin (large Fermi surface). At $n_c = 1$ the lower band is completely full and the system is a **Kondo insulator** (indirect gap $0.3503t$ at $J_K = 2.3t$, direct gap $1.7104t$).

![Kondo-lattice slave-boson mean field. Left: hybridised bands at J_K = 2.3t, n_c = 0.8 along Gamma-X-M-Gamma, with the bare band (dashed) and the renormalised f level lambda (green). Middle: V and m*/m versus J_K. Right: ln V^2 versus t/J_K, a straight line (Kondo essential singularity).](../figures/ch27/kondo_lattice_mf.png)

## 27.6 Heavy masses, Kadowaki-Woods and quantum criticality

### 27.6.1 Specific heat and $A$ coefficient

The heavy Fermi liquid has $\gamma = \tfrac{\pi^2}{3}\cdot 2\rho^*$ per site, with $\rho^*\sim 1/T_K$, so $\gamma\propto 1/T_K$. The $T^2$ coefficient of the resistivity, from quasiparticle-quasiparticle scattering with rate $\sim T^2/T_K$ and a heavy mass, scales as $A\propto 1/T_K^2$. Hence

$$
\frac{A}{\gamma^2}\approx\text{const},
\tag{27.21}
$$

the **Kadowaki-Woods relation** (K. Kadowaki and S. B. Woods, *Solid State Commun.* **58**, 507 (1986)): for many heavy-fermion compounds $A/\gamma^2\approx 1.0\times10^{-5}\ \mu\Omega\,\mathrm{cm}\,(\mathrm{mol\,K/mJ})^2$. Deviations are understood in terms of the ground-state degeneracy of the $f$ multiplet and carrier density; compounds with larger degeneracy (e.g. many Yb systems) lie below the line.

### 27.6.2 Two scenarios for the heavy-fermion quantum critical point

Tuning by pressure, field or doping, many heavy-fermion compounds can be driven through the Doniach transition at $T = 0$. Near this quantum critical point (QCP) the metal is non-Fermi-liquid: $\rho\propto T^n$ with $n<2$ (often $n\approx 1$) and $C/T\propto\ln(T_0/T)$ (G. R. Stewart, *Rev. Mod. Phys.* **73**, 797 (2001); H. v. Löhneysen, A. Rosch, M. Vojta and P. Wölfle, *Rev. Mod. Phys.* **79**, 1015 (2007)).

**(a) Spin-density-wave (Hertz-Millis-Moriya) QCP.** The heavy quasiparticles survive through the transition; only the magnetic order parameter $\phi_\mathbf{Q}$ becomes critical. Integrating out fermions gives the action (J. A. Hertz, *Phys. Rev. B* **14**, 1165 (1976); A. J. Millis, *Phys. Rev. B* **48**, 7183 (1993))

$$
S[\phi] = \sum_{\mathbf{q}, \omega_n}\left(r + q^2 + \frac{\vert\omega_n\vert}{\Gamma}\right)\vert\phi_{\mathbf{q}\omega_n}\vert^2 + u\int\phi^4,
\tag{27.22}
$$

with Landau damping $\vert\omega\vert$ (dynamical exponent $z = 2$ for an antiferromagnet). The effective dimension $d + z\ge 4$ for $d = 2, 3$, so the theory is at or above its upper critical dimension and mean-field-like. Predictions for a 3D antiferromagnetic SDW QCP: $\rho - \rho_0\propto T^{3/2}$, $\gamma = \gamma_0 - a\sqrt{T}$; in 2D, $\gamma\propto\ln(1/T)$ and $\rho - \rho_0\propto T$. The Fermi surface changes only by the folding of the magnetic order: small (reconstructed) on the magnetic side, large on the paramagnetic side, but the change is continuous at the QCP.

**(b) Kondo-breakdown (local) QCP.** The Kondo screening itself collapses at the QCP: the heavy quasiparticle weight $Z\to 0$ on the whole Fermi surface, the energy scale $T^*$ (or $E_{\rm loc}^*$) vanishes, and the Fermi surface jumps from large to small. In local quantum criticality (Q. Si, S. Rabello, K. Ingersent and J. L. Smith, *Nature* **413**, 804 (2001)) the local spin susceptibility becomes critical with $\omega/T$ scaling and an anomalous exponent; in the FL$^*$ scenario (Senthil, Sachdev and Vojta 2003) the small-Fermi-surface side is a fractionalised paramagnet. P. Coleman, C. Pépin, Q. Si and R. Ramazashvili, *J. Phys.: Condens. Matter* **13**, R723 (2001) gave a widely read overview ("How do Fermi liquids get heavy and die?").

### 27.6.3 The materials

**YbRh$_2$Si$_2$.** A tetragonal Yb compound that orders antiferromagnetically at $T_N\approx 70$ mK; a small magnetic field (about 0.06 T in the basal plane) suppresses the order. Near the field-tuned QCP the resistivity is linear in $T$ over a wide range and $C/T$ grows logarithmically (J. Custers *et al.*, *Nature* **424**, 524 (2003)), and the Hall coefficient crossover that sharpens as $T\to0$ (Paschen *et al.* 2004) is interpreted as a Fermi-volume change — evidence for Kondo breakdown.

**CeCu$_{6-x}$Au$_x$.** Gold doping expands the lattice and drives CeCu$_6$ (heavy paramagnet) into an antiferromagnet at $x_c\approx 0.1$. Inelastic neutron scattering at $x_c$ (A. Schröder *et al.*, *Nature* **407**, 351 (2000)) found $\omega/T$ scaling of the dynamical susceptibility with an anomalous exponent over the whole Brillouin zone, not just near the ordering vector — a signature of local criticality incompatible with the Hertz-Millis picture.

**CeCoIn$_5$.** A heavy-fermion superconductor with $T_c = 2.3$ K (C. Petrovic *et al.*, *J. Phys.: Condens. Matter* **13**, L337 (2001)), the highest among Ce-based compounds at ambient pressure, with a $d_{x^2-y^2}$-like gap. Its normal state is non-Fermi-liquid at zero field, and a field-tuned QCP near the upper critical field has been discussed. The CeMIn$_5$ family ($M$ = Co, Rh, Ir) is the cleanest place to watch magnetism, superconductivity and Kondo coherence compete as a function of pressure and composition.

!!! example "Kagome check"
    Kagome metals with flat bands near $E_F$ are sometimes described as "$d$-electron heavy fermions". The analogy is precise only if (i) a set of localised, nearly dispersionless states (the compact localised states of the flat band) coexists with dispersive bands and (ii) they are coupled by a hybridisation that can be turned on by correlations. Section 27.8 discusses when this holds.

## 27.7 Heavy-fermion superconductivity

Superconductivity in heavy-fermion compounds (CeCu$_2$Si$_2$, UPt$_3$, UBe$_{13}$, CeCoIn$_5$, CeRhIn$_5$ under pressure, and the spin-triplet candidate UTe$_2$) shares three features:

1. **The heavy quasiparticles pair.** The specific-heat jump $\Delta C/\gamma T_c$ is of order one with the heavy $\gamma$, so the condensate is made of heavy electrons; the gap $\Delta\sim T_c\sim 1$ K is tiny on electronic scales but comparable to $T^*/10$.
2. **Unconventional order parameters.** Large on-site repulsion $U_f$ suppresses $s$-wave pairing; power laws in thermodynamics and NMR, and phase-sensitive and quasiparticle-interference experiments in CeCoIn$_5$, point to nodal $d$-wave or (in uranium compounds) odd-parity states. UPt$_3$ has multiple superconducting phases.
3. **Proximity to magnetic QCPs.** Superconducting domes often surround the pressure where antiferromagnetism vanishes (CeRhIn$_5$, CePd$_2$Si$_2$, CeIn$_3$), pointing to spin-fluctuation-mediated pairing ([Chapter 20](ch20-unconventional-sc.md)).

In the mean-field language of Section 27.5 one can add a pairing channel of the $f$ fermions: decoupling Eq. (27.10) also allows $\langle f^\dagger_\uparrow f^\dagger_\downarrow\rangle$-type amplitudes, and composite pairing involving $c$ and $f$ has been proposed. A simple and robust estimate is $T_c\sim T^*\exp(-1/\lambda_{\rm sf})$ with a spin-fluctuation coupling $\lambda_{\rm sf}$ that grows near the QCP — i.e. heavy-fermion superconductors are "high-$T_c$" relative to their own Fermi energy.

## 27.8 Kondo insulators and flat-band analogues

### 27.8.1 Kondo insulators

At $n_c = 1$ (one conduction electron plus one $f$ electron per cell) the large Fermi surface encloses exactly one band per spin: the lower hybridised band is full and the system is an insulator with an indirect gap $\sim T_K$-scale and a direct gap $2V\sim 2\sqrt{DT_K}$ (lab: $0.3503t$ and $1.7104t$). Examples: SmB$_6$, YbB$_{12}$, Ce$_3$Bi$_4$Pt$_3$. The gaps are small (meV to tens of meV) and open on cooling, as the coherence develops.

**Topological Kondo insulators.** Because $f$ and $d$ orbitals have opposite parity, a $\mathbf{k}$-odd hybridisation $V(\mathbf{k})$ can invert bands at time-reversal invariant momenta and produce a strong topological insulator (M. Dzero, K. Sun, V. Galitski and P. Coleman, *Phys. Rev. Lett.* **104**, 106408 (2010)). SmB$_6$ became the prime candidate: its resistivity saturates at low $T$ because of robust surface conduction (D. J. Kim, J. Xia and Z. Fisk, *Nat. Mater.* **13**, 466 (2014)). Caution is needed: (i) Sm is mixed-valent (between Sm$^{2+}$ and Sm$^{3+}$), so the Kondo-lattice description with $n_f = 1$ is only qualitative; (ii) ARPES studies of the surface states have been interpreted both as topological and as trivial (polar or Rashba-split) states; (iii) quantum oscillations reported in the insulating bulk (B. S. Tan *et al.*, *Science* **349**, 287 (2015)) have been attributed by other groups to surface layers or inclusions. Treat SmB$_6$ as an unresolved case.

### 27.8.2 Twisted bilayer graphene as a topological heavy-fermion problem

Near the magic angle the flat bands of twisted bilayer graphene ([Chapter 30](ch30-moire-flat-bands.md)) cannot be described by exponentially localised Wannier functions because of their fragile topology. Z.-D. Song and B. A. Bernevig (*Phys. Rev. Lett.* **129**, 047601 (2022)) showed that they can be written as a hybridisation of two species: strongly localised "$f$" orbitals centred on the AA regions, carrying most of the flat-band weight away from $\Gamma_M$, and itinerant, topological "$c$" electrons (Dirac-like) near $\Gamma_M$. The model has the PAM form, Eq. (27.1), with a large on-site $U$ on the $f$ orbitals and a $\mathbf{k}$-dependent hybridisation. Many correlated phenomena of magic-angle graphene (local-moment Curie behaviour, the cascade of transitions, heavy-fermion-like resistivity) can then be organised in Kondo-lattice language. The analogy is quantitative only within this specific construction; Kondo screening versus symmetry breaking in TBG is an active question.

### 27.8.3 Kagome flat bands

The nearest-neighbour kagome flat band is built from compact localised states on hexagons, with destructive interference that cancels hopping out of the hexagon ([Chapter 2](ch02-lattices-test-beds.md)). In a real material with several orbitals the flat band coexists and hybridises with dispersive bands. This is formally a PAM in which the "$f$" orbitals are the compact localised states — not atomic orbitals, so their "Hubbard $U$" is the interaction projected onto these extended states and is substantially smaller than the atomic $U$. Heavy-fermion-like transport and strange-metal behaviour have been reported in a kagome metal with a flat band near $E_F$ (L. Ye *et al.*, *Nature Physics* (2024), on Ni$_3$In). Caveats, as in [Chapter 25](ch25-mott-physics.md): the compact localised states overlap (they are not orthogonal on neighbouring hexagons), further-neighbour hopping disperses the flat band, and the projected interaction must be computed, not assumed. Whether a genuine Kondo-like coherence scale and a large Fermi surface emerge is a research question (see the project).

## 27.9 Worked examples

### Worked example 1: Schrieffer-Wolff numbers for a Ce compound

With $V = 0.2$ eV, $\varepsilon_f - \mu = -2$ eV, $U_f = 6$ eV: $J_K = 2(0.04)[1/2 + 1/4] = 0.06$ eV. For a conduction band with $\rho = 0.5$ eV$^{-1}$ per spin and $D = 1$ eV: $\rho J_K = 0.03$ and $T_K = De^{-1/0.03}\approx 3\times10^{-15}$ eV — no Kondo effect at all. With $V = 0.4$ eV: $J_K = 0.24$ eV, $\rho J_K = 0.12$, $T_K = e^{-8.3}$ eV $\approx 2.4\times10^{-4}$ eV $\approx 3$ K. The extreme sensitivity to $V$ is why pressure is such an effective tuning parameter.

### Worked example 2: Mass enhancement from the mean field

For $D = 1$ eV and $T_K = 10$ K $= 0.86$ meV, Eq. (27.20) gives $m^*/m = D/T_K\approx 1.2\times10^3$, $V = \sqrt{DT_K}\approx 29$ meV and a direct gap $2V\approx 59$ meV. These are the right orders of magnitude for Ce and Yb heavy fermions; optical conductivity indeed shows a "hybridisation gap" feature at tens of meV.

### Worked example 3: The Doniach point

With $T_K = De^{-1/x}$ and $T_{\rm RKKY} = 0.2\,D\,x^2$ (prefactor chosen for illustration), solve $e^{-1/x} = 0.2x^2$. Try $x = 0.2$: $e^{-5} = 0.0067$, $0.2\times0.04 = 0.008$ (RKKY wins). $x = 0.22$: $e^{-4.55} = 0.0106$, $0.0097$ (Kondo wins). So $x_c\approx 0.21$. The answer depends logarithmically on the prefactor, which is why real Doniach points are found at $\rho J_K\sim 0.1$–$0.3$ across many systems.

## Lab 27 — Kondo-lattice mean field and the two-impurity competition

Run from the repository root:

```bash
python3 code/labs/ch27_heavy_fermions.py
```

It runs in about 5–10 s on one core and prints 12 `check passed` lines.

**(a) Slave-boson mean field.** The functions `bands`, `equations` and `solve_kl` implement Eqs. (27.14) and (27.16) on a $240\times240$ grid at $T = 0.004t$. `fsolve` finds $(V, \lambda, \mu)$ with residuals below $10^{-12}$; the solution at one $J_K$ seeds the next (continuation), which avoids spurious solutions. `observables` returns the Fermi-surface-averaged conduction weight $\langle u^2\rangle_{\rm FS}$ (weights $-\partial f/\partial E$), the lower-band filling and the direct and indirect gaps. Checks: residuals, lower-band filling $=(1+n_c)/2$ (large Fermi surface), direct gap $= 2V$, monotonic $V$ and $m^*/m$, linear $\ln V^2$ versus $1/J_K$ ($R^2 = 0.996$), the flat-band relations Eq. (27.20) within 10 % at the smallest $J_K$, and a Kondo insulator at $n_c = 1$.

**(b) Two-impurity Anderson cluster.** The 8-orbital, 8-electron problem ($4900$ states at $S_z = 0$) is built with `fock.hubbard_hamiltonian` using an orbital-dependent $U$ vector ($U_f$ on the two $f$ orbitals, 0 on the ring) and on-site energies $-U_f/2$. `SdotS` evaluates $\langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle = \langle S^z_iS^z_j\rangle + \langle S^+_iS^-_j\rangle$ by four successive `fock.apply_c` operations. Checks: RKKY singlet for $r=1$ at small $J_K$, triplet for $r = 2$, Kondo screening at large $J_K$, and $V^4$ scaling of the RKKY splitting (ratio $16.38$ for $V$: $0.15\to0.3$).

![Two-impurity Anderson cluster on a periodic 6-site ring (U_f = 6t). Solid: inter-impurity spin correlation; dashed: correlation of impurity 1 with its conduction site. Circles: impurities on neighbouring sites (AF RKKY); squares: next-nearest sites (FM RKKY). Horizontal lines: singlet (-3/4) and triplet (+1/4) values.](../figures/ch27/two_impurity_rkky_kondo.png)

**Try this.**

1. Set `nc = 0.5` and repeat part (a). Does the ratio $V^2/(\lambda - \mu)$ still match $1/(2\rho_0)$ with the new $\rho_0$? Plot the heavy Fermi surface and compare its shape with the bare one.
2. Replace the square lattice by the kagome lattice (use `lattices.kagome().hk` for the conduction electrons, one $f$ orbital per kagome site) and put the bare chemical potential near the flat band. Mean-field theory now hybridises a flat band with $f$ levels: how does $m^*/m$ depend on whether $\mu_0$ lies at the van Hove filling or in the flat band?
3. In part (b) use antiperiodic boundary conditions (change the sign of the $5\to0$ bond). The ring then has a degenerate level at $E_F$ and the Kondo correlation appears already at small $J_K$: explain why, in terms of the absence of a finite-size gap.

## Quiz

**Q1 (single answer).** At the particle-hole symmetric point of the Anderson model, the Schrieffer-Wolff Kondo coupling (with $\mathbf{s} = \tfrac12c^\dagger\boldsymbol\sigma c$) is:

- **A.** $V^2/U_f$
- **B.** $4V^2/U_f$
- **C.** $8V^2/U_f$
- **D.** $2V^2/U_f$

??? success "Answer and line-by-line reasoning"
    **C.**

    1. $J_K = 2V^2[1/(\mu - \varepsilon_f) + 1/(\varepsilon_f + U_f - \mu)]$.
    2. Symmetric point: both denominators equal $U_f/2$.
    3. $J_K = 2V^2\cdot 4/U_f = 8V^2/U_f$.

**Q2 (multiple answers).** In the Doniach picture:

- **A.** $T_K$ depends on $\rho J_K$ through an essential singularity.
- **B.** $T_{\rm RKKY}\propto\rho J_K^2$.
- **C.** Magnetic order wins at small $\rho J_K$.
- **D.** The heavy Fermi liquid wins at small $\rho J_K$.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: $T_K = De^{-1/(\rho J_K)}$.
    2. B: second-order perturbation, Eq. (27.5).
    3. C: for small $x$, $e^{-1/x}\ll x^2$.
    4. D is the opposite of C.

**Q3 (single answer).** Two impurity spins sit on nearest-neighbour sites of a half-filled bipartite lattice and couple weakly to it. The RKKY interaction between them is:

- **A.** Ferromagnetic
- **B.** Antiferromagnetic
- **C.** Zero
- **D.** Of random sign

??? success "Answer and line-by-line reasoning"
    **B.**

    1. At half filling on a bipartite lattice, the static spin susceptibility $\chi_s(\mathbf{R})$ is positive for $\mathbf{R}$ connecting the same sublattice and negative between sublattices (particle-hole symmetry).
    2. $J_{\rm RKKY} = -J_K^2\chi_s(\mathbf{R})$ is therefore positive (AF) between nearest neighbours.
    3. The lab confirms: $\langle\mathbf{S}_1\cdot\mathbf{S}_2\rangle\to -3/4$ for $r=1$ and $+1/4$ for $r=2$.

**Q4 (single answer).** In the slave-boson mean field at $T=0$ with a flat band, the renormalised $f$ level $\lambda$ (measured from $\mu$) equals:

- **A.** $V^2/D$, which is $T_K$
- **B.** $J_K$
- **C.** $\varepsilon_f$
- **D.** $0$

??? success "Answer and line-by-line reasoning"
    **A.**

    1. The constraint gives $\lambda = 2\rho V^2 = V^2/D$ (Eq. (27.18)).
    2. The gap equation gives $\lambda = De^{-1/(\rho J_K)} = T_K$ (Eq. (27.19)).
    3. The Kondo resonance sits at $T_K$ above $E_F$; there is no bare $\varepsilon_f$ in the KLM (C).

**Q5 (multiple answers).** Which statements about the large Fermi surface are correct?

- **A.** It counts $n_c + 1$ electrons per cell (mod 2) in the paramagnetic heavy Fermi liquid.
- **B.** Oshikawa's argument requires it in a Fermi liquid without symmetry breaking or topological order.
- **C.** A small paramagnetic Fermi surface is impossible in any phase.
- **D.** At $n_c = 1$ a large Fermi surface means a full band: a Kondo insulator.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: Luttinger counting with the $f$ electrons.
    2. B: flux-threading argument.
    3. C is false: FL$^*$ (fractionalised Fermi liquid) has a small paramagnetic Fermi surface with topological order.
    4. D: $(n_c + 1)/2 = 1$ per spin fills the lower band.

**Q6 (single answer).** The Kadowaki-Woods ratio $A/\gamma^2$ is approximately universal because:

- **A.** $A\propto 1/T_K$ and $\gamma\propto 1/T_K^2$.
- **B.** $A\propto 1/T_K^2$ and $\gamma\propto 1/T_K$.
- **C.** Both are independent of $T_K$.
- **D.** It follows from the Wiedemann-Franz law.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\gamma\propto\rho^*\propto 1/T_K$.
    2. $A$ scales as the square of the inverse coherence scale, since the scattering rate is $\sim T^2/T_K$ and the effective mass $\propto 1/T_K$: $A\propto 1/T_K^2$.
    3. Hence $A/\gamma^2$ is independent of $T_K$.

**Q7 (single answer).** Which observation most directly distinguishes a Kondo-breakdown QCP from a Hertz-Millis SDW QCP?

- **A.** Linear-in-$T$ resistivity
- **B.** A jump in the Fermi-surface volume (e.g. a Hall-coefficient jump as $T\to0$)
- **C.** A superconducting dome
- **D.** A large $\gamma$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. In the SDW scenario the heavy quasiparticles survive; the Fermi surface reconstructs continuously.
    2. In Kondo breakdown the $f$ electrons drop out of the Fermi volume: large → small, discontinuously at $T=0$.
    3. A, C and D occur in both scenarios.

**Q8 (multiple answers).** About the slave-boson mean-field theory of the Kondo lattice:

- **A.** The direct hybridisation gap is $2V$.
- **B.** $m^*/m = D/T_K$ for a flat band.
- **C.** It describes the antiferromagnetic phase of the Doniach diagram.
- **D.** Its finite-$T$ transition where $V\to0$ is an artefact.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: minimum of $R_\mathbf{k}$ at $\varepsilon_\mathbf{k} = \lambda$.
    2. B: Eq. (27.20).
    3. C is false: RKKY is a $1/N$ effect absent at the large-$N$ saddle point.
    4. D: the hybridisation crosses over smoothly in reality.

**Q9 (single answer).** In the topological heavy-fermion description of magic-angle twisted bilayer graphene, the "$f$" electrons are:

- **A.** Carbon $2p_z$ orbitals with large atomic $U$.
- **B.** Localised orbitals centred on AA regions carrying most of the flat-band weight away from $\Gamma_M$.
- **C.** Itinerant Dirac electrons.
- **D.** Phonons.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Song and Bernevig construct localised moiré-scale orbitals at AA sites.
    2. The itinerant topological "$c$" electrons are near $\Gamma_M$ (C describes them).
    3. The interaction on the $f$ orbitals is the projected Coulomb interaction (meV scale), not atomic $U$ (A).

**Q10 (multiple answers).** Which statements about SmB$_6$ are appropriately cautious?

- **A.** It is a Kondo insulator whose low-$T$ resistivity plateau comes from surface conduction.
- **B.** Its topological character is settled beyond doubt.
- **C.** Sm is mixed-valent, so an $n_f = 1$ Kondo lattice model is only qualitative.
- **D.** Bulk quantum oscillations in the insulating state have alternative explanations.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: robust surface conduction is well established.
    2. B: the topological interpretation of the surface states is debated.
    3. C: Sm valence between 2+ and 3+.
    4. D: attributed by some groups to surface layers or inclusions.

**Q11 (single answer).** In the lab's two-impurity cluster the crossover from RKKY singlet to Kondo screening for $r=1$ happens near $J_K\approx 2t$. What sets this scale?

- **A.** $U_f$
- **B.** The finite-size gap ($2t$) of the 6-site ring at the Fermi level
- **C.** The RKKY coupling at $J_K = 0$
- **D.** The temperature

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Kondo screening needs low-energy conduction states; the closed-shell ring has none below $2t$.
    2. Screening therefore requires a Kondo energy comparable to the gap; with antiperiodic boundary conditions (Try this, item 3) the gap disappears and Kondo correlations appear at much smaller $J_K$.
    3. The calculation is at $T = 0$ (D wrong); $U_f$ enters only through $J_K$.

## Practice problems

### Problem 27.1 — Schrieffer-Wolff by counting virtual processes  (difficulty: ★★☆)

For one site with $f^1$ ground state, show that the processes $f^1\to f^0\to f^1$ and $f^1\to f^2\to f^1$ generate $J_K\mathbf{S}\cdot\mathbf{s}$ with $J_K$ of Eq. (27.2), by computing the energy shift of the local singlet and triplet formed by the $f$ spin and a conduction electron at the impurity site, in second order in $V$.

??? success "Solution (line by line)"
    **Step 1.** Consider the $f$ electron and one conduction electron in the local orbital $c_0$. States with $n_f = 1$, $n_{c0} = 1$: singlet and triplet.

    **Step 2.** Virtual state $f^2c^0$ (energy cost $E_2 = \varepsilon_f + U_f - \mu$): reachable only from the singlet (two electrons in the same $f$ orbital must be a singlet). Matrix element: $\langle f^2\vert V(f^\dagger c)\vert S\rangle = \sqrt2 V$. Shift: $-2V^2/E_2$.

    **Step 3.** Virtual state $f^0c^2$ (cost $E_0 = \mu - \varepsilon_f$): also only from the singlet, matrix element $\sqrt2V$. Shift $-2V^2/E_0$.

    **Step 4.** Triplet: no shift (Pauli). Singlet-triplet splitting: $E_T - E_S = 2V^2(1/E_0 + 1/E_2)$.

    **Step 5.** For $J_K\mathbf{S}\cdot\mathbf{s}$ with spin-1/2's: $E_T - E_S = J_K(1/4 + 3/4) = J_K$.

    $$
    \boxed{J_K = 2V^2\left(\frac{1}{\mu - \varepsilon_f} + \frac{1}{\varepsilon_f + U_f - \mu}\right)}
    $$

    **Check.** At the symmetric point $J_K = 8V^2/U_f>0$: antiferromagnetic, as Kondo screening requires.

### Problem 27.2 — Eq. (27.10) from the completeness relation  (difficulty: ★★☆)

Prove $\sum_a\sigma^a_{\alpha\beta}\sigma^a_{\gamma\delta} = 2\delta_{\alpha\delta}\delta_{\beta\gamma} - \delta_{\alpha\beta}\delta_{\gamma\delta}$ and use it to derive Eq. (27.10) step by step.

??? success "Solution (line by line)"
    **Step 1.** The matrices $\{1, \sigma^x, \sigma^y, \sigma^z\}$ form a basis of $2\times2$ matrices, orthogonal in $\tfrac12\mathrm{Tr}(A^\dagger B)$. Completeness: $\tfrac12[\delta_{\alpha\beta}\delta_{\gamma\delta} + \sum_a\sigma^a_{\alpha\beta}\sigma^a_{\gamma\delta}] = \delta_{\alpha\delta}\delta_{\beta\gamma}$.

    **Step 2.** Rearranged: $\sum_a\sigma^a_{\alpha\beta}\sigma^a_{\gamma\delta} = 2\delta_{\alpha\delta}\delta_{\beta\gamma} - \delta_{\alpha\beta}\delta_{\gamma\delta}$.

    **Step 3.** $\mathbf{S}\cdot\mathbf{s} = \tfrac14\sum f^\dagger_\alpha f_\beta c^\dagger_\gamma c_\delta(2\delta_{\alpha\delta}\delta_{\beta\gamma} - \delta_{\alpha\beta}\delta_{\gamma\delta}) = \tfrac12\sum_{\alpha\beta}f^\dagger_\alpha f_\beta c^\dagger_\beta c_\alpha - \tfrac14 n^fn^c$.

    **Step 4.** $c^\dagger_\beta c_\alpha = \delta_{\alpha\beta} - c_\alpha c^\dagger_\beta$, so $f^\dagger_\alpha f_\beta c^\dagger_\beta c_\alpha = \delta_{\alpha\beta}f^\dagger_\alpha f_\beta - f^\dagger_\alpha f_\beta c_\alpha c^\dagger_\beta$.

    **Step 5.** $f_\beta c_\alpha = -c_\alpha f_\beta$ and then $f_\beta c^\dagger_\beta$ stays: $-f^\dagger_\alpha f_\beta c_\alpha c^\dagger_\beta = +f^\dagger_\alpha c_\alpha f_\beta c^\dagger_\beta = -f^\dagger_\alpha c_\alpha c^\dagger_\beta f_\beta$.

    **Step 6.** Sum: $\sum_{\alpha\beta}f^\dagger_\alpha f_\beta c^\dagger_\beta c_\alpha = n^f - \big(\sum_\alpha f^\dagger_\alpha c_\alpha\big)\big(\sum_\beta c^\dagger_\beta f_\beta\big)$.

    $$
    \boxed{\mathbf{S}\cdot\mathbf{s} = -\tfrac12 B^\dagger B + \tfrac12n^f - \tfrac14n^fn^c,\qquad B = \textstyle\sum_\beta c^\dagger_\beta f_\beta}
    $$

    **Check.** For $n^f = n^c = 1$ the singlet has $B^\dagger B = 2$ (Problem 27.3), giving $-1 + 1/2 - 1/4 = -3/4$ ✓; a triplet has $B^\dagger B = 0$, giving $+1/4$ ✓.

### Problem 27.3 — $B^\dagger B$ on singlet and triplet  (difficulty: ★☆☆)

Show that $B^\dagger B\vert S\rangle = 2\vert S\rangle$ and $B^\dagger B\vert T\rangle = 0$ for the local singlet/triplet of one $f$ and one $c$ electron.

??? success "Solution (line by line)"
    **Step 1.** $B = \sum_\beta c^\dagger_\beta f_\beta$ moves the $f$ electron into the $c$ orbital. Acting on $\vert T_{+}\rangle = f^\dagger_\uparrow c^\dagger_\uparrow\vert0\rangle$: $c^\dagger_\uparrow f_\uparrow f^\dagger_\uparrow c^\dagger_\uparrow\vert0\rangle$ has $c^\dagger_\uparrow c^\dagger_\uparrow = 0$; the $\downarrow$ term needs an $f_\downarrow$ electron: 0. So $B\vert T_+\rangle = 0$; by SU(2) symmetry ($B$ is a spin singlet operator) $B\vert T_m\rangle = 0$ for all $m$.

    **Step 2.** $\vert S\rangle = \tfrac{1}{\sqrt2}(f^\dagger_\uparrow c^\dagger_\downarrow - f^\dagger_\downarrow c^\dagger_\uparrow)\vert0\rangle$. $B\vert S\rangle = \tfrac{1}{\sqrt2}(c^\dagger_\uparrow c^\dagger_\downarrow - c^\dagger_\downarrow c^\dagger_\uparrow)\vert0\rangle = \sqrt2\,c^\dagger_\uparrow c^\dagger_\downarrow\vert0\rangle$.

    **Step 3.** $B^\dagger = \sum f^\dagger_\beta c_\beta$ acting on $c^\dagger_\uparrow c^\dagger_\downarrow\vert0\rangle$ gives $f^\dagger_\uparrow c^\dagger_\downarrow\vert0\rangle - f^\dagger_\downarrow c^\dagger_\uparrow\vert0\rangle = \sqrt2\vert S\rangle$.

    $$
    \boxed{B^\dagger B\vert S\rangle = \sqrt2\cdot\sqrt2\vert S\rangle = 2\vert S\rangle,\qquad B^\dagger B\vert T\rangle = 0}
    $$

    **Check.** Consistent with Problem 27.2: Kondo interaction energies $-3J_K/4$ (singlet), $+J_K/4$ (triplet).

### Problem 27.4 — Hybridised bands and conduction weight  (difficulty: ★☆☆)

Diagonalise the $2\times2$ matrix of Eq. (27.13) and derive $u_\mathbf{k}^2$, $u_\mathbf{k}v_\mathbf{k}$ and Eq. (27.15).

??? success "Solution (line by line)"
    **Step 1.** Characteristic equation: $(\varepsilon - E)(\lambda - E) - V^2 = 0$, roots $E_\pm = \tfrac12(\varepsilon + \lambda\pm R)$, $R = \sqrt{(\varepsilon - \lambda)^2 + 4V^2}$.

    **Step 2.** Lower eigenvector $(u, v)$: $(\varepsilon - E_-)u + Vv = 0$, so $v/u = -(\varepsilon - E_-)/V = -(\varepsilon - \lambda + R)/(2V)$.

    **Step 3.** Normalising: $u^2 = 1/(1 + v^2/u^2)$. Using $(\varepsilon - \lambda + R)^2 + 4V^2 = 2R(R + \varepsilon - \lambda)$: $u^2 = \dfrac{4V^2}{2R(R+\varepsilon-\lambda)} = \dfrac{R - (\varepsilon - \lambda)}{2R}$.

    **Step 4.** $uv = u^2\cdot v/u = -\dfrac{R - (\varepsilon-\lambda)}{2R}\cdot\dfrac{R + \varepsilon - \lambda}{2V} = -\dfrac{4V^2}{4RV} = -\dfrac{V}{R}$.

    **Step 5.** Hellmann-Feynman: $\partial E_-/\partial\varepsilon = \langle\psi_-\vert\partial H/\partial\varepsilon\vert\psi_-\rangle = u^2$.

    $$
    \boxed{u^2 = \tfrac12\left(1 - \tfrac{\varepsilon-\lambda}{R}\right),\quad uv = -\tfrac{V}{R},\quad \frac{m^*}{m} = \frac{1}{u^2_{k_F}}}
    $$

    **Check.** $\varepsilon\ll\lambda$: $u^2\to1$ (conduction-like); $\varepsilon\gg\lambda$: $u^2\to0$ (the lower band is $f$-like there).

### Problem 27.5 — Which band edge sets $T_K$?  (difficulty: ★★☆)

Redo Section 27.5.4 for a flat band on $[-D_1, D_2]$ with $\mu = 0$ and $D_1\neq D_2$ (DOS $\rho$ per spin). Show that at $T = 0$ the mean-field $\lambda$ depends only on the occupied band edge, $\lambda = D_1e^{-1/(\rho J_K)}$, and explain why poor-man's scaling instead gives a prefactor involving both edges.

??? success "Solution (line by line)"
    **Step 1.** Constraint: the antiderivative of $v^2$ is $\tfrac12[x + \sqrt{x^2 + 4V^2}]$; it equals $V^2/\lambda$ at the Fermi crossing and $\approx V^2/D_1$ at the lower edge. So $\lambda = 2\rho V^2$, as before.

    **Step 2.** Gap equation at $T = 0$: only the occupied lower-band states enter, $1 = J_K\rho\int_{-D_1}^{V^2/\lambda}\mathrm{d}\varepsilon/R$.

    **Step 3.** Upper limit: $\ln(2V^2/\lambda)$; lower limit: $\ln(\sqrt{D_1^2 + 4V^2} - D_1)\approx\ln(2V^2/D_1)$. Difference: $\ln(D_1/\lambda)$.

    **Step 4.** Hence $1 = \rho J_K\ln(D_1/\lambda)$:

    $$
    \boxed{\lambda = D_1\,e^{-1/(\rho J_K)}}
    $$

    **Step 5.** In poor-man's scaling one integrates out both particle states near $+D_2$ and hole states near $-D_1$; reducing the two edges symmetrically to a common cutoff produces the geometric mean, $T_K\sim\sqrt{D_1D_2}\,e^{-1/(\rho J_K)}$.

    **Check.** For $D_1 = D_2$ both agree with Eq. (27.19). The lesson: the exponent $1/(\rho J_K)$ is universal at weak coupling, the prefactor is scheme-dependent. Always state which "$T_K$" you report.

### Problem 27.6 — Sign of RKKY on a half-filled bipartite lattice  (difficulty: ★★★)

Using the real-space form $\chi_s(\mathbf{R}_i - \mathbf{R}_j) = \tfrac12\sum_{nm}\psi_n(i)\psi_n(j)\psi_m(i)\psi_m(j)\,\dfrac{f(\varepsilon_n) - f(\varepsilon_m)}{\varepsilon_m - \varepsilon_n}$ (real orbitals), show that on a bipartite lattice at half filling $\chi_s$ is negative between opposite sublattices, and deduce the sign of $J_{\rm RKKY}$ for neighbours $r=1,2,3$ on the 6-site ring.

??? success "Solution (line by line)"
    **Step 1.** Bipartite symmetry: if $\psi_n$ has energy $\varepsilon_n$, then $\tilde\psi_n(i) = (-1)^i\psi_n(i)$ has energy $-\varepsilon_n$ ($(-1)^i = \pm1$ on the two sublattices).

    **Step 2.** At half filling ($\mu = 0$) only pairs with $n$ occupied ($\varepsilon_n<0$) and $m$ empty ($\varepsilon_m>0$) contribute, with positive energy factor $(1 - 0)/(\varepsilon_m - \varepsilon_n)>0$ (and the symmetric term).

    **Step 3.** Write every empty $m$ as the partner $\tilde\psi_{m'}$ of an occupied $m'$: $\psi_m(i)\psi_m(j) = (-1)^{i+j}\psi_{m'}(i)\psi_{m'}(j)$.

    **Step 4.** Then $\chi_s(i,j) = (-1)^{i+j}\cdot\tfrac12\sum_{n,m'\in{\rm occ}}\dfrac{2\,\psi_n(i)\psi_n(j)\psi_{m'}(i)\psi_{m'}(j)}{\vert\varepsilon_n\vert + \vert\varepsilon_{m'}\vert}$. Using the integral representation $1/(a+b) = \int_0^\infty e^{-(a+b)\tau}\mathrm{d}\tau$ the double sum is $\int_0^\infty[\sum_n\psi_n(i)\psi_n(j)e^{-\vert\varepsilon_n\vert\tau}]^2\mathrm{d}\tau\ge0$.

    **Step 5.** Hence $\mathrm{sign}\,\chi_s(i,j) = (-1)^{i+j}$, and $J_{\rm RKKY} = -J_K^2\chi_s$ has sign $-(-1)^{i+j}$:

    $$
    \boxed{r = 1, 3:\ J_{\rm RKKY}>0\ (\text{AF});\qquad r = 2:\ J_{\rm RKKY}<0\ (\text{FM})}
    $$

    **Check.** The lab: $r=1$ singlet ($\langle\mathbf{S}_1\cdot\mathbf{S}_2\rangle = -0.748$), $r = 2$ triplet ($+0.249$). The same sign rule holds on any bipartite lattice at half filling.

### Problem 27.7 — Estimating $\gamma$ and $A$  (difficulty: ★★☆)

A Ce compound has $T_K = 20$ K, one Ce per formula unit, a Kramers-doublet ground state. Estimate $\gamma$ using $\gamma\approx\pi^2k_B^2N_A\cdot 2\rho^*/3$ with $2\rho^* = 2/(\pi T_K)$ per Ce (Lorentzian Kondo resonance of half-width $T_K$ holding one state per spin; DOS at its centre $1/(\pi T_K)$ per spin), and the corresponding $A$ from Kadowaki-Woods.

??? success "Solution (line by line)"
    **Step 1.** $2\rho^* = 2/(\pi k_B\cdot 20\,\mathrm{K})$ per Ce per energy.

    **Step 2.** $\gamma = \tfrac{\pi^2}{3}k_B^2N_A\cdot\dfrac{2}{\pi k_B\,20\,\mathrm{K}} = \dfrac{2\pi}{3}\dfrac{R}{20\,\mathrm{K}}$ with $R = N_Ak_B = 8.314$ J mol$^{-1}$K$^{-1}$.

    **Step 3.** $\gamma = 2.094\times 8.314/20 = 0.871$ J mol$^{-1}$K$^{-2}$ $= 871$ mJ mol$^{-1}$K$^{-2}$.

    **Step 4.** $A = 1.0\times10^{-5}\times(871)^2\ \mu\Omega$ cm K$^{-2}$ $\approx 7.6\ \mu\Omega$ cm K$^{-2}$.

    $$
    \boxed{\gamma\approx 0.87\ \mathrm{J\,mol^{-1}K^{-2}},\qquad A\approx 8\ \mu\Omega\,\mathrm{cm\,K^{-2}}}
    $$

    **Check.** Order of magnitude of CeCu$_2$Si$_2$ and CeAl$_3$-type values; $\gamma\propto 1/T_K$, $A\propto 1/T_K^2$.

### Problem 27.8 — RKKY scaling in the lab cluster  (difficulty: ★★☆)

At small $V$ the singlet-triplet splitting $\Delta_{ST}$ of the two-impurity cluster ($r=1$) is the RKKY coupling. (a) Show that $\Delta_{ST}\propto V^4/U_f^2$ at leading order. (b) The lab prints $\Delta_{ST} = 2.989\times10^{-5}t$ at $V = 0.15t$ and $4.895\times10^{-4}t$ at $V = 0.3t$. Extract the size of the next correction, assuming $\Delta_{ST} = aV^4(1 + bV^2)$.

??? success "Solution (line by line)"
    **Step 1.** Schrieffer-Wolff: $J_K = 8V^2/U_f$, valid for $V\ll U_f$.

    **Step 2.** The conduction ring has a finite-size gap $2t$, so second-order perturbation theory in $J_K$ is regular: $J_{\rm RKKY} = -J_K^2\chi_s(r=1)$ with $\chi_s$ a number of order $1/t$.

    **Step 3.** For two spin-1/2's, $\Delta_{ST} = \vert J_{\rm RKKY}\vert\propto J_K^2 = 64V^4/U_f^2$.

    **Step 4.** Ratio: $4.895\times10^{-4}/2.989\times10^{-5} = 16.38 = 16\,\dfrac{1 + 0.09b}{1 + 0.0225b}$.

    **Step 5.** $16.38(1 + 0.0225b) = 16(1 + 0.09b)\Rightarrow 16.38 - 16 = (1.44 - 0.3686)b\Rightarrow b = 0.38/1.071 = 0.35\,t^{-2}$.

    $$
    \boxed{\Delta_{ST}\propto\frac{V^4}{U_f^2}\left(1 + 0.35\,\frac{V^2}{t^2} + \dots\right)}
    $$

    **Check.** At $V = 0.15t$ the correction is 0.8 %, at $0.3t$ about 3 %: leading-order RKKY is accurate there. At $V\gtrsim t$ the correction is of order one and Kondo correlations take over, as the lab shows.

## Research project — Heavy-fermion coherence from kagome flat bands: a slave-boson plus DMFT study of a flat-band Kondo lattice

!!! info "At a glance"
    **Question:** When a partially filled kagome flat band hybridises with dispersive bands and carries a projected on-site interaction, does a Kondo-like coherence scale with a large Fermi surface emerge, and how does it compare with the magnetic (RKKY-like) and charge (CDW) instabilities of the same model? **Test beds:** kagome lattice with $d$-orbital-derived flat band plus a dispersive band (minimal two-orbital model), parametrised for Ni$_3$In-, CoSn- and FeSn-like cases; 2D twisted-bilayer-graphene heavy-fermion model as a cross-check; 3D CeCoIn$_5$-like PAM as a reference. **Methods:** construction of compact-localised-state Wannier orbitals, projected interaction, slave-boson mean field (this chapter), RISB or DMFT for the PAM, RPA for competing orders. **Compute:** laptop for mean field; workstation for DMFT with an ED or NRG-type solver (~$10^2$–$10^3$ core-hours). **Target journals:** Phys. Rev. B for the model study; Phys. Rev. Lett. or npj Quantum Materials only if a sharp, testable prediction (e.g. a Fermi-volume change or a characteristic optical hybridisation gap) is connected to a real compound.

### Why it matters
"Flat bands behave like heavy fermions" is an attractive slogan for kagome metals, but a Kondo lattice needs specific ingredients: well-defined local moments, a hybridisation channel, and a coherence scale. Testing the slogan quantitatively in a controlled model, with interaction parameters taken from Wannier/cRPA calculations, would clarify when kagome flat-band compounds are genuine heavy-fermion analogues and what to measure to prove it.

### The open question
For a two-orbital kagome model (flat band from orbital A, dispersive band from orbital B, inter-orbital hybridisation $V_{AB}(\mathbf{k})$, Hubbard interaction projected onto the flat-band compact localised states): (i) is the projected problem a PAM with well-defined local moments, given that compact localised states on neighbouring hexagons overlap; (ii) what are the coherence scale $T^*$, the mass enhancement and the Fermi volume as functions of filling and interaction; (iii) does the heavy Fermi liquid survive against the ferromagnetic instability that flat bands favour? Several groups have studied flat-band Kondo-lattice ideas in kagome and moiré settings; **search arXiv carefully before starting** and define your contribution relative to that work.

### Plan, step by step
1. **Model.** Build a two-orbital kagome tight-binding model with a flat band from orbital A and a dispersive band from orbital B (use `lattices.kagome()` for each orbital and add an inter-orbital term). Checkpoint: flat band at the intended energy with residual width below 5 % of the dispersive bandwidth.
2. **Localised orbitals.** Construct orthonormal Wannier-like orbitals for the flat band (localised on hexagons) and compute their overlap structure; project the on-site Hubbard $U$ onto them to get $U_{\rm eff}$ and the inter-hexagon interactions. Checkpoint: $U_{\rm eff}/U$ well below 1 (compact states are spread over six sites).
3. **Mean field.** Generalise the lab's slave-boson solver to multiple sites per cell and a $\mathbf{k}$-dependent hybridisation. Map $V$, $\lambda - \mu$, $m^*/m$ and the Fermi volume versus filling and $U_{\rm eff}$. Checkpoint: Luttinger count of $n_c + n_f$ in the coherent phase.
4. **Competing instabilities.** On the mean-field heavy bands compute RPA spin and charge susceptibilities ([Chapter 17](ch17-rpa-instabilities.md)); estimate when ferromagnetism or a CDW preempts coherence (a Doniach-like diagram).
5. **Beyond mean field.** Treat the flat-band orbital as a correlated impurity in DMFT (ED solver with a few bath sites is enough to locate trends; [Chapter 14](ch14-dmft.md)) and compare $Z$ with the slave-boson $u^2_{k_F}$.
6. **Materials.** Fit the two-orbital model to DFT bands of one or two kagome compounds with flat bands near $E_F$ and estimate $T^*$; compare with resistivity or specific-heat data where published.

### What makes it publishable
A controlled answer to "when does a kagome flat band act like a Kondo lattice?", including: the phase diagram (coherent heavy Fermi liquid, ferromagnet, CDW) versus filling and $U_{\rm eff}$; the predicted Fermi-volume change across the coherence crossover; the optical hybridisation-gap scale $2V$ as a measurable fingerprint; and a materials-specific estimate. Figures: hybridised bands, heavy Fermi surface, $T^*$ map, susceptibility comparison, DMFT-versus-mean-field $Z$.

### Risks, controls and how to know you are wrong
- **Non-orthogonal compact states:** if the orthonormalised flat-band orbitals are too extended, the local-moment picture fails; quantify with the inverse participation ratio and report when the PAM description is unjustified.
- **Mean-field artefacts:** slave-boson theory always finds $V\neq0$ at $T = 0$; validate the coherence scale with DMFT before claiming it.
- **Control:** reproduce the square-lattice results of the lab (Eqs. (27.19)–(27.20)) with your generalised code before switching to kagome.

### Starting point in this repository
`code/labs/ch27_heavy_fermions.py`, part (a). Replace the scalar dispersion `eps` by the eigenvalues and eigenvectors of a kagome Bloch Hamiltonian, let `bands` diagonalise a $(n_c + n_f)\times(n_c + n_f)$ matrix per $\mathbf{k}$, and generalise the three saddle-point equations to sums over band indices. Part (b) can be adapted into a cluster check of the local-moment formation on a single hexagon.

## Further reading

- A. C. Hewson, *The Kondo Problem to Heavy Fermions* (Cambridge University Press, 1993).
- P. Coleman, *Introduction to Many-Body Physics* (Cambridge University Press, 2015) — chapters on the Kondo lattice and large-$N$ methods.
- S. Doniach, *Physica B+C* **91**, 231 (1977).
- N. Read and D. M. Newns, *J. Phys. C* **16**, 3273 (1983); P. Coleman, *Phys. Rev. B* **29**, 3035 (1984) — slave bosons.
- M. Oshikawa, *Phys. Rev. Lett.* **84**, 3370 (2000) — Luttinger's theorem for the Kondo lattice.
- H. v. Löhneysen, A. Rosch, M. Vojta and P. Wölfle, *Rev. Mod. Phys.* **79**, 1015 (2007) — Fermi-liquid instabilities at magnetic QCPs.
- Q. Si, S. Rabello, K. Ingersent and J. L. Smith, *Nature* **413**, 804 (2001); T. Senthil, S. Sachdev and M. Vojta, *Phys. Rev. Lett.* **90**, 216403 (2003) — Kondo breakdown.
- G. R. Stewart, *Rev. Mod. Phys.* **56**, 755 (1984) and **73**, 797 (2001).
- M. Dzero, K. Sun, V. Galitski and P. Coleman, *Phys. Rev. Lett.* **104**, 106408 (2010) — topological Kondo insulators.
- Z.-D. Song and B. A. Bernevig, *Phys. Rev. Lett.* **129**, 047601 (2022) — TBG as a topological heavy-fermion problem.
