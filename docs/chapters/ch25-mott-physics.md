# Chapter 25 — Mott insulators and the Mott transition

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch25-mott-physics/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch25-mott-physics/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Classify insulators (band, Slater, Mott-Hubbard, charge-transfer) by which excitation sets the gap, and derive the Zaanen-Sawatzky-Allen (ZSA) gaps from atomic energies.
    - Derive the two classic caricatures of the Mott transition, Hubbard's (gap opening between Hubbard bands) and Brinkman-Rice's (quasiparticle weight vanishing), and see how DMFT merges them into one phase diagram with a coexistence region.
    - Understand the finite-temperature Mott transition as a liquid-gas transition: first-order line, critical end point, Landau theory and the universality-class debate (V$_2$O$_3$ versus $\kappa$-organics).
    - Count spectral weight in a doped Mott insulator (the $2x$ rule of Eskes, Meinders and Sawatzky) and connect it to O K-edge absorption in cuprates.
    - Use Hubbard-I, a NiO-like impurity-plus-ligand cluster and small-cluster exact diagonalisation (ED) as quantitative tools, and judge kagome flat-band "Mott candidates" critically.

**Prerequisites:** Chapters [3](ch03-greens-functions.md), [6](ch06-hubbard-model.md), [9](ch09-mean-field.md), [10](ch10-exact-diagonalisation.md), [13](ch13-slave-particles.md), [14](ch14-dmft.md) · **Lab:** `code/labs/ch25_mott_physics.py` · **Test beds:** square and kagome Hubbard models, NiO, V$_2$O$_3$, 1T-TaS$_2$, $\kappa$-(BEDT-TTF)$_2X$, Ca$_2$RuO$_4$, kagome cluster magnets

Conventions: $\hbar = k_B = 1$; hopping enters as $-t\sum c^\dagger_i c_j$ with $t>0$ (so the square-lattice band is $\varepsilon_k = -2t(\cos k_x + \cos k_y)$, half-bandwidth $D = 4t$); the Hubbard interaction is $U\sum_i n_{i\uparrow}n_{i\downarrow}$. Energies of charge excitations are measured from the chemical potential $\mu$ unless stated.

## 25.1 Four ways to be an insulator

An insulator is a system whose charge excitations are gapped: the cost of adding an electron, $\mu_+ = E_0(N+1) - E_0(N)$, exceeds the gain from removing one, $\mu_- = E_0(N) - E_0(N-1)$. The **charge gap**

$$
\Delta_c = \mu_+ - \mu_- = E_0(N+1) + E_0(N-1) - 2E_0(N)
\tag{25.1}
$$

is a ground-state property, defined without reference to bands. What differs between insulators is *why* $\Delta_c>0$.

1. **Band insulator.** Non-interacting electrons fill an integer number of bands per spin; $\Delta_c$ is the single-particle gap. Example: Si, or the kagome lattice at filling $n=2/3$ per site with a gap opened by breathing distortion. The unit cell holds an even number of electrons.

2. **Slater (magnetic band) insulator.** Long-range magnetic order doubles the unit cell, the folded bands acquire a gap $\Delta \approx U m$ in Hartree-Fock ([Chapter 9](ch09-mean-field.md)), and the system becomes a band insulator of the enlarged cell. Crucially, the gap and the order disappear together at $T_N$. Weak-coupling SDW systems (Cr, some iridates near the metal-insulator boundary) are of this kind.

3. **Mott-Hubbard insulator.** An odd number of electrons per unit cell — band theory says "metal" — yet the system is insulating because moving an electron onto an already occupied site costs $U$. The gap survives above any magnetic ordering temperature; the local moments are paramagnetic but present. Examples: V$_2$O$_3$ (insulating paramagnet), the Star-of-David cluster state of 1T-TaS$_2$, $\kappa$-(BEDT-TTF)$_2$Cu$_2$(CN)$_3$.

4. **Charge-transfer insulator.** In late transition-metal oxides the lowest charge excitation moves a ligand (O $2p$) electron onto the metal: $d^n \to d^{n+1}\underline{L}$, where $\underline{L}$ denotes a ligand hole. The gap is set by the charge-transfer energy $\Delta$, not by $U$. Examples: NiO, the parent cuprates La$_2$CuO$_4$, most late-$3d$ oxides.

!!! warning "Common mistake"
    "Insulating with an antiferromagnetic ground state" does not decide between Slater and Mott. The diagnostic is what happens above $T_N$: a Mott insulator stays insulating in the paramagnetic phase (NiO: $T_N\approx 523$ K, insulating far above), a Slater insulator closes its gap with the order. A second diagnostic: in a Mott insulator, the local moment $\langle \mathbf{S}_i^2\rangle$ is large in the paramagnet, whereas a Slater paramagnet has $\langle\mathbf{S}_i^2\rangle$ close to the uncorrelated value $3/8$ per orbital.

### 25.1.1 Why band theory fails: the atomic limit

Take the half-filled Hubbard model at $t=0$. Each site holds one electron, and

$$
\begin{aligned}
E_0(N) &= 0,\\
E_0(N+1) &= U \quad(\text{one doubly occupied site}),\\
E_0(N-1) &= 0 \quad(\text{one empty site}),\\
\Delta_c &= U - 0 - 0 = U .
\end{aligned}
\tag{25.2}
$$

Switching on $t$ broadens each of the two charge excitations into a band of width $W \sim 2zt$ ($z$ = coordination). The doublon (upper Hubbard band, UHB) and the holon (lower Hubbard band, LHB) each disperse, and in the crudest estimate the gap closes when the two bands touch:

$$
\Delta_c \approx U - W, \qquad U_c \sim W .
\tag{25.3}
$$

This is the essence of Mott's argument (Mott, *Metal-Insulator Transitions*, 2nd ed., 1990). The remainder of this chapter makes it quantitative.

## 25.2 The Zaanen-Sawatzky-Allen classification

### 25.2.1 Ionic energies

Consider a transition-metal ion with $n$ $d$ electrons, surrounded by filled ligand $p$ orbitals. Ignore hybridisation for now and use the simplest interaction, $E_{\rm int}(d^m) = \tfrac{1}{2}U m(m-1)$ (all Hund and multiplet effects absorbed in an average $U$; [Chapter 26](ch26-hunds-metals.md) restores them). The configuration energies are

$$
\begin{aligned}
E(d^n) &= n\varepsilon_d + \tfrac12 U n(n-1) + n_p\varepsilon_p,\\
E(d^{n+1}) &= (n+1)\varepsilon_d + \tfrac12 U (n+1)n + n_p\varepsilon_p \quad(\text{electron from a reservoir}),\\
E(d^{n-1}) &= (n-1)\varepsilon_d + \tfrac12 U (n-1)(n-2) + n_p\varepsilon_p,\\
E(d^{n+1}\underline{L}) &= (n+1)\varepsilon_d + \tfrac12 U (n+1)n + (n_p-1)\varepsilon_p .
\end{aligned}
$$

Two energy differences control everything. The **Mott-Hubbard energy** is the cost of the $d$-$d$ charge fluctuation $d^n d^n \to d^{n-1}d^{n+1}$:

$$
\begin{aligned}
U_{dd} &= E(d^{n+1}) + E(d^{n-1}) - 2E(d^n)\\
&= \tfrac12 U\left[(n+1)n + (n-1)(n-2) - 2n(n-1)\right]\\
&= \tfrac12 U\left[n^2+n + n^2-3n+2 - 2n^2+2n\right] = U .
\end{aligned}
\tag{25.4}
$$

The **charge-transfer energy** is the cost of the $p$-$d$ fluctuation $d^n \to d^{n+1}\underline{L}$:

$$
\begin{aligned}
\Delta &= E(d^{n+1}\underline{L}) - E(d^n)\\
&= \varepsilon_d - \varepsilon_p + \tfrac12 U\left[(n+1)n - n(n-1)\right]\\
&= \varepsilon_d - \varepsilon_p + nU .
\end{aligned}
\tag{25.5}
$$

Note the $nU$: the charge-transfer energy is *not* the bare level difference. It already contains the Coulomb cost of putting the extra electron among $n$ others.

### 25.2.2 The two gaps

In the ionic limit the lowest removal and addition excitations of the solid are:

| process | Mott-Hubbard type | charge-transfer type |
|---|---|---|
| removal (photoemission) | $d^n \to d^{n-1}$ | $p^6 \to p^5$, i.e. $d^n \to d^n\underline{L}$ |
| addition (inverse photoemission) | $d^n \to d^{n+1}$ | $d^n \to d^{n+1}$ |
| ionic gap | $U$ | $\Delta$ |

The charge gap of Eq. (25.1) for the ionic solid is then the smaller of the two:

$$
\Delta_c^{\rm ionic} = \min(U, \Delta) .
\tag{25.6}
$$

To see that the charge-transfer gap is exactly $\Delta$, compute it with Eq. (25.1) where the $N-1$ state has a ligand hole and the $N+1$ state an extra $d$ electron:
$E_0(N-1) = E(d^n) - \varepsilon_p$ (a $p$ electron removed to the reservoir), $E_0(N+1) = E(d^{n+1})$, so $\Delta_c = E(d^{n+1}) - \varepsilon_p - E(d^n) = \varepsilon_d + nU - \varepsilon_p = \Delta$.

Now restore the bandwidths: the $d$-derived Hubbard bands have width $W$, the ligand band width $w$. Each edge moves by half its width:

$$
E_g \approx
\begin{cases}
U - W, & U < \Delta \quad\text{(Mott-Hubbard)},\\[2pt]
\Delta - \tfrac12(W + w), & \Delta < U \quad\text{(charge transfer)} .
\end{cases}
\tag{25.7}
$$

This is the content of the ZSA diagram (J. Zaanen, G. A. Sawatzky and J. W. Allen, *Phys. Rev. Lett.* **55**, 418 (1985)): the $(\Delta, U)$ plane is split by the line $U = \Delta$ into a Mott-Hubbard region (early transition metals, small $\Delta$ is impossible because $d$ levels lie high: Ti, V oxides) and a charge-transfer region (late transition metals: Ni, Cu oxides), and each region has a metallic corner where the relevant gap closes (for $U<W$ a $d$-band metal; for $\Delta < (W+w)/2$ a "$p$-type" metal or a negative-charge-transfer system).

!!! note "Why $\Delta$ falls across the $3d$ row"
    Moving from Ti to Cu, the nuclear charge increases and the $3d$ level drops toward O $2p$: $\varepsilon_d - \varepsilon_p$ decreases. At the same time $U$ grows slightly as the $3d$ orbitals contract. Hence early oxides are Mott-Hubbard ($\Delta > U$), late oxides charge transfer ($\Delta < U$). Very high formal valence (Cu$^{3+}$, Ni$^{3+}$, Fe$^{4+}$) can push $\Delta$ to zero or negative: the ground state then has ligand holes, $d^{n+1}\underline{L}$, as in NdNiO$_3$-type nickelates ([Chapter 28](ch28-cuprates-nickelates.md)).

### 25.2.3 Hybridisation: the cluster model

Real charge-transfer systems are strongly covalent. The minimal model that captures this is the **cluster (impurity-plus-ligand) model**: one $d$ shell, one symmetry-adapted ligand orbital per $d$ orbital, and a hopping $T$ (in the literature $T = \sqrt{3}\,(pd\sigma)$ for $e_g$ orbitals in octahedral coordination).

For a single hole (Cu$^{2+}$, $d^9$) the problem is $2\times 2$. In hole language the configurations are $|d^9\rangle$ (hole on Cu) and $|d^{10}\underline{L}\rangle$ (hole on the ligand) with energies $0$ and $\Delta$:

$$
H = \begin{pmatrix} 0 & T \\ T & \Delta \end{pmatrix},
\qquad
E_\pm = \frac{\Delta}{2} \pm \sqrt{\frac{\Delta^2}{4} + T^2}.
\tag{25.8}
$$

The ground state $E_- $ has ligand weight

$$
\vert\beta\vert^2 = \frac12\left(1 - \frac{\Delta/2}{\sqrt{\Delta^2/4 + T^2}}\right),
\tag{25.9}
$$

which for $\Delta = 3$ eV, $T = 2$ eV gives $\vert\beta\vert^2 = \tfrac12(1 - 1.5/2.5) = 0.2$: one fifth of the Cu hole is on oxygen. This is why "Cu $d^9$" in the cuprates is really $\approx 0.8\,d^9 + 0.2\,d^{10}\underline{L}$.

The **two-hole** problem (one doped hole) is where the classification bites: the doped hole goes to the ligand when $\Delta < U$ and forms the Zhang-Rice singlet in cuprates ([Chapter 28](ch28-cuprates-nickelates.md)), but sits on the metal ($d^8$) when $U<\Delta$.

### 25.2.4 NiO: the paradigm

NiO is a rock-salt antiferromagnet ($T_N\approx 523$ K) with Ni$^{2+}$ in the $d^8 = t_{2g}^6 e_g^2$ configuration, spin $S=1$. Band theory with the local density approximation gives a tiny gap (or a metal without magnetic order), while optics and photoemission/BIS give a gap of about 4 eV that persists far above $T_N$ (G. A. Sawatzky and J. W. Allen, *Phys. Rev. Lett.* **53**, 2339 (1984)). The cluster analysis of photoemission places NiO in the charge-transfer regime: $\Delta$ smaller than $U_{dd}$, with the top of the valence band of strongly mixed $d^8\underline{L}$ character. Typical parameter ranges quoted in the literature are $U_{dd}\sim 7$–$9$ eV and $\Delta\sim 4$–$6$ eV, depending on the precise definition (multiplet-averaged or lowest-multiplet).

The lab builds exactly this model for the $e_g$ shell (Section Lab 25). With two $e_g$ orbitals and Kanamori interaction (Hund's $J$; see [Chapter 26](ch26-hunds-metals.md)), the multiplet-resolved energies of the lowest states are

$$
\begin{aligned}
E(e_g^1) &= \varepsilon_d, \\
E(e_g^2,\,^3A_2) &= 2\varepsilon_d + U - 3J,\\
E(e_g^3) &= 3\varepsilon_d + 3U - 5J .
\end{aligned}
$$

Then Eq. (25.4) with multiplets reads

$$
U_{dd} = (3U - 5J) + 0 - 2(U - 3J) = U + J,
\tag{25.10}
$$

and the charge-transfer energy (ligand level $\varepsilon_p = 0$) is

$$
\Delta = E(e_g^3\underline{L}) - E(e_g^2) = \varepsilon_d + (3U-5J) - (U-3J) = \varepsilon_d + 2U - 2J .
\tag{25.11}
$$

Equation (25.10) is our first meeting with the "Janus" effect of Hund's coupling: for a half-filled $e_g$ shell, $J$ *increases* the Mott gap. In the lab this is checked exactly at $T=0$: for $U = 7$ eV, $J = 0.9$ eV the printed gaps are $3.0000$ eV at $\Delta = 3$ eV and $7.9000$ eV $= U+J$ at $\Delta = 12$ eV, i.e. $\min(\Delta, U+J)$ to machine precision.

## 25.3 Two pictures of the Mott transition

How does a paramagnetic metal become a paramagnetic Mott insulator as $U/W$ grows? Two classic answers look incompatible.

### 25.3.1 Hubbard's picture: splitting of the band

Hubbard's 1963 decoupling ("Hubbard-I"; J. Hubbard, *Proc. R. Soc. Lond. A* **276**, 238 (1963)) starts from the atom and adds hopping as a perturbation. The local Green's function of an isolated site with occupation $n$ (per site, both spins; $\langle n_{-\sigma}\rangle = n/2$ in a paramagnet) is

$$
G_{\rm at}(\omega) = \frac{1 - n/2}{\omega + \mu} + \frac{n/2}{\omega + \mu - U}.
\tag{25.12}
$$

**Derivation.** Write $c_\sigma = c_\sigma(1 - n_{-\sigma}) + c_\sigma n_{-\sigma}$. With $H_{\rm at} = U n_\uparrow n_\downarrow - \mu(n_\uparrow + n_\downarrow)$, the first piece connects $\vert 0\rangle$ and $\vert\sigma\rangle$, whose energies differ by $-\mu$; it produces a pole at $\omega = -\mu$. The second piece connects $\vert{-\sigma}\rangle$ and $\vert\uparrow\downarrow\rangle$, whose energies differ by $U-\mu$; pole at $\omega = U - \mu$. The residues are the probabilities that the opposite spin is absent ($1 - n/2$) or present ($n/2$), as the Lehmann sum of Problem 25.1 shows. The anticommutator $\{c_\sigma, c_\sigma^\dagger\} = 1$ guarantees that the residues sum to one.

Hubbard-I takes the self-energy of the atom and inserts it into the lattice:

$$
G(\mathbf{k},\omega) = \frac{1}{G_{\rm at}(\omega)^{-1} - \varepsilon_{\mathbf{k}}} .
\tag{25.13}
$$

At half filling ($n = 1$, $\mu = U/2$) the atomic function is $G_{\rm at}(\omega) = \tfrac12[1/(\omega + U/2) + 1/(\omega - U/2)] = \omega/(\omega^2 - U^2/4)$, so

$$
G(\mathbf{k},\omega) = \frac{1}{\omega - \dfrac{U^2}{4\omega} - \varepsilon_{\mathbf{k}}} = \frac{\omega}{\omega^2 - \varepsilon_{\mathbf{k}}\omega - U^2/4}.
\tag{25.14}
$$

The self-energy is $\Sigma(\omega) = U^2/(4\omega)$ (relative to the Hartree shift $U/2$), which diverges at $\omega = 0$: the hallmark of an insulator. The poles solve $\omega^2 - \varepsilon\omega - U^2/4 = 0$:

$$
\omega_\pm(\varepsilon) = \frac{\varepsilon \pm \sqrt{\varepsilon^2 + U^2}}{2},
\qquad
Z_\pm(\varepsilon) = \frac{\omega_\pm}{\omega_\pm - \omega_\mp} = \frac12\left(1 \pm \frac{\varepsilon}{\sqrt{\varepsilon^2+U^2}}\right).
\tag{25.15}
$$

Each bare state $\varepsilon_{\mathbf{k}}$ splits into a lower and an upper Hubbard state with weights $Z_\mp$ adding to one. For a band symmetric about zero the total weight of each Hubbard band is $\overline{Z_\pm} = 1/2$. The gap is $\min_\varepsilon\omega_+ - \max_\varepsilon\omega_-$; since $\mathrm{d}\omega_+/\mathrm{d}\varepsilon = Z_+ > 0$, $\omega_+$ is smallest at the band bottom $\varepsilon = -D$, and by symmetry

$$
E_g^{\rm Hub\text{-}I} = \sqrt{D^2 + U^2} - D > 0 \quad\text{for all } U > 0 .
\tag{25.16}
$$

The lab verifies Eq. (25.16) on the square lattice ($D = 4t$): gaps $0.4721t$, $1.6569t$ and $4.9443t$ for $U = 2t, 4t, 8t$, identical to the formula.

!!! warning "Common mistake"
    Hubbard-I describes the insulator well at large $U$ (the Hubbard bands, their weights, the atomic multiplets) but it is *qualitatively wrong* at small $U$: it opens a gap for any $U>0$, so it has no metal and no transition. It also violates Luttinger's theorem away from half filling. Do not use it to locate a Mott transition. Its modern descendant, DFT+Hubbard-I, is a good tool for rare-earth $4f$ shells, which really are atomic-like.

### 25.3.2 Brinkman-Rice: death of the quasiparticle

The opposite caricature starts from the metal. The Gutzwiller wave function $\vert\Psi_G\rangle = \prod_i[1 - (1-g)n_{i\uparrow}n_{i\downarrow}]\vert\mathrm{FS}\rangle$, evaluated in the Gutzwiller approximation ([Chapter 13](ch13-slave-particles.md)), gives at half filling the energy per site

$$
E(d) = q(d)\,\bar\varepsilon + U d, \qquad q(d) = 8d(1-2d),
\tag{25.17}
$$

where $d = \langle n_\uparrow n_\downarrow\rangle$ is the double occupancy and $\bar\varepsilon = 2\int_{-\infty}^{0}\varepsilon\rho(\varepsilon)\,\mathrm{d}\varepsilon < 0$ the kinetic energy per site of the uncorrelated Fermi sea. Minimising,

$$
\frac{\partial E}{\partial d} = 8(1 - 4d)\bar\varepsilon + U = 0
\quad\Rightarrow\quad
d^* = \frac14\left(1 - \frac{U}{U_c}\right),\qquad U_c = 8\vert\bar\varepsilon\vert .
\tag{25.18}
$$

Inserting $d^*$ into $q$:

$$
Z \equiv q(d^*) = 8\cdot\frac14\left(1-\frac{U}{U_c}\right)\left[1 - \frac12\left(1-\frac{U}{U_c}\right)\right] = 2\left(1-u\right)\frac{1+u}{2} = 1 - u^2,
\quad u = U/U_c .
\tag{25.19}
$$

So the quasiparticle weight vanishes continuously, $Z = 1 - (U/U_c)^2$, the effective mass diverges as $m^*/m = 1/Z$, and at $U_c$ the double occupancy is zero: every electron is localised (W. F. Brinkman and T. M. Rice, *Phys. Rev. B* **2**, 4302 (1970)). For a flat density of states of half-width $D$, $\bar\varepsilon = -D/2$ and $U_c = 4D$.

The Brinkman-Rice insulator is unphysical in another way: it has no Hubbard bands and zero energy, so it misses all the charge-excitation physics that Hubbard captured.

### 25.3.3 The DMFT synthesis

Dynamical mean-field theory ([Chapter 14](ch14-dmft.md); A. Georges, G. Kotliar, W. Krauth and M. J. Rozenberg, *Rev. Mod. Phys.* **68**, 13 (1996)) contains *both* limits because the local self-energy is computed exactly. On the Bethe lattice at half filling the paramagnetic solution shows:

- For $U < U_{c2}$ a metal with a **three-peak spectral function**: a quasiparticle peak at $\omega=0$ of weight $Z$ and width $\sim ZD$, plus incoherent precursors of the Hubbard bands at $\pm U/2$ (the Brinkman-Rice quasiparticle and the Hubbard bands coexist).
- The quasiparticle peak height is pinned to the non-interacting value $\rho(0)$ by the Luttinger theorem (local $\Sigma$, $\mathrm{Im}\,\Sigma(0)=0$ at $T=0$) — it narrows but does not shrink.
- As $U\to U_{c2}$, $Z\to 0$ roughly linearly (not as $1-u^2$) and the peak disappears; the remaining insulator has a gap of order $U - W$ at larger $U$.
- An insulating solution exists for $U > U_{c1}$, with $U_{c1} < U_{c2}$. At $T=0$ the metal has lower energy throughout the coexistence window, so the $T=0$ transition is at $U_{c2}$ (continuous in this approximation); at $T>0$ the insulator gains entropy ($\ln 2$ per site from free local moments) and the transition becomes **first order**.

Typical numbers for the Bethe lattice with half-bandwidth $D$: $U_{c1}\approx 2.4D$, $U_{c2}\approx 2.9$–$3.0D$, and a critical end point at a temperature of a few hundredths of $D$ (values from different impurity solvers agree at the level of several per cent). Note how small $T_c$ is: for $D\sim 1$ eV it is a few hundred kelvin, the right scale for V$_2$O$_3$.

The slave-boson and slave-rotor methods of [Chapter 13](ch13-slave-particles.md) recover the Brinkman-Rice half of this picture; ED, CTQMC and NRG solvers in DMFT supply the Hubbard bands. The lab of [Chapter 14](ch14-dmft.md) produces the three-peak function; here we use Hubbard-I to show the high-energy half.

!!! example "Kagome check"
    On the kagome lattice the non-interacting density of states has a delta-function flat band at $E=+2t$ (for $-t$ hopping, $t>0$). Hubbard-I splits every bare level, including the flat one: each flat-band state goes to $\omega_\pm(2t) = t \pm\sqrt{t^2 + U^2/4}$. The lab shows the two resulting sharp peaks (right panel of the Hubbard-I figure). In real kagome materials the flat band is rarely at the Fermi level at half filling of the whole three-band manifold; if, however, an *isolated* flat band is partially filled, the relevant kinetic scale is its (small) residual width and a modest $U$ already dominates. This is why partially filled kagome flat bands are natural Mott (and Wigner-crystal) candidates — but see the caveats in Section 25.6.

## 25.4 The finite-temperature Mott transition

### 25.4.1 Phase diagram and the liquid-gas analogy

The paramagnetic phase diagram in the $(U/W, T)$ plane, or experimentally (pressure, $T$), has a first-order line separating a "bad metal" from a paramagnetic insulator, ending at a critical end point $(U_c, T_c)$. Above $T_c$ the two phases are connected by a crossover. This is exactly the topology of the liquid-gas transition: **there is no symmetry difference between a paramagnetic metal and a paramagnetic Mott insulator**. Both phases have the full symmetry of the Hamiltonian; they differ only quantitatively, in the density of doubly occupied sites, as a liquid and a gas differ in density.

The natural order parameter is therefore a scalar density-like quantity, e.g. the double occupancy $d = \langle n_\uparrow n_\downarrow\rangle$ or the conductivity, measured from its value at the critical point.

### 25.4.2 Landau theory

Write $\phi = d - d_c$. Close to $(U_c, T_c)$ the free energy per site can be expanded (G. Kotliar, E. Lange and M. J. Rozenberg, *Phys. Rev. Lett.* **84**, 5180 (2000)):

$$
f(\phi) = f_0 - h\,\phi + \frac{r}{2}\phi^2 + \frac{b}{4}\phi^4, \qquad b>0,
\tag{25.20}
$$

where, unlike in a magnet, *both* $h$ and $r$ are linear combinations of $\delta U = U - U_c$ and $\delta T = T - T_c$:

$$
h = a_1\,\delta U + a_2\,\delta T, \qquad r = a_3\,\delta U + a_4\,\delta T .
\tag{25.21}
$$

(A cubic term can always be removed by shifting $\phi$; this shift is what makes the critical point an end point of a line rather than a symmetric point.) The first-order line is the locus $h=0,\ r<0$: there the two minima $\phi = \pm\sqrt{-r/b}$ are degenerate. The critical end point is $h = r = 0$. The "scaling field" $h$ points across the line, the "thermal field" $r$ along it.

Minimising, $h = r\phi + b\phi^3$. On the critical isotherm-like path $r = 0$,

$$
\phi = \left(\frac{h}{b}\right)^{1/3}\quad\Rightarrow\quad \delta = 3 ,
\tag{25.22}
$$

and on the coexistence line ($h = 0$, $r<0$) the jump is $\Delta\phi = 2\sqrt{-r/b}$, so $\beta = 1/2$; the susceptibility $\partial\phi/\partial h = 1/r$ for $r>0$ gives $\gamma = 1$. These mean-field exponents are what single-site DMFT produces. Beyond mean field, a scalar order parameter with short-range interactions belongs to the **Ising universality class**: in 3D $\beta\approx 0.326$, $\gamma\approx 1.24$, $\delta\approx 4.79$; in 2D $\beta = 1/8$, $\gamma = 7/4$, $\delta = 15$.

### 25.4.3 Experiments: V$_2$O$_3$ and the $\kappa$-organics

**V$_2$O$_3$** ($3d^2$ V$^{3+}$) is the textbook example. Its pressure/doping-temperature phase diagram (D. B. McWhan *et al.*, *Phys. Rev. B* **7**, 1920 (1973)) has a paramagnetic metal (PM), an antiferromagnetic insulator (AFI) below $\approx 150$–$170$ K, and, for Cr doping, a paramagnetic insulator (PI) separated from the PM by a first-order line that ends at a critical point near $T\approx 450$ K. Conductivity measurements across the critical point of Cr-doped V$_2$O$_3$ (P. Limelette *et al.*, *Science* **302**, 89 (2003)) found mean-field exponents at some distance from the critical point and a crossover to 3D Ising behaviour close to it — the Landau theory of Section 25.4.2 working as advertised.

**$\kappa$-(BEDT-TTF)$_2X$** organic salts are layered triangular-lattice systems with one hole per dimer (an effective half-filled band of molecular dimers). Their bandwidth is small ($W\sim 0.5$ eV), so pressures of a few hundred bar move them across the Mott transition, and the critical end point lies at a few tens of kelvin. $\kappa$-Cl ($X$ = Cu[N(CN)$_2$]Cl) has a first-order Mott line ending at $T_c\approx 40$ K. F. Kagawa, K. Miyagawa and K. Kanoda (*Nature* **436**, 534 (2005)) measured conductivity critical exponents that fit neither 2D nor 3D Ising, triggering a still-active discussion (2D Ising with an unconventional choice of order parameter, coupling to lattice elasticity, which makes the transition mean-field-like, or genuinely new "Mott criticality"). $\kappa$-(BEDT-TTF)$_2$Cu$_2$(CN)$_3$ remains a paramagnetic Mott insulator to tens of millikelvin and is a spin-liquid candidate (Y. Shimizu *et al.*, *Phys. Rev. Lett.* **91**, 107001 (2003); see [Chapter 24](ch24-spin-liquids.md)). For an overview see K. Kanoda and R. Kato, *Annu. Rev. Condens. Matter Phys.* **2**, 167 (2011).

!!! tip "Where the entropy goes"
    At low $T$ the paramagnetic insulator carries the spin entropy $\ln 2$ per site while the metal has only $\gamma T$; by a Clausius-Clapeyron argument (Problem 25.4) heating therefore favours the insulator, and the Mott line bends toward the metal at higher $T$ — the Pomeranchuk-like re-entrance seen in V$_2$O$_3$ and the $\kappa$-organics.

## 25.5 Doped Mott insulators and spectral-weight transfer

### 25.5.1 Counting states

In a band insulator, adding $x$ holes per site removes $x$ electrons from the top of the valence band and creates $x$ empty states just above the Fermi level, per site summed over spin. Removal weight $2 - x$ (both spins of the filled band minus $x$), low-energy addition weight $x$, high-energy (conduction band) addition weight $2$. The low-energy spectral weight grows like $x$.

In a doped Mott insulator the counting is different (H. Eskes, M. B. J. Meinders and G. A. Sawatzky, *Phys. Rev. Lett.* **67**, 1035 (1991)). Take the $U\to\infty$ limit and $N$ sites with $N(1-x)$ electrons, i.e. $Nx$ empty sites. Per site, summed over spin:

- **Removal (PES):** any electron can be removed, at low energy (no double occupancy is destroyed because none exists): weight $= n = 1-x$.
- **Low-energy addition (IPES below the gap):** an electron can be added only to an empty site, and either spin can be added there: weight $= 2x$.
- **High-energy addition (UHB):** adding the opposite spin to a singly occupied site costs $U$: weight $= (1-x)$ (one spin direction per occupied site).

Check the total: $(1-x) + 2x + (1-x) = 2$, the sum rule $\sum_\sigma\langle\{c_{i\sigma}, c_{i\sigma}^\dagger\}\rangle = 2$. Therefore

$$
W_{\rm low}^{\rm add}(x) = 2x + O(t/U),\qquad W_{\rm UHB}(x) = 1 - x - O(t/U).
\tag{25.23}
$$

Each doped hole removes one state from the UHB *and* creates two states at low energy. The weight transferred from high to low energy is twice the rigid-band value already at $U=\infty$.

At finite $U$ the ground state contains virtual doubly occupied sites with amplitude $\sim t/U$; these allow additional low-energy addition processes, and the low-energy weight exceeds $2x$:

$$
W_{\rm low}^{\rm add}(x) = 2x + \alpha\,\frac{t}{U} + \dots,\qquad \alpha>0 \text{ at } x > 0 .
\tag{25.24}
$$

This "dynamical" spectral-weight transfer means that the low-energy weight depends on $t/U$ — there is no fixed number of "states below the gap".

### 25.5.2 Experimental evidence

O K-edge X-ray absorption on La$_{2-x}$Sr$_x$CuO$_4$ (C. T. Chen *et al.*, *Phys. Rev. Lett.* **66**, 104 (1991)) shows a pre-edge peak of doped (Zhang-Rice-like) holes that grows with $x$ while the upper-Hubbard-band peak loses intensity, the transfer being faster than in a rigid band — the charge-transfer version of Eq. (25.23). Optical conductivity sum rules show the same physics: the Drude weight of lightly doped cuprates grows with $x$ out of the charge-transfer gap feature, not from a rigid band.

In the lab we verify Eq. (25.23) and Eq. (25.24) by ED on a 6-site Hubbard ring. The output lines are:

```text
U=  40t  x=0.167: removal 0.8333 (=1-x 0.8333), low-energy addition 0.3509 (2x = 0.3333, x = 0.1667), UHB 0.8157
U=  40t  x=0.333: removal 0.6667 (=1-x 0.6667), low-energy addition 0.6968 (2x = 0.6667, x = 0.3333), UHB 0.6365
U=   8t  x=0.167: removal 0.8333 (=1-x 0.8333), low-energy addition 0.4465 (2x = 0.3333, x = 0.1667), UHB 0.7201
U=   8t  x=0.333: removal 0.6667 (=1-x 0.6667), low-energy addition 0.8233 (2x = 0.6667, x = 0.3333), UHB 0.5100
```

At $U=40t$ the low-energy weight is within 5 per cent of $2x$; at $U=8t$ it is about 30 per cent larger, as Eq. (25.24) demands.

### 25.5.3 Consequences

The low-energy (Drude-like) weight of a lightly doped Mott insulator scales with $x$, not with $1\pm x$, and spectral weight moves across energy scales of order $U$ when $T$ or $x$ changes. A large Luttinger Fermi surface ($1-x$ electrons) can thus coexist with transport governed by $x$ carriers; reconciling the two is part of the pseudogap problem ([Chapter 28](ch28-cuprates-nickelates.md), [Chapter 33](ch33-transport-strange-metals.md)).

## 25.6 Materials

**V$_2$O$_3$.** Corundum structure, two $3d$ electrons in a trigonally split $t_{2g}$ manifold ($a_{1g}$ and $e_g^\pi$). LDA+DMFT studies emphasise that the Mott transition here is multi-orbital: correlations enhance the trigonal crystal-field splitting and drive orbital polarisation toward $e_g^\pi$ in the insulator. The Hund's coupling plays a key role (V$^{3+}$ is $S=1$; [Chapter 26](ch26-hunds-metals.md)).

**NiO.** Charge-transfer insulator (Section 25.2.4). Correct description needs the full $e_g$ Hund multiplet, ligand hybridisation and antiferromagnetic superexchange through O ($\sim 20$ meV scale). LDA+U gives the right gap magnitude in the AF phase but cannot describe the paramagnetic insulator above $T_N$; LDA+DMFT can.

**1T-TaS$_2$.** A layered dichalcogenide with a commensurate $\sqrt{13}\times\sqrt{13}$ "Star of David" CDW below $\approx 180$ K: 13 Ta atoms per star, 12 of them pair into bonding states and one electron per star remains in a very narrow band. That half-filled narrow band is Mott-localised (P. Fazekas and E. Tosatti, *Philos. Mag. B* **39**, 229 (1979)): a cluster Mott insulator on a triangular lattice of stars, hence a spin-liquid candidate. Interlayer stacking of the stars can also produce a band-insulating bilayer dimerisation; which mechanism dominates in a given sample is debated, and careful work distinguishes them by stacking-sensitive probes.

**$\kappa$-organics.** Section 25.4.3. The model is the anisotropic triangular-lattice Hubbard model with $t'/t\approx 0.4$–$1$ and $U/t\sim 7$–$10$.

**Ca$_2$RuO$_4$.** A $4d^4$ layered perovskite with a metal-insulator transition at about 357 K, coupled to a structural transition (compression of the RuO$_6$ octahedra) and antiferromagnetism at $\approx 110$ K. The insulator is often discussed as a crystal-field-assisted Mott state: the flattening of the octahedra lifts the $d_{xy}$ orbital below $d_{xz,yz}$, $d_{xy}$ fills completely, and the half-filled $d_{xz,yz}$ pair becomes Mott insulating (E. Gorelov *et al.*, *Phys. Rev. Lett.* **104**, 226401 (2010)). Its sister Sr$_2$RuO$_4$ is a Hund's metal ([Chapter 26](ch26-hunds-metals.md)) — the two compounds bracket the Janus physics of $J$.

**Kagome flat-band Mott candidates.** Several families have been proposed: breathing-kagome cluster compounds in which a molecular orbital on each trimer holds one electron (Nb$_3$Cl$_8$-type halides; LiZn$_2$Mo$_3$O$_8$, discussed as a frustrated cluster magnet by J. P. Sheckelton *et al.*, *Nat. Mater.* **11**, 493 (2012)), and intermetallic kagome metals whose flat bands lie near $E_F$ (CoSn, FeSn, Ni$_3$In). Three caveats apply. (i) A cluster Mott insulator is a Mott insulator of the cluster orbital, i.e. a *triangular* lattice of effective sites, not a kagome-lattice flat-band Mott insulator. (ii) An intermetallic flat band coexists with dispersive bands at $E_F$; a partially filled flat band then tends to produce a correlated metal (heavy-fermion-like, [Chapter 27](ch27-heavy-fermions.md)) or magnetism rather than a Mott insulator. (iii) The flat band of the ideal kagome model is a destructive-interference effect that further-neighbour hopping and spin-orbit coupling dispersify; the relevant ratio is $U$ over the *actual* flat-band width, which must be computed from Wannier functions ([Chapter 16](ch16-ab-initio-downfolding.md)). Claims of "flat-band Mott physics" should be held to the standards of this chapter: a charge gap that survives above any ordering temperature, large paramagnetic local moments, and spectral weight at $\pm U/2$.

## 25.7 Worked examples

### Worked example 1: ZSA assignment for a $d^8$ oxide

Take NiO-like numbers in the $e_g$ cluster: $U = 7$ eV, $J = 0.9$ eV, so $U_{dd} = U + J = 7.9$ eV. If the ligand-to-metal charge-transfer energy is $\Delta = 3$ eV, the ionic gap is $\min(3, 7.9) = 3$ eV, of charge-transfer type. With hybridisation $T = 2$ eV the lab finds a cluster gap of $2.793$ eV, a ground state with $n_d = 2.336$ (substantial $d^9\underline{L}$ admixture), and a first removal state with $n_d = 2.227$ — strongly $d^8\underline{L}$-like. For $\Delta = 12$ eV the same lab gives a gap of $6.992$ eV and $n_d = 1.270$ for the first removal state: a $d^7$-like Mott-Hubbard state.

### Worked example 2: Brinkman-Rice for the square lattice

The 2D square-lattice band has $\bar\varepsilon = 2\int_{-4t}^{0}\varepsilon\rho(\varepsilon)\mathrm{d}\varepsilon = -16t/\pi^2\approx -1.62t$ (the kinetic energy per site of the half-filled Fermi sea). Then $U_c = 8\vert\bar\varepsilon\vert = 128t/\pi^2\approx 13t$. At $U = 8t$, $Z = 1 - (8/13)^2 \approx 0.62$. In 2D, cluster extensions of DMFT ([Chapter 15](ch15-beyond-dmft.md)) find the paramagnetic Mott transition at considerably smaller $U$, because short-range singlet correlations — absent in the Gutzwiller approximation — help localisation. Treat the Brinkman-Rice $U_c$ as an order-of-magnitude scale.

## Lab 25 — Hubbard bands, the ZSA diagram and spectral-weight transfer

Run from the repository root:

```bash
python3 code/labs/ch25_mott_physics.py
```

It finishes in about 10 s on one core (the script pins BLAS to one thread) and prints `check passed` lines for every physics test. It has three parts.

**(a) Hubbard-I spectral functions.** For every band energy $\varepsilon_{n\mathbf{k}}$ on a $120\times120$ square-lattice grid and a $60\times60$ kagome grid, the two Hubbard-I poles and weights of Eq. (25.15) are computed in closed form and binned with Lorentzian broadening $\eta = 0.08t$.

![Hubbard-I densities of states for the square (left) and kagome (right) lattices at U = 0, 2t, 4t, 8t. Each band splits into lower and upper Hubbard bands with total weight 1/2 each for the particle-hole symmetric square lattice; the kagome flat band splits into two sharp peaks.](../figures/ch25/hubbard_I_dos.png)

Printed checks: pole weights sum to 1 for every $\varepsilon$; on the square lattice each Hubbard band carries exactly $0.5000$; the gap equals $\sqrt{D^2+U^2}-D$ ($0.4721t$, $1.6569t$, $4.9443t$ for $U = 2t, 4t, 8t$). On the kagome lattice (not particle-hole symmetric) the upper band carries $0.5293$, $0.5090$, $0.5017$ for $U = 2t, 4t, 8t$, approaching $1/2$ as $U\to\infty$, with gaps $0.6503t$, $2.0645t$ and $5.5952t$.

**(b) The NiO-like cluster.** Two $e_g$ orbitals with Kanamori $U$, $U' = U - 2J$, $J$, plus two ligand orbitals, 8 spin-orbitals, 6 electrons ($e_g^2$ plus a full ligand shell). The script diagonalises the $N = 5, 6, 7$ sectors exactly, resolves removal and addition spectra into $d$ and ligand character, and computes the gap and the $d$ occupancy $n_d$ of the lowest removal state.

![Cluster spectra for Delta > U_dd (left, Mott-Hubbard) and Delta < U_dd (right, charge transfer) at T = 2 eV. Shaded blue: d removal; orange: ligand removal; red: d addition. In the charge-transfer case the first removal states are ligand-dominated and the gap is set by Delta.](../figures/ch25/cluster_spectra_MH_vs_CT.png)

![ZSA map computed with the cluster model (J = 0.13U, T = 2 eV). Left: charge gap. Right: d occupancy of the first removal state; n_d near 1 means a d7-like (Mott-Hubbard) hole, n_d near 2 a d8L-like (charge-transfer) hole. The dashed line is Delta = U + J.](../figures/ch25/zsa_map.png)

Printed numbers: at $T = 0$ the gap is $\min(\Delta, U+J)$ exactly; at $(U, \Delta) = (3, 11)$ eV the first removal state has $n_d = 1.149$ (Mott-Hubbard), at $(11, 3)$ eV $n_d = 2.306$ (charge transfer). Notice in the map that the crossover is smeared around the line $\Delta = U+J$ by the hybridisation $T$, and that the gap at small $\Delta$ is reduced below $\Delta$ by covalency.

**(c) Spectral-weight transfer.** A 6-site Hubbard ring with 6, 5 and 4 electrons ($x = 0, 1/6, 1/3$), all sectors diagonalised densely, spectra summed over sites and spins and averaged over the degenerate ground-state manifold.

![Single-particle spectra of the 6-site ring at U = 40t (top) and U = 8t (bottom) for x = 0, 0.17, 0.33. Doping creates low-energy addition states just above the Fermi level and removes weight from the upper Hubbard band.](../figures/ch25/spectral_weight_transfer.png)

![Low-energy addition weight per site versus hole doping x, from ED at U = 40t and U = 8t, compared with 2x (U infinite) and x (rigid band).](../figures/ch25/low_energy_weight_vs_x.png)

The checks: total weight per site $=2$, removal weight $=1-x$, low-energy addition weight within $0.06$ of $2x$ at $U=40t$, and larger at $U=8t$ than at $U=40t$ (dynamical transfer).

**Try this.**

1. Change the Hubbard-I filling: replace the half-filled atomic function by Eq. (25.12) with $n = 0.8$ and solve for the poles numerically. Show that the LHB weight per spin becomes $1 - n/2 = 0.6$ and that Hubbard-I puts $\mu$ inside a band with a Fermi surface that violates Luttinger's theorem.
2. In part (b), set $J = 0$ and check that the Mott gap becomes $U$; then use the density-density form of Hund's coupling (drop spin flip and pair hopping) and see how the $d^8$ ground multiplet degeneracy changes from 3 to 2.
3. In part (c), replace the ring by a 2×3 kagome-like or triangular cluster (`lattices.triangular().cluster((3, 2))`) and check whether the $2x$ rule depends on lattice geometry at large $U$ (it should not; the finite-$U$ correction does).

## Quiz

**Q1 (single answer).** A material is insulating below and above its Néel temperature $T_N = 500$ K, with an optical gap of 4 eV that changes by less than 5 % across $T_N$. Which classification fits best?

- **A.** Band insulator
- **B.** Slater insulator
- **C.** Mott or charge-transfer insulator
- **D.** Anderson (disorder) insulator

??? success "Answer and line-by-line reasoning"
    **C.**

    1. A Slater gap is produced by the magnetic order, so it must close (or strongly shrink) at $T_N$; a gap nearly unchanged across $T_N$ rules out B.
    2. A band insulator needs an even number of electrons per cell; nothing in the data prohibits it, but a 4 eV gap in a magnetic compound with local moments surviving to $T_N=500$ K points to localized $d$ electrons, i.e. correlation.
    3. An Anderson insulator has no charge gap (localised states at $E_F$), only a mobility gap; optical absorption would not show a clean 4 eV edge.
    4. Hence C. To decide Mott-Hubbard versus charge-transfer one needs the character of the gap edges (e.g. O K-edge XAS, resonant photoemission). NiO is the example.

**Q2 (multiple answers).** In the ZSA framework with ionic energies, which statements are correct?

- **A.** $\Delta = \varepsilon_d - \varepsilon_p$ exactly.
- **B.** The ionic gap is $\min(U, \Delta)$.
- **C.** For Cu$^{2+}$ oxides $\Delta < U$, so doped holes go primarily to oxygen.
- **D.** Increasing the formal valence of the metal tends to decrease $\Delta$.

??? success "Answer and line-by-line reasoning"
    **B, C and D.**

    1. A is false: by Eq. (25.5), $\Delta = \varepsilon_d - \varepsilon_p + nU$; the Coulomb energy of the added electron is included.
    2. B is true: the lowest removal is either $d^n\to d^{n-1}$ (giving $U$) or a ligand hole (giving $\Delta$), Eq. (25.6).
    3. C is true: cuprates are charge-transfer insulators; holes occupy O $2p$ (Zhang-Rice singlets).
    4. D is true: a higher valence lowers the $d$ level relative to O $2p$ (stronger nuclear attraction, fewer $d$ electrons), pushing toward small or negative $\Delta$ (e.g. Ni$^{3+}$, Fe$^{4+}$, Cu$^{3+}$).

**Q3 (single answer).** The Hubbard-I approximation applied to the half-filled Hubbard model predicts:

- **A.** A Mott transition at $U_c = W$.
- **B.** A gap for every $U>0$.
- **C.** A metal for every $U$.
- **D.** A Brinkman-Rice transition at $U_c = 8\vert\bar\varepsilon\vert$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. At half filling Hubbard-I gives $\Sigma(\omega) = U^2/(4\omega)$, which diverges at $\omega=0$.
    2. The poles $\omega_\pm(\varepsilon)$ of Eq. (25.15) never cross zero: $\omega_+>0$ and $\omega_- < 0$ for any $U > 0$.
    3. The gap Eq. (25.16) is $\sqrt{D^2+U^2}-D>0$. So there is no transition at all (A, D wrong) and no metal (C wrong).

**Q4 (multiple answers).** About the Brinkman-Rice (Gutzwiller approximation) solution at half filling:

- **A.** $Z = 1 - (U/U_c)^2$.
- **B.** The double occupancy vanishes at $U_c$.
- **C.** It reproduces the Hubbard bands at $\pm U/2$.
- **D.** The effective mass diverges at $U_c$.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: derived in Eq. (25.19).
    2. B: $d^* = \tfrac14(1 - U/U_c)\to 0$.
    3. C is false: the Gutzwiller wave function has no incoherent high-energy weight; the Hubbard bands are absent.
    4. D: $m^*/m = 1/Z\to\infty$.

**Q5 (single answer).** In single-site DMFT at half filling, as $U$ increases toward $U_{c2}$ at $T=0$, the height of the quasiparticle peak at $\omega=0$:

- **A.** Decreases to zero.
- **B.** Stays fixed at the non-interacting value $\rho(0)$.
- **C.** Increases without bound.
- **D.** Oscillates.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. With a local self-energy, $A(\mathbf{k},0) = -\pi^{-1}\mathrm{Im}\,[\mu - \varepsilon_\mathbf{k} - \Sigma(0)]^{-1}$ and in a Fermi liquid $\mathrm{Im}\,\Sigma(0) = 0$, $\mathrm{Re}\,\Sigma(0) = \mu - \mu_0$ (Luttinger).
    2. Therefore $A_{\rm loc}(0) = \rho_0(\mu_0)$, unchanged by $U$.
    3. The weight $Z$ shrinks because the width shrinks, not the height.

**Q6 (single answer).** Why is the finite-temperature Mott transition between a paramagnetic metal and paramagnetic insulator expected to be in the Ising universality class?

- **A.** Because the insulator breaks $\mathbb{Z}_2$ spin symmetry.
- **B.** Because the order parameter is a scalar (density-like) quantity with no symmetry distinguishing the phases, as in the liquid-gas transition.
- **C.** Because the Hubbard model maps to the Ising model at large $U$.
- **D.** Because DMFT gives Ising exponents.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Neither phase breaks a symmetry; the difference is a density (double occupancy), so a first-order line can end at a critical point.
    2. A liquid-gas critical point is in the Ising class (the lattice-gas mapping), with a scalar order parameter.
    3. A is false (paramagnets on both sides), C confuses with the large-$U$ Heisenberg mapping, D is false: single-site DMFT gives mean-field exponents.

**Q7 (multiple answers).** In the Landau theory Eq. (25.20) of the Mott end point:

- **A.** Both $h$ and $r$ are linear in $\delta U$ and $\delta T$.
- **B.** The first-order line is $h = 0$, $r<0$.
- **C.** The mean-field exponent $\delta = 3$.
- **D.** There is a symmetry $\phi\to-\phi$ of the full Hamiltonian.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: since no symmetry ties the field $h$ to zero, generic linear combinations of the control parameters enter both.
    2. B: at $h=0$, $r<0$ the two minima are degenerate (coexistence).
    3. C: at $r=0$, $h = b\phi^3$ so $\phi\propto h^{1/3}$.
    4. D is false: the $\phi\to-\phi$ symmetry is emergent only at the critical point, after removing the cubic term.

**Q8 (single answer).** A Mott insulator with $N$ sites is doped with $Nx$ holes at $U\to\infty$. The low-energy electron-addition spectral weight per site (summed over spin) is:

- **A.** $x$
- **B.** $2x$
- **C.** $1+x$
- **D.** $1-x$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. At $U=\infty$, low-energy addition is possible only on empty sites.
    2. There are $x$ empty sites per site and each accepts either spin: $2x$.
    3. The UHB loses weight $x$ (it becomes $1 - x$) and the removal side also loses $x$ (it becomes $1-x$); together they supply the $2x$ that appears at low energy. Total check: $(1-x) + 2x + (1-x) = 2$.
    4. A rigid band (A) would give only $x$; C and D are the totals of other parts of the spectrum.

**Q9 (multiple answers).** Which statements about 1T-TaS$_2$ are reasonable?

- **A.** The Mott physics involves one electron per Star-of-David cluster.
- **B.** The effective lattice of localised electrons is triangular.
- **C.** It is a $d^1$ Mott insulator of individual Ta atoms with $U\sim 4$ eV.
- **D.** Stacking of the stars between layers can compete with Mott localisation as a source of the gap.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: 13 Ta $d^1$ electrons per star; 12 pair into filled bonding states, one remains in a narrow band.
    2. B: the stars form a triangular superlattice.
    3. C is false: the relevant "site" is the star, not the Ta atom; the relevant bandwidth is the tiny cluster-band width.
    4. D: interlayer dimerisation of stars can produce a band-insulating bilayer; this is debated.

**Q10 (single answer).** In the lab cluster model with two $e_g$ orbitals, the Mott-Hubbard energy is $U_{dd} = U + J$. Why is it larger than $U$?

- **A.** Because pair hopping lowers $E(d^8)$.
- **B.** Because $d^8$ ($e_g^2$) is a half-filled $e_g$ shell; Hund's coupling stabilises it, so both adding and removing an electron cost extra $J$-energy.
- **C.** Because of hybridisation with the ligand.
- **D.** Because $U' > U$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $E(e_g^2) = U - 3J$ (triplet), $E(e_g^1) = 0$, $E(e_g^3) = 3U - 5J$.
    2. $U_{dd} = (3U - 5J) - 2(U - 3J) = U + J$: the half-filled shell gains $-3J$ of exchange that is partly lost in both neighbours.
    3. A: pair hopping does not act on the triplet; C: the formula is at $T=0$; D: $U' = U - 2J < U$.

## Practice problems

### Problem 25.1 — Atomic Green's function  (difficulty: ★☆☆)

Derive Eq. (25.12) by computing $G_{\rm at}(i\omega_n) = -\int_0^\beta\mathrm{d}\tau\, e^{i\omega_n\tau}\langle T_\tau c_\sigma(\tau)c^\dagger_\sigma\rangle$ for $H_{\rm at} = U n_\uparrow n_\downarrow - \mu(n_\uparrow+n_\downarrow)$ in the grand-canonical ensemble, and identify $n$.

??? success "Solution (line by line)"
    **Step 1.** The four states $\vert 0\rangle, \vert\uparrow\rangle, \vert\downarrow\rangle, \vert\uparrow\downarrow\rangle$ have energies $0, -\mu, -\mu, U - 2\mu$. Partition function $Z = 1 + 2e^{\beta\mu} + e^{-\beta(U-2\mu)}$.

    **Step 2.** Lehmann representation: $G(i\omega_n) = Z^{-1}\sum_{a,b}\vert\langle b\vert c^\dagger_\sigma\vert a\rangle\vert^2\,(e^{-\beta E_a} + e^{-\beta E_b})/(i\omega_n + E_a - E_b)$.

    **Step 3.** Matrix elements for $\sigma=\uparrow$: $\vert0\rangle\to\vert\uparrow\rangle$ with $E_b - E_a = -\mu$; $\vert\downarrow\rangle\to\vert\uparrow\downarrow\rangle$ with $E_b - E_a = U-\mu$.

    **Step 4.**

    $$
    G(i\omega_n) = \frac{(1 + e^{\beta\mu})/Z}{i\omega_n + \mu} + \frac{(e^{\beta\mu} + e^{-\beta(U-2\mu)})/Z}{i\omega_n + \mu - U}.
    $$

    **Step 5.** The occupation of $\downarrow$ is $\langle n_\downarrow\rangle = (e^{\beta\mu} + e^{-\beta(U-2\mu)})/Z = n/2$ in a paramagnet. The first weight is $1 - n/2$.

    $$
    \boxed{G_{\rm at}(\omega) = \frac{1-n/2}{\omega+\mu} + \frac{n/2}{\omega+\mu-U}}
    $$

    **Check.** $U=0$: weights add to one at the same pole, $G = 1/(\omega+\mu)$. Units: weights dimensionless, poles in energy.

### Problem 25.2 — Hubbard-I away from half filling  (difficulty: ★★☆)

Use Eq. (25.12) and Eq. (25.13) at $U\to\infty$ to show that the lower Hubbard band of a flat band of half-width $D$ has a width reduced by $1 - n/2$, and that the number of states per spin in it is $1 - n/2$. Explain why this already shows a spectral-weight transfer of $x/2$ per spin.

??? success "Solution (line by line)"
    **Step 1.** For $U\to\infty$ drop the second pole: $G_{\rm at}\approx (1-n/2)/(\omega+\mu)$.

    **Step 2.** Then $G(\mathbf{k},\omega) = 1/[(\omega + \mu)/(1-n/2) - \varepsilon_\mathbf{k}] = (1-n/2)/[\omega + \mu - (1-n/2)\varepsilon_\mathbf{k}]$.

    **Step 3.** The pole is at $\omega = (1 - n/2)\varepsilon_\mathbf{k} - \mu$: the band is rescaled by $1 - n/2$; its width becomes $2D(1-n/2)$.

    **Step 4.** The residue is $1-n/2$ per $\mathbf{k}$ and spin, so the LHB holds $1 - n/2$ states per spin per site.

    **Step 5.** With $n = 1 - x$: LHB states per spin $= (1+x)/2$; occupied per spin $n/2 = (1-x)/2$; empty LHB states per spin $= x$. Summed over spin: $2x$ low-energy addition states.

    $$
    \boxed{W_{\rm LHB}^{\sigma} = 1 - \tfrac{n}{2},\qquad W_{\rm low}^{\rm add} = 2x}
    $$

    **Check.** At $n=1$: LHB holds $1/2$ per spin, completely full: an insulator. At $n=0$: the full band, weight 1. Consistent with Section 25.5.

### Problem 25.3 — Brinkman-Rice for a flat DOS  (difficulty: ★★☆)

For a flat density of states $\rho(\varepsilon) = 1/(2D)$ per spin on $[-D, D]$, compute $\bar\varepsilon$, $U_c$, and $Z$ at $U = D$ and $U = 3D$. Compare $U_c$ with the DMFT $U_{c2}$ for a semicircular DOS of the same half-width.

??? success "Solution (line by line)"
    **Step 1.** $\bar\varepsilon = 2\int_{-D}^{0}\varepsilon\,\frac{1}{2D}\,\mathrm{d}\varepsilon = \frac{1}{D}\left[\frac{\varepsilon^2}{2}\right]_{-D}^{0} = -\frac{D}{2}$.

    **Step 2.** $U_c = 8\vert\bar\varepsilon\vert = 4D$.

    **Step 3.** $Z(U=D) = 1 - 1/16 = 0.9375$; $Z(U=3D) = 1 - 9/16 = 0.4375$.

    **Step 4.** For the semicircle $\rho(\varepsilon) = \tfrac{2}{\pi D^2}\sqrt{D^2-\varepsilon^2}$: $\int_{-D}^0\varepsilon\sqrt{D^2-\varepsilon^2}\,\mathrm{d}\varepsilon = \left[-\tfrac13(D^2-\varepsilon^2)^{3/2}\right]_{-D}^{0} = -\tfrac{D^3}{3}$, so $\bar\varepsilon = 2\cdot\tfrac{2}{\pi D^2}\cdot(-\tfrac{D^3}{3}) = -\tfrac{4D}{3\pi}$ and $U_c^{\rm BR} = \tfrac{32D}{3\pi}\approx 3.40D$, whereas DMFT finds $U_{c2}\approx 2.9$–$3.0D$.

    $$
    \boxed{U_c^{\rm flat} = 4D,\quad Z(D) = 0.94,\quad Z(3D) = 0.44}
    $$

    **Check.** $Z\le 1$, decreasing in $U$; for the same semicircular DOS the Gutzwiller $U_c$ lies about 15 % above the DMFT $U_{c2}$, and its $Z(U)$ is too large near the transition because it neglects the incoherent Hubbard-band weight.

### Problem 25.4 — Clausius-Clapeyron for the Mott line  (difficulty: ★★☆)

At low temperature the paramagnetic insulator has entropy $s_I = \ln 2$ per site and the metal $s_M = \gamma T$ with $\gamma = \pi^2\rho^*/3$, $\rho^*$ the renormalised DOS per site (both spins). Show that $\mathrm{d}U_c/\mathrm{d}T < 0$ on the transition line when $T < 3\ln 2/(\pi^2\rho^*)$, using $U$ as the "pressure" variable and the double occupancy $d$ as the conjugate "volume".

??? success "Solution (line by line)"
    **Step 1.** Free energy per site $f(U, T)$ with $\partial f/\partial U = d$ (Hellmann-Feynman) and $\partial f/\partial T = -s$.

    **Step 2.** On the coexistence line $f_M = f_I$. Differentiating along it: $d_M\,\mathrm{d}U - s_M\,\mathrm{d}T = d_I\,\mathrm{d}U - s_I\,\mathrm{d}T$.

    **Step 3.** Hence $\dfrac{\mathrm{d}U_c}{\mathrm{d}T} = \dfrac{s_M - s_I}{d_M - d_I}$.

    **Step 4.** The metal has more double occupancy: $d_M > d_I$, so the denominator is positive.

    **Step 5.** The numerator $\gamma T - \ln 2 < 0$ when $T < \ln 2/\gamma = 3\ln 2/(\pi^2\rho^*)$.

    $$
    \boxed{\frac{\mathrm{d}U_c}{\mathrm{d}T} = \frac{s_M - s_I}{d_M - d_I} < 0 \quad\text{at low } T}
    $$

    **Check.** $U_c(T)$ decreases with $T$: heating at fixed $U$ near the line turns the metal into an insulator, the Pomeranchuk-like re-entrance seen in V$_2$O$_3$ and $\kappa$-organics.

### Problem 25.5 — Cluster model for Cu$^{2+}$  (difficulty: ★★☆)

For the $2\times2$ model Eq. (25.8) with $\Delta = 3.5$ eV and $T = 2.3$ eV, compute (a) the ground-state energy and its ligand weight, (b) the energy and ligand weight of the excited ("antibonding") state. Check your result with the trace of $H$.

??? success "Solution (line by line)"
    **Step 1.** $\sqrt{\Delta^2/4 + T^2} = \sqrt{3.0625 + 5.29} = \sqrt{8.3525} = 2.890$ eV.

    **Step 2.** $E_\pm = 1.75\pm 2.890$: $E_- = -1.140$ eV, $E_+ = 4.640$ eV.

    **Step 3.** Ligand weight of the ground state, Eq. (25.9): $\vert\beta\vert^2 = \tfrac12(1 - 1.75/2.890) = \tfrac12(1 - 0.6055) = 0.197$.

    **Step 4.** The excited (antibonding) state has ligand weight $1 - 0.197 = 0.803$.

    $$
    \boxed{E_- = -1.14\ \text{eV},\ \ \vert\beta\vert^2 = 0.197;\quad E_+ = 4.64\ \text{eV}}
    $$

    **Check.** $E_+ + E_- = \Delta = 3.5$ eV (trace). For $T\to 0$, $\vert\beta\vert^2\to 0$ and $E_-\to 0$.

### Problem 25.6 — Spectral-weight counting with spin polarisation  (difficulty: ★★★)

Repeat the counting of Section 25.5.1 for a *fully spin-polarised* (ferromagnetic) doped Mott insulator at $U=\infty$ (all electrons spin up, $x$ holes per site). What are the removal, low-energy addition and UHB weights per site summed over spin? Interpret.

??? success "Solution (line by line)"
    **Step 1.** Removal: every site with an up electron gives weight 1 for spin up: $1-x$.

    **Step 2.** Low-energy addition: an empty site accepts up or down: $2x$. (Adding a down electron next to up spins costs no $U$ on an empty site.)

    **Step 3.** UHB: a down electron on an occupied (up) site: $1-x$. An up electron on an up site is Pauli-forbidden: 0.

    **Step 4.** Sum: $(1-x) + 2x + (1-x) = 2$.

    $$
    \boxed{W_{\rm rem} = 1-x,\quad W_{\rm low} = 2x,\quad W_{\rm UHB} = 1 - x}
    $$

    **Check.** The *spin-resolved* split differs: low-energy weight is $x$ per spin, UHB weight is entirely in the down channel. The total counting is independent of the spin configuration because at $U=\infty$ only site occupations matter. This is why the $2x$ rule is robust; the $t/U$ correction, which involves virtual hops, does depend on spin correlations (it vanishes for the ferromagnet because Pauli blocks the virtual doubly occupied states with parallel spins).

### Problem 25.7 — Landau exponents  (difficulty: ★★☆)

From Eq. (25.20) derive the mean-field values $\beta = 1/2$, $\gamma = 1$, $\delta = 3$ and show that the "spinodal" lines, where one solution ceases to exist, are $27 b h^2 = -4r^3$.

??? success "Solution (line by line)"
    **Step 1.** Stationarity: $h = r\phi + b\phi^3$.

    **Step 2.** $\beta$: at $h=0$, $r<0$, $\phi = \pm\sqrt{-r/b}\propto(-r)^{1/2}$, so $\beta = 1/2$.

    **Step 3.** $\gamma$: for $r>0$, linearise at small $h$: $\phi = h/r$, $\chi = 1/r\propto r^{-1}$, so $\gamma = 1$.

    **Step 4.** $\delta$: at $r=0$, $\phi = (h/b)^{1/3}$, so $\delta = 3$.

    **Step 5.** Spinodal: the cubic $b\phi^3 + r\phi - h = 0$ has three real roots when its discriminant $-4b r^3 - 27 b^2 h^2 > 0$. The boundary is $27bh^2 = -4r^3$ (requires $r<0$).

    $$
    \boxed{\beta = \tfrac12,\ \gamma = 1,\ \delta = 3;\quad \text{spinodals: } 27 b h^2 = -4 r^3}
    $$

    **Check.** The spinodals meet at $h = r = 0$ in a cusp: the DMFT lines $U_{c1}(T)$ and $U_{c2}(T)$ merge at the critical end point.

### Problem 25.8 — ED estimate of $U_c$ in a small cluster  (difficulty: ★★★, numerical)

Using `fock.hubbard_hamiltonian` on a 6-site ring, compute the charge gap Eq. (25.1) and the double occupancy $d$ as functions of $U/t\in[0, 12]$. Show that the gap is non-zero even at $U=0$, explain why, and propose a finite-size-corrected estimator of the Mott transition.

??? success "Solution (line by line)"
    **Step 1.** Build $H(N)$, $H(N\pm 1)$ with $(n_\uparrow, n_\downarrow) = (3,3), (4,3), (3,2)$; compute $E_0$ with `greens.ground_state`.

    **Step 2.** $\Delta_c(U) = E_0(7) + E_0(5) - 2E_0(6)$. At $U=0$ the 6-ring has levels $-2t, -t, -t, t, t, 2t$; half filling fills $-2t, -t, -t$ twice. Adding one electron costs $+t$, removing gains $-(-t)$, so $\Delta_c(0) = t - (-t) = 2t$: a finite-size (level-spacing) gap.

    **Step 3.** A better estimator subtracts the non-interacting gap, $\Delta_c(U) - \Delta_c(0)$, or uses the charge stiffness (Drude weight) from twisted boundary conditions, which vanishes in an insulator but not in a finite-size metal.

    **Step 4.** In 1D the Lieb-Wu solution gives $U_c = 0^+$ (any $U$ opens a gap, exponentially small at small $U$), so the cluster shows no sharp transition; on a 2D cluster the stiffness drops sharply near $U\approx 6$–$8t$ for small clusters, but finite-size effects are severe.

    $$
    \boxed{\Delta_c(0) = 2t \text{ on the 6-ring; use } \Delta_c(U) - \Delta_c(0) \text{ or the Drude weight}}
    $$

    **Check.** $d(U=0) = 1/4$ exactly (independent electrons at half filling), decreasing with $U$, $d\to (t/U)^2$-scale at large $U$.

### Problem 25.9 — The Hubbard-I gap on the kagome lattice  (difficulty: ★★☆)

With bands $\varepsilon\in[-4t, 2t]$ (kagome, $-t$ hopping, $t>0$) and the half-filled atomic $G_{\rm at}$, show that the Hubbard-I gap is $\omega_+(-4t) - \omega_-(2t)$ and evaluate it for $U = 8t$. Compare with the lab.

??? success "Solution (line by line)"
    **Step 1.** $\omega_+(\varepsilon)$ is increasing in $\varepsilon$ (derivative $Z_+>0$); its minimum is at $\varepsilon_{\min} = -4t$.

    **Step 2.** $\omega_-(\varepsilon)$ is also increasing (derivative $Z_->0$); its maximum is at $\varepsilon_{\max} = 2t$ (the flat band).

    **Step 3.** $\omega_+(-4t) = (-4 + \sqrt{16 + 64})t/2 = (-4 + 8.944)t/2 = 2.472t$.

    **Step 4.** $\omega_-(2t) = (2 - \sqrt{4 + 64})t/2 = (2 - 8.246)t/2 = -3.123t$.

    $$
    \boxed{E_g = 2.472t + 3.123t = 5.595t}
    $$

    **Check.** The lab prints `kagome U=8t: ... gap 5.5952t`, in agreement. The kagome gap is larger than the square-lattice one ($4.944t$) because the kagome band is narrower ($6t$ versus $8t$).

## Research project — Charge-transfer versus Mott character of kagome-adjacent transition-metal compounds from an ab initio cluster ladder

!!! info "At a glance"
    **Question:** For a family of kagome and kagome-adjacent compounds with partially filled $3d$/$4d$ shells and strong ligand covalency (e.g. breathing-kagome Nb$_3X_8$ halides, kagome Fe/Co stannides and germanides, Mn$_3$Sn, and reference oxides NiO, V$_2$O$_3$), where do they sit in the ZSA $(\Delta, U)$ plane when $\Delta$, $U$, $J$ and $T$ are obtained from first principles, and does the classification predict which of them are correlated metals, Mott or charge-transfer insulators? **Test beds:** kagome FeSn/CoSn/FeGe, breathing-kagome Nb$_3$Cl$_8$, 2D CuO$_2$ planes, 3D NiO and V$_2$O$_3$. **Methods:** DFT + Wannier90 (with $p$ and $d$ projections), cRPA for $U$ and $J$, cluster ED as in Lab 25 extended to all five $d$ orbitals plus ligand combinations, optional comparison with DFT+DMFT spectra. **Compute:** workstation to small cluster (~$10^3$–$10^4$ core-hours, dominated by cRPA). **Target journals:** Phys. Rev. B or Phys. Rev. Materials for a careful systematic study; npj Quantum Materials if the classification is validated against spectroscopy and gives a surprising placement.

### Why it matters
"Is this kagome compound a Mott system?" is asked in many experimental papers, usually without a quantitative argument. The ZSA framework is the established language for oxides, but has rarely been applied systematically with ab initio parameters to intermetallic and halide kagome materials, where covalency with $p$ ligands (Sn, Ge, Cl) is strong and the relevant "ligand" is itself a band. A careful, reproducible placement of these materials on a common diagram, with the same downfolding protocol as for NiO and V$_2$O$_3$, would be a useful reference.

### The open question
For each compound: (i) what are $\Delta_{\rm eff}$ (lowest-multiplet charge-transfer energy), $U_{dd}^{\rm eff}$ (multiplet-resolved Mott energy, Chapter 26 shows it is filling dependent) and $T_{pd}$ computed consistently, (ii) does the cluster ground state have $d^n$, $d^{n+1}\underline{L}$ or negative-$\Delta$ character, and (iii) does the placement correlate with measured gaps, Hubbard-band positions in photoemission, or mass enhancements? It is not known to the author of this chapter whether such a systematic comparison exists for kagome compounds; **search arXiv and recent journals before starting**, and reformulate the question if a comparable study exists.

### Plan, step by step
1. **Reference systems first.** For NiO and V$_2$O$_3$, construct Wannier functions for metal $d$ plus ligand $p$ states (a "$dp$ model"). Checkpoint: Wannier bands reproduce DFT within ~10 meV in the fitted window; $\varepsilon_d - \varepsilon_p$ for NiO is a few eV.
2. **Interaction parameters.** cRPA for the $dp$ model (constrained screening excluding $d$-$d$ transitions) gives $U$, $J$ on the metal. Checkpoint: NiO $U$ in the range of several eV (literature values vary with the window; record the window).
3. **Cluster construction.** Build the $\mathrm{MX}_n$ cluster: the five $d$ orbitals plus symmetry-adapted ligand combinations from the Wannier hoppings. Extend Lab 25 part (b) to $10$ $d$ spin-orbitals plus $10$ ligand spin-orbitals ($2^{20}$ Fock space; restrict to fixed $N$ and $S_z$ sectors, sparse Lanczos). Use the full Slater-Kanamori interaction from Chapter 26. Account for double counting: fix $\varepsilon_d$ by matching the DFT $d$ occupancy (one common choice) and test the sensitivity to that choice.
4. **ZSA observables.** Compute $\Delta_{\rm eff}$, $U_{dd}^{\rm eff}$, the cluster gap, $n_d$ of the ground state and of the first removal state, and the $d$- and ligand-resolved spectral functions. Checkpoint: NiO lands in the charge-transfer region with a gap of a few eV and a ligand-dominated first removal state; V$_2$O$_3$ lands in the Mott-Hubbard region.
5. **Kagome compounds.** Repeat 1–4 for FeSn, CoSn, FeGe (metallic; expect "metallic corner" or strongly covalent placements), Nb$_3$Cl$_8$ (cluster Mott; here the "site" is the Nb$_3$ trimer: build the trimer molecular orbitals first and treat them as the $d$ shell).
6. **Validation.** Compare cluster spectra with published photoemission (positions of incoherent features), and the cluster gaps with optical gaps where they exist. For metals, compare $U^{\rm eff}_{dd}/W$ with measured mass enhancements.
7. **Beyond the single cluster.** For one or two compounds, embed the cluster in DFT+DMFT (Chapter 14, 16) to check that the cluster classification predicts the DMFT result.

### What makes it publishable
A consistent ab initio ZSA diagram including kagome and kagome-adjacent compounds alongside well-understood oxides, with error bars from downfolding choices (window, double counting), and at least one non-trivial prediction (e.g. a compound whose first removal state is ligand-dominated, implying hole doping goes to $p$ states, as in cuprates). Figures: the ZSA map with all compounds; cluster spectra versus photoemission; sensitivity of placements to the double-counting choice.

### Risks, controls and how to know you are wrong
- **Double counting** shifts $\varepsilon_d$ and thus $\Delta$ by eV; report results for at least two schemes and show where the classification is robust.
- **cRPA window dependence**: a $dp$-window $U$ is larger than a $d$-only $U$; never mix them.
- **Intermetallic "ligands"** (Sn, Ge) form broad bands; a single symmetry-adapted ligand orbital is a crude approximation. Control: increase the bath with more ligand combinations (Lanczos, Chapter 10) and check convergence of $n_d$.
- **Control system:** if NiO does not come out charge-transfer, the protocol is wrong.

### Starting point in this repository
Extend `code/labs/ch25_mott_physics.py`, part (b): generalise `kanamori_eg` to the full five-orbital Slater-Kanamori form (Chapter 26 lab provides the Kanamori builder), replace the dense diagonalisation by sparse Lanczos in fixed-$(N, S_z)$ sectors, and read $\varepsilon_d$, $\varepsilon_p$, $T_{pd}$ from a Wannier90 `_hr.dat` file instead of the hand-set numbers.

## Further reading

- N. F. Mott, *Metal-Insulator Transitions*, 2nd edition (Taylor & Francis, 1990).
- M. Imada, A. Fujimori and Y. Tokura, "Metal-insulator transitions", *Rev. Mod. Phys.* **70**, 1039 (1998) — the standard review; materials tables and the filling- versus bandwidth-control classification.
- J. Zaanen, G. A. Sawatzky and J. W. Allen, *Phys. Rev. Lett.* **55**, 418 (1985) — the ZSA classification.
- J. Hubbard, *Proc. R. Soc. Lond. A* **276**, 238 (1963) — Hubbard-I.
- W. F. Brinkman and T. M. Rice, *Phys. Rev. B* **2**, 4302 (1970).
- A. Georges, G. Kotliar, W. Krauth and M. J. Rozenberg, *Rev. Mod. Phys.* **68**, 13 (1996) — DMFT and the Mott transition.
- G. Kotliar, E. Lange and M. J. Rozenberg, *Phys. Rev. Lett.* **84**, 5180 (2000) — Landau theory of the Mott end point.
- P. Limelette *et al.*, *Science* **302**, 89 (2003); F. Kagawa, K. Miyagawa and K. Kanoda, *Nature* **436**, 534 (2005) — critical behaviour in V$_2$O$_3$ and $\kappa$-Cl.
- H. Eskes, M. B. J. Meinders and G. A. Sawatzky, *Phys. Rev. Lett.* **67**, 1035 (1991) — spectral-weight transfer.
- K. Kanoda and R. Kato, *Annu. Rev. Condens. Matter Phys.* **2**, 167 (2011) — organic Mott systems.
- P. Fazekas, *Lecture Notes on Electron Correlation and Magnetism* (World Scientific, 1999) — Gutzwiller, Brinkman-Rice and Hubbard-I at textbook level.
