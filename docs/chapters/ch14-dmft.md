# Chapter 14 — Dynamical mean-field theory

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch14-dmft/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch14-dmft/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive why the self-energy becomes local in infinite dimensions (Metzner-Vollhardt scaling) and how a lattice problem maps onto a self-consistent quantum impurity problem (the cavity construction).
    - Write the DMFT equations for any lattice DOS, including the closed form on the Bethe lattice and the kagome DOS with its flat band.
    - Explain how the main impurity solvers work (IPT, ED, CT-QMC, NRG) and when to use which.
    - Understand the DMFT Mott transition: $U_{c1}$, $U_{c2}$, the first-order line, its slope from a Clausius-Clapeyron argument, and the critical end point; read spectral functions with Hubbard bands and a quasiparticle peak.
    - Run working IPT and ED-DMFT codes, reproduce the coexistence region, and set up multi-orbital DMFT.

**Prerequisites:** Chapters [3](ch03-greens-functions.md), [5](ch05-fermi-liquid.md), [6](ch06-hubbard-model.md), [8](ch08-anderson-kondo.md), [13](ch13-slave-particles.md) · **Lab:** `code/labs/ch14_dmft.py` · **Test beds:** Bethe lattice, kagome (flat band), V$_2$O$_3$, SrVO$_3$, organic $\kappa$-salts

Conventions: $\hbar = k_B = 1$; $G(\tau) = -\langle T_\tau c(\tau)c^\dagger(0)\rangle$; $G(i\omega_n) = \int_0^\beta d\tau\, e^{i\omega_n\tau}G(\tau)$ with $\omega_n = (2n+1)\pi/\beta$; Hubbard model $H = \sum_{ij\sigma}t_{ij}c^\dagger_{i\sigma}c_{j\sigma} + U\sum_i n_{i\uparrow}n_{i\downarrow} - \mu\sum_{i\sigma} n_{i\sigma}$ with dispersion $\varepsilon_{\mathbf k}$, $\sum_{\mathbf k}\varepsilon_{\mathbf k} = 0$. At half filling with particle-hole symmetry $\mu = U/2$, and we write $\Sigma = U/2 + \tilde\Sigma$.

---

## 14.1 The limit of infinite dimensions

### 14.1.1 Scaling of the hopping

Take the hypercubic lattice in $d$ dimensions with nearest-neighbour hopping $-t$: $\varepsilon_{\mathbf k} = -2t\sum_{i=1}^d\cos k_i$. For $\mathbf k$ uniformly distributed in the Brillouin zone each $\cos k_i$ has mean zero and variance $\langle\cos^2 k_i\rangle = 1/2$. The $d$ terms are independent, so by the central limit theorem $\varepsilon_{\mathbf k}$ is Gaussian with variance

$$
\langle\varepsilon_{\mathbf k}^2\rangle = 4t^2\cdot d\cdot\frac12 = 2dt^2 .
$$

For the kinetic energy to stay finite (and comparable to $U$) as $d\to\infty$ the hopping must scale as [Metzner and Vollhardt 1989]

$$
t = \frac{t^*}{\sqrt{2d}}, \qquad
\rho(\varepsilon) = \frac{1}{\sqrt{2\pi}\,t^*}\,e^{-\varepsilon^2/(2t^{*2})} .
\tag{14.1}
$$

Any other scaling gives either a trivial (purely atomic) or a trivial (non-interacting) limit. The scaling $t\propto d^{-1/2}$ is the quantum analogue of the classical mean-field scaling $J\propto 1/z$ — with a square root, because the relevant quantity is an amplitude ($t$), not an energy ($J$).

### 14.1.2 Why the self-energy becomes local

The non-interacting propagator between sites $i$ and $j$ at Manhattan distance $\Vert\mathbf R_i - \mathbf R_j\Vert = \ell$ requires at least $\ell$ hops, each contributing a factor $t\propto d^{-1/2}$:

$$
G^0_{ij}\sim d^{-\ell/2}.
$$

The same holds for the interacting $G_{ij}$. Consider a skeleton (bold-line) diagram for $\Sigma_{ij}$, $i\ne j$. The two external vertices sit on different sites, so — because the interaction is local — the diagram must contain at least *three* independent propagator lines connecting site $i$ to site $j$ (the simplest example is the second-order diagram $\Sigma_{ij}(\tau) = -U^2G_{ij}(\tau)G_{ij}(\tau)G_{ji}(-\tau)$). Therefore

$$
\Sigma_{ij}\sim d^{-3\ell/2}.
$$

Now ask whether such a term can matter. It enters physical quantities through sums like $\sum_j\Sigma_{ij}G_{ji}$. There are $\sim d^\ell$ sites at distance $\ell$, so the total contribution scales as

$$
d^{\ell}\cdot d^{-3\ell/2}\cdot d^{-\ell/2} = d^{-\ell}\ \xrightarrow{d\to\infty}\ 0\quad(\ell\ge1).
$$

Only $\ell = 0$ survives [Metzner and Vollhardt 1989; Müller-Hartmann 1989]:

$$
\boxed{\;\Sigma_{ij}(i\omega_n) = \delta_{ij}\,\Sigma(i\omega_n)\qquad\Longleftrightarrow\qquad\Sigma(\mathbf k, i\omega_n) = \Sigma(i\omega_n)\;}
\tag{14.2}
$$

The local self-energy is still a complicated, frequency-dependent object: *time* fluctuations on a site are kept in full, only *spatial* fluctuations are averaged. This is what makes DMFT a "dynamical" mean-field theory, and why it can describe the Mott transition, quasiparticles and Hubbard bands at the same time.

!!! note "Exact in infinite dimensions, approximate otherwise"
    In finite $d$, Eq. (14.2) is an approximation that neglects $\mathbf k$-dependence of $\Sigma$. It becomes better with larger coordination: 3D cubic ($z=6$), fcc ($z=12$), and frustrated lattices with many neighbours. It is worst in 1D and in 2D near ordering instabilities. Chapter [15](ch15-beyond-dmft.md) quantifies this.

---

## 14.2 The cavity construction and the impurity model

### 14.2.1 Effective action of one site

Write the partition function as a path integral over Grassmann fields and single out site $0$. Split the action into $S = S_0 + \Delta S + S^{(0)}$, where $S_0$ is the action of site $0$ alone, $\Delta S = \int_0^\beta d\tau\sum_{i\sigma}(t_{i0}\bar c_{i\sigma}c_{0\sigma} + t_{0i}\bar c_{0\sigma}c_{i\sigma})$ couples it to the rest, and $S^{(0)}$ is the action of the lattice with site $0$ removed (the *cavity*). Integrating out all $c_{i\ne0}$ means averaging $e^{-\Delta S}$ over the cavity:

$$
\int\prod_{i\ne0}\mathcal D[\bar c_i c_i]\,e^{-S^{(0)}-\Delta S} = Z^{(0)}\,\langle e^{-\Delta S}\rangle_{(0)} = Z^{(0)}\exp\Big[\sum_{n\ge1}\frac{(-1)^n}{n!}\langle\Delta S^n\rangle_{(0),\text{conn}}\Big].
$$

$\Delta S$ is linear in the cavity fields $\eta_i \equiv t_{i0}c_{0}$ (the "source" on site $i$). The term of order $2n$ in the sources involves the connected $2n$-point cavity Green's function $G^{(0)}_{i_1\dots j_n}$ multiplied by $2n$ hoppings. With $t\propto d^{-1/2}$ and the sums over $i_1\dots j_n$, the $n=1$ (quadratic) term is $O(1)$ while all $n\ge2$ connected terms vanish as $d\to\infty$ (they need the external points of a connected $2n$-point function to be mutually close, which costs extra powers of $d^{-1/2}$). We are left with a Gaussian coupling:

$$
S_{\text{eff}}[\bar c_0, c_0] = -\int_0^\beta\!\!d\tau\int_0^\beta\!\!d\tau'\sum_\sigma\bar c_{0\sigma}(\tau)\,\mathcal G_0^{-1}(\tau-\tau')\,c_{0\sigma}(\tau') + U\int_0^\beta d\tau\,n_{0\uparrow}(\tau)n_{0\downarrow}(\tau),
\tag{14.3}
$$

$$
\mathcal G_0^{-1}(i\omega_n) = i\omega_n + \mu - \sum_{ij}t_{0i}t_{0j}\,G^{(0)}_{ij}(i\omega_n).
\tag{14.4}
$$

$\mathcal G_0$ is the *Weiss field* (or cavity Green's function): it plays the role of the effective field in classical mean-field theory, but it is a function of frequency.

### 14.2.2 From the cavity to the lattice: the general self-consistency

For a general lattice we need $G^{(0)}_{ij}$ in terms of the full lattice Green's function. For a Gaussian (or, in $d=\infty$, for the relevant quadratic part) theory the cavity propagator obeys

$$
G^{(0)}_{ij} = G_{ij} - \frac{G_{i0}G_{0j}}{G_{00}} .
\tag{14.5}
$$

(Removing site $0$ is equivalent to sending its on-site energy to infinity; Dyson's equation for that local perturbation gives Eq. (14.5).) Write the lattice Green's function with the local self-energy, $G(\mathbf k, i\omega_n) = 1/(\zeta - \varepsilon_{\mathbf k})$, $\zeta \equiv i\omega_n + \mu - \Sigma(i\omega_n)$, and define the local Green's function

$$
G_{loc}(i\omega_n) = \frac1N\sum_{\mathbf k}\frac{1}{\zeta - \varepsilon_{\mathbf k}} = \int d\varepsilon\,\frac{\rho(\varepsilon)}{\zeta-\varepsilon} .
\tag{14.6}
$$

Now evaluate the three sums that appear when Eq. (14.5) is inserted in Eq. (14.4). Using $t_{0i} = \frac1N\sum_{\mathbf k}\varepsilon_{\mathbf k}e^{i\mathbf k\cdot(\mathbf R_0 - \mathbf R_i)}$:

$$
\sum_{i}t_{0i}G_{i0} = \frac1N\sum_{\mathbf k}\varepsilon_{\mathbf k}G(\mathbf k) ,\qquad
\sum_{ij}t_{0i}t_{0j}G_{ij} = \frac1N\sum_{\mathbf k}\varepsilon^2_{\mathbf k}G(\mathbf k).
$$

Use $\varepsilon G = \zeta G - 1$ repeatedly:

$$
\frac1N\sum_{\mathbf k}\varepsilon_{\mathbf k}G = \zeta G_{loc} - 1,
\qquad
\frac1N\sum_{\mathbf k}\varepsilon^2_{\mathbf k}G = \frac1N\sum_{\mathbf k}\varepsilon_{\mathbf k}(\zeta G - 1) = \zeta(\zeta G_{loc}-1),
$$

where we used $\sum_{\mathbf k}\varepsilon_{\mathbf k} = 0$. Therefore

$$
\sum_{ij}t_{0i}t_{0j}G^{(0)}_{ij} = \zeta(\zeta G_{loc}-1) - \frac{(\zeta G_{loc}-1)^2}{G_{loc}}
= (\zeta G_{loc} - 1)\left[\zeta - \frac{\zeta G_{loc}-1}{G_{loc}}\right] = \zeta - \frac{1}{G_{loc}} .
$$

Inserting in Eq. (14.4), $\mathcal G_0^{-1} = i\omega_n + \mu - \zeta + G_{loc}^{-1}$, i.e.

$$
\boxed{\;\mathcal G_0^{-1}(i\omega_n) = \Sigma(i\omega_n) + G_{loc}^{-1}(i\omega_n)\;}
\tag{14.7}
$$

Combined with the impurity Dyson equation $\Sigma = \mathcal G_0^{-1} - G_{imp}^{-1}$ this says simply $G_{imp} = G_{loc}$: **the impurity Green's function must equal the local lattice Green's function computed with the impurity self-energy.**

### 14.2.3 The Anderson impurity model

The action (14.3) is that of an Anderson impurity model (Chapter [8](ch08-anderson-kondo.md)) whose bath is fixed by $\mathcal G_0$. Writing

$$
\mathcal G_0^{-1}(i\omega_n) = i\omega_n + \mu - \Delta(i\omega_n),\qquad
\Delta(i\omega_n) = \sum_l\frac{V_l^2}{i\omega_n - \varepsilon_l}
\;\;\Big(\text{or } \int d\omega'\frac{-\tfrac1\pi\mathrm{Im}\Delta(\omega')}{i\omega_n - \omega'}\Big),
\tag{14.8}
$$

the impurity model is $H_{AIM} = \sum_{l\sigma}\varepsilon_l a^\dagger_{l\sigma}a_{l\sigma} + \sum_{l\sigma}V_l(a^\dagger_{l\sigma}c_\sigma + \text{h.c.}) + U n_\uparrow n_\downarrow - \mu n$. Integrating out the bath $a_l$ reproduces Eq. (14.3). The physical picture: the rest of the lattice acts on site 0 as a *self-consistently determined* electron reservoir. If the reservoir has states at $\varepsilon_F$, the local moment is screened (Kondo physics, Chapter 8) and a quasiparticle peak forms; if the self-consistency empties the reservoir at low energy, the site is a free moment and the system is a Mott insulator.

### 14.2.4 The DMFT loop

1. Start from a guess for $\Sigma(i\omega_n)$ (0 for a metal, $U^2/(4i\omega_n)$ for an insulator).
2. Compute $G_{loc}$ from Eq. (14.6).
3. Weiss field: $\mathcal G_0^{-1} = \Sigma + G_{loc}^{-1}$, equivalently $\Delta = i\omega_n + \mu - \Sigma - G_{loc}^{-1}$.
4. Solve the impurity problem: $G_{imp}$, then $\Sigma_{new} = \mathcal G_0^{-1} - G_{imp}^{-1}$.
5. Mix and iterate until $G_{imp} = G_{loc}$ within tolerance; adjust $\mu$ if the density is fixed.

---

## 14.3 The Bethe lattice

On a Bethe lattice with coordination $z\to\infty$ and hopping $t/\sqrt z$, removing site $0$ disconnects the tree into $z$ branches. Then $G^{(0)}_{ij} = 0$ for neighbours $i\neq j$ of site 0 (they are in different branches), and $G^{(0)}_{ii}$ equals the local Green's function $G$ (removing one neighbour out of $z\to\infty$ does not change it). Eq. (14.4) becomes

$$
\sum_{i}\frac{t^2}{z}G^{(0)}_{ii} = t^2 G
\quad\Longrightarrow\quad
\boxed{\;\Delta(i\omega_n) = t^2 G(i\omega_n),\qquad \mathcal G_0^{-1} = i\omega_n + \mu - t^2 G\;}
\tag{14.9}
$$

At $U=0$, $G = 1/(i\omega_n + \mu - t^2G)$ is a quadratic equation, $t^2G^2 - \zeta G + 1 = 0$, with solution

$$
G(\zeta) = \frac{\zeta - \sqrt{\zeta^2-4t^2}}{2t^2},\qquad \rho_0(\varepsilon) = \frac{1}{2\pi t^2}\sqrt{4t^2-\varepsilon^2} = \frac{2}{\pi D^2}\sqrt{D^2-\varepsilon^2},\quad D = 2t,
\tag{14.10}
$$

where the branch of the square root is chosen so that $G\sim1/\zeta$ at large $\vert\zeta\vert$ and $\mathrm{Im}\,G<0$ for $\mathrm{Im}\,\zeta>0$ (in code, $\sqrt{\zeta-D}\sqrt{\zeta+D}$ gives the right branch everywhere in the upper half plane). The semicircular DOS is the "standard model" of DMFT. The self-consistency (14.9) holds for *any* $U$, which removes the $\mathbf k$-sum entirely: this is why the Bethe lattice is the cheapest test bed.

---

## 14.4 Impurity solvers

### 14.4.1 Iterated perturbation theory (IPT)

At half filling, IPT [Georges and Kotliar 1992; Zhang, Rozenberg and Kotliar 1993] uses second-order perturbation theory in $U$ *with respect to the Weiss field* (not the full $G$):

$$
\tilde\Sigma(\tau) = -U^2\,\mathcal G_0(\tau)\,\mathcal G_0(\tau)\,\mathcal G_0(-\tau) = U^2\,\mathcal G_0(\tau)^3,
\tag{14.11}
$$

where we used particle-hole symmetry, $\mathcal G_0(-\tau) = -\mathcal G_0(\beta-\tau) = -\mathcal G_0(\tau)$. The Hartree term $U/2$ cancels $\mu = U/2$, so $\mathcal G_0^{-1} = i\omega_n - t^2G$ on the Bethe lattice.

**Why IPT works at strong coupling.** In the atomic limit ($t\to0$) the Weiss field is $\mathcal G_0(i\omega_n) = 1/i\omega_n$, so $\mathcal G_0(\tau) = -1/2$ for $0<\tau<\beta$. Then

$$
\tilde\Sigma(\tau) = U^2\left(-\tfrac12\right)^3 = -\frac{U^2}{8},\qquad
\tilde\Sigma(i\omega_n) = -\frac{U^2}{8}\int_0^\beta e^{i\omega_n\tau}d\tau = -\frac{U^2}{8}\,\frac{e^{i\omega_n\beta}-1}{i\omega_n} = \frac{U^2}{4\,i\omega_n},
$$

since $e^{i\omega_n\beta} = -1$. The impurity Green's function is

$$
G = \frac{1}{i\omega_n - \frac{U^2}{4i\omega_n}} = \frac12\left[\frac{1}{i\omega_n - U/2} + \frac{1}{i\omega_n + U/2}\right],
\tag{14.12}
$$

the *exact* atomic Green's function. So IPT is exact at $U\to0$ (by construction) and at $t\to0$, and it also gets the leading high-frequency tail $\tilde\Sigma\to U^2/(4i\omega_n)$ right. It interpolates between the two limits remarkably well for the half-filled Bethe lattice; away from half filling a modified IPT is needed, with less control.

### 14.4.2 Exact diagonalisation (ED)

Represent the bath by a few levels, Eq. (14.8) with $N_b\sim 4$-$10$ (single orbital) [Caffarel and Krauth 1994]. Fit $(\varepsilon_l, V_l)$ to $\Delta(i\omega_n)$ on the Matsubara axis (a fictitious $\beta$ at $T=0$), solve the finite AIM by full diagonalisation or Lanczos, and compute $G_{imp}$ from the Lehmann representation:

$$
G_{imp}(i\omega_n) = \frac1Z\sum_{mn}\vert\langle m\vert c^\dagger\vert n\rangle\vert^2\,\frac{e^{-\beta E_n}+e^{-\beta E_m}}{i\omega_n - (E_m-E_n)} .
\tag{14.13}
$$

Strengths: any interaction, real frequencies directly (poles), $T=0$ accessible, no sign problem. Weaknesses: the bath is discrete, so spectra are a set of poles; the fit is ill-conditioned for low-energy features (Kondo scale smaller than the level spacing); cost grows exponentially with $N_b$ and with the number of orbitals.

### 14.4.3 Continuous-time quantum Monte Carlo (CT-QMC)

Expand the partition function in powers of the hybridisation (CT-HYB) or of the interaction (CT-INT, CT-AUX) and sample the diagrams stochastically [Gull *et al.* 2011]. In CT-HYB the weight of a configuration is a product of a determinant of hybridisation functions and a trace over the local Hilbert space, so arbitrary local interactions (Slater, Kanamori with spin flip) are treated exactly; the expansion order grows roughly like $\beta$ times the kinetic energy, which makes the strong-coupling regime *cheaper*. Strengths: numerically exact (statistical errors only), continuous bath, multi-orbital. Weaknesses: finite temperature only, imaginary axis (real-frequency spectra require ill-posed analytic continuation, Chapter [3](ch03-greens-functions.md)), a sign problem for off-diagonal hybridisations (spin-orbit coupling, low symmetry, clusters).

### 14.4.4 Numerical renormalisation group (NRG)

Discretise the bath logarithmically, $\varepsilon\sim\pm\Lambda^{-n}$, map it onto a Wilson chain with exponentially decreasing hoppings, and diagonalise iteratively, keeping the lowest states at each step [Bulla, Costi and Pruschke 2008]. Strengths: real frequencies at $T = 0$ and low $T$, exponentially fine resolution near $\omega = 0$ (Kondo scales, quasiparticle peaks close to the Mott transition). Weaknesses: poor resolution at high energy (Hubbard bands are broadened), cost grows rapidly with the number of orbitals (three-orbital problems are possible with symmetries; five orbitals are very hard).

| Solver | Exact? | Axis | $T$ | Interactions | Multi-orbital | Main weakness |
|---|---|---|---|---|---|---|
| IPT | no | real or Matsubara | any | Hubbard, half filling best | no | uncontrolled off half filling |
| ED | yes for finite bath | both | $T=0$ and low $T$ | any | 2-3 orbitals | bath discretisation |
| CT-HYB | yes (stat. errors) | Matsubara | $T>0$ | any local | yes (up to 5-7 orbitals with symmetries) | analytic continuation, sign problem |
| NRG | yes for log bath | real | $T\ge0$ | any | 1-3 orbitals | high-energy resolution |

---

## 14.5 The Mott transition in DMFT

### 14.5.1 The phase diagram

For the half-filled paramagnetic Hubbard model with semicircular DOS (magnetic order suppressed, as appropriate for frustrated lattices or as a reference), DMFT gives [Georges, Kotliar, Krauth and Rozenberg 1996]:

* a **metal** with a quasiparticle peak of width $\sim ZD$ and Hubbard bands at $\pm U/2$ for $U < U_{c2}(T)$;
* an **insulator** with a gap $\sim U - 2D$ (at large $U$) for $U > U_{c1}(T)$;
* a **coexistence region** $U_{c1}(T) < U < U_{c2}(T)$ in which both solutions exist; the thermodynamically stable one is the one with lower free energy, so the transition is first order along a line $U_c(T)$ inside the coexistence region;
* a **critical end point** $(U^*, T^*)$ where the coexistence region closes; above $T^*$ there is a crossover between a bad metal and a bad insulator.

At $T = 0$, accurate solvers (NRG, ED with large baths, QMC extrapolations) give $U_{c2}\approx 2.9$-$3.0\,D$ and $U_{c1}\approx 2.4$-$2.5\,D$, and the end-point temperature is of order $10^{-2}D$ [Bulla 1999; Georges *et al.* 1996]. IPT reproduces the topology with somewhat larger values. Our lab, at $T = 0.01D$, finds the metallic solution up to $U_{c2}(T)\approx3.25D$ and the insulating one down to $U_{c1}(T)\approx2.60D$.

![IPT hysteresis](../figures/ch14/ipt_hysteresis.png)

### 14.5.2 The slope of the first-order line (Clausius-Clapeyron)

The grand potential per site $\Omega(T,U)$ satisfies $d\Omega = -S\,dT + \langle n_\uparrow n_\downarrow\rangle\,dU$ (at fixed $\mu - U/2$), since $\partial\Omega/\partial U = \langle n_\uparrow n_\downarrow\rangle \equiv \mathcal D_{occ}$ by Hellmann-Feynman. Along the first-order line the metal (M) and insulator (I) have equal $\Omega$, so $d\Omega_M = d\Omega_I$:

$$
-S_M\,dT + \mathcal D_M\,dU = -S_I\,dT + \mathcal D_I\,dU
\quad\Longrightarrow\quad
\boxed{\;\frac{dU_c}{dT} = \frac{S_M - S_I}{\mathcal D_M - \mathcal D_I}\;}
\tag{14.14}
$$

The metal has more double occupancy, $\mathcal D_M>\mathcal D_I$ (lab at $T=0.01D$, $U = 2.8D$: $0.0456$ vs $0.0250$). At low $T$ the paramagnetic DMFT insulator carries the entropy $\ln 2$ of free local moments while the metal's entropy is $\sim\gamma T\to0$. Hence $dU_c/dT<0$: **heating favours the insulator** — the electronic analogue of the Pomeranchuk effect in $^3$He. This is the DMFT explanation of the shape of the V$_2$O$_3$ phase diagram (the paramagnetic metal-insulator line bends to lower pressure at higher temperature) and of the reentrant behaviour seen in organic Mott systems. Near the end point, the double occupancy (or the conductivity) plays the role of an Ising order parameter [Kotliar, Lange and Rozenberg 2000]; critical behaviour of this kind has been measured in Cr-doped V$_2$O$_3$ [Limelette *et al.* 2003] and in $\kappa$-(BEDT-TTF)$_2$Cu[N(CN)$_2$]Cl [Kagawa, Miyagawa and Kanoda 2005].

!!! warning "Common mistake"
    The antiferromagnetic DMFT solution on a bipartite lattice is insulating at *any* $U$ at low $T$ (Slater mechanism, Chapter [9](ch09-mean-field.md)). The Mott transition discussed here is the *paramagnetic* one; it is physical when frustration (triangular, kagome, fcc, or the organics' anisotropic triangular lattice) suppresses order, or above the Néel temperature.

### 14.5.3 Why the transition is first order in DMFT but continuous in the GA

In the GA (Chapter [13](ch13-slave-particles.md)) the insulator is a set of frozen, free spins with zero energy: it has no way to lower its energy below that of the metal, so it takes over only when the metal itself reaches $Z = 0$ at $U_c$, and the transition is continuous. In DMFT the insulator is a dynamical object: virtual hopping to the self-consistent bath (the local version of superexchange, $\sim t^2/U$) lowers its energy, and at $T>0$ its local moments carry entropy. Both stabilise the insulating solution already below $U_{c2}$, which opens the coexistence window. At $T = 0$ the energies of the two solutions approach each other as $U	o U_{c2}$, and the $T = 0$ transition takes place at $U_{c2}$, where the quasiparticle weight of the metal vanishes.

---

## 14.6 Spectral functions

### 14.6.1 The three-peak structure and Luttinger pinning

The real-frequency IPT spectra of the lab show (figure below): at $U = D$ a renormalised semicircle; at $U = 2$-$3D$ a narrow quasiparticle peak at $\omega = 0$ flanked by Hubbard bands near $\pm U/2$; at $U = 4D$ a gap.

![IPT spectral functions](../figures/ch14/ipt_spectra.png)

The height of the quasiparticle peak is fixed. At $T=0$ in a Fermi liquid $\mathrm{Im}\tilde\Sigma(\omega\to0) = 0$, and particle-hole symmetry gives $\mathrm{Re}\tilde\Sigma(0) = 0$. Then $\zeta(\omega = 0) = 0 + i0^+$ — the *same* as for $U = 0$ — and

$$
G_{loc}(\omega = 0) = \int d\varepsilon\frac{\rho_0(\varepsilon)}{0^+ i - \varepsilon}
\quad\Longrightarrow\quad
\boxed{\;A(\omega=0) = \rho_0(0)\;}
\tag{14.15}
$$

for any $U<U_{c2}$: the *Luttinger pinning* of the local spectral function. Away from particle-hole symmetry the same argument gives $A(0) = \rho_0(\mu - \mathrm{Re}\Sigma(0))$, the DMFT form of Luttinger's theorem. The lab prints $\pi D A(0)/2 = 0.980$ for $U = 1, 2, 2.5, 3D$ (the 2% deficit is the broadening $\eta = 0.02D$ used on the real axis). Since $A(0)$ is pinned while the peak *width* is $\sim ZD$, the quasiparticle peak carries weight $\sim Z$ and the rest, $1-Z$, is transferred to the Hubbard bands. The sum rule $\int A = 1$ is satisfied to better than $1\%$ in the lab.

### 14.6.2 Quasiparticle weight

From the real axis, $Z = [1 - \partial_\omega\mathrm{Re}\Sigma(\omega)\vert_{0}]^{-1}$; on the Matsubara axis the standard estimator is $Z\approx[1 - \mathrm{Im}\Sigma(i\omega_0)/\omega_0]^{-1}$, accurate when $\omega_0 = \pi T\ll ZD$. The lab (real axis, $T=0$) gives $Z = 0.751, 0.369, 0.224, 0.112$ for $U = 1, 2, 2.5, 3D$; on the Matsubara axis at $T = 0.01D$, $Z = 0.346$ at $U = 2D$ and $0.071$ at $U = 3D$. The difference near the transition is a temperature effect: at $T = 0.01D$ the coherence scale $ZD$ is no longer much larger than $\pi T$.

!!! example "Kagome check"
    In real kagome metals the relevant $Z$ is orbital dependent and the relevant "$D$" is the width of the bands that cross $\varepsilon_F$, not the total bandwidth. A partially filled flat band has no width of its own, so DMFT's statement "Hubbard bands at $\pm U/2$ when $U\gg W$" must be applied to the flat-band manifold with $W_{flat}\approx0$: even moderate $U$ produces strong incoherence there (Section 14.7).

---

## 14.7 DMFT for a real lattice DOS: kagome and its flat band

For a lattice with several equivalent sites per cell (kagome: three sites, related by the $C_3$ symmetry) and a site-independent local self-energy, the matrix lattice Green's function is

$$
\hat G(\mathbf k, i\omega_n) = \left[\zeta\,\hat 1 - \hat h(\mathbf k)\right]^{-1},\qquad \zeta = i\omega_n + \mu - \Sigma(i\omega_n),
$$

and the local Green's function on any site is $G_{loc} = \frac{1}{3N}\sum_{\mathbf k}\mathrm{Tr}\,\hat G(\mathbf k) = \int d\varepsilon\,\rho(\varepsilon)/(\zeta - \varepsilon)$ with $\rho$ the *per-site* DOS. For the kagome lattice (scslib convention, $t>0$),

$$
\rho(\varepsilon) = \frac13\,\delta(\varepsilon - 2t) + \rho_{disp}(\varepsilon),\qquad
G_{loc}(\zeta) = \frac{1/3}{\zeta - 2t} + \int d\varepsilon\frac{\rho_{disp}(\varepsilon)}{\zeta-\varepsilon} .
\tag{14.16}
$$

Two consequences:

1. **The flat band is renormalised only by the local self-energy.** Its quasiparticle energy solves $\omega + \mu - \mathrm{Re}\Sigma(\omega) = 2t$ and its lifetime is set by $\mathrm{Im}\Sigma(\omega)$ at that energy. There is no kinetic energy to renormalise, so "$Z$" for the flat band only rescales the weight of a dispersionless feature. When the flat band is at $\varepsilon_F$, $\mathrm{Im}\Sigma$ there is controlled by the incoherent local dynamics: flat-band electrons are the first to become incoherent.
2. **The hybridisation function inherits the flat-band pole.** $\Delta = \zeta - 1/G_{loc}$: near $\zeta = 2t$, $G_{loc}$ diverges and $\Delta\to\zeta$, i.e. the bath sees the flat band as a sharp feature. ED fits need a bath level near the flat-band energy; CT-HYB handles it automatically.

What single-site DMFT does *not* capture on kagome: the sublattice interference that makes van Hove states at M live on one sublattice (pure "p-type" and "m-type" van Hove points), the compact localised states, and any $\mathbf q\neq0$ ordering tendency (charge bond order in AV$_3$Sb$_5$, Chapters [17](ch17-rpa-instabilities.md) and [19](ch19-density-waves.md)). These need cluster or diagrammatic extensions (Chapter 15).

The lab runs ED-DMFT with the exact kagome DOS (600-bin histogram from a $60\times60$ $\mathbf k$ mesh, flat-band bin weight $0.3343$) at half filling ($n = 1$; at $U = 0$ the Fermi level would lie at $0.47t$, inside the middle band between the upper van Hove energy $0$, reached at $n = 5/6$, and the flat band at $2t$, which starts to fill at $n = 4/3$; the lower van Hove energy $-2t$ corresponds to $n = 1/2$) for $U = 6t$ and $\beta = 20/t$. It converges to $n = 0.9984$ with $\mu = 3.294t$, $\mathrm{Re}\Sigma(i\omega_0) - Un/2 = -0.183t$, $Z\approx0.53$ (first-Matsubara estimate) and double occupancy $0.1277$. The broadened impurity spectrum (right panel) shows how a four-site bath represents the kagome DOS: coarse but with the right overall structure, and with weight moved to $\pm U/2$-like features.

![Kagome ED-DMFT](../figures/ch14/kagome_ed_dmft.png)

---

## 14.8 Multi-orbital DMFT (outline)

For $M$ correlated orbitals per site (a $t_{2g}$ shell, the V $d$ manifold of CsV$_3$Sb$_5$, the Fe $d$ manifold of FeGe), all objects become $M\times M$ matrices in orbital (and spin) space:

$$
\hat G_{loc}(i\omega_n) = \frac1N\sum_{\mathbf k}\hat P\left[(i\omega_n + \mu)\hat 1 - \hat H(\mathbf k) - \hat P^\dagger\hat\Sigma(i\omega_n)\hat P\right]^{-1}\hat P^\dagger,
\qquad \hat\Delta = (i\omega_n+\mu)\hat 1 - \hat\varepsilon_{loc} - \hat\Sigma - \hat G_{loc}^{-1},
\tag{14.17}
$$

where $\hat H(\mathbf k)$ may contain uncorrelated orbitals (ligand $p$ states) and $\hat P$ projects onto the correlated subspace (Wannier functions, Chapter [16](ch16-ab-initio-downfolding.md)); $\hat\varepsilon_{loc}$ is the local one-body part (crystal field). The impurity problem has a matrix hybridisation and a full local interaction (Kanamori or Slater with $U$, $J$ from cRPA, Chapter 16), and in DFT+DMFT a double-counting correction. The solver of choice is CT-HYB; for weak-to-moderate coupling or quick scans, RISB/slave spins (Chapter 13) give the same $Z$ trends at a fraction of the cost.

Physics that appears only in multi-orbital DMFT: Hund's metals with spin-freezing and very small coherence scales (Sr$_2$RuO$_4$, iron pnictides, Chapter [26](ch26-hunds-metals.md)); orbital-selective Mott physics; orbital polarisation enhanced by correlations (V$_2$O$_3$); spin-state transitions. The canonical benchmark is SrVO$_3$: one electron in a $t_{2g}$ manifold, with DFT+DMFT reproducing the observed mass enhancement (roughly a factor of two) and a lower Hubbard band seen in photoemission. For kagome metals, multi-orbital DMFT studies report moderate, orbital-dependent renormalisations in AV$_3$Sb$_5$ and stronger correlation effects in flat-band Fe/Co compounds; consult the current literature for specific numbers.

---

## 14.9 Worked examples

### Worked example 14.1 — Semicircular DOS from the Bethe lattice

From Eq. (14.9) at $U=0$: $G = 1/(\zeta - t^2 G)$. Multiply by the denominator: $t^2G^2 - \zeta G + 1 = 0$, so $G = [\zeta\pm\sqrt{\zeta^2-4t^2}]/(2t^2)$. For $\vert\zeta\vert\to\infty$ we need $G\to1/\zeta$; expanding $\sqrt{\zeta^2-4t^2} = \zeta - 2t^2/\zeta + \dots$, the minus sign gives $G\approx(2t^2/\zeta)/(2t^2) = 1/\zeta$. ✓ On the real axis inside the band, $\zeta = \omega + i0^+$, $\vert\omega\vert<2t$: $\sqrt{\omega^2-4t^2} = i\sqrt{4t^2-\omega^2}$ (branch with positive imaginary part, so that $\mathrm{Im}\,G<0$), giving $\rho_0(\omega) = -\mathrm{Im}G/\pi = \sqrt{4t^2-\omega^2}/(2\pi t^2)$. With $D = 2t$ this is Eq. (14.10); its integral is $\frac{1}{2\pi t^2}\cdot\frac{\pi(2t)^2}{2} = 1$. ✓

### Worked example 14.2 — The coexistence window from the lab

Reading the lab's table at $T = 0.01D$: at $U = 2.6D$ the upward sweep gives $Z = 0.1673$, $\mathcal D_{occ} = 0.0569$, $-\mathrm{Im}G(i\omega_0) = 1.66$ (metal, close to the pinned value $2/D$) while the downward sweep gives $Z = 0.0017$, $\mathcal D_{occ} = 0.0292$, $-\mathrm{Im}G(i\omega_0) = 0.056$ (insulator). Both are converged DMFT solutions at the same $(U,T)$. Using Eq. (14.14) with $S_I - S_M\approx\ln 2$ (the metal's entropy at $T = 0.01D$ is small) and $\mathcal D_M - \mathcal D_I\approx0.02$ near $U = 2.8D$ gives $dU_c/dT\approx-\ln2/0.02\approx-35$: an increase of $T$ by $0.001D$ lowers $U_c$ by about $0.035D$. This sensitivity is why the coexistence region shrinks quickly with temperature and closes at a $T^*$ of order $10^{-2}D$.

---

## Lab 14 — IPT and ED dynamical mean-field theory

Run:

```bash
python3 code/labs/ch14_dmft.py
```

Runtime: about 25 s (single core). The script has four parts.

**A. Matsubara IPT** with $\beta = 100/D$, 600 Matsubara frequencies and a 2400-interval $\tau$ grid. The transforms are written out explicitly: $G(i\omega_n)\to G(\tau)$ with the $1/i\omega_n$ tail subtracted analytically, and $\Sigma(\tau)\to\Sigma(i\omega_n)$ with Filon (piecewise-linear) weights, both checked against an exactly solvable single level (errors $4.7\times10^{-4}$ and $1.5\times10^{-5}$). Checks: $U = 0$ is reproduced exactly and $1-Z\propto U^2$ at weak coupling (ratio $3.88$ for $U = 0.4$ vs $0.2$). Then two sweeps in $U$ produce the hysteresis figure above:

```text
   U     Z_up    Z_down   d_up    d_down   -ImG(iw0)_up  -ImG(iw0)_down
  2.40  0.2218  0.2218   0.0691  0.0691    1.7367        1.7367
  2.60  0.1673  0.0017   0.0569  0.0292    1.6595        0.0556
  3.00  0.0710  0.0007   0.0351  0.0224    1.3021        0.0232
  3.40  0.0005  0.0005   0.0191  0.0191    0.0154        0.0154
metal (from below) disappears at U_c2(T) ~ 3.25 D; insulator (from above) disappears at U_c1(T) ~ 2.60 D
```

**B. Real-axis IPT at $T=0$** on an 8001-point grid, with convolutions by FFT and the Kramers-Kronig transform by a Hilbert transform. One numerical lesson is built in: without enforcing particle-hole symmetry $G(-\omega) = -G(\omega)^*$ at each iteration, an antisymmetric numerical mode grows slowly and drives a perfectly good metal at $U = 2D$ into the insulator after about 300 iterations. Symmetrising removes it. The $U = 4D$ panel shows a very narrow spike exactly at $\omega = 0$; it is an artefact of the broadening $\eta$ (the insulator's self-energy pole at $\omega = 0$ is smeared over $\sim\eta$), carries only $0.011$ of weight within $\vert\omega\vert<0.2D$, and shrinks as $\eta\to0$.

**C. ED-DMFT** with four bath sites (particle-hole symmetric parametrisation), finite-temperature Lehmann representation, bath fitted on the first $\approx190$ Matsubara frequencies. Checks: atomic limit and $U=0$ resolvent to $10^{-10}$. Comparison with IPT at $\beta = 100$:

```text
   U    Z_ED     Z_IPT    d_ED     d_IPT
  1.0  0.7256   0.7395   0.1666   0.1695
  2.0  0.2642   0.3457   0.0844   0.0953
  2.5  0.0715   0.1940   0.0391   0.0629
  3.0  0.0007   0.0710   0.0154   0.0351
  3.5  0.0004   0.0004   0.0110   0.0186
```

![ED vs IPT](../figures/ch14/ed_vs_ipt.png)

At weak coupling the two agree; near the transition they do not. With only four bath sites ED cannot represent a quasiparticle peak much narrower than its level spacing, so the four-site ED metal collapses earlier (between $U = 2.5$ and $3D$); IPT is itself approximate. Neither is the exact DMFT answer — that is what CT-QMC or NRG would provide.

**D. Kagome ED-DMFT** at half filling, $U = 6t$, $\beta = 20/t$, with a general (8-parameter) bath and $\mu$ adjusted on the fly to reach $n = 1$; numbers quoted in Section 14.7.

Try this:

1. Lower the temperature in part A to $\beta = 200$ and watch the coexistence window widen; raise it to $\beta = 30$ and find where the hysteresis disappears (an estimate of $T^*$ within IPT).
2. In part C, use six bath sites (`AIM_ED(6)`, adapt the symmetric parametrisation) and see how much of the ED-IPT discrepancy at $U = 2.5D$ is a bath-size effect.
3. In part D, change $\mu$ to fill the kagome flat band partially ($n\approx1.5$ for $t>0$) and compare $\mathrm{Im}\Sigma(i\omega_n)$ with the half-filled case. Is the flat-band metal more incoherent at the same $U$?

---

## Quiz

**Q1 (single answer).** The hopping must scale as $t\propto d^{-1/2}$ in infinite dimensions because:

- **A.** the bandwidth must vanish
- **B.** the kinetic energy (variance of $\varepsilon_{\mathbf k}$, $2dt^2$) must stay finite
- **C.** the Fermi surface must be preserved
- **D.** Luttinger's theorem requires it

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\langle\varepsilon_{\mathbf k}^2\rangle = 2dt^2$ by the central limit theorem.
    2. Finite and non-zero only for $t\propto d^{-1/2}$.
    3. A would make the problem trivially atomic; C and D are unrelated to the scaling.

**Q2 (multiple answers).** In infinite dimensions:

- **A.** $\Sigma(\mathbf k, i\omega_n)$ is independent of $\mathbf k$.
- **B.** $\Sigma$ is independent of frequency.
- **C.** Two-particle vertices are also purely local (in the irreducible channel).
- **D.** $G(\mathbf k, i\omega_n)$ is independent of $\mathbf k$.

??? success "Answer and line-by-line reasoning"
    **A and C.**

    1. A: Eq. (14.2).
    2. B is false: the frequency dependence is the whole point of DMFT.
    3. C: the same power counting makes the irreducible vertex local; susceptibilities still depend on $\mathbf q$ through the bubbles (Chapter 15).
    4. D is false: $G(\mathbf k) = 1/(\zeta - \varepsilon_{\mathbf k})$ depends on $\mathbf k$ through $\varepsilon_{\mathbf k}$.

**Q3 (single answer).** The DMFT self-consistency condition is:

- **A.** $\Sigma_{imp} = \Sigma_{lattice}(\mathbf k_F)$
- **B.** $G_{imp}(i\omega_n) = \frac1N\sum_{\mathbf k}[i\omega_n + \mu - \varepsilon_{\mathbf k} - \Sigma_{imp}(i\omega_n)]^{-1}$
- **C.** $\mathcal G_0 = G_{imp}$
- **D.** $\Delta(i\omega_n) = 0$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (14.7) with $\Sigma = \mathcal G_0^{-1} - G_{imp}^{-1}$ is equivalent to $G_{imp} = G_{loc}[\Sigma_{imp}]$.
    2. C would mean $\Sigma = 0$.
    3. D would isolate the impurity (atomic limit).

**Q4 (single answer).** On the Bethe lattice the hybridisation function is:

- **A.** $\Delta = t^2\mathcal G_0$
- **B.** $\Delta = t^2 G$
- **C.** $\Delta = t\,G$
- **D.** $\Delta = t^2/G$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (14.9): the cavity Green's function of a neighbour equals the full local $G$ for $z\to\infty$.
    2. Units: $\Delta$ is an energy; $t^2G$ has units energy$^2\times$energy$^{-1}$. ✓
    3. A uses the wrong function; C has wrong units; D is not the self-consistency.

**Q5 (multiple answers).** Why does IPT give a sensible Mott transition?

- **A.** It is exact for $U\to0$.
- **B.** It is exact in the atomic limit at half filling.
- **C.** It is exact at all $U$ for the Bethe lattice.
- **D.** It reproduces the leading high-frequency tail $U^2/(4i\omega_n)$ at half filling.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: second order in $U$.
    2. B: with $\mathcal G_0 = 1/i\omega_n$, $\tilde\Sigma = U^2/(4i\omega_n)$, Eq. (14.12).
    3. C is false: it is an interpolation; critical values differ from exact ones.
    4. D: the tail is $U^2 n(1-n)/(i\omega_n)$ per spin, $U^2/4$ at half filling, which second order with $\mathcal G_0$ gives.

**Q6 (single answer).** In the coexistence region at fixed $T>0$, which solution is realised thermodynamically?

- **A.** Always the metal.
- **B.** Always the insulator.
- **C.** The one with lower free energy; they cross along a first-order line $U_c(T)$.
- **D.** Whichever the iteration converges to.

??? success "Answer and line-by-line reasoning"
    **C.**

    1. Both are stationary points of the DMFT functional; the stable one minimises $\Omega$.
    2. D is the mistake: the iteration's choice reflects only the starting point (hysteresis).

**Q7 (single answer).** The Clausius-Clapeyron argument gives $dU_c/dT<0$ because:

- **A.** the insulator has more double occupancy and more entropy
- **B.** the metal has more double occupancy and the insulator more entropy
- **C.** both have the same entropy
- **D.** the metal has more entropy

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (14.14): $dU_c/dT = (S_M-S_I)/(\mathcal D_M-\mathcal D_I)$.
    2. $\mathcal D_M>\mathcal D_I$ (lab: 0.0456 vs 0.0250 at $U = 2.8D$) and $S_I\approx\ln2>S_M$ at low $T$.
    3. Numerator negative, denominator positive: negative slope.

**Q8 (multiple answers).** Luttinger pinning in single-site DMFT at $T = 0$:

- **A.** requires $\mathrm{Im}\Sigma(0) = 0$
- **B.** fixes $A(\omega = 0)$ to $\rho_0(\mu - \mathrm{Re}\Sigma(0))$
- **C.** fixes the width of the quasiparticle peak
- **D.** holds in the Mott insulator

??? success "Answer and line-by-line reasoning"
    **A and B.**

    1. A: needed so that $\zeta(0)$ is real (plus $i0^+$).
    2. B: then $G_{loc}(0)$ equals a non-interacting $G$ at shifted energy.
    3. C is false: the width is $\sim ZD$ and varies.
    4. D is false: in the insulator $\Sigma$ has a pole at $\omega = 0$, $A(0) = 0$.

**Q9 (single answer).** Which solver gives real-frequency spectra with exponentially fine resolution near $\omega = 0$ but poor resolution of Hubbard bands?

- **A.** IPT
- **B.** ED
- **C.** CT-HYB
- **D.** NRG

??? success "Answer and line-by-line reasoning"
    **D.**

    1. NRG's logarithmic discretisation concentrates resolution at low energy.
    2. High-energy features are broadened by the discretisation.

**Q10 (multiple answers).** For the kagome lattice in single-site DMFT:

- **A.** The local Green's function contains a pole-like term $(1/3)/(\zeta-2t)$ from the flat band (for $t>0$).
- **B.** The self-energy distinguishes the three sublattices.
- **C.** Charge bond order with $\mathbf q\ne0$ cannot appear in the paramagnetic uniform solution.
- **D.** The flat-band position is renormalised by $\mathrm{Re}\Sigma$ only.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: Eq. (14.16).
    2. B is false: the uniform solution has one $\Sigma$ for all three equivalent sites.
    3. C: a uniform local $\Sigma$ cannot encode a $\mathbf q\ne0$ bond pattern; one would need an enlarged unit cell and symmetry breaking, and even then non-local bond correlations are missing.
    4. D: the flat band has no dispersion to renormalise.

**Q11 (single answer).** In the lab's real-axis IPT, enforcing $G(-\omega) = -G(\omega)^*$ at every iteration was necessary because:

- **A.** the physics breaks particle-hole symmetry
- **B.** a numerically generated antisymmetric component grows under iteration and destroys the metallic solution
- **C.** the Hilbert transform requires it
- **D.** it speeds up the FFT

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Without symmetrisation, the $U = 2D$ metal survived about 280 iterations and then collapsed to the insulator.
    2. The exact solution is symmetric; the instability is in the *iteration map*, not in the physics. Imposing exact symmetries is a standard stabiliser.

---

## Practice problems

### Problem 14.1 — Gaussian DOS from the hypercubic lattice  (difficulty: ★☆☆)

Show that with $t = t^*/\sqrt{2d}$ the DOS of the hypercubic lattice tends to Eq. (14.1). What is the second moment $\int\varepsilon^2\rho\,d\varepsilon$?

??? success "Solution (line by line)"
    **Step 1.** $\varepsilon_{\mathbf k} = \sum_i X_i$ with $X_i = -2t\cos k_i$, independent, mean 0, variance $4t^2\cdot\frac12 = 2t^2$.

    **Step 2.** The sum of $d$ independent variables has variance $2dt^2 = t^{*2}$.

    **Step 3.** CLT: $\varepsilon_{\mathbf k}\to\mathcal N(0, t^{*2})$, i.e. $\rho(\varepsilon) = e^{-\varepsilon^2/2t^{*2}}/(\sqrt{2\pi}t^*)$.

    **Step 4.** $\boxed{\int\varepsilon^2\rho = t^{*2}}$, independent of $d$.

    **Sanity check.** The second moment of any DOS equals $\sum_j t_{0j}^2 = 2d t^2$; with the scaling this is $t^{*2}$. ✓

### Problem 14.2 — The cavity identity, Eq. (14.5)  (difficulty: ★★☆)

For a quadratic Hamiltonian with matrix $h$, show that removing site 0 (setting $h_{00}\to\infty$) gives $G^{(0)}_{ij} = G_{ij} - G_{i0}G_{0j}/G_{00}$.

??? success "Solution (line by line)"
    **Step 1.** Add a local potential $V$ on site 0: $h' = h + V\vert0\rangle\langle0\vert$. Dyson: $G' = G + G\,V\vert0\rangle\langle0\vert\,G'$.

    **Step 2.** Take the $(0,j)$ element: $G'_{0j} = G_{0j} + G_{00}VG'_{0j}$, so $G'_{0j} = G_{0j}/(1 - G_{00}V)$.

    **Step 3.** Take the $(i,j)$ element: $G'_{ij} = G_{ij} + G_{i0}VG'_{0j} = G_{ij} + \frac{G_{i0}VG_{0j}}{1 - G_{00}V}$.

    **Step 4.** Limit $V\to\infty$: $\frac{V}{1-G_{00}V}\to-\frac{1}{G_{00}}$, hence

    $$
    \boxed{G^{(0)}_{ij} = G_{ij} - \frac{G_{i0}G_{0j}}{G_{00}}}.
    $$

    **Sanity check.** For $i = 0$: $G^{(0)}_{0j} = G_{0j} - G_{00}G_{0j}/G_{00} = 0$: no propagation into the removed site. ✓

### Problem 14.3 — Atomic-limit IPT  (difficulty: ★☆☆)

Show that the IPT self-energy with $\mathcal G_0 = 1/i\omega_n$ gives $\tilde\Sigma(i\omega_n) = U^2/(4i\omega_n)$, and that the resulting spectral function has two delta peaks of weight $1/2$ at $\pm U/2$.

??? success "Solution (line by line)"
    **Step 1.** $\mathcal G_0(\tau) = \frac1\beta\sum_n e^{-i\omega_n\tau}/(i\omega_n) = -\frac12$ for $0<\tau<\beta$.

    **Step 2.** $\tilde\Sigma(\tau) = U^2(-1/2)^3 = -U^2/8$.

    **Step 3.** $\tilde\Sigma(i\omega_n) = -\frac{U^2}{8}\frac{e^{i\omega_n\beta}-1}{i\omega_n} = -\frac{U^2}{8}\cdot\frac{-2}{i\omega_n} = \frac{U^2}{4i\omega_n}$.

    **Step 4.** $G = [i\omega_n - U^2/(4i\omega_n)]^{-1} = \frac{i\omega_n}{(i\omega_n)^2 - U^2/4}$. Partial fractions: $\frac{z}{z^2-a^2} = \frac12\left(\frac{1}{z-a}+\frac{1}{z+a}\right)$ with $a = U/2$.

    **Step 5.** $\boxed{A(\omega) = \tfrac12\delta(\omega - U/2) + \tfrac12\delta(\omega + U/2)}$.

    **Sanity check.** Total weight 1; peaks at the atomic addition/removal energies of a half-filled site ($E(2) - E(1) = U - U/2 = U/2$ with $\mu = U/2$). ✓

### Problem 14.4 — High-frequency tail of the self-energy  (difficulty: ★★☆)

Using the moment expansion $G(i\omega_n) = \frac{1}{i\omega_n} + \frac{m_1}{(i\omega_n)^2} + \frac{m_2}{(i\omega_n)^3}+\dots$ with $m_k = \langle\{[c,H]_k, c^\dagger\}\rangle$ (nested commutators), show that for the Hubbard model $\Sigma(i\omega_n) = Un_{\bar\sigma} + \frac{U^2n_{\bar\sigma}(1-n_{\bar\sigma})}{i\omega_n} + O(\omega_n^{-2})$.

??? success "Solution (line by line)"
    **Step 1.** For a local Hubbard site in a lattice, $[c_\sigma, H] = \sum_j t_{0j}c_{j\sigma} - \mu c_\sigma + Un_{\bar\sigma}c_\sigma$.

    **Step 2.** $m_1 = \langle\{[c,H],c^\dagger\}\rangle = t_{00} - \mu + U n_{\bar\sigma} = -\mu + Un_{\bar\sigma}$ ($t_{00}=0$).

    **Step 3.** $m_2 = \langle\{[[c,H],H],c^\dagger\}\rangle$. The terms quadratic in $U$ come from $[Un_{\bar\sigma}c_\sigma, Un_{\bar\sigma}n_\sigma] = U^2n_{\bar\sigma}^2c_\sigma = U^2n_{\bar\sigma}c_\sigma$, giving $U^2\langle n_{\bar\sigma}\rangle$. The other terms give $\sum_j t_{0j}^2 + \mu^2 - 2\mu Un_{\bar\sigma}$ (cross terms with $t$ average to zero locally).

    **Step 4.** Write $G = 1/(i\omega_n + \mu - \Delta - \Sigma)$ and expand: $\Sigma = \Sigma_0 + \Sigma_1/(i\omega_n)+\dots$. Matching $1/(i\omega_n)^2$: $\Sigma_0 = Un_{\bar\sigma}$ (Hartree). Matching $1/(i\omega_n)^3$: $m_2 = (\mu - \Sigma_0)^2 + \sum_jt_{0j}^2 + \Sigma_1$, so $\Sigma_1 = U^2n_{\bar\sigma} - U^2n_{\bar\sigma}^2$.

    **Step 5.** $\boxed{\Sigma_1 = U^2 n_{\bar\sigma}(1-n_{\bar\sigma})}$; at half filling $U^2/4$.

    **Sanity check.** It vanishes for an empty or full $\bar\sigma$ orbital (no one to scatter off); it matches the IPT atomic result $U^2/(4i\omega_n)$. ✓

### Problem 14.5 — Luttinger pinning away from half filling  (difficulty: ★★☆)

For a general DOS and filling, show that a DMFT Fermi liquid at $T=0$ satisfies $A(0) = \rho_0(\mu - \mathrm{Re}\Sigma(0))$. Use it to explain why, at fixed $n$, the Fermi surface of a DMFT metal coincides with the non-interacting one.

??? success "Solution (line by line)"
    **Step 1.** Fermi liquid: $\mathrm{Im}\Sigma(\omega = 0) = 0$ at $T = 0$.

    **Step 2.** $G_{loc}(0) = \int d\varepsilon\,\rho_0(\varepsilon)/(\mu_{eff} - \varepsilon + i0^+)$ with $\mu_{eff} = \mu - \mathrm{Re}\Sigma(0)$.

    **Step 3.** $A(0) = -\frac1\pi\mathrm{Im}G_{loc}(0) = \rho_0(\mu_{eff})$, boxed: $\boxed{A(0) = \rho_0(\mu - \mathrm{Re}\Sigma(0))}$.

    **Step 4.** The Fermi surface is $\{\mathbf k: \varepsilon_{\mathbf k} = \mu_{eff}\}$. Luttinger's theorem fixes the enclosed volume by $n$, and since $\Sigma$ is $\mathbf k$-independent the surface is the non-interacting one with the same volume.

    **Sanity check.** At half filling with p-h symmetry, $\mu_{eff} = 0$, Eq. (14.15). In multi-orbital DMFT the orbital-dependent $\mathrm{Re}\Sigma_a(0)$ *can* change the Fermi-surface shape (orbital polarisation), while the total volume is fixed.

### Problem 14.6 — Clausius-Clapeyron estimate  (difficulty: ★★☆)

Near $T = 0.02D$ assume $S_I - S_M = 0.6$ (per site, $k_B = 1$) and $\mathcal D_M - \mathcal D_I = 0.015$. (a) Estimate $dU_c/dT$. (b) For $D = 1$ eV (V$_2$O$_3$-like scale), by how much does $U_c$ shift for a 10 K temperature increase?

??? success "Solution (line by line)"
    **Step 1 (a).** Eq. (14.14): $dU_c/dT = -0.6/0.015 = -40$ (dimensionless, $U$ and $T$ in the same units).

    **Step 2 (b).** $\Delta T = 10\,\text{K} = 0.862$ meV.

    **Step 3.** $\boxed{\Delta U_c\approx-40\times0.862\ \text{meV}\approx-34\ \text{meV}}$.

    **Sanity check.** A few percent of $U$ per 10 K: substantial, which is why temperature drives first-order Mott transitions in experiments (pressure scans at different $T$ show a bent transition line).

### Problem 14.7 — Bath discretisation and the ED quasiparticle peak  (difficulty: ★★☆)

An ED bath with $N_b$ levels spread over a bandwidth $2D$ has typical spacing $\delta\sim2D/N_b$. (a) If DMFT requires a quasiparticle peak of width $ZD$, estimate the $Z$ below which $N_b = 4$ cannot represent it. (b) Compare with the lab table.

??? success "Solution (line by line)"
    **Step 1.** Resolution requires $ZD\gtrsim\delta = 2D/N_b$.

    **Step 2.** $N_b = 4$: $\boxed{Z\gtrsim0.5}$ for a faithful representation; with the low-energy levels closer together than average (the fit puts them near $\omega = 0$) the practical limit is perhaps $Z\sim0.2$.

    **Step 3.** Lab: ED and IPT agree within $0.015$ at $U = D$ ($Z\approx0.73$), differ by $0.08$ at $U = 2D$ ($Z\approx0.3$), and ED collapses at $U = 2.5$-$3D$ where IPT still has $Z\approx0.07$-$0.19$.

    **Sanity check.** Increasing $N_b$ should move the ED collapse toward larger $U$ (Try-this 2).

### Problem 14.8 — DMFT for a two-sublattice antiferromagnet on the Bethe lattice  (difficulty: ★★★)

On a bipartite Bethe lattice with sublattices A and B, allow $\Sigma_{A\sigma}\ne\Sigma_{B\sigma}$ with $\Sigma_{B\sigma} = \Sigma_{A\bar\sigma}$ (Néel). Derive the self-consistency for $\mathcal G_{0,A\sigma}$.

??? success "Solution (line by line)"
    **Step 1.** On a bipartite tree, all neighbours of an A site are B sites. The cavity argument of Section 14.3 gives $\Delta_{A\sigma} = t^2G_{B\sigma}$.

    **Step 2.** Néel symmetry: $G_{B\sigma} = G_{A\bar\sigma}$.

    **Step 3.** $\boxed{\mathcal G_{0,A\sigma}^{-1} = i\omega_n + \mu - t^2 G_{A\bar\sigma}(i\omega_n)}$.

    **Step 4.** Only one impurity problem (site A) needs solving; spin $\bar\sigma$ of A provides the bath for spin $\sigma$.

    **Sanity check.** In the paramagnet $G_{A\uparrow} = G_{A\downarrow}$ and we recover Eq. (14.9).

### Problem 14.9 — The kagome flat-band pole in the hybridisation  (difficulty: ★★★)

Using Eq. (14.16), show that $\Delta(\zeta) = \zeta - 1/G_{loc}(\zeta)$ tends to $\zeta$ as $\zeta\to2t$ and estimate $\Delta$ near that point to first order in $(\zeta - 2t)$.

??? success "Solution (line by line)"
    **Step 1.** Write $G_{loc} = \frac{1/3}{\zeta - 2t} + g_d(\zeta)$. The top dispersive band touches the flat band quadratically at $\Gamma$, which in 2D gives a finite step in $\rho_{disp}$ at $2t$; hence $g_d(\zeta)$ diverges only logarithmically, $g_d\sim-\rho_{disp}(2t^-)\ln(\zeta - 2t)$, and $(\zeta-2t)\,g_d\to0$.

    **Step 2.** $1/G_{loc} = \frac{\zeta - 2t}{1/3 + (\zeta-2t)g_d} = 3(\zeta-2t)\left[1 - 3(\zeta-2t)g_d + \dots\right]$.

    **Step 3.** $\boxed{\Delta(\zeta) = \zeta - 3(\zeta - 2t) + O\big((\zeta-2t)^2\ln(\zeta-2t)\big)}$, so $\Delta(2t) = 2t$.

    **Step 4.** Interpretation: when the impurity level hits the flat-band energy, the bath response is dominated by the flat band's weight $1/3$: the effective impurity sees a strongly energy-dependent hybridisation, which a few-level ED bath must place a level near $2t$ to mimic.

    **Sanity check.** Units: energies. The coefficient $3 = 1/(1/3)$ is the inverse flat-band weight, as expected from the pole term.

---

## Research project — Correlations across van Hove and flat-band fillings of kagome metals in DMFT

!!! info "At a glance"
    **Question:** How do the quasiparticle weight, scattering rate and spectral weight transfer of the kagome Hubbard model evolve with filling across the van Hove singularities and the flat band, and which regime is closest to the moderate correlations of AV$_3$Sb$_5$ versus the strong flat-band correlations of FeGe/CoSn-type compounds?
    **Test beds:** kagome Hubbard model (single orbital, both signs of $t$, with next-nearest-neighbour hopping $t'$ to tune the flat-band dispersion); a minimal two-orbital Wannier model for one real compound; square lattice as a control (one van Hove point, no flat band).
    **Methods:** single-site DMFT with ED (laptop) and with CT-HYB or NRG (workstation; open-source implementations such as TRIQS-based solvers or w2dynamics are widely used), RISB from Chapter 13 as a cheap reference, maximum-entropy or Padé continuation for spectra.
    **Compute:** ED scans: laptop, hours. CT-HYB scans at $\beta t\sim50$-$100$: workstation, $10^2$-$10^3$ core-hours.
    **Target journals:** Phys. Rev. B (systematic DMFT study with materials discussion); Phys. Rev. Research or npj Quantum Materials if the filling dependence produces a clear, testable prediction for ARPES or optics on a specific compound.

### Why it matters

Kagome metals host three distinct electronic environments in one band structure: Dirac points, van Hove singularities (with sublattice-pure character) and a flat band. Single-site DMFT is the simplest theory that treats incoherence, Hubbard bands and Fermi-liquid renormalisation together. A clean map of how these quantities depend on filling — exactly where in energy $\varepsilon_F$ sits relative to the van Hove points and the flat band — is a reference for interpreting ARPES and optical data on AV$_3$Sb$_5$, FeGe, CoSn, Fe$_3$Sn$_2$ and ScV$_6$Sn$_6$.

### The open question

Precisely: for the single-orbital kagome Hubbard model with $t'$, what are $Z(n)$, $\Gamma(n) = -Z\,\mathrm{Im}\Sigma(i0^+)$ and the coherence temperature $T_{coh}(n)$ at fixed $U/W$ across $n\in[0.5,1.9]$, and does the flat band produce an "incoherent plateau" in which $T_{coh}$ drops by an order of magnitude compared with the van Hove fillings? Several DMFT studies of kagome models and materials exist; **search arXiv (kagome DMFT, flat band DMFT, kagome Hubbard spectral function) before starting** and position your work relative to them (for instance by focusing on the $t'$ dependence or on a specific compound).

### Plan, step by step

1. **Reproduce Lab 14 part D** with a finer DOS and a 6-level general bath; check $n(\mu)$ against the non-interacting kagome DOS at $U = 0$ (error $<10^{-3}$). *Checkpoint:* at $U = 6t$, $n = 1$, $\beta = 20/t$ your $Z$ should be close to the lab's $0.53$ for four bath sites; quantify the bath-size dependence.
2. **Filling scans with ED** at $U = 4, 6, 8t$: $Z(n)$, $\mathrm{Im}\Sigma(i\omega_0)$, double occupancy. Compare with RISB $Z(n)$ (Lab 13). *Expected:* similar trends at the van Hove fillings, qualitative differences in the flat-band window where RISB sees nothing special.
3. **CT-HYB at finite $T$** for selected points, to remove the bath-discretisation bias: compute $Z(T)$ and identify $T_{coh}$ as the temperature where $-\mathrm{Im}\Sigma(i\omega_0)$ stops being linear in $\omega_0$.
4. **$t'$ dependence.** Add next-nearest-neighbour hopping (gives the flat band a small dispersion). Measure how $T_{coh}$ in the flat-band window scales with the flat-band width $W_{flat}\propto t'$.
5. **Spectra.** Continue selected CT-HYB data to the real axis (MaxEnt) or use ED/NRG directly; compare $\mathbf k$-resolved $A(\mathbf k,\omega)$ along $\Gamma$-K-M-$\Gamma$ for van Hove and flat-band fillings.
6. **Material.** Repeat steps 2-3 for a two-orbital Wannier model of one compound and compare the predicted mass enhancement with the experimental Sommerfeld coefficient or ARPES dispersions.

### What makes it publishable

A quantitative, controlled filling map with scaling of $T_{coh}$ with $W_{flat}$; the comparison single-site DMFT vs RISB showing where slave-boson theories fail; and one materials application. Figures: $Z(n)$ and $T_{coh}(n)$ at several $U$; $A(\mathbf k,\omega)$ maps; $T_{coh}$ vs $W_{flat}$ log-log plot; table comparing with experiment.

### Risks, controls and how to know you are wrong

* *Magnetic or charge order.* Paramagnetic DMFT may be unstable at flat-band fillings (ferromagnetism). Control: compute the uniform spin susceptibility from small fields; report where the paramagnetic solution is not the ground state.
* *Bath artefacts* in ED. Control: increase $N_b$; cross-check with CT-HYB at overlapping temperatures.
* *Analytic continuation.* Control: use several methods (MaxEnt with different default models, Padé) and only interpret robust features.
* *Single-site limitation.* State clearly that $\mathbf q\neq0$ physics is outside the method; point to Chapter 15 extensions as future work.

### Starting point in this repository

`code/labs/ch14_dmft.py`, part D: `ed_dmft` with `kagome_selfconsistency` already handles any DOS histogram and adjusts $\mu$. Generalise `AIM_ED` to more bath sites (the sector-by-sector full diagonalisation is fine up to $N_b = 6$; use Lanczos beyond), and add $t'$ through `lat.bands(ks, {1: t, 2: tp})`.

---

## Further reading

* W. Metzner and D. Vollhardt, *Phys. Rev. Lett.* **62**, 324 (1989); E. Müller-Hartmann, *Z. Phys. B* **74**, 507 (1989) — infinite dimensions.
* A. Georges and G. Kotliar, *Phys. Rev. B* **45**, 6479 (1992) — the impurity mapping and IPT.
* A. Georges, G. Kotliar, W. Krauth and M. J. Rozenberg, *Rev. Mod. Phys.* **68**, 13 (1996) — the classic DMFT review; read Sections I-VII alongside this chapter.
* X. Y. Zhang, M. J. Rozenberg and G. Kotliar, *Phys. Rev. Lett.* **70**, 1666 (1993) — the Mott transition with IPT on the real axis.
* M. Caffarel and W. Krauth, *Phys. Rev. Lett.* **72**, 1545 (1994) — ED as a DMFT solver.
* R. Bulla, *Phys. Rev. Lett.* **83**, 136 (1999) — NRG for the DMFT Mott transition.
* R. Bulla, T. A. Costi and T. Pruschke, *Rev. Mod. Phys.* **80**, 395 (2008) — NRG review.
* E. Gull, A. J. Millis, A. I. Lichtenstein, A. N. Rubtsov, M. Troyer and P. Werner, *Rev. Mod. Phys.* **83**, 349 (2011) — continuous-time QMC.
* G. Kotliar, E. Lange and M. J. Rozenberg, *Phys. Rev. Lett.* **84**, 5180 (2000) — Landau theory of the finite-temperature Mott transition.
* P. Limelette *et al.*, *Science* **302**, 89 (2003); F. Kagawa, K. Miyagawa and K. Kanoda, *Nature* **436**, 534 (2005) — Mott criticality in experiments.
* G. Kotliar, S. Y. Savrasov, K. Haule, V. S. Oudovenko, O. Parcollet and C. A. Marianetti, *Rev. Mod. Phys.* **78**, 865 (2006) — electronic-structure calculations with DMFT.
