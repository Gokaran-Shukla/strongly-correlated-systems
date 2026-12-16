# Chapter 13 — Slave bosons, slave rotors, Gutzwiller and RISB

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch13-slave-particles/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch13-slave-particles/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive the Gutzwiller approximation (GA) from the Gutzwiller wavefunction, including the hopping-reduction factor $q_\sigma$ for arbitrary filling, and obtain the Brinkman-Rice (BR) Mott transition with $U_c = 8\vert\bar\varepsilon\vert$ and $Z = 1-(U/U_c)^2$.
    - Set up the Kotliar-Ruckenstein (KR) slave-boson theory, find its saddle point and show that it coincides with the GA; contrast it with slave rotors and $Z_2$ slave spins.
    - Write the rotationally invariant slave-boson (RISB) theory of Lechermann *et al.* in full: the operator mapping, all constraints, the saddle-point (Lagrange) equations, and the quasiparticle/embedding formulation used by modern solvers.
    - Build and test a working RISB solver (one band and two orbitals with Kanamori interaction) and use it to see orbital-selective Mott physics driven by Hund's coupling.
    - Judge where slave-particle methods are reliable on kagome metals and flat bands, and where they fail (no Hubbard bands at the saddle point, no local-moment physics, fluctuations).

**Prerequisites:** Chapters [5](ch05-fermi-liquid.md), [6](ch06-hubbard-model.md), [9](ch09-mean-field.md) · **Lab:** `code/labs/ch13_slave_particles.py` · **Test beds:** Bethe lattice, square lattice, kagome (flat band), two-orbital models of Hund's metals (Sr$_2$RuO$_4$, Ca$_{2-x}$Sr$_x$RuO$_4$, Fe-based layers, FeGe)

Conventions: $\hbar = k_B = 1$; hopping Hamiltonian $H_0 = \sum_{ij\sigma} t_{ij} c^\dagger_{i\sigma}c_{j\sigma}$ with the dispersion $\varepsilon_{\mathbf k}$; for the scslib lattices $H_0 = -t\sum_{\langle ij\rangle} c^\dagger c$ with $t>0$, so the kagome flat band sits at $+2t$ (top of the spectrum). Densities: $n = n_\uparrow + n_\downarrow$ electrons per site, $n_\sigma$ per spin. All energies per lattice site.

---

## 13.1 Why a variational/slave-particle theory of correlated metals?

Fermi-liquid theory (Chapter 5) tells us that the low-energy excitations of a correlated metal are quasiparticles with weight $Z<1$ and mass $m^*/m = 1/Z$ (for a $\mathbf k$-independent self-energy). Hartree-Fock (Chapter 9) cannot produce $Z<1$ at all: a static self-energy only shifts levels. To describe the progressive *localisation* of electrons as $U$ grows — the heavy quasiparticles of SrVO$_3$, Sr$_2$RuO$_4$, the strongly renormalised flat-band carriers of kagome FeGe and Fe$_3$Sn$_2$, or the approach to a Mott insulator in V$_2$O$_3$ — one needs a theory in which the *kinetic energy is renormalised* by the local charge fluctuations.

Slave-particle theories do this at the cost of a single, cheap, self-consistent problem. Their common structure is:

1. enlarge the local Hilbert space with auxiliary ("slave") fields that keep track of the local many-body configuration (empty, singly occupied, doubly occupied ...);
2. write the physical electron as a product of a fermionic quasiparticle and a slave field, $c^\dagger = (\text{slave}) \times f^\dagger$;
3. impose local constraints so that only physical states survive;
4. treat the slave fields at the saddle point (mean field). The quasiparticle band is then $\varepsilon_{\mathbf k} \to Z\varepsilon_{\mathbf k}$ plus a shift.

At the saddle point, the KR and RISB theories are mathematically identical to the Gutzwiller approximation, which is itself the *exact* evaluation of the Gutzwiller variational wavefunction in infinite dimensions. We therefore start with the wavefunction.

---

## 13.2 The Gutzwiller wavefunction and the Gutzwiller approximation

### 13.2.1 The wavefunction

Let $\vert\Psi_0\rangle$ be a Slater determinant (for us the paramagnetic Fermi sea of $H_0$). Gutzwiller's ansatz [Gutzwiller 1963] reduces the weight of doubly occupied sites:

$$
\vert\Psi_G\rangle = \prod_i \left[1 - (1-g)\, n_{i\uparrow}n_{i\downarrow}\right]\vert\Psi_0\rangle, \qquad 0 \le g \le 1 .
\tag{13.1}
$$

$g=1$ is the Fermi sea; $g=0$ removes all double occupancy. It is convenient to rewrite the projector in terms of local configuration projectors $m_{i,\Gamma}$, $\Gamma\in\{e,\uparrow,\downarrow,d\}$ (empty, singly occupied with spin up or down, doubly occupied):

$$
P_G = \prod_i P_i, \qquad P_i = \sum_{\Gamma}\lambda_{\Gamma}\, m_{i,\Gamma},
\qquad m_{i,e} = (1-n_{i\uparrow})(1-n_{i\downarrow}),\ m_{i,\sigma} = n_{i\sigma}(1-n_{i\bar\sigma}),\ m_{i,d} = n_{i\uparrow}n_{i\downarrow}.
\tag{13.2}
$$

Eq. (13.1) is the special case $\lambda_e=\lambda_\sigma=1$, $\lambda_d = g$; allowing all four $\lambda_\Gamma$ to vary gives the same physical variational space (overall normalisation and the chemical potential absorb the extra freedom) and makes the algebra symmetric.

### 13.2.2 The local constraints and the infinite-dimension evaluation

Expectation values in $\vert\Psi_G\rangle$ cannot be computed exactly in finite dimensions (except numerically by variational Monte Carlo). They can be computed exactly in the limit of infinite lattice coordination [Metzner and Vollhardt 1989; Gebhard 1990], provided one imposes two *local constraints* on the $\lambda_\Gamma$:

$$
\langle\Psi_0\vert P_i^2 \vert\Psi_0\rangle = 1, \qquad
\langle\Psi_0\vert P_i^2\, n_{i\sigma} \vert\Psi_0\rangle = \langle\Psi_0\vert n_{i\sigma}\vert\Psi_0\rangle = n_\sigma .
\tag{13.3}
$$

With these constraints all diagrams containing purely local loops at a projected site cancel, and the remaining contributions to $\langle P_G\, O\, P_G\rangle$ factorise into local pieces times uncorrelated averages. The result is the *Gutzwiller approximation*. Its physical content is easy to state: the correlated probabilities of the local configurations are

$$
p_\Gamma \equiv \langle m_{i,\Gamma}\rangle_G = \lambda_\Gamma^2\, p^0_\Gamma,
\qquad p^0_e = (1-n_\uparrow)(1-n_\downarrow),\ p^0_\sigma = n_\sigma(1-n_{\bar\sigma}),\ p^0_d = n_\uparrow n_\downarrow ,
\tag{13.4}
$$

where $p^0_\Gamma$ are the uncorrelated probabilities. We use $e \equiv p_e$, $p_\sigma$, $d \equiv p_d$ for the correlated probabilities. Eq. (13.3) then reads

$$
e + p_\uparrow + p_\downarrow + d = 1, \qquad p_\sigma + d = n_\sigma .
\tag{13.5}
$$

So for fixed $n_\sigma$ there is a single free variational parameter, conveniently the double occupancy $d$, with $p_\sigma = n_\sigma - d$ and $e = 1 - n + d$.

### 13.2.3 The hopping reduction factor $q_\sigma$ (derivation)

We need $\langle c^\dagger_{i\sigma}c_{j\sigma}\rangle_G$ for $i\neq j$. Split the creation operator according to the occupation of the opposite spin on site $i$:

$$
c^\dagger_{i\sigma} = c^\dagger_{i\sigma}(1-n_{i\bar\sigma}) + c^\dagger_{i\sigma}n_{i\bar\sigma}.
$$

The first piece takes $e\to\sigma$, the second takes $\bar\sigma\to d$. Sandwiching with the local projectors,

$$
P_i\, c^\dagger_{i\sigma}\, P_i = \lambda_\sigma\lambda_e\, c^\dagger_{i\sigma}(1-n_{i\bar\sigma}) + \lambda_d\lambda_{\bar\sigma}\, c^\dagger_{i\sigma}n_{i\bar\sigma}.
$$

In infinite dimensions (and with Eq. (13.3)) the density factors $(1-n_{i\bar\sigma})$ and $n_{i\bar\sigma}$ decouple from the propagating electron and are replaced by their uncorrelated averages $(1-n_{\bar\sigma})$ and $n_{\bar\sigma}$. Hence

$$
\langle c^\dagger_{i\sigma}c_{j\sigma}\rangle_G = \sqrt{q_\sigma}\,\sqrt{q_\sigma}\,\langle c^\dagger_{i\sigma}c_{j\sigma}\rangle_0,
\qquad
\sqrt{q_\sigma} = \lambda_\sigma\lambda_e(1-n_{\bar\sigma}) + \lambda_d\lambda_{\bar\sigma}n_{\bar\sigma}.
$$

Now insert $\lambda_\Gamma = \sqrt{p_\Gamma/p^0_\Gamma}$ from Eq. (13.4):

$$
\begin{aligned}
\lambda_\sigma\lambda_e(1-n_{\bar\sigma}) &= \sqrt{\frac{p_\sigma}{n_\sigma(1-n_{\bar\sigma})}}\sqrt{\frac{e}{(1-n_\sigma)(1-n_{\bar\sigma})}}\,(1-n_{\bar\sigma}) = \frac{\sqrt{e\,p_\sigma}}{\sqrt{n_\sigma(1-n_\sigma)}},\\
\lambda_d\lambda_{\bar\sigma}n_{\bar\sigma} &= \sqrt{\frac{d}{n_\sigma n_{\bar\sigma}}}\sqrt{\frac{p_{\bar\sigma}}{n_{\bar\sigma}(1-n_\sigma)}}\, n_{\bar\sigma} = \frac{\sqrt{d\,p_{\bar\sigma}}}{\sqrt{n_\sigma(1-n_\sigma)}} .
\end{aligned}
$$

Adding and squaring:

$$
\boxed{\;q_\sigma = \frac{\left(\sqrt{e\,p_\sigma} + \sqrt{d\,p_{\bar\sigma}}\right)^2}{n_\sigma(1-n_\sigma)}\;},
\qquad e = 1-n+d,\quad p_\sigma = n_\sigma - d .
\tag{13.6}
$$

The interaction is local and diagonal in $\Gamma$, so $\langle U n_{i\uparrow}n_{i\downarrow}\rangle_G = U d$ exactly. The GA energy per site is therefore

$$
E_{GA}(d) = \sum_\sigma q_\sigma(d)\, \bar\varepsilon_\sigma + U d, \qquad
\bar\varepsilon_\sigma = \frac{1}{N}\sum_{\mathbf k} \varepsilon_{\mathbf k}\,\langle n_{\mathbf k\sigma}\rangle_0 = \int_{-\infty}^{\varepsilon_F}\varepsilon\,\rho(\varepsilon)\,d\varepsilon ,
\tag{13.7}
$$

to be minimised over $d\in[\max(0,n-1),\, \min(n_\uparrow,n_\downarrow)]$. In the paramagnet $\bar\varepsilon \equiv \sum_\sigma\bar\varepsilon_\sigma = 2\bar\varepsilon_\sigma < 0$.

!!! note "What the GA keeps and what it throws away"
    The lattice enters *only* through one number, the bare kinetic energy $\bar\varepsilon(n)$. Two lattices with the same $\bar\varepsilon(n)$ give identical GA physics. Keep this in mind for the kagome flat band (Section 13.8): single-site GA cannot know that one of the three bands has zero width.

Two checks of Eq. (13.6). (i) $U=0$: the optimum is the uncorrelated $d = n_\uparrow n_\downarrow$, for which $e = (1-n_\uparrow)(1-n_\downarrow)$, $p_\sigma = n_\sigma(1-n_{\bar\sigma})$, and $\sqrt{e p_\sigma}+\sqrt{d p_{\bar\sigma}} = \sqrt{n_\sigma(1-n_\sigma)}[(1-n_{\bar\sigma}) + n_{\bar\sigma}]$, so $q_\sigma = 1$. (ii) $d=0$ (infinite $U$): $q_\sigma = (1-n)/(1-n_\sigma)$, which for the paramagnet $n_\sigma = n/2$, $n = 1-\delta$ gives $q = 2\delta/(1+\delta)$: carriers are the holes, and the Mott insulator at $\delta = 0$ has $q = 0$.

### 13.2.4 The Brinkman-Rice transition

At half filling in the paramagnet, $n_\sigma = 1/2$, $e = d$, $p_\sigma = 1/2 - d$, and Eq. (13.6) gives

$$
q(d) = \frac{\left(2\sqrt{d(\tfrac12 - d)}\right)^2}{1/4} = 8d(1-2d).
\tag{13.8}
$$

The energy is $E(d) = 8d(1-2d)\,\bar\varepsilon + U d$ with $\bar\varepsilon = -\vert\bar\varepsilon\vert$. Minimise:

$$
\frac{dE}{dd} = -\vert\bar\varepsilon\vert\,(8 - 32 d) + U = 0
\quad\Longrightarrow\quad
d^* = \frac{1}{4}\left(1 - \frac{U}{8\vert\bar\varepsilon\vert}\right).
$$

Define

$$
\boxed{\;U_c = 8\vert\bar\varepsilon\vert\;}
\tag{13.9}
$$

Then $d^* = (1-U/U_c)/4$ for $U<U_c$, and $d^* = 0$ for $U\ge U_c$ (the boundary minimum, since $dE/dd>0$ at $d=0$). Inserting $d^*$ in Eq. (13.8):

$$
q = 8\cdot\frac{1-u}{4}\left(1 - \frac{1-u}{2}\right) = 2(1-u)\frac{1+u}{2}, \qquad u = U/U_c,
$$

$$
\boxed{\;Z = q = 1 - \left(\frac{U}{U_c}\right)^2,\qquad d = \frac14\left(1 - \frac{U}{U_c}\right),\qquad
E = -\vert\bar\varepsilon\vert\left(1 - \frac{U}{U_c}\right)^2\;}
\tag{13.10}
$$

The energy follows from $E = q\bar\varepsilon + Ud = -\vert\bar\varepsilon\vert(1-u^2) + \tfrac{U_c u}{4}(1-u)$ and $U_c/4 = 2\vert\bar\varepsilon\vert$, so $E = -\vert\bar\varepsilon\vert[(1-u^2) - 2u(1-u)] = -\vert\bar\varepsilon\vert(1-u)^2$. At $U_c$ the energy reaches zero, the energy of a state with frozen charge: the BR insulator is a collection of localised, *non-interacting* spins (zero kinetic energy, zero double occupancy). The quasiparticle weight vanishes continuously, $m^*/m = 1/Z \to\infty$: the Brinkman-Rice picture of the Mott transition as a divergence of the effective mass [Brinkman and Rice 1970]. Its success (the heavy-mass precursors of the transition) and its failures (no Hubbard bands, no superexchange, no entropy of the local moments) are both features we will meet again in DMFT (Chapter [14](ch14-dmft.md)).

!!! example "Kagome check"
    For the scslib kagome lattice at half filling ($n=1$; for $t>0$ the Fermi level lies at $0.47t$, inside the middle band, above the upper van Hove energy $E=0$, which is reached at $n=5/6$, and below the flat band at $+2t$), the lab computes $\bar\varepsilon_\sigma = -0.86441\,t$ per spin, hence $U_c = 8\times 2\times 0.86441\,t = 13.83\,t$, i.e. $U_c/W = 2.31$ for the bandwidth $W = 6t$. For the square lattice the same calculation gives $U_c = 12.97\,t$ ($U_c/W = 1.62$, $W=8t$). The kagome value relative to $W$ is larger because the unoccupied third of the spectrum is compressed into the flat band at $+2t$: the occupied half of the states is spread over $[-4t, 0.47t]$, three quarters of $W$, while the empty half is squeezed into $[0.47t, 2t]$, so the kinetic energy gained per electron is large in units of $W$.

---

## 13.3 Kotliar-Ruckenstein slave bosons

### 13.3.1 The representation

Kotliar and Ruckenstein [Kotliar and Ruckenstein 1986] introduced one boson per local configuration: $e_i$ (empty), $p_{i\sigma}$ (singly occupied with spin $\sigma$), $d_i$ (doubly occupied), plus pseudofermions $f_{i\sigma}$. The physical states are mapped as

$$
\vert 0\rangle \to e^\dagger\vert\text{vac}\rangle,\quad
\vert\sigma\rangle \to p^\dagger_\sigma f^\dagger_\sigma\vert\text{vac}\rangle,\quad
\vert\uparrow\downarrow\rangle \to d^\dagger f^\dagger_\uparrow f^\dagger_\downarrow\vert\text{vac}\rangle .
\tag{13.11}
$$

The enlarged space contains unphysical states (for example two bosons, or an $f$ electron with an $e$ boson). The physical subspace is selected by the constraints, on every site,

$$
Q_i \equiv e^\dagger_i e_i + \sum_\sigma p^\dagger_{i\sigma}p_{i\sigma} + d^\dagger_i d_i = 1,
\qquad
Q_{i\sigma} \equiv f^\dagger_{i\sigma}f_{i\sigma} - p^\dagger_{i\sigma}p_{i\sigma} - d^\dagger_i d_i = 0 .
\tag{13.12}
$$

The first says "exactly one configuration"; the second says "the fermion count agrees with the configuration". In the physical subspace the electron annihilation operator is

$$
c_{i\sigma} = z_{i\sigma}\, f_{i\sigma}, \qquad
z_{i\sigma} = (1 - d^\dagger_i d_i - p^\dagger_{i\sigma}p_{i\sigma})^{-1/2}\,\left(e^\dagger_i p_{i\sigma} + p^\dagger_{i\bar\sigma}d_i\right)(1 - e^\dagger_i e_i - p^\dagger_{i\bar\sigma}p_{i\bar\sigma})^{-1/2}.
\tag{13.13}
$$

The middle factor does the physics: $e^\dagger p_\sigma$ takes $\sigma\to e$ and $p^\dagger_{\bar\sigma}d$ takes $d\to\bar\sigma$, the two ways of removing a $\sigma$ electron. The square-root factors are identity operators on every state on which $c_\sigma$ acts non-trivially. Check: acting on $\vert\sigma\rangle$ (one $p_\sigma$ boson), the right factor is $(1-0-0)^{-1/2} = 1$; after $e^\dagger p_\sigma$ the state is $\vert e\rangle$ and the left factor is $(1-0-0)^{-1/2}=1$. Acting on $\vert d\rangle$, the right factor is again $1$; after $p^\dagger_{\bar\sigma}d$ the state is $\vert\bar\sigma\rangle$, on which $1 - d^\dagger d - p^\dagger_\sigma p_\sigma = 1$. So the factors are an allowed rewriting of the same operator. They are a *choice*, made so that the saddle point reproduces the exact $U=0$ limit (Quiz Q3). The Hubbard interaction is simply $U\sum_i d^\dagger_i d_i$, quadratic in bosons.

### 13.3.2 The saddle point

Replace bosons by real c-numbers $e, p_\sigma, d$ (uniform paramagnetic state), and enforce Eq. (13.12) with Lagrange multipliers $\lambda^{(1)}$ and $\lambda_\sigma$. With $z_\sigma = (e p_\sigma + p_{\bar\sigma}d)/\sqrt{(1-d^2-p_\sigma^2)(1-e^2-p_{\bar\sigma}^2)}$, the constraints imply $1 - d^2 - p_\sigma^2 = 1-n_\sigma$ and $1 - e^2 - p_{\bar\sigma}^2 = n_\sigma$, so

$$
z_\sigma^2 = \frac{(e p_\sigma + d p_{\bar\sigma})^2}{n_\sigma(1-n_\sigma)} .
\tag{13.14}
$$

Comparing with Eq. (13.6) under the identifications $e^2 \leftrightarrow e$, $p_\sigma^2\leftrightarrow p_\sigma$, $d^2\leftrightarrow d$ (boson *amplitudes* squared are GA *probabilities*), we find $z_\sigma^2 = q_\sigma$. The grand potential per site at $T=0$ is

$$
\Omega = \sum_\sigma \frac1N\sum_{\mathbf k}(z_\sigma^2\varepsilon_{\mathbf k} + \lambda_\sigma - \mu)\,\theta(\mu - \lambda_\sigma - z_\sigma^2\varepsilon_{\mathbf k}) + U d^2 + \lambda^{(1)}(e^2 + \textstyle\sum_\sigma p_\sigma^2 + d^2 - 1) - \sum_\sigma\lambda_\sigma(p_\sigma^2 + d^2).
\tag{13.15}
$$

The stationarity conditions $\partial\Omega/\partial\{e,p_\sigma,d,\lambda^{(1)},\lambda_\sigma\} = 0$ at fixed density reduce exactly to the minimisation of Eq. (13.7) (Problem 13.3). The *quasiparticles* $f$ have dispersion $z^2\varepsilon_{\mathbf k} + \lambda - \mu$: a band narrowed by $Z = z^2$, centred so that the Fermi surface volume is unchanged (Luttinger's theorem is respected because $\lambda$ adjusts to keep $\langle f^\dagger f\rangle = n_\sigma$).

!!! warning "Common mistake"
    The KR saddle point is *not* an approximation to the GA; at $T=0$ in the paramagnetic phase it *is* the GA. Differences only appear (i) in Gaussian fluctuations around the saddle point (which give dynamics, Section 13.9), and (ii) at $T>0$, where the slave-boson free energy contains the quasiparticle entropy but no entropy of the local configurations.

---

## 13.4 Slave rotors

Florens and Georges [Florens and Georges 2002; 2004] observed that for the Mott transition what matters most is the *charge* degree of freedom, and represented it by an O(2) quantum rotor. For an $N$-fold degenerate site (spin-orbital index $\alpha = 1..N$) write

$$
c^\dagger_{i\alpha} = f^\dagger_{i\alpha}\, e^{i\theta_i},
\qquad L_i = -i\,\partial_{\theta_i},
\qquad \text{constraint: } L_i = \sum_\alpha f^\dagger_{i\alpha}f_{i\alpha} - \frac N2 .
\tag{13.16}
$$

$e^{i\theta}$ raises the charge $L$ by one, so $c^\dagger$ raises both the fermion number and the rotor angular momentum, consistently with the constraint. A rotationally invariant Hubbard interaction measured from half filling,

$$
H_U = \frac U2\sum_i\left(\sum_\alpha n_{i\alpha} - \frac N2\right)^2 ,
\tag{13.17}
$$

becomes $\frac U2\sum_i L_i^2$: a *kinetic* energy of rotors. The hopping $t_{ij}c^\dagger_{i\alpha}c_{j\alpha} = t_{ij} f^\dagger_{i\alpha}f_{j\alpha}\,e^{i(\theta_i - \theta_j)}$ couples the two sectors. The mean-field decoupling

$$
H_{MF} = \sum_{ij}t_{ij}\,Q_\theta\, f^\dagger_{i\alpha}f_{j\alpha} + \sum_{ij} t_{ij}\,Q_f\, e^{i(\theta_i-\theta_j)} + \frac U2\sum_i L_i^2 - h\sum_i\left(L_i - \textstyle\sum_\alpha f^\dagger f + \tfrac N2\right)
\tag{13.18}
$$

with $Q_\theta = \langle e^{i(\theta_i-\theta_j)}\rangle$ and $Q_f = \sum_\alpha\langle f^\dagger_{i\alpha}f_{j\alpha}\rangle$ gives free spinons with bandwidth renormalised by $Q_\theta$ and an O(2) rotor model (a quantum XY model, solved in a spherical or cluster approximation). The metal is the *condensed* rotor phase, $\langle e^{i\theta}\rangle\ne0$, with $Z = \vert\langle e^{i\theta}\rangle\vert^2$; the Mott insulator is the *disordered* rotor phase with a charge gap.

Three differences with KR are physically important:

1. In the rotor-disordered phase the rotor Green's function has poles at $\pm U/2$ (the atomic charge excitations, Problem 13.6), so the electron spectral function — a convolution of spinon and rotor spectral functions — has **Hubbard bands already at mean-field level**.
2. In the Mott phase the spinons keep a Fermi surface: the slave-rotor Mott insulator is a U(1) spin liquid with a spinon Fermi surface. This is the mean-field starting point for spinon-Fermi-surface proposals in weak Mott insulators such as the organic triangular salts and in discussions of kagome antiferromagnets (Chapter [24](ch24-spin-liquids.md)); whether a given material realises it is a separate, experimental question.
3. The rotor treats all $N$ flavours alike, so it cannot describe Hund's coupling or orbital selectivity without extensions.

---

## 13.5 $Z_2$ slave spins

For multi-orbital problems with density-density interactions a very economical representation uses one spin-1/2 per spin-orbital [de'Medici, Georges and Biermann 2005; Rüegg, Huber and Sigrist 2010]. In the $Z_2$ version,

$$
c^\dagger_{i\alpha} = 2S^x_{i\alpha}\, f^\dagger_{i\alpha},
\qquad \text{constraint: } S^z_{i\alpha} + \tfrac12 = f^\dagger_{i\alpha}f_{i\alpha}.
\tag{13.19}
$$

In the physical subspace $\vert n=0\rangle \leftrightarrow \vert\Downarrow\rangle\vert 0_f\rangle$ and $\vert n=1\rangle\leftrightarrow\vert\Uparrow\rangle\vert 1_f\rangle$. $2S^x$ flips $\Downarrow\to\Uparrow$ with amplitude 1, so $c^\dagger$ has the correct matrix element. The representation has a local $Z_2$ gauge redundancy ($S^x\to -S^x$, $f\to-f$), hence the name. A density-density interaction is a function of $S^z$ only, for instance

$$
U\,n_{\uparrow}n_{\downarrow} \to U\left(S^z_\uparrow + \tfrac12\right)\left(S^z_\downarrow + \tfrac12\right).
$$

At mean field the slave spins form a transverse-field Ising-like problem on one site, with effective transverse field proportional to the quasiparticle kinetic energy $\bar\varepsilon_\alpha\langle 2S^x\rangle$; $Z_\alpha = 4\langle S^x_\alpha\rangle^2$. Orbital-selective Mott transitions (one $Z_\alpha\to0$ while others stay finite) appear naturally [de'Medici, Georges and Biermann 2005]. Spin-flip and pair-hopping terms of the Kanamori interaction are not easily represented in the plain slave-spin language; this is one motivation for RISB.

---

## 13.6 Rotationally invariant slave bosons (RISB)

The KR bosons are labelled by a *single* configuration $\Gamma$. This is enough when the local Hamiltonian is diagonal in the occupation basis, but not when (i) the local density matrix is non-diagonal (crystal fields with off-diagonal elements, spin-orbit coupling), (ii) the interaction has spin-flip and pair-hopping terms (full Kanamori, Slater), or (iii) one wants spin-rotation invariance in magnetic phases [Li, Wölfle and Hirschfeld 1989]. Lechermann, Georges, Kotliar and Parcollet [Lechermann *et al.* 2007] solved this by giving the boson *two* labels.

### 13.6.1 Operator mapping

Let $\alpha = 1..M$ label the physical spin-orbitals of the correlated site and $\vert\Gamma\rangle$ ($2^M$ states) the physical local Fock states. Introduce $M$ quasiparticle fermions $f_a$ with their own Fock states $\vert n\rangle$ ($2^M$ states), and bosons $\phi_{\Gamma n}$, one for each pair with the same fermion-number parity (and, usually, the same particle number). The physical states are represented as

$$
\vert\underline\Gamma\rangle = \frac{1}{\sqrt{D_\Gamma}}\sum_n \phi^\dagger_{\Gamma n}\vert\text{vac}\rangle\otimes\vert n\rangle_f ,
\tag{13.20}
$$

where $D_\Gamma$ is a normalisation that will disappear at the saddle point. Arrange the bosons into a matrix $\phi$ with elements $\phi_{\Gamma n}$. The constraints that select the physical subspace are

$$
\sum_{\Gamma n}\phi^\dagger_{\Gamma n}\phi_{\Gamma n} = 1,
\tag{13.21}
$$

$$
\sum_{\Gamma n n'}\phi^\dagger_{\Gamma n'}\phi_{\Gamma n}\,\langle n\vert f^\dagger_a f_b\vert n'\rangle = f^\dagger_a f_b \qquad\text{for all } a,b .
\tag{13.22}
$$

In matrix notation with $[F^\dagger_a F_b]_{nn'} = \langle n\vert f^\dagger_af_b\vert n'\rangle$, these read $\mathrm{Tr}(\phi^\dagger\phi) = 1$ and $\mathrm{Tr}(\phi^\dagger\phi\, F^\dagger_aF_b) = f^\dagger_af_b$. Eq. (13.22) is $M^2$ constraints, not $M$: this is what makes the theory rotationally invariant — the quasiparticle density *matrix* is tied to the boson density matrix in any basis. The physical electron becomes

$$
c^\dagger_\alpha = \sum_a R_{a\alpha}[\phi]\; f^\dagger_a ,
\tag{13.23}
$$

a *matrix* $R$ that can rotate between physical orbitals $\alpha$ and quasiparticle orbitals $a$. At the saddle point (bosons condensed, $\phi$ a c-number matrix) Lechermann *et al.* fix $R$ by requiring the correct $U=0$ limit, which gives the generalisation of Eq. (13.13):

$$
\mathrm{Tr}\left(\phi^\dagger\, C^\dagger_\alpha\, \phi\, F_a\right) = \sum_b R_{b\alpha}\left[\Delta(1-\Delta)\right]^{1/2}_{ab},
\qquad \Delta_{ab} \equiv \mathrm{Tr}(\phi^\dagger\phi\,F^\dagger_aF_b).
\tag{13.24}
$$

Here $C^\dagger_\alpha$ is the matrix of $c^\dagger_\alpha$ in the $\Gamma$ basis, $F_a$ that of $f_a$ in the $n$ basis, and $\Delta$ is the quasiparticle density matrix. In the one-band case, with $\phi$ diagonal and $\phi_{e e} = e$, $\phi_{\sigma\sigma} = p_\sigma$, $\phi_{dd} = d$, Eq. (13.24) gives $R_\sigma\sqrt{n_\sigma(1-n_\sigma)} = e p_\sigma + p_{\bar\sigma}d$, i.e. the KR $z_\sigma$ of Eq. (13.14). (The ordering of indices in Eq. (13.24) is the convention we use throughout and in the lab; published papers differ by transpositions. When you implement RISB, fix one convention and verify it with the one-band limit and with gauge invariance, see 13.6.4.)

The local Hamiltonian (all local one-body terms plus the full interaction) is a functional of the boson density matrix alone:

$$
\langle H_{loc}\rangle = \mathrm{Tr}\left(\phi\,\phi^\dagger\, H_{loc}[C]\right),
\tag{13.25}
$$

where $H_{loc}[C]$ is the matrix of $H_{loc}$ in the physical $\Gamma$ basis. This is why RISB treats Slater/Kanamori interactions with spin-flip and pair hopping exactly at the local level: $H_{loc}$ is never decoupled.

### 13.6.2 The saddle-point Lagrangian

For a lattice with one correlated site per cell and bare Bloch Hamiltonian $\varepsilon_{\alpha\beta}(\mathbf k)$ (the correlated block; additional uncorrelated orbitals are added straightforwardly), the saddle-point Lagrange function at $T=0$, per site, is

$$
\begin{aligned}
\mathcal L =\;& \frac1N\sum_{\mathbf k}\mathrm{Tr}\!\left[\,\left(R\,\varepsilon(\mathbf k)R^\dagger + \lambda\right) \, \mathcal F(\mathbf k)\right] - \mathrm{Tr}(\lambda\,\Delta)
+ \mathrm{Tr}\left(\phi\phi^\dagger H_{loc}\right) \\
&+ \sum_{a\alpha}\Big[\mathcal D_{a\alpha}\Big(\mathrm{Tr}(\phi^\dagger C^\dagger_\alpha\phi F_a) - \sum_c R_{c\alpha}[\Delta(1-\Delta)]^{1/2}_{ac}\Big) + \text{c.c.}\Big]\\
&+ \sum_{ab}\lambda^c_{ab}\left(\mathrm{Tr}(\phi^\dagger\phi F^\dagger_aF_b) - \Delta_{ab}\right) + E^c\left(1 - \mathrm{Tr}\,\phi^\dagger\phi\right),
\end{aligned}
\tag{13.26}
$$

where $\mathcal F(\mathbf k) = f(R\varepsilon(\mathbf k)R^\dagger + \lambda)$ is the zero-temperature Fermi function of the *quasiparticle Hamiltonian*

$$
H_{qp}(\mathbf k) = R\,\varepsilon(\mathbf k)\,R^\dagger + \lambda .
\tag{13.27}
$$

The variables are: $R$ and $\lambda$ (quasiparticle renormalisation and level shifts), $\Delta$ (quasiparticle density matrix), $\phi$ (the boson matrix), and the Lagrange multipliers $\mathcal D$ (a "hybridisation"), $\lambda^c$ (the "bath levels") and $E^c$. Promoting $R$ and $\Delta$ to independent variables, with Eq. (13.24) and Eq. (13.22) imposed by multipliers, is what makes the equations tractable.

### 13.6.3 The saddle-point equations, written out

Stationarity with respect to each variable gives one equation. We write them for real symmetric matrices (time-reversal symmetric paramagnet with real orbitals, the common case); the complex case follows by keeping $R$ and $R^*$ independent.

**(i) Quasiparticle density matrix** (from $\partial/\partial\lambda$):

$$
\Delta_{ab} = \frac1N\sum_{\mathbf k}\left[f\big(H_{qp}(\mathbf k)\big)\right]_{ba} .
\tag{13.28}
$$

**(ii) Hybridisation** (from $\partial/\partial R$). Using $\partial\,\mathrm{Tr}[R\varepsilon R^\dagger\mathcal F]/\partial R_{a\alpha} = 2[\mathcal F R\varepsilon]_{a\alpha}$ for real matrices (Hellmann-Feynman: $\mathcal F$ is held fixed because the quasiparticle ground state is variational) and the derivative of the $\mathcal D$ term:

$$
\sum_c \left[\Delta(1-\Delta)\right]^{1/2}_{ac}\,\mathcal D_{c\alpha} = \frac1N\sum_{\mathbf k}\left[ f\big(H_{qp}(\mathbf k)\big)\, R\,\varepsilon(\mathbf k)\right]_{a\alpha}
\quad\Longrightarrow\quad
\mathcal D = [\Delta(1-\Delta)]^{-1/2}\,\mathcal K,\quad \mathcal K\equiv \frac1N\sum_{\mathbf k} f(H_{qp})R\,\varepsilon .
\tag{13.29}
$$

**(iii) Bath levels** (from $\partial/\partial\Delta$):

$$
\lambda^c_{ab} = -\lambda_{ab} - \sum_{\alpha c c'}\left(\mathcal D_{c\alpha}R_{c'\alpha}\;\frac{\partial\,[\Delta(1-\Delta)]^{1/2}_{c\,c'}}{\partial\Delta_{ab}} + \text{c.c.}\right).
\tag{13.30}
$$

For a scalar (one orbital per symmetry channel) this is simply

$$
\lambda^c = -\lambda - \mathcal D\,R\;\frac{1-2\Delta}{\sqrt{\Delta(1-\Delta)}} .
\tag{13.30'}
$$

For full matrices the derivative of the matrix function $g(\Delta) = [\Delta(1-\Delta)]^{1/2}$ is computed in the eigenbasis of $\Delta = U\,\mathrm{diag}(\delta_i)\,U^\dagger$ with the Daleckii-Krein formula: in that basis $\partial g_{ij}/\partial\Delta_{kl}$ is non-zero only for $(i,j) = (k,l)$ and equals the divided difference $[g(\delta_i) - g(\delta_j)]/(\delta_i-\delta_j)$ (or $g'(\delta_i)$ when $\delta_i = \delta_j$).

**(iv) The embedding problem** (from $\partial/\partial\phi^\dagger$). Stationarity with respect to $\phi^\dagger$ is a linear eigenvalue problem for the matrix $\phi$:

$$
H_{loc}\,\phi + \sum_{a\alpha}\left(\mathcal D_{a\alpha}\, C^\dagger_\alpha\,\phi\,F_a + \text{h.c.}\right) + \sum_{ab}\lambda^c_{ab}\,\phi\,F^\dagger_aF_b = E^c\,\phi .
\tag{13.31}
$$

Lanatà *et al.* [Lanatà *et al.* 2015] showed that Eq. (13.31) is exactly the Schrödinger equation of a finite *impurity + bath* Hamiltonian, if one maps the matrix $\phi_{\Gamma n}$ onto a state $\vert\Phi\rangle$ of $M$ impurity modes $c_\alpha$ and $M$ bath modes $f_a$ (with a particle-hole transformation on the bath):

$$
\boxed{\;H_{emb} = H_{loc}[c] + \sum_{a\alpha}\left(\mathcal D_{a\alpha}\,c^\dagger_\alpha f_a + \text{h.c.}\right) + \sum_{ab}\lambda^c_{ab}\, f_b f^\dagger_a\;},
\qquad H_{emb}\vert\Phi\rangle = E^c\vert\Phi\rangle,
\tag{13.32}
$$

with $\vert\Phi\rangle$ the ground state in the sector with **$M$ particles in total** (half filling of the $2M$ embedding modes). The particle-hole transformation is why the bath term appears as $f_bf^\dagger_a$.

**(v) Closing the loop.** The remaining two constraints become expectation values in $\vert\Phi\rangle$:

$$
\langle\Phi\vert f_b f^\dagger_a\vert\Phi\rangle = \Delta_{ab},
\qquad
\langle\Phi\vert c^\dagger_\alpha f_a\vert\Phi\rangle = \sum_c R_{c\alpha}[\Delta(1-\Delta)]^{1/2}_{ac}.
\tag{13.33}
$$

The physical local density matrix is $\langle\Phi\vert c^\dagger_\alpha c_\beta\vert\Phi\rangle$ and the total energy is

$$
E = \frac1N\sum_{\mathbf k}\mathrm{Tr}\left[R\varepsilon(\mathbf k)R^\dagger f(H_{qp}(\mathbf k))\right] + \langle\Phi\vert H_{loc}\vert\Phi\rangle .
\tag{13.34}
$$

Because the embedding state contains $M$ particles, $\sum_\alpha\langle c^\dagger_\alpha c_\alpha\rangle + \sum_a\langle f^\dagger_af_a\rangle = M$; with $\langle f^\dagger_af_a\rangle = 1 - \Delta_{aa}$ from Eq. (13.33) this gives $\sum_\alpha\langle n_\alpha\rangle_{phys} = \mathrm{Tr}\,\Delta$: the physical and quasiparticle densities coincide, which is the Gutzwiller constraint (13.5) in disguise.

!!! tip "The RISB solver loop (what your code should do)"
    Unknowns: $x = (R, \lambda)$, parametrised in a basis of Hermitian matrices that respect the point-group and spin symmetries (this removes redundant components and fixes most of the gauge freedom).

    1. Build $H_{qp}(\mathbf k) = R\varepsilon(\mathbf k)R^\dagger + \lambda$ on a $\mathbf k$ mesh; diagonalise; compute $\Delta$ (Eq. 13.28) and $\mathcal K$.
    2. Compute $\mathcal D$ from Eq. (13.29) and $\lambda^c$ from Eq. (13.30) (Daleckii-Krein for the derivative).
    3. Build $H_{emb}$ (Eq. 13.32) on $2M$ modes and find its ground state in the $M$-particle sector (dense ED for $M\le 6$, Lanczos for $M = 10$ $d$ shells, DMRG beyond).
    4. Residuals $F_1 = \langle f_bf^\dagger_a\rangle - \Delta_{ab}$, $F_2 = \langle c^\dagger_\alpha f_a\rangle - \sum_c R_{c\alpha}[\Delta(1-\Delta)]^{1/2}_{ac}$.
    5. Update $x$ with a quasi-Newton method (Broyden, or `scipy.optimize.root` with `hybr`) to solve $F(x) = 0$. Use continuation in $U$ (start from the previous solution), and handle $R\to 0$ separately (it is always a root: the trivially "localised" solution).

    The chemical potential: either fix $\mu$ (grand canonical; put $-\mu N$ into $H_{loc}$ or into $\lambda$) or fix the density, as the lab does.

### 13.6.4 Gauge freedom and checks

The RISB equations are invariant under a unitary rotation of the quasiparticle basis, $f\to uf$, which sends $R\to uR$, $\lambda\to u\lambda u^\dagger$, $\Delta\to u^*\Delta u^T$ (with our index conventions). Physical quantities (the local Green's function, $R^\dagger R$, the energy) are gauge invariant; individual matrices are not. A clean code therefore (a) fixes the gauge by symmetry, and (b) checks gauge invariance numerically by solving in a rotated basis. Other mandatory checks: $U = 0$ gives $R = 1$, $\lambda = 0$; the one-band half-filled limit reproduces BR, Eq. (13.10), to machine precision (our lab finds $\max\vert Z_{RISB} - Z_{BR}\vert = 3.8\times10^{-15}$); the atomic limit ($\varepsilon(\mathbf k)\to0$) gives $R=0$ and the exact atomic ground-state energy.

---

## 13.7 Equivalence of the RISB saddle point and the multi-orbital Gutzwiller approximation

The multi-orbital Gutzwiller wavefunction [Bünemann, Weber and Gebhard 1998] generalises Eq. (13.2) to a local operator

$$
P_i = \sum_{\Gamma\Gamma'}\lambda_{\Gamma\Gamma'}\,\vert\Gamma\rangle_i\langle\Gamma'\vert ,
$$

acting on a Slater determinant $\vert\Psi_0\rangle$, with the Gutzwiller constraints $\langle P_i^\dagger P_i\rangle_0 = 1$ and $\langle P_i^\dagger P_i\, c^\dagger_{i\alpha}c_{i\beta}\rangle_0 = \langle c^\dagger_{i\alpha}c_{i\beta}\rangle_0$. In infinite dimensions the energy becomes a functional of the variational matrix $\lambda$ and of $\vert\Psi_0\rangle$ with exactly the structure of Eq. (13.26). The dictionary [Bünemann and Gebhard 2007; Lanatà *et al.* 2015] is

| RISB | multi-orbital GA |
|---|---|
| boson matrix $\phi_{\Gamma n}$ | $\lambda_{\Gamma\Gamma'}\,\sqrt{P^0_{\Gamma'n}}$ (variational matrix times square root of uncorrelated configuration probabilities) |
| $\mathrm{Tr}\,\phi^\dagger\phi = 1$, Eq. (13.22) | the two Gutzwiller constraints |
| $R$, Eq. (13.24) | Gutzwiller renormalisation matrix of $c^\dagger$ |
| quasiparticle Slater determinant | $\vert\Psi_0\rangle$ |
| $\Delta$ | $\langle c^\dagger c\rangle_0$ (uncorrelated local density matrix) |

Hence the RISB saddle point at $T=0$ *is* the multi-orbital GA, and everything we compute with the embedding solver is also a statement about the variational Gutzwiller wavefunction in infinite dimensions. A practical corollary: the RISB energy is an upper bound for the ground-state energy only in infinite dimensions; in finite dimensions the GA is an approximation to the variational energy, not a bound.

---

## 13.8 Multi-orbital physics: Hund's coupling and orbital-selective Mott transitions

### 13.8.1 Kanamori interaction

For two orbitals ($a = 1,2$) the rotationally invariant Kanamori Hamiltonian is

$$
\begin{aligned}
H_K =\;& U\sum_a n_{a\uparrow}n_{a\downarrow} + U'\sum_{\sigma}n_{1\sigma}n_{2\bar\sigma} + (U'-J)\sum_\sigma n_{1\sigma}n_{2\sigma}\\
&- J\left(c^\dagger_{1\uparrow}c_{1\downarrow}c^\dagger_{2\downarrow}c_{2\uparrow} + \text{h.c.}\right) + J\left(c^\dagger_{1\uparrow}c^\dagger_{1\downarrow}c_{2\downarrow}c_{2\uparrow} + \text{h.c.}\right),\qquad U' = U - 2J .
\end{aligned}
\tag{13.35}
$$

The two-electron spectrum is: spin triplet at $U' - J = U-3J$ (three states); inter-orbital singlet at $U'+J = U - J$; intra-orbital pair states $\vert\uparrow\downarrow,0\rangle\pm\vert0,\uparrow\downarrow\rangle$ at $U\pm J$. (The lab asserts exactly this multiplet structure before using $H_K$.) Hund's coupling has two faces [Georges, de' Medici and Mravlje 2013]:

* at half filling of the shell (here $n = 2$ in two orbitals), it *lowers* the critical $U$ for the Mott transition, because the atomic gap $\Delta_{at} = E(N+1)+E(N-1)-2E(N)$ grows as $U + (M-1)J$ for $M$ orbitals at half filling (for two orbitals: $U + J$);
* away from half filling it *raises* $U_c$ but makes the metal strongly correlated at low energy (small $Z$, large $m^*/m$) — the *Hund's metal* (Chapter [26](ch26-hunds-metals.md)).

Hund's coupling also *decouples* orbitals: it suppresses inter-orbital charge fluctuations (pair hopping is weak compared with the energy cost of breaking a high-spin state), so each orbital tends to undergo its own Mott transition. With unequal bandwidths, the narrow band can localise while the wide band stays metallic: the **orbital-selective Mott phase** (OSMP), proposed for Ca$_{2-x}$Sr$_x$RuO$_4$ [Anisimov *et al.* 2002] and studied in model calculations with many methods [Koga *et al.* 2004; de'Medici, Georges and Biermann 2005].

### 13.8.2 What the RISB solver finds

The lab solves Eq. (13.32)-(13.33) for two semicircular bands of half-bandwidths $W_1 = 1$ and $W_2 = 0.5$ at half filling, with the Kanamori interaction (13.35). By particle-hole symmetry $\lambda = \lambda^c = 0$ and $\Delta = 1/2$; $R$ is diagonal in orbital and spin, and Eq. (13.29) gives $\mathcal D_a = 2R_aT_a$, where $T_a = -2W_a/(3\pi)$ is the per-spin kinetic energy of band $a$. The embedding problem has $8$ modes and the $4$-particle sector has $70$ states. Results (printed by the lab):

| $J/U$ | $U$ | $Z_1$ (wide) | $Z_2$ (narrow) |
|---|---|---|---|
| 0 | 1.0 | 0.8688 | 0.8004 |
| 0 | 2.0 | 0.6586 | 0.5649 |
| 0 | 3.0 | 0.3557 | 0.2920 |
| 0.25 | 1.0 | 0.8516 | 0.6099 |
| 0.25 | 2.0 | 0.0460 | 0.0000 |
| 0.25 | 3.0 | 0.0000 | 0.0000 |

For $J=0$ the two orbitals lock together and localise at the same $U\approx 3.9$ (inter-orbital charge fluctuations make them share one transition). For $J/U = 0.25$ the narrow band localises first ($Z_2<10^{-4}$ from $U \approx 1.50$) while the wide band remains metallic up to $U\approx 2.05$: an orbital-selective window. Note also how strongly $J$ reduces the critical interaction at half filling, as anticipated from the atomic gap argument.

![Two-orbital RISB with Kanamori interaction](../figures/ch13/two_orbital_osmt.png)

### 13.8.3 Kagome metals and flat bands

Kagome metals add two twists.

**Flat bands.** In single-site GA/RISB the lattice enters only through $\bar\varepsilon(n)$ (or $\mathcal K$ in the multi-orbital case). The lab shows (right panel of the figure in Lab 13) that $Z(n)$ for kagome is almost indistinguishable from the Bethe and square lattices at the same $U/U_c(n=1)$, *including* fillings where the flat band is partially occupied ($4/3 < n < 2$ for $t>0$). This is not a physical statement about flat bands; it is a limitation. A partially filled flat band has zero kinetic energy *within the band*, so physically any $U$ is "strong" for it: flat-band ferromagnetism (Mielke, Tasaki) and Wigner-crystal-like or charge-ordered states become candidates. Single-site slave-particle theories miss this because the flat band is made of destructive interference between sites: its states live on hexagons, i.e. on *clusters*. To see flat-band physics in a slave-particle framework you need either (a) a cluster RISB on the kagome triangle or hexagon (the embedding problem then involves molecular orbitals), or (b) a theory that resolves the orbital (sublattice/$d$-orbital) character, so that $\mathcal K$ differs between flat-band-dominated and dispersive orbitals. This is the subject of the research project.

**Multi-orbital $d$ manifolds.** In AV$_3$Sb$_5$ (A = K, Rb, Cs) the V $d$ orbitals give several bands near $\varepsilon_F$ (van Hove singularities at M of different sublattice and orbital character); in FeGe, Fe$_3$Sn$_2$, and CoSn the flat bands carry specific $d$ characters. Multi-orbital RISB/slave-spin calculations on Wannier Hamiltonians (Chapter [16](ch16-ab-initio-downfolding.md)) give orbital-resolved $Z_a$, which can be compared with ARPES band renormalisations. Typical outcome: AV$_3$Sb$_5$ are moderately correlated metals, while flat-band Fe- and Co-based kagome compounds show stronger, orbital-dependent renormalisation. Use such numbers as qualitative guidance only and check the current literature for the specific compound.

---

## 13.9 Limitations: what the saddle point cannot do

1. **No Hubbard bands.** At the KR/RISB saddle point the electron spectral function is $A(\mathbf k,\omega) = Z\,\delta(\omega - Z\varepsilon_{\mathbf k} - \lambda + \mu)$: the missing weight $1-Z$ is simply *absent*, not transferred to $\pm U/2$. The Hubbard bands live in the boson (slave) Green's functions and require at least Gaussian fluctuations around the saddle point, or time-dependent GA. Compare DMFT (Chapter [14](ch14-dmft.md)), which produces the three-peak spectrum with exact sum rules.
2. **The Mott insulator is featureless.** At $U>U_c$, $R=0$: the insulator has zero kinetic energy and its spins are free (no superexchange $J = 4t^2/U$, Chapter [7](ch07-strong-coupling.md)). Consequently the BR transition is continuous at $T=0$ and there is no coexistence region; in DMFT the transition is first order at $T>0$.
3. **Temperature.** The saddle-point free energy contains the quasiparticle entropy but not the entropy of the local moments. The finite-$T$ Mott transition and the "bad-metal" regime are poorly described.
4. **Fluctuations and gauge fields.** Slave-particle representations have local gauge redundancies (U(1) for KR and rotors, $Z_2$ for slave spins). At mean field the gauge field is frozen; beyond it, gauge fluctuations can confine the slave particles (the fate of a spinon Fermi surface is a gauge-theory question, Chapter [24](ch24-spin-liquids.md)). Condensation of a slave boson is an artefact in finite dimensions (it "breaks" a gauge symmetry); physical quantities are gauge invariant.
5. **Single site.** Non-local correlations (Chapter [15](ch15-beyond-dmft.md)) — superexchange-driven pseudogaps, $d$-wave pairing, bond order on kagome — are absent unless one uses cluster versions.

Where slave particles shine: ground-state energetics and quasiparticle renormalisations of *multi-orbital* metals at a tiny fraction of the cost of DMFT, structural relaxations and phase stability (DFT+GA/RISB), and quick scans over parameters (filling, $J$, crystal fields) to map where the interesting physics is before turning on expensive DMFT.

---

## 13.10 Worked examples

### Worked example 13.1 — Brinkman-Rice on the Bethe lattice

For the semicircular DOS $\rho(\varepsilon) = \frac{2}{\pi D^2}\sqrt{D^2-\varepsilon^2}$:

$$
\bar\varepsilon_\sigma = \int_{-D}^0 \varepsilon\,\frac{2}{\pi D^2}\sqrt{D^2-\varepsilon^2}\,d\varepsilon
= \frac{2}{\pi D^2}\left[-\frac13 (D^2-\varepsilon^2)^{3/2}\right]_{-D}^{0}\cdot(-1)\cdot(-1)
= -\frac{2D}{3\pi}.
$$

(Use $\frac{d}{d\varepsilon}(D^2-\varepsilon^2)^{3/2} = -3\varepsilon(D^2-\varepsilon^2)^{1/2}$, so $\int\varepsilon\sqrt{D^2-\varepsilon^2}\,d\varepsilon = -\tfrac13(D^2-\varepsilon^2)^{3/2}$; evaluated from $-D$ to $0$ it gives $-D^3/3$.) Then $\bar\varepsilon = 2\bar\varepsilon_\sigma = -4D/(3\pi)$ and

$$
U_c = 8\vert\bar\varepsilon\vert = \frac{32}{3\pi}D \approx 3.395\,D .
$$

The lab prints `U_c = 3.39531 D (32/(3 pi) = 3.39531)`. The DMFT values for the same model are $U_{c2}\approx 2.9$-$3.0\,D$ at $T=0$ (Chapter 14): the GA overestimates the critical interaction by roughly 15%, a typical accuracy for ground-state quantities near the transition.

### Worked example 13.2 — RISB off half filling

At $n = 0.8$ on the Bethe lattice the lab solves for $(R,\mu)$ and compares with direct GA minimisation. At $U = 6D$: $Z_{RISB} = Z_{GA} = 0.433155$, $d = 0.003701$, $E = -0.154810\,D$ in both. For $U\to\infty$, $d\to0$ and $Z\to(1-n)/(1-n/2) = 1/3$; the solver gives $Z(U=400D) = 0.33447$. The metal never localises away from half filling: $Z\approx 2\delta$ for small doping $\delta$ — the GA version of the "doped Mott insulator" with carrier density $\delta$.

---

## Lab 13 — Gutzwiller, Brinkman-Rice and a RISB solver

Run from the repository root:

```bash
python3 code/labs/ch13_slave_particles.py
```

Runtime: about 10 s. The script:

1. computes $\bar\varepsilon_\sigma(n)$ for the Bethe lattice (closed form), the square lattice ($200^2$ $\mathbf k$ points) and the kagome lattice ($120^2\times3$ states), and checks the closed forms $-2D/(3\pi)$ and $-8t/\pi^2$;
2. minimises the GA energy (13.7) numerically and checks it against Eq. (13.10);
3. solves the single-band RISB equations in embedding form (`embed_single`, `risb_single`): unknowns $(R,\mu)$ at fixed $n$, $\lambda = -R^2\varepsilon_F^0$, $\mathcal D$ from (13.29), $\lambda^c$ from (13.30'), and the 4-mode embedding problem;
4. solves the two-orbital Kanamori problem of Section 13.8.

Key printed numbers:

```text
check passed: Bethe T(n=1) = -2D/(3 pi) = -0.212207
square lattice T(n=1) per spin = -0.81054 t   (exact -8/pi^2 = -0.81057)
kagome lattice T(n=1) per spin = -0.86441 t
  Bethe  : U_c = 3.39531 D   (32/(3 pi) = 3.39531)
  square : U_c = 12.9686 t   (W = 8t, U_c/W = 1.621)
  kagome : U_c = 13.8306 t   (W = 6t, U_c/W = 2.305)
max |Z_RISB - Z_BR| over U in [0, 3.8] = 3.77e-15
  kagome (t>0, flat band on top)   Z(0.9)=0.277  Z(1.1)=0.269  Z(1.7)=0.872
```

![Densities of states of the three test beds](../figures/ch13/dos_test_beds.png)

![Brinkman-Rice Z(U) and GA Z(n)](../figures/ch13/ga_brinkman_rice.png)

What to look for:

* Left panel: all three lattices collapse on $1-(U/U_c)^2$ once $U$ is measured in units of their own $U_c$; the RISB solver (red dashed) lies on top.
* Right panel: $Z(n)$ is V-shaped around $n=1$ and almost lattice independent; kagome deviates slightly and asymmetrically ($Z(0.9) = 0.277$ vs $Z(1.1) = 0.269$) because its DOS is not particle-hole symmetric. Nothing special happens across the flat-band fillings (shaded): a single-site theory cannot see the flat band.

Try this:

1. Replace the kagome sign convention by $t\to -t$ (flat band at the *bottom*, filled first). Compute $\bar\varepsilon(n)$ for $n<2/3$ and explain why the GA gives a perfectly ordinary metal there.
2. In `risb_two`, make the interaction Ising-like (drop the spin-flip and pair-hopping lines in `kanamori`) and compare the OSMT window. Which result do you trust more, and why?
3. Add a crystal-field splitting $\pm\Delta_{cf}/2$ between the two orbitals; you will then need $\lambda\neq0$, $\lambda^c\neq0$ and a two-dimensional root search per orbital. Track how $Z_1, Z_2$ and the orbital polarisation evolve.

---

## Quiz

**Q1 (single answer).** In the Gutzwiller approximation for the one-band Hubbard model, the lattice enters the energy functional through:

- **A.** the full density of states $\rho(\varepsilon)$
- **B.** only the bare kinetic energy $\bar\varepsilon(n)$ of the Fermi sea
- **C.** the Fermi velocity
- **D.** the nesting vector

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (13.7): $E = \sum_\sigma q_\sigma(d)\bar\varepsilon_\sigma + Ud$; $q_\sigma$ depends only on $d$ and $n_\sigma$.
    2. Hence any two lattices with the same $\bar\varepsilon(n)$ give identical GA results; the DOS shape enters only through its first moment over the occupied states.
    3. A is therefore too much information, C and D do not appear.

**Q2 (multiple answers).** Which statements about the Brinkman-Rice transition are true?

- **A.** $Z$ vanishes as $1-(U/U_c)^2$.
- **B.** At $U_c$ the double occupancy vanishes.
- **C.** The insulator has Hubbard bands at $\pm U/2$.
- **D.** The insulating state has zero energy in the GA.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: Eq. (13.10).
    2. B: $d = (1-U/U_c)/4\to0$.
    3. C is false: the GA has no Hubbard bands; the insulator is a set of free localised spins with no charge dynamics.
    4. D: $E = -\vert\bar\varepsilon\vert(1-U/U_c)^2 \to 0$, and stays zero for $U>U_c$ ($q = 0$, $d = 0$).

**Q3 (single answer).** The square-root factors in the KR $z$ operator, Eq. (13.13), are introduced because:

- **A.** they are required by the constraints
- **B.** they equal 1 in the physical subspace and make the saddle point exact at $U=0$
- **C.** they make $z$ Hermitian
- **D.** they enforce Luttinger's theorem

??? success "Answer and line-by-line reasoning"
    **B.**

    1. On physical states each factor is $1$, so any such factor is an allowed rewriting of the same operator.
    2. Without them, the saddle point at $U = 0$ gives $z^2 = (ep + pd)^2 \neq 1$ (for $n=1$, $e=d=1/2$, $p=1/\sqrt2$ in amplitude units, $z^2 = 1/2$): the free limit would be wrong.
    3. With them, $z^2 = (ep+pd)^2/[n_\sigma(1-n_\sigma)] = 1$ at the uncorrelated values.

**Q4 (single answer).** In the RISB theory, the number of constraints of type (13.22) for $M$ spin-orbitals is:

- **A.** $M$
- **B.** $M^2$
- **C.** $2^M$
- **D.** $4^M$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (13.22) holds for every pair $(a,b)$, i.e. for the full quasiparticle density matrix.
    2. That is $M^2$ complex constraints (Hermiticity reduces the independent real ones to $M^2$ real numbers).
    3. KR had only the $M$ diagonal ones; the off-diagonal ones are what make RISB rotationally invariant.

**Q5 (multiple answers).** In the embedding formulation of RISB:

- **A.** The embedding Hamiltonian has $2M$ modes.
- **B.** Its ground state is sought in the sector with $M$ particles.
- **C.** The bath levels $\lambda^c$ are free parameters fitted to a hybridisation function.
- **D.** The physical local density equals $\mathrm{Tr}\,\Delta$ at the solution.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: $M$ impurity modes $c_\alpha$ plus $M$ bath modes $f_a$.
    2. B: half filling of the embedding space follows from the mapping of the matrix $\phi$ to a state.
    3. C is false: $\lambda^c$ is fixed by Eq. (13.30); there is no fit (contrast with ED-DMFT, Chapter 14).
    4. D: shown below Eq. (13.34).

**Q6 (single answer).** Why does the KR/RISB saddle point give no Hubbard bands?

- **A.** Because $U$ is treated in Hartree-Fock.
- **B.** Because the bosons are condensed c-numbers, so the electron Green's function is $Z$ times a free quasiparticle propagator.
- **C.** Because the constraints are violated.
- **D.** Because the Fermi function is evaluated at $T=0$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $c^\dagger = R f^\dagger$ with $R$ a number gives $G_c = R^2 G_f$, a single pole per $\mathbf k$.
    2. The incoherent weight $1-Z$ would come from boson dynamics (fluctuations), which the saddle point freezes.
    3. A is wrong: $U$ enters through $\mathrm{Tr}(\phi\phi^\dagger H_{loc})$ exactly at the local level.

**Q7 (multiple answers).** Slave rotors versus KR slave bosons:

- **A.** Slave rotors give Hubbard bands at mean-field level.
- **B.** Slave rotors describe Hund's coupling naturally.
- **C.** The slave-rotor Mott insulator has a spinon Fermi surface at mean field.
- **D.** Both have a local gauge redundancy.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: the disordered rotor has charge excitations at $\pm U/2$ (Problem 13.6); convolution with spinons gives Hubbard bands.
    2. B is false: the rotor couples to the total charge only; all flavours are equivalent.
    3. C: spinons keep their band, renormalised by $Q_\theta$, even when $\langle e^{i\theta}\rangle = 0$.
    4. D: U(1) phase redundancy $f\to fe^{i\chi}$, $\theta\to\theta-\chi$ (rotor), and U(1) for KR.

**Q8 (single answer).** In the two-orbital lab with $W_2 = W_1/2$, which statement best describes the effect of $J/U = 0.25$ compared with $J=0$?

- **A.** It raises both critical interactions.
- **B.** It locks the two orbitals together.
- **C.** It lowers the critical interactions and separates them, opening an orbital-selective window.
- **D.** It has no effect at half filling.

??? success "Answer and line-by-line reasoning"
    **C.**

    1. At half filling Hund's coupling increases the atomic gap ($\propto U+J$ for two orbitals), lowering $U_c$.
    2. It suppresses inter-orbital charge fluctuations, decoupling the orbitals.
    3. The lab: $J=0$ gives one transition near $U\approx3.9$; $J/U = 0.25$ gives $U_{c,2}\approx1.50$ and $U_{c,1}\approx2.05$.

**Q9 (single answer).** For the kagome lattice at $U = 1.5\,U_c(n=1)$ the GA gives $Z(1.7)\approx0.87$, close to the Bethe value. The best interpretation is:

- **A.** Kagome flat bands are weakly correlated.
- **B.** Single-site GA cannot resolve the flat band because it sees only $\bar\varepsilon(n)$.
- **C.** The flat band is empty at $n = 1.7$.
- **D.** The GA is exact for flat bands.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. With $t>0$ the flat band at $+2t$ starts filling at $n = 4/3$, so at $n=1.7$ it is partially filled: C is false.
    2. The GA energy depends on the lattice only through $\bar\varepsilon(n)$, which is smooth across the flat-band filling.
    3. Physically a partially filled flat band is strongly correlated for any $U$; A and D contradict this.

**Q10 (multiple answers).** Which are genuine limitations of the RISB saddle point?

- **A.** The Mott insulator has no superexchange.
- **B.** It cannot treat spin-flip and pair-hopping terms.
- **C.** The local-moment entropy is missing at $T>0$.
- **D.** It violates Luttinger's theorem in the metal.

??? success "Answer and line-by-line reasoning"
    **A and C.**

    1. A: $R = 0$ in the insulator kills all inter-site processes.
    2. B is false: $H_{loc}$ is treated exactly in the embedding problem, including spin flip and pair hopping.
    3. C: only quasiparticle entropy enters the saddle-point free energy.
    4. D is false: $\lambda$ adjusts so that the quasiparticle Fermi volume equals the electron count.

**Q11 (single answer).** The Daleckii-Krein formula is needed in a RISB code to:

- **A.** diagonalise the embedding Hamiltonian
- **B.** differentiate the matrix function $[\Delta(1-\Delta)]^{1/2}$ with respect to $\Delta$
- **C.** compute the Fermi function
- **D.** fix the gauge

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (13.30) contains $\partial[\Delta(1-\Delta)]^{1/2}/\partial\Delta_{ab}$ for a matrix $\Delta$.
    2. For a matrix function $g(\Delta)$ the derivative in the eigenbasis of $\Delta$ is the matrix of divided differences $[g(\delta_i)-g(\delta_j)]/(\delta_i-\delta_j)$: the Daleckii-Krein formula.
    3. The other items are unrelated operations.

---

## Practice problems

### Problem 13.1 — Brinkman-Rice $U_c$ for a flat (rectangular) DOS  (difficulty: ★☆☆)

Consider $\rho(\varepsilon) = 1/W$ for $\vert\varepsilon\vert<W/2$. Compute $U_c$ at half filling and $Z(U)$.

??? success "Solution (line by line)"
    **Step 1.** Per-spin kinetic energy at half filling:

    $$
    \bar\varepsilon_\sigma = \int_{-W/2}^0 \frac{\varepsilon}{W}\,d\varepsilon = \frac1W\left[\frac{\varepsilon^2}{2}\right]_{-W/2}^0 = -\frac{W}{8}.
    $$

    **Step 2.** Both spins: $\bar\varepsilon = -W/4$.

    **Step 3.** Eq. (13.9):

    $$
    \boxed{U_c = 8\cdot\frac W4 = 2W}, \qquad Z = 1 - \left(\frac{U}{2W}\right)^2 .
    $$

    **Sanity check.** For the semicircle with $W = 2D$, $U_c = 3.40D = 1.70W$, a bit smaller than $2W$: the semicircle puts less weight at the band edges, so its occupied states have less kinetic energy per unit bandwidth. Units: energy, correct.

### Problem 13.2 — The general $q$ factor and its limits  (difficulty: ★★☆)

(a) Show that Eq. (13.6) gives $q_\sigma = 1$ at the uncorrelated double occupancy for any $n_\uparrow, n_\downarrow$. (b) Show that for $d = 0$, $q_\sigma = (1-n)/(1-n_\sigma)$. (c) For the paramagnet at $n = 1-\delta$, expand $Z$ to first order in $\delta$ at $U = \infty$.

??? success "Solution (line by line)"
    **Step 1 (a).** Uncorrelated: $d = n_\uparrow n_\downarrow$, so $p_\sigma = n_\sigma - n_\uparrow n_\downarrow = n_\sigma(1-n_{\bar\sigma})$, $p_{\bar\sigma} = n_{\bar\sigma}(1-n_\sigma)$, $e = 1-n_\uparrow-n_\downarrow + n_\uparrow n_\downarrow = (1-n_\uparrow)(1-n_\downarrow)$.

    **Step 2.** $\sqrt{e p_\sigma} = \sqrt{(1-n_\sigma)(1-n_{\bar\sigma})n_\sigma(1-n_{\bar\sigma})} = (1-n_{\bar\sigma})\sqrt{n_\sigma(1-n_\sigma)}$.

    **Step 3.** $\sqrt{d p_{\bar\sigma}} = \sqrt{n_\sigma n_{\bar\sigma}\,n_{\bar\sigma}(1-n_\sigma)} = n_{\bar\sigma}\sqrt{n_\sigma(1-n_\sigma)}$.

    **Step 4.** Sum: $\sqrt{n_\sigma(1-n_\sigma)}\,[(1-n_{\bar\sigma}) + n_{\bar\sigma}] = \sqrt{n_\sigma(1-n_\sigma)}$; squared and divided by $n_\sigma(1-n_\sigma)$: $q_\sigma = 1$.

    **Step 5 (b).** $d = 0$: $e = 1-n$, $p_\sigma = n_\sigma$; $q_\sigma = (1-n)n_\sigma/[n_\sigma(1-n_\sigma)] = (1-n)/(1-n_\sigma)$.

    **Step 6 (c).** $n_\sigma = (1-\delta)/2$: $1-n_\sigma = (1+\delta)/2$, so

    $$
    \boxed{Z = \frac{2\delta}{1+\delta} = 2\delta - 2\delta^2 + O(\delta^3)} .
    $$

    **Sanity check.** $Z\to0$ at $\delta = 0$ (Mott insulator); the lab gives $1/3$ at $\delta = 0.2$: $0.4/1.2 = 1/3$. ✓.

### Problem 13.3 — KR saddle point equals Brinkman-Rice  (difficulty: ★★☆)

At half filling in the paramagnet, use the KR constraints to eliminate $e$ and $p$ in favour of $d$ (amplitudes), write the energy per site and minimise it. Show that you recover Eq. (13.10).

??? success "Solution (line by line)"
    **Step 1.** Half filling and particle-hole symmetry: $e = d$ (amplitudes). Constraint $n_\sigma = p^2 + d^2 = 1/2$ gives $p^2 = 1/2 - d^2$. The completeness $e^2 + 2p^2 + d^2 = 2d^2 + 1 - 2d^2 = 1$ is then automatic.

    **Step 2.** $z^2 = (ep + pd)^2/[n_\sigma(1-n_\sigma)] = (2dp)^2/(1/4) = 16d^2p^2 = 16 d^2(1/2 - d^2) = 8d^2(1-2d^2)$.

    **Step 3.** With $D_d\equiv d^2$ (the probability), $z^2 = 8D_d(1-2D_d)$, identical to Eq. (13.8).

    **Step 4.** The quasiparticle sea at fixed density is the bare one (the Lagrange multiplier $\lambda$ only shifts the band), so the kinetic energy is $z^2\bar\varepsilon$. The interaction is $U\langle d^\dagger d\rangle = UD_d$. Hence $E = 8D_d(1-2D_d)\bar\varepsilon + UD_d$: the GA functional.

    **Step 5.** Minimising as in Section 13.2.4:

    $$
    \boxed{D_d = \tfrac14(1 - U/U_c),\quad Z = 1-(U/U_c)^2,\quad U_c = 8\vert\bar\varepsilon\vert}.
    $$

    **Sanity check.** $U=0$: $D_d = 1/4 = n_\uparrow n_\downarrow$, $Z = 1$.

### Problem 13.4 — The square-lattice $U_c$  (difficulty: ★★☆)

Show that the half-filled square lattice with $\varepsilon_{\mathbf k} = -2t(\cos k_x + \cos k_y)$ has $\bar\varepsilon = -16t/\pi^2$, hence $U_c = 128t/\pi^2$. Compare with the lab.

??? success "Solution (line by line)"
    **Step 1.** At half filling, by particle-hole symmetry of the spectrum the occupied states are exactly those with $\varepsilon_{\mathbf k}<0$, so per spin $\bar\varepsilon_\sigma = \frac1N\sum_{\mathbf k}\varepsilon_{\mathbf k}\theta(-\varepsilon_{\mathbf k}) = -\frac12\langle\vert\varepsilon_{\mathbf k}\vert\rangle$, where $\langle\cdot\rangle$ is the BZ average.

    **Step 2.** Write $\cos k_x + \cos k_y = 2\cos u\cos v$ with $u = (k_x+k_y)/2$, $v = (k_x-k_y)/2$. The map $(k_x,k_y)\to(u,v)$ sends the BZ torus to a region on which $(u,v)$ are uniformly distributed (the Jacobian is constant), so $\langle\vert\cos k_x+\cos k_y\vert\rangle = 2\langle\vert\cos u\vert\rangle\langle\vert\cos v\vert\rangle$.

    **Step 3.** $\langle\vert\cos u\vert\rangle = \frac{1}{2\pi}\int_0^{2\pi}\vert\cos u\vert du = \frac{2}{\pi}$.

    **Step 4.** Hence $\langle\vert\varepsilon\vert\rangle = 2t\cdot2\cdot(2/\pi)^2 = 16t/\pi^2$ and $\bar\varepsilon_\sigma = -8t/\pi^2 = -0.81057t$.

    **Step 5.** $\bar\varepsilon = -16t/\pi^2$, $\boxed{U_c = 128t/\pi^2 \approx 12.969\,t}$.

    **Sanity check.** The lab gives $\bar\varepsilon_\sigma = -0.81054t$ ($200^2$ mesh) and $U_c = 12.9686t$. ✓

### Problem 13.5 — Flat band at the bottom: what the GA says and what it misses  (difficulty: ★★☆)

Take the kagome lattice with the opposite sign, $H_0 = +t\sum c^\dagger c$ ($t>0$), so the flat band lies at $E = -2t$ and is filled first. (a) Compute $\bar\varepsilon(n)$ for $0 < n \le 2/3$. (b) Find the GA $Z$ at $U\to\infty$ for $n = 1/3$. (c) Explain why this answer is physically misleading.

??? success "Solution (line by line)"
    **Step 1 (a).** The flat band contains $1/3$ of all states per spin, i.e. up to $n_\sigma = 1/3$, $n = 2/3$. All its states have $\varepsilon = -2t$. Per site per spin, $\bar\varepsilon_\sigma = -2t\,n_\sigma$, so $\boxed{\bar\varepsilon(n) = -2t\,n}$ for $n\le2/3$.

    **Step 2 (b).** At $U\to\infty$, $d = 0$ and $Z = (1-n)/(1-n/2)$; at $n = 1/3$: $Z = (2/3)/(5/6) = \boxed{4/5}$.

    **Step 3 (c).** The GA treats the flat-band electrons as if they had kinetic energy $-2t$ each, which can be "renormalised" by $q$. But the $-2t$ is a *constant* energy for every state in the band: there is no dispersion to renormalise, and the many-body problem within the flat band is pure interaction. Physically the ground state of a partially filled kagome flat band with repulsive $U$ is ferromagnetic at and near particular fillings (Mielke-Tasaki flat-band ferromagnetism) and generally strongly correlated; a paramagnetic Fermi liquid with $Z = 0.8$ is the wrong answer.

    **Sanity check.** Any single-site theory whose only lattice input is $\bar\varepsilon(n)$ must make this mistake; it would give the same $Z$ for a dispersive band with the same average energy.

### Problem 13.6 — Hubbard bands from the slave rotor  (difficulty: ★★☆)

For a single site ($t=0$) and $N = 2$, the rotor Hamiltonian is $H = \frac U2 L^2$ with $L\in\mathbb Z$ and the constraint fixing $L = 0$ in the half-filled ground state. Compute the rotor Green's function $G_X(\tau) = \langle T e^{i\theta(\tau)}e^{-i\theta(0)}\rangle$ at $T=0$ and show its spectral function has poles at $\omega = \pm U/2$.

??? success "Solution (line by line)"
    **Step 1.** $e^{i\theta}$ raises $L$ by one: $e^{i\theta}\vert L\rangle = \vert L+1\rangle$. Eigenvalues $E_L = UL^2/2$.

    **Step 2.** For $\tau>0$: $G_X(\tau) = \langle0\vert e^{H\tau}e^{i\theta}e^{-H\tau}e^{-i\theta}\vert0\rangle = e^{-(E_{-1}-E_0)\tau} = e^{-U\tau/2}$.

    **Step 3.** For $\tau<0$: $G_X(\tau) = \langle0\vert e^{-i\theta}e^{H\tau}e^{i\theta}e^{-H\tau}\vert0\rangle = e^{(E_{1}-E_0)\tau} = e^{U\tau/2}$.

    **Step 4.** Fourier transform (bosonic $\nu_n$): $G_X(i\nu_n) = \int_{-\infty}^{\infty}d\tau\,e^{i\nu_n\tau}G_X(\tau) = \frac{1}{U/2 - i\nu_n} + \frac{1}{U/2 + i\nu_n} = \frac{U}{(U/2)^2+\nu_n^2}$.

    **Step 5.** Continue $i\nu_n\to\omega+i0$: poles at $\boxed{\omega = \pm U/2}$ with weights $\mp1$ (spectral function odd, as for a bosonic correlator).

    **Step 6.** The electron Green's function in the mean-field theory is the convolution of the spinon and rotor spectra; with spinons at $\omega\approx0$ the electron spectrum has peaks at $\pm U/2$: the Hubbard bands. Sanity check: the atomic Green's function of the half-filled Hubbard site is $\frac12[1/(\omega-U/2)+1/(\omega+U/2)]$, poles at $\pm U/2$. ✓

### Problem 13.7 — The scalar RISB equations from the Lagrangian  (difficulty: ★★★)

For one band, paramagnetic, real variables, take the Lagrangian per spin

$$
\mathcal L_\sigma = R^2 T(\lambda, R) + \lambda(\langle f^\dagger f\rangle_{qp} - \Delta) + \tfrac12\langle H_{loc}\rangle_\Phi + \mathcal D\left(\langle c^\dagger f + f^\dagger c\rangle_\Phi - 2R\sqrt{\Delta(1-\Delta)}\right) + \lambda^c\left(\langle ff^\dagger\rangle_\Phi - \Delta\right),
$$

where $T = \frac1N\sum_{\mathbf k}\varepsilon_{\mathbf k}f(R^2\varepsilon_{\mathbf k}+\lambda)$. Derive (a) $\mathcal D = RT/\sqrt{\Delta(1-\Delta)}$ and (b) Eq. (13.30'). (c) Check that at half filling with a particle-hole symmetric DOS, $\lambda = \lambda^c = 0$.

??? success "Solution (line by line)"
    **Step 1 (a).** Vary $R$ at fixed quasiparticle occupations (Hellmann-Feynman): $\partial_R[R^2 T] = 2RT$. The constraint term gives $-2\mathcal D\sqrt{\Delta(1-\Delta)}$. Setting the sum to zero:

    $$
    \boxed{\mathcal D = \frac{R\,T}{\sqrt{\Delta(1-\Delta)}}} .
    $$

    **Step 2 (b).** Vary $\Delta$: from the $\lambda$ term $-\lambda$; from the $\lambda^c$ term $-\lambda^c$; from the $\mathcal D$ term $-2\mathcal D R\,\frac{d}{d\Delta}\sqrt{\Delta(1-\Delta)} = -2\mathcal DR\,\frac{1-2\Delta}{2\sqrt{\Delta(1-\Delta)}}$. Setting the sum to zero:

    $$
    \boxed{\lambda^c = -\lambda - \mathcal D R\,\frac{1-2\Delta}{\sqrt{\Delta(1-\Delta)}}} .
    $$

    **Step 3 (c).** Half filling: $\Delta = 1/2$, so the last term vanishes and $\lambda^c = -\lambda$. With a symmetric DOS the bare Fermi level is $\varepsilon_F^0 = 0$ and $\Delta = 1/2$ requires $\lambda = -R^2\varepsilon_F^0 = 0$. Hence $\lambda = \lambda^c = 0$.

    **Step 4.** Then $\mathcal D = 2RT$ and the embedding problem is a two-site Hubbard "dimer" (impurity with $U$, bath without) with hopping $\mathcal D$; the self-consistency $\langle c^\dagger f\rangle = R/2$ is exactly what `risb_half_filling` solves.

    **Sanity check.** $U = 0$: the dimer ground state is the bonding orbital, $\langle c^\dagger f\rangle = 1/2$ for $\mathcal D<0$, so $R = 1$. ✓

### Problem 13.8 — Two decoupled bands: where would the transitions be?  (difficulty: ★☆☆)

Two semicircular bands with $W_1 = 1$ and $W_2 = 0.5$, half filled, with intra-orbital $U$ only ($U' = J = 0$). Give $U_{c,1}$ and $U_{c,2}$ in the GA and compare with the lab's coupled results.

??? success "Solution (line by line)"
    **Step 1.** Without inter-orbital terms each band is an independent BR problem with $U_c = 32W_a/(3\pi)$.

    **Step 2.** $\boxed{U_{c,1} = 3.395,\quad U_{c,2} = 1.698}$.

    **Step 3.** Comparison: with $U' = U$, $J=0$ (the $J=0$ curve of the lab) inter-orbital charge fluctuations couple the orbitals and give a *common* transition near $U\approx3.9$; with $J/U = 0.25$ the transitions are at $1.50$ and $2.05$.

    **Step 4.** Interpretation: the "independent orbitals" picture is closer to the Hund's-coupled case than to the $J=0$ case, which is the essence of Hund's-induced orbital decoupling.

    **Sanity check.** Ratio $U_{c,2}/U_{c,1} = 1/2 = W_2/W_1$, as dimensional analysis requires for decoupled bands.

### Problem 13.9 — Daleckii-Krein for a $2\times2$ density matrix  (difficulty: ★★★)

Let $\Delta = \mathrm{diag}(\delta_1,\delta_2)$ in its eigenbasis and $g(x) = \sqrt{x(1-x)}$. Compute $\partial g(\Delta)_{12}/\partial\Delta_{12}$ and its limit $\delta_2\to\delta_1$.

??? success "Solution (line by line)"
    **Step 1.** Perturb $\Delta\to\Delta + \epsilon E_{12}$ with $E_{12}$ the matrix unit. First-order perturbation of a matrix function: $g(\Delta+\epsilon E)_{ij} = g(\Delta)_{ij} + \epsilon\, E_{ij}\,\frac{g(\delta_i)-g(\delta_j)}{\delta_i-\delta_j} + O(\epsilon^2)$ in the eigenbasis.

    **Step 2.** For $(i,j) = (1,2)$:

    $$
    \boxed{\frac{\partial g_{12}}{\partial\Delta_{12}} = \frac{\sqrt{\delta_1(1-\delta_1)}-\sqrt{\delta_2(1-\delta_2)}}{\delta_1-\delta_2}} .
    $$

    **Step 3.** Limit $\delta_2\to\delta_1 = \delta$: the divided difference becomes $g'(\delta) = \frac{1-2\delta}{2\sqrt{\delta(1-\delta)}}$, the scalar derivative used in Eq. (13.30').

    **Step 4.** Numerical tip: for $\vert\delta_1-\delta_2\vert<10^{-8}$ switch to the derivative formula to avoid cancellation.

    **Sanity check.** If $\delta_1 = 1-\delta_2$ (particle-hole partners), $g(\delta_1) = g(\delta_2)$ and the off-diagonal derivative vanishes, as symmetry demands.

---

## Research project — Cluster RISB for flat-band correlations on the kagome lattice

!!! info "At a glance"
    **Question:** Does treating the kagome *triangle* (or hexagon) as the correlated unit in RISB reveal molecular-orbital-selective renormalisation and flat-band-driven instabilities that single-site slave-particle theories miss, and how close does it come to DMFT/cluster-DMFT and exact diagonalisation?
    **Test beds:** kagome Hubbard model (both signs of $t$), breathing kagome (unequal up/down triangles, as in Nb$_3$Cl$_8$-type compounds), a two-orbital kagome Wannier model of a flat-band metal (FeGe- or CoSn-like); 2D square lattice and 3D cubic lattice as controls.
    **Methods:** multi-orbital RISB in embedding form (this chapter), cluster RISB with $M = 6$ spin-orbitals per triangle, ED for the embedding problem, ED/Lanczos benchmarks (Chapter 10), single-site and cluster DMFT benchmarks (Chapters 14-15).
    **Compute:** laptop to workstation (embedding problem: 12 modes, 924-state sector; each RISB solution takes seconds; full $U$-$n$ maps take core-hours).
    **Target journals:** Phys. Rev. B for a careful methods-plus-physics study; Phys. Rev. Research or npj Quantum Materials if the cluster RISB reveals a robust, experimentally relevant effect (for example an orbital-selective flat-band regime in a real compound) confirmed by an independent method.

### Why it matters

Kagome flat bands are made of compact localised states on hexagons: their very existence is a *cluster* property. Single-site GA/RISB sees only the average kinetic energy $\bar\varepsilon(n)$ (Lab 13 shows $Z(n)$ is nearly identical for kagome, square and Bethe lattices). Yet RISB is attractive for materials: it treats full Kanamori/Slater interactions, is cheap, and is variational. A cluster RISB that resolves the triangle molecular orbitals ($A_1$ and $E$ of $C_{3v}$) would give a fast, materials-ready tool for flat-band compounds, and a clear statement of what single-site theories miss.

### The open question

Precisely: for the paramagnetic kagome Hubbard model with the flat band partially filled, how do the molecular-orbital-resolved quasiparticle weights $Z_{A_1}$ and $Z_E$ of a triangle-cluster RISB depend on $U$ and $n$; do they differ qualitatively from the single-site result; and in which regime does spin-polarised cluster RISB find flat-band ferromagnetism? Cluster extensions of the Gutzwiller approximation and of slave bosons exist in the literature, and flat-band correlations on kagome are an active topic. **Search arXiv (cluster Gutzwiller, cluster slave-spin, kagome flat band correlations, kagome DMFT) before starting**: the precise question above may already be partly answered, in which case refocus on the materials part or on the benchmark.

### Plan, step by step

1. **General RISB code.** Generalise `embed_single`/`risb_two` into a solver for an $M$-mode correlated unit with full matrices $R$, $\lambda$ (Section 13.6.3), Daleckii-Krein derivatives, and a symmetry-adapted parametrisation. *Checkpoint:* reproduce Lab 13 exactly (BR to $10^{-12}$; two-orbital numbers to $10^{-6}$).
2. **Triangle as the unit.** Put the intra-up-triangle hopping into $H_{loc}$ and the down-triangle hopping into $\varepsilon(\mathbf k)$ (a $3\times3$ Bloch matrix). *Checkpoint:* at $U=0$, $R = 1$ and $H_{qp}(\mathbf k)$ reproduces the kagome bands (flat band at $+2t$ for $t>0$) to machine precision; at $\mathbf k$-independent check, the breathing limit $t_{down}\to0$ gives isolated triangles, where RISB must be exact.
3. **Single-site limit.** Show analytically and numerically that restricting $R$ to be proportional to the identity in the site basis reduces cluster RISB to the single-site result. *Checkpoint:* $U_c(n=1) = 13.83t$ (Lab 13) in that limit.
4. **Maps.** Compute $Z_{A_1}$, $Z_E$, the intra-triangle correlation $\langle\mathbf S_i\cdot\mathbf S_j\rangle$ and the energy on a grid $U\in[0,20t]$, $n\in[0.2,1.8]$, for both signs of $t$. Expected: at $n=1$ a transition at a $U_c$ different from $13.83t$; near flat-band filling, strongly different $Z$ for the molecular orbitals that build the flat band.
5. **Magnetism.** Repeat with spin-polarised RISB; compare paramagnetic and ferromagnetic energies at flat-band fillings. *Checkpoint:* in the dilute flat-band limit, the ferromagnet should win at any $U>0$ if the method captures flat-band ferromagnetism; if it does not, that is itself a result to report.
6. **Benchmarks.** At 3-4 representative points compare with ED on 12- and 18-site kagome clusters (Chapter 10: ground-state energy, double occupancy, nearest-neighbour spin correlations) and with single-site DMFT (Lab 14 part D) and two-site/three-site cluster DMFT (Lab 15 extended to the triangle).
7. **Material.** Build a two-orbital kagome Wannier model from DFT for one flat-band compound (Chapter 16), with cRPA-like $U$, $J$ ranges, and compute orbital-resolved $Z$ for both single-site and cluster RISB. Compare qualitatively with published ARPES renormalisations.

### What makes it publishable

The new result would be (i) a controlled demonstration of what the triangle cluster adds (molecular-orbital-selective $Z$, flat-band ferromagnetism or its absence), (ii) benchmarks against ED and cluster DMFT that quantify the accuracy, and (iii) one materials application. Figures: $Z_{A_1}$, $Z_E$ maps in the $U$-$n$ plane for single-site vs cluster RISB; energy differences PM vs FM; benchmark table vs ED/DMFT; orbital-resolved renormalisations for the material.

### Risks, controls and how to know you are wrong

* *Gauge and symmetry errors.* Control: the isolated-triangle limit must be exact; results must be invariant under a random unitary rotation of the quasiparticle basis.
* *Root-finding failures* near $R\to0$ or near $\Delta$ eigenvalues 0 or 1. Control: continuation in $U$ and $n$, and monitoring residuals; never report unconverged points.
* *Cluster artefacts.* The triangle breaks translational symmetry (up vs down triangles). Control: also run with the down triangle as the unit; physical results must agree after symmetrisation.
* *The answer may be "nothing new".* If cluster RISB reproduces single-site results within error bars, the benchmark itself (where RISB is and is not reliable for kagome) is still useful, but would be a more modest paper.

### Starting point in this repository

Extend `code/labs/ch13_slave_particles.py`: copy `fermion_ops`, `sector` and the precomputed-block strategy of `embed_two` (12 modes, 924 states, dense diagonalisation is fine); replace the semicircular kinetic energy by a $\mathbf k$-sum of the $3\times3$ kagome inter-triangle Bloch matrix (`lattices.kagome()` gives the geometry); generalise `risb_two` to matrix $R$ and $\lambda$ with the equations of Section 13.6.3.

---

## Further reading

* M. C. Gutzwiller, *Phys. Rev. Lett.* **10**, 159 (1963) — the wavefunction.
* W. F. Brinkman and T. M. Rice, *Phys. Rev. B* **2**, 4302 (1970) — the BR transition.
* D. Vollhardt, *Rev. Mod. Phys.* **56**, 99 (1984) — normal $^3$He as an almost-localised Fermi liquid; a superb exposition of the GA.
* W. Metzner and D. Vollhardt, *Phys. Rev. Lett.* **62**, 324 (1989); F. Gebhard, *Phys. Rev. B* **41**, 9452 (1990) — infinite dimensions and the exactness of the GA there.
* G. Kotliar and A. E. Ruckenstein, *Phys. Rev. Lett.* **57**, 1362 (1986) — KR slave bosons.
* T. Li, P. Wölfle and P. J. Hirschfeld, *Phys. Rev. B* **40**, 6817 (1989) — spin-rotation-invariant slave bosons.
* J. Bünemann, W. Weber and F. Gebhard, *Phys. Rev. B* **57**, 6896 (1998) — multiband Gutzwiller wavefunctions.
* F. Lechermann, A. Georges, G. Kotliar and O. Parcollet, *Phys. Rev. B* **76**, 155102 (2007) — rotationally invariant slave bosons.
* J. Bünemann and F. Gebhard, *Phys. Rev. B* **76**, 193104 (2007) — equivalence of multiband Gutzwiller and slave-boson mean-field theories.
* N. Lanatà, Y. Yao, C.-Z. Wang, K.-M. Ho and G. Kotliar, *Phys. Rev. X* **5**, 011008 (2015) — the embedding formulation used in this chapter.
* S. Florens and A. Georges, *Phys. Rev. B* **66**, 165111 (2002) and *Phys. Rev. B* **70**, 035114 (2004) — slave rotors.
* L. de'Medici, A. Georges and S. Biermann, *Phys. Rev. B* **72**, 205124 (2005) — slave spins and orbital-selective Mott transitions.
* A. Rüegg, S. D. Huber and M. Sigrist, *Phys. Rev. B* **81**, 155118 (2010) — $Z_2$ slave spins.
* A. Koga, N. Kawakami, T. M. Rice and M. Sigrist, *Phys. Rev. Lett.* **92**, 216402 (2004) — orbital-selective Mott transitions.
* V. I. Anisimov, I. A. Nekrasov, D. E. Kondakov, T. M. Rice and M. Sigrist, *Eur. Phys. J. B* **25**, 191 (2002) — OSMT proposal for Ca$_{2-x}$Sr$_x$RuO$_4$.
* A. Georges, L. de' Medici and J. Mravlje, *Annu. Rev. Condens. Matter Phys.* **4**, 137 (2013) — Hund's metals.
* P. A. Lee, N. Nagaosa and X.-G. Wen, *Rev. Mod. Phys.* **78**, 17 (2006) — slave particles and gauge theories in the cuprate context.
