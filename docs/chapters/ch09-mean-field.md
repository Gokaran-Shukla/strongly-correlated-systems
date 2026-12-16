# Chapter 09 — Mean-field theory (Hartree-Fock, Stoner, Néel) and where it fails

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch09-mean-field/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch09-mean-field/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive the Hartree-Fock (HF) equations from the variational principle and decouple the Hubbard and extended-Hubbard interactions in **every** channel: Hartree (density, $S^z$), Fock (transverse spin, bond order, loop currents) and pairing.
    - Derive the Stoner criterion $UN_\sigma(E_F)=1$, the Stoner enhancement of the susceptibility and the quartic term that decides between weak and strong ferromagnetism.
    - Solve the Néel gap equation of the half-filled square lattice exactly, including the weak-coupling law $\Delta = 32t\,e^{-2\pi\sqrt{t/U}}$, the BCS-like ratio $\Delta/T_N = \pi e^{-\gamma}$ and the strong-coupling limits $\Delta\to U/2$, $T_N\to U/4$.
    - Build the HF $U$-$n$ phase diagram, run unrestricted and non-collinear HF on real-space clusters, and find the 120° state and kagome flat-band (Mielke-Tasaki) ferromagnetism.
    - Say precisely why mean-field theory fails (over-ordering, Mermin-Wagner, no paramagnetic Mott insulator, static self-energy) and when it is nevertheless the right tool.

**Prerequisites:** Chapters [1](ch01-second-quantisation.md), [2](ch02-lattices-test-beds.md), [6](ch06-hubbard-model.md); helpful: [4](ch04-linear-response.md), [7](ch07-strong-coupling.md) · **Lab:** `code/labs/ch09_mean_field.py` · **Test beds:** square and simple-cubic Hubbard model, triangular lattice, kagome (flat band), Fe/Ni/Pd, La$_2$CuO$_4$, Fe$_3$Sn$_2$, Mn$_3$Sn, AV$_3$Sb$_5$

Conventions: $\hbar = k_B = 1$. The Hubbard model is

$$
H = \sum_{ij\sigma} T_{ij}\, c^\dagger_{i\sigma}c_{j\sigma} + U\sum_i n_{i\uparrow}n_{i\downarrow},\qquad T_{ij} = -t \ \text{(nearest neighbours)},
\tag{9.1}
$$

with $t>0$ unless stated and $\varepsilon_{\mathbf k} = -2t(\cos k_x+\cos k_y)$ on the square lattice. $N$ is the number of sites, $n$ the number of electrons per site, $N_\sigma(\varepsilon)$ the density of states (DOS) **per spin per site**, normalised to $\int N_\sigma = 1$. Spin operators are $S^a_i = \tfrac12\sum_{\alpha\beta}c^\dagger_{i\alpha}\sigma^a_{\alpha\beta}c_{i\beta}$, so $S^z_i = (n_{i\uparrow}-n_{i\downarrow})/2$ and $S^+_i = c^\dagger_{i\uparrow}c_{i\downarrow}$. In the lab the one-body density matrix is $P_{pq} = \langle c^\dagger_q c_p\rangle$.

---

## 9.1 The Hartree-Fock approximation

Mean-field theory replaces an interacting problem by a non-interacting one in self-consistent fields. For fermions there is a unique *variational* way to do this — Hartree-Fock — and many *non-variational* ways (Hubbard-Stratonovich saddle points in different channels). Knowing which is which is the first skill of this chapter.

### 9.1.1 Slater determinants and Wick's theorem

Take a general Hamiltonian in an orthonormal one-particle basis $p = (i,\sigma,\text{orbital})$:

$$
H = \sum_{pq} h_{pq}\,c^\dagger_p c_q + \frac12\sum_{pqrs}V_{pqrs}\,c^\dagger_p c^\dagger_q c_r c_s ,
\qquad V_{pqrs} = V_{qpsr}.
\tag{9.2}
$$

A Slater determinant $\vert\Phi\rangle = \prod_{a=1}^{N_e}d^\dagger_a\vert0\rangle$, with $d^\dagger_a = \sum_p \phi_{pa}c^\dagger_p$ and orthonormal orbitals, is completely characterised by its one-body density matrix

$$
P_{pq} = \langle\Phi\vert c^\dagger_q c_p\vert\Phi\rangle = \sum_{a\in\text{occ}}\phi_{pa}\phi^*_{qa},
\qquad P^2 = P,\quad \mathrm{tr}\,P = N_e .
\tag{9.3}
$$

$P$ is a projector onto the occupied orbitals. Because $\vert\Phi\rangle$ is the ground state of a one-body Hamiltonian, Wick's theorem holds for it: every expectation value factorises into all pairwise contractions with the fermionic sign. For four operators,

$$
\langle c^\dagger_p c^\dagger_q c_r c_s\rangle
= \langle c^\dagger_p c_s\rangle\langle c^\dagger_q c_r\rangle - \langle c^\dagger_p c_r\rangle\langle c^\dagger_q c_s\rangle
= P_{sp}P_{rq} - P_{rp}P_{sq}.
\tag{9.4}
$$

(A determinant with fixed particle number has no anomalous contractions $\langle c c\rangle$; we add those in Section 9.1.3.) Hence the energy is an explicit functional of $P$:

$$
E[P] = \sum_{pq}h_{pq}P_{qp} + \frac12\sum_{pqrs}V_{pqrs}\left(P_{sp}P_{rq} - P_{rp}P_{sq}\right).
\tag{9.5}
$$

The first interaction term is the **Hartree** (direct) energy, the second the **Fock** (exchange) energy.

### 9.1.2 The self-consistent equations

Vary $P$ within the manifold of projectors. Any nearby projector is $P' = e^{i\epsilon K}Pe^{-i\epsilon K}$ with $K$ Hermitian, so $\delta P = i\epsilon[K,P]$. Define the Fock matrix as the gradient of the energy,

$$
F_{qp} \equiv \frac{\partial E}{\partial P_{pq}} .
$$

Differentiating Eq. (9.5) term by term (the Hartree term gives two equal contributions by the symmetry $V_{pqrs} = V_{qpsr}$, and so does the Fock term):

$$
\begin{aligned}
\frac{\partial}{\partial P_{ab}}\,\frac12\sum V_{pqrs}P_{sp}P_{rq} &= \sum_{qr}V_{bqra}P_{rq},\\
\frac{\partial}{\partial P_{ab}}\,\frac12\sum V_{pqrs}P_{rp}P_{sq} &= \sum_{qs}V_{bqas}P_{sq}.
\end{aligned}
$$

Renaming indices,

$$
\boxed{\;F_{pq} = h_{pq} + \sum_{rs}\big(V_{prsq} - V_{prqs}\big)P_{sr}\;}
\tag{9.6}
$$

The change of the energy is $\delta E = \mathrm{tr}(F\,\delta P) = i\epsilon\,\mathrm{tr}(F[K,P]) = i\epsilon\,\mathrm{tr}(K[P,F])$. Stationarity for every $K$ requires

$$
[F, P] = 0 .
\tag{9.7}
$$

So $F$ and $P$ share eigenvectors: the occupied orbitals are eigenvectors of $F$. Since $F$ itself depends on $P$, the equations are solved by iteration: guess $P$, build $F[P]$, diagonalise, occupy, repeat. The **aufbau** rule (occupy the lowest $N_e$ eigenvalues of $F$) is necessary for a minimum but not sufficient: the energy landscape has many stationary points, which is why the lab starts from several random magnetic patterns.

Three facts follow immediately.

1. **Variational bound.** $E_{HF} = \langle\Phi\vert H\vert\Phi\rangle\ge E_0$. Every HF energy in this chapter is an upper bound to the exact ground-state energy; the lab asserts this against exact diagonalisation (ED).
2. **Double counting.** $E_{HF}\neq\sum_{a\in occ}\epsilon_a$ (the sum of occupied Fock eigenvalues), because each eigenvalue contains the full interaction with all other electrons:

    $$
    E_{HF} = \sum_{a\in occ}\epsilon_a - \frac12\sum_{pqrs}V_{pqrs}\left(P_{sp}P_{rq} - P_{rp}P_{sq}\right).
    \tag{9.8}
    $$

3. **Koopmans' theorem.** Removing an electron from orbital $a$ *without relaxing the others* costs exactly $-\epsilon_a$. The HF single-particle spectrum is therefore the spectrum of a static, frequency-independent self-energy: $\Sigma^{HF}_{pq} = F_{pq} - h_{pq}$. This one sentence contains most of what goes wrong later (Section 9.8).

### 9.1.3 The Hubbard interaction decoupled in all channels

For the on-site Hubbard term it is more transparent to work with operators. First rewrite

$$
n_{\uparrow}n_{\downarrow} = c^\dagger_\uparrow c_\uparrow c^\dagger_\downarrow c_\downarrow = c^\dagger_\uparrow c^\dagger_\downarrow c_\downarrow c_\uparrow ,
$$

where moving $c_\uparrow$ to the right past $c^\dagger_\downarrow$ and $c_\downarrow$ costs two minus signs. Wick's theorem for $\langle c^\dagger_\uparrow c^\dagger_\downarrow c_\downarrow c_\uparrow\rangle$ — now allowing anomalous averages too — gives three contractions:

$$
\langle n_\uparrow n_\downarrow\rangle =
\underbrace{\langle n_\uparrow\rangle\langle n_\downarrow\rangle}_{\text{Hartree}}
\;-\;\underbrace{\langle c^\dagger_\uparrow c_\downarrow\rangle\langle c^\dagger_\downarrow c_\uparrow\rangle}_{\text{Fock (spin flip)}}
\;+\;\underbrace{\langle c^\dagger_\uparrow c^\dagger_\downarrow\rangle\langle c_\downarrow c_\uparrow\rangle}_{\text{pairing}} .
\tag{9.9}
$$

The mean-field *operator* is obtained by writing every product $AB$ as $\langle A\rangle B + A\langle B\rangle - \langle A\rangle\langle B\rangle$, i.e. by dropping $(A-\langle A\rangle)(B-\langle B\rangle)$, for each contraction:

$$
\begin{aligned}
U n_\uparrow n_\downarrow \;\approx\;& U\big(\langle n_\uparrow\rangle n_\downarrow + n_\uparrow\langle n_\downarrow\rangle - \langle n_\uparrow\rangle\langle n_\downarrow\rangle\big) \\
&- U\big(\langle S^+\rangle S^- + S^+\langle S^-\rangle - \langle S^+\rangle\langle S^-\rangle\big)\\
&+ U\big(\langle c^\dagger_\uparrow c^\dagger_\downarrow\rangle c_\downarrow c_\uparrow + c^\dagger_\uparrow c^\dagger_\downarrow\langle c_\downarrow c_\uparrow\rangle - \vert\langle c_\downarrow c_\uparrow\rangle\vert^2\big),
\end{aligned}
\tag{9.10}
$$

with $S^+ = c^\dagger_\uparrow c_\downarrow$, $S^- = c^\dagger_\downarrow c_\uparrow$.

**Particle-hole channels in spin language.** Insert $n_\sigma = n/2 + \sigma S^z$ ($\sigma = \pm1$) in the Hartree line:

$$
\langle n_\uparrow\rangle n_\downarrow + n_\uparrow\langle n_\downarrow\rangle
= \Big(\tfrac{\langle n\rangle}{2}+\langle S^z\rangle\Big)\Big(\tfrac{n}{2}-S^z\Big) + \Big(\tfrac{n}{2}+S^z\Big)\Big(\tfrac{\langle n\rangle}{2}-\langle S^z\rangle\Big)
= \frac{\langle n\rangle n}{2} - 2\langle S^z\rangle S^z .
$$

The Fock line uses $\langle S^+\rangle S^- + S^+\langle S^-\rangle = 2(\langle S^x\rangle S^x + \langle S^y\rangle S^y)$. The constants combine as $-\langle n_\uparrow\rangle\langle n_\downarrow\rangle + \vert\langle S^+\rangle\vert^2 = -\langle n\rangle^2/4 + \langle\mathbf S\rangle^2$. Altogether, without pairing,

$$
\boxed{\;U n_{i\uparrow}n_{i\downarrow}\;\approx\; \frac U2\langle n_i\rangle n_i - 2U\,\langle\mathbf S_i\rangle\cdot\mathbf S_i - \frac U4\langle n_i\rangle^2 + U\langle\mathbf S_i\rangle^2\;}
\tag{9.11}
$$

Three lessons:

* The Hartree term alone is **not** spin-rotation invariant (it only contains $S^z$); the Fock spin-flip term restores the invariance. *Collinear* unrestricted HF (UHF) keeps only $\langle S^z\rangle$; *generalised* HF (GHF) keeps all three components and is needed for spirals and 120° order.
* The electron feels a local exchange field $\mathbf h_i = 2U\langle\mathbf S_i\rangle$; a local moment $\langle\mathbf S_i\rangle$ lowers its energy by $-U\langle\mathbf S_i\rangle^2$ (total, after double counting). That is the whole driving force of HF magnetism.
* The interaction energy of a determinant is $U(\langle n\rangle^2/4 - \langle\mathbf S\rangle^2)$ per site plus the pairing term. The lab's energy expression, `U * sum(P_uu P_dd - |P_ud|^2)`, is exactly this.

**Pairing channel.** For $U>0$ the pairing contraction $+U\vert\langle c_\downarrow c_\uparrow\rangle\vert^2$ raises the energy, so HF never chooses it. For $U<0$ it is the BCS channel: with $\Delta = -U\langle c_\downarrow c_\uparrow\rangle$ one obtains the Bogoliubov-de Gennes Hamiltonian $\Delta^* c_\downarrow c_\uparrow + \Delta c^\dagger_\uparrow c^\dagger_\downarrow$. At half filling on a bipartite lattice the attractive model maps onto the repulsive one by the particle-hole transformation $c_{i\downarrow}\to(-1)^i c^\dagger_{i\downarrow}$ (Chapter [6](ch06-hubbard-model.md)), which maps $S^\pm$ onto the pair operators; the Néel gap equation of Section 9.3 is then literally the BCS gap equation.

### 9.1.4 Extended interactions: charge, bond and current orders

Add a nearest-neighbour repulsion $V\sum_{\langle ij\rangle}n_in_j$, relevant to kagome metals where the van Hove states are sublattice-polarised and on-site $U$ is partly ineffective (Chapters [17](ch17-rpa-instabilities.md), [19](ch19-density-waves.md), [29](ch29-kagome-metals.md)). Write $n_in_j = \sum_{\sigma\sigma'}c^\dagger_{i\sigma}c_{i\sigma}c^\dagger_{j\sigma'}c_{j\sigma'}$ and contract:

$$
\begin{aligned}
V n_i n_j \approx\;& V\big(\langle n_i\rangle n_j + n_i\langle n_j\rangle - \langle n_i\rangle\langle n_j\rangle\big) &&\text{(Hartree: CDW)}\\
&- V\sum_{\sigma\sigma'}\big(\chi^{\sigma'\sigma}_{ij}\,c^\dagger_{j\sigma'}c_{i\sigma} + \text{h.c.} - \vert\chi^{\sigma'\sigma}_{ij}\vert^2\big),\quad \chi^{\sigma'\sigma}_{ij} = \langle c^\dagger_{i\sigma}c_{j\sigma'}\rangle &&\text{(Fock: bond order)}\\
&+\text{pairing on the bond } \langle c_{j\sigma'}c_{i\sigma}\rangle &&\text{(extended $s$, $p$, $d$ wave)}.
\end{aligned}
\tag{9.12}
$$

The Fock term is a **renormalisation of the hopping**: $t_{ij}\to t_{ij} + V\chi_{ij}$ (spin-diagonal part). If $\chi_{ij}$ is modulated and real one gets *bond order* (the "star of David" and "tri-hexagonal" $2\times2$ patterns discussed for AV$_3$Sb$_5$); if it acquires an imaginary part, the renormalised hopping carries a phase and the state has circulating **loop currents** (time-reversal breaking "chiral flux" states). Spin-off-diagonal $\chi^{\uparrow\downarrow}$ gives spin-bond order. Every one of these orders is a different HF solution of the same Hamiltonian; HF can compare their energies on an equal footing, which is its main use in the kagome literature.

### 9.1.5 Hubbard-Stratonovich and the Fierz ambiguity

The same results arise as the saddle point of a Hubbard-Stratonovich (HS) field theory, but with a catch. Because $(S^z)^2 = (n - 2n_\uparrow n_\downarrow)/4$ and $\mathbf S^2 = \tfrac34(n - 2n_\uparrow n_\downarrow)$ for spin-1/2 fermions,

$$
n_\uparrow n_\downarrow = \frac n2 - 2(S^z)^2 = \frac n2 - \frac23\mathbf S^2 = \frac{n^2}{4} - (S^z)^2 = \dots
\tag{9.13}
$$

are all exact operator identities. Introducing an HS field for $S^z$ in the first form and taking the saddle point replaces $(S^z)^2\to 2\langle S^z\rangle S^z - \langle S^z\rangle^2$: the exchange field is $4U\langle S^z\rangle$, twice the HF value $2U\langle S^z\rangle$. The second form gives $\tfrac43U\langle\mathbf S\rangle$. Different exact rewritings give different saddle points — the **Fierz ambiguity**. HF is the unique decoupling consistent with Wick's theorem and is variational; HS saddle points are only exact as the leading term of a controlled expansion (large $N$, large $d$) in which the fluctuations are included. Fluctuations around the HF saddle point are the RPA of Chapter [17](ch17-rpa-instabilities.md). (Problem 9.2 works the Stoner criterion out for the "Ising" decoupling.)

---

## 9.2 Ferromagnetism: the Stoner criterion

### 9.2.1 Energy of a uniform polarised state

Take a uniform collinear state with $\langle n_{i\sigma}\rangle = n/2 + \sigma m$, i.e. $m = \langle S^z\rangle$, $0\le m\le m_{\max} = \min(n,2-n)/2$. The HF Hamiltonian is Eq. (9.1) with $U n_\uparrow n_\downarrow$ replaced by Eq. (9.11): a rigid spin splitting $\varepsilon_{\mathbf k\sigma} = \varepsilon_{\mathbf k} + Un/2 - \sigma Um$. Both spin bands are simply filled to $x_\sigma = n/2+\sigma m$ electrons per site. Define the kinetic energy per site of $x$ electrons of one spin, $E_{kin}(x) = \int^{\mu(x)}\varepsilon N_\sigma(\varepsilon)\,d\varepsilon$ with $\int^{\mu(x)}N_\sigma = x$. Then, using Eq. (9.11),

$$
\frac{E(m)}{N} = E_{kin}\!\left(\tfrac n2+m\right) + E_{kin}\!\left(\tfrac n2-m\right) + U\left(\frac{n^2}{4} - m^2\right).
\tag{9.14}
$$

The derivatives of $E_{kin}$ follow from the chain rule. $dE_{kin}/dx = \mu$ (adding an electron at the Fermi level costs $\mu$), and $d\mu/dx = 1/N_\sigma(\mu)$. Expanding Eq. (9.14) to second order in $m$, the odd terms cancel:

$$
\frac{E(m)-E(0)}{N} = \left(\frac{1}{N_\sigma(E_F)} - U\right)m^2 + b\,m^4 + O(m^6).
\tag{9.15}
$$

The paramagnet is unstable when the $m^2$ coefficient changes sign:

$$
\boxed{\;U\,N_\sigma(E_F) = 1\;}\qquad\text{(Stoner criterion)}
\tag{9.16}
$$

The physics is a competition: polarising costs kinetic energy $m^2/N_\sigma$ (electrons must be lifted above the Fermi level, cheap if the DOS is large) and gains exchange energy $Um^2$.

### 9.2.2 Quartic term: weak versus strong ferromagnets

Differentiating twice more, $E_{kin}''' = -N'/N^3$ and $E_{kin}'''' = (3N'^2 - NN'')/N^5$ (all at $E_F$). The Taylor expansion of $E_{kin}(x+m)+E_{kin}(x-m)$ gives $2E_{kin} + E_{kin}''m^2 + E_{kin}''''m^4/12$, so

$$
b = \frac{3N_\sigma'^2 - N_\sigma N_\sigma''}{12\,N_\sigma^5}.
\tag{9.17}
$$

If $b>0$ the transition at $UN_\sigma = 1$ is continuous and the moment grows as $m^2 = (U - 1/N_\sigma)/(2b)$ — a *weak itinerant ferromagnet* (ZrZn$_2$ is the textbook example). If $b<0$, which requires $N_\sigma N_\sigma''>3N_\sigma'^2$ (strong upward curvature of the DOS at $E_F$, e.g. near a DOS minimum), the transition is first order and the moment jumps, often all the way to saturation. A constant DOS (2D at low density) has $b = 0$ and in fact $E(m)$ is exactly quadratic up to $m_{\max}$: the system jumps directly from $m=0$ to full polarisation at $UN_\sigma=1$ (Problem 9.3). This is why the HF ferromagnetic region in Fig. 9.2 is almost everywhere saturated.

### 9.2.3 Stoner enhancement and the RPA

Add a Zeeman term $-h\sum_i(n_{i\uparrow}-n_{i\downarrow}) = -2h\sum_iS^z_i$. Then $E/N$ gains $-2hm$; minimising the quadratic form gives

$$
m = \frac{h\,N_\sigma}{1 - UN_\sigma},\qquad
\chi = \frac{\chi_P}{1 - UN_\sigma(E_F)} .
\tag{9.18}
$$

The Pauli susceptibility is multiplied by the **Stoner enhancement factor** $S = (1-UN_\sigma)^{-1}$, which diverges at the Stoner point. This is precisely the $\mathbf q = 0$ RPA susceptibility $\chi(\mathbf q) = \chi_0(\mathbf q)/(1 - U\chi_0(\mathbf q))$ of Chapter [17](ch17-rpa-instabilities.md): HF is the static, mean-field theory whose linear response is the RPA. A finite-$\mathbf q$ instability (the AF of Section 9.3, spirals, SDWs) corresponds to the divergence of $\chi_0(\mathbf q)$ at another wavevector.

!!! note "Materials"
    In spin-polarised DFT the Stoner picture is quantitative at the mean-field level: the Stoner parameter $I$ extracted from LSDA for 3d metals is of order 1 eV and $IN_\sigma(E_F)>1$ for bcc Fe, hcp Co and fcc Ni but not for Pd, which is a strongly exchange-enhanced paramagnet [Janak 1977]. Kagome ferromagnets such as Fe$_3$Sn$_2$ and Co$_3$Sn$_2$S$_2$ are also usually discussed in Stoner language, with the kagome flat band supplying the large DOS (Section 9.6). Stoner theory, however, badly overestimates the Curie temperature: the finite-$T$ criterion $U\chi_0(T)=1$ gives a $T_C$ of the order of the exchange splitting, thousands of kelvin for Fe, against the measured 1043 K. The missing physics is transverse spin fluctuations (Moriya's self-consistent renormalisation theory, DMFT).

### 9.2.4 Kanamori's objection at low density

HF uses the bare $U$. Two electrons of opposite spin at low density can avoid each other by correlating their relative motion; summing their repeated scattering (the ladder, or $T$-matrix) replaces $U$ by

$$
U_{\text{eff}} = \frac{U}{1 + U\Lambda},\qquad \Lambda = \frac1N\sum_{\mathbf k}\frac{1}{\varepsilon_{\mathbf k} - \varepsilon_{\min}} \sim \frac{1}{W},
\tag{9.19}
$$

which saturates at $U_{\text{eff}}\approx 1/\Lambda$, a fraction of the bandwidth $W$, however large $U$ is [Kanamori 1963]. With $N_\sigma(E_F)\sim 1/W$ the Stoner product $U_{\text{eff}}N_\sigma$ is of order one at best. The large low-density ferromagnetic region of HF is therefore an artefact. Real itinerant ferromagnetism needs a large DOS at $E_F$ (flat bands, van Hove peaks, narrow $d$ bands) and usually Hund's coupling in multi-orbital systems (Chapter [26](ch26-hunds-metals.md)).

---

## 9.3 The Néel antiferromagnet on the square lattice

### 9.3.1 Two-sublattice ansatz

At half filling the square lattice is perfectly nested: $\varepsilon_{\mathbf k+\mathbf Q} = -\varepsilon_{\mathbf k}$ with $\mathbf Q = (\pi,\pi)$. Take the collinear ansatz

$$
\langle n_{i\sigma}\rangle = \frac12 + \sigma\,\eta_i\, m,\qquad \eta_i = e^{i\mathbf Q\cdot\mathbf R_i} = \pm1 .
\tag{9.20}
$$

From Eq. (9.11) the mean-field potential for spin $\sigma$ is $U\langle n_{i\bar\sigma}\rangle = U/2 - \sigma U m\,\eta_i$. Dropping the constant $U/2$ (absorbed in $\mu$) and Fourier transforming with $c_{i\sigma} = N^{-1/2}\sum_{\mathbf k}e^{i\mathbf k\cdot\mathbf R_i}c_{\mathbf k\sigma}$,

$$
-\sigma\Delta\sum_i\eta_i n_{i\sigma} = -\sigma\Delta\sum_{\mathbf k}c^\dagger_{\mathbf k+\mathbf Q\,\sigma}c_{\mathbf k\sigma},\qquad \Delta \equiv Um .
$$

The potential couples $\mathbf k$ with $\mathbf k+\mathbf Q$. Restricting $\mathbf k$ to the reduced (magnetic) Brillouin zone (RBZ, half the original), each spin gives $2\times2$ blocks

$$
H_\sigma(\mathbf k) = \begin{pmatrix}\varepsilon_{\mathbf k} & -\sigma\Delta\\ -\sigma\Delta & -\varepsilon_{\mathbf k}\end{pmatrix},\qquad
E_\pm(\mathbf k) = \pm E_{\mathbf k},\quad E_{\mathbf k} = \sqrt{\varepsilon_{\mathbf k}^2+\Delta^2}.
\tag{9.21}
$$

At half filling the lower band is full and the upper empty: a band insulator with gap $2\Delta$ — the **Slater insulator**.

### 9.3.2 The gap equation

The projector onto the lower band of $\begin{pmatrix}\varepsilon & b\\ b & -\varepsilon\end{pmatrix}$ is $(1 - H/E)/2$, so its off-diagonal element is $\langle c^\dagger_{\mathbf k+\mathbf Q\sigma}c_{\mathbf k\sigma}\rangle = -b/(2E_{\mathbf k}) = \sigma\Delta/(2E_{\mathbf k})$. The staggered density of spin $\sigma$ is

$$
\frac1N\sum_i\eta_i\langle n_{i\sigma}\rangle = \frac1N\sum_{\mathbf k\in\text{BZ}}\langle c^\dagger_{\mathbf k+\mathbf Q\sigma}c_{\mathbf k\sigma}\rangle = \sigma\,\frac1N\sum_{\mathbf k\in\text{BZ}}\frac{\Delta}{2E_{\mathbf k}} .
$$

By Eq. (9.20) the left side is $\sigma m = \sigma\Delta/U$. Cancelling $\sigma\Delta$ and generalising to finite $T$ (lower band occupation $f(-E)$, upper $f(E)$, difference $\tanh(\beta E/2)$):

$$
\boxed{\;\frac1U = \frac1N\sum_{\mathbf k\in\text{BZ}}\frac{\tanh(E_{\mathbf k}/2T)}{2E_{\mathbf k}} = \int_0^{4t}d\varepsilon\,N_\sigma(\varepsilon)\,\frac{\tanh(E/2T)}{E}\;}
\tag{9.22}
$$

using the symmetry $N_\sigma(-\varepsilon) = N_\sigma(\varepsilon)$. This is the BCS gap equation with the full band in place of a Debye shell. The square-lattice DOS is known in closed form,

$$
N_\sigma(\varepsilon) = \frac{1}{2\pi^2t}\,K\!\left(1 - \frac{\varepsilon^2}{16t^2}\right),
\tag{9.23}
$$

with $K(m)$ the complete elliptic integral of the first kind (parameter convention). Near $\varepsilon = 0$, $K(1-k'^2)\approx\ln(4/k')$, so $N_\sigma\approx(2\pi^2t)^{-1}\ln(16t/\vert\varepsilon\vert)$: the van Hove singularity at the M points. The lab uses Eq. (9.23) directly (`scipy.special.ellipkm1`) and checks the normalisation, $2\int_0^4N_\sigma = 1.000001$.

### 9.3.3 Weak coupling: the double logarithm

At $T=0$ the right side of Eq. (9.22) diverges as $\Delta\to0$ like $\ln^2\Delta$ — one log from nesting (the $1/E$), one from the van Hove peak. So $\Delta>0$ for **any** $U>0$: the half-filled square lattice is a Néel insulator in HF at arbitrarily weak coupling. Worked Example 9.1 extracts the exact asymptotics:

$$
\Delta \simeq 32\,t\,e^{-2\pi\sqrt{t/U}},\qquad
T_N\simeq \frac{32e^{\gamma}}{\pi}\,t\,e^{-2\pi\sqrt{t/U}},\qquad \frac{\Delta}{T_N}\to\frac{\pi}{e^\gamma} = 1.764 .
\tag{9.24}
$$

The essential singularity $e^{-2\pi\sqrt{t/U}}$, rather than BCS's $e^{-1/(UN)}$, is the signature of the double log [see Hirsch 1985]. The lab finds $\Delta\,e^{2\pi\sqrt{t/U}} = 32.001,\ 31.999,\ 31.991$ at $U = 0.8, 1, 1.5$.

### 9.3.4 Strong coupling

For $U\gg t$ the gap is large compared with the band, $E_{\mathbf k}\approx\Delta$, and Eq. (9.22) at $T=0$ gives $1/U = 1/(2\Delta)$, i.e.

$$
\Delta\to\frac U2,\qquad m\to\frac12,\qquad \text{gap }2\Delta\to U .
\tag{9.25}
$$

The HF band gap becomes the Hubbard gap $U$, and the moment saturates. At $T_N$ ($\Delta = 0$) and $T\gg t$, $\tanh(\varepsilon/2T)\approx\varepsilon/2T$, so $1/U = (1/2T)\int_0^{4t}N_\sigma = 1/(4T)$:

$$
T_N^{HF}\to\frac U4 .
\tag{9.26}
$$

This is the temperature at which a free spin-1/2 moment in the Hartree field forms ($\langle S^z\rangle = \tfrac12\tanh(U m/T)$ linearised), **not** an ordering temperature. In the true model the moments form at $T\sim U/4$-$U/2$ (the crossover seen in the specific heat) and order at $T_N\sim J = 4t^2/U$ in 3D, and at $T_N = 0$ in 2D. Fig. 9.1 shows both limits; Section 9.8 returns to this.

![Néel state of the square lattice and simple-cubic T_N](../figures/ch09/neel_square_cubic.png)

*Fig. 9.1 — Left: $\Delta(T=0)$, $T_N^{HF}$ and the asymptotes $32t\,e^{-2\pi\sqrt{t/U}}$ and $U/2$ for the half-filled square lattice. Middle: staggered moment $m = \Delta/U\to1/2$ and the ratio $\Delta/T_N$, between the BCS value $1.764$ and the strong-coupling value 2. Right: simple-cubic $T_N^{HF}$ (rising $\propto U$) against the Heisenberg scales $1.5J$ (classical mean field) and $0.946J$ (quantum Monte Carlo), $J = 4t^2/U$.*

The numbers printed by the lab:

```text
   U      Delta      m=Delta/U   32 e^{-2pi sqrt(1/U)}   T_N     Delta/T_N
  0.8    0.02847    0.03558       0.02847          0.01577    1.805
  1.0    0.05976    0.05976       0.05976          0.03301    1.810
  2.0    0.37609    0.18804       0.37638          0.20559    1.829
  4.0    1.38131    0.34533       1.38285          0.73976    1.867
  8.0    3.57100    0.44638       3.47049          1.84308    1.938
 12.0    5.68993    0.47416       5.21707          2.89178    1.968
 20.0    9.80533    0.49027       7.85204          4.93396    1.987
```

The weak-coupling formula remains accurate to $0.4\%$ up to $U = 4t$, surprisingly far. The ratio $\Delta/T_N$ approaches $1.764$ only slowly as $U\to0$, because the corrections to Eq. (9.24) are of relative order $\sqrt{U/t}$.

---

## 9.4 The Hartree-Fock $U$-$n$ phase diagram

### 9.4.1 Method

Away from half filling several homogeneous states compete. The lab compares, at each $(U,n)$ and $T = 0$,

* the paramagnet P: $E_P = 2E_{kin}(n/2) + Un^2/4$;
* the (partial or saturated) ferromagnet F: minimum of Eq. (9.14) over $0\le m\le m_{\max}$;
* the commensurate Néel state AF: fill the lower Néel band $-\sqrt{\varepsilon^2+\Delta^2}$ with $n/2$ electrons per spin, add the double-counting term $\Delta^2/U$ and minimise over $\Delta$.

All energies use the exact DOS of Eq. (9.23), which avoids a classic numerical trap: on a finite $\mathbf k$ grid degenerate shells fake a huge DOS at $E_F$ and therefore a spurious Stoner instability.

### 9.4.2 Results

![HF U-n phase diagram of the square lattice](../figures/ch09/phase_diagram_Un.png)

*Fig. 9.2 — Left: HF ground-state phase diagram (commensurate states only): paramagnet (grey), ferromagnet (orange), Néel antiferromagnet (teal), with the Stoner line $UN_\sigma(E_F) = 1$ (dashed). Right: polarisation $m/m_{\max}$ inside the ferromagnetic region.*

Selected rows of the lab's output:

```text
 n     E_F     N_sig(E_F)  U_Stoner   phase at U = 2, 6, 12 (P/F/AF)
0.10   -3.396    0.0862    11.598     P P F
0.30   -2.329    0.1024     9.764     P P F
0.50   -1.440    0.1245     8.034     P P F
0.65   -0.885    0.1479     6.763     P A F
0.80   -0.427    0.1840     5.435     P A F
0.90   -0.180    0.2275     4.396     P A A
0.95   -0.078    0.2697     3.708     A A A
1.00    0.000    1.9337     0.517     A A A
n = 0.5: Stoner U_c from E(m) curvature = 8.034, from 1/N(E_F) = 8.034
```

How to read it:

1. **Half filling.** AF wins for every $U>0$ (Section 9.3). The "Stoner $U$" printed at $n = 1$, $0.517$, is meaningless: the DOS diverges there and the value reflects the grid; the ferromagnetic instability is pre-empted by the AF one, which has $U_c = 0$.
2. **Stoner line.** The F boundary follows $UN_\sigma(E_F) = 1$ closely for $n\lesssim0.6$, and the lab checks that the curvature of $E(m)$ at $n = 0.5$ vanishes at exactly $U = 1/N_\sigma(E_F) = 8.034t$.
3. **Saturation.** Inside F the moment is saturated almost everywhere (right panel); partial polarisation appears only in a sliver near $n\approx0.6$-$0.7$, $U\approx7t$, where $E_F$ is near the van Hove peak (Section 9.2.2).
4. **Doped AF.** The AF region broadens with $U$ ($n\ge0.65$ at $U = 6t$): the gain $-Um^2$ from a large moment outweighs the kinetic cost of putting holes into the lower Néel band.

This is qualitatively the classic HF phase diagram of the Hubbard model [Penn 1966 for the simple-cubic lattice; Hirsch 1985 for the square lattice].

!!! warning "Common mistake"
    Reading Fig. 9.2 as the phase diagram of the Hubbard model. It is the phase diagram of HF restricted to three homogeneous ansätze. Lifting the restrictions makes it *richer*: incommensurate spirals [Schulz 1990] and stripes, i.e. domain walls in the Néel order that bind the doped holes [Zaanen and Gunnarsson 1989; Poilblanc and Rice 1989], beat the commensurate AF near half filling, and a Maxwell construction reveals phase separation. Including correlations makes it *poorer*: the large F region at low density disappears (Kanamori), and in 2D none of these orders survives at $T>0$ (Mermin-Wagner).

---

## 9.5 Unrestricted Hartree-Fock on real-space clusters

### 9.5.1 The algorithm

For inhomogeneous states — stripes, vortices, impurities, edges, moiré supercells, or any $\mathbf k$-space ansatz you do not want to guess — HF is solved in real space. With $2N$ spin-orbitals $p = (i,\sigma)$, Eq. (9.11) gives the Fock matrix

$$
F = \begin{pmatrix} T + U\,\mathrm{diag}(n_{\downarrow}) & -U\,\mathrm{diag}(\langle S^-\rangle)\\ -U\,\mathrm{diag}(\langle S^+\rangle) & T + U\,\mathrm{diag}(n_{\uparrow})\end{pmatrix},
\tag{9.27}
$$

where in the lab's convention $P_{pq} = \langle c^\dagger_q c_p\rangle$ the off-diagonal blocks are $F_{i\uparrow,i\downarrow} = -UP_{i\uparrow,i\downarrow}$ and its Hermitian conjugate. The loop is:

1. Start from a random magnetic field pattern $\mathbf h_i$ (several seeds).
2. Build $F[P]$, diagonalise, occupy the lowest $N_e$ levels (GHF) or the lowest $N_\uparrow$ and $N_\downarrow$ levels of the two blocks separately (UHF, with $F_{\uparrow\downarrow} = 0$).
3. Mix: $P\leftarrow0.6P+0.4P_{\text{new}}$ (linear mixing; DIIS or Anderson mixing are faster for large systems).
4. Stop when the energy changes by less than $10^{-11}$ and $\max\vert\Delta P\vert<10^{-7}$; keep the lowest energy over all seeds and, for UHF, over all $(N_\uparrow,N_\downarrow)$.

Three levels of restriction are compared: **RHF** (spin-restricted paramagnet; for a translation-invariant cluster this is the uniform Fermi sea with $E = E_{kin} + UN_\uparrow N_\downarrow/N$, identical to first-order perturbation theory), **UHF** (collinear, $S^z$ conserved) and **GHF** (non-collinear). Each is a less restricted variational space, so $E_{RHF}\ge E_{UHF}\ge E_{GHF}\ge E_{ED}$.

### 9.5.2 Comparison with exact diagonalisation

The lab runs all three against ED (Chapter [10](ch10-exact-diagonalisation.md)) for the half-filled 8-site ring (dimension 4900) and the 9-site triangular cluster with periodic boundary conditions ($N_\uparrow = 5$, $N_\downarrow = 4$, dimension 15876):

```text
8-site ring (half filling)
    U      E_ED       E_RHF      E_UHF      E_GHF    (E_GHF-E_ED)/|E_ED|
    0.0   -9.65685   -9.65685   -9.65685   -9.65685     0.0000
    1.0   -7.95233   -7.65685   -7.82102   -7.82102     0.0165
    2.0   -6.56819   -5.65685   -6.12662   -6.12662     0.0672
    4.0   -4.60353   -1.65685   -3.74856   -3.74856     0.1857
    8.0   -2.66615    6.34315   -1.96874   -1.96874     0.2616
   12.0   -1.83449   14.34315   -1.32407   -1.32407     0.2782
9-site triangular (half filling)
    U      E_ED       E_RHF      E_UHF      E_GHF    (E_GHF-E_ED)/|E_ED|
    0.0  -12.00000  -12.00000  -12.00000  -12.00000    -0.0000
    2.0   -9.19039   -7.55556   -9.03558   -9.04417     0.0159
    4.0   -7.03720   -3.11111   -6.62492   -6.66811     0.0524
    8.0   -4.49242    5.77778   -4.06367   -4.15109     0.0760
   12.0   -3.40141   14.66667   -2.86147   -3.05710     0.1012
```

![HF versus ED on clusters and the 120-degree state](../figures/ch09/hf_vs_ed.png)

*Fig. 9.3 — Ground-state energies of RHF, UHF, GHF and ED for the 8-site ring (left) and the 9-site triangular cluster (middle). Right: GHF moments at $U = 12t$ on the triangular cluster, projected on their common plane; colours mark the three sublattices.*

What the table teaches:

* **RHF is useless at strong coupling.** $E_{RHF}$ rises linearly in $U$ (it is positive for $U\gtrsim3t$) because a paramagnetic determinant cannot reduce double occupancy without breaking symmetry. The exact energy instead saturates at $\sim -Nt^2/U$.
* **Symmetry breaking rescues the energy scale.** UHF and GHF form local moments and capture the $-t^2/U$ superexchange energy. At large $U$ the UHF energy of a bipartite lattice tends to $-zNt^2/U$, the classical Néel energy of the Heisenberg model (Problem 9.5): for the ring at $U = 12t$ this is $-1.333t$, against UHF's $-1.324t$.
* **What is missing is quantum fluctuation.** The exact Heisenberg ring energy with $J = 4t^2/U$ is $(-3.651 - 2)J = -1.884t$ at $U = 12t$ (the $-2J$ is $-J/4$ per bond from the $n_in_j/4$ term), close to ED's $-1.834t$. The 28% error of HF on the ring is the difference between the classical Néel state and the 1D quantum spin liquid. On the triangular cluster the error is smaller (10%): the 120° state is a better caricature of a frustrated 2D magnet than the Néel state is of a chain.
* **GHF = UHF on the bipartite ring, GHF < UHF on the triangle.** Collinear order cannot satisfy three antiferromagnetic bonds on a triangle; non-collinear order wins (Section 9.7).

### 9.5.3 Broken symmetry in a finite system

The exact ground state of a finite cluster is a spin singlet (or doublet), not a Néel or 120° state. HF breaks the symmetry because a single determinant cannot describe a superposition of all orientations. The broken-symmetry HF state is a wave packet of the "tower of states" that collapses onto the true ground state in the thermodynamic limit (Chapter [22](ch22-quantum-magnetism.md)). Two practical consequences: (i) do not compare HF moments directly with the $\langle\mathbf S_i\rangle = 0$ of ED — compare correlation functions or energies; (ii) energies can be improved by *projected* HF (projecting the determinant onto good total spin and momentum before or after variation), a standard tool in quantum chemistry and nuclear physics [Ring and Schuck; Blaizot and Ripka].

---

## 9.6 Flat-band ferromagnetism on kagome (Mielke-Tasaki)

### 9.6.1 Localised states and the band touching

With the scslib convention $H_0 = -t\sum c^\dagger c$ the kagome flat band sits at $E = +2t$. Take one hexagon and put amplitudes $+1,-1,+1,-1,+1,-1$ on its six sites. Each hexagon site $j$ has two neighbours on the hexagon, both with amplitude $-\psi_j$, so $(H_0\psi)_j = -t(-2\psi_j) = 2t\psi_j$. Each site *outside* the hexagon that touches it is the apex of a triangle whose base is a hexagon edge; it receives $-t(\psi_j + \psi_{j+1}) = 0$ by destructive interference. So the hexagon state is an exact eigenstate at $E = 2t$, localised on six sites: a compact localised state. On a torus with $N_c$ unit cells the $N_c$ hexagon states satisfy one linear relation (their alternating sum vanishes), and two extra states winding around the torus complete the set; together with the quadratic band touching at $\Gamma$, the eigenvalue $E = 2t$ is $(N_c+1)$-fold degenerate.

For $t>0$ the flat band is at the **top**. For ferromagnetism we need it at the **bottom**, which is the case $t<0$ (or, equivalently, holes in a $t>0$ band). The lab uses $t = -1$: the flat band is at $-2\vert t\vert$, the Dirac points at $+\vert t\vert$ and the band top at $4\vert t\vert$ (Fig. 9.4, left). In real kagome compounds the flat bands come from $d$ orbitals with hoppings of either sign, so both situations occur.

### 9.6.2 The theorem

Fill the $N_c+1$ degenerate lowest states with $N_e = N_c+1$ electrons. The fully polarised state

$$
\vert F\rangle = \prod_{a=1}^{N_c+1}d^\dagger_{a\uparrow}\vert0\rangle
$$

has kinetic energy $N_e\,\varepsilon_{\text{flat}}$ — the smallest possible for $N_e$ electrons — and interaction energy zero, since only up spins are present. Because $U\sum_in_{i\uparrow}n_{i\downarrow}\ge0$ as an operator, every state has $\langle H\rangle\ge N_e\varepsilon_{\text{flat}}$. Hence

$$
E_0 = N_e\,\varepsilon_{\text{flat}},\qquad \vert F\rangle\ \text{is a ground state for every } U>0 .
\tag{9.28}
$$

That much is two lines. The hard part, proved by Mielke [1991] for line graphs (kagome is the line graph of the honeycomb lattice) and by Tasaki [1992] for a class of decorated lattices, is **uniqueness**: for $U>0$ the only ground states are the $2S+1 = N_e+1$ members of the fully polarised multiplet. Any state with a down spin must have a doubly occupied component, because the flat-band states overlap and cannot be combined to avoid each other once the band is full; the overlap ("connectivity") condition is what the proofs establish [Mielke and Tasaki 1993].

### 9.6.3 Hartree-Fock and the exact check

For a flat band the DOS at $E_F$ is a delta function, so the Stoner criterion $UN_\sigma(E_F)=1$ is met for any $U>0$, and HF predicts saturated ferromagnetism at the flat-band filling for all $U$. Here HF is **exact**: $\vert F\rangle$ is a single Slater determinant and an exact eigenstate. The lab verifies both parts.

```text
U        m/m_max (t=-1, flat band at bottom)   m/m_max (t=+1, dispersive)
 0.05         1.000                               0.000
 1.00         1.000                               0.000
 8.00         1.000                               0.000
12-site cluster: single-particle levels [-2. -2. -2. -2. -2. -0. -0.  0.  2.  2.  2.  4.]
number of states at E = -2|t|: 5 (N_cells + 1 = 5)
U = 1.0: S_z = 2.5 sector, lowest two energies [-10.  -8.]
U = 1.0: S_z = 1.5 sector, lowest two energies [-10.        -9.868227]
U = 1.0: S_z = 0.5 sector, lowest two energies [-10.        -9.868227]
U = 4.0: S_z = 0.5 sector, lowest two energies [-10.        -9.686293]
```

HF is saturated down to $U = 0.05\vert t\vert$ when the flat band is at $E_F$ and unpolarised up to $U = 8\vert t\vert$ for the dispersive band ($t = +1$). ED on the 12-site cluster finds $E_0 = -10\vert t\vert$ in every $S^z$ sector and a unique ground state in $S^z = 1/2$: total spin $S = 5/2$, the saturated ferromagnet (Worked Example 9.2 reads every number).

![Kagome flat band and HF magnetisation](../figures/ch09/kagome_flatband_fm.png)

*Fig. 9.4 — Left: kagome bands with $t = -1$ (flat band at the bottom). Right: HF magnetisation at $n = 1/3$ per site for a flat band at $E_F$ (saturated for all $U>0$) and for the dispersive band ($t = +1$, no moment up to $U = 8\vert t\vert$).*

!!! example "Kagome check"
    HF and the exact result agree at $N_e = N_c+1$, but HF over-reaches elsewhere. (i) For a *partially filled* flat band HF still predicts saturated ferromagnetism (the DOS is still infinite), but at low flat-band filling the localised hexagon states can avoid each other, so all total spins are degenerate. (ii) For a slightly dispersive flat band ($t'$, spin-orbit coupling) HF keeps a Stoner instability at $UN_\sigma(E_F)=1$ with $N_\sigma\sim1/W_{\text{flat}}$, while rigorous results guarantee ferromagnetism only for $U$ large compared with the band dispersion under specific conditions [Tasaki 1995]. The true window is this chapter's research project. Kagome flat bands near $E_F$ are discussed in Fe$_3$Sn$_2$, FeSn, CoSn and Co$_3$Sn$_2$S$_2$ (Chapter [29](ch29-kagome-metals.md)); whether their magnetism is Mielke-Tasaki ferromagnetism or ordinary multi-orbital Hund's magnetism is a materials-specific question.

---

## 9.7 Spirals, the 120° state and non-collinear Hartree-Fock

### 9.7.1 Spiral states in momentum space

A planar spiral with wavevector $\mathbf Q$, $\langle\mathbf S_i\rangle = m(\cos\mathbf Q\cdot\mathbf R_i,\ \sin\mathbf Q\cdot\mathbf R_i,\ 0)$, is not translation invariant, but it is invariant under a translation combined with a spin rotation. Insert it into Eq. (9.11):

$$
-2U\langle\mathbf S_i\rangle\cdot\mathbf S_i = -2Um\,(\cos\theta_i S^x_i + \sin\theta_i S^y_i) = -Um\left(e^{-i\theta_i}S^+_i + e^{i\theta_i}S^-_i\right),\quad\theta_i = \mathbf Q\cdot\mathbf R_i .
$$

With $S^+_i = c^\dagger_{i\uparrow}c_{i\downarrow}$ and the Fourier convention above, $\sum_ie^{-i\mathbf Q\cdot\mathbf R_i}c^\dagger_{i\uparrow}c_{i\downarrow} = \sum_{\mathbf k}c^\dagger_{\mathbf k\uparrow}c_{\mathbf k+\mathbf Q\downarrow}$. The spiral couples only $(\mathbf k\uparrow)$ with $(\mathbf k+\mathbf Q\downarrow)$ (a generalised Bloch theorem), so for each $\mathbf k$

$$
H(\mathbf k) = \begin{pmatrix}\varepsilon_{\mathbf k} & -\Delta\\ -\Delta & \varepsilon_{\mathbf k+\mathbf Q}\end{pmatrix},\qquad
E_\pm(\mathbf k) = \frac{\varepsilon_{\mathbf k}+\varepsilon_{\mathbf k+\mathbf Q}}{2}\pm\sqrt{\left(\frac{\varepsilon_{\mathbf k}-\varepsilon_{\mathbf k+\mathbf Q}}{2}\right)^2+\Delta^2},
\tag{9.29}
$$

with $\Delta = Um$. For $\mathbf Q = (\pi,\pi)$ on the square lattice, $\varepsilon_{\mathbf k+\mathbf Q} = -\varepsilon_{\mathbf k}$ and Eq. (9.29) reduces to the Néel spectrum (9.21): a Néel state is a spiral with $\mathbf Q$ at the zone corner. Minimising the HF energy over $\mathbf Q$ at each filling is how Schulz found incommensurate spirals in the doped square lattice. The cost is the same as a two-band calculation, so spiral HF is a cheap and powerful first scan for any lattice.

### 9.7.2 The 120° state

On the triangular lattice the classical Heisenberg ground state is the coplanar 120° state, a spiral with $\mathbf Q$ at the K point of the Brillouin zone. It is what GHF finds at large $U$ on the 9-site cluster, which is compatible with the three-sublattice structure:

```text
GHF at U = 12.0: local moments |S_i| = [0.476 0.476 0.476 0.476 0.476 0.476 0.476 0.476 0.476]
angles between NN moments: mean 120.00 deg, min 120.00, max 120.00
total spin |sum S_i| = 0.0000
```

The moments are $0.476$, close to the saturated $1/2$; the angles are $120.00°$ to the printed precision; the total moment vanishes. The collinear UHF solution is higher in energy ($-2.861t$ vs $-3.057t$ at $U = 12t$) because collinear spins cannot satisfy all three antiferromagnetic bonds of a triangle.

On **kagome**, the classical Heisenberg antiferromagnet has an extensively degenerate ground-state manifold: every state in which the three spins of each triangle are at 120° is a ground state, including the coplanar $\mathbf q = 0$ and $\sqrt3\times\sqrt3$ patterns and an extensive number of non-coplanar "weathervane" states. GHF picks one of them, determined by small kinetic-energy differences beyond the Heisenberg limit and by the starting guess, which is one more reason to distrust mean-field magnetism on kagome (Chapters [23](ch23-frustration.md), [24](ch24-spin-liquids.md)). In metallic kagome antiferromagnets the situation is better posed: Mn$_3$Sn has an inverse-triangular non-collinear order on its kagome planes, and GHF-type (in practice, non-collinear DFT and DFT+U) calculations of its anomalous Hall response are standard [Nakatsuji, Kiyohara and Higo 2015].

---

## 9.8 Why mean-field theory fails

HF has a precise status: the best single Slater determinant, equivalently the static, Wick-consistent saddle point. Everything it gets wrong follows from one of two facts — the self-energy is static, and fluctuations of the order parameter are absent.

### 9.8.1 It overestimates order and transition temperatures

Fig. 9.1 (right) and the lab's simple-cubic table make the point quantitatively:

```text
simple cubic:   U   T_N^HF   U/4   1.5J(MF Heis)  0.946J(QMC Heis), J = 4t^2/U
             4.0   0.633   1.00      1.500        0.946
             8.0   1.757   2.00      0.750        0.473
            12.0   2.816   3.00      0.500        0.315
            24.0   5.870   6.00      0.250        0.158
```

$T_N^{HF}$ grows linearly in $U$ while the true Néel temperature falls as $J = 4t^2/U$ at large $U$ (for the spin-1/2 Heisenberg model on the simple-cubic lattice $T_N = 0.946J$ [Sandvik 1998]; classical mean-field theory gives $zJS(S+1)/3 = 1.5J$). At $U = 24t$ HF overestimates by a factor of 37. The true $T_N(U)$ of the 3D Hubbard model therefore has a maximum at intermediate coupling, which quantum Monte Carlo and DMFT studies place at roughly a third of $t$ near $U\approx8t$ [Staudt, Dzierzawa and Muramatsu 2000]; HF, at $1.76t$ for $U = 8t$, is about five times too high even there.

The mechanism: HF lets each moment feel the static field of all others, so it orders as soon as moments form. Real moments form at $T\sim U/4$ and are disordered by transverse (spin-wave) and longitudinal fluctuations until $T\sim J$.

### 9.8.2 It violates the Mermin-Wagner theorem

The Hohenberg-Mermin-Wagner theorem [Mermin and Wagner 1966; Hohenberg 1967] forbids spontaneous breaking of a continuous symmetry at $T>0$ in $d\le2$ for short-range interactions. The square-lattice Hubbard model has $T_N = 0$; HF gives $T_N^{HF} = 2.89t$ at $U = 12t$. In layered materials the actual $T_N$ is set by weak interlayer coupling and anisotropy acting on a 2D correlation length $\xi\propto e^{2\pi\rho_s/T}$. For La$_2$CuO$_4$, with typical estimates $t\approx0.4$ eV and $J\approx0.13$ eV, HF gives $T_N\sim10^4$ K; the measured value is about 300 K (Problem 9.7).

### 9.8.3 It overestimates moments

At $U\to\infty$ HF gives a fully saturated staggered moment $m = 1/2$ (lab: $0.490$ at $U = 20t$). The spin-1/2 square-lattice Heisenberg antiferromagnet has $m\approx0.307$ [Sandvik 1997] because of zero-point spin waves; the 1D chain has $m = 0$ (Bethe ansatz, quasi-long-range order only). The cluster comparison of Section 9.5 is the energetic face of the same failure.

### 9.8.4 There is no paramagnetic Mott insulator

This is the deepest failure. In RHF the paramagnet is the Fermi sea shifted by $Un/2$: a **metal for every $U$**, with energy rising linearly (lab: $E_{RHF} = +14.34t$ on the ring at $U = 12t$, against the exact $-1.83t$). HF can make an insulator only by breaking a symmetry and doubling the unit cell — a Slater insulator. Yet:

* V$_2$O$_3$ has a paramagnetic insulating phase and a first-order Mott transition at high temperature;
* 1T-TaS$_2$ and the organic $\kappa$-(BEDT-TTF)$_2$Cu$_2$(CN)$_3$ are insulators without long-range magnetic order down to the lowest temperatures;
* herbertsmithite, a kagome Mott insulator, shows no magnetic order;
* antiferromagnetic Mott insulators such as La$_2$CuO$_4$ ($T_N\approx300$ K) and NiO ($T_N = 523$ K) stay insulating far above $T_N$.

A paramagnetic Mott insulator needs a self-energy that diverges at low frequency, $\Sigma(\omega)\approx U^2/(4\omega)$ at half filling in the atomic limit: a dynamical effect beyond any static theory. Slave particles (Chapter [13](ch13-slave-particles.md)) capture it by a vanishing quasiparticle weight, DMFT (Chapter [14](ch14-dmft.md)) by a frequency-dependent local self-energy (Chapter [25](ch25-mott-physics.md)).

### 9.8.5 The self-energy is static

$\Sigma^{HF}$ is frequency-independent, so HF has $Z = 1$ (no mass enhancement), infinite quasiparticle lifetime, no incoherent spectral weight, no Hubbard bands in the paramagnet, no Kondo resonance. Applied to the Anderson impurity (Chapter [8](ch08-anderson-kondo.md)) HF gives Anderson's local-moment transition at $U = \pi\Delta_{\text{hyb}}$ (Stoner criterion with the impurity DOS $1/\pi\Delta_{\text{hyb}}$) — a spurious phase transition in a zero-dimensional problem, whose true ground state is always a Kondo singlet. With a long-range Coulomb interaction the exchange term makes $\partial\Sigma^{HF}/\partial k$ diverge logarithmically at $k_F$ (the famous zero DOS of HF jellium); only screening (RPA, GW) cures it.

### 9.8.6 It is biased by the ansatz

HF finds what you let it find. Restricting to collinear states missed the 120° state (Section 9.5); restricting to commensurate states missed spirals and stripes (Section 9.4); forgetting the pairing or bond channels misses superconductivity and bond order. Competing kagome orders (charge bond order, loop currents, SDW) often differ by meV per site, well below the accuracy of HF. And since HF over-orders, the *winner* of an HF competition is only a candidate to be tested by methods with fluctuations.

---

## 9.9 When mean-field theory is good

Mean-field theory is not a straw man; it is the backbone of solid-state theory. It is reliable in the following situations, and the reasons are worth stating.

1. **Weak coupling with a Fermi-surface instability.** The structure of the gap equation, the exponential dependence on coupling, the symmetry of the ordered state and the gap ratio are all right; fluctuations change prefactors by factors of order one (the analogue of the Gor'kov-Melik-Barkhudarov reduction of the BCS $T_c$). BCS theory is the triumph of mean-field theory because the Ginzburg criterion is extremely well satisfied: the pair size $\xi_0$ is hundreds of lattice spacings, so each Cooper pair overlaps with millions of others and the fluctuation region near $T_c$ is unobservably narrow in conventional superconductors.
2. **Large coordination and high dimension.** Fluctuations are suppressed as $1/z$; mean-field theory becomes exact for classical spins as $d\to\infty$ (and DMFT is the quantum analogue, Chapter [14](ch14-dmft.md)). 3D collinear antiferromagnets with large moments (MnO, NiO) are described well at $T = 0$ by HF-like theories: DFT+U is HF applied to the correlated subspace, and it gets their magnetic order, moment and a sensible gap (Chapter [16](ch16-ab-initio-downfolding.md)).
3. **When the exact state is a determinant.** Saturated ferromagnets — flat-band (Section 9.6), quantum Hall ferromagnets at integer filling of a Landau level — have exact ground states that are single Slater determinants. HF is then exact for the ground state and a good starting point for spin waves.
4. **Integer fillings of isolated flat bands.** For twisted bilayer graphene and moiré TMDs (Chapter [30](ch30-moire-flat-bands.md)), self-consistent HF in the projected flat bands is the standard description of the correlated insulators at integer fillings, for reason 3: at strong coupling the candidate ground states are close to generalised ferromagnetic determinants in a valley-spin-sublattice space.
5. **As a reference and a starting point.** HF bands are the input to RPA (Chapter [17](ch17-rpa-instabilities.md)), GW and DMFT; HF orders tell you which symmetries could break; a self-consistent HF solution gives a gapped, well-defined state about which perturbation theory converges.

A practical rule: **trust HF symmetry and topology, distrust HF energy scales**, and verify any HF conclusion that depends on small energy differences with a method containing fluctuations — ED, QMC, DMRG, DMFT or fRG (Chapters [10](ch10-exact-diagonalisation.md)-[18](ch18-functional-rg.md)).

---

## 9.10 Worked examples

### Worked example 9.1 — The prefactor $32t$ and the ratio $\pi e^{-\gamma}$

*Find the weak-coupling asymptotics of the Néel gap equation (9.22).*

**Step 1 (separate the log).** Write $N_\sigma(\varepsilon) = (2\pi^2t)^{-1}\left[\ln(16t/\varepsilon) + r(\varepsilon)\right]$, where $r(\varepsilon)\to0$ as $\varepsilon\to0$. The $r$ part of the integral tends to a $\Delta$-independent constant $c_r$ as $\Delta\to0$. Set $t = 1$ and define $L = \ln(1/\Delta)$.

**Step 2 (the plain log integral).** With $X = 4/\Delta$,

$$
\int_0^4\frac{d\varepsilon}{\sqrt{\varepsilon^2+\Delta^2}} = \operatorname{arsinh}X = \ln(2X) + O(X^{-2}) = \ln 8 + L .
$$

**Step 3 (the log-weighted integral).** Substitute $\varepsilon = \Delta x$:

$$
\int_0^4\frac{\ln\varepsilon\,d\varepsilon}{\sqrt{\varepsilon^2+\Delta^2}} = \ln\Delta\,(\ln8+L) + J(X),\qquad J(X) = \int_0^X\frac{\ln x\,dx}{\sqrt{1+x^2}} .
$$

Split $J$ at $x=1$ and add and subtract $1/x$: $J(X) = \int_0^1\frac{\ln x}{\sqrt{1+x^2}}dx + \int_1^X\frac{\ln x}{x}dx + \int_1^X\ln x\left(\frac1{\sqrt{1+x^2}}-\frac1x\right)dx = \tfrac12\ln^2X + c_J + o(1)$, where the last integral converges as $X\to\infty$. There is **no** term linear in $\ln X$.

**Step 4 (assemble).** With $\ln X = \ln4 + L$ and $\ln\Delta = -L$:

$$
\begin{aligned}
\int_0^4\frac{\ln(16/\varepsilon)}{\sqrt{\varepsilon^2+\Delta^2}}d\varepsilon
&= \ln16\,(\ln8+L) + L(\ln8+L) - \tfrac12(\ln4+L)^2 - c_J\\
&= \tfrac12L^2 + L\,(\ln16+\ln8-\ln4) + \text{const} = \tfrac12\left(L+\ln32\right)^2 + C .
\end{aligned}
$$

**Step 5 (solve).** The gap equation reads $2\pi^2/U = \tfrac12(L+\ln32)^2 + C'$, hence $L + \ln32 = 2\pi/\sqrt U\,\big(1 + O(U)\big)^{1/2}$, i.e.

$$
\boxed{\Delta = 32\,t\,e^{-2\pi\sqrt{t/U}}\,\big(1 + O(\sqrt{U/t})\big)}
$$

The constants $C'$ only affect the correction term, which vanishes as $U\to0$.

**Step 6 ($T_N$).** At $\Delta = 0$ substitute $\varepsilon = 2Ty$, $Y = 2/T$, $M = \ln(1/T)$. Two standard results: $\int_0^Y\frac{\tanh y}{y}dy = \ln Y + \ln\frac{4e^\gamma}{\pi} + o(1)$ (the BCS integral) and $\int_0^Y\frac{\ln y\tanh y}{y}dy = \tfrac12\ln^2Y + \text{const}$ (same splitting as Step 3). Then, with $\ln(16/\varepsilon) = \ln(8/T) - \ln y$,

$$
\begin{aligned}
\int_0^4\frac{\ln(16/\varepsilon)\tanh(\varepsilon/2T)}{\varepsilon}d\varepsilon
&= (\ln8+M)\Big(\ln2+M+\ln\tfrac{4e^\gamma}{\pi}\Big) - \tfrac12(\ln2+M)^2 + \text{const}\\
&= \tfrac12M^2 + M\ln\frac{32e^\gamma}{\pi} + \text{const}.
\end{aligned}
$$

Exactly as in Step 5: $T_N = (32e^\gamma/\pi)\,t\,e^{-2\pi\sqrt{t/U}} = 18.14\,t\,e^{-2\pi\sqrt{t/U}}$ and $\Delta/T_N\to\pi e^{-\gamma} = 1.764$, the BCS ratio.

**Sanity check.** The lab's ratios $\Delta e^{2\pi/\sqrt U} = 32.00$ and $\Delta/T_N = 1.805\to1.764$ as $U\to0$ confirm both results.

### Worked example 9.2 — Mielke's ferromagnet on 12 sites, line by line

*Explain every number in the lab's kagome ED output.*

**Step 1 (one-body levels).** The $2\times2$ kagome cluster has 12 sites. With $t=-1$ the lab prints levels $-2$ (five times), $0$ (three times), $2$ (three times), $4$ (once). The flat band contributes $N_c = 4$ states at $-2$, and the quadratic touching at $\Gamma$ adds one: $N_c+1 = 5$.

**Step 2 (filling).** $N_e = 5$ fills the degenerate level with one spin species: $E_F$ inside a flat band.

**Step 3 (lower bound).** $H_0\ge-2N_e = -10$ and $U\sum n_\uparrow n_\downarrow\ge0$, so $E\ge-10$ for all states.

**Step 4 (the bound is reached).** The $S^z = 5/2$ state with all five levels occupied by up spins has $E = -10$ exactly. Its next state in the same sector costs one excitation $-2\to0$: $-8$, as printed.

**Step 5 (total spin).** $S^2$ commutes with $H$, and every multiplet with total spin $S$ has members in all sectors $\vert S^z\vert\le S$. The $S = 5/2$ multiplet therefore puts one state at $-10$ in each of $S^z = 5/2, 3/2, 1/2$. The lab finds in $S^z = 1/2$ a *unique* state at $-10$ (the next is $-9.868$ at $U = 1$, $-9.686$ at $U = 4$). If any state with $S<5/2$ were also a ground state, it would appear in $S^z = 1/2$ as a second state at $-10$. None does: the ground state is the saturated ferromagnet only.

**Step 6 (gap grows with $U$).** The gap to the lowest $S^z=1/2$ excitation is $0.132\vert t\vert$ at $U = 1$ and $0.314\vert t\vert$ at $U = 4$: a stiffer ferromagnet at stronger coupling, as expected since $U$ penalises the double occupancy that every lower-spin state needs.

---

## Lab 09 — Hartree-Fock from the gap equation to real-space clusters

Run from the repository root:

```bash
OMP_NUM_THREADS=1 python3 code/labs/ch09_mean_field.py
```

Runtime: about 14 s on one core (the two ED runs dominate). The script has four parts, each ending in `check passed` lines.

1. **Néel state:** Eq. (9.22) with the exact DOS (9.23) at $T=0$ and at $T_N$; simple-cubic $T_N^{HF}$ on a $48^3$ grid (Fig. 9.1).
2. **Phase diagram:** P, F and commensurate AF from the exact DOS; Stoner check from the curvature of $E(m)$ (Fig. 9.2).
3. **Kagome flat band:** HF magnetisation at $n = 1/3$ for both signs of $t$; ED of the 12-site cluster in three $S^z$ sectors (Fig. 9.4).
4. **Cluster HF:** `hf_cluster(T, U, Ne, kind)` implements UHF and GHF with random starts and linear mixing (Section 9.5.1), `rhf_energy` gives RHF, `ed_energy` uses scslib's `hubbard_hamiltonian`; asserts $E_{RHF}\ge E_{UHF}\ge E_{GHF}\ge E_{ED}$ and the 120° angles (Fig. 9.3).

Every number quoted in Sections 9.3-9.8 is printed by this run.

**What to look for.** In part 1, how far into the intermediate-coupling regime the weak-coupling law survives; in part 2, that partial polarisation is rare; in part 4, the linear rise of $E_{RHF}$ and the constant *relative* error of GHF at large $U$, which is the quantum correction to a classical magnet and does not go away with $U$.

**Try this.**

1. Replace the triangular cluster in part 4 by the 12-site kagome cluster at half filling (`lattices.kagome().cluster((2, 2), t=1.0)`, 12 electrons) and run only HF (ED in the $6\uparrow6\downarrow$ sector has dimension 853776, too large for the pure-Python builder). Identify the GHF order (Problem 9.8).
2. In part 2, add a Maxwell construction: plot $E(n)$ at fixed $U = 8t$ and check whether the doped AF is unstable to phase separation into an AF at $n = 1$ and a P or F state at lower $n$.
3. In part 3, add a next-nearest-neighbour hopping $t'$ through `kag.bands(ks, {1: -1.0, 2: tp})` and find the HF Stoner $U_c(t')$ at $n = 1/3$. Then compare with ED on the 12-site cluster, as in this chapter's research project.

---

## Quiz

**Q1 (single answer).** Why is every Hartree-Fock ground-state energy an upper bound to the exact ground-state energy?

- **A.** Because Wick's theorem neglects positive terms.
- **B.** Because it is the expectation value of the exact $H$ in a normalised state (a Slater determinant).
- **C.** Because the Fock term is always negative.
- **D.** Because HF neglects the pairing channel.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $E_{HF} = \langle\Phi\vert H\vert\Phi\rangle$ for a normalised $\vert\Phi\rangle$, and the variational principle gives $\langle\Phi\vert H\vert\Phi\rangle\ge E_0$.
    2. A is wrong: Wick's theorem is exact for a determinant; nothing is neglected in evaluating $E[P]$.
    3. C is irrelevant to the bound, and D is false (a bound holds within any variational class).

**Q2 (multiple answers).** Which contractions appear when $\langle n_\uparrow n_\downarrow\rangle$ is factorised by Wick's theorem in the most general (number-non-conserving, non-collinear) determinant?

- **A.** $\langle n_\uparrow\rangle\langle n_\downarrow\rangle$
- **B.** $-\langle c^\dagger_\uparrow c_\downarrow\rangle\langle c^\dagger_\downarrow c_\uparrow\rangle$
- **C.** $\langle c^\dagger_\uparrow c^\dagger_\downarrow\rangle\langle c_\downarrow c_\uparrow\rangle$
- **D.** $\langle c^\dagger_{i}c_{j}\rangle\langle c^\dagger_jc_i\rangle$ for neighbours $i\neq j$

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. Eq. (9.9): Hartree (A), spin-flip Fock (B), pairing (C).
    2. D would require an interaction between different sites; it appears for $Vn_in_j$ (Eq. 9.12), not for the on-site $U$.

**Q3 (multiple answers).** For the half-filled square-lattice Hubbard model in HF:

- **A.** A Néel gap opens for every $U>0$.
- **B.** $\Delta\propto e^{-1/(UN_\sigma(E_F))}$ at weak coupling, as in BCS.
- **C.** $T_N^{HF}\to U/4$ at large $U$, which is a moment-formation scale, not an ordering scale.
- **D.** $T_N^{HF}>0$ is consistent with the Mermin-Wagner theorem because the order is antiferromagnetic.

??? success "Answer and line-by-line reasoning"
    **A and C.**

    1. A: the gap equation diverges as $\ln^2\Delta$, so it has a solution for any $U$.
    2. B is false: $N_\sigma(E_F)$ is infinite (van Hove); the law is $e^{-2\pi\sqrt{t/U}}$.
    3. C: Eq. (9.26) and its interpretation.
    4. D is false: Mermin-Wagner forbids any continuous-symmetry breaking at $T>0$ in 2D, antiferromagnetic included.

**Q4 (single answer).** Decoupling $Un_\uparrow n_\downarrow = U[n/2 - 2(S^z)^2]$ only in the $S^z$ channel (an Ising HS saddle point) gives the uniform ferromagnetic instability at

- **A.** $UN_\sigma(E_F) = 1$
- **B.** $2UN_\sigma(E_F) = 1$
- **C.** $\tfrac23UN_\sigma(E_F) = 1$
- **D.** never

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The saddle-point energy is $U(n/2 - 2m^2)$: the $m^2$ coefficient is $-2U$ instead of HF's $-U$.
    2. With kinetic cost $m^2/N_\sigma$: instability at $1/N_\sigma = 2U$ (Problem 9.2).
    3. This illustrates the Fierz ambiguity; HF's answer A is the variationally consistent one.

**Q5 (multiple answers).** About the restricted (paramagnetic) HF energy of the half-filled 8-site ring, $E_{RHF} = -9.657t + 2U$ (lab table):

- **A.** It equals first-order perturbation theory in $U$.
- **B.** It is an upper bound to the exact energy.
- **C.** It describes a paramagnetic Mott insulator at large $U$.
- **D.** The slope $2 = N/4$ reflects a double occupancy of $1/4$ per site, independent of $U$.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: $E_{RHF} = E_{kin}^{(0)} + U\sum_i\langle n_{i\uparrow}\rangle\langle n_{i\downarrow}\rangle$ evaluated in the $U = 0$ Fermi sea, which is first-order perturbation theory.
    2. B: any determinant gives an upper bound.
    3. C is false: RHF is a metal for all $U$ (Section 9.8.4).
    4. D: $\langle n_\uparrow\rangle\langle n_\downarrow\rangle = 1/4$ per site, so the interaction energy is $UN/4 = 2U$ for $N = 8$.

**Q6 (single answer).** On the 9-site triangular cluster at $U = 12t$, $E_{GHF} = -3.057t$ lies below $E_{UHF} = -2.861t$ because

- **A.** GHF breaks particle-number conservation.
- **B.** GHF can form the non-collinear 120° state, which satisfies the three antiferromagnetic bonds of each triangle better than any collinear state.
- **C.** UHF did not converge.
- **D.** GHF includes correlation beyond a single determinant.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. GHF allows $\langle S^\pm_i\rangle\ne0$; the solution found has $120.00°$ angles and zero total moment.
    2. A is false (number is fixed in `hf_cluster`); C is not the reason (many seeds, all converged); D is false (GHF is still one determinant).

**Q7 (multiple answers).** Mielke-Tasaki flat-band ferromagnetism on kagome:

- **A.** requires the flat band to be the lowest band (for electrons: $t<0$ in the convention $H = -t\sum c^\dagger c$).
- **B.** is proved for $N_e$ equal to the number of degenerate lowest single-particle states.
- **C.** is a case where HF gives the exact ground state.
- **D.** guarantees saturated ferromagnetism for any partial filling of the flat band.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: the argument needs the flat states to be the lowest kinetic-energy states.
    2. B: $N_e = N_c+1$ on the torus (5 on the 12-site cluster).
    3. C: the ground state $\vert F\rangle$ is one Slater determinant.
    4. D is false: at low flat-band filling the localised states can avoid each other and all total spins are degenerate.

**Q8 (single answer).** HF predicts ferromagnetism in the square-lattice Hubbard model at $n = 0.1$ for $U\gtrsim11.6t$. The main reason to distrust it is that

- **A.** the DOS at $E_F$ is zero at low density.
- **B.** two-particle scattering (the $T$-matrix) caps the effective interaction at a fraction of the bandwidth, so $U_{\text{eff}}N_\sigma<1$ (Kanamori).
- **C.** ferromagnetism is forbidden by Lieb's theorem at all fillings.
- **D.** HF overestimates kinetic energy.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (9.19): $U_{\text{eff}} = U/(1+U\Lambda)\le1/\Lambda\sim W$.
    2. A is false (the 2D DOS at the band bottom is finite, $\approx0.086$ per spin at $n = 0.1$).
    3. C is false: Lieb's theorem is about half filling on bipartite lattices.

**Q9 (multiple answers).** In which situations is static mean-field theory quantitatively reliable?

- **A.** BCS superconductivity in a conventional metal with $\xi_0\gg a$.
- **B.** The magnetic order and moment of a 3D large-moment antiferromagnet such as MnO at $T = 0$.
- **C.** The spin-1/2 Heisenberg chain.
- **D.** A fully polarised flat-band ferromagnet.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: the Ginzburg region is negligible because each pair overlaps with very many others.
    2. B: high coordination, large spin, $T = 0$: fluctuation corrections are small.
    3. C is false: the chain has no order at all ($m = 0$); HF gives $m\approx1/2$.
    4. D: the exact ground state is a determinant.

**Q10 (single answer).** Decoupling $Vn_in_j$ on kagome bonds in the Fock channel, a self-consistent solution with purely *imaginary* modulated $\chi_{ij} = \langle c^\dagger_{i\sigma}c_{j\sigma}\rangle$ describes

- **A.** a charge density wave on sites
- **B.** a real bond-order (bond-density) wave
- **C.** circulating loop currents that break time reversal
- **D.** an $s$-wave superconductor

??? success "Answer and line-by-line reasoning"
    **C.**

    1. The Fock term renormalises the hopping, $t_{ij}\to t_{ij}+V\chi_{ij}$; an imaginary part is a Peierls phase.
    2. A bond current $\propto\mathrm{Im}\,\chi_{ij}$ flows, and time reversal ($\chi\to\chi^*$) is broken.
    3. A needs the Hartree channel, B real $\chi$, D the pairing channel.

---

## Practice problems

### Problem 9.1 — The rotation-invariant HF form  (difficulty: ★☆☆)

Starting from the Hartree and Fock lines of Eq. (9.10), derive Eq. (9.11), including the constants. Check the result on a single site occupied by one electron with spin along $\hat x$.

??? success "Solution (line by line)"
    **Step 1.** With $n_\sigma = n/2+\sigma S^z$, the Hartree operator part is $\langle n_\uparrow\rangle n_\downarrow + n_\uparrow\langle n_\downarrow\rangle = \langle n\rangle n/2 - 2\langle S^z\rangle S^z$ (the cross terms $\pm\tfrac12(\langle n\rangle S^z - n\langle S^z\rangle)$ cancel between the two products).

    **Step 2.** The Hartree constant: $-\langle n_\uparrow\rangle\langle n_\downarrow\rangle = -\langle n\rangle^2/4 + \langle S^z\rangle^2$.

    **Step 3.** Fock: $\langle S^+\rangle S^- + S^+\langle S^-\rangle$. With $S^\pm = S^x\pm iS^y$, the product expands to $2(\langle S^x\rangle S^x + \langle S^y\rangle S^y)$ (the imaginary cross terms cancel). Its constant is $+\langle S^+\rangle\langle S^-\rangle = \langle S^x\rangle^2+\langle S^y\rangle^2$.

    **Step 4.** Sum, multiplied by $U$:

    $$
    \boxed{U n_\uparrow n_\downarrow\approx \tfrac U2\langle n\rangle n - 2U\langle\mathbf S\rangle\cdot\mathbf S - \tfrac U4\langle n\rangle^2 + U\langle\mathbf S\rangle^2}
    $$

    **Step 5 (check).** One electron with $\langle\mathbf S\rangle = \tfrac12\hat x$: the expectation value of the right side is $\tfrac U2 - 2U\cdot\tfrac14 - \tfrac U4 + \tfrac U4 = 0$, equal to the exact $\langle n_\uparrow n_\downarrow\rangle = 0$. With only the Hartree term (collinear decoupling) along $\hat z$ the answer would be $0$ too, but for a moment along $\hat x$ the Hartree term alone gives $U/4$: a spurious energy cost of non-$z$ moments that the Fock term removes.

### Problem 9.2 — Fierz ambiguity and the Stoner criterion  (difficulty: ★★☆)

(a) Verify the identities $n_\uparrow n_\downarrow = n/2 - 2(S^z)^2 = n/2 - \tfrac23\mathbf S^2$. (b) Take the HS saddle point of each form (replace $A^2\to2\langle A\rangle A - \langle A\rangle^2$, keep $n/2$ exactly) and derive the corresponding Stoner criterion for a uniform ferromagnet. (c) Which is right, and why?

??? success "Solution (line by line)"
    **Step 1.** $(S^z)^2 = \tfrac14(n_\uparrow - n_\downarrow)^2 = \tfrac14(n_\uparrow + n_\downarrow - 2n_\uparrow n_\downarrow)$ using $n_\sigma^2 = n_\sigma$. Hence $n_\uparrow n_\downarrow = n/2 - 2(S^z)^2$.

    **Step 2.** For spin 1/2 on a singly occupied site $\mathbf S^2 = 3/4$, and it vanishes on empty and doubly occupied sites, so $\mathbf S^2 = \tfrac34(n - 2n_\uparrow n_\downarrow)$ and $n_\uparrow n_\downarrow = n/2 - \tfrac23\mathbf S^2$.

    **Step 3.** Ising saddle point: energy per site $U(n/2 - 2m^2)$ with $m = \langle S^z\rangle$. Adding the kinetic cost $m^2/N_\sigma$: $E - E_0 = (1/N_\sigma - 2U)m^2$, instability at $2UN_\sigma = 1$.

    **Step 4.** Heisenberg saddle point: $U(n/2 - \tfrac23m^2)$, so $(1/N_\sigma - \tfrac23U)m^2$, instability at $\tfrac23UN_\sigma = 1$.

    **Step 5.** HF: $U(n^2/4 - m^2)$, instability at $UN_\sigma = 1$. The three answers bracket a factor of 3:

    $$
    \boxed{U_c^{\text{Ising}} = \tfrac{1}{2N_\sigma},\quad U_c^{HF} = \tfrac{1}{N_\sigma},\quad U_c^{\text{Heis}} = \tfrac{3}{2N_\sigma}}
    $$

    **Step 6.** HF is the expectation value of $H$ in a determinant, hence variational and unique. The saddle points are not variational; they become meaningful only together with their Gaussian fluctuations, which differ between decouplings and restore (to that order) the common answer. Sanity check: for $U<0$ the Ising form would even predict ferromagnetism, which is absurd.

### Problem 9.3 — Constant DOS: all or nothing  (difficulty: ★☆☆)

For a band with constant DOS $N_\sigma = 1/W$ on $[0,W]$, show that Eq. (9.14) is exactly quadratic in $m$ and that the HF ground state jumps from $m=0$ to $m = m_{\max}$ at $UN_\sigma = 1$.

??? success "Solution (line by line)"
    **Step 1.** $x$ electrons fill up to $\mu = Wx$; $E_{kin}(x) = \int_0^{Wx}\varepsilon\,d\varepsilon/W = Wx^2/2$.

    **Step 2.** $E_{kin}(n/2+m)+E_{kin}(n/2-m) = W(n^2/4 + m^2)$, exactly.

    **Step 3.** $E(m)/N = Wn^2/4 + Un^2/4 + (W - U)m^2$ for $0\le m\le m_{\max}$.

    **Step 4.** For $U<W$ the minimum is $m = 0$; for $U>W$ the energy decreases monotonically, so the minimum is at the boundary $m = m_{\max}$:

    $$
    \boxed{m = 0\ (UN_\sigma<1),\qquad m = m_{\max}\ (UN_\sigma>1)}
    $$

    **Step 5 (check).** Eq. (9.17) with $N' = N'' = 0$ gives $b = 0$, consistent. The 2D square lattice at low density has nearly constant DOS, which is why Fig. 9.2 shows saturation right at the Stoner line.

### Problem 9.4 — The Néel state at large $U$  (difficulty: ★★☆)

From Eq. (9.22) at $T = 0$, derive the first correction to $\Delta = U/2$ and $m = 1/2$ for $U\gg t$ on a lattice with coordination $z$. Compare with the lab at $U = 20t$.

??? success "Solution (line by line)"
    **Step 1.** Expand $1/E = \Delta^{-1}(1 + \varepsilon^2/\Delta^2)^{-1/2}\approx\Delta^{-1}(1 - \varepsilon^2/2\Delta^2)$.

    **Step 2.** $m = \frac1N\sum_{\mathbf k}\frac{\Delta}{2E_{\mathbf k}}\approx\frac12\Big(1 - \frac{\langle\varepsilon^2\rangle}{2\Delta^2}\Big)$, with $\langle\varepsilon^2\rangle = \frac1N\sum_{\mathbf k}\varepsilon_{\mathbf k}^2 = zt^2$ (each of the $z$ hoppings contributes $t^2$).

    **Step 3.** Insert $\Delta\approx U/2$ in the correction: $m\approx\frac12 - \frac{zt^2}{U^2}$, and $\Delta = Um$:

    $$
    \boxed{m\simeq\frac12 - \frac{zt^2}{U^2},\qquad \Delta\simeq\frac U2 - \frac{zt^2}{U}}
    $$

    **Step 4 (check).** Square lattice, $z = 4$, $U = 20t$: $m = 0.5 - 0.01 = 0.490$, $\Delta = 9.80t$. The lab prints $m = 0.49027$, $\Delta = 9.80533$. The quantum (spin-wave) reduction to $0.307$ is absent: HF only knows the reduction from virtual hopping, of order $(t/U)^2$.

### Problem 9.5 — Large-$U$ UHF energy is the classical Néel energy  (difficulty: ★★☆)

Show that the UHF energy per site of the half-filled Néel state on a bipartite lattice tends to $-zt^2/U$ and equals the energy of the classical Néel state of $H_J = J\sum_{\langle ij\rangle}(\mathbf S_i\cdot\mathbf S_j - \tfrac14)$, $J = 4t^2/U$. Compare with the 8-site ring at $U = 12t$.

??? success "Solution (line by line)"
    **Step 1.** Kinetic energy: in the lower band of Eq. (9.21) $\langle H_0\rangle = -\varepsilon^2/E$ per $\mathbf k$ in the RBZ, per spin. Summing over the RBZ and both spins: $E_{kin}/N = -\frac1N\sum_{\mathbf k\in BZ}\varepsilon_{\mathbf k}^2/E_{\mathbf k}\approx-zt^2/\Delta = -2zt^2/U$.

    **Step 2.** Interaction: $U(\tfrac14 - m^2)$ per site, with $m^2\approx\tfrac14 - zt^2/U^2$ (Problem 9.4): $E_{int}/N\approx zt^2/U$.

    **Step 3.** Total:

    $$
    \boxed{E_{UHF}/N\to-\frac{zt^2}{U}}
    $$

    **Step 4.** Classical Néel: $\mathbf S_i\cdot\mathbf S_j = -1/4$, so each bond contributes $-J/2 = -2t^2/U$; there are $z/2$ bonds per site: $-zt^2/U$. Equal.

    **Step 5 (check).** Ring: $z = 2$, $N = 8$, $U = 12t$: $-8\cdot2/12 = -1.333t$. Lab: $E_{UHF} = -1.324t$ (the difference is higher order in $t/U$). The exact Heisenberg value, $-1.884t$, is lower by the quantum fluctuations.

### Problem 9.6 — Spirals at large $U$ and the 120° state  (difficulty: ★★★)

(a) Show that for $\Delta\gg t$ the HF energy per site of the spiral (9.29) at half filling is $E/N = -\frac{t^2}{2U}\sum_{\boldsymbol\delta}(1-\cos\mathbf Q\cdot\boldsymbol\delta)$, the classical Heisenberg energy of a spiral. (b) Minimise for the triangular lattice and evaluate for the 9-site cluster at $U = 12t$; compare with the lab's GHF energy.

??? success "Solution (line by line)"
    **Step 1.** At half filling one of the two states per $\mathbf k$ is occupied (lower band over the full BZ). Expand $E_-(\mathbf k)\approx\bar\varepsilon_{\mathbf k} - \Delta - (\varepsilon_{\mathbf k}-\varepsilon_{\mathbf k+\mathbf Q})^2/(8\Delta)$, $\bar\varepsilon = (\varepsilon_{\mathbf k}+\varepsilon_{\mathbf k+\mathbf Q})/2$.

    **Step 2.** Use Eq. (9.8): $E = \sum_{occ}\epsilon_a$ minus double counting. With Eq. (9.11) the mean-field Hamiltonian contains $+\tfrac U2n_i$ (per site: $+U/2$), the field term (eigenvalue part $-\Delta$) and the constants $-\tfrac U4 + Um^2$. At $m = \tfrac12$, $\Delta = U/2$: $\tfrac U2 - \tfrac U4 + \tfrac U4 - \tfrac U2 = 0$, so only the last term of Step 1 survives (corrections from $m<\tfrac12$ are of higher order because $E$ is stationary in $m$).

    **Step 3.** $\langle\bar\varepsilon\rangle = 0$ and $\langle(\varepsilon_{\mathbf k}-\varepsilon_{\mathbf k+\mathbf Q})^2\rangle = 2\langle\varepsilon^2\rangle - 2\langle\varepsilon_{\mathbf k}\varepsilon_{\mathbf k+\mathbf Q}\rangle = 2t^2\sum_{\boldsymbol\delta}(1-\cos\mathbf Q\cdot\boldsymbol\delta)$, since $\langle\varepsilon_{\mathbf k}\varepsilon_{\mathbf k+\mathbf Q}\rangle = t^2\sum_{\boldsymbol\delta}\cos\mathbf Q\cdot\boldsymbol\delta$.

    **Step 4.** $E/N = -\frac{2t^2}{8\Delta}\sum_{\boldsymbol\delta}(1-\cos\mathbf Q\cdot\boldsymbol\delta) = -\frac{t^2}{2U}\sum_{\boldsymbol\delta}(1-\cos\mathbf Q\cdot\boldsymbol\delta)$.

    **Step 5 (classical check).** $J\sum(\mathbf S_i\cdot\mathbf S_j - \tfrac14)$ with $\mathbf S_i\cdot\mathbf S_j = \tfrac14\cos\mathbf Q\cdot\boldsymbol\delta$: per site $\tfrac12\sum_{\boldsymbol\delta}\tfrac J4(\cos - 1) = -\frac{t^2}{2U}\sum_{\boldsymbol\delta}(1-\cos)$ with $J = 4t^2/U$. Identical. For $\mathbf Q = (\pi,\pi)$, $z = 4$: $-4t^2/U$, as in Problem 9.5.

    **Step 6 (triangular).** Minimising means minimising $\sum_{\boldsymbol\delta}\cos\mathbf Q\cdot\boldsymbol\delta$ over the six neighbours; at $\mathbf Q = $ K all six cosines equal $-1/2$ (adjacent spins at 120°), giving $\sum(1-\cos) = 9$:

    $$
    \boxed{E/N = -\frac{9t^2}{2U}}
    $$

    **Step 7 (numbers).** $N = 9$, $U = 12t$: $E = -81/24 = -3.375t$. The lab's GHF gives $-3.057t$: higher, because at $U = 12t$ the moment is only $0.476$ and higher orders in $t/U$ matter more for the frustrated lattice; ED gives $-3.401t$. Sanity check: the classical limit is approached from above as $U$ grows, since HF is variational at every $U$.

### Problem 9.7 — How wrong is HF for La$_2$CuO$_4$?  (difficulty: ★☆☆)

Use the one-band Hubbard model with the typical estimates $t\approx0.4$ eV, $U\approx12t$ for the CuO$_2$ plane. (a) Compute $J$. (b) Read $T_N^{HF}$ and the HF gap $2\Delta$ from the lab table. (c) Compare with $T_N\approx300$ K and an optical gap of roughly 2 eV, and name the physics responsible for each discrepancy.

??? success "Solution (line by line)"
    **Step 1.** $J = 4t^2/U = 4(0.16)/4.8 = 0.133$ eV, in the range of the measured superexchange.

    **Step 2.** At $U = 12t$ the lab gives $T_N^{HF} = 2.892t = 1.16$ eV $= 1.34\times10^4$ K ($1$ eV $= 11605$ K) and $\Delta = 5.690t$, i.e. $2\Delta = 11.38t = 4.55$ eV.

    $$
    \boxed{T_N^{HF}\approx1.3\times10^4\ \text{K}\ (\text{vs }\approx300\ \text{K}),\qquad 2\Delta^{HF}\approx4.6\ \text{eV}\ (\text{vs}\approx2\ \text{eV})}
    $$

    **Step 3.** $T_N$: wrong by a factor $\sim45$; in 2D the true $T_N = 0$ (Mermin-Wagner) and the observed order comes from interlayer coupling acting on a large 2D correlation length; the relevant scale is $J$, not $U$. Gap: the one-band model is an effective description of a charge-transfer insulator, and the HF gap $\approx U$ ignores the dynamical broadening of the Hubbard bands; the comparison mainly shows that HF gap scales should not be trusted quantitatively. Sanity check: $T_N^{HF}\approx U/4 = 1.2$ eV, as Eq. (9.26) says.

### Problem 9.8 — GHF on the kagome Hubbard model (numerical)  (difficulty: ★★☆)

Using `hf_cluster` from the lab, run UHF and GHF on the half-filled 12-site kagome cluster (`lattices.kagome().cluster((2, 2), t=1.0)`, 12 electrons) at $U = 6t$ and $10t$ with at least 10 random starts. Report the energies, the local moments, the NN angles and the pattern; explain why this cluster selects it.

??? success "Solution (line by line)"
    **Step 1.** Copy `hf_cluster` (or import the lab file's function) and call `hf_cluster(T, U, 12, "uhf")` and `hf_cluster(T, U, 12, "ghf", ntrial=10)`; extract $\mathbf S_i$ as in part 4 of the lab.

    **Step 2 (results, from our run).** $U = 6t$: $E_{UHF} = -5.551t$, $E_{GHF} = -5.900t$, $\vert\mathbf S_i\vert = 0.413$. $U = 10t$: $E_{UHF} = -3.232t$, $E_{GHF} = -3.572t$, $\vert\mathbf S_i\vert = 0.470$. All 24 NN angles are $120°$ and $\sum_i\mathbf S_i = 0$; different seeds agree to $10^{-6}t$.

    **Step 3 (pattern).** The spin of each sublattice is the same in all four unit cells: the coplanar $\mathbf q = 0$ state.

    $$
    \boxed{\text{GHF ground state: } \mathbf q = 0,\ 120°,\ E_{GHF}(10t) = -3.572t}
    $$

    **Step 4 (why).** The $\sqrt3\times\sqrt3$ state needs a three-cell period, impossible on a $2\times2$ torus; the cluster geometry, not the physics, made the choice. On a $3\times3$ or $6\times6$ cluster both patterns fit and their HF energy difference is small; distrust any conclusion that depends on it (Section 9.7.2). Sanity check: the GHF energy lies below UHF (non-collinear wins, as on the triangle) and both rise towards zero as $U$ grows, as $-t^2/U$ physics requires.

---

## Research project — How large is the true ferromagnetic window of nearly flat kagome bands?

!!! info "At a glance"
    **Question:** When the kagome flat band acquires a dispersion (next-nearest-neighbour hopping $t'$, doping away from $N_e = N_c+1$), over what range of $(U, t', n)$ does saturated ferromagnetism survive in the exact ground state, and by how much does Hartree-Fock overestimate this range and the spin stiffness?
    **Test beds:** single-orbital kagome Hubbard model with $t<0$ and $t'$; the square lattice as a control without flat band; optionally a minimal Wannier model of a kagome ferromagnet (Fe$_3$Sn$_2$- or Co$_3$Sn$_2$S$_2$-type) or of a flat-band kagome compound (FeSn/CoSn-type).
    **Methods:** momentum-space and real-space UHF/GHF (this lab), HF+RPA spin-wave stiffness, ED with your own vectorised sector code (Chapter [10](ch10-exact-diagonalisation.md)) on 12-, 18- and 27-site clusters, DMRG on cylinders (Chapter [12](ch12-dmrg-tensor-networks.md)) for the largest systems.
    **Compute:** HF and RPA: laptop. ED up to $\sim10^7$ states: workstation, tens of core-hours. DMRG cylinders: $10^2$-$10^3$ core-hours.
    **Target journals:** Phys. Rev. B for a careful map with benchmarks; Phys. Rev. Research or npj Quantum Materials if the map yields a sharp, testable criterion applied to a real compound.

### Why it matters

Flat bands are the cleanest route to itinerant ferromagnetism, and kagome metals are the main materials platform with flat bands near $E_F$. The Mielke-Tasaki theorem covers a perfectly flat band at one filling; real bands are neither. Stoner (mean-field, including DFT) reasoning is exact at that point and unreliable elsewhere, so a quantitative map of where it holds is directly useful for interpreting magnetism in kagome compounds.

### The open question

For the model $H = -t\sum_{\langle ij\rangle}c^\dagger c - t'\sum_{\langle\langle ij\rangle\rangle}c^\dagger c + U\sum n_\uparrow n_\downarrow$ with the flat band at the bottom: (i) what is the boundary $U_c(t', \delta n)$ of the saturated ferromagnet in the exact ground state, where $\delta n$ is the deviation from flat-band filling; (ii) how does it compare with the HF boundary; (iii) how do the HF+RPA and exact spin stiffnesses compare along the boundary? Rigorous results exist for special perturbations of flat bands [Tasaki 1995, 1998], and numerical studies of flat-band ferromagnetism in various lattices exist. **Search arXiv (flat-band ferromagnetism, kagome Hubbard ferromagnetism, Tasaki nearly flat band) before starting**, and position your work, for example by the systematic HF-versus-exact comparison or by the materials application.

### Plan, step by step

1. **Reproduce the lab** (Section 9.6): HF saturation at $n = 1/3$ and the ED check $E_0 = -10\vert t\vert$ on 12 sites. *Checkpoint:* exact numbers as in Worked Example 9.2.
2. **HF map.** Add $t'$ to the $\mathbf k$-space Stoner calculation and compute the HF phase boundary $U_c^{HF}(t',n)$ for uniform ferromagnetism, then run real-space GHF on $6\times6$ supercells to check that no inhomogeneous or spiral state beats it. *Expected:* $U_c^{HF}\to0$ as $t'\to0$ at the flat-band filling, growing roughly as $1/N_\sigma(E_F)\propto W_{\text{flat}}$.
3. **Exact boundary on clusters.** Write a vectorised sector Hamiltonian (bit-string basis, `scipy.sparse`) and use Lanczos to find the total spin of the ground state for 12-, 18- and 27-site clusters with $N_e$ near $N_c+1$. A practical test: the ground state is saturated if the lowest energy in the $S^z = S_{\max}-1$ sector equals that in $S^z = S_{\max}$. *Checkpoint:* at $t' = 0$, $N_e = N_c+1$ the result must be saturated for any $U>0$ on every cluster.
4. **Stiffness.** Compute the one-magnon dispersion exactly (one flipped spin in the polarised background: dimension $\sim N^2$, any cluster size) and compare with HF+RPA (Chapter [17](ch17-rpa-instabilities.md)). *Expected:* RPA overestimates the stiffness; quantify by how much as $t'$ grows.
5. **Larger systems.** Use DMRG on width-4 or width-6 cylinders at selected points to fix the boundary in the thermodynamic limit.
6. **Material.** Build a minimal Wannier model of one kagome compound with a flat band near $E_F$ (Chapter [16](ch16-ab-initio-downfolding.md)), place it on your map, and state whether its magnetism lies inside the robust flat-band window or relies on mean-field over-ordering.

### What makes it publishable

A quantitative ratio "HF window / exact window" as a function of $t'/t$ and $\delta n$, with finite-size control, is a reusable benchmark. Figures: the $(t'/t, U/t)$ phase diagram at several fillings with HF and exact boundaries; magnon dispersions (exact vs RPA); finite-size scaling of the boundary; the material placed on the map.

### Risks, controls and how to know you are wrong

* *Finite-size effects*: flat-band degeneracies depend on the torus; count the lowest-level degeneracy as in the lab and use several cluster shapes.
* *Competing states* (partial polarisation, charge order away from $\delta n = 0$): decide by total spin, not energies alone; compare with GHF solutions from many seeds.
* *Overclaiming for materials*: multi-orbital Hund's coupling can stabilise ferromagnetism independently; say what the single-orbital model can and cannot decide.

### Starting point in this repository

`code/labs/ch09_mean_field.py`, part 3 (Stoner on kagome with `kag.bands`; add $t'$ via `{1: -1.0, 2: tp}`) and part 4 (`hf_cluster` for GHF on supercells built with `lattices.kagome().cluster((L, L), t={1: -1.0, 2: tp})`). The ED in part 3 uses `fock.hubbard_hamiltonian`, which is fine up to $\sim10^5$ states; beyond that, write the vectorised builder of step 3.

---

## Further reading

* P. Fazekas, *Lecture Notes on Electron Correlation and Magnetism* (World Scientific, 1999) — HF, Stoner, Kanamori and Nagaoka at the level of this chapter.
* J.-P. Blaizot and G. Ripka, *Quantum Theory of Finite Systems* (MIT Press, 1986); P. Ring and P. Schuck, *The Nuclear Many-Body Problem* (Springer, 1980) — the variational HF formalism, stability, projected HF.
* A. Szabo and N. S. Ostlund, *Modern Quantum Chemistry* (Dover, 1996) — HF algorithms, UHF/GHF in practice.
* A. Auerbach, *Interacting Electrons and Quantum Magnetism* (Springer, 1994) — HS decouplings, large-$N$ and spin-wave corrections.
* T. Moriya, *Spin Fluctuations in Itinerant Electron Magnetism* (Springer, 1985) — why Stoner $T_C$ fails and what replaces it.
* E. C. Stoner, *Proc. R. Soc. Lond. A* **165**, 372 (1938); J. F. Janak, *Phys. Rev. B* **16**, 255 (1977) — Stoner theory and its DFT parameters.
* J. Kanamori, *Prog. Theor. Phys.* **30**, 275 (1963); Y. Nagaoka, *Phys. Rev.* **147**, 392 (1966).
* D. R. Penn, *Phys. Rev.* **142**, 350 (1966); J. E. Hirsch, *Phys. Rev. B* **31**, 4403 (1985) — HF phase diagrams and the weak-coupling Néel gap.
* H. J. Schulz, *Phys. Rev. Lett.* **64**, 1445 (1990); J. Zaanen and O. Gunnarsson, *Phys. Rev. B* **40**, 7391 (1989); D. Poilblanc and T. M. Rice, *Phys. Rev. B* **39**, 9749 (1989) — spirals and stripes.
* A. Mielke, *J. Phys. A* **24**, L73 (1991); H. Tasaki, *Phys. Rev. Lett.* **69**, 1608 (1992); A. Mielke and H. Tasaki, *Commun. Math. Phys.* **158**, 341 (1993); H. Tasaki, *Phys. Rev. Lett.* **75**, 4678 (1995); H. Tasaki, *Prog. Theor. Phys.* **99**, 489 (1998) — flat-band ferromagnetism.
* N. D. Mermin and H. Wagner, *Phys. Rev. Lett.* **17**, 1133 (1966); P. C. Hohenberg, *Phys. Rev.* **158**, 383 (1967).
* A. W. Sandvik, *Phys. Rev. B* **56**, 11678 (1997); A. W. Sandvik, *Phys. Rev. Lett.* **80**, 5196 (1998); R. Staudt, M. Dzierzawa and A. Muramatsu, *Eur. Phys. J. B* **17**, 411 (2000) — exact benchmarks for moments and Néel temperatures.
* P. W. Anderson, *Phys. Rev.* **124**, 41 (1961) — the mean-field local moment (Chapter [8](ch08-anderson-kondo.md)).
* S. Nakatsuji, N. Kiyohara and T. Higo, *Nature* **527**, 212 (2015) — the non-collinear kagome antiferromagnet Mn$_3$Sn.
