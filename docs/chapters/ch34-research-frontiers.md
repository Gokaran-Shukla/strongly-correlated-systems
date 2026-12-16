# Chapter 34 — Research frontiers and how to publish correlated-electron work

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch34-research-frontiers/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch34-research-frontiers/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Navigate a map of the main open problems in correlated electrons (kagome metals, the Hubbard model, strange metals, spin liquids, flat bands and moiré systems, Hund's metals, nickelates, correlated altermagnets, correlated orbital and spin transport, machine learning for many-body physics and for downfolding) and say, for each, what a computational physicist can contribute.
    - Choose a research problem with a sharp, checkable deliverable, using explicit criteria rather than taste alone.
    - Benchmark a method against exact limits, sum rules and other methods, and derive the finite-size corrections you should expect.
    - Attach honest error bars: binning for correlated Monte Carlo data, bootstrap and jackknife for derived quantities, and fit-window scans for systematic extrapolation errors.
    - Make a computational project reproducible (version control, data, open code) and write it up for Phys. Rev. B, Phys. Rev. Lett., npj Quantum Materials or Nature Communications, including the cover letter and the reply to referees.
    - Plan a collaboration with experimentalists and take one of this course's chapter projects to a preprint on a realistic timeline.

**Prerequisites:** Chapters 10–16 (methods), 17–21 (instabilities), 29 (kagome metals); any of the other materials chapters helps · **Lab:** `code/labs/ch34_research_frontiers.py` · **Test beds:** kagome AV3Sb5, CsTi3Bi5, ScV6Sn6, FeGe; square-lattice cuprate planes; moiré TMDs; La3Ni2O7; Sr2RuO4; the spin-1/2 Heisenberg chain as an exactly solvable benchmark.

This chapter is different from the others. The earlier chapters taught physics and methods; this one is about *doing research* with them. It still has derivations — the statistics of error bars and the theory of finite-size corrections are physics, and they decide whether a number in a paper means anything — and it still ends with a quiz, problems and a project. The project is a meta-project: take one of the 33 chapter projects of this course to a preprint.

!!! warning "Read this first"
    The field moves quickly. Every statement below about what is "open" reflects the literature as the author understands it and will age. Before you start any project, search arXiv (cond-mat.str-el, cond-mat.supr-con, cond-mat.mtrl-sci) for the last two to three years of work on your question, read the most recent reviews, and talk to at least one person working on it. Never assume a problem is unsolved because a textbook says it is.

## 34.1 What a research-level contribution looks like

A paper in correlated-electron theory makes one of four kinds of contribution:

1. **A controlled answer to a well-posed model question** — for example, the ground-state phase of a lattice model at given parameters, with error bars that survive extrapolation. The Simons-collaboration benchmark of the two-dimensional Hubbard model is the archetype.
2. **A materials prediction or explanation** — a downfolded model with ab initio parameters (Chapter 16) that explains or predicts a measured spectrum, an ordering vector, a transition temperature or a transport coefficient.
3. **A new method or a substantial improvement** — a solver, an approximation with a clear range of validity, or an algorithm that makes a previously impossible calculation possible, benchmarked against existing methods.
4. **A new concept** — a mechanism, a classification, an order parameter, a response function, with at least one concrete model in which it is realised.

All four require the same three things: a precisely stated question, a result with a quantified uncertainty, and an argument for why the result is correct (benchmarks, limits, cross-checks). The rest of this chapter is organised around those three things.

## 34.2 A map of open problems

The table below is a compass, not an inventory. For each area it lists the central question, the methods from this course that bite, and the chapter whose project is closest. The subsections then give more detail.

| Area | Central open question (simplified) | Methods that bite | Closest chapter |
|---|---|---|---|
| Kagome metals AV3Sb5 and relatives | Mechanism and symmetry of the 2×2 charge order; time-reversal breaking; nematicity; pairing | Wannier + cRPA, RPA/FRG, DFT phonons, mean field on realistic models | 17, 18, 19, 29 |
| Hubbard model ground state | Is d-wave superconductivity the ground state of the doped square-lattice model, and for which $t'$? | DMRG, AFQMC, DMET, iPEPS, cluster DMFT | 6, 11, 12, 15 |
| Strange metals | Origin of $T$-linear resistivity and Planckian scattering | Cluster DMFT, high-$T$ QMC, SYK-type models | 5, 33 |
| Spin-liquid identification | How to positively identify a QSL in a real material | DMRG, tensor networks, VMC, dynamical structure factors | 22, 23, 24 |
| Flat bands and moiré | Nature of correlated insulators and superconductors; role of quantum geometry | Projected Hartree–Fock, ED in flat bands, DMRG | 30, 31 |
| Hund's metals | Quantitative coherence scales; Hund's physics in new materials | DFT+DMFT with full Coulomb vertex, slave spins | 14, 16, 26 |
| Nickelates | Which orbitals and which pairing in infinite-layer and bilayer nickelates | Two-orbital models, FRG/RPA, DMFT | 16, 18, 28 |
| Correlated altermagnets | How correlations renormalise spin splitting and transport in altermagnets | DFT+DMFT, Hubbard models with altermagnetic order | 9, 14, 31 |
| Correlated orbital/spin transport | How $U$, $J$ and vertex corrections change orbital and spin Hall conductivities | Kubo formula with DMFT self-energies, RPA vertex | 4, 14, 33 |
| Machine learning for many-body physics | Reliable neural-network states; ML-accelerated downfolding with uncertainty | Neural quantum states, Gaussian processes, graph networks | 10, 16 |

### 34.2.1 Kagome metals: charge order, time reversal, nematicity, pairing

**Established.** The AV3Sb5 family (A = K, Rb, Cs; Ortiz et al., 2019) shows a charge-density wave (CDW) with an in-plane 2×2 reconstruction below roughly 80–100 K, depending on A, and superconductivity at a few kelvin or below at ambient pressure (Ortiz et al., 2020). Van Hove singularities of the vanadium kagome net lie close to the Fermi level at the M points, with the sublattice-interference structure of [Chapter 29](ch29-kagome-metals.md). The 2×2 order involves all three M vectors (a "3Q" order). Muon-spin relaxation has been interpreted as time-reversal-symmetry (TRS) breaking at the CDW (Mielke et al., 2022), while some high-resolution Kerr experiments report no TRS-breaking signal: the question is contested. Several probes report twofold rotational symmetry (nematicity) inside the CDW phase (Nie et al., 2022). CsTi3Bi5 (no CDW), ScV6Sn6 ($\sqrt3\times\sqrt3$ order) and FeGe (CDW inside a magnetically ordered state) sharpen the questions.

**Open, stated precisely.**

- *Mechanism.* With ab initio hopping, cRPA interactions *including the nearest-neighbour $V$*, and ab initio electron–phonon couplings, which 3Q order — real bond order, imaginary bond order (loop currents), or both — minimises the free energy, and by how much? Electronic scenarios (Kiesel, Platt and Thomale, 2013; Denner, Thomale and Neupert, 2021) and phonon scenarios (DFT finds unstable phonons at M and L) both have support.
- *Time reversal.* Loop currents and real bond orders belong to different irreducible representations (Appendix B). Which observable distinguishes them unambiguously, and how large is the predicted signal for realistic parameters?
- *Nematicity.* Is it a secondary order from the stacking of 3Q orders along $c$, or an independent instability?
- *Pairing.* What is the gap symmetry on the CDW-reconstructed Fermi surface, and how does it evolve through the pressure double dome?

**What you can contribute.** Wannier models with V $d$ and Sb $p$ orbitals, cRPA $U$ and $V$, followed by RPA/FRG ([Chapters 17](ch17-rpa-instabilities.md)–[18](ch18-functional-rg.md)) or mean-field energetics of competing 3Q orders ([Chapter 19](ch19-density-waves.md)). The deliverable is a number with an error bar, e.g. the energy difference between real and imaginary 3Q orders versus $V/U$, with the cRPA uncertainty propagated.

!!! example "Kagome check"
    A model-level claim about AV3Sb5 should (i) reproduce the DFT Fermi surface including the Sb-derived pockets; (ii) use interactions within the cRPA range rather than tuned freely; (iii) predict the observed 2×2 (not $\sqrt3\times\sqrt3$) ordering vector. Many model studies pass only the first test.

### 34.2.2 The ground state of the Hubbard model

**Established.** At half filling the square-lattice model is an antiferromagnetic Mott insulator for all $U>0$. Away from it, stripes and uniform $d$-wave superconductivity are nearly degenerate. For $t'=0$ near 1/8 doping a multi-method study found a filled stripe (Zheng et al., 2017), and a later study found no superconducting ground state (Qin et al., 2020); the next-nearest-neighbour hopping $t'$ shifts the balance. **Open:** for realistic $t'/t$ and $U/t\approx6$–$10$, over which doping range is $d$-wave superconductivity the ground state, and how do three-band models change this? What is the kagome Hubbard phase diagram away from special fillings? **Contribution:** the bar is high — only multi-method, extrapolated results are believed — so pick a well-defined sub-question (one cylinder width, one doping) and extrapolate carefully, or contribute a new diagnostic.

### 34.2.3 Strange metals and Planckian dissipation

**Established.** Many correlated metals show $T$-linear resistivity with $1/\tau\approx\alpha k_BT/\hbar$, $\alpha\sim1$ (Bruin et al., 2013; Legros et al., 2019; Hartnoll and Mackenzie, 2022); SYK-type models are solvable examples (Chowdhury et al., 2022), and QMC of the doped Hubbard model shows $T$-linear resistivity at relatively high $T$ (Huang et al., 2019). **Open:** a universal mechanism? What fixes $\alpha$? How do the strange metal, the pseudogap and quantum criticality relate in a given material? **Contribution:** controlled transport calculations (cluster DMFT with estimated vertex corrections) for material-specific models, e.g. multi-orbital kagome or Hund's metals.

### 34.2.4 Identifying quantum spin liquids

**Established.** DMRG finds no order in the kagome Heisenberg antiferromagnet, with energy per site about $-0.438J$ to $-0.439J$ and a gapped spin liquid (Yan, Huse and White, 2011; Depenbrock, McCulloch and Schollwöck, 2012), while other work argues for a gapless Dirac spin liquid (Liao et al., 2017). Herbertsmithite shows a neutron continuum (Han et al., 2012) but has Cu/Zn site disorder; a half-quantised thermal Hall effect reported in $\alpha$-RuCl3 (Kasahara et al., 2018) has been debated. **Open:** there is no single smoking gun; what is the predicted $S(\mathbf q,\omega)$ of each candidate state *with* the disorder and anisotropies of the real compound? **Contribution:** predictive spectra from realistic exchange parameters ([Chapter 7](ch07-strong-coupling.md) or DFT energy mapping) and their sensitivity to disorder.

### 34.2.5 Flat bands and moiré correlations

**Established.** Twisted bilayer graphene shows correlated insulators and superconductivity (Cao et al., 2018); moiré TMDs realise tunable Hubbard-like models; fractional quantum anomalous Hall states have been reported in moiré and multilayer systems; in ideal flat bands quantum geometry controls the superfluid stiffness (Peotta and Törmä, 2015). **Open:** which symmetry-broken insulator at each filling under strain and disorder; the pairing mechanism; how far flat-band and quantum-geometry ideas carry over to kagome flat bands, which are never isolated in real materials. **Contribution:** projected Hartree–Fock and flat-band ED with realistic form factors; quantum-geometric stiffness from Wannier models of kagome compounds.

### 34.2.6 Hund's metals

**Established.** In multi-orbital metals away from half filling, Hund's $J$ controls the coherence scale, with large mass enhancements and orbital selectivity (Haule and Kotliar, 2009; Georges, de' Medici and Mravlje, 2013); Fe-based superconductors and Sr2RuO4 are canonical, and the Sr2RuO4 pairing question reopened after revised NMR (Pustogow et al., 2019). **Open:** parameter-free coherence temperatures; Hund's physics in Fe- and Co-based kagome metals. **Contribution:** DFT+DMFT with the full rotationally invariant vertex and careful double counting compared with ARPES and quantum oscillations; RISB scans across a family ([Chapter 13](ch13-slave-particles.md)).

### 34.2.7 Nickelates

**Established.** Superconductivity in infinite-layer Nd$_{0.8}$Sr$_{0.2}$NiO$_2$ films (Li et al., 2019) and near 80 K in La3Ni2O7 under pressure (Sun et al., 2023). **Open:** the role of rare-earth $5d$ pockets in the infinite-layer compounds; in La3Ni2O7, interlayer $d_{z^2}$-driven $s_\pm$ versus $d_{x^2-y^2}$-driven $d$-wave pairing, and the role of oxygen stoichiometry. **Contribution:** bilayer two-orbital models with cRPA parameters solved by RPA/FRG, plus DFT+DMFT mass renormalisations, with explicit tests of how sensitive the predicted pairing is to the model.

### 34.2.8 Altermagnets with correlations

**Established.** Altermagnets are compensated collinear magnets whose opposite-spin sublattices are related by a rotation, giving non-relativistic $d$-, $g$- or $i$-wave spin splitting (Šmejkal, Sinova and Jungwirth, 2022); MnTe and CrSb are candidates, while RuO2 has become controversial. **Open:** how local correlations renormalise the splitting and anomalous transport; altermagnetic Mott insulators; coexistence with superconductivity. **Contribution:** spin- and momentum-resolved DFT+DMFT spectra; Hubbard models with altermagnetic order on kagome- or Lieb-derived lattices, mean field checked by ED.

### 34.2.9 Correlations and orbital/spin transport

**Established.** Large orbital Hall effects are predicted even in light metals (Bernevig, Hughes and Zhang, 2005; Go et al., 2018) and were observed in Ti (Choi et al., 2023); almost all predictions use non-interacting Kubo formulas on DFT bands. **Open:** how $U$, $J$ and vertex corrections change orbital and spin Hall conductivities in correlated metals. To the author's knowledge no systematic study exists — check before starting. **Contribution:** a Kubo formula with DMFT self-energies, first for a two-orbital model and then for a Wannier model, with vertex corrections estimated in a controlled limit — a natural extension of an existing Wannier OHC code.

### 34.2.10 Machine learning for many-body problems and for downfolding

**Established.** Neural-network quantum states represent spin-model ground states variationally (Carleo and Troyer, 2017); ML is widespread in materials science (Carleo et al., 2019). **Open:** when are neural states better than DMRG or tensor networks for frustrated 2D models at equal cost? Can surrogates predict cRPA $U$ and $J$ across a family with calibrated uncertainty, enabling high-throughput DFT+DMFT? **Contribution:** papers here are judged by benchmarks against exact data and by honest uncertainty: a surrogate validated on held-out compounds whose intervals pass the coverage test of Section 34.5 is a well-posed deliverable.

## 34.3 How to choose a problem

A research problem is a bet. You invest months; the payoff depends on whether the answer is interesting, whether you can get it, and whether someone else gets it first. Four criteria, applied honestly, remove most bad bets.

1. **Sharpness.** Can you write the question as one sentence ending in a question mark, whose answer is a number, a sign, a symmetry label or a phase boundary? "Study correlations in CsV3Sb5" fails. "Does adding the cRPA nearest-neighbour $V$ to the 30-orbital Wannier model of CsV3Sb5 change the leading RPA instability from spin-density wave to real 3Q bond order, and at what $V/U$?" passes.
2. **Checkability.** Is there a limit, a benchmark or an experiment that could prove you wrong? A result that cannot be wrong cannot be right either.
3. **Comparative advantage.** What do you have that most groups do not — a code (a Wannier Kubo code, a RISB solver, an FRG code), access to a material's data, an experimental collaborator, a method combination? Projects at the intersection of two skills (e.g. ab initio downfolding *and* FRG) face less competition than projects inside one.
4. **Scope versus time.** Can the minimal publishable version be done in three to six months? Plan the minimal version and an extension; publish the minimal version if the extension stalls.

Two further habits help. First, a **risk ladder**: break the project into steps whose failure modes are different (e.g. step 1 reproduces a published result; step 2 adds one new ingredient; step 3 is the new physics), so that a failure tells you something. Second, a **portfolio**: at any time run one safe project (certain to give a PRB), one medium project and at most one high-risk project.

!!! tip "The abstract-first test"
    Before computing anything, write the abstract you hope to write, with the numbers left as blanks. If you cannot fill in what kind of number goes in each blank and why a reader would care, the problem is not yet sharp. Keep this draft; at the end, compare it with the abstract you actually write.

## 34.4 Benchmarking and cross-checking methods

No correlated-electron method is exact in the regimes that matter, so credibility comes from cross-checks. Organise them in a hierarchy.

**Level 1 — exact limits of your own code.** Every code should reproduce:

- the non-interacting limit $U=0$ (band structure, Lindhard susceptibility; for the kagome lattice in this course's convention the flat band at $E=+2t$, Dirac points at $E=-t$ and van Hove points at $E=0$ and $E=-2t$);
- the atomic limit $t=0$ (Hubbard bands at $\pm U/2$ at half filling, Curie susceptibility);
- a small exactly solvable cluster — the two-site Hubbard model at half filling has ground-state energy

$$
E_0^{\rm 2site} = \frac{U}{2} - \sqrt{\left(\frac{U}{2}\right)^2 + 4t^2},
\tag{34.1}
$$

which tends to $-4t^2/U$ for $U\gg t$ (the superexchange of Chapter 7);
- symmetry and conservation: particle number, $S^z$ and $\mathbf S^2$ sectors, degeneracies predicted by group theory (Appendix B).

**Level 2 — sum rules and identities.** The spectral function obeys $\int A(\mathbf k,\omega)\,d\omega = 1$; the first moment gives the band energy plus Hartree–Fock terms; the optical conductivity obeys the f-sum rule (Chapter 4); conserving approximations satisfy Ward identities; Luttinger's theorem constrains the Fermi volume of a Fermi liquid. A violated sum rule locates a bug or an uncontrolled approximation quickly.

**Level 3 — other methods in overlapping regimes.** ED on 12–24 sites versus DMRG on the same cluster (identical to machine precision); DMRG on cylinders versus QMC at half filling where QMC is sign-free; DMFT versus CDMFT as the cluster grows; RPA versus FRG at weak coupling; RISB versus DMFT for the quasiparticle weight $Z$. Disagreement in the overlap regime must be explained before results outside it are believed.

**Level 4 — published benchmarks.** Some numbers are known to many digits and are standard tests: the Bethe-ansatz energy of the spin-1/2 Heisenberg chain, $e_\infty = 1/4 - \ln 2 \approx -0.4431472\,J$ per site; the square-lattice Heisenberg energy $-0.669437(5)J$ per site and staggered moment $0.3070(3)$ from QMC (Sandvik, 1997); the Hubbard-model benchmark tables of LeBlanc et al. (2015).

### 34.4.1 Derivation: the finite-size correction you should expect

Before extrapolating a number to $L\to\infty$ you must know the *form* of the finite-size correction. For one-dimensional critical systems conformal field theory gives the answer; we derive it here for free fermions, where every step is elementary, and then state the general result.

Take spinless fermions on a ring of $L$ sites, $H = -t\sum_j (c^\dagger_j c_{j+1} + {\rm h.c.})$, with periodic boundary conditions and $L = 4n+2$ so that the half-filled ground state is a closed shell. The momenta are

$$
k_m = \frac{2\pi m}{L},\qquad m = -\frac{L}{2}+1,\dots,\frac{L}{2},
$$

and the energies are $\varepsilon_k = -2t\cos k$. At half filling we occupy the $L/2$ momenta with $|k|<\pi/2$, i.e. $m = -n,\dots,n$ where $n = (L-2)/4$. The ground-state energy is

$$
E_0(L) = -2t\sum_{m=-n}^{n}\cos\frac{2\pi m}{L}.
$$

Use the identity for a symmetric cosine sum, $\sum_{m=-n}^{n}\cos(m\theta) = \sin\!\big((n+\tfrac12)\theta\big)/\sin(\theta/2)$, with $\theta = 2\pi/L$:

$$
\left(n+\tfrac12\right)\theta = \frac{L}{4}\cdot\frac{2\pi}{L} = \frac{\pi}{2},
\qquad
\sum_{m=-n}^{n}\cos\frac{2\pi m}{L} = \frac{\sin(\pi/2)}{\sin(\pi/L)} = \frac{1}{\sin(\pi/L)}.
$$

Hence, exactly,

$$
E_0(L) = -\frac{2t}{\sin(\pi/L)}.
\tag{34.2}
$$

Expand for large $L$ using $1/\sin x = 1/x + x/6 + O(x^3)$:

$$
\frac{E_0(L)}{L} = -\frac{2t}{L}\left(\frac{L}{\pi} + \frac{\pi}{6L} + O(L^{-3})\right)
= -\frac{2t}{\pi} - \frac{\pi t}{3L^2} + O(L^{-4}).
$$

The Fermi velocity is $v = d\varepsilon/dk\vert_{k_F=\pi/2} = 2t$, so the correction is $-\pi v/(6L^2)$. The general CFT result (Blöte, Cardy and Nightingale, 1986; Affleck, 1986) for a periodic chain with central charge $c$ is

$$
\frac{E_0(L)}{L} = e_\infty - \frac{\pi v c}{6L^2} + \dots,
\tag{34.3}
$$

and free fermions have $c=1$, consistent with what we found. The spin-1/2 Heisenberg chain is also a $c=1$ theory, with spin-wave velocity $v = \pi J/2$ (des Cloizeaux and Pearson, 1962), so

$$
\frac{E_0(L)}{L} \approx e_\infty - \frac{\pi^2 J}{12L^2},
\qquad \frac{\pi^2}{12} = 0.8225.
\tag{34.4}
$$

For the Heisenberg chain there is an additional, *marginally irrelevant* operator (the umklapp term) that produces corrections in powers of $1/\ln L$ (Affleck, Gepner, Schulz and Ziman, 1989). They are small for the energy but large for gaps, and they are the reason the lab finds that even a fit with an excellent $\chi^2$ can be biased. In 2D, spin-wave theory gives the analogous form $E_0/N = e_\infty + a/N^{3/2} + \dots$ for an ordered antiferromagnet; for a gapped phase corrections are exponentially small in $L/\xi$.

!!! warning "Common mistake"
    Fitting $E_0/L$ to a polynomial in $1/L$ for a periodic critical chain. The leading correction is $1/L^2$; a $1/L$ term would describe a boundary energy and should be absent for PBC. Fitting a wrong form with free coefficients still produces a "result" with a small statistical error bar — and it can be wrong by many error bars.

## 34.5 Error bars, finite-size scaling and extrapolation practice

Every reported number needs an uncertainty that the reader can trust. Uncertainties come in two kinds: statistical (from sampling) and systematic (from finite size, truncation, discretisation, model choice). Both must be estimated; they are reported separately when possible.

### 34.5.1 Statistical errors of correlated samples

A Markov-chain Monte Carlo run produces a time series $x_1,\dots,x_N$ of an estimator (energy, double occupancy, ...) with mean $\bar x = N^{-1}\sum_t x_t$. If the samples were independent, ${\rm Var}(\bar x) = \sigma^2/N$ with $\sigma^2 = {\rm Var}(x_t)$. They are not. Define the normalised autocorrelation function

$$
\rho(\tau) = \frac{\langle x_t x_{t+\tau}\rangle - \langle x\rangle^2}{\sigma^2},\qquad \rho(0)=1 .
$$

Then

$$
\begin{aligned}
{\rm Var}(\bar x) &= \frac{1}{N^2}\sum_{t,s=1}^{N}{\rm Cov}(x_t,x_s)
= \frac{\sigma^2}{N^2}\sum_{t,s}\rho(\vert t-s\vert) \\
&= \frac{\sigma^2}{N^2}\Big[N + 2\sum_{\tau=1}^{N-1}(N-\tau)\rho(\tau)\Big]
= \frac{\sigma^2}{N}\Big[1 + 2\sum_{\tau=1}^{N-1}\Big(1-\frac{\tau}{N}\Big)\rho(\tau)\Big].
\end{aligned}
$$

For $N$ much larger than the correlation time the factor $(1-\tau/N)\to 1$ and

$$
{\rm Var}(\bar x) \simeq \frac{\sigma^2}{N}\,2\tau_{\rm int},\qquad
\tau_{\rm int} \equiv \frac12 + \sum_{\tau=1}^{\infty}\rho(\tau).
\tag{34.5}
$$

The *effective* number of independent samples is $N/(2\tau_{\rm int})$. Quoting $\sigma/\sqrt N$ underestimates the error by $\sqrt{2\tau_{\rm int}}$, which is often a factor of 3–30 in QMC.

**Example: AR(1) process.** For $x_t = \phi x_{t-1} + \epsilon_t$ with independent noise, multiplying by $x_{t-\tau}$ and averaging gives $\rho(\tau) = \phi\,\rho(\tau-1)$, hence $\rho(\tau)=\phi^{\vert\tau\vert}$, and

$$
\tau_{\rm int} = \frac12 + \sum_{\tau\ge1}\phi^\tau = \frac12 + \frac{\phi}{1-\phi} = \frac{1+\phi}{2(1-\phi)}.
\tag{34.6}
$$

For $\phi = 0.9$, $\tau_{\rm int} = 9.5$: the naive error is too small by $\sqrt{19}\approx 4.4$.

**Binning (blocking).** Group the series into $N_B = N/B$ blocks of length $B$ and compute block means $y_b$. If $B \gg \tau_{\rm int}$, the block means are nearly independent, so the naive error of the block means, $s_B = {\rm std}(y_b)/\sqrt{N_B}$, converges to the true error. Repeating with $B = 1, 2, 4, \dots$ (Flyvbjerg and Petersen, 1989) gives a curve $s_B$ that rises and saturates; the plateau is the error, and by Eq. (34.5)

$$
\tau_{\rm int} = \frac12\left(\frac{s_{\rm plateau}}{s_1}\right)^2.
\tag{34.7}
$$

If the curve never saturates, the run is too short to quote an error — a result in itself. The error of the error estimate with $N_B$ blocks is about $s_B/\sqrt{2(N_B-1)}$, so the last few binning levels are noisy; keep at least ~50–100 blocks.

### 34.5.2 Derived quantities: jackknife and bootstrap

Many quantities are nonlinear functions of means: a Binder ratio $\langle m^4\rangle/\langle m^2\rangle^2$, a susceptibility from $\langle m^2\rangle - \langle m\rangle^2$, a fit parameter. Naive error propagation fails when the function is strongly nonlinear or the inputs are correlated with each other. Two resampling methods work generally.

**Jackknife.** With $n$ (binned, independent) blocks, compute the estimator $\hat f_{(i)}$ on the data with block $i$ removed. Then

$$
\sigma_{\rm JK}^2 = \frac{n-1}{n}\sum_{i=1}^{n}\big(\hat f_{(i)} - \bar f_{(\cdot)}\big)^2,\qquad
\hat f_{\rm JK} = \hat f - (n-1)\big(\bar f_{(\cdot)} - \hat f\big),
\tag{34.8}
$$

where $\bar f_{(\cdot)}$ is the mean of the $\hat f_{(i)}$. The second formula removes the $O(1/n)$ bias of a nonlinear estimator (Problem 34.6). The prefactor $(n-1)/n$ is large because leave-one-out samples are highly correlated with each other.

**Bootstrap.** Draw $n$ blocks with replacement many times, recompute the estimator on each resample, and take the standard deviation (or the 16–84 percentile interval) of the bootstrap distribution (Efron and Tibshirani's book). For fits to data with known Gaussian errors $\sigma_i$, the *parametric* bootstrap replaces each $y_i$ by $y_i + \sigma_i\xi_i$, $\xi_i\sim\mathcal N(0,1)$, and refits.

### 34.5.3 Fits with covariance

Fitting $y_i \approx \sum_k p_k f_k(x_i)$ with independent errors $\sigma_i$ minimises

$$
\chi^2(\mathbf p) = \sum_i \frac{\big(y_i - \sum_k p_k f_k(x_i)\big)^2}{\sigma_i^2} = (\mathbf y - X\mathbf p)^T W(\mathbf y - X\mathbf p),
$$

with design matrix $X_{ik} = f_k(x_i)$ and $W = {\rm diag}(\sigma_i^{-2})$. Setting $\partial\chi^2/\partial\mathbf p = 0$:

$$
-2X^T W(\mathbf y - X\mathbf p) = 0 \;\Rightarrow\; \hat{\mathbf p} = (X^T W X)^{-1}X^T W\mathbf y .
$$

The estimator is linear in $\mathbf y$, $\hat{\mathbf p} = M\mathbf y$ with $M = (X^TWX)^{-1}X^TW$, so its covariance is

$$
{\rm Cov}(\hat{\mathbf p}) = M\,{\rm Cov}(\mathbf y)\,M^T = M W^{-1} M^T = (X^TWX)^{-1}X^TW W^{-1} W X (X^TWX)^{-1} = (X^TWX)^{-1}.
\tag{34.9}
$$

If the model is correct, $\chi^2_{\min}$ follows a $\chi^2$ distribution with ${\rm dof} = N_{\rm data} - N_{\rm par}$ degrees of freedom, so $\chi^2/{\rm dof}\approx 1\pm\sqrt{2/{\rm dof}}$. A value much larger than one says the model is wrong *or* the errors are underestimated; a value much smaller says the errors are overestimated or the data are correlated. A value near one does **not** prove the model is right — the lab exhibits a fit with $\chi^2/{\rm dof} \approx 0.99$ whose quoted error bar misses the exact answer most of the time. When data points are correlated with each other (e.g. $G(\tau)$ at many $\tau$ from the same QMC run), replace $W^{-1}$ by the full covariance matrix.

**Extrapolation amplifies errors.** The intercept $p_0$ at $x=0$ lies outside the data range, so its error exceeds the errors of the data. For a two-point linear fit at $x_1, x_2$ with equal errors $\sigma$,

$$
\sigma_{p_0} = \sigma\,\frac{\sqrt{x_1^2 + x_2^2}}{\vert x_2 - x_1\vert},
\tag{34.10}
$$

which is $3.3\sigma$ for $x = 1/L^2$ with $L = 16, 20$ (Problem 34.3).

### 34.5.4 Systematic errors: what to scan and how to report

Each method has its own control parameters that must be pushed to the limit and extrapolated or shown to be converged:

| Method | Control parameters | Typical extrapolation |
|---|---|---|
| ED / Lanczos | cluster size and shape, boundary conditions, Lanczos convergence | finite-size scaling with the form appropriate to the phase; twist averaging for metals |
| DMRG | bond dimension $\chi$ (truncation error $\varepsilon$), cylinder width and length | energies linear in $\varepsilon$; observables against $\varepsilon$ or $1/\chi$; widths $W\to\infty$ only qualitatively |
| DQMC / AFQMC | Trotter step $\Delta\tau$, temperature, sign, constraint (AFQMC) | $\Delta\tau^2$; release-constraint checks |
| DMFT / CDMFT | bath size (ED solver), QMC noise, cluster size $N_c$ | $1/N_c$ for CDMFT/DCA observables (form depends on scheme) |
| cRPA / downfolding | energy window, disentanglement, $k$-mesh, number of bands | convergence tables; spread over reasonable windows reported as uncertainty |
| Analytic continuation | default model, $\alpha$, noise | compare MaxEnt, Padé, stochastic methods; report only robust features |
| RPA / FRG | momentum and frequency resolution, truncation of the vertex | patch/form-factor convergence; compare truncations |

Good practice for finite-size extrapolation:

1. **Know the form** from theory (Section 34.4.1; spin-wave theory; exponential for gapped phases).
2. **Use only sizes in the scaling regime**: drop the smallest systems systematically and watch the result (a *fit-window scan*).
3. **Vary the number of correction terms**; results that change by more than their error bars under such variations are not converged.
4. **Report the spread** over acceptable fits as a systematic uncertainty, separately from the statistical one. Information criteria (AIC) or Bayesian model averaging formalise this, but a transparent table of fits is often more convincing.
5. **Test your error bars by coverage**: on a problem with a known answer and synthetic noise, check that 1σ intervals contain the true value ~68% of the time. The lab does this.
6. **Plot the raw data** with the fits; give all raw numbers in the supplement or a data repository.

## 34.6 Reproducibility: version control, data and open code

A computational result is reproducible if a competent stranger, with your paper and your repository, can regenerate every figure. In practice this needs:

- **Version control** of all code and inputs (git). Tag the commit used for the paper (`git tag paper-v1`), and record the commit hash in the output files of every production run.
- **Pinned environments**: the exact versions of compilers, Python packages, DFT codes, Wannier90, and pseudopotentials. For Python, a `requirements.txt` or environment file with versions; for HPC codes, the build script and module list.
- **Inputs and provenance for ab initio steps**: DFT inputs (structure, functional, $k$-mesh, cut-offs, pseudopotentials), Wannier90 `.win` files with projections and windows, cRPA settings. A downfolded model is only as reproducible as these.
- **Data**: raw outputs (or, if too large, the processed arrays used for figures) in an archive with a persistent identifier — e.g. a Zenodo deposit linked from the paper — following the FAIR principles (findable, accessible, interoperable, reusable; Wilkinson et al., 2016).
- **One script per figure**: `make_fig2.py` reads processed data and writes `fig2.pdf`. Figures are never edited by hand.
- **Fixed random seeds** and documented stochastic procedures (Monte Carlo, ML training).
- **A licence** (e.g. MIT or BSD for code, CC-BY for data) so others may reuse it.

A minimal layout:

```text
project/
  README.md            # what, how to reproduce each figure, versions
  env/                 # environment files, build scripts
  inputs/              # DFT, Wannier90, cRPA, model parameter files
  src/                 # analysis and solver code (tested)
  runs/                # job scripts; outputs referenced by commit hash
  data/processed/      # small arrays used by figures (archived on Zenodo)
  figures/make_figN.py
  paper/               # LaTeX source, bibliography, response letters
```

!!! tip "The one-day test"
    Before submitting, clone your repository on a clean machine and regenerate the main figures from the processed data. If that takes more than a day or requires knowledge that is not written down, fix it now; a referee or a future student will ask.

## 34.7 Writing a correlated-electron paper

### 34.7.1 Choosing the journal

Match the result to the journal, not the other way round. The descriptions below are general; always read the current author guidelines, which change.

- **Physical Review B** — complete, technically detailed studies; no strict length limit. The right home for most method papers, careful model studies and materials calculations. A strong PRB is worth more than a weak letter.
- **Physical Review Letters** — short papers (the limit has long been about 3750 words; check the current rule) whose result is of broad interest beyond the subfield. The test: can you state in two sentences why a magnetism or superconductivity researcher outside kagome physics should read it? Details go to a Supplemental Material, often followed by a long PRB.
- **npj Quantum Materials** — open-access Nature-portfolio journal for quantum materials; suits materials-specific theory with a clear link to experiment.
- **Nature Communications** — broad, multidisciplinary readership; expects significance beyond the subfield, a self-contained narrative, and a Methods section; theory–experiment collaborations are common.

### 34.7.2 Structure

- **Title**: the result, not the topic ("Loop-current order is preempted by bond order in a realistic model of CsV3Sb5", not "Correlation effects in CsV3Sb5").
- **Abstract** (5–7 sentences): context; the gap; what you did; the main result with a number; the consequence; the link to experiment.
- **Introduction**: from the broad question to the precise one, ending with a paragraph that states the results.
- **Model and method**: enough for reproduction (or a Methods section); parameters with their origin (cRPA, fits, literature); controls (system sizes, bond dimension, $k$-mesh).
- **Results**: one message per figure, figures ordered as an argument.
- **Discussion**: comparison with experiment and earlier theory, limitations, predictions.
- **Data and code availability**: the Zenodo record and the repository.

Figures carry the paper. Figure 1 should show the system and the main result at a glance. Use the same colour for the same quantity across all figures, show error bars or state that they are smaller than the symbols, and plot the raw finite-size data next to any extrapolation.

### 34.7.3 The cover letter

The editor decides from the cover letter and abstract whether to send the paper to referees. Keep it to one page: what question, what result, why it matters for the journal's readership, how it relates to the two or three most relevant recent papers (cited correctly), and suggested referees without conflicts of interest. A skeleton:

```text
Dear Editor,

We submit "<title>" for consideration in <journal>.
<One sentence: the open question and why it is important now.>
<Two sentences: what we did, with the decisive ingredient (method or data).>
<One or two sentences: the main result, quantitatively.>
<One sentence: why this matters beyond the immediate subfield / the
 testable prediction.>
<One sentence: relation to recent work, e.g. "Unlike Ref. X, which ...,
 we ...".>
The manuscript has not been submitted elsewhere. All data and code are
available at <repository/archive>.

Sincerely, ...
```

### 34.7.4 Responding to referees

Reply point by point: quote each comment, answer it, and say exactly what changed in the manuscript (with page or equation numbers, and changes highlighted). Be courteous and specific. When you disagree, give evidence (an additional calculation, a reference, a limiting case) rather than assertion. When a referee asks for something unreasonable, do the closest reasonable thing and explain. Common requests in our field, which you should anticipate *before* submission: finite-size or truncation convergence; sensitivity to $U$, $J$ and the double counting; a comparison with a second method; justification of analytic continuation; and a clearer statement of what is new relative to recent work.

!!! warning "Common mistake"
    Arguing that a referee misunderstood. If a careful referee misunderstood, other readers will too; rewrite the passage and say so in the reply.

## 34.8 Collaboration with experiment

Theory–experiment collaborations are where many of the best correlated-electron papers come from, and where avoidable misunderstandings happen. Agree early on:

1. **The observable.** Compute what is measured: ARPES measures a matrix-element-weighted $A(\mathbf k,\omega)f(\omega)$ at a photon-energy-dependent $k_z$, convolved with resolution; STM measures the local density of states at the tip position (and QPI its Fourier transform); optics measures $\sigma(\omega)$, whose ratio of measured to band-theory Drude weight is a standard correlation measure (Qazilbash et al., 2009); neutrons measure $S(\mathbf q,\omega)$ with the magnetic form factor; Raman selects symmetry channels (Appendix B).
2. **Energy and momentum scales and conventions**: units, Brillouin-zone labels, sign of binding energy, which unit cell (2×2 or 1×1) is used for labels.
3. **What counts as agreement.** Decide in advance which features must match (ordering vector, symmetry, ratio of scales) and which are not expected to match quantitatively (absolute $T_c$ in mean-field theory).
4. **Data sharing and authorship.** Who provides which data in which format; who writes which sections; authorship and order discussed openly at the start.
5. **Timelines.** Experimental beamtime and sample growth have their own schedules; theory should be ready with predictions before, not after, the measurement when possible.

A useful mindset: the best theory contribution to an experimental paper is a prediction or a discriminating calculation (which of two scenarios the data support), not a fit with free parameters.

## 34.9 Worked examples

**Worked example 1 — Choosing between three project ideas.** Score each 1–5 on the four criteria of Section 34.3 (a judgement exercise; the numbers illustrate the method):

| Idea | Sharp | Checkable | Advantage | Scope | Sum |
|---|---|---|---|---|---|
| "Correlation effects in kagome metals" | 1 | 2 | 3 | 1 | 7 |
| RPA instability of a cRPA Wannier model of CsTi3Bi5 vs CsV3Sb5 | 4 | 4 | 4 | 4 | 16 |
| Neural-network ground state of the 2D kagome Hubbard model | 4 | 3 | 2 | 2 | 11 |

The second idea is sharp (which instability, at which $V/U$), checkable (U = 0 Lindhard function, comparison with ARPES Fermi surfaces), uses a downfolding-plus-RPA skill combination, and fits in months.

**Worked example 2 — Reading a $\chi^2$.** A fit of 8 points with 3 parameters gives $\chi^2 = 26$. Then $\chi^2/{\rm dof} = 26/5 = 5.2$, while for a correct model $\chi^2/{\rm dof} = 1\pm\sqrt{2/5} = 1\pm0.63$. The excess is about $6.6$ standard deviations: either the form is wrong (add a term, or drop the smallest sizes) or the error bars are underestimated (redo the binning).

## Lab 34 — A finite-size extrapolation and error-analysis toolkit

Run from the repository root:

```bash
python3 code/labs/ch34_research_frontiers.py
```

The script (about 20–30 s on one core) defines a small toolkit you can copy into your own projects — `polyfit_cov` (weighted least squares with the covariance of Eq. (34.9)), `window_scan` (fits over windows $L\ge L_{\min}$ and orders), `parametric_bootstrap`, `jackknife` (Eq. 34.8), `binning_analysis` and `tau_int_from_binning` (Eqs. 34.5–34.7) — and applies it to the spin-1/2 Heisenberg ring.

**A. Benchmark the builder.** A vectorised $S^z=0$ Hamiltonian builder is checked against `scslib.fock.heisenberg_hamiltonian` (agreement to $10^{-9}$ for $L=6, 10$; e.g. $E_0(10) = -4.515446354492$) and against the exact $E_0(4) = -2J$.

**B. ED data.** Ground-state energies for $L = 8,\dots,22$ (Hilbert-space dimension up to 705 432) and the triplet gaps from the $S^z=1$ sector:

| $L$ | 8 | 12 | 16 | 20 | 22 |
|---|---|---|---|---|---|
| $E_0/(JL)$ | −0.4563866761 | −0.4489492431 | −0.4463935225 | −0.4452193265 | −0.4448582114 |
| $L\Delta/J$ | 4.1814 | 4.2702 | 4.3230 | 4.3589 | 4.3730 |

**C. Extrapolation with a fit-window scan.** Fits of $E_0/L = e_\infty + a/L^2 (+ b/L^4)$ for $L_{\min} = 8,\dots,16$ give $e_\infty$ between $-0.44307804$ (linear, $L\ge8$, off by $6.9\times10^{-5}$) and $-0.44314611$ (quadratic, $L\ge16$, off by $1.1\times10^{-6}$). The median over all fits is $-0.44313898\pm3.4\times10^{-5}$ (half spread), consistent with the Bethe value $-0.44314718$. The linear $L\ge16$ fit gives $a = -0.8344$ and, from Eq. (34.3) with $v=\pi/2$, a central charge $c = 1.015$ (CFT: 1; the small excess comes from the logarithmic corrections).

![Left: ED energies per site of the periodic Heisenberg chain versus 1/L² with linear and quadratic fits for two fit windows, and the Bethe-ansatz limit. Right: deviation of the extrapolated value from the Bethe-ansatz value for each fit window and order, with the systematic band.](../figures/ch34/extrapolation.png)

**D. Are the error bars honest?** Gaussian noise $\sigma$ is added to the exact energies (mimicking QMC), the fit is repeated 200 times, and the fraction of 1σ and 2σ intervals that contain the exact value (the *coverage*) is measured:

| noise $\sigma$ | order | 1σ coverage | 2σ coverage | $\langle\chi^2/{\rm dof}\rangle$ |
|---|---|---|---|---|
| $10^{-4}$ | 1 | 0.45 | 0.81 | 1.14 |
| $10^{-4}$ | 2 | 0.72 | 0.96 | 0.98 |
| $10^{-6}$ | 1 | 0.00 | 0.00 | 679.7 |
| $10^{-6}$ | 2 | 0.07 | 0.34 | 0.99 |

With large noise the quadratic fit is honest (coverage near 0.68/0.95). With tiny noise the linear fit is flagged by $\chi^2/{\rm dof}\approx 680$, but the quadratic fit has a perfect $\chi^2/{\rm dof}\approx0.99$ *and* error bars that miss the truth 93% of the time: the logarithmic corrections are hidden in a good $\chi^2$. This is the strongest argument for fit-window scans and for knowing the theoretical form. For one data set the parametric bootstrap gives a standard deviation of $1.19\times10^{-4}$, equal to the covariance error $1.21\times10^{-4}$, as expected for a linear fit.

**E. Binning.** An AR(1) series with $\phi = 0.9$ and $2^{21}$ samples has naive error $1.58\times10^{-3}$ and binning plateau $7.15\times10^{-3}$, giving $\tau_{\rm int} = 10.2$ against the exact $9.5$ of Eq. (34.6); a jackknife on 2048-sample blocks gives $6.7\times10^{-3}$, consistent with the plateau.

**F. A warning from the gap.** Fitting $\Delta(L) = d_0 + d_1/L + d_2/L^2$ gives $d_0 = +0.0036\pm0.0002$, "excluding" the exact $\Delta_\infty = 0$ by 15 standard errors, and $L\Delta(22) = 4.373$ is still far from the CFT limit $\pi^2/2 = 4.935$: logarithmic corrections make naive gap extrapolations unreliable.

![Left: binning analysis of an AR(1) series; the ratio of binned to naive error saturates at the square root of twice the integrated autocorrelation time. Centre: parametric-bootstrap distribution of the extrapolated energy. Right: L times the triplet gap drifting slowly towards pi squared over two.](../figures/ch34/errors.png)

**Try this.**

1. Replace the Heisenberg chain by the XX chain ($J_z = 0$, free fermions after Jordan–Wigner) and verify Eq. (34.2) exactly, then check that the log corrections and the coverage problem of section D disappear.
2. Add a term $1/(L^2\ln^3 L)$ (the form of the leading log correction) to the fit basis and repeat the coverage test with $\sigma = 10^{-6}$.
3. Use `binning_analysis` on the energy time series of the Monte Carlo lab of [Chapter 11](ch11-quantum-monte-carlo.md) and quote $\tau_{\rm int}$ for two temperatures.

## Quiz

**Q1 (single answer).** For the ground-state energy per site of a *periodic* critical chain described by a conformal field theory, the leading finite-size correction scales as

- **A.** $1/L$
- **B.** $1/L^2$
- **C.** $e^{-L/\xi}$
- **D.** $1/L^{3/2}$

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Eq. (34.3): $E_0/L = e_\infty - \pi v c/(6L^2)$; we derived it exactly for free fermions in Eq. (34.2).
    2. A $1/L$ term would be a boundary energy; a ring has no boundary, so A is false.
    3. C describes gapped phases with correlation length $\xi$, not critical ones.
    4. D is the spin-wave form $N^{-3/2}$ for an ordered 2D antiferromagnet with $N$ sites, not a 1D critical chain.

**Q2 (multiple answers).** Which statements about autocorrelated Monte Carlo data are true?

- **A.** The naive error $\sigma/\sqrt N$ underestimates the true error by a factor $\sqrt{2\tau_{\rm int}}$.
- **B.** The plateau of a binning analysis is an estimate of the true error of the mean.
- **C.** If the binning curve never saturates, the run is too short to quote a reliable error.
- **D.** $\tau_{\rm int}$ depends only on the Hamiltonian, not on the Monte Carlo update scheme.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A follows from Eq. (34.5): ${\rm Var}(\bar x) = (\sigma^2/N)\,2\tau_{\rm int}$.
    2. B: for block length $B\gg\tau_{\rm int}$ block means are nearly independent, so their naive error is the true error.
    3. C: no plateau means $B$ never exceeded $\tau_{\rm int}$ with enough blocks left.
    4. D is false: $\tau_{\rm int}$ is a property of the Markov chain; cluster updates or global moves change it drastically for the same Hamiltonian.

**Q3 (single answer).** A finite-size extrapolation gives $\chi^2/{\rm dof} = 0.99$. What can you conclude?

- **A.** The fitting form is correct.
- **B.** The quoted error bar of the extrapolated value is reliable.
- **C.** Neither A nor B is guaranteed; the data are merely consistent with the form at the noise level.
- **D.** The extrapolated value is unbiased.

??? success "Answer and line-by-line reasoning"
    **C.**

    1. $\chi^2$ tests consistency of the form with the data in the fitted range, not outside it.
    2. In Lab 34 section D the quadratic fit with $\sigma=10^{-6}$ has $\langle\chi^2/{\rm dof}\rangle = 0.99$ but 1σ coverage of only 0.07: the logarithmic corrections bias the intercept without spoiling the fit.
    3. Hence A, B and D are not implied.

**Q4 (multiple answers).** Which are appropriate correctness tests for a new DMFT code?

- **A.** At $U=0$ it reproduces the non-interacting local Green's function.
- **B.** In the atomic limit it reproduces Hubbard bands at $\pm U/2$ (half filling).
- **C.** The local spectral function integrates to one.
- **D.** It reproduces the experimental $T_c$ of a chosen material.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A, B and C are exact limits or sum rules (Level 1–2 checks of Section 34.4); a correct code must pass them.
    2. D is not a correctness test: DMFT is an approximation and the material model has uncertain parameters, so disagreement with experiment does not locate a bug, and agreement does not prove there is none.

**Q5 (single answer).** You completed a careful 25-page comparison of RPA, FRG and DMFT for the kagome Hubbard model at van Hove filling. All three agree with the established picture; there is no new phenomenon. The most suitable journal is

- **A.** Phys. Rev. Lett.
- **B.** Phys. Rev. B
- **C.** Nature Communications
- **D.** No journal; it is not publishable.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. PRL and Nature Communications require a result of broad interest beyond the subfield; a confirmation does not meet that bar.
    2. Careful benchmarks are valuable and are routinely published in PRB, which has no length limit and values technical completeness. D is wrong.

**Q6 (multiple answers).** Which statements about the AV3Sb5 kagome metals agree with Section 34.2.1?

- **A.** The 2×2 charge order involves all three M wave vectors.
- **B.** Time-reversal-symmetry breaking at the charge order is universally established.
- **C.** Loop-current (imaginary bond) orders and real bond orders transform under different irreducible representations.
- **D.** Van Hove singularities from the vanadium kagome net lie close to the Fermi level at M.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: a 2×2 in-plane reconstruction of the hexagonal cell requires all three M vectors (3Q).
    2. B is false: some experiments report TRS breaking, others do not; it is contested.
    3. C: Appendix B shows that $\Gamma$-point bond densities give $A_1\oplus B\oplus E_1\oplus E_2$ while bond currents give $A_2\oplus B'\oplus E_1\oplus E_2$, with different characters; also currents are odd under time reversal.
    4. D: this is the van Hove scenario of Chapters 17 and 29.

**Q7 (multiple answers).** Which practices make a computational paper reproducible?

- **A.** Tagging the code commit used for the paper.
- **B.** Correcting an outlier point in the final figure by hand in a drawing program.
- **C.** Archiving the processed data with a persistent identifier.
- **D.** Fixing and recording random seeds.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A, C and D are the practices of Section 34.6.
    2. B breaks the chain from data to figure and is a form of data manipulation; figures must be generated by scripts from archived data.

**Q8 (single answer).** You extrapolate linearly in $x = 1/L^2$ using only $L = 16$ and $20$, each with error $\sigma$. The error of the intercept is about

- **A.** $\sigma$
- **B.** $1.4\sigma$
- **C.** $3.3\sigma$
- **D.** $10\sigma$

??? success "Answer and line-by-line reasoning"
    **C.**

    1. Eq. (34.10): $\sigma_{p_0} = \sigma\sqrt{x_1^2+x_2^2}/\vert x_2-x_1\vert$.
    2. $x_1 = 1/256$, $x_2 = 1/400$; the ratio is 3.30 (Problem 34.3).

**Q9 (single answer).** A referee writes: "The value $U = 3$ eV appears arbitrary." The best response is to

- **A.** argue that the conclusions are qualitative and do not depend on $U$;
- **B.** add calculations across the range of $U$ supported by cRPA (or the literature), show which conclusions are robust, and state where they change;
- **C.** delete the discussion of $U$;
- **D.** cite another paper that used the same value.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The referee's concern is sensitivity; only evidence addresses it.
    2. A is an assertion without evidence; C hides the issue; D defends by precedent, which does not address sensitivity.

**Q10 (multiple answers).** An ML surrogate predicts cRPA $U$ and $J$ for kagome compounds. What is needed for a convincing paper?

- **A.** Validation on compounds not used in training (held-out test set).
- **B.** Predicted uncertainties whose empirical coverage matches the nominal level.
- **C.** Low training error only.
- **D.** Comparison with a simple baseline (e.g. linear regression on a few descriptors).

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A tests generalisation, which is the purpose of a surrogate.
    2. B makes the predictions usable in a downstream DFT+DMFT workflow (Section 34.5.4, item 5).
    3. C says nothing about generalisation; a flexible model can memorise the training set.
    4. D shows the complex model is needed at all; referees will ask.

## Practice problems

### Problem 34.1 — Finite-size energy of free fermions and of the Heisenberg chain  (difficulty: ★★☆)

(a) Derive Eq. (34.2) for spinless fermions on a ring with $L=4n+2$ at half filling. (b) Expand to $O(L^{-2})$ and identify $v$ and $c$. (c) Using Eq. (34.4), predict the coefficient $a$ of $1/L^2$ for the Heisenberg chain and compare with the lab's fitted values.

??? success "Solution (line by line)"
    **Step 1.** Momenta $k_m = 2\pi m/L$; occupied: $\vert k\vert<\pi/2$, i.e. $\vert m\vert < L/4$. With $L = 4n+2$, $L/4 = n + 1/2$, so $m = -n,\dots,n$: exactly $2n+1 = L/2$ states, a closed shell.

    **Step 2.** $E_0 = -2t\sum_{m=-n}^{n}\cos(m\theta)$, $\theta = 2\pi/L$. Write $\sum_{m=-n}^n e^{im\theta} = e^{-in\theta}(e^{i(2n+1)\theta}-1)/(e^{i\theta}-1) = \sin((n+\frac12)\theta)/\sin(\theta/2)$ (multiply numerator and denominator by $e^{-i\theta/2}$, and use that the sum is real).

    **Step 3.** $(n+\frac12)\theta = (L/4)(2\pi/L) = \pi/2$ and $\theta/2 = \pi/L$, so

    $$
    E_0(L) = -\frac{2t}{\sin(\pi/L)}.
    $$

    **Step 4.** $1/\sin x = 1/x + x/6 + 7x^3/360 + \dots$ with $x=\pi/L$:

    $$
    \frac{E_0}{L} = -\frac{2t}{\pi} - \frac{\pi t}{3L^2} + O(L^{-4}).
    $$

    **Step 5.** Compare with Eq. (34.3): $\pi v c/6 = \pi t/3$. The Fermi velocity is $v = 2t\sin(\pi/2) = 2t$, so $c = 1$.

    **Step 6.** For the Heisenberg chain $v=\pi J/2$, $c=1$:

    $$
    \boxed{a = -\frac{\pi^2}{12}J = -0.8225\,J}
    $$

    The lab's quadratic fits give $a = -0.826$ to $-0.827$, and the linear fit for $L\ge16$ gives $-0.834$. Sanity check: the sign is negative (finite rings are *below* $e_\infty$, as the lab asserts) and the small excess in magnitude is the logarithmic correction.

### Problem 34.2 — Autocorrelation time and run length  (difficulty: ★★☆)

An estimator follows an AR(1) process with $\phi = 0.95$ and single-sample standard deviation $\sigma = 0.1$. (a) Derive $\rho(\tau)$ and $\tau_{\rm int}$. (b) How many samples are needed for an error of the mean of $10^{-3}$? (c) How many for independent samples?

??? success "Solution (line by line)"
    **Step 1.** Stationarity: $\langle x\rangle = 0$, ${\rm Var}(x) = \sigma^2$. Multiply $x_t = \phi x_{t-1}+\epsilon_t$ by $x_{t-\tau}$ ($\tau\ge1$) and average; $\epsilon_t$ is independent of the past: $\langle x_t x_{t-\tau}\rangle = \phi\langle x_{t-1}x_{t-\tau}\rangle$.

    **Step 2.** Dividing by $\sigma^2$: $\rho(\tau) = \phi\rho(\tau-1) \Rightarrow \rho(\tau) = \phi^\tau$.

    **Step 3.** $\tau_{\rm int} = \frac12 + \sum_{\tau\ge1}\phi^\tau = \frac12 + \frac{\phi}{1-\phi} = \frac{1+\phi}{2(1-\phi)} = \frac{1.95}{0.1} = 19.5$.

    **Step 4.** From Eq. (34.5), $\epsilon^2 = 2\tau_{\rm int}\sigma^2/N$:

    $$
    N = \frac{2\tau_{\rm int}\sigma^2}{\epsilon^2} = \frac{39\times 0.01}{10^{-6}} = \boxed{3.9\times10^5}.
    $$

    **Step 5.** Independent samples: $N = \sigma^2/\epsilon^2 = 10^4$. Sanity check: the ratio is $2\tau_{\rm int}=39$, as it must be.

### Problem 34.3 — Error amplification in extrapolation  (difficulty: ★☆☆)

Derive Eq. (34.10) for a straight-line fit through two points $(x_1,y_1)$, $(x_2,y_2)$ with independent errors $\sigma$, and evaluate it for $x = 1/L^2$, $L = 16, 20$.

??? success "Solution (line by line)"
    **Step 1.** The line through two points has intercept $p_0 = (x_2y_1 - x_1y_2)/(x_2-x_1)$ (check: at $x=x_1$, $p_0 + p_1x_1 = y_1$ with $p_1 = (y_2-y_1)/(x_2-x_1)$).

    **Step 2.** Linear error propagation with independent $y_i$:

    $$
    \sigma_{p_0}^2 = \left(\frac{x_2}{x_2-x_1}\right)^2\sigma^2 + \left(\frac{x_1}{x_2-x_1}\right)^2\sigma^2
    \;\Rightarrow\;
    \sigma_{p_0} = \sigma\frac{\sqrt{x_1^2+x_2^2}}{\vert x_2-x_1\vert}.
    $$

    **Step 3.** $x_1 = 1/256 = 3.906\times10^{-3}$, $x_2 = 1/400 = 2.5\times10^{-3}$; $\sqrt{x_1^2+x_2^2} = 4.638\times10^{-3}$; $\vert x_2-x_1\vert = 1.406\times10^{-3}$.

    $$
    \boxed{\sigma_{p_0} = 3.30\,\sigma}
    $$

    Sanity check: if $x_1, x_2 \to 0$ with fixed ratio the factor stays the same — it depends only on how far the intercept lies outside the data relative to their spread.

### Problem 34.4 — The two-site Hubbard benchmark  (difficulty: ★★☆)

For $H = -t\sum_\sigma(c^\dagger_{1\sigma}c_{2\sigma}+{\rm h.c.}) + U\sum_i n_{i\uparrow}n_{i\downarrow}$ with two electrons in the $S=0$ sector, derive Eq. (34.1) and its large-$U$ limit.

??? success "Solution (line by line)"
    **Step 1.** Singlet basis: $\vert S\rangle = \frac{1}{\sqrt2}(c^\dagger_{1\uparrow}c^\dagger_{2\downarrow} - c^\dagger_{1\downarrow}c^\dagger_{2\uparrow})\vert0\rangle$, $\vert D_i\rangle = c^\dagger_{i\uparrow}c^\dagger_{i\downarrow}\vert0\rangle$.

    **Step 2.** Act with the hopping $T$ on $\vert D_2\rangle$: $c^\dagger_{1\uparrow}c_{2\uparrow}\vert D_2\rangle = c^\dagger_{1\uparrow}c^\dagger_{2\downarrow}\vert0\rangle$ and $c^\dagger_{1\downarrow}c_{2\downarrow}\vert D_2\rangle = -c^\dagger_{1\downarrow}c^\dagger_{2\uparrow}\vert0\rangle$ (one anticommutation past $c^\dagger_{2\uparrow}$). Hence $T\vert D_2\rangle = -\sqrt2\,t\vert S\rangle$; the same algebra gives $T\vert D_1\rangle = -\sqrt2\,t\vert S\rangle$.

    **Step 3.** The odd combination $(\vert D_1\rangle - \vert D_2\rangle)/\sqrt2$ decouples (energy $U$). The even one, $\vert I\rangle = (\vert D_1\rangle + \vert D_2\rangle)/\sqrt2$, has $\langle S\vert T\vert I\rangle = -2t$ and $\langle I\vert H\vert I\rangle = U$, $\langle S\vert H\vert S\rangle = 0$.

    **Step 4.** Diagonalise $\begin{pmatrix}0 & -2t\\ -2t & U\end{pmatrix}$:

    $$
    \boxed{E_0 = \frac U2 - \sqrt{\frac{U^2}{4}+4t^2}}
    $$

    **Step 5.** For $U\gg t$: $\sqrt{U^2/4+4t^2} = \frac U2\big(1 + 8t^2/U^2 + \dots\big)$, so $E_0 \approx -4t^2/U$: the singlet energy $-J$ of the effective bond Hamiltonian $J(\mathbf S_1\cdot\mathbf S_2 - \frac14)$ with $J = 4t^2/U$ (Chapter 7). Sanity check: $U=0$ gives $E_0 = -2t$, two electrons in the bonding orbital at $-t$ each.

### Problem 34.5 — Is this metal Planckian?  (difficulty: ★★☆)

For a single isotropic band with carrier density $n = 10^{28}\,{\rm m^{-3}}$ and mass $m^* = m_e$, compute the resistivity slope $d\rho/dT$ if $1/\tau = k_BT/\hbar$, using the Drude formula $\rho = m^*/(ne^2\tau)$. Also compute $\hbar/(k_BT)$ at 100 K.

??? success "Solution (line by line)"
    **Step 1.** $\rho = \frac{m^*}{ne^2}\frac{k_BT}{\hbar}$, so $\frac{d\rho}{dT} = \frac{m^*k_B}{ne^2\hbar}$.

    **Step 2.** Numerator: $m_ek_B = 9.109\times10^{-31}\times1.381\times10^{-23} = 1.258\times10^{-53}$ (SI). Denominator: $ne^2\hbar = 10^{28}\times(1.602\times10^{-19})^2\times1.0546\times10^{-34} = 2.707\times10^{-44}$.

    **Step 3.**

    $$
    \boxed{\frac{d\rho}{dT} = 4.65\times10^{-10}\,\Omega\,{\rm m\,K^{-1}} = 0.046\,\mu\Omega\,{\rm cm\,K^{-1}}}
    $$

    **Step 4.** $\hbar/(k_B\cdot100\,{\rm K}) = 1.0546\times10^{-34}/(1.381\times10^{-21}) = 7.6\times10^{-14}$ s $\approx 76$ fs.

    **Step 5.** Interpretation: the measured slope must be compared using the *measured* $n$ and $m^*$ (e.g. from quantum oscillations and specific heat), which can change the prediction by an order of magnitude; this is why Planckian analyses (Legros et al., 2019) are careful with these inputs. Units check: ${\rm kg\,(J\,K^{-1})/(m^{-3}\,C^2\,J\,s)} = {\rm kg\,m^3\,s^{-1}\,C^{-2}\,K^{-1}} = \Omega\,{\rm m\,K^{-1}}$ ✓.

### Problem 34.6 — Why the jackknife removes bias  (difficulty: ★★★)

Let $x_1,\dots,x_n$ be independent with mean $\mu$ and variance $\sigma^2$, and $\hat f = f(\bar x)$ for smooth $f$. (a) Show $E[\hat f] = f(\mu) + f''(\mu)\sigma^2/(2n) + O(n^{-2})$. (b) Show that $\hat f_{\rm JK} = n\hat f - (n-1)\bar f_{(\cdot)}$ is unbiased to $O(n^{-2})$, and that this equals Eq. (34.8).

??? success "Solution (line by line)"
    **Step 1.** Taylor expand: $f(\bar x) = f(\mu) + f'(\mu)(\bar x-\mu) + \frac12f''(\mu)(\bar x-\mu)^2 + O((\bar x-\mu)^3)$.

    **Step 2.** $E[\bar x-\mu]=0$, $E[(\bar x-\mu)^2] = \sigma^2/n$, and the third central moment of $\bar x$ is $O(n^{-2})$. So $E[\hat f] = f(\mu) + \frac{f''\sigma^2}{2n} + O(n^{-2})$.

    **Step 3.** Each leave-one-out mean $\bar x_{(i)}$ is a mean of $n-1$ samples: $E[\hat f_{(i)}] = f(\mu) + \frac{f''\sigma^2}{2(n-1)} + O(n^{-2})$, and so is $E[\bar f_{(\cdot)}]$.

    **Step 4.** Write $E[\hat f] = f(\mu) + b/n + c/n^2 + \dots$ with $b = f''\sigma^2/2$; then $E[\bar f_{(\cdot)}] = f(\mu) + b/(n-1) + c/(n-1)^2 + \dots$, and

    $$
    E[n\hat f - (n-1)\bar f_{(\cdot)}] = f(\mu) + (b - b) + \frac cn - \frac{c}{n-1} = f(\mu) - \frac{c}{n(n-1)}.
    $$

    Hence $\boxed{E[\hat f_{\rm JK}] = f(\mu) + O(n^{-2})}$: the $1/n$ bias is removed.

    **Step 5.** Algebra: $n\hat f - (n-1)\bar f_{(\cdot)} = \hat f - (n-1)(\bar f_{(\cdot)} - \hat f)$, which is Eq. (34.8). Sanity check: for linear $f$, $\bar f_{(\cdot)} = \hat f$ and the correction vanishes, as it should.

### Problem 34.7 — Kagome site orders at Γ  (difficulty: ★★☆)

Using the $C_{6v}$ character table of Appendix B (point group about a hexagon centre), decompose the three sublattice densities of the kagome lattice at $\mathbf q = 0$ into irreducible representations, and identify the physical meaning of each.

??? success "Solution (line by line)"
    **Step 1.** The character of an operation $g$ in a permutation representation is the number of sublattices mapped to themselves (at $\mathbf q=0$ no phases arise).

    **Step 2.** Around a hexagon centre the six vertices alternate between sublattices A, B, C, A, B, C, so opposite vertices belong to the same sublattice. Then: $E$: 3. $C_6$ (60°): A→B→C→A, character 0. $C_3$: 3-cycle, 0. $C_2$: opposite vertices, same sublattice, 3. A mirror through two opposite vertices fixes their sublattice and swaps the other two: 1. A mirror through two opposite edge midpoints swaps the two sublattices on each bisected edge and fixes the third: 1.

    **Step 3.** $\chi = (3, 0, 0, 3, 1, 1)$ on classes $(E, 2C_6, 2C_3, C_2, 3\sigma_v, 3\sigma_d)$. With $n_\Gamma = \frac{1}{12}\sum_g\chi(g)\chi_\Gamma(g)^*$:

    $$
    n_{A_1} = \tfrac{1}{12}(3+3+3+3) = 1,\quad n_{E_2} = \tfrac1{12}(6+0+0+6+0+0) = 1,
    $$

    and all others vanish (e.g. $n_{E_1} = \frac1{12}(6 - 6) = 0$).

    **Step 4.** $\boxed{\Gamma_{\rm site}(\mathbf q=0) = A_1\oplus E_2}$. $A_1$ is the uniform density; $E_2$ is a two-component sublattice imbalance that keeps translation symmetry but breaks $C_6$ down to $C_2$ — a nematic charge order. Dimension check: $1+2=3$ ✓.

### Problem 34.8 — Extrapolating in the DMRG truncation error  (difficulty: ★☆☆)

Hypothetical DMRG energies per site of a cylinder (illustrative numbers): $E = -0.4325, -0.4355, -0.4370$ at truncation errors $\varepsilon = 2\times10^{-5}, 10^{-5}, 5\times10^{-6}$. Extrapolate linearly in $\varepsilon$ and estimate a systematic error.

??? success "Solution (line by line)"
    **Step 1.** For a variational MPS the energy error is, to leading order, proportional to the discarded weight: $E(\varepsilon) = E_0 + a\varepsilon$.

    **Step 2.** Slope from the outer points: $a = (-0.4325+0.4370)/(2\times10^{-5}-5\times10^{-6}) = 0.0045/1.5\times10^{-5} = 300$. The middle point lies on the line: $-0.4370 + 300\times5\times10^{-6} = -0.4355$ ✓.

    **Step 3.** $E_0 = -0.4370 - 300\times5\times10^{-6} = \boxed{-0.4385}$.

    **Step 4.** Systematic error: a common convention quotes a fraction (e.g. 1/5 to 1/2) of the distance between the best (smallest-$\varepsilon$) energy and the extrapolated value, here $0.0015$, i.e. $\pm(0.0003$–$0.0008)$. Sanity check: the extrapolated energy lies below all variational energies, as it must.

### Problem 34.9 — Planning an ED calculation  (difficulty: ★★☆)

Estimate the Hilbert-space dimension, memory per Lanczos vector, and the number of non-zero Hamiltonian elements for the half-filled Hubbard model on a 12-site (2×2-cell) periodic kagome cluster. Is it feasible on a laptop with the pure-Python builder of scslib?

??? success "Solution (line by line)"
    **Step 1.** $N_\uparrow = N_\downarrow = 6$ on 12 sites: $D = \binom{12}{6}^2 = 924^2 = 853\,776$.

    **Step 2.** One real double-precision vector: $8D = 6.8$ MB; Lanczos with full reorthogonalisation of 100 vectors needs ~0.7 GB, without reorthogonalisation a few vectors suffice.

    **Step 3.** The cluster has $12\times4/2 = 24$ bonds. For each spin species and bond, a hop is possible when exactly one end is occupied (probability ~1/2 at half filling), giving on average $\sim 2\times24\times\frac12 = 24$ off-diagonal elements per row: $\sim 2\times10^7$ non-zeros, ~0.25 GB in CSR (8-byte values + 4-byte indices).

    **Step 4.** The pure-Python builder loops over ~$D\times48\approx4\times10^7$ candidate hops: tens of minutes. Feasible but beyond the course's 90-s limit; write a vectorised builder as in this chapter's lab. $\boxed{D\approx8.5\times10^5,\;\sim0.25\,{\rm GB}}$. Sanity check: the AUTHORING limit of ~$10^5$ for the pure-Python Hubbard builder is exceeded by a factor 8.5, consistent with the minutes-scale estimate.

## Research project — From a chapter project to a preprint in six months

!!! info "At a glance"
    **Question:** the question of the chapter project you choose (e.g. [Chapter 29](ch29-kagome-metals.md), [Chapter 16](ch16-ab-initio-downfolding.md), [Chapter 17](ch17-rpa-instabilities.md), [Chapter 18](ch18-functional-rg.md) or [Chapter 13](ch13-slave-particles.md)), restated as one sentence with a checkable answer.
    **Test beds:** the chapter's (typically a kagome compound such as CsV3Sb5, CsTi3Bi5 or ScV6Sn6, plus one 2D or 3D control material)
    **Methods:** those of the chosen chapter, plus this chapter's toolkit for errors and extrapolation
    **Compute:** as in the chosen project; budget 2× the estimate for reruns
    **Target journals:** decided at week 16 from the result itself: PRB by default; PRL, npj Quantum Materials or Nature Communications only if the result passes the broad-interest test of Section 34.7.1

### Why it matters

Most unfinished projects fail not on physics but on scope, checks and writing. This meta-project forces the habits of the chapter onto a concrete question: a sharp question, a benchmark before production, honest errors, reproducible data, and a paper written early.

### The open question (what is not known, stated precisely)

Whatever the chosen chapter project states — but rewritten, after a literature search of the last three years on arXiv, as: "*Given [model/material] with [parameters from where], what is [observable] and is it [A] or [B]?*" If the search shows the question was answered, change the material, the parameter regime or the observable rather than repeating the work; a short comment or a careful extension may still be publishable, but say so honestly.

### Plan, step by step (with checkpoints and the expected numbers at each)

| Weeks | Task | Checkpoint (go / no-go) |
|---|---|---|
| 1–2 | Literature search (arXiv + reviews), write the one-sentence question and the abstract-first draft (Section 34.3); choose a control material | Question survives the four criteria; no paper answers it exactly |
| 3–4 | Reproduce one published number with your pipeline (e.g. a cRPA $U$ within the published spread, an RPA leading instability, an ED energy) | Agreement within the stated errors; otherwise debug before going on |
| 5–6 | Benchmark ladder (Section 34.4): $U=0$ limit, atomic limit, a small cluster vs ED, a sum rule | All Level 1–2 checks pass and are recorded as automated tests |
| 7–12 | Production runs with convergence scans (sizes, $k$-meshes, energy windows, bond dimension, $U$ and $J$ range) | Each reported number has statistical and systematic errors (lab toolkit); fit-window scans stable |
| 13–14 | Analysis and figure scripts; Zenodo-ready data layout (Section 34.6) | Every figure regenerates from processed data in one command |
| 15–16 | Decide the story and the journal; write the results section and figures first, then introduction and abstract | The abstract-first draft and the real abstract agree, or you know why not |
| 17–19 | Internal review by a colleague not involved; for experiment-linked work, by the experimental collaborators | All comments answered in writing |
| 20–21 | Sensitivity analysis requested by the internal review; supplement; cover letter | The "common referee requests" of Section 34.7.4 are pre-empted |
| 22–24 | arXiv posting and journal submission | Repository tagged, data archived with a persistent identifier |

Expected numbers at checkpoints depend on the chosen project; write them into the table *before* running (e.g. "cRPA $U$ for V $d$ orbitals expected in the range found by earlier cRPA studies; if outside, check the energy window").

### What makes it publishable (the new result, figures the paper needs)

A new, checkable number or classification with error bars, compared with at least one other method or with experiment. Minimum figure set: (1) the system and the main result; (2) the benchmark or convergence figure; (3) the dependence on the key control parameter (e.g. $V/U$, doping, pressure); (4) the experimental or cross-method comparison. A paper with these four figures and a reproducible repository is a credible PRB submission; whether it is more depends on the result and the referees, so no outcome is guaranteed.

### Risks, controls and how to know you are wrong

- *Scooped*: re-search arXiv at weeks 8 and 16; if a closely related paper appears, emphasise what is different (material, method, observable) and cite it fairly.
- *Wrong answer that looks right*: the lab's section D shows that a good $\chi^2$ can hide bias; insist on fit-window scans and the theoretically expected form.
- *Parameter sensitivity*: if the conclusion flips within the cRPA uncertainty of $U$ or $V$, that *is* the result — report the phase boundary rather than a single phase.
- *Scope creep*: anything not needed for the four figures goes to a follow-up paper.

### Starting point in this repository

Copy `polyfit_cov`, `window_scan`, `parametric_bootstrap`, `jackknife` and `binning_analysis` from `code/labs/ch34_research_frontiers.py` into your project's `src/`, keep the asserts as unit tests, and start from the lab of the chosen chapter. Replace the Heisenberg-chain benchmark by the benchmark appropriate to your method (for example, the two-site Hubbard energy, Eq. (34.1), for a new impurity solver).

## Further reading

- Ortiz et al., *Phys. Rev. Materials* **3**, 094407 (2019); Ortiz et al., *Phys. Rev. Lett.* **125**, 247002 (2020) — the AV3Sb5 family and superconductivity in CsV3Sb5.
- T. Neupert, M. M. Denner, J.-X. Yin, R. Thomale and M. Z. Hasan, *Nature Physics* **18**, 137 (2022) — review of charge order and superconductivity in kagome materials.
- M. L. Kiesel, C. Platt and R. Thomale, *Phys. Rev. Lett.* **110**, 126405 (2013); M. M. Denner, R. Thomale and T. Neupert, *Phys. Rev. Lett.* **127**, 217601 (2021) — kagome instabilities at van Hove filling.
- C. Mielke III et al., *Nature* **602**, 245 (2022); L. Nie et al., *Nature* **604**, 59 (2022) — TRS-breaking and nematicity reports in AV3Sb5.
- J. P. F. LeBlanc et al., *Phys. Rev. X* **5**, 041041 (2015); B.-X. Zheng et al., *Science* **358**, 1155 (2017); M. Qin et al., *Phys. Rev. X* **10**, 031016 (2020) — multi-method Hubbard-model benchmarks.
- S. A. Hartnoll and A. P. Mackenzie, *Rev. Mod. Phys.* **94**, 041002 (2022); D. Chowdhury, A. Georges, O. Parcollet and S. Sachdev, *Rev. Mod. Phys.* **94**, 035004 (2022) — Planckian dissipation and SYK models.
- L. Savary and L. Balents, *Rep. Prog. Phys.* **80**, 016502 (2017); S. Yan, D. A. Huse and S. R. White, *Science* **332**, 1173 (2011) — spin liquids and the kagome Heisenberg model.
- A. Georges, L. de' Medici and J. Mravlje, *Annu. Rev. Condens. Matter Phys.* **4**, 137 (2013) — Hund's metals.
- D. Li et al., *Nature* **572**, 624 (2019); H. Sun et al., *Nature* **621**, 493 (2023) — nickelate superconductivity.
- L. Šmejkal, J. Sinova and T. Jungwirth, *Phys. Rev. X* **12**, 031042 and 040501 (2022) — altermagnetism.
- D. Go, D. Jo, C. Kim and H.-W. Lee, *Phys. Rev. Lett.* **121**, 086602 (2018); Y.-G. Choi et al., *Nature* **619**, 52 (2023) — orbital Hall effect.
- G. Carleo and M. Troyer, *Science* **355**, 602 (2017); G. Carleo et al., *Rev. Mod. Phys.* **91**, 045002 (2019) — machine learning and many-body physics.
- H. Flyvbjerg and H. G. Petersen, *J. Chem. Phys.* **91**, 461 (1989); U. Wolff, *Comput. Phys. Commun.* **156**, 143 (2004); B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap* (Chapman & Hall, 1993) — error analysis.
- H. W. J. Blöte, J. L. Cardy and M. P. Nightingale, *Phys. Rev. Lett.* **56**, 742 (1986); I. Affleck, *Phys. Rev. Lett.* **56**, 746 (1986); I. Affleck, D. Gepner, H. J. Schulz and T. Ziman, *J. Phys. A* **22**, 511 (1989) — finite-size scaling from conformal invariance and logarithmic corrections.
- A. W. Sandvik, *Phys. Rev. B* **56**, 11678 (1997) — the square-lattice Heisenberg benchmark.
- M. D. Wilkinson et al., *Scientific Data* **3**, 160018 (2016) — the FAIR data principles.
- Other works cited in the text: Bruin et al., *Science* **339**, 804 (2013); Legros et al., *Nature Physics* **15**, 142 (2019); Huang et al., *Science* **366**, 987 (2019); Depenbrock, McCulloch and Schollwöck, *Phys. Rev. Lett.* **109**, 067201 (2012); Liao et al., *Phys. Rev. Lett.* **118**, 137202 (2017); Han et al., *Nature* **492**, 406 (2012); Kasahara et al., *Nature* **559**, 227 (2018); Cao et al., *Nature* **556**, 43 (2018); Peotta and Törmä, *Nature Communications* **6**, 8944 (2015); Haule and Kotliar, *New J. Phys.* **11**, 025021 (2009); Pustogow et al., *Nature* **574**, 72 (2019); Bernevig, Hughes and Zhang, *Phys. Rev. Lett.* **95**, 066601 (2005); des Cloizeaux and Pearson, *Phys. Rev.* **128**, 2131 (1962); Qazilbash et al., *Nature Physics* **5**, 647 (2009).
- Appendix E of this course for textbooks and reviews by topic.
