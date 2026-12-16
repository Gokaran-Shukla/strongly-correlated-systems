# Appendix D — Notation, units and sign conventions

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/appendices/d-notation/](https://gokaran-shukla.github.io/strongly-correlated-systems/appendices/d-notation/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

This appendix fixes the conventions used across the course and in `scslib`. Individual chapters state any deviation explicitly. When reading the literature, expect other choices: the most common sources of factor-of-two and sign errors are listed in Section D.8.

## D.1 Units

- **Natural units:** $\hbar = k_B = 1$ unless stated. Energies, temperatures and frequencies then share one unit (usually eV, meV, or the hopping $t$).
- **Lattice units:** in `scslib` the lattice constant is $a = 1$ (kagome nearest-neighbour distance $1/2$, honeycomb nearest-neighbour distance 1). Momenta are in units of $1/a$.
- **Model units:** in model calculations energies are in units of $t$ (Hubbard) or $J$ (spin models).
- **Electromagnetic quantities** in SI unless stated (conductivities in S/m or $(\mu\Omega\,{\rm cm})^{-1}$; $1\,\mu\Omega\,{\rm cm} = 10^{-8}\,\Omega\,{\rm m}$).

**Conversion table** (values rounded to the digits shown):

| Quantity | Value |
|---|---|
| $1$ eV | $11\,604.5$ K $= 241.799$ THz $= 8065.54$ cm$^{-1}$ |
| $1$ meV | $11.6045$ K $= 0.241799$ THz $= 8.06554$ cm$^{-1}$ |
| $k_B$ | $0.0861733$ meV/K |
| $\hbar$ | $0.658212$ eV fs $= 6.58212\times10^{-16}$ eV s |
| $\mu_B$ | $0.0578838$ meV/T; $\mu_B/k_B = 0.671714$ K/T |
| $h/e^2$ | $25\,812.807\ \Omega$; $e^2/h = 38.7405\ \mu$S |
| Rydberg, Hartree | $1$ Ry $= 13.6057$ eV, $1$ Ha $= 27.2114$ eV |
| Bohr radius | $0.529177$ Å |
| Planckian time | $\hbar/(k_BT) = 76.4$ fs at $T = 100$ K |

## D.2 Operators and states

- $c^\dagger_{i\sigma}$, $c_{i\sigma}$: create/annihilate an electron at site (or orbital) $i$ with spin $\sigma\in\{\uparrow,\downarrow\}$; $n_{i\sigma} = c^\dagger_{i\sigma}c_{i\sigma}$, $n_i = n_{i\uparrow}+n_{i\downarrow}$.
- Multi-orbital: $c^\dagger_{i m\sigma}$ with orbital index $m$; sublattice index $a$ for non-Bravais lattices, $c^\dagger_{\mathbf Ra\sigma}$.
- Spin operators: $\mathbf S_i = \frac12\sum_{\alpha\beta}c^\dagger_{i\alpha}\boldsymbol\sigma_{\alpha\beta}c_{i\beta}$ with Pauli matrices $\boldsymbol\sigma$; $S^\pm = S^x\pm iS^y$.
- **Fock-space ordering in `scslib.fock`:** states are integers whose bits are occupations; for $N$ sites, mode $(i,\uparrow)$ is bit $i$ and $(i,\downarrow)$ is bit $N+i$; $c_m$ acting on $\vert n\rangle$ gives the sign $(-1)^{\#\{\text{occupied modes with index}<m\}}$ (Jordan–Wigner ordering). For spin-1/2 models, bit $i = 1$ means site $i$ is up.
- Fourier transforms (Appendix A, Eq. A.1): $c_{\mathbf k} = N^{-1/2}\sum_j e^{-i\mathbf k\cdot\mathbf r_j}c_j$.

## D.3 Hamiltonians and signs

| Model | Convention used in the course | Notes |
|---|---|---|
| Tight binding | $H = -\sum_{\langle ij\rangle,s}t_s(c^\dagger_ic_j+{\rm h.c.})$, $t>0$ | Bloch $H_{ab}(\mathbf k) = -\sum_s t_s\sum_{\boldsymbol\delta}e^{i\mathbf k\cdot\boldsymbol\delta}$, $\boldsymbol\delta = \mathbf R+\mathbf r_b-\mathbf r_a$ (atomic gauge); `Lattice.hk` |
| Cluster hopping matrix | $T_{ij} = -t$ for bonded $i\ne j$ | `Lattice.cluster(...)["T"]` |
| Hubbard | $H = \sum_{ij\sigma}T_{ij}c^\dagger_{i\sigma}c_{j\sigma} + U\sum_in_{i\uparrow}n_{i\downarrow} - \mu N$ | `fock.hubbard_hamiltonian`; particle–hole symmetric form uses $U(n_\uparrow-\frac12)(n_\downarrow-\frac12)$ |
| Extended Hubbard | adds $V\sum_{\langle ij\rangle}n_in_j$ | $V$ = nearest-neighbour repulsion (important for kagome bond order) |
| Kanamori (multi-orbital) | $U\sum_m n_{m\uparrow}n_{m\downarrow} + U'\sum_{m\ne m'}n_{m\uparrow}n_{m'\downarrow} + (U'-J)\sum_{m<m',\sigma}n_{m\sigma}n_{m'\sigma}$ $-J\sum_{m\ne m'}c^\dagger_{m\uparrow}c_{m\downarrow}c^\dagger_{m'\downarrow}c_{m'\uparrow} + J\sum_{m\ne m'}c^\dagger_{m\uparrow}c^\dagger_{m\downarrow}c_{m'\downarrow}c_{m'\uparrow}$ | rotational invariance (for $t_{2g}$) requires $U' = U-2J$; $J$ = Hund's coupling; the last two terms are spin flip and pair hopping |
| Heisenberg / XXZ | $H = \sum_{\langle ij\rangle}J_{ij}\big[\frac12(S^+_iS^-_j+S^-_iS^+_j)+\Delta S^z_iS^z_j\big] - h\sum_iS^z_i$ | each bond counted once; $J>0$ antiferromagnetic; `fock.heisenberg_hamiltonian` (with $\Delta = J_z/J$) |
| Superexchange | $J = 4t^2/U$ | from the half-filled Hubbard model at $U\gg t$ ([Chapter 7](../chapters/ch07-strong-coupling.md)) |
| Anderson impurity | $H = \sum_{\mathbf k\sigma}\varepsilon_{\mathbf k}c^\dagger_{\mathbf k\sigma}c_{\mathbf k\sigma} + \varepsilon_d n_d + Un_{d\uparrow}n_{d\downarrow} + \sum_{\mathbf k\sigma}(V_{\mathbf k}d^\dagger_\sigma c_{\mathbf k\sigma}+{\rm h.c.})$ | hybridisation $\Delta(\omega) = \sum_{\mathbf k}\vert V_{\mathbf k}\vert^2/(\omega-\varepsilon_{\mathbf k})$ |
| Kondo | $H_K = J_K\,\mathbf S\cdot\mathbf s(0)$, $J_K>0$ antiferromagnetic | Schrieffer–Wolff: $J_K\sim\vert V\vert^2/U$ in the symmetric case; the prefactor depends on how the conduction spin density $\mathbf s(0)$ is normalised |

**Kagome conventions** (`scslib.lattices.kagome`): $\mathbf a_1 = (1,0)$, $\mathbf a_2 = (\frac12,\frac{\sqrt3}2)$, sites at $(0,0)$, $(\frac12,0)$, $(\frac14,\frac{\sqrt3}4)$; $\Gamma = (0,0)$, K $=(\frac{4\pi}3,0)$, M $=(\pi,\frac{\pi}{\sqrt3})$. With $H = -t\sum c^\dagger c$ and $t>0$: flat band at $E = +2t$, Dirac points at K at $E = -t$, van Hove points at M at $E=0$ (upper) and $E = -2t$ (lower). This is the "hole-like" sign choice; with $t<0$ (or $H = +t\sum c^\dagger c$) the flat band is at the bottom. Always state which.

## D.4 Green's functions and self-energies

- Retarded: $G^R_{ab}(\mathbf k,t) = -i\theta(t)\langle\{c_{\mathbf ka}(t),c^\dagger_{\mathbf kb}\}\rangle$; $G^R(\omega) = [\omega+i0^+-H(\mathbf k)-\Sigma^R(\mathbf k,\omega)]^{-1}$.
- Spectral function: $A(\mathbf k,\omega) = -\frac1\pi{\rm Im}\,{\rm Tr}\,G^R(\mathbf k,\omega)$, $\int A\,d\omega = $ number of orbitals; local DOS $\rho_a(\omega) = -\frac1\pi{\rm Im}\,G^R_{aa}(\mathbf r=0,\omega)$.
- Matsubara: $G(\tau) = -\langle T_\tau c(\tau)c^\dagger\rangle$, $G(i\omega_n) = \int_0^\beta e^{i\omega_n\tau}G(\tau)d\tau$, $\omega_n = (2n+1)\pi T$, $\nu_m = 2m\pi T$.
- Dyson: $G^{-1} = G_0^{-1}-\Sigma$.
- Quasiparticle weight: $Z = \big[1-\partial{\rm Re}\,\Sigma^R(\omega)/\partial\omega\big]^{-1}_{\omega=0}$; on the Matsubara axis $Z\approx[1-{\rm Im}\,\Sigma(i\omega_0)/\omega_0]^{-1}$ at low $T$; for a $\mathbf k$-independent self-energy $m^*/m = 1/Z$.
- Lanczos Green's functions in `scslib.greens.lanczos_green`: particle branch $\langle\phi\vert(z-(H-E_0))^{-1}\vert\phi\rangle$ with $\phi = c^\dagger\vert{\rm GS}\rangle$; hole branch with $\phi = c\vert{\rm GS}\rangle$.

## D.5 Response functions

- Generic retarded response: $\chi_{AB}(t) = i\theta(t)\langle[A(t),B]\rangle$, so that a perturbation $-Bf(t)$ produces $\delta\langle A\rangle(\omega) = \chi_{AB}(\omega)f(\omega)$; with this sign static susceptibilities are positive.
- Spin susceptibility per site: $\chi(\mathbf q,\omega)$ for $S^z$; Lindhard $\chi_0$ per spin (Appendix A, Eq. A.8); RPA $\chi = \chi_0/(1-U\chi_0)$ for the spin channel of the Hubbard model (Stoner criterion $U\chi_0 = 1$) — [Chapter 17](../chapters/ch17-rpa-instabilities.md) states the multi-orbital generalisation.
- Conductivity: $\mathbf j = \sigma\mathbf E$, $\sigma(\omega) = \sigma_1+i\sigma_2$ with $e^{-i\omega t}$ time dependence; Hall conductivity $\sigma_{xy}$ with $j_x = \sigma_{xy}E_y$; spin and orbital Hall conductivities $\sigma^{s_z}_{xy}$, $\sigma^{L_z}_{xy}$ defined with the conventional spin current $\frac12\{v_x, s_z\}$ (or $\{v_x, L_z\}/2$); conventions for $\hbar/2$ and $e$ prefactors differ between papers — state them.

## D.6 Symbols

| Symbol | Meaning |
|---|---|
| $t$, $t'$, $t_s$ | hopping (nearest, next-nearest, shell $s$) |
| $U$, $U'$, $J$, $V$ | on-site intra-orbital, inter-orbital, Hund's, nearest-neighbour Coulomb |
| $J$ (spin models), $J_K$ | exchange, Kondo coupling (context decides; Hund's $J$ is written $J_H$ when ambiguous) |
| $\mu$, $\xi_{\mathbf k} = \varepsilon_{\mathbf k}-\mu$ | chemical potential, band energy from $\mu$ |
| $\beta = 1/T$ | inverse temperature |
| $N$, $L$, $N_c$ | number of sites or cells, linear size, cluster size |
| $n$ | filling (electrons per site) or density |
| $\delta$ | doping $1-n$ (hole doping positive), or neighbour vector (context) |
| $Z$, $m^*$ | quasiparticle weight, effective mass |
| $\Delta$ | gap (superconducting or spin), or XXZ anisotropy, or hybridisation function (context) |
| $\Sigma$, $\Gamma$, $\chi$ | self-energy, vertex, susceptibility |
| $\tau$, $\tau_{\rm int}$ | imaginary time; integrated autocorrelation time (Chapter 34) |
| $\varepsilon$ | DMRG truncation error, or energy (context) |
| $\mathbf a_i$, $\mathbf b_i$ | primitive lattice vectors (`lat.A` rows), reciprocal vectors (`lat.B` rows), $\mathbf a_i\cdot\mathbf b_j = 2\pi\delta_{ij}$ |

## D.7 Glossary of acronyms

| Acronym | Meaning |
|---|---|
| 1Q / 3Q | single- / triple-wave-vector order (e.g. the 2×2 kagome CDW is 3Q) |
| AFM, FM | antiferromagnet(ic), ferromagnet(ic) |
| AFQMC | auxiliary-field quantum Monte Carlo (constrained-path or phaseless) |
| AIC | Akaike information criterion |
| ARPES | angle-resolved photoemission spectroscopy |
| BA | Bethe ansatz |
| BCS | Bardeen–Cooper–Schrieffer |
| BKT | Berezinskii–Kosterlitz–Thouless |
| BZ | Brillouin zone |
| CDMFT | cellular dynamical mean-field theory (real-space cluster DMFT) |
| CDW, SDW, PDW | charge-, spin-, pair-density wave |
| CFT | conformal field theory |
| CPA | coherent-potential approximation |
| cRPA | constrained random-phase approximation (screened $U$, $J$ for a target subspace) |
| CT-HYB, CT-INT, CT-AUX | continuous-time QMC impurity solvers (hybridisation expansion, interaction expansion, auxiliary-field) |
| DCA | dynamical cluster approximation (momentum-space cluster DMFT) |
| DΓA (DGammaA) | dynamical vertex approximation |
| DF, DB | dual fermion, dual boson |
| DFT, DFT+U, DFT+DMFT | density-functional theory and its correlated extensions |
| DMET | density-matrix embedding theory |
| DMFT, EDMFT | dynamical mean-field theory, extended DMFT (with non-local interactions) |
| DMRG | density-matrix renormalisation group |
| DOS, LDOS | density of states, local density of states |
| DQMC | determinant quantum Monte Carlo (Blankenbecler–Scalapino–Sugar) |
| ED | exact diagonalisation (including Lanczos) |
| FL, NFL | Fermi liquid, non-Fermi liquid |
| FLEX | fluctuation-exchange approximation |
| FQAH | fractional quantum anomalous Hall |
| FRG, TU-FRG | functional renormalisation group; truncated-unity FRG (form-factor expansion of the vertex) |
| GGA, LDA | generalised-gradient and local-density approximations |
| GW, QSGW | GW approximation; quasiparticle self-consistent GW |
| HF | Hartree–Fock |
| HS | Hubbard–Stratonovich |
| INS | inelastic neutron scattering |
| iPEPS, PEPS | (infinite) projected entangled-pair states |
| KK | Kramers–Kronig |
| MaxEnt | maximum-entropy analytic continuation |
| MCMC | Markov-chain Monte Carlo |
| MLWF | maximally localised Wannier functions |
| MPS, MPO | matrix-product state, matrix-product operator |
| μSR | muon spin rotation/relaxation |
| NMR, NQR | nuclear magnetic resonance, nuclear quadrupole resonance |
| NQS | neural(-network) quantum state |
| NRG | numerical renormalisation group |
| OBC, PBC | open, periodic boundary conditions |
| OHC, OHE, SHC, SHE | orbital/spin Hall conductivity / effect |
| PAM, SIAM | periodic Anderson model, single-impurity Anderson model |
| QCP | quantum critical point |
| QMC | quantum Monte Carlo |
| QPI | quasiparticle interference (Fourier-transformed STM maps) |
| QSL | quantum spin liquid |
| RG | renormalisation group |
| RISB | rotationally invariant slave bosons |
| RIXS | resonant inelastic x-ray scattering |
| RKKY | Ruderman–Kittel–Kasuya–Yosida interaction |
| RPA | random-phase approximation |
| SB, SR | slave boson, slave rotor |
| SC | superconductor / superconductivity |
| SOC | spin–orbit coupling |
| STM, STS | scanning tunnelling microscopy / spectroscopy |
| SYK | Sachdev–Ye–Kitaev model |
| TBG | twisted bilayer graphene |
| TMD | transition-metal dichalcogenide |
| TPSC | two-particle self-consistent approach |
| TRS | time-reversal symmetry |
| VCA | variational cluster approximation |
| vHs | van Hove singularity |
| VMC | variational Monte Carlo |

## D.8 Common sources of factor-of-two and sign errors

1. **Bond double counting.** $\sum_{\langle ij\rangle}$ counts each bond once; $\sum_{ij}$ (all ordered pairs) counts it twice. `scslib` Heisenberg bonds are listed once; `Lattice.shells` lists *directed* bonds.
2. **Spin factors.** Densities of states and Lindhard functions per spin versus summed over spin; susceptibilities for $S^z$ versus for $\sigma^z = 2S^z$ (a factor 4).
3. **Exchange conventions.** $J\,\mathbf S_i\cdot\mathbf S_j$ versus $2J\,\mathbf S_i\cdot\mathbf S_j$ versus $J\,\boldsymbol\sigma_i\cdot\boldsymbol\sigma_j$; ferromagnetic $J<0$ in our sign.
4. **Hopping sign.** $-t$ versus $+t$ flips the kagome band structure (flat band at the top or bottom) and changes which van Hove filling is meant.
5. **Fourier sign.** $e^{-i\omega t}$ versus $e^{+i\omega t}$ swaps the analytic half plane (Appendix A).
6. **Hund's coupling.** $U' = U-2J$ (Kanamori) versus Slater-parameter definitions ($J$ from $F^2$, $F^4$) — cRPA papers often quote averaged $U$ and $J$ in a specific convention; check it before using the numbers in a Kanamori model.
