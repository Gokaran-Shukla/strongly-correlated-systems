# Chapter 19 — Charge and spin density waves, bond order and loop currents

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch19-density-waves/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch19-density-waves/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Derive the Peierls instability of a half-filled chain from scratch: the $\delta^2\ln(1/\delta)$ electronic energy gain, the self-consistent dimerisation and the weak-coupling gap $\Delta = (8t/e)\,e^{-1/(2\lambda)}$.
    - Compute the Lindhard function at $2k_F$, explain the Kohn anomaly as an RPA phonon self-energy, and say when nesting is (and is not) the mechanism of a real CDW.
    - Set up and solve the mean-field theory of charge and spin density waves, decide between CDW and SDW in the extended Hubbard model, and generalise to bond order (real hopping modulations) and loop currents (imaginary ones, which break time reversal).
    - Build the Ginzburg–Landau theory of 3Q orders at the three M points of a hexagonal lattice, derive the cubic invariant and its consequences (first-order transition, selection of star-of-David versus tri-hexagonal patterns, 1Q versus 3Q).
    - Read the experimental situation in AV3Sb5, FeGe, ScV6Sn6, 1T-TaS2 and 2H-NbSe2 critically, separating established facts from contested claims such as time-reversal-symmetry breaking.
    - Run a lab that does all of this numerically, including a mean-field 2×2 bond order on the kagome lattice.

**Prerequisites:** Chapters [2](ch02-lattices-test-beds.md), [4](ch04-linear-response.md), [9](ch09-mean-field.md), [17](ch17-rpa-instabilities.md) · **Lab:** `code/labs/ch19_density_waves.py` · **Test beds:** 1D chain (SSH), square lattice, kagome AV3Sb5 (A = K, Rb, Cs), FeGe, ScV6Sn6, 1T-TaS2, 2H-NbSe2, Cr

Conventions: $\hbar = k_B = 1$; hopping Hamiltonians are written $H = -\sum t_{ij} c^\dagger_i c_j$ with $t>0$; lattice constant $a=1$ unless stated. The static Lindhard function per spin is

$$
\chi_0(\mathbf q, T) = \frac{1}{N}\sum_{\mathbf k} \frac{f(\varepsilon_{\mathbf k}) - f(\varepsilon_{\mathbf k+\mathbf q})}{\varepsilon_{\mathbf k+\mathbf q} - \varepsilon_{\mathbf k}} \;\ge 0, \tag{19.1}
$$

with $f$ the Fermi function and $\varepsilon_{\mathbf k}$ measured from the chemical potential. It is the same object as in [Chapter 17](ch17-rpa-instabilities.md); there it signalled instabilities of the Hubbard model, here we follow them into the ordered phase.

## 19.1 Density waves: what is ordered and why the Fermi surface cares

A **density wave** is a state in which an expectation value that is uniform in the metal acquires a periodic modulation with wavevector $\mathbf Q$:

- a **charge-density wave (CDW)**: $\langle n_i\rangle = \bar n + \rho\cos(\mathbf Q\cdot\mathbf r_i + \theta)$;
- a **spin-density wave (SDW)**: $\langle \mathbf S_i\rangle = \mathbf m\cos(\mathbf Q\cdot\mathbf r_i + \theta)$ (collinear) or a spiral $\langle \mathbf S_i\rangle = m(\hat e_1\cos\mathbf Q\cdot\mathbf r_i + \hat e_2\sin\mathbf Q\cdot\mathbf r_i)$;
- a **bond-order wave**: the bond expectation $\xi_{ij} = \langle c^\dagger_{j\sigma} c_{i\sigma}\rangle$ is modulated. When $\xi_{ij}$ is real this is a modulation of the effective hopping (a "bond CDW"); when it has an imaginary part, charge circulates around plaquettes — a **loop-current** or **orbital-current** state, which breaks time reversal.

All three come from the same starting point: a static perturbation $\phi_{\mathbf Q}$ that couples linearly to an electronic bilinear $O_{\mathbf Q}$ produces a response $\langle O_{\mathbf Q}\rangle = -\chi_O(\mathbf Q)\phi_{\mathbf Q}$. If the electrons produce a field proportional to their own response (through the interaction, or through the lattice), the loop closes and an instability occurs when the effective coupling times $\chi_O(\mathbf Q)$ reaches one. This is the RPA logic of [Chapter 17](ch17-rpa-instabilities.md), and the question "which $\mathbf Q$?" is answered, in the simplest theory, by the maximum of $\chi_0(\mathbf q)$.

### 19.1.1 The 1D Lindhard function at $2k_F$

Take a 1D band $\varepsilon_k = -2t\cos k - \mu$ with Fermi points $\pm k_F$ and Fermi velocity $v_F = 2t\sin k_F$. Linearise near the Fermi points: right movers $\varepsilon_k \approx v_F(k - k_F)$, left movers $\varepsilon_k \approx -v_F(k + k_F)$. For $q = 2k_F$, write a left mover as $k = -k_F + p$; then

$$
\varepsilon_{k} = -v_F p, \qquad \varepsilon_{k+2k_F} = \varepsilon_{k_F + p} = +v_F p = -\varepsilon_k .
$$

A whole branch of the Fermi surface is mapped onto the other with a sign change of the energy: this is **perfect nesting**, $\varepsilon_{\mathbf k+\mathbf Q} = -\varepsilon_{\mathbf k}$. Inserting into Eq. (19.1) and using $f(\varepsilon) - f(-\varepsilon) = -\tanh(\varepsilon/2T)$,

$$
\frac{f(\varepsilon_k) - f(-\varepsilon_k)}{-\varepsilon_k - \varepsilon_k} = \frac{\tanh(\varepsilon_k/2T)}{2\varepsilon_k}.
$$

Converting $\frac1N\sum_k \to \int\frac{dk}{2\pi} = \frac{1}{2\pi v_F}\int d\varepsilon$ for the left branch (the right movers at $q=2k_F$ are sent far from the Fermi surface and give a smooth background) and cutting the linearisation at $|\varepsilon|<\Lambda$,

$$
\begin{aligned}
\chi_0(2k_F, T) &= \frac{1}{2\pi v_F}\int_{-\Lambda}^{\Lambda} d\varepsilon\, \frac{\tanh(\varepsilon/2T)}{2\varepsilon}
= \frac{1}{2\pi v_F}\int_0^{\Lambda} d\varepsilon\,\frac{\tanh(\varepsilon/2T)}{\varepsilon} \\
&= \frac{N(0)}{2}\,\ln\!\left(\frac{2e^{\gamma}\Lambda}{\pi T}\right) \approx \frac{N(0)}{2}\ln\frac{1.13\,\Lambda}{T},
\end{aligned}
\tag{19.2}
$$

where $N(0) = 1/(\pi v_F)$ is the density of states per spin and site (both branches) and $\gamma$ is Euler's constant. The integral is the same one as in BCS theory. Two remarks:

1. The logarithmic divergence as $T\to 0$ means that *any* coupling to an order at $2k_F$ produces an instability at low enough temperature in a perfectly nested system.
2. At **half filling** $2k_F = \pi$ and $-2k_F \equiv \pi$ modulo $2\pi$: the right movers are nested onto the left movers *as well*. Both branches contribute and $\chi_0(\pi,T) = N(0)\ln(1.13\Lambda/T)$, twice Eq. (19.2). The lab checks this: it finds $d\chi_0(\pi)/d\ln T = -0.1592$ against $-N(0) = -1/(2\pi t) = -0.1592$.

In $d>1$ nesting is never perfect over a finite region of a generic Fermi surface, and $\chi_0$ at the best nesting vector is finite at $T=0$ (with a kink or a log-squared enhancement at van Hove fillings on the square lattice). Weak-coupling instabilities then need a threshold coupling, and the ordering vector is chosen by the competition of nesting, van Hove points and the momentum dependence of the coupling.

!!! warning "Common mistake"
    "The CDW wavevector connects flat parts of the Fermi surface, so nesting is the mechanism." In most real 2D and 3D CDW materials the bare $\chi_0(\mathbf q)$ has only a weak maximum, and the ordering vector is selected by the momentum dependence of the electron–phonon coupling $g_{\mathbf q}$ or of the electronic interaction (Johannes and Mazin, 2008). 2H-NbSe2 is the textbook case: the soft phonon is broad in $\mathbf q$ and its position is not set by a Fermi-surface nesting peak (Weber et al., 2011). Always compute $\mathrm{Re}\,\chi_0$ *and* $\mathrm{Im}\,\chi_0$ (the nesting function) and the coupling before claiming nesting.

## 19.2 The Peierls instability: a complete derivation

### 19.2.1 The Su–Schrieffer–Heeger model

Consider a chain of atoms at positions $n + u_n$ with one orbital per site and spin-1/2 electrons at half filling. The hopping depends on the bond length to linear order, and the lattice has a harmonic elastic energy:

$$
H = -\sum_{n,\sigma}\big[t - \alpha(u_{n+1}-u_n)\big]\big(c^\dagger_{n+1,\sigma}c_{n\sigma} + \mathrm{h.c.}\big) + \frac{K}{2}\sum_n (u_{n+1}-u_n)^2 . \tag{19.3}
$$

This is the Su–Schrieffer–Heeger (SSH) model of polyacetylene (Su, Schrieffer and Heeger, 1979). Treat the lattice as classical and static, and try the dimerised pattern $u_n = (-1)^n u$. Then $u_{n+1}-u_n = (-1)^{n+1}2u$ and the hoppings alternate:

$$
t_n = t + (-1)^n 2\alpha u \equiv t\big(1 + (-1)^n\delta\big), \qquad \delta = \frac{2\alpha u}{t}.
$$

**Electronic spectrum.** With a two-site unit cell (sites A = even, B = odd, cell length 2), and the Fourier convention $c_{nA} = \frac{1}{\sqrt{N_c}}\sum_k e^{ikn}c_{kA}$ for cell index $n$, the Bloch Hamiltonian is

$$
h(k) = -\begin{pmatrix} 0 & t_1 + t_2 e^{-ik} \\ t_1 + t_2 e^{ik} & 0\end{pmatrix}, \qquad t_{1,2} = t(1\pm\delta), \quad k\in(-\pi,\pi].
$$

Its eigenvalues are $\pm\vert t_1 + t_2e^{ik}\vert$, and

$$
\begin{aligned}
\vert t_1 + t_2 e^{ik}\vert^2 &= t_1^2 + t_2^2 + 2t_1t_2\cos k \\
&= 2t^2(1+\delta^2) + 2t^2(1-\delta^2)\cos k \\
&= 4t^2\left[\cos^2\tfrac k2 + \delta^2\sin^2\tfrac k2\right]
= 4t^2\left[1 - (1-\delta^2)\sin^2\tfrac k2\right].
\end{aligned}
$$

So $E_\pm(k) = \pm 2t\sqrt{1 - m\sin^2(k/2)}$ with $m = 1-\delta^2$. The gap is smallest at the zone boundary $k=\pi$ of the doubled cell: $E_+ - E_- = 4t\delta = 2\vert t_1 - t_2\vert$.

**Electronic energy.** At half filling the lower band is full with both spins. Per site (two sites per cell),

$$
\frac{E_{\rm el}}{N} = \frac{2}{2}\int_{-\pi}^{\pi}\frac{dk}{2\pi}\,\big(-2t\big)\sqrt{1-m\sin^2\tfrac k2}
= -\frac{2t}{\pi}\cdot 2\int_0^{\pi/2}d\theta\,\sqrt{1-m\sin^2\theta}
= -\frac{4t}{\pi}\,E(m), \tag{19.4}
$$

where we substituted $\theta = k/2$ and $E(m)$ is the complete elliptic integral of the second kind with parameter $m$ (SciPy's `ellipe(m)`). At $\delta=0$, $E(1)=1$ and $E_{\rm el}/N = -4t/\pi$, the familiar energy of the half-filled chain with two spins.

**Small-$\delta$ expansion.** Near $m\to 1$ the elliptic integral has the expansion $E(m) = 1 + \frac{m_1}{4}\left[\ln\frac{16}{m_1} - 1\right] + O(m_1^2\ln m_1)$ with $m_1 = 1-m = \delta^2$. Writing $\ln(16/\delta^2) = 2\ln(4/\delta)$,

$$
\frac{E_{\rm el}(\delta) - E_{\rm el}(0)}{N} = -\frac{2t}{\pi}\,\delta^2\left[\ln\frac{4}{\delta} - \frac12\right] + \dots \tag{19.5}
$$

The gain is *larger* than any quadratic $-c\,\delta^2$: whatever the stiffness, the logarithm wins at small $\delta$. That is the Peierls theorem for a half-filled 1D metal. The lab verifies Eq. (19.5) against the exact Eq. (19.4) to a relative error of $3\times10^{-7}$ at $\delta = 10^{-3}$.

**Lattice energy and the dimensionless coupling.** Per site the elastic energy is $\frac K2(2u)^2 = 2Ku^2 = \frac{Kt^2\delta^2}{2\alpha^2}$. Define

$$
\lambda = \frac{2\alpha^2}{\pi t K}, \qquad \text{so that}\qquad \frac{E_{\rm latt}}{N} = \frac{t\,\delta^2}{\pi\lambda}.
$$

**Minimisation.** The total energy per site is $e(\delta) = -\frac{4t}{\pi} - \frac{2t}{\pi}\delta^2\left[\ln\frac4\delta - \frac12\right] + \frac{t\delta^2}{\pi\lambda}$. Differentiate:

$$
\frac{de}{d\delta} = -\frac{2t}{\pi}\left[2\delta\ln\frac4\delta - \delta - \delta\right] + \frac{2t\delta}{\pi\lambda}
= -\frac{4t\delta}{\pi}\left[\ln\frac4\delta - 1\right] + \frac{2t\delta}{\pi\lambda} = 0 .
$$

The non-trivial root satisfies $\ln(4/\delta) - 1 = 1/(2\lambda)$, i.e.

$$
\boxed{\;\delta^* = \frac{4}{e}\,e^{-1/(2\lambda)}, \qquad \Delta \equiv 2t\delta^* = \frac{8t}{e}\,e^{-1/(2\lambda)}\;} \tag{19.6}
$$

where $2\Delta = 4t\delta^*$ is the full gap. This is the SSH weak-coupling result. The energy gain at the minimum follows by inserting $\ln(4/\delta^*) = 1 + 1/(2\lambda)$:

$$
e(\delta^*) - e(0) = -\frac{2t}{\pi}\delta^{*2}\left[\frac12 + \frac{1}{2\lambda}\right] + \frac{t\delta^{*2}}{\pi\lambda} = -\frac{t}{\pi}\delta^{*2} = -\frac{\Delta^2}{4\pi t} = -\frac12 N(0)\Delta^2, \tag{19.7}
$$

with $N(0) = 1/(2\pi t)$ per spin: exactly the BCS condensation energy. The analogy is not an accident: the Peierls state pairs an electron at $k$ with a hole at $k+2k_F$ ("electron–hole pairing"), and the mean-field gap equation has the BCS form, so the mean-field transition temperature obeys $2\Delta(0)/T_P = 2\pi e^{-\gamma} \approx 3.53$ as well.

!!! note "Mean field versus reality in 1D"
    A strictly 1D system cannot order at $T>0$ (Mermin–Wagner-type arguments for discrete order with short-range interactions: domain walls cost finite energy and win entropically). Real Peierls compounds — K$_{0.3}$MoO$_3$ (blue bronze, $T_P\approx 180$ K), NbSe$_3$ (two incommensurate CDWs near 145 K and 59 K), TTF-TCNQ (about 54 K) — are quasi-1D: interchain coupling sets the true $T_P$, typically several times below the mean-field estimate, with a wide fluctuation regime above it (Grüner, 1994).

### 19.2.2 The Fröhlich formulation and the mean-field gap equation

In momentum space the electron–phonon problem reads

$$
H = \sum_{k\sigma}\varepsilon_k c^\dagger_{k\sigma}c_{k\sigma} + \sum_q \omega_q b^\dagger_q b_q + \frac{1}{\sqrt N}\sum_{kq\sigma} g_q\,(b_q + b^\dagger_{-q})\,c^\dagger_{k+q,\sigma}c_{k\sigma}. \tag{19.8}
$$

Take half filling, so that $Q = 2k_F = \pi \equiv -Q$, and freeze the phonon at $Q$: $\langle A_Q\rangle = \langle b_Q + b^\dagger_{-Q}\rangle$ is real and of order $\sqrt N$. Define

$$
\Delta = \frac{g_Q\langle A_Q\rangle}{\sqrt N}.
$$

The electronic part becomes $\sum_{k\sigma}\varepsilon_kc^\dagger_{k\sigma}c_{k\sigma} + \Delta\sum_{k\sigma}c^\dagger_{k+Q,\sigma}c_{k\sigma}$; pairing $k$ with $k+Q$ in the reduced zone and using $\varepsilon_{k+Q} = -\varepsilon_k$ gives the $2\times2$ blocks $\begin{pmatrix}\varepsilon_k & \Delta\\ \Delta & -\varepsilon_k\end{pmatrix}$ with energies $\pm E_k$, $E_k = \sqrt{\varepsilon_k^2+\Delta^2}$. The static phonon costs $\omega_Q\langle b_Q\rangle^2 = \omega_Q\langle A_Q\rangle^2/4 = N\omega_Q\Delta^2/(4g_Q^2)$. The free energy is $F(\Delta) = F_{\rm el}(\Delta) + N\omega_Q\Delta^2/(4g_Q^2)$, and by the Hellmann–Feynman theorem $\partial F_{\rm el}/\partial\Delta = \sum_{k\sigma}\langle c^\dagger_{k+Q,\sigma}c_{k\sigma}\rangle$ (full-zone sum). In the lower eigenstate of each block $\langle c^\dagger_{k+Q}c_k\rangle = -\Delta/(2E_k)$, and thermal occupation multiplies this by $\tanh(E_k/2T)$. Setting $\partial F/\partial\Delta = 0$:

$$
-2\sum_{k\in{\rm BZ}}\frac{\Delta\tanh(E_k/2T)}{2E_k} + \frac{N\omega_Q\Delta}{2g_Q^2} = 0
\quad\Longrightarrow\quad
1 = \frac{4g_Q^2}{\omega_Q}\,\frac{1}{N}\sum_{k\in{\rm BZ}}\frac{\tanh(E_k/2T)}{2E_k}. \tag{19.9}
$$

At $\Delta\to 0$ the right side is $(4g_Q^2/\omega_Q)\chi_0(Q,T)$, so the mean-field transition is at

$$
\frac{4g_Q^2}{\omega_Q}\chi_0(Q,T_P) = 1. \tag{19.10}
$$

With the half-filled form $\chi_0(\pi,T) = N(0)\ln(1.13\Lambda/T)$ this gives $T_P = 1.13\,\Lambda\,e^{-1/\lambda_{\rm ep}}$ with $\lambda_{\rm ep} = 4g_Q^2N(0)/\omega_Q$. You will show in Problem 19.3 that this coincides with Eq. (19.6) once the SSH couplings are translated.

## 19.3 The Kohn anomaly

Long before the lattice distorts, the electrons soften the phonon at $2k_F$. In the Fröhlich model the phonon propagator $D(q,i\nu) = -\langle T\,A_q(\tau)A_{-q}\rangle$ with $A_q = b_q + b^\dagger_{-q}$ has the free form $D_0 = 2\omega_q/((i\nu)^2 - \omega_q^2)$. The electron–hole bubble is its self-energy; within RPA (summing all bubble chains, Chapter 17),

$$
D^{-1}(q,i\nu) = D_0^{-1} - g_q^2\,\Pi(q,i\nu), \qquad \Pi(q,0) = -2\chi_0(q,T),
$$

where $\Pi$ is the density–density bubble including the spin sum. The static pole is at

$$
\frac{\Omega_q^2 - \omega_q^2}{2\omega_q} = g_q^2\,\Pi(q,0)
\quad\Longrightarrow\quad
\boxed{\;\Omega_q^2 = \omega_q^2\left[1 - \frac{4g_q^2}{\omega_q}\chi_0(q,T)\right]\;} \tag{19.11}
$$

The renormalised frequency dips where $\chi_0$ peaks — at $2k_F$ — and reaches zero exactly at the mean-field $T_P$ of Eq. (19.10). In 1D the dip deepens logarithmically on cooling; in 3D, $\chi_0(q)$ has only a log singularity in its *derivative* at $q = 2k_F$, so the phonon dispersion shows a kink: this is the effect Kohn predicted (Kohn, 1959) and inelastic neutron and x-ray scattering detect.

The lab computes Eq. (19.11) with $\omega_q = \omega_D\vert\sin(q/2)\vert$ and a coupling chosen so that $T_P = 0.05t$. Figure 19.1 (right panel) shows the softening sharpening into a cusp at $q = \pi$ as $T\to T_P$.

![Peierls chain: energy gain, self-consistent gap, Kohn anomaly](../figures/ch19/peierls_chain.png)

*Figure 19.1 — Left: exact electronic energy gain of the dimerised chain against the asymptotic law (19.5). Centre: the self-consistent full gap $2\Delta = 4t\delta^*$ against the weak-coupling formula (19.6) (straight line on a log scale versus $1/\lambda$); deviations appear for $\lambda\gtrsim 0.2$. Right: RPA phonon dispersion (19.11) at several temperatures; the dip at $2k_F=\pi$ goes to zero at $T_P = 0.05t$.*

!!! example "Kagome check"
    In CsV3Sb5 density-functional phonon calculations find unstable (imaginary-frequency) modes at the M and L points of the hexagonal zone in the undistorted structure (Tan et al., 2021), and inelastic x-ray studies have looked for the corresponding softening. Whether the measured softening is a sharp Kohn anomaly or a broad, coupling-driven one — like 2H-NbSe2 — is exactly the nesting-versus-coupling question of Section 19.1, and the answer bears on whether the CDW is "electronically driven". Treat any single-probe statement with care.

## 19.4 Mean-field theory of CDW and SDW in Hubbard-type models

### 19.4.1 Commensurate SDW from the Hubbard model

Take the Hubbard model $H = \sum_{\mathbf k\sigma}\varepsilon_{\mathbf k}c^\dagger_{\mathbf k\sigma}c_{\mathbf k\sigma} + U\sum_i n_{i\uparrow}n_{i\downarrow}$ on a bipartite lattice with a commensurate wavevector $\mathbf Q$ satisfying $2\mathbf Q \equiv 0$ (e.g. $(\pi,\pi)$ on the square lattice) and the collinear SDW ansatz

$$
\langle n_{i\sigma}\rangle = \frac{n}{2} + \sigma\, m\, e^{i\mathbf Q\cdot\mathbf r_i}, \qquad \sigma = \pm1 .
$$

The Hartree decoupling $n_{i\uparrow}n_{i\downarrow}\to \langle n_{i\uparrow}\rangle n_{i\downarrow} + n_{i\uparrow}\langle n_{i\downarrow}\rangle - \langle n_{i\uparrow}\rangle\langle n_{i\downarrow}\rangle$ gives, for spin $\sigma$, the potential $U\langle n_{i,-\sigma}\rangle = Un/2 - \sigma U m\,e^{i\mathbf Q\cdot\mathbf r_i}$. Since $\sum_i e^{i\mathbf Q\cdot\mathbf r_i}c^\dagger_{i\sigma}c_{i\sigma} = \sum_{\mathbf k}c^\dagger_{\mathbf k+\mathbf Q,\sigma}c_{\mathbf k\sigma}$, the mean-field Hamiltonian (dropping constants and absorbing $Un/2$ into $\mu$) is

$$
H_{\rm MF} = \sum_{\mathbf k\in{\rm RBZ},\sigma}
\begin{pmatrix} c^\dagger_{\mathbf k\sigma} & c^\dagger_{\mathbf k+\mathbf Q,\sigma}\end{pmatrix}
\begin{pmatrix}\varepsilon_{\mathbf k} & -\sigma\Delta\\ -\sigma\Delta & \varepsilon_{\mathbf k+\mathbf Q}\end{pmatrix}
\begin{pmatrix} c_{\mathbf k\sigma} \\ c_{\mathbf k+\mathbf Q,\sigma}\end{pmatrix} + N\frac{\Delta^2}{U}, \qquad \Delta = Um, \tag{19.12}
$$

where RBZ is the reduced (magnetic) zone and the last term is the double-counting constant $UN m^2$ for both spins. The quasiparticle energies are

$$
E_{\pm}(\mathbf k) = \frac{\varepsilon_{\mathbf k}+\varepsilon_{\mathbf k+\mathbf Q}}{2} \pm \sqrt{\left(\frac{\varepsilon_{\mathbf k}-\varepsilon_{\mathbf k+\mathbf Q}}{2}\right)^2 + \Delta^2}.
$$

For perfect nesting ($\varepsilon_{\mathbf k+\mathbf Q} = -\varepsilon_{\mathbf k}$, nearest-neighbour square lattice at half filling) $E_\pm = \pm E_{\mathbf k}$, $E_{\mathbf k} = \sqrt{\varepsilon_{\mathbf k}^2 + \Delta^2}$. The lower eigenvector of $\begin{pmatrix}\varepsilon & -\Delta\\ -\Delta & -\varepsilon\end{pmatrix}$ (spin up) gives $\langle c^\dagger_{\mathbf k+\mathbf Q\uparrow}c_{\mathbf k\uparrow}\rangle = \Delta/(2E_{\mathbf k})$ at $T=0$, and the self-consistency $m = \frac1N\sum_i e^{-i\mathbf Q\cdot\mathbf r_i}\langle n_{i\uparrow}\rangle = \frac{1}{N}\sum_{\mathbf k\in{\rm BZ}}\langle c^\dagger_{\mathbf k+\mathbf Q\uparrow}c_{\mathbf k\uparrow}\rangle$ becomes, at finite $T$,

$$
1 = \frac{U}{N}\sum_{\mathbf k\in{\rm BZ}}\frac{\tanh(E_{\mathbf k}/2T)}{2E_{\mathbf k}} . \tag{19.13}
$$

At $\Delta\to0$ the right-hand side is $U\chi_0(\mathbf Q,T)$, so the Néel temperature is given by the Stoner criterion at $\mathbf Q$, $U\chi_0(\mathbf Q,T_N) = 1$ — the same equation as the divergence of the RPA spin susceptibility of Chapter 17. This is general: **the linearised mean-field gap equation is the RPA instability condition**. For the square lattice at half filling the log-squared divergence of $\chi_0(\mathbf Q)$ (nesting plus van Hove singularity) gives the weak-coupling gap $\Delta\propto t\,e^{-2\pi\sqrt{t/U}}$ (Problem 19.5).

Real SDW metals: elemental Cr is the classic incommensurate SDW, with nesting between electron and hole Fermi-surface sheets and a Néel temperature of about 311 K (Fawcett, 1988); the parent compounds of the Fe-based superconductors show a stripe SDW at $(\pi,0)$ connecting hole and electron pockets (Chapter 21 discusses its nematic precursor).

### 19.4.2 CDW versus SDW: the extended Hubbard model

Add a nearest-neighbour repulsion $V\sum_{\langle ij\rangle}n_in_j$. In the RPA (or linearised mean field) the charge and spin channels decouple. For a coordination number $z$ and $V(\mathbf q) = V\sum_{\boldsymbol\delta}e^{i\mathbf q\cdot\boldsymbol\delta}$, with $V(\mathbf Q) = -zV$ at the bipartite wavevector,

$$
\chi_s(\mathbf q) = \frac{\chi_0(\mathbf q)}{1 - U\chi_0(\mathbf q)}, \qquad
\chi_c(\mathbf q) = \frac{2\chi_0(\mathbf q)}{1 + \big[U + 2V(\mathbf q)\big]\chi_0(\mathbf q)} .
$$

The SDW condition is $U\chi_0(\mathbf Q) = 1$; the CDW condition is $(2zV - U)\chi_0(\mathbf Q) = 1$. The CDW wins when $2zV - U > U$:

$$
\boxed{\;\text{CDW if } zV > U,\qquad \text{SDW if } U > zV\;} \tag{19.14}
$$

For the square lattice $z=4$ and the mean-field boundary is $U = 4V$; strong-coupling arguments give the same line to leading order (compare the energies $-J/4$ per bond of a Néel state with $J = 4t^2/U$ against the Ising-like CDW energy). An on-site attraction $U<0$ also gives a CDW (degenerate with $s$-wave superconductivity at half filling by the particle–hole transformation of [Chapter 6](ch06-hubbard-model.md)). Electron–phonon coupling enters the charge channel as a retarded attraction $-2g_{\mathbf q}^2/\omega_{\mathbf q}$ per spin pair in the static limit, which is why lattice-assisted CDWs are common and lattice-assisted SDWs are not.

## 19.5 Bond order and loop currents

### 19.5.1 Fock decoupling of a nearest-neighbour interaction

Site-centred CDW/SDW do not exhaust the particle–hole orders. The Fock (exchange) channel of $V n_in_j$ produces order *on bonds*. Using $n_in_j = \sum_{\sigma\sigma'}c^\dagger_{i\sigma}c_{i\sigma}c^\dagger_{j\sigma'}c_{j\sigma'}$ and the Wick contraction across the bond ($i\neq j$),

$$
V n_i n_j \;\xrightarrow{\rm Fock}\; -V\sum_{\sigma}\Big[\langle c^\dagger_{j\sigma}c_{i\sigma}\rangle\, c^\dagger_{i\sigma}c_{j\sigma} + \langle c^\dagger_{i\sigma}c_{j\sigma}\rangle\,c^\dagger_{j\sigma}c_{i\sigma} - \vert\langle c^\dagger_{i\sigma}c_{j\sigma}\rangle\vert^2\Big], \tag{19.15}
$$

keeping the spin-diagonal (singlet) contractions. Define the bond order parameter $\xi_{ij} = \langle c^\dagger_{j\sigma}c_{i\sigma}\rangle$ (spin independent). Comparing with the kinetic term $-t\,c^\dagger_{i\sigma}c_{j\sigma}$, the Fock term renormalises the hopping:

$$
t_{ij}\;\to\; t_{ij}^{\rm eff} = t + V\xi_{ij}. \tag{19.16}
$$

If $\xi_{ij}$ develops a spatial modulation at $\mathbf Q$, so does $t^{\rm eff}_{ij}$: a **bond-order wave**. Its real and imaginary parts behave differently under time reversal $\Theta$. Since $\Theta c_{i\sigma}\Theta^{-1} = \pm c_{i,-\sigma}$ and $\Theta$ is antiunitary, $\Theta\,\xi_{ij}\,\Theta^{-1} = \xi_{ij}^*$ for the spin-summed expectation. Therefore

- $\mathrm{Re}\,\delta\xi_{ij}$: **real bond order**, time-reversal even. It is what a lattice distortion that shortens and lengthens bonds produces as well, so electronic and phononic mechanisms cooperate in this channel.
- $\mathrm{Im}\,\xi_{ij}$: **imaginary bond order**, time-reversal odd. The bond current operator (from the continuity equation for $H = -\sum t_{ij}c^\dagger_ic_j$) is $J_{i\to j} = i\,t_{ij}\sum_\sigma(c^\dagger_{j\sigma}c_{i\sigma} - c^\dagger_{i\sigma}c_{j\sigma})$, so $\langle J_{i\to j}\rangle = -4t\,\mathrm{Im}\,\xi_{ij}$ for real $t$: a nonzero $\mathrm{Im}\,\xi$ is a static current on the bond.

Writing $t^{\rm eff}_{ij} = \vert t^{\rm eff}_{ij}\vert e^{i\varphi_{ij}}$, only the gauge-invariant fluxes $\Phi_P = \sum_{\langle ij\rangle\in P}\varphi_{ij}$ around plaquettes are physical. A loop-current state is a pattern of fluxes. Charge conservation at every site requires Kirchhoff's law for the currents; in many patterns the net flux per unit cell vanishes (as in Haldane's model of a Chern insulator without Landau levels; Haldane, 1988), so no net magnetisation need appear at the dipolar level.

Famous loop-current proposals are the staggered-flux and $d$-density-wave states of the cuprates (Affleck and Marston, 1988; Chakravarty et al., 2001), Varma's intra-unit-cell loop currents (Varma, 1997), and — the case most relevant here — the **chiral flux phase** of the kagome lattice, a 2×2 pattern of fluxes through triangles and hexagons proposed for AV3Sb5 (Feng, Jiang, Wang and Hu, 2021). A complex 3Q bond order on the kagome lattice that combines a real part (CDW) and an imaginary part (loop current) has been analysed with Landau theory (Park, Ye and Balents, 2021) and with mean field and renormalisation group methods (Denner, Thomale and Neupert, 2021).

### 19.5.2 Electron–phonon versus electronic mechanisms

| Ingredient | Phonon-driven CDW | Electronically driven density wave |
|---|---|---|
| Coupling | $-2g_{\mathbf q}^2/\omega_{\mathbf q}$ (static, attractive in charge channel) | $U$, $V$, exchange $J$; spin fluctuations |
| Channel | site or bond charge | charge, spin, bond, imaginary bond (TRSB possible) |
| Smoking guns | soft phonon (Kohn anomaly), large isotope effect, large lattice distortion | gap scale $\gg$ phonon energies, TRSB, large Coulomb $V$ needed in models |
| Momentum selection | $g_{\mathbf q}^2\chi_0(\mathbf q)/\omega_{\mathbf q}$ | $V(\mathbf q)\chi_0(\mathbf q)$, vHs sublattice structure |

In practice both are present and the question is quantitative. A useful bookkeeping is the **total charge-channel kernel** at the ordering vector, $V_{\rm eff}(\mathbf Q) = V_{\rm el}(\mathbf Q) - 2g_{\mathbf Q}^2/\omega_{\mathbf Q}$: Wannier/cRPA (Chapter 16) gives the first term, density-functional perturbation theory the second. Imaginary bond order gets *no* help from phonons at linear order, because a static lattice distortion is time-reversal even. This is one reason why, in a material with strong electron–phonon coupling, a purely imaginary order is hard to stabilise without a large electronic $V$.

## 19.6 Ginzburg–Landau theory of 3Q orders on hexagonal lattices

### 19.6.1 Order parameters at the M points

On a triangular Bravais lattice (kagome, honeycomb, triangular) with primitive vectors $\mathbf a_1 = (1,0)$, $\mathbf a_2 = (\tfrac12,\tfrac{\sqrt3}2)$ and reciprocal vectors $\mathbf b_{1,2}$ ($\mathbf a_i\cdot\mathbf b_j = 2\pi\delta_{ij}$), the three inequivalent M points are

$$
\mathbf M_1 = \tfrac12\mathbf b_1, \qquad \mathbf M_2 = \tfrac12\mathbf b_2, \qquad \mathbf M_3 = \tfrac12(\mathbf b_1+\mathbf b_2).
$$

Two facts drive everything that follows:

$$
2\mathbf M_i \equiv 0, \qquad \mathbf M_1 + \mathbf M_2 + \mathbf M_3 = \mathbf b_1 + \mathbf b_2 \equiv 0 \pmod{\text{reciprocal lattice}}. \tag{19.17}
$$

The first makes $e^{i\mathbf M_i\cdot\mathbf R} = \pm1$ real, so an order at a single M point is described by a **real** amplitude $\phi_i$ (for a real, TRS-even order) — any modulation is $\delta O(\mathbf R) = \sum_i\phi_i\,f_i\,e^{i\mathbf M_i\cdot\mathbf R}$ with a form factor $f_i$ for the sublattice or bond. The second allows a **cubic invariant**. The 2×2 superlattice contains all three $\mathbf M_i$; a state with all three amplitudes nonzero is called **3Q**, with one amplitude **1Q** (a stripe of period 2 along one direction).

**How the symmetries act.** Translations by $\mathbf a_1$ multiply $\phi_i$ by $e^{i\mathbf M_i\cdot\mathbf a_1}$: $\mathbf M_1\cdot\mathbf a_1 = \pi$, $\mathbf M_2\cdot\mathbf a_1 = 0$, $\mathbf M_3\cdot\mathbf a_1 = \pi$, so

$$
T_{\mathbf a_1}:\;(\phi_1,\phi_2,\phi_3)\to(-\phi_1,\phi_2,-\phi_3), \qquad
T_{\mathbf a_2}:\;(\phi_1,\phi_2,\phi_3)\to(\phi_1,-\phi_2,-\phi_3).
$$

The sixfold rotation permutes the M points cyclically ($\mathbf M_1\to\mathbf M_2\to\mathbf M_3$ up to reciprocal vectors, with signs that depend on the form factor and on the rotation centre). Time reversal leaves a real order invariant.

**Invariants up to fourth order.** Quadratic: $\sum_i\phi_i^2$ (one coefficient, by $C_6$). Cubic: the only candidate invariant under both translations is $\phi_1\phi_2\phi_3$ — check: $T_{\mathbf a_1}$ gives $(-1)(+1)(-1) = +1$, and $T_{\mathbf a_2}$ gives $(+1)(-1)(-1) = +1$. Quartic: $(\sum\phi_i^2)^2$ and $\sum\phi_i^4$. Hence

$$
F[\phi] = \alpha\sum_i\phi_i^2 + \beta\,\phi_1\phi_2\phi_3 + u\Big(\sum_i\phi_i^2\Big)^2 + v\sum_i\phi_i^4, \qquad \alpha = a'(T - T_0). \tag{19.18}
$$

### 19.6.2 Consequences of the cubic term

**(i) Sign selection.** In the 3Q state $\phi_1=\phi_2=\phi_3 = \phi$ (up to translation-related sign flips of two components, which leave $\phi_1\phi_2\phi_3$ unchanged), the cubic term $\beta\phi^3$ is odd in $\phi$. The states with $+\phi$ and $-\phi$ are *not* related by any symmetry and have different energies. On the kagome lattice, a 3Q real bond order with $C_6$ symmetry about a hexagon centre comes in two inequivalent versions — the **star of David** (SoD) and the **tri-hexagonal** pattern (TrH, also called inverse star of David) — which are precisely $\pm\phi$. The sign of $\beta$ picks one.

**(ii) First-order transition.** Along the 3Q direction, $f(\phi) = a\phi^2 - \vert b\vert\phi^3 + c\phi^4$ with $a = 3\alpha$, $\vert b\vert = \vert\beta\vert$ (sign of $\phi$ chosen favourably) and $c = 9u+3v>0$. The ordered minimum becomes degenerate with $\phi=0$ when $f(\phi)=0$ and $f'(\phi)=0$ at $\phi\ne0$:

$$
a - \vert b\vert\phi + c\phi^2 = 0, \qquad 2a - 3\vert b\vert\phi + 4c\phi^2 = 0 .
$$

Subtracting twice the first equation from the second gives $-\vert b\vert\phi + 2c\phi^2 = 0$, so

$$
\boxed{\;\phi_c = \frac{\vert b\vert}{2c}, \qquad a_c = \vert b\vert\phi_c - c\phi_c^2 = \frac{b^2}{4c}\;} \tag{19.19}
$$

The transition happens at $a_c>0$, *before* the quadratic coefficient changes sign, with a jump $\phi_c$. The ordered minimum first appears (superheating spinodal) when $f'(\phi)/\phi = 2a - 3\vert b\vert\phi + 4c\phi^2$ has a real root, $a^* = 9b^2/(32c)$; the disordered state stays metastable down to $a=0$ (supercooling spinodal). The lab confirms $a_c = 0.249$ (exact $0.25$) and $\phi_c = 0.502$ (exact $0.5$) for $b=-1$, $c=1$, and prints $a^* = 0.2812$.

**(iii) 3Q versus 1Q.** Without the cubic term, compare $F_{1Q} = -\alpha^2/[4(u+v)]$ with $F_{3Q} = -9\alpha^2/[4(9u+3v)] = -3\alpha^2/[4(3u+v)]$: 3Q wins if $3(u+v) > 3u + v$, i.e. $v>0$. The cubic term adds energy gain only to 3Q, so it extends the 3Q region into $v<0$. In the lab, with $\alpha = -0.2$, $\beta = -0.3$, $u = 1$, the state is 3Q for $v\ge -0.2$ and 1Q for $v\le -0.4$.

**(iv) Imaginary orders.** Let $\psi_i$ be the amplitudes of a TRS-odd (loop-current) 3Q order at the same M points. Time reversal sends $\psi_i\to-\psi_i$, so $\psi_1\psi_2\psi_3$ is forbidden, while terms with an even number of $\psi$'s survive. The allowed mixed cubic invariant is

$$
F_{\rm mix} = \gamma\big(\phi_1\psi_2\psi_3 + \phi_2\psi_3\psi_1 + \phi_3\psi_1\psi_2\big), \tag{19.20}
$$

(invariance under translations follows because the translation sign of $\psi_i$ equals that of $\phi_i$). Its consequence is striking: a loop-current state with two or three nonzero $\psi$'s acts as a *linear* field on $\phi$, so it necessarily induces a real CDW — a pure loop-current 3Q state is not stable in the presence of $\gamma$. Conversely a real 3Q CDW lowers the quadratic coefficient of the $\psi$'s and can drive a secondary TRSB transition at lower temperature. Park, Ye and Balents (2021) worked out these consequences for AV3Sb5.

!!! tip "Why the cubic term is generic"
    The microscopic origin of $\beta$ in a kagome metal is the triangle diagram: an electron at the van Hove point $\mathbf M_1$ scatters to $\mathbf M_2$ (absorbing $\phi_3$, since $\mathbf M_1 - \mathbf M_2 \equiv \mathbf M_3$), then to $\mathbf M_3$, then back to $\mathbf M_1$. With three van Hove points connected pairwise by the three ordering vectors, this loop is unavoidable, and near the vHs it is enhanced by the large density of states. The lab extracts $\beta$ directly from the odd part of the electronic energy.

## 19.7 The 2×2 charge order in AV3Sb5

### 19.7.1 What is established

The AV3Sb5 family (A = K, Rb, Cs) was introduced by Ortiz et al. (2019); CsV3Sb5 was soon shown to be a superconductor with a nontrivial band topology (Ortiz et al., 2020). The vanadium atoms form ideal kagome nets. The robust experimental facts (Neupert et al., 2022, give a review) are:

- a charge order with an in-plane 2×2 reconstruction sets in near 78 K (K), 102–104 K (Rb) and 94 K (Cs) at ambient pressure — typical values, depending somewhat on sample and probe;
- superconductivity below about 1 K (K, Rb) and about 2.5 K (Cs);
- density-functional and ARPES band structures show several van Hove singularities of the vanadium $d$ bands close to $E_F$ at the M points, of both **p-type** (the saddle-point Bloch state lives on one sublattice — "sublattice pure") and **m-type** ("sublattice mixed") character (see [Chapter 29](ch29-kagome-metals.md));
- the 2×2 order involves all three M vectors (3Q) in each layer.

The van Hove points sit at $\mathbf M_1,\mathbf M_2,\mathbf M_3$ and the differences $\mathbf M_i - \mathbf M_j \equiv \mathbf M_k$ are again M vectors: scattering between saddle points *is* scattering by the 2×2 ordering vectors. This is the basis of the electronic scenarios (Kiesel, Platt and Thomale, 2013; Wang et al., 2013, in the kagome Hubbard model at van Hove filling), in which the sublattice structure of the saddle-point states suppresses the on-site $U$ for the p-type vHs and makes the nearest-neighbour $V$ decisive.

### 19.7.2 Star of David versus tri-hexagonal

For a real 3Q bond order with $C_6$ symmetry about a hexagon centre H$_0$, the 24 bonds of the 2×2 cell fall into three classes (lab, Figure 19.2 left): the 6 bonds of H$_0$, the 12 outer bonds of the six triangles that share an edge with H$_0$ (together these 12 draw a star of David), and the 6 bonds of the two remaining triangles. The pattern must contain only M-point Fourier components. Each of the six bond types of the primitive cell appears four times in the 2×2 cell, and its four values must average to zero (no $\Gamma$ component); for the bond type "AB bond of an up-triangle" the four copies are one H$_0$ bond, two star bonds and one isolated-triangle bond. With values $(x, y, z)$ for the three classes this requires $x + 2y + z = 0$; with the $C_6$ requirement that the pattern be a single 3Q mode,

$$
(x,\,y,\,z) = (+1,\,-1,\,+1)\,\Delta. \tag{19.21}
$$

The lab checks both statements: the pattern has zero $\Gamma$ component for every bond type, and each bond type is modulated as $e^{i\mathbf M\cdot\mathbf R} = \pm1$. With $t_b = t + \Delta_b$ and $\Delta>0$ the hexagon and isolated-triangle bonds are strengthened: the strong bonds form the **tri-hexagonal** (TrH) pattern. With $\Delta<0$ the 12 star bonds are strengthened: the **star of David** (SoD). If shorter bonds mean larger hopping, these are the two lattice distortions with the same names. Density-functional calculations find both distortions below the undistorted structure in AV3Sb5, with the tri-hexagonal (inverse star of David) pattern typically reported as the lower one in plane (Tan et al., 2021).

### 19.7.3 Three-dimensional stacking

Each kagome layer can carry TrH or SoD, and the 3Q pattern in neighbouring layers can be shifted by a lattice translation, which flips the signs of two of the three $\phi_i$ (Section 19.6). Unstable phonons in DFT at both M and L ($k_z = \pi/c$) points and diffraction data indicate $c$-axis doubling in CsV3Sb5; 2×2×2 and 2×2×4 superstructures have both been reported, sometimes in the same compound under different conditions. A staggered stacking of 3Q orders generally lowers the point-group symmetry from sixfold to twofold — one candidate origin of the nematicity discussed in [Chapter 21](ch21-nematic-intertwined.md). Treat the stacking as a materials question that must be settled by diffraction on the specific samples; theory should compute the energy differences between stackings rather than assume one.

### 19.7.4 Time-reversal-symmetry breaking: a contested claim

Several experiments have been interpreted as time-reversal-symmetry breaking (TRSB) at or below the charge-order transition: an increase of the zero-field muon-spin relaxation rate (Mielke et al., 2022), a field-switchable chirality of the charge-order peaks in scanning tunnelling microscopy (Jiang et al., 2021), and some magneto-optical Kerr measurements. Other high-resolution Kerr measurements report no detectable signal, and the STM chirality has not been reproduced by every group. Loop-current (chiral flux) states are natural theoretical candidates (Section 19.5), but the honest summary at the time of writing is: **TRSB in AV3Sb5 is claimed, not established.** A theory paper should state which observable it predicts (e.g. the Kerr angle, the anomalous Hall response, the muon field distribution) and with what magnitude for realistic parameters, rather than assume TRSB.

## 19.8 Related kagome CDWs: FeGe and ScV6Sn6

**FeGe (B35 structure).** Fe kagome layers order antiferromagnetically far above room temperature (about 410 K, ferromagnetic within a layer and antiferromagnetic between layers), and a 2×2(×2) CDW appears near 100 K *inside* the magnetic phase, with an enhancement of the ordered moment at the CDW transition (Teng et al., 2022). The interplay of magnetism and charge order — the vHs of the spin-polarised bands, magnetoelastic coupling, Fe–Ge dimerisation along $c$ — is actively debated; FeGe is a natural test of whether the AV3Sb5 ideas survive in a magnetic background.

**ScV6Sn6 (HfFe6Ge6 structure).** A charge order near 92 K with a $\sqrt3\times\sqrt3\times3$ superstructure, i.e. at the K-type in-plane wavevector rather than M, was reported by Arachchige et al. (2022). The dominant displacements involve Sc and Sn along $c$ rather than the V kagome net, which suggests a lattice-driven mechanism quite different from AV3Sb5; several isostructural compounds do not show it. The contrast is instructive: a kagome net with vHs near $E_F$ is *not sufficient* for a 2×2 order.

!!! example "Kagome check"
    When you propose a model for a kagome CDW, ask three questions: (1) Does it give the correct ordering vector — M (2×2) for AV3Sb5 and FeGe, $\sqrt3\times\sqrt3$ for ScV6Sn6? (2) Does it predict the observed $c$-axis period? (3) Does its electronic structure match the vHs types near $E_F$ (p versus m)? A model that passes only (1) is not yet a model of the material.

## 19.9 Star-of-David order and Mott physics in 1T-TaS2; 2H-NbSe2

**1T-TaS2.** On cooling, the Ta triangular layers go through an incommensurate CDW (below roughly 550 K), a nearly commensurate one (below roughly 350 K), and a commensurate $\sqrt{13}\times\sqrt{13}$ order (below roughly 180–200 K on cooling, with hysteresis). In the commensurate phase thirteen Ta atoms cluster into a star of David: a central Ta, an inner ring of six and an outer ring of six. Each Ta$^{4+}$ is $5d^1$, so a star holds 13 electrons. The cluster molecular orbitals are split by the distortion; twelve electrons fill six bonding orbitals, and **one electron per star** is left in a narrow band formed by the central orbital of each star. Fazekas and Tosatti (1979) pointed out that this half-filled band is narrow (the stars are about $\sqrt{13}a\approx 12$ Å apart, so the inter-star hopping is small) while the on-star repulsion is not, hence a **Mott insulator** built on top of a CDW. The stacking of stars between layers complicates this picture: if stars dimerise along $c$, two electrons per bilayer can form a band insulator instead (Ritschel et al., 2015; Butler et al., 2020), and the nature of the insulating state may depend on the stacking. The absence of magnetic order down to low temperature motivated a spin-liquid proposal (Law and Lee, 2017; see [Chapter 24](ch24-spin-liquids.md)). Pressure or doping destroys the commensurate order and superconductivity appears (Sipos et al., 2008).

**2H-NbSe2.** A nearly commensurate 3×3 CDW near 33 K coexists with superconductivity below about 7 K. Inelastic x-ray scattering shows a soft phonon over a wide range of $\mathbf q$, with the softening controlled by the momentum dependence of the electron–phonon coupling rather than by a nesting peak in $\chi_0$ (Weber et al., 2011). It is the standard warning against reading a CDW wavevector off the Fermi surface.

## 19.10 Worked examples

!!! example "Worked example 1 — the Peierls gap of a model chain"
    A chain has $t = 1$ eV and SSH parameters giving $\lambda = 0.2$. Eq. (19.6) gives $\delta^* = (4/e)e^{-2.5} = 0.1208$ and a full gap $2\Delta = 4t\delta^* = 0.483$ eV. The exact minimisation of the elliptic-integral energy in the lab gives $\delta^* = 0.1239$ and $2\Delta = 0.495$ eV: the weak-coupling formula is within 3 % at $\lambda = 0.2$, and 0.4 % at $\lambda = 0.14$ ($\delta^* = 0.04155$ versus $0.04137$). The condensation energy per site is $(t/\pi)\delta^{*2}\approx 4.9$ meV, tiny compared with $t$ — typical of weak-coupling orders and the reason why their transition temperatures are exponentially small.

!!! example "Worked example 2 — which sign of the 3Q bond order wins, and why"
    For the nearest-neighbour kagome model at the p-type van Hove filling ($n = 5/12$ per site per spin, $E_F = 0$), the lab finds for $\Delta = \pm 0.1t$:

    | | $E(\Delta)-E(0)$ (t/site/spin) | gap at $E_F$ |
    |---|---|---|
    | SoD ($\Delta = -0.1$) | $-0.010223$ | none (metal) |
    | TrH ($\Delta = +0.1$) | $-0.013281$ | $0.416\,t$ |

    The cubic coefficient of $E_{\rm el}(\Delta)$ is $-2.56\,t$, so the cubic term favours TrH. At the m-type filling ($n=3/12$, $E_F=-2t$) the roles reverse: SoD gains $-0.004922$ and opens a $0.195\,t$ gap, TrH gains $-0.004327$ and stays metallic, and the cubic coefficient is $+0.54\,t$. The pattern is simple and worth remembering: **in this model the cubic term selects the sign that gaps the van Hove states at the Fermi level.** For a realistic multi-orbital model of AV3Sb5, with several vHs near $E_F$ and phonons, the answer must be computed (that is the research project below).

## Lab 19 — Peierls chain, kagome 2×2 bond order and the cubic Landau term

Run from the repository root:

```bash
python3 code/labs/ch19_density_waves.py
```

It takes about 30 s on one core and prints 19 "check passed" lines. The script has three parts.

**A. Peierls chain.** It evaluates the exact energy (19.4) with `scipy.special.ellipe`, checks it against a brute-force $k$ sum, checks the asymptotic law (19.5), minimises the total energy for 25 values of $\lambda$, and compares with Eq. (19.6). It then computes the Lindhard function at $q=\pi$ for $T$ from $0.4t$ to $0.0125t$ and the RPA phonon (19.11). Printed numbers:

```text
lambda = 0.140: delta* = 0.04155  (weak coupling 0.04137),  gap 2Delta = 0.16619 t
lambda = 0.200: delta* = 0.12385  (weak coupling 0.12079),  gap 2Delta = 0.49538 t
lambda = 0.300: delta* = 0.30559  (weak coupling 0.27793),  gap 2Delta = 1.22236 t
chi0(2kF, T): T=0.4: 0.3799, T=0.2: 0.4954, T=0.1: 0.6068, T=0.05: 0.7173, T=0.025: 0.8277, T=0.0125: 0.9380
d chi0(2kF)/d ln T = -0.1592;  -N(0) = -0.1592
```

Each halving of $T$ adds $N(0)\ln 2 = 0.1103$ to $\chi_0(\pi)$, as Eq. (19.2) (doubled at half filling) predicts.

**B. Kagome 2×2 bond order.** The script builds the 12-site 2×2 supercell of the scslib kagome lattice ($H = -t\sum c^\dagger c$, flat band at $+2t$, van Hove energies $0$ and $-2t$), classifies the 24 bonds by their distance from the hexagon centre H$_0$, imposes the pattern (19.21), and diagonalises the supercell Bloch Hamiltonian on a $48\times48$ grid of the reduced zone (equivalent to $96\times96$ in the primitive zone). It works at the two van Hove fillings: $n = 3/12$ per site per spin ($E_F = -2t$, m-type vHs, the Bloch state at M is shared by two sublattices) and $n = 5/12$ ($E_F = 0$, p-type vHs, the Bloch state at M sits on one sublattice). You can verify the sublattice weights yourself: `np.linalg.eigh(lat.hk(lat.hs_points['M']))` gives sublattice weights $(1,0,0)$ for the $E=0$ state and $(0,\tfrac12,\tfrac12)$ for the $E=-2t$ state; at the other two M points the $E=0$ state sits on the other two sublattices.

![2x2 bond order on kagome](../figures/ch19/kagome_2x2_bond_order.png)

*Figure 19.2 — Left: the three bond classes of the 2×2 cell around the hexagon H$_0$ (star): hexagon (blue), star (red), isolated triangles (green); the bond pattern is $(+1,-1,+1)\Delta$. Centre: electronic energy versus $\Delta$ at the two van Hove fillings; the curves are visibly asymmetric — that asymmetry is the cubic Landau term. Right: finite-temperature variational mean field at the p-type vHs with $g = 0.35t$: the order switches on discontinuously at $T_c = 0.055t$.*

![DOS with bond order](../figures/ch19/kagome_2x2_dos.png)

*Figure 19.3 — Density of states per site per spin without order and with SoD and TrH bond order $\vert\Delta\vert = 0.1t$. Dotted lines mark the two van Hove energies. TrH opens a gap at $E=0$ (p-type vHs), SoD at $E = -2t$ (m-type vHs).*

The energies and gaps at $\Delta = \pm0.1t$ and the cubic coefficients are those quoted in Worked example 2 (energies are per site *per spin*; multiply by 2 for the total). The finite-temperature mean field prints

```text
finite-T mean field (g = 0.35, mu = 0): T_c = 0.055 t, Delta*(T_c^-) = +0.0200 t, Delta*(T=0.01) = +0.0500 t
```

so the order jumps to $\Delta^* = +0.020t$ at $T_c$ (TrH, the sign selected by $c_3$) and grows to $0.050t$ at low $T$ — the discontinuity predicted by Eq. (19.19). A "gap" of $0.0009t$ is the level spacing of the finite $k$ grid, i.e. no gap. The cubic coefficient is obtained by fitting the odd part $[E(\Delta) - E(-\Delta)]/2$ for $\vert\Delta\vert\le 0.08t$ to an odd polynomial.

**C. Landau theory.** The script minimises $f = a\phi^2 + b\phi^3 + c\phi^4$ on a fine grid of $a$ and finds the jump at $a_c = 0.249$ with $\phi_c = 0.502$ (exact $0.25$ and $0.5$), then scans the quartic anisotropy $v$ of Eq. (19.18) and finds 3Q for $v\ge-0.2$, 1Q for $v\le-0.4$.

![Landau cubic](../figures/ch19/landau_cubic.png)

*Figure 19.4 — Left: $f(\phi)$ for several $a$ around $a_c = 0.25$ and the superheating spinodal $a^* = 0.28125$. Right: the minimising $\phi$ jumps at $a_c$.*

!!! tip "Try this"
    1. Add a next-nearest-neighbour hopping $t_2$ to the kagome model (`lat.shells(2)`) and follow the cubic coefficient as the p- and m-type vHs move relative to each other. Is there a filling where $c_3$ changes sign?
    2. Replace the real pattern by a purely imaginary one, $t_b = t + i\Delta s_b$, with a flux pattern that respects current conservation (start from the chiral flux phase), and verify numerically that $E(\Delta) = E(-\Delta)$ — the cubic term vanishes, as Section 19.6 says it must for a TRS-odd order.
    3. In part A, add an interchain coupling by hand (a 2D array of chains) and watch the Kohn anomaly turn from a 1D cusp into a weaker feature as nesting becomes imperfect.

## Quiz

**Q1 (single answer).** For a 1D band with an incommensurate $2k_F$, which statement about the static Lindhard function $\chi_0(q,T)$ is correct?

- **A.** It diverges as $1/T$ at $q=2k_F$.
- **B.** It diverges as $\frac{N(0)}{2}\ln(1/T)$ at $q=2k_F$.
- **C.** It is finite at $T=0$ for all $q$.
- **D.** It diverges as $N(0)\ln(1/T)$ at $q = 0$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. At $q=2k_F$ the left branch maps onto the right branch with $\varepsilon_{k+q} = -\varepsilon_k$ (perfect nesting).
    2. The summand becomes $\tanh(\varepsilon/2T)/(2\varepsilon)$, whose integral is $\ln(1.13\Lambda/T)$ — logarithmic, not $1/T$ (A false).
    3. Only one branch is nested for incommensurate $2k_F$, which gives the factor $N(0)/2$ (Eq. 19.2). At half filling both are, giving $N(0)\ln$.
    4. At $q=0$ the static $\chi_0$ is the density of states $N(0)$ (compressibility), finite (D false); C is false because of the $2k_F$ divergence.

**Q2 (multiple answers).** In the SSH model, which statements are true?

- **A.** The electronic energy gain at small dimerisation scales as $\delta^2\ln(1/\delta)$.
- **B.** A dimerised ground state exists only if $\lambda$ exceeds a threshold.
- **C.** The weak-coupling gap is $\Delta\propto e^{-1/(2\lambda)}$ with $\lambda = 2\alpha^2/(\pi tK)$ and spin-1/2 electrons.
- **D.** The condensation energy at the optimum equals $-\frac12 N(0)\Delta^2$ with $N(0)$ the DOS per spin.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: Eq. (19.5).
    2. B is false: the $\ln(1/\delta)$ beats the quadratic elastic cost for any $\lambda>0$; there is no threshold (Peierls theorem at mean-field level).
    3. C: Eq. (19.6); the factor 2 in the exponent comes from the two spin species doubling the electronic gain.
    4. D: Eq. (19.7) shows $-(t/\pi)\delta^{*2} = -\Delta^2/(4\pi t) = -\frac12\frac{1}{2\pi t}\Delta^2$.

**Q3 (single answer).** The Kohn anomaly in a 3D metal is

- **A.** a divergence of the phonon frequency at $2k_F$;
- **B.** a kink (log singularity in the slope) of the phonon dispersion at $\vert\mathbf q\vert = 2k_F$;
- **C.** a gap in the electronic spectrum at $2k_F$;
- **D.** the vanishing of the electron–phonon coupling at $2k_F$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The renormalised frequency follows $\Omega_q^2 = \omega_q^2[1 - (4g_q^2/\omega_q)\chi_0(q)]$, Eq. (19.11).
    2. In 3D the Lindhard function is continuous at $2k_F$ but its derivative has a logarithmic singularity, so $\Omega_q$ shows a kink.
    3. Only in 1D (perfect nesting) is there a deep dip that reaches zero at $T_P$. A, C, D are not what Kohn described.

**Q4 (single answer).** In the extended Hubbard model on the square lattice at half filling with weak coupling, mean field predicts a CDW rather than an SDW when

- **A.** $U > 4V$; **B.** $U < 4V$; **C.** $U < V$; **D.** never for $U>0$.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. SDW instability: $U\chi_0(\mathbf Q) = 1$.
    2. CDW instability: $(2zV - U)\chi_0(\mathbf Q) = 1$ with $z = 4$.
    3. The CDW comes first if $2zV - U > U$, i.e. $U < zV = 4V$ (Eq. 19.14).

**Q5 (multiple answers).** Which statements about bond order are true?

- **A.** A real modulation of $\xi_{ij} = \langle c^\dagger_jc_i\rangle$ preserves time reversal.
- **B.** An imaginary part of $\xi_{ij}$ corresponds to a bond current.
- **C.** A static lattice distortion couples linearly to imaginary bond order.
- **D.** Only plaquette fluxes $\sum_P\varphi_{ij}$ are gauge invariant.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: time reversal complex-conjugates $\xi_{ij}$; a real value is invariant.
    2. B: $\langle J_{i\to j}\rangle\propto \mathrm{Im}\,\xi_{ij}$ (Section 19.5.1).
    3. C is false: a static distortion is TRS-even and cannot couple linearly to a TRS-odd order.
    4. D: a gauge transformation $c_j\to e^{i\theta_j}c_j$ changes $\varphi_{ij}$ by $\theta_i - \theta_j$, which cancels around a closed loop.

**Q6 (single answer).** Why is a cubic term $\phi_1\phi_2\phi_3$ allowed in the Landau theory of a 2×2 order on the kagome lattice, but no cubic term exists for a single-$\mathbf Q$ incommensurate CDW?

- **A.** Because kagome has three sublattices.
- **B.** Because $\mathbf M_1+\mathbf M_2+\mathbf M_3$ is a reciprocal lattice vector, so the product is translation invariant.
- **C.** Because the M-point order is complex.
- **D.** Because of time-reversal symmetry.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. A product of order parameters at momenta $\mathbf Q_1,\mathbf Q_2,\mathbf Q_3$ picks up $e^{i(\mathbf Q_1+\mathbf Q_2+\mathbf Q_3)\cdot\mathbf a}$ under translation; it is invariant only if the sum is a reciprocal lattice vector.
    2. Eq. (19.17) guarantees this for the three M points, for any lattice with hexagonal symmetry — the number of sublattices is irrelevant (A false).
    3. For a single incommensurate $Q$, $3Q$ is not a reciprocal vector, so no cubic invariant exists.
    4. The M-point order is real (C false); TRS is not the reason (D false).

**Q7 (multiple answers).** Consequences of the cubic term $\beta\phi_1\phi_2\phi_3$ at mean-field level include

- **A.** a first-order transition into the 3Q state;
- **B.** inequivalent energies for $\phi$ and $-\phi$ (e.g. SoD versus TrH);
- **C.** stabilisation of 3Q over 1Q in part of the region with $v<0$;
- **D.** a divergent susceptibility at the transition.

??? success "Answer and line-by-line reasoning"
    **A, B and C.**

    1. A: Eq. (19.19), the transition occurs at $a_c = b^2/(4c) > 0$ with a jump.
    2. B: the cubic term is odd in the common amplitude.
    3. C: the cubic gain applies only to 3Q, extending its stability (lab: 3Q at $v = -0.2$).
    4. D is false: at a first-order transition the susceptibility of the disordered phase stays finite ($a_c>0$).

**Q8 (single answer).** A loop-current 3Q order $\psi_i$ coexisting with a real CDW $\phi_i$ at the same M points. Which cubic term is allowed?

- **A.** $\psi_1\psi_2\psi_3$; **B.** $\phi_1\psi_2\psi_3 + \text{cyclic}$; **C.** $\phi_1\phi_2\psi_3 + \text{cyclic}$; **D.** none.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Time reversal flips $\psi_i$, so allowed terms contain an even number of $\psi$'s.
    2. A has three (odd) and C has one (odd): forbidden.
    3. B has two and is translation invariant by Eq. (19.17): allowed (Eq. 19.20).

**Q9 (single answer).** In the commensurate phase of 1T-TaS2 the simplest explanation of the insulating behaviour is

- **A.** a band insulator from the 13-site star filling an even number of electrons;
- **B.** a Mott insulator from one electron per star in a narrow band;
- **C.** an Anderson insulator from disorder;
- **D.** a superconducting gap.

??? success "Answer and line-by-line reasoning"
    **B** (with a caveat).

    1. Thirteen $5d^1$ electrons per star; twelve fill six bonding cluster orbitals; one remains in a narrow band.
    2. A half-filled narrow band with on-star repulsion larger than the bandwidth is a Mott insulator (Fazekas and Tosatti).
    3. Caveat: dimerisation of stars along $c$ can turn it into a band insulator, so the full answer depends on stacking — but A as stated (13 is odd!) is wrong for a single layer.

**Q10 (multiple answers).** Which statements about AV3Sb5 are established (not merely claimed)?

- **A.** An in-plane 2×2 charge order appears below roughly 80–100 K.
- **B.** The charge order breaks time-reversal symmetry.
- **C.** Van Hove singularities of the V $d$ bands lie close to $E_F$ at the M points.
- **D.** Superconductivity appears at a few kelvin or below.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A, C, D are reproduced by many groups and probes.
    2. B is supported by some muSR, STM and Kerr experiments but contradicted by other high-resolution Kerr measurements: it is contested, not established.

## Practice problems

### Problem 19.1 — Lindhard function at $2k_F$  (difficulty: ★☆☆)

Derive Eq. (19.2) for incommensurate $2k_F$ and show that at half filling the result doubles. Evaluate $\chi_0(\pi,T)$ for the half-filled chain at $T = 0.05t$ using the band-edge cutoff $\Lambda\approx 2t$ and compare with the lab value $0.7173$.

??? success "Solution (line by line)"
    **Step 1.** Linearise near $\pm k_F$ and set $k = -k_F + p$; then $\varepsilon_k = -v_Fp$, $\varepsilon_{k+2k_F} = v_Fp$.

    **Step 2.** The summand of Eq. (19.1) is $[f(-v_Fp) - f(v_Fp)]/(2v_Fp) = \tanh(v_Fp/2T)/(2v_Fp)$.

    **Step 3.** $\frac{1}{N}\sum_k\to\int\frac{dp}{2\pi} = \frac{1}{2\pi v_F}\int d\varepsilon$:

    $$
    \chi_0 = \frac{1}{2\pi v_F}\int_{-\Lambda}^{\Lambda}\frac{\tanh(\varepsilon/2T)}{2\varepsilon}d\varepsilon = \frac{1}{2\pi v_F}\int_0^{\Lambda}\frac{\tanh(\varepsilon/2T)}{\varepsilon}d\varepsilon .
    $$

    **Step 4.** The BCS integral gives $\ln(2e^\gamma\Lambda/\pi T)$ for $\Lambda\gg T$. With $N(0) = 1/(\pi v_F)$,

    $$
    \boxed{\chi_0(2k_F) = \frac{N(0)}{2}\ln\frac{1.13\Lambda}{T}}
    $$

    **Step 5.** At half filling the right movers at $k_F + p$ go to $k_F + p + \pi \equiv -k_F + p$ (since $2k_F = \pi$), so they are nested too; the two contributions add: $\chi_0(\pi) = N(0)\ln(1.13\Lambda/T)$.

    **Step 6.** Numbers: $N(0) = 1/(2\pi t) = 0.159/t$; $\ln(1.13\times 2/0.05) = \ln 45.2 = 3.81$; $\chi_0\approx 0.607/t$.

    **Sanity check.** The lab gives $0.717$. The difference comes from the cutoff: the true DOS $1/(\pi\sqrt{4t^2-\varepsilon^2})$ grows towards the band edges, which a constant $N(0)$ with $\Lambda = 2t$ underestimates. The *slope* in $\ln T$ is cutoff-independent and agrees exactly ($-0.1592$).

### Problem 19.2 — Condensation energy of the Peierls state  (difficulty: ★★☆)

Starting from $e(\delta) = -\frac{4t}{\pi} - \frac{2t}{\pi}\delta^2[\ln(4/\delta)-\frac12] + \frac{t\delta^2}{\pi\lambda}$, derive Eqs. (19.6) and (19.7). For $t = 2.5$ eV and $\lambda = 0.2$ (polyacetylene-like), estimate the gap.

??? success "Solution (line by line)"
    **Step 1.** $\frac{d}{d\delta}\{\delta^2[\ln(4/\delta) - \frac12]\} = 2\delta\ln(4/\delta) - \delta - \delta = 2\delta[\ln(4/\delta) - 1]$.

    **Step 2.** $de/d\delta = -\frac{4t\delta}{\pi}[\ln(4/\delta)-1] + \frac{2t\delta}{\pi\lambda} = 0 \Rightarrow \ln(4/\delta^*) = 1 + \frac{1}{2\lambda}$.

    **Step 3.** $\delta^* = 4e^{-1}e^{-1/(2\lambda)}$, and the full gap $2\Delta = 4t\delta^*$:

    $$
    \boxed{\Delta = 2t\delta^* = \frac{8t}{e}e^{-1/(2\lambda)}}
    $$

    **Step 4.** Insert $\ln(4/\delta^*) - \frac12 = \frac12 + \frac{1}{2\lambda}$ into $e$:

    $$
    e(\delta^*) - e(0) = -\frac{2t}{\pi}\delta^{*2}\Big(\frac12 + \frac{1}{2\lambda}\Big) + \frac{t\delta^{*2}}{\pi\lambda} = -\frac{t}{\pi}\delta^{*2} = \boxed{-\frac{\Delta^2}{4\pi t}}
    $$

    **Step 5.** Numbers: $e^{-2.5} = 0.0821$; $\Delta = (8\times 2.5/2.718)\times 0.0821 = 0.604$ eV; full gap $2\Delta\approx 1.2$ eV.

    **Sanity check.** The measured optical gap of trans-polyacetylene is of order 1.5–2 eV, the right order of magnitude; mean-field SSH with $\lambda\approx0.2$ is the standard estimate. Units: eV. Limit $\lambda\to0$: $\Delta\to0$ faster than any power.

### Problem 19.3 — From SSH to Fröhlich: mean-field $T_P$ and the BCS ratio  (difficulty: ★★☆)

(a) Show that the SSH model maps onto the static Fröhlich problem with $4g_Q^2/\omega_Q = 8\alpha^2/K$ and hence $\lambda_{\rm ep} = 4g_Q^2N(0)/\omega_Q = 2\lambda$. (b) From the linearised gap equation (19.10) with constant DOS, derive $T_P = 1.13\Lambda e^{-1/\lambda_{\rm ep}}$ and, from the $T=0$ gap equation, $\Delta_0 = 2\Lambda e^{-1/\lambda_{\rm ep}}$; hence $2\Delta_0/T_P\approx3.53$.

??? success "Solution (line by line)"
    **Step 1.** In SSH the half gap is $\Delta = 2t\delta = 4\alpha u$, so $u = \Delta/(4\alpha)$.

    **Step 2.** Elastic energy per site $2Ku^2 = K\Delta^2/(8\alpha^2)$. In the Fröhlich form the static phonon costs $\omega_Q\Delta^2/(4g_Q^2)$ per site. Equating: $\omega_Q/(4g_Q^2) = K/(8\alpha^2)$, i.e. $4g_Q^2/\omega_Q = 8\alpha^2/K$.

    **Step 3.** With $N(0) = 1/(2\pi t)$: $\lambda_{\rm ep} = \frac{8\alpha^2}{K}\cdot\frac{1}{2\pi t} = \frac{4\alpha^2}{\pi tK} = 2\lambda$. So $e^{-1/\lambda_{\rm ep}} = e^{-1/(2\lambda)}$, the exponent of Eq. (19.6).

    **Step 4.** Linearised equation at half filling: $1 = \lambda_{\rm ep}\int_0^\Lambda d\varepsilon\,\tanh(\varepsilon/2T_P)/\varepsilon = \lambda_{\rm ep}\ln(1.13\Lambda/T_P)$, so $T_P = 1.13\Lambda e^{-1/\lambda_{\rm ep}}$.

    **Step 5.** At $T=0$: $1 = \lambda_{\rm ep}\int_0^\Lambda d\varepsilon/\sqrt{\varepsilon^2+\Delta_0^2} = \lambda_{\rm ep}\,\mathrm{arsinh}(\Lambda/\Delta_0)\approx\lambda_{\rm ep}\ln(2\Lambda/\Delta_0)$, so $\Delta_0 = 2\Lambda e^{-1/\lambda_{\rm ep}}$.

    **Step 6.**

    $$
    \boxed{\frac{2\Delta_0}{T_P} = \frac{4}{1.134} = 3.53}
    $$

    **Sanity check.** Same universal ratio as BCS, as expected from the identical structure of the gap equations. The prefactor $8t/e$ of Eq. (19.6) differs from $2\Lambda$ because the real band is not linear; exponents agree.

### Problem 19.4 — Size of the Kohn anomaly  (difficulty: ★★☆)

Using Eq. (19.11) with the half-filled 1D form of $\chi_0$, show that $\Omega_{2k_F}^2(T) = \omega_Q^2\lambda_{\rm ep}\ln(T/T_P)$ for $T>T_P$. If $T_P = 50$ K and the bare phonon is $\omega_Q = 10$ meV with $\lambda_{\rm ep} = 0.3$, what is $\Omega_{2k_F}$ at 100 K and at 300 K?

??? success "Solution (line by line)"
    **Step 1.** $\Omega^2 = \omega_Q^2[1 - \lambda_{\rm ep}\ln(1.13\Lambda/T)]$ with $\lambda_{\rm ep} = 4g^2N(0)/\omega_Q$.

    **Step 2.** At $T_P$ the bracket vanishes: $\lambda_{\rm ep}\ln(1.13\Lambda/T_P) = 1$.

    **Step 3.** Subtract: $1 - \lambda_{\rm ep}\ln(1.13\Lambda/T) = \lambda_{\rm ep}[\ln(1.13\Lambda/T_P) - \ln(1.13\Lambda/T)] = \lambda_{\rm ep}\ln(T/T_P)$.

    $$
    \boxed{\Omega_{2k_F}(T) = \omega_Q\sqrt{\lambda_{\rm ep}\ln(T/T_P)}}
    $$

    **Step 4.** At 100 K: $\sqrt{0.3\ln 2} = \sqrt{0.208} = 0.456$, so $\Omega = 4.6$ meV. At 300 K: $\sqrt{0.3\ln 6} = \sqrt{0.538} = 0.733$, so $\Omega = 7.3$ meV.

    **Sanity check.** $\Omega\to0$ at $T_P$ and grows only as $\sqrt{\ln T}$: the softening is visible over a decade in temperature, as in quasi-1D compounds. In real systems fluctuations broaden the mode and the true $T_P$ is lower.

### Problem 19.5 — SDW gap on the square lattice at half filling  (difficulty: ★★★)

For the nearest-neighbour square lattice the DOS per spin near the band centre is $N(\varepsilon)\approx\frac{1}{2\pi^2t}\ln\frac{16t}{\vert\varepsilon\vert}$. Use the $T=0$ gap equation (19.13) to show that for small $U$, $\Delta\simeq C\,t\,e^{-2\pi\sqrt{t/U}}$ to leading exponential accuracy.

??? success "Solution (line by line)"
    **Step 1.** Write (19.13) at $T=0$ as an energy integral over the full band: $1 = U\int d\varepsilon\,N(\varepsilon)\frac{1}{2\sqrt{\varepsilon^2+\Delta^2}}$.

    **Step 2.** The integrand is even in $\varepsilon$: $1 = U\int_0^{4t}d\varepsilon\,\frac{N(\varepsilon)}{\sqrt{\varepsilon^2+\Delta^2}}$.

    **Step 3.** The leading singular part comes from $\Delta\ll\varepsilon\ll t$, where $1/\sqrt{\varepsilon^2+\Delta^2}\approx 1/\varepsilon$ cut at $\varepsilon\sim\Delta$:

    $$
    1\approx\frac{U}{2\pi^2t}\int_{\Delta}^{16t}\frac{d\varepsilon}{\varepsilon}\ln\frac{16t}{\varepsilon} = \frac{U}{2\pi^2 t}\cdot\frac12\ln^2\frac{16t}{\Delta}.
    $$

    (Substitute $x = \ln(16t/\varepsilon)$, $dx = -d\varepsilon/\varepsilon$, so the integral is $\int_0^{\ln(16t/\Delta)}x\,dx$.)

    **Step 4.** Hence $\ln^2(16t/\Delta) = 4\pi^2t/U$, i.e. $\ln(16t/\Delta) = 2\pi\sqrt{t/U}$:

    $$
    \boxed{\Delta \simeq C\,t\,e^{-2\pi\sqrt{t/U}}}
    $$

    with $C$ of order 10 fixed by subleading terms.

    **Sanity check.** The exponent is $\propto\sqrt{t/U}$ rather than $t/U$: the van Hove log adds to the nesting log, making the instability much stronger than BCS-like. For $U = 2t$, $e^{-2\pi/\sqrt2} = 0.012$: a small but non-negligible gap, consistent with numerical mean-field results.

### Problem 19.6 — CDW versus SDW boundary  (difficulty: ★☆☆)

Derive Eq. (19.14) for a general bipartite lattice with coordination $z$. What is the mean-field boundary on the honeycomb lattice? Why does the honeycomb lattice need a finite coupling for either order at half filling, unlike the square lattice?

??? success "Solution (line by line)"
    **Step 1.** RPA spin channel: $\chi_s = \chi_0/(1 - U\chi_0)$, instability at $U\chi_0(\mathbf Q) = 1$.

    **Step 2.** Charge channel: $\chi_c = 2\chi_0/\{1 + [U + 2V(\mathbf q)]\chi_0\}$; at the staggered wavevector $V(\mathbf Q) = V\sum_{\boldsymbol\delta}e^{i\mathbf Q\cdot\boldsymbol\delta} = -zV$ because each neighbour is on the other sublattice. Instability at $(2zV - U)\chi_0(\mathbf Q) = 1$.

    **Step 3.** Since both conditions involve the same $\chi_0(\mathbf Q)$, the one with the larger coupling wins: CDW if $2zV - U > U$:

    $$
    \boxed{\text{CDW} \iff U < zV}
    $$

    **Step 4.** Honeycomb: $z = 3$, boundary $U = 3V$. (For the two-sublattice CDW on honeycomb, $\mathbf Q = 0$ with opposite sublattice signs; the same algebra holds with $\chi_0$ the staggered susceptibility.)

    **Step 5.** At half filling the honeycomb Fermi surface shrinks to Dirac points where $N(\varepsilon)\propto\vert\varepsilon\vert$, so the staggered $\chi_0$ is finite at $T=0$: both instabilities need a finite threshold.

    **Sanity check.** Square lattice: $z = 4$, $U = 4V$, as in the text; the square-lattice $\chi_0(\mathbf Q)$ diverges, so arbitrarily weak couplings order.

### Problem 19.7 — First-order 3Q transition: latent heat  (difficulty: ★★☆)

With $f = a\phi^2 - \vert b\vert\phi^3 + c\phi^4$ and $a = a'(T - T_0)$, find the transition temperature $T_c$, the jump $\phi_c$, the entropy jump $\Delta s$ and the latent heat per unit volume. Evaluate for $a' = 1$, $\vert b\vert = 1$, $c = 1$, $T_0 = 1$ (dimensionless).

??? success "Solution (line by line)"
    **Step 1.** From Eq. (19.19): $a_c = b^2/(4c)$, so $T_c = T_0 + b^2/(4a'c)$, and $\phi_c = \vert b\vert/(2c)$.

    **Step 2.** Entropy density $s = -\partial f/\partial T$. In the ordered phase $f_{\min}(T)$ depends on $T$ only through $a$ and $\phi(T)$; at the minimum $\partial f/\partial\phi = 0$, so $\partial f_{\min}/\partial T = a'\phi^2$.

    **Step 3.** Measure entropy relative to the disordered phase, whose $f = 0$ gives $s_{\rm dis} = 0$. The ordered phase has $s_{\rm ord} = -a'\phi_c^2$, hence $\Delta s = s_{\rm dis} - s_{\rm ord} = a'\phi_c^2$.

    **Step 4.** Latent heat $L = T_c\Delta s$:

    $$
    \boxed{L = T_c\,a'\,\frac{b^2}{4c^2}}
    $$

    **Step 5.** Numbers: $T_c = 1 + 1/4 = 1.25$; $\phi_c = 0.5$; $\Delta s = 0.25$; $L = 0.3125$.

    **Sanity check.** $L\to0$ as $b\to0$: without the cubic term the transition is continuous. $L>0$: the ordered phase has lower entropy, as it must.

### Problem 19.8 — Translations, time reversal and the allowed cubic terms  (difficulty: ★★☆)

(a) Verify that $\mathbf M_1 + \mathbf M_2 + \mathbf M_3 = \mathbf b_1 + \mathbf b_2$ for $\mathbf M_1 = \mathbf b_1/2$, $\mathbf M_2 = \mathbf b_2/2$, $\mathbf M_3 = (\mathbf b_1+\mathbf b_2)/2$, and derive the action of $T_{\mathbf a_1}$, $T_{\mathbf a_2}$ on $(\phi_1,\phi_2,\phi_3)$. (b) Show that $\phi_1\phi_2\phi_3$ is invariant and $\phi_1^2\phi_2$ is not. (c) Show that $\psi_1\psi_2\psi_3$ is forbidden for a TRS-odd order but $\phi_1\psi_2\psi_3$ is allowed.

??? success "Solution (line by line)"
    **Step 1.** $\mathbf M_1 + \mathbf M_2 + \mathbf M_3 = \frac12\mathbf b_1 + \frac12\mathbf b_2 + \frac12(\mathbf b_1+\mathbf b_2) = \mathbf b_1+\mathbf b_2$, a reciprocal lattice vector.

    **Step 2.** $\mathbf M_1\cdot\mathbf a_1 = \pi$, $\mathbf M_2\cdot\mathbf a_1 = 0$, $\mathbf M_3\cdot\mathbf a_1 = \pi$; so $T_{\mathbf a_1}$: $(\phi_1,\phi_2,\phi_3)\to(-\phi_1,\phi_2,-\phi_3)$. Similarly $\mathbf M_1\cdot\mathbf a_2 = 0$, $\mathbf M_2\cdot\mathbf a_2 = \pi$, $\mathbf M_3\cdot\mathbf a_2 = \pi$: $T_{\mathbf a_2}$: $(\phi_1,-\phi_2,-\phi_3)$.

    **Step 3.** $\phi_1\phi_2\phi_3\to(-1)(+1)(-1)\phi_1\phi_2\phi_3$ under $T_{\mathbf a_1}$ and $(+1)(-1)(-1)$ under $T_{\mathbf a_2}$: invariant.

    **Step 4.** $\phi_1^2\phi_2\to\phi_1^2(-\phi_2)$ under $T_{\mathbf a_2}$: not invariant (its momentum $2\mathbf M_1 + \mathbf M_2 \equiv \mathbf M_2\neq0$).

    **Step 5.** Under $\Theta$: $\phi_i\to\phi_i$, $\psi_i\to-\psi_i$. Then $\psi_1\psi_2\psi_3\to-\psi_1\psi_2\psi_3$ (forbidden), while $\phi_1\psi_2\psi_3\to\phi_1\psi_2\psi_3$ (allowed). Translations act on $\psi_i$ with the same signs as on $\phi_i$ (same momenta), so Step 3 applies.

    $$
    \boxed{F_3 = \beta\,\phi_1\phi_2\phi_3 + \gamma\sum_{\rm cyc}\phi_1\psi_2\psi_3}
    $$

    **Sanity check.** A real CDW alone has a cubic term; a pure loop-current order alone has none, so its transition can be continuous at mean-field level.

### Problem 19.9 — Why the van Hove points of kagome favour 2×2 order  (difficulty: ★☆☆)

Show that the three saddle points of the kagome bands at $\mathbf M_{1,2,3}$ are connected pairwise by M vectors, and explain why a bond order at the M points can gap all three saddle points at once while a 1Q order gaps only two.

??? success "Solution (line by line)"
    **Step 1.** $\mathbf M_1 - \mathbf M_2 = \frac12(\mathbf b_1 - \mathbf b_2) = \frac12(\mathbf b_1+\mathbf b_2) - \mathbf b_2 \equiv \mathbf M_3$. Cyclically, every difference is the third M vector.

    **Step 2.** An order $\phi_3$ at $\mathbf M_3$ couples the vHs states at $\mathbf M_1$ and $\mathbf M_2$: a $2\times2$ block, which splits them.

    **Step 3.** A 1Q order (only $\phi_3$) couples $\mathbf M_1\leftrightarrow\mathbf M_2$ but leaves the vHs at $\mathbf M_3$ untouched: it remains at $E_F$.

    **Step 4.** A 3Q order couples all three into a $3\times3$ block $\begin{pmatrix}0&\phi_3&\phi_2\\\phi_3&0&\phi_1\\\phi_2&\phi_1&0\end{pmatrix}$ (up to form factors) with eigenvalues $2\phi, -\phi, -\phi$ for equal amplitudes. The trace vanishes but the spectrum is asymmetric under $\phi\to-\phi$: this is the cubic term again ($\det = 2\phi_1\phi_2\phi_3$).

    $$
    \boxed{\text{3Q splits all three vHs: } \{2\phi,-\phi,-\phi\}}
    $$

    **Sanity check.** Whether $E_F$ ends up in a gap depends on the filling relative to the split levels and on the sign of $\phi$ — exactly the asymmetry found in the lab, where the sign that gaps $E_F$ wins.

## Research project — Landau coefficients of 3Q charge order in AV3Sb5 from Wannier models: what selects star of David versus tri-hexagonal, and how first order is the transition?

!!! info "At a glance"
    **Question:** For realistic Wannier Hamiltonians of CsV3Sb5, RbV3Sb5 and KV3Sb5, what are the quadratic, cubic and quartic Landau coefficients of the real 3Q bond order (electronic part plus electron–phonon part), which sign (SoD or TrH) do they select, and how large is the predicted first-order jump? How do these change with hole doping (e.g. Sn substitution) and pressure?
    **Test beds:** kagome AV3Sb5 (A = K, Rb, Cs); controls: CsTi3Bi5 (no CDW), ScV6Sn6 ($\sqrt3\times\sqrt3$ order)
    **Methods:** DFT + Wannier90 ($d$ and Sb $p$ orbitals), supercell bond-order mean field as in Lab 19, DFPT electron–phonon couplings, cRPA for the nearest-neighbour $V$
    **Compute:** workstation to small cluster (~2–5 × 10^4 core-hours including DFPT)
    **Target journals:** Phys. Rev. B for a careful coefficient study; Phys. Rev. Lett. or npj Quantum Materials only if a sharp, testable prediction emerges (e.g. a doping-driven sign change of the cubic term with an experimental signature)

### Why it matters
The cubic term is the one coefficient of the 3Q Landau theory that decides *which* 2×2 pattern forms and *whether* the transition is first order. Phenomenological studies treat it as a free parameter; minimal-model studies compute it for nearest-neighbour kagome bands (as in Lab 19), where it is dominated by a single vHs. Real AV3Sb5 has several vHs of p and m type near $E_F$, Sb-derived pockets and strong electron–phonon coupling. A quantitative, materials-specific set of Landau coefficients with error bars would connect microscopic models to diffraction, thermodynamics and the doping/pressure phase diagrams.

### The open question (what is not known, stated precisely)
Given ab initio hoppings, ab initio electron–phonon couplings at M and L, and a cRPA estimate of $V$: (i) What are $\alpha$, $\beta$, $u$, $v$ of Eq. (19.18) for the in-plane 3Q bond order, separated into electronic and lattice contributions? (ii) Does $\beta$ change sign as the p- and m-type vHs move through $E_F$ under doping, and is that consistent with the observed evolution of the charge order? (iii) What first-order jump $\phi_c/\phi(T=0)$ and latent heat does mean field predict? Parts of this have certainly been addressed (search for Landau-theory and DFT studies of AV3Sb5 since 2021, and for doping studies of CsV3Sb5−xSnx): **search arXiv for the latest work before starting, and reformulate the question around what is genuinely missing.**

### Plan, step by step (with checkpoints and the expected numbers at each)
1. **Reproduce Lab 19.** Confirm $c_3 = -2.56t$ (p-type) and $+0.54t$ (m-type). Add NNN hopping and map $c_3$ versus filling. *Checkpoint:* $c_3$ changes sign between the two vHs fillings; your curve passes through the lab values.
2. **Wannier model.** DFT for CsV3Sb5 (experimental structure), Wannierise V $d$ + Sb $p$ (typically 15 + 18 orbitals or a reduced set). *Checkpoint:* bands within ~20 meV of DFT near $E_F$; vHs energies at M reproduced; Fermi surface including the Sb pocket at $\Gamma$.
3. **Supercell bond-order energies.** Construct the 2×2 supercell of the Wannier model; parametrise the real 3Q bond order on V–V bonds by Eq. (19.21) (plus symmetry-allowed modulations of other bonds if needed). Compute $E_{\rm el}(\Delta)$ at fixed electron count on fine $k$ grids at several small temperatures. *Checkpoint:* even part $\propto\Delta^2$ (with log corrections), odd part $\propto\Delta^3$; converge $c_3$ to better than 5 % in $k$ grid and smearing.
4. **Lattice contribution.** From DFPT, extract the force constants and electron–phonon matrix elements for the M-point breathing modes; build the lattice part of the Landau functional (quadratic stiffness, anharmonic cubic term from frozen-phonon calculations). *Checkpoint:* frozen-phonon energies of SoD and TrH distortions reproduce the DFT values of Tan et al. (2021) to within a few meV per formula unit.
5. **Combined Landau theory.** Add the electronic and lattice parts, minimise, and compute the predicted $T_c$ (mean field), jump and latent heat; propagate uncertainties from functional choice (PBE versus PBE+D3), cRPA $V$ range and smearing. *Checkpoint:* the 2×2 state is the ground state; mean-field $T_c$ will be too high — report ratios rather than absolute numbers.
6. **Trends.** Repeat for K and Rb, for hole doping (rigid band and virtual crystal), and under pressure (two or three lattice constants). *Expected:* systematic shifts of vHs relative to $E_F$, hence of $c_3$.
7. **Controls.** CsTi3Bi5 must not order; ScV6Sn6 must prefer its $\sqrt3$ order in the lattice part.

### What makes it publishable (the new result, figures the paper needs)
A table of Landau coefficients with uncertainties for the three compounds; a figure of $c_3$ versus electron count with the vHs energies marked; a phase diagram (doping or pressure) with SoD/TrH and first-order jump; a falsifiable prediction (e.g. a doping at which the in-plane pattern changes, visible in STM or x-ray intensities). Figures: Fermi surface and vHs; $E(\Delta)$ curves for both signs; Landau coefficients versus control parameter; predicted diffraction intensities.

### Risks, controls and how to know you are wrong
- *Smearing and $k$ grid* dominate the cubic term near a vHs: always show convergence and use several temperatures.
- *Double counting* between DFT phonon energies (which already contain the electronic response) and the separate electronic part: decide on one bookkeeping (e.g. bare lattice from a gapped reference, or DFT total energies only) and state it.
- *Stacking:* in-plane conclusions may change with 2×2×2 stacking; include at least one 3D calculation.
- If your model predicts an ordering vector other than M, or no instability for CsV3Sb5, it is wrong before it is interesting.

### Starting point in this repository (which lab to extend and how)
Extend `code/labs/ch19_density_waves.py`, part B: replace the scslib kagome lattice with a reader for Wannier90 `_hr.dat` files, generalise the bond-class construction (classify bonds by symmetry orbits in the 2×2 cell rather than by distance), and keep the finite-temperature free-energy machinery. Use the RPA tools of [Chapter 17](ch17-rpa-instabilities.md) to cross-check the quadratic coefficient against $1/\chi(\mathbf M)$, and [Chapter 16](ch16-ab-initio-downfolding.md) for cRPA $V$.

## Further reading

- G. Grüner, *Density Waves in Solids* (Addison-Wesley, 1994) — the standard monograph on CDW and SDW.
- G. Grüner, *Rev. Mod. Phys.* **60**, 1129 (1988); *Rev. Mod. Phys.* **66**, 1 (1994) — dynamics of CDWs and SDWs.
- R. E. Peierls, *Quantum Theory of Solids* (Oxford, 1955) — the original Peierls argument.
- W. Kohn, *Phys. Rev. Lett.* **2**, 393 (1959) — the Kohn anomaly.
- W. P. Su, J. R. Schrieffer and A. J. Heeger, *Phys. Rev. Lett.* **42**, 1698 (1979); *Phys. Rev. B* **22**, 2099 (1980) — the SSH model.
- M. D. Johannes and I. I. Mazin, *Phys. Rev. B* **77**, 165135 (2008) — when nesting is and is not the mechanism.
- F. Weber et al., *Phys. Rev. Lett.* **107**, 107403 (2011) — phonon collapse in 2H-NbSe2.
- E. Fawcett, *Rev. Mod. Phys.* **60**, 209 (1988) — SDW in chromium.
- F. D. M. Haldane, *Phys. Rev. Lett.* **61**, 2015 (1988); I. Affleck and J. B. Marston, *Phys. Rev. B* **37**, 3774 (1988); C. M. Varma, *Phys. Rev. B* **55**, 14554 (1997); S. Chakravarty, R. B. Laughlin, D. K. Morr and C. Nayak, *Phys. Rev. B* **63**, 094503 (2001) — loop currents and flux phases.
- B. R. Ortiz et al., *Phys. Rev. Materials* **3**, 094407 (2019); B. R. Ortiz et al., *Phys. Rev. Lett.* **125**, 247002 (2020) — the AV3Sb5 family.
- M. L. Kiesel, C. Platt and R. Thomale, *Phys. Rev. Lett.* **110**, 126405 (2013); W.-S. Wang, Z.-Z. Li, Y.-Y. Xiang and Q.-H. Wang, *Phys. Rev. B* **87**, 115135 (2013) — kagome Hubbard model at van Hove filling.
- H. Tan, Y. Liu, Z. Wang and B. Yan, *Phys. Rev. Lett.* **127**, 046401 (2021) — SoD and TrH distortions from DFT.
- M. M. Denner, R. Thomale and T. Neupert, *Phys. Rev. Lett.* **127**, 217601 (2021); T. Park, M. Ye and L. Balents, *Phys. Rev. B* **104**, 035142 (2021) — complex 3Q orders and Landau theory.
- X. Feng, K. Jiang, Z. Wang and J. Hu, *Science Bulletin* **66**, 1384 (2021) — chiral flux phase.
- Y.-X. Jiang et al., *Nature Materials* **20**, 1353 (2021); C. Mielke III et al., *Nature* **602**, 245 (2022) — experiments interpreted as TRSB.
- T. Neupert, M. M. Denner, J.-X. Yin, R. Thomale and M. Z. Hasan, *Nature Physics* **18**, 137 (2022) — review of charge order and superconductivity in kagome materials.
- X. Teng et al., *Nature* **609**, 490 (2022) — CDW in the kagome antiferromagnet FeGe.
- H. W. S. Arachchige et al., *Phys. Rev. Lett.* **129**, 216402 (2022) — charge order in ScV6Sn6.
- P. Fazekas and E. Tosatti, *Philos. Mag. B* **39**, 229 (1979); B. Sipos et al., *Nature Materials* **7**, 960 (2008); T. Ritschel et al., *Nature Physics* **11**, 328 (2015); C. J. Butler et al., *Nature Communications* **11**, 2477 (2020); K. T. Law and P. A. Lee, *PNAS* **114**, 6996 (2017) — 1T-TaS2.
- J. A. Wilson, F. J. Di Salvo and S. Mahajan, *Adv. Phys.* **24**, 117 (1975) — CDWs in layered dichalcogenides.
