# Chapter 30 — Moiré flat bands

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch30-moire-flat-bands/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch30-moire-flat-bands/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Build the moiré superlattice of twisted bilayer graphene (TBG) from the twist angle: moiré length, moiré Brillouin zone, number of atoms and carrier density per moiré cell.
    - Derive the Bistritzer-MacDonald (BM) continuum model from a two-centre interlayer hopping, and reduce it to a single dimensionless coupling $\alpha = w/(\hbar v k_\theta)$.
    - Derive the renormalised Dirac velocity $v^*/v = (1-3\alpha_1^2)/(1+3\alpha_0^2+3\alpha_1^2)$ line by line, and check it against exact numerics of the continuum model.
    - Understand the chiral limit, exactly flat bands at $\alpha\approx0.586$, sublattice-polarised Chern bands, fragile topology and the Wannier obstruction.
    - Survey interaction effects — correlated insulators, strong-coupling projected models, Kekulé spiral order — and the transition-metal-dichalcogenide (TMD) moiré Hubbard simulators, generalised Wigner crystals and fractional Chern insulators in twisted MoTe$_2$, stating the open points cautiously.
    - Compare moiré flat bands with the kagome flat band of [Chapter 29](ch29-kagome-metals.md).

**Prerequisites:** Chapters [1](ch01-second-quantisation.md), [2](ch02-lattices-test-beds.md), [6](ch06-hubbard-model.md), [9](ch09-mean-field.md), [16](ch16-ab-initio-downfolding.md), [29](ch29-kagome-metals.md), [31](ch31-topology-correlations.md) · **Lab:** `code/labs/ch30_moire_flat_bands.py` · **Test beds:** twisted bilayer graphene, WSe$_2$/WS$_2$ and twisted WSe$_2$ moiré Hubbard simulators, twisted MoTe$_2$; the kagome flat band as comparison

Conventions: graphene lattice constant $a = 2.46$ Å, Dirac velocity $v$ with $\hbar v\approx 6$ eV Å (values between about 5.9 and 6.6 eV Å are in use; the lab uses $6.0$), one valley ($K$) and one spin unless stated otherwise. The small rotation of the Pauli matrices by $\pm\theta/2$ is neglected throughout (standard small-angle approximation).

## 30.1 Why moiré materials

Stacking two atomically thin crystals with a small twist angle $\theta$ or a small lattice mismatch $\delta$ produces a long-wavelength interference pattern — the moiré pattern — with period $L_M\sim a/\theta$ or $a/\delta$, typically $5$–$15$ nm. Electrons then see a superlattice whose Brillouin zone is tiny ($\sim(2\pi/L_M)^2$), and the bands fold into many narrow minibands. Three facts make this a strongly correlated laboratory:

1. **Kinetic energy is tunable.** In TBG the bandwidth of the two central bands drops from hundreds of meV to a few meV near the "magic angle" $\theta\approx1.1^\circ$, while the Coulomb energy per moiré cell, $e^2/(4\pi\varepsilon_0\varepsilon L_M)$, is $\sim10$–$20$ meV. Interactions win.
2. **Density is tunable by a gate.** One electron per moiré cell corresponds to $\sim10^{12}$ cm$^{-2}$, reachable electrostatically. The whole phase diagram of a material — the analogue of chemical doping across a cuprate dome — is scanned in one device.
3. **Topology and geometry are built in.** The flat bands inherit Dirac physics from graphene and carry nontrivial (fragile) topology and nonuniform quantum geometry, which matter for which interacting states win.

Experiments on magic-angle TBG reported correlated insulating states at integer fillings of the flat bands (Cao *et al.* 2018, *Nature* **556**, 80) and superconductivity on doping them (Cao *et al.* 2018, *Nature* **556**, 43), launching the field.

## 30.2 Moiré geometry

### 30.2.1 Real space

Rotate layer 1 by $-\theta/2$ and layer 2 by $+\theta/2$. A point where the two lattices coincide repeats when the relative displacement of the two layers, $\mathbf u(\mathbf r) = (R_{\theta/2} - R_{-\theta/2})\mathbf r\approx\theta\,\hat z\times\mathbf r$, equals a lattice vector of graphene. Hence

$$
L_M = \frac{a}{2\sin(\theta/2)}\approx\frac a\theta .
\tag{30.1}
$$

Within one moiré cell the local stacking varies continuously: **AA** regions (atoms on top of atoms) at the cell corners and **AB** and **BA** (Bernal) regions in between. At $\theta = 1.05^\circ$, $L_M = 2.46\,{\rm Å}/(2\sin0.525^\circ) = 2.46/0.01833\ {\rm Å} = 134$ Å $= 13.4$ nm.

### 30.2.2 Momentum space

The Dirac points of the two layers, $\mathbf K_1 = R_{-\theta/2}\mathbf K$ and $\mathbf K_2 = R_{\theta/2}\mathbf K$, are separated by

$$
k_\theta = |\mathbf K_1 - \mathbf K_2| = 2|\mathbf K|\sin\frac\theta2,\qquad |\mathbf K| = \frac{4\pi}{3a}.
\tag{30.2}
$$

The three smallest momentum transfers connecting layer-1 to layer-2 Dirac points (one from each of the three equivalent $K$ points of graphene) are $\mathbf q_1,\mathbf q_2,\mathbf q_3$, of length $k_\theta$ and at $120^\circ$ to each other. In units of $k_\theta$ (the lab's convention)

$$
\mathbf q_1 = (0,-1),\quad\mathbf q_2 = \left(\tfrac{\sqrt3}{2},\tfrac12\right),\quad\mathbf q_3 = \left(-\tfrac{\sqrt3}2,\tfrac12\right).
\tag{30.3}
$$

The moiré reciprocal lattice is generated by $\mathbf b_1 = \mathbf q_2 - \mathbf q_1$ and $\mathbf b_2 = \mathbf q_3 - \mathbf q_1$, $|\mathbf b| = \sqrt3k_\theta$, consistent with $|\mathbf b| = 4\pi/(\sqrt3L_M)$. In the moiré Brillouin zone the layer-1 and layer-2 Dirac points become the two corners $K_m$ and $K'_m$; together with $\Gamma_m$ and $M_m$ they define the usual high-symmetry path.

### 30.2.3 Counting

A moiré cell has area $A_M = \tfrac{\sqrt3}{2}L_M^2$ and contains $2\times2(L_M/a)^2$ carbon atoms (two layers, two atoms per graphene cell). At $1.05^\circ$: $L_M/a = 54.6$, so about $11\,900$ atoms. This is why atomistic tight binding is expensive and why a continuum model is used.

**Filling.** Each moiré band holds one electron per moiré cell per spin per valley. TBG has 4 flavours (2 spins $\times$ 2 valleys) and two central bands per flavour, so the central bands hold 8 electrons per moiré cell. With charge neutrality at the centre, the filling $\nu$ (electrons per moiré cell relative to neutrality) ranges over $-4\le\nu\le4$, and

$$
n = \frac{\nu}{A_M},\qquad n_s\equiv\frac{4}{A_M}\ \ (\text{full filling of the electron-like central bands}).
\tag{30.4}
$$

At $1.05^\circ$, $A_M = 0.866\times(13.4\ {\rm nm})^2 = 155.5$ nm$^2$ and $n_s = 4/(1.555\times10^{-12}\ {\rm cm}^2) = 2.6\times10^{12}$ cm$^{-2}$.

## 30.3 The Bistritzer-MacDonald continuum model

### 30.3.1 Intralayer part

Near valley $K$ each layer is a Dirac cone centred at its own $\mathbf K_\ell$:

$$
h_\ell(\mathbf k) = \hbar v\,\boldsymbol\sigma\cdot(\mathbf k - \mathbf K_\ell),
\tag{30.5}
$$

with $\boldsymbol\sigma$ acting on the (A, B) sublattice index.

### 30.3.2 Interlayer tunnelling from a two-centre hopping

Assume the interlayer hopping between a carbon at $\mathbf r$ in layer 1 and one at $\mathbf r'$ in layer 2 depends only on the in-plane separation: $t_\perp(\mathbf r - \mathbf r')$, with Fourier transform $t_\perp(\mathbf p)$. Bloch states of layer $\ell$, sublattice $\alpha$ at momentum $\mathbf k$ are $|\mathbf k,\alpha\rangle_\ell = N^{-1/2}\sum_{\mathbf R}e^{i\mathbf k\cdot(\mathbf R+\boldsymbol\tau_\alpha)}|\mathbf R+\boldsymbol\tau_\alpha\rangle$.

**Step 1: matrix element.** Writing $t_\perp(\mathbf r) = A_c^{-1}\int\frac{d^2p}{(2\pi)^2}\cdots$ and using the Poisson sum $\sum_{\mathbf R}e^{i\mathbf p\cdot\mathbf R} = N\sum_{\mathbf G}\delta_{\mathbf p,\mathbf G}$ in each layer gives (Bistritzer and MacDonald 2011)

$$
{}_2\langle\mathbf k',\beta|H_\perp|\mathbf k,\alpha\rangle_1 = \sum_{\mathbf G_1,\mathbf G_2}\frac{t_\perp(\mathbf k+\mathbf G_1)}{A_c}\,e^{i\mathbf G_1\cdot\boldsymbol\tau_\alpha - i\mathbf G_2\cdot\boldsymbol\tau'_\beta}\,\delta_{\mathbf k+\mathbf G_1,\ \mathbf k'+\mathbf G_2},
\tag{30.6}
$$

where $\mathbf G_\ell$ are the reciprocal vectors of layer $\ell$ and $A_c$ is the graphene unit-cell area. Momentum is conserved modulo the reciprocal lattices of both layers.

**Step 2: keep three terms.** $t_\perp(\mathbf p)$ decays on the scale of the inverse interlayer distance, so for $\mathbf k$ near $\mathbf K$ only the three smallest $|\mathbf k+\mathbf G_1|\approx|\mathbf K|$ survive: $\mathbf G_1 = 0$ and the two vectors that map $\mathbf K$ onto its two equivalent corners. All three have $t_\perp(|\mathbf K|)$, defining

$$
w = \frac{t_\perp(|\mathbf K|)}{A_c}\approx 110\ {\rm meV}.
\tag{30.7}
$$

Each term transfers momentum $\mathbf q_j$ from layer 1 to layer 2 (Eq. 30.3), and the phases $e^{i\mathbf G\cdot\boldsymbol\tau}$ make each term a $2\times2$ sublattice matrix.

**Step 3: the tunnelling matrices.** With the sublattice phases worked out (and allowing different AA and AB amplitudes, see below),

$$
T_j = w_0\,\mathbb 1 + w_1\left(\cos\phi_j\,\sigma_x + \sin\phi_j\,\sigma_y\right) = \begin{pmatrix} w_0 & w_1e^{-i\phi_j}\\ w_1e^{i\phi_j} & w_0\end{pmatrix},\qquad\phi_j = \frac{2\pi(j-1)}{3}.
\tag{30.8}
$$

In the rigid model $w_0 = w_1 = w$. Lattice relaxation enlarges the energetically favourable AB/BA regions and shrinks the AA regions; since $w_0$ is the AA-type (sublattice-diagonal) and $w_1$ the AB-type tunnelling, relaxation is modelled by $w_0<w_1$, with ratios around $0.7$–$0.8$ commonly used. The lab uses $w_0/w_1 = 0.8$ as an illustrative value.

**Step 4: the continuum Hamiltonian.** In real space, $T(\mathbf r) = \sum_jT_je^{-i\mathbf q_j\cdot\mathbf r}$ and

$$
H_{\rm BM} = \begin{pmatrix} \hbar v\,\boldsymbol\sigma\cdot(-i\nabla - \mathbf K_1) & T(\mathbf r)\\ T^\dagger(\mathbf r) & \hbar v\,\boldsymbol\sigma\cdot(-i\nabla - \mathbf K_2)\end{pmatrix}.
\tag{30.9}
$$

$T(\mathbf r)$ is periodic with the moiré lattice: this is the statement that a translation-invariant (in the continuum sense) model exists even though the atomic structure is incommensurate for generic $\theta$.

### 30.3.3 Plane-wave basis and one dimensionless parameter

Measure momenta in units of $k_\theta$ and energies in units of $\hbar vk_\theta$. The basis is layer-1 states $|\mathbf k+\mathbf G,\sigma\rangle$ and layer-2 states $|\mathbf k+\mathbf G+\mathbf q_1,\sigma\rangle$ (with the layer-1 Dirac point at $k=0$, the layer-2 one at $-\mathbf q_1$); $T_j$ couples layer-1 $\mathbf p$ to layer-2 $\mathbf p+\mathbf q_j$. The Hamiltonian depends only on

$$
\alpha_1 = \frac{w_1}{\hbar vk_\theta},\qquad\alpha_0 = \frac{w_0}{\hbar vk_\theta}.
\tag{30.10}
$$

All twist-angle dependence sits in $\alpha\propto1/\theta$. Small angle = strong coupling. This scaling is exact within the model (it would be broken by the rotation of the Pauli matrices and by momentum-dependent tunnelling, both small corrections).

**Truncation.** The basis is infinite; keep $|\mathbf G|\le g_{\max}|\mathbf b|$, separately for each layer (with the layer-2 cut on $|\mathbf G+\mathbf q_1|$) so that the truncated basis is exactly $C_3$ symmetric. The lab's convergence test at $\alpha_0=\alpha_1=0.5$:

```text
gmax = 1 |b|: matrix   20; central bands at Gamma_m: [-0.10289  0.10289], at M_m: [-0.03544  0.03544]
gmax = 2 |b|: matrix   62; central bands at Gamma_m: [-0.0899  0.0899],   at M_m: [-0.02416  0.02416]
gmax = 3 |b|: matrix  134; central bands at Gamma_m: [-0.08756  0.08756], at M_m: [-0.02402  0.02402]
gmax = 4 |b|: matrix  230; central bands at Gamma_m: [-0.08755  0.08755], at M_m: [-0.02402  0.02402]
change from gmax=4 to 5: 8.61e-09; from gmax=3 to 5: 9.09e-06
```

Convergence is exponential: the tunnelling only couples nearest plane waves, and remote plane waves are at kinetic energy $\sim|\mathbf G|$ away. A matrix of size $134$ gives the flat bands to $10^{-5}\hbar vk_\theta$, i.e. well below $0.01$ meV at the magic angle. Before the coupling is turned on the lab checks that the $62$ eigenvalues at $g_{\max} = 2$ are exactly the folded cones $\pm|\mathbf k+\mathbf G|$ and $\pm|\mathbf k+\mathbf G+\mathbf q_1|$.

!!! warning "Common mistake"
    Truncating both layers with the same circle $|\mathbf G|\le G_c$ in a basis where layer 2 is shifted by $\mathbf q_1$. The basis is then not $C_3$ symmetric, the Dirac points at $K_m$ and $K'_m$ split or shift slightly, and velocities extracted by finite differences become unreliable. Truncate each layer around its own Dirac point.

![BM bands](../figures/ch30/bm_bands.png)

*Lab figure: BM bands along $K_m$-$\Gamma_m$-$M_m$-$K'_m$ for $\alpha = 0.3$ and $0.5$ ($w_0=w_1$), for $\alpha_1 = 0.6$ with $w_0/w_1 = 0.8$, and in the chiral limit at $\alpha = 0.586$. The two central bands (red) flatten dramatically; in the chiral case they are flat on the scale of the figure.*

## 30.4 The renormalised Dirac velocity

### 30.4.1 Derivation

Work in units $\hbar vk_\theta = 1$, $|\mathbf q_j| = 1$. Take the layer-1 Dirac state at small $\mathbf k$ and couple it to the three nearest layer-2 plane waves at $\mathbf k+\mathbf q_j$ (the "first shell"). The Hamiltonian of this 8-dimensional problem is

$$
H = \begin{pmatrix}\boldsymbol\sigma\cdot\mathbf k & T_1 & T_2 & T_3\\ T_1^\dagger & h_1 & 0 & 0\\ T_2^\dagger & 0 & h_2 & 0\\ T_3^\dagger & 0 & 0 & h_3\end{pmatrix},\qquad h_j = \boldsymbol\sigma\cdot(\mathbf k+\mathbf q_j).
$$

**Step 1: effective Hamiltonian.** For eigenvalues $E\ll1$, eliminate the layer-2 components $\psi_j = (E - h_j)^{-1}T_j^\dagger\psi_0\approx -h_j^{-1}T_j^\dagger\psi_0$:

$$
H_{\rm eff}\psi_0 = \Big(\boldsymbol\sigma\cdot\mathbf k - \sum_jT_jh_j^{-1}T_j^\dagger\Big)\psi_0,\qquad\langle\psi|\psi\rangle = \psi_0^\dagger\Big(1 + \sum_jT_jh_j^{-2}T_j^\dagger\Big)\psi_0 .
\tag{30.11}
$$

The eigenvalue problem is $H_{\rm eff}\psi_0 = E\,\mathcal N\psi_0$ with $\mathcal N$ the norm matrix.

**Step 2: expand $h_j^{-1}$.** For a 2D Dirac operator $(\boldsymbol\sigma\cdot\mathbf p)^{-1} = \boldsymbol\sigma\cdot\mathbf p/|\mathbf p|^2$. With $\mathbf p = \mathbf q_j+\mathbf k$ and $|\mathbf q_j| = 1$:

$$
h_j^{-1}\approx\boldsymbol\sigma\cdot\mathbf q_j + \boldsymbol\sigma\cdot\mathbf l_j,\qquad\mathbf l_j = \mathbf k - 2(\mathbf k\cdot\mathbf q_j)\mathbf q_j .
$$

**Step 3: three identities.** Let $\mathbf n_j = (\cos\phi_j,\sin\phi_j)$, so $T_j = w_0 + w_1\boldsymbol\sigma\cdot\mathbf n_j$ (Hermitian). From Eq. (30.3), $\mathbf q_1 = (0,-1)\perp\mathbf n_1 = (1,0)$ and similarly $\mathbf q_j\perp\mathbf n_j$ for all $j$. Also $\sum_j\mathbf n_j = \sum_j\mathbf q_j = 0$ and $\sum_j n_j^an_j^b = \sum_jq_j^aq_j^b = \tfrac32\delta^{ab}$. We need $(\boldsymbol\sigma\cdot\mathbf a)(\boldsymbol\sigma\cdot\mathbf b) = \mathbf a\cdot\mathbf b + i\sigma_z(\mathbf a\times\mathbf b)$, which implies

$$
(\boldsymbol\sigma\cdot\mathbf n)(\boldsymbol\sigma\cdot\mathbf a)(\boldsymbol\sigma\cdot\mathbf n) = 2(\mathbf n\cdot\mathbf a)\,\boldsymbol\sigma\cdot\mathbf n - \boldsymbol\sigma\cdot\mathbf a\quad(|\mathbf n| = 1),
\qquad\{\boldsymbol\sigma\cdot\mathbf a,\boldsymbol\sigma\cdot\mathbf n\} = 2\,\mathbf a\cdot\mathbf n .
$$

**Step 4: the Dirac point stays at $E=0$.** The $k$-independent term is $\sum_jT_j(\boldsymbol\sigma\cdot\mathbf q_j)T_j$. Its $w_0^2$ part is $\sum_j\boldsymbol\sigma\cdot\mathbf q_j = 0$; its $w_0w_1$ part is $\sum_j\{\boldsymbol\sigma\cdot\mathbf q_j,\boldsymbol\sigma\cdot\mathbf n_j\} = 2\sum_j\mathbf q_j\cdot\mathbf n_j = 0$; its $w_1^2$ part is $\sum_j[2(\mathbf n_j\cdot\mathbf q_j)\boldsymbol\sigma\cdot\mathbf n_j - \boldsymbol\sigma\cdot\mathbf q_j] = 0$. So no gap and no shift.

**Step 5: linear term.** $\sum_jT_j(\boldsymbol\sigma\cdot\mathbf l_j)T_j$:

* $w_0^2$: $\sum_j\boldsymbol\sigma\cdot\mathbf l_j = 3\boldsymbol\sigma\cdot\mathbf k - 2\cdot\tfrac32\boldsymbol\sigma\cdot\mathbf k = 0$.
* $w_0w_1$: $2\sum_j\mathbf l_j\cdot\mathbf n_j = 2\sum_j\mathbf k\cdot\mathbf n_j = 0$ (using $\mathbf q_j\cdot\mathbf n_j = 0$).
* $w_1^2$: $\sum_j[2(\mathbf n_j\cdot\mathbf l_j)\boldsymbol\sigma\cdot\mathbf n_j - \boldsymbol\sigma\cdot\mathbf l_j] = 2\sum_j(\mathbf n_j\cdot\mathbf k)\boldsymbol\sigma\cdot\mathbf n_j - 0 = 3\,\boldsymbol\sigma\cdot\mathbf k$.

So $H_{\rm eff} = (1 - 3\alpha_1^2)\,\boldsymbol\sigma\cdot\mathbf k$ (restoring $\alpha_1 = w_1$ in these units).

**Step 6: norm.** At $\mathbf k = 0$, $h_j^{-2} = 1$ and $\sum_jT_j^2 = \sum_j(w_0^2 + w_1^2 + 2w_0w_1\boldsymbol\sigma\cdot\mathbf n_j) = 3(w_0^2+w_1^2)$. Therefore $\mathcal N = 1 + 3(\alpha_0^2+\alpha_1^2)$ and

$$
\boxed{\frac{v^*}{v} = \frac{1 - 3\alpha_1^2}{1 + 3\alpha_0^2 + 3\alpha_1^2}}
\tag{30.12}
$$

The velocity vanishes at $\alpha_1 = 1/\sqrt3\approx0.577$: the BM estimate of the **first magic angle**. Two remarks: (i) only $w_1$ (AB tunnelling) reduces the velocity in the numerator, while $w_0$ only renormalises the weight; (ii) the result is correct to $O(\alpha^2)$, because the second shell of plane waves enters at fourth order.

### 30.4.2 Check against numerics

The lab extracts the *signed* velocity from the full continuum model (degenerate perturbation theory within the two zero modes at $K_m$, verified against finite differences):

```text
 alpha   v*/v (w0=w1)  BM formula   v*/v (w0=0)  formula(w0=0)
 0.125   +0.8666       +0.8714      +0.9102       +0.9104
 0.250   +0.5469       +0.5909      +0.6824       +0.6842
 0.375   +0.2279       +0.3136      +0.4041       +0.4066
 0.500   +0.0486       +0.1000      +0.1470       +0.1429
 0.625   -0.0035       -0.0514      -0.0589       -0.0791
 0.750   -0.0199       -0.1571      -0.2139       -0.2558
v*_num - v*_BM: alpha=0.05 -> -1.45e-04, alpha=0.10 -> -2.12e-03, ratio 14.6 (alpha^4 scaling predicts 16)
first zero of v*: numerics alpha = 0.6059 (w0=w1), 0.5858 (w0=0); BM formula: 1/sqrt3 = 0.5774
```

Three observations. (1) The error of Eq. (30.12) scales as $\alpha^4$ (ratio $14.6$ on doubling $\alpha$, $\alpha^4$ predicts $16$), confirming that the formula is exact to second order. (2) In the chiral limit $w_0 = 0$ the formula is remarkably accurate up to $\alpha\approx0.5$; for $w_0 = w_1$ it overestimates the velocity at intermediate $\alpha$. (3) The first zero of the numerical velocity is at $\alpha = 0.606$ for $w_0=w_1$ and $0.586$ for $w_0=0$, close to but not equal to $1/\sqrt3$; the chiral value coincides with the exact magic value of Sec. 30.5.

![Velocity renormalisation](../figures/ch30/bm_velocity.png)

### 30.4.3 Magic angle in degrees

Setting $\alpha_1 = 1/\sqrt3$: $k_\theta = \sqrt3w_1/(\hbar v)$, and $\theta = 2\arcsin[k_\theta/(2|\mathbf K|)]$. With $w_1 = 110$ meV and $\hbar v = 6.0$ eV Å: $k_\theta = 0.03175$ Å$^{-1}$, $|\mathbf K| = 1.703$ Å$^{-1}$, $\theta = 1.069^\circ$ — the lab prints the same number. Since $\theta\propto w_1/(\hbar v)$, a 10% uncertainty in either parameter moves the magic angle by about $0.1^\circ$.

## 30.5 Flat bands and the chiral limit

### 30.5.1 Bandwidth versus twist angle

The lab computes the width $W$ of the two central bands (top of the upper minus bottom of the lower) on a $k$ path, in physical units:

```text
theta = 0.700 deg: alpha1 = 0.881, W(w0/w1=0.8) =   23.73 meV, W(chiral) =   75.13 meV
theta = 0.880 deg: alpha1 = 0.701, W(w0/w1=0.8) =    8.61 meV, W(chiral) =   43.16 meV
theta = 0.970 deg: alpha1 = 0.636, W(w0/w1=0.8) =   22.81 meV, W(chiral) =   21.82 meV
theta = 1.060 deg: alpha1 = 0.582, W(w0/w1=0.8) =    2.72 meV, W(chiral) =    1.81 meV
theta = 1.150 deg: alpha1 = 0.536, W(w0/w1=0.8) =   20.29 meV, W(chiral) =   27.12 meV
theta = 1.330 deg: alpha1 = 0.464, W(w0/w1=0.8) =   71.88 meV, W(chiral) =   81.17 meV
theta = 1.600 deg: alpha1 = 0.386, W(w0/w1=0.8) =  156.95 meV, W(chiral) =  167.46 meV
bandwidth minimum: theta = 1.060 deg (w0/w1 = 0.8), 1.060 deg (chiral); min W = 2.72 meV, 1.812 meV
```

The bandwidth drops by a factor of 60 between $1.6^\circ$ and $1.06^\circ$, with a sharp minimum on the $0.03^\circ$ grid of the scan. With realistic $w_0/w_1 = 0.8$ the minimum is a few meV, not zero; below the magic angle the bandwidth does not simply grow back monotonically (there is a second dip near $0.88^\circ$ in this parameter set), because the central bands mix with remote bands as $\alpha$ grows. Only in the chiral limit does the bandwidth vanish exactly at isolated $\alpha$.

![Bandwidth versus twist angle](../figures/ch30/bm_bandwidth_vs_theta.png)

### 30.5.2 Chiral symmetry

At $w_0 = 0$ every term of $H_{\rm BM}$ is off-diagonal in sublattice: $\boldsymbol\sigma\cdot\mathbf k$ and $T_j = w_1\boldsymbol\sigma\cdot\mathbf n_j$. Hence

$$
\{\mathcal C, H\} = 0,\qquad\mathcal C = \mathbb 1_{\rm layer}\otimes\sigma_z ,
\tag{30.13}
$$

the spectrum is symmetric about zero at every $\mathbf k$, and in the sublattice basis $(A_1,A_2,B_1,B_2)$ the Hamiltonian is $\begin{pmatrix}0 & \mathcal D^\dagger\\ \mathcal D & 0\end{pmatrix}$. Tarnopolsky, Kruchkov and Vishwanath (2019) showed that $\mathcal D$ involves only $\bar\partial = \partial_{\bar z}$ (with $z = x+iy$) plus the tunnelling potential. Zero modes of $\mathcal D$ at $K_m$ exist for every $\alpha$ (protected by $\mathcal C$ and $C_3$). The key construction:

**Step 1.** If $\psi_{K}(\mathbf r)$ is a zero mode, $\mathcal D\psi_K = 0$, then $f(z)\psi_K(\mathbf r)$ is also annihilated by $\mathcal D$ for any **holomorphic** $f$, because $\bar\partial f = 0$.

**Step 2.** A Bloch state at momentum $\mathbf k$ can be built with $f_{\mathbf k}(z)$ a ratio of Jacobi theta functions, which has the right quasi-periodicity but necessarily one pole per moiré cell (a doubly periodic-up-to-phase function cannot be entire and nonconstant).

**Step 3.** The product $f_{\mathbf k}\psi_K$ is normalisable for all $\mathbf k$ if and only if $\psi_K$ vanishes at the pole position — a specific high-symmetry point of the moiré cell. This happens at discrete $\alpha$: the **magic values** $\alpha\approx0.586$, $2.221$, ..., spaced asymptotically by about $1.5$.

At those $\alpha$ the two central bands are **exactly flat** at $E = 0$. The lab's chiral scan finds the minimum at $\alpha = 0.5860$ with residual width $8.8\times10^{-4}\hbar vk_\theta$, limited by the $\alpha$ grid spacing ($10^{-3}$) — the width grows linearly away from the magic value (e.g. $1.72\times10^{-3}$ at $0.585$, $3.47\times10^{-3}$ at $0.587$).

### 30.5.3 Sublattice-polarised Chern bands and ideal geometry

In the chiral limit the flat-band wavefunctions can be chosen to live on one sublattice ($\mathcal C = \pm1$). The sublattice-A band is built from holomorphic functions of $z$, the B band from antiholomorphic ones: they carry Chern numbers $C = \pm1$ (per valley, per spin), opposite to each other. A band whose Bloch functions are $f_{\mathbf k}(z)\times$(fixed function) is mathematically the same as the lowest Landau level in a nonuniform magnetic field: its quantum metric and Berry curvature saturate the "trace condition" $\operatorname{tr}g(\mathbf k) = |\Omega(\mathbf k)|$ (ideal or "Kähler" band). This is why fractional Chern insulators are natural candidates in such bands (Ledwith, Tarnopolsky, Khalaf and Vishwanath 2020).

## 30.6 Fragile topology and the Wannier obstruction

Away from the chiral limit the two central bands of one valley carry no Chern number in total, but they are still topological. The relevant symmetry is $C_{2z}\mathcal T$ (twofold rotation about $z$ combined with time reversal), which acts within a valley and forces the Berry curvature of a single isolated band to vanish pointwise.

1. **Wilson loops.** For the two central bands, the $C_{2z}\mathcal T$-symmetric Wilson-loop spectrum winds once across the Brillouin zone: the bands carry a nonzero **Euler class** (the real-band analogue of a Chern number for $C_{2z}\mathcal T$-symmetric pairs of bands). The two Dirac points at $K_m$ and $K'_m$ have the *same* chirality, which a two-band lattice model of $p_z$-like orbitals cannot produce.
2. **Wannier obstruction.** Consequently one cannot construct exponentially localised Wannier functions for the two central bands that respect all symmetries ($C_{2z}\mathcal T$, $C_3$ and valley U(1)) simultaneously (Po, Zou, Vishwanath and Senthil 2018; Koshino *et al.* 2018; Kang and Vafek 2018 constructed Wannier functions by giving up some symmetries).
3. **Fragile, not stable.** Adding suitable trivial bands removes the obstruction (Po *et al.* 2018; Song *et al.* 2019; Ahn, Park and Yang 2019). This is why faithful lattice models of TBG use more orbitals than bands: for example, a heavy-fermion description with localised $f$-like orbitals at AA sites hybridised with itinerant $c$ electrons (Song and Bernevig 2022) restores locality by mixing in remote bands.

!!! tip "Why this matters for correlated-electron modelling"
    A Hubbard model on the honeycomb lattice of AB/BA sites with two orbitals per site, obtained by brute-force Wannierisation of the two flat bands, either breaks a symmetry or has long-range hoppings and interactions. The fragile topology is the reason, and it is why the most successful strong-coupling treatments work directly in momentum space with the projected interaction of Sec. 30.7.

## 30.7 Interactions in magic-angle TBG

### 30.7.1 Energy scales

At $1.05^\circ$, the Coulomb energy per moiré cell is $e^2/(4\pi\varepsilon_0\varepsilon L_M) = 1.44\ {\rm eV\,nm}/(\varepsilon\times13.4\ {\rm nm}) = 107\ {\rm meV}/\varepsilon$, i.e. $\sim10$–$20$ meV for an effective dielectric constant $\varepsilon\approx5$–$10$ (hBN encapsulation plus screening by gates and remote bands). The flat-band width is a few meV. Thus $U/W\gtrsim3$: a strong-coupling problem, but one where $U$ is *not* much larger than the gap to remote bands ($\sim20$–$40$ meV in relaxed models), so remote-band screening matters — a natural place for cRPA thinking ([Chapter 16](ch16-ab-initio-downfolding.md)).

### 30.7.2 The projected Hamiltonian

Project the Coulomb interaction onto the 8 central bands (2 bands $\times$ 2 valleys $\times$ 2 spins):

$$
H_{\rm int} = \frac{1}{2A}\sum_{\mathbf q}V(\mathbf q)\,\delta\rho_{\mathbf q}\delta\rho_{-\mathbf q},\qquad\rho_{\mathbf q} = \sum_{\mathbf k,mn,f}\Lambda^f_{mn}(\mathbf k,\mathbf q)\,c^\dagger_{\mathbf k m f}c_{\mathbf k+\mathbf q,nf},
\tag{30.14}
$$

with form factors $\Lambda_{mn}(\mathbf k,\mathbf q) = \langle u_{m\mathbf k}|u_{n,\mathbf k+\mathbf q}\rangle$ (including the umklapp components from $\mathbf q$ outside the first zone), $f$ the flavour, $V(\mathbf q)$ a gate-screened Coulomb interaction (e.g. $2\pi e^2\tanh(qd)/(\varepsilon q)$ for a gate at distance $d$), and $\delta\rho$ measured from a reference density to avoid double counting the interaction already present in the BM parameters. The choice of that subtraction is a well-known source of differences between studies.

In the chiral, flat limit ($w_0 = 0$, zero dispersion) $H_{\rm int}$ has an enlarged $U(4)\times U(4)$ symmetry, and at even integer fillings Slater determinants that fill whole sublattice-polarised Chern bands are exact eigenstates under a mild "flat-metric" condition — a "generalised quantum Hall ferromagnet" (Bultinck *et al.* 2020, and work by Bernevig and collaborators). Dispersion and $w_0\neq0$ break the symmetry and select among the degenerate states.

### 30.7.3 Candidate ground states — stated cautiously

* **Kramers intervalley coherent (K-IVC) state.** Hartree-Fock of Eq. (30.14) for unstrained TBG at $\nu = \pm2$ (and neutrality) finds an order that coherently mixes the two valleys with a time-reversal-like symmetry preserved (Bultinck *et al.* 2020).
* **Incommensurate Kekulé spiral (IKS).** Realistic samples have small heterostrain ($\sim0.1$–$0.3\%$). Hartree-Fock and related studies including strain found that it destabilises the K-IVC state in favour of an intervalley-coherent state whose phase winds in space with a wave vector incommensurate with the moiré lattice, producing a Kekulé pattern on the graphene scale (Kwan *et al.* 2021). STM experiments have reported Kekulé-type patterns at several fillings, which is consistent with intervalley coherence, but the identification of a specific state is still being refined.
* **Odd fillings and Chern insulators.** At $\nu = 3$ in samples aligned with hBN (which breaks $C_{2z}$), a quantised anomalous Hall effect was observed (Serlin *et al.* 2020), and emergent ferromagnetism near three-quarters filling of the conduction flat bands, $\nu\approx3$ (Sharpe *et al.* 2019).
* **Superconductivity.** Its mechanism (phonon, fluctuation of the flavour orders, or a skyrmion-type mechanism in Chern bands) is open; pressure (Yankowitz *et al.* 2019) and screening studies probe it.

The honest summary: strong-coupling projected models give a coherent picture of the integer-filling insulators as flavour-polarised or intervalley-coherent states, with strain and dispersion deciding the details; superconductivity and the "strange metal" transport are not settled.

## 30.8 TMD moiré Hubbard simulators

### 30.8.1 Why TMDs give a Hubbard model on a triangular lattice

In semiconducting transition-metal dichalcogenides (WSe$_2$, WS$_2$, MoSe$_2$, MoTe$_2$) the valence-band maximum is at $K$ with strong spin-valley locking: a single (Kramers-paired) band near the edge with a large effective mass $m^*\approx0.4$–$0.6\,m_e$. A heterobilayer (WSe$_2$/WS$_2$, lattice mismatch $\approx4\%$) or a twisted homobilayer generates a smooth moiré potential

$$
\Delta(\mathbf r) = 2V\sum_{j=1}^3\cos(\mathbf b_j\cdot\mathbf r + \psi),
\tag{30.15}
$$

with $\mathbf b_j$ moiré reciprocal vectors at $120^\circ$, $|\mathbf b| = 4\pi/(\sqrt3L_M)$ (Wu, Lovorn, Tutuc and MacDonald 2018). Holes are trapped near the potential minima, which form a **triangular lattice** of period $L_M$. The lowest miniband is then described by

$$
H = -\sum_{ij,\sigma}t_{ij}c^\dagger_{i\sigma}c_{j\sigma} + U\sum_in_{i\uparrow}n_{i\downarrow} + \sum_{i<j}V_{ij}n_in_j,
\tag{30.16}
$$

where $\sigma$ is the spin-valley index. The Coulomb interaction is long-ranged ($V_{ij}\sim e^2/\varepsilon r_{ij}$, cut off by gates), and $U/t$ is tuned by twist angle or by the moiré period and by the dielectric environment.

### 30.8.2 Harmonic estimate

Expand Eq. (30.15) around $\mathbf r = 0$ (assuming that is a minimum, $V\cos\psi<0$ for the carriers in question). Since $\sum_j\mathbf b_j = 0$ and $\sum_jb_j^ab_j^b = \tfrac32b^2\delta^{ab}$:

$$
\Delta(\mathbf r)\approx6V\cos\psi - \tfrac32V\cos\psi\,b^2r^2\equiv\Delta_0 + \tfrac12\kappa r^2,\qquad\kappa = 3|V\cos\psi|b^2 .
\tag{30.17}
$$

A particle of mass $m^*$ has $\hbar\omega = \hbar\sqrt{\kappa/m^*}$ and oscillator length $\ell = \sqrt{\hbar/(m^*\omega)}$. The on-site repulsion of a Gaussian orbital $|\phi|^2 = e^{-r^2/\ell^2}/(\pi\ell^2)$ is

$$
U = \frac{e^2}{4\pi\varepsilon_0\varepsilon}\sqrt{\frac\pi2}\,\frac1\ell,
\tag{30.18}
$$

(derived in Problem 30.7), while $t$ decays exponentially with $(L_M/\ell)^2$. For $L_M\sim8$ nm, $U$ is tens of meV and $t$ a few meV: $U/t\sim10$ or more.

### 30.8.3 Experiments in brief

WSe$_2$/WS$_2$ shows a Mott insulator at one hole per moiré cell, with Curie-Weiss magnetic susceptibility and antiferromagnetic Weiss temperatures of tens of kelvin (Tang *et al.* 2020; Regan *et al.* 2020). Insulating states also appear at fractional fillings such as $1/3$ and $2/3$ — **generalised Wigner crystals** (Regan *et al.* 2020; Xu *et al.* 2020), the lattice analogues of Wigner crystals stabilised by the long-range $V_{ij}$. Twisted WSe$_2$ homobilayers show correlated states and, near some angles, superconductivity (Wang *et al.* 2020 for correlated phases; superconductivity reports are more recent and should be checked on arXiv).

### 30.8.4 Generalised Wigner crystals: classical limit

When $t\ll V_{ij}$ the problem is classical: place $N_e = nN$ charges on the triangular lattice to minimise $\sum V_{ij}n_in_j$. With NN repulsion only ($V_1$):

* $n = 1/3$: the $\sqrt3\times\sqrt3$ pattern puts exactly one charge on every triangle: energy zero.
* $n = 1/2$: every triangle has at least one occupied NN bond on average half the time; stripes achieve the bound $E/N = V_1/2$ (Problem 30.8).
* $n = 2/3$: the complement of $1/3$ (a honeycomb of occupied sites), $E/N = V_1$.

Longer-range $V_2$, $V_3$ lift degeneracies (e.g. among stripe states at $1/2$) and stabilise insulators at fillings like $1/4$, $2/5$; the observed set of insulating fillings is a fingerprint of the long-range interaction and of the screening by gates.

## 30.9 Fractional Chern insulators in twisted MoTe$_2$ — stated cautiously

In twisted homobilayers (MoTe$_2$, WSe$_2$) the layer degree of freedom, together with the moiré potential and interlayer tunnelling that vary in space, gives the topmost valence miniband of each valley a **Chern number** $C = \pm1$ (opposite in the two valleys, so time reversal is preserved) (Wu *et al.* 2019). Spin-valley locking means that a spontaneously valley-polarised state is a ferromagnet whose Chern band is filled or partially filled.

In 2023, four groups reported **fractional quantum anomalous Hall** (zero-field FCI) states in twisted MoTe$_2$ at twist angles of a few degrees (around $3.5^\circ$–$4^\circ$), at hole filling $\nu = -2/3$ and in some samples other fractions, using optical sensing (Cai *et al.* 2023), local compressibility (Zeng *et al.* 2023) and transport with fractionally quantised Hall resistance near $3h/2e^2$ (Park *et al.* 2023; Xu *et al.* 2023). Related fractional quantum anomalous Hall states were reported in rhombohedral pentalayer graphene aligned with hBN (Lu *et al.* 2024).

Theory had long predicted FCIs in Chern bands with nearly flat dispersion and nearly ideal quantum geometry (Neupert *et al.* 2011; Sheng *et al.* 2011; Regnault and Bernevig 2011; Tang, Mei and Wen 2011 on a kagome flat band). What is not settled: the precise continuum-model parameters of twisted MoTe$_2$ (which depend on lattice relaxation and are under active revision), the role of band mixing, the competition with charge-density-wave states at the same fillings, and the nature of states seen at other fillings. Check the latest arXiv before relying on any specific parameter set.

## 30.10 Moiré versus kagome flat bands

| | Kagome flat band ([Chapter 29](ch29-kagome-metals.md)) | Magic-angle TBG central bands |
|---|---|---|
| Origin | destructive interference on hexagons (lattice geometry) | interlayer interference of Dirac cones (moiré potential) |
| Tuning | fixed by chemistry; flatness depends on further hoppings, SOC | continuously by twist angle, pressure, strain |
| Localised states | compact localised states on single hexagons | no compact states; fragile topological obstruction |
| Band touching | quadratic touching with a dispersive band at $\Gamma$ (singular flat band) | Dirac points between the two central bands; gap to remote bands |
| Topology | NN model trivial; Chern flat band with SOC/complex hoppings | fragile (Euler class); $C = \pm1$ sublattice bands in chiral limit |
| Energy scale | flat band width $\sim$ tens of meV in FeSn, CoSn; $U\sim$ eV | width $\sim$ meV; $U\sim10$–$20$ meV |
| Filling control | chemistry/doping (hard) | gate (easy) |
| Key correlated phenomena | ferromagnetism, vHs density waves nearby (AV$_3$Sb$_5$) | correlated insulators, IVC orders, SC, Chern insulators |

The deepest common thread is **quantum geometry**: in both cases flatness alone does not decide the physics; the structure of the Bloch functions (sublattice texture at a vHs in kagome metals, holomorphic sublattice polarisation in chiral TBG) controls the form factors of the interaction and therefore which instability wins. The same projected-interaction methods apply to both.

## 30.11 Worked examples

### Worked example 1: carrier density at full filling at $1.1^\circ$

$L_M = 2.46\ {\rm Å}/(2\sin0.55^\circ) = 2.46/0.019198\ {\rm Å} = 128.1$ Å. $A_M = 0.866\times(12.81\ {\rm nm})^2 = 142.1$ nm$^2$. $n_s = 4/A_M = 4/(1.421\times10^{-12}\ {\rm cm^2}) = 2.8\times10^{12}$ cm$^{-2}$. Typical gates reach $\sim5\times10^{12}$ cm$^{-2}$, so $-4\le\nu\le4$ is accessible.

### Worked example 2: the magic angle from Eq. (30.12)

Done in Sec. 30.4.3: $1.069^\circ$ for $w_1 = 110$ meV, $\hbar v = 6.0$ eV Å. With $\hbar v = 6.6$ eV Å the same formula gives $1.069\times6.0/6.6 = 0.97^\circ$, illustrating the sensitivity.

### Worked example 3: is TBG strongly coupled?

From the lab, $W\approx2.7$ meV at $1.06^\circ$ for $w_0/w_1 = 0.8$. The Coulomb scale is $107\ {\rm meV}/\varepsilon\approx11$–$21$ meV for $\varepsilon = 5$–$10$. Ratio $U/W\approx4$–$8$: strong coupling. At $1.3^\circ$, $W\approx70$ meV and $U/W<0.3$: weak coupling. The window of strong correlations is $\pm0.1^\circ$ around the magic angle, consistent with experiment.

## Lab 30 — The Bistritzer-MacDonald model

Run from the repository root:

```bash
python3 code/labs/ch30_moire_flat_bands.py
```

The script runs in about 10 s (one core). It contains:

1. A class `BM(a0, a1, gmax)` that builds the plane-wave Hamiltonian with layer-specific, $C_3$-symmetric truncation; `bands(ks)` diagonalises along a path.
2. A $w = 0$ check (folded Dirac cones) and the truncation convergence table quoted in Sec. 30.3.3.
3. `vstar(a0, a1)`: signed Dirac velocity from degenerate perturbation theory in the two zero modes at $K_m$, cross-checked with finite differences; the comparison with Eq. (30.12) and the $\alpha^4$ error scaling (Sec. 30.4.2).
4. A chiral-limit scan locating the exactly flat band at $\alpha = 0.586$ (Sec. 30.5.2).
5. The bandwidth versus twist angle in meV for $w_1 = 110$ meV, $\hbar v = 6.0$ eV Å, $w_0/w_1\in\{0.8, 0\}$, with the minimum at $1.06^\circ$ and the BM estimate $1.069^\circ$ (Sec. 30.5.1). The values of $\hbar v$ and $w_0/w_1$ are illustrative choices within the commonly used ranges.

**Try this.**

1. Locate the second chiral magic angle: scan $\alpha$ between $2.1$ and $2.3$ with `bandwidth(0.0, a)` (you will need `gmax` of at least 5 for convergence — check).
2. Plot the sublattice polarisation $\langle\sigma_z\rangle$ of the two central bands in the chiral limit at $\alpha = 0.586$: each band should be fully polarised once you rotate within the two-band space.
3. Add a sublattice mass $\Delta\sigma_z$ to layer 1 only (alignment with hBN) and compute the Chern number of the central bands with the Fukui-Hatsugai method of [Chapter 31](ch31-topology-correlations.md).
4. Compute the form factors $\Lambda(\mathbf k,\mathbf q)$ of Eq. (30.14) for the two central bands and the Hartree potential at $\nu = 2$: the self-consistent Hartree correction is known to distort the flat bands strongly at the $\Gamma_m$ point.

## Quiz

**Q1 (single answer).** The moiré period of TBG at $\theta = 1^\circ$ is closest to:

- **A.** 1.4 nm
- **B.** 14 nm
- **C.** 140 nm
- **D.** 0.14 nm

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $L_M = a/(2\sin(\theta/2))$ with $a = 0.246$ nm.
    2. $\sin(0.5^\circ) = 0.008727$, so $L_M = 0.246/0.01745 = 14.1$ nm.

**Q2 (single answer).** In the BM model, the twist angle enters the dimensionless Hamiltonian only through:

- **A.** the number of plane waves.
- **B.** $\alpha = w/(\hbar vk_\theta)$.
- **C.** the sublattice phases $\phi_j$.
- **D.** the Fermi velocity.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. In units of $k_\theta$ and $\hbar vk_\theta$, the kinetic term is $\boldsymbol\sigma\cdot\mathbf k$ and the tunnelling is $\alpha$ times fixed matrices.
    2. The number of plane waves (A) is a numerical choice, not a parameter.

**Q3 (multiple answers).** Which are true of Eq. (30.12)?

- **A.** It vanishes at $\alpha_1 = 1/\sqrt3$.
- **B.** $w_0$ enters only through the normalisation.
- **C.** It is exact to all orders in $\alpha$.
- **D.** It is exact to order $\alpha^2$.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: numerator $1 - 3\alpha_1^2$.
    2. B: the $w_0^2$ and $w_0w_1$ linear terms cancel (Step 5), and $w_0$ appears only in $\mathcal N$.
    3. C false, D true: the lab finds an error $\propto\alpha^4$ (ratio $14.6$ on doubling $\alpha$).

**Q4 (single answer).** Why is the plane-wave truncation for the two layers chosen separately?

- **A.** To reduce the matrix size.
- **B.** To keep the truncated basis exactly $C_3$ symmetric around each layer's Dirac point.
- **C.** Because layer 2 has a different velocity.
- **D.** Because the tunnelling is layer-dependent.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Layer-2 momenta are shifted by $\mathbf q_1$; a common cut around $\mathbf k$ is not $C_3$ symmetric about the layer-2 Dirac point.
    2. Breaking $C_3$ slightly displaces Dirac points and spoils velocity extraction.

**Q5 (single answer).** In the chiral limit, the exact flatness of the central bands at the magic $\alpha$ follows from:

- **A.** perfect nesting.
- **B.** holomorphic structure: zero modes times holomorphic functions remain zero modes, and normalisability requires the $K$-point zero mode to vanish at one point.
- **C.** time-reversal symmetry.
- **D.** the absence of AA tunnelling making bands decouple.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\mathcal D$ contains only $\bar\partial$; $f(z)\psi_K$ is a zero mode for holomorphic $f$.
    2. Bloch quasi-periodicity forces a pole; cancelling it requires a zero of $\psi_K$, which happens at discrete $\alpha$.

**Q6 (multiple answers).** Fragile topology of the TBG central bands implies:

- **A.** There is no symmetric, exponentially localised two-orbital Wannier basis for them.
- **B.** The obstruction can be removed by adding trivial bands.
- **C.** Each band has a Chern number $\pm1$ even with $w_0\neq0$ and $C_{2z}\mathcal T$ unbroken.
- **D.** Lattice models faithful to all symmetries need more orbitals than the two flat bands per valley.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A, B: definition of a fragile obstruction.
    2. C: false; $C_{2z}\mathcal T$ forces zero Berry curvature per band; the Chern bands appear in the sublattice basis of the chiral limit or when $C_{2z}$ is broken.
    3. D: e.g. the heavy-fermion model with $f$ and $c$ orbitals.

**Q7 (single answer).** The filling $\nu = +2$ in TBG means:

- **A.** two electrons per graphene unit cell.
- **B.** two electrons per moiré cell added to charge neutrality.
- **C.** the central bands half-filled in total.
- **D.** two holes per moiré cell.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\nu$ counts electrons per moiré cell relative to neutrality; $-4\le\nu\le4$.
    2. Half filling of all central bands is $\nu = 0$, not C.

**Q8 (single answer).** Why does a TMD heterobilayer realise a triangular-lattice Hubbard model with a single band per site (up to spin-valley)?

- **A.** TMDs have Dirac cones.
- **B.** The valence-band edge at $K$ is spin-valley locked and the moiré potential traps carriers near minima forming a triangular lattice.
- **C.** The moiré potential has kagome symmetry.
- **D.** Interlayer tunnelling forms bonding orbitals.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. Spin-valley locking leaves one Kramers pair of bands at the edge.
    2. Minima of Eq. (30.15) form a triangular lattice with period $L_M$.

**Q9 (single answer).** At filling $n = 1/3$ on a triangular lattice with NN repulsion only, the classical ground-state energy is:

- **A.** $0$
- **B.** $V_1/3$
- **C.** $V_1/2$
- **D.** $V_1$

??? success "Answer and line-by-line reasoning"
    **A.**

    1. The $\sqrt3\times\sqrt3$ pattern occupies one of three sublattices; no two occupied sites are neighbours.
    2. Energy $0$; this is the simplest generalised Wigner crystal.

**Q10 (multiple answers).** Which statements about fractional Chern insulators in twisted MoTe$_2$ are appropriately cautious?

- **A.** Zero-field fractionally quantised anomalous Hall states were reported in 2023 by several groups.
- **B.** The continuum-model parameters of twisted MoTe$_2$ are firmly established.
- **C.** The relevant bands carry Chern numbers $\pm1$ in the two valleys.
- **D.** Competition with charge-density-wave states at the same fillings is a theoretical issue.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: Cai, Zeng, Park, Xu *et al.* 2023.
    2. B is false: parameters depend on relaxation and are actively revised.
    3. C: Wu *et al.* 2019 predicted Chern bands in twisted TMD homobilayers.
    4. D: yes.

**Q11 (single answer).** The lab's chiral bandwidth minimum is $8.8\times10^{-4}\hbar vk_\theta$, not zero, because:

- **A.** the chiral bands are not exactly flat.
- **B.** the $\alpha$ grid has spacing $10^{-3}$ and the width grows linearly away from the magic value.
- **C.** plane-wave truncation error.
- **D.** numerical noise in diagonalisation.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The widths at $0.585$ and $0.587$ are $1.7\times10^{-3}$ and $3.5\times10^{-3}$: linear in $|\alpha - \alpha^*|$, with $\alpha^*$ between grid points.
    2. Truncation error at $g_{\max}=3$ is $\sim10^{-5}$ (C is too small); D is $\sim10^{-14}$.

**Q12 (single answer).** The most important structural difference between the kagome flat band and the TBG flat bands is:

- **A.** only kagome bands are flat.
- **B.** kagome flat bands admit compact localised states, while TBG central bands carry a fragile topological obstruction to localisation.
- **C.** TBG bands are not affected by interactions.
- **D.** the kagome flat band always carries Chern number 1.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. NN kagome: hexagon states with alternating signs are exact eigenstates.
    2. TBG: Wannier obstruction (Sec. 30.6).
    3. D false: the NN kagome flat band is not a Chern band.

## Practice problems

### Problem 30.1 — Moiré numbers  (difficulty: ★☆☆)

For $\theta = 1.2^\circ$ find $L_M$, $k_\theta$, the number of carbon atoms per moiré cell and $n_s$.

??? success "Solution (line by line)"
    **Step 1.** $\sin(0.6^\circ) = 0.010472$; $L_M = 2.46/0.020944$ Å $= 117.5$ Å.

    **Step 2.** $k_\theta = 2|\mathbf K|\sin(\theta/2) = 2\times1.7028\times0.010472 = 0.03566$ Å$^{-1}$; check: $|\mathbf b| = \sqrt3k_\theta = 0.0618$ Å$^{-1}$ $= 4\pi/(\sqrt3L_M) = 12.566/203.5 = 0.0618$ Å$^{-1}$.

    **Step 3.** Atoms: $4(L_M/a)^2 = 4\times(47.75)^2 = 9120$.

    **Step 4.** $A_M = 0.866\times(11.75\ {\rm nm})^2 = 119.6$ nm$^2$; $n_s = 4/A_M = 3.3\times10^{12}$ cm$^{-2}$.

    $$
    \boxed{L_M\approx11.8\ {\rm nm},\ k_\theta\approx0.036\ {\rm Å}^{-1},\ \approx9100\ \text{atoms},\ n_s\approx3.3\times10^{12}\ {\rm cm}^{-2}}
    $$

    **Sanity check:** $n_s\propto\theta^2$: $(1.2/1.05)^2\times2.6 = 3.4\times10^{12}$, consistent.

### Problem 30.2 — The norm factor  (difficulty: ★☆☆)

Show $\sum_jT_jT_j^\dagger = 3(w_0^2+w_1^2)\mathbb 1$.

??? success "Solution (line by line)"
    **Step 1.** $T_j = w_0 + w_1\boldsymbol\sigma\cdot\mathbf n_j$ is Hermitian, so $T_jT_j^\dagger = T_j^2$.

    **Step 2.** $T_j^2 = w_0^2 + 2w_0w_1\boldsymbol\sigma\cdot\mathbf n_j + w_1^2(\boldsymbol\sigma\cdot\mathbf n_j)^2 = w_0^2 + w_1^2 + 2w_0w_1\boldsymbol\sigma\cdot\mathbf n_j$.

    **Step 3.** $\sum_j\mathbf n_j = 0$ for three unit vectors at $120^\circ$.

    $$
    \boxed{\sum_jT_jT_j^\dagger = 3(w_0^2+w_1^2)\,\mathbb 1}
    $$

    **Sanity check:** with $w_0 = w_1 = w$, $6w^2$: each of the three layer-2 states takes weight $2w^2$ per unit energy$^2$.

### Problem 30.3 — The reflection identity  (difficulty: ★★☆)

Prove $(\boldsymbol\sigma\cdot\mathbf n)(\boldsymbol\sigma\cdot\mathbf a)(\boldsymbol\sigma\cdot\mathbf n) = 2(\mathbf n\cdot\mathbf a)\boldsymbol\sigma\cdot\mathbf n - \boldsymbol\sigma\cdot\mathbf a$ for in-plane $\mathbf n$ with $|\mathbf n| = 1$, and interpret it.

??? success "Solution (line by line)"
    **Step 1.** $(\boldsymbol\sigma\cdot\mathbf a)(\boldsymbol\sigma\cdot\mathbf n) = 2\mathbf a\cdot\mathbf n - (\boldsymbol\sigma\cdot\mathbf n)(\boldsymbol\sigma\cdot\mathbf a)$ (anticommutator $= 2\mathbf a\cdot\mathbf n$).

    **Step 2.** Multiply on the left by $\boldsymbol\sigma\cdot\mathbf n$: $(\boldsymbol\sigma\cdot\mathbf n)(\boldsymbol\sigma\cdot\mathbf a)(\boldsymbol\sigma\cdot\mathbf n) = 2(\mathbf a\cdot\mathbf n)\boldsymbol\sigma\cdot\mathbf n - (\boldsymbol\sigma\cdot\mathbf n)^2\boldsymbol\sigma\cdot\mathbf a$.

    **Step 3.** $(\boldsymbol\sigma\cdot\mathbf n)^2 = |\mathbf n|^2 = 1$.

    $$
    \boxed{(\boldsymbol\sigma\cdot\mathbf n)(\boldsymbol\sigma\cdot\mathbf a)(\boldsymbol\sigma\cdot\mathbf n) = \boldsymbol\sigma\cdot\big(2(\mathbf n\cdot\mathbf a)\mathbf n - \mathbf a\big)}
    $$

    **Sanity check:** $2(\mathbf n\cdot\mathbf a)\mathbf n - \mathbf a$ is the reflection of $\mathbf a$ about the axis $\mathbf n$; for $\mathbf a = \mathbf n$ it gives $\boldsymbol\sigma\cdot\mathbf n$ back.

### Problem 30.4 — Sensitivity of the magic angle  (difficulty: ★☆☆)

Using $\alpha_1 = 1/\sqrt3$, how much does the magic angle change if $w_1$ changes from 110 to 100 meV?

??? success "Solution (line by line)"
    **Step 1.** For small angles $\theta\approx k_\theta/|\mathbf K| = \sqrt3w_1/(\hbar v|\mathbf K|)\propto w_1$.

    **Step 2.** $\theta(100) = 1.069^\circ\times100/110 = 0.972^\circ$.

    $$
    \boxed{\Delta\theta\approx-0.10^\circ}
    $$

    **Sanity check:** a 9% decrease in $w_1$ gives a 9% decrease in $\theta$, as required by $\theta\propto w_1$.

### Problem 30.5 — Chiral symmetry and the spectrum  (difficulty: ★★☆)

Show that if $\{\mathcal C,H\} = 0$ with $\mathcal C^2 = 1$, the spectrum at each $\mathbf k$ is symmetric about zero, and that zero modes can be chosen as eigenstates of $\mathcal C$.

??? success "Solution (line by line)"
    **Step 1.** If $H\psi = E\psi$ then $H(\mathcal C\psi) = -\mathcal CH\psi = -E(\mathcal C\psi)$, so $-E$ is an eigenvalue with eigenvector $\mathcal C\psi$.

    **Step 2.** On the zero-energy subspace, $\mathcal C$ maps zero modes to zero modes ($H\mathcal C\psi = -\mathcal CH\psi = 0$), so it acts within the subspace and can be diagonalised there with eigenvalues $\pm1$.

    $$
    \boxed{E\leftrightarrow-E\ \text{pairs; zero modes} = \text{sublattice-polarised states}}
    $$

    **Sanity check:** in TBG with $w_0 = 0$, $\mathcal C = \sigma_z$, so zero modes live on one sublattice — the origin of the sublattice-polarised Chern bands.

### Problem 30.6 — Coulomb versus bandwidth  (difficulty: ★☆☆)

Estimate $U/W$ at $\theta = 1.15^\circ$ from the lab, with $\varepsilon = 8$.

??? success "Solution (line by line)"
    **Step 1.** $L_M = 2.46\ {\rm Å}/(2\sin0.575^\circ) = 2.46/0.02007\ {\rm Å} = 122.6$ Å $= 12.3$ nm.

    **Step 2.** $U\sim1.44\ {\rm eV\,nm}/(8\times12.3\ {\rm nm}) = 14.6$ meV.

    **Step 3.** Lab: $W(1.15^\circ) = 20.3$ meV ($w_0/w_1 = 0.8$).

    $$
    \boxed{U/W\approx0.7}
    $$

    **Sanity check:** only $0.1^\circ$ from the minimum, the system is already at intermediate coupling: the correlated regime is narrow in angle, consistent with Worked example 3.

### Problem 30.7 — On-site $U$ of a Gaussian orbital  (difficulty: ★★☆)

Derive Eq. (30.18).

??? success "Solution (line by line)"
    **Step 1.** $U = \frac{e^2}{4\pi\varepsilon_0\varepsilon}\int d^2r\,d^2r'\frac{\rho(\mathbf r)\rho(\mathbf r')}{|\mathbf r-\mathbf r'|}$ with $\rho = e^{-r^2/\ell^2}/(\pi\ell^2)$.

    **Step 2.** Each Cartesian component of $\mathbf r$ has variance $\ell^2/2$; the difference $\mathbf s = \mathbf r-\mathbf r'$ is Gaussian with variance $\ell^2$ per component: $P(\mathbf s) = e^{-s^2/2\ell^2}/(2\pi\ell^2)$.

    **Step 3.** $\langle1/s\rangle = \int_0^\infty\frac{2\pi s\,ds}{s}\frac{e^{-s^2/2\ell^2}}{2\pi\ell^2} = \frac{1}{\ell^2}\int_0^\infty e^{-s^2/2\ell^2}ds = \frac{1}{\ell^2}\,\ell\sqrt{\frac\pi2}$.

    $$
    \boxed{U = \frac{e^2}{4\pi\varepsilon_0\varepsilon}\sqrt{\frac\pi2}\frac1\ell}
    $$

    **Sanity check:** for $\ell = 2$ nm, $\varepsilon = 5$: $U = 1.44\times1.2533/(5\times2)$ eV $= 180$ meV — large compared with a moiré hopping of a few meV, as observed in TMD moiré Mott insulators.

### Problem 30.8 — Wigner crystals at $n = 1/2$ and $2/3$  (difficulty: ★★☆)

On the triangular lattice with NN repulsion $V_1$, find the minimal classical energy per site at $n = 1/2$ and $n = 2/3$.

??? success "Solution (line by line)"
    **Step 1.** There are $2N$ elementary triangles; each NN bond belongs to exactly two triangles; each site belongs to six.

    **Step 2.** If triangle $\Delta$ has $k_\Delta$ occupied sites, it has $k_\Delta(k_\Delta-1)/2$ occupied bonds, and $E = \frac{V_1}{2}\sum_\Delta k_\Delta(k_\Delta-1)/2$.

    **Step 3.** $\sum_\Delta k_\Delta = 6nN$, so the mean is $\bar k = 3n$. $k(k-1)/2$ is convex in integer $k$; the minimum spreads $k_\Delta$ over the two integers bracketing $3n$.

    **Step 4.** $n = 1/2$: $\bar k = 3/2$, half the triangles with $k = 1$ (0 bonds), half with $k = 2$ (1 bond): $E = \frac{V_1}{2}\times N\times1 = NV_1/2$. Stripes realise it.

    **Step 5.** $n = 2/3$: $\bar k = 2$, all triangles with one bond: $E = \frac{V_1}2\times2N = NV_1$. The honeycomb pattern realises it.

    $$
    \boxed{E/N = V_1/2\ (n = 1/2),\qquad E/N = V_1\ (n = 2/3)}
    $$

    **Sanity check:** $n = 1/3$ gives $\bar k = 1$ and zero energy, the $\sqrt3\times\sqrt3$ crystal. Particle-hole: replacing $n_i\to1-n_i$ gives $E(1-n) = E(n) + V_1(3-6n)N$; for $n = 1/3$ this is $E(2/3) = NV_1$, as found.

### Problem 30.9 — Harmonic oscillator in a moiré trap  (difficulty: ★★☆)

For $|V\cos\psi| = 10$ meV, $L_M = 8$ nm and $m^* = 0.5m_e$, estimate $\hbar\omega$ and $\ell$ from Eq. (30.17).

??? success "Solution (line by line)"
    **Step 1.** $b = 4\pi/(\sqrt3\times8\ {\rm nm}) = 0.907$ nm$^{-1}$; $\kappa = 3\times10\ {\rm meV}\times0.822\ {\rm nm^{-2}} = 24.7$ meV nm$^{-2}$.

    **Step 2.** $\hbar\omega = \sqrt{\hbar^2\kappa/m^*}$; $\hbar^2/m_e = 76.2$ meV nm$^2$, so $\hbar^2/m^* = 152.4$ meV nm$^2$ and $\hbar\omega = \sqrt{152.4\times24.7}$ meV $= 61$ meV.

    **Step 3.** $\ell = \sqrt{\hbar^2/(m^*\hbar\omega)} = \sqrt{152.4/61}$ nm $= 1.58$ nm.

    $$
    \boxed{\hbar\omega\approx60\ {\rm meV},\qquad\ell\approx1.6\ {\rm nm}}
    $$

    **Sanity check:** $\ell\ll L_M$, so the orbitals are well localised and a tight-binding Hubbard description is reasonable; but the zero-point energy $\hbar\omega/2\approx30$ meV is a sizeable fraction of the well depth (at most $9|V|\approx90$ meV), so anharmonic corrections matter quantitatively.

## Research project — Remote-band screening and the selection of correlated insulators in magic-angle TBG: a cRPA + projected Hartree-Fock study

!!! info "At a glance"
    **Question:** How much do remote BM bands screen the interaction projected onto the central bands, and does a cRPA-screened, momentum-dependent interaction change which state (K-IVC, valley-polarised, Kekulé spiral) wins at $\nu = \pm2$ and $\pm3$, with and without small heterostrain?
    **Test beds:** magic-angle TBG (BM model with $w_0/w_1\in[0.6,0.9]$); optionally twisted MoTe$_2$ continuum models for the same screening question.
    **Methods:** BM continuum model (this chapter's lab), constrained RPA in the continuum (remote-band polarisation), projected self-consistent Hartree-Fock with translation-breaking (IKS-capable) ansatz, form-factor analysis.
    **Compute:** workstation to small cluster; HF on $12\times12$ $k$ meshes with 8 bands is minutes per point; cRPA polarisation on $12\times12$ meshes with $\sim100$ bands is hours.
    **Target journals:** Phys. Rev. B; Phys. Rev. Research; Phys. Rev. Lett. only if a clear, experimentally testable change of the phase diagram results.

### Why it matters

Most projected HF studies use a gate-screened Coulomb interaction with a phenomenological $\varepsilon$, and some subtraction scheme for double counting. Remote bands are only $\sim20$–$40$ meV away and screen strongly and in a momentum-dependent way. The reader's cRPA expertise translates directly: the "target space" is the 8 central bands and the "rest" is the remote BM bands plus (optionally) a model of hBN and gate screening.

### The open question

Does a consistently computed $W_{\rm cRPA}(\mathbf q)$ — with its form-factor structure — leave the HF phase diagram of Bultinck *et al.* and Kwan *et al.* qualitatively intact, or does it shift phase boundaries (e.g. the strain at which K-IVC gives way to IKS) by amounts comparable with sample variations? Some studies have computed screening by remote bands (including RPA-type calculations and self-consistent treatments); search arXiv for "twisted bilayer graphene cRPA", "remote band screening Hartree-Fock", "Kekulé spiral strain" to see what has been done before you start, and decide whether your contribution is a systematic parameter study, a new subtraction scheme, or an application to another moiré system.

### Plan, step by step

1. **Converged BM bands and form factors.** Use the lab's `BM` class with $g_{\max} = 3$ (convergence verified to $10^{-5}$), compute eigenvectors on a $12\times12$ mesh and form factors $\Lambda_{mn}(\mathbf k,\mathbf q+\mathbf G)$ for $|\mathbf G|$ up to $2|\mathbf b|$. *Checkpoint:* $\Lambda(\mathbf k, 0) = \mathbb 1$; $C_3$ symmetry of $|\Lambda|$.
2. **cRPA polarisation.** $\Pi_{\rm rest}(\mathbf q+\mathbf G,\mathbf q+\mathbf G')$ from all transitions except central-central ones, at $T = 0$ and charge neutrality. *Checkpoint:* at $w = 0$ recover the undoped-graphene polarisation $\Pi(q) = -q/(16\hbar v)$ per spin and valley in each layer.
3. **Screened interaction.** $W = [1 - V\Pi_{\rm rest}]^{-1}V$ with $V$ the gate-screened Coulomb interaction; quantify the reduction at $q\sim k_\theta$ and the local-field (off-diagonal $\mathbf G$) effects.
4. **Projected HF.** Implement HF for Eq. (30.14) with $W$ in place of $V$, allowing intervalley coherence and a spiral wave vector; benchmark with bare $V$ against published phase assignments for unstrained TBG at $\nu = -2$.
5. **Heterostrain.** Add uniform heterostrain to the BM model (strain the two layers' Dirac points and $\mathbf q_j$) and map the K-IVC/IKS boundary with $V$ and $W$.
6. **Double counting.** Compare two subtraction schemes (e.g. relative to the neutrality density matrix and to the "average" scheme) and report how much the conclusions depend on them.

### What makes it publishable

A quantified, method-transparent statement — for example "remote-band screening reduces the interaction at $q\sim k_\theta$ by a factor $X$ and moves the strain-driven K-IVC→IKS boundary from $s_1$ to $s_2$" — with all double-counting choices exposed, and a comparison with the same procedure for a second moiré system. Publication is not guaranteed; the value lies in a careful, reproducible pipeline.

### Risks, controls and how to know you are wrong

* **Control:** with bare $V$ and the same subtraction you must reproduce published HF results; otherwise there is a bug in form factors or HF.
* **Risk:** cRPA is not unique for entangled bands; TBG central bands are isolated in the BM model at $w_0/w_1\lesssim0.9$, which helps — check the gap.
* **Risk:** HF misses fluctuations; state results as mean-field phase diagrams and compare with any available DMRG or QMC benchmarks.
* **How you know you are wrong:** if screening makes the interaction *larger* at some $q$, check the sign convention of $\Pi$; if the HF ground state breaks $C_3$ at zero strain with bare $V$ at $\nu = -2$, compare with the literature before trusting it.

### Starting point in this repository

`code/labs/ch30_moire_flat_bands.py`: the `BM` class (Hamiltonian, truncation, path), `vstar` (projection onto the zero modes — the same machinery gives form factors), and `bandwidth`. The cRPA logic mirrors [Chapter 16](ch16-ab-initio-downfolding.md); the susceptibility code with form factors in [Lab 29](ch29-kagome-metals.md) (`chi0`) is a template for $\Pi_{\rm rest}$.

## Further reading

* R. Bistritzer and A. H. MacDonald, *Proc. Natl. Acad. Sci. USA* **108**, 12233 (2011) — the continuum model and magic angles.
* G. Tarnopolsky, A. J. Kruchkov and A. Vishwanath, *Phys. Rev. Lett.* **122**, 106405 (2019) — chiral limit and exact flat bands.
* Y. Cao *et al.*, *Nature* **556**, 80 (2018) — correlated insulator behaviour in magic-angle TBG.
* Y. Cao *et al.*, *Nature* **556**, 43 (2018) — unconventional superconductivity in magic-angle TBG.
* M. Yankowitz *et al.*, *Science* **363**, 1059 (2019) — tuning superconductivity by pressure.
* A. L. Sharpe *et al.*, *Science* **365**, 605 (2019) — emergent ferromagnetism near three-quarters filling.
* M. Serlin *et al.*, *Science* **367**, 900 (2020) — intrinsic quantised anomalous Hall effect.
* H. C. Po, L. Zou, A. Vishwanath and T. Senthil, *Phys. Rev. X* **8**, 031089 (2018) — Wannier obstruction and fragile topology.
* M. Koshino *et al.*, *Phys. Rev. X* **8**, 031087 (2018) — maximally localised Wannier orbitals and extended Hubbard model.
* J. Kang and O. Vafek, *Phys. Rev. X* **8**, 031088 (2018) — symmetry, Wannier states and models.
* Z. Song *et al.*, *Phys. Rev. Lett.* **123**, 036401 (2019) — all magic angles are topological.
* J. Ahn, S. Park and B.-J. Yang, *Phys. Rev. X* **9**, 021013 (2019) — fragile topology with space-time inversion.
* N. Bultinck *et al.*, *Phys. Rev. X* **10**, 031034 (2020) — ground state and hidden symmetry at even integer filling.
* Y. H. Kwan *et al.*, *Phys. Rev. X* **11**, 041063 (2021) — Kekulé spiral order.
* Z.-D. Song and B. A. Bernevig, *Phys. Rev. Lett.* **129**, 047601 (2022) — TBG as a topological heavy-fermion problem.
* P. J. Ledwith, G. Tarnopolsky, E. Khalaf and A. Vishwanath, *Phys. Rev. Research* **2**, 023237 (2020) — fractional Chern insulator in magic-angle TBG.
* F. Wu, T. Lovorn, E. Tutuc and A. H. MacDonald, *Phys. Rev. Lett.* **121**, 026402 (2018) — Hubbard model physics in TMD moiré bands.
* F. Wu, T. Lovorn, E. Tutuc, I. Martin and A. H. MacDonald, *Phys. Rev. Lett.* **122**, 086402 (2019) — topological twisted TMD homobilayers.
* Y. Tang *et al.*, *Nature* **579**, 353 (2020) — Hubbard model physics in WSe$_2$/WS$_2$.
* E. C. Regan *et al.*, *Nature* **579**, 359 (2020) — Mott and generalised Wigner crystal states.
* Y. Xu *et al.*, *Nature* **587**, 214 (2020) — correlated insulators at fractional fillings.
* L. Wang *et al.*, *Nature Mater.* **19**, 861 (2020) — correlated phases in twisted WSe$_2$.
* J. Cai *et al.*, *Nature* **622**, 63 (2023); Y. Zeng *et al.*, *Nature* **622**, 69 (2023); H. Park *et al.*, *Nature* **622**, 74 (2023); F. Xu *et al.*, *Phys. Rev. X* **13**, 031037 (2023) — fractional quantum anomalous Hall states in twisted MoTe$_2$.
* Z. Lu *et al.*, *Nature* **626**, 759 (2024) — fractional quantum anomalous Hall effect in multilayer graphene.
* T. Neupert, L. Santos, C. Chamon and C. Mudry, *Phys. Rev. Lett.* **106**, 236804 (2011); D. N. Sheng, Z.-C. Gu, K. Sun and L. Sheng, *Nature Commun.* **2**, 389 (2011); N. Regnault and B. A. Bernevig, *Phys. Rev. X* **1**, 021014 (2011) — fractional Chern insulators.
* E. Tang, J.-W. Mei and X.-G. Wen, *Phys. Rev. Lett.* **106**, 236802 (2011) — high-temperature fractional quantum Hall states (kagome flat band).
