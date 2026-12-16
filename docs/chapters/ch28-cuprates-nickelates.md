# Chapter 28 — Cuprates and nickelates

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch28-cuprates-nickelates/](https://gokaran-shukla.github.io/strongly-correlated-systems/chapters/ch28-cuprates-nickelates/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

!!! abstract "In this chapter"
    - Build the three-band (Emery) model of the CuO$_2$ plane from orbital symmetry, fix every sign by a gauge transformation, and solve its one-hole band structure analytically.
    - Derive the Zhang-Rice singlet (ZRS): its binding energy to second order, its separation from the triplet, the non-orthogonality of plaquette orbitals, and why the low-energy physics reduces to a one-band $t$-$t'$-$t''$-$U$ or $t$-$J$ model.
    - Read the cuprate phase diagram (antiferromagnet, pseudogap, $d$-wave dome, strange metal, charge order and stripes) as a set of competing instabilities of a doped charge-transfer insulator, and state carefully what numerics does and does not establish for the Hubbard model.
    - Compute Fermi surfaces across doping, locate the Lifshitz (van Hove) transition and model ARPES Fermi arcs with a phenomenological pseudogap self-energy.
    - Contrast infinite-layer (Nd,Sr)NiO$_2$ and pressurised bilayer La$_3$Ni$_2$O$_7$ with the cuprates using a bilayer two-orbital ($d_{z^2}$, $d_{x^2-y^2}$) tight-binding model, and know which claims are still contested.

**Prerequisites:** Chapters [6](ch06-hubbard-model.md), [7](ch07-strong-coupling.md), [10](ch10-exact-diagonalisation.md), [16](ch16-ab-initio-downfolding.md), [20](ch20-unconventional-sc.md), [25](ch25-mott-physics.md) · **Lab:** `code/labs/ch28_cuprates_nickelates.py` · **Test beds:** CuO$_2$ planes (La$_{2-x}$Sr$_x$CuO$_4$, YBa$_2$Cu$_3$O$_{6+\delta}$, Bi$_2$Sr$_2$CaCu$_2$O$_{8+\delta}$), infinite-layer NdNiO$_2$, bilayer La$_3$Ni$_2$O$_7$; kagome comparisons throughout

Conventions: $\hbar = k_B = 1$; lattice constant of the CuO$_2$ square lattice $a = 1$. For the three-band model we use **hole language** (the vacuum is the filled Cu $3d^{10}$ / O $2p^6$ shell, a hole on Cu is $d^9$). For one-band models we use **electron language** with $H = -\sum_{ij} t_{ij} c^\dagger_i c_j$, $t>0$, so $\varepsilon_{\mathbf k} = -2t(\cos k_x + \cos k_y) - 4t'\cos k_x\cos k_y - 2t''(\cos 2k_x + \cos 2k_y)$. Hole-doping $p$ means $n = 1-p$ electrons per Cu.

## 28.1 Why the cuprates are the reference system

High-temperature superconductivity in La$_{2-x}$Ba$_x$CuO$_4$ (Bednorz and Müller, 1986) launched the modern theory of strongly correlated electrons. Forty years on the cuprates remain the system against which every idea in this course is tested: the Hubbard and $t$-$J$ models ([Chapters 6](ch06-hubbard-model.md) and [7](ch07-strong-coupling.md)), spin-fluctuation pairing ([Chapter 20](ch20-unconventional-sc.md)), intertwined orders ([Chapter 21](ch21-nematic-intertwined.md)), strange-metal transport ([Chapter 33](ch33-transport-strange-metals.md)) and every numerical method of Part II. For a kagome researcher they matter for a second reason: the cuprates are the cleanest case where we *know* the correct minimal model (one band, near half filling, large $U$), and still the ground state was hard to pin down. Kagome metals sit at the opposite end — weak-to-intermediate coupling, several orbitals, van Hove fillings — and much of the debate there (is it nesting, is it $V$, is it phonons?) is clarified by asking what the cuprate experience teaches.

### 28.1.1 Structure and electron count

All cuprate superconductors contain CuO$_2$ planes: Cu on a square lattice, O on the bond centres. Each Cu is surrounded by four planar O at distance $\approx 1.9$ Å and, in most families, one or two apical O at a much longer distance ($\approx 2.3$–$2.8$ Å) — an elongated octahedron or a square pyramid. Between the planes sit "charge reservoir" layers (La/Sr–O, Ba–O plus Cu–O chains, Bi–O, Hg–O ...) that donate or remove electrons.

In La$_2$CuO$_4$ the formal valences are La$^{3+}$, O$^{2-}$, hence Cu$^{2+}$: configuration $3d^9$, one hole in the $d$ shell. The crystal field of the elongated octahedron splits the $e_g$ pair, and the hole sits in the highest orbital, $d_{x^2-y^2}$, whose lobes point at the planar O. Substituting Sr$^{2+}$ for La$^{3+}$ removes $x$ electrons per Cu: **hole doping** $p = x$. In Nd$_{2-x}$Ce$_x$CuO$_4$, Ce$^{4+}$ adds electrons: **electron doping**.

### 28.1.2 Charge-transfer, not Mott-Hubbard

In the Zaanen-Sawatzky-Allen language of [Chapter 25](ch25-mott-physics.md), the lowest charge excitation of the undoped plane is not $d^9 d^9 \to d^8 d^{10}$ (cost $U_d \approx 8$–$10$ eV) but $d^9 \to d^{10}\underline{L}$, moving a hole from Cu to O (cost $\Delta = \varepsilon_p - \varepsilon_d \approx 3$–$4$ eV in the hole language used below). Since $\Delta < U_d$ the parent compounds are **charge-transfer insulators** with an optical gap of about $1.5$–$2$ eV. The crucial consequence: doped holes go primarily onto **oxygen**. Any honest model must therefore start with O $2p$ orbitals, and the reduction to one band is a result, not an assumption.

## 28.2 The three-band (Emery) model

### 28.2.1 Orbitals and the Hamiltonian

Keep, per unit cell, the Cu $d_{x^2-y^2}$ orbital $d_i$ at $\mathbf R_i$ and the two O $p_\sigma$ orbitals pointing at Cu: $p_{x}$ at $\mathbf R_i + \hat x/2$ and $p_{y}$ at $\mathbf R_i + \hat y/2$. In hole language

$$
\begin{aligned}
H_{\rm Emery} ={}& \varepsilon_d\sum_{i\sigma} n^d_{i\sigma} + \varepsilon_p \sum_{j\sigma} n^p_{j\sigma}
+ \sum_{\langle ij\rangle\sigma} t^{ij}_{pd}\left(d^\dagger_{i\sigma}p_{j\sigma} + {\rm h.c.}\right)
+ \sum_{\langle jj'\rangle\sigma} t^{jj'}_{pp}\left(p^\dagger_{j\sigma}p_{j'\sigma} + {\rm h.c.}\right)\\
&+ U_d\sum_i n^d_{i\uparrow}n^d_{i\downarrow} + U_p \sum_j n^p_{j\uparrow}n^p_{j\downarrow} + U_{pd}\sum_{\langle ij\rangle} n^d_i n^p_j .
\end{aligned}
\tag{28.1}
$$

The charge-transfer energy is $\Delta \equiv \varepsilon_p - \varepsilon_d > 0$ (a hole prefers Cu). Typical constrained-LDA values (Hybertsen, Schlüter and Christensen, 1989) are $t_{pd}\approx 1.3$ eV, $t_{pp}\approx 0.65$ eV, $\Delta \approx 3.6$ eV, $U_d\approx 10.5$ eV, $U_p\approx 4$ eV, $U_{pd}\approx 1.2$ eV. Different downfolding schemes give values that differ by tens of percent; we use these as a **typical** set, and we drop $U_{pd}$ below.

### 28.2.2 Fixing the signs

The amplitudes $t^{ij}_{pd}$ have magnitude $t_{pd}$ but signs set by lobe overlaps. Take $p_x$ with its positive lobe along $+\hat x$ and $d_{x^2-y^2}$ positive along $\pm\hat x$, negative along $\pm\hat y$. For the four O around one Cu the overlap signs $\eta_j$ are:

1. O at $+\hat x/2$: the $p_x$ lobe pointing at Cu is negative, the $d$ lobe is positive, $\eta = -1$.
2. O at $-\hat x/2$: positive $p_x$ lobe meets positive $d$ lobe, $\eta = +1$.
3. O at $+\hat y/2$: negative $p_y$ lobe meets negative $d$ lobe, $\eta = +1$.
4. O at $-\hat y/2$: positive $p_y$ lobe meets negative $d$ lobe, $\eta = -1$.

For the O-O hopping, the Slater-Koster matrix element between $p_x$ and $p_y$ separated by $\mathbf r = (l, m)\,|\mathbf r|$ is $E_{x,y} = lm\,(V_{pp\sigma} - V_{pp\pi})$ with $V_{pp\sigma}>0$, $V_{pp\pi}<0$. Around one plaquette the four direction cosine products are $lm = -\tfrac12, +\tfrac12, +\tfrac12, -\tfrac12$ for the pairs $(+x,+y), (+x,-y), (-x,+y), (-x,-y)$.

Now redefine $\tilde p_j = \eta_j p_j$. The Cu-O terms all acquire the same sign, and the O-O element between $j$ and $j'$ becomes $\eta_j\eta_{j'}E_{j,j'}$:

$$
\begin{aligned}
(+x,+y):&\ (-1)(+1)(-\tfrac12) = +\tfrac12, \qquad (+x,-y):\ (-1)(-1)(+\tfrac12) = +\tfrac12,\\
(-x,+y):&\ (+1)(+1)(+\tfrac12) = +\tfrac12, \qquad (-x,-y):\ (+1)(-1)(-\tfrac12) = +\tfrac12 .
\end{aligned}
\tag{28.2}
$$

In the new gauge the four O orbitals around a Cu form a **ring with uniform hopping** $\tau_e = (V_{pp\sigma}-V_{pp\pi})/2 > 0$ in electron language. Holes see the opposite sign, $-\tau_e \equiv -t_{pp}$. So in this gauge the plaquette hole Hamiltonian is

$$
H_{\square} = \Delta \sum_{j\sigma} \tilde n^p_{j\sigma} + t_{pd}\sum_{j\sigma}\left(d^\dagger_\sigma \tilde p_{j\sigma} + {\rm h.c.}\right) - t_{pp}\sum_{\langle jj'\rangle\sigma}\left(\tilde p^\dagger_{j\sigma}\tilde p_{j'\sigma} + {\rm h.c.}\right) + U_d n^d_\uparrow n^d_\downarrow + U_p\sum_j \tilde n^p_{j\uparrow}\tilde n^p_{j\downarrow},
\tag{28.3}
$$

with $\varepsilon_d = 0$. The overall sign of $t_{pd}$ is a gauge choice ($d\to -d$); the sign of $t_{pp}$ relative to it is physical. This is exactly the Hamiltonian the lab diagonalises.

!!! warning "Common mistake"
    Wannier90 output for a cuprate gives $t_{pd}$ and $t_{pp}$ with signs that depend on the phase of each projected orbital. Before comparing with literature values, transform to the gauge of Eq. (28.2): check that all four Cu-O amplitudes around one Cu have the same sign; then the ring amplitude tells you the physical sign of $t_{pp}$.

### 28.2.3 The one-hole band structure

Fourier transform with $d_{\mathbf k} = N^{-1/2}\sum_i e^{-i\mathbf k\cdot\mathbf R_i} d_i$ and $p_{x,\mathbf k} = N^{-1/2}\sum_i e^{-i\mathbf k\cdot(\mathbf R_i + \hat x/2)} p_{x,i}$ (atomic gauge, original orbital phases). The $d$-$p_x$ element collects the O at $+\hat x/2$ (sign $-$) and at $-\hat x/2$ (sign $+$):

$$
\varepsilon_{dx}(\mathbf k) = t_{pd}\left(-e^{ik_x/2} + e^{-ik_x/2}\right) = -2i\,t_{pd}\sin\frac{k_x}{2},
\tag{28.4}
$$

and similarly $\varepsilon_{dy}(\mathbf k) = +2i\,t_{pd}\sin(k_y/2)$. The $p_x$-$p_y$ element sums four bonds with the alternating signs of Sec. 28.2.2 and gives $\varepsilon_{xy}(\mathbf k) = 4t_{pp}\sin(k_x/2)\sin(k_y/2)$ in hole language (sign fixed by the gauge discussion; it matters only for $t_{pp}\neq 0$). For $t_{pp} = 0$ the $3\times 3$ Bloch matrix

$$
H(\mathbf k) = \begin{pmatrix} 0 & -2it_{pd}s_x & 2it_{pd}s_y \\ 2it_{pd}s_x & \Delta & 0 \\ -2it_{pd}s_y & 0 & \Delta \end{pmatrix},\qquad s_{x,y} \equiv \sin\frac{k_{x,y}}{2},
$$

has one **non-bonding** eigenvector $\propto (0, s_y, s_x)$ with energy $\Delta$. In the orthogonal complement, spanned by $d$ and the normalised combination $b_{\mathbf k} \propto -i s_x p_x + i s_y p_y$, the matrix is

$$
\begin{pmatrix} 0 & 2t_{pd}\gamma_{\mathbf k} \\ 2t_{pd}\gamma_{\mathbf k} & \Delta\end{pmatrix},\qquad \gamma_{\mathbf k} = \sqrt{s_x^2 + s_y^2},
$$

so

$$
E_\pm(\mathbf k) = \frac{\Delta}{2} \pm \sqrt{\frac{\Delta^2}{4} + 4t_{pd}^2\left(\sin^2\frac{k_x}{2} + \sin^2\frac{k_y}{2}\right)} .
\tag{28.5}
$$

The low-energy hole band is $E_-$; at half filling it holds one hole per Cu (with spin), i.e. it is **half filled**. Its Cu weight is $|u_d|^2 = E_+/(E_+ - E_-)$, largest at $\Gamma$ (pure $d$, since $\gamma_{\Gamma}=0$) and smallest at $(\pi,\pi)$. This half-filled band with $U_d$ and $\Delta$ on top is the origin of the one-band Hubbard model — but the reduction needs the next section.

!!! example "Kagome check"
    The structural motif "metal ions on a lattice, ligands on the bonds" is shared by the kagome AV$_3$Sb$_5$ family (Sb on the hexagon centres and out of plane) and by Lieb-lattice models ([Chapter 2](ch02-lattices-test-beds.md)). The CuO$_2$ plane *is* a Lieb lattice: Cu on the corners, O on the edges. With $t_{pp}=0$ and $\Delta = 0$ the Lieb lattice has an exactly flat band at zero energy — the non-bonding band above, which $\Delta$ pushes away. The same "ligand-bridged flat band" logic appears in kagome compounds such as CoSn ([Chapter 29](ch29-kagome-metals.md)).

## 28.3 The Zhang-Rice singlet

### 28.3.1 One plaquette, two holes

Zhang and Rice (1988) asked where a *doped* hole goes. Take one plaquette, Eq. (28.3), with $t_{pp} = U_p = 0$ for the derivation. The symmetric O combination

$$
b_\sigma = \frac12\sum_{j=1}^4 \tilde p_{j\sigma}
\tag{28.6}
$$

is the only one that couples to $d$: $\sum_j(d^\dagger\tilde p_j + {\rm h.c.}) = 2(d^\dagger b + b^\dagger d)$. Define $T \equiv 2t_{pd}$. With one hole already on Cu, add a second hole. The lowest unperturbed states have one hole on Cu and one in $b$, energy $\Delta$:

$$
|S\rangle = \frac{1}{\sqrt2}\left(d^\dagger_\uparrow b^\dagger_\downarrow - d^\dagger_\downarrow b^\dagger_\uparrow\right)|0\rangle,\qquad
|T_{1}\rangle = d^\dagger_\uparrow b^\dagger_\uparrow|0\rangle \ (\text{and } T_0, T_{-1}).
\tag{28.7}
$$

**Step 1: what the hopping does to the triplet.** $T(d^\dagger_\sigma b_\sigma + b^\dagger_\sigma d_\sigma)$ acting on $d^\dagger_\uparrow b^\dagger_\uparrow|0\rangle$ tries to create a second up-hole in $d$ or $b$: Pauli blocks both. The triplet does not move at second order: $E_T = \Delta + O(t^4)$.

**Step 2: what it does to the singlet.** The intermediate states are $|D_d\rangle = d^\dagger_\uparrow d^\dagger_\downarrow|0\rangle$ (energy $U_d$, Cu $d^8$) and $|D_b\rangle = b^\dagger_\uparrow b^\dagger_\downarrow|0\rangle$ (energy $2\Delta$, $d^{10}\underline L^2$). Apply the two pieces of $T\sum_\sigma d^\dagger_\sigma b_\sigma$ to the two terms of $\sqrt2|S\rangle$, using $b_\sigma d^\dagger_{\sigma'} = -d^\dagger_{\sigma'}b_\sigma$ and $b_\sigma b^\dagger_\sigma|0\rangle = |0\rangle$:

$$
\begin{aligned}
T d^\dagger_\downarrow b_\downarrow\; d^\dagger_\uparrow b^\dagger_\downarrow|0\rangle &= -T d^\dagger_\downarrow d^\dagger_\uparrow b_\downarrow b^\dagger_\downarrow|0\rangle = -Td^\dagger_\downarrow d^\dagger_\uparrow|0\rangle = +T|D_d\rangle,\\
T d^\dagger_\uparrow b_\uparrow\,\left(-d^\dagger_\downarrow b^\dagger_\uparrow|0\rangle\right) &= +T d^\dagger_\uparrow d^\dagger_\downarrow b_\uparrow b^\dagger_\uparrow|0\rangle = +T|D_d\rangle .
\end{aligned}
$$

The two contributions add, so $\langle D_d|H|S\rangle = 2T/\sqrt2 = \sqrt2\,T$. The same steps with $T\sum_\sigma b^\dagger_\sigma d_\sigma$ give $T b^\dagger_\uparrow d_\uparrow d^\dagger_\uparrow b^\dagger_\downarrow|0\rangle = T|D_b\rangle$ and $-Tb^\dagger_\downarrow d_\downarrow d^\dagger_\downarrow b^\dagger_\uparrow|0\rangle = +T|D_b\rangle$, hence

$$
\langle D_d|H|S\rangle = \langle D_b|H|S\rangle = \sqrt2\,T .
$$

**Step 3: second-order energy.**

$$
E_S = \Delta - \frac{2T^2}{U_d - \Delta} - \frac{2T^2}{2\Delta - \Delta}
= \Delta - 8t_{pd}^2\left(\frac{1}{\Delta} + \frac{1}{U_d - \Delta}\right).
\tag{28.8}
$$

**Step 4: singlet-triplet splitting.**

$$
\boxed{E_T - E_S \simeq 8t_{pd}^2\left(\frac{1}{\Delta} + \frac{1}{U_d-\Delta}\right)}
\tag{28.9}
$$

The factor 8 (rather than the 2 of a two-site superexchange) comes from the coherent coupling to four O ($T = 2t_{pd}$, so $T^2 = 4t^2_{pd}$) and the two channels. For the typical parameters, Eq. (28.9) gives $8(1.69)(0.278 + 0.145) \approx 5.7$ eV: second order overestimates, but the hierarchy is clear — the singlet is bound by several eV, far above any energy scale of the low-energy physics. The lab checks Eq. (28.8) against exact diagonalisation and finds relative errors of $3\times10^{-3}$, $1.2\times10^{-2}$ and $4.4\times10^{-2}$ for $t_{pd} = 0.05, 0.1, 0.2$ ($\Delta = 3$, $U_d = 8$): the error grows as $t^2_{pd}$, as it must for a fourth-order correction.

### 28.3.2 Lattice: non-orthogonality and the Wannier orbital

In the lattice each O belongs to two plaquettes, so the plaquette orbitals $P_i = \frac12\sum_{j\in i}\tilde p_j$ are not orthogonal. Neighbouring $P_i$ and $P_{i+\hat x}$ share one O, which enters with opposite signs (it sits on the $+\hat x$ side of one Cu and the $-\hat x$ side of the other), so $\langle P_i|P_{i\pm\hat x}\rangle = -\frac14$. Then $P_{\mathbf k} = N^{-1/2}\sum_i e^{-i\mathbf k\cdot\mathbf R_i}P_i$ has norm

$$
\langle P_{\mathbf k}|P_{\mathbf k}\rangle = 1 - \frac14\sum_{\boldsymbol\delta = \pm\hat x,\pm\hat y} e^{i\mathbf k\cdot\boldsymbol\delta} = 1 - \frac{\cos k_x + \cos k_y}{2} \equiv \beta_{\mathbf k}^2 .
\tag{28.10}
$$

Orthonormal Wannier orbitals are $\phi_i = N^{-1/2}\sum_{\mathbf k} e^{i\mathbf k\cdot\mathbf R_i} P_{\mathbf k}/\beta_{\mathbf k}$. Their overlap with the bare plaquette orbital is

$$
\langle P_i|\phi_i\rangle = \frac1N\sum_{\mathbf k}\beta_{\mathbf k} = 0.958,
$$

so 92% ($0.958^2$) of the weight of $\phi_i$ lies on the four O of its own plaquette (a two-line numerical integral; see Problem 28.3). Zhang and Rice built the singlet from $d_i$ and $\phi_i$; the ZRS on site $i$ is a spinless object that moves through the lattice by hopping of the Cu spin it replaces. Projecting the Emery model onto the space of {one Cu spin per site} $\cup$ {ZRS on a site} gives a **$t$-$J$ model** ([Chapter 7](ch07-strong-coupling.md)) in which the ZRS plays the role of the "hole": the doped hole has *no spin* of its own because it is locked into a singlet with the Cu spin.

### 28.3.3 Validity and caveats

The mapping works because (i) the singlet-triplet gap exceeds every low-energy scale, (ii) the ZRS has the same $d_{x^2-y^2}$ ($B_{1g}$) symmetry as a bare Cu hole, and (iii) $t_{pp}$ further stabilises $b$ (in the gauge of Eq. (28.2) the symmetric ring state has hole energy $\Delta - 2t_{pp}$). Caveats: the ZRS picture neglects the apical-O $p_z$ and Cu $d_{z^2}$ (relevant for the triplet and in some families), and the effective one-band parameters depend on doping. Cluster studies and Cu $L$-edge/O $K$-edge spectroscopies support the ZRS as the lowest two-hole state at the level of the qualitative picture; for quantitative modelling of the pseudogap regime three-band calculations are still done.

## 28.4 One-band models

### 28.4.1 The $t$-$t'$-$t''$-$U$ Hubbard model

After the ZRS reduction (or directly from a Wannier downfolding of the antibonding $pd\sigma$ band, [Chapter 16](ch16-ab-initio-downfolding.md)), the plane is described by

$$
H = -\sum_{ij\sigma} t_{ij}c^\dagger_{i\sigma}c_{j\sigma} + U\sum_i n_{i\uparrow}n_{i\downarrow},
\tag{28.11}
$$

with nearest ($t$), second ($t'$, diagonal) and third ($t''$, straight two-step) neighbours,

$$
\varepsilon_{\mathbf k} = -2t(\cos k_x+\cos k_y) - 4t'\cos k_x\cos k_y - 2t''(\cos 2k_x + \cos 2k_y).
\tag{28.12}
$$

Typical one-band values: $t \approx 0.35$–$0.45$ eV, $t'/t \approx -0.1$ to $-0.4$ (larger $|t'|$ in Bi- and Tl-based and Hg-based materials than in La$_2$CuO$_4$), $U/t \approx 6$–$10$. Pavarini *et al.* (2001) showed that the range of the in-plane hopping, encoded in $t'/t$ and controlled by the apical-O distance through the Cu $4s$ orbital, correlates with the maximum $T_c$ of each family. Sign conventions for $t''$ vary between papers; always check the formula for $\varepsilon_{\mathbf k}$.

**Where is the van Hove singularity?** The saddle point at $(\pi,0)$ has

$$
\varepsilon(\pi,0) = -2t(-1+1) - 4t'(-1)(1) - 2t''(1+1) = 4t' - 4t'' .
\tag{28.13}
$$

For $t'=t''=0$ it sits at $\varepsilon = 0$, i.e. exactly at half filling, where it coincides with perfect nesting at $\mathbf Q=(\pi,\pi)$. A negative $t'$ moves it below zero, i.e. to the **hole-doped** side: the Lifshitz transition, where the Fermi surface changes from hole-like (closed around $(\pi,\pi)$) to electron-like (closed around $\Gamma$), occurs at a finite hole doping $p_{\rm vHs}$. Experimentally this Lifshitz point is near $p\approx 0.2$ in La$_{2-x}$Sr$_x$CuO$_4$ and somewhat higher in Bi$_2$Sr$_2$CaCu$_2$O$_{8+\delta}$ (antibonding band). The lab computes $p_{\rm vHs}$ for several $(t',t'')$ and shows how sensitive it is.

### 28.4.2 The $t$-$J$ model and the three-site term

For $U\gg t$ the projection onto no-double-occupancy (derived in [Chapter 7](ch07-strong-coupling.md)) gives

$$
H_{tJ} = -\sum_{ij\sigma}t_{ij}\,\mathcal P\,c^\dagger_{i\sigma}c_{j\sigma}\,\mathcal P + \sum_{\langle ij\rangle} J_{ij}\left(\mathbf S_i\cdot\mathbf S_j - \frac{n_in_j}{4}\right) + H_{3},
\qquad J_{ij} = \frac{4t_{ij}^2}{U},
\tag{28.14}
$$

where $H_3$ is the correlated three-site hopping, of the same order $t^2/U$ as $J$ and often dropped (it should not be dropped in quantitative comparisons). For La$_2$CuO$_4$, two-magnon Raman and neutron spin-wave measurements give $J\approx 0.13$ eV, an exceptionally large superexchange which is the energy scale of the spin fluctuations invoked for pairing.

## 28.5 The cuprate phase diagram

Plot temperature against hole doping $p$. In the order in which they appear as $p$ increases:

1. **Antiferromagnet** ($p \lesssim 0.02$–$0.05$). A $\mathbf Q = (\pi,\pi)$ Néel state with $T_N\approx 300$–$325$ K in La$_2$CuO$_4$; ordering at finite $T$ requires the small interlayer coupling and anisotropies (Mermin-Wagner forbids it for the isotropic 2D Heisenberg model). Ordered moment reduced to about $0.6\,\mu_B$ by quantum fluctuations ([Chapter 22](ch22-quantum-magnetism.md)).
2. **Pseudogap** ($T < T^*(p)$, with $T^*$ decreasing with $p$ and vanishing near a critical doping $p^*\approx 0.19$ in several families). Loss of antinodal spectral weight, Fermi arcs (Sec. 28.7), reduced Knight shift and $c$-axis conductivity. Whether $T^*$ is a phase transition, and what (if anything) orders, is not settled; proposals include fluctuating or intertwined density waves, loop-current order, and a fractionalised Fermi liquid without broken symmetry.
3. **$d$-wave superconductivity**: a dome with maximum near $p\approx0.16$. $T_c^{\rm max}$ is $\approx 38$ K in La$_{2-x}$Sr$_x$CuO$_4$, $\approx 93$ K in YBa$_2$Cu$_3$O$_7$ and Bi$_2$Sr$_2$CaCu$_2$O$_8$, and $\approx 133$–$135$ K in HgBa$_2$Ca$_2$Cu$_3$O$_{8+\delta}$ at ambient pressure. The $d_{x^2-y^2}$ order parameter, $\Delta_{\mathbf k}\propto\cos k_x - \cos k_y$, was established by phase-sensitive experiments (Tsuei and Kirtley's tricrystal experiments and SQUID interferometry) and by ARPES nodes ([Chapter 20](ch20-unconventional-sc.md)).
4. **Charge order and stripes.** Near $p = 1/8$ La$_{2-x}$Ba$_x$CuO$_4$ and Nd-codoped La$_{2-x}$Sr$_x$CuO$_4$ show static spin and charge stripes with a strong suppression of $T_c$ (Tranquada *et al.* 1995). In YBa$_2$Cu$_3$O$_{6+\delta}$ and Bi-based compounds, resonant x-ray scattering found incommensurate, short-range charge density waves with wave vector $\approx 0.25$–$0.33$ r.l.u. along the Cu-O bonds (Ghiringhelli *et al.* 2012), which compete with superconductivity and become long-range in high magnetic field. Quantum oscillations in underdoped YBa$_2$Cu$_3$O$_{6.5}$ (Doiron-Leyraud *et al.* 2007) revealed small electron pockets, generally attributed to Fermi-surface reconstruction by this charge order.
5. **Strange metal** above $T_c$ near $p^*$: resistivity linear in $T$ over a wide range, with slope corresponding to a scattering rate of order $k_BT/\hbar$ ([Chapter 33](ch33-transport-strange-metals.md)).
6. **Overdoped Fermi liquid** at large $p$, with a large hole-like (or, beyond the Lifshitz point, electron-like) Fermi surface seen in ARPES and quantum oscillations in Tl$_2$Ba$_2$CuO$_{6+\delta}$.

The electron-doped side is less symmetric than the $t$-$J$ model would suggest: antiferromagnetism survives to higher doping, the dome is narrower, and $T_c$ lower. A natural one-band explanation is the sign of $t'$: under particle-hole transformation the electron-doped model has effectively $t'\to -t'$, which changes nesting and the location of the vHs.

!!! note "Intertwined orders"
    The stripe phase is the canonical example of **intertwined** order ([Chapter 21](ch21-nematic-intertwined.md)): spin, charge and (in La$_{2-x}$Ba$_x$CuO$_4$ at $1/8$) possibly pair-density-wave order are not merely competing but arise together. The same vocabulary is now used for AV$_3$Sb$_5$, where a $2\times2$ charge order, a putative pair density wave and nematicity coexist ([Chapter 29](ch29-kagome-metals.md)).

## 28.6 What numerics says about the Hubbard model

For a model as simple as Eq. (28.11) one might expect the ground state to be known. It was not, until a sustained multi-method effort in the last decade (Simons Collaboration on the Many-Electron Problem). The status, stated carefully:

* **Half filling.** The square-lattice Hubbard model is an antiferromagnetic insulator for all $U>0$ at $T=0$ (perfect nesting at weak coupling, Heisenberg physics at strong coupling). This is established by sign-free determinant QMC ([Chapter 11](ch11-quantum-monte-carlo.md)).
* **Benchmarks.** LeBlanc *et al.* (2015) compared DMRG, AFQMC, DMET, DMFT cluster extensions and others on energies and correlation functions; agreement is good for energies, while the delicate competition between orders requires careful extrapolation.
* **$t'=0$, $U/t\approx 8$, $p\approx 1/8$.** Four methods (DMRG, AFQMC, DMET and iPEPS) agree that the ground state is a **filled stripe** — a charge density wave with wavelength $\lambda\approx 8$ lattice spacings and a $\pi$ phase shift of the antiferromagnet across each charged domain wall (Zheng *et al.* 2017). Nearly degenerate stripe states with different wavelengths lie within a fraction of a percent of $t$ per site.
* **Superconductivity in the pure model.** Qin *et al.* (2020) concluded that the pure ($t'=0$) model has at most very weak long-range $d$-wave order in this regime: the stripe ground state wins. This is a striking negative result for the "Hubbard model explains cuprates" programme.
* **The role of $t'$.** Including next-neighbour hopping changes the balance. DMRG on wider cylinders and constrained-path AFQMC studies indicate that with $t'$ of cuprate-like magnitude, $d$-wave superconductivity is robust on the **electron-doped** side, while on the **hole-doped** side superconductivity coexists with partially filled stripes (Xu *et al.* 2024). Results on narrow cylinders (Jiang and Devereaux 2019) were consistent with $t'$ enhancing $d$-wave correlations.

These are not the final word: finite width, finite bond dimension and finite temperature extrapolations all enter, small energy differences decide the outcome, and additional ingredients (three-band physics, phonons, long-range Coulomb) may be needed for a faithful cuprate model. The methodological lesson for kagome work is direct: **when several orders lie within $\sim 0.01t$ per site, no single method decides; agreement of independent methods with controlled extrapolations is what convinces a referee.**

## 28.7 ARPES, Fermi arcs and the pseudogap

ARPES measures the one-electron removal spectrum $A(\mathbf k,\omega)f(\omega)$ ([Chapter 32](ch32-spectroscopy.md)). In optimally and overdoped cuprates it sees a large Fermi surface consistent with Eq. (28.12) and Luttinger's count $1-p$ (or $1+p$ holes per Cu in hole language). In the underdoped pseudogap state, sharp quasiparticles at $E_F$ survive only on **Fermi arcs** around the nodal direction; the antinodal regions near $(\pi,0)$ are gapped already above $T_c$ (Norman *et al.* 1998). The arc length grows with temperature.

A minimal phenomenology captures this. Suppose the pseudogap acts as a particle-hole symmetric gap with $d$-wave form, broadened by a scattering rate $\Gamma$:

$$
\Sigma(\mathbf k,\omega) = -i\Gamma_1 + \frac{\Delta_{\mathbf k}^2}{\omega + \varepsilon_{\mathbf k} + i\Gamma_0},
\qquad \Delta_{\mathbf k} = \frac{\Delta_0}{2}(\cos k_x - \cos k_y).
\tag{28.15}
$$

On the bare Fermi surface ($\varepsilon_{\mathbf k} = 0$) and at $\omega = 0$,

$$
\Sigma(\mathbf k_F,0) = -i\Gamma_1 + \frac{\Delta_{\mathbf k}^2}{i\Gamma_0} = -i\left(\Gamma_1 + \frac{\Delta_{\mathbf k}^2}{\Gamma_0}\right),
\qquad
A(\mathbf k_F,0) = \frac{1}{\pi}\,\frac{1}{\Gamma_1 + \Delta_{\mathbf k}^2/\Gamma_0}.
\tag{28.16}
$$

The spectral weight at $E_F$ is suppressed wherever $|\Delta_{\mathbf k}|\gtrsim\sqrt{\Gamma_0\Gamma_1}$; near the node, where $\Delta_{\mathbf k}\to0$, it survives — the arc. Let $k_\parallel$ be the distance along the Fermi surface from the node, where $\Delta_{\mathbf k}\approx v_\Delta k_\parallel$ with $v_\Delta = |\partial\Delta_{\mathbf k}/\partial k_\parallel|$ at the node. The weight drops to half its nodal value $1/(\pi\Gamma_1)$ when $\Delta_{\mathbf k}^2 = \Gamma_0\Gamma_1$, so the arc extends to

$$
k_{\rm arc} \simeq \frac{\sqrt{\Gamma_0\Gamma_1}}{v_\Delta}
\tag{28.16b}
$$

on either side of the node. If $\Gamma_0$ grows linearly with $T$, the arc length grows as $\sqrt T$. ARPES on Bi$_2$Sr$_2$CaCu$_2$O$_{8+\delta}$ (Kanigel *et al.* 2006) reported arc lengths that scale with $T/T^*$, a behaviour this phenomenology can mimic if the scattering rates scale with $T$. This phenomenology says nothing about the microscopic origin of the pseudogap, but it is the minimal model a correlated-electron theorist must be able to write down and test.

## 28.8 Nickelates

Nickel sits next to copper. Can one make a "cuprate analogue" with Ni$^{1+}$ ($3d^9$)? Two families now show superconductivity.

### 28.8.1 Infinite-layer (Nd,Sr)NiO$_2$

Topotactic reduction of perovskite NdNiO$_3$ films removes the apical oxygens and produces infinite-layer NdNiO$_2$ with square-planar NiO$_2$ layers and formally Ni$^{1+}$, $d^9$. Superconductivity with $T_c$ of order 10 K was found in Sr-doped thin films (Li *et al.* 2019); later work raised $T_c$ to the 10-20 K range in some films and found it under pressure as well. Key differences from cuprates, from DFT and spectroscopy (Botana and Norman 2020, among many):

1. **Larger charge-transfer energy.** The Ni $3d$ levels are higher relative to O $2p$ than Cu $3d$, so $\Delta$ is larger and the parent is closer to the Mott-Hubbard side of the ZSA diagram. Doped holes go more onto Ni ($d^8$), so a Zhang-Rice singlet is less dominant; whether the doped-hole state is a high-spin or low-spin $d^8$ is a point of debate.
2. **Self-doping pockets.** Rare-earth $5d$ bands cross $E_F$ and form small electron pockets that hybridise weakly with the Ni $d_{x^2-y^2}$ band, so the parent compound is not a simple half-filled one-band system.
3. **Weaker magnetism.** No long-range antiferromagnetic order has been established in the parent compound, although RIXS sees dispersing paramagnons with $J$ of order 60 meV.

Theoretical status: a one-band Hubbard model for Ni $d_{x^2-y^2}$ plus a weakly coupled reservoir is a common starting point, with multi-orbital extensions; many authors find $d$-wave pairing from spin fluctuations, as in the cuprates. Experimental $T_c$ is sensitive to film quality and strain.

### 28.8.2 Bilayer La$_3$Ni$_2$O$_7$ under pressure

Sun *et al.* (2023) reported signatures of superconductivity near 80 K in La$_3$Ni$_2$O$_7$ above about 14 GPa. The Ruddlesden-Popper bilayer has NiO$_2$ planes paired through a shared apical oxygen, and formally Ni$^{2.5+}$, $3d^{7.5}$: the $e_g$ shell carries 1.5 electrons per Ni. Early bulk samples showed low superconducting volume fractions and sample-dependent (oxygen-stoichiometry and stacking-polymorph dependent) behaviour; later work reported zero resistance and diamagnetic signals in improved samples, and superconductivity at ambient pressure has been reported in compressively strained thin films. The field moves fast and several basic facts (the bulk nature, the relevant structure, the pairing symmetry) were still being debated at the time of writing.

**The two-orbital bilayer picture.** Both $e_g$ orbitals matter (Luo *et al.* 2023 and many subsequent works):

* $d_{x^2-y^2}$: large in-plane hopping ($\sim 0.5$ eV), small interlayer hopping (its lobes lie in-plane), roughly quarter filled.
* $d_{z^2}$: small in-plane hopping but a **large interlayer hopping** $t_\perp$ through the apical O ($\sim0.6$ eV), so it splits into bonding ($d_{z^2}^{+}$) and antibonding ($d_{z^2}^{-}$) bands; nearly half filled.
* A $d$-wave-form-factor hybridisation between $d_{x^2-y^2}$ and $d_{z^2}$ on neighbouring sites.

Writing the per-layer basis $(x, z)$ and layer index $\ell=1,2$, the Bloch Hamiltonian is

$$
H(\mathbf k) = \begin{pmatrix} h(\mathbf k) & T_\perp \\ T_\perp & h(\mathbf k)\end{pmatrix},\quad
h(\mathbf k) = \begin{pmatrix} \varepsilon_x - 2t_x(c_x+c_y) & -2V(c_x - c_y) \\ -2V(c_x-c_y) & \varepsilon_z - 2t_z(c_x+c_y)\end{pmatrix},\quad
T_\perp = \begin{pmatrix} -t_\perp^x & 0 \\ 0 & -t_\perp\end{pmatrix},
\tag{28.17}
$$

with $c_\alpha = \cos k_\alpha$. Layer exchange commutes with $H(\mathbf k)$, so the bonding ($+$) and antibonding ($-$) combinations of the two layers decouple:

$$
H_\pm(\mathbf k) = h(\mathbf k) \pm T_\perp .
\tag{28.18}
$$

At $\Gamma$ the hybridisation vanishes ($c_x = c_y$) and the $d_{z^2}$ levels are $\varepsilon_z - 4t_z \mp t_\perp$: split by exactly $2t_\perp$. At $M=(\pi,\pi)$ the $d_{z^2}$ bonding level is $\varepsilon_z + 4t_z - t_\perp$. Whether this state lies above $E_F$ — producing a small **$\gamma$ hole pocket** around $M$ of almost pure $d_{z^2}$ bonding character — was singled out early as a possible key ingredient of pressure-induced superconductivity: pressure increases $t_\perp$ and the $\gamma$ band crosses $E_F$ in DFT. In our illustrative lab model the pocket *shrinks* as $t_\perp$ increases at fixed electron count, because larger $t_\perp$ pushes the bonding band down; the existence and size of the $\gamma$ pocket is thus a sensitive function of all parameters, which is precisely why it is debated.

**Pairing proposals.** The large $t_\perp$ suggests strong interlayer antiferromagnetic exchange $J_\perp$ between $d_{z^2}$ orbitals, and many RPA, FRG and strong-coupling studies find **interlayer $s_\pm$** pairing (sign change between bonding and antibonding Fermi surfaces) driven by it; others find $d$-wave pairing dominated by $d_{x^2-y^2}$. Hund's coupling, which ties the two orbitals into a high-spin-like $d^8$ component, is a key control parameter. This is an open problem tailored to the RPA/FRG/cRPA tool set of the reader (see the research project).

!!! example "Kagome check"
    The bilayer nickelate shows a theme shared with kagome metals: **which orbital and which sublattice** carries the weight at the Fermi level decides what an interaction does. In La$_3$Ni$_2$O$_7$ the $d_{z^2}$ bonding/antibonding structure turns an interlayer exchange into an $s_\pm$ pairing glue; in AV$_3$Sb$_5$ the sublattice composition of van Hove states (p-type vs m-type) decides whether on-site $U$ or nearest-neighbour $V$ drives the instability ([Chapter 29](ch29-kagome-metals.md)).

## 28.9 Worked examples

### Worked example 1: Cu weight in the one-hole band

From Eq. (28.5), the Cu amplitude of the $E_-$ eigenvector satisfies $(0 - E_-)u_d + 2t_{pd}\gamma u_b = 0$, so $u_b/u_d = E_-/(2t_{pd}\gamma)$ and

$$
|u_d|^2 = \frac{1}{1 + E_-^2/(4t_{pd}^2\gamma^2)} = \frac{4t_{pd}^2\gamma^2}{4t_{pd}^2\gamma^2 + E_-^2} .
$$

Using $E_+E_- = -4t_{pd}^2\gamma^2$ (product of eigenvalues equals the determinant), $|u_d|^2 = -E_+E_-/(-E_+E_- + E_-^2) = E_+/(E_+ - E_-)$. At $(\pi,\pi)$, $\gamma^2 = 2$; for $t_{pd}=1.3$, $\Delta=3.6$: $\sqrt{3.24 + 13.52} = 4.094$, $E_\pm = 1.8 \pm 4.094$, $|u_d|^2 = 5.894/8.188 = 0.72$. The one-hole plaquette in the lab, which includes $t_{pp}$ and has the plaquette "$\gamma^2$" equal to 4 for the $b$ orbital, gives $n_d = 0.702$: the same scale, as it should be.

### Worked example 2: Luttinger count and the Lifshitz point

With $t'/t = -0.25$, $t''/t = 0.05$, Eq. (28.13) gives $\varepsilon_{\rm vHs} = -1.0 - 0.2 = -1.2t$. The fraction of the Brillouin zone with $\varepsilon_{\mathbf k} < -1.2t$, times 2 for spin, is the electron density at the Lifshitz point; the lab finds $n = 0.685$, i.e. $p_{\rm vHs} = 0.315$. Setting $t''=0$ gives $p_{\rm vHs} = 0.219$, and $t'' = -0.05$ with $t' = -0.3$ gives $0.176$: the third-neighbour hopping shifts the Lifshitz point by more than $0.1$ holes per Cu — a reminder that "$t'/t$" alone does not fix the Fermi surface.

### Worked example 3: bonding-antibonding splitting in La$_3$Ni$_2$O$_7$

With the lab's illustrative $\varepsilon_z = 0.41$, $t_z = 0.11$, $t_\perp = 0.63$ eV and $V=0$, Eq. (28.18) at $\Gamma$ gives $d_{z^2}$ levels $0.41 - 0.44 \mp 0.63 = -0.66$ and $+0.60$ eV, while the two $d_{x^2-y^2}$ levels are degenerate at $0.78 - 1.92 = -1.14$ eV (because $t_\perp^x = 0$). The lab prints exactly $[-1.14, -1.14, -0.66, 0.60]$.

## Lab 28 — Zhang-Rice singlets, cuprate Fermi surfaces and a bilayer nickelate model

Run from the repository root:

```bash
python3 code/labs/ch28_cuprates_nickelates.py
```

The script runs in about 3 s and has three parts.

**Part A — CuO$_4$ exact diagonalisation.** The plaquette Hamiltonian Eq. (28.3) (5 orbitals, built with `fock.hubbard_hamiltonian` from a $5\times5$ hopping matrix whose diagonal holds $\varepsilon_d=0$, $\varepsilon_p=\Delta$) is diagonalised for one hole ($\dim = 5$) and two holes ($S^z=0$, $\dim = 25$; $S^z = 1$, $\dim = 10$). The ZRS vector of Eq. (28.7) is constructed with `fock.apply_c` and projected on the ground state. Checks: (i) the $U=0$ two-hole energy equals twice the lowest one-hole level ($-3.385948$); (ii) Eq. (28.8) is approached as $t_{pd}\to0$ (relative error $3.0\times10^{-3}$ at $t_{pd}=0.05$); (iii) on one plaquette $|\langle{\rm ZRS}|{\rm GS}\rangle|^2$ equals the $d^9\underline L$ weight exactly, because the only $A_1$ singlet with one hole on Cu and one on O is the ZRS.

With the typical parameters ($t_{pd}=1.3$, $t_{pp}=0.65$, $\Delta = 3.6$, $U_d = 10.5$, $U_p = 4$ eV) the output is:

```text
one hole : Cu d weight n_d = 0.702
two holes: singlet E = -1.0037, lowest triplet E = 1.9070
singlet-triplet gap = 2.9108 eV
ZRS weight |<ZRS|GS>|^2 = 0.692
weights: d8 = 0.071, d9L = 0.692, d10L2 = 0.237
```

The doped hole sits on oxygen: $d^8$ carries only 7% of the weight. The singlet-triplet gap, 2.9 eV, is about half the second-order estimate of 5.7 eV.

![ZRS weight and singlet-triplet gap of a CuO4 plaquette versus charge-transfer energy](../figures/ch28/zrs_plaquette.png)

*Left: weights of $d^8$, $d^9\underline L$ (= ZRS) and $d^{10}\underline L^2$ in the two-hole ground state versus $\Delta$. Small $\Delta$ puts both holes on O; large $\Delta$ (at fixed $U_d$) moves weight to $d^8$. Right: singlet-triplet gap; the kink near $\Delta\approx5.2$ eV is a level crossing between two different triplet states.*

**Part B — one-band Fermi surfaces.** The dispersion Eq. (28.12) is evaluated on a $400\times400$ grid (and cross-checked against `lattices.square().hk` with shells 1, 2, 3). The chemical potential for each doping is found from the sorted energies. Printed results for $t'=-0.25t$, $t''=0.05t$: $\mu = -0.081t$ at $p=-0.15$, $-0.558t$ at $p=0$, $-0.816t$ at $p=0.1$, $-1.030t$ at $p=0.2$, $-1.200t$ at the Lifshitz point $p_{\rm vHs}=0.315$. A table shows $p_{\rm vHs}$ for six $(t', t'')$ pairs, from $0.125$ ($t'=-0.15$, $t''=0$) to $0.502$ ($t'=-0.3$, $t''=0.1$).

![Fermi surfaces of the t-t'-t'' model across doping](../figures/ch28/ttt_fermi_surfaces.png)

![Density of states with the van Hove peak](../figures/ch28/ttt_dos.png)

**Part C — bilayer two-orbital model.** Eq. (28.17) with illustrative parameters ($t_x=0.48$, $t_z=0.11$, $V=0.24$, $t_\perp=0.63$, $\varepsilon_x=0.78$, $\varepsilon_z=0.41$ eV, 3 $e_g$ electrons per two Ni). These numbers are chosen to be of the size found in DFT downfoldings of pressurised La$_3$Ni$_2$O$_7$; **they are not a fit and should not be quoted as material parameters.** Output: $E_F = 0.063$ eV, $n(d_{x^2-y^2}) = 0.646$ and $n(d_{z^2}) = 0.854$ per Ni; the $d_{z^2}$-bonding state at $M$ lies $0.16$ eV above $E_F$, giving a $\gamma$ hole pocket. A $t_\perp$ scan shows the pocket closing between $t_\perp=0.8$ and $0.9$ eV.

![Bilayer two-orbital bands coloured by dz2 weight, and the Fermi surface](../figures/ch28/bilayer_nickelate.png)

**Try this.**

1. Set $t_{pp}\to-t_{pp}$ in Part A (the unphysical sign). The ZRS weight and the singlet-triplet gap drop: the O ring then destabilises $b$.
2. In Part B, overlay the Fermi surfaces for $t'=+0.25t$ (electron-doped analogue after particle-hole transformation) and compare where the "hot spots" (intersections with the antiferromagnetic zone boundary $|k_x|+|k_y|=\pi$) sit.
3. In Part C, add $t_\perp^x = 0.05$ eV and an orbital-dependent Hartree shift $\delta\varepsilon_z$; track the $\gamma$ pocket. Then compute the bare susceptibility $\chi^0_{ab}(\mathbf q)$ (copy `chi0` from Lab 29) and locate its maximum.

## Quiz

**Q1 (single answer).** Why are the cuprate parents called charge-transfer insulators?

- **A.** Because $U_d < \Delta$.
- **B.** Because the lowest charge excitation moves a hole from Cu to O, with $\Delta < U_d$.
- **C.** Because the O $2p$ band is empty.
- **D.** Because they are band insulators with two electrons per cell.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. In ZSA terms the gap is $\min(U_d,\Delta)$ up to bandwidth corrections.
    2. For cuprates $\Delta\approx3$–$4$ eV $< U_d\approx 8$–$10$ eV, so the gap is set by $d^9\to d^{10}\underline L$.
    3. A is the opposite inequality (Mott-Hubbard). C is false: in hole language the O band is empty, but in electron language it is full; either way this is not the definition. D is false: there is one hole per Cu, an odd count.

**Q2 (multiple answers).** In the gauge of Eq. (28.2) (all four Cu-O amplitudes of a plaquette equal), which statements hold?

- **A.** The O-O hoppings around a plaquette all have the same sign.
- **B.** The sign of $t_{pd}$ is physical.
- **C.** The symmetric O combination $b$ is the only O state coupling to $d$.
- **D.** The hole energy of $b$ from the O ring is $\Delta - 2t_{pp}$ for $t_{pp}>0$.

??? success "Answer and line-by-line reasoning"
    **A, C and D.**

    1. A: Eq. (28.2) shows all four products equal $+\frac12$.
    2. B: false; $d\to-d$ flips it. Only the relative sign of $t_{pp}$ is physical.
    3. C: $\sum_j(d^\dagger\tilde p_j + {\rm h.c.}) = 2(d^\dagger b + {\rm h.c.})$; the other three ring combinations are orthogonal to $b$ and drop out.
    4. D: the symmetric eigenvector of a 4-ring with hopping $-t_{pp}$ has energy $-2t_{pp}$ relative to $\Delta$.

**Q3 (single answer).** The triplet $d^\dagger_\uparrow b^\dagger_\uparrow|0\rangle$ has no second-order energy shift from $t_{pd}$ because:

- **A.** $t_{pd}$ conserves spin and Pauli blocks both virtual double occupancies.
- **B.** $U_d$ is infinite.
- **C.** The triplet has the wrong spatial symmetry.
- **D.** It does, with the same magnitude as the singlet.

??? success "Answer and line-by-line reasoning"
    **A.**

    1. The virtual states reachable are $d^2$ and $b^2$ with both holes on one orbital.
    2. Two up-spin holes cannot occupy one orbital, so both matrix elements vanish.
    3. B is irrelevant (finite $U_d$ is used in Eq. (28.8)); C is false (both $|S\rangle$ and $|T\rangle$ are built from $d$ and $b$, both $B_{1g}$, so the spatial part is the same); D contradicts the calculation.

**Q4 (single answer).** On a single CuO$_4$ plaquette the lab finds $|\langle{\rm ZRS}|{\rm GS}\rangle|^2 = w(d^9\underline L)$ to machine precision. Why?

- **A.** Coincidence of the chosen parameters.
- **B.** The ground state is an $A_1$ (relative to $d$) spin singlet, and the only such state with one hole on Cu and one on O is $d$ with $b$ in a singlet.
- **C.** Because $U_p = 0$.
- **D.** Because the triplet is degenerate with the singlet.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. The plaquette Hamiltonian commutes with $C_4$ and total spin.
    2. The ground state lies in the sector of $d$ symmetry (ZRS sector) with $S=0$.
    3. In the $d^9\underline L$ subspace, an O hole in that symmetry sector must be in $b$; the spin singlet of $d$ and $b$ is unique. So the projection on the $d^9\underline L$ subspace *is* the ZRS. A, C, D are false ($U_p=4$ eV in the run).

**Q5 (multiple answers).** Which are true about the van Hove singularity of the $t$-$t'$-$t''$ model?

- **A.** It lies at $\varepsilon = 4t' - 4t''$.
- **B.** For $t'<0$ (and $t''=0$) it is on the hole-doped side.
- **C.** Its filling is independent of $t''$.
- **D.** At the Lifshitz doping the Fermi surface topology changes from hole-like around $(\pi,\pi)$ to electron-like around $\Gamma$.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: Eq. (28.13).
    2. B: $\varepsilon_{\rm vHs} = 4t' < 0$ lies below the half-filling chemical potential of the $t'=0$ model, i.e. at fewer electrons ($p>0$). The lab confirms $p_{\rm vHs}>0$.
    3. C: false; the lab shows $p_{\rm vHs}$ moving from 0.219 to 0.315 when $t''$ goes from 0 to $0.05t$ at $t'=-0.25t$.
    4. D: true by definition of the Lifshitz transition through the $(\pi,0)$ saddle.

**Q6 (single answer).** What did multi-method numerics (Zheng *et al.* 2017) find for the $t'=0$ Hubbard model at $U/t\approx8$, $p=1/8$?

- **A.** A uniform $d$-wave superconductor.
- **B.** A filled stripe with period about 8 and antiphase antiferromagnetic domains.
- **C.** A Fermi liquid.
- **D.** Phase separation into undoped and heavily doped regions with no stripes.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. DMRG, AFQMC, DMET and iPEPS converged on a vertical stripe of wavelength $\approx8$ with one hole per unit length of stripe (filled) and a $\pi$ phase shift of the Néel pattern.
    2. Superconductivity (A) was found to be absent or very weak in the pure model; C and D are not what was found.

**Q7 (multiple answers).** Which of these are differences between NdNiO$_2$ and CaCuO$_2$ emphasised by DFT and spectroscopy?

- **A.** Larger charge-transfer energy in the nickelate.
- **B.** Rare-earth $5d$ electron pockets in the nickelate.
- **C.** Formal $d^8$ configuration of Ni in the undoped nickelate.
- **D.** Absence of established long-range antiferromagnetic order in the nickelate parent.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: Ni $3d$ lies higher relative to O $2p$; the nickelate is closer to Mott-Hubbard.
    2. B: self-doping pockets from Nd $5d$ cross $E_F$.
    3. C: false; NiO$_2$ layers with Ni$^{1+}$ are formally $d^9$.
    4. D: true as of the time of writing; paramagnons are seen in RIXS.

**Q8 (single answer).** In Eq. (28.17), why does the $d_{z^2}$ orbital dominate the interlayer splitting?

- **A.** Its lobes point along $c$ through the shared apical oxygen.
- **B.** It is empty.
- **C.** It has the largest in-plane hopping.
- **D.** Because $V$ vanishes at $\Gamma$.

??? success "Answer and line-by-line reasoning"
    **A.**

    1. The two NiO$_2$ layers share an apical O; $d_{z^2}$ overlaps strongly with its $p_z$, giving a large effective $t_\perp$.
    2. $d_{x^2-y^2}$ lies in-plane and has a tiny interlayer amplitude. B and C are false (it is nearly half filled; $t_z\ll t_x$). D is true but irrelevant to why $t_\perp$ is large.

**Q9 (single answer).** In the phenomenological self-energy Eq. (28.15), what sets the arc length at fixed $\Delta_0$?

- **A.** Only $\Gamma_1$.
- **B.** The product $\Gamma_0\Gamma_1$, through $|\Delta_{\mathbf k}|\lesssim\sqrt{\Gamma_0\Gamma_1}$.
- **C.** Only the Fermi velocity.
- **D.** Nothing; arcs are always of fixed length.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. From Eq. (28.16), $A(\mathbf k_F,0)\propto(\Gamma_1+\Delta^2_{\mathbf k}/\Gamma_0)^{-1}$.
    2. The weight is reduced to half of the nodal value when $\Delta_{\mathbf k}^2 = \Gamma_0\Gamma_1$.
    3. So arcs lengthen if either scattering rate grows, e.g. with temperature.

**Q10 (multiple answers).** Which statements about the cuprate phase diagram are established experimentally?

- **A.** The superconducting gap has $d_{x^2-y^2}$ symmetry with sign change.
- **B.** Short-range incommensurate charge order exists in underdoped YBa$_2$Cu$_3$O$_{6+\delta}$.
- **C.** The pseudogap is known to be a thermodynamic phase transition with a known order parameter.
- **D.** Static stripes near $p=1/8$ in La$_{2-x}$Ba$_x$CuO$_4$ coincide with a $T_c$ suppression.

??? success "Answer and line-by-line reasoning"
    **A, B and D.**

    1. A: phase-sensitive experiments.
    2. B: resonant x-ray scattering.
    3. C: false; the nature of $T^*$ remains contested.
    4. D: the "1/8 anomaly".

**Q11 (single answer).** A DFT+Wannier calculation for a new cuprate gives $t'/t = -0.35$ and $t''/t = +0.10$ in our convention. Relative to $t'/t=-0.25$, $t''=0.05$, the Lifshitz point moves:

- **A.** to smaller hole doping.
- **B.** to larger hole doping.
- **C.** to the electron-doped side.
- **D.** nowhere.

??? success "Answer and line-by-line reasoning"
    **B.**

    1. $\varepsilon_{\rm vHs} = 4t' - 4t''$ goes from $-1.2t$ to $-1.8t$, deeper into the band bottom region.
    2. Fewer states lie below a deeper saddle, so the electron count at the vHs is smaller and $p_{\rm vHs}$ larger. The lab table ($t'=-0.3$, $t''=0.1$ gives $0.502$) shows the trend.

## Practice problems

### Problem 28.1 — Non-bonding band  (difficulty: ★☆☆)

Show that for $t_{pp}=0$ the state $|n_{\mathbf k}\rangle\propto s_y\,p_{x,\mathbf k} + s_x\,p_{y,\mathbf k}$ is an exact eigenstate of the matrix in Sec. 28.2.3 with energy $\Delta$.

??? success "Solution (line by line)"
    **Step 1.** Write the vector as $(0, s_y, s_x)^T$ in the basis $(d, p_x, p_y)$.

    **Step 2.** First row of $H\mathbf v$: $0\cdot0 + (-2it_{pd}s_x)s_y + (2it_{pd}s_y)s_x = 0$.

    **Step 3.** Second row: $2it_{pd}s_x\cdot0 + \Delta s_y + 0 = \Delta s_y$. Third row: $\Delta s_x$.

    **Step 4.** Hence

    $$
    \boxed{H\mathbf v = \Delta\,\mathbf v}
    $$

    **Sanity check:** the state has no Cu weight at any $\mathbf k$; it is the lattice version of the three non-bonding ring states of the plaquette.

### Problem 28.2 — Exact plaquette energies at $U=0$  (difficulty: ★☆☆)

For the plaquette Eq. (28.3) with $U_d=U_p=0$, find the five one-hole energies. Check against the lab ($t_{pd}=1.3$, $t_{pp}=0.65$, $\Delta=3.6$) where twice the lowest equals $-3.385948$.

??? success "Solution (line by line)"
    **Step 1.** The ring states with angular momentum $m=0,1,2,3$ are $\frac12\sum_j e^{i\pi mj/2}\tilde p_j$, with ring energies $\Delta - 2t_{pp}\cos(\pi m/2)$: $\Delta-2t_{pp}$ ($m=0$), $\Delta$ (twice), $\Delta+2t_{pp}$ ($m=2$).

    **Step 2.** Only $m=0$ ($=b$) couples to $d$, with amplitude $2t_{pd}$. The $2\times2$ block is

    $$
    \begin{pmatrix}0 & 2t_{pd}\\ 2t_{pd} & \Delta-2t_{pp}\end{pmatrix}.
    $$

    **Step 3.** Its eigenvalues are

    $$
    E_\pm = \frac{\Delta - 2t_{pp}}{2}\pm\sqrt{\frac{(\Delta-2t_{pp})^2}{4}+4t_{pd}^2}.
    $$

    **Step 4.** Numbers: $(\Delta - 2t_{pp})/2 = 1.15$; $\sqrt{1.3225 + 6.76} = \sqrt{8.0825} = 2.84297$; $E_- = -1.69297$.

    **Step 5.** Twice the lowest:

    $$
    \boxed{2E_- = -3.38595}
    $$

    matching the lab. **Sanity check:** for $t_{pd}\to0$, $E_-\to0$ (bare Cu hole).

### Problem 28.3 — Zhang-Rice Wannier weight  (difficulty: ★★☆)

Using Eq. (28.10), show that $\langle P_i|\phi_i\rangle = N^{-1}\sum_{\mathbf k}\beta_{\mathbf k}$ and evaluate it numerically. Also compute the nearest-neighbour overlap $\langle P_{i+\hat x}|\phi_i\rangle$.

??? success "Solution (line by line)"
    **Step 1.** Invert $P_{\mathbf k}$: $P_i = N^{-1/2}\sum_{\mathbf k}e^{i\mathbf k\cdot\mathbf R_i}P_{\mathbf k}$.

    **Step 2.** With $\phi_i = N^{-1/2}\sum_{\mathbf k}e^{i\mathbf k\cdot\mathbf R_i}P_{\mathbf k}/\beta_{\mathbf k}$ and $\langle P_{\mathbf k}|P_{\mathbf k'}\rangle = \beta^2_{\mathbf k}\delta_{\mathbf k\mathbf k'}$:

    $$
    \langle P_j|\phi_i\rangle = \frac1N\sum_{\mathbf k}e^{i\mathbf k\cdot(\mathbf R_i-\mathbf R_j)}\frac{\beta^2_{\mathbf k}}{\beta_{\mathbf k}} = \frac1N\sum_{\mathbf k}e^{i\mathbf k\cdot(\mathbf R_i-\mathbf R_j)}\beta_{\mathbf k}.
    $$

    **Step 3.** For $j=i$: the average of $\sqrt{1-(\cos k_x+\cos k_y)/2}$ over the zone. A midpoint rule on a $1000\times1000$ grid gives $0.95809$.

    **Step 4.** For $j = i+\hat x$: $\frac1N\sum_{\mathbf k}\cos k_x\,\beta_{\mathbf k}$. Expand $\beta = \sqrt{1-u}$ with $u = (\cos k_x+\cos k_y)/2$: $\beta\approx 1 - u/2 - u^2/8 - \dots$; the term $-u/2$ contributes $-\frac14\langle\cos^2k_x\rangle = -\frac18$, and higher terms add small corrections of the same sign; the same grid gives $-0.140$.

    **Step 5.**

    $$
    \boxed{\langle P_i|\phi_i\rangle \approx 0.958,\qquad |\langle P_i|\phi_i\rangle|^2\approx0.92}
    $$

    **Sanity check:** the sum of $|\langle P_j|\phi_i\rangle|^2$ over all $j$ need not be 1 (the $P_j$ are not orthonormal), but the on-site value dominates, as Zhang and Rice argued.

### Problem 28.4 — Superexchange from the three-band model  (difficulty: ★★☆)

Two Cu holes on neighbouring sites share one O. Derive the fourth-order superexchange $J$ to leading order in $t_{pd}$, including both the $d^8$ ($U_d$) and the $d^{10}\underline{L}^2$-type ($U_p$ on O) pathways (set $t_{pp}=0$). Evaluate for $t_{pd}=1.3$, $\Delta=3.6$, $U_d=10.5$, $U_p=4$ eV.

??? success "Solution (line by line)"
    **Step 1.** Pathway (a): hole hops Cu$_1\to$O (energy $\Delta$), then O$\to$Cu$_2$ (energy $U_d$ in the singlet), then back. Pathway (b): both holes hop onto O (intermediate energy $2\Delta + U_p$).

    **Step 2.** The standard fourth-order result (Zaanen-Sawatzky; Eskes and Jefferson) is

    $$
    J = \frac{4t_{pd}^4}{\Delta^2}\left(\frac{1}{U_d} + \frac{2}{2\Delta + U_p}\right).
    $$

    **Step 3.** The first term: two hops of energy denominator $\Delta$ to reach the O, two more through the $U_d$ state; the factor $4$ arises as in the one-band $4t^2/U$ with $t_{\rm eff} = t_{pd}^2/\Delta$.

    **Step 4.** The second term counts the processes where both holes meet on O; there are twice as many orderings, hence the 2.

    **Step 5.** Numbers: $t_{pd}^4 = 2.856$; $4t^4/\Delta^2 = 11.42/12.96 = 0.882$ eV; bracket $= 1/10.5 + 2/11.2 = 0.0952 + 0.1786 = 0.274$ eV$^{-1}$.

    $$
    \boxed{J\approx 0.24\ {\rm eV}}
    $$

    **Sanity check:** fourth-order perturbation theory overestimates; the measured $J\approx0.13$ eV is smaller, consistent with $t_{pd}/\Delta\approx0.36$ not being small. Units: eV$^4$/eV$^3$ = eV.

### Problem 28.5 — Lifshitz point for small $t'$: a leading-log estimate  (difficulty: ★★☆)

For $t''=0$ and $|t'|\ll t$, estimate $p_{\rm vHs}$ by assuming that the $t'=0$ density of states, $\rho(\varepsilon)\approx\frac{1}{2\pi^2t}\ln\frac{16t}{|\varepsilon|}$ per spin, can be used between $\varepsilon = 0$ and the shifted saddle at $4t'$. Compare with the lab table and explain the discrepancy.

??? success "Solution (line by line)"
    **Step 1.** By Eq. (28.13) the saddle moves to $\varepsilon_{\rm vHs}=4t'<0$.

    **Step 2.** If the half-filled chemical potential stayed at $0$, the number of electrons (both spins) between $4t'$ and $0$ would be

    $$
    \delta n = 2\int_{0}^{4|t'|}\rho(\varepsilon)\,d\varepsilon = \frac{1}{\pi^2t}\int_0^{4|t'|}\ln\frac{16t}{\varepsilon}\,d\varepsilon = \frac{4|t'|}{\pi^2t}\left(\ln\frac{4t}{|t'|}+1\right).
    $$

    **Step 3.** Thus the naive estimate is

    $$
    \boxed{p_{\rm vHs}\approx\frac{4|t'|}{\pi^2t}\left(\ln\frac{4t}{|t'|}+1\right)}
    $$

    **Step 4.** For $t'=-0.15t$: $0.0608\times(3.28+1) = 0.26$. The lab gives $0.125$.

    **Step 5 (why a factor 2).** At fixed $n=1$ the chemical potential itself moves when $t'\neq0$: to first order, $\delta\mu = \langle -4t'\cos k_x\cos k_y\rangle_{\rm FS}$, and on the $t'=0$ Fermi surface $\cos k_y = -\cos k_x$, so $\delta\mu = 4t'\langle\cos^2k_x\rangle_{\rm FS}$. The DOS weighting is concentrated near the saddles where $\cos^2k_x\approx1$, so $\mu(n=1)$ follows the vHs a good part of the way down, and only the remaining interval $4|t'|(1-\langle\cos^2k_x\rangle)$ must be emptied. The naive estimate ignores this and overestimates.

    **Sanity check:** both the estimate and the lab give $p_{\rm vHs}>0$ for $t'<0$ and $p_{\rm vHs}\to0$ as $t'\to0$; the lab values ($0.125$, $0.219$, $0.273$ for $t'=-0.15,-0.25,-0.30$) grow slightly faster than linearly in $|t'|$ at these values, consistent with the $|t'|\ln|t'|$ structure.

### Problem 28.6 — Hole and electron doping symmetry  (difficulty: ★★☆)

Show that the particle-hole transformation $c_{i\sigma}\to(-1)^{i_x+i_y}c^\dagger_{i\sigma}$ maps the $t$-$t'$-$t''$-$U$ model at density $1+x$ onto the model at density $1-x$ with $t'\to-t'$, $t''\to-t''$ (and $t$ unchanged), up to a constant and chemical-potential shift.

??? success "Solution (line by line)"
    **Step 1.** For a bond $ij$, $c^\dagger_ic_j\to(-1)^{i_x+i_y+j_x+j_y}c_ic^\dagger_j = -(-1)^{\dots}c^\dagger_jc_i$ for $i\ne j$.

    **Step 2.** Nearest neighbours: $i_x+i_y+j_x+j_y$ is odd, so the phase is $-1$; combined with the $-$ from anticommutation: $c^\dagger_ic_j\to+c^\dagger_jc_i$. Summed with h.c., $t$ is unchanged.

    **Step 3.** Second neighbours $(\pm1,\pm1)$ and third neighbours $(\pm2,0)$: even parity, phase $+1$, giving $c^\dagger_ic_j\to-c^\dagger_jc_i$: $t'\to-t'$, $t''\to-t''$.

    **Step 4.** $n_{i\uparrow}n_{i\downarrow}\to(1-n_{i\uparrow})(1-n_{i\downarrow}) = n_{i\uparrow}n_{i\downarrow} - n_i + 1$: the $U$ term is invariant up to $-U\sum_in_i$ (a chemical-potential shift) and a constant. Density $n\to2-n$.

    **Step 5.**

    $$
    \boxed{H(t,t',t'',U;\,n = 1+x)\ \cong\ H(t,-t',-t'',U;\,n=1-x)}
    $$

    **Sanity check:** for $t'=t''=0$ the model is particle-hole symmetric at half filling, consistent with the vHs at $\varepsilon=0$.

### Problem 28.7 — $\gamma$-pocket condition  (difficulty: ★★☆)

In Eq. (28.17) with $t_\perp^x = 0$, find the condition on parameters for the $d_{z^2}$ bonding state at $M$ to lie above $E_F$. Why does the hybridisation $V$ not enter at $M$?

??? success "Solution (line by line)"
    **Step 1.** At $M=(\pi,\pi)$, $c_x=c_y=-1$: $c_x - c_y = 0$, so $V$ drops out — the $d$-wave form factor vanishes along the zone diagonal.

    **Step 2.** The bonding block $H_+(M)$ is diagonal: $d_{x^2-y^2}$ at $\varepsilon_x + 4t_x$, $d_{z^2}$ at $\varepsilon_z + 4t_z - t_\perp$.

    **Step 3.** Pocket condition:

    $$
    \boxed{\varepsilon_z + 4t_z - t_\perp > E_F}
    $$

    **Step 4.** With the lab numbers: $0.41 + 0.44 - 0.63 = 0.22 > 0.063$: pocket present. The lab prints $0.22$ eV.

    **Sanity check:** $E_F$ itself depends on $t_\perp$ through the filling, so the scan in the lab (pocket closing near $t_\perp\approx0.85$ eV) is the self-consistent version of this inequality.

### Problem 28.8 — Estimating $T_N$ from $J$ and interlayer coupling  (difficulty: ★★★)

For a quasi-2D Heisenberg antiferromagnet with in-plane $J$ and correlation length $\xi(T)\approx 0.5\,a\,e^{2\pi\rho_s/T}$ with spin stiffness $\rho_s\approx0.18J$, estimate $T_N$ from the criterion $J_\perp(\xi/a)^2 m^2\sim T$, using $J = 0.13$ eV, $J_\perp/J = 10^{-4}$ (illustrative), $m\approx0.3$.

??? success "Solution (line by line)"
    **Step 1.** Set $x = 2\pi\rho_s/T_N = 2\pi(0.18)J/T_N = 1.131J/T_N$.

    **Step 2.** Criterion: $J_\perp\cdot0.25\,e^{2x}m^2 = T_N$, i.e. $10^{-4}J\cdot0.25\cdot0.09\,e^{2x} = T_N$.

    **Step 3.** Write $T_N = yJ$: $2.25\times10^{-6}e^{2.262/y} = y$.

    **Step 4.** Solve iteratively: try $y = 0.2$: LHS $= 2.25\times10^{-6}e^{11.31} = 2.25\times10^{-6}\times8.17\times10^4 = 0.184$; close. $y=0.19$: $e^{11.905}=1.48\times10^5$, LHS $=0.333$, too big. $y=0.198$: $e^{11.42}=9.1\times10^4$, LHS $= 0.205$. Solution $y\approx0.199$.

    **Step 5.**

    $$
    \boxed{T_N\approx0.2J\approx 0.026\ {\rm eV}\approx 300\ {\rm K}}
    $$

    **Sanity check:** the order of magnitude of La$_2$CuO$_4$; $T_N$ depends only logarithmically on $J_\perp$, which is why it is robust despite tiny interlayer coupling.

### Problem 28.9 — Charge-transfer gap from the plaquette (numerical)  (difficulty: ★★☆)

Using the lab's `plaquette_ed`, compute the "charge gap" $E(2) + E(0) - 2E(1)$ of the CuO$_4$ cluster ($E(0)=0$) for the typical parameters and for $\Delta$ from 1 to 8 eV. Explain the trend.

??? success "Solution (line by line)"
    **Step 1.** From the lab output: $E(2) = -1.0037$ eV, $E(1) = 2E_-/2 = -1.69297$ eV (Problem 28.2 — the one-hole level is unaffected by $U$).

    **Step 2.** Gap: $-1.0037 + 0 - 2(-1.69297) = 2.382$ eV.

    $$
    \boxed{\Delta_c^{\rm cluster}\approx2.4\ {\rm eV}}
    $$

    **Step 3.** Scanning $\Delta$ (modify the loop in Part A) the gap grows roughly linearly with $\Delta$ for $\Delta\ll U_d$ and saturates towards a $U_d$-controlled value for $\Delta\gtrsim U_d$: the ZSA crossover from charge-transfer to Mott-Hubbard.

    **Sanity check:** the cluster gap exceeds the measured optical gap ($\sim2$ eV) because a single plaquette has no band dispersion to reduce it.

## Research project — Interlayer $s_\pm$ versus $d$-wave pairing in bilayer nickelates from ab initio interactions

!!! info "At a glance"
    **Question:** For bilayer La$_3$Ni$_2$O$_7$-type band structures with *ab initio* (cRPA) interaction matrices, which pairing state wins in RPA and in multi-patch FRG, and how does the answer depend on the $\gamma$ pocket, on Hund's coupling and on $t_\perp$?
    **Test beds:** bilayer La$_3$Ni$_2$O$_7$ (pressurised structure), trilayer La$_4$Ni$_3$O$_{10}$, and, as a methodological control, the kagome AV$_3$Sb$_5$ downfolding the reader already has.
    **Methods:** DFT + Wannier90 (Ni $e_g$ + O $p$ and $e_g$-only), cRPA for $U$, $U'$, $J$, $J_\perp$-relevant interlayer $V$; multi-orbital RPA spin/charge susceptibilities and linearised gap equation; truncated-unity or patch FRG ([Chapter 18](ch18-functional-rg.md)).
    **Compute:** workstation to small cluster (DFT+cRPA a few thousand core-hours; RPA a few hundred; FRG a few thousand).
    **Target journals:** Phys. Rev. B for a careful parameter study; Phys. Rev. Lett. or npj Quantum Materials only if a sharp, falsifiable prediction emerges (e.g. a pairing-symmetry change tied to a measurable Fermi-surface feature).

### Why it matters

Bilayer nickelates are the first new family with $T_c$ approaching that of the cuprates, and their two-orbital bilayer structure makes them a clean testing ground for spin-fluctuation theories with orbital and layer degrees of freedom. Published theory disagrees on the pairing symmetry, partly because different works use different (often model) interaction parameters, different treatments of the $\gamma$ pocket and different methods.

### The open question

Precisely: *given an ab initio interaction tensor for the $e_g$ (or $e_g+p$) subspace at the pressures where superconductivity is observed, is the leading RPA/FRG instability interlayer $s_\pm$ or $d$-wave, and is the outcome controlled by the presence of the $\gamma$ pocket?* Many papers address parts of this; the reader must search arXiv (keywords: La3Ni2O7 pairing, s± bilayer nickelate, cRPA nickelate, functional renormalization group nickelate) before starting, because this field produces several papers per week and the question may have been settled for some parameter regimes.

### Plan, step by step

1. **Reproduce the band structure.** Relax or take the published high-pressure structure; DFT with a GGA functional; Wannierise Ni $d_{z^2}$, $d_{x^2-y^2}$ (4 orbitals per bilayer cell, plus O $p$ in a second run). *Checkpoint:* $d_{z^2}$ bonding-antibonding splitting at $\Gamma$ of order 1 eV, in-plane $t_x\approx0.4$–$0.5$ eV, a $\gamma$ pocket at $M$ whose size you record.
2. **cRPA.** Compute $U$, $U'$, $J$ and the interlayer $V$ for the $e_g$ subspace with the standard disentanglement ([Chapter 16](ch16-ab-initio-downfolding.md)). *Checkpoint:* $U$ of a few eV, $J$ of order 0.5–1 eV; compare $e_g$-only and $e_g+p$ models.
3. **RPA.** Extend Lab 29's `chi0` to orbitals and layers (4×4 or 8×8 matrices in orbital space), build the RPA spin and charge vertices with Kanamori interactions, and solve the linearised Eliashberg equation on the Fermi surface. *Checkpoint:* reproduce published $s_\pm$ for model parameters taken from Luo *et al.* before switching to your cRPA values.
4. **Systematic scans.** Vary $t_\perp$ (pressure proxy), electron count (oxygen stoichiometry proxy), $J/U$ and the $\gamma$-pocket size (shift $\varepsilon_z$). Map the leading eigenvalue $\lambda$ and the symmetry of the leading gap. *Expected:* an $s_\pm$ region tied to strong interlayer $d_{z^2}$ spin fluctuations and a competing $d$-wave region when $d_{x^2-y^2}$ nesting dominates.
5. **FRG cross-check.** Run truncated-unity FRG for a few representative points to test whether RPA conclusions survive channel competition.
6. **Observable.** Translate the result into a measurable signature: gap magnitude on each Fermi sheet (ARPES/STM), or the response to $c$-axis strain.

### What makes it publishable

A phase diagram with *ab initio* interactions, showing which feature (pocket, $t_\perp$, $J$) controls the symmetry, with a falsifiable prediction. Figures: Fermi surfaces with orbital/layer character; $\chi^{\rm RPA}(\mathbf q)$ maps; $\lambda$ versus parameters for each symmetry; gap functions on the Fermi surface; RPA vs FRG comparison.

### Risks, controls and how to know you are wrong

* RPA is uncontrolled near the Stoner instability: report results at fixed distance from it ($\lambda_{\rm Stoner}\approx0.9$–$0.95$) and show that the conclusion is stable.
* cRPA values depend on the window and on the disentanglement; give two choices.
* Control: the method must reproduce the known $d$-wave result for a cuprate one-band model and the $s_\pm$ result for a published nickelate parameter set.
* If the symmetry flips with tiny parameter changes, the honest conclusion is near-degeneracy, which is itself a result worth stating.

### Starting point in this repository

Part C of Lab 28 builds the $4\times4$ Bloch Hamiltonian; Lab 29's `chi0` computes orbital-resolved bare susceptibilities with the correct form factors. Combine them: generalise `chi0` to four orbitals, add the Kanamori RPA vertex of [Chapter 17](ch17-rpa-instabilities.md), and solve the gap equation of [Chapter 20](ch20-unconventional-sc.md).

## Further reading

* P. W. Anderson, *The Theory of Superconductivity in the High-T$_c$ Cuprates* (Princeton, 1997) — the RVB viewpoint.
* V. J. Emery, *Phys. Rev. Lett.* **58**, 2794 (1987) — the three-band model.
* F. C. Zhang and T. M. Rice, *Phys. Rev. B* **37**, 3759 (1988) — the Zhang-Rice singlet.
* M. S. Hybertsen, M. Schlüter and N. E. Christensen, *Phys. Rev. B* **39**, 9028 (1989) — three-band parameters from constrained LDA.
* E. Pavarini, I. Dasgupta, T. Saha-Dasgupta, O. Jepsen and O. K. Andersen, *Phys. Rev. Lett.* **87**, 047003 (2001) — $t'/t$ and $T_c^{\rm max}$.
* P. A. Lee, N. Nagaosa and X.-G. Wen, *Rev. Mod. Phys.* **78**, 17 (2006) — doping a Mott insulator.
* A. Damascelli, Z. Hussain and Z.-X. Shen, *Rev. Mod. Phys.* **75**, 473 (2003) — ARPES of cuprates.
* B. Keimer, S. A. Kivelson, M. R. Norman, S. Uchida and J. Zaanen, *Nature* **518**, 179 (2015) — the phase diagram.
* J. M. Tranquada *et al.*, *Nature* **375**, 561 (1995) — stripes.
* G. Ghiringhelli *et al.*, *Science* **337**, 821 (2012) — charge order in YBCO.
* N. Doiron-Leyraud *et al.*, *Nature* **447**, 565 (2007) — quantum oscillations.
* M. R. Norman *et al.*, *Nature* **392**, 157 (1998) — Fermi arcs.
* A. Kanigel *et al.*, *Nature Phys.* **2**, 447 (2006) — temperature evolution of the arcs.
* J. P. F. LeBlanc *et al.*, *Phys. Rev. X* **5**, 041041 (2015) — Hubbard benchmarks.
* B.-X. Zheng *et al.*, *Science* **358**, 1155 (2017) — stripe order in the Hubbard model.
* M. Qin *et al.*, *Phys. Rev. X* **10**, 031016 (2020) — absence of SC in the pure Hubbard model.
* H.-C. Jiang and T. P. Devereaux, *Science* **365**, 1424 (2019) — $t'$ and superconductivity.
* H. Xu *et al.*, *Science* **384**, eadh7691 (2024) — superconductivity and partially filled stripes.
* D. P. Arovas, E. Berg, S. A. Kivelson and S. Raghu, *Annu. Rev. Condens. Matter Phys.* **13**, 239 (2022) — the Hubbard model review.
* D. Li *et al.*, *Nature* **572**, 624 (2019) — infinite-layer nickelate superconductivity.
* A. S. Botana and M. R. Norman, *Phys. Rev. X* **10**, 011024 (2020) — LaNiO$_2$ vs CaCuO$_2$.
* H. Sun *et al.*, *Nature* **621**, 493 (2023) — La$_3$Ni$_2$O$_7$ under pressure.
* Z. Luo, X. Hu, M. Wang, W. Wú and D.-X. Yao, *Phys. Rev. Lett.* **131**, 126001 (2023) — bilayer two-orbital model.
