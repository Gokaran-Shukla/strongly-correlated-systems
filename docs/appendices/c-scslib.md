# Appendix C — The `scslib` reference

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/appendices/c-scslib/](https://gokaran-shukla.github.io/strongly-correlated-systems/appendices/c-scslib/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

`scslib` is the small library shared by the labs. It lives in `code/scslib/` and is deliberately short and readable: every function is a few dozen lines that you can check against the chapters. Labs import it with

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scslib import lattices, fock, greens
from scslib.plotting import savefig, bandplot, plt
```

The tests in `tests/test_scslib.py` check the library against exact results (flat bands, Dirac points, the Hubbard dimer, the four-site Heisenberg ring and a spectral sum rule).

## C.1 `scslib.lattices`

A `Lattice` is a Bravais lattice (rows of `A` are primitive vectors, Cartesian) plus a basis of sites (rows of `basis`, Cartesian). Neighbour shells are found by distance, so the same code gives first, second and further neighbours on every lattice.

| Builder | Sites per cell | Notes |
|---|---|---|
| `chain()` | 1 | $a=1$ |
| `square()` | 1 | $a=1$ |
| `triangular()` | 1 | $a=1$ |
| `honeycomb()` | 2 | nearest-neighbour distance 1; Dirac points at K |
| `kagome()` | 3 | $a=1$, nearest-neighbour distance 1/2 |
| `lieb()` | 3 | flat band at $E=0$ |
| `cubic()`, `bcc()`, `fcc()` | 1 | cubic $a=1$ |
| `pyrochlore()` | 4 | fcc lattice, two flat bands at $E=+2t$ |

`get_lattice(name)` returns a lattice by name and `available()` lists the names.

**Methods and attributes**

```python
lat.A, lat.B            # primitive and reciprocal vectors (rows), A @ B.T = 2*pi*1
lat.basis, lat.nb, lat.dim
lat.shells(nshell)      # list of shells; shell s is a list of directed bonds (a, b, R, delta)
lat.shell_distance(s)
lat.hk(k, t=1.0, onsite=None)      # Bloch Hamiltonian; t is a float or {shell: t_s}
lat.bands(ks, t=1.0)                # eigenvalues, shape (nk, nb)
ks, x, ticks, labels = lat.kpath(["G", "K", "M", "G"], n=100)
lat.kgrid(n, shift=False)           # n^d Cartesian k points in one reciprocal cell
cl = lat.cluster((L1, L2), t=1.0, pbc=True)
```

The Bloch Hamiltonian uses the atomic (basis-position) gauge,

$$
H_{ab}(\mathbf k) = -\sum_s t_s \sum_{\boldsymbol\delta \in s,\, a\to b} e^{i\mathbf k\cdot\boldsymbol\delta},
\qquad \boldsymbol\delta = \mathbf R + \mathbf r_b - \mathbf r_a .
$$

Eigenvalues do not depend on the gauge; Berry phases and form factors do (Chapter 2).

`cluster` returns a dictionary with `pos` (site positions), `T` (the $N\times N$ hopping matrix with $T_{ij} = -t_s$ for each bond), `bonds` (shell → list of undirected pairs $(i, j)$, with multiplicity if a small periodic cluster wraps a bond twice), `index(cell, a)` and `N`.

On the kagome lattice with $H=-t\sum c^\dagger c$ and $t>0$: flat band at $E=+2t$, Dirac points at K at $E=-t$, van Hove points at M at $E=0$ and $E=-2t$, band bottom at $\Gamma$ at $E=-4t$.

## C.2 `scslib.fock`

States are integers whose bits are mode occupations in Jordan–Wigner order. For spinful fermions on $N$ sites, (site $i$, up) is bit $i$ and (site $i$, down) is bit $N+i$. Applying $c_m$ to $|n\rangle$ gives the sign $(-1)^{\#\{\text{occupied modes} < m\}}$.

```python
basis = fock.spinful_basis(N, nup, ndn)
basis = fock.FermionBasis(nmodes, groups=[(modes, n), ...])
H, basis = fock.hubbard_hamiltonian(T, U, nup, ndn, mu=0.0)   # sparse CSR
phi = fock.apply_c(vec, b_from, b_to, mode, dagger=True)
rho = fock.density_matrix_1p(vec, basis)                     # <c_i^dag c_j>
H, sb = fock.heisenberg_hamiltonian(bonds, N, J=1.0, nup=None, Jz=None, h=0.0)
fock.sz_correlation(vec, sb, i, j)
```

The Hubbard Hamiltonian is $H=\sum_{ij\sigma}T_{ij}c^\dagger_{i\sigma}c_{j\sigma}+U\sum_i n_{i\uparrow}n_{i\downarrow}-\mu N$ ($U$ may be a list of site values). The Heisenberg Hamiltonian is $H=\sum_{\langle ij\rangle}J_{ij}\left[\tfrac12(S^+_iS^-_j+S^-_iS^+_j)+\Delta S^z_iS^z_j\right]-h\sum_i S^z_i$ with $\Delta = J_z/J$.

The builders are plain Python loops written for clarity. They are fast enough up to Hilbert-space dimensions of about $10^5$ (Hubbard) and $2\times10^5$ (spins). Several labs (Chapters 3, 10, 34) contain vectorised builders for larger clusters.

## C.3 `scslib.greens`

```python
greens.matsubara(beta, n, fermion=True)       # first n non-negative frequencies
greens.fermi(e, beta), greens.bose(e, beta)
E0, V = greens.ground_state(H, k=1)           # dense if dim <= 400, else eigsh
nrm2, a, b = greens.lanczos_coefficients(H, v0, niter=200)
G = greens.continued_fraction(z, nrm2, a, b)
G = greens.lanczos_green(H, phi, E0, z, sign=+1)   # particle (+1) or hole (-1) branch
greens.lorentzian(x, x0, eta)
```

`lanczos_green` returns $\langle\phi|(z-(H-E_0))^{-1}|\phi\rangle$ for the particle branch ($\phi=c^\dagger|\mathrm{GS}\rangle$) and $\langle\phi|(z+(H-E_0))^{-1}|\phi\rangle$ for the hole branch ($\phi=c|\mathrm{GS}\rangle$). Their sum is the zero-temperature Green's function (Chapter 3).

## C.4 `scslib.plotting`

`savefig(fig, chapter, name)` writes `docs/figures/chNN/name.png`; `bandplot(ax, x, E, ticks, labels)` draws a band structure along a `kpath`. Set the environment variable `SCS_QUIET=1` to silence the "saved" messages.
