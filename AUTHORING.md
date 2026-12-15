# Authoring guide (for everyone who writes a chapter)

This repository is a complete, self-contained course on **strongly correlated
electron systems**, from second quantisation to research-scientist level.
Kagome metals and other 2D and 3D materials are the running test beds.
Every chapter follows the same shape so readers know where to look.

## Files and names

| What | Where |
|---|---|
| Chapter text | `docs/chapters/chNN-slug.md` (NN = two digits) |
| Lab script(s) | `code/labs/chNN_slug.py` (optionally `chNN_slug_b.py` ...) |
| Figures | written by the lab to `docs/figures/chNN/*.png` |
| Shared library | `code/scslib/` (lattices, fock, greens, plotting) |

Link to another chapter with a relative link, e.g. `[Chapter 14](ch14-dmft.md)`.
Include a figure with `![caption](../figures/chNN/name.png)`.

### The fixed chapter list (use these exact file names)

| NN | file | title |
|---|---|---|
| 01 | ch01-second-quantisation.md | Second quantisation and many-body Hilbert spaces |
| 02 | ch02-lattices-test-beds.md | Tight binding, Wannier functions and the lattice test beds (kagome, Lieb, honeycomb, pyrochlore ...) |
| 03 | ch03-greens-functions.md | Green's functions, spectral functions and the Matsubara formalism |
| 04 | ch04-linear-response.md | Linear response, Kubo formulas and susceptibilities |
| 05 | ch05-fermi-liquid.md | Fermi-liquid theory and its breakdown |
| 06 | ch06-hubbard-model.md | The Hubbard model: limits, symmetries and exact results |
| 07 | ch07-strong-coupling.md | Strong-coupling expansions: Heisenberg, t-J and ring exchange |
| 08 | ch08-anderson-kondo.md | The Anderson impurity model and the Kondo effect |
| 09 | ch09-mean-field.md | Mean-field theory (Hartree-Fock, Stoner, Néel) and where it fails |
| 10 | ch10-exact-diagonalisation.md | Exact diagonalisation and Lanczos methods |
| 11 | ch11-quantum-monte-carlo.md | Quantum Monte Carlo and the sign problem |
| 12 | ch12-dmrg-tensor-networks.md | DMRG and tensor networks |
| 13 | ch13-slave-particles.md | Slave bosons, slave rotors, Gutzwiller and RISB |
| 14 | ch14-dmft.md | Dynamical mean-field theory |
| 15 | ch15-beyond-dmft.md | Beyond DMFT: cluster, diagrammatic and GW+DMFT extensions |
| 16 | ch16-ab-initio-downfolding.md | From first principles to models: Wannier, cRPA, DFT+U and DFT+DMFT |
| 17 | ch17-rpa-instabilities.md | RPA, nesting, van Hove singularities and Fermi-surface instabilities |
| 18 | ch18-functional-rg.md | The functional renormalisation group |
| 19 | ch19-density-waves.md | Charge and spin density waves, bond order and loop currents |
| 20 | ch20-unconventional-sc.md | Unconventional superconductivity |
| 21 | ch21-nematic-intertwined.md | Nematicity and intertwined orders |
| 22 | ch22-quantum-magnetism.md | Quantum magnetism and spin waves |
| 23 | ch23-frustration.md | Geometric frustration: triangular, kagome, pyrochlore and Kitaev |
| 24 | ch24-spin-liquids.md | Quantum spin liquids |
| 25 | ch25-mott-physics.md | Mott insulators and the Mott transition |
| 26 | ch26-hunds-metals.md | Hund's metals |
| 27 | ch27-heavy-fermions.md | Heavy fermions and the Kondo lattice |
| 28 | ch28-cuprates-nickelates.md | Cuprates and nickelates |
| 29 | ch29-kagome-metals.md | Kagome metals |
| 30 | ch30-moire-flat-bands.md | Moiré materials and flat-band correlations |
| 31 | ch31-topology-correlations.md | Topology meets correlations |
| 32 | ch32-spectroscopy.md | Spectroscopy of correlated matter: ARPES, STM, optics, RIXS, neutrons |
| 33 | ch33-transport-strange-metals.md | Transport, strange metals and Planckian dissipation |
| 34 | ch34-research-frontiers.md | Research frontiers and how to publish correlated-electron work |

Appendices: `docs/appendices/a-math-toolbox.md`, `b-symmetry.md`,
`c-scslib.md`, `d-notation.md`, `e-reading-list.md`.

## Chapter template (keep the headings and their order)

```markdown
# Chapter NN — Title

!!! abstract "In this chapter"
    3-6 bullets: what the reader will be able to do.

**Prerequisites:** Chapters ... · **Lab:** `code/labs/chNN_slug.py` · **Test beds:** kagome, ...

## NN.1 First section
... full derivations, numbered key equations ...

## NN.k Worked example(s)

## Lab NN — title
How to run, what the script does, the figure(s) it makes (embed them),
what to look for, numbers it prints, and 2-3 "try this" variations.

## Quiz
## Practice problems
## Research project
## Further reading
```

### Theory sections

* Write for a strong PhD student: **full derivations, no "it can be shown"**.
  Every non-trivial step on its own line. State conventions (signs of t,
  Fourier conventions, units with hbar = k_B = 1 unless stated).
* Number important equations with `\tag{NN.k}` inside `$$ ... $$`.
* Connect every concept to real materials. Kagome (AV3Sb5 with A = K, Rb, Cs,
  CsTi3Bi5, FeGe, ScV6Sn6, Co3Sn2S2, Fe3Sn2, Mn3Sn, herbertsmithite ...) is the
  running thread; also use other 2D (cuprate CuO2 planes, 1T-TaS2, moiré
  TMDs, twisted bilayer graphene, alpha-RuCl3, Fe-based layers) and 3D
  (V2O3, NiO, SrVO3, Sr2RuO4, CeCoIn5/YbRh2Si2 heavy fermions, pyrochlore
  iridates, pyrochlore magnets, La3Ni2O7) systems where they fit.
* Use admonitions: `!!! note`, `!!! tip`, `!!! warning "Common mistake"`,
  `!!! example "Kagome check"`.

### Math (MkDocs + MathJax via pymdownx.arithmatex)

* Inline math `$...$`, display math in `$$ ... $$` on their own lines with a
  blank line before and after.
* Multi-line: `\begin{aligned} ... \end{aligned}` inside `$$ $$`.
* Inside an admonition or collapsible block, indent the math (and all
  content) by 4 spaces.
* Do not use `\label`/`\ref`; refer to "Eq. (NN.k)" in words.
* Avoid `|` inside table cells with math; use `\vert`.

### Lab scripts

* Pure Python 3 with numpy, scipy, matplotlib only. No other packages.
* Must run from the repository root: `python code/labs/chNN_slug.py`
  and finish in **under about 90 seconds** on one laptop core.
* Start with
  ```python
  import sys
  from pathlib import Path
  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
  from scslib import lattices, fock, greens
  from scslib.plotting import savefig, bandplot, plt
  ```
* Save every figure with `savefig(fig, NN, "name")` (goes to
  `docs/figures/chNN/name.png`). Print the key numbers with labels.
* Fixed random seeds. Check physics against a known limit and `assert` it
  (e.g. U = 0 limit, a sum rule, a known exact energy). A lab that prints
  "check passed" lines is better than one that only plots.
* Readable over clever: docstrings, comments explaining the physics.
* You **must run every lab** and fix it until it works, then embed the
  produced figures in the chapter and quote the printed numbers you got.

### scslib API (already written and tested; do not edit it)

```python
lat = lattices.kagome()            # chain, square, triangular, honeycomb, kagome,
                                   # lieb, cubic, bcc, fcc, pyrochlore; get_lattice(name)
lat.A, lat.B, lat.basis, lat.nb, lat.dim
lat.shells(nshell)                 # list of shells; shell s = list of (a, b, R, delta)
lat.hk(k, t=1.0 or {1: t1, 2: t2}, onsite=None)   # Bloch H, H_ab = -sum t e^{i k.delta}
lat.bands(ks, t)                   # (nk, nb) eigenvalues
ks, x, ticks, labels = lat.kpath(["G","K","M","G"], n=100)
lat.kgrid(n, shift=False)          # (n^d, d) Cartesian k grid
cl = lat.cluster((L1, L2), t=1.0, pbc=True)   # dict: pos, T (N,N) hopping matrix
                                   # (T_ij = -t), bonds {shell: [(i,j),...]}, index(cell,a), N
H, basis = fock.hubbard_hamiltonian(T, U, nup, ndn, mu=0.0)  # sparse; modes: up i -> bit i,
                                   # down i -> bit N+i
basis = fock.spinful_basis(N, nup, ndn); fock.FermionBasis(nmodes, groups)
phi = fock.apply_c(vec, b_from, b_to, mode, dagger=True)
rho = fock.density_matrix_1p(vec, basis)
H, sb = fock.heisenberg_hamiltonian(bonds, N, J=1.0, nup=None, Jz=None, h=0.0)  # spin-1/2,
                                   # bonds (i,j) or (i,j,Jij); H = sum J S_i.S_j
fock.sz_correlation(vec, sb, i, j)
greens.matsubara(beta, n, fermion=True); greens.fermi(e, beta); greens.bose(e, beta)
E0, V = greens.ground_state(H, k=1)        # dense if dim <= 400 else eigsh
G = greens.lanczos_green(H, phi, E0, z, sign=+1|-1)   # particle / hole branch, T = 0
greens.lorentzian(x, x0, eta)
```
Kagome conventions in scslib: lattice constant a = 1, NN distance 1/2,
with H = -t sum c^dag c the flat band sits at E = +2t, Dirac points at K at
E = -t, van Hove points at M at E = 0 (upper vHs) and E = -2t (lower vHs).
For t > 0 these are the "hole" conventions; state which sign you use.
Anything beyond this API: write it in the lab itself.

### Quiz (10-12 questions per chapter)

Mix single-answer and multiple-answer questions, and say which in the stem.
Questions must test understanding, not recall of trivia. Format:

```markdown
**Q3 (multiple answers).** Which statements about ... are true?

- **A.** ...
- **B.** ...
- **C.** ...
- **D.** ...

??? success "Answer and line-by-line reasoning"
    **A and C.**

    1. A is true because ...
    2. B is false because ...
    3. ...
```

### Practice problems (at least 8 per chapter)

Mix derivations, estimates for real materials, and short numerical tasks.
Each has a collapsible **line-by-line solution**:

```markdown
### Problem NN.3 — short title  (difficulty: ★★☆)

Statement ...

??? success "Solution (line by line)"
    **Step 1.** ...

    $$
    ...
    $$

    **Step 2.** ...
```
Solutions must be complete: every algebraic step, final result boxed with
`\boxed{}`, and a sanity check (limit, units, sign).

### Research project (one per chapter, detailed)

A project a capable reader can actually carry out and that, done well,
could lead to a paper. Use this structure:

```markdown
## Research project — Title

!!! info "At a glance"
    **Question:** ... **Test beds:** kagome X, 2D Y, 3D Z
    **Methods:** ... **Compute:** laptop / workstation / cluster (~core-hours)
    **Target journals:** e.g. Phys. Rev. B, Phys. Rev. Lett., npj Quantum Materials,
    Nature Communications (be realistic about which result fits which journal)

### Why it matters
### The open question (what is not known, stated precisely)
### Plan, step by step (with checkpoints and the expected numbers at each)
### What makes it publishable (the new result, figures the paper needs)
### Risks, controls and how to know you are wrong
### Starting point in this repository (which lab to extend and how)
```

**Be honest:** say that the reader must search arXiv for the latest work
before starting, because the field moves quickly; never claim a problem is
certainly unsolved. Prefer questions with a clear, checkable deliverable.

### References and honesty

* Cite only textbooks and papers you are **certain exist**, in the form
  "Author(s), *Journal* **vol**, page (year)" or book title and author.
  Never invent DOIs, arXiv numbers, page numbers or experimental values.
  If unsure of a detail, cite the book/review instead or omit the detail.
* Material parameters (U, J, t, T_CDW, T_c ...) only when well established;
  give ranges and say "typical" where appropriate.
* No claims that the reader "will" publish in a given journal.

### Length

Aim for **6000-9000 words per chapter** including quiz, problems and
project. Depth over breadth; derivations are the point of the course.
