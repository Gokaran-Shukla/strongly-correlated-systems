# Strongly Correlated Systems

A complete course on strongly correlated electrons, from second quantisation to research level, with **kagome metals and other 2D and 3D materials as test beds**.

**Course website:** [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)

## What is inside

- **34 chapters in 8 parts**: foundations, models, methods, instabilities, magnetism, materials, probes and research practice
- **Full derivations** with numbered equations
- **34 runnable labs** in pure Python (numpy, scipy, matplotlib), each with assert-based checks against exact limits
- **365 quiz questions** (single and multiple answer) with line-by-line reasoning
- **298 practice problems** with line-by-line solutions
- **One research project per chapter**: question, test-bed materials, methods, step-by-step plan with checkpoints, what a paper needs, risks and controls
- **5 appendices**: math toolbox, symmetry and group theory, the `scslib` library, notation, annotated reading list

| Part | Chapters |
|---|---|
| I · Foundations | 1 Second quantisation · 2 Lattices and test beds · 3 Green's functions · 4 Linear response · 5 Fermi liquids |
| II · Models | 6 Hubbard · 7 Strong coupling (t-J, Heisenberg, ring exchange) · 8 Anderson and Kondo · 9 Mean-field theory |
| III · Methods | 10 Exact diagonalisation · 11 QMC · 12 DMRG and tensor networks · 13 Slave particles and RISB · 14 DMFT · 15 Beyond DMFT · 16 Wannier, cRPA, DFT+U, DFT+DMFT |
| IV · Instabilities | 17 RPA · 18 Functional RG · 19 Density waves and bond order · 20 Unconventional SC · 21 Nematic and intertwined orders |
| V · Magnetism | 22 Spin waves · 23 Frustration · 24 Quantum spin liquids |
| VI · Materials | 25 Mott · 26 Hund's metals · 27 Heavy fermions · 28 Cuprates and nickelates · 29 Kagome metals · 30 Moiré flat bands · 31 Topology and correlations |
| VII · Probes | 32 Spectroscopy · 33 Transport and strange metals |
| VIII · Research | 34 Research frontiers and how to publish |

## Quick start

```bash
git clone https://github.com/Gokaran-Shukla/strongly-correlated-systems.git
cd strongly-correlated-systems
python -m pip install -r requirements.txt
python -m pytest -q tests                       # library checks
python code/labs/ch02_lattices_test_beds.py     # run any lab from the repo root
mkdocs serve                                    # read the course locally
```

## Layout

```
docs/chapters/      34 chapters (Markdown + MathJax)
docs/appendices/    appendices A-E
docs/figures/       figures written by the labs
code/scslib/        shared library: lattices, Fock-space ED, Green's functions
code/labs/          one lab per chapter
tests/              tests for scslib
AUTHORING.md        chapter template and conventions
```

## A note on references and numbers

References and typical material parameters were written carefully, but check them against the original sources before relying on them. Research projects are starting points: search arXiv for recent work before you begin one.

## Licence

Text and figures: CC BY 4.0. Code: MIT. See `LICENSE`.
