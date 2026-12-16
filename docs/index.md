# Strongly Correlated Systems

**From second quantisation to research-level many-body physics, with kagome metals and other 2D and 3D materials as test beds.**

**Course website:** [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/) · **Source code:** [github.com/Gokaran-Shukla/strongly-correlated-systems](https://github.com/Gokaran-Shukla/strongly-correlated-systems)

This is a complete course on strongly correlated electrons. It is written for a reader who knows band theory and some DFT and wants to reach the level where they can start and finish original research in many-body theory: choose a model, pick the right method, run it, check it, and write it up.

<div class="grid cards" markdown>

- **34 chapters in 8 parts**: foundations, models, methods, instabilities, magnetism, materials, probes and research practice.
- **Full derivations**: every important result is derived step by step, with numbered equations.
- **34 runnable labs**: pure Python (numpy, scipy, matplotlib), each with built-in physics checks against exact limits.
- **Quizzes and problems**: 365 quiz questions and 298 practice problems, all with line-by-line answers.
- **A research project in every chapter**: a concrete question, the test-bed materials, a step-by-step plan with checkpoints, and what a paper would need.
- **Kagome throughout**: AV3Sb5, CsTi3Bi5, FeGe, ScV6Sn6, Co3Sn2S2, Mn3Sn and herbertsmithite, next to cuprates, nickelates, moiré systems, Hund's metals and heavy fermions.

</div>

## The parts

| Part | Chapters | What you learn |
|---|---|---|
| I · Foundations | 1–5 | Second quantisation, lattices and flat bands, Green's functions, linear response, Fermi liquids |
| II · Models | 6–9 | Hubbard, t-J and Heisenberg, Anderson and Kondo, mean-field theory and its failures |
| III · Methods | 10–16 | Exact diagonalisation, QMC, DMRG, slave particles and RISB, DMFT and beyond, cRPA and DFT+DMFT |
| IV · Instabilities | 17–21 | RPA, functional RG, density waves and bond order, unconventional superconductivity, nematicity |
| V · Magnetism | 22–24 | Spin waves, frustration, quantum spin liquids |
| VI · Materials | 25–31 | Mott insulators, Hund's metals, heavy fermions, cuprates and nickelates, kagome metals, moiré, topology with correlations |
| VII · Probes | 32–33 | ARPES, STM/QPI, optics, RIXS, neutrons, transport and strange metals |
| VIII · Research | 34 | Open problems, error analysis, reproducibility, writing and refereeing |

See the [course map](start/course-map.md) for every chapter and its research project, and [how to use this course](start/how-to-use.md) for suggested routes through it.

## Quick start

```bash
git clone https://github.com/Gokaran-Shukla/strongly-correlated-systems.git
cd strongly-correlated-systems
python -m pip install -r requirements.txt
python code/labs/ch02_lattices_test_beds.py     # kagome, Lieb, pyrochlore ... bands
mkdocs serve                                    # read the course at http://127.0.0.1:8000
```

!!! warning "Before you use a reference or a number"
    The text cites textbooks and papers, and quotes typical material parameters. These were written carefully but should be checked against the original source before you rely on them in your own paper. Research projects are starting points, not guarantees: search arXiv for recent work before you begin one.
