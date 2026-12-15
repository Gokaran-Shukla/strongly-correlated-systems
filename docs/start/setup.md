# Setup and running the labs

## Requirements

Python 3.10 or newer with numpy, scipy and matplotlib. To build the website you also need MkDocs Material.

```bash
python -m pip install -r requirements.txt
```

## Running a lab

Run every lab from the repository root:

```bash
python code/labs/ch14_dmft.py
```

Each lab:

* prints its key numbers and a line for each physics check it passes;
* stops with an `AssertionError` if a check fails;
* writes its figures to `docs/figures/chNN/`, which the chapter pages display;
* finishes in about a minute or less on one laptop core.

On machines with many cores, numpy may start many threads per lab. If you run several labs at once, limit threads first:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Run all labs and the library tests:

```bash
python -m pytest -q tests
for f in code/labs/*.py; do python "$f" || echo "FAILED: $f"; done
```

## The shared library `scslib`

The labs share a small library in `code/scslib/` with lattice builders (chain, square, triangular, honeycomb, kagome, Lieb, cubic, bcc, fcc, pyrochlore), Fock-space exact diagonalisation for Hubbard and Heisenberg models, and Green's-function helpers. Appendix C documents it.

## Building the website

```bash
mkdocs serve     # live preview at http://127.0.0.1:8000
mkdocs build     # static site in site/
```
