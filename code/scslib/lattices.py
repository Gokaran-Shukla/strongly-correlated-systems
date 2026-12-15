"""Lattice test beds used throughout the course.

Every lattice is a Bravais lattice (rows of ``A`` are primitive vectors, in
Cartesian coordinates) plus a basis of sites (rows of ``basis``, Cartesian).
Neighbour shells are found automatically by distance, so the same code gives
nearest (shell 1), next-nearest (shell 2), ... hoppings on every lattice.

Conventions
-----------
* Hopping Hamiltonian  H = - sum_{<ij>, shell s} t_s (c_i^dag c_j + h.c.).
* Bloch Hamiltonian in the "atomic" (basis-position) gauge:
      H_ab(k) = - sum_s t_s sum_{delta in shell s, a->b} exp(i k . delta),
  where delta = (R + r_b) - r_a.  Eigenvalues do not depend on the gauge;
  Berry phases and form factors do (see Chapter 2).

Available builders: chain, square, triangular, honeycomb, kagome, lieb,
cubic, bcc, fcc, pyrochlore.  ``get_lattice(name)`` returns one by name.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

_TOL = 1e-6


@dataclass
class Lattice:
    name: str
    A: np.ndarray                      # (d, d) primitive vectors (rows)
    basis: np.ndarray                  # (nb, d) Cartesian site positions
    hs_points: dict = field(default_factory=dict)  # label -> Cartesian k
    default_path: list = field(default_factory=list)

    def __post_init__(self):
        self.A = np.atleast_2d(np.asarray(self.A, float))
        self.basis = np.atleast_2d(np.asarray(self.basis, float))
        self._shells = None

    # ------------------------------------------------------------------ geometry
    @property
    def dim(self) -> int:
        return self.A.shape[0]

    @property
    def nb(self) -> int:
        """Number of sites per unit cell."""
        return self.basis.shape[0]

    @property
    def B(self) -> np.ndarray:
        """Reciprocal primitive vectors (rows), with A @ B.T = 2 pi 1."""
        return 2 * np.pi * np.linalg.inv(self.A).T

    def shells(self, nshell: int = 3, rmax: int = 3):
        """Return list of shells; shell s (1-based) is a list of directed bonds
        (a, b, R, delta) with |delta| equal to the s-th smallest distance."""
        if self._shells is not None and len(self._shells) >= nshell:
            return self._shells[:nshell]
        rng = range(-rmax, rmax + 1)
        cand = []
        for R in itertools.product(rng, repeat=self.dim):
            R = np.array(R)
            Rc = R @ self.A
            for a in range(self.nb):
                for b in range(self.nb):
                    d = Rc + self.basis[b] - self.basis[a]
                    dist = np.linalg.norm(d)
                    if dist > _TOL:
                        cand.append((dist, a, b, tuple(R), d))
        dists = np.unique(np.round([c[0] for c in cand], 6))
        out = []
        for s in range(min(nshell, len(dists))):
            ds = dists[s]
            out.append([(a, b, R, d) for (dist, a, b, R, d) in cand
                        if abs(dist - ds) < 1e-5])
        self._shells = out
        return out

    def shell_distance(self, s: int) -> float:
        return float(np.linalg.norm(self.shells(s)[s - 1][0][3]))

    # ------------------------------------------------------------- k space
    def hk(self, k, t=1.0, onsite=None) -> np.ndarray:
        """Bloch Hamiltonian at Cartesian momentum ``k``.

        ``t`` is a float (nearest neighbours only) or a dict {shell: t_s}.
        ``onsite`` is an optional length-nb array of site energies.
        """
        tdict = {1: t} if np.isscalar(t) else dict(t)
        k = np.asarray(k, float)
        H = np.zeros((self.nb, self.nb), complex)
        for s, ts in tdict.items():
            for a, b, R, d in self.shells(max(tdict))[s - 1]:
                H[a, b] += -ts * np.exp(1j * k @ d)
        if onsite is not None:
            H += np.diag(onsite)
        return H

    def bands(self, ks, t=1.0, onsite=None) -> np.ndarray:
        """Eigenvalues (nk, nb) along an array of k points (nk, d)."""
        return np.array([np.linalg.eigvalsh(self.hk(k, t, onsite)) for k in ks])

    def kpath(self, labels=None, n: int = 100):
        """Straight-line path through high-symmetry points.

        Returns (ks, x, ticks, labels): k points (nk, d), cumulative distance x,
        tick positions and tick labels for plotting."""
        labels = labels or self.default_path
        pts = [np.asarray(self.hs_points[l], float) for l in labels]
        ks, x, ticks = [], [], [0.0]
        x0 = 0.0
        for p, q in zip(pts[:-1], pts[1:]):
            seg = np.linspace(0, 1, n, endpoint=False)[:, None] * (q - p) + p
            dx = np.linalg.norm(q - p)
            ks.append(seg)
            x.append(x0 + np.linspace(0, dx, n, endpoint=False))
            x0 += dx
            ticks.append(x0)
        ks.append(pts[-1][None, :])
        x.append(np.array([x0]))
        return np.vstack(ks), np.concatenate(x), ticks, labels

    def kgrid(self, n: int, shift: bool = False) -> np.ndarray:
        """Uniform n^d Monkhorst-Pack-like grid in the first unit cell of k."""
        f = (np.arange(n) + (0.5 if shift else 0.0)) / n
        fr = np.array(list(itertools.product(f, repeat=self.dim)))
        return fr @ self.B

    # ------------------------------------------------------- finite clusters
    def cluster(self, L, t=1.0, pbc=True):
        """Finite L1 x L2 (x L3) cluster with periodic (or open) boundaries.

        Returns a dict with keys
          ``pos``   (N, d) site positions,
          ``T``     (N, N) real hopping matrix (T_ij = -t_s for each bond),
          ``bonds`` dict shell -> list of undirected (i, j) pairs (with
                    multiplicity if a tiny cluster wraps a bond twice),
          ``index`` function (cell tuple, basis a) -> site number.
        """
        L = tuple(int(x) for x in np.atleast_1d(L))
        assert len(L) == self.dim
        tdict = {1: t} if np.isscalar(t) else dict(t)
        cells = list(itertools.product(*[range(l) for l in L]))
        cidx = {c: n for n, c in enumerate(cells)}

        def index(c, a):
            return cidx[tuple(c)] * self.nb + a

        N = len(cells) * self.nb
        pos = np.array([np.array(c) @ self.A + self.basis[a]
                        for c in cells for a in range(self.nb)])
        T = np.zeros((N, N))
        bonds = {}
        shells = self.shells(max(tdict))
        for s, ts in tdict.items():
            blist = []
            for c in cells:
                for a, b, R, d in shells[s - 1]:
                    tgt = np.array(c) + np.array(R)
                    if not pbc and np.any((tgt < 0) | (tgt >= np.array(L))):
                        continue
                    tgt = tuple(tgt % np.array(L))
                    i, j = index(c, a), index(tgt, b)
                    if i == j:
                        continue
                    T[i, j] += -ts
                    if i < j:
                        blist.append((i, j))
            bonds[s] = blist
        return {"pos": pos, "T": T, "bonds": bonds, "index": index,
                "N": N, "L": L}


# ---------------------------------------------------------------- builders
s3 = np.sqrt(3.0)


def chain():
    lat = Lattice("chain", [[1.0]], [[0.0]],
                  {"G": [0.0], "X": [np.pi], "-X": [-np.pi]}, ["-X", "G", "X"])
    return lat


def square():
    return Lattice("square", [[1, 0], [0, 1]], [[0, 0]],
                   {"G": [0, 0], "X": [np.pi, 0], "M": [np.pi, np.pi]},
                   ["G", "X", "M", "G"])


def triangular():
    A = [[1, 0], [0.5, s3 / 2]]
    return Lattice("triangular", A, [[0, 0]],
                   {"G": [0, 0], "K": [4 * np.pi / 3, 0], "M": [np.pi, np.pi / s3]},
                   ["G", "K", "M", "G"])


def honeycomb():
    A = [[1.5, s3 / 2], [1.5, -s3 / 2]]           # NN distance = 1
    return Lattice("honeycomb", A, [[0, 0], [1, 0]],
                   {"G": [0, 0], "K": [2 * np.pi / 3, 2 * np.pi / (3 * s3)],
                    "M": [2 * np.pi / 3, 0]},
                   ["G", "K", "M", "G"])


def kagome():
    A = [[1, 0], [0.5, s3 / 2]]                     # NN distance = 1/2
    basis = [[0, 0], [0.5, 0], [0.25, s3 / 4]]
    return Lattice("kagome", A, basis,
                   {"G": [0, 0], "K": [4 * np.pi / 3, 0], "M": [np.pi, np.pi / s3]},
                   ["G", "K", "M", "G"])


def lieb():
    return Lattice("lieb", [[1, 0], [0, 1]], [[0, 0], [0.5, 0], [0, 0.5]],
                   {"G": [0, 0], "X": [np.pi, 0], "M": [np.pi, np.pi]},
                   ["G", "X", "M", "G"])


def cubic():
    p = np.pi
    return Lattice("cubic", np.eye(3), [[0, 0, 0]],
                   {"G": [0, 0, 0], "X": [p, 0, 0], "M": [p, p, 0], "R": [p, p, p]},
                   ["G", "X", "M", "G", "R", "X"])


def bcc():
    A = 0.5 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    p = 2 * np.pi
    return Lattice("bcc", A, [[0, 0, 0]],
                   {"G": [0, 0, 0], "H": [0, 0, p], "N": [0, p / 2, p / 2],
                    "P": [p / 2, p / 2, p / 2]},
                   ["G", "H", "N", "G", "P", "H"])


def fcc():
    A = 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    p = 2 * np.pi
    return Lattice("fcc", A, [[0, 0, 0]],
                   {"G": [0, 0, 0], "X": [0, p, 0], "W": [p / 2, p, 0],
                    "L": [p / 2, p / 2, p / 2], "K": [3 * p / 4, 3 * p / 4, 0]},
                   ["G", "X", "W", "L", "G", "K"])


def pyrochlore():
    A = 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])   # fcc, cubic a = 1
    basis = np.vstack([[0, 0, 0], A / 2])                     # NN = sqrt(2)/4
    f = fcc()
    return Lattice("pyrochlore", A, basis, f.hs_points, f.default_path)


_BUILDERS = {f.__name__: f for f in
             (chain, square, triangular, honeycomb, kagome, lieb,
              cubic, bcc, fcc, pyrochlore)}


def get_lattice(name: str) -> Lattice:
    return _BUILDERS[name]()


def available():
    return sorted(_BUILDERS)
