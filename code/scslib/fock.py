"""Fock-space tools for exact diagonalisation (Chapters 1, 6, 10 and later).

States are Python integers whose bits are mode occupations (Jordan-Wigner
ordering).  For spinful fermions on N sites the mode of (site i, spin up) is
bit i and (site i, spin down) is bit N + i.  Fermionic signs follow from this
ordering: c_m |n> picks up (-1)^(number of occupied modes with index < m).

Main entry points
-----------------
FermionBasis(nmodes, nparticles=None, sector=None)
hubbard_hamiltonian(T, U, nup, ndn, mu=0.0)      -> (H sparse, basis)
spin_basis(N, nup=None)                          -> SpinBasis
heisenberg_hamiltonian(bonds, N, J=1.0, nup=None, Jz=None) -> (H, basis)
apply_c(vec, b_from, b_to, mode, dagger)         -> vector in b_to
"""
from __future__ import annotations

import itertools

import numpy as np
import scipy.sparse as sp


def popcount(x: int) -> int:
    return bin(x).count("1")


def fsign(state: int, mode: int) -> int:
    """(-1)^(number of occupied modes below ``mode``)."""
    return -1 if popcount(state & ((1 << mode) - 1)) % 2 else 1


class FermionBasis:
    """Basis of Fock states.

    ``nmodes``      total number of modes.
    ``groups``      optional list of (list_of_modes, n) fixing the particle
                    number inside each group (e.g. up modes and down modes).
    If no groups are given all 2^nmodes states are kept.
    """

    def __init__(self, nmodes: int, groups=None):
        self.nmodes = nmodes
        if groups is None:
            states = list(range(1 << nmodes))
        else:
            per_group = []
            for modes, n in groups:
                per_group.append([sum(1 << m for m in occ)
                                  for occ in itertools.combinations(modes, n)])
            states = sorted(sum(c) for c in itertools.product(*per_group))
        self.states = np.array(states, dtype=np.int64)
        self.index = {int(s): i for i, s in enumerate(states)}

    def __len__(self):
        return len(self.states)


def spinful_basis(N: int, nup: int, ndn: int) -> FermionBasis:
    return FermionBasis(2 * N, [(range(N), nup), (range(N, 2 * N), ndn)])


def hubbard_hamiltonian(T, U, nup, ndn, mu=0.0, basis=None):
    """Hubbard model H = sum_{ij,s} T_ij c^dag_is c_js + U sum_i n_iu n_id - mu N.

    ``T`` is an (N, N) Hermitian hopping matrix (use ``Lattice.cluster``).
    ``U`` may be a scalar or a length-N array.
    Returns (H as scipy CSR matrix, basis)."""
    T = np.asarray(T)
    N = T.shape[0]
    Uv = np.full(N, U, float) if np.isscalar(U) else np.asarray(U, float)
    basis = basis or spinful_basis(N, nup, ndn)
    rows, cols, vals = [], [], []
    hops = [(i, j, T[i, j]) for i in range(N) for j in range(N)
            if i != j and T[i, j] != 0]
    for col, s in enumerate(basis.states):
        s = int(s)
        # diagonal: U n_up n_dn - mu N + on-site T_ii
        up = s & ((1 << N) - 1)
        dn = s >> N
        diag = float(np.dot(Uv, [((up >> i) & 1) * ((dn >> i) & 1) for i in range(N)]))
        diag -= mu * popcount(s)
        diag += sum(T[i, i].real * (((up >> i) & 1) + ((dn >> i) & 1)) for i in range(N))
        rows.append(col); cols.append(col); vals.append(diag)
        # hopping c^dag_i c_j for each spin
        for off in (0, N):
            for i, j, t in hops:
                mi, mj = i + off, j + off
                if not (s >> mj) & 1 or (s >> mi) & 1:
                    continue
                sgn = fsign(s, mj)
                s1 = s ^ (1 << mj)
                sgn *= fsign(s1, mi)
                s2 = s1 | (1 << mi)
                rows.append(basis.index[s2]); cols.append(col); vals.append(sgn * t)
    dim = len(basis)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim))
    return H, basis


def apply_c(vec, b_from: FermionBasis, b_to: FermionBasis, mode: int, dagger: bool):
    """Apply c_mode (or c^dag_mode) to a vector expressed in ``b_from``."""
    out = np.zeros(len(b_to), dtype=np.result_type(vec, float))
    for n, s in enumerate(b_from.states):
        s = int(s)
        occ = (s >> mode) & 1
        if dagger == bool(occ):
            continue
        s2 = s ^ (1 << mode)
        out[b_to.index[s2]] += fsign(s, mode) * vec[n]
    return out


def density_matrix_1p(vec, basis: FermionBasis, nmodes=None):
    """One-particle density matrix rho_ij = <c^dag_i c_j> for a state vector."""
    nm = nmodes or basis.nmodes
    rho = np.zeros((nm, nm), complex)
    for n, s in enumerate(basis.states):
        s = int(s)
        a = vec[n]
        if a == 0:
            continue
        for j in range(nm):
            if not (s >> j) & 1:
                continue
            sg = fsign(s, j)
            s1 = s ^ (1 << j)
            for i in range(nm):
                if (s1 >> i) & 1:
                    continue
                s2 = s1 | (1 << i)
                m = basis.index.get(s2)
                if m is not None:
                    rho[i, j] += np.conj(vec[m]) * sg * fsign(s1, i) * a
    return rho


# ------------------------------------------------------------- spin-1/2
class SpinBasis:
    """Spin-1/2 basis; bit i = 1 means site i is up. ``nup`` fixes S^z_tot."""

    def __init__(self, N: int, nup=None):
        self.N = N
        if nup is None:
            states = list(range(1 << N))
        else:
            states = sorted(sum(1 << m for m in occ)
                            for occ in itertools.combinations(range(N), nup))
        self.states = np.array(states, dtype=np.int64)
        self.index = {int(s): i for i, s in enumerate(states)}

    def __len__(self):
        return len(self.states)


def spin_basis(N, nup=None):
    return SpinBasis(N, nup)


def heisenberg_hamiltonian(bonds, N, J=1.0, nup=None, Jz=None, h=0.0, basis=None):
    """XXZ Heisenberg model H = sum_<ij> J_ij [ (S+S- + S-S+)/2 + Delta S^z S^z ]
    - h sum S^z.

    ``bonds`` is a list of (i, j) or (i, j, J_ij).  ``Jz`` (if given) replaces
    J for the S^z S^z term (same factor for all bonds, Jz/J ratio)."""
    basis = basis or SpinBasis(N, nup)
    bl = [(b[0], b[1], b[2] if len(b) > 2 else J) for b in bonds]
    ratio = 1.0 if Jz is None else Jz / J
    rows, cols, vals = [], [], []
    for col, s in enumerate(basis.states):
        s = int(s)
        diag = -h * (popcount(s) - N / 2)
        for i, j, Jij in bl:
            si = (s >> i) & 1
            sj = (s >> j) & 1
            diag += Jij * ratio * (0.25 if si == sj else -0.25)
            if si != sj:
                s2 = s ^ ((1 << i) | (1 << j))
                rows.append(basis.index[s2]); cols.append(col); vals.append(0.5 * Jij)
        rows.append(col); cols.append(col); vals.append(diag)
    dim = len(basis)
    return sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim)), basis


def sz_correlation(vec, basis: SpinBasis, i: int, j: int) -> float:
    """<S^z_i S^z_j> in a state vector."""
    s = basis.states
    zi = ((s >> i) & 1) - 0.5
    zj = ((s >> j) & 1) - 0.5
    return float(np.sum(np.abs(vec) ** 2 * zi * zj))
