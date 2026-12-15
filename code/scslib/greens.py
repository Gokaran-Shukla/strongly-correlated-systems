"""Green's-function helpers (Chapters 3, 10, 14 and later)."""
from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as spla


def matsubara(beta: float, n: int, fermion: bool = True) -> np.ndarray:
    """First n non-negative Matsubara frequencies."""
    m = np.arange(n)
    return (2 * m + 1) * np.pi / beta if fermion else 2 * m * np.pi / beta


def fermi(e, beta):
    return 0.5 * (1.0 - np.tanh(0.5 * beta * np.asarray(e)))


def bose(e, beta):
    return 1.0 / np.expm1(beta * np.asarray(e))


def lanczos_coefficients(H, v0, niter=200, tol=1e-12):
    """Lanczos tridiagonalisation started from v0 (not normalised).

    Returns (norm2 of v0, a list, b list) with b[n] coupling n and n+1."""
    nrm2 = float(np.vdot(v0, v0).real)
    if nrm2 < tol:
        return 0.0, np.zeros(1), np.zeros(0)
    v = v0 / np.sqrt(nrm2)
    vprev = np.zeros_like(v)
    a, b = [], []
    beta = 0.0
    for _ in range(niter):
        w = H @ v - beta * vprev
        alpha = float(np.vdot(v, w).real)
        w = w - alpha * v
        a.append(alpha)
        beta = float(np.linalg.norm(w))
        if beta < tol:
            break
        b.append(beta)
        vprev, v = v, w / beta
    return nrm2, np.array(a), np.array(b[: len(a) - 1])


def continued_fraction(z, nrm2, a, b):
    """G(z) = nrm2 / (z - a0 - b0^2 / (z - a1 - b1^2/(...)))."""
    z = np.asarray(z, complex)
    g = np.zeros_like(z)
    for n in range(len(a) - 1, -1, -1):
        bn2 = b[n] ** 2 if n < len(b) else 0.0
        g = 1.0 / (z - a[n] - bn2 * g)
    return nrm2 * g


def lanczos_green(H, phi, E0, z, sign=+1, niter=200):
    """Zero-temperature Green's function branch via Lanczos.

    sign=+1 (particle):  <phi| 1/(z - (H - E0)) |phi>
    sign=-1 (hole):      <phi| 1/(z + (H - E0)) |phi>
    Here ``phi`` is c^dag|GS> (particle) or c|GS> (hole)."""
    nrm2, a, b = lanczos_coefficients(H, phi, niter)
    if nrm2 == 0.0:
        return np.zeros_like(np.asarray(z, complex))
    if sign > 0:
        return continued_fraction(z, nrm2, a - E0, b)
    return -continued_fraction(-np.asarray(z, complex), nrm2, a - E0, b)


def ground_state(H, k=1):
    """Lowest eigenpair(s) of a sparse Hermitian matrix (dense fallback)."""
    dim = H.shape[0]
    if dim <= 400:
        w, v = np.linalg.eigh(H.toarray() if hasattr(H, "toarray") else H)
        return w[:k], v[:, :k]
    w, v = spla.eigsh(H, k=k, which="SA")
    o = np.argsort(w)
    return w[o], v[:, o]


def lorentzian(x, x0, eta):
    return eta / np.pi / ((x - x0) ** 2 + eta ** 2)
