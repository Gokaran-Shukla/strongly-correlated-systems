"""Sanity tests for scslib. Run:  python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from scslib import fock, greens, lattices  # noqa: E402


def test_kagome_flat_band():
    lat = lattices.kagome()
    E = lat.bands(lat.kgrid(12))
    assert np.allclose(E[:, -1], 2.0)          # flat band at +2t
    assert abs(lat.shell_distance(1) - 0.5) < 1e-9


def test_lieb_flat_band():
    lat = lattices.lieb()
    E = lat.bands(lat.kgrid(10, shift=True))
    assert np.allclose(E[:, 1], 0.0)


def test_honeycomb_dirac_point():
    lat = lattices.honeycomb()
    E = np.linalg.eigvalsh(lat.hk(lat.hs_points["K"]))
    assert np.allclose(E, 0.0, atol=1e-10)


def test_pyrochlore_two_flat_bands():
    lat = lattices.pyrochlore()
    E = lat.bands(lat.kgrid(6, shift=True))
    assert np.allclose(E[:, 2:], 2.0)


def test_coordination_numbers():
    z = {"chain": 2, "square": 4, "triangular": 6, "honeycomb": 3, "cubic": 6,
         "bcc": 8, "fcc": 12}
    for name, zz in z.items():
        lat = lattices.get_lattice(name)
        assert len(lat.shells(1)[0]) == zz * lat.nb


def test_cluster_matches_bloch():
    lat = lattices.kagome()
    cl = lat.cluster((3, 3))
    e_real = np.sort(np.linalg.eigvalsh(cl["T"]))
    ks = (np.array([[i, j] for i in range(3) for j in range(3)]) / 3) @ lat.B
    e_k = np.sort(lat.bands(ks).ravel())
    assert np.allclose(e_real, e_k)


def test_hubbard_dimer():
    T = np.array([[0, -1.0], [-1.0, 0]])
    U = 4.0
    H, b = fock.hubbard_hamiltonian(T, U, 1, 1)
    E0 = np.linalg.eigvalsh(H.toarray())[0]
    assert np.isclose(E0, 0.5 * (U - np.sqrt(U**2 + 16)))


def test_hubbard_U0_free_fermions():
    lat = lattices.chain()
    cl = lat.cluster((6,))
    H, b = fock.hubbard_hamiltonian(cl["T"], 0.0, 3, 3)
    E0 = greens.ground_state(H)[0][0]
    eps = np.sort(np.linalg.eigvalsh(cl["T"]))
    # 6-site ring with 3 per spin: closed shell
    assert np.isclose(E0, 2 * eps[:3].sum())


def test_heisenberg_ring():
    bonds = [(i, (i + 1) % 4) for i in range(4)]
    H, b = fock.heisenberg_hamiltonian(bonds, 4, nup=2)
    assert np.isclose(np.linalg.eigvalsh(H.toarray())[0], -2.0)


def test_lanczos_green_sum_rule():
    T = np.array([[0, -1.0], [-1.0, 0]])
    H2, b2 = fock.hubbard_hamiltonian(T, 4.0, 1, 1)
    E, V = np.linalg.eigh(H2.toarray())
    gs = V[:, 0]
    H3, b3 = fock.hubbard_hamiltonian(T, 4.0, 2, 1)
    phi = fock.apply_c(gs, b2, b3, 0, dagger=True)
    w = np.linspace(-20, 20, 40001)
    G = greens.lanczos_green(H3, phi, E[0], w + 0.05j, +1)
    H1, b1 = fock.hubbard_hamiltonian(T, 4.0, 0, 1)
    chi = fock.apply_c(gs, b2, b1, 0, dagger=False)
    G += greens.lanczos_green(H1, chi, E[0], w + 0.05j, -1)
    A = -G.imag / np.pi
    assert abs(np.trapezoid(A, w) - 1.0) < 0.01
