"""Tests of pydftlj/aux.py.

lj_potential takes the cut-off as a distance (same unit as r and sigma), as the cut_off of DFT.set_fluid_properties.
Up to 2026-12-04 it cut at r > rcut*sigma while shifting by the value at r = rcut, so for sigma != 1 the cut point was
wrong and, with the shift, the potential was discontinuous.

rcut=None gives the full potential (added 2026-12-05); parse_functional is shared by the 3D and radial solvers.

Run with:  python -m pytest tests/test_aux.py
"""
import numpy as np
import pytest

from pydftlj.aux import lj_potential, parse_functional


def lj(r, sigma, epsilon):
    return 4*epsilon*((sigma/r)**12 - (sigma/r)**6)


@pytest.mark.parametrize('sigma, epsilon, rcut', [(1.0, 1.0, 2.5), (3.3, 80.0, 14.0), (0.5, 2.0, 1.2)])
def test_cut_at_absolute_distance(sigma, epsilon, rcut):
    """Zero beyond rcut, the full potential up to rcut (no shift)."""
    r = np.linspace(0.9*sigma, 2*rcut, 2001)
    v = lj_potential(r, sigma, epsilon, rcut, shift_cutoff=False)
    assert np.all(v[r > rcut] == 0.0)
    inside = r <= rcut
    assert np.allclose(v[inside], lj(r[inside], sigma, epsilon), rtol=1e-14, atol=0.0)


@pytest.mark.parametrize('sigma, epsilon, rcut', [(1.0, 1.0, 2.5), (3.3, 80.0, 14.0), (0.5, 2.0, 1.2)])
def test_shifted_potential_is_continuous(sigma, epsilon, rcut):
    """With the shift, the potential is u_LJ(r) - u_LJ(rc) inside and tends to zero at rc."""
    r = np.linspace(0.9*sigma, 2*rcut, 2001)
    v = lj_potential(r, sigma, epsilon, rcut, shift_cutoff=True)
    inside = r <= rcut
    assert np.allclose(v[inside], lj(r[inside], sigma, epsilon) - lj(rcut, sigma, epsilon), rtol=1e-14, atol=1e-14*epsilon)
    assert np.all(v[r > rcut] == 0.0)
    just_inside = lj_potential(np.array([rcut*(1 - 1e-9)]), sigma, epsilon, rcut, shift_cutoff=True)[0]
    assert abs(just_inside) < 1e-7*epsilon


@pytest.mark.parametrize('shift', [False, True])
def test_no_cutoff_gives_the_full_potential(shift):
    """rcut=None: the full LJ potential at any distance; the shift has nothing to shift."""
    r = np.linspace(0.9, 40.0, 500)
    assert np.array_equal(lj_potential(r, 1.0, 1.0, None, shift_cutoff=shift), lj(r, 1.0, 1.0))
    assert np.array_equal(lj_potential(r, 1.0, 1.0), lj(r, 1.0, 1.0))


@pytest.mark.parametrize('name, expected', [('WBI', ('WBI', None)), ('aWBII+MMFA', ('aWBII', 'MMFA')),
                                            ('RF+WDA', ('RF', 'WDA')), ('WBII+MFA', ('WBII', 'MFA'))])
def test_parse_functional(name, expected):
    assert parse_functional(name) == expected


@pytest.mark.parametrize('name', ['XYZ', 'WBI+', 'WBI+MFT', 'WBI+MMFA+WDA', '', 'wbi'])
def test_parse_functional_rejects_unknown_names(name):
    with pytest.raises(ValueError):
        parse_functional(name)
