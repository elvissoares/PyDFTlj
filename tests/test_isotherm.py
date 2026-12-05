"""Tests of DFT.calculate_isotherm (pydftlj/dft.py).

When every attempt at one pressure fails, the isotherm must report NaN at that pressure and continue from the last
converged profile. Before 2026-12-04 the failed (NaN) state became the initial condition of all the following pressures,
which turned the rest of the isotherm into NaN (seen in Example6 in single precision).

Small system: methane-like LJ fluid (sigma = 3.73 A, epsilon/kB = 148 K, cut-off 14 A) around one carbon atom in a
cubic cell of 12 A, at 300 K, on the CPU in double precision. Needs ase.

Run with:  python -m pytest tests/test_isotherm.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ase = pytest.importorskip('ase')
from ase import Atoms

from pydftlj import optimizer as optmod
from pydftlj.dft import DFT

FORCEFIELD = Path(__file__).resolve().parents[1] / 'examples' / 'parameters' / 'DREIDING-forcefield.dat'
PRESSURES = np.array([1.0, 5.0, 10.0, 20.0])


def make_system():
    dft = DFT(functional='WBI+MMFA', device='cpu', precision='double', verbose=False)
    dft.set_fluid_properties(sigma=3.73, epsilon=148.0, mass=16.043, cut_off=14.0)
    dft.set_gridsize(0.5)
    dft.set_geometry_from_ase(Atoms('C', positions=[(6.0, 6.0, 6.0)], cell=(12.0, 12.0, 12.0), pbc=True))
    dft.calculate_external_potential_lj(forcefield_path=str(FORCEFIELD))
    dft.set_temperature(300.0)
    return dft


def run_isotherm(tmp_path, monkeypatch, fail_at=None):
    """Isotherm over PRESSURES; with fail_at, every attempt at that pressure is forced to diverge (state set to NaN)."""
    monkeypatch.chdir(tmp_path)
    dft = make_system()
    if fail_at is not None:
        original_run = optmod.Anderson.run

        def run(self, *args, **kwargs):
            if np.isclose(dft.calculate_rho_from_pbar(fail_at), dft.rhob):
                with torch.no_grad():
                    dft.state[dft.allowed] = float('nan')
                dft.apply_update()
                self.converged = False
                return float('nan'), 1
            return original_run(self, *args, **kwargs)

        monkeypatch.setattr(optmod.Anderson, 'run', run)
    dft.calculate_isotherm(PRESSURES, filename=str(tmp_path / 'iso'))
    return pd.read_csv(tmp_path / 'iso.dat')['Absolute adsorption (molecules/uc)'].to_numpy(), dft


def test_isotherm_converges(tmp_path, monkeypatch):
    """Reference isotherm: finite and increasing with the pressure."""
    nabs, _ = run_isotherm(tmp_path, monkeypatch)
    assert np.all(np.isfinite(nabs))
    assert np.all(np.diff(nabs) > 0)


def test_failed_point_does_not_propagate(tmp_path, monkeypatch):
    """A point where all attempts fail is NaN; the following points continue from the last converged profile and
    agree with the reference isotherm (to the tolerance of the solver)."""
    (tmp_path / 'ref').mkdir()
    reference, _ = run_isotherm(tmp_path / 'ref', monkeypatch)
    monkeypatch.undo()
    nabs, dft = run_isotherm(tmp_path, monkeypatch, fail_at=PRESSURES[1])
    assert np.isnan(nabs[1])
    assert np.all(np.isfinite(nabs[[0, 2, 3]]))
    assert np.allclose(nabs[[0, 2, 3]], reference[[0, 2, 3]], rtol=1e-3)
    assert bool(torch.isfinite(dft.rho).all())


def test_external_potential_without_cutoff():
    """cut_off=None: the solid-fluid potential is the full LJ one (it used to raise a TypeError)."""
    dft = DFT(functional='WBI+MMFA', device='cpu', precision='double', verbose=False)
    dft.set_fluid_properties(sigma=3.73, epsilon=148.0, mass=16.043, cut_off=None)
    dft.set_gridsize(1.0)
    dft.set_geometry_from_ase(Atoms('C', positions=[(6.0, 6.0, 6.0)], cell=(12.0, 12.0, 12.0), pbc=True))
    dft.calculate_external_potential_lj(forcefield_path=str(FORCEFIELD))
    V = dft.Vext_raw.numpy()
    assert np.isfinite(V).all() and V.min() < 0.0
    # the same cell with a cut-off larger than the largest distance of the minimum image has the same potential
    ref = DFT(functional='WBI+MMFA', device='cpu', precision='double', verbose=False)
    ref.set_fluid_properties(sigma=3.73, epsilon=148.0, mass=16.043, cut_off=100.0)
    ref.set_gridsize(1.0)
    ref.set_geometry_from_ase(Atoms('C', positions=[(6.0, 6.0, 6.0)], cell=(12.0, 12.0, 12.0), pbc=True))
    ref.calculate_external_potential_lj(forcefield_path=str(FORCEFIELD))
    assert np.allclose(V, ref.Vext_raw.numpy(), rtol=1e-12)
