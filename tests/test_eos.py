"""Tests of the MBWR equation of state of the Lennard-Jones fluid (pydftlj/eos.py).

Run with:  python -m pytest tests/test_eos.py
"""
import numpy as np
import pytest
import torch

from pydftlj.eos import LJEOS, MBWR_PARAMETERS, A_TERMS, B_TERMS


def tensor(x):
    return torch.tensor(np.atleast_1d(x), dtype=torch.float64)


def value(x):
    return float(np.asarray(x).ravel()[0])


@pytest.mark.parametrize('model', sorted(MBWR_PARAMETERS))
def test_parameter_tables(model):
    """32 parameters, and each one used exactly once by the terms of Tables 5 and 6."""
    assert len(MBWR_PARAMETERS[model]) == 32
    used = sorted(j for _, j, _ in A_TERMS + B_TERMS)
    assert used == list(range(32))


def test_jzg_critical_point():
    """Johnson et al. (1993) constrained the fit to Tc = 1.313 and rho_c = 0.310 (section 4.1).
    The set rounded to 4 significant figures gave Tc = 1.318 and rho_c = 0.313."""
    rho_c, T_c, p_c = (float(v) for v in LJEOS(model='MBWR').critical_point())
    assert abs(T_c - 1.313) < 1e-3
    assert abs(rho_c - 0.310) < 1e-3
    assert abs(p_c - 0.13) < 2e-3


# (T, rho, P, error) from Table 2 of Johnson et al. (1993), dense liquid at low temperature.
# The parameter set rounded to 4 significant figures misses four of these points by 0.03 to 0.07.
TABLE2 = [(0.70, 0.80, -0.525, 0.007), (0.75, 0.80, -0.256, 0.005), (0.80, 0.70, -0.649, 0.005),
          (0.80, 0.80, 0.014, 0.007), (0.85, 0.80, 0.273, 0.007), (0.70, 0.90, 1.140, 0.010),
          (0.75, 0.90, 1.503, 0.009), (0.80, 0.90, 1.870, 0.010)]


@pytest.mark.parametrize('T, rho, P, error', TABLE2)
def test_jzg_pressure_against_simulation(T, rho, P, error):
    """Pressure within 0.03 of the simulations used in the fit (the fit has a mean absolute deviation of 0.017)."""
    p = value(LJEOS(model='MBWR').p(tensor(rho), T))
    assert abs(p - P) < 0.03


def test_jzg_coexistence_against_lotfi():
    """Saturated liquid at T = 0.77: Lotfi, Vrabec and Fischer (1992) give 0.8126 (the rounded set gave 0.8145)."""
    rho_v, rho_l, p, mu = (float(v) for v in LJEOS(model='MBWR').coexistence(0.77))
    assert abs(rho_l - 0.8126) < 1e-3


@pytest.mark.parametrize('model', sorted(MBWR_PARAMETERS))
@pytest.mark.parametrize('T', [0.7, 1.0, 2.0])
def test_thermodynamic_consistency(model, T):
    """mu = df/drho, p = rho mu - f and the derivatives of p, by finite differences."""
    eos = LJEOS(model=model)
    rho = np.array([0.01, 0.3, 0.6, 0.85])
    h, h2 = 1e-6, 1e-3                    # steps of the first and second differences
    f = lambda r: np.asarray(eos.f(tensor(r), T), dtype=float)
    mu = np.asarray(eos.mu(tensor(rho), T), dtype=float)
    p = lambda r: np.asarray(eos.p(tensor(r), T), dtype=float)
    assert np.allclose(mu, (f(rho + h) - f(rho - h))/(2*h), rtol=1e-6, atol=1e-7)
    assert np.allclose(p(rho), rho*mu - f(rho), rtol=1e-10, atol=1e-12)
    assert np.allclose(np.asarray(eos.dpdrho(tensor(rho), T), dtype=float), (p(rho + h) - p(rho - h))/(2*h), rtol=1e-6, atol=1e-7)
    assert np.allclose(np.asarray(eos.d2pdrho2(tensor(rho), T), dtype=float),
                       (p(rho + h2) - 2*p(rho) + p(rho - h2))/h2**2, rtol=1e-4, atol=1e-4)


def test_unknown_model():
    with pytest.raises(ValueError):
        LJEOS(model='XYZ').p(tensor(0.5), 1.0)
