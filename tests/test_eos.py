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


# ---------------------------------------------------------------------------------------------------------------------
# Coexistence at many temperatures at once (Calculate_CoexistenceCurve), against the one-temperature routine
# (Calculate_Coexistence, brentq on the pressure with brentq for each branch), which is the reference.
# ---------------------------------------------------------------------------------------------------------------------
from pydftlj.eos import LJcutEOS, PeTSEOS, _bracketed_newton

COEXISTENCE_EOS = {
    'MBWR': (lambda: LJEOS(model='MBWR'), 0.65),
    'PeTS': (lambda: PeTSEOS(), 0.65),
    # two van der Waals loops at the lowest temperatures: coexistence between the outermost branches
    'JZG+Johnson': (lambda: LJcutEOS(cutoff=2.5, shift_cutoff=True, correction='Johnson'), 0.72),
    # dimensional units (methane, epsilon in K, sigma in Angstrom)
    'methane': (lambda: LJEOS(sigma=3.704, epsilon=150.03), 0.65*150.03),
}


@pytest.mark.parametrize('name', sorted(COEXISTENCE_EOS))
def test_coexistence_curve_matches_one_temperature_routine(name):
    """rho_v, rho_l, p, mu and the spinodals agree with the one-temperature routines to 1e-9 (relative) up to 0.99 Tc,
    and temperatures without coexistence are NaN where the one-temperature routine raises ValueError."""
    make, kTmin = COEXISTENCE_EOS[name]
    eos = make()
    kTc = eos.critical_point()[1]
    kT = np.r_[np.linspace(kTmin, 0.99*kTc, 6), 1.02*kTc]
    curve = eos.coexistence_curve(kT)
    for j, t in enumerate(kT):
        try:
            ref = eos.coexistence(t)
        except ValueError:
            assert np.isnan(curve['rhov'][j]) and not curve['converged'][j]
            continue
        assert curve['converged'][j]
        new = (curve['rhov'][j], curve['rhol'][j], curve['p'][j], curve['mu'][j])
        assert np.allclose(new, ref, rtol=1e-9, atol=0), (t, new, ref)
        s = eos.spinodals(t)
        assert np.allclose((curve['rhosv'][j], curve['rhosl'][j]), s[[0, -1]], rtol=1e-9, atol=0)
        assert curve['nloops'][j] == len(s)//2
    assert np.isnan(curve['rhov'][-1]) and curve['nloops'][-1] == 0      # supercritical


@pytest.mark.parametrize('name', sorted(COEXISTENCE_EOS))
def test_coexistence_curve_equal_pressure_and_chemical_potential(name):
    """At the returned densities p_l = p_v and mu_l = mu_v to the round-off of the equation of state, also close to the
    critical point, where the densities themselves are ill-conditioned.

    The floor is the noise of the evaluation of p and mu: their standard deviation over densities perturbed by -20 to 20
    machine epsilons, at the liquid and at the vapor density (added in quadrature). It is not a fixed fraction of p: the
    MBWR pressure is a sum of large terms that cancel, and at the lowest temperatures (p ~ 1e-3) its noise is up to 2e-9
    relative to p. The residuals must be below 10 times this floor (observed: at most 4 times). Control: displacing the
    liquid density by 1e-10 relative, a density error far above round-off, breaks the criterion."""
    make, kTmin = COEXISTENCE_EOS[name]
    eos = make()
    kTc = eos.critical_point()[1]
    kT = np.r_[np.linspace(kTmin, 0.995*kTc, 8), kTc*(1 - np.logspace(-3, -5, 3))]
    c = eos.coexistence_curve(kT)
    ok = np.isfinite(c['rhov'])
    assert ok.sum() >= len(kT) - 1 and c['converged'][ok].all()
    t, rv, rl = (torch.tensor(c[k][ok], dtype=torch.float64) for k in ('kT', 'rhov', 'rhol'))
    pv, pl = eos.p(rv, t).numpy(), eos.p(rl, t).numpy()
    muv, mul = eos.mu(rv, t).numpy(), eos.mu(rl, t).numpy()
    eps = np.finfo(np.float64).eps
    k = torch.arange(-20, 21, dtype=torch.float64)

    def noise(f, rho):
        r = rho[:, None]*(1 + k[None, :]*eps)
        return f(r, t[:, None].expand_as(r)).std(dim=1).numpy()

    noise_p = np.hypot(noise(eos.p, rl), noise(eos.p, rv))
    noise_mu = np.hypot(noise(eos.mu, rl), noise(eos.mu, rv))
    assert np.all(np.abs(pl - pv) <= 10*noise_p)
    assert np.all(np.abs(mul - muv) <= 10*noise_mu)
    assert np.all(np.abs(c['p'][ok] - pl) <= 10*noise_p)
    # control: a density error of 1e-10 relative is detected at every temperature not too close to the critical point
    far = c['kT'][ok] < 0.99*kTc
    pl_shifted = eos.p(rl*(1 + 1e-10), t).numpy()
    assert np.all(np.abs(pl_shifted - pv)[far] > 10*noise_p[far])
    assert np.all(c['rhov'][ok] < c['rhosv'][ok]) and np.all(c['rhol'][ok] > c['rhosl'][ok])


def test_bracketed_newton():
    """Roots of x^3 - a in [0, 2] to machine precision, including a root at the end of the bracket and a start
    outside the region where Newton converges."""
    a = torch.tensor([1e-6, 0.5, 2.0, 8.0], dtype=torch.float64)
    fun = lambda x: (x**3 - a, 3*x**2)
    x, ok = _bracketed_newton(fun, torch.zeros_like(a), torch.full_like(a, 2.0), x0=torch.full_like(a, 1e-3))
    assert bool(ok.all())
    assert torch.allclose(x, a**(1/3), rtol=4e-16, atol=0)


@pytest.mark.parametrize('name', ['MBWR', 'methane', 'JZG+Johnson'])
def test_vle_matches_one_temperature_routine(name):
    """VLE(): temperatures from kTc down in steps of 0.001*(kTc - kTmin*epsilon) (kTmin in units of epsilon), the
    critical point as the first point of each branch, and at a sample of temperatures the coexistence of the
    one-temperature routine to 1e-9 (relative), or NaN where it raises ValueError. With JZG+Johnson (two van der Waals
    loops between kT ~ 1.00 and 1.03) the root finder used before (scipy.optimize.root with 'lm', continued from the
    critical point) went to the trivial solution rho_v = rho_l below kT ~ 1.03."""
    make, _ = COEXISTENCE_EOS[name]
    eos = make()
    rhoc, kTc, rho, kT, p = eos.VLE()
    n = len(kT)//2
    t = kT[n:]
    rhov, rhol, pl = rho[:n][::-1], rho[n:], p[n:]
    assert np.array_equal(kT[:n][::-1], t) and np.array_equal(p[:n][::-1], pl, equal_nan=True)
    assert t[0] == kTc and rhov[0] == rhoc and rhol[0] == rhoc
    assert np.allclose(np.diff(t), -0.001*(kTc - 0.62*eos.epsilon), rtol=1e-6, atol=0)
    assert n in (1001, 1002)                                           # about 1000 steps for any epsilon
    assert t[-1] <= 0.62*eos.epsilon < t[-2]
    finite = np.isfinite(rhov[1:])
    assert np.all(rhov[1:][finite] < rhol[1:][finite])
    for j in np.unique(np.linspace(1, n - 1, 25).astype(int)):
        try:
            ref = eos.coexistence(t[j])
        except ValueError:
            assert np.isnan(rhov[j]) and np.isnan(rhol[j])
            continue
        assert np.allclose((rhov[j], rhol[j], pl[j]), ref[:3], rtol=1e-9, atol=0), (t[j], rhov[j], rhol[j], ref)


def test_mbwr_coefficient_cache():
    """The cached a(T), b(T) give results bitwise equal to the coefficients computed at every call, for float and tensor
    temperatures, and the cache follows changes of temperature (value, new tensor, in-place change), of epsilon and of
    the model."""
    rho = torch.linspace(0.01, 0.9, 7, dtype=torch.float64)
    methods = ('fexc', 'muexc', 'pexc', 'dpexcdrho', 'd2pexcdrho2', 'p', 'mu')

    def fresh(eos, kT):
        eos._ab_cache = None
        out = [getattr(eos, m)(rho, kT).clone() for m in methods]
        eos._ab_cache = None
        return out

    eos = LJcutEOS(correction='Johnson')
    kT = torch.linspace(0.7, 1.2, 7, dtype=torch.float64)
    for T in (0.8, 0.8, 1.1, kT, kT, kT.clone()):
        cached = [getattr(eos, m)(rho, T) for m in methods]
        cached = [getattr(eos, m)(rho, T) for m in methods]          # second call from the cache
        assert all(torch.equal(x, y) for x, y in zip(cached, fresh(eos, T)))
        getattr(eos, 'p')(rho, T)                                      # leave the entry in the cache
    with torch.no_grad():
        kT.mul_(1.01)                                                  # in-place change of the cached tensor
    assert torch.equal(eos.p(rho, kT), fresh(eos, kT)[5])
    eos.p(rho, 0.9)
    eos.epsilon = 1.5
    assert torch.equal(eos.p(rho, 0.9), fresh(eos, 0.9)[5])
    eos.p(rho, 0.9)
    eos.model = 'NewMBWR'
    assert torch.equal(eos.p(rho, 0.9), fresh(eos, 0.9)[5])



def test_pets_diameter_tensor_and_float():
    """PeTSdiameter gives the same value for a float and a tensor temperature, without the NumPy 2 deprecation of
    np.exp on a tensor (an error with warnings turned into errors)."""
    import warnings
    from pydftlj.eos import PeTSdiameter
    kT = [0.7, 1.0, 1.3]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dt = PeTSdiameter(torch.tensor(kT, dtype=torch.float64))
        df = [PeTSdiameter(t) for t in kT]
    assert torch.is_tensor(dt)
    assert np.allclose(dt.numpy(), df, rtol=1e-15, atol=0)
