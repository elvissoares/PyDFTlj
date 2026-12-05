"""Tests of the radial (spherically symmetric) solver, pydftlj/radial.py: stage E1 (functional, no minimization).

1. Bulk limit: with rho(r) = rho_b the weighted densities are the bulk ones, c1 = -beta*mu_exc of the equation of state
   of the functional, the grand potential density is -p and the residual vanishes (machine precision, double).
2. Transforms and weighted densities of a Gaussian density against analytic results and real-space quadrature.
3. Consistency: c1 against the functional derivative of the discrete excess free energy (autograd and finite
   differences), including the points next to r = 0, and continuity of c1 at r = 0.

4. Input checks and the warnings about the equation of state, the same as in the 3D solver.

Run with:  python -m pytest tests/test_radial.py
"""
import numpy as np
import pytest
import torch
from scipy.integrate import quad

from pydftlj.radial import RadialDFT
from pydftlj.eos import HSEOS
from pydftlj.aux import lj3dFT

# (functional, options of the constructor, cut-off, shift)
CONFIGS = [
    ('RF', {}, None, False),
    ('WBI', {}, None, False),
    ('WBII', {}, None, False),
    ('aWBI', {}, None, False),
    ('WBI+MFA', {}, 5.0, False),
    ('WBI+WDA', {}, 5.0, False),
    ('WBI+MMFA', {}, 5.0, False),
    ('WBI+MMFA', {}, None, False),
    ('WBI+MMFA', {'kernel': 'yukawa'}, 5.0, False),
    ('aWBI+MMFA', {'eos': 'PeTS'}, 2.5, True),
    ('WBII+WDA', {'eos': 'JZG-Johnson'}, 2.5, True),
]
IDS = [f"{f}-{o.get('kernel', 'quadrature')}-{o.get('eos', 'JZG')}-rc{rc}" for f, o, rc, _ in CONFIGS]


def make(functional, options, rc, shift, kT=1.5, rhob=0.7, rmax=6.0, dr=0.01):
    dft = RadialDFT(functional, verbose=False, **options)
    dft.set_fluid_properties(sigma=1.0, epsilon=1.0, cut_off=rc, shift_cutoff=shift)
    dft.set_geometry(rmax, dr)
    dft.set_temperature(kT if '+' in functional else 1.0)
    dft.set_bulk_density(rhob)
    return dft


# ---------------------------------------------------------------- 1. bulk limit
@pytest.mark.parametrize('functional, options, rc, shift', CONFIGS, ids=IDS)
def test_bulk_limit(functional, options, rc, shift):
    """rho(r) = rho_b: n3 = pi rho d^3/6, n2 = pi rho d^2, n2r = 0, c1 = -beta*mu_exc, omega = -p, Omega + pV = 0.
    mu_exc is taken directly from the equation of state: HSEOS for the hard spheres, the LJ EoS of the functional
    for WDA and MMFA, and HS + u_att(k=0)*rho for MFA (u_att(0) of the WCA two-Yukawa map, as in the 3D solver)."""
    dft = make(functional, options, rc, shift)
    dft.set_initial_condition('bulk')
    rb, d, kT = dft.rhob, dft.d, dft.kT
    t = torch.tensor(rb, dtype=torch.float64)

    assert torch.allclose(dft.n3, torch.full_like(dft.n3, np.pi*rb*d**3/6), rtol=1e-14, atol=0)
    assert torch.allclose(dft.n2, torch.full_like(dft.n2, np.pi*rb*d**2), rtol=1e-14, atol=0)
    assert float(dft.n2r.abs().max()) < 1e-15

    if dft.ljfunctional in ('WDA', 'MMFA'):
        muexc = float(dft.ljeos.muexc(t, kT))
        assert abs(dft.pb - float(dft.ljeos.p(t, kT))) < 1e-12*max(1.0, abs(dft.pb))
    else:
        muexc = kT*float(HSEOS(sigma=d, model=dft.fmtfunctional).betamu(t))
        if dft.ljfunctional == 'MFA':
            amft = float(lj3dFT(torch.zeros(1, dtype=torch.float64), 1.0, 1.0, cutoff=rc, shift_cutoff=shift, model='WCA')[0])
            muexc += amft*rb
    assert float((dft.c1 + muexc/kT).abs().max()) < 1e-13*max(1.0, abs(muexc/kT))

    scale = abs(dft.pb) + kT*rb
    assert float((dft.omega + dft.pb).abs().max()) < 1e-14*scale
    volume = 4*np.pi*dft.Rbox**3/3
    assert abs(float(dft.Omega)) < 1e-13*scale*volume
    assert float(dft.compute_force().abs().max()) < 1e-13


# ---------------------------------------------------------------- 2. transforms
A, S, RHOB = 0.3, 0.6, 0.4          # rho(r) = RHOB + A exp(-r^2/S^2)


def drho(x):
    return A*np.exp(-x**2/S**2)


def gaussian_dft(functional='WBI', rc=None):
    dft = RadialDFT(functional, verbose=False)
    dft.set_fluid_properties(sigma=1.0, epsilon=1.0, cut_off=rc)
    dft.set_geometry(6.0, 0.01)
    dft.set_temperature(1.0)
    dft.set_bulk_density(RHOB)
    rho = RHOB + A*torch.exp(-dft.r**2/S**2)
    return dft, rho


def test_sine_transform_gaussian():
    """f_hat(k) = A pi^(3/2) S^3 exp(-k^2 S^2/4) for the Gaussian, and the inverse transform, including r = 0."""
    dft, rho = gaussian_dft()
    exact = A*np.pi**1.5*S**3*torch.exp(-dft.k**2*S**2/4)
    assert float((dft.ft(rho - RHOB) - exact)[1:].abs().max()) < 1e-14
    assert float((dft.ift(exact) - (rho - RHOB)).abs().max()) < 1e-14


def test_j1_transform_pair():
    """The j1 transform followed by its inverse returns the radial field v(r) = r exp(-r^2/S^2) (v(0) = 0)."""
    dft, _ = gaussian_dft()
    v = dft.r*torch.exp(-dft.r**2/S**2)
    assert float((dft.ift_j1(dft.ft_j1(v)) - v).abs().max()) < 1e-13


def n3_real_space(x, a):
    """Volume integral of drho over a sphere of radius a centred at distance x from the origin."""
    if x == 0:
        return 4*np.pi*quad(lambda y: y*y*drho(y), 0, a, epsabs=1e-15)[0]
    v = np.pi/x*quad(lambda y: y*drho(y)*(a*a - (x - y)**2), abs(x - a), x + a, epsabs=1e-15, epsrel=1e-13)[0]
    if x < a:
        v += 4*np.pi*quad(lambda y: y*y*drho(y), 0, a - x, epsabs=1e-15)[0]
    return v


def n2_real_space(x, a):
    """Surface integral of drho over a sphere of radius a centred at distance x from the origin."""
    if x == 0:
        return 4*np.pi*a*a*drho(a)
    return 2*np.pi*a/x*quad(lambda y: y*drho(y), abs(x - a), x + a, epsabs=1e-15, epsrel=1e-13)[0]


def n2r_real_space(x, a):
    """n2r = -dn3/dr; the end-point terms of the Leibniz rule cancel, leaving two integrals over |x-a| < y < x+a."""
    if x == 0:
        return 0.0
    I1 = quad(lambda y: y*drho(y)*(a*a - (x - y)**2), abs(x - a), x + a, epsabs=1e-15, epsrel=1e-13)[0]
    I2 = quad(lambda y: y*drho(y)*(y - x), abs(x - a), x + a, epsabs=1e-15, epsrel=1e-13)[0]
    return np.pi*I1/x**2 - 2*np.pi*I2/x


POINTS = [0, 1, 2, 25, 49, 50, 51, 75, 130, 200]


def test_weighted_densities_gaussian():
    """n3, n2 and n2r of the Gaussian against real-space quadrature, d = sigma (a = 1/2), at r < a, r = a and r > a."""
    dft, rho = gaussian_dft()
    n = dft._weighted_densities(rho)
    a = 0.5
    for i in POINTS:
        x = i*dft.dr
        assert abs(float(n['n3'][i]) - (RHOB*np.pi/6 + n3_real_space(x, a))) < 1e-13
        assert abs(float(n['n2'][i]) - (RHOB*np.pi + n2_real_space(x, a))) < 1e-13
        assert abs(float(n['n2r'][i]) - n2r_real_space(x, a)) < 1e-12


def U(x, rc):
    """int_0^x s u_att(s) ds for the LJ potential with the BH split at sigma, cut at rc (not shifted)."""
    X = min(x, rc) if rc is not None else x
    if X <= 1.0:
        return 0.0
    return 4*((-X**-10/10 + X**-4/4) - (-1/10 + 1/4))


@pytest.mark.parametrize('rc', [5.0, None])
def test_attractive_convolution_gaussian(rc):
    """MMFA mean-field potential uint = rho (x) u_att of the Gaussian against the real-space radial formula
    (2 pi/r) int y drho(y) [U(r+y) - U(|r-y|)] dy, with the quadrature kernel (and its analytic tail when rc = None)."""
    dft, rho = gaussian_dft('WBI+MMFA', rc=rc)
    n = dft._weighted_densities(rho)
    for i in [1, 2, 50, 100, 150, 300]:
        x = i*dft.dr
        dev = 2*np.pi/x*quad(lambda y: y*drho(y)*(U(x + y, rc) - U(abs(x - y), rc)), 0, 6.0,
                             points=[1.0, abs(x - 1.0), x + 1.0], epsabs=1e-14, epsrel=1e-12, limit=200)[0]
        assert abs(float(n['uint'][i]) - (RHOB*float(dft.amft) + dev)) < 1e-9


# ---------------------------------------------------------------- 3. consistency of c1
def structured_profile(dft):
    """Smooth profile with a depletion at the origin and a peak at r = 1 (positive, bulk beyond r ~ 3)."""
    r = dft.r
    return dft.rhob*(1.0 + 0.8*torch.exp(-(r - 1.0)**2/0.3**2) - 0.5*torch.exp(-r**2/0.4**2))


@pytest.mark.parametrize('functional, options, rc, shift', CONFIGS, ids=IDS)
def test_c1_autograd(functional, options, rc, shift):
    """c1(r_i) = -(1/W_i) d(beta F_exc)/d rho_i for every domain point with r > 0, W_i = 4 pi r_i^2 dr."""
    dft = make(functional, options, rc, shift, rhob=0.5)
    rho = structured_profile(dft).requires_grad_(True)
    betaF = dft.excess_free_energy(rho)
    grad, = torch.autograd.grad(betaF, rho)
    n = dft._weighted_densities(rho.detach())
    c1hs, c1att, _ = dft._c1(rho.detach(), n)
    c1 = c1hs + c1att
    i = slice(1, dft.Nr)
    c1_auto = -grad[i]/dft.W[i]
    assert float((c1[i] - c1_auto).abs().max()) < 1e-10*(1.0 + float(c1[i].abs().max()))


@pytest.mark.parametrize('functional, options, rc, shift', [CONFIGS[1], CONFIGS[3], CONFIGS[5], CONFIGS[6]], ids=[IDS[1], IDS[3], IDS[5], IDS[6]])
def test_c1_finite_differences(functional, options, rc, shift):
    """Central differences of beta F_exc with respect to rho_i at r = dr, 2dr, 0.5 and 1.0, independent of autograd.
    dr = 0.05: the volume element at r = dr is about 4 pi dr^3, and with dr = 0.01 the change of F_exc would be
    below the round-off of the total (|beta F_exc| ~ 1e4 on the grid). The steps h = 0.1 rho_i and h/2 are combined
    by Richardson extrapolation, which removes the h^2 error; small steps are limited by round-off near r = 0."""
    dft = make(functional, options, rc, shift, rhob=0.5, dr=0.05)
    rho = structured_profile(dft)
    n = dft._weighted_densities(rho)
    c1hs, c1att, _ = dft._c1(rho, n)
    c1 = c1hs + c1att

    def central(i, h):
        e = torch.zeros_like(rho)
        e[i] = h
        return float(dft.excess_free_energy(rho + e) - dft.excess_free_energy(rho - e))/(2*h)

    for i in [1, 2, 10, 20]:
        h = 0.1*float(rho[i])
        dF = (4*central(i, 0.5*h) - central(i, h))/3
        assert abs(-dF/float(dft.W[i]) - float(c1[i])) < 1e-6*(1.0 + abs(float(c1[i])))


@pytest.mark.parametrize('functional, options, rc, shift', CONFIGS, ids=IDS)
def test_c1_at_origin(functional, options, rc, shift):
    """c1(0) (limit of the inverse transform) against the even polynomial a + b r^2 + c r^4 through r = dr, 2dr, 3dr."""
    dft = make(functional, options, rc, shift, rhob=0.5)
    rho = structured_profile(dft)
    n = dft._weighted_densities(rho)
    c1hs, c1att, _ = dft._c1(rho, n)
    c1 = (c1hs + c1att).numpy()
    x2 = (np.arange(1, 4)*dft.dr)**2
    coef = np.linalg.solve(np.vander(x2, 3, increasing=True), c1[1:4])
    assert abs(coef[0] - c1[0]) < 1e-6*(1.0 + abs(c1[0]))


# ---------------------------------------------------------------- stage E2: minimization
from pydftlj.optimizer import Optimizer


def lj_test_particle(r, rc=5.0, shift=False):
    r = np.maximum(r, 1e-3)
    uc = 4*(rc**-12 - rc**-6) if shift else 0.0
    return np.where(r > rc, 0.0, np.minimum(4*(r**-12 - r**-6), 1e10) - uc)


def solve_test_particle(functional, kT, rhob, rc=5.0, dr=0.025, rmax=10.0, tol=(1e-12, 1e-10), options=None, shift=False):
    """LJ test particle (Percus) in the grand canonical ensemble, Anderson mixing, ideal-gas initial condition."""
    dft = RadialDFT(functional, verbose=False, **(options or {}))
    dft.set_fluid_properties(sigma=1.0, epsilon=1.0, cut_off=rc)
    dft.set_geometry(rmax, dr)
    dft.set_external_potential(lj_test_particle(dft.r[:dft.Nr].numpy(), rc, shift))
    dft.set_temperature(kT)
    dft.set_bulk_density(rhob)
    dft.set_initial_condition('idealgas')
    opt = Optimizer.create('anderson', dft, alpha=0.1, history_size=5, regularization=1e-8, start_iteration=2,
                           atol=tol[0], rtol=tol[1], max_iter=5000)
    opt.run()
    assert opt.converged
    return dft


def test_uniform_fluid_is_a_fixed_point():
    """Without external potential the bulk density is already the solution: the optimizer stops at the first
    iteration, the profile is unchanged and Omega + pV = 0."""
    dft = make('WBI+MMFA', {}, 5.0, False)
    dft.set_initial_condition('bulk')
    opt = Optimizer.create('anderson', dft, alpha=0.1, atol=1e-12, rtol=1e-10, max_iter=10)
    opt.run()
    assert opt.converged and opt.Niter == 1
    assert float((dft.rho - dft.rhob).abs().max()) < 1e-13
    assert abs(float(dft.Omega)) < 1e-9


@pytest.mark.parametrize('functional, kT, rhob', [('WBI+MMFA', 2.888, 0.6), ('WBI+WDA', 1.5, 0.6),
                                                  ('aWBI+MFA', 2.0, 0.5), ('WBII+MMFA', 1.5, 0.7)])
def test_gibbs_adsorption_rule(functional, kT, rhob):
    """At the minimum, d(Omega + pV)/d mu = -N_exc (Omega + pV is the excess grand potential of the open system).
    This checks the minimization, the consistency between the grand potential and the residual, and the bulk
    bookkeeping. The residual measured at dr = 0.025, R = 10 is 0.7e-5 to 7e-5 (relative); it comes from the
    padding, where rho is held at rho_b, and from the discrete transform of the uniform reference (it decreases
    with the padding). Tolerance 3e-4. Hard spheres are excluded here: their discontinuity at contact gives an
    error of first order in dr (see the next test)."""
    h = 1e-4*rhob
    d0 = solve_test_particle(functional, kT, rhob)
    dp = solve_test_particle(functional, kT, rhob + h)
    dm = solve_test_particle(functional, kT, rhob - h)
    dOmega_dmu = (float(dp.Omega) - float(dm.Omega))/(dp.mu - dm.mu)
    assert abs(dOmega_dmu + float(d0.Nexc)) < 3e-4*abs(float(d0.Nexc))


def test_gibbs_adsorption_rule_hard_spheres_converges():
    """Hard-sphere test particle: the residual of the Gibbs rule is a discretization error of the contact
    discontinuity and decreases by more than a factor 2 when dr is halved (measured: 2.1e-3, 7.0e-4, 2.2e-4)."""
    def residual(dr):
        def solve(rb):
            dft = RadialDFT('WBI', verbose=False)
            dft.set_fluid_properties(sigma=1.0)
            dft.set_geometry(10.0, dr)
            dft.set_external_potential(np.where(dft.r[:dft.Nr].numpy() < 1 - 1e-6, 1e10, 0.0))
            dft.set_temperature(1.0)
            dft.set_bulk_density(rb)
            dft.set_initial_condition('idealgas')
            opt = Optimizer.create('anderson', dft, alpha=0.1, history_size=5, regularization=1e-8,
                                   start_iteration=2, atol=1e-12, rtol=1e-10, max_iter=5000)
            opt.run()
            assert opt.converged
            return dft
        d0, dp, dm = solve(0.6), solve(0.6*(1 + 1e-4)), solve(0.6*(1 - 1e-4))
        return abs((float(dp.Omega) - float(dm.Omega))/(dp.mu - dm.mu) + float(d0.Nexc))
    r1, r2 = residual(0.05), residual(0.025)
    assert r2 < 0.5*r1


def shell_average_on_cubic_grid(r_fine, g_fine, L, dx):
    """Spherical average of a radial profile with the bins of DFT.radial_profile, evaluated at the points of the
    cubic grid (test particle at a grid point): the same operation applied to the 3D solution."""
    n = int(round(L/dx))
    x = dx*np.arange(n)
    d = x - x[n//2]
    d -= L*np.round(d/L)
    X, Y, Z = np.meshgrid(d, d, d, indexing='ij')
    dist = np.sqrt(X**2 + Y**2 + Z**2).ravel()
    nbins = int(0.5*L/dx)
    index = (dist/dx).astype(int)
    inside = index < nbins
    g = np.interp(dist, r_fine, g_fine)
    counts = np.bincount(index[inside], minlength=nbins)
    sums = np.bincount(index[inside], weights=g[inside], minlength=nbins)
    ok = counts > 0
    return ((np.arange(nbins) + 0.5)*dx)[ok], sums[ok]/counts[ok]


def test_test_particle_against_3d():
    """Same state and functional with the radial and the 3D solver (WBI+MMFA, kT = 2.888, rho_b = 0.85, LJ test
    particle and fluid cut at 2.5 sigma, quadrature kernel, no Lanczos factor, double precision, CPU).
    The test-particle potential is shifted at the cut-off: a step of Vext makes rho discontinuous and the radial
    grand potential then converges only to first order in dr (the fluid-fluid potential is cut without shift;
    it enters through its Fourier transform and has no such effect).
    3D: cubic box L = 8, dx = 0.1. Radial: dr = 0.0025 (converged). The 3D spherical average is compared with the
    same average of the radial profile at the points of the cubic grid, which removes the binning error; the
    remaining difference is the discretization error of the 3D solver. Measured here: 4.3e-4 (max) and 1.7e-4 (rms)
    on the averaged profile (the cut along an axis differs by 5e-3: grid anisotropy), 1.9e-5 (relative) on
    Omega + pV; tolerance 1e-3 on the profile and 1e-4 (relative) on Omega + pV."""
    from pydftlj.dft import DFT
    kT, rhob, rc, L, dx = 2.888, 0.85, 2.5, 8.0, 0.1

    rad = solve_test_particle('WBI+MMFA', kT, rhob, rc=rc, dr=0.0025, rmax=8.0, tol=(1e-10, 1e-8), shift=True)

    d3 = DFT(functional='WBI+MMFA', device='cpu', precision='double', lanczos=False, kernel='quadrature',
             eos='JZG', verbose=False)
    d3.set_fluid_properties(sigma=1.0, epsilon=1.0, cut_off=rc)
    d3.set_gridsize(dx)
    d3.set_geometry(lengths=(L, L, L))
    c = d3.x[d3.Ngrid[0]//2]
    R = np.sqrt((d3.X - c)**2 + (d3.Y - c)**2 + (d3.Z - c)**2)
    d3.set_external_potential(lj_test_particle(R, rc, shift=True))
    d3.set_temperature(kT)
    d3.set_bulk_density(rhob, verbose=False)
    d3.set_initial_condition('idealgas')
    opt = Optimizer.create('anderson', d3, alpha=0.1, history_size=5, regularization=1e-8, start_iteration=2,
                           atol=1e-8, rtol=1e-6, max_iter=2000)
    opt.run()
    assert opt.converged

    rp, gp = d3.radial_profile(center=(c, c, c))
    rr, gr = shell_average_on_cubic_grid(rad.r_domain, rad.rho_domain/rhob, L, dx)
    m = rp <= 3.5
    assert np.allclose(rp[m], rr[m])
    assert np.abs(gp[m]/rhob - gr[m]).max() < 1e-3
    omega3d = float(d3.Omega) + d3.pb*d3.Vol
    assert abs(omega3d - float(rad.Omega)) < 1e-4*abs(float(rad.Omega))


# ---------------------------------------------------------------- input checks and warnings (same as the 3D solver)
@pytest.mark.parametrize('name', ['XYZ', 'WBI+MFT', 'WBI+', 'WBI+MMFA+WDA'])
def test_unknown_functional_is_rejected(name):
    with pytest.raises(ValueError):
        RadialDFT(name, verbose=False)


def _warnings(capsys):
    return [l for l in capsys.readouterr().out.splitlines() if l.startswith('Warning')]


@pytest.mark.parametrize('functional, eos, rc, shift, expected', [
    ('WBI+MMFA', 'PeTS', 5.0, False, 1),          # PeTS is for the cut-off 2.5 with shift
    ('WBI+MMFA', 'PeTS', 2.5, False, 1),
    ('WBI+WDA', 'PeTS', None, False, 1),
    ('WBI+MMFA', 'PeTS', 2.5, True, 0),
    ('WBI+MMFA', 'JZG-Johnson', None, False, 1),  # correction requested without a cut-off
    ('WBI+WDA', 'JZG-BH', None, False, 1),
    ('WBI+MMFA', 'JZG-Johnson', 2.5, True, 0),
    ('WBI+MFA', 'PeTS', 5.0, False, 0),           # MFA does not use the equation of state
    ('WBI', 'PeTS', None, False, 0),
])
def test_eos_warnings_are_the_same_as_in_3d(capsys, functional, eos, rc, shift, expected):
    """The radial and the 3D solver print the same warnings for the same fluid, functional and equation of state."""
    from pydftlj.dft import DFT
    rad = RadialDFT(functional, verbose=False, eos=eos)
    rad.set_fluid_properties(sigma=1.0, epsilon=1.0, cut_off=rc, shift_cutoff=shift)
    rad.set_geometry(4.0, 0.05)
    capsys.readouterr()
    rad.set_temperature(1.5 if '+' in functional else 1.0)
    w_radial = _warnings(capsys)

    d3 = DFT(functional=functional, device='cpu', precision='double', lanczos=False, verbose=False, eos=eos)
    d3.set_fluid_properties(sigma=1.0, epsilon=1.0, cut_off=rc, shift_cutoff=shift)
    d3.set_gridsize(0.5)
    d3.set_geometry(lengths=(4.0, 4.0, 4.0))
    capsys.readouterr()
    d3.set_temperature(1.5 if '+' in functional else 1.0)
    w_3d = _warnings(capsys)

    assert len(w_radial) == expected
    assert w_radial == w_3d


def test_set_fluid_properties_has_the_signature_of_the_3d_solver():
    """The same positional call works with both solvers: same parameters, order and defaults."""
    import inspect
    from pydftlj.dft import DFT
    a = inspect.signature(DFT.set_fluid_properties).parameters
    b = inspect.signature(RadialDFT.set_fluid_properties).parameters
    assert list(a) == list(b)
    assert {k: v.default for k, v in a.items()} == {k: v.default for k, v in b.items()}
    rad = RadialDFT('WBI+MMFA', verbose=False)
    rad.set_fluid_properties(3.7, 1.2, 16.0, 14.0, True)
    assert (rad.sigma, rad.epsilon, rad.mff, rad.rcut, rad.shift_cutoff) == (3.7, 1.2, 16.0, 14.0, True)


def _radial_at(functional, kT):
    dft = RadialDFT(functional, verbose=False)
    dft.set_fluid_properties(sigma=1.0, epsilon=1.0, cut_off=2.5)
    dft.set_geometry(4.0, 0.05)
    dft.set_temperature(kT)
    return dft


# ---------------------------------------------------------------- bulk properties follow the temperature
@pytest.mark.parametrize('functional', ['WBI', 'WBI+MFA', 'WBI+WDA', 'WBI+MMFA'])
def test_bulk_properties_follow_the_temperature(functional):
    """set_temperature after set_bulk_density recomputes mu, f and pb at the new temperature: they equal those of a
    system set up directly at that temperature (before 2026-12-05 the values of the old temperature were kept)."""
    a = _radial_at(functional, 1.2)
    a.set_bulk_density(0.6)
    a.set_temperature(1.8)
    b = _radial_at(functional, 1.8)
    b.set_bulk_density(0.6)
    for name in ('mu', 'f', 'pb', 'muexc', 'fexc'):
        assert getattr(a, name) == pytest.approx(getattr(b, name), rel=1e-14, abs=1e-14), name
    assert a.rhob == 0.6



def test_radial_is_imported_with_the_package():
    import pydftlj
    assert pydftlj.radial.RadialDFT is RadialDFT
