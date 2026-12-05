"""Tests of the 3D solver (pydftlj/dft.py) after the performance changes of 2026-12-05:

- real-to-complex transforms (rfftn/irfftn) instead of complex ones, with the component of the vector weights along an
  axis with an even number of points set to zero on its Nyquist plane;
- one transform per weight in c1 (terms that share a weight are added before the transform);
- free energies and grand potential computed on first access after an update.

The reference for the weighted densities is the full complex transform used before (real part of ifftn). The one-body
direct correlation function is checked against the numerical functional derivative of the discrete excess free energy,
c1(r_i) = -beta dF_exc/drho_i / dV, which holds exactly on the grid because the convolutions are discrete adjoints.

Also (2026-12-05): the padding enlarges the grid, and invalid input (functional, initial condition, external potential)
is rejected with a ValueError, as in the radial solver.

Run with:  python -m pytest tests/test_dft3d.py
"""
import numpy as np
import pytest
import torch

from pydftlj.dft import DFT


def _system(functional, lengths, lanczos, kT=1.2, rhob=0.6, cut_off=2.5):
    dft = DFT(functional=functional, device='cpu', precision='double', lanczos=lanczos, kernel='quadrature', eos='JZG',
              verbose=False)
    dft.set_fluid_properties(sigma=1.0, epsilon=1.0, cut_off=cut_off)
    dft.set_gridsize(gridsize=0.1)
    dft.set_geometry(lengths=lengths)
    dft.set_temperature(kT)
    dft.set_bulk_density(rhob, verbose=False)
    dft.set_initial_condition(model='bulk')
    # smooth, non-uniform density with components on all axes
    X, Y, Z = (torch.from_numpy(a) for a in (dft.X, dft.Y, dft.Z))
    kx, ky, kz = (2*np.pi/l for l in (lengths if np.ndim(lengths) else (lengths, 1.0, 1.0)))
    rho = rhob*(1 + 0.25*torch.sin(kx*X + 0.3)*torch.cos(ky*Y) + 0.15*torch.cos(kz*Z + 0.7) + 0.1*torch.sin(2*kx*X)*torch.sin(kz*Z))
    with torch.no_grad():
        dft.state.copy_(torch.log(rho))
    dft.apply_update()
    return dft


CASES = [
    ('WBI+MMFA', (2.4, 2.6, 2.2), False),     # even numbers of points
    ('aWBI+WDA', (2.5, 2.3, 2.1), True),      # odd numbers of points, Lanczos factor
    ('WBII+MFA', (2.4, 2.5, 2.2), False),     # mixed
    ('aWBII+MMFA', 3.2, False),               # planar geometry
]


@pytest.mark.parametrize('functional, lengths, lanczos', CASES)
def test_weighted_densities_match_complex_transform(functional, lengths, lanczos):
    """n3, n2 and n2vec agree with the full complex transform (real part of ifftn) to round-off."""
    dft = _system(functional, lengths, lanczos)
    rho_hat = torch.fft.fftn(dft.rho)
    kx = torch.fft.fftfreq(dft.Ngrid[0], d=float(dft.delta[0]), dtype=torch.float64)*2*np.pi
    ky = torch.fft.fftfreq(dft.Ngrid[1], d=float(dft.delta[1]), dtype=torch.float64)*2*np.pi
    kz = torch.fft.fftfreq(dft.Ngrid[2], d=float(dft.delta[2]), dtype=torch.float64)*2*np.pi
    K = torch.stack(torch.meshgrid(kx, ky, kz, indexing='ij'))
    Knorm = torch.sqrt((K**2).sum(dim=0))
    from pydftlj.aux import w3FT, w2FT
    lanczos_factor = (torch.sinc(K[0]/dft.kcut[0])*torch.sinc(K[1]/dft.kcut[1])*torch.sinc(K[2]/dft.kcut[2])
                      if lanczos else torch.ones_like(Knorm))
    w3 = w3FT(Knorm, sigma=dft.d)*lanczos_factor
    w2 = w2FT(Knorm, sigma=dft.d)*lanczos_factor
    n3 = torch.fft.ifftn(rho_hat*w3).real
    n2 = torch.fft.ifftn(rho_hat*w2).real
    n2vec = torch.fft.ifftn(rho_hat*K*(-1j*w3), dim=(1, 2, 3)).real
    assert float((n3 - dft.n3).abs().max()) < 1e-14
    assert float((n2 - dft.n2).abs().max()) < 1e-13
    assert float((n2vec - dft.n2vec).abs().max()) < 1e-13


@pytest.mark.parametrize('functional, lengths, lanczos', CASES)
def test_c1_is_functional_derivative(functional, lengths, lanczos):
    """c1 = -beta dF_exc/drho_i / dV at a few grid points (central differences), to 1e-7 relative to max |c1|.

    The step is h = 1e-3 rho_i. The round-off of the difference is about eps |F_exc|/(h kT dV): with h = 1e-5 rho_i it is
    ~4e-7, above the tolerance, while the truncation error, O(h^2), stays below 1e-9 up to h = 1e-2 rho_i."""
    dft = _system(functional, lengths, lanczos)
    c1 = dft.c1.clone()
    scale = float(c1.abs().max())
    rho0 = dft.rho.clone()
    shape = tuple(dft.Ngrid)
    rng = np.random.default_rng(0)
    points = [tuple(int(rng.integers(0, n)) for n in shape) for _ in range(4)] + [tuple(n - 1 for n in shape), (0, 0, 0)]
    for p in points:
        h = 1e-3*float(rho0[p])
        values = []
        for sign in (+1, -1):
            rho = rho0.clone()
            rho[p] += sign*h
            with torch.no_grad():
                dft.state.copy_(torch.log(rho))
            dft.apply_update()
            values.append(float(dft.Fexc))
        derivative = -(values[0] - values[1])/(2*h)/(dft.kT*dft.dV)
        assert abs(derivative - float(c1[p])) < 1e-7*scale, (p, derivative, float(c1[p]))


def test_energies_follow_the_state():
    """The energies are recomputed after every update: Omega of a perturbed state differs, and returns to the original
    value when the original state is restored."""
    dft = _system('WBI+MMFA', (2.4, 2.4, 2.4), False)
    omega0, f0 = float(dft.Omega), float(dft.F)
    state0 = dft.state.clone()
    with torch.no_grad():
        dft.state.mul_(1.001)
    dft.apply_update()
    assert float(dft.Omega) != omega0
    with torch.no_grad():
        dft.state.copy_(state0)
    dft.apply_update()
    assert float(dft.Omega) == omega0 and float(dft.F) == f0
    assert float(dft.F) == float(dft.Fid) + float(dft.Fexc)
    assert float(dft.Fexc) == float(dft.Fhs) + float(dft.Flj)


# ---------------------------------------------------------------- padding and input validation
def _padded(lengths, gridsize=0.1, cut_off=2.5):
    dft = DFT(functional='WBI+MMFA', padding=True, device='cpu', precision='double', lanczos=False, verbose=False)
    dft.set_fluid_properties(sigma=1.0, epsilon=1.0, cut_off=cut_off)
    dft.set_gridsize(gridsize)
    dft.set_geometry(lengths=lengths)
    return dft


def test_padding_enlarges_the_grid():
    """The padding (2*cut-off for MMFA) adds points on both sides: the grid, the volume and the volume element agree,
    and the points of the box stay on the grid (the first point of the box is at index padding/2)."""
    dft = _padded((4.0, 4.0, 4.0))
    assert tuple(dft.Ngrid) == (90, 90, 90)
    assert np.allclose(dft.padding_length, 5.0)
    assert np.isclose(np.prod(dft.Ngrid)*dft.dV, dft.Vol)
    assert np.isclose(dft.Vol, 9.0**3)
    assert abs(dft.x[25] - 0.0) < 1e-12 and abs(dft.x[0] + 2.5) < 1e-12
    assert dft.X.shape == tuple(dft.Ngrid)


def test_padding_leaves_a_planar_direction_alone():
    """Directions with one grid point (planar geometry) are not padded."""
    dft = _padded(4.0)
    assert tuple(dft.Ngrid) == (90, 1, 1)
    assert dft.padding_length[1] == 0.0 and dft.padding_length[2] == 0.0
    assert np.isclose(dft.Vol, 9.0*dft.delta[1]*dft.delta[2])


def test_padding_with_uniform_fluid_is_a_fixed_point():
    dft = _padded((2.0, 2.0, 2.0), gridsize=0.2)
    dft.set_temperature(1.5)
    dft.set_bulk_density(0.5, verbose=False)
    dft.set_initial_condition('bulk')
    assert float(dft.compute_force().abs().max()) < 1e-9
    assert abs(float(dft.Nabs) - 0.5*dft.Vol) < 1e-9*dft.Vol


def test_no_padding_keeps_the_box():
    dft = DFT(functional='WBI+MMFA', device='cpu', precision='double', verbose=False)
    dft.set_fluid_properties(cut_off=2.5)
    dft.set_gridsize(0.1)
    dft.set_geometry(lengths=(3.0, 3.0, 3.0))
    assert tuple(dft.Ngrid) == (30, 30, 30) and np.isclose(dft.Vol, 27.0)


@pytest.mark.parametrize('name', ['XYZ', 'WBI+MFT', 'WBI+', 'WBI+MMFA+WDA'])
def test_unknown_functional_is_rejected(name):
    with pytest.raises(ValueError):
        DFT(functional=name, device='cpu', verbose=False)


def test_unknown_initial_condition_is_rejected_and_leaves_the_state():
    dft = _system('WBI+MMFA', (2.4, 2.4, 2.4), False)
    rho0 = dft.rho.clone()
    with pytest.raises(ValueError):
        dft.set_initial_condition(model='sphre')
    assert torch.equal(dft.rho, rho0)


def test_external_potential_accepts_array_like_and_checks_the_shape():
    dft = DFT(functional='WBI', device='cpu', precision='double', verbose=False)
    dft.set_fluid_properties()
    dft.set_gridsize(0.25)
    dft.set_geometry(lengths=(1.0, 1.0, 1.0))
    dft.set_external_potential(np.zeros(dft.X.shape, dtype=np.float32))
    dft.set_external_potential(np.full((dft.Ngrid[0], 1, 1), 2.0))        # broadcastable
    assert float(dft.Vext_raw.min()) == 2.0 and float(dft.Vext_raw.max()) == 2.0
    with pytest.raises(ValueError):
        dft.set_external_potential(np.zeros((3, 3, 3)))
    with pytest.raises(ValueError):
        dft.set_external_potential(np.zeros(7))


def _dft3d_at(functional, kT):
    dft = DFT(functional=functional, device='cpu', precision='double', lanczos=False, verbose=False)
    dft.set_fluid_properties(sigma=1.0, epsilon=1.0, cut_off=2.5)
    dft.set_gridsize(0.25)
    dft.set_geometry(lengths=(2.0, 2.0, 2.0))
    dft.set_temperature(kT)
    return dft


# ---------------------------------------------------------------- bulk properties follow the temperature
@pytest.mark.parametrize('functional', ['WBI', 'WBI+MFA', 'WBI+WDA', 'WBI+MMFA'])
def test_bulk_properties_follow_the_temperature(functional):
    """set_temperature after set_bulk_density recomputes mu, f and pb at the new temperature: they equal those of a
    system set up directly at that temperature (before 2026-12-05 the values of the old temperature were kept)."""
    a = _dft3d_at(functional, 1.2)
    a.set_bulk_density(0.6, verbose=False)
    a.set_temperature(1.8)
    b = _dft3d_at(functional, 1.8)
    b.set_bulk_density(0.6, verbose=False)
    for name in ('mu', 'f', 'pb', 'muexc', 'fexc'):
        assert getattr(a, name) == pytest.approx(getattr(b, name), rel=1e-14, abs=1e-14), name
    assert a.rhob == 0.6
