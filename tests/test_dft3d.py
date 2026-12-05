"""Tests of the 3D solver (pydftlj/dft.py) after the performance changes of 2026-12-05:

- real-to-complex transforms (rfftn/irfftn) instead of complex ones, with the component of the vector weights along an
  axis with an even number of points set to zero on its Nyquist plane;
- one transform per weight in c1 (terms that share a weight are added before the transform);
- free energies and grand potential computed on first access after an update.

The reference for the weighted densities is the full complex transform used before (real part of ifftn). The one-body
direct correlation function is checked against the numerical functional derivative of the discrete excess free energy,
c1(r_i) = -beta dF_exc/drho_i / dV, which holds exactly on the grid because the convolutions are discrete adjoints.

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
