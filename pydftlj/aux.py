r"""Auxiliary functions: Fourier transforms of the weight functions and of the attractive potential, and the functions
of the packing fraction in the FMT free-energy density.

The transforms take a tensor of wavenumbers :math:`k = |\mathbf{k}|` of any shape (a 3D grid or a 1D radial grid)
and return a tensor of the same shape.
"""

import numpy as np
import torch
from torch import where, exp, sin, cos, sinc, log
from scipy.special import sici
# Author: Elvis do A. Soares
# Github: @elvissoares
# Date: 2022-05-05
# Update: 2026-12-02

FMT_MODELS = ('RF', 'WBI', 'WBII', 'aRF', 'aWBI', 'aWBII')
ATTRACTIVE_MODELS = ('MFA', 'WDA', 'MMFA')
EOS_MODELS = ('JZG', 'JZG-Johnson', 'JZG-BH', 'PeTS')
KERNELS = ('quadrature', 'yukawa')


def parse_functional(functional):
    """Split a functional name such as ``'WBI+MMFA'`` into its hard-sphere and attractive parts.

    Shared by the 3D and the radial solvers, so that both accept and reject the same names.

    Parameters
    ----------
    functional : str
        Hard-sphere functional (``'RF'``, ``'WBI'``, ``'WBII'``, ``'aRF'``, ``'aWBI'``, ``'aWBII'``), optionally followed
        by ``'+MFA'``, ``'+WDA'`` or ``'+MMFA'``.

    Returns
    -------
    fmt, attractive : str, str or None
        The hard-sphere functional and the attractive one (``None`` for pure hard spheres).

    Raises
    ------
    ValueError
        For an unknown name.
    """
    fmt, plus, attractive = str(functional).partition('+')
    attractive = attractive if plus else None
    if fmt not in FMT_MODELS:
        raise ValueError(f"Unknown FMT functional '{fmt}'. Available: {', '.join(FMT_MODELS)}")
    if attractive is not None and attractive not in ATTRACTIVE_MODELS:
        raise ValueError(f"Unknown attractive functional '{attractive}'. Available: {', '.join(ATTRACTIVE_MODELS)}")
    return fmt, attractive


def lj_potential(r,sigma,epsilon,rcut=None,shift_cutoff=False):
    """Lennard-Jones potential, truncated and optionally shifted.

    Parameters
    ----------
    r : numpy.ndarray
        Distances (must be positive).
    sigma, epsilon : float
        LJ parameters.
    rcut : float or None, default None
        Cut-off distance, an absolute length in the same unit as ``r`` and ``sigma`` (not a multiple of ``sigma``), like
        the ``cut_off`` of :meth:`pydftlj.dft.DFT.set_fluid_properties`: the potential is zero for ``r > rcut``. ``None``
        gives the full potential, and then ``shift_cutoff`` has no effect.
    shift_cutoff : bool, default False
        Subtract the value of the potential at the cut-off, so that it is continuous at ``r = rcut``.

    Returns
    -------
    numpy.ndarray
    """
    u = 4.0*epsilon*((sigma/r)**12-(sigma/r)**6)
    if rcut is None:
        return u
    if shift_cutoff:
        u = u - 4.0*epsilon*((sigma/rcut)**12-(sigma/rcut)**6)
    return np.where(r>rcut,0.0,u)
        

def translationFT(kx,ky,kz,a):
    r"""Phase factor :math:`\exp(i\,\mathbf{k}\cdot\mathbf{a})` of a translation by the vector ``a``."""
    return exp(1.0j*(kx*a[0]+ky*a[1]+kz*a[2]))

" The weight functions of the FMT functional"

def w3FT(k,sigma=1.0):
    r"""Fourier transform of the volume weight :math:`w_3(r) = \Theta(R - r)`, with :math:`R = \sigma/2`.

    Parameters
    ----------
    k : torch.Tensor
        Wavenumbers.
    sigma : float, default 1.0
        Diameter of the sphere.

    Returns
    -------
    torch.Tensor
        :math:`\frac{4\pi}{k^3}[\sin(kR) - kR\cos(kR)]`, equal to :math:`\pi\sigma^3/6` at :math:`k = 0`.
    """
    return (np.pi*sigma**3/6)*where(k*sigma<1e-6,1.0-(k*0.5*sigma)**2/10,3*(sin(k*0.5*sigma)-0.5*k*sigma*cos(k*0.5*sigma))/(k*0.5*sigma)**3)

def w2FT(k,sigma=1.0):
    r"""Fourier transform of the surface weight :math:`w_2(r) = \delta(R - r)`, with :math:`R = \sigma/2`.

    Parameters
    ----------
    k : torch.Tensor
        Wavenumbers.
    sigma : float, default 1.0
        Diameter of the sphere.

    Returns
    -------
    torch.Tensor
        :math:`\pi\sigma^2\,\sin(kR)/(kR)`.
    """
    return np.pi*sigma**2*sinc(0.5*sigma*k/np.pi)

" The Auxiliary functions of the FMT eos/functional"

## phi1(n3)*n0
def phi1func(eta):
   r""":math:`\phi_1(n_3) = -\ln(1 - n_3)`, the coefficient of :math:`n_0` in the FMT free-energy density."""
   return -log(1-eta)

def dphi1dnfunc(eta):
    """Derivative of :func:`phi1func` with respect to :math:`n_3`."""
    return 1/(1-eta)

## phi2(n3)*(n1*n2-n1vec*n2vec)
def phi2func(eta,model='WBI'):
    r""":math:`\phi_2(n_3)`, the coefficient of :math:`n_1 n_2 - \mathbf{n}_{1}\cdot\mathbf{n}_{2}` in the FMT free-energy
    density.

    Parameters
    ----------
    eta : torch.Tensor
        Weighted density :math:`n_3`.
    model : str, default 'WBI'
        FMT functional: ``'RF'``, ``'WBI'``, ``'WBII'`` or the antisymmetrized versions.
    """
    if model == 'RF' or model == 'WBI' or model == 'aRF' or model == 'aWBI':
        return 1/(1-eta)
    elif model == 'WBII' or model == 'aWBII':
        return where(eta<=1e-8,(1+ eta**2/9)/(1-eta), ((5 - eta)*eta + 2*(1-eta)*log(1-eta))/(3*eta*(1-eta)))
    
def dphi2dnfunc(eta,model='WBI'):
    """Derivative of :func:`phi2func` with respect to :math:`n_3`."""
    if model == 'RF' or model == 'WBI' or model == 'aRF' or model == 'aWBI':
        return 1/(1-eta)**2
    elif model == 'WBII' or model == 'aWBII':
        return where(eta<=1e-8,(1+ 2*eta/9 + eta**2/18)/(1-eta)**2,-2*(eta - 3*eta**2 + (1-eta)**2*log(1-eta))/(3*eta**2*(1-eta)**2))

## phi3(n3)*(n2**3-3*n2*n2vec*n2vec)  
def phi3func(eta,model='WBI'):
    r""":math:`\phi_3(n_3)`, the coefficient of the cubic term :math:`n_2^3 - 3 n_2\,\mathbf{n}_2\cdot\mathbf{n}_2` in the
    FMT free-energy density.

    Parameters
    ----------
    eta : torch.Tensor
        Weighted density :math:`n_3`.
    model : str, default 'WBI'
        FMT functional: ``'RF'``, ``'WBI'``, ``'WBII'`` or the antisymmetrized versions.
    """
    if model == 'RF' or model == 'aRF':
        return 1/(24*np.pi*(1-eta)**2)
    elif model == 'WBI' or model == 'aWBI':
        return where(eta<=1e-8,(1.0-2*eta/9-eta**2/18)/(24*np.pi*(1-eta)**2),(eta+(1-eta)**2*log(1-eta))/(36*np.pi*eta**2*(1-eta)**2))
    elif model == 'WBII' or model == 'aWBII':
        return where(eta<=1e-8,(1-4*eta/9+eta**2/18)/(24*np.pi*(1-eta)**2),-2*(eta + (eta-3)*eta**2+log(1-eta)*(1-eta)**2)/((3*eta**2)*24*np.pi*(1-eta)**2))
    
def dphi3dnfunc(eta,model='WBI'):
    """Derivative of :func:`phi3func` with respect to :math:`n_3`."""
    if model == 'RF' or model == 'aRF':
        return 1/(12*np.pi*(1-eta)**3)
    elif model == 'WBI' or model == 'aWBI':
        return where(eta<=1e-8,(8/3-0.5*eta-0.1*eta**2)/(36*np.pi*(1-eta)**3),-(eta*(2-5*eta+eta**2)+2*(1-eta)**3*log(1-eta))/(36*np.pi*eta**3*(1-eta)**3))
    elif model == 'WBII' or model == 'aWBII':
        return where(eta<=1e-8,(7/3-eta/2+eta**2/10)/(36*np.pi*(1-eta)**3),(2*eta-5*eta**2+6*eta**3-eta**4 + 2*(1-eta)**3*log(1-eta))/(36*np.pi*eta**3*(1-eta)**3))


def fmt_phi_functions(eta, model='WBI'):
    r"""The six functions of the packing fraction of the FMT free-energy density, evaluated together.

    Same values as :func:`phi1func`, :func:`dphi1dnfunc`, :func:`phi2func`, :func:`dphi2dnfunc`, :func:`phi3func` and
    :func:`dphi3dnfunc` (the same expressions), but :math:`1 - n_3` and :math:`\ln(1 - n_3)` are computed once.

    Parameters
    ----------
    eta : torch.Tensor
        Weighted density :math:`n_3`.
    model : str, default 'WBI'
        FMT functional: ``'RF'``, ``'WBI'``, ``'WBII'`` or the antisymmetrized versions.

    Returns
    -------
    phi1, dphi1, phi2, dphi2, phi3, dphi3 : torch.Tensor
    """
    om = 1-eta
    L = log(om)
    phi1 = -L
    dphi1 = 1/om
    if model in ('RF', 'aRF'):
        phi2, dphi2 = dphi1, 1/om**2
        phi3 = 1/(24*np.pi*om**2)
        dphi3 = 1/(12*np.pi*om**3)
    elif model in ('WBI', 'aWBI'):
        phi2, dphi2 = dphi1, 1/om**2
        small = eta<=1e-8
        phi3 = where(small,(1.0-2*eta/9-eta**2/18)/(24*np.pi*om**2),(eta+om**2*L)/(36*np.pi*eta**2*om**2))
        dphi3 = where(small,(8/3-0.5*eta-0.1*eta**2)/(36*np.pi*om**3),-(eta*(2-5*eta+eta**2)+2*om**3*L)/(36*np.pi*eta**3*om**3))
    elif model in ('WBII', 'aWBII'):
        small = eta<=1e-8
        phi2 = where(small,(1+ eta**2/9)/om, ((5 - eta)*eta + 2*om*L)/(3*eta*om))
        dphi2 = where(small,(1+ 2*eta/9 + eta**2/18)/om**2,-2*(eta - 3*eta**2 + om**2*L)/(3*eta**2*om**2))
        phi3 = where(small,(1-4*eta/9+eta**2/18)/(24*np.pi*om**2),-2*(eta + (eta-3)*eta**2+L*om**2)/((3*eta**2)*24*np.pi*om**2))
        dphi3 = where(small,(7/3-eta/2+eta**2/10)/(36*np.pi*om**3),(2*eta-5*eta**2+6*eta**3-eta**4 + 2*om**3*L)/(36*np.pi*eta**3*om**3))
    else:
        raise ValueError(f"Unknown FMT model '{model}'.")
    return phi1, dphi1, phi2, dphi2, phi3, dphi3

def uattFT_quadrature(K, sigma, epsilon, cutoff=None, shift_cutoff=False, h=0.01, rtail=10.0, block=4096):
    r"""Fourier transform of the attractive LJ potential (Barker-Henderson split at sigma) by radial quadrature.

    The attractive potential is :math:`u_{att}(r) = 0` for :math:`r < \sigma`,
    :math:`u_{LJ}(r) - s\,u_{LJ}(r_c)` for :math:`\sigma < r < r_c` (:math:`s = 1` with shift, 0 otherwise) and 0 for
    :math:`r > r_c`. With ``cutoff=None`` the full LJ potential is used: the quadrature goes up to ``rtail*sigma`` and the
    transform of the :math:`-4\epsilon(\sigma/r)^6` tail beyond it is added analytically. The quadrature is a composite
    4-point Gauss-Legendre rule with panels of width about ``h*sigma``, and the value at :math:`k = 0` is exact.

    Parameters
    ----------
    K : torch.Tensor
        Wavenumbers :math:`|\mathbf{k}|`, of any shape.
    sigma, epsilon : float
        LJ parameters.
    cutoff : float, optional
        Cut-off radius; ``None`` uses the full potential.
    shift_cutoff : bool, default False
        Shift the potential to zero at the cut-off.
    h : float, default 0.01
        Width of the quadrature panels, in units of ``sigma``.
    rtail : float, default 10.0
        Without a cut-off, radius (in units of ``sigma``) beyond which the tail is transformed analytically.
    block : int, default 4096
        Number of distinct wavenumbers evaluated at once (memory control).

    Returns
    -------
    torch.Tensor
        Real tensor with the shape, dtype and device of ``K``. No Lanczos factor should be applied to it.
    """
    pi = np.pi

    # distinct values of q = k*sigma, in double precision
    q_all = K.detach().cpu().numpy().astype(np.float64).ravel()*sigma
    q, inverse = np.unique(q_all, return_inverse=True)
    inverse = inverse.reshape(-1)

    # upper limit of the quadrature and shift (reduced units, x = r/sigma)
    if cutoff is None:
        xmax, uc = float(rtail), 0.0
    else:
        xmax = float(cutoff)/sigma
        uc = 4.0*(xmax**-12 - xmax**-6) if shift_cutoff else 0.0

    # composite 4-point Gauss-Legendre rule on [1, xmax] with panels of width ~h
    npanels = max(1, int(np.ceil((xmax - 1.0)/h - 1e-9)))
    edges = np.linspace(1.0, xmax, npanels + 1)
    t, w = np.polynomial.legendre.leggauss(4)
    half = 0.5*(edges[1:] - edges[:-1])
    mid = 0.5*(edges[1:] + edges[:-1])
    x = (mid[:, None] + half[:, None]*t[None, :]).ravel()
    wx = (half[:, None]*w[None, :]).ravel()
    f = wx*(4.0*(x**-12 - x**-6) - uc)*x            # w_i u(x_i) x_i

    # u(q) = (4 pi/q) sum_i w_i u(x_i) x_i sin(q x_i), in blocks of q
    zero = (q == 0.0)
    qp = q[~zero]
    res = np.empty_like(qp)
    for i in range(0, qp.size, block):
        qb = qp[i:i+block]
        res[i:i+block] = 4.0*pi/qb*(np.sin(np.outer(qb, x)) @ f)

    if cutoff is None:
        # analytic transform of -4 x^-6 for x > R (repeated integration by parts)
        R = xmax
        s, c = np.sin(qp*R), np.cos(qp*R)
        Si = sici(qp*R)[0]
        I5 = (s/(4*R**4) + qp*c/(12*R**3) - qp**2*s/(24*R**2)
              - qp**3*c/(24*R) + qp**4/24*(0.5*pi - Si))
        res += -16.0*pi/qp*I5
        u0 = -32.0*pi/9.0
    else:
        u0 = 4.0*pi*(4.0*((1 - xmax**-9)/9 - (1 - xmax**-3)/3) - uc*(xmax**3 - 1)/3)

    out = np.empty_like(q)
    out[~zero] = res
    out[zero] = u0                                   # exact zeroth moment

    out = (epsilon*sigma**3)*out[inverse].reshape(tuple(K.shape))
    return torch.from_numpy(out).to(device=K.device, dtype=K.dtype)

def uatt_moments(sigma=1.0, epsilon=1.0, cutoff=None, shift_cutoff=False):
    r"""Analytic radial moments of the attractive LJ potential with the Barker-Henderson split at sigma.

    Parameters
    ----------
    sigma, epsilon : float, default 1.0
        LJ parameters.
    cutoff : float, optional
        Cut-off radius; ``None`` uses the full potential.
    shift_cutoff : bool, default False
        Shift the potential to zero at the cut-off.

    Returns
    -------
    M2, M4 : float
        :math:`M_2 = \int u_{att}\,r^2 dr` and :math:`M_4 = \int u_{att}\,r^4 dr`. Then
        :math:`\hat u_{att}(0) = 4\pi M_2`, the constant ``amft`` of the solvers (bulk mean-field free-energy density
        :math:`\frac{1}{2}\hat u_{att}(0)\rho^2`, the notation ``a`` of the documentation), and the mean-field gradient
        coefficient is :math:`-(2\pi/3) M_4`.
    """
    if cutoff is None:
        M2, M4 = -8.0/9.0, -24.0/7.0
    else:
        xc = float(cutoff)/sigma
        uc = 4.0*(xc**-12 - xc**-6) if shift_cutoff else 0.0
        M2 = 4.0*((1 - xc**-9)/9 - (1 - xc**-3)/3) - uc*(xc**3 - 1)/3
        M4 = 4.0*((1 - xc**-7)/7 - (1 - xc**-1)) - uc*(xc**5 - 1)/5
    return epsilon*sigma**3*M2, epsilon*sigma**5*M4

" The Two Yukawa representation of LJ potential"

def YKFT(k,l,sigma=1.0):
    r"""Fourier transform of a Yukawa function :math:`e^{-\lambda(r/\sigma - 1)}/(r/\sigma)` restricted to
    :math:`r > \sigma`.
    """
    return 4*np.pi*sigma**3*where(k<=1e-6,(1+l)/l**2,(k*sigma*cos(k*sigma)+l*sin(k*sigma))/(k*sigma*(l**2+(k*sigma)**2)))

def YKcutoffFT(k,l,sigma=1.0,rc=5.0,shift_cutoff=False):
    """Fourier transform of the Yukawa function of :func:`YKFT` truncated at ``rc`` (and shifted, with
    ``shift_cutoff=True``).
    """
    if shift_cutoff:
        return YKFT(k,l,sigma=sigma) - 4*np.pi*sigma**3*np.exp(l-l*rc/sigma)*where(k<=1e-6,(1+l*rc/sigma)/l**2,(k*sigma*cos(k*rc)+l*sin(k*rc))/((k*sigma)**3+k*sigma*l**2)) - (np.exp(l-l*rc/sigma)/(rc/sigma))*(w3FT(k,sigma=2*rc)-w3FT(k,sigma=2*sigma))
    else:
        return YKFT(k,l,sigma=sigma) - 4*np.pi*sigma**3*np.exp(l-l*rc/sigma)*where(k<=1e-6,(1+l*rc/sigma)/l**2,(k*sigma*cos(k*rc)+l*sin(k*rc))/((k*sigma)**3+k*sigma*l**2))

def lj3dFT(k,sigma,epsilon,cutoff=None,shift_cutoff=False,model='BH'):
    r"""Fourier transform of the attractive LJ potential in the two-Yukawa representation.

    Parameters
    ----------
    k : torch.Tensor
        Wavenumbers.
    sigma, epsilon : float
        LJ parameters.
    cutoff : float, optional
        Cut-off radius; ``None`` uses the full potential.
    shift_cutoff : bool, default False
        Shift the potential to zero at the cut-off.
    model : {'BH', 'WCA'}, default 'BH'
        Split of the potential: Barker-Henderson (attractive part beyond :math:`\sigma`) or Weeks-Chandler-Andersen
        (beyond the minimum :math:`2^{1/6}\sigma`, constant inside).

    Returns
    -------
    torch.Tensor
    """
    if model == 'BH':
        r0 = sigma
        l = [2.544944560171331,15.464088962136259]
        eps = [-1.8577081618771705*epsilon,1.8577081618771705*epsilon]
    elif model == 'WCA':
        r0 = 2**(1/6)*sigma
        l = [2.771306422399706,29.424387814010043]
        eps = [-1.141496075706534*epsilon,0.141496075706534*epsilon]

    if cutoff == None:
        return eps[0]*YKFT(k,l[0],sigma=r0)+eps[1]*YKFT(k,l[1],sigma=r0) + (eps[0]+eps[1])*w3FT(k,sigma=2*r0)
    else:
        return eps[0]*YKcutoffFT(k,l[0],sigma=r0,rc=cutoff,shift_cutoff=shift_cutoff) + eps[1]*YKcutoffFT(k,l[1],sigma=r0,rc=cutoff,shift_cutoff=shift_cutoff) + (eps[0]+eps[1])*w3FT(k,sigma=2*r0)
