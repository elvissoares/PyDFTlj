"""Bulk equations of state of hard spheres and Lennard-Jones fluids, and vapor-liquid equilibrium.

- :class:`HSEOS`: homogeneous limit of the FMT functionals (Percus-Yevick for ``RF``, Carnahan-Starling for ``WBI``
  and ``WBII``).
- :class:`LJEOS`: modified Benedict-Webb-Rubin (MBWR) equation of state of the full LJ fluid, with the parameters of
  Johnson, Zollweg and Gubbins (1993), https://doi.org/10.1080/00268979300100411, or of May and Mausbach (2012),
  https://doi.org/10.1103/PhysRevE.85.031201.
- :class:`LJcutEOS`: MBWR plus a mean-field correction for the truncated (and shifted) potential.
- :class:`PeTSEOS`: PeTS equation of state of the LJ fluid truncated and shifted at 2.5 sigma (Heier et al., 2018),
  https://doi.org/10.1080/00268976.2018.1447153.

Densities must be ``torch.float64`` tensors; the free-energy densities, chemical potentials and pressures are in the
energy unit of ``epsilon`` (and ``kT``) and the length unit of ``sigma``.
"""

import numpy as np
import torch
from torch import exp, log
from scipy import optimize
from .aux import uatt_moments, fmt_phi_functions
# Author: Elvis do A. Soares
# Github: @elvissoares
# Date: 2023-02-23
# Updated: 2026-12-04

" The hard-Spheres equation of state"
###############################################################
class HSEOS():
    """Equation of state of hard spheres in the homogeneous limit of an FMT functional.

    Parameters
    ----------
    sigma : float, default 1.0
        Hard-sphere diameter.
    model : str, default 'WBI'
        FMT functional (``'RF'``, ``'WBI'``, ``'WBII'`` or the antisymmetrized versions). ``RF`` gives the Percus-Yevick
        (compressibility) equation of state; ``WBI`` and ``WBII`` give Carnahan-Starling.
    """
    def __init__(self,sigma=1.0,model='WBI'):
        self.sigma = sigma
        self.model = model

    def weigthed_densities(self,rho):
        """Weighted densities of the uniform fluid and the FMT functions of the packing fraction (stored as attributes).

        Parameters
        ----------
        rho : torch.Tensor
            Density.
        """
        self.n3 = rho*np.pi*self.sigma**3/6
        self.n2 = rho*np.pi*self.sigma**2
        self.n1 = rho*self.sigma/2
        self.n0 = rho

        (self.phi1, self.dphi1dn3, self.phi2, self.dphi2dn3,
         self.phi3, self.dphi3dn3) = fmt_phi_functions(self.n3, model=self.model)

    # the excess free enery density
    def betaf(self,rho):
        r"""Excess free-energy density divided by ``kT``.

        Parameters
        ----------
        rho : torch.Tensor
            Density.

        Returns
        -------
        torch.Tensor
            :math:`\beta f_{exc}(\rho)`.
        """
        self.weigthed_densities(rho)
        return self.n0*self.phi1 + self.phi2*self.n1*self.n2 + self.phi3*self.n2**3
    
    # the excess chemical potential
    def betamu(self,rho):
        r"""Excess chemical potential divided by ``kT``.

        Parameters
        ----------
        rho : torch.Tensor
            Density.

        Returns
        -------
        torch.Tensor
            :math:`\beta \mu_{exc}(\rho)`.
        """
        self.weigthed_densities(rho)
        dPhidn0 = self.phi1
        dPhidn1 = self.n2*self.phi2
        dPhidn2 = self.n1*self.phi2 + 3*self.n2**2*self.phi3
        dPhidn3 = self.n0*self.dphi1dn3 +(self.n1*self.n2)*self.dphi2dn3 + (self.n2**3)*self.dphi3dn3
        return dPhidn0+dPhidn1*self.sigma/2+dPhidn2*np.pi*self.sigma**2+dPhidn3*np.pi*self.sigma**3/6


def BHdiameter(kT,sigma=1.0,epsilon=1.0):
    r"""Barker-Henderson effective hard-sphere diameter of the LJ fluid, from a fit in the reduced temperature.

    Parameters
    ----------
    kT : float
        Temperature.
    sigma, epsilon : float, default 1.0
        LJ parameters.

    Returns
    -------
    float
        :math:`d = \sigma\,(1 + 0.2977 T^*)/(1 + 0.33163 T^* + 1.0477\times 10^{-3} T^{*2})`, with
        :math:`T^* = kT/\epsilon`.
    """
    kTstar = kT/epsilon
    return sigma*(1+0.2977*kTstar)/(1+0.33163*kTstar+1.0477e-3*kTstar**2)

" Modified Benedict-Webb-Rubin (MBWR) equation of state of the full LJ fluid"
# Residual Helmholtz energy per particle: A_r/(N eps) = sum_i a_i(T) rho^i/i + sum_i b_i(T) G_i(rho)   (eq. 5 of Johnson et al., 1993)
# The 32 linear parameters x_j enter a_i and b_i through the terms of Tables 5 and 6, written below as data.
# The parameters must be used with all their digits: the terms are large (up to 1e4) and cancel each other, and a set
# rounded to 4 significant figures (used in PyDFTlj up to 2026-12-04) shifts the liquid pressure by 0.02-0.06 and Tc from 1.313 to 1.318.

# Johnson, J. K., Zollweg, J. A., & Gubbins, K. E. (1993). The Lennard-Jones equation of state revisited.
# Molecular Physics, 78(3), 591-618, Table 10. https://doi.org/10.1080/00268979300100411
JZG1993 = (
    # x1-x5: second virial coefficient
    0.8623085097507421, 2.976218765822098, -8.402230115796038, 0.1054136629203555, -0.8564583828174598,
    # x6-x19: a_i coefficients (Table 5)
    1.582759470107601, 0.7639421948305453, 1.753173414312048, 2798.291772190376, -0.048394220260857657,
    0.9963265197721935, -36.98000291272493, 20.84012299434647, 83.05402124717285, -957.4799715203068,
    -147.7746229234994, 63.98607852471505, 16.03993673294834, 68.05916615864377,
    # x20-x32: b_i coefficients (Table 6)
    -2791.293578795945, -6.245128304568454, -8116.836104958410, 14.88735559561229, -10593.46754655084,
    -113.1607632802822, -8867.771540418822, -39.86982844450543, -4689.270299917261, 259.3535277438717,
    -2694.523589434903, -721.8487631550215, 172.1802063863269,
)

# May, H.-O., & Mausbach, P. (2012). Riemannian geometry study of vapor-liquid phase equilibria and supercritical behavior
# of the Lennard-Jones fluid. Physical Review E, 85(3), 031201. https://doi.org/10.1103/PhysRevE.85.031201
MAY2012 = (
    # x1-x5: second virial coefficient
    0.8623085097507421, 2.976218765822098, -8.402230115796038, 0.1054136629203555, -0.8564583828174598,
    # x6-x19: a_i coefficients (Table 5)
    1.44787318813706322, -0.310267527929454501, 3.26700773856663408, 4402.40210429518902, 0.0165375389359225696,
    7.42150201869250559, -40.7967106914122298, 16.4537825382141350, 12.8389071227935610, -1407.06580259642897,
    -33.2251738947705988, 17.8209627529619184, -331.646081795803070, 331.495131943892488,
    # x20-x32: b_i coefficients (Table 6)
    -4399.44711295106300, -3.05878673562233238, -12849.6469455607240, 9.96912508326940738, -16399.8349720621627,
    -256.926076715047884, -14588.020393359636, 88.3082960748521799, -6417.29842088150144, 121.307436784732417,
    -4461.88332740913756, -507.183302372831804, 37.2385794546305178,
)

MBWR_PARAMETERS = {'MBWR': JZG1993, 'NewMBWR': MAY2012}
xljMBWR, xljMay12 = JZG1993, MAY2012     # old names, kept for compatibility

# Terms of Tables 5 and 6: (i, j, k) adds x_j T*^k to a_i (or b_i); indices start at 0 (a_1 -> 0, x_1 -> 0)
A_TERMS = ((0, 0, 1), (0, 1, 0.5), (0, 2, 0), (0, 3, -1), (0, 4, -2),   # a1 = x1 T + x2 T^1/2 + x3 + x4/T + x5/T^2
           (1, 5, 1), (1, 6, 0), (1, 7, -1), (1, 8, -2),                # a2 = x6 T + x7 + x8/T + x9/T^2
           (2, 9, 1), (2, 10, 0), (2, 11, -1),                          # a3 = x10 T + x11 + x12/T
           (3, 12, 0),                                                  # a4 = x13
           (4, 13, -1), (4, 14, -2),                                    # a5 = x14/T + x15/T^2
           (5, 15, -1),                                                 # a6 = x16/T
           (6, 16, -1), (6, 17, -2),                                    # a7 = x17/T + x18/T^2
           (7, 18, -2))                                                 # a8 = x19/T^2
B_TERMS = ((0, 19, -2), (0, 20, -3),                                    # b1 = x20/T^2 + x21/T^3
           (1, 21, -2), (1, 22, -4),                                    # b2 = x22/T^2 + x23/T^4
           (2, 23, -2), (2, 24, -3),                                    # b3 = x24/T^2 + x25/T^3
           (3, 25, -2), (3, 26, -4),                                    # b4 = x26/T^2 + x27/T^4
           (4, 27, -2), (4, 28, -3),                                    # b5 = x28/T^2 + x29/T^3
           (5, 29, -2), (5, 30, -3), (5, 31, -4))                       # b6 = x30/T^2 + x31/T^3 + x32/T^4

def mbwr_parameters(model):
    """The 32 parameters of the MBWR equation of state.

    Parameters
    ----------
    model : {'MBWR', 'NewMBWR'}
        ``'MBWR'``: Johnson, Zollweg and Gubbins (1993); ``'NewMBWR'``: May and Mausbach (2012).

    Returns
    -------
    tuple of float

    Raises
    ------
    ValueError
        For an unknown model.
    """
    try:
        return MBWR_PARAMETERS[model]
    except KeyError:
        raise ValueError(f"Unknown MBWR model '{model}'. Available: {', '.join(MBWR_PARAMETERS)}") from None

def _coefficients(terms, n, x, kTstar):
    c = [0.0]*n
    for i, j, k in terms:
        c[i] = c[i] + x[j]*kTstar**k
    return c

def acoef(kTstar, model='MBWR'):
    r"""Coefficients :math:`a_1, \dots, a_8` of the MBWR equation of state at a reduced temperature (Table 5 of Johnson et
    al., 1993).
    """
    return _coefficients(A_TERMS, 8, mbwr_parameters(model), kTstar)

def bcoef(kTstar, model='MBWR'):
    r"""Coefficients :math:`b_1, \dots, b_6` of the MBWR equation of state at a reduced temperature (Table 6 of Johnson et
    al., 1993).
    """
    return _coefficients(B_TERMS, 6, mbwr_parameters(model), kTstar)

def Gfunc(rhostar):
    r"""Functions :math:`G_1, \dots, G_6` of the reduced density in the MBWR equation of state (Johnson et al.,
    1993).
    """
    gamma = 3.0
    F = exp(-gamma*rhostar**2)
    G = [-torch.expm1(-gamma*rhostar**2)/(2*gamma)]   # (1-F)/(2*gamma) without cancellation at low density
    for i in range(1,6):
        G.append(-(F*rhostar**(2*i)-(2*i)*G[i-1])/(2*gamma))
    return G

def dGfuncdrhos(rhostar):
    """First derivatives of :func:`Gfunc` with respect to the reduced density."""
    gamma = 3.0
    F = exp(-gamma*rhostar**2)
    dFdrhos = -2*gamma*rhostar*F
    G1 = -dFdrhos/(2*gamma)
    G2 = -(dFdrhos*rhostar**2+2*F*rhostar-2*G1)/(2*gamma)
    G3 = -(dFdrhos*rhostar**4+4*F*rhostar**3-4*G2)/(2*gamma)
    G4 = -(dFdrhos*rhostar**6+6*F*rhostar**5-6*G3)/(2*gamma)
    G5 = -(dFdrhos*rhostar**8+8*F*rhostar**7-8*G4)/(2*gamma)
    G6 = -(dFdrhos*rhostar**10+10*F*rhostar**9-10*G5)/(2*gamma)
    return [G1,G2,G3,G4,G5,G6]

def d2Gfuncdrhos(rhostar):
    """Second derivatives of :func:`Gfunc` with respect to the reduced density."""
    gamma = 3.0
    F = exp(-gamma*rhostar**2)
    dFdrhos = -2*gamma*rhostar*F
    d2Fdrhos = 2*gamma*(-1+2*gamma*rhostar**2)*F
    G1 = -d2Fdrhos/(2*gamma)
    G2 = -(d2Fdrhos*rhostar**2+4*dFdrhos*rhostar+2*F-2*G1)/(2*gamma)
    G3 = -(d2Fdrhos*rhostar**4+8*dFdrhos*rhostar**3+12*F*rhostar**2-4*G2)/(2*gamma)
    G4 = -(d2Fdrhos*rhostar**6+12*dFdrhos*rhostar**5+30*F*rhostar**4-6*G3)/(2*gamma)
    G5 = -(d2Fdrhos*rhostar**8+16*dFdrhos*rhostar**7+56*F*rhostar**6-8*G4)/(2*gamma)
    G6 = -(d2Fdrhos*rhostar**10+20*dFdrhos*rhostar**9+90*F*rhostar**8-10*G5)/(2*gamma)
    return [G1,G2,G3,G4,G5,G6]

def d3Gfuncdrhos(rhostar):
    """Third derivatives of :func:`Gfunc` with respect to the reduced density."""
    gamma = 3.0
    F = exp(-gamma*rhostar**2)
    dFdrhos = -2*gamma*rhostar*F
    d2Fdrhos = 2*gamma*(-1+2*gamma*rhostar**2)*F
    d3Fdrhos = 4*gamma**2*rhostar*(3-2*gamma*rhostar**2)*F
    G1 = -d3Fdrhos/(2*gamma)
    G2 = -(d3Fdrhos*rhostar**2+6*d2Fdrhos*rhostar+6*dFdrhos-2*G1)/(2*gamma)
    G3 = -(d3Fdrhos*rhostar**4+12*d2Fdrhos*rhostar**3+36*dFdrhos*rhostar**2+24*F*rhostar-4*G2)/(2*gamma)
    G4 = -(d3Fdrhos*rhostar**6+18*d2Fdrhos*rhostar**5+90*dFdrhos*rhostar**4+120*F*rhostar**3-6*G3)/(2*gamma)
    G5 = -(d3Fdrhos*rhostar**8+24*d2Fdrhos*rhostar**7+168*dFdrhos*rhostar**6+336*F*rhostar**5-8*G4)/(2*gamma)
    G6 = -(d3Fdrhos*rhostar**10+30*d2Fdrhos*rhostar**9+270*dFdrhos*rhostar**8+720*F*rhostar**7-10*G5)/(2*gamma)
    return [G1,G2,G3,G4,G5,G6]

def _mbwr_terms(rhostar, a, b, derivative=False):
    r"""Residual Helmholtz energy per particle of the MBWR equation of state, in units of epsilon, and optionally its
    derivative with respect to the reduced density.

    :math:`f = \sum_{i=1}^{8} a_i\rho^{i}/i + \sum_{i=1}^{6} b_i G_i(\rho)` and
    :math:`df/d\rho = \sum_i a_i\rho^{i-1} + \sum_i b_i G_i'(\rho)`. Same terms as :func:`Gfunc` and
    :func:`dGfuncdrhos`, with the polynomials in Horner form and the powers of the density built by multiplication
    (no general powers), which makes the evaluation on large grids several times cheaper.
    """
    gamma = 3.0
    r = rhostar
    r2 = r*r
    p = a[7]/8
    for i in range(6, -1, -1):
        p = p*r + a[i]/(i+1)
    f = p*r
    F = exp(-gamma*r2)
    G = -torch.expm1(-gamma*r2)/(2*gamma)        # G_1 = (1-F)/(2 gamma) without cancellation at low density
    f = f + b[0]*G
    if derivative:
        q = a[7]
        for i in range(6, -1, -1):
            q = q*r + a[i]
        dF = -2*gamma*r*F
        dG = -dF/(2*gamma)
        df = q + b[0]*dG
        r2im1 = r                                  # rho^(2i-1)
    else:
        df = None
    r2i = r2                                       # rho^(2i)
    for i in range(1, 6):
        if derivative:
            dG = -(dF*r2i + (2*i)*F*r2im1 - (2*i)*dG)/(2*gamma)
            df = df + b[i]*dG
            r2im1 = r2im1*r2
        G = -(F*r2i - (2*i)*G)/(2*gamma)
        f = f + b[i]*G
        r2i = r2i*r2
    return f, df

" The Lennard Jones equation of state"

###############################################################
class LJEOS():
    """MBWR equation of state of the full Lennard-Jones fluid.

    Parameters
    ----------
    sigma : float, default 1.0
        LJ diameter.
    epsilon : float, default 1.0
        LJ well depth.
    model : {'MBWR', 'NewMBWR'}, default 'MBWR'
        Parameter set: Johnson, Zollweg and Gubbins (1993), https://doi.org/10.1080/00268979300100411, or May and
        Mausbach (2012), https://doi.org/10.1103/PhysRevE.85.031201.

    Notes
    -----
    All methods take the density as a ``torch.float64`` tensor and the temperature ``kT`` in the energy unit of
    ``epsilon``.
    """
    def __init__(self,sigma=1.0,epsilon=1.0,model='MBWR'):
        self.sigma = sigma
        self.epsilon = epsilon
        self.model = model
        self._ab_cache = None

    def _ab(self,kT):
        """MBWR coefficients a(T) and b(T), cached for the last temperature.

        The phase-equilibrium routines evaluate the equation of state many times at the same temperatures, where the
        coefficients (32 powers of kT) cost about as much as the rest of the evaluation. The cache holds one entry: a
        float temperature is matched by value, a tensor by identity and version counter (so an in-place change is
        detected); tensors that require gradients, and other types, are not cached.
        """
        cacheable = (torch.is_tensor(kT) and not kT.requires_grad) or isinstance(kT, (float, int, np.floating))
        key = (self.epsilon, self.model)
        c = getattr(self, '_ab_cache', None)
        if cacheable and c is not None and c[0] == key:
            if torch.is_tensor(kT):
                if c[1] is kT and c[2] == kT._version:
                    return c[3], c[4]
            elif not torch.is_tensor(c[1]) and c[1] == kT:
                return c[3], c[4]
        kTstar = kT/self.epsilon
        a = acoef(kTstar,self.model)
        b = bcoef(kTstar,self.model)
        if cacheable:
            self._ab_cache = (key, kT, kT._version if torch.is_tensor(kT) else None, a, b)
        return a, b

    # the excess free enery density
    def fexc(self,rho,kT):
        r"""Excess (residual) Helmholtz free energy per unit volume, :math:`f_{exc}(\rho, T)`."""
        rhostar = rho*self.sigma**3
        a, b = self._ab(kT)
        fLJ, _ = _mbwr_terms(rhostar, a, b)
        return self.epsilon*rho*fLJ

    # the excess chemical potential
    def muexc(self,rho,kT):
        r"""Excess chemical potential, :math:`\mu_{exc} = \partial f_{exc}/\partial\rho`."""
        rhostar = rho*self.sigma**3
        a, b = self._ab(kT)
        fLJ, dfLJdrhostar = _mbwr_terms(rhostar, a, b, derivative=True)
        return self.epsilon*(fLJ+rhostar*dfLJdrhostar)

     # the excess pressure
    def pexc(self,rho,kT):
        r"""Excess pressure, :math:`p_{exc} = \rho\,\mu_{exc} - f_{exc}`."""
        return (-self.fexc(rho,kT)+self.muexc(rho,kT)*rho)

    # the derivative of the excess pressure
    def dpexcdrho(self,rho,kT):
        """Derivative of the excess pressure with respect to the density."""
        rhostar = rho*self.sigma**3
        a, b = self._ab(kT)
        dGdrhos = dGfuncdrhos(rhostar)
        d2Gdrhos = d2Gfuncdrhos(rhostar)
        dfLJdrhostar = a[0] + a[1]*rhostar+ a[2]*rhostar**2+a[3]*rhostar**3+a[4]*rhostar**4+a[5]*rhostar**5+a[6]*rhostar**6 + a[7]*rhostar**7
        dfLJdrhostar += b[0]*dGdrhos[0]+b[1]*dGdrhos[1]+b[2]*dGdrhos[2]+b[3]*dGdrhos[3]+b[4]*dGdrhos[4]+b[5]*dGdrhos[5]
        d2fLJdrhostar = a[1]+ 2*a[2]*rhostar+3*a[3]*rhostar**2+4*a[4]*rhostar**3+5*a[5]*rhostar**4+6*a[6]*rhostar**5 + 7*a[7]*rhostar**6
        d2fLJdrhostar += b[0]*d2Gdrhos[0]+b[1]*d2Gdrhos[1]+b[2]*d2Gdrhos[2]+b[3]*d2Gdrhos[3]+b[4]*d2Gdrhos[4]+b[5]*d2Gdrhos[5]
        return self.epsilon*(2*dfLJdrhostar+rhostar*d2fLJdrhostar)*rhostar

    # the derivative of the excess pressure
    def d2pexcdrho2(self,rho,kT):
        """Second derivative of the excess pressure with respect to the density."""
        rhostar = rho*self.sigma**3
        a, b = self._ab(kT)
        dGdrhos = dGfuncdrhos(rhostar)
        d2Gdrhos = d2Gfuncdrhos(rhostar)
        d3Gdrhos = d3Gfuncdrhos(rhostar)
        dfLJdrhostar = a[0] + a[1]*rhostar+ a[2]*rhostar**2+a[3]*rhostar**3+a[4]*rhostar**4+a[5]*rhostar**5+a[6]*rhostar**6 + a[7]*rhostar**7
        dfLJdrhostar += b[0]*dGdrhos[0]+b[1]*dGdrhos[1]+b[2]*dGdrhos[2]+b[3]*dGdrhos[3]+b[4]*dGdrhos[4]+b[5]*dGdrhos[5]
        d2fLJdrhostar = a[1]+ 2*a[2]*rhostar+3*a[3]*rhostar**2+4*a[4]*rhostar**3+5*a[5]*rhostar**4+6*a[6]*rhostar**5 + 7*a[7]*rhostar**6
        d2fLJdrhostar += b[0]*d2Gdrhos[0]+b[1]*d2Gdrhos[1]+b[2]*d2Gdrhos[2]+b[3]*d2Gdrhos[3]+b[4]*d2Gdrhos[4]+b[5]*d2Gdrhos[5]
        d3fLJdrhostar = 2*a[2]+6*a[3]*rhostar+12*a[4]*rhostar**2+20*a[5]*rhostar**3+30*a[6]*rhostar**4 + 42*a[7]*rhostar**5
        d3fLJdrhostar += b[0]*d3Gdrhos[0]+b[1]*d3Gdrhos[1]+b[2]*d3Gdrhos[2]+b[3]*d3Gdrhos[3]+b[4]*d3Gdrhos[4]+b[5]*d3Gdrhos[5]
        return self.epsilon*((3*d2fLJdrhostar+rhostar*d3fLJdrhostar)*rhostar+2*dfLJdrhostar+rhostar*d2fLJdrhostar)*self.sigma**3

    def f(self,rho,kT,l_de_Broglie=1.0):
        """Helmholtz free energy per unit volume, ideal gas included.

        Parameters
        ----------
        rho : torch.Tensor
            Density.
        kT : float
            Temperature.
        l_de_Broglie : float, default 1.0
            Thermal de Broglie wavelength, in the length unit of ``sigma``.
        """
        return kT*rho*(log(rho*l_de_Broglie**3)-1) + self.fexc(rho,kT)

    def mu(self,rho,kT,l_de_Broglie=1.0):
        """Chemical potential, ideal gas included.

        Parameters
        ----------
        rho : torch.Tensor
            Density.
        kT : float
            Temperature.
        l_de_Broglie : float, default 1.0
            Thermal de Broglie wavelength, in the length unit of ``sigma``.
        """
        return kT*log(rho*l_de_Broglie**3) + self.muexc(rho,kT)

    def p(self,rho,kT):
        r"""Pressure, :math:`p = \rho kT + p_{exc}`."""
        return kT*rho + self.pexc(rho,kT)
        
    def dpdrho(self,rho,kT): 
        """Derivative of the pressure with respect to the density."""
        return kT + self.dpexcdrho(rho,kT)

    def d2pdrho2(self,rho,kT): 
        """Second derivative of the pressure with respect to the density."""
        return self.d2pexcdrho2(rho,kT)

    def VLE(self,kTmin=0.62):
        """Vapor-liquid coexistence curve from the critical point down to ``kTmin``; see
        :func:`Calculate_VaporLiquidEquilibria`.
        """
        return Calculate_VaporLiquidEquilibria(self,kTmin=kTmin)

    def coexistence(self,kT):
        """Vapor-liquid coexistence at one temperature; see :func:`Calculate_Coexistence`.

        Returns
        -------
        tuple of float
            ``(rhov, rhol, p, mu)``.
        """
        return Calculate_Coexistence(self,kT)

    def coexistence_curve(self,kT,rhomax=1.1,npoints=2000):
        """Vapor-liquid coexistence and spinodals at many temperatures at once; see
        :func:`Calculate_CoexistenceCurve`.

        Returns
        -------
        dict of numpy.ndarray
            ``kT``, ``rhov``, ``rhol``, ``p``, ``mu``, ``rhosv``, ``rhosl``, ``nloops``, ``converged``; NaN where there is
            no coexistence.
        """
        return Calculate_CoexistenceCurve(self,kT,rhomax=rhomax,npoints=npoints)

    def spinodals(self,kT):
        """Spinodal densities at one temperature; see :func:`Calculate_Spinodals`."""
        return Calculate_Spinodals(self,kT)

    def critical_point(self):
        """Critical point; see :func:`Calculate_CriticalPoint`.

        Returns
        -------
        tuple of float
            ``(rhoc, kTc, pc)``.
        """
        return Calculate_CriticalPoint(self)

" The Lennard-Jones equation of state with a mean-field correction for a cut (and shifted) potential"

###############################################################
class LJcutEOS(LJEOS):
    r"""MBWR equation of state of the full LJ fluid plus a mean-field term for the truncated potential.

    The free-energy density is :math:`f = f_{LJ} + \delta\,\rho^2`, with :math:`\delta` in units of
    :math:`\epsilon\sigma^3`.

    Parameters
    ----------
    sigma, epsilon : float, default 1.0
        LJ parameters.
    cutoff : float, default 2.5
        Cut-off radius.
    shift_cutoff : bool, default True
        Shift the potential to zero at the cut-off.
    model : {'MBWR', 'NewMBWR'}, default 'MBWR'
        Parameter set of the full LJ fluid.
    correction : {'BH', 'Johnson'}, default 'BH'
        ``'BH'``: :math:`\delta = 2\pi\int_\sigma^\infty (u_{cut} - u_{LJ})\,r^2 dr`, the shift counted from
        :math:`\sigma`; it is the bulk limit of the MMFA functional when only the mean-field term is cut. ``'Johnson'``:
        :math:`\delta = 2\pi\int_0^\infty (u_{cut} - u_{LJ})\,r^2 dr`, the shift counted from zero, as proposed by
        Johnson, Zollweg and Gubbins (1993). For ``cutoff = 2.5`` with shift, :math:`\delta = 1.03522` (``'BH'``) and
        :math:`1.06940` (``'Johnson'``).

    Raises
    ------
    ValueError
        For an unknown correction.
    """
    def __init__(self,sigma=1.0,epsilon=1.0,cutoff=2.5,shift_cutoff=True,model='MBWR',correction='BH'):
        super().__init__(sigma=sigma,epsilon=epsilon,model=model)
        self.cutoff = cutoff
        self.shift_cutoff = shift_cutoff
        self.correction = correction
        M2cut = uatt_moments(sigma,epsilon,cutoff,shift_cutoff)[0]
        M2full = uatt_moments(sigma,epsilon,None)[0]
        self.delta = 2*np.pi*(M2cut - M2full)
        if correction == 'Johnson':
            if shift_cutoff and cutoff is not None:
                xc = cutoff/sigma
                # the shift also acts on 0 < r < sigma
                self.delta += -2*np.pi*epsilon*sigma**3*4.0*(xc**-12 - xc**-6)/3
        elif correction != 'BH':
            raise ValueError(f"Unknown correction '{correction}'. Available: BH, Johnson")

    def fexc(self,rho,kT):
        return super().fexc(rho,kT) + self.delta*rho**2

    def muexc(self,rho,kT):
        return super().muexc(rho,kT) + 2*self.delta*rho

    def dpexcdrho(self,rho,kT):
        return super().dpexcdrho(rho,kT) + 2*self.delta*rho

    def d2pexcdrho2(self,rho,kT):
        return super().d2pexcdrho2(rho,kT) + 2*self.delta

" The PeTS equation of state for the LJ fluid truncated and shifted at 2.5 sigma"

# Reference: Heier, M., Stephan, S., Liu, J., Chapman, W. G., Hasse, H., & Langenbach, K. (2018). Equation of state for the Lennard-Jones truncated and shifted fluid with a cut-off radius of 2.5 sigma based on perturbation theory and its applications to interfacial thermodynamics. Molecular Physics, 116(15-16), 2083-2094. https://doi.org/10.1080/00268976.2018.1447153
apets = (0.690603404,1.189317012,1.265604153,-24.34554201,93.67300357,-157.8773415,96.93736697)
bpets = (0.664852128,2.10733079,-9.597951213,-17.37871193,30.17506222,209.3942909,-353.2743581)
cpets = (0.127112544,3.052785558)

def PeTSdiameter(kT,sigma=1.0,epsilon=1.0):
    r"""Effective hard-sphere diameter of the PeTS equation of state, :math:`d = \sigma\,[1 - c_1\exp(-c_2\epsilon/kT)]`.

    Parameters
    ----------
    kT : float
        Temperature.
    sigma, epsilon : float, default 1.0
        LJ parameters.

    Returns
    -------
    float
    """
    x = -cpets[1]*epsilon/kT
    # torch.exp for tensors (the vectorized phase-equilibrium routines pass kT as a tensor): np.exp on a tensor is
    # deprecated in NumPy 2
    return sigma*(1.0-cpets[0]*(torch.exp(x) if torch.is_tensor(x) else np.exp(x)))

def _polyders(coefs,x,nder=3):
    "Value and first nder derivatives of the polynomial sum_i coefs[i]*x^i (Horner scheme)"
    out = []
    c = list(coefs)
    for n in range(nder+1):
        p = 0.0*x
        for ci in reversed(c):
            p = p*x + ci
        out.append(p)
        c = [i*ci for i,ci in enumerate(c)][1:]
        if len(c) == 0: c = [0.0]
    return out

_binom = ((1,),(1,1),(1,2,1),(1,3,3,1))

###############################################################
class PeTSEOS(LJEOS):
    r"""PeTS equation of state of the LJ fluid truncated and shifted at 2.5 sigma.

    Perturbation theory of Heier et al. (2018), https://doi.org/10.1080/00268976.2018.1447153, with the interface of
    :class:`LJEOS`. In reduced units,
    :math:`a_{res}/kT = a_{hs}(\eta)/kT + \rho\,[A_1(\eta)/T + A_2(\eta)/T^2]`, with :math:`\eta = \pi\rho d^3/6`,
    :math:`d = 1 - c_1\exp(-c_2/T)`, :math:`a_{hs}/kT = (4\eta - 3\eta^2)/(1 - \eta)^2`, :math:`A_1 = -2\pi I_1(\eta)`
    and :math:`A_2 = -\pi I_2(\eta)/[1 + (8\eta - 2\eta^2)/(1 - \eta)^4]`. Valid only for the cut-off radius 2.5 sigma
    with shift.

    Parameters
    ----------
    sigma, epsilon : float, default 1.0
        LJ parameters.
    """
    def __init__(self,sigma=1.0,epsilon=1.0):
        self.sigma = sigma
        self.epsilon = epsilon
        self.model = 'PeTS'
        self.cutoff = 2.5*sigma
        self.shift_cutoff = True

    def diameter(self,kT):
        """Effective hard-sphere diameter at the temperature ``kT``; see :func:`PeTSdiameter`."""
        return PeTSdiameter(kT,sigma=self.sigma,epsilon=self.epsilon)

    # g = a_res/kT per particle as a function of eta, and its derivatives up to third order
    def _gders(self,eta,kTstar,c,nder=3):
        hs = [(4*eta-3*eta**2)/(1-eta)**2, (4-2*eta)/(1-eta)**3, (10-4*eta)/(1-eta)**4, (36-12*eta)/(1-eta)**5]
        I1 = _polyders(apets,eta,nder)
        I2 = _polyders(bpets,eta,nder)
        # Q = 1/[1 + (8 eta - 2 eta^2)/(1-eta)^4] = N/D with polynomials N and D
        N = _polyders((1.0,-4.0,6.0,-4.0,1.0),eta,nder)
        D = _polyders((1.0,4.0,4.0,-4.0,1.0),eta,nder)
        Q = []
        for n in range(nder+1):
            q = N[n]
            for k in range(1,n+1):
                q = q - _binom[n][k]*D[k]*Q[n-k]
            Q.append(q/D[0])
        g = []
        for n in range(nder+1):
            R = 0.0*eta   # derivative of order n of I2*Q
            for k in range(n+1):
                R = R + _binom[n][k]*I2[k]*Q[n-k]
            g.append(-2*np.pi*I1[n]/kTstar - np.pi*R/kTstar**2)   # B = A1/T + A2/T^2
        # dispersion term eta*B/c: derivative of order n is (n*B^(n-1) + eta*B^(n))/c
        return [hs[0] + eta*g[0]/c] + [hs[n] + (n*g[n-1] + eta*g[n])/c for n in range(1,nder+1)]

    def _eta(self,rho,kT):
        kTstar = kT/self.epsilon
        c = np.pi*(self.diameter(kT)/self.sigma)**3/6
        return rho*self.sigma**3*c, kTstar, c

    # the excess free enery density
    def fexc(self,rho,kT):
        eta, kTstar, c = self._eta(rho,kT)
        g = self._gders(eta,kTstar,c,nder=0)
        return kT*rho*g[0]

    # the excess chemical potential
    def muexc(self,rho,kT):
        eta, kTstar, c = self._eta(rho,kT)
        g = self._gders(eta,kTstar,c,nder=1)
        return kT*(g[0] + eta*g[1])

    # the derivative of the excess pressure
    def dpexcdrho(self,rho,kT):
        eta, kTstar, c = self._eta(rho,kT)
        g = self._gders(eta,kTstar,c,nder=2)
        return kT*(2*eta*g[1] + eta**2*g[2])

    # the second derivative of the excess pressure
    def d2pexcdrho2(self,rho,kT):
        eta, kTstar, c = self._eta(rho,kT)
        g = self._gders(eta,kTstar,c)
        return kT*c*self.sigma**3*(2*g[1] + 4*eta*g[2] + eta**2*g[3])

# Objective function to critical point
def objective_cr(x,eos):
    r"""Residuals :math:`(\partial p/\partial\rho, \partial^2 p/\partial\rho^2)` at ``x = (rho, kT)``, zero at the critical
    point.
    """
    [rho,kT] = x
    # convert rho to tensor
    rho = torch.tensor(rho, dtype=torch.float64)
    return [eos.dpdrho(rho,kT).numpy(),eos.d2pdrho2(rho,kT).numpy()]

# Objective function to vapor-liquid equilibria
def objective(x,kT,eos):
    r"""Residuals :math:`(\mu_l - \mu_v, p_l - p_v)` at ``x = (rhov, rhol)`` and temperature ``kT``, zero at coexistence."""
    [rhov,rhol] = x
    rhov = torch.tensor(rhov, dtype=torch.float64)
    rhol = torch.tensor(rhol, dtype=torch.float64)
    return [eos.mu(rhol,kT).numpy()-eos.mu(rhov,kT).numpy(),eos.p(rhol,kT).numpy()-eos.p(rhov,kT).numpy()]

# Vapor-liquid equilibrium  
def Calculate_VaporLiquidEquilibria(eos,kTmin=0.62):
    """Vapor-liquid coexistence curve, from the critical point down to ``kTmin``.

    The temperatures go down from the critical one in steps of ``0.001*(kTc - kTmin*epsilon)`` while they are above
    ``kTmin*epsilon`` (about 1000 temperatures for any ``epsilon``), and the coexistence at all of them is computed at
    once by :func:`Calculate_CoexistenceCurve`.

    Parameters
    ----------
    eos : LJEOS
        Equation of state.
    kTmin : float, default 0.62
        Lowest temperature, in units of ``epsilon``.

    Returns
    -------
    list
        ``[rhoc, kTc, rho, kT, p]``: critical density and temperature, and the densities, temperatures and pressures
        along the binodal (vapor branch from low to high temperature, then the liquid branch from high to low). The
        first point of each branch is the critical point. Temperatures without coexistence between the outermost
        branches of the isotherm are NaN.
    """
    rhoc, kTc, pc = Calculate_CriticalPoint(eos)
    kT = [kTc]
    t = kTc
    while t > kTmin*eos.epsilon:
        t = t - 0.001*(kTc-kTmin*eos.epsilon)
        kT.append(t)
    kT = np.array(kT)
    c = Calculate_CoexistenceCurve(eos, kT[1:])
    rhov = np.r_[rhoc, c['rhov']]
    rhol = np.r_[rhoc, c['rhol']]
    p = np.r_[float(eos.p(torch.tensor(rhoc, dtype=torch.float64), kTc)), c['p']]
    return [rhoc,kTc,np.hstack((rhov[::-1],rhol)),np.hstack((kT[::-1],kT)),np.hstack((p[::-1],p))]

def Calculate_CriticalPoint(eos, guess=None):
    r"""Critical point, where :math:`\partial p/\partial\rho = \partial^2 p/\partial\rho^2 = 0`.

    Parameters
    ----------
    eos : LJEOS
        Equation of state.
    guess : sequence of float, optional
        Initial ``(rho, kT)`` (default ``(0.3/sigma**3, 1.2*epsilon)``).

    Returns
    -------
    tuple of float
        ``(rhoc, kTc, pc)``.
    """
    if guess is None:
        guess = [0.3/eos.sigma**3, 1.2*eos.epsilon]
    sol = optimize.root(objective_cr, guess, args=(eos), method='lm')
    rhoc, kTc = sol.x
    pc = float(eos.p(torch.tensor(rhoc, dtype=torch.float64), kTc))
    return rhoc, kTc, pc

def _spinodal_brackets(eos, kT, rhomax, npoints):
    "Grid, dp/drho on it and the indices i where dp/drho changes sign between i and i+1"
    rho = np.linspace(1e-4, rhomax, npoints)/eos.sigma**3
    dp = eos.dpdrho(torch.tensor(rho, dtype=torch.float64), kT).numpy()
    idx = np.where(np.sign(dp[1:]) != np.sign(dp[:-1]))[0]
    return rho, dp, idx

def Calculate_Spinodals(eos, kT, rhomax=1.1, npoints=4000):
    r"""Spinodal densities along an isotherm, where :math:`\partial p/\partial\rho` changes sign.

    Two values mean a single van der Waals loop, four or more multiple loops, and none a supercritical isotherm. An
    unpaired sign change at the highest densities (a loss of stability not recovered below ``rhomax``, outside the range
    of validity of the equation of state) is discarded.

    Parameters
    ----------
    eos : LJEOS
        Equation of state.
    kT : float
        Temperature.
    rhomax : float, default 1.1
        Largest density searched, in units of ``1/sigma**3``.
    npoints : int, default 4000
        Points of the search grid.

    Returns
    -------
    numpy.ndarray
        Spinodal densities in increasing order.
    """
    dpdrho = lambda rho: float(eos.dpdrho(torch.tensor(rho, dtype=torch.float64), kT))
    rho, dp, idx = _spinodal_brackets(eos, kT, rhomax, npoints)
    idx = idx[:2*(len(idx)//2)]
    return np.array([optimize.brentq(dpdrho, rho[i], rho[i+1]) for i in idx])

def Calculate_Coexistence(eos, kT, rhomax=1.1, npoints=2000):
    """Vapor-liquid coexistence at one temperature.

    The pressure at which the chemical potentials of the vapor and liquid branches are equal is found between the
    spinodals; with more than one van der Waals loop the outermost branches are used, with a warning.

    Parameters
    ----------
    eos : LJEOS
        Equation of state.
    kT : float
        Temperature.
    rhomax : float, default 1.1
        Largest density searched, in units of ``1/sigma**3``.
    npoints : int, default 2000
        Points of the search grid.

    Returns
    -------
    tuple of float
        ``(rhov, rhol, p, mu)``.

    Raises
    ------
    ValueError
        Above the critical temperature, or when a spinodal lies beyond ``rhomax``.
    """
    def val(fn, rho):
        return float(fn(torch.tensor(rho, dtype=torch.float64), kT))
    p = lambda rho: val(eos.p, rho)
    mu = lambda rho: val(eos.mu, rho)
    dpdrho = lambda rho: val(eos.dpdrho, rho)

    # 1. spinodals: sign changes of dp/drho along the isotherm
    rho, dp, idx = _spinodal_brackets(eos, kT, rhomax, npoints)
    if len(idx) < 2:
        if len(idx) == 0:
            raise ValueError(f"No van der Waals loop at kT = {kT}: temperature above the critical point.")
        raise ValueError("Spinodal outside the density range; change rhomax.")
    # an unpaired change at the highest densities bounds the liquid branch from above
    rho_upper = rho[idx[-1]] if len(idx) % 2 == 1 else rho[-1]
    idx = idx[:2*(len(idx)//2)]
    if len(idx) > 2:
        print(f"Warning: {len(idx)} spinodal points at kT = {kT}: the isotherm has more than one van der Waals loop. "
              "The coexistence is computed between the outermost branches.")
    i1, i2 = idx[0], idx[-1]
    rhos_v = optimize.brentq(dpdrho, rho[i1], rho[i1+1])   # vapor spinodal (pressure maximum)
    rhos_l = optimize.brentq(dpdrho, rho[i2], rho[i2+1])   # liquid spinodal (pressure minimum)
    pmax, pmin = p(rhos_v), p(rhos_l)

    # 2. densities of each branch at a given pressure
    rho_tiny = 1e-14/eos.sigma**3
    rhov_of_p = lambda P: optimize.brentq(lambda r: p(r) - P, rho_tiny, rhos_v, xtol=1e-16)
    rhol_of_p = lambda P: optimize.brentq(lambda r: p(r) - P, rhos_l, rho_upper, xtol=1e-16)

    # 3. pressure at which the chemical potentials are equal
    dmu = lambda P: mu(rhol_of_p(P)) - mu(rhov_of_p(P))
    plow = max(pmin, 0.0) + 1e-8*pmax
    phigh = min(pmax, p(rho_upper))*(1.0 - 1e-8)
    if phigh <= plow or dmu(plow)*dmu(phigh) > 0:
        raise ValueError(f"No direct coexistence between the outermost vapor and liquid branches at kT = {kT} "
                         f"({len(idx)} spinodal points): the equation of state is not reliable at this temperature.")
    pcoex = optimize.brentq(dmu, plow, phigh, xtol=1e-16, rtol=1e-13)

    rhov, rhol = rhov_of_p(pcoex), rhol_of_p(pcoex)
    return rhov, rhol, pcoex, mu(rhol)

def _bracketed_newton(fun, lo, hi, x0=None, rtol=4*np.finfo(float).eps, xtol=0.0, floor=1e-10, maxiter=200):
    r"""Elementwise root of ``fun`` in the brackets ``[lo, hi]`` by Newton steps safeguarded by bisection.

    ``fun(x)`` returns ``(f, dfdx)`` for a tensor ``x``; ``f(lo)`` and ``f(hi)`` must have opposite signs elementwise.
    A Newton step that leaves the current bracket, or is not finite, is replaced by bisection, and the bracket shrinks
    at every iteration, so each element converges like Newton near its root and never leaves its bracket. An element
    stops when the step is below ``xtol + rtol*|x|``, when ``f = 0``, when its bracket is that narrow, or when the
    round-off floor of ``f`` is reached: a step already below ``floor*|x|`` that did not decrease ``|f|``, or a Newton
    step below ``floor*|x|`` that leaves the bracket, which returns the end crossed (the equations of state lose digits by cancellation, so ``f`` is
    noisy at a level well above machine precision, and an end of the bracket can be set at the root by that noise).

    Returns
    -------
    x : torch.Tensor
        The roots.
    converged : torch.Tensor of bool
    """
    lo, hi = lo.clone(), hi.clone()
    sign_lo = torch.sign(fun(lo)[0])
    x = 0.5*(lo + hi) if x0 is None else torch.minimum(torch.maximum(x0, lo), hi)
    done = torch.zeros_like(x, dtype=torch.bool)
    f_prev = torch.full_like(x, np.inf)
    step_prev = torch.full_like(x, np.inf)
    for _ in range(maxiter):
        f, df = fun(x)
        stalled = (torch.abs(f) >= torch.abs(f_prev)) & (step_prev <= floor*torch.abs(x))
        left = torch.sign(f) == sign_lo                # the root is to the right of x
        lo = torch.where(left & ~done, x, lo)
        hi = torch.where(~left & ~done, x, hi)
        xn = x - f/df
        bad = ~torch.isfinite(xn) | (xn <= lo) | (xn >= hi)
        # a Newton step that lands just outside the bracket, within the round-off floor: the root is between x and the
        # end that was crossed (set at the root by the noise of f, or the root itself), and that end is taken
        at_end = bad & torch.isfinite(xn) & (torch.abs(xn - x) <= floor*torch.abs(x))
        end = torch.where(xn >= hi, hi, lo)
        xn = torch.where(bad, 0.5*(lo + hi), xn)
        tol = xtol + rtol*torch.abs(xn)
        conv = (torch.abs(xn - x) <= tol) | (f == 0) | (hi - lo <= tol) | stalled | at_end
        xn = torch.where((f == 0) | stalled, x, torch.where(at_end, end, xn))
        f_prev, step_prev = f, torch.abs(xn - x)
        x = torch.where(done, x, xn)
        done = done | conv
        if bool(done.all()):
            break
    return x, done

def Calculate_CoexistenceCurve(eos, kT, rhomax=1.1, npoints=2000):
    r"""Vapor-liquid coexistence and spinodals at many temperatures at once.

    Same formulation as :func:`Calculate_Coexistence`, evaluated for all temperatures together with vectorized calls to
    the equation of state:

    1. the sign changes of :math:`\partial p/\partial\rho` on a grid of ``npoints`` densities up to ``rhomax`` give the
       spinodals (the outermost ones when the isotherm has more than one van der Waals loop; an unpaired change at the
       highest densities bounds the liquid branch from above);
    2. the spinodals are refined by Newton steps on :math:`\partial p/\partial\rho = 0`, safeguarded by bisection;
    3. the coexistence pressure is the root of :math:`g(P) = \mu_l(P) - \mu_v(P)` between the spinodal pressures, found by
       safeguarded Newton steps in :math:`\ln P` with the exact derivative :math:`dg/dP = 1/\rho_l - 1/\rho_v`
       (Gibbs-Duhem at fixed temperature);
    4. at each pressure, the densities of the vapor branch (in :math:`\ln\rho`, between ``1e-14/sigma**3`` and the vapor
       spinodal) and of the liquid branch (between the liquid spinodal and the upper bound) are found by safeguarded
       Newton steps on :math:`p(\rho) = P`.

    Every root stays inside a bracket, as in the one-temperature routine, which remains the reference. Temperatures
    without coexistence (supercritical, spinodal beyond ``rhomax``, or no coexistence between the outermost branches)
    are returned as NaN, where :func:`Calculate_Coexistence` raises ``ValueError``.

    Parameters
    ----------
    eos : LJEOS
        Equation of state.
    kT : array_like
        Temperatures.
    rhomax : float, default 1.1
        Largest density searched, in units of ``1/sigma**3``.
    npoints : int, default 2000
        Points of the search grid.

    Returns
    -------
    dict of numpy.ndarray
        ``kT``; ``rhov``, ``rhol``, ``p``, ``mu`` at coexistence; ``rhosv``, ``rhosl``, the outermost spinodals;
        ``nloops``, the number of van der Waals loops (sign-change pairs) on the grid; ``converged``, False where an
        iteration reached its limit or there is no coexistence.
    """
    kT = np.atleast_1d(np.asarray(kT, dtype=float))
    n = kT.size
    out = {key: np.full(n, np.nan) for key in ('rhov', 'rhol', 'p', 'mu', 'rhosv', 'rhosl')}
    out['kT'] = kT.copy()
    out['nloops'] = np.zeros(n, dtype=int)
    out['converged'] = np.zeros(n, dtype=bool)
    T = lambda x: torch.as_tensor(x, dtype=torch.float64)

    # 1. sign changes of dp/drho on the grid, all temperatures in one call
    rho = np.linspace(1e-4, rhomax, npoints)/eos.sigma**3
    dp = eos.dpdrho(T(rho)[None, :], T(kT)[:, None]).numpy()
    change = np.sign(dp[:, 1:]) != np.sign(dp[:, :-1])
    i1 = np.zeros(n, dtype=int); i2 = np.zeros(n, dtype=int)
    rho_upper = np.full(n, rho[-1])
    loop = np.zeros(n, dtype=bool)
    multi = []
    for j in range(n):
        idx = np.flatnonzero(change[j])
        if len(idx) % 2 == 1:
            rho_upper[j] = rho[idx[-1]]
        idx = idx[:2*(len(idx)//2)]
        out['nloops'][j] = len(idx)//2
        if len(idx) >= 2:
            loop[j] = True
            i1[j], i2[j] = idx[0], idx[-1]
            if len(idx) > 2:
                multi.append(kT[j])
    if multi:
        print(f"Warning: more than one van der Waals loop at kT = {np.round(multi, 4)}. "
              "The coexistence is computed between the outermost branches.")
    if not loop.any():
        return out
    sel = np.flatnonzero(loop)
    t = T(kT[sel])

    # 2. outermost spinodals
    spin = lambda r: (eos.dpdrho(r, t), eos.d2pdrho2(r, t))
    rhos_v, ok_v = _bracketed_newton(spin, T(rho[i1[sel]]), T(rho[i1[sel] + 1]))
    rhos_l, ok_l = _bracketed_newton(spin, T(rho[i2[sel]]), T(rho[i2[sel] + 1]))
    out['rhosv'][sel], out['rhosl'][sel] = rhos_v.numpy(), rhos_l.numpy()
    pmax, pmin = eos.p(rhos_v, t), eos.p(rhos_l, t)
    upper = T(rho_upper[sel])

    # 3-4. coexistence pressure, with the branch densities at each pressure
    out['converged'][sel] = False
    plow = torch.clamp(pmin, min=0.0) + 1e-8*pmax
    phigh = torch.minimum(pmax, eos.p(upper, t))*(1.0 - 1e-8)
    rho_tiny = 1e-14/eos.sigma**3

    def restrict(mask):
        "keeps only the temperatures in mask (the others have no coexistence)"
        nonlocal sel, t, rhos_v, rhos_l, upper, plow, phigh, ok_v, ok_l
        m = mask.numpy()
        sel, t, rhos_v, rhos_l, upper = sel[m], t[mask], rhos_v[mask], rhos_l[mask], upper[mask]
        plow, phigh, ok_v, ok_l = plow[mask], phigh[mask], ok_v[mask], ok_l[mask]

    def branches(P, guess=(None, None)):
        def vap(s):
            r = torch.exp(s)
            return eos.p(r, t) - P, r*eos.dpdrho(r, t)
        liq = lambda r: (eos.p(r, t) - P, eos.dpdrho(r, t))
        if guess[0] is None:                           # ideal gas, inside the bracket
            guess = (torch.log(torch.minimum(P/t, 0.5*rhos_v)), guess[1])
        s, okv = _bracketed_newton(vap, torch.full_like(t, np.log(rho_tiny)), torch.log(rhos_v), guess[0])
        rl, okl = _bracketed_newton(liq, rhos_l, upper, guess[1])
        return torch.exp(s), rl, okv & okl, (s, rl)

    g = lambda rv, rl: eos.mu(rl, t) - eos.mu(rv, t)
    restrict(phigh > plow)
    if len(sel) == 0:
        return out
    rv, rl, _, _ = branches(plow); g_low = g(rv, rl)
    rv, rl, _, _ = branches(phigh); g_high = g(rv, rl)
    valid = g_low*g_high <= 0
    g_low, g_high = g_low[valid], g_high[valid]
    restrict(valid)
    if len(sel) == 0:
        return out
    # start of the outer iteration: linear interpolation of g in ln P between the brackets
    s_low, s_high = torch.log(plow), torch.log(phigh)
    s0 = s_low + (s_high - s_low)*g_low/(g_low - g_high)
    state = {'guess': (None, None)}

    def outer(s):
        P = torch.exp(s)
        rv, rl, _, state['guess'] = branches(P, state['guess'])
        return g(rv, rl), P*(1/rl - 1/rv)

    s, ok_p = _bracketed_newton(outer, s_low, s_high, s0)
    P = torch.exp(s)
    rv, rl, ok_rho, _ = branches(P, state['guess'])
    out['rhov'][sel], out['rhol'][sel] = rv.numpy(), rl.numpy()
    out['p'][sel], out['mu'][sel] = P.numpy(), eos.mu(rl, t).numpy()
    out['converged'][sel] = (ok_v & ok_l & ok_p & ok_rho).numpy()
    return out


def lj_equation_of_state(eos, sigma=1.0, epsilon=1.0, cutoff=None, shift_cutoff=False, attractive=None):
    """Bulk equation of state of the LJ fluid selected by the ``eos`` option of the functionals.

    Used by the 3D and the radial solvers, so that both choose the same equation of state and give the same warnings.

    Parameters
    ----------
    eos : {'JZG', 'JZG-Johnson', 'JZG-BH', 'PeTS'}
        ``'JZG'``: :class:`LJEOS`, whatever the cut-off. ``'JZG-Johnson'`` and ``'JZG-BH'``: :class:`LJcutEOS` with the
        corresponding mean-field correction (a plain :class:`LJEOS` when there is no cut-off). ``'PeTS'``:
        :class:`PeTSEOS`.
    sigma, epsilon : float
        LJ parameters.
    cutoff : float or None
        Cut-off radius (an absolute length); ``None`` for the full potential.
    shift_cutoff : bool
        Whether the cut potential is shifted.
    attractive : str or None
        Attractive functional (``'MFA'``, ``'WDA'``, ``'MMFA'`` or ``None``). The equation of state enters the functional
        only with ``'WDA'`` and ``'MMFA'``, and only then are the warnings printed.

    Returns
    -------
    LJEOS
        The equation of state.
    """
    uses_eos = attractive in ('WDA', 'MMFA')
    if eos == 'PeTS':
        ljeos = PeTSEOS(sigma=sigma, epsilon=epsilon)
        if uses_eos and (cutoff is None or not shift_cutoff or abs(cutoff/sigma - 2.5) > 1e-8):
            print("Warning: the PeTS EoS describes the LJ fluid truncated and shifted at 2.5 sigma; set cut_off=2.5*sigma and shift_cutoff=True.")
    elif eos in ('JZG-Johnson', 'JZG-BH') and cutoff is not None:
        ljeos = LJcutEOS(sigma=sigma, epsilon=epsilon, cutoff=cutoff, shift_cutoff=shift_cutoff, correction=eos.split('-')[1])
    else:
        ljeos = LJEOS(sigma=sigma, epsilon=epsilon)
        if eos in ('JZG-Johnson', 'JZG-BH') and uses_eos:
            print(f"Warning: eos='{eos}' requested without a cut-off; using the full LJ equation of state.")
    return ljeos
