r"""Classical DFT of Lennard-Jones fluids with spherical symmetry (radial solver, experimental).

:class:`RadialDFT` solves for profiles :math:`\rho(r)` that depend only on the distance to the origin: a fluid around
a fixed particle (radial distribution function by the test-particle method), spherical cavities and pores. The
functional is the same as in the 3D solver :class:`pydftlj.dft.DFT` (same weight functions, split of the attractive
potential, equation of state and :math:`\hat u_{att}(0)`), so that differences between the two solvers are purely
numerical.

**Numerical method**

- Grid :math:`r_i = i\,\Delta r`, :math:`i = 0, \dots, M-1`, with :math:`M = N_r + N_{pad}`. The first :math:`N_r`
  points form the domain :math:`[0, r_{max})`, where the density is free; in the padding the density is the bulk
  density (open boundary, grand canonical ensemble).
- For a radial function the 3D Fourier transform is a sine transform,
  :math:`\hat f(k) = \frac{4\pi}{k}\int_0^\infty r f(r)\sin(kr)\,dr`, evaluated with the type-I discrete sine transform
  on :math:`k_j = j\pi/(M\Delta r)`. Only deviations from the bulk are transformed; the uniform part enters through
  the :math:`k = 0` values of the weights.
- Vector weighted densities have only a radial component, :math:`n_{2r} = -dn_3/dr`, computed with the order-1 Hankel
  (:math:`j_1`) transform. The forward and inverse transforms are discrete adjoints with the volume element
  :math:`4\pi r^2\Delta r`, so the one-body direct correlation function is the exact derivative of the discrete free
  energy.

Limitations: grand canonical ensemble only, double precision, no Lanczos factor.
"""

import numpy as np
from numpy import pi
import torch
from .eos import HSEOS, LJEOS, LJcutEOS, PeTSEOS, BHdiameter, PeTSdiameter
from .aux import w3FT, w2FT, phi1func, dphi1dnfunc, phi2func, dphi2dnfunc, phi3func, dphi3dnfunc, lj3dFT, uattFT_quadrature, fmt_phi_functions

# Author: Elvis do A. Soares
# Github: @elvissoares
# Date: 2026-12-04

" The DFT model for Lennard-Jones fluids with spherical symmetry (radial solver) "

" The functional is the same as in the 3D solver (pydftlj.dft.DFT): same weight functions, same split "
" of the attractive potential, same equation of state and the same u_att(k=0). Only the geometry changes. "

" Grid: r_i = i*dr, i = 0..M-1, with M = Nr + Npad. The first Nr points form the domain [0, rmax), where the "
" density is free; in the padding the density is the bulk density rhob (open boundary, grand canonical). "

" Convolutions: for a radial function the 3D Fourier transform is a sine transform, "
"     f_hat(k) = (4 pi/k) int r f(r) sin(kr) dr,    f(r) = 1/(2 pi^2 r) int k f_hat(k) sin(kr) dk, "
" evaluated with the type-I discrete sine transform (DST-I) on k_j = j*pi/(M*dr). Only deviations from the "
" bulk are transformed; the uniform part enters through the k = 0 values of the weights. "
" The value at r = 0 is the limit of the inverse transform, f(0) = 1/(2 pi^2) int k^2 f_hat(k) dk. "

" Vector weighted densities have only a radial component, n2vec = n2r(r) r_hat with n2r = -dn3/dr. A radial "
" vector field v_r(r) r_hat has the transform -i k_hat V(k), with the order-1 Hankel pair "
"     V(k) = 4 pi int r^2 v_r(r) j1(kr) dr,    v_r(r) = 1/(2 pi^2) int k^2 V(k) j1(kr) dk. "
" Since w2vec_hat = -i k w3_hat (as in the 3D solver), n2r is the inverse j1 transform of k rho_hat w3_hat, and "
" the vector contribution to c1 is the inverse sine transform of -k V(k) w3_hat(k), with V the j1 transform of "
" dPhi/dn2vec. Both pairs are discrete adjoints of each other with the volume element 4 pi r^2 dr, so c1 is "
" the exact functional derivative of the discrete free energy. "

FMT_MODELS = ('RF', 'WBI', 'WBII', 'aRF', 'aWBI', 'aWBII')


class RadialDFT():
    r"""Classical DFT of a Lennard-Jones fluid with spherical symmetry, in the grand canonical ensemble.

    The calls follow a fixed order: the constructor, :meth:`set_fluid_properties`, :meth:`set_geometry`,
    :meth:`set_external_potential` (optional), :meth:`set_temperature`, :meth:`set_bulk_density`,
    :meth:`set_initial_condition`, and finally ``Optimizer.create(name, dft).run()``. All fields are tensors of length
    ``M`` (domain and padding) in double precision.

    Parameters
    ----------
    functional : str, default 'WBI+MMFA'
        Same options as :class:`pydftlj.dft.DFT`: ``'RF'``, ``'WBI'``, ``'WBII'``, ``'aRF'``, ``'aWBI'``, ``'aWBII'``,
        optionally followed by ``'+MFA'``, ``'+WDA'`` or ``'+MMFA'``.
    device : str or None, default 'cpu'
        Torch device. ``None`` picks CUDA when available. A GPU only pays off for grids above about 1e4 points.
    verbose : bool, default True
        Print the setup.
    kernel : {'quadrature', 'yukawa'}, default 'quadrature'
        Fourier transform of the attractive potential used by ``MMFA`` (as in :class:`pydftlj.dft.DFT`).
    lanczos : bool, default False
        Must be ``False``: the Lanczos factor of the 3D solver is not isotropic and has no radial counterpart.
    eos : {'JZG', 'JZG-Johnson', 'JZG-BH', 'PeTS'}, default 'JZG'
        Bulk equation of state of the ``WDA`` and ``MMFA`` functionals (as in :class:`pydftlj.dft.DFT`).
    psi : float, optional
        Radius of the ``WDA`` weight in units of the hard-sphere diameter (default 1.3862, or 1.21 with ``eos='PeTS'``).

    Attributes
    ----------
    r, k : torch.Tensor
        Radial and wavenumber grids, of length ``M``.
    Nr, M : int
        Number of points of the domain and of the whole grid.
    rho : torch.Tensor
        Density profile on the whole grid.
    Nexc : torch.Tensor
        Excess number of particles, :math:`\int (\rho - \rho_b)\,4\pi r^2 dr`.
    c1 : torch.Tensor
        One-body direct correlation function.
    mu, pb : float
        Chemical potential and pressure of the bulk fluid.

    Raises
    ------
    NotImplementedError
        If ``lanczos=True``.
    ValueError
        For an unknown functional, kernel or equation of state.
    """

    def __init__(self, functional='WBI+MMFA', device='cpu', verbose=True, kernel='quadrature',
                 lanczos=False, eos='JZG', psi=None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        elif str(device).startswith('cuda') and not torch.cuda.is_available():
            print(f"Device '{device}' requested but CUDA is not available: using CPU.")
            device = 'cpu'
        self.device = torch.device(device)
        self.dtype = torch.float64
        self.precision = 'double'

        if lanczos:
            # the Lanczos factor of the 3D solver is a product of sinc functions of kx, ky and kz (not isotropic);
            # it has no exact radial counterpart
            raise NotImplementedError("lanczos=True is not available in the radial solver.")
        self.lanczos = False

        self.functional = functional
        if '+' in functional:
            self.fmtfunctional, self.ljfunctional = functional.split('+')
        else:
            self.fmtfunctional, self.ljfunctional = functional, None
        if self.fmtfunctional not in FMT_MODELS:
            raise ValueError(f"Unknown FMT functional '{self.fmtfunctional}'. Available: {', '.join(FMT_MODELS)}")
        if self.ljfunctional not in (None, 'MFA', 'WDA', 'MMFA'):
            raise ValueError(f"Unknown attractive functional '{self.ljfunctional}'. Available: MFA, WDA, MMFA")

        if eos not in ('JZG', 'JZG-Johnson', 'JZG-BH', 'PeTS'):
            raise ValueError(f"Unknown eos '{eos}'. Available: JZG, JZG-Johnson, JZG-BH, PeTS")
        self.eos = eos
        if self.ljfunctional == 'WDA':
            self.psi = psi if psi is not None else (1.21 if self.eos == 'PeTS' else 1.3862)

        if kernel not in ('quadrature', 'yukawa'):
            raise ValueError(f"Unknown kernel '{kernel}'. Available kernels: quadrature, yukawa")
        self.kernel = kernel
        self.rtail = 10.0
        if self.ljfunctional == 'MFA':
            self.uatt_kernel = 'yukawa'
        elif self.ljfunctional == 'MMFA':
            self.uatt_kernel = self.kernel
        else:
            self.uatt_kernel = None

        self.verbose = verbose
        if self.verbose:
            print('========== PyDFTlj: cDFT for LJ fluids, spherical symmetry ==========')
            print(f"Functional    : {self.functional}")
            if self.ljfunctional in ('WDA', 'MMFA'):
                print(f"Bulk EoS      : {self.eos}")
            if self.uatt_kernel is not None:
                print(f"u_att kernel  : {self.uatt_kernel}")
            print("Lanczos factor: off")
            print(f"Device        : {self.device}, double precision")
            print('=====================================================================')

    def _log(self, *args, **kwargs):
        if self.verbose:
            print(*args, **kwargs)

    def _tensor(self, x):
        return torch.as_tensor(x, dtype=self.dtype, device=self.device)

    # ------------------------------------------------------------------ setup
    def set_fluid_properties(self, sigma=1.0, epsilon=1.0, cut_off=None, shift_cutoff=False):
        """Set the parameters of the fluid.

        Parameters
        ----------
        sigma : float, default 1.0
            LJ diameter.
        epsilon : float, default 1.0
            LJ well depth.
        cut_off : float or None, default None
            Cut-off radius of the LJ potential; ``None`` uses the full potential.
        shift_cutoff : bool, default False
            Shift the potential to zero at the cut-off.
        """
        self.sigma = sigma
        self.epsilon = epsilon
        self.rcut = cut_off
        self.shift_cutoff = shift_cutoff
        self._log(f"sigma = {sigma}, epsilon = {epsilon}, cut-off = {cut_off}" + (" (shifted)" if shift_cutoff else ""))

    def _kernel_range(self):
        "Largest radius of the weight functions, with d <= sigma"
        a = 0.5*self.sigma
        if self.ljfunctional == 'WDA':
            a = max(a, self.psi*self.sigma)
        elif self.ljfunctional == 'MMFA':
            a = max(a, self.sigma, self.rcut if self.rcut is not None else self.rtail*self.sigma)
        elif self.ljfunctional == 'MFA':
            a = max(a, self.rcut if self.rcut is not None else self.rtail*self.sigma)
        return a

    def set_geometry(self, rmax, dr, padding=None):
        """Define the radial grid.

        Parameters
        ----------
        rmax : float
            End of the domain :math:`[0, r_{max})` where the density is free.
        dr : float
            Grid spacing.
        padding : float, optional
            Length of the padding region beyond ``rmax``, where the density is the bulk density. The default, twice the range
            of the widest weight function plus ``sigma``, keeps the odd periodic images of the sine transform away from the
            domain.

        Raises
        ------
        ValueError
            If :meth:`set_fluid_properties` was not called before.
        """
        if not hasattr(self, 'sigma'):
            raise ValueError("Call set_fluid_properties before set_geometry.")
        self.dr = float(dr)
        self.Nr = int(round(rmax/self.dr))
        self.rmax = self.Nr*self.dr
        if padding is None:
            padding = 2*self._kernel_range() + self.sigma
        self.Npad = int(np.ceil(padding/self.dr - 1e-9))
        self.M = self.Nr + self.Npad
        self.Rbox = self.M*self.dr

        idx = torch.arange(self.M, dtype=self.dtype, device=self.device)
        self.r = idx*self.dr
        self.dk = pi/self.Rbox
        self.k = idx*self.dk
        self.rinv = torch.where(self.r > 0, 1.0/torch.where(self.r > 0, self.r, 1.0), 0.0)
        self.kinv = torch.where(self.k > 0, 1.0/torch.where(self.k > 0, self.k, 1.0), 0.0)
        self.W = 4*pi*self.r**2*self.dr                       # volume element (zero at r = 0)
        self.domain = idx < self.Nr

        self.Vext_raw = torch.zeros(self.M, dtype=self.dtype, device=self.device)
        self.Vext = torch.zeros_like(self.Vext_raw)

        self._log(f"Domain        : [0, {self.rmax:.4f}) with dr = {self.dr} ({self.Nr} points)")
        self._log(f"Padding       : {self.Npad} points; transform length M = {self.M}, Rbox = {self.Rbox:.4f}")

    def set_external_potential(self, Vext):
        """Set the external potential.

        Must be called before :meth:`set_temperature`, where the allowed region ``Vext/kT < 36.8`` is defined.

        Parameters
        ----------
        Vext : array_like
            External potential on the domain points (length ``Nr``; zero in the padding) or on the whole grid (length
            ``M``). ``numpy.inf`` is allowed, but avoid ``inf - inf`` at ``r = 0`` when evaluating a pair potential there.

        Raises
        ------
        ValueError
            If the length is neither ``Nr`` nor ``M``.
        """
        V = self._tensor(np.asarray(Vext, dtype=np.float64))
        if V.numel() == self.Nr:
            self.Vext_raw[:] = 0.0
            self.Vext_raw[:self.Nr] = V
        elif V.numel() == self.M:
            self.Vext_raw[:] = V
        else:
            raise ValueError(f"Vext must have {self.Nr} (domain) or {self.M} (domain + padding) points.")
        if hasattr(self, 'kT'):
            print("Warning: external potential set after set_temperature; call set_temperature again to update the allowed region.")

    def set_temperature(self, kT=1.0):
        """Set the temperature and build the weight functions.

        The hard-sphere diameter is the Barker-Henderson diameter for the LJ functionals (the PeTS diameter with
        ``eos='PeTS'``) and ``sigma`` for pure hard spheres.

        Parameters
        ----------
        kT : float, default 1.0
            Temperature in energy units.
        """
        self.kT = kT
        self.beta = 1/kT
        if self.ljfunctional is not None:
            if self.eos == 'PeTS' and self.ljfunctional in ('WDA', 'MMFA'):
                self.d = PeTSdiameter(kT, sigma=self.sigma, epsilon=self.epsilon)
            else:
                self.d = BHdiameter(kT, sigma=self.sigma, epsilon=self.epsilon)
        else:
            self.d = self.sigma
        self._create_system()

    def _create_system(self):
        # allowed region: inside the domain and below the cut of the external potential (as in the 3D solver)
        self.allowed = self.domain & (self.beta*self.Vext_raw < 36.8)
        self.Vext[:] = torch.where(self.allowed | ~self.domain, self.Vext_raw, 36.8*self.kT)

        self.hseos = HSEOS(sigma=self.d, model=self.fmtfunctional)
        if self.eos == 'PeTS':
            self.ljeos = PeTSEOS(sigma=self.sigma, epsilon=self.epsilon)
        elif self.eos in ('JZG-Johnson', 'JZG-BH') and self.rcut is not None:
            self.ljeos = LJcutEOS(sigma=self.sigma, epsilon=self.epsilon, cutoff=self.rcut,
                                  shift_cutoff=self.shift_cutoff, correction=self.eos.split('-')[1])
        else:
            self.ljeos = LJEOS(sigma=self.sigma, epsilon=self.epsilon)

        self.eps = 100*torch.finfo(self.dtype).eps
        k = self.k
        self.w3_hat = w3FT(k, sigma=self.d)
        self.w2_hat = w2FT(k, sigma=self.d)
        if self.ljfunctional == 'MFA':
            self.ulj_hat = lj3dFT(k, self.sigma, self.epsilon, cutoff=self.rcut, shift_cutoff=self.shift_cutoff, model='WCA')
            self.amft = self.ulj_hat[0]
        elif self.ljfunctional == 'WDA':
            self.w_hat = w3FT(k, sigma=2*self.psi*self.d)/(pi*(2*self.psi*self.d)**3/6)
        elif self.ljfunctional == 'MMFA':
            if self.uatt_kernel == 'quadrature':
                self.ulj_hat = uattFT_quadrature(k, self.sigma, self.epsilon, cutoff=self.rcut,
                                                 shift_cutoff=self.shift_cutoff, rtail=self.rtail)
            else:
                self.ulj_hat = lj3dFT(k, self.sigma, self.epsilon, cutoff=self.rcut, shift_cutoff=self.shift_cutoff, model='BH')
            self.amft = self.ulj_hat[0]
            self.w_hat = w3FT(k, sigma=2*self.d)/(pi*(2*self.d)**3/6)

        self._log(f"kT = {self.kT}, d = {self.d:.6f}, allowed points: {int(self.allowed.sum())} of {self.Nr}")

    def set_bulk_density(self, rhob):
        """Set the bulk density, which fixes the chemical potential (grand canonical ensemble).

        Parameters
        ----------
        rhob : float
            Bulk density, also imposed in the padding region.
        """
        self.rhob = rhob
        self.fid = self.kT*rhob*(np.log(rhob) - 1.0)
        self.muid = self.kT*np.log(rhob)
        rb = torch.tensor(rhob, dtype=torch.float64)
        self.fhs = self.kT*self.hseos.betaf(rb).item()
        self.muhs = self.kT*self.hseos.betamu(rb).item()
        if self.ljfunctional in ('WDA', 'MMFA'):
            self.fatt = self.ljeos.fexc(rb, self.kT).item() - self.fhs
            self.muatt = self.ljeos.muexc(rb, self.kT).item() - self.muhs
        elif self.ljfunctional == 'MFA':
            self.fatt = 0.5*rhob**2*float(self.amft)
            self.muatt = rhob*float(self.amft)
        else:
            self.fatt = self.muatt = 0.0
        self.fexc = self.fhs + self.fatt
        self.muexc = self.muhs + self.muatt
        self.f = self.fid + self.fexc
        self.mu = self.muid + self.muexc
        self.pb = self.mu*rhob - self.f
        self._log(f"rho_b = {rhob}, mu = {self.mu:.8f}, p = {self.pb:.8e}")

    def set_initial_condition(self, model='bulk'):
        """Set the initial density profile.

        Parameters
        ----------
        model : {'bulk', 'idealgas'}, default 'bulk'
            ``'bulk'``: uniform density ``rhob``. ``'idealgas'``: ``rhob*exp(-Vext/kT)``, usually more robust with strongly
            repulsive external potentials.

        Raises
        ------
        ValueError
            For an unknown model.
        """
        rho = torch.full((self.M,), float(self.rhob), dtype=self.dtype, device=self.device)
        if model == 'idealgas':
            rho = torch.where(self.domain, self.rhob*torch.exp(-self.beta*self.Vext), rho)
        elif model != 'bulk':
            raise ValueError(f"Unknown initial condition '{model}'. Available: bulk, idealgas")
        rho = torch.where(self.domain & ~self.allowed, torch.full_like(rho, 1e-16), rho)
        self.state = torch.log(rho)
        self.Ngrideff = int(self.allowed.sum())
        self.apply_update()

    # ------------------------------------------------------------------ transforms
    def _trig_sums(self, a):
        """C_i = sum_{j=1}^{M-1} a_j cos(pi i j/M), S_i = sum_{j=1}^{M-1} a_j sin(pi i j/M), i = 0..M-1 (a_0 is ignored).
        The same sums give the forward transforms (sum over i) by the symmetry of the kernel."""
        M = self.M
        A = torch.cat([a.new_zeros(1), a[1:], a.new_zeros(M)])
        Z = torch.fft.rfft(A)[:M]
        return Z.real, -Z.imag

    def ft(self, f):
        r"""Sine (3D Fourier) transform of a radial function.

        Parameters
        ----------
        f : torch.Tensor
            Function on the radial grid; it must vanish at the end of the grid (transform deviations from the bulk).

        Returns
        -------
        torch.Tensor
            :math:`\hat f(k_j) = \frac{4\pi}{k_j}\sum_i r_i f_i \sin(k_j r_i)\,\Delta r`, with the ``k = 0`` entry set to zero.
        """
        S = self._trig_sums(self.r*f)[1]
        return 4*pi*self.dr*S*self.kinv

    def ift(self, g):
        r"""Inverse sine (3D Fourier) transform.

        Parameters
        ----------
        g : torch.Tensor
            Function on the wavenumber grid.

        Returns
        -------
        torch.Tensor
            :math:`f(r) = \frac{1}{2\pi^2 r}\int k\,g(k)\sin(kr)\,dk`; the value at ``r = 0`` is the limit
            :math:`\frac{1}{2\pi^2}\int k^2 g(k)\,dk`.
        """
        S = self._trig_sums(self.k*g)[1]
        f0 = torch.sum(self.k**2*g)*self.dk/(2*pi**2)
        f = S*self.rinv*self.dk/(2*pi**2)
        return torch.where(self.r > 0, f, f0)

    def ft_j1(self, v):
        r"""Order-1 Hankel transform of the radial component of a vector field.

        Parameters
        ----------
        v : torch.Tensor
            Radial component :math:`v_r(r)` of the field :math:`v_r(r)\,\hat r`.

        Returns
        -------
        torch.Tensor
            :math:`V(k) = 4\pi\int r^2 v_r(r)\,j_1(kr)\,dr`; the 3D transform of the field is :math:`-i\hat k\,V(k)`.
        """
        S = self._trig_sums(v)[1]
        C = self._trig_sums(self.r*v)[0]
        return 4*pi*self.dr*(S - self.k*C)*self.kinv**2

    def ift_j1(self, A):
        r"""Inverse order-1 Hankel transform.

        Parameters
        ----------
        A : torch.Tensor
            Amplitude :math:`A(k)` of a field whose 3D transform is :math:`-i\hat k\,A(k)`.

        Returns
        -------
        torch.Tensor
            Radial component :math:`v_r(r) = \frac{1}{2\pi^2}\int k^2 A(k)\,j_1(kr)\,dk`, with :math:`v_r(0) = 0`.
        """
        S = self._trig_sums(A)[1]
        C = self._trig_sums(self.k*A)[0]
        return (S*self.rinv**2 - C*self.rinv)*self.dk/(2*pi**2)

    # ------------------------------------------------------------------ functional
    def _weighted_densities(self, rho):
        rho_hat = self.ft(rho - self.rhob)
        n = {}
        n3 = self.rhob*self.w3_hat[0] + self.ift(rho_hat*self.w3_hat)
        n2 = self.rhob*self.w2_hat[0] + self.ift(rho_hat*self.w2_hat)
        n['n2r'] = self.ift_j1(self.k*rho_hat*self.w3_hat)            # n2vec = -grad n3
        n['n3'] = torch.clamp(n3, max=1.0 - self.eps)
        n['n2'] = torch.clamp(n2, min=1e-16)
        if self.ljfunctional in ('WDA', 'MMFA'):
            n['rhobar'] = self.rhob*self.w_hat[0] + self.ift(rho_hat*self.w_hat)
        if self.ljfunctional in ('MFA', 'MMFA'):
            n['uint'] = self.rhob*self.ulj_hat[0] + self.ift(rho_hat*self.ulj_hat)
        return n

    def _phi_hs(self, n3, n2, n2r, derivatives=False):
        """FMT free energy density Phi (in units of kT) and, if requested, its derivatives:
        S2 and S3 are the coefficients of the scalar weights w2 and w3, and V that of the vector weight w2vec."""
        model, d = self.fmtfunctional, self.d
        n1, n0, n1r = n2/(2*pi*d), n2/(pi*d**2), n2r/(2*pi*d)
        p1, dp1, p2, dp2, p3, dp3 = fmt_phi_functions(n3, model=model)
        if model.startswith('a'):
            xi = torch.clamp(n2r**2/n2**2, max=1.0 - self.eps)
            phi = n0*p1 + p2*(n1*n2 - n1r*n2r) + p3*n2**3*(1 - xi)**3
        else:
            phi = n0*p1 + p2*(n1*n2 - n1r*n2r) + p3*(n2**3 - 3*n2*n2r**2)
        if not derivatives:
            return phi
        if model.startswith('a'):
            dn2 = n1*p2 + 3*n2**2*(1 + xi)*(1 - xi)**2*p3
            dn3 = n0*dp1 + (n1*n2 - n1r*n2r)*dp2 + n2**3*(1 - xi)**3*dp3
            dn2r = -n1r*p2 - 6*n2*n2r*(1 - xi)**2*p3
        else:
            dn2 = n1*p2 + 3*(n2**2 - n2r**2)*p3
            dn3 = n0*dp1 + (n1*n2 - n1r*n2r)*dp2 + (n2**3 - 3*n2*n2r**2)*dp3
            dn2r = -n1r*p2 - 6*n2*n2r*p3
        dn0, dn1, dn1r = p1, n2*p2, -n2r*p2
        S2 = dn0/(pi*d**2) + dn1/(2*pi*d) + dn2
        V = dn2r + dn1r/(2*pi*d)
        return phi, S2, dn3, V

    def _mu_corr(self, rhobar):
        "Derivative of the correlation free energy density (WDA, MMFA) with respect to rhobar"
        m = self.ljeos.muexc(rhobar, self.kT) - self.kT*self.hseos.betamu(rhobar)
        if self.ljfunctional == 'MMFA':
            m = m - self.amft*rhobar
        return m

    def _f_corr(self, rhobar):
        "Correlation free energy density of WDA and MMFA as a function of rhobar"
        f = self.ljeos.fexc(rhobar, self.kT) - self.kT*self.hseos.betaf(rhobar)
        if self.ljfunctional == 'MMFA':
            f = f - 0.5*self.amft*rhobar**2
        return f

    def _bulk_terms(self):
        """Derivatives of the free-energy density at the bulk weighted densities (constants of the bulk state), cached
        for the current bulk density, temperature and hard-sphere diameter."""
        key = (float(self.rhob), float(self.kT), float(self.d), float(getattr(self, 'amft', 0.0)), id(getattr(self, 'ljeos', None)),
               id(self.w3_hat))
        cache = getattr(self, '_bulk_cache', None)
        if cache is not None and cache[0] == key:
            return cache[1]
        with torch.no_grad():
            zero = torch.zeros(1, dtype=self.dtype, device=self.device)
            nb3, nb2 = zero + self.rhob*self.w3_hat[0], zero + self.rhob*self.w2_hat[0]
            _, S2b, S3b, _ = self._phi_hs(nb3, nb2, zero, derivatives=True)
            terms = dict(nb3=nb3, nb2=nb2, S2b=S2b, S3b=S3b)
            if self.ljfunctional in ('WDA', 'MMFA'):
                terms['mb'] = self._mu_corr(zero + self.rhob)
        self._bulk_cache = (key, terms)
        return terms

    def _free_energy_density(self, rho, n):
        """Excess free energy density (energy units), kT*Phi_hs + attractive part, with the part linear in the
        deviation of each weighted density from the bulk replaced by its exact integral:
            f -> f - sum_a (df/dn_a)_b (n_a - n_a,b) + sum_a (df/dn_a)_b w_a(k=0) (rho - rho_b).
        In the continuum both forms have the same integral, because int (n_a - n_a,b) dr = w_a(0) int (rho - rho_b) dr.
        On the grid the sum of a convolution only approximates w_a(0); with this form c1 (whose uniform part uses
        w_a(0)) is the exact derivative of the discrete free energy. The correction vanishes for the bulk fluid."""
        b = self._bulk_terms()
        drho = rho - self.rhob
        nb3, nb2, S2b, S3b = b['nb3'], b['nb2'], b['S2b'], b['S3b']
        phi = self._phi_hs(n['n3'], n['n2'], n['n2r'])
        fexc = self.kT*(phi - S2b*(n['n2'] - nb2) - S3b*(n['n3'] - nb3)
                        + (S2b*self.w2_hat[0] + S3b*self.w3_hat[0])*drho)
        if self.ljfunctional in ('WDA', 'MMFA'):
            mb = b['mb']
            fexc = fexc + self._f_corr(n['rhobar']) - mb*(n['rhobar'] - self.rhob) + mb*self.w_hat[0]*drho
        if self.ljfunctional in ('MFA', 'MMFA'):
            ub = self.rhob*self.ulj_hat[0]
            fexc = fexc + 0.5*rho*n['uint'] - 0.5*self.rhob*(n['uint'] - ub) + 0.5*self.rhob*self.ulj_hat[0]*drho
        return fexc

    def excess_free_energy(self, rho):
        r"""Excess free energy of a density profile, differentiable with ``torch.autograd``.

        Parameters
        ----------
        rho : torch.Tensor
            Density on the whole grid.

        Returns
        -------
        torch.Tensor
            :math:`\beta F_{exc}[\rho]` summed over the grid with the volume element :math:`4\pi r^2\Delta r`. Its gradient
            divided by the volume element is :math:`-c_1`; a constant offset from the bulk in the padding does not affect it.
        """
        n = self._weighted_densities(rho)
        return self.beta*torch.sum(self.W*self._free_energy_density(rho, n))

    def _c1(self, rho, n):
        "One-body direct correlation function c1 = -beta dF_exc/drho, assembled in Fourier space"
        phi, S2, S3, V = self._phi_hs(n['n3'], n['n2'], n['n2r'], derivatives=True)
        b = self._bulk_terms()
        S2b, S3b = b['S2b'], b['S3b']
        # the scalar and vector contributions are added in Fourier space, so a single inverse transform is needed
        c1hs = -(S2b*self.w2_hat[0] + S3b*self.w3_hat[0]) \
               - self.ift(self.ft(S2 - S2b)*self.w2_hat + self.ft(S3 - S3b)*self.w3_hat + self.k*self.ft_j1(V)*self.w3_hat)
        c1att = torch.zeros_like(rho)
        if self.ljfunctional in ('WDA', 'MMFA'):
            m = self._mu_corr(n['rhobar'])
            mb = b['mb']
            c1att = c1att - self.beta*(mb*self.w_hat[0] + self.ift(self.ft(m - mb)*self.w_hat))
        if self.ljfunctional in ('MFA', 'MMFA'):
            c1att = c1att - self.beta*n['uint']
        return c1hs, c1att, phi

    # ------------------------------------------------------------------ system update and optimizer interface
    def update_system(self):
        """Recompute the weighted densities, ``c1`` and the excess number of particles ``Nexc`` from the current density.

        The free energy ``Fexc``, the excess grand potential ``Omega`` and the grand-potential density ``omega`` are
        computed from the current fields when first accessed after an update.
        """
        with torch.no_grad():
            n = self._weighted_densities(self.rho)
            self.n3, self.n2, self.n2r = n['n3'], n['n2'], n['n2r']
            self.rhobar = n.get('rhobar')
            self.uint = n.get('uint')
            self.c1hs, self.c1att, _ = self._c1(self.rho, n)
            self.c1 = self.c1hs + self.c1att
            self.Nexc = torch.sum(self.W*(self.rho - self.rhob))
        # the energies are not needed by the optimizers: computed on first access after an update
        self._n = n
        self._energies = None

    def _energy(self, name):
        if getattr(self, '_energies', None) is None:
            with torch.no_grad():
                fexc = self._free_energy_density(self.rho, self._n)
                fid = self.kT*self.rho*(torch.log(self.rho) - 1.0)
                # grand potential density and excess grand potential Omega + p V (zero for the bulk fluid)
                omega = fid + fexc + (self.Vext - self.mu)*self.rho
                self._energies = dict(omega=omega, Omega=torch.sum(self.W*(omega + self.pb)), Fexc=torch.sum(self.W*fexc))
        return self._energies[name]

    @property
    def omega(self):
        """Grand-potential density on the grid (computed on first access after an update)."""
        return self._energy('omega')

    @property
    def Omega(self):
        """Excess grand potential :math:`\\Omega + pV`, zero for the uniform fluid (computed on first access after an
        update)."""
        return self._energy('Omega')

    @property
    def Fexc(self):
        """Excess Helmholtz free energy (computed on first access after an update)."""
        return self._energy('Fexc')

    def compute_force(self):
        """Residual of the Euler-Lagrange equation, used by the optimizers.

        Returns
        -------
        torch.Tensor
            ``-(ln rho - c1 - mu/kT + Vext/kT)`` on the allowed points, zero elsewhere (including the padding).
        """
        F = -(self.lnrho - self.c1 - self.beta*self.mu + self.beta*self.Vext)
        return torch.where(self.allowed, F, torch.zeros_like(F))

    def apply_update(self):
        # only the allowed points are free; the padding keeps the bulk density
        """Update the density from the state ``ln rho`` set by the optimizer, keep the bulk density in the padding, and
        recompute the system.
        """
        self.state[~self.domain] = float(np.log(self.rhob))
        self.lnrho = self.state.clone()
        self.rho = torch.clamp(torch.exp(self.lnrho), min=1e-16)
        self.update_system()

    def compute_energy(self):
        r"""Energy minimized by the optimizers.

        Returns
        -------
        torch.Tensor
            Excess grand potential :math:`\Omega + pV`.
        """
        return self.Omega

    # ------------------------------------------------------------------ output
    @property
    def r_domain(self):
        """numpy.ndarray: Radial grid points of the domain (length ``Nr``)."""
        return self.r[:self.Nr].cpu().numpy()

    @property
    def rho_domain(self):
        """numpy.ndarray: Density on the domain points (length ``Nr``)."""
        return self.rho[:self.Nr].cpu().numpy()
