r"""Common base of the 3D and the radial solvers.

:class:`DFTBase` holds what does not depend on the geometry: the choice of the functional, equation of state and
attractive kernel, the parameters of the fluid, the hard-sphere diameter, the bulk properties and the order of the
calls ``set_fluid_properties -> set_temperature -> set_bulk_density``. :class:`pydftlj.dft.DFT` (3D periodic grids) and
:class:`pydftlj.radial.RadialDFT` (spherical symmetry) derive from it and implement the grid, the convolutions and the
interface used by the optimizers, so that both solvers share the same functional by construction.
"""

from numpy import pi, log
import torch

from .eos import HSEOS, BHdiameter, PeTSdiameter, lj_equation_of_state
from .aux import parse_functional, EOS_MODELS, KERNELS


def resolve_device(device):
    """Torch device of a solver.

    Parameters
    ----------
    device : str, torch.device or None
        ``None`` picks CUDA when available. A CUDA device falls back to the CPU, with a warning, when CUDA is not available.

    Returns
    -------
    torch.device
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    elif str(device).startswith('cuda') and not torch.cuda.is_available():
        print(f"Device '{device}' requested but CUDA is not available: using CPU.")
        device = 'cpu'
    return torch.device(device)


class DFTBase():
    r"""Base class of the classical DFT solvers of Lennard-Jones fluids.

    It is not used directly: the subclasses implement ``_create_system`` (weights and fields at the current temperature)
    and may override ``_report_fluid_properties`` and ``_report_bulk_properties`` (what is printed with ``verbose=True``).

    Parameters
    ----------
    functional : str
        Hard-sphere functional (``'RF'``, ``'WBI'``, ``'WBII'``, ``'aRF'``, ``'aWBI'``, ``'aWBII'``), optionally followed by
        ``'+MFA'``, ``'+WDA'`` or ``'+MMFA'`` for the attractive part of the LJ potential.
    device : str, torch.device or None
        Torch device (see :func:`resolve_device`).
    verbose : bool
        Print the setup.
    kernel : {'quadrature', 'yukawa'}
        Fourier transform of the attractive potential used by ``MMFA``. ``MFA`` always uses the two-Yukawa map with the WCA
        split.
    eos : {'JZG', 'JZG-Johnson', 'JZG-BH', 'PeTS'}
        Bulk equation of state of the ``WDA`` and ``MMFA`` functionals (see :func:`pydftlj.eos.lj_equation_of_state`).
    psi : float or None
        Radius of the ``WDA`` weight in units of the hard-sphere diameter (default 1.3862, or 1.21 with ``eos='PeTS'``).

    Raises
    ------
    ValueError
        For an unknown functional, kernel or equation of state.
    """

    def __init__(self, functional, device, verbose, kernel, eos, psi):
        self.device = resolve_device(device)

        self.functional = functional
        self.fmtfunctional, self.ljfunctional = parse_functional(functional)

        # bulk equation of state of the WDA and MMFA functionals
        if eos not in EOS_MODELS:
            raise ValueError(f"Unknown eos '{eos}'. Available: {', '.join(EOS_MODELS)}")
        self.eos = eos
        if self.ljfunctional == 'WDA':
            # radius of the weight function in units of d: 1.3862 (Sauer & Gross) or 1.21 (Heier et al., PeTS)
            self.psi = psi if psi is not None else (1.21 if self.eos == 'PeTS' else 1.3862)

        # Fourier transform of the attractive potential
        if kernel not in KERNELS:
            raise ValueError(f"Unknown kernel '{kernel}'. Available kernels: {', '.join(KERNELS)}")
        self.kernel = kernel   # as requested by the user
        self.rtail = 10.0      # in units of sigma: beyond it the full LJ potential is transformed analytically (quadrature kernel)
        if self.ljfunctional == 'MFA':
            self.uatt_kernel = 'yukawa'   # the WCA split only exists in the two-Yukawa map
        elif self.ljfunctional == 'MMFA':
            self.uatt_kernel = self.kernel
        else:
            self.uatt_kernel = None       # no mean-field term

        self.verbose = verbose

    # Print only when verbose=True (warnings use print directly and are always shown)
    def _log(self, *args, **kwargs):
        if self.verbose:
            print(*args, **kwargs)

    # ------------------------------------------------------------------ fluid
    def set_fluid_properties(self, sigma=1.0, epsilon=1.0, mass=1.0, cut_off=None, shift_cutoff=False, D=1.0):
        """Set the parameters of the fluid.

        Parameters
        ----------
        sigma : float, default 1.0
            LJ diameter.
        epsilon : float, default 1.0
            LJ well depth.
        mass : float, default 1.0
            Molecular mass (used for the de Broglie wavelength in the adsorption isotherms of the 3D solver).
        cut_off : float or None, default None
            Cut-off radius of the LJ potential, an absolute length (not a multiple of ``sigma``); ``None`` uses the full
            potential.
        shift_cutoff : bool, default False
            Shift the potential to zero at the cut-off.
        D : float, default 1.0
            Diffusion coefficient (not used by the equilibrium solvers).
        """
        self.sigma = sigma
        self.epsilon = epsilon
        self.mff = mass
        self.rcut = cut_off
        self.shift_cutoff = shift_cutoff
        self.D = D
        self._report_fluid_properties()

    def _report_fluid_properties(self):
        self._log(f"sigma = {self.sigma}, epsilon = {self.epsilon}, cut-off = {self.rcut}" + (" (shifted)" if self.shift_cutoff else ""))

    # ------------------------------------------------------------------ temperature
    def hard_sphere_diameter(self, kT):
        """Hard-sphere diameter of the functional at a temperature.

        The Barker-Henderson diameter for the LJ functionals (the PeTS diameter with ``eos='PeTS'`` and ``WDA`` or ``MMFA``)
        and ``sigma`` for pure hard spheres.

        Parameters
        ----------
        kT : float
            Temperature in energy units.

        Returns
        -------
        float
        """
        if self.ljfunctional is None:
            return self.sigma
        if self.eos == 'PeTS' and self.ljfunctional in ('WDA', 'MMFA'):
            return PeTSdiameter(kT, sigma=self.sigma, epsilon=self.epsilon)
        return BHdiameter(kT, sigma=self.sigma, epsilon=self.epsilon)

    def set_temperature(self, kT=1.0):
        """Set the temperature and build the weight functions and fields.

        The hard-sphere diameter is given by :meth:`hard_sphere_diameter`. The region where the fluid is allowed,
        ``Vext/kT < 36.8``, is defined here, so the external potential must be set before.

        If the bulk density was already set (:meth:`set_bulk_density`), the bulk properties (``mu``, ``f``, ``pb``) are
        recomputed at the new temperature, so that a change of temperature never leaves the chemical potential of the old
        one. In the canonical ensemble of the 3D solver ``mu`` is then replaced, as always, by the Lagrange multiplier at
        the next update.

        Parameters
        ----------
        kT : float, default 1.0
            Temperature in energy units.
        """
        self.kT = kT
        self.beta = 1/self.kT
        self.d = self.hard_sphere_diameter(kT)

        self._create_system()

        # bulk properties at the new temperature (they depend on kT, d and the equation of state)
        if hasattr(self, 'rhob'):
            self.set_bulk_density(self.rhob, verbose=False)
            self._log(f"Bulk properties recomputed at kT = {self.kT}: mu = {self.mu:.8f}, p = {self.pb:.8e}")

    def _create_system(self):
        raise NotImplementedError

    def _create_eos(self):
        "Equations of state of the hard spheres (homogeneous limit of the FMT functional) and of the LJ fluid"
        self.hseos = HSEOS(sigma=self.d, model=self.fmtfunctional)
        self.ljeos = lj_equation_of_state(self.eos, sigma=self.sigma, epsilon=self.epsilon, cutoff=self.rcut,
                                          shift_cutoff=self.shift_cutoff, attractive=self.ljfunctional)

    # ------------------------------------------------------------------ bulk fluid
    def set_bulk_density(self, rhob, verbose=None):
        """Grand canonical ensemble: set the bulk density and compute the bulk properties.

        The chemical potential ``mu``, the free-energy density ``f`` and the pressure ``pb`` of the bulk fluid follow from
        the same functional in its homogeneous limit.

        Parameters
        ----------
        rhob : float
            Bulk density.
        verbose : bool or None, default None
            Print the bulk properties; ``None`` follows the ``verbose`` option of the constructor.
        """
        self.rhob = rhob
        self._calculate_bulk_properties()
        # verbose=None follows self.verbose; pass verbose=False inside loops
        if (self.verbose if verbose is None else verbose):
            self._report_bulk_properties()

    def _report_bulk_properties(self):
        self.get_fluid_density_information()

    def _calculate_bulk_properties(self):
        # ideal gas
        self.fid = self.kT*self.rhob*(log(self.rhob)-1.0)
        self.muid = self.kT*log(self.rhob)

        # bulk properties are always evaluated in double precision
        rhob = torch.tensor(self.rhob, dtype=torch.float64)

        # hard spheres
        self.fhs = self.kT*self.hseos.betaf(rhob).item()
        self.muhs = self.kT*self.hseos.betamu(rhob).item()

        # attractive part
        if self.ljfunctional in ('WDA', 'MMFA'):
            self.fatt = self.ljeos.fexc(rhob, self.kT).item() - self.fhs
            self.muatt = self.ljeos.muexc(rhob, self.kT).item() - self.muhs
        elif self.ljfunctional == 'MFA':
            amft = float(self.amft.real)
            self.fatt = 0.5*self.rhob**2*amft
            self.muatt = self.rhob*amft
        else:
            self.fatt = 0.0
            self.muatt = 0.0

        self.fexc = self.fhs + self.fatt
        self.muexc = self.muhs + self.muatt

        self.f = self.fid + self.fexc
        self.mu = self.muid + self.muexc
        # bulk pressure from the Gibbs-Duhem relation, p = mu*rho - f
        self.pb = self.mu*self.rhob - self.f

    def get_fluid_density_information(self):
        """Print the bulk properties: density, packing fraction, chemical potential, free-energy density and pressure."""
        print('--- Bulk fluid ---')
        print(f"rho_b         : {self.rhob:.6e}")
        print(f"rho_b sigma^3 : {self.rhob*self.sigma**3:.6f}")
        print(f"packing eta   : {pi*self.rhob*self.d**3/6:.6f}")
        print(f"mu            : {self.mu:.6f}  (id {self.muid:.6f}, hs {self.muhs:.6f}, att {self.muatt:.6f}; ideal part without the de Broglie term)")
        print(f"f             : {self.f:.6e}  (id {self.fid:.6e}, hs {self.fhs:.6e}, att {self.fatt:.6e})")
        print(f"pressure      : {self.pb:.6e}  (p = mu*rho - f; ideal gas value {self.kT*self.rhob:.6e})")
