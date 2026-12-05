"""Classical DFT of Lennard-Jones fluids on three-dimensional periodic grids.

The density profile is discretized on a rectangular grid and all convolutions with the weight functions are products in
Fourier space (``torch.fft``), on the CPU or on a CUDA GPU. Planar geometries (one grid point along y and z) and slit
pores are special cases of the same box.

The class :class:`DFT` implements:

- the hard-sphere functionals of fundamental measure theory: ``RF`` (Rosenfeld), ``WBI`` (White Bear), ``WBII``
  (White Bear mark II) and the antisymmetrized versions ``aRF``, ``aWBI`` and ``aWBII``;
- the attractive part of the LJ interaction, appended with ``+``: ``MFA`` (mean field, WCA split), ``WDA`` (weighted
  density approximation) and ``MMFA`` (modified mean field), e.g. ``functional='WBI+MMFA'``;
- the grand canonical ensemble (:meth:`DFT.set_bulk_density`) and the canonical ensemble
  (:meth:`DFT.set_number_of_particles`).

The equilibrium profile is found by an :class:`pydftlj.optimizer.Optimizer`.
"""

import numpy as np
from numpy import pi, log, round, meshgrid
from .eos import HSEOS, LJEOS, LJcutEOS, PeTSEOS, BHdiameter, PeTSdiameter
from .aux import w3FT, w2FT,phi1func,dphi1dnfunc,phi2func,dphi2dnfunc, phi3func, dphi3dnfunc, fmt_phi_functions, lj3dFT, uattFT_quadrature, lj_potential
from .optimizer import Optimizer
import torch
import pandas as pd

# Author: Elvis do A. Soares
# Github: @elvissoares
# Date: 2023-04-27
# Updated: 2026-12-03

# from CODATA: https://www.codata.org/values
kB = 1.380649e-23 # J/K
hp = 6.62607015e-34 # Planck constant in J.s
NA = 6.02214076e23 # Avogadro number
amu=1.66053906892e-27 # atomic mass unit (u)

" The DFT model for Lennard-Jones fluid on 3d geometries"

" The hard-sphere FMT functionals are implemented and denominated as: "
" functional = RF (Rosenfeld functional) "
"            = WBI (White Bear version I) "
"            = WBII (White Bear version II) "
"            = aRF (Assymetrical Rosenfeld functional) "
"            = aWBI (Assymetrical White Bear version I) "
"            = aWBII (Assymetrical White Bear version II) "

" The LJ functionals are implemented and denominated as: "
" functional = WBI+MFA (WBI + Mean-Field Theory with WCA attractive potential) "
"            = WBI+WDA (WBI + Weighted Density Approximation using MBWR EoS) "
"            = WBI+MMFA (WBI + Modified Mean Field Approximation ) "
"            = WBII+MFT (WBI + Mean-Field approximation with WCA attractive potential) "
"            = WBII+WDA (WBI + Weighted Density Approximation using MBWR EoS) "
"            = WBII+MMFA (WBI + Modified Mean Field Approximation ) "

" The bulk equation of state used by the WDA and MMFA functionals is selected by: "
" eos = JZG (default; Johnson-Zollweg-Gubbins EoS of the full LJ fluid, whatever the cut-off) "
"     = JZG-Johnson (JZG + mean-field correction of Johnson et al. for the cut and shifted potential) "
"     = JZG-BH (JZG + mean-field correction with the shift counted from sigma) "
"     = PeTS (Heier et al. EoS for the LJ fluid truncated and shifted at 2.5 sigma, with its own diameter) "
" With a cut-off, the JZG-Johnson, JZG-BH and PeTS options make the bulk limit of the functional "
" the equation of state of the cut fluid. With eos = JZG only the inhomogeneous part feels the cut-off. "
" psi = radius of the WDA weight in units of d (default 1.3862 with JZG and 1.21 with PeTS). "

" The ensemble is selected after the object is created: "
" set_bulk_density(rhob): grand canonical ensemble (default), the chemical potential is that of the bulk density rhob "
" set_number_of_particles(N): canonical ensemble, the density is minimized at fixed N and the chemical potential "
"     is the Lagrange multiplier of the constraint (Lutsko & Lam, Phys. Rev. E 98, 012604 (2018)). "
"     This is the mode for bubbles and droplets, which are saddle points in the grand canonical ensemble. "

" The Fourier transform of the attractive potential is selected by: "
" kernel = quadrature (radial quadrature of the LJ potential split at sigma; default) "
"        = yukawa (analytical two-Yukawa map of the LJ potential) "
" The MFA functional uses the WCA split and always takes the two-Yukawa map. "

" The Lanczos sigma factor on the weight functions is selected by: "
" lanczos = True (default; damps Gibbs oscillations near walls and solids, with an error of order delta^2) "
"         = False (recommended for free interfaces: planar vapor-liquid interface, bubbles and droplets) "
" The quadrature kernel of the attractive potential never carries the Lanczos factor. "

" The floating-point precision of all fields is selected by: "
" precision = single (float32/complex64; default, half the memory) "
"           = double (float64/complex128; needed for tight tolerances and interfacial properties) "
" Bulk properties (mu, f, p) are always evaluated in double precision. "

class DFT():
    """Classical DFT of a Lennard-Jones fluid on a 3D periodic grid.

    The calls follow a fixed order: the constructor, :meth:`set_gridsize` (or :meth:`set_number_of_gridpoints`),
    :meth:`set_fluid_properties`, :meth:`set_geometry` (or :meth:`set_geometry_from_ase`), :meth:`set_external_potential`
    (optional), :meth:`set_temperature`, :meth:`set_bulk_density` (or :meth:`set_number_of_particles`),
    :meth:`set_initial_condition`, and finally ``Optimizer.create(name, dft).run()``.

    Parameters
    ----------
    functional : str, default 'WBI+MMFA'
        Hard-sphere functional (``'RF'``, ``'WBI'``, ``'WBII'``, ``'aRF'``, ``'aWBI'``, ``'aWBII'``), optionally followed by
        ``'+MFA'``, ``'+WDA'`` or ``'+MMFA'`` for the attractive part of the LJ potential.
    padding : bool, default False
        Add a padding region around the box, of length set by the range of the attractive term.
    device : str or None, default 'cuda'
        Torch device. ``None`` picks CUDA when available; a CUDA device falls back to the CPU, with a warning, when CUDA is
        not available.
    verbose : bool, default True
        Print the setup and the bulk properties.
    kernel : {'quadrature', 'yukawa'}, default 'quadrature'
        Fourier transform of the attractive potential used by ``MMFA``: radial quadrature of the LJ potential split at
        sigma, or the analytical two-Yukawa map. ``MFA`` always uses the two-Yukawa map with the WCA split.
    precision : {'single', 'double'}, default 'single'
        Floating-point precision of all fields. Use ``'double'`` for tight tolerances and interfacial properties. Bulk
        properties are always evaluated in double precision.
    lanczos : bool, default True
        Multiply the weight functions by the Lanczos sigma factor, which damps Gibbs oscillations near walls and solids
        with an error of order ``delta**2``. ``False`` is recommended for free interfaces (vapor-liquid interface, bubbles,
        droplets). The quadrature kernel never carries the Lanczos factor.
    eos : {'JZG', 'JZG-Johnson', 'JZG-BH', 'PeTS'}, default 'JZG'
        Bulk equation of state of the ``WDA`` and ``MMFA`` functionals: Johnson-Zollweg-Gubbins for the full LJ fluid,
        with the mean-field cut-off correction of Johnson et al. (``'JZG-Johnson'``) or with the shift counted from sigma
        (``'JZG-BH'``), or the PeTS equation of state of the LJ fluid truncated and shifted at 2.5 sigma. With a cut-off,
        the corrected options make the bulk limit of the functional the equation of state of the cut fluid.
    psi : float, optional
        Radius of the ``WDA`` weight function in units of the hard-sphere diameter (default 1.3862, or 1.21 with
        ``eos='PeTS'``).

    Attributes
    ----------
    rho : torch.Tensor
        Density profile on the grid (after :meth:`set_temperature`).
    F, Fid, Fexc : torch.Tensor
        Total, ideal-gas and excess Helmholtz free energies. They and the grand potential :attr:`Omega` are properties,
        computed from the current profile on first access after an update.
    Nabs : torch.Tensor
        Number of particles in the box.
    mu, pb : float
        Chemical potential and bulk pressure (after :meth:`set_bulk_density`).
    X, Y, Z : numpy.ndarray
        Coordinates of the grid points (after :meth:`set_geometry`).

    Notes
    -----
    Units are those of ``sigma`` (lengths) and ``epsilon`` (energies, with ``kT`` in the same unit); the examples use
    reduced units, ``sigma = epsilon = 1``.
    """
    def __init__(self,functional='WBI+MMFA',padding=False,device='cuda', verbose=True, kernel='quadrature', precision='single', lanczos=True, eos='JZG', psi=None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        elif str(device).startswith('cuda') and not torch.cuda.is_available():
            print(f"Device '{device}' requested but CUDA is not available: using CPU.")
            device = 'cpu'
        self.device = torch.device(device)

        # Global floating-point precision of grids and fields
        if precision in ('single','float32'):
            self.precision = 'single'
            self.dtype, self.cdtype, self.npdtype = torch.float32, torch.complex64, np.float32
        elif precision in ('double','float64'):
            self.precision = 'double'
            self.dtype, self.cdtype, self.npdtype = torch.float64, torch.complex128, np.float64
        else:
            raise ValueError(f"Unknown precision '{precision}'. Available: single, double")

        # Lanczos sigma factor on the weight functions (FMT, WDA and the two-Yukawa kernel)
        self.lanczos = bool(lanczos)

        self.functional = functional
        self.padding = padding
        if '+' in self.functional:
            self.fmtfunctional, self.ljfunctional = self.functional.split('+')
        else:
            self.fmtfunctional = self.functional
            self.ljfunctional = None

        # Bulk equation of state of the WDA and MMFA functionals
        if eos not in ('JZG','JZG-Johnson','JZG-BH','PeTS'):
            raise ValueError(f"Unknown eos '{eos}'. Available: JZG, JZG-Johnson, JZG-BH, PeTS")
        self.eos = eos
        if self.ljfunctional == 'WDA':
            # radius of the weight function in units of d: 1.3862 (Sauer & Gross) or 1.21 (Heier et al., PeTS)
            self.psi = psi if psi is not None else (1.21 if self.eos == 'PeTS' else 1.3862)

        # Fourier transform of the attractive potential
        if kernel not in ('quadrature','yukawa'):
            raise ValueError(f"Unknown kernel '{kernel}'. Available kernels: quadrature, yukawa")
        self.kernel = kernel   # as requested by the user
        self.rtail = 10.0      # in units of sigma: beyond it the full LJ potential is transformed analytically (quadrature kernel)
        if self.ljfunctional == 'MFA':
            self.uatt_kernel = 'yukawa'   # WCA split only exists in the two-Yukawa map
        elif self.ljfunctional == 'MMFA':
            self.uatt_kernel = self.kernel
        else:
            self.uatt_kernel = None       # no mean-field term
            
        # ensemble: grand canonical by default; see set_number_of_particles
        self.fixedN = False
        self.Ntarget = None

        self.verbose = verbose
        if self.verbose:
            self._print_header()

    # Print only when verbose=True (warnings use print directly and are always shown)
    def _log(self, *args, **kwargs):
        if self.verbose:
            print(*args, **kwargs)

    def _print_header(self):
        fmt_names = {'RF': 'Rosenfeld', 'WBI': 'White Bear I', 'WBII': 'White Bear II',
                    'aRF': 'antisymmetrized Rosenfeld', 'aWBI': 'antisymmetrized White Bear I',
                    'aWBII': 'antisymmetrized White Bear II'}
        lj_names = {'MFA': 'Mean-Field Approximation (WCA split)',
                    'WDA': 'Weighted Density Approximation (MBWR EoS)',
                    'MMFA': 'Modified Mean-Field Approximation (BH split + WDA correlation)'}

        print('============== PyDFTlj: cDFT for LJ fluids in 3D ==============')
        print(f"Functional    : {self.functional}")
        print(f"  Hard-sphere : {self.fmtfunctional} ({fmt_names.get(self.fmtfunctional, 'unknown')})")
        lj_names['WDA'] = 'Weighted Density Approximation'
        eos_names = {'JZG': 'Johnson-Zollweg-Gubbins (full LJ)',
                     'JZG-Johnson': 'Johnson-Zollweg-Gubbins + cut-off correction of Johnson et al.',
                     'JZG-BH': 'Johnson-Zollweg-Gubbins + cut-off correction with shift from sigma',
                     'PeTS': 'PeTS (LJ truncated and shifted at 2.5 sigma)'}
        if self.ljfunctional is not None:
            print(f"  Attractive  : {self.ljfunctional} ({lj_names.get(self.ljfunctional, 'unknown')})")
            if self.ljfunctional in ('WDA','MMFA'):
                print(f"  Bulk EoS    : {self.eos} ({eos_names[self.eos]})")
            if self.ljfunctional == 'WDA':
                print(f"  psi (WDA)   : {self.psi}")
            if self.uatt_kernel == 'quadrature':
                print("  u_att kernel: quadrature (radial Gauss-Legendre transform of the LJ potential, BH split)")
            elif self.uatt_kernel == 'yukawa':
                note = " [MFA always uses it: WCA split]" if (self.ljfunctional == 'MFA' and self.kernel != 'yukawa') else ""
                print("  u_att kernel: yukawa (two-Yukawa map of the LJ potential)" + note)
        else:
            print("  Attractive  : none (pure hard spheres)")
        print(f"Padding       : {self.padding}")
        print("Lanczos factor: " + ("on (weight functions smoothed; error of order delta^2)" if self.lanczos else "off (recommended for free interfaces)"))
        print(f"Device        : {self.device}", end='')
        if self.device.type == 'cuda':
            idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
            mem = torch.cuda.get_device_properties(idx).total_memory/1024**3
            print(f" ({torch.cuda.get_device_name(idx)}, {mem:.1f} GB)")
        else:
            print(f" ({torch.get_num_threads()} threads)")
        print(f"Precision     : {self.precision} ({str(self.dtype).replace('torch.','')} / {str(self.cdtype).replace('torch.','')})")
        print(f"PyTorch       : {torch.__version__}")
        print("Units         : lengths in the unit used for sigma, energies in the unit used for epsilon (kT in the same unit)")
        print('================================================================')

    # Method to Set the Number of GridPoints
    def set_number_of_gridpoints(self,number_gridpoints=None):
        """Set the number of grid points; the spacing follows from the box lengths.

        Parameters
        ----------
        number_gridpoints : int or sequence of int
            Number of points along each direction.
        """
        self.number_gridpoints = number_gridpoints
        self.Ngrid = np.zeros(3,dtype=int)
        self.Ngrid[:] = self.number_gridpoints
    
    # Method to Set the Gridsize
    def set_gridsize(self,gridsize=None):
        """Set the grid spacing.

        Parameters
        ----------
        gridsize : float
            Spacing ``delta`` along all three directions.
        """
        self.gridsize = gridsize
        self.delta = np.zeros(3,dtype=self.npdtype)
        self.delta[:] = self.gridsize

    # Method to Set the Fluid Properties by user
    def set_fluid_properties(self,sigma=1.0,epsilon=1.0,mass=1.0,cut_off=None,shift_cutoff=False,D = 1.0):
        """Set the parameters of the fluid.

        Parameters
        ----------
        sigma : float, default 1.0
            LJ diameter.
        epsilon : float, default 1.0
            LJ well depth.
        mass : float, default 1.0
            Molecular mass (used for the de Broglie wavelength in the adsorption isotherms).
        cut_off : float or None, default None
            Cut-off radius of the LJ potential; ``None`` uses the full potential.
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

        self._log('--- Fluid properties ---')
        self._log(f"sigma         : {self.sigma}")
        self._log(f"epsilon       : {self.epsilon}")
        self._log(f"mass          : {self.mff}")
        if self.rcut is None:
            self._log("cut-off       : none (full Lennard-Jones range)")
        else:
            self._log(f"cut-off       : {self.rcut}" + (" (truncated and shifted)" if self.shift_cutoff else " (truncated, not shifted)"))
        if self.ljfunctional is None:
            self._log("Note          : pure hard-sphere functional, epsilon and cut-off are not used by the fluid-fluid term")
    
    
    # Method to Set the Box of Geometry by user
    def set_geometry(self,lengths=1.0,angles=(90,90,90),xmin=None, xmax = None, ymin = None, ymax=None,zmin=None,zmax=None):

        """Define the box and the grid.

        Parameters
        ----------
        lengths : float or sequence of float, default 1.0
            A scalar gives a planar geometry: length ``lengths`` along x and one grid point along y and z. A pair
            ``(Lx, Ly)`` gives one grid point along z, and ``(Lx, Ly, Lz)`` a 3D box.
        angles : sequence of float, default (90, 90, 90)
            Cell angles; only orthogonal cells are supported.
        xmin, xmax, ymin, ymax, zmin, zmax : float, optional
            Limits of the box along each direction (default: ``0`` and the length).

        Raises
        ------
        ValueError
            If neither :meth:`set_gridsize` nor :meth:`set_number_of_gridpoints` was called before.
        """
        self.angles = np.array(angles,dtype=self.npdtype)

        # grid spacing from the number of gridpoints when set_gridsize was not called
        if not hasattr(self, 'delta'):
            if not hasattr(self, 'Ngrid'):
                raise ValueError("Call set_gridsize or set_number_of_gridpoints before set_geometry.")
            L = np.atleast_1d(np.array(lengths, dtype=float))
            self.delta = np.zeros(3,dtype=self.npdtype)
            self.delta[:L.size] = L/np.array(self.Ngrid, dtype=float)[:L.size]
            self.delta[L.size:] = self.delta[0]   # directions without extension: one gridpoint

        # test if box_dimensions is a tuple or list or float
        if isinstance(lengths, (tuple, list)):
            if len(lengths) == 2:
                self.Lbox = np.array([lengths[0],lengths[1],self.delta[2]],dtype=self.npdtype)
            else:
                self.Lbox = np.array(lengths,dtype=self.npdtype)
        else:
            self.Lbox = np.array([lengths,self.delta[1],self.delta[2]],dtype=self.npdtype)

        if xmin is None: self.xmin = 0.0
        else: self.xmin = xmin
        if xmax is None: self.xmax = self.Lbox[0]
        else: self.xmax = xmax
        if ymin is None: self.ymin = 0.0
        else: self.ymin = ymin
        if ymax is None: self.ymax = self.Lbox[1]
        else: self.ymax = ymax
        if zmin is None: self.zmin = 0.0
        else: self.zmin = zmin
        if zmax is None: self.zmax = self.Lbox[2]
        else: self.zmax = zmax
        self._from_ase = False
        self.Volbox = self.Lbox[0]*self.Lbox[1]*self.Lbox[2]

        self._define_geometry()

    def set_geometry_from_ase(self, atoms,xmin=None, xmax = None, ymin = None, ymax=None,zmin=None,zmax=None):
        """Define the box and the grid from the unit cell of a crystal structure.

        Parameters
        ----------
        atoms : ase.Atoms
            Structure of the solid; its cell must be orthogonal. The atoms are also used by
            :meth:`calculate_external_potential_lj`.
        xmin, xmax, ymin, ymax, zmin, zmax : float, optional
            Limits of the box along each direction (default: the unit cell).

        Raises
        ------
        ValueError
            If the cell is not orthogonal, or if the grid was not set before.
        """
        self.solid_structure = atoms
        # Method to Set the Box of Geometry from ASE atoms object
        self.Lbox = atoms.cell.lengths()
        self.angles  = atoms.cell.angles()
        # test if cell angles are all 90 degrees (orthogonal)
        if not all(np.isclose(self.angles, [90, 90, 90])):
            raise ValueError("Non-orthogonal cell angles are not supported.")

        self.Volbox = atoms.get_volume()
        self.mss = atoms.get_masses().sum() # in atomic mass units (u)
        self.rhos = self.mss/self.Volbox # in u/A^3
        if xmin is None: self.xmin = 0.0
        else: self.xmin = xmin
        if xmax is None: self.xmax = self.Lbox[0]
        else: self.xmax = xmax
        if ymin is None: self.ymin = 0.0
        else: self.ymin = ymin
        if ymax is None: self.ymax = self.Lbox[1]
        else: self.ymax = ymax
        if zmin is None: self.zmin = 0.0
        else: self.zmin = zmin
        if zmax is None: self.zmax = self.Lbox[2]
        else: self.zmax = zmax
        self._from_ase = True

        # grid spacing from the number of gridpoints when set_gridsize was not called
        if not hasattr(self, 'delta'):
            if not hasattr(self, 'Ngrid'):
                raise ValueError("Call set_gridsize or set_number_of_gridpoints before set_geometry_from_ase.")
            self.delta = np.zeros(3,dtype=self.npdtype)
            self.delta[:] = np.array(self.Lbox, dtype=float)/np.array(self.Ngrid, dtype=float)
        
        self._log('--- Geometry from ASE atoms object ---')
        self._log(f"Formula       : {atoms.get_chemical_formula()} ({len(atoms)} atoms)")
        self._log(f"Cell lengths  : Lx={self.Lbox[0]:.2f}, Ly={self.Lbox[1]:.2f}, Lz={self.Lbox[2]:.2f}")
        self._log(f"Cell angles   : {self.angles[0]:.2f}, {self.angles[1]:.2f}, {self.angles[2]:.2f}")
        self._log(f"Cell volume   : {self.Volbox:.2f}")
        self._log(f"Solid mass    : {self.mss:.2f} u")
        self._log(f"Solid density : {self.rhos:.4f} u/volume")

        self._define_geometry()

    def _define_geometry(self):
        self.padding_length = np.zeros(3,dtype=self.npdtype)
        # If padding is necessary
        if self.padding: 
            if self.ljfunctional == 'MMFA': self.padding_length[:] = 2*(self.rcut if self.rcut is not None else self.rtail*self.sigma)
            elif self.ljfunctional == 'WDA': self.padding_length[:] = 2*self.psi*self.sigma
            else: self.padding_length[:] = self.sigma

        self.Lgrid = (self.xmax-self.xmin + self.padding_length[0],self.ymax-self.ymin+ self.padding_length[1],self.zmax-self.zmin+ self.padding_length[2])

        # number of points from the rounded ratio: np.arange with a float step may return one point more or less
        nx = max(1, int(round(float(self.xmax-self.xmin)/float(self.delta[0]))))
        ny = max(1, int(round(float(self.ymax-self.ymin)/float(self.delta[1]))))
        nz = max(1, int(round(float(self.zmax-self.zmin)/float(self.delta[2]))))
        self.x = self.xmin + float(self.delta[0])*np.arange(nx) - 0.5*self.padding_length[0]
        self.y = self.ymin + float(self.delta[1])*np.arange(ny) - 0.5*self.padding_length[1]
        self.z = self.zmin + float(self.delta[2])*np.arange(nz) - 0.5*self.padding_length[2]

        self.X,self.Y,self.Z = meshgrid(self.x,self.y,self.z,indexing ='ij')
        self.dV = self.delta[0]*self.delta[1]*self.delta[2]

        self.Vol = self.Lgrid[0]*self.Lgrid[1]*self.Lgrid[2]
        self.Ngrid = (self.x.size,self.y.size,self.z.size) # re-define the number of gridpoints
        
        # Define the Geometry 
        # The fields are real, so the transforms are real-to-complex (rfftn): the last axis keeps Ngrid[2]//2 + 1
        # wavenumbers, which halves the cost and the memory of the transforms and of the arrays in Fourier space.
        kx = torch.fft.fftfreq(self.Ngrid[0], d=float(self.delta[0]), dtype=self.dtype)*2*pi
        ky = torch.fft.fftfreq(self.Ngrid[1], d=float(self.delta[1]), dtype=self.dtype)*2*pi
        kz = torch.fft.rfftfreq(self.Ngrid[2], d=float(self.delta[2]), dtype=self.dtype)*2*pi
        self.kcut = pi*torch.tensor(1.0/self.delta, dtype=self.dtype, device=self.device) # Nyquist wavenumber

        self.Kx,self.Ky,self.Kz = torch.meshgrid(kx,ky,kz,indexing ='ij')
        self.K = torch.stack((self.Kx,self.Ky,self.Kz)).to(self.device)
        self.Knorm = torch.sqrt(self.Kx**2 + self.Ky**2 + self.Kz**2).to(self.device)
        del kx, ky, kz

        # Wavevector of the vector weights: the component along an axis with an even number of points is set to zero
        # on its Nyquist plane. There K_i*w3 is odd under k -> -k but the plane is mapped onto itself, so the
        # contribution is not Hermitian; the real part of the full complex inverse transform (used before) dropped it,
        # and the real inverse transform needs a Hermitian spectrum.
        self.Kvec = self.K.clone()
        for axis, n in enumerate(self.Ngrid):
            if n % 2 == 0 and n > 1:
                index = [slice(None)]*3
                index[axis] = n//2
                self.Kvec[(axis,) + tuple(index)] = 0.0

        shape = tuple(int(n) for n in self.Ngrid)
        self.fft = lambda x: torch.fft.rfftn(x, dim=(0,1,2))
        self.ifft = lambda x: torch.fft.irfftn(x, s=shape, dim=(0,1,2))
        self.fftv = lambda x: torch.fft.rfftn(x,dim=(1,2,3))
        self.ifftv = lambda x: torch.fft.irfftn(x, s=shape, dim=(1,2,3))

        if self.lanczos:
            self.sigmaLancsoz = torch.sinc(self.K[0]/self.kcut[0])*torch.sinc(self.K[1]/self.kcut[1])*torch.sinc(self.K[2]/self.kcut[2])
        else:
            self.sigmaLancsoz = torch.ones_like(self.Knorm)

        #defining the tensor to external potential 
        self.Vext_raw = torch.zeros(tuple(self.Ngrid),dtype=self.dtype, device=self.device)
        self.Vext = torch.zeros_like(self.Vext_raw, device=self.device)

        npoints = int(self.Ngrid[0])*int(self.Ngrid[1])*int(self.Ngrid[2])
        self._log('--- Grid ---')
        if self.padding:
            self._log(f"Padding length: {self.padding_length}")
        self._log(f"Lgrid         : ({self.Lgrid[0]:.4f}, {self.Lgrid[1]:.4f}, {self.Lgrid[2]:.4f})")
        self._log(f"X-axis        : [{self.xmin}, {self.xmax}]")
        self._log(f"Y-axis        : [{self.ymin}, {self.ymax}]")
        self._log(f"Z-axis        : [{self.zmin}, {self.zmax}]")
        self._log(f"Gridpoints    : {tuple(int(n) for n in self.Ngrid)} = {npoints:.3e} points")
        self._log(f"delta         : ({self.delta[0]:.4f}, {self.delta[1]:.4f}, {self.delta[2]:.4f})")
        self._log(f"Volume        : {self.Vol:.4f}")
        self._log(f"k Nyquist     : ({float(self.kcut[0]):.3f}, {float(self.kcut[1]):.3f}, {float(self.kcut[2]):.3f})" + ("  [Lanczos factor vanishes here]" if self.lanczos else ""))
        self._log(f"Memory        : {npoints*self.Vext_raw.element_size()/1024**2:.1f} MB per real field, {2*npoints*self.Vext_raw.element_size()/1024**2:.1f} MB per complex field ({self.precision} precision)")
        if hasattr(self, 'sigma'):
            self._log(f"Resolution    : {self.sigma/float(max(self.delta)):.1f} gridpoints per sigma (coarsest direction)")
        extents = (self.xmax-self.xmin, self.ymax-self.ymin, self.zmax-self.zmin)
        for name, L, d, n in zip('xyz', extents, self.delta, self.Ngrid):
            if abs(n*d - L) > 1e-3*d:
                print(f"Warning: {name}-axis has {n} points x delta = {n*d:.5f}, different from the axis length {L:.5f}.")

    def _create_system(self):

        # external potential
        if self._from_ase:
            # calculationg the helium fraction in the pore volume
            self.Vpore = np.exp(-self.beta*self.Vext_helium).sum()*self.dV
            self.helium_fraction = self.Vpore/self.Volbox
            self._log(f"Pore volume (He pycnometry): {self.Vpore:.3f}")
            self._log(f"Helium void fraction       : {self.helium_fraction:.4f}")

        # defining the allowed regions
        self._update_allowed()

        #  Defining the Equation of States
        self.hseos = HSEOS(sigma=self.d,model=self.fmtfunctional)
        if self.eos == 'PeTS':
            self.ljeos = PeTSEOS(sigma=self.sigma,epsilon=self.epsilon)
            if self.ljfunctional in ('WDA','MMFA') and (self.rcut is None or not self.shift_cutoff or abs(self.rcut/self.sigma-2.5) > 1e-8):
                print("Warning: the PeTS EoS describes the LJ fluid truncated and shifted at 2.5 sigma; set cut_off=2.5*sigma and shift_cutoff=True.")
        elif self.eos in ('JZG-Johnson','JZG-BH') and self.rcut is not None:
            self.ljeos = LJcutEOS(sigma=self.sigma,epsilon=self.epsilon,cutoff=self.rcut,shift_cutoff=self.shift_cutoff,correction=self.eos.split('-')[1])
        else:
            self.ljeos = LJEOS(sigma=self.sigma,epsilon=self.epsilon)
            if self.eos in ('JZG-Johnson','JZG-BH') and self.ljfunctional in ('WDA','MMFA'):
                print(f"Warning: eos='{self.eos}' requested without a cut-off; using the full LJ equation of state.")

        # creating arrays
        self.rho = torch.zeros(tuple(self.Ngrid),dtype=self.dtype, device=self.device)
        self.lnrho = torch.zeros_like(self.rho, device=self.device)

        # margin below 1 scaled with the machine epsilon of the chosen precision (1.0-1e-16 is exactly 1.0 in float32)
        self.eps = 100*torch.finfo(self.rho.dtype).eps

        self.rho_hat = torch.zeros(tuple(self.Knorm.shape),dtype=self.cdtype, device=self.device)

        self.rhobar = torch.zeros_like(self.rho, device=self.device)
        self.mu_hat = torch.empty_like(self.rho_hat, device=self.device)
        
        self.c1 = torch.zeros_like(self.rho, device=self.device)
        self.c1_hat = torch.empty_like(self.rho_hat, device=self.device)
        self.c1hs = torch.zeros_like(self.rho, device=self.device)
        self.c1att = torch.zeros_like(self.rho, device=self.device)

        self.n0 = torch.empty_like(self.rho, device=self.device)
        self.n1 = torch.empty_like(self.rho, device=self.device)
        self.n3 = torch.empty_like(self.rho, device=self.device)
        self.n2 = torch.empty_like(self.rho, device=self.device)
        self.n2vec = torch.empty((3,)+tuple(self.Ngrid),dtype=self.dtype, device=self.device)
        self.n1vec = torch.empty_like(self.n2vec, device=self.device)

        # Defining the weight functions
        self.w3_hat = w3FT(self.Knorm,sigma=self.d)*self.sigmaLancsoz
        self.w2_hat = w2FT(self.Knorm,sigma=self.d)*self.sigmaLancsoz
        self.w2vec_hat = self.Kvec*(-1.0j*self.w3_hat)

        if self.ljfunctional == 'MFA':
            self.ulj_hat = lj3dFT(self.Knorm,self.sigma,self.epsilon,cutoff=self.rcut,shift_cutoff=self.shift_cutoff,model='WCA')*self.sigmaLancsoz # to avoid Gibbs phenomenum
            self.amft = self.ulj_hat[0,0,0]
            self.uint = torch.zeros_like(self.rho)
        elif self.ljfunctional == 'WDA':
            self.w_hat = w3FT(self.Knorm,sigma=2*self.psi*self.d)*self.sigmaLancsoz/(pi*(2*self.psi*self.d)**3/6)
        elif self.ljfunctional == 'MMFA':
            if self.uatt_kernel == 'quadrature':
                # exact k=0 value and no Lanczos factor; the kernel does not depend on temperature,
                # so it is computed once and reused while fluid, grid and precision are unchanged
                key = (self.sigma, self.epsilon, self.rcut, self.shift_cutoff, self.rtail,
                       tuple(int(n) for n in self.Ngrid), tuple(float(d) for d in self.delta), self.precision, str(self.device))
                if getattr(self, '_ulj_hat_key', None) != key:
                    self._ulj_hat_cache = uattFT_quadrature(self.Knorm,self.sigma,self.epsilon,cutoff=self.rcut,shift_cutoff=self.shift_cutoff,rtail=self.rtail)
                    self._ulj_hat_key = key
                self.ulj_hat = self._ulj_hat_cache
            else:
                self.ulj_hat = lj3dFT(self.Knorm,self.sigma,self.epsilon,cutoff=self.rcut,shift_cutoff=self.shift_cutoff,model='BH')*self.sigmaLancsoz # to avoid Gibbs phenomenum
            # the correlation term subtracts amft*rhobar^2/2 with amft = u_att(k=0) of the kernel in use,
            # so the bulk limit of the functional is exactly the equation of state in self.ljeos
            self.amft = self.ulj_hat[0,0,0]
            self.uint = torch.zeros_like(self.rho)
            self.w_hat = w3FT(self.Knorm,sigma=2*self.d)*self.sigmaLancsoz/(pi*(2*self.d)**3/6)

        self._print_system_information()

    def _print_system_information(self):
        if not self.verbose: return
        nallowed = int(self.allowed.sum())
        ntotal = self.allowed.numel()
        print('--- System at this temperature ---')
        print(f"kT            : {self.kT}")
        if self.ljfunctional is not None:
            print(f"kT/epsilon    : {self.kT/self.epsilon:.4f}")
            print(f"HS diameter d : {self.d:.6f} ({'PeTS' if self.eos == 'PeTS' else 'Barker-Henderson'}; d/sigma = {self.d/self.sigma:.6f})")
        else:
            print(f"HS diameter d : {self.d} (= sigma)")
        print(f"Resolution    : {self.d/float(max(self.delta)):.1f} gridpoints per HS diameter (coarsest direction)")
        print(f"HS bulk EoS   : {self.fmtfunctional}")
        if self.ljfunctional in ('WDA','MMFA'):
            if self.eos == 'PeTS':
                print("LJ bulk EoS   : PeTS (Heier et al., 2018)")
            elif isinstance(self.ljeos, LJcutEOS):
                print(f"LJ bulk EoS   : {self.ljeos.model} (Johnson, Zollweg & Gubbins form) + {self.ljeos.delta:.5f}*rho^2 ({self.ljeos.correction} cut-off correction)")
            else:
                print(f"LJ bulk EoS   : {self.ljeos.model} (Johnson, Zollweg & Gubbins form), full LJ")
                if self.rcut is not None:
                    print("Note          : the cut-off acts only on the inhomogeneous part; the bulk limit is the full LJ fluid")
        if self.ljfunctional in ('MFA','MMFA'):
            split = 'WCA (r0 = 2^(1/6) sigma)' if self.ljfunctional == 'MFA' else 'BH (r0 = sigma)'
            if self.uatt_kernel == 'quadrature':
                print(f"u_att model   : LJ potential, {split}, radial quadrature (panels of 0.01 sigma), no Lanczos factor")
                if self.rcut is None:
                    print(f"u_att tail    : analytic transform of -4*epsilon*(sigma/r)^6 beyond r = {self.rtail*self.sigma:.4f}")
            else:
                print(f"u_att model   : two-Yukawa map of LJ, {split}" + (", multiplied by the Lanczos factor" if self.lanczos else ", no Lanczos factor"))
            print(f"u_att(k=0)    : {float(self.amft.real):.5f}  [a_mft = 2*pi*int u_att r^2 dr = {0.5*float(self.amft.real):.5f}]")
            if self.rcut is None:
                print(f"Reference     : full LJ with BH split gives u_att(k=0) = -32*pi/9*epsilon*sigma^3 = {-32*pi/9*self.epsilon*self.sigma**3:.5f}")
        if self.ljfunctional == 'WDA':
            print(f"WDA weight    : sphere of radius psi*d = {self.psi*self.d:.4f} (psi = {self.psi})")
        elif self.ljfunctional == 'MMFA':
            print(f"WDA weight    : sphere of radius d = {self.d:.4f} (correlation term)")
        print(f"Allowed region: {nallowed} of {ntotal} gridpoints ({100.0*nallowed/ntotal:.2f} %), where Vext < 36.8 kT")
        if nallowed == 0:
            print("Warning: no allowed gridpoints; check the external potential.")

             
    def set_temperature(self,kT=1.0):
        """Set the temperature and build the weight functions and fields.

        The hard-sphere diameter is the Barker-Henderson diameter for the LJ functionals (the PeTS diameter with
        ``eos='PeTS'``) and ``sigma`` for pure hard spheres. The region where the fluid is allowed, ``kT*Vext < 36.8 kT``, is
        defined here, so the external potential must be set before.

        Parameters
        ----------
        kT : float, default 1.0
            Temperature in energy units.
        """
        self.kT = kT
        self.beta = 1/self.kT

        if self.ljfunctional != None:
            if self.eos == 'PeTS' and self.ljfunctional in ('WDA','MMFA'):
                self.d = PeTSdiameter(self.kT,sigma=self.sigma,epsilon=self.epsilon)
            else:
                self.d = BHdiameter(self.kT,sigma=self.sigma,epsilon=self.epsilon)
        else: self.d = self.sigma
        
        self._create_system()
        
        
    def set_bulk_density(self,rhob,verbose=None):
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
            self.get_fluid_density_information()

    
    def set_number_of_particles(self,N=None):
        """Canonical ensemble: minimize the free energy at a fixed number of particles.

        The chemical potential becomes the Lagrange multiplier of the constraint,
        ``mu = (1/N) int rho(r) [dF/drho(r) + Vext(r)] dr`` (Lutsko & Lam, Phys. Rev. E 98, 012604 (2018), Eq. 33,
        https://doi.org/10.1103/PhysRevE.98.012604), and the density is rescaled to ``N`` after every update. At convergence
        the profile is a stationary point of the grand potential at this ``mu``, e.g. a critical bubble or droplet, which are
        saddle points in the grand canonical ensemble.

        Parameters
        ----------
        N : float or None
            Number of particles; ``None`` restores the grand canonical ensemble.
        """
        if N is None:
            self.fixedN = False
            self.Ntarget = None
            self._log("Ensemble      : grand canonical (chemical potential from set_bulk_density)")
        else:
            self.fixedN = True
            self.Ntarget = float(N)
            self._log(f"Ensemble      : canonical, N = {self.Ntarget:.6f} (mean density {self.Ntarget/self.Vol:.6e})")
            if hasattr(self, 'state'):
                self.apply_update()

    def _calculate_mu_fixedN(self):
        # Lagrange multiplier of the constraint on the number of particles
        a = self.allowed
        N = torch.sum(self.rho[a])*self.dV
        self.mu = self.kT*float(torch.sum(self.rho[a]*(self.lnrho[a] - self.c1[a] + self.beta*self.Vext[a]))*self.dV/N)

    def _calculate_bulk_properties(self):
        # Ideal Gas
        self.fid = self.kT*self.rhob*(np.log(self.rhob)-1.0)
        self.muid = self.kT*log(self.rhob)

        # bulk properties are always evaluated in double precision
        rhob = torch.tensor(self.rhob, dtype=torch.float64)

        # Hard-Spheres
        self.fhs  = self.kT*self.hseos.betaf(rhob).item()
        self.muhs = self.kT*self.hseos.betamu(rhob).item()

        # Lennard-Jones 
        if self.ljfunctional == 'WDA' or self.ljfunctional == 'MMFA':
            self.fatt = self.ljeos.fexc(rhob,self.kT).item() - self.kT*self.hseos.betaf(rhob).item()
            self.muatt = self.ljeos.muexc(rhob,self.kT).item() - self.kT*self.hseos.betamu(rhob).item()
        elif self.ljfunctional == 'MFA':
            self.fatt = 0.5*self.rhob**2*float(self.amft.real)
            self.muatt = self.rhob*float(self.amft.real)
        else:
            self.fatt = 0.0
            self.muatt = 0.0

        self.fexc = self.fhs + self.fatt
        self.muexc = self.muhs + self.muatt

        self.f = self.fid + self.fexc
        self.mu = self.muid + self.muexc
        # bulk pressure from the Gibbs-Duhem relation, p = mu*rho - f
        self.pb = self.mu*self.rhob - self.f

    def calculate_external_potential_lj(self,forcefield_path=None):

        """External potential of a solid from LJ interactions with its atoms.

        Sums the LJ potential between the fluid and every atom of the structure given to :meth:`set_geometry_from_ase`, with
        the Lorentz-Berthelot combination rules and periodic images, and sets it with :meth:`set_external_potential`. It also
        computes the potential of helium in the solid, used for the pore volume (helium pycnometry).

        Parameters
        ----------
        forcefield_path : str, optional
            Whitespace-separated table with the columns ``atom``, ``sigma/AA`` and ``epsilon/kB`` (default
            ``parameters/DREIDING-forcefield.dat``, relative to the working directory).
        """
        Vext = np.zeros(tuple(self.Ngrid),dtype=self.npdtype)
        self.Vext_helium = np.zeros_like(Vext)
        #Helium parameters for pycnometer
        epsilonHe = 10.22 # kelvin
        sigmaHe = 2.58  # angstrom

        if forcefield_path:
            forcefield = pd.read_csv(forcefield_path,sep=r'\s+')
        else:
            forcefield = pd.read_csv('parameters/DREIDING-forcefield.dat',sep=r'\s+')

        # Lorentz-Berthelot combination rule
        for atom in self.solid_structure:
            sigmas = forcefield.loc[forcefield["atom"] == atom.symbol, "sigma/AA"].values[0]
            epsilons = forcefield.loc[forcefield["atom"] == atom.symbol, "epsilon/kB"].values[0]
            
            sigmasf = 0.5*(self.sigma+sigmas)
            epsilonsf = np.sqrt(self.epsilon*epsilons)

            rx = self.X - atom.position[0]
            ry = self.Y - atom.position[1]
            rz = self.Z - atom.position[2]
            rx -= self.Lbox[0]*(rx/self.Lbox[0]).round() #periodic BC
            ry -= self.Lbox[1]*(ry/self.Lbox[1]).round() #periodic BC
            rz -= self.Lbox[2]*(rz/self.Lbox[2]).round() #periodic BC
    
            R = np.sqrt(rx**2 + ry**2 + rz**2+1e-16) # to avoid zero
            Vext[:] += lj_potential(R,sigmasf,epsilonsf,self.rcut,shift_cutoff=self.shift_cutoff)

            sigmasHe = 0.5*(sigmaHe+sigmas)
            epsilonsHe = np.sqrt(epsilonHe*epsilons)

            self.Vext_helium[:] += lj_potential(R,sigmasHe,epsilonsHe,self.rcut,shift_cutoff=self.shift_cutoff)

        del R
        self._log('--- External potential (LJ solid-fluid) ---')
        self._log(f"Force field   : {forcefield_path if forcefield_path else 'parameters/DREIDING-forcefield.dat'}")
        self._log(f"Solid atoms   : {len(self.solid_structure)}")
        self._log("Mixing rule   : Lorentz-Berthelot")
        self.set_external_potential(Vext)
        
    def set_external_potential(self,Vext):
        """Set the external potential.

        Must be called before :meth:`set_temperature`, where the allowed region ``Vext/kT < 36.8`` is defined; points outside
        it have zero density.

        Parameters
        ----------
        Vext : numpy.ndarray
            External potential on the grid, with the shape of :attr:`X`. ``numpy.inf`` is allowed (hard walls).
        """
        self.Vext_raw[:] = torch.from_numpy(Vext).to(self.device)
        self._log(f"Vext range    : [{float(self.Vext_raw.min()):.4e}, {float(self.Vext_raw.max()):.4e}]")
        if hasattr(self, 'kT'):
            print("Warning: external potential set after set_temperature; call set_temperature again to update the allowed region.")

    def _update_allowed(self):
        self.allowed = (self.beta*self.Vext_raw < 36.8)
        self.Vext[:] = torch.where(self.allowed, self.Vext_raw, 36.8*self.kT)

    def set_initial_condition(self,model='bulk',rho_in=None,rho_out=None,radius=None,thickness=None,width=1.0,center=None,axis=0):
        """Set the initial density profile.

        Parameters
        ----------
        model : {'bulk', 'idealgas', 'sphere', 'slab'}, default 'bulk'
            ``'bulk'``: uniform density ``rhob``. ``'idealgas'``: ``rhob*exp(-Vext/kT)``. ``'sphere'``: sphere of density
            ``rho_in`` and radius ``radius`` in a fluid of density ``rho_out``, with a tanh profile of width ``width`` (a
            droplet has ``rho_in > rho_out``, a bubble ``rho_in < rho_out``). ``'slab'``: slab of density ``rho_in`` and
            thickness ``thickness`` normal to the direction ``axis``, in a fluid of density ``rho_out``.
        rho_in, rho_out : float, optional
            Densities inside and outside the sphere or slab (required by ``'sphere'`` and ``'slab'``).
        radius : float, optional
            Radius of the sphere. In the canonical ensemble, ``None`` takes the radius from ``N``.
        thickness : float, optional
            Thickness of the slab (default: half of the box).
        width : float, default 1.0
            Width of the tanh profile.
        center : sequence of float, optional
            Centre of the sphere or slab (default: centre of the box).
        axis : int, default 0
            Direction normal to the slab.

        Notes
        -----
        In the canonical ensemble the profile is rescaled to ``N``.
        """
        self.rho[:] = 1e-16
        if model == 'bulk': self.rho[self.allowed] = self.Ntarget/self.Vol if (self.fixedN and not hasattr(self,'rhob')) else self.rhob
        elif model == 'idealgas': self.rho[self.allowed] = self.rhob*torch.exp(-self.beta*self.Vext[self.allowed])
        elif model in ('sphere','slab'):
            if rho_in is None or rho_out is None:
                raise ValueError(f"The initial condition '{model}' needs rho_in and rho_out.")
            lengths = np.array([self.xmax-self.xmin, self.ymax-self.ymin, self.zmax-self.zmin], dtype=float)
            origin = np.array([self.xmin, self.ymin, self.zmin], dtype=float)
            c = origin + 0.5*lengths if center is None else np.array(center, dtype=float)
            grids = (self.X + 0.5*self.padding_length[0], self.Y + 0.5*self.padding_length[1], self.Z + 0.5*self.padding_length[2])
            d = [g - c[i] for i, g in enumerate(grids)]
            d = [di - lengths[i]*np.round(di/lengths[i]) for i, di in enumerate(d)]   # minimum image
            if model == 'sphere':
                if radius is None:
                    if not self.fixedN:
                        raise ValueError("Give the radius of the sphere, or fix the number of particles first.")
                    volume = (self.Ntarget - rho_out*self.Vol)/(rho_in - rho_out)
                    if volume <= 0.0 or volume >= self.Vol:
                        raise ValueError("The number of particles is not compatible with rho_in and rho_out in this box.")
                    radius = (3.0*volume/(4.0*pi))**(1.0/3.0)
                dist = np.sqrt(d[0]**2 + d[1]**2 + d[2]**2)
                half = radius
            else:
                if thickness is None: thickness = 0.5*lengths[axis]
                dist = np.abs(d[axis])
                half = 0.5*thickness
            profile = rho_out + 0.5*(rho_in - rho_out)*(1.0 - np.tanh((dist - half)/width))
            profile = torch.from_numpy(profile).to(device=self.device, dtype=self.rho.dtype)
            self.rho[self.allowed] = profile[self.allowed]
            self.initial_radius = radius if model == 'sphere' else None

        self.rho[:] = torch.clamp(self.rho, min=1e-16)  # Ensure rho is non-negative
        self.lnrho[:] = torch.log(self.rho)
        self.state = self.lnrho.clone()
        self.best_state = self.state.clone()

        self.Ngrideff = self.rho[self.allowed].shape[0]
        self.apply_update()    # rescales to N in the canonical ensemble and updates the system

        self._log('--- Initial condition ---')
        self._log(f"Model         : {model}")
        if model == 'sphere':
            self._log(f"Sphere        : radius {radius:.4f}, rho_in = {rho_in:.6f}, rho_out = {rho_out:.6f}, width {width}")
        elif model == 'slab':
            self._log(f"Slab          : thickness {thickness:.4f} along axis {axis}, rho_in = {rho_in:.6f}, rho_out = {rho_out:.6f}, width {width}")
        self._log(f"Active points : {self.Ngrideff}")
        self._log(f"N             : {float(self.Nabs):.6f}")
        self._log(f"Mean density  : {float(self.Nabs)/self.Vol:.6e}")
        self._log(f"F             : {float(self.F):.6e}")
        self._log(f"mu            : {self.mu:.6f}" + (" (Lagrange multiplier at fixed N)" if self.fixedN else ""))
        self._log(f"Omega         : {float(self.Omega):.6e}")
        self._log(f"max(n3)       : {float(self.n3.max()):.4f}")
        if model not in ('bulk','idealgas','sphere','slab'):
            print(f"Warning: unknown initial condition model '{model}'; density left at 1e-16.")

    def radial_profile(self,center=None,dr=None,rmax=None):
        """Spherical average of the density around a point.

        Parameters
        ----------
        center : sequence of float, optional
            Centre of the average (default: centre of the box). Distances use the minimum image.
        dr : float, optional
            Width of the radial bins (default: the largest grid spacing).
        rmax : float, optional
            Largest radius (default: half of the smallest box length).

        Returns
        -------
        r : numpy.ndarray
            Centres of the non-empty bins.
        rho : numpy.ndarray
            Mean density in each bin.
        """
        lengths = np.array([self.xmax-self.xmin, self.ymax-self.ymin, self.zmax-self.zmin], dtype=float)
        origin = np.array([self.xmin, self.ymin, self.zmin], dtype=float)
        c = origin + 0.5*lengths if center is None else np.array(center, dtype=float)
        grids = (self.X + 0.5*self.padding_length[0], self.Y + 0.5*self.padding_length[1], self.Z + 0.5*self.padding_length[2])
        d = [g - c[i] for i, g in enumerate(grids)]
        d = [di - lengths[i]*np.round(di/lengths[i]) for i, di in enumerate(d)]   # minimum image
        dist = np.sqrt(d[0]**2 + d[1]**2 + d[2]**2).ravel()
        if dr is None: dr = float(max(self.delta))
        if rmax is None: rmax = 0.5*float(min(lengths))
        nbins = int(rmax/dr)
        index = (dist/dr).astype(int)
        inside = index < nbins
        rho = self.rho.detach().cpu().numpy().ravel()
        counts = np.bincount(index[inside], minlength=nbins)
        sums = np.bincount(index[inside], weights=rho[inside], minlength=nbins)
        r = (np.arange(nbins) + 0.5)*dr
        return r[counts > 0], sums[counts > 0]/counts[counts > 0]

    # These two methods always print: they are explicit requests for information
    def get_information(self):
        """Print the setup of the functional, device and precision."""
        self._print_header()
            
    def get_fluid_density_information(self):
        """Print the bulk properties: density, packing fraction, chemical potential, free-energy density and pressure."""
        print('--- Bulk fluid ---')
        print(f"rho_b         : {self.rhob:.6e}")
        print(f"rho_b sigma^3 : {self.rhob*self.sigma**3:.6f}")
        print(f"packing eta   : {pi*self.rhob*self.d**3/6:.6f}")
        print(f"mu            : {self.mu:.6f}  (id {self.muid:.6f}, hs {self.muhs:.6f}, att {self.muatt:.6f}; ideal part without the de Broglie term)")
        print(f"f             : {self.f:.6e}  (id {self.fid:.6e}, hs {self.fhs:.6e}, att {self.fatt:.6e})")
        print(f"pressure      : {self.pb:.6e}  (p = mu*rho - f; ideal gas value {self.kT*self.rhob:.6e})")

    def update_system(self):
        """Recompute the weighted densities and the one-body direct correlation ``c1`` from the current density.

        The free energies (``F``, ``Fid``, ``Fhs``, ``Flj``, ``Fexc``) and the grand potential ``Omega`` are not needed by the
        optimizers; they are computed from the current fields when first accessed after an update.
        """
        self._calculate_ft()
        self._calculate_weighted_densities()
        self._calculate_c1()
        if self.fixedN:
            self._calculate_mu_fixedN()
        self._energies = None
        self.Nabs = torch.sum(self.rho)*self.dV

    def _energy(self, name):
        if getattr(self, '_energies', None) is None:
            self._calculate_free_energy()
            self._calculate_omega()
        return self._energies[name]

    @property
    def Fid(self):
        """Ideal-gas free energy (computed on first access after an update)."""
        return self._energy('Fid')

    @property
    def Fhs(self):
        """Hard-sphere excess free energy (computed on first access after an update)."""
        return self._energy('Fhs')

    @property
    def Flj(self):
        """Attractive (LJ) excess free energy (computed on first access after an update)."""
        return self._energy('Flj')

    @property
    def Fexc(self):
        """Excess free energy ``Fhs + Flj`` (computed on first access after an update)."""
        return self._energy('Fexc')

    @property
    def F(self):
        """Helmholtz free energy ``Fid + Fexc`` (computed on first access after an update)."""
        return self._energy('F')

    @property
    def Omega(self):
        """Grand potential ``F + int (Vext - mu) rho dr`` (computed on first access after an update)."""
        return self._energy('Omega')

    def _calculate_ft(self):
        self.rho_hat[:] = self.fft(self.rho)

    def _calculate_weighted_densities(self):
        # Unpack the results and assign to self.n 
        self.n3[:] = self.ifft(self.rho_hat*self.w3_hat)
        self.n2[:] = self.ifft(self.rho_hat*self.w2_hat)
        self.n1[:] = self.n2/(2*pi*self.d)
        self.n0[:] = self.n2/(pi*self.d**2)
        self.n2vec[:] = self.ifftv(self.rho_hat*self.w2vec_hat)
        self.n1vec[:] = self.n2vec/(2*pi*self.d)

        self.n3[:] = torch.clamp(self.n3, max=1.0 - self.eps)  # Ensure n3 < 1
        self.n2[:] = torch.clamp(self.n2, min=1e-16)  # Ensure n2 is non-negative
        
        if self.fmtfunctional.startswith('a'):
            self.xi = (self.n2vec*self.n2vec).sum(dim=0)/((self.n2)**2)
            self.xi[:] = torch.clamp(self.xi, max=1.0 - self.eps)     
        
        (self.phi1, self.dphi1dn3, self.phi2, self.dphi2dn3,
         self.phi3, self.dphi3dn3) = fmt_phi_functions(self.n3, model=self.fmtfunctional)
        
        if self.ljfunctional == 'WDA':
            self.rhobar[:] = self.ifft(self.rho_hat*self.w_hat)
        elif self.ljfunctional == 'MMFA':
            self.rhobar[:] = self.ifft(self.rho_hat*self.w_hat)
            self.uint[:] = self.ifft(self.rho_hat*self.ulj_hat)
        elif self.ljfunctional == 'MFA':
            self.uint[:] = self.ifft(self.rho_hat*self.ulj_hat)

    def _calculate_free_energy(self):
        # Ideal gas contribution
        Fid = self.kT*torch.sum(self.rho*(torch.log(self.rho)-1.0))*self.dV

        # Hard-Spheres contribution
        if self.fmtfunctional.startswith('a'):
            phi = self.n0*self.phi1+self.phi2*(self.n1*self.n2-(self.n1vec*self.n2vec).sum(dim=0)) + self.phi3*self.n2**3*(1-self.xi)**3
        else:
            phi = self.n0*self.phi1+self.phi2*(self.n1*self.n2-(self.n1vec*self.n2vec).sum(dim=0)) + self.phi3*(self.n2**3-3*self.n2*(self.n2vec*self.n2vec).sum(dim=0))
            
        Fhs = self.kT*torch.sum(phi)*self.dV

        # Lennard-Jones contribution
        if self.ljfunctional == 'WDA':
            phi[:] = self.ljeos.fexc(self.rhobar,self.kT) - self.kT*self.hseos.betaf(self.rhobar)
        elif self.ljfunctional == 'MMFA':
            phi[:] = 0.5*self.rho*self.uint + self.ljeos.fexc(self.rhobar,self.kT) - self.kT*self.hseos.betaf(self.rhobar) - 0.5*self.amft*self.rhobar**2
        elif self.ljfunctional == 'MFA':
            phi[:] = 0.5*self.rho*self.uint
        else:
            phi[:] = 0.0
        
        Flj = torch.sum(phi)*self.dV

        del phi

        Fexc = Fhs + Flj
        self._energies = dict(Fid=Fid, Fhs=Fhs, Flj=Flj, Fexc=Fexc, F=Fid + Fexc)

    def _calculate_omega(self):
        self._energies['Omega'] = self._energies['F'] + torch.sum((self.Vext-self.mu)*self.rho)*self.dV

    def _calculate_c1(self):
        # c1_hs = -sum_a (dPhi/dn_a) (*) w_a. The terms that share a weight are added in real space before the transform
        # (linearity), so only one transform per weight is needed: w2 (n0, n1, n2), w3 (n3) and the three components of
        # w2vec (n1vec, n2vec).
        d = self.d
        n2vec2 = (self.n2vec*self.n2vec).sum(dim=0)
        n1n2 = self.n1*self.n2 - (self.n1vec*self.n2vec).sum(dim=0)
        if self.fmtfunctional.startswith('a'):
            one_xi = 1 - self.xi
            dPhidn2 = self.n1*self.phi2 + 3*(self.n2**2)*(1+self.xi)*(one_xi**2)*self.phi3
            dPhidn3 = self.n0*self.dphi1dn3 + n1n2*self.dphi2dn3 + (self.n2**3*one_xi**3)*self.dphi3dn3
            dPhidn2vec = -self.n2vec*self.phi2/(2*pi*d) - self.n1vec*self.phi2 - 6*self.n2*self.n2vec*(one_xi**2)*self.phi3
        else:
            dPhidn2 = self.n1*self.phi2 + 3*(self.n2**2 - n2vec2)*self.phi3
            dPhidn3 = self.n0*self.dphi1dn3 + n1n2*self.dphi2dn3 + (self.n2**3 - 3*self.n2*n2vec2)*self.dphi3dn3
            dPhidn2vec = -self.n2vec*self.phi2/(2*pi*d) - self.n1vec*self.phi2 - 6*self.n2*self.n2vec*self.phi3
        # dPhi/dn0 /(pi d^2) + dPhi/dn1 /(2 pi d) + dPhi/dn2: the coefficients of w2
        S2 = self.phi1/(pi*d**2) + self.n2*self.phi2/(2*pi*d) + dPhidn2

        self.c1_hat[:] = -self.fft(S2)*self.w2_hat - self.fft(dPhidn3)*self.w3_hat
        self.c1_hat[:] += (self.fftv(dPhidn2vec)*self.w2vec_hat).sum(dim=0)
        del S2, dPhidn2, dPhidn3, dPhidn2vec, n2vec2, n1n2

        self.c1hs[:] = self.ifft(self.c1_hat)

        if self.ljfunctional == 'WDA':
            self.mu_hat[:] =  self.fft(self.ljeos.muexc(self.rhobar,self.kT) - self.kT*self.hseos.betamu(self.rhobar))
            self.c1att[:] = -self.beta*self.ifft(self.mu_hat*self.w_hat)
        elif self.ljfunctional == 'MMFA':
            self.mu_hat[:] =  self.fft(self.ljeos.muexc(self.rhobar,self.kT) - self.kT*self.hseos.betamu(self.rhobar) - self.amft*self.rhobar)
            self.c1att[:] = -self.beta*self.uint -self.beta*self.ifft(self.mu_hat*self.w_hat)
        elif self.ljfunctional == 'MFA':
            self.c1att[:] = -self.beta*self.uint

        # c1_hat holds the transform of the hard-sphere part only
        self.c1[:] = self.c1hs + self.c1att

    # To use with optimizer
    def compute_force(self):
        """Residual of the Euler-Lagrange equation, used by the optimizers.

        Returns
        -------
        torch.Tensor
            ``-(ln rho - c1 - mu/kT + Vext/kT)``, zero outside the allowed region.
        """
        F = -(self.lnrho - self.c1 - self.beta * self.mu + self.beta * self.Vext)
        F[~self.allowed] = 0.0  # Set force to zero in forbidden regions
        return F

    def apply_update(self):
        """Update the density from the state ``ln rho`` set by the optimizer (rescaled to ``N`` in the canonical ensemble) and
        recompute the system.
        """
        self.lnrho[:] = self.state
        self.rho[:] = torch.clamp(torch.exp(self.lnrho), min=1e-16)  # Ensure rho is non-negative
        if self.fixedN:
            # rescale the density to the prescribed number of particles (a constant shift of ln rho)
            a = self.allowed
            shift = np.log(self.Ntarget/float(torch.sum(self.rho[a])*self.dV))
            self.state[a] += shift
            self.lnrho[a] += shift
            self.rho[a] = torch.exp(self.lnrho[a])
        self.update_system()
    
    def compute_energy(self):
        """Energy minimized by the optimizers.

        Returns
        -------
        torch.Tensor
            Grand potential ``Omega`` in the grand canonical ensemble; Helmholtz free energy in the external field,
            ``F + int Vext rho dr``, in the canonical ensemble.
        """
        if self.fixedN:
            # Helmholtz free energy in the external field: the functional minimized at fixed N
            return self.F + torch.sum(self.Vext*self.rho)*self.dV
        return self.Omega  # grand potential


    def calculate_rho_from_pbar(self, pbar):
        """Bulk density at a given pressure, from the LJ equation of state.

        Assumes ``sigma`` in angstrom and ``kT`` in kelvin (``epsilon/kB``), as in the adsorption examples.

        Parameters
        ----------
        pbar : float or numpy.ndarray
            Pressure in bar.

        Returns
        -------
        float or numpy.ndarray
            Bulk density in molecules per cubic angstrom, interpolated on the vapor branch.
        """
        rhob = torch.pow(10.0,torch.arange(-8,-1.8,0.05,dtype=torch.float64))
        pb = self.ljeos.p(rhob,self.kT)*(1e-5*kB)/1e-30 # pressure in bar
        rhob_value = np.interp(pbar, pb.numpy(), rhob.numpy())
        return rhob_value

    "The function to evaluate the adsorption isotherm for a given range of bulk pressure"
    def calculate_isotherm(self, pbar_values,filename='isotherm_results', export_density_profile_from_pbar=None):

        """Adsorption isotherm of the fluid in the solid over a range of bulk pressures.

        Each point starts from the converged profile of the previous one and is solved with Anderson mixing, trying three
        sets of parameters in sequence when one does not converge; the logs go to ``optimizer_logs/``. When all attempts
        fail, a warning is printed, the adsorption at that pressure is reported as NaN (its profile is not exported), and
        the next pressure starts from the last converged profile. Absolute and excess
        adsorption (excess over the pore volume from helium pycnometry) are written in several units to ``<filename>.dat``.

        Parameters
        ----------
        pbar_values : numpy.ndarray
            Bulk pressures in bar, in increasing order.
        filename : str, default 'isotherm_results'
            Name of the output file, without the extension.
        export_density_profile_from_pbar : sequence of float, optional
            Pressures (bar) whose density profiles are exported to ``.cube`` files, at the nearest computed point.
        """
        if export_density_profile_from_pbar is None:
            export_density_profile_from_pbar = []

        # find the indices of pbar_values that require exporting the density profile
        export_indices = [np.argmin(np.abs(pbar_values - p)) for p in export_density_profile_from_pbar]

        from pathlib import Path
        Path("optimizer_logs").mkdir(exist_ok=True)

        rhob_values = self.calculate_rho_from_pbar(pbar_values)

        Nabsarray = np.zeros_like(rhob_values)

        self._log('--- Adsorption isotherm ---')
        self._log(f"Pressure range: {pbar_values[0]:.3f} to {pbar_values[-1]:.3f} bar ({len(pbar_values)} points)")
        self._log(f"Bulk densities: {rhob_values[0]:.3e} to {rhob_values[-1]:.3e}")
        self._log("Optimizer     : Anderson (3 parameter sets tried in sequence), logs in optimizer_logs/")
        self._log(f"Output file   : {filename}.dat")
        if export_indices:
            self._log(f"Density cubes : {len(export_indices)} profile(s) exported, nearest to P = {list(export_density_profile_from_pbar)} bar")

        self.set_bulk_density(rhob_values[0],verbose=False)

        self.set_initial_condition(model="bulk")

        optimizer = Optimizer.create(
            "anderson",
            self,
            alpha=0.5,
            history_size=6,
            regularization=1.0e-8,
            start_iteration=2,
            atol=1e-8,rtol=1e-4,
            max_iter=10000,
            output_log=True,
        )

        print(
            "P (bar)\t"
            "rhob (1/u.c.)\t"
            "Nabs(1/u.c.)\t"
            "Iterations\t"
            "Error"
        )

        parameter_attempts = [
            {
                "alpha": 0.6,
                "history_size": 6,
                "regularization": 1.0e-8,
            },
            {
                "alpha": 0.1,
                "history_size": 6,
                "regularization": 1.0e-7,
            },
            {
                "alpha": 0.01,
                "history_size": 6,
                "regularization": 1.0e-6,
            },
        ]

        for i, rhob in enumerate(rhob_values):
            self.set_bulk_density(float(rhob),verbose=False)

            # State inherited from the previous converged density (failed points are rolled back below).
            initial_state = self.state.detach().clone()

            converged = False
            total_iterations = 0
            final_error = float("inf")

            for attempt, parameters in enumerate(parameter_attempts,start=1):
                # Restore the same initial condition before each attempt.
                with torch.no_grad():
                    self.state.copy_(initial_state)

                self.apply_update()

                optimizer.alpha = parameters["alpha"]
                optimizer.history_size = parameters["history_size"]
                optimizer.regularization = parameters["regularization"]

                optimizer.log_filename = Path(
                    "optimizer_logs"
                ) / (f"optimizer_P={pbar_values[i]:.2f}bar_attempt_{attempt}.log")             

                optimizer.reset()

                error, iterations = optimizer.run(logoutput=False,log_interval=10)

                total_iterations += iterations
                final_error = error

                if optimizer.converged:
                    converged = True
                    break

            if not converged:
                print(f"Warning: convergence failed for P ={pbar_values[i]:.2f} bar after {total_iterations} iterations. Final error: {final_error:.2e}")
                # Go back to the last converged density, so that a failed point (possibly NaN) is not the initial
                # condition of the next pressures; the adsorption at this pressure is reported as NaN.
                with torch.no_grad():
                    self.state.copy_(initial_state)
                self.apply_update()
                Nabsarray[i] = np.nan
                if i in export_indices:
                    print(f"Warning: density profile at P ={pbar_values[i]:.2f} bar not exported (not converged).")
            else:
                if i in export_indices:
                    # export to .cube using ase
                    cube_filename = f"density_profile_{filename}_P={pbar_values[i]:.2f}bar.cube"
                    from ase.io.cube import write_cube
                    with open(cube_filename, 'w') as f:
                        write_cube(f, self.solid_structure,data=self.rho.cpu().numpy())

                Nabsarray[i] = self.Nabs # absolute adsorption in molecules/unit cell

            print(
                f"{pbar_values[i]:.2f}\t"
                f"{rhob * self.Vpore:.3f}\t"
                f"{Nabsarray[i]:.3f}\t"
                f"{total_iterations}\t"
                f"{final_error:.1e}"
            )

        Nexcarray = Nabsarray - rhob_values * self.Vpore # excess adsorption in molecules/unit cell

        Mabsarray = self.mff*Nabsarray
        Mexcarray = self.mff*Nexcarray

        df = pd.DataFrame()
        df['Pressure (bar)'] = pbar_values
        df['Bulk Density (molecules/AA3)'] = rhob_values
        df['Bulk Density (mol/m3)'] = rhob_values*1e30/NA
        df['Bulk Mass Density (kg/m3)'] = rhob_values*self.mff*1e-3*1e30/NA

        lam_A = hp/np.sqrt(2*np.pi*self.mff*amu*kB*self.kT) * 1e10 # in angstroms
        muarray = self.ljeos.mu(torch.from_numpy(rhob_values), self.kT, l_de_Broglie=lam_A) # in kT units
        murange = muarray * kB * NA / 4184.0 # convert to kcal/mol
        df['Chemical Potential (kcal/mol)'] = murange
        
        df['Absolute adsorption (molecules/uc)'] = Nabsarray
        df['Absolute adsorption (molecules/nm^3)'] = Nabsarray/(self.Vpore*1e-3)
        df['Absolute adsorption (mg/g)'] = 1e3*Mabsarray/self.mss
        df['Absolute adsorption (%w.t.)'] = 100*Mabsarray/(self.mss+Mabsarray)
        df['Absolute adsorption (mol/kg)'] = 1e3*Nabsarray/self.mss
        df['Absolute adsorption (cm^3 STP/cm^3)'] = 1e30*(kB*273.15/1e5)*Nabsarray/self.Vpore # STP 0ºC and 1e5 Pa (IUPAC since 1982)
        df['Excess adsorption (molecules/uc)'] = Nexcarray
        df['Excess adsorption (molecules/nm^3)'] = Nexcarray/(self.Vpore*1e-3)
        df['Excess adsorption (mg/g)'] = 1e3*Mexcarray/self.mss
        df['Excess adsorption (%w.t.)'] = 100*Mexcarray/(self.mss+Mexcarray)
        df['Excess adsorption (mol/kg)'] = 1e3*Nexcarray/self.mss
        df['Excess adsorption (cm^3 STP/cm^3)'] = 1e30*(kB*273.15/1e5)*Nexcarray/self.Vpore

        df.to_csv(f"{filename}.dat", index=False)
        self._log(f"Isotherm saved to {filename}.dat")
