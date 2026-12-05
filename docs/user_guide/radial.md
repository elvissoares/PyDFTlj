# The radial solver

```{warning}
{class}`pydftlj.radial.RadialDFT` is experimental: its interface may change. The current version works in the grand
canonical ensemble only, in double precision and without the Lanczos factor.
```

For profiles with spherical symmetry, $\rho = \rho(r)$, the radial solver uses the same functional as the 3D solver on a
one-dimensional grid, so it is orders of magnitude cheaper and free of grid anisotropy and periodic images. Typical
uses are the radial distribution function by the test-particle method and fluids in spherical cavities.

## Setup

```python
from pydftlj.radial import RadialDFT
dft = RadialDFT(functional='WBI+MMFA', kernel='quadrature', eos='JZG')   # CPU, double precision
dft.set_fluid_properties(sigma=1.0, epsilon=1.0, cut_off=5.0)
dft.set_geometry(rmax=12.0, dr=0.01)
dft.set_external_potential(Vext)       # length dft.Nr (domain) or dft.M (whole grid)
dft.set_temperature(2.888)
dft.set_bulk_density(0.85)
dft.set_initial_condition('idealgas')
```

- `set_geometry(rmax, dr)` defines the domain $[0, r_{max})$, where the density is free. Beyond it a padding region,
  by default twice the range of the widest weight function plus $\sigma$, keeps the bulk density (open boundary).
  `rmax` should be large enough for the profile to have decayed to $\rho_b$.
- The grid includes $r = 0$: when evaluating a pair potential on `dft.r`, avoid `inf - inf` there, e.g. with
  `np.maximum(r, 1e-3)`.
- `device='cpu'` is the default: the grids are small and a GPU only pays off above about $10^4$ points.

## Results

| Attribute | Meaning |
|---|---|
| `dft.r_domain`, `dft.rho_domain` | grid and density on the domain (NumPy arrays) |
| `dft.rho`, `dft.r` | density and grid including the padding (torch tensors) |
| `dft.Omega` | excess grand potential $\Omega + pV$ (zero for the uniform fluid) |
| `dft.Nexc` | excess number of particles $\int(\rho - \rho_b)4\pi r^2 dr$ |
| `dft.Fexc` | excess free energy |
| `dft.c1` | one-body direct correlation function |

## Accuracy

- Without discontinuities the profiles converge fast with `dr`. Hard cores and steps in $V_{ext}$ make the
  convergence first order; use small spacings (e.g. `dr = 0.001`), which are cheap in one dimension.
- With the full LJ potential (no cut-off) the $r^{-6}$ tail beyond the grid is not represented; the error decreases
  as $R^{-3}$ with the size of the grid.
- The [radial distribution function example](../examples/Example4-RadialDistributionFunction) compares the radial and
  3D solvers on the same problems. The shell averages of the 3D profiles ($\Delta = 0.1\sigma$) agree with the converged radial
  ones to about $10^{-4}$ for the supercritical LJ states, to $10^{-3}$ for liquid argon near the triple point (MFA and WDA), and
  only to $10^{-1}$ next to the contact of hard spheres at $\rho_b\sigma^3 = 0.9$, where the 3D grid is not converged.
