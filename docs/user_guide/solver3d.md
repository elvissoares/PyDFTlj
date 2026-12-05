# The 3D solver

{class}`pydftlj.dft.DFT` solves for $\rho(\boldsymbol{r})$ on a periodic rectangular grid. The setup is a fixed
sequence of calls (see the [quickstart](../quickstart)); this page collects the choices made along it.

## Choosing the functional and its options

```python
from pydftlj.dft import DFT
dft = DFT(functional='WBI+MMFA', device='cuda', precision='double', lanczos=False,
          kernel='quadrature', eos='JZG')
```

| Option | Typical choice |
|---|---|
| `functional` | `'WBI'` for hard spheres; `'WBI+MMFA'` for LJ fluids. `'WBI+MFA'` and `'WBI+WDA'` for comparison. |
| `device` | `'cuda'` for 3D boxes; `'cpu'` is enough for planar problems. |
| `precision` | `'double'` for interfaces, tight tolerances and comparisons between solvers; `'single'` for large 3D boxes (half the memory). |
| `lanczos` | `True` (default) near walls and solids; `False` for free interfaces (vapor-liquid, bubbles, droplets). |
| `kernel` | `'quadrature'` (default) for `MMFA`. |
| `eos` | `'JZG'` for the full LJ fluid; `'JZG-BH'`, `'JZG-Johnson'` or `'PeTS'` for a truncated and shifted potential. |

See [](../theory/attractive) for what each option means.

## Grid and geometry

- `set_gridsize(delta)` fixes the spacing; `set_number_of_gridpoints(n)` fixes the number of points instead. A spacing
  of $0.1\sigma$ is enough for structure; contact values at hard walls converge slowly (first order) and need finer
  grids.
- `set_geometry(lengths=L)` with a scalar gives a planar geometry (one point along $y$ and $z$), with a pair a 2D
  geometry, and with `(Lx, Ly, Lz)` a 3D box. The box is periodic in all directions.
- `set_geometry_from_ase(atoms)` takes the box from the unit cell of a crystal structure (orthogonal cells only), and
  `calculate_external_potential_lj()` builds the solid-fluid potential from its atoms (see the adsorption examples).

## External potential

The external potential is a NumPy array on the grid, built from the coordinates `dft.X`, `dft.Y` and `dft.Z`:

```python
H = 8.0
dft.set_geometry(lengths=H)
Vext = np.where((dft.X < 0.5) | (dft.X > H - 0.5), np.inf, 0.0)   # slit with hard walls
dft.set_external_potential(Vext)
dft.set_temperature(1.0)
```

It must be set **before** `set_temperature`, which defines the region where the fluid is allowed
($\beta V_{ext} < 36.8$). Infinite values are allowed. For a fixed particle at the origin (test-particle method), shift
the coordinates so that the particle sits at the centre of the box.

## Ensembles and initial conditions

- Grand canonical: `set_bulk_density(rhob)`. The chemical potential and pressure of the bulk fluid follow from the
  same functional (`dft.mu`, `dft.pb`).
- Canonical: `set_number_of_particles(N)` fixes $N$ and makes $\mu$ a Lagrange multiplier. Use it for bubbles and
  droplets, which are saddle points of $\Omega$ at fixed $\mu$; `set_number_of_particles(None)` goes back to the grand
  canonical ensemble.
- `set_initial_condition(model)`: `'bulk'` (uniform), `'idealgas'` ($\rho_b e^{-\beta V_{ext}}$, the robust choice
  with strongly repulsive potentials), `'sphere'` (droplet or bubble, tanh profile) and `'slab'` (planar
  interface).

## Results

After the optimizer runs, the solver holds:

| Attribute | Meaning |
|---|---|
| `dft.rho` | density profile (torch tensor on the device) |
| `dft.Omega` | grand potential |
| `dft.F`, `dft.Fid`, `dft.Fexc` | Helmholtz free energies |
| `dft.Nabs` | number of particles in the box |
| `dft.mu`, `dft.pb` | chemical potential and bulk pressure |
| `dft.c1` | one-body direct correlation function |

`dft.radial_profile(center)` returns the spherical average of the density around a point, the natural way to compare
with the radial solver.

## Adsorption isotherms

For a solid built with `set_geometry_from_ase`, `calculate_isotherm(pbar_values)` computes the absolute and excess
adsorption over a range of pressures (in bar, with $\sigma$ in angstrom and temperatures in kelvin), continuing each
point from the previous profile, and writes the results in several units to a `.dat` file. See the
[MOF-5 example](../examples/Example5-Adsorption3D_CH4_on_MOFs).
