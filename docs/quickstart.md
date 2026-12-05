# Quickstart

All quantities are in reduced units: lengths in $\sigma$, energies in $\epsilon$ (or $k_BT$ for hard spheres),
densities in $\sigma^{-3}$.

## Workflow of the 3D solver

A calculation with {class}`pydftlj.dft.DFT` follows a fixed order of calls:

1. `DFT(functional=..., device=..., precision=..., lanczos=..., kernel=..., eos=...)`
2. `set_gridsize(delta)` or `set_number_of_gridpoints(N)`
3. `set_fluid_properties(sigma, epsilon, mass, cut_off, shift_cutoff, D)`
4. `set_geometry(lengths=...)`: a scalar length gives a planar geometry (one grid point along $y$ and $z$); a tuple
   `(Lx, Ly, Lz)` gives a 3D box.
5. `set_external_potential(Vext)` (optional), **before** `set_temperature`, which defines the region where the fluid is
   allowed ($\beta V_{ext} < 36.8$).
6. `set_temperature(kT)`
7. `set_bulk_density(rhob)` (grand canonical ensemble) or `set_number_of_particles(N)` (canonical ensemble)
8. `set_initial_condition(model=...)`
9. `Optimizer.create(name, dft, ...).run()`, with `name` one of `'picard'`, `'anderson'` or `'fire'`
   (`mode='abc-fire'` for ABC-FIRE).

## Hard-sphere fluid in a slit pore

```python
import numpy as np
import matplotlib.pyplot as plt
from pydftlj.dft import DFT
from pydftlj.optimizer import Optimizer

H = 8.0                                            # distance between the walls
dft = DFT(functional='WBI', device='cpu', precision='double', lanczos=False)
dft.set_gridsize(0.01)
dft.set_fluid_properties(sigma=1.0)
dft.set_geometry(lengths=H)                       # planar geometry

x = dft.X                                          # grid coordinates, shape (Nx, 1, 1)
Vext = np.where((x < 0.5) | (x > H - 0.5), np.inf, 0.0)   # hard walls
dft.set_external_potential(Vext)
dft.set_temperature(1.0)
dft.set_bulk_density(0.7)
dft.set_initial_condition(model='idealgas')

opt = Optimizer.create('anderson', dft, alpha=0.1, history_size=5, atol=1e-8, rtol=1e-6)
opt.run()
print(opt.converged, opt.Niter)

plt.plot(x[:, 0, 0], dft.rho.cpu().numpy()[:, 0, 0])
plt.xlabel(r'$x/\sigma$'); plt.ylabel(r'$\rho\sigma^3$')
plt.show()
```

The `Optimizer` stops when the RMS of the residual of the Euler-Lagrange equation, scaled by
`atol + rtol*|ln rho|`, falls below 1. After `run()`, `opt.converged` and `opt.Niter` report the outcome, and the
solver object holds the density `dft.rho` and the grand potential `dft.Omega`.

## Radial distribution function with the radial solver

```{warning}
The radial solver {class}`pydftlj.radial.RadialDFT` is **experimental**: its interface may change. It currently works
in the grand canonical ensemble only, in double precision and without the Lanczos factor.
```

For a profile with spherical symmetry, {class}`pydftlj.radial.RadialDFT` solves the same functional as the 3D solver on
a one-dimensional grid $r_i = i\,\Delta r$. With the Percus test-particle method, a fluid particle fixed at the origin
acts as the external potential, and $g(r) = \rho(r)/\rho_b$:

```python
import numpy as np
from pydftlj.radial import RadialDFT
from pydftlj.optimizer import Optimizer

rc = 5.0
dft = RadialDFT(functional='WBI+MMFA')            # CPU, double precision
dft.set_fluid_properties(sigma=1.0, epsilon=1.0, cut_off=rc)
dft.set_geometry(rmax=12.0, dr=0.01)

r = np.maximum(dft.r[:dft.Nr].numpy(), 1e-3)      # avoid r = 0 in r**-12
Vext = np.where(r > rc, 0.0, np.minimum(4*(r**-12 - r**-6), 1e10))
dft.set_external_potential(Vext)
dft.set_temperature(2.888)
dft.set_bulk_density(0.85)
dft.set_initial_condition('idealgas')

opt = Optimizer.create('anderson', dft, alpha=0.1, history_size=5, atol=1e-8, rtol=1e-6)
opt.run()
g = dft.rho_domain/dft.rhob                       # on the grid dft.r_domain
```

The [radial distribution function example](examples/Example4-RadialDistributionFunction) compares both solvers with
molecular dynamics and Monte Carlo data.

## Bulk equations of state

```python
from pydftlj.eos import LJEOS

eos = LJEOS(sigma=1.0, epsilon=1.0)
rhoc, kTc, pc = eos.critical_point()
rhov, rhol, p, mu = eos.coexistence(1.0)           # coexisting vapor and liquid at kT = 1.0
```
