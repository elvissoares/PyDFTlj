# API reference

| Module | Contents |
|---|---|
| {mod}`pydftlj.dft` | `DFT`: solver on 3D periodic grids (planar and slit geometries as special cases) |
| {mod}`pydftlj.base` | `DFTBase`: common base of the two solvers (functional, fluid, temperature, bulk properties) |
| {mod}`pydftlj.radial` | `RadialDFT`: solver for profiles with spherical symmetry (experimental) |
| {mod}`pydftlj.optimizer` | Picard, Anderson and FIRE/ABC-FIRE solvers of the Euler-Lagrange equation |
| {mod}`pydftlj.eos` | Bulk equations of state, Barker-Henderson diameter, phase equilibrium |
| {mod}`pydftlj.aux` | Fourier transforms of the FMT weights and of the attractive potential, FMT functions |

```{toctree}
:maxdepth: 1

dft
radial
base
optimizer
eos
aux
```
