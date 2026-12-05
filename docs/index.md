# PyDFTlj

PyDFTlj is a Python library for classical density functional theory (cDFT) of Lennard-Jones fluids. It solves for the
equilibrium density profile $\rho(\boldsymbol{r})$ of a fluid in an external potential, on three-dimensional periodic
grids (with planar and slit geometries as special cases) and, experimentally, for profiles with spherical symmetry
$\rho(r)$. The functionals are evaluated with fast Fourier transforms in [PyTorch](https://pytorch.org), on the CPU or on
a CUDA GPU.

## Features

- **Hard-sphere functionals** of fundamental measure theory: Rosenfeld (`RF`), White Bear (`WBI`) and White Bear
  mark II (`WBII`), and their antisymmetrized versions (`aRF`, `aWBI`, `aWBII`).
- **Attractive part of the Lennard-Jones interaction**: mean-field (`MFA`), weighted density (`WDA`) and modified
  mean-field (`MMFA`) approximations, combined with a hard-sphere functional as in `functional='WBI+MMFA'`.
- **Bulk equations of state**: Johnson-Zollweg-Gubbins (`JZG`) for the full LJ fluid, with corrections for the
  truncated potential, and PeTS for the LJ fluid truncated and shifted at $2.5\sigma$. Vapor-liquid coexistence,
  spinodals and critical point.
- **Solvers**: Picard, Anderson mixing and FIRE/ABC-FIRE minimization, in the grand canonical ensemble or at a fixed
  number of particles.
- **Applications** in the examples: phase diagrams, radial distribution functions by the test-particle method,
  adsorption in porous solids (MOFs, amorphous carbons), vapor-liquid interfaces.

```{toctree}
:maxdepth: 2
:caption: Getting started

installation
quickstart
user_guide/index
```

```{toctree}
:maxdepth: 1
:caption: Examples

Phase diagram of the LJ fluid <examples/Example1-Phasediagram>
Hard-sphere fluid near a hard wall <examples/Example2-HSfluid-Hardwall3D>
LJ fluid near a hard wall and in a slit pore <examples/Example3-LJfluid-Hardwall3D>
Radial distribution function: 3D and radial solvers <examples/Example4-RadialDistributionFunction>
Adsorption of methane in MOF-5 <examples/Example5-Adsorption3D_CH4_on_MOFs>
Adsorption of methane in an amorphous carbon <examples/Example6-Adsorption3D_CH4_on_aCarbon_Bathia>
Planar vapor-liquid interface <examples/Example7-LJfluid-VaporLiquidInterface>
```

```{toctree}
:maxdepth: 2
:caption: Theory

theory/index
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
references
```

## Citing PyDFTlj

If you use PyDFTlj in your work, please cite:

> E. do A. Soares, A. G. Barreto and F. W. Tavares, *Classical density functional theory reveals structural information
> of H2 and CH4 fluids adsorbed in MOF-5*, Fluid Phase Equilibria **574**, 113887 (2023).
> [doi:10.1016/j.fluid.2023.113887](https://doi.org/10.1016/j.fluid.2023.113887)

```bibtex
@article{Soares2023,
  author  = {Soares, Elvis do A and Barreto, Amaro G and Tavares, Frederico W},
  title   = {Classical density functional theory reveals structural information of H2 and CH4 fluids adsorbed in MOF-5},
  journal = {Fluid Phase Equilibria},
  volume  = {574},
  pages   = {113887},
  year    = {2023},
  doi     = {10.1016/j.fluid.2023.113887}
}
```

The source code is on [GitHub](https://github.com/elvissoares/PyDFTlj).
