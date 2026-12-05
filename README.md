# PyDFTlj

**Classical density functional theory (cDFT) for Lennard-Jones fluids in Python.**

PyDFTlj computes the equilibrium density profile $\rho(\boldsymbol{r})$ of a Lennard-Jones (LJ) fluid in an external
potential. The 3D solver works on periodic grids, with planar and slit geometries as special cases. An experimental
radial solver handles profiles with spherical symmetry, $\rho(r)$. The functionals are evaluated with fast Fourier
transforms in [PyTorch](https://pytorch.org), on the CPU or on a CUDA GPU.

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-%E2%89%A53.9-blue)

## Features

- **Hard-sphere functionals** from fundamental measure theory (FMT):
  - Rosenfeld (`RF`), White Bear (`WBI`) and White Bear mark II (`WBII`);
  - their antisymmetrized versions (`aRF`, `aWBI`, `aWBII`).
- **Attractive part of the LJ interaction**, added to a hard-sphere functional with a suffix, e.g. `functional='WBI+MMFA'`:
  - mean-field (`MFA`);
  - weighted-density (`WDA`);
  - modified mean-field (`MMFA`) approximations.
- **Bulk equations of state**:
  - Johnson-Zollweg-Gubbins (`JZG`) for the full LJ fluid, with variants for the truncated potential;
  - PeTS for the LJ fluid truncated and shifted at $2.5\sigma$;
  - vapor-liquid coexistence, spinodals and the critical point.
- **Solvers**:
  - `DFT` for 3D periodic grids, on CPU or GPU, in single or double precision;
  - `RadialDFT` (experimental) for spherical symmetry, using fast sine transforms in double precision.

  Both share the same functional through a common base class.
- **Optimizers**: Picard, Anderson mixing and FIRE/ABC-FIRE. Each works in the grand canonical ensemble, and the 3D solver also works at a fixed number of particles.

## Installation

PyDFTlj needs Python 3.9 or later and depends on NumPy, SciPy, pandas, Matplotlib, SciencePlots and PyTorch.

Install the release on PyPI:

```sh
pip install pydftlj
```

The PyPI release (1.0.5) matches this repository and includes the radial solver.

Or install from the source, to follow the development version:

```sh
git clone https://github.com/elvissoares/PyDFTlj
cd PyDFTlj
pip install -e .
```

To run on a GPU, install PyTorch with CUDA support (see the [PyTorch installation guide](https://pytorch.org/get-started/locally/)).

## Quick start

Here is a hard-sphere fluid between two hard walls, using the 3D solver in a planar geometry:

```python
import numpy as np
from pydftlj.dft import DFT
from pydftlj.optimizer import Optimizer

H = 8.0                                             # distance between the walls (units of sigma)
dft = DFT(functional='WBI', device='cpu', precision='double', lanczos=False)
dft.set_gridsize(0.01)
dft.set_fluid_properties(sigma=1.0)
dft.set_geometry(lengths=H)                        # a scalar length gives a planar geometry

x = dft.X                                           # grid coordinates, shape (Nx, 1, 1)
Vext = np.where((x < 0.5) | (x > H - 0.5), np.inf, 0.0)
dft.set_external_potential(Vext)                    # before set_temperature
dft.set_temperature(1.0)
dft.set_bulk_density(0.7)
dft.set_initial_condition(model='idealgas')

opt = Optimizer.create('anderson', dft, alpha=0.1, history_size=5, atol=1e-8, rtol=1e-6)
opt.run()
print(opt.converged, opt.Niter, dft.Omega)
```

Bulk thermodynamics of the LJ fluid:

```python
from pydftlj.eos import LJEOS

eos = LJEOS(sigma=1.0, epsilon=1.0)
rhoc, kTc, pc = eos.critical_point()
rhov, rhol, p, mu = eos.coexistence(1.0)            # coexisting vapor and liquid at kT = 1.0
```

The [quickstart](docs/quickstart.md) explains the order of the calls and includes an example of the radial solver.

## Examples

The notebooks in [`examples/`](examples) are saved with their outputs. They compare the cDFT results with the
simulation and experimental data in [`examples/data/`](examples/data), and every data file documents its source.

The examples are not part of the PyPI package. If you installed PyDFTlj with `pip install pydftlj`, download the
`examples/` folder (clone the repository or download it as a
[ZIP archive](https://github.com/elvissoares/PyDFTlj/archive/refs/heads/master.zip)) and run the notebooks from inside
that folder, since they read their data, structures and parameters through relative paths (`data/`, `structures/`,
`parameters/`). Jupyter is not a dependency of PyDFTlj (`pip install jupyter`), and the adsorption examples also need
[ASE](https://ase-lib.org/) (`pip install ase`).

| Notebook | Topic |
|---|---|
| [Example1-Phasediagram](examples/Example1-Phasediagram.ipynb) | Phase diagram of the LJ fluid from the equations of state |
| [Example2-HSfluid-Hardwall3D](examples/Example2-HSfluid-Hardwall3D.ipynb) | Hard-sphere fluid at a hard wall |
| [Example3-LJfluid-Hardwall3D](examples/Example3-LJfluid-Hardwall3D.ipynb) | LJ fluid at a hard wall and in slit pores |
| [Example4-RadialDistributionFunction](examples/Example4-RadialDistributionFunction.ipynb) | Radial distribution functions by the Percus test-particle method, comparing the 3D and radial solvers |
| [Example5-Adsorption3D_CH4_on_MOFs](examples/Example5-Adsorption3D_CH4_on_MOFs.ipynb) | Adsorption of methane in MOF-5 (IRMOF-1) |
| [Example6-Adsorption3D_CH4_on_aCarbon_Bhatia](examples/Example6-Adsorption3D_CH4_on_aCarbon_Bhatia.ipynb) | Adsorption of methane in amorphous carbons |
| [Example7-LJfluid-VaporLiquidInterface](examples/Example7-LJfluid-VaporLiquidInterface.ipynb) | Planar vapor-liquid interface and surface tension |

<p align="center">
  <img src="examples/figures/phasediagram_lennardjones.png" width="48%" alt="Phase diagram of the LJ fluid">
  <img src="examples/figures/lj-hardwall-T1.35.png" width="48%" alt="LJ fluid at a hard wall">
</p>

*Left: phase diagram of the LJ fluid from the JZG equation of state [7], compared with simulation data. Right: LJ fluid at
a hard wall at $T^* = 1.35$; symbols are MC data, lines are WBI with MFA, WDA and MMFA.*

<p align="center">
  <img src="examples/figures/lj-slitpore-steele-T1.2-rhob0.5925.png" width="48%" alt="LJ fluid in slit pores">
  <img src="examples/figures/CH4-MOF5-300K.png" width="48%" alt="Methane in MOF-5">
</p>

*Left: LJ fluid in Steele slit pores at $T^* = 1.2$ and $\rho^* = 0.5925$; symbols are MC data. Right: excess
adsorption of methane in MOF-5 at 300 K with the aWBI+MMFA functional, compared with experimental and GCMC data.*

## Theory in brief

At fixed temperature, volume and chemical potential $\mu$, the equilibrium profile minimizes the grand potential

$$\Omega[\rho] = F^{\mathrm{id}}[\rho] + F^{\mathrm{hs}}[\rho] + F^{\mathrm{att}}[\rho] + \int \left[V^{\mathrm{ext}}(\boldsymbol{r}) - \mu\right]\rho(\boldsymbol{r})\,d\boldsymbol{r}.$$

The terms of $\Omega$ are:

- $F^{\mathrm{id}}$, the exact ideal-gas term;
- $F^{\mathrm{hs}}$, the FMT functional of hard spheres with a temperature-dependent diameter;
- $F^{\mathrm{att}}$, the attractive part of the LJ potential.

With `WDA` and `MMFA`, the homogeneous limit of the functional is exactly the chosen bulk equation of state. The
[theory pages](docs/theory) give the formulas and the numerical details.

## Documentation

The documentation is online at [pydftlj.readthedocs.io](https://pydftlj.readthedocs.io/): `stable` follows the latest
release and `latest` follows the `master` branch. Its source (Sphinx with MyST) is in [`docs/`](docs); build it locally with

```sh
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```

To run the tests:

```sh
pip install pytest
python -m pytest tests/
```

## Citing PyDFTlj

If you use PyDFTlj in your work, please cite:

> E. do A. Soares, A. G. Barreto and F. W. Tavares, *Classical density functional theory reveals structural information
> of H2 and CH4 fluids adsorbed in MOF-5*, Fluid Phase Equilibria **574**, 113887 (2023).
> [doi:10.1016/j.fluid.2023.113887](https://doi.org/10.1016/j.fluid.2023.113887) ·
> [arXiv:2303.11384](https://arxiv.org/abs/2303.11384)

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

## References

1. Y. Rosenfeld, Phys. Rev. Lett. **63**, 980 (1989). https://doi.org/10.1103/PhysRevLett.63.980 (`RF`)
2. Y.-X. Yu and J. Wu, J. Chem. Phys. **117**, 10156 (2002). https://doi.org/10.1063/1.1520530 (`WBI`)
3. R. Roth, R. Evans, A. Lang and G. Kahl, J. Phys.: Condens. Matter **14**, 12063 (2002). https://doi.org/10.1088/0953-8984/14/46/313 (`WBI`)
4. H. Hansen-Goos and R. Roth, J. Phys.: Condens. Matter **18**, 8413 (2006). https://doi.org/10.1088/0953-8984/18/37/002 (`WBII`)
5. R. Roth, J. Phys.: Condens. Matter **22**, 063102 (2010). https://doi.org/10.1088/0953-8984/22/6/063102 (FMT review)
6. G. Shen, X. Ji and X. Lu, J. Chem. Phys. **138**, 224706 (2013). https://doi.org/10.1063/1.4808160 (`WDA`), and
   E. Sauer and J. Gross, Ind. Eng. Chem. Res. **56**, 4119 (2017). https://doi.org/10.1021/acs.iecr.6b04551 (`WDA`, $\psi = 1.3862$)
7. J. K. Johnson, J. A. Zollweg and K. E. Gubbins, Mol. Phys. **78**, 591 (1993). https://doi.org/10.1080/00268979300100411 (`JZG`)
8. M. Heier et al., Mol. Phys. **116**, 2083 (2018). https://doi.org/10.1080/00268976.2018.1447153 (`PeTS`)
9. Y. Tang and B. C.-Y. Lu, Fluid Phase Equilib. **190**, 149 (2001). https://doi.org/10.1016/S0378-3812(01)00600-8 (two-Yukawa representation)
10. E. do A. Soares, A. G. Barreto and F. W. Tavares, Fluid Phase Equilib. **574**, 113887 (2023). https://doi.org/10.1016/j.fluid.2023.113887 (`MMFA`)
11. J. F. Lutsko and J. Lam, Phys. Rev. E **98**, 012604 (2018). https://doi.org/10.1103/PhysRevE.98.012604 (canonical ensemble)

The [reference list](docs/references.md) in the documentation is complete.

## License and contact

PyDFTlj is distributed under the [GNU General Public License v3](LICENSE).

Elvis do A. Soares, Programa de Engenharia Química (PEQ/COPPE), Universidade Federal do Rio de Janeiro (UFRJ).
Contact: elvis@peq.coppe.ufrj.br. Bug reports: [GitHub issues](https://github.com/elvissoares/PyDFTlj/issues).
