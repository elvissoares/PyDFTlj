# Installation

PyDFTlj requires Python 3.9 or later. Its dependencies are NumPy, SciPy, pandas, Matplotlib, SciencePlots and PyTorch.

## From PyPI

```sh
pip install pydftlj
```

The current PyPI release is 1.0.5, which includes the radial solver.

## From the source

```sh
git clone https://github.com/elvissoares/PyDFTlj
cd PyDFTlj
pip install -e .
```

Installing from the source gives the development version. The `-e` (editable) flag makes changes to the local source take effect without reinstalling.

## GPU support

The 3D solver runs on a CUDA GPU when PyTorch is installed with CUDA support; see the
[PyTorch installation guide](https://pytorch.org/get-started/locally/) for the command that matches your system. The
device is chosen when the solver is created:

```python
from pydftlj.dft import DFT
dft = DFT(functional='WBI+MMFA', device='cuda')   # falls back to the CPU, with a warning, if CUDA is not available
```

The radial solver works in one dimension and runs on the CPU by default (`device='cpu'`), where it is already fast.

## Optional packages

- The adsorption examples read crystal structures with [ASE](https://ase-lib.org/) (`pip install ase`).
- The data of the examples are CSV files in `examples/data`, read with `pandas.read_csv(path, comment="#")`; the lines starting with `#` describe each file and its source.
- The notebooks need [Jupyter](https://jupyter.org/) (`pip install jupyter`), which is not a dependency of PyDFTlj.

## Running the examples

The example notebooks are not part of the PyPI package. If you installed PyDFTlj with `pip install pydftlj`, download the
`examples/` folder from the [repository](https://github.com/elvissoares/PyDFTlj), by cloning it or as a
[ZIP archive](https://github.com/elvissoares/PyDFTlj/archive/refs/heads/master.zip), and run the notebooks from inside
that folder: they read their data, structures and parameters through relative paths (`data/`, `structures/`,
`parameters/`).

## Running the tests

```sh
pip install pytest
python -m pytest tests/
```

## Building this documentation

```sh
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```

The pages are written in Markdown (MyST). The example notebooks are copied from `examples/` at build time and rendered
with their saved outputs; they are not executed during the build.
