"""Sphinx configuration of the PyDFTlj documentation.

Build locally with:  sphinx-build -b html docs docs/_build/html
"""
import re
import shutil
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
sys.path.insert(0, str(ROOT))   # document the source tree without installing the package (and torch)

# -- Project information -------------------------------------------------------------------------------------------
project = 'PyDFTlj'
author = 'Elvis do A. Soares'
copyright = '2023-2026, Elvis do A. Soares'
_match = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / 'pyproject.toml').read_text(), re.M)
release = _match.group(1) if _match else ''
version = release

# -- Example notebooks ---------------------------------------------------------------------------------------------
# The notebooks live in examples/; they are copied here at build time and rendered with their saved outputs
# (they are never executed during the build: several need a GPU and minutes of run time).
EXAMPLES = [
    'Example1-Phasediagram.ipynb',
    'Example2-HSfluid-Hardwall3D.ipynb',
    'Example3-LJfluid-Hardwall3D.ipynb',
    'Example4-RadialDistributionFunction.ipynb',
    'Example5-Adsorption3D_CH4_on_MOFs.ipynb',
    'Example6-Adsorption3D_CH4_on_aCarbon_Bhatia.ipynb',
    'Example7-LJfluid-VaporLiquidInterface.ipynb',
]
(DOCS / 'examples').mkdir(exist_ok=True)
for name in EXAMPLES:
    shutil.copy2(ROOT / 'examples' / name, DOCS / 'examples' / name)

# -- General configuration -----------------------------------------------------------------------------------------
extensions = [
    'myst_nb',                  # Markdown pages (MyST) and Jupyter notebooks
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
    'sphinx_copybutton',
]
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', '**.ipynb_checkpoints']
source_suffix = {'.rst': 'restructuredtext', '.md': 'myst-nb', '.ipynb': 'myst-nb'}

myst_enable_extensions = ['dollarmath', 'amsmath', 'colon_fence', 'deflist']
myst_heading_anchors = 3
nb_execution_mode = 'off'
nb_merge_streams = True

# torch is not installed on Read the Docs (the CUDA wheels are too large for the build): when missing, it is mocked
try:
    import torch  # noqa: F401
    autodoc_mock_imports = []
except ImportError:
    autodoc_mock_imports = ['torch']
autodoc_member_order = 'bysource'
autodoc_default_options = {'members': True, 'undoc-members': True, 'show-inheritance': True, 'inherited-members': True}
autodoc_typehints = 'description'

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'torch': ('https://docs.pytorch.org/docs/stable/', None),
}

# linkcheck: the anchors of the PyTorch pages (e.g. #torch.Tensor) are not found in their HTML, although the pages exist
linkcheck_anchors_ignore_for_url = [r'https://docs\.pytorch\.org/.*']

# -- HTML output -----------------------------------------------------------------------------------------------------
html_theme = 'furo'
html_title = f'PyDFTlj {release}'
html_static_path = ['_static']
