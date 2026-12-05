# Theory

```{toctree}
:maxdepth: 1

fmt
attractive
numerics
```

## Grand potential and equilibrium

For a fluid at temperature $T$ and chemical potential $\mu$ in an external potential $V_{ext}(\boldsymbol{r})$, cDFT
writes the grand potential as a functional of the density profile,

$$
\Omega[\rho] = F_{id}[\rho] + F_{exc}[\rho] + \int \left[V_{ext}(\boldsymbol{r}) - \mu\right]\rho(\boldsymbol{r})\,d\boldsymbol{r},
$$

with the exact ideal-gas part

$$
\beta F_{id}[\rho] = \int \rho(\boldsymbol{r})\left[\ln\left(\rho(\boldsymbol{r})\Lambda^3\right) - 1\right] d\boldsymbol{r}.
$$

PyDFTlj sets the de Broglie wavelength $\Lambda = 1$ in the solvers, which shifts $\mu$ by a constant. The excess part
is split into a hard-sphere and an attractive contribution,

$$
F_{exc}[\rho] = F_{hs}[\rho] + F_{att}[\rho],
$$

described in [](fmt) and [](attractive). The equilibrium profile minimizes $\Omega$:

$$
\frac{\delta \Omega}{\delta \rho(\boldsymbol{r})} = 0
\quad\Longrightarrow\quad
\ln \rho(\boldsymbol{r}) = \beta\mu - \beta V_{ext}(\boldsymbol{r}) + c^{(1)}(\boldsymbol{r}),
\qquad
c^{(1)}(\boldsymbol{r}) = -\beta\,\frac{\delta F_{exc}}{\delta\rho(\boldsymbol{r})}.
$$

The solvers iterate on $\ln\rho$; the residual of this equation is what the optimizers drive to zero (see
[](numerics)).

## Bulk limit

For a uniform density $\rho_b$ every functional reduces to a bulk equation of state, which fixes the chemical potential
$\mu(\rho_b)$ and the pressure $p = \mu\rho_b - f(\rho_b)$ used by `set_bulk_density`. The `WDA` and `MMFA` functionals
are built so that this limit is exactly the chosen equation of state (`eos` option).

## Units

The solvers work in the units of `sigma` (lengths) and `epsilon` (energies, with $k_BT$ in the same unit). The
examples use reduced units, $\sigma = \epsilon = 1$, so that densities are $\rho\sigma^3$ and temperatures
$k_BT/\epsilon$. The adsorption examples use angstrom and kelvin ($\epsilon/k_B$).

## Ensembles

- **Grand canonical** (`set_bulk_density`): $\mu$ is that of a bulk fluid of density $\rho_b$.
- **Canonical** (`set_number_of_particles`, 3D solver): the number of particles is fixed and $\mu$ becomes the Lagrange
  multiplier of the constraint (Lutsko & Lam, 2018), with the density rescaled to $N$ after every update. At convergence
  the profile is a stationary point of $\Omega$ at this $\mu$; this is how critical bubbles and droplets, which are
  saddle points of $\Omega$, are found.
