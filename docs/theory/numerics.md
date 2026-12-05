# Numerical methods

## 3D solver: Fourier-space convolutions

{class}`pydftlj.dft.DFT` discretizes the density on a rectangular periodic grid of spacing $\delta$. Every weighted
density is a convolution, computed as a product in Fourier space,

$$
n_\alpha = \mathcal{F}^{-1}\left[\hat\rho(\boldsymbol{k})\,\hat w_\alpha(\boldsymbol{k})\right],
$$

with `torch.fft`, on the CPU or on a CUDA GPU. The one-body direct correlation function $c^{(1)}$ is assembled in
Fourier space in the same way, from the derivatives of the free-energy density with respect to the weighted
densities.

- **Planar geometry**: a scalar `lengths` in `set_geometry` gives one grid point along $y$ and $z$; the same code then
  solves a one-dimensional problem $\rho(x)$.
- **Lanczos factor** (`lanczos=True`): the weights are multiplied by
  $\prod_i \frac{\sin(k_i\delta)}{k_i\delta}$, which vanishes at the Nyquist wavenumber and damps the Gibbs
  oscillations of the discontinuous weights near walls and solids, with an error of order $\delta^2$. For free
  interfaces (planar vapor-liquid interface, bubbles, droplets) `lanczos=False` is recommended.
- **Precision**: `precision='single'` halves the memory; `precision='double'` is needed for tight tolerances and
  interfacial properties. Bulk properties are always computed in double precision.
- **Hard walls**: points where $\beta V_{ext} \ge 36.8$ are excluded (`allowed` mask) and keep a negligible density.

## Radial solver: sine transforms

{class}`pydftlj.radial.RadialDFT` treats profiles $\rho(r)$ on the grid $r_i = i\,\Delta r$. For a radial function the
3D Fourier transform reduces to a sine transform,

$$
\hat f(k) = \frac{4\pi}{k}\int_0^\infty r f(r)\sin(kr)\,dr,
\qquad
f(r) = \frac{1}{2\pi^2 r}\int_0^\infty k \hat f(k)\sin(kr)\,dk,
$$

evaluated with the type-I discrete sine transform on $k_j = j\pi/(M\Delta r)$. The weight functions are the same
functions of $|\boldsymbol{k}|$ as in the 3D solver.

- The density does not vanish at the end of the grid: only $\rho - \rho_b$ is transformed, and the uniform part
  enters through $\hat w_\alpha(0)$. Beyond the domain, a padding region at $\rho_b$ (by default twice the widest
  weight plus $\sigma$) keeps the periodic images of the transform away.
- The vector density has only a radial component, $n_{2r} = -dn_3/dr$, computed with an order-1 Hankel ($j_1$)
  transform. The forward and inverse transforms are discrete adjoints with the volume element $4\pi r^2\Delta r$, so
  $c^{(1)}$ is the exact derivative of the discrete free energy.
- $\Omega$ is reported as the excess grand potential $\Omega + pV$, which vanishes for the uniform fluid and obeys
  the Gibbs adsorption rule $\partial(\Omega + pV)/\partial\mu = -N_{exc}$.
- With discontinuities (hard cores, steps in $V_{ext}$) the profiles converge to first order in $\Delta r$; since the
  grid is one-dimensional, small spacings ($\Delta r = 10^{-3}\sigma$) are cheap.

## Residual and convergence

The state variable is $\ln\rho$ and the residual is

$$
F(\boldsymbol{r}) = -\left[\ln\rho(\boldsymbol{r}) - c^{(1)}(\boldsymbol{r}) - \beta\mu + \beta V_{ext}(\boldsymbol{r})\right],
$$

zero outside the allowed region. The optimizers ({mod}`pydftlj.optimizer`) stop when

$$
\text{error} = \sqrt{\frac{1}{N}\sum_i \left(\frac{F_i}{\text{atol} + \text{rtol}\,|\ln\rho_i|}\right)^2} < 1,
$$

with $N$ the number of active points and no volume weight.
