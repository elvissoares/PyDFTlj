# Hard spheres: fundamental measure theory

The hard-sphere contribution uses fundamental measure theory (FMT) [Rosenfeld 1989; Roth 2010]. The free energy is a
local function of weighted densities,

$$
\beta F_{hs}[\rho] = \int \Phi\left(\{n_\alpha(\boldsymbol{r})\}\right) d\boldsymbol{r},
\qquad
n_\alpha(\boldsymbol{r}) = \int \rho(\boldsymbol{r}')\,w_\alpha(\boldsymbol{r} - \boldsymbol{r}')\,d\boldsymbol{r}',
$$

with the weight functions of a sphere of radius $R = d/2$:

$$
w_3 = \Theta(R - r),\quad
w_2 = \delta(R - r),\quad
w_1 = \frac{w_2}{4\pi R},\quad
w_0 = \frac{w_2}{4\pi R^2},\quad
\boldsymbol{w}_{2} = \frac{\boldsymbol{r}}{r}\,\delta(R - r),\quad
\boldsymbol{w}_{1} = \frac{\boldsymbol{w}_{2}}{4\pi R}.
$$

In Fourier space, $\hat w_3(k) = \frac{4\pi}{k^3}\left[\sin(kR) - kR\cos(kR)\right]$,
$\hat w_2(k) = 4\pi R^2\,\frac{\sin(kR)}{kR}$ and $\hat{\boldsymbol{w}}_2 = -i\boldsymbol{k}\,\hat w_3$, so that
$\boldsymbol{n}_2 = -\nabla n_3$.

## Free-energy density

All the functionals share the form

$$
\Phi = \phi_1(n_3)\,n_0 + \phi_2(n_3)\left(n_1 n_2 - \boldsymbol{n}_1\cdot\boldsymbol{n}_2\right)
+ \phi_3(n_3)\left(n_2^3 - 3 n_2\,\boldsymbol{n}_2\cdot\boldsymbol{n}_2\right),
\qquad \phi_1 = -\ln(1 - n_3),
$$

and differ in $\phi_2$ and $\phi_3$:

| `functional` | $\phi_2(n_3)$ | $\phi_3(n_3)$ | Bulk limit |
|---|---|---|---|
| `RF` (Rosenfeld, 1989) | $\dfrac{1}{1 - n_3}$ | $\dfrac{1}{24\pi(1 - n_3)^2}$ | Percus-Yevick (compressibility) |
| `WBI` (Yu & Wu, 2002; Roth et al., 2002) | $\dfrac{1}{1 - n_3}$ | $\dfrac{n_3 + (1 - n_3)^2\ln(1 - n_3)}{36\pi n_3^2 (1 - n_3)^2}$ | Carnahan-Starling |
| `WBII` (Hansen-Goos & Roth, 2006) | $\dfrac{(5 - n_3)n_3 + 2(1 - n_3)\ln(1 - n_3)}{3 n_3 (1 - n_3)}$ | $-\dfrac{2\left[n_3 + (n_3 - 3)n_3^2 + (1 - n_3)^2\ln(1 - n_3)\right]}{72\pi n_3^2 (1 - n_3)^2}$ | Carnahan-Starling |

The antisymmetrized versions `aRF`, `aWBI` and `aWBII` replace the cubic term by
$\phi_3(n_3)\,n_2^3 (1 - \xi)^3$ with $\xi = \boldsymbol{n}_2\cdot\boldsymbol{n}_2/n_2^2$, a form that improves
the behavior of the functional in strong confinement (dimensional crossover). The bulk limit is unchanged.

## Hard-sphere diameter

For pure hard spheres (`functional='WBI'` and the others without `+`), $d = \sigma$. With an attractive part, $d$ is
the Barker-Henderson diameter of the LJ potential, from the fit

$$
\frac{d}{\sigma} = \frac{1 + 0.2977\,T^*}{1 + 0.33163\,T^* + 1.0477\times 10^{-3}\,T^{*2}},
\qquad T^* = \frac{k_BT}{\epsilon},
$$

or, with `eos='PeTS'` and the `WDA` or `MMFA` functionals, the diameter of the PeTS equation of state,
$d = \sigma\left[1 - c_1\exp(-c_2\epsilon/k_BT)\right]$.

## References

- Y. Rosenfeld, Phys. Rev. Lett. **63**, 980 (1989). <https://doi.org/10.1103/PhysRevLett.63.980>
- Y.-X. Yu and J. Wu, J. Chem. Phys. **117**, 10156 (2002). <https://doi.org/10.1063/1.1520530>
- R. Roth, R. Evans, A. Lang and G. Kahl, J. Phys.: Condens. Matter **14**, 12063 (2002).
  <https://doi.org/10.1088/0953-8984/14/46/313>
- H. Hansen-Goos and R. Roth, J. Phys.: Condens. Matter **18**, 8413 (2006).
  <https://doi.org/10.1088/0953-8984/18/37/002>
- R. Roth, J. Phys.: Condens. Matter **22**, 063102 (2010). <https://doi.org/10.1088/0953-8984/22/6/063102>
