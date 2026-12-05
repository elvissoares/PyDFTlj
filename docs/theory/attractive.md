# Attractive part of the Lennard-Jones interaction

The LJ potential is $u_{LJ}(r) = 4\epsilon\left[(\sigma/r)^{12} - (\sigma/r)^{6}\right]$, optionally truncated at
$r_c$ (`cut_off`) and shifted to zero there (`shift_cutoff=True`). Its repulsive part is represented by hard spheres
of diameter $d$ ([](fmt)); the attractive part enters through one of three functionals, selected by the suffix of
`functional`.

## Mean-field approximation (`+MFA`)

$$
F_{att}^{MFA}[\rho] = \frac{1}{2}\iint \rho(\boldsymbol{r})\,\rho(\boldsymbol{r}')\,u_{att}(|\boldsymbol{r} - \boldsymbol{r}'|)\,d\boldsymbol{r}\,d\boldsymbol{r}',
$$

with the Weeks-Chandler-Andersen (WCA) split: $u_{att} = -\epsilon$ for $r < 2^{1/6}\sigma$ and $u_{LJ}$ beyond. The
bulk limit is the van der Waals term $\frac{1}{2}a\rho^2$, with $a = \hat u_{att}(0)$. `MFA` always uses the two-Yukawa
representation of the potential (below).

## Weighted density approximation (`+WDA`)

Following Shen et al. (2013) and Sauer & Gross (2017),

$$
F_{att}^{WDA}[\rho] = \int \left[f_{EoS}(\bar\rho) - f_{HS}(\bar\rho)\right] d\boldsymbol{r},
\qquad
\bar\rho(\boldsymbol{r}) = \frac{3}{4\pi(\psi d)^3}\int_{|\boldsymbol{r}' - \boldsymbol{r}| < \psi d} \rho(\boldsymbol{r}')\,d\boldsymbol{r}',
$$

where $f_{EoS}$ is the excess free-energy density of the LJ equation of state and $f_{HS}$ that of the hard-sphere
reference of the FMT functional, so that the bulk limit is exactly the equation of state. The radius of the weight is
$\psi d$ with $\psi = 1.3862$ (Sauer & Gross, 2017), or $\psi = 1.21$ with `eos='PeTS'` (Heier et al., 2018); it can
be changed with the `psi` option.

## Modified mean-field approximation (`+MMFA`)

The `MMFA` functional (Soares et al., 2021, 2023) combines the mean-field term, which carries the long-range structure
of the potential, with a local correlation correction:

$$
F_{att}^{MMFA}[\rho] = \frac{1}{2}\iint \rho(\boldsymbol{r})\,\rho(\boldsymbol{r}')\,u_{att}(|\boldsymbol{r} - \boldsymbol{r}'|)\,d\boldsymbol{r}\,d\boldsymbol{r}'
+ \int \left[f_{EoS}(\bar\rho) - f_{HS}(\bar\rho) - \frac{1}{2}a\,\bar\rho^2\right] d\boldsymbol{r},
$$

with the Barker-Henderson split ($u_{att} = 0$ for $r < \sigma$, $u_{LJ}$ beyond), $a = \hat u_{att}(0)$ of the kernel
in use, and $\bar\rho$ the average of the density over a sphere of radius $d$. The mean-field term and the subtracted
$\frac{1}{2}a\bar\rho^2$ cancel for a uniform fluid, so the bulk limit is again exactly the equation of state.

## Fourier transform of the attractive potential (`kernel`)

- `kernel='quadrature'` (default, `MMFA` only): radial quadrature of the BH-split potential, a composite 4-point
  Gauss-Legendre rule with panels of $0.01\sigma$. The value at $k = 0$ is analytic. Without a cut-off the quadrature
  goes up to $10\sigma$ and the $-4\epsilon(\sigma/r)^6$ tail beyond is transformed analytically. This kernel never
  carries the Lanczos factor.
- `kernel='yukawa'`: analytic transform of a two-Yukawa representation of the potential, with the BH split (`MMFA`)
  or the WCA split (`MFA`).

## Equation of state (`eos`)

The `WDA` and `MMFA` functionals need the excess free energy of the bulk LJ fluid:

| `eos` | Equation of state |
|---|---|
| `'JZG'` (default) | MBWR equation of state of the full LJ fluid, parameters of Johnson, Zollweg and Gubbins (1993). With a cut-off, only the inhomogeneous part of the functional feels it. |
| `'JZG-Johnson'` | JZG plus the mean-field correction $\delta\rho^2$ for the cut (and shifted) potential, with the shift counted from $r = 0$, as proposed by Johnson et al. |
| `'JZG-BH'` | JZG plus the mean-field correction with the shift counted from $r = \sigma$, the bulk limit of `MMFA` when only the mean-field term is cut. |
| `'PeTS'` | PeTS equation of state of the LJ fluid truncated and shifted at $2.5\sigma$ (Heier et al., 2018), with its own hard-sphere diameter. |

With a cut-off, `'JZG-Johnson'`, `'JZG-BH'` and `'PeTS'` make the bulk limit of the functional the equation of state of
the cut fluid. The classes are documented in {mod}`pydftlj.eos`.

## References

- E. Sauer and J. Gross, Ind. Eng. Chem. Res. **56**, 4119 (2017). <https://doi.org/10.1021/acs.iecr.6b04551>
- G. Shen, X. Ji and X. Lu, J. Chem. Phys. **138**, 224706 (2013). <https://doi.org/10.1063/1.4808160>
- E. do A. Soares, A. G. Barreto and F. W. Tavares, Fluid Phase Equilib. **542-543**, 113095 (2021).
  <https://doi.org/10.1016/j.fluid.2021.113095>
- E. do A. Soares, A. G. Barreto and F. W. Tavares, Fluid Phase Equilib. **574**, 113887 (2023).
  <https://doi.org/10.1016/j.fluid.2023.113887>
- J. K. Johnson, J. A. Zollweg and K. E. Gubbins, Mol. Phys. **78**, 591 (1993).
  <https://doi.org/10.1080/00268979300100411>
- M. Heier, S. Stephan, J. Liu, W. G. Chapman, H. Hasse and K. Langenbach, Mol. Phys. **116**, 2083 (2018).
  <https://doi.org/10.1080/00268976.2018.1447153>
