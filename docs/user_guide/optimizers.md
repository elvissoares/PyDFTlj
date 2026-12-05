# Optimizers

The equilibrium profile is found by an optimizer from {mod}`pydftlj.optimizer`, created by name:

```python
from pydftlj.optimizer import Optimizer
opt = Optimizer.create('anderson', dft, alpha=0.1, history_size=5, atol=1e-8, rtol=1e-6, max_iter=2000)
error, niter = opt.run()
print(opt.converged, opt.Niter, opt.error)
```

| Name | Method | When to use |
|---|---|---|
| `'anderson'` | Anderson mixing of the Picard iteration | Default choice: fastest in most cases (fluids at walls, in pores, around a test particle). |
| `'picard'` | Simple mixing, `state += alpha*force` | Robust but slow; a fallback with small `alpha`. |
| `'fire'` | FIRE minimization (`mode='abc-fire'` for ABC-FIRE) | Damped-dynamics minimization of the energy; an alternative when the mixing methods oscillate or diverge. |

## Parameters

- `alpha`: mixing parameter (Picard step). Typical values 0.05-0.2; reduce it when the iteration diverges, e.g. at
  high densities.
- `history_size` (Anderson): number of previous steps combined, typically 5-8. The memory cost is about
  `2*(history_size + 1)` copies of the active part of the density field, which matters for large 3D grids in double precision.
- `regularization` (Anderson): Tikhonov regularization of the mixing coefficients, relative to the mean square of the
  residual differences (default `1e-8`).
- `start_iteration` (Anderson): Picard iterations before the acceleration starts.
- `max_growth`, `max_backtracks`, `max_rejections` (Anderson): parameters of the step safeguard described below
  (defaults `1e6`, `20` and `5`).
- `mode`, `dt`, `dt_max`, `dt_min`, `Ndelay`, `finc`, `fdec`, `fa`, `Nnegmax` (FIRE): `mode='fire'` (Bitzek et al.) or
  `'abc-fire'` (Echeverri Restrepo and Andric); initial time step `dt` (default `0.02`) bounded by `dt_max` and `dt_min`
  (defaults `10*dt` and `0.02*dt`); after `Ndelay` iterations with positive power (default `5`) the time step grows by
  `finc` (default `1.1`) and `alpha` is reduced by `fa` (default `0.99`); at negative power the time step is reduced by
  `fdec` (default `0.5`), `alpha` returns to its initial value and the velocity is reset. When the number of consecutive
  iterations with negative power exceeds `Nnegmax` (default `2000`) the run stops as not converged. For FIRE, `alpha` (default `0.15`) is the initial mixing of the velocity with the
  force direction, not a Picard step.
- `track_energy`: evaluate the energy at every iteration, so that `opt.energy_log` is complete (default `False`, see
  below).
- `atol`, `rtol`: the run converges when the RMS of `force/(atol + rtol*|ln rho|)` over the active points is below 1
  (`atol > 0`, `rtol >= 0`).
  For comparisons between solvers or interfacial properties use tight values (e.g. `atol=1e-8`, `rtol=1e-6`) in
  double precision; single precision has a round-off floor.
- `max_iter`, `log_to_file`, `log_filename`: iteration limit and a per-iteration log file. `run(verbose=True)` prints
  the progress. The former names `output_log` and `logoutput` still work, with a `DeprecationWarning`.
- A run that cannot go on stops as not converged, without an exception, and gives the reason in `opt.stop_reason`:
  Anderson after `max_rejections` consecutive rejected steps, FIRE after `Nnegmax` consecutive iterations with negative
  power.

The algorithms use only the residual `compute_force()`, computed once per iteration. The energy is only logged: by
default it is evaluated at the iterations printed or written to the log file and at the last one, and the other entries
of `opt.energy_log` are `nan`. With `track_energy=True` the energy is evaluated at every iteration and `opt.energy_log` is
complete (the cost is that of the free-energy densities, without extra Fourier transforms). In the same way, `DFT` and `RadialDFT` compute the free energies and the grand potential
(`F`, `Fexc`, `Omega`, ...) only when they are accessed after an update.

## Anderson step safeguard

The Anderson extrapolation is not bounded by `alpha`. Far from convergence, for example when the pressure of an isotherm
jumps in a strongly adsorbing solid, it can propose a state where the residual is not finite (in the DFT, a weighted density
`n3 >= 1`) or is many orders of magnitude larger than the current one, from where the iteration does not recover. Each step
is therefore checked:

1. A step is rejected when the residual at the proposed state is not finite, or when its norm over the active points
   exceeds `max_growth` times the current one. With `max_growth=float('inf')` only non-finite residuals are rejected.
2. After a rejection the state goes back to the current one, the history is cleared and a Picard step `alpha*force` is
   taken instead, halved until it passes the same check (at most `max_backtracks` halvings).
3. After `max_rejections` consecutive rejected steps the run stops as not converged, with
   `opt.stop_reason = 'N consecutive rejected steps (alpha too large)'`. At this point `alpha` is too large for the
   system. The halved Picard steps, without acceleration, would only delay the failure, so it is cheaper to start
   again with a smaller `alpha`. `DFT.calculate_isotherm` does this automatically: it tries `alpha = 0.6`, `0.1` and
   `0.01` in sequence.

When no step is rejected the iteration is the same as without the safeguard, and each iteration still evaluates the
residual once. The number of rejected steps is in `opt.rejected_steps` and in the per-iteration log (`rejected=N`).
A run that stops by the safeguard leaves a state with a finite residual, so it can be continued with a smaller `alpha`:

```python
opt = Optimizer.create('anderson', dft, alpha=0.6)
opt.run()
if not opt.converged:
    print(opt.stop_reason, opt.rejected_steps)
    opt.reset()
    opt.set_solver_parameters(alpha=0.1)
    opt.run()
```

`opt.reset()` clears the counters and the history without touching the density, so that the same optimizer can be
reused for a sequence of states (as in `DFT.calculate_isotherm`). `opt.set_solver_parameters(alpha=...)` changes the
parameters and rejects misspelled names.

## Custom systems and algorithms

Any object with `state`, `allowed`, `compute_force()`, `compute_energy()` and `apply_update()` can be optimized.
New algorithms are registered by subclassing:

```python
class MyMethod(Optimizer, optimizer_name='mymethod'):
    def step(self):
        ...
```
