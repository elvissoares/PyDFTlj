"""Tests of the Anderson mixing step (pydftlj/optimizer.py).

The least-squares problem of the Anderson step is now solved through its m x m normal equations, instead of the
QR-based torch.linalg.lstsq of the tall N x m matrix (kept in tests/optimizer_old.py). Both minimize
|| delta_force @ c - force ||^2 + lambda ||c||^2 with the same lambda, so the increments must agree.

Run with:  python -m pytest tests/test_optimizer.py
"""
import numpy as np
import pytest
import torch

from pydftlj import optimizer as new
import optimizer_old as old   # reference implementation, kept next to the tests


class _System:
    "Minimal object for the constructors; the increment itself only uses the stored history."
    def __init__(self, n, dtype):
        self.state = torch.zeros(n, dtype=dtype)
        self.allowed = torch.ones(n, dtype=torch.bool)


def _increments(n, m, regularization, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = [torch.randn(n, generator=g, dtype=torch.float64).to(dtype) for _ in range(m + 1)]
    f = [torch.randn(n, generator=g, dtype=torch.float64).to(dtype) for _ in range(m + 1)]
    out = []
    for module in (new, old):
        opt = module.Optimizer.create('anderson', _System(n, dtype), alpha=0.1, history_size=m,
                                      regularization=regularization)
        opt._x_history = [v.clone() for v in x]
        opt._force_history = [v.clone() for v in f]
        out.append(opt._compute_anderson_increment(f[-1].clone()))
    return out


@pytest.mark.parametrize('m', [1, 3, 6])
@pytest.mark.parametrize('regularization', [0.0, 1e-8, 1e-2])
def test_increment_matches_lstsq_double(m, regularization):
    """Double precision: same increment as the lstsq of the augmented system, to 1e-10 relative."""
    a, b = _increments(5000, m, regularization, torch.float64)
    assert float((a - b).abs().max()) < 1e-10*float(b.abs().max())


@pytest.mark.parametrize('m', [1, 5])
def test_increment_matches_lstsq_single(m):
    """Single precision: agreement to the round-off of float32 (dot products are accumulated in double)."""
    a, b = _increments(5000, m, 1e-8, torch.float32)
    assert a.dtype == torch.float32
    assert float((a - b).abs().max()) < 1e-4*float(b.abs().max())


def test_radial_solution_unchanged():
    """The radial test-particle problem (WBI+MMFA, kT = 2.888, rho_b = 0.85, LJ test particle) converges to the same
    profile with both implementations, in a similar number of iterations."""
    from pydftlj.radial import RadialDFT

    def lj(r):
        r = np.maximum(r, 1e-3)
        return np.where(r > 5, 0.0, np.minimum(4*(r**-12 - r**-6), 1e10))

    results = []
    for module in (new, old):
        d = RadialDFT('WBI+MMFA', verbose=False)
        d.set_fluid_properties(cut_off=5.0)
        d.set_geometry(12.0, 0.025)
        d.set_external_potential(lj(d.r[:d.Nr].numpy()))
        d.set_temperature(2.888)
        d.set_bulk_density(0.85)
        d.set_initial_condition('idealgas')
        opt = module.Optimizer.create('anderson', d, alpha=0.1, history_size=5, regularization=1e-8,
                                      start_iteration=2, atol=1e-10, rtol=1e-8, max_iter=2000)
        opt.run()
        assert opt.converged
        results.append((d.rho.clone(), opt.Niter))
    (rho_new, it_new), (rho_old, it_old) = results
    assert float(((rho_new - rho_old)/rho_old).abs().max()) < 1e-7
    assert abs(it_new - it_old) <= 5


# ---------------------------------------------------------------------------------------------------------------------
# Performance changes of 2026-12-05: incremental Anderson history, residual computed once per iteration, energy
# evaluated only when logged.
# ---------------------------------------------------------------------------------------------------------------------

def test_incremental_history_gives_reference_increment():
    """The incremental history (new Gram row per iteration) gives the increment of the reference implementation, which
    recomputes all differences and dot products, also after the oldest pairs are dropped. The two sum the dot products in
    different orders and torch reductions are not bitwise reproducible between runs, so the agreement is to round-off
    (observed: up to 2e-15 relative), not bitwise."""
    g = torch.Generator().manual_seed(3)
    n, m = 3000, 4
    opt = new.Anderson(_System(n, torch.float64), alpha=0.1, history_size=m, regularization=1e-8)
    for k in range(12):
        x = torch.randn(n, generator=g, dtype=torch.float64)
        f = torch.randn(n, generator=g, dtype=torch.float64)
        opt._update_history(x, f)
        opt._x_history.append(x.clone())
        opt._force_history.append(f.clone())
        if len(opt._x_history) > m + 1:
            opt._x_history.pop(0)
            opt._force_history.pop(0)
        if k >= 1:
            a, b = opt._incremental_anderson_increment(f), opt._compute_anderson_increment(f)
            assert float((a - b).abs().max()) < 1e-12*float(b.abs().max())
    assert len(opt._delta_force) == m and opt._gram.shape == (m, m)


class _Quadratic:
    "Residual -A (x - x*) of a quadratic energy; counts the calls of compute_force and compute_energy."
    def __init__(self, n=50):
        g = torch.Generator().manual_seed(1)
        self.diag = 0.5 + torch.rand(n, generator=g, dtype=torch.float64)
        self.target = torch.randn(n, generator=g, dtype=torch.float64)
        self.state = torch.zeros(n, dtype=torch.float64)
        self.allowed = torch.ones(n, dtype=torch.bool)
        self.forces = self.energies = 0

    def compute_force(self):
        self.forces += 1
        return -self.diag*(self.state - self.target)

    def compute_energy(self):
        self.energies += 1
        return 0.5*torch.sum(self.diag*(self.state - self.target)**2)

    def apply_update(self):
        pass


@pytest.mark.parametrize('name, kwargs', [('picard', dict(alpha=0.5)), ('anderson', dict(alpha=0.5, history_size=4)),
                                          ('fire', dict(mode='abc-fire', alpha=0.1, dt=0.1))])
def test_one_residual_per_iteration_and_lazy_energy(name, kwargs):
    """Each iteration computes the residual once (step() reuses the one computed for the error), and without logging the
    energy is evaluated only at the last iteration; energy_log holds nan for the other iterations."""
    system = _Quadratic()
    opt = new.Optimizer.create(name, system, atol=1e-10, rtol=1e-8, max_iter=500, **kwargs)
    opt.run()
    assert opt.converged
    assert system.forces == opt.Niter + 1          # one per iteration, plus the first step
    assert system.energies == 1
    assert len(opt.energy_log) == opt.Niter and np.isfinite(opt.energy_log[-1])
    assert all(np.isnan(e) for e in opt.energy_log[:-1])


def test_energy_logged_when_writing_a_log_file(tmp_path):
    """With output_log=True every iteration is written to the file, so the energy is evaluated at every iteration."""
    system = _Quadratic()
    opt = new.Optimizer.create('anderson', system, alpha=0.5, atol=1e-10, rtol=1e-8, output_log=True,
                               log_filename=tmp_path/'opt.log')
    opt.run()
    assert system.energies == opt.Niter
    assert np.all(np.isfinite(opt.energy_log))
    lines = (tmp_path/'opt.log').read_text().splitlines()
    assert sum(1 for line in lines if line.strip().split(' | ')[0].strip().isdigit()) == opt.Niter


class _Barrier(_Quadratic):
    "Quadratic residual that is not finite beyond a barrier (like the DFT residual when n3 >= 1)."
    def __init__(self, barrier, n=50):
        super().__init__(n)
        self.target = 0.9*barrier*torch.rand(len(self.target), generator=torch.Generator().manual_seed(2), dtype=torch.float64)
        self.barrier = barrier
        self.finite_states = True

    def compute_force(self):
        force = super().compute_force()
        if bool((self.state >= self.barrier).any()):
            return torch.full_like(force, float('nan'))
        return force


class _Wall(_Quadratic):
    """Convex residual -D (exp(4x) - exp(4x*)), stiff like the DFT one (the Picard step converges only for small alpha).
    Beyond a barrier the residual is not finite (``mode='nan'``, like the DFT residual when n3 >= 1) or finite but
    multiplied by 1e12 (``mode='huge'``, a state from where the iteration does not recover)."""
    def __init__(self, barrier, mode, n=50):
        super().__init__(n)
        self.target = 0.9*barrier*torch.rand(n, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
        self.barrier = barrier
        self.mode = mode

    def compute_force(self):
        self.forces += 1
        force = -self.diag*(torch.exp(4*self.state) - torch.exp(4*self.target))
        if bool((self.state >= self.barrier).any()):
            return torch.full_like(force, float('nan')) if self.mode == 'nan' else 1e12*force
        return force

    def state_error_bound(self, atol, rtol):
        """Largest |x - x*| allowed by the convergence criterion: RMS(f/(atol + rtol|x|)) < 1 gives
        |f_i| < sqrt(n)(atol + rtol|x_i|), and |f_i| >= 4 D_i exp(4 min(x_i, x*_i)) |x_i - x*_i| (mean value theorem)."""
        x, xs = self.state, self.target
        slope = 4*self.diag*torch.exp(4*torch.minimum(x, xs))
        return np.sqrt(len(x))*(atol + rtol*x.abs())/slope


@pytest.mark.parametrize('mode', ['nan', 'huge'])
def test_anderson_rejects_bad_steps(mode):
    """With alpha = 0.02 the first Anderson extrapolation (iteration 2) crosses the barrier. The step is undone and
    replaced by halved Picard steps, and the run converges to the solution instead of stopping at a non-finite or
    exploded residual."""
    atol, rtol = 1e-10, 1e-8
    system = _Wall(barrier=1.0, mode=mode)
    opt = new.Optimizer.create('anderson', system, alpha=0.02, history_size=6, atol=atol, rtol=rtol, max_iter=500)
    opt.run()
    assert opt.converged, opt.stop_reason
    assert opt.rejected_steps >= 1
    assert all(np.isfinite(opt.error_log))
    assert bool(((system.state - system.target).abs() <= system.state_error_bound(atol, rtol)).all())


def test_growth_criterion_is_needed():
    """Control for the 'huge' case above: with max_growth = inf only non-finite residuals are rejected, the exploded state
    is accepted and the run fails."""
    system = _Wall(barrier=1.0, mode='huge')
    opt = new.Optimizer.create('anderson', system, alpha=0.02, history_size=6, atol=1e-10, rtol=1e-8, max_iter=500,
                               max_growth=float('inf'))
    opt.run()
    assert not opt.converged


@pytest.mark.parametrize('max_rejections', [3, 5])
def test_anderson_stops_after_consecutive_rejections(max_rejections):
    """With alpha = 0.2 every step crosses the barrier: the run stops as not converged after max_rejections consecutive
    rejected steps, at a state where the residual is finite. After reset() the same optimizer converges from there with a
    smaller alpha (what DFT.calculate_isotherm does)."""
    system = _Wall(barrier=1.0, mode='nan')
    opt = new.Optimizer.create('anderson', system, alpha=0.2, history_size=6, atol=1e-10, rtol=1e-8, max_iter=500,
                               max_rejections=max_rejections)
    opt.run()
    assert not opt.converged
    assert 'consecutive rejected steps' in opt.stop_reason
    assert opt.Niter == max_rejections and opt.rejected_steps == max_rejections
    assert np.isfinite(opt.error) and bool((system.state < system.barrier).all())
    opt.reset()
    opt.alpha = 0.02
    opt.run()
    assert opt.converged, opt.stop_reason


def test_anderson_without_rejections_is_unchanged():
    """Without non-finite residuals no step is rejected and each iteration evaluates the residual once."""
    system = _Barrier(barrier=1e9)
    opt = new.Optimizer.create('anderson', system, alpha=0.5, history_size=4, atol=1e-10, rtol=1e-8, max_iter=500)
    opt.run()
    assert opt.converged and opt.rejected_steps == 0
    assert system.forces == opt.Niter + 1
