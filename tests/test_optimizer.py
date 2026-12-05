"""Tests of the optimizers (pydftlj/optimizer.py): the incremental Anderson history against the reference implementation
of the class (Anderson._compute_anderson_increment), the number of residual evaluations, the energy log, the safeguard
of the Anderson step, the tolerances and the stop of FIRE.

The comparison with the previous QR-based implementation (tests/optimizer_old.py) was removed with that file on
2026-12-05.

Run with:  python -m pytest tests/test_optimizer.py
"""
import numpy as np
import pytest
import torch

from pydftlj import optimizer as new


class _System:
    "Minimal object for the constructors; the increment itself only uses the stored history."
    def __init__(self, n, dtype):
        self.state = torch.zeros(n, dtype=dtype)
        self.allowed = torch.ones(n, dtype=torch.bool)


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


@pytest.mark.parametrize('name, kwargs', [('picard', dict(alpha=0.5)), ('anderson', dict(alpha=0.5, history_size=4)),
                                          ('fire', dict(mode='abc-fire', alpha=0.1, dt=0.1))])
def test_track_energy_gives_complete_energy_log(name, kwargs):
    """With track_energy=True the energy is evaluated once per iteration and energy_log has no nan; the iterates are the
    same as with the default track_energy=False (to round-off for Anderson)."""
    runs = {}
    for track in (False, True):
        system = _Quadratic()
        opt = new.Optimizer.create(name, system, atol=1e-10, rtol=1e-8, max_iter=500, track_energy=track, **kwargs)
        opt.run()
        runs[track] = (opt, system)
    opt, system = runs[True]
    assert opt.converged and opt.track_energy
    assert system.energies == opt.Niter
    assert len(opt.energy_log) == opt.Niter and np.all(np.isfinite(opt.energy_log))
    assert opt.Niter == runs[False][0].Niter
    if name == 'anderson':
        # Anderson is not bitwise reproducible from run to run, even with the same options: two runs with
        # track_energy=False differed in the last digit in about 1% of 300 repetitions (2026-12-05), amplified to a relative
        # difference of about 1e-9 in error_log by the least-squares step.
        np.testing.assert_allclose(opt.error_log, runs[False][0].error_log, rtol=1e-6)
        np.testing.assert_allclose(opt.energy_log[-1], runs[False][0].energy_log[-1], rtol=1e-6)
    else:
        assert opt.error_log == runs[False][0].error_log
        assert opt.energy_log[-1] == runs[False][0].energy_log[-1]


def test_energy_at_last_iteration_of_a_requested_stop():
    """When step() stops the run (FIRE after Nnegmax iterations with negative power), the energy of that last iteration is
    evaluated, as at any other last iteration."""
    system = _Quadratic(50)
    opt = new.Optimizer.create('fire', system, Nnegmax=3, atol=1e-12, rtol=1e-12, max_iter=500)
    opt.Nneg = opt.Nnegmax
    opt.V[:] = -1e3*system.compute_force()
    opt.run()
    assert opt.Niter == 1 and 'negative power' in opt.stop_reason
    assert np.isfinite(opt.energy_log[-1])


def test_energy_logged_when_writing_a_log_file(tmp_path):
    """With log_to_file=True every iteration is written to the file, so the energy is evaluated at every iteration."""
    system = _Quadratic()
    opt = new.Optimizer.create('anderson', system, alpha=0.5, atol=1e-10, rtol=1e-8, log_to_file=True,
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



@pytest.mark.parametrize('atol, rtol', [(0.0, 1e-3), (-1.0, 1e-3), (-1.0, -1.0), (1e-5, -1e-3)])
def test_invalid_tolerances_are_rejected(atol, rtol):
    """atol must be positive (scale atol + rtol*|state| never zero) and rtol non-negative (before 2026-12-05 only
    atol <= 0 together with rtol <= 0 was rejected, so atol = -1 was accepted)."""
    from pydftlj.optimizer import Optimizer
    with pytest.raises(ValueError):
        Optimizer.create('picard', object(), atol=atol, rtol=rtol)


@pytest.mark.parametrize('atol, rtol', [(1e-5, 0.0), (1e-8, 1e-6)])
def test_valid_tolerances_are_accepted(atol, rtol):
    from pydftlj.optimizer import Optimizer
    opt = Optimizer.create('picard', object(), atol=atol, rtol=rtol)
    assert (opt.atol, opt.rtol) == (atol, rtol)



def test_fire_stops_after_nnegmax_like_anderson():
    """FIRE stops as not converged, with the reason in stop_reason, after Nnegmax consecutive negative-power iterations
    (it used to raise RuntimeError, while Anderson stops after max_rejections)."""
    system = _Quadratic(50)
    opt = new.Optimizer.create('fire', system, Nnegmax=3, atol=1e-12, rtol=1e-12, max_iter=500)
    # Nnegmax negative-power iterations already done, and a velocity against the force: the next one exceeds the limit
    opt.Nneg = opt.Nnegmax
    opt.V[:] = -1e3*system.compute_force()
    error, niter = opt.run()
    assert not opt.converged and niter == 1
    assert opt.stop_reason == '4 consecutive iterations with negative power (Nnegmax = 3)'


def test_deprecated_log_option_names():
    """output_log and logoutput still work, with a DeprecationWarning; log_to_file and verbose are the new names."""
    with pytest.warns(DeprecationWarning):
        opt = new.Optimizer.create('picard', _Quadratic(10), alpha=0.5, output_log=False)
    assert opt.log_to_file is False
    with pytest.warns(DeprecationWarning):
        opt.run(logoutput=False)
