"""Solvers of the Euler-Lagrange equation and minimizers of the grand potential.

The optimizers act on a system object (:class:`pydftlj.dft.DFT` or :class:`pydftlj.radial.RadialDFT`) that provides

- ``state``: the variables updated in place (``ln rho``);
- ``allowed``: boolean mask of the variables that may change;
- ``compute_force()``: the residual, which points towards decreasing energy;
- ``compute_energy()``: the energy, used only for logging (it is evaluated at the logged iterations and at the last one);
- ``apply_update()``: recompute the system after ``state`` changed;
- optionally ``Ngrideff``: the number of active variables used in the normalization of the error.

Available optimizers, created by name with :meth:`Optimizer.create`: ``'picard'`` (:class:`Picard`),
``'anderson'`` (:class:`Anderson`) and ``'fire'`` (:class:`FIRE`, also ABC-FIRE with ``mode='abc-fire'``). New
algorithms are added by subclassing :class:`Optimizer` with ``optimizer_name='name'``.
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, TextIO

import torch


# ================================================================
# Base Optimizer
# ================================================================
class Optimizer(ABC):
    """Abstract base class of the equilibrium and minimization algorithms.

    Parameters
    ----------
    system : object
        System with ``state``, ``allowed``, ``compute_force()``, ``compute_energy()`` and ``apply_update()``.
    atol : float, default 1e-5
        Absolute tolerance used to scale the residual; must be positive, so that the scale ``atol + rtol*abs(state)`` never
        vanishes (the state ``ln rho`` is zero where ``rho = 1``).
    rtol : float, default 1e-3
        Relative tolerance used to scale the residual; must be non-negative.
    max_iter : int, default 9999
        Maximum number of iterations.
    log_to_file : bool, default False
        Write the log of every iteration to the file ``log_filename``. ``output_log`` is a deprecated alias.
    log_filename : str or pathlib.Path, default 'optimizer.log'
        Path of the log file.
    track_energy : bool, default False
        Evaluate the energy at every iteration, so that ``energy_log`` is complete. By default the energy, which the
        algorithms do not use, is evaluated only at the logged iterations and at the last one.

    Attributes
    ----------
    converged : bool
        Whether the last run converged.
    Niter : int
        Number of iterations of the last run.
    error : float
        Final error of the last run (see :meth:`compute_error`).
    stop_reason : str or None
        Why the last run stopped.
    energy_log : list of float
        Energy at each iteration. With ``track_energy=False`` (default) the energy is evaluated only at the iterations
        that are logged (terminal or file) and at the last one, and the other entries are ``nan``; with
        ``track_energy=True`` every entry is evaluated.
    error_log : list of float
        Error at each iteration.

    Raises
    ------
    ValueError
        If ``atol <= 0``, ``rtol < 0`` or ``max_iter < 1``.
    """

    _registry: dict[str, type["Optimizer"]] = {}

    def __init_subclass__(cls,*, optimizer_name: str | None = None, **kwargs: Any) -> None:
        """
        Automatically register optimizer subclasses.

        Example
        -------
        class DIIS(
            Optimizer,
            optimizer_name="diis",
        ):
            ...
        """

        super().__init_subclass__(**kwargs)

        if optimizer_name is not None:
            Optimizer._registry[optimizer_name.lower()] = cls

    def __init__(self, system, *, atol: float = 1.0e-5, rtol: float = 1.0e-3, max_iter: int = 9999, log_to_file: bool = False, log_filename: str | Path = "optimizer.log", track_energy: bool = False, output_log: bool | None = None) -> None:
        if output_log is not None:
            warnings.warn("output_log is deprecated; use log_to_file.", DeprecationWarning, stacklevel=3)
            log_to_file = output_log

        if atol <= 0.0:
            raise ValueError("atol must be positive (it keeps the scale atol + rtol*|state| of the error above zero).")
        if rtol < 0.0:
            raise ValueError("rtol must be non-negative.")

        if max_iter < 1:
            raise ValueError("max_iter must be at least 1.")

        self.system = system

        self.atol = float(atol)
        self.rtol = float(rtol)
        self.max_iter = int(max_iter)

        self.log_to_file = bool(log_to_file)
        self.log_filename = Path(log_filename)
        self.track_energy = bool(track_energy)

        self.error = float("inf")
        self.Niter = 0
        self.converged = False
        self.stop_reason: str | None = None

        self.energy_log: list[float] = []
        self.error_log: list[float] = []

        self._log_file: TextIO | None = None

        # residual at the current state, computed once per iteration by run() and reused by step()
        self._force_cache: torch.Tensor | None = None

        # residual at the new state, when step() already computed it (Anderson safeguard); run() then uses it
        self._step_force: torch.Tensor | None = None

        # set by step() to stop the run as not converged (reason given in stop_reason)
        self._stop_request: str | None = None

    # ============================================================
    # Optimizer registry and factory
    # ============================================================
    @classmethod
    def register(cls, name: str, optimizer_class: type["Optimizer"]) -> None:
        """Register an optimizer class under a name.

        Subclasses defined with ``optimizer_name='name'`` are registered automatically; this method is for classes defined
        otherwise.

        Parameters
        ----------
        name : str
            Name used by :meth:`create` (case insensitive).
        optimizer_class : type
            Class derived from :class:`Optimizer`.

        Raises
        ------
        TypeError
            If ``optimizer_class`` does not derive from :class:`Optimizer`.
        """

        if not issubclass(optimizer_class, Optimizer):
            raise TypeError(
                "optimizer_class must inherit "
                "from Optimizer."
            )

        cls._registry[name.lower()] = optimizer_class

    @classmethod
    def create(
        cls,
        name: str,
        system,
        **kwargs: Any,
    ) -> "Optimizer":
        """Create an optimizer from its registered name.

        Parameters
        ----------
        name : str
            ``'picard'``, ``'anderson'``, ``'fire'`` or the name of a registered subclass (case insensitive).
        system : object
            System to optimize.
        **kwargs
            Parameters of the optimizer and of :class:`Optimizer`.

        Returns
        -------
        Optimizer
            Instance of the registered class.

        Raises
        ------
        ValueError
            For an unknown name.

        Examples
        --------
        >>> opt = Optimizer.create('anderson', dft, alpha=0.1, history_size=5, atol=1e-8, rtol=1e-6)
        >>> error, niter = opt.run()
        """

        optimizer_name = name.lower()

        if optimizer_name not in cls._registry:
            available = ", ".join(
                sorted(cls._registry)
            )

            raise ValueError(
                f"Unknown optimizer '{name}'. "
                f"Available optimizers: {available}"
            )

        optimizer_class = cls._registry[
            optimizer_name
        ]

        return optimizer_class(
            system,
            **kwargs,
        )

    # ============================================================
    # Parameter handling
    # ============================================================
    def set_solver_parameters(
        self,
        **kwargs: Any,
    ) -> None:
        """Change existing parameters of the optimizer.

        Parameters
        ----------
        **kwargs
            New values of existing attributes, e.g. ``alpha=0.05``.

        Raises
        ------
        AttributeError
            For an unknown parameter name, so that a misspelled name does not silently create a new attribute.
        """

        unknown_parameters = [
            name
            for name in kwargs
            if not hasattr(self, name)
        ]

        if unknown_parameters:
            names = ", ".join(
                unknown_parameters
            )

            raise AttributeError(
                f"Unknown optimizer parameters: "
                f"{names}"
            )

        for name, value in kwargs.items():
            setattr(
                self,
                name,
                value,
            )

    # ============================================================
    # State manipulation
    # ============================================================
    def _get_active_state(
        self,
    ) -> torch.Tensor:
        """
        Return the state variables allowed to change.
        """

        return self.system.state[
            self.system.allowed
        ]

    def _set_active_state(
        self,
        value: torch.Tensor,
    ) -> None:
        """
        Replace the active state variables.
        """

        with torch.no_grad():
            self.system.state[
                self.system.allowed
            ] = value

    def _add_to_active_state(
        self,
        increment: torch.Tensor,
    ) -> None:
        """
        Add an increment to the active state variables.
        """

        with torch.no_grad():
            active_state = self.system.state[
                self.system.allowed
            ]

            self.system.state[
                self.system.allowed
            ] = active_state + increment

    # ============================================================
    # Residual and convergence
    # ============================================================
    def compute_error(
        self,
        force: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Scaled root-mean-square residual.

        Each component of the residual on the active variables is scaled by ``atol + rtol*abs(state_i)``, and the error is
        the Euclidean norm of the scaled residual divided by the square root of the number of active variables
        (``system.Ngrideff`` when available). There is no volume weight. The run converges when the error is below 1.

        Parameters
        ----------
        force : torch.Tensor, optional
            Residual; by default ``system.compute_force()``.

        Returns
        -------
        torch.Tensor
            The error, a scalar.
        """

        if force is None:
            force = self.system.compute_force()

        active_force = force[self.system.allowed]

        active_state = self._get_active_state()

        scale = self.atol + self.rtol* torch.abs(active_state)

        scaled_force = active_force / scale

        if hasattr(self.system,"Ngrideff",):
            normalization_size = float(self.system.Ngrideff)
        else:
            normalization_size = float(scaled_force.numel())

        if normalization_size <= 0.0:
            raise ValueError("The number of active degrees of freedom must be positive.")

        error = torch.linalg.vector_norm(scaled_force.reshape(-1))

        error = (error/ math.sqrt(normalization_size))

        return error

    # ============================================================
    # Logging
    # ============================================================
    def _open_log(
        self,
    ) -> None:
        """
        Open the optimization log.

        The log file is overwritten at the beginning of each run.
        """

        if not self.log_to_file:
            return

        parent = self.log_filename.parent

        parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._log_file = (
            self.log_filename.open(
                mode="w",
                encoding="utf-8",
            )
        )

    def _close_log(
        self,
    ) -> None:
        """
        Close the optimization log.
        """

        if self._log_file is None:
            return

        self._log_file.close()
        self._log_file = None

    def _write_message(
        self,
        message: str,
        *,
        terminal: bool = False,
    ) -> None:
        """
        Write a message to the log file and optionally to stdout.
        """

        if terminal:
            print(message)

        if self._log_file is not None:
            self._log_file.write(
                message + "\n"
            )

            self._log_file.flush()

    def _write_log_header(
        self,
        *,
        terminal: bool,
    ) -> None:
        """
        Write general optimizer information and the table header.
        """

        optimizer_name = type(self).__name__

        information = [
            f"Optimizer: {optimizer_name}",
            (
                f"Maximum iterations: "
                f"{self.max_iter}"
            ),
            (
                f"Absolute tolerance: "
                f"{self.atol:.8e}"
            ),
            (
                f"Relative tolerance: "
                f"{self.rtol:.8e}"
            ),
            "",
        ]

        for message in information:
            self._write_message(
                message,
                terminal=terminal,
            )

        header = (
            f"{'iter':>8s} | "
            f"{'energy':>18s} | "
            f"{'error':>14s} | "
            f"parameters"
        )

        separator = "-" * 96

        self._write_message(
            header,
            terminal=terminal,
        )

        self._write_message(
            separator,
            terminal=terminal,
        )

    def _status_string(
        self,
    ) -> str:
        """
        Return method-specific information for logging.
        """

        return ""

    @staticmethod
    def _to_float(value: torch.Tensor | float) -> float:
        """
        Convert a scalar tensor or Python number to float.
        """

        if isinstance(value,torch.Tensor,):
            return float(value.detach().cpu().item())

        return float(value)

    # ============================================================
    # Optimizer control
    # ============================================================
    @abstractmethod
    def step(self) -> None:
        """Perform one iteration (implemented by each algorithm)."""

    def _system_force(self) -> torch.Tensor:
        """Residual ``system.compute_force()`` at the current state.

        Inside :meth:`run` the residual computed for the error of the previous iteration is reused, since the state has not
        changed since then; outside :meth:`run` it is always recomputed.
        """
        if self._force_cache is None:
            return self.system.compute_force()
        return self._force_cache

    def _reset_method(self,) -> None:
        """
        Reset method-specific variables.

        Derived classes may override this method.
        """

    def reset(self) -> None:
        """Reset the counters, logs and method-specific variables (e.g. the Anderson history).

        ``system.state`` is not modified.
        """

        self.error = float("inf")
        self.Niter = 0
        self.converged = False
        self.stop_reason = None

        self.energy_log.clear()
        self.error_log.clear()

        self._reset_method()

    def run(self,*,verbose: bool = False,log_interval: int = 50,logoutput: bool | None = None) -> tuple[float, int]:
        """Iterate until convergence or ``max_iter``.

        Parameters
        ----------
        verbose : bool, default False
            Print the progress to the terminal (as the ``verbose`` option of the solvers). ``logoutput`` is a deprecated
            alias.
        log_interval : int, default 50
            Iterations between terminal messages. With ``log_to_file=True`` every iteration is written to the log file,
            whatever this interval.

        Returns
        -------
        error : float
            Final error.
        Niter : int
            Number of iterations.

        Raises
        ------
        ValueError
            If ``log_interval < 1``.
        """

        if logoutput is not None:
            warnings.warn("logoutput is deprecated; use verbose.", DeprecationWarning, stacklevel=2)
            verbose = logoutput

        if log_interval < 1:
            raise ValueError("log_interval must be at least 1.")

        self.error = float("inf")
        self.Niter = 0
        self.converged = False
        self.stop_reason = None

        self.energy_log.clear()
        self.error_log.clear()

        self._open_log()

        try:
            self._write_log_header(terminal=verbose)

            self._force_cache = None
            self._step_force = None
            self._stop_request = None

            for iteration in range(1,self.max_iter + 1):
                self.step()

                # residual at the new state: used for the error and, at the next iteration, by step(); computed here
                # unless step() already did
                if self._step_force is not None:
                    force = self._step_force
                    self._step_force = None
                else:
                    force = self.system.compute_force()
                self._force_cache = force

                error_tensor = self.compute_error(force)

                error_value = self._to_float(error_tensor)

                self.Niter = iteration
                self.error = error_value

                self.error_log.append(error_value)

                finite_error = math.isfinite(error_value)

                last_iteration = (
                    not finite_error
                    or error_value < 1.0
                    or iteration == self.max_iter
                )

                print_iteration = (
                    verbose
                    and (
                        iteration <= 5
                        or iteration % log_interval == 0
                        or last_iteration
                    )
                )

                # The energy is only logged: it is evaluated at every iteration with track_energy=True, otherwise at the
                # iterations written to the terminal or to the file (every iteration with log_to_file=True) and at the
                # last one (including a stop requested by step()).
                if (self.track_energy or print_iteration or self._log_file is not None or last_iteration
                        or self._stop_request is not None):
                    energy_value = self._to_float(self.system.compute_energy())
                else:
                    energy_value = float("nan")

                self.energy_log.append(energy_value)

                if print_iteration or self._log_file is not None:
                    status = (
                        f"{iteration:8d} | "
                        f"{energy_value:18.10e} | "
                        f"{error_value:14.6e}"
                        f"{self._status_string()}"
                    )

                    # Every iteration is written to the file when
                    # log_to_file=True.
                    self._write_message(
                        status,
                        terminal=print_iteration,
                    )

                if (
                    not finite_error
                    or (last_iteration and not math.isfinite(energy_value))
                ):
                    self.stop_reason = (
                        "Non-finite energy or residual"
                    )

                    message = (
                        "Optimization stopped at "
                        f"iteration {iteration}: "
                        f"energy={energy_value}, "
                        f"error={error_value}."
                    )

                    self._write_message(
                        message,
                        terminal=verbose,
                    )

                    break

                if error_value < 1.0:
                    self.converged = True

                    self.stop_reason = (
                        "Convergence criterion reached"
                    )

                    message = (
                        "Converged at iteration "
                        f"{iteration}: "
                        f"error={error_value:.6e}."
                    )

                    self._write_message(
                        message,
                        terminal=verbose,
                    )

                    break

                if self._stop_request is not None:
                    self.stop_reason = self._stop_request
                    self._write_message(
                        f"Optimization stopped at iteration {iteration}: {self._stop_request}.",
                        terminal=verbose,
                    )
                    break

            else:
                self.stop_reason = (
                    "Maximum number of iterations reached"
                )

                message = (
                    "Maximum number of iterations "
                    f"reached: {self.max_iter}."
                )

                self._write_message(
                    message,
                    terminal=verbose,
                )

            self._write_message(
                "",
                terminal=False,
            )

            self._write_message(
                (
                    f"Final energy: "
                    f"{self.energy_log[-1]:.10e}"
                    if self.energy_log
                    else "Final energy: unavailable"
                ),
                terminal=False,
            )

            self._write_message(
                (
                    f"Final error: "
                    f"{self.error:.6e}"
                ),
                terminal=False,
            )

            self._write_message(
                (
                    f"Completed iterations: "
                    f"{self.Niter}"
                ),
                terminal=False,
            )

            self._write_message(
                (
                    f"Converged: "
                    f"{self.converged}"
                ),
                terminal=False,
            )

            self._write_message(
                (
                    f"Stop reason: "
                    f"{self.stop_reason}"
                ),
                terminal=False,
            )

        except Exception as exception:
            self.stop_reason = (
                f"Exception: {type(exception).__name__}"
            )

            self._write_message(
                (
                    "Optimization interrupted by "
                    f"{type(exception).__name__}: "
                    f"{exception}"
                ),
                terminal=verbose,
            )

            raise

        finally:
            self._force_cache = None
            self._step_force = None
            self._stop_request = None
            self._close_log()

        return self.error, self.Niter


# ================================================================
# Picard Optimizer
# ================================================================
class Picard(
    Optimizer,
    optimizer_name="picard",
):
    """Picard (simple mixing) fixed-point iteration.

    The update is ``state <- state + alpha*force(state)``, with the value of ``system.compute_force()`` taken as the
    fixed-point residual.

    Parameters
    ----------
    system : object
        System to optimize.
    alpha : float, default 0.15
        Mixing parameter.
    **kwargs
        Parameters of :class:`Optimizer`.
    """

    def __init__(
        self,
        system,
        *,
        alpha: float = 0.15,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            system,
            **kwargs,
        )

        if alpha <= 0.0:
            raise ValueError(
                "alpha must be positive."
            )

        self.alpha = float(alpha)

    def step(
        self,
    ) -> None:
        force = self._system_force()

        active_force = force[
            self.system.allowed
        ]

        increment = (
            self.alpha * active_force
        )

        self._add_to_active_state(
            increment
        )

        self.system.apply_update()

    def _status_string(
        self,
    ) -> str:
        return (
            f" | alpha={self.alpha:.6e}"
        )


# ================================================================
# Anderson Optimizer
# ================================================================
class Anderson(Optimizer,optimizer_name="anderson"):
    """Anderson acceleration of the Picard iteration.

    The previous states and residuals are combined to build a corrected update of the Picard step
    ``state <- state + alpha*force(state)``. The mixing coefficients solve a regularized least-squares problem through its
    ``m x m`` normal equations, with dot products accumulated in double precision, so the memory cost is the history
    itself. The history keeps the differences of states and residuals and the Gram matrix of the residual differences,
    which is updated incrementally: each iteration computes ``2m`` dot products instead of ``m(m+3)/2``.

    The extrapolation is not bounded by ``alpha`` and, far from convergence, can propose a state where the residual is not
    finite (in the DFT, a weighted density ``n3 >= 1``) or is orders of magnitude larger than the current one, from where
    the iteration does not recover. Each step is therefore checked: when the residual at the proposed state is not finite,
    or its root mean square exceeds ``max_growth`` times the current one, the step is undone, the history is cleared and a
    Picard step is taken instead, halved until it passes the same check (at most ``max_backtracks`` halvings; the last one
    is kept otherwise). The residual at the accepted state is passed to :meth:`run`, so a step costs one evaluation of the
    residual, as without the check. The number of rejected steps is kept in ``rejected_steps``. After ``max_rejections``
    consecutive rejected steps the run stops as not converged: ``alpha`` is then too large for the system, and the halved
    Picard steps without acceleration would only delay the failure (callers such as ``DFT.calculate_isotherm`` then retry
    with a smaller ``alpha``).

    Parameters
    ----------
    system : object
        System to optimize.
    alpha : float, default 0.15
        Picard mixing parameter.
    history_size : int, default 6
        Maximum number of difference vectors kept.
    regularization : float, default 1e-8
        Tikhonov regularization, relative to the mean square of the residual differences.
    start_iteration : int, default 1
        Number of Picard iterations before the acceleration starts.
    max_growth : float, default 1e6
        Largest accepted ratio between the root mean square residuals at the proposed and at the current state;
        ``float('inf')`` rejects only non-finite residuals.
    max_backtracks : int, default 20
        Maximum number of halvings of the Picard step after a rejected step.
    max_rejections : int, default 5
        Number of consecutive rejected steps after which the run stops as not converged.
    **kwargs
        Parameters of :class:`Optimizer`.
    """

    def __init__(self,system,*,alpha: float = 0.15, history_size: int = 6, regularization: float = 1.0e-8, start_iteration: int = 1, max_growth: float = 1.0e6, max_backtracks: int = 20, max_rejections: int = 5, **kwargs: Any,) -> None:
        super().__init__(system,**kwargs)

        if alpha <= 0.0:
            raise ValueError("alpha must be positive.")

        if history_size < 1:
            raise ValueError("history_size must be at least 1.")

        if regularization < 0.0:
            raise ValueError("regularization must be non-negative.")

        if start_iteration < 0:
            raise ValueError("start_iteration must be non-negative.")

        self.alpha = float(alpha)
        self.history_size = int(history_size)

        self.regularization = float(regularization)

        self.start_iteration = int(start_iteration)

        if max_growth <= 1.0:
            raise ValueError("max_growth must be larger than 1.")
        self.max_growth = float(max_growth)
        if max_backtracks < 0:
            raise ValueError("max_backtracks must be non-negative.")
        self.max_backtracks = int(max_backtracks)
        if max_rejections < 1:
            raise ValueError("max_rejections must be at least 1.")
        self.max_rejections = int(max_rejections)
        self.rejected_steps = 0
        self._consecutive_rejections = 0

        # incremental history used by step(): last state and residual, their differences, and the Gram matrix
        # G_ij = delta_force_i . delta_force_j (double precision, on the CPU)
        self._x_last: torch.Tensor | None = None
        self._force_last: torch.Tensor | None = None
        self._delta_x: list[torch.Tensor] = []
        self._delta_force: list[torch.Tensor] = []
        self._gram = torch.empty((0, 0), dtype=torch.float64)

        # full history, used only by the reference implementation _compute_anderson_increment (tests)
        self._x_history: list[torch.Tensor] = []

        self._force_history: list[torch.Tensor] = []

    def _reset_method(self) -> None: 
        self.rejected_steps = 0
        self._consecutive_rejections = 0
        self._x_last = None
        self._force_last = None
        self._delta_x.clear()
        self._delta_force.clear()
        self._gram = torch.empty((0, 0), dtype=torch.float64)
        self._x_history.clear()
        self._force_history.clear()

    def _update_history(self, state: torch.Tensor, force: torch.Tensor) -> None:
        """Add a state and its residual to the incremental history.

        The new differences ``state - x_last`` and ``force - force_last`` are appended (the oldest pair is dropped beyond
        ``history_size``), and only the new row of the Gram matrix is computed. The entries are the same dot products, in
        the same order, as in :meth:`_compute_anderson_increment`, so both give the same increment.
        """
        if self._x_last is not None:
            delta_x = state - self._x_last
            delta_force = force - self._force_last
            if len(self._delta_force) == self.history_size:
                self._delta_x.pop(0)
                self._delta_force.pop(0)
                self._gram = self._gram[1:, 1:]
            row = [torch.sum(previous * delta_force, dtype=torch.float64) for previous in self._delta_force]
            row.append(torch.sum(delta_force * delta_force, dtype=torch.float64))
            row = torch.stack(row).cpu()         # one device synchronization
            m = row.numel()
            gram = torch.empty((m, m), dtype=torch.float64)
            gram[:m - 1, :m - 1] = self._gram
            gram[m - 1, :] = row
            gram[:, m - 1] = row
            self._gram = gram
            self._delta_x.append(delta_x)
            self._delta_force.append(delta_force)
        self._x_last = state.detach().clone()
        self._force_last = force.detach().clone()

    def _incremental_anderson_increment(self, force: torch.Tensor) -> torch.Tensor:
        """Anderson increment from the incremental history (same problem as :meth:`_compute_anderson_increment`)."""
        m = len(self._delta_force)
        rhs = torch.stack([torch.sum(delta * force, dtype=torch.float64) for delta in self._delta_force]).cpu()

        matrix_scale = torch.trace(self._gram) / (m * force.numel())
        matrix_scale = torch.clamp(matrix_scale, min=torch.finfo(force.dtype).eps)
        lambda_value = self.regularization * matrix_scale
        identity = torch.eye(m, dtype=torch.float64)
        coefficients = torch.linalg.lstsq(self._gram + lambda_value * identity, rhs.unsqueeze(1)).solution[:, 0]

        increment = self.alpha * force
        for index in range(m):
            c = coefficients[index].item()
            increment = increment - c * (self._delta_x[index] + self.alpha * self._delta_force[index])
        return increment

    def _append_history(self, state: torch.Tensor, force: torch.Tensor) -> None:
        """
        Add a state and its residual to the Anderson history.
        """

        self._x_history.append(state.detach().clone())

        self._force_history.append(force.detach().clone())

        # m Anderson differences require m + 1 states.
        maximum_history = (self.history_size + 1)

        if (len(self._x_history) > maximum_history):
            self._x_history.pop(0)
            self._force_history.pop(0)

    def _compute_anderson_increment(self, force: torch.Tensor) -> torch.Tensor:
        """
        Compute the Anderson correction from the regularized
        least-squares problem

            min_c || delta_force @ c - force ||^2 + lambda ||c||^2 ,

        with lambda = regularization * mean(delta_force**2).

        The problem is solved through its m x m normal equations

            (G + lambda I) c = b ,   G = delta_force.T @ delta_force ,
                                     b = delta_force.T @ force ,

        where m is the number of differences in the history. Only the
        m (m + 1) dot products need the full vectors, so no N x m matrix
        is stacked and no workspace of the size of the grid is allocated
        (torch.linalg.lstsq on the tall N x m matrix needed about 1.7 GB
        on the GPU for 120^3 points in double precision). The dot
        products are accumulated in double precision and the small system
        is solved in double precision on the CPU.

        The previous implementation (QR-based lstsq of the augmented
        N x m system) is in the git history (tests/optimizer_old.py,
        removed on 2026-12-05).

        This method recomputes all differences and dot products from the
        full history in _x_history and _force_history; step() uses the
        incremental version (_update_history and
        _incremental_anderson_increment), which gives the same increment.
        It is kept as the reference implementation for the tests.
        """

        number_of_differences = len(self._x_history) - 1

        delta_force = [
            self._force_history[index + 1] - self._force_history[index]
            for index in range(number_of_differences)
        ]

        gram = torch.empty((number_of_differences, number_of_differences), dtype=torch.float64)
        rhs = torch.empty(number_of_differences, dtype=torch.float64)

        for i in range(number_of_differences):
            rhs[i] = torch.sum(delta_force[i] * force, dtype=torch.float64).item()
            for j in range(i, number_of_differences):
                value = torch.sum(delta_force[i] * delta_force[j], dtype=torch.float64).item()
                gram[i, j] = value
                gram[j, i] = value

        # Scale the regularization according to the magnitude
        # of the residual-difference matrix (mean of its squared entries).
        matrix_scale = torch.trace(gram) / (number_of_differences * force.numel())

        matrix_scale = torch.clamp(matrix_scale, min=torch.finfo(force.dtype).eps)

        lambda_value = self.regularization * matrix_scale

        identity = torch.eye(number_of_differences, dtype=torch.float64)

        # lstsq on the small system also covers a singular matrix (regularization = 0)
        coefficients = torch.linalg.lstsq(gram + lambda_value * identity, rhs.unsqueeze(1)).solution[:, 0]

        increment = self.alpha * force

        for index in range(number_of_differences):
            c = coefficients[index].item()
            delta_state = self._x_history[index + 1] - self._x_history[index]
            increment = increment - c * (delta_state + self.alpha * delta_force[index])

        return increment

    def step(self) -> None:
        active_state = self._get_active_state().detach().clone()

        force = self._system_force()

        active_force = force[self.system.allowed].detach().clone()

        original_shape = active_state.shape

        state_flat = active_state.reshape(-1)
        force_flat = active_force.reshape(-1)

        self._update_history(state_flat, force_flat)

        # Check if we have enough history to perform Anderson acceleration. If not, fall back to Picard iteration.
        if (len(self._delta_force) >= 1 and self.Niter >= self.start_iteration):
            increment_flat = self._incremental_anderson_increment(force_flat)

        else:
            increment_flat = self.alpha * force_flat

        # largest accepted norm of the residual at the new state (active points); max_growth = inf checks only finiteness
        limit = self.max_growth*float(torch.linalg.vector_norm(force_flat, dtype=torch.float64))

        def acceptable(new_force: torch.Tensor) -> bool:
            norm = float(torch.linalg.vector_norm(new_force[self.system.allowed], dtype=torch.float64))
            return math.isfinite(norm) and (math.isinf(self.max_growth) or norm <= limit)

        new_force = self._try_update(state_flat, increment_flat, original_shape)
        if not acceptable(new_force):
            # rejected: back to the current state, history restarted from it, and Picard steps halved until accepted
            self.rejected_steps += 1
            self._consecutive_rejections += 1
            if self._consecutive_rejections >= self.max_rejections:
                self._stop_request = f"{self._consecutive_rejections} consecutive rejected steps (alpha too large)"
            self._clear_history(state_flat, force_flat)
            step = self.alpha
            for _ in range(self.max_backtracks + 1):
                new_force = self._try_update(state_flat, step*force_flat, original_shape)
                if acceptable(new_force):
                    break
                step *= 0.5
        else:
            self._consecutive_rejections = 0
        self._step_force = new_force

    def _try_update(self, state_flat: torch.Tensor, increment_flat: torch.Tensor, shape: torch.Size) -> torch.Tensor:
        """Set the active state to ``state + increment`` and return the residual there."""
        self._set_active_state((state_flat + increment_flat).reshape(shape))
        self.system.apply_update()
        return self.system.compute_force()

    def _clear_history(self, state_flat: torch.Tensor, force_flat: torch.Tensor) -> None:
        """Drop the differences of the history, keeping the current state and residual as its starting point."""
        self._delta_x.clear()
        self._delta_force.clear()
        self._gram = torch.empty((0, 0), dtype=torch.float64)
        self._x_last = state_flat.detach().clone()
        self._force_last = force_flat.detach().clone()

    def _status_string(self) -> str:
        number_of_differences = len(self._delta_force)

        return (
            f" | alpha={self.alpha:.6e}"
            f" | history={number_of_differences:d}"
            f" | rejected={self.rejected_steps:d}"
        )


# ================================================================
# FIRE Optimizer
# ================================================================
class FIRE(
    Optimizer,
    optimizer_name="fire",
):
    """Fast Inertial Relaxation Engine (FIRE) and its ABC-FIRE variant.

    Damped dynamics of the state driven by ``system.compute_force()``, which must point towards decreasing energy.

    Parameters
    ----------
    system : object
        System to optimize.
    mode : {'fire', 'abc-fire'}, default 'fire'
        Algorithm.
    alpha : float, default 0.15
        Initial mixing parameter of the velocity.
    dt : float, default 0.02
        Initial time step.
    dt_max : float, optional
        Largest time step (default ``10*dt``).
    dt_min : float, optional
        Smallest time step (default ``0.02*dt``).
    Ndelay : int, default 5
        Iterations with positive power before the time step can grow.
    Nnegmax : int, default 2000
        Largest number of consecutive iterations with negative power; beyond it the run stops as not converged, with the
        reason in ``stop_reason`` (as :class:`Anderson` after ``max_rejections``).
    finc : float, default 1.1
        Growth factor of the time step.
    fdec : float, default 0.5
        Reduction factor of the time step.
    fa : float, default 0.99
        Reduction factor of ``alpha``.
    **kwargs
        Parameters of :class:`Optimizer`.
    """

    def __init__(
        self,
        system,
        *,
        mode: str = "fire",
        alpha: float = 0.15,
        dt: float = 0.02,
        dt_max: float | None = None,
        dt_min: float | None = None,
        Ndelay: int = 5,
        Nnegmax: int = 2000,
        finc: float = 1.1,
        fdec: float = 0.5,
        fa: float = 0.99,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            system,
            **kwargs,
        )

        mode = mode.lower()

        if mode not in {
            "fire",
            "abc-fire",
        }:
            raise ValueError(
                "mode must be 'fire' or 'abc-fire'."
            )

        if alpha <= 0.0:
            raise ValueError(
                "alpha must be positive."
            )

        if dt <= 0.0:
            raise ValueError(
                "dt must be positive."
            )

        if Ndelay < 0:
            raise ValueError(
                "Ndelay must be non-negative."
            )

        if Nnegmax < 1:
            raise ValueError(
                "Nnegmax must be at least 1."
            )

        if finc <= 1.0:
            raise ValueError(
                "finc must be greater than 1."
            )

        if not 0.0 < fdec < 1.0:
            raise ValueError(
                "fdec must be between 0 and 1."
            )

        if not 0.0 < fa <= 1.0:
            raise ValueError(
                "fa must be between 0 and 1."
            )

        self.mode = mode

        self.alpha0 = float(alpha)
        self.alpha = float(alpha)

        self.dt0 = float(dt)
        self.dt = float(dt)

        if dt_max is None:
            self.dt_max = (
                10.0 * self.dt0
            )
        else:
            self.dt_max = float(dt_max)

        if dt_min is None:
            self.dt_min = (
                0.02 * self.dt0
            )
        else:
            self.dt_min = float(dt_min)

        if self.dt_min <= 0.0:
            raise ValueError(
                "dt_min must be positive."
            )

        if self.dt_max < self.dt_min:
            raise ValueError(
                "dt_max must be greater than "
                "or equal to dt_min."
            )

        self.Ndelay = int(Ndelay)
        self.Nnegmax = int(Nnegmax)

        self.finc = float(finc)
        self.fdec = float(fdec)
        self.fa = float(fa)

        self.Npos = 0
        self.Nneg = 0

        self.V = torch.zeros_like(
            self.system.state
        )

    def _reset_method(
        self,
    ) -> None:
        self.alpha = self.alpha0
        self.dt = self.dt0

        self.Npos = 0
        self.Nneg = 0

        self.V = torch.zeros_like(
            self.system.state
        )

    def step(
        self,
    ) -> None:
        force = self._system_force()

        allowed = self.system.allowed

        active_force = force[allowed]

        with torch.no_grad():
            active_velocity = (
                self.V[allowed]
                + self.dt * active_force
            )

            power = torch.sum(
                active_force
                * active_velocity
            )

            power_value = float(
                power.detach().cpu().item()
            )

            if power_value > 0.0:
                self.Npos += 1
                self.Nneg = 0

                if self.Npos > self.Ndelay:
                    self.dt = min(
                        self.dt * self.finc,
                        self.dt_max,
                    )

                    self.alpha *= self.fa

            else:
                self.Npos = 0
                self.Nneg += 1

                if self.Nneg > self.Nnegmax:
                    # stop the run as not converged, as Anderson does after max_rejections (no exception)
                    self._stop_request = (
                        f"{self.Nneg} consecutive iterations "
                        f"with negative power (Nnegmax = {self.Nnegmax})"
                    )

                self.dt = max(
                    self.dt * self.fdec,
                    self.dt_min,
                )

                self.alpha = self.alpha0

                active_velocity = (
                    torch.zeros_like(
                        active_velocity
                    )
                )

            velocity_norm = (
                torch.linalg.vector_norm(
                    active_velocity.reshape(-1)
                )
            )

            force_norm = (
                torch.linalg.vector_norm(
                    active_force.reshape(-1)
                )
            )

            velocity_norm_value = float(
                velocity_norm.detach().cpu().item()
            )

            force_norm_value = float(
                force_norm.detach().cpu().item()
            )

            if (
                velocity_norm_value > 0.0
                and force_norm_value > 0.0
            ):
                active_velocity = (
                    (1.0 - self.alpha)
                    * active_velocity
                    + self.alpha
                    * active_force
                    * velocity_norm
                    / force_norm
                )

                if (
                    self.mode == "abc-fire"
                    and power_value > 0.0
                    and self.Npos > 0
                ):
                    denominator = (
                        1.0
                        - (
                            1.0 - self.alpha
                        ) ** float(self.Npos)
                    )

                    if denominator > 1.0e-14:
                        active_velocity = (
                            active_velocity
                            / denominator
                        )

            self.V[allowed] = (
                active_velocity
            )

            active_state = (
                self.system.state[allowed]
            )

            updated_state = (
                active_state
                + self.dt * active_velocity
            )

            self.system.state[allowed] = updated_state

        self.system.apply_update()

    def _status_string(
        self,
    ) -> str:
        return (
            f" | mode={self.mode}"
            f" | alpha={self.alpha:.6e}"
            f" | dt={self.dt:.6e}"
            f" | Npos={self.Npos:d}"
            f" | Nneg={self.Nneg:d}"
        )


# ================================================================
# Public interface
# ================================================================
__all__ = [
    "Optimizer",
    "Picard",
    "Anderson",
    "FIRE",
]