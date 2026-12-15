"""Adaptive Rodas5P with output at given save times, inside jit, vmap and forward-mode derivatives.

:func:`rodas5p_solve_saveat` integrates one trajectory with gradsolve's Rodas5P step and its step-size
controller (the constants and PI gains of the host recorder :func:`gradsolve.solvers.rodas5p_replay.record_rodas5p`)
in a ``lax.while_loop``, and writes the solution at the save times ``ts`` from Rodas5P's order-4 continuous
extension. Every input may be traced: start time, initial state, save times, parameters and tolerances. The
function therefore runs inside ``jit``, under ``vmap`` (each lane with its own start time, parameters and
tolerances; the loop runs until the last lane ends) and under ``jax.jvp`` / ``jax.jacfwd``. Derivatives are those of the
solution on the accepted steps, with the step sizes held fixed, as in the record-and-replay engines: the step-size
controller is not differentiated (its error estimate can vanish or jump when a parameter moves a sharp feature, and
its derivative is then meaningless). Reverse mode (``jax.grad``) does not pass through a
``while_loop``; for reverse-mode derivatives record the steps and replay them (:mod:`gradsolve.solvers.rodas5p_replay`).

With ``solve_w=None`` and the default gains, the accepted and rejected step counts are those of the host
recorder on the same problem, and the final state agrees with it to round-off.
"""
from __future__ import annotations

from typing import Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

from gradsolve.solvers.initial_step import initial_step_estimate
from gradsolve.solvers.method import ERR_FLOOR, FAC_MAX, FAC_MIN, SAFETY
from gradsolve.solvers.rodas5p_step import (
    RODAS5P_METHOD,
    lu_solve_w,
    rodas5p_dense_eval,
    rodas5p_stages_and_error,
)

__all__ = ["SaveatResult", "rodas5p_solve_saveat"]

_EPS = float(np.finfo(np.float64).eps)


class SaveatResult(NamedTuple):
    """Output of :func:`rodas5p_solve_saveat`.

    ``ys``: the solution at each save time, shape ``(len(ts), D)``, or ``(len(ts),) + S`` with ``save_fn``; save
    times not reached (status 1 or 2) hold NaN. ``n_accepted``, ``n_rejected``: step counts. ``status``: 0 the
    integration reached ``ts[-1]``; 1 ``max_steps`` attempts were used first; 2 the step size fell below the
    resolution of t (a singular or non-finite step that would not shrink away).
    """
    ys: jax.Array
    n_accepted: jax.Array
    n_rejected: jax.Array
    status: jax.Array


class _Carry(NamedTuple):
    t: jax.Array
    y: jax.Array
    h: jax.Array
    err_prev: jax.Array
    accepted_any: jax.Array
    n_acc: jax.Array
    n_rej: jax.Array
    attempts: jax.Array
    i_save: jax.Array
    ys: jax.Array
    status: jax.Array
    restarted: Optional[jax.Array] = None


def rodas5p_solve_saveat(f: Callable, t0, y0, ts, p, *, rtol, atol, norm_idx=None, dt0=None,
                         max_steps: int = 16384, beta1: float = RODAS5P_METHOD.beta1,
                         beta2: float = RODAS5P_METHOD.beta2, jac=None,
                         solve_w: Optional[Callable] = lu_solve_w,
                         save_fn: Optional[Callable] = None, start_restart: bool = False) -> SaveatResult:
    """Integrate ``y' = f(t, y, p)`` from ``(t0, y0)`` to ``ts[-1]`` with adaptive Rodas5P; return the solution at ``ts``.

    Parameters
    ----------
    f : callable
        ``f(t, y, p) -> dy/dt`` with ``y`` of shape ``(D,)``; differentiable in ``t`` and ``y`` (the step forms
        df/dy and df/dt by automatic differentiation unless ``jac`` is given).
    t0 : scalar
        Start time.
    y0 : array (D,)
        State at ``t0``.
    ts : array (n,)
        Save times, non-decreasing, ``ts[-1] > t0``; the integration ends at ``ts[-1]``. Save times at or
        before ``t0`` return the state at ``t0``.
    p : pytree
        Parameters passed to ``f``.
    rtol, atol : scalar or array (D,)
        Tolerances of the error test, per component when arrays.
    norm_idx : sequence of int, optional
        Components that enter the error norm (a root mean square of the scaled error); all when None.
    dt0 : scalar, optional
        First trial step; default ``(ts[-1] - t0) / 100``, as in the host recorder.
    max_steps : int
        Maximum number of step attempts (accepted plus rejected).
    beta1, beta2 : float
        Gains of the step-size controller: an accepted step multiplies the step size by
        ``0.9 * err**(-beta1) * err_prev**beta2``, clipped to [0.2, 5]; a rejected one by ``0.9 * err**(-beta1)``.
        The defaults (0.2, 0) are the elementary controller of the host recorder.
    jac : callable or array, optional
        df/dy, ``jac(t, y, p) -> (D, D)`` or a matrix, in place of the automatic one.
    solve_w : callable, optional
        Linear solver of the step matrix, ``solve_w(W) -> solve`` (see
        :func:`gradsolve.solvers.rodas5p_step.rodas5p_stages_and_error`). Default :func:`lu_solve_w`: one LU
        factorization per step. None solves each of the 8 stages with ``jnp.linalg.solve``.
    save_fn : callable, optional
        ``save_fn(t, y) -> array``: what is stored at each save time instead of the full state.
    start_restart : bool
        When True, a non-finite attempt before the first accepted step is followed, once, by the initial-step
        estimate (:mod:`gradsolve.solvers.initial_step`) instead of the fixed shrink. The default False keeps the fixed
        shrink throughout (the previous behaviour, bit for bit). Use True for stiff problems with a fast initial
        transient (a first step of one hundredth of the horizon is then far too long); ``record_rodas5p`` defaults to True.

    Returns
    -------
    SaveatResult
    """
    y0 = jnp.asarray(y0)
    dtype = y0.dtype
    ts = jnp.asarray(ts, dtype=dtype)
    if ts.ndim != 1 or ts.shape[0] < 1:
        raise ValueError(f"ts must be a non-empty 1-D array of save times, got shape {ts.shape}")
    t0 = jnp.asarray(t0, dtype=dtype)
    t_end = ts[-1]
    n_ts = ts.shape[0]
    rtol = jnp.asarray(rtol, dtype=dtype)
    atol = jnp.asarray(atol, dtype=dtype)
    idx = None if norm_idx is None else np.asarray(norm_idx, dtype=np.int64)
    floor = 4.0 * _EPS * jnp.maximum(jnp.abs(t0), jnp.abs(t_end - t0))
    h0 = jax.lax.stop_gradient((t_end - t0) / 100.0 if dt0 is None else jnp.asarray(dt0, dtype=dtype))

    def store(t, y):
        return y if save_fn is None else save_fn(t, y)

    out = jax.eval_shape(store, ts[0], y0)
    ys0 = jnp.full((n_ts,) + tuple(out.shape), jnp.nan, dtype=out.dtype)

    def norm(e):
        e = e if idx is None else e[idx]
        return jnp.sqrt(jnp.mean(e * e))

    def fill(i, ys, upto, value_at):
        """Write the saves ts[i], ts[i+1], ... that are <= upto; value_at(t) gives the state at t."""
        def cond(s):
            j, _ = s
            return (j < n_ts) & (ts[jnp.minimum(j, n_ts - 1)] <= upto)

        def body(s):
            j, ys_ = s
            return j + 1, ys_.at[j].set(store(ts[j], value_at(ts[j])))
        return jax.lax.while_loop(cond, body, (i, ys))

    # Save times at or before t0 hold the initial state.
    i0, ys_init = fill(jnp.int32(0), ys0, t0, lambda t: y0)

    def cond(c: _Carry):
        return (c.t < t_end) & (c.status == 0)

    def body(c: _Carry):
        # The controller's step sizes are not differentiated; a step cut to end at ts[-1] keeps the derivative of the
        # end time (and of t0 through c.t), so y(ts[-1]) responds to a traced end time.
        h = jnp.minimum(jax.lax.stop_gradient(c.h), t_end - c.t)
        last = h >= t_end - c.t
        degenerate = (c.t + h == c.t) | (h <= floor)
        y_next, y_err, coeffs = rodas5p_stages_and_error(f, c.t, c.y, h, p, jac=jac, solve_w=solve_w)
        sc = atol + rtol * jnp.maximum(jnp.abs(c.y), jnp.abs(y_next))
        err = norm(y_err / sc)
        finite = jnp.all(jnp.isfinite(y_next)) & jnp.isfinite(err)
        accept = finite & (err <= 1.0) & ~degenerate
        e = jnp.maximum(jnp.where(finite, err, 1.0), ERR_FLOOR)
        prev = jnp.where(c.accepted_any, jnp.maximum(c.err_prev, ERR_FLOOR), 1.0)
        fac_acc = jnp.clip(SAFETY * e ** (-beta1) * prev ** beta2, FAC_MIN, FAC_MAX)
        fac_rej = jnp.where(finite, jnp.clip(SAFETY * e ** (-beta1), FAC_MIN, FAC_MAX), FAC_MIN)
        t_new = jnp.where(last, t_end, c.t + h)
        upto = jnp.where(accept, t_new, -jnp.inf)          # no save on a rejected step
        safe_h = jnp.where(h > 0, h, 1.0)
        i_new, ys_new = fill(c.i_save, c.ys, upto,
                             lambda t: rodas5p_dense_eval(coeffs, jnp.clip((t - c.t) / safe_h, 0.0, 1.0)))
        attempts = c.attempts + jnp.where(degenerate, 0, 1)
        status = jnp.where(degenerate, 2, c.status)
        status = jnp.where((status == 0) & (attempts >= max_steps) & ~(accept & last), 1, status)
        # A non-finite attempt before the first accepted step, with no restart yet: leave the inner loop so that the
        # outer loop continues from the initial-step estimate. Later non-finite attempts shrink as before.
        if start_restart:
            need = ~finite & ~c.accepted_any & ~c.restarted & ~degenerate
            status = jnp.where(need & (status == 0), 4, status)
        return _Carry(
            t=jnp.where(accept, t_new, c.t),
            y=jnp.where(accept, y_next, c.y),
            h=jax.lax.stop_gradient(jnp.where(accept, h * fac_acc, jnp.where(degenerate, c.h, h * fac_rej))),
            err_prev=jnp.where(accept, err, c.err_prev),
            accepted_any=c.accepted_any | accept,
            n_acc=c.n_acc + jnp.where(accept, 1, 0),
            n_rej=c.n_rej + jnp.where(accept | degenerate, 0, 1),
            attempts=attempts,
            i_save=i_new,
            ys=ys_new,
            status=status,
            restarted=c.restarted,
        )

    c0 = _Carry(t=t0, y=y0, h=h0, err_prev=jnp.asarray(1.0, dtype), accepted_any=jnp.bool_(False),
                n_acc=jnp.int32(0), n_rej=jnp.int32(0), attempts=jnp.int32(0), i_save=i0, ys=ys_init,
                status=jnp.int32(0),
                restarted=jnp.bool_(False) if start_restart else None)

    c = jax.lax.while_loop(cond, body, c0)
    if start_restart:
        # A trajectory that left the loop for the initial-step estimate continues from it in a second pass of the
        # same loop; the first pass is unchanged, so every other trajectory reproduces the previous output bit for bit.
        fix = c.status == 4
        h_est = initial_step_estimate(f, c.t, c.y, p, rtol, atol, t_end, idx=idx)
        use = fix & jnp.isfinite(h_est) & (h_est > 0)
        c = c._replace(h=jax.lax.stop_gradient(jnp.where(use, h_est, c.h)), restarted=c.restarted | fix,
                       status=jnp.where(fix, 0, c.status))
        c = jax.lax.while_loop(cond, body, c)
    return SaveatResult(ys=c.ys, n_accepted=c.n_acc, n_rejected=c.n_rej, status=c.status)
