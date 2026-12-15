"""Initial step-size estimate for the adaptive Rodas5P lanes (Hairer, Norsett and Wanner, Solving ODEs I, section II.4).

The Rodas5P controllers start from a fixed hundredth of the horizon. On a stiff problem whose horizon is many time scales long that first step can give non-finite stages,
and the step then shrinks by a fixed factor with no information about the problem. When an attempt before the
first accepted step is non-finite, the lanes call :func:`initial_step_estimate` once per trajectory, at the current
``(t, y)``, and continue from the step it returns.
"""
from __future__ import annotations

import jax.numpy as jnp

__all__ = ["initial_step_estimate"]

# Order of the embedded error estimate of Rodas5P; the estimate uses the exponent 1 / (ORDER + 1).
_ORDER = 4


def initial_step_estimate(f, t, y, p, rtol, atol, t_end, *, idx=None):
    """Step size from the standard initial-step estimate, at ``(t, y)``, clamped to the remaining interval.

    Norms are root-mean-square norms of a vector divided by ``sc = atol + rtol * |y|`` (the scale of the
    controller's error norm); ``idx`` restricts the norm to those components. Steps: ``h0 = 0.01 d0 / d1`` from
    ``d0 = ||y / sc||`` and ``d1 = ||f(t, y) / sc||`` (1e-6 when either is below 1e-5); an explicit Euler step of
    size ``h0`` gives the second-derivative scale ``d2``; ``h1 = (0.01 / max(d1, d2))**(1 / 5)`` (or
    ``max(1e-6, 1e-3 h0)`` when both are below 1e-15); the result is ``min(100 h0, h1, t_end - t)``.
    Returns NaN when the field is not finite at ``(t, y)``; the caller keeps its own shrink then.
    """
    y = jnp.asarray(y)
    sc = atol + rtol * jnp.abs(y)

    def norm(v):
        v = v if idx is None else v[idx]
        return jnp.sqrt(jnp.mean(v * v))

    f0 = f(t, y, p)
    d0 = norm(y / sc)
    d1 = norm(f0 / sc)
    small = (d0 < 1e-5) | (d1 < 1e-5)
    h0 = jnp.where(small, 1e-6, 0.01 * d0 / jnp.where(d1 > 0, d1, 1.0))
    y1 = y + h0 * f0
    f1 = f(t + h0, y1, p)
    d2 = norm((f1 - f0) / sc) / h0
    m = jnp.maximum(d1, d2)
    h1 = jnp.where(m <= 1e-15, jnp.maximum(1e-6, h0 * 1e-3), (0.01 / jnp.where(m > 0, m, 1.0)) ** (1.0 / (_ORDER + 1)))
    h = jnp.minimum(jnp.minimum(100.0 * h0, h1), t_end - t)
    return h.astype(y.dtype)
