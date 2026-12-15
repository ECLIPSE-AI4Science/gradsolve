"""Ordering an ensemble by step count before a fused launch.

In the fused kernel one thread integrates one trajectory, and the threads of a warp advance
together, so a warp is as slow as its most expensive trajectory. Sorting the trajectories by
their step count puts trajectories of similar cost in the same warp. The sort is a pure
permutation of the inputs: a trajectory's arithmetic does not depend on its position, so every
per-trajectory output is bitwise equal to the unordered launch once it is put back in the
caller's order.

``step_order`` measures the step counts with one float32 forward launch; the permutation can
be computed once and reused for every later solve of the same ensemble (for example in a fit).
"""
from __future__ import annotations

import numpy as np


def _is_jax(a) -> bool:
    return type(a).__module__.split(".")[0] in ("jax", "jaxlib")


def step_order(problem, y0, params, *, rtol, atol, device=None, tableau="tsit5"):
    """Permutation that sorts an ensemble by step count (ascending, stable).

    Runs one single-precision forward launch of ``problem`` through the fused Warp kernel and
    sorts the trajectories by ``attempts = accepted + rejected`` steps. Ties keep their original
    order (stable sort), so the result is deterministic.

    Parameters
    ----------
    problem, y0, params, rtol, atol, device, tableau
        As for :func:`gradsolve.solve_sensitivity`: ``y0`` is ``(n, D)``, ``params`` is
        ``(n, P)``, ``tableau`` is ``'tsit5'`` or ``'vern7'``. The launch is of the base problem
        (no sensitivity block) and always runs in float32, whatever the dtype of ``y0``.

    Returns
    -------
    ``perm[n]``, an int64 permutation: ``y0[perm]`` is the ensemble ordered by cost. A JAX array
    when the launch returned device arrays, a NumPy array otherwise. Pass it as ``order=`` to
    :func:`gradsolve.solve_sensitivity`.
    """
    from gradsolve.warp import warp_ode
    from gradsolve.warp.forward_sensitivity import _use_device_arrays

    if tableau not in ("tsit5", "vern7"):
        raise ValueError(f"tableau must be 'tsit5' or 'vern7', got {tableau!r}")
    device = warp_ode.default_launch_device(device, y0, params, default="cuda")
    routed = warp_ode._field_for(problem)
    if routed is None:
        raise ValueError(
            f"step_order: the fused kernel has no field for problem {problem.name!r}")
    field_key, dim = routed
    if getattr(y0, "ndim", None) != 2 or int(y0.shape[1]) != int(dim):
        raise ValueError(f"y0 must have shape (n, {dim}); got {getattr(y0, 'shape', None)}")
    if getattr(params, "ndim", None) != 2:
        raise ValueError(f"params must be (n, P); got shape {getattr(params, 'shape', None)}")
    if params.shape[0] != y0.shape[0]:
        raise ValueError(f"y0 has {y0.shape[0]} trajectories but params has {params.shape[0]}")

    on_device = _use_device_arrays(device)
    if on_device:
        import jax.numpy as xp
        y_in = xp.asarray(y0, dtype=np.float32)
        p_in = xp.asarray(params, dtype=np.float32)
    else:
        xp = np
        y_in = np.asarray(y0, dtype=np.float32)
        p_in = np.asarray(params, dtype=np.float32)
    if field_key not in warp_ode._warp_kernel._VECP_FIELDS:
        # Built-in scalar-parameter fields take the per-trajectory scalar, not the (n, P) batch.
        p_in = warp_ode._param_of(problem, params).astype(np.float32)
        if on_device:
            p_in = xp.asarray(p_in)
    out = warp_ode._launch(
        y_in, p_in, t0=float(problem.t0), t1=float(problem.t1), rtol=rtol, atol=atol,
        dt0=(float(problem.t1) - float(problem.t0)) / 100.0, max_steps=4096, record=0,
        device=device, precision="float32", field_key=field_key, dim=dim, tableau=tableau,
        outputs="device" if on_device else "host")
    attempts = out[1] + out[2]
    if _is_jax(attempts):
        import jax.numpy as jnp
        return jnp.argsort(attempts, stable=True).astype(jnp.int64)
    return np.argsort(np.asarray(attempts), kind="stable").astype(np.int64)


def check_permutation(order, n):
    """Raise ValueError unless ``order`` is a permutation of ``range(n)`` (one pass, O(n))."""
    o = np.asarray(order)
    if o.ndim != 1 or o.shape[0] != n:
        raise ValueError(
            f"order must be a 1-D permutation of length {n}; got shape {tuple(o.shape)}")
    if o.dtype.kind not in "iu":
        raise ValueError(f"order must hold integers; got dtype {o.dtype}")
    if n and (o.min() < 0 or o.max() >= n or np.bincount(o, minlength=n).max() != 1):
        raise ValueError(f"order is not a permutation of range({n})")


def resolve_order(order, problem, y0, params, *, rtol, atol, device, tableau):
    """Turn an ``order=`` argument into a validated permutation, or None when it is None."""
    if order is None:
        return None
    n = int(y0.shape[0])
    if isinstance(order, str):
        if order != "auto":
            raise ValueError(f"order must be None, 'auto' or a permutation; got {order!r}")
        return step_order(problem, y0, params, rtol=rtol, atol=atol, device=device,
                          tableau=tableau)
    check_permutation(order, n)
    return order


def take(a, perm):
    """``a[perm]`` along axis 0 for NumPy or JAX ``a``, whatever the type of ``perm``."""
    if _is_jax(a):
        import jax.numpy as jnp
        return a[jnp.asarray(perm)]
    return np.asarray(a)[np.asarray(perm)]


def inverse(perm):
    """Inverse permutation, in the array family of ``perm``."""
    if _is_jax(perm):
        import jax.numpy as jnp
        return jnp.argsort(perm)
    return np.argsort(np.asarray(perm), kind="stable")
