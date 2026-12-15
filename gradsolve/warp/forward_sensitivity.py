"""Forward parameter sensitivities inside the fused explicit Warp kernel.

The idea: integrate the state ``y`` and its parameter derivatives ``S[:, k] = dy/dp_k``
together as one augmented system ``z = (y, S[:, 0], ..., S[:, P-1])`` of dimension
``D * (1 + P)``. Each sensitivity column obeys the variational equation

    dS_k/dt = (df/dy) @ S_k + df/dp_k,

which is exactly one forward-mode tangent of ``f`` seeded with ``(S_k, e_k)`` where ``e_k``
is the k-th parameter basis vector. Because the whole augmented right-hand side is one
``f_jax(t, z, p)``, the existing one-thread-per-trajectory adaptive kernel (Tsit5 or
Verner 7) computes the gradient in a single launch: no recorded mesh, no replay, no
backward pass.

The augmented field is registered through :func:`gradsolve.warp.jax_field.register_jax_field`
like any other user field, so it routes to the fused kernel exactly like a built-in. The
kernel is asked (via ``n_err = D``) to run its step-size controller on the primal block
only, so the augmented mesh equals the plain forward solve's mesh and ``S`` is the exact
tangent of that discrete solution -- the same quantity a frozen-controller forward-mode
Diffrax solve would compute, and the same quantity ``jax.jacfwd`` of a replay of the plain
mesh gives (up to FMA-contraction differences between the Warp kernel and JAX).

Public API (also reachable as ``gradsolve.solve_sensitivity``, which wraps
:func:`sensitivity_launch`):
    * :func:`tangent_problem` -- build (and register) the augmented Problem.
    * :func:`initial_augmented_state` -- build ``z0`` from ``y0`` (params seed: zeros).
    * :func:`extract_sensitivity` / :func:`extract_sensitivity_nodes` -- pull ``(y, S)``
      back out of a final state or a dense time series.
    * :func:`sensitivity_launch` -- the one-launch forward-sensitivity solve behind
      ``gradsolve.solve_sensitivity``: device-resident arrays in and out, attempts and
      status returned with ``(y, S)``.
    * :func:`solve_sensitivity` -- host-side convenience: run the augmented solve and
      return ``(y_final, S_final)`` (or the dense forms). ``split=True`` runs one dim-2D
      solve per column instead of one dim-D*(1+P) solve, trading launches for registers.
    * :func:`make_tangent_grad_closure` -- the ``jax.custom_vjp`` gradient closure used by
      the ``fused_tangent`` / ``fused_tangent_split`` engines in ``gradsolve.api``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Augmented right-hand side
# ---------------------------------------------------------------------------

def _make_augmented_rhs(f_jax: Callable, D: int, P: int, cols: Sequence[int]) -> Callable:
    """Build ``f_aug(t, z, p)`` for the augmented state ``z = (y, S_{cols[0]}, ...)``.

    ``cols`` is the tuple of parameter indices this augmented system carries a sensitivity
    column for (``range(P)`` for the full system, a single ``(k,)`` for the split lane).
    The seed ``e_k`` is built from ``jnp.arange(P) == k`` (an ``iota`` + comparison +
    ``convert_element_type``) rather than a baked array constant, keeping the translated
    jaxpr inside the fused-field primitive subset.
    """
    import jax
    import jax.numpy as jnp

    cols = tuple(int(c) for c in cols)
    m = len(cols)

    def f_aug(t, z, p):
        y = z[:D]
        outs = [f_jax(t, y, p)]
        for i, k in enumerate(cols):
            S_k = z[D + i * D: D + (i + 1) * D]           # dy/dp_k, shape (D,)
            e_k = (jnp.arange(P) == k).astype(z.dtype)    # fold-friendly basis seed
            _, dcol = jax.jvp(lambda yy, pp: f_jax(t, yy, pp), (y, p), (S_k, e_k))
            outs.append(dcol)
        return jnp.concatenate(outs)

    f_aug._n_cols = m  # noqa: SLF001 (informational)
    return f_aug


@dataclass(frozen=True)
class _AugmentedProblem:
    """A Problem (duck-typed) whose state carries the primal plus its sensitivity columns."""
    name: str
    dim: int
    t0: float
    t1: float
    base_dim: int
    n_params: int
    cols: tuple
    _f_aug: Callable

    @property
    def is_stiff(self) -> bool:
        return False  # the tangent lane is explicit-only

    def f_jax(self, t, y, params):
        return self._f_aug(t, y, params)


def tangent_problem(problem, n_params: int, *, wrt: str = "params",
                    cols: Optional[Sequence[int]] = None) -> _AugmentedProblem:
    """Build and register the augmented Problem for forward parameter sensitivities.

    Parameters
    ----------
    problem : Problem
        The base problem (``.dim``, ``.t0``, ``.t1``, ``.f_jax``).
    n_params : int
        Number of parameters P (the length of each trajectory's param vector).
    wrt : {'params'}
        Only parameter sensitivities are implemented (the initial-state block seeds to zero).
    cols : sequence of int, optional
        Parameter indices to carry a sensitivity column for. ``None`` (default) carries all
        P (the full augmented system, ``dim = D*(1+P)``). A subset ``(k,)`` gives the
        dim-``2D`` per-column system the split lane uses.

    Returns
    -------
    _AugmentedProblem
        Routes to the fused kernel under the name ``<base>__tangent_p<P>`` (full) or
        ``<base>__tangent_p<P>_c<k>...`` (subset); P is part of the name so one base problem can
        be differentiated with respect to different parameter counts. Idempotent: re-registering the same name is a
        no-op (``register_jax_field`` uses ``setdefault``).
    """
    if wrt != "params":
        raise NotImplementedError(
            f"tangent_problem implements wrt='params' only; got {wrt!r}. Initial-state "
            "sensitivities would seed the columns with the identity instead of zeros.")
    from gradsolve.warp.jax_field import register_jax_field

    D = int(problem.dim)
    P = int(n_params)
    if P < 1:
        raise ValueError(f"n_params must be >= 1; got {P}")
    if cols is None:
        cols = tuple(range(P))
        suffix = f"tangent_p{P}"
    else:
        cols = tuple(int(c) for c in cols)
        if any(c < 0 or c >= P for c in cols):
            raise ValueError(f"cols {cols} out of range for n_params={P}")
        suffix = f"tangent_p{P}_c" + "_".join(str(c) for c in cols)
    aug_dim = D * (1 + len(cols))
    name = f"{problem.name}__{suffix}"
    f_aug = _make_augmented_rhs(problem.f_jax, D, P, cols)
    # The field takes the full length-P param vector p (only `cols` are seeded); n_params=P.
    register_jax_field(name, f_aug, dim=aug_dim, n_params=P, stiff=False)
    return _AugmentedProblem(
        name=name, dim=aug_dim, t0=float(problem.t0), t1=float(problem.t1),
        base_dim=D, n_params=P, cols=cols, _f_aug=f_aug)


# ---------------------------------------------------------------------------
# State packing / unpacking
# ---------------------------------------------------------------------------

def initial_augmented_state(y0, n_params: int, *, cols: Optional[Sequence[int]] = None):
    """Build ``z0[n, D*(1+m)]`` from ``y0[n, D]``: primal block = y0, sensitivity block = 0.

    For parameter sensitivities the initial state does not depend on the parameters, so
    every ``S_k(t0) = 0``. ``m = len(cols)`` (``P`` when ``cols`` is None).
    """
    y0 = np.asarray(y0)
    if y0.dtype != np.float32:
        y0 = y0.astype(np.float64)
    if y0.ndim != 2:
        raise ValueError(f"y0 must be (n, D); got shape {y0.shape}")
    n, D = y0.shape
    m = int(n_params) if cols is None else len(tuple(cols))
    z0 = np.zeros((n, D * (1 + m)), dtype=y0.dtype)
    z0[:, :D] = y0
    return z0


def _as_array(x):
    """NumPy and JAX arrays pass through unchanged (no host copy); anything else becomes NumPy."""
    return x if hasattr(x, "reshape") and hasattr(x, "dtype") else np.asarray(x)


def extract_sensitivity(z_final, dim: int, n_params: int, *,
                        cols: Optional[Sequence[int]] = None):
    """Split ``z_final[n, D*(1+m)]`` into ``(y_final[n, D], S[n, D, m])``.

    The sensitivity block ``z[:, D:]`` is laid out ``[S_{c0}, S_{c1}, ...]`` (each length D),
    so it reshapes to ``(n, m, D)`` and transposes to ``(n, D, m)``.
    """
    z = _as_array(z_final)
    D = int(dim)
    m = int(n_params) if cols is None else len(tuple(cols))
    n = z.shape[0]
    y_final = z[:, :D]
    S = z[:, D:D + D * m].reshape(n, m, D).transpose(0, 2, 1)  # (n, D, m)
    return y_final, S


def extract_sensitivity_nodes(ys, dim: int, n_params: int, *,
                              cols: Optional[Sequence[int]] = None):
    """Dense-output form of :func:`extract_sensitivity`.

    ``ys[n, k, D*(1+m)]`` -> ``(ys_primal[n, k, D], S_nodes[n, k, D, m])``.
    """
    ys = _as_array(ys)
    D = int(dim)
    m = int(n_params) if cols is None else len(tuple(cols))
    n, k = ys.shape[0], ys.shape[1]
    ys_primal = ys[:, :, :D]
    S = ys[:, :, D:D + D * m].reshape(n, k, m, D).transpose(0, 1, 3, 2)  # (n, k, D, m)
    return ys_primal, S


# ---------------------------------------------------------------------------
# One-launch public solve (gradsolve.solve_sensitivity)
# ---------------------------------------------------------------------------

def _use_device_arrays(device: str) -> bool:
    """True when JAX arrays live where the Warp launch runs (so DLPack views are zero-copy)."""
    import jax

    backend = jax.default_backend()
    return (device == "cpu" and backend == "cpu") or (device == "cuda" and backend == "gpu")


def sensitivity_launch(problem, y0, params, *, rtol, atol, device=None,
                       tableau: str = "tsit5", saveat=None, outputs: str = "device",
                       split: bool = False, order=None, dense: bool = True):
    """Solve the state and its parameter sensitivities in one fused kernel launch.

    Parameters
    ----------
    problem : Problem
        Nonstiff problem with an ``f_jax(t, y, p)`` that the fused-field translator accepts.
    y0 : array, shape (n, D)
    params : array, shape (n, P)
        Per-trajectory parameters; the sensitivities are with respect to these P columns.
    rtol, atol : float
        Tolerances of the step-size controller (acting on the state block only, so the mesh
        equals the plain forward solve's mesh).
    device : {None, 'cuda', 'cpu'}
        Warp device of the launch. None (default): the device of JAX inputs, 'cuda' for NumPy inputs.
        An explicit device that disagrees with the device of JAX inputs raises ValueError.
    tableau : {'tsit5', 'vern7'}
    saveat : array, optional
        Output times. With it the dense forms are returned.
    outputs : {'device', 'host'}
        ``'device'`` returns JAX arrays without host round trips; ``'host'`` returns NumPy arrays.
    split : bool
        ``False`` (default): one augmented system of dimension D*(1+P), one launch.
        ``True``: one augmented system of dimension 2D per parameter column (P launches, fewer
        registers per thread; needed when D*(1+P) exceeds the register-vector limit).
    order : None, 'auto' or array, optional
        Order the trajectories by step count before the launch, so that the threads of a warp
        hold trajectories of similar cost. ``None`` (default) launches in the caller's order;
        a permutation of ``range(n)`` (see :func:`gradsolve.step_order`) is used as given;
        ``'auto'`` computes it first with ``step_order``. Every output is returned in the
        caller's order, bitwise equal to the unordered call.

    Returns
    -------
    ``(y_final[n, D], S[n, D, P], attempts[n], status[n])`` -- ``S[i, a, k]`` is the derivative
    of component ``a`` of the final state with respect to parameter ``k``, taken on the accepted
    steps with the step sizes held fixed (the quantity the record-and-replay gradient
    differentiates). ``attempts`` is accepted plus rejected steps; ``status`` is 0 for a finished
    trajectory (rows with a nonzero status are NaN). With ``saveat`` the first two entries are
    ``ys[n, k, D]`` and ``S_nodes[n, k, D, P]``. A float32 ``y0`` runs the whole kernel in single
    precision.
    """
    from gradsolve.solvers.dense import validate_saveat
    from gradsolve.warp import ordering as _ordering
    from gradsolve.warp import warp_ode

    if outputs not in ("host", "device"):
        raise ValueError(f"outputs must be 'host' or 'device', got {outputs!r}")
    if tableau not in ("tsit5", "vern7"):
        raise ValueError(f"tableau must be 'tsit5' or 'vern7', got {tableau!r}")
    device = warp_ode.default_launch_device(device, y0, params, default="cuda")
    D = int(problem.dim)
    if getattr(y0, "ndim", None) != 2 or int(y0.shape[1]) != D:
        raise ValueError(f"y0 must have shape (n, {D}); got {getattr(y0, 'shape', None)}")
    if getattr(params, "ndim", None) != 2:
        raise ValueError(f"params must be (n, P); got shape {getattr(params, 'shape', None)}")
    P = int(params.shape[1])
    if params.shape[0] != y0.shape[0]:
        raise ValueError(f"y0 has {y0.shape[0]} trajectories but params has {params.shape[0]}")

    precision = "float32" if np.dtype(y0.dtype) == np.float32 else "float64"
    np_dtype = np.float32 if precision == "float32" else np.float64
    ts = None if saveat is None else validate_saveat(saveat, problem.t0, problem.t1)
    ceiling = warp_ode._GPU_VEC_DIM_CEILING_BY_TABLEAU.get(
        tableau, warp_ode._GPU_VEC_DIM_CEILING)
    on_device = _use_device_arrays(device)
    perm = _ordering.resolve_order(order, problem, y0, params, rtol=rtol, atol=atol,
                                   device=device, tableau=tableau)
    if on_device:
        import jax.numpy as jnp
        p_in = jnp.asarray(params, dtype=np_dtype)
        y0_in = jnp.asarray(y0, dtype=np_dtype)
    else:
        p_in = np.asarray(params, dtype=np_dtype)
        y0_in = np.asarray(y0, dtype=np_dtype)
    inv = None
    if perm is not None:
        y0_in, p_in = _ordering.take(y0_in, perm), _ordering.take(p_in, perm)
        inv = _ordering.inverse(perm)

    def _back(res):
        # Put every per-trajectory output back in the caller's order.
        return res if inv is None else tuple(_ordering.take(a, inv) for a in res)

    def _one(cols):
        aug = tangent_problem(problem, P, cols=cols)
        if device == "cuda" and aug.dim > ceiling:
            raise RuntimeError(
                f"forward-sensitivity register-vector limit: the augmented dimension "
                f"{aug.dim} = D*(1+P) exceeds {ceiling} for tableau={tableau!r}. Use "
                "split=True (one 2D-dimensional launch per parameter column) or a "
                "record-and-replay engine.")
        if on_device:
            z0 = jnp.zeros((y0_in.shape[0], aug.dim), dtype=np_dtype).at[:, :D].set(y0_in)
        else:
            z0 = initial_augmented_state(y0_in, P, cols=cols)
        n_acc_steps = 4096
        out = warp_ode._launch(
            z0, p_in, t0=float(problem.t0), t1=float(problem.t1), rtol=rtol, atol=atol,
            dt0=(float(problem.t1) - float(problem.t0)) / 100.0, max_steps=n_acc_steps,
            record=0, device=device, precision=precision, field_key=aug.name, dim=aug.dim,
            tableau=tableau, saveat=ts, outputs=outputs, n_err=D, dense=dense)
        return aug, out

    def _xp():
        if outputs == "device":
            import jax.numpy as jnp
            return jnp
        return np

    xp = _xp()
    if not split:
        _aug, out = _one(None)
        yf, n_acc, n_rej, status = out[:4]
        if ts is None:
            y, S = extract_sensitivity(yf, D, P)
        else:
            y, S = extract_sensitivity_nodes(out[5], D, P)
        return _back((y, S, n_acc + n_rej, status))

    cols_out, primal, attempts, status = [], None, None, None
    for k in range(P):
        _aug, out = _one((k,))
        yf, n_acc, n_rej, st = out[:4]
        if ts is None:
            y, Sk = extract_sensitivity(yf, D, P, cols=(k,))
        else:
            y, Sk = extract_sensitivity_nodes(out[5], D, P, cols=(k,))
        cols_out.append(Sk[..., 0])
        if k == 0:
            primal, attempts, status = y, n_acc + n_rej, st
        else:
            status = xp.maximum(status, st)
    return _back((primal, xp.stack(cols_out, axis=-1), attempts, status))


# ---------------------------------------------------------------------------
# Forward-only convenience
# ---------------------------------------------------------------------------

def solve_sensitivity(problem, y0, params, *, rtol, atol, device: str = "cpu",
                      tableau: str = "vern7", saveat=None, split: bool = False,
                      wrt: str = "params", dense: bool = True):
    """Run the augmented fused solve and return the state with its parameter sensitivities.

    Returns ``(y_final[n, D], S_final[n, D, P])`` when ``saveat`` is None, else
    ``(ys[n, k, D], S_nodes[n, k, D, P])``.

    ``split=True`` runs one dim-``2D`` augmented solve per parameter column (fewer live
    registers per thread) instead of one dim-``D*(1+P)`` solve; the two give identical
    sensitivities up to floating-point (same per-column arithmetic).

    The controller is pinned to the primal block (``n_err = D``), so the mesh equals the
    plain forward solve's mesh.
    """
    from gradsolve.warp import warp_ode

    D = int(problem.dim)
    y0 = np.asarray(y0, dtype=np.float64)
    params = np.asarray(params, dtype=np.float64)
    if params.ndim != 2:
        raise ValueError(f"params must be (n, P); got shape {params.shape}")
    P = int(params.shape[1])

    def _one(cols):
        aug = tangent_problem(problem, P, wrt=wrt, cols=cols)
        z0 = initial_augmented_state(y0, P, cols=cols)
        res = warp_ode.solve(aug, z0, params, rtol=rtol, atol=atol, device=device,
                             tableau=tableau, saveat=saveat, n_err=D, dense=dense)
        return res

    if not split:
        res = _one(None)
        if saveat is None:
            return extract_sensitivity(res.y_final, D, P)
        return extract_sensitivity_nodes(res.y_saved, D, P)

    # Split: one column per solve, then stack the columns into the P axis.
    cols_out = []
    primal = None
    for k in range(P):
        res = _one((k,))
        if saveat is None:
            yf, Sk = extract_sensitivity(res.y_final, D, P, cols=(k,))
            primal = yf
            cols_out.append(Sk[..., 0])            # (n, D)
        else:
            yp, Sk = extract_sensitivity_nodes(res.y_saved, D, P, cols=(k,))
            primal = yp
            cols_out.append(Sk[..., 0])            # (n, k, D)
    S = np.stack(cols_out, axis=-1)                 # (n, D, P) or (n, k, D, P)
    return primal, S


# ---------------------------------------------------------------------------
# Gradient closure (jax.custom_vjp) for the fused_tangent engines
# ---------------------------------------------------------------------------

def _check_tangent_dim(D, P, *, device, tableau, split):
    """Refuse, before any launch, an augmented system above the fused kernel's register-vector limit on a GPU.

    The forward-sensitivity solve integrates D * (1 + P) states in one launch (2 * D per launch with split); on a CUDA
    device that must stay within the tableau's limit (48 for Vern7, 64 for Tsit5). Raised here, at construction,
    so the message is not buried in a host-callback traceback."""
    from gradsolve.warp import warp_ode

    if not str(device).startswith(("cuda", "gpu")):
        return
    ceiling = warp_ode._GPU_VEC_DIM_CEILING_BY_TABLEAU.get(tableau, warp_ode._GPU_VEC_DIM_CEILING)
    dim = 2 * D if split else D * (1 + P)
    if dim > ceiling:
        what = "2*D" if split else "D*(1+P)"
        hint = ("a record-and-replay engine" if split
                else "engine='fused_tangent_split' (one 2*D launch per parameter) or a record-and-replay engine")
        raise ValueError(
            f"forward-sensitivity register-vector limit: {what} = {dim} exceeds {ceiling} for tableau={tableau!r} "
            f"(D = {D}, P = {P}); use {hint}.")


def make_tangent_grad_closure(problem, y0, params, *, rtol, atol, device: str = "cpu",
                              split: bool = False, tableau: str = "vern7",
                              remat: bool = False):
    """Return a ``params -> y_final`` closure that is jax.grad-able through forward tangents.

    The forward runs the augmented solve on the host (via ``jax.pure_callback``) and stashes
    ``S_final[n, D, P]``; the reverse contracts the output cotangent with it,
    ``grad_params = einsum('nd,ndp->np', cotangent, S_final)``. The gradient is the exact
    derivative of the fused kernel's discrete solution, computed in forward mode.
    """
    import jax
    import jax.numpy as jnp

    from gradsolve.warp import forward_sensitivity as _fs

    del remat  # a single-launch forward tangent has no scan to checkpoint
    D = int(problem.dim)
    y0_np = np.asarray(y0, dtype=np.float64)
    params_np = np.asarray(params, dtype=np.float64)
    if params_np.ndim != 2:
        raise ValueError(f"params must be (n, P); got shape {params_np.shape}")
    n, P = y0_np.shape[0], params_np.shape[1]
    _check_tangent_dim(D, P, device=device, tableau=tableau, split=split)

    def _host_solve(p):
        yf, S = _fs.solve_sensitivity(
            problem, y0_np, np.asarray(p, dtype=np.float64),
            rtol=rtol, atol=atol, device=device, tableau=tableau, split=split)
        return np.asarray(yf, np.float64), np.asarray(S, np.float64)

    out_shapes = (jax.ShapeDtypeStruct((n, D), jnp.float64),
                  jax.ShapeDtypeStruct((n, D, P), jnp.float64))

    @jax.custom_vjp
    def closure(p):
        yf, _S = jax.pure_callback(_host_solve, out_shapes, p)
        return yf

    def _fwd(p):
        yf, S = jax.pure_callback(_host_solve, out_shapes, p)
        return yf, S

    def _bwd(S, ct):
        return (jnp.einsum("nd,ndp->np", ct, S),)

    closure.defvjp(_fwd, _bwd)
    return closure