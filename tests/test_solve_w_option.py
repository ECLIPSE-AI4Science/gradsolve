"""One LU factorisation per step (``solve_w=lu_solve_w``) against the default per-stage ``jnp.linalg.solve``.

Both Rosenbrock steps take an optional ``solve_w``. The default is unchanged. These tests pin that the option gives the
same values and the same derivatives bit for bit on the CPU (value, reverse mode, forward mode, dt == 0 padding);
reverse mode is bit-identical from jax 0.6.2 on and within a few ULP before it (see _same_rev), so
that the default can be flipped on a measurement made on the card without a change of results. On the CPU, XLA already
merges the identical factorisations of the default path into one, so the option brings no speed-up there (see the note in
``lu_solve_w``).
"""
from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (enables x64)
from gradsolve.solvers import rodas5p_step as R
from gradsolve.solvers.rosenbrock23_step import rosenbrock23_step


def robertson(t, y, p):
    return jnp.array([-p[0] * y[0] + p[2] * y[1] * y[2],
                      p[0] * y[0] - p[2] * y[1] * y[2] - p[1] * y[1] ** 2,
                      p[1] * y[1] ** 2])


def decay(t, y, p):
    """Non-autonomous, stiff: exercises the f_t term of Rodas5P."""
    return jnp.array([-p[0] * y[0], -1000.0 * (y[1] - jnp.cos(t)), -p[1] * y[2] * y[0]])


CASES = {
    "robertson": (robertson, jnp.array([0.9, 2e-5, 0.1]), jnp.array([0.04, 3e7, 1e4])),
    "decay": (decay, jnp.array([0.7, 0.2, 0.5]), jnp.array([2.0, 5.0])),
}
DTS = (0.0, 1e-3, 1e-2, 0.3)


def _same(a, b):
    for u, v in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        assert np.array_equal(np.asarray(u), np.asarray(v))


# Before jax 0.6.2 the XLA CPU compiler does not fuse the reverse-mode graphs of the two formulations into the same
# operation order, so reverse-mode derivatives differ in the last bits (measured: at most 6 ULP, relative 1e-15, with
# jax 0.5.0 to 0.6.1; values and forward mode stay bit-identical there). From jax 0.6.2 on they are bit-identical.
_REV_BITWISE = tuple(int(x) for x in jax.__version__.split(".")[:3]) >= (0, 6, 2)


def _same_rev(a, b, max_ulp=16):
    if _REV_BITWISE:
        _same(a, b)
        return
    for u, v in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        u, v = np.asarray(u), np.asarray(v)
        scale = np.maximum(np.abs(u), np.abs(v))
        assert np.all(np.abs(u - v) <= max_ulp * np.spacing(scale)), np.max(np.abs(u - v) / np.spacing(scale))


def test_defaults_are_unchanged():
    for fn in (R.rodas5p_advance, R.rodas5p_trial_step, R.rodas5p_stages_and_dense, rosenbrock23_step):
        assert inspect.signature(fn).parameters["solve_w"].default is None
    assert inspect.signature(R.rodas5p_stages_and_error).parameters["solve_w"].default is None


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("dt", DTS)
def test_rodas5p_step_functions_equal_bitwise(case, dt):
    f, y, p = CASES[case]
    t = 0.3
    _same(R.rodas5p_advance(f, t, y, dt, p), R.rodas5p_advance(f, t, y, dt, p, solve_w=R.lu_solve_w))
    _same(R.rodas5p_trial_step(f, t, y, dt, p), R.rodas5p_trial_step(f, t, y, dt, p, solve_w=R.lu_solve_w))
    _same(R.rodas5p_stages_and_dense(f, t, y, dt, p),
          R.rodas5p_stages_and_dense(f, t, y, dt, p, solve_w=R.lu_solve_w))


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("dt", DTS)
def test_rodas5p_derivatives_equal_bitwise(case, dt):
    f, y, p = CASES[case]
    ref = lambda yy, pp: R.rodas5p_advance(f, 0.3, yy, dt, pp)                          # noqa: E731
    opt = lambda yy, pp: R.rodas5p_advance(f, 0.3, yy, dt, pp, solve_w=R.lu_solve_w)    # noqa: E731
    _same_rev(jax.jit(jax.jacrev(ref, argnums=(0, 1)))(y, p), jax.jit(jax.jacrev(opt, argnums=(0, 1)))(y, p))
    _same(jax.jit(jax.jacfwd(ref, argnums=(0, 1)))(y, p), jax.jit(jax.jacfwd(opt, argnums=(0, 1)))(y, p))


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("dt", DTS)
def test_rosenbrock23_equal_bitwise(case, dt):
    f, y, p = CASES[case]
    ref = lambda yy, pp: rosenbrock23_step(f, 0.3, yy, dt, pp)                          # noqa: E731
    opt = lambda yy, pp: rosenbrock23_step(f, 0.3, yy, dt, pp, solve_w=R.lu_solve_w)    # noqa: E731
    _same(ref(y, p), opt(y, p))
    _same_rev(jax.jit(jax.jacrev(ref, argnums=(0, 1)))(y, p), jax.jit(jax.jacrev(opt, argnums=(0, 1)))(y, p))
    _same(jax.jit(jax.jacfwd(ref, argnums=(0, 1)))(y, p), jax.jit(jax.jacfwd(opt, argnums=(0, 1)))(y, p))


def test_dt_zero_is_identity_with_the_option():
    f, y, p = CASES["robertson"]
    assert np.array_equal(np.asarray(R.rodas5p_advance(f, 0.3, y, 0.0, p, solve_w=R.lu_solve_w)), np.asarray(y))
    assert np.array_equal(np.asarray(rosenbrock23_step(f, 0.3, y, 0.0, p, solve_w=R.lu_solve_w)), np.asarray(y))
