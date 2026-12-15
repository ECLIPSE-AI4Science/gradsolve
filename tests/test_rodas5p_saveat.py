"""rodas5p_solve_saveat: the traced adaptive Rodas5P with save times."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from gradsolve.solvers.rodas5p_replay import record_rodas5p
from gradsolve.solvers.rodas5p_saveat import rodas5p_solve_saveat
from gradsolve.solvers.rodas5p_step import (
    lu_solve_w,
    rodas5p_stages_and_dense,
    rodas5p_stages_and_error,
    rodas5p_trial_step,
)


def robertson(t, y, p):
    k1, k2, k3 = p[0], p[1], p[2]
    return jnp.array([-k1 * y[0] + k3 * y[1] * y[2],
                      k1 * y[0] - k3 * y[1] * y[2] - k2 * y[1] ** 2,
                      k2 * y[1] ** 2])


P_ROB = jnp.array([0.04, 3.0e7, 1.0e4])
Y0_ROB = jnp.array([1.0, 0.0, 0.0])


def decay(t, y, p):
    """Linear, stiff, non-autonomous: y0' = -p0 y0, y1' = -1000 (y1 - cos t)."""
    return jnp.array([-p[0] * y[0], -1000.0 * (y[1] - jnp.cos(t))])


def test_stages_and_error_equals_trial_step_and_dense_bitwise():
    t, dt = 0.3, 1e-3
    y = jnp.array([0.9, 2e-5, 0.1])
    y_next, y_err, coeffs = rodas5p_stages_and_error(robertson, t, y, dt, P_ROB)
    sr = rodas5p_trial_step(robertson, t, y, dt, P_ROB)
    yd, cd = rodas5p_stages_and_dense(robertson, t, y, dt, P_ROB)
    assert np.array_equal(y_next, sr.y_next) and np.array_equal(y_err, sr.y_err) and np.array_equal(y_next, yd)
    for a, b in zip(coeffs, cd):
        assert np.array_equal(a, b)


def test_jac_hook_equal_to_automatic_jacobian_bitwise():
    t, dt = 0.3, 1e-3
    y = jnp.array([0.9, 2e-5, 0.1])
    ref = rodas5p_stages_and_error(robertson, t, y, dt, P_ROB)
    hooked = rodas5p_stages_and_error(robertson, t, y, dt, P_ROB,
                                      jac=lambda tt, yy, pp: jax.jacfwd(robertson, argnums=1)(tt, yy, pp))
    for a, b in zip(jax.tree_util.tree_leaves(ref), jax.tree_util.tree_leaves(hooked)):
        assert np.array_equal(a, b)


def test_lu_solve_w_agrees_with_per_stage_solve():
    t, dt = 0.3, 1e-2
    y = jnp.array([0.9, 2e-5, 0.1])
    a = rodas5p_stages_and_error(robertson, t, y, dt, P_ROB)
    b = rodas5p_stages_and_error(robertson, t, y, dt, P_ROB, solve_w=lu_solve_w)
    for u, v in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_allclose(v, u, rtol=1e-13, atol=1e-300)


def test_same_steps_as_the_host_recorder():
    t0, t1, rtol, atol = 0.0, 40.0, 1e-6, 1e-10
    yf, _, n_acc, n_rej = record_rodas5p(robertson, np.asarray(Y0_ROB), np.asarray(P_ROB), t0, t1,
                                         rtol=rtol, atol=atol, recorder="host", start_restart=False)
    r = jax.jit(lambda: rodas5p_solve_saveat(robertson, t0, Y0_ROB, jnp.array([t1]), P_ROB,
                                             rtol=rtol, atol=atol, solve_w=None))()
    assert int(r.status) == 0
    assert int(r.n_accepted) == int(n_acc[0]) and int(r.n_rejected) == int(n_rej[0])
    np.testing.assert_allclose(r.ys[-1], yf[0], rtol=1e-10, atol=1e-16)


def test_saves_against_a_tight_reference():
    ts = jnp.concatenate([jnp.array([0.0]), jnp.logspace(-4, 2, 40)])
    r = jax.jit(lambda: rodas5p_solve_saveat(robertson, 0.0, Y0_ROB, ts, P_ROB, rtol=1e-9, atol=1e-14,
                                             dt0=1e-6))()
    assert int(r.status) == 0
    ref = solve_ivp(lambda t, y: np.asarray(robertson(t, jnp.asarray(y), P_ROB)), (0.0, 100.0), np.asarray(Y0_ROB),
                    method="Radau", t_eval=np.asarray(ts), rtol=1e-12, atol=1e-16).y.T
    assert np.array_equal(r.ys[0], Y0_ROB)
    rel = np.abs(np.asarray(r.ys) - ref) / (np.abs(ref) + 1e-12)
    assert rel.max() < 1e-6, rel.max()


def test_save_at_the_end_is_the_step_output():
    ts = jnp.array([0.5, 1.0])
    r = rodas5p_solve_saveat(decay, 0.0, jnp.array([1.0, 0.0]), ts, jnp.array([2.0]), rtol=1e-8, atol=1e-12)
    r1 = rodas5p_solve_saveat(decay, 0.0, jnp.array([1.0, 0.0]), ts[-1:], jnp.array([2.0]), rtol=1e-8, atol=1e-12)
    assert np.array_equal(r.ys[-1], r1.ys[-1])     # saves do not move the steps


def test_forward_derivative_matches_the_exact_sensitivity():
    ts = jnp.linspace(0.0, 2.0, 9)

    def y0_at(p0):
        return rodas5p_solve_saveat(decay, 0.0, jnp.array([1.0, 0.0]), ts, jnp.array([p0]),
                                    rtol=1e-11, atol=1e-14).ys[:, 0]
    p0 = 1.3
    d = jax.jit(jax.jacfwd(y0_at))(p0)
    exact = -ts * jnp.exp(-p0 * ts)
    np.testing.assert_allclose(d, exact, rtol=1e-7, atol=1e-12)


def test_vmap_with_a_start_time_per_lane():
    t0s = jnp.array([0.0, 1e-3, 0.5])
    ps = jnp.stack([P_ROB, P_ROB * jnp.array([2.0, 1.0, 1.0]), P_ROB])
    ts = jnp.array([1.0, 10.0])

    def one(t0, p):
        return rodas5p_solve_saveat(robertson, t0, Y0_ROB, ts, p, rtol=1e-7, atol=1e-11)
    rb = jax.jit(jax.vmap(one))(t0s, ps)
    for i in range(3):
        ri = jax.jit(one)(t0s[i], ps[i])
        np.testing.assert_allclose(rb.ys[i], ri.ys, rtol=1e-12, atol=1e-18)
        assert int(rb.n_accepted[i]) == int(ri.n_accepted)


def test_traced_tolerances_equal_static_ones():
    ts = jnp.array([1.0, 10.0])
    a = rodas5p_solve_saveat(robertson, 0.0, Y0_ROB, ts, P_ROB, rtol=1e-7, atol=1e-11)
    b = jax.jit(lambda rt, at: rodas5p_solve_saveat(robertson, 0.0, Y0_ROB, ts, P_ROB, rtol=rt, atol=at))(
        1e-7, 1e-11)
    np.testing.assert_allclose(b.ys, a.ys, rtol=1e-13)
    assert int(a.n_accepted) == int(b.n_accepted)


def test_norm_idx_and_vector_atol():
    ts = jnp.array([10.0])
    r = rodas5p_solve_saveat(robertson, 0.0, Y0_ROB, ts, P_ROB, rtol=1e-7, atol=jnp.array([1e-10, 1e-14, 1e-10]),
                             norm_idx=(0, 2))
    assert int(r.status) == 0 and np.all(np.isfinite(r.ys))


def test_save_fn_stores_a_reduced_vector():
    ts = jnp.array([0.1, 1.0, 10.0])
    full = rodas5p_solve_saveat(robertson, 0.0, Y0_ROB, ts, P_ROB, rtol=1e-7, atol=1e-11)
    red = rodas5p_solve_saveat(robertson, 0.0, Y0_ROB, ts, P_ROB, rtol=1e-7, atol=1e-11,
                               save_fn=lambda t, y: jnp.array([y[0] + y[2], t]))
    assert red.ys.shape == (3, 2)
    np.testing.assert_array_equal(red.ys[:, 0], full.ys[:, 0] + full.ys[:, 2])
    np.testing.assert_array_equal(red.ys[:, 1], ts)


def test_max_steps_reported_and_unreached_saves_are_nan():
    ts = jnp.array([1e-3, 40.0])
    r = rodas5p_solve_saveat(robertson, 0.0, Y0_ROB, ts, P_ROB, rtol=1e-8, atol=1e-12, max_steps=5)
    assert int(r.status) == 1
    assert np.all(np.isnan(r.ys[-1]))


def test_rejects_bad_save_times():
    with pytest.raises(ValueError):
        rodas5p_solve_saveat(robertson, 0.0, Y0_ROB, jnp.zeros((2, 2)), P_ROB, rtol=1e-6, atol=1e-10)


def _pulse(width):
    def f(t, y, p):     # a pulse at t = p[0] drives y0; y1 relaxes stiffly to y0
        return jnp.array([-y[0] + 50.0 * jnp.exp(-((t - p[0]) / width) ** 2), -1e3 * (y[1] - y[0])])
    return f


def _pulse_solve(width, c, rtol=1e-6, atol=1e-10):
    return rodas5p_solve_saveat(_pulse(width), 0.0, jnp.array([0.0, 0.0]), jnp.linspace(0.1, 2.0, 20), jnp.array([c]),
                                rtol=rtol, atol=atol, dt0=1e-4, max_steps=200000).ys


def test_forward_derivative_finite_when_the_error_estimate_vanishes():
    """A pulse the steps never resolve: the error estimate is exactly zero on the early steps. The derivative of the
    solution must stay finite (the step-size controller is not differentiated)."""
    ys = _pulse_solve(0.002, 0.5)
    d = jax.jit(jax.jacfwd(lambda c: _pulse_solve(0.002, c)))(0.5)
    assert np.all(np.isfinite(ys)) and np.all(np.isfinite(d))


def test_forward_derivative_through_a_moving_feature():
    """d y / d (pulse time) against central differences of a tight solution."""
    c = 0.731
    d = jax.jit(jax.jacfwd(lambda cc: _pulse_solve(0.1, cc)))(c)
    h = 1e-7
    fd = (_pulse_solve(0.1, c + h, 1e-12, 1e-15) - _pulse_solve(0.1, c - h, 1e-12, 1e-15)) / (2 * h)
    np.testing.assert_allclose(d, fd, rtol=0, atol=1e-5 * float(jnp.abs(fd).max()))


def test_forward_derivative_with_respect_to_traced_start_and_end_times():
    """y' = -y: d y(ts) / d ts[-1] = -y(ts[-1]) at the end; d y(ts) / d t0 = y(ts) everywhere."""
    f = lambda t, y, p: -p[0] * y  # noqa: E731

    def ys(t1, t0=0.0):
        return rodas5p_solve_saveat(f, t0, jnp.array([1.0]), jnp.array([0.5, 1.2, t1]), jnp.array([1.0]),
                                    rtol=1e-10, atol=1e-14).ys[:, 0]
    d_end = jax.jacfwd(ys)(2.0)
    np.testing.assert_allclose(d_end, [0.0, 0.0, -np.exp(-2.0)], rtol=1e-6, atol=1e-12)
    d_start = jax.jacfwd(lambda t0: ys(2.0, t0))(0.1)
    np.testing.assert_allclose(d_start, np.exp(-(np.array([0.5, 1.2, 2.0]) - 0.1)), rtol=1e-6)
