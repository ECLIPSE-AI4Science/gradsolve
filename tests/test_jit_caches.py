"""The jitted callables of ``fixed_step_tsit5.solve`` and of ``record_rodas5p``'s probe are built once and reused."""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

import gradsolve  # noqa: F401
from gradsolve.solvers import fixed_step_tsit5, rodas5p_replay


class Decay:
    name = "decay_cache_test"
    dim = 2
    t0 = 0.0
    t1 = 1.0
    is_stiff = False

    def f_jax(self, t, y, p):
        return -p[0] * y


class StiffDecay:
    name = "stiff_decay_cache_test"
    dim = 2
    t0 = 0.0
    t1 = 1.0
    is_stiff = True

    def f_jax(self, t, y, p):
        return jnp.array([-p[0] * y[0], -50.0 * (y[1] - y[0])])


def test_fixed_step_tsit5_solve_reuses_its_jitted_callable():
    prob = Decay()
    y0 = np.ones((3, 2))
    params = np.full((3, 1), 0.7)
    a = fixed_step_tsit5.solve(prob, y0, params, rtol=1e-6, atol=1e-9, n_steps=50)
    j1 = fixed_step_tsit5._jitted_solve(prob, 50)
    b = fixed_step_tsit5.solve(prob, y0, params, rtol=1e-6, atol=1e-9, n_steps=50)
    assert fixed_step_tsit5._jitted_solve(prob, 50) is j1
    assert fixed_step_tsit5._jitted_solve(prob, 51) is not j1       # another step count: another callable
    assert np.array_equal(a.y_final, b.y_final)


def test_rodas5p_probe_step_is_cached_per_right_hand_side():
    prob = StiffDecay()
    s1 = rodas5p_replay._cached_trial_step(prob.f_jax)
    s2 = rodas5p_replay._cached_trial_step(prob.f_jax)               # a new bound-method object each time
    assert s1 is s2
    y0 = np.ones((2, 2))
    params = np.full((2, 1), 0.7)
    r1 = rodas5p_replay.record_rodas5p(prob.f_jax, y0, params, 0.0, 1.0, rtol=1e-6, atol=1e-9)
    r2 = rodas5p_replay.record_rodas5p(prob.f_jax, y0, params, 0.0, 1.0, rtol=1e-6, atol=1e-9)
    for u, v in zip(r1, r2):
        assert np.array_equal(u, v)


def test_fixed_step_tsit5_cache_follows_a_changed_horizon():
    prob = Decay()
    y0 = np.ones((2, 2))
    params = np.full((2, 1), 0.7)
    a = fixed_step_tsit5.solve(prob, y0, params, rtol=1e-6, atol=1e-9, n_steps=200)
    prob.t1 = 2.0
    try:
        b = fixed_step_tsit5.solve(prob, y0, params, rtol=1e-6, atol=1e-9, n_steps=200)
    finally:
        prob.t1 = 1.0
    np.testing.assert_allclose(a.y_final, np.exp(-0.7) * y0, rtol=1e-9)
    np.testing.assert_allclose(b.y_final, np.exp(-1.4) * y0, rtol=1e-9)
