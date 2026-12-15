"""Tsit5 continuous extension (dense output without re-stepping).

Welds the transcribed weight polynomials to the tableau and to the order conditions a
continuous extension must satisfy, checks the bundle step is bitwise the plain step, checks the
endpoint rule, and scores interior accuracy against the record tolerance on the analytic
linear-decay problem. Fused-kernel-versus-replay agreement lives in tests/test_fused_saveat.py.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve
from gradsolve.solvers.tsit5_step import (
    _B1,
    _B2,
    _B3,
    _B4,
    _B5,
    _B6,
    _B7,
    _C,
    tsit5_dense_eval,
    tsit5_dense_weights,
    tsit5_stages_and_dense,
    tsit5_step,
)

jax.config.update("jax_enable_x64", True)

K = 1.3


class LinearDecay:
    """dy/dt = -k*y with analytic solution; matches no registered Warp field."""
    name = "unit_test_tsit5_dense_linear_decay"
    dim = 2
    t0 = 0.0
    t1 = 1.0
    is_stiff = False

    def f_jax(self, t, y, params):
        return -params[0] * y


def _f(t, y, p):
    return -p[0] * y


@pytest.mark.parametrize("th", [0.0, 0.1, 0.37, 0.5, 0.83, 1.0])
def test_weights_satisfy_the_order_conditions(th):
    """sum_i b_i(th) == th and sum_i b_i(th) c_i == th^2/2 (orders 1 and 2 of the continuous
    extension); at th == 1 the weights are the tableau's b_i and at th == 0 they vanish. A single
    mistranscribed constant breaks at least one of these."""
    b = np.array(tsit5_dense_weights(th), dtype=np.float64)
    c = np.array((0.0,) + tuple(_C), dtype=np.float64)
    assert abs(b.sum() - th) < 1e-14
    assert abs((b * c).sum() - th * th / 2.0) < 1e-14
    if th == 1.0:
        np.testing.assert_allclose(b, [_B1, _B2, _B3, _B4, _B5, _B6, _B7], rtol=0, atol=2e-15)
    if th == 0.0:
        assert np.all(b == 0.0)


def test_bundle_step_is_bitwise_the_plain_step_and_endpoints_are_the_nodes():
    y = jnp.array([0.7, -1.2])
    p = jnp.array([K])
    dt = 0.31
    y_next, coeffs = tsit5_stages_and_dense(_f, 0.2, y, dt, p)
    assert np.array_equal(np.asarray(y_next), np.asarray(tsit5_step(_f, 0.2, y, dt, p)))
    assert np.array_equal(np.asarray(tsit5_dense_eval(coeffs, 1.0)), np.asarray(y_next))
    assert np.array_equal(np.asarray(tsit5_dense_eval(coeffs, 0.0)), np.asarray(y))
    # interior value of the extension against the analytic solution on one deliberately large
    # step (k*dt = 0.4): the order-4 extension's interior error is of the order of the order-5
    # step's own endpoint error here (~(k dt)^6/6! ~ 6e-6); observed 3.2e-6 relative. The
    # tolerance-scaled statement is test_interior_error_meets_the_record_tolerance below.
    th = jnp.array([[0.25], [0.5], [0.75]])
    got = np.asarray(tsit5_dense_eval(coeffs, th))
    exact = np.asarray(y)[None, :] * np.exp(-K * dt * np.asarray(th))
    np.testing.assert_allclose(got, exact, rtol=1e-5, atol=0)


@pytest.mark.parametrize("rtol", [1e-6, 1e-8, 1e-10])
def test_interior_error_meets_the_record_tolerance(rtol):
    """Record-and-replay dense output at 40 interior times against the analytic solution, scored
    relative to the tolerance the caller asked for (the rule of tests/test_rodas5p_dense_saveat.py):
    an order-4 extension of an order-5 step has interior error a bounded factor above the
    endpoint error on an adaptive mesh, so the bound is a small constant times rtol."""
    problem = LinearDecay()
    y0 = np.array([[1.0, -2.0], [0.5, 3.0], [2.0, 0.25]])
    params = np.array([[K], [K], [K]])
    ts = np.linspace(0.0125, 0.9875, 40)
    res = gradsolve.solve(problem, y0, params, engine="tsit5_replay", saveat=ts,
                          rtol=rtol, atol=rtol * 1e-3)
    exact = y0[:, None, :] * np.exp(-K * ts)[None, :, None]
    rel = np.max(np.abs(np.asarray(res.y_saved) - exact) / np.abs(exact))
    assert rel <= 10.0 * rtol, f"interior rel err {rel:.2e} vs record rtol {rtol:.0e}"
