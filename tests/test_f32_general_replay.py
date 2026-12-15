"""precision="float32" on the general-RHS record-and-replay lanes (tsit5_replay, vern7_replay, rodas5p_replay).

The device recorder ``record_adaptive_jax`` takes a ``dtype``; float64 stays the default and its output is unchanged.
At float32 the mesh is recorded on the device recorder (the host loops are float64) and replayed in float32.
Checks: the dtype of every returned array, the accepted mesh against the float64 mesh, and gradients against float64
gradients at float32 accuracy. The gradient oracle uses the float32 mesh replayed in float64, so the comparison isolates
the arithmetic precision from the mesh (the method of test_f32_replay.py).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve
from gradsolve.solvers.method import TSIT5_METHOD
from gradsolve.solvers.record_jax import record_adaptive_jax
from gradsolve.solvers.rodas5p_replay import record_rodas5p
from gradsolve.solvers.tsit5_replay import record_tsit5_jax
from gradsolve.solvers.vern7_replay import record_vern7


class Osc:
    """Non-stiff, smooth, two parameters."""
    name = "osc_f32_test"
    dim = 2
    t0 = 0.0
    t1 = 2.0
    is_stiff = False

    def f_jax(self, t, y, p):
        return jnp.array([y[1], -p[0] * y[0] - 0.1 * p[1] * y[1]])


class StiffDecay:
    name = "stiff_f32_test"
    dim = 2
    t0 = 0.0
    t1 = 1.0
    is_stiff = True

    def f_jax(self, t, y, p):
        return jnp.array([-p[0] * y[0], -30.0 * (y[1] - y[0]) - p[1] * y[1]])


def _batch(prob, n=4):
    rng = np.random.default_rng(1)
    y0 = np.tile([1.0, 0.5], (n, 1)) * (1 + 0.05 * rng.uniform(size=(n, 1)))
    params = np.array([2.0, 1.0]) * (1 + 0.1 * rng.uniform(size=(n, 2)))
    return y0, params


def test_float64_is_the_default_of_the_device_recorder():
    y0, params = _batch(Osc())
    a = record_adaptive_jax(TSIT5_METHOD, Osc().f_jax, y0, params, 0.0, 2.0, rtol=1e-8, atol=1e-10)
    b = record_adaptive_jax(TSIT5_METHOD, Osc().f_jax, y0, params, 0.0, 2.0, rtol=1e-8, atol=1e-10, dtype=np.float64)
    for u, v in zip(a, b):
        assert u.dtype == v.dtype and np.array_equal(u, v)
    assert a[0].dtype == np.float64 and a[1].dtype == np.float64


def test_device_recorder_float32_dtype_and_mesh():
    y0, params = _batch(Osc())
    yf64, dts64, na64, _ = record_adaptive_jax(TSIT5_METHOD, Osc().f_jax, y0, params, 0.0, 2.0, rtol=1e-5, atol=1e-7)
    yf32, dts32, na32, _ = record_adaptive_jax(TSIT5_METHOD, Osc().f_jax, y0, params, 0.0, 2.0, rtol=1e-5,
                                                atol=1e-7, dtype=np.float32)
    assert yf32.dtype == np.float32 and dts32.dtype == np.float32
    np.testing.assert_allclose(yf32, yf64, rtol=2e-4, atol=2e-5)
    assert np.all(np.abs(na32 - na64) <= 2)
    # the mesh covers the horizon
    np.testing.assert_allclose(dts32.sum(axis=1), 2.0, rtol=1e-5)


def test_recorders_return_float32_when_asked():
    y0, params = _batch(Osc())
    for rec in (record_tsit5_jax, record_vern7):
        out = rec(Osc().f_jax, y0, params, 0.0, 2.0, rtol=1e-5, atol=1e-7, precision="float32")
        assert out[0].dtype == np.float32 and out[1].dtype == np.float32
    ys, ps = _batch(StiffDecay())
    out = record_rodas5p(StiffDecay().f_jax, ys, ps, 0.0, 1.0, rtol=1e-5, atol=1e-7, precision="float32")
    assert out[0].dtype == np.float32 and out[1].dtype == np.float32


def test_unknown_precision_is_rejected_by_the_recorders():
    y0, params = _batch(Osc())
    with pytest.raises(ValueError, match="precision"):
        record_tsit5_jax(Osc().f_jax, y0, params, 0.0, 2.0, rtol=1e-5, atol=1e-7, precision="float16")


@pytest.mark.parametrize("engine, make, rtol", [
    ("tsit5_replay", Osc, 1e-5),
    ("vern7_replay", Osc, 1e-5),
    ("rodas5p_replay", StiffDecay, 1e-5),
])
def test_grad_closure_float32(engine, make, rtol):
    prob = make()
    y0, params = _batch(prob)
    g32f = gradsolve.grad_closure(prob, y0, params, engine=engine, rtol=rtol, atol=1e-7, precision="float32")
    g64f = gradsolve.grad_closure(prob, y0, params, engine=engine, rtol=rtol, atol=1e-7)
    p32 = jnp.asarray(params, dtype=jnp.float32)
    out32 = g32f(p32)
    assert out32.dtype == jnp.float32
    out64 = g64f(jnp.asarray(params))
    assert out64.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(out32), np.asarray(out64), rtol=1e-4, atol=1e-6)
    gr32 = jax.grad(lambda p: jnp.sum(g32f(p) ** 2))(p32)
    gr64 = jax.grad(lambda p: jnp.sum(g64f(p) ** 2))(jnp.asarray(params))
    assert gr32.dtype == jnp.float32
    a, b = np.asarray(gr32, dtype=np.float64).ravel(), np.asarray(gr64).ravel()
    assert np.linalg.norm(a - b) / np.linalg.norm(b) < 1e-3
    assert float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) > 1 - 1e-6


@pytest.mark.parametrize("engine, make, kw", [
    ("tsit5_replay", Osc, {}),
    ("vern7_replay", Osc, {}),
    ("rodas5p_replay", StiffDecay, {}),
    ("rodas5p_replay", StiffDecay, {"saveat_dense": True}),
])
def test_grad_closure_float32_with_saveat(engine, make, kw):
    prob = make()
    y0, params = _batch(prob)
    ts = np.array([0.25, 0.5, 0.75]) * prob.t1
    g32 = gradsolve.grad_closure(prob, y0, params, engine=engine, rtol=1e-5, atol=1e-8, saveat=ts,
                                 precision="float32", **kw)
    g64 = gradsolve.grad_closure(prob, y0, params, engine=engine, rtol=1e-5, atol=1e-8, saveat=ts, **kw)
    out32 = g32(jnp.asarray(params, dtype=jnp.float32))
    assert out32.dtype == jnp.float32 and out32.shape == (4, 3, 2)
    np.testing.assert_allclose(np.asarray(out32), np.asarray(g64(jnp.asarray(params))), rtol=1e-4, atol=1e-6)


def test_host_recorder_cannot_serve_float32():
    y0, params = _batch(Osc())
    with pytest.raises(ValueError, match="device recorder"):
        record_tsit5_jax(Osc().f_jax, y0, params, 0.0, 2.0, rtol=1e-5, atol=1e-7, precision="float32",
                         recorder="host")
