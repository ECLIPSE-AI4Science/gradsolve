"""Device-resident I/O of the fused explicit launch driver (``warp_ode._launch``).

JAX inputs are viewed by Warp through DLPack without a host copy, and ``outputs="device"``
returns JAX arrays on the launch device. Both paths run the same kernel on the same buffers, so
they must agree bitwise with the numpy round trip, with and without dense output, for a
built-in scalar-parameter field and for a generated vector-parameter field. CPU only (Warp's
CPU backend and JAX CPU share host memory, so the DLPack views are exercised end to end). The
JAX inputs are placed on the CPU device explicitly: the launch follows the device of its JAX
inputs, and on a GPU host JAX would otherwise put them on the GPU.
"""
from __future__ import annotations

import numpy as np
import pytest

import gradsolve

wp = pytest.importorskip("warp")
jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from gradsolve.warp import warp_ode  # noqa: E402

jax.config.update("jax_enable_x64", True)
CPU = jax.devices("cpu")[0]

KW = dict(t0=0.0, t1=1.0, rtol=1e-8, atol=1e-10, dt0=0.01, max_steps=4096, record=0,
          device="cpu", precision="float64")
TS = np.array([0.13, 0.5, 0.87, 1.0])


def _check(pairs):
    for host, dev in pairs:
        assert np.array_equal(np.asarray(host), np.asarray(dev), equal_nan=True)


def _run_both(y0, params, field_key, dim, saveat):
    kw = dict(KW, field_key=field_key, dim=dim, saveat=saveat, saveat_mode="device")
    host = warp_ode._launch(np.asarray(y0), np.asarray(params), **kw)
    y0_j = jax.device_put(jnp.asarray(y0), CPU)
    p_j = jax.device_put(jnp.asarray(params), CPU)
    dev = warp_ode._launch(y0_j, p_j, outputs="device", **kw)
    assert all(isinstance(a, jax.Array) for a in dev[:4])
    _check(zip(host[:4], dev[:4]))
    if saveat is not None:
        assert isinstance(dev[5], jax.Array) and dev[5].shape == (y0.shape[0], len(saveat), dim)
        _check([(host[5], dev[5])])
    return dev


@pytest.mark.parametrize("saveat", [None, TS])
def test_lorenz_scalar_param_device_io_matches_numpy(saveat):
    rng = np.random.default_rng(0)
    n = 6
    y0 = rng.normal(size=(n, 3)) * 5.0
    rho = np.full(n, 28.0) + rng.normal(size=n)
    dev = _run_both(y0, rho, "lorenz", 3, saveat)
    assert np.all(np.asarray(dev[3]) == 0)  # every trajectory finished


@pytest.mark.parametrize("saveat", [None, TS])
def test_generated_vector_param_device_io_matches_numpy(saveat):
    name = "unit_test_devio_decay2"

    def f_jax(t, y, p):
        return -p[0] * y + p[1] * jnp.sin(t)

    try:
        gradsolve.register_jax_field(name, f_jax, dim=2, n_params=2, stiff=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"field registration unavailable here: {exc}")
    rng = np.random.default_rng(1)
    n = 5
    y0 = rng.normal(size=(n, 2))
    params = np.stack([1.0 + rng.random(n), rng.normal(size=n)], axis=1)
    _run_both(y0, params, name, 2, saveat)


def test_bad_outputs_and_shapes_raise():
    y0 = jnp.zeros((4, 3))
    with pytest.raises(ValueError, match="outputs"):
        warp_ode._launch(y0, jnp.full(4, 28.0), field_key="lorenz", dim=3, outputs="gpu", **KW)
    with pytest.raises(ValueError, match="shape"):
        warp_ode._launch(y0, jnp.full(3, 28.0), field_key="lorenz", dim=3, **KW)
