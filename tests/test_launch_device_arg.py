"""The launch device rule (CPU): device=None follows JAX inputs and keeps each entry point's old default for NumPy
inputs; an explicit device that disagrees with the device of JAX inputs raises ValueError instead of being ignored."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest

import gradsolve

wp = pytest.importorskip("warp")
jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from gradsolve.warp import warp_ode  # noqa: E402
from gradsolve.warp.warp_ode import default_launch_device  # noqa: E402

jax.config.update("jax_enable_x64", True)
CPU = jax.devices("cpu")[0]
KW = dict(t0=0.0, t1=1.0, rtol=1e-8, atol=1e-10, dt0=0.01, max_steps=4096, record=0, precision="float64",
          field_key="lorenz", dim=3)


def _batch(n=6):
    rng = np.random.default_rng(0)
    return rng.normal(size=(n, 3)) * 5.0, np.full(n, 28.0) + rng.normal(size=n)


def _same(a, b):
    for x, y in zip(a[:4], b[:4]):
        assert np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True)


def test_numpy_inputs_keep_the_old_default_device():
    y0, rho = _batch()
    _same(warp_ode._launch(y0, rho, **KW), warp_ode._launch(y0, rho, device="cpu", **KW))


def test_jax_inputs_follow_their_device_when_device_is_none():
    y0, rho = _batch()
    y0j, rj = jax.device_put(jnp.asarray(y0), CPU), jax.device_put(jnp.asarray(rho), CPU)
    _same(warp_ode._launch(y0j, rj, outputs="device", **KW), warp_ode._launch(y0, rho, device="cpu", **KW))
    _same(warp_ode._launch(y0j, rj, device="cpu", outputs="device", **KW), warp_ode._launch(y0, rho, device="cpu", **KW))


def test_explicit_device_that_disagrees_with_jax_inputs_raises():
    y0, rho = _batch()
    y0j, rj = jax.device_put(jnp.asarray(y0), CPU), jax.device_put(jnp.asarray(rho), CPU)
    with pytest.raises(ValueError, match="disagrees with the device of the JAX inputs"):
        warp_ode._launch(y0j, rj, device="cuda", **KW)


def test_default_launch_device_rule():
    y0, rho = _batch()
    y0j = jax.device_put(jnp.asarray(y0), CPU)
    assert default_launch_device(None, y0, rho, default="cuda") == "cuda"
    assert default_launch_device(None, y0, rho, default="cpu") == "cpu"
    assert default_launch_device("gpu", y0, rho, default="cpu") == "cuda"
    assert default_launch_device(None, y0j, rho, default="cuda") == "cpu"
    assert default_launch_device("cpu", y0j, rho, default="cuda") == "cpu"
    with pytest.raises(ValueError, match="disagrees"):
        default_launch_device("cuda", y0j, rho, default="cuda")


@dataclass(frozen=True)
class _Prob:
    name: str
    dim: int
    t0: float
    t1: float
    f: Callable
    is_stiff: bool = False

    def f_jax(self, t, y, p):
        return self.f(t, y, p)


@pytest.fixture(scope="module")
def decay():
    def f(t, y, p):
        return -p[0] * y + p[1] * jnp.sin(t)

    try:
        gradsolve.register_jax_field("unit_test_devarg_decay2", f, dim=2, n_params=2, stiff=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"field registration unavailable here: {exc}")
    return _Prob("unit_test_devarg_decay2", 2, 0.0, 1.0, f)


def test_solve_sensitivity_and_step_order_follow_jax_inputs(decay):
    rng = np.random.default_rng(1)
    y0 = rng.normal(size=(5, 2))
    p = np.stack([1.0 + rng.random(5), rng.normal(size=5)], axis=1)
    y0j, pj = jax.device_put(jnp.asarray(y0), CPU), jax.device_put(jnp.asarray(p), CPU)
    a = gradsolve.solve_sensitivity(decay, y0j, pj, rtol=1e-8, atol=1e-10)
    b = gradsolve.solve_sensitivity(decay, y0j, pj, rtol=1e-8, atol=1e-10, device="cpu")
    for x, y in zip(a, b):
        assert np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True)
    with pytest.raises(ValueError, match="disagrees"):
        gradsolve.solve_sensitivity(decay, y0j, pj, rtol=1e-8, atol=1e-10, device="cuda")
    perm = gradsolve.step_order(decay, y0j, pj, rtol=1e-8, atol=1e-10)
    assert sorted(np.asarray(perm).tolist()) == list(range(5))
    with pytest.raises(ValueError, match="disagrees"):
        gradsolve.step_order(decay, y0j, pj, rtol=1e-8, atol=1e-10, device="cuda")
