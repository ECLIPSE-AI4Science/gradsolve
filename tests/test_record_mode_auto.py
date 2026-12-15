"""``record_mode`` defaults of the fused record-and-replay lanes, and the device record of the stiff lane.

``warp_replay.record`` (and the closure and kernel factories above it) take ``record_mode=None``: the device handoff
(``"device"``) when the Warp device is CUDA and JAX runs on a GPU, the host copy (``"host"``) everywhere else. The mode
changes how the accepted step sizes reach JAX, not their values: both modes give bit-identical meshes (CPU test below,
through the CPU DLPack bridge). ``record_rosenbrock`` gets the same option; its default stays ``"host"``.
"""
from __future__ import annotations

import jax
import numpy as np
import pytest

pytest.importorskip("warp")

import gradsolve  # noqa: E402,F401
from gradsolve.warp import warp_replay  # noqa: E402


class Lorenz:
    name = "diffeqgpu_lorenz"
    dim = 3
    t0 = 0.0
    t1 = 1.0
    is_stiff = False

    def f_jax(self, t, y, params):
        import jax.numpy as jnp
        sigma, rho, beta = 10.0, params[0], 8.0 / 3.0
        return jnp.array([sigma * (y[1] - y[0]), y[0] * (rho - y[2]) - y[1], y[0] * y[1] - beta * y[2]])


class Robertson:
    name = "robertson"
    dim = 3
    t0 = 0.0
    t1 = 1e3
    is_stiff = True

    def f_jax(self, t, y, p):
        import jax.numpy as jnp
        return jnp.array([-p[0] * y[0] + p[2] * y[1] * y[2],
                          p[0] * y[0] - p[2] * y[1] * y[2] - p[1] * y[1] ** 2, p[1] * y[1] ** 2])


def _lorenz_batch(n=8):
    rng = np.random.default_rng(0)
    y0 = np.tile([1.0, 1.0, 1.0], (n, 1)) + 0.01 * rng.standard_normal((n, 3))
    params = (20.0 + 8.0 * rng.uniform(size=(n, 1)))
    return y0, params


def test_resolve_record_mode_policy(monkeypatch):
    res = warp_replay._resolve_record_mode
    assert res("host", "cuda") == "host" and res("device", "cpu") == "device"   # an explicit choice wins
    assert res(None, "cpu") == "host"
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert res(None, "cuda") == "device" and res(None, "cuda:0") == "device"
    assert res(None, "cpu") == "host"
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert res(None, "cuda") == "host"      # Warp on a card but JAX on the host: no device handoff possible


def test_explicit_lane_device_mesh_equals_host_mesh():
    y0, params = _lorenz_batch()
    prob = Lorenz()
    _, na_h, dts_h = warp_replay.record(prob, y0, params, device="cpu", record_mode="host")
    _, na_d, dts_d = warp_replay.record(prob, y0, params, device="cpu", record_mode="device")
    _, na_a, dts_a = warp_replay.record(prob, y0, params, device="cpu")          # None -> host on the CPU
    assert np.array_equal(na_h, na_d) and np.array_equal(na_h, na_a)
    assert np.array_equal(np.asarray(dts_h), np.asarray(dts_d))
    assert np.array_equal(np.asarray(dts_h), np.asarray(dts_a))


def test_stiff_record_device_mesh_equals_host_mesh():
    prob = Robertson()
    n = 4
    y0 = np.tile([1.0, 0.0, 0.0], (n, 1))
    params = np.tile([0.04, 3e7, 1e4], (n, 1)) * (1 + 0.1 * np.arange(n)[:, None] / n)
    kw = dict(rtol=1e-5, atol=1e-9, device="cpu", dt0=1e-3)
    _, na_h, dts_h = warp_replay.record_rosenbrock(prob, y0, params, **kw)
    _, na_d, dts_d = warp_replay.record_rosenbrock(prob, y0, params, record_mode="device", **kw)
    assert np.array_equal(na_h, na_d)
    assert np.array_equal(np.asarray(dts_h), np.asarray(dts_d))


def test_stiff_record_mode_is_validated():
    prob = Robertson()
    y0 = np.array([[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="record_mode"):
        warp_replay.record_rosenbrock(prob, y0, np.array([[0.04, 3e7, 1e4]]), record_mode="gpu", device="cpu")


def test_stiff_gradient_with_device_record_equals_host_record():
    # One platform for both replays. With Warp on the CPU the device record is a JAX array on the CPU, so its replay
    # runs there, while the host record (numpy) would go to JAX's default device: on a GPU the same mesh was then
    # replayed on two platforms and the outputs differed in the last bits (seen on an H200).
    import jax.numpy as jnp
    prob = Robertson()
    n = 3
    y0 = np.tile([1.0, 0.0, 0.0], (n, 1))
    params = np.tile([0.04, 3e7, 1e4], (n, 1)) * (1 + 0.1 * np.arange(n)[:, None] / n)
    kw = dict(rtol=1e-5, atol=1e-9, device="cpu", dt0=1e-3)
    with jax.default_device(jax.devices("cpu")[0]):
        c_h = warp_replay.make_rosenbrock_replay_closure(prob, y0, params, **kw)
        c_d = warp_replay.make_rosenbrock_replay_closure(prob, y0, params, record_mode="device", **kw)
        p = jnp.asarray(params)
        g_h = jax.grad(lambda q: jnp.sum(c_h(q) ** 2))(p)
        g_d = jax.grad(lambda q: jnp.sum(c_d(q) ** 2))(p)
        assert np.array_equal(np.asarray(c_h(p)), np.asarray(c_d(p)))
        assert np.array_equal(np.asarray(g_h), np.asarray(g_d))
