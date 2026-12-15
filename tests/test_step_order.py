"""Ordering by step count: opt-in, bitwise equal outputs after un-ordering (CPU)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest

wp = pytest.importorskip("warp")
jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

import gradsolve  # noqa: E402
from gradsolve.warp import forward_sensitivity as fs  # noqa: E402
from gradsolve.warp import warp_ode  # noqa: E402

jax.config.update("jax_enable_x64", True)

RTOL, ATOL = 1e-8, 1e-10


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


def _lorenz(t, y, p):
    return jnp.stack([p[0] * (y[1] - y[0]), y[0] * (p[1] - y[2]) - y[1],
                      y[0] * y[1] - p[2] * y[2]])


def _chain(t, y, p):
    a, b = p[0], p[1]
    x1, v1, x2, v2, x3, v3 = y[0], y[1], y[2], y[3], y[4], y[5]
    return jnp.stack([
        v1, -a * jnp.sin(x1) + b * (x2 - x1) - 0.1 * v1,
        v2, -a * jnp.sin(x2) + b * (x1 - 2.0 * x2 + x3) - 0.1 * v2,
        v3, -a * jnp.sin(x3) + b * (x2 - x3) - 0.1 * v3])


def _make(name, f, dim, n_params, t1):
    try:
        gradsolve.register_jax_field(name, f, dim, n_params, stiff=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"field registration unavailable here: {exc}")
    return _Prob(name=name, dim=dim, t0=0.0, t1=t1, f=f)


@pytest.fixture(scope="module")
def lorenz():
    prob = _make("unit_sort_lorenz", _lorenz, 3, 3, 1.5)
    rng = np.random.default_rng(0)
    n = 12
    y0 = rng.normal(size=(n, 3)) * 3.0 + np.array([0.0, 0.0, 20.0])
    params = np.stack([10.0 + 0.0 * rng.random(n), np.linspace(5.0, 60.0, n)[rng.permutation(n)],
                       8.0 / 3.0 + 0.0 * rng.random(n)], axis=1)
    return prob, y0, params


@pytest.fixture(scope="module")
def chain():
    prob = _make("unit_sort_chain", _chain, 6, 2, 3.0)
    rng = np.random.default_rng(1)
    n = 10
    y0 = rng.normal(size=(n, 6)) * 0.5
    params = np.stack([0.5 + 3.0 * rng.random(n), 0.2 + 2.0 * rng.random(n)], axis=1)
    return prob, y0, params


FIXTURES = ["lorenz", "chain"]


def _call(prob, y0, params, **kw):
    return gradsolve.solve_sensitivity(prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu",
                                       outputs="host", **kw)


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape and x.dtype == y.dtype
        assert x.tobytes() == y.tobytes()


def test_order_none_changes_nothing(lorenz, monkeypatch):
    prob, y0, params = lorenz
    calls = []
    real = warp_ode._launch
    monkeypatch.setattr(warp_ode, "_launch", lambda *a, **k: calls.append(k) or real(*a, **k))
    base = fs.sensitivity_launch(prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu",
                                 outputs="host")
    n_base = len(calls)
    explicit = _call(prob, y0, params, order=None)
    _same(base, explicit)
    assert n_base == 1 and len(calls) == 2           # one launch, no step_order launch
    assert all(k["precision"] == "float64" for k in calls)


@pytest.mark.parametrize("fixture", FIXTURES)
@pytest.mark.parametrize("saveat", [False, True])
@pytest.mark.parametrize("mode", ["random", "auto"])
def test_ordered_outputs_equal_unordered(fixture, saveat, mode, request):
    prob, y0, params = request.getfixturevalue(fixture)
    ts = np.linspace(0.3, prob.t1, 4) if saveat else None
    ref = _call(prob, y0, params, saveat=ts)
    order = (np.random.default_rng(5).permutation(y0.shape[0]) if mode == "random"
             else "auto")
    _same(ref, _call(prob, y0, params, saveat=ts, order=order))


def test_ordered_split_and_device_outputs(chain):
    prob, y0, params = chain
    ref = _call(prob, y0, params, split=True)
    perm = np.random.default_rng(6).permutation(y0.shape[0])
    _same(ref, _call(prob, y0, params, split=True, order=perm))
    dev = gradsolve.solve_sensitivity(prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu",
                                      order=perm)
    for x, y in zip(ref, dev):                       # device ints are int32: compare values
        assert np.array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("fixture", FIXTURES)
def test_step_order_is_stable_argsort_of_attempts(fixture, request):
    prob, y0, params = request.getfixturevalue(fixture)
    perm = gradsolve.step_order(prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu")
    perm = np.asarray(perm)
    n = y0.shape[0]
    assert perm.dtype == np.int64 and np.array_equal(np.sort(perm), np.arange(n))
    out = warp_ode._launch(
        y0.astype(np.float32), params.astype(np.float32), t0=prob.t0, t1=prob.t1,
        rtol=RTOL, atol=ATOL, dt0=(prob.t1 - prob.t0) / 100.0, max_steps=4096, record=0,
        device="cpu", precision="float32", field_key=prob.name, dim=prob.dim)
    attempts = np.asarray(out[1]) + np.asarray(out[2])
    assert np.array_equal(perm, np.argsort(attempts, kind="stable"))
    assert attempts.min() < attempts.max()           # the fixture really spreads the cost


@pytest.mark.parametrize("fixture", FIXTURES)
def test_warp_ode_solve_order(fixture, request):
    prob, y0, params = request.getfixturevalue(fixture)
    ref = warp_ode.solve(prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu")
    for order in (np.random.default_rng(7).permutation(y0.shape[0]), "auto"):
        got = warp_ode.solve(prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu", order=order)
        _same((ref.y_final, ref.accepted_steps, ref.rejected_steps),
              (got.y_final, got.accepted_steps, got.rejected_steps))


@pytest.mark.parametrize("bad", [
    np.arange(5), np.zeros(10, dtype=np.int64), np.arange(10) + 1, np.arange(10) - 1,
    np.arange(10.0), np.arange(20).reshape(2, 10), "sorted"])
def test_invalid_order_raises(chain, bad):
    prob, y0, params = chain
    with pytest.raises(ValueError):
        _call(prob, y0, params, order=bad)
