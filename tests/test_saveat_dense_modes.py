"""The two Tsit5 dense-output rules at the save times: the continuous extension (default) and
re-stepping (``saveat_dense=False``, the 0.6.x saves).

1. Re-step mode is the 0.6.x rule: the JAX lane is the bracket-and-re-step scan itself, and the
   fused kernel's re-step body agrees with it at the floating-point contraction floor; the two
   rules built in one process give different saves (two kernels, not one cached for both).
2. The forward-sensitivity (fused tangent) save path: the saved tangent equals jax.jvp of the
   JAX twin's saved value on the same mesh, in both modes, to 1e-12 of the largest tangent.
3. A save on a mesh node is the node state in both rules: the fused kernel's two rules agree
   bitwise there; the JAX twin's agree to the rounding floor (XLA compiles the post-scan re-step
   apart from the in-scan step, measured at 1-2 ulp), and the save at t1 is y_final bitwise.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest

wp = pytest.importorskip("warp")
jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

import gradsolve  # noqa: E402
from gradsolve.solvers.dense import vmap_saveat  # noqa: E402
from gradsolve.solvers.tsit5_step import tsit5_step  # noqa: E402
from gradsolve.warp import warp_ode, warp_replay  # noqa: E402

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
    prob = _make("unit_dmodes_lorenz", _lorenz, 3, 3, 1.5)
    rng = np.random.default_rng(0)
    n = 5
    y0 = rng.normal(size=(n, 3)) * 3.0 + np.array([0.0, 0.0, 20.0])
    params = np.stack([10.0 + rng.random(n), 25.0 + 3.0 * rng.random(n),
                       2.5 + 0.3 * rng.random(n)], axis=1)
    return prob, y0, params, np.array([0.3, 0.77, 1.2, 1.5])


@pytest.fixture(scope="module")
def chain():
    prob = _make("unit_dmodes_chain", _chain, 6, 2, 3.0)
    rng = np.random.default_rng(1)
    n = 4
    y0 = rng.normal(size=(n, 6)) * 0.5
    params = np.stack([1.0 + 0.5 * rng.random(n), 0.5 + 0.5 * rng.random(n)], axis=1)
    return prob, y0, params, np.array([0.4, 1.1, 2.0, 3.0])


FIXTURES = ["lorenz", "chain"]


def _fused(prob, y0, params, ts, dense, record=0):
    return warp_ode._launch(
        y0, params, t0=prob.t0, t1=prob.t1, rtol=RTOL, atol=ATOL,
        dt0=(prob.t1 - prob.t0) / 100.0, max_steps=4096, record=record, device="cpu",
        precision="float64", field_key=prob.name, dim=prob.dim, saveat=ts, dense=dense)


def _mesh(prob, y0, params):
    """The fused kernel's recorded mesh, (n, steps), zero-padded."""
    out = warp_ode._launch(
        y0, params, t0=prob.t0, t1=prob.t1, rtol=RTOL, atol=ATOL,
        dt0=(prob.t1 - prob.t0) / 100.0, max_steps=4096, record=1, device="cpu",
        precision="float64", field_key=prob.name, dim=prob.dim)
    return np.ascontiguousarray(np.asarray(out[4]).T), np.asarray(out[1])


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)


# --- 1. re-step mode is the 0.6.x rule ------------------------------------------------------

@pytest.mark.parametrize("fixture", FIXTURES)
def test_restep_mode_is_the_bracket_and_restep_rule(fixture, request):
    prob, y0, params, ts = request.getfixturevalue(fixture)
    dts, _ = _mesh(prob, y0, params)
    args = (jnp.asarray(y0), jnp.asarray(params), jnp.asarray(dts), jnp.asarray(ts))
    yf_r, ys_r = warp_replay.replay_solve_saveat_jax(prob, *args, dense=False)
    yf_0, ys_0 = vmap_saveat(prob.f_jax, prob.t0, *args, tsit5_step)  # the 0.6.x lane
    assert np.array_equal(np.asarray(ys_r), np.asarray(ys_0))
    assert np.array_equal(np.asarray(yf_r), np.asarray(yf_0))

    restep = _fused(prob, y0, params, ts, dense=False)[5]
    interp = _fused(prob, y0, params, ts, dense=True)[5]
    assert _rel(restep, ys_r) < 1e-12          # fused re-step body == its JAX twin
    _, ys_i = warp_replay.replay_solve_saveat_jax(prob, *args, dense=True)
    assert _rel(interp, ys_i) < 1e-12          # fused extension == its JAX twin
    # the two rules differ, at the tolerance's scale: two kernels, not one cached for both
    gap = np.max(np.abs(np.asarray(interp) - np.asarray(restep)))
    assert 0.0 < gap < 1e3 * RTOL * max(np.max(np.abs(restep)), 1.0)


def test_public_saveat_dense_tristate_routes_to_the_two_rules(lorenz):
    prob, y0, params, ts = lorenz
    kw = dict(engine="warp_ode", saveat=ts, rtol=RTOL, atol=ATOL)
    default = gradsolve.solve(prob, y0, params, **kw).y_saved
    on = gradsolve.solve(prob, y0, params, saveat_dense=True, **kw).y_saved
    off = gradsolve.solve(prob, y0, params, saveat_dense=False, **kw).y_saved
    assert np.array_equal(default, on)
    assert np.array_equal(off, _fused(prob, y0, params, ts, dense=False)[5])
    assert not np.array_equal(default, off)
    for engine in ("warp_replay", "tsit5_replay"):
        d = gradsolve.solve(prob, y0, params, engine=engine, saveat=ts, rtol=RTOL, atol=ATOL)
        r = gradsolve.solve(prob, y0, params, engine=engine, saveat=ts, saveat_dense=False,
                            rtol=RTOL, atol=ATOL)
        assert d.route.actual == engine and not np.array_equal(d.y_saved, r.y_saved)


# --- 2. the fused tangent save path ---------------------------------------------------------

@pytest.mark.parametrize("mode", [None, False])
@pytest.mark.parametrize("fixture", FIXTURES)
def test_saved_tangent_is_the_jvp_of_the_saved_value(fixture, mode, request):
    prob, y0, params, ts = request.getfixturevalue(fixture)
    dts, n_acc = _mesh(prob, y0, params)
    ys, S, attempts, status = gradsolve.solve_sensitivity(
        prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu", tableau="tsit5", saveat=ts,
        saveat_dense=mode, outputs="host")
    assert np.all(np.asarray(status) == 0)
    dense = mode is not False

    def saved(p):
        return warp_replay.replay_solve_saveat_jax(
            prob, jnp.asarray(y0), p, jnp.asarray(dts), jnp.asarray(ts), dense=dense)[1]

    P = params.shape[1]
    ref = np.stack([
        np.asarray(jax.jvp(saved, (jnp.asarray(params),),
                           (jnp.zeros_like(jnp.asarray(params)).at[:, j].set(1.0),))[1])
        for j in range(P)], axis=-1)                       # (n, k, D, P)
    diff = np.max(np.abs(np.asarray(S) - ref))
    scale = np.max(np.abs(ref))
    assert diff <= 1e-12 * scale, (diff, scale)


# --- 3. saves on mesh nodes -----------------------------------------------------------------

@pytest.mark.parametrize("fixture", FIXTURES)
def test_mesh_node_saves_agree_bitwise_between_the_rules(fixture, request):
    prob, y0, params, _ = request.getfixturevalue(fixture)
    dts, n_acc = _mesh(prob, y0, params)
    # trajectory 0's interior nodes where the kernel's own (t + h) - t returns h exactly, so the
    # extension's theta is 1 and the re-step's step is the accepted step
    t, nodes = float(prob.t0), []
    for h in dts[0, : int(n_acc[0]) - 1]:
        nxt = t + float(h)
        if nxt - t == float(h):
            nodes.append(nxt)
        t = nxt
    ts = np.asarray(nodes[:8] + [prob.t1])
    assert ts.size >= 3
    yi = np.asarray(_fused(prob, y0, params, ts, dense=True)[5])[0]
    yr = np.asarray(_fused(prob, y0, params, ts, dense=False)[5])[0]
    assert np.array_equal(yi[:-1], yr[:-1])
    args = (jnp.asarray(y0), jnp.asarray(params), jnp.asarray(dts), jnp.asarray(ts))
    fi, ji = warp_replay.replay_solve_saveat_jax(prob, *args, dense=True)
    fr, jr = warp_replay.replay_solve_saveat_jax(prob, *args, dense=False)
    assert _rel(np.asarray(ji)[0, :-1], np.asarray(jr)[0, :-1]) <= 1e-15
    # the save at t1 is the final state, in both rules
    assert np.array_equal(np.asarray(ji)[:, -1], np.asarray(fi))
    assert np.array_equal(np.asarray(jr)[:, -1], np.asarray(fr))
