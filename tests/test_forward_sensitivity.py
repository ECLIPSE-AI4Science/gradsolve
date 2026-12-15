"""Forward parameter sensitivities in one fused launch (CPU).

The augmented system z = (y, S) is integrated with the step-size controller restricted to the
state block (n_err = D), so its mesh equals the plain forward solve's mesh and S is the
derivative of the discrete solution on that mesh. The checks compare S and the gradient of a
scalar loss with the record-and-replay route on the same mesh; the two differ only by
floating-point contraction between the Warp kernel and XLA.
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
from gradsolve.warp import forward_sensitivity as fs  # noqa: E402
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
    """Three coupled pendulums, state (x1, v1, x2, v2, x3, v3), two parameters."""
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
    prob = _make("unit_fsens_lorenz", _lorenz, 3, 3, 1.5)
    rng = np.random.default_rng(0)
    n = 5
    y0 = rng.normal(size=(n, 3)) * 3.0 + np.array([0.0, 0.0, 20.0])
    params = np.stack([10.0 + rng.random(n), 25.0 + 3.0 * rng.random(n),
                       2.5 + 0.3 * rng.random(n)], axis=1)
    return prob, y0, params


@pytest.fixture(scope="module")
def chain():
    prob = _make("unit_fsens_chain", _chain, 6, 2, 3.0)
    rng = np.random.default_rng(1)
    n = 4
    y0 = rng.normal(size=(n, 6)) * 0.5
    params = np.stack([1.0 + 0.5 * rng.random(n), 0.5 + 0.5 * rng.random(n)], axis=1)
    return prob, y0, params


def _plain(prob, y0, params, tableau, saveat=None):
    return warp_ode._launch(
        y0, params, t0=prob.t0, t1=prob.t1, rtol=RTOL, atol=ATOL,
        dt0=(prob.t1 - prob.t0) / 100.0, max_steps=4096, record=1, device="cpu",
        precision="float64", field_key=prob.name, dim=prob.dim, tableau=tableau,
        saveat=saveat, saveat_mode="device")


def _replay_jacobian(prob, y0, params, dts, tableau):
    """jax.jacfwd of the frozen-mesh replay with respect to params, per trajectory."""
    if tableau == "vern7":
        from gradsolve.solvers.vern7_replay import replay_vern7_jax as rep
    else:
        rep = warp_replay.replay_solve_jax

    def one(y0_j, p_j, dts_j):
        return rep(prob, y0_j[None], p_j[None], dts_j[None])[0]

    return jax.vmap(jax.jacfwd(one, argnums=1))(
        jnp.asarray(y0), jnp.asarray(params), jnp.asarray(dts).T)   # _launch records (steps, n)


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)


FIXTURES = ["lorenz", "chain"]


@pytest.mark.parametrize("tableau", ["tsit5", "vern7"])
@pytest.mark.parametrize("fixture", FIXTURES)
def test_augmented_mesh_equals_plain_mesh_and_S_equals_replay_jacobian(
        fixture, tableau, request):
    prob, y0, params = request.getfixturevalue(fixture)
    yf_p, acc_p, rej_p, st_p, dts = _plain(prob, y0, params, tableau)
    yf, S, attempts, status = gradsolve.solve_sensitivity(
        prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu", tableau=tableau)
    assert np.all(np.asarray(status) == 0) and np.all(np.asarray(st_p) == 0)
    assert np.array_equal(np.asarray(attempts), np.asarray(acc_p) + np.asarray(rej_p))
    assert _rel(yf, yf_p) < 1e-10
    S_ref = _replay_jacobian(prob, y0, params, dts, tableau)
    assert S.shape == (y0.shape[0], prob.dim, params.shape[1])
    assert _rel(S, S_ref) < 1e-9


def test_outputs_host_and_device_agree_and_have_the_right_types(lorenz):
    prob, y0, params = lorenz
    dev = gradsolve.solve_sensitivity(prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu")
    host = gradsolve.solve_sensitivity(prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu",
                                       outputs="host")
    assert all(isinstance(a, jax.Array) for a in dev)
    assert all(isinstance(a, np.ndarray) for a in host)
    for a, b in zip(dev, host):
        assert np.array_equal(np.asarray(a), b, equal_nan=True)
    with pytest.raises(ValueError, match="outputs"):
        gradsolve.solve_sensitivity(prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu",
                                    outputs="gpu")


@pytest.mark.parametrize("fixture", FIXTURES)
def test_split_equals_unsplit(fixture, request):
    prob, y0, params = request.getfixturevalue(fixture)
    one = gradsolve.solve_sensitivity(prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu",
                                      tableau="vern7")
    spl = gradsolve.solve_sensitivity(prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu",
                                      tableau="vern7", split=True)
    assert np.array_equal(np.asarray(one[2]), np.asarray(spl[2]))      # same mesh
    assert np.array_equal(np.asarray(one[3]), np.asarray(spl[3]))
    assert _rel(spl[0], one[0]) < 1e-12
    assert _rel(spl[1], one[1]) < 1e-10


def test_saveat_dense_forms(chain):
    prob, y0, params = chain
    ts = np.array([0.4, 1.1, 2.0, prob.t1])
    yf, S, attempts, status = gradsolve.solve_sensitivity(
        prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu", tableau="tsit5")
    ys, Sn, att2, st2 = gradsolve.solve_sensitivity(
        prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu", tableau="tsit5", saveat=ts)
    n, D, P = y0.shape[0], prob.dim, params.shape[1]
    assert ys.shape == (n, len(ts), D) and Sn.shape == (n, len(ts), D, P)
    assert np.array_equal(np.asarray(attempts), np.asarray(att2))
    # the last node is the final state and its sensitivity
    assert _rel(ys[:, -1], yf) < 1e-12
    assert _rel(Sn[:, -1], S) < 1e-10
    # nodes against the dense plain solve and the replay jacobian at those times
    plain = _plain(prob, y0, params, "tsit5", saveat=ts)
    assert _rel(ys, plain[5]) < 1e-9
    dts = plain[4]

    def one(y0_j, p_j, dts_j):
        return warp_replay.replay_solve_saveat_jax(
            prob, y0_j[None], p_j[None], dts_j[None], jnp.asarray(ts))[1][0]

    ref = jax.vmap(jax.jacfwd(one, argnums=1))(
        jnp.asarray(y0), jnp.asarray(params), jnp.asarray(dts).T)
    assert _rel(Sn, ref) < 1e-8
    # split form agrees on the dense output too
    ys_s, Sn_s, _, _ = gradsolve.solve_sensitivity(
        prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu", tableau="tsit5", saveat=ts,
        split=True)
    assert _rel(Sn_s, Sn) < 1e-10 and _rel(ys_s, ys) < 1e-12


def test_float32_runs_in_single_precision(lorenz):
    prob, y0, params = lorenz
    y32, p32 = y0.astype(np.float32), params.astype(np.float32)
    yf, S, attempts, status = gradsolve.solve_sensitivity(
        prob, y32, p32, rtol=1e-4, atol=1e-6, device="cpu", outputs="host")
    assert yf.dtype == np.float32 and S.dtype == np.float32
    assert np.all(status == 0) and np.all(np.isfinite(S))
    yf64, S64, _, _ = gradsolve.solve_sensitivity(
        prob, y0, params, rtol=1e-8, atol=1e-10, device="cpu", outputs="host")
    assert _rel(yf, yf64) < 5e-2 and _rel(S, S64) < 5e-2


def test_tight_n_err_changes_the_augmented_mesh(lorenz):
    """With the error norm on the full augmented state the controller also sees S, so the mesh
    differs from the plain solve's; with n_err = D it does not."""
    prob, y0, params = lorenz
    aug = fs.tangent_problem(prob, params.shape[1])
    z0 = fs.initial_augmented_state(y0, params.shape[1])
    kw = dict(t0=prob.t0, t1=prob.t1, rtol=RTOL, atol=ATOL, dt0=prob.t1 / 100.0,
              max_steps=4096, record=0, device="cpu", precision="float64",
              field_key=aug.name, dim=aug.dim)
    full = warp_ode._launch(z0, params, **kw)
    primal = warp_ode._launch(z0, params, n_err=prob.dim, **kw)
    plain = _plain(prob, y0, params, "tsit5")
    assert np.array_equal(primal[1], plain[1]) and np.array_equal(primal[2], plain[2])
    assert not np.array_equal(full[1], plain[1]) or not np.array_equal(full[2], plain[2])


@pytest.mark.parametrize("fixture,tableau,reference_engine", [
    ("lorenz", "vern7", "warp_vern7"), ("chain", "vern7", "warp_vern7"),
    ("lorenz", "tsit5", "warp_replay"), ("chain", "tsit5", "warp_replay")])
def test_tangent_gradient_equals_replay_gradient(fixture, tableau, reference_engine, request):
    prob, y0, params = request.getfixturevalue(fixture)
    w = np.linspace(0.5, 1.5, prob.dim)

    def loss_of(closure):
        return lambda p: jnp.sum(jnp.asarray(w) * closure(p) ** 2)

    p = jnp.asarray(params)
    tang = fs.make_tangent_grad_closure(prob, y0, params, rtol=RTOL, atol=ATOL,
                                        device="cpu", tableau=tableau)
    ref = gradsolve.grad_closure(prob, y0, params, engine=reference_engine, rtol=RTOL,
                                 atol=ATOL, device="cpu")
    g_t = jax.grad(loss_of(tang))(p)
    g_r = jax.grad(loss_of(ref))(p)
    assert _rel(tang(p), ref(p)) < 1e-10          # values
    assert _rel(g_t, g_r) < 1e-9


@pytest.mark.parametrize("fixture", FIXTURES)
@pytest.mark.parametrize("engine", ["fused_tangent", "fused_tangent_split"])
def test_engine_by_name_matches_the_vern7_replay_gradient(fixture, engine, request):
    prob, y0, params = request.getfixturevalue(fixture)
    p = jnp.asarray(params)

    def loss_of(closure):
        return lambda q: jnp.sum(closure(q) ** 2)

    tang = gradsolve.grad_closure(prob, y0, params, engine=engine, rtol=RTOL, atol=ATOL,
                                  device="cpu")
    assert tang.route.actual == engine
    ref = gradsolve.grad_closure(prob, y0, params, engine="warp_vern7", rtol=RTOL, atol=ATOL,
                                 device="cpu")
    assert _rel(jax.grad(loss_of(tang))(p), jax.grad(loss_of(ref))(p)) < 1e-9


def test_engines_reject_saveat_float32_and_y0(lorenz):
    prob, y0, params = lorenz
    with pytest.raises(ValueError, match="saveat"):
        gradsolve.grad_closure(prob, y0, params, engine="fused_tangent", rtol=RTOL,
                               atol=ATOL, device="cpu", saveat=np.array([0.5, 1.0]))
    with pytest.raises(ValueError, match="float32"):
        gradsolve.grad_closure(prob, y0, params, engine="fused_tangent", rtol=RTOL,
                               atol=ATOL, device="cpu", precision="float32")
    with pytest.raises(ValueError):
        gradsolve.grad_closure(prob, y0, params, engine="fused_tangent", rtol=RTOL,
                               atol=ATOL, device="cpu", wrt="y0")


def test_register_budget_error_points_to_split(lorenz):
    prob, y0, params = lorenz
    big = np.concatenate([params] * 6, axis=1)              # P = 18: D*(1+P) = 57 > 48 (vern7)
    with pytest.raises(RuntimeError, match="split=True"):
        gradsolve.solve_sensitivity(prob, y0, big, rtol=RTOL, atol=ATOL, device="cuda",
                                    tableau="vern7")


def test_shape_errors(lorenz):
    prob, y0, params = lorenz
    with pytest.raises(ValueError, match="y0"):
        gradsolve.solve_sensitivity(prob, y0[:, :2], params, rtol=RTOL, atol=ATOL,
                                    device="cpu")
    with pytest.raises(ValueError, match="params"):
        gradsolve.solve_sensitivity(prob, y0, params[:, 0], rtol=RTOL, atol=ATOL,
                                    device="cpu")


def test_module_level_host_solve_matches_public_call(lorenz):
    """The host-side helper kept for external scripts returns the same (y, S)."""
    prob, y0, params = lorenz
    yf, S = fs.solve_sensitivity(prob, y0, params, rtol=RTOL, atol=ATOL, device="cpu",
                                 tableau="tsit5")
    yf2, S2, _, _ = gradsolve.solve_sensitivity(prob, y0, params, rtol=RTOL, atol=ATOL,
                                                device="cpu", tableau="tsit5")
    assert _rel(yf2, yf) < 1e-12 and _rel(S2, S) < 1e-12
