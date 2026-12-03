"""L3: the fused Verner 7(6) explicit kernel (``tableau="vern7"`` /
``engine="warp_vern7"``).

CPU-only throughout (Warp's CPU backend needs no NVIDIA GPU). Guarded with
``pytest.importorskip("warp")`` so a warp-less env skips cleanly. Asserts, on the Van der Pol
field (the fused kernel's real ``vdp`` field, so ``problem.name == "vdp"`` routes
``warp_replay.record`` to it):

* the fused Vern7 forward's accept/reject sequence is bit-identical to the numpy Vern7
  reference ``method.record_adaptive(VERN7_METHOD, ...)``, and the final state agrees to 1e-9;
* the Vern7 mesh replayed with ``replay_vern7_jax`` reproduces the record, and replaying it
  with the WRONG tableau (the Tsit5 replay) does not;
* reverse-mode gradients through ``make_replay_closure(tableau="vern7")`` (params) and
  ``make_replay_kernel(tableau="vern7")`` (y0) match central finite differences;
* ``engine="warp_vern7"`` is routed, labels the result ``warp_vern7_adaptive`` with fewer
  accepted steps than ``warp_ode`` at a tight tolerance, and its dense grad output has the
  ``(n, k, dim)`` shape and matches ``vern7_replay``; ``saveat`` on the fused forward raises;
* ``choose_engine`` never returns it and ``DECISION_MAP`` is unchanged;
* an unknown tableau raises naming both accepted names, and the f32 kernel builds and records.
"""
from __future__ import annotations

import numpy as np
import pytest

wp = pytest.importorskip("warp")

import jax  # noqa: E402 (after importorskip)
import jax.numpy as jnp  # noqa: E402

import gradsolve  # noqa: E402
import gradsolve.api as api  # noqa: E402
from gradsolve.dispatch import DECISION_MAP, choose_engine  # noqa: E402
from gradsolve.solvers.method import record_adaptive  # noqa: E402
from gradsolve.solvers.vern7_replay import replay_vern7_jax  # noqa: E402
from gradsolve.solvers.vern7_step import VERN7_METHOD  # noqa: E402
from gradsolve.warp import _warp_kernel, warp_ode, warp_replay  # noqa: E402

RTOL, ATOL = 1e-6, 1e-9
DEVICE = "cpu"


class VdPProblem:
    """Van der Pol oscillator; p = [mu]. Matches ``_warp_kernel.make_vdp_field`` verbatim so
    ``problem.name == 'vdp'`` routes the fused kernel's real VdP field."""

    name = "vdp"
    dim = 2
    t0 = 0.0
    t1 = 1.0
    is_stiff = False

    @staticmethod
    def f_jax(t, y, p):
        x, v = y[0], y[1]
        mu = p[0]
        return jnp.stack([v, mu * ((1.0 - x * x) * v - x)])

    @staticmethod
    def f_np(t, y, p):
        x, v = y[0], y[1]
        mu = p[0]
        return np.array([v, mu * ((1.0 - x * x) * v - x)])


def _vdp_batch():
    y0 = np.array([[2.0, 0.0], [1.5, -0.5], [0.6, 1.0]], dtype=np.float64)
    mu = np.array([0.6, 1.2, 0.9], dtype=np.float64)
    return y0, mu.reshape(-1, 1)


def _central_fd_grad(loss, x, eps=1e-6):
    g = np.zeros_like(x)
    for i in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[i] += eps
        xm[i] -= eps
        g[i] = (float(loss(jnp.asarray(xp))) - float(loss(jnp.asarray(xm)))) / (2 * eps)
    return g


def _rel_err(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


# --- 1. forward parity with the numpy Vern7 reference ---------------------------------

def test_vdp_vern7_forward_matches_numpy_reference():
    prob = VdPProblem()
    y0, params = _vdp_batch()
    n = y0.shape[0]
    dt0 = (prob.t1 - prob.t0) / 100.0

    y_warp, n_acc, _dts_padded = warp_replay.record(
        prob, y0, params, rtol=RTOL, atol=ATOL, max_steps=4096, device=DEVICE,
        tableau="vern7")

    # n_rej comes straight off the kernel; record() drops it, so re-derive it from _launch.
    _yf, acc, rej, _st, _d = warp_ode._launch(
        y0, params[:, 0], t0=prob.t0, t1=prob.t1, rtol=RTOL, atol=ATOL, dt0=dt0,
        max_steps=4096, record=0, device=DEVICE, field_key="vdp", dim=2, tableau="vern7")

    for j in range(n):
        f = lambda t, y, p=params[j]: prob.f_np(t, y, p)  # noqa: E731
        y_ref, dts_ref, n_rej_ref, status = record_adaptive(
            VERN7_METHOD, f, y0[j], prob.t0, prob.t1, RTOL, ATOL, dt0, 4096)
        assert status == 0, f"reference traj {j} did not reach t1"
        assert int(n_acc[j]) == len(dts_ref), (
            f"traj {j}: accepted {n_acc[j]} != reference {len(dts_ref)}")
        assert int(rej[j]) == int(n_rej_ref), (
            f"traj {j}: rejected {rej[j]} != reference {n_rej_ref}")
        np.testing.assert_allclose(
            y_warp[j], y_ref, rtol=0, atol=1e-9,
            err_msg=f"traj {j}: fused Vern7 forward vs numpy Vern7 reference")


# --- 2. the Vern7 mesh replays back (and the wrong tableau does not) -------------------

def test_vdp_vern7_replay_reproduces_record():
    prob = VdPProblem()
    y0, params = _vdp_batch()

    y_warp, _n_acc, dts_padded = warp_replay.record(
        prob, y0, params, rtol=RTOL, atol=ATOL, max_steps=4096, device=DEVICE,
        tableau="vern7")

    y_vern7 = np.asarray(replay_vern7_jax(prob, y0, params, dts_padded))
    np.testing.assert_allclose(
        y_vern7, y_warp, rtol=0, atol=1e-9,
        err_msg="replay_vern7_jax does not reproduce the fused Vern7 forward")

    # Replaying the Vern7 mesh with the Tsit5 arithmetic is a DIFFERENT integrator: it must
    # NOT reproduce the record (guards against wiring the wrong replay to the vern7 mesh).
    y_wrong = np.asarray(warp_replay.replay_solve_jax(prob, y0, params, dts_padded))
    assert not np.allclose(y_wrong, y_warp, rtol=0, atol=1e-6), (
        "the Tsit5 replay of the Vern7 mesh matched the record — the replay tableau is not "
        "actually tableau-specific")


# --- 3. gradient vs finite differences ------------------------------------------------

def test_vdp_vern7_grad_matches_fd():
    prob = VdPProblem()
    y0, params = _vdp_batch()
    n, p_dim = params.shape

    # params grad through make_replay_closure(tableau="vern7")
    closure = warp_replay.make_replay_closure(
        prob, y0, params, rtol=RTOL, atol=ATOL, max_steps=4096, device=DEVICE,
        tableau="vern7")

    def loss_p(p_flat):
        yf = closure(p_flat.reshape(n, p_dim))
        return jnp.sum(yf ** 2)

    xp = params.reshape(-1)
    g_p = np.asarray(jax.grad(loss_p)(jnp.asarray(xp)))
    rel_p = _rel_err(g_p, _central_fd_grad(loss_p, xp))
    assert rel_p < 1e-5, f"vern7 grad wrt params rel err {rel_p:.3e} >= 1e-5"

    # y0 grad through the two-argument make_replay_kernel(tableau="vern7")
    kernel = warp_replay.make_replay_kernel(
        prob, y0, params, rtol=RTOL, atol=ATOL, max_steps=4096, device=DEVICE,
        tableau="vern7")

    def loss_y(y_flat):
        yf = kernel(y_flat.reshape(n, prob.dim), params)
        return jnp.sum(yf ** 2)

    xy = y0.reshape(-1)
    g_y = np.asarray(jax.grad(loss_y)(jnp.asarray(xy)))
    rel_y = _rel_err(g_y, _central_fd_grad(loss_y, xy))
    assert rel_y < 1e-5, f"vern7 grad wrt y0 rel err {rel_y:.3e} >= 1e-5"


# --- 4. engine routing, label, step count, dense output -------------------------------

def test_warp_vern7_engine_routed():
    prob = VdPProblem()
    y0, params = _vdp_batch()
    tol = 1e-9

    # warp_ode.solve's own label carries the tableau; the routed api.solve re-stamps the
    # registry key (as it does for every engine), so both labels are checked at their level.
    direct = warp_ode.solve(prob, y0, params, rtol=tol, atol=tol, device=DEVICE,
                            tableau="vern7")
    assert direct.solver == "warp_vern7_adaptive"

    res_v7 = gradsolve.solve(prob, y0, params, engine="warp_vern7", rtol=tol, atol=tol)
    assert res_v7.solver == "warp_vern7"
    assert np.all(res_v7.accepted_steps > 0)

    res_t5 = gradsolve.solve(prob, y0, params, engine="warp_ode", rtol=tol, atol=tol)
    assert res_v7.accepted_steps.mean() < res_t5.accepted_steps.mean(), (
        "the higher-order Vern7 kernel should take fewer accepted steps at a tight tolerance")
    # same final state (both integrate the same problem to the same tolerance)
    np.testing.assert_allclose(res_v7.y_final, res_t5.y_final, rtol=1e-6, atol=1e-8)

    # grad_closure routes to warp_vern7 for a registered field
    c = gradsolve.grad_closure(prob, y0, params, engine="warp_vern7", wrt="params")
    assert c.route.actual == "warp_vern7"

    # saveat on the fused forward now runs the in-kernel dense output (L2): one launch,
    # routed as warp_vern7, (n, k, dim).
    ts = np.array([0.4, 0.8, 1.0])
    res_dense = gradsolve.solve(prob, y0, params, engine="warp_vern7", saveat=ts,
                                rtol=tol, atol=tol)
    assert res_dense.solver == "warp_vern7" and res_dense.route.actual == "warp_vern7"
    assert res_dense.y_saved.shape == (y0.shape[0], ts.size, prob.dim)

    # saveat on grad_closure gives a (n, k, dim) time series matching the vern7 replay;
    # the fused forward dense output matches that record + replay to the FMA parity floor
    # (same record tolerance, so the same frozen mesh).
    c_dense = gradsolve.grad_closure(
        prob, y0, params, engine="warp_vern7", saveat=ts, wrt="params",
        rtol=tol, atol=tol)
    out = np.asarray(c_dense(jnp.asarray(params)))
    assert out.shape == (y0.shape[0], ts.size, prob.dim)
    np.testing.assert_allclose(res_dense.y_saved, out, rtol=0, atol=1e-8)


# --- 5. dispatch is unchanged (opt-in only) -------------------------------------------

def test_dispatch_unchanged():
    for dim in (1, 3, 16, 64, 65):
        for stiff in (False, True):
            for need_grad in (False, True):
                assert choose_engine(
                    dim=dim, stiff=stiff, need_grad=need_grad) != "warp_vern7"
    assert len(DECISION_MAP) == 9
    assert all(row["engine"] != "warp_vern7" for row in DECISION_MAP)


# --- 6. unknown tableau raises; f32 builds --------------------------------------------

def test_unknown_tableau_raises():
    with pytest.raises(ValueError) as exc:
        _warp_kernel._make_kernel("vdp", 2, "float64", tableau="dopri8")
    msg = str(exc.value)
    assert "tsit5" in msg and "vern7" in msg

    # the f32 Vern7 kernel builds and records
    prob = VdPProblem()
    y0, params = _vdp_batch()
    y_warp, n_acc, _dts = warp_replay.record(
        prob, y0.astype(np.float32), params.astype(np.float32),
        rtol=1e-5, atol=1e-6, max_steps=4096, device=DEVICE, tableau="vern7",
        precision="float32")
    assert np.all(n_acc > 0)
    assert y_warp.dtype == np.float32
