"""Initial-step estimate after a non-finite start attempt (Rodas5P lanes).

A trajectory whose first attempts are non-finite continues once from the standard initial-step estimate;
every other trajectory takes the unchanged path, bit for bit.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import gradsolve  # noqa: F401
from gradsolve.solvers import initial_step, record_jax, rodas5p_replay, rodas5p_saveat
from gradsolve.solvers.rodas5p_replay import record_rodas5p
from gradsolve.solvers.rodas5p_saveat import rodas5p_solve_saveat
from gradsolve.solvers.rodas5p_step import rodas5p_trial_step


def robertson(t, y, p):
    y0, y1, y2 = y[..., 0], y[..., 1], y[..., 2]
    k1, k2, k3 = p[..., 0], p[..., 1], p[..., 2]
    return jnp.stack([-k1 * y0 + k3 * y1 * y2, k1 * y0 - k3 * y1 * y2 - k2 * y1 * y1, k2 * y1 * y1], axis=-1)


def hires(t, y, p):
    y1, y2, y3, y4, y5, y6, y7, y8 = (y[i] for i in range(8))
    return jnp.array([
        -1.71 * y1 + 0.43 * y2 + 8.32 * y3 + 0.0007,
        1.71 * y1 - 8.75 * y2,
        -10.03 * y3 + 0.43 * y4 + 0.035 * y5,
        8.32 * y2 + 1.71 * y3 - 1.12 * y4,
        -1.745 * y5 + 0.43 * y6 + 0.43 * y7,
        -280.0 * y6 * y8 + 0.69 * y4 + 1.71 * y5 - 0.43 * y6 + 0.69 * y7,
        280.0 * y6 * y8 - 1.81 * y7,
        -280.0 * y6 * y8 + 1.81 * y7])


def decay(t, y, p):
    return jnp.array([-p[0] * y[0], -1000.0 * (y[1] - jnp.cos(t))])


# A Robertson trajectory whose first attempts are non-finite: horizon 1e4, rate k2 = 3.909e7 (rtol 1e-3, atol 1e-6).
P_PLANTED = np.array([0.04, 3.90908722e7, 1.0e4])
Y0_ROB = np.array([1.0, 0.0, 0.0])
RTOL, ATOL = 1e-3, 1e-6


def _radau(f, y0, p, t):
    s = solve_ivp(lambda tt, yy: np.asarray(f(tt, yy, p)), (0.0, t), y0, method="Radau", rtol=1e-12, atol=1e-14)
    return s.y[:, -1]


def _wrms(e, sc):
    return float(np.sqrt(np.mean((e / sc) ** 2)))


def _first_step_error(y0, p, h):
    y1 = np.asarray(rodas5p_trial_step(robertson, 0.0, jnp.asarray(y0), h, jnp.asarray(p)).y_next)
    ref = _radau(robertson, y0, p, h)
    return _wrms(y1 - ref, ATOL + RTOL * np.maximum(np.abs(y0), np.abs(y1)))


@pytest.mark.parametrize("recorder", ["jax", "host"])
def test_planted_start_finishes_and_first_step_error_bounded(recorder):
    yf, dts, n_acc, n_rej = record_rodas5p(
        robertson, Y0_ROB[None], P_PLANTED[None], 0.0, 1e4, rtol=RTOL, atol=ATOL, recorder=recorder)
    assert _first_step_error(Y0_ROB, P_PLANTED, float(dts[0, 0])) <= 10.0
    ref = _radau(robertson, Y0_ROB, P_PLANTED, 1e4)
    assert _wrms(yf[0] - ref, ATOL + RTOL * np.abs(ref)) <= 1.0


def test_planted_start_saveat_status_zero_and_first_step_error_bounded():
    _yf, dts, _na, _nr = record_rodas5p(
        robertson, Y0_ROB[None], P_PLANTED[None], 0.0, 1e4, rtol=RTOL, atol=ATOL, recorder="host")
    h1 = float(dts[0, 0])
    r = rodas5p_solve_saveat(robertson, 0.0, jnp.asarray(Y0_ROB), jnp.asarray([h1, 1e4]), jnp.asarray(P_PLANTED),
                             rtol=RTOL, atol=ATOL, start_restart=True)
    assert int(r.status) == 0
    y1 = np.asarray(r.ys[0])
    ref1 = _radau(robertson, Y0_ROB, P_PLANTED, h1)
    assert _wrms(y1 - ref1, ATOL + RTOL * np.maximum(np.abs(Y0_ROB), np.abs(y1))) <= 10.0
    ref = _radau(robertson, Y0_ROB, P_PLANTED, 1e4)
    assert _wrms(np.asarray(r.ys[1]) - ref, ATOL + RTOL * np.abs(ref)) <= 1.0


def test_planted_lanes_agree_on_the_mesh():
    args = (robertson, Y0_ROB[None], P_PLANTED[None], 0.0, 1e4)
    _, dts_j, nj, rj = record_rodas5p(*args, rtol=RTOL, atol=ATOL, recorder="jax")
    _, dts_h, nh, rh = record_rodas5p(*args, rtol=RTOL, atol=ATOL, recorder="host")
    r = rodas5p_solve_saveat(robertson, 0.0, jnp.asarray(Y0_ROB), jnp.asarray([1e4]), jnp.asarray(P_PLANTED),
                             rtol=RTOL, atol=ATOL, start_restart=True)
    assert nj[0] == nh[0] == int(r.n_accepted) and rj[0] == rh[0] == int(r.n_rejected)
    np.testing.assert_allclose(dts_j, dts_h, rtol=1e-6)


def test_estimate_formula_on_a_linear_problem():
    f = lambda t, y, p: -p[0] * y   # noqa: E731
    y = jnp.array([1.0, 2.0])
    p = jnp.array([50.0])
    h = float(initial_step.initial_step_estimate(f, 0.0, y, p, 1e-6, 1e-9, 10.0))
    sc = 1e-9 + 1e-6 * np.abs(np.asarray(y))
    d0 = np.sqrt(np.mean((np.asarray(y) / sc) ** 2))
    d1 = np.sqrt(np.mean((50.0 * np.asarray(y) / sc) ** 2))
    h0 = 0.01 * d0 / d1
    d2 = np.sqrt(np.mean(((-50.0 * (np.asarray(y) - h0 * 50.0 * np.asarray(y)) + 50.0 * np.asarray(y)) / sc) ** 2)) / h0
    expect = min(100 * h0, (0.01 / max(d1, d2)) ** 0.2, 10.0)
    assert h == pytest.approx(expect, rel=1e-10)
    # clamped to the remaining interval
    assert float(initial_step.initial_step_estimate(f, 9.99999, y, p, 1e-6, 1e-9, 10.0)) <= 1e-5 + 1e-12


def _disable_estimate(monkeypatch):
    """Make the estimate return NaN: the lanes then keep the fixed shrink, i.e. the path without a restart."""
    nan = lambda f, t, y, p, rtol, atol, t_end, **kw: jnp.full((), jnp.nan, dtype=jnp.asarray(y).dtype)   # noqa: E731
    for mod in (record_jax, rodas5p_replay, rodas5p_saveat):
        monkeypatch.setattr(mod, "initial_step_estimate", nan)
    record_jax._JIT_CACHE.clear()


def _hires_batch(n=6):
    rng = np.random.default_rng(0)
    y0 = np.zeros((n, 8))
    y0[:, 0] = 1.0
    y0[:, 7] = 0.0057 * (1.0 + 0.3 * rng.uniform(size=n))
    return y0, np.ones((n, 1))


def _nonstiff_batch(n=5):
    y0 = np.stack([np.linspace(0.5, 1.5, n), np.linspace(0.2, 0.9, n)], axis=1)
    return y0, np.tile([5.0, 0.0], (n, 1))


CASES = {"hires": (hires, 321.8122, _hires_batch, 1e-6, 1e-9),
         "decay": (decay, 2.0, _nonstiff_batch, 1e-6, 1e-9)}


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("recorder", ["jax", "host"])
def test_unaffected_trajectories_are_bitwise_unchanged(case, recorder, monkeypatch):
    f, t1, batch, rtol, atol = CASES[case]
    y0, p = batch()
    kw = dict(rtol=rtol, atol=atol, recorder=recorder)
    with_est = record_rodas5p(f, y0, p, 0.0, t1, **kw)
    _disable_estimate(monkeypatch)
    without = record_rodas5p(f, y0, p, 0.0, t1, **kw)
    for a, b in zip(with_est, without):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("case", sorted(CASES))
def test_saveat_unaffected_trajectories_are_bitwise_unchanged(case, monkeypatch):
    f, t1, batch, rtol, atol = CASES[case]
    y0, p = batch()
    ts = jnp.asarray(np.linspace(t1 / 10, t1, 5))

    def run():
        one = lambda y, pp: rodas5p_solve_saveat(f, 0.0, y, ts, pp, rtol=rtol, atol=atol,   # noqa: E731
                                                 start_restart=True)
        r = jax.jit(jax.vmap(one))(jnp.asarray(y0), jnp.asarray(p))
        return [np.asarray(x) for x in r]

    with_est = run()
    _disable_estimate(monkeypatch)
    jax.clear_caches()
    without = run()
    for a, b in zip(with_est, without):
        assert np.array_equal(a, b)


def test_restart_triggers_at_most_once_per_trajectory(monkeypatch):
    calls = []
    real = rodas5p_replay.initial_step_estimate

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(rodas5p_replay, "initial_step_estimate", counting)
    record_rodas5p(robertson, Y0_ROB[None], P_PLANTED[None], 0.0, 1e4, rtol=RTOL, atol=ATOL, recorder="host")
    assert len(calls) == 1
    calls.clear()
    y0, p = _nonstiff_batch(1)
    record_rodas5p(decay, y0, p, 0.0, 2.0, rtol=1e-6, atol=1e-9, recorder="host")
    assert calls == []


# Outputs of the previous code (start_restart=False must reproduce them bit for bit), Robertson with k1 = 0.04, k3 = 1e4,
# y0 = (1, 0, 0), horizon 1e4, atol = 1e-3 rtol.
K2_2577 = 36696677.70066328
PIN_2577 = dict(first_dt=0.0016354414368926614, n_acc=31, n_rej=14,
                y_jax=[0.09411148020654017, 4.1485719133334513e-07, 0.9058881049362695],
                y_host=[0.09411148020654041, 4.1485719133334566e-07, 0.9058881049362706],
                y_saveat=[0.09411148020653967, 4.1485719133334296e-07, 0.9058881049362698])
K2_2257 = 42746854.69818293
PIN_2257 = dict(n_acc=41, n_rej=12, first_dt=0.0012800000000000005,
                y_jax=[0.08492537116055222, 3.7058678280071953e-07, 0.9150742582526654])


def _p(k2):
    return np.array([0.04, k2, 1.0e4])


@pytest.mark.parametrize("recorder", ["jax", "host"])
def test_start_restart_false_fails_as_before_on_the_planted_case(recorder):
    with pytest.raises(RuntimeError, match="underflow floor|collapsed"):
        record_rodas5p(robertson, Y0_ROB[None], P_PLANTED[None], 0.0, 1e4, rtol=RTOL, atol=ATOL,
                       recorder=recorder, start_restart=False)


def test_start_restart_false_saveat_status_two_as_before():
    r = rodas5p_solve_saveat(robertson, 0.0, jnp.asarray(Y0_ROB), jnp.asarray([1e4]), jnp.asarray(P_PLANTED),
                             rtol=RTOL, atol=ATOL, start_restart=False)
    assert int(r.status) == 2 and int(r.n_accepted) == 60 and int(r.n_rejected) == 69


@pytest.mark.parametrize("recorder", ["jax", "host"])
@pytest.mark.parametrize("k2, rtol, pin", [(K2_2577, 1e-3, PIN_2577), (K2_2257, 1e-4, PIN_2257)])
def test_start_restart_false_reproduces_previous_output_bitwise(recorder, k2, rtol, pin):
    yf, dts, n_acc, n_rej = record_rodas5p(
        robertson, Y0_ROB[None], _p(k2)[None], 0.0, 1e4, rtol=rtol, atol=1e-3 * rtol, recorder=recorder,
        start_restart=False)
    assert (int(n_acc[0]), int(n_rej[0])) == (pin["n_acc"], pin["n_rej"])
    # the first step is pinned to 1e-14 relative: its last bits depend on the NumPy version on some platforms
    # (macOS arm64 with NumPy 1.x)
    np.testing.assert_allclose(float(dts[0, 0]), pin["first_dt"], rtol=1e-14, atol=0.0)
    if recorder == "jax" or "y_host" in pin:
        # step counts are exact; the final state is pinned to 1e-12 relative, because its last bits differ
        # between platforms (the bitwise comparison with the previous code ran both trees on one machine)
        np.testing.assert_allclose(yf[0], pin["y_jax" if recorder == "jax" else "y_host"], rtol=1e-12, atol=0.0)


def test_start_restart_false_saveat_reproduces_previous_output_bitwise():
    ts = jnp.asarray(np.geomspace(1e-2, 1e4, 6))
    one = lambda y, pp, **kw: rodas5p_solve_saveat(robertson, 0.0, y, ts, pp, rtol=1e-3, atol=1e-6, **kw)   # noqa: E731
    args = (jnp.asarray(Y0_ROB)[None], jnp.asarray(_p(K2_2577))[None])
    r0 = jax.jit(jax.vmap(lambda y, pp: one(y, pp, start_restart=False)))(*args)
    rd = jax.jit(jax.vmap(lambda y, pp: one(y, pp)))(*args)   # the default is False
    assert all(np.array_equal(a, b) for a, b in zip(r0, rd))
    r = jax.tree_util.tree_map(lambda a: a[0], r0)
    assert (int(r.n_accepted), int(r.n_rejected), int(r.status)) == (31, 14, 0)
    # Counts and the default-equals-False identity are exact; the state differs from a 512-trajectory batch run by
    # round-off only (XLA's fused arithmetic depends on the batch size), so it is pinned to 1e-12.
    np.testing.assert_allclose(np.asarray(r.ys[-1]), PIN_2577["y_saveat"], rtol=1e-12, atol=0)
