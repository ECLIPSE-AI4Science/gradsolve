"""L1 — fused stiff Rosenbrock23 kernel: non-finite handling, per-trajectory initial
step, and the step-underflow status.

Three CPU-only checks that guard the three behaviours the L1 change adds to the fused
kernel (``gradsolve/warp/_warp_rosenbrock.py``):

  * a non-finite error estimate / trial state is a rejection with the minimum step factor
    (no controller update), so a field that goes non-finite on an over-large first trial
    recovers instead of spinning to max_steps (the released kernel grew the step five-fold
    on a NaN error);
  * ``dt0=None`` gives each trajectory its own Hairer starting step, and the first accepted
    step never exceeds that estimate;
  * a field that is non-finite everywhere drives the step size to the underflow floor and is
    reported as status 2 (not silently NaN, and ``record_rosenbrock`` raises naming it).

Guarded on Warp like the other Warp-touching test modules.
"""
import numpy as np
import pytest

import gradsolve  # noqa: F401  (enables float64 on import)

wp = pytest.importorskip("warp")

import jax.numpy as jnp  # noqa: E402 (after importorskip)

from gradsolve import register_jax_field  # noqa: E402
from gradsolve.solvers.method import ROSENBROCK23_METHOD  # noqa: E402
from gradsolve.solvers.record_jax import record_adaptive_jax  # noqa: E402
from gradsolve.warp import warp_replay, warp_rosenbrock  # noqa: E402
from gradsolve.warp._warp_rosenbrock import (  # noqa: E402
    INIT_FRAC,
    INIT_H0_FLOOR_FRAC,
    INIT_H0_MULT,
    INIT_SMALL,
    INIT_SPAN_FRAC,
    INIT_TINY,
)

RTOL, ATOL = 1e-6, 1e-9


def _initial_step_np(f_np, t, y, p, span, rtol, atol):
    """NumPy transcription of the kernel's ``_initial_step`` (same constants, same order)."""
    eps4 = 4.0 * float(np.finfo(np.float64).eps)
    f0 = f_np(t, y, p)
    sc = atol + rtol * np.abs(y)
    d0 = np.sqrt(np.mean((y / sc) ** 2))
    d1 = np.sqrt(np.mean((f0 / sc) ** 2))
    if d0 < INIT_SMALL or d1 < INIT_SMALL:
        h0 = INIT_SPAN_FRAC * span
    else:
        h0 = min(INIT_FRAC * d0 / d1, span)
    f1 = f_np(t + h0, y + h0 * f0, p)
    d2 = np.sqrt(np.mean(((f1 - f0) / sc) ** 2)) / h0
    m = max(d1, d2)
    if m <= INIT_TINY:
        h1 = max(INIT_SPAN_FRAC * span, INIT_H0_FLOOR_FRAC * h0)
    else:
        h1 = (INIT_FRAC / m) ** (1.0 / 3.0)
    floor = eps4 * max(abs(t), span)
    return float(np.clip(min(INIT_H0_MULT * h0, h1), 4.0 * floor, span))


# ------------------------------------------------------------------------------------
# 1. Non-finite trial shrinks the step and the solve still reaches t1.
# ------------------------------------------------------------------------------------

def _l1_sqrt_jax(t, y, p):
    # f = [1 - sqrt(y0), -y1]: an over-large first trial drives y0 negative, so sqrt() is
    # NaN and the error estimate is non-finite. Fixed point [1, 0].
    return jnp.stack([1.0 - jnp.sqrt(y[0]), -y[1]])


def test_nonfinite_trial_shrinks_and_reaches_t1():
    register_jax_field("l1_sqrt", _l1_sqrt_jax, 2, 1, stiff=True)
    y0 = np.array([[4.0, 1.0]])
    p = np.array([[0.0]])
    t0, t1, dt0 = 0.0, 100.0, 1e4

    yf, acc, rej, st, _ = warp_rosenbrock._launch(
        y0, p, t0=t0, t1=t1, rtol=RTOL, atol=ATOL, dt0=dt0, max_steps=50000,
        record=0, device="cpu", field_key="l1_sqrt", dim=2)

    assert st[0] == 0, f"did not reach t1 (status={st[0]})"
    assert rej[0] >= 1, "expected at least one rejected non-finite trial"
    assert np.isfinite(yf[0]).all()
    np.testing.assert_allclose(yf[0], [1.0, np.exp(-100.0)], rtol=0, atol=1e-6)

    # bit-identical accept/reject counts to the device JAX recorder, which already
    # implements the non-finite shrink rule (dt <- h*FAC_MIN, no controller update).
    _yf, _dts, na_j, nr_j = record_adaptive_jax(
        ROSENBROCK23_METHOD, _l1_sqrt_jax, y0, p, t0, t1, rtol=RTOL, atol=ATOL, dt0=dt0)
    assert int(acc[0]) == int(na_j[0]), f"accepted {acc[0]} != recorder {na_j[0]}"
    assert int(rej[0]) == int(nr_j[0]), f"rejected {rej[0]} != recorder {nr_j[0]}"


# ------------------------------------------------------------------------------------
# 2. dt0=None -> per-trajectory Hairer estimate; first accepted step <= estimate.
# ------------------------------------------------------------------------------------

def _robertson_np(t, y, p):
    k1, k2, k3 = float(p[0]), float(p[1]), float(p[2])
    y0, y1, y2 = float(y[0]), float(y[1]), float(y[2])
    return np.array([-k1 * y0 + k3 * y1 * y2,
                     k1 * y0 - k3 * y1 * y2 - k2 * y1 * y1,
                     k2 * y1 * y1], dtype=np.float64)


def test_default_dt0_estimate():
    y0 = np.array([[1.0, 0.0, 0.0], [0.9, 0.05, 0.05], [0.8, 0.1, 0.1]])
    params = np.array([[0.4, 20.0, 5.0], [0.5, 25.0, 6.0], [0.35, 15.0, 4.0]])
    t0, t1 = 0.0, 0.5
    span = t1 - t0
    common = dict(t0=t0, t1=t1, rtol=RTOL, atol=ATOL, max_steps=50000, record=1,
                  device="cpu", field_key="robertson", dim=3)

    yN, accN, _rejN, stN, dtsN = warp_rosenbrock._launch(y0, params, dt0=None, **common)
    yS, accS, _rejS, stS, _dtsS = warp_rosenbrock._launch(
        y0, params, dt0=span / 100.0, **common)

    assert (stN == 0).all(), f"status not all 0: {stN}"
    assert (stS == 0).all()
    np.testing.assert_allclose(yN, yS, rtol=1e-6, atol=0)
    for j in range(y0.shape[0]):
        est = _initial_step_np(_robertson_np, t0, y0[j], params[j], span, RTOL, ATOL)
        first = float(dtsN[0, j])   # first accepted step of trajectory j
        assert first <= est * (1.0 + 1e-12), (
            f"traj {j}: first accepted dt {first:.6e} exceeds estimate {est:.6e}")
        assert abs(int(accN[j]) - int(accS[j])) <= 30, (
            f"traj {j}: accepted {accN[j]} vs span/100 {accS[j]} differ by > 30")


# ------------------------------------------------------------------------------------
# 3. A field that is non-finite everywhere reports status 2 (step underflow).
# ------------------------------------------------------------------------------------

def _l1_nan_jax(t, y, p):
    # sqrt of a strictly negative argument -> NaN for every component and every state.
    # Written component-wise (like _l1_sqrt_jax) so the analytic-Jacobian translator stays
    # in its supported subset (a vectorised ``y * y`` trips its broadcast handling).
    return jnp.stack([jnp.sqrt(-1.0 - y[0] * y[0]), jnp.sqrt(-1.0 - y[1] * y[1])])


class _NanProblem:
    name = "l1_nan"
    dim = 2
    t0 = 0.0
    t1 = 100.0
    is_stiff = True

    @staticmethod
    def f_jax(t, y, p):
        return _l1_nan_jax(t, y, p)


def test_underflow_reports_status_2():
    register_jax_field("l1_nan", _l1_nan_jax, 2, 1, stiff=True)
    y0 = np.array([[1.0, 1.0], [2.0, 0.5]])
    p = np.array([[0.0], [0.0]])
    t0, t1 = 0.0, 100.0
    span = t1 - t0
    common = dict(t0=t0, t1=t1, rtol=RTOL, atol=ATOL, max_steps=50000, record=0,
                  device="cpu", field_key="l1_nan", dim=2)

    for dt0 in (span / 100.0, None):
        yf, acc, rej, st, _ = warp_rosenbrock._launch(y0, p, dt0=dt0, **common)
        assert (st == 2).all(), f"dt0={dt0}: status {st} (expected all 2)"
        assert (acc == 0).all(), f"dt0={dt0}: acc {acc} (expected all 0)"
        assert ((rej >= 15) & (rej <= 40)).all(), f"dt0={dt0}: rej {rej} outside [15, 40]"
        assert np.isnan(yf).all()

    with pytest.raises(RuntimeError, match="underflow"):
        warp_replay.record_rosenbrock(_NanProblem(), y0, p, rtol=RTOL, atol=ATOL,
                                      device="cpu")
