"""The general-lane device recorder treats a non-finite explicit trial step as a rejection.

Before this rule, ``record_adaptive_jax`` set status 1 (exhausted) and stopped a trajectory the
moment an explicit method produced a non-finite trial state — the sapphire population model drops
1.6-3 percent of galaxies exactly there, on a too-large trial step that a bounded shrink recovers
from. Now a non-finite explicit trial shrinks the step by ``FAC_MIN`` (as the stiff kernel already
does) and the integration carries on, so a transient overflow no longer ends the trajectory. A
field that stays non-finite everywhere still terminates on ``max_steps`` (status 1).
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

import gradsolve  # noqa: F401  (enables jax x64)
from gradsolve.solvers.method import TSIT5_METHOD
from gradsolve.solvers.record_jax import record_adaptive_jax
from gradsolve.solvers.tsit5_replay import tsit5_adaptive

_K = 1.0e4  # fast relaxation -> the default first step is unstable for explicit Tsit5


def _f_overflow(t, y, p):
    """Relaxes gently to y*=0.1, but a too-large explicit trial overshoots the |y|<=1 band into a
    non-finite derivative. The true trajectory never leaves the band, so a shrunk step recovers and
    the solve reaches t1."""
    del t, p
    rhs = -_K * (y - 0.1)
    return jnp.where(jnp.abs(y) > 1.0, jnp.inf, rhs)


def _f_finite(t, y, p):
    """A benign non-stiff field; no trial is ever non-finite."""
    del t
    return -p[0] * y


def test_nonfinite_explicit_trial_recovers_and_reaches_t1():
    y0 = np.array([[0.15]])
    params = np.array([[0.0]])
    yf, dts, n_acc, n_rej = record_adaptive_jax(
        TSIT5_METHOD, _f_overflow, y0, params, 0.0, 1.0, rtol=1e-6, atol=1e-9)
    # Reached t1 (no RuntimeError raised => status 0 on every row) with at least one rejection
    # from the shrink on the non-finite first trials, and a finite final state near the attractor.
    assert n_rej[0] >= 1
    assert np.isfinite(yf).all()
    np.testing.assert_allclose(yf[0, 0], 0.1, atol=1e-6)
    assert dts[0, : int(n_acc[0])].sum() > 0.0


def test_permanently_nonfinite_field_still_terminates_on_max_steps():
    """A field that is non-finite for every state cannot recover; the trajectory must stop on
    max_steps (status 1 -> RuntimeError), not spin forever."""
    def f_bad(t, y, p):
        del t, y, p
        return jnp.array([jnp.inf])

    import pytest
    with pytest.raises(RuntimeError, match="exhausted max_steps"):
        record_adaptive_jax(TSIT5_METHOD, f_bad, np.array([[1.0]]), np.array([[0.0]]),
                            0.0, 1.0, rtol=1e-6, atol=1e-9, max_steps=50)


def test_finite_path_unchanged():
    """On a benign field the recorder is unaffected by the rule: accepted/rejected counts are
    exactly the host loop's and the final state agrees to the documented FMA floor."""
    y0 = np.array([[2.0]])
    params = np.array([[3.0]])
    yf, dts, n_acc, n_rej = record_adaptive_jax(
        TSIT5_METHOD, _f_finite, y0, params, 0.0, 1.0, rtol=1e-6, atol=1e-9)

    def f_host(t, yv, p=params[0]):
        return np.asarray(_f_finite(t, jnp.asarray(yv), jnp.asarray(p)), dtype=np.float64)

    y_h, dts_h, n_rej_h, status_h = tsit5_adaptive(
        f_host, y0[0], 0.0, 1.0, 1e-6, 1e-9, 0.01, 50000)
    assert status_h == 0
    assert int(n_acc[0]) == dts_h.shape[0]      # accepted counts are integer-exact vs the host loop
    assert int(n_rej[0]) == int(n_rej_h)
    np.testing.assert_allclose(yf[0], y_h, rtol=1e-8, atol=1e-10)


def test_host_recorders_share_the_rule():
    """The numpy host loops (Tsit5's tsit5_adaptive and the method-generic record_adaptive behind
    Vern7) take the same rule: a non-finite trial is a rejection that shrinks by FAC_MIN. Before it,
    NaN reached dt through max/min and the loop ran to max_steps."""
    from gradsolve.solvers.tsit5_replay import record_tsit5_jax
    from gradsolve.solvers.vern7_replay import record_vern7

    y0 = np.array([[0.15]])
    params = np.array([[0.0]])
    yf, dts, n_acc, n_rej = record_tsit5_jax(_f_overflow, y0, params, 0.0, 1.0, rtol=1e-6,
                                             atol=1e-9, recorder="host", return_rejected=True)
    assert n_rej[0] >= 1
    np.testing.assert_allclose(yf[0, 0], 0.1, atol=1e-6)
    yv, dv, nv = record_vern7(_f_overflow, y0, params, 0.0, 1.0, rtol=1e-6, atol=1e-9,
                              recorder="host")
    np.testing.assert_allclose(yv[0, 0], 0.1, atol=1e-6)


def test_public_solve_recovers_at_small_and_large_n():
    """solve(engine="tsit5_replay") on the CPU takes the host loop below 32 trajectories and the
    device recorder above; both reach t1 on the overflowing field."""
    class _P:
        name = "unit_nonfinite_overflow"
        dim = 1
        t0 = 0.0
        t1 = 1.0
        is_stiff = False

        def f_jax(self, t, y, p):
            return _f_overflow(t, y, p)

    for n in (1, 40):
        y0 = np.linspace(0.12, 0.9, n)[:, None]
        res = gradsolve.solve(_P(), y0, np.zeros((n, 1)), engine="tsit5_replay", rtol=1e-6,
                              atol=1e-9)
        np.testing.assert_allclose(np.asarray(res.y_final)[:, 0], 0.1, atol=1e-6)
