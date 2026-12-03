"""The cuda_rodas5p calls a downstream forward-sensitivity caller makes, pinned as public API.

The caller builds a tangent kernel with saves (``build(f, D, P, L, tangents=, sources=, src_row=,
controller=, residual_check=, cpu_threads=, device=)``), prepares JAX-array inputs
(``prepare_device(h, y0, params, t0=, t1=, rtol=, atol=, dt0=, save_times=, srctab=, order=, dy0=,
dparams=)``) and runs them (``run(h, inputs, max_steps=, block=)``). A renamed keyword, a changed
output layout or a CPU-placement regression breaks this file.

CPU only; imports only gradsolve (+ numpy, jax, pytest) and the sibling test modules.
"""
from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import cuda_rodas5p as cr
from tests._rodas5p_helpers import _CXX, _ROBER_K, _robertson

pytestmark = pytest.mark.skipif(_CXX is None, reason="no host C++ compiler on PATH")

NT, N, NSAVE = 2, 3, 4
RTOL, ATOL = 1e-10, 1e-14


def test_keyword_names_are_public_api():
    b = inspect.signature(cr.build).parameters
    for k in ("tangents", "sources", "src_row", "controller", "residual_check", "cpu_threads", "device"):
        assert b[k].kind is inspect.Parameter.KEYWORD_ONLY, k
    assert list(b)[:4] == ["f_jax", "D", "P", "L"]
    pd = inspect.signature(cr.prepare_device).parameters
    for k in ("t0", "t1", "rtol", "atol", "dt0", "save_times", "srctab", "order", "dy0", "dparams"):
        assert pd[k].kind is inspect.Parameter.KEYWORD_ONLY, k
    assert list(pd)[:3] == ["h", "y0", "params"]
    rn = inspect.signature(cr.run).parameters
    for k in ("max_steps", "block"):
        assert rn[k].kind is inspect.Parameter.KEYWORD_ONLY, k
    assert list(rn)[:2] == ["h", "inputs"]


def _build(cpu_threads):
    return cr.build(_robertson, 3, 3, 0, controller="gradsolve", device="cpu",
                    residual_check="componentwise", sources=lambda t, y, p, s: y, src_row=1,
                    tangents=NT, cpu_threads=cpu_threads)


def _case():
    rng = np.random.default_rng(7)
    y0 = np.tile([1.0, 0.0, 0.0], (N, 1))
    p = np.tile(_ROBER_K, (N, 1)) * (1.0 + 0.2 * rng.uniform(size=(N, 3)))
    dy0 = rng.normal(size=(NT, N, 3)) * 1e-2
    dp = rng.normal(size=(NT, N, 3)) * p[None]
    return y0, p, dy0, dp


def _go(h, y0, p, dy0, dp):
    ts = jnp.asarray(np.linspace(0.5, 5.0, NSAVE))
    # JAX arrays on the default device: covers the CPU-handle placement (_place_cpu)
    inp = cr.prepare_device(h, jnp.asarray(y0), jnp.asarray(p), t0=0.0, t1=5.0, rtol=RTOL, atol=ATOL,
                            dt0=None, save_times=ts, srctab=jnp.zeros((1, NSAVE)), order=None,
                            dy0=jnp.asarray(dy0), dparams=jnp.asarray(dp))
    return cr.run(h, inp, max_steps=50000, block=128)


def test_tangent_saves_outputs_and_threads(monkeypatch):
    y0, p, dy0, dp = _case()
    monkeypatch.setenv("GRADSOLVE_CPU_THREADS", "2")
    out = {}
    for thr in (False, True):
        out[thr] = _go(_build(thr), y0, p, dy0, dp)
    yf, na, nr, st, S, dyf, dS, tst = out[False]
    assert yf.shape == (3, N) and na.shape == nr.shape == st.shape == (N,)
    assert S.shape == (N, NSAVE, 3) and dyf.shape == (NT, N, 3)
    assert dS.shape == (NT, N, NSAVE, 3) and tst.shape == (NT, N)
    for a in (yf, S, dyf, dS):
        assert np.all(np.isfinite(np.asarray(a)))
    assert np.all(np.asarray(st) == 0) and np.all(np.asarray(tst) == 0)
    assert len(out[True]) == len(out[False])
    for i, (a, b) in enumerate(zip(out[False], out[True])):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=f"output {i}")

    # Tangent against a central difference of the primal outputs along each direction. The tangent
    # integrates the variational system on the primal's own steps, so it matches the true derivative
    # to the solver tolerance (1e-10); the difference quotient has truncation O(e^2) ~ 1e-6 and
    # step-sequence noise ~ rtol / e ~ 1e-7 at e = 1e-3. Tolerance 1e-4 of the largest tangent.
    h = _build(False)
    e = 1e-3
    for d in range(NT):
        plus = _go(h, y0 + e * dy0[d], p + e * dp[d], dy0, dp)
        minus = _go(h, y0 - e * dy0[d], p - e * dp[d], dy0, dp)
        fd_dS = (np.asarray(plus[4]) - np.asarray(minus[4])) / (2 * e)
        fd_dy = (np.asarray(plus[0]) - np.asarray(minus[0])).T / (2 * e)
        for fd, tan in ((fd_dS, np.asarray(dS)[d]), (fd_dy, np.asarray(dyf)[d])):
            scale = np.max(np.abs(tan))
            assert scale > 0
            assert np.max(np.abs(fd - tan)) < 1e-4 * scale


def test_no_derivative_rule_on_the_ffi_call():
    """jax.jvp and jax.grad through prepare_device + run raise: the kernel's tangents come only from
    the tangents= build and explicit seeds, not from JAX autodiff."""
    h = cr.build(_robertson, 3, 3, 0, device="cpu")
    y0 = jnp.asarray([[1.0, 0.0, 0.0]])
    p0 = jnp.asarray(_ROBER_K)[None, :]

    def f(p):
        inp = cr.prepare_device(h, y0, p, t0=0.0, t1=1.0, rtol=1e-8, atol=1e-12)
        return cr.run(h, inp)[0].sum()

    with pytest.raises(ValueError, match="cannot be differentiated"):
        jax.jvp(f, (p0,), (jnp.ones_like(p0),))
    with pytest.raises(ValueError, match="cannot be differentiated"):
        jax.grad(f)(p0)
