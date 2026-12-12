"""Opt-in tangent-build speed options: tan_check ("last" / "off": fewer residual tests on the tangent
stage solves), tan_field="matvec" (tangent stage field J(t_i) Yd_i + Jd(t_i) Y_i, once per distinct stage time) and
fuse_start on tangent builds (f, J and df/dt of the primal attempt from one evaluation).

CPU builds. Checks: tan_check and fuse_start leave every output bitwise equal to the default tangent build (per-thread
and shared-primal, with saves, a live mask and moving save times) while no tangent residual test fails;
tan_field="matvec" agrees to round-off with identical step counts; the defaults leave the generated source unchanged;
the options are refused where they do not apply.
"""
from __future__ import annotations

import shutil

import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import _rodas5p_codegen as _cg
from gradsolve.cuda import cuda_rodas5p as C

pytestmark = pytest.mark.skipif(not (shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")),
                                reason="no host C++ compiler on PATH")

D = 12


def _lin(t, y, p):
    """Tridiagonal y' = A(t) y with a stiff diagonal: homogeneous linear in y, time-dependent coefficients."""
    i = jnp.arange(D, dtype=jnp.float64)
    d = -(p[0] * (1.0 + 0.5 * jnp.sin(t))) * (i + 1.0)
    lo = jnp.concatenate([jnp.zeros(1), (p[1] * jnp.exp(-0.1 * t)) * y[:-1]])
    hi = jnp.concatenate([(p[2] / (1.0 + t)) * y[1:], jnp.zeros(1)])
    return d * y + lo + hi


def _nonlin(t, y, p):
    return _lin(t, y, p) - 0.01 * y * y


def _src(t, y, p, s):
    return jnp.stack([y[0] * s[0], y[5] + y[11] * s[1], y[3] - y[2] * t])


_GRAVITAX = dict(controller="gravitax", norm_idx=tuple(range(6)), psi_guard=(0.001, 1, 10),
                 residual_check="normwise_cheap", lu_reciprocal=True)


def _case(nt, seed=30112026):
    rng = np.random.default_rng(seed)
    n = 5
    y0 = rng.uniform(0.5, 1.5, size=(n, D))
    params = np.stack([rng.uniform(20.0, 200.0, n), rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.5, n)], 1)
    ts = np.concatenate([[0.0], np.linspace(0.05, 2.0, 17)])
    srctab = np.stack([np.linspace(1.0, 2.0, ts.size), np.linspace(-1.0, 1.0, ts.size)], 1).reshape(1, -1)
    live = (np.arange(ts.size) % 5 != 3).astype(np.int32)[None, :]
    dts = np.zeros((nt, 1, ts.size))
    dts[:, :, 1:] = rng.normal(size=(nt, 1, ts.size - 1)) * 1e-3
    tan = dict(dparams=rng.normal(size=(nt, n, 3)) * params[None], dy0=rng.normal(size=(nt, n, D)) * 1e-2,
               dt1=rng.normal(size=(nt, n)) * 1e-2, dsrctab=rng.normal(size=(nt, 1, srctab.size)), dsave_times=dts)
    return dict(n=n, y0=y0, params=params, ts=ts, srctab=srctab, live=live, tan=tan)


def _build(nt, f=_lin, **kw):
    return C.build(f, D, 3, sources=_src, src_row=2, tangents=nt, live=True, **{**_GRAVITAX, **kw})


def _run(h, c):
    kw = dict(t0=0.0, t1=2.0, rtol=1e-6, atol=1e-9, **{k: jnp.asarray(v) for k, v in c["tan"].items()},
              save_times=jnp.asarray(c["ts"][None, :]), srctab=jnp.asarray(c["srctab"]),
              group=jnp.zeros(c["n"], jnp.int32), live=jnp.asarray(c["live"]))
    inp = C.prepare_device(h, jnp.asarray(c["y0"]), jnp.asarray(c["params"]), **kw)
    return [np.asarray(x) for x in C.run(h, inp, max_steps=20000, block=32)]


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.dtype == y.dtype and x.shape == y.shape
        assert np.array_equal(x, y, equal_nan=True)


@pytest.mark.parametrize("shared_primal", [False, True])
@pytest.mark.parametrize("opt", [dict(tan_check="last"), dict(tan_check="off"), dict(fuse_start=True),
                                 dict(fuse_start=True, tan_check="off")])
def test_tan_check_and_fuse_start_bitwise(shared_primal, opt):
    c = _case(2)
    ref = _run(_build(2, shared_primal=shared_primal), c)
    assert np.all(ref[3] == 0) and np.all(ref[7] == 0)           # no status, no tangent residual failure
    _same(_run(_build(2, shared_primal=shared_primal, **opt), c), ref)


@pytest.mark.parametrize("shared_primal", [False, True])
def test_tan_field_matvec_round_off(shared_primal):
    c = _case(3)
    ref = _run(_build(3, shared_primal=shared_primal), c)
    o = _run(_build(3, shared_primal=shared_primal, tan_field="matvec", tan_check="off"), c)
    for i in (0, 1, 2, 3, 4, 7):                                   # primal outputs, counts, statuses: unchanged
        assert np.array_equal(o[i], ref[i], equal_nan=True)
    for i in (5, 6):                                               # dyf, dS: round-off
        pk = np.max(np.abs(ref[i]))
        assert np.max(np.abs(o[i] - ref[i])) <= 1e-11 * pk


def test_defaults_leave_the_source_unchanged():
    assert _cg.emit_tangent_stages_opt("componentwise", "code") == _cg.emit_tangent_stages(True)
    a, b = _build(2), _build(2, tan_check="componentwise", tan_field="code", fuse_start=False)
    assert a.gen.source == b.gen.source and a.gen.key == b.gen.key


def test_refusals():
    with pytest.raises(ValueError, match="tan_check"):
        C.build(_lin, D, 3, tan_check="off", **_GRAVITAX)                      # forward build
    with pytest.raises(ValueError, match="homogeneous linear"):
        _build(2, f=_nonlin, tan_field="matvec")
    with pytest.raises(ValueError, match="tan_check"):                         # a warp build takes tan_check,
        _build(2, layout="warp", warp_field="code", tan_check="off", tan_field="matvec")    # never the per-thread tan_field
    assert _build(2, layout="warp", warp_field="code", tan_check="off").source.count("gswt_rowres_tan(") == 1   # the definition only
    with pytest.raises(ValueError):
        _cg.emit_tangent_stages_opt("some", "code")
