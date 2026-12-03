"""tan_late (opt-in): per-direction start times of the forward sensitivities (build tan_late=True,
prepare_device tan_start). CPU builds. Checks: defaults leave the source unchanged; every start at -inf (the default)
gives every output bitwise equal to the build without the option (per-thread and shared-primal); with start times the
primal outputs (y, counts, statuses, S) stay bitwise; a direction whose start lies beyond t1 has an exactly zero state
tangent and source tangents with only the explicit terms; a direction whose true tangent vanishes before its start is
unchanged; refusals.
"""
from __future__ import annotations

import shutil

import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import cuda_rodas5p as C

pytestmark = pytest.mark.skipif(not (shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")),
                                reason="no host C++ compiler on PATH")

D = 12


def _lin(t, y, p):
    i = jnp.arange(D, dtype=jnp.float64)
    d = -(p[0] * (1.0 + 0.5 * jnp.sin(t))) * (i + 1.0)
    lo = jnp.concatenate([jnp.zeros(1), (p[1] * jnp.exp(-0.1 * t)) * y[:-1]])
    # p[3] acts only after t = 1 (a smooth switch, exactly zero before): its tangent vanishes for t < 1
    late = p[3] * jnp.where(t > 1.0, (t - 1.0) ** 3, 0.0) * y
    hi = jnp.concatenate([(p[2] / (1.0 + t)) * y[1:], jnp.zeros(1)])
    return d * y + lo + hi + late


def _src(t, y, p, s):
    return jnp.stack([y[0] * s[0], y[5] + y[11] * s[1], y[3] - y[2] * t])


_GRAVITAX = dict(controller="gravitax", norm_idx=tuple(range(6)), psi_guard=(0.001, 1, 10),
                 residual_check="normwise_cheap", lu_reciprocal=True)


def _case(nt, seed=30112026):
    rng = np.random.default_rng(seed)
    n = 5
    y0 = rng.uniform(0.5, 1.5, size=(n, D))
    params = np.stack([rng.uniform(20.0, 200.0, n), rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.5, n),
                       rng.uniform(0.5, 1.5, n)], 1)
    ts = np.concatenate([[0.0], np.linspace(0.05, 2.0, 17)])
    srctab = np.stack([np.linspace(1.0, 2.0, ts.size), np.linspace(-1.0, 1.0, ts.size)], 1).reshape(1, -1)
    live = (np.arange(ts.size) % 5 != 3).astype(np.int32)[None, :]
    dts = np.zeros((nt, 1, ts.size))
    dts[:, :, 1:] = rng.normal(size=(nt, 1, ts.size - 1)) * 1e-3
    tan = dict(dparams=rng.normal(size=(nt, n, 4)) * params[None], dy0=rng.normal(size=(nt, n, D)) * 1e-2,
               dt1=rng.normal(size=(nt, n)) * 1e-2, dsrctab=rng.normal(size=(nt, 1, srctab.size)), dsave_times=dts)
    return dict(n=n, y0=y0, params=params, ts=ts, srctab=srctab, live=live, tan=tan)


def _build(nt, **kw):
    return C.build(_lin, D, 4, sources=_src, src_row=2, tangents=nt, live=True, **{**_GRAVITAX, **kw})


def _run(h, c, tan=None, **extra):
    kw = dict(t0=0.0, t1=2.0, rtol=1e-6, atol=1e-9, **{k: jnp.asarray(v) for k, v in (tan or c["tan"]).items()},
              save_times=jnp.asarray(c["ts"][None, :]), srctab=jnp.asarray(c["srctab"]),
              group=jnp.zeros(c["n"], jnp.int32), live=jnp.asarray(c["live"]), **extra)
    inp = C.prepare_device(h, jnp.asarray(c["y0"]), jnp.asarray(c["params"]), **kw)
    return [np.asarray(x) for x in C.run(h, inp, max_steps=20000, block=32)]


def _same(a, b, idx=None):
    for i, (x, y) in enumerate(zip(a, b)):
        if idx is None or i in idx:
            assert x.dtype == y.dtype and x.shape == y.shape
            assert np.array_equal(x, y, equal_nan=True), i


def test_defaults_leave_the_source_unchanged():
    a, b = _build(2), _build(2, tan_late=False)
    assert a.gen.source == b.gen.source and a.gen.key == b.gen.key and not a.gen.tan_late


@pytest.mark.parametrize("shared_primal", [False, True])
def test_start_at_minus_inf_is_bitwise(shared_primal):
    c = _case(2)
    ref = _run(_build(2, shared_primal=shared_primal), c)
    hl = _build(2, shared_primal=shared_primal, tan_late=True)
    assert hl.gen.tan_late and "GS_TAN_LATE 1" in hl.gen.source
    _same(_run(hl, c), ref)
    _same(_run(hl, c, tan_start=np.full(2, -np.inf)), ref)


@pytest.mark.parametrize("shared_primal", [False, True])
def test_late_start_primal_bitwise_and_zero_before(shared_primal):
    c = _case(3)
    ref = _run(_build(3, shared_primal=shared_primal), c)
    hl = _build(3, shared_primal=shared_primal, tan_late=True)
    o = _run(hl, c, tan_start=np.array([-np.inf, 0.7, 5.0]))     # direction 2 never starts (t1 = 2)
    _same(o, ref, idx=(0, 1, 2, 3, 4))                             # y, counts, status, S
    dyf, dS, tst = o[5], o[6], o[7]
    assert np.array_equal(dyf[0], ref[5][0]) and np.array_equal(dS[0], ref[6][0])   # direction 0 unchanged
    assert np.all(tst == 0)
    # direction 2 (never starts): only the explicit terms remain (moving saves, srctab tangents, the t1 term of dyf),
    # as in a run whose direction 2 has no state tangent at all (dy0 = 0, dparams = 0; no tables here)
    tan0 = {k: v.copy() for k, v in c["tan"].items()}
    tan0["dy0"][2] = 0.0
    tan0["dparams"][2] = 0.0
    r0 = _run(_build(3, shared_primal=shared_primal), c, tan=tan0)
    assert np.allclose(dS[2], r0[6][2], rtol=0, atol=1e-13 * np.max(np.abs(r0[6][2])))
    assert np.allclose(dyf[2], r0[5][2], rtol=0, atol=1e-13 * np.max(np.abs(r0[5][2])))


def test_late_start_exact_for_a_late_parameter():
    """Direction = the parameter p[3] alone (acts only after t = 1), dy0 = 0: starting at t = 0.9 changes nothing
    beyond round-off, because the true tangent is exactly zero before t = 1."""
    c = _case(2)
    tan = {k: np.zeros_like(v) for k, v in c["tan"].items()}
    tan["dparams"][:, :, 3] = c["params"][None, :, 3]
    ref = _run(_build(2), c, tan=tan)
    o = _run(_build(2, tan_late=True), c, tan=tan, tan_start=np.array([0.9, -np.inf]))
    _same(o, ref, idx=(0, 1, 2, 3, 4))
    pk = np.max(np.abs(ref[6]))
    assert pk > 0 and np.max(np.abs(o[6] - ref[6])) <= 1e-13 * pk
    assert np.max(np.abs(o[5] - ref[5])) <= 1e-13 * np.max(np.abs(ref[5]))


def test_refusals():
    with pytest.raises(ValueError, match="tan_late"):
        C.build(_lin, D, 4, tan_late=True, **_GRAVITAX)                       # forward build
    with pytest.raises(ValueError, match="tan_late"):
        _build(2, tan_late=True, tan_errnorm=True)
    with pytest.raises(ValueError, match="tan_late"):
        _build(2, tan_late=True, layout="warp", warp_field="code")
    c = _case(2)
    with pytest.raises(ValueError, match="tan_start"):
        _run(_build(2), c, tan_start=np.zeros(2))



# ---- tan_precision="float32": the tangent arithmetic in float, the primal double ----

@pytest.mark.parametrize("prec", ["float32", "mixed", "float32_dt64"])
@pytest.mark.parametrize("late", [False, True])
def test_tan_precision_float32_primal_bitwise_tangents_close(late, prec):
    c = _case(3)
    kw = dict(tan_check="off", **({"tan_late": True} if late else {}))
    ex = dict(tan_start=np.array([-np.inf, 0.7, -np.inf])) if late else {}
    ref = _run(_build(3, **kw), c, **ex)
    h = _build(3, tan_precision=prec, **kw)
    assert "typedef float treal" in h.gen.source and "lu_solve_t(" in h.gen.source
    assert ("const treal _v" in h.gen.source) == (prec != "mixed")      # mixed: the tangent pieces compute in double
    if prec == "float32_dt64" and "HD inline void dfdt_dot(" in h.gen.source:   # the time-derivative piece stays double
        s = h.gen.source
        i = s.index("HD inline void dfdt_dot(")
        j = s.index("\n}\n", i)
        assert "const treal _v" not in s[i:j]
    o = _run(h, c, **ex)
    _same(o, ref, idx=(0, 1, 2, 3, 4, 7))                       # y, counts, status, S, tangent status
    for i in (5, 6):                                            # dyf, dS: float32 arithmetic
        pk = np.max(np.abs(ref[i]))
        assert np.all(np.isfinite(o[i])) and np.max(np.abs(o[i] - ref[i])) <= 2e-3 * pk


def test_tan_precision_default_and_refusals():
    a, b = _build(2, tan_check="off"), _build(2, tan_check="off", tan_precision="float64")
    assert a.gen.source == b.gen.source
    with pytest.raises(ValueError, match="tan_precision"):
        _build(2, tan_precision="float32")                       # tan_check componentwise
    with pytest.raises(ValueError, match="tan_precision"):
        _build(2, tan_precision="float32", tan_check="off", shared_primal=True)
    with pytest.raises(ValueError, match="tan_precision"):
        _build(2, tan_precision="float16", tan_check="off")
