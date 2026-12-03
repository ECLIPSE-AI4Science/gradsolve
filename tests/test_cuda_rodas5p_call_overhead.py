"""Per-call overhead removal in cuda_rodas5p: run() and prepare_device() called outside a trace run as one
cached executable each instead of tens of eager operations. CPU builds, for forward, saves, live-mask and tangent
builds, with and without the order= permutation: run()'s outputs are bitwise equal to its eager body on the same
inputs; prepare_device's arrays are bitwise those of its eager assembly, except the default dt0 = (t1 - t0) / 100,
which XLA may compile as a multiplication by the reciprocal (within 1 ULP of the eager division; jax 0.12.1 does this
on 7 of the 40 values here). The executables are cached (no re-trace on the second call); calls inside a caller's
jit, oracle (record) builds and debug=True keep the eager path.
"""
from __future__ import annotations

import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import cuda_rodas5p as C

pytestmark = pytest.mark.skipif(not (shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")),
                                reason="no host C++ compiler on PATH")

D, N, G = 12, 40, 3


def _f(t, y, p):
    return -p[0] * y + 0.1 * jnp.roll(y, 1) * jnp.exp(-t)


def _src(t, y, p, s):
    return jnp.stack([y[0] * s[0], y[3] + s[1] * t])


BUILDS = {"fwd": dict(controller="gravitax", norm_idx=(0, 1, 2, 3)),
          "saves": dict(sources=_src, src_row=2),
          "live": dict(sources=_src, src_row=2, live=True, controller="gravitax"),
          "tan": dict(sources=_src, src_row=2, tangents=2),
          # the CMB engine's float32 kernel with a live mask (run's tangent-path call with real_dtype float32) and
          # the warp layout
          "live_f32": dict(sources=_src, src_row=2, live=True, precision="float32"),
          "warp": dict(sources=_src, src_row=2, layout="warp", warp_field="code")}


@pytest.fixture(scope="module")
def handles():
    return {k: C.build(_f, D, 2, 0, device="cpu", **kw) for k, kw in BUILDS.items()}


def _inputs(name):
    rng = np.random.default_rng(30)
    kw = dict(t0=0.0, t1=rng.uniform(0.5, 1.0, N), rtol=1e-7, atol=1e-10, group=(np.arange(N) % G).astype(np.int32))
    if name != "fwd":                       # every other build has saves
        kw.update(save_times=np.sort(rng.uniform(0, 0.5, (G, 5)), 1), srctab=rng.normal(size=(G, 10)))
    if name in ("live", "live_f32"):
        kw["live"] = np.array([1, 0, 1, 1, 0])
    if name == "tan":
        kw.update(dy0=rng.normal(size=(2, N, D)) * 1e-2, dparams=rng.normal(size=(2, N, 2)), dt1=rng.normal(size=(2, N)),
                  dsave_times=rng.normal(size=(2, G, 5)) * 1e-3)
    y0 = rng.uniform(0.5, 1.5, (N, D))
    p = np.stack([rng.uniform(1, 5, N), rng.uniform(0, 1, N)], 1)
    return jnp.asarray(y0), jnp.asarray(p), kw


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        x, y = np.asarray(x), np.asarray(y)
        assert x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y, equal_nan=True)


def _same_prepared(inp, ref):
    """Bitwise, except the default dt0 (the assembly's only arithmetic), which may be 1 ULP from the eager division."""
    assert set(inp) == set(ref)
    _same([inp[k] for k in sorted(inp) if k != "dt0"], [ref[k] for k in sorted(ref) if k != "dt0"])
    x, y = np.asarray(inp["dt0"]), np.asarray(ref["dt0"])
    assert x.dtype == y.dtype and x.shape == y.shape
    assert np.all((x == y) | (np.abs(x - y) <= np.spacing(np.maximum(np.abs(x), np.abs(y)))))


@pytest.mark.parametrize("name", list(BUILDS))
@pytest.mark.parametrize("order", ["k", None])
def test_run_and_prepare_equal_to_the_eager_path(handles, name, order):
    h = handles[name]
    y0, p, kw = _inputs(name)
    inp = C.prepare_device(h, y0, p, order=order, **kw)
    ref = C._prepare_device_body(h, y0, p, order=order, **kw)
    _same_prepared(inp, ref)
    s = C._run_spec(h)
    eager = C._run_body(s, inp, 20000, 32, False, 20000)
    out = C.run(h, inp, max_steps=20000, block=32)
    assert np.all(np.asarray(out[3]) == 0) and int(np.asarray(out[1]).min()) > 3
    _same(out, eager)
    hits = C._run_jit.cache_info().hits
    _same(C.run(h, inp, max_steps=20000, block=32), eager)       # second call: the cached executable
    assert C._run_jit.cache_info().hits == hits + 1


def test_traced_and_debug_calls_keep_the_eager_path(handles):
    h = handles["saves"]
    y0, p, kw = _inputs("saves")
    ref = C._prepare_device_body(h, y0, p, **kw)
    # run() inside a caller's jit: the eager body traced into the caller's executable (inputs as arguments; a caller
    # that closes over numpy inputs lets XLA constant-fold them, e.g. dt0 = (t1 - t0) / 100, a separate effect)
    out = jax.jit(lambda i: C.run(h, i, max_steps=20000, block=32))(ref)
    _same(out, C._run_body(C._run_spec(h), ref, 20000, 32, False, 20000))
    traced = jax.jit(lambda a, b, t0, t1, rt, at, g, ts, st: C.prepare_device(
        h, a, b, t0=t0, t1=t1, rtol=rt, atol=at, group=g, save_times=ts, srctab=st))(
        y0, p, kw["t0"], kw["t1"], kw["rtol"], kw["atol"], kw["group"], kw["save_times"], kw["srctab"])
    _same_prepared(traced, ref)
    with pytest.raises(ValueError, match="group indices"):
        C.prepare_device(h, y0, p, debug=True, **dict(kw, group=np.full(N, G, np.int32)))
