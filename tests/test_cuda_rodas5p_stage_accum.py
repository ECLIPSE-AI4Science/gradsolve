"""stage_accum='running' (opt-in): each Rosenbrock stage reads the earlier stage vectors once; Rodas5P's stages
7 and 8 and y_next are formed incrementally (primal attempt and tangent step). Not bitwise by design: CPU checks within
round-off of the default on a toy (forward and tangent builds, per-thread and shared primal, with the tangent options), the
default source unchanged, refusals."""
from __future__ import annotations

import shutil

import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import _rodas5p_codegen as _cg
from gradsolve.cuda import cuda_rodas5p as C
from tests.test_cuda_rodas5p_tan_late import _GRAVITAX, D, _case, _lin, _run, _src

pytestmark = pytest.mark.skipif(not (shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")),
                                reason="no host C++ compiler on PATH")


def _build(nt=3, **kw):
    return C.build(_lin, D, 4, sources=_src, src_row=2, tangents=nt, live=True, **{**_GRAVITAX, **kw})


def _close(o, ref, tol=1e-12):
    for i in (1, 2, 3, 7):                                  # counts, status, tangent status: equal here
        assert np.array_equal(o[i], ref[i])
    for i in (0, 4, 5, 6):                                  # y, S, dyf, dS: round-off of the peak (y decays to ~1e-9 of it)
        a, b = np.asarray(ref[i], float), np.asarray(o[i], float)
        assert np.all(np.isfinite(b) == np.isfinite(a))
        assert np.nanmax(np.abs(b - a)) <= (1e-7 if i in (0, 5) else tol) * np.nanmax(np.abs(a))


def test_default_source_unchanged():
    assert _build().gen.source == _build(stage_accum=None).gen.source
    assert _cg.emit_stages() == _cg.emit_stages(accum=False)
    assert "stage_accum" in _cg.emit_stages(accum=True) and "ya[d] = ya[d] + (1.0) * u[5][d]" in _cg.emit_stages(accum=True)


@pytest.mark.parametrize("opts", [dict(), dict(tan_check="off", fuse_start=True), dict(shared_primal=True),
                                  dict(tan_check="last"), dict(tan_late=True)])
def test_accum_tangent_builds_round_off(opts):
    c = _case(3)
    _close(_run(_build(stage_accum="running", **opts), c), _run(_build(**opts), c))


def test_accum_forward_build_round_off():
    c = _case(3)
    kw = dict(t0=0.0, t1=2.0, rtol=1e-6, atol=1e-9)
    hs = [C.build(_lin, D, 4, sources=_src, src_row=2, live=True, **{**_GRAVITAX, **x}) for x in (dict(), dict(stage_accum="running"))]
    import jax.numpy as jnp
    outs = []
    for h in hs:
        inp = C.prepare_device(h, jnp.asarray(c["y0"]), jnp.asarray(c["params"]), save_times=jnp.asarray(c["ts"][None, :]),
                               srctab=jnp.asarray(c["srctab"]), group=jnp.zeros(c["n"], jnp.int32), live=jnp.asarray(c["live"]), **kw)
        outs.append([np.asarray(x) for x in C.run(h, inp, max_steps=20000, block=32)])
    (r, o) = outs
    assert np.array_equal(r[1], o[1]) and np.array_equal(r[2], o[2])
    assert np.max(np.abs(o[4] - r[4])) <= 1e-12 * np.max(np.abs(r[4]))


def test_accum_with_float_tangents_compiles_and_runs():
    c = _case(3)
    o = _run(_build(tan_check="off", tan_precision="mixed", stage_accum="running"), c)
    assert np.all(np.isfinite(o[6])) and np.all(o[7] == 0)


def test_refusals():
    with pytest.raises(ValueError, match="stage_accum"):
        _build(stage_accum="incremental")
    with pytest.raises(ValueError, match="stage_accum"):
        _build(stage_accum="running", layout="warp", warp_field="code")
    with pytest.raises(ValueError, match="stage_accum"):
        C.build(_lin, D, 4, reuse_buffers=True, stage_accum="running", **_GRAVITAX)
