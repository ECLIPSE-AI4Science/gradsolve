"""The fused step-start evaluation of cuda_rodas5p (``fuse_start=True``).

* The default build's source is unchanged: ``fuse_start=False`` generates the same text as a build that
  does not pass it. The fused source calls field_jac_dfdt once per attempt and no longer calls dfdt, jac_slots
  or the stage-1 field at the step start.
* Fused results are bitwise those of the default build (y_final, accepted, rejected, status, and the saves)
  on autonomous (HAS_DFDT 0: Robertson, HIRES, POLLU-20) and non-autonomous (HAS_DFDT 1) problems, serial and
  threaded.
* The option is refused for tangent builds, the warp layout and hand-written pieces.

CPU only; imports only gradsolve (+ numpy, pytest); problems from test_cuda_rodas5p_step.
"""
from __future__ import annotations

import shutil

import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)

if shutil.which("c++") is None and shutil.which("clang++") is None and shutil.which("g++") is None:
    pytest.skip("no host C++ compiler for the CPU build", allow_module_level=True)

from gradsolve.cuda import cuda_rodas5p as C  # noqa: E402
from gradsolve.cuda import _rodas5p_codegen as _cg  # noqa: E402
from tests.test_cuda_rodas5p_step import PROBLEMS  # noqa: E402

FIELDS = ("y_final", "accepted_steps", "rejected_steps", "status")


def _same(a, b, saves=False):
    for f in FIELDS:
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f), err_msg=f)
    if saves:
        np.testing.assert_array_equal(a.sources, b.sources, err_msg="sources")


def _ensemble(name, n=16, seed=0):
    f, D, P, prow, u0 = PROBLEMS[name][:5]
    rng = np.random.default_rng(seed)
    p = np.tile(np.asarray(prow, dtype=np.float64), (n, 1))
    p *= 1.0 + 0.4 * rng.uniform(0.0, 1.0, p.shape)
    y0 = np.tile(np.asarray(u0, dtype=np.float64), (n, 1))
    return f, D, P, y0, p, float(PROBLEMS[name][5]), float(PROBLEMS[name][6])


def test_default_source_is_unchanged():
    f, D, P = _ensemble("robertson")[:3]
    h0 = C.build(f, D, P)
    h1 = C.build(f, D, P, fuse_start=False)
    hf = C.build(f, D, P, fuse_start=True)
    assert h1 is h0 and h0.source == h1.source
    assert "field_jac_dfdt" not in h0.source
    assert hf.source.count("field_jac_dfdt(t, y, p, tab, fa, v, ft);") == 1
    assert "jac_slots(t, y, p, tab, v);" not in hf.source
    assert "\n  field(t, y, p, tab, fa);\n" not in hf.source


@pytest.mark.parametrize("name", ["robertson", "hires", "pollu", "parity_nonaut", "order_nonaut"])
def test_fused_is_bitwise_default(name):
    f, D, P, y0, p, t0, t1 = _ensemble(name)
    h0 = C.build(f, D, P)
    hf = C.build(f, D, P, fuse_start=True)
    assert ("#define HAS_DFDT 1" in hf.source) == (name.endswith("nonaut"))
    kw = dict(rtol=1e-7, atol=1e-11, t0=t0, t1=t1)
    ref = C.solve(h0, y0, p, **kw)
    assert np.all(np.asarray(ref.status) == 0)
    _same(C.solve(hf, y0, p, **kw), ref)


@pytest.mark.parametrize("name", ["robertson", "parity_nonaut"])
def test_fused_saves_threaded_are_bitwise_default(name, monkeypatch):
    f, D, P, y0, p, t0, t1 = _ensemble(name, n=10)
    ts = np.linspace(t0, t1, 9)
    sr = np.zeros((1, ts.size * 4))
    h0 = C.build(f, D, P, sources="copy", src_row=4)
    hf = C.build(f, D, P, sources="copy", src_row=4, fuse_start=True, cpu_threads=True)
    kw = dict(rtol=1e-7, atol=1e-11, t0=t0, t1=t1, save_times=ts, srctab=sr)
    ref = C.solve(h0, y0, p, **kw)
    for nt in ("1", "3"):
        monkeypatch.setenv("GRADSOLVE_CPU_THREADS", nt)
        _same(C.solve(hf, y0, p, **kw), ref, saves=True)


def test_fuse_start_refused_outside_per_thread_builds():
    # per-thread tangent builds accept fuse_start (tests/test_cuda_rodas5p_tan_options.py)
    f, D, P = _ensemble("robertson")[:3]
    with pytest.raises(ValueError, match="fuse_start"):
        C.build(f, D, P, tangents=1, mutate=1, fuse_start=True)
    with pytest.raises(ValueError, match="fuse_start"):
        C.build(f, D, P, layout="warp", warp_field="code", fuse_start=True)
    with pytest.raises(ValueError, match="fuse_start"):
        C.build(f, D, P, reuse_buffers=True, fuse_start=True)
    with pytest.raises(ValueError, match="fuse_start"):
        _cg.generate(_cg.pieces_robertson_stub(), 3, 3, fuse_start=True)
