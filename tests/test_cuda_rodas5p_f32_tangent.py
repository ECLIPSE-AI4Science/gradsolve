"""precision='float32' on a TANGENT build (opt-in): the whole kernel in single precision (primal, tangents, LU,
inputs and outputs), as a float32 forward build; per-thread, tan_check='off'. CPU checks on a toy: every output finite, statuses
equal, S and dS at the float level of the double build's peak; float32 outputs; refusals."""
from __future__ import annotations

import shutil

import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import cuda_rodas5p as C
from tests.test_cuda_rodas5p_tan_late import _GRAVITAX, D, _case, _lin, _run, _src

pytestmark = pytest.mark.skipif(not (shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")),
                                reason="no host C++ compiler on PATH")


def _build(**kw):
    return C.build(_lin, D, 4, sources=_src, src_row=2, tangents=3, live=True, **{**_GRAVITAX, **kw})


@pytest.mark.parametrize("opts", [dict(), dict(stage_accum="running"), dict(fuse_start=True)])
def test_float32_tangent_build_close_to_double(opts):
    c = _case(3)
    ref = _run(_build(tan_check="off", **opts), c)
    h = _build(tan_check="off", precision="float32", **opts)
    assert "typedef float real" in h.gen.source
    o = _run(h, c)
    assert np.array_equal(o[3], ref[3]) and np.array_equal(o[7], ref[7])          # status, tangent status
    for i in (4, 6):                                                               # S, dS
        a, b = np.asarray(ref[i], float), np.asarray(o[i], float)
        assert np.asarray(o[i]).dtype == np.float32
        assert np.all(np.isfinite(b) == np.isfinite(a))
        assert np.nanmax(np.abs(b - a)) <= 1e-4 * np.nanmax(np.abs(a))


@pytest.mark.parametrize("kw", [dict(), dict(tan_check="last"), dict(tan_check="off", tan_precision="float32"),
                                dict(tan_check="off", tan_late=True), dict(tan_check="off", shared_primal=True),
                                dict(tan_check="off", layout="warp", warp_field="code")])
def test_float32_tangent_refusals(kw):
    with pytest.raises((NotImplementedError, ValueError)):
        _build(precision="float32", **kw)
