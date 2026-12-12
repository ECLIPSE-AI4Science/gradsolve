"""layout="warp" tangent builds take tan_check (componentwise / last / off), as per-thread tangent builds do: the default leaves the
generated source byte-identical to release 0.6.0's; "last" and "off" drop the tangent residual tests of the other stages, which only
set the directions' tangent statuses, so every value (S, dS, end states, step counts, statuses) is bitwise the default build's."""
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import _rodas5p_codegen as CG
from gradsolve.cuda import cuda_rodas5p as C

_spec = importlib.util.spec_from_file_location("_olt_helpers", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                                  "test_cuda_rodas5p_onelaunch_tan.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)        # the tangent one-launch tests' problem (f1, src, _case), reused as is

_BASE = "ec12ffce"


def _build(tan_check, matvec=False):
    kw = dict(device="cpu", controller="gravitax", norm_idx=[0, 1], lu_reciprocal=True, tangents=T.NT, sources=T.src,
              src_row=T.NSROW, live=True, layout="warp", warp_field="code")
    if tan_check is not None:
        kw["tan_check"] = tan_check
    return C.build(T.f1, 3, T.P, T.L, **kw)


def _run(h, c):
    t1 = c["tend"]
    inp = C.prepare_device(h, c["y0"], c["p"], t0=c["t0"], t1=t1, rtol=c["rtol"], atol=c["atol"], tab=c["tab"], group=c["group"],
                           save_times=c["ts"], srctab=c["srctab"], live=c["live"], dy0=c["dy0"], dparams=c["dp"], dtab=c["dtab"],
                           dsrctab=c["dsrc"], dsave_times=c["dts"], dt1=c["dt_end"])
    return [np.asarray(x) for x in C.run(h, inp, max_steps=20000, block=32)]


def test_warp_default_stages_unchanged_against_release():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        txt = subprocess.run(["git", "show", f"{_BASE}:gradsolve/cuda/_rodas5p_codegen.py"], cwd=here, capture_output=True,
                             text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git or commit {_BASE} not available")
    spec = importlib.util.spec_from_loader("_cg_base", loader=None)
    base = importlib.util.module_from_spec(spec)
    base.__file__ = CG.__file__          # the base module locates its templates beside itself
    sys.modules["_cg_base"] = base       # dataclasses resolve their module by name
    exec(compile(txt, f"{_BASE}:_rodas5p_codegen.py", "exec"), base.__dict__)
    for mv in (False, True):
        assert CG.emit_warp_tan_stages(mv) == base.emit_warp_tan_stages(mv)
        assert CG.emit_warp_tan_stages(mv, "componentwise") == base.emit_warp_tan_stages(mv)
    assert _build(None).source == _build("componentwise").source


@pytest.mark.parametrize("tan_check", ["last", "off"])
def test_warp_tan_check_values_bitwise(tan_check):
    c = T._case(seed=9)
    ref = _run(_build(None), c)
    got = _run(_build(tan_check), c)
    # C.run's tuple: yf, n_acc, n_rej, status, S, dyf, dS, tstatus
    for i in range(7):
        assert np.array_equal(ref[i], got[i], equal_nan=True), i
    n_tests = CG.emit_warp_tan_stages(False, tan_check).count("gswt_rowres_tan(")
    assert n_tests == (1 if tan_check == "last" else 0)
    assert CG.emit_warp_tan_stages(False).count("gswt_rowres_tan(") == 8
    if tan_check == "off":
        assert np.all(got[7] == 0)


def test_warp_tan_check_refusals():
    with pytest.raises(ValueError, match="tan_check must be one of"):
        CG.emit_warp_tan_stages(False, "sometimes")
    with pytest.raises(ValueError):    # a warp build takes tan_check only (tan_field stays the per-thread option)
        C.build(T.f1, 3, T.P, T.L, device="cpu", controller="gravitax", norm_idx=[0, 1], tangents=T.NT, sources=T.src,
                src_row=T.NSROW, live=True, layout="warp", warp_field="code", tan_field="matvec")
