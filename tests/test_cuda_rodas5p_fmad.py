"""The ``fmad`` build option of cuda_rodas5p.

* The nvcc command carries exactly one ``--fmad`` flag: ``--fmad=true`` by default, ``--fmad=false``
  with ``fmad=False``; nothing else in the command changes. (No nvcc needed: the command list only.)
* The CPU build is contraction-free in both settings (``-ffp-contract=off``): ``fmad=False`` on
  ``device="cpu"`` gives the same compiler command, the same handle and bitwise the same results.

CPU only; imports only gradsolve (+ numpy, pytest); problems from test_cuda_rodas5p_step.
"""
from __future__ import annotations

import shutil

import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import _build

if shutil.which("c++") is None and shutil.which("clang++") is None and shutil.which("g++") is None:
    pytest.skip("no host C++ compiler for the CPU build", allow_module_level=True)

from gradsolve.cuda import cuda_rodas5p as C  # noqa: E402
from tests.test_cuda_rodas5p_step import PROBLEMS, robertson  # noqa: E402


def test_nvcc_command_has_one_fmad_flag():
    on = _build._rodas5p_cuda_cmd("INC", "90")
    off = _build._rodas5p_cuda_cmd("INC", "90", fmad=False)
    assert [f for f in on if f.startswith("--fmad")] == ["--fmad=true"]
    assert [f for f in off if f.startswith("--fmad")] == ["--fmad=false"]
    assert [f for f in on if not f.startswith("--fmad")] == [f for f in off if not f.startswith("--fmad")]
    extra = _build._rodas5p_cuda_cmd("INC", "90", ("-maxrregcount=128",), fmad=False)
    assert extra[-1] == "-maxrregcount=128" and "--fmad=false" in extra


def test_cpu_build_is_unchanged_by_fmad():
    prow, u0 = PROBLEMS["robertson"][3], PROBLEMS["robertson"][4]
    rng = np.random.default_rng(1)
    p = np.tile(prow, (5, 1))
    p[:, 1] *= 1.0 + 0.5 * rng.uniform(0.0, 1.0, 5)
    y0 = np.tile(u0, (5, 1))
    h0 = C.build(robertson, 3, 3)
    h1 = C.build(robertson, 3, 3, fmad=False)
    assert h1 is h0
    assert h1.build_info["fmad"] is True and "-ffp-contract=off" in h1.build_info["cmd"]
    r0 = C.solve(h0, y0, p, rtol=1e-7, atol=1e-11, t0=0.0, t1=1e3)
    r1 = C.solve(h1, y0, p, rtol=1e-7, atol=1e-11, t0=0.0, t1=1e3)
    for a, b in ((r0.y_final, r1.y_final), (r0.accepted_steps, r1.accepted_steps),
                 (r0.rejected_steps, r1.rejected_steps), (r0.status, r1.status)):
        np.testing.assert_array_equal(a, b)
