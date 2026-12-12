"""gradsolve.cuda.tan_hybrid (opt-in, CUDA only): the composed source of a per-thread tangent build and its warp twin.

The card is not tested here (no nvcc on the Mac): the composition is checked on generated sources (codegen only; compile and
registration stubbed): both bodies in their namespaces, the per-thread kernel and the warp kernel as device functions, one
hybrid kernel and one Rodas5PFwd handler that decodes nW from the block attribute, the host part of the composed source
valid C++ (when a host compiler is on PATH), and the refusals."""
from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np
import pytest

import gradsolve  # noqa: F401
from gradsolve.cuda import _build, _ffi_bridge
from gradsolve.cuda import cuda_rodas5p as C
from gradsolve.cuda import tan_hybrid as TH
from tests.test_cuda_rodas5p_warp import D, _lin, _src


@pytest.fixture
def gens(monkeypatch):
    monkeypatch.setattr(_build, "compile_rodas5p", lambda src, tag, dev, extra_flags=(), fmad=True:
                        dict(so="/nonexistent/" + tag, cmd=[], compile_s=None, log="", cached=True))
    monkeypatch.setattr(_ffi_bridge, "register_rodas5p", lambda so, tkey, dev: {})
    # The stubbed builds have no registered targets. Keep them out of the process-wide handle cache, or a later test that
    # builds the same source gets a handle without targets (KeyError 'fwd' in test_cuda_rodas5p_warp_tangent).
    monkeypatch.setattr(C, "_HANDLES", dict(C._HANDLES))
    kw = dict(controller="gravitax", norm_idx=tuple(range(6)), psi_guard=(0.001, 1, 38), residual_check="normwise_cheap",
              live=True, sources=_src, src_row=2, tangents=3, device="cpu")
    pt = C.build(_lin, D, 3, 0, lu_reciprocal=True, fuse_start=True, tan_check="off", **kw)
    w = C.build(_lin, D, 3, 0, layout="warp", warp_field="matvec", lu_reciprocal=True, **kw)
    sp = C.build(_lin, D, 3, 0, shared_primal=True, **kw)
    return pt, w, sp


def test_composed_source(gens):
    pt, w, _ = gens
    s = TH.hybrid_source(pt.source, w.source)
    assert s.count('extern "C" __global__ void rodas5p_hyb_kernel(long long hyb_nw,') == 1
    assert s.count("__device__ void hyb_w_traj(long long hyb_tid,") == 1 and s.count("__device__ void hyb_pt_item(long long hyb_tid,") == 1
    assert "namespace hw {" in s and "namespace hp {" in s and "rodas5p_kernel<<<" not in s and "rodas5p_warp_kernel(" not in s
    assert "hyb_nw = (long long)(block >> 20)" in s and "rodas5p_hyb_kernel<<<grid, bs, hyb_smem, stream>>>(hyb_nw," in s
    assert TH.block_code(80) == 32 + (80 << 20)
    perm = TH.warp_first_order([5, 2], np.arange(8))
    assert perm.tolist() == [5, 2, 0, 1, 3, 4, 6, 7]
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx:                                   # the host side of the composition (CUDA parts are #ifdef __CUDACC__)
        import jax.ffi
        f = os.path.join(os.environ.get("TMPDIR", "/tmp"), "gs_hybrid_check.cpp")
        open(f, "w").write(s)
        r = subprocess.run([cxx, "-std=c++17", "-fsyntax-only", "-w", "-DGRADSOLVE_FFI", "-I", jax.ffi.include_dir(), "-x", "c++", f],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]


def test_refusals(gens):
    pt, w, sp = gens
    with pytest.raises(ValueError, match="per-direction mapping"):
        TH.hybrid_source(sp.source, w.source)
    with pytest.raises(RuntimeError):
        TH.hybrid_source(w.source, pt.source)
    with pytest.raises(ValueError, match="CUDA builds only"):
        TH.build_hybrid(pt, w)
    with pytest.raises(ValueError, match="block is 32"):
        TH.block_code(4, block=64)
