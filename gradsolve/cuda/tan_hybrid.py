"""Hybrid tangent layout in ONE kernel launch (opt-in; CUDA builds only).

At small batches the per-thread tangent kernel's wall is the slowest trajectory's thread (one thread per (trajectory,
direction), the primal recomputed in each): the few slowest modes set it. :func:`build_hybrid` composes a per-thread
tangent build and its layout="warp" twin (same right-hand side, sources, NT; one warp per trajectory, the primal once and
every direction, the stage algebra split over the lanes) into one CUDA kernel with two block roles:

- blocks 0 .. nW-1: one warp each, the warp build's own per-trajectory code on prepared trajectories 0 .. nW-1;
- the other blocks: the per-thread build's own code on the (trajectory, direction) items of trajectories nW .. n-1.

Put the slow trajectories first with prepare_device(order=permutation) (see :func:`warp_first_order`) and call
cuda_rodas5p.run(h, inputs, block=block_code(nW)): the block attribute carries nW (block = 32 + nW << 20; the launch block
is 32, one warp, as the warp layout needs). Every output comes back in the caller's order as from either build. Each
trajectory runs its own build's code, so it is bitwise that build's on the same inputs (up to nvcc compiling the two
bodies inside one kernel). Both builds' generated sources are used as they are, cut before their own kernels and placed
in namespaces (hw: warp, hp: per-thread), as gradsolve.cuda.onelaunch composes two phases.

Requirements: both builds CUDA tangent builds with the same NT, D, P, L, saves (sources=) and live mask, no safeguard
statistics, no record / replay / trace; the second built with layout="warp"; the first per-thread (not shared_primal).
"""
from __future__ import annotations

import copy
import hashlib
import re

from gradsolve.cuda import _build, _ffi_bridge
from gradsolve.cuda import cuda_rodas5p as C

__all__ = ["hybrid_source", "build_hybrid", "block_code", "warp_first_order", "NW_SHIFT"]

NW_SHIFT = 20
_CUT_THREAD = "\n#ifdef __CUDACC__\n// One thread per trajectory"
_CUT_WARP = "#ifndef __CUDACC__\n// Host emulation entry"
_SMEM_DECL = "#ifdef __CUDACC__\nextern __shared__ double gsw_smem[];\n#endif"
_PT_HEAD = 'extern "C" __global__ void rodas5p_kernel('
_W_HEAD = 'extern "C" __global__ void rodas5p_warp_kernel('
_PT_TID = "  int tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
_W_TID = "  const long long tid = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;\n"
_BS_OLD = "  int bs = block > 0 ? (int)block : 128;\n"
_GRID_OLD = "  int grid = (int)((n * GS_NT + bs - 1) / bs);   // one thread per (trajectory, direction)\n"
_LAUNCH_OLD = "  if (n > 0)\n    rodas5p_kernel<<<grid, bs, 0, stream>>>(\n"
# the kernels' parameters with saves, a live mask, tangents, no statistics and no record / replay (both builds)
_ARGS = ("y0, p, t0, t1, dt0, rtol, atol, tab, group, tsave, srctab, S, nsave, sdst, ssn, scs, live, yf, nacc, nrej, status, "
         "dy0, dp, dtab, dtsave, dsrctab, dt1, dyf, dS, tstatus, n, max_steps")
_HEAD = r'''// gradsolve hybrid tangent kernel (warp role + per-thread role, one launch): generated, do not edit
#include <math.h>
#include <float.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#ifdef GRADSOLVE_FFI
#include "xla/ffi/api/ffi.h"
#endif
#ifdef __CUDACC__
extern __shared__ double gsw_smem[];   // the warp role's WarpShared (one warp per block)
#endif
'''


def _once(src, tok, what):
    if src.count(tok) != 1:
        raise RuntimeError(f"hybrid: {what}: {src.count(tok)} copies of {tok[:50]!r}, expected 1 (the generated layout changed)")


def _function(src, head):
    """The text of the function starting at head up to its closing brace at column 0."""
    i = src.index(head)
    j = src.index("\n}\n", i) + 3
    return src[i:j]


def _macros(body):
    return sorted(set(re.findall(r"^[ \t]*#[ \t]*define[ \t]+(\w+)", body, flags=re.M)))


def hybrid_source(src_pt: str, src_w: str) -> str:
    """The composed CUDA source (see the module docstring)."""
    for tok, what in ((_CUT_THREAD, "per-thread source"), (_PT_HEAD, "per-thread kernel"), (_PT_TID, "per-thread tid"),
                      (_BS_OLD, "per-thread handler block"), (_GRID_OLD, "per-thread handler grid"),
                      (_LAUNCH_OLD, "per-thread handler launch")):
        _once(src_pt, tok, what)
    for tok, what in ((_CUT_WARP, "warp source"), (_W_HEAD, "warp kernel"), (_W_TID, "warp tid"), (_SMEM_DECL, "warp smem")):
        _once(src_w, tok, what)
    for s, what in ((src_pt, "per-thread"), (src_w, "warp")):
        for need in ("#define GS_SAVES 1", "#define GS_LIVE 1", "#define GS_STATS 0"):
            if need not in s:
                raise ValueError(f"hybrid: the {what} build needs saves and a live mask and no statistics ({need!r} missing)")
    if "#define GS_NT_SHARED 1" in src_pt:
        raise ValueError("hybrid: the per-thread build must use the per-direction mapping (shared_primal=False)")
    # warp role: the warp build's body (cut before its host entry and kernel) and its kernel as a device function
    wk = _function(src_w, _W_HEAD)
    w_fn = wk.replace(_W_HEAD, "__device__ void hyb_w_traj(long long hyb_tid, ").replace(_W_TID, "  const long long tid = hyb_tid;\n")
    wb = src_w[:src_w.index(_CUT_WARP)].replace(_SMEM_DECL, "// (gsw_smem: declared once at file scope by the hybrid source)")
    # per-thread role: the per-thread build's body, its kernel as a device function, the hybrid kernel, its handler
    pk = _function(src_pt, _PT_HEAD)
    p_fn = pk.replace(_PT_HEAD, "__device__ void hyb_pt_item(long long hyb_tid, ").replace(_PT_TID, "  int tid = (int)hyb_tid;\n")
    sig = pk[len(_PT_HEAD):pk.index(") {\n")]
    if re.search(r"\b(stats|tfirst|rt|rh|rtn)\b", sig.replace("GS_STATS", "").replace("GS_DT_KPARAM", "")) and "#if GS_STATS" not in sig:
        raise ValueError("hybrid: unexpected kernel parameters")
    hk = ('extern "C" __global__ void rodas5p_hyb_kernel(long long hyb_nw, ' + sig + ") {\n"
          "  if ((long long)blockIdx.x < hyb_nw) {             // warp role: one prepared trajectory per block (one warp)\n"
          f"    ::hw::hyb_w_traj((long long)blockIdx.x, {_ARGS});\n"
          "    return;\n"
          "  }\n"
          "  const long long it = ((long long)blockIdx.x - hyb_nw) * blockDim.x + threadIdx.x + hyb_nw * GS_NT;\n"
          f"  hyb_pt_item(it, {_ARGS});                            // per-thread role: (trajectory, direction) items from nW on\n"
          "}\n")
    pb = src_pt[:src_pt.index(_CUT_THREAD)]
    tail = src_pt[src_pt.index(pk) + len(pk):]
    if not tail.lstrip().startswith("#endif"):          # the #endif of the per-thread kernel's #ifdef __CUDACC__ (cut above)
        raise RuntimeError("hybrid: the per-thread kernel is not followed by its #endif (the generated layout changed)")
    tail = tail.lstrip()[len("#endif"):]
    tail = tail.replace(_BS_OLD, "  const long long hyb_nw = (long long)(block >> %d);   // hybrid: block = 32 + nW << %d\n"
                                 "  int bs = 32;\n"
                                 "  if (hyb_nw < 0 || hyb_nw > n) return ffi::Error::InvalidArgument(\"hybrid: nW outside [0, n]\");\n"
                        % (NW_SHIFT, NW_SHIFT))
    tail = tail.replace(_GRID_OLD, "  int grid = (int)(hyb_nw + ((n - hyb_nw) * GS_NT + bs - 1) / bs);   // hybrid: nW warp blocks, then per-thread\n")
    tail = tail.replace(_LAUNCH_OLD,
                        "  const size_t hyb_smem = sizeof(::hw::WarpShared);\n"
                        "  if (hyb_smem > (size_t)48 * 1024) {\n"
                        "    cudaError_t e0 = cudaFuncSetAttribute(rodas5p_hyb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)hyb_smem);\n"
                        "    if (e0 != cudaSuccess) return ffi::Error::Internal(std::string(\"hybrid smem opt-in: \") + cudaGetErrorString(e0));\n"
                        "  }\n"
                        "  if (n > 0)\n    rodas5p_hyb_kernel<<<grid, bs, hyb_smem, stream>>>(hyb_nw,\n")
    out = [_HEAD, "namespace hw {", wb, "#ifdef __CUDACC__", w_fn, "#endif", "}  // namespace hw"]
    out += [f"#undef {m}" for m in _macros(wb)]
    out += ["namespace hp {", pb, "#ifdef __CUDACC__", p_fn, hk, "#endif", tail, "}  // namespace hp"]
    return "\n".join(out)


def block_code(n_warp: int, block: int = 32) -> int:
    """The run() block attribute of a hybrid handle: nW warp-role trajectories (block 32 is fixed)."""
    if block != 32:
        raise ValueError("hybrid: the launch block is 32 (one warp per warp-role block)")
    return 32 + (int(n_warp) << NW_SHIFT)


def warp_first_order(warp_traj, rest_order):
    """int32 permutation for prepare_device(order=...): the warp-role trajectories (in the given order), then the others in
    rest_order (a permutation of range(n), the warp ones skipped)."""
    import numpy as np
    w = [int(j) for j in warp_traj]
    ws = set(w)
    rest = [int(j) for j in rest_order if int(j) not in ws]
    perm = np.asarray(w + rest, dtype=np.int32)
    if perm.size != len(rest_order) or len(set(perm.tolist())) != perm.size:
        raise ValueError("hybrid: warp_first_order needs distinct warp trajectories inside a permutation")
    return perm


def build_hybrid(h_pt, h_w, *, extra_flags=(), fmad=True):
    """Compile the hybrid of a per-thread tangent handle h_pt and its warp twin h_w (CUDA); returns a Rodas5PHandle with
    h_pt's attributes whose run() takes block=block_code(nW)."""
    if h_pt.device != "cuda" or h_w.device != "cuda":
        raise ValueError("hybrid: CUDA builds only")
    if h_pt.nt == 0 or h_pt.nt != h_w.nt or h_pt.D != h_w.D or h_pt.P != h_w.P or h_pt.L != h_w.L or h_pt.nsrc != h_w.nsrc:
        raise ValueError("hybrid: both builds must be tangent builds with the same NT, D, P, L and NSRC")
    if "rodas5p_warp_kernel" not in h_w.source or "rodas5p_warp_kernel" in h_pt.source:
        raise ValueError("hybrid: h_w must be the layout='warp' build and h_pt the per-thread one")
    src = hybrid_source(h_pt.source, h_w.source)
    key = hashlib.sha1(src.encode()).hexdigest()[:16]
    gen = copy.copy(h_pt.gen)
    gen.source, gen.key = src, key
    info = dict(_build.compile_rodas5p(src, key, "cuda", extra_flags=tuple(extra_flags), fmad=bool(fmad)))
    targets = _ffi_bridge.register_rodas5p(info["so"], hashlib.sha1(info["so"].encode()).hexdigest()[:16], "cuda")
    return C.Rodas5PHandle(gen=gen, device="cuda", build_info=info, targets=targets, psi_guard=h_pt.psi_guard,
                           psi_until=h_pt.psi_until, norm_idx=h_pt.norm_idx, atol_weight=h_pt.atol_weight)
