"""Several independent warp-layout solves in ONE kernel launch (opt-in): K cuda_rodas5p builds, each on its own set
of trajectories, launched together so that the slowest trajectory of each set overlaps the others.

GRAVITAX's five-phase P(k) solve runs phases 2 and 3 as two launches although their trajectory sets are disjoint and both
start from phase 1's end state: the card waits for the slowest phase-2 trajectory, then for the slowest phase-3 one. At
small batches the card is latency-bound (one wave of warps), so the two launches cost the sum of their slowest
trajectories; one launch costs about the larger of the two.

build_parallel() composes K builds (layout="warp", float64, forward, no saves) into one kernel: warp w of the grid
takes trajectory w - off[k] of build k, where off[k] <= w < off[k + 1] (the builds' trajectory counts in the order given).
Each warp runs its build's own warp solver (gsw_solve_core) on inputs laid out by cuda_rodas5p.prepare_device for that
build, so every trajectory's arithmetic, step counts and statuses are those of its build's own launch. Shared memory:
one region per warp at the stride of the build with the largest state (a static_assert in the generated source checks
that every other build's WarpShared fits). Nothing here changes cuda_rodas5p: its builds, keys and results are untouched.

build_chain() composes the same kind of builds as PHASES of one trajectory: each warp runs its trajectory's phases in
order (phase k where act[k, node]), handing the state on by an in-kernel gather (copies and zeros, as a JAX index gather
of the previous end state with a zero column appended) and each phase's time span and first step by the rule of
GRAVITAX's five-phase P(k) solve: t1 = min(max(rule[k, node], t (1 + 1e-9)), tend), dt0 = the previous phase's
(t1 - t0) / max(accepted, 1). The card then waits for the longest single chain instead of the sum of every phase's
slowest trajectory.
"""
from __future__ import annotations

import ctypes
import functools
import hashlib
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from gradsolve.cuda import _build, _ffi_bridge
from gradsolve.cuda import cuda_rodas5p as C
from gradsolve.cuda.onelaunch import _is_warp, _trim_warp

__all__ = ["build_parallel", "ParallelHandle", "parallel_source", "build_chain", "ChainHandle", "chain_source"]

_HEAD = r'''
#include <math.h>
#include <float.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#ifdef GRADSOLVE_FFI
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;
#endif
#ifdef __CUDACC__
extern __shared__ double gsw_smem[];   // one region per warp at ph1's WarpShared stride
#endif
'''

_ARGS = r'''
struct PLArgs {
  long long off[PL_K + 1]; long long n[PL_K]; int max_steps;
  const double* y0[PL_K]; const double* p[PL_K]; const double* t0[PL_K]; const double* t1[PL_K]; const double* dt0[PL_K];
  const double* rtol[PL_K]; const double* atol[PL_K]; const double* tab[PL_K]; const int* group[PL_K];
  double* yf[PL_K]; int* na[PL_K]; int* nr[PL_K]; int* st[PL_K];
};
#ifdef __CUDA_ARCH__
  #define PL_LANE ((int)(threadIdx.x & 31u))
#else
  #define PL_LANE 0
#endif
'''

# One trajectory j of build k (namespace ph<N>): the engine's warp kernel body for a build without saves.
_ONE_K = r'''
OL_HD_PL inline void gs_pl_one_@K@(const PLArgs& a, long long j, ph@N@::WarpShared* sh) {
  const int k = @K@;
  const long long n = a.n[k];
  double pl[PL_NPARAM + 1];
  for (int c = 0; c < PL_NPARAM; ++c) pl[c] = a.p[k][(long long)c * n + j];
  pl[PL_NPARAM] = 0.0;
  const double* tb = (PL_NTAB > 0) ? a.tab[k] + (long long)a.group[k][j] * (long long)PL_NTAB : a.tab[k];
  int na = 0, nr = 0;
  const int st = ph@N@::gsw_solve_core(sh, a.y0[k] + j, n, a.yf[k] + j, n, pl, tb, a.t0[k][j], a.t1[k][j], a.dt0[k][j],
                                       a.rtol[k][j], a.atol[k][j], a.max_steps, &na, &nr);
  if (PL_LANE == 0) { a.na[k][j] = na; a.nr[k][j] = nr; a.st[k][j] = st; }
}
'''

_KERNEL = r'''
#ifdef __CUDACC__
extern "C" __global__ void gs_pl_kernel(PLArgs a) {
  const long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (w >= a.off[PL_K]) return;                 // the whole warp leaves together
@DISPATCH@
}
#ifdef GRADSOLVE_FFI
static char pl_why_buf[480];
static const char* pl_launch(cudaStream_t stream, const PLArgs& a, long long block) {
  int b = ((block > 0 ? (int)block : 32) / 32) * 32;
  if (b < 32) b = 32;
  if (b > 1024) b = 1024;
  const int wpb = b / 32;
  const size_t smem = (size_t)wpb * sizeof(ph1::WarpShared);
  if (smem > (size_t)48 * 1024) {
    cudaError_t e = cudaFuncSetAttribute(gs_pl_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) {
      (void)cudaGetLastError();
      snprintf(pl_why_buf, sizeof(pl_why_buf), "shared-memory opt-in of %zu bytes (%d warps x %zu) for block %d: %s",
               smem, wpb, sizeof(ph1::WarpShared), b, cudaGetErrorString(e));
      return pl_why_buf;
    }
  }
  const long long nw = a.off[PL_K];
  if (nw > 0) gs_pl_kernel<<<(unsigned)((nw + wpb - 1) / wpb), b, smem, stream>>>(a);
  cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) return nullptr;
  snprintf(pl_why_buf, sizeof(pl_why_buf), "%s (block %d, dynamic shared memory %zu bytes)", cudaGetErrorString(e), b, smem);
  return pl_why_buf;
}
#endif
#else
static void pl_host_loop(const PLArgs& a) {
@HOSTLOOP@
}
#endif
'''


def _ffi_source(K):
    """The FFI handler ParallelFwd: per build k, args y0[Dk, nk], p[P, nk], t0, t1, dt0, rtol, atol [nk] (f64), tab[G, L]
    (f64), group[nk] (s32); rets per build yf[Dk, nk] (f64), na, nr, st [nk] (s32); attrs max_steps, block."""
    args, rets, params, fill = [], [], [], []
    for k in range(K):
        for nm in ("y0", "p", "t0", "t1", "dt0", "rtol", "atol", "tab"):
            args.append(".Arg<PLB>()")
            params.append(f"PLB {nm}{k}")
        args.append(".Arg<PLI>()")
        params.append(f"PLI group{k}")
    for k in range(K):
        rets.append(".Ret<PLB>().Ret<PLI>().Ret<PLI>().Ret<PLI>()")
        params += [f"PLR yf{k}", f"PLRI na{k}", f"PLRI nr{k}", f"PLRI st{k}"]
        fill.append(
            f"  {{ const long long n = (long long)t0{k}.element_count();\n"
            f"    if (y0{k}.element_count() != (size_t)(PL_D{k} * n) || yf{k}->element_count() != (size_t)(PL_D{k} * n)) "
            f"return \"build {k}: y0 / yf must be [D, n]\";\n"
            f"    if (t1{k}.element_count() != (size_t)n || dt0{k}.element_count() != (size_t)n || rtol{k}.element_count() != (size_t)n ||\n"
            f"        atol{k}.element_count() != (size_t)n || group{k}.element_count() != (size_t)n || na{k}->element_count() != (size_t)n ||\n"
            f"        nr{k}->element_count() != (size_t)n || st{k}->element_count() != (size_t)n) return \"build {k}: per-trajectory arrays must have n entries\";\n"
            f"    a->n[{k}] = n; a->off[{k} + 1] = a->off[{k}] + n;\n"
            f"    a->y0[{k}] = y0{k}.typed_data(); a->p[{k}] = p{k}.typed_data(); a->t0[{k}] = t0{k}.typed_data(); a->t1[{k}] = t1{k}.typed_data();\n"
            f"    a->dt0[{k}] = dt0{k}.typed_data(); a->rtol[{k}] = rtol{k}.typed_data(); a->atol[{k}] = atol{k}.typed_data();\n"
            f"    a->tab[{k}] = tab{k}.typed_data(); a->group[{k}] = group{k}.typed_data();\n"
            f"    a->yf[{k}] = yf{k}->typed_data(); a->na[{k}] = na{k}->typed_data(); a->nr[{k}] = nr{k}->typed_data(); "
            f"a->st[{k}] = st{k}->typed_data(); }}")
    params += ["int64_t max_steps", "int64_t block"]
    names = ", ".join(p.split()[1] for p in params)
    return "\n".join([
        "#ifdef GRADSOLVE_FFI",
        "typedef ffi::Buffer<ffi::F64> PLB;", "typedef ffi::Buffer<ffi::S32> PLI;",
        "typedef ffi::ResultBuffer<ffi::F64> PLR;", "typedef ffi::ResultBuffer<ffi::S32> PLRI;",
        f"#define PL_PARAMS {', '.join(params)}",
        "static const char* pl_args(PLArgs* a, PL_PARAMS) {",
        "  a->off[0] = 0; a->max_steps = (int)max_steps; (void)block;",
        *fill,
        "  return nullptr;", "}",
        "#define PL_BIND " + "".join(args) + "".join(rets) + '.Attr<int64_t>("max_steps").Attr<int64_t>("block")',
        "#ifdef __CUDACC__",
        "static ffi::Error ParallelFwdImpl(cudaStream_t stream, PL_PARAMS) {",
        "  PLArgs a;",
        f"  const char* why = pl_args(&a, {names});",
        '  if (why) return ffi::Error::InvalidArgument(std::string("ParallelFwd: ") + why);',
        "  why = pl_launch(stream, a, block);",
        '  if (why) return ffi::Error::Internal(std::string("ParallelFwd CUDA: ") + why);',
        "  return ffi::Error::Success();", "}",
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(ParallelFwd, ParallelFwdImpl, ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>() PL_BIND);",
        "#else",
        "static ffi::Error ParallelFwdImpl(PL_PARAMS) {",
        "  PLArgs a;",
        f"  const char* why = pl_args(&a, {names});",
        '  if (why) return ffi::Error::InvalidArgument(std::string("ParallelFwd: ") + why);',
        "  pl_host_loop(a);",
        "  return ffi::Error::Success();", "}",
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(ParallelFwd, ParallelFwdImpl, ffi::Ffi::Bind() PL_BIND);",
        "#endif", "#endif  // GRADSOLVE_FFI"])


def parallel_source(hs):
    """The generated C++ for builds hs (in the caller's order k = 0..K-1). The build with the largest D is namespace ph1
    (its WarpShared sets the per-warp stride); the others follow as ph2..phK with the stride check."""
    K = len(hs)
    rank = sorted(range(K), key=lambda k: -int(hs[k].D))            # rank[0] = the largest state: namespace ph1
    ns_of = {k: i + 1 for i, k in enumerate(rank)}
    out = ["// gradsolve parallel launch (warp): generated, do not edit", _HEAD,
           f"#define PL_K {K}", f"#define PL_NPARAM {int(hs[0].P)}", f"#define PL_NTAB {int(hs[0].L)}"]
    out += [f"#define PL_D{k} {int(hs[k].D)}" for k in range(K)]
    for i, k in enumerate(rank):
        body, macros = _trim_warp(hs[k].source, f"build {k}", i > 0)
        out += [f"namespace ph{i + 1} {{", body, f"}}  // namespace ph{i + 1}"] + [f"#undef {m}" for m in macros]
    out += ["#ifdef __CUDACC__", "  #define OL_HD_PL __host__ __device__", "#else", "  #define OL_HD_PL", "#endif", _ARGS]
    for k in range(K):
        out.append(_ONE_K.replace("@K@", str(k)).replace("@N@", str(ns_of[k])))
    disp = "\n".join(f"  {'if' if k == 0 else 'else if'} (w < a.off[{k + 1}]) gs_pl_one_{k}(a, w - a.off[{k}], nullptr);"
                     for k in range(K))
    host = "\n".join(f"  {{ static thread_local ph{ns_of[k]}::WarpShared sh;\n"
                     f"    for (long long j = 0; j < a.n[{k}]; ++j) gs_pl_one_{k}(a, j, &sh); }}" for k in range(K))
    out.append(_KERNEL.replace("@DISPATCH@", disp).replace("@HOSTLOOP@", host))
    out.append(_ffi_source(K))
    return "\n".join(out)


def _check(hs):
    if len(hs) < 2:
        raise ValueError("parallel launch: give at least two builds")
    for k, h in enumerate(hs):
        if not _is_warp(h):
            raise ValueError(f"parallel launch: build {k} is not layout='warp' (only the warp layout is supported)")
        if h.precision != "float64":
            raise ValueError(f"parallel launch: build {k} must be float64")
        if h.nt or (getattr(h.gen, "dt_mode", "") or "") or h.has_saves or h.has_stats or h.live:
            raise ValueError(f"parallel launch: build {k} must be a forward build without saves, tangents, record / replay / "
                             "trace or safeguard statistics")
        if h.device != hs[0].device:
            raise ValueError("parallel launch: the builds are on different devices")
        if int(h.P) != int(hs[0].P) or int(h.L) != int(hs[0].L):
            raise ValueError("parallel launch: the builds' P and L must agree")


class _Spec(NamedTuple):
    target: str
    device: str
    Ds: tuple


_HANDLES = {}
_REGISTERED = set()


class ParallelHandle:
    """K warp builds in one kernel. run(inputs) takes one cuda_rodas5p.prepare_device dict per build (in build order) and
    returns one (yf[D, n], n_acc[n], n_rej[n], status[n]) tuple per build, in each build's caller order: what each build's
    own run() returns on the same inputs."""

    def __init__(self, hs, source, info, target):
        self.hs, self.source, self.build_info, self.target = list(hs), source, info, target
        self.device = hs[0].device
        self.key = hashlib.sha1(source.encode()).hexdigest()[:16]
        self.spec = _Spec(target=target, device=self.device, Ds=tuple(int(h.D) for h in hs))

    def describe(self) -> dict:
        return dict(key=self.key, device=self.device, D=list(self.spec.Ds), build_keys=[h.gen.key for h in self.hs],
                    extra_flags=list(self.build_info.get("extra_flags", ())))

    def run(self, inputs, *, max_steps=50000, block=32):
        """inputs: one prepare_device dict per build. block: threads per block (whole warps; default 32)."""
        if len(inputs) != len(self.hs):
            raise ValueError(f"run: one input dict per build ({len(self.hs)}), got {len(inputs)}")
        inputs = [C._place_cpu(h, x) for h, x in zip(self.hs, inputs)]
        for k, (h, x) in enumerate(zip(self.hs, inputs)):
            if int(x["y0"].shape[0]) != int(h.D):
                raise ValueError(f"run: build {k}'s y0 has {x['y0'].shape[0]} rows, D = {h.D}")
        if any(isinstance(v, jax.core.Tracer) for x in inputs for v in x.values()):
            return _run_body(self.spec, inputs, int(max_steps), int(block))
        with C._on(self.device):
            return _run_jit(self.spec, int(max_steps), int(block))(inputs)


@functools.lru_cache(maxsize=None)
def _run_jit(spec, max_steps, block):
    return jax.jit(functools.partial(_run_body, spec, max_steps=max_steps, block=block))


def _run_body(spec, inputs, max_steps, block):
    sds = jax.ShapeDtypeStruct
    args, outs = [], []
    for D, x in zip(spec.Ds, inputs):
        n = int(x["t0"].shape[0])
        args += [x["y0"], x["p"], x["t0"], x["t1"], x["dt0"], x["rtol"], x["atol"], x["tab"], x["group"]]
        outs += [sds((D, n), jnp.float64), sds((n,), jnp.int32), sds((n,), jnp.int32), sds((n,), jnp.int32)]
    call = jax.ffi.ffi_call(spec.target, tuple(outs), vmap_method="sequential")
    with C._on(spec.device):
        res = call(*args, max_steps=np.int64(max_steps), block=np.int64(block))
    out = []
    for k, x in enumerate(inputs):
        yf, na, nr, st = res[4 * k:4 * k + 4]
        inv = x.get("inv")
        if inv is not None:              # prepare_device(order=...): undo the permutation, as cuda_rodas5p.run
            yf, na, nr, st = yf[:, inv], na[inv], nr[inv], st[inv]
        out.append((yf, na, nr, st))
    return out


def build_parallel(hs, *, extra_flags=(), fmad=True) -> ParallelHandle:
    """One kernel launching the warp builds hs (layout='warp', float64, forward, no saves, same P and L, same device) on
    their own trajectory sets. extra_flags are appended to the nvcc command (ignored by the CPU build); fmad as in
    cuda_rodas5p.build. Cached on the generated source and the flags."""
    hs = list(hs)
    _check(hs)
    src = parallel_source(hs)
    dev = hs[0].device
    flags = tuple(extra_flags) if dev != "cpu" else ()
    fm = bool(fmad) if dev != "cpu" else True
    hkey = (src, dev, flags, fm)
    if hkey in _HANDLES:
        return _HANDLES[hkey]
    key = hashlib.sha1(src.encode()).hexdigest()[:16]
    info = dict(_build.compile_rodas5p(src, f"pl_{key}", dev, extra_flags=flags, fmad=fm))
    info["extra_flags"] = flags
    tkey = hashlib.sha1(info["so"].encode()).hexdigest()[:16]
    plat = "cpu" if dev == "cpu" else "cuda"
    target = f"parlaunch_{tkey}_{plat}"
    lib = ctypes.cdll.LoadLibrary(info["so"])
    if target not in _REGISTERED:
        jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(lib.ParallelFwd), platform=_ffi_bridge._PLATFORM[plat],
                                    api_version=1)
        _REGISTERED.add(target)
    h = ParallelHandle(hs, src, info, target)
    h._lib = lib
    _HANDLES[hkey] = h
    return h



# ---------------------------------------------------------------------------------------------------------------------
# Chained phases in ONE launch: each trajectory runs its own sequence of the K builds back to back (build_chain).
# ---------------------------------------------------------------------------------------------------------------------
_CH_ARGS = r'''
struct CHArgs {
  long long n; int nk; int max_steps; int din;
  const double* y0; const double* p; const double* t0; const double* tend; const double* dt0; const double* rtol; const double* atol;
  const double* tab; const int* group; const int* node; const int* act; const double* rule; const int* gidx;
  double* ya; double* yl; int* cnt;
};
#ifdef __CUDA_ARCH__
  #define CH_LANE ((int)(threadIdx.x & 31u))
  #define CH_NL 32
  #define CH_SYNC __syncwarp();
#else
  #define CH_LANE 0
  #define CH_NL 1
  #define CH_SYNC
#endif
'''

# Phase k of a trajectory (namespace ph<N>, state size D): run when act[k, node]; input = the gather of the trajectory's
# current state (the input layout before any phase ran, else the last phase's end state) by gidx (-1: zero), from the
# trajectory's time t to t1 = min(max(rule[k, node], t (1 + 1e-9)), tend); dt0 = the previous phase's (t1 - t0) /
# max(accepted, 1) (the input dt0 before any phase ran).
_CH_PHASE = r'''
  if (a.act[(long long)@K@ * a.nk + m]) {
    const int* gi = a.gidx + ((long long)(last + 1) * CH_K + @K@) * CH_DMAX;
    const double* src = last < 0 ? a.y0 + j : yb;
    for (int d = CH_LANE; d < @D@; d += CH_NL) { const int s = gi[d]; ya[(long long)d * n] = s >= 0 ? src[(long long)s * n] : 0.0; }
    CH_SYNC
    const double t0 = tcur;
    const double r = a.rule[(long long)@K@ * a.nk + m];
    const double lo = t0 * (1 + 1e-9);
    double t1 = r > lo ? r : lo;
    t1 = t1 < te ? t1 : te;
    int na = 0, nr = 0;
    const int st = ph@N@::gsw_solve_core(sh@N@, ya, n, yb, n, pl, tb, t0, t1, dtc, rt, at, a.max_steps, &na, &nr);
    if (CH_LANE == 0) { a.cnt[(3LL * @K@) * n + j] = na; a.cnt[(3LL * @K@ + 1) * n + j] = nr; a.cnt[(3LL * @K@ + 2) * n + j] = st; }
    dtc = (t1 - t0) / (double)(na > 1 ? na : 1);
    tcur = t1; last = @K@; dl = @D@;
    CH_SYNC
  } else if (CH_LANE == 0) {
    a.cnt[(3LL * @K@) * n + j] = 0; a.cnt[(3LL * @K@ + 1) * n + j] = 0; a.cnt[(3LL * @K@ + 2) * n + j] = 0;
  }
'''

_CH_KERNEL = r'''
#ifdef __CUDACC__
extern "C" __global__ void gs_ch_kernel(CHArgs a, const int* __restrict__ tmap, long long nslot) {
  const long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (w >= nslot) return;                       // the whole warp leaves together
  const long long j = tmap ? (long long)tmap[w] : w;
  if (j < 0) return;
  gs_ch_one(a, j @NULLS@);
}
#ifdef GRADSOLVE_FFI
static char ch_why_buf[480];
static const char* ch_launch(cudaStream_t stream, const CHArgs& a, const int* tmap, long long nslot, long long block) {
  int b = ((block > 0 ? (int)block : 32) / 32) * 32;
  if (b < 32) b = 32;
  if (b > 1024) b = 1024;
  const int wpb = b / 32;
  const size_t smem = (size_t)wpb * sizeof(ph1::WarpShared);
  if (smem > (size_t)48 * 1024) {
    cudaError_t e = cudaFuncSetAttribute(gs_ch_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) {
      (void)cudaGetLastError();
      snprintf(ch_why_buf, sizeof(ch_why_buf), "shared-memory opt-in of %zu bytes (%d warps x %zu) for block %d: %s",
               smem, wpb, sizeof(ph1::WarpShared), b, cudaGetErrorString(e));
      return ch_why_buf;
    }
  }
  if (nslot > 0) gs_ch_kernel<<<(unsigned)((nslot + wpb - 1) / wpb), b, smem, stream>>>(a, tmap, nslot);
  cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) return nullptr;
  snprintf(ch_why_buf, sizeof(ch_why_buf), "%s (block %d, dynamic shared memory %zu bytes)", cudaGetErrorString(e), b, smem);
  return ch_why_buf;
}
#endif
#else
static void ch_host_loop(const CHArgs& a) {
@HOSTSH@
  for (long long j = 0; j < a.n; ++j) gs_ch_one(a, j @HOSTARGS@);
}
#endif
'''

_CH_FFI = r'''
#ifdef GRADSOLVE_FFI
typedef ffi::Buffer<ffi::F64> CHB;
typedef ffi::Buffer<ffi::S32> CHI;
typedef ffi::ResultBuffer<ffi::F64> CHR;
typedef ffi::ResultBuffer<ffi::S32> CHRI;
#define CH_PARAMS CHB y0, CHB p, CHB t0, CHB tend, CHB dt0, CHB rtol, CHB atol, CHB tab, CHI group, CHI node, CHI act, CHB rule, \
    CHI gidx, CHI tmap, CHR ya, CHR yl, CHRI cnt, int64_t max_steps, int64_t block
static const char* ch_args(CHArgs* a, CHB& y0, CHB& p, CHB& t0, CHB& tend, CHB& dt0, CHB& rtol, CHB& atol, CHB& tab, CHI& group,
                           CHI& node, CHI& act, CHB& rule, CHI& gidx, CHR& ya, CHR& yl, CHRI& cnt, int64_t max_steps) {
  const long long n = (long long)t0.element_count();
  if (n == 0) return "no trajectories";
  if (y0.element_count() % (size_t)n) return "y0 must be [DIN, n]";
  const long long din = (long long)(y0.element_count() / (size_t)n);
  if (tend.element_count() != (size_t)n || dt0.element_count() != (size_t)n || rtol.element_count() != (size_t)n ||
      atol.element_count() != (size_t)n || group.element_count() != (size_t)n || node.element_count() != (size_t)n)
    return "per-trajectory inputs must have n entries";
  if (act.element_count() % CH_K || act.element_count() != rule.element_count()) return "act / rule must be [K, NK]";
  if (gidx.element_count() != (size_t)((CH_K + 1) * CH_K * CH_DMAX)) return "gidx must be [K + 1, K, DMAX]";
  if (ya->element_count() != (size_t)(CH_DMAX * n) || yl->element_count() != (size_t)(CH_DMAX * n)) return "ya / yl must be [DMAX, n]";
  if (cnt->element_count() != (size_t)(3 * CH_K * n)) return "cnt must be [3 K, n]";
  a->n = n; a->nk = (int)(act.element_count() / CH_K); a->max_steps = (int)max_steps; a->din = (int)din;
  a->y0 = y0.typed_data(); a->p = p.typed_data(); a->t0 = t0.typed_data(); a->tend = tend.typed_data(); a->dt0 = dt0.typed_data();
  a->rtol = rtol.typed_data(); a->atol = atol.typed_data(); a->tab = tab.typed_data(); a->group = group.typed_data();
  a->node = node.typed_data(); a->act = act.typed_data(); a->rule = rule.typed_data(); a->gidx = gidx.typed_data();
  a->ya = ya->typed_data(); a->yl = yl->typed_data(); a->cnt = cnt->typed_data();
  return nullptr;
}
#define CH_BIND .Arg<CHB>().Arg<CHB>().Arg<CHB>().Arg<CHB>().Arg<CHB>().Arg<CHB>().Arg<CHB>().Arg<CHB>().Arg<CHI>().Arg<CHI>() \
    .Arg<CHI>().Arg<CHB>().Arg<CHI>().Arg<CHI>().Ret<CHB>().Ret<CHB>().Ret<CHI>() \
    .Attr<int64_t>("max_steps").Attr<int64_t>("block")
#ifdef __CUDACC__
static ffi::Error ChainFwdImpl(cudaStream_t stream, CH_PARAMS) {
  CHArgs a;
  const char* why = ch_args(&a, y0, p, t0, tend, dt0, rtol, atol, tab, group, node, act, rule, gidx, ya, yl, cnt, max_steps);
  if (why) return ffi::Error::InvalidArgument(std::string("ChainFwd: ") + why);
  const long long m = (long long)tmap.element_count();
  if (m != 0 && m < a.n) return ffi::Error::InvalidArgument("ChainFwd: tmap must be empty or have >= n entries");
  why = ch_launch(stream, a, m ? tmap.typed_data() : nullptr, m ? m : a.n, block);
  if (why) return ffi::Error::Internal(std::string("ChainFwd CUDA: ") + why);
  return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(ChainFwd, ChainFwdImpl, ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>() CH_BIND);
#else
static ffi::Error ChainFwdImpl(CH_PARAMS) {
  CHArgs a;
  const char* why = ch_args(&a, y0, p, t0, tend, dt0, rtol, atol, tab, group, node, act, rule, gidx, ya, yl, cnt, max_steps);
  if (why) return ffi::Error::InvalidArgument(std::string("ChainFwd: ") + why);
  (void)tmap; (void)block;            // the host loop's order does not change any trajectory's arithmetic
  ch_host_loop(a);
  return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(ChainFwd, ChainFwdImpl, ffi::Ffi::Bind() CH_BIND);
#endif
#endif  // GRADSOLVE_FFI
'''


def _namespaces(hs):
    """Phase bodies as namespaces ph1..phK, ph1 = the build with the largest D (its WarpShared stride for every warp)."""
    K = len(hs)
    rank = sorted(range(K), key=lambda k: -int(hs[k].D))
    ns_of = {k: i + 1 for i, k in enumerate(rank)}
    out = []
    for i, k in enumerate(rank):
        body, macros = _trim_warp(hs[k].source, f"build {k}", i > 0)
        out += [f"namespace ph{i + 1} {{", body, f"}}  // namespace ph{i + 1}"] + [f"#undef {m}" for m in macros]
    return out, ns_of


def chain_source(hs):
    """The generated C++ of build_chain(hs): phase k of every trajectory = hs[k] (namespace ph<ns_of[k]>)."""
    K = len(hs)
    dmax = max(int(h.D) for h in hs)
    ns, ns_of = _namespaces(hs)
    out = ["// gradsolve chained phases in one launch (warp): generated, do not edit", _HEAD,
           f"#define CH_K {K}", f"#define CH_DMAX {dmax}", f"#define PL_NPARAM {int(hs[0].P)}", f"#define PL_NTAB {int(hs[0].L)}"]
    out += ns
    out += ["#ifdef __CUDACC__", "  #define OL_HD_PL __host__ __device__", "#else", "  #define OL_HD_PL", "#endif", _CH_ARGS]
    shp = "".join(f", ph{i}::WarpShared* sh{i}" for i in range(1, K + 1))
    body = [f"OL_HD_PL inline void gs_ch_one(const CHArgs& a, long long j{shp}) {{",
            "  const long long n = a.n;",
            "  const int m = a.node[j];",
            "  double pl[PL_NPARAM + 1];",
            "  for (int c = 0; c < PL_NPARAM; ++c) pl[c] = a.p[(long long)c * n + j];",
            "  pl[PL_NPARAM] = 0.0;",
            "  const double* tb = (PL_NTAB > 0) ? a.tab + (long long)a.group[j] * (long long)PL_NTAB : a.tab;",
            "  const double te = a.tend[j], rt = a.rtol[j], at = a.atol[j];",
            "  double tcur = a.t0[j], dtc = a.dt0[j];",
            "  int last = -1, dl = 0;",
            "  double* ya = a.ya + j;",
            "  double* yb = a.yl + j;"]
    for k in range(K):
        body.append(_CH_PHASE.replace("@K@", str(k)).replace("@N@", str(ns_of[k])).replace("@D@", str(int(hs[k].D))))
    body += ["  for (int d = dl + CH_LANE; d < CH_DMAX; d += CH_NL) yb[(long long)d * n] = (double)NAN;   // rows past the last phase's state",
             "}"]
    out.append("\n".join(body))
    out.append(_CH_KERNEL.replace("@NULLS@", ", nullptr" * K)
               .replace("@HOSTSH@", "\n".join(f"  static thread_local ph{i}::WarpShared sh{i};" for i in range(1, K + 1)))
               .replace("@HOSTARGS@", "".join(f", &sh{i}" for i in range(1, K + 1))))
    out.append(_CH_FFI)
    return "\n".join(out)


class _ChSpec(NamedTuple):
    target: str
    device: str
    K: int
    dmax: int


class ChainHandle:
    """K warp builds chained per trajectory in one kernel (build_chain). run() returns (yl[DMAX, n], cnt[3K, n]) in the
    caller's order: yl = the end state of each trajectory's last phase (rows past its state NaN), cnt rows 3k..3k+2 =
    accepted, rejected, status of phase k (0, 0, 0 where the phase did not run)."""

    def __init__(self, hs, source, info, target):
        self.hs, self.source, self.build_info, self.target = list(hs), source, info, target
        self.device = hs[0].device
        self.K, self.dmax = len(hs), max(int(h.D) for h in hs)
        self.key = hashlib.sha1(source.encode()).hexdigest()[:16]
        self.spec = _ChSpec(target=target, device=self.device, K=self.K, dmax=self.dmax)

    def describe(self) -> dict:
        return dict(key=self.key, device=self.device, D=[int(h.D) for h in self.hs], build_keys=[h.gen.key for h in self.hs],
                    extra_flags=list(self.build_info.get("extra_flags", ())))

    def gather_table(self, idx):
        """idx: {(source, k): int array of length D_k} with source -1 (the input layout) or a phase index, entries = the
        source row of each target row or -1 for zero (cuda: a table [K + 1, K, DMAX] int32). Missing pairs: all -1."""
        g = np.full((self.K + 1, self.K, self.dmax), -1, np.int32)
        for (s, k), v in idx.items():
            v = np.asarray(v, np.int32)
            assert v.shape == (int(self.hs[k].D),), (s, k, v.shape)
            g[s + 1, k, :v.size] = v
        return g.reshape(-1)

    def run(self, *, y0, p, t0, tend, dt0, rtol, atol, tab, group, node, act, rule, gidx, tmap=None, max_steps=50000, block=32):
        """SoA inputs: y0[DIN, n], p[P, n]; t0, tend, dt0, rtol, atol [n] (f64); tab[G, L]; group, node [n] (int32);
        act[K, NK] (int32, phase k runs on node m when act[k, m]), rule[K, NK] (f64), gidx (gather_table); tmap: None
        (caller's order) or an int32 schedule of >= n slots (trajectory or -1). jit-able."""
        f64, i32 = jnp.float64, jnp.int32
        args = dict(y0=jnp.asarray(y0, f64), p=jnp.asarray(p, f64), t0=jnp.asarray(t0, f64), tend=jnp.asarray(tend, f64),
                    dt0=jnp.asarray(dt0, f64), rtol=jnp.asarray(rtol, f64), atol=jnp.asarray(atol, f64), tab=jnp.asarray(tab, f64),
                    group=jnp.asarray(group, i32), node=jnp.asarray(node, i32), act=jnp.asarray(act, i32), rule=jnp.asarray(rule, f64),
                    gidx=jnp.asarray(gidx, i32), tmap=jnp.zeros((0,), i32) if tmap is None else jnp.asarray(tmap, i32))
        args = C._place_cpu(self.hs[0], args)
        if any(isinstance(v, jax.core.Tracer) for v in args.values()):
            return _ch_run_body(self.spec, args, int(max_steps), int(block))
        with C._on(self.device):
            return _ch_run_jit(self.spec, int(max_steps), int(block))(args)


@functools.lru_cache(maxsize=None)
def _ch_run_jit(spec, max_steps, block):
    return jax.jit(functools.partial(_ch_run_body, spec, max_steps=max_steps, block=block))


def _ch_run_body(spec, a, max_steps, block):
    n = int(a["t0"].shape[0])
    sds = jax.ShapeDtypeStruct
    outs = (sds((spec.dmax, n), jnp.float64), sds((spec.dmax, n), jnp.float64), sds((3 * spec.K, n), jnp.int32))
    call = jax.ffi.ffi_call(spec.target, outs, vmap_method="sequential")
    with C._on(spec.device):
        _, yl, cnt = call(a["y0"], a["p"], a["t0"], a["tend"], a["dt0"], a["rtol"], a["atol"], a["tab"], a["group"], a["node"],
                          a["act"], a["rule"], a["gidx"], a["tmap"], max_steps=np.int64(max_steps), block=np.int64(block))
    return yl, cnt


def build_chain(hs, *, extra_flags=(), fmad=True) -> ChainHandle:
    """One kernel in which every trajectory runs the warp builds hs in order (each phase where act says so), the state
    handed from phase to phase by an in-kernel gather (ChainHandle.gather_table). Requirements as build_parallel's.
    extra_flags are appended to the nvcc command (e.g. ("-maxrregcount=200",)); ignored by the CPU build."""
    hs = list(hs)
    _check(hs)
    src = chain_source(hs)
    dev = hs[0].device
    flags = tuple(extra_flags) if dev != "cpu" else ()
    fm = bool(fmad) if dev != "cpu" else True
    hkey = ("chain", src, dev, flags, fm)
    if hkey in _HANDLES:
        return _HANDLES[hkey]
    key = hashlib.sha1(src.encode()).hexdigest()[:16]
    info = dict(_build.compile_rodas5p(src, f"ch_{key}", dev, extra_flags=flags, fmad=fm))
    info["extra_flags"] = flags
    tkey = hashlib.sha1((info["so"] + "|chain").encode()).hexdigest()[:16]
    plat = "cpu" if dev == "cpu" else "cuda"
    target = f"chainlaunch_{tkey}_{plat}"
    lib = ctypes.cdll.LoadLibrary(info["so"])
    if target not in _REGISTERED:
        jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(lib.ChainFwd), platform=_ffi_bridge._PLATFORM[plat], api_version=1)
        _REGISTERED.add(target)
    h = ChainHandle(hs, src, info, target)
    h._lib = lib
    _HANDLES[hkey] = h
    return h
