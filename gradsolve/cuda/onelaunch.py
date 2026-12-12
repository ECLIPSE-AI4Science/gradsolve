"""Two-phase forward solve in ONE kernel launch (opt-in): phase 1 with one cuda_rodas5p build, an in-kernel remap
of the state at a per-trajectory switch time, then phase 2 with a second build.

GRAVITAX's massive-neutrino C_l lane solves each (cosmology, k) trajectory with two builds: the full hierarchy up to
t1 = min(tau_switch, t_end), the remap project_flat at t1, then a smaller fluid system from t1 to t_end. Run as two
launches (two kernel calls, the remap in JAX between them), the slowest trajectory of launch 1 and the slowest of
launch 2 add up at small batches. :func:`build_onelaunch` composes the two builds' generated code into one kernel in
which each trajectory runs phase 1, the remap and phase 2 back to back.

Per trajectory (gs_ol_one in the generated source):
- phase 1 is the phase-1 build's own solve_one from t0 to t1 = min(t_switch, t_end), on a save context that holds
  the saves with t_save <= t1 (the two-launch merge rule: launch 1 owns those saves);
- if t1 < t_end and phase 1 returned status 0: the remap (a JAX function remap(t, y, p[, tab]) -> (D2,) traced to
  C by the scalar translator) at t1, then the phase-2 build's solve_one from t1 to t_end with a fresh stepper
  (its own dt0, fresh controller history, as a second launch starts), on the remaining saves; an optional per-trajectory
  t_stop2 ends phase 2 earlier (the saves after it are left NaN / 0 for a caller's third stage);
- statuses: status1 is phase 1's (0 where a two-launch chain's launch 1 returns 4, because phase 1 ends at t1 with
  only its own saves; in the tangent one launches 4 where live saves lie before t0, and phase 2 still runs); status2 is phase 2's, -1 when the trajectory does not switch (t1 = t_end) and -2 when phase 1
  failed (phase 2's live saves NaN, dead saves 0).
So phase 1's step counts and saves equal a launch-1 run bit for bit, and phase 2's equal a launch-2 run started from
the same remapped state. The only difference from a chain whose remap runs in JAX is that remap's round-off.

Layouts (taken from the two handles, which must agree): "thread" (one thread per trajectory, float64 builds), "warp"
(both builds layout="warp": one warp per trajectory, the remap on lane 0 between the phases) and "thread32" (both
builds precision="float32": float32 phases, the remap in FLOAT64 between them on the widened phase-1 state, as a chain
that casts launch 1's float32 end state to float64 for its JAX remap; S float32).

Requirements: both builds forward, with sources= and live=True, the same P, L, src_row and NSRC, no safeguard
statistics, the same device. Nothing here changes :mod:`cuda_rodas5p`: its builds, keys and results are those of a
build that never met this module.
"""
from __future__ import annotations

import ctypes
import functools
import hashlib
import math
import re
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from gradsolve.cuda import _build, _ffi_bridge, _scalar_ir
from gradsolve.cuda import cuda_rodas5p as C

__all__ = ["build_onelaunch", "OneLaunchHandle", "remap_source", "build_onelaunch_tan", "OneLaunchTanHandle", "remap_tan_source",
           "build_onelaunch_tan3", "OneLaunchTan3Handle", "select_source"]

# Phase bodies are the builds' generated sources cut before their own kernel / host entry.
_CUT_THREAD = "\n#ifdef __CUDACC__\n// One thread per trajectory"
_CUT_WARP = "#ifndef __CUDACC__\n// Host emulation entry"
_SMEM_DECL = "#ifdef __CUDACC__\nextern __shared__ double gsw_smem[];\n#endif"
_GSW_SH_LINE = "  return reinterpret_cast<WarpShared*>(gsw_smem) + (threadIdx.x >> 5);"
_GSW_SH_HEAD = "HD inline WarpShared* gsw_sh(WarpShared* p) {"


def _macros(body):
    return sorted(set(re.findall(r"^[ \t]*#[ \t]*define[ \t]+(\w+)", body, flags=re.M)))


def _no_extern_c(body, what):
    if re.search(r'^\s*extern "C"', body, flags=re.M):
        raise RuntimeError(f"one launch: unexpected extern \"C\" in the {what} body (the generated layout changed)")


def _trim_thread(src, what):
    if src.count(_CUT_THREAD) != 1:
        raise RuntimeError(f"one launch: the {what} source has {src.count(_CUT_THREAD)} per-thread kernel anchors, expected 1")
    body = src[:src.index(_CUT_THREAD)]
    _no_extern_c(body, what)
    return body, _macros(body)


def _trim_warp(src, what, phase2):
    for tok in (_CUT_WARP, _SMEM_DECL, _GSW_SH_LINE, _GSW_SH_HEAD):
        if src.count(tok) != 1:
            raise RuntimeError(f"one launch: the {what} warp source has {src.count(tok)} copies of {tok[:40]!r}, expected 1")
    body = src[:src.index(_CUT_WARP)]
    body = body.replace(_SMEM_DECL, "// (gsw_smem: declared once at file scope by the one-launch source)")
    if phase2:     # phase 2's shared region at phase 1's stride: warp w's two regions coincide, never another warp's
        body = body.replace(_GSW_SH_LINE, "  return reinterpret_cast<WarpShared*>(reinterpret_cast<char*>(gsw_smem) + "
                                          "(size_t)(threadIdx.x >> 5) * sizeof(::ph1::WarpShared));   // one launch: phase 1's stride")
        body = body.replace(_GSW_SH_HEAD, 'static_assert(sizeof(WarpShared) <= sizeof(::ph1::WarpShared), '
                                          '"one launch: the phase-2 WarpShared must fit in the phase-1 stride");\n' + _GSW_SH_HEAD)
    _no_extern_c(body, what)
    return body, _macros(body)


def remap_source(remap, D1, D2, P, L):
    """C source of remap(t, y[D1], p[P][, tab[L]]) -> (D2,) as remap(t, y, p, tab, out) (scalar translator)."""
    prog = _scalar_ir.trace_rhs(remap, int(D1), int(P), int(L), n_out=int(D2))
    return _scalar_ir.emit_sources_c(prog, fname="remap", out_name="out", tab_name="tab", define="NREMAP")


# ---------------------------------------------------------------------------------------------------------------------
# Generated C++. Save addressing as the engine's: entry (q, c) of trajectory j at S[(q NSRC + c) sn + j cs], with
# (sn, cs) = (n, 1) for the SoA layout [NSAVE * NSRC, n] and (1, NSAVE * NSRC) for the caller layout (n, NSAVE, NSRC).
# Phase 2's save context starts at save j0 (the first save after t1): base S + j0 NSRC sn.
# ---------------------------------------------------------------------------------------------------------------------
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
'''

_ARGS = r'''
struct OLArgs {
  long long n; int max_steps; int nsave; long long sn, cs;
  const double* y0; const double* p; const double* t0; const double* tsw; const double* tend; const double* dt0;
  const double* dt02; const double* tstop2; const double* rtol; const double* atol; const double* tab; const int* group;
  const double* tsave; const double* srctab; const int* live;
  const float* tab32; const float* tsave32; const float* srctab32;      // float32 phases only
  OL_SREAL* S; double* yf; double* y20; int* cnt;   // cnt [6, n]: na1, nr1, st1, na2, nr2, st2
  double tol2;              // phase 2's tolerances are rtol, atol times tol2 (1.0: the same as phase 1's)
};
#ifdef __CUDACC__
  #define OL_HD __host__ __device__
#else
  #define OL_HD
#endif
OL_HD inline int ol_j0(const double* ts, int nsave, double t1) {
  int j0 = 0;
  while (j0 < nsave && ts[j0] <= t1) ++j0;           // phase 1 owns t_save <= t1 (the two-launch merge rule)
  return j0;
}
// Phase 2's end: t_stop2 clamped to [t1, t_end] (t_stop2 >= t_end, the default: t_end, every later save phase 2's).
OL_HD inline double ol_t2(double tstop2, double t1, double te) {
  return tstop2 < te ? (tstop2 > t1 ? tstop2 : t1) : te;
}
// Saves q >= from that no phase wrote: NaN where live, 0 where dead (phase 1 failed on a switching trajectory: from the
// first phase-2 save; phase 2 stopped at t_stop2 < t_end: from the first save after t_stop2, the caller's next launch).
OL_HD inline void ol_fill_failed(const OLArgs& a, long long j, int j0, const int* lv) {
  for (int q = j0; q < a.nsave; ++q)
    for (int c = 0; c < P1_NSRC; ++c)
      a.S[((long long)q * P1_NSRC + c) * a.sn + j * a.cs] = lv[q] ? (OL_SREAL)NAN : (OL_SREAL)0;
}
'''

_DRIVER_THREAD = r'''
// One trajectory, per-thread layout (float64 phases, float64 remap).
OL_HD inline void gs_ol_one(const OLArgs& a, long long j) {
  const long long n = a.n;
  const int nsave = a.nsave;
  double y[P1_DIM], pl[P1_NPARAM + 1];
  for (int i = 0; i < P1_DIM; ++i) y[i] = a.y0[(long long)i * n + j];
  for (int c = 0; c < P1_NPARAM; ++c) pl[c] = a.p[(long long)c * n + j];
  pl[P1_NPARAM] = 0.0;
  const long long g = a.group[j];
  const double* tb = (P1_NTAB > 0) ? a.tab + g * (long long)P1_NTAB : a.tab;
  const double* ts = a.tsave + g * nsave;
  const double* sr = a.srctab + g * nsave * P1_NSROW;
  const int* lv = a.live + g * nsave;
  const double te = a.tend[j];
  const double t1 = a.tsw[j] < te ? a.tsw[j] : te;
  const int j0 = ol_j0(ts, nsave, t1);
  ph1::SaveCtx sv1;
  sv1.ts = ts; sv1.srow = sr; sv1.S = a.S; sv1.sn = a.sn; sv1.col = j * a.cs; sv1.nsave = j0; sv1.live = lv;
  int a1 = 0, r1 = 0;
  const int s1 = ph1::solve_one(y, pl, tb, a.t0[j], t1, a.dt0[j], a.rtol[j], a.atol[j], a.max_steps, &a1, &r1, &sv1);
  int* cnt = a.cnt;
  cnt[0 * n + j] = a1; cnt[1 * n + j] = r1; cnt[2 * n + j] = s1;
  for (int i = 0; i < P2_DIM; ++i) a.y20[(long long)i * n + j] = (double)NAN;
  if (t1 < te && s1 == 0) {
    double y2[P2_DIM];
    ph1::remap(t1, y, pl, tb, y2);
    for (int i = 0; i < P2_DIM; ++i) a.y20[(long long)i * n + j] = y2[i];
    const double t2 = ol_t2(a.tstop2[j], t1, te);
    const int j1 = t2 < te ? ol_j0(ts, nsave, t2) : nsave;
    ph2::SaveCtx sv2;
    sv2.ts = ts + j0; sv2.srow = sr + (long long)j0 * P1_NSROW; sv2.S = a.S + (long long)j0 * P1_NSRC * a.sn;
    sv2.sn = a.sn; sv2.col = j * a.cs; sv2.nsave = j1 - j0; sv2.live = lv + j0;
    int a2 = 0, r2 = 0;
    const int s2 = ph2::solve_one(y2, pl, tb, t1, t2, a.dt02[j], a.rtol[j] * a.tol2, a.atol[j] * a.tol2, a.max_steps, &a2, &r2, &sv2);
    cnt[3 * n + j] = a2; cnt[4 * n + j] = r2; cnt[5 * n + j] = s2;
    if (j1 < nsave) ol_fill_failed(a, j, j1, lv);
    for (int i = 0; i < P1_DIM; ++i) a.yf[(long long)i * n + j] = i < P2_DIM ? y2[i] : (double)NAN;
  } else {
    cnt[3 * n + j] = 0; cnt[4 * n + j] = 0; cnt[5 * n + j] = (t1 < te) ? -2 : -1;
    if (t1 < te) ol_fill_failed(a, j, j0, lv);
    for (int i = 0; i < P1_DIM; ++i) a.yf[(long long)i * n + j] = y[i];
  }
}
'''

_DRIVER_THREAD32 = r'''
// One trajectory, per-thread layout with float32 phases. The phases read float32 copies of tab / tsave / srctab
// (device casts, as cuda_rodas5p.run casts for a float32 build) and y0, p, t0, t1, dt0, rtol, atol cast in-thread
// (the same round-to-nearest cast). The remap runs in FLOAT64 (namespace ph1::rm) on the widened phase-1 state with the
// float64 p, tab and t1, then is narrowed for phase 2, as a chain that remaps launch 1's float32 end state in float64.
// The merge rule compares the float64 save times with the float64 t1 (and t2). S is float32.
OL_HD inline void gs_ol_one(const OLArgs& a, long long j) {
  typedef ph1::real R1;
  typedef ph2::real R2;
  const long long n = a.n;
  const int nsave = a.nsave;
  R1 y[P1_DIM], pl[P1_NPARAM + 1];
  double pl64[P1_NPARAM + 1];
  for (int i = 0; i < P1_DIM; ++i) y[i] = (R1)a.y0[(long long)i * n + j];
  for (int c = 0; c < P1_NPARAM; ++c) { pl64[c] = a.p[(long long)c * n + j]; pl[c] = (R1)pl64[c]; }
  pl64[P1_NPARAM] = 0.0; pl[P1_NPARAM] = (R1)0;
  const long long g = a.group[j];
  const R1* tb = (P1_NTAB > 0) ? a.tab32 + g * (long long)P1_NTAB : a.tab32;
  const double* tb64 = (P1_NTAB > 0) ? a.tab + g * (long long)P1_NTAB : a.tab;
  const double* ts64 = a.tsave + g * nsave;
  const R1* ts = a.tsave32 + g * nsave;
  const R1* sr = a.srctab32 + g * nsave * P1_NSROW;
  const int* lv = a.live + g * nsave;
  const double te = a.tend[j];
  const double t1 = a.tsw[j] < te ? a.tsw[j] : te;
  const int j0 = ol_j0(ts64, nsave, t1);
  ph1::SaveCtx sv1;
  sv1.ts = ts; sv1.srow = sr; sv1.S = a.S; sv1.sn = a.sn; sv1.col = j * a.cs; sv1.nsave = j0; sv1.live = lv;
  int a1 = 0, r1 = 0;
  const int s1 = ph1::solve_one(y, pl, tb, (R1)a.t0[j], (R1)t1, (R1)a.dt0[j], (R1)a.rtol[j], (R1)a.atol[j], a.max_steps,
                                &a1, &r1, &sv1);
  int* cnt = a.cnt;
  cnt[0 * n + j] = a1; cnt[1 * n + j] = r1; cnt[2 * n + j] = s1;
  for (int i = 0; i < P2_DIM; ++i) a.y20[(long long)i * n + j] = (double)NAN;
  if (t1 < te && s1 == 0) {
    double y64[P1_DIM], y2d[P2_DIM];
    for (int i = 0; i < P1_DIM; ++i) y64[i] = (double)y[i];
    ph1::rm::remap(t1, y64, pl64, tb64, y2d);
    R2 y2[P2_DIM], pl2[P1_NPARAM + 1];
    for (int i = 0; i < P2_DIM; ++i) { a.y20[(long long)i * n + j] = y2d[i]; y2[i] = (R2)y2d[i]; }
    for (int c = 0; c <= P1_NPARAM; ++c) pl2[c] = (R2)pl64[c];
    const double t2 = ol_t2(a.tstop2[j], t1, te);
    const int j1 = t2 < te ? ol_j0(ts64, nsave, t2) : nsave;
    ph2::SaveCtx sv2;
    sv2.ts = ts + j0; sv2.srow = sr + (long long)j0 * P1_NSROW; sv2.S = a.S + (long long)j0 * P1_NSRC * a.sn;
    sv2.sn = a.sn; sv2.col = j * a.cs; sv2.nsave = j1 - j0; sv2.live = lv + j0;
    int a2 = 0, r2 = 0;
    const int s2 = ph2::solve_one(y2, pl2, tb, (R2)t1, (R2)t2, (R2)a.dt02[j], (R2)(a.rtol[j] * a.tol2), (R2)(a.atol[j] * a.tol2), a.max_steps,
                                  &a2, &r2, &sv2);
    cnt[3 * n + j] = a2; cnt[4 * n + j] = r2; cnt[5 * n + j] = s2;
    if (j1 < nsave) ol_fill_failed(a, j, j1, lv);
    for (int i = 0; i < P1_DIM; ++i) a.yf[(long long)i * n + j] = i < P2_DIM ? (double)y2[i] : (double)NAN;
  } else {
    cnt[3 * n + j] = 0; cnt[4 * n + j] = 0; cnt[5 * n + j] = (t1 < te) ? -2 : -1;
    if (t1 < te) ol_fill_failed(a, j, j0, lv);
    for (int i = 0; i < P1_DIM; ++i) a.yf[(long long)i * n + j] = (double)y[i];
  }
}
'''

_KERNEL_THREAD = r'''
#ifdef __CUDACC__
// Thread t integrates trajectory tmap[t] (-1 = idle; no tmap = t). Every output is in the caller's columns.
extern "C" __global__ void gs_ol_kernel(OLArgs a, const int* __restrict__ tmap, long long nthr) {
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nthr) return;
  const long long j = tmap ? (long long)tmap[t] : t;
  if (j < 0) return;
  gs_ol_one(a, j);
}
#ifdef GRADSOLVE_FFI
static const char* ol_launch(cudaStream_t stream, const OLArgs& a, const int* tmap, long long nthr, long long block) {
  const int bs = block > 0 ? (int)block : 64;
  if (nthr > 0) gs_ol_kernel<<<(unsigned)((nthr + bs - 1) / bs), bs, 0, stream>>>(a, tmap, nthr);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}
#endif
#else
static void ol_host_loop(const OLArgs& a) {
  for (long long j = 0; j < a.n; ++j) gs_ol_one(a, j);
}
#endif
'''

_DRIVER_WARP = r'''
#ifdef __CUDA_ARCH__
  #define OL_LANE ((int)(threadIdx.x & 31u))
  #define OL_NL 32
  #define OL_SYNC __syncwarp();
#else
  #define OL_LANE 0
  #define OL_NL 1
  #define OL_SYNC
#endif
// One trajectory, warp layout: each phase runs its build's warp solver (gsw_solve_core: state in shared memory, lanes
// over components). Every lane computes the same scalars; lane 0 runs the remap (through global memory: phase 1's end
// state in yf, the remapped state in y20) and the scalar writes.
OL_HD inline void gs_ol_warp_one(const OLArgs& a, long long j, ph1::WarpShared* sh1, ph2::WarpShared* sh2) {
  const long long n = a.n;
  const int nsave = a.nsave;
  double pl[P1_NPARAM + 1];
  for (int c = 0; c < P1_NPARAM; ++c) pl[c] = a.p[(long long)c * n + j];
  pl[P1_NPARAM] = 0.0;
  const long long g = a.group[j];
  const double* tb = (P1_NTAB > 0) ? a.tab + g * (long long)P1_NTAB : a.tab;
  const double* ts = a.tsave + g * nsave;
  const double* sr = a.srctab + g * nsave * P1_NSROW;
  const int* lv = a.live + g * nsave;
  const double te = a.tend[j];
  const double t1 = a.tsw[j] < te ? a.tsw[j] : te;
  const int j0 = ol_j0(ts, nsave, t1);
  ph1::SaveCtx sv1;
  sv1.ts = ts; sv1.srow = sr; sv1.S = a.S; sv1.sn = a.sn; sv1.col = j * a.cs; sv1.nsave = j0; sv1.live = lv;
  int a1 = 0, r1 = 0, a2 = 0, r2 = 0, s2;
  const int s1 = ph1::gsw_solve_core(sh1, a.y0 + j, n, a.yf + j, n, pl, tb, a.t0[j], t1, a.dt0[j], a.rtol[j], a.atol[j],
                                     a.max_steps, &a1, &r1, &sv1);
  if (t1 < te && s1 == 0) {
    if (OL_LANE == 0) {
      double y1[P1_DIM], y2[P2_DIM];
      for (int i = 0; i < P1_DIM; ++i) y1[i] = a.yf[(long long)i * n + j];
      ph1::remap(t1, y1, pl, tb, y2);
      for (int i = 0; i < P2_DIM; ++i) a.y20[(long long)i * n + j] = y2[i];
    }
    OL_SYNC
    const double t2 = ol_t2(a.tstop2[j], t1, te);
    const int j1 = t2 < te ? ol_j0(ts, nsave, t2) : nsave;
    ph2::SaveCtx sv2;
    sv2.ts = ts + j0; sv2.srow = sr + (long long)j0 * P1_NSROW; sv2.S = a.S + (long long)j0 * P1_NSRC * a.sn;
    sv2.sn = a.sn; sv2.col = j * a.cs; sv2.nsave = j1 - j0; sv2.live = lv + j0;
    s2 = ph2::gsw_solve_core(sh2, a.y20 + j, n, a.yf + j, n, pl, tb, t1, t2, a.dt02[j], a.rtol[j] * a.tol2, a.atol[j] * a.tol2,
                             a.max_steps, &a2, &r2, &sv2);
    if (j1 < nsave && OL_LANE == 0) ol_fill_failed(a, j, j1, lv);
    for (int i = P2_DIM + OL_LANE; i < P1_DIM; i += OL_NL) a.yf[(long long)i * n + j] = (double)NAN;
  } else {
    s2 = (t1 < te) ? -2 : -1;
    for (int i = OL_LANE; i < P2_DIM; i += OL_NL) a.y20[(long long)i * n + j] = (double)NAN;
    if (t1 < te && OL_LANE == 0) ol_fill_failed(a, j, j0, lv);
  }
  if (OL_LANE == 0) {
    int* cnt = a.cnt;
    cnt[0 * n + j] = a1; cnt[1 * n + j] = r1; cnt[2 * n + j] = s1;
    cnt[3 * n + j] = a2; cnt[4 * n + j] = r2; cnt[5 * n + j] = s2;
  }
}
#ifdef __CUDACC__
// Warp w of the grid takes slot w: trajectory tmap[w] (-1 = idle), or w with no tmap. On the card gsw_sh() derives each
// phase's shared-memory region from gsw_smem and the warp index; the WarpShared pointers are unused there.
extern "C" __global__ void gs_ol_kernel(OLArgs a, const int* __restrict__ tmap, long long nslot) {
  const long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (w >= nslot) return;                       // the whole warp leaves together
  const long long j = tmap ? (long long)tmap[w] : w;
  if (j < 0) return;
  gs_ol_warp_one(a, j, nullptr, nullptr);
}
// Block = whole warps (rounded down to a multiple of 32, at least 32, at most 1024), one phase-1 WarpShared per warp in
// dynamic shared memory, opted in above 48 KB on EVERY launch (a static "already set" flag would be one object for
// every loaded library of the process: the engine's warp block learned that on 30 Nov).
#ifdef GRADSOLVE_FFI
static char ol_why_buf[480];
static const char* ol_launch(cudaStream_t stream, const OLArgs& a, const int* tmap, long long nslot, long long block) {
  int b = ((block > 0 ? (int)block : 32) / 32) * 32;
  if (b < 32) b = 32;
  if (b > 1024) b = 1024;
  const int wpb = b / 32;
  const size_t smem = (size_t)wpb * sizeof(ph1::WarpShared);
  if (smem > (size_t)48 * 1024) {
    cudaError_t e = cudaFuncSetAttribute(gs_ol_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) {
      (void)cudaGetLastError();
      snprintf(ol_why_buf, sizeof(ol_why_buf), "shared-memory opt-in of %zu bytes (%d warps x %zu) for block %d: %s",
               smem, wpb, sizeof(ph1::WarpShared), b, cudaGetErrorString(e));
      return ol_why_buf;
    }
  }
  if (nslot > 0) gs_ol_kernel<<<(unsigned)((nslot + wpb - 1) / wpb), b, smem, stream>>>(a, tmap, nslot);
  cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) return nullptr;
  snprintf(ol_why_buf, sizeof(ol_why_buf), "%s (block %d, dynamic shared memory %zu bytes)", cudaGetErrorString(e), b, smem);
  return ol_why_buf;
}
#endif
#else
static void ol_host_loop(const OLArgs& a) {
  static thread_local ph1::WarpShared sh1;     // host emulation: the lanes run one after another inside each phase
  static thread_local ph2::WarpShared sh2;
  for (long long j = 0; j < a.n; ++j) gs_ol_warp_one(a, j, &sh1, &sh2);
}
#endif
'''

# The FFI handler OneLaunchFwd (CPU and CUDA), shared by every layout. Args y0[D1, n], p[P, n], t0, tsw, tend, dt0,
# dt02, tstop2, rtol, atol [n] (f64), tab[G, L], group[n] (s32), tsave[G, NS], srctab[G, NS * NSROW], live[G, NS] (s32),
# tab32, tsave32, srctab32 (f32; empty unless the phases are float32), tmap[m] (s32, m = 0 or >= n). Rets S
# (SoA [NS * NSRC, n] or caller (n, NS, NSRC); OL_SREAL), yf[D1, n], y20[D2, n] (f64), cnt[6, n] (s32).
# Attrs max_steps, block, s_caller (1: caller layout), tol2 (phase 2's tolerances = rtol, atol times tol2).
_FFI = r'''
#ifdef GRADSOLVE_FFI
typedef ffi::Buffer<ffi::F64> OLB;
typedef ffi::Buffer<ffi::F32> OLF;
typedef ffi::Buffer<ffi::S32> OLI;
typedef ffi::ResultBuffer<OL_SFFI> OLRS;
typedef ffi::ResultBuffer<ffi::F64> OLR;
typedef ffi::ResultBuffer<ffi::S32> OLRI;
static const char* ol_args(OLArgs* a, OLB& y0, OLB& p, OLB& t0, OLB& tsw, OLB& tend, OLB& dt0, OLB& dt02, OLB& tstop2, OLB& rtol,
                           OLB& atol, OLB& tab, OLI& group, OLB& tsave, OLB& srctab, OLI& live, OLF& tab32,
                           OLF& tsave32, OLF& srctab32, OLRS& S, OLR& yf, OLR& y20, OLRI& cnt, int64_t max_steps,
                           int64_t s_caller, double tol2) {
  const long long n = (long long)t0.element_count();
  const long long ns = (long long)tsave.dimensions().back();
  if (y0.element_count() != (size_t)(P1_DIM * n)) return "y0 must be [D1, n]";
  if (tsw.element_count() != (size_t)n || tend.element_count() != (size_t)n || dt0.element_count() != (size_t)n ||
      dt02.element_count() != (size_t)n || tstop2.element_count() != (size_t)n || rtol.element_count() != (size_t)n ||
      atol.element_count() != (size_t)n ||
      group.element_count() != (size_t)n) return "per-trajectory inputs must have n entries";
  if (S->element_count() != (size_t)(ns * P1_NSRC * n)) return "S must hold NSAVE * NSRC * n entries";
  if (yf->element_count() != (size_t)(P1_DIM * n) || y20->element_count() != (size_t)(P2_DIM * n)) return "yf / y20 shape";
  if (cnt->element_count() != (size_t)(6 * n)) return "cnt must be [6, n]";
  if (srctab.element_count() != tsave.element_count() * P1_NSROW) return "srctab must be [G, NSAVE * NSROW]";
  if (live.element_count() != tsave.element_count()) return "live must be [G, NSAVE]";
#if OL_F32
  if (tab32.element_count() != tab.element_count() || tsave32.element_count() != tsave.element_count() ||
      srctab32.element_count() != srctab.element_count()) return "tab32 / tsave32 / srctab32 must match tab / tsave / srctab";
#endif
  a->n = n; a->max_steps = (int)max_steps; a->nsave = (int)ns; a->tol2 = tol2;
  a->sn = s_caller ? 1 : n; a->cs = s_caller ? ns * P1_NSRC : 1;
  a->y0 = y0.typed_data(); a->p = p.typed_data(); a->t0 = t0.typed_data(); a->tsw = tsw.typed_data();
  a->tend = tend.typed_data(); a->dt0 = dt0.typed_data(); a->dt02 = dt02.typed_data(); a->tstop2 = tstop2.typed_data(); a->rtol = rtol.typed_data();
  a->atol = atol.typed_data(); a->tab = tab.typed_data(); a->group = group.typed_data(); a->tsave = tsave.typed_data();
  a->srctab = srctab.typed_data(); a->live = live.typed_data();
  a->tab32 = tab32.typed_data(); a->tsave32 = tsave32.typed_data(); a->srctab32 = srctab32.typed_data();
  a->S = S->typed_data(); a->yf = yf->typed_data(); a->y20 = y20->typed_data(); a->cnt = cnt->typed_data();
  return nullptr;
}
#define OL_BIND .Arg<OLB>().Arg<OLB>().Arg<OLB>().Arg<OLB>().Arg<OLB>().Arg<OLB>().Arg<OLB>().Arg<OLB>().Arg<OLB>().Arg<OLB>() \
    .Arg<OLB>().Arg<OLI>().Arg<OLB>().Arg<OLB>().Arg<OLI>().Arg<OLF>().Arg<OLF>().Arg<OLF>().Arg<OLI>() \
    .Ret<ffi::Buffer<OL_SFFI>>().Ret<OLB>().Ret<OLB>().Ret<OLI>() \
    .Attr<int64_t>("max_steps").Attr<int64_t>("block").Attr<int64_t>("s_caller").Attr<double>("tol2")
#define OL_PARAMS OLB y0, OLB p, OLB t0, OLB tsw, OLB tend, OLB dt0, OLB dt02, OLB tstop2, OLB rtol, OLB atol, OLB tab, OLI group, \
    OLB tsave, OLB srctab, OLI live, OLF tab32, OLF tsave32, OLF srctab32, OLI tmap, OLRS S, OLR yf, OLR y20, OLRI cnt, \
    int64_t max_steps, int64_t block, int64_t s_caller, double tol2
#ifdef __CUDACC__
static ffi::Error OneLaunchFwdImpl(cudaStream_t stream, OL_PARAMS) {
  OLArgs a;
  const char* why = ol_args(&a, y0, p, t0, tsw, tend, dt0, dt02, tstop2, rtol, atol, tab, group, tsave, srctab, live, tab32,
                            tsave32, srctab32, S, yf, y20, cnt, max_steps, s_caller, tol2);
  if (why) return ffi::Error::InvalidArgument(std::string("OneLaunchFwd: ") + why);
  const long long m = (long long)tmap.element_count();
  if (m != 0 && m < a.n) return ffi::Error::InvalidArgument("OneLaunchFwd: tmap must be empty or have >= n entries");
  why = ol_launch(stream, a, m ? tmap.typed_data() : nullptr, m ? m : a.n, block);
  if (why) return ffi::Error::Internal(std::string("OneLaunchFwd CUDA: ") + why);
  return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(OneLaunchFwd, OneLaunchFwdImpl, ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>() OL_BIND);
#else
static ffi::Error OneLaunchFwdImpl(OL_PARAMS) {
  OLArgs a;
  const char* why = ol_args(&a, y0, p, t0, tsw, tend, dt0, dt02, tstop2, rtol, atol, tab, group, tsave, srctab, live, tab32,
                            tsave32, srctab32, S, yf, y20, cnt, max_steps, s_caller, tol2);
  if (why) return ffi::Error::InvalidArgument(std::string("OneLaunchFwd: ") + why);
  (void)tmap; (void)block;            // the host loop's order does not change any trajectory's arithmetic
  ol_host_loop(a);
  return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(OneLaunchFwd, OneLaunchFwdImpl, ffi::Ffi::Bind() OL_BIND);
#endif
#endif  // GRADSOLVE_FFI
'''


def combined_source(src1, src2, remap_c, layout, D1, D2, P, L, nsrow, nsrc):
    """The one-launch C++ source: phase bodies in namespaces ph1 / ph2 (every phase-1 macro #undef'd before phase 2),
    the remap in ph1 (in ph1::rm with real = double for float32 phases), the driver of the layout and the FFI handler."""
    if layout == "warp":
        b1, m1 = _trim_warp(src1, "phase-1", False)
        b2, m2 = _trim_warp(src2, "phase-2", True)
    else:
        b1, m1 = _trim_thread(src1, "phase-1")
        b2, m2 = _trim_thread(src2, "phase-2")
    f32 = layout == "thread32"
    out = [f"// gradsolve one launch ({layout}): generated, do not edit", _HEAD]
    if layout == "warp":
        out += ["#ifdef __CUDACC__", "extern __shared__ double gsw_smem[];   // both phases' WarpShared regions", "#endif"]
    out += [f"#define P1_DIM {int(D1)}", f"#define P2_DIM {int(D2)}", f"#define P1_NPARAM {int(P)}", f"#define P1_NTAB {int(L)}",
            f"#define P1_NSROW {int(nsrow)}", f"#define P1_NSRC {int(nsrc)}", f"#define OL_F32 {int(f32)}",
            f"#define OL_SREAL {'float' if f32 else 'double'}", f"#define OL_SFFI {'ffi::F32' if f32 else 'ffi::F64'}",
            "namespace ph1 {", b1, "// ---- remap (scalar translation) ----"]
    out += (["namespace rm {", "typedef double real;", remap_c, "}  // namespace rm"] if f32 else [remap_c])
    out += ["}  // namespace ph1"] + [f"#undef {m}" for m in m1]
    out += ["namespace ph2 {", b2, "}  // namespace ph2"] + [f"#undef {m}" for m in m2]
    out += [_ARGS]
    out += [_DRIVER_WARP] if layout == "warp" else [_DRIVER_THREAD32 if f32 else _DRIVER_THREAD, _KERNEL_THREAD]
    out += [_FFI]
    return "\n".join(out)


def _is_warp(h):
    return "rodas5p_warp_kernel" in h.source


def _layout_of(h1, h2):
    w1, w2 = _is_warp(h1), _is_warp(h2)
    if w1 != w2:
        raise ValueError("one launch: both phase builds must have the same layout (both 'warp' or both per-thread)")
    p1, p2 = h1.precision, h2.precision
    if p1 != p2:
        raise ValueError(f"one launch: the phase builds' precisions differ ({p1!r} and {p2!r})")
    if w1:
        if p1 != "float64":
            raise ValueError("one launch: the warp layout needs float64 phase builds")
        return "warp"
    return "thread32" if p1 == "float32" else "thread"


def _check_phases(h1, h2):
    if h1.device != h2.device:
        raise ValueError(f"one launch: phase builds on different devices ({h1.device!r}, {h2.device!r})")
    for nm, h in (("phase-1", h1), ("phase-2", h2)):
        if h.nt or (getattr(h.gen, "dt_mode", "") or ""):
            raise ValueError(f"one launch: the {nm} build must be a forward build (no tangents, record, replay or trace)")
        if not h.has_saves or not h.live:
            raise ValueError(f"one launch: the {nm} build needs sources= and live=True")
        if h.has_stats:
            raise ValueError(f"one launch: the {nm} build carries safeguard statistics (not supported)")
    for what in ("P", "L", "nsrow", "nsrc"):
        if getattr(h1, what) != getattr(h2, what):
            raise ValueError(f"one launch: the phase builds' {what} differ ({getattr(h1, what)} and {getattr(h2, what)})")
    s1, s2 = np.dtype(h1.src_dtype), np.dtype(h2.src_dtype)
    want = np.dtype(np.float32) if h1.precision == "float32" else np.dtype(np.float64)
    if s1 != want or s2 != want:
        raise ValueError(f"one launch: the phases' saves must be {want} (got {s1} and {s2})")


class _Spec(NamedTuple):
    target: str
    layout: str
    device: str
    D1: int
    D2: int
    nsrc: int


_HANDLES = {}
_REGISTERED = set()


def _check_tol2(tol2):
    """tol2 as a python float, finite and positive (it multiplies rtol and atol of phase 2); a ValueError otherwise."""
    t = float(tol2)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError(f"tol2 must be a finite number > 0, got {tol2!r}")
    return t


class OneLaunchHandle:
    """A compiled one-launch kernel (see the module docstring). prepare() lays the inputs out (jnp only, jit-able);
    run() calls the kernel. key is the sha1 prefix of the generated source, source the source itself."""

    def __init__(self, h1, h2, remap_c, layout, source, info, target):
        self.h1, self.h2, self.remap_c, self.layout, self.source = h1, h2, remap_c, layout, source
        self.device = h1.device
        self.D1, self.D2, self.P, self.L = int(h1.D), int(h2.D), int(h1.P), int(h1.L)
        self.nsrow, self.nsrc = int(h1.nsrow), int(h1.nsrc)
        self.key = hashlib.sha1(source.encode()).hexdigest()[:16]
        self.build_info, self.target = info, target
        self.spec = _Spec(target=target, layout=layout, device=self.device, D1=self.D1, D2=self.D2, nsrc=self.nsrc)
        self._prep = {}

    def describe(self) -> dict:
        """What was built: layout, key, the phase builds' keys, the compiler flags."""
        return dict(layout=self.layout, key=self.key, device=self.device, D1=self.D1, D2=self.D2, P=self.P, L=self.L,
                    nsrc=self.nsrc, phase_keys=[self.h1.gen.key, self.h2.gen.key],
                    extra_flags=list(self.build_info.get("extra_flags", ())))

    def prepare(self, y0, params, *, t0, t_switch, t_end, rtol, atol, dt0=None, dt0_2=None, tab=None, group=None,
                save_times=None, srctab=None, live=None, order="k", t_stop2=None) -> dict:
        """The kernel's inputs from arrays in the caller's order: y0[n, D1], params[n, >= P]; t0, t_switch (inf = no
        switch), t_end, rtol, atol, dt0 (phase 1), dt0_2 (phase 2) scalars or (n,); tab[G, L], group[n]; save_times
        (G, NSAVE) or (NSAVE,), srctab (G, NSAVE * NSROW) or (G, NSAVE, NSROW), live[G, NSAVE] (default all live).
        dt0 / dt0_2 default as cuda_rodas5p.prepare_device for each phase's own span (0.1 for the gravitax controller).
        order schedules the trajectories on the card: "k" (default; stable sort on params[:, 0], as cuda_rodas5p),
        None / "cosmo" (the caller's order), or an int array of >= n slots holding trajectory indices or -1 (an idle
        slot). The schedule does not change any trajectory's arithmetic; outputs are always in the caller's order.
        t_stop2 (scalar or (n,); default None = t_end): phase 2 ends at t2 = t_stop2 clamped to [t1, t_end] and owns the
        saves in (t1, t2]; when t2 < t_end the later saves are NaN where live and 0 where dead (a third stage of the
        caller's, e.g. GRAVITAX's radiation-streaming launch, fills them from phase 2's end state yf). The default runs
        phase 2 to t_end exactly as without the argument.
        Called eagerly with concrete arrays, the assembly runs as one cached executable per argument structure."""
        kw = dict(t0=t0, t_switch=t_switch, t_end=t_end, rtol=rtol, atol=atol, dt0=dt0, dt0_2=dt0_2, tab=tab,
                  group=group, save_times=save_times, srctab=srctab, live=live, t_stop2=t_stop2)
        traced_order = not (order is None or isinstance(order, str))
        leaves = [y0, params] + [v for v in kw.values() if v is not None] + ([order] if traced_order else [])
        if any(isinstance(v, jax.core.Tracer) for v in leaves) or not all(C._jittable_leaf(v) for v in leaves):
            return self._prepare_body(y0, params, order=order, **kw)
        present = tuple(k for k, v in kw.items() if v is not None)
        key = (present, None if traced_order else order, traced_order)
        fn = self._prep.get(key)
        if fn is None:
            def one(y0_, params_, args):
                a = dict(args)
                o = a.pop("order") if traced_order else key[1]
                return self._prepare_body(y0_, params_, order=o, **a)
            fn = self._prep[key] = jax.jit(one)
        args = {k: kw[k] for k in present}
        if traced_order:
            args["order"] = order
        return C._place_cpu(self.h1, fn(y0, params, args))

    def _prepare_body(self, y0, params, *, t0, t_switch, t_end, rtol, atol, dt0=None, dt0_2=None, tab=None, group=None,
                      save_times=None, srctab=None, live=None, order="k", t_stop2=None):
        f64 = jnp.float64
        y0 = jnp.asarray(y0, f64)
        if y0.ndim != 2 or y0.shape[1] != self.D1:
            raise ValueError(f"y0 must be (n, D1={self.D1}), got {y0.shape}")
        n = int(y0.shape[0])

        def per(x, dtype=f64):
            return jnp.broadcast_to(jnp.asarray(x, dtype), (n,))
        t0a, tend, tsw = per(t0), per(t_end), per(t_switch)
        t1 = jnp.minimum(tsw, tend)
        dt0a = per(dt0) if dt0 is not None else ((t1 - t0a) / 100.0 if self.h1.controller == "gradsolve" else per(0.1))
        tstop2 = tend if t_stop2 is None else per(t_stop2)
        t2 = jnp.where(tstop2 < tend, jnp.maximum(tstop2, t1), tend)
        dt02a = per(dt0_2) if dt0_2 is not None else ((t2 - t1) / 100.0 if self.h2.controller == "gradsolve" else per(0.1))
        groupa = per(0 if group is None else group, jnp.int32)
        if self.L > 0:
            if tab is None:
                raise ValueError(f"the phases read a table of length {self.L}; pass tab[G, L]")
            taba = jnp.asarray(tab, f64)
            taba = taba[None, :] if taba.ndim == 1 else taba
            if taba.shape[1] != self.L:
                raise ValueError(f"tab has rows of length {taba.shape[1]}, the phases expect {self.L}")
        else:
            taba = jnp.zeros((1, 1), f64)
        pa = jnp.asarray(params, f64)
        pa = pa[None, :] if pa.ndim == 1 else pa
        if self.P > 0:
            if pa.shape[1] < self.P:
                raise ValueError(f"params has {pa.shape[1]} columns, the phases need {self.P}")
            p_soa = jnp.broadcast_to(pa[:, :self.P], (n, self.P)).T
        else:
            p_soa = jnp.zeros((1, n), f64)
        if save_times is None or srctab is None:
            raise ValueError("pass save_times and srctab (the phase builds have saves)")
        st = jnp.asarray(srctab, f64)
        G = int(st.shape[0])
        ts = jnp.asarray(save_times, f64)
        ts = jnp.broadcast_to(ts[None, :], (G, ts.shape[0])) if ts.ndim == 1 else ts
        if ts.ndim != 2 or ts.shape[0] != G:
            raise ValueError(f"save_times must be (NSAVE,) or (G={G}, NSAVE), got {ts.shape}")
        nsave = int(ts.shape[1])
        st = jnp.reshape(st, (G, -1))
        if st.shape[1] != nsave * self.nsrow:
            raise ValueError(f"srctab rows have {st.shape[1]} values, expected NSAVE x NSROW = {nsave} x {self.nsrow}")
        lv = jnp.ones((G, nsave), jnp.int32) if live is None else \
            jnp.broadcast_to(jnp.asarray(live).astype(jnp.int32), (G, nsave))
        if order is None or (isinstance(order, str) and order == "cosmo"):
            tmap = jnp.zeros((0,), jnp.int32)
        elif isinstance(order, str):
            if order != "k":
                raise ValueError(f"order must be 'k', 'cosmo', None or an int schedule, got {order!r}")
            tmap = jnp.argsort(p_soa[0], stable=True).astype(jnp.int32)
        else:
            tmap = jnp.asarray(order, jnp.int32).reshape(-1)
            if tmap.shape[0] < n:
                raise ValueError(f"an explicit order needs >= n = {n} slots, got {tmap.shape[0]}")
        out = dict(y0=y0.T, p=p_soa, t0=t0a, tsw=tsw, tend=tend, dt0=dt0a, dt02=dt02a, tstop2=tstop2, rtol=per(rtol), atol=per(atol),
                   tab=taba, group=groupa, tsave=ts, srctab=st, live=lv, tmap=tmap)
        if self.layout == "thread32":
            out.update(tab32=taba.astype(jnp.float32), tsave32=ts.astype(jnp.float32), srctab32=st.astype(jnp.float32))
        else:
            e = jnp.zeros((0,), jnp.float32)
            out.update(tab32=e, tsave32=e, srctab32=e)
        return out

    def run(self, inputs, *, max_steps=50000, block=None, s_layout="caller", tol2=1.0):
        """The kernel call on prepare()'s inputs. Returns a dict of device arrays: S ((n, NSAVE, NSRC) for
        s_layout="caller", the default, or the SoA [NSAVE * NSRC, n] for "soa"; float32 for float32 phases), yf [D1, n]
        (phase 2's end state in rows 0..D2-1 for a switching trajectory, NaN below; phase 1's otherwise), y20 [D2, n]
        (the in-kernel remap; NaN where phase 2 did not run), and per trajectory n_acc1, n_rej1, status1, n_acc2,
        n_rej2, status2 (module docstring). block: threads per block (default 64 per-thread, 32 = one warp per block
        for the warp layout). tol2 (default 1.0, which changes no bit): phase 2 runs at rtol and atol times tol2, phase 1 at rtol and
        atol (a tighter second phase for the few steps it takes); finite and > 0, a ValueError otherwise. jit-able; called eagerly, one cached executable per
        (max_steps, block, s_layout, tol2)."""
        if s_layout not in ("caller", "soa"):
            raise ValueError(f"s_layout must be 'caller' or 'soa', got {s_layout!r}")
        tol2 = _check_tol2(tol2)
        blk = int(block) if block is not None else (32 if self.layout == "warp" else 64)
        inputs = C._place_cpu(self.h1, inputs)
        if any(isinstance(v, jax.core.Tracer) for v in inputs.values()):
            return _run_body(self.spec, inputs, int(max_steps), blk, s_layout, tol2)
        with C._on(self.device):
            return _run_jit(self.spec, int(max_steps), blk, s_layout, tol2)(inputs)


@functools.lru_cache(maxsize=None)
def _run_jit(spec, max_steps, block, s_layout, tol2=1.0):
    return jax.jit(functools.partial(_run_body, spec, max_steps=max_steps, block=block, s_layout=s_layout, tol2=tol2))


def _run_body(spec, inp, max_steps, block, s_layout, tol2=1.0):
    n = int(inp["t0"].shape[0])
    ns = int(inp["tsave"].shape[1])
    sdt = jnp.float32 if spec.layout == "thread32" else jnp.float64
    sshape = (n, ns, spec.nsrc) if s_layout == "caller" else (ns * spec.nsrc, n)
    sds = jax.ShapeDtypeStruct
    out = (sds(sshape, sdt), sds((spec.D1, n), jnp.float64), sds((spec.D2, n), jnp.float64), sds((6, n), jnp.int32))
    call = jax.ffi.ffi_call(spec.target, out, vmap_method="sequential")
    with C._on(spec.device):
        S, yf, y20, cnt = call(inp["y0"], inp["p"], inp["t0"], inp["tsw"], inp["tend"], inp["dt0"], inp["dt02"], inp["tstop2"],
                               inp["rtol"], inp["atol"], inp["tab"], inp["group"], inp["tsave"], inp["srctab"],
                               inp["live"], inp["tab32"], inp["tsave32"], inp["srctab32"], inp["tmap"],
                               max_steps=np.int64(max_steps), block=np.int64(block),
                               s_caller=np.int64(1 if s_layout == "caller" else 0), tol2=np.float64(tol2))
    return dict(S=S, yf=yf, y20=y20, n_acc1=cnt[0], n_rej1=cnt[1], status1=cnt[2], n_acc2=cnt[3], n_rej2=cnt[4],
                status2=cnt[5])


def build_onelaunch(h1, h2, remap, *, extra_flags=(), fmad=True) -> OneLaunchHandle:
    """One kernel running phase 1 (build h1), remap at t1 and phase 2 (build h2) per trajectory.

    h1 / h2: cuda_rodas5p.build handles (forward, sources=, live=True, same device, P, L, src_row and NSRC; both
    per-thread float64, both per-thread float32, or both layout="warp" float64). remap: a JAX function remap(t, y, p)
    (L == 0) or remap(t, y, p, tab) returning the (D2,) phase-2 start state from the (D1,) phase-1 end state, or its
    C source from remap_source() (a str). extra_flags are appended to the nvcc command (e.g. ("-maxrregcount=168",);
    the default is no register cap; ignored by the CPU build); fmad as in cuda_rodas5p.build. Cached on the generated
    source and the flags."""
    layout = _layout_of(h1, h2)
    _check_phases(h1, h2)
    D1, D2, P, L = int(h1.D), int(h2.D), int(h1.P), int(h1.L)
    remap_c = remap if isinstance(remap, str) else remap_source(remap, D1, D2, P, L)
    src = combined_source(h1.source, h2.source, remap_c, layout, D1, D2, P, L, int(h1.nsrow), int(h1.nsrc))
    dev = h1.device
    flags = tuple(extra_flags) if dev != "cpu" else ()
    fm = bool(fmad) if dev != "cpu" else True
    hkey = (src, dev, flags, fm)
    if hkey in _HANDLES:
        return _HANDLES[hkey]
    key = hashlib.sha1(src.encode()).hexdigest()[:16]
    info = dict(_build.compile_rodas5p(src, f"ol_{key}", dev, extra_flags=flags, fmad=fm))
    info["extra_flags"] = flags
    tkey = hashlib.sha1(info["so"].encode()).hexdigest()[:16]
    plat = "cpu" if dev == "cpu" else "cuda"
    target = f"onelaunch_{tkey}_{plat}"
    lib = ctypes.cdll.LoadLibrary(info["so"])
    if target not in _REGISTERED:
        jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(lib.OneLaunchFwd), platform=_ffi_bridge._PLATFORM[plat],
                                    api_version=1)
        _REGISTERED.add(target)
    h = OneLaunchHandle(h1, h2, remap_c, layout, src, info, target)
    h._lib = lib
    _HANDLES[hkey] = h
    return h



# ---------------------------------------------------------------------------------------------------------------------
# Tangent one launch (opt-in): per-thread TANGENT builds (cuda_rodas5p tangents=NT, float64 primal; the
# tangent precision may differ between the phases: f64, 'mixed', 'float32'). Thread (j, k) integrates trajectory j along
# direction k: phase 1 (primal + tangent k, the build's own solve_one) to t1 = min(t_switch, t_end), the remap and its jvp
# at t1 (traced to C; the jvp includes the t1 term tdot = phase 1's dt1), then phase 2 from t1 to t_end with the
# tangent end-time derivative dt_end (GRAVITAX TwoLaunch: dt1 = 0 on switching nodes, launch 2's dt1 = dt_end). The
# phase-2 save contexts start at the first save after t1 (the two-launch merge rule), S and dS in the caller's layout.
# Phase 1 may start after some saves (a caller with an earlier launch 0, GRAVITAX E2E_MNU_L0): those saves get NaN where
# live, 0 where dead, and phase 1 returns 4, exactly as a launch 1 alone; phase 2 runs after a status 0 or 4 (in phase 1,
# whose save window ends at t1, 4 can only mean saves before t0). TAN_START_AFTER_SAVES = True marks this.
# ---------------------------------------------------------------------------------------------------------------------
TAN_START_AFTER_SAVES = True


def remap_tan_source(remap, D1, D2, P, L):
    """C source of remap_dot(t, tdot, y[D1], ydot, p[P], pdot, tab[L], tabdot, out[D2], outdot[D2]): the remap and its
    directional derivative (scalar translator + _scalar_ad.tangent, time=True). The tab tangent is read interleaved,
    tabdot[i * GS_NT] (the engine's tangent-table layout, pointer already offset by the direction)."""
    from gradsolve.cuda import _scalar_ad
    prog = _scalar_ir.trace_rhs(remap, int(D1), int(P), int(L), n_out=int(D2))
    _scalar_ad.check_custom_rules(prog)
    tans = _scalar_ad.tangent(prog, prog.outputs, time=True)
    src, _ = _scalar_ir.emit_c(prog, "remap_dot", _scalar_ad._TAN_INPUTS_TIME,
                               [("out", list(enumerate(prog.outputs))), ("outdot", [(i, tk[0]) for i, tk in enumerate(tans)])],
                               tab_name="tab", tabdot_macro="OLT_TABDOT")
    return "#define OLT_TABDOT(i) tabdot[(long long)(i) * GS_NT]\n" + src + "#undef OLT_TABDOT\n"


_ARGS_TAN = r'''
// OLT_R: the phases' real type (both phases share it: float64, or float32 builds). The float64 inputs feed the remap and its jvp
// (as the two-launch chain's JAX projection reads the double p / tab / dp / dtab); the phases read tab / tsave / srctab and their
// tangents through the OLT_R copies (*_r: the float64 arrays themselves when OLT_R is double) and the per-trajectory scalars cast
// in-thread (the same round-to-nearest cast as cuda_rodas5p.run's device cast for a float32 build).
struct OLTArgs {
  long long n; int max_steps; int nsave; long long sn, cs;
  const double* y0; const double* p; const double* t0; const double* t1; const double* tend; const double* dt0;
  const double* dt02; const double* rtol; const double* atol; const double* tab; const int* group;
  const double* tsave; const double* srctab; const int* live;
  const double* dy0; const double* dp; const double* dtab; const double* dsrctab; const double* dtsave; const double* dt1;
  const double* dtend;
  const OLT_R* tab_r; const OLT_R* tsave_r; const OLT_R* srctab_r; const OLT_R* dtab_r; const OLT_R* dsrctab_r; const OLT_R* dtsave_r;
  OLT_R* S; OLT_R* dS; double* yf; double* dyf; double* y20; double* dy20; int* cnt; int* tst;
  double tol2;              // phase 2's tolerances are rtol, atol times tol2 (1.0: the same as phase 1's)
};
#ifdef __CUDACC__
  #define OLT_HD __host__ __device__
#else
  #define OLT_HD
#endif
OLT_HD inline int olt_j0(const double* ts, int nsave, double t1) {
  int j0 = 0;
  while (j0 < nsave && ts[j0] <= t1) ++j0;           // phase 1 owns t_save <= t1 (the two-launch merge rule)
  return j0;
}
// Saves q >= from that no phase wrote (phase 1 failed on a switching trajectory): NaN where live, 0 where dead; dS of
// this direction, and S when the thread owns the primal (direction 0).
OLT_HD inline void olt_fill(const OLTArgs& a, long long j, int kdir, int from, const int* lv) {
  for (int q = from; q < a.nsave; ++q)
    for (int c = 0; c < P1_NSRC; ++c) {
      const OLT_R v = lv[q] ? (OLT_R)NAN : (OLT_R)0;
      a.dS[(long long)kdir * a.nsave * P1_NSRC * a.n + ((long long)q * P1_NSRC + c) * a.sn + j * a.cs] = v;
      if (kdir == 0) a.S[((long long)q * P1_NSRC + c) * a.sn + j * a.cs] = v;
    }
}
'''

_DRIVER_TAN = r'''
// Trajectory j, direction kdir (every thread integrates the primal too, as the engine's per-thread tangent kernel).
OLT_HD inline void gs_olt_one(const OLTArgs& a, long long j, int kdir) {
  const long long n = a.n;
  const int nsave = a.nsave;
  typedef OLT_R R;
  R y[P1_DIM], pl[P1_NPARAM + 1], yd[P1_DIM], pdl[P1_NPARAM + 1];
  double pl64[P1_NPARAM + 1], pdl64[P1_NPARAM + 1];
  for (int i = 0; i < P1_DIM; ++i) y[i] = (R)a.y0[(long long)i * n + j];
  for (int c = 0; c < P1_NPARAM; ++c) { pl64[c] = a.p[(long long)c * n + j]; pl[c] = (R)pl64[c]; }
  pl64[P1_NPARAM] = 0.0; pl[P1_NPARAM] = (R)0;
  for (int i = 0; i < P1_DIM; ++i) yd[i] = (R)a.dy0[((long long)kdir * P1_DIM + i) * n + j];
  for (int c = 0; c < P1_NPARAM; ++c) { pdl64[c] = a.dp[((long long)kdir * P1_PW + c) * n + j]; pdl[c] = (R)pdl64[c]; }
  pdl64[P1_NPARAM] = 0.0; pdl[P1_NPARAM] = (R)0;
  const long long g = a.group[j];
  const R* tb = (P1_NTAB > 0) ? a.tab_r + g * (long long)P1_NTAB : a.tab_r;
  const double* tb64 = (P1_NTAB > 0) ? a.tab + g * (long long)P1_NTAB : a.tab;
  const double* ts64 = a.tsave + g * nsave;
  const R* ts = a.tsave_r + g * nsave;
  const R* sr = a.srctab_r + g * nsave * P1_NSROW;
  const int* lv = a.live + g * nsave;
  const double te = a.tend[j], t1 = a.t1[j];
  const int j0 = olt_j0(ts64, nsave, t1);
  const double t1d64 = a.dt1[(long long)kdir * n + j];
  ph1::TanCtx tc1;
  tc1.pd = pdl; tc1.own = (kdir == 0); tc1.t1d = (R)t1d64;
  tc1.tabd = (P1_NTAB > 0) ? a.dtab_r + g * (long long)P1_NTAB * P1_NT + kdir : a.dtab_r;
  tc1.tsd = a.dtsave_r + g * nsave * P1_NT + kdir;
  tc1.srowd = a.dsrctab_r + g * nsave * P1_NSROW * P1_NT + kdir;
  tc1.dS = a.dS + (long long)kdir * nsave * P1_NSRC * n;
  ph1::SaveCtx sv1;
  sv1.ts = ts; sv1.srow = sr; sv1.S = a.S; sv1.sn = a.sn; sv1.col = j * a.cs; sv1.nsave = j0; sv1.live = lv;
  int a1 = 0, r1 = 0, q1 = 0;
  const int s1 = ph1::solve_one(y, pl, tb, (R)a.t0[j], (R)t1, (R)a.dt0[j], (R)a.rtol[j], (R)a.atol[j], a.max_steps, &a1, &r1, &sv1,
                                yd, &tc1, &q1);
  a.tst[(long long)kdir * n + j] = q1;
  if (kdir == 0) { a.cnt[0 * n + j] = a1; a.cnt[1 * n + j] = r1; a.cnt[2 * n + j] = s1; }
  if (t1 < te && (s1 == 0 || s1 == 4)) {   // 4: live saves before t0 (phase 1's window ends at t1): a launch 1's own 4
    // the remap and its jvp in double on the (widened) phase-1 end state, with the double p / tab / dp / dtab, as the chain
    double y64[P1_DIM], yd64[P1_DIM], y2d[P2_DIM], yd2d[P2_DIM];
    for (int i = 0; i < P1_DIM; ++i) { y64[i] = (double)y[i]; yd64[i] = (double)yd[i]; }
    const double* tabd64 = (P1_NTAB > 0) ? a.dtab + g * (long long)P1_NTAB * P1_NT + kdir : a.dtab;
    ph1::rm::remap_dot(t1, t1d64, y64, yd64, pl64, pdl64, tb64, tabd64, y2d, yd2d);
    R y2[P2_DIM], yd2[P2_DIM];
    for (int i = 0; i < P2_DIM; ++i) { y2[i] = (R)y2d[i]; yd2[i] = (R)yd2d[i]; }
    if (kdir == 0) for (int i = 0; i < P2_DIM; ++i) a.y20[(long long)i * n + j] = y2d[i];
    for (int i = 0; i < P2_DIM; ++i) a.dy20[((long long)kdir * P2_DIM + i) * n + j] = yd2d[i];
    ph2::TanCtx tc2;
    tc2.pd = pdl; tc2.own = (kdir == 0); tc2.t1d = (R)a.dtend[(long long)kdir * n + j];
    tc2.tabd = tc1.tabd;
    tc2.tsd = tc1.tsd + (long long)j0 * P1_NT;
    tc2.srowd = tc1.srowd + (long long)j0 * P1_NSROW * P1_NT;
    tc2.dS = tc1.dS + (long long)j0 * P1_NSRC * a.sn;
    ph2::SaveCtx sv2;
    sv2.ts = ts + j0; sv2.srow = sr + (long long)j0 * P1_NSROW; sv2.S = a.S + (long long)j0 * P1_NSRC * a.sn;
    sv2.sn = a.sn; sv2.col = j * a.cs; sv2.nsave = nsave - j0; sv2.live = lv + j0;
    int a2 = 0, r2 = 0, q2 = 0;
    const int s2 = ph2::solve_one(y2, pl, tb, (R)t1, (R)te, (R)a.dt02[j], (R)(a.rtol[j] * a.tol2), (R)(a.atol[j] * a.tol2), a.max_steps, &a2, &r2, &sv2,
                                  yd2, &tc2, &q2);
    a.tst[((long long)P1_NT + kdir) * n + j] = q2;
    if (kdir == 0) {
      a.cnt[3 * n + j] = a2; a.cnt[4 * n + j] = r2; a.cnt[5 * n + j] = s2;
      for (int i = 0; i < P1_DIM; ++i) a.yf[(long long)i * n + j] = i < P2_DIM ? (double)y2[i] : (double)NAN;
    }
    for (int i = 0; i < P1_DIM; ++i) a.dyf[((long long)kdir * P1_DIM + i) * n + j] = i < P2_DIM ? (double)yd2[i] : (double)NAN;
  } else {
    a.tst[((long long)P1_NT + kdir) * n + j] = 0;
    if (kdir == 0) {
      a.cnt[3 * n + j] = 0; a.cnt[4 * n + j] = 0; a.cnt[5 * n + j] = (t1 < te) ? -2 : -1;
      for (int i = 0; i < P2_DIM; ++i) a.y20[(long long)i * n + j] = (double)NAN;
      for (int i = 0; i < P1_DIM; ++i) a.yf[(long long)i * n + j] = (double)y[i];
    }
    for (int i = 0; i < P2_DIM; ++i) a.dy20[((long long)kdir * P2_DIM + i) * n + j] = (double)NAN;
    for (int i = 0; i < P1_DIM; ++i) a.dyf[((long long)kdir * P1_DIM + i) * n + j] = (double)yd[i];
    if (t1 < te) olt_fill(a, j, kdir, j0, lv);
  }
}
#ifdef __CUDACC__
// Thread t: slot w = t / NT (trajectory tmap[w], -1 = idle; no tmap = w), direction t % NT (directions adjacent).
extern "C" __global__ void gs_olt_kernel(OLTArgs a, const int* __restrict__ tmap, long long nslot) {
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nslot * P1_NT) return;
  const int kdir = (int)(t % P1_NT);
  const long long w = t / P1_NT;
  const long long j = tmap ? (long long)tmap[w] : w;
  if (j < 0) return;
  gs_olt_one(a, j, kdir);
}
#ifdef GRADSOLVE_FFI
static const char* olt_launch(cudaStream_t stream, const OLTArgs& a, const int* tmap, long long nslot, long long block) {
  const int bs = block > 0 ? (int)block : 64;
  const long long nthr = nslot * P1_NT;
  if (nthr > 0) gs_olt_kernel<<<(unsigned)((nthr + bs - 1) / bs), bs, 0, stream>>>(a, tmap, nslot);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}
#endif
#else
static void olt_host_loop(const OLTArgs& a) {
  for (long long j = 0; j < a.n; ++j)
    for (int k = 0; k < P1_NT; ++k) gs_olt_one(a, j, k);
}
#endif
'''

_DRIVER_TAN_WARP = r'''
#ifdef __CUDA_ARCH__
  #define OLTW_LANE ((int)(threadIdx.x & 31u))
  #define OLTW_NL 32
  #define OLTW_SYNC __syncwarp();
#else
  #define OLTW_LANE 0
  #define OLTW_NL 1
  #define OLTW_SYNC
#endif
// Warp layout: one warp per trajectory carries the primal once and all NT directions (each phase's own warp tangent core,
// gswt_solve_core: state and tangents in shared memory, lanes over components). The per-direction context of a phase (pd,
// tabd, t1d, tsd, srowd, dS) as the engine's warp kernel sets it, for phase 2 from its first save j0 on.
template <class WS>
OLT_HD inline void oltw_ctx(WS* s, const OLTArgs& a, long long j, long long g, const double* t1d, long long j0) {
  const long long n = a.n;
  const int nsave = a.nsave;
  for (int q = OLTW_LANE; q < P1_NT * (P1_NPARAM + 1); q += OLTW_NL) {
    const int k = q / (P1_NPARAM + 1), c = q - k * (P1_NPARAM + 1);
    s->pd[k][c] = c < P1_NPARAM ? a.dp[((long long)k * P1_PW + c) * n + j] : 0.0;
  }
  for (int k = OLTW_LANE; k < P1_NT; k += OLTW_NL) {
    s->tabd[k] = (P1_NTAB > 0) ? a.dtab + g * (long long)P1_NTAB * P1_NT + k : a.dtab;
    s->t1d[k] = t1d[(long long)k * n + j];
    s->tsd[k] = a.dtsave + g * nsave * P1_NT + k + j0 * P1_NT;
    s->srowd[k] = a.dsrctab + g * nsave * P1_NSROW * P1_NT + k + j0 * P1_NSROW * P1_NT;
    s->dS[k] = a.dS + (long long)k * nsave * P1_NSRC * n + j0 * P1_NSRC * a.sn;
  }
  OLTW_SYNC
}
// Trajectory j, every direction: phase 1 to t1 (its own saves t_save <= t1), the remap and its jvp at t1 (lane k: direction
// k, from phase 1's end state in yf / dyf; direction 0 also writes y20), phase 2 from t1 to t_end in phase 2's shared region
// (phase 1's stride), phase 2's end tangent from its shared state into dyf rows 0..D2-1 (NaN below), as gs_olt_one lays out.
OLT_HD inline void gs_oltw_one(const OLTArgs& a, long long j, ph1::WarpShared* h1, ph2::WarpShared* h2) {
  const long long n = a.n;
  const int nsave = a.nsave;
  double pl[P1_NPARAM + 1];
  for (int c = 0; c < P1_NPARAM; ++c) pl[c] = a.p[(long long)c * n + j];
  pl[P1_NPARAM] = 0.0;
  const long long g = a.group[j];
  const double* tb = (P1_NTAB > 0) ? a.tab + g * (long long)P1_NTAB : a.tab;
  const double* ts = a.tsave + g * nsave;
  const double* sr = a.srctab + g * nsave * P1_NSROW;
  const int* lv = a.live + g * nsave;
  const double te = a.tend[j], t1 = a.t1[j];
  const int j0 = olt_j0(ts, nsave, t1);
  ph1::WarpShared* s1 = ph1::gsw_sh(h1);
  oltw_ctx(s1, a, j, g, a.dt1, 0);
  ph1::SaveCtx sv1;
  sv1.ts = ts; sv1.srow = sr; sv1.S = a.S; sv1.sn = a.sn; sv1.col = j * a.cs; sv1.nsave = j0; sv1.live = lv;
  int a1 = 0, r1 = 0, q1[P1_NT];
  const int st1 = ph1::gswt_solve_core(s1, a.y0 + j, n, a.yf + j, n, pl, tb, a.t0[j], t1, a.dt0[j], a.rtol[j], a.atol[j],
                                       a.max_steps, &a1, &r1, &sv1, a.dy0 + j, a.dyf + j, n, q1);
  if (OLTW_LANE == 0) {
    for (int k = 0; k < P1_NT; ++k) a.tst[(long long)k * n + j] = q1[k];
    a.cnt[0 * n + j] = a1; a.cnt[1 * n + j] = r1; a.cnt[2 * n + j] = st1;
  }
  if (t1 < te && (st1 == 0 || st1 == 4)) {   // 4: live saves before t0 (phase 1's window ends at t1), as the per-thread driver
    for (int k = OLTW_LANE; k < P1_NT; k += OLTW_NL) {
      double y64[P1_DIM], yd64[P1_DIM], pdl64[P1_NPARAM + 1], y2d[P2_DIM], yd2d[P2_DIM];
      for (int i = 0; i < P1_DIM; ++i) { y64[i] = a.yf[(long long)i * n + j]; yd64[i] = a.dyf[((long long)k * P1_DIM + i) * n + j]; }
      for (int c = 0; c < P1_NPARAM; ++c) pdl64[c] = a.dp[((long long)k * P1_PW + c) * n + j];
      pdl64[P1_NPARAM] = 0.0;
      const double* tabd64 = (P1_NTAB > 0) ? a.dtab + g * (long long)P1_NTAB * P1_NT + k : a.dtab;
      ph1::rm::remap_dot(t1, a.dt1[(long long)k * n + j], y64, yd64, pl, pdl64, tb, tabd64, y2d, yd2d);
      if (k == 0) for (int i = 0; i < P2_DIM; ++i) a.y20[(long long)i * n + j] = y2d[i];
      for (int i = 0; i < P2_DIM; ++i) a.dy20[((long long)k * P2_DIM + i) * n + j] = yd2d[i];
    }
    OLTW_SYNC
    ph2::WarpShared* s2 = ph2::gsw_sh(h2);
    oltw_ctx(s2, a, j, g, a.dtend, j0);
    ph2::SaveCtx sv2;
    sv2.ts = ts + j0; sv2.srow = sr + (long long)j0 * P1_NSROW; sv2.S = a.S + (long long)j0 * P1_NSRC * a.sn;
    sv2.sn = a.sn; sv2.col = j * a.cs; sv2.nsave = nsave - j0; sv2.live = lv + j0;
    int a2 = 0, r2 = 0, q2[P1_NT];
    // the core's ydout (D2 rows per direction) lands in dyf with phase 2's stride; the rows are rewritten below from s2->yd
    const int st2 = ph2::gswt_solve_core(s2, a.y20 + j, n, a.yf + j, n, pl, tb, t1, te, a.dt02[j], a.rtol[j] * a.tol2,
                                         a.atol[j] * a.tol2, a.max_steps, &a2, &r2, &sv2, a.dy20 + j, a.dyf + j, n, q2);
    if (OLTW_LANE == 0) {
      for (int k = 0; k < P1_NT; ++k) a.tst[((long long)P1_NT + k) * n + j] = q2[k];
      a.cnt[3 * n + j] = a2; a.cnt[4 * n + j] = r2; a.cnt[5 * n + j] = st2;
    }
    for (int q = OLTW_LANE; q < P1_NT * P1_DIM; q += OLTW_NL) {
      const int k = q / P1_DIM, i = q - k * P1_DIM;
      a.dyf[((long long)k * P1_DIM + i) * n + j] = i < P2_DIM ? (double)s2->yd[k][i] : (double)NAN;
    }
    for (int i = P2_DIM + OLTW_LANE; i < P1_DIM; i += OLTW_NL) a.yf[(long long)i * n + j] = (double)NAN;
    OLTW_SYNC
  } else {
    if (OLTW_LANE == 0) {
      for (int k = 0; k < P1_NT; ++k) a.tst[((long long)P1_NT + k) * n + j] = 0;
      a.cnt[3 * n + j] = 0; a.cnt[4 * n + j] = 0; a.cnt[5 * n + j] = (t1 < te) ? -2 : -1;
    }
    for (int i = OLTW_LANE; i < P2_DIM; i += OLTW_NL) a.y20[(long long)i * n + j] = (double)NAN;
    for (int q = OLTW_LANE; q < P1_NT * P2_DIM; q += OLTW_NL) a.dy20[(long long)q * n + j] = (double)NAN;
    if (t1 < te) for (int k = OLTW_LANE; k < P1_NT; k += OLTW_NL) olt_fill(a, j, k, j0, lv);
    OLTW_SYNC
  }
}
#ifdef __CUDACC__
// Warp w of the grid takes slot w: trajectory tmap[w] (-1 = idle), or w with no tmap; gsw_sh() derives each phase's region.
extern "C" __global__ void gs_oltw_kernel(OLTArgs a, const int* __restrict__ tmap, long long nslot) {
  const long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (w >= nslot) return;                       // the whole warp leaves together
  const long long j = tmap ? (long long)tmap[w] : w;
  if (j < 0) return;
  gs_oltw_one(a, j, nullptr, nullptr);
}
#ifdef GRADSOLVE_FFI
// Block = whole warps (32..1024), one phase-1 WarpShared per warp in dynamic shared memory, opted in above 48 KB on every launch.
static char oltw_why_buf[480];
static const char* olt_launch(cudaStream_t stream, const OLTArgs& a, const int* tmap, long long nslot, long long block) {
  int b = ((block > 0 ? (int)block : 32) / 32) * 32;
  if (b < 32) b = 32;
  if (b > 1024) b = 1024;
  const int wpb = b / 32;
  const size_t smem = (size_t)wpb * sizeof(ph1::WarpShared);
  if (smem > (size_t)48 * 1024) {
    cudaError_t e = cudaFuncSetAttribute(gs_oltw_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) {
      (void)cudaGetLastError();
      snprintf(oltw_why_buf, sizeof(oltw_why_buf), "shared-memory opt-in of %zu bytes (%d warps x %zu) for block %d: %s",
               smem, wpb, sizeof(ph1::WarpShared), b, cudaGetErrorString(e));
      return oltw_why_buf;
    }
  }
  if (nslot > 0) gs_oltw_kernel<<<(unsigned)((nslot + wpb - 1) / wpb), b, smem, stream>>>(a, tmap, nslot);
  cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) return nullptr;
  snprintf(oltw_why_buf, sizeof(oltw_why_buf), "%s (block %d, dynamic shared memory %zu bytes)", cudaGetErrorString(e), b, smem);
  return oltw_why_buf;
}
#endif
#else
static void olt_host_loop(const OLTArgs& a) {
  static thread_local ph1::WarpShared sh1;     // host emulation: the lanes run one after another inside each phase
  static thread_local ph2::WarpShared sh2;
  for (long long j = 0; j < a.n; ++j) gs_oltw_one(a, j, &sh1, &sh2);
}
#endif
'''

_FFI_TAN = r'''
#ifdef GRADSOLVE_FFI
typedef ffi::Buffer<ffi::F64> OTB;
typedef ffi::Buffer<OLT_RFFI> OTBR;
typedef ffi::Buffer<ffi::S32> OTI;
typedef ffi::ResultBuffer<ffi::F64> OTR;
typedef ffi::ResultBuffer<OLT_RFFI> OTRR;
typedef ffi::ResultBuffer<ffi::S32> OTRI;
#define OLT_PARAMS OTB y0, OTB p, OTB t0, OTB t1, OTB tend, OTB dt0, OTB dt02, OTB rtol, OTB atol, OTB tab, OTI group, OTB tsave, \
    OTB srctab, OTI live, OTB dy0, OTB dp, OTB dtab, OTB dsrctab, OTB dtsave, OTB dt1, OTB dtend, OTI tmap, OTBR tab_r, OTBR tsave_r, \
    OTBR srctab_r, OTBR dtab_r, OTBR dsrctab_r, OTBR dtsave_r, OTRR S, OTRR dS, OTR yf, OTR dyf, OTR y20, OTR dy20, OTRI cnt, OTRI tst, \
    int64_t max_steps, int64_t block, double tol2
static const char* olt_args(OLTArgs* a, OTB& y0, OTB& p, OTB& t0, OTB& t1, OTB& tend, OTB& dt0, OTB& dt02, OTB& rtol, OTB& atol,
                            OTB& tab, OTI& group, OTB& tsave, OTB& srctab, OTI& live, OTB& dy0, OTB& dp, OTB& dtab, OTB& dsrctab,
                            OTB& dtsave, OTB& dt1, OTB& dtend, OTBR& tab_r, OTBR& tsave_r, OTBR& srctab_r, OTBR& dtab_r,
                            OTBR& dsrctab_r, OTBR& dtsave_r, OTRR& S, OTRR& dS, OTR& yf, OTR& dyf, OTR& y20, OTR& dy20, OTRI& cnt,
                            OTRI& tst, int64_t max_steps, double tol2) {
  const long long n = (long long)t0.element_count();
  const long long ns = (long long)tsave.dimensions().back();
  if (y0.element_count() != (size_t)(P1_DIM * n)) return "y0 must be [D1, n]";
  if (t1.element_count() != (size_t)n || tend.element_count() != (size_t)n || dt0.element_count() != (size_t)n ||
      dt02.element_count() != (size_t)n || rtol.element_count() != (size_t)n || atol.element_count() != (size_t)n ||
      group.element_count() != (size_t)n) return "per-trajectory inputs must have n entries";
  if (dy0.element_count() != (size_t)(P1_NT * P1_DIM * n)) return "dy0 must be [NT, D1, n]";
  if (dp.element_count() != (size_t)(P1_NT * P1_PW * n)) return "dp must be [NT, PW, n]";
  if (dt1.element_count() != (size_t)(P1_NT * n) || dtend.element_count() != (size_t)(P1_NT * n)) return "dt1 / dtend must be [NT, n]";
  if (srctab.element_count() != tsave.element_count() * P1_NSROW) return "srctab must be [G, NSAVE * NSROW]";
  if (live.element_count() != tsave.element_count()) return "live must be [G, NSAVE]";
  if (dtsave.element_count() != tsave.element_count() * P1_NT) return "dtsave must be [G, NSAVE, NT]";
  if (dsrctab.element_count() != srctab.element_count() * P1_NT) return "dsrctab must be [G, NSAVE * NSROW, NT]";
  if (S->element_count() != (size_t)(ns * P1_NSRC * n) || dS->element_count() != (size_t)(P1_NT * ns * P1_NSRC * n))
    return "S / dS shapes";
  if (yf->element_count() != (size_t)(P1_DIM * n) || dyf->element_count() != (size_t)(P1_NT * P1_DIM * n) ||
      y20->element_count() != (size_t)(P2_DIM * n) || dy20->element_count() != (size_t)(P1_NT * P2_DIM * n)) return "yf / dyf / y20 / dy20 shapes";
  if (cnt->element_count() != (size_t)(6 * n) || tst->element_count() != (size_t)(2 * P1_NT * n)) return "cnt / tst shapes";
  a->n = n; a->max_steps = (int)max_steps; a->nsave = (int)ns; a->sn = 1; a->cs = ns * P1_NSRC; a->tol2 = tol2;
  a->y0 = y0.typed_data(); a->p = p.typed_data(); a->t0 = t0.typed_data(); a->t1 = t1.typed_data(); a->tend = tend.typed_data();
  a->dt0 = dt0.typed_data(); a->dt02 = dt02.typed_data(); a->rtol = rtol.typed_data(); a->atol = atol.typed_data();
  a->tab = tab.typed_data(); a->group = group.typed_data(); a->tsave = tsave.typed_data(); a->srctab = srctab.typed_data();
  a->live = live.typed_data(); a->dy0 = dy0.typed_data(); a->dp = dp.typed_data(); a->dtab = dtab.typed_data();
  a->dsrctab = dsrctab.typed_data(); a->dtsave = dtsave.typed_data(); a->dt1 = dt1.typed_data(); a->dtend = dtend.typed_data();
#if OLT_F32
  if (tab_r.element_count() != tab.element_count() || tsave_r.element_count() != tsave.element_count() ||
      srctab_r.element_count() != srctab.element_count() || dtab_r.element_count() != dtab.element_count() ||
      dsrctab_r.element_count() != dsrctab.element_count() || dtsave_r.element_count() != dtsave.element_count())
    return "the float32 copies must match tab / tsave / srctab / dtab / dsrctab / dtsave";
  a->tab_r = tab_r.typed_data(); a->tsave_r = tsave_r.typed_data(); a->srctab_r = srctab_r.typed_data();
  a->dtab_r = dtab_r.typed_data(); a->dsrctab_r = dsrctab_r.typed_data(); a->dtsave_r = dtsave_r.typed_data();
#else
  (void)tab_r; (void)tsave_r; (void)srctab_r; (void)dtab_r; (void)dsrctab_r; (void)dtsave_r;
  a->tab_r = a->tab; a->tsave_r = a->tsave; a->srctab_r = a->srctab; a->dtab_r = a->dtab; a->dsrctab_r = a->dsrctab; a->dtsave_r = a->dtsave;
#endif
  a->S = S->typed_data(); a->dS = dS->typed_data(); a->yf = yf->typed_data(); a->dyf = dyf->typed_data();
  a->y20 = y20->typed_data(); a->dy20 = dy20->typed_data(); a->cnt = cnt->typed_data(); a->tst = tst->typed_data();
  return nullptr;
}
#define OLT_BIND .Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>() \
    .Arg<OTI>().Arg<OTB>().Arg<OTB>().Arg<OTI>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>() \
    .Arg<OTI>().Arg<OTBR>().Arg<OTBR>().Arg<OTBR>().Arg<OTBR>().Arg<OTBR>().Arg<OTBR>() \
    .Ret<OTBR>().Ret<OTBR>().Ret<OTB>().Ret<OTB>().Ret<OTB>().Ret<OTB>().Ret<OTI>().Ret<OTI>() \
    .Attr<int64_t>("max_steps").Attr<int64_t>("block").Attr<double>("tol2")
#define OLT_CALL olt_args(&a, y0, p, t0, t1, tend, dt0, dt02, rtol, atol, tab, group, tsave, srctab, live, dy0, dp, dtab, dsrctab, \
    dtsave, dt1, dtend, tab_r, tsave_r, srctab_r, dtab_r, dsrctab_r, dtsave_r, S, dS, yf, dyf, y20, dy20, cnt, tst, max_steps, tol2)
#ifdef __CUDACC__
static ffi::Error OneLaunchTanImpl(cudaStream_t stream, OLT_PARAMS) {
  OLTArgs a;
  const char* why = OLT_CALL;
  if (why) return ffi::Error::InvalidArgument(std::string("OneLaunchTan: ") + why);
  const long long m = (long long)tmap.element_count();
  if (m != 0 && m < a.n) return ffi::Error::InvalidArgument("OneLaunchTan: tmap must be empty or have >= n entries");
  why = olt_launch(stream, a, m ? tmap.typed_data() : nullptr, m ? m : a.n, block);
  if (why) return ffi::Error::Internal(std::string("OneLaunchTan CUDA: ") + why);
  return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(OneLaunchTan, OneLaunchTanImpl, ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>() OLT_BIND);
#else
static ffi::Error OneLaunchTanImpl(OLT_PARAMS) {
  OLTArgs a;
  const char* why = OLT_CALL;
  if (why) return ffi::Error::InvalidArgument(std::string("OneLaunchTan: ") + why);
  (void)tmap; (void)block;            // the host loop's order does not change any trajectory's arithmetic
  olt_host_loop(a);
  return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(OneLaunchTan, OneLaunchTanImpl, ffi::Ffi::Bind() OLT_BIND);
#endif
#endif  // GRADSOLVE_FFI
'''


def combined_source_tan(src1, src2, remap_c, D1, D2, P, L, nsrow, nsrc, nt, f32=False, layout="thread"):
    """The tangent one-launch C++ source: phase bodies (per-thread tangent builds, or with layout="warp" warp tangent builds,
    phase 2's shared region at phase 1's stride) in namespaces ph1 / ph2, remap_dot in ph1::rm (always double: typedef double
    real there), the driver and the FFI handler OneLaunchTan. f32: both phases are float32 builds (OLT_R = float; per-thread only)."""
    warp = layout == "warp"
    if warp:
        assert not f32, "the warp tangent one launch needs float64 phase builds"
        b1, m1 = _trim_warp(src1, "phase-1", False)
        b2, m2 = _trim_warp(src2, "phase-2", True)
    else:
        b1, m1 = _trim_thread(src1, "phase-1")
        b2, m2 = _trim_thread(src2, "phase-2")
    out = [f"// gradsolve tangent one launch ({'warp' if warp else 'per-thread'}): generated, do not edit", _HEAD]
    out += [f"#define P1_DIM {int(D1)}", f"#define P2_DIM {int(D2)}", f"#define P1_NPARAM {int(P)}", f"#define P1_PW {max(int(P), 1)}",
            f"#define P1_NTAB {int(L)}", f"#define P1_NSROW {int(nsrow)}", f"#define P1_NSRC {int(nsrc)}", f"#define P1_NT {int(nt)}",
            f"#define OLT_R {'float' if f32 else 'double'}", f"#define OLT_F32 {int(bool(f32))}",
            f"#define OLT_RFFI {'ffi::F32' if f32 else 'ffi::F64'}"]
    if warp:
        out += ["#ifdef __CUDACC__", "extern __shared__ double gsw_smem[];   // both phases' WarpShared regions", "#endif"]
    out += ["namespace ph1 {", b1, "// ---- remap and its jvp (scalar translation, double) ----",
            "namespace rm {", "typedef double real;", remap_c, "}  // namespace rm", "}  // namespace ph1"]
    out += [f"#undef {m}" for m in m1]
    out += ["namespace ph2 {", b2, "}  // namespace ph2"] + [f"#undef {m}" for m in m2]
    out += [_ARGS_TAN, _DRIVER_TAN_WARP if warp else _DRIVER_TAN, _FFI_TAN]
    return "\n".join(out)


def _check_phases_tan(h1, h2, same=("P", "L", "nsrow", "nsrc", "nt"), names=("phase-1", "phase-2")):
    if h1.device != h2.device:
        raise ValueError(f"tangent one launch: phase builds on different devices ({h1.device!r}, {h2.device!r})")
    if _is_warp(h1) != _is_warp(h2):
        raise ValueError("tangent one launch: both phase builds must have the same layout (both 'warp' or both per-thread)")
    for nm, h in zip(names, (h1, h2)):
        if _is_warp(h) and h.precision != "float64":
            raise ValueError(f"tangent one launch: the warp layout needs float64 phase builds ({nm} is {h.precision!r})")
        if not h.nt:
            raise ValueError(f"tangent one launch: the {nm} build must be a tangent build (tangents=NT)")
        if (getattr(h.gen, "dt_mode", "") or "") or getattr(h.gen, "shared_primal", False) or getattr(h.gen, "tan_late", False):
            raise ValueError(f"tangent one launch: the {nm} build must not be record / replay / trace, shared_primal or tan_late")
        if "#define GS_NT_SHARED 1" in h.source and not _is_warp(h):     # a warp tangent build carries every direction per warp
            raise ValueError(f"tangent one launch: the {nm} build is shared_primal (not supported)")
        if not h.has_saves or not h.live:
            raise ValueError(f"tangent one launch: the {nm} build needs sources= and live=True")
        if h.has_stats:
            raise ValueError(f"tangent one launch: the {nm} build carries safeguard statistics (not supported)")
        want = np.dtype(np.float32) if h.precision == "float32" else np.dtype(np.float64)
        if h.precision not in ("float64", "float32") or np.dtype(h.src_dtype) != want:
            raise ValueError(f"tangent one launch: the {nm} build needs a float64 or float32 primal with saves of that type")
    if h1.precision != h2.precision:
        raise ValueError(f"tangent one launch: the phases' primal precisions differ ({h1.precision!r}, {h2.precision!r}); "
                         "both float64 or both float32")
    for what in same:
        if getattr(h1, what) != getattr(h2, what):
            raise ValueError(f"tangent one launch: the phase builds' {what} differ ({getattr(h1, what)} and {getattr(h2, what)})")


class _TanSpec(NamedTuple):
    target: str
    device: str
    D1: int
    D2: int
    nsrc: int
    nt: int
    f32: bool = False


class OneLaunchTanHandle:
    """A compiled tangent one-launch kernel (build_onelaunch_tan). prepare() lays the inputs out (jnp; phase 1's through
    cuda_rodas5p.prepare_device in the caller's order), run() calls the kernel."""

    def __init__(self, h1, h2, remap_c, source, info, target):
        self.h1, self.h2, self.remap_c, self.source = h1, h2, remap_c, source
        self.device = h1.device
        self.D1, self.D2, self.P, self.L, self.nt = int(h1.D), int(h2.D), int(h1.P), int(h1.L), int(h1.nt)
        self.nsrow, self.nsrc = int(h1.nsrow), int(h1.nsrc)
        self.key = hashlib.sha1(source.encode()).hexdigest()[:16]
        self.build_info, self.target = info, target
        self.f32 = h1.precision == "float32"
        self.layout = "warp" if _is_warp(h1) else "thread"
        self.spec = _TanSpec(target=target, device=self.device, D1=self.D1, D2=self.D2, nsrc=self.nsrc, nt=self.nt, f32=self.f32)

    def describe(self) -> dict:
        return dict(layout="warp_tan" if self.layout == "warp" else "thread_tan", key=self.key, device=self.device, D1=self.D1, D2=self.D2, P=self.P, L=self.L, nt=self.nt,
                    nsrc=self.nsrc, phase_keys=[self.h1.gen.key, self.h2.gen.key], extra_flags=list(self.build_info.get("extra_flags", ())))

    def prepare(self, y0, params, *, t0, t_switch, t_end, rtol, atol, dt0=None, dt0_2=None, tab=None, group=None, save_times=None,
                srctab=None, live=None, dy0=None, dparams=None, dtab=None, dsrctab=None, dsave_times=None, dt1=None, dt_end=None,
                order="k") -> dict:
        """Inputs in the caller's order: phase 1's exactly as cuda_rodas5p.prepare_device(h1, ..., t1 = min(t_switch, t_end),
        order=None) lays them out (tangents dy0[NT, n, D1], dparams[NT, n, P], dtab[NT, G, L], dsrctab, dsave_times, dt1
        [NT, n]), plus tend[n], dt02[n] (phase 2's first step: dt0_2, else prepare_device's default for h2 on [t1, t_end]),
        dtend[NT, n] (phase 2's end-time tangent dt_end; zeros by default) and the schedule tmap (order "k": stable sort
        on params[:, 0]; None / "cosmo": the caller's order; or an int array of >= n slots). jit-able."""
        f64 = jnp.float64
        y0 = jnp.asarray(y0, f64)
        n = int(y0.shape[0])

        def per(x, dtype=f64):
            return jnp.broadcast_to(jnp.asarray(x, dtype), (n,))
        tend = per(t_end)
        t1 = jnp.minimum(per(t_switch), tend)
        inp = C.prepare_device(self.h1, y0, params, t0=t0, t1=t1, rtol=rtol, atol=atol, dt0=dt0, tab=tab, group=group,
                               save_times=save_times, srctab=srctab, live=live, order=None, dy0=dy0, dparams=dparams, dtab=dtab,
                               dsrctab=dsrctab, dsave_times=dsave_times, dt1=dt1)
        dt02 = per(dt0_2) if dt0_2 is not None else ((tend - t1) / 100.0 if self.h2.controller == "gradsolve" else per(0.1))
        dtend = jnp.zeros((self.nt, n), f64) if dt_end is None else jnp.broadcast_to(jnp.asarray(dt_end, f64), (self.nt, n))
        if order is None or (isinstance(order, str) and order == "cosmo"):
            tmap = jnp.zeros((0,), jnp.int32)
        elif isinstance(order, str):
            if order != "k":
                raise ValueError(f"order must be 'k', 'cosmo', None or an int schedule, got {order!r}")
            tmap = jnp.argsort(inp["p"][0], stable=True).astype(jnp.int32)
        else:
            tmap = jnp.asarray(order, jnp.int32).reshape(-1)
        if self.f32:          # the phases' float32 copies (the device cast cuda_rodas5p.run applies for a float32 build)
            rr = {k + "_r": inp[k].astype(jnp.float32) for k in ("tab", "tsave", "srctab", "dtab", "dsrctab", "dtsave")}
        else:
            rr = {k + "_r": jnp.zeros((0,), f64) for k in ("tab", "tsave", "srctab", "dtab", "dsrctab", "dtsave")}
        return dict(inp, tend=tend, dt02=dt02, dtend=dtend, tmap=tmap, **rr)

    def run(self, inputs, *, max_steps=50000, block=None, tol2=1.0):
        """The kernel on prepare()'s inputs. Returns device arrays in the caller's order: S (n, NSAVE, NSRC), dS (NT, n,
        NSAVE, NSRC), yf [D1, n] (phase 2's end state in rows 0..D2-1 for a switching trajectory, NaN below; phase 1's
        otherwise), dyf (NT, n, D1) (likewise), y20 [D2, n] and dy20 (NT, n, D2) (the in-kernel remap and its jvp; NaN where
        phase 2 did not run), n_acc1, n_rej1, status1, n_acc2, n_rej2, status2 [n] (status2 -1: no switch, -2: phase 1
        failed), tstatus1, tstatus2 (NT, n). status1 4: live saves before t0 (NaN in S and dS, as a launch 1 writes them);
        phase 2 runs (TAN_START_AFTER_SAVES). block: threads per block (default 64). tol2 (default 1.0, which changes no bit): phase 2
        runs at rtol and atol times tol2 (finite, > 0; a ValueError otherwise). Warp layout: block = whole warps, one
        trajectory per warp (default 32). jit-able."""
        tol2 = _check_tol2(tol2)
        blk = int(block) if block is not None else (32 if self.layout == "warp" else 64)
        inputs = C._place_cpu(self.h1, inputs)
        if any(isinstance(v, jax.core.Tracer) for v in inputs.values()):
            return _run_body_tan(self.spec, inputs, int(max_steps), blk, tol2)
        with C._on(self.device):
            return _run_jit_tan(self.spec, int(max_steps), blk, tol2)(inputs)


@functools.lru_cache(maxsize=None)
def _run_jit_tan(spec, max_steps, block, tol2=1.0):
    return jax.jit(functools.partial(_run_body_tan, spec, max_steps=max_steps, block=block, tol2=tol2))


def _run_body_tan(spec, inp, max_steps, block, tol2=1.0):
    n = int(inp["t0"].shape[0])
    ns = int(inp["tsave"].shape[1])
    NT = spec.nt
    sds = jax.ShapeDtypeStruct
    f64, i32 = jnp.float64, jnp.int32
    rdt = jnp.float32 if spec.f32 else f64
    out = (sds((n, ns, spec.nsrc), rdt), sds((NT, n, ns, spec.nsrc), rdt), sds((spec.D1, n), f64), sds((NT, spec.D1, n), f64),
           sds((spec.D2, n), f64), sds((NT, spec.D2, n), f64), sds((6, n), i32), sds((2 * NT, n), i32))
    call = jax.ffi.ffi_call(spec.target, out, vmap_method="sequential")
    with C._on(spec.device):
        S, dS, yf, dyf, y20, dy20, cnt, tst = call(
            inp["y0"], inp["p"], inp["t0"], inp["t1"], inp["tend"], inp["dt0"], inp["dt02"], inp["rtol"], inp["atol"], inp["tab"],
            inp["group"], inp["tsave"], inp["srctab"], inp["live"], inp["dy0"], inp["dp"], inp["dtab"], inp["dsrctab"], inp["dtsave"],
            inp["dt1"], inp["dtend"], inp["tmap"], inp["tab_r"], inp["tsave_r"], inp["srctab_r"], inp["dtab_r"], inp["dsrctab_r"],
            inp["dtsave_r"], max_steps=np.int64(max_steps), block=np.int64(block), tol2=np.float64(tol2))
    return dict(S=S, dS=dS, yf=yf, dyf=jnp.transpose(dyf, (0, 2, 1)), y20=y20, dy20=jnp.transpose(dy20, (0, 2, 1)),
                n_acc1=cnt[0], n_rej1=cnt[1], status1=cnt[2], n_acc2=cnt[3], n_rej2=cnt[4], status2=cnt[5],
                tstatus1=tst[:NT], tstatus2=tst[NT:])


def build_onelaunch_tan(h1, h2, remap, *, extra_flags=(), fmad=True) -> OneLaunchTanHandle:
    """One kernel running, per (trajectory, direction), phase 1 (tangent build h1), the remap and its jvp at t1 and phase 2
    (tangent build h2). h1 / h2: per-thread cuda_rodas5p tangent builds (same NT, P, L, src_row, NSRC, device; float64
    primal and saves; sources= and live=True; tan_precision, fuse_start, tan_check, lu_reciprocal may differ; not
    shared_primal, tan_late, record / replay / trace). remap: a JAX function remap(t, y, p[, tab]) -> (D2,), or the C source
    from remap_tan_source(). extra_flags: appended to nvcc (e.g. ("-maxrregcount=200",)); ignored by the CPU build."""
    _check_phases_tan(h1, h2)
    D1, D2, P, L = int(h1.D), int(h2.D), int(h1.P), int(h1.L)
    remap_c = remap if isinstance(remap, str) else remap_tan_source(remap, D1, D2, P, L)
    src = combined_source_tan(h1.source, h2.source, remap_c, D1, D2, P, L, int(h1.nsrow), int(h1.nsrc), int(h1.nt),
                              f32=h1.precision == "float32", layout="warp" if _is_warp(h1) else "thread")
    dev = h1.device
    flags = tuple(extra_flags) if dev != "cpu" else ()
    fm = bool(fmad) if dev != "cpu" else True
    hkey = ("tan", src, dev, flags, fm)
    if hkey in _HANDLES:
        return _HANDLES[hkey]
    key = hashlib.sha1(src.encode()).hexdigest()[:16]
    info = dict(_build.compile_rodas5p(src, f"olt_{key}", dev, extra_flags=flags, fmad=fm))
    info["extra_flags"] = flags
    tkey = hashlib.sha1((info["so"] + "|tan").encode()).hexdigest()[:16]
    plat = "cpu" if dev == "cpu" else "cuda"
    target = f"onelaunch_tan_{tkey}_{plat}"
    lib = ctypes.cdll.LoadLibrary(info["so"])
    if target not in _REGISTERED:
        jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(lib.OneLaunchTan), platform=_ffi_bridge._PLATFORM[plat], api_version=1)
        _REGISTERED.add(target)
    h = OneLaunchTanHandle(h1, h2, remap_c, src, info, target)
    h._lib = lib
    _HANDLES[hkey] = h
    return h



# ---------------------------------------------------------------------------------------------------------------------
# Three-phase tangent one launch (opt-in): the tangent one launch above plus a third per-thread tangent
# build (GRAVITAX's radiation-streaming launch 3, rsa_mnu: 7 states, its own 9-column save rows). Thread (j, k):
# phase 1 to t1 = min(t_switch, t_end), the remap and its jvp at t1 (as the two-phase kernel), phase 2 from t1 to
# t2 = max(t1, min(t_stop2, t_end)), then, where t2 < t_end, phase 3 from t2 to t_end on the index selection sel of
# phase 2's end state and tangent (GRAVITAX's rsa_mnu.project: a slice, so its jvp is the same slice; exact, no
# translation). End-time tangents as GRAVITAX's three-launch chain: phase 2 gets dt_end only where t2 = t_end (no
# phase 3), phase 3 gets dt_end. Save ownership as the chain's merges: phase 1 t_save <= t1, phase 2 t1 < t_save <= t2,
# phase 3 t_save > t2. Phase 3 does not run where t2 = t_end (status3 -1; the chain's zero-length launch 3 writes no
# save its merge keeps) or where an earlier phase failed (status3 -2; its saves NaN where live, 0 where dead). A
# zero-length phase 2 (t2 = t1) runs as the chain's zero-length launch 2 (no step; its end-time tangent is 0 there).
# The two-phase and forward sources above are not touched by this section.
# ---------------------------------------------------------------------------------------------------------------------
def select_source(sel, D2):
    """C source of olt3_select(a[D2], b[len(sel)]): b[i] = a[sel[i]] (the phase-2 -> phase-3 remap and its jvp)."""
    sel = [int(i) for i in sel]
    if not sel or any(i < 0 or i >= int(D2) for i in sel):
        raise ValueError(f"three-phase one launch: sel must be indices in [0, {int(D2)}), got {sel}")
    body = " ".join(f"b[{i}] = a[{s}];" for i, s in enumerate(sel))
    return f"template <class T> OLT_HD inline void olt3_select(const T* a, T* b) {{ {body} }}"


_ARGS_TAN3 = r'''
// OLT_R as in the two-phase source (all three phases share it). srctab3 / dsrctab3 (and their OLT_R copies) are phase 3's
// own save rows [G, NSAVE * P3_NSROW] and their tangents [G, NSAVE * P3_NSROW, NT]; t2 = max(t1, min(t_stop2, t_end)).
struct OLT3Args {
  long long n; int max_steps; int nsave; long long sn, cs;
  const double* y0; const double* p; const double* t0; const double* t1; const double* t2; const double* tend; const double* dt0;
  const double* dt02; const double* dt03; const double* rtol; const double* atol; const double* tab; const int* group;
  const double* tsave; const double* srctab; const double* srctab3; const int* live;
  const double* dy0; const double* dp; const double* dtab; const double* dsrctab; const double* dsrctab3; const double* dtsave;
  const double* dt1; const double* dtend;
  const OLT_R* tab_r; const OLT_R* tsave_r; const OLT_R* srctab_r; const OLT_R* srctab3_r; const OLT_R* dtab_r;
  const OLT_R* dsrctab_r; const OLT_R* dsrctab3_r; const OLT_R* dtsave_r;
  OLT_R* S; OLT_R* dS; double* yf; double* dyf; double* y20; double* dy20; double* y2f; double* dy2f; int* cnt; int* tst;
};
#ifdef __CUDACC__
  #define OLT_HD __host__ __device__
#else
  #define OLT_HD
#endif
OLT_HD inline int olt3_j0(const double* ts, int nsave, double t) {
  int j0 = 0;
  while (j0 < nsave && ts[j0] <= t) ++j0;            // the earlier phase owns t_save <= t (the chain's merge rule)
  return j0;
}
// Saves q >= from that no phase wrote (an earlier phase failed): NaN where live, 0 where dead; dS of this direction, and S
// when the thread owns the primal (direction 0).
OLT_HD inline void olt3_fill(const OLT3Args& a, long long j, int kdir, int from, const int* lv) {
  for (int q = from; q < a.nsave; ++q)
    for (int c = 0; c < P1_NSRC; ++c) {
      const OLT_R v = lv[q] ? (OLT_R)NAN : (OLT_R)0;
      a.dS[(long long)kdir * a.nsave * P1_NSRC * a.n + ((long long)q * P1_NSRC + c) * a.sn + j * a.cs] = v;
      if (kdir == 0) a.S[((long long)q * P1_NSRC + c) * a.sn + j * a.cs] = v;
    }
}
'''

_DRIVER_TAN3 = r'''
// Trajectory j, direction kdir (every thread integrates the primal too). cnt [9, n]: na1, nr1, st1, na2, nr2, st2, na3, nr3,
// st3; tst [3 NT, n]: the phases' tangent statuses.
OLT_HD inline void gs_olt3_one(const OLT3Args& a, long long j, int kdir) {
  const long long n = a.n;
  const int nsave = a.nsave;
  typedef OLT_R R;
  R y[P1_DIM], pl[P1_NPARAM + 1], yd[P1_DIM], pdl[P1_NPARAM + 1];
  double pl64[P1_NPARAM + 1], pdl64[P1_NPARAM + 1];
  for (int i = 0; i < P1_DIM; ++i) y[i] = (R)a.y0[(long long)i * n + j];
  for (int c = 0; c < P1_NPARAM; ++c) { pl64[c] = a.p[(long long)c * n + j]; pl[c] = (R)pl64[c]; }
  pl64[P1_NPARAM] = 0.0; pl[P1_NPARAM] = (R)0;
  for (int i = 0; i < P1_DIM; ++i) yd[i] = (R)a.dy0[((long long)kdir * P1_DIM + i) * n + j];
  for (int c = 0; c < P1_NPARAM; ++c) { pdl64[c] = a.dp[((long long)kdir * P1_PW + c) * n + j]; pdl[c] = (R)pdl64[c]; }
  pdl64[P1_NPARAM] = 0.0; pdl[P1_NPARAM] = (R)0;
  const long long g = a.group[j];
  const R* tb = (P1_NTAB > 0) ? a.tab_r + g * (long long)P1_NTAB : a.tab_r;
  const double* tb64 = (P1_NTAB > 0) ? a.tab + g * (long long)P1_NTAB : a.tab;
  const double* ts64 = a.tsave + g * nsave;
  const R* ts = a.tsave_r + g * nsave;
  const R* sr = a.srctab_r + g * nsave * P1_NSROW;
  const int* lv = a.live + g * nsave;
  const double te = a.tend[j], t1 = a.t1[j], t2 = a.t2[j];
  const int j0 = olt3_j0(ts64, nsave, t1);
  const double t1d64 = a.dt1[(long long)kdir * n + j];
  ph1::TanCtx tc1;
  tc1.pd = pdl; tc1.own = (kdir == 0); tc1.t1d = (R)t1d64;
  tc1.tabd = (P1_NTAB > 0) ? a.dtab_r + g * (long long)P1_NTAB * P1_NT + kdir : a.dtab_r;
  tc1.tsd = a.dtsave_r + g * nsave * P1_NT + kdir;
  tc1.srowd = a.dsrctab_r + g * nsave * P1_NSROW * P1_NT + kdir;
  tc1.dS = a.dS + (long long)kdir * nsave * P1_NSRC * n;
  ph1::SaveCtx sv1;
  sv1.ts = ts; sv1.srow = sr; sv1.S = a.S; sv1.sn = a.sn; sv1.col = j * a.cs; sv1.nsave = j0; sv1.live = lv;
  int a1 = 0, r1 = 0, q1 = 0;
  const int s1 = ph1::solve_one(y, pl, tb, (R)a.t0[j], (R)t1, (R)a.dt0[j], (R)a.rtol[j], (R)a.atol[j], a.max_steps, &a1, &r1, &sv1,
                                yd, &tc1, &q1);
  a.tst[(long long)kdir * n + j] = q1;
  if (kdir == 0) { a.cnt[0 * n + j] = a1; a.cnt[1 * n + j] = r1; a.cnt[2 * n + j] = s1; }
  if (t1 < te && (s1 == 0 || s1 == 4)) {   // 4: live saves before t0 (phase 1's window ends at t1): a launch 1's own 4
    // the remap and its jvp in double on the (widened) phase-1 end state, as the two-phase kernel
    double y64[P1_DIM], yd64[P1_DIM], y2d[P2_DIM], yd2d[P2_DIM];
    for (int i = 0; i < P1_DIM; ++i) { y64[i] = (double)y[i]; yd64[i] = (double)yd[i]; }
    const double* tabd64 = (P1_NTAB > 0) ? a.dtab + g * (long long)P1_NTAB * P1_NT + kdir : a.dtab;
    ph1::rm::remap_dot(t1, t1d64, y64, yd64, pl64, pdl64, tb64, tabd64, y2d, yd2d);
    R y2[P2_DIM], yd2[P2_DIM];
    for (int i = 0; i < P2_DIM; ++i) { y2[i] = (R)y2d[i]; yd2[i] = (R)yd2d[i]; }
    if (kdir == 0) for (int i = 0; i < P2_DIM; ++i) a.y20[(long long)i * n + j] = y2d[i];
    for (int i = 0; i < P2_DIM; ++i) a.dy20[((long long)kdir * P2_DIM + i) * n + j] = yd2d[i];
    const bool run3 = t2 < te;
    const int j1 = run3 ? olt3_j0(ts64, nsave, t2) : nsave;
    ph2::TanCtx tc2;
    tc2.pd = pdl; tc2.own = (kdir == 0); tc2.t1d = run3 ? (R)0 : (R)a.dtend[(long long)kdir * n + j];
    tc2.tabd = tc1.tabd;
    tc2.tsd = tc1.tsd + (long long)j0 * P1_NT;
    tc2.srowd = tc1.srowd + (long long)j0 * P1_NSROW * P1_NT;
    tc2.dS = tc1.dS + (long long)j0 * P1_NSRC * a.sn;
    ph2::SaveCtx sv2;
    sv2.ts = ts + j0; sv2.srow = sr + (long long)j0 * P1_NSROW; sv2.S = a.S + (long long)j0 * P1_NSRC * a.sn;
    sv2.sn = a.sn; sv2.col = j * a.cs; sv2.nsave = j1 - j0; sv2.live = lv + j0;
    int a2 = 0, r2 = 0, q2 = 0;
    const int s2 = ph2::solve_one(y2, pl, tb, (R)t1, (R)t2, (R)a.dt02[j], (R)a.rtol[j], (R)a.atol[j], a.max_steps, &a2, &r2, &sv2,
                                  yd2, &tc2, &q2);
    a.tst[((long long)P1_NT + kdir) * n + j] = q2;
    if (kdir == 0) {
      a.cnt[3 * n + j] = a2; a.cnt[4 * n + j] = r2; a.cnt[5 * n + j] = s2;
      for (int i = 0; i < P2_DIM; ++i) a.y2f[(long long)i * n + j] = (double)y2[i];
    }
    for (int i = 0; i < P2_DIM; ++i) a.dy2f[((long long)kdir * P2_DIM + i) * n + j] = (double)yd2[i];
    if (run3 && s2 == 0) {
      R y3[P3_DIM], yd3[P3_DIM];
      olt3_select(y2, y3);
      olt3_select(yd2, yd3);
      const R* sr3 = a.srctab3_r + g * nsave * P3_NSROW;
      ph3::TanCtx tc3;
      tc3.pd = pdl; tc3.own = (kdir == 0); tc3.t1d = (R)a.dtend[(long long)kdir * n + j];
      tc3.tabd = tc1.tabd;
      tc3.tsd = tc1.tsd + (long long)j1 * P1_NT;
      tc3.srowd = a.dsrctab3_r + g * nsave * P3_NSROW * P1_NT + kdir + (long long)j1 * P3_NSROW * P1_NT;
      tc3.dS = tc1.dS + (long long)j1 * P1_NSRC * a.sn;
      ph3::SaveCtx sv3;
      sv3.ts = ts + j1; sv3.srow = sr3 + (long long)j1 * P3_NSROW; sv3.S = a.S + (long long)j1 * P1_NSRC * a.sn;
      sv3.sn = a.sn; sv3.col = j * a.cs; sv3.nsave = nsave - j1; sv3.live = lv + j1;
      int a3 = 0, r3 = 0, q3 = 0;
      const int s3 = ph3::solve_one(y3, pl, tb, (R)t2, (R)te, (R)a.dt03[j], (R)a.rtol[j], (R)a.atol[j], a.max_steps, &a3, &r3, &sv3,
                                    yd3, &tc3, &q3);
      a.tst[((long long)2 * P1_NT + kdir) * n + j] = q3;
      if (kdir == 0) {
        a.cnt[6 * n + j] = a3; a.cnt[7 * n + j] = r3; a.cnt[8 * n + j] = s3;
        for (int i = 0; i < P1_DIM; ++i) a.yf[(long long)i * n + j] = i < P3_DIM ? (double)y3[i] : (double)NAN;
      }
      for (int i = 0; i < P1_DIM; ++i) a.dyf[((long long)kdir * P1_DIM + i) * n + j] = i < P3_DIM ? (double)yd3[i] : (double)NAN;
    } else {
      a.tst[((long long)2 * P1_NT + kdir) * n + j] = 0;
      if (kdir == 0) {
        a.cnt[6 * n + j] = 0; a.cnt[7 * n + j] = 0; a.cnt[8 * n + j] = run3 ? -2 : -1;
        for (int i = 0; i < P1_DIM; ++i) a.yf[(long long)i * n + j] = i < P2_DIM ? (double)y2[i] : (double)NAN;
      }
      for (int i = 0; i < P1_DIM; ++i) a.dyf[((long long)kdir * P1_DIM + i) * n + j] = i < P2_DIM ? (double)yd2[i] : (double)NAN;
      if (run3) olt3_fill(a, j, kdir, j1, lv);
    }
  } else {
    a.tst[((long long)P1_NT + kdir) * n + j] = 0;
    a.tst[((long long)2 * P1_NT + kdir) * n + j] = 0;
    if (kdir == 0) {
      const int why = (t1 < te) ? -2 : -1;
      a.cnt[3 * n + j] = 0; a.cnt[4 * n + j] = 0; a.cnt[5 * n + j] = why;
      a.cnt[6 * n + j] = 0; a.cnt[7 * n + j] = 0; a.cnt[8 * n + j] = why;
      for (int i = 0; i < P2_DIM; ++i) { a.y20[(long long)i * n + j] = (double)NAN; a.y2f[(long long)i * n + j] = (double)NAN; }
      for (int i = 0; i < P1_DIM; ++i) a.yf[(long long)i * n + j] = (double)y[i];
    }
    for (int i = 0; i < P2_DIM; ++i) {
      a.dy20[((long long)kdir * P2_DIM + i) * n + j] = (double)NAN;
      a.dy2f[((long long)kdir * P2_DIM + i) * n + j] = (double)NAN;
    }
    for (int i = 0; i < P1_DIM; ++i) a.dyf[((long long)kdir * P1_DIM + i) * n + j] = (double)yd[i];
    if (t1 < te) olt3_fill(a, j, kdir, j0, lv);
  }
}
#ifdef __CUDACC__
// Thread t: slot w = t / NT (trajectory tmap[w], -1 = idle; no tmap = w), direction t % NT (directions adjacent).
extern "C" __global__ void gs_olt3_kernel(OLT3Args a, const int* __restrict__ tmap, long long nslot) {
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nslot * P1_NT) return;
  const int kdir = (int)(t % P1_NT);
  const long long w = t / P1_NT;
  const long long j = tmap ? (long long)tmap[w] : w;
  if (j < 0) return;
  gs_olt3_one(a, j, kdir);
}
#ifdef GRADSOLVE_FFI
static const char* olt3_launch(cudaStream_t stream, const OLT3Args& a, const int* tmap, long long nslot, long long block) {
  const int bs = block > 0 ? (int)block : 64;
  const long long nthr = nslot * P1_NT;
  if (nthr > 0) gs_olt3_kernel<<<(unsigned)((nthr + bs - 1) / bs), bs, 0, stream>>>(a, tmap, nslot);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}
#endif
#else
static void olt3_host_loop(const OLT3Args& a) {
  for (long long j = 0; j < a.n; ++j)
    for (int k = 0; k < P1_NT; ++k) gs_olt3_one(a, j, k);
}
#endif
'''

_FFI_TAN3 = r'''
#ifdef GRADSOLVE_FFI
typedef ffi::Buffer<ffi::F64> OTB;
typedef ffi::Buffer<OLT_RFFI> OTBR;
typedef ffi::Buffer<ffi::S32> OTI;
typedef ffi::ResultBuffer<ffi::F64> OTR;
typedef ffi::ResultBuffer<OLT_RFFI> OTRR;
typedef ffi::ResultBuffer<ffi::S32> OTRI;
#define OLT3_PARAMS OTB y0, OTB p, OTB t0, OTB t1, OTB t2, OTB tend, OTB dt0, OTB dt02, OTB dt03, OTB rtol, OTB atol, OTB tab, \
    OTI group, OTB tsave, OTB srctab, OTB srctab3, OTI live, OTB dy0, OTB dp, OTB dtab, OTB dsrctab, OTB dsrctab3, OTB dtsave, \
    OTB dt1, OTB dtend, OTI tmap, OTBR tab_r, OTBR tsave_r, OTBR srctab_r, OTBR srctab3_r, OTBR dtab_r, OTBR dsrctab_r, \
    OTBR dsrctab3_r, OTBR dtsave_r, OTRR S, OTRR dS, OTR yf, OTR dyf, OTR y20, OTR dy20, OTR y2f, OTR dy2f, OTRI cnt, OTRI tst, \
    int64_t max_steps, int64_t block
static const char* olt3_args(OLT3Args* a, OTB& y0, OTB& p, OTB& t0, OTB& t1, OTB& t2, OTB& tend, OTB& dt0, OTB& dt02, OTB& dt03,
                             OTB& rtol, OTB& atol, OTB& tab, OTI& group, OTB& tsave, OTB& srctab, OTB& srctab3, OTI& live, OTB& dy0,
                             OTB& dp, OTB& dtab, OTB& dsrctab, OTB& dsrctab3, OTB& dtsave, OTB& dt1, OTB& dtend, OTBR& tab_r,
                             OTBR& tsave_r, OTBR& srctab_r, OTBR& srctab3_r, OTBR& dtab_r, OTBR& dsrctab_r, OTBR& dsrctab3_r,
                             OTBR& dtsave_r, OTRR& S, OTRR& dS, OTR& yf, OTR& dyf, OTR& y20, OTR& dy20, OTR& y2f, OTR& dy2f,
                             OTRI& cnt, OTRI& tst, int64_t max_steps) {
  const long long n = (long long)t0.element_count();
  const long long ns = (long long)tsave.dimensions().back();
  if (y0.element_count() != (size_t)(P1_DIM * n)) return "y0 must be [D1, n]";
  if (t1.element_count() != (size_t)n || t2.element_count() != (size_t)n || tend.element_count() != (size_t)n ||
      dt0.element_count() != (size_t)n || dt02.element_count() != (size_t)n || dt03.element_count() != (size_t)n ||
      rtol.element_count() != (size_t)n || atol.element_count() != (size_t)n || group.element_count() != (size_t)n)
    return "per-trajectory inputs must have n entries";
  if (dy0.element_count() != (size_t)(P1_NT * P1_DIM * n)) return "dy0 must be [NT, D1, n]";
  if (dp.element_count() != (size_t)(P1_NT * P1_PW * n)) return "dp must be [NT, PW, n]";
  if (dt1.element_count() != (size_t)(P1_NT * n) || dtend.element_count() != (size_t)(P1_NT * n)) return "dt1 / dtend must be [NT, n]";
  if (srctab.element_count() != tsave.element_count() * P1_NSROW) return "srctab must be [G, NSAVE * NSROW]";
  if (srctab3.element_count() != tsave.element_count() * P3_NSROW) return "srctab3 must be [G, NSAVE * NSROW3]";
  if (live.element_count() != tsave.element_count()) return "live must be [G, NSAVE]";
  if (dtsave.element_count() != tsave.element_count() * P1_NT) return "dtsave must be [G, NSAVE, NT]";
  if (dsrctab.element_count() != srctab.element_count() * P1_NT) return "dsrctab must be [G, NSAVE * NSROW, NT]";
  if (dsrctab3.element_count() != srctab3.element_count() * P1_NT) return "dsrctab3 must be [G, NSAVE * NSROW3, NT]";
  if (S->element_count() != (size_t)(ns * P1_NSRC * n) || dS->element_count() != (size_t)(P1_NT * ns * P1_NSRC * n))
    return "S / dS shapes";
  if (yf->element_count() != (size_t)(P1_DIM * n) || dyf->element_count() != (size_t)(P1_NT * P1_DIM * n) ||
      y20->element_count() != (size_t)(P2_DIM * n) || dy20->element_count() != (size_t)(P1_NT * P2_DIM * n) ||
      y2f->element_count() != (size_t)(P2_DIM * n) || dy2f->element_count() != (size_t)(P1_NT * P2_DIM * n))
    return "yf / dyf / y20 / dy20 / y2f / dy2f shapes";
  if (cnt->element_count() != (size_t)(9 * n) || tst->element_count() != (size_t)(3 * P1_NT * n)) return "cnt / tst shapes";
  a->n = n; a->max_steps = (int)max_steps; a->nsave = (int)ns; a->sn = 1; a->cs = ns * P1_NSRC;
  a->y0 = y0.typed_data(); a->p = p.typed_data(); a->t0 = t0.typed_data(); a->t1 = t1.typed_data(); a->t2 = t2.typed_data();
  a->tend = tend.typed_data(); a->dt0 = dt0.typed_data(); a->dt02 = dt02.typed_data(); a->dt03 = dt03.typed_data();
  a->rtol = rtol.typed_data(); a->atol = atol.typed_data(); a->tab = tab.typed_data(); a->group = group.typed_data();
  a->tsave = tsave.typed_data(); a->srctab = srctab.typed_data(); a->srctab3 = srctab3.typed_data(); a->live = live.typed_data();
  a->dy0 = dy0.typed_data(); a->dp = dp.typed_data(); a->dtab = dtab.typed_data(); a->dsrctab = dsrctab.typed_data();
  a->dsrctab3 = dsrctab3.typed_data(); a->dtsave = dtsave.typed_data(); a->dt1 = dt1.typed_data(); a->dtend = dtend.typed_data();
#if OLT_F32
  if (tab_r.element_count() != tab.element_count() || tsave_r.element_count() != tsave.element_count() ||
      srctab_r.element_count() != srctab.element_count() || srctab3_r.element_count() != srctab3.element_count() ||
      dtab_r.element_count() != dtab.element_count() || dsrctab_r.element_count() != dsrctab.element_count() ||
      dsrctab3_r.element_count() != dsrctab3.element_count() || dtsave_r.element_count() != dtsave.element_count())
    return "the float32 copies must match tab / tsave / srctab / srctab3 / dtab / dsrctab / dsrctab3 / dtsave";
  a->tab_r = tab_r.typed_data(); a->tsave_r = tsave_r.typed_data(); a->srctab_r = srctab_r.typed_data();
  a->srctab3_r = srctab3_r.typed_data(); a->dtab_r = dtab_r.typed_data(); a->dsrctab_r = dsrctab_r.typed_data();
  a->dsrctab3_r = dsrctab3_r.typed_data(); a->dtsave_r = dtsave_r.typed_data();
#else
  (void)tab_r; (void)tsave_r; (void)srctab_r; (void)srctab3_r; (void)dtab_r; (void)dsrctab_r; (void)dsrctab3_r; (void)dtsave_r;
  a->tab_r = a->tab; a->tsave_r = a->tsave; a->srctab_r = a->srctab; a->srctab3_r = a->srctab3; a->dtab_r = a->dtab;
  a->dsrctab_r = a->dsrctab; a->dsrctab3_r = a->dsrctab3; a->dtsave_r = a->dtsave;
#endif
  a->S = S->typed_data(); a->dS = dS->typed_data(); a->yf = yf->typed_data(); a->dyf = dyf->typed_data();
  a->y20 = y20->typed_data(); a->dy20 = dy20->typed_data(); a->y2f = y2f->typed_data(); a->dy2f = dy2f->typed_data();
  a->cnt = cnt->typed_data(); a->tst = tst->typed_data();
  return nullptr;
}
#define OLT3_BIND .Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>() \
    .Arg<OTB>().Arg<OTB>().Arg<OTI>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTI>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>() \
    .Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTB>().Arg<OTI>() \
    .Arg<OTBR>().Arg<OTBR>().Arg<OTBR>().Arg<OTBR>().Arg<OTBR>().Arg<OTBR>().Arg<OTBR>().Arg<OTBR>() \
    .Ret<OTBR>().Ret<OTBR>().Ret<OTB>().Ret<OTB>().Ret<OTB>().Ret<OTB>().Ret<OTB>().Ret<OTB>().Ret<OTI>().Ret<OTI>() \
    .Attr<int64_t>("max_steps").Attr<int64_t>("block")
#define OLT3_CALL olt3_args(&a, y0, p, t0, t1, t2, tend, dt0, dt02, dt03, rtol, atol, tab, group, tsave, srctab, srctab3, live, dy0, \
    dp, dtab, dsrctab, dsrctab3, dtsave, dt1, dtend, tab_r, tsave_r, srctab_r, srctab3_r, dtab_r, dsrctab_r, dsrctab3_r, dtsave_r, \
    S, dS, yf, dyf, y20, dy20, y2f, dy2f, cnt, tst, max_steps)
#ifdef __CUDACC__
static ffi::Error OneLaunchTan3Impl(cudaStream_t stream, OLT3_PARAMS) {
  OLT3Args a;
  const char* why = OLT3_CALL;
  if (why) return ffi::Error::InvalidArgument(std::string("OneLaunchTan3: ") + why);
  const long long m = (long long)tmap.element_count();
  if (m != 0 && m < a.n) return ffi::Error::InvalidArgument("OneLaunchTan3: tmap must be empty or have >= n entries");
  why = olt3_launch(stream, a, m ? tmap.typed_data() : nullptr, m ? m : a.n, block);
  if (why) return ffi::Error::Internal(std::string("OneLaunchTan3 CUDA: ") + why);
  return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(OneLaunchTan3, OneLaunchTan3Impl, ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>() OLT3_BIND);
#else
static ffi::Error OneLaunchTan3Impl(OLT3_PARAMS) {
  OLT3Args a;
  const char* why = OLT3_CALL;
  if (why) return ffi::Error::InvalidArgument(std::string("OneLaunchTan3: ") + why);
  (void)tmap; (void)block;            // the host loop's order does not change any trajectory's arithmetic
  olt3_host_loop(a);
  return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(OneLaunchTan3, OneLaunchTan3Impl, ffi::Ffi::Bind() OLT3_BIND);
#endif
#endif  // GRADSOLVE_FFI
'''


def combined_source_tan3(src1, src2, src3, remap_c, sel, D1, D2, D3, P, L, nsrow, nsrow3, nsrc, nt, f32=False):
    """The three-phase tangent one-launch C++ source: phase bodies in namespaces ph1 / ph2 / ph3, remap_dot in ph1::rm
    (double), the selection olt3_select, the driver and the FFI handler OneLaunchTan3."""
    b1, m1 = _trim_thread(src1, "phase-1")
    b2, m2 = _trim_thread(src2, "phase-2")
    b3, m3 = _trim_thread(src3, "phase-3")
    out = ["// gradsolve three-phase tangent one launch (per-thread): generated, do not edit", _HEAD]
    out += [f"#define P1_DIM {int(D1)}", f"#define P2_DIM {int(D2)}", f"#define P3_DIM {int(D3)}", f"#define P1_NPARAM {int(P)}",
            f"#define P1_PW {max(int(P), 1)}", f"#define P1_NTAB {int(L)}", f"#define P1_NSROW {int(nsrow)}",
            f"#define P3_NSROW {int(nsrow3)}", f"#define P1_NSRC {int(nsrc)}", f"#define P1_NT {int(nt)}",
            f"#define OLT_R {'float' if f32 else 'double'}", f"#define OLT_F32 {int(bool(f32))}",
            f"#define OLT_RFFI {'ffi::F32' if f32 else 'ffi::F64'}",
            "namespace ph1 {", b1, "// ---- remap and its jvp (scalar translation, double) ----",
            "namespace rm {", "typedef double real;", remap_c, "}  // namespace rm", "}  // namespace ph1"]
    out += [f"#undef {m}" for m in m1]
    out += ["namespace ph2 {", b2, "}  // namespace ph2"] + [f"#undef {m}" for m in m2]
    out += ["namespace ph3 {", b3, "}  // namespace ph3"] + [f"#undef {m}" for m in m3]
    out += [_ARGS_TAN3, select_source(sel, D2), _DRIVER_TAN3, _FFI_TAN3]
    return "\n".join(out)


def _check_phases_tan3(h1, h2, h3, sel):
    _check_phases_tan(h1, h2)
    _check_phases_tan(h1, h3, same=("P", "L", "nsrc", "nt"), names=("phase-1", "phase-3"))
    sel = [int(i) for i in sel]
    if len(sel) != int(h3.D):
        raise ValueError(f"three-phase one launch: sel has {len(sel)} indices, the phase-3 build has D={int(h3.D)}")
    if any(i < 0 or i >= int(h2.D) for i in sel):
        raise ValueError(f"three-phase one launch: sel indices must lie in [0, {int(h2.D)})")
    if int(h2.D) > int(h1.D) or int(h3.D) > int(h1.D):      # yf / dyf hold the last phase's end state in [D1, n]
        raise ValueError(f"three-phase one launch: needs D2 <= D1 and D3 <= D1 (got D1={int(h1.D)}, D2={int(h2.D)}, D3={int(h3.D)})")


class _Tan3Spec(NamedTuple):
    target: str
    device: str
    D1: int
    D2: int
    D3: int
    nsrc: int
    nt: int
    f32: bool = False


class OneLaunchTan3Handle:
    """A compiled three-phase tangent one-launch kernel (build_onelaunch_tan3). prepare() lays the inputs out (jnp; phase
    1's through cuda_rodas5p.prepare_device in the caller's order), run() calls the kernel."""

    def __init__(self, h1, h2, h3, remap_c, sel, source, info, target):
        self.h1, self.h2, self.h3, self.remap_c, self.sel, self.source = h1, h2, h3, remap_c, tuple(int(i) for i in sel), source
        self.device = h1.device
        self.D1, self.D2, self.D3 = int(h1.D), int(h2.D), int(h3.D)
        self.P, self.L, self.nt = int(h1.P), int(h1.L), int(h1.nt)
        self.nsrow, self.nsrow3, self.nsrc = int(h1.nsrow), int(h3.nsrow), int(h1.nsrc)
        self.key = hashlib.sha1(source.encode()).hexdigest()[:16]
        self.build_info, self.target = info, target
        self.f32 = h1.precision == "float32"
        self.spec = _Tan3Spec(target=target, device=self.device, D1=self.D1, D2=self.D2, D3=self.D3, nsrc=self.nsrc, nt=self.nt,
                              f32=self.f32)

    def describe(self) -> dict:
        return dict(layout="thread_tan3", key=self.key, device=self.device, D1=self.D1, D2=self.D2, D3=self.D3, P=self.P, L=self.L,
                    nt=self.nt, nsrc=self.nsrc, nsrow=self.nsrow, nsrow3=self.nsrow3, sel=list(self.sel),
                    phase_keys=[self.h1.gen.key, self.h2.gen.key, self.h3.gen.key],
                    extra_flags=list(self.build_info.get("extra_flags", ())))

    def prepare(self, y0, params, *, t0, t_switch, t_stop2, t_end, rtol, atol, dt0=None, dt0_2=None, dt0_3=None, tab=None, group=None,
                save_times=None, srctab=None, srctab3=None, live=None, dy0=None, dparams=None, dtab=None, dsrctab=None, dsrctab3=None,
                dsave_times=None, dt1=None, dt_end=None, order="k") -> dict:
        """Inputs in the caller's order: phase 1's exactly as cuda_rodas5p.prepare_device(h1, ..., t1 = min(t_switch, t_end),
        order=None) lays them out, plus tend[n], t2[n] = max(t1, min(t_stop2, t_end)) (t_stop2 >= t_end: no phase 3),
        dt02 / dt03 (the phases' first steps: dt0_2 / dt0_3, else prepare_device's default for h2 on [t1, t2] and for h3 on
        [t2, t_end]), phase 3's save rows srctab3 (G, NSAVE * NSROW3) or (G, NSAVE, NSROW3) and their tangents dsrctab3
        (NT, G, ...) (zeros by default), dtend[NT, n] (dt_end; zeros by default) and the schedule tmap (as
        OneLaunchTanHandle.prepare). jit-able."""
        f64 = jnp.float64
        y0 = jnp.asarray(y0, f64)
        n = int(y0.shape[0])

        def per(x, dtype=f64):
            return jnp.broadcast_to(jnp.asarray(x, dtype), (n,))
        tend = per(t_end)
        t1 = jnp.minimum(per(t_switch), tend)
        t2 = jnp.maximum(t1, jnp.minimum(per(t_stop2), tend))
        inp = C.prepare_device(self.h1, y0, params, t0=t0, t1=t1, rtol=rtol, atol=atol, dt0=dt0, tab=tab, group=group,
                               save_times=save_times, srctab=srctab, live=live, order=None, dy0=dy0, dparams=dparams, dtab=dtab,
                               dsrctab=dsrctab, dsave_times=dsave_times, dt1=dt1)
        dt02 = per(dt0_2) if dt0_2 is not None else ((t2 - t1) / 100.0 if self.h2.controller == "gradsolve" else per(0.1))
        dt03 = per(dt0_3) if dt0_3 is not None else ((tend - t2) / 100.0 if self.h3.controller == "gradsolve" else per(0.1))
        G, NS = (int(s) for s in inp["tsave"].shape)
        if srctab3 is None:
            raise ValueError("three-phase one launch: pass srctab3 (phase 3's save rows)")
        st3 = jnp.reshape(jnp.asarray(srctab3, f64), (G, -1))
        if st3.shape[1] != NS * self.nsrow3:
            raise ValueError(f"srctab3 rows have {st3.shape[1]} values, expected NSAVE x NSROW3 = {NS} x {self.nsrow3}")
        if dsrctab3 is None:
            dst3 = jnp.zeros((G, NS * self.nsrow3, self.nt), f64)
        else:
            dst3 = jnp.transpose(jnp.reshape(jnp.asarray(dsrctab3, f64), (self.nt, G, NS * self.nsrow3)), (1, 2, 0))
        dtend = jnp.zeros((self.nt, n), f64) if dt_end is None else jnp.broadcast_to(jnp.asarray(dt_end, f64), (self.nt, n))
        if order is None or (isinstance(order, str) and order == "cosmo"):
            tmap = jnp.zeros((0,), jnp.int32)
        elif isinstance(order, str):
            if order != "k":
                raise ValueError(f"order must be 'k', 'cosmo', None or an int schedule, got {order!r}")
            tmap = jnp.argsort(inp["p"][0], stable=True).astype(jnp.int32)
        else:
            tmap = jnp.asarray(order, jnp.int32).reshape(-1)
        out = dict(inp, tend=tend, t2=t2, dt02=dt02, dt03=dt03, srctab3=st3, dsrctab3=dst3, dtend=dtend, tmap=tmap)
        keys = ("tab", "tsave", "srctab", "srctab3", "dtab", "dsrctab", "dsrctab3", "dtsave")
        if self.f32:          # the phases' float32 copies (the device cast cuda_rodas5p.run applies for a float32 build)
            out.update({k + "_r": out[k].astype(jnp.float32) for k in keys})
        else:
            out.update({k + "_r": jnp.zeros((0,), f64) for k in keys})
        return out

    def run(self, inputs, *, max_steps=50000, block=None):
        """The kernel on prepare()'s inputs. Returns device arrays in the caller's order: S (n, NSAVE, NSRC), dS (NT, n,
        NSAVE, NSRC), yf [D1, n] / dyf (NT, n, D1) (the last phase's end state and tangent in the leading rows, NaN below),
        y20 [D2, n] / dy20 (NT, n, D2) (the in-kernel remap and its jvp at t1), y2f [D2, n] / dy2f (NT, n, D2) (phase 2's
        end; NaN where phase 2 did not run), n_acc{1,2,3}, n_rej{1,2,3}, status{1,2,3} [n] (status2 / status3 -1: the phase
        has zero length and does not run (no switch; t2 = t_end), -2: an earlier phase failed), tstatus1 / 2 / 3 (NT, n)
        (0 where the phase did not run). status1 4: live saves before t0 (NaN in S and dS, as a launch 1 writes them);
        phase 2 runs (TAN_START_AFTER_SAVES). block: threads per block (default 64). jit-able."""
        blk = int(block) if block is not None else 64
        inputs = C._place_cpu(self.h1, inputs)
        if any(isinstance(v, jax.core.Tracer) for v in inputs.values()):
            return _run_body_tan3(self.spec, inputs, int(max_steps), blk)
        with C._on(self.device):
            return _run_jit_tan3(self.spec, int(max_steps), blk)(inputs)


@functools.lru_cache(maxsize=None)
def _run_jit_tan3(spec, max_steps, block):
    return jax.jit(functools.partial(_run_body_tan3, spec, max_steps=max_steps, block=block))


def _run_body_tan3(spec, inp, max_steps, block):
    n = int(inp["t0"].shape[0])
    ns = int(inp["tsave"].shape[1])
    NT = spec.nt
    sds = jax.ShapeDtypeStruct
    f64, i32 = jnp.float64, jnp.int32
    rdt = jnp.float32 if spec.f32 else f64
    out = (sds((n, ns, spec.nsrc), rdt), sds((NT, n, ns, spec.nsrc), rdt), sds((spec.D1, n), f64), sds((NT, spec.D1, n), f64),
           sds((spec.D2, n), f64), sds((NT, spec.D2, n), f64), sds((spec.D2, n), f64), sds((NT, spec.D2, n), f64),
           sds((9, n), i32), sds((3 * NT, n), i32))
    call = jax.ffi.ffi_call(spec.target, out, vmap_method="sequential")
    with C._on(spec.device):
        S, dS, yf, dyf, y20, dy20, y2f, dy2f, cnt, tst = call(
            inp["y0"], inp["p"], inp["t0"], inp["t1"], inp["t2"], inp["tend"], inp["dt0"], inp["dt02"], inp["dt03"], inp["rtol"],
            inp["atol"], inp["tab"], inp["group"], inp["tsave"], inp["srctab"], inp["srctab3"], inp["live"], inp["dy0"], inp["dp"],
            inp["dtab"], inp["dsrctab"], inp["dsrctab3"], inp["dtsave"], inp["dt1"], inp["dtend"], inp["tmap"], inp["tab_r"],
            inp["tsave_r"], inp["srctab_r"], inp["srctab3_r"], inp["dtab_r"], inp["dsrctab_r"], inp["dsrctab3_r"], inp["dtsave_r"],
            max_steps=np.int64(max_steps), block=np.int64(block))
    tr = lambda x: jnp.transpose(x, (0, 2, 1))      # noqa: E731
    return dict(S=S, dS=dS, yf=yf, dyf=tr(dyf), y20=y20, dy20=tr(dy20), y2f=y2f, dy2f=tr(dy2f),
                n_acc1=cnt[0], n_rej1=cnt[1], status1=cnt[2], n_acc2=cnt[3], n_rej2=cnt[4], status2=cnt[5],
                n_acc3=cnt[6], n_rej3=cnt[7], status3=cnt[8], tstatus1=tst[:NT], tstatus2=tst[NT:2 * NT], tstatus3=tst[2 * NT:])


def build_onelaunch_tan3(h1, h2, h3, remap, sel, *, extra_flags=(), fmad=True) -> OneLaunchTan3Handle:
    """One kernel running, per (trajectory, direction), phase 1 (tangent build h1), the remap and its jvp at t1, phase 2
    (tangent build h2) to t2 and phase 3 (tangent build h3) from t2 on sel of phase 2's end state and tangent. h1 / h2 as
    build_onelaunch_tan's; h3: a per-thread tangent build with the same P, L, NSRC, NT, primal precision and device (its
    own NSROW: the rows srctab3). remap: a JAX function remap(t, y, p[, tab]) -> (D2,), or remap_tan_source()'s C source.
    sel: h3.D indices into phase 2's state (b[i] = a[sel[i]]). extra_flags: appended to nvcc; ignored by the CPU build."""
    _check_phases_tan3(h1, h2, h3, sel)
    D1, D2, D3, P, L = int(h1.D), int(h2.D), int(h3.D), int(h1.P), int(h1.L)
    remap_c = remap if isinstance(remap, str) else remap_tan_source(remap, D1, D2, P, L)
    src = combined_source_tan3(h1.source, h2.source, h3.source, remap_c, sel, D1, D2, D3, P, L, int(h1.nsrow), int(h3.nsrow),
                               int(h1.nsrc), int(h1.nt), f32=h1.precision == "float32")
    dev = h1.device
    flags = tuple(extra_flags) if dev != "cpu" else ()
    fm = bool(fmad) if dev != "cpu" else True
    hkey = ("tan3", src, dev, flags, fm)
    if hkey in _HANDLES:
        return _HANDLES[hkey]
    key = hashlib.sha1(src.encode()).hexdigest()[:16]
    info = dict(_build.compile_rodas5p(src, f"olt3_{key}", dev, extra_flags=flags, fmad=fm))
    info["extra_flags"] = flags
    tkey = hashlib.sha1((info["so"] + "|tan3").encode()).hexdigest()[:16]
    plat = "cpu" if dev == "cpu" else "cuda"
    target = f"onelaunch_tan3_{tkey}_{plat}"
    lib = ctypes.cdll.LoadLibrary(info["so"])
    if target not in _REGISTERED:
        jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(lib.OneLaunchTan3), platform=_ffi_bridge._PLATFORM[plat], api_version=1)
        _REGISTERED.add(target)
    h = OneLaunchTan3Handle(h1, h2, h3, remap_c, sel, src, info, target)
    h._lib = lib
    _HANDLES[hkey] = h
    return h
