"""jax.ffi glue for the cuda_tsit5 forward-only lane.

Registers the compiled ``Tsit5Fwd`` handler (``_build``) per (field_key, D, precision,
platform) and wraps it in ``jax.ffi.ffi_call``. Transposed-SoA on the wire (y0 [D,n], rho
[n] -> yf [D,n], nsteps [n] int32); scalar tols + max_steps as static numpy attrs. The op
carries no autodiff rule -> ``jax.grad`` through it raises = the forward-only contract.

CPU platform = the validation path (host-loop handler); CUDA = production.
"""
from __future__ import annotations

import ctypes
import functools

import jax
import jax.numpy as jnp
import numpy as np

from gradsolve.cuda import _build

_REGISTERED: set[str] = set()
_PLATFORM = {"cpu": "cpu", "cuda": "CUDA", "gpu": "CUDA"}
_DT = {"float64": jnp.float64, "float32": jnp.float32}


def _target_name(field_key: str, D: int, precision: str, platform: str) -> str:
    """Build the unique ``jax.ffi`` registration name for one build variant.

    Parameters
    ----------
    field_key : str
        Problem field key (e.g. ``"lorenz"``, ``"vdp"``, ``"linear_<D>"``).
    D : int
        State dimension.
    precision : str
        ``"float64"`` or ``"float32"``.
    platform : str
        Pre-mapping platform key as passed by callers (``"cpu"``, ``"cuda"``, or ``"gpu"``);
        note this is embedded verbatim, not normalized through ``_PLATFORM``.

    Returns
    -------
    str
        ``f"tsit5_fwd_{field_key}_{D}_{precision}_{platform}"`` — doubles as the
        ``_REGISTERED``-set membership key and the ``jax.ffi.register_ffi_target`` name, so
        two calls with the same arguments are guaranteed to hit the same registration.
    """
    return f"tsit5_fwd_{field_key}_{D}_{precision}_{platform}"


def _register(field_key: str, D: int, precision: str, platform: str) -> str:
    """Build + ctypes-load + register the Tsit5Fwd handler once. Returns the target name."""
    target = _target_name(field_key, D, precision, platform)
    if target in _REGISTERED:
        return target
    if platform == "cpu":
        so = _build.build_cpu_so(field_key, D, precision)
    else:
        so = _build.build_cuda_so(field_key, D, precision)
    lib = ctypes.cdll.LoadLibrary(so)
    jax.ffi.register_ffi_target(
        target, jax.ffi.pycapsule(lib.Tsit5Fwd), platform=_PLATFORM[platform], api_version=1)
    _REGISTERED.add(target)
    return target


@functools.lru_cache(maxsize=None)
def make_runner(field_key: str, D: int, precision: str, platform: str):
    """A jit-able ``run(y0_soa[D,n], rho[n], t1, rtol, atol, max_steps) -> (yf[D,n], nsteps[n])``."""
    target = _register(field_key, D, precision, platform)
    dt = _DT[precision]

    def run(y0_soa, rho, t1, rtol, atol, max_steps):
        n = int(y0_soa.shape[1])
        out = (jax.ShapeDtypeStruct((int(D), n), dt), jax.ShapeDtypeStruct((n,), jnp.int32))
        call = jax.ffi.ffi_call(target, out, vmap_method="sequential")
        return call(y0_soa, rho,
                    t1=np.float64(t1), rtol=np.float64(rtol), atol=np.float64(atol),
                    max_steps=np.int64(max_steps))
    return run


def _inputs(x, platform):
    """Device array for an FFI input. A CPU target is registered for the CPU platform only, so
    its inputs go to the CPU device explicitly: ``jnp.asarray`` would use the default device,
    which is the GPU when one is visible. The CUDA path is unchanged."""
    if platform == "cpu":
        return jax.device_put(np.asarray(x), jax.devices("cpu")[0])
    return jnp.asarray(x)


def solve_ffi(problem, y0, params, *, rtol, atol, device, max_steps=100_000):
    """Forward solve via the FFI target. ``y0[n,D]`` -> ``(yf[n,D], nsteps[n])``. t0=0 (the
    v1 fields all start at 0); integrates to ``problem.t1``."""
    from gradsolve.warp.warp_ode import _field_for, _param_of
    fk = _field_for(problem)
    if fk is None:
        raise ValueError(f"cuda_tsit5 has no field for {problem.name!r}")
    field_key, D = fk
    y0 = np.asarray(y0)
    precision = "float32" if y0.dtype == np.float32 else "float64"
    np_dt = np.float32 if precision == "float32" else np.float64
    platform = _PLATFORM.get(device, "cpu")
    platform = "cpu" if platform == "cpu" else "cuda"

    # _param_of is the GENERAL per-trajectory scalar dispatcher (rho for lorenz, mu for vdp,
    # ignored for linear); _rho_of is Lorenz-only.
    rho = np.asarray(_param_of(problem, params), dtype=np_dt)        # per-traj scalar [n]
    y0_soa = _inputs(np.ascontiguousarray(y0.astype(np_dt).T), platform)   # [n,D] -> [D,n]
    run = make_runner(field_key, int(D), precision, platform)
    yf_soa, nsteps = run(y0_soa, _inputs(rho, platform), float(problem.t1), float(rtol),
                         float(atol), int(max_steps))
    yf = np.ascontiguousarray(np.asarray(yf_soa).T)                  # [D,n] -> [n,D]
    return yf, np.asarray(nsteps)


# ---------------------------------------------------------------------------------------
# Stiff Rosenbrock23 lane (cuda_rosenbrock23) — a SEPARATE FFI target (symbol
# ``Rosenbrock23Fwd``) with the param-VECTOR ABI: y0[D,n] + params[P,n] SoA on the wire.
# ---------------------------------------------------------------------------------------

def _rosen_target_name(field_key: str, D: int, precision: str, platform: str) -> str:
    """``rosenbrock23_fwd_{field_key}_{D}_{precision}_{platform}`` — the registration name
    (also the ``_REGISTERED`` membership key), parallel to ``_target_name`` for Tsit5."""
    return f"rosenbrock23_fwd_{field_key}_{D}_{precision}_{platform}"


def _register_rosenbrock(field_key: str, D: int, precision: str, platform: str, A=None) -> str:
    """Build + ctypes-load + register the ``Rosenbrock23Fwd`` handler once. Returns the
    target name. ``A`` is the DxD operator for a ``linstiff_*`` field (ignored otherwise)."""
    target = _rosen_target_name(field_key, D, precision, platform)
    if target in _REGISTERED:
        return target
    if platform == "cpu":
        so = _build.build_cpu_so_rosenbrock(field_key, D, precision, A)
    else:
        so = _build.build_cuda_so_rosenbrock(field_key, D, precision, A)
    lib = ctypes.cdll.LoadLibrary(so)
    jax.ffi.register_ffi_target(
        target, jax.ffi.pycapsule(lib.Rosenbrock23Fwd), platform=_PLATFORM[platform],
        api_version=1)
    _REGISTERED.add(target)
    return target


def make_runner_rosenbrock(field_key: str, D: int, P: int, precision: str, platform: str,
                           A=None):
    """A jit-able ``run(y0_soa[D,n], p_soa[Pw,n], t1, rtol, atol, max_steps) ->
    (yf[D,n], nsteps[n])`` over the stiff kernel. ``P`` is the field's true param count
    (NPARAM: 3 for robertson, 0 for hires/linstiff); ``p_soa`` carries at least one row so
    zero-param fields still pass a well-formed (ignored) buffer. Not ``lru_cache``d — ``A``
    is an unhashable ndarray; the underlying build/register are memoized by name."""
    target = _register_rosenbrock(field_key, int(D), precision, platform, A)
    dt = _DT[precision]

    def run(y0_soa, p_soa, t1, rtol, atol, max_steps):
        n = int(y0_soa.shape[1])
        out = (jax.ShapeDtypeStruct((int(D), n), dt), jax.ShapeDtypeStruct((n,), jnp.int32))
        call = jax.ffi.ffi_call(target, out, vmap_method="sequential")
        return call(y0_soa, p_soa,
                    t1=np.float64(t1), rtol=np.float64(rtol), atol=np.float64(atol),
                    max_steps=np.int64(max_steps))
    return run


def _stiff_field_for(problem):
    """Map a stiff ``problem`` to ``(field_key, D, P)`` for the cuda_rosenbrock23 lane
    (warp-independent, unlike ``warp_rosenbrock._field_for`` which gates on Warp).

      * ``robertson`` -> ``("robertson", 3, 3)``  (params [k1,k2,k3])
      * ``hires``     -> ``("hires", 8, 0)``      (autonomous)
      * ``linstiff_<D>`` -> ``("linstiff_<D>", D, 0)``  (constant operator; A reconstructed
        from ``problem.f_jax`` in ``solve_ffi_rosenbrock``)

    Returns None for unsupported problems (so ``supports`` is a thin truthiness check)."""
    nm = problem.name
    if nm == "robertson":
        return ("robertson", 3, 3)
    if nm == "hires":
        return ("hires", 8, 0)
    if nm.startswith("linstiff_"):
        try:
            d = int(nm.rsplit("_", 1)[1])
        except ValueError:
            return None
        if d > 0:
            return (nm, d, 0)
    return None


def _reconstruct_linstiff_A(problem, D, params_row) -> np.ndarray:
    """Recover the constant operator ``A`` of a linear-stiff field ``f(y) = A y`` from the
    library ``Problem`` (which exposes only ``f_jax``, not the matrix): probe the D unit
    vectors. ``f(e_j) = A e_j`` = column j, so stacking ``f(e_j)`` row-wise gives A^T;
    subtracting ``f(0)`` makes this correct for an affine field too."""
    import jax.numpy as _jnp
    eye = np.eye(int(D), dtype=np.float64)
    p_probe = _jnp.asarray(np.repeat(np.asarray(params_row, np.float64)[None, :],
                                     int(D), axis=0))
    f0 = np.asarray(problem.f_jax(problem.t0, _jnp.zeros((int(D),)),
                                  _jnp.asarray(np.asarray(params_row, np.float64))))
    M = np.asarray(problem.f_jax(problem.t0, _jnp.asarray(eye), p_probe))  # M[j] = f(e_j)
    return np.ascontiguousarray((M - f0).T)                               # A = (M - f0)^T


def solve_ffi_rosenbrock(problem, y0, params, *, rtol, atol, device, max_steps=50_000):
    """Forward stiff solve via the Rosenbrock23 FFI target. ``y0[n,D]`` + ``params[n,P]`` ->
    ``(yf[n,D], nsteps[n])``. t0=0 (the stiff fields all start at 0); integrates to
    ``problem.t1``. Overflow rows (a trajectory whose final state came back non-finite —
    a blown-up / non-converged solve) are NaN'd, mirroring ``warp_rosenbrock``'s driver.

    Note: overflow == non-finite final state. The kernel ABI returns (yf, nsteps) with
    no status flag, so a genuine max-steps exhaustion that stayed finite is NOT flagged
    here (it returns its last reached state). If a status column is ever needed, add it to
    the kernel + handler and NaN on status!=0 like warp_rosenbrock. Not a concern for the
    well-posed CPU tests (all reach t1 with headroom)."""
    routed = _stiff_field_for(problem)
    if routed is None:
        raise ValueError(f"cuda_rosenbrock23 has no stiff field for {problem.name!r}")
    field_key, D, P = routed
    y0 = np.asarray(y0)
    precision = "float32" if y0.dtype == np.float32 else "float64"
    np_dt = np.float32 if precision == "float32" else np.float64
    platform = _PLATFORM.get(device, "cpu")
    platform = "cpu" if platform == "cpu" else "cuda"

    params_np = np.asarray(params, dtype=np_dt)
    if params_np.ndim == 1:
        params_np = params_np[:, None]
    n = int(y0.shape[0])

    A = None
    if field_key.startswith("linstiff_"):
        A = _reconstruct_linstiff_A(problem, D, params_np[0]).astype(np.float64)

    # Param SoA [Pw, n]. robertson: the [k1,k2,k3] columns transposed (P=3). Autonomous
    # fields (P=0): a single ignored placeholder row so the wire buffer is well-formed.
    if P > 0:
        p_soa = _inputs(np.ascontiguousarray(params_np[:, :P].astype(np_dt).T), platform)  # [P,n]
    else:
        p_soa = _inputs(np.zeros((1, n), dtype=np_dt), platform)
    y0_soa = _inputs(np.ascontiguousarray(y0.astype(np_dt).T), platform)               # [D,n]

    run = make_runner_rosenbrock(field_key, int(D), int(P), precision, platform, A)
    yf_soa, nsteps = run(y0_soa, p_soa, float(problem.t1), float(rtol), float(atol),
                         int(max_steps))
    yf = np.ascontiguousarray(np.asarray(yf_soa).T)                                   # [D,n]
    nsteps = np.asarray(nsteps)
    bad = ~np.isfinite(yf).all(axis=1)
    if bad.any():
        yf[bad] = np.nan
    return yf, nsteps


# ---------------------------------------------------------------------------------------
# cuda_rodas5p lane: per-thread sparse Rodas5P generated from a JAX RHS. One shared library
# per generated source; symbols ``Rodas5PFwd`` (CPU and CUDA) and ``Rodas5PStep`` (CPU only,
# one attempted step, for the tests).
# ---------------------------------------------------------------------------------------

def register_rodas5p(so_path: str, key: str, platform: str) -> dict:
    """ctypes-load ``so_path`` and register its handlers once. Returns
    ``dict(fwd=target, step=target or None, lib=ctypes.CDLL)``."""
    plat = "cpu" if _PLATFORM.get(platform, "cpu") == "cpu" else "cuda"
    fwd = f"rodas5p_fwd_{key}_{plat}"
    step = f"rodas5p_step_{key}_{plat}" if plat == "cpu" else None
    lib = ctypes.cdll.LoadLibrary(so_path)
    if fwd not in _REGISTERED:
        jax.ffi.register_ffi_target(fwd, jax.ffi.pycapsule(lib.Rodas5PFwd),
                                    platform=_PLATFORM[plat], api_version=1)
        _REGISTERED.add(fwd)
    if step is not None and step not in _REGISTERED:
        jax.ffi.register_ffi_target(step, jax.ffi.pycapsule(lib.Rodas5PStep),
                                    platform=_PLATFORM[plat], api_version=1)
        _REGISTERED.add(step)
    steptan = None              # one-step tangent entry: CPU builds of tangent kernels only
    if plat == "cpu" and hasattr(lib, "Rodas5PStepTan"):
        steptan = f"rodas5p_steptan_{key}_{plat}"
        if steptan not in _REGISTERED:
            jax.ffi.register_ffi_target(steptan, jax.ffi.pycapsule(lib.Rodas5PStepTan),
                                        platform=_PLATFORM[plat], api_version=1)
            _REGISTERED.add(steptan)
    return dict(fwd=fwd, step=step, steptan=steptan, lib=lib)


def call_rodas5p_fwd(target: str, D: int, y0_soa, p_soa, t0, t1, dt0, rtol, atol, tab, group,
                     max_steps: int, block: int = 128, stats: bool = False, real_dtype=jnp.float64):
    """One ``Rodas5PFwd`` call. All arrays SoA / per-trajectory, already float64 (group int32).
    Returns ``(yf[D,n], n_acc[n], n_rej[n], status[n])`` as jax arrays; with ``stats`` (a
    build with safeguard_stats) also ``(counts[9,n] int32, tfirst[n])``. ``real_dtype``: the
    kernel's real type (float32 for a precision="float32" build, whose real inputs are float32 too)."""
    n = int(np.shape(t0)[0])
    out = (jax.ShapeDtypeStruct((int(D), n), real_dtype),
           jax.ShapeDtypeStruct((n,), jnp.int32), jax.ShapeDtypeStruct((n,), jnp.int32),
           jax.ShapeDtypeStruct((n,), jnp.int32))
    if stats:
        out = out + (jax.ShapeDtypeStruct((9, n), jnp.int32),
                     jax.ShapeDtypeStruct((n,), real_dtype))
    call = jax.ffi.ffi_call(target, out, vmap_method="sequential")
    return call(y0_soa, p_soa, t0, t1, dt0, rtol, atol, tab, group,
                max_steps=np.int64(max_steps), block=np.int64(block))


def call_rodas5p_step(target: str, D: int, y_soa, p_soa, t, h, rtol, atol, tab, group):
    """One ``Rodas5PStep`` call (CPU debug entry): one attempted step per column. Returns
    ``(y_next[D,n], err[D,n], enorm[n], ok[n])``."""
    n = int(np.shape(t)[0])
    out = (jax.ShapeDtypeStruct((int(D), n), jnp.float64),
           jax.ShapeDtypeStruct((int(D), n), jnp.float64),
           jax.ShapeDtypeStruct((n,), jnp.float64), jax.ShapeDtypeStruct((n,), jnp.int32))
    call = jax.ffi.ffi_call(target, out, vmap_method="sequential")
    return call(y_soa, p_soa, t, h, rtol, atol, tab, group)


def _save_layout(layout: str, n: int, nsave: int, nsrc: int, dst):
    """The S shape of a save layout ("soa": the kernel's ``[NSAVE * NSRC, n]``; "caller":
    ``(n, NSAVE, NSRC)``) and the ``sdst`` argument: ``dst[n]`` int32 (kernel column i writes
    output row / column ``dst[i]``), or an empty array for the identity."""
    if layout not in ("soa", "caller"):
        raise ValueError(f"layout must be 'soa' or 'caller', got {layout!r}")
    shape = (nsave * nsrc, n) if layout == "soa" else (n, nsave, nsrc)
    sdst = jnp.zeros((0,), jnp.int32) if dst is None else jnp.asarray(dst, jnp.int32)
    if sdst.shape not in ((0,), (n,)):
        raise ValueError(f"dst must have n = {n} entries, got shape {sdst.shape}")
    return shape, sdst


def call_rodas5p_fwd_saves(target: str, D: int, nsrc: int, y0_soa, p_soa, t0, t1, dt0, rtol,
                           atol, tab, group, tsave, srctab, max_steps: int, block: int = 128,
                           src_dtype=jnp.float64, stats: bool = False, dst=None,
                           layout: str = "soa", real_dtype=jnp.float64):
    """``Rodas5PFwd`` of a build with saves (GS_SAVES 1): as :func:`call_rodas5p_fwd` plus
    ``tsave[G, NSAVE]`` and ``srctab[G, NSAVE * NSROW]``. Returns ``(yf[D,n], n_acc[n],
    n_rej[n], status[n], S)`` as jax arrays: S is ``[NSAVE * NSRC, n]`` (the kernel's SoA,
    ``layout="soa"``, the default) or ``(n, NSAVE, NSRC)`` (``layout="caller"``), written by
    the kernel itself. ``dst[n]`` (int32): kernel column i goes to output column (SoA) or row
    (caller) ``dst[i]``; None is the identity."""
    n = int(np.shape(t0)[0])
    nsave = int(np.shape(tsave)[-1])
    sshape, sdst = _save_layout(layout, n, nsave, int(nsrc), dst)
    out = (jax.ShapeDtypeStruct((int(D), n), real_dtype),
           jax.ShapeDtypeStruct((n,), jnp.int32), jax.ShapeDtypeStruct((n,), jnp.int32),
           jax.ShapeDtypeStruct((n,), jnp.int32),
           jax.ShapeDtypeStruct(sshape, src_dtype))
    if stats:
        out = out + (jax.ShapeDtypeStruct((9, n), jnp.int32),
                     jax.ShapeDtypeStruct((n,), real_dtype))
    call = jax.ffi.ffi_call(target, out, vmap_method="sequential")
    return call(y0_soa, p_soa, t0, t1, dt0, rtol, atol, tab, group, tsave, srctab, sdst,
                max_steps=np.int64(max_steps), block=np.int64(block))


def call_rodas5p_fwd_tan(target: str, D: int, nt: int, nsrc: int, inp: dict, max_steps: int,
                         block: int = 128, *, saves: bool, src_dtype=jnp.float64,
                         stats: bool = False, dt_mode: str = "", max_rec: int = 0, dst=None,
                         layout: str = "soa", real_dtype=jnp.float64):
    """``Rodas5PFwd`` of a tangent build (GS_NT = nt): the forward arguments, then
    dy0[NT,D,n], dp[NT,Pw,n], dtab[G,Lw,NT] [, dtsave[G,NSAVE,NT], dsrctab[G,NSAVE*NSROW,NT]],
    dt1[NT,n]; returns the forward outputs, then dyf[NT,D,n] [, dS[NT,NSAVE*NSRC,n]],
    tstatus[NT,n]. With saves, ``layout`` and ``dst`` as in :func:`call_rodas5p_fwd_saves`:
    "caller" gives S ``(n, NSAVE, NSRC)`` and dS ``(NT, n, NSAVE, NSRC)``. ``real_dtype``: the
    kernel's real type (float32 for a precision="float32" forward build with a live mask)."""
    n = int(np.shape(inp["t0"])[0])
    sds = jax.ShapeDtypeStruct
    out = (sds((int(D), n), real_dtype), sds((n,), jnp.int32), sds((n,), jnp.int32),
           sds((n,), jnp.int32))
    args = [inp[k] for k in ("y0", "p", "t0", "t1", "dt0", "rtol", "atol", "tab", "group")]
    if saves:
        nsave = int(np.shape(inp["tsave"])[-1])
        sshape, sdst = _save_layout(layout, n, nsave, int(nsrc), dst)
        out = out + (sds(sshape, src_dtype),)
        args += [inp["tsave"], inp["srctab"], sdst]
        if "live" in inp:                # GS_LIVE builds: the live mask after srctab
            args += [inp["live"]]
    if stats:
        out = out + (sds((9, n), jnp.int32), sds((n,), real_dtype))
    if nt:
        out = out + (sds((int(nt), int(D), n), real_dtype),)
        if saves:       # dS has the dtype of S (float32 with src_dtype="float32"; else the kernel's real type)
            out = out + (sds((int(nt),) + sshape, src_dtype if src_dtype == jnp.float32 else real_dtype),)
        out = out + (sds((int(nt), n), jnp.int32),)
        args += [inp["dy0"], inp["dp"], inp["dtab"]]
        if saves:
            args += [inp["dtsave"], inp["dsrctab"]]
        args += [inp["dt1"]]
    if dt_mode == "record":         # rets: rt, rh, rtn [MAXREC, n] (, sstep [NSAVE, n])
        out = out + tuple(sds((int(max_rec), n), real_dtype) for _ in range(3))
        if saves:
            out = out + (sds((nsave, n), jnp.int32),)
    elif dt_mode == "trace":        # ret: the identity trace [1 + MAXTR * TRW, n] (identity test)
        from gradsolve.cuda._rodas5p_codegen import trace_width
        out = out + (sds((1 + int(max_rec) * trace_width(D, nt), n), real_dtype),)
    elif dt_mode == "replay":       # args: rt, rh, rtn, nrec (, sstep)
        args += [inp["rt"], inp["rh"], inp["rtn"], inp["nrec"]]
        if saves:
            args += [inp["sstep"]]
    call = jax.ffi.ffi_call(target, out, vmap_method="sequential")
    return call(*args, max_steps=np.int64(max_steps), block=np.int64(block))


def call_rodas5p_steptan(target: str, D: int, nt: int, y_soa, p_soa, t, h, tab, group, dy,
                         dp, dtab):
    """``Rodas5PStepTan`` (CPU): ``(y_next[D,n], dy_next[NT,D,n], ok[n], tok[NT,n])``."""
    n = int(np.shape(t)[0])
    sds = jax.ShapeDtypeStruct
    out = (sds((int(D), n), jnp.float64), sds((int(nt), int(D), n), jnp.float64),
           sds((n,), jnp.int32), sds((int(nt), n), jnp.int32))
    call = jax.ffi.ffi_call(target, out, vmap_method="sequential")
    return call(y_soa, p_soa, t, h, tab, group, dy, dp, dtab)
