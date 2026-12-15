"""cuda_rodas5p — per-thread adaptive Rodas5P with a static sparse LU, generated from a JAX RHS.

One thread (GPU) or one loop iteration (CPU build) integrates one trajectory with Rodas5P
(Steinebach 2023, order 5(4), 8 stages). The right-hand side, its sparse Jacobian written into
LU slots, df/dt and a no-pivot sparse LU are emitted as straight-line C from the user's
``f_jax(t, y, p)`` (or ``f_jax(t, y, p, tab)`` with a flat per-group table) and spliced into
``kernels/rodas5p_sparse_template.cu.in`` by :mod:`gradsolve.cuda._rodas5p_codegen`.

Forward only. Reachable by name only: ``dispatch.py`` does not route here.

``device="cpu"`` builds the host FFI target with the system C++ compiler (the CPU validation
path; no nvcc); ``device="cuda"`` builds with nvcc. Two controllers, chosen at build time:
``"gradsolve"`` (exact transcription of ``record_rodas5p``'s host loop) and ``"gravitax"``
(exact transcription of GRAVITAX's ``record_one_k`` + ``controller_adapt`` with the
``make_trial_step_cls`` error norm).

Saves (stage C): with ``build(..., sources=...)`` the kernel evaluates its continuous extension
at per-group save times after each accepted step and writes ``sources(t, y(t), p, s)`` there
(``s`` = the group's srctab row for that save); see :func:`prepare` and :func:`run`.

Exit status per trajectory: 0 reached t1; 1 max_steps attempts exhausted; 2 step-size underflow
(gradsolve controller); 3 reached t1 with a non-finite state; 4 (builds with saves) the solve
succeeded but some save time lies outside [t0, t1] (those entries are NaN).
"""
from __future__ import annotations

import ctypes
import functools
import shutil
import warnings
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from gradsolve.base import SolveResult
from gradsolve.cuda import _build, _ffi_bridge, _lanes
from gradsolve.cuda import _rodas5p_codegen as _cg

name = "cuda_rodas5p"

#: Best-effort CUDA availability for routing and ``supports()``: nvcc on PATH (as cuda_rosenbrock23).
_CUDA_AVAILABLE = shutil.which("nvcc") is not None


def supports(problem) -> bool:
    """Routing check: nvcc is available and the problem is stiff. Whether ``f_jax`` translates is checked
    with the parameters, by :func:``translatable`` (the router falls back when it does not)."""
    return _CUDA_AVAILABLE and bool(getattr(problem, "is_stiff", False))


def translatable(problem, params) -> bool:
    """True when the scalar-program translator accepts ``problem.f_jax`` for these parameters' shape."""
    p = np.asarray(params)
    P = int(p.shape[1]) if p.ndim == 2 else 1
    from gradsolve.cuda import _scalar_ir

    try:
        _scalar_ir.trace_rhs(problem.f_jax, int(problem.dim), P, 0)
    except Exception:  # noqa: BLE001 - any refusal of the translator means: not this lane
        return False
    return True

_STATUS_TEXT = {1: "exhausted max_steps", 2: "step-size underflow", 3: "non-finite final state",
                4: "save time outside the span"}


@dataclass
class Rodas5PHandle:
    """A compiled cuda_rodas5p kernel. ``source`` is the full generated .cu text."""
    gen: _cg.Generated
    device: str
    build_info: dict
    targets: dict
    psi_guard: object = None
    psi_until: object = None
    norm_idx: object = None
    atol_weight: object = None

    @property
    def source(self) -> str:
        return self.gen.source

    @property
    def D(self) -> int:
        return self.gen.D

    @property
    def nt(self) -> int:
        """Forward-sensitivity directions compiled in (0: the forward kernel)."""
        return getattr(self.gen, "nt", 0)

    @property
    def live(self) -> bool:
        """The build takes a live mask over the saves (dead saves: exact zeros, never
        evaluated)."""
        return getattr(self.gen, "live", False)

    @property
    def P(self) -> int:
        return self.gen.P

    @property
    def L(self) -> int:
        return self.gen.L

    @property
    def controller(self) -> str:
        return self.gen.controller

    @property
    def n_slot(self) -> int:
        return self.gen.n_slot

    @property
    def has_saves(self) -> bool:
        return self.gen.nsrc > 0

    @property
    def nsrc(self) -> int:
        return self.gen.nsrc

    @property
    def nsrow(self) -> int:
        return self.gen.nsrow

    @property
    def rhs_fingerprint(self) -> str:
        """Fingerprint of the generated stepping code (see :mod:`gradsolve.cuda._lanes`)."""
        return self.build_info.get("rhs_fingerprint")

    @property
    def residual_check_resolved(self) -> str:
        """The residual test this kernel runs (explicit, or resolved from the lane registry)."""
        return self.build_info.get("residual_check_resolved")

    @property
    def ctrl(self):
        """The step-controller parameter set (None = the controller's default)."""
        return self.build_info.get("ctrl")

    @property
    def lane(self):
        """Name of the validated lane that set the safeguard default, or None."""
        return self.build_info.get("lane")

    @property
    def has_stats(self) -> bool:
        return "#define GS_STATS 1" in self.gen.source

    @property
    def src_dtype(self):
        """dtype of the sources S returned by run (float64 unless built with src_dtype)."""
        sv = self.gen.info.get("saves") or {}
        return jnp.float32 if sv.get("src_dtype") == "float32" else jnp.float64

    @property
    def precision(self) -> str:
        """"float64" (default) or "float32" (the whole kernel in single precision)."""
        return self.gen.info.get("precision", "float64")

    @property
    def real_dtype(self):
        """dtype of the kernel's real inputs and outputs (yf; S unless src_dtype says otherwise)."""
        return jnp.float32 if self.precision == "float32" else jnp.float64

    def dump(self, path) -> str:
        """Write the generated source to ``path``; returns the path."""
        from pathlib import Path
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.source)
        return str(p)

    def prepare(self, y0, params, **kw) -> dict:
        """See :func:`prepare`."""
        return prepare(self, y0, params, **kw)

    def run(self, inputs, **kw):
        """See :func:`run`."""
        return run(self, inputs, **kw)

    def prepare_device(self, y0, params, **kw) -> dict:
        """See :func:`prepare_device`."""
        return prepare_device(self, y0, params, **kw)


_HANDLES: dict = {}


def build(f_jax, D, P, L=0, *, controller="gradsolve", norm_idx=None, psi_guard=None,
          psi_until=None, device="cpu", precision="float64", residual_check=None, pieces=None,
          extra_flags=(), dim_unroll=None, pivot_check="scaled", sources=None,
          src_row=4, force_inline=None, reuse_buffers=False,
          saves_u="stepper", maxrregcount=None, src_dtype="float64",
          dense_prune=None, safeguard_stats=False, residual_stages=None, lu_reciprocal=False,
          ctrl=None, atol_weight=None, tangents=0,
          live=False, record=False, replay=False, mutate=0, fmad=True,
          cpu_threads=False, tan_diag=False, fp_mode=None, tan_errnorm=False,
          shared_primal=False, trace=False, layout="thread", warp_field="matvec",
          fuse_start=False, tan_check="componentwise", tan_field="code", tan_late=False,
          tan_precision="float64", stage_accum=None, norm_window=None, source_only=False,
          start_restart=False) -> Rodas5PHandle:
    """Generate and compile the kernel for ``f_jax`` (cached on source text + build flags).

    ``source_only=True`` returns the generated program (its ``.source`` text and ``.key``) without compiling it;
    every other argument has the same meaning, so the text is exactly what the build would compile.

    ``start_restart=True`` (default False: the generated source is unchanged) makes the gradsolve controller restart the
    step size once per trajectory when an attempt before the first accepted step is not finite: the next step is the
    initial-step estimate of Hairer, Norsett and Wanner (Solving ODEs I, II.4) at the current (t, y); later non-finite
    attempts keep the bounded shrink. Supported for controller="gradsolve", layout="thread", tangents=0 and no
    record / replay / trace (ValueError otherwise). :func:`solve` given a Problem sets it where supported.

    ``psi_guard`` is None (off) or ``(coef, ig2, ir2)``, e.g. ``(0.001, 6, 30)`` for GRAVITAX at
    lmax 12; ``norm_idx`` is the static index list of the gravitax norm (None = all D).
    ``psi_until`` = T (None, the default: source byte-identical; gravitax controller with a
    ``psi_guard`` only): an attempt starting at t >= T leaves the guard term out of the error norm
    (norm = RMS over the norm states; +inf if the guard's two errors are not finite). Part of
    the lane key as a fourth psi_guard entry, so no validated lane matches unless one is registered
    with that T; also in ``build_info["psi_until"]``.
    ``norm_window`` = (idx, T, n[, w]) (None, the default: source byte-identical; gravitax controller with an explicit
    ``norm_idx``): the states idx (outside norm_idx) enter the error norm with the weight 1 / (1 + (t / T)^n) of the
    attempt's start time t (n = 0: a hard cut, weight 1 before T and 0 after), each with the norm states' scale and its
    own atol weight w (default 1); the norm's divisor is unchanged, so the norm states are controlled as without it
    (_rodas5p_codegen.normalize_norm_window / emit_norm_gravitax). Part of the lane key (no validated lane matches);
    also in ``build_info["norm_window"]``.
    ``pieces`` overrides the generated pieces (tests use :func:`_cg.pieces_robertson_stub`).
    ``residual_check`` selects the residual test of the LU safety check:
    "componentwise" (every stage), "normwise", "normwise_cheap" (one normwise
    test, last stage) or "off" (cost diagnostic). DEFAULT None: resolved from the registry of
    validated lanes (:mod:`gradsolve.cuda._lanes`) on the fingerprint of the
    generated stepping code, the controller, ``norm_idx`` and ``psi_guard``; a right-hand side
    without a validated lane gets the every-stage componentwise check. An explicit
    ``residual_check`` or ``residual_stages`` always wins (then no registry lookup; a missing
    ``residual_check`` means "componentwise"). The handle records ``rhs_fingerprint``,
    ``residual_check_resolved`` and ``lane`` (None or the lane name), also in ``build_info``.

    ``ctrl`` (gravitax controller only) parameterises the step controller: None (default) is
    GRAVITAX's CL_CONTROLLER, exactly as before; a dict ``dict(safety, beta_err, beta_prev,
    accept_clip=(lo, hi), reject_clip=(lo, hi), history="accept")`` or a preset name of
    ``_rodas5p_codegen.CTRL_PRESETS`` ("gravitax-cl": CL_CONTROLLER as a parameter set)
    gives factor = safety * (1/err)^beta_err * (1/err_prev)^(-beta_prev), clipped by accept_clip or reject_clip. A ctrl
    is part of the lane key, so it resolves to the every-stage check unless validated.
    ``atol_weight`` (gravitax controller only): None (default, the unweighted norm, source
    unchanged), one weight w_i > 0 per norm state in the order of ``norm_idx`` (None = all D
    states), or GRAVITAX's lane form ``{state: w}`` (unlisted states 1.0); the norm's scale becomes sc_i = atol * w_i + max(|y_i|, |y_next,i|) * rtol. The psi
    term and the residual and pivot checks are unchanged. Part of the lane key.
    ``fmad`` (CUDA build): True (default) compiles with ``--fmad=true``, False with
    ``--fmad=false`` (no multiply-add contracted into an FMA), the reference setting against
    which a latency-mode kernel's step counts are checked.
    The CPU build is contraction-free (``-ffp-contract=off``) in both settings.
    ``trace`` (tangent builds with saves, gravitax controller, serial host loop; the identity test):
    ``run(..., max_rec=M)`` also returns, after tstatus, ``dict(trace=...)``,
    the [1 + M * TRW, n] record of every attempt's input and outputs (layout: _rodas5p_codegen._TRACE_DEFS,
    TRW = trace_width(D, NT)); the CPU build also exports the one-step entry used by :func:`step_saves`.
    Default False: the generated source is byte-identical to a build without the option.
    ``cpu_threads`` (CPU build only): the host handler runs the trajectories on several threads,
    taken one at a time in the prepared order (pass ``order=`` a longest-first permutation so the
    slowest start first); thread count at call time from GRADSOLVE_CPU_THREADS, else
    OMP_NUM_THREADS, else 1. Results are bitwise those of the serial build; the default (False)
    source is byte-identical to the serial build's.
    ``stage_accum="running"`` (per-thread builds, forward and tangent; opt-in; default None leaves the source
    unchanged): each Rosenbrock stage reads the earlier stage vectors once (its argument and its C-sum partial in one pass),
    the stage arguments whose coefficient row extends the previous one by one term (Rodas5P stages 7 and 8) and y_next are
    formed incrementally, in the primal attempt and in the tangent step. Same terms, other association: not bitwise.
    ``tan_precision="float32"`` (per-thread tangent builds with tan_check="off"; opt-in; default "float64"
    leaves the source unchanged): the tangent arithmetic (tangent pieces, stage solves on a float copy of the primal LU,
    dense tangent output, source tangents) in float; the primal, its LU and every input / output stay double.
    "float32_dt64": the same with the time-derivative piece (dfdt_dot, one call per tangent step) in double:
    the massive C_l launch 1's only float overflow is a primal a^-6 factor (~3e50 at early times) in that piece.
    "mixed": every tangent piece in double, the rest as "float32".
    ``tan_late=True`` (per-thread tangent builds, shared_primal allowed; opt-in; default False
    leaves the source unchanged): per-direction start times. :func:`prepare_device` then takes ``tan_start`` (NT,) or
    (NT, n), default -inf: on an accepted step that ends at or before its start time a direction skips its tangent
    step and its state tangent is held at zero (dy0 of that direction is not used); the saves of such steps still
    get the moving-save, table and parameter terms of the source tangent. The primal (y, step counts, S) is bitwise
    that of the build without the option; with every start at -inf so are the tangents (CPU).
    ``tan_check`` / ``tan_field`` (tangent builds; opt-in; defaults "componentwise" / "code" leave the source unchanged;
    ``layout="warp"`` builds take ``tan_check`` only): ``tan_check="last"`` runs the componentwise residual test of the tangent stage solves on
    stage 8 only, ``"off"`` on none (outputs unchanged while no test fails; the tangent status loses its failure
    flags). ``tan_field="matvec"`` forms the tangent stage field as J(t_i) Yd_i + Jd(t_i) Y_i from jac_slots /
    jac_slots_dot and lu_matvec, once per distinct stage time (stages 5-8 share t + h), instead of eight field_dot
    calls; for a right-hand side homogeneous linear in y (checked at build); round-off differences.
    ``fuse_start`` (per-thread builds, forward and tangent; default False, source unchanged): each attempt evaluates the
    right-hand side's primal once at the step start for f, J and df/dt (one generated function) instead of
    three times. CPU results are bitwise those of the default build. Worth it when the right-hand side is
    dominated by libm calls (two of the ten primal evaluations of an attempt are saved).
    ``pivot_check`` is "scaled" (default, |U_kk| >= 1e-12 max_j |M_kj|) or "finite"
    (finite and nonzero only; cost diagnostic). Safeguard failures reject the step and shrink
    h. ``extra_flags`` are appended to the compiler command (e.g.
    ``("-maxrregcount=128",)`` for nvcc); ``dim_unroll=1`` forbids unrolling the stage loops
    over DIM (``#pragma unroll 1``; None, the default, lets the compiler choose).

    ``sources`` turns on the saves (stage C): a JAX function ``sources(t, y, p, s) -> (NSRC,)``
    with ``s`` one srctab row of length ``src_row`` (traced by the scalar translator, e.g.
    GRAVITAX's ``sources_flat`` with ``src_row=4``), or ``"copy"`` for the test stub
    ``out[c] = y[c % D]`` with NSRC = 5. None (default): no saves, the plain kernel.
    ``force_inline`` (CUDA build): ``__forceinline__`` on the attempt function (default off;
    measured ineffective on sm_90). ``reuse_buffers=True`` drops three DIM-long scratch arrays
    from the attempt's frame (same arithmetic; measured no saving on sm_90). ``saves_u``
    (builds with saves): "stepper" (default) or "local" stage-vector layout, see
    :func:`_rodas5p_codegen.generate`. All options keep the arithmetic, so results are
    bitwise equal on CPU.

    Speed options. ``dense_prune`` is ON by default for builds with sources (None; chosen after a GPU
    measurement): the dense output is evaluated only for the state
    components the sources read (the translated IR), with bitwise-equal sources on CPU;
    ``dense_prune=False`` restores the full dense output. Off by default:
    ``maxrregcount=N`` passes ``-maxrregcount=N`` to nvcc (CUDA build only; the CPU build is
    unchanged). Available but measured not to help on the H200 (not recommended):
    ``src_dtype="float32"`` (S stored as float32, cast at the write; no gain) and
    ``dim_unroll=1`` (slower with sources).

    Safeguard diagnostics, off by default: ``safeguard_stats=True`` makes :func:`run` also
    return, per trajectory, the attempts rejected by the residual test by FIRST failing stage
    (8 counts), by the pivot test (1 count) and t of the first residual rejection (NaN if
    none); the integration itself is unchanged. ``residual_stages`` lists the stages (0..7)
    the residual test runs on (default all 8). ``residual_check="normwise_cheap"`` runs one
    normwise test per checked stage (default: the last stage only):
    ||b - M x||_inf <= 1e-9 (||b||_inf + ||M||_inf ||x||_inf).

    Layout (opt-in, spike): ``layout="thread"`` (default) is one thread per trajectory, the source
    unchanged. ``layout="warp"`` runs one warp per trajectory (forward builds, and tangent builds with ``tangents=NT``, where one warp carries the primal and all NT directions): vector work over
    the 32 lanes, the LU factor and solves on lane 0, the step controller on every lane; ``block`` in
    :func:`run` is then the threads per block (whole warps). ``warp_field="matvec"`` (default of the
    warp layout) evaluates the stage field as J(t_i) Y_i with J at the distinct stage times on six
    lanes, for a right-hand side that the build proves homogeneous linear in y (results differ from
    the per-thread kernel at round-off); ``warp_field="code"`` runs the generated field on lane 0
    (any right-hand side, the per-thread kernel's arithmetic). The CPU build runs the same phase code
    as a host emulation of the warp."""
    atol_weight = _cg.normalize_atol_weight(atol_weight, norm_idx, int(D))
    psi_until = _cg.normalize_psi_until(psi_until, controller, psi_guard)
    if pieces is None:
        pieces = _cg.pieces_from_jax(f_jax, int(D), int(P), int(L), lu_reciprocal=lu_reciprocal)
    fp = _lanes.rhs_fingerprint(pieces, D, P, L)
    psi_key = psi_guard if psi_until is None else (*tuple(psi_guard), psi_until)
    norm_window = _cg.normalize_norm_window(norm_window, controller, norm_idx, int(D))
    if norm_window is not None and residual_check is None and residual_stages is None:
        residual_check = "componentwise"  # no validated lane has a windowed norm: the unregistered default, no lookup
    if residual_check is None and residual_stages is None:
        residual_check, residual_stages, lane = _lanes.resolve(fp, controller, norm_idx,
                                                               psi_key, ctrl, atol_weight)
        if lane is not None:     # the lane's recorded cross-checks must hold for these pieces
            bad = _lanes.lookup(fp, controller, norm_idx, psi_key, ctrl,
                                atol_weight).cross_check(pieces)
            if bad:
                raise RuntimeError(f"cuda_rodas5p: lane {lane!r} matched the fingerprint {fp} "
                                   f"but its cross-checks fail: {'; '.join(bad)}")
    else:
        residual_check = "componentwise" if residual_check is None else residual_check
        lane = None
    if sources is None:
        saves = None
    elif isinstance(sources, str):
        if sources != "copy":
            raise ValueError(f"sources must be a JAX function, 'copy' or None, got {sources!r}")
        saves = _cg.save_pieces_copy_stub(5, int(src_row))
    else:
        saves = _cg.save_pieces_from_jax(sources, int(D), int(P), int(src_row))
    warp_linear = None
    if layout == "warp" and warp_field == "matvec":
        if f_jax is None:
            raise ValueError("layout='warp', warp_field='matvec' needs f_jax for its linearity check")
        warp_linear, why = _cg.rhs_linear_in_y(f_jax, int(D), int(P), int(L))
        if not warp_linear:
            raise ValueError(f"warp_field='matvec' needs a right-hand side homogeneous linear in y: {why}; "
                             "use warp_field='code'")
    elif tan_field == "matvec":
        if f_jax is None:
            raise ValueError("tan_field='matvec' needs f_jax for its linearity check")
        warp_linear, why = _cg.rhs_linear_in_y(f_jax, int(D), int(P), int(L))
        if not warp_linear:
            raise ValueError(f"tan_field='matvec' needs a right-hand side homogeneous linear in y: {why}; "
                             "use tan_field='code'")
    tanp = stp = None
    if tangents:            # forward sensitivities: one thread per (k, direction)
        tanp = _cg.tangent_pieces_from_jax(f_jax, int(D), int(P), int(L), pieces)
        if sources is not None:
            stp = (_cg.save_tangent_pieces_copy_stub(saves.nsrc) if isinstance(sources, str)
                   else _cg.save_tangent_pieces_from_jax(sources, int(D), int(P), int(src_row)))
    gen = _cg.generate(pieces, D, P, L, controller=controller, norm_idx=norm_idx,
                       psi_guard=psi_guard, psi_until=psi_until, norm_window=norm_window, residual_check=residual_check,
                       precision=precision, dim_unroll=dim_unroll, pivot_check=pivot_check, saves=saves,
                       force_inline=force_inline, reuse_buffers=reuse_buffers,
                       saves_u=saves_u, src_dtype=src_dtype, dense_prune=dense_prune,
                       safeguard_stats=safeguard_stats, residual_stages=residual_stages,
                       ctrl=ctrl, atol_weight=atol_weight, tangents=int(tangents),
                       tan_pieces=tanp, save_tan_pieces=stp, live=bool(live),
                       dt_mode=("record" if record else "replay" if replay else "trace" if trace else ""),
                       mutate=int(mutate),
                       cpu_threads=bool(cpu_threads) and device == "cpu",
                       tan_diag=bool(tan_diag), fp_mode=fp_mode, tan_errnorm=bool(tan_errnorm),
                       shared_primal=bool(shared_primal), layout=layout, warp_field=warp_field,
                       warp_linear=warp_linear, fuse_start=bool(fuse_start),
                       tan_check=tan_check, tan_field=tan_field, tan_late=bool(tan_late),
                       tan_precision=tan_precision, stage_accum=stage_accum, start_restart=bool(start_restart))
    if source_only:      # the generated program only: no compiler call, no handle, nothing cached
        return gen
    dev = "cpu" if device == "cpu" else "cuda"
    if cpu_threads and dev != "cpu":
        raise ValueError("cpu_threads is an option of the CPU build (device='cpu')")
    if tan_diag and dev != "cpu":
        raise ValueError("tan_diag (tangent residual diagnostic) is an option of the CPU build")
    if fp_mode is not None and dev != "cpu":
        raise ValueError("fp_mode (MXCSR probe / FTZ-DAZ override) is an option of the CPU build")
    if cpu_threads:
        extra_flags = tuple(extra_flags) + ("-pthread",)
    if maxrregcount is not None and dev == "cuda":
        extra_flags = tuple(extra_flags) + (f"-maxrregcount={int(maxrregcount)}",)
    fmad = bool(fmad) if dev == "cuda" else True     # the CPU build has no contraction either way
    hkey = (gen.source, dev, tuple(extra_flags), lane, fmad)
    if hkey in _HANDLES:
        return _HANDLES[hkey]
    info = dict(_build.compile_rodas5p(gen.source, gen.key, dev, extra_flags=tuple(extra_flags),
                                       fmad=fmad))
    n_custom = _custom_rules_inlined(f_jax, D, P, L, sources, src_row)
    if n_custom:
        warnings.warn(f"cuda_rodas5p: {n_custom} custom_jvp / custom_vjp call(s) inlined through "
                      "their primal body (the Jacobian is that of the function as computed)",
                      stacklevel=2)
    if norm_window is not None:
        info["norm_window"] = dict(idx=list(norm_window[0]), T=norm_window[1], n=norm_window[2], w=list(norm_window[3]))
    info.update(psi_until=psi_until, fmad=fmad, rhs_fingerprint=fp, ctrl=_cg.normalize_ctrl(ctrl),
                custom_rules_inlined=n_custom,
                atol_weight=_cg.normalize_atol_weight(atol_weight, norm_idx, int(D)),
                residual_check_resolved=str(residual_check),
                residual_stages_resolved=None if residual_stages is None
                else tuple(int(i) for i in residual_stages), lane=lane)
    import hashlib
    tkey = hashlib.sha1(info["so"].encode()).hexdigest()[:16]
    targets = _ffi_bridge.register_rodas5p(info["so"], tkey, dev)
    h = Rodas5PHandle(gen=gen, device=dev, build_info=info, targets=targets,
                      psi_guard=psi_guard, psi_until=psi_until, norm_idx=norm_idx,
                      atol_weight=_cg.normalize_atol_weight(atol_weight, norm_idx, int(D)))
    _HANDLES[hkey] = h
    return h


def _custom_rules_inlined(f_jax, D, P, L, sources, src_row):
    """How many custom_jvp / custom_vjp calls the right-hand side and the sources inline
    through their primal body (0 when f_jax cannot be traced here, e.g. a stub)."""
    from gradsolve.cuda import _scalar_ir
    n = 0
    try:
        n += len(_scalar_ir.trace_rhs(f_jax, int(D), int(P), int(L)).custom_calls)
        if sources is not None and not isinstance(sources, str):
            sds = jax.ShapeDtypeStruct
            nsrc = int(jax.eval_shape(sources, sds((), jnp.float64), sds((int(D),), jnp.float64),
                                      sds((int(P),), jnp.float64),
                                      sds((int(src_row),), jnp.float64)).shape[0])
            n += len(_scalar_ir.trace_rhs(sources, int(D), int(P), int(src_row),
                                          n_out=nsrc).custom_calls)
    except Exception:          # the primal build itself already traced what it needs
        pass
    return n


def _per_traj(x, n, dtype=np.float64):
    return np.ascontiguousarray(np.broadcast_to(np.asarray(x, dtype=dtype), (n,)))


def _tables(h, n, tab, group):
    """tab[G, L] (or a 1x1 dummy without tables) and group[n] int32. ``group`` indexes the rows
    of tab and, with saves, of the save tables; it is checked against both."""
    group = _per_traj(0 if group is None else group, n, np.int32)
    if h.L > 0:
        if tab is None:
            raise ValueError(f"this kernel reads a table of length {h.L}; pass tab[G, L]")
        tab = np.ascontiguousarray(np.asarray(tab, dtype=np.float64))
        if tab.ndim == 1:
            tab = tab[None, :]
        if tab.shape[1] != h.L:
            raise ValueError(f"tab has rows of length {tab.shape[1]}, the kernel expects {h.L}")
        if group.min(initial=0) < 0 or group.max(initial=0) >= tab.shape[0]:
            raise ValueError(f"group indices must lie in [0, {tab.shape[0] - 1}]")
    else:
        tab = np.zeros((1, 1), dtype=np.float64)
    return tab, group


def _save_tables(h, group, save_times, srctab):
    """tsave[G, NSAVE] (a 1-D save_times is repeated for every group row) and
    srctab[G, NSAVE * NSROW] (also accepted as (G, NSAVE, NSROW))."""
    if save_times is None or srctab is None:
        raise ValueError("this kernel has saves: pass save_times[G, NSAVE] and "
                         "srctab[G, NSAVE * NSROW]")
    st = np.asarray(srctab, dtype=np.float64)
    G = st.shape[0]
    ts = np.asarray(save_times, dtype=np.float64)
    if ts.ndim == 1:
        ts = np.broadcast_to(ts[None, :], (G, ts.shape[0]))
    if ts.ndim != 2 or ts.shape[0] != G:
        raise ValueError(f"save_times must be (NSAVE,) or (G={G}, NSAVE), got {ts.shape}")
    nsave = ts.shape[1]
    st = st.reshape(G, -1)
    if st.shape[1] != nsave * h.nsrow:
        raise ValueError(f"srctab rows have {st.shape[1]} values, expected NSAVE x NSROW = "
                         f"{nsave} x {h.nsrow}")
    if nsave > 1 and np.any(np.diff(ts, axis=1) < 0):
        raise ValueError("save_times must be non-decreasing in every row")
    if group.min(initial=0) < 0 or group.max(initial=0) >= G:
        raise ValueError(f"group indices must lie in [0, {G - 1}] (save-table rows)")
    return np.ascontiguousarray(ts), np.ascontiguousarray(st)


def _on(device):
    return jax.default_device(jax.devices("cpu")[0]) if device == "cpu" else _null()


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def _place_cpu(h, inputs):
    """A CPU handle's inputs on the CPU device (on a GPU host jax's default platform is CUDA, and the
    CPU FFI target is registered for the CPU platform only). A no-op for arrays already there, for
    tracers and for CUDA handles."""
    if h.device != "cpu":
        return inputs
    cpu = jax.devices("cpu")[0]

    def one(v):
        if isinstance(v, jax.core.Tracer) or not isinstance(v, (jax.Array, np.ndarray)):
            return v
        if isinstance(v, jax.Array) and set(v.devices()) == {cpu}:
            return v
        return jax.device_put(v, cpu)
    return {k: one(v) for k, v in inputs.items()}


def _params_soa(h, params, n):
    params = np.asarray(params, dtype=np.float64)
    if params.ndim == 1:
        params = params[:, None] if h.P <= 1 else params[None, :]
    if h.P > 0:
        if params.shape[1] < h.P:
            raise ValueError(f"params has {params.shape[1]} columns, the kernel needs {h.P}")
        return np.ascontiguousarray(np.broadcast_to(params[:, :h.P], (n, h.P)).T)
    return np.zeros((1, n), dtype=np.float64)


def _jax_device(h):
    if h.device == "cpu":
        return jax.devices("cpu")[0]
    gpus = [d for d in jax.devices() if d.platform == "gpu"]
    if not gpus:
        raise RuntimeError("a CUDA build needs a CUDA device visible to jax")
    return gpus[0]


def _order_perm_host(order, k_of_traj, n):
    """Trajectory permutation for ``order``: "k" (default; k-major: stable sort on
    params[:, 0] = ``k_of_traj``, so a cosmology-major input becomes all cosmologies of the
    first k, then the next k, ties in the caller's order), None or "cosmo" (the caller's
    order), or an explicit permutation."""
    if order is None or (isinstance(order, str) and order == "cosmo"):
        return None
    if isinstance(order, str):
        if order != "k":
            raise ValueError(f"order must be 'k', 'cosmo', None or a permutation, got {order!r}")
        return np.argsort(k_of_traj, kind="stable")
    perm = np.asarray(order, dtype=np.int64).reshape(-1)
    if perm.size != n or not np.array_equal(np.sort(perm), np.arange(n)):
        raise ValueError("order must be a permutation of range(n)")
    return perm


def prepare(h: Rodas5PHandle, y0, params, *, rtol, atol, t0, t1, dt0=None, tab=None,
            group=None, save_times=None, srctab=None, order="k") -> dict:
    """Lay the inputs out for the kernel and put them on the handle's device, once.

    ``y0[n, D]`` and ``params[n, P]`` (row = trajectory, as in SolveResult); ``t0, t1, dt0,
    rtol, atol`` scalars or ``(n,)``; ``tab[G, L]`` and ``group[n]`` when the kernel reads
    tables. ``dt0`` defaults to ``(t1 - t0)/100`` (gradsolve controller) or 0.1 (gravitax).
    Returns a dict of jax arrays committed to the device, in the kernel's SoA layout
    (``y0[D, n]``, ``p[max(P,1), n]``, per-trajectory vectors, ``tab[G, max(L,1)]``,
    ``group[n]`` int32), for :func:`run`.

    Builds with saves also need ``save_times`` (``(G, NSAVE)``, one non-decreasing row per
    group, or ``(NSAVE,)`` shared by all groups) and ``srctab`` (``(G, NSAVE * NSROW)`` or
    ``(G, NSAVE, NSROW)``); ``group`` indexes their rows. NSAVE is a run-time size.

    ``order`` (default "k", chosen after a GPU measurement): the trajectories
    run k-major (stable sort on params[:, 0]); None or "cosmo" keeps the caller's order; an
    explicit permutation is also accepted. The inputs are permuted here and :func:`run`
    returns every output in the caller's order (bitwise equal results)."""
    y0 = np.asarray(y0, dtype=np.float64)
    if y0.ndim == 1:
        y0 = y0[None, :]
    n = int(y0.shape[0])
    if y0.shape[1] != h.D:
        raise ValueError(f"y0 has {y0.shape[1]} columns, the kernel has D={h.D}")
    t0a, t1a = _per_traj(t0, n), _per_traj(t1, n)
    if dt0 is None:
        dt0a = (t1a - t0a) / 100.0 if h.controller == "gradsolve" else _per_traj(0.1, n)
    else:
        dt0a = _per_traj(dt0, n)
    tab_a, group_a = _tables(h, n, tab, group)
    host = dict(y0=np.ascontiguousarray(y0.T), p=_params_soa(h, params, n), t0=t0a, t1=t1a,
                dt0=dt0a, rtol=_per_traj(rtol, n), atol=_per_traj(atol, n), tab=tab_a,
                group=group_a)
    if h.has_saves:
        host["tsave"], host["srctab"] = _save_tables(h, group_a, save_times, srctab)
    elif save_times is not None or srctab is not None:
        raise ValueError("this kernel was built without sources=...; it takes no saves")
    perm = _order_perm_host(order, host["p"][0], n)
    if perm is not None:
        for k in ("y0", "p"):
            host[k] = np.ascontiguousarray(host[k][:, perm])
        for k in ("t0", "t1", "dt0", "rtol", "atol", "group"):
            host[k] = np.ascontiguousarray(host[k][perm])
        inv = np.empty(n, dtype=np.int32)
        inv[perm] = np.arange(n, dtype=np.int32)
        host["inv"] = inv
    dev = _jax_device(h)
    return {k: jax.device_put(v, dev) for k, v in host.items()}


def prepare_device(h: Rodas5PHandle, y0, params, *, t0, t1, rtol, atol, dt0=None, tab=None,
                   group=None, save_times=None, srctab=None, debug=False, order="k",
                   dy0=None, dparams=None, dtab=None, dsrctab=None, dtau0=None,
                   dsave_times=None, dt1=None, live=None, tan_start=None) -> dict:
    """:func:`prepare` for inputs that are already JAX arrays on the device: builds the same
    SoA dict for :func:`run` with jnp only (no host copy of any input), so it can run inside a
    caller's ``jax.jit`` (``h`` and the keyword structure static; arrays traced).

    Same arguments and layout rules as :func:`prepare`: ``y0[n, D]``, ``params[n, P]``;
    ``t0, t1, dt0, rtol, atol`` scalars or ``(n,)`` (broadcast); ``tab[G, L]``; ``group[n]``;
    with saves ``save_times`` ``(G, NSAVE)`` or ``(NSAVE,)`` and ``srctab`` ``(G, NSAVE *
    NSROW)`` or ``(G, NSAVE, NSROW)``. ``dt0`` defaults as in :func:`prepare`. The arrays stay
    where they are (pass arrays on the handle's device: CPU arrays for a CPU build).

    Shape checks always run (they are static). Value checks that need a host sync (save rows
    non-decreasing, group indices in range) run only with ``debug=True``, which is therefore
    not usable under ``jax.jit``. ``order`` as in :func:`prepare` (default "k": jnp stable
    argsort on params[:, 0]; None or "cosmo" the caller's order; or a permutation array).

    Called outside a trace (and without debug), the whole assembly runs as one cached executable per handle
    and argument structure instead of some twenty eager operations (per-call overhead). The same
    operations: the arrays are bitwise those of the eager assembly, except the default
    ``dt0 = (t1 - t0) / 100``, which XLA may compile as a multiplication by the reciprocal (within
    1 ULP of the eager division).

    ``tan_start`` (builds with ``tan_late=True`` only): each direction's start time, (NT,) or (NT, n); see :func:`build`."""
    kw = dict(t0=t0, t1=t1, rtol=rtol, atol=atol, dt0=dt0, tab=tab, group=group, save_times=save_times,
              srctab=srctab, dy0=dy0, dparams=dparams, dtab=dtab, dsrctab=dsrctab, dtau0=dtau0,
              dsave_times=dsave_times, dt1=dt1, live=live)
    if tan_start is not None:       # only when given: the jit cache key of the default call stays as before
        kw["tan_start"] = tan_start
    traced_order = not (order is None or isinstance(order, str))
    leaves = [y0, params] + [v for v in kw.values() if v is not None] + ([order] if traced_order else [])
    if debug or any(isinstance(v, jax.core.Tracer) for v in leaves) or not all(_jittable_leaf(v) for v in leaves):
        return _prepare_device_body(h, y0, params, debug=debug, order=order, **kw)
    present = tuple(k for k, v in kw.items() if v is not None)
    fn = _prep_jit(h, present, None if traced_order else order, traced_order)
    args = {k: kw[k] for k in present}
    if traced_order:
        args["order"] = order
    return _place_cpu(h, fn(y0, params, args))


def _jittable_leaf(v) -> bool:
    return isinstance(v, (jax.Array, np.ndarray, np.generic, float, int, bool)) and not isinstance(v, str)


def _prep_jit(h, present: tuple, order_static, traced_order: bool):
    """The cached jitted prepare_device of one handle and argument structure (kept on the handle)."""
    cache = h.__dict__.setdefault("_gs_prep_jit", {})
    key = (present, order_static, traced_order)
    fn = cache.get(key)
    if fn is None:
        def one(y0, params, args):
            a = dict(args)
            order = a.pop("order") if traced_order else order_static
            return _prepare_device_body(h, y0, params, debug=False, order=order, **a)
        fn = cache[key] = jax.jit(one)
    return fn


def _prepare_device_body(h: Rodas5PHandle, y0, params, *, t0, t1, rtol, atol, dt0=None, tab=None,
                         group=None, save_times=None, srctab=None, debug=False, order="k",
                         dy0=None, dparams=None, dtab=None, dsrctab=None, dtau0=None,
                         dsave_times=None, dt1=None, live=None, tan_start=None) -> dict:
    """prepare_device's assembly (eager, or traced by prepare_device's cached jit or by a caller's jit)."""
    f64 = jnp.float64
    y0 = jnp.asarray(y0, f64)
    if y0.ndim == 1:
        y0 = y0[None, :]
    n = int(y0.shape[0])
    if y0.shape[1] != h.D:
        raise ValueError(f"y0 has {y0.shape[1]} columns, the kernel has D={h.D}")

    def per(x, dtype=f64):
        return jnp.broadcast_to(jnp.asarray(x, dtype), (n,))
    t0a, t1a = per(t0), per(t1)
    if dt0 is None:
        dt0a = (t1a - t0a) / 100.0 if h.controller == "gradsolve" else per(0.1)
    else:
        dt0a = per(dt0)
    groupa = per(0 if group is None else group, jnp.int32)
    if h.L > 0:
        if tab is None:
            raise ValueError(f"this kernel reads a table of length {h.L}; pass tab[G, L]")
        taba = jnp.asarray(tab, f64)
        if taba.ndim == 1:
            taba = taba[None, :]
        if taba.shape[1] != h.L:
            raise ValueError(f"tab has rows of length {taba.shape[1]}, the kernel expects {h.L}")
    else:
        taba = jnp.zeros((1, 1), f64)
    pa = jnp.asarray(params, f64)
    if pa.ndim == 1:
        pa = pa[:, None] if h.P <= 1 else pa[None, :]
    if h.P > 0:
        if pa.shape[1] < h.P:
            raise ValueError(f"params has {pa.shape[1]} columns, the kernel needs {h.P}")
        p_soa = jnp.broadcast_to(pa[:, :h.P], (n, h.P)).T
    else:
        p_soa = jnp.zeros((1, n), f64)
    out = dict(y0=y0.T, p=p_soa, t0=t0a, t1=t1a, dt0=dt0a, rtol=per(rtol), atol=per(atol),
               tab=taba, group=groupa)
    if h.has_saves:
        if save_times is None or srctab is None:
            raise ValueError("this kernel has saves: pass save_times[G, NSAVE] and "
                             "srctab[G, NSAVE * NSROW]")
        st = jnp.asarray(srctab, f64)
        G = int(st.shape[0])
        ts = jnp.asarray(save_times, f64)
        if ts.ndim == 1:
            ts = jnp.broadcast_to(ts[None, :], (G, ts.shape[0]))
        if ts.ndim != 2 or ts.shape[0] != G:
            raise ValueError(f"save_times must be (NSAVE,) or (G={G}, NSAVE), got {ts.shape}")
        nsave = int(ts.shape[1])
        st = jnp.reshape(st, (G, -1))
        if st.shape[1] != nsave * h.nsrow:
            raise ValueError(f"srctab rows have {st.shape[1]} values, expected NSAVE x NSROW = "
                             f"{nsave} x {h.nsrow}")
        out["tsave"], out["srctab"] = ts, st
        if h.live:          # GRAVITAX's live mask over the saves; default: every save live
            out["live"] = jnp.ones((G, nsave), jnp.int32) if live is None else \
                jnp.broadcast_to(jnp.asarray(live).astype(jnp.int32), (G, nsave))
        elif live is not None:
            raise ValueError("this kernel was built without live=True; it takes no live mask")
    elif save_times is not None or srctab is not None:
        raise ValueError("this kernel was built without sources=...; it takes no saves")
    if h.nt:
        out.update(_tangent_inputs(h, n, out, dy0, dparams, dtab, dsrctab, dtau0, dsave_times,
                                   dt1, tan_start))
    elif any(x is not None for x in (dy0, dparams, dtab, dsrctab, dtau0, dsave_times, dt1, tan_start)):
        raise ValueError("this kernel was built without tangents=...; it takes no tangents")
    if order is not None and not (isinstance(order, str) and order == "cosmo"):
        if isinstance(order, str):
            if order != "k":
                raise ValueError(f"order must be 'k', 'cosmo', None or a permutation, "
                                 f"got {order!r}")
            perm = jnp.argsort(p_soa[0], stable=True)
        else:
            perm = jnp.asarray(order, jnp.int32)
            if perm.shape != (n,):
                raise ValueError("order must be a permutation of range(n)")
        for k in ("y0", "p"):
            out[k] = out[k][:, perm]
        for k in ("t0", "t1", "dt0", "rtol", "atol", "group"):
            out[k] = out[k][perm]
        for k in ("dy0", "dp", "dt1"):          # tangents: the trajectory axis is the last
            if k in out:
                out[k] = out[k][..., perm]
        out["inv"] = jnp.zeros((n,), jnp.int32).at[perm].set(jnp.arange(n, dtype=jnp.int32))
    if debug:          # host syncs: not for use under jit
        g = np.asarray(groupa)
        rows = [taba.shape[0]] if h.L > 0 else []
        if h.has_saves:
            rows.append(G)
            tsn = np.asarray(out["tsave"])
            if nsave > 1 and np.any(np.diff(tsn, axis=1) < 0):
                raise ValueError("save_times must be non-decreasing in every row")
        for r in rows:
            if g.min(initial=0) < 0 or g.max(initial=0) >= r:
                raise ValueError(f"group indices must lie in [0, {r - 1}]")
    return _place_cpu(h, out)


def run(h: Rodas5PHandle, inputs: dict, *, max_steps=50000, block=128, raw=False,
        max_rec=None):
    """The kernel call alone: ``inputs`` from :func:`prepare` (device arrays, SoA). Returns
    jax arrays ``(yf[D, n], n_acc[n], n_rej[n], status[n])`` on the device, with no host
    transfer; call ``.block_until_ready()`` before stopping a timer. Status: 0 reached t1;
    1 max_steps attempts exhausted; 2 step-size underflow (gradsolve controller only);
    3 reached t1 with a non-finite state; 4 save time outside [t0, t1] (builds with saves).
    Builds with safeguard_stats append ``counts`` (n, 9) int32 (attempts rejected by the
    residual test with first failing stage 1..8 in columns 0..7, by the pivot test in column 8)
    and ``t_first_residual`` (n,) (NaN where the residual test never fired).
    ``inputs`` may also come from :func:`prepare_device`; ``run`` is jit-able (shapes and the
    ``max_steps`` / ``block`` attributes are static). Inputs prepared with ``order=...`` are
    integrated in that order and every output is returned in the caller's order.

    Builds with saves return a fifth array, the sources ``S`` as ``(n, NSAVE, NSRC)``. The
    kernel writes S in that layout and in the caller's order itself, so S exists once on the
    device (no gather, no transpose). ``raw=True`` returns the kernel's SoA ``[NSAVE * NSRC, n]``
    instead (in the caller's order when ``inputs`` carry ``inv``, else in the kernel's). An
    ``order`` given to prepare must be a permutation of range(n): output rows no trajectory maps
    to would hold uninitialised memory."""
    inputs = _place_cpu(h, inputs)
    s = _run_spec(h)
    max_rec = int(max_steps if max_rec is None else max_rec)
    vals = inputs.values()
    if s.dt_mode or any(isinstance(v, jax.core.Tracer) for v in vals) or \
            not all(isinstance(v, (jax.Array, np.ndarray)) for v in vals):
        # already traced by the caller, an oracle (record / replay / trace) build, or non-array inputs: as before
        return _run_body(s, inputs, int(max_steps), int(block), bool(raw), max_rec)
    with _on(s.device):
        return _run_jit(s, int(max_steps), int(block), bool(raw), max_rec)(inputs)


class _RunSpec(NamedTuple):
    """What run() reads from a handle: hashable, holds no reference to the handle (keys the jit cache)."""
    fwd: str
    D: int
    nsrc: int
    nt: int
    live: bool
    has_saves: bool
    has_stats: bool
    precision: str
    src_dtype: object
    dt_mode: str
    device: str
    real_dtype: object


def _run_spec(h) -> _RunSpec:
    """The handle's _RunSpec, computed once per handle (has_stats searches the whole source text)."""
    s = h.__dict__.get("_gs_run_spec")
    if s is None or s.fwd != h.targets["fwd"]:
        s = _RunSpec(fwd=h.targets["fwd"], D=int(h.D), nsrc=int(h.nsrc), nt=int(h.nt), live=bool(h.live),
                     has_saves=bool(h.has_saves), has_stats=bool(h.has_stats), precision=h.precision,
                     src_dtype=h.src_dtype, dt_mode=getattr(h.gen, "dt_mode", "") or "", device=h.device,
                     real_dtype=h.real_dtype)
        h.__dict__["_gs_run_spec"] = s
    return s


@functools.lru_cache(maxsize=None)
def _run_jit(s: _RunSpec, max_steps: int, block: int, raw: bool, max_rec: int):
    """One executable per (kernel, static call settings) for run(): the kernel call and the order= un-permutation
    (four gathers, each several eager ops) in one dispatch instead of about 21 per launch. The same operations, so
    the outputs are bitwise those of the eager path (P(k) per-call overhead)."""
    return jax.jit(functools.partial(_run_body, s, max_steps=max_steps, block=block, raw=raw, max_rec=max_rec))


def _run_body(s: _RunSpec, inputs: dict, max_steps: int, block: int, raw: bool, max_rec: int):
    """run() after input placement: the kernel call and the un-permutation (eager or traced)."""
    if s.precision == "float32":     # the float32 kernel reads float32 buffers: cast on the device
        inputs = {k: (v.astype(jnp.float32) if getattr(v, "dtype", None) == jnp.float64 else v)
                  for k, v in inputs.items()}
    inv = inputs.get("inv")          # set by prepare(..., order=...): undo the permutation
    stats = s.has_stats
    if s.nt or s.live:
        return _run_tan(s, inputs, inv, max_steps, block, raw, max_rec)
    with _on(s.device):
        if not s.has_saves:
            out = _ffi_bridge.call_rodas5p_fwd(
                s.fwd, s.D, inputs["y0"], inputs["p"], inputs["t0"], inputs["t1"],
                inputs["dt0"], inputs["rtol"], inputs["atol"], inputs["tab"], inputs["group"],
                int(max_steps), int(block), stats=stats,
                **({"real_dtype": jnp.float32} if s.precision == "float32" else {}))
            yf, na, nr, st = out[:4]
            extra = ()
        else:
            out = _ffi_bridge.call_rodas5p_fwd_saves(
                s.fwd, s.D, s.nsrc, inputs["y0"], inputs["p"], inputs["t0"],
                inputs["t1"], inputs["dt0"], inputs["rtol"], inputs["atol"], inputs["tab"],
                inputs["group"], inputs["tsave"], inputs["srctab"], int(max_steps),
                int(block), src_dtype=s.src_dtype, stats=stats, dst=_dst(inv),
                layout="soa" if raw else "caller",
                **({"real_dtype": jnp.float32} if s.precision == "float32" else {}))
            yf, na, nr, st, S = out[:5]
            extra = (S,)
        if inv is not None:
            yf, na, nr, st = yf[:, inv], na[inv], nr[inv], st[inv]
        if stats:
            cnt, tf = out[-2], out[-1]
            if inv is not None:
                cnt, tf = cnt[:, inv], tf[inv]
            extra = extra + (cnt.T, tf)      # counts (n, 9): 8 residual stages, pivot
        return (yf, na, nr, st) + extra


def solve(handle_or_problem, y0, params, *, rtol, atol, t0=None, t1=None, dt0=None,
          max_steps=50000, tab=None, group=None, device="cpu", block=128, check=True,
          controller="gradsolve", save_times=None, srctab=None, order="k",
          **build_kw) -> SolveResult:
    """Forward ensemble solve. ``y0[n, D]``, ``params[n, P]``; ``t0, t1, dt0, rtol, atol`` are
    scalars or per-trajectory arrays (broadcast). ``handle_or_problem`` is a handle from
    :func:`build` or a Problem (then the kernel is built from ``problem.f_jax`` with
    ``controller`` and ``build_kw``, and t0/t1 default to the problem's; this route sets ``start_restart=True``
    where :func:`build` supports it, unless ``build_kw`` says otherwise). ``dt0`` defaults to
    ``(t1 - t0)/100`` for the gradsolve controller and 0.1 for gravitax. With ``check=True`` a
    nonzero status raises ``RuntimeError`` naming the trajectories; the status array is always
    returned in ``SolveResult.status``. Host arrays in and out; for timing the kernel alone use
    :func:`prepare` once and then :func:`run`. Builds with saves take ``save_times`` and
    ``srctab`` (see :func:`prepare`) and return the sources as ``SolveResult.sources``,
    ``(n, NSAVE, NSRC)``. ``order`` as in :func:`prepare` (default "k"; outputs always in the
    caller's order).

    If the right-hand side is only continuous in t, for example a table with linear
    interpolation, the error estimate is not reliable across a kink and the step sequence near it
    depends on rounding: the result can miss the requested tolerance, and two builds (CPU and
    CUDA) can end further apart than it. When the result must meet the tolerance, stop the
    integration at the kink times and restart from there."""
    y0 = np.asarray(y0, dtype=np.float64)
    if y0.ndim == 1:
        y0 = y0[None, :]
    n = int(y0.shape[0])
    if isinstance(handle_or_problem, Rodas5PHandle):
        h = handle_or_problem
        if t0 is None or t1 is None:
            raise ValueError("solve(handle, ...) needs t0 and t1")
    else:
        prob = handle_or_problem
        P = int(np.asarray(params).reshape(n, -1).shape[1]) if np.size(params) else 0
        if (controller == "gradsolve" and build_kw.get("layout", "thread") == "thread" and not build_kw.get("tangents")
                and not (build_kw.get("record") or build_kw.get("replay") or build_kw.get("trace"))):
            build_kw.setdefault("start_restart", True)   # the convenience route: the restart where it is supported
        h = build(prob.f_jax, prob.dim, P, 0, controller=controller, device=device, **build_kw)
        t0 = prob.t0 if t0 is None else t0
        t1 = prob.t1 if t1 is None else t1
    inp = prepare(h, y0, params, rtol=rtol, atol=atol, t0=t0, t1=t1, dt0=dt0, tab=tab,
                  group=group, save_times=save_times, srctab=srctab, order=order)
    out = run(h, inp, max_steps=max_steps, block=block)
    yf, na, nr, st = out[:4]
    yf = np.ascontiguousarray(np.asarray(yf).T)
    na, nr, st = (np.asarray(na).astype(np.int64), np.asarray(nr).astype(np.int64),
                  np.asarray(st).astype(np.int64))
    if check and np.any(st != 0):
        bad = np.nonzero(st != 0)[0]
        desc = ", ".join(f"{i} ({_STATUS_TEXT.get(int(st[i]), st[i])})" for i in bad[:10])
        raise RuntimeError(f"cuda_rodas5p: {bad.size} of {n} trajectories did not finish: {desc}"
                           + (" ..." if bad.size > 10 else ""))
    res = SolveResult(y_final=yf, accepted_steps=na, rejected_steps=nr, solver=name, status=st)
    if h.has_saves:
        res.sources = np.asarray(out[4])
    if h.has_stats:
        cnt, tf = np.asarray(out[-2]), np.asarray(out[-1])
        res.safeguard_stats = dict(residual_by_stage=cnt[:, :8], pivot=cnt[:, 8],
                                   t_first_residual=tf)
    return res


def _float64_only(h, what):
    if h.precision != "float64":
        raise NotImplementedError(f"{what}: a CPU test entry of the float64 kernel (this build is {h.precision})")


def step(h: Rodas5PHandle, y, params, t, dt, *, rtol, atol, tab=None, group=None):
    """One attempted step per row (CPU build only): returns ``(y_next[n,D], err[n,D],
    enorm[n], ok[n])`` where ``enorm`` is the compiled controller's scaled error norm and
    ``ok`` the stepper's flag (gradsolve: LU check passed and everything finite; gravitax: LU
    check passed)."""
    _float64_only(h, "step")
    if h.targets.get("step") is None:
        raise ValueError("the one-step entry exists in the CPU build only")
    y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    n = y.shape[0]
    tab_a, group_a = _tables(h, n, tab, group)
    with _on("cpu"):
        yn, er, en, ok = _ffi_bridge.call_rodas5p_step(
            h.targets["step"], h.D, jnp.asarray(np.ascontiguousarray(y.T)),
            jnp.asarray(_params_soa(h, params, n)), jnp.asarray(_per_traj(t, n)),
            jnp.asarray(_per_traj(dt, n)), jnp.asarray(_per_traj(rtol, n)),
            jnp.asarray(_per_traj(atol, n)), jnp.asarray(tab_a), jnp.asarray(group_a))
        return (np.asarray(yn).T.copy(), np.asarray(er).T.copy(), np.asarray(en).copy(),
                np.asarray(ok).astype(bool))


def _tangent_inputs(h, n, out, dy0, dparams, dtab, dsrctab, dtau0, dsave_times, dt1, tan_start=None):
    """Kernel layouts of the tangent inputs; a missing input is zeros.
    Per trajectory dy0[NT, D, n], dp[NT, Pw, n], dt1[NT, n]; interleaved per group
    dtab[G, Lw, NT], dtsave[G, NSAVE, NT], dsrctab[G, NSAVE * NSROW, NT]."""
    f64, NT = jnp.float64, h.nt

    def per_traj(x, width, name):
        if x is None:
            return jnp.zeros((NT, width, n), f64)
        a = jnp.asarray(x, f64)
        if a.shape != (NT, n, width):
            raise ValueError(f"{name} must be (NT={NT}, n={n}, {width}), got {a.shape}")
        return jnp.transpose(a, (0, 2, 1))
    res = dict(dy0=per_traj(dy0, h.D, "dy0"),
               dp=per_traj(None if dparams is None else jnp.asarray(dparams, f64)[..., :h.P],
                           h.P, "dparams") if h.P > 0 else jnp.zeros((NT, 1, n), f64))
    if getattr(h.gen, "tan_late", False):     # tan_late: column P of dp is the direction's start time
        st = jnp.full((NT, n), -jnp.inf, f64) if tan_start is None else jnp.asarray(tan_start, f64)
        if st.ndim == 1:
            st = st[:, None]
        st = jnp.broadcast_to(st, (NT, n))
        base = res["dp"] if h.P > 0 else jnp.zeros((NT, 0, n), f64)
        res["dp"] = jnp.concatenate([base, st[:, None, :]], axis=1)
    elif tan_start is not None:
        raise ValueError("tan_start needs a build with tan_late=True")
    G, Lw = out["tab"].shape
    if dtab is None or h.L == 0:
        res["dtab"] = jnp.zeros((G, Lw, NT), f64)
    else:
        a = jnp.asarray(dtab, f64)
        if a.shape != (NT, G, h.L):
            raise ValueError(f"dtab must be (NT={NT}, G={G}, L={h.L}), got {a.shape}")
        res["dtab"] = jnp.transpose(a, (1, 2, 0))
    res["dt1"] = jnp.zeros((NT, n), f64) if dt1 is None else \
        jnp.broadcast_to(jnp.asarray(dt1, f64), (NT, n))
    if h.has_saves:
        Gs, nsave = out["tsave"].shape
        if dsave_times is not None:
            ts = jnp.broadcast_to(jnp.asarray(dsave_times, f64), (NT, Gs, nsave))
        elif dtau0 is not None:          # tau_j = tau0(theta) - chi_j: every save moves by tau0dot
            ts = jnp.broadcast_to(jnp.asarray(dtau0, f64)[:, :, None], (NT, Gs, nsave))
        else:
            ts = jnp.zeros((NT, Gs, nsave), f64)
        res["dtsave"] = jnp.transpose(ts, (1, 2, 0))
        if dsrctab is None:
            res["dsrctab"] = jnp.zeros((Gs, nsave * h.nsrow, NT), f64)
        else:
            a = jnp.reshape(jnp.asarray(dsrctab, f64), (NT, Gs, nsave * h.nsrow))
            res["dsrctab"] = jnp.transpose(a, (1, 2, 0))
    elif any(x is not None for x in (dsrctab, dtau0, dsave_times)):
        raise ValueError("this kernel has no saves: dsrctab, dtau0, dsave_times do not apply")
    return res


def _dst(inv):
    """The kernel's write map for saved outputs, from prepare's ``inv`` (``inv[c]`` = the kernel
    column of caller trajectory c): ``dst[i]`` = the caller index of kernel column i, so
    ``dst[inv[c]] = c``. None without a permutation (the identity)."""
    if inv is None:
        return None
    n = inv.shape[0]
    return jnp.zeros((n,), jnp.int32).at[inv].set(jnp.arange(n, dtype=jnp.int32))


def _run_tan(h, inputs, inv, max_steps, block, raw, max_rec=0):   # h: a _RunSpec
    """run() of a tangent build: today's outputs, then dyf (NT, n, D), [dS (NT, n, NSAVE,
    NSRC)] and tstatus (NT, n) (0 ok, 1 a tangent solve failed the residual test, 2 a
    non-finite tangent), in the caller's order (raw=True: S and dS in the kernel's SoA). The
    kernel writes S and dS in their returned layout and order itself (see run)."""
    stats, saves = h.has_stats, h.has_saves
    with _on(h.device):
        mode = h.dt_mode
        if mode and inv is not None:
            raise ValueError("record / replay builds run in the caller's order: prepare with "
                             "order='cosmo'")
        out = _ffi_bridge.call_rodas5p_fwd_tan(
            h.fwd, h.D, h.nt, h.nsrc if saves else 0, inputs, max_steps, block,
            saves=saves, src_dtype=h.src_dtype if saves else jnp.float64, stats=stats,
            dt_mode=mode, max_rec=max_rec, dst=_dst(inv) if saves else None,
            layout="soa" if raw else "caller", real_dtype=h.real_dtype)
        yf, na, nr, st = out[:4]
        i = 4
        extra = ()
        if saves:
            S = out[i]
            i += 1
            extra = (S,)
        if stats:
            cnt, tf = out[i], out[i + 1]
            i += 2
            if inv is not None:
                cnt, tf = cnt[:, inv], tf[inv]
            extra = extra + (cnt.T, tf)
        if inv is not None:
            yf, na, nr, st = yf[:, inv], na[inv], nr[inv], st[inv]
        if not h.nt:                     # a forward build with a live mask
            return (yf, na, nr, st) + extra
        dyf = out[i]
        i += 1
        if saves:
            dS = out[i]
            i += 1
        tst = out[i]
        i += 1
        rec = tuple(out[i:])             # record builds: rt, rh, rtn [MAXREC, n] (, sstep)
        if inv is not None:
            dyf, tst = dyf[:, :, inv], tst[:, inv]
        tan = (jnp.transpose(dyf, (0, 2, 1)),)
        if saves:
            tan = tan + (dS,)
        if mode == "record":
            names = ("rt", "rh", "rtn", "sstep")[:len(rec)]
            return (yf, na, nr, st) + extra + tan + (tst, dict(zip(names, rec), nrec=na))
        if mode == "trace":              # the identity trace [1 + MAXTR * TRW, n] (run(max_rec=MAXTR))
            return (yf, na, nr, st) + extra + tan + (tst, dict(trace=rec[0], max_trace=int(max_rec)))
        return (yf, na, nr, st) + extra + tan + (tst,)


def run_replay(h: Rodas5PHandle, inputs: dict, rec: dict, *, block=128, raw=False):
    """The frozen-mesh replay of a replay build (used by the frozen-mesh oracle tests): the accepted steps and
    the save-to-step assignment ``rec`` returned by a record build's :func:`run` on the same
    trajectories (both prepared with order='cosmo'). No controller, no rejection; saves are
    evaluated with their assigned step's polynomial (extrapolated when a perturbed save time
    leaves the step); y_final is the last step's polynomial at the passed t1."""
    if getattr(h.gen, "dt_mode", "") != "replay":
        raise ValueError("run_replay needs a build with replay=True")
    inp = dict(inputs, rt=rec["rt"], rh=rec["rh"], rtn=rec["rtn"],
               nrec=jnp.asarray(rec["nrec"], jnp.int32))
    if h.has_saves:
        inp["sstep"] = jnp.asarray(rec["sstep"], jnp.int32)
    return _run_tan(_run_spec(h), inp, inputs.get("inv"), int(np.shape(rec["rt"])[0]), int(block), raw)


def step_tan(h: Rodas5PHandle, y, params, t, dt, dy, dparams=None, *, tab=None, dtab=None,
             group=None):
    """One attempted step per row and its tangent along each direction, as if accepted (CPU
    build of a tangent kernel only): ``(y_next[n, D], dy_next[NT, n, D], ok[n], tok[NT, n])``
    with ``dy[NT, n, D]``, ``dparams[NT, n, P]``, ``dtab[NT, G, L]``."""
    if h.targets.get("steptan") is None:
        raise ValueError("the one-step tangent entry exists in the CPU build of a tangent kernel")
    y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    n, NT = y.shape[0], h.nt
    tab_a, group_a = _tables(h, n, tab, group)
    dy = np.asarray(dy, np.float64).reshape(NT, n, h.D)
    Pw = max(h.P, 1)
    dp = np.zeros((NT, Pw, n)) if (dparams is None or h.P == 0) else \
        np.transpose(np.asarray(dparams, np.float64)[..., :h.P], (0, 2, 1))
    G, Lw = tab_a.shape
    dtb = np.zeros((G, Lw, NT)) if (dtab is None or h.L == 0) else \
        np.transpose(np.asarray(dtab, np.float64).reshape(NT, G, h.L), (1, 2, 0))
    with _on("cpu"):
        yn, dyn, ok, tok = _ffi_bridge.call_rodas5p_steptan(
            h.targets["steptan"], h.D, NT, jnp.asarray(np.ascontiguousarray(y.T)),
            jnp.asarray(_params_soa(h, params, n)), jnp.asarray(_per_traj(t, n)),
            jnp.asarray(_per_traj(dt, n)), jnp.asarray(tab_a), jnp.asarray(group_a),
            jnp.asarray(np.ascontiguousarray(np.transpose(dy, (0, 2, 1)))),
            jnp.asarray(np.ascontiguousarray(dp)), jnp.asarray(np.ascontiguousarray(dtb)))
        return (np.asarray(yn).T.copy(), np.transpose(np.asarray(dyn), (0, 2, 1)).copy(),
                np.asarray(ok).astype(bool), np.asarray(tok).astype(bool))


def step_saves(h: Rodas5PHandle, y, p, tab, t, h_step, tn, rtol, atol, *, yd, pd, tabd, ts, srow, live, tsd,
               srowd, ptr0, pend0, pend1, accept=True, mxcsr=None):
    """One attempt of ONE trajectory from (t, y) with step ``h_step``, as the kernel's TrajStepper::attempt,
    and (``accept``) the accepted step's tangent along every direction and the saves it contains, as
    accept_tan_dir, from the trace's save pointers (CPU build of a ``trace=True`` tangent build; the identity
    test). ``y`` (D,), ``p`` (P,), ``tab`` the trajectory's table row (L,), ``yd``
    (NT, D), ``pd`` (NT, P); ``tabd`` the group's interleaved tangent table row (L * NT,), ``ts`` (NSAVE,),
    ``srow`` (NSAVE * NSROW,), ``live`` (NSAVE,) int32, ``tsd`` (NSAVE * NT,), ``srowd`` (NSAVE * NSROW * NT,).
    ``mxcsr`` (x86-64): run under that MXCSR (the floating-point environment the trace recorded for the attempt,
    row 11) and restore the caller's; None runs under the calling thread's. Returns dict(ynew, err, enorm, ok,
    ydn (NT, D), tcode (NT,), S (NSAVE, NSRC), dS (NT, NSAVE, NSRC), ptr, pend0, mxcsr (the MXCSR it ran under,
    -1 off x86-64)); only the saves this step writes are meaningful in S and dS."""
    if h.device != "cpu" or getattr(h.gen, "dt_mode", "") != "trace":
        raise ValueError("step_saves needs the CPU build of a trace=True tangent build")
    fn = h.targets["lib"].gs_rodas5p_step_saves
    dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    d, i = ctypes.c_double, ctypes.c_int
    fn.argtypes = [dp, dp, dp, d, d, d, d, d, dp, dp, dp, dp, dp, ip, i, dp, dp, i, i, i, i,
                   dp, dp, dp, ip, dp, ip, dp, dp, ip, i, ip]
    fn.restype = ctypes.c_int
    D, NT, nsrc = h.D, h.nt, h.nsrc

    def c64(x, n=None):
        a = np.ascontiguousarray(np.asarray(x, dtype=np.float64).ravel())
        if n is not None and a.size < n:
            a = np.concatenate([a, np.zeros(n - a.size)])
        return a
    yv, pv, tv = c64(y), c64(p, 1), c64(tab, 1)
    ydv, pdv = c64(yd), c64(np.asarray(pd, dtype=np.float64).reshape(NT, -1)[:, :max(h.P, 1)]
                            if h.P > 0 else np.zeros((NT, 1)))
    tdv, tsv, srv, tsdv, srdv = c64(tabd, 1), c64(ts), c64(srow), c64(tsd), c64(srowd)
    lv = np.ascontiguousarray(np.asarray(live, dtype=np.int32).ravel())
    nsave = int(tsv.size)
    out = dict(ynew=np.zeros(D), err=np.zeros(D), enorm=np.zeros(1), ok=np.zeros(1, np.int32),
               ydn=np.zeros(NT * D), tcode=np.zeros(NT, np.int32), S=np.full(nsave * nsrc, np.nan),
               dS=np.full(NT * nsave * nsrc, np.nan), ptr=np.zeros(2, np.int32), csr=np.zeros(1, np.int32))

    def P(a, t):
        return a.ctypes.data_as(t)
    fn(P(yv, dp), P(pv, dp), P(tv, dp), float(t), float(h_step), float(tn), float(rtol), float(atol),
       P(ydv, dp), P(pdv, dp), P(tdv, dp), P(tsv, dp), P(srv, dp), P(lv, ip), nsave, P(tsdv, dp), P(srdv, dp),
       int(ptr0), int(pend0), int(pend1), 1 if accept else 0, P(out["ynew"], dp), P(out["err"], dp),
       P(out["enorm"], dp), P(out["ok"], ip), P(out["ydn"], dp), P(out["tcode"], ip), P(out["S"], dp),
       P(out["dS"], dp), P(out["ptr"], ip), -1 if mxcsr is None else int(mxcsr), P(out["csr"], ip))
    return dict(ynew=out["ynew"], err=out["err"], enorm=float(out["enorm"][0]), ok=int(out["ok"][0]),
                ydn=out["ydn"].reshape(NT, D), tcode=out["tcode"], S=out["S"].reshape(nsave, nsrc),
                dS=out["dS"].reshape(NT, nsave, nsrc), ptr=int(out["ptr"][0]), pend0=int(out["ptr"][1]),
                mxcsr=int(out["csr"][0]))


def ctrl_sequence(h: Rodas5PHandle, errs, oks=None, *, t0, t1, dt0, max_steps):
    """Drive the compiled controller with a prescribed sequence of scaled errors (CPU build).

    Attempt m sees ``errs[m]`` and finiteness flag ``oks[m]`` (the last entry repeats). Returns
    a dict with per-attempt arrays ``t, h, keep, dt_next, hist0, hist1`` and the totals
    ``n_acc, n_rej, status``. History: gradsolve (err_prev, accepted_any); gravitax
    (prev_inv, prev_prev_inv), each after the attempt's decision."""
    _float64_only(h, "ctrl_sequence")
    if h.device != "cpu":
        raise ValueError("ctrl_sequence needs the CPU build")
    lib = h.targets["lib"]
    fn = lib.gs_rodas5p_ctrl_seq
    dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    fn.argtypes = [dp, ip, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                   ctypes.c_int, dp, dp, ip, dp, dp, dp, ctypes.c_int, ip]
    fn.restype = ctypes.c_int
    e = np.ascontiguousarray(np.asarray(errs, dtype=np.float64))
    o = np.ascontiguousarray(np.ones(e.size, np.int32) if oks is None
                             else np.asarray(oks, dtype=np.int32))
    cap = int(max_steps)
    out = {k: np.zeros(cap, np.float64) for k in ("t", "h", "dt_next", "hist0", "hist1")}
    keep = np.zeros(cap, np.int32)
    cnt = np.zeros(4, np.int32)

    def P(a, t):
        return a.ctypes.data_as(t)
    fn(P(e, dp), P(o, ip), int(e.size), float(t0), float(t1), float(dt0), int(max_steps),
       P(out["t"], dp), P(out["h"], dp), P(keep, ip), P(out["dt_next"], dp), P(out["hist0"], dp),
       P(out["hist1"], dp), cap, P(cnt, ip))
    m = int(cnt[3])
    res = {k: v[:m].copy() for k, v in out.items()}
    res["keep"] = keep[:m].astype(bool)
    res.update(n_acc=int(cnt[0]), n_rej=int(cnt[1]), status=int(cnt[2]), n_attempts=m)
    return res


def dense_one(h: Rodas5PHandle, y, params, t, dt, thetas, *, tab_row=None):
    """One attempted step from ``(t, y)`` with step ``dt`` (CPU build), then the kernel's
    continuous extension at ``thetas``: returns ``(ys[len(thetas), D], y_next[D], ok)``.
    ``tab_row`` is this trajectory's table row when the kernel reads tables. A build with
    dense_prune (the default with sources) fills only the components the sources read (the
    others stay 0); build with ``dense_prune=False`` for the full dense output."""
    _float64_only(h, "dense_one")
    if h.device != "cpu" or not h.has_saves:
        raise ValueError("dense_one needs the CPU build of a kernel with saves (sources=...)")
    fn = h.targets["lib"].gs_rodas5p_dense_one
    dp = ctypes.POINTER(ctypes.c_double)
    fn.argtypes = [dp, dp, dp, ctypes.c_double, ctypes.c_double, dp, ctypes.c_int, dp, dp]
    fn.restype = ctypes.c_int
    y = np.ascontiguousarray(np.asarray(y, dtype=np.float64).reshape(h.D))
    p = np.ascontiguousarray(np.asarray(params, dtype=np.float64).reshape(-1))
    if p.size == 0:
        p = np.zeros(1)
    tb = np.zeros(1) if tab_row is None else np.ascontiguousarray(np.asarray(tab_row, np.float64))
    th = np.ascontiguousarray(np.asarray(thetas, dtype=np.float64).reshape(-1))
    out = np.zeros((th.size, h.D))
    yn = np.zeros(h.D)
    ok = fn(y.ctypes.data_as(dp), p.ctypes.data_as(dp), tb.ctypes.data_as(dp), float(t),
            float(dt), th.ctypes.data_as(dp), int(th.size), out.ctypes.data_as(dp),
            yn.ctypes.data_as(dp))
    return out, yn, bool(ok)
