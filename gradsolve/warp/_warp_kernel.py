"""General-field fused adaptive Tsit5 Warp kernel factory.

Module-internal kernel factory (leading underscore) — not public API; consumed by
``warp_ode.py``, not imported directly by users.

One kernel factory that, per ``(field_key, D, precision)``, builds an adaptive-Tsit5
kernel closing over (a) a concrete field ``@wp.func`` at the precision's scalar type and
(b) the fixed-length vector type ``wp.types.vector(length=D, dtype=wp_scalar)``.

WHY THIS MODULE EXISTS SEPARATELY FROM ``warp_ode.py`` (the structural decision):
  Warp 1.14 evaluates kernel/func annotations as LIVE objects
  (``inspect.get_annotations(eval_str=True, locals=closure_vars)``) and only resolves
  closure vars that the function body *references*. Under ``from __future__ import
  annotations`` (PEP-563) the closed-over ``vecD`` appears only inside (string)
  annotations, is never captured as a cell, and Warp raises ``NameError: vecD`` at
  codegen. ``warp_ode.py`` keeps its ``from __future__ import annotations`` (its
  ``Problem``/protocol type hints want it); this module deliberately does NOT import
  it, so the factory's annotations stay real objects. The two modules are a clean
  split along exactly this codegen boundary.

Parity contract (the public contract):
  * Accept/reject sequence and counts are bit-identical to the numpy reference for every
    field at every D (the core correctness claim — the FMA effect below never
    flips a single accept/reject decision).
  * Lorenz D=3 is bit-exact in value too: this factory at ``("lorenz", 3,
    "float64")`` emits typed-literal code (``wp.float64(...)``) that matches the numpy
    reference to 1e-10.
  * General fields: clang ``-ffp-contract=fast`` (default on Apple-Silicon ARM64 and
    NVCC on CUDA) contracts ``a*b + c*d`` into a single FMA with one rounding, while the
    un-fused numpy reference rounds the two products separately. This floors value-parity
    at ~1e-9 for D >~ 8 (controller-amplified ~1 ULP/expr). Warp exposes no public
    hook to inject ``-ffp-contract=off``, so the contract is: assert accept/reject
    sequence strictly for all problems; assert dt/y_final value-parity at atol 1e-9 for
    general fields (1e-10 for Lorenz D=3). Not a logic bug.

The tableau is imported from ``gradsolve.solvers.tsit5_step``, shared with the JAX solvers.

A second explicit tableau, Verner 7(6) (``tableau="vern7"``), is available from the same
factory: ``_make_kernel(..., tableau="vern7")`` returns a ten-stage no-FSAL body whose
coefficients are read at code-generation time from ``gradsolve.solvers.vern7_step`` through
``wp.static``. It shares the kernel signature, the WRMS controller shape and the record
contract with the Tsit5 body; only the stage block, the recomputed stage 0 and the ``-1/7``
controller exponent differ. See :func:`_make_vern7_kernel`.
"""
import functools

import numpy as np
import warp as wp

from gradsolve.solvers.tsit5_step import (  # tableau shared with the JAX solvers
    _A21,
    _A31,
    _A32,
    _A41,
    _A42,
    _A43,
    _A51,
    _A52,
    _A53,
    _A54,
    _A61,
    _A62,
    _A63,
    _A64,
    _A65,
    _B1,
    _B2,
    _B3,
    _B4,
    _B5,
    _B6,
    _C,
    _D1C,  # dense-output weights
    _D1P0,
    _D1P1,
    _D1R,
    _D2C,
    _D2P0,
    _D2P1,
    _D3C,
    _D3P0,
    _D3P1,
    _D4C,
    _D4R1,
    _D4R2,
    _D5C,
    _D5R1,
    _D5R2,
    _D6C,
    _D6R1,
    _D6R2,
    _D7C,
    _D7R1,
    _D7R2,
    _E1,
    _E2,
    _E3,
    _E4,
    _E5,
    _E6,
    _E7,
)
from gradsolve.solvers.vern7_step import (  # Verner 7(6) tableau, shared with the JAX Vern7 lane
    VERN7_A as _V7A,
)
from gradsolve.solvers.vern7_step import (
    VERN7_B as _V7B,
)
from gradsolve.solvers.vern7_step import (
    VERN7_C as _V7C,
)
from gradsolve.solvers.vern7_step import (
    VERN7_E as _V7E,
)

# Not essential — the kernel's only loop is the dynamic-trip-count max_steps loop, never
# unrolled.
wp.config.max_unroll = 64

# _C is the tuple of nodes for stages 2..7; alias as module floats for kernel capture.
_C2, _C3, _C4, _C5, _C6 = _C[0], _C[1], _C[2], _C[3], _C[4]


# ---------------------------------------------------------------------------------
# Precision plumbing. ``_PRECISION_TYPES[precision] -> (np_dtype, wp_scalar)``; the
# fixed-length vector type is built per-(D, precision) inside the kernel factory.
# ---------------------------------------------------------------------------------
_PRECISION_TYPES = {
    "float64": (np.float64, wp.float64),
    "float32": (np.float32, wp.float32),
}


def _precision_types(precision):
    try:
        return _PRECISION_TYPES[precision]
    except KeyError:
        raise ValueError(
            f"precision must be 'float64' or 'float32', got {precision!r}"
        ) from None


# ---------------------------------------------------------------------------------
# Field @wp.func builders (one per problem). Each closes over the concrete vecD type
# and the precision scalar type. The textual arithmetic order
# matches the problem's f_np exactly (float64 association parity with the numpy
# reference, which calls the same numpy f). Each builder takes ``wp_scalar`` so f32/f64
# emit the right typed literals; ``vecD`` is built here and returned for the kernel.
# ---------------------------------------------------------------------------------


def make_lorenz_field(wp_scalar):
    """Lorenz, dim 3: ``sigma=10, beta=8/3``, ``p == rho``.

    Same textual arithmetic order as the built-in lorenz field (gradsolve registers it
    under the names ``lorenz`` and ``diffeqgpu_lorenz``), so the f64 instantiation
    matches the numpy reference to 1e-10.
    """
    vec3 = wp.types.vector(length=3, dtype=wp_scalar)

    @wp.func
    def field(t: wp_scalar, y: vec3, rho: wp_scalar):
        sigma = wp_scalar(10.0)
        beta = wp_scalar(8.0) / wp_scalar(3.0)
        return vec3(
            sigma * (y[1] - y[0]),
            rho * y[0] - y[1] - y[0] * y[2],
            y[0] * y[1] - beta * y[2],
        )

    return field, vec3


def make_linear_field(D):
    """Build a ``linear_<D>`` field builder: ``f(t, y, p) = 1.01 * y`` (p ignored).

    Matches the built-in linear-ladder field (gradsolve registers it under the name
    ``linear_ladder_<D>``) exactly.
    Returns a ``builder(wp_scalar) -> (field, vecD)`` closure so the registry entry is
    precision-agnostic (the precision is bound at kernel-factory time, not registration).
    """
    rate = 1.01

    def builder(wp_scalar):
        vecD = wp.types.vector(length=D, dtype=wp_scalar)

        @wp.func
        def field(t: wp_scalar, y: vecD, p: wp_scalar):
            out = vecD()
            for i in range(D):
                out[i] = wp_scalar(rate) * y[i]
            return out

        return field, vecD

    return builder


def make_vdp_field(wp_scalar):
    """Van der Pol, dim 2: ``dx = v; dv = mu*((1 - x*x)*v - x)``, ``p == mu``.

    Same arithmetic order as the built-in vdp field (gradsolve registers it under the
    name ``vdp``): ``mu * ((1.0 - x*x) * v - x)``.
    """
    vec2 = wp.types.vector(length=2, dtype=wp_scalar)

    @wp.func
    def field(t: wp_scalar, y: vec2, mu: wp_scalar):
        x = y[0]
        v = y[1]
        dx = v
        dv = mu * ((wp_scalar(1.0) - x * x) * v - x)
        return vec2(dx, dv)

    return field, vec2


def make_lorenz96_field(D):
    """Lorenz-96, dim D (nonlinear, nonstiff): ``dy_i = (y_{i+1} - y_{i-2})*y_{i-1} - y_i + F``,
    cyclic indices, ``p == F``. Matches the built-in lorenz96 field (gradsolve registers it
    under the name ``lorenz96_<D>``) exactly (roll(-1)/roll(2)/roll(1) ->
    y_{i+1}/y_{i-2}/y_{i-1}). builder(wp_scalar) -> (field, vecD)."""
    def builder(wp_scalar):
        vecD = wp.types.vector(length=D, dtype=wp_scalar)

        @wp.func
        def field(t: wp_scalar, y: vecD, F: wp_scalar):
            out = vecD()
            for i in range(D):
                ip1 = (i + 1) % D
                im1 = (i - 1 + D) % D
                im2 = (i - 2 + D) % D
                out[i] = (y[ip1] - y[im2]) * y[im1] - y[i] + F
            return out

        return field, vecD

    return builder


# Registry: field_key -> (builder(wp_scalar) -> (field_@wp.func, vecD), dim).
# Seeded with the built-in fields; ``register_field`` extends it (idempotent).
_FIELD_REGISTRY = {
    "lorenz": (make_lorenz_field, 3),
    "vdp": (make_vdp_field, 2),
}
# Linear-ladder fields are keyed by dimension (``linear_<D>``); seed the common ones
# and synthesize any other ``linear_<D>`` lazily in ``_field_entry``.
for _d in (3, 8, 10, 32, 100):
    _FIELD_REGISTRY[f"linear_{_d}"] = (make_linear_field(_d), _d)

# Keys whose field takes a length-P vecP param (generated fields from
# ``jax_field.register_jax_field``) rather than the built-ins' scalar param. Only a
# flag — it does NOT carry the vecP length; ``warp_ode._launch`` reads that off
# ``params.shape[1]`` at launch time (the registry entry is only ``(builder, dim)``).
_VECP_FIELDS = set()


def register_field(key, builder, dim, *, vecp=False):
    """Register a ``builder(wp_scalar) -> (field_@wp.func, vecD)`` under ``key`` (dim
    ``dim``). Idempotent: a key already present is left untouched. ``vecp=True`` marks
    a generated field whose ``@wp.func`` takes a length-P ``vecP`` param (so
    ``warp_ode._launch`` passes a ``wp.array(dtype=vecP)`` instead of the scalar
    param) — the built-in scalar fields never set it."""
    _FIELD_REGISTRY.setdefault(key, (builder, int(dim)))
    if vecp:
        _VECP_FIELDS.add(key)


def _field_entry(field_key):
    """Resolve ``field_key`` to its registered ``(builder, dim)`` entry.

    Looks up ``_FIELD_REGISTRY`` first; on a miss, synthesizes and caches a fresh
    entry for two lazy families so callers never have to pre-seed every dimension
    they might ask for: ``lorenz96_<D>`` (``D >= 4``, via ``make_lorenz96_field``)
    and ``linear_<D>`` (``D > 0``, via ``make_linear_field``) — mirroring the
    handful of ``linear_<D>`` dims seeded eagerly at module load (see the loop
    above this function). A synthesized entry is written back into
    ``_FIELD_REGISTRY`` so a repeat lookup for the same key is a plain dict hit.

    Parameters
    ----------
    field_key : str
        Registered field token (e.g. ``"lorenz"``, ``"vdp"``) or a synthesizable
        ``"lorenz96_<D>"`` / ``"linear_<D>"`` token.

    Returns
    -------
    tuple
        ``(builder, dim)`` where ``builder(wp_scalar) -> (field_@wp.func, vecD)``
        and ``dim`` is the field's registered state dimension D.

    Raises
    ------
    KeyError
        If ``field_key`` is neither already registered nor a well-formed
        ``lorenz96_<D>`` / ``linear_<D>`` token (e.g. a non-integer or
        non-positive/too-small suffix).
    """
    if field_key in _FIELD_REGISTRY:
        return _FIELD_REGISTRY[field_key]
    if field_key.startswith("lorenz96_"):
        try:
            d96 = int(field_key.split("_", 1)[1])
        except ValueError:
            d96 = None
        if d96 is not None and d96 >= 4:
            entry = (make_lorenz96_field(d96), d96)
            _FIELD_REGISTRY[field_key] = entry
            return entry
    if field_key.startswith("linear_"):
        try:
            d = int(field_key.split("_", 1)[1])
        except ValueError:
            d = None
        if d is not None and d > 0:
            entry = (make_linear_field(d), d)
            _FIELD_REGISTRY[field_key] = entry
            return entry
    raise KeyError(
        f"unknown field_key {field_key!r}; registered: {sorted(_FIELD_REGISTRY)}")


def field_dim(field_key):
    """Registered state dimension D for ``field_key`` (synthesizes linear_<D>)."""
    return _field_entry(field_key)[1]


# ---------------------------------------------------------------------------------
# The general-f adaptive Tsit5 kernel factory. Cached on (field_key, D,
# precision) so each unique (RHS, dim, precision) compiles at most once per process.
# ---------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _make_kernel(field_key, D, precision, vecp_P=None, tableau="tsit5", n_err=None, dense=True):
    """Build (once, cached) the adaptive explicit kernel for ``(field_key, D, precision)``.

    Returns ``(kernel, vecD, wp_scalar, np_dtype)``. The controller body follows
    ``tsit5_adaptive`` in ``gradsolve/solvers/tsit5_replay.py`` (FSAL, WRMS, I-controller,
    record path) with two generalizations: the field call is the closed-over ``field_func``,
    and the WRMS norm is a ``for i in range(D)`` reduction with ``/ D``
    (same association as the reference's ``np.mean((e/sc)**2)``). Typed literals use the
    closed-over ``wp_scalar`` (``wp.float64`` for f64; ``wp.float32`` for f32).

    ``tableau`` selects the explicit Runge-Kutta pair: ``"tsit5"`` (the default, 5(4) with
    FSAL) or ``"vern7"`` (Verner 7(6), 10 stages, no FSAL). The Vern7 body is the Tsit5 body
    with three changes: the ten Verner stages replace the seven Tsit5 stages (coefficients
    read at code-generation time from ``gradsolve.solvers.vern7_step`` through
    ``wp.static(VERN7_A[i][j])``, so the tableau is never retyped; terms whose coefficient is
    exactly 0.0 are omitted, which is bit-safe because ``x + 0.0*k == x`` for finite ``k``);
    stage 0 is ``field_func(t, y, p)`` recomputed after every accept instead of the reused
    FSAL stage; and the I-controller exponent is ``-1/7`` (``error_order + 1 == 7``) instead
    of ``-0.2``. The accept/reject sequence is bit-identical to
    ``method.record_adaptive(VERN7_METHOD, ...)`` on every trajectory. Any other tableau name
    raises ValueError. ``tableau`` is a fifth argument defaulting to ``"tsit5"`` and is passed
    only when it is ``"vern7"`` (see ``warp_ode._precision_spec``), so the Tsit5 kernels' and
    the built-ins' lru_cache keys and bodies are byte-identical.

    ``vecp_P`` selects the per-trajectory param type: ``None`` (the default, and the
    only value the built-ins ever pass) keeps the scalar param
    (``params: wp.array(dtype=wp_scalar)``, ``p = params[j]`` a scalar). An
    integer P builds a ``vecP = wp.types.vector(length=max(P,1))`` param
    (``params: wp.array(dtype=vecP)``) for a generated ``field(t, y, p: vecP)`` — the
    only line that differs. ``vecp_P`` is a fourth positional arg with default ``None``:
    the built-ins call ``_make_kernel(field_key, D, precision)`` (3 args), so their
    lru_cache key and kernel are unchanged.

    ``dense`` selects the Tsit5 dense-output rule at the save times: ``True`` (the default)
    evaluates the accepted step's Tsitouras (2011) order-4 continuous extension from the seven
    stage vectors in registers; ``False`` re-steps one Tsit5 step from the left node to each
    save time (six extra field evaluations per save; the 0.6.x rule). ``warp_ode._precision_spec``
    passes it only when it is ``False``, so the default lru_cache keys are unchanged. The
    Vern7 body always re-steps and ignores it.
    """
    if tableau not in ("tsit5", "vern7"):
        raise ValueError(
            f"tableau must be 'tsit5' or 'vern7', got {tableau!r}")
    np_dtype, wp_scalar = _precision_types(precision)
    builder, reg_dim = _field_entry(field_key)
    if int(D) != int(reg_dim):
        raise ValueError(
            f"field {field_key!r} has dim {reg_dim}, but D={D} was requested")
    field_func, vecD = builder(wp_scalar)
    # NOTE: generated-field kernel carries a vecP param array whose length is read
    # from params.shape[1] at launch; built-in scalar fields keep the scalar path.
    param_dtype = wp_scalar if vecp_P is None else \
        wp.types.vector(length=max(int(vecp_P), 1), dtype=wp_scalar)

    if tableau == "vern7":
        return _make_vern7_kernel(field_func, vecD, int(D), param_dtype, wp_scalar,
                                  np_dtype, n_err=n_err)

    # Number of leading state components the WRMS error controller sees. ``None`` means D
    # (every component) and is the byte-identical default. The forward-sensitivity augmented
    # solve sets ``n_err = D`` on its ``dim = D*(1+P)`` system so the controller stays on the
    # primal block only and the augmented mesh equals the plain solve's mesh. The kernel body
    # below uses ``D`` only in the WRMS reduction, so ``D`` is rebound here to the error-norm
    # length: the kernel source text, and hence its module hash, is then unchanged when
    # ``n_err`` is None. (``vecD`` already carries the full state dimension.)
    D = int(D) if n_err is None else int(n_err)

    @wp.func
    def _tsit5_interp(y: vecD, h: wp_scalar, th: wp_scalar, k1: vecD, k2: vecD, k3: vecD,
                      k4: vecD, k5: vecD, k6: vecD, k7: vecD) -> vecD:
        # Dense output: Tsitouras (2011) order-4 continuous extension y + h*sum_i b_i(th) k_i,
        # evaluated from the accepted step's seven stage vectors already in registers -- no
        # field evaluation per saved time. Weight polynomials and their association are those
        # of gradsolve/solvers/tsit5_step.py::tsit5_dense_weights, so the JAX replay twin
        # agrees to the FMA parity floor (tests/test_fused_saveat.py). th in (0, 1); a save
        # on the right node (th == 1) is the caller's y5 itself.
        th2 = th * th
        b1 = wp_scalar(_D1C) * th * (th - wp_scalar(_D1R)) * (th2 - wp_scalar(_D1P1) * th
                                                              + wp_scalar(_D1P0))
        b2 = wp_scalar(_D2C) * th2 * (th2 - wp_scalar(_D2P1) * th + wp_scalar(_D2P0))
        b3 = wp_scalar(_D3C) * th2 * (th2 - wp_scalar(_D3P1) * th + wp_scalar(_D3P0))
        b4 = wp_scalar(_D4C) * (th - wp_scalar(_D4R1)) * (th - wp_scalar(_D4R2)) * th2
        b5 = wp_scalar(_D5C) * (th - wp_scalar(_D5R1)) * (th - wp_scalar(_D5R2)) * th2
        b6 = wp_scalar(_D6C) * (th - wp_scalar(_D6R1)) * (th - wp_scalar(_D6R2)) * th2
        b7 = wp_scalar(_D7C) * (th - wp_scalar(_D7R1)) * (th - wp_scalar(_D7R2)) * th2
        return y + h * (b1 * k1 + b2 * k2 + b3 * k3 + b4 * k4 + b5 * k5 + b6 * k6 + b7 * k7)

    @wp.func
    def _tsit5_restep(t: wp_scalar, y: vecD, h: wp_scalar,
                      p: param_dtype, k1: vecD) -> vecD:
        # Re-step dense output (dense=False; the 0.6.x saves): one Tsit5 step of size h from
        # the left node (t, y), reusing the FSAL seed k1 = field_func(t, y, p) already in a
        # register. Duplicate of the main stage block minus k7/e (only y5 is needed); the
        # mesh-point parity test catches drift between this copy and the main step.
        k2 = field_func(t + wp_scalar(_C2) * h,
                        y + h * (wp_scalar(_A21) * k1), p)
        k3 = field_func(t + wp_scalar(_C3) * h,
                        y + h * (wp_scalar(_A31) * k1 + wp_scalar(_A32) * k2), p)
        k4 = field_func(t + wp_scalar(_C4) * h,
                        y + h * (wp_scalar(_A41) * k1 + wp_scalar(_A42) * k2
                                 + wp_scalar(_A43) * k3), p)
        k5 = field_func(t + wp_scalar(_C5) * h,
                        y + h * (wp_scalar(_A51) * k1 + wp_scalar(_A52) * k2
                                 + wp_scalar(_A53) * k3 + wp_scalar(_A54) * k4), p)
        k6 = field_func(t + wp_scalar(_C6) * h,
                        y + h * (wp_scalar(_A61) * k1 + wp_scalar(_A62) * k2
                                 + wp_scalar(_A63) * k3 + wp_scalar(_A64) * k4
                                 + wp_scalar(_A65) * k5), p)
        return y + h * (wp_scalar(_B1) * k1 + wp_scalar(_B2) * k2 + wp_scalar(_B3) * k3
                        + wp_scalar(_B4) * k4 + wp_scalar(_B5) * k5 + wp_scalar(_B6) * k6)

    # The two dense-output rules share one signature so the kernel body below is the same text
    # for both; which one it calls is fixed when the kernel is built (``dense``). ds is the
    # save time minus the left node, ts[si] - t.
    @wp.func
    def _save_interp(t: wp_scalar, y: vecD, y5: vecD, h: wp_scalar, ds: wp_scalar,
                     p: param_dtype, k1: vecD, k2: vecD, k3: vecD, k4: vecD, k5: vecD,
                     k6: vecD, k7: vecD) -> vecD:
        th = ds / h
        r = y5
        if th < wp_scalar(1.0):
            r = _tsit5_interp(y, h, th, k1, k2, k3, k4, k5, k6, k7)
        return r

    @wp.func
    def _save_restep(t: wp_scalar, y: vecD, y5: vecD, h: wp_scalar, ds: wp_scalar,
                     p: param_dtype, k1: vecD, k2: vecD, k3: vecD, k4: vecD, k5: vecD,
                     k6: vecD, k7: vecD) -> vecD:
        return _tsit5_restep(t, y, ds, p, k1)

    _dense_save = _save_interp if dense else _save_restep

    @wp.kernel
    def _tsit5_adaptive_general(
        y0: wp.array(dtype=vecD),
        params: wp.array(dtype=param_dtype),   # per-trajectory param p (scalar or vecP)
        conf: wp.array(dtype=wp_scalar),     # [t0, t1, rtol, atol, dt0] — FFI-safe scalars
        max_steps: int,
        record: int,                         # 1 -> write accepted-dt sequence
        n_save: int,                         # dense output: number of save times (0 -> off)
        ts: wp.array(dtype=wp_scalar),       # [k] sorted save times, or dummy [1]
        y_out: wp.array(dtype=vecD),
        n_acc: wp.array(dtype=wp.int32),
        n_rej: wp.array(dtype=wp.int32),
        status: wp.array(dtype=wp.int32),
        dt_rec: wp.array2d(dtype=wp_scalar),  # [max_steps, n] when record==1 else [1,1]
        ys: wp.array2d(dtype=vecD),           # [k, n] dense output when n_save>0 else [1,1]
    ):
        j = wp.tid()
        t = conf[0]
        t1 = conf[1]
        rtol = conf[2]
        atol = conf[3]
        dt = conf[4]
        y = y0[j]
        p = params[j]
        acc = int(0)
        rej = int(0)
        # Dense-output cursor: resolve every save time at or before t0 to y0 (dense.py's rule).
        si = int(0)
        while si < n_save and ts[si] <= t:
            ys[si, j] = y
            si = si + 1
        k1 = field_func(t, y, p)  # FSAL seed
        for _ in range(max_steps):
            if t >= t1:
                break
            h = wp.min(dt, t1 - t)
            k2 = field_func(t + wp_scalar(_C2) * h,
                            y + h * (wp_scalar(_A21) * k1), p)
            k3 = field_func(t + wp_scalar(_C3) * h,
                            y + h * (wp_scalar(_A31) * k1 + wp_scalar(_A32) * k2), p)
            k4 = field_func(t + wp_scalar(_C4) * h,
                            y + h * (wp_scalar(_A41) * k1 + wp_scalar(_A42) * k2
                                     + wp_scalar(_A43) * k3), p)
            k5 = field_func(t + wp_scalar(_C5) * h,
                            y + h * (wp_scalar(_A51) * k1 + wp_scalar(_A52) * k2
                                     + wp_scalar(_A53) * k3 + wp_scalar(_A54) * k4), p)
            k6 = field_func(t + wp_scalar(_C6) * h,
                            y + h * (wp_scalar(_A61) * k1 + wp_scalar(_A62) * k2
                                     + wp_scalar(_A63) * k3 + wp_scalar(_A64) * k4
                                     + wp_scalar(_A65) * k5), p)
            y5 = y + h * (wp_scalar(_B1) * k1 + wp_scalar(_B2) * k2 + wp_scalar(_B3) * k3
                          + wp_scalar(_B4) * k4 + wp_scalar(_B5) * k5 + wp_scalar(_B6) * k6)
            k7 = field_func(t + h, y5, p)  # FSAL stage (b7 == 0)
            e = h * (wp_scalar(_E1) * k1 + wp_scalar(_E2) * k2 + wp_scalar(_E3) * k3
                     + wp_scalar(_E4) * k4 + wp_scalar(_E5) * k5 + wp_scalar(_E6) * k6
                     + wp_scalar(_E7) * k7)
            # WRMS error: sum_i (e_i / sc_i)^2 then /D and sqrt — same association as
            # the oracle's np.mean((e/sc)**2). sc_i = atol + rtol*max(|y_i|, |y5_i|).
            ssum = wp_scalar(0.0)
            for i in range(D):
                sc = atol + rtol * wp.max(wp.abs(y[i]), wp.abs(y5[i]))
                comp = e[i] / sc
                ssum = ssum + comp * comp
            err = wp.sqrt(ssum / wp_scalar(D))
            # A non-finite trial (err or y5; an overflow on a too-large step) is a rejection that
            # shrinks the step by FAC_MIN = 0.2, the device recorder's rule. Without it a NaN err
            # reaches the controller as max(NaN, 1e-10) = 1e-10 and the step GROWS. Finite trials
            # take the unchanged accept test and controller below.
            fin = wp.isfinite(err) and wp.isfinite(y5)
            if err <= wp_scalar(1.0) and fin:
                # Dense output: drain every save time in (t, t+h] BEFORE t and y advance,
                # by the rule fixed at build time (_dense_save): the continuous extension from
                # the seven stage vectors in registers (a save on the right node is y5 itself;
                # dense.py's Tsit5 dense lane is the twin), or a re-step from the left node
                # (dense.py's bracket-and-re-step). Writes only ys.
                while si < n_save and ts[si] <= t + h:
                    ys[si, j] = _dense_save(t, y, y5, h, ts[si] - t, p,
                                            k1, k2, k3, k4, k5, k6, k7)
                    si = si + 1
                t = t + h
                y = y5
                k1 = k7  # FSAL: only on accept
                if record == 1:
                    dt_rec[acc, j] = h  # [step, traj] -> coalesced across threads
                acc = acc + 1
            else:
                rej = rej + 1
            # I-controller update after BOTH accept and reject (finite trials).
            if fin:
                fac = wp_scalar(0.9) * wp.pow(wp.max(err, wp_scalar(1e-10)), wp_scalar(-0.2))
                dt = h * wp.clamp(fac, wp_scalar(0.2), wp_scalar(5.0))
            else:
                dt = h * wp_scalar(0.2)
        # Dense output: any save time at or past the final accumulated time resolves to the
        # final state (dense.py's rule; ts[-1] == t1 gives ys[-1] == y_final bitwise).
        while si < n_save:
            ys[si, j] = y
            si = si + 1
        y_out[j] = y
        n_acc[j] = acc
        n_rej[j] = rej
        if t >= t1:
            status[j] = 0
        else:
            status[j] = 1

    return _tsit5_adaptive_general, vecD, wp_scalar, np_dtype


def _make_vern7_kernel(field_func, vecD, D, param_dtype, wp_scalar, np_dtype, n_err=None):
    """The Verner 7(6) body of :func:`_make_kernel` (tableau=="vern7"); same signature and
    return tuple as the Tsit5 body.

    Ten explicit stages, no FSAL. The tableau (``VERN7_A/B/C/E`` from
    ``gradsolve.solvers.vern7_step``, aliased ``_V7A/_V7B/_V7C/_V7E``) is read at
    code-generation time through ``wp.static(...)`` so the coefficients are never retyped as
    literals. Stage rows drop the terms whose coefficient is exactly 0.0
    (``A[i][1]`` for i>=3, ``A[9][7]``, ``A[9][8]``; ``B[1]``, ``B[2]``, ``B[9]``; ``E[1]``,
    ``E[2]``): omitting a ``0.0 * k`` term is bit-safe (``x + 0.0*k == x`` for finite ``k``).
    ``k9`` enters the error vector only. Stage 0 is recomputed after every accept (``fsal=False``
    in ``VERN7_METHOD``); on a rejection ``t, y, p`` are unchanged, so the retained ``k0`` is
    bit-identical to the reference's recomputation. The I-controller exponent is ``-1/7``.
    Everything else — the conf layout, the WRMS loop over D, the record write ``dt_rec[acc, j] =
    h``, the status codes — matches the Tsit5 body. Parity with
    ``method.record_adaptive(VERN7_METHOD, ...)`` on the accept/reject sequence is bit-exact;
    value parity floors at the same ~1e-9 FMA contract the Tsit5 body documents.

    ``n_err`` (default ``None`` -> D) is the number of leading state components the WRMS
    controller sees; see :func:`_make_kernel`. With ``None`` the generated source is
    byte-for-byte today's Vern7 kernel."""

    # ``D`` is used below only in the WRMS reduction: rebind it to the error-norm length so the
    # kernel source text is unchanged when ``n_err`` is None.
    D = int(D) if n_err is None else int(n_err)

    @wp.func
    def _vern7_restep(t: wp_scalar, y: vecD, h: wp_scalar,
                      p: param_dtype, k0: vecD) -> vecD:
        # Dense output: one Verner 7 step of size h from the left node (t, y), reusing the
        # recomputed stage 0 k0 = field_func(t, y, p) already in a register. Duplicate of the
        # stage block below minus k9/e (k9 serves only the error estimate); returns y7. The
        # mesh-point parity test catches drift; a save at a mesh node passes h == the step and
        # is bit-identical to the step's y7.
        k1 = field_func(t + wp_scalar(wp.static(_V7C[1])) * h,
                        y + h * (wp_scalar(wp.static(_V7A[1][0])) * k0), p)
        k2 = field_func(t + wp_scalar(wp.static(_V7C[2])) * h,
                        y + h * (wp_scalar(wp.static(_V7A[2][0])) * k0
                                 + wp_scalar(wp.static(_V7A[2][1])) * k1), p)
        k3 = field_func(t + wp_scalar(wp.static(_V7C[3])) * h,
                        y + h * (wp_scalar(wp.static(_V7A[3][0])) * k0
                                 + wp_scalar(wp.static(_V7A[3][2])) * k2), p)
        k4 = field_func(t + wp_scalar(wp.static(_V7C[4])) * h,
                        y + h * (wp_scalar(wp.static(_V7A[4][0])) * k0
                                 + wp_scalar(wp.static(_V7A[4][2])) * k2
                                 + wp_scalar(wp.static(_V7A[4][3])) * k3), p)
        k5 = field_func(t + wp_scalar(wp.static(_V7C[5])) * h,
                        y + h * (wp_scalar(wp.static(_V7A[5][0])) * k0
                                 + wp_scalar(wp.static(_V7A[5][2])) * k2
                                 + wp_scalar(wp.static(_V7A[5][3])) * k3
                                 + wp_scalar(wp.static(_V7A[5][4])) * k4), p)
        k6 = field_func(t + wp_scalar(wp.static(_V7C[6])) * h,
                        y + h * (wp_scalar(wp.static(_V7A[6][0])) * k0
                                 + wp_scalar(wp.static(_V7A[6][2])) * k2
                                 + wp_scalar(wp.static(_V7A[6][3])) * k3
                                 + wp_scalar(wp.static(_V7A[6][4])) * k4
                                 + wp_scalar(wp.static(_V7A[6][5])) * k5), p)
        k7 = field_func(t + wp_scalar(wp.static(_V7C[7])) * h,
                        y + h * (wp_scalar(wp.static(_V7A[7][0])) * k0
                                 + wp_scalar(wp.static(_V7A[7][2])) * k2
                                 + wp_scalar(wp.static(_V7A[7][3])) * k3
                                 + wp_scalar(wp.static(_V7A[7][4])) * k4
                                 + wp_scalar(wp.static(_V7A[7][5])) * k5
                                 + wp_scalar(wp.static(_V7A[7][6])) * k6), p)
        k8 = field_func(t + wp_scalar(wp.static(_V7C[8])) * h,
                        y + h * (wp_scalar(wp.static(_V7A[8][0])) * k0
                                 + wp_scalar(wp.static(_V7A[8][2])) * k2
                                 + wp_scalar(wp.static(_V7A[8][3])) * k3
                                 + wp_scalar(wp.static(_V7A[8][4])) * k4
                                 + wp_scalar(wp.static(_V7A[8][5])) * k5
                                 + wp_scalar(wp.static(_V7A[8][6])) * k6
                                 + wp_scalar(wp.static(_V7A[8][7])) * k7), p)
        return y + h * (wp_scalar(wp.static(_V7B[0])) * k0
                        + wp_scalar(wp.static(_V7B[3])) * k3
                        + wp_scalar(wp.static(_V7B[4])) * k4
                        + wp_scalar(wp.static(_V7B[5])) * k5
                        + wp_scalar(wp.static(_V7B[6])) * k6
                        + wp_scalar(wp.static(_V7B[7])) * k7
                        + wp_scalar(wp.static(_V7B[8])) * k8)

    @wp.kernel
    def _vern7_adaptive_general(
        y0: wp.array(dtype=vecD),
        params: wp.array(dtype=param_dtype),   # per-trajectory param p (scalar or vecP)
        conf: wp.array(dtype=wp_scalar),     # [t0, t1, rtol, atol, dt0] — FFI-safe scalars
        max_steps: int,
        record: int,                         # 1 -> write accepted-dt sequence
        n_save: int,                         # dense output: number of save times (0 -> off)
        ts: wp.array(dtype=wp_scalar),       # [k] sorted save times, or dummy [1]
        y_out: wp.array(dtype=vecD),
        n_acc: wp.array(dtype=wp.int32),
        n_rej: wp.array(dtype=wp.int32),
        status: wp.array(dtype=wp.int32),
        dt_rec: wp.array2d(dtype=wp_scalar),  # [max_steps, n] when record==1 else [1,1]
        ys: wp.array2d(dtype=vecD),           # [k, n] dense output when n_save>0 else [1,1]
    ):
        j = wp.tid()
        t = conf[0]
        t1 = conf[1]
        rtol = conf[2]
        atol = conf[3]
        dt = conf[4]
        y = y0[j]
        p = params[j]
        acc = int(0)
        rej = int(0)
        # Dense-output cursor: resolve every save time at or before t0 to y0 (dense.py's rule).
        si = int(0)
        while si < n_save and ts[si] <= t:
            ys[si, j] = y
            si = si + 1
        k0 = field_func(t, y, p)  # no FSAL: stage 0 recomputed after each accept
        for _ in range(max_steps):
            if t >= t1:
                break
            h = wp.min(dt, t1 - t)
            k1 = field_func(t + wp_scalar(wp.static(_V7C[1])) * h,
                            y + h * (wp_scalar(wp.static(_V7A[1][0])) * k0), p)
            k2 = field_func(t + wp_scalar(wp.static(_V7C[2])) * h,
                            y + h * (wp_scalar(wp.static(_V7A[2][0])) * k0
                                     + wp_scalar(wp.static(_V7A[2][1])) * k1), p)
            k3 = field_func(t + wp_scalar(wp.static(_V7C[3])) * h,
                            y + h * (wp_scalar(wp.static(_V7A[3][0])) * k0
                                     + wp_scalar(wp.static(_V7A[3][2])) * k2), p)
            k4 = field_func(t + wp_scalar(wp.static(_V7C[4])) * h,
                            y + h * (wp_scalar(wp.static(_V7A[4][0])) * k0
                                     + wp_scalar(wp.static(_V7A[4][2])) * k2
                                     + wp_scalar(wp.static(_V7A[4][3])) * k3), p)
            k5 = field_func(t + wp_scalar(wp.static(_V7C[5])) * h,
                            y + h * (wp_scalar(wp.static(_V7A[5][0])) * k0
                                     + wp_scalar(wp.static(_V7A[5][2])) * k2
                                     + wp_scalar(wp.static(_V7A[5][3])) * k3
                                     + wp_scalar(wp.static(_V7A[5][4])) * k4), p)
            k6 = field_func(t + wp_scalar(wp.static(_V7C[6])) * h,
                            y + h * (wp_scalar(wp.static(_V7A[6][0])) * k0
                                     + wp_scalar(wp.static(_V7A[6][2])) * k2
                                     + wp_scalar(wp.static(_V7A[6][3])) * k3
                                     + wp_scalar(wp.static(_V7A[6][4])) * k4
                                     + wp_scalar(wp.static(_V7A[6][5])) * k5), p)
            k7 = field_func(t + wp_scalar(wp.static(_V7C[7])) * h,
                            y + h * (wp_scalar(wp.static(_V7A[7][0])) * k0
                                     + wp_scalar(wp.static(_V7A[7][2])) * k2
                                     + wp_scalar(wp.static(_V7A[7][3])) * k3
                                     + wp_scalar(wp.static(_V7A[7][4])) * k4
                                     + wp_scalar(wp.static(_V7A[7][5])) * k5
                                     + wp_scalar(wp.static(_V7A[7][6])) * k6), p)
            k8 = field_func(t + wp_scalar(wp.static(_V7C[8])) * h,
                            y + h * (wp_scalar(wp.static(_V7A[8][0])) * k0
                                     + wp_scalar(wp.static(_V7A[8][2])) * k2
                                     + wp_scalar(wp.static(_V7A[8][3])) * k3
                                     + wp_scalar(wp.static(_V7A[8][4])) * k4
                                     + wp_scalar(wp.static(_V7A[8][5])) * k5
                                     + wp_scalar(wp.static(_V7A[8][6])) * k6
                                     + wp_scalar(wp.static(_V7A[8][7])) * k7), p)
            k9 = field_func(t + wp_scalar(wp.static(_V7C[9])) * h,
                            y + h * (wp_scalar(wp.static(_V7A[9][0])) * k0
                                     + wp_scalar(wp.static(_V7A[9][2])) * k2
                                     + wp_scalar(wp.static(_V7A[9][3])) * k3
                                     + wp_scalar(wp.static(_V7A[9][4])) * k4
                                     + wp_scalar(wp.static(_V7A[9][5])) * k5
                                     + wp_scalar(wp.static(_V7A[9][6])) * k6), p)
            y7 = y + h * (wp_scalar(wp.static(_V7B[0])) * k0
                          + wp_scalar(wp.static(_V7B[3])) * k3
                          + wp_scalar(wp.static(_V7B[4])) * k4
                          + wp_scalar(wp.static(_V7B[5])) * k5
                          + wp_scalar(wp.static(_V7B[6])) * k6
                          + wp_scalar(wp.static(_V7B[7])) * k7
                          + wp_scalar(wp.static(_V7B[8])) * k8)
            e = h * (wp_scalar(wp.static(_V7E[0])) * k0
                     + wp_scalar(wp.static(_V7E[3])) * k3
                     + wp_scalar(wp.static(_V7E[4])) * k4
                     + wp_scalar(wp.static(_V7E[5])) * k5
                     + wp_scalar(wp.static(_V7E[6])) * k6
                     + wp_scalar(wp.static(_V7E[7])) * k7
                     + wp_scalar(wp.static(_V7E[8])) * k8
                     + wp_scalar(wp.static(_V7E[9])) * k9)
            # WRMS error: sum_i (e_i / sc_i)^2 then /D and sqrt — same association as
            # the oracle's np.mean((e/sc)**2). sc_i = atol + rtol*max(|y_i|, |y7_i|).
            ssum = wp_scalar(0.0)
            for i in range(D):
                sc = atol + rtol * wp.max(wp.abs(y[i]), wp.abs(y7[i]))
                comp = e[i] / sc
                ssum = ssum + comp * comp
            err = wp.sqrt(ssum / wp_scalar(D))
            # Non-finite trial (err or y7): a rejection that shrinks by FAC_MIN = 0.2 (see the
            # Tsit5 body); finite trials are unchanged.
            fin = wp.isfinite(err) and wp.isfinite(y7)
            if err <= wp_scalar(1.0) and fin:
                # Dense output: drain every save time in (t, t+h] by re-stepping from the
                # left node (t, y) with the same method, BEFORE t and y advance. Reads only
                # (t, y, k0); writes only ys.
                while si < n_save and ts[si] <= t + h:
                    ys[si, j] = _vern7_restep(t, y, ts[si] - t, p, k0)
                    si = si + 1
                t = t + h
                y = y7
                k0 = field_func(t, y, p)  # no FSAL: fresh stage 0 after every accept
                if record == 1:
                    dt_rec[acc, j] = h  # [step, traj] -> coalesced across threads
                acc = acc + 1
            else:
                rej = rej + 1
            # I-controller update after BOTH accept and reject; exponent -1/(error_order+1).
            if fin:
                fac = wp_scalar(0.9) * wp.pow(wp.max(err, wp_scalar(1e-10)),
                                              wp_scalar(-1.0 / 7.0))
                dt = h * wp.clamp(fac, wp_scalar(0.2), wp_scalar(5.0))
            else:
                dt = h * wp_scalar(0.2)
        # Dense output: any save time at or past the final accumulated time resolves to the
        # final state (dense.py's rule; ts[-1] == t1 gives ys[-1] == y_final bitwise).
        while si < n_save:
            ys[si, j] = y
            si = si + 1
        y_out[j] = y
        n_acc[j] = acc
        n_rej[j] = rej
        if t >= t1:
            status[j] = 0
        else:
            status[j] = 1

    return _vern7_adaptive_general, vecD, wp_scalar, np_dtype
