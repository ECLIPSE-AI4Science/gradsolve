"""Code generation for the per-thread sparse Rodas5P kernel (``cuda_rodas5p``).

Fills ``kernels/rodas5p_sparse_template.cu.in`` by plain string replacement:

* the tableau, from :mod:`gradsolve.solvers.rodas5p_step` (single source; every coefficient is
  emitted as a ``repr``-exact literal and exact zeros are skipped at generation time);
* the eight stage bodies of one attempted step in the stored a/C form;
* the controller constants (``"gradsolve"``: RODAS5P_METHOD with method.py's SAFETY,
  ERR_FLOOR, FAC_MIN, FAC_MAX; ``"gravitax"``: GRAVITAX's CL_CONTROLLER coefficients);
* the gravitax error norm over a static index list, with the optional psi guard;
* the generated pieces of the right-hand side: ``field``, ``jac_slots``, ``dfdt``
  (``gradsolve/cuda/_scalar_ir.py`` + ``_scalar_ad.py``) and the static sparse LU with its safety
  checks ``add_diag``, ``lu_factor``, ``lu_solve``, ``lu_matvec``, ``lu_residual_ok``,
  ``lu_row_scale``, ``lu_pivots_ok`` and the macros ``NSLOT``, ``NNZ_M``
  (``gradsolve/cuda/_sparse_lu.py``).

* the continuous extension D_r = sum_i H[r][i] u_i (``_H_STORED``, stored form, applied to the
  stored-form stage vectors u_i) and, with saves, the generated ``sources(t, y, p, s, out)``
  (``_scalar_ir.trace_rhs(..., n_out=NSRC)`` + ``emit_sources_c``) or a copy stub.

A hand-written Robertson stub (dense 3x3 slot layout, dense no-pivot LU) is kept as a test
oracle for the template itself: :func:`pieces_robertson_stub`.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gradsolve.solvers import method as _method
from gradsolve.solvers import rodas5p_step as _r5

_TEMPLATE = Path(__file__).parent / "kernels" / "rodas5p_sparse_template.cu.in"

#: GRAVITAX's C_ell controller (rodas5p_engine.CL_CONTROLLER), transcribed.
GRAVITAX_CL_CONTROLLER = dict(pcoeff=0.25, icoeff=0.80, dcoeff=0.0,
                              safety=0.9, factormin=0.2, factormax=10.0, error_order=5.0)
#: GRAVITAX's psi guard coefficient (rodas5p_engine.CL_PSI_GUARD_COEF).
GRAVITAX_PSI_GUARD_COEF = 0.001


def _lit(x) -> str:
    """repr-exact C double literal (parenthesised so a minus sign never fuses with an operator)."""
    x = float(x)
    if not np.isfinite(x):
        raise ValueError(f"non-finite coefficient {x!r}")
    s = repr(x)
    if "." not in s and "e" not in s and "inf" not in s:
        s += ".0"
    return f"({s})"


@dataclass
class Pieces:
    """The problem-specific C pieces the template needs.

    ``c_code`` defines field, jac_slots, dfdt (only if ``has_dfdt``) with the contract signatures
    of the kernel template, and the LU set of ``_sparse_lu.emit_lu_c`` (NSLOT, NNZ_M, add_diag,
    lu_factor, lu_solve, lu_matvec, lu_residual_ok, lu_row_scale, both lu_pivots_ok). ``entries`` lists every
    structural nonzero (i, j) of M = I/(h gamma) - J with its slot (diagnostics and tests)."""
    c_code: str
    n_slot: int
    has_dfdt: bool
    entries: list            # [(i, j, slot)]
    diag_slots: list         # [slot of (i, i)] for i in range(D)
    source: str = "stub"     # "stub" or "tracks"
    info: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------------
# Stub (test oracle): Robertson, dense 3x3 slots, dense no-pivot LU.
# --------------------------------------------------------------------------------------------
def _dense_lu_c(D: int) -> str:
    """Dense no-pivot LU with the _sparse_lu function set; slot(i, j) = D i + j, no fill."""
    return f"""
#define NSLOT {D * D}
#define NNZ_M {D * D}
HD inline void add_diag(real* REST v, real s) {{ for (int i = 0; i < {D}; ++i) v[i * {D} + i] += s; }}
HD inline void lu_factor(real* REST v) {{
  for (int k = 0; k < {D}; ++k)
    for (int i = k + 1; i < {D}; ++i) {{
      real f = v[i * {D} + k] / v[k * {D} + k];
      v[i * {D} + k] = f;
      for (int j = k + 1; j < {D}; ++j) v[i * {D} + j] -= f * v[k * {D} + j];
    }}
}}
HD inline void lu_solve(const real* REST v, const real* REST b, real* REST x) {{
  for (int i = 0; i < {D}; ++i) {{ real s = b[i]; for (int j = 0; j < i; ++j) s -= v[i * {D} + j] * x[j]; x[i] = s; }}
  for (int i = {D} - 1; i >= 0; --i) {{ real s = x[i]; for (int j = i + 1; j < {D}; ++j) s -= v[i * {D} + j] * x[j]; x[i] = s / v[i * {D} + i]; }}
}}
HD inline void lu_matvec(const real* REST m, const real* REST x, real* REST y) {{
  for (int i = 0; i < {D}; ++i) {{ real s = (real)0; for (int j = 0; j < {D}; ++j) s += m[i * {D} + j] * x[j]; y[i] = s; }}
}}
HD inline bool lu_residual_ok(const real* REST m, const real* REST x, const real* REST b, real tol) {{
  bool ok = true;
  for (int i = 0; i < {D}; ++i) {{
    real r = b[i], a = fabs(b[i]);
    for (int j = 0; j < {D}; ++j) {{ r -= m[i * {D} + j] * x[j]; a += fabs(m[i * {D} + j] * x[j]); }}
    ok = ok & (fabs(r) <= tol * a);
  }}
  return ok;
}}
HD inline bool lu_pivots_ok(const real* REST v) {{
  bool ok = true;
  for (int k = 0; k < {D}; ++k) ok = ok && isfinite(v[k * {D} + k]) && v[k * {D} + k] != (real)0;
  return ok;
}}
HD inline void lu_row_scale(const real* REST m, real* REST rs) {{
  for (int i = 0; i < {D}; ++i) {{ real r = fabs(m[i * {D}]); for (int j = 1; j < {D}; ++j) r = fmax(r, fabs(m[i * {D} + j])); rs[i] = r; }}
}}
#ifndef LU_PIVOT_RTOL
#define LU_PIVOT_RTOL 1e-12
#endif
HD inline int lu_pivots_ok(const real* REST v, const real* REST rs) {{
  int ok = 1;
  for (int k = 0; k < {D}; ++k)
    ok = ok & (isfinite(v[k * {D} + k]) && v[k * {D} + k] != (real)0 && fabs(v[k * {D} + k]) >= (real)LU_PIVOT_RTOL * rs[k]);
  return ok;
}}
"""


def pieces_robertson_stub() -> Pieces:
    """Hand-written Robertson field and Jacobian (operation order as in
    the benchmark Robertson problem) with a dense 3x3 slot layout slot(i, j) = 3 i + j
    and a dense no-pivot LU. Used to test the template before, and independently of, the
    generated pieces."""
    D = 3
    code = """
HD inline void field(real t, const real* REST y, const real* REST p, const real* REST tab, real* REST dy) {
  (void)t; (void)tab;
  dy[0] = (-p[0]) * y[0] + (p[2] * y[1]) * y[2];
  dy[1] = (p[0] * y[0] - (p[2] * y[1]) * y[2]) - (p[1] * y[1]) * y[1];
  dy[2] = (p[1] * y[1]) * y[1];
}
HD inline void jac_slots(real t, const real* REST y, const real* REST p, const real* REST tab, real* REST v) {
  (void)t; (void)tab;
  v[0] = -p[0];            v[1] = p[2] * y[2];                         v[2] = p[2] * y[1];
  v[3] = p[0];             v[4] = -(p[2] * y[2]) - 2.0 * p[1] * y[1];  v[5] = -(p[2] * y[1]);
  /* v[6] = 0 */           v[7] = 2.0 * p[1] * y[1];                   /* v[8] = 0 */
}
""" + _dense_lu_c(D)
    entries = [(i, j, 3 * i + j) for i in range(D) for j in range(D)]
    return Pieces(c_code=code, n_slot=9, has_dfdt=False, entries=entries,
                  diag_slots=[4 * i for i in range(D)], source="stub")


# --------------------------------------------------------------------------------------------
# Generated pieces of the right-hand side.
# --------------------------------------------------------------------------------------------
def pieces_from_jax(f_jax, D: int, P: int, L: int = 0, ordering: str = "auto",
                    lu_reciprocal=False) -> Pieces:
    """Trace ``f_jax`` (``_scalar_ir.trace_rhs``, ``_scalar_ad.jacobian``) and build its
    static sparse LU (``_sparse_lu.analyse`` on the structural Jacobian pattern).
    ``lu_reciprocal`` (False | "exact" | True) is ``_sparse_lu.emit_lu_c``'s ``reciprocal``."""
    from gradsolve.cuda import _scalar_ad, _scalar_ir, _sparse_lu
    D, P, L = int(D), int(P), int(L)
    prog = _scalar_ir.trace_rhs(f_jax, D, P, L)
    jprog = _scalar_ad.jacobian(prog)          # appends the derivative nodes to prog
    pattern = [(int(i), int(j)) for (i, j) in jprog.pattern]
    plan = _sparse_lu.analyse(pattern, D, ordering=ordering)
    dfdt_c = _scalar_ad.emit_dfdt_c(jprog)
    has_dfdt = bool(jprog.has_dfdt)
    code = "\n".join([
        _scalar_ir.emit_field_c(prog),
        _scalar_ad.emit_jac_slots_c(jprog, plan),
        dfdt_c if has_dfdt else "",
        _sparse_lu.emit_lu_c(plan, reciprocal=lu_reciprocal),
    ])
    ent = sorted(set(pattern) | {(i, i) for i in range(D)})
    entries = [(i, j, int(plan.slot(i, j))) for (i, j) in ent]
    return Pieces(c_code=code, n_slot=int(plan.n_slots), has_dfdt=has_dfdt, entries=entries,
                  diag_slots=list(plan.diag_slots), source="tracks",
                  info=dict(nnz_jac=len(pattern), nnz_m=int(plan.nnz_m),
                            n_slot=int(plan.n_slots), ordering=plan.ordering,
                            lu_reciprocal=lu_reciprocal,
                            slots_by_ordering=dict(plan.slots_by_ordering),
                            n_field_nodes=getattr(prog, "n_field_nodes", None),
                            n_jac_nodes=getattr(jprog, "n_jac_nodes", None),
                            n_dfdt_nodes=getattr(jprog, "n_dfdt_nodes", None),
                            pattern=pattern))


# --------------------------------------------------------------------------------------------
# Saves: the per-save source function (stage C).
# --------------------------------------------------------------------------------------------
@dataclass
class SavePieces:
    """C for ``#define NSRC`` and ``sources(t, y, p, s, out)``; ``nsrow`` = len(s)."""
    c_code: str
    nsrc: int
    nsrow: int
    source: str = "jax"
    info: dict = field(default_factory=dict)
    y_used: tuple = ()       # state components the sources read (for dense_prune)


def save_pieces_from_jax(src_fn, D: int, P: int, nsrow: int = 4) -> SavePieces:
    """Trace ``src_fn(t, y, p, s) -> (NSRC,)`` with ``s`` one srctab row of length
    ``nsrow``; NSRC is read from ``jax.eval_shape``."""
    import jax
    import jax.numpy as jnp

    from gradsolve.cuda import _scalar_ir
    sds = jax.ShapeDtypeStruct
    out = jax.eval_shape(src_fn, sds((), jnp.float64), sds((int(D),), jnp.float64),
                         sds((int(P),), jnp.float64), sds((int(nsrow),), jnp.float64))
    if len(out.shape) != 1:
        raise ValueError(f"sources must return a 1-D array, got shape {out.shape}")
    nsrc = int(out.shape[0])
    prog = _scalar_ir.trace_rhs(src_fn, int(D), int(P), int(nsrow), n_out=nsrc)
    code = _scalar_ir.emit_sources_c(prog)
    # the state components the sources actually read: the "y" input nodes they depend on
    y_used = tuple(sorted({int(prog.params[n]) for n in prog.needed(list(prog.outputs))
                           if prog.ops[n] == "y"}))
    return SavePieces(c_code=code, nsrc=nsrc, nsrow=int(nsrow), source="jax",
                      info=dict(n_sources_nodes=getattr(prog, "n_sources_nodes", None),
                                n_y_used=len(y_used)),
                      y_used=y_used)


def save_pieces_copy_stub(nsrc: int = 5, nsrow: int = 4) -> SavePieces:
    """Stub sources: out[c] = y[c % DIM] (tests of the save machinery)."""
    code = (f"#define NSRC {int(nsrc)}\n"
            "HD inline void sources(real t, const real* REST y, const real* REST p, "
            "const real* REST s, real* REST out) {\n"
            "  (void)t; (void)p; (void)s;\n"
            "  for (int c = 0; c < NSRC; ++c) out[c] = y[c % DIM];\n}\n")
    return SavePieces(c_code=code, nsrc=int(nsrc), nsrow=int(nsrow), source="copy_stub",
                      y_used=None)       # depends on DIM: filled in by generate()


# --------------------------------------------------------------------------------------------
# Emitters for the parts this module owns.
# --------------------------------------------------------------------------------------------
_FAIL = ("{ for (int d = 0; d < DIM; ++d) { ynew[d] = (real)NAN; err[d] = (real)NAN; } "
         "return false; }")


def _check_lines(i: int, rc: int, stages, stats: bool):
    """The residual test after stage i (0-based) for residual mode rc, or [] if stage i is not
    checked. Default (stages None, no stats) reproduces the preprocessor chain of earlier
    builds exactly."""
    fail = (f"{{ *failcode = {i + 1}; {_FAIL} }}" if stats else _FAIL)
    if stages is None and not stats and rc in (0, 1, 2):
        return ["#if GS_RESIDUAL_CHECK == 1",
                f"  if (!lu_residual_ok(vm, u[{i}], rhs, (real)GS_RESID_TOL)) {_FAIL}",
                "#elif GS_RESIDUAL_CHECK == 2",
                f"  if (!resid_normwise_ok(vm, u[{i}], rhs)) {_FAIL}",
                "#endif"]
    sel = (set(range(8)) if rc in (1, 2) else {7}) if stages is None else set(stages)
    if i not in sel or rc == 0:
        return []
    test = {1: f"lu_residual_ok(vm, u[{i}], rhs, (real)GS_RESID_TOL)",
            2: f"resid_normwise_ok(vm, u[{i}], rhs)",
            3: f"resid_cheap_ok(vm, u[{i}], rhs, mnorm)"}[rc]
    return [f"  if (!{test}) {fail}"]


def emit_mnorm(pieces) -> str:
    """m_inf_norm(vm): ||M||_inf = max_i sum_j |M_ij| over the unfactored slots (straight line,
    NNZ_M fabs and adds)."""
    rows = {}
    for (i, j, s) in pieces.entries:
        rows.setdefault(i, []).append(s)
    lines = ["HD inline real m_inf_norm(const real* REST vm) {", "  real mx = (real)0;"]
    for i in sorted(rows):
        lines.append("  mx = fmax(mx, " + " + ".join(f"fabs(vm[{s}])" for s in rows[i]) + ");")
    lines += ["  return mx;", "}"]
    return "\n".join(lines)


def _accum_incremental(A, i) -> bool:
    """stage_accum: stage i's argument is the previous stage's plus one term (A[i, :i-1] == A[i-1, :i-1], the previous row
    has no entry at i - 1, and the previous stage formed ya): Rodas5P's stages 7 and 8 (stiffly accurate)."""
    return (i >= 2 and bool(np.all(A[i, :i - 1] == A[i - 1, :i - 1])) and A[i - 1, i - 1] == 0.0
            and any(A[i - 1, j] != 0.0 for j in range(i - 1)))


def _accum_bnext(A, b) -> bool:
    """stage_accum: y_next = the last stage's argument + b_S u_S (b[:S-1] == A[S-1, :S-1])."""
    S = A.shape[0]
    return bool(np.all(b[:S - 1] == A[S - 1, :S - 1])) and any(A[S - 1, j] != 0.0 for j in range(S - 1))


def emit_stages(dim_unroll=None, rc: int = 1, stages=None, stats: bool = False, accum: bool = False) -> str:
    """The body of rodas5p_attempt after lu_factor: eight stages, each followed by the residual
    check, then y_next and err. All coefficients come from rodas5p_step's stored arrays.
    ``rc`` is the residual mode (0 off, 1 componentwise, 2 normwise, 3 normwise_cheap),
    ``stages`` the checked stages (None: all 8, or the last for mode 3), ``stats`` sets
    ``*failcode`` (stage 1..8, pivot 9) before a safeguard failure returns.
    ``dim_unroll=k`` puts ``#pragma unroll k`` before every loop over DIM here (k = 1 forbids
    unrolling; nvcc otherwise chooses); None (default) emits no pragma.
    accum (stage_accum='running', opt-in): each stage reads u_0..u_{i-1} ONCE (its argument and its (C_ij / h) u_j sum in
    one loop, the C partial held in rhs across the field call: rhs = (f + partial) + hd ft), the arguments of the stages whose
    A row extends the previous one by one term are formed incrementally (ya += a u_{i-1}: Rodas5P's stages 7 and 8), and
    y_next = the last stage's argument + b_S u_S. Same terms, other association: not bitwise."""
    if accum:
        return _emit_stages_accum(dim_unroll, rc, stages, stats)
    A, C, b, bt = _r5._A_STORED, _r5._C_STORED, _r5._B_STORED, _r5._BTILDE_STORED
    c, dd = _r5.RODAS5P_C, _r5.RODAS5P_D
    S = A.shape[0]
    out = [f"  if (!ok) {{ *failcode = 9; {_FAIL} }}" if stats else f"  if (!ok) {_FAIL}"]
    for i in range(S):
        out.append(f"  // stage {i + 1}")
        a_terms = [(j, A[i, j]) for j in range(i) if A[i, j] != 0.0]
        c_terms = [(j, C[i, j]) for j in range(i) if C[i, j] != 0.0]
        has_d = dd[i] != 0.0
        targ = "t" if c[i] == 0.0 else f"t + {_lit(c[i])} * h"
        if a_terms:
            expr = "y[d]" + "".join(f" + {_lit(a)} * u[{j}][d]" for j, a in a_terms)
            out.append(f"  for (int d = 0; d < DIM; ++d) ya[d] = {expr};")
            yarg = "ya"
        else:
            yarg = "y"

        def fcall(dst, targ=targ, yarg=yarg):
            return f"  field({targ}, {yarg}, p, tab, {dst});"
        extra = bool(c_terms) or has_d
        if extra:
            # GS_REUSE_BUFFERS: field writes into rhs and the terms are added in place in the
            # same order, (((f + c0 u0) + c1 u1) ...) + hd ft, so the result is bitwise equal.
            out.append("#if GS_REUSE_BUFFERS")
            out.append(fcall("rhs"))
            out.append("#else")
            out.append(fcall("fa"))
            out.append("#endif")
            out.append("  {")
            for j, cij in c_terms:
                out.append(f"    const real c{j} = {_lit(cij)} / h;")
            if has_d:
                out.append(f"    const real hd = h * {_lit(dd[i])};")
            expr = "GS_FA(d)" + "".join(f" + c{j} * u[{j}][d]" for j, _ in c_terms)
            if has_d:
                out.append("#if HAS_DFDT")
                out.append(f"    for (int d = 0; d < DIM; ++d) rhs[d] = {expr} + hd * ft[d];")
                out.append("#else")
                out.append("    (void)hd;")
                out.append(f"    for (int d = 0; d < DIM; ++d) rhs[d] = {expr};")
                out.append("#endif")
            else:
                out.append(f"    for (int d = 0; d < DIM; ++d) rhs[d] = {expr};")
            out.append("  }")
        else:
            out.append(fcall("rhs"))
        out.append(f"  lu_solve(v, rhs, u[{i}]);")
        # the residual test after the stage solve (rhs holds rhs_i here)
        out.extend(_check_lines(i, rc, stages, stats))
    bterms = [(i, b[i]) for i in range(S) if b[i] != 0.0]
    out.append("  for (int d = 0; d < DIM; ++d) ynew[d] = y[d]"
               + "".join(f" + {_lit(bi)} * u[{i}][d]" for i, bi in bterms) + ";")
    eterms = [(i, bt[i]) for i in range(S) if bt[i] != 0.0]
    if eterms:
        eexpr = " + ".join(f"{_lit(ei)} * u[{i}][d]" for i, ei in eterms)
    else:
        eexpr = "(real)0"
    out.append(f"  for (int d = 0; d < DIM; ++d) err[d] = {eexpr};")
    if dim_unroll is not None:
        k = int(dim_unroll)
        out = [ln for line in out for ln in (
            [line[:len(line) - len(line.lstrip())] + f"#pragma unroll {k}", line]
            if line.lstrip().startswith("for (int d = 0; d < DIM; ++d)") else [line])]
    return "\n".join(out)


def _emit_stages_accum(dim_unroll, rc, stages, stats) -> str:
    """emit_stages with accum=True (see there)."""
    A, C, b, bt = _r5._A_STORED, _r5._C_STORED, _r5._B_STORED, _r5._BTILDE_STORED
    c, dd = _r5.RODAS5P_C, _r5.RODAS5P_D
    S = A.shape[0]
    out = [f"  if (!ok) {{ *failcode = 9; {_FAIL} }}" if stats else f"  if (!ok) {_FAIL}"]
    for i in range(S):
        out.append(f"  // stage {i + 1} (stage_accum)")
        a_terms = [(j, A[i, j]) for j in range(i) if A[i, j] != 0.0]
        c_terms = [(j, C[i, j]) for j in range(i) if C[i, j] != 0.0]
        has_d = dd[i] != 0.0
        targ = "t" if c[i] == 0.0 else f"t + {_lit(c[i])} * h"
        if a_terms and _accum_incremental(A, i):
            aexpr = f"ya[d] + {_lit(A[i, i - 1])} * u[{i - 1}][d]"
        elif a_terms:
            aexpr = "y[d]" + "".join(f" + {_lit(a)} * u[{j}][d]" for j, a in a_terms)
        else:
            aexpr = None
        yarg = "ya" if a_terms else "y"
        if c_terms:
            out.append("  {")
            for j, cij in c_terms:
                out.append(f"    const real c{j} = {_lit(cij)} / h;")
            cexpr = " + ".join(f"c{j} * u[{j}][d]" for j, _ in c_terms)
            if aexpr:
                out.append(f"    for (int d = 0; d < DIM; ++d) {{ ya[d] = {aexpr}; rhs[d] = {cexpr}; }}")
            else:
                out.append(f"    for (int d = 0; d < DIM; ++d) rhs[d] = {cexpr};")
            out.append("  }")
        elif aexpr:
            out.append(f"  for (int d = 0; d < DIM; ++d) ya[d] = {aexpr};")
        if c_terms or has_d:
            if c_terms:
                out.append(f"  field({targ}, {yarg}, p, tab, fa);")
            else:            # the default's text (fuse_start's stage-1 anchor; GS_REUSE_BUFFERS is refused with stage_accum)
                out += ["#if GS_REUSE_BUFFERS", f"  field({targ}, {yarg}, p, tab, rhs);", "#else", f"  field({targ}, {yarg}, p, tab, fa);", "#endif"]
            out.append("  {")
            base = "(fa[d] + rhs[d])" if c_terms else "GS_FA(d)"
            if has_d:
                out.append(f"    const real hd = h * {_lit(dd[i])};")
                out.append("#if HAS_DFDT")
                out.append(f"    for (int d = 0; d < DIM; ++d) rhs[d] = {base} + hd * ft[d];")
                out.append("#else")
                out.append("    (void)hd;")
                out.append(f"    for (int d = 0; d < DIM; ++d) rhs[d] = {base};")
                out.append("#endif")
            else:
                out.append(f"    for (int d = 0; d < DIM; ++d) rhs[d] = {base};")
            out.append("  }")
        else:
            out.append(f"  field({targ}, {yarg}, p, tab, rhs);")
        out.append(f"  lu_solve(v, rhs, u[{i}]);")
        out.extend(_check_lines(i, rc, stages, stats))
    if _accum_bnext(A, b):
        out.append(f"  for (int d = 0; d < DIM; ++d) ynew[d] = ya[d] + {_lit(b[S - 1])} * u[{S - 1}][d];")
    else:
        bterms = [(i, b[i]) for i in range(S) if b[i] != 0.0]
        out.append("  for (int d = 0; d < DIM; ++d) ynew[d] = y[d]" + "".join(f" + {_lit(bi)} * u[{i}][d]" for i, bi in bterms) + ";")
    eterms = [(i, bt[i]) for i in range(S) if bt[i] != 0.0]
    eexpr = " + ".join(f"{_lit(ei)} * u[{i}][d]" for i, ei in eterms) if eterms else "(real)0"
    out.append(f"  for (int d = 0; d < DIM; ++d) err[d] = {eexpr};")
    if dim_unroll is not None:
        k = int(dim_unroll)
        out = [ln for line in out for ln in (
            [line[:len(line) - len(line.lstrip())] + f"#pragma unroll {k}", line]
            if line.lstrip().startswith("for (int d = 0; d < DIM; ++d)") else [line])]
    return "\n".join(out)


def _dense_exprs():
    H = _r5._H_STORED
    out = []
    for r in range(H.shape[0]):
        terms = [(i, H[r, i]) for i in range(H.shape[1]) if H[r, i] != 0.0]
        out.append(" + ".join(f"{_lit(hv)} * u[{i}][d]" for i, hv in terms) or "(real)0")
    return out


def emit_dense(inplace: bool = False) -> str:
    """Body of a dense-output loop over d: D_r[d] = sum_i H[r][i] u[i][d] for r = 0..2 from
    ``_H_STORED`` (exact zeros skipped). ``inplace``: computed into d1..d3, then written over
    u[0..2][d] (stepper-held layout); otherwise written to D[r][d]. Same expressions."""
    ex = _dense_exprs()
    if inplace:
        lines = [f"    const real d{r + 1} = {e};" for r, e in enumerate(ex)]
        lines.append("    u[0][d] = d1; u[1][d] = d2; u[2][d] = d3;")
        return "\n".join(lines)
    return "\n".join(f"      D[{r}][d] = {e};" for r, e in enumerate(ex))


def emit_dense_pruned(idx, kind: str) -> str:
    """Straight-line dense-output code for the state components ``idx`` only (dense_prune).
    ``kind``: "inplace" (u[0..2][i] := D_r[i]), "D" (D[r][i] = ...) or "point" (ys[i] from
    y0, y1, D and theta). Same expressions as the loops, per component, so values are equal."""
    out = []
    if kind == "point":
        for i in idx:
            out.append(f"  ys[{i}] = om * y0[{i}] + th * (y1[{i}] + om * (D[0][{i}] + th * "
                       f"(D[1][{i}] + th * D[2][{i}])));")
        return "\n".join(out)
    if kind == "pointtan":
        for i in idx:
            out.append(_dense_point_tan_expr(str(i), indent="  "))
        return "\n".join(out)
    body = emit_dense(kind == "inplace")
    for i in idx:
        out.append(f"  {{ const int d = {i};\n{body}\n  }}")
    return "\n".join(out)


def normalize_atol_weight(atol_weight, norm_idx, D: int):
    """``atol_weight`` as a tuple of floats, one per norm state in the order of ``norm_idx``
    (None = all D states), or None. Two input forms: a sequence with one weight per norm state,
    or GRAVITAX's lane form ``{state index: w}`` (solvers._LANE_ATOL_WEIGHT): unlisted states get
    1.0, and a listed state outside the norm has no effect (as in the lane, whose norm reads the
    norm states only). Each weight must be finite and > 0."""
    if atol_weight is None:
        return None
    idx = list(range(D)) if norm_idx is None else [int(i) for i in norm_idx]
    n = len(idx)
    if isinstance(atol_weight, dict):
        wd = {}
        for k, v in atol_weight.items():
            if int(k) != k or not 0 <= int(k) < D:
                raise ValueError(f"atol_weight key {k!r} is not a state index in 0..{D - 1}")
            wd[int(k)] = float(v)
        atol_weight = [wd.get(i, 1.0) for i in idx]
    w = np.asarray(atol_weight, dtype=np.float64).reshape(-1)
    if w.size != n:
        raise ValueError(f"atol_weight has {w.size} entries; the norm has {n} states "
                         f"(one weight per norm_idx entry, in its order)")
    if not (np.all(np.isfinite(w)) and np.all(w > 0)):
        raise ValueError(f"atol_weight entries must be finite and > 0, got {tuple(w)}")
    return tuple(float(x) for x in w)


def normalize_psi_until(psi_until, controller, psi_guard):
    """The psi guard's time limit as a float, or None. Allowed only with the gravitax controller
    and a psi_guard; must convert to a finite float."""
    if psi_until is None:
        return None
    if controller != "gravitax" or psi_guard is None:
        raise ValueError("psi_until needs controller='gravitax' and a psi_guard")
    try:
        T = float(psi_until)
    except (TypeError, ValueError):
        raise ValueError(f"psi_until must convert to a finite float, got {psi_until!r}") from None
    if not np.isfinite(T):
        raise ValueError(f"psi_until must be finite, got {psi_until!r}")
    return T


def normalize_norm_window(norm_window, controller, norm_idx, D: int):
    """The time window of extra error-norm states, as (idx, T, n, w), or None.

    ``norm_window`` = (idx, T, n) or (idx, T, n, w), or a dict with keys idx, T, n and optionally w (or atol_weight): the
    states idx enter the gravitax error norm with the weight WT = 1 / (1 + (t / T)^n) of the attempt's start time t
    (n > 0: smooth; n = 0: a hard cut, WT = 1 for t < T and 0 after). w (optional) weights atol per window state, as
    atol_weight does for the norm states (a sequence in idx's order or GRAVITAX's {state index: w} form; default 1).
    The window states must lie outside norm_idx (an explicit list). Gravitax controller only."""
    if norm_window is None:
        return None
    if controller != "gravitax":
        raise ValueError("norm_window applies to the gravitax controller's norm only")
    if isinstance(norm_window, dict):
        nwd = dict(norm_window)
        w = nwd.pop("w", nwd.pop("atol_weight", None))
        try:
            idx, T, n = nwd.pop("idx"), nwd.pop("T"), nwd.pop("n")
        except KeyError as e:
            raise ValueError(f"norm_window needs keys idx, T, n (got {sorted(norm_window)})") from e
        if nwd:
            raise ValueError(f"norm_window: unknown keys {sorted(nwd)}")
    else:
        t_ = tuple(norm_window)
        if len(t_) not in (3, 4):
            raise ValueError(f"norm_window must be (idx, T, n) or (idx, T, n, w), got {norm_window!r}")
        idx, T, n = t_[:3]
        w = t_[3] if len(t_) == 4 else None
    idx = tuple(int(i) for i in np.atleast_1d(idx))
    if not idx or len(set(idx)) != len(idx) or any(i < 0 or i >= int(D) for i in idx):
        raise ValueError(f"norm_window idx {idx!r} must be distinct state indices in 0..{int(D) - 1}")
    if norm_idx is None:
        raise ValueError("norm_window needs an explicit norm_idx (its states must lie outside the norm)")
    if set(idx) & {int(i) for i in norm_idx}:
        raise ValueError(f"norm_window idx {idx!r} overlaps norm_idx {tuple(norm_idx)!r}")
    try:
        T, n = float(T), float(n)
    except (TypeError, ValueError):
        raise ValueError(f"norm_window T and n must be numbers, got {T!r}, {n!r}") from None
    if not (np.isfinite(T) and T > 0):
        raise ValueError(f"norm_window T must be finite and > 0, got {T!r}")
    if not (np.isfinite(n) and n >= 0):
        raise ValueError(f"norm_window n must be finite and >= 0, got {n!r}")
    if w is None:
        wt = (1.0,) * len(idx)
    elif isinstance(w, dict):
        wd = {int(k): float(v) for k, v in w.items()}
        wt = tuple(wd.get(i, 1.0) for i in idx)
    else:
        wt = tuple(float(x) for x in np.asarray(w, dtype=np.float64).reshape(-1))
        if len(wt) != len(idx):
            raise ValueError(f"norm_window w has {len(wt)} entries for {len(idx)} states")
    if not all(np.isfinite(x) and x > 0 for x in wt):
        raise ValueError(f"norm_window w entries must be finite and > 0, got {wt!r}")
    return (idx, T, n, wt)


# Adapted from diffrax (https://github.com/patrick-kidger/diffrax), Apache-2.0; licence in LICENSES/diffrax-Apache-2.0.txt.
def emit_norm_gravitax(norm_idx, psi_guard, D: int, P: int, atol_weight=None, psi_until=None, norm_window=None) -> str:
    """Body of norm_gravitax after ``anynan`` and ``s2`` are declared. ``atol_weight`` (one
    weight per norm state, see :func:`normalize_atol_weight`) scales atol per state:
    sc_i = atol * w_i + max(|y_i|, |y1c_i|) * rtol; None (default) emits the unweighted scale.
    ``psi_until`` = T (None: off; needs a psi_guard): the body reads the attempt's start time ``t``
    (an extra parameter of the device function, see :func:`_psi_until_source`). For t < T the
    arithmetic is the default's; for t >= T the guard term is dropped, the norm is
    sqrt(s2 / len(norm_idx)), and s2 is +inf when err[ig2] or err[ir2] is not finite.
    ``norm_window`` (see :func:`normalize_norm_window`; None: off, the default text): after the norm states and before
    the guard, each window state i adds q * q with q = WT * e_i / sc_i, e_i = err[i] (NaN -> inf), sc_i = atol * w_i +
    fmax(|y_i|, |ynew_i|) * rtol, WT = 1 / (1 + pow(t / T, n)) (n > 0) or (t < T ? 1 : 0) (n = 0): GRAVITAX's JAX lane,
    expression for expression. The divisor is unchanged (len(norm_idx) plus the guard), so the norm states are controlled
    exactly as without the window. The body reads t, as with psi_until."""
    T = normalize_psi_until(psi_until, "gravitax", psi_guard) if psi_until is not None else None
    nwin = normalize_norm_window(norm_window, "gravitax", norm_idx, D) if norm_window is not None else None
    idx = list(range(D)) if norm_idx is None else [int(i) for i in norm_idx]
    if not idx or any(i < 0 or i >= D for i in idx):
        raise ValueError(f"norm_idx {norm_idx!r} out of range for D={D}")
    aw = normalize_atol_weight(atol_weight, norm_idx, D)
    out = []
    for n_, i in enumerate(idx):
        a = "atol" if aw is None else f"atol * (real){_lit(aw[n_])}"
        out.append(f"  {{ real e = err[{i}]; if (isnan(e)) e = (real)INFINITY; "
                   f"real y1c = anynan ? y[{i}] : ynew[{i}]; "
                   f"real sc = {a} + fmax(fabs(y[{i}]), fabs(y1c)) * rtol; "
                   f"real q = e / sc; s2 += q * q; }}")
    if nwin is not None:
        widx, WT, wn, ww = nwin
        wexpr = (f"(t < (real){_lit(WT)}) ? (real)1 : (real)0" if wn == 0
                 else f"(real)1 / ((real)1 + pow(t / (real){_lit(WT)}, (real){_lit(wn)}))")
        terms = []
        for i, wa in zip(widx, ww):
            a = "atol" if wa == 1.0 else f"atol * (real){_lit(wa)}"
            terms.append(f"  {{ real e = err[{i}]; if (isnan(e)) e = (real)INFINITY; "
                         f"real sc = {a} + fmax(fabs(y[{i}]), fabs(ynew[{i}])) * rtol; "
                         f"real q = nw * e / sc; s2 += q * q; }}")
        out.append("  {  // norm_window: states " + ", ".join(str(i) for i in widx) + f" with WT = 1 / (1 + (t / {WT:g})^{wn:g})\n"
                   f"  const real nw = {wexpr};\n" + "\n".join("  " + x for x in terms) + "\n  }")
    nn = len(idx)
    if psi_guard is not None:
        coef, ig2, ir2 = psi_guard
        ig2, ir2 = int(ig2), int(ir2)
        if P < 1:
            raise ValueError("the psi guard reads k = p[0]; it needs NPARAM >= 1")
        if not (0 <= ig2 < D and 0 <= ir2 < D):
            raise ValueError(f"psi guard indices {(ig2, ir2)} out of range for D={D}")
        guard = (f"{{ real eg = err[{ig2}]; if (isnan(eg)) eg = (real)INFINITY; "
                 f"real er = err[{ir2}]; if (isnan(er)) er = (real)INFINITY; "
                 "real k2 = p[0] * p[0]; "
                 f"real extra = ({_lit(coef)} * fabs(eg + er)) / (((real)2.0 * k2) * rtol); "
                 "s2 += extra * extra; }")
        if T is None:
            out.append("  " + guard)
            nn += 1
        else:
            out.append(f"  if (t < (real){_lit(T)}) {{\n    " + guard
                       + f"\n    return sqrt(s2 / (real){nn + 1});\n  }}")
            out.append(f"  if (!(isfinite(err[{ig2}]) && isfinite(err[{ir2}]))) s2 = (real)INFINITY;")
    else:
        out.append("  (void)p;")
    out.append(f"  return sqrt(s2 / (real){nn});")
    return "\n".join(out)


#: Rows of one attempt in the identity trace (trace builds): TRACE_ROWS[name] = row offset, plus the
#: per-direction tangent block; see _trace_source. The C side computes the same offsets (GS_TRW).
TRACE_HEAD = ("t", "h", "enorm", "ok", "keep", "tn", "ptr0", "ptr1", "pend0_0", "pend0_1", "pend1", "mxcsr")


def trace_width(D: int, nt: int) -> int:
    """Rows per attempt of the identity trace: the 12 head rows, y, y_new and err (D each), then per
    direction the tangent in, the tangent out (D each) and the tangent code."""
    return len(TRACE_HEAD) + 3 * int(D) + int(nt) * (2 * int(D) + 1)


_TRACE_DEFS = """
// ---- Same-input identity trace (trace builds only; identity test). Every attempt
// of a trajectory goes to trc[R, n], R = 1 + maxtr * GS_TRW: row 0 the attempt count (all attempts, also
// those past maxtr); attempt m at rows 1 + m * GS_TRW + r: r = 0 t, 1 h, 2 enorm, 3 ok, 4 keep, 5 tn,
// 6 ptr before the saves, 7 ptr after, 8 pend0 before, 9 pend0 after, 10 pend1, 11 the MXCSR the attempt ran
// under (host builds on x86-64; -1 on the card and elsewhere); then y (the attempt's start state), y_new and err
// (DIM each); then per direction k the tangent at the step's start, the tangent at its end and the tangent code
// (0 failed, 1 ok, 2 floor). Rows 5-10 and the tangent rows only on accepted attempts; nothing initialises the
// buffer, so a rejected attempt's rows 5-10 and tangent rows hold whatever the allocator gave. The record /
// replay slots carry the trace (the modes exclude each other).
#define GS_TRACE 1
#define GS_TRW (12 + 3 * DIM + GS_NT * (2 * DIM + 1))
#undef GS_DT_KPARAM
#undef GS_DT_HPARAM
#define GS_DT_KPARAM real* __restrict__ trc, int maxtr,
#define GS_DT_HPARAM , real* trc, int maxtr
"""
_TRACE_FFI = """#undef GS_DT_FRETS
#undef GS_DT_RETS
#undef GS_DT_KCALL
#undef GS_DT_HCALL
#define GS_DT_FRETS ffi::ResultBuffer<ffi::F64> trc,
#define GS_DT_RETS .Ret<ffi::Buffer<ffi::F64>>()
#define GS_DT_KCALL trc->typed_data(), (int)((trc->dimensions().front() - 1) / GS_TRW),
#define GS_DT_HCALL , trc->typed_data(), (int)((trc->dimensions().front() - 1) / GS_TRW)
"""
_TRACE_ATTEMPT = """    if (ntr < maxtr && own) {          // identity trace: the attempt's input and outputs
      *tr_row(ntr, 0) = t; *tr_row(ntr, 1) = h; *tr_row(ntr, 2) = *enorm;
      *tr_row(ntr, 3) = ok ? (real)1 : (real)0; *tr_row(ntr, 4) = (real)0;
#if !defined(__CUDA_ARCH__) && defined(__x86_64__)
      *tr_row(ntr, 11) = (real)__builtin_ia32_stmxcsr();   // the floating-point environment of this attempt
#else
      *tr_row(ntr, 11) = (real)-1;
#endif
      for (int d = 0; d < DIM; ++d) {
        *tr_row(ntr, 12 + d) = y[d]; *tr_row(ntr, 12 + DIM + d) = ynew[d];
        *tr_row(ntr, 12 + 2 * DIM + d) = err[d];
      }
    }
    ++ntr;
"""
_TRACE_TAN = """      {                                 // identity trace: this direction's tangent of the step
        const int m_ = ntr - 1;
        if (m_ >= 0 && m_ < maxtr) {
          const int b_ = 12 + 3 * DIM + kd * (2 * DIM + 1);
          for (int d = 0; d < DIM; ++d) { *tr_row(m_, b_ + d) = ydn[d]; *tr_row(m_, b_ + DIM + d) = yd[d]; }
          *tr_row(m_, b_ + 2 * DIM) = (real)tcode;
          if (own) { *tr_row(m_, 6) = (real)ptr; *tr_row(m_, 8) = (real)pend0; *tr_row(m_, 10) = (real)pend1; }
        }
      }
"""
_TRACE_ACCEPT_END = """    {                                   // identity trace: the accepted step's end and its saves
      const int m_ = ntr - 1;
      if (own && m_ >= 0 && m_ < maxtr) {
        *tr_row(m_, 4) = (real)1; *tr_row(m_, 5) = tn;
        *tr_row(m_, 7) = (real)ptr; *tr_row(m_, 9) = (real)pend0;
      }
    }
"""
_TRACE_STEP_SAVES = r"""
// Same-input identity entry (trace builds, CPU only; identity test): one attempt from (t, y)
// with step h, exactly as TrajStepper::attempt, and, with accept, the accepted step's tangent along each
// direction and the saves it contains, exactly as accept_tan_dir (the card trace's ptr0 / pend0 / pend1
// and tn), without the commit. Inputs per direction k: yd[k DIM + d], pd[k GS_PW + c]; tabd, tsd and srowd
// are the group's interleaved rows (offset by k here, as the kernel does). Outputs: ynew, err, enorm, ok;
// ydn[k DIM + d], tcode[k]; S[j NSRC + c] and dS[(k nsave + j) NSRC + c] for the saves the step writes;
// ptr_out[0] = ptr and ptr_out[1] = pend0 after the saves (direction 0). csr_in >= 0 (x86-64): the MXCSR to run
// under (e.g. the one a trace recorded for the attempt: XLA's CPU threads flush subnormals, a ctypes caller's thread
// may not), restored on return; *csr_out = the MXCSR the entry ran under (-1 off x86-64). Returns the attempt's flag.
extern "C" int gs_rodas5p_step_saves(const double* y, const double* p, const double* tab, double t,
                                     double h, double tn, double rtol, double atol, const double* yd,
                                     const double* pd, const double* tabd, const double* ts,
                                     const double* srow, const int* live, int nsave,
                                     const double* tsd, const double* srowd, int ptr0, int pend0,
                                     int pend1, int accept, double* ynew, double* err,
                                     double* enorm, int* ok, double* ydn, int* tcode, double* S,
                                     double* dS, int* ptr_out, int csr_in, int* csr_out) {
#if defined(__x86_64__)
  const unsigned gs_csr_saved = __builtin_ia32_stmxcsr();
  if (csr_in >= 0) __builtin_ia32_ldmxcsr((unsigned)csr_in);
  *csr_out = (int)__builtin_ia32_stmxcsr();
#else
  (void)csr_in;
  *csr_out = -1;
#endif
  TrajStepper s;
  real pl[NPARAM + 1];
  for (int d = 0; d < DIM; ++d) s.y[d] = y[d];
  for (int c = 0; c < NPARAM; ++c) pl[c] = p[c];
  s.p = pl; s.tab = tab; s.rtol = (real)rtol; s.atol = (real)atol;
  s.tcur = (real)t; s.hcur = (real)0; s.hlast = (real)0; s.tfail = 0; s.tflo = 0; s.own = true;
  s.trc = nullptr; s.trn = 0; s.maxtr = 0; s.ntr = 0; s.kd = 0;      // no trace inside the entry
  s.ts = ts; s.srow = srow; s.S = S; s.sn = 1; s.col = 0; s.nsave = nsave; s.ptr = ptr0;
#if GS_LIVE
  s.live = live;
#else
  (void)live;
#endif
  s.pend0 = pend0; s.pend1 = pend1;
  real e;
  bool r = s.attempt((real)t, (real)h, &e);
  for (int d = 0; d < DIM; ++d) { ynew[d] = s.ynew[d]; err[d] = s.err[d]; }
  *enorm = e; *ok = r ? 1 : 0;
  ptr_out[0] = ptr0; ptr_out[1] = pend0;
  if (accept) {
    for (int k = 0; k < GS_NT; ++k) {
      real pdl[NPARAM + 1];
      for (int d = 0; d < DIM; ++d) s.yd[d] = yd[(long long)k * DIM + d];
      for (int c = 0; c < NPARAM; ++c) pdl[c] = pd[(long long)k * GS_PW + c];
      s.pd = pdl;
      s.tabd = (NTAB > 0) ? tabd + k : tabd;
      s.tsd = tsd + k; s.srowd = srowd + k; s.dS = dS + (long long)k * nsave * NSRC;
      s.own = (k == 0); s.kd = k; s.tfail = 0; s.tflo = 0;
      s.ptr = ptr0; s.pend0 = pend0;
      s.accept_tan_dir((real)t, (real)h, (real)tn);
      for (int d = 0; d < DIM; ++d) ydn[(long long)k * DIM + d] = s.yd[d];
      tcode[k] = s.tfail ? 0 : (s.tflo ? 2 : 1);
      if (k == 0) { ptr_out[0] = s.ptr; ptr_out[1] = s.pend0; }
    }
  }
#if defined(__x86_64__)
  __builtin_ia32_ldmxcsr(gs_csr_saved);
#endif
  return r ? 1 : 0;
}
"""
_TRACE_EDITS = (   # (anchor, replacement), each anchor exactly once in the final source
    ("#else\n  #define GS_DT_KPARAM\n  #define GS_DT_HPARAM\n#endif\n",
     "#else\n  #define GS_DT_KPARAM\n  #define GS_DT_HPARAM\n#endif\n" + _TRACE_DEFS),
    ("#else\n  #define GS_DT_FARGS\n  #define GS_DT_FRETS\n  #define GS_DT_ARGS\n  #define GS_DT_RETS\n"
     "  #define GS_DT_KCALL\n  #define GS_DT_HCALL\n#endif\n",
     "#else\n  #define GS_DT_FARGS\n  #define GS_DT_FRETS\n  #define GS_DT_ARGS\n  #define GS_DT_RETS\n"
     "  #define GS_DT_KCALL\n  #define GS_DT_HCALL\n#endif\n" + _TRACE_FFI),
    ("struct TanCtx {\n  const real* pd; const real* tabd; real t1d; bool own;\n",
     "struct TanCtx {\n  const real* pd; const real* tabd; real t1d; bool own;\n"
     "  real* trc; long long trn; int maxtr, kd;   // identity trace: this trajectory's column, its direction\n"),
    ("  int tst = 0;\n#endif\n#if GS_SAVES\n  SaveCtx sv;\n",
     "  tc.trc = trc + tid; tc.trn = n; tc.maxtr = maxtr; tc.kd = kdir;\n"
     "  int tst = 0;\n#endif\n#if GS_SAVES\n  SaveCtx sv;\n"),
    ("    int tst = 0;\n#endif\n#if GS_SAVES\n    SaveCtx sv;\n",
     "    tc.trc = trc + j; tc.trn = n; tc.maxtr = maxtr; tc.kd = kdir;\n"
     "    int tst = 0;\n#endif\n#if GS_SAVES\n    SaveCtx sv;\n"),
    ("  bool own;                  // direction 0: writes the primal outputs\n",
     "  bool own;                  // direction 0: writes the primal outputs\n"
     "  real* trc = nullptr; long long trn = 0; int maxtr = 0, ntr = 0, kd = 0;   // identity trace; direction\n"
     "  HD real* tr_row(int m, int r) { return trc + (1 + (long long)m * GS_TRW + r) * trn; }\n"),
    ("  s.pd = tc->pd; s.tabd = tc->tabd; s.own = tc->own; s.tfail = 0; s.tflo = 0;\n",
     "  s.pd = tc->pd; s.tabd = tc->tabd; s.own = tc->own; s.tfail = 0; s.tflo = 0;\n"
     "  s.trc = tc->trc; s.trn = tc->trn; s.maxtr = tc->maxtr; s.ntr = 0; s.kd = tc->kd;\n"),
    ("  int st = drive(s, t0, t1, dt0, max_steps, na, nr);\n",
     "  int st = drive(s, t0, t1, dt0, max_steps, na, nr);\n"
     "  if (s.own) s.trc[0] = (real)s.ntr;   // identity trace: every attempt, also past maxtr\n"),
    ("    return ok;\n#endif\n  }\n#if GS_NT\n  // Accepted step",
     _TRACE_ATTEMPT + "    return ok;\n#endif\n  }\n#if GS_NT\n  // Accepted step"),
    ("      if (tcode == 0) ++tfail; else if (tcode == 2) ++tflo;\n",
     "      if (tcode == 0) ++tfail; else if (tcode == 2) ++tflo;\n" + _TRACE_TAN),
    ("#if GS_DT_REPLAY\n    for (int d = 0; d < DIM; ++d) ydprev[d] = ydn[d];\n#endif\n  }\n",
     _TRACE_ACCEPT_END + "#if GS_DT_REPLAY\n    for (int d = 0; d < DIM; ++d) ydprev[d] = ydn[d];\n#endif\n  }\n"),
    ("#endif  // !__CUDACC__", _TRACE_STEP_SAVES + "#endif  // !__CUDACC__"),
)


def _trace_source(src: str) -> str:
    """The identity trace (identity test): per-attempt writes into the record / replay slots and the
    CPU entry gs_rodas5p_step_saves. Applied last; every anchor must occur exactly once, so the production
    source (trace off) is untouched, byte for byte."""
    for old, new in _TRACE_EDITS:
        if src.count(old) != 1:
            raise RuntimeError(f"trace: anchor not found exactly once: {old[:60]!r} ({src.count(old)})")
        src = src.replace(old, new)
    return src


# Adapted from diffrax (https://github.com/patrick-kidger/diffrax), Apache-2.0; licence in LICENSES/diffrax-Apache-2.0.txt.
def _controller_defines(controller: str) -> str:
    if controller == "gradsolve":
        m = _r5.RODAS5P_METHOD
        return "\n".join([
            "#define GS_CONTROLLER 0",
            f"#define SAFETY {_lit(_method.SAFETY)}",
            f"#define ERR_FLOOR {_lit(_method.ERR_FLOOR)}",
            f"#define FAC_MIN {_lit(_method.FAC_MIN)}",
            f"#define FAC_MAX {_lit(_method.FAC_MAX)}",
            f"#define NEG_BETA1 {_lit(-m.beta1)}",
            f"#define BETA2 {_lit(m.beta2)}",
        ])
    if controller == "gravitax":
        cfg = GRAVITAX_CL_CONTROLLER
        eo = cfg["error_order"]
        # Same expressions, same evaluation order as controller_adapt.
        coeff1 = (cfg["icoeff"] + cfg["pcoeff"] + cfg["dcoeff"]) / eo
        coeff2 = -(cfg["pcoeff"] + 2.0 * cfg["dcoeff"]) / eo
        coeff3 = cfg["dcoeff"] / eo

        def fac(name, cf):     # the _zero_coeff short-circuit: literal 1, not x**0
            return (f"#define {name}(x) ((real)1.0)" if cf == 0
                    else f"#define {name}(x) pow((x), (real){_lit(cf)})")
        return "\n".join([
            "#define GS_CONTROLLER 1",
            fac("GV_FACTOR1", coeff1), fac("GV_FACTOR2", coeff2), fac("GV_FACTOR3", coeff3),
            f"#define GV_SAFETY {_lit(cfg['safety'])}",
            f"#define GV_FACTORMIN {_lit(cfg['factormin'])}",
            f"#define GV_FACTORMAX {_lit(cfg['factormax'])}",
        ])
    raise ValueError(f"controller must be 'gradsolve' or 'gravitax', got {controller!r}")


# --------------------------------------------------------------------------------------------
# The gravitax-family step controller (GS_CONTROLLER 1). The drive function lives here, not in the
# template, so that the default (GRAVITAX's CL_CONTROLLER via controller_adapt) is emitted as the
# exact text of earlier builds (byte-identical generated source for ctrl=None), and the
# parameterised controller (ctrl=...) is ONE formula in ONE place: _ctrl_drive_lines.
# --------------------------------------------------------------------------------------------
# Adapted from diffrax (https://github.com/patrick-kidger/diffrax), Apache-2.0; licence in LICENSES/diffrax-Apache-2.0.txt.
_GRAVITAX_DRIVE = '''template <class S>
HD inline int drive(S& s, real t0, real t1, real dt0, int max_steps, int* na_out, int* nr_out) {
  real fl = t1;                                                   // t1 minus 100 ulp
  for (int i = 0; i < 100; ++i) fl = nextafter(fl, -(real)INFINITY);
  real t = t0;
  real tnext = t + dt0;
  if (tnext > fl) tnext = t1;
  real prev_inv = (real)1, prev_prev_inv = (real)1;
  int na = 0, nr = 0, status = 0;
  while (t < t1) {
    if (na + nr >= max_steps) { status = 1; break; }
    real dt_eff = tnext - t;
    real scaled;
    (void)s.attempt(t, dt_eff, &scaled);
    bool keep = scaled < (real)1;                                 // NaN compares false: reject
    real inv = (real)1 / scaled;
    real f1 = GV_FACTOR1(inv);
    real f2 = GV_FACTOR2(prev_inv);
    real f3 = GV_FACTOR3(prev_prev_inv);
    real fmn = keep ? (real)1 : (real)GV_FACTORMIN;
    real fmx = keep ? (real)GV_FACTORMAX : (real)GV_SAFETY;
    real fac = (real)GV_SAFETY * f1 * f2 * f3;
    fac = (fac < fmn) ? fmn : fac;                                // np.clip, NaN propagates
    fac = (fac > fmx) ? fmx : fac;
    real dt_new = dt_eff * fac;
    if (inv == (real)0 || isinf(inv) || isnan(inv)) inv = (real)1;
    if (keep) { prev_prev_inv = prev_inv; prev_inv = inv; }      // shift in on accept only
#if GS_SAVES
    if (keep) { s.accept(t, dt_eff, tnext); t = tnext; ++na; } else { ++nr; }
#else
    if (keep) { t = tnext; s.accept(); ++na; } else { ++nr; }
#endif
    t = (t1 < t) ? t1 : t;                                        // min(t, t_end)
    real cand = t + dt_new;
    if (cand > fl) cand = keep ? t1 : t + (real)0.5 * (t1 - t);
    tnext = cand;
    s.trace(keep ? 1 : 0, dt_new, prev_inv, prev_prev_inv);
  }
  *na_out = na; *nr_out = nr;
  return status;
}'''

#: Named parameter sets for ``ctrl``. One parameterised controller:
#:
#: form "diffrax", the only form (controller_adapt's arithmetic, parameterised): per attempt
#:     keep = scaled < 1 (NaN rejects);  inv = 1/scaled;
#:     factor = safety * inv**beta_err * prev_inv**(-beta_prev)
#:     clipped to accept_clip if keep else reject_clip (NaN propagates); h_next = h * factor;
#:     a zero, infinite or NaN inv is reset to 1; on keep: prev_inv = inv (1 before the first).
#:
#: Two behaviours lie outside the controller, in code shared with ctrl=None: the gravitax norm turns
#: a NaN in the error vector into inf (reject with the factor reject_clip[0]), and a first step
#: t0 + dt0 within 100 ulp of t1 is rounded to t1.
#:
#: It keeps record_one_k's end-of-interval logic (t1 minus 100 ulp floor; an accepted
#: crossing goes to t1, a rejected one to half the remaining interval) and max_steps over
#: attempts, because the lane runs in GRAVITAX's loop.
#:
#: Adapted from diffrax (https://github.com/patrick-kidger/diffrax), Apache-2.0; licence in LICENSES/diffrax-Apache-2.0.txt.
#: Method: K. Gustafsson, Control theoretic techniques for stepsize selection in explicit Runge-Kutta
#: methods, ACM Trans. Math. Softw. 17(4), 533-554 (1991), doi:10.1145/210232.210242; G. Söderlind, Automatic
#: control and adaptive time-stepping, Numer. Algorithms 31, 281-310 (2002), doi:10.1023/A:1021160023092;
#: G. Söderlind, Digital filters in adaptive time-stepping, ACM Trans. Math. Softw. 29(1), 1-26 (2003),
#: doi:10.1145/641876.641877.
CTRL_PRESETS = {
    # GRAVITAX's CL_CONTROLLER expressed as a parameter set (bitwise equal to ctrl=None).
    "gravitax-cl": dict(form="diffrax", safety=0.9, beta_err=(0.80 + 0.25 + 0.0) / 5.0,
                        beta_prev=(0.25 + 2.0 * 0.0) / 5.0, accept_clip=(1.0, 10.0),
                        reject_clip=(0.2, 0.9), history="accept"),
}
_CTRL_KEYS = ("form", "safety", "beta_err", "beta_prev", "accept_clip", "reject_clip", "history")


def normalize_ctrl(ctrl):
    """``ctrl`` as a validated dict of floats (None stays None; a preset name is looked up).
    ``form`` defaults to "diffrax" and ``history`` to "accept"."""
    if ctrl is None:
        return None
    if isinstance(ctrl, str):
        if ctrl not in CTRL_PRESETS:
            raise ValueError(f"unknown ctrl preset {ctrl!r}; known: {sorted(CTRL_PRESETS)}")
        ctrl = CTRL_PRESETS[ctrl]
    c = dict(ctrl)
    c.setdefault("history", "accept")
    c.setdefault("form", "diffrax")
    extra = set(c) - set(_CTRL_KEYS)
    missing = set(_CTRL_KEYS) - set(c)
    if extra or missing:
        raise ValueError(f"ctrl keys: missing {sorted(missing)}, unknown {sorted(extra)}")
    if c["history"] != "accept":
        raise ValueError("ctrl history: only 'accept' (history advanced on accepted steps)")
    if c["form"] != "diffrax":
        raise ValueError(f"ctrl form must be 'diffrax' (the only allowed form), got {c['form']!r}")
    out = dict(form=str(c["form"]), safety=float(c["safety"]), beta_err=float(c["beta_err"]),
               beta_prev=float(c["beta_prev"]),
               accept_clip=(float(c["accept_clip"][0]), float(c["accept_clip"][1])),
               reject_clip=(float(c["reject_clip"][0]), float(c["reject_clip"][1])),
               history="accept")
    for k in ("accept_clip", "reject_clip"):
        if not out[k][0] <= out[k][1]:
            raise ValueError(f"ctrl {k} must be (lo, hi) with lo <= hi, got {out[k]}")
    return out


def ctrl_key(ctrl):
    """Hashable canonical form of ``ctrl`` (None for GRAVITAX's default controller)."""
    c = normalize_ctrl(ctrl)
    return None if c is None else tuple((k, c[k]) for k in _CTRL_KEYS)


# The decision-and-update block of the default drive, replaced as a whole for ctrl=...
_DEFAULT_BLOCK = (
    "    bool keep = scaled < (real)1;                                 // NaN compares false: reject\n"
    "    real inv = (real)1 / scaled;\n"
    "    real f1 = GV_FACTOR1(inv);\n"
    "    real f2 = GV_FACTOR2(prev_inv);\n"
    "    real f3 = GV_FACTOR3(prev_prev_inv);\n"
    "    real fmn = keep ? (real)1 : (real)GV_FACTORMIN;\n"
    "    real fmx = keep ? (real)GV_FACTORMAX : (real)GV_SAFETY;\n"
    "    real fac = (real)GV_SAFETY * f1 * f2 * f3;\n"
    "    fac = (fac < fmn) ? fmn : fac;                                // np.clip, NaN propagates\n"
    "    fac = (fac > fmx) ? fmx : fac;\n"
    "    real dt_new = dt_eff * fac;\n"
    "    if (inv == (real)0 || isinf(inv) || isnan(inv)) inv = (real)1;\n"
    "    if (keep) { prev_prev_inv = prev_inv; prev_inv = inv; }      // shift in on accept only")


# Adapted from diffrax (https://github.com/patrick-kidger/diffrax), Apache-2.0; licence in LICENSES/diffrax-Apache-2.0.txt.
def _ctrl_block(form: str) -> str:
    """THE parameterised controller (ONE place): the decision-and-update block for ``form``."""
    if form != "diffrax":
        raise ValueError(f"ctrl form must be 'diffrax', got {form!r}")
    return (
        "    bool keep = scaled < (real)1;                                 // NaN rejects\n"
        "    real inv = (real)1 / scaled;\n"
        "    real f1 = GV_FACTOR1(inv);                                    // inv^beta_err\n"
        "    real f2 = GV_FACTOR2(prev_inv);                               // prev_inv^-beta_prev\n"
        "    real fmn = keep ? (real)GV_ACC_LO : (real)GV_REJ_LO;\n"
        "    real fmx = keep ? (real)GV_ACC_HI : (real)GV_REJ_HI;\n"
        "    real fac = (real)GV_SAFETY * f1 * f2;\n"
        "    fac = (fac < fmn) ? fmn : fac;                                // NaN propagates\n"
        "    fac = (fac > fmx) ? fmx : fac;\n"
        "    real dt_new = dt_eff * fac;\n"
        "    if (inv == (real)0 || isinf(inv) || isnan(inv)) inv = (real)1;\n"
        "    if (keep) { prev_prev_inv = prev_inv; prev_inv = inv; }      // on accept only")


def emit_gravitax_drive(ctrl=None) -> str:
    """The gravitax-family drive: today's text for ctrl=None, else the same function with its
    decision-and-update block replaced by :func:`_ctrl_block` for the ctrl's form."""
    if ctrl is None:
        return _GRAVITAX_DRIVE
    c = normalize_ctrl(ctrl)
    assert _GRAVITAX_DRIVE.count(_DEFAULT_BLOCK) == 1
    head = (f"// parameterised controller (ctrl, form {c['form']!r}); see "
            "_rodas5p_codegen.CTRL_PRESETS for the formula.\n")
    return head + _GRAVITAX_DRIVE.replace(_DEFAULT_BLOCK, _ctrl_block(c["form"]))


# Adapted from diffrax (https://github.com/patrick-kidger/diffrax), Apache-2.0; licence in LICENSES/diffrax-Apache-2.0.txt.
def _ctrl_defines(ctrl) -> str:
    """Defines of the parameterised controller (GS_CONTROLLER 1 with ctrl)."""
    c = normalize_ctrl(ctrl)

    def fac(name, cf):     # a zero exponent contributes the literal 1, as controller_adapt
        return (f"#define {name}(x) ((real)1.0)" if cf == 0
                else f"#define {name}(x) pow((x), (real){_lit(cf)})")
    e1, e2 = c["beta_err"], -c["beta_prev"]     # inv^beta_err, prev_inv^-beta_prev
    lines = ["#define GS_CONTROLLER 1", "#define GS_CTRL_PARAM 1",
             fac("GV_FACTOR1", e1), fac("GV_FACTOR2", e2),
             f"#define GV_SAFETY {_lit(c['safety'])}",
             f"#define GV_ACC_LO {_lit(c['accept_clip'][0])}",
             f"#define GV_ACC_HI {_lit(c['accept_clip'][1])}",
             f"#define GV_REJ_LO {_lit(c['reject_clip'][0])}",
             f"#define GV_REJ_HI {_lit(c['reject_clip'][1])}"]
    return "\n".join(lines)

@dataclass
class Generated:
    source: str
    key: str
    D: int
    P: int
    L: int
    n_slot: int
    has_dfdt: bool
    controller: str
    pieces_source: str
    info: dict
    nsrc: int = 0
    nsrow: int = 0
    nt: int = 0              # forward-sensitivity directions (0: the forward kernel)
    live: bool = False       # the build takes a live mask over the saves (GS_LIVE)
    dt_mode: str = ""        # "record" or "replay" (frozen-mesh oracle builds), "trace" (identity trace), else ""
    mutate: int = 0          # test-only tangent mutation (GS_TAN_MUTATE)
    tan_late: bool = False   # per-direction start times (GS_TAN_LATE; prepare_device tan_start)


# --------------------------------------------------------------------------------------------
# cpu_threads: the CPU build's loop over trajectories on several threads (latency mode).
# --------------------------------------------------------------------------------------------
_HOST_THREADS = r"""#include <atomic>
#include <cfenv>
#include <cstdlib>
#include <thread>
#include <vector>
// cpu_threads=True: the host loop over trajectories runs on several threads. Trajectories are taken
// one at a time, in index order, from an atomic counter (the dynamic schedule with chunk 1), so a
// caller that orders them longest first (prepare's order=) starts the slowest first. Thread count at
// call time: GRADSOLVE_CPU_THREADS, else OMP_NUM_THREADS, else 1. Every trajectory runs the code of
// the serial loop on its own columns, so the results are bitwise those of the serial build. The
// worker threads first take the calling thread's floating-point environment (fegetenv/fesetenv:
// rounding mode and, on x86-64 and AArch64, flush-to-zero; XLA's CPU threads flush denormals), so a
// trajectory gives the same bits whichever thread runs it.
#define GS_CPU_THREADS 1
inline int gs_cpu_threads() {
  const char* s = std::getenv("GRADSOLVE_CPU_THREADS");
  if (s == nullptr || *s == 0) s = std::getenv("OMP_NUM_THREADS");
  int k = (s != nullptr && *s != 0) ? std::atoi(s) : 1;
  return k < 1 ? 1 : k;
}
template <class F> inline void gs_run_host(long long n, F& one) {
  long long nt = gs_cpu_threads();
  if (nt > n) nt = n;
  if (nt <= 1) { for (long long j = 0; j < n; ++j) one(j); return; }
  std::atomic<long long> next(0);
  std::fenv_t env;
  std::fegetenv(&env);
  auto work = [&]() { for (long long j = next.fetch_add(1); j < n; j = next.fetch_add(1)) one(j); };
  auto worker = [&]() { std::fesetenv(&env); work(); };
  std::vector<std::thread> pool;
  pool.reserve((size_t)(nt - 1));
  for (long long t = 1; t < nt; ++t) pool.emplace_back(worker);
  work();
  for (auto& th : pool) th.join();
}

"""
_HOST_FN = "// CPU loop over trajectories, shared by the CPU FFI handler and the standalone program.\ninline void solve_all_host("
_HOST_LOOP_OPEN = "  for (long long j = 0; j < n; ++j) {\n    real y[DIM], pl[NPARAM + 1];\n    for (int i = 0; i < DIM; ++i) y[i] = y0[(long long)i * n + j];"
_HOST_LOOP_CLOSE = "    nacc[j] = na; nrej[j] = nr; status[j] = st;\n  }\n}\n\n// Controller conformance entry"


# The same loop in the template with the forward-sensitivity build (GS_NT): an inner loop
# over the directions, direction 0 writing the primal outputs. Threaded, each (trajectory, direction)
# is one work item, direction fastest (the CUDA kernel's thread order), so the NT directions of the
# longest trajectory start first; with GS_NT = 0 the preprocessed result is token for token the
# rewrite above.
_HOST_LOOP_OPEN_NT = ("  for (long long j = 0; j < n; ++j) {\n#if GS_NT\n"
                      "   for (int kdir = 0; kdir < GS_NT; ++kdir) {\n#endif\n"
                      "    real y[DIM], pl[NPARAM + 1];\n"
                      "    for (int i = 0; i < DIM; ++i) y[i] = y0[(long long)i * n + j];")
_HOST_LOOP_CLOSE_NT = ("    nacc[j] = na; nrej[j] = nr; status[j] = st;\n#if GS_NT\n    }\n   }\n"
                       "#endif\n  }\n}\n\n// Controller conformance entry")


_HOST_SHARED_SERIAL = "  for (long long j = 0; j < n; ++j) gs_sh(j);   // threaded builds: the work items of gs_run_host\n"


def _thread_host_loop(src: str) -> str:
    """Rewrite the serial host loop of the filled template as the threaded one (cpu_threads=True):
    the loop body becomes a lambda of j (of the work item j * GS_NT + kdir with GS_NT), run by
    :data:`_HOST_THREADS`'s gs_run_host. Each anchor must occur exactly once, so a template change
    cannot silently skip the rewrite."""
    nt_form = src.count(_HOST_LOOP_OPEN_NT) == 1
    anchors = (_HOST_FN, _HOST_LOOP_OPEN_NT, _HOST_LOOP_CLOSE_NT) if nt_form else (
        _HOST_FN, _HOST_LOOP_OPEN, _HOST_LOOP_CLOSE)
    for a in anchors:
        if src.count(a) != 1:
            raise RuntimeError(f"cpu_threads: template anchor not found exactly once: {a[:60]!r}")
    src = src.replace(_HOST_FN, _HOST_THREADS + _HOST_FN)
    if src.count(_HOST_SHARED_SERIAL) != 1:
        raise RuntimeError("cpu_threads: the shared-primal host loop's anchor not found exactly once")
    src = src.replace(_HOST_SHARED_SERIAL, "  gs_run_host(n, gs_sh);   // one work item per trajectory (shared primal)\n")
    if not nt_form:
        src = src.replace(_HOST_LOOP_OPEN, _HOST_LOOP_OPEN.replace(
            "  for (long long j = 0; j < n; ++j) {", "  auto gs_one = [&](long long j) {", 1))
        return src.replace(_HOST_LOOP_CLOSE, "    nacc[j] = na; nrej[j] = nr; status[j] = st;\n  };\n"
                           "  gs_run_host(n, gs_one);\n}\n\n// Controller conformance entry")
    src = src.replace(_HOST_LOOP_OPEN_NT, _HOST_LOOP_OPEN_NT.replace(
        "  for (long long j = 0; j < n; ++j) {\n#if GS_NT\n"
        "   for (int kdir = 0; kdir < GS_NT; ++kdir) {\n#endif\n",
        "#if GS_NT\n  auto gs_one = [&](long long jk) {\n"
        "   const long long j = jk / GS_NT; const int kdir = (int)(jk % GS_NT);\n   {\n"
        "#else\n  auto gs_one = [&](long long j) {\n#endif\n", 1))
    return src.replace(_HOST_LOOP_CLOSE_NT, "    nacc[j] = na; nrej[j] = nr; status[j] = st;\n"
                       "#if GS_NT\n    }\n   }\n#endif\n  };\n#if GS_NT\n"
                       "  gs_run_host(n * GS_NT, gs_one);\n#else\n  gs_run_host(n, gs_one);\n#endif\n"
                       "}\n\n// Controller conformance entry")


# --------------------------------------------------------------------------------------------
# fuse_start: one evaluation of the right-hand side's primal at the step start (forward builds).
# --------------------------------------------------------------------------------------------
# Every attempt evaluates f, J and df/dt at the same (t, y): field, jac_slots and dfdt each recompute the
# whole primal (for GRAVITAX's recombination field 27 libm calls each). The three generated bodies share
# the scalar IR's global value names, so the fused body is the union of their statements (one statement
# per name; the same name must carry the same text) in dependency order. Every value is computed by the
# same expression as before, so the CPU build (no contraction) gives bitwise the results of the default.
_FUSE_FNS = (("field", "dy"), ("jac_slots", "v"), ("dfdt", "ft"))
_FUSE_STMT = re.compile(r"^\s*const (\w+) (_[a-z]\w*) = (.*);\s*$")
_FUSE_NAME = re.compile(r"\b_[a-z]\d+(?:_s\d+)?\b")
_FUSE_HEAD = "HD inline void {}(real t, const real* REST y, const real* REST p, const real* REST tab, real* REST {})\n{{\n"
_FUSE_CALLS_OLD = ("#if HAS_DFDT\n  real ft[DIM];\n  dfdt(t, y, p, tab, ft);\n#endif\n"
                   "  // M = I/(h gamma) - J in the slot array.\n"
                   "  for (int s = 0; s < NSLOT; ++s) v[s] = (real)0;\n  jac_slots(t, y, p, tab, v);\n")
_FUSE_CALLS_NEW = ("  real ft[DIM];\n"
                   "  // M = I/(h gamma) - J in the slot array; f (stage 1), J and df/dt at (t, y) from one primal\n"
                   "  // evaluation (fuse_start).\n"
                   "  for (int s = 0; s < NSLOT; ++s) v[s] = (real)0;\n  field_jac_dfdt(t, y, p, tab, fa, v, ft);\n")
_FUSE_STAGE1_OLD = "#else\n  field(t, y, p, tab, fa);\n#endif\n"
_FUSE_STAGE1_NEW = "#else\n  // fa: written by field_jac_dfdt at the step start (fuse_start)\n#endif\n"


def _fuse_body(src: str, name: str, out: str):
    head = _FUSE_HEAD.format(name, out)
    if src.count(head) != 1:
        return None
    i = src.index(head) + len(head)
    return src[i:src.index("\n}\n", i)].split("\n")


def _fuse_start_source(src: str) -> str:
    """The source with field_jac_dfdt (f, J and df/dt at (t, y) from one primal evaluation) called once at
    the step start in place of dfdt + jac_slots + the stage-1 field. dfdt is absent for an autonomous
    right-hand side (HAS_DFDT 0); then ft is not written and not read. Raises ValueError when a body or an
    anchor is not in the expected generated form."""
    stmts, order, outs = {}, [], []
    for fn, out in _FUSE_FNS:
        lines = _fuse_body(src, fn, out)
        if lines is None:
            if fn == "dfdt" and "#define HAS_DFDT 0" in src:
                continue
            raise ValueError(f"fuse_start: the generated {fn} body was not found exactly once")
        for ln in lines:
            s = ln.strip()
            if not s or s.startswith("//") or re.fullmatch(r"(\(void\)\w+;\s*)+", s):
                continue
            m = _FUSE_STMT.match(ln)
            if m:
                nm = m.group(2)
                if nm in stmts:
                    if stmts[nm] != s:
                        raise ValueError(f"fuse_start: {nm} has two different definitions")
                    continue
                stmts[nm] = s
                order.append(nm)
            elif re.match(rf"^{out}\[\d+\] = [^;]*;$", s):
                outs.append(s)
            else:
                raise ValueError(f"fuse_start: unexpected statement in the generated {fn}: {s[:80]!r}")
    deps = {nm: [d for d in _FUSE_NAME.findall(stmts[nm].split("=", 1)[1]) if d in stmts and d != nm]
            for nm in order}
    done, seq = set(), []
    for root in order:                     # depth-first, definitions before uses, first-seen order otherwise
        stack = [(root, iter(deps[root]))]
        while stack:
            cur, it = stack[-1]
            nxt = next((d for d in it if d not in done), None)
            if nxt is not None:
                stack.append((nxt, iter(deps[nxt])))
                continue
            stack.pop()
            if cur not in done:
                done.add(cur)
                seq.append(cur)
    body = "".join(f"    {stmts[nm]}\n" for nm in seq) + "".join(f"    {o}\n" for o in outs)
    fused = ("HD inline void field_jac_dfdt(real t, const real* REST y, const real* REST p, const real* REST tab,\n"
             "                               real* REST dy, real* REST v, real* REST ft)\n{\n    (void)t; (void)y; (void)p; (void)tab; (void)ft;\n"
             + body + "}\n\n")
    for old, what in ((_FUSE_CALLS_OLD, "the step-start calls"), (_FUSE_STAGE1_OLD, "the stage-1 field call")):
        if src.count(old) != 1:
            raise ValueError(f"fuse_start: template anchor for {what} not found exactly once")
    head = _FUSE_HEAD.format("field", "dy")
    src = src.replace(head, fused + head, 1)
    return src.replace(_FUSE_CALLS_OLD, _FUSE_CALLS_NEW).replace(_FUSE_STAGE1_OLD, _FUSE_STAGE1_NEW)


# --------------------------------------------------------------------------------------------
# tan_diag: the tangent residual diagnostic (CPU build of a tangent kernel only). The
# template is unchanged; the diagnostic is inserted here, so every other build is byte-identical.
# --------------------------------------------------------------------------------------------
_TAN_DIAG_C = r"""#if GS_TAN_DIAG && !defined(__CUDACC__)
// Diagnostic build only (tan_diag=True, CPU). Per tangent stage solve that fails the componentwise residual test:
// one GS_TAN_DIAG line (the (trajectory, direction), stage, t, h; the normwise backward error
// ||r||_inf / (||b||_inf + ||M||_inf ||x||_inf); the scales max|x| / max|y| and max|yd| / max|y|; the pivot growth
// max|LU slot| / max|M slot|), then one GS_TAN_ROW line per failing row i: |r_i|, a_i = |b_i| + sum_j |M_ij x_j|,
// |b_i|, |x_i|, and the row sum of |M_ij|.
#include <cstdio>
static thread_local long long gs_diag_j = -1;
static thread_local int gs_diag_k = -1;
inline void gs_tan_diag(int stage, int code, real t, real h, const real* vm, const real* v, const real* x,
                        const real* b, const real* y, const real* yd) {
  real mx[DIM], ax[DIM], va[NNZ_M], xa[DIM], ones[DIM], rs[DIM];
  for (int s = 0; s < NNZ_M; ++s) va[s] = fabs(vm[s]);
  for (int d = 0; d < DIM; ++d) { xa[d] = fabs(x[d]); ones[d] = (real)1; }
  lu_matvec(vm, x, mx);
  lu_matvec(va, xa, ax);
  lu_matvec(va, ones, rs);
  real rmax = (real)0, bmax = (real)0, xmax = (real)0, ymax = (real)0, ydmax = (real)0, mnorm = (real)0;
  real vmax = (real)0, mmax = (real)0;
  for (int s = 0; s < NNZ_M; ++s) mmax = fmax(mmax, fabs(vm[s]));
  for (int s = 0; s < NSLOT; ++s) vmax = fmax(vmax, fabs(v[s]));
  for (int d = 0; d < DIM; ++d) {
    rmax = fmax(rmax, fabs(b[d] - mx[d])); bmax = fmax(bmax, fabs(b[d])); xmax = fmax(xmax, fabs(x[d]));
    ymax = fmax(ymax, fabs(y[d])); ydmax = fmax(ydmax, fabs(yd[d])); mnorm = fmax(mnorm, rs[d]);
  }
  std::fprintf(stderr, "GS_TAN_DIAG traj %lld dir %d stage %d code %d t %.6e h %.3e normwise %.3e xmax/ymax %.3e "
               "ydmax/ymax %.3e ymax %.3e growth %.3e\n", gs_diag_j, gs_diag_k, stage + 1, code, (double)t, (double)h,
               (double)(rmax / (bmax + mnorm * xmax)), (double)(xmax / ymax), (double)(ydmax / ymax), (double)ymax,
               (double)(vmax / mmax));
  for (int d = 0; d < DIM; ++d) {
    const real r = fabs(b[d] - mx[d]), a = fabs(b[d]) + ax[d];
    if (!(r <= (real)GS_RESID_TOL * a))
      std::fprintf(stderr, "GS_TAN_ROW traj %lld dir %d stage %d row %d r %.3e a %.3e b %.3e x %.3e rowsum %.3e\n",
                   gs_diag_j, gs_diag_k, stage + 1, d, (double)r, (double)a, (double)fabs(b[d]), (double)fabs(x[d]),
                   (double)rs[d]);
  }
}
#endif
"""
_TAN_DIAG_FN_ANCHOR = "HD_ATTEMPT int tangent_step(real t, real h, const real* REST y, real (*u)[DIM],"
_TAN_DIAG_HOST_ANCHOR = ("    tc.tabd = (NTAB > 0) ? dtab + (long long)group[j] * (long long)NTAB * GS_NT + kdir : dtab;\n")


# The tangent stage solves' residual test (with an absolute floor, added so that a direction at the scale of the smallest normal double is not flagged): row i
# passes if |r_i| <= tol a_i (lu_residual_ok, componentwise) or |r_i| <= tol a_i + GS_TAN_FLOOR * sum_j |M_ij|,
# GS_TAN_FLOOR = 1e4 DBL_MIN; returns 0 (fail), 1 (pass) or 2 (pass, at least one row only through the floor).
# Made from lu_residual_ok's generated text, so the rows and slots are those of the primal's test.
TAN_FLOOR_DEFINE = "#define GS_TAN_FLOOR (1e4 * 2.2250738585072014e-308)   /* 1e4 DBL_MIN */"
_RES_OK_HEAD = ("HD inline bool lu_residual_ok(const real* REST m, const real* REST x, const real* REST b,\n"
                "                              real tol) {\n  bool ok = true;\n")
_RES_ROW = re.compile(r"  \{ const real r = (b\[\d+\][^;]*);\n    const real a = ([^;]*);\n"
                      r"    ok = ok & \(fabs\(r\) <= tol \* a\); \}\n")


def tan_residual_source(src: str) -> str:
    """lu_residual_tan, the floored copy of the generated lu_residual_ok (see above)."""
    i = src.find(_RES_OK_HEAD)
    if i < 0 or src.count(_RES_OK_HEAD) != 1:
        raise RuntimeError("tangent residual test: lu_residual_ok not found exactly once")
    j = src.index("  return ok;\n}\n", i)
    body = src[i + len(_RES_OK_HEAD):j]
    rows = _RES_ROW.findall(body)
    if not rows or len(_RES_ROW.sub("", body).strip()) != 0:
        raise RuntimeError("tangent residual test: unexpected lu_residual_ok layout")
    out = ["HD inline int lu_residual_tan(const real* REST m, const real* REST x, const real* REST b, real tol) {",
           "  bool ok = true, fl = false;"]
    for r, a in rows:
        q = " + ".join(f"fabs(m[{k}])" for k in re.findall(r"fabs\(m\[(\d+)\] \* x\[\d+\]\)", a))
        out += [f"  {{ const real r = {r};", f"    const real a = {a};", f"    const real q = {q or '(real)0'};",
                "    const bool p = fabs(r) <= tol * a;",
                "    const bool pf = p || fabs(r) <= tol * a + (real)GS_TAN_FLOOR * q;",
                "    ok = ok & pf; fl = fl | (pf & !p); }"]
    out += ["  return ok ? (fl ? 2 : 1) : 0;", "}", ""]
    return "\n".join(out)


# fp_mode (diagnostic, CPU build, x86-64): the host loop reports the caller's MXCSR (FTZ bit 15, DAZ bit 6) once,
# and with "ftz" / "noftz" forces both bits on / off for the call (workers copy it through fesetenv), restoring the
# caller's MXCSR at the end; "probe" only reports. Threaded builds also report the MXCSR a worker sees (first 4).
_FP_MODES = {"probe": 0, "ftz": 1, "noftz": 2}
_FP_HEAD = """#if defined(__x86_64__)
#include <xmmintrin.h>
#endif
#include <atomic>
#include <cstdio>
#define GS_FP_MODE %d
static std::atomic<int> gs_fp_lines(0);
"""
_FP_ENTRY = """#if defined(__x86_64__)
  const unsigned gs_csr0 = _mm_getcsr();
  if (gs_fp_lines.fetch_add(1) < 4)
    std::fprintf(stderr, "GS_FP host-loop entry mxcsr 0x%04x FTZ %u DAZ %u (mode %d)\\n", gs_csr0, (gs_csr0 >> 15) & 1u,
                 (gs_csr0 >> 6) & 1u, GS_FP_MODE);
#if GS_FP_MODE == 1
  _mm_setcsr(gs_csr0 | 0x8040u);
#elif GS_FP_MODE == 2
  _mm_setcsr(gs_csr0 & ~0x8040u);
#endif
#else
  if (gs_fp_lines.fetch_add(1) < 1) std::fprintf(stderr, "GS_FP not x86-64: MXCSR not read, mode ignored\\n");
#endif
"""
_FP_WORKER_OLD = "  auto worker = [&]() { std::fesetenv(&env); work(); };"
_FP_WORKER_NEW = """  auto worker = [&]() {
    std::fesetenv(&env);
#if defined(__x86_64__)
    if (gs_fp_lines.fetch_add(1) < 8) {
      const unsigned c = _mm_getcsr();
      std::fprintf(stderr, "GS_FP worker mxcsr 0x%04x FTZ %u DAZ %u\\n", c, (c >> 15) & 1u, (c >> 6) & 1u);
    }
#endif
    work();
  };"""
_FP_END = "\n}\n\n// Controller conformance entry"


def _fp_mode_source(src: str, mode: str) -> str:
    """Insert the floating-point-environment probe / override (see above); each anchor must occur once."""
    if mode not in _FP_MODES:
        raise ValueError(f"fp_mode must be one of {sorted(_FP_MODES)}")
    i = src.find("inline void solve_all_host(")
    if i < 0 or src.count("inline void solve_all_host(") != 1 or src.count(_FP_END) != 1:
        raise RuntimeError("fp_mode: host-loop anchors not found exactly once")
    j = src.index("\n#endif\n", i) + len("\n#endif\n")
    src = src[:j] + _FP_ENTRY + src[j:]
    src = src.replace(_FP_END, "\n#if defined(__x86_64__)\n  _mm_setcsr(gs_csr0);\n#endif" + _FP_END)
    if src.count(_FP_WORKER_OLD) == 1:
        src = src.replace(_FP_WORKER_OLD, _FP_WORKER_NEW)
    return _FP_HEAD % _FP_MODES[mode] + src


# tan_errnorm (option, off by default): the tangent in the step-size error norm.
# Each (trajectory, direction) item solves its tangent stages in EVERY attempt, forms the tangent of the
# embedded error e_dot = sum_i btilde_i u_dot_i (exact at the attempt's h), and the controller takes
# max(primal norm, tangent norm), the tangent norm being GRAVITAX's RMS over the norm states with
# sc_i = atol w_i + rtol max(|y_dot_i|, |ynew_dot_i|) (no psi-guard term; a non-finite tangent norm is left out).
# On accept the attempt's tangent is committed; on reject it is discarded.
_EN_MEMBER_OLD = "  int tflo;                  // tangent steps that passed only through the absolute floor\n"
_EN_ATTEMPT_OLD = ("    *enorm = ok ? norm_gravitax(y, ynew, err, p, rtol, atol) : (real)INFINITY;\n"
                   "    return ok;\n")
_EN_ACCEPT_OLD = "      const int tcode = tangent_step(t, h, y, u, v, vm, p, pd, tab, tabd, yd, ud);\n"
_EN_FN_ANCHOR = "HD_ATTEMPT int tangent_step(real t, real h, const real* REST y, real (*u)[DIM],"


def _tan_errnorm_source(src: str, norm_idx, atol_weight, D: int) -> str:
    """Insert the tangent error-norm option (see above); each anchor must occur exactly once."""
    for a in (_EN_MEMBER_OLD, _EN_ATTEMPT_OLD, _EN_ACCEPT_OLD, _EN_FN_ANCHOR):
        if src.count(a) != 1:
            raise RuntimeError(f"tan_errnorm: anchor not found exactly once: {a[:60]!r}")
    bt = _r5._BTILDE_STORED
    terms = [(i, bt[i]) for i in range(bt.shape[0]) if bt[i] != 0.0]
    eexpr = " + ".join(f"{_lit(e)} * ud[{i}][d]" for i, e in terms) or "(real)0"
    idx = list(range(D)) if norm_idx is None else [int(i) for i in norm_idx]
    aw = normalize_atol_weight(atol_weight, norm_idx, D)
    rows = []
    for n_, i in enumerate(idx):
        a = "atol" if aw is None else f"atol * (real){_lit(aw[n_])}"
        rows.append(f"  {{ real sc = {a} + fmax(fabs(yd[{i}]), fabs(ydt[{i}])) * rtol; "
                    f"real q = e[{i}] / sc; s2 += q * q; }}")
    fns = ("// tan_errnorm: the tangent of the embedded error and its norm\n"
           "HD inline void tan_err(real (*ud)[DIM], real* REST e) {\n"
           f"  for (int d = 0; d < DIM; ++d) e[d] = {eexpr};\n}}\n"
           "HD inline real norm_tan(const real* REST yd, const real* REST ydt, const real* REST e, real rtol,\n"
           "                        real atol) {\n  real s2 = (real)0;\n" + "\n".join(rows)
           + f"\n  return sqrt(s2 / (real){len(idx)});\n}}\n\n")
    src = src.replace(_EN_FN_ANCHOR, fns + _EN_FN_ANCHOR)
    src = src.replace(_EN_MEMBER_OLD, _EN_MEMBER_OLD
                      + "  real ydt[DIM];             // tan_errnorm: the attempt's tangent, committed on accept\n"
                      + "  int tcode_t;               // tan_errnorm: the attempt's tangent residual code\n")
    src = src.replace(_EN_ATTEMPT_OLD,
                      "    *enorm = ok ? norm_gravitax(y, ynew, err, p, rtol, atol) : (real)INFINITY;\n"
                      "    if (ok && isfinite(*enorm)) {        // tan_errnorm: this attempt's tangent and its error\n"
                      "      for (int d = 0; d < DIM; ++d) ydt[d] = yd[d];\n"
                      "      tcode_t = tangent_step(t, h, y, u, v, vm, p, pd, tab, tabd, ydt, ud);\n"
                      "      real edot[DIM];\n"
                      "      tan_err(ud, edot);\n"
                      "      const real et = norm_tan(yd, ydt, edot, rtol, atol);\n"
                      "      if (isfinite(et) && et > *enorm) *enorm = et;\n"
                      "    }\n"
                      "    return ok;\n")
    src = src.replace(_EN_ACCEPT_OLD,
                      "      const int tcode = tcode_t;     // tan_errnorm: solved in the accepted attempt\n"
                      "      for (int d = 0; d < DIM; ++d) yd[d] = ydt[d];\n")
    return "#define GS_TAN_ERRNORM 1\n" + src


# --------------------------------------------------------------------------------------------
# tan_late (opt-in): per-direction start times of the forward sensitivities. Column NPARAM
# of the per-direction parameter tangent dp (GS_PW becomes NPARAM + 1) carries the direction's start time
# t_s (prepare_device's tan_start; -inf = from t0, the default). On an accepted step that ends at or before
# t_s the direction's tangent step is skipped and its state tangent, start tangent and stage tangents are
# held at zero, so the dense tangent output and the source tangents at the saves of that step see a zero
# state tangent (the moving-save, table and parameter terms of sources_dot stay exact). A step that ends
# after t_s takes the tangent step from zero. The primal is untouched (tangents never enter the step
# control), so y, the step counts and S are bitwise those of the build without the option.
# --------------------------------------------------------------------------------------------
_TL_PW_OLD = "  #define GS_PW (NPARAM > 0 ? NPARAM : 1)"
_TL_PW_NEW = ("  #define GS_PW (NPARAM + 1)   // tan_late: column NPARAM of dp is the direction's start time\n"
              "  #define GS_TAN_LATE 1")
_TL_COPIES = (("for (int c = 0; c < NPARAM; ++c) pdl[c] = dp[", "for (int c = 0; c < GS_PW; ++c) pdl[c] = dp["),
              ("for (int c = 0; c < NPARAM; ++c) pdk[k][c] = dp[", "for (int c = 0; c < GS_PW; ++c) pdk[k][c] = dp["))
_TL_ACCEPT_OLD = "      const int tcode = tangent_step(t, h, y, u, v, vm, p, pd, tab, tabd, yd, ud);\n"
_TL_ACCEPT_NEW = ("      int tcode = 1;\n"
                  "      if (tn <= pd[NPARAM]) {   // tan_late: the step ends before this direction starts: held at zero\n"
                  "        for (int d = 0; d < DIM; ++d) { yd[d] = (real)0; ydn[d] = (real)0; }\n"
                  "        for (int s = 0; s < 8; ++s) for (int d = 0; d < DIM; ++d) ud[s][d] = (real)0;\n"
                  "      } else {\n"
                  "        tcode = tangent_step(t, h, y, u, v, vm, p, pd, tab, tabd, yd, ud);\n"
                  "      }\n")


def _tan_late_source(src: str) -> str:
    """Insert tan_late (see above). The GS_PW define and the accept-path call must occur exactly once; the dp
    copy loops at least twice (the device kernel and the host loop of the per-thread mapping)."""
    for a in (_TL_PW_OLD, _TL_ACCEPT_OLD):
        if src.count(a) != 1:
            raise RuntimeError(f"tan_late: anchor not found exactly once: {a[:60]!r}")
    if src.count(_TL_COPIES[0][0]) < 2:
        raise RuntimeError("tan_late: the per-thread dp copy loops were not found")
    src = src.replace(_TL_PW_OLD, _TL_PW_NEW).replace(_TL_ACCEPT_OLD, _TL_ACCEPT_NEW)
    for old, new in _TL_COPIES:
        src = src.replace(old, new)
    return src


# --------------------------------------------------------------------------------------------
# tan_precision="float32" (opt-in; per-thread tangent builds): the TANGENT arithmetic in float (typedef treal),
# the primal, its LU factors and every kernel input / output in double. A text transform of the generated source:
#   - the tangent pieces (field_dot, jac_slots_dot, dfdt_dot, sources_dot): every SSA node that depends on a tangent input
#     (ydot, pdot, TABDOT, SDOT, tdot) is declared treal and its primal operands are cast to treal, so the tangent chain runs
#     in float; the primal nodes stay double; the tangent outputs (dydot, vd, ftdot, outdot) are treal arrays;
#   - tangent_step: md, ftd, yad, fad, rhs, mu, yd, ud in treal; the stage solves use lu_solve_t on a treal copy of the
#     primal LU slots (made once per accepted step) and lu_matvec_t; the stage coefficients are treal;
#   - the stepper's ud / yd, the dense tangent output (treal overloads of dense_coeffs_to / dense_coeffs_full_to,
#     dense_point_tan), the save path (ydn, ysd, outd) in treal; dS and dyf are written as double.
# Needs tan_check="off" (no tangent residual test in float), tan_field="code", no shared_primal / warp / record / replay /
# trace / mutate / tan_diag / tan_errnorm, and a float64 primal (precision="float64").
# --------------------------------------------------------------------------------------------
_TF_TANGENT_FNS = ("field_dot", "jac_slots_dot", "dfdt_dot", "sources_dot")
_TF_TAN_OUT = {"field_dot": "dydot", "jac_slots_dot": "vd", "dfdt_dot": "ftdot", "sources_dot": "outdot"}
_TF_STMT = re.compile(r"^(\s*)const real (_v\d+) = (.*);\s*$")
_TF_LEAF = re.compile(r"ydot\[|pdot\[|TABDOT\(|SDOT\(|\btdot\b")


def _tf_cast_primal(expr: str, tan: set) -> str:
    """Cast the primal operands of a tangent node's expression to treal (SSA names not in tan, y / p / s / tab loads,
    t, pdot loads, TABDOT / SDOT loads, tdot, (real) literals)."""
    def var(m):
        v = m.group(0)
        return v if v in tan else f"((treal){v})"
    out = re.sub(r"\b_v\d+\b", var, expr)
    out = re.sub(r"\b(y|p|s|tab|pdot)\[([^\]]*)\]", lambda m: f"((treal){m.group(1)}[{m.group(2)}])", out)
    out = re.sub(r"\b(TABDOT|SDOT)\(([^()]*)\)", lambda m: f"((treal){m.group(1)}({m.group(2)}))", out)
    out = re.sub(r"(?<![\w.])(tdot|t)(?![\w\[(])", lambda m: f"((treal){m.group(1)})", out)
    return out.replace("(real)(", "(treal)(")


def _tf_retype_fn(src: str, name: str, body_float: bool = True) -> str:
    head = f"HD inline void {name}("
    if src.count(head) != 1:
        raise RuntimeError(f"tan_precision: {name} not found exactly once")
    i = src.index(head)
    j = src.index("\n}\n", i)
    fn = src[i:j]
    sig_end = fn.index(")\n{")
    sig, body = fn[:sig_end], fn[sig_end:]
    sig = sig.replace("const real* REST ydot", "const treal* REST ydot")
    outn = _TF_TAN_OUT[name]
    if f"real* REST {outn}" not in sig:
        raise RuntimeError(f"tan_precision: {name}'s tangent output {outn} not in its signature")
    sig = sig.replace(f"real* REST {outn}", f"treal* REST {outn}")
    if not body_float:              # tan_precision="mixed": the pieces compute in double, only their tangent I/O is float
        return src[:i] + sig + body + src[j:]
    tan, lines = set(), []
    for ln in body.split("\n"):
        m = _TF_STMT.match(ln)
        if m and (_TF_LEAF.search(m.group(3)) or any(v in tan for v in re.findall(r"\b_v\d+\b", m.group(3)))):
            tan.add(m.group(2))
            ln = f"{m.group(1)}const treal {m.group(2)} = {_tf_cast_primal(m.group(3), tan)};"
        lines.append(ln)
    return src[:i] + sig + "\n".join(lines) + src[j:]


def _tf_clone(src: str, head: str, new_name: str, repl) -> str:
    """Insert after the function starting with head a copy renamed new_name, transformed by repl(text)."""
    if src.count(head) != 1:
        raise RuntimeError(f"tan_precision: {head[:50]!r} not found exactly once")
    i = src.index(head)
    j = src.index("\n}\n", i) + 3
    fn = src[i:j]
    old_name = re.search(r"void (\w+)\(", head).group(1)
    clone = repl(fn.replace(f"void {old_name}(", f"void {new_name}(", 1))
    return src[:j] + clone + src[j:]


_TF_SUBS = (   # (old, new, count expected or None = at least one)
    ("  real ud[8][DIM], yd[DIM];  // this direction's tangent stages and state tangent",
     "  treal ud[8][DIM], yd[DIM];  // this direction's tangent stages and state tangent (tan_precision float32)", 1),
    ("                             real* REST yd, real (*ud)[DIM]) {\n  (void)vm;\n  real md[NNZ_M];",
     "                             treal* REST yd, treal (*ud)[DIM]) {\n  (void)vm;\n  treal md[NNZ_M];", 1),
    ("  for (int s = 0; s < NNZ_M; ++s) md[s] = (real)0;\n  jac_slots_dot(", "  for (int s = 0; s < NNZ_M; ++s) md[s] = (treal)0;\n  jac_slots_dot(", 1),
    ("  real ft[DIM], ftd[DIM];\n  dfdt_dot(", "  real ft[DIM]; treal ftd[DIM];\n  dfdt_dot(", 1),
    ("  real ya[DIM], yad[DIM], fa[DIM], fad[DIM], rhs[DIM], mu[DIM];\n  bool ok = true, fl = false;",
     "  real ya[DIM], fa[DIM]; treal yad[DIM], fad[DIM], rhs[DIM], mu[DIM];\n  bool ok = true, fl = false;\n"
     "  treal vt[NSLOT];   // tan_precision float32: the primal LU slots in float for the tangent solves\n"
     "  for (int s = 0; s < NSLOT; ++s) vt[s] = (treal)v[s];", 1),
    ("    real ydn[DIM];\n    for (int d = 0; d < DIM; ++d) ydn[d] = yd[d];", "    treal ydn[DIM];\n    for (int d = 0; d < DIM; ++d) ydn[d] = yd[d];", 1),
    ("real Dp[4][DIM], Dd[4][DIM];", "real Dp[4][DIM]; treal Dd[4][DIM];", None),
    ("        real ysd[DIM];", "        treal ysd[DIM];", None),
    ("        real ys[DIM], ysd[DIM];", "        real ys[DIM]; treal ysd[DIM];", None),
    ("real out[NSRC], outd[NSRC];", "real out[NSRC]; treal outd[NSRC];", None),
    ("      real ydl[DIM], pdl[NPARAM + 1], udl[8][DIM];", "      treal ydl[DIM]; real pdl[NPARAM + 1]; treal udl[8][DIM];", 1),
    ("HD void emit_tan(int j, real tj, real tjd, const real* ys, const real* ysd) {",
     "HD void emit_tan(int j, real tj, real tjd, const real* ys, const treal* ysd) {", 1),
    ("const real* REST yd0, const real* REST yd1, real (*Dd)[DIM],\n                               real th, real sc, real* REST ysd) {",
     "const treal* REST yd0, const treal* REST yd1, treal (*Dd)[DIM],\n                               real th, real sc, treal* REST ysd) {", 1),
)


def _tan_f32_source(src: str, pieces_float: bool = True, double_fns=()) -> str:
    """Insert tan_precision="float32" (see above). Every anchor must be found as expected. pieces_float=False
    (tan_precision="mixed"): the tangent pieces keep their arithmetic in double (only their tangent inputs / outputs are float),
    for right-hand sides whose tangent intermediates leave the float range (the massive C_l launch 1). double_fns
    (tan_precision="float32_dt64"): these piece functions keep their arithmetic in double while the others run in float (the
    massive launch 1's only float overflow is a primal a^-6 factor, ~3e50 at early times, inside dfdt_dot, the tangent of the
    time derivative: one call per tangent step)."""
    if src.count("typedef double real;\n") != 1:
        raise RuntimeError("tan_precision: 'typedef double real;' not found exactly once")
    src = src.replace("typedef double real;\n", "typedef double real;\ntypedef float treal;   // tan_precision float32: the tangent arithmetic\n#define GS_TAN_F32 1\n", 1)
    for name in _TF_TANGENT_FNS:
        if f"HD inline void {name}(" in src:
            src = _tf_retype_fn(src, name, body_float=pieces_float and name not in double_fns)
    src = _tf_clone(src, "HD inline void lu_solve(const real* REST v, const real* REST b, real* REST x)", "lu_solve_t",
                    lambda f: f.replace("const real* REST v, const real* REST b, real* REST x", "const treal* REST v, const treal* REST b, treal* REST x")
                               .replace("const real ", "const treal ").replace("(real)", "(treal)"))
    src = _tf_clone(src, "HD inline void lu_matvec(const real* REST m, const real* REST x, real* REST y)", "lu_matvec_t",
                    lambda f: re.sub(r"\bx\[(\d+)\]", r"((treal)x[\1])", f.replace(
                        "const real* REST m, const real* REST x, real* REST y", "const treal* REST m, const real* REST x, treal* REST y")))
    for head in ("HD inline void dense_coeffs_to(real (*u)[DIM], real (*D)[DIM]) {",
                 "HD inline void dense_coeffs_full_to(real (*u)[DIM], real (*D)[DIM]) {"):
        if head in src:
            name = re.search(r"void (\w+)\(", head).group(1)
            src = _tf_clone(src, head, name, lambda f: f.replace("(real (*u)[DIM], real (*D)[DIM])", "(treal (*u)[DIM], treal (*D)[DIM])", 1))
    for old, new, cnt in _TF_SUBS:
        n = src.count(old)
        if (cnt is not None and n != cnt) or n == 0:
            raise RuntimeError(f"tan_precision: anchor {old[:60]!r} found {n} times")
        src = src.replace(old, new)
    # the tangent stages (inside tangent_step only)
    i = src.index("int tangent_step(")
    j = src.index("\n}\n", i)
    ts = src[i:j]
    if "lu_residual_tan(" in ts:
        raise RuntimeError("tan_precision float32 needs tan_check='off'")
    ts = ts.replace("lu_matvec(md, ", "lu_matvec_t(md, ")
    ts = re.sub(r"lu_solve\(v, rhs, ud\[(\d+)\]\)", r"lu_solve_t(vt, rhs, ud[\1])", ts)
    ts = re.sub(r"const real (c\d+) = (\([^)]*\)) / h;", r"const treal \1 = (treal)(\2 / h);", ts)
    ts = re.sub(r"const real hd = h \* (\([^)]*\));", r"const treal hd = (treal)(h * \1);", ts)
    ts = re.sub(r"(yad\[d\] = yd\[d\][^;]*;)", lambda m: re.sub(r"(\((?:-)?[0-9][0-9.e+-]*\)) \*", r"(treal)\1 *", m.group(1)), ts)
    ts = re.sub(r"(yd\[d\] = yd\[d\][^;]*;)", lambda m: re.sub(r"(\((?:-)?[0-9][0-9.e+-]*\)) \*", r"(treal)\1 *", m.group(1)), ts)
    ts = re.sub(r"(yad\[d\] = yad\[d\][^;]*;|yd\[d\] = yad\[d\][^;]*;)", lambda m: re.sub(r"(\((?:-)?[0-9][0-9.e+-]*\)) \*", r"(treal)\1 *", m.group(1)), ts)   # stage_accum
    ts = ts.replace("mu[d] = (real)0", "mu[d] = (treal)0").replace("ftd[d] = (real)0", "ftd[d] = (treal)0")
    return src[:i] + ts + src[j:]


def _tan_diag_source(src: str) -> str:
    """Insert the diagnostic: ``#define GS_TAN_DIAG 1``, the reporting function before tangent_step,
    and the (trajectory, direction) bookkeeping in the host loop. Each anchor must occur once."""
    for a in (_TAN_DIAG_FN_ANCHOR, _TAN_DIAG_HOST_ANCHOR):
        if src.count(a) != 1:
            raise RuntimeError(f"tan_diag: anchor not found exactly once: {a[:60]!r}")
    src = src.replace(_TAN_DIAG_FN_ANCHOR, _TAN_DIAG_C + _TAN_DIAG_FN_ANCHOR)
    src = src.replace(_TAN_DIAG_HOST_ANCHOR, _TAN_DIAG_HOST_ANCHOR
                      + "#if GS_TAN_DIAG\n    gs_diag_j = j; gs_diag_k = kdir;\n#endif\n")
    return "#define GS_TAN_DIAG 1\n" + src


_PU_SIG_OLD = "const real* REST p, real rtol, real atol) {\n  bool anynan = false;"
_PU_CALL_OLD = "norm_gravitax(y, ynew, err, p, rtol, atol)"


def _psi_until_source(src: str) -> str:
    """psi_until: the attempt's start time `t` (in scope at both call sites, the template's attempt and
    the tan_errnorm one) becomes the last argument of norm_gravitax."""
    if src.count(_PU_SIG_OLD) != 1:
        raise RuntimeError("psi_until: norm_gravitax signature anchor not found exactly once")
    n = src.count(_PU_CALL_OLD)
    if n < 1:
        raise RuntimeError("psi_until: no norm_gravitax call found")
    src = src.replace(_PU_SIG_OLD, _PU_SIG_OLD.replace("real atol)", "real atol, real t)"))
    return src.replace(_PU_CALL_OLD, "norm_gravitax(y, ynew, err, p, rtol, atol, t)")


# --------------------------------------------------------------------------------------------
# precision="float32" (opt-in): the whole kernel in single precision. The float64
# source is untouched: every change below is applied only when precision == "float32".
# --------------------------------------------------------------------------------------------
# Residual-test tolerances of the float32 kernel. The float64 kernel's 1e-8 (componentwise) is
# 4.5e7 double epsilons; in float32 the computed residual alone carries ~ (row nnz + 1) * 6e-8 of
# |b| + |M||x|, so the test must sit well above that. 1e-4 still rejects a solve whose pivot growth
# leaves fewer than ~4 correct digits in a row.
F32_RESID_TOL = 1e-4
F32_RESID_TOL_CHEAP = 1e-5
# Absolute term of the float32 componentwise test, per unit of the row scale max_j |M_ij|
# (see _float32_residual_floor); FLT_MIN is 1.2e-38.
F32_RESID_FLOOR = 1e-32
# A decimal floating literal not already suffixed and not part of an identifier or a longer number.
_F32_LIT = re.compile(r"(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])")


def _check_float32_options(*, tangents, dt_mode, mutate, tan_diag, tan_errnorm, shared_primal,
                           fp_mode, src_dtype):
    # A live mask (GS_LIVE) is allowed: it is an S32 argument and only skips dead saves (
    # the massless C_l build); the forward run of a live build passes real_dtype to call_rodas5p_fwd_tan.
    bad = [n for n, on in (("record/replay/trace", dt_mode), ("mutate", mutate),
                           ("tan_diag", tan_diag), ("tan_errnorm", tan_errnorm),
                           ("shared_primal", shared_primal), ("fp_mode", fp_mode is not None)) if on]
    if bad:
        raise NotImplementedError(f"precision='float32' is not available with {', '.join(bad)}")
    if src_dtype != "float64":
        raise ValueError("precision='float32' already stores S as float32; leave src_dtype at its default")


# src_dtype="float32" in a float64 TANGENT build: the source tangents dS are stored as float32 like S
# (GS_SREAL / GS_SRC_FFI), the arithmetic stays float64; the writes convert at the store. Text edits on the filled
# template (FFI dtype ffi::F64), each anchor found exactly once; builds without tangents or with src_dtype="float64"
# never reach this, so their sources and keys are unchanged.
_TAN_DS_F32_EDITS = (
    ("      real* __restrict__ dS, int* __restrict__ tstatus,", "      GS_SREAL* __restrict__ dS, int* __restrict__ tstatus,"),
    ("real* dyf, real* dS, int* tstatus", "real* dyf, GS_SREAL* dS, int* tstatus"),
    ("  real* dS;                // this direction's source tangents", "  GS_SREAL* dS;            // this direction's source tangents"),
    ("  real* dSA[GS_NT];", "  GS_SREAL* dSA[GS_NT];"),
    ("const real* tsd; const real* srowd; real* dS;", "const real* tsd; const real* srowd; GS_SREAL* dS;"),
    ("ffi::ResultBuffer<ffi::F64> dyf, ffi::ResultBuffer<ffi::F64> dS,", "ffi::ResultBuffer<ffi::F64> dyf, ffi::ResultBuffer<GS_SRC_FFI> dS,"),
    ("  #define GS_TAN_RETS .Ret<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>() \\\n      .Ret<ffi::Buffer<ffi::S32>>()",
     "  #define GS_TAN_RETS .Ret<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<GS_SRC_FFI>>() \\\n      .Ret<ffi::Buffer<ffi::S32>>()"),
)


def _tan_sources_float32(src: str) -> str:
    for old, new in _TAN_DS_F32_EDITS:
        n = src.count(old)
        if n != 1:
            raise RuntimeError(f"src_dtype='float32' with tangents: anchor {old[:60]!r} found {n} times")
        src = src.replace(old, new)
    return src


def _float32_residual_floor(src: str) -> str:
    """Componentwise residual test of the float32 kernel: row i passes when
        |b_i - (M x)_i| <= tol (|b_i| + sum_j |M_ij x_j|) + GS_F32_RFLOOR * max_j |M_ij|.
    The absolute term (row scale rs from lu_row_scale, computed once per attempt for the pivot
    test) covers rows whose entries are at the float32 underflow scale: the Boltzmann hierarchy's
    high multipoles start near 1e-50, below FLT_MIN, so such a row's relative residual is O(1)
    from flushed products alone and the plain test rejects every step."""
    i = src.index("HD inline bool lu_residual_ok(")
    j = src.index("  return ok;\n}\n", i)
    body = src[i:j]
    body = body.replace("real tol) {", "real tol, const real* REST rs) {", 1)
    body, nrow = re.subn(r"(\{ const real r = b\[(\d+)\][^\n]*\n[^\n]*\n    ok = ok & \(fabs\(r\) <= tol \* a)\); \}",
                         lambda m: f"{m.group(1)} + (real)GS_F32_RFLOOR * rs[{m.group(2)}]); }}", body)
    ncall = src.count("rhs, (real)GS_RESID_TOL)")
    if nrow == 0 or ncall == 0:
        raise RuntimeError(f"float32 residual floor: anchors not found (rows {nrow}, calls {ncall})")
    src = src[:i] + body + src[j:]
    src = src.replace("rhs, (real)GS_RESID_TOL)", "rhs, (real)GS_RESID_TOL, rs)")
    if "gsw_mrowres(" in src:   # layout="warp": the same floor in the warp phase's row test (row scale sh->rs)
        edits = ((_GSW_RES_SIG, _GSW_RES_SIG.replace("real tol) {", "real tol, const real* REST rs) {"), 1),
                 (_GSW_RES_RET, "  return fabs(r) <= tol * a + (real)GS_F32_RFLOOR * rs[i];\n", 1),
                 ("rhs, d, (real)GS_RESID_TOL)", "rhs, d, (real)GS_RESID_TOL, sh->rs)", None))
        for old, new, want in edits:
            n = src.count(old)
            if n == 0 or (want is not None and n != want):
                raise RuntimeError(f"float32 residual floor (warp): anchor {old[:50]!r} found {n} times")
            src = src.replace(old, new)
    return src


_GSW_RES_SIG = ("HD inline int gsw_mrowres(const real* REST m, const real* REST x, const real* REST b, int i, "
                "real tol) {")
_GSW_RES_RET = "  return fabs(r) <= tol * a;\n"


def _float32_source(src: str) -> str:
    """The float32 kernel's final text: every decimal floating literal gets an 'f' suffix (a bare
    double literal would promote the surrounding float arithmetic to double), and the
    double-typed CPU test entries (controller sequence, dense evaluation) are left out."""
    head, sep, tail = src.partition(_F32_CUT_BEGIN)
    if sep:
        mid, sep2, rest = tail.partition(_F32_CUT_END)
        if not sep2:
            raise RuntimeError("float32: end of the double-typed CPU entries not found")
        src = head + "// (float32 build: the double-typed CPU test entries are left out)\n" + sep2 + rest
    return _F32_LIT.sub(lambda m: m.group(1) + "f", src)


_F32_CUT_BEGIN = "// Controller conformance entry (tests only):"
_F32_CUT_END = "#endif  // !__CUDACC__"


_START_H = r"""
  // Initial-step estimate (Hairer, Norsett and Wanner, Solving ODEs I, II.4) at the current (t, y), used once
  // per trajectory when an attempt before the first accepted step is not finite. hfail is the failed step.
  HD real start_h(real t, real t1, real hfail) {
    real sc[DIM], f0[DIM], y1[DIM], f1[DIM];
    real a0 = (real)0, a1 = (real)0;
    for (int d = 0; d < DIM; ++d) sc[d] = atol + rtol * fabs(y[d]);
    field(t, y, p, tab, f0);
    for (int d = 0; d < DIM; ++d) {
      const real q0 = y[d] / sc[d], q1 = f0[d] / sc[d];
      a0 += q0 * q0; a1 += q1 * q1;
    }
    const real d0 = sqrt(a0 / (real)DIM), d1 = sqrt(a1 / (real)DIM);
    const real h0 = (d0 < (real)1e-5 || d1 < (real)1e-5) ? (real)1e-6 : (real)0.01 * d0 / d1;
    for (int d = 0; d < DIM; ++d) y1[d] = y[d] + h0 * f0[d];
    field(t + h0, y1, p, tab, f1);
    real a2 = (real)0;
    for (int d = 0; d < DIM; ++d) {
      const real q = (f1[d] - f0[d]) / sc[d];
      a2 += q * q;
    }
    const real d2 = sqrt(a2 / (real)DIM) / h0;
    const real dm = fmax(d1, d2);
    const real h1 = (dm <= (real)1e-15) ? fmax((real)1e-6, h0 * (real)1e-3)
                                        : pow((real)0.01 / dm, (real)(1.0 / 5.0));
    real h = fmin((real)100 * h0, h1);
    h = fmin(h, t1 - t);
    if (!isfinite(h) || !(h > (real)0)) h = hfail * (real)FAC_MIN;   // no estimate: the bounded shrink
    return h;
  }
"""


def _start_restart_source(src: str) -> str:
    """The opt-in start-up restart (start_restart=True): text edits of the gradsolve drive and of the two steppers
    that drive it, each anchor required exactly once, so the default source is untouched."""
    def once(text: str, old: str, new: str) -> str:
        if text.count(old) != 1:
            raise RuntimeError(f"start_restart: anchor found {text.count(old)} times: {old[:60]!r}")
        return text.replace(old, new)
    src = once(src, "  real err_prev = (real)1;\n  bool accepted_any = false;\n  int na = 0, nr = 0, status = -1;\n",
               "  real err_prev = (real)1;\n  bool accepted_any = false;\n  bool restarted = false;   // GS_START_RESTART: one restart per trajectory\n"
               "  int na = 0, nr = 0, status = -1;\n")
    src = once(src, "      ++nr;\n      dt = h * (real)FAC_MIN;\n      s.trace(0, dt, err_prev, accepted_any ? (real)1 : (real)0);\n      continue;\n",
               "      ++nr;\n      if (!accepted_any && !restarted) { restarted = true; dt = s.start_h(t, t1, h); }\n"
               "      else dt = h * (real)FAC_MIN;\n      s.trace(0, dt, err_prev, accepted_any ? (real)1 : (real)0);\n      continue;\n")
    src = once(src, "  HD bool attempt(real t, real h, real* enorm) {\n#if GS_STATS\n",
               "#if GS_START_RESTART\n" + _START_H + "#endif\n  HD bool attempt(real t, real h, real* enorm) {\n#if GS_STATS\n")
    src = once(src, "    *enorm = e[i];\n    return okv[i] != 0;\n  }\n",
               "    *enorm = e[i];\n    return okv[i] != 0;\n  }\n"
               "  HD real start_h(real, real, real h) { return h * (real)FAC_MIN; }   // no field: the bounded shrink\n")
    return src


def generate(pieces: Pieces, D: int, P: int, L: int = 0, *, controller: str = "gradsolve",
             norm_idx=None, psi_guard=None, psi_until=None, norm_window=None, residual_check="componentwise",
             precision: str = "float64", dim_unroll=None,
             pivot_check: str = "scaled", saves: "SavePieces | None" = None,
             force_inline=None, reuse_buffers: bool = False,
             saves_u: str = "stepper", src_dtype: str = "float64",
             dense_prune=None, safeguard_stats: bool = False,
             residual_stages=None, ctrl=None, atol_weight=None,
             tangents: int = 0,
             tan_pieces: "TanPieces | None" = None,
             save_tan_pieces: "TanPieces | None" = None, live: bool = False,
             dt_mode: str = "", mutate: int = 0, cpu_threads: bool = False,
             tan_diag: bool = False, fp_mode: str | None = None,
             tan_errnorm: bool = False, shared_primal: bool = False, layout: str = "thread",
             warp_field: str = "matvec", warp_linear=None, fuse_start: bool = False,
             tan_check: str = "componentwise", tan_field: str = "code", tan_late: bool = False,
             tan_precision: str = "float64", stage_accum=None, start_restart: bool = False) -> Generated:
    """Fill the template. ``atol_weight`` (gravitax controller only; None = unweighted, the
    default source) weights atol per norm state, see :func:`emit_norm_gravitax`. ``psi_guard`` is None (off) or ``(coef, ig2, ir2)``; ``norm_idx`` and
    ``psi_guard`` apply to the gravitax controller only. ``residual_check`` is
    "componentwise" (default; also True), "normwise" or "off" (also False).
    ``dim_unroll`` see :func:`emit_stages` (None leaves the source unchanged). ``pivot_check``
    is "scaled" (default, |U_kk| >= 1e-12 max_j |M_kj|, plus finite and nonzero) or
    "finite" (finite and nonzero only; cost diagnostic). ``saves`` (a :class:`SavePieces`)
    turns on the dense output and the per-save sources (GS_SAVES 1). ``force_inline`` puts
    ``__forceinline__`` on rodas5p_attempt in the CUDA build (GS_FORCE_INLINE); None means off
    (measured on sm_90: nvcc keeps the attempt out of line regardless).
    ``saves_u`` (builds with saves): "stepper" (default; the stepper holds u[8][DIM], dense
    vectors formed in place after an accepted step with a save) or "local" (u local to the
    attempt, which writes D[3][DIM] when the step may contain a save). Same arithmetic.
    ``src_dtype`` (builds with saves): "float64" (default) or "float32": S is stored as float32,
    cast at the write; all arithmetic stays float64. ``dense_prune`` (builds with saves): the
    dense output is evaluated only for the state components the sources read (from the translated
    IR); the sources are unchanged (bitwise on CPU; GPU max |dS| 1.4e-14 with identical
    counts). None (default) = on for builds with saves (the default after a GPU measurement), off without;
    False restores the full dense output. ``safeguard_stats`` adds per-trajectory counts of
    attempts rejected by the residual test (by first failing stage) and by the pivot test, and
    t of the first residual rejection. ``residual_stages`` lists the stages (0..7) checked by
    the residual test (default all 8; for "normwise_cheap" the last stage only).
    ``residual_check="normwise_cheap"``: ||b - M x||_inf <= 1e-9 (||b||_inf + ||M||_inf
    ||x||_inf) on the checked stages, ||M||_inf from row sums once per step.
    ``ctrl`` (gravitax controller only): None (default) is GRAVITAX's CL_CONTROLLER exactly as
    before (byte-identical source); a dict or a preset name of :data:`CTRL_PRESETS` (e.g.
    "gravitax-cl") selects the parameterised controller, see :func:`emit_gravitax_drive`.
    ``start_restart`` (default False: the source is exactly that of a build without the keyword): the gradsolve
    controller's drive restarts the step size once per trajectory, when an attempt before the first accepted step is
    not finite, at the initial-step estimate of Hairer, Norsett and Wanner (Solving ODEs I, II.4) taken at the current
    (t, y); later non-finite attempts keep the bounded shrink. Supported for controller="gradsolve", layout="thread",
    tangents=0 and no record / replay / trace; see :func:`_start_restart_source`.
    ``reuse_buffers`` (GS_REUSE_BUFFERS) drops three DIM-long scratch arrays from the attempt
    (the field writes straight into rhs; ya and the row scale live in ynew), same arithmetic.
    ``fuse_start`` (forward per-thread builds of generated pieces; default False, source unchanged): f (stage 1),
    J and df/dt at the step start come from one function, field_jac_dfdt, that evaluates the primal once
    instead of three times (field, jac_slots, dfdt). Same expressions, so the CPU build's results are bitwise
    those of the default (CUDA builds contract multiply-adds per function and are not checked bitwise).
    ``tangents=NT`` (GS_NT) builds the forward-sensitivity kernel: one thread per
    (trajectory, direction), the tangent of every accepted step on the frozen mesh, with
    ``tan_pieces`` (:func:`tangent_pieces_from_jax`) and, with saves, ``save_tan_pieces``
    (:func:`save_tangent_pieces_from_jax`); 0 (default) is the forward kernel, token-identical
    after preprocessing.
    ``cpu_threads`` (CPU build): the host loop over trajectories runs on several threads (count
    from GRADSOLVE_CPU_THREADS, else OMP_NUM_THREADS, else 1), bitwise equal to the serial loop;
    False (default) leaves the source byte-identical.
    ``psi_until`` = T (gravitax controller with a psi_guard only; None, the default, leaves every
    build's source byte-identical): an attempt starting at t >= T leaves the guard term out of the
    error norm (see :func:`emit_norm_gravitax`); the norm function gets the attempt's start time.
    ``norm_window`` = (idx, T, n[, w]) (gravitax controller with an explicit norm_idx; None, the default, leaves every
    build's source byte-identical): the states idx enter the error norm with the weight 1 / (1 + (t / T)^n) of the
    attempt's start time (n = 0: a hard cut at T), the divisor unchanged (see :func:`emit_norm_gravitax`); the norm
    function gets the attempt's start time.
    ``layout``: "thread" (default; one thread per trajectory, the source is unchanged) or "warp" (one
    warp per trajectory, see kernels/rodas5p_warp_block.cu.in; without safeguard statistics,
    record / replay / trace or threads; with tangents=NT one warp carries the primal and all NT directions,
    kernels/rodas5p_warp_tan.cu.in). ``warp_field`` (layout="warp"): "matvec" (the
    stage field as J(t_i) Y_i; needs ``warp_linear=True``, the build's structural check that the
    right-hand side is homogeneous linear in y) or "code" (the generated field on lane 0; the
    per-thread kernel's arithmetic)."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
    if precision not in ("float64", "float32"):
        raise NotImplementedError(f"cuda_rodas5p precision must be 'float64' or 'float32', got {precision!r}")
    f32 = precision == "float32"
    if f32:
        _check_float32_options(tangents=tangents, dt_mode=dt_mode, mutate=mutate, tan_diag=tan_diag,
                               tan_errnorm=tan_errnorm, shared_primal=shared_primal, fp_mode=fp_mode,
                               src_dtype=src_dtype)
    psi_until = normalize_psi_until(psi_until, controller, psi_guard)
    norm_window = normalize_norm_window(norm_window, controller, norm_idx, D)
    if controller != "gravitax" and (norm_idx is not None or psi_guard is not None):
        raise ValueError("norm_idx and psi_guard are gravitax-controller options")
    if ctrl is not None and controller != "gravitax":
        raise ValueError("ctrl parameterises the gravitax-family controller; use "
                         "controller='gravitax'")
    D, P, L = int(D), int(P), int(L)
    rc = {True: 1, "componentwise": 1, "normwise": 2, False: 0, "off": 0,
          "normwise_cheap": 3}.get(residual_check)
    if rc is None:
        raise ValueError(f"residual_check must be 'componentwise', 'normwise', 'normwise_cheap' "
                         f"or 'off', got {residual_check!r}")
    if residual_stages is not None:
        residual_stages = tuple(sorted({int(i) for i in residual_stages}))
        if not residual_stages or residual_stages[0] < 0 or residual_stages[-1] > 7:
            raise ValueError(f"residual_stages must be a non-empty subset of 0..7, "
                             f"got {residual_stages!r}")
    if src_dtype not in ("float64", "float32"):
        raise ValueError(f"src_dtype must be 'float64' or 'float32', got {src_dtype!r}")
    if f32 and rc == 1 and (pivot_check != "scaled" or reuse_buffers):
        raise NotImplementedError("precision='float32' with the componentwise residual test needs "
                                  "pivot_check='scaled' and reuse_buffers=False (its floor reads the row scale)")
    if dense_prune is None:
        dense_prune = saves is not None
    if f32 and saves is not None:
        src_dtype = "float32"        # S has the kernel's own type (GS_SREAL real, FFI F32)
    if saves is None and ((src_dtype != "float64" and not f32) or dense_prune):
        raise ValueError("src_dtype and dense_prune are options of builds with saves")
    if saves is not None:
        y_used = saves.y_used if saves.y_used is not None else \
            tuple(sorted({c % int(D) for c in range(saves.nsrc)}))
    else:
        y_used = ()
    if saves_u not in ("stepper", "local"):
        raise ValueError(f"saves_u must be 'stepper' or 'local', got {saves_u!r}")
    if pivot_check not in ("scaled", "finite"):
        raise ValueError(f"pivot_check must be 'scaled' or 'finite', got {pivot_check!r}")
    nt = int(tangents)
    if nt < 0:
        raise ValueError(f"tangents must be >= 0, got {tangents!r}")
    if nt and tan_pieces is None:
        raise ValueError("tangents > 0 needs tan_pieces (tangent_pieces_from_jax)")
    if nt and saves is not None and save_tan_pieces is None:
        raise ValueError("tangents > 0 with saves needs save_tan_pieces")
    if nt and saves is not None and saves_u != "stepper":
        raise ValueError("tangents > 0 needs saves_u='stepper'")
    if live and saves is None:
        raise ValueError("live=True (a live mask over the saves) needs a build with sources")
    if dt_mode not in ("", "record", "replay", "trace"):
        raise ValueError(f"dt_mode must be '', 'record', 'replay' or 'trace', got {dt_mode!r}")
    if dt_mode == "trace" and (saves is None or controller != "gravitax" or shared_primal or cpu_threads
                               or tan_errnorm):
        raise ValueError("dt_mode='trace' (the identity trace) needs a tangent build with saves and the gravitax "
                         "controller, serial host loop, no shared_primal and no tan_errnorm")
    if (dt_mode or mutate) and not nt:
        raise ValueError("dt_mode and mutate are options of tangent builds (tangents > 0)")
    if int(mutate) not in range(6):
        raise ValueError("mutate must be 0 (none) or 1..5 (test-only tangent mutations)")
    defines = "\n".join([
        f"#define DIM {D}",
        f"#define NPARAM {P}",
        f"#define NTAB {L}",
        f"#define HAS_DFDT {1 if pieces.has_dfdt else 0}",
        f"#define GS_RESIDUAL_CHECK {rc}",
        f"#define GS_RESID_TOL ({F32_RESID_TOL!r})\n#define GS_F32_RFLOOR ({F32_RESID_FLOOR!r})" if f32
        else "#define GS_RESID_TOL (1e-8)",
        f"#define GS_PIVOT_SCALED {1 if pivot_check == 'scaled' else 0}",
        f"#define GS_SAVES {1 if saves is not None else 0}",
        f"#define GS_FORCE_INLINE {1 if force_inline else 0}",
        f"#define GS_U_STEPPER {1 if saves_u == 'stepper' else 0}",
        f"#define GS_DENSE_PRUNE {1 if dense_prune else 0}",
        f"#define GS_STATS {1 if safeguard_stats else 0}",
        ("#define GS_FC_PARAM , int* REST failcode\n#define GS_FC_ARG , &fc\n"
         "#define GS_STATS_PARAM , const StatsCtx* sc\n#define GS_STATS_ARG , &sc\n"
         "#define GS_STATS_HPARAM , int* stats, real* tfirst\n"
         "#define GS_STATS_HCALL , stats->typed_data(), tfirst->typed_data()"
         if safeguard_stats else
         "#define GS_FC_PARAM\n#define GS_FC_ARG\n#define GS_STATS_PARAM\n#define GS_STATS_ARG\n"
         "#define GS_STATS_HPARAM\n#define GS_STATS_HCALL"),
        f"#define GS_RESID_TOL_CHEAP ({F32_RESID_TOL_CHEAP!r})" if f32 else "#define GS_RESID_TOL_CHEAP (1e-9)",
        ("#define GS_SREAL real\n#define GS_SCAST(x) x\n#define GS_SRC_FFI ffi::F32" if f32 else
         "#define GS_SREAL float\n#define GS_SCAST(x) ((float)(x))\n#define GS_SRC_FFI ffi::F32"
         if src_dtype == "float32" else
         "#define GS_SREAL real\n#define GS_SCAST(x) x\n#define GS_SRC_FFI ffi::F64"),
        (f'#define GS_DIM_PRAGMA _Pragma("unroll {int(dim_unroll)}")' if dim_unroll is not None
         else "#define GS_DIM_PRAGMA"),
        f"#define GS_REUSE_BUFFERS {1 if reuse_buffers else 0}",
        "#if GS_REUSE_BUFFERS",
        "  #define GS_FA(d) rhs[d]",
        "#else",
        "  #define GS_FA(d) fa[d]",
        "#endif",
        f"#define NSROW {saves.nsrow if saves is not None else 1}",
        f"#define RODAS5P_GAMMA {_lit(_r5.RODAS5P_GAMMA_DIAG)}",
        f"#define GS_NT {nt}",
        f"#define GS_LIVE {1 if live else 0}",
        f"#define GS_DT_RECORD {1 if dt_mode == 'record' else 0}",
        f"#define GS_DT_REPLAY {1 if dt_mode == 'replay' else 0}",
        f"#define GS_TAN_MUTATE {int(mutate)}",
        (_controller_defines(controller) if ctrl is None else _ctrl_defines(ctrl)),
    ])
    if atol_weight is not None and controller != "gravitax":
        raise ValueError("atol_weight applies to the gravitax controller's norm only")
    if start_restart:
        if controller != "gradsolve" or layout != "thread" or nt or dt_mode:
            raise ValueError("start_restart=True is supported for controller='gradsolve', layout='thread', tangents=0 and no "
                             f"record / replay / trace; got controller={controller!r}, layout={layout!r}, tangents={nt}, "
                             f"dt_mode={dt_mode!r}")
        if ctrl is not None:
            raise ValueError("start_restart=True takes no ctrl (the gravitax-family controller)")
        defines += "\n#define GS_START_RESTART 1"
    if f32 and nt and (tan_check != "off" or tan_precision != "float64" or tan_late or layout != "thread"):
        # precision='float32' on a TANGENT build (opt-in): primal and tangent arithmetic, LU, inputs and outputs in
        # float (the whole kernel single precision, as a float32 forward build); per-thread layout, no tangent residual test
        # (a float residual cannot meet the double tolerance), no tan_precision (already float), no tan_late (untested).
        raise ValueError("precision='float32' with tangents needs tan_check='off', tan_precision='float64' (the default: the tangent "
                         "arithmetic follows the build's precision), no tan_late, per-thread layout")
    if stage_accum not in (None, "running"):
        raise ValueError(f"stage_accum must be None or 'running', got {stage_accum!r}")
    accum = stage_accum == "running"      # opt-in: see emit_stages / emit_tangent_stages_opt
    if accum and (layout != "thread" or reuse_buffers or dt_mode or tan_errnorm or mutate):
        raise ValueError("stage_accum is an option of per-thread builds: no layout='warp', reuse_buffers, record / replay / trace, "
                         "tan_errnorm or mutate")
    if controller == "gravitax":
        norm = emit_norm_gravitax(norm_idx, psi_guard, D, P, atol_weight, psi_until, norm_window)
    else:
        norm = "  (void)y; (void)ynew; (void)err; (void)p; (void)rtol; (void)atol; (void)anynan;\n" \
               "  return s2;"
    src = _TEMPLATE.read_text()
    fills = (("@SCALAR@", "float" if f32 else "double"), ("@FFI_DTYPE@", "ffi::F32" if f32 else "ffi::F64"),
             ("@DEFINES@", defines),
             ("@PIECES@", pieces.c_code + ("\n" + saves.c_code if saves is not None else "")),
             ("@DENSE_D@", emit_dense(False)), ("@DENSE_INPLACE@", emit_dense(True)),
             ("@DENSE_INPLACE_PRUNED@", emit_dense_pruned(y_used, "inplace") if dense_prune else ""),
             ("@DENSE_D_PRUNED@", emit_dense_pruned(y_used, "D") if dense_prune else ""),
             ("@DENSE_POINT_PRUNED@", emit_dense_pruned(y_used, "point") if dense_prune else ""),
             ("@STAGES@", emit_stages(dim_unroll, rc, residual_stages, bool(safeguard_stats), accum=accum)),
             ("@MNORM@", emit_mnorm(pieces) if rc == 3 else ""),
             ("@GRAVITAX_DRIVE@", emit_gravitax_drive(ctrl)), ("@NORM_GRAVITAX@", norm),
             ("@TAN_PIECES@", (tan_pieces.c_code + ("\n" + save_tan_pieces.c_code
                                                    if save_tan_pieces is not None else ""))
              if nt else ""),
             ("@TAN_STAGES@", emit_tangent_stages_opt(tan_check, tan_field, accum=accum) if nt else ""),
             ("@DENSE_POINT_TAN@", emit_dense_point_tan_body() if nt else ""),
             ("@DENSE_DELTA@", emit_dense_delta() if nt else ""),
             ("@DENSE_DELTA_PRUNED@", "\n".join(f"  {{ const int d = {i};\n{emit_dense_delta()}\n  }}"
                                                  for i in y_used) if (nt and dense_prune) else ""),
             ("@DENSE_POINT_TAN_PRUNED@", emit_dense_pruned(y_used, "pointtan")
              if (nt and dense_prune) else ""))
    for tok, val in fills:
        src = src.replace(tok, val)
    left = [tok for tok, _ in fills if tok in src]
    if left:
        raise RuntimeError(f"unfilled template tokens: {left}")
    if start_restart:
        src = _start_restart_source(src)
    if nt and saves is not None and src_dtype == "float32" and not f32:
        src = _tan_sources_float32(src)   # dS stored as float32 like S (arithmetic stays float64)
    if nt:                # the tangent solves' residual test, after lu_residual_ok
        i = src.index(_RES_OK_HEAD)
        j = src.index("  return ok;\n}\n", i) + len("  return ok;\n}\n")
        src = src[:j] + "\n" + TAN_FLOOR_DEFINE + "\n" + tan_residual_source(src) + src[j:]
    if layout == "warp":  # opt-in; before psi_until, which also patches the warp norm call
        if safeguard_stats or dt_mode or mutate or cpu_threads or tan_diag or fp_mode is not None \
                or tan_errnorm or (shared_primal and not nt):
            raise ValueError("layout='warp' takes no safeguard_stats, record / replay / trace, mutate, "
                             "cpu_threads, tan_diag, fp_mode, tan_errnorm or shared_primal (its tangent builds "
                             "carry every direction in one warp already)")
        if saves is not None and saves_u != "stepper":
            raise ValueError("layout='warp' with saves needs saves_u='stepper'")
        if pieces.source != "tracks" or "pattern" not in pieces.info:
            raise ValueError("layout='warp' needs generated pieces (pieces_from_jax)")
        if warp_field not in WARP_FIELDS:
            raise ValueError(f"warp_field must be one of {WARP_FIELDS}, got {warp_field!r}")
        if warp_field == "matvec" and warp_linear is not True:
            raise ValueError("warp_field='matvec' needs a right-hand side homogeneous linear in y "
                             "(warp_linear=True from rhs_linear_in_y); use warp_field='code' otherwise")
        src = _warp_source(src, pieces, D, rc, residual_stages, warp_field == "matvec",
                           (y_used if dense_prune else tuple(range(D))) if saves is not None else (),
                           saves is not None, nt=nt,
                           ds_f32=bool(nt and saves is not None and src_dtype == "float32" and not f32), tan_check=tan_check)
        if nt:            # the warp tangent kernel takes the shared-primal mapping's I/O (one item per trajectory)
            shared_primal = True
    if tan_check != "componentwise" or tan_field != "code":     # opt-in, see emit_tangent_stages_opt
        if not nt or (layout != "thread" and tan_field != "code") or dt_mode or mutate or tan_diag or tan_errnorm:
            raise ValueError("tan_check / tan_field are options of tangent builds (tangents > 0; layout='warp' takes "
                             "tan_check only): no record / replay / trace, mutate, tan_diag or tan_errnorm")
        if tan_field == "matvec" and warp_linear is not True:
            raise ValueError("tan_field='matvec' needs a right-hand side homogeneous linear in y "
                             "(warp_linear=True from rhs_linear_in_y)")
    if fuse_start:        # opt-in; per-thread builds of generated pieces (forward and tangent)
        if dt_mode or mutate or layout != "thread" or reuse_buffers:
            raise ValueError("fuse_start is an option of per-thread builds: no record / replay / trace, mutate, "
                             "layout='warp' or reuse_buffers")
        if pieces.source != "tracks":
            raise ValueError("fuse_start needs generated pieces (pieces_from_jax)")
        src = _fuse_start_source(src)
    if cpu_threads:
        src = _thread_host_loop(src)
    if tan_diag:          # diagnostic build (CPU): stderr line per failing tangent residual test
        if not tangents:
            raise ValueError("tan_diag needs a tangent build (tangents > 0)")
        src = _tan_diag_source(src)
    if fp_mode is not None:
        src = _fp_mode_source(src, fp_mode)
    if shared_primal:     # one work item per trajectory carries all NT directions
        if not nt or tan_errnorm:
            raise ValueError("shared_primal needs a tangent build (tangents > 0) and excludes tan_errnorm")
        src = "#define GS_NT_SHARED 1\n" + src
    if tan_errnorm:
        if not nt or controller != "gravitax" or dt_mode:
            raise ValueError("tan_errnorm needs a tangent build (tangents > 0) with the gravitax controller, "
                             "and no record / replay (the record is direction 0's mesh)")
        src = _tan_errnorm_source(src, norm_idx, atol_weight, D)
    if tan_late:          # opt-in: per-direction start times, see _tan_late_source
        if not nt or layout != "thread" or dt_mode or mutate or tan_errnorm or tan_diag:
            raise ValueError("tan_late is an option of per-thread tangent builds (tangents > 0, shared_primal allowed): "
                             "no layout='warp', record / replay / trace, mutate, tan_errnorm or tan_diag")
        src = _tan_late_source(src)
    if tan_precision != "float64":     # opt-in: tangent arithmetic in float, see _tan_f32_source
        if tan_precision not in ("float32", "mixed", "float32_dt64"):
            raise ValueError(f"tan_precision must be 'float64', 'float32', 'float32_dt64' or 'mixed', got {tan_precision!r}")
        if (not nt or layout != "thread" or shared_primal or dt_mode or mutate or tan_diag or tan_errnorm or f32
                or tan_check != "off" or tan_field != "code"):
            raise ValueError("tan_precision='float32' is an option of per-thread tangent builds (tangents > 0) with a float64 "
                             "primal and tan_check='off': no shared_primal, layout='warp', record / replay / trace, mutate, "
                             "tan_diag, tan_errnorm or tan_field='matvec'")
        src = _tan_f32_source(src, pieces_float=tan_precision in ("float32", "float32_dt64"),
                              double_fns=("dfdt_dot",) if tan_precision == "float32_dt64" else ())
    if psi_until is not None:   # after tan_errnorm, which re-emits the norm call
        src = _psi_until_source(src)
    elif norm_window is not None:   # norm_window reads the attempt's start time too: the same threading
        src = _psi_until_source(src)
    if dt_mode == "trace":    # the identity trace (identity test): last, so its anchors are final
        src = _trace_source(src)
    if f32:                   # after every other transform: the literals of the final text
        if rc == 1:
            src = _float32_residual_floor(src)
        src = _float32_source(src)
    key = hashlib.sha1(src.encode()).hexdigest()[:16]
    info = dict(pieces.info)
    if f32:
        info["precision"] = "float32"
    if start_restart:
        info["start_restart"] = True
    if atol_weight is not None:
        info["atol_weight"] = normalize_atol_weight(atol_weight, norm_idx, D)
    if psi_until is not None:
        info["psi_until"] = psi_until
    if norm_window is not None:
        info["norm_window"] = dict(idx=list(norm_window[0]), T=norm_window[1], n=norm_window[2], w=list(norm_window[3]))
    if saves is not None:
        info.update(saves=dict(source=saves.source, nsrc=saves.nsrc, nsrow=saves.nsrow,
                               y_used=list(y_used), src_dtype=src_dtype,
                               dense_prune=bool(dense_prune), **saves.info))
    return Generated(source=src, key=key, D=D, P=P, L=L, n_slot=pieces.n_slot,
                     has_dfdt=pieces.has_dfdt, controller=controller,
                     pieces_source=pieces.source, info=info,
                     nsrc=saves.nsrc if saves is not None else 0,
                     nsrow=saves.nsrow if saves is not None else 0, nt=nt, live=bool(live),
                     dt_mode=dt_mode, mutate=int(mutate), tan_late=bool(tan_late))


# --------------------------------------------------------------------------------------------
# Forward sensitivities: tangent pieces and the tangent stage body.
# --------------------------------------------------------------------------------------------
@dataclass
class TanPieces:
    """C of the tangent functions (field_dot, jac_slots_dot, dfdt_dot; or sources_dot)."""
    c_code: str
    info: dict = field(default_factory=dict)


def tangent_pieces_from_jax(f_jax, D: int, P: int, L: int, pieces: Pieces) -> TanPieces:
    """field_dot, jac_slots_dot (into the slots of ``pieces``' LU plan) and dfdt_dot of
    ``f_jax`` (``_scalar_ad.tangent``). The tangent table is read interleaved,
    ``TABDOT(i) = tabdot[i * GS_NT]`` (the caller offsets the pointer by the direction).
    Refuses custom_jvp / custom_vjp calls (no allow-list)."""
    from gradsolve.cuda import _scalar_ad, _scalar_ir
    D, P, L = int(D), int(P), int(L)
    prog = _scalar_ir.trace_rhs(f_jax, D, P, L)
    jprog = _scalar_ad.jacobian(prog)
    pattern = [(int(i), int(j)) for (i, j) in jprog.pattern]
    if pieces.info.get("pattern") is not None and pattern != list(pieces.info["pattern"]):
        raise RuntimeError("tangent pieces: the Jacobian pattern differs from the primal pieces'")
    slot = {(int(i), int(j)): int(s) for (i, j, s) in pieces.entries}
    _scalar_ad.check_custom_rules(prog)
    code = "\n".join([
        "#if GS_TAN_MUTATE == 3   /* test-only mutation: the wrong tangent-table index */\n"
        "#define TABDOT(i) tabdot[(long long)((i) + 1) * GS_NT]\n#else\n"
        "#define TABDOT(i) tabdot[(long long)(i) * GS_NT]\n#endif",
        _scalar_ad.emit_field_dot_c(prog),
        _scalar_ad.emit_jac_slots_dot_c(jprog, lambda i, j: slot[(i, j)]),
        _scalar_ad.emit_dfdt_dot_c(jprog),
    ])
    return TanPieces(c_code=code, info=dict(
        n_field_dot_nodes=getattr(prog, "n_field_dot_nodes", None),
        n_jac_dot_nodes=getattr(jprog, "n_jac_dot_nodes", None),
        n_jac_dot_nnz=getattr(jprog, "n_jac_dot_nnz", None),
        n_dfdt_dot_nodes=getattr(jprog, "n_dfdt_dot_nodes", None)))


def save_tangent_pieces_from_jax(src_fn, D: int, P: int, nsrow: int = 4) -> TanPieces:
    """sources_dot(t, tdot, y, ydot, p, pdot, s, sdot, out, outdot) of ``src_fn`` (moving save
    times: tdot); the tangent srctab row is interleaved, ``SDOT(i) = sdot[i * GS_NT]``."""
    import jax
    import jax.numpy as jnp

    from gradsolve.cuda import _scalar_ad, _scalar_ir
    sds = jax.ShapeDtypeStruct
    nsrc = int(jax.eval_shape(src_fn, sds((), jnp.float64), sds((int(D),), jnp.float64),
                              sds((int(P),), jnp.float64),
                              sds((int(nsrow),), jnp.float64)).shape[0])
    prog = _scalar_ir.trace_rhs(src_fn, int(D), int(P), int(nsrow), n_out=nsrc)
    _scalar_ad.check_custom_rules(prog)
    code = "#define SDOT(i) sdot[(long long)(i) * GS_NT]\n" + _scalar_ad.emit_sources_dot_c(prog)
    return TanPieces(c_code=code, info=dict(n_sources_dot_nodes=prog.n_sources_dot_nodes))


def save_tangent_pieces_copy_stub(nsrc: int = 5) -> TanPieces:
    """Tangent of the copy stub sources: outdot[c] = ydot[c % DIM]."""
    code = ("HD inline void sources_dot(real t, real tdot, const real* REST y, "
            "const real* REST ydot, const real* REST p, const real* REST pdot, "
            "const real* REST s, const real* REST sdot, real* REST out, real* REST outdot) {\n"
            "  (void)t; (void)tdot; (void)p; (void)pdot; (void)s; (void)sdot;\n"
            f"  for (int c = 0; c < {int(nsrc)}; ++c) {{ out[c] = y[c % DIM]; "
            "outdot[c] = ydot[c % DIM]; }\n}\n")
    return TanPieces(c_code=code, info=dict(source="copy_stub"))


def emit_dense_delta() -> str:
    """Delta[d] = sum_i b_i u_i[d] into D[3][d] (y_next - y_n by contraction)."""
    b = _r5._B_STORED
    terms = " + ".join(f"{_lit(bi)} * u[{i}][d]" for i, bi in enumerate(b) if bi != 0.0)
    return f"      D[3][d] = {terms or '(real)0'};"


def _dense_point_tan_expr(i: str, indent: str) -> str:
    """ysd[i] = tangent interpolant + sc P'(theta) (see dense_point_tan in the template),
    with Delta = D[3][i] contracted from the stages."""
    return (f"{indent}{{ const real q = D[0][{i}] + th * (D[1][{i}] + th * D[2][{i}]);\n"
            f"{indent}  const real dpt = D[3][{i}] + ((real)1 - (real)2 * th) * q\n"
            f"{indent}                   + th * om * (D[1][{i}] + (real)2 * th * D[2][{i}]);\n"
            f"{indent}  ysd[{i}] = om * yd0[{i}] + th * (yd1[{i}] + om * (Dd[0][{i}] + th * "
            f"(Dd[1][{i}] + th * Dd[2][{i}]))) + sc * dpt; }}")


def emit_dense_point_tan_body() -> str:
    return _dense_point_tan_expr("d", indent="    ")


def emit_tangent_stages(check: bool = True) -> str:
    """Body of tangent_step: the eight tangent stages of an accepted step,
        M ud_i = fd_i + sum_{j<i} (C_ij / h) ud_j + h d_i ftd - Md u_i,
    with the stage argument Y_i written exactly as the primal stage writes it, then
    yd_next = yd + sum_i b_i ud_i in place. ``check`` adds the componentwise residual test on
    every tangent solve; a failure clears ``ok`` and the step stays."""
    A, C, b = _r5._A_STORED, _r5._C_STORED, _r5._B_STORED
    c, dd = _r5.RODAS5P_C, _r5.RODAS5P_D
    S = A.shape[0]
    out = []
    for i in range(S):
        out.append(f"  // tangent stage {i + 1}")
        a_terms = [(j, A[i, j]) for j in range(i) if A[i, j] != 0.0]
        c_terms = [(j, C[i, j]) for j in range(i) if C[i, j] != 0.0]
        has_d = dd[i] != 0.0
        targ = "t" if c[i] == 0.0 else f"t + {_lit(c[i])} * h"
        if a_terms:
            ya = "y[d]" + "".join(f" + {_lit(a)} * u[{j}][d]" for j, a in a_terms)
            yad = "yd[d]" + "".join(f" + {_lit(a)} * ud[{j}][d]" for j, a in a_terms)
            out.append(f"  for (int d = 0; d < DIM; ++d) {{ ya[d] = {ya}; yad[d] = {yad}; }}")
            yarg, ydarg = "ya", "yad"
        else:
            yarg, ydarg = "y", "yd"
        out.append(f"  field_dot({targ}, {yarg}, {ydarg}, p, pd, tab, tabd, fa, fad);")
        out.append(f"  lu_matvec(md, u[{i}], mu);")
        out.append("#if GS_TAN_MUTATE == 1")
        out.append("  for (int d = 0; d < DIM; ++d) mu[d] = (real)0;   // mutation: Jdot u dropped")
        out.append("#endif")
        out.append("  {")
        for j, cij in c_terms:
            out.append(f"    const real c{j} = {_lit(cij)} / h;")
        expr = "fad[d]" + "".join(f" + c{j} * ud[{j}][d]" for j, _ in c_terms)
        if has_d:
            out.append(f"    const real hd = h * {_lit(dd[i])};")
            out.append("#if HAS_DFDT")
            out.append(f"    for (int d = 0; d < DIM; ++d) rhs[d] = ({expr} + hd * ftd[d]) - mu[d];")
            out.append("#else")
            out.append("    (void)hd;")
            out.append(f"    for (int d = 0; d < DIM; ++d) rhs[d] = ({expr}) - mu[d];")
            out.append("#endif")
        else:
            out.append(f"    for (int d = 0; d < DIM; ++d) rhs[d] = ({expr}) - mu[d];")
        out.append("  }")
        out.append(f"  lu_solve(v, rhs, ud[{i}]);")
        if check:
            out.append(f"  {{ const int c = lu_residual_tan(vm, ud[{i}], rhs, (real)GS_RESID_TOL);")
            out.append("#if GS_TAN_DIAG && !defined(__CUDACC__)")
            out.append(f"    if (c != 1) gs_tan_diag({i}, c, t, h, vm, v, ud[{i}], rhs, y, yd);")
            out.append("#endif")
            out.append("    ok = ok && c != 0; fl = fl || c == 2; }")
    bterms = [(i, b[i]) for i in range(S) if b[i] != 0.0]
    out.append("  for (int d = 0; d < DIM; ++d) yd[d] = yd[d]"
               + "".join(f" + {_lit(bi)} * ud[{i}][d]" for i, bi in bterms) + ";")
    out.append("  (void)fa;")
    return "\n".join(out)


# tan_check / tan_field (opt-in; per-thread tangent builds). tan_check: which tangent stage solves get
# the componentwise residual test ("componentwise" = all eight, the default; "last" = stage 8 only; "off" = none: the
# tangent status is then 1 on every accepted step). tan_field="matvec": the tangent stage field as
# J(t_i) Yd_i + Jd(t_i) Y_i (jac_slots / jac_slots_dot into slot arrays and lu_matvec), J and Jd evaluated once per
# distinct stage time (Rodas5P: stages 5-8 share t + h) and Jd(t) taken from md at stage 1, in place of eight
# field_dot calls; valid for a right-hand side homogeneous linear in y (the build checks it, as the warp matvec does).
# Results differ from field_dot at round-off. With both at their defaults the body is emit_tangent_stages(True).
TAN_CHECKS = ("componentwise", "last", "off")
TAN_FIELDS = ("code", "matvec")


def emit_tangent_stages_opt(tan_check: str = "componentwise", tan_field: str = "code", accum: bool = False) -> str:
    """emit_tangent_stages with the tan_check / tan_field options (see above), and accum (stage_accum='running'): each stage
    forms its arguments ya / yad and the (C_ij / h) ud_j partial of its rhs in ONE pass over u / ud (the partial held in rhs
    across field_dot), the arguments of Rodas5P's stages 7 and 8 incrementally, and yd_next = yad_S + b_S ud_S (not bitwise)."""
    if tan_check not in TAN_CHECKS:
        raise ValueError(f"tan_check must be one of {TAN_CHECKS}, got {tan_check!r}")
    if tan_field not in TAN_FIELDS:
        raise ValueError(f"tan_field must be one of {TAN_FIELDS}, got {tan_field!r}")
    if tan_check == "componentwise" and tan_field == "code" and not accum:
        return emit_tangent_stages(True)
    A, C, b = _r5._A_STORED, _r5._C_STORED, _r5._B_STORED
    c, dd = _r5.RODAS5P_C, _r5.RODAS5P_D
    S = A.shape[0]
    checked = set(range(S)) if tan_check == "componentwise" else ({S - 1} if tan_check == "last" else set())
    matvec = tan_field == "matvec"
    out = []
    if matvec:
        out.append("  real vJ[NNZ_M], vJd[NNZ_M], jy[DIM];   // tan_field=matvec: J(t_i), Jd(t_i) in M's slots")
    cur = None                          # stage time (c value) of vJ / vJd; Jd(t) of stage 1 is -md
    for i in range(S):
        out.append(f"  // tangent stage {i + 1}" + (" (stage_accum)" if accum else ""))
        a_terms = [(j, A[i, j]) for j in range(i) if A[i, j] != 0.0]
        c_terms = [(j, C[i, j]) for j in range(i) if C[i, j] != 0.0]
        has_d = dd[i] != 0.0
        targ = "t" if c[i] == 0.0 else f"t + {_lit(c[i])} * h"
        pre = accum and bool(c_terms)    # the C partial formed in the argument pass
        if a_terms:
            if accum and _accum_incremental(A, i):
                ya = f"ya[d] + {_lit(A[i, i - 1])} * u[{i - 1}][d]"
                yad = f"yad[d] + {_lit(A[i, i - 1])} * ud[{i - 1}][d]"
            else:
                ya = "y[d]" + "".join(f" + {_lit(a)} * u[{j}][d]" for j, a in a_terms)
                yad = "yd[d]" + "".join(f" + {_lit(a)} * ud[{j}][d]" for j, a in a_terms)
            yarg, ydarg = "ya", "yad"
        else:
            yarg, ydarg = "y", "yd"
        if pre:
            out.append("  {")
            for j, cij in c_terms:
                out.append(f"    const real c{j} = {_lit(cij)} / h;")
            cexpr = " + ".join(f"c{j} * ud[{j}][d]" for j, _ in c_terms)
            if a_terms:
                out.append(f"    for (int d = 0; d < DIM; ++d) {{ ya[d] = {ya}; yad[d] = {yad}; rhs[d] = {cexpr}; }}")
            else:
                out.append(f"    for (int d = 0; d < DIM; ++d) rhs[d] = {cexpr};")
            out.append("  }")
        elif a_terms:
            out.append(f"  for (int d = 0; d < DIM; ++d) {{ ya[d] = {ya}; yad[d] = {yad}; }}")
        if matvec:
            if i == 0 or c[i] != cur:
                out.append("  for (int s = 0; s < NNZ_M; ++s) vJ[s] = (real)0;")
                out.append(f"  jac_slots({targ}, {yarg}, p, tab, vJ);")
                if c[i] == 0.0:
                    jd_md = True        # Jd(t) = -md (md holds the negated jac_slots_dot at t)
                else:
                    out.append("  for (int s = 0; s < NNZ_M; ++s) vJd[s] = (real)0;")
                    out.append(f"  jac_slots_dot({targ}, {yarg}, {ydarg}, p, pd, tab, tabd, vJd);")
                    jd_md = False
                cur = c[i]
            out.append(f"  lu_matvec(vJ, {ydarg}, fad);")
            if jd_md:
                out.append(f"  lu_matvec(md, {yarg}, jy);")
                out.append("  for (int d = 0; d < DIM; ++d) fad[d] = fad[d] - jy[d];")
            else:
                out.append(f"  lu_matvec(vJd, {yarg}, jy);")
                out.append("  for (int d = 0; d < DIM; ++d) fad[d] = fad[d] + jy[d];")
        else:
            out.append(f"  field_dot({targ}, {yarg}, {ydarg}, p, pd, tab, tabd, fa, fad);")
        out.append(f"  lu_matvec(md, u[{i}], mu);")
        out.append("#if GS_TAN_MUTATE == 1")
        out.append("  for (int d = 0; d < DIM; ++d) mu[d] = (real)0;   // mutation: Jdot u dropped")
        out.append("#endif")
        out.append("  {")
        if pre:
            expr = "(fad[d] + rhs[d])"
        else:
            for j, cij in c_terms:
                out.append(f"    const real c{j} = {_lit(cij)} / h;")
            expr = "fad[d]" + "".join(f" + c{j} * ud[{j}][d]" for j, _ in c_terms)
        if has_d:
            out.append(f"    const real hd = h * {_lit(dd[i])};")
            out.append("#if HAS_DFDT")
            out.append(f"    for (int d = 0; d < DIM; ++d) rhs[d] = ({expr} + hd * ftd[d]) - mu[d];")
            out.append("#else")
            out.append("    (void)hd;")
            out.append(f"    for (int d = 0; d < DIM; ++d) rhs[d] = ({expr}) - mu[d];")
            out.append("#endif")
        else:
            out.append(f"    for (int d = 0; d < DIM; ++d) rhs[d] = ({expr}) - mu[d];")
        out.append("  }")
        out.append(f"  lu_solve(v, rhs, ud[{i}]);")
        if i in checked:
            out.append(f"  {{ const int c = lu_residual_tan(vm, ud[{i}], rhs, (real)GS_RESID_TOL);")
            out.append("#if GS_TAN_DIAG && !defined(__CUDACC__)")
            out.append(f"    if (c != 1) gs_tan_diag({i}, c, t, h, vm, v, ud[{i}], rhs, y, yd);")
            out.append("#endif")
            out.append("    ok = ok && c != 0; fl = fl || c == 2; }")
    if accum and _accum_bnext(A, b):
        out.append(f"  for (int d = 0; d < DIM; ++d) yd[d] = yad[d] + {_lit(b[S - 1])} * ud[{S - 1}][d];")
    else:
        bterms = [(i, b[i]) for i in range(S) if b[i] != 0.0]
        out.append("  for (int d = 0; d < DIM; ++d) yd[d] = yd[d]"
                   + "".join(f" + {_lit(bi)} * ud[{i}][d]" for i, bi in bterms) + ";")
    out.append("  (void)fa;")
    if not checked:
        out.append("  (void)vm;")
    return "\n".join(out)


# --------------------------------------------------------------------------------------------
# Warp-cooperative layout (layout="warp", opt-in): one warp per trajectory, see
# kernels/rodas5p_warp_block.cu.in. Nothing below runs for the default layout ("thread").
# --------------------------------------------------------------------------------------------
_WARP_BLOCK = Path(__file__).parent / "kernels" / "rodas5p_warp_block.cu.in"
_WARP_ANCHOR = "#ifdef __CUDACC__\n// One thread per trajectory, SoA I/O (column tid)."
_WARP_HOST_CALL = ("int st = solve_one(y, pl, tb, t0[j], t1[j], dt0[j], rtol[j], atol[j], max_steps, "
                   "&na, &nr")
_WARP_LAUNCH = "  if (n > 0)\n    rodas5p_kernel<<<grid, bs, 0, stream>>>("
LAYOUTS = ("thread", "warp")
WARP_FIELDS = ("matvec", "code")


def y_degree(prog) -> list:
    """Degree in y of every output of a ScalarProgram, by a structural walk: 0 = no y, 1 = homogeneous
    linear in y, 2 = affine (linear plus a y-free term), 3 = nonlinear or not provably linear. Rules:
    y is 1; inputs and constants are 0; add/sub of degree-1 terms (or a zero constant) stay 1; a
    product or quotient by a y-free factor keeps the degree; neg and float converts keep it; a select
    with a y-free predicate takes its cases' common degree; every other op on a y-dependent value is 3."""
    deg = {}
    for n in prog.needed(list(prog.outputs)):
        op, args = prog.ops[n], prog.args[n]
        a = [deg[x] for x in args]
        if op == "y":
            d = 1
        elif not args or all(x == 0 for x in a):
            d = 0
        elif op in ("add", "sub"):
            if all(x == 1 or (x == 0 and prog.is_zero(z)) for x, z in zip(a, args)):
                d = 1
            else:
                d = 2 if max(a) <= 2 else 3
        elif op == "mul":
            d = max(a) if (min(a) == 0 and max(a) <= 2) else 3
        elif op == "div":
            d = a[0] if (a[1] == 0 and a[0] <= 2) else 3
        elif op in ("neg", "convert") and prog.kinds[n] == "f":
            d = a[0]
        elif op == "select_n" and a[0] == 0:
            cs = a[1:]
            d = cs[0] if all(c == cs[0] for c in cs) else (2 if max(cs) <= 2 else 3)
        else:
            d = 3
        deg[n] = d
    return [0 if prog.is_zero(o) else deg[o] for o in prog.outputs]


def rhs_linear_in_y(f_jax, D: int, P: int, L: int = 0):
    """(True, "") if every output of f_jax is structurally homogeneous linear in y, i.e.
    f(t, y) = J(t) y with J independent of y (the condition of warp_field="matvec"); else
    (False, reason)."""
    from gradsolve.cuda import _scalar_ir
    prog = _scalar_ir.trace_rhs(f_jax, int(D), int(P), int(L))
    deg = y_degree(prog)
    bad = [i for i, d in enumerate(deg) if d not in (0, 1) or (d == 0 and not prog.is_zero(prog.outputs[i]))]
    if bad:
        kinds = {0: "y-free", 2: "affine in y", 3: "not provably linear in y"}
        return False, "; ".join(f"output {i} is {kinds.get(deg[i], deg[i])}" for i in bad[:5]) + \
            (f" (+{len(bad) - 5} more)" if len(bad) > 5 else "")
    return True, ""


def _wtab(name: str, vals, ctype: str = "int") -> str:
    """A host copy (name_h) and, under nvcc, a device copy (name_d) of a small index table. The device
    copy is a plain global array (not const: a const __device__ array may be placed in the constant
    bank, which serialises the lane-divergent reads of the warp layout)."""
    vals = [int(v) for v in vals]
    body = ", ".join(str(v) for v in vals) if vals else "0"
    n = max(len(vals), 1)
    return (f"static const {ctype} {name}_h[{n}] = {{{body}}};\n"
            f"#ifdef __CUDACC__\n__device__ {ctype} {name}_d[{n}] = {{{body}}};   // global, read through __ldg\n#endif")


def warp_stage_times():
    """(distinct stage-time coefficients in order of first use, stage -> index into them)."""
    cs, kidx = [], []
    for ci in _r5.RODAS5P_C:
        ci = float(ci)
        if ci not in cs:
            cs.append(ci)
        kidx.append(cs.index(ci))
    if cs[0] != 0.0:
        raise AssertionError("the first stage time must be t (c_1 = 0)")
    return cs, kidx


def _warp_residual(i: int, rc: int) -> list:
    """The residual test after stage i as a warp phase: rows over lanes, then warp-wide max / AND
    (GSW_RED_MAX, GSW_RED_AND: shuffles and a vote on the card, folds in lane order on the host)."""
    if rc == 3:
        return ["  {",
                "  real rmax = (real)0, bmax = (real)0, xmax = (real)0;",
                "  int fin = 1;",
                "  GSW_LANES",
                "    real rm = (real)0, bm = (real)0, xm = (real)0;",
                "    int fl = 1;",
                "    for (int d = lane; d < DIM; d += 32) {",
                f"      const real r = rhs[d] - gsw_mrowdot(sh->vm, u[{i}], d);",
                f"      fl = fl && isfinite(r) && isfinite(u[{i}][d]);",
                f"      rm = fmax(rm, fabs(r)); bm = fmax(bm, fabs(rhs[d])); xm = fmax(xm, fabs(u[{i}][d]));",
                "    }",
                "    GSW_RED_MAX(rmax, rm); GSW_RED_MAX(bmax, bm); GSW_RED_MAX(xmax, xm); GSW_RED_AND(fin, fl);",
                "  GSW_END",
                "  if (!(fin && rmax <= (real)GS_RESID_TOL_CHEAP * (bmax + mnorm * xmax))) GSW_FAIL",
                "  }"]
    if rc == 2:
        return ["  {",
                "  real rmax = (real)0, bmax = (real)0;",
                "  int fin = 1;",
                "  GSW_LANES",
                "    real rm = (real)0, bm = (real)0;",
                "    int fl = 1;",
                "    for (int d = lane; d < DIM; d += 32) {",
                f"      const real r = gsw_mrowdot(sh->vm, u[{i}], d) - rhs[d];",
                "      fl = fl && isfinite(r);",
                "      rm = fmax(rm, fabs(r)); bm = fmax(bm, fabs(rhs[d]));",
                "    }",
                "    GSW_RED_MAX(rmax, rm); GSW_RED_MAX(bmax, bm); GSW_RED_AND(fin, fl);",
                "  GSW_END",
                "  if (!(fin && rmax <= (real)GS_RESID_TOL * bmax)) GSW_FAIL",
                "  }"]
    if rc == 1:
        return ["  {",
                "  int resok = 1;",
                "  GSW_LANES",
                "    int okr = 1;",
                f"    for (int d = lane; d < DIM; d += 32) okr = okr & gsw_mrowres(sh->vm, u[{i}], rhs, d, (real)GS_RESID_TOL);",
                "    GSW_RED_AND(resok, okr);",
                "  GSW_END",
                "  if (!resok) GSW_FAIL",
                "  }"]
    return []


def emit_warp_stages(rc: int, stages, matvec: bool) -> str:
    """The eight stages of gsw_attempt (after the pivot test) and y_next / err, as warp phases. Same
    coefficients and expressions as emit_stages; the field is J(t_k) Y (matvec) or the generated
    field on lane 0."""
    A, C, b, bt = _r5._A_STORED, _r5._C_STORED, _r5._B_STORED, _r5._BTILDE_STORED
    c, dd = _r5.RODAS5P_C, _r5.RODAS5P_D
    _, kidx = warp_stage_times()
    S = A.shape[0]
    sel = set() if rc == 0 else ((set(range(8)) if rc in (1, 2) else {7}) if stages is None else set(stages))
    out = []
    for i in range(S):
        out.append(f"  // stage {i + 1}")
        a_terms = [(j, A[i, j]) for j in range(i) if A[i, j] != 0.0]
        c_terms = [(j, C[i, j]) for j in range(i) if C[i, j] != 0.0]
        has_d = dd[i] != 0.0
        if a_terms:
            expr = "y[d]" + "".join(f" + {_lit(a)} * u[{j}][d]" for j, a in a_terms)
            out += ["  GSW_LANES", f"    for (int d = lane; d < DIM; d += 32) ya[d] = {expr};", "  GSW_END"]
            yarg = "ya"
        else:
            yarg = "y"
        if matvec:
            fexpr = f"gsw_jrowdot(sh->J[{kidx[i]}], {yarg}, d)"
        else:
            targ = "t" if c[i] == 0.0 else f"t + {_lit(c[i])} * h"
            out += ["  GSW_LANES", f"    if (lane == 0) field({targ}, {yarg}, p, tab, sh->fa);", "  GSW_END"]
            fexpr = "sh->fa[d]"
        tail = "".join(f" + c{j} * u[{j}][d]" for j, _ in c_terms)
        out.append("  GSW_LANES")
        out += [f"    const real c{j} = {_lit(cij)} / h;" for j, cij in c_terms]
        if has_d:
            out += [f"    const real hd = h * {_lit(dd[i])};",
                    "#if HAS_DFDT",
                    f"    for (int d = lane; d < DIM; d += 32) rhs[d] = {fexpr}{tail} + hd * ft[d];",
                    "#else",
                    "    (void)hd;",
                    f"    for (int d = lane; d < DIM; d += 32) rhs[d] = {fexpr}{tail};",
                    "#endif"]
        else:
            out.append(f"    for (int d = lane; d < DIM; d += 32) rhs[d] = {fexpr}{tail};")
        out.append("  GSW_END")
        out += ["  GSW_LANES", f"    if (lane == 0) lu_solve(sh->v, rhs, u[{i}]);", "  GSW_END"]
        if i in sel:
            out += _warp_residual(i, rc)
    bterms = [(i, b[i]) for i in range(S) if b[i] != 0.0]
    eterms = [(i, bt[i]) for i in range(S) if bt[i] != 0.0]
    eexpr = " + ".join(f"{_lit(ei)} * u[{i}][d]" for i, ei in eterms) if eterms else "(real)0"
    out += ["  GSW_LANES",
            "    for (int d = lane; d < DIM; d += 32) {",
            "      ynew[d] = y[d]" + "".join(f" + {_lit(bi)} * u[{i}][d]" for i, bi in bterms) + ";",
            f"      err[d] = {eexpr};",
            "    }",
            "  GSW_END"]
    return "\n".join(out)


def _warp_block(pieces, D: int, rc: int, stages, matvec: bool, y_used, has_saves: bool) -> str:
    m = re.search(r"#define NSLOT (\d+)", pieces.c_code)
    nslot = int(m.group(1)) if m else int(pieces.n_slot)
    ent = sorted((int(i), int(j), int(s)) for (i, j, s) in pieces.entries)
    slot_of = {(i, j): s for (i, j, s) in ent}
    mptr, mslot, mcol = [0], [], []
    for r in range(D):
        row = [(j, s) for (i, j, s) in ent if i == r]
        mslot += [s for _, s in row]
        mcol += [j for j, _ in row]
        mptr.append(len(mslot))
    pattern = sorted((int(i), int(j)) for (i, j) in pieces.info["pattern"])
    jslots = {slot_of[ij] for ij in pattern}
    diag = [int(s) for s in pieces.diag_slots]
    tabs = [_wtab("gsw_slotj", [1 if s in jslots else 0 for s in range(nslot)], "unsigned char"),
            _wtab("gsw_isdiag", [1 if s in set(diag) else 0 for s in range(nslot)], "unsigned char"),
            _wtab("gsw_mptr", mptr), _wtab("gsw_mslot", mslot), _wtab("gsw_mcol", mcol),
            _wtab("gsw_dslot", diag)]
    if matvec:
        jptr, jslot, jcol = [0], [], []
        for r in range(D):
            row = [(j, slot_of[(i, j)]) for (i, j) in pattern if i == r]
            jslot += [s for _, s in row]
            jcol += [j for j, _ in row]
            jptr.append(len(jslot))
        tabs += [_wtab("gsw_jptr", jptr), _wtab("gsw_jslot", jslot), _wtab("gsw_jcol", jcol)]
    used = list(y_used) if has_saves else []
    if has_saves:
        tabs.append(_wtab("gsw_used", used))
    cs, _ = warp_stage_times()
    nct = len(cs) if matvec else 1
    st = ["HD inline real gsw_stage_time(int k, real t, real h) {", "  switch (k) {"]
    for k in range(1, nct):
        st.append(f"    case {k}: return t + {_lit(cs[k])} * h;")
    st += ["    default: (void)h; return t;", "  }", "}"]
    defines = "\n".join([
        f"#define GSW_MATVEC {1 if matvec else 0}",
        f"#define GSW_NCT {nct}",
        f"#define GSW_NUSED {len(used)}",
        "#define GSW_FAIL { GSW_LANES for (int d = lane; d < DIM; d += 32) { sh->ynew[d] = (real)NAN; "
        "sh->err[d] = (real)NAN; } GSW_END return false; }"])
    blk = _WARP_BLOCK.read_text()
    fills = (("@GSW_DEFINES@", defines), ("@GSW_TABLES@", "\n".join(tabs)),
             ("@GSW_STAGE_TIME@", "\n".join(st)),
             ("@GSW_DENSE_ONE@", emit_dense(True) if has_saves else ""),
             ("@GSW_STAGES@", emit_warp_stages(rc, stages, matvec)))
    for tok, val in fills:
        blk = blk.replace(tok, val)
    left = [tok for tok, _ in fills if tok in blk]
    if left:
        raise RuntimeError(f"unfilled warp-block tokens: {left}")
    return blk


def _warp_source(src: str, pieces, D: int, rc: int, stages, matvec: bool, y_used, has_saves: bool,
                 nt: int = 0, ds_f32: bool = False, tan_check: str = "componentwise") -> str:
    """Insert the warp-cooperative block before the per-thread kernel, route the CPU loop over
    trajectories through its host emulation and the CUDA launch through rodas5p_warp_kernel. With
    tangents (nt > 0) the block is the tangent one and the host call is the shared-primal loop's."""
    host_call = _WARP_TAN_HOST_CALL if nt else _WARP_HOST_CALL
    for anchor, n in ((_WARP_ANCHOR, 1), (host_call, 2), (_WARP_LAUNCH, 1)):
        if src.count(anchor) != n:
            raise RuntimeError(f"layout='warp': anchor found {src.count(anchor)} times, expected {n}: "
                               f"{anchor[:60]!r}")
    blk = _warp_block(pieces, D, rc, stages, matvec, y_used, has_saves)
    if nt:
        blk = _warp_tan_block(blk, matvec, ds_f32, tan_check)
    # tangent builds: the per-thread kernel (never launched) is left out of the CUDA build (nvcc time)
    src = src.replace(_WARP_ANCHOR, blk + (_WARP_ANCHOR.replace("#ifdef __CUDACC__", "#if defined(__CUDACC__) && "
                                                                 "!GS_LAYOUT_WARP") if nt else _WARP_ANCHOR))
    src = src.replace(host_call, host_call.replace("solve_one(", "solve_one_warp("))
    src = _warp_launch_edits(src, field_dot_noinline=bool(nt) and not matvec)
    return src.replace(_WARP_LAUNCH, "  size_t gsw_smem = 0;\n"
                       "  if (n > 0) {\n"
                       "    const char* gsw_why = gsw_launch_setup(n, &grid, &bs, &gsw_smem);\n"
                       "    if (gsw_why) return ffi::Error::Internal(std::string(\"Rodas5PFwd (layout warp): \") + gsw_why);\n"
                       "  }\n"
                       "  if (n > 0)\n"
                       "    rodas5p_warp_kernel<<<grid, bs, gsw_smem, stream>>>(")



# --------------------------------------------------------------------------------------------
# Warp layout with tangents (layout="warp", tangents=NT; opt-in): kernels/rodas5p_warp_tan.cu.in
# replaces the forward warp block's stepper, solve core, kernel and launch setup. Nothing below runs
# for forward builds (their warp source is unchanged).
# --------------------------------------------------------------------------------------------
_WARP_TAN_BLOCK = Path(__file__).parent / "kernels" / "rodas5p_warp_tan.cu.in"
_WARP_TAN_HOST_CALL = ("int st = solve_one(y, pl, tb, t0[j], t1[j], dt0[j], rtol[j], atol[j], max_steps,\n"
                       "                       &na, &nr")
_WARP_STEPPER_HEAD = ("// The stepper over one trajectory (every lane holds the same copy; the vectors are in sh).\n"
                      "struct WarpStepper {")
_WARP_LAUNCH_HEAD = "// Launch geometry: block = whole warps"
_WARP_END = "// ====================== end of the warp-cooperative layout ======================\n"
_WARP_TAN_STRUCT_EDITS = (
    ("#if GS_RESIDUAL_CHECK\n  real vm[NNZ_M];", "#if GS_RESIDUAL_CHECK || GS_NT\n  real vm[NNZ_M];"),
    ("#if GS_RESIDUAL_CHECK\n      if (s < NNZ_M) sh->vm[s] = vv;",
     "#if GS_RESIDUAL_CHECK || GS_NT\n      if (s < NNZ_M) sh->vm[s] = vv;"),
    ("  real enorm;\n  int ok;\n};", """  // tangents: GS_NT directions
  real ud[GS_NT][8][DIM];      // tangent stages; rows 0-3 := tangent dense vectors on a step with a save
  real yd[GS_NT][DIM], yad[GS_NT][DIM], rhst[GS_NT][DIM];
#if HAS_DFDT
  real ftd[GS_NT][DIM];
#endif
#if GS_SAVES
  real ydn[GS_NT][DIM];        // the tangent at the accepted step's start
  real Dp[4][DIM];             // the primal dense vectors and Delta (u stays intact for the t1 term)
#endif
#if GSW_MATVEC
  real Jd[GSW_NCT][GS_NT][NNZ_M];   // Jd at the distinct stage times (J's slots)
#else
  real md[GS_NT][NNZ_M];       // -Jd(t) over M's slots
  real fad[GS_NT][DIM];
#endif
  real pd[GS_NT][NPARAM + 1];
  real t1d[GS_NT];
  const real* tabd[GS_NT];
#if GS_SAVES
  const real* tsd[GS_NT];
  const real* srowd[GS_NT];
  GSW_DSREAL* dS[GS_NT];
#endif
  real enorm;
  int ok;
};"""),
)


def emit_warp_dense4() -> str:
    """Body of gswt_dense4: component d of D_1..D_3 (o[0..2]) and Delta (o[3]), dense_coeffs_to's expressions."""
    lines = [f"  o[{r}] = {e};" for r, e in enumerate(_dense_exprs())]
    b = _r5._B_STORED
    terms = " + ".join(f"{_lit(bi)} * u[{i}][d]" for i, bi in enumerate(b) if bi != 0.0)
    lines.append(f"  o[3] = {terms or '(real)0'};")
    return "\n".join(lines)


def emit_warp_tan_stages(matvec: bool, tan_check: str = "componentwise") -> str:
    """The eight tangent stages of gswt_step and yd_next as warp phases, every direction at once. Same
    coefficients and expressions as emit_tangent_stages (checked solves); the field is field_dot on lanes
    0..GS_NT-1 (code) or J(t_i) Yd_i + Jd(t_i) Y_i over rows (matvec). tan_check as emit_tangent_stages_opt:
    "componentwise" (default: every stage's residual test, the source unchanged), "last" (stage 8 only) or "off"
    (none); the test sets only the direction's tangent status, never a value."""
    if tan_check not in TAN_CHECKS:
        raise ValueError(f"tan_check must be one of {TAN_CHECKS}, got {tan_check!r}")
    A, C, b = _r5._A_STORED, _r5._C_STORED, _r5._B_STORED
    c, dd = _r5.RODAS5P_C, _r5.RODAS5P_D
    _, kidx = warp_stage_times()
    S = A.shape[0]
    out = []
    for i in range(S):
        out.append(f"  // tangent stage {i + 1}")
        a_terms = [(j, A[i, j]) for j in range(i) if A[i, j] != 0.0]
        c_terms = [(j, C[i, j]) for j in range(i) if C[i, j] != 0.0]
        has_d = dd[i] != 0.0
        targ = "t" if c[i] == 0.0 else f"t + {_lit(c[i])} * h"
        if a_terms:
            ya = "y[d]" + "".join(f" + {_lit(a)} * u[{j}][d]" for j, a in a_terms)
            yad = "sh->yd[k][d]" + "".join(f" + {_lit(a)} * sh->ud[k][{j}][d]" for j, a in a_terms)
            out += ["  GSW_LANES",
                    f"    for (int d = lane; d < DIM; d += 32) ya[d] = {ya};",
                    "    for (int k = 0; k < GS_NT; ++k)",
                    f"      for (int d = lane; d < DIM; d += 32) sh->yad[k][d] = {yad};",
                    "  GSW_END"]
            yarg, ydarg = "ya", "sh->yad[k]"
        else:
            yarg, ydarg = "y", "sh->yd[k]"
        if matvec:
            fexpr = (f"(gsw_jrowdot(sh->J[{kidx[i]}], {ydarg}, d) + "
                     f"gsw_jrowdot(sh->Jd[{kidx[i]}][k], {yarg}, d))")
            muexpr = f"-gsw_jrowdot(sh->Jd[0][k], u[{i}], d)"
        else:
            out += ["  GSW_LANES",
                    "    if (lane < GS_NT) {",
                    "      const int k = lane;",
                    f"      field_dot({targ}, {yarg}, {ydarg}, p, sh->pd[k], tab, sh->tabd[k], sh->rhst[k], sh->fad[k]);",
                    "    }",
                    "  GSW_END"]
            fexpr = "sh->fad[k][d]"
            muexpr = f"gsw_mrowdot(sh->md[k], u[{i}], d)"
        tail = "".join(f" + c{j} * sh->ud[k][{j}][d]" for j, _ in c_terms)
        out.append("  GSW_LANES")
        out += [f"    const real c{j} = {_lit(cij)} / h;" for j, cij in c_terms]
        body = ["    for (int k = 0; k < GS_NT; ++k)",
                "      for (int d = lane; d < DIM; d += 32) {",
                f"        const real mu = {muexpr};"]
        if has_d:
            out += [f"    const real hd = h * {_lit(dd[i])};"]
            out += body + ["#if HAS_DFDT",
                           f"        sh->rhst[k][d] = ({fexpr}{tail} + hd * sh->ftd[k][d]) - mu;",
                           "#else",
                           "        (void)hd;",
                           f"        sh->rhst[k][d] = ({fexpr}{tail}) - mu;",
                           "#endif"]
        else:
            out += body + [f"        sh->rhst[k][d] = ({fexpr}{tail}) - mu;"]
        out += ["      }", "  GSW_END"]
        out += ["  GSW_LANES", f"    if (lane < GS_NT) lu_solve(sh->v, sh->rhst[lane], sh->ud[lane][{i}]);", "  GSW_END"]
        if not (tan_check == "componentwise" or (tan_check == "last" and i == S - 1)):
            continue
        out += ["  {",
                "  int okv[GS_NT], flv[GS_NT];",
                "  for (int k = 0; k < GS_NT; ++k) { okv[k] = 1; flv[k] = 0; }",
                "  GSW_LANES",
                "    for (int k = 0; k < GS_NT; ++k) {",
                "      int okl = 1, fll = 0;",
                "      for (int d = lane; d < DIM; d += 32) {",
                f"        const int cr = gswt_rowres_tan(sh->vm, sh->ud[k][{i}], sh->rhst[k], d, (real)GS_RESID_TOL);",
                "        okl = okl & (cr != 0); fll = fll | (cr == 2);",
                "      }",
                "      GSW_RED_AND(okv[k], okl); GSW_RED_OR(flv[k], fll);",
                "    }",
                "  GSW_END",
                "  for (int k = 0; k < GS_NT; ++k) {",
                "    const int cs = okv[k] ? (flv[k] ? 2 : 1) : 0;",
                "    tok[k] = tok[k] && cs != 0; tfl[k] = tfl[k] || cs == 2;",
                "  }",
                "  }"]
    bterms = [(i, b[i]) for i in range(S) if b[i] != 0.0]
    out += ["  GSW_LANES",
            "    for (int k = 0; k < GS_NT; ++k)",
            "      for (int d = lane; d < DIM; d += 32) {",
            "#if GS_SAVES",
            "        sh->ydn[k][d] = sh->yd[k][d];",
            "#endif",
            "        sh->yd[k][d] = sh->yd[k][d]" + "".join(f" + {_lit(bi)} * sh->ud[k][{i}][d]" for i, bi in bterms) + ";",
            "      }",
            "  GSW_END"]
    return "\n".join(out)


def _warp_tan_block(blk: str, matvec: bool, ds_f32: bool, tan_check: str = "componentwise") -> str:
    """The filled forward warp block turned into the tangent one: vm also without a residual test, the tangent
    members of WarpShared, and the stepper / solve core / kernel / launch section replaced by
    rodas5p_warp_tan.cu.in (with its own launch setup: internal linkage, opt-in on every launch)."""
    for old, new in _WARP_TAN_STRUCT_EDITS:
        if blk.count(old) != 1:
            raise RuntimeError(f"layout='warp' with tangents: anchor {old[:50]!r} found {blk.count(old)} times")
        blk = blk.replace(old, new)
    blk = blk.replace("struct WarpShared {", f"#define GSW_DSREAL {'GS_SREAL' if ds_f32 else 'real'}\n"
                      "struct WarpShared {", 1)
    for a in (_WARP_STEPPER_HEAD, _WARP_LAUNCH_HEAD, _WARP_END):
        if blk.count(a) != 1:
            raise RuntimeError(f"layout='warp' with tangents: anchor {a[:50]!r} found {blk.count(a)} times")
    i0, e0 = blk.index(_WARP_STEPPER_HEAD), blk.index(_WARP_END)
    tan = _WARP_TAN_BLOCK.read_text()
    fills = (("@GSWT_DEFINES@", f"#define GSWT_MATVEC {1 if matvec else 0}"),
             ("@GSWT_DENSE4@", emit_warp_dense4()),
             ("@GSWT_STAGES@", emit_warp_tan_stages(matvec, tan_check)))
    for tok, val in fills:
        tan = tan.replace(tok, val)
    left = [tok for tok, _ in fills if tok in tan]
    if left:
        raise RuntimeError(f"unfilled warp tangent tokens: {left}")
    return blk[:i0] + tan + blk[e0 + len(_WARP_END):]


_LAUNCH_ERR = ("  cudaError_t e = cudaGetLastError();\n"
               "  if (e != cudaSuccess) return ffi::Error::Internal(std::string(\"CUDA: \") + cudaGetErrorString(e));\n")
_FIELD_DOT_HEAD = "HD inline void field_dot("


def _warp_launch_edits(src: str, field_dot_noinline: bool = False) -> str:
    """Warp builds: the CUDA handler's launch check reports the launch geometry and the kernel's and device's limits
    (gsw_launch_report). field_dot_noinline (tangent builds with warp_field="code"): field_dot out of line on the
    card (__noinline__, as the per-thread tangent kernel compiles it; the warp code otherwise inlines it in all eight
    stages and spills)."""
    i = src.index(_WARP_LAUNCH)
    j = src.find(_LAUNCH_ERR, i)
    if j < 0 or src.count(_WARP_LAUNCH) != 1:
        raise RuntimeError("layout='warp': the launch check after the kernel launch was not found")
    src = src[:j] + _LAUNCH_ERR.replace('std::string(\"CUDA: \") + cudaGetErrorString(e)',
                                        'std::string(\"Rodas5PFwd (layout warp) launch: \") + '
                                        'gsw_launch_report(e, grid, bs, gsw_smem)') + src[j + len(_LAUNCH_ERR):]
    if field_dot_noinline:
        if src.count(_FIELD_DOT_HEAD) != 1:
            raise RuntimeError("layout='warp' with tangents: field_dot's definition not found exactly once")
        src = src.replace(_FIELD_DOT_HEAD, "#ifdef __CUDACC__\n#define GSWT_FD_DECL static __host__ __device__ __noinline__\n"
                          "#else\n#define GSWT_FD_DECL inline\n#endif\nGSWT_FD_DECL void field_dot(")
    return src
