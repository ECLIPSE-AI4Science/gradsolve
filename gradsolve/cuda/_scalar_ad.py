"""Symbolic sparse Jacobian df/dy and time derivative df/dt of a ``ScalarProgram``.

Forward differentiation over the SSA of ``_scalar_ir``: every node carries a sparse tangent
dict ``{column: derivative node}``, where a column is a state index ``j`` (d/dy_j) or ``T``
(d/dt). A missing column is a structural zero, as JAX's symbolic ``Zero`` tangent: it is
never multiplied, so the pattern stays sparse. Derivative nodes are appended to the SAME
program, so they share the primal subexpressions (and are hash-consed and constant-folded
like any node); a derivative that folds to the constant 0 is dropped from the pattern.

Derivative conventions are JAX's, transcribed rule by rule from jax 0.10.1
``jax/_src/lax/lax.py`` including their expression order:
  max/min    g * _balanced_eq(x, ans, y): 1 if x == ans, halved if y == ans too (ties split
             0.5 / 0.5), 0 otherwise; NaN gives 0
  abs        select(x >= 0, g, -g)                       (derivative +1 at x = 0)
  pow        d/dx: g * (y * x^(y-1)); d/dy: g * (log(x if x != 0 else 1) * ans), the d/dy term
             only when y depends on the inputs; integer exponent: 0 where y == 0
  integer_pow  n = 1: g; n = 2: g * (2 x); else g * (n * x^(n-1)); n = 0: zero
  div        g / y  and  (-g * x) * y^-2
  sqrt       g * (0.5 / ans);  rsqrt: g * (-0.5 * (ans / x));  tanh: (g + g ans)(1 - ans)
  tan        g * (1 + ans^2), ``square`` of the primal node;  logistic: g * (s (1 - s)), s the
             primal node (accuracy HIGHEST: g * (s logistic(-x)))
  clamp      select(lo < x < hi, g, 0) for x (strict, so 0 at the bounds); for lo:
             select(lo > x and lo < hi); for hi: select(hi < x)
  select_n   picks the selected case's derivative at run time; the pattern keeps every case
  zero       floor, ceil, sign, comparisons, integer and bool nodes, table loads, ``p``
Table loads have zero derivative (the index is piecewise constant, as through floor in JAX),
so df/dt flows through the float arithmetic around the loads.
"""
from __future__ import annotations

from dataclasses import dataclass

from gradsolve.cuda._scalar_ir import F, ScalarProgram, emit_c, emit_function

T = -1  # tangent column of t


@dataclass
class JacProgram:
    """Sparse Jacobian and df/dt of ``prog`` (whose node list now also holds them).

    ``pattern``: sorted ``(i, j)`` structural nonzeros of df_i/dy_j. ``jac``: ``{(i, j): node}``.
    ``dfdt``: list of ``D`` nodes (a constant-zero node where f_i does not depend on t), or
    ``None`` when f does not depend on t at all; ``has_dfdt`` says which.
    """
    prog: ScalarProgram
    pattern: list
    jac: dict
    dfdt: list | None

    @property
    def has_dfdt(self):
        return self.dfdt is not None

    @property
    def nnz(self):
        return len(self.pattern)


_LEAVES = ("y", "t", "p", "tab", "tdot", "ydot", "pdot", "tabdot")


def _logistic_tangent(A, c, s, x, g, highest):
    """JAX's logistic JVP (jax 0.10.1, lax.py): mul(t, mul(s, sub(1, s))) where s is the primal
    node; with accuracy HIGHEST mul(t, mul(s, logistic(neg(x))))."""
    f = A("mul", s, A("logistic", A("neg", x), param=True)) if highest \
        else A("mul", s, A("sub", c(1.0, F), s))
    return {k: A("mul", v, f) for k, v in g.items()}


def _tangent_rules(prog, seed):
    """Return ``rule(n, tang) -> dict`` computing node ``n``'s tangent dict.

    ``seed(n)`` gives the tangent dict of a leaf node (op ``y``, ``t``, ``p``, ``tab`` or a
    tangent input); every other node follows the one rule table below, so the Jacobian
    sweep and the directional tangent sweep share the same rules (JAX's conventions)."""
    A = prog.apply
    c = prog.const

    def scale(td, f):
        """{k: g * f} (JAX writes mul(g, factor))."""
        return {k: A("mul", g, f) for k, g in td.items()}

    def is_neg_of(u, v):
        return prog.ops[u] == "neg" and prog.args[u][0] == v

    def tadd(u, v):
        # Tangent-only cancellation: X + (-X) is a structural zero (jacfwd evaluates it to
        # exactly 0 for finite X; it differs only when X itself is inf/NaN). Never applied
        # to primal nodes. rhs_flat has one such entry, J[5, 2].
        if is_neg_of(u, v) or is_neg_of(v, u):
            return c(0.0, F)
        return A("add", u, v)

    def tsub(u, v):
        if u == v:
            return c(0.0, F)
        return A("sub", u, v)

    def add(t1, t2):
        out = dict(t1)
        for k, g in t2.items():
            out[k] = tadd(out[k], g) if k in out else g
        return out

    def sub(t1, t2):
        out = dict(t1)
        for k, g in t2.items():
            out[k] = tsub(out[k], g) if k in out else A("neg", g)
        return out

    def select(pred, td, on_true):
        """{k: select(pred, g, 0)} if on_true else {k: select(pred, 0, g)}."""
        z = c(0.0, F)
        return {k: (A("select_n", pred, z, g) if on_true else A("select_n", pred, g, z))
                for k, g in td.items()}

    def balanced_eq(x, z, y):
        # lax._balanced_eq(x, z, y) = select(x == z, 1, 0) / select(y == z, 2, 1)
        one, zero, two = c(1.0, F), c(0.0, F), c(2.0, F)
        num = A("select_n", A("eq", x, z), zero, one)
        den = A("select_n", A("eq", y, z), one, two)
        return A("div", num, den)

    def replace_zero(x):
        # lax._replace_zero(x) = select(x == 0, 1, x)
        return A("select_n", A("eq", x, c(0.0, F)), x, c(1.0, F))

    def rule(n, tang):
        op, kind, args = prog.ops[n], prog.kinds[n], prog.args[n]
        if kind != F:
            return {}                      # int / bool nodes: zero derivative
        if op in _LEAVES:
            return seed(n)
        if op in ("const", "floor", "ceil", "sign"):
            return {}
        g = [tang[a] for a in args]
        if op == "convert":
            return dict(g[0]) if prog.kinds[args[0]] == F else {}
        if op == "add":
            return add(g[0], g[1])
        if op == "sub":
            return sub(g[0], g[1])
        if op == "neg":
            return {k: A("neg", v) for k, v in g[0].items()}
        if op == "mul":
            x, y = args
            return add(scale(g[0], y), {k: A("mul", x, v) for k, v in g[1].items()})
        if op == "div":
            x, y = args
            lhs = {k: A("div", v, y) for k, v in g[0].items()}
            rhs = {}
            if g[1]:
                inv2 = A("ipow", y, param=-2)
                rhs = {k: A("mul", A("mul", A("neg", v), x), inv2) for k, v in g[1].items()}
            return add(lhs, rhs)
        if op in ("max", "min"):
            x, y = args
            out = {}
            if g[0]:
                out = scale(g[0], balanced_eq(x, n, y))
            if g[1]:
                out = add(out, scale(g[1], balanced_eq(y, n, x)))
            return out
        if op == "pow":
            x, y = args
            out = {}
            if prog.kinds[y] == F:
                if g[0]:
                    jac = A("mul", y, A("pow", x, A("sub", y, c(1.0, F))))
                    out = scale(g[0], jac)
                if g[1]:            # only when the exponent depends on the inputs
                    out = add(out, scale(g[1], A("mul", A("log", replace_zero(x)), n)))
            elif g[0]:
                # integer exponent, converted to float first as JAX does:
                # select(y == 0, 0, replace_zero(y) * x^(y - 1))
                yf = A("convert", y, param=F)
                powm1 = A("pow", x, A("sub", yf, c(1.0, F)))
                jac = A("select_n", A("eq", yf, c(0.0, F)),
                        A("mul", replace_zero(yf), powm1), c(0.0, F))
                out = scale(g[0], jac)
            return out
        if op == "ipow":
            k = int(prog.params[n])
            x = args[0]
            if k == 0:
                return {}
            if k == 1:
                return dict(g[0])
            if k == 2:
                return scale(g[0], A("mul", c(2.0, F), x))
            return scale(g[0], A("mul", c(float(k), F), A("ipow", x, param=k - 1)))
        x = args[0] if args else None
        if op == "exp":
            return scale(g[0], n)
        if op == "log":
            return {k: A("div", v, x) for k, v in g[0].items()}
        if op == "sqrt":
            return scale(g[0], A("div", c(0.5, F), n))
        if op == "rsqrt":
            return scale(g[0], A("mul", c(-0.5, F), A("div", n, x)))
        if op == "sin":
            return scale(g[0], A("cos", x))
        if op == "cos":
            return {k: A("neg", A("mul", v, A("sin", x))) for k, v in g[0].items()}
        if op == "tan":         # jax 0.10.1 lax.py: mul(g, add(1, square(ans))), ans the primal node
            return scale(g[0], A("add", c(1.0, F), A("square", n)))
        if op == "logistic":
            return _logistic_tangent(A, c, n, args[0], g[0], prog.params[n])
        if op == "tanh":
            one_m = A("sub", c(1.0, F), n)
            return {k: A("mul", A("add", v, A("mul", v, n)), one_m) for k, v in g[0].items()}
        if op == "abs":
            pred = A("ge", x, c(0.0, F))
            return {k: A("select_n", pred, A("neg", v), v) for k, v in g[0].items()}
        if op == "square":
            return scale(g[0], A("mul", c(2.0, F), x))
        if op == "expm1":
            return scale(g[0], A("add", n, c(1.0, F)))
        if op == "log1p":
            return {k: A("div", v, A("add", x, c(1.0, F))) for k, v in g[0].items()}
        if op == "select_n":
            cases = g[1:]
            keys = sorted({k for cd in cases for k in cd})
            z = c(0.0, F)
            return {k: A("select_n", args[0], *[cd.get(k, z) for cd in cases]) for k in keys}
        if op == "clamp":
            lo, xx, hi = args
            out = {}
            if g[0]:
                out = select(A("and", A("gt", lo, xx), A("lt", lo, hi)), g[0], True)
            if g[1]:
                out = add(out, select(A("and", A("gt", xx, lo), A("lt", xx, hi)), g[1], True))
            if g[2]:
                out = add(out, select(A("lt", hi, xx), g[2], True))
            return out
        raise AssertionError(f"no derivative rule for op {op!r}")

    return rule


def jacobian(prog):
    """Differentiate ``prog`` (from ``_scalar_ir.trace_rhs``) w.r.t. y and t.

    Returns a :class:`JacProgram`; the derivative nodes are appended to ``prog``.
    """
    roots = list(prog.outputs)
    order = prog.needed(roots)          # primal nodes the outputs depend on, topological

    def seed(n):                        # columns: y_j -> j, t -> T; p and tables are constant
        op = prog.ops[n]
        if op == "y":
            return {prog.params[n]: prog.const(1.0, F)}
        if op == "t":
            return {T: prog.const(1.0, F)}
        return {}

    rule = _tangent_rules(prog, seed)
    tang = {}
    for n in order:
        td = rule(n, tang)
        tang[n] = {k: v for k, v in td.items() if not prog.is_zero(v)}

    jac, dfdt = {}, []
    for i, o in enumerate(prog.outputs):
        for k, v in tang[o].items():
            if k != T:
                jac[(i, k)] = v
        dfdt.append(tang[o].get(T))
    pattern = sorted(jac)
    if all(v is None for v in dfdt):
        dfdt = None
    else:
        z = prog.const(0.0, F)
        dfdt = [z if v is None else v for v in dfdt]
    return JacProgram(prog=prog, pattern=pattern, jac=jac, dfdt=dfdt)


def emit_jac_slots_c(jprog, slot):
    """``HD inline void jac_slots(real t, const real* REST y, const real* REST p,
    const real* REST tab, real* REST v)`` writing ``v[slot(i, j)] = J_ij`` (assignment) for
    every structural nonzero; other slots are untouched.

    ``slot`` is a callable ``(i, j) -> int`` or an object with a ``.slot(i, j)`` method
    (e.g. ``_sparse_lu.LUPlan``).
    """
    f = slot.slot if hasattr(slot, "slot") else slot
    assigns = [(int(f(i, j)), jprog.jac[(i, j)]) for (i, j) in jprog.pattern]
    src, n = emit_function(jprog.prog, "jac_slots", "v", assigns)
    jprog.n_jac_nodes = n
    return src


def emit_dfdt_c(jprog):
    """``HD inline void dfdt(real t, const real* REST y, const real* REST p,
    const real* REST tab, real* REST ft)`` writing every ``ft[i]``; ``""`` when f does not
    depend on t (``jprog.has_dfdt`` is False; the template then leaves HAS_DFDT undefined)."""
    if not jprog.has_dfdt:
        jprog.n_dfdt_nodes = 0
        return ""
    src, n = emit_function(jprog.prog, "dfdt", "ft", list(enumerate(jprog.dfdt)))
    jprog.n_dfdt_nodes = n
    return src


# ---------------------------------------------------------------------------------------
# Directional tangents (forward sensitivities on a frozen mesh)
# ---------------------------------------------------------------------------------------
# Custom derivative rules. _scalar_ir inlines custom_jvp / custom_vjp calls through their
# PRIMAL body, so a tangent of such a call would differ from JAX's wherever the custom rule
# is not the derivative of the body (e.g. jax.nn.relu at 0). Tangent builds refuse them, with
# no allow-list (a list keyed on the primal body alone cannot
# tell two different custom rules on the same body apart). Primal builds keep inlining them:
# the derivative of the body is the Jacobian of the function as computed, which is what the
# Rosenbrock matrix needs (the engine records the count, cuda_rodas5p.build).
def check_custom_rules(prog):
    """Raise ``UnsupportedRHS`` naming the first custom_jvp / custom_vjp call of ``prog``."""
    from gradsolve.cuda._scalar_ir import UnsupportedRHS
    for cc in getattr(prog, "custom_calls", ()):
        raise UnsupportedRHS(cc.primitive, (
            f"a custom derivative rule{' at ' + cc.where if cc.where else ''} is inlined "
            "through its primal body, so its tangent may differ from JAX's; tangent builds "
            "refuse custom_jvp / custom_vjp calls"))


def tangent(prog, roots, ndir=1, *, time=False):
    """Directional derivative of the nodes ``roots`` along ``ndir`` directions.

    Direction ``k`` seeds y_i with the input ``ydot`` (k, i), p_j with ``pdot`` (k, j) and a
    table load ``tab[idx]`` with the tangent-table load ``TABDOT(idx)`` at the same clamped
    index (the index is not differentiated, as JAX's jvp through floor and the XLA clamp).
    t has no tangent unless ``time=True`` (then it is seeded with the scalar input ``tdot``:
    the sources at a moving save time; the stage times stay frozen). The rules are the
    Jacobian sweep's, so ties, clamps and select_n follow JAX, and the tangent of a Jacobian
    node is the second-derivative contraction. Refuses custom_jvp / custom_vjp calls (see
    :func:`check_custom_rules`). Tangent nodes are appended to ``prog`` and memoised per
    ``(ndir, time)``. Returns ``[[node of root r along direction k] for k] for r]`` (a
    constant-zero node where the tangent is structurally zero).
    """
    check_custom_rules(prog)
    cache = prog.__dict__.setdefault("_tangent_cache", {}).setdefault((int(ndir), bool(time)), {})

    def seed(n):
        op = prog.ops[n]
        if op == "t" and time:
            return {k: prog.input("tdot", (k, 0)) for k in range(ndir)}
        if op == "y":
            return {k: prog.input("ydot", (k, prog.params[n])) for k in range(ndir)}
        if op == "p":
            return {k: prog.input("pdot", (k, prog.params[n])) for k in range(ndir)}
        if op == "tab":
            return {k: prog.tabdot(prog.args[n][0], k) for k in range(ndir)}
        return {}

    rule = _tangent_rules(prog, seed)
    for n in prog.needed(roots):
        if n not in cache:
            cache[n] = {k: v for k, v in rule(n, cache).items() if not prog.is_zero(v)}
    z = prog.const(0.0, F)
    return [[cache[r].get(k, z) for k in range(ndir)] for r in roots]


_TAN_INPUTS = ("t", "y", "ydot", "p", "pdot", "tab", "tabdot")
_TAN_INPUTS_TIME = ("t", "tdot", "y", "ydot", "p", "pdot", "tab", "tabdot")


def _default_macro(macro, ptr):
    # the template may define the macro first (e.g. an interleaved [L, NT] tangent table);
    # otherwise the tangent table is contiguous for this direction
    return f"#ifndef {macro}\n#define {macro}(i) {ptr}[(i)]\n#endif\n"


def emit_field_dot_c(prog):
    """``HD inline void field_dot(real t, const real* REST y, const real* REST ydot,
    const real* REST p, const real* REST pdot, const real* REST tab, const real* REST tabdot,
    real* REST dy, real* REST dydot)``: f and its directional derivative along
    (ydot, pdot, tabdot), one direction. Tangent-table loads go through ``TABDOT(i)``."""
    tans = tangent(prog, prog.outputs)
    src, n = emit_c(prog, "field_dot", _TAN_INPUTS,
                    [("dy", list(enumerate(prog.outputs))),
                     ("dydot", [(i, tk[0]) for i, tk in enumerate(tans)])])
    prog.n_field_dot_nodes = n
    return _default_macro("TABDOT", "tabdot") + src


def emit_jac_slots_dot_c(jprog, slot):
    """``HD inline void jac_slots_dot(t, y, ydot, p, pdot, tab, tabdot, real* REST vd)``
    writing ``vd[slot(i, j)] = J̇_ij`` (assignment) for every Jacobian nonzero whose tangent
    is not structurally zero; other slots untouched (the template zeroes them first).
    ``slot`` as in :func:`emit_jac_slots_c`."""
    f = slot.slot if hasattr(slot, "slot") else slot
    prog = jprog.prog
    tans = tangent(prog, [jprog.jac[ij] for ij in jprog.pattern])
    asg = [(int(f(i, j)), tk[0]) for (i, j), tk in zip(jprog.pattern, tans)
           if not prog.is_zero(tk[0])]
    src, n = emit_c(prog, "jac_slots_dot", _TAN_INPUTS, [("vd", asg)])
    jprog.n_jac_dot_nodes = n
    jprog.n_jac_dot_nnz = len(asg)
    return _default_macro("TABDOT", "tabdot") + src


def emit_dfdt_dot_c(jprog):
    """``HD inline void dfdt_dot(t, y, ydot, p, pdot, tab, tabdot, real* REST ft,
    real* REST ftdot)``: df/dt and its directional derivative; ``""`` when f does not depend on
    t (``jprog.has_dfdt`` False)."""
    if not jprog.has_dfdt:
        jprog.n_dfdt_dot_nodes = 0
        return ""
    prog = jprog.prog
    tans = tangent(prog, jprog.dfdt)
    src, n = emit_c(prog, "dfdt_dot", _TAN_INPUTS,
                    [("ft", list(enumerate(jprog.dfdt))),
                     ("ftdot", [(i, tk[0]) for i, tk in enumerate(tans)])])
    jprog.n_dfdt_dot_nodes = n
    return _default_macro("TABDOT", "tabdot") + src


def emit_sources_dot_c(prog, fname="sources_dot"):
    """``HD inline void sources_dot(real t, real tdot, const real* REST y,
    const real* REST ydot, const real* REST p, const real* REST pdot, const real* REST s,
    const real* REST sdot, real* REST out, real* REST outdot)`` for a program from
    ``trace_rhs(..., n_out=NSRC)`` (the s row read through the table mechanism): the sources
    and their directional derivative along (tdot, ydot, pdot, sdot). ``tdot`` is the save
    time's tangent (the save grid moves with theta): it contributes
    dS/dt tdot, and the caller passes ydot = the dense state tangent INCLUDING its
    y'(t_s) tdot term. Tangent loads of s go through ``SDOT(i)``."""
    tans = tangent(prog, prog.outputs, time=True)
    src, n = emit_c(prog, fname, _TAN_INPUTS_TIME,
                    [("out", list(enumerate(prog.outputs))),
                     ("outdot", [(i, tk[0]) for i, tk in enumerate(tans)])],
                    tab_name="s", tabdot_macro="SDOT")
    prog.n_sources_dot_nodes = n
    return _default_macro("SDOT", "sdot") + src
