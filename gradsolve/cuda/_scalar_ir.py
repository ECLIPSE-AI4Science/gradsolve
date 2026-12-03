"""Translate a user ``f_jax(t, y, p[, tab])`` into a scalar SSA program and emit it as C.

The per-thread sparse Rodas5P kernel (``cuda_rodas5p``) needs the right-hand side as
straight-line scalar code. ``trace_rhs`` walks ``jax.make_jaxpr(f_jax)`` at
``t:()``, ``y:(D,)``, ``p:(P,)`` (and ``tab:(L,)`` when ``L > 0``) and builds a list of
scalar nodes (static single assignment, SSA): every node is one scalar operation whose
arguments are earlier nodes.

Mechanism (the same as ``gradsolve/warp/jax_field.py``, which emits Warp source strings):
every jaxpr value is a numpy OBJECT array of its shape whose entries are node ids.
Reshaping primitives (slice, squeeze, reshape, broadcast_in_dim, concatenate, transpose,
iota, constant-index gather and dynamic_slice) run the matching numpy operation on that id
array, so they emit nothing. Elementwise primitives create one node per element.

Tables. ``tab`` (e.g. 96002 spline values per cosmology) is NOT scalarised. It is a
``TableRef(off, n)``: a view of ``n`` consecutive entries of the flat table starting at
``off``. Static slices make a new view. A one-element ``dynamic_slice`` or ``gather`` with a
TRACED integer index becomes a scalar node ``tab[off + clamp(idx, 0, n - 1)]``: the clamp is
XLA's dynamic_slice start-index clamp, so out-of-range indices behave exactly as in JAX.
jnp's negative-index wrap (``select_n(lt(i, 0), i, i + n)``) is in the jaxpr itself and is
translated like any other integer arithmetic.

Every node is hash-consed on ``(op, args, param, kind)`` (common-subexpression elimination)
and folded when all its arguments are constants. Folding and the C forms follow XLA's
semantics, measured on jax 0.10.1 CPU: max/min propagate NaN and order signed zeros
(max(-0, +0) = +0, min = -0); float-to-int conversion truncates toward zero, saturates at
the integer range and maps NaN to 0; integer_pow is the same binary-exponentiation
multiplication tree as ``lax._integer_pow``.

Closed-over array constants (``closed.consts``) are bound recursively, at every nesting
level (``jit`` sub-jaxprs carry their own). ``custom_jvp_call`` / ``custom_vjp_call`` are
inlined through their PRIMAL jaxpr (the custom derivative rule is not used by
``_scalar_ad``). Anything else raises ``UnsupportedRHS`` naming the primitive.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


class UnsupportedRHS(Exception):
    """A user ``f_jax`` uses a jaxpr primitive outside the translatable subset.

    Same name and fields as ``gradsolve.warp.jax_field.UnsupportedRHS`` (that module imports
    warp at import time, so it is not imported here): ``primitive_name`` and ``hint``.
    """

    def __init__(self, primitive_name, hint=""):
        self.primitive_name = primitive_name
        self.hint = hint
        msg = f"unsupported jaxpr primitive {primitive_name!r} in f_jax"
        if hint:
            msg += f": {hint}"
        super().__init__(msg)


# ---------------------------------------------------------------------------------------
# Node kinds and op sets
# ---------------------------------------------------------------------------------------
F, I32, I64, B = "f", "i32", "i64", "b"          # float64 (`real`), int32, int64, bool
_INT_KINDS = (I32, I64)
_INT_BITS = {I32: 32, I64: 64}

_COMMUTATIVE = {"add", "mul", "max", "min", "eq", "ne", "and", "or"}
_CMP = {"lt", "le", "gt", "ge", "eq", "ne"}
_FLOAT_UNARY = {"neg", "exp", "log", "sqrt", "rsqrt", "sin", "cos", "tan", "tanh", "abs", "sign",
                "floor", "ceil", "square", "expm1", "log1p", "logistic"}
_INT_UNARY = {"neg", "abs", "sign", "square", "not"}
_FLOAT_BINARY = {"add", "sub", "mul", "div", "max", "min", "pow"}
_INT_BINARY = {"add", "sub", "mul", "max", "min", "and", "or"}
_INPUT_OPS = {"t", "y", "p", "tdot", "ydot", "pdot"}   # read inline as operands, never lines


def _wrap_int(v, kind):
    """Two's-complement wrap of a Python int to ``kind`` (XLA integer arithmetic wraps)."""
    bits = _INT_BITS[kind]
    v = int(v) & ((1 << bits) - 1)
    return v - (1 << bits) if v >= (1 << (bits - 1)) else v


def _f2i(x, kind):
    """XLA float -> int conversion (measured): truncate toward 0, saturate, NaN -> 0."""
    if math.isnan(x):
        return 0
    bits = _INT_BITS[kind]
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if x >= float(hi):
        return hi
    if x <= float(lo):
        return lo
    return int(x)  # Python int() truncates toward zero


def _fmax(a, b):
    """lax.max on floats: NaN-propagating; max(-0, +0) = +0 (IEEE maximum)."""
    if a != a:
        return a
    if b != b:
        return b
    if a > b:
        return a
    if a < b:
        return b
    return a + b if a == 0.0 else a


def _fmin(a, b):
    """lax.min on floats: NaN-propagating; min(-0, +0) = -0 (IEEE minimum)."""
    if a != a:
        return a
    if b != b:
        return b
    if a < b:
        return a
    if a > b:
        return b
    return -((-a) + (-b)) if a == 0.0 else a


def _ipow_tree(x, n, mul):
    """``lax._integer_pow``'s multiplication tree for ``n >= 1`` (binary exponentiation).

    ``mul`` combines two operands; returns the accumulated product. Used for folding (floats
    or ints) and for C emission (operand strings), so both follow JAX's exact order.
    """
    acc = None
    while n > 0:
        if n & 1:
            acc = x if acc is None else mul(acc, x)
        n >>= 1
        if n > 0:
            x = mul(x, x)
    return acc


def _np_f(op, a):
    with np.errstate(all="ignore"):
        x = np.float64(a)
        if op == "neg":
            return float(-x)
        if op == "exp":
            return float(np.exp(x))
        if op == "log":
            return float(np.log(x))
        if op == "sqrt":
            return float(np.sqrt(x))
        if op == "rsqrt":
            return float(np.float64(1.0) / np.sqrt(x))
        if op == "sin":
            return float(np.sin(x))
        if op == "cos":
            return float(np.cos(x))
        if op == "tan":
            return float(np.tan(x))
        if op == "tanh":
            return float(np.tanh(x))
        if op == "abs":
            return float(np.abs(x))
        if op == "sign":
            return float(a) if (a == 0.0 or a != a) else (1.0 if a > 0 else -1.0)
        if op == "floor":
            return float(np.floor(x))
        if op == "ceil":
            return float(np.ceil(x))
        if op == "square":
            return float(x * x)
        if op == "expm1":
            return float(np.expm1(x))
        if op == "log1p":
            return float(np.log1p(x))
        if op == "logistic":   # jax 0.10.1 logistic_impl: div(1, add(1, exp(neg(x))))
            return float(np.float64(1.0) / (np.float64(1.0) + np.exp(-x)))
    raise AssertionError(op)


def _np_f2(op, a, b):
    with np.errstate(all="ignore"):
        x, y = np.float64(a), np.float64(b)
        if op == "add":
            return float(x + y)
        if op == "sub":
            return float(x - y)
        if op == "mul":
            return float(x * y)
        if op == "div":
            return float(x / y)
        if op == "pow":
            return float(np.power(x, y))
        if op == "max":
            return _fmax(float(a), float(b))
        if op == "min":
            return _fmin(float(a), float(b))
    raise AssertionError(op)


def _cmp(op, a, b):
    return {"lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b,
            "eq": a == b, "ne": a != b}[op]


def _float_key(v):
    """CSE key of a float constant: its bit pattern (keeps -0.0 apart from +0.0, NaN == NaN)."""
    return np.float64(v).tobytes()


# ---------------------------------------------------------------------------------------
# The program
# ---------------------------------------------------------------------------------------
class ScalarProgram:
    """A scalar SSA program for ``f(t, y, p[, tab]) -> dy``.

    Node ``n`` has ``ops[n]`` (op name), ``args[n]`` (tuple of earlier node ids),
    ``params[n]`` (a hashable non-node parameter: constant value, input index, integer_pow
    exponent, conversion target, else None) and ``kinds[n]`` (``'f'``, ``'i32'``, ``'i64'``,
    ``'b'``). Node ids are topologically ordered (arguments always precede a node).
    ``outputs`` holds the ``D`` node ids of ``dy``. ``_scalar_ad.jacobian`` appends its
    derivative nodes to this same program, so they share primal subexpressions.
    """

    def __init__(self, D, P, L=0):
        self.D, self.P, self.L = int(D), int(P), int(L)
        self.ops, self.args, self.params, self.kinds = [], [], [], []
        self._cse = {}
        self.outputs = None
        self.n_out = self.D     # number of outputs (D for a right-hand side)
        self.f_jax = None
        self.n_eqns = 0  # number of jaxpr equations walked (including nested), for reports
        # custom_jvp / custom_vjp calls inlined through their PRIMAL body (their custom rule is
        # not used): CustomCall records; tangent builds refuse them unless allow-listed
        self.custom_calls = []

    # -- node creation --------------------------------------------------------------------
    def __len__(self):
        return len(self.ops)

    def _new(self, op, args, param, kind):
        pkey = _float_key(param) if (op == "const" and kind == F) else param
        key = (op, args, pkey, kind)
        nid = self._cse.get(key)
        if nid is None:
            nid = len(self.ops)
            self.ops.append(op)
            self.args.append(args)
            self.params.append(param)
            self.kinds.append(kind)
            self._cse[key] = nid
        return nid

    def const(self, value, kind):
        if kind == F:
            value = float(value)
        elif kind in _INT_KINDS:
            value = _wrap_int(int(value), kind)
        elif kind == B:
            value = bool(value)
        else:
            raise AssertionError(kind)
        return self._new("const", (), value, kind)

    def input(self, name, index=None):
        return self._new(name, (), index, F)

    def tabdot(self, idx, k=0):
        """Tangent-table load for direction ``k`` at the SAME (already clamped) index node as
        the primal load: the index is not differentiated. Emitted through the ``TABDOT(i)``
        (or ``SDOT(i)`` for the sources) macro, so the template chooses the table layout."""
        if self.kinds[idx] not in _INT_KINDS:
            raise AssertionError("table index must be an integer node")
        return self._new("tabdot", (idx,), int(k), F)

    def tabload(self, idx):
        """Scalar load ``tab[idx]`` (``idx`` an integer node; offset and clamp already in it)."""
        if self.kinds[idx] not in _INT_KINDS:
            raise AssertionError("table index must be an integer node")
        return self._new("tab", (idx,), None, F)

    def is_const(self, nid):
        return self.ops[nid] == "const"

    def value(self, nid):
        return self.params[nid]

    def is_zero(self, nid):
        """True for a float constant equal to 0 (either sign): a structural zero."""
        return self.ops[nid] == "const" and self.kinds[nid] == F and self.params[nid] == 0.0

    # -- the one entry point for computed nodes: simplify, fold, hash-cons ----------------
    def apply(self, op, *args, param=None):
        kinds = [self.kinds[a] for a in args]
        kind = self._result_kind(op, kinds, param)

        # exact (IEEE-preserving) simplifications
        if op == "select_n":
            pred, cases = args[0], args[1:]
            if self.is_const(pred):
                w = self.value(pred)
                w = int(w) if kinds[0] == B else min(max(int(w), 0), len(cases) - 1)
                return cases[w]
            if all(c == cases[0] for c in cases):
                return cases[0]
        if op == "convert" and kinds[0] == param:
            return args[0]
        if op == "ipow":
            if param == 0:
                return self.const(1, kind)
            if param == 1:
                return args[0]
        if op == "neg" and self.ops[args[0]] == "neg":
            return self.args[args[0]][0]
        if op in ("mul", "div", "add", "sub", "and", "or") and len(args) == 2:
            s = self._simplify_binary(op, args[0], args[1], kind)
            if s is not None:
                return s

        if all(self.is_const(a) for a in args):
            return self.const(self._fold(op, [self.value(a) for a in args], kinds, param),
                              kind)
        if op in _COMMUTATIVE:
            args = tuple(sorted(args))
        return self._new(op, tuple(args), param, kind)

    def _simplify_binary(self, op, a, b, kind):
        ca = self.value(a) if self.is_const(a) else None
        cb = self.value(b) if self.is_const(b) else None

        def is_c(c, v):
            # numeric identity check; for floats also the sign of zero where it matters
            return c is not None and not isinstance(c, bool) and c == v

        if kind == F:
            if op == "mul":
                if is_c(ca, 1.0):
                    return b
                if is_c(cb, 1.0):
                    return a
            elif op == "div":
                if is_c(cb, 1.0):
                    return a
            elif op == "add":  # x + (-0.0) == x exactly (x + (+0.0) is not, for x = -0)
                if ca is not None and ca == 0.0 and math.copysign(1.0, ca) < 0:
                    return b
                if cb is not None and cb == 0.0 and math.copysign(1.0, cb) < 0:
                    return a
            elif op == "sub":  # x - (+0.0) == x exactly
                if cb is not None and cb == 0.0 and math.copysign(1.0, cb) > 0:
                    return a
        elif kind in _INT_KINDS:
            if op == "mul":
                if is_c(ca, 1):
                    return b
                if is_c(cb, 1):
                    return a
                if is_c(ca, 0) or is_c(cb, 0):
                    return self.const(0, kind)
            elif op == "add":
                if is_c(ca, 0):
                    return b
                if is_c(cb, 0):
                    return a
            elif op == "sub":
                if is_c(cb, 0):
                    return a
        elif kind == B:
            if op == "and":
                for c, other in ((ca, b), (cb, a)):
                    if c is True:
                        return other
                    if c is False:
                        return self.const(False, B)
            elif op == "or":
                for c, other in ((ca, b), (cb, a)):
                    if c is False:
                        return other
                    if c is True:
                        return self.const(True, B)
        return None

    @staticmethod
    def _result_kind(op, kinds, param):
        if op in _CMP:
            if kinds[0] != kinds[1]:
                raise UnsupportedRHS(op, f"mixed operand kinds {kinds}")
            return B
        if op == "convert":
            return param
        if op == "select_n":
            ck = kinds[1:]
            if any(k != ck[0] for k in ck):
                raise UnsupportedRHS("select_n", f"mixed case kinds {ck}")
            if kinds[0] not in (B,) + _INT_KINDS:
                raise UnsupportedRHS("select_n", "predicate must be bool or int")
            return ck[0]
        if op == "clamp":
            if not (kinds[0] == kinds[1] == kinds[2]):
                raise UnsupportedRHS("clamp", f"mixed operand kinds {kinds}")
            return kinds[1]
        if op == "ipow":
            if kinds[0] == B:
                raise UnsupportedRHS("integer_pow", "bool operand")
            return kinds[0]
        if op == "pow":
            if kinds[0] != F:
                raise UnsupportedRHS("pow", "integer base")
            return F
        k = kinds[0]
        if len(kinds) == 1:
            ok = (k == F and op in _FLOAT_UNARY) or (k in _INT_KINDS and op in _INT_UNARY) \
                or (k == B and op == "not")
            if not ok:
                raise UnsupportedRHS(op, f"not supported on {k} operands")
            return k
        if len(kinds) == 2:
            if kinds[0] != kinds[1]:
                raise UnsupportedRHS(op, f"mixed operand kinds {kinds}")
            ok = (k == F and op in _FLOAT_BINARY) or (k in _INT_KINDS and op in _INT_BINARY) \
                or (k == B and op in ("and", "or"))
            if not ok:
                raise UnsupportedRHS(op, f"not supported on {k} operands")
            return k
        raise UnsupportedRHS(op, f"arity {len(kinds)}")

    @staticmethod
    def _fold(op, vals, kinds, param):
        if op in _CMP:
            return _cmp(op, vals[0], vals[1])
        if op == "convert":
            src, x = kinds[0], vals[0]
            if param == F:
                return float(x)  # int or bool -> float exact here (|ints| < 2^53 in practice)
            if param in _INT_KINDS:
                if src == F:
                    return _f2i(x, param)
                return _wrap_int(int(x), param)
            if param == B:
                return x != 0
            raise AssertionError(param)
        if op == "select_n":
            w = vals[0]
            w = int(w) if kinds[0] == B else min(max(int(w), 0), len(vals) - 2)
            return vals[1 + w]
        k = kinds[-1] if op == "clamp" else kinds[0]
        if op == "clamp":
            lo, x, hi = vals
            if k == F:
                return _fmin(_fmax(float(x), float(lo)), float(hi))
            return min(max(x, lo), hi)
        if op == "ipow":
            n = int(param)
            mul = (lambda a, b: _np_f2("mul", a, b)) if k == F \
                else (lambda a, b: _wrap_int(a * b, k))
            acc = _ipow_tree(vals[0], abs(n), mul)
            if n < 0:
                if k != F:
                    raise UnsupportedRHS("integer_pow", "negative power of an integer")
                acc = _np_f2("div", 1.0, acc)
            return acc
        if k == F:
            if len(vals) == 1:
                return _np_f(op, vals[0])
            return _np_f2(op, vals[0], vals[1])
        if k == B:
            if op == "not":
                return not vals[0]
            if op == "and":
                return vals[0] and vals[1]
            if op == "or":
                return vals[0] or vals[1]
        # integers
        if len(vals) == 1:
            x = vals[0]
            r = {"neg": lambda: -x, "abs": lambda: abs(x), "square": lambda: x * x,
                 "sign": lambda: (x > 0) - (x < 0), "not": lambda: ~x}[op]()
            return _wrap_int(r, k)
        a, b = vals
        r = {"add": a + b, "sub": a - b, "mul": a * b, "max": max(a, b), "min": min(a, b),
             "and": a & b, "or": a | b}[op]
        return _wrap_int(r, k)

    # -- analysis ------------------------------------------------------------------------
    def needed(self, roots):
        """Sorted ids of every node reachable from ``roots`` (dead-code elimination)."""
        seen = set()
        stack = list(roots)
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            stack.extend(self.args[n])
        return sorted(seen)

    def uses(self, roots):
        """Which inputs (t, y, p, tab and the tangents ydot, pdot, tabdot) the nodes reachable
        from ``roots`` read."""
        ops = {self.ops[n] for n in self.needed(roots)}
        return {nm: nm in ops for nm in ("t", "y", "p", "tab", "tdot", "ydot", "pdot", "tabdot")}

    @property
    def uses_tab(self):
        return self.uses(self.outputs)["tab"]


# ---------------------------------------------------------------------------------------
# Jaxpr walker
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TableRef:
    """View of ``n`` consecutive entries of the flat runtime table, starting at ``off``."""
    off: int
    n: int

    @property
    def shape(self):
        return (self.n,)


_MATERIALIZE_MAX = 256  # a table view this small may be turned into explicit scalar loads


def _kind_of_dtype(dt):
    dt = np.dtype(dt)
    if dt == np.float64:
        return F
    if dt == np.int32:
        return I32
    if dt == np.int64:
        return I64
    if dt == np.bool_:
        return B
    raise UnsupportedRHS(f"dtype {dt}", "only float64, int32, int64 and bool values are "
                         "supported (enable jax_enable_x64)")


def _const_array(prog, value, dtype=None):
    """A numpy constant (any shape) as an object array of constant node ids."""
    arr = np.asarray(value)
    kind = _kind_of_dtype(dtype if dtype is not None else arr.dtype)
    out = np.empty(arr.shape, dtype=object)
    for idx in np.ndindex(arr.shape):
        out[idx] = prog.const(arr[idx].item(), kind)
    return out


def _materialize(prog, v):
    """Object id array for a value; a small TableRef becomes constant-index loads."""
    if isinstance(v, TableRef):
        if v.n > _MATERIALIZE_MAX:
            raise UnsupportedRHS(
                "table", f"a {v.n}-element table slice is used as an array; only static "
                "slices and one-element traced-index loads of `tab` are supported")
        out = np.empty((v.n,), dtype=object)
        for q in range(v.n):
            out[q] = prog.tabload(prog.const(v.off + q, I32))
        return out
    return v


def _elementwise(prog, op, vals, param=None):
    arrs = [_materialize(prog, v) for v in vals]
    shape = np.broadcast_shapes(*[a.shape for a in arrs])
    arrs = [np.broadcast_to(a, shape) for a in arrs]
    out = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        out[idx] = prog.apply(op, *[a[idx] for a in arrs], param=param)
    return out


def _is_literal(atom):
    return type(atom).__name__ == "Literal"


def _is_dropvar(v):
    return type(v).__name__ == "DropVar"


def _read(prog, env, atom):
    if _is_literal(atom):
        return _const_array(prog, atom.val, atom.aval.dtype)
    return env[atom]


def _walk(prog, jaxpr, consts, invals):
    """Walk ``jaxpr`` with constvars bound to ``consts`` and invars to ``invals``."""
    env = {}
    for var, c in zip(jaxpr.constvars, consts):
        env[var] = _const_array(prog, c, var.aval.dtype)
    if len(jaxpr.invars) != len(invals):
        raise AssertionError("arity mismatch while inlining a sub-jaxpr")
    for var, v in zip(jaxpr.invars, invals):
        env[var] = v
    for eqn in jaxpr.eqns:
        prog.n_eqns += 1
        ins = [_read(prog, env, a) for a in eqn.invars]
        name = eqn.primitive.name
        h = _HANDLERS.get(name)
        if h is None:
            raise UnsupportedRHS(name, "not in the scalar-kernel primitive subset")
        prog._source_info = getattr(eqn, "source_info", None)   # for CustomCall.where
        outs = h(prog, ins, eqn.params)
        if len(outs) != len(eqn.outvars):
            raise AssertionError(f"{name}: {len(outs)} outputs for {len(eqn.outvars)} vars")
        for var, o in zip(eqn.outvars, outs):
            if not _is_dropvar(var):
                env[var] = o
    return [_read(prog, env, a) for a in jaxpr.outvars]


# -- elementwise handlers ----------------------------------------------------------------
def _h_elementwise(op):
    def h(prog, ins, p):
        return [_elementwise(prog, op, ins)]
    return h


def _h_integer_pow(prog, ins, p):
    return [_elementwise(prog, "ipow", ins, param=int(p["y"]))]


def _h_convert(prog, ins, p):
    x = ins[0]
    kind = _kind_of_dtype(p["new_dtype"])
    if isinstance(x, TableRef) and kind == F:
        return [x]
    return [_elementwise(prog, "convert", [x], param=kind)]


def _h_identity(prog, ins, p):
    return [ins[0]]


# -- reshaping handlers (no nodes emitted) -----------------------------------------------
def _h_iota(prog, ins, p):
    shape = tuple(p["shape"])
    grid = np.indices(shape)[p["dimension"]] if shape else np.zeros(())
    return [_const_array(prog, grid, p["dtype"])]


def _h_squeeze(prog, ins, p):
    x = ins[0]
    if isinstance(x, TableRef) and x.n == 1:
        return [np.array(prog.tabload(prog.const(x.off, I32)), dtype=object)]
    return [np.squeeze(_materialize(prog, x), axis=tuple(p["dimensions"]))]


def _h_expand_dims(prog, ins, p):
    return [np.expand_dims(_materialize(prog, ins[0]), tuple(p["dimensions"]))]


def _h_reshape(prog, ins, p):
    if p.get("dimensions") is not None:
        raise UnsupportedRHS("reshape", "reshape with a dimensions permutation")
    x = ins[0]
    new = tuple(p["new_sizes"])
    if isinstance(x, TableRef) and new == (x.n,):
        return [x]
    return [_materialize(prog, x).reshape(new)]


def _h_broadcast_in_dim(prog, ins, p):
    arr = _materialize(prog, ins[0])
    out_shape = tuple(p["shape"])
    inter = [1] * len(out_shape)
    for i, d in enumerate(p["broadcast_dimensions"]):
        inter[d] = arr.shape[i]
    return [np.broadcast_to(arr.reshape(inter), out_shape).copy()]


def _h_transpose(prog, ins, p):
    return [np.transpose(_materialize(prog, ins[0]), tuple(p["permutation"]))]


def _h_rev(prog, ins, p):
    return [np.flip(_materialize(prog, ins[0]), axis=tuple(p["dimensions"]))]


def _h_slice(prog, ins, p):
    x = ins[0]
    starts, limits = tuple(p["start_indices"]), tuple(p["limit_indices"])
    strides = tuple(p["strides"]) if p.get("strides") else (1,) * len(starts)
    if isinstance(x, TableRef) and strides == (1,):
        return [TableRef(x.off + starts[0], limits[0] - starts[0])]
    arr = _materialize(prog, x)
    idx = tuple(slice(s, lim, st) for s, lim, st in zip(starts, limits, strides))
    return [arr[idx]]


def _h_concatenate(prog, ins, p):
    return [np.concatenate([_materialize(prog, v) for v in ins], axis=p["dimension"])]


def _h_stack(prog, ins, p):
    return [np.stack([_materialize(prog, v) for v in ins], axis=p["axis"])]


def _h_split(prog, ins, p):
    arr = _materialize(prog, ins[0])
    cuts = np.cumsum([int(s) for s in p["sizes"]])[:-1]
    return list(np.split(arr, cuts, axis=p["axis"]))


def _clamped_table_index(prog, tref, idx):
    """Node for ``tref.off + clamp(idx, 0, tref.n - 1)`` (XLA's start-index clamp)."""
    kind = prog.kinds[idx]
    if kind not in _INT_KINDS:
        raise UnsupportedRHS("dynamic_slice", "non-integer table index")
    i = prog.apply("max", idx, prog.const(0, kind))
    i = prog.apply("min", i, prog.const(tref.n - 1, kind))
    if tref.off:
        i = prog.apply("add", i, prog.const(tref.off, kind))
    return i


def _h_dynamic_slice(prog, ins, p):
    x, starts = ins[0], [s.item() for s in ins[1:]]
    sizes = tuple(int(s) for s in p["slice_sizes"])
    if isinstance(x, TableRef):
        s, size = starts[0], sizes[0]
        if prog.is_const(s):
            v = min(max(int(prog.value(s)), 0), x.n - size)
            return [TableRef(x.off + v, size)]
        if size != 1:
            raise UnsupportedRHS("dynamic_slice", "traced-index table slice of size > 1")
        return [np.array([prog.tabload(_clamped_table_index(prog, x, s))], dtype=object)]
    arr = _materialize(prog, x)
    if not all(prog.is_const(s) for s in starts):
        raise UnsupportedRHS("dynamic_slice", "traced start index into a non-table array")
    idx = []
    for d, (s, size) in enumerate(zip(starts, sizes)):
        v = min(max(int(prog.value(s)), 0), arr.shape[d] - size)
        idx.append(slice(v, v + size))
    return [arr[tuple(idx)]]


def _h_gather(prog, ins, p):
    """XLA gather with constant start indices (any operand), or a one-element gather of a
    1-D table with traced indices. Modes CLIP / PROMISE_IN_BOUNDS clamp the start (as XLA
    does); FILL_OR_DROP returns the fill value for an out-of-range constant start."""
    x, ind = ins
    dn = p["dimension_numbers"]
    if tuple(dn.operand_batching_dims) or tuple(dn.start_indices_batching_dims):
        raise UnsupportedRHS("gather", "batching dims")
    ind = _materialize(prog, ind)
    sizes = tuple(int(s) for s in p["slice_sizes"])
    collapsed = tuple(dn.collapsed_slice_dims)
    offset_dims = tuple(dn.offset_dims)
    smap = tuple(dn.start_index_map)
    fill_mode = "FILL_OR_DROP" in str(p["mode"])
    op_shape = x.shape
    rank = len(op_shape)
    kept = [d for d in range(rank) if d not in collapsed]
    kept_sizes = [sizes[d] for d in kept]
    batch_shape = ind.shape[:-1]
    out_rank = len(batch_shape) + len(offset_dims)
    out_shape, bi = [], iter(batch_shape)
    for pos in range(out_rank):
        out_shape.append(kept_sizes[offset_dims.index(pos)] if pos in offset_dims else next(bi))
    out = np.empty(tuple(out_shape), dtype=object)
    xarr = None if isinstance(x, TableRef) else x

    def elem(opi):
        if xarr is not None:
            return xarr[tuple(opi)]
        return prog.tabload(prog.const(x.off + opi[0], I32))

    def out_index(b, o):
        b, o = list(b), list(o)
        return tuple(o.pop(0) if pos in offset_dims else b.pop(0) for pos in range(out_rank))

    for b in np.ndindex(batch_shape):
        starts = [ind[b + (k,)] for k in range(ind.shape[-1])]
        if all(prog.is_const(s) for s in starts):
            full, oob = [0] * rank, False
            for k, d in enumerate(smap):
                v, hi = int(prog.value(starts[k])), op_shape[d] - sizes[d]
                oob = oob or (fill_mode and (v < 0 or v > hi))
                full[d] = min(max(v, 0), hi)
            if oob:
                fv = p.get("fill_value")
                if fv is None and prog.kinds[elem([0] * rank)] != F:
                    raise UnsupportedRHS("gather", "FILL_OR_DROP on integers without a fill")
                fnode = prog.const(float("nan") if fv is None else fv, F)
            for o in np.ndindex(tuple(kept_sizes)):
                opi = list(full)
                for j, d in enumerate(kept):
                    opi[d] += o[j]
                out[out_index(b, o)] = fnode if oob else elem(opi)
        else:
            ok = (isinstance(x, TableRef) and sizes == (1,) and collapsed == (0,)
                  and smap == (0,) and not offset_dims and not fill_mode)
            if not ok:
                raise UnsupportedRHS("gather", "traced indices are supported only for "
                                     "one-element loads from the table argument")
            out[b] = prog.tabload(_clamped_table_index(prog, x, starts[0]))
    return [out]


# -- call primitives: inline the sub-jaxpr, binding its own closed-over constants --------
@dataclass(frozen=True)
class CustomCall:
    """A custom_jvp / custom_vjp call inlined through its primal body. ``key`` is a hash of
    the body's jaxpr text (stable for a given function and shapes), the allow-list key of
    ``_scalar_ad``; ``where`` the user's call site when JAX records it."""
    primitive: str
    key: str
    where: str


def _custom_call_record(prog, name, p):
    import hashlib
    body = p.get("call_jaxpr") or p.get("fun_jaxpr")
    key = hashlib.sha1(str(getattr(body, "jaxpr", body)).encode()).hexdigest()[:16]
    where = ""
    try:
        from jax._src import source_info_util
        where = source_info_util.summarize(prog._source_info)
    except Exception:  # pragma: no cover  (private API; the record works without it)
        pass
    return CustomCall(name, key, where)


def _h_custom(name):
    def h(prog, ins, p):
        prog.custom_calls.append(_custom_call_record(prog, name, p))
        return _h_call(prog, ins, p)
    return h


# -- call primitives: inline the sub-jaxpr, binding its own closed-over constants --------
def _h_call(prog, ins, p):
    sub = None
    for key in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
        if key in p and p[key] is not None:
            sub = p[key]
            break
    if sub is None:
        raise UnsupportedRHS("call", "call primitive without an inlinable jaxpr")
    if hasattr(sub, "consts") and hasattr(sub, "jaxpr"):     # ClosedJaxpr
        return _walk(prog, sub.jaxpr, sub.consts, ins)
    return _walk(prog, sub, [], ins)                         # open Jaxpr (no consts)


# -- massive-neutrino RHS primitives: dot_general, scatter, logistic, tile --
def _h_dot_general(prog, ins, p):
    """lax.dot_general without batch dimensions, float64 operands: each output element is the
    contraction written as a left-to-right chain ((a0 b0 + a1 b1) + a2 b2) + ..., over the
    contracting index tuples in row-major order. XLA may sum in another order, so the result
    can differ from XLA's in the last bits (not bitwise XLA)."""
    lhs, rhs = (_materialize(prog, v) for v in ins)
    (lc, rc), (lb, rb) = p["dimension_numbers"]
    if tuple(lb) or tuple(rb):
        raise UnsupportedRHS("dot_general", "batch dimensions")
    pet = p.get("preferred_element_type")
    if pet is not None and np.dtype(pet) != np.float64:
        raise UnsupportedRHS("dot_general", f"preferred_element_type {pet}")
    lc, rc = tuple(int(d) for d in lc), tuple(int(d) for d in rc)
    lf = [d for d in range(lhs.ndim) if d not in lc]
    rf = [d for d in range(rhs.ndim) if d not in rc]
    cshape = tuple(lhs.shape[d] for d in lc)
    if cshape != tuple(rhs.shape[d] for d in rc):
        raise UnsupportedRHS("dot_general", "contracting dimension sizes differ")
    out_shape = tuple(lhs.shape[d] for d in lf) + tuple(rhs.shape[d] for d in rf)
    out = np.empty(out_shape, dtype=object)
    for oi in np.ndindex(out_shape):
        li, ri = oi[:len(lf)], oi[len(lf):]
        acc = None
        for ci in np.ndindex(cshape):
            lidx, ridx = [0] * lhs.ndim, [0] * rhs.ndim
            for d, v in zip(lf, li):
                lidx[d] = v
            for d, v in zip(lc, ci):
                lidx[d] = v
            for d, v in zip(rf, ri):
                ridx[d] = v
            for d, v in zip(rc, ci):
                ridx[d] = v
            a, b = lhs[tuple(lidx)], rhs[tuple(ridx)]
            if prog.kinds[a] != F or prog.kinds[b] != F:
                raise UnsupportedRHS("dot_general", "non-float operands")
            term = prog.apply("mul", a, b)
            acc = term if acc is None else prog.apply("add", acc, term)
        out[oi] = acc if acc is not None else prog.const(0.0, F)
    return [out]


def _h_scatter(prog, ins, p):
    """lax.scatter (the .at[].set form) with indices that fold to constants. Updates are applied
    window by window in row-major order of the update scatter dimensions. Which of two updates
    of one position XLA keeps is implementation-defined, so a position written twice with
    different update nodes is refused (the same node twice is harmless). Mode FILL_OR_DROP
    skips a window that does not fit the operand (XLA's rule), CLIP clamps its start;
    PROMISE_IN_BOUNDS refuses an out-of-range window. A traced (non-constant) index is
    refused."""
    operand, indices, updates = ins
    dn = p["dimension_numbers"]
    if tuple(getattr(dn, "operand_batching_dims", ())) or tuple(getattr(dn, "scatter_indices_batching_dims", ())):
        raise UnsupportedRHS("scatter", "batching dims")
    if p.get("update_jaxpr") is not None and getattr(p["update_jaxpr"], "eqns", None):
        raise UnsupportedRHS("scatter", "a combiner other than replacement")
    arr = _materialize(prog, operand).copy()
    ind = _materialize(prog, indices)
    upd = _materialize(prog, updates)
    uwd = tuple(int(d) for d in dn.update_window_dims)
    iwd = tuple(int(d) for d in dn.inserted_window_dims)
    sd2od = tuple(int(d) for d in dn.scatter_dims_to_operand_dims)
    mode = str(p.get("mode"))
    usd = [d for d in range(upd.ndim) if d not in uwd]             # update scatter dims
    wod = [d for d in range(arr.ndim) if d not in iwd]              # operand window dims
    wsize = [1] * arr.ndim
    for j, d in enumerate(wod):
        wsize[d] = upd.shape[uwd[j]]
    for node in ind.reshape(-1):
        if not prog.is_const(node) or prog.kinds[node] not in _INT_KINDS:
            raise UnsupportedRHS("scatter", "traced or non-integer scatter index")
    batch_shape = tuple(upd.shape[d] for d in usd)
    if ind.shape != batch_shape + (len(sd2od),):
        raise UnsupportedRHS("scatter", f"indices shape {ind.shape} for update batch {batch_shape}")
    written = {}
    for b in np.ndindex(batch_shape):
        start = [0] * arr.ndim
        vec = ind[b + (slice(None),)]          # JAX: the last dimension of indices is the index vector
        for k, d in enumerate(sd2od):
            start[d] = int(prog.value(vec[k]))
        oob = any(start[d] < 0 or start[d] > arr.shape[d] - wsize[d] for d in range(arr.ndim))
        if oob:
            if "FILL_OR_DROP" in mode:
                continue
            if "CLIP" in mode:
                start = [min(max(start[d], 0), arr.shape[d] - wsize[d]) for d in range(arr.ndim)]
            else:
                raise UnsupportedRHS("scatter", f"out-of-range window start {start} ({mode})")
        for w in np.ndindex(tuple(upd.shape[d] for d in uwd)):
            ui = [0] * upd.ndim
            for d, v in zip(usd, b):
                ui[d] = v
            for d, v in zip(uwd, w):
                ui[d] = v
            oi = list(start)
            for j, d in enumerate(wod):
                oi[d] += w[j]
            val = upd[tuple(ui)]
            if prog.kinds[val] != prog.kinds[arr[tuple(oi)]]:
                raise UnsupportedRHS("scatter", "update kind differs from the operand's")
            if written.get(tuple(oi), val) != val:
                raise UnsupportedRHS("scatter", f"duplicate index {tuple(oi)} with different updates "
                                     "(which one XLA keeps is implementation-defined)")
            written[tuple(oi)] = val
            arr[tuple(oi)] = val
    return [arr]


def _h_logistic(prog, ins, p):
    """lax.logistic as one node, so that the derivative uses JAX's rule s (1 - s) (an
    expansion into exp and div would give inf / inf where exp(-x) overflows)."""
    acc = p.get("accuracy")
    highest = acc is not None and "HIGHEST" in str(acc)
    return [_elementwise(prog, "logistic", ins, param=True if highest else None)]


def _h_tile(prog, ins, p):
    """lax.tile (jnp.tile): data movement only."""
    reps = tuple(int(r) for r in p["reps"])
    arr = _materialize(prog, ins[0])
    if len(reps) != arr.ndim:
        raise UnsupportedRHS("tile", f"reps {reps} for a rank-{arr.ndim} operand")
    return [np.tile(arr, reps)]


_HANDLERS = {
    "integer_pow": _h_integer_pow,
    "convert_element_type": _h_convert,
    "copy": _h_identity,
    "copy_p": _h_identity,
    "iota": _h_iota,
    "squeeze": _h_squeeze,
    "expand_dims": _h_expand_dims,
    "reshape": _h_reshape,
    "broadcast_in_dim": _h_broadcast_in_dim,
    "transpose": _h_transpose,
    "rev": _h_rev,
    "slice": _h_slice,
    "concatenate": _h_concatenate,
    "stack": _h_stack,
    "split": _h_split,
    "dynamic_slice": _h_dynamic_slice,
    "gather": _h_gather,
}
for _name in ("pjit", "jit", "closed_call", "core_call", "remat", "checkpoint"):
    _HANDLERS[_name] = _h_call
for _name in ("custom_jvp_call", "custom_vjp_call", "custom_vjp_call_jaxpr"):
    _HANDLERS[_name] = _h_custom(_name)
for _op in ("add", "sub", "mul", "div", "max", "min", "pow", "lt", "le", "gt", "ge", "eq",
            "ne", "and", "or", "not", "neg", "exp", "log", "sqrt", "rsqrt", "sin", "cos",
            "tan", "tanh", "abs", "sign", "floor", "ceil", "square", "expm1", "log1p",
            "select_n", "clamp"):
    _HANDLERS[_op] = _h_elementwise(_op)
_HANDLERS["add_any"] = _h_elementwise("add")
_HANDLERS.update(dot_general=_h_dot_general, scatter=_h_scatter, logistic=_h_logistic, tile=_h_tile)


def trace_rhs(f_jax, D, P, L=0, *, n_out=None):
    """Trace ``f_jax(t, y, p)`` (or ``f_jax(t, y, p, tab)`` when ``L > 0``) to a
    :class:`ScalarProgram` with ``n_out`` float outputs (default ``D``: a right-hand side).

    Shapes: ``t: ()``, ``y: (D,)``, ``p: (P,)``, ``tab: (L,)``, all float64. ``n_out`` other
    than ``D`` traces any other per-point function of the same arguments (e.g. the
    line-of-sight sources, see :func:`emit_sources_c`). Raises :class:`UnsupportedRHS` for
    any primitive outside the subset.
    """
    if not jax.config.jax_enable_x64:
        raise RuntimeError("trace_rhs needs float64: enable jax_enable_x64 "
                           "(importing gradsolve does this)")
    D, P, L = int(D), int(P), int(L)
    n_out = D if n_out is None else int(n_out)
    sds = jax.ShapeDtypeStruct
    specs = [sds((), jnp.float64), sds((D,), jnp.float64), sds((P,), jnp.float64)]
    if L > 0:
        specs.append(sds((L,), jnp.float64))
    closed = jax.make_jaxpr(f_jax)(*specs)

    prog = ScalarProgram(D, P, L)
    prog.f_jax = f_jax
    t = np.array(prog.input("t"), dtype=object)
    y = np.empty((D,), dtype=object)
    for i in range(D):
        y[i] = prog.input("y", i)
    p = np.empty((P,), dtype=object)
    for j in range(P):
        p[j] = prog.input("p", j)
    invals = [t, y, p] + ([TableRef(0, L)] if L > 0 else [])
    outs = _walk(prog, closed.jaxpr, closed.consts, invals)
    if len(outs) != 1:
        raise UnsupportedRHS("output", f"f_jax returns {len(outs)} arrays, expected one")
    out = _materialize(prog, outs[0]).reshape(-1)
    if out.shape[0] != n_out:
        raise UnsupportedRHS("output", f"f_jax returns {out.shape[0]} components, "
                             f"expected {n_out}")
    prog.n_out = n_out
    prog.outputs = [o if prog.kinds[o] == F else prog.apply("convert", o, param=F)
                    for o in out]
    return prog


# ---------------------------------------------------------------------------------------
# C emission
# ---------------------------------------------------------------------------------------
_CTYPE = {F: "real", I32: "int", I64: "long long", B: "bool"}
_PREFIX = {F: "_v", I32: "_i", I64: "_i", B: "_b"}

def _c_float_literal(v):
    if v != v:
        return "(real)(NAN)"
    if v == math.inf:
        return "(real)(INFINITY)"
    if v == -math.inf:
        return "(real)(-INFINITY)"
    return f"(real)({float(v)!r})"  # repr: shortest exact round trip


def _c_literal(v, kind):
    if kind == F:
        return _c_float_literal(v)
    if kind == B:
        return "true" if v else "false"
    if kind == I32:
        return "(-2147483647 - 1)" if v == -(1 << 31) else f"{int(v)}"
    if kind == I64:
        return "(-9223372036854775807LL - 1LL)" if v == -(1 << 63) else f"{int(v)}LL"
    raise AssertionError(kind)


def _operand(prog, n):
    op = prog.ops[n]
    if op == "const":
        return _c_literal(prog.params[n], prog.kinds[n])
    if op == "t":
        return "t"
    if op == "tdot":
        if prog.params[n][0] != 0:
            raise NotImplementedError("one tangent direction per function")
        return "tdot"
    if op in ("y", "p"):
        return f"{op}[{prog.params[n]}]"
    if op in ("ydot", "pdot"):
        k, i = prog.params[n]
        if k != 0:
            raise NotImplementedError("C emission of more than one tangent direction per "
                                      "function (the fused layout) is not built")
        return f"{op}[{i}]"
    return f"{_PREFIX[prog.kinds[n]]}{n}"


def _c_fmax(a, b):
    return (f"(({a} != {a}) ? {a} : (({b} != {b}) ? {b} : (({a} > {b}) ? {a} : "
            f"(({a} < {b}) ? {b} : (({a} == (real)0) ? ({a} + {b}) : {a})))))")


def _c_fmin(a, b):
    return (f"(({a} != {a}) ? {a} : (({b} != {b}) ? {b} : (({a} < {b}) ? {a} : "
            f"(({a} > {b}) ? {b} : (({a} == (real)0) ? (-((-{a}) + (-{b}))) : {a})))))")


def _c_f2i(a, kind):
    if kind == I32:
        return (f"(({a} != {a}) ? 0 : (({a} >= 2147483647.0) ? 2147483647 : "
                f"(({a} <= -2147483648.0) ? (-2147483647 - 1) : (int)({a}))))")
    return (f"(({a} != {a}) ? 0LL : (({a} >= 9223372036854775807.0) ? 9223372036854775807LL : "
            f"(({a} <= -9223372036854775808.0) ? (-9223372036854775807LL - 1LL) : "
            f"(long long)({a}))))")


_C_FUNC1 = {"exp": "exp", "log": "log", "sqrt": "sqrt", "sin": "sin", "cos": "cos",
            "tan": "tan", "tanh": "tanh", "floor": "floor", "ceil": "ceil", "expm1": "expm1",
            "log1p": "log1p", "abs": "fabs"}
_C_INFIX = {"add": "+", "sub": "-", "mul": "*", "div": "/", "lt": "<", "le": "<=",
            "gt": ">", "ge": ">=", "eq": "==", "ne": "!="}


def _node_lines(prog, n, tab_name="tab", tabdot_macro="TABDOT"):
    """C lines defining node ``n`` (one, or a few for integer_pow and clamp temporaries)."""
    op, kind = prog.ops[n], prog.kinds[n]
    a = [_operand(prog, x) for x in prog.args[n]]
    name = _operand(prog, n)
    ct = _CTYPE[kind]
    pre = []

    if op == "tab":
        e = f"{tab_name}[{a[0]}]"
    elif op == "tabdot":
        if prog.params[n] != 0:
            raise NotImplementedError("one tangent direction per function")
        e = f"{tabdot_macro}({a[0]})"
    elif op in _C_INFIX:
        e = f"({a[0]} {_C_INFIX[op]} {a[1]})"
    elif op in ("and", "or"):
        sym = {"and": "&&", "or": "||"}[op] if kind == B else {"and": "&", "or": "|"}[op]
        e = f"({a[0]} {sym} {a[1]})"
    elif op == "not":
        e = f"(!{a[0]})" if kind == B else f"(~{a[0]})"
    elif op == "max":
        e = _c_fmax(a[0], a[1]) if kind == F else f"(({a[0]} > {a[1]}) ? {a[0]} : {a[1]})"
    elif op == "min":
        e = _c_fmin(a[0], a[1]) if kind == F else f"(({a[0]} < {a[1]}) ? {a[0]} : {a[1]})"
    elif op == "clamp":  # clamp(lo, x, hi) = min(max(x, lo), hi)
        lo, x, hi = a
        tmp = f"{name}_m"
        if kind == F:
            pre.append(f"const real {tmp} = {_c_fmax(x, lo)};")
            e = _c_fmin(tmp, hi)
        else:
            pre.append(f"const {ct} {tmp} = (({x} > {lo}) ? {x} : {lo});")
            e = f"(({tmp} < {hi}) ? {tmp} : {hi})"
    elif op == "pow":
        e = f"pow({a[0]}, {a[1]})"
    elif op == "neg":
        e = f"(-{a[0]})"
    elif op == "logistic":   # jax 0.10.1 lowers logistic as div(1, add(1, exp(neg(x))))
        e = f"((real)1 / ((real)1 + exp(-{a[0]})))"
    elif op == "rsqrt":
        e = f"((real)1 / sqrt({a[0]}))"
    elif op == "square":
        e = f"({a[0]} * {a[0]})"
    elif op == "sign":
        if kind == F:
            e = f"(({a[0]} > (real)0) ? (real)1 : (({a[0]} < (real)0) ? (real)(-1) : {a[0]}))"
        else:
            e = f"(({a[0]} > 0) - ({a[0]} < 0))"
    elif op == "abs" and kind != F:
        e = f"(({a[0]} < 0) ? (-{a[0]}) : {a[0]})"
    elif op in _C_FUNC1:
        e = f"{_C_FUNC1[op]}({a[0]})"
    elif op == "ipow":
        k = int(prog.params[n])
        temps = []

        def mul(u, v):
            s = f"{name}_s{len(temps)}"
            temps.append(f"const {ct} {s} = ({u} * {v});")
            return s
        # one temporary per product, in lax._integer_pow's order (|k| >= 2 here: k = 0
        # and k = 1 are folded away by ScalarProgram.apply)
        acc = _ipow_tree(a[0], abs(k), mul)
        pre.extend(temps)
        e = acc if k > 0 else f"((real)1 / {acc})"
    elif op == "select_n":
        pred, cases = a[0], a[1:]
        if prog.kinds[prog.args[n][0]] == B:
            e = f"({pred} ? {cases[1]} : {cases[0]})"
        else:
            e = cases[-1]
            for w in range(len(cases) - 2, -1, -1):
                cond = f"({pred} <= 0)" if w == 0 else f"({pred} == {w})"
                e = f"({cond} ? {cases[w]} : {e})"
    elif op == "convert":
        src = prog.kinds[prog.args[n][0]]
        if kind == F:
            e = f"({a[0]} ? (real)1 : (real)0)" if src == B else f"(real)({a[0]})"
        elif kind in _INT_KINDS:
            if src == F:
                e = _c_f2i(a[0], kind)
            elif src == B:
                e = f"({a[0]} ? 1 : 0)"
            else:
                e = f"({ct})({a[0]})"
        else:  # to bool
            e = f"({a[0]} != (real)0)" if src == F else f"({a[0]} != 0)"
    else:
        raise AssertionError(f"no C form for op {op!r}")
    return pre + [f"const {ct} {name} = {e};"]


def emit_c(prog, fname, inputs, outputs, *, tab_name="tab", tabdot_macro="TABDOT"):
    """Emit ``HD inline void fname(<inputs>, <outputs>)``.

    ``inputs`` lists the input parameter names in signature order, from ``t`` and ``tdot``
    (``real``), ``y``, ``ydot``, ``p``, ``pdot``, ``tab``, ``tabdot`` (``const real* REST``); the table and
    its tangent are named ``tab_name`` and ``tab_name + "dot"`` in C. ``outputs`` is a list of
    ``(name, assignments)``, each assignment ``(index, node_id)`` becoming
    ``name[index] = node;``. Only the nodes those outputs need are emitted (dead-code
    elimination per function); unread inputs get ``(void)``. Returns ``(source, n_lines)``,
    ``n_lines`` counting the emitted node definitions.
    """
    cname = {"tab": tab_name, "tabdot": tab_name + "dot"}
    roots = [nid for _, asg in outputs for _, nid in asg]
    needed = [n for n in prog.needed(roots)
              if prog.ops[n] not in _INPUT_OPS and prog.ops[n] != "const"]
    used = prog.uses(roots)
    sig = [("real " if nm in ("t", "tdot") else "const real* REST ") + cname.get(nm, nm)
           for nm in inputs]
    sig += [f"real* REST {name}" for name, _ in outputs]
    body = []
    unused = [cname.get(nm, nm) for nm in inputs if not used[nm]]
    if unused:
        body.append(" ".join(f"(void){nm};" for nm in unused))
    for n in needed:
        body.extend(_node_lines(prog, n, tab_name, tabdot_macro))
    for name, asg in outputs:
        for idx, nid in asg:
            body.append(f"{name}[{idx}] = {_operand(prog, nid)};")
    src = (f"HD inline void {fname}({', '.join(sig)})\n{{\n"
           + "".join(f"    {ln}\n" for ln in body) + "}\n")
    return src, len(needed)


def emit_function(prog, fname, out_name, assignments, tab_name="tab"):
    """Emit ``HD inline void fname(t, y, p, <tab_name>, out_name)`` (the contract signature of
    field, jac_slots, dfdt and sources); see :func:`emit_c`."""
    return emit_c(prog, fname, ("t", "y", "p", "tab"), [(out_name, assignments)],
                  tab_name=tab_name)


def emit_field_c(prog):
    """``HD inline void field(real t, const real* REST y, const real* REST p,
    const real* REST tab, real* REST dy)`` writing every ``dy[i]``."""
    src, n = emit_function(prog, "field", "dy", list(enumerate(prog.outputs)))
    prog.n_field_nodes = n
    return src


def emit_sources_c(prog, fname="sources", out_name="out", tab_name="s", define="NSRC"):
    """``#define NSRC <n_out>`` and ``HD inline void sources(real t, const real* REST y,
    const real* REST p, const real* REST s, real* REST out)`` writing ``out[0..NSRC-1]``.

    ``prog`` comes from ``trace_rhs(f, D, P, L=len(s), n_out=NSRC)``: the 4th argument
    (one row of per-save-time values) uses the table mechanism, read by static index.
    """
    src, n = emit_function(prog, fname, out_name, list(enumerate(prog.outputs)),
                           tab_name=tab_name)
    prog.n_sources_nodes = n
    return f"#define {define} {len(prog.outputs)}\n" + src


def emit_tables_meta(prog):
    """Table facts the template needs: ``NTAB`` (= L, 0 without tables) and whether the
    field reads ``tab`` at all."""
    return {"NTAB": prog.L, "uses_tab": bool(prog.L and prog.uses_tab)}
