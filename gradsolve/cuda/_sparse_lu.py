"""Static sparse LU without pivoting, emitted as straight-line C for the per-thread Rodas5P kernel.

The matrix factored at every attempted Rosenbrock step is ``M = s*I - J`` with ``s = 1/(h*gamma)``
and ``J`` the Jacobian of the right-hand side. Its structural pattern is fixed for a given RHS
(the pattern of ``J`` union the full diagonal), so the whole factorisation can be planned once on
the host:

1. ``analyse(pattern, D)`` picks a symmetric permutation ``Q`` (``M' = Q M Q^T``; ``perm[k]`` is the
   original index eliminated k-th) and runs the symbolic elimination of ``M'`` to get the fill-in.
   No pivoting: the elimination order is fixed at code generation, so a zero or tiny pivot is not
   avoided at run time. The per-thread kernel detects it instead (a zero pivot makes the stage
   solutions inf/NaN, which the template's non-finite rule turns into a rejected step with a smaller
   h; ``M`` tends to ``s*I`` as h shrinks, which is diagonally dominant).
2. ``emit_lu_c(plan)`` writes the C functions of the kernel contract: ``add_diag``, ``lu_factor``,
   ``lu_solve`` (plus ``lu_matvec`` and ``lu_pivots_ok`` for the template's residual and pivot
   checks). Every index is a literal; there are no loops and no index arrays.
3. ``pack_slots`` / ``factor_numpy`` / ``solve_numpy`` are a numpy reference of the same static
   factorisation, used by the tests and for debugging.

Slot layout. The values live in one array ``v[NSLOT]``. Slots ``0 .. NNZ_M-1`` are the structural
entries of ``M`` (pattern of J union the diagonal), slots ``NNZ_M .. NSLOT-1`` are fill-in, which
must be zero before ``lu_factor``. Within each group the slots are numbered row-major in the
PERMUTED indices. So a copy of ``v[0:NNZ_M]`` taken before factoring holds all of ``M``.

Orderings (``analyse(..., ordering=...)``):
  * ``"splu"``: SuperLU's ``MMD_AT_PLUS_A`` column ordering (multiple minimum degree on the graph
    of A + A^T), obtained from ``scipy.sparse.linalg.splu`` with diagonal pivoting forced
    (``SymmetricMode``, ``diag_pivot_thresh=0``) on a diagonally dominant matrix with the pattern,
    and used as the symmetric permutation. Accepted only when SuperLU's row and column
    permutations agree.
  * ``"mindeg"``: our own minimum degree on the graph of A + A^T, with an explicit elimination
    graph, ties broken by the smallest original index. Deterministic, O(D^3); D is at most ~200.
  * ``"rcm"``: reverse Cuthill-McKee from ``scipy.sparse.csgraph`` (a bandwidth ordering; kept as
    a diagnostic).
  * ``"natural"``: identity.
  * ``"auto"`` (default): ``"splu"``, or ``"mindeg"`` if SuperLU fails or does not return a
    symmetric permutation; then ``"natural"`` if that gives strictly fewer slots.
Slot counts always come from OUR symbolic elimination of the chosen permutation, never from
SuperLU's own factor sizes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ORDERINGS = ("auto", "splu", "mindeg", "rcm", "natural")


# --------------------------------------------------------------------------------------------
# Pattern handling, orderings and symbolic elimination
# --------------------------------------------------------------------------------------------

def _m_pattern(pattern, D: int) -> np.ndarray:
    """(D, D) bool pattern of M = s*I - J: the given (i, j) pairs union the full diagonal."""
    D = int(D)
    if D < 1:
        raise ValueError(f"D must be >= 1, got {D}")
    S = np.zeros((D, D), dtype=bool)
    for ij in pattern:
        i, j = (int(ij[0]), int(ij[1]))
        if not (0 <= i < D and 0 <= j < D):
            raise ValueError(f"pattern entry ({i}, {j}) outside a {D}x{D} matrix")
        S[i, j] = True
    S[np.arange(D), np.arange(D)] = True
    return S


def _symbolic_fill(Sp: np.ndarray) -> np.ndarray:
    """Structural no-pivot LU of a permuted pattern ``Sp`` (bool, D x D, diagonal set).

    Right-looking: eliminating pivot k touches every (i, j) with (i, k) in L and (k, j) in U, so
    those become structural nonzeros. Returns the filled pattern F (L strictly below, U on and
    above the diagonal). Exact for the static elimination (no numerical cancellation assumed)."""
    F = Sp.copy()
    D = F.shape[0]
    for k in range(D - 1):
        rows = np.flatnonzero(F[k + 1:, k]) + k + 1
        cols = np.flatnonzero(F[k, k + 1:]) + k + 1
        if rows.size and cols.size:
            F[np.ix_(rows, cols)] = True
    return F


def _n_slots(S: np.ndarray, perm: np.ndarray) -> int:
    return int(_symbolic_fill(S[np.ix_(perm, perm)]).sum())


def _order_splu(S: np.ndarray):
    """SuperLU MMD_AT_PLUS_A ordering as a symmetric permutation, or None if unusable.

    The numerical values only have to keep SuperLU on the diagonal: off-diagonals uniform in
    [-1, 1] (fixed seed) and a diagonal of D + 1 make the matrix strictly diagonally dominant, so
    every diagonal pivot is nonzero and ``diag_pivot_thresh=0`` takes it. SuperLU factors
    ``Pr A Pc = L U`` with ``Pc[j, perm_c[j]] = 1``, so the k-th eliminated original index is
    ``argsort(perm_c)[k]`` (checked in the tests against ``L @ U``)."""
    try:
        from scipy.sparse import csc_matrix
        from scipy.sparse.linalg import splu
    except Exception:  # noqa: BLE001 -- scipy missing: fall back to our own ordering
        return None
    D = S.shape[0]
    rng = np.random.default_rng(12345)
    A = np.where(S, rng.uniform(-1.0, 1.0, size=S.shape), 0.0)
    A[np.arange(D), np.arange(D)] = D + 1.0
    try:
        lu = splu(csc_matrix(A), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                  options=dict(SymmetricMode=True))
    except Exception:  # noqa: BLE001 -- any SuperLU failure means: use our own ordering
        return None
    pr, pc = np.asarray(lu.perm_r), np.asarray(lu.perm_c)
    if not np.array_equal(pr, pc):
        return None
    return np.argsort(pc).astype(np.int64)


def _order_mindeg(S: np.ndarray) -> np.ndarray:
    """Minimum degree on the graph of A + A^T with an explicit elimination graph.

    At each step the uneliminated node of smallest current degree is eliminated (ties: smallest
    original index); its neighbours become a clique. Deterministic."""
    D = S.shape[0]
    G = (S | S.T).copy()
    G[np.arange(D), np.arange(D)] = False
    alive = np.ones(D, dtype=bool)
    order = np.empty(D, dtype=np.int64)
    for step in range(D):
        deg = np.where(alive, G.sum(axis=1), D + 1)
        v = int(np.argmin(deg))            # argmin returns the first, i.e. smallest index, on ties
        order[step] = v
        nb = np.flatnonzero(G[v])
        if nb.size > 1:
            G[np.ix_(nb, nb)] = True
            G[nb, nb] = False
        G[v, :] = False
        G[:, v] = False
        alive[v] = False
    return order


def _order_rcm(S: np.ndarray) -> np.ndarray:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee
    return np.asarray(reverse_cuthill_mckee(csr_matrix((S | S.T).astype(np.int8)),
                                            symmetric_mode=True), dtype=np.int64)


# --------------------------------------------------------------------------------------------
# The plan
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LUPlan:
    """Static LU plan for M = s*I - J. Indices in ``slot``/``diag_slots`` are ORIGINAL indices.

    Attributes
    ----------
    D : matrix size.
    ordering : the ordering actually used ("splu", "mindeg", "rcm" or "natural").
    perm : perm[k] = original index eliminated k-th.  pinv : inverse, pinv[perm[k]] = k.
    m_pattern : (D, D) bool, structural pattern of M in ORIGINAL indices.
    filled : (D, D) bool, filled L+U pattern in PERMUTED indices (diagonal included).
    slot_index : (D, D) int64, slot of the PERMUTED entry (k, l), -1 where there is none.
    n_slots : number of slots (= NSLOT).  nnz_m : structural entries of M (= NNZ_M).
    slots_by_ordering : slot counts of the orderings evaluated while choosing (diagnostics).
    """
    D: int
    ordering: str
    perm: np.ndarray
    pinv: np.ndarray
    m_pattern: np.ndarray
    filled: np.ndarray
    slot_index: np.ndarray
    n_slots: int
    nnz_m: int
    slots_by_ordering: dict = field(default_factory=dict)

    def slot(self, i: int, j: int) -> int:
        """Slot of M[i, j] (original indices). KeyError if (i, j) is neither in M nor fill."""
        i, j = int(i), int(j)
        if not (0 <= i < self.D and 0 <= j < self.D):
            raise KeyError((i, j))
        s = int(self.slot_index[self.pinv[i], self.pinv[j]])
        if s < 0:
            raise KeyError((i, j))
        return s

    @property
    def diag_slots(self) -> tuple:
        """Slot of M[i, i] for i = 0 .. D-1 (original index order)."""
        return tuple(self.slot(i, i) for i in range(self.D))

    @property
    def l_rows(self) -> list:
        """l_rows[k]: permuted rows i > k with (i, k) in L, increasing."""
        return [np.flatnonzero(self.filled[k + 1:, k]) + k + 1 for k in range(self.D)]

    @property
    def u_cols(self) -> list:
        """u_cols[k]: permuted columns j > k with (k, j) in U, increasing."""
        return [np.flatnonzero(self.filled[k, k + 1:]) + k + 1 for k in range(self.D)]

    def op_counts(self) -> dict:
        """Floating-point operation counts of the emitted code (multiply-add = one multiply and
        one subtraction or addition, not fused)."""
        lr, uc = self.l_rows, self.u_cols
        n_l = sum(r.size for r in lr)
        n_u = sum(c.size for c in uc)
        return dict(
            factor_madds=int(sum(r.size * c.size for r, c in zip(lr, uc))),
            factor_divs=int(n_l),            # one division per L entry (reciprocal mode: D divs, n_l muls)
            solve_madds=int(n_l + n_u),      # forward over strict L, backward over strict U
            solve_divs=int(self.D),          # one per pivot in the backward pass
            matvec_madds=int(self.nnz_m),
            n_l=int(n_l), n_u=int(n_u))


def analyse(pattern, D: int, ordering: str = "auto") -> LUPlan:
    """Plan the static no-pivot LU of M = s*I - J for the structural pattern of J.

    Parameters
    ----------
    pattern : iterable of (i, j)
        Structural nonzeros of J (d f_i / d y_j may be nonzero). The diagonal is added.
    D : int
        Matrix size.
    ordering : {"auto", "splu", "mindeg", "rcm", "natural"}
        See the module docstring. ``"splu"`` raises if SuperLU does not give a usable symmetric
        permutation; ``"auto"`` falls back to ``"mindeg"`` instead.
    """
    if ordering not in ORDERINGS:
        raise ValueError(f"ordering must be one of {ORDERINGS}, got {ordering!r}")
    S = _m_pattern(pattern, D)
    D = S.shape[0]
    natural = np.arange(D, dtype=np.int64)
    counts = {}

    if ordering == "auto":
        primary, name = _order_splu(S), "splu"
        if primary is None:
            primary, name = _order_mindeg(S), "mindeg"
        counts[name] = _n_slots(S, primary)
        counts["natural"] = _n_slots(S, natural)
        if counts["natural"] < counts[name]:
            perm, name = natural, "natural"
        else:
            perm = primary
    elif ordering == "splu":
        perm, name = _order_splu(S), "splu"
        if perm is None:
            raise RuntimeError("SuperLU MMD_AT_PLUS_A did not return a symmetric permutation")
    elif ordering == "mindeg":
        perm, name = _order_mindeg(S), "mindeg"
    elif ordering == "rcm":
        perm, name = _order_rcm(S), "rcm"
    else:
        perm, name = natural, "natural"

    perm = np.asarray(perm, dtype=np.int64)
    if not np.array_equal(np.sort(perm), natural):
        raise RuntimeError(f"ordering {name!r} did not return a permutation of 0..{D - 1}")
    pinv = np.empty(D, dtype=np.int64)
    pinv[perm] = natural

    Sp = S[np.ix_(perm, perm)]
    F = _symbolic_fill(Sp)
    # Slots: entries of M first (row-major in permuted indices), then fill (same order).
    slot_index = np.full((D, D), -1, dtype=np.int64)
    m_entries = np.argwhere(Sp)
    fill_entries = np.argwhere(F & ~Sp)
    for s, (k, col) in enumerate(m_entries):
        slot_index[k, col] = s
    for s, (k, col) in enumerate(fill_entries, start=len(m_entries)):
        slot_index[k, col] = s
    n_slots = int(F.sum())
    counts.setdefault(name, n_slots)
    assert counts[name] == n_slots
    return LUPlan(D=D, ordering=name, perm=perm, pinv=pinv, m_pattern=S, filled=F,
                  slot_index=slot_index, n_slots=n_slots, nnz_m=int(len(m_entries)),
                  slots_by_ordering=counts)


# --------------------------------------------------------------------------------------------
# C emitter
# --------------------------------------------------------------------------------------------

RECIPROCAL_MODES = (False, True, "exact")


def emit_lu_c(plan: LUPlan, reciprocal=False) -> str:
    """Straight-line C for the kernel contract (``real``, ``HD``, ``REST`` from the template).

    Emits ``#define NSLOT``, ``#define NNZ_M``, ``#define LU_DIAG_RECIPROCAL`` and

      ``add_diag(v, s)``      v[slot(i, i)] += s for every i.
      ``lu_factor(v)``        in place, right-looking, permuted order: for pivot k, every L entry
                              (i, k) is divided by v[kk], then v[ij] -= v[ik] * v[kj] for every
                              (i, k) in L and (k, j) in U. No pivot check: a zero pivot gives
                              inf/NaN, which the template rejects as a non-finite step.
      ``lu_solve(v, b, x)``   x = M^{-1} b in original indexing (gather b through perm, unit-lower
                              forward, upper backward, scatter to x). b and x must not alias.
      ``lu_matvec(m, x, y)``  y = M x over the structural entries of M, reading slots < NNZ_M of
                              an UNFACTORED copy m.
      ``lu_residual_ok(m, x, b, tol)``  componentwise residual test on the unfactored copy m:
                              true iff |b_i - (M x)_i| <= tol * (|b_i| + sum_j |M_ij x_j|) for
                              every row i (Oettli-Prager form). Use this, not a normwise
                              ||M x - b|| <= tol ||b|| test, for the stage-1 check: the matrices
                              of the Boltzmann hierarchy are badly row-scaled (cond_1 up to 4e16 at
                              attempted steps), and there a backward-stable solve (componentwise
                              backward error 4e-16) can still have a float64 residual of 4e-6
                              ||b|| (measured in the sparse-LU tests). The float64
                              rounding of this test itself is about (D + 1) eps relative, far
                              below any useful tol. A NaN residual fails; an infinite x can pass
                              (inf <= inf), so this does not replace the finiteness checks.
      ``lu_pivots_ok(v)``     after lu_factor: true iff every U diagonal slot is finite and nonzero.
      ``lu_row_scale(m, rs)`` rs[i] = max_j |M_ij| for every ORIGINAL row i, from the unfactored
                              copy m (call it before lu_factor, or on the copy).
      ``lu_pivots_ok(v, rs)`` (int overload) after lu_factor: 1 iff every pivot is finite, nonzero
                              and |U_kk| >= LU_PIVOT_RTOL * rs[perm[k]] (pivot k is original row
                              perm[k]); ``LU_PIVOT_RTOL`` defaults to 1e-12, override with a
                              #define before this code.

    ``reciprocal`` selects how the divisions by the pivots are done:
      ``False`` (default)  IEEE division of each L entry and of each back-substitution numerator by
                           U_kk, as numpy does: n_L divisions per factorisation and D per solve.
      ``"exact"``          one IEEE division per pivot, r_k = 1 / U_kk, stored in D extra slots after
                           the fill (``NSLOT`` = slots + D, ``LU_RECIP_SLOT0`` = the first of them;
                           U_kk stays in its diagonal slot). Every division a / U_kk is then done as
                           q = a * r_k; q = fma(fma(-U_kk, q, a), r_k, q) (Markstein's correction of
                           the quotient with a correctly rounded reciprocal), which is designed to
                           give the correctly rounded a / U_kk, i.e. the same bits as the division,
                           except at overflow/underflow edges; the sparse-LU tests check
                           it bitwise. D divisions per factorisation, none per solve.
      ``True``             plain multiplication by the stored reciprocal, r_k written INTO the
                           diagonal slot (``LU_DIAG_RECIPROCAL 1``): not bitwise (x * (1/d) is not
                           x / d), the cheapest form."""
    if not (reciprocal is False or reciprocal is True or reciprocal == "exact"):
        raise ValueError(f"reciprocal must be one of {RECIPROCAL_MODES}, got {reciprocal!r}")
    exact = reciprocal == "exact"
    reciprocal = reciprocal is True
    D = plan.D
    perm = plan.perm
    sl = plan.slot_index
    lr, uc = plan.l_rows, plan.u_cols
    oc = plan.op_counts()
    out = []
    w = out.append
    w("/* Static sparse LU (no pivoting) for M = s*I - J. Generated by gradsolve.cuda._sparse_lu.")
    w(f"   D = {D}, ordering = {plan.ordering}, NSLOT = {plan.n_slots} "
      f"(NNZ_M = {plan.nnz_m} entries of M, {plan.n_slots - plan.nnz_m} fill).")
    if reciprocal:
        f_extra = f"{D} divisions, {oc['n_l']} multiplies"
        s_extra = f"0 divisions, {D} multiplies"
    elif exact:
        f_extra = f"{D} divisions, {oc['n_l']} corrected quotients (1 multiply + 2 fma each)"
        s_extra = f"0 divisions, {D} corrected quotients"
    else:
        f_extra = f"{oc['factor_divs']} divisions"
        s_extra = f"{D} divisions"
    w(f"   lu_factor: {oc['factor_madds']} multiply-adds, {f_extra}; "
      f"lu_solve: {oc['solve_madds']} multiply-adds, {s_extra}.")
    w(f"   Elimination order perm[k] (original index eliminated k-th): "
      f"{' '.join(str(int(q)) for q in perm)} */")
    R0 = plan.n_slots                      # exact mode: r_k lives in slot R0 + k
    w(f"#define NSLOT {plan.n_slots + D if exact else plan.n_slots}")
    w(f"#define NNZ_M {plan.nnz_m}")
    w(f"#define LU_DIAG_RECIPROCAL {1 if reciprocal else 0}")
    if exact:                              # emitted only in this mode: the default text is unchanged
        w("#define LU_RECIP_EXACT 1")
        w(f"#define LU_RECIP_SLOT0 {R0}")
    w("")

    # add_diag
    w("HD inline void add_diag(real* REST v, real s) {")
    for i in range(D):
        w(f"  v[{plan.slot(i, i)}] += s;")
    w("}")
    w("")

    # lu_factor
    w("HD inline void lu_factor(real* REST v) {")
    for k in range(D):
        rows, cols = lr[k], uc[k]
        if exact:
            w(f"  /* pivot {k} (original index {perm[k]}) */")
            w("  {")
            w(f"    const real d = v[{sl[k, k]}];")
            w("    const real r = (real)1 / d;")
            w(f"    v[{R0 + k}] = r;")
            for i in rows:
                w(f"    {{ const real a = v[{sl[i, k]}]; const real q = a * r; "
                  f"v[{sl[i, k]}] = fma(fma(-d, q, a), r, q); }}")
            w("  }")
            for i in rows:
                for j in cols:
                    w(f"  v[{sl[i, j]}] = v[{sl[i, j]}] - v[{sl[i, k]}] * v[{sl[k, j]}];")
            continue
        if rows.size == 0:
            if reciprocal:
                w(f"  v[{sl[k, k]}] = (real)1 / v[{sl[k, k]}];   /* pivot {k} (orig {perm[k]}) */")
            continue
        w(f"  /* pivot {k} (original index {perm[k]}) */")
        if reciprocal:
            w("  {")
            w(f"    const real r = (real)1 / v[{sl[k, k]}];")
            w(f"    v[{sl[k, k]}] = r;")
            for i in rows:
                w(f"    v[{sl[i, k]}] = v[{sl[i, k]}] * r;")
            w("  }")
        else:
            for i in rows:
                w(f"  v[{sl[i, k]}] = v[{sl[i, k]}] / v[{sl[k, k]}];")
        for i in rows:
            for j in cols:
                w(f"  v[{sl[i, j]}] = v[{sl[i, j]}] - v[{sl[i, k]}] * v[{sl[k, j]}];")
    w("}")
    w("")

    # lu_solve
    w("HD inline void lu_solve(const real* REST v, const real* REST b, real* REST x) {")
    w("  /* forward: z = L^{-1} (Q b), L unit lower */")
    for k in range(D):
        terms = "".join(f" - v[{sl[k, j]}] * z{j}" for j in np.flatnonzero(plan.filled[k, :k]))
        w(f"  const real z{k} = b[{perm[k]}]{terms};")
    w("  /* backward: w = U^{-1} z, then x[perm[k]] = w_k */")
    for k in range(D - 1, -1, -1):
        cols = uc[k]
        terms = "".join(f" - v[{sl[k, j]}] * w{j}" for j in cols)
        num = f"(z{k}{terms})" if cols.size else f"z{k}"
        if exact:
            w(f"  const real n{k} = {num};")
            w(f"  const real q{k} = n{k} * v[{R0 + k}];")
            w(f"  const real w{k} = fma(fma(-v[{sl[k, k]}], q{k}, n{k}), v[{R0 + k}], q{k});")
        else:
            op = "*" if reciprocal else "/"
            w(f"  const real w{k} = {num} {op} v[{sl[k, k]}];")
        w(f"  x[{perm[k]}] = w{k};")
    w("}")
    w("")

    # lu_matvec on the unfactored copy (original row order; terms in original column order)
    w("HD inline void lu_matvec(const real* REST m, const real* REST x, real* REST y) {")
    for i in range(D):
        js = np.flatnonzero(plan.m_pattern[i])
        terms = " + ".join(f"m[{plan.slot(i, j)}] * x[{j}]" for j in js)
        w(f"  y[{i}] = {terms};")
    w("}")
    w("")

    # lu_residual_ok: componentwise (Oettli-Prager) residual test on the unfactored copy
    w("HD inline bool lu_residual_ok(const real* REST m, const real* REST x, const real* REST b,")
    w("                              real tol) {")
    w("  bool ok = true;")
    for i in range(D):
        js = np.flatnonzero(plan.m_pattern[i])
        r = "".join(f" - m[{plan.slot(i, j)}] * x[{j}]" for j in js)
        a = "".join(f" + fabs(m[{plan.slot(i, j)}] * x[{j}])" for j in js)
        w(f"  {{ const real r = b[{i}]{r};")
        w(f"    const real a = fabs(b[{i}]){a};")
        w("    ok = ok & (fabs(r) <= tol * a); }")
    w("  return ok;")
    w("}")
    w("")

    # lu_pivots_ok
    w("HD inline bool lu_pivots_ok(const real* REST v) {")
    conds = "\n      && ".join(f"isfinite(v[{sl[k, k]}]) && v[{sl[k, k]}] != (real)0"
                            for k in range(D))
    w(f"  return {conds};")
    w("}")
    w("")

    # lu_row_scale: max_j |M_ij| per ORIGINAL row i, from the unfactored copy
    w("HD inline void lu_row_scale(const real* REST m, real* REST rs) {")
    for i in range(D):
        js = np.flatnonzero(plan.m_pattern[i])
        expr = f"fabs(m[{plan.slot(i, js[0])}])"
        for j in js[1:]:
            expr = f"fmax({expr}, fabs(m[{plan.slot(i, j)}]))"
        w(f"  rs[{i}] = {expr};")
    w("}")
    w("")

    # lu_pivots_ok(v, row_scale): scaled small-pivot test after lu_factor
    w("#ifndef LU_PIVOT_RTOL")
    w("#define LU_PIVOT_RTOL 1e-12")
    w("#endif")
    w("HD inline int lu_pivots_ok(const real* REST v, const real* REST row_scale) {")
    w("  int ok = 1;")
    for k in range(D):
        d, i = sl[k, k], int(perm[k])
        if reciprocal:   # v[d] = 1/U_kk: |U_kk| >= t*rs  <=>  |v[d]| * t * rs <= 1
            w(f"  ok = ok & (isfinite(v[{d}]) && v[{d}] != (real)0 && "
              f"fabs(v[{d}]) * ((real)LU_PIVOT_RTOL * row_scale[{i}]) <= (real)1);")
        else:
            w(f"  ok = ok & (isfinite(v[{d}]) && v[{d}] != (real)0 && "
              f"fabs(v[{d}]) >= (real)LU_PIVOT_RTOL * row_scale[{i}]);")
    w("  return ok;")
    w("}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------
# numpy reference of the same static factorisation
# --------------------------------------------------------------------------------------------

def pack_slots(plan: LUPlan, M: np.ndarray) -> np.ndarray:
    """Gather a dense M (original indices) into the slot array; fill slots are zero.

    Raises ValueError if M has a nonzero outside its structural pattern (a pattern that misses
    an entry would otherwise be silently dropped)."""
    M = np.asarray(M, dtype=np.float64)
    if M.shape != (plan.D, plan.D):
        raise ValueError(f"M has shape {M.shape}, expected {(plan.D, plan.D)}")
    outside = (M != 0) & ~plan.m_pattern
    if np.any(outside):
        i, j = np.argwhere(outside)[0]
        raise ValueError(f"M[{i}, {j}] = {M[i, j]!r} is outside the structural pattern")
    Mp = M[np.ix_(plan.perm, plan.perm)]
    v = np.zeros(plan.n_slots, dtype=np.float64)
    mask = plan.slot_index >= 0
    v[plan.slot_index[mask]] = Mp[mask]
    return v


def factor_numpy(plan: LUPlan, M: np.ndarray, reciprocal: bool = False) -> np.ndarray:
    """Reference factorisation, dense and masked by the filled pattern, returning the slot array.

    Same operation sequence and rounding as ``lu_factor`` (no fused multiply-add)."""
    pack_slots(plan, M)                      # pattern check only
    A = np.asarray(M, dtype=np.float64)[np.ix_(plan.perm, plan.perm)].copy()
    for k in range(plan.D):
        rows = np.flatnonzero(plan.filled[k + 1:, k]) + k + 1
        cols = np.flatnonzero(plan.filled[k, k + 1:]) + k + 1
        if reciprocal:
            r = 1.0 / A[k, k]
            A[k, k] = r
            A[rows, k] = A[rows, k] * r
        else:
            A[rows, k] = A[rows, k] / A[k, k]
        if rows.size and cols.size:
            A[np.ix_(rows, cols)] = A[np.ix_(rows, cols)] - np.outer(A[rows, k], A[k, cols])
    v = np.zeros(plan.n_slots, dtype=np.float64)
    mask = plan.slot_index >= 0
    v[plan.slot_index[mask]] = A[mask]
    return v


def solve_numpy(plan: LUPlan, v: np.ndarray, b: np.ndarray, reciprocal: bool = False) -> np.ndarray:
    """Reference solve with a factored slot array ``v``: x = M^{-1} b in original indexing."""
    D, sl, F = plan.D, plan.slot_index, plan.filled
    b = np.asarray(b, dtype=np.float64)
    z = np.empty(D)
    for k in range(D):
        acc = b[plan.perm[k]]
        for j in np.flatnonzero(F[k, :k]):
            acc = acc - v[sl[k, j]] * z[j]
        z[k] = acc
    wv = np.empty(D)
    x = np.empty(D)
    for k in range(D - 1, -1, -1):
        acc = z[k]
        for j in np.flatnonzero(F[k, k + 1:]) + k + 1:
            acc = acc - v[sl[k, j]] * wv[j]
        wv[k] = acc * v[sl[k, k]] if reciprocal else acc / v[sl[k, k]]
        x[plan.perm[k]] = wv[k]
    return x


def lu_dense(plan: LUPlan, v: np.ndarray, reciprocal: bool = False):
    """Dense permuted (L, U) from a factored slot array (L unit lower). For diagnostics."""
    D = plan.D
    A = np.zeros((D, D))
    mask = plan.slot_index >= 0
    A[mask] = v[plan.slot_index[mask]]
    L = np.tril(A, -1) + np.eye(D)
    U = np.triu(A)
    if reciprocal:
        U[np.arange(D), np.arange(D)] = 1.0 / U[np.arange(D), np.arange(D)]
    return L, U
