"""Single Tsit5 step + tableau — the shared method core of the Tsit5 family.

Shared by the fixed-step scan (``gradsolve/solvers/fixed_step_tsit5.py``) and the
record-and-replay adjoint (``gradsolve/warp/warp_replay.py``), which re-integrates a
recorded dt sequence with exactly the same arithmetic as the fixed-step scan.
``tsit5_step`` is the single source of the 7-stage step arithmetic, so the two cannot drift
apart (k7 computed, ``_B7*k7`` term kept even though ``_B7 == 0``; FSAL deliberately not
exploited).

The Butcher tableau is the published Tsitouras (2011) pair; the high-precision constants
are transcribed from Tsitouras (2011) and cross-checked against diffrax's ``Tsit5``
tableau in the tests:

    Ch. Tsitouras, "Runge-Kutta pairs of order 5(4) satisfying only the first
    column simplifying assumption", Comput. Math. Appl. 62(2), 770-775, 2011.

The function is array-library agnostic (pure arithmetic on the inputs): pure-JAX
traceable (jit/grad/vmap-safe) and equally valid on numpy arrays.
"""
from __future__ import annotations

# --- adaptive I-controller constants (Hairer-Norsett-Wanner II.4) ---
# Properties of the adaptive-Tsit5 method family. The Warp kernel
# (gradsolve/warp/warp_ode.py, literals checked for parity) and the ``tsit5_adaptive``
# reference loop (gradsolve/solvers/tsit5_replay.py) MUST match these.
SAFETY, ERR_FLOOR, FAC_MIN, FAC_MAX, ORDER_EXP = 0.9, 1e-10, 0.2, 5.0, -0.2


# --- Tsitouras (2011) tableau, high-precision constants (verified vs diffrax) ---
# c[i] are the nodes for stages 2..7 (stage 1 is at the step start, c=0).
_C = (
    161.0 / 1000.0,
    327.0 / 1000.0,
    9.0 / 10.0,
    0.9800255409045096857298102862870245954942137979563024768854764293221195950761080302604,
    1.0,
    1.0,
)

# Lower-triangular A rows for stages 2..7 (a_lower[r] feeds stage r+2).
_A21 = 161.0 / 1000.0

_A31 = -0.8480655492356988544426874250230774675121177393430391537369234245294192976164141156943e-2
_A32 = 0.3354806554923569885444268742502307746751211773934303915373692342452941929761641411569

_A41 = 2.897153057105493432130432594192938764924887287701866490314866693455023795137503079289
_A42 = -6.359448489975074843148159912383825625952700647415626703305928850207288721235210244366
_A43 = 4.362295432869581411017727318190886861027813359713760212991062156752264926097707165077

_A51 = 5.325864828439256604428877920840511317836476253097040101202360397727981648835607691791
_A52 = -11.74888356406282787774717033978577296188744178259862899288666928009020615663593781589
_A53 = 7.495539342889836208304604784564358155658679161518186721010132816213648793440552049753
_A54 = -0.9249506636175524925650207933207191611349983406029535244034750452930469056411389539635e-1

_A61 = 5.861455442946420028659251486982647890394337666164814434818157239052507339770711679748
_A62 = -12.92096931784710929170611868178335939541780751955743459166312250439928519268343184452
_A63 = 8.159367898576158643180400794539253485181918321135053305748355423955009222648673734986
_A64 = -0.7158497328140099722453054252582973869127213147363544882721139659546372402303777878835e-1
_A65 = -0.2826905039406838290900305721271224146717633626879770007617876201276764571291579142206e-1

# Stage-7 row equals the 5th-order solution weights (FSAL): a7j == b_j.
_B1 = 0.9646076681806522951816731316512876333711995238157997181903319145764851595234062815396e-1
_B2 = 1.0 / 100.0
_B3 = 0.4798896504144995747752495322905965199130404621990332488332634944254542060153074523509
_B4 = 1.379008574103741893192274821856872770756462643091360525934940067397245698027561293331
_B5 = -3.290069515436080679901047585711363850115683290894936158531296799594813811049925401677
_B6 = 2.324710524099773982415355918398765796109060233222962411944060046314465391054716027841
_B7 = 0.0  # 5th-order weight on k7 (FSAL stage) is zero.

# embedded 4th-order error weights e_i = b_i - bhat_i, Tsitouras (2011); verified vs diffrax in tests/test_tsit5_error_weights.py
_E1 = 0.9646076681806522951816731316512876333711995238157997181903319145764851595234062815396e-1 - 0.9468075576583945807478876255758922856117527357724631226139574065785592789071067303271e-1
_E2 = 1.0 / 100.0 - 0.9183565540343253096776363936645313759813746240984095238905939532922955247253608687270e-2
_E3 = 0.4798896504144995747752495322905965199130404621990332488332634944254542060153074523509 - 0.4877705284247615707855642599631228241516691959761363774365216240304071651579571959813
_E4 = 1.379008574103741893192274821856872770756462643091360525934940067397245698027561293331 - 1.234297566930478985655109673884237654035539930748192848315425833500484878378061439761
_E5 = -3.290069515436080679901047585711363850115683290894936158531296799594813811049925401677 + 2.707712349983525454881109975059321670689605166938197378763992255714444407154902012702
_E6 = 2.324710524099773982415355918398765796109060233222962411944060046314465391054716027841 - 1.866628418170587035753719399566211498666255505244122593996591602841258328965767580089
_E7 = -1.0 / 66.0


def tsit5_step(f, t, y, dt, p):
    """One classical Tsit5 step: ``y(t) -> y(t + dt)`` for ``dy/dt = f(t, y, p)``.

    The exact 7-stage block of the fixed-step scan spine (no scan here): all 7
    stages computed, ``_B7*k7`` term kept (``_B7 == 0``) — bit-parity over saving
    a stage. Padding contract for the replay adjoint: ``dt == 0`` is exactly an
    identity step in both value and gradient (``y + 0*sum(b_i k_i) == y``).
    """
    k1 = f(t, y, p)
    k2 = f(t + _C[0] * dt, y + dt * (_A21 * k1), p)
    k3 = f(t + _C[1] * dt, y + dt * (_A31 * k1 + _A32 * k2), p)
    k4 = f(t + _C[2] * dt, y + dt * (_A41 * k1 + _A42 * k2 + _A43 * k3), p)
    k5 = f(t + _C[3] * dt,
           y + dt * (_A51 * k1 + _A52 * k2 + _A53 * k3 + _A54 * k4), p)
    k6 = f(t + _C[4] * dt,
           y + dt * (_A61 * k1 + _A62 * k2 + _A63 * k3 + _A64 * k4 + _A65 * k5), p)
    # stage-7 node uses the b-weights (FSAL row); k7 carries b7=0 weight below.
    k7 = f(t + _C[5] * dt,
           y + dt * (_B1 * k1 + _B2 * k2 + _B3 * k3 + _B4 * k4 + _B5 * k5 + _B6 * k6),
           p)
    return y + dt * (
        _B1 * k1 + _B2 * k2 + _B3 * k3 + _B4 * k4 + _B5 * k5 + _B6 * k6 + _B7 * k7
    )


# --- Tsitouras (2011) continuous extension (order 4), ``y(t + th*dt) = y + dt*sum b_i(th) k_i`` ---
# Weight polynomials in the factored form published with the pair and shipped by diffrax's
# ``Tsit5`` and OrdinaryDiffEq.jl. ``b_i(1) == _B_i`` (``b_7(1) == 0``) and ``b_i(0) == 0`` are
# welded to the tableau above in tests/test_tsit5_dense.py. Named scalars (not a tuple) so the
# Warp kernel can capture them as module constants, exactly like ``_A21`` etc.
_D1C, _D1R, _D1P1, _D1P0 = -1.0530884977290216, 1.3299890189751412, 1.4364028541716351, 0.7139816917074209
_D2C, _D2P1, _D2P0 = 0.1017, 2.1966568338249754, 1.2949852507374631
_D3C, _D3P1, _D3P0 = 2.490627285651252793, 2.38535645472061657, 1.57803468208092486
_D4C, _D4R1, _D4R2 = -16.54810288924490272, 1.21712927295533244, 0.61620406037800089
_D5C, _D5R1, _D5R2 = 47.37952196281928122, 1.203071208372362603, 0.658047292653547382
_D6C, _D6R1, _D6R2 = -34.87065786149660974, 1.2, 0.666666666666666667
_D7C, _D7R1, _D7R2 = 2.5, 1.0, 0.6


def tsit5_dense_weights(th):
    """The seven interpolation weights ``b_i(th)``; ``th`` is any array-like in [0, 1]."""
    th2 = th * th
    b1 = _D1C * th * (th - _D1R) * (th2 - _D1P1 * th + _D1P0)
    b2 = _D2C * th2 * (th2 - _D2P1 * th + _D2P0)
    b3 = _D3C * th2 * (th2 - _D3P1 * th + _D3P0)
    b4 = _D4C * (th - _D4R1) * (th - _D4R2) * th2
    b5 = _D5C * (th - _D5R1) * (th - _D5R2) * th2
    b6 = _D6C * (th - _D6R1) * (th - _D6R2) * th2
    b7 = _D7C * (th - _D7R1) * (th - _D7R2) * th2
    return b1, b2, b3, b4, b5, b6, b7


def tsit5_stages_and_dense(f, t, y, dt, p):
    """One Tsit5 step plus the bundle its continuous extension needs.

    Returns ``(y_next, coeffs)`` with ``coeffs = (y, y_next, dt, k1, ..., k7)``. ``y_next`` is
    byte-identical to :func:`tsit5_step` (same stages, same accumulation), so opting into the
    dense lane cannot perturb the mesh. Feed the bundle to :func:`tsit5_dense_eval`.
    """
    k1 = f(t, y, p)
    k2 = f(t + _C[0] * dt, y + dt * (_A21 * k1), p)
    k3 = f(t + _C[1] * dt, y + dt * (_A31 * k1 + _A32 * k2), p)
    k4 = f(t + _C[2] * dt, y + dt * (_A41 * k1 + _A42 * k2 + _A43 * k3), p)
    k5 = f(t + _C[3] * dt,
           y + dt * (_A51 * k1 + _A52 * k2 + _A53 * k3 + _A54 * k4), p)
    k6 = f(t + _C[4] * dt,
           y + dt * (_A61 * k1 + _A62 * k2 + _A63 * k3 + _A64 * k4 + _A65 * k5), p)
    k7 = f(t + _C[5] * dt,
           y + dt * (_B1 * k1 + _B2 * k2 + _B3 * k3 + _B4 * k4 + _B5 * k5 + _B6 * k6),
           p)
    y_next = y + dt * (
        _B1 * k1 + _B2 * k2 + _B3 * k3 + _B4 * k4 + _B5 * k5 + _B6 * k6 + _B7 * k7
    )
    return y_next, (y, y_next, dt, k1, k2, k3, k4, k5, k6, k7)


def tsit5_dense_eval(coeffs, theta):
    """Evaluate the continuous extension from :func:`tsit5_stages_and_dense`'s bundle.

    ``theta`` broadcasts against the ``(dim,)`` vectors, so a ``(k, 1)`` column evaluates all
    ``k`` requested times of a step at once. ``theta >= 1`` returns ``y_next`` itself and
    ``theta <= 0`` returns ``y``, so a save on a mesh node is the node state, not a polynomial
    that lands a few ulp off it. Same association as the fused kernel's ``_tsit5_interp``.
    """
    import jax.numpy as jnp

    y, y_next, dt, k1, k2, k3, k4, k5, k6, k7 = coeffs
    th = jnp.asarray(theta)
    b1, b2, b3, b4, b5, b6, b7 = tsit5_dense_weights(th)
    poly = y + dt * (b1 * k1 + b2 * k2 + b3 * k3 + b4 * k4 + b5 * k5 + b6 * k6 + b7 * k7)
    return jnp.where(th >= 1.0, y_next, jnp.where(th <= 0.0, y, poly))
