"""Declared, validated lanes for the LU safety default of ``cuda_rodas5p``.

The kernel's no-pivot sparse LU is guarded by a residual test on the stage solutions. Which
residual test runs by default depends on the right-hand side: a cheaper test is the default only
for a right-hand side whose firing count has been MEASURED, not by a global flag.

THE NEW-RHS RULE. Every right-hand side without an entry in :data:`VALIDATED_LANES` runs the
every-stage componentwise residual check (``residual_check="componentwise"``, all 8 stages). An
entry is added only after a production-size firing count of zero, measured with
``build(..., safeguard_stats=True)``, together with a forced-bad-step check that the cheaper test
still catches. The entry records the evidence. Looser tolerances, a changed error norm or a
changed controller are a different lane: their firing count has to be re-measured before they
get an entry.

A lane is keyed on (RHS fingerprint, controller, norm_idx, psi_guard, ctrl), ctrl = the
canonical parameter set of a parameterised step controller (None = the controller's default; a
different controller is a different lane). The fingerprint
(:func:`rhs_fingerprint`) hashes the generated STEPPING code only: field, Jacobian slots, df/dt
and the static sparse LU (``Pieces.c_code``), plus D, P, L. The sources (stage C saves) are not
part of it. Any change of the generated stepping code (a new RHS, a different translator or
ordering, a jax or scipy change that alters the C) changes the fingerprint, so the build falls
back to the every-stage check until the lane is re-validated.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

#: Fingerprint of GRAVITAX's massless C_ell lane (its right-hand side rhs_flat, D = 41, P = 7, L = 96002).
#: It is identical under two PYTHONHASHSEED values, on a GPU host and on a Mac (jax 0.10.1,
#: numpy 2.4.6, scipy 1.17.1) and for three revisions of that right-hand side.
GRAVITAX_MASSLESS_41_FINGERPRINT = "c1c257cd246a04da"


def pieces_sha256(pieces) -> str:
    """sha256 of the stepping code alone (no dimensions), full hex; a cross-check of a lane."""
    return hashlib.sha256(pieces.c_code.encode("utf-8")).hexdigest()


def rhs_fingerprint(pieces, D: int, P: int, L: int) -> str:
    """sha256 of the generated stepping code and the dimensions, 16 hex characters.

    ``pieces`` is a :class:`gradsolve.cuda._rodas5p_codegen.Pieces` (``c_code`` = field,
    jac_slots, dfdt and the sparse LU). Deterministic: it depends on the generated text only, not
    on Python's hash seed or object identities."""
    text = pieces.c_code + f"|{int(D)},{int(P)},{int(L)}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Lane:
    """A validated lane: the residual test it may use by default and why."""
    name: str
    residual_check: str
    residual_stages: object            # None = the default stages of residual_check
    evidence: tuple = field(default_factory=tuple)
    decision: str = ""
    rule: str = ("Looser tolerances, a changed error norm or a changed controller need their "
                 "firing count re-measured with safeguard_stats=True before they get an entry.")
    pieces_sha256_prefix: str = ""     # cross-check: prefix of pieces_sha256 ("" = not recorded)
    n_slot: int = 0                    # cross-check: LU slot count (0 = not recorded)

    def cross_check(self, pieces) -> list:
        """Mismatches between this lane's recorded cross-checks and ``pieces`` (empty = ok)."""
        bad = []
        if self.pieces_sha256_prefix and \
                not pieces_sha256(pieces).startswith(self.pieces_sha256_prefix):
            bad.append(f"pieces sha256 {pieces_sha256(pieces)[:8]} != {self.pieces_sha256_prefix}")
        if self.n_slot and int(pieces.n_slot) != int(self.n_slot):
            bad.append(f"n_slot {pieces.n_slot} != {self.n_slot}")
        return bad


GRAVITAX_MASSLESS_41 = Lane(
    name="gravitax-massless-41",
    residual_check="normwise_cheap",
    residual_stages=None,              # the last stage (u_8)
    evidence=(
        "two production-size runs on an H200 (lever settings and default settings)",
        "0 firings of the componentwise and of the normwise_cheap check in 16.55M attempts on "
        "20,480 trajectories (safeguard_stats=True)",
        "tolerances tols_cl_v2, md5 69ee62b2200beb27d3ec74068c4458a3",
        "4 of 4 forced bad steps caught by normwise_cheap on the last stage (CPU check)",
    ),
    decision="the cheaper check is the default of a lane after a production-size count of zero firings",
    pieces_sha256_prefix="8a5c44d8",
    n_slot=164,
)


GRAVITAX_MASSLESS_41_W100 = Lane(
    name="gravitax-massless-41-w100",
    residual_check="normwise_cheap",
    residual_stages=None,              # the last stage (u_8)
    evidence=(
        "step-size study on an H200 with atol_weight (1, 1, 1, 1, 100, 100) on the norm y[0..5], i.e. x100 on Theta_0 and Theta_1",
        "0 firings of the componentwise and of the normwise_cheap check on the production-size B = 128 batch (20,480 trajectories, mean 352.5 attempts per mode; safeguard_stats=True)",
        "tolerances tols_cl_v2, md5 69ee62b2200beb27d3ec74068c4458a3",
        "accuracy against the reference: worst excess +0.0023 pp against a threshold of 0.01 over 15 bands, and agreement with the reference Rodas5P lane with _LANE_ATOL_WEIGHT under all three comparisons",
        "the LU residual test is independent of the norm weights: the forced-bad-step check of "
        "the unweighted lane (4 of 4 caught by normwise_cheap) carries over",
    ),
    decision="the cheaper check is the default of a lane after a production-size count of zero firings",
    pieces_sha256_prefix="8a5c44d8",
    n_slot=164,
)


GRAVITAX_MASSLESS_41_W1000 = Lane(
    name="gravitax-massless-41-w1000",
    residual_check="normwise_cheap",
    residual_stages=None,              # the last stage (u_8)
    evidence=(
        "step-size study on an H200 with atol_weight (1, 1, 1, 1, 1000, 1000) on the norm y[0..5], i.e. x1000 on Theta_0 and Theta_1",
        "0 firings of the componentwise and of the normwise_cheap check on the production-size B = 128 batch (20,480 trajectories, mean 244.4 attempts per mode; safeguard_stats=True)",
        "tolerances tols_cl_v2, md5 69ee62b2200beb27d3ec74068c4458a3",
        "accuracy against the reference: worst excess +0.0028 pp against a threshold of 0.01 over 15 bands (at most half the threshold), and agreement with the reference Rodas5P lane with _LANE_ATOL_WEIGHT under all three comparisons",
        "the LU residual test is independent of the norm weights: the forced-bad-step check of "
        "the unweighted lane (4 of 4 caught by normwise_cheap) carries over",
    ),
    decision="the cheaper check is the default of a lane after a production-size count of zero firings",
    pieces_sha256_prefix="8a5c44d8",
    n_slot=164,
)


def lane_key(fingerprint: str, controller: str, norm_idx, psi_guard, ctrl=None,
             atol_weight=None) -> tuple:
    """Normalised registry key: norm_idx as a tuple of Python ints or None; psi_guard as
    (float coef, int, int) or None, plus a fourth float entry T when the build has psi_until; ctrl as its canonical tuple (None = default controller);
    atol_weight as a tuple of floats or None (unweighted). Lists, ranges and numpy arrays
    normalise to the same key."""
    from gradsolve.cuda._rodas5p_codegen import ctrl_key
    ni = None if norm_idx is None else tuple(int(i) for i in np.asarray(norm_idx).reshape(-1))
    if psi_guard is None:
        pg = None
    else:
        g = np.asarray(psi_guard, dtype=np.float64).reshape(-1)
        pg = (float(g[0]), int(g[1]), int(g[2])) + ((float(g[3]),) if g.size > 3 else ())
    aw = None if atol_weight is None else \
        tuple(float(x) for x in np.asarray(atol_weight, dtype=np.float64).reshape(-1))
    return (str(fingerprint), str(controller), ni, pg, ctrl_key(ctrl), aw)


#: (fingerprint, controller, norm_idx, psi_guard) -> Lane. Only lanes whose firing count was
#: measured at zero on a production-size batch (see the module docstring).
VALIDATED_LANES: dict = {
    ("c1c257cd246a04da", "gravitax", (0, 1, 2, 3, 4, 5), (0.001, 6, 30), None, None):
        GRAVITAX_MASSLESS_41,
    ("c1c257cd246a04da", "gravitax", (0, 1, 2, 3, 4, 5), (0.001, 6, 30), None,
     (1.0, 1.0, 1.0, 1.0, 100.0, 100.0)):
        GRAVITAX_MASSLESS_41_W100,
    ("c1c257cd246a04da", "gravitax", (0, 1, 2, 3, 4, 5), (0.001, 6, 30), None,
     (1.0, 1.0, 1.0, 1.0, 1000.0, 1000.0)):
        GRAVITAX_MASSLESS_41_W1000,
}
assert lane_key(GRAVITAX_MASSLESS_41_FINGERPRINT, "gravitax", range(6), (0.001, 6, 30)) \
    in VALIDATED_LANES
assert lane_key(GRAVITAX_MASSLESS_41_FINGERPRINT, "gravitax", range(6), (0.001, 6, 30), None,
                (1, 1, 1, 1, 100, 100)) in VALIDATED_LANES
assert lane_key(GRAVITAX_MASSLESS_41_FINGERPRINT, "gravitax", range(6), (0.001, 6, 30), None,
                (1, 1, 1, 1, 1000, 1000)) in VALIDATED_LANES


def lookup(fingerprint: str, controller: str, norm_idx, psi_guard, ctrl=None,
           atol_weight=None):
    """The :class:`Lane` for this build, or None."""
    return VALIDATED_LANES.get(lane_key(fingerprint, controller, norm_idx, psi_guard, ctrl,
                                        atol_weight))


def resolve(fingerprint: str, controller: str, norm_idx, psi_guard, ctrl=None,
            atol_weight=None):
    """The default residual test for this build: ``(residual_check, residual_stages, lane name or
    None)``. Without a matching lane: ``("componentwise", None, None)``, the every-stage check."""
    lane = lookup(fingerprint, controller, norm_idx, psi_guard, ctrl, atol_weight)
    if lane is None:
        return "componentwise", None, None
    return lane.residual_check, lane.residual_stages, lane.name
