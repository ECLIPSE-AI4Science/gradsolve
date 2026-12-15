"""Default routing is unchanged by the forward-sensitivity engines.

The engines "fused_tangent" and "fused_tangent_split" are reachable only by name:
choose_engine never returns them, and the threshold constant that would enable automatic
routing is unset.
"""
from __future__ import annotations

import itertools

import pytest

from gradsolve import api, dispatch


def test_threshold_is_unset():
    assert dispatch.FUSED_TANGENT_MAX_PARAMS is None


def test_choose_engine_never_returns_the_tangent_engines():
    seen = set()
    for dim, stiff, grad, n, acc in itertools.product(
            (1, 3, 6, 16, 17, 64, 65, 200), (False, True), (False, True),
            (None, 1, 100, 10_000, 1_000_000), (None, 1e-3, 1e-8)):
        name = dispatch.choose_engine(dim=dim, stiff=stiff, need_grad=grad, batch_n=n,
                                      accuracy_target=acc)
        seen.add(name)
    assert seen, "choose_engine returned nothing"
    assert not (seen & {"fused_tangent", "fused_tangent_split"})


def test_choose_engine_table_equals_the_one_before_the_tangent_engines():
    """md5 of the full routing table over a grid, taken before the engines were added."""
    import hashlib
    import json
    out = {}
    for dim, stiff, grad, n, acc in itertools.product(
            (1, 3, 6, 16, 17, 64, 65, 200), (False, True), (False, True),
            (None, 1, 100, 10**4, 10**6), (None, 1e-3, 1e-8)):
        out[str((dim, stiff, grad, n, acc))] = dispatch.choose_engine(
            dim=dim, stiff=stiff, need_grad=grad, batch_n=n, accuracy_target=acc)
    digest = hashlib.md5(json.dumps(out, sort_keys=True).encode()).hexdigest()
    assert digest == "9780bfe502ada5d8a2d4d706a194b634"


def test_decision_map_rows_still_hold_and_exclude_the_tangent_engines():
    for row in dispatch.DECISION_MAP:
        assert not ({"fused_tangent", "fused_tangent_split"} & set(row.values()))
    # the nonstiff low-NVAR gradient cell is still the record-and-replay route
    assert dispatch.choose_engine(dim=3, stiff=False, need_grad=True, batch_n=1000,
                                  accuracy_target=None) == "warp_replay"


def test_engines_are_registered_and_named_only():
    for name in ("fused_tangent", "fused_tangent_split"):
        spec = api.ENGINE_REGISTRY[name]
        assert spec.name == name and spec.reverse is not None
        assert name in api._SAVEAT_INCAPABLE_GRAD
        assert name not in api._F32_CAPABLE


def test_float32_request_on_a_tangent_engine_raises():
    with pytest.raises(ValueError, match="float32"):
        api._reject_incapable_precision("fused_tangent", "float32")
