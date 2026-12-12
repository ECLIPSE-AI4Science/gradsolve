"""A translated field is cached per function object, and only reused for that same object."""
import gc

import pytest

import gradsolve  # noqa: F401

wp = pytest.importorskip("warp")

from gradsolve.warp import jax_field as JF  # noqa: E402


def _make(k):
    def f(t, y, p):
        return -k * y
    return f


def test_cache_entry_is_used_only_for_the_same_function():
    seen = {}
    for k in range(1, 40):
        f = _make(float(k))
        field = JF.jaxpr_to_warp_field(f, 2, 1, wp_scalar=wp.float64)[0]
        key = JF._cache_key(f, 2, 1, wp.float64)
        ident, result = JF._FIELD_CACHE[key]
        assert ident[0] is f and result[0] is field
        seen[k] = field
        del f
        gc.collect()
    # every closure got its own field object, even if CPython reused an id after collection
    assert len({id(v) for v in seen.values()}) == len(seen)


def test_same_function_hits_the_cache():
    f = _make(3.0)
    a = JF.jaxpr_to_warp_field(f, 2, 1, wp_scalar=wp.float64)
    b = JF.jaxpr_to_warp_field(f, 2, 1, wp_scalar=wp.float64)
    assert a is b
    ja = JF.jaxpr_to_warp_jacobian(f, 2, 1, wp_scalar=wp.float64)
    jb = JF.jaxpr_to_warp_jacobian(f, 2, 1, wp_scalar=wp.float64)
    assert ja is jb
