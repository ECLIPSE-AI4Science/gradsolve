"""build(..., source_only=True): the generated program without a compiler call."""
import jax.numpy as jnp
import pytest

import gradsolve  # noqa: F401
from gradsolve.cuda import _build
from gradsolve.cuda import cuda_rodas5p as C


def _rober(t, y, p):
    return jnp.stack([-0.04 * y[0] + 1e4 * y[1] * y[2],
                      0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] * y[1],
                      3e7 * y[1] * y[1]])


def test_source_only_skips_the_compiler(monkeypatch):
    def _no_compile(*a, **k):
        raise AssertionError("compiler called")
    monkeypatch.setattr(_build, "compile_rodas5p", _no_compile)
    gen = C.build(_rober, 3, 1, source_only=True)
    assert isinstance(gen.source, str) and len(gen.source) > 1000 and gen.key


@pytest.mark.parametrize("kw", [dict(), dict(controller="gravitax"), dict(tangents=1)])
def test_source_only_text_is_the_built_text(kw):
    gen = C.build(_rober, 3, 1, source_only=True, **kw)
    h = C.build(_rober, 3, 1, **kw)
    assert gen.source == h.gen.source and gen.key == h.gen.key
