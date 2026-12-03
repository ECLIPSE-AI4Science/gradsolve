"""The psi guard's time limit (build option psi_until), CPU builds.

* psi_until=None leaves the generated source of every build byte-identical: sha256 of six builds recorded
  before the option was written.
* Misuse raises ValueError naming psi_until.
* T beyond the span: the outputs of every build family (plain, sources, tangents, shared_primal, tan_errnorm,
  trace) are bitwise the default build's.
* A host transcription of the norm, checked attempt by attempt on both sides of T on the trace build.
* Lane key, handle field, build_info and generate info.

CPU only; imports only gradsolve (+ numpy, pytest) and the sibling test modules.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import _lanes
from gradsolve.cuda import _rodas5p_codegen as cg
from gradsolve.cuda import cuda_rodas5p as C
from tests._rodas5p_helpers import _CXX, _ROBER_K, NT, _robertson  # noqa: F401
from tests.test_cuda_rodas5p_tangent_threads import _equal
from tests.test_cuda_rodas5p_trace import KW as TRACE_KW
from tests.test_cuda_rodas5p_trace import SROW, TS, _attempts, _case, _run

pytestmark = pytest.mark.skipif(_CXX is None, reason="no host C++ compiler on PATH")

BEYOND = 1.0e9
GUARD = dict(controller="gravitax", norm_idx=(0, 1, 2), psi_guard=(0.001, 0, 1))


def _sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


# ---- 2. byte identity of the default builds (psi_until off) ----------------------------------------------

# Hashes of the default builds' source text. A comment-only change of the kernel template or of the strings
# the code generator emits changes them, not the preprocessed tokens, as
# tests/test_cuda_rodas5p_token_identity.py checks: re-record them then.
_SHAS = {
    "gradsolve": "bf777eed9e83b9a17a575ee9c45df6f68ed1cf3a4a1ff37427d8a7812331f7b3",
    "gravitax_noguard": "90f23c6a7e9222e161b2bb1cdc0e0eea6dafc06b5255317053e1d2c98c4e021d",
    "gravitax_guard": "ed8433301b6e00f7596b3e6751e1f3751a0b914195af2b27bb4fc2221c65a072",
    "tangent": "fb9ae4b4c76d2dfed66c9d89bdae676d3afcf9ed017b662341bcc947bd83420d",
    "trace": "f40b0467024cf4039f23dd9a94fa5625cbfee27578db8780cab1f9ce358e97c2",
    "tan_errnorm": "46a2eddfca7b8302cb6564b95dc8034e25425aed0e8d8d5d4fc3f2ba88e4189c",
}
_BUILDS = {
    "gradsolve": dict(controller="gradsolve", pieces=cg.pieces_robertson_stub()),
    "gravitax_noguard": dict(controller="gravitax", norm_idx=(0, 1, 2), pieces=cg.pieces_robertson_stub()),
    "gravitax_guard": dict(**GUARD, pieces=cg.pieces_robertson_stub()),
    "tangent": dict(**GUARD, tangents=NT),
    "trace": dict(**GUARD, tangents=NT, sources="copy", live=True, trace=True),
    "tan_errnorm": dict(**GUARD, tangents=NT, tan_errnorm=True),
}


@pytest.mark.parametrize("name", list(_SHAS))
def test_default_builds_are_byte_identical(name):
    h = C.build(_robertson, 3, 3, device="cpu", **_BUILDS[name])
    assert _sha(h.source) == _SHAS[name]
    assert h.psi_until is None and h.build_info["psi_until"] is None
    assert "psi_until" not in h.gen.info
    assert "real t)" not in h.source.split("norm_gravitax")[1][:400]


# ---- 3. validation ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    dict(controller="gradsolve", psi_until=1.0),
    dict(controller="gravitax", norm_idx=(0, 1, 2), psi_until=1.0),                      # no psi_guard
    dict(controller="gravitax", psi_guard=(0.001, 0, 1), psi_until=float("nan")),
    dict(controller="gravitax", psi_guard=(0.001, 0, 1), psi_until=float("inf")),
    dict(controller="gravitax", psi_guard=(0.001, 0, 1), psi_until=-float("inf")),
    dict(controller="gravitax", psi_guard=(0.001, 0, 1), psi_until="soon"),
    dict(controller="gravitax", psi_guard=(0.001, 0, 1), psi_until=[1.0, 2.0]),
])
def test_psi_until_misuse_raises(bad):
    with pytest.raises(ValueError, match="psi_until"):
        cg.generate(cg.pieces_robertson_stub(), 3, 3, 0, **bad)
    with pytest.raises(ValueError, match="psi_until"):
        C.build(_robertson, 3, 3, device="cpu", pieces=cg.pieces_robertson_stub(), **bad)
    if bad.get("psi_guard") is None and bad["controller"] == "gravitax":
        with pytest.raises(ValueError, match="psi_until"):
            cg.emit_norm_gravitax(None, None, 3, 3, psi_until=1.0)


def test_psi_until_is_stored_as_float():
    g = cg.generate(cg.pieces_robertson_stub(), 3, 3, 0, psi_until=2, **GUARD)
    assert g.info["psi_until"] == 2.0 and isinstance(g.info["psi_until"], float)
    g = cg.generate(cg.pieces_robertson_stub(), 3, 3, 0, psi_until=np.float64(2.5), **GUARD)
    assert isinstance(g.info["psi_until"], float)
    assert "t < (real)(2.5)" in g.source and "real atol, real t)" in g.source
    assert "norm_gravitax(y, ynew, err, p, rtol, atol, t)" in g.source


# ---- 4. T beyond the span: bitwise the default's -----------------------------------------------------------

def _plain_inputs(h, n=6, seed=5, sources=False):
    rng = np.random.default_rng(seed)
    y0 = np.tile([1.0, 0.0, 0.0], (n, 1))
    p = np.tile(_ROBER_K, (n, 1)) * (1.0 + 0.3 * rng.uniform(size=(n, 3)))
    kw = dict(t0=0.0, t1=np.full(n, 40.0), rtol=1e-6, atol=1e-10)
    if sources:
        kw.update(save_times=TS, srctab=SROW)
    return C.prepare_device(h, y0, p, **kw)


@pytest.mark.parametrize("pieces", ["stub", "generated"])
def test_beyond_span_plain_forward_bitwise(pieces):
    kw = dict(device="cpu", **GUARD)
    if pieces == "stub":
        kw["pieces"] = cg.pieces_robertson_stub()
    h0, h1 = C.build(_robertson, 3, 3, **kw), C.build(_robertson, 3, 3, psi_until=BEYOND, **kw)
    assert h1.source != h0.source
    _equal(C.run(h1, _plain_inputs(h1)), C.run(h0, _plain_inputs(h0)))


def test_beyond_span_with_sources_bitwise():
    kw = dict(device="cpu", sources="copy", **GUARD)
    h0, h1 = C.build(_robertson, 3, 3, **kw), C.build(_robertson, 3, 3, psi_until=BEYOND, **kw)
    _equal(C.run(h1, _plain_inputs(h1, sources=True)), C.run(h0, _plain_inputs(h0, sources=True)))


def _tan_common(n=9, seed=61):
    rng = np.random.default_rng(seed)
    y0 = np.tile([1.0, 0.0, 0.0], (n, 1))
    p = np.tile(_ROBER_K, (n, 1)) * (1.0 + 0.3 * rng.uniform(size=(n, 3)))
    common = dict(t0=0.0, t1=rng.uniform(1.0, 40.0, n), rtol=1e-6, atol=1e-10,
                  dy0=rng.normal(size=(NT, n, 3)) * 1e-3, dparams=rng.normal(size=(NT, n, 3)) * p[None])
    return y0, p, common


@pytest.mark.parametrize("extra", [dict(), dict(shared_primal=True), dict(tan_errnorm=True)],
                         ids=["tangent", "shared_primal", "tan_errnorm"])
def test_beyond_span_tangent_builds_bitwise(extra):
    kw = dict(device="cpu", tangents=NT, **GUARD, **extra)
    h0, h1 = C.build(_robertson, 3, 3, **kw), C.build(_robertson, 3, 3, psi_until=BEYOND, **kw)
    assert h1.source != h0.source and h1.psi_until == BEYOND
    y0, p, common = _tan_common()
    _equal(C.run(h1, C.prepare_device(h1, y0, p, **common)), C.run(h0, C.prepare_device(h0, y0, p, **common)))


def test_beyond_span_trace_build_bitwise():
    h0 = C.build(_robertson, 3, 3, trace=True, **TRACE_KW)
    h1 = C.build(_robertson, 3, 3, trace=True, psi_until=BEYOND, **TRACE_KW)
    y0, p, d = _case()
    M = 4000
    o0 = _run(h0, y0, p, d, max_steps=20000, max_rec=M)
    o1 = _run(h1, y0, p, d, max_steps=20000, max_rec=M)
    t0, t1 = np.asarray(o0[-1]["trace"]), np.asarray(o1[-1]["trace"])
    for a, b in zip(o0[:-1], o1[:-1]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for j in range(y0.shape[0]):
        c0, a0 = _attempts(t0, j, M)
        c1, a1 = _attempts(t1, j, M)
        assert c0 == c1
        for x, y in zip(a0, a1):
            for k in ("t", "h", "e", "ok", "keep"):
                assert x[k] == y[k]
            np.testing.assert_array_equal(x["err"], y["err"])


# ---- 5. the norm, attempt by attempt, on both sides of T ---------------------------------------------------

def _host_norm(att, p0, coef, ig, ir, T, rtol, atol, nidx=(0, 1, 2)):
    """Python transcription of the specification (not of the kernel text)."""
    err = np.where(np.isnan(att["err"]), np.inf, att["err"])
    anynan = bool(np.any(np.isnan(att["ynew"])))
    y1c = att["y"] if anynan else att["ynew"]
    s2 = 0.0
    for i in nidx:
        sc = atol + max(abs(att["y"][i]), abs(y1c[i])) * rtol
        s2 += (err[i] / sc) ** 2
    if T is None or att["t"] < T:
        extra = coef * abs(err[ig] + err[ir]) / ((2.0 * p0 * p0) * rtol)
        return np.sqrt((s2 + extra * extra) / (len(nidx) + 1))
    if not (np.isfinite(att["err"][ig]) and np.isfinite(att["err"][ir])):
        return np.inf
    return np.sqrt(s2 / len(nidx))


def test_norm_matches_transcription_on_both_sides_of_T():
    T = 2.0
    y0, p, d = _case()
    M = 6000
    h = C.build(_robertson, 3, 3, trace=True, psi_until=T, **TRACE_KW)
    ot = _run(h, y0, p, d, max_steps=20000, max_rec=M)
    trc = np.asarray(ot[-1]["trace"])
    n_before = n_after = n_differs = 0
    for j in range(y0.shape[0]):
        cnt, at = _attempts(trc, j, M)
        assert cnt <= M
        for a in at:
            if not a["ok"]:
                continue
            want = _host_norm(a, p[j, 0], 0.001, 0, 1, T, 1e-6, 1e-10)
            np.testing.assert_allclose(a["e"], want, rtol=1e-12, atol=0.0)
            default = _host_norm(a, p[j, 0], 0.001, 0, 1, None, 1e-6, 1e-10)
            if a["t"] < T:
                n_before += 1
                assert a["e"] == pytest.approx(default, rel=1e-12)
            else:
                n_after += 1
                n_differs += int(abs(default - want) > 1e-9 * abs(want))
    assert n_before >= 5 and n_after >= 5
    assert n_differs >= 1      # the guard term actually mattered somewhere after T


def test_attempts_before_T_are_bitwise_the_default_builds():
    """Same trajectories, T mid-span: every attempt that starts before T has the default build's norm bit for
    bit (the two builds take the same path up to the first attempt at or after T)."""
    T = 2.0
    y0, p, d = _case()
    M = 6000
    h0 = C.build(_robertson, 3, 3, trace=True, **TRACE_KW)
    h1 = C.build(_robertson, 3, 3, trace=True, psi_until=T, **TRACE_KW)
    t0 = np.asarray(_run(h0, y0, p, d, max_steps=20000, max_rec=M)[-1]["trace"])
    t1 = np.asarray(_run(h1, y0, p, d, max_steps=20000, max_rec=M)[-1]["trace"])
    seen = 0
    for j in range(y0.shape[0]):
        _, a0 = _attempts(t0, j, M)
        _, a1 = _attempts(t1, j, M)
        for x, y in zip(a0, a1):
            if x["t"] >= T or y["t"] >= T:
                break
            assert x["e"] == y["e"] and x["ok"] == y["ok"] and x["t"] == y["t"]
            seen += 1
    assert seen >= 20


# ---- 6. lane key and metadata ------------------------------------------------------------------------------

def test_lane_key_with_psi_until():
    fp = _lanes.GRAVITAX_MASSLESS_41_FINGERPRINT
    k3 = _lanes.lane_key(fp, "gravitax", range(6), (0.001, 6, 30))
    k4 = _lanes.lane_key(fp, "gravitax", range(6), (0.001, 6, 30, 2.5))
    assert k3[3] == (0.001, 6, 30) and k4[3] == (0.001, 6, 30, 2.5)
    assert k3 in _lanes.VALIDATED_LANES and k4 not in _lanes.VALIDATED_LANES
    assert _lanes.lookup(fp, "gravitax", range(6), (0.001, 6, 30, 2.5)) is None
    assert _lanes.resolve(fp, "gravitax", range(6), (0.001, 6, 30, 2.5)) == ("componentwise", None, None)
    assert _lanes.lookup(fp, "gravitax", range(6), (0.001, 6, 30)) is not None


def test_handle_and_info_fields():
    h = C.build(_robertson, 3, 3, device="cpu", psi_until=3, **GUARD)
    assert h.psi_until == 3.0 and isinstance(h.psi_until, float)
    assert h.build_info["psi_until"] == 3.0 and h.gen.info["psi_until"] == 3.0
    assert h.lane is None and h.psi_guard == (0.001, 0, 1)
