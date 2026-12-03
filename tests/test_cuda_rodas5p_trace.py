"""The identity trace (build(..., trace=True); the same-input identity test of the NVAR 60 card kernel).

* trace=False leaves the generated source byte-identical: undoing the trace transform's edits on a trace
  build's source gives the default build's source exactly.
* A trace build's outputs are bitwise the default build's (CPU), its trace holds every attempt (the count is
  accepted + rejected), and the trace chains: each attempt starts from the previous accepted y_new (or the same
  start after a rejection), the tangent at each accepted step's start is the previous accepted step's end, and
  the final state is the last accepted y_new.
* step_saves(), evaluated on each recorded attempt's own input, reproduces that attempt's y_new, error vector,
  error norm, flag and decision, the accepted step's tangents and codes, and the saves it writes (S and dS),
  bitwise: the CPU entry is the kernel's own arithmetic.
* Misuse raises.

CPU build; imports only gradsolve (+ numpy, jax, pytest) and the sibling test modules.
"""
from __future__ import annotations

import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import _rodas5p_codegen as cg
from gradsolve.cuda import cuda_rodas5p as C
from tests._rodas5p_helpers import _CXX, _ROBER_K, NT, _robertson  # noqa: F401

KW = dict(device="cpu", tangents=NT, sources="copy", live=True, controller="gravitax", norm_idx=(0, 1, 2),
          psi_guard=(0.001, 0, 1))
D, P, NSRC, NSROW = 3, 3, 5, 4
TS = np.array([[0.0, 0.7, 3.0, 11.0, 40.0]])
SROW = np.zeros((1, 5 * NSROW)) + 0.1
LIVE = np.array([[1, 1, 0, 1, 1]], dtype=np.int32)


def _case(n=4, seed=41):
    rng = np.random.default_rng(seed)
    y0 = np.tile([1.0, 0.0, 0.0], (n, 1))
    p = np.tile(_ROBER_K, (n, 1)) * (1 + 0.3 * rng.uniform(size=(n, 3)))
    d = dict(dy0=rng.normal(size=(NT, n, D)) * (np.abs(y0) + 1e-6)[None] * 1e-1,
             dparams=rng.normal(size=(NT, n, P)) * np.abs(p)[None] * 1e-1,
             dsrctab=rng.normal(size=(NT, 1, 5, NSROW)) * 0.01,
             dsave_times=rng.normal(size=(NT, 1, 5)) * 1e-3 * np.abs(TS)[None],
             dt1=rng.normal(size=(NT, n)) * 1e-3 * 40.0)
    return y0, p, d


def _run(h, y0, p, d, **kw):
    x = C.prepare_device(h, y0, p, t0=0.0, t1=np.full(y0.shape[0], 40.0), rtol=1e-6, atol=1e-10, order="cosmo",
                         save_times=TS, srctab=SROW, live=LIVE[0], **d)
    return C.run(h, x, **kw)


@pytest.fixture(scope="module")
def builds():
    return C.build(_robertson, D, P, **KW), C.build(_robertson, D, P, trace=True, **KW)


def _attempts(trc, j, M):
    """The trace's attempts of trajectory j. The trace is an FFI result buffer that nothing initialises: every attempt
    writes rows 0-4, row 11 (its MXCSR on x86-64 host builds, -1 elsewhere) and y, y_new, err; only an accepted
    attempt writes tn, the save pointers (rows 5-10) and the tangent rows. So those rows are read only when keep is
    set (a rejected attempt's rows may hold anything, NaN included, e.g. freed memory in a long process)."""
    W = cg.trace_width(D, NT)
    cnt = int(trc[0, j])
    out = []
    for m in range(min(cnt, M)):
        r = lambda k, n=1: trc[1 + m * W + k:1 + m * W + k + n, j] if n > 1 else trc[1 + m * W + k, j]  # noqa: E731
        x = dict(t=r(0), h=r(1), e=r(2), ok=int(r(3)), keep=int(r(4)), csr=int(r(11)), y=r(12, D).copy(),
                 ynew=r(12 + D, D).copy(), err=r(12 + 2 * D, D).copy())
        if x["keep"]:
            x.update(tn=r(5), ptr0=int(r(6)), ptr1=int(r(7)), pend0=int(r(8)), pend0_1=int(r(9)), pend1=int(r(10)))
            b = 12 + 3 * D
            x["yd_in"] = np.stack([r(b + k * (2 * D + 1), D) for k in range(NT)])
            x["yd_out"] = np.stack([r(b + k * (2 * D + 1) + D, D) for k in range(NT)])
            x["tcode"] = [int(r(b + k * (2 * D + 1) + 2 * D)) for k in range(NT)]
        out.append(x)
    return cnt, out


def _poison(trc, M):
    """A copy of the trace with every row the kernel does not promise to write set to NaN: for a rejected attempt
    rows 5-10 and the tangent rows, and every attempt past the count or past M."""
    W = cg.trace_width(D, NT)
    p = np.array(trc, dtype=np.float64, copy=True)
    b = 12 + 3 * D
    for j in range(p.shape[1]):
        cnt = int(p[0, j])
        for m in range(M):
            base = 1 + m * W
            if m >= cnt:
                p[base:base + W, j] = np.nan
            elif int(p[base + 4, j]) == 0:
                p[base + 5:base + 11, j] = np.nan
                p[base + b:base + W, j] = np.nan
    return p


def test_trace_off_is_byte_identical(builds):
    h0, ht = builds
    assert "GS_TRACE" not in h0.gen.source and "#define GS_TRACE 1" in ht.gen.source
    src = ht.gen.source
    for old, new in cg._TRACE_EDITS:
        assert src.count(new) == 1
        src = src.replace(new, old)
    assert src == h0.gen.source
    assert ht.gen.dt_mode == "trace" and h0.gen.dt_mode == ""


def test_trace_outputs_bitwise_complete_and_chained(builds):
    h0, ht = builds
    y0, p, d = _case()
    M = 4000
    o0 = [np.asarray(a) for a in _run(h0, y0, p, d, max_steps=20000)]
    ot = _run(ht, y0, p, d, max_steps=20000, max_rec=M)
    trc = np.asarray(ot[-1]["trace"])
    ot = [np.asarray(a) for a in ot[:-1]]
    for i, (a, b) in enumerate(zip(o0, ot)):
        np.testing.assert_array_equal(a, b, err_msg=f"output {i}")
    assert trc.shape == (1 + M * cg.trace_width(D, NT), y0.shape[0])
    na, nr = o0[1], o0[2]
    for j in range(y0.shape[0]):
        cnt, at = _attempts(trc, j, M)
        assert cnt == int(na[j] + nr[j]) and len(at) == cnt
        np.testing.assert_array_equal(at[0]["y"], y0[j])
        assert at[0]["t"] == 0.0
        last = None
        for m in range(1, cnt):
            a, b = at[m - 1], at[m]
            if a["keep"]:
                np.testing.assert_array_equal(b["y"], a["ynew"])
                assert b["t"] == a["tn"]
            else:
                np.testing.assert_array_equal(b["y"], a["y"])
                assert b["t"] == a["t"]
        for x in at:
            if x["keep"]:
                if last is not None:
                    np.testing.assert_array_equal(x["yd_in"], last["yd_out"])
                last = x
        np.testing.assert_array_equal(o0[0][:, j], last["ynew"])
        assert sum(x["keep"] for x in at) == int(na[j])


def test_step_saves_reproduces_every_attempt_bitwise(builds):
    h0, ht = builds
    y0, p, d = _case()
    M = 4000
    ot = _run(ht, y0, p, d, max_steps=20000, max_rec=M)
    trc = np.asarray(ot[-1]["trace"])
    S, dS = np.asarray(ot[4]), np.asarray(ot[6])          # (n, NSAVE, NSRC), (NT, n, NSAVE, NSRC)
    srowd = np.ascontiguousarray(np.transpose(np.reshape(d["dsrctab"], (NT, 5 * NSROW)), (1, 0))).ravel()
    tsd = np.ascontiguousarray(np.transpose(d["dsave_times"][:, 0, :], (1, 0))).ravel()
    n_cmp = n_saves = 0
    for j in range(y0.shape[0]):
        cnt, at = _attempts(trc, j, M)
        for x in at:
            acc = bool(x["keep"])
            r = C.step_saves(ht, x["y"], p[j], np.zeros(1), x["t"], x["h"], x["tn"] if acc else x["t"] + x["h"],
                             1e-6, 1e-10, yd=x["yd_in"] if acc else np.zeros((NT, D)), pd=d["dparams"][:, j, :],
                             tabd=np.zeros(1), ts=TS[0], srow=SROW[0], live=LIVE[0], tsd=tsd, srowd=srowd,
                             ptr0=x["ptr0"] if acc else 0, pend0=x["pend0"] if acc else 0,
                             pend1=x["pend1"] if acc else 0, accept=acc,
                             mxcsr=x["csr"] if x["csr"] >= 0 else None)
            assert r["mxcsr"] == x["csr"]                      # the recorded environment (-1 off x86-64 on both sides)
            np.testing.assert_array_equal(r["ynew"], x["ynew"])
            np.testing.assert_array_equal(r["err"], x["err"])
            assert r["enorm"] == x["e"] or (np.isnan(r["enorm"]) and np.isnan(x["e"]))
            assert r["ok"] == x["ok"] and bool(r["enorm"] < 1.0) == acc
            n_cmp += 1
            if acc:
                np.testing.assert_array_equal(r["ydn"], x["yd_out"])
                assert list(r["tcode"]) == x["tcode"]
                assert r["ptr"] == x["ptr1"] and r["pend0"] == x["pend0_1"]
                for s in range(x["ptr0"], x["ptr1"]):
                    np.testing.assert_array_equal(r["S"][s], S[j, s])
                    np.testing.assert_array_equal(r["dS"][:, s], dS[:, j, s])
                    n_saves += 1
                for s in range(x["pend0"], x["pend0_1"]):
                    np.testing.assert_array_equal(r["dS"][:, s], dS[:, j, s])
    assert n_cmp > 50 and n_saves >= 4 * y0.shape[0] - 1


def test_misuse():
    with pytest.raises(ValueError, match="trace"):
        C.build(_robertson, D, P, **dict(KW, controller="gradsolve", psi_guard=None, norm_idx=None), trace=True)
    with pytest.raises(ValueError, match="trace"):
        C.build(_robertson, D, P, **dict(KW, sources=None, live=False), trace=True)
    with pytest.raises(ValueError, match="trace"):
        C.build(_robertson, D, P, **dict(KW, cpu_threads=True), trace=True)
    h0 = C.build(_robertson, D, P, **KW)
    with pytest.raises(ValueError, match="step_saves"):
        C.step_saves(h0, np.zeros(D), np.zeros(P), np.zeros(1), 0.0, 0.1, 0.1, 1e-6, 1e-10, yd=np.zeros((NT, D)),
                     pd=np.zeros((NT, P)), tabd=np.zeros(1), ts=TS[0], srow=SROW[0], live=LIVE[0],
                     tsd=np.zeros(5 * NT), srowd=np.zeros(5 * NSROW * NT), ptr0=0, pend0=0, pend1=0)


def test_parser_reads_no_unwritten_row(builds):
    """The trace buffer is not initialised (an FFI result): a rejected attempt leaves rows 5-11 and its tangent rows
    as the allocator gave them (NaN after freed memory, in a long full-suite process). The parser, the chain checks
    and step_saves' comparison must give the same result on a copy with every such row set to NaN."""
    _, ht = builds
    y0, p, d = _case()
    M = 4000
    ot = _run(ht, y0, p, d, max_steps=20000, max_rec=M)
    trc = np.asarray(ot[-1]["trace"])
    pois = _poison(trc, M)
    n_rej = 0
    for j in range(y0.shape[0]):
        c0, a0 = _attempts(trc, j, M)
        c1, a1 = _attempts(pois, j, M)
        assert c0 == c1 and len(a0) == len(a1)
        for x0, x1 in zip(a0, a1):
            assert set(x0) == set(x1)
            for k in x0:
                np.testing.assert_array_equal(np.asarray(x0[k]), np.asarray(x1[k]), err_msg=k)
            n_rej += 1 - x0["keep"]
    assert n_rej > 0                                     # the case has rejected attempts, so the poison mattered
    with pytest.raises(ValueError, match="NaN"):         # the unguarded form of the reader fails on the poisoned copy
        W = cg.trace_width(D, NT)
        m = next(m for m in range(int(pois[0, 0])) if int(pois[1 + m * W + 4, 0]) == 0)
        int(pois[1 + m * W + 6, 0])


def test_trace_records_the_floating_point_environment(builds):
    """Row 11 holds each attempt's MXCSR on x86-64 host builds (-1 elsewhere), the same for every attempt of one call;
    step_saves runs under a given MXCSR and restores the caller's (x86-64), and reports -1 off x86-64."""
    import platform
    _, ht = builds
    y0, p, d = _case()
    M = 4000
    trc = np.asarray(_run(ht, y0, p, d, max_steps=20000, max_rec=M)[-1]["trace"])
    csrs = {x["csr"] for j in range(y0.shape[0]) for x in _attempts(trc, j, M)[1]}
    assert len(csrs) == 1
    csr = csrs.pop()
    if platform.machine() in ("x86_64", "AMD64"):
        assert csr >= 0
        x = _attempts(trc, 0, M)[1][0]
        kw = dict(yd=np.zeros((NT, D)), pd=d["dparams"][:, 0, :], tabd=np.zeros(1), ts=TS[0], srow=SROW[0], live=LIVE[0],
                  tsd=np.zeros(5 * NT), srowd=np.zeros(5 * NSROW * NT), ptr0=0, pend0=0, pend1=0, accept=False)
        before = C.step_saves(ht, x["y"], p[0], np.zeros(1), x["t"], x["h"], x["t"] + x["h"], 1e-6, 1e-10, **kw)["mxcsr"]
        forced = C.step_saves(ht, x["y"], p[0], np.zeros(1), x["t"], x["h"], x["t"] + x["h"], 1e-6, 1e-10,
                              mxcsr=before | 0x8040, **kw)["mxcsr"]
        after = C.step_saves(ht, x["y"], p[0], np.zeros(1), x["t"], x["h"], x["t"] + x["h"], 1e-6, 1e-10, **kw)["mxcsr"]
        assert forced == before | 0x8040 and after == before        # FTZ and DAZ set inside, the caller's restored
    else:
        assert csr == -1

