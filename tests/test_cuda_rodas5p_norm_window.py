"""Build option norm_window (extra error-norm states with a time window), CPU builds.

* norm_window=None leaves every build's source byte-identical: the keys of six builds recorded on rc-engine 573384a7 before
  the option was written (plus test_cuda_rodas5p_psi_until's sha256 records, which also still hold).
* Misuse raises ValueError naming norm_window.
* A host transcription of the norm (norm states, guard, window states q = WT e / sc with WT = 1 / (1 + (t / T)^n) and
  sc = atol w + max(|y|, |ynew|) rtol, as GRAVITAX's JAX lane), checked attempt by attempt on trace builds, smooth (n 8) and
  hard (n 0) windows, with and without psi_until.
* Forward per-thread and warp builds run with the option; info and lane key.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import _rodas5p_codegen as cg
from gradsolve.cuda import cuda_rodas5p as C
from tests._rodas5p_helpers import _CXX, _ROBER_K, NT, _robertson  # noqa: F401
from tests.test_cuda_rodas5p_trace import KW as TRACE_KW
from tests.test_cuda_rodas5p_trace import _attempts, _case, _run

pytestmark = pytest.mark.skipif(_CXX is None, reason="no host C++ compiler on PATH")


def _f8(t, y, p, tab):
    k = p[0]
    return jnp.stack([-k * y[0] + tab[0] * y[1] * jnp.cos(t), k * y[0] - y[1] + 0.1 * y[7], -y[2] + 0.2 * y[0] * y[1],
                      -0.5 * y[3] + y[2], -y[4] * (1.0 + tab[1]) + y[3], -2.0 * y[5] + y[4] * jnp.sin(t),
                      -k * k * y[6] + y[5], -y[7] + 0.3 * y[6]])


def _src8(t, y, p, s):
    return jnp.stack([y[0] * s[0] + y[5], y[6] + s[1] * t, y[1] * y[2]])


_BASE8 = dict(controller="gravitax", norm_idx=(0, 1, 2, 3), psi_guard=(0.001, 6, 7), atol_weight={2: 10.0}, device="cpu",
              lu_reciprocal=True)
_KEYS_RC = {"fwd_saves_psi":"ad39289d742a6296","fwd_plain":"58553a466cfb0af4","tan_psi":"bab10160d143ce83","tan_tk":"451f60690bb6b8a4","warp_code":"229b5aca85fab832","gradsolve":"de16a705ca8d37f2"}
_BUILDS8 = {
    "fwd_saves_psi": dict(_BASE8, psi_until=5.0, sources=_src8, src_row=2, live=True),
    "fwd_plain": dict(_BASE8),
    "tan_psi": dict(_BASE8, psi_until=5.0, sources=_src8, src_row=2, live=True, tangents=3),
    "tan_tk": dict(_BASE8, sources=_src8, src_row=2, live=True, tangents=3, tan_check="off", fuse_start=True),
    "warp_code": dict(_BASE8, psi_until=5.0, sources=_src8, src_row=2, live=True, layout="warp", warp_field="code"),
    "gradsolve": dict(controller="gradsolve", device="cpu"),
}


@pytest.mark.parametrize("name", list(_KEYS_RC))
def test_default_sources_byte_identical_to_rc(name):
    h = C.build(_f8, 8, 2, 4, **_BUILDS8[name])
    assert h.gen.key == _KEYS_RC[name]
    assert "norm_window" not in h.gen.info and "norm_window" not in h.build_info


@pytest.mark.parametrize("bad", [
    dict(controller="gradsolve", norm_window=((2,), 1.0, 8)),
    dict(controller="gravitax", norm_window=((2,), 1.0, 8)),                                  # no explicit norm_idx
    dict(controller="gravitax", norm_idx=(0, 1), norm_window=((1, 2), 1.0, 8)),             # overlap
    dict(controller="gravitax", norm_idx=(0, 1), norm_window=((2,), 0.0, 8)),
    dict(controller="gravitax", norm_idx=(0, 1), norm_window=((2,), float("inf"), 8)),
    dict(controller="gravitax", norm_idx=(0, 1), norm_window=((2,), 1.0, -1)),
    dict(controller="gravitax", norm_idx=(0, 1), norm_window=((3,), 1.0, 8)),               # out of range (D 3)
    dict(controller="gravitax", norm_idx=(0, 1), norm_window=((2,), 1.0)),
    dict(controller="gravitax", norm_idx=(0, 1), norm_window=((2,), 1.0, 8, (1.0, 2.0))),
])
def test_norm_window_misuse_raises(bad):
    with pytest.raises(ValueError, match="norm_window"):
        cg.generate(cg.pieces_robertson_stub(), 3, 3, 0, **bad)
    with pytest.raises(ValueError, match="norm_window"):
        C.build(_robertson, 3, 3, device="cpu", pieces=cg.pieces_robertson_stub(), **bad)


def _host_norm(att, p0, rtol, atol, nidx, guard, win, T_psi=None):
    """Python transcription of the specification: norm states, the window states with w(t), the guard term; the divisor
    len(nidx) (+1 with the guard)."""
    err = np.where(np.isnan(att["err"]), np.inf, att["err"])
    y1c = att["y"] if bool(np.any(np.isnan(att["ynew"]))) else att["ynew"]
    s2 = 0.0
    for i in nidx:
        s2 += (err[i] / (atol + max(abs(att["y"][i]), abs(y1c[i])) * rtol)) ** 2
    widx, T, n, ww = win
    w = (1.0 if att["t"] < T else 0.0) if n == 0 else 1.0 / (1.0 + (att["t"] / T) ** n)
    for i, wa in zip(widx, ww):                      # q = WT * e / sc, sc with fmax(|y|, |ynew|) (GRAVITAX's JAX lane)
        s2 += (w * err[i] / (atol * wa + np.fmax(abs(att["y"][i]), abs(att["ynew"][i])) * rtol)) ** 2
    coef, ig, ir = guard
    if T_psi is None or att["t"] < T_psi:
        extra = coef * abs(err[ig] + err[ir]) / ((2.0 * p0 * p0) * rtol)
        return np.sqrt((s2 + extra * extra) / (len(nidx) + 1))
    if not (np.isfinite(att["err"][ig]) and np.isfinite(att["err"][ir])):
        return np.inf
    return np.sqrt(s2 / len(nidx))


@pytest.mark.parametrize("win,T_psi", [(((2,), 2.0, 8.0, (10.0,)), None), (((2,), 2.0, 0.0, (1.0,)), None),
                                       (((2,), 5.0, 4.0, (1.0,)), 2.0)], ids=["smooth", "hard", "smooth_psi_until"])
def test_norm_matches_transcription(win, T_psi):
    kw = dict(TRACE_KW, norm_idx=(0, 1))
    nw = (win[0], win[1], win[2], dict(zip(win[0], win[3])))
    h = C.build(_robertson, 3, 3, trace=True, norm_window=nw, **({"psi_until": T_psi} if T_psi else {}), **kw)
    assert "real atol, real t)" in h.source and h.gen.info["norm_window"]["T"] == win[1]
    y0, p, d = _case()
    M = 6000
    trc = np.asarray(_run(h, y0, p, d, max_steps=20000, max_rec=M)[-1]["trace"])
    before = after = 0
    for j in range(y0.shape[0]):
        cnt, at = _attempts(trc, j, M)
        assert cnt <= M
        for a in at:
            if not a["ok"]:
                continue
            want = _host_norm(a, p[j, 0], 1e-6, 1e-10, (0, 1), (0.001, 0, 1), win, T_psi)
            np.testing.assert_allclose(a["e"], want, rtol=1e-12, atol=0.0)
            before += a["t"] < win[1]
            after += a["t"] >= win[1]
    assert before >= 5 and after >= 5


def test_window_changes_steps_and_runs_forward_and_warp():
    win = ((5,), 3.0, 8.0)
    y0 = np.tile(np.linspace(0.5, 1.2, 8), (4, 1))
    p = np.tile([0.7, 0.3], (4, 1))
    tab = np.array([[0.2, 0.1, 0.0, 0.0]])
    kw = dict(t0=0.0, t1=np.full(4, 10.0), rtol=1e-6, atol=1e-10, tab=tab)
    for extra in (dict(), dict(layout="warp", warp_field="code")):
        b = dict(_BASE8, psi_until=5.0, **extra)
        h0, h1 = C.build(_f8, 8, 2, 4, **b), C.build(_f8, 8, 2, 4, norm_window=win, **b)
        o0, o1 = C.run(h0, C.prepare_device(h0, y0, p, **kw)), C.run(h1, C.prepare_device(h1, y0, p, **kw))
        assert np.all(np.asarray(o0[3]) == 0) and np.all(np.asarray(o1[3]) == 0)
        assert int(np.asarray(o1[1]).sum() + np.asarray(o1[2]).sum()) >= int(np.asarray(o0[1]).sum() + np.asarray(o0[2]).sum())
        assert h1.build_info["norm_window"] == dict(idx=[5], T=3.0, n=8.0, w=[1.0]) and h1.lane is None
