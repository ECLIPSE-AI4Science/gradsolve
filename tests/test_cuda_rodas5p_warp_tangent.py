"""layout="warp" with tangents (opt-in): one warp per trajectory carries the primal once and all NT directions.

CPU builds run the warp phases as a host emulation. Checks: warp_field="code" (field_dot on lanes) equals the
per-thread tangent build bitwise (every output: y_final, counts, statuses, S, dyf, dS, tangent statuses) with saves,
a live mask, moving save times and t1, both controllers, NT 1 / 2 / 4, float32 dS storage, no saves, and the edge
cases (a save before t0, max_steps exhausted, zero steps with t1dot != 0, tangents at the floor); warp_field="matvec"
(J(t_i) Yd_i + Jd(t_i) Y_i) agrees to round-off; the forward warp source is unchanged by the tangent support.
D = 40 > 32 exercises the second component per lane. The card itself is not tested here (no nvcc).
"""
from __future__ import annotations

import shutil

import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import _rodas5p_codegen as _cg
from gradsolve.cuda import cuda_rodas5p as C

pytestmark = pytest.mark.skipif(not (shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")),
                                reason="no host C++ compiler on PATH")

D = 40


def _lin(t, y, p):
    """Tridiagonal y' = A(t) y with a stiff diagonal: homogeneous linear in y, time-dependent coefficients."""
    i = jnp.arange(D, dtype=jnp.float64)
    d = -(p[0] * (1.0 + 0.5 * jnp.sin(t))) * (i + 1.0)
    lo = jnp.concatenate([jnp.zeros(1), (p[1] * jnp.exp(-0.1 * t)) * y[:-1]])
    hi = jnp.concatenate([(p[2] / (1.0 + t)) * y[1:], jnp.zeros(1)])
    return d * y + lo + hi


def _src(t, y, p, s):
    return jnp.stack([y[0] * s[0], y[5] + y[39] * s[1], y[33] - y[2] * t])


_GRAVITAX = dict(controller="gravitax", norm_idx=tuple(range(6)), psi_guard=(0.001, 1, 38),
                 residual_check="normwise_cheap", lu_reciprocal=True)


def _case(nt, *, saves=True, scale=1.0, seed=29112026):
    rng = np.random.default_rng(seed)
    n = 7
    y0 = rng.uniform(0.5, 1.5, size=(n, D))
    params = np.stack([rng.uniform(20.0, 200.0, n), rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.5, n)], 1)
    ts = np.concatenate([[0.0], np.linspace(0.05, 2.0, 23)])          # a save at t0 and 23 later ones
    srctab = np.stack([np.linspace(1.0, 2.0, ts.size), np.linspace(-1.0, 1.0, ts.size)], 1).reshape(1, -1)
    live = (np.arange(ts.size) % 5 != 3).astype(np.int32)[None, :]    # some dead saves
    dts = np.zeros((nt, 1, ts.size))
    dts[:, :, 1:] = rng.normal(size=(nt, 1, ts.size - 1)) * 1e-3
    tan = dict(dparams=rng.normal(size=(nt, n, 3)) * params[None], dy0=rng.normal(size=(nt, n, D)) * 1e-2,
               dt1=rng.normal(size=(nt, n)) * 1e-2)
    if saves:
        tan.update(dsrctab=rng.normal(size=(nt, 1, srctab.size)), dsave_times=dts)
    tan = {k: v * scale for k, v in tan.items()}
    return dict(n=n, y0=y0, params=params, ts=ts, srctab=srctab, live=live, tan=tan)


def _run(h, c, *, t0=0.0, t1=2.0, max_steps=20000):
    kw = dict(t0=t0, t1=t1, rtol=1e-6, atol=1e-9, **{k: jnp.asarray(v) for k, v in c["tan"].items()})
    if h.gen.nsrc:
        kw.update(save_times=jnp.asarray(c["ts"][None, :]), srctab=jnp.asarray(c["srctab"]),
                  group=jnp.zeros(c["n"], jnp.int32))
        if h.gen.live:
            kw["live"] = jnp.asarray(c["live"])
    inp = C.prepare_device(h, jnp.asarray(c["y0"]), jnp.asarray(c["params"]), **kw)
    return [np.asarray(x) for x in C.run(h, inp, max_steps=max_steps, block=32)]


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.dtype == y.dtype and x.shape == y.shape
        assert np.array_equal(x, y, equal_nan=True)


def _pair(nt, field="code", saves=True, **kw):
    base = dict(device="cpu", tangents=nt, **kw)
    if saves:
        base.update(sources=_src, src_row=2, live=True)
    return C.build(_lin, D, 3, 0, **base), C.build(_lin, D, 3, 0, layout="warp", warp_field=field, **base)


@pytest.mark.parametrize("ctrl,nt", [("gravitax", 3), ("gradsolve", 2), ("gravitax", 1), ("gradsolve", 4)])
def test_warp_code_tangent_bitwise_equal_to_per_thread(ctrl, nt):
    h0, hw = _pair(nt, **(_GRAVITAX if ctrl == "gravitax" else dict(residual_check="componentwise")))
    assert "#define GS_NT_SHARED 1" in hw.source and "gswt_step" in hw.source and "struct WarpStepper" not in hw.source
    c = _case(nt)
    r0, rw = _run(h0, c), _run(hw, c)
    assert np.all(r0[3] == 0) and np.all(r0[7] == 0) and r0[1].min() > 5
    dead = c["live"][0] == 0
    assert np.all(r0[6][:, :, dead, :] == 0) and np.any(r0[6] != 0)
    _same(rw, r0)


def test_warp_code_tangent_bitwise_edge_cases():
    h0, hw = _pair(3, **_GRAVITAX)
    c = _case(3)
    for kw in (dict(t0=0.02),                 # a save before t0: NaN, status 4
               dict(max_steps=30),            # max_steps exhausted: unreached saves NaN, no t1 term
               dict(max_steps=0),             # no step: the t0 saves' tangents NaN
               dict(t0=2.0)):                 # zero steps with t1dot != 0: tangent status 3
        r0, rw = _run(h0, c, **kw), _run(hw, c, **kw)
        _same(rw, r0)
    assert np.all(r0[7] == 3)
    cs = _case(3, scale=1e-300)               # tangents at the floor: tangent status 4
    r0, rw = _run(h0, cs), _run(hw, cs)
    assert np.all(r0[7] == 4)
    _same(rw, r0)


def test_warp_code_tangent_bitwise_without_saves_and_float32_ds():
    h0, hw = _pair(3, saves=False, **_GRAVITAX)
    c = _case(3, saves=False)
    _same(_run(hw, c), _run(h0, c))
    h0, hw = _pair(2, src_dtype="float32", residual_check="componentwise", dense_prune=False)
    c = _case(2)
    r0, rw = _run(h0, c), _run(hw, c)
    assert r0[6].dtype == np.float32
    _same(rw, r0)


@pytest.mark.parametrize("ctrl,nt", [("gravitax", 3), ("gradsolve", 6)])
def test_warp_matvec_tangent_matches_to_round_off(ctrl, nt):
    h0, hw = _pair(nt, field="matvec", **(_GRAVITAX if ctrl == "gravitax" else dict(residual_check="componentwise")))
    assert "#define GSW_MATVEC 1" in hw.source and "Jd[GSW_NCT][GS_NT][NNZ_M]" in hw.source
    c = _case(nt)
    r0, rw = _run(h0, c), _run(hw, c)
    assert np.all(rw[3] == 0) and np.all(rw[7] == 0)
    assert np.abs(rw[1].astype(int) - r0[1]).max() <= 2 and np.abs(rw[2].astype(int) - r0[2]).max() <= 2
    for x0, x in ((r0[4], rw[4]), *((r0[6][k], rw[6][k]) for k in range(nt))):   # S, dS: per (trajectory, channel) peak
        pk = np.max(np.abs(x0), axis=1, keepdims=True)
        assert np.max(np.abs(x - x0) / np.where(pk > 0, pk, 1)) < 1e-6
    pk = np.max(np.abs(r0[5]), axis=-1, keepdims=True)
    assert np.max(np.abs(rw[5] - r0[5]) / pk) < 1e-6


def test_forward_warp_source_unchanged_by_tangent_support():
    pieces = _cg.pieces_from_jax(_lin, D, 3, 0)
    saves = _cg.save_pieces_from_jax(_src, D, 3, 2)
    g = _cg.generate(pieces, D, 3, 0, layout="warp", warp_field="matvec", warp_linear=True, saves=saves)
    assert "gswt_" not in g.source and "struct WarpStepper" in g.source
    assert g.source.count("static const char* gsw_launch_setup(") == 1
    gt = _cg.generate(pieces, D, 3, 0, layout="warp", warp_field="code", saves=saves, tangents=2,
                      tan_pieces=_cg.tangent_pieces_from_jax(_lin, D, 3, 0, pieces),
                      save_tan_pieces=_cg.save_tangent_pieces_from_jax(_src, D, 3, 2))
    assert gt.source.count("static const char* gsw_launch_setup(") == 1 and "gsw_smem_set" not in gt.source
    assert "gsw_launch_report(e, grid, bs, gsw_smem)" in gt.source and "GSWT_FD_DECL void field_dot(" in gt.source
    assert "#define GS_NT_SHARED 1" not in g.source
