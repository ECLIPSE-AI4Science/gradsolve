"""cuda_rodas5p precision="float32" (opt-in): the CPU build solves Robertson in single
precision close to the float64 build, returns float32 outputs, and refuses the options it does not cover."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from gradsolve.cuda import _rodas5p_codegen as cg  # noqa: E402
from gradsolve.cuda import cuda_rodas5p as C  # noqa: E402


def _rob(t, y, p):
    return jnp.array([-p[0] * y[0] + p[2] * y[1] * y[2],
                      p[0] * y[0] - p[1] * y[1] ** 2 - p[2] * y[1] * y[2],
                      p[1] * y[1] ** 2])


def _src(t, y, p, s):
    return jnp.array([y[0] * s[0], y[1] + s[1], y[2]])


@pytest.mark.parametrize("controller", ["gradsolve", "gravitax"])
def test_float32_matches_float64_robertson(controller):
    n = 4
    y0 = np.tile([1.0, 0.0, 0.0], (n, 1))
    pp = np.tile([0.04, 3e7, 1e4], (n, 1)) * np.linspace(0.8, 1.2, n)[:, None]
    ts = np.array([1.0, 10.0, 40.0])
    out = {}
    for prec in ("float64", "float32"):
        h = C.build(_rob, 3, 3, 0, controller=controller, device="cpu", precision=prec,
                    sources=_src, src_row=2)
        inp = C.prepare_device(h, jnp.asarray(y0), jnp.asarray(pp), t0=0.0, t1=40.0, rtol=1e-5,
                               atol=1e-9, dt0=1e-6, save_times=ts, srctab=np.ones((1, 6)))
        yf, na, nr, st, S = h.run(inp, max_steps=20000)
        assert np.all(np.asarray(st) == 0)
        want = jnp.float32 if prec == "float32" else jnp.float64
        assert yf.dtype == want and S.dtype == want and h.real_dtype == want
        out[prec] = (np.asarray(yf, np.float64), np.asarray(S, np.float64))
    assert np.max(np.abs(out["float32"][0] / out["float64"][0] - 1)) < 1e-4
    assert np.max(np.abs(out["float32"][1] / out["float64"][1] - 1)) < 1e-4


def test_float32_source_has_no_double_literal():
    h = C.build(_rob, 3, 3, 0, controller="gravitax", device="cpu", precision="float32", sources="copy")
    src = h.source.split("#ifdef GRADSOLVE_HOST_MAIN")[0]
    assert "typedef float real;" in src and "ffi::F64" not in src
    assert not cg._F32_LIT.search(src), cg._F32_LIT.search(src)


@pytest.mark.parametrize("kw", [dict(tangents=1, sources="copy"), dict(tangents=1, live=True, sources="copy"),
                                dict(src_dtype="float32", sources="copy"),
                                dict(reuse_buffers=True)])
def test_float32_refusals(kw):
    with pytest.raises((NotImplementedError, ValueError)):
        C.build(_rob, 3, 3, 0, controller="gravitax", device="cpu", precision="float32", **kw)


def test_float32_cpu_test_entries_refuse():
    h = C.build(_rob, 3, 3, 0, device="cpu", precision="float32")
    with pytest.raises(NotImplementedError):
        C.step(h, [1.0, 0.0, 0.0], [0.04, 3e7, 1e4], 0.0, 1e-3, rtol=1e-5, atol=1e-9)


# ---- layout="warp" with precision="float32" ----
DW = 40


def _lin(t, y, p):
    i = jnp.arange(DW, dtype=jnp.float64)
    d = -(p[0] * (1.0 + 0.5 * jnp.sin(t))) * (i + 1.0)
    lo = jnp.concatenate([jnp.zeros(1), (p[1] * jnp.exp(-0.1 * t)) * y[:-1]])
    hi = jnp.concatenate([(p[2] / (1.0 + t)) * y[1:], jnp.zeros(1)])
    return d * y + lo + hi


def _srcw(t, y, p, s):
    return jnp.stack([y[0] * s[0], y[5] + y[39] * s[1], y[33] - y[2] * t])


def _runw(h):
    rng = np.random.default_rng(29112026)
    n = 5
    y0 = rng.uniform(0.5, 1.5, size=(n, DW))
    pp = np.stack([rng.uniform(20.0, 200.0, n), rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.5, n)], 1)
    ts = np.linspace(0.05, 2.0, 12)[None, :]
    st = np.stack([np.linspace(1.0, 2.0, 12), np.linspace(-1.0, 1.0, 12)], 1).reshape(1, -1)
    inp = C.prepare(h, y0, pp, t0=0.0, t1=2.0, rtol=1e-5, atol=1e-8, save_times=ts, srctab=st,
                    group=np.zeros(n, np.int32))
    return [np.asarray(x) for x in C.run(h, inp, max_steps=20000, block=32)]


@pytest.mark.parametrize("controller", ["gradsolve", "gravitax"])
def test_float32_warp_code_bitwise_equal_to_float32_per_thread(controller):
    kw = dict(sources=_srcw, src_row=2, device="cpu", residual_check="componentwise", controller=controller,
              precision="float32")
    h0 = C.build(_lin, DW, 3, 0, **kw)
    hw = C.build(_lin, DW, 3, 0, layout="warp", warp_field="code", **kw)
    assert "sh->rs)" in hw.source and "GS_F32_RFLOOR" in hw.source
    r0, rw = _runw(h0), _runw(hw)
    assert np.all(r0[3] == 0) and r0[0].dtype == np.float32
    for x, y in zip(rw, r0):
        assert np.array_equal(x, y, equal_nan=True)


def test_float32_warp_matvec_matches_float32_per_thread():
    kw = dict(sources=_srcw, src_row=2, device="cpu", residual_check="componentwise", controller="gravitax",
              precision="float32")
    r0 = _runw(C.build(_lin, DW, 3, 0, **kw))
    rw = _runw(C.build(_lin, DW, 3, 0, layout="warp", **kw))     # warp_field="matvec"
    assert np.all(rw[3] == 0) and rw[4].dtype == np.float32
    assert np.abs(rw[1].astype(int) - r0[1]).max() <= 2
    S0, S = r0[4].astype(np.float64), rw[4].astype(np.float64)
    assert np.max(np.abs(S - S0) / np.max(np.abs(S0), axis=(0, 1), keepdims=True)) < 1e-5


# ---- the massless C_l build's options in float32: live mask, psi_until, atol weight, normwise_cheap,
# ---- dense_prune, lu_reciprocal ----
CL_KW = dict(sources=_srcw, src_row=2, device="cpu", controller="gravitax", norm_idx=tuple(range(6)),
             psi_guard=(0.001, 1, 38), psi_until=1.0, atol_weight={4: 1000.0, 5: 1000.0},
             residual_check="normwise_cheap", dense_prune=True, lu_reciprocal=True)
NS = 24


def _runl(h, live=None):
    """The C_l-shaped toy run: 5 trajectories, NS saves (one at t0), a live mask with dead saves (or None)."""
    rng = np.random.default_rng(29112026)
    n = 5
    y0 = rng.uniform(0.5, 1.5, size=(n, DW))
    pp = np.stack([rng.uniform(20.0, 200.0, n), rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.5, n)], 1)
    ts = np.concatenate([[0.0], np.linspace(0.05, 2.0, NS - 1)])[None, :]
    st = np.stack([np.linspace(1.0, 2.0, NS), np.linspace(-1.0, 1.0, NS)], 1).reshape(1, -1)
    kw = dict(t0=0.0, t1=2.0, rtol=1e-5, atol=1e-8, save_times=jnp.asarray(ts), srctab=jnp.asarray(st),
              group=jnp.zeros(n, jnp.int32))
    if live is not None:
        kw["live"] = jnp.asarray(live, jnp.int32)
    inp = C.prepare_device(h, jnp.asarray(y0), jnp.asarray(pp), **kw)
    return [np.asarray(x) for x in C.run(h, inp, max_steps=20000, block=32)]


LIVE = (np.arange(NS) % 5 != 3).astype(np.int32)[None, :]            # every fifth save dead


def test_float32_live_cl_options_match_float64():
    r = {p: _runl(C.build(_lin, DW, 3, 0, live=True, precision=p, **CL_KW), LIVE) for p in ("float64", "float32")}
    r64, r32 = r["float64"], r["float32"]
    assert np.all(r64[3] == 0) and np.all(r32[3] == 0)
    assert r32[0].dtype == np.float32 and r32[4].dtype == np.float32 and r64[4].dtype == np.float64
    dead = LIVE[0] == 0
    assert np.all(r32[4][:, dead, :] == 0) and np.all(r64[4][:, dead, :] == 0)
    S64, S32 = r64[4], r32[4].astype(np.float64)
    pk = np.max(np.abs(S64), axis=1, keepdims=True)
    assert np.max(np.abs(S32 - S64) / pk) < 1e-5            # measured 5.2e-7
    assert np.max(np.abs(r32[0] - r64[0])) < 1e-8          # y_final has decayed below atol (1e-8)
    assert np.abs(r32[1].astype(int) - r64[1]).max() <= 3


def test_float32_live_all_live_bitwise_equal_to_float32_without_mask():
    ra = _runl(C.build(_lin, DW, 3, 0, live=True, precision="float32", **CL_KW), np.ones((1, NS), np.int32))
    rb = _runl(C.build(_lin, DW, 3, 0, precision="float32", **CL_KW))
    assert np.all(rb[3] == 0)
    for x, y in zip(ra, rb):
        assert np.array_equal(x, y, equal_nan=True)


def test_float32_live_warp_code_bitwise_and_matvec_close_to_per_thread():
    kw = dict(CL_KW, live=True, precision="float32")
    r0 = _runl(C.build(_lin, DW, 3, 0, **kw), LIVE)
    rc = _runl(C.build(_lin, DW, 3, 0, layout="warp", warp_field="code", **kw), LIVE)
    for x, y in zip(rc, r0):
        assert np.array_equal(x, y, equal_nan=True)
    rm = _runl(C.build(_lin, DW, 3, 0, layout="warp", warp_field="matvec", **kw), LIVE)
    assert np.all(rm[3] == 0) and np.all(rm[4][:, LIVE[0] == 0, :] == 0)
    assert np.abs(rm[1].astype(int) - r0[1]).max() <= 3
    S0, S = r0[4].astype(np.float64), rm[4].astype(np.float64)
    assert np.max(np.abs(S - S0) / np.max(np.abs(S0), axis=1, keepdims=True)) < 1e-4


def test_float32_live_keeps_the_float64_source():
    """The float32 change is Python-side: a float64 live build's text has no float32 trace and its
    real buffers stay F64."""
    h = C.build(_lin, DW, 3, 0, live=True, **CL_KW)
    assert "typedef double real;" in h.source and "#define GS_LIVE 1" in h.source and "GS_F32_RFLOOR" not in h.source
    assert h.precision == "float64" and h.real_dtype == jnp.float64


# ---- src_dtype="float32" with tangents: dS stored as float32, arithmetic float64 ----
def test_tangent_ds_float32_storage():
    def lin_tab(t, y, p, tab):
        i = jnp.arange(DW, dtype=jnp.float64)
        d = -(p[0] * (1.0 + 0.5 * jnp.sin(t)) * (1.0 + 0.1 * tab[0])) * (i + 1.0)
        lo = jnp.concatenate([jnp.zeros(1), (p[1] * jnp.exp(-0.1 * t) + 0.05 * tab[1]) * y[:-1]])
        hi = jnp.concatenate([(p[2] / (1.0 + t)) * y[1:], jnp.zeros(1)])
        return d * y + lo + hi
    nt, n = 3, 5
    rng = np.random.default_rng(30112027)
    y0 = rng.uniform(0.5, 1.5, size=(n, DW))
    pp = np.stack([rng.uniform(2.0, 20.0, n), rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.5, n)], 1)
    ts = np.concatenate([[0.0], np.linspace(0.05, 2.0, NS - 1)])[None, :]
    st = np.stack([np.linspace(1.0, 2.0, NS), np.linspace(-1.0, 1.0, NS)], 1).reshape(1, -1)
    dp = np.zeros((nt, n, 3))
    dp[0, :, 0] = 1.0
    dp[1, :, 1] = 1.0
    dtab = np.zeros((nt, 1, 2))
    dtab[2, 0, 0] = 1.0
    out = {}
    for sd in ("float64", "float32"):
        h = C.build(lin_tab, DW, 3, 2, sources=_srcw, src_row=2, device="cpu", controller="gravitax",
                    norm_idx=tuple(range(6)), psi_guard=(0.001, 1, 38), residual_check="normwise_cheap",
                    live=True, lu_reciprocal=True, tangents=nt, src_dtype=sd)
        inp = C.prepare_device(h, jnp.asarray(y0), jnp.asarray(pp), t0=0.0, t1=2.0, rtol=1e-6, atol=1e-9,
                               save_times=jnp.asarray(ts), srctab=jnp.asarray(st), tab=jnp.array([[0.3, -0.2]]),
                               group=jnp.zeros(n, jnp.int32), live=jnp.asarray(LIVE), dparams=jnp.asarray(dp),
                               dtab=jnp.asarray(dtab))
        out[sd] = [np.asarray(x) for x in C.run(h, inp, max_steps=20000, block=32)]
    a, b = out["float64"], out["float32"]
    assert b[4].dtype == np.float32 and b[6].dtype == np.float32 and b[0].dtype == np.float64
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[3], b[3])   # same steps
    assert np.array_equal(a[5], b[5])                                     # dyf: float64, bitwise
    np.testing.assert_array_equal(b[4], a[4].astype(np.float32))         # S: the float64 values, rounded at the store
    np.testing.assert_array_equal(b[6], a[6].astype(np.float32))         # dS: likewise
