"""gradsolve.cuda.onelaunch (opt-in): two cuda_rodas5p builds and a remap in one kernel launch.

CPU builds against the two-launch chain they replace (launch 1 to t1, the remap, launch 2 from t1, merge rule
t_save <= t1 from launch 1): phase 1's step counts, statuses and saves bitwise those of launch 1; the in-kernel remap
equal to the JAX remap to round-off; phase 2 bitwise a launch 2 started from the one launch's own remapped state;
non-switching trajectories bitwise launch 1 alone. Per-thread float64, float32 phases (remap in float64 between them)
and the warp layout (host emulation). The caller and SoA save layouts and the schedule (order) do not change a bit.
The card itself is not tested here (no nvcc)."""
from __future__ import annotations

import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import cuda_rodas5p as C
from gradsolve.cuda import onelaunch as OL

pytestmark = pytest.mark.skipif(not (shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")),
                                reason="no host C++ compiler on PATH")

D1, D2, P, L = 40, 12, 3, 2


def _tri(n, t, y, p, tab, stiff):
    i = jnp.arange(n, dtype=jnp.float64)
    d = -(stiff * p[0] * tab[0] * (1.0 + 0.5 * jnp.sin(t))) * (i + 1.0)
    lo = jnp.concatenate([jnp.zeros(1), (p[1] * tab[1] * jnp.exp(-0.1 * t)) * y[:-1]])
    hi = jnp.concatenate([(p[2] / (1.0 + t)) * y[1:], jnp.zeros(1)])
    return d * y + lo + hi


def f1(t, y, p, tab):
    return _tri(D1, t, y, p, tab, 1.0)


def f2(t, y, p, tab):
    return _tri(D2, t, y, p, tab, 0.3)


def remap(t, y, p, tab):
    return y[:D2] + (0.5 * tab[1]) * y[D2:2 * D2] + (0.1 * t) * y[2 * D2:3 * D2] * p[1]


def src(t, y, p, s):        # reads states below D2: the same formula serves both phases
    return jnp.stack([y[0] * s[0], y[5] + y[11] * s[1], y[3] - y[2] * t])


KW = dict(sources=src, src_row=2, device="cpu", controller="gravitax", residual_check="normwise_cheap", live=True,
          lu_reciprocal=True)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(30112026)
    n = 9
    y0 = rng.uniform(0.5, 1.5, size=(n, D1))
    k = rng.uniform(0.01, 1.0, n)
    params = np.stack([20.0 + 180.0 * k, rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.5, n)], 1)
    ts = np.concatenate([[0.0], np.linspace(0.05, 2.0, 23)])
    G = 2
    tsave = np.stack([ts, ts * 0.999])
    srctab = np.stack([np.stack([np.linspace(1.0, 2.0, ts.size), np.linspace(-1.0, 1.0, ts.size)], 1).reshape(-1)] * G)
    live = np.stack([(np.arange(ts.size) % 5 != 3), (np.arange(ts.size) % 7 != 2)]).astype(np.int32)
    tab = np.array([[1.0, 1.0], [1.3, 0.7]])
    group = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0], np.int32)
    tsw = np.array([np.inf, 0.7, 1.1, 0.33, ts[9], np.inf, 1.9, 0.12, 2.5])   # ts[9]: a switch exactly at a save
    return dict(y0=y0, params=params, tsave=tsave, srctab=srctab, live=live, tab=tab, group=group, tsw=tsw, n=n,
                t_end=2.0, rtol=1e-6, atol=1e-9)


def _builds(layout="thread", precision="float64"):
    kw = dict(KW, precision=precision)
    if layout == "warp":
        kw.update(layout="warp", warp_field="matvec")
    return C.build(f1, D1, P, L, **kw), C.build(f2, D2, P, L, **kw)


def _np(x):
    return np.asarray(x)


def _chain(h1, h2, d, y20_own, tol2=1.0):
    """The two-launch chain: launch 1 to t1 on every save, the JAX remap, launch 2 from y20_own (the one launch's own
    remap) where the trajectory switches; merge rule t_save <= t1 from launch 1."""
    t1 = np.minimum(d["tsw"], d["t_end"])
    common = dict(rtol=d["rtol"], atol=d["atol"], tab=jnp.asarray(d["tab"]), group=jnp.asarray(d["group"]),
                  save_times=jnp.asarray(d["tsave"]), srctab=jnp.asarray(d["srctab"]), live=jnp.asarray(d["live"]))
    i1 = C.prepare_device(h1, jnp.asarray(d["y0"]), jnp.asarray(d["params"]), t0=0.0, t1=jnp.asarray(t1), **common)
    yf1, na1, nr1, st1, S1 = (_np(x) for x in C.run(h1, i1, max_steps=20000, block=32)[:5])
    yf1 = yf1.astype(np.float64)
    tabg = d["tab"][d["group"]]
    y20_jax = np.asarray(jax.vmap(remap)(jnp.asarray(t1), jnp.asarray(yf1.T), jnp.asarray(d["params"]), jnp.asarray(tabg)))
    sw = t1 < d["t_end"]
    y2s = np.where(sw[:, None], y20_own, 1.0)               # non-switching rows: any finite start, never compared
    common2 = dict(common, rtol=d["rtol"] * tol2, atol=d["atol"] * tol2)       # launch 2 at the one launch's phase-2 tolerances
    i2 = C.prepare_device(h2, jnp.asarray(y2s), jnp.asarray(d["params"]), t0=jnp.asarray(t1), t1=d["t_end"], **common2)
    yf2, na2, nr2, st2, S2 = (_np(x) for x in C.run(h2, i2, max_steps=20000, block=32)[:5])
    own1 = d["tsave"][d["group"]] <= t1[:, None]            # (n, NS): launch 1 owns these saves
    S = np.where(own1[..., None] | ~sw[:, None, None], S1, S2)
    return dict(t1=t1, sw=sw, own1=own1, yf1=yf1, na1=na1, nr1=nr1, st1=st1, S1=S1, y20_jax=y20_jax, yf2=yf2, na2=na2,
                nr2=nr2, st2=st2, S2=S2, S=S)


def _one(h, d, **kw):
    inp = h.prepare(jnp.asarray(d["y0"]), jnp.asarray(d["params"]), t0=0.0, t_switch=jnp.asarray(d["tsw"]),
                    t_end=d["t_end"], rtol=d["rtol"], atol=d["atol"], tab=jnp.asarray(d["tab"]),
                    group=jnp.asarray(d["group"]), save_times=jnp.asarray(d["tsave"]), srctab=jnp.asarray(d["srctab"]),
                    live=jnp.asarray(d["live"]), order=kw.pop("order", "k"), t_stop2=kw.pop("t_stop2", None))
    return {k: _np(v) for k, v in h.run(inp, max_steps=20000, **kw).items()}


def _check_against_chain(h1, h2, d, o):
    c = _chain(h1, h2, d, o["y20"].T)
    sw = c["sw"]
    assert sw.sum() == 6 and (~sw).sum() == 3
    # phase 1 = launch 1 bit for bit: counts everywhere, statuses (0 where the chain's launch 1 returns 4)
    assert np.array_equal(o["n_acc1"], c["na1"]) and np.array_equal(o["n_rej1"], c["nr1"])
    assert np.all(c["st1"][sw] == 4) and np.all(c["st1"][~sw] == 0) and np.all(o["status1"] == 0)
    # saves owned by phase 1, and every save of a non-switching trajectory, bitwise launch 1's
    own = c["own1"] | ~sw[:, None]
    assert np.array_equal(o["S"][own], c["S1"][own], equal_nan=True)
    # the in-kernel remap: the JAX remap to round-off
    np.testing.assert_allclose(o["y20"].T[sw], c["y20_jax"][sw], rtol=1e-13, atol=0)
    assert np.all(np.isnan(o["y20"].T[~sw]))
    # phase 2 = launch 2 from the same remapped state, bit for bit; the merged S equals the chain's merge
    assert np.array_equal(o["n_acc2"][sw], c["na2"][sw]) and np.array_equal(o["n_rej2"][sw], c["nr2"][sw])
    assert np.all(c["st2"][sw] == 4)                 # launch 2: the saves before t1 lie outside its span
    assert np.all(o["status2"][sw] == 0) and np.all(o["status2"][~sw] == -1)
    assert np.array_equal(o["S"], c["S"], equal_nan=True)
    assert np.array_equal(o["yf"][:D2, sw], c["yf2"][:, sw].astype(np.float64))
    assert np.all(np.isnan(o["yf"][D2:, sw]))
    assert np.array_equal(o["yf"][:, ~sw], c["yf1"][:, ~sw])
    dead = d["live"][d["group"]] == 0
    assert np.all(o["S"][dead] == 0)
    return c


@pytest.mark.parametrize("layout,precision", [("thread", "float64"), ("thread", "float32"), ("warp", "float64")])
def test_one_launch_equals_the_chain(data, layout, precision):
    h1, h2 = _builds(layout, precision)
    oh = OL.build_onelaunch(h1, h2, remap)
    assert oh.layout == {"float32": "thread32", "float64": layout}[precision]
    o = _one(oh, data)
    assert o["S"].dtype == (np.float32 if precision == "float32" else np.float64)
    _check_against_chain(h1, h2, data, o)


def test_save_layouts_and_schedules_bitwise(data):
    h1, h2 = _builds()
    oh = OL.build_onelaunch(h1, h2, remap)
    a = _one(oh, data)
    b = _one(oh, data, s_layout="soa", order=None)
    n, ns, nsrc = a["S"].shape
    assert np.array_equal(b["S"].reshape(ns, nsrc, n).transpose(2, 0, 1), a["S"], equal_nan=True)
    rng = np.random.default_rng(1)
    sched = np.concatenate([rng.permutation(n), -np.ones(5, np.int64)])          # explicit schedule with idle slots
    c = _one(oh, data, order=jnp.asarray(sched, jnp.int32))
    for k in a:
        assert np.array_equal(a[k], c[k], equal_nan=True), k


def test_prepare_traces_under_jit(data):
    h1, h2 = _builds()
    oh = OL.build_onelaunch(h1, h2, remap)

    @jax.jit
    def go(y0, params, tsw):
        inp = oh.prepare(y0, params, t0=0.0, t_switch=tsw, t_end=data["t_end"], rtol=data["rtol"], atol=data["atol"],
                         tab=jnp.asarray(data["tab"]), group=jnp.asarray(data["group"]),
                         save_times=jnp.asarray(data["tsave"]), srctab=jnp.asarray(data["srctab"]),
                         live=jnp.asarray(data["live"]))
        return oh.run(inp, max_steps=20000)
    with jax.default_device(jax.devices("cpu")[0]):
        o = {k: _np(v) for k, v in go(jnp.asarray(data["y0"]), jnp.asarray(data["params"]), jnp.asarray(data["tsw"])).items()}
    ref = _one(oh, data)
    for k in ref:
        assert np.array_equal(o[k], ref[k], equal_nan=True), k


def test_failed_phase_one_leaves_phase_two_nan(data):
    h1, h2 = _builds()
    oh = OL.build_onelaunch(h1, h2, remap)
    inp = oh.prepare(jnp.asarray(data["y0"]), jnp.asarray(data["params"]), t0=0.0, t_switch=jnp.asarray(data["tsw"]),
                     t_end=data["t_end"], rtol=data["rtol"], atol=data["atol"], tab=jnp.asarray(data["tab"]),
                     group=jnp.asarray(data["group"]), save_times=jnp.asarray(data["tsave"]),
                     srctab=jnp.asarray(data["srctab"]), live=jnp.asarray(data["live"]))
    o = {k: _np(v) for k, v in oh.run(inp, max_steps=3).items()}        # too few attempts: phase 1 fails (status 1)
    t1 = np.minimum(data["tsw"], data["t_end"])
    sw = t1 < data["t_end"]
    assert np.all(o["status1"] == 1)
    assert np.all(o["status2"][sw] == -2) and np.all(o["status2"][~sw] == -1)
    later = data["tsave"][data["group"]] > t1[:, None]
    live = data["live"][data["group"]] == 1
    assert np.all(np.isnan(o["S"][sw[:, None] & later & live]))
    assert np.all(o["S"][sw[:, None] & later & ~live] == 0)


def test_refusals():
    h1, h2 = _builds()
    with pytest.raises(ValueError, match="precisions differ"):
        OL.build_onelaunch(h1, C.build(f2, D2, P, L, **dict(KW, precision="float32")), remap)
    with pytest.raises(ValueError, match="layout"):
        OL.build_onelaunch(h1, C.build(f2, D2, P, L, **dict(KW, layout="warp", warp_field="code")), remap)
    with pytest.raises(ValueError, match="live=True"):
        OL.build_onelaunch(h1, C.build(f2, D2, P, L, **dict(KW, live=False)), remap)
    with pytest.raises(ValueError, match="nsrc|nsrow"):
        s4 = lambda t, y, p, s: jnp.stack([y[0], y[1], y[2], y[3]])    # noqa: E731
        OL.build_onelaunch(h1, C.build(f2, D2, P, L, **dict(KW, sources=s4)), remap)
    with pytest.raises(ValueError, match="safeguard"):
        OL.build_onelaunch(h1, C.build(f2, D2, P, L, **dict(KW, safeguard_stats=True)), remap)


@pytest.mark.parametrize("layout,precision", [("thread", "float64"), ("thread", "float32"), ("warp", "float64")])
def test_phase_two_stops_at_t_stop2(data, layout, precision):
    """t_stop2: phase 2 ends at t2 = clip(t_stop2, t1, t_end) and equals a launch 2 run from t1 to t2 bit for bit; the saves
    after t2 are NaN where live, 0 where dead; the default (None) is the run to t_end bit for bit."""
    h1, h2 = _builds(layout, precision)
    oh = OL.build_onelaunch(h1, h2, remap)
    d = data
    t1 = np.minimum(d["tsw"], d["t_end"])
    sw = t1 < d["t_end"]
    tstop = np.array([1.5, 1.5, 0.2, 1.8, d["tsave"][0, 15], 0.5, np.inf, 1.0, 2.0])   # below t1, at a save, beyond t_end
    t2 = np.where(tstop < d["t_end"], np.maximum(tstop, t1), d["t_end"])
    assert np.any(sw & (t2 == t1)) and np.any(sw & (t2 < d["t_end"]) & (t2 > t1))
    o = _one(oh, d, t_stop2=jnp.asarray(tstop))
    ref = _one(oh, d)
    assert np.array_equal(_one(oh, d, t_stop2=jnp.full(d["n"], np.inf))["S"], ref["S"], equal_nan=True)
    for k in ("n_acc1", "n_rej1", "status1", "y20"):                       # phase 1 and the remap do not see t_stop2
        assert np.array_equal(o[k], ref[k], equal_nan=True), k
    common = dict(rtol=d["rtol"], atol=d["atol"], tab=jnp.asarray(d["tab"]), group=jnp.asarray(d["group"]),
                  save_times=jnp.asarray(d["tsave"]), srctab=jnp.asarray(d["srctab"]), live=jnp.asarray(d["live"]))
    y2s = np.where(sw[:, None], o["y20"].T, 1.0)
    i2 = C.prepare_device(h2, jnp.asarray(y2s), jnp.asarray(d["params"]), t0=jnp.asarray(t1), t1=jnp.asarray(t2), **common)
    yf2, na2, nr2, st2, S2 = (_np(x) for x in C.run(h2, i2, max_steps=20000, block=32)[:5])
    assert np.array_equal(o["n_acc2"][sw], na2[sw]) and np.array_equal(o["n_rej2"][sw], nr2[sw])
    assert np.all(o["status2"][sw] == 0)
    assert np.array_equal(o["yf"][:D2, sw], yf2[:, sw].astype(np.float64))
    ts = d["tsave"][d["group"]]
    mid = sw[:, None] & (ts > t1[:, None]) & (ts <= t2[:, None])
    assert mid.sum() > 0 and np.array_equal(o["S"][mid], S2[mid])
    late = sw[:, None] & (ts > t2[:, None])
    live = d["live"][d["group"]] == 1
    assert (late & live).sum() > 0 and np.all(np.isnan(o["S"][late & live])) and np.all(o["S"][late & ~live] == 0)
    early = (ts <= t1[:, None]) | ~sw[:, None]
    assert np.array_equal(o["S"][early], ref["S"][early], equal_nan=True)


def test_tol2_scales_phase_two_only(data):
    """tol2 (run argument): phase 2 at rtol, atol times tol2. 1.0 changes no bit; 0.1 leaves phase 1 and its saves bitwise and
    makes phase 2 bitwise a launch 2 started from the same remapped state at the scaled tolerances."""
    h1, h2 = _builds()
    oh = OL.build_onelaunch(h1, h2, remap)
    base = _one(oh, data)
    same = _one(oh, data, tol2=1.0)
    for k in base:
        assert np.array_equal(base[k], same[k], equal_nan=True), k
    o = _one(oh, data, tol2=0.1)
    c = _chain(h1, h2, data, o["y20"].T, tol2=0.1)
    sw = c["sw"]
    assert np.array_equal(o["n_acc1"], base["n_acc1"]) and np.array_equal(o["n_rej1"], base["n_rej1"])
    own = c["own1"] | ~sw[:, None]
    assert np.array_equal(o["S"][own], base["S"][own], equal_nan=True)
    assert np.array_equal(o["n_acc2"][sw], c["na2"][sw]) and np.array_equal(o["n_rej2"][sw], c["nr2"][sw])
    assert np.array_equal(o["S"], c["S"], equal_nan=True)
    assert np.all(o["n_acc2"][sw] >= base["n_acc2"][sw]) and np.any(o["n_acc2"][sw] > base["n_acc2"][sw])


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), -float("inf")])
def test_tol2_rejects_invalid(data, bad):
    """tol2 multiplies rtol and atol of phase 2: zero, negative or non-finite values raise a ValueError before any launch."""
    h1, h2 = _builds()
    oh = OL.build_onelaunch(h1, h2, remap)
    inp = oh.prepare(jnp.asarray(data["y0"]), jnp.asarray(data["params"]), t0=0.0, t_switch=jnp.asarray(data["tsw"]),
                     t_end=data["t_end"], rtol=data["rtol"], atol=data["atol"], tab=jnp.asarray(data["tab"]),
                     group=jnp.asarray(data["group"]), save_times=jnp.asarray(data["tsave"]), srctab=jnp.asarray(data["srctab"]),
                     live=jnp.asarray(data["live"]))
    with pytest.raises(ValueError, match="tol2"):
        oh.run(inp, max_steps=20000, tol2=bad)
