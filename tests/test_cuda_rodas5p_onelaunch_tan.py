"""gradsolve.cuda.onelaunch tangent one launch (build_onelaunch_tan): per (trajectory, direction) phase 1, the remap and its
jvp, phase 2 in one kernel, against the two-launch chain (prepare_device + run per phase, the remap and jvp in JAX) on CPU builds."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import cuda_rodas5p as C
from gradsolve.cuda import onelaunch as OL

NT, P, L, NSROW = 3, 2, 4, 2


def f1(t, y, p, tab):
    return jnp.stack([-p[0] * y[0] + tab[0] * y[1] * jnp.cos(t), p[1] * y[0] - (1.0 + tab[1]) * y[1] + 0.1 * y[2],
                      y[0] * y[1] * 0.2 - p[0] * y[2]])


def f2(t, y, p, tab):
    return jnp.stack([-p[1] * y[0] + tab[2] * y[1], -3.0 * p[0] * (y[1] - jnp.sin(t) * tab[3])])


def src(t, y, p, s):
    return jnp.stack([y[0] * s[0] + p[0], y[1] + s[1] * t, y[0] * y[1]])


def remap(t, y, p, tab):
    return jnp.stack([y[0] + 0.5 * y[1] * tab[1] + 0.01 * t, y[2] * p[0] - y[1] + tab[0] * t])


_PREC = {None: {}, "mixed": dict(tan_precision="mixed"), "float32": dict(tan_precision="float32"),
         "p32dt": dict(precision="float32", tan_precision="float32_dt64"), "p32": dict(precision="float32")}


def _builds(prec1=None, prec2=None):
    kw = dict(device="cpu", controller="gravitax", norm_idx=[0, 1], lu_reciprocal=True, tangents=NT, sources=src, src_row=NSROW,
              live=True, tan_check="off", fuse_start=True)
    h1 = C.build(f1, 3, P, L, **kw, **_PREC[prec1])
    h2 = C.build(f2, 2, P, L, **kw, **_PREC[prec2])
    return h1, h2


def _case(seed=3, n=7, G=2, NS=8):
    rng = np.random.default_rng(seed)
    y0 = 0.5 + rng.random((n, 3))
    p = 0.5 + rng.random((n, P))
    tab = 0.2 + rng.random((G, L))
    group = (np.arange(n) % G).astype(np.int32)
    ts = np.sort(0.1 + 1.9 * rng.random((G, NS)), axis=1)
    ts[:, -1] = 2.0 + 0.1 * np.arange(G)
    srctab = rng.random((G, NS * NSROW))
    live = np.ones((G, NS), np.int32)
    live[0, 2] = 0
    t0 = np.full(n, 0.05)
    tend = ts[group, -1]
    tsw = np.array([0.6, np.inf, 0.9, 1.3, 5.0, 0.35, np.inf])[:n]
    dy0 = rng.standard_normal((NT, n, 3))
    dp = rng.standard_normal((NT, n, P))
    dtab = rng.standard_normal((NT, G, L))
    dsrc = rng.standard_normal((NT, G, NS * NSROW))
    dts = 0.01 * rng.standard_normal((NT, G, NS))
    dt_end = dts[:, group, -1]
    switching = tsw < tend
    dt1 = np.where(switching[None], 0.0, dt_end)
    return dict(y0=y0, p=p, tab=tab, group=group, ts=ts, srctab=srctab, live=live, t0=t0, tend=tend, tsw=tsw, dy0=dy0, dp=dp,
                dtab=dtab, dsrc=dsrc, dts=dts, dt_end=dt_end, dt1=dt1, switching=switching, rtol=1e-7, atol=1e-10)


def _chain(h1, h2, c, tol2=1.0):
    """The two launches as GRAVITAX's TwoLaunch runs them, the remap and its jvp in JAX between them."""
    t1 = np.minimum(c["tsw"], c["tend"])
    in1 = C.prepare_device(h1, c["y0"], c["p"], t0=c["t0"], t1=t1, rtol=c["rtol"], atol=c["atol"], tab=c["tab"], group=c["group"],
                           save_times=c["ts"], srctab=c["srctab"], live=c["live"], dy0=c["dy0"], dparams=c["dp"], dtab=c["dtab"],
                           dsrctab=c["dsrc"], dsave_times=c["dts"], dt1=c["dt1"])
    yf1, na1, nr1, st1, S1, dyf1, dS1, tst1 = (np.asarray(x) for x in C.run(h1, in1, max_steps=20000, block=32))
    sw = np.where(c["switching"])[0]
    y1 = yf1.T[sw].astype(np.float64)              # a float32 launch 1: widened, as GRAVITAX's chain widens its end state
    dyf1 = dyf1.astype(np.float64)
    tb = c["tab"][c["group"][sw]]

    def one(t, y, p, tab, dt, dy, dp, dtab):
        return jax.jvp(remap, (t, y, p, tab), (dt, dy, dp, dtab))
    y20, dy20 = [], []
    for k in range(NT):
        a, b = jax.vmap(one)(jnp.asarray(t1[sw]), jnp.asarray(y1), jnp.asarray(c["p"][sw]), jnp.asarray(tb), jnp.asarray(c["dt1"][k, sw]),
                             jnp.asarray(dyf1[k, sw]), jnp.asarray(c["dp"][k, sw]), jnp.asarray(c["dtab"][k][c["group"][sw]]))
        y20, dy20 = np.asarray(a), dy20 + [np.asarray(b)]
    dy20 = np.stack(dy20)
    dt1_2 = np.where(c["switching"][None, sw], c["dt_end"][:, sw], 0.0)
    in2 = C.prepare_device(h2, y20, c["p"][sw], t0=t1[sw], t1=c["tend"][sw], rtol=c["rtol"] * tol2, atol=c["atol"] * tol2, tab=c["tab"],
                           group=c["group"][sw], save_times=c["ts"], srctab=c["srctab"], live=c["live"], dy0=dy20, dparams=c["dp"][:, sw],
                           dtab=c["dtab"], dsrctab=c["dsrc"], dsave_times=c["dts"], dt1=dt1_2)
    yf2, na2, nr2, st2, S2, dyf2, dS2, tst2 = (np.asarray(x) for x in C.run(h2, in2, max_steps=20000, block=32))
    return dict(t1=t1, sw=sw, yf1=yf1, na1=na1, nr1=nr1, st1=st1, S1=S1, dyf1=dyf1, dS1=dS1, tst1=tst1, y20=y20, dy20=dy20, yf2=yf2,
                na2=na2, nr2=nr2, st2=st2, S2=S2, dyf2=dyf2, dS2=dS2, tst2=tst2)


@pytest.mark.parametrize("precs", [(None, None), ("mixed", "float32"), ("p32", "p32")])
def test_tangent_one_launch_equals_chain(precs):
    f32 = precs[0] in ("p32dt", "p32")
    rs, rd = (2e-4, 2e-3) if f32 else (1e-11, 1e-10)        # phase 2 against the chain: the remap's round-off (narrowed to float)
    h1, h2 = _builds(*precs)
    c = _case()
    ch = _chain(h1, h2, c)
    ol = OL.build_onelaunch_tan(h1, h2, remap)
    inp = ol.prepare(c["y0"], c["p"], t0=c["t0"], t_switch=c["tsw"], t_end=c["tend"], rtol=c["rtol"], atol=c["atol"], tab=c["tab"],
                     group=c["group"], save_times=c["ts"], srctab=c["srctab"], live=c["live"], dy0=c["dy0"], dparams=c["dp"],
                     dtab=c["dtab"], dsrctab=c["dsrc"], dsave_times=c["dts"], dt1=c["dt1"], dt_end=c["dt_end"])
    o = {k: np.asarray(v) for k, v in ol.run(inp, max_steps=20000).items()}
    n = c["y0"].shape[0]
    # phase 1: counts, statuses (the chain's launch 1 returns 4 on switching trajectories: saves past t1), tangent statuses
    assert np.array_equal(o["n_acc1"], ch["na1"]) and np.array_equal(o["n_rej1"], ch["nr1"])
    assert np.array_equal(o["status1"], np.where(c["switching"], 0, ch["st1"]))
    assert np.all(np.where(c["switching"], ch["st1"], 4) == 4)
    assert np.array_equal(o["tstatus1"], ch["tst1"])
    ts = c["ts"][c["group"]]                                       # (n, NS)
    own1 = ts <= ch["t1"][:, None]
    # saves of phase 1 bitwise; the rest from phase 2 within round-off of the JAX remap
    for i in range(n):
        m = own1[i]
        assert np.array_equal(o["S"][i, m], ch["S1"][i, m], equal_nan=True)
        assert np.array_equal(o["dS"][:, i, m], ch["dS1"][:, i, m], equal_nan=True)
    for r, i in enumerate(ch["sw"]):
        m = ~own1[i]
        assert np.allclose(o["S"][i, m], ch["S2"][r, m], rtol=rs, atol=rs * 1e-2, equal_nan=True)
        assert np.allclose(o["dS"][:, i, m], ch["dS2"][:, r, m], rtol=rd, atol=rd * 1e-2, equal_nan=True)
        # the chain's launch 2 returns 4 (live saves before its t0 = t1); phase 2 here sees only its own saves
        assert (f32 or (o["n_acc2"][i] == ch["na2"][r] and o["n_rej2"][i] == ch["nr2"][r])) and o["status2"][i] == (0 if ch["st2"][r] == 4 else ch["st2"][r])
        assert np.array_equal(o["tstatus2"][:, i], ch["tst2"][:, r])
        assert np.allclose(o["y20"][:, i], ch["y20"][r], rtol=1e-13, atol=1e-15)
        assert np.allclose(o["dy20"][:, i], ch["dy20"][:, r], rtol=1e-12, atol=1e-14)
        assert np.allclose(o["yf"][:2, i], ch["yf2"][:, r], rtol=rs, atol=rs * 1e-2)
    ns = np.where(~c["switching"])[0]
    assert np.all(o["status2"][ns] == -1)
    assert np.array_equal(o["yf"][:, ns], ch["yf1"][:, ns].astype(np.float64))
    assert len(ch["sw"]) >= 3 and o["n_acc2"][ch["sw"]].min() > 0
    # the schedule does not change any trajectory's arithmetic
    o2 = {k: np.asarray(v) for k, v in ol.run(dict(inp, tmap=jnp.zeros((0,), jnp.int32)), max_steps=20000).items()}
    for k in o:
        assert np.array_equal(o[k], o2[k], equal_nan=True), k
    # jit
    o3 = jax.jit(lambda d: ol.run(d, max_steps=20000))(inp)
    assert np.array_equal(np.asarray(o3["dS"]), o["dS"], equal_nan=True)


def test_tangent_one_launch_refusals():
    h1, h2 = _builds()
    hf = C.build(f2, 2, P, L, device="cpu", controller="gravitax", norm_idx=[0, 1], sources=src, src_row=NSROW, live=True)
    with pytest.raises(ValueError, match="tangent build"):
        OL.build_onelaunch_tan(h1, hf, remap)
    h4 = C.build(f2, 2, P, L, device="cpu", controller="gravitax", norm_idx=[0, 1], tangents=2, sources=src, src_row=NSROW, live=True)
    with pytest.raises(ValueError, match="nt differ"):
        OL.build_onelaunch_tan(h1, h4, remap)


def test_tangent_tol2_scales_phase_two_only():
    """run(tol2=...): phase 2 at rtol, atol times tol2. 1.0 changes no bit; 0.1 leaves phase 1 (S, dS, counts) bitwise and makes phase 2
    the tangent launch from the same remapped state at the scaled tolerances (counts equal, saves within the remap's round-off)."""
    h1, h2 = _builds()
    c = _case()
    ol = OL.build_onelaunch_tan(h1, h2, remap)
    inp = ol.prepare(c["y0"], c["p"], t0=c["t0"], t_switch=c["tsw"], t_end=c["tend"], rtol=c["rtol"], atol=c["atol"], tab=c["tab"],
                     group=c["group"], save_times=c["ts"], srctab=c["srctab"], live=c["live"], dy0=c["dy0"], dparams=c["dp"],
                     dtab=c["dtab"], dsrctab=c["dsrc"], dsave_times=c["dts"], dt1=c["dt1"], dt_end=c["dt_end"])
    base = {k: np.asarray(v) for k, v in ol.run(inp, max_steps=20000).items()}
    same = {k: np.asarray(v) for k, v in ol.run(inp, max_steps=20000, tol2=1.0).items()}
    for k in base:
        assert np.array_equal(base[k], same[k], equal_nan=True), k
    o = {k: np.asarray(v) for k, v in ol.run(inp, max_steps=20000, tol2=0.1).items()}
    ch = _chain(h1, h2, c, tol2=0.1)
    n = c["y0"].shape[0]
    assert np.array_equal(o["n_acc1"], base["n_acc1"]) and np.array_equal(o["n_rej1"], base["n_rej1"])
    ts = c["ts"][c["group"]]
    own1 = ts <= ch["t1"][:, None]
    for i in range(n):
        m = own1[i]
        assert np.array_equal(o["S"][i, m], base["S"][i, m], equal_nan=True)
        assert np.array_equal(o["dS"][:, i, m], base["dS"][:, i, m], equal_nan=True)
    for r, i in enumerate(ch["sw"]):
        m = ~own1[i]
        assert o["n_acc2"][i] == ch["na2"][r] and o["n_rej2"][i] == ch["nr2"][r]
        assert np.allclose(o["S"][i, m], ch["S2"][r, m], rtol=1e-11, atol=1e-13, equal_nan=True)
        assert np.allclose(o["dS"][:, i, m], ch["dS2"][:, r, m], rtol=1e-10, atol=1e-12, equal_nan=True)
    sw = ch["sw"]
    assert np.all(o["n_acc2"][sw] >= base["n_acc2"][sw]) and np.any(o["n_acc2"][sw] > base["n_acc2"][sw])


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_tangent_tol2_rejects_invalid(bad):
    h1, h2 = _builds()
    c = _case()
    ol = OL.build_onelaunch_tan(h1, h2, remap)
    inp = ol.prepare(c["y0"], c["p"], t0=c["t0"], t_switch=c["tsw"], t_end=c["tend"], rtol=c["rtol"], atol=c["atol"], tab=c["tab"],
                     group=c["group"], save_times=c["ts"], srctab=c["srctab"], live=c["live"], dy0=c["dy0"], dparams=c["dp"],
                     dtab=c["dtab"], dsrctab=c["dsrc"], dsave_times=c["dts"], dt1=c["dt1"], dt_end=c["dt_end"])
    with pytest.raises(ValueError, match="tol2"):
        ol.run(inp, max_steps=20000, tol2=bad)


@pytest.mark.parametrize("tol2", [1.0, 0.1, 0.01])
def test_tangent_primal_equals_forward_one_launch_at_the_same_tol2(tol2):
    """The tangent kernel's primal (S, y, counts, statuses) is the forward one launch's at the same tol2, so the derivative belongs to the
    discretisation of the value. Forward builds: the tangent builds' options without tangents."""
    kw = dict(device="cpu", controller="gravitax", norm_idx=[0, 1], lu_reciprocal=True, sources=src, src_row=NSROW, live=True,
              fuse_start=True)
    g1, g2 = C.build(f1, 3, P, L, **kw), C.build(f2, 2, P, L, **kw)
    h1, h2 = _builds()
    c = _case()
    fo = OL.build_onelaunch(g1, g2, remap)
    inp_f = fo.prepare(c["y0"], c["p"], t0=c["t0"], t_switch=c["tsw"], t_end=c["tend"], rtol=c["rtol"], atol=c["atol"], tab=c["tab"],
                       group=c["group"], save_times=c["ts"], srctab=c["srctab"], live=c["live"])
    of = {k: np.asarray(v) for k, v in fo.run(inp_f, max_steps=20000, tol2=tol2).items()}
    to = OL.build_onelaunch_tan(h1, h2, remap)
    inp_t = to.prepare(c["y0"], c["p"], t0=c["t0"], t_switch=c["tsw"], t_end=c["tend"], rtol=c["rtol"], atol=c["atol"], tab=c["tab"],
                       group=c["group"], save_times=c["ts"], srctab=c["srctab"], live=c["live"], dy0=c["dy0"], dparams=c["dp"],
                       dtab=c["dtab"], dsrctab=c["dsrc"], dsave_times=c["dts"], dt1=c["dt1"], dt_end=c["dt_end"])
    ot = {k: np.asarray(v) for k, v in to.run(inp_t, max_steps=20000, tol2=tol2).items()}
    for k in ("n_acc1", "n_rej1", "n_acc2", "n_rej2", "status1", "status2"):
        assert np.array_equal(of[k], ot[k]), k
    assert np.array_equal(of["S"], ot["S"], equal_nan=True)
    assert np.array_equal(of["yf"], ot["yf"], equal_nan=True)
    assert np.array_equal(of["y20"], ot["y20"], equal_nan=True)


def _builds_warp():
    kw = dict(device="cpu", controller="gravitax", norm_idx=[0, 1], lu_reciprocal=True, tangents=NT, sources=src, src_row=NSROW,
              live=True, layout="warp", warp_field="code")
    return C.build(f1, 3, P, L, **kw), C.build(f2, 2, P, L, **kw)


def _ol_inputs(ol, c):
    return ol.prepare(c["y0"], c["p"], t0=c["t0"], t_switch=c["tsw"], t_end=c["tend"], rtol=c["rtol"], atol=c["atol"], tab=c["tab"],
                      group=c["group"], save_times=c["ts"], srctab=c["srctab"], live=c["live"], dy0=c["dy0"], dparams=c["dp"],
                      dtab=c["dtab"], dsrctab=c["dsrc"], dsave_times=c["dts"], dt1=c["dt1"], dt_end=c["dt_end"])


@pytest.mark.parametrize("tol2", [1.0, 0.1])
def test_warp_tangent_one_launch_equals_warp_chain(tol2):
    """layout="warp" phase builds (one warp per trajectory, every direction): phase 1 bitwise the warp chain's launch 1 (S, dS,
    counts, statuses, tangent statuses on its own saves); phase 2 the warp chain's launch 2 from the JAX remap within its
    round-off; tol2 scales phase 2 only."""
    h1, h2 = _builds_warp()
    c = _case()
    ch = _chain(h1, h2, c, tol2=tol2)
    ol = OL.build_onelaunch_tan(h1, h2, remap)
    assert ol.layout == "warp" and ol.describe()["layout"] == "warp_tan"
    o = {k: np.asarray(v) for k, v in ol.run(_ol_inputs(ol, c), max_steps=20000, tol2=tol2).items()}
    n = c["y0"].shape[0]
    assert np.array_equal(o["n_acc1"], ch["na1"]) and np.array_equal(o["n_rej1"], ch["nr1"])
    assert np.array_equal(o["status1"], np.where(c["switching"], 0, ch["st1"]))
    assert np.array_equal(o["tstatus1"], ch["tst1"])
    ts = c["ts"][c["group"]]
    own1 = ts <= ch["t1"][:, None]
    for i in range(n):
        m = own1[i]
        assert np.array_equal(o["S"][i, m], ch["S1"][i, m], equal_nan=True)
        assert np.array_equal(o["dS"][:, i, m], ch["dS1"][:, i, m], equal_nan=True)
    for r, i in enumerate(ch["sw"]):
        m = ~own1[i]
        assert np.allclose(o["S"][i, m], ch["S2"][r, m], rtol=1e-11, atol=1e-13, equal_nan=True)
        assert np.allclose(o["dS"][:, i, m], ch["dS2"][:, r, m], rtol=1e-10, atol=1e-12, equal_nan=True)
        assert o["n_acc2"][i] == ch["na2"][r] and o["n_rej2"][i] == ch["nr2"][r]
        assert o["status2"][i] == (0 if ch["st2"][r] == 4 else ch["st2"][r])
        assert np.array_equal(o["tstatus2"][:, i], ch["tst2"][:, r])
        assert np.allclose(o["y20"][:, i], ch["y20"][r], rtol=1e-13, atol=1e-15)
        assert np.allclose(o["dy20"][:, i], ch["dy20"][:, r], rtol=1e-12, atol=1e-14)
        assert np.allclose(o["yf"][:2, i], ch["yf2"][:, r], rtol=1e-11, atol=1e-13) and np.all(np.isnan(o["yf"][2:, i]))
        assert np.allclose(o["dyf"][:, i, :2], ch["dyf2"][:, :, r].T if ch["dyf2"].shape[-1] != 2 else ch["dyf2"][:, r], rtol=1e-10, atol=1e-12)
        assert np.all(np.isnan(o["dyf"][:, i, 2:]))
    ns = np.where(~c["switching"])[0]
    assert np.all(o["status2"][ns] == -1)
    assert np.array_equal(o["yf"][:, ns], ch["yf1"][:, ns].astype(np.float64))
    assert len(ch["sw"]) >= 3 and o["n_acc2"][ch["sw"]].min() > 0


def test_warp_tangent_one_launch_matches_per_thread():
    """warp_field="code" runs the per-thread arithmetic term for term, so on the CPU the warp tangent one launch equals the
    per-thread one (same builds otherwise) to round-off; the schedule and jit change no bit."""
    hw1, hw2 = _builds_warp()
    kw = dict(device="cpu", controller="gravitax", norm_idx=[0, 1], lu_reciprocal=True, tangents=NT, sources=src, src_row=NSROW, live=True)
    ht1, ht2 = C.build(f1, 3, P, L, **kw), C.build(f2, 2, P, L, **kw)
    c = _case(seed=5)
    olw, olt = OL.build_onelaunch_tan(hw1, hw2, remap), OL.build_onelaunch_tan(ht1, ht2, remap)
    iw = _ol_inputs(olw, c)
    ow = {k: np.asarray(v) for k, v in olw.run(iw, max_steps=20000).items()}
    ot = {k: np.asarray(v) for k, v in olt.run(_ol_inputs(olt, c), max_steps=20000).items()}
    for k in ("n_acc1", "n_rej1", "status1", "n_acc2", "n_rej2", "status2", "tstatus1", "tstatus2"):
        assert np.array_equal(ow[k], ot[k]), k
    for k in ("S", "dS", "yf", "dyf", "y20", "dy20"):
        assert np.allclose(ow[k], ot[k], rtol=1e-12, atol=1e-14, equal_nan=True), k
    o2 = {k: np.asarray(v) for k, v in olw.run(dict(iw, tmap=jnp.zeros((0,), jnp.int32)), max_steps=20000).items()}
    for k in ow:
        assert np.array_equal(ow[k], o2[k], equal_nan=True), k
    o3 = jax.jit(lambda d: olw.run(d, max_steps=20000))(iw)
    assert np.array_equal(np.asarray(o3["dS"]), ow["dS"], equal_nan=True)


def test_warp_tangent_one_launch_refuses_mixed_layouts():
    hw1, hw2 = _builds_warp()
    h1, h2 = _builds()
    with pytest.raises(ValueError, match="same layout"):
        OL.build_onelaunch_tan(hw1, h2, remap)
