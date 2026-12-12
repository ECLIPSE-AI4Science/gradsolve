"""gradsolve.cuda.onelaunch three-phase tangent one launch (build_onelaunch_tan3): per (trajectory, direction) phase 1, the
remap and its jvp, phase 2 to t2 = max(t1, min(t_stop2, t_end)), the index selection and phase 3 in one kernel, against the
three-launch chain (prepare_device + run per phase, the remap and jvp in JAX, the selection in numpy) on CPU builds, as
GRAVITAX's TwoLaunch with its radiation-streaming launch 3 runs them, also with t0 after the first saves (an earlier launch 0
owns them: phase 1 returns 4 as the chain's launch 1, and phases 2 and 3 still run; TAN_START_AFTER_SAVES). Also: the forward
one-launch sources are byte-identical to those of the version this feature was built on, the two-phase tangent source
except phase 2's start condition."""
import importlib.util
import os
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import cuda_rodas5p as C
from gradsolve.cuda import onelaunch as OL

NT, P, L, NSROW, NSROW3 = 3, 2, 4, 2, 3
D1, D2, D3 = 4, 3, 2
SEL = (2, 0)                    # phase 3 = (phase 2's state 2, state 0): order and gaps, as rsa_mnu.project's slice


def f1(t, y, p, tab):
    return jnp.stack([-p[0] * y[0] + tab[0] * y[1] * jnp.cos(t), p[1] * y[0] - (1.0 + tab[1]) * y[1] + 0.1 * y[2],
                      y[0] * y[1] * 0.2 - p[0] * y[2], -0.5 * y[3] + 0.2 * y[1] * y[0]])


def f2(t, y, p, tab):
    return jnp.stack([-p[1] * y[0] + tab[2] * y[1], -3.0 * p[0] * (y[1] - jnp.sin(t) * tab[3]), 0.3 * y[0] - y[2] * p[1]])


def f3(t, y, p, tab):
    return jnp.stack([-p[1] * y[0] + 0.5 * tab[2] * y[1], -2.0 * p[0] * (y[1] - jnp.cos(t) * tab[3])])


def src(t, y, p, s):
    return jnp.stack([y[0] * s[0] + p[0], y[1] + s[1] * t, y[0] * y[1]])


def src3(t, y, p, s):
    return jnp.stack([y[0] * s[0] + p[0] + s[2], y[1] + s[1] * t, y[0] * y[1] * s[2]])


def remap(t, y, p, tab):
    return jnp.stack([y[0] + 0.5 * y[1] * tab[1] + 0.01 * t, y[2] * p[0] - y[1] + tab[0] * t + y[3], y[1] * y[2] - 0.5 * y[3]])


_PREC = {None: {}, "mixed": dict(tan_precision="mixed"), "float32": dict(tan_precision="float32"), "p32": dict(precision="float32")}


def _builds(prec1=None, prec2=None, prec3=None):
    kw = dict(device="cpu", controller="gravitax", lu_reciprocal=True, tangents=NT, live=True, tan_check="off", fuse_start=True)
    h1 = C.build(f1, D1, P, L, norm_idx=[0, 1, 2], sources=src, src_row=NSROW, **kw, **_PREC[prec1])
    h2 = C.build(f2, D2, P, L, norm_idx=[0, 1], sources=src, src_row=NSROW, **kw, **_PREC[prec2])
    h3 = C.build(f3, D3, P, L, norm_idx=[0, 1], sources=src3, src_row=NSROW3, **kw, **_PREC[prec3])
    return h1, h2, h3


def _case(seed=3, n=9, G=2, NS=10):
    rng = np.random.default_rng(seed)
    y0 = 0.5 + rng.random((n, D1))
    p = 0.5 + rng.random((n, P))
    tab = 0.2 + rng.random((G, L))
    group = (np.arange(n) % G).astype(np.int32)
    ts = np.sort(0.1 + 1.9 * rng.random((G, NS)), axis=1)
    ts[:, -1] = 2.0 + 0.1 * np.arange(G)
    srctab = rng.random((G, NS * NSROW))
    srctab3 = rng.random((G, NS * NSROW3))
    live = np.ones((G, NS), np.int32)
    live[0, 2] = 0
    live[1, 7] = 0
    t0 = np.full(n, 0.05)
    tend = ts[group, -1]
    # switch times: switching (0, 2, 3, 5, 6, 7, 8), not switching (1: inf, 4: past t_end)
    tsw = np.array([0.6, np.inf, 0.9, 1.3, 5.0, 0.35, 0.5, 0.7, 0.45])[:n]
    # phase-2 ends: 0, 3, 8 phase 3 runs; 2 zero-length phase 2 (t_stop2 < t1); 5 zero-length phase 3 (t_stop2 > t_end);
    # 6 t_stop2 exactly on a save (phase 2 owns it); 7 t_stop2 = t_end (no phase 3)
    tst2 = np.array([1.2, 1.0, 0.5, 1.7, 1.0, 9.0, 0.0, 0.0, 1.05])[:n]
    tst2[6] = ts[group[6], 6]
    tst2[7] = tend[7]
    dy0 = rng.standard_normal((NT, n, D1))
    dp = rng.standard_normal((NT, n, P))
    dtab = rng.standard_normal((NT, G, L))
    dsrc = rng.standard_normal((NT, G, NS * NSROW))
    dsrc3 = rng.standard_normal((NT, G, NS * NSROW3))
    dts = 0.01 * rng.standard_normal((NT, G, NS))
    dt_end = dts[:, group, -1]
    switching = tsw < tend
    dt1 = np.where(switching[None], 0.0, dt_end)
    return dict(y0=y0, p=p, tab=tab, group=group, ts=ts, srctab=srctab, srctab3=srctab3, live=live, t0=t0, tend=tend, tsw=tsw,
                tst2=tst2, dy0=dy0, dp=dp, dtab=dtab, dsrc=dsrc, dsrc3=dsrc3, dts=dts, dt_end=dt_end, dt1=dt1, switching=switching,
                rtol=1e-7, atol=1e-10)


def _chain(h1, h2, h3, c):
    """The three launches as GRAVITAX's TwoLaunch (rsa, tangents) runs them: launch 1, the remap and its jvp in JAX, launch 2 to
    t_stop2 with dt1 = dt_end only where launch 3 has zero length, the slice, launch 3 with dt1 = dt_end where it runs."""
    t1 = np.minimum(c["tsw"], c["tend"])
    in1 = C.prepare_device(h1, c["y0"], c["p"], t0=c["t0"], t1=t1, rtol=c["rtol"], atol=c["atol"], tab=c["tab"], group=c["group"],
                           save_times=c["ts"], srctab=c["srctab"], live=c["live"], dy0=c["dy0"], dparams=c["dp"], dtab=c["dtab"],
                           dsrctab=c["dsrc"], dsave_times=c["dts"], dt1=c["dt1"])
    yf1, na1, nr1, st1, S1, dyf1, dS1, tst1 = (np.asarray(x) for x in C.run(h1, in1, max_steps=20000, block=32))
    sw = np.where(c["switching"])[0]
    y1 = yf1.T[sw].astype(np.float64)
    dyf1 = dyf1.astype(np.float64)
    tb = c["tab"][c["group"][sw]]

    def one(t, y, p, tab, dt, dy, dp, dtab):
        return jax.jvp(remap, (t, y, p, tab), (dt, dy, dp, dtab))
    dy20 = []
    for k in range(NT):
        a, b = jax.vmap(one)(jnp.asarray(t1[sw]), jnp.asarray(y1), jnp.asarray(c["p"][sw]), jnp.asarray(tb), jnp.asarray(c["dt1"][k, sw]),
                             jnp.asarray(dyf1[k, sw]), jnp.asarray(c["dp"][k, sw]), jnp.asarray(c["dtab"][k][c["group"][sw]]))
        y20, dy20 = np.asarray(a), dy20 + [np.asarray(b)]
    dy20 = np.stack(dy20)
    tend = c["tend"][sw]
    t2 = np.maximum(t1[sw], np.minimum(c["tst2"][sw], tend))
    run3 = t2 < tend
    dt1_2 = np.where(run3[None], 0.0, c["dt_end"][:, sw])
    in2 = C.prepare_device(h2, y20, c["p"][sw], t0=t1[sw], t1=t2, rtol=c["rtol"], atol=c["atol"], tab=c["tab"],
                           group=c["group"][sw], save_times=c["ts"], srctab=c["srctab"], live=c["live"], dy0=dy20, dparams=c["dp"][:, sw],
                           dtab=c["dtab"], dsrctab=c["dsrc"], dsave_times=c["dts"], dt1=dt1_2)
    yf2, na2, nr2, st2, S2, dyf2, dS2, tst2 = (np.asarray(x) for x in C.run(h2, in2, max_steps=20000, block=32))
    sel = np.asarray(SEL)
    y30 = yf2.T.astype(np.float64)[:, sel]
    dy30 = dyf2.astype(np.float64)[:, :, sel]
    dt1_3 = np.where(run3[None], c["dt_end"][:, sw], 0.0)
    in3 = C.prepare_device(h3, y30, c["p"][sw], t0=t2, t1=tend, rtol=c["rtol"], atol=c["atol"], tab=c["tab"],
                           group=c["group"][sw], save_times=c["ts"], srctab=c["srctab3"], live=c["live"], dy0=dy30, dparams=c["dp"][:, sw],
                           dtab=c["dtab"], dsrctab=c["dsrc3"], dsave_times=c["dts"], dt1=dt1_3)
    yf3, na3, nr3, st3, S3, dyf3, dS3, tst3 = (np.asarray(x) for x in C.run(h3, in3, max_steps=20000, block=32))
    return dict(t1=t1, sw=sw, t2=t2, run3=run3, yf1=yf1, na1=na1, nr1=nr1, st1=st1, S1=S1, dyf1=dyf1, dS1=dS1, tst1=tst1, y20=y20,
                dy20=dy20, yf2=yf2, na2=na2, nr2=nr2, st2=st2, S2=S2, dyf2=dyf2, dS2=dS2, tst2=tst2, yf3=yf3, na3=na3, nr3=nr3, st3=st3,
                S3=S3, dyf3=dyf3, dS3=dS3, tst3=tst3)


def _one(h1, h2, h3, c, **kw):
    ol = OL.build_onelaunch_tan3(h1, h2, h3, remap, SEL)
    inp = ol.prepare(c["y0"], c["p"], t0=c["t0"], t_switch=c["tsw"], t_stop2=c["tst2"], t_end=c["tend"], rtol=c["rtol"], atol=c["atol"],
                     tab=c["tab"], group=c["group"], save_times=c["ts"], srctab=c["srctab"], srctab3=c["srctab3"], live=c["live"],
                     dy0=c["dy0"], dparams=c["dp"], dtab=c["dtab"], dsrctab=c["dsrc"], dsrctab3=c["dsrc3"], dsave_times=c["dts"],
                     dt1=c["dt1"], dt_end=c["dt_end"], **kw)
    return ol, inp, {k: np.asarray(v) for k, v in ol.run(inp, max_steps=20000).items()}


def _early(c):
    """t0 after the first save of each trajectory's group, before t1 (a caller whose earlier launch 0 owns those saves, as
    GRAVITAX's E2E_MNU_L0): phase 1 returns 4 there, as the chain's launch 1, and phase 2 must still run."""
    ts = c["ts"][c["group"]]
    t1 = np.minimum(c["tsw"], c["tend"])
    return dict(c, t0=np.minimum(0.5 * (ts[:, 0] + ts[:, 1]), 0.5 * t1))


def _early_live(c):
    ts = c["ts"][c["group"]]
    return np.any(c["live"][c["group"]].astype(bool) & (ts < c["t0"][:, None]), axis=1)


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("precs", [(None, None, None), ("mixed", "float32", None), ("p32", "p32", "p32")])
def test_three_phase_one_launch_equals_chain(precs, early):
    f32 = precs[0] == "p32"
    rs, rd = (2e-4, 2e-3) if f32 else (1e-11, 1e-10)        # phases 2 and 3 against the chain: the remap's round-off
    h1, h2, h3 = _builds(*precs)
    c = _early(_case()) if early else _case()
    el = _early_live(c)
    assert el.sum() >= (5 if early else 0) and (el & c["switching"]).sum() >= (3 if early else 0) and (early or not el.any())
    ch = _chain(h1, h2, h3, c)
    ol, inp, o = _one(h1, h2, h3, c)
    n = c["y0"].shape[0]
    sw, t2, run3 = ch["sw"], ch["t2"], ch["run3"]
    t1 = ch["t1"]
    # the case covers: phase 3 runs, zero-length phase 2, zero-length phase 3, t_stop2 on a save, no switch
    assert run3.sum() >= 4 and (~run3).sum() >= 2 and np.any(run3 & (t2 == t1[sw])) and len(sw) < n
    assert np.any(np.isin(t2, c["ts"][c["group"][sw]]))
    # phase 1: bitwise counts, statuses (launch 1 returns 4 on switching trajectories; phase 1 only with live saves before
    # t0, then phase 2 still runs), tangent statuses
    assert np.array_equal(o["n_acc1"], ch["na1"]) and np.array_equal(o["n_rej1"], ch["nr1"])
    assert np.array_equal(o["status1"], np.where(el, 4, np.where(c["switching"], 0, ch["st1"])))
    assert np.all(o["status2"][c["switching"]] >= 0)
    assert np.array_equal(o["tstatus1"], ch["tst1"])
    ts = c["ts"][c["group"]]                                       # (n, NS)
    own1 = ts <= t1[:, None]
    for i in range(n):
        m = own1[i]
        assert np.array_equal(o["S"][i, m], ch["S1"][i, m], equal_nan=True)
        assert np.array_equal(o["dS"][:, i, m], ch["dS1"][:, i, m], equal_nan=True)
    for r, i in enumerate(sw):
        own2 = ~own1[i] & (ts[i] <= t2[r])
        own3 = ts[i] > t2[r]
        assert np.allclose(o["S"][i, own2], ch["S2"][r, own2], rtol=rs, atol=rs * 1e-2, equal_nan=True)
        assert np.allclose(o["dS"][:, i, own2], ch["dS2"][:, r, own2], rtol=rd, atol=rd * 1e-2, equal_nan=True)
        assert np.allclose(o["S"][i, own3], ch["S3"][r, own3], rtol=rs, atol=rs * 1e-2, equal_nan=True)
        assert np.allclose(o["dS"][:, i, own3], ch["dS3"][:, r, own3], rtol=rd, atol=rd * 1e-2, equal_nan=True)
        # phase 2: equal step counts, statuses (the chain's launch 2 returns 4: saves outside [t1, t2]), tangent statuses
        assert (f32 or (o["n_acc2"][i] == ch["na2"][r] and o["n_rej2"][i] == ch["nr2"][r]))
        assert o["status2"][i] == (0 if ch["st2"][r] == 4 else ch["st2"][r])
        assert np.array_equal(o["tstatus2"][:, i], ch["tst2"][:, r])
        assert np.allclose(o["y20"][:, i], ch["y20"][r], rtol=1e-13, atol=1e-15)
        assert np.allclose(o["dy20"][:, i], ch["dy20"][:, r], rtol=1e-12, atol=1e-14)
        assert np.allclose(o["y2f"][:, i], ch["yf2"][:, r], rtol=rs, atol=rs * 1e-2)
        assert np.allclose(o["dy2f"][:, i], ch["dyf2"][:, r], rtol=rd, atol=rd * 1e-2)
        if run3[r]:
            assert (f32 or (o["n_acc3"][i] == ch["na3"][r] and o["n_rej3"][i] == ch["nr3"][r])) and o["n_acc3"][i] > 0
            assert o["status3"][i] == (0 if ch["st3"][r] == 4 else ch["st3"][r])
            assert np.array_equal(o["tstatus3"][:, i], ch["tst3"][:, r])
            assert np.allclose(o["yf"][:D3, i], ch["yf3"][:, r], rtol=rs, atol=rs * 1e-2)
            assert np.allclose(o["dyf"][:, i, :D3], ch["dyf3"][:, r], rtol=rd, atol=rd * 1e-2)
            assert np.all(np.isnan(o["yf"][D3:, i]))
        else:                                   # zero-length phase 3: not run; the chain's launch 3 takes no step
            assert o["status3"][i] == -1 and o["n_acc3"][i] == 0 and ch["na3"][r] == 0 and np.all(o["tstatus3"][:, i] == 0)
            assert np.array_equal(o["yf"][:D2, i], o["y2f"][:, i])
        if t2[r] == t1[i]:                      # zero-length phase 2
            y20 = o["y20"][:, i].astype(np.float32).astype(np.float64) if f32 else o["y20"][:, i]    # float32 phases: narrowed
            assert o["n_acc2"][i] == 0 and np.array_equal(o["y2f"][:, i], y20)
    ns_ = np.where(~c["switching"])[0]
    assert np.all(o["status2"][ns_] == -1) and np.all(o["status3"][ns_] == -1)
    assert np.array_equal(o["yf"][:, ns_], ch["yf1"][:, ns_].astype(np.float64))
    # NaN only where the chain's merged outputs have NaN: live saves before t0 (dead saves 0, no failure here)
    live = c["live"][c["group"]].astype(bool)
    before = ts < c["t0"][:, None]
    assert not np.any(np.isnan(o["S"][live & ~before])) and not np.any(np.isnan(o["dS"][:, live & ~before]))
    assert np.all(np.isnan(o["S"][live & before])) and np.all(np.isnan(o["dS"][:, live & before]))
    assert np.all(o["S"][~live] == 0) and np.all(o["dS"][:, ~live] == 0)
    # the schedule does not change any trajectory's arithmetic; jit
    o2 = {k: np.asarray(v) for k, v in ol.run(dict(inp, tmap=jnp.zeros((0,), jnp.int32)), max_steps=20000).items()}
    for k in o:
        assert np.array_equal(o[k], o2[k], equal_nan=True), k
    o3 = jax.jit(lambda d: ol.run(d, max_steps=20000))(inp)
    assert np.array_equal(np.asarray(o3["dS"]), o["dS"], equal_nan=True)


@pytest.mark.parametrize("early", [False, True])
def test_three_phase_no_phase3_equals_two_phase(early):
    """t_stop2 >= t_end everywhere: no phase 3, and S, dS, counts, statuses equal the two-phase one launch's bit for bit (also
    with t0 after the first saves: both kernels run phase 2 after phase 1's status 4)."""
    h1, h2, h3 = _builds()
    c = _early(_case()) if early else _case()
    c = dict(c, tst2=np.full_like(c["tst2"], 50.0))
    _, _, o = _one(h1, h2, h3, c)
    ol2 = OL.build_onelaunch_tan(h1, h2, remap)
    inp2 = ol2.prepare(c["y0"], c["p"], t0=c["t0"], t_switch=c["tsw"], t_end=c["tend"], rtol=c["rtol"], atol=c["atol"], tab=c["tab"],
                       group=c["group"], save_times=c["ts"], srctab=c["srctab"], live=c["live"], dy0=c["dy0"], dparams=c["dp"],
                       dtab=c["dtab"], dsrctab=c["dsrc"], dsave_times=c["dts"], dt1=c["dt1"], dt_end=c["dt_end"])
    o2 = {k: np.asarray(v) for k, v in ol2.run(inp2, max_steps=20000).items()}
    for k in ("S", "dS", "yf", "dyf", "y20", "dy20", "n_acc1", "n_rej1", "status1", "n_acc2", "n_rej2", "status2", "tstatus1",
              "tstatus2"):
        assert np.array_equal(o[k], o2[k], equal_nan=True), k
    sw = c["switching"]
    assert np.all(o["status3"][sw] == -1) and np.all(o["n_acc3"] == 0) and np.all(o["tstatus3"] == 0)
    assert np.all(o2["status2"][sw] >= 0) and (not early or np.all(o2["status1"][_early_live(c)] == 4))


def test_three_phase_failed_phase2_fills():
    """max_steps too small for phase 2: phase 3 does not run (status3 -2), its live saves NaN, dead saves 0."""
    h1, h2, h3 = _builds()
    c = _case()
    ol = OL.build_onelaunch_tan3(h1, h2, h3, remap, SEL)
    inp = ol.prepare(c["y0"], c["p"], t0=c["t0"], t_switch=c["tsw"], t_stop2=c["tst2"], t_end=c["tend"], rtol=c["rtol"], atol=c["atol"],
                     tab=c["tab"], group=c["group"], save_times=c["ts"], srctab=c["srctab"], srctab3=c["srctab3"], live=c["live"],
                     dy0=c["dy0"], dparams=c["dp"], dtab=c["dtab"], dsrctab=c["dsrc"], dsrctab3=c["dsrc3"], dsave_times=c["dts"],
                     dt1=c["dt1"], dt_end=c["dt_end"])
    o = {k: np.asarray(v) for k, v in ol.run(inp, max_steps=6).items()}
    t1 = np.minimum(c["tsw"], c["tend"])
    t2 = np.maximum(t1, np.minimum(c["tst2"], c["tend"]))
    bad = (o["status1"] == 0) & (t1 < c["tend"]) & (o["status2"] != 0) & (t2 < c["tend"])
    assert bad.any()
    for i in np.where(bad)[0]:
        assert o["status3"][i] == -2 and o["n_acc3"][i] == 0
        ts, lv = c["ts"][c["group"][i]], c["live"][c["group"][i]].astype(bool)
        m = ts > t2[i]
        assert np.all(np.isnan(o["S"][i, m & lv])) and np.all(o["S"][i, m & ~lv] == 0)
        assert np.all(np.isnan(o["dS"][:, i, m & lv])) and np.all(o["dS"][:, i, m & ~lv] == 0)


def test_three_phase_refusals():
    h1, h2, h3 = _builds()
    with pytest.raises(ValueError, match="sel has"):
        OL.build_onelaunch_tan3(h1, h2, h3, remap, (0,))
    with pytest.raises(ValueError, match="lie in"):
        OL.build_onelaunch_tan3(h1, h2, h3, remap, (0, 3))
    h4 = C.build(f3, D3, P, L, device="cpu", controller="gravitax", norm_idx=[0, 1], tangents=2, sources=src3, src_row=NSROW3, live=True)
    with pytest.raises(ValueError, match="nt differ"):
        OL.build_onelaunch_tan3(h1, h2, h4, remap, SEL)
    hp = C.build(f3, D3, P, L, device="cpu", controller="gravitax", norm_idx=[0, 1], tangents=NT, sources=src3, src_row=NSROW3, live=True,
                 precision="float32", tan_check="off")
    with pytest.raises(ValueError, match="precisions differ"):
        OL.build_onelaunch_tan3(h1, h2, hp, remap, SEL)
    with pytest.raises(ValueError, match="D2 <= D1"):          # yf / dyf are [D1, n]: the later phases may not be larger
        OL.build_onelaunch_tan3(h2, h1, h3, lambda t, y, p, tab: jnp.concatenate([y, y[:1]]), SEL)


_BASE = "e995edb5"


def _base_module():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        txt = subprocess.run(["git", "show", f"{_BASE}:gradsolve/cuda/onelaunch.py"], cwd=here, capture_output=True, text=True,
                             check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git or commit {_BASE} not available")
    spec = importlib.util.spec_from_loader("_onelaunch_base", loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(txt, f"{_BASE}:onelaunch.py", "exec"), mod.__dict__)
    return mod


# Phase 2's start condition after TAN_START_AFTER_SAVES: the only change of the two-phase tangent driver since the base.
_GATE_NEW = "  if (t1 < te && (s1 == 0 || s1 == 4)) {   // 4: live saves before t0 (phase 1's window ends at t1): a launch 1's own 4\n"
_GATE_OLD = "  if (t1 < te && s1 == 0) {\n"


# The generated sources differ from the base commit's by the phase-2 tolerance factor tol2 (a struct field, the phase-2 solver call's tolerances, one
# FFI attribute) and by nothing else: _undo_tol2 puts the base text back, so the comparisons below still say "nothing else changed".
_TOL2_BACK = (
    ("  double tol2;              // phase 2's tolerances are rtol, atol times tol2 (1.0: the same as phase 1's)\n", ""),
    ("a.rtol[j] * a.tol2, a.atol[j] * a.tol2", "a.rtol[j], a.atol[j]"),
    ("(R2)(a.rtol[j] * a.tol2), (R2)(a.atol[j] * a.tol2)", "(R2)a.rtol[j], (R2)a.atol[j]"),
    ("(R)(a.rtol[j] * a.tol2), (R)(a.atol[j] * a.tol2)", "(R)a.rtol[j], (R)a.atol[j]"),
    ("int64_t s_caller, double tol2) {", "int64_t s_caller) {"),
    (" a->tol2 = tol2;", ""),
    ('.Attr<int64_t>("s_caller").Attr<double>("tol2")', '.Attr<int64_t>("s_caller")'),
    ("int64_t block, int64_t s_caller, double tol2\n", "int64_t block, int64_t s_caller\n"),
    ("s_caller, tol2);", "s_caller);"),
    ("int64_t max_steps, int64_t block, double tol2\n", "int64_t max_steps, int64_t block\n"),
    ("OTRI& tst, int64_t max_steps, double tol2) {", "OTRI& tst, int64_t max_steps) {"),
    ('.Attr<int64_t>("block").Attr<double>("tol2")', '.Attr<int64_t>("block")'),
    ("cnt, tst, max_steps, tol2)", "cnt, tst, max_steps)"),
)


def _undo_tol2(text):
    for new, old in _TOL2_BACK:
        text = text.replace(new, old)
    return text


def test_two_phase_and_forward_sources_unchanged():
    """The two-phase tangent one-launch generated source equals the base commit's except phase 2's start condition (one line); the forward
    one-launch sources are byte-identical to the base commit's."""
    base = _base_module()
    h1, h2, _ = _builds()
    for m in (OL, base):
        assert hasattr(m, "combined_source_tan")
    assert OL.TAN_START_AFTER_SAVES and not hasattr(base, "TAN_START_AFTER_SAVES")
    a = _undo_tol2(OL.combined_source_tan(h1.source, h2.source, OL.remap_tan_source(remap, D1, D2, P, L), D1, D2, P, L, NSROW, 3, NT))
    b = base.combined_source_tan(h1.source, h2.source, base.remap_tan_source(remap, D1, D2, P, L), D1, D2, P, L, NSROW, 3, NT)
    assert a.count(_GATE_NEW) == 1 and b.count(_GATE_OLD) == 1 and a.replace(_GATE_NEW, _GATE_OLD) == b
    a32 = _undo_tol2(OL.combined_source_tan(h1.source, h2.source, "/*r*/", D1, D2, P, L, NSROW, 3, NT, f32=True))
    b32 = base.combined_source_tan(h1.source, h2.source, "/*r*/", D1, D2, P, L, NSROW, 3, NT, f32=True)
    assert a32.count(_GATE_NEW) == 1 and a32.replace(_GATE_NEW, _GATE_OLD) == b32
    kw = dict(device="cpu", controller="gravitax", live=True)
    g1 = C.build(f1, D1, P, L, norm_idx=[0, 1], sources=src, src_row=NSROW, **kw)
    g2 = C.build(f2, D2, P, L, norm_idx=[0, 1], sources=src, src_row=NSROW, **kw)
    rc = OL.remap_source(remap, D1, D2, P, L)
    assert rc == base.remap_source(remap, D1, D2, P, L)
    assert (_undo_tol2(OL.combined_source(g1.source, g2.source, rc, "thread", D1, D2, P, L, NSROW, 3))
            == base.combined_source(g1.source, g2.source, rc, "thread", D1, D2, P, L, NSROW, 3))
    for nm in ("_HEAD", "_ARGS", "_DRIVER_THREAD", "_DRIVER_THREAD32", "_KERNEL_THREAD", "_DRIVER_WARP", "_FFI", "_ARGS_TAN",
               "_FFI_TAN"):
        assert _undo_tol2(getattr(OL, nm)) == getattr(base, nm), nm
    assert _undo_tol2(OL._DRIVER_TAN).replace(_GATE_NEW, _GATE_OLD) == base._DRIVER_TAN and OL._DRIVER_TAN3.count(_GATE_NEW) == 1
