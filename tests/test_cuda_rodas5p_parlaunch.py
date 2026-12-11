"""gradsolve.cuda.parlaunch: K warp builds in one launch equal each build's own launch (CPU builds, host emulation)."""
import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import cuda_rodas5p as C
from gradsolve.cuda import parlaunch as PL


def _f3(t, y, p, tab):
    return jnp.stack([-p[0] * y[0] + tab[0] * y[1] * jnp.sin(t), p[1] * y[0] - y[1] * (1.0 + tab[1]),
                      y[0] * y[1] - p[0] * y[2]])


def _f2(t, y, p, tab):
    return jnp.stack([-p[1] * y[0] + tab[2] * y[1], -50.0 * p[0] * (y[1] - jnp.cos(t))])


def _build(f, D, **kw):
    return C.build(f, D, 2, 4, layout="warp", warp_field="code", device="cpu", controller="gravitax", norm_idx=[0, 1],
                   lu_reciprocal=True, **kw)


def _inputs(h, n, seed, G=3):
    rng = np.random.default_rng(seed)
    y0 = 0.5 + rng.random((n, h.D))
    p = 0.5 + rng.random((n, 2))
    tab = 0.1 + rng.random((G, 4))
    group = rng.integers(0, G, n)
    t0 = 0.1 * rng.random(n)
    t1 = 1.0 + 2.0 * rng.random(n)
    t1[0] = t0[0]                                     # a zero-length lane
    return C.prepare_device(h, y0, p, t0=t0, t1=t1, rtol=1e-6, atol=1e-9, tab=tab, group=group, order="k")


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_parallel_equals_own_launches(order):
    hs = [_build(_f3, 3), _build(_f2, 2)]
    hs = [hs[i] for i in order]
    ins = [_inputs(h, n, 10 + i) for i, (h, n) in enumerate(zip(hs, (7, 5)))]
    own = [C.run(h, x, max_steps=5000, block=32) for h, x in zip(hs, ins)]
    ph = PL.build_parallel(hs)
    par = ph.run(ins, max_steps=5000, block=32)
    for (a, b) in zip(own, par):
        for u, v in zip(a, b):
            assert np.array_equal(np.asarray(u), np.asarray(v)), (np.asarray(u), np.asarray(v))
    assert int(np.asarray(par[0][1]).sum()) > 0


def test_parallel_three_builds_and_jit():
    import jax
    hs = [_build(_f2, 2), _build(_f3, 3), _build(_f2, 2, fmad=True)]
    ins = [_inputs(h, n, 20 + i) for i, (h, n) in enumerate(zip(hs, (4, 6, 3)))]
    own = [C.run(h, x, max_steps=5000, block=32) for h, x in zip(hs, ins)]
    ph = PL.build_parallel(hs)
    par = jax.jit(lambda xs: ph.run(xs, max_steps=5000, block=32))(ins)
    for a, b in zip(own, par):
        for u, v in zip(a, b):
            assert np.array_equal(np.asarray(u), np.asarray(v))


def test_parallel_refusals():
    h3 = _build(_f3, 3)
    with pytest.raises(ValueError, match="at least two"):
        PL.build_parallel([h3])
    ht = C.build(_f2, 2, 2, 4, device="cpu", controller="gravitax", norm_idx=[0, 1])      # per-thread layout
    with pytest.raises(ValueError, match="warp"):
        PL.build_parallel([h3, ht])
    hp = C.build(_f2, 2, 3, 4, layout="warp", warp_field="code", device="cpu", controller="gravitax", norm_idx=[0, 1])
    with pytest.raises(ValueError, match="P and L"):
        PL.build_parallel([h3, hp])
    ph = PL.build_parallel([h3, _build(_f2, 2)])
    with pytest.raises(ValueError, match="one input dict per build"):
        ph.run([_inputs(h3, 3, 1)])


# ---- build_chain: chained phases per trajectory in one launch vs the phases launched one by one with the gathers in JAX ----
def _f4(t, y, p, tab):
    return jnp.stack([-p[0] * y[0] + y[3] * tab[3], -y[1] + p[1] * y[2], y[0] - 2.0 * y[2], -p[1] * y[3] + jnp.cos(t) * tab[0]])


def _chain_reference(hs, y0, p, t0, tend, dt0, rtol, atol, tab, group, node, act, rule, idx):
    """The chain as separate launches (prepare_device + run per phase) with the hand-off in numpy / jnp."""
    n = t0.size
    K = len(hs)
    tcur, dtc = t0.copy(), dt0.copy()
    last = np.full(n, -1)
    state = [None] * n
    cnt = np.zeros((3 * K, n), np.int64)
    for k, h in enumerate(hs):
        lanes = np.where(act[k, node] != 0)[0]
        if not lanes.size:
            continue
        rows = []
        for lane in lanes:
            src = y0[:, lane] if last[lane] < 0 else state[lane]
            g = idx[(int(last[lane]), k)]
            rows.append(np.where(g >= 0, np.append(src, 0.0)[np.where(g >= 0, g, -1)], 0.0))
        yin = np.stack(rows)
        tk0 = tcur[lanes]
        tk1 = np.asarray(jnp.minimum(jnp.maximum(jnp.asarray(rule[k, node[lanes]]), jnp.asarray(tk0) * (1 + 1e-9)), jnp.asarray(tend[lanes])))
        inp = C.prepare_device(h, yin, p[:, lanes].T, t0=tk0, t1=tk1, rtol=rtol[lanes], atol=atol[lanes], dt0=dtc[lanes], tab=tab,
                               group=group[lanes], order="k")
        yf, na, nr, st = (np.asarray(x) for x in C.run(h, inp, max_steps=5000, block=32))
        for i, lane in enumerate(lanes):
            state[lane] = yf[:, i]
        dtc[lanes] = np.asarray((jnp.asarray(tk1) - jnp.asarray(tk0)) / jnp.maximum(jnp.asarray(na), 1))
        tcur[lanes] = tk1
        last[lanes] = k
        cnt[3 * k, lanes], cnt[3 * k + 1, lanes], cnt[3 * k + 2, lanes] = na, nr, st
    return state, last, cnt


@pytest.mark.parametrize("use_tmap", [False, True])
def test_chain_equals_phase_by_phase(use_tmap):
    hs = [_build(_f3, 3), _build(_f2, 2), _build(_f4, 4)]
    rng = np.random.default_rng(5)
    NK, G = 6, 3
    n = NK * G
    node = np.tile(np.arange(NK), G).astype(np.int32)
    group = np.repeat(np.arange(G), NK).astype(np.int32)
    act = np.array([[1, 1, 1, 0, 1, 1], [1, 0, 1, 1, 1, 0], [1, 1, 0, 1, 1, 1]], np.int32)
    rule = np.array([[0.6, 0.7, 0.8, 0.9, 1.0, 0.05], [1.2, np.inf, 1.4, 1.5, 1.6, 1.7], [np.inf] * NK])
    y0 = 0.5 + rng.random((5, n))
    p = 0.5 + rng.random((2, n))
    t0 = np.full(n, 0.1)
    tend = 1.5 + rng.random(n)
    tend[3] = 0.1                                       # zero-length phases on this lane
    dt0 = np.full(n, 0.1)
    rtol, atol = np.full(n, 1e-6), np.full(n, 1e-9)
    tab = 0.1 + rng.random((G, 4))
    idx = {(-1, 0): np.array([0, 2, 4]), (-1, 1): np.array([1, 3]), (-1, 2): np.array([0, 1, 2, 3]),
           (0, 1): np.array([2, 0]), (0, 2): np.array([0, 1, 2, -1]), (1, 2): np.array([1, -1, 0, -1])}
    ch = PL.build_chain(hs)
    g = ch.gather_table(idx)
    tmap = np.argsort(p[0], kind="stable").astype(np.int32) if use_tmap else None
    yl, cnt = ch.run(y0=y0, p=p, t0=t0, tend=tend, dt0=dt0, rtol=rtol, atol=atol, tab=tab, group=group, node=node, act=act, rule=rule,
                     gidx=g, tmap=tmap, max_steps=5000, block=32)
    yl, cnt = np.asarray(yl), np.asarray(cnt)
    state, last, cref = _chain_reference(hs, y0, p, t0, tend, dt0, rtol, atol, tab, group, node, act, rule, idx)
    assert np.array_equal(cnt, cref)
    for lane in range(n):
        d = state[lane].size
        assert np.array_equal(yl[:d, lane], state[lane]), (lane, yl[:d, lane], state[lane])
        assert np.all(np.isnan(yl[d:, lane]))
    assert cnt[0].sum() > 0 and cnt[3].sum() > 0 and cnt[6].sum() > 0


def test_chain_jit():
    import jax
    hs = [_build(_f3, 3), _build(_f2, 2)]
    ch = PL.build_chain(hs)
    n, NK = 4, 2
    node = np.tile(np.arange(NK), 2).astype(np.int32)
    kw = dict(y0=np.ones((3, n)), p=np.ones((2, n)), t0=np.zeros(n), tend=np.full(n, 1.0), dt0=np.full(n, 0.1), rtol=np.full(n, 1e-6),
              atol=np.full(n, 1e-9), tab=np.full((2, 4), 0.3), group=np.repeat(np.arange(2), NK).astype(np.int32), node=node,
              act=np.ones((2, NK), np.int32), rule=np.array([[0.5, 0.6], [np.inf, np.inf]]),
              gidx=ch.gather_table({(-1, 0): np.arange(3), (0, 1): np.array([0, 1])}))
    a = ch.run(**kw, max_steps=5000)
    with jax.default_device(jax.devices("cpu")[0]):          # CPU builds: the jitted call runs on the CPU platform
        b = jax.jit(lambda d: ch.run(**d, max_steps=5000))(kw)
    for u, v in zip(a, b):
        assert np.array_equal(np.asarray(u), np.asarray(v), equal_nan=True)
