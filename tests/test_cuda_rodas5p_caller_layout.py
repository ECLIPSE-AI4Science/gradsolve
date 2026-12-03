"""run() writes the saved sources in the caller's layout and order from the kernel itself.

Before, run() gathered the kernel's SoA ``S[NSAVE * NSRC, n]`` (and the tangents' ``dS``) by the trajectory
permutation and transposed them on the device, a full copy each. Now the kernel writes ``(n, NSAVE, NSRC)`` and
``(NT, n, NSAVE, NSRC)`` directly. These tests hold run()'s outputs to the previous output path bitwise: ``_run_before``
is a copy of run() and _run_tan as they were before the output-layout change, calling the FFI bridge with its defaults (the kernel's SoA in
the kernel's order, the same FFI outputs as before). CPU builds, Robertson with copy sources.
"""
from __future__ import annotations

import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import _ffi_bridge
from gradsolve.cuda import cuda_rodas5p as C

pytestmark = pytest.mark.skipif(not (shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")),
                                reason="no host C++ compiler on PATH")

NT = 4
K = np.array([0.04, 3.0e7, 1.0e4])
GRAV = dict(controller="gravitax", norm_idx=(0, 1, 2), psi_guard=(0.001, 0, 1))


def _robertson(t, y, p):
    # Robertson (1966), Hairer-Wanner II, section IV.1; p = (0.04, 3e7, 1e4)
    return jnp.array([-p[0] * y[0] + p[2] * y[1] * y[2],
                      p[0] * y[0] - p[2] * y[1] * y[2] - p[1] * y[1] ** 2,
                      p[1] * y[1] ** 2])


def _run_before(h, inputs, *, max_steps=20000, block=128, raw=False, max_rec=None):
    """run() before the output-layout change (forward path and _run_tan), verbatim but for names."""
    inv = inputs.get("inv")
    stats = h.has_stats
    if h.nt or h.live:
        return _run_tan_before(h, inputs, inv, int(max_steps), int(block), raw,
                               int(max_steps if max_rec is None else max_rec))
    if not h.has_saves:
        out = _ffi_bridge.call_rodas5p_fwd(
            h.targets["fwd"], h.D, inputs["y0"], inputs["p"], inputs["t0"], inputs["t1"],
            inputs["dt0"], inputs["rtol"], inputs["atol"], inputs["tab"], inputs["group"],
            int(max_steps), int(block), stats=stats)
        yf, na, nr, st = out[:4]
        extra = ()
    else:
        out = _ffi_bridge.call_rodas5p_fwd_saves(
            h.targets["fwd"], h.D, h.nsrc, inputs["y0"], inputs["p"], inputs["t0"],
            inputs["t1"], inputs["dt0"], inputs["rtol"], inputs["atol"], inputs["tab"],
            inputs["group"], inputs["tsave"], inputs["srctab"], int(max_steps),
            int(block), src_dtype=h.src_dtype, stats=stats)
        yf, na, nr, st, S = out[:5]
        if inv is not None:
            S = S[:, inv]
        if not raw:
            n, nsave = S.shape[1], S.shape[0] // h.nsrc
            S = jnp.transpose(jnp.reshape(S, (nsave, h.nsrc, n)), (2, 0, 1))
        extra = (S,)
    if inv is not None:
        yf, na, nr, st = yf[:, inv], na[inv], nr[inv], st[inv]
    if stats:
        cnt, tf = out[-2], out[-1]
        if inv is not None:
            cnt, tf = cnt[:, inv], tf[inv]
        extra = extra + (cnt.T, tf)
    return (yf, na, nr, st) + extra


def _run_tan_before(h, inputs, inv, max_steps, block, raw, max_rec=0):
    stats, saves = h.has_stats, h.has_saves
    mode = getattr(h.gen, "dt_mode", "")
    out = _ffi_bridge.call_rodas5p_fwd_tan(
        h.targets["fwd"], h.D, h.nt, h.nsrc if saves else 0, inputs, max_steps, block,
        saves=saves, src_dtype=h.src_dtype if saves else jnp.float64, stats=stats,
        dt_mode=mode, max_rec=max_rec)
    yf, na, nr, st = out[:4]
    i = 4
    extra = ()
    if saves:
        S = out[i]
        i += 1
        if inv is not None:
            S = S[:, inv]
        if not raw:
            n, nsave = S.shape[1], S.shape[0] // h.nsrc
            S = jnp.transpose(jnp.reshape(S, (nsave, h.nsrc, n)), (2, 0, 1))
        extra = (S,)
    if stats:
        cnt, tf = out[i], out[i + 1]
        i += 2
        if inv is not None:
            cnt, tf = cnt[:, inv], tf[inv]
        extra = extra + (cnt.T, tf)
    if inv is not None:
        yf, na, nr, st = yf[:, inv], na[inv], nr[inv], st[inv]
    if not h.nt:
        return (yf, na, nr, st) + extra
    dyf = out[i]
    i += 1
    if saves:
        dS = out[i]
        i += 1
    tst = out[i]
    i += 1
    rec = tuple(out[i:])
    if inv is not None:
        dyf, tst = dyf[:, :, inv], tst[:, inv]
        if saves:
            dS = dS[:, :, inv]
    tan = (jnp.transpose(dyf, (0, 2, 1)),)
    if saves:
        if not raw:
            NT_, _, n = dS.shape
            dS = jnp.transpose(jnp.reshape(dS, (NT_, -1, h.nsrc, n)), (0, 3, 1, 2))
        tan = tan + (dS,)
    if mode == "record":
        names = ("rt", "rh", "rtn", "sstep")[:len(rec)]
        return (yf, na, nr, st) + extra + tan + (tst, dict(zip(names, rec), nrec=na))
    return (yf, na, nr, st) + extra + tan + (tst,)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(20261113)
    n = 37
    p = np.tile(K, (n, 1)) * (1.0 + 0.3 * rng.uniform(size=(n, 3)))
    return dict(
        n=n, y0=np.tile([1.0, 0.0, 0.0], (n, 1)), p=p, group=np.arange(n) % 3,
        ts=np.array([[0.0, 0.7, 3.0, 11.0, 40.0], [0.0, 0.5, 2.0, 20.0, 39.0], [0.3, 1.0, 5.0, 30.0, 45.0]]),
        srow=0.1 + 0.01 * rng.uniform(size=(3, 20)),
        live=np.array([[1, 1, 0, 1, 1], [1, 0, 1, 1, 1], [1, 1, 1, 0, 1]], dtype=np.int32),
        d=dict(dy0=rng.normal(size=(NT, n, 3)) * 1e-4, dparams=rng.normal(size=(NT, n, 3)) * p[None] * 1e-1,
               dsrctab=rng.normal(size=(NT, 3, 5, 4)) * 1e-2, dsave_times=rng.normal(size=(NT, 3, 5)) * 1e-3,
               dt1=rng.normal(size=(NT, n)) * 1e-3),
        perm=rng.permutation(n))


def _prep(h, x, order, kw):
    saves, live, tan = "sources" in kw, bool(kw.get("live")), bool(kw.get("tangents"))
    a = dict(t0=0.0, t1=40.0, rtol=1e-6, atol=1e-10, group=x["group"],
             order=x["perm"] if order == "perm" else order)
    if saves:
        a.update(save_times=x["ts"], srctab=x["srow"])
        if live:
            a["live"] = x["live"]
    if tan:
        a.update({k: v for k, v in x["d"].items() if saves or k not in ("dsrctab", "dsave_times")})
    return C.prepare_device(h, x["y0"], x["p"], **a)


def _leaves(o):
    out = []
    for a in o:
        if isinstance(a, dict):
            out += [np.asarray(a[k]) for k in sorted(a)]
        else:
            out.append(np.asarray(a))
    return out


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and \
        np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


BUILDS = {
    "fwd": dict(),
    "fwd_saves": dict(sources="copy"),
    "fwd_saves_stats": dict(sources="copy", safeguard_stats=True),
    "fwd_saves_live": dict(sources="copy", live=True),
    "fwd_saves_f32_threads": dict(sources="copy", src_dtype="float32", cpu_threads=True),
    "tan": dict(tangents=NT),
    "tan_saves": dict(tangents=NT, sources="copy"),
    "tan_saves_live_stats": dict(tangents=NT, sources="copy", live=True, safeguard_stats=True),
    "tan_saves_live_threads": dict(tangents=NT, sources="copy", live=True, cpu_threads=True),
    "tan_saves_live_shared_grav": dict(tangents=NT, sources="copy", live=True, shared_primal=True, **GRAV),
}


@pytest.mark.parametrize("name", sorted(BUILDS))
def test_outputs_equal_the_previous_output_path(name, data):
    kw = BUILDS[name]
    h = C.build(_robertson, 3, 3, device="cpu", **kw)
    for order in ("k", "cosmo", None, "perm"):
        inp = _prep(h, data, order, kw)
        if order == "k":
            assert not np.array_equal(np.asarray(inp["inv"]), np.arange(data["n"]))
        for raw in (False, True):
            got = _leaves(C.run(h, inp, max_steps=20000, raw=raw))
            ref = _leaves(_run_before(h, inp, max_steps=20000, raw=raw))
            assert len(got) == len(ref), (name, order, raw)
            for i, (a, b) in enumerate(zip(got, ref)):
                assert _same(a, b), (name, order, raw, i, a.shape, b.shape)
    if "sources" in kw:                       # the saves really ran: NaN beyond t1 (group 2), and status 4
        o = C.run(h, _prep(h, data, "k", kw), max_steps=20000)
        assert np.isnan(np.asarray(o[4])).any() and (np.asarray(o[3]) == 4).any()


def test_record_and_replay_equal_the_previous_output_path(data):
    kw = dict(tangents=NT, sources="copy", live=True)
    hrec = C.build(_robertson, 3, 3, device="cpu", record=True, **kw)
    hrep = C.build(_robertson, 3, 3, device="cpu", replay=True, **kw)
    inp = _prep(hrec, data, "cosmo", kw)
    for raw in (False, True):
        o = C.run(hrec, inp, max_steps=20000, raw=raw, max_rec=4000)
        r = _run_before(hrec, inp, max_steps=20000, raw=raw, max_rec=4000)
        nrec = np.asarray(o[-1]["nrec"])
        for k in ("rt", "rh", "rtn"):                 # rows at or beyond a trajectory's record count are never written
            for x in (o[-1], r[-1]):
                x[k] = np.where(np.arange(np.shape(x[k])[0])[:, None] < nrec[None, :], np.asarray(x[k]), 0.0)
        assert all(_same(a, b) for a, b in zip(_leaves(o), _leaves(r)))
        rin = dict(_prep(hrep, data, "cosmo", kw), rt=o[-1]["rt"], rh=o[-1]["rh"], rtn=o[-1]["rtn"],
                   nrec=jnp.asarray(nrec, jnp.int32), sstep=jnp.asarray(o[-1]["sstep"], jnp.int32))
        rep = C.run_replay(hrep, _prep(hrep, data, "cosmo", kw), o[-1], raw=raw)
        ref = _run_tan_before(hrep, rin, None, int(np.shape(o[-1]["rt"])[0]), 128, raw)
        assert all(_same(a, b) for a, b in zip(_leaves(rep), _leaves(ref)))


def test_handler_refuses_a_wrong_layout(data):
    kw = dict(sources="copy")
    h = C.build(_robertson, 3, 3, device="cpu", **kw)
    inp = _prep(h, data, "cosmo", kw)
    n, nsave = data["n"], data["ts"].shape[1]
    sds = jax.ShapeDtypeStruct
    args = [inp[k] for k in ("y0", "p", "t0", "t1", "dt0", "rtol", "atol", "tab", "group", "tsave", "srctab")]
    head = (sds((3, n), jnp.float64), sds((n,), jnp.int32), sds((n,), jnp.int32), sds((n,), jnp.int32))
    attrs = dict(max_steps=np.int64(20000), block=np.int64(128))
    for shape, dst, why in (((n, nsave, h.nsrc + 1), jnp.zeros((0,), jnp.int32), "S must be"),
                            ((nsave * h.nsrc, n + 1), jnp.zeros((0,), jnp.int32), "S must be"),
                            ((n, nsave, h.nsrc), jnp.arange(3, dtype=jnp.int32), "sdst must have")):
        call = jax.ffi.ffi_call(h.targets["fwd"], head + (sds(shape, jnp.float64),), vmap_method="sequential")
        with pytest.raises(Exception, match=why):
            jax.block_until_ready(call(*args, dst, **attrs))
    with pytest.raises(ValueError, match="dst must have"):
        _ffi_bridge.call_rodas5p_fwd_saves(h.targets["fwd"], 3, h.nsrc, *args, 20000, dst=np.arange(3))
