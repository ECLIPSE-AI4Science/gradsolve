"""layout="warp" (opt-in): one warp per trajectory; the CPU build runs the same phase code as a host emulation.

Checks (CPU builds): the default source is untouched by the option; warp_field="code" (generated field on lane 0)
is bitwise equal to the per-thread build, with saves, a live mask, both controllers and two residual tests;
warp_field="matvec" (J(t_i) Y_i) agrees to round-off on a right-hand side homogeneous linear in y, and is refused
for one that is not; the linearity walk; the CUDA source carries the warp kernel and its launch. D = 40 > 32
exercises the second component per lane. The card itself is not tested here (no nvcc).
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


def _nonlin(t, y, p):
    return _lin(t, y, p) + jnp.concatenate([jnp.zeros(D - 1), -p[1] * y[:1] * y[:1]])


def _src(t, y, p, s):
    return jnp.stack([y[0] * s[0], y[5] + y[39] * s[1], y[33] - y[2] * t])


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(29112026)
    n = 7
    y0 = rng.uniform(0.5, 1.5, size=(n, D))
    params = np.stack([rng.uniform(20.0, 200.0, n), rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.5, n)], 1)
    ts = np.concatenate([[0.0], np.linspace(0.05, 2.0, 23)])          # a save at t0 and 23 later ones
    srctab = np.stack([np.linspace(1.0, 2.0, ts.size), np.linspace(-1.0, 1.0, ts.size)], 1).reshape(1, -1)
    live = (np.arange(ts.size) % 5 != 3).astype(np.int32)[None, :]    # some dead saves
    return dict(y0=y0, params=params, ts=ts[None, :], srctab=srctab, live=live, n=n)


def _run(h, d, live=False):
    kw = dict(t0=0.0, t1=2.0, rtol=1e-6, atol=1e-9, save_times=d["ts"], srctab=d["srctab"],
              group=np.zeros(d["n"], np.int32))
    if live:
        inp = C.prepare_device(h, jnp.asarray(d["y0"]), jnp.asarray(d["params"]), live=jnp.asarray(d["live"]),
                               **{k: jnp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in kw.items()})
    else:
        inp = C.prepare(h, d["y0"], d["params"], **kw)
    return [np.asarray(x) for x in C.run(h, inp, max_steps=20000, block=32)]


def _same(a, b):
    for x, y in zip(a, b):
        assert np.array_equal(x, y, equal_nan=True)


def test_default_source_unchanged_by_the_option():
    pieces = _cg.pieces_from_jax(_lin, D, 3, 0)
    a = _cg.generate(pieces, D, 3, 0)
    b = _cg.generate(pieces, D, 3, 0, layout="thread", warp_field="code")
    assert a.source == b.source and a.key == b.key
    assert "GS_LAYOUT_WARP" not in a.source and "solve_one_warp" not in a.source
    with pytest.raises(ValueError, match="layout must be one of"):
        _cg.generate(pieces, D, 3, 0, layout="lanes")


def test_linearity_walk():
    assert _cg.rhs_linear_in_y(_lin, D, 3, 0) == (True, "")
    ok, why = _cg.rhs_linear_in_y(_nonlin, D, 3, 0)
    assert not ok and "output 39" in why
    ok, why = _cg.rhs_linear_in_y(lambda t, y, p: y * p[0] + t, 2, 1, 0)
    assert not ok and "affine" in why


@pytest.mark.parametrize("ctrl", ["gradsolve", "gravitax"])
def test_warp_code_bitwise_equal_to_per_thread(data, ctrl):
    kw = dict(sources=_src, src_row=2, device="cpu", residual_check="componentwise")
    if ctrl == "gravitax":
        kw.update(controller="gravitax", norm_idx=(0, 1, 2, 35, 36, 39), psi_guard=(0.001, 1, 38),
                  residual_check="normwise_cheap")
    h0 = C.build(_lin, D, 3, 0, **kw)
    hw = C.build(_lin, D, 3, 0, layout="warp", warp_field="code", **kw)
    assert hw.gen.key != h0.gen.key and "rodas5p_warp_kernel" in hw.source
    r0, rw = _run(h0, data), _run(hw, data)
    assert np.all(r0[3] == 0) and r0[1].min() > 5
    _same(rw, r0)


def test_warp_code_bitwise_with_live_mask_and_lu_reciprocal(data):
    kw = dict(sources=_src, src_row=2, device="cpu", controller="gravitax", norm_idx=tuple(range(6)),
              psi_guard=(0.001, 1, 38), residual_check="normwise_cheap", live=True, lu_reciprocal=True)
    h0 = C.build(_lin, D, 3, 0, **kw)
    hw = C.build(_lin, D, 3, 0, layout="warp", warp_field="code", **kw)
    r0, rw = _run(h0, data, live=True), _run(hw, data, live=True)
    dead = data["live"][0] == 0
    assert np.all(r0[4][:, dead, :] == 0)
    _same(rw, r0)


def test_warp_matvec_matches_to_round_off(data):
    kw = dict(sources=_src, src_row=2, device="cpu", controller="gravitax", norm_idx=tuple(range(6)),
              psi_guard=(0.001, 1, 38), residual_check="normwise_cheap")
    h0 = C.build(_lin, D, 3, 0, **kw)
    hw = C.build(_lin, D, 3, 0, layout="warp", **kw)            # warp_field="matvec" is the layout's default
    assert "#define GSW_MATVEC 1" in hw.source and "#define GSW_NCT 6" in hw.source
    r0, rw = _run(h0, data), _run(hw, data)
    assert np.all(rw[3] == 0)
    assert np.abs(rw[1].astype(int) - r0[1]).max() <= 2 and np.abs(rw[2].astype(int) - r0[2]).max() <= 2
    S0, S = r0[4], rw[4]
    pk = np.max(np.abs(S0), axis=1, keepdims=True)
    assert np.max(np.abs(S - S0) / pk) < 1e-5
    assert np.max(np.abs(rw[0] - r0[0]) / np.max(np.abs(r0[0]), axis=0)) < 1e-5


def test_warp_matvec_refuses_a_nonlinear_rhs_and_code_accepts_it(data):
    with pytest.raises(ValueError, match="homogeneous linear in y"):
        C.build(_nonlin, D, 3, 0, sources=_src, src_row=2, device="cpu", layout="warp")
    kw = dict(sources=_src, src_row=2, device="cpu", residual_check="componentwise")
    h0 = C.build(_nonlin, D, 3, 0, **kw)
    hw = C.build(_nonlin, D, 3, 0, layout="warp", warp_field="code", **kw)
    _same(_run(hw, data), _run(h0, data))


def test_warp_refuses_unsupported_options():
    for bad in (dict(safeguard_stats=True), dict(cpu_threads=True), dict(tangents=1, tan_errnorm=True,
                                                                       controller="gravitax")):
        with pytest.raises(ValueError, match="layout='warp' takes no"):
            C.build(_lin, D, 3, 0, sources=_src, src_row=2, device="cpu", layout="warp", warp_field="code", **bad)


def test_cuda_source_routes_the_launch_and_the_host_loop():
    pieces = _cg.pieces_from_jax(_lin, D, 3, 0)
    g = _cg.generate(pieces, D, 3, 0, layout="warp", warp_field="matvec", warp_linear=True,
                     saves=_cg.save_pieces_from_jax(_src, D, 3, 2))
    s = g.source
    assert s.count("rodas5p_warp_kernel<<<grid, bs, gsw_smem, stream>>>(") == 1
    assert "const char* gsw_why = gsw_launch_setup(n, &grid, &bs, &gsw_smem);" in s
    # the shared-memory opt-in is per library and per launch (a static local of an inline function is one GNU unique
    # object across every loaded library: a second same-size build skipped its opt-in, seen on an H200); failures report
    assert "static const char* gsw_launch_setup(" in s and "gsw_smem_set" not in s
    assert "gsw_launch_report(e, grid, bs, gsw_smem)" in s
    assert "rodas5p_kernel<<<" not in s
    assert s.count("int st = solve_one_warp(y, pl, tb, t0[j]") == 2
    assert "__device__ int gsw_jptr_d[" in s and "__ldg(&name##_d[i])" in s
    assert s.index("struct WarpShared") < s.index("// One thread per trajectory, SoA I/O")
