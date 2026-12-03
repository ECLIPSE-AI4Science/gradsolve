"""Stage C of cuda_rodas5p (CPU host build): dense output and per-save sources.

(a) The continuous extension of one kernel step equals ``rodas5p_stages_and_dense`` +
    ``rodas5p_dense_eval`` (gradsolve/solvers/rodas5p_step.py) to <= 1e-12 relative at several
    theta, on the non-autonomous fields and on Robertson, HIRES, POLLU-20; theta = 1 gives
    y_next and theta = 0 gives y bitwise. This also verifies that _H_STORED applies to the
    stored-form stage vectors u_i (the reference uses H @ Gamma on the alpha/Gamma increments).
(b) The save machinery, both controllers:
    * a save at t0 returns y0 and a save at t1 returns the final state, bitwise (copy stub);
    * turning saves on does not change the mesh (y_final and counts bitwise equal);
    * a save outside [t0, t1] gives status 4 and NaN there, the other saves unchanged;
    * per-group save rows (different rows per group): the batch equals per-trajectory single
      runs bitwise;
    * a traced JAX sources function reading its srctab row equals the same function applied in
      JAX to a JAX dense-output reference on record_rodas5p's mesh (gradsolve controller,
      identical step counts), to <= 1e-10 of each channel's peak.

Imports only gradsolve (+ numpy, jax, pytest); problems come from test_cuda_rodas5p_step.
"""
from __future__ import annotations

import shutil

import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)

if shutil.which("c++") is None and shutil.which("clang++") is None and shutil.which("g++") is None:
    pytest.skip("no host C++ compiler for the CPU build", allow_module_level=True)

from gradsolve.cuda import cuda_rodas5p as C  # noqa: E402
from gradsolve.solvers.rodas5p_replay import record_rodas5p  # noqa: E402
from gradsolve.solvers.rodas5p_step import (  # noqa: E402
    rodas5p_dense_eval,
    rodas5p_stages_and_dense,
)
from tests.test_cuda_rodas5p_step import PROBLEMS, _states  # noqa: E402

_THETAS = np.array([0.0, 0.1, 0.25, 1.0 / 3.0, 0.5, 0.77, 0.9, 1.0])


@pytest.mark.parametrize("name", ["parity_nonaut", "order_nonaut", "robertson", "hires", "pollu"])
def test_dense_output_of_one_step(name):
    f, D, P, prow = PROBLEMS[name][:4]
    h = C.build(f, D, P, sources="copy", dense_prune=False)   # every component of y(theta)
    worst = 0.0
    for t, y in _states(name):
        for dt in PROBLEMS[name][8]:
            ys, yn, ok = C.dense_one(h, y, prow, t, dt, _THETAS)
            ynr, co = rodas5p_stages_and_dense(f, t, jnp.asarray(y), dt, jnp.asarray(prow))
            ref = np.array([np.asarray(rodas5p_dense_eval(co, float(th))) for th in _THETAS])
            if not np.isfinite(ref).all():
                assert not ok
                continue
            scale = np.abs(ref).max()
            err = np.abs(ys - ref).max() / scale
            assert err <= 1e-12, f"{name} t={t} h={dt}: dense output off by {err:.2e} relative"
            np.testing.assert_array_equal(ys[-1], yn)       # theta = 1 is y_next exactly
            np.testing.assert_array_equal(ys[0], y)         # theta = 0 is y exactly
            worst = max(worst, err)
    print(f"\n{name}: worst dense-output difference {worst:.1e} relative")


# ---- the save machinery ---------------------------------------------------------------------
def _hires_batch(n, seed=0):
    f, D, P, prow, u0, t0, t1 = PROBLEMS["hires"][:7]
    rng = np.random.default_rng(seed)
    y0 = np.tile(u0, (n, 1)) * np.clip(1 + 0.5 * rng.uniform(-0.5, 0.5, (n, D)), 0, None)
    return f, D, P, y0, np.tile(prow, (n, 1)), t0, t1


@pytest.mark.parametrize("controller", ["gradsolve", "gravitax"])
def test_saves_endpoints_mesh_and_out_of_range(controller):
    f, D, P, y0, p, t0, t1 = _hires_batch(4)
    kw = dict(rtol=1e-6, atol=1e-10, t0=t0, t1=t1)
    hs = C.build(f, D, P, controller=controller, sources="copy")
    h0 = C.build(f, D, P, controller=controller)
    ts = np.concatenate([[t0], np.linspace(1.0, t1, 40)])
    sr = np.zeros((1, ts.size * 4))
    r = C.solve(hs, y0, p, save_times=ts, srctab=sr, **kw)
    r0 = C.solve(h0, y0, p, **kw)
    assert r.sources.shape == (4, ts.size, 5)
    np.testing.assert_array_equal(r.sources[:, 0, :5], y0[:, :5])            # save at t0
    np.testing.assert_array_equal(r.sources[:, -1, :5], r.y_final[:, :5])    # save at t1
    np.testing.assert_array_equal(r.y_final, r0.y_final)                     # mesh unchanged
    np.testing.assert_array_equal(r.accepted_steps, r0.accepted_steps)
    np.testing.assert_array_equal(r.rejected_steps, r0.rejected_steps)
    # out of range on both sides: status 4, NaN there, every other save unchanged
    ts2 = np.concatenate([[t0 - 1.0], ts, [t1 * (1 + 1e-12)]])
    r2 = C.solve(hs, y0, p, save_times=ts2, srctab=np.zeros((1, ts2.size * 4)), check=False, **kw)
    assert (r2.status == 4).all()
    assert np.isnan(r2.sources[:, 0]).all() and np.isnan(r2.sources[:, -1]).all()
    np.testing.assert_array_equal(r2.sources[:, 1:-1], r.sources)
    np.testing.assert_array_equal(r2.y_final, r.y_final)
    with pytest.raises(RuntimeError, match="save time outside the span"):
        C.solve(hs, y0, p, save_times=ts2, srctab=np.zeros((1, ts2.size * 4)), **kw)


def _toy_sources(t, y, p, s):
    """A sources function reading its srctab row, t and p (traced by the scalar translator)."""
    return jnp.stack([y[0] * s[0], y[1] + s[1] * t, jnp.exp(-s[2]) * y[5] * p[0],
                      s[3] * y[6] * y[7], y[2] - y[3]])


@pytest.mark.parametrize("controller", ["gradsolve", "gravitax"])
def test_per_group_save_rows_batch_equals_single_runs(controller):
    f, D, P, y0, p, t0, t1 = _hires_batch(9, seed=4)
    rng = np.random.default_rng(5)
    G, NS = 3, 25
    ts = np.sort(rng.uniform(0.5, t1, (G, NS)), axis=1)
    ts[1, -1] = t1                                       # one row ends exactly at t1
    sr = rng.uniform(0.1, 2.0, (G, NS, 4))
    group = np.array([0, 1, 2, 2, 1, 0, 1, 2, 0], np.int32)
    h = C.build(f, D, P, controller=controller, sources=_toy_sources)
    kw = dict(rtol=1e-7, atol=1e-11, t0=t0, t1=t1)
    r = C.solve(h, y0, p, save_times=ts, srctab=sr, group=group, **kw)
    assert r.sources.shape == (9, NS, 5) and np.isfinite(r.sources).all()
    for i in range(9):
        g = group[i]
        s = C.solve(h, y0[i:i + 1], p[i:i + 1], save_times=ts[g], srctab=sr[g:g + 1], **kw)
        np.testing.assert_array_equal(r.sources[i], s.sources[0])
        np.testing.assert_array_equal(r.y_final[i], s.y_final[0])


def _jax_reference_saves(f, src, y0, prow, t0, dts, ts, srow):
    """JAX reference: replay the accepted mesh ``dts`` with rodas5p_stages_and_dense, evaluate
    the continuous extension at each save in (t, t + h], apply ``src``."""
    out = np.full((ts.size, 5), np.nan)
    y, t, j = jnp.asarray(y0), float(t0), 0
    pj = jnp.asarray(prow)
    while j < ts.size and ts[j] == t:
        out[j] = np.asarray(src(ts[j], y, pj, jnp.asarray(srow[j])))
        j += 1
    for h in dts:
        if h == 0.0:
            break
        tn = t + float(h)
        yn, co = rodas5p_stages_and_dense(f, t, y, float(h), pj)
        while j < ts.size and ts[j] <= tn:
            ys = rodas5p_dense_eval(co, (ts[j] - t) / float(h))
            out[j] = np.asarray(src(ts[j], ys, pj, jnp.asarray(srow[j])))
            j += 1
        y, t = yn, tn
    return out


def test_sources_match_jax_reference_on_the_same_mesh():
    f, D, P, y0, p, t0, t1 = _hires_batch(3, seed=8)
    rng = np.random.default_rng(9)
    NS = 30
    ts = np.concatenate([[t0], np.sort(rng.uniform(0.1, t1, NS - 2)), [t1]])
    sr = rng.uniform(0.1, 2.0, (1, NS, 4))
    rtol, atol = 1e-7, 1e-11
    h = C.build(f, D, P, sources=_toy_sources)
    r = C.solve(h, y0, p, rtol=rtol, atol=atol, t0=t0, t1=t1, save_times=ts, srctab=sr)
    _yr, dts, na, nr = record_rodas5p(f, y0, p, t0, t1, rtol=rtol, atol=atol, recorder="host")
    n_same = 0
    for i in range(3):
        if (r.accepted_steps[i], r.rejected_steps[i]) != (na[i], nr[i]):
            print(f"\ntrajectory {i}: counts differ, not compared")
            continue
        ref = _jax_reference_saves(f, _toy_sources, y0[i], p[i], t0, dts[i], ts, sr[0])
        peak = np.abs(ref).max(axis=0)
        dev = (np.abs(r.sources[i] - ref).max(axis=0) / peak).max()
        print(f"\ntrajectory {i}: max per-channel deviation / peak {dev:.1e}")
        assert dev <= 1e-10
        n_same += 1
    assert n_same >= 2


# ---- prepare_device: the inputs built on the device with jnp ----------------------------------
def _tab_sources(t, y, p, s):
    return jnp.stack([y[0] * s[0], y[1] + s[1] * t, y[2] * s[2], s[3] * p[0], y[0] * y[1]])


def _outputs_equal(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("with_saves", [True, False])
def test_prepare_device_equals_prepare(with_saves):
    """prepare_device (jnp only, device arrays in) + run equals prepare (numpy) + run bitwise,
    eagerly and under jax.jit; the jitted call makes no host transfer; S comes back as
    (n, NSAVE, NSRC) on the device."""
    import jax

    from tests.test_cuda_rodas5p_solve import _L, _abi_inputs, tab_field
    a = _abi_inputs()
    n = a["y0"].shape[0]
    kw = dict(sources=_tab_sources) if with_saves else {}
    h = C.build(tab_field, 3, 2, _L, controller="gravitax", **kw)
    rng = np.random.default_rng(2)
    NS = 17
    host = dict(rtol=a["rtol"], atol=a["atol"], t0=a["t0"], t1=a["t1"], tab=a["tab"],
                group=a["group"])
    if with_saves:
        ts = np.sort(rng.uniform(0.3, 2.5, (3, NS)), axis=1)     # per-group rows
        sr = rng.uniform(0.1, 2.0, (3, NS, 4))
        host.update(save_times=ts, srctab=sr)
    ref = h.run(h.prepare(a["y0"], a["p"], **host))
    cpu = jax.devices("cpu")[0]
    dev = {k: jax.device_put(v, cpu) for k, v in host.items()}
    y0d, pd = jax.device_put(a["y0"], cpu), jax.device_put(a["p"], cpu)
    _outputs_equal(ref, h.run(h.prepare_device(y0d, pd, debug=True, **dev)))

    names = sorted(dev)

    @jax.jit
    def e2e(y0, p, *vals):
        return h.run(h.prepare_device(y0, p, **dict(zip(names, vals))))
    e2e(y0d, pd, *[dev[k] for k in names])                       # compile
    with jax.transfer_guard("disallow"):
        out = e2e(y0d, pd, *[dev[k] for k in names])
    _outputs_equal(ref, out)
    assert all(isinstance(x, jax.Array) for x in out)
    if with_saves:
        S = out[4]
        assert S.shape == (n, NS, 5) and S.devices() == {cpu}
        assert np.isfinite(np.asarray(S)).all()
    # scalars broadcast as in prepare
    r1 = h.run(h.prepare(a["y0"], a["p"], **{**host, "rtol": 1e-7, "atol": 1e-11}))
    r2 = h.run(h.prepare_device(y0d, pd, **{**dev, "rtol": 1e-7, "atol": 1e-11}))
    _outputs_equal(r1, r2)
    with pytest.raises(ValueError):
        h.prepare_device(y0d[:, :2], pd, **dev)                  # wrong D: static shape check


# ---- speed options (all off by default): order="k", maxrregcount, src_dtype, dense_prune,
# dim_unroll. Each is checked against the default build on the same inputs. -------------------
def _subset_sources(t, y, p, s):
    """Reads only y[0] and y[2] of the 3 states (so dense_prune skips y[1])."""
    return jnp.stack([y[0] * s[0], y[2] + s[1] * t, y[0] * y[2] * s[2], s[3] * p[0], y[2]])


def _speed_inputs():
    from tests.test_cuda_rodas5p_solve import _abi_inputs
    a = _abi_inputs()
    rng = np.random.default_rng(3)
    ts = np.sort(rng.uniform(0.3, 2.5, (3, 21)), axis=1)
    sr = rng.uniform(0.1, 2.0, (3, 21, 4))
    host = dict(rtol=a["rtol"], atol=a["atol"], t0=a["t0"], t1=a["t1"], tab=a["tab"],
                group=a["group"], save_times=ts, srctab=sr)
    return a["y0"], a["p"], host


def _run(h, y0, p, host, **kw):
    return [np.asarray(x) for x in h.run(h.prepare(y0, p, **host, **kw))]


def test_option_order_k_is_bitwise_and_in_caller_order():
    """order="k" is the DEFAULT (the current default); the old default, the caller's order
    (order=None or "cosmo"), stays available and gives bitwise the same results."""
    import jax

    from tests.test_cuda_rodas5p_solve import _L, tab_field
    y0, p, host = _speed_inputs()
    h = C.build(tab_field, 3, 2, _L, controller="gravitax", sources=_subset_sources)
    ref = _run(h, y0, p, host, order=None)                       # old default: caller's order
    assert "inv" not in h.prepare(y0, p, **host, order=None)
    assert "inv" in h.prepare(y0, p, **host)                     # new default permutes
    _outputs_equal(ref, _run(h, y0, p, host))                    # new default
    _outputs_equal(ref, _run(h, y0, p, host, order="cosmo"))
    _outputs_equal(ref, _run(h, y0, p, host, order="k"))
    perm = np.random.default_rng(0).permutation(y0.shape[0])
    _outputs_equal(ref, _run(h, y0, p, host, order=perm))
    inp = h.prepare(y0, p, **host, order="k")
    assert np.all(np.diff(np.asarray(inp["p"])[0]) >= 0)          # integrated k-major
    cpu = jax.devices("cpu")[0]
    dev = {k: jax.device_put(v, cpu) for k, v in host.items()}
    names = sorted(dev)

    @jax.jit
    def e2e(y0_, p_, *vals):
        return h.run(h.prepare_device(y0_, p_, order="k", **dict(zip(names, vals))))
    _outputs_equal(ref, e2e(jax.device_put(y0, cpu), jax.device_put(p, cpu),
                            *[dev[k] for k in names]))
    yd, pd = jax.device_put(y0, cpu), jax.device_put(p, cpu)
    _outputs_equal(ref, h.run(h.prepare_device(yd, pd, order=None, **dev)))
    _outputs_equal(ref, h.run(h.prepare_device(yd, pd, **dev)))  # default "k"
    hp = C.build(tab_field, 3, 2, _L, controller="gravitax")              # plain build
    host_p = {k: v for k, v in host.items() if k not in ("save_times", "srctab")}
    _outputs_equal(_run(hp, y0, p, host_p, order=None), _run(hp, y0, p, host_p))
    r_old = C.solve(hp, y0, p, order=None, **host_p)
    r_new = C.solve(hp, y0, p, **host_p)
    np.testing.assert_array_equal(r_old.y_final, r_new.y_final)
    np.testing.assert_array_equal(r_old.accepted_steps, r_new.accepted_steps)


def test_option_maxrregcount_is_a_cpu_noop():
    from tests.test_cuda_rodas5p_solve import _L, tab_field
    y0, p, host = _speed_inputs()
    h0 = C.build(tab_field, 3, 2, _L, controller="gravitax", sources=_subset_sources)
    h1 = C.build(tab_field, 3, 2, _L, controller="gravitax", sources=_subset_sources,
                 maxrregcount=128)
    assert h1.source == h0.source and h1.build_info["cmd"] == h0.build_info["cmd"]
    _outputs_equal(_run(h0, y0, p, host), _run(h1, y0, p, host))


def test_option_src_dtype_float32_is_the_cast_of_float64():
    from tests.test_cuda_rodas5p_solve import _L, tab_field
    y0, p, host = _speed_inputs()
    h64 = C.build(tab_field, 3, 2, _L, controller="gravitax", sources=_subset_sources)
    h32 = C.build(tab_field, 3, 2, _L, controller="gravitax", sources=_subset_sources,
                  src_dtype="float32")
    r64, r32 = _run(h64, y0, p, host), _run(h32, y0, p, host)
    assert r32[4].dtype == np.float32
    _outputs_equal(r64[:4], r32[:4])                         # the integration is unchanged
    # S = float32 cast of the float64 S; on the CPU the FFI runs on XLA threads with
    # flush-to-zero, so float32 subnormals come out as signed zero (|difference| < FLT_MIN)
    tiny = np.finfo(np.float32).tiny
    c = r64[4].astype(np.float32)
    c = np.where(np.abs(c) < tiny, np.copysign(np.float32(0), c), c).astype(np.float32)
    np.testing.assert_array_equal(r32[4], c)
    assert np.max(np.abs(r32[4].astype(np.float64) - r64[4].astype(np.float32))) < tiny


@pytest.mark.parametrize("saves_u", ["stepper", "local"])
def test_option_dense_prune_and_dim_unroll_are_bitwise(saves_u):
    """dense_prune is the DEFAULT for builds with sources (the current default); the old default,
    the full dense output (dense_prune=False), stays available and is bitwise equal on CPU."""
    from tests.test_cuda_rodas5p_solve import _L, tab_field
    y0, p, host = _speed_inputs()
    base = dict(controller="gravitax", sources=_subset_sources, saves_u=saves_u)
    h_old = C.build(tab_field, 3, 2, _L, dense_prune=False, **base)     # old default
    assert "#define GS_DENSE_PRUNE 0" in h_old.source
    ref = _run(h_old, y0, p, host)
    h_new = C.build(tab_field, 3, 2, _L, **base)                         # new default
    assert "#define GS_DENSE_PRUNE 1" in h_new.source
    assert "#define GS_DENSE_PRUNE 0" in C.build(tab_field, 3, 2, _L).source   # plain: off
    _outputs_equal(ref, _run(h_new, y0, p, host))
    hp = C.build(tab_field, 3, 2, _L, dense_prune=True, **base)
    assert hp.gen.info["saves"]["y_used"] == [0, 2]
    _outputs_equal(ref, _run(hp, y0, p, host))
    _outputs_equal(ref, _run(C.build(tab_field, 3, 2, _L, dim_unroll=1, dense_prune=False,
                                     **base), y0, p, host))
    _outputs_equal(ref, _run(C.build(tab_field, 3, 2, _L, dim_unroll=1, **base), y0, p, host))
    _outputs_equal(ref, _run(C.build(tab_field, 3, 2, _L, dim_unroll=1, dense_prune=True,
                                     src_dtype="float64", **base), y0, p, host))


# ---- safeguard diagnostics: safeguard_stats, residual_stages, residual_check="normwise_cheap" -
def _bad_matrix_field(delta):
    """f = A y with A = a [[1, 1/a], [1/a, 1]], a = (1 - delta)/gamma: at h = 1 the matrix
    M = I/(h gamma) - J has both diagonal entries ~ delta/gamma and off-diagonals -1, so the
    no-pivot LU has growth ~ gamma/delta; a pivot below 1e-12 fails the scaled pivot test."""
    from gradsolve.solvers.rodas5p_step import RODAS5P_GAMMA_DIAG
    a = (1.0 / RODAS5P_GAMMA_DIAG) * (1.0 - delta)

    def f(t, y, p):
        return jnp.stack([a * y[0] + y[1], y[0] + a * y[1]]) * p[0]
    return f


@pytest.mark.parametrize("controller", ["gradsolve", "gravitax"])
@pytest.mark.parametrize("delta,stage,pivot", [(1e-9, 5, 0), (1e-10, 2, 0), (3e-11, 1, 0),
                                               (5e-14, 0, 1)])
def test_safeguard_stats_count_the_rejections_of_the_checks(controller, delta, stage, pivot):
    """The first attempt (t0 = 0, h = dt0 = 1) has a bad matrix: the counters show exactly one
    rejection by the residual test at the expected first failing stage (or by the pivot test),
    with t of the first residual rejection = t0. Attribution: that same step fails the check
    with the safeguards and passes with them off. The stats build is bitwise equal to the
    plain build."""
    f = _bad_matrix_field(delta)
    y0, p = np.array([[1.0, -0.5]]), np.array([[1.0]])
    kw = dict(rtol=1e-8, atol=1e-12, t0=0.0, t1=2.0, dt0=1.0)
    hs = C.build(f, 2, 1, controller=controller, safeguard_stats=True)
    h0 = C.build(f, 2, 1, controller=controller)
    r, r0 = C.solve(hs, y0, p, **kw), C.solve(h0, y0, p, **kw)
    st = r.safeguard_stats
    expect = np.zeros(8, int)
    if stage:
        expect[stage - 1] = 1
    np.testing.assert_array_equal(st["residual_by_stage"][0], expect)
    assert st["pivot"][0] == pivot
    assert (st["t_first_residual"][0] == 0.0) if stage else np.isnan(st["t_first_residual"][0])
    for a, b in ((r.y_final, r0.y_final), (r.accepted_steps, r0.accepted_steps),
                 (r.rejected_steps, r0.rejected_steps), (r.status, r0.status)):
        np.testing.assert_array_equal(a, b)
    hoff = C.build(f, 2, 1, controller=controller, residual_check="off", pivot_check="finite")
    assert not C.step(h0, y0, p, 0.0, 1.0, rtol=1e-8, atol=1e-12)[3][0]
    assert C.step(hoff, y0, p, 0.0, 1.0, rtol=1e-8, atol=1e-12)[3][0]


def test_residual_modes_are_bitwise_where_they_do_not_fire():
    """On HIRES (no safeguard fires) every residual mode integrates bitwise like the default,
    and the stats are zero (residual_stages = all 8 given explicitly included)."""
    f, D, P, y0, p, t0, t1 = _hires_batch(6, seed=1)
    kw = dict(rtol=1e-7, atol=1e-11, t0=t0, t1=t1)
    h0 = C.build(f, D, P, sources="copy")
    ts = np.linspace(1.0, t1, 25)
    ref = C.solve(h0, y0, p, save_times=ts, srctab=np.zeros((1, 100)), **kw)
    for opts in (dict(safeguard_stats=True), dict(residual_stages=tuple(range(8))),
                 dict(residual_stages=(0, 7)),
                 dict(residual_check="normwise_cheap"),
                 dict(residual_check="normwise_cheap", residual_stages=(0, 7)),
                 dict(residual_check="normwise_cheap", safeguard_stats=True)):
        h = C.build(f, D, P, sources="copy", **opts)
        r = C.solve(h, y0, p, save_times=ts, srctab=np.zeros((1, 100)), **kw)
        for a, b in ((r.y_final, ref.y_final), (r.accepted_steps, ref.accepted_steps),
                     (r.rejected_steps, ref.rejected_steps), (r.sources, ref.sources)):
            np.testing.assert_array_equal(a, b)
        if h.has_stats:
            assert r.safeguard_stats["residual_by_stage"].sum() == 0
            assert r.safeguard_stats["pivot"].sum() == 0
