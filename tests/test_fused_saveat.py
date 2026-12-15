"""Dense output inside the fused EXPLICIT kernels (L2), CPU-only.

``solve(engine="warp_ode"/"warp_vern7", saveat=ts)`` now produces ``y_saved`` in ONE kernel
launch: each thread carries a cursor into the shared save-time array and, in the accept branch
before the state advances, re-steps from the step's left node by exactly ``ts[si] - t`` with the
same Runge-Kutta method (the rule of ``gradsolve/solvers/dense.py`` verbatim). This file checks
that the in-kernel dense output equals the JAX replay's dense output to the documented FMA parity
floor, that requesting it never disturbs the accept/reject mesh, that endpoints/duplicates/overflow
resolve as ``dense.py`` says, that a single launch can return the recorded mesh and the dense
output together, and that the public API routes and labels correctly.

The stiff fused kernel (``warp_rosenbrock``) is final-state-only until the L2 stiff half lands, so
it is not exercised here. Everything runs on Warp's CPU backend at ``n <= 8``.

Skips cleanly (never silently rerouting to a pure-JAX lane) when Warp or the registered fields are
unavailable, exactly as ``tests/test_saveat.py`` does.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve
from gradsolve.warp import warp_ode, warp_replay

# tsit5 -> engine "warp_ode"; vern7 -> engine "warp_vern7". Both explicit fused kernels.
EXPLICIT_ENGINES = ["warp_ode", "warp_vern7"]


class Lorenz:
    """Registered built-in field 'diffeqgpu_lorenz' (rho = params[:, 0]); dim 3, nonstiff."""

    name = "diffeqgpu_lorenz"
    dim = 3
    t0 = 0.0
    t1 = 1.0
    is_stiff = False

    def f_jax(self, t, y, params):
        sigma, rho, beta = 10.0, params[0], 8.0 / 3.0
        return jnp.array([sigma * (y[1] - y[0]), y[0] * (rho - y[2]) - y[1],
                          y[0] * y[1] - beta * y[2]])


class LinearLadder8:
    """Registered field 'linear_ladder_8' -> 'linear_8' (f = 1.01*y, param ignored); dim 8.

    Stands in for a generated D>=8 field: the RK combination floors value parity at the ~1e-9
    FMA contract the kernel documents, so its mesh-point/dense checks use atol 1e-9."""

    name = "linear_ladder_8"
    dim = 8
    t0 = 0.0
    t1 = 1.0
    is_stiff = False

    def f_jax(self, t, y, params):
        return 1.01 * y


class LinearDecay:
    """dy/dt = -k*y; matches no registered Warp field (used for the reroute test)."""

    name = "unit_test_linear_decay"
    dim = 2
    t0 = 0.0
    t1 = 1.0
    is_stiff = False

    def f_jax(self, t, y, params):
        return -params[0] * y


requires_warp_nonstiff = pytest.mark.skipif(
    not warp_ode.supports(Lorenz()),
    reason="Warp/'lorenz' field unavailable — SKIP, never silently reroute to a pure-JAX lane")


# --- fixtures: small (n <= 8) batches -------------------------------------------------

def _lorenz_batch(n: int = 8):
    y0 = np.tile([1.0, 0.0, 0.0], (n, 1)) + 0.05 * np.arange(n)[:, None]
    params = np.full((n, 1), 28.0)
    return Lorenz(), y0, params


def _linear8_batch(n: int = 4):
    rng = np.random.default_rng(0)
    y0 = 1.0 + 0.1 * rng.standard_normal((n, 8))
    params = np.zeros((n, 1))  # ignored by the linear field
    return LinearLadder8(), y0, params


def _problem_for(tableau_field, n):
    return _lorenz_batch(n) if tableau_field == "lorenz" else _linear8_batch(n)


def _dense_reference(problem, y0, params, ts, engine, rtol, atol):
    """The JAX replay's dense output for the same tableau (the definition the fused kernel
    must match): warp_ode -> the tsit5 record + replay lane; warp_vern7 -> the vern7 record +
    replay closure evaluated at ``params``. Uses the SAME rtol/atol the fused solve used, so
    both freeze the same accept/reject mesh — only the re-stepped values differ, at the FMA
    floor."""
    if engine == "warp_ode":
        return np.asarray(
            gradsolve.solve(problem, y0, params, engine="warp_replay", saveat=ts,
                            rtol=rtol, atol=atol).y_saved)
    closure = gradsolve.grad_closure(problem, y0, params, engine="warp_vern7", saveat=ts,
                                     rtol=rtol, atol=atol)
    return np.asarray(closure(jnp.asarray(params)))


# --- 1. the accept/reject mesh is never disturbed by a dense request ------------------

@requires_warp_nonstiff
@pytest.mark.parametrize("engine", EXPLICIT_ENGINES)
def test_mesh_untouched(engine):
    """Solving with and without saveat gives bitwise-equal y_final, accepted and rejected
    step counts: the re-step reads (t, y, k1) and writes only ys, never feeding the controller."""
    problem, y0, params = _lorenz_batch()
    ts = np.array([0.13, 0.5, 0.87])
    kw = dict(rtol=1e-8, atol=1e-10, device="cpu")

    with_saveat = gradsolve.solve(problem, y0, params, engine=engine, saveat=ts, **kw)
    without = gradsolve.solve(problem, y0, params, engine=engine, **kw)

    assert np.array_equal(with_saveat.y_final, without.y_final)
    assert np.array_equal(with_saveat.accepted_steps, without.accepted_steps)
    assert np.array_equal(with_saveat.rejected_steps, without.rejected_steps)


# --- 2. a save exactly at a mesh node is bit-identical to the accepted state -----------

@requires_warp_nonstiff
@pytest.mark.parametrize("engine", EXPLICIT_ENGINES)
@pytest.mark.parametrize("field,atol", [("lorenz", 1e-10), ("linear8", 1e-9)])
def test_mesh_point_saves_match_replay(engine, field, atol):
    """Saving at a trajectory's own accepted nodes exercises the re-step at the FULL accepted
    step size, so the copied stage block runs exactly the arithmetic the main step ran. The
    fused y_saved then matches the JAX replay's states at those nodes to the documented value
    parity floor (1e-10 at D=3 Lorenz, 1e-9 at D>=8 — the ~1 ULP FMA contract, not bitwise
    across the Warp/JAX compilers). A wrong coefficient in the copied block would blow past it.

    The last node is t1: there ``y_saved`` is the after-loop resolve to the final state, which
    is bitwise-equal to ``y_final`` (checked in test_endpoints_duplicates_and_overflow)."""
    tableau = "tsit5" if engine == "warp_ode" else "vern7"
    problem, y0, params = _problem_for(field, n=4)
    tol = 1e-9

    _y, n_acc, dts = warp_replay.record(problem, y0, params, rtol=tol, atol=tol,
                                        device="cpu", tableau=tableau)
    # trajectory 0's own accepted nodes (interior + endpoint), inside [t0, t1]
    k0 = int(n_acc[0])
    nodes = problem.t0 + np.cumsum(np.asarray(dts)[0, :k0])
    nodes = np.clip(nodes, problem.t0, problem.t1)

    fused = gradsolve.solve(problem, y0, params, engine=engine, saveat=nodes,
                            rtol=tol, atol=tol)
    ref = _dense_reference(problem, y0, params, nodes, engine, tol, tol)

    np.testing.assert_allclose(fused.y_saved[0], ref[0], rtol=0, atol=atol)
    # the final node is the endpoint: bitwise-equal to the fused kernel's own y_final
    assert np.array_equal(fused.y_saved[0, -1], fused.y_final[0])


# --- 3. interior times: fused dense output == replay dense output ----------------------

@requires_warp_nonstiff
@pytest.mark.parametrize("engine", EXPLICIT_ENGINES)
@pytest.mark.parametrize("field,atol", [("lorenz", 1e-10), ("linear8", 1e-9)])
def test_fused_equals_replay_dense(engine, field, atol):
    """Interior save times: the in-kernel bracket-and-re-step and the JAX replay's dense
    output come from the same definition and agree to the FMA parity floor."""
    problem, y0, params = _problem_for(field, n=4)
    ts = np.array([0.13, 0.5, 0.87])
    tol_rtol, tol_atol = 1e-10, 1e-12

    fused = gradsolve.solve(problem, y0, params, engine=engine, saveat=ts,
                            rtol=tol_rtol, atol=tol_atol)
    ref = _dense_reference(problem, y0, params, ts, engine, tol_rtol, tol_atol)

    assert fused.y_saved.shape == (y0.shape[0], ts.size, problem.dim)
    np.testing.assert_allclose(fused.y_saved, ref, rtol=0, atol=atol)


# --- 4. endpoints, duplicates, overflow -----------------------------------------------

@requires_warp_nonstiff
@pytest.mark.parametrize("engine", EXPLICIT_ENGINES)
def test_endpoints_duplicates_and_overflow(engine):
    """ts = [t0, t0, mid, mid, t1]: the two t0 saves are y0, the two mids are equal, the t1
    save is y_final bitwise. With max_steps forced to 3 through _launch, a trajectory that
    exhausts it (status != 0) has NaN in its y_saved row, exactly as in y_final."""
    problem, y0, params = _lorenz_batch(n=4)
    ts = np.array([problem.t0, problem.t0, 0.5, 0.5, problem.t1])
    tol = 1e-8

    res = gradsolve.solve(problem, y0, params, engine=engine, saveat=ts,
                          rtol=tol, atol=tol)
    assert np.array_equal(res.y_saved[:, 0], y0)                # t0 -> y0
    assert np.array_equal(res.y_saved[:, 1], y0)                # duplicate t0
    assert np.array_equal(res.y_saved[:, 2], res.y_saved[:, 3])  # duplicate mid
    assert np.array_equal(res.y_saved[:, -1], res.y_final)     # t1 -> y_final

    # Overflow: drive _launch directly with a tiny max_steps so trajectories cannot reach t1.
    tableau = "tsit5" if engine == "warp_ode" else "vern7"
    field_key, dim = warp_ode._field_for(problem)
    rho = warp_ode._param_of(problem, params)
    out = warp_ode._launch(
        np.asarray(y0), rho, t0=problem.t0, t1=problem.t1, rtol=tol, atol=tol,
        dt0=(problem.t1 - problem.t0) / 100.0, max_steps=3, record=0, device="cpu",
        field_key=field_key, dim=dim, tableau=tableau, saveat=ts)
    y_final, _acc, _rej, st, _dts, ys = out
    assert np.any(st != 0)  # the forced tiny budget really did overflow some rows
    bad = st != 0
    assert np.all(np.isnan(y_final[bad])) and np.all(np.isnan(ys[bad]))


# --- 5. one launch returns the recorded mesh AND the dense output together -------------

@requires_warp_nonstiff
@pytest.mark.parametrize("engine", EXPLICIT_ENGINES)
def test_record_and_saveat_in_one_launch(engine):
    """record=1 and saveat set in the same launch: the dts equal record-only (bitwise) and the
    ys equal saveat-only (bitwise); replaying those dts reproduces ys to the parity floor.
    This is the forward/gradient composition claim — the kernel can hand back the mesh, the
    final state and the dense output at once."""
    tableau = "tsit5" if engine == "warp_ode" else "vern7"
    problem, y0, params = _lorenz_batch(n=4)
    ts = np.array([0.13, 0.5, 0.87])
    tol = 1e-9
    field_key, dim = warp_ode._field_for(problem)
    rho = warp_ode._param_of(problem, params)
    common = dict(t0=problem.t0, t1=problem.t1, rtol=tol, atol=tol,
                  dt0=(problem.t1 - problem.t0) / 100.0, max_steps=4096, device="cpu",
                  field_key=field_key, dim=dim, tableau=tableau)

    both = warp_ode._launch(np.asarray(y0), rho, record=1, saveat=ts, **common)
    rec_only = warp_ode._launch(np.asarray(y0), rho, record=1, **common)
    sav_only = warp_ode._launch(np.asarray(y0), rho, record=0, saveat=ts, **common)

    dts_both, ys_both = both[4], both[5]
    assert np.array_equal(dts_both, rec_only[4])  # mesh unchanged by the dense request
    assert np.array_equal(ys_both, sav_only[5])   # dense output unchanged by recording

    # The one-launch dense output equals the record + replay of the same mesh (parity floor).
    ref = _dense_reference(problem, y0, params, ts, engine, tol, tol)
    np.testing.assert_allclose(ys_both, ref, rtol=0, atol=1e-8)


# --- 6. public API routing and labels -------------------------------------------------

@requires_warp_nonstiff
@pytest.mark.parametrize("engine", EXPLICIT_ENGINES)
def test_api_routing(engine):
    """The named fused explicit engine runs one launch on a registered field (solver and
    route.actual are the engine name); on an unregistered field it reroutes to the tsit5
    replay lane with a stated reason; saveat_dense=True runs on warp_ode (the Tsit5 continuous
    extension, the default rule) and raises on warp_vern7 (none published); and neither engine='auto'
    with saveat (still the record + replay lane) nor grad_closure changes."""
    problem, y0, params = _lorenz_batch(n=4)
    ts = np.array([0.5, 1.0])
    tol = 1e-8

    res = gradsolve.solve(problem, y0, params, engine=engine, saveat=ts, rtol=tol, atol=tol)
    assert res.solver == engine and res.route.actual == engine
    assert res.y_saved.shape == (y0.shape[0], ts.size, problem.dim)
    assert res.ts_saved is not None and np.array_equal(res.ts_saved, ts)

    # unregistered problem -> reroute to the tsit5 replay lane with the stated reason
    lin = LinearDecay()
    ly0 = np.tile([1.0, 2.0], (2, 1))
    lp = np.tile([0.5], (2, 1))
    rr = gradsolve.solve(lin, ly0, lp, engine=engine, saveat=ts, rtol=1e-6, atol=1e-9)
    assert rr.route.actual == "tsit5_replay"
    assert "engine-does-not-support-problem" in (rr.route.reason or "")

    # saveat_dense=True: warp_ode has the Tsit5 continuous extension, which is also its default
    # rule, so the saves are the default ones bitwise; warp_vern7 has no published one -> raises
    if engine == "warp_ode":
        on = gradsolve.solve(problem, y0, params, engine=engine, saveat=ts, saveat_dense=True,
                             rtol=tol, atol=tol)
        assert np.array_equal(on.y_saved, res.y_saved)
    else:
        with pytest.raises(ValueError, match="saveat_dense"):
            gradsolve.solve(problem, y0, params, engine=engine, saveat=ts, saveat_dense=True,
                            rtol=tol, atol=tol)

    # engine='auto' with saveat is left on the replay lanes on purpose (unchanged)
    auto = gradsolve.solve(problem, y0, params, engine="auto", saveat=ts, rtol=tol, atol=tol)
    assert auto.route.actual == "warp_replay"

    # grad_closure on the record-and-replay reverse lane still builds and differentiates:
    # the saveat closure is a differentiable (n, k, dim) time series of params (unchanged).
    import jax
    closure = gradsolve.grad_closure(problem, y0, params, engine="warp_replay", saveat=ts,
                                     rtol=tol, atol=tol)
    series = np.asarray(closure(jnp.asarray(params)))
    assert series.shape == (y0.shape[0], ts.size, problem.dim)
    grad = jax.grad(lambda P: jnp.sum(closure(P) ** 2))(jnp.asarray(params))
    assert np.all(np.isfinite(np.asarray(grad)))


# --- 7. device-mode handoff (no host copy) --------------------------------------------

@requires_warp_nonstiff
@pytest.mark.parametrize("engine", EXPLICIT_ENGINES)
def test_device_mode_handoff(engine):
    """saveat_mode='device' returns a JAX array (n, k, dim) equal to the host-mode NumPy
    bitwise. The CPU dlpack bridge makes the zero-copy handoff testable without a GPU."""
    tableau = "tsit5" if engine == "warp_ode" else "vern7"
    problem, y0, params = _lorenz_batch(n=4)
    ts = np.array([0.13, 0.5, 0.87, 1.0])
    tol = 1e-8
    field_key, dim = warp_ode._field_for(problem)
    rho = warp_ode._param_of(problem, params)
    common = dict(t0=problem.t0, t1=problem.t1, rtol=tol, atol=tol,
                  dt0=(problem.t1 - problem.t0) / 100.0, max_steps=4096, record=0,
                  device="cpu", field_key=field_key, dim=dim, tableau=tableau, saveat=ts)

    host = warp_ode._launch(np.asarray(y0), rho, saveat_mode="host", **common)
    dev = warp_ode._launch(np.asarray(y0), rho, saveat_mode="device", **common)
    ys_host, ys_dev = host[5], dev[5]

    assert isinstance(ys_host, np.ndarray)
    assert not isinstance(ys_dev, np.ndarray)  # a jax.Array, not host NumPy
    np.testing.assert_array_equal(np.asarray(ys_dev), ys_host)


# ---------------------------------------------------------------------------------------
# GPU-only measurement scripts (register/spill counts, timing) live under benchmarks/;
# they need an H200 and are NOT run here.
# ---------------------------------------------------------------------------------------
