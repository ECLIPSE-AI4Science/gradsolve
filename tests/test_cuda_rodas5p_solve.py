"""Whole solves of the generated cuda_rodas5p kernel (CPU host build).

1. Controller conformance ). Each compiled C controller is driven with
   prescribed sequences of scaled errors (through the ``gs_rodas5p_ctrl_seq`` entry, which runs
   the SAME template code as the kernel) and compared attempt by attempt, bitwise, with its
   Python reference: attempted time and step, accept/reject decision, proposed next step,
   controller history, totals and exit status.
     * "gradsolve": the reference is the library itself, ``rodas5p_replay._record_one`` around a
       fake step whose error norm is the prescribed value (D = 1, rtol = 0, atol = 1), and
       ``method.controller_update`` / ``controller_reject`` for the proposed steps.
     * "gravitax": a transcription, copied below, of GRAVITAX's ``controller_adapt``,
       ``clip_floor`` and the ``record_one_k`` loop (GRAVITAX's rodas5p_engine.py, which is
       not imported). The sequences cover the 100-ulp floor, the clip to t_end on
       an accepted crossing and to half the remaining interval on a rejected one, errors of
       exactly 1 (gravitax rejects, gradsolve accepts), 0 and inf.
2. The gravitax controller on a stiff problem: the Python transcription around
   ``rodas5p_trial_step`` with a strict norm-index subset and the psi guard, against the kernel
   (counts within 1 per cent, y_final within tolerance).
3. The gradsolve controller against ``record_rodas5p(..., recorder="host")`` on Robertson, HIRES
   and POLLU-20 (small n; a larger ensemble check is kept outside this test suite).
4. ABI: n = 37 (not a multiple of the block size), 3 table groups with nonzero offsets,
   per-trajectory t0, t1, rtol, atol all different; the batch equals per-trajectory single runs
   bitwise, and a table trajectory matches record_rodas5p on the same table row.

Imports only gradsolve (+ numpy, jax, pytest); problems come from test_cuda_rodas5p_step.
"""
from __future__ import annotations

import functools
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)

if shutil.which("c++") is None and shutil.which("clang++") is None and shutil.which("g++") is None:
    pytest.skip("no host C++ compiler for the CPU build", allow_module_level=True)

from gradsolve.cuda import _rodas5p_codegen as cg  # noqa: E402
from gradsolve.cuda import cuda_rodas5p as C  # noqa: E402
from gradsolve.solvers.method import (  # noqa: E402
    FAC_MIN,
    ControllerState,
    StepResult,
    controller_reject,
    controller_update,
)
from gradsolve.solvers.rodas5p_replay import _record_one, record_rodas5p  # noqa: E402
from gradsolve.solvers.rodas5p_step import (  # noqa: E402
    RODAS5P_METHOD,
    rodas5p_trial_step,
)
from tests.test_cuda_rodas5p_step import PROBLEMS, robertson  # noqa: E402

# =============================================================================================
# 1. controller conformance
# =============================================================================================


def _ctrl_handle(controller):
    # The controller code does not depend on the field; any build with that controller works.
    return C.build(robertson, 3, 3, pieces=cg.pieces_robertson_stub(), controller=controller)


# ---- gradsolve reference: the library loop itself ----------------------------------------
def _ref_gradsolve(errs, oks, t0, t1, dt0, max_steps):
    calls = []
    m = [0]

    def step(t, y, h):
        i = min(m[0], len(errs) - 1)
        m[0] += 1
        calls.append((t, h, i))
        yn = jnp.asarray([0.0 if oks[i] else np.nan])
        return StepResult(y_next=yn, y_err=jnp.asarray([errs[i]]), fsal=None)

    _yf, dts, n_rej, status = _record_one(step, np.zeros(1), t0, t1, 0.0, 1.0, dt0, max_steps)
    # proposed steps and history from method.py, replayed along the attempted sequence
    cs = ControllerState(err_prev=1.0, accepted_any=False)
    prop, hist0, hist1, keep = [], [], [], []
    for (t, h, i) in calls:
        e, ok = float(errs[i]), bool(oks[i])
        if not ok or not np.isfinite(e):
            dtn, k = h * FAC_MIN, False
        elif e <= 1.0:
            dtn, cs = controller_update(RODAS5P_METHOD, cs, e, h)
            k = True
        else:
            dtn, cs = controller_reject(cs, e, h, RODAS5P_METHOD)
            k = False
        prop.append(dtn)
        keep.append(k)
        hist0.append(cs.err_prev)
        hist1.append(1.0 if cs.accepted_any else 0.0)
    return dict(t=np.array([c[0] for c in calls]), h=np.array([c[1] for c in calls]),
                keep=np.array(keep, bool), dt_next=np.array(prop), hist0=np.array(hist0),
                hist1=np.array(hist1), n_acc=len(dts), n_rej=n_rej, status=status)


# ---- gravitax reference: transcription of controller_adapt / clip_floor / record_one_k ----
_CL = dict(pcoeff=0.25, icoeff=0.80, dcoeff=0.0, safety=0.9, factormin=0.2, factormax=10.0,
           error_order=5.0)


# Adapted from diffrax (https://github.com/patrick-kidger/diffrax), Apache-2.0; licence in LICENSES/diffrax-Apache-2.0.txt.
def _controller_adapt(scaled, keep, dt_eff, prev_inv, prev_prev_inv, cfg):
    """Copied from GRAVITAX rodas5p_engine.controller_adapt."""
    with np.errstate(divide='ignore', invalid='ignore'):
        inv = np.float64(1.0) / np.float64(scaled)
    eo = cfg['error_order']
    coeff1 = (cfg['icoeff'] + cfg['pcoeff'] + cfg['dcoeff']) / eo
    coeff2 = -(cfg['pcoeff'] + 2.0 * cfg['dcoeff']) / eo
    coeff3 = cfg['dcoeff'] / eo
    factor1 = 1.0 if coeff1 == 0 else inv ** coeff1
    factor2 = 1.0 if coeff2 == 0 else prev_inv ** coeff2
    factor3 = 1.0 if coeff3 == 0 else prev_prev_inv ** coeff3
    factormin = 1.0 if keep else cfg['factormin']
    factormax = cfg['factormax'] if keep else cfg['safety']
    factor = float(np.clip(cfg['safety'] * factor1 * factor2 * factor3, factormin, factormax))
    dt_next = dt_eff * factor
    if inv == 0.0 or np.isinf(inv) or np.isnan(inv):
        inv = 1.0
    state = (inv, prev_inv) if keep else (prev_inv, prev_prev_inv)
    return dt_next, state


# Adapted from diffrax (https://github.com/patrick-kidger/diffrax), Apache-2.0; licence in LICENSES/diffrax-Apache-2.0.txt.
def _clip_floor(t_end):
    """Copied from GRAVITAX rodas5p_engine.clip_floor: t1 minus 100 ulp."""
    x = float(t_end)
    for _ in range(100):
        x = float(np.nextafter(x, -np.inf))
    return x


# Adapted from diffrax (https://github.com/patrick-kidger/diffrax), Apache-2.0; licence in LICENSES/diffrax-Apache-2.0.txt.
def _record_one_k(step_fn, t0, y0, t_end, cfg, dt0=0.1, max_steps=131072, trace=None):
    """The loop of GRAVITAX rodas5p_engine.record_one_k (no wall cap, no nodes). ``step_fn(t,
    y, dt_eff) -> (y1, scaled)``. Appends (t, dt_eff, keep, dt_new, prev_inv, prev_prev_inv,
    clip) per attempt to ``trace`` when given."""
    floor = _clip_floor(t_end)
    t = float(t0)
    y = y0
    tnext = t + dt0
    if tnext > floor:
        tnext = t_end
    prev_inv = prev_prev_inv = 1.0
    n_acc = n_rej = 0
    status = 0
    while t < t_end:
        if n_acc + n_rej >= max_steps:
            status = 1
            break
        dt_eff = tnext - t
        y1, scaled_j = step_fn(t, y, dt_eff)
        scaled = float(scaled_j)
        keep = bool(scaled < 1.0)
        dt_new, (prev_inv, prev_prev_inv) = _controller_adapt(
            scaled, keep, dt_eff, prev_inv, prev_prev_inv, cfg)
        t_att = t
        if keep:
            t = tnext
            y = y1
            n_acc += 1
        else:
            n_rej += 1
        t = min(t, t_end)
        cand = t + dt_new
        clip = None
        if cand > floor:
            cand = t_end if keep else t + 0.5 * (t_end - t)
            clip = "end" if keep else "half"
        tnext = cand
        if trace is not None:
            trace.append((t_att, dt_eff, keep, dt_new, float(prev_inv), float(prev_prev_inv), clip))
    if status == 0 and not np.all(np.isfinite(np.asarray(y))):
        status = 3
    return y, n_acc, n_rej, status


def _ref_gravitax(errs, t0, t1, dt0, max_steps):
    m = [0]

    def step(t, y, dt):
        i = min(m[0], len(errs) - 1)
        m[0] += 1
        return y, errs[i]
    tr = []
    _y, na, nr, st = _record_one_k(step, t0, np.zeros(1), t1, _CL, dt0=dt0, max_steps=max_steps,
                                   trace=tr)
    a = list(zip(*tr)) if tr else [[]] * 7
    return dict(t=np.array(a[0]), h=np.array(a[1]), keep=np.array(a[2], bool),
                dt_next=np.array(a[3]), hist0=np.array(a[4]), hist1=np.array(a[5]),
                clips=list(a[6]), n_acc=na, n_rej=nr, status=st)


# ---- sequences --------------------------------------------------------------------------
def _sequences(controller):
    rng = np.random.default_rng(7)
    seqs = []
    for s in range(4):        # random mixtures, log-uniform errors in [1e-4, 10]
        e = 10.0 ** rng.uniform(-4, 1, 600)
        ok = np.ones(600, np.int32)
        sp = rng.choice(600, 40, replace=False)
        e[sp[:10]] = 1.0      # boundary: gradsolve accepts, gravitax rejects
        e[sp[10:20]] = 0.0
        e[sp[20:30]] = np.inf  # an LU-check failure / non-finite step
        if controller == "gradsolve":
            e[sp[30:40]] = np.nan
            ok[sp[30:40]] = 0
        seqs.append((e, ok, 0.0, [5.0, 50.0, 1.0, 3e3][s], [0.01, 0.5, 0.3, 1.0][s], 400))
    # growth to the end: tiny errors, then a rejection while crossing the end
    e = np.array([1e-9] * 12 + [5.0, 1e-9, 5.0, 5.0, 1e-9, 1e-9])
    seqs.append((e, np.ones(e.size, np.int32), 0.0, 1.0, 1e-3, 100))
    # a rejected crossing of the 100-ulp floor (gravitax: next try at half the remaining
    # interval). A rejected factor is at most 0.9, so this needs t within ~1000 ulp of t1, and
    # a previous accepted error near 1 so the PI history term keeps the factor near 0.9:
    # start 300 ulp before t1 = 1 with dt0 = 150 ulp; accept at 0.99 (lands 150 ulp before t1,
    # next try clipped to t1), reject at 1 + 1e-7 (0.9 x 150 ulp crosses the floor).
    t0n = 1.0
    for _ in range(300):
        t0n = float(np.nextafter(t0n, -np.inf))
    e = np.array([0.99, 1.0000001, 0.5, 0.5, 0.5, 0.5])
    seqs.append((e, np.ones(e.size, np.int32), t0n, 1.0, 150 * (1.0 - t0n) / 300, 50))
    # non-zero t0 (floor and clip scale), all accepted at moderate error
    e = np.full(50, 0.3)
    seqs.append((e, np.ones(50, np.int32), 1.0e3, 1.0e3 + 2.5, 0.05, 100))
    # repeated rejection: gradsolve ends with status 2 (underflow); gravitax hits max_steps
    e = np.full(10, 1e8)
    seqs.append((e, np.ones(10, np.int32), 0.0, 1.0, 0.1, 300))
    # max_steps exhaustion
    e = np.full(10, 0.5)
    seqs.append((e, np.ones(10, np.int32), 0.0, 100.0, 1e-3, 7))
    return seqs


def _assert_same(got, ref, label):
    for k in ("n_acc", "n_rej", "status"):
        assert got[k] == ref[k], f"{label}: {k} {got[k]} != {ref[k]}"
    assert got["n_attempts"] == len(ref["t"]), f"{label}: attempts {got['n_attempts']} != {len(ref['t'])}"
    for k in ("t", "h", "dt_next", "hist0", "hist1"):
        np.testing.assert_array_equal(got[k], ref[k], err_msg=f"{label}: {k}")
    np.testing.assert_array_equal(got["keep"], ref["keep"], err_msg=f"{label}: keep")


def test_gradsolve_controller_conformance():
    h = _ctrl_handle("gradsolve")
    statuses = set()
    for n, (e, ok, t0, t1, dt0, ms) in enumerate(_sequences("gradsolve")):
        ref = _ref_gradsolve(e, ok, t0, t1, dt0, ms)
        got = C.ctrl_sequence(h, e, ok, t0=t0, t1=t1, dt0=dt0, max_steps=ms)
        _assert_same(got, ref, f"gradsolve seq {n}")
        statuses.add(ref["status"])
    assert statuses == {0, 1, 2}, statuses


def test_gravitax_controller_conformance():
    h = _ctrl_handle("gravitax")
    statuses, clips = set(), set()
    for n, (e, ok, t0, t1, dt0, ms) in enumerate(_sequences("gravitax")):
        ref = _ref_gravitax(e, t0, t1, dt0, ms)
        got = C.ctrl_sequence(h, e, ok, t0=t0, t1=t1, dt0=dt0, max_steps=ms)
        _assert_same(got, ref, f"gravitax seq {n}")
        statuses.add(ref["status"])
        clips.update(c for c in ref["clips"] if c)
    assert {0, 1} <= statuses, statuses
    assert clips == {"end", "half"}, f"endpoint clipping not exercised: {clips}"


# =============================================================================================
# 2. gravitax controller on a stiff problem: transcription around rodas5p_trial_step
# =============================================================================================

# Adapted from diffrax (https://github.com/patrick-kidger/diffrax), Apache-2.0; licence in LICENSES/diffrax-Apache-2.0.txt.
def _gravitax_trial_step(f, rtol, atol, idx, guard):
    """make_trial_step_cls (transcribed): NaN err -> inf, NaN y1 -> y for the scale, RMS over
    the static index list plus the psi guard term."""
    idx = jnp.asarray(idx)

    @jax.jit
    def step(t, y, dt, p):
        res = rodas5p_trial_step(f, t, y, dt, p)
        y1 = res.y_next
        y_err = jnp.where(jnp.isnan(res.y_err), jnp.inf, res.y_err)
        y1c = jnp.where(jnp.isnan(y1).any(), y, y1)
        scale = atol + jnp.maximum(jnp.abs(y), jnp.abs(y1c)) * rtol
        scaled = (y_err / scale)[idx]
        if guard is not None:
            coef, ig2, ir2 = guard
            k2 = p[0] * p[0]
            extra = coef * jnp.abs(y_err[ig2] + y_err[ir2]) / (2.0 * k2 * rtol)
            scaled = jnp.concatenate([scaled, jnp.reshape(extra, (1,))])
        return y1, jnp.sqrt(jnp.mean(scaled ** 2))
    return step


def test_gravitax_controller_stiff_solve_matches_transcription():
    f, D, P, prow, u0, t0, t1 = PROBLEMS["hires"][:7]
    idx, guard = (0, 2, 5, 7), (0.001, 1, 3)
    rtol, atol = 1e-6, 1e-10
    rng = np.random.default_rng(3)
    y0 = np.tile(u0, (4, 1)) * np.clip(1 + 0.5 * rng.uniform(-0.5, 0.5, (4, D)), 0, None)
    params = np.array([[0.3], [0.5], [1.0], [2.0]])    # k = p[0] enters the guard
    step = _gravitax_trial_step(f, rtol, atol, idx, guard)
    ref_y, ref_a, ref_r = [], [], []
    for i in range(4):
        pj = jnp.asarray(params[i])
        y, na, nr, st = _record_one_k(lambda t, y, dt, pj=pj: step(t, y, dt, pj), t0,
                                      jnp.asarray(y0[i]), t1, _CL, dt0=0.1, max_steps=20000)
        assert st == 0
        ref_y.append(np.asarray(y))
        ref_a.append(na)
        ref_r.append(nr)
    ref_y = np.array(ref_y)
    h = C.build(f, D, P, controller="gravitax", norm_idx=idx, psi_guard=guard)
    r = C.solve(h, y0, params, rtol=rtol, atol=atol, t0=t0, t1=t1, max_steps=20000)
    tot_a, tot_k = sum(ref_a), int(r.accepted_steps.sum())
    tot_t, tot_kt = sum(ref_a) + sum(ref_r), int((r.accepted_steps + r.rejected_steps).sum())
    print(f"\ngravitax HIRES: accepted {r.accepted_steps} vs {ref_a}; rejected "
          f"{r.rejected_steps} vs {ref_r}")
    assert abs(tot_k - tot_a) <= 0.01 * tot_a
    assert abs(tot_kt - tot_t) <= 0.01 * tot_t
    scaled = np.abs(r.y_final - ref_y) / (atol + rtol * np.abs(ref_y))
    assert scaled.max() <= 1.0, scaled.max()


# =============================================================================================
# 3. gradsolve controller against record_rodas5p (small n)
# =============================================================================================

def _batch(name, n, divergence=0.5, seed=0):
    f, D, P, prow, u0 = PROBLEMS[name][:5]
    rng = np.random.default_rng(seed)
    y0 = np.tile(u0, (n, 1))
    fac = np.clip(1.0 + divergence * rng.uniform(-0.5, 0.5, size=y0.shape), 0.0, None)
    y0 = np.where(u0 > 0, y0 * fac, y0)
    params = np.tile(prow, (n, 1))
    if name == "robertson":
        params[:, 1] *= 1.0 + divergence * rng.uniform(0.0, 1.0, size=n)
    return y0, params


@pytest.mark.parametrize("start_restart", [False, True])
@pytest.mark.parametrize("name", ["robertson", "hires", "pollu"])
def test_gradsolve_solve_matches_record_rodas5p(name, start_restart):
    f, D, P, prow, u0, t0, t1 = PROBLEMS[name][:7]
    rtol, atol = 1e-6, 1e-10
    y0, params = _batch(name, 6)
    yr, _dts, na, nr = record_rodas5p(f, y0, params, t0, t1, rtol=rtol, atol=atol,
                                      recorder="host", start_restart=start_restart)
    h = C.build(f, D, P, start_restart=start_restart)   # the same start on both sides
    r = C.solve(h, y0, params, rtol=rtol, atol=atol, t0=t0, t1=t1)
    assert (r.status == 0).all()
    print(f"\n{name}: accepted {r.accepted_steps.sum()} vs {na.sum()}, rejected "
          f"{r.rejected_steps.sum()} vs {nr.sum()}; per-traj |d acc| max "
          f"{np.abs(r.accepted_steps - na).max()}")
    assert abs(r.accepted_steps.sum() - na.sum()) <= 0.01 * na.sum()
    att_k, att_r = (r.accepted_steps + r.rejected_steps).sum(), (na + nr).sum()
    assert abs(att_k - att_r) <= 0.01 * att_r
    scaled = np.abs(r.y_final - yr) / (atol + rtol * np.abs(yr))
    assert scaled.max() <= 1.0, scaled.max()


# =============================================================================================
# 4. ABI: tables with group offsets, per-trajectory inputs
# =============================================================================================
_K = 40                 # knots of the rate table
_L = 2 + _K             # table row: [u0, du, r_0 .. r_{K-1}]


def tab_field(t, y, p, tab):
    """A rate r(t) linearly interpolated from a per-group table (traced index, clamped)."""
    u = (t - tab[0]) / tab[1]
    i = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, _K - 2)
    w = u - i
    r = (1.0 - w) * tab[2 + i] + w * tab[3 + i]
    return jnp.stack([-r * y[0] + p[0] * y[1],
                      r * y[0] - (p[0] + p[1]) * y[1],
                      p[1] * y[1] - 0.1 * y[2]])


def _abi_inputs(n=37):
    rng = np.random.default_rng(11)
    tab = np.zeros((3, _L))
    for g in range(3):
        tab[g, 0] = -0.5 + 0.1 * g
        tab[g, 1] = 5.0 / (_K - 1)
        tab[g, 2:] = (5.0 + 20.0 * g) * (1.0 + 0.5 * np.sin(np.linspace(0, 3 + g, _K)))
    group = rng.integers(0, 3, n).astype(np.int32)
    group[:3] = [0, 1, 2]
    return dict(tab=tab, group=group,
                y0=rng.uniform(0.5, 1.5, (n, 3)), p=rng.uniform(0.5, 2.0, (n, 2)),
                t0=rng.uniform(0.0, 0.3, n), t1=rng.uniform(2.5, 4.0, n),
                rtol=10.0 ** rng.uniform(-8, -5, n), atol=10.0 ** rng.uniform(-12, -9, n))


@pytest.mark.parametrize("controller", ["gradsolve", "gravitax"])
def test_abi_batch_equals_single_runs(controller):
    a = _abi_inputs()
    h = C.build(tab_field, 3, 2, _L, controller=controller)
    r = C.solve(h, a["y0"], a["p"], rtol=a["rtol"], atol=a["atol"], t0=a["t0"], t1=a["t1"],
                tab=a["tab"], group=a["group"])
    assert (r.status == 0).all()
    for i in range(a["y0"].shape[0]):
        g = int(a["group"][i])
        s = C.solve(h, a["y0"][i:i + 1], a["p"][i:i + 1], rtol=a["rtol"][i], atol=a["atol"][i],
                    t0=a["t0"][i], t1=a["t1"][i], tab=a["tab"][g:g + 1], group=0)
        np.testing.assert_array_equal(r.y_final[i], s.y_final[0])
        assert (r.accepted_steps[i], r.rejected_steps[i]) == (s.accepted_steps[0],
                                                                s.rejected_steps[0])


def test_table_trajectory_matches_record_rodas5p():
    """The table row a trajectory reads is the right one (group 2, nonzero offset).

    Decisive and platform-independent: one attempted step of the kernel on its group's row
    equals rodas5p_trial_step on a closure over that row (y_next within 1e-12 max|y|, err
    within 1e-12 max_j ||u_j||), at several (t, h) including steps across knots. Then the
    whole solve: error against a tight reference (record_rodas5p at rtol and atol x 1e-4)
    within the 10-tolerance-unit limit of the accuracy criterion. This field is only C0 in t (a kink at every
    knot), so record_rodas5p's own mesh at the same tolerance depends on rounding and moves
    between platforms; its error and counts are printed, not asserted."""
    from gradsolve.solvers.rodas5p_step import RODAS5P_GAMMA, _rodas5p_stages
    a = _abi_inputs()
    i = 2
    g = int(a["group"][i])
    assert g == 2
    row = jnp.asarray(a["tab"][g])
    h = C.build(tab_field, 3, 2, _L)

    def f(t, y, p):
        return tab_field(t, y, p, row)
    y, pj = a["y0"][i], jnp.asarray(a["p"][i])
    for t in (0.05, 0.77, 1.5, 2.9):
        for dt in (1e-3, 0.05, 0.3):
            yn, er, _en, ok = C.step(h, y[None], a["p"][i:i + 1], t, dt, rtol=1e-6, atol=1e-10,
                                     tab=a["tab"], group=g)
            sr = rodas5p_trial_step(f, t, jnp.asarray(y), dt, pj)
            umax = np.abs(RODAS5P_GAMMA @ np.asarray(_rodas5p_stages(f, t, jnp.asarray(y), dt,
                                                                       pj))).max()
            ynr = np.asarray(sr.y_next)
            assert ok[0]
            assert np.abs(yn[0] - ynr).max() <= 1e-12 * max(np.abs(y).max(), np.abs(ynr).max())
            assert np.abs(er[0] - np.asarray(sr.y_err)).max() <= 1e-12 * umax
    rtol, atol, t0, t1 = 1e-7, 1e-11, float(a["t0"][i]), float(a["t1"][i])
    r = C.solve(h, a["y0"][i:i + 1], a["p"][i:i + 1], rtol=rtol, atol=atol, t0=t0, t1=t1,
                tab=a["tab"], group=g)
    args = (f, a["y0"][i:i + 1], a["p"][i:i + 1], t0, t1)
    yr, _d, na, nr = record_rodas5p(*args, rtol=rtol, atol=atol, recorder="host")
    yt = record_rodas5p(*args, rtol=rtol * 1e-4, atol=atol * 1e-4, recorder="host")[0]
    ek = float((np.abs(r.y_final[0] - yt[0]) / (atol + rtol * np.abs(yt[0]))).max())
    er_ = float((np.abs(yr[0] - yt[0]) / (atol + rtol * np.abs(yt[0]))).max())
    print(f"\ntable trajectory: accepted {r.accepted_steps[0]} vs {na[0]}, rejected "
          f"{r.rejected_steps[0]} vs {nr[0]}; error vs tight reference: kernel {ek:.2e}, "
          f"record_rodas5p {er_:.2e} (reported)")
    assert ek <= 10.0, ek

def _has_cuda():
    try:
        return shutil.which("nvcc") is not None and any(d.platform == "gpu" for d in jax.devices())
    except Exception:  # noqa: BLE001
        return False


@functools.lru_cache(maxsize=None)
def _abi_tight_references():
    """The whole-interval tight reference: record_rodas5p at rtol and atol x 1e-4, one trajectory
    at a time on a closure over its table row, for every trajectory of _abi_inputs()."""
    a = _abi_inputs()
    out = []
    for i in range(a["y0"].shape[0]):
        row = jnp.asarray(a["tab"][int(a["group"][i])])

        def f(t, y, p, row=row):
            return tab_field(t, y, p, row)
        out.append(record_rodas5p(f, a["y0"][i:i + 1], a["p"][i:i + 1], float(a["t0"][i]),
                                  float(a["t1"][i]), rtol=a["rtol"][i] * 1e-4,
                                  atol=a["atol"][i] * 1e-4, recorder="host")[0][0])
    return np.asarray(out)


def _abi_breakpoints(a, i):
    """[t0, the knots of trajectory i's table row inside (t0, t1), t1]: the field is only C0 at
    the knots (tab[0] + tab[1] j), so a step must not cross one."""
    row = a["tab"][int(a["group"][i])]
    t0, t1 = float(a["t0"][i]), float(a["t1"][i])
    margin = 1e-9 * (t1 - t0)
    knots = [float(row[0] + row[1] * j) for j in range(_K)]
    return [t0] + [k for k in knots if t0 + margin < k < t1 - margin] + [t1]


def _abi_piecewise(solve_piece, a):
    """Every trajectory integrated piece by piece between its knots: the solve of piece m (all
    trajectories that have one) ends at the knot, and the next restarts from its final state.
    ``solve_piece(y0, p, rtol, atol, t0, t1, group)`` -> (y_final, accepted, status). Returns
    ``(y_final[n, 3], summed accepted steps, every status 0)``."""
    n = a["y0"].shape[0]
    bps = [_abi_breakpoints(a, i) for i in range(n)]
    y = np.array(a["y0"], dtype=np.float64)
    accepted, ok = 0, True
    for m in range(max(len(b) for b in bps) - 1):
        idx = [i for i in range(n) if m < len(bps[i]) - 1]
        t0 = np.array([bps[i][m] for i in idx])
        t1 = np.array([bps[i][m + 1] for i in idx])
        yf, acc, st = solve_piece(y[idx], a["p"][idx], a["rtol"][idx], a["atol"][idx], t0, t1,
                                  a["group"][idx])
        y[idx] = yf
        accepted += int(np.sum(acc))
        ok = ok and bool((np.asarray(st) == 0).all())
    return y, accepted, ok


@functools.lru_cache(maxsize=None)
def _abi_piecewise_tight_references():
    """The piecewise tight reference: record_rodas5p at rtol and atol x 1e-4 on the same pieces."""
    a = _abi_inputs()
    rows = [jnp.asarray(r) for r in a["tab"]]

    def piece(y0, p, rtol, atol, t0, t1, group):
        out = []
        for k in range(y0.shape[0]):
            row = rows[int(group[k])]

            def f(t, y, pp, row=row):
                return tab_field(t, y, pp, row)
            out.append(record_rodas5p(f, y0[k:k + 1], p[k:k + 1], float(t0[k]), float(t1[k]),
                                      rtol=rtol[k] * 1e-4, atol=atol[k] * 1e-4,
                                      recorder="host")[0][0])
        return np.asarray(out), np.zeros(len(out)), np.zeros(len(out))
    return _abi_piecewise(piece, a)[0]


def _abi_units(a, y, ref):
    """Error of y against ref per trajectory, in units of that trajectory's atol + rtol |ref|."""
    return (np.abs(np.asarray(y) - ref)
            / (a["atol"][:, None] + a["rtol"][:, None] * np.abs(ref))).max(axis=1)


def _abi_solve_piece(h, **kw):
    tab = _abi_inputs()["tab"]

    def piece(y0, p, rtol, atol, t0, t1, group):
        r = C.solve(h, y0, p, rtol=rtol, atol=atol, t0=t0, t1=t1, tab=tab, group=group,
                    check=False, **kw)
        return r.y_final, r.accepted_steps, r.status
    return piece


def _abi_report_whole_interval(label, h, a, kw):
    """Printed, not asserted: the whole-interval solve against the whole-interval tight reference."""
    r = C.solve(h, a["y0"], a["p"], rtol=a["rtol"], atol=a["atol"], t0=a["t0"], t1=a["t1"],
                tab=a["tab"], group=a["group"], check=False, **kw)
    u = _abi_units(a, r.y_final, _abi_tight_references())
    print(f"\n{label}, whole interval (not asserted): max {u.max():.3f} tolerance units, worst "
          f"trajectory {int(np.argmax(u))}, statuses 0: {bool((r.status == 0).all())}")


@pytest.mark.slow
@pytest.mark.parametrize("controller", ["gradsolve", "gravitax"])
def test_abi_piecewise_cpu_matches_tight_reference(controller):
    """The CPU half of test_abi_cuda_matches_cpu (no GPU needed): every one of the 37 trajectories
    integrated piece by piece between the knots of its table row, against the same pieces of the
    tight reference (record_rodas5p at rtol and atol x 1e-4), within 10 tolerance units, all
    statuses 0. The whole-interval comparison is printed, not asserted."""
    a = _abi_inputs()
    h = C.build(tab_field, 3, 2, _L, controller=controller)
    y, _acc, ok = _abi_piecewise(_abi_solve_piece(h), a)
    u = _abi_units(a, y, _abi_piecewise_tight_references())
    print(f"\n{controller} cpu, piecewise: max {u.max():.3f} tolerance units, worst trajectory "
          f"{int(np.argmax(u))}")
    assert ok
    assert u.max() <= 10.0, (int(np.argmax(u)), u.max())
    _abi_report_whole_interval(f"{controller} cpu", h, a, {})


@pytest.mark.skipif(not _has_cuda(), reason="needs nvcc and a CUDA device")
@pytest.mark.parametrize("controller", ["gradsolve", "gravitax"])
def test_abi_cuda_matches_cpu(controller):
    """The ABI inputs through the nvcc build (block 16: n = 37 is three blocks, the last partial)
    and through the CPU build. Each of the 37 trajectories is integrated piece by piece between
    the knots of its table row (each solve stops at the next knot inside [t0, t1] and the next
    restarts from its final state, so no step crosses a kink), and the tight reference
    (record_rodas5p at rtol and atol x 1e-4) is built on the same pieces. Asserted: every status 0;
    each build within 10 tolerance units of the reference on all 37 trajectories, the accuracy
    limit of the accuracy criterion above; the accepted steps, summed over the
    pieces, within 1 per cent between CUDA and CPU. The CUDA and CPU states are not compared with
    each other: GPU arithmetic contracts multiply-adds (--fmad=true) and the CPU build does not
    (-ffp-contract=off), and a recorded comparison shows that contraction moves a
    CUDA-against-CPU comparison by factors of 2 to 6. The solves are piecewise because the field
    is only C0 in t: across a kink the error estimate is not reliable and the step sequence
    drifts with rounding. Not asserted, printed: the whole-interval comparison of each build against
    the whole-interval tight reference (max tolerance units and the worst trajectory)."""
    a = _abi_inputs()
    hc = C.build(tab_field, 3, 2, _L, controller=controller)
    hg = C.build(tab_field, 3, 2, _L, controller=controller, device="cuda")
    ref = _abi_piecewise_tight_references()
    yc, acc_c, ok_c = _abi_piecewise(_abi_solve_piece(hc), a)
    yg, acc_g, ok_g = _abi_piecewise(_abi_solve_piece(hg, device="cuda", block=16), a)
    assert ok_c and ok_g
    assert abs(acc_g - acc_c) <= 0.01 * acc_c, (acc_g, acc_c)
    for name, y in (("cpu", yc), ("cuda", yg)):
        u = _abi_units(a, y, ref)
        print(f"\n{controller} {name}, piecewise: max {u.max():.3f} tolerance units, worst "
              f"trajectory {int(np.argmax(u))}")
        assert u.max() <= 10.0, (name, int(np.argmax(u)), u.max())
    _abi_report_whole_interval(f"{controller} cpu", hc, a, {})
    _abi_report_whole_interval(f"{controller} cuda", hg, a, dict(device="cuda", block=16))


def test_prepare_run_device_arrays_equal_solve():
    """The timing API: prepare() once (device arrays, SoA), run() returns jax arrays with no
    host transfer; the results equal solve()'s."""
    a = _abi_inputs()
    h = C.build(tab_field, 3, 2, _L, controller="gravitax")
    kw = dict(rtol=a["rtol"], atol=a["atol"], t0=a["t0"], t1=a["t1"], tab=a["tab"],
              group=a["group"])
    inp = h.prepare(a["y0"], a["p"], **kw)
    assert all(isinstance(v, jax.Array) for v in inp.values())
    assert inp["y0"].shape == (3, a["y0"].shape[0]) and inp["tab"].shape == a["tab"].shape
    yf, na, nr, st = h.run(inp, max_steps=50000)
    yf.block_until_ready()
    assert isinstance(yf, jax.Array) and yf.shape == (3, a["y0"].shape[0])
    r = C.solve(h, a["y0"], a["p"], **kw)
    np.testing.assert_array_equal(np.asarray(yf).T, r.y_final)
    np.testing.assert_array_equal(np.asarray(na), r.accepted_steps)
    np.testing.assert_array_equal(np.asarray(nr), r.rejected_steps)
    np.testing.assert_array_equal(np.asarray(st), r.status)
