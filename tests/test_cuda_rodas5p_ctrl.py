"""The parameterised step controller of cuda_rodas5p (build(..., controller="gravitax", ctrl=...)).

* ctrl=None is GRAVITAX's CL_CONTROLLER exactly as before: the generated source is byte-identical
  to the pre-ctrl generator (sha256 recorded before the change, Robertson, three variants), and
  the preset "gravitax-cl" (CL_CONTROLLER written as a parameter set) gives bitwise the same
  results.
* SYN, a synthetic parameter set defined below (form "diffrax", one accept clip that may shrink
  h), finishes with status 0 on Robertson and HIRES.
* The ctrl form "diffrax" against a host-side Python transcription, attempt by attempt on
  prescribed error sequences (times, steps, decisions, proposed steps, history; endpoint
  clipping; errors of exactly 1, 0 and inf), for SYN and "gravitax-cl", and SYN on a whole HIRES
  solve around rodas5p_trial_step with the gravitax norm (accepted and rejected counts equal).
* ctrl is part of the lane key: a SYN build of a registered configuration resolves to the
  every-stage componentwise check. An unknown form, key or a bad clip raises ValueError.

CPU build; imports only gradsolve (+ numpy, jax, pytest).
"""
from __future__ import annotations

import hashlib
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)

if shutil.which("c++") is None and shutil.which("clang++") is None and shutil.which("g++") is None:
    pytest.skip("no host C++ compiler for the CPU build", allow_module_level=True)

from gradsolve.cuda import _lanes  # noqa: E402
from gradsolve.cuda import _rodas5p_codegen as cg  # noqa: E402
from gradsolve.cuda import cuda_rodas5p as C  # noqa: E402
from gradsolve.solvers.rodas5p_step import rodas5p_trial_step  # noqa: E402
from tests.test_cuda_rodas5p_solve import _clip_floor, _sequences  # noqa: E402
from tests.test_cuda_rodas5p_step import PROBLEMS, robertson  # noqa: E402

#: A synthetic parameter set of the parameterised controller (values chosen for these tests only).
SYN = dict(form="diffrax", safety=0.85, beta_err=0.19, beta_prev=0.03,
           accept_clip=(0.3, 5.0), reject_clip=(0.15, 0.85), history="accept")

#: sha256 of the generated source for the Robertson pieces with residual_check="componentwise", per build
#: configuration. If the translator, the LU emitter or a comment of the kernel template is changed on purpose,
#: these hashes change with it: re-record them then. A comment-only change leaves the preprocessed tokens
#: unchanged, as tests/test_cuda_rodas5p_token_identity.py checks (it pins the tokens of the forward kernel on
#: eight configurations). The tangent, live-mask, dt-record, threaded-loop, shared-primal and saves-layout blocks
#: of the template change the source text, not its tokens, when they are off.
_SRC_SHA256_BEFORE = {
    "rob_gravitax_idx_guard": "d0226852e29c43898b65c7d8d78f2e3fb3276a06987a0e0a36fac238299697d7",
    "rob_gravitax": "c1c4c40b0a71eae7ec2bb393f4c40cc022775affcdbc396ff8d8ea9cc98e8a9a",
    "rob_gradsolve": "27d7983f762a1e486dbba386113f806adacc9b4eaa3def1a1297fa4931c881e7",
}


def test_ctrl_none_source_is_byte_identical_and_gravitax_cl_is_bitwise():
    pr = cg.pieces_from_jax(robertson, 3, 3)
    cases = {"rob_gravitax_idx_guard": dict(controller="gravitax", norm_idx=(0, 1, 2),
                                            psi_guard=(0.001, 0, 1)),
             "rob_gravitax": dict(controller="gravitax"),
             "rob_gradsolve": dict(controller="gradsolve")}
    for name, kw in cases.items():
        src = cg.generate(pr, 3, 3, 0, residual_check="componentwise", **kw).source
        assert hashlib.sha256(src.encode()).hexdigest() == _SRC_SHA256_BEFORE[name], name
    prow, u0 = PROBLEMS["robertson"][3], PROBLEMS["robertson"][4]
    y0, p = np.tile(u0, (5, 1)), np.tile(prow, (5, 1))
    p[:, 1] *= np.linspace(1.0, 1.5, 5)
    kw = dict(rtol=1e-7, atol=1e-11, t0=0.0, t1=1e3)
    h0 = C.build(robertson, 3, 3, controller="gravitax")
    hc = C.build(robertson, 3, 3, controller="gravitax", ctrl="gravitax-cl")
    assert h0.ctrl is None and hc.ctrl == cg.normalize_ctrl("gravitax-cl")
    assert "#define GS_CTRL_PARAM 1" in hc.source and "GS_CTRL_PARAM" not in h0.source
    r0, rc = C.solve(h0, y0, p, **kw), C.solve(hc, y0, p, **kw)
    for a, b in ((r0.y_final, rc.y_final), (r0.accepted_steps, rc.accepted_steps),
                 (r0.rejected_steps, rc.rejected_steps), (r0.status, rc.status)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("name", ["robertson", "hires"])
def test_syn_finishes_on_robertson_and_hires(name):
    f, D, P, prow, u0, t0, t1 = PROBLEMS[name][:7]
    rng = np.random.default_rng(1)
    y0 = np.tile(u0, (6, 1)) * np.where(u0 > 0, 1 + 0.25 * rng.uniform(-1, 1, (6, D)), 1.0)
    p = np.tile(prow, (6, 1))
    h = C.build(f, D, P, controller="gravitax", ctrl=SYN)
    r = C.solve(h, y0, p, rtol=1e-6, atol=1e-10, t0=t0, t1=t1)
    assert (r.status == 0).all() and np.isfinite(r.y_final).all()
    r0 = C.solve(C.build(f, D, P, controller="gravitax"), y0, p, rtol=1e-6, atol=1e-10,
                 t0=t0, t1=t1)
    print(f"\n{name} SYN: accepted {r.accepted_steps.sum()} rejected {r.rejected_steps.sum()}"
          f" (CL: {r0.accepted_steps.sum()} / {r0.rejected_steps.sum()})")


# ---- host transcriptions of the parameterised controller (independent of the C) ------------
def _adapt(scaled, dt_eff, prev, cfg):
    """One decision of the parameterised controller: (keep, h_next, new history value)."""
    scaled = float(scaled)
    keep = bool(scaled < 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.float64(1.0) / np.float64(scaled)
    f1 = 1.0 if cfg["beta_err"] == 0 else inv ** cfg["beta_err"]
    f2 = 1.0 if cfg["beta_prev"] == 0 else prev ** (-cfg["beta_prev"])
    lo, hi = cfg["accept_clip"] if keep else cfg["reject_clip"]
    factor = float(np.clip(cfg["safety"] * f1 * f2, lo, hi))
    if inv == 0.0 or np.isinf(inv) or np.isnan(inv):
        inv = 1.0
    return keep, dt_eff * factor, (float(inv) if keep else prev)


def _record_ctrl(step_fn, t0, y0, t_end, cfg, dt0, max_steps, trace=None):
    """record_one_k's loop (end clipping, max_steps over attempts) with _adapt."""
    floor = _clip_floor(t_end)
    t, y = float(t0), y0
    tnext = t + dt0
    if tnext > floor:
        tnext = t_end
    prev, prev2 = 1.0, 1.0
    n_acc = n_rej = 0
    status = 0
    while t < t_end:
        if n_acc + n_rej >= max_steps:
            status = 1
            break
        dt_eff = tnext - t
        y1, scaled = step_fn(t, y, dt_eff)
        keep, dt_new, new_prev = _adapt(scaled, dt_eff, prev, cfg)
        if keep:
            prev2, prev = prev, new_prev
        t_att = t
        if keep:
            t, y = tnext, y1
            n_acc += 1
        else:
            n_rej += 1
        t = min(t, t_end)
        cand = t + dt_new
        if cand > floor:
            cand = t_end if keep else t + 0.5 * (t_end - t)
        tnext = cand
        if trace is not None:
            trace.append((t_att, dt_eff, keep, dt_new, float(prev), float(prev2)))
    return y, n_acc, n_rej, status


@pytest.mark.parametrize("ctrl", ["syn", "gravitax-cl"])
def test_ctrl_conformance_on_prescribed_error_sequences(ctrl):
    cfg = cg.normalize_ctrl(SYN if ctrl == "syn" else ctrl)
    h = C.build(robertson, 3, 3, controller="gravitax", ctrl=cfg)
    seqs = _sequences("gravitax")
    seqs.append((np.array([0.99, 0.97, 0.995, 0.5, 0.99, 1.5, 0.99, 0.2]),
                 np.ones(8, np.int32), 0.0, 3.0, 0.1, 60))         # accepted steps that shrink
    edge = [1.0, 0.3, 0.0, 0.4, np.inf, 0.6, 1.0, 2.0, 0.1]
    seqs.append((np.array(edge), np.ones(len(edge), np.int32), 0.0, 5.0, 0.05, 80))
    shrunk_on_accept = 0
    for n, (e, ok, t0, t1, dt0, ms) in enumerate(seqs):
        m = [0]

        def step(t, y, dt, e=e):
            i = min(m[0], len(e) - 1)
            m[0] += 1
            return y, e[i]
        tr = []
        _y, na, nr, st = _record_ctrl(step, t0, np.zeros(1), t1, cfg, dt0, ms, tr)
        got = C.ctrl_sequence(h, e, ok, t0=t0, t1=t1, dt0=dt0, max_steps=ms)
        assert (got["n_acc"], got["n_rej"], got["status"]) == (na, nr, st), n
        assert got["n_attempts"] == len(tr), n
        ref = np.array([r[:2] + r[3:] for r in tr]) if tr else np.zeros((0, 5))
        np.testing.assert_array_equal(np.stack([got["t"], got["h"], got["dt_next"],
                                                got["hist0"], got["hist1"]], 1), ref,
                                      err_msg=f"seq {n}")
        np.testing.assert_array_equal(got["keep"], [r[2] for r in tr], err_msg=f"seq {n}")
        shrunk_on_accept += sum(1 for r in tr if r[2] and r[3] < r[1])
    if cfg["accept_clip"][0] < 1.0:
        assert shrunk_on_accept > 0, "no accepted step shrank h: the accept clip is untested"


def test_syn_whole_solve_matches_the_host_transcription():
    f, D, P, prow, u0, t0, t1 = PROBLEMS["hires"][:7]
    idx, guard = (0, 2, 5, 7), (0.001, 1, 3)
    rtol, atol = 1e-6, 1e-10
    jidx = jnp.asarray(idx)

    @jax.jit
    def step(t, y, dt, p):          # make_trial_step_cls's norm around rodas5p_trial_step
        res = rodas5p_trial_step(f, t, y, dt, p)
        y1 = res.y_next
        y_err = jnp.where(jnp.isnan(res.y_err), jnp.inf, res.y_err)
        y1c = jnp.where(jnp.isnan(y1).any(), y, y1)
        scale = atol + jnp.maximum(jnp.abs(y), jnp.abs(y1c)) * rtol
        scaled = (y_err / scale)[jidx]
        extra = guard[0] * jnp.abs(y_err[guard[1]] + y_err[guard[2]]) / (2.0 * p[0] * p[0] * rtol)
        scaled = jnp.concatenate([scaled, jnp.reshape(extra, (1,))])
        return y1, jnp.sqrt(jnp.mean(scaled ** 2))
    y0 = u0 * np.where(u0 > 0, 1.1, 1.0)
    pp = np.array([0.5])
    yr, na, nr, st = _record_ctrl(lambda t, y, dt: step(t, y, dt, jnp.asarray(pp)), t0,
                                  jnp.asarray(y0), t1, SYN, 0.1, 20000)
    assert st == 0
    h = C.build(f, D, P, controller="gravitax", norm_idx=idx, psi_guard=guard, ctrl=SYN)
    r = C.solve(h, y0[None], pp[None], rtol=rtol, atol=atol, t0=t0, t1=t1, max_steps=20000)
    print(f"\nHIRES SYN: kernel {r.accepted_steps[0]}/{r.rejected_steps[0]}, host {na}/{nr}")
    assert (int(r.accepted_steps[0]), int(r.rejected_steps[0])) == (na, nr)
    scaled = np.abs(r.y_final[0] - np.asarray(yr)) / (atol + rtol * np.abs(np.asarray(yr)))
    assert scaled.max() <= 1.0, scaled.max()


def test_ctrl_is_part_of_the_lane_key(monkeypatch):
    kw = dict(controller="gravitax", norm_idx=(0, 1, 2), psi_guard=(0.001, 0, 1))
    fp = C.build(robertson, 3, 3, **kw).rhs_fingerprint
    lane = _lanes.Lane(name="test-robertson", residual_check="normwise_cheap",
                       residual_stages=None)
    monkeypatch.setitem(_lanes.VALIDATED_LANES, _lanes.lane_key(fp, "gravitax", (0, 1, 2),
                                                                 (0.001, 0, 1)), lane)
    assert C.build(robertson, 3, 3, **kw).lane == "test-robertson"
    hc = C.build(robertson, 3, 3, ctrl=SYN, **kw)
    assert hc.lane is None and hc.residual_check_resolved == "componentwise"
    assert _lanes.lane_key(fp, "gravitax", (0, 1, 2), (0.001, 0, 1), dict(SYN)) == \
        _lanes.lane_key(fp, "gravitax", [0, 1, 2], (0.001, 0, 1), cg.normalize_ctrl(SYN))
    with pytest.raises(ValueError):
        C.build(robertson, 3, 3, ctrl=SYN)                  # gradsolve controller
    with pytest.raises(ValueError):
        cg.normalize_ctrl(dict(SYN, unknown=1.0))
    with pytest.raises(ValueError):
        cg.normalize_ctrl(dict(SYN, accept_clip=(2.0, 1.0)))
    with pytest.raises(ValueError):
        cg.normalize_ctrl(dict(SYN, form="other"))
