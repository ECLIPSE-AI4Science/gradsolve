"""Per-state absolute-tolerance weight of the gravitax norm (build(..., atol_weight=...)).

With weights w (one per norm state, in the order of norm_idx) the norm's scale is
sc_i = atol * w_i + max(|y_i|, |y_next,i|) * rtol; the psi term and the safeguards are unchanged.

* atol_weight=None gives the byte-identical source (sha256 recorded before the option existed).
* All-ones weights emit the multiplication by 1.0 and give bitwise the default results.
* A host transcription (rodas5p_trial_step with the weighted gravitax norm, record_one_k's loop
  with CL_CONTROLLER) agrees with the kernel attempt by attempt. At every host attempt the
  kernel's one-step entry gives the same accept/reject decision, and its scaled norm equals,
  bitwise, the weighted norm formula evaluated in Python on the kernel's own y, y_next and error
  vector (the two steppers' error vectors differ by rounding, up to about 1e-7 relative here, so
  the norm is checked on one stepper's output). The whole kernel solve has the host's accepted and
  rejected counts, which differ from the unweighted build's.
* The weight is part of the lane key and is validated.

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
from tests.test_cuda_rodas5p_ctrl import _SRC_SHA256_BEFORE, _record_ctrl  # noqa: E402
from tests.test_cuda_rodas5p_step import PROBLEMS, robertson  # noqa: E402

_ROB = dict(controller="gravitax", norm_idx=(0, 1, 2), psi_guard=(0.001, 0, 1))


def test_none_is_byte_identical_and_ones_emit_the_weight():
    pr = cg.pieces_from_jax(robertson, 3, 3)
    g = cg.generate(pr, 3, 3, 0, residual_check="componentwise", atol_weight=None, **_ROB)
    assert hashlib.sha256(g.source.encode()).hexdigest() == \
        _SRC_SHA256_BEFORE["rob_gravitax_idx_guard"]
    assert cg.emit_norm_gravitax((0, 1, 2), (0.001, 0, 1), 3, 3) == \
        cg.emit_norm_gravitax((0, 1, 2), (0.001, 0, 1), 3, 3, None)
    body = cg.emit_norm_gravitax((0, 1, 2), (0.001, 0, 1), 3, 3, (1, 1, 1))
    assert body.count("atol * (real)(1.0) +") == 3
    body = cg.emit_norm_gravitax((0, 2), None, 3, 3, (1.0, 40.0))
    assert "atol * (real)(1.0) + fmax(fabs(y[0])" in body
    assert "atol * (real)(40.0) + fmax(fabs(y[2])" in body


@pytest.mark.parametrize("name", ["robertson", "hires"])
def test_all_ones_is_bitwise_the_default(name):
    f, D, P, prow, u0, t0, t1 = PROBLEMS[name][:7]
    idx = (0, 1, 2) if name == "robertson" else (0, 2, 5, 7)
    rng = np.random.default_rng(3)
    y0 = np.tile(u0, (6, 1)) * np.where(u0 > 0, 1 + 0.25 * rng.uniform(-1, 1, (6, D)), 1.0)
    p = np.tile(prow, (6, 1))
    kw = dict(rtol=1e-6, atol=1e-10, t0=t0, t1=t1)
    h0 = C.build(f, D, P, controller="gravitax", norm_idx=idx)
    h1 = C.build(f, D, P, controller="gravitax", norm_idx=idx, atol_weight=np.ones(len(idx)))
    assert h0.source != h1.source and h1.atol_weight == (1.0,) * len(idx)
    r0, r1 = C.solve(h0, y0, p, **kw), C.solve(h1, y0, p, **kw)
    assert (r0.status == 0).all()
    np.testing.assert_array_equal(r1.y_final, r0.y_final)
    np.testing.assert_array_equal(r1.accepted_steps, r0.accepted_steps)
    np.testing.assert_array_equal(r1.rejected_steps, r0.rejected_steps)


def test_host_transcription_attempt_by_attempt():
    f, D, P, prow, u0, t0, t1 = PROBLEMS["hires"][:7]
    idx, guard, w = (0, 2, 5, 7), (0.001, 1, 3), (1.0, 40.0, 10.0, 100.0)
    rtol, atol = 1e-6, 1e-10
    jidx, jw = jnp.asarray(idx), jnp.asarray(w)

    @jax.jit
    def step(t, y, dt, p):          # make_trial_step_cls's norm, with the weighted atol
        res = rodas5p_trial_step(f, t, y, dt, p)
        y1 = res.y_next
        y_err = jnp.where(jnp.isnan(res.y_err), jnp.inf, res.y_err)
        y1c = jnp.where(jnp.isnan(y1).any(), y, y1)
        scale = atol * jw + jnp.maximum(jnp.abs(y), jnp.abs(y1c))[jidx] * rtol
        scaled = y_err[jidx] / scale
        extra = guard[0] * jnp.abs(y_err[guard[1]] + y_err[guard[2]]) / (2.0 * p[0] * p[0] * rtol)
        scaled = jnp.concatenate([scaled, jnp.reshape(extra, (1,))])
        return y1, jnp.sqrt(jnp.mean(scaled ** 2))
    y0 = u0 * np.where(u0 > 0, 1.1, 1.0)
    pp = np.array([0.5])
    att = []

    def host_step(t, y, dt):
        y1, e = step(t, y, dt, jnp.asarray(pp))
        att.append((float(t), np.asarray(y).copy(), float(dt), float(e)))
        return y1, e
    cfg = cg.normalize_ctrl("gravitax-cl")         # CL_CONTROLLER (bitwise ctrl=None)
    _yr, na, nr, st = _record_ctrl(host_step, t0, jnp.asarray(y0), t1, cfg, 0.1, 20000)
    assert st == 0 and nr > 0
    h = C.build(f, D, P, controller="gravitax", norm_idx=idx, psi_guard=guard, atol_weight=w)
    T = np.array([a[0] for a in att])
    Y = np.stack([a[1] for a in att])
    H = np.array([a[2] for a in att])
    E = np.array([a[3] for a in att])
    yn, er, en, ok = C.step(h, Y, np.tile(pp, (len(att), 1)), T, H, rtol=rtol, atol=atol)
    assert ok.all()
    np.testing.assert_array_equal(en < 1.0, E < 1.0)
    rel = np.abs(en - E) / E
    assert rel.max() <= 1e-6, rel.max()
    for m in range(len(att)):      # the C norm's operations, in its order, in IEEE double
        y, y1, e = Y[m], yn[m], er[m]
        anynan = bool(np.isnan(y1).any())
        s2 = 0.0
        for n_, i in enumerate(idx):
            ei = float(e[i]) if not np.isnan(e[i]) else np.inf
            y1c = float(y[i]) if anynan else float(y1[i])
            sc = atol * w[n_] + max(abs(float(y[i])), abs(y1c)) * rtol
            q = ei / sc
            s2 += q * q
        eg, er_ = float(e[guard[1]]), float(e[guard[2]])
        extra = (guard[0] * abs(eg + er_)) / ((2.0 * (pp[0] * pp[0])) * rtol)
        s2 += extra * extra
        assert float(en[m]) == np.sqrt(s2 / (len(idx) + 1)), m
    r = C.solve(h, y0[None], pp[None], rtol=rtol, atol=atol, t0=t0, t1=t1, max_steps=20000)
    assert (int(r.accepted_steps[0]), int(r.rejected_steps[0])) == (na, nr)
    r0 = C.solve(C.build(f, D, P, controller="gravitax", norm_idx=idx, psi_guard=guard),
                 y0[None], pp[None], rtol=rtol, atol=atol, t0=t0, t1=t1, max_steps=20000)
    print(f"\nHIRES weighted: kernel {na}/{nr} = host ({len(att)} attempts, stepper-vs-stepper "
          f"max rel norm diff {rel.max():.1e}); unweighted {r0.accepted_steps[0]}/{r0.rejected_steps[0]}")
    assert (int(r0.accepted_steps[0]), int(r0.rejected_steps[0])) != (na, nr)


def test_weight_is_in_the_lane_key_and_validated(monkeypatch):
    fp = C.build(robertson, 3, 3, **_ROB).rhs_fingerprint
    lane = _lanes.Lane(name="test-robertson", residual_check="normwise_cheap",
                       residual_stages=None)
    monkeypatch.setitem(_lanes.VALIDATED_LANES, _lanes.lane_key(fp, "gravitax", (0, 1, 2),
                                                                 (0.001, 0, 1)), lane)
    assert C.build(robertson, 3, 3, **_ROB).lane == "test-robertson"
    hw = C.build(robertson, 3, 3, atol_weight=(1, 1, 10), **_ROB)
    assert hw.lane is None and hw.residual_check_resolved == "componentwise"
    assert hw.build_info["atol_weight"] == (1.0, 1.0, 10.0)
    assert _lanes.lane_key(fp, "gravitax", (0, 1, 2), None, None, np.array([1, 1, 10])) == \
        _lanes.lane_key(fp, "gravitax", [0, 1, 2], None, None, (1.0, 1.0, 10.0))
    for bad in ((1, 10), (1, 1, 0), (1, 1, -2), (1, 1, np.inf), (1, 1, np.nan)):
        with pytest.raises(ValueError, match="atol_weight"):
            C.build(robertson, 3, 3, atol_weight=bad, **_ROB)
    with pytest.raises(ValueError, match="atol_weight"):
        C.build(robertson, 3, 3, controller="gradsolve", atol_weight=(1, 1, 1))
    assert C.build(robertson, 3, 3, controller="gravitax", atol_weight=(1, 2, 3)).atol_weight \
        == (1.0, 2.0, 3.0)                                        # norm_idx None: all D states


def test_lane_dict_form_equals_the_sequence_form():
    """GRAVITAX's lane form {state: w} (solvers._LANE_ATOL_WEIGHT): unlisted states 1.0."""
    f, D, P = PROBLEMS["hires"][:3]
    idx = (0, 2, 5, 7)
    hs = C.build(f, D, P, controller="gravitax", norm_idx=idx, atol_weight=(1.0, 40.0, 1.0, 10.0))
    hd = C.build(f, D, P, controller="gravitax", norm_idx=idx, atol_weight={2: 40, 7: 10.0})
    assert hd.source == hs.source and hd.atol_weight == hs.atol_weight
    he = C.build(f, D, P, controller="gravitax", norm_idx=idx,
                 atol_weight={2: 40, 7: 10.0, 3: 99.0})       # state 3 is not a norm state
    assert he.source == hs.source
    assert cg.normalize_atol_weight({}, idx, D) == (1.0,) * 4
    for bad in ({8: 2.0}, {-1: 2.0}, {2.5: 2.0}, {2: 0.0}):
        with pytest.raises(ValueError, match="atol_weight"):
            cg.normalize_atol_weight(bad, idx, D)
