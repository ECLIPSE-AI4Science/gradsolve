"""One attempted step of the generated cuda_rodas5p kernel (CPU host build) against
``rodas5p_trial_step`` (with mixed tolerances).

For Robertson, HIRES, POLLU-20 and two nonlinear non-autonomous fields (the parity field of
tests/test_rodas5p_dense.py and its order field), at several states along the solution and
several step sizes:

  * y_next within 1e-12 relative to max|y| (max over the state and the reference y_next);
  * y_err: |Delta err_i| <= a_i for every i, with a_i = 1e-12 max_j ||u_j||_inf (u_j
    the a/C-form stage vectors, u = Gamma @ k from the reference's alpha/Gamma increments);
  * the controller's scaled error norm (gradsolve norm, and the gravitax norm with a strict
    index subset, with and without the psi guard): no independent threshold, the
    allowance is propagated, |Delta norm| <= norm of the vector a with the same scales, i.e.
    sqrt(mean((a_i/sc_i)^2)) for the gradsolve norm (the gravitax form takes its index list and
    the guard term on a). Plus an exact formula check: the kernel's norm equals the Python norm
    of the kernel's own y_next and err to 1e-13 relative.
  * a step whose reference is non-finite (stage overflow) must be reported as failed (ok False).

Also: a short order-refinement check of the kernel's own step (local error O(h^6)), the
template on the hand-written Robertson stub, and the LU safety path (a zero pivot at a chosen
step size is reported as a failed step; the whole solve rejects it and recovers).

Imports only gradsolve (+ numpy, scipy, jax, pytest); the problems are written out below.
"""
from __future__ import annotations

import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import gradsolve  # noqa: F401  (float64)

if shutil.which("c++") is None and shutil.which("clang++") is None and shutil.which("g++") is None:
    pytest.skip("no host C++ compiler for the CPU build", allow_module_level=True)

from gradsolve.cuda import _rodas5p_codegen as cg  # noqa: E402
from gradsolve.cuda import cuda_rodas5p as C  # noqa: E402
from gradsolve.solvers import rodas5p_step as R  # noqa: E402

# ---------------------------------------------------------------------------------------------
# problems (written out so the test imports only gradsolve)
# ---------------------------------------------------------------------------------------------


def robertson(t, y, p):
    k1, k2, k3 = p[0], p[1], p[2]
    return jnp.stack([-k1 * y[0] + k3 * y[1] * y[2],
                      k1 * y[0] - k3 * y[1] * y[2] - k2 * y[1] * y[1],
                      k2 * y[1] * y[1]])


def hires(t, y, p):
    """HIRES (Hairer and Wanner II, IV.10)."""
    y1, y2, y3, y4, y5, y6, y7, y8 = (y[i] for i in range(8))
    return jnp.stack([
        -1.71 * y1 + 0.43 * y2 + 8.32 * y3 + 0.0007,
        1.71 * y1 - 8.75 * y2,
        -10.03 * y3 + 0.43 * y4 + 0.035 * y5,
        8.32 * y2 + 1.71 * y3 - 1.12 * y4,
        -1.745 * y5 + 0.43 * y6 + 0.43 * y7,
        -280.0 * y6 * y8 + 0.69 * y4 + 1.71 * y5 - 0.43 * y6 + 0.69 * y7,
        280.0 * y6 * y8 - 1.81 * y7,
        -280.0 * y6 * y8 + 1.81 * y7])


_PK = (0.35e0, 0.266e2, 0.123e5, 0.86e-3, 0.82e-3, 0.15e5, 0.13e-3, 0.24e5, 0.165e5, 0.9e4,
       0.22e-1, 0.12e5, 0.188e1, 0.163e5, 0.48e7, 0.35e-3, 0.175e-1, 0.1e9, 0.444e12, 0.124e4,
       0.21e1, 0.578e1, 0.474e-1, 0.178e4, 0.312e1)


def pollu(t, y, p):
    """POLLU-20 air-pollution chemistry (Verwer 1994; 20 species, 25 reactions)."""
    k = _PK
    y1, y2, y3, y4, y5, y6, y7, y8, y9, y10 = (y[i] for i in range(10))
    y11, y12, y13, y14, y15, y16, y17, y18, y19, y20 = (y[i] for i in range(10, 20))
    r1 = k[0] * y1
    r2 = k[1] * y2 * y4
    r3 = k[2] * y5 * y2
    r4 = k[3] * y7
    r5 = k[4] * y7
    r6 = k[5] * y7 * y6
    r7 = k[6] * y9
    r8 = k[7] * y9 * y6
    r9 = k[8] * y11 * y2
    r10 = k[9] * y11 * y1
    r11 = k[10] * y13
    r12 = k[11] * y10 * y2
    r13 = k[12] * y14
    r14 = k[13] * y1 * y6
    r15 = k[14] * y3
    r16 = k[15] * y4
    r17 = k[16] * y4
    r18 = k[17] * y16
    r19 = k[18] * y16
    r20 = k[19] * y17 * y6
    r21 = k[20] * y19
    r22 = k[21] * y19
    r23 = k[22] * y1 * y4
    r24 = k[23] * y19 * y1
    r25 = k[24] * y20
    return jnp.stack([
        -r1 - r10 - r14 - r23 - r24 + r2 + r3 + r9 + r11 + r12 + r22 + r25,
        -r2 - r3 - r9 - r12 + r1 + r21,
        -r15 + r1 + r17 + r19 + r22,
        -r2 - r16 - r17 - r23 + r15,
        -r3 + r4 + r4 + r6 + r7 + r13 + r20,
        -r6 - r8 - r14 - r20 + r3 + r18 + r18,
        -r4 - r5 - r6 + r13,
        r4 + r5 + r6 + r7,
        -r7 - r8,
        -r12 + r7 + r9,
        -r9 - r10 + r8 + r11,
        r9,
        -r11 + r10,
        -r13 + r12,
        r14,
        -r18 - r19 + r16,
        -r20,
        r20,
        -r21 - r22 - r24 + r23 + r25,
        -r25 + r24])


def parity_nonaut(t, y, p):
    """The nonlinear, non-autonomous, stiff field of tests/test_rodas5p_dense.py."""
    del p
    return jnp.array([-30.0 * (y[0] - y[1] ** 2) + 0.4 * jnp.sin(3.0 * t),
                      y[0] - y[1] - 0.7 * y[1] ** 3 + 0.2 * jnp.cos(t)])


def order_nonaut(t, y, p):
    """The 2D order field of tests/test_rodas5p_dense.py (non-autonomous, nonlinear)."""
    del p
    return jnp.array([0.3 * jnp.sin(2.0 * t) - y[0] - 0.2 * y[0] ** 2 + 0.1 * y[1],
                      -0.5 * y[1] + 0.3 * y[0] ** 2 + 0.2 * jnp.cos(1.5 * t)])


_HIRES_U0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0057])
_POLLU_U0 = np.zeros(20)
_POLLU_U0[[1, 3, 6, 7, 8, 16]] = [0.2, 0.04, 0.1, 0.3, 0.01, 0.007]

#: name: (f, D, P, params row, y0, t0, t1, states-at times, step sizes)
PROBLEMS = {
    "robertson": (robertson, 3, 3, np.array([0.04, 3.0e7, 1.0e4]), np.array([1.0, 0.0, 0.0]),
                  0.0, 1.0e4, (0.0, 1.0, 1.0e3), (1e-5, 1e-2, 10.0)),
    "hires": (hires, 8, 1, np.array([1.0]), _HIRES_U0, 0.0, 321.8122, (0.0, 5.0, 300.0),
              (1e-4, 0.1, 5.0)),
    "pollu": (pollu, 20, 1, np.array([1.0]), _POLLU_U0, 0.0, 60.0, (0.0, 1.0, 30.0),
              (1e-6, 1e-3, 0.5)),
    "parity_nonaut": (parity_nonaut, 2, 1, np.array([1.0]), np.array([0.5, -0.3]), 0.0, 2.0,
                      (0.0, 0.3, 1.0), (1e-3, 0.05, 0.4)),
    "order_nonaut": (order_nonaut, 2, 1, np.array([1.0]), np.array([0.5, -0.3]), 0.0, 2.0,
                     (0.0, 0.4, 1.3), (1e-3, 0.05, 0.4)),
}

_RTOL, _ATOL = 1e-6, 1e-10


def _states(name):
    """Initial state plus states along a tight Radau solution at the listed times."""
    f, D, P, prow, y0, t0, t1, ts, hs = PROBLEMS[name]
    fj = jax.jit(lambda t, y: f(t, y, jnp.asarray(prow)))
    jac = jax.jit(jax.jacfwd(lambda t, y: f(t, y, jnp.asarray(prow)), argnums=1))
    out = []
    for tt in ts:
        if tt == t0:
            out.append((tt, np.asarray(y0, float)))
            continue
        sol = solve_ivp(lambda t, y: np.asarray(fj(t, jnp.asarray(y))), (t0, tt), y0,
                        method="Radau", rtol=1e-10, atol=1e-14,
                        jac=lambda t, y: np.asarray(jac(t, jnp.asarray(y))))
        out.append((tt, sol.y[:, -1].copy()))
    return out


_HANDLES = {}


def _handle(name, controller="gradsolve", **kw):
    key = (name, controller, tuple(sorted(kw.items())))
    if key not in _HANDLES:
        f, D, P = PROBLEMS[name][:3]
        _HANDLES[key] = C.build(f, D, P, controller=controller, **kw)
    return _HANDLES[key]


def _reference(f, t, y, h, prow):
    """y_next, y_err and max_i ||u_i||_inf from the alpha/Gamma reference step."""
    yj, pj = jnp.asarray(y), jnp.asarray(prow)
    sr = R.rodas5p_trial_step(f, t, yj, h, pj)
    k = np.asarray(R._rodas5p_stages(f, t, yj, h, pj))
    u = R.RODAS5P_GAMMA @ k
    return np.asarray(sr.y_next), np.asarray(sr.y_err), float(np.abs(u).max())


def _norm_gradsolve(y, yn, e):
    sc = _ATOL + _RTOL * np.maximum(np.abs(y), np.abs(yn))
    return float(np.sqrt(np.mean((e / sc) ** 2)))


def _norm_gravitax(y, yn, e, k, idx, guard):
    """make_trial_step_cls's norm (transcribed): NaN err -> inf; NaN y1 -> y for the scale."""
    e = np.where(np.isnan(e), np.inf, e)
    y1c = y if np.isnan(yn).any() else yn
    scale = _ATOL + np.maximum(np.abs(y), np.abs(y1c)) * _RTOL
    s = (e / scale)[list(idx)]
    if guard is not None:
        coef, ig2, ir2 = guard
        extra = coef * np.abs(e[ig2] + e[ir2]) / (2.0 * (k * k) * _RTOL)
        s = np.concatenate([s, [extra]])
    return float(np.sqrt(np.mean(s ** 2)))


def _check_step(h, name, t, y, dt, prow, norm_fn):
    """Assert the mixed tolerances for one step; returns the worst ratios, or None when the
    reference step is non-finite (then the kernel must report a failed step)."""
    f = PROBLEMS[name][0]
    yn, er, en, ok = C.step(h, y[None], prow[None], t, dt, rtol=_RTOL, atol=_ATOL)
    yr, err_r, umax = _reference(f, t, y, dt, prow)
    if not (np.isfinite(yr).all() and np.isfinite(err_r).all()):
        assert not ok[0] or not (np.isfinite(yn).all() and np.isfinite(er).all()), \
            f"{name} t={t} h={dt}: reference non-finite but kernel step finite"
        return None
    assert ok[0], f"{name}: LU check failed at t={t}, h={dt}"
    scale_y = max(np.abs(y).max(), np.abs(yr).max())
    dy = np.abs(yn[0] - yr).max()
    de = np.abs(er[0] - err_r).max()
    assert dy <= 1e-12 * scale_y, f"{name} t={t} h={dt}: y_next off by {dy:.2e} (scale {scale_y:.2e})"
    assert de <= 1e-12 * umax, f"{name} t={t} h={dt}: y_err off by {de:.2e} (max|u| {umax:.2e})"
    # exact formula check on the kernel's own vectors
    en_own = norm_fn(y, yn[0], er[0])
    assert abs(en[0] - en_own) <= 1e-13 * abs(en_own), f"{name}: norm formula {en[0]!r} vs {en_own!r}"
    # against the reference: the y_err allowance a_i = 1e-12 max|u|, propagated
    en_r = norm_fn(y, yr, err_r)
    dn = abs(en[0] - en_r)
    allowed = norm_fn(y, yr, np.full_like(err_r, 1e-12 * umax))
    assert dn <= allowed, \
        f"{name} t={t} h={dt}: norm {en[0]!r} vs {en_r!r} (allowed {allowed:.1e})"
    return dy / scale_y, de / umax, dn / allowed


def _run_cases(h, name, prow, norm_fn):
    worst, n_ok, n_nonfinite = np.zeros(3), 0, 0
    for t, y in _states(name):
        for dt in PROBLEMS[name][8]:
            r = _check_step(h, name, t, y, dt, prow, norm_fn)
            if r is None:
                n_nonfinite += 1
            else:
                n_ok += 1
                worst = np.maximum(worst, r)
    assert n_ok >= 6, f"{name}: only {n_ok} finite reference steps"
    return worst, n_ok, n_nonfinite


# ---------------------------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------------------------

def test_template_on_robertson_stub():
    """The template alone (hand-written Robertson pieces, dense LU) against the reference."""
    h = C.build(robertson, 3, 3, pieces=cg.pieces_robertson_stub())
    _run_cases(h, "robertson", PROBLEMS["robertson"][3], _norm_gradsolve)


@pytest.mark.parametrize("name", list(PROBLEMS))
def test_one_step_matches_rodas5p_trial_step(name):
    h = _handle(name)
    worst, n_ok, n_nf = _run_cases(h, name, PROBLEMS[name][3], _norm_gradsolve)
    print(f"\n{name}: NSLOT {h.n_slot}, has_dfdt {h.gen.has_dfdt}; {n_ok} steps "
          f"({n_nf} non-finite in both); worst rel y_next {worst[0]:.1e}, y_err/max|u| "
          f"{worst[1]:.1e}, |d norm| / allowance {worst[2]:.1e}")


@pytest.mark.parametrize("idx,guard", [((0, 2, 5), None), ((0, 1, 2, 3, 4, 5), (0.001, 6, 10)),
                                       ((3, 4), (0.5, 1, 18))])
def test_gravitax_norm_one_step(idx, guard):
    """The gravitax norm (static index subset, psi guard on and off) on POLLU-20; k = p[0]."""
    h = _handle("pollu", controller="gravitax", norm_idx=idx, psi_guard=guard)
    prow = np.array([0.37])     # k; the field ignores p
    _run_cases(h, "pollu", prow,
               lambda y_, yn_, e_: _norm_gravitax(y_, yn_, e_, prow[0], idx, guard))


def test_kernel_step_local_order_is_six():
    """Order refinement of the kernel's own step on the non-autonomous order field: the local
    error of one step from (t0, y0) falls as h^6 (measured rates near 5.9 for the reference)."""
    f = order_nonaut
    h = _handle("order_nonaut")
    t0, y0 = 0.4, np.array([0.5, -0.3])
    fj = jax.jit(lambda t, y: f(t, y, None))
    errs = []
    for j in range(7):
        dt = 0.4 / 2 ** j
        yn = C.step(h, y0[None], np.ones((1, 1)), t0, dt, rtol=_RTOL, atol=_ATOL)[0][0]
        ref = solve_ivp(lambda t, y: np.asarray(fj(t, jnp.asarray(y))), (t0, t0 + dt), y0,
                        method="DOP853", rtol=1e-13, atol=1e-15).y[:, -1]
        errs.append(float(np.linalg.norm(yn - ref)))
    rates = [np.log(errs[i] / errs[i + 1]) / np.log(2.0) for i in range(len(errs) - 1)
             if errs[i + 1] > 1e-13]
    assert len(rates) >= 3, errs
    assert 5.4 <= rates[-1] <= 6.6, f"local rates {rates} (errs {errs})"


def _zero_pivot_case():
    """f = A y with A = [[a, 1], [1, a]]: M = I/(h gamma) - A has both diagonal entries exactly
    zero when 1/(h gamma) == a (bitwise, as the kernel computes it), so the first pivot is zero
    in every symmetric ordering. h = 1 and a = fl(1/gamma) make that exact."""
    h = 1.0
    a = 1.0 / (h * R.RODAS5P_GAMMA_DIAG)

    def f(t, y, p):
        return jnp.stack([a * y[0] + y[1], y[0] + a * y[1]]) * p[0]
    return f, a, h


@pytest.mark.parametrize("controller", ["gradsolve", "gravitax"])
def test_zero_pivot_is_a_failed_step_and_the_solve_recovers(controller):
    f, a, hz = _zero_pivot_case()
    h = C.build(f, 2, 1, controller=controller)
    y0 = np.array([1.0, -0.5])
    yn, er, en, ok = C.step(h, y0[None], np.array([[1.0]]), 0.0, hz, rtol=_RTOL, atol=_ATOL)
    assert not ok[0] and np.isnan(yn).all() and np.isnan(er).all()
    if controller == "gravitax":
        assert en[0] == np.inf
    # Whole solve whose FIRST attempt is the zero-pivot step: it must be rejected, then recover.
    t1 = 2.0                      # > hz, so the first attempted step is exactly hz
    r = C.solve(h, y0[None], np.array([[1.0]]), rtol=1e-8, atol=1e-12, t0=0.0, t1=t1, dt0=hz)
    assert r.status[0] == 0 and r.rejected_steps[0] >= 1
    lam = np.array([a + 1.0, a - 1.0])
    V = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    exact = V @ (np.exp(lam * t1) * (V.T @ y0))
    assert np.abs(r.y_final[0] - exact).max() <= 1e-5 * np.abs(exact).max()


def test_scaled_small_pivot_is_a_failed_step():
    """Scaled pivot test: a pivot that is finite and nonzero but below 1e-12 x its row scale fails the step.
    f = A y with A = [[a, 1], [1, a]] and a = fl(1/gamma)(1 - 1e-14): at h = 1 the diagonal of M
    is about 5e-14 against off-diagonals of 1. The default build rejects it; the build with
    only the finite-and-nonzero pivot test (and no residual test) accepts it."""
    a = (1.0 / R.RODAS5P_GAMMA_DIAG) * (1.0 - 1e-14)

    def f(t, y, p):
        return jnp.stack([a * y[0] + y[1], y[0] + a * y[1]]) * p[0]
    y0, p = np.array([[1.0, -0.5]]), np.array([[1.0]])
    piv = 1.0 / (1.0 * R.RODAS5P_GAMMA_DIAG) - a
    assert 0.0 < piv < 1e-12
    hd = C.build(f, 2, 1)
    hf = C.build(f, 2, 1, pivot_check="finite", residual_check="off")
    assert not C.step(hd, y0, p, 0.0, 1.0, rtol=_RTOL, atol=_ATOL)[3][0]
    assert C.step(hf, y0, p, 0.0, 1.0, rtol=_RTOL, atol=_ATOL)[3][0]
