"""The fused kernels treat a non-finite trial step as a rejection that shrinks the step by FAC_MIN.

The field relaxes fast to y* = 0.1 and has a term exp(800 (y^2 - 1)) that is negligible inside |y| <= 0.9 and overflows to inf
when a too-large explicit trial step overshoots. The true solution stays inside the band, so a shrunk step recovers. Before the
rule, a NaN error estimate reached the controller as max(NaN, floor) == floor and the step GREW: every trajectory ended on
max_steps with no accepted step.

- Warp Tsit5 and Vern7 kernels (warp_ode._launch, and the public solve on warp_ode);
- the CUDA Tsit5 and Rosenbrock23 templates, through their CPU FFI build (host C++ compiler, no nvcc), with this field
  substituted for the registered one. The Rosenbrock23 build gets a zero Jacobian (W = I), so a large trial step overshoots
  as an explicit one does.
"""
from __future__ import annotations

import ctypes
import shutil

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

import gradsolve  # noqa: E402

K = 1.0e4


def _f(t, y, p):
    del t, p
    return -K * (y - 0.1) + jnp.exp(800.0 * (y * y - 1.0))


class _P:
    name = "unit_fused_nonfinite"
    dim = 1
    t0 = 0.0
    t1 = 1.0
    is_stiff = False

    def f_jax(self, t, y, p):
        return _f(t, y, p)


@pytest.fixture(scope="module")
def registered():
    pytest.importorskip("warp")
    try:
        gradsolve.register_jax_field(_P.name, _f, 1, 1, stiff=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"field registration unavailable here: {exc}")
    return _P()


@pytest.mark.parametrize("tableau", ["tsit5", "vern7"])
@pytest.mark.parametrize("n", [1, 40])
def test_warp_kernels_recover(registered, tableau, n):
    from gradsolve.warp import warp_ode
    y0 = np.linspace(0.12, 0.9, n)[:, None]
    out = warp_ode._launch(y0, np.zeros((n, 1)), t0=0.0, t1=1.0, rtol=1e-6, atol=1e-9, dt0=0.01,
                           max_steps=20000, record=0, device="cpu", precision="float64",
                           field_key=registered.name, dim=1, tableau=tableau)
    yf, n_acc, n_rej, status = (np.asarray(a) for a in out[:4])
    assert np.all(status == 0)
    assert np.all(n_rej >= 1) and np.all(n_acc > 0)
    np.testing.assert_allclose(yf[:, 0], 0.1, atol=1e-6)


def test_public_solve_on_warp_ode_recovers(registered):
    n = 40
    y0 = np.linspace(0.12, 0.9, n)[:, None]
    res = gradsolve.solve(registered, y0, np.zeros((n, 1)), engine="warp_ode", rtol=1e-6, atol=1e-9)
    assert res.route.actual == "warp_ode"
    np.testing.assert_allclose(np.asarray(res.y_final)[:, 0], 0.1, atol=1e-6)


# --- CUDA templates through the CPU FFI build -------------------------------------------------------------------------

_HAS_CXX = any(shutil.which(c) for c in ("c++", "clang++", "g++"))

_T5_FIELD = """HD inline void field(real t, const real* s, real rho, real* dy) {
  (void)t; (void)rho;
  dy[0] = (real)(-1.0e4) * (s[0] - (real)0.1) + exp((real)800.0 * (s[0] * s[0] - (real)1.0));
}
"""
_RB_FIELD = """HD inline void field(real t, const real* s, const real* p, real* dy) {
  (void)t; (void)p;
  dy[0] = (real)(-1.0e4) * (s[0] - (real)0.1) + exp((real)800.0 * (s[0] * s[0] - (real)1.0));
}
"""
_RB_JAC = """HD inline void jac(real t, const real* s, const real* p, real* J) {
  (void)t; (void)s; (void)p;
  J[0] = (real)0;
}
"""


def tsit5_source(template_text):
    from gradsolve.cuda import _codegen as CG
    src = template_text.replace("@SCALAR@", CG._PRECISION["float64"])
    src = src.replace("@FFI_DTYPE@", CG._FFI_DTYPE["float64"])
    src = src.replace("@TABLEAU@", CG._tableau_defines())
    src = src.replace("@FIELD@", _T5_FIELD)
    return src.replace("@D@", "1")


def rosenbrock_source(template_text):
    from gradsolve.cuda import _codegen as CG
    src = template_text.replace("@SCALAR@", CG._PRECISION["float64"])
    src = src.replace("@FFI_DTYPE@", CG._FFI_DTYPE["float64"])
    src = src.replace("@TABLEAU@", CG._rosenbrock_tableau_defines())
    src = src.replace("@FIELD@", _RB_FIELD).replace("@JAC@", _RB_JAC)
    return src.replace("@D@", "1").replace("@P@", "0")


_TARGETS = {}


def run_cpu_ffi(src, symbol, tag, y0, with_params):
    """Compile src as the CPU FFI target, register it under a name unique to its source, and run it."""
    from gradsolve.cuda import _build
    so = _build._compile_cpu(src, tag)
    target = f"unit_nonfinite_{tag}_{abs(hash(src)) % 10**12}"
    if target not in _TARGETS:
        lib = ctypes.cdll.LoadLibrary(so)
        jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(getattr(lib, symbol)), platform="cpu",
                                    api_version=1)
        _TARGETS[target] = lib
    n = y0.shape[0]
    cpu = jax.devices("cpu")[0]
    out = (jax.ShapeDtypeStruct((1, n), jnp.float64), jax.ShapeDtypeStruct((n,), jnp.int32))
    second = np.zeros((1, n)) if with_params else np.zeros(n)
    yf, steps = jax.ffi.ffi_call(target, out, vmap_method="sequential")(
        jax.device_put(np.ascontiguousarray(y0.T), cpu), jax.device_put(second, cpu),
        t1=np.float64(1.0), rtol=np.float64(1e-6), atol=np.float64(1e-9), max_steps=np.int64(200000))
    return np.asarray(yf).T, np.asarray(steps)


@pytest.mark.skipif(not _HAS_CXX, reason="no host C++ compiler for the CPU FFI build")
def test_cuda_tsit5_template_recovers():
    from gradsolve.cuda import _codegen as CG
    y0 = np.linspace(0.12, 0.9, 8)[:, None]
    yf, steps = run_cpu_ffi(tsit5_source(CG._TEMPLATE.read_text()), "Tsit5Fwd", "t5ovf", y0, False)
    assert np.all(steps > 0)
    np.testing.assert_allclose(yf[:, 0], 0.1, atol=1e-6)


@pytest.mark.skipif(not _HAS_CXX, reason="no host C++ compiler for the CPU FFI build")
def test_cuda_rosenbrock23_template_recovers():
    from gradsolve.cuda import _codegen as CG
    y0 = np.linspace(0.12, 0.9, 8)[:, None]
    yf, steps = run_cpu_ffi(rosenbrock_source(CG._ROSEN_TEMPLATE.read_text()), "Rosenbrock23Fwd", "rbovf", y0, True)
    assert np.all(steps > 0) and np.all(np.isfinite(yf))
    np.testing.assert_allclose(yf[:, 0], 0.1, atol=1e-4)
