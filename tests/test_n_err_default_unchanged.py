"""``n_err`` (error norm on the first n_err components) leaves the default build untouched.

With ``n_err`` None the explicit kernel factories generate the same kernel source, hence the
same module hash, as without the argument, and ``_launch`` returns bitwise-identical outputs.
With ``n_err`` smaller than D the step-size controller sees only the leading components.
CPU only.
"""
from __future__ import annotations

import numpy as np
import pytest

wp = pytest.importorskip("warp")
jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

import gradsolve  # noqa: E402
from gradsolve.warp import _warp_kernel, warp_ode  # noqa: E402

jax.config.update("jax_enable_x64", True)

KW = dict(t0=0.0, t1=2.0, rtol=1e-8, atol=1e-10, dt0=0.01, max_steps=8192, record=0,
          device="cpu", precision="float64")


def _module_hash(kernel):
    return kernel.module.hash_module()


@pytest.mark.parametrize("tableau", ["tsit5", "vern7"])
def test_default_kernel_source_independent_of_n_err_argument(tableau):
    k_plain = _warp_kernel._make_kernel("lorenz", 3, "float64", None, tableau)[0]
    k_none = _warp_kernel._make_kernel("lorenz", 3, "float64", None, tableau, None)[0]
    k_full = _warp_kernel._make_kernel("lorenz", 3, "float64", None, tableau, 3)[0]
    k_part = _warp_kernel._make_kernel("lorenz", 3, "float64", None, tableau, 1)[0]
    assert k_plain.key == k_none.key == k_full.key
    assert k_plain.adj.source == k_none.adj.source == k_full.adj.source
    assert _module_hash(k_plain) == _module_hash(k_none) == _module_hash(k_full)
    # a restricted error norm is a different kernel: same source text, own closure constant
    assert k_part is not k_plain


@pytest.mark.parametrize("tableau", ["tsit5", "vern7"])
def test_launch_outputs_bitwise_equal_with_n_err_none(tableau):
    rng = np.random.default_rng(3)
    y0 = rng.normal(size=(5, 3)) * 5.0
    rho = 28.0 + rng.normal(size=5)
    base = warp_ode._launch(y0, rho, field_key="lorenz", dim=3, tableau=tableau, **KW)
    none = warp_ode._launch(y0, rho, field_key="lorenz", dim=3, tableau=tableau, n_err=None,
                            **KW)
    full = warp_ode._launch(y0, rho, field_key="lorenz", dim=3, tableau=tableau, n_err=3,
                            **KW)
    for other in (none, full):
        for a, b in zip(base[:4], other[:4]):
            assert np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("tableau", ["tsit5", "vern7"])
def test_n_err_restricts_the_controller_to_leading_components(tableau):
    """Decoupled pair: component 0 is smooth, component 1 oscillates fast. With n_err = 1 the
    mesh and the first component equal the one-dimensional solve's, bitwise; with the full
    norm the fast component forces more steps."""
    def f2(t, y, p):
        return jnp.stack([-p[0] * y[0], -50.0 * y[1] + p[1] * jnp.cos(40.0 * t)])

    def f1(t, y, p):
        return jnp.stack([-p[0] * y[0]])

    gradsolve.register_jax_field("unit_nerr_pair", f2, dim=2, n_params=2, stiff=False)
    gradsolve.register_jax_field("unit_nerr_single", f1, dim=1, n_params=2, stiff=False)
    rng = np.random.default_rng(4)
    n = 4
    y0 = rng.normal(size=(n, 2))
    p = np.stack([1.0 + rng.random(n), 3.0 + rng.random(n)], axis=1)
    pair_r = warp_ode._launch(y0, p, field_key="unit_nerr_pair", dim=2, tableau=tableau,
                              n_err=1, **KW)
    pair_f = warp_ode._launch(y0, p, field_key="unit_nerr_pair", dim=2, tableau=tableau, **KW)
    single = warp_ode._launch(y0[:, :1], p, field_key="unit_nerr_single", dim=1,
                              tableau=tableau, **KW)
    assert np.array_equal(pair_r[1], single[1])            # accepted steps
    assert np.array_equal(pair_r[2], single[2])            # rejected steps
    assert np.array_equal(pair_r[0][:, 0], single[0][:, 0])
    assert np.all(pair_f[1] > pair_r[1])                   # full norm needs more steps

