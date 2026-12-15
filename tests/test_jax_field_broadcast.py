"""Broadcasting in the fused-field translator (gradsolve.warp.jax_field).

Binary operations whose operands differ in shape (equal element counts included, for
example (n, 1) with (1, n)) broadcast by the NumPy rules, in the translated field and in
the translated Jacobian. Every case is checked against JAX at relative 1e-12.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401  (enables float64 on import)

wp = pytest.importorskip("warp")

from gradsolve.warp.jax_field import (  # noqa: E402
    UnsupportedRHS,
    jaxpr_to_warp_field,
    jaxpr_to_warp_jacobian,
)

D = 7  # state size: one output component per operation below

_OPS = (
    jnp.add,
    jnp.subtract,
    jnp.multiply,
    jnp.divide,
    jnp.maximum,
    jnp.minimum,
    lambda a, b: jnp.power(jnp.abs(a) + 1.0, 0.3 * b),
)

_PAIRS = [
    ((3, 1), (1, 3)),
    ((1, 3), (3, 1)),
    ((3,), (1, 3)),
    ((1, 3), (3,)),
    ((2, 3), (3,)),
    ((3,), (2, 3)),
    ((4, 1), (2, 1, 3)),
    ((2, 1, 3), (4, 1)),
    ((), (2, 3)),
    ((2, 3), ()),
    ((1,), (3,)),
    ((5, 1), (1, 5)),
    ((2, 3), (2, 3)),
    ((1, 1), (3,)),
]


def _random_pairs(seed=7, count=6):
    """Random broadcast-compatible shape pairs (rank 1 to 3, size-1 axes at random)."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        rank = int(rng.integers(1, 4))
        full = tuple(int(v) for v in rng.integers(2, 5, size=rank))
        sa = tuple(s if rng.random() < 0.6 else 1 for s in full)
        sb = tuple(s if rng.random() < 0.6 else 1 for s in full)
        sb = sb[int(rng.integers(0, 2)):] or (1,)
        out.append((sa, sb))
    return out


_PAIRS += _random_pairs()


def _operand(y, shape, scale):
    """An array of the given shape built from the state components (stack and reshape)."""
    size = int(np.prod(shape, dtype=int))
    comps = [y[k % D] * (scale + 0.05 * k) for k in range(size)]
    return jnp.stack(comps).reshape(shape)


def _weighted_sum(r):
    """Reduce an array to one scalar with distinct weights, slicing and adding only."""
    flat = r.reshape(-1)
    total = flat[0]
    for k in range(1, flat.shape[0]):
        total = total + (1.0 + 0.37 * k) * flat[k]
    return total


# max, min and power differentiate through select_n, which the translator does not
# support, so the Jacobian is checked on the other operations.
_SMOOTH_OPS = _OPS[:4] + (lambda a, b: jnp.tanh(a) * jnp.exp(0.1 * b),)


_KEEP = []  # the translator caches by function identity: keep every f alive


def _make_f(sa, sb, ops=_OPS):
    def f(t, y, p):
        a = _operand(y, sa, 1.0)
        b = _operand(jnp.concatenate([y[3:], y[:3]]), sb, 0.8)
        return jnp.stack([_weighted_sum(ops[k % len(ops)](a, b)) for k in range(D)])
    _KEEP.append(f)
    return f


def _probe_field(field, vecD, vecP, y, p):
    @wp.kernel
    def probe(tb: wp.array(dtype=wp.float64), yb: wp.array(dtype=vecD),
              pb: wp.array(dtype=vecP), out: wp.array(dtype=vecD)):
        j = wp.tid()
        out[j] = field(tb[j], yb[j], pb[j])

    n = y.shape[0]
    out = wp.zeros(n, dtype=vecD, device="cpu")
    wp.launch(probe, dim=n,
              inputs=[wp.zeros(n, dtype=wp.float64, device="cpu"),
                      wp.array(y, dtype=vecD, device="cpu"),
                      wp.array(p, dtype=vecP, device="cpu"), out], device="cpu")
    return out.numpy()


def _probe_jac(jac, vecD, matDD, vecP, y, p):
    @wp.kernel
    def probe(tb: wp.array(dtype=wp.float64), yb: wp.array(dtype=vecD),
              pb: wp.array(dtype=vecP), out: wp.array(dtype=matDD)):
        j = wp.tid()
        out[j] = jac(tb[j], yb[j], pb[j])

    n = y.shape[0]
    out = wp.zeros(n, dtype=matDD, device="cpu")
    wp.launch(probe, dim=n,
              inputs=[wp.zeros(n, dtype=wp.float64, device="cpu"),
                      wp.array(y, dtype=vecD, device="cpu"),
                      wp.array(p, dtype=vecP, device="cpu"), out], device="cpu")
    return out.numpy()


def _assert_close(got, want):
    scale = np.maximum(np.abs(want), 1.0)
    rel = np.max(np.abs(got - want) / scale)
    assert rel <= 1e-12, f"relative difference {rel:.3e}"


@pytest.mark.parametrize("sa,sb", _PAIRS, ids=lambda s: "x".join(map(str, s)) or "scalar")
def test_broadcast_field_and_jacobian_match_jax(sa, sb):
    f = _make_f(sa, sb)
    rng = np.random.default_rng(1)
    y = rng.uniform(0.5, 1.5, size=(16, D))
    p = np.zeros((16, 1))

    field, vecD, vecP = jaxpr_to_warp_field(f, D, 1, wp_scalar=wp.float64)
    want = np.stack([np.asarray(f(0.0, jnp.asarray(r), jnp.zeros(1))) for r in y])
    _assert_close(_probe_field(field, vecD, vecP, y, p), want)

    fs = _make_f(sa, sb, _SMOOTH_OPS)
    jac, vecD, matDD, vecP = jaxpr_to_warp_jacobian(fs, D, 1, wp_scalar=wp.float64)
    jf = jax.jacfwd(fs, argnums=1)
    want = np.stack([np.asarray(jf(0.0, jnp.asarray(r), jnp.zeros(1))) for r in y])
    _assert_close(_probe_jac(jac, vecD, matDD, vecP, y, p), want)


def test_incompatible_shapes_raise():
    from gradsolve.warp.jax_field import _Emitter
    e = _Emitter("wp.float64")
    with pytest.raises(UnsupportedRHS):
        e._broadcast_pair(((3,), ["a", "b", "c"]), ((2,), ["d", "e"]))


def _relax_f(t, y, p):
    # relaxation of every component towards the first one, written as an outer difference
    return -p[0] * (y[:, None] - y[None, :])[:, 0]


def test_outer_difference_field_matches_jax():
    rng = np.random.default_rng(2)
    y = rng.uniform(-2.0, 2.0, size=(32, 3))
    p = rng.uniform(0.5, 2.0, size=(32, 1))
    field, vecD, vecP = jaxpr_to_warp_field(_relax_f, 3, 1, wp_scalar=wp.float64)
    want = np.stack([np.asarray(_relax_f(0.0, jnp.asarray(a), jnp.asarray(b)))
                     for a, b in zip(y, p)])
    _assert_close(_probe_field(field, vecD, vecP, y, p), want)


def test_outer_difference_solve_matches_exact():
    class Relax:
        name = "relax_to_first_bc"
        dim = 3
        t0, t1 = 0.0, 1.0
        is_stiff = False

        def f_jax(self, t, y, p):
            return _relax_f(t, y, p)

    y0 = np.array([[1.0, 2.0, 4.0]])
    params = np.array([[1.0]])
    exact = y0[0, 0] + (y0 - y0[0, 0]) * np.exp(-1.0)
    gradsolve.register_jax_field("relax_to_first_bc", _relax_f, 3, 1)
    res = gradsolve.solve(Relax(), y0, params, rtol=1e-8, atol=1e-10,
                          device="cpu", engine="warp_ode")
    np.testing.assert_allclose(np.asarray(res.y_final), exact, rtol=1e-5)


@pytest.mark.parametrize("f", [
    lambda t, y, p: -(1.0 + y[2] ** 2) * y,
    lambda t, y, p: -jnp.exp(-y[0]) * y,
    lambda t, y, p: -y / (1.0 + y[2]),
], ids=["scalar_times_vector", "exp_times_vector", "vector_over_scalar"])
def test_scalar_function_times_vector_jacobian_matches_jacfwd(f):
    _KEEP.append(f)
    rng = np.random.default_rng(3)
    y = rng.uniform(0.2, 2.0, size=(64, 3))
    p = np.zeros((64, 1))
    field, vecD, vecP = jaxpr_to_warp_field(f, 3, 1, wp_scalar=wp.float64)
    want = np.stack([np.asarray(f(0.0, jnp.asarray(r), jnp.zeros(1))) for r in y])
    _assert_close(_probe_field(field, vecD, vecP, y, p), want)
    jac, vecD, matDD, vecP = jaxpr_to_warp_jacobian(f, 3, 1, wp_scalar=wp.float64)
    jf = jax.jacfwd(f, argnums=1)
    want = np.stack([np.asarray(jf(0.0, jnp.asarray(r), jnp.zeros(1))) for r in y])
    _assert_close(_probe_jac(jac, vecD, matDD, vecP, y, p), want)
