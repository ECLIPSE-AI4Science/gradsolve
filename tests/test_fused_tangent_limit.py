"""The fused_tangent closures refuse, at construction and with a plain ValueError, an augmented system above the GPU
register-vector limit (Vern7: D*(1+P) <= 48), instead of failing inside the host callback (CPU)."""
import numpy as np
import pytest

import gradsolve

jax = pytest.importorskip("jax")
pytest.importorskip("warp")


def _Lin(P=16):
    """A 3-state linear field that reads all P parameters (no reductions: the fused translator takes scalars)."""
    class Lin:
        name, dim, t0, t1, is_stiff = f"unit_tanlimit_lin_{P}", 3, 0.0, 1.0, False

        @staticmethod
        def f_jax(t, y, p):
            s = p[0]
            for k in range(1, P):
                s = s + 0.0 * p[k]
            return -s * y

    try:
        gradsolve.register_jax_field(Lin.name, Lin.f_jax, 3, P, stiff=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"field registration unavailable here: {exc}")
    return Lin()


@pytest.mark.parametrize("P,ok", [(15, True), (16, False)])
def test_fused_tangent_limit_is_explicit(P, ok):
    y0, p = np.ones((4, 3)), np.ones((4, P))
    if ok:
        c = gradsolve.grad_closure(_Lin(P), y0, p, engine="fused_tangent", device="cuda")   # 3 * 16 = 48: allowed
        assert c.route.actual == "fused_tangent"
    else:
        with pytest.raises(ValueError, match=r"register-vector limit: D\*\(1\+P\) = 51 exceeds 48"):
            gradsolve.grad_closure(_Lin(P), y0, p, engine="fused_tangent", device="cuda")


def test_limit_does_not_apply_on_cpu():
    c = gradsolve.grad_closure(_Lin(), np.ones((4, 3)), np.ones((4, 16)), engine="fused_tangent", device="cpu")
    assert c.route.actual == "fused_tangent"


def test_split_lane_is_the_hint_and_passes():
    c = gradsolve.grad_closure(_Lin(), np.ones((4, 3)), np.ones((4, 16)), engine="fused_tangent_split", device="cuda")
    assert c.route.actual == "fused_tangent_split"
