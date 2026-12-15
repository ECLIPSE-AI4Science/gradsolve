"""Routing row for cuda_rodas5p (CPU, pure): stiff, forward, dim <= 8, requested rtol <= 1e-5, on a GPU.
Measured on the H200 (HIRES n 256 and 4096, Robertson n 256 and 4096): the fastest fused arm at matched error there."""
import numpy as np
import pytest

import gradsolve
from gradsolve import dispatch as D
from gradsolve.dispatch import choose_engine


class _Robertson:
    """Robertson's stiff chemistry (D = 3, P = 3), defined here: library tests import only gradsolve."""
    name, dim, t0, t1, is_stiff = "unit_router_robertson", 3, 0.0, 10.0, True

    @staticmethod
    def f_jax(t, y, p):
        import jax.numpy as jnp
        k1, k2, k3 = p[0], p[1], p[2]
        return jnp.stack([-k1 * y[0] + k3 * y[1] * y[2], k1 * y[0] - k2 * y[1] ** 2 - k3 * y[1] * y[2], k2 * y[1] ** 2])


def _batch(n):
    return np.tile([1.0, 0.0, 0.0], (n, 1)), np.tile([0.04, 3e7, 1e4], (n, 1))


def test_row_routes_cuda_rodas5p():
    for dim in (2, 3, 8):
        for rtol in (1e-5, 1e-7, 1e-10):
            assert choose_engine(dim, True, False, rtol=rtol, gpu=True) == "cuda_rodas5p"


@pytest.mark.parametrize("kw", [
    dict(dim=3, need_grad=False, rtol=1e-4, gpu=True),      # loose tolerance: Rosenbrock23 lanes win there
    dict(dim=9, need_grad=False, rtol=1e-6, gpu=True),      # above the measured dimension
    dict(dim=3, need_grad=True, rtol=1e-6, gpu=True),       # gradients: no reverse mode in this lane
    dict(dim=3, need_grad=False, rtol=1e-6, gpu=False),     # CPU: not measured faster
    dict(dim=3, need_grad=False, rtol=None, gpu=True),      # rtol not given: the row is skipped
])
def test_outside_the_row_nothing_changes(kw):
    dim, need_grad, rtol, gpu = kw["dim"], kw["need_grad"], kw["rtol"], kw["gpu"]
    before = choose_engine(dim, True, need_grad, rtol=rtol, gpu=gpu, cuda_rodas5p_enabled=False)
    assert choose_engine(dim, True, need_grad, rtol=rtol, gpu=gpu) == before
    assert before != "cuda_rodas5p"


def test_flag_off_restores_the_previous_route():
    assert choose_engine(3, True, False, rtol=1e-6, gpu=True, cuda_rodas5p_enabled=False) == \
        choose_engine(3, True, False)


def test_nonstiff_untouched():
    for gpu in (False, True):
        assert choose_engine(3, False, False, rtol=1e-8, gpu=gpu) == choose_engine(3, False, False)


def test_defaults_documented():
    assert D.CUDA_RODAS5P_ENABLED is True and D.CUDA_RODAS5P_NVAR_CEILING == 8 and D.CUDA_RODAS5P_RTOL_MAX == 1e-5


def _stub_registry(monkeypatch):
    import dataclasses

    from gradsolve import api
    from gradsolve.base import SolveResult

    ran = []
    for k in list(api.ENGINE_REGISTRY):
        def stub(problem, y0, params, *, rtol, atol, device, _k=k):
            ran.append(_k)
            n = np.asarray(y0).shape[0]
            return SolveResult(y_final=np.zeros_like(np.asarray(y0, float)), accepted_steps=np.zeros(n, np.int64),
                               rejected_steps=np.zeros(n, np.int64), solver=_k)
        monkeypatch.setitem(api.ENGINE_REGISTRY, k, dataclasses.replace(api.ENGINE_REGISTRY[k], solve=stub))
    return ran


@pytest.mark.parametrize("nvcc", [False, True])
def test_api_takes_the_row_only_when_nvcc_and_translation(monkeypatch, nvcc):
    from gradsolve.cuda import cuda_rodas5p as cr

    monkeypatch.setattr(cr, "_CUDA_AVAILABLE", nvcc)
    ran = _stub_registry(monkeypatch)
    prob = _Robertson()
    y0, p = _batch(4)
    gradsolve.solve(prob, y0, p, rtol=1e-6, atol=1e-9, device="cuda", fused=False)
    assert (ran[-1] == "cuda_rodas5p") is nvcc
    ran.clear()
    gradsolve.solve(prob, y0, p, rtol=1e-6, atol=1e-9, device="cpu", fused=False)
    assert ran[-1] != "cuda_rodas5p"


def test_translatable():
    from gradsolve.cuda import cuda_rodas5p as cr

    assert cr.translatable(_Robertson(), _batch(2)[1])

    class Bad:
        dim, is_stiff = 2, True

        @staticmethod
        def f_jax(t, y, p):
            import jax.numpy as jnp
            return jnp.linalg.solve(jnp.eye(2) * p[0], y)

    assert not cr.translatable(Bad, np.ones((2, 1)))
