"""The threaded CPU host loop (``cpu_threads=True``) with the forward-sensitivity build (``tangents=NT``).

Threaded, each (trajectory, direction) is one work item, direction fastest (the CUDA kernel's
thread order); direction 0 writes the primal outputs. Every output (primal, tangents, tangent
status, sources and their tangents, the recorded mesh) equals the serial tangent build's
bitwise, for 1, 2, 3 and 8 threads: plain, and with saves and a live mask in record and replay
mode. The GS_NT = 0 threaded source is pinned in test_cuda_rodas5p_token_identity.py.

CPU only; imports only gradsolve (+ numpy, pytest) and the sibling test modules.
"""
from __future__ import annotations

import numpy as np
import pytest

import gradsolve  # noqa: F401  (float64)
from gradsolve.cuda import cuda_rodas5p as cr
from tests._rodas5p_helpers import _CXX, _ROBER_K, NT, _robertson, _robertson_case

pytestmark = pytest.mark.skipif(_CXX is None, reason="no host C++ compiler on PATH")
THREADS = [1, 2, 3, 8]


def _equal(a, b):
    if isinstance(a, dict):                  # the record: the mesh rows past nrec are not written
        assert sorted(a) == sorted(b)
        nrec = np.asarray(a["nrec"])
        np.testing.assert_array_equal(nrec, np.asarray(b["nrec"]), err_msg="nrec")
        for k in a:
            x, y = np.asarray(a[k]), np.asarray(b[k])
            if k in ("rt", "rh", "rtn"):
                rows = np.arange(x.shape[0])[:, None] < nrec[None, :]
                x, y = np.where(rows, x, 0.0), np.where(rows, y, 0.0)
            np.testing.assert_array_equal(x, y, err_msg=k)
        return
    assert len(a) == len(b)
    for i, (x, y) in enumerate(zip(a, b)):
        if isinstance(x, dict):
            _equal(x, y)
        else:
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y), err_msg=f"output {i}")


@pytest.mark.parametrize("k", THREADS)
def test_threaded_tangent_is_bitwise_serial(k, monkeypatch):
    rng = np.random.default_rng(51)
    n = 37
    y0 = np.tile([1.0, 0.0, 0.0], (n, 1))
    p = np.tile(_ROBER_K, (n, 1)) * (1.0 + 0.3 * rng.uniform(size=(n, 3)))
    common = dict(t0=0.0, t1=rng.uniform(1.0, 40.0, n), rtol=1e-6, atol=1e-10,
                  dy0=rng.normal(size=(NT, n, 3)) * 1e-3, dparams=rng.normal(size=(NT, n, 3)) * p[None])
    hs = cr.build(_robertson, 3, 3, device="cpu", tangents=NT)
    ht = cr.build(_robertson, 3, 3, device="cpu", tangents=NT, cpu_threads=True)
    assert ht.source != hs.source and ht.source.count("gs_run_host(n * GS_NT, gs_one);") == 1
    ref = cr.run(hs, cr.prepare_device(hs, y0, p, **common))
    monkeypatch.setenv("GRADSOLVE_CPU_THREADS", str(k))
    for order in ("k", "cosmo"):
        _equal(cr.run(ht, cr.prepare_device(ht, y0, p, order=order, **common)), ref)


@pytest.fixture(scope="module")
def case():
    return _robertson_case(sources=True, live=True)


@pytest.mark.parametrize("k", THREADS)
def test_threaded_record_replay_saves_bitwise_serial(k, case, monkeypatch):
    c = case
    hrec = cr.build(c.f, c.D, c.P, c.L, record=True, cpu_threads=True, **c.kw)
    hrep = cr.build(c.f, c.D, c.P, c.L, replay=True, cpu_threads=True, **c.kw)
    ref_rec = c.run(c.hrec, c.dir, max_rec=4000)
    ref_rep = c.replay(c.dir)
    monkeypatch.setenv("GRADSOLVE_CPU_THREADS", str(k))
    _equal(c.run(hrec, c.dir, max_rec=4000), ref_rec)
    _equal(c.replay(c.dir, h=hrep), ref_rep)
