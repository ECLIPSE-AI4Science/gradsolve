"""start_restart (opt-in start-up restart of the gradsolve controller's drive).

1. Default off: the generated source of every build without the keyword is exactly the source of the tree before the
   keyword existed (SHA-256 table below, one entry per build family: gradsolve and gravitax controllers, tangents, saves,
   warp layout, record / replay / trace and others).
2. On: the combinations it does not support raise ValueError; trajectories whose start attempt is finite are bitwise
   unchanged; a Robertson trajectory whose first attempts are not finite now finishes (it ended with status 2 before).
3. The convenience route (solve with a Problem) asks for it where it is supported.
"""
import hashlib

import jax.numpy as jnp
import numpy as np
import pytest

import gradsolve  # noqa: F401
from gradsolve.cuda import cuda_rodas5p as C


def _rober(t, y, p):
    return jnp.stack([-p[0] * y[0] + p[2] * y[1] * y[2],
                      p[0] * y[0] - p[2] * y[1] * y[2] - p[1] * y[1] * y[1],
                      p[1] * y[1] * y[1]])


CASES = {
    'default':dict(),
    'gravitax':dict(controller='gravitax'),
    'gravitax_norm_psi':dict(controller='gravitax',norm_idx=[0,1],psi_guard=(0.001,0,1)),
    'gravitax_ctrl':dict(controller='gravitax',ctrl='gravitax-cl'),
    'tan1':dict(tangents=1),'tan3':dict(tangents=3),
    'tan1_gravitax':dict(tangents=1,controller='gravitax'),
    'saves_copy':dict(sources='copy'),
    'saves_copy_noprune':dict(sources='copy',dense_prune=False),
    'saves_copy_prune':dict(sources='copy',dense_prune=True),
    'saves_live':dict(sources='copy',live=True),
    'saves_gravitax':dict(sources='copy',controller='gravitax'),
    'tan2_saves':dict(tangents=2,sources='copy',live=True),
    'record':dict(tangents=1,record=True),
    'record_saves':dict(tangents=1,record=True,sources='copy',live=True),
    'replay':dict(tangents=1,replay=True),
    'trace':dict(trace=True,controller='gravitax',tangents=1,sources='copy',live=True),
    'warp_code':dict(layout='warp',warp_field='code'),
    'warp_code_saves_prune':dict(layout='warp',warp_field='code',sources='copy',dense_prune=True),
    'warp_tan':dict(layout='warp',warp_field='code',tangents=2),
    'reuse':dict(reuse_buffers=True),'fuse':dict(fuse_start=True),
    'f32':dict(precision='float32'),
    'normwise':dict(residual_check='normwise'),
    'stats':dict(safeguard_stats=True),
    'cpu_threads':dict(cpu_threads=True),
    'mutate':dict(tangents=1,mutate=5),
    'dt_stage_accum':dict(stage_accum='running'),
}

HASHES = {
    "default": "27d7983f762a1e486dbba386113f806adacc9b4eaa3def1a1297fa4931c881e7",
    "gravitax": "c1c4c40b0a71eae7ec2bb393f4c40cc022775affcdbc396ff8d8ea9cc98e8a9a",
    "gravitax_norm_psi": "a8560a10201dda46c16f8a1c9bc20ed1a45f57880efa8b720beef07ee4b53b7e",
    "gravitax_ctrl": "a3a41e104d61eac1e89eaebfc574f5ae8346d78472926d4db5bfa490bba9244c",
    "tan1": "27945af75c7fbc23583b30facc1b3c5072b65a6430e0390063f77d46f2e024d8",
    "tan3": "7af46e5824b26a235811e19b09e2692a621fa9126d6d9905a8781c23a39e2ff7",
    "tan1_gravitax": "e821137aeda1a81a87acf40141696e48792a77cd6cc18778de7c30cf02f70da2",
    "saves_copy": "1c4d02fb49c92e493b8b978012cbad22c8bc755fd3a8c6e99db9ff057f2f187d",
    "saves_copy_noprune": "5158317e5a64fbca90f3eeb827e4db080b7da89142a55f0d5ff56e1ebb0c7b5c",
    "saves_copy_prune": "1c4d02fb49c92e493b8b978012cbad22c8bc755fd3a8c6e99db9ff057f2f187d",
    "saves_live": "ed4de15f71f5e101b3d7e0d4a6c035066650b1dda549bacc9ebb6c59e98e78d0",
    "saves_gravitax": "e47be89d2c676a2c53c8d08803daf317ba64bb3bd4aaef976252f76885c87de4",
    "tan2_saves": "8cca2eb150440be90d4bd86f0b8c89b46eb3a30a236a3077091031527f8b28eb",
    "record": "2b6f42e3d5471313e00950abcdf878437eb3316a29b0ae0625f9dbd9c35cda26",
    "record_saves": "481b39b553a3bf314daea6b882795044141d0f3c2eb12d3b75c6637b73cc69d3",
    "replay": "8e4b22081d5801fe6864aad1ce70acd5bcd9d52a97cb02d20ea071045352023e",
    "trace": "f8869c966343382036993023d25067b80015f6c6306c5eaf97b0a9f7fadf642d",
    "warp_code": "345ff907715173bc5ab84879a4553cb8a365fc612f99389f630539f759424fb4",
    "warp_code_saves_prune": "37d6f2383d0efe93a3e46c3695b0d3b874230f9c94889b8239c6159050d51f3f",
    "warp_tan": "d6041f0057bb8902e87e340a07dd6250d7a7fb3587402cb70b6a49e5c7f833b1",
    "reuse": "0937545b8804a08c90bb0ab2a815d51f05bb84c8a713a58eb05c554502e5a33a",
    "fuse": "7a379d0e766707c5f70ec83a9049c91b4cf4907a94f686899e7d6d7557a680c2",
    "f32": "13c2eec88998a48a38f387772477b511069e62ab22de6358ecb70d6073e1ab10",
    "normwise": "3981a692a7966a7c41ad50c066dbf9146d390823c6b83428163c46285a34ce3d",
    "stats": "ce71adf4ab9871580c4823551a3b7baceab94384d5608d820968ed468a97ff79",
    "cpu_threads": "fe927cfe66fa425617d0452c01c716315e1c67e53ffafb7ce2a0692f410c322f",
    "mutate": "1a84219459eb17c7083f407e6af488aea283b80636b339f4cb526d7af29027f1",
    "dt_stage_accum": "b022fb837b125f3444a71e01375b89e373cc00b54f73aed5aa1b2c5ac09818fc",
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_source_without_the_keyword_is_unchanged(name):
    src = C.build(_rober, 3, 3, 0, source_only=True, **CASES[name]).source
    assert hashlib.sha256(src.encode()).hexdigest() == HASHES[name]
    assert hashlib.sha256(C.build(_rober, 3, 3, 0, source_only=True, start_restart=False, **CASES[name])
                          .source.encode()).hexdigest() == HASHES[name]


def test_source_with_the_keyword_differs_only_in_the_gradsolve_drive():
    off = C.build(_rober, 3, 3, 0, source_only=True).source
    on = C.build(_rober, 3, 3, 0, source_only=True, start_restart=True).source
    assert "GS_START_RESTART" not in off and "start_h" not in off
    assert "#define GS_START_RESTART 1" in on and "s.start_h(t, t1, h)" in on


@pytest.mark.parametrize("kw", [dict(controller="gravitax"), dict(tangents=1), dict(layout="warp", warp_field="code"),
                                dict(tangents=1, record=True), dict(tangents=1, replay=True),
                                dict(controller="gravitax", tangents=1, sources="copy", trace=True)])
def test_unsupported_combinations_raise(kw):
    with pytest.raises(ValueError, match="start_restart"):
        C.build(_rober, 3, 3, 0, source_only=True, start_restart=True, **kw)


def _k(n, k2=3e7):
    return np.tile([0.04, k2, 1e4], (n, 1))


def test_a_finite_start_is_bitwise_unchanged():
    n = 8
    y0 = np.tile([1.0, 0.0, 0.0], (n, 1))
    p = _k(n) * np.linspace(1.0, 1.5, n)[:, None] ** np.array([0, 1, 0])
    off, on = (C.build(_rober, 3, 3, 0, device="cpu", start_restart=s) for s in (False, True))
    for rtol in (1e-3, 1e-6):
        a, b = (C.solve(h, y0, p, rtol=rtol, atol=1e-3 * rtol, t0=0.0, t1=1e4, dt0=1e-8, check=False) for h in (off, on))
        assert np.array_equal(a.y_final, b.y_final) and np.array_equal(a.accepted_steps, b.accepted_steps)
        assert np.array_equal(a.rejected_steps, b.rejected_steps) and np.array_equal(a.status, b.status)


def test_a_non_finite_start_is_restarted_once():
    # Robertson at the default first step 100: the first attempt is not finite on every trajectory.
    y0 = np.array([[1.0, 0.0, 0.0]])
    p = np.array([[0.04, 3e7 * 1.0, 1e4]])
    off, on = (C.build(_rober, 3, 3, 0, device="cpu", start_restart=s) for s in (False, True))
    a = C.solve(off, y0, p, rtol=1e-3, atol=1e-6, t0=0.0, t1=1e4, check=False)
    b = C.solve(on, y0, p, rtol=1e-3, atol=1e-6, t0=0.0, t1=1e4, check=False)
    assert int(b.status[0]) == 0 and np.all(np.isfinite(b.y_final))
    assert b.rejected_steps[0] <= a.rejected_steps[0]
    assert abs(b.y_final[0].sum() - 1.0) < 1e-6          # mass is conserved


def test_the_convenience_route_asks_for_the_restart(monkeypatch):
    seen = {}

    def fake_build(f, D, P, L=0, **kw):
        seen.update(kw)
        raise RuntimeError("stop")

    class _P:
        f_jax, dim, t0, t1 = staticmethod(_rober), 3, 0.0, 1.0

    monkeypatch.setattr(C, "build", fake_build)
    for kw, want in (({}, True), (dict(start_restart=False), False), (dict(layout="warp"), None), (dict(tangents=1), None)):
        seen.clear()
        with pytest.raises(RuntimeError, match="stop"):
            C.solve(_P, np.array([[1.0, 0, 0]]), np.array([[0.04, 3e7, 1e4]]), rtol=1e-3, atol=1e-6, **kw)
        assert seen.get("start_restart") is want
    seen.clear()
    with pytest.raises(RuntimeError, match="stop"):
        C.solve(_P, np.array([[1.0, 0, 0]]), np.array([[0.04, 3e7, 1e4]]), rtol=1e-3, atol=1e-6, controller="gravitax")
    assert "start_restart" not in seen
