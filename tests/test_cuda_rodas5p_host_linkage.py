"""Two warp-layout CPU builds of the same precision in one process: each library keeps its own host work area.

The host emulation of a warp-layout build keeps its work area in a static local of an inline function. GCC gives such
a static the GNU-unique binding, which merges it across every loaded library. A float32 warp_field="code" build and a
float32 warp_field="matvec" build (a larger work area) then shared the first one's block; the second wrote past it,
and the interpreter aborted at exit ("free(): invalid pointer"). Under GCC the CPU builds are compiled with
-fno-gnu-unique. The run happens in a subprocess, so the test sees its exit code."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not (shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")),
                                reason="no host C++ compiler on PATH")

_SCRIPT = textwrap.dedent('''
    import numpy as np
    import jax.numpy as jnp
    import gradsolve  # noqa: F401  (float64)
    from gradsolve.cuda import cuda_rodas5p as C

    D, NS, n = 40, 24, 5

    def f(t, y, p):
        i = jnp.arange(D, dtype=jnp.float64)
        d = -(p[0] * (1.0 + 0.5 * jnp.sin(t))) * (i + 1.0)
        lo = jnp.concatenate([jnp.zeros(1), (p[1] * jnp.exp(-0.1 * t)) * y[:-1]])
        hi = jnp.concatenate([(p[2] / (1.0 + t)) * y[1:], jnp.zeros(1)])
        return d * y + lo + hi

    def src(t, y, p, s):
        return jnp.stack([y[0] * s[0], y[5] + y[39] * s[1], y[33] - y[2] * t])

    kw = dict(sources=src, src_row=2, device="cpu", controller="gravitax", norm_idx=tuple(range(6)),
              psi_guard=(0.001, 1, 38), psi_until=1.0, atol_weight={4: 1000.0, 5: 1000.0},
              residual_check="normwise_cheap", dense_prune=True, lu_reciprocal=True, live=True,
              precision="float32", layout="warp")
    rng = np.random.default_rng(29112026)
    y0 = rng.uniform(0.5, 1.5, size=(n, D))
    pp = np.stack([rng.uniform(20.0, 200.0, n), rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.5, n)], 1)
    ts = np.concatenate([[0.0], np.linspace(0.05, 2.0, NS - 1)])[None, :]
    st = np.stack([np.linspace(1.0, 2.0, NS), np.linspace(-1.0, 1.0, NS)], 1).reshape(1, -1)
    live = (np.arange(NS) % 5 != 3).astype(np.int32)[None, :]
    for field in ("code", "matvec"):
        h = C.build(f, D, 3, 0, warp_field=field, **kw)
        inp = C.prepare_device(h, jnp.asarray(y0), jnp.asarray(pp), t0=0.0, t1=2.0, rtol=1e-5, atol=1e-8,
                               save_times=jnp.asarray(ts), srctab=jnp.asarray(st), group=jnp.zeros(n, jnp.int32),
                               live=jnp.asarray(live))
        out = [np.asarray(x) for x in C.run(h, inp, max_steps=20000, block=32)]
        assert np.all(out[3] == 0), out[3]
        print("SO", h.build_info["so"])
''')


def test_two_float32_warp_builds_exit_cleanly():
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-c", _SCRIPT], cwd=root, capture_output=True, text=True, timeout=1200,
                       env=dict(os.environ, JAX_PLATFORMS="cpu"))
    assert r.returncode == 0, f"exit code {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}"
    sos = [ln.split(" ", 1)[1] for ln in r.stdout.splitlines() if ln.startswith("SO ")]
    assert len(sos) == 2
    readelf = shutil.which("readelf")
    if readelf is None:
        return
    for so in sos:                     # no thread-local symbol may carry the GNU-unique binding (ELF hosts)
        syms = subprocess.run([readelf, "-W", "--dyn-syms", so], capture_output=True, text=True).stdout
        assert not [ln for ln in syms.splitlines() if " TLS " in ln and " UNIQUE " in ln], so
