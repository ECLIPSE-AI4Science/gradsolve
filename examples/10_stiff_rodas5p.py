"""Example 10: stiff ensembles from a JAX right-hand side with cuda_rodas5p.

``gradsolve.cuda.cuda_rodas5p`` builds a per-trajectory adaptive Rodas5P kernel (order 5(4), for
stiff problems) from a JAX function ``f_jax(t, y, p)``. The right-hand side, its sparse Jacobian
and df/dt are traced from ``f_jax`` and written out as C; the linear solves use a sparse LU whose
pattern is fixed at build time. The CPU build used here needs a C++
compiler on the PATH (``device="cuda"`` builds the same kernel for an NVIDIA GPU).

This script takes the Robertson problem and

  1. solves four trajectories with different rate constants, saving the state at four times
     (the saves come from dense output, so the solver does not stop at them);
  2. builds a second kernel that also integrates forward sensitivities along two directions,
     and checks them against central differences of the solve.

The kernel has no reverse-mode gradient; forward sensitivities are what it offers (see
docs/api.md, "gradsolve.cuda.cuda_rodas5p").

Run with:
    python examples/10_stiff_rodas5p.py
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp

import gradsolve
from gradsolve.cuda import cuda_rodas5p as cr


def robertson(t, y, p):
    """Robertson's chemical kinetics; p = (k1, k2, k3)."""
    return jnp.stack([
        -p[0] * y[0] + p[2] * y[1] * y[2],
        p[0] * y[0] - p[1] * y[1] ** 2 - p[2] * y[1] * y[2],
        p[1] * y[1] ** 2,
    ])


N, NSAVE, NT = 4, 4, 2
RTOL, ATOL = 1e-10, 1e-14
T0, T1 = 0.0, 5.0


def main():
    rng = np.random.default_rng(7)
    y0 = np.tile([1.0, 0.0, 0.0], (N, 1))
    params = np.array([0.04, 3.0e7, 1.0e4]) * (1.0 + 0.2 * rng.uniform(size=(N, 3)))
    save_times = np.linspace(0.5, 5.0, NSAVE)

    # 1) Forward solve with saves. `sources` is a JAX function of (t, y, p, s) that is evaluated at
    #    the save times; here it returns the state itself. `srctab` rows are passed to it as `s`
    #    (src_row = 1 and zeros: unused here).
    h = cr.build(robertson, 3, 3, 0, device="cpu", sources=lambda t, y, p, s: y, src_row=1)
    res = cr.solve(h, y0, params, rtol=RTOL, atol=ATOL, t0=T0, t1=T1,
                   save_times=save_times, srctab=np.zeros((1, NSAVE)))
    print("y_final      ", res.y_final.shape, "(n, D)")
    print("sources      ", res.sources.shape, "(n, NSAVE, NSRC)")
    print("accepted steps per trajectory:", res.accepted_steps)
    assert np.all(res.status == 0)
    assert np.allclose(res.y_final.sum(axis=1), 1.0, atol=1e-9)        # mass is conserved
    assert np.allclose(res.sources[:, -1, :], res.y_final, atol=1e-9)  # last save is t1

    # 2) The same kernel with forward sensitivities along NT directions. The seeds are the
    #    derivative of the initial state (dy0) and of the parameters (dparams) along each direction.
    ht = cr.build(robertson, 3, 3, 0, device="cpu", sources=lambda t, y, p, s: y, src_row=1,
                  tangents=NT)
    dy0 = np.zeros((NT, N, 3))
    dparams = np.zeros((NT, N, 3))
    dparams[0, :, 0] = params[:, 0]    # direction 0: scale k1
    dparams[1, :, 2] = params[:, 2]    # direction 1: scale k3

    def run(y0_, p_):
        inp = cr.prepare_device(ht, jnp.asarray(y0_), jnp.asarray(p_), t0=T0, t1=T1, rtol=RTOL,
                                atol=ATOL, save_times=jnp.asarray(save_times),
                                srctab=jnp.zeros((1, NSAVE)), order=None,
                                dy0=jnp.asarray(dy0), dparams=jnp.asarray(dparams))
        return cr.run(ht, inp)

    yf, na, nr, st, S, dyf, dS, tst = run(y0, params)
    print("dyf          ", dyf.shape, "(NT, n, D): tangent of the final state")
    print("dS           ", dS.shape, "(NT, n, NSAVE, NSRC): tangent of the saves")
    assert np.all(np.asarray(st) == 0) and np.all(np.asarray(tst) == 0)

    # Central difference along each direction, to compare with the kernel's tangent.
    e = 1e-3
    for d in range(NT):
        plus = run(y0 + e * dy0[d], params + e * dparams[d])
        minus = run(y0 - e * dy0[d], params - e * dparams[d])
        fd = (np.asarray(plus[0]) - np.asarray(minus[0])).T / (2 * e)
        tan = np.asarray(dyf)[d]
        err = np.max(np.abs(fd - tan)) / np.max(np.abs(tan))
        print(f"direction {d}: largest tangent {np.max(np.abs(tan)):.3e}, "
              f"relative difference from the central difference {err:.1e}")
        assert err < 1e-4
    print("OK — cuda_rodas5p: stiff ensemble solve with saves and forward sensitivities")


if __name__ == "__main__":
    main()
