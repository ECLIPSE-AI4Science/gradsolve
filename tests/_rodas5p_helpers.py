"""Shared helpers of the cuda_rodas5p tests: host compiler lookup, the Robertson and table-lookup test
fields, and the Case class that records a mesh, replays it in JAX and builds tangent directions.

The leading underscore keeps pytest from collecting this module. Nothing here reads data outside the
repository."""
from __future__ import annotations

import shutil

import jax
import jax.numpy as jnp
import numpy as np

import gradsolve  # noqa: F401  (enables float64)
from gradsolve.cuda import cuda_rodas5p as cr
from gradsolve.solvers.rodas5p_step import rodas5p_dense_eval, rodas5p_stages_and_dense

_CXX = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")

# Stiff test field: Robertson (same formula as the benchmark set's robertson)
def _robertson(t, y, p):
    y0, y1, y2 = y[0], y[1], y[2]
    k1, k2, k3 = p[0], p[1], p[2]
    d0 = -k1 * y0 + k3 * y1 * y2
    d1 = k1 * y0 - k3 * y1 * y2 - k2 * y1 * y1
    d2 = k2 * y1 * y1
    return jnp.stack([d0, d1, d2])

_ROBER_K = np.array([0.04, 3.0e7, 1.0e4])

# Table lookups: _lookup_flat verbatim (with a small knot count)
_NK = 40
_TL = 2 + 4 * _NK

def _lookup_flat(tab, j, u):
    n = _NK
    u0, du = tab[0], tab[1]
    i = jnp.clip(jnp.floor((u - u0) / du).astype(jnp.int32), 0, n - 2)
    oY = 2 + 2 * j * n
    oS = oY + n
    s = (u - (u0 + i * du)) / du
    A, B = 1.0 - s, s
    v = (A * tab[oY + i] + B * tab[oY + i + 1]
         + ((A**3 - A) * tab[oS + i] + (B**3 - B) * tab[oS + i + 1]) * du * du / 6.0)
    return jnp.exp(v)


def _table_toy(t, y, p, tab):
    u = jnp.log(t)
    a = _lookup_flat(tab, 0, u)
    c = _lookup_flat(tab, 1, u)
    return jnp.stack([-a * y[0] + c * y[1] * p[0],
                      a * y[0] * y[1] - c * y[1] ** 2 + t * y[2],
                      jnp.sqrt(a) * y[2] - p[1] * c])


# The tangent-oracle case machinery
NT = 2


def _replay_fn(f, src, has_tab):
    """F(y0, p, tab, ts, srows, t1, t_rec, h_rec, nrec, sstep) -> (S[NSAVE, NSRC], y_final).
    Padded steps have h = 0 (an exact identity of rodas5p_stages_and_dense)."""
    def F(y0, p, tab, ts, srows, t1, t_rec, h_rec, nrec, sstep):
        ff = (lambda t, y, pp: f(t, y, pp, tab)) if has_tab else f

        def body(y, th):
            yn, (yl, yr, d1, d2, d3) = rodas5p_stages_and_dense(ff, th[0], y, th[1], p)
            return yn, jnp.stack([yl, yr, d1, d2, d3])
        _, Bn = jax.lax.scan(body, y0, (t_rec, h_rec))
        out = []
        if src is not None:
            a = jnp.maximum(sstep, 0)                  # -1 (a save at t0): the first step, theta 0
            hs = jnp.where(h_rec[a] > 0, h_rec[a], 1.0)
            th = (ts - t_rec[a]) / hs
            Ys = jax.vmap(lambda b, x: rodas5p_dense_eval(tuple(b), x))(Bn[a], th)
            S = jax.vmap(src, in_axes=(0, 0, None, 0))(ts, Ys, p, srows)
            S = jnp.where((sstep == -2)[:, None], 0.0, S)        # dead saves: zeros
            out.append(S)
        last = jnp.maximum(nrec - 1, 0)
        hl = jnp.where(h_rec[last] > 0, h_rec[last], 1.0)
        yf = rodas5p_dense_eval(tuple(Bn[last]), (t1 - t_rec[last]) / hl)
        out.append(jnp.where(nrec > 0, yf, y0))
        return tuple(out)
    return F


def _copy_src(D, nsrc=5):
    idx = jnp.asarray([c % D for c in range(nsrc)])
    return lambda t, y, p, s: y[idx]


class Case:
    """One problem: record + replay builds, inputs, directions, and the recorded mesh."""

    def __init__(self, f, D, P, L, y0, p, t0, t1, ts, srow, tabs=None, group=None,
                 sources="copy", src=None, live=None, rng=None, ctrl=None):
        self.f, self.D, self.P, self.L = f, D, P, L
        kw = dict(device="cpu", tangents=NT, sources=sources, live=live is not None)
        if ctrl:
            kw.update(ctrl)
        self.hrec = cr.build(f, D, P, L, record=True, **kw)
        self.hrep = cr.build(f, D, P, L, replay=True, **kw)
        self.kw = kw
        n = y0.shape[0]
        self.n, self.y0, self.p, self.t0, self.t1 = n, y0, p, t0, np.broadcast_to(t1, (n,)) * 1.0
        self.ts, self.srow, self.tabs, self.live = ts, srow, tabs, live
        self.group = np.zeros(n, int) if group is None else group
        G = 1 if tabs is None else tabs.shape[0]
        nsave = 0 if ts is None else ts.shape[-1]
        rng = rng or np.random.default_rng(0)
        # random relative directions (NT of them)
        self.dir = dict(
            dy0=rng.normal(size=(NT, n, D)) * (np.abs(y0) + 1e-6)[None] * 1e-1,
            dparams=rng.normal(size=(NT, n, P)) * np.abs(p)[None] * 1e-1,
            dtab=None if tabs is None else _smooth_dir(tabs, NT, rng),
            dsrctab=None if ts is None else rng.normal(size=(NT, G, nsave, 4))
            * (np.abs(np.reshape(srow, (G, nsave, 4))) + 1e-9)[None] * 1e-1,
            dsave_times=None if ts is None else rng.normal(size=(NT, G, nsave)) * 1e-3 * np.abs(ts)[None],
            dt1=rng.normal(size=(NT, n)) * 1e-3 * self.t1[None])
        self.src = src if src is not None else (None if ts is None else _copy_src(D))
        self.Fe = jax.vmap(_replay_fn(f, self.src, tabs is not None), in_axes=(0,) * 10)
        self.F = jax.jit(self.Fe)
        self._spread = None
        out = self.run(self.hrec, self.dir, max_rec=4000)
        self.rec = out[-1]
        self.kernel = out[:-1]

    def inputs(self, h, d, x=None):
        x = x or {}
        kw = dict(t0=self.t0, t1=x.get("t1", self.t1), rtol=1e-6, atol=1e-10, order="cosmo")
        kw.update({k: v for k, v in d.items() if v is not None})
        if self.ts is not None:
            kw.update(save_times=x.get("ts", self.ts), srctab=x.get("srow", self.srow))
            if self.live is not None:
                kw["live"] = self.live
        if self.tabs is not None:
            kw.update(tab=x.get("tab", self.tabs), group=self.group)
        if self.ctrl_kw():
            kw.update(self.ctrl_kw())
        return cr.prepare_device(h, x.get("y0", self.y0), x.get("p", self.p), **kw)

    def ctrl_kw(self):
        return {}

    def run(self, h, d, x=None, **kw):
        return cr.run(h, self.inputs(h, d, x), **kw)

    def replay(self, d, x=None, h=None):
        return cr.run_replay(h or self.hrep, self.inputs(h or self.hrep, d, x), self.rec)

    def jax_args(self, x=None):
        """Per-trajectory arrays for the JAX replay (mesh padded to the longest record)."""
        x = x or {}
        n = self.n
        nrec = np.asarray(self.rec["nrec"])
        M = int(nrec.max())
        rt, rh = np.asarray(self.rec["rt"])[:M], np.asarray(self.rec["rh"])[:M]
        t_rec = np.where(np.arange(M)[:, None] < nrec[None], rt, rt[np.maximum(nrec - 1, 0), np.arange(n)][None])
        h_rec = np.where(np.arange(M)[:, None] < nrec[None], rh, 0.0)
        tabs = self.tabs if "tab" not in x else x["tab"]
        G = 1 if self.tabs is None else self.tabs.shape[0]
        ts = np.zeros((G, 1)) if self.ts is None else np.broadcast_to(x.get("ts", self.ts), (G, self.ts.shape[-1]))
        srow = np.zeros((G, 1, 4)) if self.ts is None else np.reshape(x.get("srow", self.srow), (G, ts.shape[1], 4))
        sstep = np.zeros((1, n), int) if self.ts is None else np.asarray(self.rec["sstep"])
        g = self.group
        return [jnp.asarray(a) for a in (
            x.get("y0", self.y0), x.get("p", self.p) if self.P else np.zeros((n, 0)),
            np.zeros((n, 1)) if tabs is None else np.asarray(tabs)[g], ts[g], srow[g],
            x.get("t1", self.t1), t_rec.T, h_rec.T, nrec, sstep.T)]

    def spread(self):
        """Per direction: the JAX replay's own jit-against-eager spread of (dS, dyf), the
        measured rounding floor of the reference (computed once, eager is slow)."""
        if self._spread is None:
            out = []
            for k in range(NT):
                j = self.jax_tangent(k)[1]
                with jax.disable_jit():
                    e = self.jax_tangent(k, eager=True)[1]
                out.append([np.abs(np.asarray(a) - np.asarray(b)) for a, b in zip(j, e)])
            self._spread = out
        return self._spread

    def jax_fd_floor(self, deltas):
        """Per direction: the JAX replay's own jvp-against-central-FD discrepancy, the minimum over
        ``deltas`` of max over saves |FD - jvp| per (trajectory, channel) for S and per trajectory
        (the whole state) for y_final (rhs_flat; computed once)."""
        if getattr(self, "_fd_floor", None) is None:
            ev = _jax_eval(self)
            out = []
            for k in range(NT):
                tj = self.jax_tangent(k)[1]
                jy, jS = np.asarray(tj[-1]), (np.asarray(tj[0]) if self.ts is not None else None)
                by = bS = None
                for dl in deltas:
                    xp, xm = _perturbed(self, k, dl)
                    fp, fm = ev(xp), ev(xm)
                    ey = np.max(np.abs((fp[0] - fm[0]) / (2 * dl) - jy), axis=1)[:, None]
                    by = ey if by is None else np.minimum(by, ey)
                    if jS is not None:
                        fd = (fp[1] - fm[1]) / (2 * dl)
                        ok = np.isfinite(fd) & np.isfinite(jS)
                        eS = np.max(np.where(ok, np.abs(fd - jS), 0.0), axis=1)
                        bS = eS if bS is None else np.minimum(bS, eS)
                out.append((bS, by))
            self._fd_floor = out
        return self._fd_floor

    def jax_tangent(self, k, eager=False):
        """jax.jvp of the JAX replay along direction k (the same seeds as the kernel)."""
        d = self.dir
        g = self.group
        z = lambda a: jnp.zeros_like(a)  # noqa: E731
        prim = self.jax_args()
        tan = [jnp.asarray(d["dy0"][k]),
               jnp.asarray(d["dparams"][k]) if self.P else z(prim[1]),
               z(prim[2]) if d["dtab"] is None else jnp.asarray(d["dtab"][k][g]),
               z(prim[3]) if d["dsave_times"] is None else jnp.asarray(d["dsave_times"][k][g]),
               z(prim[4]) if d["dsrctab"] is None else jnp.asarray(d["dsrctab"][k][g]),
               jnp.asarray(d["dt1"][k])] + [z(a) if a.dtype.kind == "f" else
                                             np.zeros(a.shape, jax.dtypes.float0) for a in prim[6:]]
        return jax.jvp(self.Fe if eager else self.F, tuple(prim), tuple(tan))


def _smooth_dir(tabs, nt, rng):
    nk = (tabs.shape[1] - 2) // 6 if tabs.shape[1] > 100 else (tabs.shape[1] - 2) // 4
    out = np.zeros((nt,) + tabs.shape)
    for k in range(nt):
        u = np.linspace(0, 1, tabs.shape[1])
        out[k] = tabs * 0.01 * np.sin(2 * np.pi * (u * (k + 1) + rng.uniform()))[None]
        out[k][:, :2] = tabs[:, :2] * 1e-5 * rng.normal(size=2)
    del nk
    return out


def _perturbed(case, k, delta):
    """The primal inputs moved by +-delta along direction k."""
    d = case.dir
    out = []
    for sgn in (1.0, -1.0):
        x = dict(y0=case.y0 + sgn * delta * d["dy0"][k], t1=case.t1 + sgn * delta * d["dt1"][k])
        if case.P:
            x["p"] = case.p + sgn * delta * d["dparams"][k]
        if d["dtab"] is not None:
            x["tab"] = case.tabs + sgn * delta * d["dtab"][k]
        if case.ts is not None:
            x["ts"] = case.ts + sgn * delta * d["dsave_times"][k]
            x["srow"] = np.reshape(case.srow, d["dsrctab"][k].shape) + sgn * delta * d["dsrctab"][k]
        out.append(x)
    return out


def _jax_eval(case):
    def ev(x):
        out = case.F(*case.jax_args(x))
        o = [np.asarray(out[-1])]
        if case.ts is not None:
            o.append(np.asarray(out[0]))
        return o
    return ev


def _robertson_case(sources=True, live=False, zero_span=False, rng=None):
    rng = rng or np.random.default_rng(41)
    n = 4
    y0 = np.tile([1.0, 0.0, 0.0], (n, 1))
    p = np.tile(_ROBER_K, (n, 1)) * (1 + 0.3 * rng.uniform(size=(n, 3)))
    t1 = 0.0 if zero_span else 40.0
    ts = np.array([[0.0, 0.7, 3.0, 11.0, 40.0]]) if sources else None
    srow = np.zeros((1, 5 * 4)) + 0.1 if sources else None
    lv = np.array([1, 1, 0, 1, 1]) if (sources and live) else None
    return Case(_robertson, 3, 3, 0, y0, p, 0.0, t1, ts, srow, sources="copy" if sources else None,
                live=lv, rng=rng)
