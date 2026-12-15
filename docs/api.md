# gradsolve API reference

gradsolve is a library of differentiable ensemble solvers for differential equations on
GPUs, written in JAX. This page documents its public interface: the entry points
(`solve`, `grad_closure`, `solve_sensitivity`), the `Problem` protocol your model must satisfy, the `SolveResult`
it returns, and the engine registry the routing layer dispatches to. For the project
overview and installation instructions see the [README](https://github.com/ECLIPSE-AI4Science/gradsolve#readme) and the
[quickstart](quickstart.md).

```python
import gradsolve
```

Importing `gradsolve` enables `jax_enable_x64` (accuracy work assumes float64) unless
`GRADSOLVE_X64=0` is set in the environment before import.

> With `GRADSOLVE_X64=0`, `tsit5_replay`, `vern7_replay`, `rodas5p_replay` and the fixed-step
> scans run in float32 without raising, even though `precision="float64"` is the only value they
> accept and the result is still labelled float64. Only the Warp engines raise in this case. Keep
> x64 on (the default) for accuracy work.

---

## `gradsolve.solve`

```python
def solve(
    problem,
    y0,
    params,
    *,
    saveat=None,                       # dense/time-grid output; see the saveat section below
    saveat_dense: bool | None = None,  # how saves are computed; see the saveat section below
    engine: str = "auto",
    fused: str | bool = "auto",
    rtol: float = 1e-6,
    atol: float = 1e-9,
    device: str = "cpu",
    batch_n: int | None = None,
    accuracy_target: float | None = None,
) -> SolveResult
```

Runs one batched, forward ensemble ODE solve and returns a `SolveResult`. `problem` is any
object satisfying the `Problem` protocol below; `y0` is the initial state, shape `(n, dim)`;
`params` is the per-trajectory parameter array, shape `(n, P)`.

With `engine="auto"` (the default), `solve` resolves an engine name via
`gradsolve.dispatch.choose_engine(dim=problem.dim, stiff=problem.is_stiff, need_grad=False, ...)`
and dispatches to it. Pass a canonical registry name (e.g. `engine="fixed_step_tsit5"`,
`"warp_ode"`, `"diffrax"`) to force a specific engine; an unrecognized name raises
`ValueError` listing the known keys. If the resolved engine's `supports(problem)` is
`False` — e.g. `warp_ode`/`cuda_tsit5` require NVIDIA Warp/`nvcc`, absent on a machine
without an NVIDIA GPU — `solve` falls back to diffrax (when the `diffrax` extra is installed) for a
forward-only solve, and otherwise to the general record-and-replay engine of the problem's
class (`rodas5p_replay` if stiff, `tsit5_replay` otherwise) rather than raising; `result.route`
records the reroute and its reason. `rtol`/`atol` are honoured by every auto-routed engine;
the fixed-step scans (explicit `engine=` only) accept them nominally. `batch_n` and
`accuracy_target` are accepted routing hints not yet used by
the routing policy. The returned `SolveResult.solver` is stamped with the routing
name that ran (a registry key, or `"warp_replay"` on the `saveat` path), not the engine's
internal descriptive string.

With `problem`, `y0` and `params` defined as in the [quickstart](quickstart.md) (the
`user_lorenz` model, 16 trajectories):

```python
import gradsolve   # problem, y0, params defined as in the quickstart
result = gradsolve.solve(problem, y0, params, device="cpu")
print(result.solver, result.y_final.shape)   # diffrax (16, 3): user_lorenz has no registered fused field, so the general engine runs (tsit5_replay without the diffrax extra)
```

## `gradsolve.grad_closure`

```python
def grad_closure(
    problem,
    y0,
    params,
    *,
    wrt="params",                      # 'params' | 'y0' | ('y0', 'params')
    saveat=None,                       # dense/time-grid output; see the saveat section below
    saveat_dense: bool | None = None,  # how saves are computed; see the saveat section below
    precision: str = "float64",        # see the precision section below
    engine: str = "auto",
    fused: str | bool = "auto",
    rtol: float = 1e-6,
    atol: float = 1e-9,
    device: str = "cpu",
    batch_n: int | None = None,
    accuracy_target: float | None = None,
    remat: bool | None = None,
)
```

Returns a `jax.grad`-able closure over the initial state, the parameters, or both. By
default (`wrt="params"`) that closure is `params -> y_final[n, dim]`. Calling `jax.grad` on a
scalar function of the closure's output gives exact reverse-mode gradients with respect to
`params`. With `engine="auto"`, routing runs the same `choose_engine` as `solve` but with
`need_grad=True`, which can additionally resolve to `"warp_replay"` (the record-and-replay
adjoint: a fused forward records the accepted step mesh once, and the gradient is a
fixed-length `lax.scan` replay over it — reverse-mode-differentiable by construction, no
custom kernel backward pass). For a right-hand side with no registered Warp field,
`grad_closure` falls back to the general record-and-replay engine for the problem's stiffness
class (`gradsolve.solvers.tsit5_replay` for non-stiff, `gradsolve.solvers.rodas5p_replay` for
stiff), so it works on any `f_jax`, not only the library's own registered problems (Lorenz,
Van der Pol, the linear ladder). The mesh for that general engine is recorded by a batched
`jax.lax.while_loop` on the device (`gradsolve.solvers.record_jax`) on a GPU or for ensembles
of 32 or more trajectories, and by a host loop otherwise; the choice is automatic, and setting
`GRADSOLVE_RECORDER=host` or `GRADSOLVE_RECORDER=jax` in the environment forces the host or
device recorder. Both recorders produce the same accepted step mesh up to floating-point
rounding.

Every record-and-replay engine (`warp_replay`, `warp_rosenbrock`, and the general-RHS
fallback) shares one property, stated in each module's docstring: the step-size
controller is frozen at the recording call. The closure differentiates the *realized*
trajectory — dt is data, not a differentiable function of the parameters — so the gradient
is the exact discrete adjoint of that replayed, fixed-step integration, valid in a
neighborhood of the `params` passed to `grad_closure`. Re-record (call `grad_closure`
again) if you move far from that point.

```python
import gradsolve, jax, jax.numpy as jnp

final_states = gradsolve.grad_closure(problem, y0, params, device="cpu")
loss = lambda p: jnp.sum(final_states(p) ** 2)
gradient = jax.grad(loss)(jnp.asarray(params))  # gradient w.r.t. params, per trajectory
```

### `wrt`: gradients w.r.t. the initial state

`wrt` selects which inputs the returned closure takes and is differentiable in. Return
shapes mirror the corresponding input shapes.

| `wrt` | closure signature | closed over |
|---|---|---|
| `"params"` (default) | `params -> y_final[n, dim]` | `y0` |
| `"y0"` | `y0 -> y_final[n, dim]` | `params` |
| `("y0", "params")` | `(y0, params) -> y_final[n, dim]` | — |

The mesh is recorded once, at the `(y0, params)` passed to `grad_closure`, and frozen for
the closure's lifetime. A y0 gradient therefore carries exactly the same frozen-controller
caveat as a parameter gradient — perturbing `y0` replays the recorded mesh rather than
re-running the step-size controller — and is valid in a neighborhood of the recording
point.

```python
# Fit an initial condition instead of a rate constant.
final_states = gradsolve.grad_closure(problem, y0, params, wrt="y0")
loss = lambda z: jnp.sum((final_states(z) - y_target) ** 2)
gradient_y0 = jax.grad(loss)(jnp.asarray(y0))  # shape == y0.shape
```

One exclusion: `fused_rosenbrock_backward`'s `custom_vjp` differentiates parameters by
construction, so it is params-only. Requesting a y0 gradient from it does not fail and does
not silently ignore the request — it reroutes to the stiff replay engine and records why on
the closure's `.route` (below).

### `saveat`: dense output (states at requested times)

`saveat=<sorted times within [t0, t1]>` makes the closure return the states at those times,
`(n, k, dim)`, instead of the final state — so a time-series loss differentiates through the
solve. `solve(..., saveat=ts)` correspondingly fills `SolveResult.y_saved (n, k, dim)` and
`SolveResult.ts_saved (k,)` (host NumPy). `saveat=None` (default) returns the final state
only.

```python
ts = np.linspace(0.1, 1.0, 12)
final_states = gradsolve.grad_closure(problem, y0, params, saveat=ts)
loss = lambda p: jnp.mean((final_states(p) - observations) ** 2)
gradient = jax.grad(loss)(jnp.asarray(params))
```

**How a saved state is computed.** The engine records which step brackets each requested time.
Then one of two rules gives the state there:

- the method's own continuous extension: a polynomial in the step's stage vectors, evaluated at
  the requested time with no extra right-hand-side evaluation (Tsit5: the order-4 extension of
  Tsitouras 2011; Rodas5P: its published order-4 extension);
- a re-step: one genuine step of the method from the step's left node to exactly that time
  (fifth order for Tsit5, six more right-hand-side evaluations per saved time).

`saveat_dense` (requires `saveat`) chooses the rule. `None` (the default) takes each engine's own:
the continuous extension on the Tsit5 engines (`warp_ode`, `warp_replay`, `tsit5_replay`, and
`solve_sensitivity` with `tableau="tsit5"`), the re-step everywhere else. `True` asks for the
continuous extension; it is accepted on the Tsit5 engines and `rodas5p_replay`, and raises
`ValueError` on an engine without a published one (a generic interpolant is not offered, because
an adaptive controller takes wide steps where the problem is easy). `False` re-steps on every
engine and reproduces the saves of gradsolve 0.6.x, which re-stepped on the Tsit5 engines too.
Both rules are accurate to the order of the tolerance; the final state and the mesh do not
depend on the choice.

Dense output adds memory independent of the step count: beyond the mesh and tape, the scan
carries only the active bracket and the `k` outputs, about `k*n*dim*8` bytes. The full
`(S, dim)` state history is never stored.

`saveat` composes with `wrt` — a time-series loss differentiated w.r.t. `y0` is
`grad_closure(..., wrt="y0", saveat=ts)`. The mesh is still recorded once, at the passed
`(y0, params)`; a fit that travels far from that point should re-record (see
`examples/07_saveat_timeseries_fit.py`, which does exactly that).

Scope — dense output exists on the **JAX scan and replay engines**, and on the **fused explicit
Warp kernels** (in one launch, since L2):

| engine | `saveat` |
|---|---|
| `tsit5_replay`, `warp_replay` (nonstiff record-and-replay; continuous extension by default) | yes |
| `rodas5p_replay` (stiff record-and-replay; accepts `saveat_dense=True`) | yes |
| `vern7_replay` (nonstiff, explicit `engine=` only) | yes |
| `fixed_step_tsit5` (10k-step scan) | yes |
| `warp_ode`, `warp_vern7` (fused explicit; one launch, in-kernel dense output: Tsit5 interpolates, Verner 7 re-steps) | yes, single launch |
| `warp_rosenbrock` replay (stiff, via `grad_closure`) | yes |
| `fixed_step_imex` (order-1) | yes |
| fused stiff `warp_rosenbrock` (via `solve`), `cuda_tsit5`, `diffrax` | **no** — `ValueError` |

`fixed_step_imex` is first order, so saved states carry its lower accuracy. `solve(engine="warp_ode"`
or `"warp_vern7", saveat=ts)` on a registered field carries the dense output in one kernel launch
(each Tsit5 thread evaluates the accepted step's order-4 continuous extension from its stage registers, or re-steps with `saveat_dense=False`; each Verner 7 thread re-steps from the step's left node), rerouting to the
record-and-replay lane on an unregistered field. The fused stiff kernel (`warp_rosenbrock` via
`solve`) and the `cuda_tsit5` engine hold the integration in registers and emit a final state;
diffrax has its own `SaveAt` which this API deliberately does not wire. Naming one of those three
explicitly with `saveat` set raises `ValueError` rather than silently ignoring the request.
`engine="auto"` routes to a dense-capable engine. Unsorted or out-of-domain times raise
`ValueError`; `y_saved[:, -1] == y_final` exactly when `t1` is in `saveat`.

### `precision`: float32 record and replay

`precision="float32"` records the step mesh in f32 and replays in f32. On a registered field
the mesh comes from the f32 Warp kernel; on the general-RHS lanes it comes from the device
recorder run in f32. The closure casts its inputs to the run precision, so the arithmetic is
the one you asked for rather than whatever your dtypes happened to promote to.

With a registered field and Warp installed — here the built-in Lorenz field, reached by giving
the quickstart's one-parameter `Lorenz` class the name `"diffeqgpu_lorenz"` (`"lorenz"` is the
same field with a three-column `[sigma, beta, rho]` parameter layout; user fields register via
`register_jax_field`):

```python
class Lorenz:                     # as in the quickstart, but named for the registered field
    name = "diffeqgpu_lorenz"; dim = 3; t0 = 0.0; t1 = 1.0; is_stiff = False
    def f_jax(self, t, y, p):
        rho = p[0]
        return jnp.stack([10.0 * (y[1] - y[0]), rho * y[0] - y[1] - y[0] * y[2], y[0] * y[1] - (8.0 / 3.0) * y[2]])

final_states = gradsolve.grad_closure(Lorenz(), y0, params, engine="warp_replay", precision="float32")
loss = lambda p: jnp.sum(final_states(p) ** 2)
gradient = jax.grad(loss)(jnp.asarray(params, jnp.float32))  # float32
```

**Scope.** The registered Warp field route (`warp_replay` nonstiff, `warp_rosenbrock` stiff)
and the general-RHS record-and-replay lanes (`tsit5_replay`, `vern7_replay`, `rodas5p_replay`;
final state and `saveat`). On the general lanes the step mesh is recorded by the device recorder,
because the host loops are float64, so `recorder="host"` with float32 raises. The fixed scans
and diffrax run at the dtype you pass and cannot honour an f32 *request*, so they raise
`ValueError` rather than return a float64 result under an f32 label.

With the default `precision="float64"`, pass float64 `y0` and `params` to the general-RHS and
fixed-step engines; float32 inputs are used as given and are not cast (the run-precision cast
belongs to `precision="float32"`). In an x64 process a plain `solve` promotes them through its
float64 arithmetic, a closure returns a gradient at the dtype given, and `saveat` on a
record-and-replay engine raises a `lax.scan` carry-type `TypeError`.

In float32 the gradients agree with a float64 replay of the **same f32-recorded mesh** to a
relative L2 error of at most 1e-3 with direction cosine at least 1 - 1e-6 (the bound the test
suite enforces); replaying the same mesh isolates arithmetic precision from the choice of
mesh.

The record buffer halves **per step** (4 bytes vs 8). The *total* is about half rather than
exactly half, because f32 is a different controller, not just different arithmetic: its
roundoff changes which steps the error estimate accepts, so it records a slightly different
mesh. That is also why the comparison above replays the f32 mesh rather than comparing
against an f64-recorded run.

f64 needs an x64 process. On the Warp route, `precision="float64"` raises in a non-x64
process rather than replaying in float32 under a float64 label; the general-RHS recorders and
fixed scans do not check (see the note at the top of this page). Ask for f32 explicitly and it
works in any process.

### `.route`: which engine actually ran

Every closure `grad_closure` returns carries a `.route` with three fields — `requested`
(the `engine=` you passed), `actual` (the engine that built the closure), and `reason`
(`None` when the request was honoured; otherwise why it was not). Read it instead of
assuming: an engine is rerouted when it does not `supports()` the problem, when the problem
matches no registered Warp field, or when the request exceeds what the engine can do.

```python
final_states = gradsolve.grad_closure(problem, y0, params, wrt="y0", engine="fused_rosenbrock_backward")
final_states.route.requested   # 'fused_rosenbrock_backward'
final_states.route.actual      # 'tsit5_replay'  — the general-RHS replay engine
final_states.route.reason      # 'y0-unsupported; engine-does-not-support-problem'
# (problem here is the nonstiff, unregistered user_lorenz from the quickstart, so the params-only
#  fused backward first reroutes off the y0 request and then off the nonstiff problem. On a
#  registered stiff field with Warp available, actual reads 'warp_rosenbrock' and reason
#  reads 'y0-unsupported'.)
```

`actual` is a registry key except for `"warp_replay"`, the Warp record-and-replay path, which
has no registry entry. A nonstiff problem with no registered field falls back to the pure-JAX
recorder and reports `actual="tsit5_replay"` with `reason="no-registered-field"`, which is how
you tell it apart from a genuine Warp record-and-replay.

Passing an unregistered `engine=` name (not a key in the registry and not `"warp_replay"`)
raises `ValueError`; an engine with no reverse path implemented (e.g. `engine="cuda_tsit5"`,
which is forward-only by design) raises `ValueError("engine ... has no reverse closure
implemented")` when that engine supports the problem (otherwise the request is rerouted and
`.route` records why).

### `remat`: checkpointing the replay scan

`remat` (default `None` → auto via `gradsolve.dispatch.choose_remat(dim, stiff)`) controls
whether the replay scan is wrapped in `jax.checkpoint`. It affects the warp
record-and-replay paths and `rodas5p_replay` (the plain scan engines and `tsit5_replay`
accept and ignore it); the default policy
is: always remat for the non-stiff Tsit5 replay (faster at low dimension, always less
memory), remat only at or above `dispatch.STIFF_REMAT_DIM`
(16) for the stiff Rosenbrock replay (a modest speed cost that buys the memory headroom
needed to avoid OOM at higher dimension).

---

## `gradsolve.register_jax_field`

```python
def register_jax_field(name, f_jax, dim, n_params, *, stiff=False) -> None
```

Translates a user right-hand side `f_jax(t, y, p)` into the same fused Warp field the
built-in problems (Lorenz, Van der Pol; Robertson, HIRES) use, and registers it under
`name`. A `Problem` whose `name` matches then routes to the fused engines (`warp_ode` /
`warp_replay` nonstiff, `warp_rosenbrock` stiff) exactly as a built-in does — no
hand-written kernel. `register_jax_field` walks `jax.make_jaxpr(f_jax)` (and, for
`stiff=True`, `jax.jacfwd(f_jax)` for the analytic Jacobian) and emits a `@wp.func`; the
codegen is lazy (it runs when the fused kernel is first built for a given precision) and
idempotent (a name already registered is left untouched). `import gradsolve` stays warp-less —
the Warp import happens only when you call this.

The translator covers a fixed subset of JAX primitives: arithmetic (`add/sub/mul/div/neg/
pow/integer_pow`), comparisons (`lt/le/gt/ge/eq/ne`), `abs/sign/max/min`, the elementwise
transcendentals (`exp/log/sin/cos/tan/tanh/sqrt`), `convert_element_type`, and static-shape
ops (`reshape/squeeze/expand_dims/broadcast_in_dim/transpose/slice/split/concatenate/stack/
iota`), with `jit`-wrapped sub-functions inlined. An RHS using anything else (e.g.
`jax.lax.cond`) raises
`gradsolve.warp.jax_field.UnsupportedRHS`, naming the offending primitive. A stiff field takes
a length-`n_params` parameter vector (its own `vecP`, as the explicit kernel already does), so
`n_params` may exceed `dim`; the batch passed to the fused stiff engine must be exactly
`(n, n_params)` (a mismatched width raises, nothing is padded or truncated).

### `fused`: the codegen switch on `solve` / `grad_closure`

`solve` and `grad_closure` take `fused="auto" | True | False` (default `"auto"`):

- **`"auto"`** — a registered generated field (or a built-in) routes to the fused engine as
  usual; an unregistered problem takes the general path, identical to `fused=False`.
  `"auto"` *checks* fused-eligibility (it translates the RHS to see whether it could be
  fused, priming the translator cache) but does not auto-adopt the fused engine — adoption
  is opt-in, via `register_jax_field` or `fused=True`. An `UnsupportedRHS` during that check
  is swallowed and the reason is appended to `SolveResult.route.reason`
  (`"fused-unsupported:<primitive>; fell back to the general path"`).
- **`True`** — demand the fused kernel: translate and register the RHS on this call so the
  problem routes to the fused engine, and let `UnsupportedRHS` propagate (no silent
  fallback).
- **`False`** — never call the translator; the general path runs even for a translatable
  RHS.

`n_params` for this translation is read from the batched `params` the caller already
passes (`params` is `(n, P)`), not from the `Problem` — the library `Problem` protocol has
no `n_params`.

---

## `gradsolve.solve_sensitivity`

```python
solve_sensitivity(problem, y0, params, *, rtol, atol, device=None, tableau="tsit5",
                  saveat=None, outputs="device", split=False, order=None, saveat_dense=None)
```

With `saveat` and `tableau="tsit5"`, the saved state and sensitivities come from the continuous
extension of the augmented step by default; `saveat_dense=False` re-steps to each saved time
(see the saveat section).

Returns the final state and its derivative with respect to the parameters from **one fused
kernel launch**, without recording a mesh and without a backward pass. The state `y` and the
sensitivities `S[:, k] = dy/dp_k` are integrated together as one augmented system of dimension
`D * (1 + P)`: each sensitivity column obeys `dS_k/dt = (df/dy) S_k + df/dp_k`, which is one
forward-mode tangent of `problem.f_jax`. The step-size controller looks at the state block
only, so the accepted steps are those of the plain forward solve and `S` is the exact derivative
of that discrete solution with the step sizes held fixed, the quantity the record-and-replay
gradient (`grad_closure`) differentiates. The two agree to round-off on the CPU.

```python
import jax.numpy as jnp
import gradsolve

# y0: (n, D) initial states; params: (n, P) parameters; problem: a nonstiff Problem whose
# f_jax(t, y, p) the fused-field translator accepts (see register_jax_field below).
y_final, S, attempts, status = gradsolve.solve_sensitivity(
    problem, y0, params, rtol=1e-8, atol=1e-10, device="cuda")
# y_final: (n, D); S[i, a, k] = d y_final[i, a] / d params[i, k]; attempts: accepted + rejected
# steps per trajectory; status: 0 for a finished trajectory (other rows are NaN).

# loss gradient from S with one contraction (no autodiff through the solver):
grad_params = jnp.einsum("na,nak->nk", dloss_dy_final, S)
```

| Argument | Meaning |
|---|---|
| `tableau` | `"tsit5"` (default) or `"vern7"`, as for the fused forward engines. |
| `saveat` | Output times. The first two returned arrays become `ys[n, k, D]` and `S[n, k, D, P]`. |
| `outputs` | `"device"` (default) returns JAX arrays with no host round trip; `"host"` returns NumPy arrays. |
| `split` | `False`: one launch of dimension `D * (1 + P)`. `True`: one launch of dimension `2 * D` per parameter column. Use it when `D * (1 + P)` exceeds the fused kernel's register-vector limit (64 for `tsit5`, 48 for `vern7`); the call raises `RuntimeError` on a CUDA device otherwise. |
| `device` | `None` (default): the launch runs on the device of JAX inputs, and on `"cuda"` for NumPy inputs. `"cuda"` or `"cpu"` (the same kernel on the host) name it; with JAX inputs on another device that raises `ValueError` (the inputs are not moved). |
| `order` | `None` (default): launch in the given order. A permutation of `range(n)` (from `step_order`) or `"auto"` (computed in the same call): the inputs are gathered by it before the launch and every per-trajectory output is returned in your order, bitwise equal to the unordered call. A wrong length or a non-permutation raises `ValueError`. See below. |

### `gradsolve.step_order`: sorting trajectories by cost

```python
step_order(problem, y0, params, *, rtol, atol, device=None, tableau="tsit5")
```

`device` follows the same rule as in `solve_sensitivity`.

In the fused kernel one thread integrates one trajectory and the threads of a warp advance together, so a warp
takes as long as its most expensive trajectory. `step_order` runs one float32 forward launch of the base problem
(no sensitivity block) and returns the stable argsort of accepted plus rejected steps, as an int64 array (a JAX array
when the launch returned device arrays, NumPy otherwise). Passing it as `order=` puts trajectories of similar cost
in the same warp. It costs one extra launch, so compute it once per fit and reuse it while the parameters stay in the
region where the step counts are similar. `order="auto"` computes the permutation with `step_order` on every call and
always reorders. Ordering pays only when step counts are spread out across a large ensemble (measured on an H200 at
`n = 10^6`: about 1.5-1.8x when the attempt counts vary by 30-40 %); when they are nearly uniform it loses (about
0.4-0.6x, since the gather then costs more than it saves).

```python
perm = gradsolve.step_order(problem, y0, params, rtol=1e-8, atol=1e-10)
y_final, S, attempts, status = gradsolve.solve_sensitivity(
    problem, y0, params, rtol=1e-8, atol=1e-10, order=perm)
```

The fused forward solver `gradsolve.warp.warp_ode.solve` takes the same `order=` argument, but it gathers on the host: JAX inputs
are copied to NumPy first, and at `n = 10^6` the gather costs more than the solve. For device-resident inputs use `solve_sensitivity`,
which gathers on the device.

A float32 `y0` runs the whole kernel in single precision. Sensitivities are with respect to
the parameters only (not the initial state). The same mechanism backs two gradient engines
reachable by name in `grad_closure`: `engine="fused_tangent"` (one launch) and
`engine="fused_tangent_split"` (one launch per parameter column). Both use the Verner 7
tableau, are float64 only, do not support `saveat` or `wrt` other than `"params"`, and are never
chosen by `engine="auto"` (`dispatch.FUSED_TANGENT_MAX_PARAMS` is `None`). They are meant for few parameters. On a
CUDA device the one-launch engine integrates `D * (1 + P)` states per trajectory, which must stay within 48 (the Verner 7
register-vector limit); the split engine needs `2 * D <= 48`. A larger system is refused; use a record-and-replay engine for it.

---

## `gradsolve.cuda.cuda_rodas5p`

```python
from gradsolve.cuda import cuda_rodas5p as cr

h = cr.build(f_jax, D, P, L=0, *, device="cpu", tangents=0, sources=None, src_row=4,
             cpu_threads=False, ...)        # -> Rodas5PHandle
inp = cr.prepare_device(h, y0, params, *, t0, t1, rtol, atol, dt0=None, save_times=None,
                        srctab=None, order="k", dy0=None, dparams=None, ...)   # -> dict
out = cr.run(h, inp, *, max_steps=50000, block=128)                            # -> tuple
res = cr.solve(h_or_problem, y0, params, *, rtol, atol, t0=None, t1=None, ...) # -> SolveResult
```

A stiff ensemble solver for a JAX right-hand side: one adaptive Rodas5P integration (order 5(4),
eight stages) per trajectory, one trajectory per thread. `f_jax(t, y, p)` has the same
per-trajectory signature as in the `Problem` protocol. The right-hand side, its sparse Jacobian
and the time derivative of the right-hand side are traced from `f_jax` and written out as C; the
linear solves use a sparse LU whose pattern is fixed when the kernel is built. Every kernel has a
CPU build (`device="cpu"`, which needs a C++ compiler on the PATH) and a CUDA build
(`device="cuda"`, which needs nvcc and a GPU); both are called through `jax.ffi`. The module is
not imported by `import gradsolve.cuda`; import it by name, as above. The router does not choose
it: use it directly. `examples/10_stiff_rodas5p.py` runs the calls below on the CPU build.

**`build(f_jax, D, P, L=0, *, ...)`** compiles the kernel for a right-hand side with `D` states
and `P` parameters (`L` is the length of an optional time table, 0 for none) and returns a handle.
Builds are cached on the generated source and the build options, so a repeated call is cheap.
The main keywords:

| keyword | meaning |
|---|---|
| `device` | `"cpu"` (default) or `"cuda"` |
| `sources` | turns on saves: a JAX function `sources(t, y, p, s) -> (NSRC,)`, evaluated at each save time with `s` one row of the `srctab` input (length `src_row`); `"copy"` is a test stub. The saves are computed from dense output, so the integration does not stop at the save times |
| `src_row` | length of one `srctab` row (default 4) |
| `tangents` | number `NT` of forward-sensitivity directions integrated inside the kernel (default 0: none) |
| `controller` | step-size controller, `"gradsolve"` (default) |
| `residual_check` | residual test of the LU safety check: `"componentwise"`, `"normwise"`, `"normwise_cheap"` or `"off"` (default: chosen from the right-hand side) |
| `cpu_threads` | CPU build only: run the trajectories on several host threads. The results are bitwise those of the serial build. The thread count is read at call time from `GRADSOLVE_CPU_THREADS`, else `OMP_NUM_THREADS`, else 1 |
| `precision` | `"float64"` (default) or `"float32"`; see the options added in 0.5.0 below |

`build` has further keywords for tuning and diagnostics; see its docstring.

Compiled libraries are kept in `GRADSOLVE_CUDA_CACHE` (default `~/.cache/gradsolve_cuda`). Several processes may
share one cache directory and build the same kernel at the same time. Builds print nothing; the compiler report of a
CUDA build (registers and spills per kernel) is kept in a `.buildlog` file next to the library and is also printed
when `GRADSOLVE_VERBOSE=1`.

**`prepare_device(h, y0, params, *, t0, t1, rtol, atol, dt0=None, ...)`** lays the inputs out for the
kernel with JAX operations only, so it can run inside a caller's `jax.jit` (the handle and the
keyword structure are static). `y0` is `(n, D)` and `params` is `(n, P)`, one row per trajectory.
`t0`, `t1`, `dt0`, `rtol` and `atol` are scalars or `(n,)` arrays; `dt0` defaults to
`(t1 - t0) / 100`. A kernel with saves also takes `save_times` (`(NSAVE,)`, or `(G, NSAVE)` for
`G` groups of trajectories chosen by `group`, each row non-decreasing) and `srctab` (`(G, NSAVE,
src_row)` or `(G, NSAVE * src_row)`). A kernel built with `tangents=NT` takes the seeds `dy0`
`(NT, n, D)` and `dparams` `(NT, n, P)` (a missing seed is zero). `order="k"` (default) integrates
the trajectories sorted by `params[:, 0]`, which balances the work; `order=None` keeps the caller's
order. The outputs of `run` are always in the caller's order. `cr.prepare` is the same call for NumPy
inputs, with the arrays placed on the handle's device.

**`run(h, inputs, *, max_steps=50000, block=128)`** calls the kernel and returns JAX arrays on the
device, with no host transfer. `max_steps` counts attempted steps; `block` is the CUDA block size.
`run` can be jitted. The tuple, in this order (the entries that do not apply to the build are absent):

| output | shape | present when |
|---|---|---|
| `yf` | `(D, n)` | always: the final state, one column per trajectory |
| `n_acc`, `n_rej` | `(n,)` | always: accepted and rejected steps |
| `status` | `(n,)` | always: 0 reached `t1`; 1 `max_steps` attempts exhausted; 2 step size underflow; 3 reached `t1` with a non-finite state; 4 a save time outside `[t0, t1]` |
| `S` | `(n, NSAVE, NSRC)` | the build has `sources` |
| `dyf` | `(NT, n, D)` | `tangents=NT`: the tangent of the final state along each direction |
| `dS` | `(NT, n, NSAVE, NSRC)` | `tangents` and `sources` |
| `tstatus` | `(NT, n)` | `tangents=NT`: 0 ok; 1 a tangent solve failed the residual test; 2 a non-finite tangent |

**`solve(handle_or_problem, y0, params, *, rtol, atol, t0=None, t1=None, ...)`** is the host-array
convenience call: it runs `prepare` and `run` and returns a `SolveResult` with `y_final` `(n, D)`,
`accepted_steps`, `rejected_steps` and `status`, plus `sources` `(n, NSAVE, NSRC)` when the build
has saves. The first argument is a handle from `build`, or a `Problem` (the kernel is then built
from `problem.f_jax`, with `t0` and `t1` defaulting to the problem's). With `check=True` (default) a
nonzero status raises `RuntimeError` naming the trajectories. `solve` does not return the tangent
outputs of a `tangents=NT` build: use `prepare_device` and `run` for those.

### What is differentiable

- There is no reverse-mode gradient. `cuda_rodas5p` registers no `jax.grad`, `jax.jvp` or
  `custom_vjp` rule on its calls, so differentiating through `prepare_device` and `run` with JAX
  raises. For a reverse-mode gradient of a stiff ensemble use `rodas5p_replay` or the fused
  `warp_rosenbrock` through `grad_closure`.
- Forward sensitivities are computed inside the kernel when the build has `tangents=NT`. The caller
  passes `NT` seed directions to `prepare_device`, and `run` returns the tangent of the final state
  and of the saves along each direction. The tangents integrate the variational equations on the
  primal solution's own steps; the tangent is not part of the step-size error norm.
- A right-hand side that contains `custom_jvp` or `custom_vjp` calls is refused in a tangent build;
  a build without tangents uses the primal body of such a call and warns.

### Limits

- If the right-hand side is only continuous in `t`, for example a table with linear interpolation,
  the error estimate is not reliable across a kink and the step sequence near it depends on
  rounding. The result can miss the requested tolerance, and the CPU and CUDA builds can end
  further apart than the tolerance. When the result must meet the tolerance, stop the integration
  at the kink times and restart from there.
- `cpu_threads` is an option of the CPU build; asking for it with `device="cuda"` raises.
- The kernel is for stiff problems. For a non-stiff right-hand side use the Tsit5 engines.

## `gradsolve.solvers.rodas5p_saveat.rodas5p_solve_saveat`

```python
from gradsolve.solvers.rodas5p_saveat import rodas5p_solve_saveat

r = rodas5p_solve_saveat(f, t0, y0, ts, p, rtol=1e-6, atol=1e-10)
r.ys            # the solution at the save times ts, shape (len(ts), D)
r.n_accepted, r.n_rejected, r.status   # status 0: reached ts[-1]; 1: max_steps used first; 2: step size underflow
r = rodas5p_solve_saveat(f, t0, y0, ts, p, rtol=1e-6, atol=1e-10, start_restart=True)   # stiff, fast initial transient
```

One trajectory of adaptive Rodas5P in a `lax.while_loop`, with the solution written at the save times from Rodas5P's
order-4 continuous extension. Every input may be traced, so the call runs inside `jit`, under `vmap` (each lane with its
own start time, parameters and tolerances) and under `jax.jvp` / `jax.jacfwd`. The derivatives are those of the solution
on the accepted steps, with the step sizes held fixed, as in the record-and-replay engines. `jax.grad` does not pass through the loop: for reverse-mode derivatives use the
record-and-replay engine `rodas5p_replay`. The step-size controller is that of the `rodas5p_replay` recorder: with
`solve_w=None` and the default gains the two take the same steps.

| keyword | meaning |
|---|---|
| `rtol`, `atol` | tolerances of the error test, scalars or per component |
| `norm_idx` | components in the error norm (root mean square of the scaled error); all by default |
| `dt0` | first trial step (default `(ts[-1] - t0) / 100`) |
| `max_steps` | maximum number of step attempts (default 16384) |
| `beta1`, `beta2` | controller gains: an accepted step scales the step size by `0.9 * err**(-beta1) * err_prev**beta2`, clipped to [0.2, 5] (default 0.2, 0) |
| `jac` | df/dy as `jac(t, y, p)` or a matrix, instead of automatic differentiation |
| `solve_w` | solver of the step matrix W: default `lu_solve_w` (one LU factorization per step); `None` solves each stage separately |
| `save_fn` | `save_fn(t, y)`: what is stored at each save time instead of the full state |

The single step with the same hooks is `gradsolve.solvers.rodas5p_step.rodas5p_stages_and_error(f, t, y, dt, p, *, jac=None, solve_w=None)`,
which returns the new state, the embedded error estimate and the continuous-extension coefficients from one evaluation of
the stages.

## Options of `cuda_rodas5p` added in 0.5.0, and the one-launch modules

Everything in this section is opt-in. With every option left at its default, a `cuda_rodas5p` build is the
0.4.0 build and gives the same results. The options are keywords of `build`; the calls that read inputs
(`prepare_device`, `run`) take the same arguments as above, except where noted. All CPU builds run on a
laptop; the CUDA builds need nvcc and a GPU. Each option below is also described in the docstring of `build`.

| keyword | default | what it does |
|---|---|---|
| `layout` | `"thread"` | `"warp"` runs one warp per trajectory instead of one thread. For small batches, where a GPU has fewer trajectories than threads. |
| `warp_field` | `"matvec"` | With `layout="warp"`: how the stage field is evaluated. `"matvec"` forms J(t_i) Y_i (for tangents also J(t_i) dY_i + dJ(t_i) Y_i) and needs a right-hand side that is linear in `y`, checked at build; `"code"` runs the generated right-hand side on one lane, accepts any right-hand side and reproduces the per-thread build bit for bit on the CPU build. |
| `precision` | `"float64"` | `"float32"` runs the whole kernel in single precision. |
| `src_dtype` | `"float64"` | `"float32"` stores the saves `S` (and, in a tangent build, `dS`) as float32; the arithmetic stays float64. |
| `fuse_start` | `False` | Evaluate the right-hand side, its Jacobian and its time derivative at the step start in one generated function. Forward and tangent builds. Results equal the default build bit for bit on the CPU. Useful when the right-hand side is dominated by library calls such as `exp` and `log`. |
| `tan_check` | `"componentwise"` | Tangent builds: which tangent stage solves get a residual test. `"last"` tests stage 8 only; `"off"` tests none, so `tstatus` can no longer report a failed tangent solve (code 1). |
| `tan_field` | `"code"` | Tangent builds: `"matvec"` forms the tangent stage field as J(t_i) dY_i + dJ(t_i) Y_i, once per distinct stage time. Needs a right-hand side linear in `y`, checked at build; differs from the default at round-off. |
| `tan_late` | `False` | Tangent builds: each tangent direction starts at its own time (below). |
| `tan_precision` | `"float64"` | Tangent builds: the tangent arithmetic in float32 (below). |
| `stage_accum` | `None` | `"running"` forms the Rodas5P stage combinations incrementally: each stage reads the earlier stage vectors once, and stages 7 and 8 and the new state are built from the previous partial sum. Same terms in another order of summation, so the results differ from the default at round-off. Per-thread builds only (no `layout="warp"`). |
| `norm_window` | `None` | Extra states in the step-error norm with a time weight (below). |

### `tan_late`: per-direction start times

```python
h = cr.build(f_jax, D, P, 0, tangents=NT, tan_late=True)
inp = cr.prepare_device(h, y0, params, t0=0.0, t1=5.0, rtol=1e-8, atol=1e-12,
                        dy0=dy0, dparams=dparams,
                        tan_start=jnp.array([-jnp.inf, 1.0]))     # (NT,) or (NT, n)
```

With `tan_late=True`, `prepare_device` takes `tan_start`, a conformal time per direction (shape `(NT,)` or
`(NT, n)`; default `-inf`, which starts every direction at `t0`). On an accepted step that ends at or before its
start time, a direction skips its tangent step and its state tangent stays zero, so `dy0` of that direction is not
used. The saves of such steps still carry the moving-save, table and parameter terms of the source tangent. The
primal solution (`yf`, the step counts, `S`) is bit for bit that of the build without the option; with every start
at `-inf` the tangents are too. Use it when a sensitivity is known to vanish before some time and the tangent work
before that time is wasted. Per-thread tangent builds only; `shared_primal` is allowed.

### `tan_precision`: tangent arithmetic in float32

```python
h = cr.build(f_jax, D, P, 0, tangents=NT, tan_check="off", tan_precision="float32_dt64")
```

For per-thread tangent builds with `tan_check="off"`. The tangent arithmetic (the tangent pieces, the stage solves on a
float32 copy of the LU factors, the dense tangent output and the source tangents) runs in float32. The primal solution,
its LU and every input and output stay float64, so the step sequence is the float64 one. The values:

- `"float64"` (default): everything in double.
- `"float32"`: all tangent pieces in float32.
- `"float32_dt64"`: as `"float32"`, but the time-derivative piece of the right-hand side (one call per tangent step)
  stays in double. Use it when that piece overflows or loses range in float32, for example when the right-hand side
  contains a factor such as a^-6 at small `a`.
- `"mixed"`: every tangent piece in double and the rest as in `"float32"`.

Expect float32 accuracy in `dyf` and `dS`; compare with the float64 build on your problem before relying on them.
The step counts and `yf` are those of the float64 build.

### `precision="float32"`: the whole kernel in single precision

```python
h = cr.build(f_jax, D, P, 0, precision="float32", tangents=NT, tan_check="off")
```

The kernel, its LU, the inputs and the outputs run in single precision (`yf`, `S` and `dS` come back as float32;
`run` casts the prepared float64 inputs on the device). It is for work that tolerates float32 accuracy and wants the
throughput of single precision. Tolerances tighter than float32 round-off cannot be met: the residual test of the
LU safety check uses a float32 tolerance. Available for forward builds and, since 0.5.0, for per-thread tangent builds,
which then need `tan_check="off"`, the default `tan_precision` (the tangent arithmetic follows the build), no
`tan_late` and no warp layout. Refused with `record`, `replay`, `trace`, `mutate`, `shared_primal` and `src_dtype="float32"`.

### `norm_window`: extra states in the error norm

```python
h = cr.build(f_jax, D, P, 0, controller="gravitax", norm_idx=[0, 1],
             norm_window=([2, 3], 1.0, 2.0))        # (idx, T, n[, w])
```

`norm_window=(idx, T, n[, w])` adds the states `idx` (which must lie outside `norm_idx`) to the step-error norm with
the weight 1 / (1 + (t / T)^n), where `t` is the start time of the attempt. `n = 0` is a hard cut: weight 1 before
`T` and 0 from `T` on. The optional `w` is an `atol` weight per window state (default 1). The divisor of the norm is
unchanged, so the states in `norm_idx` are controlled as without the window. It needs `controller="gravitax"` and an
explicit `norm_idx`. Use it to let a state that matters at early times steer the step size, and to release it later.

### `gradsolve.cuda.onelaunch`: two or three phases in one kernel launch

```python
from gradsolve.cuda import onelaunch as ol

h = ol.build_onelaunch_tan(h1, h2, remap)          # h1, h2: tangent builds (see below)
inp = h.prepare(y0, params, t0=0.0, t_switch=1.0, t_end=2.0, rtol=1e-8, atol=1e-12,
                save_times=ts, srctab=srctab, live=live, dy0=dy0, dparams=dparams)
out = h.run(inp)       # dict: S, dS, yf, dyf, y20, dy20, n_acc1/2, n_rej1/2, status1/2, tstatus1/2
```

Some problems change their equations at a time that depends on the trajectory: phase 1 with one system up to a
switch time `t1 = min(t_switch, t_end)`, a map `remap` of the state, then phase 2 with a second system up to
`t_end`. Run as separate launches, the slowest trajectory of each phase adds to the total. The one-launch builders
compose the phase builds into one kernel in which each trajectory runs its phases back to back. The results of every
phase equal those of the separate launches; the only difference is the round-off of `remap`, which is traced from a
JAX function and evaluated in the kernel.

| function | phases | notes |
|---|---|---|
| `build_onelaunch(h1, h2, remap)` | two, forward | Builds with `sources=` and `live=True`; both per-thread float64, both per-thread float32, or both `layout="warp"`. `prepare(..., t_stop2=)` ends phase 2 early. |
| `build_onelaunch_tan(h1, h2, remap)` | two, with forward sensitivities | One thread per (trajectory, direction). Per-thread tangent builds with the same `NT`, `P`, `L`, `src_row` and number of sources, `sources=` and `live=True`; float64 primal, or both builds `precision="float32"`. `tan_precision`, `fuse_start`, `tan_check` and `lu_reciprocal` may differ between the phases; `shared_primal` and `tan_late` are not allowed. The remap is differentiated in the kernel; `prepare` takes `dt1` and `dt_end` (end-time tangents) as the separate calls do. |
| `build_onelaunch_tan3(h1, h2, h3, remap, sel)` | three, with sensitivities | As above, plus a third build that starts from the entries `sel` of phase 2's end state and tangent (an index selection, so no remap), at `t2 = max(t1, min(t_stop2, t_end))`. Phase 3 does not run where `t2 = t_end`. `prepare` takes `t_stop2`, `srctab3` and `dsrctab3` (the save rows of phase 3). |

The saves belong to the phase in which they fall: phase 1 owns `t_save <= t1`, phase 2 the next ones, and so on. Phase 2
(and 3) does not run when a trajectory does not switch (`status2 = -1`) or when an earlier phase failed (`status2 = -2`;
its live saves are NaN, its dead saves 0).

`onelaunch.TAN_START_AFTER_SAVES` is a constant, `True`, that records the behaviour of the tangent builders when some
saves lie before `t0`. Phase 1 then writes NaN (live saves) or 0 (dead saves) for them, as a separate launch would, and
returns status 4. The tangent one-launch kernels continue with phase 2 after a phase-1 status of 0 **or** 4. In phase 1,
whose save window ends at `t1`, status 4 can only mean saves before `t0`. Use it when an earlier launch of your own owns
the early saves and the one launch starts after them. It is not a switch.

The builders take `extra_flags` (appended to the nvcc command, ignored on the CPU) and `fmad` as `cuda_rodas5p.build`
does, and cache on the generated source. They give forward sensitivities only, as `cuda_rodas5p` does; there is no reverse mode.

### `gradsolve.cuda.parlaunch`: several warp builds in one launch

```python
from gradsolve.cuda import parlaunch as pl

hp = pl.build_parallel([h_a, h_b])      # builds with layout="warp", float64, forward, no saves, same P and L
```

`build_parallel(hs)` runs K warp builds on K disjoint sets of trajectories in one launch, so that the slowest
trajectory of each set overlaps the others instead of adding to them. Warp `w` takes trajectory `w - off[k]` of build
`k`. `hp.run([inputs_a, inputs_b])` takes one `prepare_device` dictionary per build, and every trajectory's state, step
counts and status equal those of its build's own launch. `build_chain(hs)` composes the same kind of builds as
consecutive phases of one trajectory: phase `k` runs where `act[k, node]`, the state is handed on by an in-kernel gather
(`ChainHandle.gather_table`), and each phase ends at `t1 = min(max(rule[k, node], t (1 + 1e-9)), tend)` with the first
step `dt0` taken from the previous phase's mean step. Its `run` takes the inputs of all phases as arrays (see its
docstring). Both are opt-in modules; nothing in `cuda_rodas5p` changes when they are not used.

### Per-call overhead

Outside a trace, `run()` and `prepare_device()` execute as one cached compiled function each instead of many small XLA
calls. The outputs are bit for bit those of the previous path; there is nothing to enable.

---

## The `Problem` protocol

```python
class Problem(Protocol):
    name: str
    dim: int
    t0: float
    t1: float

    @property
    def is_stiff(self) -> bool: ...

    def f_jax(self, t: float, y: Any, params: Any) -> Any: ...
```

Structural (duck-typed), defined in `gradsolve/base.py`. `gradsolve` reads only these six
members off a problem object — `dim` is the state dimension (drives the register-limit
routing decision), `t0`/`t1` the integration horizon, `is_stiff` selects explicit vs.
implicit engines, and `f_jax(t, y, params)` is the JAX-traceable right-hand side mapping one
trajectory's state `y` of shape `(dim,)` and its parameters `params` of shape `(P,)` to `dy/dt`
(gradsolve vmaps it over the ensemble). Any object exposing these — a plain class, as in the
quickstart, or a richer dataclass that additionally carries reference solutions, batch
constructors or a right-hand side for another framework — satisfies the protocol with no
inheritance required. Everything beyond the six members is the caller's concern, not the
library's.

## `SolveResult`

```python
@dataclass
class SolveResult:
    y_final: np.ndarray                 # (n, dim)
    accepted_steps: np.ndarray = ...    # (n,), int64
    rejected_steps: np.ndarray = ...    # (n,), int64
    solver: str = ""
    y_saved: np.ndarray | None = None   # (n, k, dim); None unless saveat was passed
    ts_saved: np.ndarray | None = None  # (k,), the echoed output times
    route: Route | None = None          # the Route record, set by gradsolve.solve
```

Defined in `gradsolve/base.py`. `y_final` is the final state per trajectory. `accepted_steps`
/ `rejected_steps` carry the per-trajectory step counts needed for warp-divergence metrics
(the step-count dispersion across a batch): adaptive engines (diffrax, the Warp kernels)
report the true measured counts; fixed-step scan engines (`fixed_step_tsit5`,
`fixed_step_imex`) report the constant configured step count repeated `n` times for
`accepted_steps` and zeros for `rejected_steps` — by contract, never left empty. The
length-0 default (`np.empty(0)`) is reserved for a backend whose API genuinely exposes no
step counts. `solver` is the canonical engine key that `solve` resolved to (see above).
`y_saved` holds the states at the requested times and `ts_saved` echoes those times; both are
`None` unless `saveat` was passed (see the `saveat` section). `route` is the `Route` record
(`requested`, `actual`, `reason`) described under `.route` above; `gradsolve.solve` sets it,
and it is `None` on a result built by an engine's own `solve`.

---

## The engine registry

`gradsolve.api.ENGINE_REGISTRY` maps each canonical engine name to an `EngineSpec(name,
supports, solve, reverse)`. `supports(problem) -> bool` and `solve(problem, y0, params, *,
rtol, atol, device) -> SolveResult` are required; `reverse` is the optional closure factory
`grad_closure` calls (`None` means the engine is forward-only). The registered keys:

| Engine | Module | Stiff? | Reverse? | What it is |
|---|---|---|---|---|
| `fixed_step_tsit5` | `gradsolve/solvers/fixed_step_tsit5.py` | non-stiff only | yes (native `lax.scan`) | Classical 7-stage Tsit5 (Tsitouras 2011), run as a *fixed* number of steps (`DEFAULT_N_STEPS = 10_000`) inside one `jax.lax.scan`, `vmap`'d over the batch. Every trajectory takes the same number of steps, so there is no warp divergence, and it is reverse-mode differentiable by construction, but it accepts `rtol`/`atol` without honouring them — explicit `engine=` only; `choose_engine`'s auto route for `dim > 64` is `diffrax` (forward) / `tsit5_replay` (gradient), which do honour them. |
| `fixed_step_imex` | `gradsolve/solvers/fixed_step_imex.py` | stiff and non-stiff | yes (native `lax.scan`) | Fixed-step, order-1 linearly-implicit (Rosenbrock-)Euler: per step solves `(I - h J) dy = h f(t, y)` with `J = df/dy`. A first-order stand-in for an IMEX scheme (accuracy from step count, not order). L-stable, so it survives stiff problems where dense-Jacobian JAX solvers OOM at high dimension, but likewise accepts `rtol`/`atol` without honouring them — explicit `engine=` only; `choose_engine`'s auto route for stiff + high-dimension is `diffrax` (forward) / `rodas5p_replay` (gradient). |
| `diffrax` | `gradsolve/solvers/diffrax_fallback.py` | routes automatically (`Kvaerno5` if stiff, else `Tsit5`) | yes (`RecursiveCheckpointAdjoint`) | Universal catch-all wrapping `jax.vmap(diffrax.diffeqsolve(...))`. The forward-only general engine `choose_engine` names for `dim > 64` and `api._fallback` uses for any forward request the fused kernels cannot serve (when installed), and the reference reverse-mode engine (adaptive, `RecursiveCheckpointAdjoint`), reachable for gradients by explicit `engine="diffrax"` only. |
| `tsit5_replay` | `gradsolve/solvers/tsit5_replay.py` | non-stiff | yes (record-and-replay `lax.scan`) | The reference record-and-replay reverse-mode engine for an arbitrary non-stiff right-hand side. It records the accepted adaptive Tsit5 step mesh once, at the current parameters (numpy host loop on a small CPU ensemble, or a batched JAX `while_loop` on a GPU or for `n >= 32`; see the recorder note above), then replays it as a fixed-length `jax.lax.scan` that is reverse-differentiable through the user's own `f_jax` — no custom kernel, any RHS. `choose_engine`'s general non-stiff route for the gradient at `dim > 64`, and the forward general engine when `diffrax` is not installed. float64 only. |
| `rodas5p_replay` | `gradsolve/solvers/rodas5p_replay.py` | stiff | yes (record-and-replay `lax.scan`, including the per-step Jacobian) | The stiff high-order sibling of `tsit5_replay`. It records the accepted adaptive Rodas5P mesh once (jitted host loop or batched JAX `while_loop`, chosen as for `tsit5_replay`; the Rosenbrock step needs a traceable Jacobian, so the host recorder is jitted rather than plain numpy), then replays it as a fixed-length `lax.scan`, reverse-differentiable including through the per-step automatic-differentiation Jacobian. `choose_engine`'s general stiff route for the gradient at high dimension, and the general stiff forward engine when `diffrax` is absent. float64 only. |
| `vern7_replay` | `gradsolve/solvers/vern7_replay.py` | non-stiff | yes (record-and-replay `lax.scan`) | The high-order sibling of `tsit5_replay`: it records the accepted adaptive Vern7 mesh and replays it as a fixed-length `lax.scan`. Override-only (reachable by `engine="vern7_replay"`), never an `"auto"`/`choose_engine` target. float64 only. |
| `warp_ode` | `gradsolve/warp/warp_ode.py` | non-stiff | via `warp_replay` (not directly) | Fused adaptive Tsit5 as one NVIDIA Warp CUDA kernel launch, one thread per trajectory (forward + record only, float32/float64). Needs `nvcc`/Warp and a registered analytic field (`lorenz`, `vdp`, `linear_ladder_<D>`, `lorenz96_<d>`); `supports()` is `False` without them, in which case callers fall back to `diffrax`/`tsit5_replay`. Registered fields cap the per-thread state vector at `dim ≤ 64` (`dispatch.NVAR_CEILING`) — above that, register spill makes the fused kernel slower than the general path. |
| `warp_rosenbrock` | `gradsolve/warp/warp_rosenbrock.py` | stiff | via record-and-replay (`_reverse_for`) | The stiff sibling of `warp_ode`: a fused, linearly-implicit Rosenbrock23 kernel with an in-kernel analytic Jacobian and LU solve per stage, one thread per trajectory. Registered fields: `robertson`, `hires`, and any registered `linstiff_*` constant-matrix field. Low-NVAR design point (register footprint is `O(dim²)`, tighter than `warp_ode`'s `O(dim)`). |
| `cuda_tsit5` | `gradsolve/cuda/cuda_tsit5.py` | non-stiff | **no** (forward-only by design) | A hand-written CUDA Tsit5 kernel exposed via `jax.ffi`, holding the whole integration in registers: the fast forward-only engine. No reverse path exists (keeping the state in registers is what makes it fast, and that layout does not admit an adjoint), so `grad_closure(engine="cuda_tsit5")` raises `ValueError` once `supports(problem)` is `True` (a registered field on a machine with CUDA). On a problem it doesn't support (no CUDA, or an unregistered field), it reroutes instead; see `.route`. |
| `cuda_rosenbrock23` | `gradsolve/cuda/cuda_rosenbrock23.py` | stiff | **no** (forward-only by design) | The stiff analogue of `cuda_tsit5`: a hand-written CUDA forward-only fused adaptive Rosenbrock23 kernel exposed via `jax.ffi`, one thread per trajectory with an in-kernel analytic Jacobian and a single per-step LU factorisation reused across the three stage solves. Override-only and **disabled by default** (`dispatch.CUDA_ROSENBROCK23_ENABLED = False`), so the stiff, low-dimensional, forward case still routes to `warp_rosenbrock`; it is reachable only by name (`engine="cuda_rosenbrock23"`). No reverse path exists, so `grad_closure(engine="cuda_rosenbrock23")` raises; the reverse stiff engine stays `rodas5p_replay`/`warp_rosenbrock`. |
| `fused_rosenbrock_backward` | `gradsolve/warp/fused_backward.py` | stiff | yes (genuine fused-kernel `wp.Tape` backward) | Override-only (never an `"auto"`/`choose_engine` target): forward delegates to `warp_rosenbrock.solve`; the reverse pass is the *genuine* single-kernel fused Warp Rosenbrock backward (`jax.custom_vjp`-style, via `wp.Tape`), rather than the record-and-replay scan. Kept as an explicit opt-in because it is sensitive to conditioning and roughly on par with the record-and-replay path. |
| `fused_tangent` | `gradsolve/warp/forward_sensitivity.py` | non-stiff | yes (forward sensitivities, `jax.custom_vjp`) | Override-only (never an `"auto"`/`choose_engine` target): forward is the fused Verner 7 solve; the gradient integrates the state and its parameter derivatives in one augmented fused launch and contracts them with the output cotangent. Needs a registered or translatable field with `D * (1 + P)` within the register-vector limit. float64 only, parameters only (see `solve_sensitivity`). |
| `fused_tangent_split` | `gradsolve/warp/forward_sensitivity.py` | non-stiff | yes (forward sensitivities, `jax.custom_vjp`) | As `fused_tangent`, with one augmented launch of dimension `2 * D` per parameter column: more launches, fewer registers per thread. |

`warp_replay` appears in the tables above and in `choose_engine`'s return values but is
**not** a key in `ENGINE_REGISTRY` — by design. It has no independent forward solve; it is
the record-and-replay reverse routing target whose forward is `warp_ode` and whose helpers
(`make_replay_closure`, `make_rosenbrock_replay_closure`, `replay_solve_jax`) live in
`gradsolve/warp/warp_replay.py`. `grad_closure` special-cases it directly.

### How routing decides

```python
def choose_engine(
    dim: int,
    stiff: bool,
    need_grad: bool,
    *,
    batch_n: int | None = None,
    accuracy_target: float | None = None,
    stiff_fused_enabled: bool | None = None,
    cuda_tsit5_enabled: bool | None = None,
    cuda_rosenbrock23_enabled: bool | None = None,
) -> str
```

`gradsolve.dispatch.choose_engine` is a pure function (no side effects, never raises) mapping
the workload's three salient axes — state dimension, stiffness, and whether a gradient is
needed — to the engine that is faster for that case. Both `solve` and
`grad_closure` call it under `engine="auto"`. The auditable list of rows it implements is
`gradsolve.dispatch.DECISION_MAP`, one dict per `(dim, stiff, need_grad)` case with an
`evidence` string giving the rationale for that routing; a test asserts `choose_engine` agrees
with `DECISION_MAP` on every row. Three module constants control whether a fused GPU engine
is actually routed to: `STIFF_FUSED_ENABLED` (gates `warp_rosenbrock`, `True` by default),
`CUDA_TSIT5_ENABLED` (gates `cuda_tsit5`, `True`) and `CUDA_ROSENBROCK23_ENABLED` (gates
`cuda_rosenbrock23`, `False`); each is overridable per call via `stiff_fused_enabled=`,
`cuda_tsit5_enabled=` and `cuda_rosenbrock23_enabled=` for testing without mutating module
state.

```python
from gradsolve.dispatch import choose_engine

choose_engine(dim=3, stiff=False, need_grad=False)   # -> "cuda_tsit5"  (dim <= 16, forward-only)
choose_engine(dim=3, stiff=False, need_grad=True)    # -> "warp_replay" (needs a gradient)
choose_engine(dim=1000, stiff=True, need_grad=True)  # -> "rodas5p_replay" (dim > 64)
```

A second pure function, `choose_remat(dim, stiff, *, batch_n=None) -> bool`, decides
whether `grad_closure` wraps the replay scan in `jax.checkpoint` (see the `remat`
discussion above); `grad_closure`'s default `remat=None` calls it automatically.

---

## Runnable examples

`examples/00_standalone.py` and `examples/03_engine_routing.py` depend only on `gradsolve`
and print `OK` on a clean CPU checkout (install as in the
[install section](quickstart.md#install)):

```bash
python examples/00_standalone.py   # your own RHS, no extra dependencies: forward + reverse (FD-checked)
python examples/03_engine_routing.py  # inspect choose_engine's routing table across (dim, stiff, grad)
```

The full set of tutorials (`examples/00`–`10`) build on the same two entry points against a range
of registered problems and the fused reverse path; `examples/README.md` is the full index.
