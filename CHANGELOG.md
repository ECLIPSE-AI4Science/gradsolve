# Changelog

All notable changes to gradsolve (Python package `gradsolve`) are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/), and the project adheres to
[Semantic Versioning](https://semver.org/). Newest first; dates are ISO (YYYY-MM-DD).

This file records user-facing library changes per release. Releases before 0.2.1 predate the
public repository; their entries are kept for reference.

## [0.7.0] - 2026-12-15

### Added
- `gradsolve.solve_sensitivity(problem, y0, params, *, rtol, atol, device=None, tableau="tsit5", saveat=None,
  outputs="device", split=False)`: the final state and its derivative with respect to the parameters from one fused
  explicit kernel launch (the state and its sensitivities are integrated as one augmented system, with the step-size
  controller acting on the state block only). Returns `(y_final, S, attempts, status)`, or the dense forms with `saveat`;
  `outputs="device"` returns JAX arrays with no host round trip; `split=True` runs one launch per parameter column when
  the augmented dimension exceeds the register-vector limit.
- `gradsolve.step_order(problem, y0, params, *, rtol, atol, device=None, tableau="tsit5")` and the opt-in `order=`
  argument of `solve_sensitivity`: ordering the trajectories by step count before a fused launch puts trajectories of
  similar cost in the same warp. `step_order` runs one float32 forward launch and returns a stable argsort of the step
  counts (compute it once per fit and reuse it); `order=<permutation>` or `order="auto"` gathers the inputs by it and
  returns every per-trajectory output in the caller's order, bitwise equal to the unordered call. The default
  (`order=None`) is unchanged.
- `grad_closure` engines `"fused_tangent"` and `"fused_tangent_split"`: the gradient of the final state with respect to
  the parameters from those forward sensitivities. They are reachable by name only; automatic routing is unchanged.
- The fused explicit launch accepts device-resident `y0` and `params` (JAX arrays, no host copy) and can return device arrays.
- `cuda_rodas5p.build(..., source_only=True)` returns the generated program (`.source`, `.key`) without compiling it.

### Changed
- `solve()` routes a stiff problem with at most 8 states to `cuda_rodas5p` on a CUDA device when the requested `rtol` is
  `1e-5` or tighter (the fastest fused solver there at matched accuracy). Looser tolerances, larger systems, gradients
  and the CPU keep their routes, and a right-hand side the CUDA translator cannot handle falls back to them.
- `solve_sensitivity`, `step_order` and the fused explicit launch take `device=None` by default: the launch runs on the
  device of JAX inputs, and on the previous default device for NumPy inputs. An explicit `device` that disagrees with the
  device of JAX inputs now raises `ValueError` instead of being ignored.
- Adaptive Rodas5P (`record_rodas5p` with either recorder, and `rodas5p_solve_saveat`): when an attempt before a trajectory's
  first accepted step is non-finite, the next step size is the standard initial-step estimate of Hairer, Norsett and Wanner
  at the current state, used once per trajectory, instead of the fixed shrink. Keyword `start_restart`: default True for
  `record_rodas5p`, default False for `rodas5p_solve_saveat` (False reproduces the previous output exactly). Trajectories without such an attempt are unchanged.
- `cuda_rodas5p.build` takes `start_restart` (default `False`, the generated source is then unchanged). With `True`, a
  trajectory whose attempt before the first accepted step is not finite gets one restart at the initial-step estimate of
  Hairer, Norsett and Wanner (Solving ODEs I, II.4); later non-finite attempts keep the bounded shrink. It needs the
  gradsolve controller, the per-thread layout, no tangents and no record / replay builds. `cuda_rodas5p.solve` given a
  problem builds with it where supported.
- Tsit5 save times now use the continuous extension by default; `saveat_dense=False` restores the 0.6.x re-step saves.
  On the Tsit5 lanes (`warp_ode`, `warp_replay`, `tsit5_replay`, and `solve_sensitivity` with `tableau="tsit5"`) the
  state at a requested time is the accepted step's order-4 continuous extension (Tsitouras 2011), evaluated from the
  step's stage vectors, instead of one extra solver step from the step's left node. Saved values therefore change at the
  scale of the tolerance against 0.6.x; final states, step counts and the recorded mesh do not change. `saveat_dense`
  of `solve`, `grad_closure` and `solve_sensitivity` now defaults to `None` (each lane's own rule): `True` asks for
  the continuous extension and is accepted on the Tsit5 lanes and `rodas5p_replay`; `False` re-steps on every lane.
  The other lanes (`rodas5p_replay` by default, the Verner 7 lanes, `warp_rosenbrock`) are unchanged.
  On GPUs, results without saves from the fused Tsit5 kernels (`warp_ode`, the `warp_replay` record, `solve_sensitivity`)
  may also differ from 0.6.x at round-off, because the compiled kernel now carries the continuous extension; accepted and
  rejected step counts are unchanged.

### Fixed
- A non-finite explicit trial step now counts as a rejection instead of exhausting `max_steps`. On a field that
  returns `inf` or `NaN` on an overshooting trial step (for example an exponential that overflows outside the region
  the solution stays in), the trajectory failed with "exhausted max_steps" although a smaller step would succeed: the
  device recorder behind `tsit5_replay` and `vern7_replay` stopped at the first such trial, and their host recorders
  (used below 32 trajectories on the CPU), the fused Warp Tsit5 and Verner 7 kernels (`warp_ode`, `warp_vern7`, the
  record step of `warp_replay`, `solve_sensitivity`, the `fused_tangent` engines, `step_order`) and the CUDA kernels
  of `cuda_tsit5` and `cuda_rosenbrock23` grew the step on the NaN error estimate. All of them now shrink the step by
  the minimum factor 0.2 and continue, as the Rosenbrock and Rodas5P solvers already did; a field that stays non-finite
  still stops at `max_steps`. Steps with a finite error estimate are unchanged.
- `grad_closure` with the `fused_tangent` engines on a GPU refuses an augmented system above the register-vector limit
  with a `ValueError` that names the limit, at construction; before, the error came from inside a host callback.
- `register_jax_field` and the field and Jacobian translators broadcast operands of different shapes by the NumPy rules.
  Two operands with the same number of elements but different shapes, such as `(n, 1)` and `(1, n)`, are now broadcast
  to `(n, n)` instead of being paired element by element, and a right-hand side such as `-(1 + y[2]**2) * y` now
  translates for the stiff kernels.

## [0.6.1] - 2026-12-12

### Added
- `gradsolve.cuda.onelaunch.build_onelaunch_tan` accepts two `layout="warp"` float64 tangent builds: one warp per trajectory carries the
  solution and every tangent direction through both phases, with the remap and its derivative computed on the lanes between them. Inputs,
  outputs and `run()` are those of the per-thread tangent one launch; the default block is one warp.
- `run(..., tol2=1.0)` of the forward and of the tangent one launch: the second phase runs at `rtol` and `atol` times `tol2` (finite and
  positive; a ValueError otherwise). `tol2=1.0` changes no result.
- `gradsolve.cuda.tan_hybrid.build_hybrid` (CUDA): a per-thread tangent build and its `layout="warp"` twin in one launch, the chosen
  trajectories on the warp layout and the others per thread; each trajectory runs its own build's code.

### Changed
- Tangent builds with `layout="warp"` accept `tan_check` ("componentwise", the default; "last"; "off"), as per-thread tangent builds do.
  "last" and "off" drop the residual test of the tangent stage solves on the other stages; the test only sets the tangent status, so
  solutions and tangents are unchanged. The default build is unchanged.

### Fixed
- The field and Jacobian translators (`register_jax_field`, `jaxpr_to_warp_field`, `jaxpr_to_warp_jacobian`) reuse a cached
  translation only for the same function object. Before, a function created after another one was collected could receive the
  earlier function's translation.

## [0.6.0] - 2026-12-11

### Added
- `gradsolve.solvers.rodas5p_saveat.rodas5p_solve_saveat`: adaptive Rodas5P with output at given save times that runs
  inside `jit`, `vmap` and forward-mode derivatives (start time, save times, parameters and tolerances may be traced),
  with the step-size controller of the `rodas5p_replay` recorder, a reduced output per save time (`save_fn`) and the step
  hooks below. Forward-mode derivatives are those of the solution on the accepted steps (step sizes held fixed).
- `gradsolve.solvers.rodas5p_step.rodas5p_stages_and_error(..., jac=None, solve_w=None)`: one Rodas5P step returning the
  new state, the error estimate and the continuous-extension coefficients from one evaluation of the stages; `jac`
  replaces the automatic Jacobian, `solve_w` the linear solver (`lu_solve_w`: one LU factorization per step).

### Fixed
- `solve` and `grad_closure` route a problem without a built-in field to the other engines when Warp is not installed
  (the fused-kernel field lookup returns no field instead of raising).

## [0.5.1] - 2026-12-04

### Changed
- Kernel builds are quiet: the compiler report of a CUDA build is kept in the `.buildlog` file next to the library and
  printed only when `GRADSOLVE_VERBOSE=1`.

### Fixed
- Several processes building the same kernel into one `GRADSOLVE_CUDA_CACHE` directory at the same time no longer fail:
  each build writes to its own temporary file and moves it into place in one step, and a failed build leaves no file
  behind.

## [0.5.0] - 2026-12-03

Everything below is opt-in: with every new option left at its default, a `cuda_rodas5p` build gives the same
results as in 0.4.0. Versions 0.3.0 and 0.4.0 were
not published on their own; their entries below are part of this release, which follows 0.2.1 on PyPI.

### Added
- `cuda_rodas5p.build(..., layout="warp")`: one warp per trajectory, for small batches. The vector work of a
  step (stage vectors, matrix formation, error norm, pivot and residual tests, dense output) runs across the 32
  lanes; the LU factor and the stage solves stay serial on lane 0. It works with forward-only builds and with
  `tangents=NT` (one warp carries the primal once and all NT directions). `warp_field="code"` reproduces the
  per-thread build bit for bit on the CPU build; `warp_field="matvec"` forms the stage field as
  J(t_i) Y_i (and J(t_i) dY_i + dJ(t_i) Y_i for tangents) and agrees to round-off.
- `precision="float32"` (forward builds): the whole kernel in single precision. `run` casts the
  prepared float64 inputs to float32 on the device; `yf` and `S` come back as float32.
  `src_dtype="float32"` on tangent builds stores the source tangents in float32 with float64 arithmetic.
  `lu_reciprocal=True | "exact"` replaces the divisions in the LU solves by reciprocals.
- Tangent-build options (per-thread tangent builds): `tan_check` (`"componentwise"` default, `"last"`, `"off"`) sets
  which tangent stage solves get a residual test; `tan_field="matvec"`; `fuse_start=True` (also on forward
  builds) evaluates the right-hand side, its Jacobian and its time derivative at the step start in one generated
  function; `tan_late=True` with `prepare_device(..., tan_start=)` starts each tangent direction at its own time and
  holds it at zero before; `tan_precision="float32"` or `"mixed"` runs the tangent arithmetic in float32 with the
  primal, its LU and all inputs and outputs in float64; `stage_accum="running"` forms the Rodas5P stage
  combinations incrementally (not bitwise equal to the default).
- `gradsolve.cuda.onelaunch` (`build_onelaunch`, `prepare(..., t_stop2=)`): two `cuda_rodas5p` builds and a
  user remap (traced to C) in one kernel launch. Phase 1 runs to `t1 = min(t_switch, t_end)`, the remap is applied,
  and phase 2 runs to `t_end` (or to `t_stop2`) with a fresh step-size controller. Per-trajectory results equal the
  two separate launches.
- `gradsolve.cuda.parlaunch` (`build_parallel`, `build_chain`): K warp builds in one launch, either side by side on
  disjoint trajectory sets or chained as consecutive phases with an in-kernel hand-off of the state.
- `run()` and `prepare_device()` of `cuda_rodas5p` outside a trace now execute as one cached compiled function
  each, removing about twenty small XLA calls per call. `run()` returns bitwise the outputs of the previous path for
  the same inputs. In `prepare_device()` the default `dt0 = (t1 - t0) / 100` can differ from the previous path by 1 ULP
  (XLA may compile the division as a multiplication by the reciprocal); solutions started from it then differ at
  round-off level (up to about 1e-12 relative in the tests). Every other prepared array is bitwise unchanged.
- `build_onelaunch_tan` and `build_onelaunch_tan3` in `gradsolve.cuda.onelaunch`: the one-launch composition for per-thread
  tangent builds. Each thread carries one tangent direction through phase 1, the remap and its derivative (traced to
  C), phase 2, and, for `build_onelaunch_tan3`, a third phase started from a selection of phase 2's end state and
  tangent. With `onelaunch.TAN_START_AFTER_SAVES = True` the later phases also start when phase 1 reports saves before
  `t0`. Results equal the separate launches (bitwise where the remap derivative is not involved).
- `norm_window=(idx, T, n[, w])`: extra states enter the step-error norm weighted by 1 / (1 + (t / T)^n), with the
  divisor unchanged.
- `precision="float32"` on per-thread tangent builds (with `tan_check="off"`): primal, tangents, LU and the in-kernel
  arithmetic in single precision. `tan_precision="float32_dt64"` keeps the time-derivative piece in double.

### Fixed
- CPU builds on Linux with GCC: two warp-layout builds of the same precision in one process shared one host
  work area (GCC merges a static local of an inline function across every loaded library). The second, larger one
  wrote past the first, and the interpreter could abort at exit with "free(): invalid pointer". CPU builds are now
  compiled with `-fno-gnu-unique` under GCC; generated sources, kernel keys and CUDA builds are unchanged.
- Warp kernels with more than 48 KB of shared memory: the opt-in to the larger limit was remembered in a
  process-wide static shared by every loaded kernel library, so a second build of the same size skipped it and its
  launch failed with "invalid argument". The opt-in is now made per library and on every launch, and a failed
  launch reports the geometry and the limits.

## [0.4.0] - 2026-11-30 (not published on its own; included in 0.5.0)

### Added
- `gradsolve.cuda.cuda_rodas5p`: a stiff ensemble solver for a JAX right-hand side `f_jax(t, y, p)`,
  one adaptive Rodas5P integration (order 5(4)) per trajectory. The right-hand side, its sparse
  Jacobian and its time derivative are traced from `f_jax` and written out as C, and the linear
  solves use a sparse LU with a pattern fixed at build time. It has a CPU build (a host C++
  compiler) and a CUDA build, both called through `jax.ffi`. The calls are `build`,
  `prepare` / `prepare_device`, `run` and `solve`; see `docs/api.md` and the new
  `examples/10_stiff_rodas5p.py`. The router does not choose this engine; it is called by name.
  - Saves at requested times through dense output (`sources=`), written in the same launch as the
    solve, with a per-trajectory save-time table.
  - Forward sensitivities computed inside the kernel (`tangents=NT`): the tangent of the final
    state and of the saves along `NT` seed directions. There is no reverse-mode gradient.
  - `cpu_threads=True` (CPU build): the host call runs the trajectories on several threads.
    The results are bitwise those of the serial build.

## [0.3.0] - 2026-11-30 (not published on its own; included in 0.5.0)

### Added
- Fused Verner 7(6) explicit kernel for ensembles, opt-in as `engine="warp_vern7"` (ten stages,
  seventh-order step with a sixth-order error estimate). It is never chosen automatically. Its
  record-and-replay gradient follows the same scheme as the Tsit5 engines. The register-vector
  limit for this kernel is 48 states (64 for Tsit5).
- Dense output (`saveat`) written inside the fused explicit kernels: `solve(engine="warp_ode"
  | "warp_vern7", saveat=ts)` on a registered field now returns the saved states from a single
  launch. They agree with the JAX replay's saved states to the floating-point parity floor of the
  two paths, while the accepted and rejected steps and the final state are unchanged by saving.
  `saveat_dense=True` is not available on these engines.
- `dt0` argument on the fused stiff solver and on the stiff recording and replay builders.
  `dt0=None` (the new default) estimates a starting step per trajectory inside the kernel; a
  given value is used as it stands.
- `SolveResult.status`: per-trajectory exit code of the fused stiff solver (0 reached `t1`,
  1 exhausted `max_steps`, 2 step size underflow). It is `None` for engines that report no status.

### Changed
- Stiff fields registered with `register_jax_field(stiff=True)` may have more parameters than
  state variables. The fused stiff kernel hands the field its own parameter vector of length
  `n_params`, and `fused_rosenbrock_backward` returns the full parameter gradient. The built-in
  stiff fields behave as before. A generated field requires a batch of exactly `n_params` columns;
  a different width raises `ValueError`.
- The record of the accepted step mesh of the fused stiff kernel starts from the per-trajectory
  step above, so the recorded mesh of stiff gradients differs from 0.2.1 (pass
  `dt0=(t1 - t0) / 100` for the earlier fixed starting step).

### Fixed
- Fused stiff kernel: a non-finite trial step is now rejected and the step is shrunk by the
  minimum factor, instead of growing the step and running to `max_steps` on a NaN step. Stiff
  problems that returned all-NaN states under 0.2.1 now reach `t1`. A step size that falls to the
  underflow floor, or that fails to advance the clock, is reported as status 2.
- `cuda_tsit5` and `cuda_rosenbrock23` with `device="cpu"` place their inputs on the CPU device. On a
  host with a visible GPU the inputs went to the default (GPU) device and the CPU handler was
  not found.

## [0.2.1] - 2026-09-02

First public release.

### Added
- Device-resident mesh recorder for any user `f_jax` (`recorder="auto"|"jax"|"host"`): the
  one-time record of the accepted step mesh runs as a batched `lax.while_loop` on whatever
  device holds the data (a GPU by default), instead of a per-trajectory host loop. Host and
  device records agree on step counts exactly and on step sizes to about 1e-8.
- `gradsolve.register_jax_field(name, f_jax, dim, n_params, stiff=False)`: translates a user's
  JAX right-hand side (and its Jacobian, when stiff) into the same fused NVIDIA-Warp field the
  built-in problems use, so user problems can route to the fused GPU engines. `solve` /
  `grad_closure` take `fused="auto"|True|False`.
- Experimental hand-written CUDA Rosenbrock23 forward kernel for stiff ensembles
  (opt-in, off by default).
- CI checks that `gradsolve.__version__`, the `CITATION.cff` version and the release tag agree.
- Project logo (`docs/assets/logo/`: marks, wordmark lockups, favicons); the README opens with the
  light/dark lockup and shows four of the figures (`docs/assets/figures/`).
- `benchmarks/reverse_mode_vs_diffrax.{py,ipynb}`: time one reverse-mode gradient for gradsolve
  and for diffrax (at its fastest checkpoint setting) on your own hardware, at matched achieved
  accuracy.
- `benchmarks/forward_vs_diffeqgpu.{py,ipynb}` with a Julia driver: forward-only throughput of the
  fused kernels against DiffEqGPU.jl's `GPUTsit5` on the same GPU, with achieved accuracy.

### Changed
- Unregistered problems now auto-route to the general record-and-replay engines of their
  stiffness class (`tsit5_replay` nonstiff, `rodas5p_replay` stiff) for gradients and
  `saveat`, and to diffrax for forward-only solves when that optional extra is installed.
  These honour `rtol`/`atol`, which the fixed-step scans they replace did not, so accuracy at
  the same requested tolerance improves by several orders of magnitude. The fixed-step scans
  remain reachable by explicit `engine=`.
- Explicit `engine="diffrax"` without diffrax installed now reroutes to the replay lane
  (`route.reason == "diffrax-not-installed"`) instead of raising at call time.
- Forward results now carry `route` metadata (`SolveResult.route`), as gradient closures
  already did.

### Fixed
- The hand-written CUDA lanes compile for the GPU actually present (compute capability read
  from the JAX device, `GRADSOLVE_CUDA_SM` overrides) instead of a fixed A100 target, so they
  run on H100/H200-class cards.
- A user's unregistered nonstiff RHS was previously served by a 10,000-step fixed-step scan
  that accepted but ignored `rtol`/`atol`; a user's stiff RHS by an order-1 IMEX scan. Both
  now route to adaptive record-and-replay engines (see Changed).

## [0.2.0] - 2026-07-27

### Added
- `vern7_replay`: seventh-order nonstiff record-and-replay engine.
- `rodas5p_replay`: fifth-order stiff record-and-replay engine, with opt-in dense output
  (continuous extension).
- Gradients with respect to the initial state: `wrt=('y0','params')` on `grad_closure`.
- Dense output / `saveat` on the pure-JAX replay engines.
- Scoped float32 replay adjoint for registered Warp fields (`precision="float32"` under
  `GRADSOLVE_X64=0`).
- Method-abstraction layer so the replay engines share one record-and-replay loop.

### Fixed
- Warp-less registration path; assorted stiff-engine correctness fixes.

## [0.1.0] - 2026-07-16

Initial release.

### Added
- Forward and reverse-mode differentiable GPU ensemble ODE solving in JAX.
- Record-and-replay adjoint: an exact reverse-mode gradient through a fast ensemble solve,
  taken by replaying the recorded step mesh.
- Routed `solve()` / `grad_closure()` API that dispatches an ensemble to the appropriate
  engine for the problem (dimension, stiffness, gradient need).
- Solver engines: fixed-step and adaptive Tsit5, IMEX and adaptive IMEX, Rosenbrock23 for
  stiff systems, a hand-written fused CUDA Tsit5 forward lane, fused NVIDIA-Warp adaptive
  Tsit5 / Rosenbrock kernels, and a universal adaptive diffrax fallback.
- Duck-typed `Problem` and `Backend` protocols; float64 enabled on import (`GRADSOLVE_X64`).
