"""gradsolve CUDA lane: hand-written CUDA engines called through ``jax.ffi``.

Sibling of ``gradsolve/warp/`` (the fused and record-and-replay lane), kept separate so the warp
lane stays untouched. No import-time side effects: the engine modules import without nvcc or
CUDA, where ``supports()`` returns False and the router falls back to a scan engine. Every kernel
also has a CPU build (host C++ compiler, no GPU) used for validation.

Engine modules
--------------
- ``cuda_tsit5``: fused adaptive Tsit5 (nonstiff), one trajectory per thread, for a registered
  set of problems (Lorenz, Van der Pol, linear ladder, Lorenz 96). Routed by ``dispatch.py`` when
  ``CUDA_TSIT5_ENABLED`` is set; also reachable by name.
- ``cuda_rosenbrock23``: fused adaptive Rosenbrock23 (stiff), one trajectory per thread, with an
  analytic Jacobian, for a registered set of stiff problems (Robertson, HIRES, linear stiff).
  Disabled in the router by default (``CUDA_ROSENBROCK23_ENABLED``); reachable by name.
- ``cuda_rodas5p``: per-thread adaptive Rodas5P (stiff, order 5(4), 8 stages) for any user
  right-hand side ``f_jax(t, y, p)``. The right-hand side, its sparse Jacobian, df/dt and a static
  sparse LU are generated as straight-line C from the traced JAX function. Optional features:
  saves at per-group times through dense output (``sources=``), forward sensitivities
  (``tangents=``), and record and replay builds of the accepted-step mesh. Reachable by name
  only; ``dispatch.py`` does not route to it. It is not imported by this package.

What is differentiable
----------------------
- ``cuda_tsit5`` and ``cuda_rosenbrock23`` are forward-only. They register no derivative rule
  on their FFI calls, so ``jax.grad`` and ``jax.jvp`` through them raise, and
  ``grad_closure(engine=...)`` raises "no reverse closure".
- ``cuda_rodas5p`` has no reverse-mode gradient and registers no ``jax.grad``, ``jax.jvp`` or
  ``custom_vjp`` rule on its FFI calls. It does compute forward-mode sensitivities inside the
  kernel when built with ``tangents=NT``: the caller passes NT seed directions (``dy0``,
  ``dparams``, and optionally table, save-time and source-table seeds) to ``prepare_device``, and
  ``run`` returns the tangent of the final state and of the saved sources along each direction.
  These tangents integrate the variational equations on the primal's own steps (the tangent is
  not part of the step-size error norm). Record builds store the accepted-step mesh and replay
  builds re-run it with no controller, which supports checks of derivatives with respect to
  quantities that move the mesh. A right-hand side containing ``custom_jvp`` or ``custom_vjp``
  calls is refused in tangent builds; primal builds inline the primal body and warn.
- The reverse-mode record-and-replay adjoint is in ``gradsolve/warp/`` and
  ``gradsolve/solvers/`` (``warp_replay``, ``rodas5p_replay``), not in this package.

Build pipeline of the ``cuda_tsit5`` and ``cuda_rosenbrock23`` kernels (codegen -> build -> ffi), one module per stage, keyed throughout on
``(field_key, D, precision[, platform])``:

1. ``_fields.py`` — ``emit_field(field_key, D)`` returns the C++ ``field(...)`` body for one
   registered problem (the RHS, transcribed term-for-term from the problem's ``f_np``).
2. ``_codegen.py`` — ``emit_cu(field_key, D, precision)`` fills
   ``kernels/tsit5_template.cu.in`` with that field body, the Tsit5 tableau (from
   ``gradsolve.solvers.tsit5_step``, shared with the JAX solvers), the scalar type, and the
   dimension literal, producing one complete ``.cu``/``.cpp`` source string.
3. ``_build.py`` — compiles that source into a shared lib (``lru_cache``-memoized):
   ``build_cpu_so`` (host c++/clang++, the CPU validation target) or ``build_cuda_so``
   (nvcc, the production GPU target); both cached under ``_cache_dir()``
   (``$GRADSOLVE_CUDA_CACHE`` / ``~/.cache/gradsolve_cuda``), keyed by a source hash so identical
   builds are never recompiled.
4. ``_ffi_bridge.py`` — ``ctypes``-loads the ``.so``, registers its ``Tsit5Fwd`` symbol as a
   ``jax.ffi`` target under ``_target_name(...)``, and wraps it in ``jax.ffi.ffi_call`` via
   ``make_runner`` / ``solve_ffi`` (transposed-SoA on the wire; scalar tols + max_steps as
   static numpy attrs; no autodiff rule registered, so ``jax.grad`` through it raises — the
   forward-only contract).
5. ``cuda_tsit5.py`` — the public engine surface (``supports``/``solve``) that the router
   (``gradsolve/dispatch.py``) calls; ``solve`` calls ``_ffi_bridge.solve_ffi``.
"""
from gradsolve.cuda import (
    cuda_rosenbrock23,  # noqa: F401  (stiff forward-only lane; disabled by default)
    cuda_tsit5,  # noqa: F401  (re-export for gradsolve.cuda.cuda_tsit5)
)
