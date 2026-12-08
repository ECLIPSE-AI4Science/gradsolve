"""Compile the cuda_tsit5 FFI handler (.cu) into a shared lib for ``jax.ffi``.

Two targets, same handler symbol ``Tsit5Fwd``:
  * ``build_cpu_so`` — clang/g++ host build (``-DGRADSOLVE_FFI``), the CPU validation target
    (the handler loops on the host). Lets the full jax.ffi path and numerics run without a GPU.
  * ``build_cuda_so`` — nvcc build, the production GPU target. Version-checks nvcc
    major vs ``jax.devices()`` first.

Both compile against ``jax.ffi.include_dir()`` so the XLA-FFI ABI matches the installed jaxlib.
``.so`` cached (regenerable) under ``$GRADSOLVE_CUDA_CACHE`` / ``~/.cache/gradsolve_cuda``.
"""
from __future__ import annotations

import functools
import hashlib
import os
import shutil
import subprocess
import uuid
from pathlib import Path

import jax

from gradsolve.cuda._codegen import emit_cu, emit_cu_rosenbrock


def _cache_dir() -> Path:
    """Resolve (and create) the on-disk cache dir for generated sources + compiled ``.so``.

    Returns
    -------
    Path
        ``$GRADSOLVE_CUDA_CACHE`` if that env var is set, else ``~/.cache/gradsolve_cuda``.
        Created with ``parents=True, exist_ok=True`` before being returned, so callers can
        write into it immediately.
    """
    d = Path(os.environ.get("GRADSOLVE_CUDA_CACHE", Path.home() / ".cache" / "gradsolve_cuda"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _verbose() -> bool:
    """True when GRADSOLVE_VERBOSE is set to anything but empty, 0 or false: the compiler report of
    each CUDA build (registers, spills) is then printed. Otherwise builds are quiet; the report is
    always kept in the .buildlog file next to the library."""
    return os.environ.get("GRADSOLVE_VERBOSE", "").strip().lower() not in ("", "0", "false")


def _private_tmp(path: Path) -> Path:
    """A name next to path that no other process or call uses. The compiler writes there and
    os.replace then moves the finished file into place in one step, so processes that share one
    cache directory never read a half-written file nor move each other's output."""
    return path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp")


def _write_atomic(path: Path, text: str) -> None:
    """Write text to path through a private temporary file and one rename."""
    tmp = _private_tmp(path)
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _run_to(cmd_without_output: list, out: Path, **kw) -> subprocess.CompletedProcess:
    """Run a compiler command whose output goes to a private temporary file, then move that file
    to out. On a non-zero exit the temporary file is removed and out is not touched."""
    tmp = _private_tmp(out)
    try:
        proc = subprocess.run(cmd_without_output + ["-o", str(tmp)], **kw)
        if proc.returncode == 0:
            os.replace(tmp, out)
        return proc
    finally:
        tmp.unlink(missing_ok=True)


def _compile_cpu(src: str, tag: str) -> str:
    """Compile one FFI-handler ``.cu`` source (host target, ``-DGRADSOLVE_FFI``) into a
    shared lib. Shared by the Tsit5 and Rosenbrock23 lanes — ``tag`` names the cache file,
    the source hash keys the cache so identical builds are never recompiled."""
    cc = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if cc is None:
        raise RuntimeError("no host C++ compiler (c++/clang++/g++)")
    inc = jax.ffi.include_dir()
    key = hashlib.sha1((src + "cpu" + inc).encode()).hexdigest()[:16]
    d = _cache_dir()
    cpp = d / f"{tag}_cpu_{key}.cpp"
    so = d / f"lib_{tag}_cpu_{key}.so"
    if not so.exists():
        _write_atomic(cpp, src)
        _run_to(
            [cc, "-O3", "-ffp-contract=off", "-std=c++17", "-fPIC", "-shared",
             "-DGRADSOLVE_FFI", "-Wno-unknown-pragmas", f"-I{inc}",
             "-x", "c++", str(cpp)], so,
            check=True, capture_output=True, text=True)
    return str(so)


@functools.lru_cache(maxsize=None)
def build_cpu_so(field_key: str, D: int, precision: str = "float64") -> str:
    """Compile the Tsit5 FFI handler (``Tsit5Fwd``) as a CPU shared lib (host loop). CPU
    validation."""
    return _compile_cpu(emit_cu(field_key, int(D), precision),
                        f"{field_key}_{D}_{precision}")


def build_cpu_so_rosenbrock(field_key: str, D: int, precision: str = "float64",
                            A=None) -> str:
    """Compile the stiff Rosenbrock23 FFI handler (``Rosenbrock23Fwd``) as a CPU shared lib
    (host loop). CPU validation of the whole stiff kernel + jax.ffi ABI. ``A`` is the DxD
    operator for a ``linstiff_*`` field (ignored for robertson/hires). Not ``lru_cache``d
    (A is an unhashable ndarray); the source-hash disk cache prevents recompiles."""
    src = emit_cu_rosenbrock(field_key, int(D), precision, A)
    return _compile_cpu(src, f"rosen_{field_key}_{D}_{precision}")


def _check_cuda_jax_match() -> None:
    """Fail loud on the nvcc-major vs jax-CUDA-plugin mismatch."""
    devs = jax.devices()
    if not any(d.platform == "gpu" for d in devs):
        raise RuntimeError(f"no CUDA device visible to jax (devices={devs})")
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc not on PATH (add /usr/local/cuda/bin)")


def default_sm() -> str:
    """The SM architecture of the visible GPU, as nvcc's ``-gencode`` wants it ("80" for an
    A100, "90" for an H100 or H200). ``$GRADSOLVE_CUDA_SM`` overrides; otherwise the compute
    capability is read from the JAX device."""
    env = os.environ.get("GRADSOLVE_CUDA_SM")
    if env:
        return env
    for d in jax.devices():
        if d.platform == "gpu":
            cc = getattr(d, "compute_capability", None)
            if cc:
                return str(cc).replace(".", "")
    return "80"


def _compile_cuda(src: str, tag: str, sm: str) -> str:
    """nvcc-compile one FFI-handler ``.cu`` source into a CUDA shared lib. Pins
    -arch to the SM of the visible GPU (see :func:`default_sm`) to avoid PTX-JIT at first
    launch. Shared by the Tsit5 and Rosenbrock23 lanes."""
    _check_cuda_jax_match()
    sm = sm or default_sm()
    inc = jax.ffi.include_dir()
    key = hashlib.sha1((src + "cuda" + inc + sm).encode()).hexdigest()[:16]
    d = _cache_dir()
    cu = d / f"{tag}_cuda_{key}.cu"
    so = d / f"lib_{tag}_cuda_{key}.so"
    if not so.exists():
        _write_atomic(cu, src)
        proc = _run_to(
            ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-std=c++17",
             "-DGRADSOLVE_FFI", "--fmad=true", "-Xptxas", "-v",
             "-gencode", f"arch=compute_{sm},code=sm_{sm}",
             f"-I{inc}", str(cu)], so,
            check=True, capture_output=True, text=True)
        # -Xptxas -v writes "Used N registers" and the spill store/load bytes per kernel to
        # stderr. The report is kept next to the .so and printed only when GRADSOLVE_VERBOSE
        # is set. --fmad=true is nvcc's -O3 default made explicit (no numerical change).
        _write_atomic(d / f"lib_{tag}_cuda_{key}.buildlog", proc.stdout + proc.stderr)
        if _verbose():
            print(f"[nvcc -Xptxas -v] {tag} (sm_{sm}):\n{proc.stderr}", flush=True)
    return str(so)


@functools.lru_cache(maxsize=None)
def build_cuda_so(field_key: str, D: int, precision: str = "float64", sm: str | None = None) -> str:
    """Compile the Tsit5 FFI handler as a CUDA shared lib."""
    return _compile_cuda(emit_cu(field_key, int(D), precision),
                         f"{field_key}_{D}_{precision}", sm)


def build_cuda_so_rosenbrock(field_key: str, D: int, precision: str = "float64",
                             A=None, sm: str | None = None) -> str:
    """Compile the stiff Rosenbrock23 FFI handler as a CUDA shared lib. ``A`` is
    the DxD operator for a ``linstiff_*`` field (ignored for robertson/hires). Not
    ``lru_cache``d (A is an unhashable ndarray); the source-hash disk cache dedupes."""
    src = emit_cu_rosenbrock(field_key, int(D), precision, A)
    return _compile_cuda(src, f"rosen_{field_key}_{D}_{precision}", sm)


# ---------------------------------------------------------------------------------------
# cuda_rodas5p (per-thread sparse Rodas5P from a JAX RHS). The caller passes the generated
# source; the cache key is the source text plus the full compiler command, so a
# change of controller, norm, guard, constants or flags can never reuse a stale library.
# ---------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _host_is_gcc(cc: str) -> bool:
    """True when the host C++ compiler is GCC (it predefines __GNUC__ and not __clang__)."""
    try:
        r = subprocess.run([cc, "-dM", "-E", "-x", "c++", os.devnull], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return "#define __GNUC__ " in r.stdout and "__clang__" not in r.stdout


def _rodas5p_cpu_cmd(cc: str, inc: str, extra_flags=()) -> list:
    """Host compile command (output and input paths appended by the caller).

    Under GCC the command adds ``-fno-gnu-unique``. GCC gives a static local of an inline function the GNU-unique
    binding, which merges it across every library loaded in the process, whatever the dlopen flags. The host
    emulation of a warp-layout build keeps its work area in such a static (``thread_local``); two warp builds of the
    same precision but different work-area sizes then shared the first one's block, the larger one wrote past it,
    and the process aborted at exit ("free(): invalid pointer"). Clang does not take the flag, and its command is
    unchanged."""
    gu = ("-fno-gnu-unique",) if _host_is_gcc(cc) else ()
    return [cc, "-O2", "-ffp-contract=off", "-std=c++17", "-fPIC", "-shared", *gu,
            "-DGRADSOLVE_FFI", "-Wno-unknown-pragmas", f"-I{inc}", *extra_flags]


def _rodas5p_cuda_cmd(inc: str, sm: str, extra_flags=(), fmad: bool = True) -> list:
    """nvcc command, the flags of ``_compile_cuda`` (incl. ``-Xptxas -v``). ``fmad=False``
    compiles with ``--fmad=false`` (nvcc contracts no multiply-add into an FMA), the reference
    setting for comparing step counts of the latency-mode kernel."""
    return ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-std=c++17",
            "-DGRADSOLVE_FFI", "--fmad=true" if fmad else "--fmad=false", "-Xptxas", "-v",
            "-gencode", f"arch=compute_{sm},code=sm_{sm}", f"-I{inc}", *extra_flags]


def compile_rodas5p(src: str, tag: str, device: str = "cpu", sm: str | None = None,
                    extra_flags=(), fmad: bool = True) -> dict:
    """Compile a generated cuda_rodas5p source into a shared library (cached on disk).

    Returns ``dict(so=path, cmd=[...], compile_s=float or None (None on a cache hit),
    log=compiler stdout+stderr, cached=bool)``. ``device="cpu"`` uses the host C++ compiler
    with ``-ffp-contract=off`` (no nvcc); ``device="cuda"`` uses nvcc for ``sm`` (default
    :func:`default_sm`) and keeps the ``-Xptxas -v`` register/spill report in ``log``.
    ``fmad`` (CUDA only) selects ``--fmad=true`` (default) or ``--fmad=false``; the host build
    already compiles with ``-ffp-contract=off``, so it is contraction-free in both settings and
    its command does not change.
    """
    import time
    inc = jax.ffi.include_dir()
    d = _cache_dir()
    if device == "cpu":
        cc = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
        if cc is None:
            raise RuntimeError("no host C++ compiler (c++/clang++/g++)")
        cmd = _rodas5p_cpu_cmd(cc, inc, tuple(extra_flags))
        ext = "cpp"
    else:
        _check_cuda_jax_match()
        sm = sm or default_sm()
        cmd = _rodas5p_cuda_cmd(inc, sm, tuple(extra_flags), fmad=bool(fmad))
        ext = "cu"
    key = hashlib.sha1((src + "\0" + " ".join(cmd)).encode()).hexdigest()[:16]
    srcf = d / f"r5p_{tag}_{device}_{key}.{ext}"
    so = d / f"lib_r5p_{tag}_{device}_{key}.so"
    logf = d / f"lib_r5p_{tag}_{device}_{key}.buildlog"
    if so.exists():
        log = logf.read_text() if logf.exists() else ""
        return dict(so=str(so), cmd=cmd, compile_s=None, log=log, cached=True)
    _write_atomic(srcf, src)
    full = cmd + (["-x", "c++"] if device == "cpu" else []) + [str(srcf)]
    t0 = time.perf_counter()
    proc = _run_to(full, so, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    log = proc.stdout + proc.stderr
    _write_atomic(logf, f"# {' '.join(full + ['-o', str(so)])}\n# compile_s {dt:.3f}\n{log}")
    if proc.returncode != 0:
        raise RuntimeError(f"cuda_rodas5p {device} compile failed ({srcf}):\n{log[-4000:]}")
    if device != "cpu" and _verbose():
        print(f"[nvcc -Xptxas -v] r5p_{tag} (sm_{sm}, {dt:.1f} s):\n{proc.stderr}", flush=True)
    return dict(so=str(so), cmd=cmd, compile_s=dt, log=log, cached=False)
