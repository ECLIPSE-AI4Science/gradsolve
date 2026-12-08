"""Kernel cache: builds are quiet by default and safe when processes share one cache directory."""
from __future__ import annotations

import ctypes
import multiprocessing as mp
import shutil
import subprocess
from pathlib import Path

import pytest

from gradsolve.cuda import _build

_SRC = 'extern "C" int gs_cache_probe() { return 7; }\n'


def _fake_compiler(report: str, reenter=None):
    """subprocess.run stand-in: writes the -o file, returns a successful process with report on stderr.
    reenter, when given, is called once after the output is written and before returning, so a
    second build of the same library runs to its end inside the first one."""
    state = {"reentered": False}

    def run(cmd, **kw):
        if "-o" not in cmd:          # the compiler probe of _host_is_gcc
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        out = Path(cmd[cmd.index("-o") + 1])
        out.write_bytes(b"lib")
        if reenter is not None and not state["reentered"]:
            state["reentered"] = True
            reenter()
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=report)

    return run


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("GRADSOLVE_CUDA_CACHE", str(tmp_path))
    monkeypatch.delenv("GRADSOLVE_VERBOSE", raising=False)
    monkeypatch.setattr(_build, "_check_cuda_jax_match", lambda: None)
    _build._host_is_gcc.cache_clear()
    yield tmp_path
    # The fake compiler also answers the GCC probe (no __GNUC__), and _host_is_gcc is cached for
    # the process: clear it, or every later CPU build in this process drops -fno-gnu-unique.
    _build._host_is_gcc.cache_clear()


def test_cuda_build_is_quiet_by_default(cache, monkeypatch, capsys):
    monkeypatch.setattr(_build.subprocess, "run", _fake_compiler("ptxas info: Used 40 registers"))
    info = _build.compile_rodas5p(_SRC, "quiet", device="cuda", sm="90")
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""
    assert "Used 40 registers" in info["log"]
    assert "Used 40 registers" in Path(info["so"]).with_suffix(".buildlog").read_text()


def test_cuda_build_report_printed_when_verbose(cache, monkeypatch, capsys):
    monkeypatch.setenv("GRADSOLVE_VERBOSE", "1")
    monkeypatch.setattr(_build.subprocess, "run", _fake_compiler("ptxas info: Used 40 registers"))
    _build.compile_rodas5p(_SRC, "loud", device="cuda", sm="90")
    assert "Used 40 registers" in capsys.readouterr().out


@pytest.mark.parametrize("value", ["", "0", "false", "False"])
def test_verbose_off_values(monkeypatch, value):
    monkeypatch.setenv("GRADSOLVE_VERBOSE", value)
    assert _build._verbose() is False


def test_nested_builds_of_one_library_both_succeed(cache, monkeypatch):
    """A second build of the same library that finishes while the first is still compiling (what a
    second process does on a shared cache) must not remove or rename the first build's output."""
    inner = {}

    def second_build():
        inner["info"] = _build.compile_rodas5p(_SRC, "race", device="cpu")

    monkeypatch.setattr(_build.subprocess, "run", _fake_compiler("", reenter=second_build))
    outer = _build.compile_rodas5p(_SRC, "race", device="cpu")
    assert outer["so"] == inner["info"]["so"] and Path(outer["so"]).exists()
    assert not list(cache.glob("*.tmp"))


def test_failed_build_leaves_no_library_and_no_temporary(cache, monkeypatch):
    def failing(cmd, **kw):
        if "-o" not in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"partial")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="error: boom")

    monkeypatch.setattr(_build.subprocess, "run", failing)
    with pytest.raises(RuntimeError, match="boom"):
        _build.compile_rodas5p(_SRC, "fail", device="cpu")
    assert not list(cache.glob("*.so")) and not list(cache.glob("*.tmp"))


def _build_in_child(cache_dir, barrier, q):
    import os
    os.environ["GRADSOLVE_CUDA_CACHE"] = cache_dir
    from gradsolve.cuda import _build as b
    barrier.wait()
    try:
        q.put(b.compile_rodas5p(_SRC, "concurrent", device="cpu")["so"])
    except Exception as e:  # noqa: BLE001 -- reported to the parent
        q.put(f"ERROR {type(e).__name__}: {e}")


@pytest.mark.skipif(not (shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")),
                    reason="needs a host C++ compiler")
def test_concurrent_processes_share_one_cache(tmp_path):
    ctx = mp.get_context("spawn")
    n = 4
    barrier, q = ctx.Barrier(n), ctx.Queue()
    procs = [ctx.Process(target=_build_in_child, args=(str(tmp_path), barrier, q)) for _ in range(n)]
    for p in procs:
        p.start()
    results = [q.get(timeout=300) for _ in range(n)]
    for p in procs:
        p.join(timeout=60)
    assert all(not str(r).startswith("ERROR") for r in results), results
    assert len(set(results)) == 1
    assert ctypes.CDLL(results[0]).gs_cache_probe() == 7
    assert not list(tmp_path.glob("*.tmp"))
