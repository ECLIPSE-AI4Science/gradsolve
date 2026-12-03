"""The forward kernel's generated source is token-identical to its form before the forward-sensitivity work.

The forward-sensitivity work (tangents, live mask, dt record/replay; GS_NT, GS_LIVE, GS_DT_*,
GS_TAN_MUTATE blocks in the template) changes the generated source TEXT, but with every one of
those options off the preprocessed TOKENS must be unchanged: the forward kernel is then the
same program. The source-hash tests (tests/test_cuda_rodas5p_ctrl.py) pin the text; this test
pins the tokens, as recorded on the generator before that work, on seven configurations,
for the host and the __CUDACC__ path.

Tokens: the source with its #include lines removed (so no system or XLA header enters the
stream), preprocessed with ``c++ -E -P`` (-DGRADSOLVE_FFI, and -D__CUDACC__ for the CUDA path),
split into identifiers, numbers and single punctuation characters; sha256 of the tokens joined
by spaces. If a forward-kernel change is intended, re-record these values with it.
"""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess

import pytest

import gradsolve  # noqa: F401
from gradsolve.cuda import _rodas5p_codegen as cg
from tests._rodas5p_helpers import _TL, _table_toy
from tests.test_cuda_rodas5p_step import robertson

_CXX = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
pytestmark = pytest.mark.skipif(_CXX is None, reason="no host C++ compiler on PATH")

#: (host, cuda) token sha256 of the generator before the forward-sensitivity work.
#: The three configurations with saves were re-recorded once, when the kernel began to write S and dS in the
#: caller's layout and order. Their tokens changed in the save context's setup (sv.sn, sv.col), the kernel's and
#: host loop's parameter lists and call sites (sdst, ssn, scs) and the FFI handler's sdst argument and layout
#: check, and nowhere else (checked bitwise against the previous kernel). The five configurations without saves
#: keep their original values. rob_cheap_stats_c1 was re-recorded when the preset it used was deleted (its ctrl
#: is now "gravitax-cl"); the tokens are identical on the code before and after the deletion.
_TOKENS_BEFORE = {
    "rob_gravitax_idx_guard": ("a7cf78e123a0672f20bdf728f41d3f5306416e636a86c8515800bdeba0f03713",
                               "6f2510c557ea019c1d74c883f22101ce7c5a3860d13e1aa6e123e81f97170811"),
    "rob_gravitax": ("a901cd22dda29f1815cbe8727f6105dff086f4f64287b2e932c72cba44c12175",
                     "77d9d505be598ed6e069d61b117ea8241231230b42134e1159a409cf53949b6c"),
    "rob_gradsolve": ("d5a6b42daf55cc8151cd60ec5540695930bb7153fc4898b13c22558335afefad",
                      "59fc028c02425e4626cd0a80ef3e3c1062b94f530e2f9a048c9df213500efe1d"),
    "rob_cheap_stats_c1": ("67a525f52505838803c0f2de5f99bdc1adcd2a132990f3cdca6b9135367fd2f5",
                           "02ac8c109379d57a788002365f31c3a20e92bd5014bb8e4fc5b89557b5e9b09c"),
    "table_copy_sources": ("4b35ea4c331680dc9413a59976e24842bc82fefa2ef21d79c91a394d33ebd5d1",
                           "4da52868ec2fde3230ea3c59753ea9d11ec68757bb446164c5e6460881e95c56"),
    "table_copy_sources_local": ("4744cd1784d187184d50d7e283d65924a94b00a77deb820403ec694a0f1ee3a8",
                                 "a5fad339450f1e00d5ae96f89982495f8cd55365c6edecacd6d90cb474942a47"),
    "table_copy_sources_stats_gravitax": (
        "91142be94c1d4ccfcf0193232ea705bc79774df9805f0606680b70bc310840a7",
        "a462fa63e484c985539e1e16c5bbb4889e5c5beac475b16035c15eba65d3cb46"),
}


def _token_sha(src, cuda):
    body = "\n".join(ln for ln in src.splitlines() if not re.match(r"\s*#\s*include\b", ln))
    flags = ["-DGRADSOLVE_FFI"] + (["-D__CUDACC__"] if cuda else [])
    r = subprocess.run([_CXX, "-E", "-P", "-x", "c++", *flags, "-"], input=body,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    toks = re.findall(r"[A-Za-z_][A-Za-z_0-9]*|\d[\w.]*|\S", r.stdout)
    return hashlib.sha256(" ".join(toks).encode()).hexdigest()


def _configs():
    pr = cg.pieces_from_jax(robertson, 3, 3)
    pt = cg.pieces_from_jax(_table_toy, 3, 2, _TL)
    sv = cg.save_pieces_copy_stub(5, 4)
    cw = dict(residual_check="componentwise")
    return {
        "rob_gravitax_idx_guard": (pr, 3, 3, 0, dict(cw, controller="gravitax", norm_idx=(0, 1, 2),
                                                     psi_guard=(0.001, 0, 1))),
        "rob_gravitax": (pr, 3, 3, 0, dict(cw, controller="gravitax")),
        "rob_gradsolve": (pr, 3, 3, 0, dict(cw, controller="gradsolve")),
        "rob_cheap_stats_c1": (pr, 3, 3, 0, dict(residual_check="normwise_cheap", controller="gravitax",
                                                 safeguard_stats=True, ctrl="gravitax-cl")),
        "table_copy_sources": (pt, 3, 2, _TL, dict(cw, saves=sv)),
        "table_copy_sources_local": (pt, 3, 2, _TL, dict(cw, saves=sv, saves_u="local",
                                                         dense_prune=False)),
        "table_copy_sources_stats_gravitax": (pt, 3, 2, _TL, dict(cw, controller="gravitax", saves=sv,
                                                                  safeguard_stats=True)),
    }


@pytest.mark.parametrize("name", sorted(_TOKENS_BEFORE))
def test_forward_kernel_tokens_unchanged(name):
    pc, D, P, L, kw = _configs()[name]
    src = cg.generate(pc, D, P, L, **kw).source
    assert (_token_sha(src, False), _token_sha(src, True)) == _TOKENS_BEFORE[name], name


# The threaded host loop (cpu_threads=True) at GS_NT = 0: tokens as generated before the tangent build's
# direction loop entered the template (the threaded loop alone), host path only.
_THREADED_TOKENS_BEFORE = {
    "rob_gravitax": "c284e75aafb0f10c69678194b81e37215d84b969d34c9f6780f7cbbceb25d1ed",
    # the two with saves were re-recorded for the caller's layout (as above)
    "table_copy_sources": "166d60465ea48e5ea7639f83bcaab7a1f3cc82921328ca40201b5b02e130a805",
    "table_copy_sources_stats_gravitax": "190901918a847f7fa7809db1f3faeaac36565c5d233b7124f717b161e4fab3c9",
}


@pytest.mark.parametrize("name", sorted(_THREADED_TOKENS_BEFORE))
def test_threaded_forward_kernel_tokens_unchanged(name):
    pc, D, P, L, kw = _configs()[name]
    src = cg.generate(pc, D, P, L, cpu_threads=True, **kw).source
    assert _token_sha(src, False) == _THREADED_TOKENS_BEFORE[name], name
