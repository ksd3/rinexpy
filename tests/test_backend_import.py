"""Isolated import behaviour for accelerated and portable readers."""

import importlib.util
import sys
from types import ModuleType

import pytest

from rinexpy import _native


def _dispatch():
    spec = importlib.util.spec_from_file_location("dispatch", _native.__file__)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_dispatch_with_no_wheel(monkeypatch):
    monkeypatch.setitem(sys.modules, "rinexpy_native", None)
    backend = _dispatch()
    assert not backend.is_available()
    assert not backend.have_decode_msm() and backend.MsmTracks is None
    with pytest.raises(ImportError, match=r"is not installed.*uv pip install"):
        backend.decode_obs_batch(b"", 1, 1)


def test_old_wheel_provides_only_compatible_symbols(monkeypatch):
    wheel = ModuleType("rinexpy_native")
    wheel.decode_obs_batch = lambda *args: args
    wheel.decode_msm = wheel.lambda_ils = wheel.spp_solve_native = object()
    wheel.CrinexChannel = object()
    monkeypatch.setitem(sys.modules, "rinexpy_native", wheel)
    backend = _dispatch()
    assert backend.is_available()
    assert backend.decode_obs_batch(b"x", 1, 2) == (b"x", 1, 2)
    assert backend.CrinexChannel is None
    assert not backend.have_lambda_ils() and not backend.have_decode_msm()
    assert not backend.have_spp_solve()
    with pytest.raises(ImportError, match="lacks the required decode_msm_standard kernel"):
        backend.decode_msm(b"", 7)
    with pytest.raises(ImportError, match="lambda_ils_reduced"):
        backend.lambda_ils([], [], 1, 10, None)


def test_default_observation_read_does_not_import_numba(monkeypatch):
    import subprocess
    from pathlib import Path

    monkeypatch.delenv("RINEXPY_USE_JIT", raising=False)
    monkeypatch.delenv("RINEXPY_USE_NATIVE", raising=False)
    file = Path(__file__).with_name("data") / "demo.10o"
    script = """
import sys
import rinexpy as rp
assert rp.load(sys.argv[1]).sizes["time"] == 2
assert "rinexpy._jit_kernels" not in sys.modules
assert "numba" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script, str(file)], check=True)
