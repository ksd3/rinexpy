"""Lightweight imports, discovery and static public API parity."""

from __future__ import annotations

import ast
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest

import rinexpy as rp


def test_root_exports_match_the_typed_imports():
    # If a public entry point is added, keep completion and runtime
    # discovery in sync. Each object must be the real implementation.
    tree = ast.parse(Path(rp.__file__).read_text(encoding="utf-8"))
    declarations = {
        alias.asname: node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.level
        for alias in node.names
        if alias.name == alias.asname
    }
    assert declarations == rp._EXPORTS
    assert sorted([*declarations, "__version__"]) == rp.__all__
    assert set(rp.__all__).issubset(dir(rp))
    for name, module in declarations.items():
        exported = getattr(rp, name)
        assert getattr(import_module(f"rinexpy.{module}"), name) is exported
        assert vars(rp)[name] is exported
    assert callable(rp.gpt2w)
    assert rp.geodesy is import_module("rinexpy.geodesy")
    with pytest.raises(AttributeError, match="no_such_reader"):
        _ = rp.no_such_reader


def test_rtcm_import_does_not_require_scientific_stack():
    script = """
import sys
import rinexpy as rp
assert 'load' in dir(rp) and 'load' not in vars(rp)
assert rp.RTCM3Decoder().feed(b"") == []
assert not {'numpy', 'pandas', 'numba', 'xarray'}.intersection(sys.modules)
from rinexpy.gpt2w import gpt2w
assert rp.gpt2w is gpt2w
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_cli_help_does_not_initialize_readers():
    script = """
import sys
from rinexpy.cli import main
try:
    main(["rtcm3", "--help"])
except SystemExit as exc:
    assert exc.code == 0
else:
    raise AssertionError("missing help")
assert not {'numpy', 'pandas', 'numba', 'xarray'}.intersection(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script], text=True, capture_output=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "--reference-time" in result.stdout
