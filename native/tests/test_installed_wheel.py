"""Run against an installed wheel, including on other supported Python versions.

Build on 3.13 and run on 3.12 to check that the packaged extension imports.

    uv build --python 3.13 --wheel --out-dir native/dist native
    uv run --isolated --no-project --python 3.12 --with pytest --with native/dist/*abi3*.whl python -I -m pytest native/tests
"""

from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import rinexpy_native


def test_stable_abi_wheel_uses_a_portable_module_filename():
    metadata = distribution("rinexpy-native").read_text("WHEEL")
    assert metadata is not None
    if "-abi3-" in metadata:
        extension = Path(rinexpy_native._ext.__file__)
        assert extension.name in {"_ext.abi3.so", "_ext.pyd", "_ext.abi3.pyd"}


def test_installed_extension_decodes_an_observation_with_both_indicators():
    cell = np.frombuffer(b"  20981234.62517", dtype=np.uint8)
    actual = rinexpy_native.decode_obs_batch(cell, 1, 1)
    np.testing.assert_array_equal(actual, [[20_981_234.625, 1.0, 7.0]])
