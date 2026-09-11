"""Preserve receiver digits in non-phase LLI positions only where supplied."""

from io import StringIO

import numpy as np
import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import _native, _obs, _obs3_blocks

from .test_observation_scales import _cell, _record


def _station():
    # STR2 (Trimble NetR9) reports a literal 0 after pseudoranges.
    # TSKB has 4 in the C2W, D2W and S2W positions in RINEX 3.02.
    text = (
        _record("     3.02           OBSERVATION DATA    M", "RINEX VERSION / TYPE")
        + _record("G    6 C1C L1C C2W L2W D2W S2W", "SYS / # / OBS TYPES")
        + _record("R    2 C1C L1C", "SYS / # / OBS TYPES")
        + _record("", "END OF HEADER")
    )
    for second in (0, 1, 2):
        flag = "4 " if second == 1 else "  "
        text += f"> 2018 07 19 00 00 {second:02d}.0000000  0  2\n"
        text += "G09" + _cell(23_970_102.086, " 7") + _cell(12.5, "06")
        text += _cell(23_970_102.086, flag) + _cell(24.5, " 8")
        text += _cell(-929.719, flag) + _cell(26.1, flag) + "\n"
        text += "R24" + _cell(21_404_111.359, "06" if second == 2 else " 6")
        text += _cell(14.5) + "\n"
    return text


@pytest.mark.parametrize("backend", ["numpy", "jit", "native"])
def test_optional_columns_across_batches_and_constellations(monkeypatch, tmp_path, backend):
    if backend == "native":
        pytest.importorskip("rinexpy_native")
    if backend == "jit":
        pytest.importorskip("numba")
    monkeypatch.setattr(_obs, "_BATCH_BYTES", 16)
    monkeypatch.setattr(_obs3_blocks, "_BATCH_CELLS", 1)
    path = tmp_path / "station.rnx"
    path.write_text(_station(), encoding="ascii")
    options = {"use_native": backend == "native", "use_jit": backend == "jit"}
    ds = rp.rinexobs3(path, useindicators=True, **options)
    assert ds.sv.values.tolist() == ["G09", "R24"]
    for name in ("C2Wlli", "D2Wlli", "S2Wlli"):
        np.testing.assert_equal(ds[name].values[:, 0], [np.nan, 4, np.nan])
        assert np.isnan(ds[name].values[:, 1]).all()
        assert ds[name].attrs["systems"] == "G"
        assert "Raw digit" in ds[name].attrs["long_name"]
    assert ds.C1Clli.attrs["systems"] == "GR"
    assert np.isnan(ds.C1Clli.values[:, 0]).all()
    np.testing.assert_equal(ds.C1Clli.values[:, 1], [np.nan, np.nan, 0])
    np.testing.assert_equal(ds.C1Cssi.values[:, 1], [6, 6, 6])
    assert np.isnan(ds.L2Wlli.values).all()
    selected = rp.rinexobs3(path, meas=["C1", "D"], useindicators=True, **options)
    xr.testing.assert_identical(selected, ds[[name for name in ds if name.startswith(("C1", "D"))]])
    assert "C1Clli" not in rp.rinexobs3(path, use="G", useindicators=True, **options)
    assert not any(name.endswith(("lli", "ssi")) for name in rp.rinexobs3(path, **options))


def test_streamed_columns_depend_on_supplied_digits_in_each_chunk():
    chunks = list(rp.iter_obs_chunks(StringIO(_station()), chunk_size=1, useindicators=True))
    assert len(chunks) == 3
    assert "C1Clli" not in chunks[0] and "D2Wlli" not in chunks[0]
    assert "D2Wlli" in chunks[1] and "C1Clli" not in chunks[1]
    assert "C1Clli" in chunks[2] and "D2Wlli" not in chunks[2]
    combined = xr.concat(chunks, dim="time", join="outer", coords="minimal")
    bulk = rp.rinexobs3(StringIO(_station()), useindicators=True)
    for name in bulk:
        np.testing.assert_equal(combined[name].values, bulk[name].values)


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("suffix", [".rnx", ".crx.gz"])
def test_raw_digits_survive_plain_and_compact_exports(monkeypatch, tmp_path, version, suffix):
    if "crx" in suffix:
        pytest.importorskip("hatanaka")
    original = rp.rinexobs3(StringIO(_station()), useindicators=True)
    out = rp.to_rinex_obs(original, tmp_path / f"station{suffix}", version=version)
    xr.testing.assert_equal(rp.load(out, useindicators=True), original)
    if suffix == ".rnx":
        lines = out.read_text().splitlines()
        gps = [s for s in lines if s.startswith("G09")]
        assert gps[0][17::16] == " 0    "
        assert gps[1][17::16] == " 04 44"
        assert next(s for s in reversed(lines) if s.startswith("R24"))[17:19] == "06"
        monkeypatch.setattr(_native, "format_obs_rows", None)
        portable = rp.to_rinex_obs(original, tmp_path / "portable.rnx", version=version)
        assert portable.read_bytes() == out.read_bytes()
