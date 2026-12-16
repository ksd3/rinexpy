# RINEX observation files

`rp.load` and `rp.rinexobs` read RINEX 2, 3 and 4 observations into
an xarray dataset. Every observable is a two-dimensional array indexed
by `time` and `sv`. A missing measurement is `NaN`. Count valid entries
before interpreting the length of either axis.

## Select signals and keep tracking information

```python
import rinexpy as rp

path = "tests/data/CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz"
obs = rp.rinexobs(path, use="G", meas=["C1C", "L1C"], useindicators=True)
print(obs.C1C.count().item(), obs.L1C.count().item())
print(obs.L1Clli.sel(sv="G07").dropna("time").values[:5])
```

| Field | Interpretation |
|---|---|
| `sv` | A constellation letter and satellite number such as `G07` or `E12` |
| `time` | Epoch labels in the file’s declared time system. Check `obs.attrs["time_system"]` before combining sources. |
| `C1C`, `L1C` | Pseudorange in metres and carrier phase in cycles, respectively |
| `L1Clli` | First indicator digit. Bit 0 on a phase observation marks possible loss of lock. A missing digit is distinct from zero. |
| `L1Cssi` | Second indicator digit for received signal strength. The separate `S1C` observation has its own declared unit. |
| `epoch_flag`, `receiver_clock_offset` | Optional time coordinates for epoch flags and clock offsets in seconds |
| `time_residual_ps` | Extra 0–999 picoseconds beyond the nanosecond coordinate for high-precision RINEX 4.02 data |

With `useindicators=True`, a first digit supplied on a non-phase measurement
can also produce a variable such as `C1Clli`. Keep it for export. Only apply
phase lock logic to carrier phases. RINEX 2 uses shorter labels such as `C1`
and `L1`. A two-character label alone cannot identify the tracking mode.

The `position` attribute is an approximate Earth-fixed coordinate from
the header. Use `rp.rinexheader(path)` to inspect the original declarations.
Check `dcbs_applied` and `pcvs_applied` before applying further bias or
antenna corrections to a station product.

## Filter while reading

- `use="G"` keeps GPS. `use={"G", "E"}` keeps GPS and Galileo.
- `meas` selects prefixes. `"L1"` can match multiple tracking modes.
- `tlim=(start, end)` includes both endpoints. Use the time scale of the file.
- `interval=60` keeps observations at least 60 seconds apart. Gaps and
  irregular sampling can change the number of selected epochs.
- Both values of the legacy `fast` argument use one pass for RINEX 2.
  Choose acceleration separately in [installation](../installation.md).

For an epoch-only scan, use `rp.gettime(path)`. The default observation
array has microsecond precision. `rp.gettime(path, precise=True)` returns a
DataArray with nanosecond time and any finer residuals. Compact scans skip
measurement differences, so a successful scan alone cannot verify the values.

## Compression and large files

The opener inspects the container signature. Plain text, gzip, bzip2, ZIP and
Compact RINEX support [streaming](../tooling/streaming.md). ZIP reads use
the first regular member. Extract separate station files first if you need
every member. Unix compress (`.Z`) requires the `lzw` extra and can allocate
the entire payload.

Compact RINEX 1 and 3 can be decoded by the library itself. An installed
native extension can accelerate decoding. Use `--extra hatanaka` for
compression when writing `.crx` or `.YYd`, including `.crx.gz`.

## Write an edited observation file

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import rinexpy as rp

obs = rp.load("tests/data/demo.10o", useindicators=True)
with TemporaryDirectory() as folder:
    dest = rp.to_rinex_obs(obs, Path(folder) / "copy.10o.gz")
    copy = rp.load(dest, useindicators=True)
    print(copy.sizes["time"], copy.sizes["sv"])  # 2 14
```

The writer defaults to the input major version or 3 for an unlabelled dataset.
Choose `version=2`, `3` or `4` with compatible signal names. Version 4 writes
RINEX 4.02 and preserves picosecond remainders. For compact version 4
output use RNXCMP 4.2.0 or newer when checking the expansion externally.

Text export omits epochs with no retained observations. It rounds stored
fields to three decimals after applying declared scale factors. Retain
the per-variable `scale_factors` metadata when a file uses finer precision.
A value that overflows its field normally stops export. `wrap_phase=True`
permits a whole-cycle shift for carrier phase and marks a discontinuity.
The original absolute phase count cannot be recovered from that output.

Use [NetCDF or Zarr](../tooling/io.md) for labelled arrays or
[quality control](../quality/qc.md) to check jumps before export.
