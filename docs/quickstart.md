# Quickstart

Run `uv run python` at the repository root after [installation](installation.md).
Each example uses bundled data. The last example needs a NetCDF engine.

## 1. Inspect a file

```python
import rinexpy as rp

path = "tests/data/demo.10o"
print(rp.rinexinfo(path)["rinextype"])  # obs
print(rp.gettime(path))                 # two timestamps, 30 seconds apart
obs = rp.load(path)
print(obs.C1.sel(sv="G07").values)
```

`C1` is a RINEX 2 pseudorange in metres. A missing value appears as
`NaN`. Use `gettime(path, precise=True)` to retain nanoseconds and any
extra RINEX 4.02 picoseconds in the `time_residual_ps` coordinate.

## 2. Filter a day of observations

```python
import rinexpy as rp

path = "tests/data/CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz"
obs = rp.load(path, use="G", meas=["C1C", "L1C"], interval=60, useindicators=True)
print(obs.sizes["time"], obs.sizes["sv"])  # 1440 32
print(obs.C1C.count("time").values)
```

The file has 2,880 epochs at 30-second spacing. `interval=60` selects
a minimum spacing in seconds. It does not fill gaps. `C1C` contains code
ranges in metres and `L1C` contains phase in cycles. Keep the original
lock indicators when investigating a jump in phase.

## 3. Count epochs without keeping every measurement

```python
import rinexpy as rp

path = "tests/data/CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz"
blocks = rp.iter_obs_chunks(path, chunk_size=256, use="G", meas="C1C")
print(sum(part.sizes["time"] for part in blocks))  # 2880
```

Each block has its own satellite labels. For a collection of files from
one site, see [streaming and deferred reads](tooling/streaming.md).

## 4. Compute a position with broadcast orbits

```python
import rinexpy as rp

nav = rp.rinexnav("tests/data/14601736.18n", records=True)
index = rp.BroadcastEphemeris(nav, respect_health_updates=True)
fix = rp.spp_from_rinex(
    "tests/data/14601736.18o", index, epoch=0, selection="available"
)
print(fix.status.item(), fix.n_used.item())  # ok 5
if fix.status.item() == "ok":
    print(fix.position.values[0])           # Earth-fixed X, Y and Z in metres
```

The index can serve multiple station files. `selection="available"` uses
the broadcast history available at transmission. The solver returns a
status for each requested epoch. Check it before using the coordinates.
See [positioning](positioning/spp.md) for the choice of orbit and health policy.

## 5. Save and reopen a NetCDF file

Use `uv run --extra netcdf python` if your environment lacks a NetCDF engine.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import rinexpy as rp

with TemporaryDirectory() as folder:
    target = Path(folder) / "demo.nc"
    original = rp.load("tests/data/demo.10o", out=target)
    with rp.load(target) as saved:
        print(saved.sizes["time"])  # 2
        assert saved.sizes == original.sizes
```

The context manager closes the file before the temporary directory is
removed. For larger jobs, see [batch conversion and storage](tooling/io.md).
