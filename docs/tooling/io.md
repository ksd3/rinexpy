# NetCDF, Zarr and Dask

Use NetCDF to keep several products from one station together, Zarr for
chunked array storage, and Dask to delay reading observation files until a
query needs them.

## NetCDF

Install the `netcdf` extra or a compatible h5netcdf engine. `rp.load` can
write a named product group while parsing. For example, store observations
and broadcasts in one file.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import rinexpy as rp

with TemporaryDirectory() as folder:
    archive = Path(folder) / "station.nc"
    rp.load("tests/data/14601736.18o", out=archive)
    rp.load("tests/data/14601736.18n", out=archive)
    products = rp.load(archive)
    try:
        print(sorted(products))  # ['nav', 'obs']
    finally:
        for dataset in products.values():
            dataset.close()
```

A single product returns a dataset, which supports `with rp.load(path) as ds`.
Multiple products return a dictionary keyed by lower-case product name.
Use `rp.rinexobs(path)` or `rp.rinexnav(path)` to select just one group.
The reader also handles MET, SP3 and CLK products. Stored indicators are
preserved on selection. A new group can be added to an existing file.
Writing an existing group fails by default. `overwrite=True` replaces
the destination file, including other groups.

## Parallel batch conversion

```python
from tempfile import TemporaryDirectory
import rinexpy as rp

if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        paths = rp.batch_convert("tests/data", "demo.10?", folder,
                                 workers=2, raise_on_error=True)
        print([p.name for p in paths])
```

Run the parallel example from an importable script. With piped input,
the converter may run serially. The default `workers=None` and `workers=1`
are serial. Zero uses the available CPUs. A shared `.nc` target also
serializes writes. Directory output keeps relative subdirectories and
rejects collisions. By default the function logs file errors and returns
successful paths. `raise_on_error=True` also reports an empty selection.
For decimation during export, call `rp.load(source, out=dest, interval=60)`.

## Zarr

Install `zarr`. New stores default to format 2. Request `zarr_format=3`
with compatible Zarr and xarray versions. The wrapper accepts a path or a
URL supported by the filesystem driver, plus optional `storage_options`.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import xarray as xr
import rinexpy as rp

with TemporaryDirectory() as folder:
    data = rp.load("tests/data/demo.10o")
    store = rp.to_zarr(data, Path(folder) / "day.zarr",
                       chunks={"time": 1}, mode="w-")
    with xr.open_zarr(store, chunks=None) as saved:
        print(saved.sizes["time"])  # 2
```

`mode="w-"` protects an existing destination. The default `"w"` replaces
it. `"a"` adds or replaces variables. Use `xr.open_zarr` to read a store.
For an eager input, on-disk chunk sizes work without Dask.

## Dask-backed multi-file reads

Install `lazy`. Keep each station in a separate collection. The following
example points at one bundled file. Extend the list with other days
from the same station.

```python
import rinexpy as rp

paths = ["tests/data/CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz"]
days = rp.load_lazy(paths, use="G", meas=["C1C", "L1C"], strict=True)
hour = days.sel(time="2018-07-19T12").compute()
print(hour.sizes["time"])  # 120
```

Pass signal filters to `load_lazy` so workers avoid unrequested columns.
The time index is sorted and exact ties keep the first input. Decimation
restarts for each file. `strict=True` rejects unreadable inputs and
conflicting station identifiers. Incompatible corrections, conflicting
channels and files that change before computation can also raise errors.

Each worker must see the same absolute paths. A time slice can skip
unrelated files, but a worker can still decode a whole selected file.
`chunk_size` controls Dask array chunks. It does not cap the file decoder’s
working memory. Use [streaming](streaming.md) when one file exceeds RAM.
Without Dask, the function loads eagerly. Inputs other than observation
files are read eagerly before chunking.
