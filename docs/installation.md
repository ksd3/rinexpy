# Installation

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) from a
checkout of the repository. The package requires Python 3.11 or newer.
The checkout targets Python 3.13 by default.

```sh
git clone https://github.com/ksd3/rinexpy
cd rinexpy
uv sync --frozen
uv run --no-sync rinexpy times tests/data/demo.10o
```

The sample has two epochs 30 seconds apart. The base library needs NumPy,
xarray and python-dateutil. A checkout also installs the development group
by default. To check the runtime dependencies alone, use
`uv run --no-dev rinexpy times tests/data/demo.10o`.

## Choose extras

Pass the extras you want together. For example, use
`uv sync --extra lazy --extra gzip --extra netcdf` for multi-file queries
and NetCDF export. `uv sync --all-extras` includes the compiler-dependent
native package. The `all` extra alone is a smaller convenience group.

| Extra | What it adds |
|---|---|
| `native` | Local C++17 extension for observation decoding, Compact RINEX, precise products, positioning and other kernels |
| `gzip` | ISA-L acceleration for gzip where available |
| `lazy` | Dask arrays for deferred observation reads with `load_lazy` |
| `hatanaka` | External Compact RINEX tools, including compression for writing `.crx` and `.YYd` |
| `lzw` | Unix compress input, including older `.Z` files |
| `netcdf` | NetCDF4 engine for grouped products and batch conversion |
| `zarr` | Zarr storage |
| `ocean` | Ocean tide loading with pyhardisp |
| `plot`, `geo` | Matplotlib figures and pymap3d helpers, respectively |
| `jit` | Optional Numba observation decoder |
| `all` | `lzw`, `netcdf`, `geo` and `plot` |

Plain RINEX, gzip, bzip2, ZIP and Compact RINEX 1 and 3 decoding are
available without compiling the extension. A Compact RINEX file inside
Unix compress still needs `lzw` for the outer container.

## Enable accelerated reading

Installing the native package makes compatible kernels available. Opt in
to the native fixed-width observation decoder before starting Python.
For a POSIX shell, run the following commands.

```sh
uv sync --frozen --extra native --extra gzip
export RINEXPY_USE_NATIVE=1
uv run --no-sync rinexpy backends
```

In PowerShell, set the variable for the current shell this way.

```powershell
uv sync --frozen --extra native --extra gzip
$env:RINEXPY_USE_NATIVE = "1"
uv run --no-sync rinexpy backends
```

In the JSON output, check `fixed_width_observations` for the selected
decoder, `gzip_reader` for the compression implementation and `native_kernels`
for individual capabilities. Compact RINEX, RTCM and other kernels can use
an installed extension automatically. Setting `RINEXPY_USE_NATIVE=0` only
turns off the default native fixed-width path. For a comparison without
the extension, use a separate environment with no `native` extra.

Use `uv run --no-sync` to keep the environment you just inspected, or
repeat the extras on `uv run`. To try the Numba path, select the `jit`
extra and set `RINEXPY_USE_JIT=1`. Allow for compilation on the first read.

## Troubleshooting

- If there is no local C++17 compiler, leave out `native` and run the
  [quickstart](quickstart.md) using the portable readers.
- After pulling changes to `native/`, rebuild with
  `uv sync --extra native --extra gzip --reinstall-package rinexpy-native`.
  Include any other extras you use. Check `rinexpy backends` again.
- If `load_lazy` reads immediately, check for `dask` in the package list
  and use observation paths. Other product types are read eagerly.
- For cross-version testing, use `uv run --python 3.12 python -m pytest -q`.
  See the [contributing guide](project/contributing.md) for the full matrix.

Continue to the [quickstart](quickstart.md) or [performance measurements](internals/benchmarks.md).
