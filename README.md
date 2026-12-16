# rinexpy

Read RINEX observations into labelled xarray datasets, process receiver
recordings, and estimate GNSS positions, motion and atmospheric delays.
rinexpy grew out of [GeoRinex](https://github.com/geospace-code/georinex).

[Documentation](https://rinexpy.readthedocs.io/en/latest/) ·
[Worked examples](examples/) · [Changes and measurements](IMPROVEMENTS.md)

## Try a GPS fix

From a checkout with [uv](https://docs.astral.sh/uv/) and Python 3.11 or later,
run these commands. Both input files are included.

```sh
git clone https://github.com/ksd3/rinexpy
cd rinexpy
uv run rinexpy spp tests/data/14601736.18o tests/data/14601736.18n --selection available --respect-health-updates
```

The first epoch uses five GPS satellites. The observation file provides measured
ranges. The navigation file provides the satellite orbits and clocks. The
selection flags restrict the fix to broadcasts available at that time and
retire an orbit after a health warning.

## Read the signals you need

This example reads one day at Cebreros, Spain. It keeps GPS code and carrier
phase at one-minute spacing. The source is a gzip-compressed Compact RINEX file.

```python
import rinexpy as rp

path = "tests/data/CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz"
obs = rp.load(path, use="G", meas=["C1C", "L1C"], interval=60)
print(obs.sizes["time"], obs.sizes["sv"])  # 1440 32
print(obs.C1C.count("time"))               # valid ranges per satellite
```

| Task | Python entry point | Guide |
|---|---|---|
| Process a file larger than RAM | `iter_obs_chunks` | [Streaming](docs/tooling/streaming.md) |
| Select one day from a collection | `load_lazy` with Dask | [Multi-file reads](docs/tooling/io.md) |
| Convert raw receiver observations | `load_ubx`, `load_rtcm3` | [CLI](docs/tooling/cli.md) |
| Estimate position or velocity | `spp_from_rinex`, `tdcp_from_rinex` | [GPS positioning](docs/positioning/spp.md) |
| Compare two stations | `rtk_from_rinex` | [RTK](docs/positioning/rtk.md) |
| Estimate a static position and wet delay | `ppp_solve` | [PPP](docs/positioning/ppp.md) |
| Study the ionosphere, reflections or orbit errors | `roti`, `code_leveled_tec`, `reflector_heights`, `sisre` | [Research examples](examples/README.md) |

## Install and accelerate

The base package includes a Python Compact RINEX decoder. The optional
native extension builds locally with a C++17 compiler. To enable native
fixed-width observation parsing in a POSIX shell and inspect the configuration,
run the following commands.

```sh
uv sync --extra native --extra gzip --extra lazy
export RINEXPY_USE_NATIVE=1
uv run --no-sync rinexpy backends
```

Keep the environment variable set for subsequent reads. Some kernels,
including Compact RINEX, detect a compatible installed extension automatically.
See [installation](docs/installation.md) for optional dependencies and PowerShell.

## Performance and verification

Across 14 observation workloads with matching results, the median speedup over
`46b6fe5` was **5.50×** with native parsing and **5.13×** without the native
extension, ISA-L or Numba. Three workloads changed output and were excluded.
On 136 archives the expanded text matched GSI CRX2RNX byte for byte.
These measurements used Linux x86-64. See [benchmarks](docs/internals/benchmarks.md)
for the workloads, comparison limits and reproduction commands.

## Compatibility

The main readers and writers cover the following products.

- RINEX 2, 3, and 4 OBS/NAV
- SP3-a/c/d
- RINEX clock products (`.clk`)
- IONEX (`.inx`) TEC maps
- ANTEX (`.atx`) phase-center variation
- gzip, bzip2 and ZIP archives, plus Unix compress (`.Z`) with `lzw`.
- Compact RINEX 1 and 3 decoding, plus compression with `hatanaka`.
- RINEX MET weather logs, station coordinates in SINEX and receiver clocks.
- NTRIP v1/v2 clients, NetCDF product groups and Zarr output.
- Open text streams for observation data.

Supported subsets include the following messages and products.

- RTCM 3.x. Decoders for 1004 (extended L1/L2 RTK obs), 1005, 1006,
  1019, 1020, 1029 (text), 1033, 1230 (GLONASS code-phase biases),
  the full MSM 1-7 family (1074-1134 + 1077-1137 etc.), the SSR
  family (1057-1068 GPS+GLONASS, 1240-1263 Galileo/QZSS/SBAS/BeiDou),
  and IGS-SSR MT 4076. Other IDs come back with raw payload bytes.
- RTCM 2.x. Decoders for messages 1, 3, 9 (DGPS pseudorange / ECEF /
  high-rate corrections). Other types come back as raw 24-bit data
  words. Hamming parity is NOT validated.
- SBAS L1. Message types 1, 2-5, 6, 7, 9, 17, 18, 24, 25, 26
  (PRN mask, fast corrections, integrity, GEO ranging, almanacs,
  iono grid, long-term + iono delays). RTCA DO-229E §A.4.
- NMEA-0183. GGA, RMC, GSA, GSV, VTG.
- UBX, SBF, NovAtel OEM. Binary framing plus checksum plus a small
  set of high-value records (NAV-PVT, NAV-SAT, RXM-RAWX, RXM-SFRBX
  for UBX; PVTGeodetic, MeasEpoch, GPSNav for SBF; BESTPOS, BESTXYZ,
  RAWEPHEM for NovAtel). Other IDs return raw payload bytes.
- BINEX. Framing, ubnxi, and checksum; bodies returned as raw bytes.
- BeiDou D1 subframe 1 + D2 page 1 (clock + iono).
- GPS LNAV (subframes 1-3), CNAV (MT 10, 11), CNAV-2 (subframe 2).
- Galileo F-NAV (page 1, 2), I-NAV (word 1, 4).
- GLONASS L1OF/L2OF strings 1, 2, 3 (X/Y/Z + velocity +
  acceleration, sign-magnitude encoding per ICD §4.4).
- NavIC / IRNSS subframes 1 and 2; subframes 3/4 returned with
  message-id + raw payload for downstream dispatch.
- RINEX 4 NAV. STO, EOP, ION (Klobuchar / NeQuick-G / BDGIM) per
  RINEX 4.01 §5.
- GPT2w empirical met grid. The grid file (`gpt2_5w.grd`) is user-
  supplied from the VMF Data Server; not shipped here.
- DCB autodownload. Daily SINEX-BIAS from IGS BKG (MGEX CAS rapid)
  for dates from 2017 on, and monthly CODE P1-P2 / P1-C1 / P2-C2
  from AIUB for earlier dates. CDDIS path is wired but requires
  NASA Earthdata Login in `~/.netrc`.

## More examples

Process a day in blocks. Each block has its own satellite coordinates.
A running total keeps memory bounded even when a satellite disappears.

```python
import rinexpy as rp

path = "tests/data/CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz"
epochs = 0
for block in rp.iter_obs_chunks(path, chunk_size=256, use="G", meas="C1C"):
    epochs += block.sizes["time"]
print(epochs)  # 2880
```

For workflows that start from arrays, `spp_solve` and `rinexpy.rtk.rtk_fix`
remain available. The [API guide](docs/reference/top-level.md) covers the
file-oriented functions and the [cookbook](docs/cookbook.md) has more recipes.

## CLI

```sh
uv run rinexpy --help
uv run rinexpy info tests/data/demo.10o
uv run rinexpy times tests/data/demo.10o
uv run rinexpy tdcp tests/data/14601736.18o tests/data/14601736.18n
```

[All commands](docs/tooling/cli.md) include examples of receiver conversion,
clock comparisons, positioning and NetCDF output.

## Tests and documentation

```sh
uv run python -m pytest -q
uv run --all-extras --with georinex==1.16.2 python -m pytest tests/test_parity.py -q
uv run ruff check src tests examples benchmarks
uv run ruff format --check src tests examples benchmarks
uv run mkdocs build --strict
uv run mkdocs serve
```

The [contributing guide](CONTRIBUTING.md) covers the full test environment,
benchmarking and commit conventions. Some tests need optional dependencies or
cached public data.

## Citation

If you use `rinexpy` in academic work please also cite the upstream
georinex for the original readers:
[doi:10.5281/zenodo.2580306](https://doi.org/10.5281/zenodo.2580306).

## License

MIT.
