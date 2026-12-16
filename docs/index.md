# rinexpy

Read a GNSS observation file, convert a receiver log or estimate a station
position with Python. The readers return xarray datasets with time and
satellite labels. Most examples use files included in the repository.

[Install with uv](installation.md) · [Run the quickstart](quickstart.md) ·
[Find a Python function](reference/top-level.md) · [Use the CLI](tooling/cli.md)

## Start with one station

The Cebreros file contains a full day of observations. Requesting GPS code
and carrier phase only saves decoding and storing unrelated signals.

```python
import rinexpy as rp

obs = rp.load(
    "tests/data/CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz",
    use="G", meas=["C1C", "L1C"], interval=60,
)
print(obs.sizes["time"], obs.sizes["sv"])  # 1440 32
```

Use `obs.C1C.count("time")` to see how many ranges each satellite actually
contributed. A dataset with 1,440 epochs can contain fewer than 1,440 valid
ranges for any given satellite.

## Choose a workflow

| I have… | I want to… | Start here |
|---|---|---|
| A large RINEX 2, 3 or 4 file | Count observations in bounded blocks | [Streaming](tooling/streaming.md) |
| Several days from one station | Read just the files covering my query | [Dask and storage](tooling/io.md) |
| A field recording | Turn UBX or RTCM3 messages into observations | [Command-line examples](tooling/cli.md) |
| Observations and broadcast navigation | Solve for a GPS position or velocity | [Single-point positioning](positioning/spp.md) |
| Two receivers | Estimate a baseline and inspect ambiguity status | [RTK](positioning/rtk.md) |
| Observations, precise orbits and clocks | Estimate a static position and atmospheric delay | [PPP](positioning/ppp.md) |
| A sudden jump in phase | Check lock, sampling gaps and cycle slips | [Quality control](quality/qc.md) |
| Two precise products | Compare clocks, positions or range errors | [Orbit and clock products](formats/sp3-clk.md) |
| Reflected signals | Estimate reflector height from signal strength | [GNSS reflectometry](positioning/gnssr.md) |

## Check a result

The [research examples](research.md) cover cycle slips, the May 2024
storm, GPS orbit and clock errors, and station position checks.

[Benchmarks](internals/benchmarks.md) explain which comparisons checked all
measurements and which measured time only. The
[change report](https://github.com/ksd3/rinexpy/blob/main/IMPROVEMENTS.md)
records the original field problems, corrections and measurements. See the
[changelog](project/changelog.md) for changes that may affect existing scripts.

rinexpy grew from [GeoRinex](https://github.com/geospace-code/georinex).
If you use the readers in research, please also cite the
[upstream project](https://doi.org/10.5281/zenodo.2580306). The repository
uses the MIT license.
