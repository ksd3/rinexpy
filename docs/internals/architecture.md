# Architecture

`rinexpy` is layered. Each layer depends only on the ones below it. The
core is small: file I/O, epoch parsing, xarray glue. Every new feature
lands as its own module rather than growing the existing ones, so the
public surface scales while the core stays at a few hundred lines.

```
                +------------------------------------------------------+
                |                       cli.py                         |
                +------------------------------------------------------+
                |                       api.py                         |
                +------------------------------------------------------+
                |   readers (obs2/3, nav2/3/4, sp3, clk, ionex, antex, |
                |            met, eop)                                 |
                |   streaming, writer, tools                           |
                |   positioning, rtk, multifreq, lambda_ar, interp,    |
                |   keplerian, ppp, kalman, kalman_multignss,          |
                |   kalman_ztd, ssr, snapshot, vrs, gnssr,             |
                |   antex_calibrate, time_transfer, network_dd, has    |
                |   geodesy, gpstime, gpt2w, tides, otl                |
                |   rtcm3, ntrip, nmea                                 |
                |   ubx, sbf, novatel, binex, rtcm2, sbas, gw10        |
                |   beidou, gps_lnav, gps_cnav, gps_cnav2,             |
                |   galileo_nav, glonass, navic                        |
                |   dcb, dcb_download, cors                            |
                |   qc, spoofing                                       |
                |   imu, imu_tight, realtime                           |
                +------------------------------------------------------+
                |   headers, netcdf, plots, zarr_io, lazy, asyncio     |
                |   nav_writer, plugins                                |
                +------------------------------------------------------+
                |   _io, _time, _common, _jit, _native, _errors        |
                +------------------------------------------------------+
                |   _version, _types                                   |
                +------------------------------------------------------+
```

## Layers in detail

### Layer 0, primitives

| Module | Role |
| --- | --- |
| `_types` | shared type aliases (`FileLike`, `TimeLimit`, ...) |
| `_version` | first-line sniff: RINEX / CRINEX / SP3 version + filetype |

### Layer 1, I/O and helpers

| Module | Role |
| --- | --- |
| `_io` | `opener(path)` context manager: gzip / bz2 / zip / Z / Hatanaka |
| `_time` | epoch parsers (positional `datetime` plus int-ns variants) and the `normalize_*` helpers |
| `_common` | Fortran float, time-system detection, RAM check, globbing |
| `_jit` | optional numba kernel (opt-in via `RINEXPY_USE_JIT=1` or `use_jit=True`) |
| `_native` | dispatcher for the C++ extension (when `[native]` is installed) |
| `_errors` | `LineCountingStream` and `format_parse_error` for file:line context in error messages |

### Layer 2, headers / NetCDF / plot / lazy

| Module | Role |
| --- | --- |
| `headers` | RINEX OBS / NAV header parsers and the public `rinexinfo` / `rinexheader` |
| `netcdf` | `write_dataset` with safe group merge |
| `plots` | matplotlib helpers (lazy import, optional) |
| `zarr_io` | Zarr writer for cloud workflows |
| `lazy` | dask-backed multi-file reader |
| `asyncio` | thread-pool `aload` / `aload_many` wrappers |
| `nav_writer` | RINEX 3 NAV writer |
| `plugins` | plugin discovery via Python entry points |

### Layer 3, readers, math, and tooling

The bulk of the library. Each module is self-contained and
depends only on the layers below.

#### Format readers

| Module | Role |
| --- | --- |
| `obs2`, `obs3` | RINEX 2 / 3 / 4 OBS readers |
| `nav2`, `nav3`, `nav4` | RINEX 2 / 3 / 4 NAV readers |
| `sp3` | SP3-a / SP3-c / SP3-d ephemeris reader and writer |
| `clk` | RINEX clock product reader plus linear interpolation |
| `ionex` | IONEX TEC map reader plus bilinear interpolation |
| `antex` | ANTEX antenna PCV reader and applicator |
| `antex_calibrate` | ANTEX PCV fit from residuals plus writer |
| `met` | RINEX MET surface met data reader |
| `eop` | IERS Bulletin A / EOP C04 reader and interpolation |
| `gpt2w` | GPT2w empirical met grid reader and evaluator |
| `streaming` | per-epoch generator for OBS 3 |
| `writer` | RINEX 2 / 3 OBS writer |
| `tools` | `validate_file`, `concat_files`, `diff_datasets` |

#### Streaming and receiver formats

| Module | Role |
| --- | --- |
| `rtcm3` | RTCM 3 framing and decoders (1004, 1005, 1006, 1019, 1020, 1029, 1033, 1230, MSM 1-7, SSR 1057-1068, SSR 1240-1263, IGS-SSR MT 4076) |
| `rtcm2` | Legacy RTCM 2.x DGPS decoder (types 1, 3, 9) |
| `ntrip` | NTRIP v1 / v2 client (sync `stream` and asyncio `astream`) |
| `nmea` | NMEA-0183 ASCII sentence decoder |
| `ubx` | u-blox UBX binary decoder |
| `sbf` | Septentrio SBF decoder |
| `novatel` | NovAtel OEM binary decoder |
| `binex` | UNAVCO BINEX framing decoder |
| `sbas` | SBAS L1 message decoder |
| `gw10` | Furuno GW-10 framed SBAS L1 extractor |
| `has` | Galileo HAS message decoder |

#### Raw nav subframes

| Module | Role |
| --- | --- |
| `gps_lnav`, `gps_cnav`, `gps_cnav2` | GPS LNAV / CNAV / CNAV-2 |
| `galileo_nav` | Galileo F-NAV / I-NAV |
| `glonass` | GLONASS L1OF / L2OF strings |
| `beidou` | BeiDou D1 / D2 |
| `navic` | NavIC subframes |

#### Math and positioning

| Module | Role |
| --- | --- |
| `interp` | Lagrange SP3 interpolation |
| `keplerian` | Keplerian to ECEF conversion |
| `geodesy` | ECEF / LLA, az / el, DOP, Klobuchar, Saastamoinen, Niell, VMF1, ECI rotation, phase wind-up |
| `gpstime` | GPS week, leap seconds, 10-bit rollover |
| `spp`, `tdcp`, `rtk_rinex` | File-based GPS fixes, phase velocity and short baselines |
| `broadcast`, `orbit_comparison` | Broadcast indexing and orbit comparisons |
| `positioning` | SPP solver with RAIM, code-only PPP, static-batch PPP with AR |
| `rtk` | float RTK, `rtk_fix` with LAMBDA, `SequentialRTK` |
| `ppp` | static GPS PPP driver |
| `ppp_rtk` | PPP + RTK fusion |
| `kalman`, `kalman_ztd`, `kalman_multignss` | PPP EKFs |
| `multifreq` | wide-lane / narrow-lane / Melbourne-Wuebbena / TCAR |
| `lambda_ar` | single-frequency LAMBDA |
| `snapshot` | A-GPS code-phase-only short-data SPP |
| `vrs` | VRS synthesis |
| `network_dd` | joint multi-baseline DD solver |
| `gnssr` | GNSS reflectometry reflector height |
| `time_transfer` | P3 + common-view |
| `imu`, `imu_tight` | GNSS / IMU EKFs |
| `realtime` | NTRIP loop plus `RealtimeOrbitClock` cache |
| `cors` | IGS daily RINEX fetcher |

#### Atmosphere and corrections

| Module | Role |
| --- | --- |
| `tides` | solid Earth + pole + ocean-pole tides |
| `otl` | ocean tide loading from Scherneck BLQ files |
| `ssr` | `SSRCorrections` composer over decoded RTCM3 SSR |
| `dcb`, `dcb_download` | SINEX-BIAS reader, CODE monthly reader, IGS BKG / AIUB / CDDIS downloader |

#### Quality

| Module | Role |
| --- | --- |
| `qc` | cycle slip detectors, multipath combinations, Hatch filter |
| `spoofing` | SNR uniformity, position jumps, clock drift, AGC heuristics |

### Layer 4, public dispatch

| Module | Role |
| --- | --- |
| `api` | `load`, `rinexnav`, `rinexobs`, `gettime`, `batch_convert` |

### Layer 5, CLI

| Module | Role |
| --- | --- |
| `cli` | argparse `rinexpy` script with subcommands |
| `__main__` | `python -m rinexpy ...` shim |

## End-to-end dataflow

1. `api.load` handles NetCDF products separately. For text it opens a
   source through `probe_source`, identifies the product and dispatches
   to an observation, navigation, meteorological, clock or orbit reader.
2. Observation readers use the header to select signals. Compact input
   restores differential state per satellite. The ordinary readers
   convert batches of fixed-width measurements.
3. A bulk read builds a labelled xarray dataset. `iter_obs_chunks` builds
   one dataset per block. `load_lazy` indexes observation paths and
   schedules the selected files through Dask when available.
4. `batch_convert` distributes independent outputs over processes.
   A shared NetCDF target is written serially to protect existing groups.

## Optional dependencies

See [installation](../installation.md#choose-extras) for the extra names
and [optimizations](optimizations.md) for which paths use them. Plain
RINEX and Compact RINEX decoding work without the C++ package.

## Testing

The [contributing guide](../project/contributing.md) covers the source
suite and parity checks. The [benchmarks](benchmarks.md) include separate
data comparisons for complete files. A successful parse alone cannot
establish that signal labels, times and missing values agree.

## Project layout

```
rinexpy/
├── pyproject.toml
├── README.md
├── docs/
│   └── ... (this docs site)
├── examples/                — 12 examples
├── benchmarks/              — reader comparisons and field studies
├── native/                  — local C++ extension package
├── src/rinexpy/             — 80+ source modules
└── tests/                   — 110+ test modules + tests/data/ fixtures
```

## Related pages

- [Optimizations](optimizations.md): the perf changes against georinex.
- [Benchmarks](benchmarks.md): measured numbers.
- [Module index](../reference/modules.md): per-module symbol table.
