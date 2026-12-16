# Command-line interface

Run `uv run rinexpy --help` from the checkout or `uv run rinexpy read --help`
for one command. The global `--verbose` option goes before the command.
Use `uv run --no-sync` to keep the extras in a prepared environment.

## Inspect the environment and inputs

```sh
uv run rinexpy backends
uv run rinexpy info tests/data/demo.10o
uv run rinexpy times tests/data/demo.10o
uv run rinexpy read tests/data/CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz --use G E --meas C1C L1C --interval 60 --useindicators
```

`backends` prints JSON with the selected fixed-width reader, gzip
implementation and available kernels. `info` reads a header. `times`
summarizes the time axis. `read` prints the dataset and accepts `--out`
for NetCDF export. Separate constellation letters and signal prefixes
with spaces. On `read`, `--tlim START STOP` uses inclusive ISO timestamps.
The legacy `--strict` switch on `read` and `convert` selects `fast=False`.
It does not check every record for format compliance.

## Position and velocity

Run the two commands below on the bundled station files.

```sh
uv run rinexpy spp tests/data/14601736.18o tests/data/14601736.18n --selection available --respect-health-updates
uv run rinexpy tdcp tests/data/14601736.18o tests/data/14601736.18n
```

- `spp` estimates one GPS position. `--epoch` is a zero-based index,
  default 0. Use `--raim` to test redundant ranges and `--dual-frequency`
  when both code bands are available.
- `tdcp` writes CSV with one row per observation epoch. A velocity refers
  to the interval ending at the row timestamp. The first row has no
  previous epoch. Check `status` and leave missing estimates blank.
- `rtk` estimates a GPS L1 baseline for a rover and base. Provide
  `--base-pos X Y Z` in Earth-fixed metres if needed. `--epoch -1` selects
  the last rover epoch after tracking earlier pairs.
- `ppp` estimates a static GPS position with precise orbits and clocks.
  Use `--no-prior` to initialize from ranges. `--estimate-zwd` adds a
  wet-delay estimate. Check which [corrections](../positioning/ppp.md)
  the products already contain.

Use local data covering the same interval for the following two commands.

```sh
uv run rinexpy rtk rover.obs base.obs broadcast.nav --epoch -1 --code C1C
uv run rinexpy ppp station.obs precise.sp3 precise.clk --wind-up --estimate-zwd
```

For `spp`, `rtk` and `tdcp`, `--selection nearest` is the default.
Use `--selection available --respect-health-updates` to honor broadcast
availability and warnings. `--exclude-lnav-conflicts` is an offline
check that can use later records. Leave it off for a causal replay.

## Convert receiver recordings

Replace the filenames, station and GPS reference time with the values
for your recording. Choose a new destination for each export.

```sh
uv run rinexpy ubx rover.ubx --out rover.rnx.gz --use G E --marker ROVER
uv run rinexpy rtcm3 base.rtcm3 --reference-time 2024-05-10T12:00:00 --station-id 15 --out base.nc
```

`ubx` reads [RXM-RAWX version 1](../formats/receiver-binary.md).
`rtcm3` reconstructs observations from [MSM4–7](../formats/rtcm.md).
Choose a GPS time within half a week of the first measurement. Both
commands support `--use`, `--meas`, `--tlim` and `--strict`. In these
two converters, strict mode rejects damaged or unsupported measurements.
Otherwise review skipped record counts on standard error.

Use `.rnx` for text, `.crx` with the `hatanaka` extra for compact output,
or `.nc` to keep numeric precision. Text can also be compressed with
gzip, bzip2 or ZIP. Text defaults to RINEX 3. Choose `--version 4` when
appropriate. `--wrap-phase` changes absolute cycle counts and flags the
break when phase exceeds field width. Both options require text output.

## Compare receiver clocks

```sh
uv run rinexpy stability analysis.clk BRUX WTZR --tau 300 600 1200
```

Use the exact station identifiers in your clock product. The CSV describes
the first clock minus the second. Provide `--interval` in seconds for
the nominal receiver cadence. `--max-step` splits a comparison at clock
jumps exceeding that many seconds. See [clock data](../formats/sp3-clk.md).

## Convert, join and decimate

```sh
uv run --extra netcdf rinexpy convert tests/data "demo.10?" --out converted/ -j 2
uv run --extra netcdf rinexpy splice morning.obs afternoon.obs --out day.nc
uv run --extra netcdf rinexpy decimate tests/data/demo.10o --interval 60 --out minute.nc
```

`convert` preserves relative paths, accepts `--use`, `--meas` and
`--useindicators`, and reports failed or empty batches. `-j 0` selects
the available CPUs. Use `read --interval` for a filtered single file.
`splice` and `decimate` require a new `.nc` output path.

The CLI returns 0 for success, 1 for a processing failure and 2 for
argument parsing errors. `uv run python -m rinexpy` accepts the same commands.
