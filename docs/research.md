# Reproduce a GNSS analysis

Start with the bundled observation file to check the calculation. For a
field comparison, record the input files, signal pair, time system,
quality filters and number of usable samples. Run the commands below
from the repository root. The [examples directory](https://github.com/ksd3/rinexpy/tree/main/examples)
lists each script’s inputs.

## Check a phase jump

```sh
uv run python examples/10_cycle_slips.py --interval 30 --code-sigma 0.5
uv run python examples/10_cycle_slips.py --gps --max-gf-step 0.5 tests/data/CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz
```

The first experiment injects known cycle jumps. Change the cadence or
noise and compare the misses and false alarms. The second counts flags
on a recording with no known truth. A larger flag count alone cannot
tell you which detector did better. See [cycle slip detection](quality/qc.md).

## Measure ionospheric variability

The rate of total electron content index (ROTI) summarizes variation in
the rate of change of slant electron content along a receiver–satellite
link. The time window restarts when tracking continuity breaks.

```python
import rinexpy as rp

obs = rp.load(
    "tests/data/CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz",
    use="G", meas=["C1C", "L1C", "C2W", "L2W"], useindicators=True,
)
variability = rp.roti(obs, bands=(1, 2), window_s=300)
print(variability.roti.count().item())  # 27561 complete windows
content = rp.code_leveled_tec(obs, bands=(1, 2))
print(content.stec.count().item())
```

`roti` is in TECU per minute. `stec` is slant total electron content in
TECU. Leveling carrier phase to code fixes an offset per continuous arc.
This example has no elevation mask or external hardware bias corrections.
For an absolute comparison, check the applied biases, signal definitions
and station identifier.

### Compare stations during the May 2024 storm

Supply local observation files and a matching broadcast file for day 131
of 2024. The following example writes hourly summaries. Add `--links tracks.csv`
for per-window geometry.

```sh
uv run python examples/11_roti.py *2024131*MO.crx.gz --nav BRDM00DLR_S_20241310000_01D_MN.rnx.gz --hourly --csv day131.csv
```

Repeat for days 129–132 with the same signal pair, cadence and elevation
mask. Each file starts a new track. At Fairbanks the median rose from
0.033 on May 9 to 0.602 TECU/min on May 11. Adjacent windows overlap.
Geometry, multipath and unreported cycle slips can also affect this measure.
[The field report](https://github.com/ksd3/rinexpy/blob/main/IMPROVEMENTS.md#measurements-and-verification)
lists all eight stations and the comparison method.

### Compare slant TEC with a map

```sh
uv run --extra lzw python examples/12_slant_tec.py *2018200*MO.crx.gz --nav BRDC00IGS_R_20182000000_01D_MN.rnx.gz --ionex CODG2000.18I.Z --p1c1 P1C11807.DCB.Z --check-signs --csv links.csv
```

The example needs local observations, broadcast navigation and CODE map
and bias products for 19 July 2018. `--check-signs` includes deliberately
reversed signs as a diagnostic. Related receiver data can enter the map
and bias estimates. Interpret the result as a consistency check.

## Compare GPS orbit and clock errors

[Montenbruck and Steigenberger (2025)](https://doi.org/10.1007/s10291-024-01793-6)
compare the signal-in-space range error of different GPS navigation
messages and signals. The month script investigates the cases in Figure 5.
The first command lists source locations. Save the inputs with their
original names in a local product directory. Point the second command
at that directory and the precise ANTEX file.

```sh
uv run python -m benchmarks.gps_sisre_month 2024-04 igs20_2309.atx --urls
uv run python -m benchmarks.gps_sisre_month 2024-04 products/igs20_2309.atx --directory products > april.csv
```

The calculation samples every five minutes in GPS time. Inspect the
exit status, coverage and exclusion counts before using a partial CSV.
The screened LNAV result checks the whole archive for conflicts. On
2 April a duplicated orbit made G07 appear over 50,000 km from its
expected location. Compare that selection with the unscreened result.
Add `--respect-health-updates` to test a separate policy for later
health warnings. These choices affect both the error and the sample count.
The [April results](https://github.com/ksd3/rinexpy/blob/main/IMPROVEMENTS.md#a-month-of-gps-orbit-and-clock-errors)
describe the differences from the published experiment.

## Verify a station position

The [Yellowknife case](positioning/ppp.md#check-a-station-against-a-published-solution)
compares a daily static solution with and without range screening.
For single-epoch GPS code fixes, the following command checks a network
of 26 stations against daily SINEX coordinates.

```sh
uv run --extra lzw python benchmarks/check_spp_network.py --download --network all --raim
```

These checks download public inputs only when requested. The repository
includes a [checksum manifest](https://github.com/ksd3/rinexpy/blob/main/benchmarks/igs_2018.sha256).
Use `--folder PATH` for an existing cache and omit `--download` for
offline use. Count failed epochs alongside the median and tail errors.
