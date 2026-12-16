# SP3 and clock products

## SP3

Read precise satellite positions with `load_sp3`. The loaded `position`
variable is in kilometres, `velocity` in decimetres per second and
`clock` in microseconds. Inspect each variable’s `units` before combining
a product with Earth-fixed receiver coordinates in metres.

```python
import numpy as np
import rinexpy as rp

sp3 = rp.load_sp3("tests/data/igs19362.sp3c", use="G",
                  mask_missing=True, include_flags=True, include_accuracy=True)
times = sp3.time.values[5] + np.array([0, 60, 300], dtype="timedelta64[s]")
result = rp.interpolate_sp3(sp3, times, max_gap=1800, extrapolate=False)
print(result.position.sel(sv="G05").shape)  # (3, 3)
```

`mask_missing=True` converts SP3 missing markers to missing values.
Request `include_flags` for maneuver and prediction information. Use
`include_accuracy` for the available accuracy fields. `rp.sp3_range_sigma`
projects uncertainties onto a satellite–receiver link.

### Interpolate, join and write

Read the cadence from the product. `max_gap` limits gaps in seconds.
`extrapolate=False` avoids estimating positions outside the available span.
The default allows extrapolation for compatibility. Use adjacent days of
the same product to provide coverage at midnight.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import rinexpy as rp

sp3 = rp.load_sp3("tests/data/igs19362.sp3c")
with TemporaryDirectory() as folder:
    target = Path(folder) / "copy.sp3"
    rp.write_sp3(sp3, target, version="c")
    print(rp.load_sp3(target).sizes)
```

`rp.stitch_sp3(*paths)` and `rp.stitch_clk(*paths)` combine multiple
products. Confirm the time system and reference frame agree before
joining. `rp.sp3time` and `rp.clktime` read the corresponding time axes.

## RINEX clock products

A receiver analysis file can contain different cadences for different
stations. Pair observations by time label. Satellite clocks have dimensions
`time` and `sv`. Receiver clocks retain individual records with `station`,
`clock_type` and `time` coordinates. Both report biases in seconds.

```python
import rinexpy as rp

satellites, receivers = rp.load_clock_products(
    "analysis.clk", stations=["BRUX", "WTZR"], types=["AR", "DR"]
)
offset = rp.receiver_clock_difference(receivers, "BRUX", "WTZR", max_step_s=1e-4)
stats = rp.clock_stability(offset, taus=[300, 600, 1200], sample_interval_s=300)
print(stats[["oadev", "tdev", "n_oadev"]])
```

Substitute a local file with both stations and a 300-second receiver
cadence. Select the clock break threshold and averaging times for your
data. The difference is BRUX minus WTZR. Stability statistics use complete
windows within continuous arcs. Overlapping Allan deviation is dimensionless
and time deviation is in seconds. Always inspect the number of windows.

Use `rp.load_clk` for satellite clocks only and `rp.load_receiver_clocks`
for receivers only. With `include_auxiliary=True` the satellite reader also
keeps available uncertainty, rate and acceleration fields.
`rp.interpolate_clocks(satellites, times, svs=["G05"], max_gap=600)`
evaluates multiple epochs at once with a 600-second gap limit.

## Compare two orbit products

`rp.compare_orbits(reference, candidate)` pairs exact common epochs and
satellites. Differences are candidate minus reference. The reference
defines the radial, along-track and cross-track axes. Specify
`align_clock="constellation"` to remove the mean clock difference per
constellation and epoch. This requires enough common clocks.

For GPS orbits with a nominal two-degree mask, `rp.sisre(differences,
weights="gps_2deg")` returns orbit-only and combined range errors in metres.
Match antenna phase centre and centre-of-mass conventions, signal delays
and clock datums first. See [the April 2024 analysis](../research.md#compare-gps-orbit-and-clock-errors).

## Using SP3 + CLK in positioning

The combination of an SP3 file and a matching CLK file is what controls a PPP
solution. The PPP driver in `rinexpy.ppp` takes both directly:

```python
import rinexpy as rp
from rinexpy.ppp import ppp_solve
from rinexpy.clk import load_clk

obs = rp.load("data/RNX/STAT00BRA_R_20231560000_24H_01S_MO.rnx.gz")
sp3 = rp.load_sp3("data/SP3/IGS0OPSFIN_20231560000_01D_15M_ORB.SP3")
clk = load_clk("data/CLK/IGS0OPSFIN_20231560000_01D_30S_CLK.CLK")

out = ppp_solve(obs, sp3, clk, initial_position_ecef=tuple(obs.attrs["position"]))
print(out["position"], "+/-", out["position_sigma_m"])
```

The driver interpolates both per epoch and forms the iono-free combination
from the observation set. See [Precise point positioning](../positioning/ppp.md).

## Choosing an SP3 / CLK source

The IGS publishes three product latencies, each in its own combined file.

| Product | Latency | Typical filename | Orbit / clock RMS |
| --- | --- | --- | --- |
| Ultra-rapid (predicted half) | a few hours into the future | `IGU` or `IGS0OPSULT_*_ULT.SP3` | ~5 cm orbit, 3 ns clock |
| Ultra-rapid (observed half) | 3 hours after the day | same files, second half | ~3 cm, 150 ps |
| Rapid | 17 hours | `IGR` or `IGS0OPSRAP` | ~2.5 cm, 75 ps |
| Final | 12-18 days | `IGS` or `IGS0OPSFIN` | ~2.5 cm, 75 ps |

For real-time work the `IGS-SSR` corrections (RTCM3 messages 1057-1068 and
1240-1263, plus 4076) refine a recent broadcast or rapid solution. The
`SSRCorrections` class in `rinexpy.ssr` takes in those messages and the
`ppp_solve` driver accepts `ssr=` in place of `clk=`.

## Performance

The [reader comparison](../internals/benchmarks.md) covers separate
clock and orbit products. Timings depend on compression, output layout
and how many auxiliary fields you request.

## Related pages

- [RINEX navigation files](rinex-nav.md): broadcast alternative to SP3.
- [Precise point positioning](../positioning/ppp.md): the use case.
- [SSR corrections](../corrections/ssr.md): real-time alternative to CLK.
- [Module index](../reference/modules.md): full module API surface.
