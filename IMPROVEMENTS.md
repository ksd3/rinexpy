# REAL PROBLEMS

1. A receiver can log an entire day at one sample per second. Reading the first line of a 64 MiB plain file used about 320 MiB of Python memory. A ZIP file containing two stations could fail while closing the first one.
2. A single station can track dozens of signals. In a mixed observation file, a list of exactly 13 signals could hide the next constellation. Rewriting a file could also discard whole epochs, fractional seconds or lock indicators.
3. Broadcast messages from several satellites can arrive out of time order. A search for a single instant in the bundled `ab422100.18n` file missed all four satellites at that instant.
4. Precise positioning combines observations, satellite coordinates and clocks from different sources. A mismatch of metres and kilometres can leave the answer at its starting position. Missing clock samples can look like zero errors.
5. A short data gap or a change in tracking mode can look like a jump in the physical signal. Researchers need to distinguish receiver behaviour from the effect they want to measure.

## New features

1. **Read RINEX 4 observations through `load` and `rinexobs`.** [RINEX 4.02, Table A3](https://files.igs.org/pub/data/format/rinex_4.02.pdf#page=69) adds optional digits finer than a nanosecond. Read `time` together with the 0–999 picosecond remainder `time_residual_ps` when present. Clock offsets are time coordinates in 4.x, so they stay aligned when slicing or saving to NetCDF.
2. **Interpolate a grid of clock biases.** `interpolate_clocks(clk, times, svs=labels, max_gap=300)` aligns satellite columns once and returns seconds. A missing neighbour no longer spoils an exact measurement. The optional maximum gap avoids filling outages, and unknown satellites remain NaN. For 200 epochs by 31 satellites on `igs20010.clk`, this took 0.43 ms compared with 474 ms for the original scalar loop.
3. **Identify power interruptions.** Observation epochs flagged by the receiver now carry `epoch_flag(time)` when a power failure occurs. A time slice retains the flag, so phase processing can start a new tracking arc.
4. **Read the fourth GLONASS navigation row.** [RINEX 3.05](https://files.igs.org/pub/data/format/rinex305.pdf#page=74) carries status flags, inter-frequency delay, accuracy and health here. The reader now exposes `StatusFlags`, `DeltaTauN`, `URAI` and `HealthFlags`. Missing fields stay NaN.

## Speedups and optimizations

1. **Read plain and ZIP files incrementally.** `opener` inspects the same file handle it reads, streams the first regular ZIP member and checks for compact RINEX inside it. It uses the container signature even when the filename is misleading. Seekable input handles can be reused after a header probe and stay open. This avoids copying large files into strings just to inspect or stream them. LZW and Hatanaka decompression still materialize the input.
2. **Load satellite clocks once per epoch.** A final IGS clock product contained 66,326 receiver records and 8,900 satellite records. Reading receiver names directly and sharing the timestamp across satellites reduced the median of seven reads from 44.3 to 16.6 ms on `igs20010.clk`. The reader also preserves fractional seconds, understands the wider [RINEX Clock 3.04 header](https://files.igs.org/pub/data/format/rinex_clock304.txt) and accepts `use` and inclusive `tlim` filters so callers can restrict the result.
3. **Decode RINEX 2 navigation fields in batches.** Fixed-width blocks preserve empty cells and recover at the next satellite after a truncated record. A repeated broadcast gets a suffix such as `G01_1` instead of removing the satellite. Converting GLONASS units before building the dataset helped cut a warm read of `p1462100.18g` from 2.81 to 0.82 ms in a 15-run comparison. The 2 KiB `demo.10n` sample stayed close to 0.45 ms.
4. **Read precise orbits in blocks while checking satellite IDs.** In a sparse epoch, a missing line could shift every following position to the wrong satellite. The decoder checks the record order, places partial epochs by ID and labels the [SP3 units](https://files.igs.org/pub/data/format/sp3d.pdf). Direct reads of `igs19362.sp3c` fell from 2.46 to 1.41 ms in a pinned-core run.
5. **Interpolate orbits in bounded NumPy blocks.** Computing Lagrange weights for many queries together reduced 2,880 interpolations on `igs19362.sp3c` from 82.0 to 2.2 ms without the extension. Native timing stayed around 1.5 ms. Both paths subtract the origin before floating-point arithmetic, preserve exact samples next to gaps, retain units and support `max_gap` and `extrapolate=False`. Extrapolation stays enabled by default for compatibility.
6. **Parse navigation blocks by constellation.** RINEX 3 files repeat times and satellite-specific column layouts. Sharing parsed epochs and decoding aligned 19-character cells together avoids repeated column searches. On 15 warm runs, mixed ELKO reads fell from 28.3 to 11.6 ms and VILL from 46.9 to 24.1 ms.

## Correctness and interoperability

1. **Keep every constellation in mixed OBS headers.** An exact multiple of 13 observation codes now consumes only its own lines. Filters clear the unused columns for systems with fewer measurements, so a previous allocation cannot select extra data.
2. **Find messages in unsorted RINEX 2 navigation files.** Searching through the last record recovers G18, G20, G24 and G27 at 03:59:44 on 29 July 2018 in `ab422100.18n`. The old scan stopped at the first later timestamp.
3. **Keep fractional observation times.** The reader parses decimal digits as integers so 30.2 seconds stays inside a window starting at 30.2. The RINEX 3 dataset retains the seventh decimal digit. Python datetime values have microsecond precision.
4. **Keep navigation clock tenths.** The RINEX 2 navigation reader now reports 12.1 seconds as 12.100 seconds in the time index. A one-millisecond error could hide a message at a window boundary.
5. **Separate receiver events from observations.** The reader handles three-digit satellite counts, resumes at the next epoch after a short record and decimates relative to the previous retained sample. Receiver clock offsets follow those samples. A mid-file signal layout change raises an explicit error because applying the old column names would mislabel data. See [RINEX 3.05, Table A3](https://files.igs.org/pub/data/format/rinex305.pdf#page=59).
6. **Accept partially padded navigation rows.** A receiver can leave just a few spaces after its last value. Stripping this padding before realigning the fixed-width cells prevents the numeric converter from treating the spaces as a number.
7. **Reject invalid observation dates.** The fast calendar conversion checks month lengths and leap years. A record for February 30 can no longer appear silently in March.
8. **Protect existing orbit outputs.** `load` and `load_sp3` now both accept open text handles and require `overwrite=True` to replace an existing NetCDF orbit file. This guards archived results during repeated conversions.
9. **Retain ten-nanosecond orbit timestamps.** SP3 epochs and the header start time keep all eight fractional digits. This prevents distinct times from collapsing to the same microsecond. The dataset also records the source time system and data type.
10. **Place NavIC parameters in the right columns.** Restoring `IDOT` aligns the week, health, time delay and transmission fields with [RINEX 3.05, Tables A18–A19](https://files.igs.org/pub/data/format/rinex305.pdf#page=83). Use `IRNWeek` for NavIC. `BDTWeek` remains the BeiDou field.

## Measurements and verification

The baseline is commit `46b6fe5`. Runs use `uv`, CPython 3.13.5, NumPy 2.4.4, xarray 2026.4.0 and the local native extension on an Intel Core i7-14700KF. With the test data cached, the baseline passed 922 tests.

**First-line access.** On a 64 MiB file made by repeating the observation body of `obs3.01gage.10o`, the median of seven warm opens and first-line reads fell from 100 ms to 0.010 ms for plain text and from 199 ms to 0.093 ms for DEFLATE ZIP. Peak Python allocations measured separately with `tracemalloc` fell from 320 MiB to 23 KiB and 77 KiB respectively. These numbers describe opening and reading one line. They exclude parsing observations.
