# Optimizations

Choose a workload before tuning. A header lookup, a day of observations
and an archive query spend time in different places. The
[benchmark guide](benchmarks.md) describes how to compare like inputs
and check that their outputs agree.

## Decode fewer values

Pass signal prefixes and constellation letters to the reader. Selecting
a variable only after `load` has returned still pays for conversion of the
whole dataset. The RINEX 2 reader handles constellations in one pass.
The RINEX 3 and 4 readers group rows by signal layout and fill numeric
arrays in batches. Values-only decoding avoids allocating indicator arrays.
Include indicators when checking carrier continuity or writing files back.

For dates only, `gettime` scans the epoch information. The Compact RINEX
scan checks the record structure and clock differences while skipping
measurement differences. Use a full decode for a data integrity check.

## Avoid repeated work

- `load_clock_products` reads satellite and receiver clocks from one stream.
- `BroadcastEphemeris` builds an index that can serve repeated transmission
  times or several stations. Reuse an index only with the same health and
  conflict policy.
- `interpolate_sp3` evaluates many times in bounded NumPy blocks. Reuse
  parsed products and set an appropriate gap limit.
- The observation assembler reuses compatible time and satellite indexes.
  If the internal xarray constructor is unavailable or its signature
  changes, the reader falls back to ordinary dataset construction.

## Control memory

[Stream blocks](../tooling/streaming.md) when a single recording is large.
Plain and ZIP inputs can be read incrementally. Unix compress may expand
the whole payload. Differential data still require tracking each active
satellite’s previous observation state.

For multi-day [Dask queries](../tooling/io.md), each active worker needs
room for a selected file. A smaller output chunk alone will not reduce
that upper bound. For a full sequential scan, measure the extra indexing
pass against reading one file at a time.

## Check which implementation ran

The default decoder for ordinary fixed-width observations uses NumPy.
The optional C++ implementation processes fixed decimals and, on
compatible targets, uses SSE2 for entire 16-byte observation cells.
Other numerical kernels are selected by capability. An older extension
can provide only a subset. Review `uv run --no-sync rinexpy backends`
and the [installation guide](../installation.md) before recording times.

Account for Numba compilation on the first call. Run each competing
implementation on identical inputs, compare coordinate labels and missing
values, and measure peak memory separately from elapsed time.
