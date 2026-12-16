# Benchmarks

The first comparison measures how the same operation changed in rinexpy.
The second compares readers with different output formats. The
[full measurement log](https://github.com/ksd3/rinexpy/blob/main/IMPROVEMENTS.md#measurements-and-verification)
lists inputs, library versions and disagreements.

## What changed for the same input?

On an Intel Core i7-14700KF running Linux x86-64, the median speedup
over `46b6fe5` was **5.50×** with native parsing and **5.13×** without
the rinexpy native extension, ISA-L or Numba. Each figure compares the
same configuration category on both revisions. The revised accelerated
environment included ISA-L. These are medians of 14 paired ratios.

| Operation | Earlier native | Revised native | Ratio |
|---|---:|---:|---:|
| CEBR compact gzip, all signals | 321.10 ms | 80.30 ms | 4.00× |
| CEBR expanded, all signals | 184.64 ms | 33.68 ms | 5.48× |
| CEBR expanded, C1C and L1C | 250.89 ms | 11.66 ms | 21.51× |
| CEBR expanded, hourly | 17.11 ms | 6.95 ms | 2.46× |
| YORK compact | 247.37 ms | 16.91 ms | 14.63× |
| AB43 ZIP, nine epochs | 44.47 ms | 1.14 ms | 38.97× |

Each case used three batches of seven reads, with a warm-up before each
batch. The table uses the median of the three batch medians. Timings
include building the xarray result. SHA-256 prefixes over the coordinate
and variable arrays agreed in 14 of 17 cases. Two indicator reads retained
previously discarded data. A 15-minute query on irregular CEDA observations
returned 95 valid timestamps instead of 96. All three were excluded.

## How much memory does a selective query need?

For each of 12 stations, the test opened seven compact daily files,
selected C1C and L1C on one day and checked both arrays against the direct
read. Median peak resident memory fell from 1,670 MiB to 232 MiB. Median
time through the first selection fell from 830 ms to 357 ms. The test used
the synchronous Dask scheduler on one CPU, with separate processes for
the two readers. Reading the entire week incurs an extra indexing pass.

## Compare other readers

| Reader | Workload | Included | Median paired ratio |
|---|---|---:|---:|
| PyRINEX 4.0.0 | Expanded RINEX 2 and 3, including indicators | 136 / 136 | 5.48× |
| PyGNSS-TEC 0.5.0 | Compact files, six constellations | 111 / 130 | 11.56× |
| PyGNSS-TEC 0.5.0 | Same files expanded | 120 / 130 | 5.18× |

PyRINEX returns nested strings and uses the same representation for
zero and a blank. The comparison checked 244,937,507 populated fields.
On a separate nine-epoch AB43 sample, PyRINEX was slightly faster at
1.045 ms versus 1.072 ms. PyGNSS-TEC returns a sparse Polars table.
Differences in empty columns, time labels and compressed file detection
accounted for the omitted cases. See the [comparison details](https://github.com/ksd3/rinexpy/blob/main/IMPROVEMENTS.md#a-larger-comparison-with-the-rust-reader).

For GeoRinex 1.16.2, eight of nine bundled comparisons agreed on labels,
variables, missingness and measurements within 10⁻⁷ absolute tolerance.
The YORK compact case measured 17.64 ms versus 183.33 ms. CEBR compact
gzip measured 87.38 ms versus 190.50 seconds. These two cases illustrate
the effect of format and density. A filtered CEDA query retained 80 extra
empty timestamps in rinexpy and was excluded.

## Reproduce a measurement

From the checkout, collect the environment summary and start with the
same-input tests. The default cases expand CEBR and YORK before timing.
The `--input` example includes decompression.

```sh
uv sync --frozen --extra native --extra gzip
export RINEXPY_USE_NATIVE=1
uv run --no-sync rinexpy backends
uv run --no-sync python benchmarks/bench_observations.py --repeat 7
uv run --no-sync python benchmarks/bench_observations.py --repeat 7 --input tests/data/CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz
```

For a baseline comparison, use the same benchmark script against both
checkouts, each with its own dependencies and local extension. Verify
the printed import path and fingerprint for each pair. The
[complete comparison](https://github.com/ksd3/rinexpy/blob/main/IMPROVEMENTS.md#direct-comparison-with-the-original-library)
includes the environment settings and all matching cases.

```sh
uv run --with georinex==1.16.2 python benchmarks/bench_obs3.py
uv run --extra native --extra gzip --with georinex==1.16.2 python benchmarks/bench_readers.py --reader georinex --repeat 3
```

The short script records times only. The second checks results and can
take many minutes on full days. Pass `--files` followed by paths for
your own corpus. Use `benchmarks/check_crinex.py --decoder /path/to/CRX2RNX`
with local archive paths to verify text expansion, numeric values and
indicator digits independently. In three environments, 136 archives
matched all 2,614,967,082 bytes produced by GSI CRX2RNX 4.2.0.
