# Streaming observations

Choose the reader by the largest object that fits comfortably in memory.

| Workload | Entry point | Memory and timing |
|---|---|---|
| One file that fits | `rp.load` | Builds one dataset. Pass `use` and `meas` to limit conversion. |
| A large RINEX 2, 3 or 4 file or a one-way pipe | `rp.iter_obs_chunks` | Yields up to `chunk_size` selected epochs at a time. |
| Per-epoch processing of RINEX 3 or 4 | `rp.iter_obs3_epochs` | Constructs a dataset for each nonempty selected epoch. |
| Many files, each small enough for one worker | `rp.load_lazy` | With Dask, indexes observation paths and defers the selected files. |
| A running event loop | `rp.aiter_obs_chunks` | Reads blocks off the event loop. See [async loading](async.md). |

## Accumulate counts by satellite

Count valid GPS ranges without storing a full day of measurements.
The dictionary grows with the number of satellites.

```python
from collections import Counter
import rinexpy as rp

path = "tests/data/CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz"
counts = Counter()
for block in rp.iter_obs_chunks(path, chunk_size=256, use="G", meas="C1C"):
    if "C1C" in block:
        valid = block.C1C.count("time")
        counts.update(dict(zip(valid.sv.values, valid.values, strict=True)))
print(counts.most_common(3))
```

The default is 256 selected epochs. Bounds in `tlim` are inclusive.
`interval` continues across blocks. A block can be missing a signal or a
satellite, so align by name. Keeping every block in a list would retain
the entire dataset. For rolling statistics or phase differences, carry the
needed history per satellite across block boundaries and reset it on gaps
or loss of lock.

RINEX 2 uses the same block API. For example, the bundled two-epoch file
can be processed in two independent calls to the loop body.

```python
import rinexpy as rp

blocks = rp.iter_obs_chunks("tests/data/demo.10o", chunk_size=1, meas="C1")
print([block.sizes["time"] for block in blocks])  # [1, 1]
```

Plain, gzip, ZIP, bzip2 and Compact RINEX input can stream. The Unix
compress decoder for `.Z` may expand a whole file before the first block.
A time slice of a differential recording may still require decoding the
earlier records to recover state.

## Stop after the first epoch

```python
from contextlib import closing
import rinexpy as rp

path = "tests/data/CEBR00ESP_R_20182000000_01D_30S_MO.crx.gz"
with closing(rp.iter_obs3_epochs(path, use="G", meas="L1C")) as epochs:
    stamp, first = next(epochs)
    print(stamp, first.sizes["sv"])
```

`stamp` is a Python datetime. Keep the dataset time coordinate and any
`time_residual_ps` when sub-microsecond precision matters. Closing the
iterator releases the input promptly on early exit.

## Select a day from many files

Use the [Dask reader](io.md#dask-backed-multi-file-reads) for independent
observation files. For a single file larger than RAM, the block iterator
above keeps the decoded data bounded. The benchmark for a two-signal query
across a week covers [the memory and timing trade-off](../internals/benchmarks.md).
