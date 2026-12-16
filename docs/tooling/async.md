# Async loading

The async functions move blocking reads off the event loop. `await rp.aload(path)`
returns one result. `await rp.aload_many(paths)` collects results or exceptions
in input order. The default concurrency limit is four files. NetCDF I/O is
serialized.

## Consume results as they finish

```python
import asyncio
import rinexpy as rp

async def main():
    files = ["tests/data/demo.10o", "tests/data/brdc2800.15n"]
    async for path, result in rp.aiter_load(files, max_concurrency=2, ordered=False):
        if isinstance(result, Exception):
            print(path, result)
        else:
            print(path, result.sizes)

asyncio.run(main())
```

Use `ordered=True` for input order. The limit includes completed files still
waiting for the caller. A read already running on a worker thread may finish
after cancellation.

## Read part of one stream

```python
import asyncio
from contextlib import aclosing
import rinexpy as rp

async def first_block():
    stream = rp.aiter_obs_chunks("tests/data/demo.10o", chunk_size=1)
    async with aclosing(stream):
        block = await anext(stream)
        print(block.sizes["time"])

asyncio.run(first_block())
```

Use `aclosing` on an early exit to release resources. `prefetch=True`
allows one additional block to be prepared while you process the current
one. Account for both blocks in the memory budget.

## NTRIP astream

The NTRIP module exports an async byte stream alongside the synchronous
`stream`. Same arguments, same byte chunks; the difference is that
`astream` yields awaitably.

```python
import asyncio
from rinexpy.ntrip import astream

async def main():
    n = 0
    async for chunk in astream(
        "rtk2go.com", "MOUNT01",
        user="me", password="x", port=2101,
    ):
        n += len(chunk)
        if n > 8192:
            break
    print(f"received {n} bytes")

asyncio.run(main())
```

`afetch_sourcetable` is the async equivalent of `fetch_sourcetable`.

## Batch conversion

For parallel conversion of independent files to NetCDF, see
[batch conversion](io.md#parallel-batch-conversion). The asynchronous
iterators are useful when your application also needs to serve requests
or consume a live feed.

## Related pages

- [Multi-file tools](multi-file.md): the synchronous batch path.
- [RTCM and NTRIP](../formats/rtcm.md): the synchronous `stream`.
- [Streaming over RAM-sized files](streaming.md): the per-epoch iterator.
