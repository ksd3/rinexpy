"""One recording at a time, including cancellation during blocking input."""

import asyncio
import gc
import threading
from contextlib import aclosing

import pytest
import xarray as xr

import rinexpy as rp
from rinexpy import asyncio as reader

from .conftest import fixture
from .test_crinex_31 import _STAMP
from .test_crinex_records import compact3
from .test_crinex_stream import OneWaySource


@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("demo.10o", {"chunk_size": 1, "meas": "C1"}),
        ("ab430140.18o.zip", {"interval": 90, "meas": ["L1", "L2"]}),
        ("obs3.01gage.10o", {"chunk_size": 1, "use": {"G", "R"}}),
        ("P43300USA_R_20190012056_17M_15S_MO.crx", {"chunk_size": 3, "interval": 75}),
        (
            "CEDA00USA_R_20182100000_23H_15S_MO.rnx.gz",
            {"tlim": ("2018-07-29T00:30:00", "2018-07-29T01:00:00"), "chunk_size": 25},
        ),
    ],
)
def test_async_chunks_match_synchronous_readers(name, options, prefetch):
    path = fixture(name)

    async def read():
        blocks = reader.aiter_obs_chunks(path, **options, useindicators=True, prefetch=prefetch)
        return [block async for block in blocks]

    actual = asyncio.run(read())
    expected = list(rp.iter_obs_chunks(path, **options, useindicators=True))
    assert expected
    for left, right in zip(actual, expected, strict=True):
        xr.testing.assert_identical(left, right)


def test_async_one_way_compact_31_does_not_fetch_next_epoch_by_default():
    source = OneWaySource(_STAMP)

    async def read():
        async with aclosing(reader.aiter_obs_chunks(source, chunk_size=1)) as blocks:
            return await anext(blocks)

    block = asyncio.run(read())
    assert block.time_residual_ps.item() == 1
    assert not source.closed
    assert source.readline(80) == "                    1\n"


@pytest.mark.parametrize("prefetch", [False, True])
def test_async_read_error_propagates_and_borrowed_source_stays_open(prefetch):
    source = OneWaySource(
        compact3(
            "> 2019 07 19 00 00 00.0000001  0  1      G01\n\n3&1000\n"
            "                    1\n\n3&invalid\n"
        )
    )

    async def read():
        blocks = reader.aiter_obs_chunks(source, chunk_size=1, prefetch=prefetch)
        assert (await anext(blocks)).C1C.item() == 1
        with pytest.raises(ValueError, match="integer"):
            await anext(blocks)

    asyncio.run(read())
    assert not source.closed


@pytest.mark.parametrize(
    ("path", "kwargs", "message"),
    [
        ("demo.10n", {}, "observation"),
        ("demo.10o", {"chunk_size": 0}, "chunk_size"),
        ("demo.10o", {"prefetch": 1}, "prefetch"),
    ],
)
def test_async_chunk_errors(path, kwargs, message):
    async def read():
        await anext(reader.aiter_obs_chunks(fixture(path), **kwargs))

    with pytest.raises(ValueError, match=message):
        asyncio.run(read())


@pytest.mark.parametrize("prefetch", [False, True])
def test_prefetch_is_bounded_and_reader_lifetime_uses_one_worker(monkeypatch, prefetch):
    steps = []
    threads = []
    second = threading.Event()

    def source(*args, **kwargs):
        try:
            for i in range(5):
                threads.append(threading.get_ident())
                steps.append(i)
                if i == 1:
                    second.set()
                yield i
        finally:
            threads.append(threading.get_ident())
            steps.append("close")

    async def read():
        async with aclosing(reader.aiter_obs_chunks("test", prefetch=prefetch)) as blocks:
            assert await anext(blocks) == 0
            if prefetch:
                assert await asyncio.to_thread(second.wait, 5)
            await asyncio.sleep(0)
        assert steps == ([0, 1, "close"] if prefetch else [0, "close"])
        assert len(set(threads)) == 1
        assert threading.get_ident() != threads[0]

    monkeypatch.setattr(reader, "iter_obs_chunks", source)
    asyncio.run(read())


def test_cancellation_waits_for_pending_read_before_closing_off_loop(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    threads = []
    steps = []

    def source(*args, **kwargs):
        try:
            threads.append(threading.get_ident())
            started.set()
            assert release.wait(timeout=5)
            steps.append("finish read")
            yield xr.Dataset()
        finally:
            threads.append(threading.get_ident())
            steps.append("close")

    async def cancel():
        blocks = reader.aiter_obs_chunks("test")
        task = asyncio.create_task(anext(blocks))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            assert not steps and not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert steps == ["finish read", "close"]
        assert len(set(threads)) == 1 and threads[0] != threading.get_ident()

    monkeypatch.setattr(reader, "iter_obs_chunks", source)
    asyncio.run(cancel())


def test_early_close_collects_errors_from_abandoned_prefetch(monkeypatch):
    failed = threading.Event()
    unhandled = []

    def source(*args, **kwargs):
        yield xr.Dataset()
        failed.set()
        raise ValueError("next block is damaged")

    async def read():
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _, context: unhandled.append(context["message"]))
        async with aclosing(reader.aiter_obs_chunks("test", prefetch=True)) as blocks:
            await anext(blocks)
            assert await asyncio.to_thread(failed.wait, 5)
            await asyncio.sleep(0)
        del blocks
        gc.collect()

    monkeypatch.setattr(reader, "iter_obs_chunks", source)
    asyncio.run(read())
    assert not unhandled
