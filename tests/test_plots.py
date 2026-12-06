"""Smoke tests for the matplotlib plotting helpers.

Plots are not visually verified; the assertions just check that the
helper runs end-to-end and that the right number of figures were
created. The tests are skipped if matplotlib is not installed.
"""

from __future__ import annotations

import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")  # non-interactive backend
plt = pytest.importorskip("matplotlib.pyplot")

import rinexpy as rp  # noqa: E402
from rinexpy.plots import (  # noqa: E402
    navtimeseries,
    obstimeseries,
    receiver_locations,
    timeseries,
)

from .conftest import fixture  # noqa: E402


@pytest.fixture(autouse=True)
def _close_all():
    yield
    plt.close("all")


def test_obstimeseries_runs():
    obs = rp.load(fixture("demo.10o"))
    obstimeseries(obs)
    assert len(plt.get_fignums()) >= 1


def test_obstimeseries_silent_on_wrong_type():
    obstimeseries("not a dataset")  # type: ignore[arg-type]
    assert plt.get_fignums() == []


def test_navtimeseries_runs():
    pytest.importorskip("pymap3d")
    nav = rp.load(fixture("demo.10n"))
    navtimeseries(nav)
    # GPS records present -> at least one figure.
    assert len(plt.get_fignums()) >= 1


def test_timeseries_dispatch_obs():
    obs = rp.load(fixture("demo.10o"))
    timeseries(obs)
    assert len(plt.get_fignums()) >= 1


def test_timeseries_dispatch_nav():
    pytest.importorskip("pymap3d")
    nav = rp.load(fixture("demo.10n"))
    timeseries(nav)
    assert len(plt.get_fignums()) >= 1


def test_receiver_locations_smoke():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(
        {"lat": [40.0, 50.0], "lon": [-3.0, 7.0], "interval": [30.0, 5.0]},
        index=["site_a", "site_b"],
    )
    receiver_locations(df)
    assert len(plt.get_fignums()) == 1


def test_receiver_locations_silent_on_wrong_type():
    receiver_locations({"not": "a frame"})  # type: ignore[arg-type]
    assert plt.get_fignums() == []


def test_skyplot_smoke():
    """Skyplot draws a figure for two SVs without crashing."""
    import numpy as np

    from rinexpy.plots import skyplot

    az = np.linspace(0, 360, 50)
    el = np.linspace(10, 80, 50)
    skyplot({"G01": (az, el), "G02": (az + 90, el)}, title="test")
    assert len(plt.get_fignums()) == 1


def test_skyplot_below_horizon_dropped():
    """SVs entirely below the elevation mask should not raise."""
    import numpy as np

    from rinexpy.plots import skyplot

    az = np.linspace(0, 360, 10)
    el = -np.ones(10)  # all underground
    skyplot({"G99": (az, el)})
    assert len(plt.get_fignums()) == 1


def test_skyplot_separates_passes_and_marks_the_first_visible_point():
    import numpy as np

    from rinexpy.plots import skyplot

    azimuth = np.ma.array([np.nan, 15, 30, 45, 60, 80], mask=[0, 0, 0, 0, 1, 0])
    elevation = np.array([50, 45, -1, 60, 60, 45])
    ax = skyplot({"G02": (azimuth, elevation), "G03": ([np.inf], [60])})
    line, marker = ax.lines
    np.testing.assert_allclose(
        np.degrees(line.get_xdata()), [np.nan, 15, np.nan, 45, np.nan, 80]
    )
    np.testing.assert_allclose(line.get_ydata(), [np.nan, 0.5, np.nan, 1 / 3, np.nan, 0.5])
    np.testing.assert_allclose(marker.get_xydata(), [[np.radians(15), 0.5]])


def test_skyplot_rejects_mismatched_tracks():
    from rinexpy.plots import skyplot

    with pytest.raises(ValueError, match="G02"):
        skyplot({"G02": ([1.0, 2.0], [3.0])})
    assert plt.get_fignums() == []
