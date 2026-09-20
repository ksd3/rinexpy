"""Check the TU Wien GPT2w model and measure loading and point evaluation.

    uv run python benchmarks/check_gpt2w.py --download
    uv run python benchmarks/check_gpt2w.py --download --fortran

The first run requires local copies of gpt2_1w.grd and gpt2_5w.grd in
~/.cache/rinexpy/gpt2w or --folder. Use --download to fetch missing files.
All inputs are checked against their SHA-256 digests.

The optional --fortran check also compiles and runs the original TU Wien
gpt2_1w.f with gfortran. It compares all nine fields for 1,007 stations in
both hemispheres, including the polar caps, with and without time variation.
No compiler is needed for the two Vienna examples.
"""

from __future__ import annotations

import argparse
import hashlib
import statistics
import subprocess
import tempfile
import timeit
import urllib.request
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

import numpy as np

import rinexpy as rp

_URL = "https://vmf.geo.tuwien.ac.at/codes/"
_FILES = {
    "gpt2_1w.grd": "a386f435a54dbc3acbee64557112a4851451cf6db698df7efb3c96694e0eaaeb",
    "gpt2_5w.grd": "a12f950d7af55d0fe8a87efe2b789f8fe47d609323ae185402c8ada1681c179c",
    "gpt2_1w.f": "3c0d059f5776b9f4b9f60f0667f8d9b68ff620c450bde244b94303283271d405",
}

_DRIVER = """
program reference
  implicit none
  integer, parameter :: n=64800
  integer :: count, i, mode
  double precision :: mjd, lat(n), lon(n), h(n), p(n), t(n), dt(n), tm(n), e(n), ah(n), aw(n), la(n), u(n)
  double precision, parameter :: rad=3.14159265358979323846d0/180.d0
  read *, mjd, mode, count
  do i = 1, count
    read *, lat(i), lon(i), h(i)
    lat(i) = lat(i)*rad
    lon(i) = lon(i)*rad
  end do
  call gpt2_1w(mjd,lat,lon,h,count,mode,p,t,dt,tm,e,ah,aw,la,u)
  do i = 1, count
    write(*,'(9ES26.16E3)') p(i),t(i)+273.15d0,e(i),ah(i),aw(i),dt(i)/1000.d0,u(i),tm(i),la(i)
  end do
end program
"""
_FIELDS = (
    "pressure_hpa",
    "temperature_k",
    "e_hpa",
    "a_h",
    "a_w",
    "T_lapse",
    "undulation_m",
    "weighted_mean_temperature_k",
    "water_vapor_decrease_factor",
)
# TU Wien's Fortran implementation uses pi rounded to 3.1415926535.
_TOLERANCE = np.array([1e-6, 1e-6, 1e-6, 1e-12, 1e-12, 1e-9, 1e-6, 1e-6, 1e-7])
_VIENNA = (48.20, 16.37, 156.0)


def _file(folder: Path, name: str, download: bool) -> Path:
    path = folder / name
    if path.exists():
        content = path.read_bytes()
    elif download:
        with urllib.request.urlopen(_URL + name, timeout=90) as response:
            content = response.read()
    else:
        raise FileNotFoundError(f"Missing {path}. Use --download to fetch the TU Wien files.")
    if hashlib.sha256(content).hexdigest() != _FILES[name]:
        raise ValueError(f"Unexpected content for {name}")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
    return path


def _evaluate(grid: dict, stations: list, mjd: float, mode: int) -> np.ndarray:
    epoch = datetime(1858, 11, 17) + timedelta(days=mjd)
    rows = []
    for lat, lon, height in stations:
        values = rp.gpt2w(grid, lat, lon, epoch, height, seasonal=mode == 0)
        rows.append([values[field] for field in _FIELDS])
    return np.asarray(rows)


def _compare(grid: dict, source: Path, work: Path) -> None:
    driver = work / "reference.f90"
    driver.write_text(_DRIVER)
    exe = work / "reference"
    subprocess.run(
        ["gfortran", "-O3", "-ffixed-line-length-none", source, driver, "-o", exe],
        cwd=work,
        check=True,
    )
    rng = np.random.default_rng(42)
    stations = [
        _VIENNA,
        (48.20, 16.40, 240),
        (40, -3, 100),
        (0, 0, 0),
        (-45, 160, 0),
        (89.95, -110.03, 80),
        (-89.99, 350.2, 40),
    ]
    stations.extend(
        zip(
            rng.uniform(-89.99, 89.99, 1000),
            rng.uniform(-180, 360, 1000),
            rng.uniform(-390, 4500, 1000),
            strict=True,
        )
    )
    print("Maximum absolute differences by field", *_FIELDS)
    for mjd, mode in [(56141, 0), (56141, 1), (58318.5, 0)]:
        rows = [f"{mjd} {mode} {len(stations)}"]
        rows.extend(f"{lat} {lon} {height}" for lat, lon, height in stations)
        # The reference reads gpt2_1w.grd in the working directory.
        result = subprocess.check_output(
            [exe], cwd=source.parent, input="\n".join(rows) + "\n", text=True
        )
        reference = np.loadtxt(result.splitlines())
        actual = _evaluate(grid, stations, mjd, mode)
        error = np.max(np.abs(actual - reference), axis=0)
        print(f"MJD {mjd}  mode {mode}  " + " ".join(f"{v:.3g}" for v in error))
        np.testing.assert_array_less(error, _TOLERANCE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path.home() / ".cache" / "rinexpy" / "gpt2w")
    parser.add_argument("--download", action="store_true", help="fetch missing official files")
    parser.add_argument("--fortran", action="store_true", help="also compile and run gpt2_1w.f")
    args = parser.parse_args()
    folder = args.folder.expanduser().resolve()
    for step in (5, 1):
        path = _file(folder, f"gpt2_{step}w.grd", args.download)
        grid = rp.load_gpt2w_grid(path)
        actual = _evaluate(grid, [_VIENNA], 56141, 0)[0]
        if step == 5:
            # Published example 1 in gpt2_5w.m, rounded to the shown decimal places.
            expected = [
                1002.56,
                295.27,
                16.72,
                0.0012647,
                0.0005726,
                -0.00653,
                44.06,
                281.11,
                2.6964,
            ]
            tolerance = [0.005, 0.005, 0.005, 5e-8, 5e-8, 5e-6, 0.005, 0.005, 5e-5]
        else:
            # Compiled gpt2_1w.f result using the 2020 grid, also tested by --fortran.
            expected = [
                1002.78805666105,
                295.21002530547,
                16.74204392404,
                0.001264631888298928,
                0.000575211843845109,
                -0.00623017073661,
                45.75622999863,
                281.30407214053,
                2.65295783944,
            ]
            tolerance = _TOLERANCE
        np.testing.assert_array_less(np.abs(actual - expected), tolerance)
        load = timeit.repeat(partial(rp.load_gpt2w_grid, path), repeat=5, number=1)
        evaluate = timeit.repeat(
            partial(rp.gpt2w, grid, 48.20, 16.37, datetime(2012, 8, 2), 156),
            repeat=5,
            number=5000,
        )
        print(
            f"{step}°  {statistics.median(load) * 1e3:.3f} ms/load  "
            f"{statistics.median(evaluate) * 1e6 / 5000:.3f} us/query  Vienna {actual[0]:.3f} hPa"
        )
        if step == 1 and args.fortran:
            source = _file(folder, "gpt2_1w.f", args.download)
            with tempfile.TemporaryDirectory() as tmp:
                _compare(grid, source, Path(tmp))


if __name__ == "__main__":
    main()
