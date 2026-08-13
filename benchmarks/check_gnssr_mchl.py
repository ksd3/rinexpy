"""Replay GPS L2C reflector heights from MCHL, 2025 day 010.

Run from the repository root, with the optional comparison packages.

    uv run --python 3.13 --with gnssrefl==4.3.1 --with astropy==8.0.3 \
        python benchmarks/check_gnssr_mchl.py --download --tracks

The first invocation downloads three checksum-pinned public test files from
https://github.com/kristinemlarson/gnssrefl/tree/be4771844ecf52b8e771dc9ae7c4d5338cc85d05/test/data/refl_code
into .benchmarks/mchl. Omit --download to use them offline.

gnssrefl segments the day twice. One pass retains the raw dB-Hz observations
for the 5-30 degree trend fit. Another pass detrends in linear amplitude
and trims each arc to 5-25 degrees. Match by satellite and every retained
epoch, then compare rinexpy's independent fit, spectral window and full
amplitude spectrum against gnssrefl.gps.strip_compute on its actual grid.
Both use the supplied elevation angles without an atmospheric refraction
correction. The optional track priors are long-term site references.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import timeit
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from rinexpy.gnssr import snr_to_sea_height

_ROOT = (
    "https://raw.githubusercontent.com/kristinemlarson/gnssrefl/"
    "be4771844ecf52b8e771dc9ae7c4d5338cc85d05/test/data/refl_code/"
)
_FILES = {
    "2025/snr/mchl/mchl0100.25.snr66.gz": "0f72aa1b87948c050666d5a0d77d8b2dd5c879f9e5e6b1342ff2f799eab6ce30",
    "input/mchl/mchl.json": "061176b7b35636be645c76414ff4e01c4bc27236e36f8df156423e246b83fb3e",
    "input/mchl/mchl_phaseRH_L2.txt": "3913a850207387b75bc31919f89718c764dbb1f0f545e0d0bb53a4b6ccc5140b",
}
_LAMBDA = 299_792_458 / 1_227_600_000


def _data(folder: Path, download: bool) -> tuple[np.ndarray, dict, np.ndarray]:
    paths = []
    for name, digest in _FILES.items():
        path = folder / Path(name).name
        if not path.is_file():
            if not download:
                raise FileNotFoundError(f"{path} is missing, use --download")
            with urlopen(_ROOT + name, timeout=60) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"unexpected download checksum for {name}")
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected local checksum for {path}")
        paths.append(path)
    obs, config, priors = paths
    return (
        np.loadtxt(obs, comments="%"),
        json.loads(config.read_bytes()),
        np.loadtxt(priors, comments="%"),
    )


def _tracks(obs: np.ndarray, cfg: dict, counts: Counter) -> list[tuple]:
    from gnssrefl.extract_arcs import extract_arcs
    from gnssrefl.utils import pre_check_arc

    def extract(raw: bool) -> list:
        return extract_arcs(
            obs,
            freq=20,
            year=2025,
            doy=10,
            e1=cfg["e1"],
            e2=cfg["pele"][1] if raw else cfg["e2"],
            pele=cfg["pele"],
            polyV=cfg["polyV"],
            min_pts=20,
            detrend=not raw,
            dbhz=raw,
        )

    raw_arcs, spectra = extract(True), extract(False)
    print(f"{len(obs)} rows, {len(raw_arcs)} raw fit arcs, {len(spectra)} spectral arcs")
    by_time = {(meta["sat"], tuple(data["seconds"])): (meta, data) for meta, data in spectra}
    assert len(by_time) == len(spectra)
    selected = []
    for raw_meta, raw in raw_arcs:
        use = (raw["ele"] >= cfg["e1"]) & (raw["ele"] <= cfg["e2"])
        if not use.any():
            counts["no samples in spectrum window"] += 1
            continue
        meta, data = by_time.pop((raw_meta["sat"], tuple(raw["seconds"][use])))
        np.testing.assert_array_equal(data["ele"], raw["ele"][use])
        ok, reason = pre_check_arc(meta, cfg)
        if not ok:
            counts[
                {"ediff": "incomplete elevation span", "delT": "duration >= 75 min"}[reason]
            ] += 1
            continue
        selected.append((meta, raw, data))
    assert not by_time
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(".benchmarks/mchl"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--tracks", action="store_true", help="show individual matched heights")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    from gnssrefl.gps import strip_compute
    from gnssrefl.utils import check_arc_quality

    print(f"gnssrefl {version('gnssrefl')}, Astropy {version('astropy')}, NumPy {np.__version__}")
    obs, cfg, priors = _data(args.directory, args.download)
    counts: Counter[str] = Counter()
    tracks = _tracks(obs, cfg, counts)
    spectrum_limits = tuple(np.deg2rad([cfg["e1"], cfg["e2"]]))

    def reference() -> list:
        return [
            strip_compute(
                data["ele"],
                data["snr"],
                _LAMBDA / 2,
                cfg["maxH"],
                cfg["desiredP"],
                cfg["minH"],
                lsp_method="fast",
            )
            for _, _, data in tracks
        ]

    expected = reference()
    grids = [result[5] for result in expected]

    def retrieve() -> list:
        return [
            snr_to_sea_height(
                raw["snr"],
                np.deg2rad(raw["ele"]),
                wavelength_m=_LAMBDA,
                height_search_m=(grid[0], grid[-1]),
                n_freqs=grid.size,
                detrend_order=cfg["polyV"],
                detrend_axis="elevation",
                linearize=True,
                spectrum_elevation_rad=spectrum_limits,
                floating_mean=True,
            )
            for (_, raw, _), grid in zip(tracks, grids, strict=True)
        ]

    actual = retrieve()
    errors = []
    prior_diffs = []
    if args.tracks:
        print("PRN  pass     fit spectrum   gnssrefl   rinexpy    prior (m)   QC")
    for (meta, raw, data), ref, out in zip(tracks, expected, actual, strict=True):
        height, peak, _, _, _, grid, amplitude = ref
        mask = out["spectrum_mask"]
        np.testing.assert_array_equal(raw["seconds"][mask], data["seconds"])
        np.testing.assert_allclose(out["detrended"][mask], data["snr"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(
            out["frequencies_per_sin_elev"] * _LAMBDA / 2, grid, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(out["amplitude"], amplitude, rtol=0, atol=1e-8)
        np.testing.assert_allclose(out["height_m"], height, rtol=0, atol=1e-10)
        errors.append((abs(out["height_m"] - height), max(abs(out["amplitude"] - amplitude))))

        # gnssrefl uses the open NReg interval for noise. Apply that exact
        # rule to both spectra, including when the outermost grid bin differs.
        noise = (grid > cfg["NReg"][0]) & (grid < cfg["NReg"][1])
        passed, reason = check_arc_quality(meta, height, peak, amplitude[noise].mean(), cfg)
        assert (passed, reason) == check_arc_quality(
            meta, out["height_m"], out["peak_amplitude"], out["amplitude"][noise].mean(), cfg
        )
        sv, az = meta["sat"], meta["az_min_ele"]
        prior = priors[(priors[:, 2] == sv) & (priors[:, 5] <= az) & (az < priors[:, 6]), 1]
        assert prior.size <= 1
        if not passed:
            counts["weak amplitude" if reason == "amp" else reason] += 1
        elif prior.size:
            counts["accepted with prior"] += 1
            prior_diffs.append(abs(prior[0] - out["height_m"]))
        else:
            counts["accepted without prior"] += 1
        if args.tracks:
            print(
                f"G{sv:02d}  {meta['arc_type']:7s} {len(mask):4d} {mask.sum():8d}"
                f" {height:10.6f} {out['height_m']:9.6f}"
                f" {prior[0] if prior.size else np.nan:8.3f}    {reason or 'pass'}"
            )
    print(dict(counts))
    print(
        "Height grids (bins, first height in m)",
        Counter((g.size, round(float(g[0]), 6)) for g in grids),
    )
    dh, da = np.max(errors, axis=0)
    print(f"{len(errors)} matched tracks, max difference {dh:.3g} m and {da:.3g} linear amplitude")
    print(
        f"{len(prior_diffs)} accepted with long-term references, "
        f"median absolute difference {np.median(prior_diffs):.4f} m"
    )
    for label, fn in (
        ("rinexpy fit and spectrum", retrieve),
        ("gnssrefl spectrum on pre-detrended arcs", reference),
    ):
        ms = 1e3 * statistics.median(timeit.repeat(fn, repeat=args.repeat, number=1))
        print(f"{label}, median over {args.repeat} runs of {len(tracks)} tracks  {ms:.2f} ms")


if __name__ == "__main__":
    main()
