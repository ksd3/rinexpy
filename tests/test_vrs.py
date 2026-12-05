"""Tests for the VRS (Virtual Reference Station) synthesizer."""

from __future__ import annotations

import numpy as np

from rinexpy.geodesy import lla_to_ecef
from rinexpy.rtk import double_difference_solve
from rinexpy.vrs import synthesize_vrs

_LAMBDA_L1 = 0.190293672798365


def _build(
    bases_lla, rover_lla, sv_positions, true_amb_cycles, wavelength, atmosphere_m: float = 0.0
):
    """Build a synthetic network: each base sees the SAME satellite
    positions (i.e. the SVs are far overhead and don't move across the
    short network baseline). Each base experiences the same atmosphere
    bias on every SV."""
    sv = np.asarray(sv_positions, dtype=float)
    bases = []
    for lat, lon, alt in bases_lla:
        base = np.array(lla_to_ecef(lat, lon, alt))
        rho = np.linalg.norm(sv - base, axis=1)
        bases.append(
            {
                "base_position": tuple(base),
                "sv_positions": sv.copy(),
                "pr": rho + atmosphere_m,
                "phase": rho / wavelength + true_amb_cycles,
            }
        )
    rover = np.array(lla_to_ecef(*rover_lla))
    rover_rho = np.linalg.norm(sv - rover, axis=1)
    rover_obs = {
        "pr": rover_rho + atmosphere_m,
        "phase": rover_rho / wavelength + true_amb_cycles,
        "sv_positions": sv.copy(),
    }
    return bases, rover, rover_obs


def _sv_geometry():
    """Absolute SV ECEF positions (far enough above Earth that small
    surface baselines don't change which SV-to-base vector you get)."""
    earth = np.array(lla_to_ecef(40.0, -3.0, 0.0))
    return np.array(
        [
            earth + np.array([2.0e7, 1.0e7, 1.5e7]),
            earth + np.array([-2.0e7, 1.0e7, 1.5e7]),
            earth + np.array([0, 2.0e7, 2.0e7]),
            earth + np.array([0, -2.0e7, 1.0e7]),
            earth + np.array([1.5e7, 0, 1.7e7]),
            earth + np.array([-1.0e7, -1.5e7, 1.3e7]),
        ]
    )


def test_vrs_master_only_returns_rover_geometry():
    """With one base, VRS should produce observations whose pseudorange
    equals |sv - rover| + the master's residual (which is the
    atmosphere if any)."""
    sv = _sv_geometry()
    bases, rover, _ = _build(
        bases_lla=[(40.0, -3.0, 100.0)],
        rover_lla=(40.05, -3.05, 100.0),
        sv_positions=sv,
        true_amb_cycles=np.zeros(sv.shape[0]),
        wavelength=_LAMBDA_L1,
        atmosphere_m=5.0,
    )
    vrs = synthesize_vrs(bases, tuple(rover), wavelength=_LAMBDA_L1)
    rho_rover = np.linalg.norm(np.asarray(vrs["sv_positions"]) - rover, axis=1)
    # Master residual is +5 m (atmosphere); VRS pseudorange = rho_rover + 5.
    assert np.allclose(vrs["pr"], rho_rover + 5.0, atol=1e-6)


def test_vrs_three_bases_solve_recovers_rover():
    """With 3+ bases and a synthesized VRS, an ordinary single-baseline
    DD solve against the VRS should return a baseline close to zero
    (rover - VRS position = 0)."""
    sv = _sv_geometry()
    bases, rover, rover_obs = _build(
        bases_lla=[
            (40.00, -3.00, 100.0),
            (40.20, -3.05, 100.0),
            (40.00, -2.80, 100.0),
        ],
        rover_lla=(40.10, -2.95, 100.0),
        sv_positions=sv,
        true_amb_cycles=np.zeros(sv.shape[0]),
        wavelength=_LAMBDA_L1,
        atmosphere_m=3.0,
    )
    vrs = synthesize_vrs(bases, tuple(rover), wavelength=_LAMBDA_L1)
    sol = double_difference_solve(
        rover_obs["pr"],
        vrs["pr"],
        rover_obs["phase"],
        vrs["phase"],
        rover_obs["sv_positions"],
        vrs["base_position"],
        wavelength=_LAMBDA_L1,
    )
    bx, by, bz = sol["baseline"]
    assert np.sqrt(bx * bx + by * by + bz * bz) < 0.5


def test_vrs_requires_bases():
    import pytest

    with pytest.raises(ValueError):
        synthesize_vrs([], (0, 0, 0), wavelength=_LAMBDA_L1)


def test_vrs_sv_ordering_mismatch_raises():
    import pytest

    sv = _sv_geometry()
    bases, rover, _ = _build(
        bases_lla=[(40.0, -3.0, 100.0), (40.05, -3.0, 100.0)],
        rover_lla=(40.02, -3.0, 100.0),
        sv_positions=sv,
        true_amb_cycles=np.zeros(sv.shape[0]),
        wavelength=_LAMBDA_L1,
    )
    # Truncate one base's SV table.
    bases[1]["sv_positions"] = bases[1]["sv_positions"][:-1]
    with pytest.raises(ValueError):
        synthesize_vrs(bases, tuple(rover), wavelength=_LAMBDA_L1)


def test_vrs_preserves_the_master_at_a_shared_antenna():
    sv = _sv_geometry()
    antenna = (46.877, 7.465, 950.0)
    bases, rover, _ = _build(
        [antenna, antenna, (46.879, 7.464, 950), (46.875, 7.462, 950)],
        antenna,
        sv,
        np.arange(len(sv)),
        _LAMBDA_L1,
    )
    bases[1]["pr"] += 70000.0
    bases[1]["phase"] += 70000.0 / _LAMBDA_L1 + np.arange(len(sv)) * 33
    actual = synthesize_vrs(bases, tuple(rover), wavelength=_LAMBDA_L1)
    for field in ("phase", "pr", "sv_positions"):
        np.testing.assert_array_equal(actual[field], bases[0][field])
        assert not np.shares_memory(actual[field], bases[0][field])


def test_vrs_mixes_only_aligned_carrier_phases():
    sv = _sv_geometry()
    bases, rover, expected = _build(
        [(40.0, -3.0, 0), (40.0, -2.8, 0), (40.2, -3.0, 0)],
        (40.05, -2.95, 0),
        sv,
        np.arange(len(sv)),
        _LAMBDA_L1,
    )
    bases[1]["phase"] += np.arange(len(sv)) * 5
    actual = synthesize_vrs(bases, tuple(rover), wavelength=_LAMBDA_L1)
    np.testing.assert_allclose(actual["phase"], expected["phase"], rtol=0, atol=1e-6)
    aligned = synthesize_vrs(bases, tuple(rover), wavelength=_LAMBDA_L1, phase_aligned=True)
    np.testing.assert_allclose(
        aligned["phase"], expected["phase"] + 1.25 * np.arange(len(sv)), rtol=0, atol=1e-6
    )


def test_dateline_and_missing_links_use_the_local_plane_or_master():
    sv = _sv_geometry()
    bases, rover, expected = _build(
        [(5.0, 179.9, 50), (5.0, -179.9, 50), (5.2, 179.9, 50)],
        (5.05, 179.95, 50),
        sv,
        np.arange(len(sv)),
        _LAMBDA_L1,
    )
    for base, d in zip(bases, [0.0, 4.0, 8.0], strict=True):
        base["sv"] = [f"G{i + 1:02d}" for i in range(len(sv))]
        base["sv_positions"] = np.stack([sv, sv])
        base["pr"] = np.stack([base["pr"] + d, base["pr"] - d])
        base["phase"] = np.stack([base["phase"] + d, base["phase"] - d])
    bases[1]["pr"][0, 0] = np.nan
    bases[2]["phase"][1, 1] = np.nan
    bases[0]["pr"][0, 2] = np.nan
    result = synthesize_vrs(bases, tuple(rover), wavelength=_LAMBDA_L1, phase_aligned=True)
    for field in ["pr", "phase"]:
        truth = expected[field] + np.array([3.0, -3.0])[:, None]
        if field == "pr":
            truth[0, 0] -= 3
            truth[0, 2] = np.nan
        else:
            truth[1, 1] += 3
        np.testing.assert_allclose(result[field], truth, rtol=0, atol=1e-6)


def test_vrs_rejects_mismatched_tags_and_ambiguous_axes():
    import pytest

    sv = _sv_geometry()
    bases, rover, _ = _build(
        [(40.0, 5.0, 100), (40.0, 5.1, 100), (40.0, 5.2, 100)],
        (40.2, 5.15, 100),
        sv,
        np.zeros(len(sv)),
        _LAMBDA_L1,
    )
    bases[1]["pr"] += 1e3
    # A line of bases cannot constrain a two-dimensional gradient.
    output = synthesize_vrs(bases, tuple(rover), wavelength=_LAMBDA_L1)
    np.testing.assert_allclose(output["pr"], np.linalg.norm(sv - rover, axis=-1), atol=1e-7, rtol=0)
    for w in (0, np.nan, -0.25):
        with pytest.raises(ValueError, match="wavelength"):
            synthesize_vrs(bases, tuple(rover), wavelength=w)
    for base in bases:
        base["sv"] = list("ABCDEF")[: len(sv)]
    bases[-1]["sv"].reverse()
    with pytest.raises(ValueError, match="satellite labels"):
        synthesize_vrs(bases, tuple(rover), wavelength=_LAMBDA_L1)
    bases[1]["phase"] = bases[1]["phase"][:, None]
    with pytest.raises(ValueError, match="shapes"):
        synthesize_vrs(bases, tuple(rover), wavelength=_LAMBDA_L1)


def test_vrs_carries_satellite_axis_and_rejects_missing_labels():
    import pytest

    sv = _sv_geometry()
    bases, rover, _ = _build(
        [(40.0, 5.0, 100), (40.0, 5.1, 100)],
        (40.2, 5.15, 100),
        sv,
        np.zeros(len(sv)),
        _LAMBDA_L1,
    )
    assert "sv" not in synthesize_vrs(bases, tuple(rover), wavelength=_LAMBDA_L1)
    labels = np.array([f"G{i + 1:02d}" for i in range(len(sv))])
    bases[0]["sv"] = labels
    with pytest.raises(ValueError, match="satellite labels"):
        synthesize_vrs(bases, tuple(rover), wavelength=_LAMBDA_L1)
    bases[1]["sv"] = labels
    output = synthesize_vrs(bases, tuple(rover), wavelength=_LAMBDA_L1)
    np.testing.assert_array_equal(output["sv"], labels)
    labels[0] = "  "
    assert output["sv"][0] == "G01"
    with pytest.raises(ValueError, match="satellite labels"):
        synthesize_vrs(bases, tuple(rover), wavelength=_LAMBDA_L1)
