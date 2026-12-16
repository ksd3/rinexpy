# Top-level API

Use `import rinexpy as rp` for the entry points below. These signatures
show parameter names and defaults. For the units, return values and
options in your installed version, run `help(rp.spp_from_rinex)` or
inspect any other function the same way.

```python
import inspect
import rinexpy as rp

print(rp.__version__)
print(inspect.signature(rp.load))
```

## Which reader should I use?

| Goal | Call | Result |
|---|---|---|
| Identify a product or inspect its header | `rp.rinexinfo(path)` or `rp.rinexheader(path)` | Dictionary |
| Read epoch labels at file precision | `rp.gettime(path, precise=True)` | DataArray with optional picosecond residual |
| Select GPS signals | `rp.load(path, use="G", meas=["C1C", "L1C"])` | Observation dataset |
| Keep both tracking digits | `rp.rinexobs(path, useindicators=True)` | Variables such as `L1Clli` and `L1Cssi` |
| Keep broadcasts in file order | `rp.rinexnav(path, records=True)` | Dataset indexed by `record` |
| Keep RINEX 4 system messages | `rp.load_nav4(path)` | Dictionary with EPH, STO, EOP and ION lists |
| Get both clock products in one pass | `rp.load_clock_products(path)` | Satellite and receiver datasets |

`tlim=(start, end)` includes both endpoints. For observations, `meas`
selects prefixes and `interval` gives the minimum time spacing in seconds.
Use `use` to select constellation letters. The [module index](modules.md)
also covers functions imported from submodules.

## Loading and inspection

[Start with a bundled file](../quickstart.md). `load` detects RINEX observations, navigation, MET, clocks, SP3 and NetCDF. A multi-product NetCDF file returns a dictionary of datasets. Close each dataset after use.

**`batch_convert`** — Convert every file in `path` matching `glob` to NetCDF in `out`.

```text
rp.batch_convert(path, glob, out, *, use=None, tlim=None, useindicators=False,
    meas=None, verbose=False, fast=True, workers=None, mp_context=None,
    raise_on_error=False)
```

**`gettime`** — Extract just the timestamp axis from a RINEX file.

```text
rp.gettime(fn, *, precise=False)
```

**`load`** — Auto-detect the type of `rinexfn` and dispatch to the right reader.

```text
rp.load(rinexfn, out=None, *, use=None, tlim=None, useindicators=False, meas=None,
    verbose=False, overwrite=False, fast=True, interval=None, records=False,
    message_types=None)
```

**`rinexnav`** — Read a RINEX 2, 3 or 4 NAV file (or open a `.nc` group).

```text
rp.rinexnav(fn, outfn=None, *, use=None, group='NAV', tlim=None, overwrite=False,
    records=False, message_types=None)
```

**`rinexobs`** — Read any RINEX 2, 3 or 4 OBS file (or open a `.nc` group).

```text
rp.rinexobs(fn, outfn=None, *, use=None, group='OBS', tlim=None, useindicators=False,
    meas=None, verbose=False, overwrite=False, fast=True, interval=None)
```

**`navheader2`** — Parse a RINEX-2 NAV header into a dict.

```text
rp.navheader2(f)
```

**`navheader3`** — Parse a RINEX-3 NAV header into a dict, decoding correction tables.

```text
rp.navheader3(f)
```

**`obsheader2`** — Parse a RINEX-2 OBS header.

```text
rp.obsheader2(f, *, useindicators=False, meas=None)
```

**`obsheader3`** — Parse a RINEX-3 OBS header.

```text
rp.obsheader3(f, *, use=None, meas=None)
```

**`rinexheader`** — Return a parsed header dict for any RINEX-family input.

```text
rp.rinexheader(fn)
```

**`rinexinfo`** — Return a small dict describing a RINEX, CRINEX, SP3, or NetCDF file.

```text
rp.rinexinfo(fn)
```

**`opener`** — Yield a text stream for `fn`, transparently decompressing as needed.

```text
rp.opener(fn, *, header=False)
```

**`globber`** — List files in `path` matching one or more glob patterns.

```text
rp.globber(path, glob)
```

**`to_datetime`** — Convert an `xarray` time coord (or anything else) to `datetime`.

```text
rp.to_datetime(times)
```

## Streaming, storage and async I/O

Use [observation blocks](../tooling/streaming.md) to bound memory, [Dask](../tooling/io.md) to select files, or [async iterators](../tooling/async.md) to keep an event loop responsive.

**`iter_obs3_epochs`** — Stream one RINEX 3 or 4 observation epoch at a time.

```text
rp.iter_obs3_epochs(fn, *, use=None, tlim=None, interval=None, meas=None,
    useindicators=False)
```

**`iter_obs_chunks`** — Read RINEX 2, 3 or 4 observations in independent time blocks.

```text
rp.iter_obs_chunks(fn, *, chunk_size=256, use=None, tlim=None, interval=None, meas=None,
    useindicators=False)
```

**`load_lazy`** — Index observation files and defer their measurement arrays to Dask.

```text
rp.load_lazy(files, *, chunk_size=None, use=None, meas=None, tlim=None, interval=None,
    useindicators=False, strict=False)
```

**`aiter_load`** — Read files with a bounded number of outstanding tasks.

```text
rp.aiter_load(files, *, max_concurrency=4, ordered=True, **kwargs)
```

**`aiter_obs_chunks`** — Read one observation stream in bounded blocks off the event loop.

```text
rp.aiter_obs_chunks(fn, *, chunk_size=256, use=None, tlim=None, interval=None,
    meas=None, useindicators=False, prefetch=False)
```

**`aload`** — Async wrapper around `rinexpy.load`.

```text
rp.aload(fn, **kwargs)
```

**`aload_many`** — Read a batch in input order with at most four outstanding files by default.

```text
rp.aload_many(files, *, max_concurrency=4, **kwargs)
```

**`to_rinex_obs`** — Write a filtered or edited observation dataset as RINEX text.

```text
rp.to_rinex_obs(obs, fn, *, version=None, wrap_phase=False)
```

**`to_zarr`** — Write a parsed RINEX dataset to a Zarr store.

```text
rp.to_zarr(ds, store, *, mode='w', consolidated=None, zarr_format=None, chunks=None,
    storage_options=None)
```

## Observations and navigation

For the version-independent readers, see [observations](../formats/rinex-obs.md) and [navigation](../formats/rinex-nav.md). `records=True` preserves repeated broadcasts.

**`obstime2`** — Read just the RINEX 2 observation epochs in file order.

```text
rp.obstime2(fn, *, verbose=False, precise=False)
```

**`rinexobs2`** — Read RINEX-2 OBS data, merging across all selected systems.

```text
rp.rinexobs2(fn, use=None, *, tlim=None, useindicators=False, meas=None, verbose=False,
    fast=True, interval=None)
```

**`obstime3`** — Read just the RINEX 3/4 observation epochs, excluding special events.

```text
rp.obstime3(fn, *, verbose=False, precise=False)
```

**`rinexobs3`** — Read a RINEX 3 or 4 OBS file into an `xarray.Dataset`.

```text
rp.rinexobs3(fn, use=None, *, tlim=None, useindicators=False, meas=None, verbose=False,
    fast=False, interval=None, use_jit=None, use_native=None)
```

**`navtime2`** — Return all unique epoch timestamps in a RINEX-2 NAV file.

```text
rp.navtime2(fn)
```

**`rinexnav2`** — Read a RINEX-2 navigation file into an `xarray.Dataset`.

```text
rp.rinexnav2(fn, *, tlim=None, records=False)
```

**`navtime3`** — Return all unique epoch timestamps in a RINEX-3 NAV file.

```text
rp.navtime3(fn)
```

**`rinexnav3`** — Read a RINEX-3 navigation file into an `xarray.Dataset`.

```text
rp.rinexnav3(fn, *, use=None, tlim=None, records=False)
```

**`iter_nav4_records`** — Stream RINEX 4 messages in their original order.

```text
rp.iter_nav4_records(fn, *, kinds=None)
```

**`load_nav4`** — Group RINEX 4 EPH, STO, EOP and ION navigation records.

```text
rp.load_nav4(fn)
```

**`navtime4`** — Scan supported RINEX 4 EPH clock epochs without decoding orbits.

```text
rp.navtime4(fn)
```

**`rinexnav4`** — Read RINEX 4 EPH messages into an xarray Dataset.

```text
rp.rinexnav4(fn, *, use=None, tlim=None, records=False, message_types=None)
```

**`write_nav3`** — Write RINEX 3 broadcast records for all seven supported systems.

```text
rp.write_nav3(ds, outpath)
```

**`phase_shift_cycles`** — Look up the phase correction already applied to each satellite in RINEX 3.

```text
rp.phase_shift_cycles(obs, signal)
```

## Receiver recordings and clock alignment

Start with a [u-blox recording](../formats/receiver-binary.md) or [RTCM messages](../formats/rtcm.md). Distinguish time labels from clock corrections to code and phase.

**`UBXDecoder`** — Recover checksum-validated messages across arbitrary binary reads.

```text
rp.UBXDecoder(*, check_crc=True)
```

**`iter_ubx_chunks`** — Read a UBX recording or live feed in bounded batches of GPS epochs.

```text
rp.iter_ubx_chunks(source, *, chunk_size=1024, use=None, meas=None, tlim=None,
    useindicators=True, marker_name=None, strict=False)
```

**`load_ubx`** — Read u-blox RXM-RAWX version 1 into RINEX 3.05 observation variables.

```text
rp.load_ubx(source, *, use=None, meas=None, tlim=None, useindicators=True,
    marker_name=None, strict=False)
```

**`RTCM3Decoder`** — Incrementally decode RTCM3 from arbitrary socket, file or serial reads.

```text
rp.RTCM3Decoder(*, check_crc=True, message_types=None)
```

**`load_rtcm3`** — Convert a finite RTCM3 recording of full-range MSM4 to MSM7 to observations.

```text
rp.load_rtcm3(source, *, reference_time, station_id=None, use=None, meas=None,
    tlim=None, useindicators=True, glonass_channels=None, beidou_time='BDT',
    marker_name=None, strict=False)
```

**`msm_lock_bounds`** — Convert a phase lock indicator into a range of possible durations.

```text
rp.msm_lock_bounds(msg_id, lock_time)
```

**`msm_time`** — Resolve one RTCM3 multi-signal message to its nearest GPS calendar time.

```text
rp.msm_time(message, reference_time, *, beidou_time='BDT')
```

**`align_receiver_clock`** — Correct small receiver time offsets relative to a known sampling grid.

```text
rp.align_receiver_clock(obs, interval_s, *, max_offset_s, nav=None)
```

**`apply_receiver_clock`** — Apply or reverse a known receiver offset to dates, code and phase.

```text
rp.apply_receiver_clock(obs, offsets_s=None, *, drift_s_s=None, nav=None, undo=False)
```

## Broadcast states and GPS time

Keep the [selection policy](../formats/rinex-nav.md#choose-an-orbit-policy) and source time scale with a replay.

**`BroadcastEphemeris`** — Index one GPS message family for repeated transmit-time queries.

```text
rp.BroadcastEphemeris(nav, *, message_type='LNAV', cnav_health_bands=None,
    exclude_lnav_conflicts=False, respect_health_updates=False)
```

**`GlonassEphemeris`** — Index GLONASS FDMA broadcasts for repeated state queries in UTC.

```text
rp.GlonassEphemeris(nav, *, legacy_day_frames=False)
```

**`broadcast_state`** — Return ECEF positions, clocks and ages from GPS at GPST transmit times.

```text
rp.broadcast_state(nav, sv, time, *, max_age_s=7200.0, healthy_only=True,
    selection='nearest', selection_time=None, message_type='LNAV',
    cnav_health_bands=None, exclude_lnav_conflicts=False, respect_health_updates=False,
    velocity=False)
```

**`glonass_state`** — Return FDMA positions, velocities, clocks and channels at UTC epochs.

```text
rp.glonass_state(nav, sv, time, *, max_age_s=900.0, healthy_only=True,
    selection='nearest', legacy_day_frames=False)
```

**`glonass_channels`** — Resolve GLONASS FDMA channel numbers in observation satellite order.

```text
rp.glonass_channels(obs, nav=None)
```

**`glonass_dual_phase`** — Convert two GLONASS FDMA phases to meters and combine them.

```text
rp.glonass_dual_phase(obs, nav=None, *, l1='L1C', l2='L2P')
```

**`keplerian2ecef`** — Compute ECEF positions at the broadcast clock epochs.

```text
rp.keplerian2ecef(sv)
```

**`gpst_to_utc`** — Convert GPS calendar labels to UTC for products such as IONEX.

```text
rp.gpst_to_utc(times, *, leap_second='raise')
```

**`utc_to_gpst`** — Convert UTC timestamps to GPS calendar readings at nanosecond precision.

```text
rp.utc_to_gpst(times)
```

## Precise orbits, clocks and stability

Check [product units and time systems](../formats/sp3-clk.md). Satellite clocks are indexed by time and satellite. Receiver records can have different sampling rates.

**`load_sp3`** — Read an SP3-a/b/c/d file into an `xarray.Dataset`.

```text
rp.load_sp3(fn, outfn=None, *, overwrite=False, mask_missing=False, include_flags=False,
    include_accuracy=False, use=None, tlim=None)
```

**`sp3_range_sigma`** — Project SP3 orbit and clock uncertainties onto the receiver's line of sight.

```text
rp.sp3_range_sigma(sp3, receiver_ecef_m, *, include_clock=True, assume_independent=False)
```

**`sp3time`** — Read SP3 epochs without decoding any satellite measurements.

```text
rp.sp3time(fn)
```

**`stitch_sp3`** — Load and concatenate consecutive daily SP3 files along time.

```text
rp.stitch_sp3(*paths, mask_missing=False, include_flags=False, include_accuracy=False,
    use=None, tlim=None)
```

**`write_sp3`** — Write an SP3-c or SP3-d orbit product.

```text
rp.write_sp3(ds, outpath, *, version='c')
```

**`clktime`** — Read sorted, unique epochs with a valid satellite clock bias.

```text
rp.clktime(fn, *, use=None, tlim=None)
```

**`clock_stations`** — Read the solution station table from a RINEX clock header.

```text
rp.clock_stations(source)
```

**`interpolate_clk`** — Linearly interpolate one satellite's clock bias.

```text
rp.interpolate_clk(ds, sv, epoch, *, max_gap=None)
```

**`interpolate_clocks`** — Interpolate satellite clocks on a common time grid.

```text
rp.interpolate_clocks(ds, times, *, svs=None, max_gap=None)
```

**`load_clk`** — Read satellite clock biases from a RINEX clock file.

```text
rp.load_clk(fn, *, use=None, tlim=None, include_auxiliary=False)
```

**`load_clock_products`** — Read satellite and receiver clocks together in a single pass.

```text
rp.load_clock_products(fn, *, use=None, stations=None, types=None, tlim=None,
    include_auxiliary=True)
```

**`load_receiver_clocks`** — Read receiver clock measurements and discontinuities in file order.

```text
rp.load_receiver_clocks(fn, *, stations=None, types=None, tlim=None)
```

**`stitch_clk`** — Join RINEX satellite clocks from consecutive or overlapping files.

```text
rp.stitch_clk(*paths, use=None, tlim=None, include_auxiliary=False)
```

**`interpolate_sp3`** — Interpolate SP3 satellite positions to arbitrary epochs.

```text
rp.interpolate_sp3(sp3, times, *, order=10, extrapolate=True, max_gap=None)
```

**`compare_orbits`** — Compare two GNSS orbit products on their exact common times and satellites.

```text
rp.compare_orbits(reference, candidate, *, align_clock='none', min_clock_satellites=2,
    max_gap_s=None, assume_aligned=False)
```

**`sisre`** — Estimate signal-in-space range error from matched orbit and clock differences.

```text
rp.sisre(differences, *, weights)
```

**`sisre_weights`** — Compute orbit-error weights for uniformly distributed ground users.

```text
rp.sisre_weights(orbit_radius_m, *, elevation_deg, earth_radius_m=6371000.0)
```

**`clock_stability`** — Compute overlapping Allan, modified Allan, time and Hadamard deviation.

```text
rp.clock_stability(offsets_s, taus=None, *, sample_interval_s=None)
```

**`receiver_clock_difference`** — Subtract receiver analysis clocks on exact common epochs.

```text
rp.receiver_clock_difference(clocks, station_a, station_b, *, max_step_s=None)
```

## Position, velocity and ambiguities

Start from RINEX for a [GPS fix or velocity](../positioning/spp.md) or a [short baseline](../positioning/rtk.md). For [static PPP](../positioning/ppp.md), pass datasets with matching time coverage.

**`gps_transmit_states`** — Match GPS ranges to healthy LNAV states at each signal's emission.

```text
rp.gps_transmit_states(obs, nav, *, dual_frequency=False, codes=None, max_age_s=7200.0,
    selection='nearest', exclude_lnav_conflicts=False, respect_health_updates=False,
    receiver_ecef_m=None)
```

**`spp_from_rinex`** — Solve independent GPS single-point positions from RINEX OBS and NAV.

```text
rp.spp_from_rinex(obs, nav, *, epoch=None, dual_frequency=False, codes=None,
    elevation_mask_deg=7.0, initial_guess=None, max_age_s=7200.0, selection='nearest',
    exclude_lnav_conflicts=False, respect_health_updates=False, apply_tropo=True,
    tropo_mapping='saastamoinen', apply_klobuchar=None, raim=False, sigma_pr=5.0,
    p_fa=0.0001, max_exclusions=2)
```

**`tdcp_from_rinex`** — Estimate displacement and mean velocity from GPS L1 phases.

```text
rp.tdcp_from_rinex(obs, nav, *, receiver_ecef_m=None, code=None, lag=1, max_gap_s=None,
    elevation_mask_deg=10.0, max_age_s=7200.0, selection='nearest',
    exclude_lnav_conflicts=False, respect_health_updates=False, max_residual_m=0.1,
    max_exclusions=1, apply_tropo=True, slip_masks=None)
```

**`GroupDelayIndex`** — Prepare one NAV group-delay field for repeated snapshots or grids.

```text
rp.GroupDelayIndex(nav, *, field='TGD')
```

**`spp_solve`** — Single-point positioning least-squares.

```text
rp.spp_solve(sv_ecef, pseudoranges, *, initial_guess=(0.0, 0.0, 0.0), max_iter=10,
    tol=0.001, raim=False, sigma_pr=5.0, p_fa=0.0001, max_exclusions=2, sv_labels=None,
    dcb_records=None, dcb_obs_code='', dcb_station='', dcb_epoch=None, tgd_map=None,
    tgd_gamma=1.0)
```

**`rtk_from_rinex`** — Estimate short GPS L1 baselines from rover OBS, base OBS and broadcast NAV.

```text
rp.rtk_from_rinex(rover, base, nav, *, base_position_ecef=None, epoch=None, code=None,
    elevation_mask_deg=10.0, selection='nearest', exclude_lnav_conflicts=False,
    respect_health_updates=False, max_age_s=7200.0, max_gap_s=None, sigma_pr=0.5,
    sigma_phase=0.005, ratio_threshold=3.0, min_likelihood_ratio=10000.0,
    min_lock_to_fix=2, partial_history=False, apply_tropo=True, apply_offsets=True,
    antex=None)
```

**`lambda_resolve`** — Resolve carrier ambiguities and apply a second-best to best ratio test.

```text
rp.lambda_resolve(a_float, Q, *, ratio_threshold=3.0, min_likelihood_ratio=1.0,
    max_nodes=100000, max_seconds=None)
```

**`lambda_dual_freq`** — Resolve two carrier ambiguities per satellite in cycles.

```text
rp.lambda_dual_freq(a_l1_float, a_l2_float, cov_block=None, *, p1_m=None, p2_m=None,
    sigma_threshold=0.25, phi1_cycles=None, phi2_cycles=None, f1=1575420000.0,
    f2=1227600000.0, ratio_threshold=3.0, min_likelihood_ratio=1.0, max_nodes=100000,
    max_seconds=None)
```

**`ppp_solve`** — Static-receiver PPP driver.

```text
rp.ppp_solve(obs, sp3, clk=None, *, initial_position_ecef=None, obs_codes=None,
    sigma_code=1.0, sigma_phase=0.005, elevation_mask_deg=7.0, max_epochs=None,
    max_clock_gap=None, max_orbit_gap=None, max_phase_gap=None,
    max_code_residual_m=1000.0, max_phase_residual_m=0.25, slip_masks=None,
    apply_light_time=None, apply_relativity=None, apply_tropo=True, estimate_zwd=False,
    sigma_zwd_rate_m_per_sqrt_hr=0.01, pressure_hpa=None, max_pressure_gap=None,
    antenna=None, apply_marker_offset=False, gpt2w_grid=None,
    gpt2w_wet_model='saastamoinen', dcb_records=None, station_id='',
    apply_wind_up=False, apply_solid_tides=False, ocean_loading=None,
    ocean_constituents=11, pole_eop=None, ocean_pole_grid=None, pole_convention='2018',
    satellite_antennas=None, ssr=None)
```

## Quality, reflections and electron content

See the [research examples](../research.md) for units, arc boundaries, signal choice and comparisons with external products.

**`code_multipath`** — Estimate code multipath and noise on mixed-constellation observations.

```text
rp.code_multipath(obs, *, nav=None, bands=None, slip_masks=None, max_gap_s=None,
    reject_half_cycle=True, min_arc_samples=2)
```

**`detect_slips`** — Report cycle-slip candidates and actual coverage by satellite.

```text
rp.detect_slips(obs, *, threshold_cycles_mw=0.5, threshold_m_gf=None,
    threshold_cycles_phase=1.0, nav=None, bands=None, max_gap_s=None,
    max_phase_step_s=1.0, max_gf_step_m=None, reject_half_cycle=True, adaptive=False,
    as_mask=False)
```

**`hatch_filter`** — Carrier-smooth a code pseudorange series via the Hatch filter.

```text
rp.hatch_filter(pr_m, phase_m, *, window=100, slips=None)
```

**`hatch_filter_divergence_free`** — Smooth primary code with two phases that track its ionospheric drift.

```text
rp.hatch_filter_divergence_free(pr_m, phase1_m, phase2_m, *, f1=1575420000.0,
    f2=1227600000.0, window=100, slips=None)
```

**`reflector_heights`** — Estimate antenna-to-reflector distance on rising and setting SNR arcs.

```text
rp.reflector_heights(obs, sp3=None, *, signal='S1C', elevation_deg=None,
    azimuth_deg=None, receiver_ecef_m=None, max_orbit_gap_s=None, nav=None,
    fit_elevation_deg=(5.0, 30.0), spectrum_elevation_deg=None, height_search_m=(0.5,
    8.0), n_freqs=1501, detrend_order=4, max_gap_s=None, min_samples=20,
    min_span_deg=10.0, min_peak_to_noise=0.0)
```

**`snr_to_sea_height`** — SNR-based interferometric altimetry retrieval (Larson 2008/2013).

```text
rp.snr_to_sea_height(snr_db, elevation_rad, *, wavelength_m, height_search_m=(0.5,
    50.0), n_freqs=1024, detrend_order=4, linearize=False, detrend_axis='sin',
    spectrum_elevation_rad=None, floating_mean=False)
```

**`roti`** — Compute the rate of slant TEC and its trailing standard deviation.

```text
rp.roti(obs, *, nav=None, bands=None, window_s=300.0, min_samples=None, max_gap_s=None,
    slip_masks=None, reject_half_cycle=True, ddof=0)
```

**`code_leveled_tec`** — Estimate slant TEC by leveling carrier phase to code within each arc.

```text
rp.code_leveled_tec(obs, *, nav=None, bands=None, codes=None, biases=None, station=None,
    dcb_m=None, min_samples=3, max_gap_s=None, slip_masks=None, reject_half_cycle=True)
```

**`estimate_receiver_dcb`** — Estimate one receiver's differential code bias from external slant TEC.

```text
rp.estimate_receiver_dcb(obs, reference_stec, *, codes, biases=None,
    satellite_dcb_m=None, min_samples=30, min_satellites=3)
```

**`interp_tec`** — Bilinear spatial and linear temporal interpolation of vertical TEC.

```text
rp.interp_tec(ds, lat_deg, lon_deg, epoch, *, max_gap_s=None, rotate=False)
```

**`ionospheric_delay`** — Convert slant TEC to first-order code delay in meters.

```text
rp.ionospheric_delay(slant_tec_tecu, frequency_hz=1575420000.0)
```

**`load_ionex`** — Read an IONEX file into an `xarray.Dataset`.

```text
rp.load_ionex(fn, *, include_rms=False, include_height=False)
```

**`mslm_mapping`** — Return the CODE modified single-layer model factor for ground stations.

```text
rp.mslm_mapping(elevation_deg)
```

**`pierce_point`** — Intersect the satellite direction with a spherical ionospheric shell.

```text
rp.pierce_point(lat_deg, lon_deg, az_deg, el_deg, *, height_km=350.0,
    earth_radius_km=6371.0, station_height_km=0.0)
```

**`pierce_point_ecef`** — Find the pierce point directly from receiver and satellite positions.

```text
rp.pierce_point_ecef(receiver_ecef_m, satellite_ecef_m, *, height_km=350.0,
    earth_radius_km=6371.0)
```

**`slant_tec`** — Map vertical TEC at a pierce point to slant TEC in TECU.

```text
rp.slant_tec(vertical_tec_tecu, el_deg, *, height_km=350.0, earth_radius_km=6371.0,
    station_height_km=0.0)
```

**`read_ionex_dcb`** — Read the satellite and station DCBs from an IONEX header.

```text
rp.read_ionex_dcb(fn, *, default_pairs=None)
```

## Station products, antennas and biases

Check the station identifier, antenna, validity interval and [signal bias convention](../corrections/dcb.md).

**`load_sinex`** — Read station estimates from a SINEX 2.x file, including .ssc products.

```text
rp.load_sinex(fn, *, stations=None)
```

**`sinex_position`** — Return one station's published ECEF coordinates or propagate its velocity.

```text
rp.sinex_position(solutions, station, *, point=None, solution_id=None, epoch=None)
```

**`load_tro`** — Read the zenith solution from a SINEX_TRO 2.x or CODE 0.01 file.

```text
rp.load_tro(fn, *, stations=None)
```

**`apply_antex_pcv`** — Return the antenna PCV correction (m) for a (frequency, az, el).

```text
rp.apply_antex_pcv(entry, freq_id, el_deg, *, az_deg=None)
```

**`find_antenna`** — Find an ANTEX entry by type code (and optionally serial / epoch).

```text
rp.find_antenna(entries, type_code, *, serial=None, epoch=None, time_residual_ps=0)
```

**`load_antex`** — Read an ANTEX file into a list of antenna entries.

```text
rp.load_antex(fn, *, models=None)
```

**`pcv_corrections_for_observations`** — Return receiver antenna phase variations at a fixed station.

```text
rp.pcv_corrections_for_observations(entry, freq_id, sv_ecef, station_ecef)
```

**`receiver_antenna`** — Find the calibration matching a RINEX receiver antenna and radome.

```text
rp.receiver_antenna(entries, obs, *, epoch=None)
```

**`receiver_offset_enu`** — Return the offset from station marker to antenna in local ENU metres.

```text
rp.receiver_offset_enu(obs, antenna=None, freq_id=None)
```

**`gps_antenna_corrections`** — Compute the GPS L1/L2 ionosphere-free satellite antenna corrections.

```text
rp.gps_antenna_corrections(orbit, entries, receiver_ecef_m, *, sun_ecef_m=None)
```

**`BiasIndex`** — Index Bias-SINEX values by satellite, receiver, observable and interval.

```text
rp.BiasIndex(records)
```

**`get_bias`** — Return a signed Bias-SINEX estimate in metres, or None if unavailable.

```text
rp.get_bias(records, *, prn='', station='', system='', obs1, obs2='', epoch=None,
    bias_type=None, wavelength_m=None)
```

**`read_bsx`** — Read all Bias-SINEX solution blocks from a path or open text stream.

```text
rp.read_bsx(path)
```

## Atmosphere, Earth orientation and tides

Consult the [atmosphere](../corrections/atmosphere.md) and [tide](../corrections/tides.md) guides for auxiliary inputs.

**`load_met`** — Read a RINEX 2, 3 or 4 meteorological file into a time-indexed Dataset.

```text
rp.load_met(fn, *, tlim=None, meas=None, interval=None, mask_missing=True)
```

**`askne_nordius_zwd`** — Model zenith wet delay in metres from vapour pressure and profile data.

```text
rp.askne_nordius_zwd(e_hpa, weighted_mean_temperature_k, water_vapor_decrease_factor)
```

**`gpt2w`** — Evaluate surface weather and VMF1 coefficients at a geodetic point.

```text
rp.gpt2w(grid, lat_deg, lon_deg, epoch, altitude_m=0.0, *, seasonal=True)
```

**`load_gpt2w_grid`** — Read a complete rectangular GPT2w grid.

```text
rp.load_gpt2w_grid(path)
```

**`precipitable_water_vapor`** — Convert GNSS zenith wet delay in metres to precipitable water in mm.

```text
rp.precipitable_water_vapor(zwd_m, weighted_mean_temperature_k, *, refractivity='tu_wien')
```

**`interp_eop`** — Interpolate Earth orientation at one or more UTC epochs.

```text
rp.interp_eop(eop, epoch, *, max_gap=None)
```

**`load_eop`** — Read an IERS EOP C04 file in either the legacy or current layout.

```text
rp.load_eop(fn)
```

**`ocean_tide_loading_displacement`** — Local (east, north, up) ocean-tide-loading displacement at UTC epochs.

```text
rp.ocean_tide_loading_displacement(blq_entry, epoch, *, constituents=11)
```

**`ocean_tide_loading_ecef`** — ECEF ocean-tide-loading displacement at a station.

```text
rp.ocean_tide_loading_ecef(blq_entry, station_ecef, epoch, *, constituents=11)
```

**`read_blq`** — Read station displacement coefficients from a Scherneck BLQ file.

```text
rp.read_blq(path)
```

**`load_ocean_pole_grid`** — Load the Desai ocean pole tide deformation grid distributed by IERS.

```text
rp.load_ocean_pole_grid(fn)
```

**`ocean_pole_tide_displacement`** — Displacement due to the ocean response to polar motion.

```text
rp.ocean_pole_tide_displacement(station_ecef, eop, epoch, *, grid=None, convention='2010')
```

**`pole_tide_displacement`** — Compute the solid Earth pole tide from a polar motion time series.

```text
rp.pole_tide_displacement(station_ecef, eop, epoch, *, convention='2010')
```

**`solid_earth_tides`** — Compute solid-Earth tidal offsets at one fixed GNSS site.

```text
rp.solid_earth_tides(station_ecef_m, times_utc, *, sun_ecef_m=None, moon_ecef_m=None)
```

## Submodules

These guides cover module-specific functionality alongside the top-level calls.

| Module | Page |
| --- | --- |
| `rinexpy.tools` | [Multi-file tools](../tooling/multi-file.md) |
| `rinexpy.geodesy` | [Atmospheric models](../corrections/atmosphere.md), [Single-point positioning](../positioning/spp.md) |
| `rinexpy.gpstime` | [Glossary § Time scales](glossary.md) |
| `rinexpy.rtcm3` | [RTCM and NTRIP](../formats/rtcm.md) |
| `rinexpy.rtcm2` | [RTCM and NTRIP](../formats/rtcm.md) |
| `rinexpy.ntrip` | [RTCM and NTRIP](../formats/rtcm.md) |
| `rinexpy.nmea` | [Receiver binary formats](../formats/receiver-binary.md) |
| `rinexpy.ubx` | [Receiver binary formats](../formats/receiver-binary.md) |
| `rinexpy.sbf` | [Receiver binary formats](../formats/receiver-binary.md) |
| `rinexpy.novatel` | [Receiver binary formats](../formats/receiver-binary.md) |
| `rinexpy.binex` | [Receiver binary formats](../formats/receiver-binary.md) |
| `rinexpy.sbas` | [SBAS and Galileo HAS](../formats/sbas-and-has.md) |
| `rinexpy.has` | [SBAS and Galileo HAS](../formats/sbas-and-has.md) |
| `rinexpy.beidou` | [Raw nav subframes](../formats/nav-subframes.md) |
| `rinexpy.gps_lnav`, `gps_cnav`, `gps_cnav2` | [Raw nav subframes](../formats/nav-subframes.md) |
| `rinexpy.galileo_nav` | [Raw nav subframes](../formats/nav-subframes.md) |
| `rinexpy.glonass` | [Raw nav subframes](../formats/nav-subframes.md) |
| `rinexpy.navic` | [Raw nav subframes](../formats/nav-subframes.md) |
| `rinexpy.nav4` | [Raw nav subframes](../formats/nav-subframes.md) |
| `rinexpy.rtk` | [RTK and integer fixing](../positioning/rtk.md) |
| `rinexpy.ppp` | [Precise point positioning](../positioning/ppp.md) |
| `rinexpy.ppp_rtk` | [Precise point positioning](../positioning/ppp.md) |
| `rinexpy.kalman`, `kalman_ztd`, `kalman_multignss` | [Kalman filters](../positioning/kalman.md) |
| `rinexpy.lambda_ar` | [LAMBDA and ambiguity resolution](../positioning/lambda.md) |
| `rinexpy.multifreq` | [LAMBDA and ambiguity resolution](../positioning/lambda.md) |
| `rinexpy.ssr` | [SSR corrections](../corrections/ssr.md) |
| `rinexpy.snapshot` | [Snapshot positioning](../positioning/snapshot.md) |
| `rinexpy.vrs` | [Network RTK and VRS](../positioning/network.md) |
| `rinexpy.network_dd` | [Network RTK and VRS](../positioning/network.md) |
| `rinexpy.gnssr` | [GNSS reflectometry](../positioning/gnssr.md) |
| `rinexpy.imu`, `imu_tight` | [IMU and INS fusion](../positioning/imu.md) |
| `rinexpy.time_transfer` | [Time transfer](../positioning/time-transfer.md) |
| `rinexpy.realtime` | [Real-time PPP](../positioning/realtime.md) |
| `rinexpy.cors` | [Module index](modules.md) |
| `rinexpy.qc` | [QC and cycle slips](../quality/qc.md) |
| `rinexpy.spoofing` | [Spoofing and jamming heuristics](../quality/spoofing.md) |
| `rinexpy.dcb`, `dcb_download` | [DCB and code biases](../corrections/dcb.md) |
| `rinexpy.tides`, `otl` | [Tides and station displacements](../corrections/tides.md) |
| `rinexpy.eop` | [EOP and Earth orientation](../corrections/eop.md) |
| `rinexpy.gpt2w` | [Atmospheric models](../corrections/atmosphere.md) |
| `rinexpy.met` | [Atmosphere products](../formats/atmosphere-products.md) |
| `rinexpy.antex`, `antex_calibrate` | [Atmosphere products](../formats/atmosphere-products.md) |
| `rinexpy.ionex` | [Atmosphere products](../formats/atmosphere-products.md) |
| `rinexpy.clk` | [SP3 and clock products](../formats/sp3-clk.md) |
| `rinexpy.sp3` | [SP3 and clock products](../formats/sp3-clk.md) |
| `rinexpy.nav_writer` | [RINEX navigation files](../formats/rinex-nav.md) |
| `rinexpy.streaming` | [Streaming over RAM-sized files](../tooling/streaming.md) |
| `rinexpy.writer` | [RINEX observation files](../formats/rinex-obs.md) |
| `rinexpy.asyncio` | [Async loading](../tooling/async.md) |
| `rinexpy.lazy` | [NetCDF and Zarr output](../tooling/io.md) |
| `rinexpy.zarr_io` | [NetCDF and Zarr output](../tooling/io.md) |
| `rinexpy.plots` | [Plotting helpers](../tooling/plots.md) |
| `rinexpy.plugins` | [Plugin system](../tooling/plugins.md) |
| `rinexpy.cli` | [Command-line interface](../tooling/cli.md) |
| `rinexpy.gw10` | [Receiver binary formats](../formats/receiver-binary.md) |

## Version

```python
import rinexpy as rp
print(rp.__version__)            # '0.1.0'
```

## Related pages

- [Module index](modules.md): a deeper per-module symbol table.
- [Glossary](glossary.md): GNSS-specific terminology.
