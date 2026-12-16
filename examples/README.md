# Examples

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/).
The first eight examples have bundled or simulated inputs. Use `--offline`
on the NTRIP example to replay bytes without connecting to a caster.

| Script | Example command or required inputs |
|---|---|
| [01 · Observation time series](01_basic_load_and_plot.py) | `uv run --extra plot python examples/01_basic_load_and_plot.py --save series.png` |
| [02 · Batch conversion](02_batch_convert.py) | `uv run --extra netcdf python examples/02_batch_convert.py -j 2` |
| [03 · Stream epochs](03_streaming_huge_file.py) | `uv run python examples/03_streaming_huge_file.py` |
| [04 · Interpolate a precise orbit](04_sp3_interpolation.py) | `uv run python examples/04_sp3_interpolation.py` |
| [05 · Sky plot](05_skyplot_from_nav.py) | `uv run --extra plot python examples/05_skyplot_from_nav.py --save sky.png` |
| [06 · Code positioning](06_spp_positioning.py) | `uv run python examples/06_spp_positioning.py` |
| [07 · Baseline estimation](07_rtk_baseline.py) | `uv run python examples/07_rtk_baseline.py` |
| [08 · Replay RTCM](08_ntrip_to_rtcm.py) | `uv run python examples/08_ntrip_to_rtcm.py --offline` |
| [09 · Daily position and wet delay](09_static_position.py) | Observations, overlapping SP3 and CLK products, optional ANTEX, SINEX and TRO |
| [10 · Cycle slips](10_cycle_slips.py) | `uv run python examples/10_cycle_slips.py --interval 30 --code-sigma 0.5` |
| [11 · Storm analysis](11_roti.py) | Observation and broadcast navigation files for the same day |
| [12 · Slant electron content](12_slant_tec.py) | Observations, navigation, an IONEX map and optional code biases |

The [research guide](../docs/research.md) explains the field comparisons,
download options and interpretation. For the static example, see
[the station replay](../docs/positioning/ppp.md). Use each script’s
`--help` where supported to choose paths and output options.
