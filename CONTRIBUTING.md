# Contributing to rinexpy

What you need to know to get from a fresh clone to a merged PR.

## Quick start

```sh
git clone https://github.com/ksd3/rinexpy
cd rinexpy
uv sync --frozen --all-extras
uv run --no-sync python -m pytest -q
```

The full environment builds the local C++ extension and needs a C++17
compiler. For portable development, omit `--all-extras`. To check the
selected observation decoder and installed kernels, use
`uv run --no-sync rinexpy backends`.

## Repository layout

```
rinexpy/
├── src/rinexpy/        # the pure-Python package
├── native/             # the optional C++17 extension (rinexpy-native)
├── tests/              # test modules, fixtures under tests/data/
├── examples/           # runnable scripts and field studies
├── benchmarks/         # reader timings and field comparisons
├── docs/               # mkdocs-material site
├── pyproject.toml
├── CHANGELOG.md
└── README.md
```

`docs/internals/architecture.md` has a per-module table if you're hunting
for where a feature lives.

## Development workflow

### Tests

Run the full suite before a PR. The following commands keep the active
project environment, select a module, and compare against GeoRinex.

```sh
uv run --no-sync python -m pytest -q
uv run --no-sync python -m pytest tests/test_obs3.py -v
uv run --with georinex==1.16.2 python -m pytest tests/test_parity.py -q
```

For the full Linux configuration with native, JIT and both NetCDF
engines, use this command from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 RINEXPY_USE_NATIVE=1 RINEXPY_USE_JIT=1 \
  uv run --frozen --all-extras --python 3.13 \
  --with georinex==1.16.2 --with h5netcdf==1.9.0 --with h5py==3.16.0 \
  python -m pytest -q -W error --tb=short
```

Some real-data checks need cached products. On a fresh machine, run
`uv run --extra lzw python -m pytest -q tests/test_ppp_realdata.py tests/test_rtcm3_real.py`
first to populate the orbit, clock and receiver examples. If a source
is unreachable, inspect the skip report. Run `uv run mkdocs build --strict`
after documentation changes.

### Linting and formatting

Both have to pass before a PR lands:

```sh
uv run ruff check src/ tests/ examples/ benchmarks/
uv run ruff format src/ tests/ examples/ benchmarks/
```

`ruff format` is the formatter, not `black`. Line length is 100,
target version is `py311`.

### Type checking

Optional locally, not gated yet:

```sh
uv run python -m mypy --python-version 3.13 src/rinexpy
```

### Benchmarks

If a PR claims a perf change, include a fresh `bench_obs3.py` run:

```sh
uv run --with georinex==1.16.2 python benchmarks/bench_obs3.py | tee benchmarks/last_run.txt
git add benchmarks/last_run.txt
```

## Commit conventions

[Conventional Commits](https://www.conventionalcommits.org/) with
the Angular flavor:

```
<type>(<scope>): <imperative subject ≤72 chars>

<body explaining the why, wrapped at 72 chars, optional>
```

Types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `chore`,
`build`, `ci`.

Scopes: the module name (`io`, `version`, `time`, `headers`,
`nav2`, `nav3`, `obs2`, `obs3`, `sp3`, `keplerian`, `netcdf`,
`api`, `batch`, `cli`, `tests`, `bench`, `docs`, `rtcm3`, `nmea`,
`ubx`, `sbf`, `novatel`, `binex`, `rtcm2`, `beidou`, `lambda_ar`,
`multifreq`, `rtk`, `geodesy`, `gpstime`, `gpt2w`, `native`, ...).

Rules:

- Each commit lands one cohesive change. Prefer many small commits
  over one big one. `git log --oneline` should read like a plan.
- Don't skip pre-commit hooks (`--no-verify`) or signing
  (`--no-gpg-sign`).
- When a perf change needs a rewrite, the perf commit IS the
  rewrite. No separate "refactor + perf" pair.

Examples from the repo:

```
feat(rtk): add float-ambiguity double-difference RTK solver
perf(obs3): rewrite hot path to drop O(N^2) xarray.merge per epoch
docs(api): rewrite API.md with all 43 public entries + the 4 submodules
test(parity): add cross-checks against installed georinex
```

## Pull request checklist

Before opening a PR:

- [ ] Tests pass: `uv run pytest tests/ -q`
- [ ] Lint clean: `uv run ruff check src/ tests/ examples/ benchmarks/`
- [ ] Format clean: `uv run ruff format --check src/ tests/ examples/ benchmarks/`
- [ ] New public functions have NumPy-style docstrings (Parameters / Returns / Raises blocks)
- [ ] New public functions are re-exported from `src/rinexpy/__init__.py` (`__all__`)
- [ ] New features have at least one positive and one error-path test
- [ ] If you added a new external file format, add a fixture under `tests/data/` (or synthesize one in the test module)
- [ ] If you added a new module, list it in `docs/internals/architecture.md`
- [ ] If you changed the public API, add an entry to `CHANGELOG.md` (under `## [Unreleased]`)
- [ ] Conventional-commit subject lines (`<type>(<scope>): <subject>`)

## Adding a new reader format

The shape is consistent across existing readers; cribbing from the
most recent one is the fastest path. Roughly:

1. New module at `src/rinexpy/myformat.py`.
2. Public entry: `iter_messages(stream)` for streaming feeds, or
   `load_X(fn)` returning an `xarray.Dataset` for archival formats.
3. Tests at `tests/test_myformat.py`. Synthesize fixtures inline
   if you can't find a small public sample.
4. Document in `docs/reference/top-level.md` (per-symbol reference table).
5. Add a row to the README compatibility table.
6. Add a recipe to `docs/cookbook.md` (3-5 lines).
7. Re-export the public symbols from `src/rinexpy/__init__.py`.

## Releasing (maintainers only)

rinexpy is local-only. There's no PyPI publish step. A "release"
is a tagged commit on `main` plus a built wheel under `dist/`.

1. Update `CHANGELOG.md`: move `## [Unreleased]` content into a
   new dated `## [X.Y.Z]` section.
2. Bump `__version__` in `src/rinexpy/__init__.py` and the
   `version` field in `pyproject.toml`. If the matching
   `rinexpy-native` extension also changed, bump
   `native/pyproject.toml` and
   `native/python/rinexpy_native/__init__.py` too.
3. Commit with `chore: release X.Y.Z`.
4. Tag: `git tag -s vX.Y.Z -m "vX.Y.Z"`.
5. Push: `git push origin main --tags`.
6. Build the wheel and sdist so users cloning at the tag can
   install without rebuilding:
   ```sh
   uv build --wheel --sdist
   ```
   Artifacts land under `dist/`. Attach them to the GitHub Release
   manually if you want a downloadable wheel.
7. Edit the auto-created GitHub Release to paste the changelog
   excerpt as the release notes.

## Reporting bugs

- RINEX or binary parsing bugs: attach a minimal file that
  reproduces the issue (or a 1 KB excerpt). Most bugs in this
  space come from real-world files that violate the spec in
  surprising ways.
- Positioning or RTK bugs: include the input pseudoranges,
  satellite ECEFs, and expected output. A `tests/test_*` snippet
  that fails is ideal.
- Perf regressions: include `bench_obs3.py` output before and
  after.

## Code of conduct

By participating you agree to the
[Contributor Covenant](https://www.contributor-covenant.org/version/2/1/code_of_conduct/).
See `CODE_OF_CONDUCT.md` for the full text.

## Questions

Open a [GitHub Discussion](https://github.com/ksd3/rinexpy/discussions)
for design questions. File an [Issue](https://github.com/ksd3/rinexpy/issues)
for bugs and feature requests.
