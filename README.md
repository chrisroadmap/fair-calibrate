# fair-calibrate

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.7112539.svg)](https://doi.org/10.5281/zenodo.7112539)

Multiple strategies to calibrate the FaIR model.

## installation

### requirements
- [`pixi`](https://pixi.sh) (installs Python, R, cmake and all packages in one locked environment; no separate `conda`, `python` or `R` install is needed)
- optional, only for the R reference implementation: a C/C++ compiler for building the `FKF` and `EBM` R packages (Xcode command line tools on macOS, `gcc` on Linux)

### set up the environment

Install `pixi` (see https://pixi.sh), then from the top directory of this repository run

```
pixi install
```

This creates the environment from `pixi.toml` and `pixi.lock`: `python` 3.15, the Python packages (including `fair`, `nlopt` and this repository, editable), and `R>=4.4` with `cmake`.

The Cummins calibration (`input/02_calibrate_cummins.py`, two or three layers) is pure Python and does not need R. R is kept for the reference implementation in `alternatives/cummins/` and for regenerating the R test values in `tests/`. To use it, install the two R packages that conda-forge does not provide, `FKF` from CRAN and Donald Cummins' [`EBM`](https://github.com/donaldcummins/EBM) v1.1.0 from GitHub, once per environment:

```
pixi run install-ebm
```

To work interactively, either prefix commands with `pixi run` (e.g. `pixi run python script.py`) or open a shell inside the environment with `pixi shell`.

Supported platforms are `osx-arm64` and `linux-64`. For another platform, add it to `platforms` in `pixi.toml`.

### if you need to add a new package or update the calibration version
Add the package with `pixi add <package>` (from conda-forge) or `pixi add --pypi <package>` (from PyPI). This updates `pixi.toml` and `pixi.lock`; commit both. Update the pinned `fair` version by editing the `fair` entry under `[pypi-dependencies]` in `pixi.toml`, then run `pixi install`.

Since the calibration label information is part of the package, the editable install picks up edits to `src/fair_calibrate/parameters.py` and `setup.py` automatically. If you change `setup.py` metadata such as the version, run `pixi reinstall` to refresh it.

## How to run

### Create an `.env` file in the top directory

The `.env` file contains machine-specific environment variables that should be changed in order to produce the calibration. These are FaIR version, calibration version, constraints context and number of samples.

```
# example .env
BATCH_SIZE=500               # how many scenarios to run in parallel
WORKERS=40                   # how many cores to use for parallel runs
FRONT_SERIAL=0               # for debugging, how many serial runs to do first
FRONT_PARALLEL=0             # after serial runs, how many parallel runs to test

PLOTS=True                   # Produce plots?
PROGRESS=False               # show progress bar? (good for interactive, bad
                             # on HPC batch jobs)
DATADIR=/path/to/datadir     # A local location to download large external
                             # datafiles (a cache directory)

GAMMA_MAX=10                 # optional: upper bound on gamma, the stochastic
                             # forcing autocorrelation rate (1/yr), in the
                             # three-layer fit. Default 10; "none" removes it.
DEEP_MIN_RATIO=1             # optional: lower bound on the deepest layer's heat
                             # capacity over the one above (C3/C2 for three
                             # layers, C2/C1 for two). Default 1; "none" removes it.
EXCLUDE_SUSPECT=False        # optional: leave out of the climate-response sample
                             # the fits that 02_calibrate_cummins.py marked suspect
```

`WORKERS` also sets how many model/run fits `02_calibrate_cummins.py` runs in parallel. The fit is a long loop over small matrices, so it is pinned to one BLAS thread per worker.

Then, if necessary, edit the file in `src/fair_calibrate/parameters.py` and `setup.py` to point to the correct label.

`parameters.py` also sets `N_LAYERS`, the number of ocean layers (2 or 3) in the energy balance model. Every step follows it: the Cummins fit, the impulse-response conversion, the climate-response sampling and the FaIR runs that use it. It lives there, not in `.env`, so that the layer count is committed with the calibration instead of depending on a machine-local file.

The output will be produced in `output/`. No posterior data will be committed to Git owing to size, but the intention is that the full output data will be on Zenodo.

### To run the workflow
1. Create the `.env` file - see above
2. Set up the environment for python and R (see above)
3. Check the recipe inside the `run` bash script
4. `pixi run run`, which records the git commit it starts from in `output/run_commit.txt`

During diagnosis and debugging, scripts can be run individually, but must be run from `input/`. If you do this, run them inside the environment (with `pixi run` or `pixi shell`, which works from any subdirectory of the repository).

All the pipeline scripts are in `input/`. Under the existing pattern (which you are free to change in the `run` recipe) the workflow runs every script prefixed with a two digit number and an underscore, in numerical order. There is no split into calibration, sampling and constraining stages, because later calibrations (the gas cycles) depend on earlier sampling (the spin-up).

### To produce a new calibration
1. Create your workflow scripts inside `input/` (copy an existing script to get started)
2. Set up the environment for python and R (see above)
3. Update your `.env` file
4. Check the recipe inside the `run` bash script
5. `pixi run run`
6. Check output. Ensure the performance metrics are documented and diagnostic plots look sensible.
7. If releasing a new calibration: update the relevant sections of the [Wiki](https://github.com/chrisroadmap/fair-calibrate/wiki)
8. Set `CALIBRATION_LABEL` in `src/fair_calibrate/parameters.py` and commit
9. `./create_zenodo_zip`, which builds `zenodo/` (the files needed to run the calibration in FaIR, and `manifest.txt`) and names the calibration `<label> <hash>` (the hash is the first 8 characters of the SHA-256 of `calibrated_constrained_parameters.csv`)
10. Upload to Zenodo (see below)

### Uploading to Zenodo

New calibrations are new versions of the [fair-calibrate record](https://doi.org/10.5281/zenodo.7112539).

1. Log in to Zenodo with the account that owns the record (you should see "New version" on the record page), and [create a token](https://zenodo.org/account/settings/applications/tokens/new/) with the `deposit:write` and `deposit:actions` scopes. Zenodo shows it only once.
2. Save it in `~/.zenodo` (the token and nothing else), make it readable only by you with `chmod 600 ~/.zenodo`, and set it in your shell: `export ZENODO_TOKEN="$(<~/.zenodo)"`. Never commit it or put it in `.env`.
3. `./create_zenodo_zip`
4. `pixi run python upload_zenodo --dry-run` lists the calibration name and the files.
5. `pixi run python upload_zenodo` puts them in a draft new version, replacing the previous version's files in the draft only. It does not publish.
6. Check the files and version name in the draft on Zenodo, then press Publish.

The script starts from the ID of the latest version, which it looks up from the record's all-versions ID (7112539); the draft stays under the same record.

If it fails:
- **403**: the token is from an account that does not own the record, or lacks a scope.
- **401**: the token is mistyped, revoked or from `sandbox.zenodo.org`.
- **429**: rate limit; wait a minute and retry.

## Emissions scaling: give FaIR unscaled emissions

The calibration multiplies the emissions of N2O, HFC-23, CF4, C6F14, C2F6, CH2Cl2 and
HFC-4310mee by the FaIR species config `emissions_scaling`, set in the calibration files.
Do not scale your emissions yourself. This needs FaIR 2.4.0 or later;
older versions ignore the column without an error. Details are in
[data/README.md](data/README.md#emissions-scaling-departure-from-default-emissions).

## Notes
1. The Cummins energy balance model calibration (two or three layers) is now fitted in Python (`src/fair_calibrate/cummins_ebm.py`), using NLopt's BOBYQA, the same library that R's `nloptr` wraps. Earlier versions used Donald Cummins' R package, and gave different results between a pre-compiled R binary on Mac and a source build on CentOS7 (both R-4.1.1) and again on the Arc4 HPC. The Python port reproduces the R fit to about 1e-6 for most runs (`pixi run test` checks it against stored R values), with two deliberate differences:
   - For about a fifth of the CMIP6 runs the exact likelihood keeps improving as `gamma` grows without limit (the white-noise limit, which annual data cannot distinguish from a large finite `gamma`). R's fits for these runs stop at `gamma` of 24 to 30, apparently because its matrix exponential loses accuracy there (the likelihood also gets worse for R's fits than for the unbounded optimum), not because the data say so. The Python fit bounds `gamma` at `GAMMA_MAX` (default 10), and the `gamma_at_bound` column of the output marks the runs that end on it.
   - The deepest layer is constrained to be at least as large as the one above it (`DEEP_MIN_RATIO`, so `C3 >= C2` for three layers). Without it, three-layer fits could collapse `C3` to almost nothing while the deep-ocean efficacy `epsilon` ran to 100 or more. The `deep_at_bound` column marks fits that sit on the constraint, meaning the data would prefer a deepest layer smaller than the one above.
   - Every run is fitted from two starting points. The better result is kept, and the `start_gap` column records how far apart the two fits were; a large gap, or only one start converging, flags a fit to check.
   - The `degenerate` column marks fits with fewer distinct layers than the model: an exchange coefficient above 20 W m-2 K-1 (`EXCHANGE_MAX`), or `C3/C2` on its bound. Once two layers have merged, the likelihood hardly limits their exchange coefficient from above, so its fitted value is not a usable estimate. `08_climate-response-sampling-ebm.py` always drops these fits, because the kernel density would spread one large value over the whole sample. For CMIP6 they are GFDL-CM4, NorESM2-LM, NorESM2-MM and two non-preferred FGOALS-f3-L runs.
   - The `suspect` and `suspect_reasons` columns mark fits to look at before using them: `epsilon` outside 0.5 to 2.5, `C3/C2` on its bound, the two starts disagreeing, or only one start converging. `epsilon` is flagged, not bounded.
3. `N_LAYERS` in `parameters.py` (currently 3) sets the number of ocean layers for the whole pipeline. File names carry the layer count (`4xCO2_cummins_ebm3_cmip6.csv`, `climate_response_ebm3.csv`), and the scripts that build FaIR runs pass `n_layers` to `FAIR`. The helpers are in `src/fair_calibrate/layers.py`. The scripts that used to say `ebm3` are now `08_climate-response-sampling-ebm.py`, `03_convert-ebm-to-impulse-response.py` and `20_run-fair-ssp-prior-ensemble-ebm-intvar.py`, and they follow `N_LAYERS`. The climate-response sampler draws `DRAW_FACTOR` times the sample size (4 for two layers, 10 for three) and keeps the first `PRIOR_SAMPLES` draws that survive its checks. About 65% survive with the current three-layer calibration (75% once `EXCLUDE_SUSPECT=True` drops the other suspect fits), against about 92% with two layers. The covariance check stops as soon as enough draws have passed, so the larger factor adds little run time.
2. Related to above, scipy's multivariate normal and sparse matrix algebra routines seem fragile, and change between scipy versions (1.8, 1.9, 1.10). If anyone trying to reproduce this runs into "positive semidefinite" errors, raise an issue.

## Documentation
More details on each calibration version are in the [Wiki](https://github.com/chrisroadmap/fair-calibrate/wiki).

It is critical that each calibration version and calibration set is well documented, as they may be used by others: often, differences in the responses in climate emulators are more a function of calibration than of model structural differences (I don't have a single good reference to prove this yet, but trust me). New calibrations will not be accepted without a Wiki entry.
