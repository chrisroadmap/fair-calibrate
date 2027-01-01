# Data notes

## CO2 carbon cycle

`input/17_co2-carbon-cycle.py` takes its priors from two files in
`data/carbon_cycle/`, copied from the fair-carbon-feedbacks repository (`ac7ff55`):

| File | Content |
| --- | --- |
| `leach2021_r_coeffs.json` | `r0` (yr), `r_u` (yr/PgC) and `r_T` (yr/K) fitted per CMIP6 model on 1% CO2 runs |
| `joos2013_irf_pd100_fits.csv` | Joos et al. (2013) PD100 pulse-response fits, models with at least 500 years |

Departures from the previous 11-model Leach et al. (2021) sample: 12 models with land
and ocean uptake fitted as here, `rA` = 0, a sampled four-box impulse response in place
of FaIR's default. The present-day iIRF100 (at 400 PgC cumulative uptake and 1.0 K, both
assumed values) is drawn jointly with `r_u` and `r_T` from the twelve models, and `r0`
follows from it.

fair-carbon-feedbacks instead sets `r0` so that alpha = 1 at that state, using the Joos
shape, which centres the present-day iIRF100 near 54 yr. The twelve model fits have a
median of 47.6 yr and use no observed CO2.

### Fit to observed CO2

Candidates drawn from these priors, with the 1750 concentration (normal, AR6 5-95% of
+/-2.9 ppm about the CMIP7 value), are run over 1750-2023 with the SSP2-4.5 harmonised
CO2 FFI and AFOLU emissions and warming (see below)
prescribed. Each is weighted by its misfit to the CMIP7 concentrations, with the record
counted as 7.7 independent years and the error variance set to the best candidate's mean
square error, as for CH4 and N2O. The prior ensemble is resampled from 2,000,000
candidates. CO2 emissions are not scaled, so errors in them, mostly land use, are absorbed
by the fitted parameters.

2023 CO2 is also a constraint in
`input/24_reweight-rmse-posterior-multiple-constraints.py`: normal, centred on
419.36 ppm (IGCC 2024) with a 5-95% range of +/-2 ppm. Earlier calibrations used the
same central value with a standard deviation of 0.4 ppm. The range is wider here
because the fit above already uses the observed record, including 2023.

The four-box parameters are written to
`output/posteriors/calibrated_constrained_carbon_boxes.csv` and must be applied
alongside `calibrated_constrained_parameters.csv`.

### Airborne fraction against CMIP6

The posterior's sinks are stronger than those of most CMIP6 Earth system models.
Cumulative airborne fraction in 1pctCO2, median (16-84%):

| | 2xCO2 (year 70) | 4xCO2 (year 140) |
| --- | --- | --- |
| Posterior, 841 members | 0.49 (0.48-0.51) | 0.56 (0.53-0.58) |
| CMIP6, 12 models | 0.55 (0.53-0.57) | 0.61 (0.59-0.66) |

Only CanESM5 is below the posterior median. The CMIP6 values are the drift-corrected
ones from the fair-carbon-feedbacks repository.

The fit to observed CO2 causes the difference. Each model's own `r0`, `r_u` and `r_T`
reproduce its airborne fraction to within about 0.015, and the prior before the history
fit gives medians of 0.56 and 0.64. The fit lowers the median present-day iIRF100 from
49 to 42 yr and `r_u` from 0.021 to 0.014 yr/PgC.

The difference is not removed by sampling a scale factor on CO2 AFOLU emissions over
1750-2023 (normal, mean 1, standard deviation 0.2 or 0.4, both assumed), which leaves the
medians near 0.49 and 0.55. A fixed factor of 0.4 gives 0.55 and 0.58, with a worse fit
to observed CO2 (best RMSE 3.0 ppm against 1.6 ppm). These tests do not cover errors in
the timing of land use emissions or in fossil emissions, and their scripts are not in
this repository.

## Warming used to calibrate the gas cycles (departure from default)

The CH4, CO2 and N2O calibrations run after the spin-up, against one annual series,
`output/priors/historical_warming.csv`, relative to the zero-forcing state. For 1750-1849
it is the prior median response to solar and volcanic forcing only, as anthropogenic
forcing depends on these calibrations. From 1850 it is the IGCC observed record
(`data/forcing/IGCC_GMST_1850-2024.csv`) plus the prior median 1850-1900 mean of the same
response. Earlier calibrations used a separate strawman series, zero in 1750, which
included SSP projections. N2O natural emissions have no temperature sensitivity, so N2O
does not use it.

## Natural forcing and spin-up (departure from default)

`input/07_natural-forcing.py` writes solar and volcanic forcing from 6754 BCE
to 2501, replacing the CMIP7 series zeroed on 1850-2019 (solar) and 1850-2021 (volcanic).

| Source | Version | Retrieved | Licence |
| --- | --- | --- | --- |
| IGCC forcing time series (github.com/ClimateIndicator/forcing-timeseries), `volcanic_sAOD_ERF_annual.csv`, `solar_tsi_erf.csv` | v6.4.2 | 2027-01-01 | MIT |

- Up to 2025: IGCC, zeroed on long-term pre-industrial means. IGCC mid-year values are
  shifted six months forward onto FaIR's timebounds. Volcanic forcing is sulfate only,
  leaving out the Hunga stratospheric water vapour (as the earlier series did).
- After 2025, volcanic: linearly to zero over 10 years. CMIP-style practice, used before,
  holds the historical mean instead.
- After 2025, solar: CMIP7 ScenarioMIP, offset by the mean difference from IGCC over the
  historical period.

`input/13_spinup-ebm.py` runs each member's energy balance model from 6754 BCE to
1750 with this forcing (volcanic with the member's scaling and efficacy), and adds one draw
of the stationary internal variability. Runs from 1750 must start from these states
(`output/posteriors/calibrated_constrained_initial_states.csv`), which needs FaIR
2.4.0 or later. Temperature in FaIR is then relative to the long-term
pre-industrial state, not to 1750. The CH4 and CO2 calibrations still prescribe observed
warming relative to 1850-1900, without an offset.

## Volcanic forcing efficacy (departure from default)

`input/12_forcing-uncertainty-ar6.py` samples the FaIR `forcing_efficacy` of
volcanic forcing from a normal distribution with mean 0.75 and standard deviation 0.15
(FaIR default 1), output as `forcing_efficacy[Volcanic]`. It is applied throughout,
including to the long-term response.

The value follows Guenther et al. (2022), J. Climate, doi:10.1175/JCLI-D-22-0306.1. Its
abstract reports low efficacy in the first decades of sustained stratospheric aerosol
forcing and an equilibrium efficacy of about 1. The figure of 0.75 has not been checked
against the paper's text.

## Sample sizes

`PRIOR_SAMPLES` is 1,000,000 and `POSTERIOR_SAMPLES` is 841. Earlier calibrations used
1,600,000 prior members. With 1,000,000 the effective sample size after reweighting is
5,807.

## Effective sample size

`input/24_reweight-rmse-posterior-multiple-constraints.py` requires the Kish
effective sample size, (sum w)^2 / sum w^2, to be at least twice the posterior size. The
earlier measure, the sum of min(w, 1), depends on the number of points used to build the
target distributions and overstated it: with 1,046 by that measure the Kish size was 311,
and drawing 841 members without replacement gave a median TCR of 1.71 K against 1.77 K
for all members weighted (target 1.80 K). The factor of two is a judgement.

## CH4 lifetime temperature dependence

The OH lifetime scales as exp(s T), where s is the fitted temperature sensitivity, in
place of the 1 + s T of FaIR's `thornhill2021` method, which reaches zero at high
warming. Both forms have the same slope at T = 0. The fit is in
`input/14_methane-lifetime-multispecies.py`, and runs use
`ch4_method="thornhill2021-exp"` (FaIR 2.4.0). With `thornhill2021` FaIR applies the
linear form, which does not match this calibration.

## N2O natural emissions do not respond to temperature

`input/15_n2o-lifetime.py` sets the temperature sensitivity of natural N2O
emissions to zero, so they are constant. The literature basis for a response to warming is
judged too weak to include it. The alternative, used in earlier test runs, sampled the
sensitivity (prior 0.128 +/- 0.064 per K). With the response on, the posterior median
under SSP5-8.5 was 429 ppb in 2100, against about 389 ppb for a best fit without it. The
lifetime still falls as the burden grows.

## Emissions scaling (departure from default emissions)

Seven gases are run with their emissions multiplied by the FaIR species config
`emissions_scaling` (FaIR default 1). The factor is part of the calibration, so give FaIR
your emissions **unscaled**: FaIR applies it, to the emissions and to
`baseline_emissions`. This needs FaIR 2.4.0 or later. Older versions
ignore the column without an error.

| Gas | Value | Where it is set |
| --- | --- | --- |
| HFC-23, CF4, C6F14, C2F6, CH2Cl2, HFC-4310mee | one constant per gas | `species_configs_properties.csv` |
| N2O | sampled per ensemble member | `emissions_scaling[N2O]` in `calibrated_constrained_parameters.csv` |

The minor-gas constants are least-squares fits of concentrations (default FaIR lifetime)
to the observed 1750-2023 record, made in `input/04_harmonize-ssps-2023.py`.
CHCl3 also fits poorly, but a constant does not fix it, so it is not scaled. The N2O
factor is fitted jointly with the lifetime, its burden feedback and the 1750
concentration in `15_n2o-lifetime.py` (prior 1.0, standard deviation 0.3, a judgement).
The fit cannot tell an underestimate of anthropogenic emissions from a missing source
that has grown over time.
