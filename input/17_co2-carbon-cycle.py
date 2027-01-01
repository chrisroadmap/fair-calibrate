#!/usr/bin/env python
# coding: utf-8

"""Sample the CO2 carbon cycle and 1750 concentration, fitted to observed CO2.

The priors are the CMIP6 feedback fits and Joos et al. (2013) pulse responses of
fair_calibrate.carbon_cycle, and the AR6 uncertainty on the 1750 concentration. Each
candidate drawn from the priors is run with the historical warming prescribed and weighted
by its misfit to the observed concentrations, as for CH4
(14_methane-lifetime-multispecies.py) and N2O (15_n2o-lifetime.py). The ensemble is
resampled from the weighted candidates, which keeps the non-Gaussian priors as they are.
"""

import json
import os

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd
import scipy.stats
from dotenv import load_dotenv
from fair.earth_params import mass_atmosphere, molecular_weight_air
from fair.structure.units import compound_convert

from fair_calibrate.carbon_cycle import (
    co2_concentration,
    present_day_iirf,
    sample_carbon_cycle,
)
from fair_calibrate.parameters import PRIOR_SAMPLES
from fair_calibrate.paths import ROOT
from fair_calibrate.species import SPECIES_CONFIGS_FILE
from fair_calibrate.spinup import WARMING_FILE

load_dotenv()

plots = os.getenv("PLOTS", "False").lower() in ("true", "1", "t")

print("Calibrating the CO2 carbon cycle...")

# candidates drawn from the priors, from which the ensemble is resampled
CANDIDATES = 2_000_000
CHUNK = 100_000
# as for CH4 and N2O: the misfit is strongly autocorrelated, so the record counts as far
# fewer independent observations (the record length over a 36-year decorrelation time)
N_EFF = 7.7

years = np.arange(1750, 2024)

df_emissions = pd.read_csv(f"{ROOT}/output/emissions/ssps_harmonized_1750-2499.csv")
emissions = (
    df_emissions.loc[
        df_emissions["variable"].isin(["CO2 FFI", "CO2 AFOLU"])
        & (df_emissions["scenario"] == "ssp245"),
        "1750":"2023",
    ]
    .sum()
    .values
)
df_conc = pd.read_csv(
    f"{ROOT}/data/concentrations/ghg_concentrations_1750-2023_cmip7.csv",
    index_col="variable",
)
obs = df_conc.loc["CO2", "1750":"2023"].values.astype(float)
# warming, as used for CH4
temperature = (
    pd.read_csv(f"{ROOT}/output/priors/{WARMING_FILE}", index_col="year")
    .loc[1750:2023, "warming"]
    .values
)

# FaIR's ppm per GtCO2
species_configs = pd.read_csv(SPECIES_CONFIGS_FILE, index_col="name")
per_emission = 1 / (
    mass_atmosphere
    / 1e18
    * species_configs.loc["CO2", "molecular_weight"]
    / molecular_weight_air
)

# priors
with open(f"{ROOT}/data/carbon_cycle/leach2021_r_coeffs.json") as file:
    per_model = json.load(file)["per_model"]
fits = pd.read_csv(f"{ROOT}/data/carbon_cycle/joos2013_irf_pd100_fits.csv")
# compound_convert["CO2"]["C"] is GtC per GtCO2
candidates = sample_carbon_cycle(
    per_model, fits, CANDIDATES, 1 / compound_convert["CO2"]["C"]
)
# AR6 5-95% uncertainty, centred on the 1750 value of the CMIP7 record
co2_1750_sd = 2.9 / scipy.stats.norm.ppf(0.95)
candidates["co2_concentration"] = scipy.stats.norm.rvs(
    size=CANDIDATES, loc=obs[0], scale=co2_1750_sd, random_state=1067061
)


def model_conc(members):
    return co2_concentration(members, emissions, temperature, per_emission)


mse = np.concatenate(
    [
        np.mean((model_conc(candidates.iloc[i : i + CHUNK]) - obs) ** 2, axis=1)
        for i in range(0, CANDIDATES, CHUNK)
    ]
)
best = int(np.nanargmin(mse))
sigma2 = mse[best]
print(f"Best fit RMSE: {np.sqrt(sigma2):.1f} ppm")

# the priors are already in the candidates, so the weight is the likelihood alone
weights = np.nan_to_num(np.exp(-0.5 * N_EFF * (mse - sigma2) / sigma2))
weights = weights / weights.sum()
kish = 1 / np.sum(weights**2)
print(f"Effective number of candidates (Kish): {kish:.0f}")

rng = np.random.default_rng(8021)
chosen = rng.choice(CANDIDATES, size=PRIOR_SAMPLES, p=weights)
posterior = candidates.iloc[chosen].reset_index(drop=True)
print(f"{len(np.unique(chosen))} distinct members in {PRIOR_SAMPLES}")


def present_iirf(members):
    """iIRF100 at the reference present-day state (rU back to per PgC)."""
    r_u = members["rU"] / compound_convert["CO2"]["C"]
    return present_day_iirf(members["r0"], r_u, members["rT"])


summaries = {
    "r0 (yr)": lambda m: m["r0"],
    "rU (yr / GtCO2)": lambda m: m["rU"],
    "rT (yr / K)": lambda m: m["rT"],
    "1750 CO2 (ppm)": lambda m: m["co2_concentration"],
    "present-day iIRF100 (yr)": present_iirf,
    "permanent fraction": lambda m: m["partition_fraction0"],
}
for name, func in summaries.items():
    low, median, high = np.percentile(func(posterior), [5, 50, 95])
    print(f"  {name}: {median:.4g} [{low:.4g}, {high:.4g}]")

os.makedirs(f"{ROOT}/output/calibrations/", exist_ok=True)
os.makedirs(f"{ROOT}/output/priors/", exist_ok=True)
candidates.iloc[[best]].rename(index={best: "historical_best"}).to_csv(
    f"{ROOT}/output/calibrations/carbon_cycle.csv"
)
posterior.to_csv(f"{ROOT}/output/priors/carbon_cycle.csv", index=False)

conc = model_conc(posterior.iloc[rng.integers(PRIOR_SAMPLES, size=5000)])
low5, low16, median, high84, high95 = np.percentile(conc, [5, 16, 50, 84, 95], 0)
print(
    f"CO2 in 2023: {median[-1]:.1f} [{low5[-1]:.1f}, {high95[-1]:.1f}] ppm, "
    f"observed {obs[-1]:.1f}"
)

if plots:
    os.makedirs(f"{ROOT}/plots", exist_ok=True)
    pl.style.use(f"{ROOT}/defaults.mplstyle")
    fig, ax = pl.subplots(3, 3, figsize=(18 / 2.54, 16 / 2.54))
    for axis, reference, title in [
        (ax[0, 0], 0, "CO$_2$ concentration (ppm)"),
        (ax[0, 1], obs, "Difference from observations (ppm)"),
    ]:
        axis.fill_between(
            years, low5 - reference, high95 - reference, color="#003466", alpha=0.2, lw=0
        )
        axis.fill_between(
            years,
            low16 - reference,
            high84 - reference,
            color="#003466",
            alpha=0.4,
            lw=0,
        )
        axis.plot(years, median - reference, color="#003466", lw=1, label="Sampled")
        axis.plot(years, obs - reference, color="k", lw=1, label="Observations")
        axis.set_title(title)
        axis.set_xlim(1750, 2025)
    ax[0, 0].legend(frameon=False)
    prior = candidates.iloc[:200_000]
    for axis, (title, func) in zip(ax.flat[2:], summaries.items()):
        bins = np.linspace(*np.percentile(func(prior), [0.5, 99.5]), 60)
        axis.hist(func(prior), bins=bins, density=True, color="0.7", label="Prior")
        axis.hist(
            func(posterior),
            bins=bins,
            density=True,
            histtype="step",
            color="#003466",
            label="Posterior",
        )
        axis.set_title(title)
        axis.set_yticks([])
    ax[0, 2].legend(frameon=False)
    ax[2, 2].axis("off")
    fig.tight_layout()
    pl.savefig(f"{ROOT}/plots/co2_prior_samples.png", dpi=300)
    pl.savefig(f"{ROOT}/plots/co2_prior_samples.pdf")
    pl.close()
