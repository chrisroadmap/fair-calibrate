#!/usr/bin/env python
# coding: utf-8

"""Diagnostic plots of GHG concentrations from harmonized emissions, against observations.

N2O and the minor GHGs are run from the calibration's species configs (N2O: its best fit),
so no climate is needed. CH4 is plotted by 14_methane-lifetime-multispecies.py, and CO2
needs the carbon cycle and climate response of the later steps. Where natural emissions
depend on temperature, observed warming is used.
"""

import os

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fair.gas_cycle import calculate_alpha

from fair_calibrate.paths import ROOT
from fair_calibrate.spinup import WARMING_FILE
from fair_calibrate.scaling import (
    MASS_ATMOSPHERE,
    MOLECULAR_WEIGHT_AIR,
    concentration_response,
)

load_dotenv()

plots = os.getenv("PLOTS", "False").lower() in ("true", "1", "t")

print("Making GHG concentration diagnostics...")

years = np.arange(1750, 2024)

species_configs = pd.read_csv(
    f"{ROOT}/data/fair_parameters/"
    "species_configs_properties_landuse_forcing_irrigation.csv",
    index_col=0,
)
# N2O: the best fit from 15_n2o-lifetime.py
best = pd.read_csv(
    f"{ROOT}/output/calibrations/N2O_lifetime.csv", index_col=0
).loc["historical_best"]
for key in ["iirf_0", "g0", "g1", "iirf_airborne"]:
    species_configs.loc["N2O", key] = best[key]
species_configs.loc["N2O", "unperturbed_lifetime0"] = best["lifetime"]
species_configs.loc["N2O", "baseline_concentration"] = best["n2o_concentration"]
scaling = pd.read_csv(
    f"{ROOT}/output/calibrations/emissions_scaling.csv", index_col=0
)["emissions_scaling"]
species_configs["emissions_scaling"] = 1.0
species_configs.loc[scaling.index, "emissions_scaling"] = scaling
species_configs.loc["N2O", "emissions_scaling"] = best["emissions_scaling"]
species_configs.loc["N2O", "natural_emissions_temperature_sensitivity"] = best[
    "temperature_sensitivity"
]

df_emissions = pd.read_csv(f"{ROOT}/output/emissions/ssps_harmonized_1750-2499.csv")
df_emissions = df_emissions.loc[df_emissions["scenario"] == "ssp245"].set_index(
    "variable"
)
df_obs = pd.read_csv(
    f"{ROOT}/data/concentrations/ghg_concentrations_1750-2023_cmip7.csv"
).set_index("variable")
warming = pd.read_csv(f"{ROOT}/output/priors/{WARMING_FILE}", index_col="year")
warming = warming.loc[years, "warming"].to_numpy(float)


def concentration_from_emissions(specie):
    """Concentration at the end of each year, from the species' default configs."""
    config = species_configs.loc[specie]
    emissions = config["emissions_scaling"] * df_emissions.loc[
        specie, str(years[0]) : str(years[-1])
    ].to_numpy(float)
    lifetime = config["unperturbed_lifetime0"]
    baseline = config["baseline_concentration"]
    if specie != "N2O":
        return baseline + concentration_response(
            emissions - emissions[0], lifetime, config["molecular_weight"]
        )

    # N2O is budgeted from zero: natural emissions hold 1750 steady, and the lifetime
    # depends on the change in burden since then
    per_concentration = (
        MASS_ATMOSPHERE / 1e18 * config["molecular_weight"] / MOLECULAR_WEIGHT_AIR
    )
    burden_1750 = baseline * per_concentration
    natural = burden_1750 / lifetime - emissions[0]
    sensitivity = np.nan_to_num(config["natural_emissions_temperature_sensitivity"])
    # as in FaIR, natural emissions cannot fall below zero
    total = emissions + natural * np.fmax(1 + sensitivity * warming, 0)

    burden = burden_1750
    out = np.zeros(len(years))
    for i in range(len(years)):
        alpha = calculate_alpha(
            np.array([burden - burden_1750]),
            np.array([0.0]),
            np.array([config["g0"]]),
            np.array([config["g1"]]),
            np.array([config["iirf_0"]]),
            np.array([config["iirf_airborne"]]),
            np.array([0.0]),
            np.array([0.0]),
            0.0,
            97.0,
        )[0]
        effective = alpha * lifetime
        decay = np.exp(-1 / effective)
        burden = total[i] * effective * (1 - decay) + burden * decay
        out[i] = burden / per_concentration
    return out


species = [
    specie
    for specie in df_obs.index
    if specie not in ["CO2", "CH4"] and specie in df_emissions.index
]
model = {specie: concentration_from_emissions(specie) for specie in species}
obs = {
    specie: df_obs.loc[specie, str(years[0]) : str(years[-1])].to_numpy(float)
    for specie in species
}
units = {specie: df_obs.loc[specie, "unit"] for specie in species}

error = model["N2O"] - obs["N2O"]
print(
    f"N2O: RMSE {np.sqrt(np.mean(error**2)):.1f} ppb; 2023 model "
    f"{model['N2O'][-1]:.1f}, observed {obs['N2O'][-1]:.1f} ppb"
)

if plots:
    os.makedirs(f"{ROOT}/plots", exist_ok=True)
    pl.style.use(f"{ROOT}/defaults.mplstyle")

    # N2O: concentration and model minus observations
    fig, ax = pl.subplots(1, 2, figsize=(18 / 2.54, 7 / 2.54))
    ax[0].plot(years, obs["N2O"], color="k", lw=1, label="Observations")
    ax[0].plot(years, model["N2O"], color="#df0000", lw=1, label="From emissions")
    ax[0].set_ylabel("ppb")
    ax[0].set_title("(a) N$_2$O concentration")
    ax[0].legend(frameon=False)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].plot(years, error, color="#df0000", lw=1)
    ax[1].set_ylabel("ppb")
    ax[1].set_title("(b) From emissions minus observations")
    for axis in ax:
        axis.set_xlim(1750, 2025)
    fig.tight_layout()
    pl.savefig(f"{ROOT}/plots/n2o_concentration_diagnostic.png", dpi=300)
    pl.savefig(f"{ROOT}/plots/n2o_concentration_diagnostic.pdf")
    pl.close()

    # every gas
    ncols = 6
    nrows = int(np.ceil(len(species) / ncols))
    fig, ax = pl.subplots(
        nrows, ncols, figsize=(30 / 2.54, nrows * 4 / 2.54), sharex=True
    )
    for axis, specie in zip(ax.flat, species):
        axis.plot(years, obs[specie], color="k", lw=1, label="Observations")
        axis.plot(
            years, model[specie], color="#df0000", lw=1, label="From emissions"
        )
        axis.set_title(f"{specie} ({units[specie]})")
        axis.set_xlim(1750, 2025)
    for axis in ax.flat[len(species) :]:
        axis.axis("off")
    handles, labels = ax.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", frameon=False)
    fig.tight_layout()
    pl.savefig(f"{ROOT}/plots/ghg_concentration_diagnostics.png", dpi=300)
    pl.savefig(f"{ROOT}/plots/ghg_concentration_diagnostics.pdf")
    pl.close()
