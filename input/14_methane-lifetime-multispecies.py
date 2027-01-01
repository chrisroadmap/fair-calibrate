#!/usr/bin/env python
# coding: utf-8

"""Calibrate methane lifetime from precursors and climate."""

# # What affects methane chemical lifetime?
#
# - methane
# - VOCs
# - NOx
# - Ozone
# - halocarbons (specifically ODSs)
# - N2O
# - climate
#
# Ozone itself is a function of other precursors: we do not include ozone as a direct
# influence on methane lifetime, and restrict ourselves to directly emitted
# anthropogenic species.
#
# Gill Thornhill published two papers on methane lifetime: one on the chemical
# adjustments to lifetime, and one on the climate adjustments. Both effects will be
# included. We will
#
# 1. take AerChemMIP multi-model means from Gill's papers
# 2. run the lifetime relationship to individual AerChemMIP models in Gill's papers
# 3. find a least squares fit with reasonable sensitivies across the historical

import os

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd
import pooch
import scipy.optimize
import scipy.stats
import xarray as xr
from dotenv import load_dotenv
from fair_calibrate.parameters import PRIOR_SAMPLES
from fair_calibrate.paths import ROOT
from fair_calibrate.spinup import WARMING_FILE

load_dotenv()

print("Calibrating methane lifetime...")

plots = os.getenv("PLOTS", "False").lower() in ("true", "1", "t")
progress = os.getenv("PROGRESS", "False").lower() in ("true", "1", "t")
datadir = os.getenv("DATADIR")

rcmip_file = pooch.retrieve(
    url="https://zenodo.org/records/4589756/files/"
    "rcmip-concentrations-annual-means-v5-1-0.csv",
    known_hash="md5:0d82c3c3cdd4dd632b2bb9449a5c315f",
    path=datadir,
    progressbar=progress,
)
rcmip_df = pd.read_csv(rcmip_file)

pl.style.use(f"{ROOT}/defaults.mplstyle")

# Temperature data, 1750-2023: modelled before 1850, IGCC observations after
# (written by 13_spinup-ebm.py)
gmst = (
    pd.read_csv(f"{ROOT}/output/priors/{WARMING_FILE}", index_col="year")
    .loc[1750:2023, "warming"]
    .values
)

# Get emissions and concentrations: from RCMIP for model tuning stage
rcmip_emissions_file = pooch.retrieve(
    url="https://zenodo.org/records/4589756/files/"
    "rcmip-emissions-annual-means-v5-1-0.csv",
    known_hash="md5:4044106f55ca65b094670e7577eaf9b3",
    path=datadir,
    progressbar=progress,
)

rcmip_concentration_file = pooch.retrieve(
    url=(
        "https://zenodo.org/records/4589756/files/"
        "rcmip-concentrations-annual-means-v5-1-0.csv"
    ),
    known_hash="md5:0d82c3c3cdd4dd632b2bb9449a5c315f",
    path=datadir,
    progressbar=progress,
)

df_emis = pd.read_csv(rcmip_emissions_file)
df_conc = pd.read_csv(rcmip_concentration_file)
input = {}
hc_input = {}

conc_species = ["CH4", "N2O"]
hc_species = [
    "CFC-11",
    "CFC-12",
    "CFC-113",
    "CFC-114",
    "CFC-115",
    "HCFC-22",
    "HCFC-141b",
    "HCFC-142b",
    "CCl4",
    "CHCl3",
    "CH2Cl2",
    "CH3Cl",
    "CH3CCl3",
    "CH3Br",
    "Halon-1211",
    "Halon-1301",
    "Halon-2402",
]

for species in conc_species:
    input[species] = (
        df_conc.loc[
            (df_conc["Scenario"] == "ssp370")
            & (df_conc["Variable"].str.endswith(species))
            & (df_conc["Region"] == "World"),
            "1750":"2023",
        ]
        .interpolate(axis=1)
        .values.squeeze()
    )

for species in hc_species:
    species_rcmip_name = species.replace("-", "")
    hc_input[species] = (
        df_conc.loc[
            (df_conc["Scenario"] == "ssp370")
            & (df_conc["Variable"].str.endswith(species_rcmip_name))
            & (df_conc["Region"] == "World"),
            "1750":"2023",
        ]
        .interpolate(axis=1)
        .values.squeeze()
    )

emis_species_units_ok = ["CO", "VOC", "NOx"]
for species in emis_species_units_ok:
    input[species] = (
        df_emis.loc[
            (df_emis["Scenario"] == "ssp370")
            & (df_emis["Variable"].str.endswith(species))
            & (df_emis["Region"] == "World"),
            "1750":"2023",
        ]
        .interpolate(axis=1)
        .values.squeeze()
    )

# NOx emissions: scale up biomass burning
gfed_sectors = [
    "Emissions|NOx|MAGICC AFOLU|Agricultural Waste Burning",
    "Emissions|NOx|MAGICC AFOLU|Forest Burning",
    "Emissions|NOx|MAGICC AFOLU|Grassland Burning",
    "Emissions|NOx|MAGICC AFOLU|Peat Burning",
]
input["NOx"] = (
    df_emis.loc[
        (df_emis["Scenario"] == "ssp370")
        & (df_emis["Region"] == "World")
        & (df_emis["Variable"].isin(gfed_sectors)),
        "1750":"2023",
    ]
    .interpolate(axis=1)
    .values.squeeze()
    .sum(axis=0)
    * 46.006
    / 30.006
    + df_emis.loc[
        (df_emis["Scenario"] == "ssp370")
        & (df_emis["Region"] == "World")
        & (df_emis["Variable"] == "Emissions|NOx|MAGICC AFOLU|Agriculture"),
        "1750":"2023",
    ]
    .interpolate(axis=1)
    .values.squeeze()
    + df_emis.loc[
        (df_emis["Scenario"] == "ssp370")
        & (df_emis["Region"] == "World")
        & (df_emis["Variable"] == "Emissions|NOx|MAGICC Fossil and Industrial"),
        "1750":"2023",
    ]
    .interpolate(axis=1)
    .values.squeeze()
)
input["temp"] = gmst


def calculate_eesc(
    concentration,
    fractional_release,
    fractional_release_cfc11,
    cl_atoms,
    br_atoms,
    br_cl_ratio=45,
):
    # EESC is in terms of CFC11-eq
    eesc_out = (
        cl_atoms * (concentration) * fractional_release / fractional_release_cfc11
        + br_cl_ratio
        * br_atoms
        * (concentration)
        * fractional_release
        / fractional_release_cfc11
    ) * fractional_release_cfc11
    return eesc_out


fractional_release = {
    "CFC-11": 0.47,
    "CFC-12": 0.23,
    "CFC-113": 0.29,
    "CFC-114": 0.12,
    "CFC-115": 0.04,
    "HCFC-22": 0.13,
    "HCFC-141b": 0.34,
    "HCFC-142b": 0.17,
    "CCl4": 0.56,
    "CHCl3": 0,
    "CH2Cl2": 0,
    "CH3Cl": 0.44,
    "CH3CCl3": 0.67,
    "CH3Br": 0.6,
    "Halon-1211": 0.62,
    "Halon-1301": 0.28,
    "Halon-2402": 0.65,
}

cl_atoms = {
    "CFC-11": 3,
    "CFC-12": 2,
    "CFC-113": 3,
    "CFC-114": 2,
    "CFC-115": 1,
    "HCFC-22": 1,
    "HCFC-141b": 2,
    "HCFC-142b": 1,
    "CCl4": 4,
    "CHCl3": 3,
    "CH2Cl2": 2,
    "CH3Cl": 1,
    "CH3CCl3": 3,
    "CH3Br": 0,
    "Halon-1211": 1,
    "Halon-1301": 0,
    "Halon-2402": 0,
}

br_atoms = {
    "CFC-11": 0,
    "CFC-12": 0,
    "CFC-113": 0,
    "CFC-114": 0,
    "CFC-115": 0,
    "HCFC-22": 0,
    "HCFC-141b": 0,
    "HCFC-142b": 0,
    "CCl4": 0,
    "CHCl3": 0,
    "CH2Cl2": 0,
    "CH3Cl": 0,
    "CH3CCl3": 0,
    "CH3Br": 1,
    "Halon-1211": 1,
    "Halon-1301": 1,
    "Halon-2402": 2,
}

hc_eesc = {}
total_eesc = 0

for species in hc_species:
    print(species, hc_input[species])
    hc_eesc[species] = calculate_eesc(
        hc_input[species],
        fractional_release[species],
        fractional_release["CFC-11"],
        cl_atoms[species],
        br_atoms[species],
    )
    total_eesc = total_eesc + hc_eesc[species]

total_eesc_1850 = total_eesc[100]

input["HC"] = total_eesc

# Use 1850 and 2014 emissions or concentrations corresponding to methane lifetime
# changes in Thornhill et al. 2021.
#
# Could we also take into account the fact that there are multiple loss pathways for
# CH4:
# - tropospheric OH loss is 560 Tg/yr
# - chlorine oxidation, 11 Tg/yr, assumed not included in AerChemMIP models
# - stratospheric loss is 31 Tg/yr, assumed not included in AerChemMIP models
# - soil uptake, 30 Tg/yr, not included in AerChemMIP models
#
# Saunois (2020): 90% of sink is OH chemistry in troposphere and is 553 [476–677] Tg
# CH4 yr−1, which is close to the IPCC number of 560, (chapter 5)
#
# Chapter 6 only give time constants for soil uptake and the combined chemistry loss
# (trop OH + chlorine + stratosphere).


def alpha_scaling_exp(
    input,
    baseline,
    normalisation,
    beta,
):
    # exponential in temperature, as FaIR evaluates it
    log_lifetime_scaling = (
        (input["temp"] - baseline["temp"]) / normalisation["temp"] * beta["temp"]
    )
    for species in ["CH4", "N2O", "VOC", "CO", "HC", "NOx"]:
        log_lifetime_scaling = log_lifetime_scaling + (
            np.log(
                1
                + (input[species] - baseline[species])
                / normalisation[species]
                * beta[species]
            )
        )
    return np.exp(log_lifetime_scaling)


# normalisation = ppb / ppt / Mt yr-1 increase from 1850 to 2014
normalisation = {}
for species in ["CH4", "N2O", "VOC", "CO", "NOx", "HC"]:
    normalisation[species] = input[species][264] - input[species][100]
    print(species, normalisation[species])
normalisation["temp"] = 1

# baselines are 1850! so "base" lifetime out is for 1750!
baseline = {}
for species in ["CH4", "N2O", "VOC", "CO", "NOx", "HC"]:
    baseline[species] = input[species][100]
baseline["temp"] = 0

# Steps 1 and 2

# Get and tune to AerChemMIP models
# MRI and GISS both give pretty good historical emulations
parameters = {}

parameters["AerChemMIP_mean"] = {
    "base": 10.0,
    "CH4": +0.22,
    "NOx": -0.33,
    "VOC": +0.19,
    "HC": -0.037,
    "N2O": -0.02,
    "temp": -0.006,
}

parameters["UKESM"] = {
    "base": 8,
    "CH4": +0.22,
    "NOx": -0.25,
    "VOC": +0.11,
    "HC": -0.049,
    "N2O": -0.012,
    "temp": -0.0408,
}

# we'll exclude BCC and CESM as they don't have VOC expt and that's important.
# We can live with a missing N2O from GFDL and a missing temperature feedback from MRI.

parameters["GFDL"] = {
    "base": 9.6,
    "CH4": +0.21,
    "NOx": -0.33,
    "VOC": +0.15,
    "HC": -0.075,
    "N2O": 0,  # missing
    "temp": -0.0205,
}

parameters["GISS"] = {
    "base": 13.4,
    "CH4": +0.18,
    "NOx": -0.46,
    "VOC": +0.27,
    "HC": -0.006,
    "N2O": -0.039,
    "temp": -0.0333,
}

parameters["MRI"] = {
    "base": 10.1,
    "CH4": +0.22,
    "NOx": -0.26,
    "VOC": +0.21,
    "HC": -0.024,
    "N2O": -0.013,
    "temp": 0,  # missing
}

lifetime_scaling = {}
models = ["UKESM", "GFDL", "GISS", "MRI"]

# the AerChemMIP emulations carry the whole CO + NMVOC response on the VOC term
for model in ["AerChemMIP_mean"] + models:
    parameters[model]["CO"] = 0


for model in models:
    print(parameters[model])
    lifetime_scaling[model] = alpha_scaling_exp(
        input,
        baseline,
        normalisation,
        parameters[model],
    )


# put this into a simple one box model
def one_box(
    emissions,
    gas_boxes_old,
    airborne_emissions_old,
    burden_per_emission,
    lifetime,
    alpha_lifetime,
    partition_fraction,
    pre_industrial_concentration,
    timestep=1,
    natural_emissions_adjustment=0,
):
    effective_lifetime = alpha_lifetime * lifetime
    decay_rate = timestep / (effective_lifetime)
    decay_factor = np.exp(-decay_rate)
    gas_boxes_new = (
        partition_fraction
        * (emissions - natural_emissions_adjustment)
        * 1
        / decay_rate
        * (1 - decay_factor)
        * timestep
        + gas_boxes_old * decay_factor
    )
    airborne_emissions_new = gas_boxes_new
    concentration_out = (
        pre_industrial_concentration + burden_per_emission * airborne_emissions_new
    )
    return concentration_out, gas_boxes_new, airborne_emissions_new


emis_ch4 = (
    df_emis.loc[
        (df_emis["Scenario"] == "ssp370")
        & (df_emis["Variable"].str.endswith("CH4"))
        & (df_emis["Region"] == "World"),
        "1750":"2023",
    ]
    .interpolate(axis=1)
    .values.squeeze()
)

burden_per_emission = 1 / (5.1352e18 / 1e18 * 16.043 / 28.97)
partition_fraction = 1
pre_industrial_concentration = 729.2
natural_emissions_adjustment = emis_ch4[0]

conc_ch4 = {}


for model in models:
    conc_ch4[model] = np.zeros(274)
    gas_boxes = 0  # should use correct pi value for CMIP6
    airborne_emissions = 0
    for i in range(274):
        conc_ch4[model][i], gas_boxes, airborne_emissions = one_box(
            emis_ch4[i],
            gas_boxes,
            airborne_emissions,
            burden_per_emission,
            parameters[model]["base"],
            lifetime_scaling[model][i],
            partition_fraction,
            pre_industrial_concentration,
            timestep=1,
            natural_emissions_adjustment=natural_emissions_adjustment,
        )

if plots:
    for model in models:
        pl.plot(np.arange(1750, 2024), conc_ch4[model], label=model)
    pl.plot(np.arange(1750, 2024), input["CH4"], color="k", label="obs")
    pl.legend()
    os.makedirs(
        f"{ROOT}/plots/", exist_ok=True
    )
    pl.savefig(
        f"{ROOT}/plots/"
        "aerchemmip_tuning_ch4_conc_1750-2023.png"
    )
    pl.savefig(
        f"{ROOT}/plots/"
        "aerchemmip_tuning_ch4_conc_1750-2023.pdf"
    )
    pl.close()

# Step 3
#
# Fit to updated emissions and concentrations from CMIP7, with the AerChemMIP models
# as priors on the sensitivities, and sample the posterior.

df_emis_obs = pd.read_csv(
    f"{ROOT}/output/emissions/"
    "ssps_harmonized_1750-2499.csv",
    index_col=0,
)
df_conc_obs = pd.read_csv(
    f"{ROOT}/data/concentrations/ghg_concentrations_1750-2023_cmip7.csv"
)
input_obs = {}
input_obs["CH4"] = df_conc_obs.loc[df_conc_obs["variable"]=="CH4", '1750':'2023'].values.squeeze()
input_obs["N2O"] = df_conc_obs.loc[df_conc_obs["variable"]=="N2O", '1750':'2023'].values.squeeze()
for species in ["VOC", "CO", "NOx"]:
    input_obs[species] = df_emis_obs.loc[(df_emis_obs["variable"]==species) & (df_emis_obs["scenario"]=='ssp370'), '1750':'2023'].values.squeeze()
input_obs["temp"] = gmst

emis_ch4_obs = df_emis_obs.loc[
    (df_emis_obs["variable"] == "CH4") & (df_emis_obs["scenario"] == 'ssp370'), "1750":"2023"
].values.squeeze()

hc_eesc = {}
total_eesc = 0

for species in hc_species:
    hc_eesc[species] = calculate_eesc(
        df_conc_obs.loc[df_conc_obs["variable"]==species, '1750':'2023'].values.squeeze(),
        fractional_release[species],
        fractional_release["CFC-11"],
        cl_atoms[species],
        br_atoms[species],
    )
    total_eesc = total_eesc + hc_eesc[species]

total_eesc_1850 = total_eesc[100]
input_obs["HC"] = total_eesc[:274]

if plots:
    pl.plot(input_obs["HC"])
    pl.savefig(
        f"{ROOT}/plots/"
        "eesc_from_observed_conc.png"
    )
    pl.close()

# normalisation = ppb / ppt / Mt yr-1 increase from 1850 to 2014
normalisation_obs = {}
for species in ["CH4", "N2O", "VOC", "CO", "NOx", "HC"]:
    normalisation_obs[species] = input_obs[species][264] - input_obs[species][100]
normalisation_obs["temp"] = 1

# FaIR's factors are relative to 1750, where the lifetime is unperturbed
baseline_obs = {}
for species in ["CH4", "N2O", "VOC", "CO", "NOx", "HC"]:
    baseline_obs[species] = input_obs[species][0]
baseline_obs["temp"] = 0

# The AerChemMIP VOC experiment perturbed CO and NMVOC together. Share that term
# between the two in proportion to the moles added to emissions over 1850-2014, using a
# mean NMVOC molar mass from its speciation (data/methane/README.md).
df_spec = pd.read_csv(f"{ROOT}/data/methane/nmvoc_speciation.csv").dropna(
    subset="molar_mass"
)
source_total = {"industrial": 210, "biomass_burning": 42}  # Tg(VOC)/yr
voc_moles_per_mass = np.average(
    [
        np.average(1 / df_spec["molar_mass"], weights=df_spec[f"{source}_wt_percent"])
        for source in source_total
    ],
    weights=list(source_total.values()),
)
moles_co = normalisation_obs["CO"] / 28.01
moles_voc = normalisation_obs["VOC"] * voc_moles_per_mass
co_share = moles_co / (moles_co + moles_voc)
print(f"Mean NMVOC molar mass: {1 / voc_moles_per_mass:.1f} g/mol")
print(f"CO share of the CO + NMVOC lifetime term: {co_share:.3f}")

# CH4 is budgeted from zero concentration: the box holds the whole burden, and takes
# anthropogenic plus natural emissions. Losses are OH, which responds to chemistry and
# climate, and soil, stratospheric and tropospheric chlorine sinks, which do not.
# Sink lifetimes are the burden over the Global Methane Budget 2000-2020 bottom-up
# losses for 2010-2019 (Saunois et al. 2025, ESSD 17, 1873, Table 3).
gmb_sinks = {"soil": 31, "stratosphere": 37, "chlorine": 6}  # Tg CH4 / yr
burden_2010s = input_obs["CH4"][260:270].mean() / burden_per_emission
sink_lifetime = {sink: burden_2010s / loss for sink, loss in gmb_sinks.items()}
other_sink_rate = sum(1 / lifetime for lifetime in sink_lifetime.values())
print("Sink lifetimes (yr):", {k: round(float(v)) for k, v in sink_lifetime.items()})

# Fitted quantities: sensitivities (fractional lifetime change for the 1850-2014 change
# in each driver, or per K), natural emissions and the 1750 concentration.
names = ["CH4", "NOx", "VOC", "HC", "N2O", "temp", "natural", "CH4_1750"]
# GFDL has no N2O experiment and MRI no temperature experiment (zeros above)
missing = {("GFDL", "N2O"), ("MRI", "temp")}
prior_mean = np.zeros(6)
prior_sd = np.zeros(6)
for i, name in enumerate(names[:6]):
    values = [parameters[m][name] for m in models if (m, name) not in missing]
    prior_mean[i] = np.mean(values)
    prior_sd[i] = np.std(values, ddof=1)
# Natural emissions, Tg CH4 / yr: Global Methane Budget top-down "natural and indirect"
# total for 2010-2019, 206 [188-225]. The min-max range is read as 5-95%.
natural_mean = 206
natural_sd = (225 - 188) / 2 / scipy.stats.norm.ppf(0.95)
# AR6 1750 concentration and 5-95% uncertainty (WG1 Annex III)
ch4_1750_mean = 729.2
ch4_1750_sd = 9.4 / scipy.stats.norm.ppf(0.95)
prior_mean = np.append(prior_mean, [natural_mean, ch4_1750_mean])
prior_sd = np.append(prior_sd, [natural_sd, ch4_1750_sd])
anthropogenic_1750 = emis_ch4_obs[0]


def alpha_from_theta(theta):
    """OH lifetime scaling, shape (n, 274), for parameters theta of shape (n, 8).

    Same product of per-driver factors that FaIR evaluates.
    """
    rch4, rnox, rvoc, rhc, rn2o, rtemp = theta[:, :6].T[:, :, None]
    sensitivity = {
        "CH4": rch4,
        "NOx": rnox,
        "VOC": (1 - co_share) * rvoc,
        "CO": co_share * rvoc,
        "HC": rhc,
        "N2O": rn2o,
        "temp": rtemp,
    }
    return alpha_scaling_exp(input_obs, baseline_obs, normalisation_obs, sensitivity)


def oh_lifetime_1750(theta):
    """OH lifetime that holds the 1750 concentration in a steady state."""
    total_loss_rate = (theta[:, 6] + anthropogenic_1750) / (
        theta[:, 7] / burden_per_emission
    )
    return 1 / (total_loss_rate - other_sink_rate)


def total_lifetime(theta):
    """Lifetime against all sinks, shape (n, 274)."""
    oh = oh_lifetime_1750(theta)[:, None] * alpha_from_theta(theta)
    return 1 / (1 / oh + other_sink_rate)


def model_conc(theta):
    """CH4 concentration, shape (n, 274)."""
    lifetime = total_lifetime(theta)
    emissions = emis_ch4_obs + theta[:, 6][:, None]
    conc = np.zeros(lifetime.shape)
    burden = theta[:, 7] / burden_per_emission
    for i in range(274):
        decay = np.exp(-1 / lifetime[:, i])
        burden = emissions[:, i] * lifetime[:, i] * (1 - decay) + burden * decay
        conc[:, i] = burden * burden_per_emission
    return conc


# The misfit is strongly autocorrelated, so the 274 years are weighted as far fewer
# independent observations: a judgement, set here to the record length over a 36-year
# decorrelation time. The error variance is the mean square residual of the best fit.
n_eff = 7.7


def weighted_residuals(x, sigma, n_eff):
    data = model_conc(x[None, :])[0] - input_obs["CH4"]
    return np.concatenate(
        (
            data / sigma * np.sqrt(n_eff / len(data)),
            (x - prior_mean) / prior_sd,
        )
    )


x_map = prior_mean.copy()
sigma = 40.0
for _ in range(10):
    solution = scipy.optimize.least_squares(
        weighted_residuals, x_map, x_scale=prior_sd, args=(sigma, n_eff)
    )
    x_map = solution.x
    residual = model_conc(x_map[None, :])[0] - input_obs["CH4"]
    sigma = np.sqrt(np.mean(residual**2))
print(f"Best fit RMSE: {sigma:.1f} ppb")
for name, value in zip(names, x_map):
    print(f"  {name}: {value:.4f}")


def log_posterior(theta):
    mse = np.mean((model_conc(theta) - input_obs["CH4"]) ** 2, axis=1)
    out = -0.5 * n_eff * mse / sigma**2
    out -= 0.5 * np.sum(((theta - prior_mean) / prior_sd) ** 2, axis=1)
    return out


# Random-walk Metropolis, many chains advanced together, proposal from the curvature at
# the best fit.
rng = np.random.default_rng(3729)
covariance = np.linalg.inv(solution.jac.T @ solution.jac)
step = np.linalg.cholesky(covariance) * 2.38 / np.sqrt(len(names))
n_chains, n_burn, n_keep, thin = 1000, 3000, 40, 150
chain = x_map + rng.standard_normal((n_chains, len(names))) @ step.T
logp = log_posterior(chain)
kept = []
accepted = 0
for iteration in range(n_burn + n_keep * thin):
    proposal = chain + rng.standard_normal(chain.shape) @ step.T
    logp_proposal = log_posterior(proposal)
    accept = np.log(rng.random(n_chains)) < logp_proposal - logp
    chain[accept] = proposal[accept]
    logp[accept] = logp_proposal[accept]
    accepted += accept.sum()
    if iteration >= n_burn and (iteration - n_burn + 1) % thin == 0:
        kept.append(chain.copy())
kept = np.array(kept)  # (n_keep, n_chains, parameters)

# Gelman-Rubin statistic
within = kept.var(axis=0, ddof=1).mean(axis=0)
between = n_keep * kept.mean(axis=0).var(axis=0, ddof=1)
rhat = np.sqrt(((n_keep - 1) / n_keep * within + between / n_keep) / within)
print(
    f"Acceptance {accepted / (n_chains * (n_burn + n_keep * thin)):.2f}, "
    f"max R-hat {rhat.max():.3f}"
)
posterior = kept.reshape(-1, len(names))


def to_fair(theta):
    """Parameters as FaIR takes them: per ppb / ppt / Mt, OH lifetime at 1750."""
    norm = normalisation_obs
    out = pd.DataFrame(
        {
            "base": oh_lifetime_1750(theta),
            "CH4": theta[:, 0] / norm["CH4"],
            "NOx": theta[:, 1] / norm["NOx"],
            "VOC": (1 - co_share) * theta[:, 2] / norm["VOC"],
            "CO": co_share * theta[:, 2] / norm["CO"],
            "HC": theta[:, 3] / norm["HC"],
            "N2O": theta[:, 4] / norm["N2O"],
            "temp": theta[:, 5],
            "CH4_1750": theta[:, 7],
            "natural": theta[:, 6],
        }
    )
    for sink, lifetime in sink_lifetime.items():
        out[sink] = lifetime
    return out


df_posterior = pd.concat(
    [to_fair(posterior[i : i + 5000]) for i in range(0, len(posterior), 5000)],
    ignore_index=True,
)
os.makedirs(f"{ROOT}/output/priors/", exist_ok=True)
df_posterior.iloc[rng.integers(len(df_posterior), size=PRIOR_SAMPLES)].reset_index(
    drop=True
).to_csv(f"{ROOT}/output/priors/ch4_lifetime.csv", index=False)

if plots:
    # CH4 concentration across the sampled parameters, against observations
    conc_prior = model_conc(posterior[rng.integers(len(posterior), size=5000)])
    years = np.arange(1750, 2024)
    fig, ax = pl.subplots(1, 2, figsize=(18 / 2.54, 7 / 2.54))
    for axis, reference in zip(ax, [0, input_obs["CH4"][:274]]):
        data = conc_prior - reference
        for lower, upper in ((0, 100), (5, 95), (16, 84)):
            axis.fill_between(
                years,
                np.percentile(data, lower, axis=0),
                np.percentile(data, upper, axis=0),
                color="C0",
                alpha=0.25,
                lw=0,
                label="min-max" if upper == 100 else f"{lower}-{upper}%",
            )
        axis.plot(years, np.median(data, axis=0), color="C0", lw=1, label="median")
        axis.set_xlim(1750, 2024)
    ax[0].plot(years, input_obs["CH4"][:274], color="k", lw=1, label="observed")
    ax[1].axhline(0, color="k", lw=1)
    ax[0].set_ylabel("ppb")
    ax[1].set_ylabel("ppb")
    ax[0].set_title("(a) CH$_4$ concentration, prior samples")
    ax[1].set_title("(b) difference from observations")
    ax[0].legend(frameon=False)
    fig.tight_layout()
    os.makedirs(f"{ROOT}/plots/", exist_ok=True)
    pl.savefig(f"{ROOT}/plots/ch4_concentration_prior_samples.png")
    pl.savefig(f"{ROOT}/plots/ch4_concentration_prior_samples.pdf")
    pl.close()

best = x_map[None, :]
lifetime_best = total_lifetime(best)[0]
print("methane lifetime 1750:", lifetime_best[0])
print("methane OH lifetime 1750:", oh_lifetime_1750(best)[0])
print("methane lifetime 2010-2019:", lifetime_best[260:270].mean())

if plots:
    pl.plot(np.arange(1750, 2024), lifetime_best, label="best_fit")
    pl.legend()
    pl.ylabel("CH4 lifetime, all sinks (yr)")
    pl.savefig(f"{ROOT}/plots/ch4_chemical_lifetime_best_fit.png")
    pl.savefig(f"{ROOT}/plots/ch4_chemical_lifetime_best_fit.pdf")
    pl.close()

conc_ch4["best_fit"] = model_conc(best)[0]

# ### Two panel plot
if plots:
    fig, ax = pl.subplots(1, 2, figsize=(12 / 2.54, 6 / 2.54))
    for model in models:
        ax[0].plot(
            np.arange(1750, 2024),
            lifetime_scaling[model] * parameters[model]["base"],
            label=model,
            lw=1,
        )
    ax[0].plot(
        np.arange(1750, 2024),
        lifetime_best,
        color="0.5",
        label="Best fit",
        lw=1,
    )
    ax[0].set_xlim(1750, 2024)
    ax[0].set_ylabel("yr")
    ax[0].set_title("(a) CH$_4$ lifetime")

    ax[1].plot(
        np.arange(1750, 2024), conc_ch4["best_fit"], color="0.5", label="Best fit", lw=1
    )
    ax[1].plot(
        np.arange(1750, 2024), input_obs["CH4"], color="k", label="observations", lw=1
    )
    ax[1].set_ylabel("ppb")
    ax[1].set_xlim(1750, 2024)
    ax[1].legend(frameon=False)
    ax[1].set_title("(b) CH$_4$ concentration")

    fig.tight_layout()
    pl.savefig(
        f"{ROOT}/plots/"
        "methane_calibrations.png"
    )
    pl.savefig(
        f"{ROOT}/plots/"
        "methane_calibrations.pdf"
    )
    pl.close()

# these are the feedback values per ppb / per Mt that go into FaIR: the best fit here,
# the posterior sample in output/priors/ch4_lifetime.csv
df = to_fair(x_map[None, :])
df.index = ["historical_best"]
os.makedirs(
    f"{ROOT}/output/calibrations/",
    exist_ok=True,
)
df.to_csv(
    f"{ROOT}/output/calibrations/"
    "CH4_lifetime.csv"
)
