#!/usr/bin/env python
# coding: utf-8

"""Determining the land use scale factor to use."""

# Correlate cumulative CO2 AFOLU emissions to land use forcing in the present
# Note that this factor is only used for non-CMIP scenarios, since we have
# the dataset from CMIP7 based on albedo changes

import os

import pandas as pd
from dotenv import load_dotenv
from fair_calibrate.paths import ROOT

load_dotenv()

print("Calculating land use + irrigation scale factor...")

datadir = os.getenv("DATADIR")

target_forcing = -0.2
base_year = 1750
assessment_year = 2019

df_emis = pd.read_csv(
    f"{ROOT}/data/emissions/"
    "historical_emissions_1750-2023_cmip7.csv"
)
co2_afolu = df_emis.loc[
    df_emis["variable"] == "CO2 AFOLU", str(base_year) : str(assessment_year)
]

# FaIR accumulates emissions relative to the baseline, which is the 1750 rate
cumulative_co2_emissions = (
    co2_afolu.values - co2_afolu[str(base_year)].values
).sum()  # GtCO2

landuse_scale_factor = target_forcing / cumulative_co2_emissions

df = pd.DataFrame(
    landuse_scale_factor,
    columns=["CO2_AFOLU"],
    index=["historical_best"],
)
os.makedirs(
    f"{ROOT}/output/calibrations/",
    exist_ok=True,
)
df.to_csv(
    f"{ROOT}/output/calibrations/"
    "landuse_scale_factor.csv"
)
