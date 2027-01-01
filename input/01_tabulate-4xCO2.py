#!/usr/bin/env python
# coding: utf-8

"""Combine Hege-Beate's data into one file."""

import glob
import os
from pathlib import PurePath
import sys

import pandas as pd
from dotenv import load_dotenv
from fair_calibrate.paths import ROOT

load_dotenv()

print("Making nice 4xCO2 data...")

available_files = glob.glob(
    f"{ROOT}/data/cmip6-hbf/cmip_data/*/abrupt-4xCO2/"
    "*_abrupt-4xCO2_*_anomalies.txt"
)

maxlen = 0


def first_150_years(values):
    """First 150 values, padded with NaN for shorter runs (dropped below)."""
    values = list(values[:150])
    return values + [float("nan")] * (150 - len(values))


models = []
runs = []
lines = []
for file in available_files:
    model = PurePath(file).parent.parent.name
    run = PurePath(file).name.split("_")[2]
    models.append(model)
    runs.append(run)
    df = pd.read_csv(file, index_col=0)
    vars = {}
    for var in ["tas", "rlut", "rsut", "rsdt"]:
        vars[var] = df[var].values.squeeze()
        if len(vars[var]) > maxlen:
            maxlen = len(vars[var])
        line = [
            "CMIP",
            model,
            run,
            "CMIP6",
            "unspecified",
            "World",
            "abrupt-4xCO2",
            "W m^-2",
            var,
        ]
        line.extend(first_150_years(vars[var]))
        lines.append(line)
    vars["rndt"] = vars["rsdt"] - vars["rsut"] - vars["rlut"]
    line = [
        "CMIP",
        model,
        run,
        "CMIP6",
        "unspecified",
        "World",
        "abrupt-4xCO2",
        "W m^-2",
        "rndt",
    ]
    line.extend(first_150_years(vars["rndt"]))
    lines.append(line)

df = pd.DataFrame(
    lines,
    columns=(
        [
            "activity_id",
            "climate_model",
            "member_id",
            "mip_era",
            "model",
            "region",
            "scenario",
            "unit",
            "variable",
        ]
        + ["X%d" % year for year in range(1850, 2000)]
    ),
)

to_remove = [f"X{year}" for year in range(1850, 2000)]
df = df.dropna(subset=to_remove)

os.makedirs(
    f"{ROOT}/output/calibrations/",
    exist_ok=True,
)

df.to_csv(
    f"{ROOT}/output/calibrations/4xCO2_cmip6.csv",
    index=False,
)
