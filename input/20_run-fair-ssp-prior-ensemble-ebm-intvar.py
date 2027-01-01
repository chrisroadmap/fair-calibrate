#!/usr/bin/env python
# coding: utf-8

"""updated historical calibration of fair-2.2.4"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fair import __version__
from parallel import run_fair
from utils import _parallel_process

from fair_calibrate.carbon_cycle import box_config
from fair_calibrate.layers import climate_response_file, get_n_layers, layer_config
from fair_calibrate.parameters import PRIOR_SAMPLES
from fair_calibrate.paths import ROOT

if __name__ == "__main__":
    print("Running the priors (could take a while)...")
    load_dotenv()
    n_layers = get_n_layers()

    samples = PRIOR_SAMPLES
    batch_size = int(os.getenv("BATCH_SIZE"))
    WORKERS = int(os.getenv("WORKERS"))

    # number of processors
    WORKERS = min(multiprocessing.cpu_count(), WORKERS)

    # solar and volcanic, on the zero the spin-up uses
    df_natural = pd.read_csv(
        f"{ROOT}/output/forcing/natural_forcing_timebounds.csv", index_col=0
    )

    # prescribed forcing, 1750-2024 timebounds
    forcing = {
        "Volcanic": df_natural["volcanic"].loc[1750:2024].values,
        "Solar": df_natural["solar"].loc[1750:2024].values,
    }

    df_cc = pd.read_csv(f"{ROOT}/output/priors/carbon_cycle.csv")
    df_cr = pd.read_csv(f"{ROOT}/output/priors/" + climate_response_file(n_layers))
    df_aci = pd.read_csv(f"{ROOT}/output/priors/aerosol_cloud.csv")
    df_ari = pd.read_csv(f"{ROOT}/output/priors/aerosol_radiation.csv")
    df_ozone = pd.read_csv(f"{ROOT}/output/priors/ozone.csv")
    df_scaling = pd.read_csv(f"{ROOT}/output/priors/forcing_scaling.csv")
    df_n2o = pd.read_csv(f"{ROOT}/output/priors/n2o_lifetime.csv")
    df_methane = pd.read_csv(f"{ROOT}/output/priors/ch4_lifetime.csv")
    df_states = pd.read_csv(f"{ROOT}/output/priors/initial_states.csv")
    df_lapsi = pd.read_csv(f"{ROOT}/output/calibrations/lapsi_scale_factor.csv", index_col=0)

    df_landuse = pd.read_csv(
        f"{ROOT}/output/calibrations/landuse_scale_factor.csv", index_col=0
    )

    seedgen = 1355763
    seedstep = 399

    # for all except temperature, the full time series is not important so we can save
    # a bit of space
    temp_out = np.ones((175, samples)) * np.nan
    ohc_out = np.ones((samples)) * np.nan
    fari_out = np.ones((samples)) * np.nan
    faci_out = np.ones((samples)) * np.nan
    co2_out = np.ones((samples)) * np.nan
    fo3_out = np.ones((samples)) * np.nan
    ecs = np.ones(samples) * np.nan
    tcr = np.ones(samples) * np.nan

    config = []
    for batch_start in range(0, samples, batch_size):
        batch_end = batch_start + batch_size
        rows = slice(batch_start, batch_end - 1)  # .loc includes the end

        def columns(df, names=None):
            """This batch's values of a prior, as {column: array}."""
            return {name: df.loc[rows, name].values for name in names or df.columns}

        cfg = {
            "batch_start": batch_start,
            "batch_end": batch_end,
            "forcing": forcing,
            "initial_states": df_states.loc[rows],
            "forcing_scaling": columns(df_scaling),
            "ari": columns(df_ari),
            "ozone": columns(df_ozone),
            "ch4": columns(df_methane),
            "n2o": columns(df_n2o),
            "concentration_1750": {
                "CO2": df_cc.loc[rows, "co2_concentration"].values,
                "CH4": df_methane.loc[rows, "CH4_1750"].values,
                "N2O": df_n2o.loc[rows, "n2o_concentration"].values,
            },
            "seed": np.arange(
                seedgen + batch_start * seedstep,
                seedgen + batch_end * seedstep,
                seedstep,
                dtype=int,
            ),
            "forcing_4co2": df_cr.loc[rows, "F_4xCO2"],
            "lapsi_factor": df_lapsi.loc["historical_best", "BC"],
            "land_use_factor": df_landuse.loc["historical_best", "CO2_AFOLU"],
        }
        cfg.update(layer_config(df_cr, rows, n_layers))
        cfg.update(columns(df_cr, ["epsilon", "gamma", "sigma_eta", "sigma_xi"]))
        cfg.update(columns(df_aci, ["beta", "shape_so2", "shape_bc", "shape_oc"]))
        cfg.update(box_config(df_cc, rows))
        for key, column in {
            "iirf_0": "r0",
            "iirf_airborne": "rA",
            "iirf_uptake": "rU",
            "iirf_temperature": "rT",
        }.items():
            cfg[key] = df_cc.loc[rows, column].values
        config.append(cfg)

    parallel_process_kwargs = dict(
        func=run_fair,
        configuration=config,
        config_are_kwargs=False,
    )

    with ProcessPoolExecutor(WORKERS) as pool:
        res = _parallel_process(
            **parallel_process_kwargs,
            pool=pool,
        )

    for ibatch, batch_start in enumerate(range(0, samples, batch_size)):
        batch_end = batch_start + batch_size
        temp_out[:, batch_start:batch_end] = res[ibatch][0]
        ohc_out[batch_start:batch_end] = res[ibatch][1]
        co2_out[batch_start:batch_end] = res[ibatch][2]
        fari_out[batch_start:batch_end] = res[ibatch][3]
        faci_out[batch_start:batch_end] = res[ibatch][4]
        ecs[batch_start:batch_end] = res[ibatch][5]
        tcr[batch_start:batch_end] = res[ibatch][6]

    os.makedirs(
        f"{ROOT}/output/prior_runs/",
        exist_ok=True,
    )
    np.save(
        f"{ROOT}/output/prior_runs/"
        "temperature_1850-2024.npy",
        temp_out,
        allow_pickle=True,
    )
    # one question is whether we expect the non-ocean parts of the EEI to go beyond 2020
    # currently stuck in 2020 for this
    np.save(
        f"{ROOT}/output/prior_runs/"
        "ocean_heat_content_2020_minus_1971.npy",
        ohc_out,
        allow_pickle=True,
    )
    np.save(
        f"{ROOT}/output/prior_runs/"
        "concentration_co2_2023.npy",
        co2_out,
        allow_pickle=True,
    )
    np.save(
        f"{ROOT}/output/prior_runs/"
        "forcing_ari_2005-2014_mean.npy",
        fari_out,
        allow_pickle=True,
    )
    np.save(
        f"{ROOT}/output/prior_runs/"
        "forcing_aci_2005-2014_mean.npy",
        faci_out,
        allow_pickle=True,
    )
    np.save(
        f"{ROOT}/output/prior_runs/"
        "ecs.npy",
        ecs,
        allow_pickle=True,
    )
    np.save(
        f"{ROOT}/output/prior_runs/"
        "tcr.npy",
        tcr,
        allow_pickle=True,
    )
