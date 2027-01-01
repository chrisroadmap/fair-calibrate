#!/usr/bin/env python
# coding: utf-8

"""Takes constrained runs and dumps parameters into the output file"""

import os

import numpy as np
import pandas as pd
from fair import __version__

from dotenv import load_dotenv

from fair_calibrate.carbon_cycle import (
    BOXES_FILE,
    IIRF_COLUMNS,
    LIFETIME_COLUMNS,
    PARTITION_COLUMNS,
)
from fair_calibrate.layers import (
    climate_response_file,
    climate_response_renames,
    get_n_layers,
)
from fair_calibrate.parameters import PRIOR_SAMPLES, POSTERIOR_SAMPLES
from fair_calibrate.paths import ROOT
from fair_calibrate.species import minor_ghgs, read_species
from fair_calibrate.spinup import STATES_FILE

load_dotenv()
n_layers = get_n_layers()

print("Dumping output...")

samples = PRIOR_SAMPLES
output_ensemble_size = POSTERIOR_SAMPLES


df_cc = pd.read_csv(
    f"{ROOT}/output/priors/"
    "carbon_cycle.csv"
)
df_cr = pd.read_csv(
    f"{ROOT}/output/priors/" + climate_response_file(n_layers)
)
df_aci = pd.read_csv(
    f"{ROOT}/output/priors/"
    "aerosol_cloud.csv"
)
df_ari = pd.read_csv(
    f"{ROOT}/output/priors/"
    "aerosol_radiation.csv"
)
df_ozone = pd.read_csv(
    f"{ROOT}/output/priors/ozone.csv"
)
df_scaling = pd.read_csv(
    f"{ROOT}/output/priors/"
    "forcing_scaling.csv"
)

df_ch4 = pd.read_csv(f"{ROOT}/output/priors/ch4_lifetime.csv")
df_n2o = pd.read_csv(f"{ROOT}/output/priors/n2o_lifetime.csv")

valid_all = np.loadtxt(
    f"{ROOT}/output/posteriors/"
    "runids_rmse_reweighted_pass.csv"
).astype(
    np.int64
)
valid_all

seed = 1355763 + 399 * valid_all
seed

# concatenate each param dataframe and prefix with its model element to avoid
# namespace conflicts (and a bit of user intuivity)

cr_renames = climate_response_renames(n_layers)
cc_renames = {
    "r0": "iirf_0[CO2]",
    "rU": "iirf_uptake[CO2]",
    "rT": "iirf_temperature[CO2]",
    "rA": "iirf_airborne[CO2]",
}
ari_renames = {
    "BC": "erfari_radiative_efficiency[BC]",
    "OC": "erfari_radiative_efficiency[OC]",
    "Sulfur": "erfari_radiative_efficiency[Sulfur]",
    "NOx": "erfari_radiative_efficiency[NOx]",
    "VOC": "erfari_radiative_efficiency[VOC]",
    "NH3": "erfari_radiative_efficiency[NH3]",
    "CH4": "erfari_radiative_efficiency[CH4]",
    "N2O": "erfari_radiative_efficiency[N2O]",
    "Equivalent effective stratospheric chlorine": "erfari_radiative_efficiency[Equivalent effective stratospheric chlorine]",
}
aci_renames = {
    "shape_so2": "aci_shape[Sulfur]",
    "shape_bc": "aci_shape[BC]",
    "shape_oc": "aci_shape[OC]",
    "beta": "aci_scale",
}
ozone_renames = {
    "CH4": "ozone_radiative_efficiency[CH4]",
    "N2O": "ozone_radiative_efficiency[N2O]",
    "Equivalent effective stratospheric chlorine": "ozone_radiative_efficiency[Equivalent effective stratospheric chlorine]",
    "CO": "ozone_radiative_efficiency[CO]",
    "VOC": "ozone_radiative_efficiency[VOC]",
    "NOx": "ozone_radiative_efficiency[NOx]"
}
scaling_renames = {
    "CH4": "forcing_scale[CH4]",
    "N2O": "forcing_scale[N2O]",
    "Stratospheric water vapour": "forcing_scale[Stratospheric water vapour]",
    "Land use": "forcing_scale[Land use]",
    "Volcanic": "forcing_scale[Volcanic]",
    "solar_amplitude": "forcing_scale[Solar]",
    "Light absorbing particles on snow and ice": "forcing_scale[Light absorbing particles on snow and ice]",
    "CO2": "forcing_scale[CO2]",
    "volcanic_efficacy": "forcing_efficacy[Volcanic]",
}

minor_ghgs_scale = [
    f"forcing_scale[{specie}]" for specie in minor_ghgs(*read_species())
]
ch4_renames = {
    "base": "unperturbed_lifetime[CH4]",
    "CH4": "ch4_lifetime_chemical_sensitivity[CH4]",
    "NOx": "ch4_lifetime_chemical_sensitivity[NOx]",
    "VOC": "ch4_lifetime_chemical_sensitivity[VOC]",
    "CO": "ch4_lifetime_chemical_sensitivity[CO]",
    "HC": "ch4_lifetime_chemical_sensitivity[Equivalent effective stratospheric chlorine]",
    "N2O": "ch4_lifetime_chemical_sensitivity[N2O]",
    "temp": "lifetime_temperature_sensitivity",
    "CH4_1750": "baseline_concentration[CH4]",
    "natural": "natural_emissions[CH4]",
    "soil": "ch4_soil_lifetime[CH4]",
    "stratosphere": "ch4_stratosphere_lifetime[CH4]",
    "chlorine": "ch4_chlorine_lifetime[CH4]",
}
# seed, stochastic_run = TRUE, use_seed = TRUE

params_out = pd.concat(
    (
        df_cr.loc[valid_all, :].rename(columns=cr_renames),
        df_cc.loc[valid_all, IIRF_COLUMNS].rename(columns=cc_renames),
        df_ch4.loc[valid_all, :].rename(columns=ch4_renames),
        df_ari.loc[valid_all, :].rename(columns=ari_renames),
        df_aci.loc[valid_all, :].rename(columns=aci_renames),
        df_ozone.loc[valid_all, :].rename(columns=ozone_renames),
        df_scaling.loc[valid_all, :].rename(columns=scaling_renames),
        pd.DataFrame(
            {name: df_scaling.loc[valid_all, "minorGHG"] for name in minor_ghgs_scale},
            index=valid_all,
        ),
        df_cc.loc[valid_all, ["co2_concentration"]].rename(
            columns={"co2_concentration": "baseline_concentration[CO2]"}
        ),
        df_n2o.loc[valid_all, :].rename(
            columns={
                "n2o_concentration": "baseline_concentration[N2O]",
                "lifetime": "unperturbed_lifetime[N2O]",
                "iirf_0": "iirf_0[N2O]",
                "g0": "g0[N2O]",
                "g1": "g1[N2O]",
                "iirf_airborne": "iirf_airborne[N2O]",
                "temperature_sensitivity": (
                    "natural_emissions_temperature_sensitivity[N2O]"
                ),
                "natural_emissions": "natural_emissions[N2O]",
                "emissions_scaling": "emissions_scaling[N2O]",
            }
        ),
        pd.DataFrame(seed, index=valid_all, columns=["seed"]),
        pd.DataFrame(True, index=valid_all, columns=["stochastic_run", "use_seed"])
    ),
    axis=1,
)

params_out = params_out.drop(columns=['minorGHG'])

params_out.to_csv(
    f"{ROOT}/output/posteriors/"
    "calibrated_constrained_parameters.csv"
)

# the CO2 boxes go to their own file: override_defaults cannot set per-box parameters,
# so anyone running this calibration has to apply them with
# fair_calibrate.carbon_cycle.set_boxes
df_cc.loc[valid_all, PARTITION_COLUMNS + LIFETIME_COLUMNS].to_csv(
    f"{ROOT}/output/posteriors/" + BOXES_FILE
)

# the state of the energy balance model in 1750, from the spin-up. Runs from 1750 must
# start from it, with fair_calibrate.spinup.set_initial_states
pd.read_csv(f"{ROOT}/output/priors/initial_states.csv").loc[valid_all].to_csv(
    f"{ROOT}/output/posteriors/" + STATES_FILE
)
