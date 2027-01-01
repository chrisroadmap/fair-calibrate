# put imports outside: we don't have a lot of overhead here, and it looks nicer.
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from fair import FAIR
from fair.interface import fill, initialise

from fair_calibrate.budget import BUDGET_SPECIES, initialise_budget
from fair_calibrate.carbon_cycle import set_boxes
from fair_calibrate.layers import fill_layers
from fair_calibrate.paths import ROOT
from fair_calibrate.species import SPECIES_CONFIGS_FILE, minor_ghgs, read_species
from fair_calibrate.spinup import set_initial_states

# forcing prescribed as a timeseries: species -> column of the forcing_scaling prior
PRESCRIBED_FORCING = {
    "Volcanic": "Volcanic",
    "Solar": "solar_amplitude",
}


def run_fair(cfg):
    scenarios = ["ssp245"]
    batch_start = cfg["batch_start"]
    batch_end = cfg["batch_end"]
    batch_size = batch_end - batch_start

    species, properties = read_species()
    # land use forcing is calculated from cumulative CO2 AFOLU emissions. The scale
    # factor is calibrated to land use plus irrigation, so irrigation is not separate
    species.remove("Irrigation")
    properties["Land use"]["input_mode"] = "calculated"

    da_emissions = xr.load_dataarray(
        f"{ROOT}/output/emissions/"
        "ssps_harmonized_1750-2499.nc",
    ).drop_sel(specie="Irrigation")

    f = FAIR(n_layers=cfg["n_layers"], ch4_method="thornhill2021-exp")
    f.define_time(1750, 2024, 1)
    f.define_scenarios(scenarios)
    f.define_configs(list(range(batch_start, batch_end)))
    f.define_species(species, properties)
    f.allocate()

    da = da_emissions.loc[dict(config="unspecified", scenario="ssp245")][
        : len(f.timepoints), ...
    ]
    fe = da.expand_dims(dim=["scenario", "config"], axis=(1, 2))
    f.emissions = fe.drop_vars("config") * np.ones((1, 1, batch_size, 1))

    forcing_scale = cfg["forcing_scaling"]
    for specie, column in PRESCRIBED_FORCING.items():
        fill(
            f.forcing,
            cfg["forcing"][specie][:, None, None] * forcing_scale[column],
            specie=specie,
        )

    # climate response
    fill_layers(f, cfg)
    fill(f.climate_configs["deep_ocean_efficacy"], cfg["epsilon"])
    fill(f.climate_configs["gamma_autocorrelation"], cfg["gamma"])
    fill(f.climate_configs["sigma_eta"], cfg["sigma_eta"])
    fill(f.climate_configs["sigma_xi"], cfg["sigma_xi"])
    fill(f.climate_configs["seed"], cfg["seed"])
    fill(f.climate_configs["stochastic_run"], True)
    fill(f.climate_configs["use_seed"], True)
    fill(f.climate_configs["forcing_4co2"], cfg["forcing_4co2"])

    # species level
    f.fill_species_configs(filename=SPECIES_CONFIGS_FILE)
    configs = f.species_configs

    # the baseline of emissions-driven species is their first year of emissions
    first = f.emissions[0, 0, 0, :]
    for specie in species:
        value = first.loc[dict(specie=specie)].item()
        if properties[specie]["input_mode"] == "emissions" and np.isfinite(value):
            fill(configs["baseline_emissions"], value, specie=specie)

    # carbon cycle
    for key in ["iirf_0", "iirf_airborne", "iirf_uptake", "iirf_temperature"]:
        fill(configs[key], cfg[key], specie="CO2")
    set_boxes(f, cfg["partition_fraction"], cfg["unperturbed_lifetime_co2"])

    # CH4 and N2O are budgeted from zero: anthropogenic plus natural emissions
    ch4, n2o = cfg["ch4"], cfg["n2o"]
    for specie in BUDGET_SPECIES:
        fill(configs["baseline_emissions"], 0, specie=specie)
        fill(configs["concentration_offset"], 0, specie=specie)
    fill(configs["natural_emissions"], ch4["natural"], specie="CH4")
    fill(configs["natural_emissions"], n2o["natural_emissions"], specie="N2O")

    # CH4 lifetime and its sensitivities (lifetimes are the same in every gas box)
    fill(configs["unperturbed_lifetime"], ch4["base"][:, None], specie="CH4")
    chemical = {
        "CH4": "CH4",
        "N2O": "N2O",
        "VOC": "VOC",
        "CO": "CO",
        "NOx": "NOx",
        "Equivalent effective stratospheric chlorine": "HC",
    }
    for specie, column in chemical.items():
        fill(configs["ch4_lifetime_chemical_sensitivity"], ch4[column], specie=specie)
    fill(configs["lifetime_temperature_sensitivity"], ch4["temp"])
    for sink in ["soil", "stratosphere", "chlorine"]:
        fill(configs[f"ch4_{sink}_lifetime"], ch4[sink], specie="CH4")

    # N2O lifetime, its burden feedback and the natural emissions' warming response
    fill(configs["unperturbed_lifetime"], n2o["lifetime"][:, None], specie="N2O")
    for key in ["iirf_0", "g0", "g1", "iirf_airborne"]:
        fill(configs[key], n2o[key], specie="N2O")
    fill(
        configs["natural_emissions_temperature_sensitivity"],
        n2o["temperature_sensitivity"],
        specie="N2O",
    )

    # emissions_scaling: constants for some minor gases, sampled for N2O
    scaling = pd.read_csv(
        f"{ROOT}/output/calibrations/emissions_scaling.csv", index_col=0
    )["emissions_scaling"]
    for specie, value in scaling.items():
        fill(configs["emissions_scaling"], value, specie=specie)
    fill(configs["emissions_scaling"], n2o["emissions_scaling"], specie="N2O")

    # land use forcing per unit cumulative CO2 AFOLU emissions
    fill(
        configs["land_use_cumulative_emissions_to_forcing"],
        cfg["land_use_factor"],
        specie="CO2 AFOLU",
    )

    # LAPSI efficiency
    fill(configs["lapsi_radiative_efficiency"], cfg["lapsi_factor"], specie="BC")

    # aerosol indirect
    fill(configs["aci_scale"], cfg["beta"])
    for specie, column in [
        ("Sulfur", "shape_so2"),
        ("BC", "shape_bc"),
        ("OC", "shape_oc"),
    ]:
        fill(configs["aci_shape"], cfg[column], specie=specie)

    # aerosol radiation interactions and ozone: prior columns are species names
    for specie, values in cfg["ari"].items():
        fill(configs["erfari_radiative_efficiency"], values, specie=specie)
    for specie, values in cfg["ozone"].items():
        fill(configs["ozone_radiative_efficiency"], values, specie=specie)

    # forcing scaling: species with their own column, and one for the other GHGs.
    # Volcanic and Solar are scaled in the forcing above
    for specie in species:
        if specie in PRESCRIBED_FORCING:
            continue
        if specie in forcing_scale:
            fill(configs["forcing_scale"], forcing_scale[specie], specie=specie)
        elif specie in minor_ghgs(species, properties):
            fill(configs["forcing_scale"], forcing_scale["minorGHG"], specie=specie)

    fill(
        configs["forcing_efficacy"], forcing_scale["volcanic_efficacy"], specie="Volcanic"
    )

    # 1750 concentrations
    for specie, values in cfg["concentration_1750"].items():
        fill(configs["baseline_concentration"], values, specie=specie)

    # initial conditions
    initialise(f.concentration, configs["baseline_concentration"])
    initialise(f.forcing, 0)
    initialise(f.temperature, 0)
    set_initial_states(f, cfg["initial_states"])
    # initialise zeroed the first timebound, which is not zero for natural forcing
    for specie in ["Volcanic", "Solar"]:
        column = PRESCRIBED_FORCING[specie]
        f.forcing.loc[dict(specie=specie, timebounds=1750)] = (
            cfg["forcing"][specie][0] * forcing_scale[column]
        )
    initialise(f.cumulative_emissions, 0)
    initialise(f.airborne_emissions, 0)
    initialise_budget(f)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f.run(progress=False)

    def forcing_2005_2014(name):
        # timebounds 2005.0 to 2015.0, with the end points half weighted
        weights = np.ones(11)
        weights[[0, -1]] = 0.5
        start = 2005 - 1750
        return np.average(
            f.forcing[start : start + 11, 0, :, species.index(name)],
            weights=weights,
            axis=0,
        )

    def ohc(year):
        # mean of the two timebounds bounding a calendar year
        i = year - 1750
        return f.ocean_heat_content_change[i : i + 2, 0, :].mean(axis=0)

    co2_2023 = 2023 - 1750
    return (
        f.temperature[1850 - 1750 :, 0, :, 0],
        ohc(2020) - ohc(1971),
        f.concentration[co2_2023 : co2_2023 + 2, 0, :, species.index("CO2")].mean(
            axis=0
        ),
        forcing_2005_2014("Aerosol-radiation interactions"),
        forcing_2005_2014("Aerosol-cloud interactions"),
        f.ebms.ecs,
        f.ebms.tcr,
    )
