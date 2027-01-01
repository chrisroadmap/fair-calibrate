import json

import numpy as np
import pandas as pd
from fair import FAIR
from fair.interface import initialise
from fair.io import read_properties

from fair_calibrate import carbon_cycle as cc
from fair_calibrate.paths import ROOT
from fair_calibrate.species import SPECIES_CONFIGS_FILE, read_species


def test_members_are_usable_and_follow_the_model_fits_at_present_day():
    with open(f"{ROOT}/data/carbon_cycle/leach2021_r_coeffs.json") as file:
        per_model = json.load(file)["per_model"]
    fits = pd.read_csv(f"{ROOT}/data/carbon_cycle/joos2013_irf_pd100_fits.csv")
    out = cc.sample_carbon_cycle(per_model, fits, 20000, 3.664)

    r_u = out["rU"] * 3.664  # back to per PgC
    in_pgc = out.assign(rU=r_u)
    assert not cc._unusable(in_pgc).any()
    np.testing.assert_allclose(out[cc.PARTITION_COLUMNS].sum(axis=1), 1)

    models = [
        cc.present_day_iirf(v["r0"], v["r_u"], v["r_T"]) for v in per_model.values()
    ]
    present = cc.present_day_iirf(out["r0"], r_u, out["rT"])
    np.testing.assert_allclose(present.median(), np.median(models), atol=1.5)
    # the kernel density estimate is wider than the spread of the models
    assert np.std(models) < present.std() < 1.6 * np.std(models, ddof=1)


def test_set_boxes_matches_fair_g0_g1():
    species, properties = read_properties()
    f = FAIR()
    f.define_time(1750, 1752, 1)
    f.define_configs(["a", "b"])
    f.define_scenarios(["s"])
    f.define_species(species, properties)
    f.allocate()
    f.fill_species_configs()

    a = np.array([[0.05, 0.15, 0.3, 0.5], [0.2, 0.3, 0.3, 0.2]])
    tau = np.array([[1e6, 900, 60, 2.5], [1e6, 400, 30, 4]])
    cc.set_boxes(f, a, tau)
    set_g0 = f.species_configs["g0"].loc[dict(specie="CO2")].values.copy()
    set_g1 = f.species_configs["g1"].loc[dict(specie="CO2")].values.copy()

    f.calculate_g()
    np.testing.assert_allclose(set_g0, f.species_configs["g0"].loc[dict(specie="CO2")])
    np.testing.assert_allclose(set_g1, f.species_configs["g1"].loc[dict(specie="CO2")])


def test_co2_concentration_matches_fair():
    members = pd.DataFrame(
        {
            "r0": [33.0, 40.0],
            "rU": [0.002, 0.006],
            "rT": [1.0, 3.0],
            "rA": [0.0, 0.0],
            "co2_concentration": [277.0, 279.5],
        }
    )
    members[cc.PARTITION_COLUMNS] = [[0.2, 0.2, 0.3, 0.3], [0.25, 0.3, 0.25, 0.2]]
    members[cc.LIFETIME_COLUMNS] = [[1e6, 400, 40, 4], [1e6, 300, 30, 3]]
    nt = 150
    ffi = 0.01 + np.linspace(0, 40, nt)
    afolu = 0.4 + np.linspace(0, 4, nt)

    species, properties = read_species()
    species = ["CO2 FFI", "CO2 AFOLU", "CO2"]
    f = FAIR(ghg_method="leach2021")
    f.define_time(1750, 1750 + nt, 1)
    f.define_configs([0, 1])
    f.define_scenarios(["s"])
    f.define_species(species, {s: properties[s] for s in species})
    f.allocate()
    f.fill_species_configs(filename=SPECIES_CONFIGS_FILE)
    f.emissions[:, 0, :, 0] = ffi[:, None]
    f.emissions[:, 0, :, 1] = afolu[:, None]
    co2 = dict(specie="CO2")
    for name, value in [("CO2 FFI", ffi[0]), ("CO2 AFOLU", afolu[0])]:
        f.species_configs["baseline_emissions"].loc[dict(specie=name)] = value
    for key, column in {
        "iirf_0": "r0",
        "iirf_uptake": "rU",
        "iirf_temperature": "rT",
        "iirf_airborne": "rA",
        "baseline_concentration": "co2_concentration",
    }.items():
        f.species_configs[key].loc[co2] = members[column].values
    cc.set_boxes(
        f, members[cc.PARTITION_COLUMNS].values, members[cc.LIFETIME_COLUMNS].values
    )
    f.climate_configs["ocean_heat_transfer"][:] = [1.1, 1.6, 0.9]
    f.climate_configs["ocean_heat_capacity"][:] = [5, 20, 100]
    f.climate_configs["deep_ocean_efficacy"][:] = 1.1
    initialise(f.concentration, f.species_configs["baseline_concentration"])
    initialise(f.forcing, 0)
    initialise(f.temperature, 0)
    initialise(f.cumulative_emissions, 0)
    initialise(f.airborne_emissions, 0)
    f.run(progress=False)

    bounds = f.concentration.loc[co2].values[:, 0, :]
    per_emission = f.species_configs["concentration_per_emission"].loc[co2].item()
    for i in range(2):
        # each member has its own temperature
        out = cc.co2_concentration(
            members.iloc[[i]],
            ffi + afolu,
            f.temperature.values[:, 0, i, 0],
            per_emission,
        )
        np.testing.assert_allclose(out[0], (bounds[:-1, i] + bounds[1:, i]) / 2)
