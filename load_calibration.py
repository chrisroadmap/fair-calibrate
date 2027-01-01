"""Set up FaIR 2.4.0 with this fair-calibrate calibration.

Put this file in the same folder as the calibration files. Needs fair==2.4.0.

    from load_calibration import fill_emissions, load_calibration

    f = load_calibration(["my-scenario"], end_year=2101)
    fill_emissions(f, "my_emissions.csv")
    f.run()

Use load_calibration rather than setting up FaIR yourself: fill_species_configs and
override_defaults do not set the CO2 boxes, the 1750 state of the energy balance model,
or the initial CH4 and N2O burdens.

Give FaIR unscaled emissions; the calibration scales them itself. Temperature is
relative to the long-term pre-industrial state, not to 1750 or 1850-1900.

Running this file does a historical run from 1750 to the end of 2023.
"""

import pathlib

import numpy as np
import pandas as pd
from fair import FAIR
from fair.interface import fill, initialise
from fair.io import read_properties

HERE = pathlib.Path(__file__).parent
SPECIES_FILE = HERE / "species_configs_properties.csv"
PARAMETERS_FILE = HERE / "calibrated_constrained_parameters.csv"
BOXES_FILE = HERE / "calibrated_constrained_carbon_boxes.csv"
STATES_FILE = HERE / "calibrated_constrained_initial_states.csv"
NATURAL_FILE = HERE / "natural_forcing_timebounds.csv"
HISTORICAL_FILE = HERE / "historical_emissions_1750-2023_cmip7.csv"

# CH4 and N2O are budgeted from zero concentration, with natural emissions
BUDGET_SPECIES = ["CH4", "N2O"]
HORIZON = 100.0  # yr, as in FaIR's calculate_g


def _set_co2_boxes(f, boxes):
    """Set the four CO2 boxes, and g0 and g1, which FaIR does not recompute."""
    a = boxes[[f"partition_fraction{i}" for i in range(4)]].values
    tau = boxes[[f"unperturbed_lifetime{i}" for i in range(4)]].values
    g1 = np.sum(a * tau * (1 - (1 + HORIZON / tau) * np.exp(-HORIZON / tau)), axis=1)
    g0 = np.exp(-np.sum(a * tau * (1 - np.exp(-HORIZON / tau)), axis=1) / g1)
    co2 = dict(specie="CO2")
    f.species_configs["partition_fraction"].loc[co2] = a
    f.species_configs["unperturbed_lifetime"].loc[co2] = tau
    f.species_configs["g0"].loc[co2] = g0
    f.species_configs["g1"].loc[co2] = g1


def _set_initial_states(f, states):
    """Start the energy balance model from its state after the spin-up."""
    layers = [f"temperature[{i}]" for i in range(f.temperature.sizes["layer"])]
    f.stochastic_forcing.data[0, ...] = states["stochastic_forcing"].values[None, :]
    f.temperature.data[0, ...] = states[layers].values[None, ...]


def _initialise_budget(f):
    """Set the initial CH4 and N2O burdens to those of baseline_concentration."""
    for specie in BUDGET_SPECIES:
        index = f.species.index(specie)
        burden = (
            f.species_configs["baseline_concentration"].data[:, index]
            / f.species_configs["concentration_per_emission"].data[index]
        )
        f.airborne_emissions.data[0, :, :, index] = burden
        f.gas_partitions.data[:, :, index, :] = 0
        f.gas_partitions.data[:, :, index, 0] = burden


def load_calibration(scenarios, end_year=2101):
    """A FaIR instance with every calibration member, ready for emissions.

    Parameters
    ----------
    scenarios : list of str
        Scenario names.
    end_year : int
        Last timebound, at most 2501. Emissions run from 1750 to end_year - 1.

    Returns
    -------
    FAIR
        Fill f.emissions (see fill_emissions), then call f.run().
    """
    configs = pd.read_csv(PARAMETERS_FILE, index_col=0)
    boxes = pd.read_csv(BOXES_FILE, index_col=0)
    states = pd.read_csv(STATES_FILE, index_col=0)
    natural = pd.read_csv(NATURAL_FILE, index_col=0).loc[1750:end_year]
    for table in (boxes, states):
        assert table.index.equals(configs.index), "calibration files do not match"
    assert len(natural) == end_year - 1750 + 1, "natural forcing ends in 2501"

    n_layers = sum(column.startswith("temperature[") for column in states.columns)
    f = FAIR(n_layers=n_layers, ch4_method="thornhill2021-exp")
    f.define_time(1750, end_year, 1)
    f.define_scenarios(scenarios)
    species, properties = read_properties(SPECIES_FILE)
    species.remove("Irrigation")
    properties["Land use"]["input_mode"] = "calculated"
    f.define_species(species, properties)
    f.define_configs(configs.index)
    f.allocate()

    f.fill_species_configs(SPECIES_FILE)
    f.override_defaults(PARAMETERS_FILE)
    _set_co2_boxes(f, boxes)

    initialise(f.concentration, f.species_configs["baseline_concentration"])
    initialise(f.forcing, 0)
    initialise(f.temperature, 0)
    _set_initial_states(f, states)
    for specie, column in (("Volcanic", "volcanic"), ("Solar", "solar")):
        forcing = (
            natural[column].values[:, None, None]
            * configs[f"forcing_scale[{specie}]"].values
        )
        fill(f.forcing, forcing, specie=specie)
        # initialise zeroed the first timebound, which is not zero for natural forcing
        f.forcing.loc[dict(specie=specie, timebounds=1750)] = forcing[0]
    initialise(f.cumulative_emissions, 0)
    initialise(f.airborne_emissions, 0)
    _initialise_budget(f)
    return f


def fill_emissions(f, filename):
    """Fill f.emissions from a wide-format CSV.

    The file has columns "variable" (FaIR species names) and one per year from 1750, as
    historical_emissions_1750-2023_cmip7.csv does. A "scenario" column is needed when f
    has more than one scenario. Every emissions-driven species must be there.
    """
    table = pd.read_csv(filename)
    years = [str(int(year)) for year in np.floor(f.timepoints)]
    for scenario in f.scenarios:
        rows = table
        if len(f.scenarios) > 1:
            rows = table[table["scenario"] == scenario]
        rows = rows.set_index("variable")
        for specie in f.species:
            if f.properties_df.loc[specie, "input_mode"] != "emissions":
                continue
            values = rows.loc[specie, years].to_numpy(float)
            assert not np.isnan(values).any(), f"gaps in {specie} emissions"
            fill(f.emissions, values[:, None], specie=specie, scenario=scenario)


if __name__ == "__main__":
    f = load_calibration(["historical"], end_year=2024)
    fill_emissions(f, HISTORICAL_FILE)
    f.run()

    warming = f.temperature.sel(layer=0, scenario="historical")
    baseline = warming.sel(timebounds=slice(1850, 1901))
    weights = np.ones(52)
    weights[[0, -1]] = 0.5  # mean of the calendar years 1850-1900
    baseline = (baseline * weights[:, None]).sum("timebounds") / weights.sum()
    last = warming.sel(timebounds=slice(2014, 2024)).mean("timebounds") - baseline
    p05, p50, p95 = np.percentile(last, (5, 50, 95))
    print(f"2014-2023 warming since 1850-1900: {p50:.2f} K ({p05:.2f}-{p95:.2f})")
    co2 = f.concentration.sel(specie="CO2", timebounds=2024)
    print(f"CO2 at the end of 2023: {float(co2.median()):.1f} ppm")
