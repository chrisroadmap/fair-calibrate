#!/usr/bin/env python
# coding: utf-8

"""Run constrained projections for SSPs"""

import os
from functools import partial

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd
import pooch
import xarray as xr
from dotenv import load_dotenv
from fair import FAIR
from fair.interface import fill, initialise
from fair.io import read_properties

from fair_calibrate.budget import initialise_budget
from fair_calibrate.carbon_cycle import (
    BOXES_FILE,
    LIFETIME_COLUMNS,
    PARTITION_COLUMNS,
    set_boxes,
)
from fair_calibrate.layers import get_n_layers
from fair_calibrate.parameters import POSTERIOR_SAMPLES
from fair_calibrate.paths import ROOT
from fair_calibrate.spinup import STATES_FILE, set_initial_states
from fair_calibrate.species import minor_ghgs

pl.switch_backend("agg")

load_dotenv()

pl.style.use(f"{ROOT}/defaults.mplstyle")

print("Running SSP scenarios...")

output_ensemble_size = POSTERIOR_SAMPLES
plots = os.getenv("PLOTS", "False").lower() in ("true", "1", "t")
progress = os.getenv("PROGRESS", "False").lower() in ("true", "1", "t")
datadir = os.getenv("DATADIR")

scenarios = [
    "ssp119",
    "ssp126",
    "ssp245",
    "ssp370",
    "ssp434",
    "ssp460",
    "ssp534-over",
    "ssp585",
]


df_natural = pd.read_csv(
    f"{ROOT}/output/forcing/natural_forcing_timebounds.csv", index_col=0
)

# The run goes to 2500 (solar and volcanic forcing cover 1750-2501, the harmonised
# emissions 1750-2499). The tables and most plots below use fixed windows within it.
END_YEAR = 2500
years = np.arange(1750, END_YEAR + 1)  # timebounds

volcanic_forcing = df_natural["volcanic"].loc[1750:END_YEAR].values
solar_forcing = df_natural["solar"].loc[1750:END_YEAR].values
assert len(volcanic_forcing) == len(solar_forcing) == len(years)
assert not (np.isnan(volcanic_forcing).any() or np.isnan(solar_forcing).any())

f = FAIR(n_layers=get_n_layers(), ch4_method="thornhill2021-exp")
f.define_time(1750, END_YEAR, 1)
f.define_scenarios(scenarios)
species, properties = read_properties(
    f"{ROOT}/output/posteriors/"
    "species_configs_properties.csv",
)
species.remove("Irrigation")
properties["Land use"]["input_mode"] = "calculated"
f.define_species(species, properties)
df_configs = pd.read_csv(
    f"{ROOT}/output/posteriors/"
    "calibrated_constrained_parameters.csv",
    index_col=0,
)
valid_all = df_configs.index
f.define_configs(valid_all)
f.allocate()

# run with harmonized emissions
da_emissions = xr.load_dataarray(
    f"{ROOT}/output/emissions/"
    "ssps_harmonized_1750-2499.nc"
)
da_emissions = da_emissions.drop_sel(specie="Irrigation")

da = da_emissions.loc[dict(config="unspecified")][: len(years) - 1, ...]
fe = da.expand_dims(dim=["config"], axis=(2))
f.emissions = fe.drop_vars("config") * np.ones((1, 1, output_ensemble_size, 1))

# solar and volcanic forcing
fill(
    f.forcing,
    volcanic_forcing[:, None, None] * df_configs["forcing_scale[Volcanic]"].values.squeeze(),
    specie="Volcanic",
)
fill(
    f.forcing,
    solar_forcing[:, None, None] * df_configs["forcing_scale[Solar]"].values.squeeze(),
    specie="Solar",
)

# new convience for v2.2
f.fill_species_configs(
    f"{ROOT}/output/posteriors/"
    "species_configs_properties.csv",
)
f.override_defaults(
    f"{ROOT}/output/posteriors/"
    "calibrated_constrained_parameters.csv",
)

# CO2 boxes, which override_defaults cannot set
df_boxes = pd.read_csv(f"{ROOT}/output/posteriors/" + BOXES_FILE, index_col=0)
if not df_boxes.index.equals(df_configs.index):
    raise SystemExit(f"{BOXES_FILE} does not match the calibrated parameters")
set_boxes(f, df_boxes[PARTITION_COLUMNS].values, df_boxes[LIFETIME_COLUMNS].values)

# initial conditions
initialise(f.concentration, f.species_configs["baseline_concentration"])
initialise(f.forcing, 0)
initialise(f.temperature, 0)
df_states = pd.read_csv(f"{ROOT}/output/posteriors/" + STATES_FILE, index_col=0)
if not df_states.index.equals(df_configs.index):
    raise SystemExit(f"{STATES_FILE} does not match the calibrated parameters")
set_initial_states(f, df_states)
# initialise zeroed the first timebound, which is not zero for natural forcing
f.forcing.loc[dict(specie="Volcanic", timebounds=1750)] = (
    volcanic_forcing[0] * df_configs["forcing_scale[Volcanic]"].values
)
f.forcing.loc[dict(specie="Solar", timebounds=1750)] = (
    solar_forcing[0] * df_configs["forcing_scale[Solar]"].values
)
initialise(f.cumulative_emissions, 0)
initialise(f.airborne_emissions, 0)
initialise_budget(f)

print(f.species)

f.run(progress=progress)

ar6_colors = {
    "ssp119": "#00a9cf",
    "ssp126": "#003466",
    "ssp245": "#f69320",
    "ssp370": "#df0000",
    "ssp434": "#2274ae",
    "ssp460": "#b0724e",
    "ssp534-over": "#92397a",
    "ssp585": "#980002",
}

df_gmst = pd.read_csv(f"{ROOT}/data/forcing/IGCC_GMST_1850-2024.csv")
gmst = df_gmst["gmst"].values

def plot_ssp_grid(series, ylabel, filename, xlim, ylim=(None, None), obs=None):
    """2x4 grid of the ensemble for each SSP: min-max, 5-95% and 16-84% bands, median.

    ``series(i)`` returns the (time, config) array for scenario ``i`` on ``years``.
    """
    fig, ax = pl.subplots(2, 4, figsize=(18 / 2.54, 8 / 2.54))
    for i in range(8):
        axis = ax[i // 4, i % 4]
        data = series(i)
        colour = ar6_colors[scenarios[i]]
        axis.fill_between(
            years, np.min(data, axis=1), np.max(data, axis=1),
            color=colour, alpha=0.2, lw=0,
        )
        for lower, upper in ((5, 95), (16, 84)):
            axis.fill_between(
                years,
                np.percentile(data, lower, axis=1),
                np.percentile(data, upper, axis=1),
                color=colour, alpha=0.2, lw=0,
            )
        axis.plot(years, np.median(data, axis=1), color=colour, lw=1)
        if obs is not None:
            axis.plot(*obs, color="k", lw=1)
            axis.axhline(0, color="k", ls=":", lw=0.5)
        axis.set_xlim(*xlim)
        axis.set_ylim(*ylim)
        axis.set_title(scenarios[i])
    ax[0, 0].set_ylabel(ylabel)
    ax[1, 0].set_ylabel(ylabel)
    fig.tight_layout()
    pl.savefig(f"{ROOT}/plots/{filename}.png")
    pl.savefig(f"{ROOT}/plots/{filename}.pdf")
    pl.close()


def concentration(specie, i):
    """Concentration of ``specie`` in scenario ``i``, (timebound, config)."""
    return f.concentration[:, i, :, f.species.index(specie)]


def plot_historical_concentration(specie, label, unit, last_year=2024):
    """Posterior annual-mean concentration against observations, and the difference.

    Emissions after 2023 are from SSP2-4.5.
    """
    obs = pd.read_csv(
        f"{ROOT}/data/concentrations/ghg_concentrations_1750-2024.csv", index_col=0
    )[specie].loc[1750:last_year]
    conc = np.asarray(concentration(specie, scenarios.index("ssp245")))
    # annual means from the values at timebounds
    # the record has 1750, then every year from 1850
    model = (0.5 * (conc[:-1] + conc[1:]))[obs.index.values - 1750]
    mid_years = obs.index.values + 0.5

    colour = "#207F6E"
    fig, ax = pl.subplots(1, 2, figsize=(18 / 2.54, 8 / 2.54))
    panels = (
        (ax[0], model, obs.values, f"{label} concentration"),
        (ax[1], model - obs.values[:, None], 0 * obs.values, "Posterior minus observed"),
    )
    for axis, data, reference, title in panels:
        bands = ((5, 95, "5-95%", 0.2), (16, 84, "16-84%", 0.4))
        for lower, upper, label, alpha in bands:
            axis.fill_between(
                mid_years,
                np.percentile(data, lower, axis=1),
                np.percentile(data, upper, axis=1),
                color=colour, alpha=alpha, lw=0, label=f"Posterior {label}",
            )
        axis.plot(
            mid_years, np.median(data, axis=1), color=colour, lw=1.5,
            label="Posterior median",
        )
        axis.plot(mid_years, reference, color="k", lw=1, label="Observed")
        axis.set_xlim(1850, last_year + 1)
        axis.set_ylabel(unit)
        axis.set_title(title)
    ax[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    name = f"historical_{specie.lower()}_concentration"
    pl.savefig(f"{ROOT}/plots/{name}.png", dpi=300)
    pl.savefig(f"{ROOT}/plots/{name}.pdf")
    pl.close()

    diff = np.median(model, axis=1) - obs.values
    for year in (1850, 1900, 1950, 1980, 2000, 2023, 2024):
        i = obs.index.get_loc(year)
        print(
            f"{specie} {year}: observed {obs.values[i]:.1f}, posterior 5/50/95",
            np.percentile(model[i], (5, 50, 95)).round(1),
        )
    print(
        f"{specie} largest median difference: "
        f"{diff[np.abs(diff).argmax()]:.1f} {unit} in "
        f"{obs.index[np.abs(diff).argmax()]}"
    )


def plot_historical_temperature(last_year):
    """Posterior warming relative to 1850-1900, 1750 to ``last_year`` (timebounds).

    SSP2-4.5 supplies emissions after the historical record.
    """
    weights = np.ones(52)
    weights[[0, -1]] = 0.5
    temperature = np.asarray(f.temperature[:, scenarios.index("ssp245"), :, 0])
    anomaly = temperature - np.average(temperature[100:152], weights=weights, axis=0)
    n = last_year - 1750 + 1
    time, anomaly = years[:n], anomaly[:n]

    fig, ax = pl.subplots(figsize=(5, 5))
    for lower, upper in ((0, 100), (5, 95), (16, 84)):
        ax.fill_between(
            time,
            np.percentile(anomaly, lower, axis=1),
            np.percentile(anomaly, upper, axis=1),
            color="#000000",
            alpha=0.2,
        )
    ax.plot(time, np.median(anomaly, axis=1), color="#000000")
    ax.plot(np.arange(1850.5, 2025), gmst, color="b", label="Observations")
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlim(1750, last_year + 1)
    ax.set_ylabel("°C relative to 1850-1900")
    ax.axhline(0, color="k", ls=":", lw=0.5)
    ax.set_title("Constrained, reweighted posterior")
    fig.tight_layout()
    pl.savefig(f"{ROOT}/plots/final_reweighted_historical.png")
    pl.savefig(f"{ROOT}/plots/final_reweighted_historical.pdf")
    pl.close()


# well mixed greenhouse gases
WMGHGS = ["CO2", "CH4", "N2O"] + minor_ghgs(f.species, properties)


def airborne_fraction(i):
    """CO2 airborne fraction of scenario ``i``: airborne over cumulative emissions."""
    co2 = dict(scenario=scenarios[i], specie="CO2")
    with np.errstate(divide="ignore", invalid="ignore"):
        return f.airborne_emissions.loc[co2].values / f.cumulative_emissions.loc[co2].values


def temperature_anomaly(i):
    """Temperature of scenario ``i`` relative to 1850-1900 (timebounds 100:151)."""
    return f.temperature[:, i, :, 0] - f.temperature[100:151, i, :, 0].mean(axis=0)


if plots:
    # gas, axis label, unit, lower limit of the scenario plots
    gases = (
        ("CO2", "CO$_2$", "ppm", 250),
        ("CH4", "CH$_4$", "ppb", 0),
        ("N2O", "N$_2$O", "ppb", 250),
    )
    for specie, label, unit, _ in gases:
        plot_historical_concentration(specie, label, unit)
    # last year of the observed temperature record
    plot_historical_temperature(int(df_gmst.iloc[-1, 0]))
    gmst_obs = (np.arange(1850.5, 2025), gmst)
    for window, suffix in (((1950, 2200), ""), ((1950, END_YEAR), f"_to_{END_YEAR}")):
        plot_ssp_grid(
            temperature_anomaly,
            "°C since 1850-1900",
            f"final_ssp_temperatures{suffix}",
            xlim=window,
            ylim=(-1, 10) if suffix == "" else (-1, None),
            obs=gmst_obs,
        )
        plot_ssp_grid(
            airborne_fraction,
            "CO$_2$ airborne fraction",
            f"final_ssp_airborne_fraction{suffix}",
            xlim=window,
            ylim=(-0.25, 1),
        )
        for specie, label, unit, lower in gases:
            plot_ssp_grid(
                partial(concentration, specie),
                f"{label} concentration ({unit})",
                f"final_ssp_{specie.lower()}_concentrations{suffix}",
                xlim=window,
                ylim=(lower, None),
            )

# # Temperature diffs w.r.t. 1995-2014
# Future periods are 2021-2040, 2041-2060, 2081-2100. Values are 5th, 50th, 95th

# as temperatures are timebounds, we should weight first and last by 0.5

weight_20yr = np.ones(21)
weight_20yr[0] = 0.5
weight_20yr[-1] = 0.5

weight_51yr = np.ones(52)
weight_51yr[0] = 0.5
weight_51yr[-1] = 0.5

temp_model_19952014 = np.zeros((15, 3))
temp_model_18501900 = np.zeros((15, 3))

periodmap = {0: slice(271, 292), 1: slice(291, 312), 2: slice(331, 352)}
for irow in range(15):
    scenmap = irow // 3
    if scenmap == 4:
        scenmap = 7
    temp_model_19952014[irow, :] = np.percentile(
        np.average(
            f.temperature[periodmap[irow % 3], scenmap, :, 0],
            weights=weight_20yr,
            axis=0,
        )
        - np.average(
            f.temperature[245:266, scenmap, :, 0], weights=weight_20yr, axis=0
        ),
        (5, 50, 95),
    )
    temp_model_18501900[irow, :] = np.percentile(
        np.average(
            f.temperature[periodmap[irow % 3], scenmap, :, 0],
            weights=weight_20yr,
            axis=0,
        )
        - np.average(
            f.temperature[100:152, scenmap, :, 0], weights=weight_51yr, axis=0
        ),
        (5, 50, 95),
    )

print("Anomalies rel. 1995-2014:")
print((temp_model_19952014))
print()
print("Anomalies rel. 1850-1900:")
print((temp_model_18501900))
print()
print(
    "Methane forcing 2019:",
    np.percentile(
        f.forcing[269:271, scenarios.index("ssp245"), :, f.species.index("CH4")].mean(
            axis=0
        ),
        (5, 50, 95),
    ),
)
print(
    "Methane concentration 2019:",
    np.percentile(
        f.concentration[
            269:271, scenarios.index("ssp245"), :, f.species.index("CH4")
        ].mean(axis=0),
        (5, 50, 95),
    ),
)
print(
    "WMGHG forcing 2019:",
    np.percentile(
        (
            f.forcing[269:271, scenarios.index("ssp245")][
                ..., [f.species.index(name) for name in WMGHGS]
            ].sum(axis=-1)
        ).mean(axis=0),
        (5, 50, 95),
    ),
)


rcmip_concentration_file = pooch.retrieve(
    url=("doi:10.5281/zenodo.4589756/" "rcmip-concentrations-annual-means-v5-1-0.csv"),
    known_hash="md5:0d82c3c3cdd4dd632b2bb9449a5c315f",
)


def plot_forcing_diagnostics():
    """Energy imbalance and forcing components in one figure.

    The median of every SSP, and the 5-95% range of SSP2-4.5.
    """

    def forcing(*names):
        """Sum over the named species, (timebound, scenario, config)."""
        return f.forcing[..., [f.species.index(name) for name in names]].sum(axis=-1)

    # title, values, first year, last year
    panels = (
        ("TOA imbalance", f.toa_imbalance, 1950, 2100),
        ("Greenhouse gases", forcing(*WMGHGS), 1750, 2100),
        ("CO$_2$", forcing("CO2"), 1750, 2300),
        (
            "Aerosols",
            forcing("Aerosol-radiation interactions", "Aerosol-cloud interactions"),
            1750, 2100,
        ),
        ("Ozone", forcing("Ozone"), 1750, 2300),
        (
            "Particles on snow and ice",
            forcing("Light absorbing particles on snow and ice"),
            1750, 2100,
        ),
        (
            "Stratospheric water vapour",
            forcing("Stratospheric water vapour"), 1750, 2100,
        ),
        ("Land use", forcing("Land use"), 1750, 2100),
    )
    fig, ax = pl.subplots(2, 4, figsize=(18 / 2.54, 9 / 2.54))
    for axis, (title, values, first, last) in zip(ax.flat, panels):
        x = np.arange(first, last + 1)
        window = np.asarray(values[first - 1750 : last - 1750 + 1])
        data = window[:, scenarios.index("ssp245")]
        axis.fill_between(
            x,
            np.percentile(data, 5, axis=1),
            np.percentile(data, 95, axis=1),
            color=ar6_colors["ssp245"], alpha=0.3, lw=0,
        )
        for i, scenario in enumerate(scenarios):
            axis.plot(
                x, np.median(window[:, i], axis=1),
                color=ar6_colors[scenario], lw=0.8, label=scenario,
            )
        axis.axhline(0, color="k", ls=":", lw=0.5)
        axis.set_xlim(first, last)
        axis.set_title(title)
    ax[0, 0].set_ylabel("W m$^{-2}$")
    ax[1, 0].set_ylabel("W m$^{-2}$")
    # room for the legend under the panels
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.legend(
        *ax[0, 0].get_legend_handles_labels(),
        loc="lower center", ncol=4, frameon=False,
    )
    pl.savefig(f"{ROOT}/plots/forcing_diagnostics.png", dpi=300)
    pl.savefig(f"{ROOT}/plots/forcing_diagnostics.pdf")
    pl.close()


if plots:
    plot_forcing_diagnostics()

    co2_ssp585 = f.concentration[
        :, scenarios.index("ssp585"), :, f.species.index("CO2")
    ]

    pl.fill_between(
        np.arange(1750, 2302),
        np.percentile(co2_ssp585[:552], 5, axis=1),
        np.percentile(co2_ssp585[:552], 95, axis=1),
        color="k",
        alpha=0.3,
    )
    pl.plot(
        np.arange(1750, 2301),
        np.median(
            co2_ssp585[:551],
            axis=1,
        ),
        color="k",
    )
    pl.savefig(
        f"{ROOT}/plots/"
        "co2_concentration_ssp585.png"
    )
    pl.close()
