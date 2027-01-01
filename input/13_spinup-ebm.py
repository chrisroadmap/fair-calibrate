#!/usr/bin/env python
# coding: utf-8

"""Spin up each member's energy balance model to 1750 with solar and volcanic forcing.

Uses the sampled climate response and volcanic scaling and efficacy, so it runs after
08 and 12. The saved states are the initial conditions of the runs from 1750.

Also writes the annual warming that the CH4, CO2 and N2O calibrations run against,
relative to the zero-forcing state, as FaIR's temperature is. For 1750-1849 it is the
prior median of the response to solar and volcanic forcing. From 1850 it is the IGCC
observed record, shifted by the prior median of the 1850-1900 mean of that response.
"""

import numpy as np
import pandas as pd

from fair_calibrate.layers import (
    climate_response_file,
    get_n_layers,
    heat_capacity_columns,
    heat_transfer_columns,
)
from fair_calibrate.paths import ROOT
from fair_calibrate.spinup import (
    WARMING_FILE,
    continue_forced,
    draw_states,
    member_matrices,
    spin_up,
)

CHUNK = 100_000

print("Spinning up the energy balance models to 1750...")

n_layers = get_n_layers()
df_cr = pd.read_csv(f"{ROOT}/output/priors/" + climate_response_file(n_layers))
df_scaling = pd.read_csv(f"{ROOT}/output/priors/forcing_scaling.csv")
natural = pd.read_csv(
    f"{ROOT}/output/forcing/natural_forcing_timebounds.csv", index_col=0
)[["volcanic", "solar"]]
forcing = natural.loc[:1750]
# timebounds after 1750, as far as the end of 1900
onwards = natural.loc[1751:1901].values

# efficacy multiplies the forcing that the temperature responds to
weights = np.array(
    [
        df_scaling["Volcanic"] * df_scaling["volcanic_efficacy"],
        df_scaling["solar_amplitude"],
    ]
)
capacity = df_cr[heat_capacity_columns(n_layers)].values
transfer = df_cr[heat_transfer_columns(n_layers)].values
other = df_cr[["epsilon", "gamma", "sigma_eta", "sigma_xi"]].values

rng = np.random.default_rng(2718281)
states = []
# per member: annual warming in 1750-1849, and its 1850-1900 mean
early = np.zeros((100, len(df_cr)), dtype=np.float32)
level = np.zeros(len(df_cr))
for start in range(0, len(df_cr), CHUNK):
    rows = range(start, min(start + CHUNK, len(df_cr)))
    matrices = [member_matrices(capacity[i], transfer[i], *other[i]) for i in rows]
    propagator, forcing_vector, covariance = map(np.array, zip(*matrices))
    response = spin_up(propagator, forcing_vector, forcing.values.T)
    forced = np.einsum("fn,fnk->nk", weights[:, rows], response)
    states.append(draw_states(forced, covariance, rng, n_layers))

    surface = continue_forced(
        propagator, forcing_vector, forced, onwards @ weights[:, rows]
    )
    surface = np.vstack((forced[:, 1], surface))  # timebounds 1750-1901
    annual = 0.5 * (surface[:-1] + surface[1:])  # years 1750-1900
    early[:, rows] = annual[:100]
    level[rows] = annual[100:].mean(axis=0)
states = pd.concat(states, ignore_index=True)
states.to_csv(f"{ROOT}/output/priors/initial_states.csv", index=False)

low, median, high = np.percentile(states["temperature[0]"], [5, 50, 95])
print(f"  surface temperature in 1750: {median:.3f} [{low:.3f}, {high:.3f}] K")

gmst = pd.read_csv(f"{ROOT}/data/forcing/IGCC_GMST_1850-2024.csv", index_col=0)["gmst"]
gmst.index = np.floor(gmst.index).astype(int)
offset = np.median(level) - gmst.loc[1850:1900].mean()
warming = pd.concat(
    (
        pd.Series(np.median(early, axis=1), index=np.arange(1750, 1850)),
        gmst + offset,
    )
)
warming.rename_axis("year").rename("warming").to_csv(
    f"{ROOT}/output/priors/{WARMING_FILE}"
)
print(
    f"  warming relative to zero forcing: {warming[1750]:.3f} K in 1750, "
    f"{offset:.3f} K in 1850-1900"
)
