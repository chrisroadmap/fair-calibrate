"""Emissions scaling for gases with a constant lifetime."""

import numpy as np

MASS_ATMOSPHERE = 5.1352e18
MOLECULAR_WEIGHT_AIR = 28.97


def concentration_response(emissions, lifetime, molecular_weight):
    """Concentration at the end of each year from annual emissions, starting at zero.

    Emissions in Mt/yr give ppb; in kt/yr they give ppt.
    """
    per_concentration = (
        MASS_ATMOSPHERE / 1e18 * molecular_weight / MOLECULAR_WEIGHT_AIR
    )
    decay = np.exp(-1 / lifetime)
    burden = 0
    out = np.zeros(len(emissions))
    for i, emitted in enumerate(emissions):
        burden = emitted * lifetime * (1 - decay) + burden * decay
        out[i] = burden / per_concentration
    return out


def fit_emissions_scaling(
    emissions, observed, baseline_concentration, lifetime, molecular_weight
):
    """Least-squares constant scaling of emissions to match observed concentrations.

    The first year of emissions is the baseline that holds the concentration at
    baseline_concentration.
    """
    response = concentration_response(
        emissions - emissions[0], lifetime, molecular_weight
    )
    return np.dot(response, observed - baseline_concentration) / np.dot(
        response, response
    )
