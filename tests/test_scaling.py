import numpy as np

from fair_calibrate.scaling import concentration_response, fit_emissions_scaling


def test_fit_recovers_known_scaling():
    emissions = np.linspace(1, 100, 50)
    observed = 30 + concentration_response(1.3 * (emissions - emissions[0]), 200, 88)
    scale = fit_emissions_scaling(emissions, observed, 30, 200, 88)
    np.testing.assert_allclose(scale, 1.3)
