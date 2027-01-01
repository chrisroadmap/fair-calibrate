import numpy as np
from fair.energy_balance_model import EnergyBalanceModel

from fair_calibrate.spinup import continue_forced, member_matrices, spin_up

CAPACITY = np.array([5.0, 20.0, 100.0])
TRANSFER = np.array([1.1, 1.6, 0.9])


def test_spin_up_matches_fair_energy_balance_model():
    forcing = np.sin(np.arange(200) / 7) - 0.2
    propagator, forcing_vector, _ = member_matrices(
        CAPACITY, TRANSFER, 1.2, 2.0, 0.5, 0.5
    )
    state = spin_up(propagator[None], forcing_vector[None], forcing[None])[0, 0]

    ebm = EnergyBalanceModel(
        CAPACITY, TRANSFER, deep_ocean_efficacy=1.2, gamma_autocorrelation=2.0
    )
    # EnergyBalanceModel.run steps from t to t+1 with the forcing at t
    ebm.add_forcing(np.append(forcing, 0), 1)
    ebm.run()
    np.testing.assert_allclose(state[1:], ebm.temperature[-1])


def test_stationary_covariance_matches_a_long_stochastic_run():
    _, _, covariance = member_matrices(CAPACITY, TRANSFER, 1.2, 2.0, 0.5, 0.5)
    ebm = EnergyBalanceModel(
        CAPACITY,
        TRANSFER,
        deep_ocean_efficacy=1.2,
        gamma_autocorrelation=2.0,
        sigma_eta=0.5,
        sigma_xi=0.5,
        stochastic_run=True,
        seed=1,
    )
    ebm.add_forcing(np.zeros(100_000), 1)
    # stochastic_d draws the whole series on every access, and EnergyBalanceModel.run
    # accesses it at every step, so step through one draw here instead
    noise, propagator = ebm.stochastic_d, ebm.eb_matrix_d
    state = np.zeros(4)
    surface = np.zeros(len(noise))
    for i, step in enumerate(noise):
        state = propagator @ state + step
        surface[i] = state[1]
    np.testing.assert_allclose(surface.std(), np.sqrt(covariance[1, 1]), rtol=0.05)


def test_continue_forced_matches_one_long_spin_up():
    forcing = np.sin(np.arange(120) / 7) - 0.2
    matrices = member_matrices(CAPACITY, TRANSFER, 1.2, 2.0, 0.5, 0.5)
    propagator, forcing_vector = matrices[0][None], matrices[1][None]
    start = spin_up(propagator, forcing_vector, forcing[None, :100])[0]

    surface = continue_forced(propagator, forcing_vector, start, forcing[100:, None])

    assert surface.shape == (20, 1)
    for i in (0, 19):
        state = spin_up(propagator, forcing_vector, forcing[None, : 101 + i])[0]
        np.testing.assert_allclose(surface[i], state[:, 1])
