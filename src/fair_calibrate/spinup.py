"""State of the energy balance model in 1750, after a spin-up with natural forcing.

The model is linear and its internal variability Gaussian, so the state after a long
stochastic run is the state after the same run without noise, plus one draw from the
stationary distribution of the noise.
"""

import numpy as np
import pandas as pd
import scipy.linalg
from fair.energy_balance_model import EnergyBalanceModel

STATES_FILE = "calibrated_constrained_initial_states.csv"
# annual warming, 1750 onwards, that the gas cycles are calibrated against
WARMING_FILE = "historical_warming.csv"


def state_columns(n_layers):
    """The stochastic forcing state, then the layer temperatures."""
    return ["stochastic_forcing"] + [f"temperature[{i}]" for i in range(n_layers)]


def member_matrices(capacity, transfer, efficacy, gamma, sigma_eta, sigma_xi):
    """One-year propagator, forcing vector and stationary noise covariance.

    Built from FaIR's own energy balance model, for a timestep of one year.
    """
    ebm = EnergyBalanceModel(
        capacity,
        transfer,
        deep_ocean_efficacy=efficacy,
        gamma_autocorrelation=gamma,
        sigma_eta=sigma_eta,
        sigma_xi=sigma_xi,
    )
    # the noise of FaIR's stochastic_d, in continuous time
    q = np.zeros((ebm.n_matrix, ebm.n_matrix))
    q[0, 0] = sigma_eta**2
    q[1, 1] = (sigma_xi / capacity[0]) ** 2
    stationary = scipy.linalg.solve_continuous_lyapunov(ebm._eb_matrix(), -q)
    return ebm.eb_matrix_d, ebm.forcing_vector_d, (stationary + stationary.T) / 2


def spin_up(propagator, forcing_vector, forcing):
    """Forced state at the end of the forcing series, starting from zero.

    Each step is state = propagator @ state + forcing_vector * forcing, run in the
    eigenvectors of the propagator, where the boxes are independent.

    Parameters
    ----------
    propagator : array (n, k, k)
    forcing_vector : array (n, k)
    forcing : array (nf, nt), forcing series that are run separately. The response is
        linear, so the caller can scale and sum them per member

    Returns
    -------
    array (nf, n, k)
    """
    values, vectors = np.linalg.eig(propagator)
    drive = np.linalg.solve(vectors, forcing_vector[..., None])[..., 0]
    state = np.zeros((len(forcing), *drive.shape), dtype=drive.dtype)
    for t in range(forcing.shape[1]):
        state *= values
        state += forcing[:, t, None, None] * drive
    return np.einsum("nij,fnj->fni", vectors, state).real


def continue_forced(propagator, forcing_vector, state, forcing):
    """Surface temperature of each member as it runs on from a forced state.

    Parameters
    ----------
    propagator : array (n, k, k)
    forcing_vector : array (n, k)
    state : array (n, k)
        Forced state to start from.
    forcing : array (nt, n)
        Forcing of each member in the years after that state.

    Returns
    -------
    array (nt, n)
    """
    surface = np.zeros(forcing.shape)
    for t in range(len(forcing)):
        state = np.einsum("nij,nj->ni", propagator, state)
        state += forcing[t][:, None] * forcing_vector
        surface[t] = state[:, 1]
    return surface


def draw_states(forced, covariance, rng, n_layers):
    """Forced states plus one draw of the stationary noise, as a DataFrame."""
    values, vectors = np.linalg.eigh(covariance)
    root = vectors * np.sqrt(np.clip(values, 0, None))[:, None, :]
    noise = np.einsum("nij,nj->ni", root, rng.standard_normal(forced.shape))
    return pd.DataFrame(forced + noise, columns=state_columns(n_layers))


def set_initial_states(f, states):
    """Start a FAIR instance from these states, one row per config.

    Call after temperature has been initialised.
    """
    columns = state_columns(f.temperature.sizes["layer"])
    f.stochastic_forcing.data[0, ...] = states[columns[0]].values[None, :]
    f.temperature.data[0, ...] = states[columns[1:]].values[None, ...]
