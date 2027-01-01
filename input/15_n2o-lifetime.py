#!/usr/bin/env python
# coding: utf-8

"""Sample the N2O lifetime, feedback, 1750 concentration and emissions_scaling.

N2O is budgeted from zero concentration. The natural emissions are those that, with the
1750 anthropogenic emissions, hold the 1750 concentration steady. They stay constant: the
temperature sensitivity of the natural emissions is set to zero (see data/README.md).
The lifetime falls as the burden grows, as FaIR does it. Anthropogenic emissions are
multiplied by emissions_scaling, which FaIR applies as a species config. As for CH4
(14_methane-lifetime-multispecies.py), the priors are combined with the fit to the
observed concentrations, and each ensemble member draws from the posterior.
"""

import os

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd
import scipy.optimize
import scipy.stats
from dotenv import load_dotenv

from fair_calibrate.parameters import PRIOR_SAMPLES
from fair_calibrate.paths import ROOT

load_dotenv()

plots = os.getenv("PLOTS", "False").lower() in ("true", "1", "t")

print("Sampling N2O lifetime and natural emissions...")

years = np.arange(1750, 2024)
mass_atmosphere = 5.1352e18
molecular_weight_air = 28.97
mt_per_ppb = mass_atmosphere / 1e18 * 44.013 / molecular_weight_air

df_emissions = pd.read_csv(f"{ROOT}/output/emissions/ssps_harmonized_1750-2499.csv")
emissions = df_emissions.loc[
    (df_emissions["variable"] == "N2O") & (df_emissions["scenario"] == "ssp245"),
    "1750":"2023",
].values.squeeze()
df_conc = pd.read_csv(
    f"{ROOT}/data/concentrations/ghg_concentrations_1750-2023_cmip7.csv"
)
obs = df_conc.loc[df_conc["variable"] == "N2O", "1750":"2023"].values.squeeze()

# the burden sensitivity is defined at this concentration
reference_conc = 270.1

names = ["lifetime", "burden_sensitivity", "N2O_1750", "emissions_scaling"]
# lifetime (yr): preindustrial 123, with the 9 yr uncertainty on the present-day
#   estimate read as one standard deviation (Prather et al. 2015)
# burden_sensitivity, dln(lifetime)/dln(burden): Prather et al. 2015
# N2O_1750 (ppb): AR6 WG1 Annex III, 270.1 +/- 6.0 (5-95%)
# emissions_scaling: centred on the inventory; the width is a judgement
prior_mean = np.array([123, -0.065, 270.1, 1.0])
prior_sd = np.array([9, 0.010, 6.0 / scipy.stats.norm.ppf(0.95), 0.3])
# a positive lifetime, and no burden feedback of the wrong sign
lower = np.array([50, -0.2, 250, 0.2])
upper = np.array([200, 0, 290, 3.0])


def lifetime_parameters(theta):
    """FaIR's iirf parameters for lifetimes and feedbacks theta, shape (n, 4)."""
    lifetime = theta[:, 0]
    x = 100 / lifetime
    iirf_0 = lifetime * (1 - np.exp(-x))
    g1 = lifetime * (1 - (1 + x) * np.exp(-x))
    g0 = np.exp(-iirf_0 / g1)
    iirf_airborne = theta[:, 1] * g1 / (reference_conc * mt_per_ppb)
    return iirf_0, g0, g1, iirf_airborne


def natural_1750(theta):
    """Natural emissions, Mt N2O / yr, that hold the 1750 concentration steady."""
    return theta[:, 2] * mt_per_ppb / theta[:, 0] - theta[:, 3] * emissions[0]


def model_conc(theta):
    """N2O concentration, shape (n, 274)."""
    _, _, g1, iirf_airborne = lifetime_parameters(theta)
    natural = natural_1750(theta)
    burden_1750 = theta[:, 2] * mt_per_ppb
    burden = burden_1750.copy()
    conc = np.zeros((len(theta), len(years)))
    for i in range(len(years)):
        alpha = np.exp(iirf_airborne * (burden - burden_1750) / g1)
        effective = alpha * theta[:, 0]
        decay = np.exp(-1 / effective)
        source = theta[:, 3] * emissions[i] + natural
        burden = source * effective * (1 - decay) + burden * decay
        conc[:, i] = burden / mt_per_ppb
    return conc


# as for CH4: the misfit is strongly autocorrelated, so the record counts as far fewer
# independent observations (the record length over a 36-year decorrelation time)
n_eff = 7.7


def weighted_residuals(x, sigma):
    data = model_conc(x[None, :])[0] - obs
    return np.concatenate(
        (data / sigma * np.sqrt(n_eff / len(data)), (x - prior_mean) / prior_sd)
    )


x_map = prior_mean.copy()
sigma = 5.0
for _ in range(10):
    solution = scipy.optimize.least_squares(
        weighted_residuals,
        x_map,
        bounds=(lower, upper),
        x_scale=prior_sd,
        args=(sigma,),
    )
    x_map = solution.x
    sigma = np.sqrt(np.mean((model_conc(x_map[None, :])[0] - obs) ** 2))
print(f"Best fit RMSE: {sigma:.1f} ppb")
for name, value in zip(names, x_map):
    print(f"  {name}: {value:.4f}")


def log_posterior(theta):
    inside = np.all((theta >= lower) & (theta <= upper), axis=1)
    out = np.full(len(theta), -np.inf)
    mse = np.mean((model_conc(theta[inside]) - obs) ** 2, axis=1)
    out[inside] = -0.5 * n_eff * mse / sigma**2 - 0.5 * np.sum(
        ((theta[inside] - prior_mean) / prior_sd) ** 2, axis=1
    )
    return out


# Random-walk Metropolis, many chains advanced together, proposal from the curvature at
# the best fit.
rng = np.random.default_rng(6172)
covariance = np.linalg.inv(solution.jac.T @ solution.jac)
step = np.linalg.cholesky(covariance) * 2.38 / np.sqrt(len(names))
n_chains, n_burn, n_keep, thin = 1000, 2000, 40, 100
chain = np.clip(
    x_map + rng.standard_normal((n_chains, len(names))) @ step.T, lower, upper
)
logp = log_posterior(chain)
kept = []
for iteration in range(n_burn + n_keep * thin):
    proposal = chain + rng.standard_normal(chain.shape) @ step.T
    logp_proposal = log_posterior(proposal)
    accept = np.log(rng.random(n_chains)) < logp_proposal - logp
    chain[accept] = proposal[accept]
    logp[accept] = logp_proposal[accept]
    if iteration >= n_burn and (iteration - n_burn + 1) % thin == 0:
        kept.append(chain.copy())
kept = np.array(kept)  # (n_keep, n_chains, parameters)

# Gelman-Rubin statistic
within = kept.var(axis=0, ddof=1).mean(axis=0)
between = n_keep * kept.mean(axis=0).var(axis=0, ddof=1)
rhat = np.sqrt(((n_keep - 1) / n_keep * within + between / n_keep) / within)
print(f"Max R-hat {rhat.max():.3f}")
posterior = kept.reshape(-1, len(names))
for name, column in zip(names, posterior.T):
    low, median, high = np.percentile(column, [5, 50, 95])
    print(f"  {name}: {median:.4f} [{low:.4f}, {high:.4f}]")


def to_fair(theta):
    """Parameters as FaIR takes them."""
    iirf_0, g0, g1, iirf_airborne = lifetime_parameters(theta)
    return pd.DataFrame(
        {
            "lifetime": theta[:, 0],
            "iirf_0": iirf_0,
            "g0": g0,
            "g1": g1,
            "iirf_airborne": iirf_airborne,
            "temperature_sensitivity": 0.0,
            "n2o_concentration": theta[:, 2],
            "emissions_scaling": theta[:, 3],
            "natural_emissions": natural_1750(theta),
        }
    )


os.makedirs(f"{ROOT}/output/calibrations/", exist_ok=True)
os.makedirs(f"{ROOT}/output/priors/", exist_ok=True)
to_fair(x_map[None, :]).rename(index={0: "historical_best"}).to_csv(
    f"{ROOT}/output/calibrations/N2O_lifetime.csv"
)
to_fair(posterior[rng.integers(len(posterior), size=PRIOR_SAMPLES)]).to_csv(
    f"{ROOT}/output/priors/n2o_lifetime.csv", index=False
)

if plots:
    os.makedirs(f"{ROOT}/plots", exist_ok=True)
    pl.style.use(f"{ROOT}/defaults.mplstyle")
    conc = model_conc(posterior[rng.integers(len(posterior), size=5000)])
    low5, low16, median, high84, high95 = np.percentile(conc, [5, 16, 50, 84, 95], 0)

    fig, ax = pl.subplots(2, 3, figsize=(18 / 2.54, 11 / 2.54))
    ax[0, 0].fill_between(years, low5, high95, color="#003466", alpha=0.2, lw=0)
    ax[0, 0].fill_between(years, low16, high84, color="#003466", alpha=0.4, lw=0)
    ax[0, 0].plot(years, median, color="#003466", lw=1, label="Sampled")
    ax[0, 0].plot(years, obs, color="k", lw=1, label="Observations")
    ax[0, 0].set_title("N$_2$O concentration (ppb)")
    ax[0, 0].set_xlim(1750, 2025)
    ax[0, 0].legend(frameon=False)
    titles = [
        "Lifetime (yr)",
        "Burden sensitivity",
        "1750 concentration (ppb)",
        "Emissions scaling",
    ]
    for axis, column, mean, sd, title in zip(
        ax.flat[1:], posterior.T, prior_mean, prior_sd, titles
    ):
        x = np.linspace(mean - 4 * sd, mean + 4 * sd, 200)
        axis.plot(x, scipy.stats.norm.pdf(x, mean, sd), color="0.5", label="Prior")
        axis.hist(column, bins=50, density=True, color="#003466", label="Posterior")
        axis.set_title(title)
        axis.set_yticks([])
    ax[0, 1].legend(frameon=False)
    ax[1, 2].axis("off")
    fig.tight_layout()
    pl.savefig(f"{ROOT}/plots/n2o_prior_samples.png", dpi=300)
    pl.savefig(f"{ROOT}/plots/n2o_prior_samples.pdf")
    pl.close()
