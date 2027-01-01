"""CO2 carbon cycle priors: feedback coefficients and four-box impulse response.

Ported from the fair-carbon-feedbacks repository. r_u, r_T and the present-day iIRF100
are drawn jointly from a kernel density estimate of per-model CMIP6 fits (Leach et al.
2021 form), and r0 follows from them. The four-box shape is drawn separately from a
lognormal fit to the Joos et al. (2013) PD100 pulse responses. Members FaIR could not
use are redrawn.

input/17_co2-carbon-cycle.py weights these priors by how well
co2_concentration matches the observed record.

Cumulative uptake here is in PgC, as in the fits. FaIR works in GtCO2, so r_u is
converted before it is passed to FaIR.
"""

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

IIRF_COLUMNS = ["r0", "rU", "rT", "rA"]
PARTITION_COLUMNS = [f"partition_fraction{i}" for i in range(4)]
LIFETIME_COLUMNS = [f"unperturbed_lifetime{i}" for i in range(4)]
BOXES_FILE = "calibrated_constrained_carbon_boxes.csv"

HORIZON = 100.0
TAU_PERMANENT = 1.0e6  # yr, the permanently airborne box
G_PRESENT = 400.0  # PgC, assumed present-day cumulative sink, not from data
T_PRESENT = 1.0  # K, assumed present-day warming, not from data
# generous upper bounds on the state in a scenario run, to catch members that only
# overflow late on
G_HIGH = 2500.0  # PgC
T_HIGH = 6.0  # K
IIRF_MAX = 100.0  # FaIR's default

SHAPE_SEED = 42
FEEDBACK_SEED = 20260930
SIMPLEX_EPS = 1.0e-3
SHRINKAGE = 0.1


def _sample_shapes(fits, n, seed):
    """Partition fractions and lifetimes, box 0 permanent, then slowest first."""
    rows = []
    for _, fit in fits.iterrows():
        a = np.clip(
            fit[["a0", "a1", "a2", "a3"]].to_numpy(float), SIMPLEX_EPS, None
        )
        a = a / a.sum()
        # the ocean and land terms are drawn with the airborne ones, and not used
        rows.append(
            np.concatenate(
                [
                    np.log(a[1:] / a[0]),
                    np.log(fit[["tau1", "tau2", "tau3"]].to_numpy(float)),
                    fit[["c0", "c1", "c2"]].to_numpy(float),
                    np.log(fit[["tauF1", "tauF2"]].to_numpy(float)),
                ]
            )
        )
    x = np.array(rows)
    cov = np.cov(x, rowvar=False)
    cov = (1 - SHRINKAGE) * cov + SHRINKAGE * np.diag(np.diag(cov))
    draws = np.random.default_rng(seed).multivariate_normal(x.mean(axis=0), cov, size=n)
    a = np.exp(np.column_stack([np.zeros(n), draws[:, :3]]))
    a = a / a.sum(axis=1, keepdims=True)
    tau = np.exp(draws[:, 3:6])
    order = np.argsort(tau, axis=1)[:, ::-1]
    a[:, 1:] = np.take_along_axis(a[:, 1:], order, axis=1)
    tau = np.take_along_axis(tau, order, axis=1)
    return a, np.column_stack([np.full(n, TAU_PERMANENT), tau])


def present_day_iirf(r0, r_u, r_t):
    """iIRF100 (yr) at the reference present-day state, with r_u per PgC."""
    return r0 + r_u * G_PRESENT + r_t * T_PRESENT


def _draw(per_model, fits, n, shape_seed, feedback_seed):
    """n members in PgC units."""
    a, tau = _sample_shapes(fits, n, shape_seed)
    x = np.array(
        [
            [
                np.log(v["r_u"]),
                v["r_T"],
                present_day_iirf(v["r0"], v["r_u"], v["r_T"]),
            ]
            for v in per_model.values()
        ]
    )
    feedbacks = gaussian_kde(x.T).resample(
        n, seed=np.random.default_rng(feedback_seed)
    )
    r_u, r_t, present = np.exp(feedbacks[0]), feedbacks[1], feedbacks[2]
    r0 = present - present_day_iirf(0, r_u, r_t)
    out = pd.DataFrame({"r0": r0, "rU": r_u, "rT": r_t, "rA": 0.0})
    out[PARTITION_COLUMNS] = a
    out[LIFETIME_COLUMNS] = tau
    return out


def _g0_g1(partition_fraction, lifetime):
    """g0 and g1 as FaIR's calculate_g defines them, one value per member."""
    a, tau = partition_fraction, lifetime
    g1 = np.sum(a * tau * (1 - (1 + HORIZON / tau) * np.exp(-HORIZON / tau)), axis=1)
    g0 = np.exp(-np.sum(a * tau * (1 - np.exp(-HORIZON / tau)), axis=1) / g1)
    return g0, g1


def _unusable(members):
    """True where r0 is not positive, or FaIR's alpha is not a positive number.

    FaIR silently sets a NaN alpha to 1, so such a member would run with the wrong
    carbon cycle.
    """
    a = members[PARTITION_COLUMNS].to_numpy(float)
    tau = members[LIFETIME_COLUMNS].to_numpy(float)
    g0, g1 = _g0_g1(a, tau)
    r0, r_u, r_t = (members[c].to_numpy(float) for c in ["r0", "rU", "rT"])
    bad = r0 <= 0
    for iirf in [
        r0,
        r0 + np.minimum(r_t, 0) * T_HIGH,
        r0 + r_u * G_HIGH + r_t * T_HIGH,
    ]:
        with np.errstate(all="ignore"):
            alpha = g0 * np.exp(np.minimum(iirf, IIRF_MAX) / g1)
        bad = bad | ~np.isfinite(alpha) | (alpha <= 0)
    return bad


def sample_carbon_cycle(per_model, fits, n, gtco2_per_pgc):
    """n usable members, with r_u per GtCO2 as FaIR needs it.

    Parameters
    ----------
    per_model : dict of {model: {"r0": float, "r_u": float, "r_T": float}},
        with r_u in yr/PgC
    fits : DataFrame of pulse-response fits, one row per model
    n : number of members
    gtco2_per_pgc : float
    """
    members = _draw(per_model, fits, n, SHAPE_SEED, FEEDBACK_SEED)
    slots = np.flatnonzero(_unusable(members))
    print(f"Redrawing {len(slots)} carbon cycle members that FaIR could not use")
    round_no = 0
    while len(slots):
        new = _draw(
            per_model,
            fits,
            max(3 * len(slots), 1000),
            SHAPE_SEED + 1000 * (round_no + 1),
            FEEDBACK_SEED + 1000 * (round_no + 1),
        )
        new = new.loc[~_unusable(new)].iloc[: len(slots)]
        members.iloc[slots[: len(new)]] = new.to_numpy()
        slots = slots[len(new) :]
        round_no += 1
    members["rU"] = members["rU"] / gtco2_per_pgc
    return members


def box_config(df, rows):
    """Box entries of a run configuration for the given row labels."""
    return {
        "partition_fraction": df.loc[rows, PARTITION_COLUMNS].values,
        "unperturbed_lifetime_co2": df.loc[rows, LIFETIME_COLUMNS].values,
    }


def set_boxes(f, partition_fraction, unperturbed_lifetime):
    """Set the four CO2 boxes of a FAIR instance, one row per config.

    FaIR does not recompute g0 and g1 when the boxes change, so they are set too.
    """
    co2 = dict(specie="CO2")
    f.species_configs["partition_fraction"].loc[co2] = partition_fraction
    f.species_configs["unperturbed_lifetime"].loc[co2] = unperturbed_lifetime
    g0, g1 = _g0_g1(partition_fraction, unperturbed_lifetime)
    f.species_configs["g0"].loc[co2] = g0
    f.species_configs["g1"].loc[co2] = g1


def co2_concentration(
    members,
    emissions,
    temperature,
    concentration_per_emission,
    iirf_max=IIRF_MAX,
):
    """Annual-mean CO2 concentration of each member, as FaIR computes it.

    The temperature is prescribed, so no climate model is needed.

    Parameters
    ----------
    members : DataFrame with IIRF_COLUMNS (rU per GtCO2), PARTITION_COLUMNS,
        LIFETIME_COLUMNS and co2_concentration (the 1750 value, ppm)
    emissions : array (nt,), total CO2 emissions in GtCO2 / yr, from 1750
    temperature : array (nt,), warming in K at the start of each year
    concentration_per_emission : float, ppm per GtCO2

    Returns
    -------
    array (n, nt), the mean of the two timebounds that bound each year
    """
    a = members[PARTITION_COLUMNS].to_numpy(float)
    tau = members[LIFETIME_COLUMNS].to_numpy(float)
    g0, g1 = _g0_g1(a, tau)
    r0, r_u, r_t, r_a = (members[c].to_numpy(float) for c in IIRF_COLUMNS)
    initial = members["co2_concentration"].to_numpy(float)

    boxes = np.zeros(a.shape)
    airborne = np.zeros(len(members))
    cumulative = 0.0
    bound = np.zeros((len(members), len(emissions) + 1))
    bound[:, 0] = initial
    for i, emission in enumerate(emissions):
        iirf = (
            r0
            + r_u * (cumulative - airborne)
            + r_t * temperature[i]
            + r_a * airborne
        )
        alpha = g0 * np.exp(np.minimum(iirf, iirf_max) / g1)
        decay_rate = 1 / (alpha[:, None] * tau)
        boxes = a * emission / decay_rate * -np.expm1(-decay_rate) + boxes * np.exp(
            -decay_rate
        )
        airborne = boxes.sum(axis=1)
        cumulative += emission
        bound[:, i + 1] = initial + concentration_per_emission * airborne
    return (bound[:, :-1] + bound[:, 1:]) / 2
