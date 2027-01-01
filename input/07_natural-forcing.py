#!/usr/bin/env python
# coding: utf-8

"""Solar and volcanic forcing on fair timebounds, from 6754 BCE to 2501.

Both are the Indicators of Global Climate Change (IGCC) series up to 2025, zeroed on
their long-term pre-industrial means, so that the spin-up before 1750
(13_spinup-ebm.py) joins the historical run. IGCC gives annual means at
mid-year; they are shifted six months forward onto the timebounds, so timebound t holds
the mean of year t-1. See data/README.md for what follows 2025.
"""

import os

import numpy as np
import pandas as pd
import pooch
from dotenv import load_dotenv
from netCDF4 import Dataset

from fair_calibrate.paths import ROOT

load_dotenv()
datadir = os.getenv("DATADIR")

print("Making solar and volcanic forcing time series...")

# include the Hunga stratospheric water vapour in the volcanic forcing
INCLUDE_H2O = False
FIRST, IGCC_LAST, END = -6753, 2026, 2501  # timebounds
RAMP_YEARS = 10  # volcanic forcing returns to zero over this many years

IGCC = (
    "https://raw.githubusercontent.com/ClimateIndicator/forcing-timeseries/v6.4.2/"
    "output/"
)
volcanic_file = pooch.retrieve(
    url=IGCC + "volcanic_sAOD_ERF_annual.csv",
    known_hash="18adfa67c1e76f4ed495861c522363b4dbf243eb1eeed029f5affef81bed136f",
    path=datadir,
)
solar_file = pooch.retrieve(
    url=IGCC + "solar_tsi_erf.csv",
    known_hash="3739f6c887199ca72cf88add898afef08deadd89e52ce9ec669046e8cdc01f76",
    path=datadir,
)


def on_timebounds(series):
    """Annual means indexed by year, moved to the timebound at the end of the year."""
    series = series.copy()
    series.index = series.index + 1
    return series.loc[FIRST:IGCC_LAST]


df_volcanic = pd.read_csv(volcanic_file)
df_volcanic.index = np.floor(df_volcanic["year"]).astype(int)
volcanic = on_timebounds(
    df_volcanic["volcanic_ERF" if INCLUDE_H2O else "ERF_sulfate"]
)
solar = on_timebounds(pd.read_csv(solar_file, index_col="Year")["erf"])
for series in (volcanic, solar):
    assert np.array_equal(series.index, np.arange(FIRST, IGCC_LAST + 1))
    assert series.notna().all()

# After IGCC ends. Volcanic: linearly to zero, the long-term mean
future = np.arange(IGCC_LAST + 1, END + 1)
volcanic_future = volcanic.loc[IGCC_LAST] * np.clip(
    1 - (future - IGCC_LAST) / RAMP_YEARS, 0, 1
)


# Solar: CMIP7, moved onto the IGCC zero using the mean difference over 1851-2024
def annual_tsi(url, known_hash):
    path = pooch.retrieve(url=url, known_hash=known_hash, path=datadir)
    with Dataset(path) as nc:
        tsi = nc.variables["tsi"][:]
        days = np.diff(nc.variables["time_bnds"][:], axis=1).squeeze()
    return np.array(
        [
            np.average(tsi[i : i + 12], weights=days[i : i + 12])
            for i in range(0, len(tsi), 12)
        ]
    )


ESGF = "https://esgf-node.ornl.gov/thredds/fileServer/user_pub_work/input4MIPs/CMIP7/"
tsi_historical = annual_tsi(
    ESGF + "CMIP/SOLARIS-HEPPA/SOLARIS-HEPPA-CMIP-4-6/atmos/mon/multiple/gn/v20250219/"
    "multiple_input4MIPs_solar_CMIP_SOLARIS-HEPPA-CMIP-4-6_gn_185001-202312.nc",
    "536498e442ed4c279ce91eeecabf1908a25142b3dc9a2d0825eb1121886b4581",
)
tsi_future = annual_tsi(
    ESGF + "ScenarioMIP/SOLARIS-HEPPA/SOLARIS-HEPPA-ScenarioMIP-4-6/atmos/mon/multiple/"
    "gn/v20260115/multiple_input4MIPs_solar_ScenarioMIP_SOLARIS-HEPPA-ScenarioMIP-4-6"
    "_gn_202201-229912.nc",
    "146e68a842295d840c036807f5de751acda2d3e561c7f00dbf502c35516b782d",
)
tsi = np.concatenate((tsi_historical, tsi_future[2:]))  # 1850-2299
# 0.72 is the tropospheric adjustment (AR6 WG1 chapter 7)
cmip7 = (tsi - tsi[:170].mean()) * 0.25 * 0.71 * 0.72
cmip7 = pd.Series(cmip7, index=np.arange(1851, 1851 + len(cmip7)))
cmip7 = cmip7.reindex(np.arange(1851, END + 1), fill_value=0)
offset = (solar.loc[1851:2024] - cmip7.loc[1851:2024]).mean()
solar_future = cmip7.loc[future] + offset

df_out = pd.DataFrame(
    {
        "solar": np.concatenate((solar, solar_future)),
        "volcanic": np.concatenate((volcanic, volcanic_future)),
    },
    index=pd.Index(np.arange(FIRST, END + 1), name="year"),
)
os.makedirs(f"{ROOT}/output/forcing/", exist_ok=True)
df_out.to_csv(f"{ROOT}/output/forcing/natural_forcing_timebounds.csv")
print(
    f"  volcanic in 2026 {volcanic.loc[IGCC_LAST]:.3f} W/m2, "
    f"solar offset from CMIP7 {offset:.3f} W/m2"
)
