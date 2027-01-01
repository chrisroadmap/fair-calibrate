"""Species of the calibration, shared by the scripts that run FaIR."""

from fair.io import read_properties

from fair_calibrate.paths import ROOT

SPECIES_CONFIGS_FILE = (
    f"{ROOT}/data/fair_parameters/"
    "species_configs_properties_landuse_forcing_irrigation.csv"
)
UNUSED_SPECIES = ["NOx aviation", "Contrails", "Halon-1202"]

# 1850 concentrations (CO2 in ppm, CH4 and N2O in ppb) that the 1pctCO2 runs, the
# 4xCO2 forcing conversion and the TCRE check start from. These differ from the 1850
# values in data/concentrations/ (the CMIP7 record)
IDEALISED_1850_CONCENTRATION = {
    "CO2": 284.3169988,
    "CH4": 808.2490285,
    "N2O": 273.021047,
}


def read_species():
    """Species used by the calibration, and their properties."""
    species, properties = read_properties(filename=SPECIES_CONFIGS_FILE)
    return [s for s in species if s not in UNUSED_SPECIES], properties


def minor_ghgs(species, properties):
    """Emissions-driven greenhouse gases other than CO2, CH4 and N2O."""
    main = ["co2", "co2 ffi", "co2 afolu", "ch4", "n2o"]
    return [
        s
        for s in species
        if properties[s]["greenhouse_gas"]
        and properties[s]["input_mode"] == "emissions"
        and properties[s]["type"] not in main
    ]
