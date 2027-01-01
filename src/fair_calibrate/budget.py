"""Gases that FaIR budgets from zero concentration, with natural emissions."""

# CH4 and N2O have concentration_offset = 0: their gas box holds the whole burden
BUDGET_SPECIES = ["CH4", "N2O"]


def initialise_budget(f):
    """Set the initial burden of the budgeted gases to that of baseline_concentration.

    Call after the species configs are filled and airborne_emissions is initialised.
    """
    for specie in BUDGET_SPECIES:
        index = f.species.index(specie)
        burden = (
            f.species_configs["baseline_concentration"].data[:, index]
            / f.species_configs["concentration_per_emission"].data[index]
        )
        f.airborne_emissions.data[0, :, :, index] = burden
        f.gas_partitions.data[:, :, index, :] = 0
        f.gas_partitions.data[:, :, index, 0] = burden
