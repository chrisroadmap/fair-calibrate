# NMVOC speciation for the CO / NMVOC split of the methane lifetime term

Used by `input/14_methane-lifetime-multispecies.py`, which shares the
AerChemMIP CO + NMVOC lifetime term between the two by moles emitted.

`nmvoc_speciation.csv`:

- `industrial_wt_percent`, `biomass_burning_wt_percent`: IPCC TAR WG1 Chapter 4,
  Table 4.7(b) (210 and 42 Tg(VOC)/yr).
- `molar_mass` (g/mol) and `representative_species`: choices made here, averaging
  isomers or homologues into one molar mass per group.
- Groups with no molar mass take the mean of the others.
