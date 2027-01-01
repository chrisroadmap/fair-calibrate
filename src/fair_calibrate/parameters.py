# 1000000 prior members give about 5800 effective samples after reweighting
# Released calibrations are named "<label> <hash>", see create_zenodo_zip. Describe
# what the calibration is built on; no version numbers or years, which imply an order.
CALIBRATION_LABEL="cmip7-igcc"
PRIOR_SAMPLES=1000000
POSTERIOR_SAMPLES=841
# Ocean layers in the energy balance model, 2 or 3. Every step of the calibration
# follows this, from the Cummins fit to the constrained projections.
N_LAYERS=3
