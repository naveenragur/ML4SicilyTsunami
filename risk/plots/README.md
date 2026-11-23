# Plotting workspace

The plotting workspace separates editable sources and inputs from generated
figures:

- `notebooks/`: exploratory hazard, risk, exposure, and PyGMT map notebooks;
- `scripts/`: reusable non-notebook plotting programs;
- `inputs/`: small plotting-only input tables;
- `styles/`: GMT colour palette tables;
- `outputs/exposure_maps/`: exposure and vulnerability figures;
- `outputs/hazard_comparison/`: emulator-versus-simulation hazard figures;
- `outputs/risk_comparison/`: emulator-versus-simulation risk figures;
- `outputs/risk_maps/`: spatial AAL and PML figures.
- `outputs/vulnerability/`: vulnerability-function figures.

The notebooks use the repository paths above for inputs and outputs. Matplotlib
cache files are written to `/tmp/ml4sicily-plots-matplotlib` and should not be
stored in this directory.

The 3D Catania building script is intentionally independent of the notebooks:

```bash
python plots/scripts/plot_catania_3d_elevation_buildings_fast.py --help
```

Existing figures were moved without regeneration. Notebooks retain their saved
outputs and execution history; only their filesystem references were updated.
