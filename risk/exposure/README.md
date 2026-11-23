# Exposure Preparation Folder

This folder is organized so source geospatial data, the preparation notebook,
and the production OpenQuake exposure inputs remain separate.

## Layout

- `gpkg_inputs/`: source GeoPackage containing the Catania building footprint,
  attributes, and prepared exposure layers.
- `notebooks/`: the single exposure-preparation workflow,
  `exposure_prep.ipynb`.
- `oq_inputs/`: the canonical OpenQuake exposure model XML and building CSV used
  by all risk jobs.
- `Admin_units/`: cadastral and administrative-unit source tables and layers.
- `GEM/`: GEM exposure reference tables used during exposure preparation.

## Main Workflow

Open and run:

```text
notebooks/exposure_prep.ipynb
```

The notebook reads:

```text
gpkg_inputs/CT_Building_Footprint.gpkg
```

and writes the production exposure CSV to:

```text
oq_inputs/building_exposure.csv
```

`oq_inputs/exposure_model.xml` maps the CSV columns into the OpenQuake exposure
schema. Risk jobs should reference this XML; there is no second corrected OQ
input tree.

## Height Classification

The notebook classifies masonry buildings as:

- one or two storeys: `M_LR`;
- three to five storeys: `M_MR`.

Buildings above five storeys are assigned reinforced-concrete construction
before the floor-type classification.

The existing production CSV already contains the corrected two-storey
classification. Do not rerun the notebook merely to launch an OpenQuake job:
the notebook randomly samples construction type and should only be rerun when
deliberately regenerating the exposure.
