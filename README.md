# AK LSTM — Streamflow Transfer Learning for Alaska

LSTM-based streamflow prediction transferred to ungauged Alaska basins, using
regime- and attribute-based donor selection from the global CARAVAN dataset,
evaluated on the NHM Alaska geospatial fabric (HUC-19).

## Pipeline

| Notebook | Purpose |
|----------|---------|
| `01_study_domain`          | Define study domain from HUC regions + NHM hydrofabric |
| `02_gauge_inventory`       | USGS gauges (NWIS) + NWS/APRFC i-gages; provenance-clean |
| `03_hydrofabric_accumulation` | Upstream accumulation over every fabric node |
| `04_forcing_assembly`      | Basin-average ERA5-Land → CARAVAN format |
| `05_attributes`            | HydroATLAS + climate indices per node |
| `06_regime_classification` | Hydrologic regime assignment |
| `07_donor_selection`       | Weighted / Mahalanobis / k-means donor pools |
| `08_evaluation`            | Spatial k-fold, seed ensembles, transfer metrics |

## Setup

```bash
conda env create -f environment.yml
conda activate ak_lstm
```

All input/output paths are declared in `config/paths.yml`. Shared inputs
(NHM fabric, ERA5 forcing, CARAVAN) live in the group area and are read-only;
derived data is written under `data/` and is not tracked in git.

## Data availability

Shared input datasets reside on the University of Utah CHPC. Derived basin
lists, attributes, and trained model configs are reproducible from the
notebooks above.
