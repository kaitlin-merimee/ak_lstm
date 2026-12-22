# AK LSTM: streamflow transfer learning for ungauged maritime Alaska

LSTM streamflow models trained on global catchments (Caravan and extensions) and transferred to
maritime Alaska, where few rivers are gauged. This is the working repository for Chapter 1 of
Kaitlin Meyer's dissertation (University of Utah) and a manuscript in preparation.
It is under active development; results are preliminary until published.

## Questions
1. How well does a globally trained LSTM predict flow in a region it has never seen (zero-shot)?
2. Does choosing donor basins (by flow regime, attributes, climate or data source) beat using all of
   them, or a random pool of the same size?
3. How much do Alaska's own gauges add, through fine-tuning on other rivers or on the target gauge?

## Layout
| Path | Contents |
|---|---|
| `notebooks/` | Data preparation and analysis, in numbered order |
| `src/` | Scripts for basin lists, attributes, configs, evaluation and figures |
| `configs/` | NeuralHydrology run configs and array manifests |
| `slurm/` | Batch scripts for the University of Utah CHPC clusters |
| `config/paths.yml` | Central registry of input and output paths |
| `data/basin_lists/`, `data/qc/` | Selected basin lists and the managed-basin filter |

### Notebooks
| Notebook | Purpose |
|---|---|
| `01_study_domain` | Maritime study domain from the NHM Alaska hydrofabric |
| `02_gauge_inventory` | Gauge inventory |
| `03_hydrofabric_delineation` | Basin delineation and drainage-area checks |
| `03b_field_gis_export`, `03c_swot_overpass_schedule` | Field planning |
| `04_forcing_data` | ERA5-Land forcing |
| `05_interior_ak_donor_dataset` | Interior Alaska donor basins |
| `06_alaska_dataset_formatting` | Alaska data in Caravan format |
| `07_pool_qc_basin_lists` | Donor-pool quality control and basin lists |
| `09_donor_selection_strategies` | Donor pools and size-matched random controls |
| `10_alaska_evaluation` | Evaluation at Alaska gauges |
| `11_finetune_ak` | Fine-tuning on Alaska gauges |
| `13_basin_filter_managed` | Filter for regulated and irrigated basins |

Main config generations: `configs/c3/` (current backbones) and `configs/donor_v4/` (current donor-pool
runs; `s42`, `s43` and `s44` are training seeds). Older folders are kept as a record of earlier experiments.

## Setup
```bash
conda env create -f environment.yml
conda activate ak_lstm
```
Models are trained with [NeuralHydrology](https://github.com/neuralhydrology/neuralhydrology).
Paths in `config/paths.yml` and the Slurm scripts are specific to CHPC and need editing elsewhere.

## Data
Forcing, streamflow, trained models and run outputs are too large for git and stay on CHPC.
Sources include Caravan, GRDC-Caravan, ERA5-Land, HydroATLAS, USGS NWIS and the NHM geospatial fabric.

## Acknowledgments
Funded through CIROH, with the Alaska-Pacific River Forecast Center as operational partner.
Parts of the code were drafted with AI assistance (Claude, Anthropic). The author is responsible for
the methods, results and conclusions.

Contact: Kaitlin Meyer, kaitlin.meyer@utah.edu
