# Finding Whole Curves

Code and data for the paper

> **Finding Whole Curves for Automated Vehicles from Road-Map Vertices Alone**
> Yifan Xu, Zhixia Li, Heng Wei (University of Cincinnati), Guohui Zhang (University of Hawaiʻi at Mānoa) and Chenxi Liu (University of Utah).
> Submitted to *Transportation Research Part C: Emerging Technologies*.

The method reads the ordered vertices of a road map and nothing else. It measures the noise of each layer, finds bends as heading change points and returns two tiers of horizontal curves: **confirmed** curves, whose deflection interval excludes zero, and **potential** curves. Every mark carries its extent, turn direction, deflection and radius with intervals, and every road carries a status and a reason.

This repository lets you

1. run the method on your own road layer;
2. rerun the four published methods the paper compares with (Ai–Tsai, Bejleri, CurveFinder, ROCA);
3. score marks against reference curves with the paper's measures;
4. rebuild every table and figure of the paper from the shipped result tables.

## Install

Python 3.12 with the packages of `requirements.txt`:

```
python -m pip install -r requirements.txt
python -m pytest
```

The scripts find the package in `src/` by themselves; nothing has to be installed beyond the requirements. The tests take about half a minute.

## Run on your own layer

```
python scripts/run_layer.py roads.gpkg --out results/
python scripts/run_layer.py roads.csv --preset screening --safety
```

Input: polylines in a **projected coordinate system in metres**, one feature per road. Accepted formats are a GeoPackage layer, a GeoJSON file, ArcGIS query pages (a JSON file or a folder of them), a CSV with a `wkt` column, or a vertex table with the columns `road_id, x, y`. Name the identifier column with `--id-field` if it is not `road_id`.

Output, in the folder given by `--out`:

- `marks.csv`, one row per curve:

  | Column | Meaning |
  |---|---|
  | `road_id` | road of the mark |
  | `tier` | `confirmed` or `potential` |
  | `reason` | why the mark is in its tier: `passed the test`, `failed the test`, `promoted clear bend`, `non-digitized lineage`, `learned admission` or `learned promotion` |
  | `direction` | `left` or `right` |
  | `start_m`, `end_m`, `length_m` | extent in metres along the road's own vertices |
  | `deflection_deg`, `deflection_low_deg`, `deflection_high_deg` | deflection and its 95 % interval |
  | `radius_m`, `radius_low_m`, `radius_high_m` | radius and its interval |
  | `clearance` | distance of the deflection interval from zero, in standard errors |
  | `probability` | probability of the learned layer, for marks it admitted |
  | `group` | label shared by marks that form one connected group of curves |
  | `lineage_class` | how the road was drawn, as read from its vertices |
  | `wkt` | the mark as a line in the input coordinate system |

- `roads.csv`, one row per road: `status` is `statistical`, `empirical` or `not processed`; `reason` says why a road was not processed (`material_grid`, `noise_fit_unavailable`, `noise_fit_failed`, `too_few_vertices`, `angle_points_only`, `undetermined_lineage` or `no_path_for_<class>`). A road is not processed when its coordinates sit on a grid coarse enough to hide its bends or when the noise of its layer cannot be measured. The script prints a warning whenever that happens; no road is dropped silently.

Presets (Appendix D of the paper): `strict` returns confirmed curves that pass the bend test only; `default` returns both tiers; `screening` admits more potential curves for review. `--safety` keeps curves with radius at most 1,969 ft (600 m) and deflection at least 10°. All settings are listed as plain values in `config/settings.json`.

From Python:

```python
import sys; sys.path.insert(0, 'src')
from wholecurves import run_layer
from wholecurves.io import read_roads, write_marks

roads = read_roads('roads.gpkg')
result = run_layer(roads, preset='default')
write_marks(result, roads, 'marks.csv')
```

A run is deterministic: it uses one numerical thread and fixed seeds.

## Benchmarks

```
python scripts/run_benchmarks.py roads.gpkg --out results/ --state KY
python scripts/run_benchmarks.py roads.csv --methods ai_tsai roca --classifier roca_czech
```

`src/wholecurves/benchmarks/` holds our re-implementations of Ai–Tsai, Bejleri, CurveFinder and ROCA with the settings used in the paper; each module names the published source of every step. ROCA needs a trained classifier. Seven are shipped in `src/wholecurves/model/`: `roca_czech` (trained on the ROCA authors' training file), `roca_same_state_IA|KY|PA` (trained on development counties of that state) and `roca_held_out_IA|KY|PA` (trained on the two other states). `--train file.txt` trains one on a labelled vertex file instead.

## Scoring

```
python scripts/score.py results/marks.csv --expert data/inputs/czech/testing-data-vertices.txt
python scripts/score.py results/marks.csv --roads roads.gpkg --references references.csv
```

`src/wholecurves/scoring.py` implements the measures of Section 4.3: credit under the one-chord crossing rule, half coverage, precision, strict precision and false marks per mile, with the safety cut (radius at most 1,969 ft, deflection at least 10°) and the chord tolerance as options.

## Reproduce the paper

The result tables behind every number of the paper are in `data/results/`; `docs/DATA.md` describes each file and its columns.

```
python scripts/reproduce_tables.py --print
```

rebuilds Tables 1–3, B.2, B.3, C.1, C.2, E.2 and E.3 into `tables/`. The figures are drawn in R (4.3 or later; packages ggplot2, patchwork, dplyr, tidyr, jsonlite, RColorBrewer, sf and maps):

```
cd figures
Rscript fig3_results.R
```

Each script reads from `data/results/`, checks the numbers it draws against the values quoted in the paper and stops if one differs. Fig. 2 draws the full Czech test file when `scripts/download_inputs.py czech` has fetched it, and otherwise its 5 m outline.

To rerun the Czech test of Appendix E from the source files:

```
python scripts/download_inputs.py czech
python scripts/run_layer.py data/inputs/czech/testing-data-vertices.txt --id-field id --out results/czech
python scripts/score.py results/czech/marks.csv --expert data/inputs/czech/testing-data-vertices.txt
```

The last command reports 206 of 219 expert curves touched.

## Data sources

The input layers of the paper are public and are not redistributed here. `scripts/download_inputs.py` fetches them from their owners (Iowa DOT, Kentucky Transportation Cabinet, PennDOT, U.S. Census Bureau and the authors of ROCA); `docs/SOURCES.md` gives the service, query, terms note and checksum of each. `python scripts/download_inputs.py --probe` sends one small request to every source.

Our marks for the 286 counties are not shipped. To produce marks for a county, download its road layer and run `scripts/run_layer.py` on it; `docs/SOURCES.md` says what the paper's county layers add.

`demo/index.html` is a map of our marks for Snohomish County, Washington, with the same marks as `demo/Snohomish.csv` and `demo/Snohomish.gpkg`. Open it in a browser; the basemap needs an internet connection, the marks do not.

## Layout

```
src/wholecurves/              the method (pipeline.py is the entry point, map_check.py the check that decides which roads are processed)
src/wholecurves/benchmarks/   Ai–Tsai, Bejleri, CurveFinder, ROCA
src/wholecurves/scoring.py    the measures
src/wholecurves/model/        fitted files loaded at run time
config/settings.json          settings and presets as plain values
scripts/                      download_inputs, run_layer, run_benchmarks, score, reproduce_tables
figures/                      R scripts of Figs. 1–4, D.1 and the graphical abstract
data/results/                 result tables behind the paper
demo/                         Snohomish County demonstration
docs/                         DATA.md, SOURCES.md
tests/                        fast tests
```

## Software

Python 3.12, NumPy 2.4.4, SciPy 1.17.1, Shapely 2.2.0, scikit-learn 1.9.1, threadpoolctl 3.8.0. The fitted files in `src/wholecurves/model/` were written with these versions; load them with the same scikit-learn. They are Python pickles: load only the files shipped with this repository.

## Citation

Please cite the paper; `CITATION.cff` has the entry.

## Licences

Code: MIT (`LICENSE`). Data under `data/`: CC BY 4.0 (`LICENSE-DATA`).
