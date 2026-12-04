# Input sources

The paper's inputs are public layers. They are not redistributed here; `scripts/download_inputs.py` fetches them from their owners with the requests below. Each owner's terms of use apply to the downloaded files; check them before you redistribute anything.

ArcGIS services are live layers. They are read 1,000 records at a time, ordered by `OBJECTID`, and their responses are not byte-stable, so no fixed checksum exists for them; the script records the SHA-256 of every response it stores in `data/inputs/manifest.json`. Static files are checked against the SHA-256 of the file used in the paper, and the script says so when a file has changed at the source.

## Road centerlines (the only input of every method)

| Layer | Owner | Service | Query | Coordinates requested | Checksum |
|---|---|---|---|---|---|
| Iowa road network | Iowa Department of Transportation | `https://gis.iowadot.gov/agshost/rest/services/RAMS/Road_Network/FeatureServer/0` | `COUNTY_NUMBER = <n> AND (ROUTEID LIKE 'C%' OR ROUTEID LIKE 'S%')`; fields `OBJECTID, ROUTEID, COUNTY_NUMBER, ROAD_SYSTEM, FROMMEASURE, TOMEASURE, STATE_ROUTE_NAME_1, SECONDARY_ROUTE_NAME_1, SURFACE_TYPE`; geometry with measures | EPSG:26975 (metres) | live layer, none |
| Kentucky state-route centerlines | Kentucky Transportation Cabinet | `https://kygisserver.ky.gov/arcgis/rest/services/WGS84WM_Services/Ky_State_Road_Speed_Limits_WGS84WM/MapServer/0` | `CNTY_NAME='<county>'`; fields `OBJECTID, RT_UNIQUE, BEGIN_MP, END_MP, CNTY_NAME, EXTRACT_DT`; geometry with measures | EPSG:3089 (US survey feet) | live layer, none |
| Pennsylvania state roads | Pennsylvania Department of Transportation | `https://gis.penndot.gov/arcgis/rest/services/opendata/roadwaysegments/MapServer/0` | `CTY_CODE = '<nn>'`; fields `OBJECTID, CTY_CODE, ST_RT_NO, SEG_NO, SEG_LNGTH_FEET, NLF_ID, NLF_CNTL_BGN, NLF_CNTL_END, CUM_OFFSET_BGN_T1, CUM_OFFSET_END_T1, ROUTE_DIR, DIR_IND` | EPSG:26918 (metres) | live layer, none |

Kentucky coordinates arrive in US survey feet; convert them to metres before running the method (multiply by 1200/3937).

## Reference curves (used for scoring only)

| Inventory | Owner | Source | Query or file | Checksum (SHA-256) |
|---|---|---|---|---|
| Pathway 2018–2019 horizontal curves | Iowa Department of Transportation | `https://gis.iowadot.gov/agshost/rest/services/RAMS/Pathway_2018_2019_Asset_Collection/MapServer/0` | `RouteId IN (<routes of the county>)`, all fields, EPSG:26975 | live layer, none |
| Highway Information System curve extract | Kentucky Transportation Cabinet | `https://transportation.ky.gov/Planning/Highway%20Information%20System%20Extracts/CU.zip` | whole file (36 MB) | `322b3820d1d9e188062e91114a70de81732f28d7fd99500f26f274677d2d1134` |
| Horizontal curve data measured by survey vehicle | Pennsylvania Department of Transportation | `https://www.pa.gov/content/dam/copapwp-pagov/en/penndot/documents/about-us/maintenanceactivities/documents/A-Fugro%20(Horizontal%20&%20Vertical%20Curves,Grade,Cross_Slope)%20Data.zip` | whole file (196 MB); the workbook `Horizontal Curve Data (Corrected).xlsx` inside it | `e6c85df82feff4f2a09b8feec5072005f9908bcd0a88216679fc3eb6d228f66b` |

## Rural scope

| Layer | Owner | Source | Checksum (SHA-256) |
|---|---|---|---|
| 2020 Census urban areas, TIGER/Line 2024 | U.S. Census Bureau | `https://www2.census.gov/geo/tiger/TIGER2024/UAC20/tl_2024_us_uac20.zip` (74 MB) | `efa943399ad65d81421167502732a0ee3774be663da499681b25e0b412cd81f9` |

TIGER/Line files are works of the U.S. government.

## Czech roads

| File | Owner | Source | Checksum (SHA-256) |
|---|---|---|---|
| `testing-data-vertices.txt`, 20 roads with 219 expert-marked curves | Authors of ROCA (Bíl et al., 2018) | `https://roca.cdvinfo.cz/files/testing-data-vertices.txt` | `3a7468b4546a8bd1785f0ff47619057287338854183c40eb9e0f8a91ad4a8b2f` |
| `training-data.txt`, 32 roads with 194 curves | Authors of ROCA | `https://roca.cdvinfo.cz/files/training-data.txt` | `ba12e8bfc8b43b3ee95f48b52cd4c8667e6d7373301ec47175aa016ddb5bb6cf` |

Both files are tab-separated vertex tables (road id, x, y, class) in S-JTSK (EPSG:5514); class 1 marks a curve vertex. `data/results/figure_2_czech_roads.csv` is an outline of the 20 test roads simplified to 5 m, kept only to draw the inset of Fig. 2a.

## Demonstration

The Snohomish County, Washington page in `demo/` was built from the county road layer of Snohomish County, the state routes of the Washington State Department of Transportation, the 2020 Census urban areas and the 2024 Highway Performance Monitoring System release of the U.S. Department of Transportation. The road lines drawn on the page remain subject to their owners' terms.

## What the paper's county layers add

In the paper's county layers the pieces of one road are joined by their route identifier, and scoring is confined to rural roads, as defined by the 2020 Census urban areas and by road type (Section 4.1). The method itself reads nothing but the ordered vertices of each road, so it runs on a downloaded layer as it is, one road per downloaded feature; to obtain marks on the paper's county layers, join the pieces of each route first.
