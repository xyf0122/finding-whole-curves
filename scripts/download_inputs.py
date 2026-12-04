"""Download the public input layers of the paper. Inputs are not redistributed with this repository.

    python scripts/download_inputs.py czech
    python scripts/download_inputs.py iowa --county-number 1
    python scripts/download_inputs.py kentucky --county Martin
    python scripts/download_inputs.py pennsylvania --county-code 12
    python scripts/download_inputs.py census
    python scripts/download_inputs.py --probe        one small request per source

Files are written under data/inputs/ with a manifest of what was fetched.
The two Czech files, the Kentucky curve extract, the Pennsylvania curve data
and the Census file are static files and are checked against the SHA-256
recorded when the paper's runs were made. The
ArcGIS services are live layers: their responses are not byte-stable, so each
response is recorded with its own SHA-256 instead. docs/SOURCES.md lists the
owner, terms and query of every source.
"""
from pathlib import Path
import argparse, hashlib, json, sys, time, urllib.parse, urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/inputs'
PAGE = 1000
IOWA_ROADS = 'https://gis.iowadot.gov/agshost/rest/services/RAMS/Road_Network/FeatureServer/0/query'
IOWA_CURVES = 'https://gis.iowadot.gov/agshost/rest/services/RAMS/Pathway_2018_2019_Asset_Collection/MapServer/0/query'
KENTUCKY_ROADS = 'https://kygisserver.ky.gov/arcgis/rest/services/WGS84WM_Services/Ky_State_Road_Speed_Limits_WGS84WM/MapServer/0/query'
KENTUCKY_CURVES = 'https://transportation.ky.gov/Planning/Highway%20Information%20System%20Extracts/CU.zip'
PENNSYLVANIA_ROADS = 'https://gis.penndot.gov/arcgis/rest/services/opendata/roadwaysegments/MapServer/0/query'
PENNSYLVANIA_CURVES = ('https://www.pa.gov/content/dam/copapwp-pagov/en/penndot/documents/about-us/maintenanceactivities/documents/'
                       'A-Fugro%20(Horizontal%20&%20Vertical%20Curves,Grade,Cross_Slope)%20Data.zip')
PENNSYLVANIA_CURVES_SHA256 = 'e6c85df82feff4f2a09b8feec5072005f9908bcd0a88216679fc3eb6d228f66b'
CENSUS_URBAN = 'https://www2.census.gov/geo/tiger/TIGER2024/UAC20/tl_2024_us_uac20.zip'
CENSUS_URBAN_SHA256 = 'efa943399ad65d81421167502732a0ee3774be663da499681b25e0b412cd81f9'
CZECH = {'training-data.txt': ('https://roca.cdvinfo.cz/files/training-data.txt',
                               'ba12e8bfc8b43b3ee95f48b52cd4c8667e6d7373301ec47175aa016ddb5bb6cf'),
         'testing-data-vertices.txt': ('https://roca.cdvinfo.cz/files/testing-data-vertices.txt',
                                       '3a7468b4546a8bd1785f0ff47619057287338854183c40eb9e0f8a91ad4a8b2f')}
KENTUCKY_CURVES_SHA256 = '322b3820d1d9e188062e91114a70de81732f28d7fd99500f26f274677d2d1134'
IOWA_FIELDS = 'OBJECTID,ROUTEID,COUNTY_NUMBER,ROAD_SYSTEM,FROMMEASURE,TOMEASURE,STATE_ROUTE_NAME_1,SECONDARY_ROUTE_NAME_1,SURFACE_TYPE'
KENTUCKY_FIELDS = 'OBJECTID,RT_UNIQUE,BEGIN_MP,END_MP,CNTY_NAME,EXTRACT_DT'
PENNSYLVANIA_FIELDS = ('OBJECTID,CTY_CODE,ST_RT_NO,SEG_NO,SEG_LNGTH_FEET,NLF_ID,NLF_CNTL_BGN,NLF_CNTL_END,CUM_OFFSET_BGN_T1,'
                       'CUM_OFFSET_END_T1,ROUTE_DIR,DIR_IND')


def fetch(url, params=None):
    if params:
        url = url+'?'+urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def store(path, data, manifest, url, expected=None):
    digest = hashlib.sha256(data).hexdigest()
    if expected and digest != expected:
        print(f'  note: {path.name} differs from the file used in the paper (SHA-256 {digest}); the source has changed')
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
    manifest[path.relative_to(OUT).as_posix()] = dict(url=url, bytes=len(data), sha256=digest, matches_paper=None if not expected else digest == expected)
    print(f'  {path.relative_to(ROOT)}: {len(data):,} bytes')


def pages(url, folder, stem, manifest, **params):
    """All pages of an ArcGIS query, 1,000 records at a time, ordered by OBJECTID."""
    offset = 0
    while True:
        query = dict(f='json', resultOffset=offset, resultRecordCount=PAGE, orderByFields='OBJECTID', **params)
        data = fetch(url, query); store(folder/f'{stem}_{offset}.json', data, manifest, url+'?'+urllib.parse.urlencode(query))
        page = json.loads(data)
        if 'error' in page:
            raise RuntimeError(page['error'])
        if len(page.get('features', [])) < PAGE and not page.get('exceededTransferLimit'):
            return
        offset += PAGE; time.sleep(.5)


def czech(args, manifest):
    for name, (url, digest) in CZECH.items():
        store(OUT/'czech'/name, fetch(url), manifest, url, digest)


def iowa(args, manifest):
    folder = OUT/'iowa'/str(args.county_number)
    where = f"COUNTY_NUMBER = {int(args.county_number)} AND (ROUTEID LIKE 'C%' OR ROUTEID LIKE 'S%')"
    pages(IOWA_ROADS, folder, 'roads', manifest, where=where, outFields=IOWA_FIELDS, returnGeometry='true', returnM='true', returnZ='false', outSR=26975)
    routes = sorted({f['attributes']['ROUTEID'] for p in sorted(folder.glob('roads_*.json')) for f in json.loads(p.read_bytes())['features']})
    for start in range(0, len(routes), 100):
        quoted = '('+','.join("'"+r.replace("'", "''")+"'" for r in routes[start:start+100])+')'
        pages(IOWA_CURVES, folder, f'curves_{start}', manifest, where='RouteId IN '+quoted, outFields='*', returnGeometry='true', outSR=26975)


def kentucky(args, manifest):
    folder = OUT/'kentucky'
    pages(KENTUCKY_ROADS, folder/args.county, 'roads', manifest, where=f"CNTY_NAME='{args.county}'", outFields=KENTUCKY_FIELDS,
          returnGeometry='true', returnM='true', returnZ='false', outSR=3089)
    if not (folder/'CU.zip').exists():
        store(folder/'CU.zip', fetch(KENTUCKY_CURVES), manifest, KENTUCKY_CURVES, KENTUCKY_CURVES_SHA256)


def pennsylvania(args, manifest):
    folder = OUT/'pennsylvania'
    pages(PENNSYLVANIA_ROADS, folder/f'{int(args.county_code):02d}', 'roads', manifest, where=f"CTY_CODE = '{int(args.county_code):02d}'",
          outFields=PENNSYLVANIA_FIELDS, returnGeometry='true', outSR=26918)
    if not (folder/'curve_data.zip').exists():      # about 196 MB; the curve workbook is inside
        store(folder/'curve_data.zip', fetch(PENNSYLVANIA_CURVES), manifest, PENNSYLVANIA_CURVES, PENNSYLVANIA_CURVES_SHA256)


def census(args, manifest):
    store(OUT/'census'/'tl_2024_us_uac20.zip', fetch(CENSUS_URBAN), manifest, CENSUS_URBAN, CENSUS_URBAN_SHA256)


def probe():
    """One small request per source: a record count, or the size of a static file."""
    counts = ((IOWA_ROADS, "COUNTY_NUMBER = 1"), (IOWA_CURVES, '1=1'), (KENTUCKY_ROADS, "CNTY_NAME='Martin'"), (PENNSYLVANIA_ROADS, "CTY_CODE = '12'"))
    ok = True
    for url, where in counts:
        try:
            reply = json.loads(fetch(url, dict(f='json', where=where, returnCountOnly='true')))
            print(f'  {url.split("/rest/services/")[1]}: {reply.get("count", reply)} records')
        except Exception as error:
            ok = False; print(f'  {url}: {type(error).__name__}: {error}')
    for url in (KENTUCKY_CURVES, PENNSYLVANIA_CURVES, CENSUS_URBAN, *[u for u, _ in CZECH.values()]):
        try:
            request = urllib.request.Request(url, method='HEAD')
            with urllib.request.urlopen(request, timeout=60) as response:
                print(f'  {url}: HTTP {response.status}, {response.headers.get("Content-Length", "?")} bytes')
        except Exception as error:
            ok = False; print(f'  {url}: {type(error).__name__}: {error}')
    return ok


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('source', nargs='?', choices=('czech', 'iowa', 'kentucky', 'pennsylvania', 'census'))
    parser.add_argument('--county', help='Kentucky county name, as in the layer (for example Martin)')
    parser.add_argument('--county-number', help='Iowa county number, 1 to 99 in alphabetical order')
    parser.add_argument('--county-code', help='Pennsylvania county code, 1 to 67')
    parser.add_argument('--probe', action='store_true', help='one small request per source, nothing is stored')
    args = parser.parse_args()
    if args.probe:
        sys.exit(0 if probe() else 1)
    if not args.source:
        parser.error('name a source or use --probe')
    path = OUT/'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf8')) if path.exists() else {}
    {'czech': czech, 'iowa': iowa, 'kentucky': kentucky, 'pennsylvania': pennsylvania, 'census': census}[args.source](args, manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1)+'\n', encoding='utf8')
