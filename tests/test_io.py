"""Reading road layers and writing the curve inventory."""
from pathlib import Path
import csv, json, sqlite3, struct, warnings
import numpy as np
from shapely.geometry import LineString

from wholecurves import MapCheckWarning, run_layer
from wholecurves.io import MARK_FIELDS, ROAD_FIELDS, read_roads, write_marks, write_roads

DATA = Path(__file__).resolve().parent/'data'
LINES = {'a': [(0., 0.), (10., 0.), (20., 5.)], 'b': [(0., 50.), (15., 50.), (30., 40.), (45., 40.)]}


def same(roads):
    assert [r.route_id for r in roads] == list(LINES)
    for road in roads:
        assert np.allclose(road.xy, LINES[road.route_id])


def test_vertex_table(tmp_path):
    path = tmp_path/'roads.csv'
    path.write_text('road_id,x,y\n'+''.join(f'{k},{x},{y}\n' for k, v in LINES.items() for x, y in v), encoding='utf8')
    same(read_roads(path))


def test_wkt_table(tmp_path):
    path = tmp_path/'roads.csv'
    with open(path, 'w', encoding='utf8', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['road_id', 'wkt'])
        for k, v in LINES.items():
            writer.writerow([k, LineString(v).wkt])
    same(read_roads(path))


def test_geojson(tmp_path):
    path = tmp_path/'roads.geojson'
    features = [dict(type='Feature', properties=dict(road_id=k), geometry=dict(type='LineString', coordinates=v)) for k, v in LINES.items()]
    path.write_text(json.dumps(dict(type='FeatureCollection', features=features)), encoding='utf8')
    same(read_roads(path))


def test_arcgis_query_pages(tmp_path):
    for page, (k, v) in enumerate(LINES.items()):
        features = [dict(attributes=dict(ROUTEID=k), geometry=dict(paths=[[[x, y, 0.5] for x, y in v]]))]
        (tmp_path/f'roads_{page}.json').write_text(json.dumps(dict(features=features)), encoding='utf8')
    same(read_roads(tmp_path, id_field='ROUTEID'))
    repeated = [dict(attributes=dict(ROUTEID='a'), geometry=dict(paths=[[[x, y] for x, y in v]])) for v in LINES.values()]
    (tmp_path/'one.json').write_text(json.dumps(dict(features=repeated)), encoding='utf8')
    assert [r.route_id for r in read_roads(tmp_path/'one.json', id_field='ROUTEID')] == ['a/1', 'a/2']


def test_geopackage(tmp_path):
    path = tmp_path/'roads.gpkg'
    db = sqlite3.connect(path)
    db.execute('CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT)')
    db.execute("INSERT INTO gpkg_geometry_columns VALUES ('roads', 'geom')")
    db.execute('CREATE TABLE roads (fid INTEGER PRIMARY KEY, road_id TEXT, geom BLOB)')
    for k, v in LINES.items():
        blob = b'GP'+bytes([0, 1])+struct.pack('<i', 0)+LineString(v).wkb     # header without envelope, little-endian
        db.execute('INSERT INTO roads (road_id, geom) VALUES (?, ?)', (k, blob))
    db.commit(); db.close()
    same(read_roads(path))


def test_multi_part_roads_are_split(tmp_path):
    path = tmp_path/'roads.csv'
    path.write_text('road_id,wkt\nm,"MULTILINESTRING ((0 0, 10 0), (20 0, 30 0, 40 5))"\n', encoding='utf8')
    assert [r.route_id for r in read_roads(path)] == ['m#0', 'm#1']


def test_inventory_files(tmp_path):
    roads = read_roads(DATA/'simulated_roads.csv')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', MapCheckWarning)
        result = run_layer(roads)
    marks = write_marks(result, roads, tmp_path/'marks.csv'); count = write_roads(result, tmp_path/'roads.csv')
    with open(tmp_path/'marks.csv', encoding='utf8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert marks == len(rows) > 0 and tuple(rows[0]) == MARK_FIELDS
    assert {r['tier'] for r in rows} <= {'confirmed', 'potential'}
    assert {r['direction'] for r in rows} <= {'left', 'right'}
    confirmed = [r for r in rows if r['tier'] == 'confirmed']
    assert confirmed and all(float(r['deflection_low_deg']) <= float(r['deflection_deg']) <= float(r['deflection_high_deg']) for r in confirmed)
    assert all(r['wkt'].startswith('LINESTRING') and float(r['end_m']) > float(r['start_m']) for r in rows)
    with open(tmp_path/'roads.csv', encoding='utf8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert count == len(rows) == len(roads) and tuple(rows[0]) == ROAD_FIELDS
    assert {r['status'] for r in rows} == {'statistical'}
