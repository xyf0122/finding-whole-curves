"""Read a road layer and write the curve inventory.

Roads are polylines in a projected coordinate system in metres. Supported
inputs: a GeoPackage layer, a GeoJSON file, ArcGIS query pages (one JSON file
or a folder of them), a CSV with a WKT geometry column, or a vertex table
(road id, x, y). Marks are written as CSV with WKT in the coordinate system of
the input.
"""
from pathlib import Path
from types import SimpleNamespace
import csv, json, sqlite3, struct
import numpy as np
from shapely import wkb, wkt
from shapely.geometry import LineString, MultiLineString, shape
from shapely.ops import substring

from .parameters import get
from .settings import is_admitted, tier_reason

TIER = {'curve': 'confirmed', 'potential': 'potential'}
MARK_FIELDS = ('road_id', 'tier', 'reason', 'direction', 'start_m', 'end_m', 'length_m', 'deflection_deg', 'deflection_low_deg',
               'deflection_high_deg', 'radius_m', 'radius_low_m', 'radius_high_m', 'clearance', 'probability', 'group', 'lineage_class', 'wkt')
ROAD_FIELDS = ('road_id', 'status', 'reason', 'lineage_class', 'vertices', 'length_m', 'grid_step_m', 'grid_material', 'grid_clause')


def _road(road_id, coordinates):
    return SimpleNamespace(route_id=str(road_id), xy=np.asarray(coordinates, float)[:, :2], measures=None)


def _lines(geometry):
    if geometry.geom_type == 'LineString':
        return [geometry]
    if geometry.geom_type == 'MultiLineString':
        return list(geometry.geoms)
    raise ValueError('road geometries must be lines, not '+geometry.geom_type)


def _collect(pairs):
    roads = []
    for road_id, geometry in pairs:
        parts = _lines(geometry)
        for k, part in enumerate(parts):
            roads.append(_road(road_id if len(parts) == 1 else f'{road_id}#{k}', part.coords))
    return roads


def _geopackage(path, layer, id_field):
    """Lines of one GeoPackage feature table, read with the standard library."""
    with sqlite3.connect(path) as db:
        tables = db.execute('SELECT table_name, column_name FROM gpkg_geometry_columns').fetchall()
        table, column = next(((t, c) for t, c in tables if layer in (None, t)), (None, None))
        if table is None:
            raise ValueError('no feature table'+('' if layer is None else ' named '+layer))
        names = [r[1] for r in db.execute(f'PRAGMA table_info("{table}")')]
        key = id_field if id_field in names else None
        rows = db.execute(f'SELECT {"rowid" if key is None else chr(34)+key+chr(34)}, "{column}" FROM "{table}"').fetchall()
    pairs = []
    for road_id, blob in rows:
        if blob is None:
            continue
        flags = blob[3]; envelope = (0, 32, 48, 48, 64)[(flags >> 1) & 7]
        pairs.append((road_id, wkb.loads(bytes(blob[8+envelope:]))))
    return _collect(pairs)


def _features(files, id_field):
    """Lines of GeoJSON files or of ArcGIS query pages (Esri JSON, as written by scripts/download_inputs.py)."""
    pairs = []
    for file in files:
        for feature in json.loads(Path(file).read_text(encoding='utf8'))['features']:
            geometry = feature.get('geometry') or {}
            attributes = feature.get('properties') or feature.get('attributes') or {}
            if 'paths' in geometry:
                paths = [p for p in geometry['paths'] if len(p) >= 2]
                if not paths:
                    continue
                line = LineString([c[:2] for c in paths[0]]) if len(paths) == 1 else MultiLineString([[c[:2] for c in p] for p in paths])
            elif geometry:
                line = shape(geometry)
            else:
                continue
            pairs.append((attributes.get(id_field, len(pairs)), line))
    seen = {}
    for road_id, _ in pairs:
        seen[road_id] = seen.get(road_id, 0)+1
    count = {}; out = []
    for road_id, line in pairs:          # features that share an identifier stay separate roads
        if seen[road_id] > 1:
            count[road_id] = count.get(road_id, 0)+1
            road_id = f'{road_id}/{count[road_id]}'
        out.append((road_id, line))
    return _collect(out)


def read_roads(path, *, id_field='road_id', layer=None):
    """Roads of a layer as objects with route_id and xy (metres)."""
    path = Path(path); suffix = path.suffix.lower()
    if path.is_dir():
        return _features(sorted(path.glob('roads_*.json')) or sorted(path.glob('*.json')), id_field)
    if suffix == '.gpkg':
        return _geopackage(path, layer, id_field)
    if suffix in ('.geojson', '.json'):
        return _features([path], id_field)
    with open(path, encoding='utf-8-sig', newline='') as stream:
        header = stream.readline(); stream.seek(0)
        rows = list(csv.DictReader(stream, delimiter=max(',;\t', key=header.count)))
    columns = {c.lower(): c for c in rows[0]}
    geometry = next((columns[c] for c in ('wkt', 'geometry', 'geom') if c in columns), None)
    key = columns.get(id_field.lower()) or columns.get('id')
    if geometry is not None:
        return _collect((r[key] if key else i, wkt.loads(r[geometry])) for i, r in enumerate(rows))
    if not key or 'x' not in columns or 'y' not in columns:
        raise ValueError('a vertex table needs the columns '+id_field+' (or id), x and y')
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append((float(r[columns['x']]), float(r[columns['y']])))
    return [_road(road_id, coordinates) for road_id, coordinates in groups.items()]


def _degrees(value):
    return None if value is None else float(np.degrees(value))


def mark_rows(result, roads):
    """One row per mark: tier, reason, direction, extent, deflection and radius with their intervals."""
    rows = []
    for tier in ('curve', 'potential'):
        for index, marks in sorted(result.marks.get(tier, {}).items()):
            road = roads[int(index)]; xy = np.asarray(getattr(road, 'xy', road), float); line = LineString(xy)
            for mark in marks:
                record = mark.get('record'); intervals = get(record, 'intervals', {}) or {}
                a, b = (float(v) for v in mark['support'])
                delta = get(record, 'delta'); low, high = intervals.get('delta') or (None, None)
                radius = get(record, 'radius'); r_low, r_high = intervals.get('radius') or (None, None)
                rows.append(dict(
                    road_id=str(getattr(road, 'route_id', index)), tier=TIER[tier],
                    reason='promoted clear bend' if mark.get('extent_promoted') else tier_reason(mark, tier),
                    direction='left' if int(mark.get('sign') or 0) > 0 else 'right' if int(mark.get('sign') or 0) < 0 else '',
                    start_m=a, end_m=b, length_m=b-a, deflection_deg=_degrees(delta), deflection_low_deg=_degrees(low),
                    deflection_high_deg=_degrees(high), radius_m=None if radius is None else float(radius),
                    radius_low_m=None if r_low is None else float(r_low), radius_high_m=None if r_high is None else float(r_high),
                    clearance=None if is_admitted(mark) or mark.get('score') is None else float(mark['score']),
                    probability=mark.get('learned_probability'), group=mark.get('group_id'),
                    lineage_class=get(record, 'lineage_class'), wkt=substring(line, a, b).wkt))
    return rows


def road_rows(result):
    return [dict(road_id=r['road_id'], status=r['status'], reason=r['reason'], lineage_class=r['lineage_class'], vertices=r['vertices'],
                 length_m=r['length'], grid_step_m=r['grid_step'], grid_material=r['grid_material'], grid_clause=r['grid_clause'])
            for r in result.roads]


def _write(path, fields, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows([{k: ('' if v is None else v) for k, v in row.items()} for row in rows])
    return len(rows)


def write_marks(result, roads, path):
    """Write the marks of a run; returns the number of marks."""
    return _write(path, MARK_FIELDS, mark_rows(result, roads))


def write_roads(result, path):
    """Write the status of every road; returns the number of roads."""
    return _write(path, ROAD_FIELDS, road_rows(result))
