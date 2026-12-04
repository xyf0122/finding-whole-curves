"""Endpoint shift of confirmed bends (Section 3.4)."""
from dataclasses import replace
from shapely.geometry import LineString
from shapely.geometry import Point
import numpy as np

def endpoint_chords(stations, pc, pt):
    """Use the retained chord on the bend side of an endpoint at a vertex."""
    n = len(stations) - 1
    i = min(n - 1, max(0, np.searchsorted(stations, pc, side='right') - 1))
    j = min(n - 1, max(0, np.searchsorted(stations, pt, side='left') - 1))
    return (stations[i + 1] - stations[i], stations[j + 1] - stations[j])

def box_support(pc, pt, hpc, hpt, fractions, protected=()):
    """Box-convolution endpoint correction at locally constant spacing ()."""
    old_length = pt - pc
    budget = old_length - max(hpc, hpt)
    if budget <= 0:
        return (pc, pt)
    left = max(0.0, fractions[0] * hpc)
    right = max(0.0, fractions[1] * hpt)
    for station in protected:
        if pc <= station <= pt:
            left = min(left, station - pc)
            right = min(right, pt - station)
    total = left + right
    if total > budget:
        left *= budget / total
        right *= budget / total
    return (pc + left, pt - right)

def shifted_record(record, mapping, measures, line, fractions):
    pc, pt = (record.pc_station, record.pt_station)
    s = mapping.solver_stations
    hpc, hpt = endpoint_chords(s, pc, pt)
    protected = [r['station'] for r in (record.fit_diagnostics.get('split_parent') or {}).get('decisions', ())]
    if record.pi_station is not None:
        protected.append(record.pi_station)
    if record.pi_xy is not None:
        protected.append(line.project(Point(record.pi_xy)))
    a, b = box_support(pc, pt, hpc, hpt, fractions, protected)
    if a == pc and b == pt:
        return record
    xy = np.column_stack([np.interp([a, b], s, axis) for axis in mapping.xy.T])
    out = replace(record, pc_station=a, pt_station=b, pc_xy=tuple(xy[0]), pt_xy=tuple(xy[1]), length=b - a, intervals=dict(record.intervals or {}), measurements=dict(record.measurements), fit_diagnostics=dict(record.fit_diagnostics))
    if measures is not None:
        out.measure_range = tuple(mapping.to_source_measure([a, b], measures))
    for key, distance in [('pc_station', a - pc), ('pt_station', b - pt), ('length', out.length - record.length)]:
        if key in out.intervals:
            out.intervals[key] = tuple((v + distance for v in out.intervals[key]))
    for key, point in zip(('pc_xy', 'pt_xy'), xy):
        if key in out.measurements:
            w = out.measurements[key]['radius_m']
            out.measurements[key] = dict(out.measurements[key], value=tuple(point), interval=(point - w, point + w))
    out.fit_diagnostics['endpoint_displacement'] = [a - pc, b - pt]
    return out

def shift_endpoints(data, primary, shift_fit):
    """Move the two ends of every confirmed bend outward by the fitted fractions of a chord."""
    from .calibration import layer_stratum
    report = data['floor'].layer_report
    label = layer_stratum(dict(layer_class=report.lineage_class, layer_flags=report.flags))
    routes = []
    for source, route in zip(data['routes'], primary.routes, strict=True):
        mapping = route.source_mapping
        line = LineString(mapping.xy) if route.elements else None
        records = []
        for record in route.elements:
            if label in shift_fit['strata']:
                fit = shift_fit['strata'][label]
                record = shifted_record(record, mapping, source.measures, line, (fit['pc'], fit['pt']))
            else:
                record = replace(record, flags=record.flags + ['endpoint shift unavailable for ' + label])
            records.append(record)
        routes.append(replace(route, elements=records, clusters=records))
    result = replace(primary, routes=routes)
    result.calibrated_rejections = list(getattr(primary, 'calibrated_rejections', []))
    return result
