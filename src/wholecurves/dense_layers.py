"""Vertex selection on densely digitised layers and the map back to the original vertices."""
from copy import copy
from dataclasses import dataclass
from dataclasses import is_dataclass
from dataclasses import replace
from shapely.geometry import LineString
from shapely.geometry import Point
from shapely.ops import substring
import math
import numpy as np
from .parameters import get

def dense_trigger(layer_h, h_field):
    """Strict h < .8*h_field; invalid fingerprints fail explicitly."""
    h, field = (float(layer_h), float(h_field))
    if not math.isfinite(h) or not math.isfinite(field) or min(h, field) <= 0:
        raise ValueError('Dense trigger requires positive finite noise-fingerprint h')
    return h < 0.8 * field

def original_vertex_indices(xy, spacing):
    """Greedy original-arc-length spacing, retaining both endpoints."""
    p = np.asarray(xy, float)
    spacing = float(spacing)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or (not np.isfinite(p).all()):
        raise ValueError('Finite Nx2 route with at least two vertices required')
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError('Spacing must be positive and finite')
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = [0]
    for i in range(1, len(p)):
        if s[i] - s[keep[-1]] >= spacing:
            keep.append(i)
    if keep[-1] != len(p) - 1:
        keep.append(len(p) - 1)
    return np.asarray(keep if len(keep) >= 3 else range(len(p)), dtype=np.int64)

def _xy(route):
    return np.asarray(getattr(route, 'xy', route), float)

@dataclass(frozen=True)
class DenseSelection:
    routes: object
    original_routes: object
    indices: tuple
    triggered: bool
    layer_h: float | None
    h_field: float
    spacing: float
    changed_pieces: tuple
    reason: str

def prepare_dense_input(routes, *, layer_h, h_field, spacing):
    """Pure selection; caller reruns step0 on returned routes if triggered."""
    if not math.isfinite(float(spacing)) or float(spacing) <= 0:
        raise ValueError('Spacing must be positive and finite')
    indices = tuple((np.arange(len(_xy(r)), dtype=np.int64) for r in routes))
    field = float(h_field)
    if not math.isfinite(field) or field <= 0:
        raise ValueError('h_field must be positive and finite')
    try:
        h = float(layer_h)
    except (TypeError, ValueError):
        h = None
    if h is None or not math.isfinite(h) or h <= 0:
        return DenseSelection(routes, routes, indices, False, None, field, float(spacing), (), 'unavailable noise fingerprint h; no-thinning fallback')
    active = dense_trigger(h, field)
    if not active:
        return DenseSelection(routes, routes, indices, False, h, field, float(spacing), (), 'layer does not satisfy dense trigger')
    output = []
    selected = []
    changed = []
    for i, route in enumerate(routes):
        xy = _xy(route)
        ids = original_vertex_indices(xy, spacing)
        selected.append(ids)
        if len(ids) == len(xy):
            output.append(route)
            continue
        changed.append(i)
        if isinstance(route, np.ndarray):
            value = route[ids]
        elif hasattr(route, 'xy'):
            changes = {'xy': xy[ids]}
            measures = getattr(route, 'measures', None)
            if measures is not None:
                if len(measures) != len(xy):
                    raise ValueError('Source measures do not align with original vertices')
                changes['measures'] = np.asarray(measures)[ids]
            if is_dataclass(route):
                value = replace(route, **changes)
            else:
                value = copy(route)
                for key, item in changes.items():
                    setattr(value, key, item)
        else:
            value = xy[ids]
        output.append(value)
    return DenseSelection(output, routes, tuple(selected), True, h, field, float(spacing), tuple(changed), 'dense trigger; original vertices selected')

def project_mark(mark, original_xy):
    """Nearest-point PC/PT projection onto original polyline, without refitting."""
    xy = np.asarray(original_xy, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or (not np.isfinite(xy).all()):
        raise ValueError('Finite original polyline required')
    line = LineString(xy)
    if line.length <= 0:
        raise ValueError('Positive original polyline length required')
    record = mark.get('record') or mark
    endpoints = [get(record, 'pc_xy'), get(record, 'pt_xy')]
    if any((p is None or np.asarray(p).shape != (2,) or (not np.isfinite(p).all()) for p in endpoints)):
        raise ValueError('Finite fitted PC/PT coordinates required for nearest projection')
    positions = [float(line.project(Point(p))) for p in endpoints]
    projected = [line.interpolate(s) for s in positions]
    coords = [tuple(p.coords[0]) for p in projected]
    on_source = [float(p.distance(line)) for p in projected]
    if max(on_source) >= 1e-06:
        raise AssertionError('Mapped-back endpoint exceeds 1e-6m source tolerance')
    return dict(original_support=tuple(positions), support=tuple(sorted(positions)), pc_xy=coords[0], pt_xy=coords[1], geometry=substring(line, *positions), endpoint_offsets_m=tuple((float(Point(a).distance(b)) for a, b in zip(endpoints, projected))), endpoint_on_source_m=tuple(on_source), station_order_reversed=positions[1] < positions[0], collapsed_support=positions[1] == positions[0], estimated_support=(get(record, 'pc_station'), get(record, 'pt_station')), dense_rule=True)

def mapback_method(method, original_routes, *, triggered):
    """Map mark supports only, preserving every original record/scientific field."""
    if not triggered:
        return method
    result = dict(method)
    for tier in ('curve', 'potential', 'raw'):
        if tier not in method:
            continue
        result[tier] = {}
        for piece, marks in method[tier].items():
            group = []
            for mark in marks:
                mapping = project_mark(mark, _xy(original_routes[int(piece)]))
                group.append(dict(mark, support=mapping['support'], mapback=mapping, dense_rule=True))
            result[tier][piece] = group
    return result
