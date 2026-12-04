"""Refinement of curve extents: outside corners, clear bends and groups (Section 3.4)."""
from copy import deepcopy
from dataclasses import is_dataclass
from dataclasses import replace
import hashlib
import numpy as np
from .geometry import stations
from .parameters import chord_pi, circular_parameters, get
TINY_DEG = 0.5
CC_MIN_TURN = 25.0
CC_LEN = (25.0, 300.0)
CC_R = (15.0, 600.0)
CC_MIN_VERTS = 3
CC_MAX_SHARE = 0.7
CC_END_GAP = 15.0

def clean(xy):
    xy = np.asarray(xy, float)[:, :2]
    keep = [0] + [i for i in range(1, len(xy)) if np.hypot(*xy[i] - xy[i - 1]) > 1e-06]
    return xy[keep]

def original_stations(xy):
    xy = np.asarray(xy, float)
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]

def vertex_turns(xy):
    """Signed original-vertex heading changes in degrees."""
    d = np.diff(np.asarray(xy, float), axis=0)
    h = np.arctan2(d[:, 1], d[:, 0])
    return (original_stations(xy)[1:-1], np.degrees((np.diff(h) + np.pi) % (2 * np.pi) - np.pi))

def endpoint_chord(xy, position):
    """Containing original segment; a vertex uses its outgoing segment."""
    s = original_stations(xy)
    i = min(max(int(np.searchsorted(s, position, side='right') - 1), 0), len(s) - 2)
    return float(s[i + 1] - s[i])

def clear_curves(xy):
    """Runs of same-direction turns that form a clear bend on the original vertices."""
    s = original_stations(xy)
    sv, t = vertex_turns(xy)
    runs, i, n = ([], 0, len(t))
    while i < n:
        if abs(t[i]) < TINY_DEG:
            i += 1
            continue
        j = i
        while j + 1 < n and np.sign(t[j + 1]) == np.sign(t[i]) and (abs(t[j + 1]) >= TINY_DEG):
            j += 1
        total = t[i:j + 1].sum()
        a, b = (sv[i], sv[j])
        size = b - a
        ok = abs(total) >= CC_MIN_TURN and CC_LEN[0] <= size <= CC_LEN[1] and (j - i + 1 >= CC_MIN_VERTS) and (np.abs(t[i:j + 1]).max() < CC_MAX_SHARE * abs(total)) and (CC_R[0] <= size / np.radians(abs(total)) <= CC_R[1]) and (min(a, s[-1] - b) >= CC_END_GAP)
        if ok:
            runs.append((float(a), float(b), float(total), j - i + 1))
        i = j + 1
    return runs

def corner_outside(xy, mark):
    """Largest same-sign nearby turn is outside and larger than every inside turn."""
    sv, turns = vertex_turns(xy)
    a, b, sign = (mark['a'], mark['b'], mark.get('sign', 0))
    hpc, hpt = (endpoint_chord(xy, a), endpoint_chord(xy, b))
    same = turns * sign
    inside = (sv >= a) & (sv <= b) & (same > 0)
    near = ((sv >= a - hpc) & (sv <= a + hpc) | (sv >= b - hpt) & (sv <= b + hpt)) & (same > 0)
    candidates = np.flatnonzero(near)
    best = int(candidates[np.argmax(same[candidates])]) if len(candidates) else None
    max_inside = float(np.max(same[inside])) if np.any(inside) else 0.0
    flag = bool(best is not None and (sv[best] < a or sv[best] > b) and (same[best] > max_inside))
    return dict(corner_outside=flag, corner_station_m=float(sv[best]) if flag else None, corner_turn_deg=float(turns[best]) if flag else None, largest_inside_turn_deg=max_inside, pc_chord_m=hpc, pt_chord_m=hpt)

def _record_copy(record, **changes):
    if is_dataclass(record):
        return replace(record, **changes)
    return dict(record or {}, **changes)

def _geometry(xy):
    xy = clean(xy)
    s = stations(xy)
    sv, turn = vertex_turns(xy)
    return dict(xy=xy, s=s, sv=sv, turn=turn, chord=np.diff(s))

def _lineage(mark, noise):
    value = get(mark.get('record'), 'lineage_class') or mark.get('lineage')
    if not value and isinstance(noise, dict):
        value = noise.get('lineage')
    return str(value or 'unavailable')

def _at(g, values):
    return np.column_stack([np.interp(values, g['s'], x) for x in g['xy'].T])

def _identity(mark):
    return str(mark.get('extent_identity') or mark.get('element_id') or get(mark.get('record'), 'element_id') or mark.get('alt_uid') or mark.get('learned_uid'))

def relocated(mark, a, b, g, reason):
    """Move reporting endpoints; retain fitted R/Delta and their exact intervals."""
    old_a, old_b = map(float, mark['support'])
    a, b = (float(a), float(b))
    if not 0 <= a <= b <= g['s'][-1] + 1e-07:
        raise ValueError('Extent leaves the original piece')
    a, b = np.clip([a, b], 0, g['s'][-1])
    out = dict(mark, support=(float(a), float(b)), trim=reason, pc_raw_m=mark.get('pc_raw_m', old_a), pt_raw_m=mark.get('pt_raw_m', old_b))
    record = mark.get('record')
    if record is None:
        record = dict(mark, pc_station=old_a, pt_station=old_b)
    pc, pt = _at(g, [a, b])
    delta = get(record, 'delta', mark.get('delta'))
    pi = chord_pi(pc, pt, delta)
    intervals = dict(get(record, 'intervals', {}) or {})
    measurements = deepcopy(get(record, 'measurements', {}) or {})
    for name, value in (('pc', a), ('pt', b)):
        pair = intervals.get(name + '_station')
        if pair is not None and len(pair) == 2:
            width = (float(pair[1]) - float(pair[0])) / 2
            intervals[name + '_station'] = (max(0.0, value - width), min(float(g['s'][-1]), value + width))
        key = name + '_xy'
        if key in measurements:
            point = pc if name == 'pc' else pt
            width = measurements[key].get('radius_m')
            measurements[key] = dict(measurements[key], value=tuple(point))
            if width is not None:
                measurements[key]['interval'] = (point - width, point + width)
    if intervals.get('length') is not None:
        width = (intervals['length'][1] - intervals['length'][0]) / 2
        intervals['length'] = (max(0.0, b - a - width), min(float(g['s'][-1]), b - a + width))
    diag = deepcopy(get(record, 'fit_diagnostics', {}) or {})
    displacement = diag.get('endpoint_displacement', (0.0, 0.0))
    origin = diag.get('extent_pair_origin', (get(record, 'pc_station', old_a) - displacement[0], get(record, 'pt_station', old_b) - displacement[1]))
    diag['extent_pair_origin'] = tuple(origin)
    diag['endpoint_displacement'] = [a - origin[0], b - origin[1]]
    diag['extent_extent'] = {'old_support': [old_a, old_b], 'support': [a, b], 'reason': reason}
    radius = get(record, 'radius')
    ratio = (b - a) / (radius * abs(delta)) if radius and delta else None
    flags = [f for f in get(record, 'flags', []) or [] if not f.startswith('arc_ratio')]
    if ratio is not None and (not 0.8 <= ratio <= 1.25):
        flags.append('arc_ratio outside [0.8, 1.25]')
    record = _record_copy(record, pc_station=float(a), pt_station=float(b), pc_xy=tuple(map(float, pc)), pt_xy=tuple(map(float, pt)), length=float(b - a), pi_xy=pi, measure_range=None, intervals=intervals, measurements=measurements, fit_diagnostics=diag, flags=flags)
    out.update(record=record, pc_xy=tuple(pc), pt_xy=tuple(pt), pi_xy=pi, arc_ratio=ratio, param_flag='; '.join(flags), long_chord=circular_parameters(radius, delta)['long_chord'])
    if 'mapback' in out:
        from shapely.geometry import LineString
        from shapely.ops import substring
        out['mapback'] = dict(out['mapback'], support=out['support'], original_support=out['support'], pc_xy=tuple(pc), pt_xy=tuple(pt), geometry=substring(LineString(g['xy']), a, b))
    return out

def corner_candidate(mark, g):
    """Use the exact evaluation window for the corner intervention."""
    result = corner_outside(g['xy'], dict(a=mark['support'][0], b=mark['support'][1], sign=int(mark.get('sign') or 0)))
    if not result['corner_outside']:
        return None
    return int(np.argmin(abs(g['s'] - result['corner_station_m'])))

def include_outside_corner(mark, g, fraction, unshifted=None):
    """Keep the larger of the shifted and unshifted extent and include an adjacent outside corner."""
    a, b = map(float, mark['support'])
    old = (a, b)
    reasons = []
    if unshifted is not None:
        pre_a, pre_b = unshifted['support']
        active = np.flatnonzero((g['sv'] >= pre_a) & (g['sv'] <= pre_b) & (int(mark.get('sign') or 0) * g['turn'] > 0))
        if len(active):
            k = int(active[np.argmax(int(mark.get('sign') or 0) * g['turn'][active])])
            corner = float(g['sv'][k])
            if corner < a:
                a = corner
                reasons.append('endpoint shift maximum retained')
            if corner > b:
                b = corner
                reasons.append('endpoint shift maximum retained')
    updated = dict(mark, support=(a, b))
    vertex = corner_candidate(updated, g)
    if vertex is not None:
        station = g['s'][vertex]
        if station < a:
            a = max(0.0, station - fraction * g['chord'][vertex - 1])
        else:
            b = min(g['s'][-1], station + fraction * g['chord'][vertex])
        reasons.append('adjacent corner included')
    if (a, b) == old:
        return dict(mark, corner_guard='unchanged')
    out = relocated(mark, a, b, g, mark.get('trim', 'none'))
    out['corner_guard'] = '; '.join(reasons)
    return out

def promote_clear(method, geometries, noises, min_vertices, turn_deg):
    result = {**method, 'curve': {k: list(v) for k, v in method.get('curve', {}).items()}, 'potential': {}}
    for piece, marks in method.get('potential', {}).items():
        runs = clear_curves(geometries[piece]['xy'])
        keep = []
        for mark in marks:
            eligible = _lineage(mark, noises.get(piece)).startswith('S') and (not mark.get('learned_admitted')) and (not mark.get('alt_admitted')) and (mark.get('_withheld') or mark.get('basis') == 'clear-curve rule')
            chosen = eligible and any((n >= min_vertices and abs(turn) >= turn_deg and (max(0.0, min(hi, mark['support'][1]) - max(lo, mark['support'][0])) / (hi - lo) >= 0.5) for lo, hi, turn, n in runs))
            if chosen:
                result['curve'].setdefault(piece, []).append(dict(mark, basis='promoted clear bend', extent_promoted=True))
            else:
                keep.append(mark)
        result['potential'][piece] = keep
    return result

def group_method(method, geometries):
    """Label marks that belong to one compound or reverse group; no mark is changed."""
    result = dict(method)
    for tier in ('curve', 'potential'):
        result[tier] = {p: [dict(m) for m in marks] for p, marks in method.get(tier, {}).items()}
    for piece, g in geometries.items():
        marks = sorted([*result['curve'].get(piece, []), *result['potential'].get(piece, [])], key=lambda m: (m['support'], _identity(m)))
        groups = []
        for mark in marks:
            attached = False
            if groups:
                previous = groups[-1][-1]
                a = previous['support'][1]
                b = mark['support'][0]
                i = min(len(g['chord']) - 1, max(0, np.searchsorted(g['s'], a, side='right') - 1))
                j = min(len(g['chord']) - 1, max(0, np.searchsorted(g['s'], b, side='left') - 1))
                sign = int(mark.get('sign') or 0)
                opposite = np.any(sign * g['turn'][(g['sv'] > a) & (g['sv'] < b)] <= -0.5)
                attached = bool(sign and sign == previous.get('sign') and (max(0.0, b - a) <= max(g['chord'][i], g['chord'][j])) and (not opposite))
            if attached:
                groups[-1].append(mark)
            else:
                groups.append([mark])
        for group in groups:
            gid = 'group.' + hashlib.sha256(repr((piece, [_identity(m) for m in group])).encode()).hexdigest()[:16] if len(group) > 1 else None
            for mark in group:
                mark['group_id'] = gid
    return result

def refine_extents(method, xy_by_piece, noise_by_piece, *, unshifted=None, preset='default'):
    """Final extents of the marks of one layer, in stations of the original vertices."""
    geometry = {p: _geometry(xy) for p, xy in xy_by_piece.items()}
    result = dict(method)
    for tier in ('curve', 'potential'):
        result[tier] = {}
        for piece, marks in method.get(tier, {}).items():
            prior = {_identity(m): m for m in (unshifted or {}).get(tier, {}).get(piece, [])}
            moved = [include_outside_corner(mark, geometry[piece], 0.25, prior.get(_identity(mark))) for mark in marks]
            result[tier][piece] = [dict(mark, pc_raw_m=mark.get('pc_raw_m', float(mark['support'][0])), pt_raw_m=mark.get('pt_raw_m', float(mark['support'][1]))) for mark in moved]
    if preset != 'strict':
        result = promote_clear(result, geometry, noise_by_piece or {}, 5, 35.0)
    return group_method(result, geometry)
