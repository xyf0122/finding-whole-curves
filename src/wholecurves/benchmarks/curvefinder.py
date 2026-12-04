"""CurveFinder (Li et al. 2012, 2015): bearing-angle threshold and tangent-circle geometry."""
import numpy as np
from ..geometry import stations, turning_angles
from ..records import Record
THRESHOLD_DEGREES = 1.25
INDEPENDENT_TANGENT_METRES = 183.0
TAG = 'CurveFinder published-rule baseline (Li et al. 2012/2015)'
CITATIONS = ('Li et al. 2012, Methodology Fig3-4, Eq1-12; calibration section', 'Li et al. 2015, Working Mechanism Eq1-9; MIRE Table1/Fig4')

def tangent_circle(pc, pc_before, pt, pt_after):
    """2012 Eq3-12 / 2015 Eq1-9, evaluated without slope singularities."""
    pc, pp, pt, tp = map(lambda v: np.asarray(v, float), (pc, pc_before, pt, pt_after))
    u = pc - pp
    v = tp - pt
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)
    if min(nu, nv) <= 0:
        return None
    u = u / nu
    v = v / nv
    n0 = np.array([-u[1], u[0]])
    n1 = np.array([-v[1], v[0]])
    matrix = np.c_[n0, -n1]
    if abs(np.linalg.det(matrix)) < 1e-12:
        return None
    center = pc + np.linalg.solve(matrix, pt - pc)[0] * n0
    radius = float(np.linalg.norm(pc - center))
    if radius <= 0:
        return None
    ratio = float(np.linalg.norm(pt - pc) / (2 * radius))
    if ratio > 1 + 1e-12:
        return None
    angle = float(2 * np.arcsin(np.clip(ratio, 0, 1)))
    pi = pc + np.linalg.solve(np.c_[u, -v], pt - pc)[0] * u
    return dict(radius=radius, central_angle=angle, theoretical_length=radius * angle, center=tuple(center), pi_xy=tuple(pi))

def _link_components(records):
    """2015 MIRE section/Fig4: <183m tangent links compound/reverse parts."""
    groups = []
    for i, record in enumerate(records):
        point = record.element_type == 'angle_point'
        if not groups or point or records[groups[-1][-1]].element_type == 'angle_point' or (record.pc_station - records[groups[-1][-1]].pt_station >= INDEPENDENT_TANGENT_METRES):
            groups.append([i])
        else:
            groups[-1].append(i)
    for number, ids in enumerate(groups):
        if len(ids) == 1:
            typ = 'horizontal angle point' if records[ids[0]].element_type == 'angle_point' else 'independent horizontal curve'
        elif len(ids) == 2 and records[ids[0]].turn * records[ids[1]].turn < 0:
            typ = 'component of reverse curve'
        else:
            typ = 'component of compound curve'
        for index in ids:
            record = records[index]
            record.cluster_id = 'cf_chain' + str(number)
            record.fit_diagnostics.update(mire_type=typ, chain_components=len(ids))
    return records

def curvefinder_records(xy, route_id='route', threshold_degrees=THRESHOLD_DEGREES):
    """CurveFinder2015 component records with published2012 geometry diagnostics."""
    p = np.asarray(xy, float)
    if p.ndim != 2 or p.shape[1] != 2 or (not np.isfinite(p).all()):
        raise ValueError('finite Nx2 coordinates required')
    if not 0 < threshold_degrees < 180:
        raise ValueError('bearing threshold must be between0 and180 degrees')
    if len(p) < 3:
        return []
    s = stations(p)
    if np.any(np.diff(s) <= 0):
        raise ValueError('distinct successive vertices required')
    turns = turning_angles(p)
    active = np.flatnonzero(abs(turns) > np.deg2rad(threshold_degrees)) + 1
    groups = []
    for i in active:
        if groups and i == groups[-1][-1] + 1:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    records = []
    for group in groups:
        a, b = (group[0], group[-1])
        first = float(turns[a - 1])
        last = float(turns[b - 1])
        single = a == b
        angle_point = single and abs(first) > np.pi / 4
        flags = ['published-rule reimplementation; endpoint ownership assumed', 'spiral unknown']
        circle = None if single else tangent_circle(p[a], p[a - 1], p[b], p[b + 1])
        same_direction = first * last > 0
        net = float(np.sum(turns[a - 1:b]))
        direction = int(np.sign(net))
        if single:
            a, b = (a - 1, b + 1)
            if not angle_point:
                flags.append('two-chord curve; no spiral resolution')
                if a > 0 and b < len(p) - 1:
                    circle = tangent_circle(p[a], p[a - 1], p[b], p[b + 1])
                else:
                    flags.append('exterior tangent unavailable')
        actual = float(s[b] - s[a])
        discrepancy = None if circle is None else abs(circle['theoretical_length'] - actual) / actual
        simple = bool(same_direction and discrepancy is not None and (discrepancy <= 0.025))
        if not same_direction:
            circle = None
            flags.append('uninterrupted mixed-turn run; scalar radius unavailable')
        if circle is None and (not single):
            flags.append('published tangent-circle construction unavailable')
        delta = net if circle is None else direction * circle['central_angle']
        record = Record(str(route_id), 'pending', 'cf' + str(len(records)), 'angle_point' if angle_point else 'curve', float(s[a]), float(s[b]), pc_xy=tuple(p[a]), pt_xy=tuple(p[b]), pi_xy=tuple(p[group[0]]) if angle_point else None if circle is None else circle['pi_xy'], turn=direction, delta=delta, radius=None if circle is None else circle['radius'], length=actual, tag=TAG, certificate_rule='none; published empirical baseline', intervals={}, standard_errors={}, flags=flags, fit_diagnostics=dict(method='CurveFinder2015 published rules', citations=list(CITATIONS), threshold_degrees=float(threshold_degrees), tangent_separation_metres=INDEPENDENT_TANGENT_METRES, source_vertex_range=[a, b], bearing_vertices=group, simple_2012=simple, relative_length_discrepancy=discrepancy, theoretical_length=None if circle is None else circle['theoretical_length'], max_bearing_degrees=float(np.rad2deg(max((abs(turns[i - 1]) for i in group)))), radius_method='exterior-tangent normal intersection', transition_detection='not specified beyond two-vertex transitions in2015; spiral unknown'))
        records.append(record)
    return _link_components(records)
