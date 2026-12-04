"""Split of a bend into components at significant junctions, including reverse curves (Section 3.4)."""
from dataclasses import replace
from functools import lru_cache
from math import ceil
from time import perf_counter
import numpy as np
from .bend_test import bend_records
from .geometry import stations
from .records import Record
from .refinement import passes_turn_threshold, refine_record
from .segmentation import apply_conformal, filter_calibrated_bends, heading_covariance, local_line
ALPHA = 0.05
DRAWS = 399
TAG = 'measured, calibrated (conformal calibration)'

def effective_count(diagonal, off):
    """Participation ratio of the standardized MA(1) heading covariance."""
    n = len(diagonal)
    if n == 0:
        return 0.0
    adjacent_rho2 = np.square(off) / (diagonal[:-1] * diagonal[1:])
    return n * n / (n + 2 * np.sum(adjacent_rho2))

def effective_penalty(floor, base):
    """Dimensionless weighted RSS penalty, already in the layer's noise units."""
    sizes = []
    for route, report in zip(floor.routes, floor.layer_report.route_reports):
        xy = route.source_mapping.xy
        if report.lineage_class.startswith('S') and len(xy) >= 4:
            _, _, diagonal, off = heading_covariance(xy, report.noise)
            sizes.append(effective_count(diagonal, off))
    n = float(np.median(sizes)) if sizes else 2.0
    return (float(base * np.log(max(2.0, n))), n)

@lru_cache(maxsize=32)
def _draws(n):
    return np.random.default_rng(16016).standard_normal((DRAWS, n))

def _bootstrap_critical(weights, var, off, ses):
    """Gaussian max-contrast calibration conditional on chord design."""
    scaled = weights / ses[:, None]
    covariance = scaled * var @ scaled.T
    cross = scaled[:, :-1] * off @ scaled[:, 1:].T
    covariance += cross + cross.T
    covariance = (covariance + covariance.T) / 2
    try:
        factor = np.linalg.cholesky(covariance + np.eye(len(weights)) * 1e-12)
    except np.linalg.LinAlgError:
        value, vector = np.linalg.eigh(covariance)
        factor = vector * np.sqrt(np.maximum(value, 0.0))
    null_max = np.max(np.abs(_draws(len(weights)) @ factor.T), axis=1)
    k = ceil((DRAWS + 1) * (1 - ALPHA)) - 1
    return float(np.partition(null_max, k)[k])

def _slope_weights(design, selected, variance):
    w = selected / variance
    centre = w @ design / np.sum(w, axis=1)
    centered = design - centre[:, None]
    return w * centered / np.sum(w * centered ** 2, axis=1)[:, None]

def _slope_se(weights, var, off):
    variances = weights ** 2 @ var + 2 * (weights[:, :-1] * weights[:, 1:]) @ off
    return np.sqrt(np.maximum(variances, 1e-28))

def _junction(pc, pt, headings, knots, spec):
    """Return the strongest resolved junction and its two local heading fits."""
    if spec.get('split_component') == 'hinge':
        boundary = hinge_junction(pc, pt, headings, knots, spec)
        if boundary is not None or not spec.get('split_reverse'):
            return boundary
        spec = dict(spec, split_component=False)
    x, y, var, off = headings
    lo = int(np.searchsorted(x, pc, side='left'))
    hi = int(np.searchsorted(x, pt, side='right'))
    x, y, var, off = (x[lo:hi], y[lo:hi], var[lo:hi], off[lo:max(lo, hi - 1)])
    if len(x) < 6:
        return None
    positions = (x[:-1] + x[1:]) / 2
    candidates = np.arange(3, len(x) - 2)
    min_length = spec['minimum_length']
    valid = (positions[candidates - 1] - pc >= min_length) & (pt - positions[candidates - 1] >= min_length)
    candidates = candidates[valid]
    if not len(candidates):
        return None
    fixed = np.array([np.searchsorted(x, k) for k in knots if pc < k < pt], dtype=int)
    component = spec.get('split_component', False)
    reverse = bool(spec.get('split_reverse'))
    if component != 'scan' and (not reverse):
        candidates = np.intersect1d(candidates, fixed)
    elif len(candidates) > 32:
        grid = candidates[np.linspace(0, len(candidates) - 1, 32).astype(int)]
        candidates = np.union1d(grid, np.intersect1d(candidates, fixed)) if component is True else grid
    if not len(candidates):
        return None
    left = np.arange(len(x)) < candidates[:, None]
    a = _slope_weights(x - x[0], left, var)
    b = _slope_weights(x - x[0], ~left, var)
    slopes_a, slopes_b = (a @ y, b @ y)
    difference = b - a
    contrast_se = _slope_se(difference, var, off)
    z = np.abs(slopes_b - slopes_a) / contrast_se
    same = slopes_a * slopes_b > 0
    above_tangent = np.minimum(np.abs(slopes_a), np.abs(slopes_b)) >= spec['tangent_slope']
    compound_ok = same & bool(component)
    if component is True:
        compound_ok &= np.isin(candidates, fixed)
    reverse_ok = ~same & reverse
    if np.any(reverse_ok):
        reverse_ok &= (np.abs(slopes_a) > 1.959963985 * _slope_se(a, var, off)) & (np.abs(slopes_b) > 1.959963985 * _slope_se(b, var, off))
    allowed = above_tangent & (compound_ok | reverse_ok)
    j = int(np.argmax(z))
    if not allowed[j] or z[j] < 1.959963985:
        return None
    cutoff = _bootstrap_critical(difference, var, off, contrast_se)
    if z[j] <= cutoff:
        return None
    cut = int(candidates[j])
    split = float(positions[cut - 1])
    left_fit = local_line(x[:cut], y[:cut], var[:cut], off[:cut - 1])
    right_fit = local_line(x[cut:], y[cut:], var[cut:], off[cut:])
    error = 0.0
    for _, cov, origin in (left_fit, right_fit):
        v = np.array([1.0, split - origin])
        error += float(v @ cov @ v)
    h = x[cut] - x[cut - 1]
    endpoint_se = np.sqrt(max(0.0, error) / (slopes_b[j] - slopes_a[j]) ** 2 + h * h / 12)
    return dict(station=split, endpoint_se=float(endpoint_se), statistic=float(z[j]), cutoff=cutoff, n_candidates=len(candidates), kind='compound' if same[j] else 'reverse')

def _piece(parent, pc, pt, se_pc, se_pt, heads, xy, s, noise, spec, index, parent_info):
    x, y, var, off = heads
    a = np.searchsorted(x, pc, side='left')
    b = np.searchsorted(x, pt, side='right')
    fit, cov, centre = local_line(x[a:b], y[a:b], var[a:b], off[a:b - 1])
    slope = float(fit[1])
    length = pt - pc
    if abs(slope) < 1e-12:
        return None
    delta, radius = (slope * length, 1 / abs(slope))
    slope_se = np.sqrt(max(0.0, cov[1, 1]))
    length_se = np.hypot(se_pc, se_pt)
    delta_se = length * slope_se
    log_se = np.hypot(length_se / length, delta_se / abs(delta))
    h = float(np.median(np.diff(x[a:b])))
    est = noise.estimates
    pos_var = (est.get('sigma_w') or 0.0) ** 2 + 2 * (est.get('kappa') or 0.0) * h
    points = np.column_stack([np.interp([pc, pt], s, xy[:, i]) for i in (0, 1)])
    theta = fit[0] + slope * (np.array([pc, pt]) - centre)
    directions = np.column_stack([np.cos(theta), np.sin(theta)])
    system = np.column_stack([directions[0], -directions[1]])
    pi = None
    if abs(np.linalg.det(system)) > 1e-06:
        distance = np.linalg.solve(system, points[1] - points[0])[0]
        pi = tuple(points[0] + directions[0] * distance)
    seg = dict(pc=pc, pt=pt, slope=slope, slope_se=float(slope_se))
    diagnostics = dict(method='fixed-support component heading', arc_slope=slope, knots=[pc, pt], segments=[seg], spec=dict(spec), split_parent=parent_info)
    if 'layer_retained_h' in parent.fit_diagnostics:
        diagnostics['layer_retained_h'] = parent.fit_diagnostics['layer_retained_h']
    return Record(route_id=parent.route_id, cluster_id=parent.cluster_id, element_id=f'{parent.element_id}.c{index}', element_type='curve', pc_station=pc, pt_station=pt, pc_xy=tuple(points[0]), pt_xy=tuple(points[1]), pi_xy=pi, delta=delta, radius=radius, turn=int(np.sign(delta)), length=length, lineage_class=parent.lineage_class, tag='point estimate; calibration pending', certificate_rule='none; empirical component estimate', flags=list(parent.flags), standard_errors=dict(radius=radius * log_se, log_radius=log_se, length=length_se, delta=delta_se, pc_station=se_pc, pt_station=se_pt, pc_xy=np.sqrt(se_pc ** 2 + pos_var), pt_xy=np.sqrt(se_pt ** 2 + pos_var)), fit_diagnostics=diagnostics)

def components(parent, heads, xy, s, noise, spec):
    """Split an empirical bend at conditional slope contrasts; preserve parent identity."""
    pc, pt = (parent.pc_station, parent.pt_station)
    segments = parent.fit_diagnostics.get('segments', ())
    knots = [seg['pt'] for seg in segments[:-1]]
    if not knots and (not spec.get('split_reverse')) and (spec.get('split_component') not in ('scan', 'hinge_empty')):
        return [parent]
    pending = [(pc, pt)]
    cuts = {}
    while pending:
        start, end = pending.pop()
        bound = _junction(start, end, heads, knots, spec)
        if bound is not None:
            k = bound['station']
            cuts[k] = bound
            pending.extend([(start, k), (k, end)])
    if not cuts:
        return [parent]
    ordered = sorted(cuts)
    ends = [pc, *ordered, pt]
    errors = [parent.standard_errors['pc_station'], *(cuts[k]['endpoint_se'] for k in ordered), parent.standard_errors['pt_station']]
    meta = dict(id=parent.element_id, pc=pc, pt=pt, delta=parent.delta, decisions=[cuts[k] for k in ordered])
    children = [_piece(parent, a, b, sa, sb, heads, xy, s, noise, spec, i, meta) for i, (a, b, sa, sb) in enumerate(zip(ends, ends[1:], errors, errors[1:]))]
    return [parent] if any((r is None for r in children)) else children

def component_records(data, spec, calibration=None, method='solver', route_filter=None, transfer=False):
    """version of the empirical view. Evaluate bend test on each final component."""
    start = perf_counter()
    split = bool(spec.get('split_component') or spec.get('split_reverse'))
    changed = split or spec.get('split_penalty', False)
    if not changed:
        view, _ = bend_records(data, spec, calibration, method, route_filter, transfer)
        if calibration and calibration.get('source') == 'conformal calibration':
            for route in view.routes:
                for record in route.elements:
                    record.tag = TAG
        return (view, perf_counter() - start)
    configured = dict(spec, bend_significance=False)
    if spec.get('split_penalty'):
        penalty, n = effective_penalty(data['floor'], spec['penalty'])
        configured.update(penalty=penalty, split_effective_headings=n)
    unfiltered, _ = bend_records(data, configured, None, method, route_filter, transfer)
    rejected = list(unfiltered.calibrated_rejections)
    views = []
    for source, route, report in zip(data['routes'], unfiltered.routes, unfiltered.layer_report.route_reports):
        rows = route.elements
        if split and rows:
            xy = route.source_mapping.xy
            s = stations(xy)
            heads = heading_covariance(xy, report.noise, _stations=s)
            rows = []
            for parent in route.elements:
                children = components(parent, heads, xy, s, report.noise, configured)
                for record in children:
                    if record is not parent:
                        if not passes_turn_threshold(record, spec.get('minimum_turn_z', 0.0)):
                            record.fit_diagnostics['minimum_turn_z'] = spec['minimum_turn_z']
                            rejected.append((len(views), record))
                            continue
                        refine_record(record, xy, report.noise, radius_method=spec.get('radius_method', 'mean'), endpoint_convention=spec.get('endpoint_convention', 'outer'), _stations=s)
                        if source.measures is not None:
                            record.measure_range = tuple(route.source_mapping.to_source_measure([record.pc_station, record.pt_station], source.measures))
                    rows.append(record)
        if calibration:
            for record in rows:
                apply_conformal(record, calibration, transfer=transfer)
                if calibration.get('source') == 'conformal calibration':
                    record.tag = TAG
        views.append(replace(route, elements=rows, clusters=rows))
    view = replace(unfiltered, routes=views)
    view.calibrated_rejections = rejected
    if spec.get('bend_significance'):
        if calibration is None:
            raise ValueError('bend test requires calibration')
        view = filter_calibrated_bends(view)
    return (view, perf_counter() - start)

def hinge_junction(pc, pt, headings, knots, spec):
    """Test equal curvature by a continuous linear spline at existing PELT knots."""
    mid, angle, diag, adjacent = headings
    lo = int(np.searchsorted(mid, pc, side='left'))
    hi = int(np.searchsorted(mid, pt, side='right'))
    x, y = (mid[lo:hi], angle[lo:hi])
    v, off = (diag[lo:hi], adjacent[lo:max(lo, hi - 1)])
    minimum = spec['minimum_length']
    candidate = np.array([k for k in knots if min(k - pc, pt - k) >= minimum], dtype=float)
    counts = np.searchsorted(x, candidate)
    candidate = candidate[(counts >= 2) & (len(x) - counts >= 2)]
    if len(candidate) == 0:
        return None
    w = 1 / v
    center = w @ x / w.sum()
    t = x - center
    slope_weights = w * t / (w @ np.square(t))
    ramps = np.maximum(x[None, :] - candidate[:, None], 0.0)
    ramp_slopes = ramps @ slope_weights
    residual = ramps - (ramps @ w / w.sum())[:, None] - ramp_slopes[:, None] * t
    information = residual * residual @ w
    keep = information > 0.0
    if not np.any(keep):
        return None
    candidate, residual, ramp_slopes = (candidate[keep], residual[keep], ramp_slopes[keep])
    weights = residual * w / information[keep, None]
    se = _slope_se(weights, v, off)
    change = weights @ y
    z = np.abs(change) / se
    j = int(np.argmax(z))
    slope_left = float(slope_weights @ y - change[j] * ramp_slopes[j])
    slope_right = slope_left + change[j]
    if z[j] < 1.959963985 or slope_left * slope_right <= 0 or min(abs(slope_left), abs(slope_right)) < spec['tangent_slope']:
        return None
    cutoff = _bootstrap_critical(weights, v, off, se)
    if z[j] <= cutoff:
        return None
    split = float(candidate[j])
    cut = int(np.searchsorted(x, split))
    indicator = (x > split).astype(float)
    step = indicator - indicator @ w / w.sum() - indicator @ slope_weights * t
    step -= indicator @ weights[j] * residual[j]
    step_info = step * step @ w
    if step_info <= 0.0:
        return None
    loc_weights = -w * step / (step_info * change[j])
    loc_se = _slope_se(loc_weights[None, :], v, off)[0]
    h = x[cut] - x[cut - 1]
    return dict(station=split, endpoint_se=float(np.hypot(loc_se, h / np.sqrt(12))), statistic=float(z[j]), cutoff=cutoff, n_candidates=len(candidate), slope_left=slope_left, slope_right=float(slope_right), kind='compound', contrast='continuous fixed-knot heading hinge')
