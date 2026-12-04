"""Radius and endpoints of a bend refitted on its own vertices."""
from copy import deepcopy
import numpy as np
from .geometry import stations
from .model_fit import circle_radius
from .uncertainty import covariance_quadratic
METHODS = ('mean', 'core', 'three_point', 'circle')

def _circle_fit(points):
    """Centered/scaled algebraic circle, followed by at most three radial GN steps."""
    points = np.asarray(points, float)
    if len(points) < 3 or not np.isfinite(points).all():
        raise ValueError('fewer than three finite core vertices')
    origin = np.mean(points, axis=0)
    scale = float(np.max(np.linalg.norm(points - origin, axis=1)))
    if scale <= 0:
        raise ValueError('coincident core vertices')
    q = (points - origin) / scale
    design = np.c_[2 * q, np.ones(len(q))]
    fit, _, rank, singular = np.linalg.lstsq(design, np.sum(q * q, axis=1), rcond=None)
    if rank < 3 or singular[-1] <= singular[0] * 1e-10:
        raise ValueError('collinear or numerically shallow core')
    squared = fit[2] + fit[:2] @ fit[:2]
    if squared <= 0:
        raise ValueError('nonpositive circle radius')
    params = np.r_[fit[:2], np.sqrt(squared)]
    for _ in range(3):
        vector = q - params[:2]
        distance = np.linalg.norm(vector, axis=1)
        if np.any(distance <= 1e-14):
            raise ValueError('circle centre coincides with a vertex')
        unit = vector / distance[:, None]
        residual = distance - params[2]
        jacobian = np.c_[-unit, -np.ones(len(q))]
        step = np.linalg.lstsq(jacobian, -residual, rcond=None)[0]
        proposal = params + step
        new_residual = np.linalg.norm(q - proposal[:2], axis=1) - proposal[2]
        if proposal[2] <= 0 or not np.isfinite(proposal).all() or new_residual @ new_residual > residual @ residual:
            break
        params = proposal
        if np.linalg.norm(step) < 1e-12 * max(1.0, np.linalg.norm(params)):
            break
    vector = q - params[:2]
    distance = np.linalg.norm(vector, axis=1)
    unit = vector / distance[:, None]
    jacobian = np.c_[-unit, -np.ones(len(q))]
    singular = np.linalg.svd(jacobian, compute_uv=False)
    if singular[-1] <= singular[0] * 1e-10:
        raise ValueError('singular local circle Jacobian')
    return (origin + scale * params[:2], float(scale * params[2]), unit, jacobian, float(scale * np.sqrt(np.mean((distance - params[2]) ** 2))))

def _circle_candidate(points, s, noise, three_point=False):
    """Radial-residual Jacobian sandwich at plug-in white+Brownian noise."""
    center, radius, unit, jacobian, residual = _circle_fit(points)
    if three_point:
        radius = float(circle_radius(points))
    chord = points[-1] - points[0]
    norm = float(np.linalg.norm(chord))
    if norm <= 0:
        raise ValueError('zero core endpoint chord')
    normal = np.array([-chord[1], chord[0]]) / norm
    response = -np.linalg.pinv(jacobian, rcond=1e-12)[2]
    weights = response * (unit @ normal)
    estimates = {} if noise is None else noise.estimates
    white = float(estimates.get('sigma_w') or 0.0)
    kappa = float(estimates.get('kappa') or 0.0)
    point = dict(kind='brownian', sigma_w2=white ** 2, kappa=kappa)
    variance = float(covariance_quadratic(point, weights, np.asarray(s) - s[0]))
    se = float(np.sqrt(max(0.0, variance)))
    return dict(radius=radius, se_radius=se, se_log_radius=se / radius, n_vertices=len(points), radial_rms=residual, center=tuple(map(float, center)), scale_rule='fixed-core radial Jacobian; lateral white+local Brownian; empirical only')

def _point_at(xy, s, station):
    return tuple((float(np.interp(station, s, xy[:, k])) for k in (0, 1)))

def _candidate(radius, se, support, **extra):
    if radius is None or not np.isfinite(radius) or radius <= 0 or (not np.isfinite(se)) or (se < 0):
        return dict(radius=None, se_radius=None, se_log_radius=None, support=list(support), status='unavailable', **extra)
    return dict(radius=float(radius), se_radius=float(se), se_log_radius=float(se / radius), support=list(support), status='ok', **extra)

def _outer_gls_candidate(diagnostic, segments, support, delta, turn):
    """Convert fixed-support GLS curvature to radius and its delta-method SE."""
    unavailable = dict(radius=None, se_radius=None, se_log_radius=None, support=list(support), status='unavailable')
    fit = diagnostic.get('outer_gls_slope') or {}
    if len(segments) < 2 or len(segments) != len(diagnostic.get('segments', [])) or fit.get('n_segments') != len(segments) or (fit.get('support') != support) or (segments[0]['pc'] != support[0]) or (segments[-1]['pt'] != support[1]) or any((a['pt'] != b['pc'] for a, b in zip(segments, segments[1:]))):
        return dict(unavailable, reason='GLS fit missing or outer support differs')
    slope, slope_se = (fit.get('slope'), fit.get('slope_se'))
    if slope is None or slope_se is None or (not np.isfinite([slope, slope_se]).all()) or (slope == 0) or (slope_se <= 0) or (np.sign(slope) != turn) or (delta is None) or (np.sign(slope) != np.sign(delta)):
        return dict(unavailable, reason='invalid GLS slope, scale or turn')
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        radius = np.divide(1.0, abs(slope))
        se_log = np.divide(slope_se, abs(slope))
        se_radius = radius * se_log
    if not np.isfinite([radius, se_log, se_radius]).all() or min(radius, se_log, se_radius) <= 0:
        return dict(unavailable, reason='invalid GLS radius or scale')
    return dict(radius=float(radius), se_radius=float(se_radius), se_log_radius=float(se_log), slope=float(slope), slope_se=float(slope_se), support=list(support), status='ok', n_headings=fit.get('n_headings'), scale_rule='fixed outer knots, local MA(1) plug-in heading covariance')

def refine_record(record, xy, noise, radius_method='mean', endpoint_convention='outer', *, _stations=None):
    """Select a radius candidate; preserve outer support unless core is explicit."""
    if radius_method not in (*METHODS, 'single_circle', 'single_circle_gls') or endpoint_convention not in ('outer', 'core'):
        raise ValueError('unknown radius method or endpoint convention')
    if radius_method in ('single_circle', 'single_circle_gls') and endpoint_convention != 'outer':
        raise ValueError(radius_method + ' requires outer endpoints')
    xy = np.asarray(xy, float)
    s = stations(xy) if _stations is None else _stations
    diagnostics = record.fit_diagnostics
    original = diagnostics.get('endpoint_candidates', {}).get('outer')
    if original is None:
        original = dict(pc_station=float(record.pc_station), pt_station=float(record.pt_station), pc_xy=record.pc_xy, pt_xy=record.pt_xy, length=float(record.length), delta=float(record.delta), standard_errors=deepcopy(record.standard_errors or {}), measure_range=record.measure_range, pi_xy=record.pi_xy, pi_station=record.pi_station, pi_abscissa=record.pi_abscissa)
    outer = deepcopy(original)
    support = [outer['pc_station'], outer['pt_station']]
    delta = outer['delta']
    mean = outer['length'] / abs(delta) if delta else record.radius
    mean_se = float(outer['standard_errors'].get('radius', 0.0))
    candidates = {'mean': _candidate(mean, mean_se, support, n_vertices=int(np.sum((s >= support[0]) & (s <= support[1]))))}
    candidates['mean']['se_log_radius'] = float(outer['standard_errors'].get('log_radius', candidates['mean']['se_log_radius']))
    segments = [seg for seg in diagnostics.get('segments', []) if np.isfinite([seg.get('pc', np.nan), seg.get('pt', np.nan), seg.get('slope', np.nan)]).all() and seg['pt'] > seg['pc'] and (abs(seg['slope']) > 1e-12) and (seg['pc'] >= support[0] - 1e-08) and (seg['pt'] <= support[1] + 1e-08)]
    core = None
    if segments:
        segment = max(segments, key=lambda v: (abs(v['slope']), v['pt'] - v['pc'], -v['pc']))
        pc, pt = (float(segment['pc']), float(segment['pt']))
        slope = float(segment['slope'])
        scale_value = segment.get('slope_se')
        slope_se = float(scale_value) if scale_value is not None else np.nan
        core_support = [pc, pt]
        ids = np.flatnonzero((s >= pc) & (s <= pt))
        radius = 1 / abs(slope)
        candidates['core'] = _candidate(radius, slope_se / (slope * slope), core_support, slope=slope, slope_se=slope_se, n_vertices=len(ids))
        h = float(np.median(np.diff(s))) if len(s) > 1 else 0.0
        grid = h / np.sqrt(12)
        core_errors = deepcopy(outer['standard_errors'])
        for key in ('pc_station', 'pt_station', 'pc_xy', 'pt_xy'):
            core_errors[key] = max(float(core_errors.get(key, 0.0)), grid)
        core_errors['length'] = float(np.hypot(core_errors['pc_station'], core_errors['pt_station']))
        core_errors['delta'] = float(np.hypot((pt - pc) * slope_se, slope * core_errors['length']))
        core = dict(pc_station=pc, pt_station=pt, pc_xy=_point_at(xy, s, pc), pt_xy=_point_at(xy, s, pt), length=pt - pc, delta=slope * (pt - pc), standard_errors=core_errors, measure_range=None, pi_xy=None, pi_station=None, pi_abscissa=None)
        for method in ('three_point', 'circle'):
            selected = ids[[0, len(ids) // 2, -1]] if method == 'three_point' and len(ids) >= 3 else ids
            try:
                value = _circle_candidate(xy[selected], s[selected], noise, three_point=method == 'three_point')
                candidates[method] = dict(**value, support=core_support, status='ok')
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                candidates[method] = dict(radius=None, se_radius=None, se_log_radius=None, support=core_support, status='unavailable', reason=str(error), n_vertices=len(selected))
    for method in METHODS[1:]:
        candidates.setdefault(method, dict(radius=None, se_radius=None, se_log_radius=None, support=support, status='unavailable', reason='no usable fitted core segment', n_vertices=0))
    selected_endpoint = core if endpoint_convention == 'core' and core is not None else outer
    actual_endpoint = 'core' if selected_endpoint is core and core is not None else 'outer'
    if endpoint_convention == 'core' and core is None:
        record.flags.append('core endpoints unavailable; using outer support')
    selected_method = 'core' if actual_endpoint == 'core' and radius_method == 'mean' else radius_method
    if radius_method in ('single_circle', 'single_circle_gls'):
        full_single = len(diagnostics.get('segments', [])) == 1 and len(segments) == 1 and (segments[0]['pc'] == support[0]) and (segments[0]['pt'] == support[1])
        selected_method = 'circle' if full_single else 'mean'
        if radius_method == 'single_circle_gls' and len(diagnostics.get('segments', [])) >= 2:
            candidates['gls_slope'] = _outer_gls_candidate(diagnostics, segments, support, delta, record.turn)
            selected_method = 'gls_slope'
    chosen = candidates[selected_method]
    if chosen['status'] != 'ok':
        record.flags.append('radius ' + selected_method + ' unavailable; using outer mean')
        selected_method = 'mean'
        chosen = candidates['mean']
        if actual_endpoint == 'core':
            selected_endpoint = outer
            actual_endpoint = 'outer'
            record.flags.append('unavailable core radius scale; restored outer support')
    for key in ('pc_station', 'pt_station', 'pc_xy', 'pt_xy', 'length', 'delta', 'measure_range', 'pi_xy', 'pi_station', 'pi_abscissa'):
        setattr(record, key, selected_endpoint[key])
    record.standard_errors = deepcopy(selected_endpoint['standard_errors'])
    record.radius = chosen['radius']
    record.standard_errors.update(radius=chosen['se_radius'], log_radius=chosen['se_log_radius'])
    diagnostics.update(radius_candidates=candidates, radius_method=selected_method, radius_requested=radius_method, endpoint_candidates=dict(outer=outer, core=core), endpoint_convention=actual_endpoint, detection_support=support, core_fraction=None if core is None else core['length'] / outer['length'])
    return record

def passes_turn_threshold(record, minimum=0.0):
    """Empirical detection threshold at plug-in noise; not eligibility/certification."""
    if minimum <= 0:
        return True
    se = (record.standard_errors or {}).get('delta')
    delta = record.delta
    if se is None or delta is None or (not np.isfinite([se, delta]).all()) or (se < 0):
        return False
    return bool(abs(delta) >= minimum * max(se, 1e-15))
