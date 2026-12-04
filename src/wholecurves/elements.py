"""Element records of a cluster with their measurements and intervals."""
import numpy as np
from .clusters import _normals, boundary_allowance, cross
from .geometry import stations
from .lineage import clean_xy, coordinate_precision
from .records import Record
from .uncertainty import covariance_quadratic, point_parameters
_PROFILE_CRITICAL = 3.841458820694124

def _point_key(point):
    return tuple((point.get(k) for k in ('kind', 'sigma_w2', 'kappa', 'ell')))

def _gradient_variance(linearization, quantity):
    if quantity in linearization.get('derived_variances', {}):
        value = linearization['derived_variances'][quantity]
        return max(0.0, float(value)) if np.isfinite(value) else np.inf
    gradient = linearization.get('derived_gradients', {}).get(quantity)
    covariance = np.asarray(linearization.get('covariance', []), float)
    if gradient is None:
        return np.inf
    g = np.asarray(gradient, float)
    if covariance.shape != (len(g), len(g)) or not np.isfinite(covariance).all() or (not np.isfinite(g).all()):
        return np.inf
    return max(0.0, float(g @ covariance @ g))

def _rank_points(problem, fit, noise, quantity='radius', minimum=3):
    """Rank finite confidence points by the full joint-fit radius functional."""
    points = [] if noise is None else list(noise.confidence_points)
    if not points:
        return dict(points=[], linearizations=[], ranks=[], all_variances=[], count=0, total_count=0, descriptive_added=False, radius_quantities=(quantity,))
    key = (fit.get('model'), tuple(sorted(fit.get('parameters', {}).items())), tuple((_point_key(p) for p in points)))
    cache = getattr(problem, '_element_linearizations', None)
    if cache is None:
        cache = {}
        problem._element_linearizations = cache
    if key not in cache:
        cache[key] = problem.batch_linearizations(fit, points, include_influence=False) if hasattr(problem, 'batch_linearizations') else [problem.local_linearization(fit, point=p) for p in points]
    linearizations = cache[key]
    variances = [_gradient_variance(l, quantity) for l in linearizations]
    order = np.argsort(-np.asarray(variances), kind='stable')[:min(max(3, minimum), len(points))]
    selected = [dict(points[i]) for i in order]
    selected_lin = [linearizations[i] for i in order]
    desc = dict(getattr(problem, 'point', point_parameters(noise)))
    added = _point_key(desc) not in {_point_key(p) for p in selected}
    if added:
        selected.append(desc)
        selected_lin.append(problem.local_linearization(fit, point=desc))
    return dict(points=selected, linearizations=selected_lin, ranks=list(map(int, order)), all_variances=variances, count=len(selected), confidence_count=len(order), total_count=len(points), descriptive_added=added, radius_quantities=(quantity,))

def _profile_selected(problem, fit, selection, quantity, critical=_PROFILE_CRITICAL):
    """Union selected legacy local-model profiles."""
    lower, upper = (np.inf, -np.inf)
    details = []
    if not selection['points']:
        return ((0.0, np.inf) if quantity.startswith('radius') else (-np.inf, np.inf), details)
    cache = getattr(problem, '_element_profiles', None)
    if cache is None:
        cache = {}
        problem._element_profiles = cache
    cache_quantity = quantity
    signature = (fit.get('model'), tuple(sorted(fit.get('parameters', {}).items())))
    for point in selection['points']:
        key = (signature, cache_quantity, _point_key(point), float(critical))
        cached = key in cache
        if not cached:
            try:
                cache[key] = problem.profile_interval(fit, quantity=quantity, point=point, critical=critical)
            except (NotImplementedError, KeyError):
                cache[key] = dict(interval=None, status='profile_unavailable')
        result = cache[key]
        interval = result.get('interval') if isinstance(result, dict) else result
        if interval is None or len(interval) != 2 or np.isnan(interval).any() or (interval[0] > interval[1]):
            interval = (0.0, np.inf) if quantity.startswith('radius') else (-np.inf, np.inf)
        lower = min(lower, float(interval[0]))
        upper = max(upper, float(interval[1]))
        details.append(dict(noise_point=dict(point), interval=tuple(map(float, interval)), status=result.get('status', 'profile') if isinstance(result, dict) else 'profile', profile_call_performed=not cached, profile_cache_hit=cached, constrained_evaluations=0 if cached else result.get('constrained_evaluations') if isinstance(result, dict) else None, conditions=result.get('conditions', []) if isinstance(result, dict) else [], global_optimum_certified=result.get('global_optimum_certified', False) if isinstance(result, dict) else False, reference_fit_converged=result.get('reference_fit_converged') if isinstance(result, dict) else None, reference_rss=result.get('reference_rss') if isinstance(result, dict) else None))
    return ((lower, upper), details)

def profile_confidence_union(problem, fit, noise, quantity='radius', minimum=3, allow_wald=True):
    """Union radius profiles over top>=3 V+ points plus the descriptive point."""
    selection = _rank_points(problem, fit, noise, quantity, minimum)
    interval, details = _profile_selected(problem, fit, selection, quantity)
    selection['radius_profile_clear'] = quantity.startswith('radius') and np.isfinite(interval).all() and (interval[0] > 0)
    return dict(interval=interval, noise_points=selection['points'], confidence_point_count=selection.get('confidence_count', 0), total_confidence_points=selection['total_count'], profile_point_count=selection['count'], ranked_indices=selection['ranks'], radius_variances=selection['all_variances'], descriptive_added=selection['descriptive_added'], profiles=details, profile_call_count=sum((d.get('profile_call_performed', False) for d in details)), profile_cache_hit_count=sum((d.get('profile_cache_hit', False) for d in details)), profile_skipped_count=sum((d.get('status') == 'skipped_due_to_already_open_union' for d in details)), rule='finite_confidence_set_top_radius_Vplus_profile_union', selection=selection)

def finite_tangent_radius_crosscheck(radius, delta, length, tangent_1, tangent_2, point, spacing):
    """white-noise, first-order finite-tangent radius cross-check."""
    base = dict(sd=None, relative_variance=None, rule='first_order_white_crosscheck', conditions='simple arc, local model, fixed memberships; unequal-tangent conservatism numerical')
    spacing = float(spacing)
    if not np.isfinite(spacing) or min(radius, length, tangent_1, tangent_2, spacing) <= 0 or delta == 0:
        return dict(base, status='unavailable_geometry')
    kind = point.get('kind')
    S0 = spacing * point.get('sigma_w2', 0.0)
    if kind == 'ou':
        ell = point.get('ell')
        S0 += spacing * point['kappa'] * ell / np.tanh(spacing / (2 * ell))
        base['conditions'] += '; OU sampled-white envelope, uniform-grid approximation'
    elif kind != 'white':
        return dict(base, status='unavailable_without_finite_white_envelope')
    variance = S0 / (delta * delta * length ** 3) * (120 + 100 * length * (1 / tangent_1 + 1 / tangent_2))
    return dict(base, status='crosscheck_only', sd=float(radius * np.sqrt(variance)), relative_variance=float(variance), sampled_S0=float(S0))

def _map_measure(value, abscissae, measures):
    """Monotone observed-abscissa -> published-polyline measure, no truth."""
    if not np.isfinite(value):
        return float(value)
    x = np.asarray(abscissae)
    y = np.asarray(measures)
    if np.any(np.diff(x) <= 0):
        from scipy.optimize import isotonic_regression
        order = np.argsort(x, kind='stable')
        x = x[order]
        y = y[order]
        x, first, count = np.unique(x, return_index=True, return_counts=True)
        y = np.add.reduceat(y, first) / count
        if len(x) == 1:
            return float(y[0])
        y = isotonic_regression(y, weights=count).x
    if value < x[0]:
        return float(y[0] + (value - x[0]) * (y[1] - y[0]) / (x[1] - x[0]))
    if value > x[-1]:
        return float(y[-1] + (value - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2]))
    return float(np.interp(value, x, y))

def _valid_interval(interval, positive=False):
    if interval is None or np.isnan(interval).any() or interval[0] > interval[1]:
        return (0.0, np.inf) if positive else (-np.inf, np.inf)
    return tuple(map(float, interval))

def _base_record(cluster, kind, pc, pt, index, report):
    rec = Record(cluster.route_id, cluster.cluster_id, f'{cluster.cluster_id}:e{index}', kind, float(pc), float(max(pc, pt)), scope='element', intervals={}, standard_errors={}, lineage_class=report.lineage_class, boundary_tier=cluster.boundary_tier, hidden_deflection_allowance=cluster.hidden_deflection_allowance, tangent_indices=cluster.tangent_indices, noise_parameters=None if report.noise is None else dict(report.noise.estimates), noise_bounds=None if report.noise is None else dict(report.noise.upper_bounds))
    rec.gate_evidence = list(cluster.gate_evidence)
    rec.test_evidence = []
    rec.fit_diagnostics = {}
    rec.profile_noise_points = []
    rec.z_radius = None
    rec.boundary_labels = cluster.boundary_labels
    return rec

def _fill_measurements(rec):
    for name in ('pc_station', 'pt_station', 'pi_station', 'radius', 'delta', 'length', 'ls_in', 'ls_out'):
        value = getattr(rec, name)
        rec.measurements[name] = dict(value=value, sd=(rec.standard_errors or {}).get(name), interval=(rec.intervals or {}).get(name), rule=rec.certificate_rule, tag=rec.tag if value is not None else 'unknown')
    for name in ('pc_xy', 'pt_xy', 'pi_xy'):
        rec.measurements[name] = dict(value=getattr(rec, name), sd=None, interval=None, rule='model-frame point; coordinate confidence region not supplied', tag=rec.tag)
    rec.measurements['coordinate_measure'] = dict(value='published polyline measure', sd=None, interval=None, rule='observed predictor-to-polyline correspondence; not true source arc length', tag='measured')

def _hidden_endpoints(xy, left, right, cluster, rec, radius_upper, spiral=False):
    """Carry boundary turning AND anchor displacement into local PC/PT."""
    allowance = [boundary_allowance(t, xy) for t in (left, right)]
    if not any((q['H'] > 0 for q in allowance)):
        return
    dl, dh = rec.intervals.get('delta', (-np.inf, np.inf))
    D = sum((q['heading'] for q in allowance))
    rec.intervals['delta'] = (dl - D, dh + D)
    for name, t, a in zip(('pc_station', 'pt_station'), (left, right), allowance):
        if a['H'] == 0:
            continue
        lo, hi = rec.intervals.get(name, (-np.inf, np.inf))
        if spiral or not np.isfinite(radius_upper) or radius_upper <= 0 or (not np.isfinite(a['heading'] + a['anchor'])):
            rec.intervals[name] = (-np.inf, np.inf)
            continue
        endpoint = getattr(rec, name)
        midpoint = (t.stations[0] + t.stations[1]) / 2
        B = a['anchor'] + abs(endpoint - midpoint) * a['heading']
        rD = radius_upper * a['heading']
        width = rD + np.sqrt(rD * rD + 2 * radius_upper * B)
        rec.intervals[name] = (lo - width, hi + width)
    rec.flags.extend(['PC_PT_hidden_boundary_local_tangency_envelope', 'radius_conditional_on_fitted_boundary_nuisance', 'PI_conditional_on_fitted_boundary_nuisance'])

def _reference_quantity(fit, key):
    if key.endswith(('1', '2')):
        components = fit.get('components', [])
        index = int(key[-1]) - 1
        return components[index].get(key[:-1]) if index < len(components) else None
    return fit.get(key)

def _quantity_interval(problem, fit, selection, key, value, z_radius, allow_profile=True):
    """Union actual profiles, or refit-centred Wald intervals at high signal."""
    variances = [_gradient_variance(l, key) for l in selection['linearizations']]
    sd = float(np.sqrt(max(variances))) if variances else np.inf
    eligible = not key.startswith('radius') and z_radius >= 10 and selection.get('radius_profile_clear', False) and selection['points'] and hasattr(problem, 'profile_reference')
    if eligible:
        if 'point_references' not in selection:
            selection['point_references'] = [problem.profile_reference(fit, point=p) for p in selection['points']]
        intervals = []
        details = []
        point_sds = []
        for point, reference in zip(selection['points'], selection['point_references']):
            if not reference.get('valid', False):
                break
            ref = reference['fit']
            linear = reference['linearization']
            zs = []
            for radius_key in selection.get('radius_quantities', ('radius',)):
                radius = _reference_quantity(ref, radius_key)
                variance = _gradient_variance(linear, radius_key)
                z = (abs(radius) / np.sqrt(variance) if variance > 0 else np.inf) if radius is not None and np.isfinite(radius) and (radius > 0) and np.isfinite(variance) else 0.0
                zs.append(z)
            center = _reference_quantity(ref, key)
            variance = _gradient_variance(linear, key)
            if not zs or min(zs) < 10 or center is None or (not np.isfinite(center)) or (not np.isfinite(variance)):
                break
            point_sd = float(np.sqrt(variance))
            interval = (float(center - 1.96 * point_sd), float(center + 1.96 * point_sd))
            intervals.append(interval)
            point_sds.append(point_sd)
            details.append(dict(noise_point=dict(point), interval=interval, status='point_refit_high_signal_Wald', reference_fit_converged=True, reference_rss=ref.get('rss'), center=float(center), sd=point_sd, z_radius=min(zs), global_optimum_certified=ref.get('global_optimum_certified', False), conditions=['local joint delta method at this noise-point refit', 'all selected reference z_R>=10; finite radius profile excludes zero']))
        if len(intervals) == len(selection['points']):
            return ((min((q[0] for q in intervals)), max((q[1] for q in intervals))), max(point_sds), details)
    if not allow_profile:
        return ((-np.inf, np.inf), sd, [])
    interval, details = _profile_selected(problem, fit, selection, key)
    return (interval, sd, details)

def _native_context(xy, left, right, result, fit=None):
    problem = result.get('problem')
    if problem is None:
        return None
    fit = result.get('selected_fit') if fit is None else fit
    cached = result.get('_element_native_context')
    if cached is not None and cached['xy'] is xy and (cached.get('fit_id') == id(fit)):
        return cached['context']
    start, stop = (left.vertex_range[0], right.vertex_range[1])
    ids = np.asarray(result.get('observation_indices', np.arange(start, stop)), int)
    measure = left.stations[0] + stations(xy[start:stop])
    sites = np.asarray(problem.stations)
    if len(sites) != len(ids) or not np.isfinite(sites).all():
        return None
    if np.any(np.diff(sites) <= 0):
        return None
    context = (problem, ids, sites, measure[ids - start])
    result['_element_native_context'] = dict(xy=xy, context=context, fit_id=id(fit))
    return context

def _local_noise_normals(xy, left, right, ids, result):
    """Exactly the closed-stage five-edge normals, restricted to this window."""
    cached = result.get('_element_noise_normals')
    if cached is not None and cached['xy'] is xy:
        return cached['normals']
    start = max(0, int(ids[0]) - 3)
    stop = min(len(xy), int(ids[-1]) + 4)
    normal = _normals(xy[start:stop], [])[ids - start]
    for tangent in (left, right):
        v = tangent.normal - tangent.coefficients[1] * tangent.direction
        normal[np.isin(ids, tangent.fit_indices)] = v / np.linalg.norm(v)
    result['_element_noise_normals'] = dict(xy=xy, normals=normal)
    return normal

def _influence_metadata(xy, left, right, cluster, result, fit, gradient, ids, x, measure):
    normal = np.asarray(result.get('frame', {}).get('normal', left.normal))
    return dict(delta_data_gradient=gradient[:, None] * normal, delta_lateral_influence=gradient, data_indices=ids, data_stations=measure, fit_noise_stations=x, fit_context_key=(cluster.route_id, cluster.cluster_id, fit['model'], tuple(sorted(fit['parameters'].items()))), noise_normals=_local_noise_normals(xy, left, right, ids, result))

def _record_from_fit(xy, left, right, cluster, report, result, fit, component=None, index=0):
    """Legacy local-model records; non-DP S uses the certified moment floor."""
    context = _native_context(xy, left, right, result, fit)
    if context is None:
        return _unresolved_record(cluster, report, 'fit_context_unavailable')
    problem, ids, x, measure = context
    values = fit if component is None else component
    model = fit['model']
    suffix = '' if component is None else str(index + 1)
    radius_key = 'radius' + suffix
    dp = report.observation_model['kind'] == 'simulation_likelihood_preferred' or 'DP_suspected' in report.flags
    established = bool(result.get('curve_established')) or (model in {'reverse', 'reverse_gap'} and 'reverse' in result.get('significant_structures', []))
    if dp:
        selection = dict(points=[], linearizations=[], ranks=[], all_variances=[], count=0, total_count=0, descriptive_added=False)
        selected = dict(interval=(0.0, np.inf), profiles=[], noise_points=[], radius_variances=[], confidence_point_count=0, profile_point_count=0)
    else:
        selected = profile_confidence_union(problem, fit, report.noise, radius_key, allow_wald=True)
        selection = selected.pop('selection')
    R = values.get('radius')
    variance = max(selected['radius_variances'], default=np.inf)
    if selection['linearizations']:
        variance = max(variance, *[_gradient_variance(l, radius_key) for l in selection['linearizations']])
    z = abs(R) / np.sqrt(variance) if R is not None and variance > 0 and np.isfinite(variance) else np.inf if R and variance == 0 else 0.0
    kind = 'arc' if component is not None else {'angle_point': 'angle point or curve', 'broken_back': 'compound', 'reverse_gap': 'reverse'}.get(model, model)
    if not established:
        kind = 'angle point or curve'
    pc = float(values.get('pc', fit.get('pc', x[0])))
    pt = float(values.get('pt', fit.get('pt', x[-1])))
    rec = _base_record(cluster, kind, _map_measure(pc, x, measure), _map_measure(pt, x, measure), index, report)
    rec.tag = ('measured' if z >= 10 else 'measured, wide') if established else 'angle point or curve'
    rec.certificate_rule = 'profile_union_joint_noise_set_conditional_local_model'
    rec.z_radius = float(z)
    rec.radius = float(R) if R is not None and established else None
    rec.delta = float(values.get('delta', fit.get('delta', cluster.delta)))
    rec.turn = int(np.sign(rec.delta))
    rec.length = float(values.get('length', pt - pc))
    pi = values.get('pi')
    pi_y = values.get('pi_y')
    rec.pi_station = _map_measure(pi, x, measure) if pi is not None and np.isfinite(pi) else None
    rec.pc_xy = tuple((np.interp(rec.pc_station, measure, xy[ids, axis]) for axis in (0, 1)))
    rec.pt_xy = tuple((np.interp(rec.pt_station, measure, xy[ids, axis]) for axis in (0, 1)))
    frame = result.get('frame', {})
    if all((k in frame for k in ('origin', 'direction', 'normal'))):
        from .model_fit import model_mean
        origin = np.asarray(frame['origin'])
        direction = np.asarray(frame['direction'])
        normal = np.asarray(frame['normal'])
        ys = model_mean(np.array([pc, pt]), fit['model'], fit['parameters'])
        rec.pc_xy = tuple(origin + pc * direction + ys[0] * normal)
        rec.pt_xy = tuple(origin + pt * direction + ys[1] * normal)
        rec.pi_xy = tuple(origin + pi * direction + pi_y * normal) if pi is not None and pi_y is not None and np.isfinite([pi, pi_y]).all() else None
    rec.intervals['radius'] = selected['interval'] if established else (0.0, selected['interval'][1])
    rec.standard_errors['radius'] = float(np.sqrt(variance))
    profiles = {'radius': selected['profiles']}
    quantities = [('pc_station', 'pc' + suffix, pc), ('pt_station', 'pt' + suffix, pt), ('delta', 'delta' + suffix, rec.delta), ('length', 'length' + suffix, rec.length)]
    if rec.pi_station is not None:
        quantities.append(('pi_station', 'pi' + suffix, pi))
    boundary_open = set()
    for field, key, value in quantities:
        if field in boundary_open:
            _, sd, details = _quantity_interval(problem, fit, selection, key, value, z if established and selected['interval'][0] > 0 else 0.0, allow_profile=False)
            interval = (-np.inf, np.inf)
            details = details + [dict(status='open_by_hidden_boundary_rule', conditions=['same final boundary envelope; conditional profile not evaluated'])]
        else:
            interval, sd, details = _quantity_interval(problem, fit, selection, key, value, z if established and selected['interval'][0] > 0 else 0.0)
        if field.endswith('_station'):
            interval = tuple((_map_measure(v, x, measure) for v in interval))
            local_scale = (_map_measure(value + 0.0001, x, measure) - _map_measure(value - 0.0001, x, measure)) / 0.0002
            sd *= abs(local_scale)
        rec.intervals[field] = _valid_interval(interval)
        rec.standard_errors[field] = sd
        profiles[field] = details
    if not established:
        rec.intervals['pc_station'] = (min(rec.intervals['pc_station'][0], cluster.pc_station), max(rec.intervals['pc_station'][1], cluster.pt_station))
        rec.intervals['pt_station'] = rec.intervals['pc_station']
    if model == 'spiral' and any((k in result.get('significant_structures', []) for k in ('spiral', 'spiral_ends'))):
        for key in ('ls_in', 'ls_out'):
            value = fit.get(key)
            if value is not None:
                rec.__dict__[key] = float(value)
                interval, sd, details = _quantity_interval(problem, fit, selection, key, value, z)
                rec.intervals[key] = (max(0.0, interval[0]), max(0.0, interval[1]))
                rec.standard_errors[key] = sd
                profiles[key] = details
    else:
        rec.flags.append('spiral_unknown_unless_significant')
    rec.profile_noise_points = selected['noise_points']
    rec.test_evidence = list(result.get('tests', []))
    if fit.get('success') is False:
        rec.flags.append('selected_fit_not_converged')
    rec.fit_diagnostics.update(profile_union=selected, profile_details=profiles, outer_tangent_rule=fit.get('outer_tangent_rule'), selected_fit_converged=fit.get('success'), selected_fit_status=fit.get('status'), selected_fit_message=fit.get('message'), global_optimum_certified=fit.get('global_optimum_certified', False), station_rule=result.get('frame', {}).get('station_rule', 'observed local abscissa'), uncertainty_condition='fixed selected local model and noise-confidence mesh; calibration/postselection qualifications remain', physical_likelihood=False, coordinate_interval_condition='observed local predictor-to-native measure map held fixed', fit_objective=fit.get('objective'), projection_order_valid=fit.get('projection_order_valid'), projection_orthogonal=fit.get('projection_orthogonal'), fit_conditions=fit.get('conditions', []))
    if selection['linearizations']:
        cache = result.setdefault('_certificate_linearization_cache', {})
        if id(fit) not in cache:
            cache[id(fit)] = problem.local_linearization(fit, point=problem.point)
        lin = cache[id(fit)]
        rec.fit_diagnostics['joint_parameter_covariance'] = np.asarray(lin.get('covariance', [])).tolist()
        rec.fit_diagnostics['parameter_names'] = lin.get('parameter_names', [])
        influence = np.asarray(lin.get('influence', []))
        gd = lin.get('derived_gradients', {}).get('delta' + suffix)
        if gd is not None and influence.ndim == 2 and (influence.shape[1] == len(ids)):
            rec.fit_diagnostics.update(_influence_metadata(xy, left, right, cluster, result, fit, np.asarray(gd) @ influence, ids, x, measure))
    if R is not None and report.noise is not None:
        spacing = float(np.median(np.diff(x)))
        point = selection['points'][0] if selection['points'] else point_parameters(report.noise)
        if model == 'arc' or component is not None:
            rec.fit_diagnostics['finite_tangent_radius_crosscheck'] = finite_tangent_radius_crosscheck(abs(R), rec.delta, rec.length, max(left.stations[1] - left.stations[0], 1e-12), max(right.stations[1] - right.stations[0], 1e-12), point, spacing)
        else:
            rec.fit_diagnostics['finite_tangent_radius_crosscheck'] = dict(sd=None, relative_variance=None, status='unavailable_not_simple_arc', rule='first_order_white_crosscheck', conditions='requires a simple arc; spiral radius has no cross-check from this law')
    _hidden_endpoints(xy, left, right, cluster, rec, rec.intervals['radius'][1], spiral=model == 'spiral' or component is not None)
    if component is not None and any(cluster.hidden_deflection_allowance):
        rec.intervals['delta'] = (-np.inf, np.inf)
        rec.flags.append('component_hidden_boundary_profile_unavailable')
    if component is not None:
        sd_delta = rec.standard_errors.get('delta', np.inf)
        rec.flags.append('parent_structure_test_is_not_individual_arc_vs_corner_significance')
        if not np.isfinite(sd_delta) or (sd_delta > 0 and abs(rec.delta) / sd_delta < 3):
            rec.fit_diagnostics['fitted_component_delta'] = rec.delta
            rec.delta = None
            rec.turn = None
            rec.radius = None
            rec.tag = 'angle point or curve'
            rec.element_type = 'angle point or curve'
            rec.intervals['radius'] = (0.0, rec.intervals['radius'][1])
            rec.flags.append('member_deflection_point_unresolved_below_z3')
        elif rec.intervals['radius'][0] <= 0:
            rec.radius = None
            rec.tag = 'angle point or curve'
            rec.element_type = 'angle point or curve'
            rec.flags.append('member_radius_profile_reaches_angle_point_boundary')
    if rec.delta is None or rec.intervals.get('delta', (-np.inf, np.inf))[0] <= 0 <= rec.intervals.get('delta', (-np.inf, np.inf))[1]:
        rec.pi_station = rec.pi_xy = None
        rec.intervals.pop('pi_station', None)
    if dp:
        rec.tag = rec.certificate_rule = 'uncertified_DP_suspected'
        rec.intervals = {}
        rec.standard_errors = {}
    relevant = [g for g in cluster.gate_evidence if g.get('candidate') == {'arc': 'curve_vs_angle', 'spiral': 'spiral_ends', 'compound': 'compound', 'reverse': 'reverse'}.get(model)]
    if relevant:
        rec.gate_verdict = relevant[0].get('verdict')
        rec.fit_diagnostics['gate_lambda_best'] = relevant[0].get('lambda_best')
    separation = result.get('fitted_separation') or {}
    rec.lambda_value = separation.get('value')
    rec.fit_diagnostics['fitted_separation'] = separation
    if separation:
        rec.flags.append('fitted_separation_is_model_conditional_at_descriptive_noise')
    _fill_measurements(rec)
    return rec

def moment_radius_box(area, delta, area_interval, delta_interval):
    """Exact single-circle inversion and monotone image of a signed A,D box."""
    from .clusters import exact_area_radius
    sign = 1.0 if delta >= 0 else -1.0
    al, ah = sorted(sign * np.asarray(area_interval, float))
    dl, dh = sorted(sign * np.asarray(delta_interval, float))
    radius = exact_area_radius(area, delta)
    if not 0 < abs(delta) < np.pi or not np.isfinite([al, ah, dl, dh]).all() or dl <= 0 or (dh >= np.pi) or (ah <= 0):
        return (radius, (0.0, np.inf))
    lower = 0.0 if al <= 0 else exact_area_radius(al, dh)
    upper = exact_area_radius(ah, dl)
    return (radius, (float(lower), float(upper)))

def _moment_floor_interval(cluster, key, z, base_z=1.96):
    """Widen existing floor endpoints, preserving every deterministic allowance."""
    old = np.asarray((cluster.intervals or {}).get(key, (-np.inf, np.inf)), float)
    sd = (cluster.standard_errors or {}).get(key)
    if sd is None:
        return tuple(old)
    extra = max(0.0, z - base_z) * np.asarray(sd, float)
    return (old[0] - extra, old[1] + extra)

def moment_element_record(xy, left, right, cluster, report, alpha=0.05):
    """: area test and moment-derived single-arc-equivalent report."""
    from scipy.stats import norm
    if not 0 < alpha < 1:
        raise ValueError('alpha must be in (0,1)')
    coordinate_boxes = {}
    floor = dict(cluster_id=cluster.cluster_id, delta=cluster.delta, pi_xy=cluster.pi_xy, pi_abscissa=cluster.pi_abscissa, area_exact=cluster.area_exact, intervals=dict(cluster.intervals or {}), standard_errors=dict(cluster.standard_errors or {}), certificate_rule=cluster.certificate_rule, flags=list(cluster.flags))
    z = float(norm.ppf(1 - alpha / 4))
    zi = float(norm.ppf(1 - alpha / 8))
    di = _moment_floor_interval(cluster, 'delta', z)
    available = cluster.pi_xy is not None and cluster.area_exact is not None and (cluster.delta is not None) and (0 < abs(cluster.delta) < np.pi) and (di[0] * di[1] > 0)
    if not available:
        rec = _unresolved_record(cluster, report, 'moment_floor_nonzero_deflection_unavailable')
        rec.intervals['radius'] = (0.0, np.inf)
        rec.intervals['pc_station'] = rec.intervals['pt_station'] = (-np.inf, np.inf)
    else:
        ai = _moment_floor_interval(cluster, 'area_exact', z)
        sign = np.sign(cluster.delta)
        signed = sorted(sign * np.asarray(ai))
        established = signed[0] > 0
        radius, ri = moment_radius_box(cluster.area_exact, cluster.delta, ai, di)
        if not established:
            ri = (0.0, ri[1])
        kind = 'curve' if established else 'angle point or curve'
        rec = _base_record(cluster, kind, cluster.pc_station, cluster.pt_station, 0, report)
        rec.radius = radius
        rec.delta = cluster.delta
        rec.turn = cluster.turn
        rec.pi_xy = cluster.pi_xy
        rec.pi_abscissa = cluster.pi_abscissa
        rec.area_exact = cluster.area_exact
        rec.length = None if radius is None else radius * abs(cluster.delta)
        rec.intervals = dict(radius=ri, delta=tuple(map(float, di)), pc_station=(-np.inf, np.inf), pt_station=(-np.inf, np.inf))
        rec.tag = ('measured' if radius and (ri[1] - ri[0]) / (2 * radius) <= 0.2 else 'measured, wide') if established else 'angle point or curve'
        rec.certificate_rule = '_joint_floor_box_Bonferroni_conditional'
        rec.test_evidence = [dict(family='angle_vs_curve_area', decision='reject' if established else 'do not reject', area_interval=tuple(map(float, ai)), delta_interval=tuple(map(float, di)), alpha=alpha, rule='signed continuous area interval excludes zero, including sampling and boundary bias')]
        if radius is not None:
            d = abs(cluster.delta)
            T = radius * np.tan(d / 2)
            pi = np.asarray(cluster.pi_xy)
            ei = _moment_floor_interval(cluster, 'area_exact', zi)
            ed = _moment_floor_interval(cluster, 'delta', zi)
            _, er = moment_radius_box(cluster.area_exact, cluster.delta, ei, ed)
            dlo, dhi = sorted(sign * np.asarray(ed))
            pilo, pihi = _moment_floor_interval(cluster, 'pi_xy', zi, 2.2414027276)
            ti = (er[0] * np.tan(dlo / 2), er[1] * np.tan(dhi / 2)) if 0 < dlo <= dhi < np.pi and np.isfinite(er).all() else (0.0, np.inf)
            native = stations(xy)
            ids = np.arange(left.vertex_range[0], right.vertex_range[1])
            endpoint_boxes = {}
            for name, t, orientation in (('pc_station', left, -1.0), ('pt_station', right, 1.0)):
                u = np.array([np.cos(t.heading), np.sin(t.heading)])
                point = pi + orientation * T * u
                projected = (xy[ids] - t.origin) @ u
                value = float((point - t.origin) @ u)
                setattr(rec, name, _map_measure(value, projected, native[ids]))
                setattr(rec, 'pc_xy' if name == 'pc_station' else 'pt_xy', tuple(point))
                if np.isfinite(np.r_[pilo, pihi, ti]).all():
                    low = float(np.sum(np.minimum((np.asarray(pilo) - t.origin) * u, (np.asarray(pihi) - t.origin) * u)))
                    high = float(np.sum(np.maximum((np.asarray(pilo) - t.origin) * u, (np.asarray(pihi) - t.origin) * u)))
                    interval = (low - ti[1], high - ti[0]) if orientation < 0 else (low + ti[0], high + ti[1])
                    rec.intervals[name] = tuple((_map_measure(v, projected, native[ids]) for v in interval))
                endpoint_boxes[name] = rec.intervals[name]
                if np.isfinite(np.r_[pilo, pihi, ti]).all():
                    offset = orientation * np.asarray(ti)[:, None] * u
                    coordinate_boxes['pc_xy' if name == 'pc_station' else 'pt_xy'] = (tuple(pilo + offset.min(0)), tuple(pihi + offset.max(0)))
                else:
                    coordinate_boxes['pc_xy' if name == 'pc_station' else 'pt_xy'] = ((-np.inf, -np.inf), (np.inf, np.inf))
            if rec.pt_station < rec.pc_station:
                rec.pc_station = cluster.pc_station
                rec.pt_station = cluster.pt_station
                rec.intervals['pc_station'] = rec.intervals['pt_station'] = (-np.inf, np.inf)
                rec.flags.append('moment_native_support_order_unavailable')
            rec.intervals['length'] = (ri[0] * min(abs(np.asarray(di))), ri[1] * max(abs(np.asarray(di))))
            rec.fit_diagnostics['endpoint_box'] = dict(area=ei, delta=ed, pi_xy=(pilo, pihi), radius=er, tangent_length=ti, condition='four-scalar Bonferroni; fixed fitted directions and observed monotone native mapping')
    rec.flags += list(cluster.flags) + ['single_arc_equivalent; spiral unknown', 'cluster_delta_PI_area_floor_retained']
    evidence = []
    for gate in cluster.gate_evidence:
        if gate.get('candidate') == 'curve_vs_angle':
            continue
        item = dict(gate)
        if str(gate.get('verdict', '')).startswith('testable'):
            item['message'] = f"inner structure possible: {gate.get('candidate')} λ_best = {gate.get('lambda_best')}"
            rec.flags.append(item['message'])
        evidence.append(item)
    rec.fit_diagnostics.update(s_scope='curve-level', method='certified moment floor', spiral_status='unknown', radius_interpretation='single_arc_equivalent; spiral unknown', inner_structure_status='subtype not asserted', untyped_candidates=evidence, cluster_floor=floor, physical_likelihood=False)
    _fill_measurements(rec)
    for name, interval in coordinate_boxes.items():
        rec.measurements[name].update(interval=interval, rule='Cartesian R,Delta,PI endpoint box; fitted outer directions conditional')
    rec.measurements['pi_xy'].update(interval=(cluster.intervals or {}).get('pi_xy'), rule=cluster.certificate_rule)
    if cluster.area_exact is not None:
        rec.measurements['area_exact'] = dict(value=cluster.area_exact, interval=(cluster.intervals or {}).get('area_exact'), sd=(cluster.standard_errors or {}).get('area_exact'), rule=cluster.certificate_rule, tag='measured', bias_bound=cluster.area_bias_bound)
    rec.measurements['radius']['interpretation'] = 'single_arc_equivalent; spiral unknown'
    rec.measurements['spiral_status'] = dict(value='unknown', interval=None, sd=None, rule='no calibrated spiral test', tag='unknown')
    return rec

def _unresolved_record(cluster, report, reason):
    rec = _base_record(cluster, 'unresolved', cluster.pc_station, cluster.pt_station, 0, report)
    rec.tag = 'unresolvable'
    rec.certificate_rule = reason
    rec.flags = [reason]
    rec.delta = cluster.delta
    rec.turn = cluster.turn
    rec.pi_xy = cluster.pi_xy
    rec.pi_abscissa = cluster.pi_abscissa
    rec.length = cluster.length
    rec.intervals = {'delta': (cluster.intervals or {}).get('delta', (-np.inf, np.inf)), 'radius': (0.0, np.inf), 'pc_station': (cluster.pc_station, cluster.pt_station), 'pt_station': (cluster.pc_station, cluster.pt_station)}
    rec.standard_errors = {'delta': (cluster.standard_errors or {}).get('delta')}
    _fill_measurements(rec)
    return rec

def attach_neighbor_delta_covariances(records, report):
    """Shared-data covariance of neighbouring fitted element deflections."""
    if report.noise is None:
        return
    points = list(report.noise.confidence_points)
    descriptive = point_parameters(report.noise)
    for a, b in zip(records[:-1], records[1:]):
        if a.tag == 'uncertified_DP_suspected' or b.tag == 'uncertified_DP_suspected':
            continue
        da = a.fit_diagnostics
        db = b.fit_diagnostics
        if 'delta_data_gradient' not in da or 'delta_data_gradient' not in db:
            continue
        ia = np.asarray(da['data_indices'])
        ib = np.asarray(db['data_indices'])
        ids = np.union1d(ia, ib)
        ga = np.zeros((len(ids), 2))
        gb = ga.copy()
        normals = ga.copy()
        s = np.zeros(len(ids))
        ja = np.searchsorted(ids, ia)
        jb = np.searchsorted(ids, ib)
        ga[ja] = da['delta_data_gradient']
        gb[jb] = db['delta_data_gradient']
        normals[ja] = da['noise_normals']
        normals[jb] = db['noise_normals']
        s[ja] = da['data_stations']
        s[jb] = db['data_stations']
        same_fit = da.get('fit_context_key') is not None and da.get('fit_context_key') == db.get('fit_context_key') and np.array_equal(ia, ib) and np.array_equal(da.get('fit_noise_stations'), db.get('fit_noise_stations'))

        def covariance(p):
            if same_fit:
                u = np.asarray(da['delta_lateral_influence'])
                v = np.asarray(db['delta_lateral_influence'])
                abscissa = np.asarray(da['fit_noise_stations'])
            else:
                if p['kind'] == 'white':
                    return float(p['sigma_w2'] * np.sum(ga * gb))
                u = np.sum(ga * normals, axis=1)
                v = np.sum(gb * normals, axis=1)
                abscissa = s
            return float((covariance_quadratic(p, u + v, abscissa) - covariance_quadratic(p, u - v, abscissa)) / 4)
        values = [covariance(p) for p in points]
        a.neighbor_delta_covariance = dict(value=covariance(descriptive), interval=(min(values), max(values)) if values else None, noise_points=len(points), rule='joint_fit_shared_data_delta_method_covariance', tag=a.tag, condition='same joint fit scalar lateral covariance' if same_fit else 'cross-fit covariance conditional on fixed observed-normal projection and native station correspondence')

def _circle_progress(path, radius):
    """minor-chord angular progress in a known circular component."""
    ratios = np.linalg.norm(np.diff(path, axis=0), axis=1) / (2 * radius)
    if np.any(ratios > 1 + 64 * np.finfo(float).eps):
        raise ValueError('chord longer than diameter')
    return np.r_[0.0, np.cumsum(2 * radius * np.arcsin(np.minimum(ratios, 1.0)))]

def exact_structure_analysis(xy, left, right, report):
    """exact observed segmentation, conditional on the retained model class."""
    from .exact_geometry import cached_exact_curve_runs
    p = np.asarray(xy, float)
    lo = left.vertex_range[1] - 1
    hi = right.vertex_range[0]
    precision = coordinate_precision(p)
    tolerance = 64 * precision
    angle_roundoff = 16 * np.finfo(float).eps
    runs = [r for r in cached_exact_curve_runs(p, report) if r['lo'] >= lo and r['hi'] - 1 <= hi]
    runs = sorted(runs, key=lambda r: (r['lo'], r['hi']))

    def heading_gap(a, b):
        return abs((a - b + np.pi) % (2 * np.pi) - np.pi)

    def chord_bound(a, b):
        length = np.linalg.norm(p[b] - p[a])
        ratio = 2 * np.sqrt(2) * precision / max(length, precision)
        return float(np.arcsin(min(1.0, ratio))) + angle_roundoff

    def heading_bound(run, side):
        if run['kind'] == 'arc':
            a, b = (run['lo'], run['hi'] - 1)
            m = a + (b - a + 1) // 2
            return 4 * (chord_bound(a, m) + chord_bound(m, b) + chord_bound(a, b))
        index = run['lo'] if side == 'start' else run['hi'] - 1
        if run['kappa0' if side == 'start' else 'kappa1'] == 0:
            return 4 * chord_bound(index - 1, index) if side == 'start' else 4 * chord_bound(index, index + 1)
        core = next((r for r in runs if r['kind'] == 'arc' and (r['hi'] - 1 == index or r['lo'] == index)), None)
        return heading_bound(core, 'end' if core['hi'] - 1 == index else 'start') if core is not None else np.inf

    def straight(a, b, h0, h1, error0, error1):
        if not np.isfinite(error0 + error1):
            return False
        if b == a:
            return heading_gap(h0, h1) <= error0 + error1 + angle_roundoff
        q = p[a:b + 1] - p[a]
        v = p[b] - p[a]
        length = np.linalg.norm(v)
        if length <= tolerance:
            return False
        direction = v / length
        heading = np.arctan2(v[1], v[0])
        error = 4 * chord_bound(a, b)
        return max(abs(q[:, 0] * direction[1] - q[:, 1] * direction[0])) <= tolerance and heading_gap(heading, h0) <= error0 + error and (heading_gap(heading, h1) <= error1 + error)
    base = dict(identified=False, groups=[], segments=runs, ambiguous=hi - lo <= 2, reason='exact_observed_segment_coverage_unavailable', conditions=['piecewise C1 tangent/circle/clothoid interpolation class', 'primitive junctions retained', 'observed concyclicity and physical Fresnel validation'])
    if not runs:
        return base
    if len(runs) == 1 and runs[0]['kind'] == 'arc' and (runs[0]['hi'] - runs[0]['lo'] < 4):
        return dict(base, ambiguous=True, reason='single_interior_vertex_family_ambiguous')
    first, last = (runs[0], runs[-1])
    if not straight(lo, first['lo'], left.heading, first['start_heading'], 4 * chord_bound(left.vertex_range[0], lo), heading_bound(first, 'start')):
        return base
    if not straight(last['hi'] - 1, hi, last['end_heading'], right.heading, heading_bound(last, 'end'), 4 * chord_bound(hi, right.vertex_range[1] - 1)):
        return base
    groups = []
    group = [first]
    for previous, current in zip(runs[:-1], runs[1:]):
        a, b = (previous['hi'] - 1, current['lo'])
        if b < a or not straight(a, b, previous['end_heading'], current['start_heading'], heading_bound(previous, 'end'), heading_bound(current, 'start')):
            return base
        if b > a:
            groups.append(group)
            group = []
        group.append(current)
    groups.append(group)
    return dict(base, identified=True, groups=groups, ambiguous=False, reason='validated_exact_combinatorial_segments')

def exact_gate_evidence(xy, left, right, report, candidates):
    """Zero-noise structure gate; no Gaussian profile or bootstrap is used."""
    analysis = exact_structure_analysis(xy, left, right, report)
    identified = analysis['identified']
    ambiguous = analysis['ambiguous']
    value = np.inf if identified else 0.0 if ambiguous else None
    verdict = 'testable' if identified else 'unresolvable' if ambiguous else 'testable, boundary'
    return [dict(candidate=c, lambda_best=value, lambda_lower=value if value is not None else 0.0, lambda_upper=value if value is not None else np.inf, lambda_best_kind='exact_combinatorial_identifiability', verdict=verdict, threshold=9.0, argmax_parameters=None, noise_point=None, maximum_certified=identified, parameter_box={'mode': 'exact_observed_segmentation'}, evaluations=0, noise_points_supplied=0, noise_points_nondominated=0, assumptions=list(analysis['conditions']), exact_identified=identified, exact_reason=analysis['reason']) for c in candidates]

def _segment_moments(segment, start=0.0):
    L = float(segment['length'])
    k = float(segment['kappa0'])
    rate = (float(segment['kappa1']) - k) / L
    mass = k * L + rate * L * L / 2
    first = k * L * L / 2 + rate * L ** 3 / 3
    second = k * L ** 3 / 3 + rate * L ** 4 / 4
    return np.array([mass, start * mass + first, start * start * mass + 2 * start * first + second])

def _exact_group_record(xy, left, cluster, report, segments, index, native_start, native):
    """Compose exact physical curvature moments, then map native measures."""
    signs = {int(np.sign(_segment_moments(r)[0])) for r in segments}
    circles = [r for r in segments if r['kind'] == 'arc']
    spirals = [r for r in segments if r['kind'] == 'clothoid']
    radii = [float(r['radius']) for r in circles]
    kind = 'reverse' if len(signs) > 1 else 'compound' if len(radii) > 1 else 'spiral' if spirals else 'arc'
    lo, hi = (segments[0]['lo'], segments[-1]['hi'] - 1)
    rec = _base_record(cluster, kind, native[lo - native_start], native[hi - native_start], index, report)
    rec.pc_xy = tuple(xy[lo])
    rec.pt_xy = tuple(xy[hi])
    rec.length = sum((float(r['length']) for r in segments))
    moments = np.zeros(3)
    physical = []
    mapped = []
    offset = 0.0
    for r in segments:
        moments += _segment_moments(r, offset)
        u = np.asarray(r['vertex_stations'], float) + offset
        v = native[r['lo'] - native_start:r['hi'] - native_start]
        if physical:
            u = u[1:]
            v = v[1:]
        physical.extend(u)
        mapped.extend(v)
        offset += float(r['length'])
    rec.delta = float(moments[0])
    rec.turn = int(np.sign(rec.delta))
    rec.raw_moments = tuple(map(float, moments))
    rec.radius = radii[0] if len(radii) == 1 else None
    rec.ls_in = sum((float(r['length']) for r in spirals if abs(r['kappa1']) > abs(r['kappa0'])))
    rec.ls_out = sum((float(r['length']) for r in spirals if abs(r['kappa1']) < abs(r['kappa0'])))
    if abs(rec.delta) > 1e-12:
        mu = float(moments[1] / rec.delta)
        if 0 <= mu <= rec.length:
            rec.pi_station = _map_measure(mu, physical, mapped)
        ha, hb = (segments[0]['start_heading'], segments[-1]['end_heading'])
        a = np.array([np.cos(ha), np.sin(ha)])
        b = np.array([np.cos(hb), np.sin(hb)])
        determinant = cross(a, b)
        if abs(determinant) > 1e-12:
            rec.pi_xy = tuple(xy[lo] + cross(xy[hi] - xy[lo], b) / determinant * a)
    else:
        rec.jog = float(-moments[1])
    rec.tag = 'measured'
    rec.lambda_value = np.inf
    rec.gate_verdict = 'testable'
    rec.z_radius = np.inf if rec.radius is not None else None
    rec.certificate_rule = 'exact_observed_combinatorial_geometry_conditional_model_class'
    rec.flags = ['exact_no_statistical_test', 'component_membership_recovered_from_observed_geometry', 'retained_C1_tangent_circle_clothoid_model_class']
    rec.fit_diagnostics = dict(exact_classification=kind, segments=[{k: r.get(k) for k in ('lo', 'hi', 'kind', 'length', 'kappa0', 'kappa1', 'residual', 'conditions')} for r in segments], conditions=['exact vertices', 'retained C1 piecewise tangent/circle/clothoid junctions', 'validated observed concyclicity and physical Fresnel residuals'], native_measure='physical segment station correspondence mapped to published chord measure', raw_moment_origin='element PC in recovered physical arc length', physical_curvature_mean_relative_to_PC=float(moments[1] / rec.delta) if abs(rec.delta) > 1e-12 else None)
    if abs(rec.delta) > 1e-12 and rec.pi_station is None:
        rec.flags.append('native_PI_measure_outside_recovered_element_unavailable')
    for key in ('pc_station', 'pt_station', 'pi_station', 'delta', 'radius', 'length', 'ls_in', 'ls_out', 'jog'):
        value = getattr(rec, key)
        if value is not None:
            rec.intervals[key] = (value, value)
            rec.standard_errors[key] = 0.0
    if len(segments) > 1:
        children = []
        for j, r in enumerate(segments):
            child = _exact_group_record(xy, left, cluster, report, [r], j, native_start, native)
            child.scope = 'primitive'
            child.element_id = f'{rec.element_id}:p{j}'
            child.element_type = 'spiral' if r['kind'] == 'clothoid' else 'arc'
            children.append(child)
        rec.components = tuple(children)
    _fill_measurements(rec)
    return rec

def _exact_ambiguous_record(xy, left, right, cluster, report, reason):
    """Finite vertices do not bound a family-independent hidden core radius."""
    rec = _base_record(cluster, 'angle point or curve', cluster.pc_station, cluster.pt_station, 0, report)
    rec.tag = 'angle point or curve'
    rec.delta = cluster.delta
    rec.pi_xy = cluster.pi_xy
    rec.lambda_value = 0.0
    rec.gate_verdict = 'unresolvable'
    rec.radius = None
    rec.certificate_rule = 'exact_single_interior_vertex_family_ambiguity'
    rec.intervals = dict(radius=(0.0, np.inf), pc_station=(left.stations[0], right.stations[1]), pt_station=(left.stations[0], right.stations[1]))
    rec.flags = [reason, 'circle_through_three_points_is_conditional_on_known_circular_family']
    rec.fit_diagnostics = dict(radius_range_rule='open family-independent range; hidden piecewise curvature cannot be bounded from one interior vertex')
    _fill_measurements(rec)
    return rec

def _exact_records(xy, left, right, cluster, report, component_labels):
    if report.observation_model['kind'] != 'exact':
        return _labelled_exact_records(xy, left, right, cluster, report, component_labels)
    if component_labels is not None:
        return _labelled_exact_records(xy, left, right, cluster, report, component_labels)
    analysis = exact_structure_analysis(xy, left, right, report)
    if not analysis['identified']:
        if analysis['ambiguous']:
            return [_exact_ambiguous_record(xy, left, right, cluster, report, analysis['reason'])]
        rec = _unresolved_record(cluster, report, analysis['reason'])
        rec.fit_diagnostics['exact_conditions'] = analysis['conditions']
        return [rec]
    start = left.vertex_range[0]
    native = left.stations[0] + stations(xy[start:right.vertex_range[1]])
    records = [_exact_group_record(xy, left, cluster, report, group, i, start, native) for i, group in enumerate(analysis['groups'])]
    if len(records) > 1:
        sign = {r.turn for r in records}
        structure = 'reverse_with_tangent' if len(sign) > 1 else 'broken_back'
        for rec in records:
            rec.fit_diagnostics['cluster_structure'] = structure
    return records

def _labelled_exact_records(xy, left, right, cluster, report, component_labels):
    """exact geometry, with its component-label conditions retained."""
    from .model_fit import exact_radius_from_tangents
    from .model_fit import exact_spiral_length
    from .model_fit import circle_radius
    start = left.vertex_range[0]
    s = left.stations[0] + stations(xy[start:right.vertex_range[1]])
    lo = left.vertex_range[1] - 1
    hi = right.vertex_range[0]
    labels = {} if component_labels is None else dict(component_labels)
    model = labels.get('model')
    pc = int(labels.get('pc', labels.get('ts', lo)))
    pt = int(labels.get('pt', labels.get('st', hi)))
    if labels and model not in {'arc', 'symmetric_spiral', 'spiral'}:
        return [_unresolved_record(cluster, report, 'unsupported_exact_component_family')]
    if not 0 <= lo <= pc <= pt <= hi < len(xy):
        return [_unresolved_record(cluster, report, 'invalid_component_labels')]
    if any(cluster.hidden_deflection_allowance):
        return [_unresolved_record(cluster, report, 'exact_boundary_directions_not_fixed_with_positive_H')]
    if cluster.pi_xy is None:
        return [_unresolved_record(cluster, report, 'exact_parallel_or_unresolved_outer_lines')]
    pi = np.asarray(cluster.pi_xy)
    delta = float(cluster.delta)
    scale = max(1.0, np.linalg.norm(xy[pt] - xy[pc]))
    tolerance = max(1e-10, 128 * coordinate_precision(xy) / scale)
    if pc == pt:
        rec = _base_record(cluster, 'angle_point', s[pc - start], s[pt - start], 0, report)
        rec.pc_xy = rec.pt_xy = tuple(xy[pc])
        rec.pi_xy = tuple(pi)
        rec.pi_station = float(s[pc - start])
        rec.delta = delta
        rec.turn = int(np.sign(delta))
        rec.length = 0.0
        rec.tag = 'measured'
        rec.certificate_rule = 'exact_zero_length_angle_point_fixed_outer_lines'
        rec.intervals = {k: (getattr(rec, k), getattr(rec, k)) for k in ('pc_station', 'pt_station', 'pi_station', 'delta', 'length')}
        rec.standard_errors = {k: 0.0 for k in rec.intervals}
        _fill_measurements(rec)
        return [rec]
    path = xy[pc:pt + 1]
    try:
        for point, t in ((xy[pc], left), (xy[pt], right)):
            v = t.direction + t.coefficients[1] * t.normal
            o = t.origin + t.coefficients[0] * t.normal
            if abs(cross(v, point - o)) / np.linalg.norm(v) > tolerance * scale:
                raise ValueError('labelled endpoint off tangent')
        if model in {'symmetric_spiral', 'spiral'}:
            if not all((k in labels for k in ('sc', 'cs'))):
                raise ValueError('spiral labels missing SC/CS')
            sc, cs = (int(labels['sc']), int(labels['cs']))
            if not pc < sc < cs < pt or cs - sc + 1 < 3:
                raise ValueError('labelled circular core needs >=3 vertices')
            core = xy[sc:cs + 1]
            R = circle_radius(core, tolerance=tolerance)
            ta, tb = (np.linalg.norm(pi - xy[pc]), np.linalg.norm(pi - xy[pt]))
            if abs(ta - tb) > tolerance * max(ta, tb, 1.0):
                raise ValueError('symmetric spiral tangent lengths disagree')
            result = exact_spiral_length(R, delta, (ta + tb) / 2, labelled=True, core_vertices=core, tolerance=tolerance)
            kind = 'spiral'
            L = R * abs(delta) + result['ls_in']
            if not 0 < result['ls_in'] < R * abs(delta):
                raise ValueError('positive spiral and circular core required')
            progress = _circle_progress(core, R)
            expected = R * abs(delta) - result['ls_in']
            if abs(progress[-1] - expected) > tolerance * max(R, 1.0):
                raise ValueError('labelled core angle inconsistent with symmetric SAS')
            pi_measure = float(np.interp(progress[-1] / 2, progress, s[sc - start:cs - start + 1]))
        else:
            labelled = model == 'arc'
            if not labelled and len(path) < 4:
                raise ValueError('unknown family needs more than a three-point circle')
            result = exact_radius_from_tangents(pi, xy[pc], xy[pt], delta, tolerance=tolerance)
            R = result['radius']
            L = result['length']
            kind = 'arc'
            if len(path) >= 3:
                Rc = circle_radius(path, tolerance=tolerance)
                if abs(R - Rc) > tolerance * max(R, Rc, 1.0):
                    raise ValueError('circle witness not tangent to the observed endpoints')
            if not labelled:
                result['conditions'] += '; circular interpolation family conditional on >=4-point concyclicity and endpoint tangency witness'
            progress = _circle_progress(path, R)
            if abs(progress[-1] - L) > tolerance * max(R, 1.0):
                raise ValueError('circle progress inconsistent with minor arc deflection')
            pi_measure = float(np.interp(L / 2, progress, s[pc - start:pt - start + 1]))
    except (ValueError, KeyError, np.linalg.LinAlgError):
        rec = _unresolved_record(cluster, report, 'exact_component_identifiability_conditions_unavailable')
        rec.flags += ['spiral_unknown_without_known_family_and_component_labels', '_needs_labelled_components_and_three_core_vertices']
        return [rec]
    rec = _base_record(cluster, kind, s[pc - start], s[pt - start], 0, report)
    rec.pc_xy = tuple(xy[pc])
    rec.pt_xy = tuple(xy[pt])
    rec.pi_xy = tuple(pi)
    rec.pi_station = pi_measure
    rec.delta = delta
    rec.turn = int(np.sign(delta))
    rec.radius = float(R)
    rec.length = float(L)
    if kind == 'spiral':
        rec.ls_in = result['ls_in']
        rec.ls_out = result['ls_out']
    rec.tag = 'measured'
    rec.certificate_rule = '_exact_labelled_geometry' if labels else 'exact_circle_witness_conditional_family'
    rec.z_radius = np.inf
    rec.fit_diagnostics = dict(conditions=result['conditions'], component_labels_supplied=bool(labels), native_measure='published polyline chord measure; length is recovered geometric length', pi_measure_rule='curvature-mean point mapped by circular angular progress onto native chord measure; symmetric SAS uses the labelled core midpoint')
    rec.flags = ['exact_no_statistical_test', 'spiral_unknown_unless_labelled_symmetric_family'] if kind == 'arc' else ['known_symmetric_spiral_family_and_labelled_core']
    if not labels:
        rec.flags.append('circular_family_is_conditional_without_external_component_labels')
    for name in ('pc_station', 'pt_station', 'pi_station', 'delta', 'radius', 'length', 'ls_in', 'ls_out'):
        value = getattr(rec, name)
        if value is not None:
            rec.intervals[name] = (value, value)
            rec.standard_errors[name] = 0.0
    _fill_measurements(rec)
    return [rec]

def _corridor_records(xy, left, right, cluster, report):
    """fixed polygon, matched-abscissa corridor, simple arcs only."""
    from .model_fit import corridor_radius_interval
    fixed = report.observation_model.get('fixed_tangent_polygon')
    if not fixed or any(cluster.hidden_deflection_allowance) or cluster.pi_xy is None:
        rec = _unresolved_record(cluster, report, 'corridor_fixed_polygon_certificate_unavailable')
        rec.flags += ['inner_structures_not_tested_corridor', 'fixed_true_tangent_polygon_required']
        return [rec]
    origin = left.origin + left.coefficients[0] * left.normal
    direction = left.direction + left.coefficients[1] * left.normal
    direction /= np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]])
    ids = np.arange(left.vertex_range[0], right.vertex_range[1])
    x = (xy[ids] - origin) @ direction
    y = (xy[ids] - origin) @ normal
    metadata = fixed if isinstance(fixed, dict) else {}
    delta = float(metadata.get('delta', np.tan(cluster.delta)))
    center = float(metadata.get('center', (np.asarray(cluster.pi_xy) - origin) @ direction))
    width = report.observation_model.get('corridor_half_width')
    if width is None or not np.isfinite(width) or np.any(np.diff(x) <= 0):
        return [_unresolved_record(cluster, report, 'matched_abscissa_corridor_unavailable')]
    try:
        bounds = corridor_radius_interval(x, y, delta, center, width, incoming=metadata.get('incoming', (0.0, 0.0)))
    except ValueError:
        return [_unresolved_record(cluster, report, 'matched_abscissa_corridor_unavailable')]
    if bounds['interval'] is None:
        return [_unresolved_record(cluster, report, 'empty_simple_arc_corridor_set')]
    rl, rh = bounds['interval']
    ll, lh = bounds['length_interval']
    s = left.stations[0] + stations(xy[ids])
    midpoint = (ll + lh) / 2 if np.isfinite(lh) else ll
    pc = center - midpoint / 2
    pt = center + midpoint / 2
    rec = _base_record(cluster, 'arc' if rl > 0 else 'angle point or curve', _map_measure(pc, x, s), _map_measure(pt, x, s), 0, report)
    rec.tag = 'measured, wide' if rl > 0 else 'angle point or curve'
    rec.radius = (rl + rh) / 2 if rl > 0 and np.isfinite(rh) else None
    rec.delta = delta
    rec.turn = int(np.sign(delta))
    rec.length = float(midpoint)
    rec.pi_station = _map_measure(center, x, s)
    incoming = metadata.get('incoming', (0.0, 0.0))
    ordinate = lambda u: incoming[0] + incoming[1] * (u - x[0])
    rec.pc_xy = tuple(origin + pc * direction + ordinate(pc) * normal)
    rec.pt_xy = tuple(origin + pt * direction + (ordinate(pt) + delta * (pt - center)) * normal)
    rec.pi_xy = tuple(origin + center * direction + ordinate(center) * normal)
    rec.certificate_rule = '_fixed_polygon_matched_abscissa_simple_arc_set'
    rec.intervals = dict(radius=(rl, rh), length=(ll, lh), delta=(delta, delta), pi_station=(rec.pi_station, rec.pi_station), pc_station=tuple((_map_measure(v, x, s) for v in (center - lh / 2, center - ll / 2))), pt_station=tuple((_map_measure(v, x, s) for v in (center + ll / 2, center + lh / 2))))
    rec.flags = ['inner_structures_not_tested_corridor', 'simple_arc_local_model_and_fixed_true_polygon_conditional']
    rec.fit_diagnostics = dict(conditions=bounds['conditions'], endpoint_point_rule='representative feasible simple-arc member at midpoint feasible length; set intervals remain the certificate')
    _fill_measurements(rec)
    return [rec]

def element_records(xy, left, right, cluster, report, ladder_result=None, component_labels=None):
    """Step6 element view, preserving unresolved structure and cluster floor."""
    p = clean_xy(xy)
    model = report.observation_model['kind']
    dp = model == 'simulation_likelihood_preferred' or 'DP_suspected' in report.flags
    if model in {'exact', 'exact_plus_corridor'}:
        records = _exact_records(p, left, right, cluster, report, component_labels)
    elif model == 'corridor':
        records = _corridor_records(p, left, right, cluster, report)
    elif not dp and model == 'likelihood':
        records = [moment_element_record(p, left, right, cluster, report)]
    elif ladder_result is None or not ladder_result.get('selected_fit') or ladder_result.get('selected_model') == 'unknown':
        records = [_unresolved_record(cluster, report, 'unresolvable_or_fit_unavailable')]
        if ladder_result is not None:
            rec = records[0]
            rec.test_evidence = list(ladder_result.get('tests', []))
            rec.fit_diagnostics.update(ladder_status=ladder_result.get('status'), selected_model=ladder_result.get('selected_model'))
            rec.flags.extend(ladder_result.get('flags', []))
    else:
        result = ladder_result
        fit = result['selected_fit']
        if not result.get('curve_established') and fit['model'] == 'angle_point':
            fit = result.get('fits', {}).get('arc', fit)
        components = fit.get('components', [])
        if fit['model'] in {'broken_back', 'reverse_gap'} and len(components) == 2:
            records = [_record_from_fit(p, left, right, cluster, report, result, fit, c, i) for i, c in enumerate(components)]
        elif fit['model'] in {'compound', 'reverse'} and len(components) == 2:
            primitive = [_record_from_fit(p, left, right, cluster, report, result, fit, c, i) for i, c in enumerate(components)]
            for i, c in enumerate(primitive):
                c.scope = 'primitive'
                c.element_id = f'{cluster.cluster_id}:p{i}'
            rec = _base_record(cluster, fit['model'], primitive[0].pc_station, primitive[-1].pt_station, 0, report)
            rec.components = tuple(primitive)
            rec.pc_xy = primitive[0].pc_xy
            rec.pt_xy = primitive[-1].pt_xy
            rec.delta = float(fit['delta'])
            rec.turn = int(np.sign(rec.delta))
            rec.length = fit.get('length')
            rec.tag = 'measured' if all((c.tag == 'measured' for c in primitive)) else 'measured, wide'
            rec.certificate_rule = 'joint_inner_fit_component_profile_unions'
            rec.lambda_value = (result.get('fitted_separation') or {}).get('value')
            rec.test_evidence = list(result.get('tests', []))
            rec.profile_noise_points = primitive[0].profile_noise_points
            rec.intervals = dict(pc_station=primitive[0].intervals.get('pc_station', (-np.inf, np.inf)), pt_station=primitive[-1].intervals.get('pt_station', (-np.inf, np.inf)))
            rec.fit_diagnostics = dict(fitted_model=fit['model'], fitted_gap=fit['parameters'].get('gap'), joint_covariance=primitive[0].fit_diagnostics.get('joint_parameter_covariance'), covariance_condition='shared affine, amplitudes and junction included; no independent-component approximation', fitted_separation=result.get('fitted_separation'))
            problem, ids, x, measure = _native_context(p, left, right, result, fit)
            points = []
            for c in primitive:
                for point in c.profile_noise_points:
                    if _point_key(point) not in {_point_key(q) for q in points}:
                        points.append(point)
            selection = dict(points=points, linearizations=problem.batch_linearizations(fit, points, include_influence=False) if points else [], radius_quantities=('radius1', 'radius2'), radius_profile_clear=all((np.isfinite(c.intervals.get('radius', (0.0, np.inf))).all() and c.intervals['radius'][0] > 0 for c in primitive)))
            z = min((c.z_radius or 0.0 for c in primitive))
            di, ds, _ = _quantity_interval(problem, fit, selection, 'delta', rec.delta, z)
            D = sum((boundary_allowance(t, p)['heading'] for t in (left, right)))
            rec.intervals['delta'] = (di[0] - D, di[1] + D)
            rec.standard_errors['delta'] = ds
            pi, pi_y = (fit.get('pi'), fit.get('pi_y'))
            if pi is not None and pi_y is not None and (np.min(x) <= pi <= np.max(x)) and (not rec.intervals['delta'][0] <= 0 <= rec.intervals['delta'][1]):
                rec.pi_station = _map_measure(pi, x, measure)
                frame = result['frame']
                rec.pi_xy = tuple(np.asarray(frame['origin']) + pi * np.asarray(frame['direction']) + pi_y * np.asarray(frame['normal']))
                interval, sd, _ = _quantity_interval(problem, fit, selection, 'pi', pi, z)
                rec.intervals['pi_station'] = tuple((_map_measure(v, x, measure) for v in interval))
                measure_scale = abs((_map_measure(pi + 0.0001, x, measure) - _map_measure(pi - 0.0001, x, measure)) / 0.0002)
                rec.standard_errors['pi_station'] = sd * measure_scale
            if not dp:
                lin = result.get('_certificate_linearization_cache', {}).get(id(fit))
                if lin is not None and 'delta' in lin.get('derived_gradients', {}):
                    gradient = np.asarray(lin['derived_gradients']['delta']) @ np.asarray(lin['influence'])
                    rec.fit_diagnostics.update(_influence_metadata(p, left, right, cluster, result, fit, gradient, ids, x, measure))
            gate_candidate = {'broken_back': 'tangent_gap', 'reverse_gap': 'reverse'}.get(fit['model'], fit['model'])
            gate = next((g for g in cluster.gate_evidence if g.get('candidate') == gate_candidate), None)
            if gate:
                rec.gate_verdict = gate.get('verdict')
                rec.fit_diagnostics['gate_lambda_best'] = gate.get('lambda_best')
            attach_neighbor_delta_covariances(primitive, report)
            _fill_measurements(rec)
            records = [rec]
        else:
            records = [_record_from_fit(p, left, right, cluster, report, result, fit)]
        attach_neighbor_delta_covariances(records, report)
    if dp:
        for rec in records:
            rec.tag = rec.certificate_rule = 'uncertified_DP_suspected'
            rec.intervals = {}
            rec.standard_errors = {}
            rec.profile_noise_points = []
            rec.neighbor_delta_covariance = None
            _fill_measurements(rec)
            for c in rec.components or ():
                c.tag = c.certificate_rule = 'uncertified_DP_suspected'
                c.intervals = {}
                c.standard_errors = {}
                c.profile_noise_points = []
                c.neighbor_delta_covariance = None
                _fill_measurements(c)
    if not dp and 'DP_possible' in report.flags:
        for rec in records:
            apply_selection_allowance(rec, p, report)
    return records

def selection_bias_allowance(radius, sigma, h0, delta):
    """top-level outward mean-offset approximation, policy."""
    from scipy.integrate import quad
    from scipy.special import ndtr
    from scipy.special import log_ndtr
    if min(radius, sigma, h0) < 0 or h0 == 0:
        raise ValueError('invalid allowance inputs')
    k = max(1, int(np.ceil(2 * np.sqrt(2 * radius * sigma) / h0)))
    expected = 0.0 if k == 1 else quad(lambda x: -np.expm1(k * log_ndtr(x)) - ndtr(-x) ** k, 0.0, max(12.0, np.sqrt(2 * np.log(k)) + 8), epsabs=1e-08)[0]
    b = float(sigma * expected)
    d = abs(delta)
    return dict(k=k, h0_m=h0, sigma_m=sigma, outward_offset_m=b, radius_margin_m=16 * b / d ** 2 if d > 0 else np.inf, endpoint_margin_m=8 * b / d if d > 0 else np.inf, condition='approximate top-level mean selection offset; not a high-probability DP bound')

def apply_selection_allowance(rec, xy, report):
    """Widen delivered intervals without altering the retained cluster floor."""
    c = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    h0 = float(np.min(c[c > 0])) / 4
    noise = report.noise
    e = {} if noise is None else noise.estimates
    sigma = float(np.sqrt(e.get('sigma_w', 0.0) ** 2 + (e.get('sigma_c') or 0.0) ** 2 if e.get('fitted_family') == 'ou' and noise.model == 'ou' else e.get('sigma_w', 0.0) ** 2 + 2 * e.get('kappa', 0.0) * h0))
    radius = rec.radius or rec.equivalent_radius
    if radius is None or not np.isfinite(radius) or rec.delta is None:
        rec.flags.append('DP_possible; selection-bias allowance unavailable')
        return
    allowance = selection_bias_allowance(radius, sigma, h0, rec.delta)
    for key, margin in [('radius', allowance['radius_margin_m']), ('pc_station', allowance['endpoint_margin_m']), ('pt_station', allowance['endpoint_margin_m'])]:
        if key in (rec.intervals or {}):
            lo, hi = rec.intervals[key]
            rec.intervals[key] = (max(0.0, lo - margin) if key == 'radius' else lo - margin, hi + margin)
    if rec.intervals and 'radius' in rec.intervals and ('delta' in rec.intervals):
        lo, hi = rec.intervals['radius']
        d = sorted(abs(np.asarray(rec.intervals['delta'])))
        rec.intervals['length'] = (lo * d[0], hi * d[1]) if np.isfinite([lo, hi, *d]).all() else (0.0, np.inf)
    rec.flags.append('DP_possible; selection-bias allowance applied')
    rec.tag = str(rec.tag) + '; DP_possible; selection-bias allowance applied'
    rec.fit_diagnostics['selection_bias_allowance'] = allowance
    for key, interval in (rec.intervals or {}).items():
        if key in rec.measurements:
            rec.measurements[key].update(interval=interval, tag=rec.tag)
    for key in ('pc_xy', 'pt_xy'):
        item = rec.measurements.get(key, {})
        if item.get('interval') is not None:
            lo, hi = np.asarray(item['interval'])
            margin = allowance['endpoint_margin_m']
            item.update(interval=(lo - margin, hi + margin), tag=rec.tag)
