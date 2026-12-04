"""Moment estimates and starting values of the element fits."""
import numpy as np
from .clusters import _normals, exact_area_radius, line_geometry, sampling_area_correction
from .geometry import stations
from .lineage import clean_xy
from .uncertainty import covariance_quadratic
_GX, _GW = np.polynomial.legendre.leggauss(3)

def _integrals(x, y, center=0.0):
    """Integrate a piecewise-linear ordinate times powers 0..2 exactly."""
    dx = np.diff(x)
    u = (_GX + 1) / 2
    xx = x[:-1, None] + dx[:, None] * u
    yy = y[:-1, None] * (1 - u) + y[1:, None] * u
    basis = (xx - center)[None, :, :] ** np.arange(3)[:, None, None]
    quad = basis * _GW[None, None, :] * dx[None, :, None] / 2
    value = np.sum(quad * yy, axis=(1, 2))
    weights = np.zeros((3, len(x)))
    weights[:, :-1] += np.sum(quad * (1 - u), axis=2)
    weights[:, 1:] += np.sum(quad * u, axis=2)
    return (value, weights)

def _offset_payload(path, left, right, beta):
    """/ include the hull of support AND PI."""
    pa, va = line_geometry(left, beta[:2])
    pb, vb = line_geometry(right, beta[2:])
    unit = va / np.linalg.norm(va)
    normal = np.array([-unit[1], unit[0]])
    q = path.copy()
    q[0] = pa + va * ((q[0] - pa) @ va) / (va @ va)
    q[-1] = pb + vb * ((q[-1] - pb) @ vb) / (vb @ vb)
    x = (q - pa) @ unit
    y = (q - pa) @ normal
    if len(x) < 2 or np.any(np.diff(x) <= 0) or abs(vb @ unit) < 1e-10:
        return None
    slope = float(vb @ normal / (vb @ unit))
    delta = float(np.arctan2(va[0] * vb[1] - va[1] * vb[0], va @ vb))
    yi, wy = _integrals(x, y)
    a, b = (x[0], x[-1])
    raw = np.array([delta, b * slope - y[-1] + y[0], b * b * slope - 2 * (b * y[-1] - a * y[0]) + 2 * yi[0], b ** 3 * slope - 3 * (b * b * y[-1] - a * a * y[0]) + 6 * yi[1]])
    raw_weights = np.vstack((np.zeros(len(x)), np.zeros(len(x)), 2 * wy[0], 6 * wy[1]))
    raw_weights[2, 0] += 2 * a
    raw_weights[2, -1] -= 2 * b
    raw_weights[3, 0] += 3 * a * a
    raw_weights[3, -1] -= 3 * b * b
    raw_weights[1, 0] += 1
    raw_weights[1, -1] -= 1
    result = dict(x=x, y=y, unit=unit, normal=normal, raw=raw, raw_weights=raw_weights, delta=delta)
    if abs(slope) < 1e-12:
        return result
    mu = float(x[-1] - y[-1] / slope)
    xx = x.copy()
    yy = y.copy()
    left_added = mu < x[0]
    right_added = mu > x[-1]
    if left_added:
        xx = np.r_[mu, xx]
        yy = np.r_[0.0, yy]
    if right_added:
        xx = np.r_[xx, mu]
        yy = np.r_[yy, 0.0]
    values, weights = _integrals(xx, yy, mu)
    for k in range(3):
        values[k] -= slope * max(0.0, xx[-1] - mu) ** (k + 2) / (k + 2)
    if left_added:
        weights = weights[:, 1:]
    if right_added:
        weights = weights[:, :-1]
    result.update(mu=mu, offset=values, weights=weights)
    return result

def _grid_moment_correction(payload, path, left, right, correction):
    """Carry step-2 M0 correction and its leading weighted analogues."""
    if not correction:
        return np.zeros(3)
    e = np.diff(path, axis=0)
    c = np.linalg.norm(e, axis=1)
    if abs(correction) <= 64 * np.finfo(float).eps * max(1.0, float(np.sum(c) ** 2)):
        return np.array([correction, 0.0, 0.0])
    heading = np.unwrap(np.r_[left.heading, np.arctan2(e[:, 1], e[:, 0]), right.heading])
    turn = np.diff(heading)
    chord_turn = (turn[:-1] + turn[1:]) / 2
    chord_turn[0] += turn[0] / 2
    chord_turn[-1] += turn[-1] / 2
    local = -chord_turn * c * c / 12
    local += (correction - local.sum()) * c / c.sum()
    midpoint = (payload['x'][:-1] + payload['x'][1:]) / 2 - payload.get('mu', 0.0)
    return np.array([correction, np.dot(local, midpoint), np.dot(local, midpoint ** 2)])

def _rough_combination(derivatives, standard_errors):
    """Worst-correlation first-order SD envelope, not a confidence interval."""
    total = 0.0
    for d, sd in zip(derivatives, standard_errors):
        if d == 0:
            continue
        if sd is None or not np.isfinite([d, sd]).all():
            return np.inf
        total += abs(float(d)) * float(sd)
    return float(total)

def _sd(value):
    return float(value) if value is not None and np.isfinite(value) else np.inf

def _moment_variances(noise, gradient, s, normals):
    """Batch finite-point variances with the existing covariance contraction."""
    result = np.full(len(gradient), np.inf)
    if noise is None or not noise.confidence_points:
        return result
    valid = np.isfinite(gradient).all(axis=(1, 2))
    if not valid.any():
        return result
    g = gradient[valid]
    lateral = np.sum(g * normals[None, :, :], axis=2)
    isotropic = np.sum(g * g, axis=(1, 2))
    lateral_square = np.sum(lateral * lateral, axis=1)
    brown = None
    ou = {}
    maximum = np.full(len(g), -np.inf)
    for point in noise.confidence_points:
        kind = point['kind']
        white = point['sigma_w2']
        if kind == 'white':
            value = white * isotropic
        elif kind == 'brownian':
            if brown is None:
                brown = covariance_quadratic(dict(kind='brownian', sigma_w2=0.0, kappa=1.0), lateral, s)
            value = white * lateral_square + point['kappa'] * brown
        else:
            ell = point['ell']
            if ell not in ou:
                ou[ell] = covariance_quadratic(dict(kind='ou', sigma_w2=0.0, kappa=1.0, ell=ell), lateral, s)
            value = white * lateral_square + point['kappa'] * ou[ell]
        maximum = np.maximum(maximum, value)
    result[valid] = maximum
    return result

def estimate_moments(xy, left, right, cluster, report):
    """Estimate M0..M2 from data offsets; raw moments for zero mass."""
    p = clean_xy(xy)
    s = stations(p)
    lo = left.vertex_range[1] - 1
    hi = right.vertex_range[0]
    result = dict(delta=float(cluster.delta), mu=cluster.pi_abscissa, M0=cluster.area_exact, M1=None, M2=None, m2=cluster.m2, m3=None, m4=None, kurtosis=None, length_equivalent=cluster.equivalent_length, raw_curvature_moments=None, jog=cluster.jog, rough_sd={}, certificate=False, condition='/fixed-abscissa local small-angle offsets; provisional, not a certificate', flags=[])
    if hi <= lo:
        result['flags'].append('insufficient_offset_support')
        return result
    path = p[lo:hi + 1]
    beta = np.r_[left.coefficients, right.coefficients]
    core = _offset_payload(path, left, right, beta)
    if core is None:
        result['flags'].append('non_graph_window_higher_moments_unavailable')
        return result
    result['raw_curvature_moments'] = tuple(core['raw'])
    result['raw_origin'] = float(left.stations[0])
    result['flags'].append('angular_mass_and_graph_higher_moments_agree_only_locally')
    result['abscissa_convention'] = 'graph x from fitted incoming anchor along fitted line, labeled by left.stations[0]; cluster mu reference agrees to leading fitted-slope order'
    result['jog'] = -float(core['raw'][1])
    result['window_length'] = float(core['x'][-1] - core['x'][0])
    result['rough_sd']['delta'] = _sd((cluster.standard_errors or {}).get('delta'))
    result['rough_sd']['mu'] = _sd((cluster.standard_errors or {}).get('pi_abscissa'))
    clear = cluster.pi_xy is not None and 'offset' in core
    if clear:
        correction = _grid_moment_correction(core, path, left, right, float(cluster.area_bias_correction or 0.0))
        values = core['offset'] + correction
        if cluster.area_exact is not None:
            values[0] = cluster.area_exact
        result.update(M0=float(values[0]), M1=float(values[1]), M2=float(values[2]), grid_correction=tuple(correction), local_mu=core['mu'])
        result['flags'].append('higher_moment_grid_correction_is_leading_order')
    else:
        area_correction, _, _ = sampling_area_correction(path, result['delta'], report)
        correction = _grid_moment_correction(core, path, left, right, area_correction)
        result['grid_correction'] = tuple(correction)
    raw = core['raw'].copy()
    raw[2] += 2 * correction[0]
    raw[3] += 6 * (correction[1] + core.get('mu', 0.0) * correction[0])
    result['raw_curvature_moments'] = tuple(raw)
    exact = report.observation_model['kind'] in {'exact', 'exact_plus_corridor'}
    if exact:
        errors = np.zeros(6)
    elif report.observation_model['kind'] == 'corridor' or report.noise is None or (not report.noise.confidence_points):
        errors = np.full(6, np.inf)
    else:
        ids = np.unique(np.r_[left.fit_indices, np.arange(lo, hi + 1), right.fit_indices])
        G = np.zeros((4, len(ids), 2))
        for offset, t in ((0, left), (2, right)):
            G[offset:offset + 2, np.searchsorted(ids, t.fit_indices)] = t.weights[:, :, None] * (t.normal - t.coefficients[1] * t.direction)
        jac = np.zeros((6, 4))
        for k in range(4):
            step = 1e-05 if k % 2 == 0 else 1e-07
            up = beta.copy()
            down = beta.copy()
            up[k] += step
            down[k] -= step
            u = _offset_payload(path, left, right, up)
            v = _offset_payload(path, left, right, down)
            if u is None or v is None:
                jac[:, k] = np.inf
                continue
            jac[3:, k] = (u['raw'][1:] - v['raw'][1:]) / (2 * step)
            if clear and 'offset' in u and ('offset' in v):
                jac[:3, k] = (u['offset'] - v['offset']) / (2 * step)
        valid = np.isfinite(jac).all(axis=1)
        gradient = np.full((6, len(ids), 2), np.inf)
        gradient[valid] = np.einsum('ab,bij->aij', jac[valid], G)
        weights = np.vstack((core.get('weights', np.zeros((3, len(path)))), core['raw_weights'][1:]))
        weights[:, 0] = weights[:, -1] = 0.0
        gradient[:, np.searchsorted(ids, np.arange(lo, hi + 1))] += weights[:, :, None] * core['normal']
        normals = _normals(p, [left, right])[ids]
        errors = np.sqrt(_moment_variances(report.noise, gradient, s[ids], normals))
    if clear:
        errors[0] = _sd((cluster.standard_errors or {}).get('area_exact', errors[0]))
        for key, sd in zip(('M0', 'M1', 'M2'), errors[:3]):
            result['rough_sd'][key] = float(sd)
        d = result['delta']
        A = result['M0']
        m1 = result['M1']
        m2offset = result['M2']
        sd = result['rough_sd']['delta']
        if abs(d) > 1e-12:
            result.update(m2=2 * A / d, m3=6 * m1 / d, m4=12 * m2offset / d)
            for key, factor, M, se in [('m2', 2, A, errors[0]), ('m3', 6, m1, errors[1]), ('m4', 12, m2offset, errors[2])]:
                result['rough_sd'][key] = _rough_combination([factor / d, -factor * M / d ** 2], [se, sd])
            if A != 0:
                kurt = 3 * d * m2offset / A ** 2
                result['kurtosis'] = kurt
                result['rough_sd']['kurtosis'] = _rough_combination([3 * m2offset / A ** 2, 3 * d / A ** 2, -2 * kurt / A], [sd, errors[2], errors[0]])
            if result['m2'] > 0:
                result['length_equivalent'] = float(np.sqrt(12 * result['m2']))
    result['rough_sd']['raw_curvature_moments'] = (result['rough_sd']['delta'], *map(float, errors[3:]))
    result['rough_sd']['jog'] = float(errors[3])
    if any(getattr(cluster, 'hidden_deflection_allowance', (0.0, 0.0))):
        result['flags'].append('rough_sd_excludes_hidden_boundary_allowance')
    return result

def prony_from_raw(raw, origin=0.0, scale=1.0, condition_limit=100000000.0):
    """two-atom moment inversion through a 2x2 system."""
    raw = np.asarray(raw, float)
    scale = max(abs(float(scale)), 1e-12)
    if raw.shape != (4,) or not np.isfinite(raw).all():
        return dict(status='invalid_moments', value=None, condition_number=np.inf)
    m = raw / scale ** np.arange(4)
    system = np.array([[m[0], m[1]], [m[1], m[2]]])
    cond = float(np.linalg.cond(system))
    if not np.isfinite(cond) or cond > condition_limit:
        return dict(status='ill_conditioned', value=None, condition_number=cond)
    a0, a1 = np.linalg.solve(system, -m[2:])
    disc = a1 * a1 - 4 * a0
    if disc <= 0:
        return dict(status='nonreal_or_merged_atoms', value=None, condition_number=cond)
    roots = np.sort(np.array([-a1 - np.sqrt(disc), -a1 + np.sqrt(disc)]) / 2)
    weights = np.linalg.solve(np.array([[1.0, 1.0], roots]), m[:2])
    return dict(status='initial', value=dict(delta1=float(weights[0]), mu1=float(origin + scale * roots[0]), delta2=float(weights[1]), mu2=float(origin + scale * roots[1])), condition_number=cond)

def _entry(value=None, rough_sd=None, status='initial', rule='', conditions='fixed local model and segmentation; rough SD excludes hidden-boundary, sampling and model bias', **kwargs):
    return dict(value=value, rough_sd=rough_sd, status=status, rule=rule, certificate=False, conditions=conditions, **kwargs)

def _testable(gates, name):
    return next((g for g in gates if g.get('candidate') == name and str(g.get('verdict', '')).startswith('testable')), None)

def initialize_cluster(xy, left, right, cluster, report, gate_records, moments=None):
    """Closed-form starting values for the curve fit."""
    m = estimate_moments(xy, left, right, cluster, report) if moments is None else moments
    out = {}
    d = m['delta']
    A = m.get('M0')
    sd = m.get('rough_sd', {})
    sdD = sd.get('delta', np.inf)
    sdA = sd.get('M0', np.inf)
    positive = m.get('m2') is not None and m['m2'] > 0 and (A is not None) and (abs(d) > 1e-12)
    L = np.sqrt(12 * m['m2']) if positive else None
    sL = _rough_combination([L / (2 * A), -L / (2 * d)], [sdA, sdD]) if positive else np.inf
    R = exact_area_radius(A, d) if A is not None else None
    if R is not None:
        f = A / R ** 2
        derivative = 0.5 * np.tan(d / 2) ** 2
        sR = _rough_combination([R / (2 * A), -R * derivative / (2 * f)], [sdA, sdD])
    else:
        sR = np.inf
    out['L0'] = _entry(None if L is None else float(L), sL, 'initial' if L is not None else 'nonpositive_signed_m2', 'equivalent arc; local model')
    out['R0'] = _entry(R, sR, 'initial' if R is not None else 'outside_single_arc_domain', 'exact single-arc equivalent')
    Rlin = L / abs(d) if L is not None else None
    out['R_linear'] = _entry(Rlin, _rough_combination([1 / abs(d), -(Rlin or 0) / d], [sL, sdD]) if Rlin is not None else np.inf, 'initial' if Rlin is not None else 'unavailable', '')
    bound = float(np.sqrt(np.pi * np.pi / (np.pi * np.pi - d * d))) if 0 < abs(d) < np.pi else np.inf
    ratio = None if R is None or Rlin is None else Rlin / R
    ratio_sd = _rough_combination([ratio * (0.5 * derivative / f - 1.5 / d)], [sdD]) if ratio is not None else np.inf
    out['linear_consistency'] = _entry(ratio, ratio_sd, rule='area-only one-way bound', single_arc_ratio_bound=(1.0, bound), conditions='one-way 0<abs(delta)<pi; no higher-moment error bound')
    spiral = _testable(gate_records, 'spiral_ends')
    kurt = m.get('kurtosis')
    out['spiral_share'] = _entry(status='null-space', rule='spiral gate not testable')
    if spiral:
        if kurt is None or not 1.8 <= kurt <= 2.4 or (not positive):
            out['spiral_share'] = _entry(status='outside_symmetric_spiral_domain', rule='')
        else:
            c = 5 * (3 - kurt) / 6
            p = np.sqrt(max(0.0, (1 - c) / (c + np.sqrt(max(0.0, 2 * c - 1)))))
            derivative = 4.8 * p * (1 - p * p) / (1 + p * p) ** 3
            sp = sd.get('kurtosis', np.inf) / derivative if derivative > 1e-12 else np.inf
            Lt = L / np.sqrt(1 + p * p)
            sLt = _rough_combination([1 / np.sqrt(1 + p * p), -L * p / (1 + p * p) ** 1.5], [sL, sp])
            out['spiral_share'] = _entry(float(p), float(sp), rule='symmetric local model', lengths=dict(Ls=float(p * Lt), Lc=float((1 - p) * Lt), Lt=float(Lt)), lengths_rough_sd=dict(Lt=sLt, Ls=_rough_combination([p, Lt], [sLt, sp]), Lc=_rough_combination([1 - p, -Lt], [sLt, sp])), conditions='symmetric SAS assumption; no large-angle kurtosis bound')
    out['two_atoms'] = _entry(status='null-space', rule='pair/reverse gate not testable')
    pair = _testable(gate_records, 'one_vs_two') or _testable(gate_records, 'reverse')
    if pair:
        centered = m.get('M1') is not None and m.get('mu') is not None
        raw = np.array([d, 0.0, 2 * A, 6 * m['M1']]) if centered else np.asarray(m.get('raw_curvature_moments') if m.get('raw_curvature_moments') is not None else [], float)
        raw_sd = np.array([sdD, 0.0, 2 * sdA, 6 * sd.get('M1', np.inf)]) if centered else np.asarray(sd.get('raw_curvature_moments', [np.inf] * 4))
        origin = m['mu'] if centered else m.get('raw_origin', 0.0)
        scale = max(float(cluster.length or 1.0), 1.0)
        prony = prony_from_raw(raw, origin, scale)
        psd = None
        if prony['value'] is not None:
            keys = ('delta1', 'mu1', 'delta2', 'mu2')
            derivatives = np.zeros((4, 4))
            for k in range(4):
                step = max(abs(raw[k]) * 1e-05, scale ** k * 1e-07)
                up = raw.copy()
                down = raw.copy()
                up[k] += step
                down[k] -= step
                pu = prony_from_raw(up, origin, scale)
                pd = prony_from_raw(down, origin, scale)
                if pu['value'] is None or pd['value'] is None:
                    derivatives[:, k] = np.inf
                else:
                    derivatives[:, k] = [(pu['value'][name] - pd['value'][name]) / (2 * step) for name in keys]
            psd = {key: _rough_combination(row, raw_sd) for key, row in zip(keys, derivatives)}
            for key in ('mu1', 'mu2'):
                psd[key] += sd.get('mu', np.inf) if centered else 0.0
        out['two_atoms'] = _entry(prony['value'], psd, prony['status'], 'two-atom moment initializer', condition_number=prony['condition_number'])
    out['junction'] = _entry(status='null-space', rule='no testable compound/gap/reverse geometry')
    junction = next((g for name in ('tangent_gap', 'reverse', 'compound') if (g := _testable(gate_records, name))), None)
    if junction:
        q = junction.get('argmax_parameters') or junction.get('parameters') or {}
        required = ('kappa1', 'kappa2', 'T', 'L1', 'L2', 'gap_start')
        if not isinstance(q, dict) or not all((k in q for k in required)):
            out['junction'] = _entry(status='unavailable_gate_geometry', rule='permissive gate has no finite parameter point')
        else:
            k1, k2, T, L1, L2, start = (float(q[k]) for k in required)
            contrast = k1 - k2
            if abs(contrast) > 1e-12:
                gamma = -k2 * T / contrast
                inside = -L1 < gamma < T + L2
                rel = sdD / max(abs(k1 * L1) + abs(k2 * L2), 1e-12) + sL / max(float(L or cluster.length or 1.0), 1.0)
                sg = _rough_combination([k2 * T / contrast ** 2, -k1 * T / contrast ** 2, -k2 / contrast], [abs(k1) * rel if k1 else 0.0, abs(k2) * rel if k2 else 0.0, abs(T) * rel if T else 0.0]) + sd.get('mu', np.inf)
                out['junction'] = _entry(start + gamma if inside else None, sg, 'initial' if inside else 'outside_arcs', 'fixed nonzero contrast; gate-box provisional geometry', gamma=gamma, gap_start=start, conditions='-L1<gamma<T+L2; leading small-gap expansion is not uniform near equal curvature')
            else:
                out['junction'] = _entry(status='equal_curvature_singular', rule='')
    out['reverse_zero_net'] = _entry(dict(jog=m.get('jog'), raw_moments=m.get('raw_curvature_moments'), origin=m.get('raw_origin')), dict(jog=sd.get('jog'), raw_moments=sd.get('raw_curvature_moments')), rule='fixed-origin raw offset moments', conditions='when delta is unresolved, no PI or normalized moment is initialized')
    return out
