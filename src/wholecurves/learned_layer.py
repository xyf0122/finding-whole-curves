"""Features and admission probabilities of the learned layer (Section 3.5)."""
import numpy as np
from .alignment import planning_lambdas
LINEAGES = ('S-noisy', 'S-digitised', 'S-DP', 'S-DP-noisy', 'E-CT', 'E-AS', 'E-DS', 'E-NC', 'E-unknown', 'B-DP', 'other')
PROVENANCE = ('base_curve', 'base_potential', 's025', 's0125')
SCALARS = ('delta', 'delta_se', 'clearance_se', 'abs_z', 'lambda_local', 'length', 'chord_count', 'spacing_median', 'spacing_min', 'spacing_max', 'spacing_cv')
TAIL = ('radial_rms', 'left_gap', 'right_gap', 'left_sign', 'right_sign', 'distance_piece_start', 'distance_piece_end', 'noise_sigma_w', 'noise_kappa', 'noise_ell', 'noise_S0', 'noise_h')
FEATURE_NAMES = SCALARS + tuple((f'heading_rate_{i:02d}' for i in range(16))) + TAIL + tuple(('lineage_' + x for x in LINEAGES)) + tuple(('provenance_' + x for x in PROVENANCE))

def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

def _number(value):
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return np.nan
    return out if np.isfinite(out) else np.nan

def _mark(candidate):
    return candidate.get('mark', candidate)

def _support(candidate):
    mark = _mark(candidate)
    support = mark.get('support')
    if support is None:
        rec = mark['record']
        support = (_get(rec, 'pc_station'), _get(rec, 'pt_station'))
    return tuple(map(float, support))

def _provenance(candidate):
    result = tuple(candidate.get('provenance', ()))
    if any((x not in PROVENANCE for x in result)):
        raise ValueError('Unknown proposal provenance')
    return result

def _noise(data, piece, lineage):
    own = data.get('non_s_noise', {})
    if lineage in own:
        report = own[lineage]
    else:
        report = data['floor'].layer_report.route_reports[piece].noise
    return (dict(_get(report, 'estimates', {}) or {}), _get(report, 'model', 'white'))

def _lambda(delta, length, h, noise, family, left, right):
    """Plug-in planning energy, conditional on selected map supports."""
    if not np.isfinite([delta, length, h]).all() or min(length, h) <= 0:
        return np.nan
    kind = noise.get('fitted_family', family)
    sw = _number(noise.get('sigma_w'))
    kappa = _number(noise.get('kappa'))
    half = length / 2 + max(0.0, min(left, right))
    if kind == 'brownian':
        if not np.isfinite(sw) or not np.isfinite(kappa):
            return np.nan
        effective = kappa + 2 * sw * sw / h
        if effective <= 0:
            return np.nan
        return float(planning_lambdas(delta, length, h, dict(kind='brownian', kappa=effective), half)['planning_lambda'])
    if kind in ('ou', 'ou_white'):
        ell = _number(noise.get('ell'))
        sc = _number(noise.get('sigma_c'))
        if not np.isfinite([sw, ell, sc]).all() or ell <= 0:
            return np.nan
        s0 = h * (sw * sw + sc * sc / np.tanh(h / (2 * ell)))
    else:
        if not np.isfinite(sw):
            return np.nan
        s0 = h * sw * sw
    if s0 <= 0:
        return np.nan
    return float(planning_lambdas(delta, length, h, dict(kind='white', sigma=np.sqrt(s0 / h)), half)['planning_lambda'])

def _radial_rms(record):
    diagnostic = _get(record, 'fit_diagnostics', {}) or {}
    candidates = diagnostic.get('radius_candidates', {})
    selected = candidates.get(diagnostic.get('radius_method'), {})
    value = _number(selected.get('radial_rms'))
    if not np.isfinite(value):
        value = _number(candidates.get('circle', {}).get('radial_rms'))
    return value

def _neighbours(candidates, indices, target, bounds):
    a, b = _support(candidates[target])
    left = [(max(0.0, a - _support(candidates[j])[1]), j) for j in indices if j != target and _support(candidates[j])[0] < a]
    right = [(max(0.0, _support(candidates[j])[0] - b), j) for j in indices if j != target and _support(candidates[j])[1] > b]

    def choose(options):
        if not options:
            return (np.nan, 0.0)
        gap, index = min(options)
        return (gap, _number(_mark(candidates[index]).get('sign', 0)))
    lg, ls = choose(left)
    rg, rs = choose(right)
    return (lg, rg, ls, rs, a - bounds[0] if not left else lg, bounds[1] - b if not right else rg)

def extract_features(map_data, candidates):
    """Return (matrix, names, audit) without accessing inventory or source metadata."""
    groups = {}
    for i, row in enumerate(candidates):
        groups.setdefault(int(row['piece']), []).append(i)
    output = np.full((len(candidates), len(FEATURE_NAMES)), np.nan, dtype=np.float64)
    geometry = {}
    for piece, indices in groups.items():
        route = map_data['floor'].routes[piece]
        xy = np.asarray(route.source_mapping.xy, dtype=float)
        s = np.asarray(route.source_mapping.solver_stations, dtype=float)
        if len(s) != len(xy) or len(s) < 2 or np.any(np.diff(s) <= 0):
            raise ValueError('Features require increasing retained stations')
        edges = np.diff(xy, axis=0)
        chords = np.linalg.norm(edges, axis=1)
        if np.any(chords <= 0) or not np.isfinite(xy).all():
            raise ValueError('Features require finite nonzero chords')
        heads = np.unwrap(np.arctan2(edges[:, 1], edges[:, 0]))
        mid = (s[:-1] + s[1:]) / 2
        geometry[piece] = (s, chords, heads, mid)
        bases = [j for j in indices if any((p.startswith('base_') for p in _provenance(candidates[j])))]
        by_setting = {name: sorted(set(bases + [j for j in indices if name in candidates[j].get('settings', _provenance(candidates[j]))])) for name in ('s025', 's0125')}
        for i in indices:
            row = candidates[i]
            mark = _mark(row)
            record = mark['record']
            a, b = _support(row)
            if not np.isfinite([a, b]).all() or b <= a or a < s[0] - 1e-07 or (b > s[-1] + 1e-07):
                raise ValueError('Candidate support is outside its retained piece')
            provenance = _provenance(row)
            base = any((p.startswith('base_') for p in provenance))
            setting = next((p for p in ('s025', 's0125') if p in provenance), None)
            peers = bases if base else by_setting.get(setting, [])
            lg, rg, ls, rs, flank_l, flank_r = _neighbours(candidates, peers, i, (s[0], s[-1]))
            delta = _number(_get(record, 'delta'))
            orientation = mark.get('sign') or _get(record, 'turn') or np.sign(delta)
            delta = float(np.sign(orientation)) * abs(delta)
            se = _number((_get(record, 'standard_errors', {}) or {}).get('delta'))
            if se <= 0:
                se = np.nan
            ci = (_get(record, 'intervals', {}) or {}).get('delta')
            clearance = np.nan if ci is None or not np.isfinite(se) else _number(max(ci[0], -ci[1]) / se)
            z = abs(delta) / se
            local = chords[(s[1:] > a) & (s[:-1] < b)]
            h = float(np.median(local))
            lineage = str(_get(record, 'lineage_class') or map_data['floor'].layer_report.route_reports[piece].lineage_class)
            noise, family = _noise(map_data, piece, lineage)
            lam = _number(_get(record, 'lambda_value'))
            if not np.isfinite(lam) or lam < 0:
                lam = _lambda(delta, b - a, h, noise, family, flank_l, flank_r)
            bins = np.linspace(a, b, 17)
            profile = np.diff(np.interp(bins, mid, heads)) / np.diff(bins)
            values = [delta, se, clearance, z, lam, b - a, len(local), h, float(np.min(local)), float(np.max(local)), float(np.std(local) / h)]
            values.extend(profile)
            values.extend([_radial_rms(record), lg, rg, ls, rs, a - s[0], s[-1] - b])
            values.extend((_number(noise.get(key)) for key in ('sigma_w', 'kappa', 'ell', 'S0', 'h')))
            category = lineage if lineage in LINEAGES else 'other'
            values.extend((float(category == label) for label in LINEAGES))
            values.extend((float(label in provenance) for label in PROVENANCE))
            output[i] = values
    output[~np.isfinite(output)] = np.nan
    return (output, FEATURE_NAMES, dict(rows=len(candidates), pieces=len(groups), features=len(FEATURE_NAMES), missing_by_feature=dict(zip(FEATURE_NAMES, np.sum(np.isnan(output), axis=0).astype(int).tolist())), input_contract='retained xy/stations, own records, step0 noise, map-only proposal neighbours', identifier_features=False, inventory_features=False))

def _threads():
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=2)

def _raw(model, X):
    if isinstance(model, dict) and 'constant' in model:
        return np.full(len(X), model['constant'], dtype=float)
    if len(X) == 0:
        return np.array([], dtype=float)
    with _threads():
        return model.predict_proba(X)[:, 1]

def calibrate(raw, lineages, calibration):
    raw, lineages = (np.asarray(raw, dtype=float), np.asarray(lineages, dtype=str))
    if len(raw) != len(lineages):
        raise ValueError('Unaligned probability lineage')
    probability = np.empty(len(raw), dtype=float)
    for lineage in np.unique(lineages):
        select = lineages == lineage
        curve = calibration['lineages'].get(str(lineage), calibration['pooled'])
        probability[select] = np.interp(raw[select], curve['x'], curve['y'])
    return probability

def predict_probabilities(model, X, lineages):
    if tuple(model['feature_names']) != FEATURE_NAMES:
        raise ValueError('learned feature order mismatch')
    return calibrate(_raw(model['model'], np.asarray(X, dtype=float)), lineages, model['calibration'])
