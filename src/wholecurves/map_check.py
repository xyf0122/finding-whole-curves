"""The map check: is a coordinate grid material, which path does each road take, and what happened to it.

Appendix D.2 of the paper. A grid of step q adds a rounding error of standard
deviation q / sqrt(12) to each coordinate. It is immaterial when that is at
most a tenth of the scatter the road already has, measured either on the road
itself or, where the layer has a noise fit, on the fitted noise.
"""
from contextvars import ContextVar
import warnings
import numpy as np

SAFETY = 10.0                      # the grid is immaterial when rho <= 1 / SAFETY
QUANTILE = 0.10                    # lower decile of the standardised roughness
Z_QUANTILE = 0.12566134685507402   # 10th percentile of |N(0, 1)|
MIN_COUNT = 20                     # roughness values needed by the road clause
PROCESSED = ('statistical', 'empirical')

_LAYER_NOISE = ContextVar('layer_noise', default=None)


class MapCheckWarning(UserWarning):
    """Some roads of the layer were not processed; each carries a reason."""


def roughness_scale(xy):
    """Vertex-scale lateral scatter of a polyline in the units of xy, and the number of values used.

    The three-point curvature at a vertex is exact on a circle and zero on a
    line at any spacing, and linear along a clothoid to leading order. Its
    deviation from the linear interpolation of its two neighbours therefore
    vanishes on lines, arcs and clothoids and keeps only junction vertices and
    vertex errors. Divided by the norm of its coefficients on the five vertex
    errors it has the standard deviation of one vertex error. The scale is the
    lower decile of its absolute value over the Gaussian decile.
    """
    p = np.asarray(xy, float)
    if len(p) < 5:
        return None, 0
    back, ahead = p[1:-1]-p[:-2], p[2:]-p[1:-1]
    a, b = np.linalg.norm(back, axis=1), np.linalg.norm(ahead, axis=1)
    span = np.maximum(np.linalg.norm(p[2:]-p[:-2], axis=1), 1e-30)
    g = 2./np.maximum(a*b, 1e-30)
    k = g*(back[:, 0]*ahead[:, 1]-back[:, 1]*ahead[:, 0])/span
    total = np.maximum(a+b, 1e-30)
    alpha, beta = a/total, b/total
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    m = (s[:-2]+s[1:-1]+s[2:])/3.
    lam = (m[2:]-m[1:-1])/np.maximum(m[2:]-m[:-2], 1e-30); mu = 1.-lam
    d = k[1:-1]-lam*k[:-2]-mu*k[2:]
    c = np.stack([lam*g[:-2]*beta[:-2],
                  -g[1:-1]*beta[1:-1]-lam*g[:-2],
                  g[1:-1]+lam*g[:-2]*alpha[:-2]+mu*g[2:]*beta[2:],
                  -g[1:-1]*alpha[1:-1]-mu*g[2:],
                  mu*g[2:]*alpha[2:]])
    u = np.abs(d)/np.sqrt(np.sum(c*c, axis=0))
    return float(np.quantile(u, QUANTILE)/Z_QUANTILE), int(len(u))


def _usable(noise):
    return noise is not None and bool(getattr(noise, 'estimates', None))


def _has_scale(noise):
    if not _usable(noise):
        return False
    values = [noise.estimates.get(k) for k in ('sigma_w', 'kappa')]
    return any(v is not None and np.isfinite(v) and v > 0 for v in values)


def grid_materiality(xy, q, layer_noise=None):
    """Verdict on a grid of step q for one road.

    Road clause: rho = (q / sqrt(12)) / roughness, with at least MIN_COUNT
    roughness values. Layer clause, only with a noise fit: rho^2 is the median
    over the chords c of the rounding heading variance q^2 / (6 c^2) divided by
    the heading variance of the fitted noise. The grid is immaterial when
    rho <= 1 / SAFETY under either clause.
    """
    p = np.asarray(xy, float)
    sigma, count = roughness_scale(p)
    chords = np.linalg.norm(np.diff(p, axis=0), axis=1)
    chord = float(np.median(chords))
    rho = float('inf') if not sigma else float(q/np.sqrt(12.)/sigma)
    by_road = count >= MIN_COUNT and rho <= 1./SAFETY
    layer_rho = None
    if _has_scale(layer_noise) and np.all(chords > 0):
        from .segmentation import heading_covariance
        variance = heading_covariance(p, layer_noise)[2]
        layer_rho = float(np.sqrt(np.median(q*q/(6.*chords*chords)/variance)))
    by_layer = layer_rho is not None and layer_rho <= 1./SAFETY
    return dict(q=float(q), roughness=sigma, roughness_count=count, ratio=rho, layer_ratio=layer_rho,
                material=not (by_road or by_layer), clause='road' if by_road else 'layer' if by_layer else None,
                median_chord=chord, heading_sd_rad=float(q/(np.sqrt(6.)*chord)) if chord > 0 else None)


def material_step(xy):
    """The coordinate step of a road, or None when there is no grid or the grid is immaterial."""
    from .lineage import lattice_step
    q = lattice_step(xy)
    if q is None or grid_materiality(xy, q, _LAYER_NOISE.get())['material']:
        return q
    return None


def family_noise(layer, alpha1=.05):
    """Pooled noise fit of the digitised roads of a layer, where a fit exists."""
    from .noise import calibrate_layer_noise
    if layer.lineage_class.startswith('S'):
        noise = layer.noise
    else:
        pool = [r.source_mapping.xy for r in layer.route_reports if r.lineage_class.startswith('S')]
        if not pool:
            return None
        try:
            noise = calibrate_layer_noise(pool, alpha1)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return None
    return noise if _has_scale(noise) else None


def checked_step0(routes, layer_id=None, alpha1=.05):
    """Lineage and noise of a layer, in at most two passes.

    The first pass uses the road clause. If a material grid remains and the
    digitised roads of that pass have a noise fit under which one of those
    grids is immaterial, the pass is repeated once with the layer clause at
    that fixed fit.
    """
    from .lineage import lattice_step
    from .observation import observe_layer
    routes = list(routes)
    token = _LAYER_NOISE.set(None)
    try:
        first = observe_layer(routes, layer_id, alpha1)
        pending = [(q, xy) for q, xy in ((lattice_step(r.source_mapping.xy), r.source_mapping.xy) for r in first.route_reports)
                   if q is not None and grid_materiality(xy, q)['material']]
        noise = family_noise(first, alpha1) if pending else None
        if noise is None or all(grid_materiality(xy, q, noise)['material'] for q, xy in pending):
            return first
        _LAYER_NOISE.set(noise)
        second = observe_layer(routes, layer_id, alpha1)
        second.layer_clause_noise = noise
        return second
    finally:
        _LAYER_NOISE.reset(token)


def _length(xy):
    return float(np.sum(np.linalg.norm(np.diff(np.asarray(xy, float), axis=0), axis=1)))


def readable(road):
    """Whether the first stage can read a road: at least two distinct, finite vertices."""
    from .thinning import thin_interpolated
    try:
        thin_interpolated(np.asarray(getattr(road, 'xy', road), float))
    except ValueError:
        return False
    return True


def unpooled_digitised(layer):
    """Digitised roads that a layer of another lineage left without a noise fit."""
    if layer.lineage_class.startswith('S'):
        return []
    return [i for i, r in enumerate(layer.route_reports) if r.lineage_class.startswith('S') and not _usable(r.noise)]


def road_statuses(layer, strata, pooled=None):
    """(status, reason) of every road of a layer report.

    strata holds the pooled noise fit of each exact or simplified lineage of
    the empirical path. pooled maps a road index to the status it reached in
    the separate pass for unpooled digitised roads.
    """
    from .empirical_path import EMPIRICAL_CLASSES
    out = []
    for i, report in enumerate(layer.route_reports):
        label = report.lineage_class
        if label.startswith('S'):
            if _usable(report.noise):
                status = ('statistical', '')
            elif pooled is not None and i in pooled:
                status = pooled[i]
            else:
                status = ('not processed', 'noise_fit_unavailable')
        elif label in EMPIRICAL_CLASSES:
            state = strata.get(label, {})
            fitted = bool((state.get('noise') or {}).get('estimates'))
            failed = any(a.get('status') == 'noise_fit_failed' for a in state.get('abstentions', ()))
            status = (('empirical', '') if fitted else
                      ('not processed', 'noise_fit_failed' if failed else 'noise_fit_unavailable'))
        elif label == 'B-quantised':
            status = ('not processed', 'material_grid')
        elif label == 'undetermined':
            status = ('not processed', 'too_few_vertices' if 'too_few_curved_vertices' in report.flags else
                      'angle_points_only' if 'angle_points_only_no_testable_run' in report.flags else 'undetermined_lineage')
        else:
            status = ('not processed', 'no_path_for_'+label)
        out.append(status)
    return out


def status_rows(roads, layer, statuses, passes=None):
    """One row per road: status, reason, lineage class and the evidence of the grid verdict."""
    from .lineage import lattice_step
    rows = []; noise = getattr(layer, 'layer_clause_noise', None)
    for i, (road, report, (status, reason)) in enumerate(zip(roads, layer.route_reports, statuses, strict=True)):
        retained = report.source_mapping.xy
        q = lattice_step(retained)
        evidence = grid_materiality(retained, q, noise) if q is not None else {}
        xy = np.asarray(getattr(road, 'xy', road), float)
        rows.append(dict(index=i, road_id=str(getattr(road, 'route_id', i)), vertices=int(len(xy)), length=_length(xy),
                         lineage_class=report.lineage_class, status=status, reason=reason, grid_step=q,
                         grid_material=evidence.get('material'), grid_clause=evidence.get('clause'),
                         grid_ratio=evidence.get('ratio'), grid_layer_ratio=evidence.get('layer_ratio'),
                         roughness=evidence.get('roughness'), pass_='pooled digitised' if passes and i in passes else 'layer'))
    return rows


def unreadable_rows(roads, indices):
    rows = []
    for i in indices:
        xy = np.asarray(getattr(roads[i], 'xy', roads[i]), float)
        length = _length(xy) if xy.ndim == 2 and len(xy) > 1 and np.isfinite(xy).all() else 0.
        rows.append(dict(index=i, road_id=str(getattr(roads[i], 'route_id', i)), vertices=int(len(xy)), length=length,
                         lineage_class=None, status='not processed', reason='too_few_vertices', grid_step=None,
                         grid_material=None, grid_clause=None, grid_ratio=None, grid_layer_ratio=None, roughness=None,
                         pass_='withheld'))
    return rows


def summarise(rows):
    """Roads and length by status and reason."""
    out = {}
    for row in rows:
        key = row['status'] if not row['reason'] else row['status']+': '+row['reason']
        cell = out.setdefault(key, dict(roads=0, length=0.))
        cell['roads'] += 1; cell['length'] += row['length']
    return dict(sorted(out.items()))


def warn_if_unprocessed(rows, name='layer'):
    held = [r for r in rows if r['status'] not in PROCESSED]
    if held:
        reasons = sorted({r['reason'] for r in held})
        warnings.warn(f'{name}: {len(held)} of {len(rows)} roads were not processed: '+', '.join(reasons),
                      MapCheckWarning, stacklevel=3)
    return len(held)
