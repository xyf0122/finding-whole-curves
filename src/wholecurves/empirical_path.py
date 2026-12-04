"""The empirical path for roads with an exact or simplified lineage."""
from collections import defaultdict
from dataclasses import replace
from shapely.geometry import LineString
import numpy as np
from .calibration import intervals
from .components import component_records
from .endpoints import shifted_record
from .noise import calibrate_layer_noise
from .segmentation import filter_calibrated_bends
EMPIRICAL_CLASSES = frozenset(('B-DP', 'E-unknown', 'E-NC'))

def _empty_view(floor):
    result = replace(floor, routes=[replace(r, elements=[], clusters=[]) for r in floor.routes])
    result.calibrated_rejections = []
    return result

def _subset(data, indices, noise):
    """Temporary S dispatch for one isolated lineage; never modify anchor inputs."""
    floor = data['floor']
    reports = [replace(floor.layer_report.route_reports[i], lineage_class='S-dispatch', noise=noise) for i in indices]
    layer = replace(floor.layer_report, route_reports=reports, noise=noise, lineage_class='S-dispatch')
    return dict(data, routes=[data['routes'][i] for i in indices], floor=replace(floor, routes=[floor.routes[i] for i in indices], layer_report=layer))

def fit_empirical(data, spec, conformal=None, endpoint_fractions=None, noise_fits=None):
    """Bend records of the roads with an exact or simplified lineage, one pooled noise fit per lineage."""
    from .noise import NoiseReport
    floor = data['floor']
    raw = _empty_view(floor)
    groups = defaultdict(list)
    for i, report in enumerate(floor.layer_report.route_reports):
        if report.lineage_class in EMPIRICAL_CLASSES:
            groups[report.lineage_class].append(i)
    diagnostic = dict(mode='a', strata={})
    stored = None if noise_fits is None else iter((noise_fits[k].get('noise') for k in sorted(noise_fits)))
    for label, indices in sorted(groups.items()):
        info = dict(pieces=indices, noise=None, abstentions=[])
        diagnostic['strata'][label] = info
        arrays = [floor.routes[i].source_mapping.xy for i in indices]
        try:
            if stored is None:
                noise = calibrate_layer_noise(arrays, policy='physical')
            else:
                value = next(stored)
                if value is None:
                    raise ValueError('Base lineage noise fit unavailable')
                noise = NoiseReport(model=value['model'], estimates=dict(value['estimates']), flags=list(value.get('flags', [])))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            info['abstentions'].append(dict(status='noise_fit_failed', reason=str(error)))
            continue
        info['noise'] = dict(model=noise.model, estimates=dict(noise.estimates), flags=list(noise.flags))
        if not noise.estimates:
            info['abstentions'].append(dict(status='noise_fit_unavailable'))
            continue
        subset = _subset(data, indices, noise)
        fitted, _ = component_records(subset, dict(spec, bend_significance=False), calibration=None)
        for j, i in enumerate(indices):
            for record in fitted.routes[j].elements:
                record.lineage_class = label
                record.fit_diagnostics['empirical_mode'] = 'a'
                record.fit_diagnostics['empirical_noise_stratum'] = label
                record.tag = 'empirical non-S estimate; calibration pending'
            raw.routes[i] = replace(raw.routes[i], elements=fitted.routes[j].elements, clusters=fitted.routes[j].elements)
        for j, record in getattr(fitted, 'calibrated_rejections', []):
            record.lineage_class = label
            raw.calibrated_rejections.append((indices[j], record))
    return apply_empirical_models(data, dict(raw=raw, diagnostics=diagnostic), conformal, endpoint_fractions)

def apply_empirical_models(data, extra, conformal=None, endpoint_fractions=None):
    """Reapply bend test/endpoint shift to cached proposals without any inference or refitting."""
    source = extra['raw']
    raw = replace(source, routes=[replace(r, elements=list(r.elements), clusters=list(r.elements)) for r in source.routes])
    raw.calibrated_rejections = list(getattr(source, 'calibrated_rejections', []))
    for route in raw.routes:
        records = []
        for record in route.elements:
            if conformal and record.lineage_class in conformal:
                record = intervals(record, conformal, record.lineage_class)
            else:
                record = replace(record, intervals=dict(record.intervals or {}, delta=(-float('inf'), float('inf'))), flags=record.flags + ['stratum calibration unavailable'])
            records.append(record)
        route.elements = route.clusters = records
    primary = filter_calibrated_bends(raw)
    if endpoint_fractions:
        for source, route in zip(data['routes'], primary.routes, strict=True):
            if not route.elements:
                continue
            line = LineString(route.source_mapping.xy)
            records = []
            for record in route.elements:
                fit = endpoint_fractions.get(record.lineage_class)
                if fit is None:
                    record = replace(record, flags=record.flags + ['endpoint shift stratum unavailable'])
                else:
                    fractions = (fit['pc'], fit['pt']) if isinstance(fit, dict) else fit
                    record = shifted_record(record, route.source_mapping, source.measures, line, fractions)
                records.append(record)
            route.elements = route.clusters = records
    diagnostic = dict(extra['diagnostics'])
    diagnostic['raw_records'] = sum((len(r.elements) for r in raw.routes))
    diagnostic['curve_records'] = sum((len(r.elements) for r in primary.routes))
    return dict(raw=raw, primary=primary, diagnostics=diagnostic)

def merge_views(anchor_raw, anchor_primary, extra):
    """Splice isolated non-S outputs; preserve S route/record object identity."""

    def merge(anchor, additions):
        if len(anchor.routes) != len(additions.routes):
            raise ValueError('views must share original piece indexing')
        routes = []
        for old, new, report in zip(anchor.routes, additions.routes, anchor.layer_report.route_reports, strict=True):
            if report.lineage_class.startswith('S'):
                if new.elements:
                    raise ValueError('additions cannot replace S records')
                routes.append(old)
            elif new.elements:
                records = list(old.elements) + list(new.elements)
                routes.append(replace(old, elements=records, clusters=records))
            else:
                routes.append(old)
        out = replace(anchor, routes=routes)
        out.calibrated_rejections = list(getattr(anchor, 'calibrated_rejections', []))
        out.calibrated_rejections += list(getattr(additions, 'calibrated_rejections', []))
        return out
    return (merge(anchor_raw, extra['raw']), merge(anchor_primary, extra['primary']))
