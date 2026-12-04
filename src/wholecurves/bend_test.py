"""Bend records of the statistical path and the significance test that confirms them (Section 3.3)."""
from .geometry import stations
from .refinement import passes_turn_threshold, refine_record
from .segmentation import apply_conformal, curve_view, filter_calibrated_bends

def bend_records(data, spec, calibration=None, method='solver', route_filter=None, transfer=False):
    floor = data['floor']
    routes = data['routes']
    with_spacing = spec.get('spacing_cells', False)
    if with_spacing:
        from .calibration import layer_retained_spacing
        layer_h = layer_retained_spacing(floor.routes)
    view = curve_view(floor, routes, spec, route_filter=route_filter)
    rejected = []
    for i, (source, route, report) in enumerate(zip(routes, view.routes, view.layer_report.route_reports)):
        removed = [r for r in route.elements if not passes_turn_threshold(r, spec.get('minimum_turn_z', 0.0))]
        for r in removed:
            r.fit_diagnostics['minimum_turn_z'] = spec.get('minimum_turn_z', 0.0)
        rejected.extend(((i, r) for r in removed))
        route.elements = [r for r in route.elements if passes_turn_threshold(r, spec.get('minimum_turn_z', 0.0))]
        route.clusters = route.elements
        retained_stations = stations(route.source_mapping.xy) if route.elements and (not route.source_mapping.removed) else None
        for record in route.elements:
            record.lineage_class = report.lineage_class
            if with_spacing:
                record.fit_diagnostics['layer_retained_h'] = layer_h
            refine_record(record, route.source_mapping.xy, report.noise, radius_method=spec.get('radius_method', 'mean'), endpoint_convention=spec.get('endpoint_convention', 'outer'), _stations=retained_stations)
            if calibration is not None:
                apply_conformal(record, calibration, transfer=transfer)
            if source.measures is not None:
                record.measure_range = tuple(route.source_mapping.to_source_measure([record.pc_station, record.pt_station], source.measures))
    view.calibrated_rejections = rejected
    if spec.get('bend_significance', False):
        if calibration is None:
            raise ValueError('The bend test needs its calibration')
        view = filter_calibrated_bends(view)
    return (view, 0.0)
TAG = 'measured, calibrated (conformal calibration)'

def statistical_view(data, spec, q=None):
    from .components import component_records
    return component_records(data, dict(spec, bend_significance=False), q)

def fit_statistical(data, spec, q):
    """Fit every digitised road and split the bends into all proposals and those that pass the test."""
    raw, _ = statistical_view(data, spec, q)
    for route in raw.routes:
        for record in route.elements:
            record.tag = TAG
    return (raw, filter_calibrated_bends(raw))
