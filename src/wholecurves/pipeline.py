"""Run the method on one road layer, from vertices to confirmed and potential curves.

    result = run_layer(roads)          # roads: list of (n, 2) arrays in metres, or objects with .xy and .route_id
    result.marks['curve'][i]           # confirmed curves of road i
    result.marks['potential'][i]       # potential curves of road i
    result.roads                       # status and reason of every road

Stations are metres along the original vertices of each road. The run is
deterministic: it uses one numerical thread and fixed seeds.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import gzip, json, pickle
import numpy as np
from threadpoolctl import threadpool_limits

from . import map_check
from .settings import PRESETS

MODEL = Path(__file__).resolve().parent/'model'
SEED = 20261112
DEFAULTS = dict(
    spec=dict(bend_significance=True, endpoint_convention='outer', minimum_length=25.0, penalty=0.05,
              radius_method='single_circle_gls', tangent_slope=0.0005, spacing_cells=True, split_component='hinge'),
    admission=dict(default=0.7196261682242994, screening=0.1897168493476682, proposal_setting='s0125'),
    dense_layers=dict(reference_spacing=15.982843938663278, trigger_fraction=0.8, selection_spacing=35.0),
)


@lru_cache(maxsize=1)
def fitted_model():
    """The fitted files of the method: bend-test calibration, empirical path, endpoint shift, learned layer."""
    def read(name):
        return json.loads((MODEL/name).read_text(encoding='utf8'))
    with gzip.open(MODEL/'learned_layer.pkl.gz', 'rb') as stream:
        learned = pickle.load(stream)
    return dict(calibration=read('bend_test_calibration.json'), empirical=read('empirical_path.json'),
                shift=read('endpoint_shift.json'), learned=learned)


@dataclass
class LayerResult:
    marks: dict            # {'curve': {road index: [mark, ...]}, 'potential': {...}}
    roads: list            # one row per road: status, reason, lineage class, grid verdict
    summary: dict          # roads and length by status
    layer: dict            # lineage class, noise fit and dense-layer decision of the layer
    preset: str


def _sources(roads):
    return [SimpleNamespace(route_id=str(getattr(r, 'route_id', i)), xy=np.asarray(getattr(r, 'xy', r), float), measures=None)
            for i, r in enumerate(roads)]


def _first_stage(roads, layer_id):
    from .floor import solve_layer
    return solve_layer([np.asarray(getattr(r, 'xy', r), float) for r in roads], layer_id=layer_id, seed=SEED)


def _core(roads, floor, settings):
    """Bend records, tiers and learned admissions on the vertices used for inference."""
    from .bend_test import fit_statistical
    from .empirical_path import fit_empirical, merge_views
    from .endpoints import shift_endpoints
    from .learned_layer import extract_features, predict_probabilities
    from .proposals import PROPOSAL_SETTINGS, apply_learned, build_pool, proposal_views
    from .settings import apply_preset
    from .tiers import demote_exact_curves, mark_tiers
    model = fitted_model(); spec = settings['spec']; calibration = model['calibration']; fit = model['empirical']
    data = dict(floor=floor, routes=_sources(roads))
    raw, passed = fit_statistical(data, spec, calibration)
    primary = shift_endpoints(data, passed, model['shift'])
    anchor = mark_tiers(raw, primary)
    unshifted = mark_tiers(raw, replace(primary, routes=passed.routes))
    extra = fit_empirical(data, spec, conformal=fit['conformal'], endpoint_fractions=fit['endpoint_fractions'])
    base, _ = demote_exact_curves(anchor, mark_tiers(*merge_views(raw, primary, extra)), floor.layer_report.route_reports)
    proposals = {s['id']: mark_tiers(*proposal_views(data, spec, calibration, extra, fit, s['id'], model['shift']))
                 for s in PROPOSAL_SETTINGS}
    pool, _ = build_pool(base, proposals)
    map_data = dict(floor=floor, routes=data['routes'], spec=spec, calibration=calibration, non_s_calibration=fit['conformal'],
                    non_s_noise={k: v['noise'] for k, v in extra['diagnostics']['strata'].items() if v.get('noise') is not None})
    features, _, _ = extract_features(map_data, pool)
    lineages = [str(c['record'].lineage_class or floor.layer_report.route_reports[c['piece']].lineage_class) for c in pool]
    probability = predict_probabilities(model['learned'], features, lineages)
    admission = settings['admission']
    methods = {}
    methods['default'], _ = apply_learned(base, pool, probability, admission=True, admission_threshold=admission['default'],
                                          setting=admission['proposal_setting'])
    methods['screening'], _ = apply_learned(base, pool, probability, admission=True, admission_threshold=admission['screening'],
                                            setting=admission['proposal_setting'])
    scores = {c['uid']: float(v) for c, v in zip(pool, probability, strict=True)}
    methods['strict'] = apply_preset(methods['screening'], 'strict', admission_scores=scores)
    return methods, unshifted, extra['diagnostics']['strata']


def _run(roads, preset, settings, layer_id):
    """One layer: first stage, dense-layer rule, inference, extents in original stations."""
    from .dense_layers import mapback_method, prepare_dense_input
    from .extents import refine_extents
    original = _first_stage(roads, layer_id)
    noise = original.layer_report.noise
    h = None if noise is None else noise.estimates.get('h')
    dense = settings['dense_layers']
    selection = prepare_dense_input(roads, layer_h=h, h_field=dense['reference_spacing'], spacing=dense['selection_spacing'])
    floor = _first_stage(selection.routes, layer_id) if selection.triggered else original
    methods, unshifted, strata = _core(selection.routes if selection.triggered else roads, floor, settings)
    method = mapback_method(methods[preset], roads, triggered=True)
    unshifted = mapback_method(unshifted, roads, triggered=True)
    noises = {i: dict(noise=r.noise, lineage=r.lineage_class) for i, r in enumerate(original.layer_report.route_reports)}
    method = refine_extents(method, {i: np.asarray(getattr(r, 'xy', r), float) for i, r in enumerate(roads)}, noises,
                            unshifted=unshifted, preset=preset)
    layer = dict(lineage_class=original.layer_report.lineage_class, noise=None if noise is None else dict(noise.estimates),
                 dense_triggered=bool(selection.triggered), dense_reason=selection.reason,
                 original_vertices=sum(len(getattr(r, 'xy', r)) for r in roads),
                 inference_vertices=sum(len(getattr(r, 'xy', r)) for r in (selection.routes if selection.triggered else roads)))
    return method, layer, floor, strata


def run_layer(roads, *, preset='default', settings=None, layer_id='layer'):
    """Confirmed and potential curves of one road layer, with the status of every road.

    roads are polylines in a projected coordinate system in metres. A road the
    first stage cannot read, a road with a material coordinate grid and a road
    without a usable noise fit are not processed; each gets a reason and a
    MapCheckWarning is raised. Digitised roads that a layer of another lineage
    leaves without a noise fit are pooled and run as a layer of their own.
    """
    if preset not in PRESETS:
        raise ValueError('preset must be strict, default or screening')
    settings = DEFAULTS if settings is None else {**DEFAULTS, **settings}
    roads = list(roads)
    keep = [i for i, road in enumerate(roads) if map_check.readable(road)]
    inner = roads if len(keep) == len(roads) else [roads[i] for i in keep]
    if not inner:
        rows = map_check.unreadable_rows(roads, range(len(roads)))
        map_check.warn_if_unprocessed(rows, layer_id)
        return LayerResult(dict(curve={}, potential={}), rows, map_check.summarise(rows), {}, preset)
    with threadpool_limits(limits=1):
        method, layer, floor, strata = _run(inner, preset, settings, layer_id)
        pool = map_check.unpooled_digitised(floor.layer_report)
        pooled, layer['pooled_digitised'] = {}, None
        if pool:
            try:
                sub_method, sub_layer, sub_floor, sub_strata = _run([inner[i] for i in pool], preset, settings, layer_id+'/digitised')
            except Exception as error:      # no estimate for this group; its roads keep their reason
                layer['pooled_digitised'] = dict(roads=[keep[i] for i in pool], error=type(error).__name__+': '+str(error))
            else:
                found = map_check.road_statuses(sub_floor.layer_report, sub_strata)
                method = dict(method)
                for tier in ('curve', 'potential', 'raw', 'corner'):
                    if tier in sub_method:
                        method[tier] = dict(method.get(tier, {}))
                        for j, marks in sub_method[tier].items():
                            method[tier][pool[int(j)]] = marks
                pooled = {i: found[j] for j, i in enumerate(pool)}
                layer['pooled_digitised'] = dict(roads=[keep[i] for i in pool], layer=sub_layer)
        statuses = map_check.road_statuses(floor.layer_report, strata, pooled)
    rows = map_check.status_rows(inner, floor.layer_report, statuses, pooled)
    if inner is not roads:
        method = dict(method)
        for tier in ('curve', 'potential', 'raw', 'corner'):
            if tier in method:
                method[tier] = {keep[int(j)]: marks for j, marks in method[tier].items()}
        for row in rows:
            row['index'] = keep[row['index']]
        rows = sorted(rows+map_check.unreadable_rows(roads, sorted(set(range(len(roads)))-set(keep))), key=lambda r: r['index'])
    map_check.warn_if_unprocessed(rows, layer_id)
    return LayerResult(method, rows, map_check.summarise(rows), layer, preset)
