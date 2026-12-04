"""First stage of the method on a layer: lineage, noise, tangents, clusters and elements."""
from dataclasses import dataclass
from dataclasses import field
from math import isfinite
from scipy.stats import norm
from time import perf_counter
from .clusters import report_clusters
from .map_check import checked_step0
from .tangents import find_tangents
from .thinning import _same_retained_map, thin_interpolated

@dataclass
class RouteSolution:
    route_id: str
    tangents: list
    clusters: list
    flags: list
    runtime_seconds: float
    straight_uncertified: list = field(default_factory=list)
    source_mapping: object = None
    runtime_steps34: float = 0.0
    runtime_steps56: float = 0.0
    elements: list = field(default_factory=list)
    bootstrap_summary: dict = field(default_factory=dict)
    runtime_fit_ladder: float = 0.0
    runtime_certificates: float = 0.0

@dataclass
class LayerSolution:
    layer_report: object
    routes: list
    runtime_steps12: float
    runtime_steps34: float = 0.0
    runtime_steps56: float = 0.0
    runtime_total: float = 0.0
    bootstrap_summary: dict = field(default_factory=dict)
    runtime_fit_ladder: float = 0.0
    runtime_certificates: float = 0.0

    @property
    def elements(self):
        return [element for route in self.routes for element in route.elements]

def _finish_route_elements(p, lineage_report, result, bootstrap_cache, seed, prepared=None):
    """Shared scalar element traversal; optional first-rung layer preparation."""
    from .ladder import ladder_cluster
    from .ladder import BootstrapCache
    from .ladder import uses_moment_report
    from .elements import element_records
    from .elements import attach_neighbor_delta_covariances
    fit_start = perf_counter()
    if bootstrap_cache is None:
        bootstrap_cache = BootstrapCache(seed=seed)
    for index, cluster in enumerate(result.clusters):
        left, right = (result.tangents[i] for i in cluster.tangent_indices)
        piece_start = perf_counter()
        if lineage_report.lineage_class.startswith('S'):
            bootstrap_cache.cluster_count += 1
            ladder = dict(selected_model=None, selected_fit=None, fits={}, tests=[], status='moment floor' if uses_moment_report(lineage_report) else 'cluster floor only', curve_established=False, significant_structures=[], bootstrap_direct_used=False, unresolved_gates=[g.get('candidate') for g in cluster.gate_evidence if g.get('verdict') == 'unresolvable'], flags=['legacy S ladder disabled; cluster floor retained'])
        else:
            ladder = ladder_cluster(p, left, right, cluster, lineage_report, bootstrap_cache=bootstrap_cache, seed=seed, prepared=None if prepared is None else prepared[index])
        result.runtime_fit_ladder += perf_counter() - piece_start
        cluster.test_evidence = ladder.get('tests', [])
        cluster.fit_diagnostics = {key: ladder.get(key) for key in ('selected_model', 'status', 'curve_established', 'significant_structures', 'unresolved_gates', 'bootstrap_direct_used', 'failure_reasons', 'bootstrap_unresolved_causes', 'selected_objective', 'selected_model_decision', 'observed_fit_diagnostics', 'observed_start_count', 'holm_decision_details', 'preparation_workers', 'preparation_mode', 'first_rung_fit_elapsed')}
        piece_start = perf_counter()
        records = element_records(p, left, right, cluster, lineage_report, ladder)
        result.elements.extend(records)
        if uses_moment_report(lineage_report):
            cluster.test_evidence = records[0].test_evidence
            cluster.fit_diagnostics.update(status='curve established' if records[0].element_type == 'curve' else records[0].element_type, curve_established=records[0].element_type == 'curve', selected_model='single_arc_equivalent', method='certified moment floor')
        result.runtime_certificates += perf_counter() - piece_start
    attach_neighbor_delta_covariances(result.elements, lineage_report)
    result.runtime_steps56 = perf_counter() - fit_start
    result.bootstrap_summary = bootstrap_cache.summary()

def solve_route(xy, lineage_report, route_id='route', alpha_bend=0.01, kappa_floor=1 / 5000, include_inner=True, include_elements=True, bootstrap_cache=None, seed=1, *, _mapping=None, _curvature_critical=None):
    """Known observation report + bare xy; truth and metadata never enter."""
    if not 0 < alpha_bend < 1:
        raise ValueError('alpha_bend must lie in (0,1)')
    start = perf_counter()
    mapping = _same_retained_map(xy, _mapping)
    p = mapping.xy
    if not kappa_floor > 0:
        raise ValueError('kappa_floor must be positive')
    candidates = find_tangents(p, lineage_report, route_id, alpha_bend, kappa_floor=kappa_floor, _mapping=mapping, _curvature_critical=_curvature_critical)
    tangents = [t for t in candidates if t.boundary_tier in (1, 2) and isfinite(t.hidden_deflection_allowance)]
    accepted = {id(t) for t in tangents}
    uncertified = [t for t in candidates if id(t) not in accepted]
    clusters = report_clusters(p, tangents, lineage_report)
    flags = [] if len(tangents) >= 2 else ['insufficient_bounding_tangents']
    if 'DP_suspected' in lineage_report.flags or lineage_report.observation_model['kind'] == 'simulation_likelihood_preferred':
        flags.append('uncertified_DP_suspected')
    result = RouteSolution(str(route_id), tangents, clusters, flags, perf_counter() - start, uncertified)
    result.source_mapping = mapping
    for cluster in clusters:
        cluster.boundary_labels = tuple((tangents[i].boundary_label for i in cluster.tangent_indices))
    if include_inner:
        from .initial_values import estimate_moments
        from .initial_values import initialize_cluster
        from .resolution import gate_cluster
        inner_start = perf_counter()
        for cluster in clusters:
            left, right = (tangents[i] for i in cluster.tangent_indices)
            moments = estimate_moments(p, left, right, cluster, lineage_report)
            gates = gate_cluster(p, left, right, cluster, lineage_report, moments=moments)
            cluster.moment_estimates = moments
            cluster.gate_evidence = gates
            cluster.initial_values = initialize_cluster(p, left, right, cluster, lineage_report, gates, moments=moments)
        result.runtime_steps34 = perf_counter() - inner_start
    if include_inner and include_elements:
        _finish_route_elements(p, lineage_report, result, bootstrap_cache, seed)
    return result

def solve_layer(routes, layer_id=None, kappa_floor=1 / 5000, include_inner=True, include_elements=True, seed=1):
    """First stage on bare coordinate arrays: lineage and noise of the layer, then tangents, clusters and element records of every road."""
    start = perf_counter()
    originals = list(routes)
    layer = checked_step0(originals, layer_id)
    mappings = []
    for xy, report in zip(originals, layer.route_reports, strict=True):
        prepared = getattr(report, 'source_mapping', None)
        mappings.append(prepared.detached_copy() if prepared is not None and (not prepared.removed) else thin_interpolated(xy))
    arrays = [m.xy for m in mappings]
    cache = None
    if include_inner and include_elements:
        from .ladder import BootstrapCache
        cache = BootstrapCache(seed=seed)
    critical = float(norm.ppf(1 - 0.01 / 2))
    solutions = [solve_route(m.xy, r, str(i), kappa_floor=kappa_floor, include_inner=include_inner, include_elements=False, bootstrap_cache=cache, seed=seed, _mapping=m, _curvature_critical=critical) for i, (m, r) in enumerate(zip(mappings, layer.route_reports))]
    for route, mapping in zip(solutions, mappings):
        route.source_mapping = mapping
    if include_inner and include_elements:
        from .ladder import prepare_ladder_batch
        batch_start = perf_counter()
        jobs = [(p, route.tangents[c.tangent_indices[0]], route.tangents[c.tangent_indices[1]], c, report) for p, route, report in zip(arrays, solutions, layer.route_reports) for c in route.clusters]
        prepared = prepare_ladder_batch(jobs) if jobs else []
        batch_seconds = perf_counter() - batch_start if jobs else 0.0
        offset = 0
        for p, route, report in zip(arrays, solutions, layer.route_reports):
            count = len(route.clusters)
            route_cache = cache
            _finish_route_elements(p, report, route, route_cache, seed, prepared[offset:offset + count])
            offset += count
            share = batch_seconds * count / len(jobs) if jobs else 0.0
            route.runtime_fit_ladder += share
            route.runtime_steps56 += share
    summary = {} if cache is None else cache.summary()
    return LayerSolution(layer, solutions, sum((r.runtime_seconds for r in solutions)), sum((r.runtime_steps34 for r in solutions)), sum((r.runtime_steps56 for r in solutions)), perf_counter() - start, summary, sum((r.runtime_fit_ladder for r in solutions)), sum((r.runtime_certificates for r in solutions)))
