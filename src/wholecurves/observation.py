"""Observation model of each road and of the layer: lineage class, noise fit and flags."""
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from time import perf_counter
import numpy as np
from .geometry import chords, headings
from .lineage import classify_layer_fingerprints, classify_lineage
from .noise import NoiseReport, calibrate_layer_noise, calibrate_noise
from .thinning import _same_retained_map, thin_interpolated

@dataclass
class LineageReport:
    route_id: str | None
    lineage_class: str
    observation_model: dict
    sampling_parameters: dict
    parameter_intervals: dict
    population_slope: float | None
    class_shares: dict
    noise: NoiseReport | None
    flags: list = field(default_factory=list)
    vertices: int = 0
    runtime_seconds: float = 0.0
    source_mapping: object = None

def inflated_corridor(epsilon, sigma, n, dense_sagitta, theta_max, alpha=0.05):
    """(epsilon+b+s_E) sec(theta_max), including all three terms."""
    if min(epsilon, sigma, dense_sagitta) < 0 or n < 1 or (not 0 < alpha < 1):
        raise ValueError('invalid corridor parameters')
    if theta_max >= np.pi / 2:
        return np.inf
    tail = -np.expm1(np.log1p(-alpha) / n)
    b = sigma * np.sqrt(-2 * np.log(tail))
    return float((epsilon + b + dense_sagitta) / np.cos(theta_max))

def _route_report(xy, route_id=None, alpha1=0.05, fp=None, calibrate=True, *, _mapping=None):
    """Classify -> observation model -> noise calibration; never consumes truth."""
    start = perf_counter()
    if not 0 < alpha1 < 0.5:
        raise ValueError('alpha1 must lie in (0,.5)')
    mapping = _same_retained_map(xy, _mapping)
    p = mapping.xy
    fp = classify_lineage(p, _mapping=mapping) if fp is None else fp
    kind = fp.lineage_class
    flags = list(fp.flags)
    hd = np.unwrap(headings(p))
    theta = float(np.ptp(hd) / 2)
    sec = np.inf if theta >= np.pi / 2 else float(1 / np.cos(theta))
    observation = dict(kind='undetermined', corridor_half_width=None, theta_max=theta)
    noise = None
    parameters = fp.parameters
    intervals = fp.parameter_intervals
    exact_runs = None
    if kind.startswith('E-'):
        observation['kind'] = 'exact'
    elif kind == 'B-quantised':
        observation.update(kind='corridor', corridor_half_width=fp.parameters['q'] / np.sqrt(2) * sec, metric='matched_abscissa', scope='vertex_quantisation_only')
        flags += ['corridor_conditional_on_heading_bound', 'between_vertex_truth_sagitta_unknown']
    elif kind == 'B-DP':
        eps = fp.parameter_intervals['epsilon'][1]
        observation.update(kind='exact_plus_corridor', corridor_half_width=eps * sec, metric='matched_abscissa', scope='continuous_arc_DP_assumption')
        flags += ['corridor_conditional_on_DP_and_heading_bound', 'finite_sample_DP_sagitta_uncertainty']
    elif kind.startswith('S-'):
        noise = calibrate_noise(p, alpha1) if calibrate else NoiseReport()
        observation.update(kind='likelihood', noise_model=noise.model, descriptive_upper_bounds=noise.upper_bounds)
        if kind in {'S-DP', 'S-DP-noisy'}:
            observation['kind'] = 'simulation_likelihood_preferred'
            sigma = noise.estimates.get('sigma_w', 0.0)
            h0 = float(np.quantile(chords(p), 0.1))
            n0 = max(len(p), int(np.ceil(np.sum(chords(p)) / h0)) + 1)
            observation.update(corridor_half_width=np.inf, corridor_estimate=inflated_corridor(fp.parameters['epsilon'], sigma, n0, 0.0, theta, alpha1), corridor_formula='(epsilon + b + s_E) * sec(theta_max)', dense_input_count_estimate=n0, dense_sagitta_bound=None)
            flags += ['DP_noisy_selection_bias', 'simulation_likelihood_preferred', 'dense_input_count_spacing_and_sagitta_unknown', 'no_certified_finite_DP_noisy_corridor']
    if 'DP_suspected' in flags and kind.startswith('S-'):
        observation.update(kind='simulation_likelihood_preferred', corridor_half_width=np.inf)
    if 'DP_possible' in flags:
        observation['selection_bias_policy'] = 'approximate selection-bias allowance; h0=min observed chord/4'
    if noise is not None:
        observation['certificate_api'] = 'certified_variance'
    if not np.isfinite(sec):
        flags.append('route_requires_local_linear_frames')
    if 'mixed_lineage' in flags:
        observation.update(kind='mixed_requires_segmentation', corridor_half_width=None)
        noise = calibrate_noise(p, alpha1) if calibrate else NoiseReport()
        flags.append('no_single_route_observation_model')
        from .exact_geometry import exact_curve_runs
        from .exact_geometry import exact_route_coverage
        exact_runs = exact_curve_runs(p)
        coverage = exact_route_coverage(p, exact_runs)
        if coverage['complete']:
            kind = 'E-unknown'
            parameters = {}
            intervals = {}
            noise = None
            observation.update(kind='exact', scope='full_route_validated_primitive_family', exact_geometry_conditions=coverage['conditions'], exporter_rule_identified=False)
            flags.append('mixed_exporter_resolved_by_full_exact_geometry_coverage')
    if mapping.removed:
        flags.append('densified_after_digitising')
    report = LineageReport(route_id, kind, observation, parameters, intervals, fp.population_slope, fp.class_shares, noise, flags, len(p), perf_counter() - start)
    report.source_mapping = mapping
    if exact_runs is not None:
        report._exact_geometry_cache = (p.copy(), exact_runs)
    return report

@dataclass
class LayerReport:
    layer_id: str | None
    lineage_class: str
    observation_model: dict
    sampling_parameters: dict
    parameter_intervals: dict
    population_slope: float | None
    class_shares: dict
    noise: NoiseReport | None
    route_reports: list
    local_lineage_classes: list
    testable_routes: list
    foreign_route_indices: list
    flags: list = field(default_factory=list)
    vertices: int = 0
    runtime_seconds: float = 0.0

def observe_layer(routes, layer_id=None, alpha1=0.05):
    """section 7: pool a caller-defined source layer, accepting only xy."""
    start = perf_counter()
    if not 0 < alpha1 < 0.5:
        raise ValueError('alpha1 must lie in (0,.5)')
    mappings = [thin_interpolated(p) for p in routes]
    arrays = [m.xy for m in mappings]
    if not arrays:
        raise ValueError('a layer requires at least one route')
    fp, local, foreign = classify_layer_fingerprints(arrays, _mappings=mappings)
    flags = list(fp.flags)
    if any((m.removed for m in mappings)):
        flags.append('densified_after_digitising')
    noise = None
    if fp.lineage_class.startswith('S-'):
        pool = [p for i, p in enumerate(arrays) if i not in foreign]
        noise = calibrate_layer_noise(pool, alpha1)
    reports = []
    for i, (p, evidence) in enumerate(zip(arrays, local)):
        inherited = evidence.lineage_class in {'undetermined', 'insufficient'}
        use_layer = i not in foreign and fp.lineage_class not in {'undetermined', 'insufficient'}
        route_fp = replace(fp, flags=[f for f in fp.flags if f != 'mixed_lineage'] + (['mixed_lineage'] if 'mixed_lineage' in evidence.flags else [])) if use_layer else evidence
        report = _route_report(p, str(i), alpha1, route_fp, calibrate=False, _mapping=mappings[i])
        local_flags = list(evidence.flags)
        if use_layer and fp.lineage_class not in {'S-DP', 'S-DP-noisy'}:
            local_flags = [f for f in local_flags if f not in {'DP_suspected', 'DP_established_sharp_common_height_edge'}]
        report.flags = list(dict.fromkeys(report.flags + local_flags))
        if use_layer:
            report.flags.append('observation_model_inherited_from_layer' if inherited else 'layer_population_rule_applied')
            covered_exact = 'mixed_exporter_resolved_by_full_exact_geometry_coverage' in report.flags
            report.noise = None if covered_exact else noise
            if noise is not None and (not covered_exact):
                report.observation_model.update(noise_model=noise.model, descriptive_upper_bounds=noise.upper_bounds, certificate_model='joint_confidence_set_sup', certificate_api='certified_variance')
        else:
            report.noise = None
        if i in foreign:
            report.flags.append('foreign_to_layer')
            report.observation_model['certificate_available'] = False
        report.source_mapping = mappings[i]
        if mappings[i].removed:
            report.flags.append('densified_after_digitising')
        reports.append(report)
    if foreign and 'mixed_lineage' not in flags:
        flags.append('mixed_lineage')
    category = 'exact' if fp.lineage_class.startswith('E-') else 'exact_plus_corridor' if fp.lineage_class == 'B-DP' else 'corridor' if fp.lineage_class.startswith('B-') else 'simulation_likelihood_preferred' if fp.lineage_class in {'S-DP', 'S-DP-noisy'} else 'likelihood' if fp.lineage_class.startswith('S-') else 'undetermined'
    observation = dict(kind=category, scope='per_route_frames')
    if noise is not None:
        observation.update(noise_model=noise.model, descriptive_upper_bounds=noise.upper_bounds, certificate_model='joint_confidence_set_sup', certificate_api='certified_variance')
    return LayerReport(layer_id, fp.lineage_class, observation, fp.parameters, fp.parameter_intervals, fp.population_slope, fp.class_shares, noise, reports, [f.lineage_class for f in local], [f.testable for f in local], foreign, flags, sum(map(len, arrays)), perf_counter() - start)
