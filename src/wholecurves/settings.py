"""Presets and display filters (Appendix D)."""
from collections.abc import Mapping
from dataclasses import dataclass
import math
from .parameters import INTERNATIONAL_FOOT_M, finite, get
DEFAULT_ADMISSION = 0.7196261682242994
SCREENING_ADMISSION = 0.1897168493476682
PRESETS = ('strict', 'default', 'screening')

@dataclass(frozen=True)
class ModelSettings:
    interval_level: float = 0.95
    tangent_slope: float = 0.0005
    spline_penalty: float = 0.05

    def __post_init__(self):
        if self.interval_level not in (0.9, 0.95, 0.99):
            raise ValueError('bend test level must be .90, .95, or .99')
        if finite(self.tangent_slope) is None or self.tangent_slope <= 0:
            raise ValueError('Tangent slope must be finite and positive (rad/m)')
        if finite(self.spline_penalty) is None or self.spline_penalty <= 0:
            raise ValueError('Spline penalty must be finite and positive')

    @property
    def validated(self):
        return self == ModelSettings()

    def configure_spec(self, spec):
        """Copy geometry settings; caller must rerun nondefault models."""
        return dict(spec, tangent_slope=self.tangent_slope, penalty=self.spline_penalty)

@dataclass(frozen=True)
class OutputFilters:
    tiers: tuple = ('curve', 'potential')
    include_learned_promoted: bool = True
    include_learned_admitted: bool = True
    potential_min_confidence: float | None = None
    ranking_enabled: bool = False
    safety: bool = False
    r_max_ft: float = 1968.5
    delta_min_deg: float = 10.0
    boundary_policy: str = 'point'
    minimum_length_ft: float = 0.0
    minimum_delta_deg: float = 0.0

    def __post_init__(self):
        if not self.tiers or not set(self.tiers) <= {'curve', 'potential'}:
            raise ValueError('Output tiers must be curve and/or potential')
        if self.boundary_policy not in ('point', 'interval'):
            raise ValueError('Boundary policy must be point or interval')
        for name in ('r_max_ft', 'delta_min_deg', 'minimum_length_ft', 'minimum_delta_deg'):
            if finite(getattr(self, name)) is None or getattr(self, name) < 0:
                raise ValueError(name + ' must be finite and nonnegative')
        if self.potential_min_confidence is not None and finite(self.potential_min_confidence) is None:
            raise ValueError('Minimum confidence must be finite')
        if self.ranking_enabled and self.potential_min_confidence is not None and (not 0 <= self.potential_min_confidence <= 1):
            raise ValueError('Probability threshold must be in [0,1]')

def is_promoted(mark):
    return bool(mark.get('alt_promoted') or mark.get('learned_promoted') or mark.get('basis') == 'learned promotion')

def is_admitted(mark):
    return bool(mark.get('alt_admitted') or mark.get('learned_admitted') or mark.get('basis') == 'learned admission')

def tier_reason(mark, tier):
    if is_promoted(mark):
        return 'learned promotion'
    if is_admitted(mark):
        return 'learned admission'
    if tier == 'curve':
        return 'passed the test'
    lineage = str(get(mark.get('record'), 'lineage_class') or mark.get('lineage') or '')
    return 'non-digitized lineage' if lineage and (not lineage.startswith('S')) else 'failed the test'

def score_lookup_keys(mark, piece=None):
    """Candidate UIDs bind scores; tuple fallback is only for marks without UID."""
    uids = tuple((mark.get(name) for name in ('alt_uid', 'learned_uid', 'uid') if mark.get(name) is not None))
    return uids if uids else ((piece, mark.get('element_id')),)

def admission_score(mark, scores=None, *, piece=None):
    value = finite(mark.get('adm_score'))
    if value is not None:
        return value
    if scores is not None:
        for key in score_lookup_keys(mark, piece):
            if key is not None and key in scores:
                entry = scores[key]
                return finite(entry.get('adm_score') if isinstance(entry, Mapping) else entry)
    return None

def test_z(record):
    """Signed bend test interval clearance / model SE, exactly the feature."""
    pair = _ordered_interval((get(record, 'intervals', {}) or {}).get('delta'))
    se = finite((get(record, 'standard_errors', {}) or {}).get('delta'))
    return finite(max(pair[0], -pair[1]) / se) if pair is not None and se is not None and (se > 0) else None

def _ordered_interval(value):
    try:
        if len(value) != 2:
            return None
        low, high = map(float, value)
    except (TypeError, ValueError, OverflowError):
        return None
    return (low, high) if not math.isnan(low) and (not math.isnan(high)) and (low <= high) else None

def _abs_interval(value):
    pair = _ordered_interval(value)
    return None if pair is None else (0.0 if pair[0] <= 0 <= pair[1] else min(map(abs, pair)), max(map(abs, pair)))

def safety_status(record, *, r_max_ft=1968.5, delta_min_deg=10.0):
    """Return yes/no/boundary; thresholds describe output use, not detection."""
    threshold, angle = (r_max_ft * INTERNATIONAL_FOOT_M, math.radians(delta_min_deg))
    ci = get(record, 'intervals', {}) or {}
    radius_box, angle_box = (_ordered_interval(ci.get('radius')), _abs_interval(ci.get('delta')))
    if radius_box is not None and radius_box[0] <= threshold < radius_box[1] or (angle_box is not None and angle_box[0] < angle <= angle_box[1]):
        return 'boundary'
    radius, delta = (finite(get(record, 'radius')), finite(get(record, 'delta')))
    return 'yes' if radius is not None and delta is not None and (0 < radius <= threshold) and (abs(delta) >= angle) else 'no'

def _select(method, predicate):
    result = dict(method)
    for tier in ('curve', 'potential'):
        group = method.get(tier, {})
        if not isinstance(group, Mapping):
            raise TypeError('Method tiers must map route-piece identifiers to mark lists')
        result[tier] = {piece: [mark for mark in marks if predicate(mark, tier, piece)] for piece, marks in group.items()}
    return result

def apply_preset(method, preset='default', *, admission_scores=None):
    """Marks of one preset (strict, default or screening) selected from the screening set, without changing any mark."""
    if preset not in PRESETS:
        raise ValueError('Preset must be strict, default, or screening')

    def keep(mark, tier, piece):
        if preset == 'strict':
            return tier == 'curve' and tier_reason(mark, tier) == 'passed the test'
        if is_admitted(mark):
            score = admission_score(mark, admission_scores, piece=piece)
            if score is None:
                raise ValueError('A learned-admitted mark is missing its admission score')
            return score >= (DEFAULT_ADMISSION if preset == 'default' else SCREENING_ADMISSION)
        return True
    return _select(method, keep)

def filter_marks(method, filters=None, *, confidence_scores=None):
    """Return a display subset; leave detection, source marks and raw view intact."""
    filters = OutputFilters() if filters is None else filters

    def keep(mark, tier, piece):
        if tier not in filters.tiers or (is_promoted(mark) and (not filters.include_learned_promoted)) or (is_admitted(mark) and (not filters.include_learned_admitted)):
            return False
        record = mark.get('record') or mark
        delta = finite(get(record, 'delta'))
        pc, pt = (finite(get(record, 'pc_station')), finite(get(record, 'pt_station')))
        length = pt - pc if pc is not None and pt is not None else finite(get(record, 'length'))
        if filters.minimum_length_ft > 0 and (length is None or length < filters.minimum_length_ft * INTERNATIONAL_FOOT_M):
            return False
        if filters.minimum_delta_deg > 0 and (delta is None or abs(delta) < math.radians(filters.minimum_delta_deg)):
            return False
        if tier == 'potential' and filters.potential_min_confidence is not None:
            score = finite(mark.get('p_curve')) if filters.ranking_enabled else test_z(record)
            if filters.ranking_enabled and score is None and (confidence_scores is not None):
                for key in score_lookup_keys(mark, piece):
                    if key in confidence_scores and isinstance(confidence_scores[key], Mapping):
                        score = finite(confidence_scores[key].get('p_curve'))
                        break
            if score is None or score < filters.potential_min_confidence:
                return False
        if not filters.safety:
            return True
        radius = finite(get(record, 'radius'))
        rlimit, dlimit = (filters.r_max_ft * INTERNATIONAL_FOOT_M, math.radians(filters.delta_min_deg))
        if filters.boundary_policy == 'point':
            return radius is not None and delta is not None and (0 < radius <= rlimit) and (abs(delta) >= dlimit)
        ci = get(record, 'intervals', {}) or {}
        rbox, dbox = (_ordered_interval(ci.get('radius')), _abs_interval(ci.get('delta')))
        rlo = rbox[0] if rbox is not None else radius
        dhi = dbox[1] if dbox is not None else None if delta is None else abs(delta)
        return rlo is not None and dhi is not None and (rlo <= rlimit) and (dhi >= dlimit) and (rbox is None or rbox[1] > 0)
    return _select(method, keep)
