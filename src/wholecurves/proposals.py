"""Candidate pool of the learned layer and the admission of potential curves."""
from collections import Counter
from collections import defaultdict
from dataclasses import fields
from dataclasses import is_dataclass
from dataclasses import replace
from hashlib import sha256
import json
import numpy as np
import struct
PROPOSAL_SETTINGS = (dict(id='s025', tangent_slope=0.00025, penalty=0.025), dict(id='s0125', tangent_slope=0.000125, penalty=0.025))

def positive_overlap(a, b):
    return min(a[1], b[1]) > max(a[0], b[0])

def proposal_views(data, spec, calibration, extra, fit, setting, shift_fit):
    """All proposals and delivered bends under one of the two looser proposal settings, with the noise fits of the base run."""
    from .bend_test import fit_statistical
    from .endpoints import shift_endpoints
    from .empirical_path import fit_empirical
    from .empirical_path import merge_views
    chosen = next((s for s in PROPOSAL_SETTINGS if s['id'] == setting), None)
    if chosen is None:
        raise ValueError('Unknown proposal setting')
    configured = dict(spec, **{k: v for k, v in chosen.items() if k != 'id'})
    raw, primary = fit_statistical(data, configured, calibration)
    primary = shift_endpoints(data, primary, shift_fit)
    addition = fit_empirical(data, configured, conformal=fit.get('conformal'), endpoint_fractions=fit.get('endpoint_fractions'), noise_fits=extra.get('diagnostics', {}).get('strata', {}))
    return merge_views(raw, primary, addition)

def _identity(piece, mark):
    return (int(piece), tuple((float(x) for x in mark['support'])), int(mark.get('sign') or 0))

def build_pool(base, proposals):
    """One map-only row per base mark or new exact support/sign across settings."""
    pool = []
    occupied = defaultdict(list)
    for tier in ('curve', 'potential'):
        for piece in sorted(base.get(tier, {})):
            for mark in base[tier][piece]:
                occupied[piece].append(mark['support'])
                pool.append(dict(piece=piece, support=tuple(mark['support']), sign=int(mark.get('sign') or 0), record=mark.get('record'), mark=mark, uid=f"base/{piece}/{tier}/{mark['element_id']}", tier=tier, provenance=('base_' + tier,), settings=()))
    new = {}
    audit = dict(base_rows=len(pool), settings={})
    for config in PROPOSAL_SETTINGS:
        setting = config['id']
        method = proposals.get(setting, {})
        count = dict(delivered=0, overlap_dropped=0, within_setting_duplicates=0, new_unique=0, shared=0)
        seen = set()
        for tier in ('curve', 'potential'):
            for piece in sorted(method.get(tier, {})):
                for mark in method[tier][piece]:
                    count['delivered'] += 1
                    key = _identity(piece, mark)
                    if key in seen:
                        count['within_setting_duplicates'] += 1
                        continue
                    seen.add(key)
                    if any((positive_overlap(mark['support'], old) for old in occupied[piece])):
                        count['overlap_dropped'] += 1
                        continue
                    if key in new:
                        new[key]['settings'] += (setting,)
                        new[key]['provenance'] += (setting,)
                        count['shared'] += 1
                        continue
                    digest = sha256(json.dumps(key, separators=(',', ':')).encode()).hexdigest()[:20]
                    uid = f'new/{piece}/{digest}'
                    record = mark.get('record')
                    if record is not None:
                        record = replace(record, element_id='admitted/' + digest)
                    kept = dict(mark, element_id='admitted/' + digest, record=record)
                    new[key] = dict(piece=piece, support=tuple(mark['support']), sign=int(mark.get('sign') or 0), record=record, mark=kept, uid=uid, tier='new', provenance=(setting,), settings=(setting,))
                    count['new_unique'] += 1
        audit['settings'][setting] = count
    pool.extend(new.values())
    audit['new_rows'] = len(new)
    return (pool, audit)

def apply_learned(base, pool, probabilities, *, promotion=False, admission=False, ranking=False, promotion_threshold=2.0, admission_threshold=2.0, setting='s025'):
    """Add learned admissions to the potential tier; every mark of the base output is kept unchanged."""
    if len(pool) != len(probabilities):
        raise ValueError('Candidate probability alignment failed')
    result = dict(base)
    result['curve'] = {i: list(marks) for i, marks in base.get('curve', {}).items()}
    result['potential'] = {i: [] for i in base.get('potential', {})}
    audit = dict(promoted=0, admitted=0, displayed=0, base_marks=0)
    for candidate, probability in zip(pool, probabilities, strict=True):
        piece, tier = (candidate['piece'], candidate['tier'])
        probability = float(probability)
        if not 0.0 <= probability <= 1.0:
            raise ValueError('Calibrated probabilities must be finite in [0,1]')
        mark = candidate['mark']
        if tier == 'curve':
            audit['base_marks'] += 1
            continue
        if tier == 'potential':
            audit['base_marks'] += 1
            promote = bool(promotion and probability >= promotion_threshold)
            output_tier = 'curve' if promote else 'potential'
            shown = dict(mark, learned_uid=candidate['uid'])
            if promote:
                shown.update(learned_promoted=True, learned_licence='inferred empirical promotion')
                audit['promoted'] += 1
        elif tier == 'new':
            if not (admission and setting in candidate['settings'] and (probability >= admission_threshold)):
                continue
            output_tier = 'potential'
            shown = dict(mark, learned_uid=candidate['uid'], learned_admitted=True, learned_setting=setting, learned_licence='inferred empirical proposal')
            audit['admitted'] += 1
        else:
            raise ValueError('Unknown candidate source tier')
        if ranking and output_tier == 'potential':
            shown['learned_probability'] = probability
            audit['displayed'] += 1
        result[output_tier].setdefault(piece, []).append(shown)
    check = preservation(base, result)
    if not all(check.values()):
        raise AssertionError('changed or lost a protected base mark')
    return (result, dict(audit, preservation=check))

def _plain(mark):
    return {k: v for k, v in mark.items() if not k.startswith('learned_')}

def _typed_payload(value):
    """Represent dataclasses and container kinds without reference-graph identity."""
    kind = (type(value).__module__, type(value).__qualname__)
    if is_dataclass(value) and (not isinstance(value, type)):
        return ('dataclass', kind, tuple(((f.name, _typed_payload(getattr(value, f.name))) for f in fields(value))))
    if isinstance(value, dict):
        pairs = [(canonical_scientific_bytes(_typed_payload(k)), _typed_payload(v)) for k, v in value.items()]
        pairs.sort(key=lambda item: item[0])
        return ('mapping', kind, tuple(pairs))
    if isinstance(value, (list, tuple)):
        return ('sequence', kind, tuple((_typed_payload(v) for v in value)))
    if isinstance(value, (set, frozenset)):
        return ('set', kind, tuple(sorted((canonical_scientific_bytes(_typed_payload(v)) for v in value))))
    return value

def preservation(base, candidate):
    """Exact typed field equality and multiplicity; base curves remain curves."""
    cache = {}

    def digest(mark):
        key = id(mark)
        if key not in cache:
            cache[key] = sha256(canonical_scientific_bytes(_typed_payload(_plain(mark)))).digest()
        return cache[key]

    def entries(method, tiers):
        return Counter(((i, mark['element_id'], digest(mark)) for tier in tiers for i, marks in method.get(tier, {}).items() for mark in marks))
    original = entries(base, ('curve', 'potential'))
    delivered = entries(candidate, ('curve', 'potential'))
    old_curves = entries(base, ('curve',))
    curves = entries(candidate, ('curve',))
    return dict(base_union_preserved=all((delivered[k] >= v for k, v in original.items())), math_floor_preserved=all((curves[k] >= v for k, v in old_curves.items())))

def _typed(value):
    """Lossless deterministic representation, including float bits and typed keys."""
    if value is None:
        return ['none']
    if isinstance(value, np.generic):
        return ['numpy_scalar', value.dtype.str, value.tobytes().hex()]
    if isinstance(value, bool):
        return ['bool', value]
    if isinstance(value, int):
        return ['int', str(value)]
    if isinstance(value, float):
        return ['float64', struct.pack('!d', value).hex()]
    if isinstance(value, str):
        return ['str', value]
    if isinstance(value, bytes):
        return ['bytes', value.hex()]
    if isinstance(value, np.ndarray):
        return ['ndarray', value.dtype.str, list(value.shape), value.tobytes(order='C').hex()]
    if isinstance(value, dict):
        items = [(_typed(k), _typed(v)) for k, v in value.items()]
        items.sort(key=lambda kv: json.dumps(kv[0], separators=(',', ':'), ensure_ascii=False))
        return ['dict', items]
    if isinstance(value, (tuple, list)):
        return ['tuple' if isinstance(value, tuple) else 'list', [_typed(v) for v in value]]
    if isinstance(value, (set, frozenset)):
        return ['set', sorted([_typed(v) for v in value], key=lambda v: json.dumps(v, separators=(',', ':')))]
    raise TypeError('Unsupported scientific output type: ' + type(value).__name__)

def canonical_scientific_bytes(value):
    return json.dumps(_typed(value), separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf8')
