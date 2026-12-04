"""Confirmed and potential tiers of the bend records."""
from collections.abc import Mapping
from math import isfinite
from .empirical_path import EMPIRICAL_CLASSES
from .segmentation import calibrated_bend_significant

def _origin(piece, mark):
    record = mark.get('record')
    identity = mark.get('element_id') or getattr(record, 'element_id', None)
    if identity is None:
        raise ValueError('marks require a stable element_id')
    return str(piece) + '/' + str(identity)

def _lineage(lineages, piece):
    value = lineages.get(piece) if isinstance(lineages, Mapping) else lineages[piece]
    return value if isinstance(value, str) else value.lineage_class

def demote_exact_curves(anchor, candidate, route_lineages):
    """Move bends of roads with an exact or simplified lineage to the potential tier, keeping the statistical-path marks."""
    result = dict(anchor)
    result['curve'] = anchor.get('curve', {})
    result['corner'] = anchor.get('corner', {})
    result['potential'] = dict(anchor.get('potential', {}))
    result['raw'] = dict(candidate.get('raw', {}))
    pieces = sorted(set().union(*(set(method.get(tier, {})) for method in (anchor, candidate) for tier in ('curve', 'potential'))))
    audit = dict(added_marks=0, demoted_curves=0, added_withheld=0, pieces=[])
    for piece in pieces:
        if _lineage(route_lineages, piece) not in EMPIRICAL_CLASSES:
            continue
        protected = {_origin(piece, mark) for tier in ('curve', 'potential') for mark in anchor.get(tier, {}).get(piece, ())}
        protected_curves = {_origin(piece, mark) for mark in anchor.get('curve', {}).get(piece, ())}
        delivered = []
        seen = set()
        source_tiers = {}
        for tier in ('curve', 'potential'):
            for mark in candidate.get(tier, {}).get(piece, ()):
                origin = _origin(piece, mark)
                if origin in seen:
                    raise ValueError('Repeated delivered proposal: ' + origin)
                seen.add(origin)
                source_tiers[origin] = tier
                if origin in protected_curves:
                    continue
                if origin not in protected:
                    record = mark.get('record')
                    score = confidence(record) if record is not None else mark.get('score')
                    mark = dict(mark, added=True, origin_id=origin, source_tier=tier, confidence=score)
                    audit['added_marks'] += 1
                    audit['demoted_curves' if tier == 'curve' else 'added_withheld'] += 1
                delivered.append(mark)
        if not protected.issubset(seen):
            raise ValueError('does not contain the protected anchor mark union')
        result['potential'][piece] = delivered
        raw = []
        for mark in candidate.get('raw', {}).get(piece, ()):
            origin = _origin(piece, mark)
            if origin in seen and origin not in protected:
                mark = dict(mark, added=True, origin_id=origin, source_tier=source_tiers[origin])
            raw.append(mark)
        result['raw'][piece] = raw
        audit['pieces'].append(dict(piece=piece, lineage=_lineage(route_lineages, piece), delivered=len(delivered), added=sum((bool(m.get('added')) for m in delivered))))
    return (result, audit)

def mark_tiers(raw, primary):
    source = tier_records(raw, primary)
    source['raw'] = {i: [e for e in r.elements if e.element_type in CURVES] for i, r in enumerate(raw.routes)}
    return {kind: {i: [dict(element_id=e.element_id, record=e, support=(e.pc_station, e.pt_station), sign=int(e.turn or 0), delta=e.delta, score=confidence(e), scoped=True, pi_station=e.pi_station, _withheld=kind == 'potential') for e in records] for i, records in group.items()} for kind, group in source.items()}
CURVES = frozenset(('curve', 'arc', 'compound', 'spiral', 'reverse'))

def tier_records(raw, primary):
    """Exact tier convention: primary curves plus raw bend test-withheld proposals."""
    return {'curve': {i: [e for e in r.elements if e.element_type in CURVES] for i, r in enumerate(primary.routes)}, 'potential': {i: [e for e in r.elements if e.element_type in CURVES and (not calibrated_bend_significant(e))] for i, r in enumerate(raw.routes)}}

def confidence(record):
    bounds = (record.intervals or {}).get('delta')
    se = (record.standard_errors or {}).get('delta')
    if bounds is None or se is None or (not isfinite(se)) or (se <= 0):
        return None
    score = max(bounds[0], -bounds[1]) / se
    return float(score) if isfinite(score) else None
