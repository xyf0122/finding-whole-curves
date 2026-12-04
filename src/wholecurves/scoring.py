"""Scoring of marks against reference curves: credit, half coverage, precision, strict precision and false marks (Section 4.3)."""
from bisect import bisect_left
from bisect import bisect_right
from math import degrees
from math import isfinite
from math import isnan
from math import radians
import numpy as np
from .endpoints import endpoint_chords
from .geometry import stations, turning_angles

def match_marks(refs, marks, domain, surveyed, stations, variant='a'):
    """Both methods and every tier use positive-overlap, many-to-many correspondence."""
    if variant not in ('a', 'b', 'c'):
        raise ValueError(variant)
    rr = [(r, intersection([r['support']], domain)) for r in refs]
    rr = [(r, parts) for r, parts in rr if parts]
    pp = [(p, intersection([p['support']], domain)) for p in marks]
    pp = [(p, parts) for p, parts in pp if parts]
    near = [(r['support'][0] - 200, r['support'][1] + 200) for r in refs]
    tangent = subtract(intersection(domain, surveyed), near)
    targets = []
    for r, _ in rr:
        a, b = r['support']
        hpc, hpt = endpoint_chords(stations, a, b)
        targets.append((a - hpc, b + hpt))
    expanded = intersection(interval_union(targets), domain)
    hits = set()
    outcomes = []
    credited = []
    for p, parts in pp:
        touching = [r for r, rparts in rr if intersection(parts, rparts)]
        signs = {r['sign'] for r in touching if r['sign']}
        crosses = -1 in signs and 1 in signs
        accepted = touching if variant == 'a' else [r for r in touching if p['sign'] and r['sign'] == p['sign'] and (variant != 'c' or not crosses)]
        hits.update((r['id'] for r in accepted))
        valid = expanded
        if variant != 'a':
            valid = []
            if variant != 'c' or not crosses:
                for r, _ in rr:
                    if p['sign'] and p['sign'] == r['sign']:
                        a, b = r['support']
                        hpc, hpt = endpoint_chords(stations, a, b)
                        valid.append((a - hpc, b + hpt))
            valid = intersection(valid, domain)
        credited.extend(intersection(parts, valid))
        total = length(parts)
        inside = length(intersection(parts, surveyed))
        outcomes.append(dict(id=p['id'], hit=bool(accepted), score=p.get('score'), tangent=abs(length(intersection(parts, tangent)) - total) < 1e-07, surveyed=inside > 0, length=total, crossing=crosses))
    marked = interval_union((part for _, parts in pp for part in parts))
    return dict(hits=hits, outcomes=outcomes, references=len(rr), marks=len(pp), matched_marks=sum((x['hit'] for x in outcomes)), marked_m=length(marked), correct_m=length(credited), tangent_marks=sum((x['tangent'] for x in outcomes)), tangent_km=length(tangent) / 1000, surveyed_marks=sum((x['surveyed'] for x in outcomes)), surveyed_hits=sum((x['surveyed'] and x['hit'] for x in outcomes)))

def expert_references(xy, expert):
    """Reference curves from expert vertex classes: each maximal run of curve vertices, signed by its net turn."""
    from .benchmarks import common as pb
    s = stations(xy)
    turns = np.r_[0.0, turning_angles(xy), 0.0]
    refs = []
    for rid, (a, b) in enumerate(pb._runs(expert == 1)):
        sign = int(np.sign(turns[a:b + 1].sum()))
        lo, hi = (max(0, a - 1), min(len(s) - 1, b + 1)) if a == b else (a, b)
        refs.append(dict(id=rid, sign=sign, delta=float(turns[a:b + 1].sum()), support=(float(s[lo]), float(s[hi])), energy=3.0, expert_vertices=(int(a), int(b)), zero_net_turn=not bool(sign)))
    return refs

def score_road(xy, expert, marks):
    """Scores of one road against expert vertex classes; marks are dicts with sign and support in stations of xy."""
    refs = expert_references(xy, expert)
    s = stations(xy)
    domain = [(0.0, float(s[-1]))]
    marks = [dict(m, id=j) for j, m in enumerate(marks)]
    piece = dict(stations=s, refs=refs, surveyed=domain)
    signed = [r for r in refs if r['sign']]
    touched = match_marks(refs, marks, domain, domain, s, 'b')
    one = score_piece(piece, marks, domain, 1.0)
    three = score_piece(piece, marks, domain, 3.0)
    predicted = np.zeros(len(s), bool)
    for m in marks:
        predicted |= (s >= m['support'][0]) & (s <= m['support'][1])
    covered = [one['coverage'][r['id']] for r in signed]
    return dict(roads=1, expert_curves=len(refs), signed_expert_curves=len(signed), zero_net_turn_curves=len(refs) - len(signed), vertices=len(s), vertex_correct=int(np.sum(predicted == (expert == 1))), touch_same=sum((r['id'] in touched['hits'] for r in signed)), covered_half=sum((k >= 0.5 for k in covered)), marks=touched['marks'], matched_marks=touched['matched_marks'], tangent_marks=touched['tangent_marks'], tangent_km=touched['tangent_km'], credit_1h=sum((r['id'] in one['hits'] for r in signed)), credit_3h=sum((r['id'] in three['hits'] for r in signed)), denied_1h=one['denied'], denied_3h=three['denied'])

def score_piece(piece, marks, domain=None, tolerance_chords=1.0):
    """Counts behind the measures of Section 4.3 for one road."""
    s = np.asarray(piece['stations'], float)
    domain = [(float(s[0]), float(s[-1]))] if domain is None else domain
    refs = [r if 'delta' in r else dict(r, delta=float(r['sign'])) for r in piece['refs']]
    piece = dict(piece, stations=s, refs=refs, surveyed=piece.get('surveyed') or domain)
    marks = [dict(m, id=m.get('id', i)) for i, m in enumerate(marks)]
    tau = tolerance_chords * float(np.median(np.diff(s)))
    details = crossing_details(piece, marks, domain, tau)
    denied = {i for i, r in details.items() if r['strong_pairs'] and r['visible_opposite']}
    selected = [dict(m, sign=0) if m['id'] in denied else m for m in marks]
    result = match_marks(piece['refs'], selected, domain, piece['surveyed'], s, 'b')
    result['denied'] = len(denied)
    result['coverage'] = {r['id']: length(intersection([m['support'] for m in marks if m['sign'] == r['sign']], [r['support']])) / (r['support'][1] - r['support'][0]) for r in piece['refs'] if r['sign']}
    return result

def strict_matches(refs, marks, stations_):
    """One-to-one matches of marks to reference curves at intersection over union of at least 0.5 (strict precision)."""
    h = float(np.median(np.diff(stations_)))
    refs = [dict(dict(route_id='', piece=0, delta=float(r['sign']), length=r['support'][1] - r['support'][0]), **r) for r in refs]
    marks = [dict(dict(route_id='', piece=0, id=j), **m) for j, m in enumerate(marks)]
    return Correspondence(refs, h).strict(marks, h)

def _energy(ref):
    value = ref.get('energy')
    if value is None:
        return None
    value = float(value)
    return None if isnan(value) else value

def crossing_details(piece, marks, domain, tau):
    """Keep the original consecutive opposite-reference pairs; never rejoin them."""
    geometry = Correspondence(piece['refs'], tau)
    refs = {r['id']: r for r in piece['refs']}
    rows = {}
    for mark in marks:
        parts = intersection([mark['support']], domain)
        if not parts:
            continue
        strong, spill = geometry.crossings(parts)
        opposite = {rid for pair in strong for rid in pair if refs[rid]['sign'] == -mark['sign'] and mark['sign']}
        energies = [_energy(refs[rid]) for rid in opposite]
        visible = any((v is not None and v >= 3 for v in energies))
        faint = any((v is not None and v < 3 for v in energies))
        unknown = any((v is None for v in energies))
        rows[mark['id']] = dict(strong_pairs=sorted(strong, key=repr), spill_pairs=sorted(spill, key=repr), opposite_reference_ids=sorted(opposite, key=repr), visible_opposite=visible, faint_opposite=faint, unknown_opposite=unknown, unknown_mark_sign=not bool(mark['sign']), faint_only=bool(energies) and faint and (not visible) and (not unknown))
    return rows

def populations(ref):
    """absolute-deflection convention, unchanged for signed input refs."""
    out = ['all']
    energy = ref.get('energy')
    if energy is not None and isfinite(energy) and (energy >= 3):
        out.append('map-visible')
    if degrees(abs(ref.get('delta') or 0)) >= 10:
        if ref['radius'] <= 600:
            out.append('safety R<=600')
        if ref['radius'] <= 300:
            out.append('safety R<=300')
    return out

def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))

def move_endpoints(emitted, reference, tau):
    """Move each endpoint independently, preserving the interval's order."""
    return tuple((x + max(-tau, min(tau, y - x)) for x, y in zip(emitted, reference)))

def union_iou(ref, pred, tau):
    a, b = move_endpoints((pred[0][0], pred[-1][1]), (ref[0][0], ref[-1][1]), tau)
    if len(pred) == 1 and len(ref) == 1:
        inter = overlap((a, b), ref[0])
        return inter / (b - a + ref[0][1] - ref[0][0] - inter) if inter else 0.0
    parts = [(max(a, x) if i else a, min(b, y) if i < len(pred) - 1 else b) for i, (x, y) in enumerate(pred)]
    parts = [(x, y) for x, y in parts if x < y]
    i = j = 0
    inter = 0.0
    while i < len(ref) and j < len(parts):
        inter += overlap(ref[i], parts[j])
        if ref[i][1] < parts[j][1]:
            i += 1
        else:
            j += 1
    denom = sum((y - x for x, y in ref)) + sum((y - x for x, y in parts)) - inter
    return inter / denom if denom else 0.0

def bends(rows, tau):
    """Maximal consecutive signed runs, sorted in increasing retained station."""
    groups = []
    previous = None
    for r in sorted(rows, key=lambda v: (v['support'][0], v['support'][1], v['id'])):
        if r['delta'] == 0:
            previous = None
            continue
        if previous and r['sign'] and (previous['sign'] == r['sign']) and (r['support'][0] - previous['support'][1] < tau):
            groups[-1].append(r)
        else:
            groups.append([r])
        previous = r
    out = []
    for group in groups:
        parts = interval_union((r['support'] for r in group))
        out.append(dict(id=min((r['id'] for r in group)), members=tuple((r['id'] for r in group)), parts=parts, support=(parts[0][0], parts[-1][1]), sign=group[0]['sign'], delta=sum((r['delta'] for r in group)), scoped=any((r.get('scoped', True) for r in group)), primary=any((r.get('primary', False) for r in group))))
    return out

class SpanIndex:
    """Station-sorted interval lookup, including deeply nested supports."""

    def __init__(self, rows, support):
        self.rows = sorted(rows, key=lambda v: support(v)[0])
        self.lo = []
        self.hi = []
        upper = float('-inf')
        for r in self.rows:
            a, b = support(r)
            upper = max(upper, b)
            self.lo.append(a)
            self.hi.append(upper)

    def near(self, span, pad=0.0):
        a, b = span
        return self.rows[bisect_left(self.hi, a - pad):bisect_right(self.lo, b + pad)]

def greedy(edges):
    """Descending IoU, with original reference then prediction order for exact ties."""
    taken_r = set()
    taken_p = set()
    pairs = []
    for neg, i, j in sorted(edges):
        if i not in taken_r and j not in taken_p:
            taken_r.add(i)
            taken_p.add(j)
            pairs.append((i, j, -neg))
    return pairs

class Correspondence:

    def __init__(self, refs, tau):
        self.refs = refs
        self.tau = tau
        self.rr = {r['id']: r for r in refs}
        self.order = {r['id']: i for i, r in enumerate(refs)}
        self.index = SpanIndex(refs, lambda r: r['support'])
        ordered = sorted(refs, key=lambda r: (*r['support'], r['id']))
        opp = [(a, b) for a, b in zip(ordered, ordered[1:]) if a['sign'] * b['sign'] < 0]
        self.opposite = SpanIndex(opp, lambda p: (min((q['support'][0] for q in p)), max((q['support'][1] for q in p))))
        self.rb = bends(refs, tau)
        self.br_index = SpanIndex(enumerate(self.rb), lambda v: v[1]['support'])

    def crossings(self, parts):
        """Adjacent opposite-sign records touched on both sides, measured on actual union."""
        strong = set()
        spill = set()
        for a, b in self.opposite.near((parts[0][0], parts[-1][1])):
            v = min((sum((overlap(p, r['support']) for p in parts)) for r in (a, b)))
            if v > 0:
                (strong if v > self.tau else spill).add((a['id'], b['id']))
        return (strong, spill)

    def prep(self, preds):
        for p in preds:
            p['cross'], p['spill'] = self.crossings((p['support'],))
            p['edges'] = []
            if not p['sign'] or p['cross']:
                continue
            for r in self.index.near(p['support']):
                if r['sign'] != p['sign'] or not overlap(r['support'], p['support']):
                    continue
                v = union_iou((r['support'],), (p['support'],), self.tau)
                if v >= 0.5:
                    p['edges'].append((-v, self.order[r['id']]))

    def strict(self, preds, spacing):
        pairs = match_curves(self.refs, preds, {r['piece']: spacing for r in self.refs})
        return [(self.refs[i]['id'], preds[j]['id']) for i, j, _, _ in pairs]

    def tolerant(self, preds):
        edges = [(v, i, j) for j, p in enumerate(preds) for v, i in p['edges']]
        return [(self.refs[i]['id'], preds[j]['id']) for i, j, _ in greedy(edges)]

    def bend_match(self, preds):
        pb = bends(preds, self.tau)
        veto = {p['id'] for p in preds if p['cross']}
        edges = []
        for j, p in enumerate(pb):
            if not p['sign'] or veto.intersection(p['members']):
                continue
            if len(p['members']) > 1 and self.crossings(p['parts'])[0]:
                continue
            for i, r in self.br_index.near(p['support'], self.tau):
                if r['sign'] != p['sign'] or abs(p['delta'] - r['delta']) > max(radians(10), 0.25 * abs(r['delta'])):
                    continue
                v = union_iou(r['parts'], p['parts'], self.tau)
                if v >= 0.5:
                    edges.append((-v, i, j))
        return (pb, greedy(edges))

    def evaluate(self, preds, spacing):
        self.prep(preds)
        raw = self.strict(preds, spacing)
        safe = self.strict([p for p in preds if not p['cross']], spacing) if any((p['cross'] for p in preds)) else raw
        l2 = self.tolerant(preds)
        pb, l3 = self.bend_match(preds)
        return (raw, safe, l2, pb, l3)

def support_match(reference, prediction, spacing):
    """Same RouteId/piece, IoU>=.5; short reference <=2 median vertex spacings."""
    if reference['route_id'] != prediction['route_id'] or reference['piece'] != prediction['piece']:
        return None
    a, b = reference['support']
    c, d = prediction['support']
    overlap = max(0.0, min(b, d) - max(a, c))
    union = max(b, d) - min(a, c)
    iou = overlap / union if union > 0 else 0.0
    if iou >= 0.5:
        return ('IoU', iou)
    pi = prediction.get('pi_station')
    if reference['length'] <= 2 * spacing and pi is not None and (a <= pi <= b) and (overlap > 0):
        return ('short_PI', iou)
    return None

def match_curves(references, predictions, spacing_by_piece):
    """Deterministic one-to-one maximum-IoU-first greedy correspondence."""
    candidates = []
    for i, r in enumerate(references):
        for j, p in enumerate(predictions):
            hit = support_match(r, p, spacing_by_piece[r['piece']])
            if hit:
                candidates.append((hit[0] != 'IoU', -hit[1], i, j, hit[0]))
    used_r = set()
    used_p = set()
    pairs = []
    for _, negative_iou, i, j, rule in sorted(candidates):
        if i in used_r or j in used_p:
            continue
        used_r.add(i)
        used_p.add(j)
        pairs.append((i, j, rule, -negative_iou))
    return pairs

def interval_union(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        elif a < b:
            out.append((a, b))
    return tuple(out)

def intersection(left, right):
    return interval_union(((max(a, c), min(b, d)) for a, b in left for c, d in right if min(b, d) > max(a, c)))

def subtract(parts, excluded):
    result = []
    excluded = interval_union(excluded)
    for a, b in parts:
        cursor = a
        for c, d in excluded:
            if d <= cursor:
                continue
            if c >= b:
                break
            if c > cursor:
                result.append((cursor, min(c, b)))
            cursor = max(cursor, d)
        if cursor < b:
            result.append((cursor, b))
    return interval_union(result)

def length(parts):
    return sum((b - a for a, b in interval_union(parts)))
