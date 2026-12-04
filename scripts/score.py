"""Score marks against reference curves with the measures of Section 4.3.

    python scripts/score.py marks.csv --expert testing-data-vertices.txt
    python scripts/score.py marks.csv --roads roads.gpkg --references references.csv

marks.csv is the output of run_layer.py or run_benchmarks.py (road_id, direction,
start_m, end_m; tier if present). With --expert the roads and the reference
curves come from a vertex file (id, x, y, class) in which class 1 marks a
curve vertex. With --references each row is a curve: road_id, start_m, end_m,
direction (left or right), and optionally radius_m, deflection_deg and
visibility (evidence that the curve is visible on the map; 3 or more counts).
A curve without a visibility value is treated as visible.
"""
from pathlib import Path
import argparse, csv, json, sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from wholecurves import scoring
from wholecurves.geometry import stations
from wholecurves.io import read_roads

MILE = 1.609344
SIGN = {'left': 1, 'right': -1, '1': 1, '-1': -1}


def read_marks(path, tiers):
    marks = {}
    with open(path, encoding='utf8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row.get('tier') and row['tier'] not in tiers:
                continue
            marks.setdefault(row['road_id'], []).append(dict(sign=SIGN.get(row['direction'], 0), support=(float(row['start_m']), float(row['end_m']))))
    return marks


def safety(reference, radius_m, deflection_deg):
    radius, delta = reference.get('radius'), reference.get('delta_deg')
    return radius is not None and delta is not None and radius <= radius_m and abs(delta) >= deflection_deg


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('marks')
    parser.add_argument('--expert', help='vertex file with expert classes (id, x, y, class)')
    parser.add_argument('--roads', help='road layer of the marks')
    parser.add_argument('--references', help='reference curves (road_id, start_m, end_m, direction, ...)')
    parser.add_argument('--tiers', nargs='+', default=['confirmed', 'potential'], choices=['confirmed', 'potential'])
    parser.add_argument('--tolerance', type=float, default=1.0, help='crossing tolerance in median chords (registered: 1)')
    parser.add_argument('--safety', action='store_true', help='count credit and coverage on safety curves only')
    parser.add_argument('--radius', type=float, default=600.0, help='safety radius in metres (600 m = 1,969 ft)')
    parser.add_argument('--deflection', type=float, default=10.0, help='safety deflection in degrees')
    args = parser.parse_args()
    marks = read_marks(args.marks, args.tiers)
    if args.expert:
        from wholecurves.benchmarks.roca import read_roca_vertices
        total = {}
        for road, (xy, classes) in read_roca_vertices(args.expert).items():
            for key, value in scoring.score_road(xy, classes, marks.get(str(road), [])).items():
                total[key] = total.get(key, 0)+value
        n = total['signed_expert_curves']
        total.update(touched_share=total['touch_same']/n, half_covered_share=total['covered_half']/n,
                     credit_share=total['credit_1h']/n, marks_on_curves_share=total['matched_marks']/total['marks'] if total['marks'] else None,
                     vertex_agreement=total['vertex_correct']/total['vertices'])
        print(json.dumps(total, indent=1)); sys.exit(0)
    if not (args.roads and args.references):
        parser.error('give --expert, or --roads and --references')
    references = {}
    with open(args.references, encoding='utf8', newline='') as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            value = lambda k: float(row[k]) if row.get(k) not in (None, '') else None
            references.setdefault(row['road_id'], []).append(dict(
                id=i, sign=SIGN.get(row['direction'], 0), support=(float(row['start_m']), float(row['end_m'])),
                energy=3.0 if value('visibility') is None else value('visibility'), radius=value('radius_m'), delta_deg=value('deflection_deg')))
    total = dict(curves=0, credited=0, half_covered=0, credited_and_covered=0, marks=0, marks_with_credit=0, false_marks=0, straight_km=0.,
                 strict_matches=0, denied_marks=0)
    for road in read_roads(args.roads):
        s = stations(road.xy); refs = references.get(road.route_id, []); own = marks.get(road.route_id, [])
        result = scoring.score_piece(dict(stations=s, refs=refs), own, tolerance_chords=args.tolerance)
        counted = [r for r in refs if r['sign'] and (not args.safety or safety(r, args.radius, args.deflection))]
        covered = {r['id'] for r in counted if result['coverage'].get(r['id'], 0.) >= .5}
        credited = {r['id'] for r in counted if r['id'] in result['hits']}
        strict = scoring.strict_matches(refs, own, s) if refs and own else []
        total['curves'] += len(counted); total['credited'] += len(credited); total['half_covered'] += len(covered)
        total['credited_and_covered'] += len(credited & covered); total['marks'] += result['surveyed_marks']
        total['marks_with_credit'] += result['surveyed_hits']; total['false_marks'] += result['tangent_marks']
        total['straight_km'] += result['tangent_km']; total['strict_matches'] += len(strict); total['denied_marks'] += result['denied']
    share = lambda a, b: a/b if b else None
    total.update(credit=share(total['credited'], total['curves']), half_covered_share=share(total['half_covered'], total['curves']),
                 precision=share(total['marks_with_credit'], total['marks']), strict_precision=share(total['strict_matches'], total['marks']),
                 false_marks_per_mile=share(total['false_marks'], total['straight_km']/MILE))
    print(json.dumps(total, indent=1))
