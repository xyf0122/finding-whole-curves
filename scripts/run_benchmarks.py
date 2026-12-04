"""Run the four benchmark re-implementations on a road layer.

    python scripts/run_benchmarks.py roads.gpkg --out results/ --state KY
    python scripts/run_benchmarks.py roads.csv --methods ai_tsai roca --classifier roca_czech

Writes one CSV per method with one row per curve. ROCA needs a classifier:
one shipped with the package (see wholecurves.benchmarks.CLASSIFIERS) or one
trained on a labelled vertex file with --train.
"""
from pathlib import Path
import argparse, csv, sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from wholecurves import benchmarks
from wholecurves.io import read_roads

FIELDS = ('road_id', 'curve_id', 'direction', 'start_m', 'end_m', 'deflection_deg', 'radius_m')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('layer')
    parser.add_argument('--out', default='results')
    parser.add_argument('--methods', nargs='+', default=list(benchmarks.SETTINGS), choices=list(benchmarks.SETTINGS))
    parser.add_argument('--state', default=None, help='IA or KY: lets the Bejleri speed class recognise Interstate identifiers')
    parser.add_argument('--classifier', default='roca_czech', choices=benchmarks.CLASSIFIERS)
    parser.add_argument('--train', default=None, help='labelled vertex file (id, x, y, class) to train ROCA on instead')
    parser.add_argument('--id-field', default='road_id')
    args = parser.parse_args()
    roads = read_roads(args.layer, id_field=args.id_field)
    classifier = None
    if 'roca' in args.methods:
        if args.train:
            from wholecurves.benchmarks.roca import train_from_vertex_file
            classifier = train_from_vertex_file(args.train)
        else:
            classifier = benchmarks.load_classifier(args.classifier)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        rows = []
        for road in roads:
            for r in benchmarks.run(method, road.xy, road.route_id, state=args.state, classifier=classifier):
                if r.element_type != 'curve':
                    continue
                rows.append(dict(road_id=road.route_id, curve_id=r.element_id, direction='left' if r.turn > 0 else 'right',
                                 start_m=r.pc_station, end_m=r.pt_station, deflection_deg=float(np.degrees(r.delta)),
                                 radius_m='' if r.radius is None else r.radius))
        with open(out/(method+'.csv'), 'w', encoding='utf8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
        print(f'{method}: {len(rows)} curves on {len(roads)} roads')
