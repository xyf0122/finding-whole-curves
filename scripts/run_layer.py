"""Run the method on a road layer.

    python scripts/run_layer.py roads.gpkg --out results/
    python scripts/run_layer.py roads.csv --preset screening --safety

Writes marks.csv (confirmed and potential curves with deflection and radius
intervals, as WKT in the input coordinate system) and roads.csv (status and
reason of every road). Coordinates must be projected, in metres.
"""
from pathlib import Path
import argparse, sys, warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from wholecurves import MapCheckWarning, run_layer
from wholecurves.io import read_roads, write_marks, write_roads
from wholecurves.settings import OutputFilters, filter_marks

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('layer', help='GeoPackage, GeoJSON, folder of ArcGIS query pages, CSV with WKT, or vertex table (road_id, x, y)')
    parser.add_argument('--out', default='results', help='output folder')
    parser.add_argument('--preset', default='default', choices=('strict', 'default', 'screening'))
    parser.add_argument('--id-field', default='road_id', help='attribute that identifies a road')
    parser.add_argument('--gpkg-layer', default=None, help='feature table of a GeoPackage')
    parser.add_argument('--safety', action='store_true', help='keep only curves with radius <= 1,969 ft and deflection >= 10 degrees')
    args = parser.parse_args()
    roads = read_roads(args.layer, id_field=args.id_field, layer=args.gpkg_layer)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', MapCheckWarning)
        result = run_layer(roads, preset=args.preset, layer_id=Path(args.layer).stem)
    if args.safety:
        result.marks = filter_marks(result.marks, OutputFilters(safety=True))
    out = Path(args.out)
    marks = write_marks(result, roads, out/'marks.csv'); write_roads(result, out/'roads.csv')
    print(f'{len(roads)} roads, {marks} marks written to {out}')
    for name, cell in result.summary.items():
        print(f"  {name}: {cell['roads']} roads, {cell['length']/1000:.1f} km")
    for warning in caught:
        print('warning:', warning.message)
