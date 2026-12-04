"""The shipped tables are complete and the table script rebuilds from them."""
from pathlib import Path
import csv, gzip, importlib.util, io

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'data/results'


def script():
    spec = importlib.util.spec_from_file_location('reproduce_tables', ROOT/'scripts/reproduce_tables.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_every_data_file_is_documented_and_readable():
    documented = (ROOT/'docs/DATA.md').read_text(encoding='utf8')
    for path in sorted(RESULTS.iterdir()):
        assert '`'+path.name+'`' in documented, path.name
        if path.suffix == '.json':
            continue
        stream = io.TextIOWrapper(gzip.open(path), encoding='utf8', newline='') if path.suffix == '.gz' else open(path, encoding='utf8', newline='')
        with stream:
            reader = csv.reader(stream); header = next(reader); first = next(reader)
        assert len(header) == len(first) and all(header)


def test_tables_rebuild():
    tables = script().build()
    assert list(tables) == ['1a', '1b', '2', '3', 'B.2', 'B.3', 'C.1', 'C.2', 'E.2', 'E.3']
    for table in tables.values():
        assert table['rows'] and all(len(row) <= len(table['header']) for row in table['rows'])


def test_czech_test_file_counts():
    rows = script().load('czech_roads')
    row = next(r for r in rows if (r['split'], r['method'], r['tier'], r['status_scope']) == ('test', 'repaired', 'combined', 'all'))
    assert (int(row['touch_same']), int(row['signed_expert_curves'])) == (206, 219)


def test_county_counts():
    rows = script().load('counties')
    assert len(rows) == 286
