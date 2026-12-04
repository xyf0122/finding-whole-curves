"""The method on eight simulated roads, against stored marks, tiers, intervals, statuses and reasons."""
from pathlib import Path
import json, warnings
import numpy as np
import pytest

from wholecurves import LayerResult, MapCheckWarning, run_layer
from wholecurves.io import read_roads

DATA = Path(__file__).resolve().parent/'data'
EXPECTED = json.loads((DATA/'simulated_expected.json').read_text(encoding='utf8'))


@pytest.fixture(scope='module')
def roads():
    return read_roads(DATA/'simulated_roads.csv')


def layer(roads, digits):
    return [r.xy if digits is None else np.round(r.xy, digits) for r in roads]


def run(roads, digits, **options):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', MapCheckWarning)
        return run_layer(layer(roads, digits), **options)


def rows(result):
    out = []
    for tier in ('curve', 'potential'):
        for road, marks in sorted(result.marks.get(tier, {}).items()):
            for m in marks:
                interval = (getattr(m.get('record'), 'intervals', None) or {}).get('delta')
                out.append((int(road), tier, int(m['sign']), float(m['support'][0]), float(m['support'][1]),
                            None if interval is None else tuple(float(v) for v in interval)))
    return out


@pytest.mark.parametrize('name', list(EXPECTED))
def test_marks_statuses_and_reasons(roads, name):
    expected = EXPECTED[name]
    result = run(roads, expected['digits'])
    assert isinstance(result, LayerResult)
    assert [[r['status'], r['reason']] for r in result.roads] == expected['statuses']
    assert [bool(r['grid_material']) for r in result.roads] == expected['grids']
    found = rows(result)
    assert len(found) == len(expected['marks'])
    for got, want in zip(found, expected['marks']):
        assert got[:3] == tuple(want[:3])
        assert got[3] == pytest.approx(float(want[3]), abs=1e-6) and got[4] == pytest.approx(float(want[4]), abs=1e-6)
        if want[5] is None:
            assert got[5] is None
        else:
            assert got[5] == pytest.approx([float(v) for v in want[5]], abs=1e-9)


def test_material_grid_is_not_processed_and_warns(roads):
    with pytest.warns(MapCheckWarning):
        result = run_layer(layer(roads, 0))
    assert all(r['status'] == 'not processed' and r['reason'] == 'material_grid' for r in result.roads)
    assert not any(result.marks.get(tier) and any(result.marks[tier].values()) for tier in ('curve', 'potential'))


def test_presets_are_nested(roads):
    count = {}
    for preset in ('strict', 'default', 'screening'):
        result = run(roads, None, preset=preset)
        count[preset] = sum(len(v) for tier in ('curve', 'potential') for v in result.marks.get(tier, {}).values())
        if preset == 'strict':
            assert not any(result.marks.get('potential', {}).values())
    assert 0 < count['strict'] <= count['default'] <= count['screening']


def test_run_is_deterministic(roads):
    assert rows(run(roads, None)) == rows(run(roads, None))


def test_unreadable_road_keeps_its_place(roads):
    xy = layer(roads, None)
    with pytest.warns(MapCheckWarning):
        result = run_layer([xy[0], xy[1][:1], *xy[2:]])
    assert len(result.roads) == len(xy)
    assert result.roads[1]['status'] == 'not processed'
    assert 1 not in {int(k) for tier in ('curve', 'potential') for k, v in result.marks.get(tier, {}).items() if v}


def test_unknown_preset():
    with pytest.raises(ValueError):
        run_layer([np.zeros((3, 2))], preset='other')
