"""The four benchmark re-implementations on one clean curve."""
import numpy as np
import pytest

from wholecurves import benchmarks

RADIUS, DEFLECTION, STEP = 200., np.radians(60.), 10.


def road():
    """300 m straight, a left arc of radius 200 m through 60 degrees, 300 m straight; a vertex every 10 m."""
    bend = STEP/RADIUS; n = int(round(DEFLECTION/bend))
    heading = np.r_[np.zeros(30), (np.arange(n)+.5)*bend, np.full(30, DEFLECTION)]
    xy = np.r_[[[0., 0.]], np.c_[np.cos(heading), np.sin(heading)].cumsum(axis=0)*STEP]
    return xy, (300., 300.+n*STEP)


def curves(method, **options):
    xy, _ = road()
    return [r for r in benchmarks.run(method, xy, 'road', **options) if r.element_type == 'curve']


@pytest.mark.parametrize('method', ['ai_tsai', 'bejleri', 'curvefinder', 'roca'])
def test_finds_the_curve(method):
    options = dict(classifier=benchmarks.load_classifier('roca_czech')) if method == 'roca' else {}
    found = curves(method, **options)
    _, (start, end) = road()
    assert len(found) == 1
    curve = found[0]
    assert curve.turn > 0 and curve.delta > 0
    assert curve.pc_station < end and curve.pt_station > start
    overlap = min(curve.pt_station, end)-max(curve.pc_station, start)
    assert overlap > 0.5*(end-start)
    assert abs(np.degrees(curve.delta)-60.) < 15.


def test_settings_can_be_overridden():
    assert len(curves('curvefinder', threshold_degrees=10.)) == 0


def test_roca_needs_a_classifier():
    with pytest.raises(ValueError):
        benchmarks.run('roca', road()[0])


def test_unknown_names():
    with pytest.raises(ValueError):
        benchmarks.run('other', road()[0])
    with pytest.raises(ValueError):
        benchmarks.load_classifier('other')
