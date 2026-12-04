"""The measures of Section 4.3 on small hand-made cases."""
import numpy as np

from wholecurves import scoring

STATIONS = np.arange(0., 2001., 20.)


def reference(i, a, b, sign, visibility=5.0):
    return dict(id=i, sign=sign, support=(a, b), energy=visibility)


def mark(a, b, sign):
    return dict(sign=sign, support=(a, b))


def piece(*refs):
    return dict(stations=STATIONS, refs=list(refs))


def test_credit_needs_the_same_direction():
    refs = piece(reference(0, 400., 600., 1))
    assert scoring.score_piece(refs, [mark(380., 620., 1)])['hits'] == {0}
    assert scoring.score_piece(refs, [mark(380., 620., -1)])['hits'] == set()


def test_coverage_is_the_share_under_same_direction_marks():
    refs = piece(reference(0, 400., 600., 1))
    result = scoring.score_piece(refs, [mark(400., 450., 1), mark(550., 600., 1), mark(450., 550., -1)])
    assert abs(result['coverage'][0]-0.5) < 1e-12


def test_crossing_rule_denies_a_mark_that_runs_into_a_visible_opposite_curve():
    refs = piece(reference(0, 400., 600., 1), reference(1, 600., 800., -1))
    crossing = [mark(380., 700., 1)]
    denied = scoring.score_piece(refs, crossing, tolerance_chords=1.0)
    assert denied['denied'] == 1 and denied['hits'] == set()
    within = scoring.score_piece(refs, [mark(380., 615., 1)], tolerance_chords=1.0)
    assert within['denied'] == 0 and within['hits'] == {0}
    wide = scoring.score_piece(refs, crossing, tolerance_chords=6.0)
    assert wide['denied'] == 0 and wide['hits'] == {0}


def test_opposite_curve_that_is_not_map_visible_does_not_deny():
    refs = piece(reference(0, 400., 600., 1), reference(1, 600., 800., -1, visibility=1.0))
    result = scoring.score_piece(refs, [mark(380., 700., 1)])
    assert result['denied'] == 0 and result['hits'] == {0}


def test_false_marks_lie_on_straight_road_away_from_curves():
    refs = piece(reference(0, 400., 600., 1))
    result = scoring.score_piece(refs, [mark(1200., 1300., 1), mark(610., 700., 1), mark(420., 580., 1)])
    assert result['tangent_marks'] == 1
    assert abs(result['tangent_km']-(200.+1200.)/1000.) < 1e-9
    assert result['surveyed_marks'] == 3 and result['surveyed_hits'] == 1


def test_strict_precision_needs_half_overlap():
    refs = [reference(0, 400., 600., 1)]
    assert len(scoring.strict_matches(refs, [mark(410., 610., 1)], STATIONS)) == 1
    assert len(scoring.strict_matches(refs, [mark(550., 900., 1)], STATIONS)) == 0
    assert len(scoring.strict_matches(refs, [mark(410., 610., 1), mark(400., 600., 1)], STATIONS)) == 1


def test_expert_vertex_classes():
    angle = np.r_[np.zeros(20), np.full(10, np.radians(4.)), np.zeros(20)].cumsum()
    xy = np.c_[np.cos(angle), np.sin(angle)].cumsum(axis=0)*20.
    expert = np.zeros(len(xy), int); expert[20:31] = 1
    s = np.r_[0., np.hypot(*np.diff(xy, axis=0).T).cumsum()]
    refs = scoring.expert_references(xy, expert)
    assert len(refs) == 1 and refs[0]['sign'] == 1
    score = scoring.score_road(xy, expert, [mark(float(s[20]), float(s[30]), 1)])
    assert score['signed_expert_curves'] == 1 and score['touch_same'] == 1 and score['covered_half'] == 1
    assert score['credit_1h'] == 1 and score['matched_marks'] == 1 and score['vertex_correct'] == score['vertices']
    wrong = scoring.score_road(xy, expert, [mark(float(s[20]), float(s[30]), -1)])
    assert wrong['touch_same'] == 0 and wrong['covered_half'] == 0
