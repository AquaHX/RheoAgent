"""Candidate tolerance-map models compared during map development."""
CANDIDATES = [
    dict(family='et_joint', params=dict(leaf=1)), dict(family='et_joint', params=dict(leaf=2)),
    dict(family='hgb_separate', params=dict(leaf=7, nodes=31)),
    dict(family='hb_et_joint', params=dict(leaf=1)), dict(family='hb_hgb_separate', params=dict(leaf=7, nodes=31)),
    dict(family='hb_regime', params=dict(gate='et', cut=.5, leaf=1)), dict(family='hb_regime', params=dict(gate='hgb', cut=.5, leaf=1)),
    dict(family='hb_catboost_joint', params=dict(depth=6)), dict(family='response_sqrt_hb_et_joint', params=dict(leaf=1)),
    dict(family='gravity_et_joint', params=dict(leaf=1)), dict(family='gravity_catboost_joint', params=dict(depth=6)),
]
