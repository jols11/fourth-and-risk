from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import pytest
from pipeline import FEATURES, by_team, curate, split, train


@pytest.fixture
def plays():
    return pd.DataFrame([dict(game_id='a', play_id=i, posteam='PHI', defteam='DAL', season=2021,
                              qtr=2, down=4, timeout=0, penalty=0, qb_kneel=0, qb_spike=0,
                              play_type=action, yardline_100=45, ydstogo=i+1,
                              game_seconds_remaining=1800, score_differential=-7)
                         for i, action in enumerate(['pass','punt','field_goal','run'])])


def test_duplicate(plays):
    with pytest.raises(ValueError):
        curate(duckdb.connect(), pd.concat([plays, plays]))


@pytest.mark.parametrize('field,value', [('yardline_100',0), ('yardline_100',100), ('ydstogo',46),
                                          ('qtr',5), ('penalty',1), ('timeout',1), ('qb_kneel',1),
                                          ('qb_spike',1), ('play_type','no_play'), ('down',3),
                                          ('score_differential',None), ('play_type',None)])
def test_exclusions(plays, field, value):
    plays.loc[0, field] = value
    assert curate(duckdb.connect(), plays).play_id.tolist() == [1,2,3]


def test_labels_and_sql(plays):
    with duckdb.connect() as db:
        df = curate(db, plays)
        assert df.action.tolist() == ['go','punt','field_goal','go']
        assert df.distance.tolist() == ['1','2–3','2–3','4–6']
        assert df.situation.eq('Behind').all() and df.zone.eq(40).all()
        summary = db.sql(Path('sql/summary.sql').read_text()).df()
        assert summary.rate.item() == .5 and summary.n.item() == 4
        assert db.sql(Path('sql/context.sql').read_text()).df().n.sum() == 20


def test_chronology(plays):
    data = pd.concat([plays.assign(season=y) for y in range(2021, 2026)])
    assert [set(v.season) for v in split(data).values()] == [{2021,2022,2023},{2024},{2025}]


def test_models(plays):
    assert set(FEATURES) == {'yardline_100','ydstogo','game_seconds_remaining','score_differential'}
    frame = pd.concat([curate(duckdb.connect(), plays)]*20)
    for name, model in train(frame).items():
        p = model.predict_proba(frame[FEATURES])[:,1]
        assert np.all((p>=0)&(p<=1))
        np.testing.assert_allclose(train(frame)[name].predict_proba(frame[FEATURES])[:,1],p)


def test_cluster_bootstrap(plays):
    frame = curate(duckdb.connect(), plays).assign(expected=.25)
    assert by_team(frame).empty
    many = pd.concat([frame.assign(game_id=i) for i in range(10)])
    result = by_team(many)
    assert result.lower.item() == result.upper.item() == .25
